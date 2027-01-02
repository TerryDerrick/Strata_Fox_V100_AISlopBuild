// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/kernels/cuda/strata_hmma_grouped_experts.cuh
// Cleanroom Strata-native Volta (sm_70) / Turing (sm_75) 4P+8C FP16 HMMA grouped expert kernel.
//
// Architecture (96 KiB opt-in dynamic shared memory on sm_70, 64 KiB fallback avoided via smem check):
//   - Tile geometry: BN = 128 output weight rows, MCAP = 192 routed token rows, KS = 64 K-slice.
//   - Padded half row strides AP = WP = 72 (+8 halves) eliminate SMEM bank conflicts for wmma::load_matrix_sync.
//   - Warp specialization (NT = 384 threads = 12 warps):
//       * Consumer warps 0..7 (256 threads): 2 row-halves x 4 col-quarters; each warp holds 6 x 2
//         wmma::accumulator<16,16,16,float> fragments (96 x 32 tile per warp -> 192 x 128 per CTA).
//       * Producer warps 8..11 (128 threads): cooperatively load 64-wide FP16 activation slices and
//         decode Strata Q4S super-blocks to FP16 via single-rounding __float22half2_rn into the 2-stage
//         92,160 B SMEM ring, synchronized via PTX named barriers (bar.arrive / bar.sync).
//   - Epilogue: consumers sync on barrier 5 (256 threads), reuse the SMEM ring as 16x20 FP32 staging
//     per warp, and write coalesced float4 rows to Y.
//
// Included only from q4s_expert.cu under CUDA (!STRATA_USE_HIP && !__HIPCC__).
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

namespace hmma_grouped {

constexpr int kBN = 128;      // weight rows per CTA
constexpr int kMCap = 192;    // max routed tokens per CTA tile
constexpr int kKS = 64;       // K slice per ring stage
constexpr int kAP = 72;       // activation SMEM stride in halves (64 + 8 pad)
constexpr int kWP = 72;       // weight SMEM stride in halves (64 + 8 pad)
constexpr int kNT = 384;      // 8 consumer warps (0..7) + 4 producer warps (8..11)
constexpr int kCW = 8;        // consumer warps
constexpr int kPW = 4;        // producer warps

// 2-stage ring: 2 * (192*72 + 128*72) * 2 B = 92,160 B (+ 2,048 B LUT when C == 1 || C == 7 = 94,208 B <= 96 KiB)
constexpr size_t kStageActElems = static_cast<size_t>(kMCap) * kAP;
constexpr size_t kStageWgtElems = static_cast<size_t>(kBN) * kWP;
constexpr size_t kRingBytes = 2u * (kStageActElems + kStageWgtElems) * sizeof(__half);

template <int C, bool SC = false>
constexpr size_t smem_bytes() {
    const size_t lut_b = (C == 1 || C == 7) ? 2048u : 0u;
    return kRingBytes + lut_b + (SC ? 2u * static_cast<size_t>(kMCap) * sizeof(float) : 0u);   // BM-R2: the per-token scales and inverses
}

// BM-R2 (STRATA_HMMA_ACT_SCALE=1, opt-in): the activations reach the tensor cores as one FP16 rounding of the FP32 values, so a
// token whose largest |x| is 65520 or more (the down projection's SwiGLU output can be) overflows to inf, and one below ~2^-10 keeps
// little precision in FP16's subnormal range.  With SC a token whose largest |x| has an exponent above 14 or below -8 is multiplied
// by 2^(14 - e) before the rounding and its output rows by 2^(e - 14) after the FP32 accumulation: both are exact powers of two, so a
// token inside [2^-8, 2^15) is not scaled and keeps its bits, and a scaled one changes only where FP16's range was exceeded.
__device__ __forceinline__ float act_scale_of(float amax) {
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 255u) - 127;
    if (amax == 0.0f || (e <= 14 && e >= -8)) return 1.0f;
    const int k = min(max(14 - e, -100), 100);
    return __uint_as_float(static_cast<unsigned>(127 + k) << 23);
}

__device__ __forceinline__ void bar_arrive(int id, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("bar.arrive %0, %1;" : : "r"(id), "r"(count) : "memory");
#else
    (void) id; (void) count;
#endif
}

__device__ __forceinline__ void bar_sync(int id, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(count) : "memory");
#else
    (void) id; (void) count;
#endif
}

// The unsigned codes' zero point (sk_half: 1.5 / 3.5 / 7.5 / 15.5 / 31.5) is subtracted after the magic, in a second step.  It used to be
// folded into the magic's constant, `8388608.0f + half_off`, but 8388608 + 7.5 is not a float (the spacing at 2^23 is 1): the constant
// rounded (ties to even) to 8388616, and every code-4 weight decoded as (q - 8) * eff instead of (q - 7.5) * eff (codes 2 / 3 / 5 / 6 as
// q - 2 / 4 / 16 / 32).  That is half a code step on every weight of this kernel, the Volta / Turing default for q4_lite prompts
// (STRATA_HMMA_GROUPED), against the CPU reference (q4_moe_cpu.cpp: (q - sk_half) * eff), the scalar GPU path (decode_q8_f32: (magic -
// 2^23) - half) and q4s_parity [4b]'s 5e-4 bound.  Both steps are exact (an integer below 256, then a half-integer), so the product with
// eff is rounded once, as in those paths.  The signed codes keep their single exact constant (8388608 + 128).
template <int C>
__device__ __forceinline__ void decode8_scaled_h2(uint32_t w0, uint32_t w1, float eff, __half2 (&out)[4]) {
    constexpr bool is_sgn = ::strata::q4lite::code_signed(C);
    constexpr float half_off = is_sgn ? 0.0f : ::strata::q4lite::sk_half(C);
    const uint32_t p0 = is_sgn ? (w0 ^ 0x80808080u) : w0;
    const uint32_t p1 = is_sgn ? (w1 ^ 0x80808080u) : w1;
    constexpr float bias = is_sgn ? 8388736.0f : 8388608.0f;
    auto q = [&](uint32_t byte) {
        const float v = __uint_as_float(byte | 0x4B000000u) - bias;
        if constexpr (is_sgn) return v * eff;
        else return (v - half_off) * eff;
    };
    const float q0 = q(p0 & 0xFFu);
    const float q1 = q((p0 >> 8) & 0xFFu);
    const float q2 = q((p0 >> 16) & 0xFFu);
    const float q3 = q((p0 >> 24) & 0xFFu);
    const float q4 = q(p1 & 0xFFu);
    const float q5 = q((p1 >> 8) & 0xFFu);
    const float q6 = q((p1 >> 16) & 0xFFu);
    const float q7 = q((p1 >> 24) & 0xFFu);
    out[0] = __float22half2_rn(make_float2(q0, q1));
    out[1] = __float22half2_rn(make_float2(q2, q3));
    out[2] = __float22half2_rn(make_float2(q4, q5));
    out[3] = __float22half2_rn(make_float2(q6, q7));
}

// BM2-5c (STRATA_Q4S_LOP3=1, opt-in): decode8_scaled_h2<4> from the lane's packed word, without unpack8's byte spread (w: the four bytes
// unpack8<4> reads, value i = nibble i; see q4s_expert.cu decode8_q4_lop3).  Every nibble is taken in the top half of a byte: value 2k + 1
// is already there (byte k of w), value 2k from byte k of w << 4.  One mask-or (a LOP3) puts it under the float magic as 2^23 + 16 q, and
// (x - (2^23 + 16 * 7.5)) = 16 (q - 7.5) exactly (an integer), which times eff / 16 is the same real number as (q - 7.5) * eff and so rounds
// to the same float: eff / 16 is exact (a power of two; eff = D * u / 255 is at least 2^-32 in magnitude when not zero, far from the
// subnormals), and a zero keeps its sign (16 * 0 = 0, times eff / 16 gives the sign eff gives).  Then the same __float22half2_rn.  About 11
// integer ops per eight values instead of about 22, one float subtract less per value than decode8_scaled_h2's two-step zero point; the
// bits are decode8_scaled_h2<4>'s (q4s_lop3_selfcheck runs all 256 bytes at all byte positions against it over the finite fp16 scales).
__device__ __forceinline__ void decode8_scaled_h2_q4nib(uint32_t w, float eff16, __half2 (&out)[4]) {
    constexpr float bias16 = 8388608.0f + 16.0f * 7.5f;   // 8388728: exact
    const uint32_t s = w << 4;
    auto q = [&](uint32_t v) { return (__uint_as_float((v & 0xF0u) | 0x4B000000u) - bias16) * eff16; };
    const float q0 = q(s), q1 = q(w);
    const float q2 = q(s >> 8), q3 = q(w >> 8);
    const float q4 = q(s >> 16), q5 = q(w >> 16);
    const float q6 = q(s >> 24), q7 = q(w >> 24);
    out[0] = __float22half2_rn(make_float2(q0, q1));
    out[1] = __float22half2_rn(make_float2(q2, q3));
    out[2] = __float22half2_rn(make_float2(q4, q5));
    out[3] = __float22half2_rn(make_float2(q6, q7));
}

// 4P+8C FP16 WMMA grouped kernel for Strata Q4S super-blocks on Volta (sm_70) / Turing (sm_75).
// Uses existing tile_g / tile_j built with tile_n = kMCap (or single-pass chunks <= kMCap).
// L3 (BM2-5c, code 4 only): the producers decode with decode8_scaled_h2_q4nib (the same halves as decode8_scaled_h2<4>).
template <int C, bool DN, bool SC = false, bool L3 = false>
__global__ void __launch_bounds__(kNT, 1)
k_q4s_hmma_4p8c(const unsigned long long* __restrict__ grp_ptr,
                const int32_t* __restrict__ grp_start,
                const int32_t* __restrict__ tile_g,
                const int32_t* __restrict__ tile_j,
                const int32_t* __restrict__ ntiles,
                const int32_t* __restrict__ ent_dst,
                const int32_t* __restrict__ ent_tok,
                const float* __restrict__ x_f32,
                float* __restrict__ out_f32,
                int rows, int K,
                const uint32_t* __restrict__ e8p,
                const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750)
    extern __shared__ __align__(128) uint8_t smem[];
    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int gidx = tile_g[ti];
    const int jt = tile_j[ti];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[gidx]));
    if (!blob) return;
    const int g0 = grp_start[gidx];
    const int g1 = grp_start[gidx + 1];
    const int first = g0 + jt * kMCap;
    const int nt = min(kMCap, g1 - first);
    if (nt <= 0) return;

    const auto* hdr = reinterpret_cast<const ::strata::core::Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + ::strata::core::kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);

    __half* s_act[2];
    __half* s_wgt[2];
    s_act[0] = reinterpret_cast<__half*>(smem);
    s_wgt[0] = s_act[0] + kStageActElems;
    s_act[1] = s_wgt[0] + kStageWgtElems;
    s_wgt[1] = s_act[1] + kStageActElems;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kRingBytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int nstages = K / kKS;
    const int nsb = K >> 8;
    constexpr int kSbb = ::strata::q4lite::sb_bytes(C);

    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += kNT) s_tab[i] = e8p[i];
    } else if constexpr (C == 1) {
        for (int i = tid; i < 512; i += kNT) s_tab[i] = trit[i];
    }
    float* s_scl = reinterpret_cast<float*>(smem + kRingBytes + ((C == 1 || C == 7) ? 2048u : 0u));   // BM-R2 (SC only)
    if constexpr (SC) {   // one warp per token: the largest |x| over the whole row (K floats), its scale (act_scale_of)
        for (int r = warp; r < nt; r += kNT / 32) {
            const int e = first + r;
            const int tok = DN ? e : ent_tok[e];
            const float* xr = x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(K);
            float am = 0.0f;
            for (int k = lane; k < K; k += 32) am = fmaxf(am, fabsf(__ldg(xr + k)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) {
                const float sc = act_scale_of(am);
                s_scl[r] = sc;
                s_scl[kMCap + r] = 1.0f / sc;   // exact: a power of two (1 when not scaled, and x * 1 is x)
            }
        }
    }
    __syncthreads();

    if (warp >= kCW) {
        // ---- Producer warps 8..11 (128 threads): decode weights & convert activations to FP16 ----
        const int ptid = tid - kCW * 32;  // 0..127
        const int w_row = ptid;           // 1 weight row per producer thread (128 rows total)
        const int g_row = (row0 + w_row < rows) ? (row0 + w_row) : row0;
        const bool w_ok = (row0 + w_row < rows);
        const uint8_t* rowp = wbase + static_cast<size_t>(g_row) * static_cast<size_t>(nsb) * kSbb;

        for (int st = 0; st < nstages; ++st) {
            const int b = st & 1;
            if (st >= 2) bar_sync(3 + b, kNT);

            // 1) Activations: 192 tokens x 64 floats -> 128 producer threads each convert 96 floats (6 rows x 16)
            __half* adst = s_act[b];
            for (int r = ptid >> 2; r < kMCap; r += 32) {
                const int c16 = (ptid & 3) * 16;
                __half2* out2 = reinterpret_cast<__half2*>(adst + r * kAP + c16);
                if (r < nt) {
                    const int e = first + r;
                    const int tok = DN ? e : ent_tok[e];
                    const float4* xp = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(K) + st * kKS + c16);
                    const float sc = SC ? s_scl[r] : 1.0f;   // (SC false: no multiply is emitted, the bits as before)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float4 v = __ldg(xp + q);
                        if constexpr (SC) { v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc; }
                        out2[2 * q + 0] = __float22half2_rn(make_float2(v.x, v.y));
                        out2[2 * q + 1] = __float22half2_rn(make_float2(v.z, v.w));
                    }
                } else {
                    const __half2 z = __float2half2_rn(0.0f);
#pragma unroll
                    for (int q = 0; q < 8; ++q) out2[q] = z;
                }
            }

            // 2) Weights: 128 weight rows x 64 values (1 sub-block of a 256-value super-block)
            const int sb = st >> 2;
            const int g_sub = st & 3;
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kSbb;
            const float D = w_ok ? __half2float(__ushort_as_half(
                                       static_cast<unsigned short>(blk[0] | (static_cast<uint32_t>(blk[1]) << 8))))
                                 : 0.0f;
            const float uf = __uint_as_float(static_cast<uint32_t>(blk[2 + g_sub]) | 0x4B000000u) - 8388608.0f;
            const float eff = w_ok ? (D * (uf * (1.0f / 255.0f))) : 0.0f;
            __half2* wdst2 = reinterpret_cast<__half2*>(s_wgt[b] + w_row * kWP);
            [[maybe_unused]] const float eff16 = eff * 0.0625f;   // (L3) exact: a power of two
#pragma unroll
            for (int seg = 0; seg < 8; ++seg) {
                __half2 h2[4];
                if constexpr (L3) {
                    static_assert(C == 4, "the nibble decode is code 4's");
                    const uint8_t* p = blk + 6 + (g_sub * 8 + seg) * 4;   // unpack8<4>'s four bytes
                    const uint32_t wq = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                                        (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                    decode8_scaled_h2_q4nib(wq, eff16, h2);
                } else {
                    uint32_t w0 = 0, w1 = 0;
                    ::strata::kernels::unpack8_public<C>(blk, g_sub * 8 + seg, s_tab, w0, w1);
                    decode8_scaled_h2<C>(w0, w1, eff, h2);
                }
                wdst2[seg * 4 + 0] = h2[0];
                wdst2[seg * 4 + 1] = h2[1];
                wdst2[seg * 4 + 2] = h2[2];
                wdst2[seg * 4 + 3] = h2[3];
            }

            bar_arrive(1 + b, kNT);
        }
    } else {
        // ---- Consumer warps 0..7 (256 threads): 2 row-halves (96 each) x 4 col-quarters (32 each) ----
        using namespace nvcuda::wmma;
        const int wm = warp >> 2;   // 0..1 (96 token rows each = 6 x 16)
        const int wn = warp & 3;    // 0..3 (32 weight rows each = 2 x 16)

        fragment<accumulator, 16, 16, 16, float> acc[6][2];
#pragma unroll
        for (int mi = 0; mi < 6; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) fill_fragment(acc[mi][ni], 0.0f);

        for (int st = 0; st < nstages; ++st) {
            const int b = st & 1;
            bar_sync(1 + b, kNT);

            const __half* abase = s_act[b] + (wm * 96) * kAP;
            const __half* wbase_s = s_wgt[b] + (wn * 32) * kWP;

#pragma unroll
            for (int ks = 0; ks < kKS; ks += 16) {
                fragment<matrix_b, 16, 16, 16, __half, col_major> fb[2];
                load_matrix_sync(fb[0], wbase_s + 0 * kWP + ks, kWP);
                load_matrix_sync(fb[1], wbase_s + 16 * kWP + ks, kWP);
#pragma unroll
                for (int mi = 0; mi < 6; ++mi) {
                    // BM-R6: a 16-row tile wholly past the tile's tokens (zero padding) is not multiplied: the epilogue never
                    // stores it (m0 >= nt), so the stored rows are bit-identical.  A guard, not a break: the loop stays unrolled
                    // and acc in registers (a break would leave acc[mi] indexed by a rolled loop).  Warp-uniform (wm, nt).
                    if (wm * 96 + mi * 16 < nt) {
                        fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
                        load_matrix_sync(fa, abase + (mi * 16) * kAP + ks, kAP);
                        mma_sync(acc[mi][0], fa, fb[0], acc[mi][0]);
                        mma_sync(acc[mi][1], fa, fb[1], acc[mi][1]);
                    }
                }
            }

            if (st + 2 < nstages) bar_arrive(3 + b, kNT);
        }

        // Epilogue: consumers sync on barrier 5 (256 threads), reuse SMEM as 8 x (16 x 20) FP32 staging
        bar_sync(5, kCW * 32);
        constexpr int kEpLd = 20;
        float* ep_warp = reinterpret_cast<float*>(smem) + warp * (16 * kEpLd);

        if constexpr (SC) {
            // BM-R2: the same epilogue, each token's output row times its inverse scale (exact: a power of two, 1 when not scaled).
            // Written out (both loops unrolled, guards instead of break / continue): with the extra multiply the rolled loop of the
            // default epilogue made ptxas keep the accumulators in local memory (432 B of stack) in the DN instances
#pragma unroll
            for (int mi = 0; mi < 6; ++mi) {
                const int m0 = wm * 96 + mi * 16;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int n0 = row0 + wn * 32 + ni * 16;
                    if (m0 < nt && n0 < rows) {
                        store_matrix_sync(ep_warp, acc[mi][ni], kEpLd, mem_row_major);
                        __syncwarp();
                        for (int idx = lane; idx < 16 * 4; idx += 32) {
                            const int rm = idx >> 2;
                            const int c4 = (idx & 3) * 4;
                            if (m0 + rm < nt && n0 + c4 < rows) {
                                const int e = first + m0 + rm;
                                const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
                                float4 v = *reinterpret_cast<const float4*>(ep_warp + rm * kEpLd + c4);
                                const float is = s_scl[kMCap + m0 + rm];
                                v.x *= is; v.y *= is; v.z *= is; v.w *= is;
                                *reinterpret_cast<float4*>(out_f32 + dst_row * static_cast<size_t>(rows) + n0 + c4) = v;
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        } else
        for (int mi = 0; mi < 6; ++mi) {
            const int m0 = wm * 96 + mi * 16;
            if (m0 >= nt) break;
            for (int ni = 0; ni < 2; ++ni) {
                const int n0 = row0 + wn * 32 + ni * 16;
                if (n0 >= rows) continue;
                store_matrix_sync(ep_warp, acc[mi][ni], kEpLd, mem_row_major);
                __syncwarp();
                // 32 lanes write 16 rows x 16 floats via coalesced float4 stores (2 lanes/row -> 4 float4/row)
                for (int idx = lane; idx < 16 * 4; idx += 32) {
                    const int rm = idx >> 2;
                    const int c4 = (idx & 3) * 4;
                    if (m0 + rm < nt && n0 + c4 < rows) {
                        const int e = first + m0 + rm;
                        const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
                        const float4 v = *reinterpret_cast<const float4*>(ep_warp + rm * kEpLd + c4);
                        *reinterpret_cast<float4*>(out_f32 + dst_row * static_cast<size_t>(rows) + n0 + c4) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles;
    (void) ent_dst; (void) ent_tok; (void) x_f32; (void) out_f32; (void) rows; (void) K;
    (void) e8p; (void) trit;
    __trap();
#endif
}

}  // namespace hmma_grouped

#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
