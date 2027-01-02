// src/ling32/ling32_volta.cuh - BM-V3: the sm_70 (Volta) tile of the tensor-core prefill GEMMs (the trunk gemm_sk_tc and the grouped experts moe_tc), included by ling32_kernels.cu
// and ling32_moe_tc.cu.  Opt-in: STRATA_L32_V3=1 (g_volta_v3, ling32_kernels.hpp); the default sm_70 path stays the WMMA group step of ling32_dev.cuh (volta_group_step).
//
// What the default sm_70 path does per 64-wide k group, and what this tile does instead (the lessons of ling32_mla_exp.cu, docs/bench-results/*run7*/results/wmma-layout.txt):
//   * weights: Stage<CODE> copies a superblock of 64 rows with cp_async4, which below sm_80 is a plain 4-byte load + store: the stage_issue loop waits for each load before its store
//     (generic pointers: the compiler cannot move the next load above the store), so the whole superblock arrives one latency after the other while no MMA runs, and the second stage
//     overlaps nothing.  Here: ONE stage, and the next superblock is loaded into registers with 16-byte loads at the start of the current one (all loads in flight at once, under the
//     4 groups' MMAs) and written to the stage after the last read of the current superblock (the first barrier of group 3): no extra barrier, and the freed second stage buys
//     occupancy (S8, tc_mode 2: 45 KB, two blocks per SM, against one at 67 KB).
//   * fragments: load_matrix_sync from padded tiles (bank conflicts inherent for any 16 B-multiple stride, lesson 15) and the accumulators handed back through a per-warp shared tile
//     (store_matrix_sync + 8 reads per 16 x 16 tile).  Here the fragments are loaded by hand along the measured maps (a_row / b_col: two 16-byte loads per fragment) and the accumulators
//     are read in place (acc_r / acc_c): no shared round trip.  The weight tile is 64 halves per row with a 16-byte-chunk XOR swizzle (c ^ ((r & 3) | ((r >> 3) & 1) << 2)), so the 8 rows
//     an 8-lane phase of the a_row loads touches (r, r + 1, .. r + 3, r + 8, .. r + 11) hit 8 different chunks, and the decode's stores too.
//   * tc_mode bit 1 (a fresh accumulator per 16-k MMA, summed in fp32; the default tc_mode 2) was not modelled on sm_70: the WMMA chain ran over the whole group, so V100 numerics
//     differed from every other card.  FRESH = true models it exactly like the m16n8k16 path (cz = 0; hi, [mid,] lo into cz; cg += cz per k16 step).
//
// STRATA_L32_V3=2 (FRESH = false whatever the mode) is the same tile with the old chain: bit-identical to the default sm_70 path (same fragments, same mma_sync, same scale arithmetic
// (eff * isc) * cg per element in the same group order), which ling32_kernel_test checks on the box; =1 models the mode and is checked against a float64 reference.
//
// Covers tc_mode 0 and 2 (the two-term hi / lo split); modes 1 / 3 (three terms) keep the default path.  The whole device body is sm_70-only; on any other target it is empty (the
// launchers never pick it there: g_volta_v3 is only honoured on a compute capability 7.0 device).
#pragma once

#include "ling32_dev.cuh"

namespace strata::ling32::gpu {
namespace dev {

#if !defined(STRATA_USE_HIP)

constexpr int kV3Ld = 72;   // halves per token row of the activation tiles (144 B: the b_col loads of an 8-lane phase touch 4 rows at 4 different chunks)

// measured sm_70 WMMA maps (identical to ling32_mla_exp.cu; checked there by mla_exp_probe70_kernel)
__device__ __forceinline__ int v3_acc_r(int l, int t) { return (l & 1) + ((l >> 4) & 1) * 4 + ((l >> 2) & 1) * 8 + (t & 2); }
__device__ __forceinline__ int v3_acc_c(int l, int t) { return (l & 10) + (t & 1) + (t & 4); }
__device__ __forceinline__ int v3_a_row(int l) { return (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4; }
__device__ __forceinline__ int v3_b_col(int l) { return (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4; }
__device__ __forceinline__ int v3_swz(int r) { return (r & 3) | (((r >> 3) & 1) << 2); }   // 16-byte chunk XOR of weight-tile row r

template <int CODE>
struct V3Stage {
    static constexpr int kB = Sk<CODE>::kBytes;
    static constexpr int kNc = (kB + 15 + 15) / 16;         // 16-byte chunks covering a superblock that starts at any byte offset
    static constexpr int kRc = kNc | 1;                      // row stride in chunks, odd: the rows of a decode phase start on different bank groups
    static constexpr int kBytes = 64 * kRc * 16;
    static constexpr int kPj = (64 * kNc + 127) / 128;       // chunks per thread (S4 5, S5 6, S6 7, S8 9)
};

template <int CODE, int MODE, int TN>
struct V3Smem {
    static constexpr int kStage = V3Stage<CODE>::kBytes;
    static constexpr int kW = 64 * 64 * 2;                          // the decoded weight tile, 64 rows x 64 halves (swizzled)
    static constexpr int kX = ((MODE & 1) ? 3 : 2) * TN * kV3Ld * 2;   // hi / lo activation tiles
    static constexpr int kBytes = kStage + kW + kX + TN * 4;
    static_assert(2 * TN * kV3Ld * 2 >= TN * (64 + 4) * 4, "the epilogue tile fits the activation tiles");
};

#if defined(L32_VOLTA_PATH)
// One 64-row x TN-token tile.  row_of(slot) -> the activation row of token slot (< nt); put(c, r, v) stores the result of token slot c, tile row r.
// s4l (BM2-5l, CODE 4 only): decode the S4_K weights with decode8_s4_lop3 from the raw payload words (load16_any) instead of load_w8 + decode8_int: the same fp16 bits.  A run-time
// flag (block-uniform), not a template parameter: a second tile body in the grouped-expert kernel pushed its TN = 64 variants over 255 registers (spills).
// pk (BM2-7l): the matrix is in the packed superblock form (ling32_dev.cuh sb_pl / sb_d / sb_u); the stage keeps ua & 15, so the staged copy has the same form.  The trunk passes false.
template <int CODE, int MODE, bool FRESH, int TN, class RowOf, class Put>
__device__ __forceinline__ void v3_tile(const uint8_t* __restrict__ wbase, int rows, int K, const float* __restrict__ x, int nt, int row0, uint8_t* smem, bool s4l, bool pk, RowOf row_of, Put put) {
    using namespace nvcuda;
    using St = V3Stage<CODE>;
    using Sm = V3Smem<CODE, MODE, TN>;
    constexpr int kB = St::kB, NC = St::kNc, RC = St::kRc, PJ = St::kPj, NQ = TN / 16, TQ = TN / 16;
    uint8_t* stage = smem;
    __half* Ws = reinterpret_cast<__half*>(smem + Sm::kStage);
    __half* Xh = Ws + 64 * 64;
    __half* Xl = Xh + TN * kV3Ld;
    __half* Xm = Xl + TN * kV3Ld;
    float* Sx = reinterpret_cast<float*>(Xl + TN * kV3Ld + ((MODE & 1) ? TN * kV3Ld : 0));
    float* Cb = reinterpret_cast<float*>(Xh);   // epilogue tile [TN][68] over the activation tiles, after the last barrier
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nsb = K >> 8;
    const size_t rstride = static_cast<size_t>(nsb) * kB;
    // decode: thread = (tile row wr, 32 weights half_ of the group), as the default path
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    // the two accumulator rows of this lane (acc_r: t & 2 picks the second) and their superblock rows
    const int rA = warp * 16 + v3_acc_r(lane, 0), rB = rA + 2;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int arow = warp * 16 + v3_a_row(lane), aswz = v3_swz(arow);
    const int bcol = v3_b_col(lane);
    // activation staging: 8 threads per token slot, 8 k each (the split of the grouped-expert kernel; the values depend only on (token, k) and the token's group maximum)
    const int tk0 = tid >> 3, kk = (tid & 7) * 8;
    bool t_ok[TQ];
    const float* xr[TQ];
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
        t_ok[q] = tk0 + 16 * q < nt;
        xr[q] = x + static_cast<size_t>(t_ok[q] ? row_of(tk0 + 16 * q) : 0) * K;
    }
    float4 xc[TQ][2];
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            if (t_ok[q]) {
                const float4* xp = reinterpret_cast<const float4*>(xr[q] + gi * 64 + kk);
                xc[q][0] = xp[0];
                xc[q][1] = xp[1];
            } else {
                xc[q][0] = xc[q][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    // superblock sb of tile row r: its byte address
    auto sb_addr = [&](int r, int sb) -> uint64_t {
        const int gr = row0 + r < rows ? row0 + r : row0;
        return reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * rstride + static_cast<size_t>(sb) * kB);
    };
    uint4 pre[PJ];
    auto pf_load = [&](int sb) {
#pragma unroll
        for (int j = 0; j < PJ; ++j) {
            const int i = tid + 128 * j;
            pre[j] = make_uint4(0u, 0u, 0u, 0u);
            if (i < 64 * NC) {
                const int r = i / NC, c = i - r * NC;
                const uint64_t ua = sb_addr(r, sb);
                // an aligned 16-byte chunk holding at least one byte of the superblock lies in the same allocation (allocations are 256-byte aligned)
                if (c * 16 < static_cast<int>(ua & 15) + kB) pre[j] = *reinterpret_cast<const uint4*>((ua & ~15ull) + 16u * c);
            }
        }
    };
    auto pf_store = [&]() {
#pragma unroll
        for (int j = 0; j < PJ; ++j) {
            const int i = tid + 128 * j;
            if (i < 64 * NC) {
                const int r = i / NC, c = i - r * NC;
                *reinterpret_cast<uint4*>(stage + (r * RC + c) * 16) = pre[j];
            }
        }
    };
    auto srow = [&](int r, int sb) -> const uint8_t* { return stage + r * RC * 16 + (sb_addr(r, sb) & 15); };

    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int t = 0; t < 8; ++t) tot[q][t] = 0.0f;

    pf_load(0);
    pf_store();
    fetch_x(0);
    __syncthreads();
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) pf_load(sb + 1);   // in flight under the 4 groups of this superblock
        const uint8_t* blk = srow(wr, sb);
        const uint8_t* blkA = srow(rA, sb);
        const uint8_t* blkB = srow(rB, sb);
        const uint8_t* dA = sb_d<CODE>(blkA, pk);
        const uint8_t* dB = sb_d<CODE>(blkB, pk);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(dA[0] | (dA[1] << 8))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(dB[0] | (dB[1] << 8))));
        const uint8_t* pl = sb_pl<CODE>(blk, pk);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            {   // decode 32 weights of row wr into the swizzled weight tile
                __half* wrow = Ws + wr * 64;
                const int sw = v3_swz(wr);
                if (CODE == 4 && s4l) {
                    // BM2-5l: this thread's 32 weights are 16 consecutive payload bytes (weights 2i, 2i + 1 in byte i): 5 aligned loads from the stage row (the last one ends at most 3 bytes
                    // past the superblock, inside the row: kRc * 16 >= 15 + kB + 3), then 8 weights per word.  Word c holds the bytes load_w8<4> reads for idx0 = g * 64 + half_ + 8 c.
                    static_assert(V3Stage<4>::kRc * 16 >= 15 + V3Stage<4>::kB + 3, "load16_any stays inside the stage row");
                    uint32_t xw[4];
                    load16_any(pl + ((g * 64 + half_) >> 1), xw);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int ch = (half_ >> 3) + c;
                        *reinterpret_cast<uint4*>(wrow + ((ch ^ sw) << 3)) = decode8_s4_lop3(xw[c]);
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint32_t w[2];
                        load_w8<CODE>(pl, g * 64 + half_ + c * 8, w);
                        const int ch = (half_ >> 3) + c;
                        *reinterpret_cast<uint4*>(wrow + ((ch ^ sw) << 3)) = decode8_int<CODE>(w);
                    }
                }
            }
            // the group scales now: after this group's first barrier the stage may already hold the next superblock (g == 3)
            const float effA = okA ? group_scale_u<CODE>(sb_u<CODE>(blkA, pk), DhA, g) : 0.0f, effB = okB ? group_scale_u<CODE>(sb_u<CODE>(blkB, pk), DhB, g) : 0.0f;
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                const int tk = tk0 + 16 * q;
                float am = 0.0f;
                const float vv[8] = {xc[q][0].x, xc[q][0].y, xc[q][0].z, xc[q][0].w, xc[q][1].x, xc[q][1].y, xc[q][1].z, xc[q][1].w};
#pragma unroll
                for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(vv[j]));
#pragma unroll
                for (int m = 4; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m, 8));
                float sc, isc;
                group_pow2(am, sc, isc);
                if ((tid & 7) == 0) Sx[tk] = isc;
                uint2 hi0, mid0, lo0, hi1, mid1, lo1;
                split_x4<(MODE & 1) != 0>(make_float4(xc[q][0].x * sc, xc[q][0].y * sc, xc[q][0].z * sc, xc[q][0].w * sc), hi0, mid0, lo0);
                split_x4<(MODE & 1) != 0>(make_float4(xc[q][1].x * sc, xc[q][1].y * sc, xc[q][1].z * sc, xc[q][1].w * sc), hi1, mid1, lo1);
                *reinterpret_cast<uint4*>(Xh + tk * kV3Ld + kk) = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
                *reinterpret_cast<uint4*>(Xl + tk * kV3Ld + kk) = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kV3Ld + kk) = make_uint4(mid0.x, mid0.y, mid1.x, mid1.y);
            }
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);   // the same registers: the loads fly under the barrier and the MMAs
            __syncthreads();
            const int c0 = lane & 10;
            const __half* ar = Ws + arow * 64;
            auto load_a = [&](wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>& fa, int k16) {
                reinterpret_cast<uint4*>(&fa.x[0])[0] = *reinterpret_cast<const uint4*>(ar + (((2 * k16) ^ aswz) << 3));
                reinterpret_cast<uint4*>(&fa.x[0])[1] = *reinterpret_cast<const uint4*>(ar + (((2 * k16 + 1) ^ aswz) << 3));
            };
            // hi, [mid,] lo of token tile q, k16 step, into c
            auto mma_terms = [&](wmma::fragment<wmma::accumulator, 16, 16, 16, float>& c, const wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>& fa, int q, int k16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                const int xo = (16 * q + bcol) * kV3Ld + 16 * k16;
                reinterpret_cast<uint4*>(&fb.x[0])[0] = *reinterpret_cast<const uint4*>(Xh + xo);
                reinterpret_cast<uint4*>(&fb.x[0])[1] = *reinterpret_cast<const uint4*>(Xh + xo + 8);
                wmma::mma_sync(c, fa, fb, c);
                if (MODE & 1) {
                    reinterpret_cast<uint4*>(&fb.x[0])[0] = *reinterpret_cast<const uint4*>(Xm + xo);
                    reinterpret_cast<uint4*>(&fb.x[0])[1] = *reinterpret_cast<const uint4*>(Xm + xo + 8);
                    wmma::mma_sync(c, fa, fb, c);
                }
                reinterpret_cast<uint4*>(&fb.x[0])[0] = *reinterpret_cast<const uint4*>(Xl + xo);
                reinterpret_cast<uint4*>(&fb.x[0])[1] = *reinterpret_cast<const uint4*>(Xl + xo + 8);
                wmma::mma_sync(c, fa, fb, c);
            };
            // scale: element t of fragment q is (row rA / rB by t & 2, token 16 q + acc_c(lane, t)); the default path's (eff * isc) * cg, per element in the same group order
            auto scale_q = [&](int q, const float (&cg)[8]) {
                const float s0 = Sx[16 * q + c0], s1 = Sx[16 * q + c0 + 1], s4 = Sx[16 * q + c0 + 4], s5 = Sx[16 * q + c0 + 5];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float e = (t & 2) ? effB : effA;
                    const float sx = (t & 4) ? ((t & 1) ? s5 : s4) : ((t & 1) ? s1 : s0);
                    tot[q][t] += (e * sx) * cg[t];
                }
            };
            if constexpr (FRESH) {
                // k16 outer and NOT unrolled: unrolled (either loop order) ptxas hoisted the fragment loads of every step and sat at 255 registers with spills; this way one A fragment,
                // one partial product and the four group sums are live
                float cg[NQ][8];
#pragma unroll
                for (int q = 0; q < NQ; ++q)
#pragma unroll
                    for (int t = 0; t < 8; ++t) cg[q][t] = 0.0f;
#pragma unroll 1
                for (int k16 = 0; k16 < 4; ++k16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    load_a(fa, k16);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cz;
                        wmma::fill_fragment(cz, 0.0f);
                        mma_terms(cz, fa, q, k16);
#pragma unroll
                        for (int t = 0; t < 8; ++t) cg[q][t] += cz.x[t];
                    }
                }
#pragma unroll
                for (int q = 0; q < NQ; ++q) scale_q(q, cg[q]);
            } else {
                // the old chain: one accumulator per token tile over the 4 k16 steps (the order of volta_group_step)
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NQ];
#pragma unroll
                for (int q = 0; q < NQ; ++q) wmma::fill_fragment(acc[q], 0.0f);
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    load_a(fa, k16);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) mma_terms(acc[q], fa, q, k16);
                }
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    float cg[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) cg[t] = acc[q].x[t];
                    scale_q(q, cg);
                }
            }
            if (g == 3 && sb + 1 < nsb) pf_store();   // every read of this superblock's stage ended before this group's first barrier
            __syncthreads();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int t = 0; t < 8; ++t) Cb[(16 * q + v3_acc_c(lane, t)) * (64 + 4) + warp * 16 + v3_acc_r(lane, t)] = tot[q][t];
    __syncthreads();
    for (int i = tid; i < TN * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < nt && row0 + r < rows) put(c, r, Cb[c * (64 + 4) + r]);
    }
}
#endif   // L32_VOLTA_PATH

#endif   // !STRATA_USE_HIP

}  // namespace dev
}  // namespace strata::ling32::gpu
