// src/ling32/ling32_mla_exp.cu - EXPANDED-form MLA attention for long prefill chunks (CUDA, sm_80+).
//
// The absorbed form the engine uses everywhere (q_abs . c with 576-deep scores and a 512-wide value) costs 2 x (576 + 512) = 2176 flops per (query, key, head).  For a prompt chunk of
// hundreds of tokens the expanded form is much cheaper: project the latent cache ONCE per chunk into per-head keys K_nope = c . wk_b^T (128 wide) and values V = c . wv_b^T (128 wide),
// then run ordinary attention with 192-deep scores (128 nope + 64 rope, the rope part is the shared k_pe) and a 128-wide value: 2 x (192 + 128) = 640 flops per pair (3.4x fewer),
// plus the projection (about 10 % of the attention work for a 4096-token chunk).  The result is the same function of the same inputs.
//
// Precision: every product of two fp32 numbers is the three-term fp16 split of the exact tensor-core path of mla_latent_attn (x = hi + lo / 2048, hi = fp16(x), lo = fp16((x - hi) 2048); a b =
// hi_a hi_b + (hi_a lo_b + lo_a hi_b) / 2048, accumulated in fp32), i.e. the same ~2^-22 relative error per product as an fp32 FMA chain.  The BF16 projection weights are converted once to
// fp16 x 256 (exact: 7-bit mantissas, power-of-two scale), so a projection term has two products only (c_hi w, c_lo w / 2048).
//
// Memory: the projected keys / values live in a fixed-size slab buffer (slab = 1024..4096 keys, [H][slab][192] and [H][slab][128] in hi / lo fp16 planes) that is refilled for every slab of
// the context; the attention state (unnormalised output, running max and sum) of the chunk's rows is kept in global memory between the slabs (flash attention with the key loop cut in slabs).
// Nothing grows with the context length.  A row's arithmetic depends only on its own keys in 32-key tiles counted from key 0, so the result does not depend on the chunking of the prompt.
#include "ling32_kernels.hpp"

#if !defined(STRATA_USE_HIP)

#include <cuda_fp16.h>
#include <mma.h>

// Volta (sm_70) runs the same split arithmetic on the WMMA API (16x16x16 fp16 -> fp32, the L32_VOLTA_PATH of
// ling32_dev.cuh): no mma.sync m16n8k8/k16 and no ldmatrix there.  Every fragment here goes in and out through
// load_matrix_sync / store_matrix_sync on the tiles the kernels already stage -- no fragment .x layout is assumed
// anywhere -- and the accumulators are handed back in the per-lane m16n8 layout the write-out code already reads.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define L32_MLA_VOLTA 1
#endif
#if defined(L32_MLA_VOLTA)
// per warp: acc##_cw points at two 16x16-float tiles (one per n-tile pair); the m-loop stores land in them and
// the existing write-out reads row g (+8) / pair 2tq (+1) out of them -- same indices, no layout assumed.
#define MLA_GET(acc, m, nt, i) acc##_cw[((nt) >> 1) * 256 + (g + ((i) & 2) * 4) * 16 + 8 * ((nt) & 1) + 2 * tq + ((i) & 1)]
#else
#define MLA_GET(acc, m, nt, i) (acc)[m][nt][i]
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

constexpr int kNope = 128, kRope = 64, kQK = 192, kVD = 128, kR = 512;
constexpr int kBK = 32;                 // keys per attention tile
constexpr int kKS = kQK + 8, kVS = kVD + 8;   // smem row strides (halves): 400 B / 272 B rows, conflict-free for ldmatrix
constexpr float kInv2048 = 1.0f / 2048.0f;
// sm_70 P.V: 16-dim output tiles per pass (E9a).  4 keeps 8 accumulator chains in flight; 2 is the previous loop (fallback if 4 spills)
#ifndef L32_MLA_PV_TILES
#define L32_MLA_PV_TILES 4
#endif
static_assert(L32_MLA_PV_TILES == 2 || L32_MLA_PV_TILES == 4, "L32_MLA_PV_TILES must be 2 or 4");
// sm_70 fragment path (mla_exp_attn70_kernel: scores and O in WMMA fragments, Q from global, two blocks per SM).  -DL32_MLA_FRAG=0 leaves
// it out of the build; STRATA_L32_MLA_FRAG=0 turns it off at run time; a failed accumulator-layout probe turns it off by itself.
#ifndef L32_MLA_FRAG
#define L32_MLA_FRAG 1
#endif
constexpr int kPBM = 64, kPS = 72;      // projection: keys per block, smem row stride (halves)

__device__ __forceinline__ uint32_t h2bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// keeps an operand's hi / lo split finite: a value fp16 rounds to +-Inf (|x| >= 65520) would make hi = Inf and lo = -Inf, and the cross
// terms hi*lo + lo*hi = NaN would spread through the whole row; such values are clamped to +-65504 (as Basalt saturates its fp16
// operands).  Everything below 65520 -- every input that gives a finite result today -- passes unchanged, and NaN stays NaN.
__device__ __forceinline__ float sat_f16_split(float x) { return (fabsf(x) < 65520.0f || isnan(x)) ? x : copysignf(65504.0f, x); }

__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    hi = h2bits(h);
    lo = h2bits(__floats2half2_rn((x0 - hf.x) * 2048.0f, (x1 - hf.y) * 2048.0f));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750   // Turing: two m16n8k8 steps on the same fp32 accumulators
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
#else   // Volta / Turing: no cp.async, the 16 bytes go through registers (the wait / commit below are no-ops)
    *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// ---------------------------------------------------------------------------------------------------------------- weights: BF16 -> fp16 x 256
__global__ void mla_exp_cvt_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float(static_cast<uint32_t>(in[i]) << 16) * 256.0f;
    const __half h = __float2half_rn(f);
    out[i] = *reinterpret_cast<const uint16_t*>(&h);
}

// ---------------------------------------------------------------------------------------------------------------- projection of a slab of keys
// grid (S / 64, H), 256 threads.  C[key][n] = sum_k c[key][k] W[n][k], n < 128 -> K_nope, n >= 128 -> V, k = 512.  The latent rows are split into hi / lo planes once per k chunk in shared
// memory; the fp16 weights are exact, so a product takes two mma (c_hi W, c_lo W / 2048).  The result is written as hi / lo planes of fp16 (lo scaled by 2048), the form the attention reads.
__global__ void __launch_bounds__(256, 1) mla_exp_proj_kernel(const float* __restrict__ cache, int lat_stride, const uint16_t* __restrict__ wk16, const uint16_t* __restrict__ wv16,
                                                              __half* __restrict__ Khi, __half* __restrict__ Klo, __half* __restrict__ Vhi, __half* __restrict__ Vlo, int S, int k0, int nvalid,
                                                              int vt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ah = reinterpret_cast<__half*>(smem_raw);   // [64][72]
    __half* Al = Ah + kPBM * kPS;
    __half* Ws = Al + kPBM * kPS;                       // [256][72]
    const int h = blockIdx.y, kb = blockIdx.x * kPBM;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
#if defined(L32_MLA_VOLTA)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> accA[4][2], accX[4][2];
    // the m-loop stores each m's two 16x16 accumulators here and the write-out below reads them back with its
    // existing (g, 2tq) indices; the tiles alias Ah/Al/Ws, which are dead once every warp's mma_sync has run (the
    // __syncthreads before the write-out waits for that)
    float* accA_cw = reinterpret_cast<float*>(smem_raw) + w * 1024;
    float* accX_cw = accA_cw + 512;
#pragma unroll
    for (int m = 0; m < 4; ++m) { nvcuda::wmma::fill_fragment(accA[m][0], 0.f); nvcuda::wmma::fill_fragment(accA[m][1], 0.f);
                                  nvcuda::wmma::fill_fragment(accX[m][0], 0.f); nvcuda::wmma::fill_fragment(accX[m][1], 0.f); }
#else
    float accA[4][4][4], accX[4][4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) { accA[m][n][i] = 0.f; accX[m][n][i] = 0.f; }
#endif
    for (int kc = 0; kc < kR / 64; ++kc) {
        __syncthreads();
        for (int u = tid; u < kPBM * 16; u += 256) {   // 64 keys x 64 floats
            const int key = u >> 4, c4 = u & 15;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (kb + key < nvalid) v = *reinterpret_cast<const float4*>(cache + static_cast<size_t>(k0 + kb + key) * lat_stride + kc * 64 + c4 * 4);
            uint32_t h01, l01, h23, l23;
            split2(v.x, v.y, h01, l01);
            split2(v.z, v.w, h23, l23);
            *reinterpret_cast<uint2*>(Ah + key * kPS + c4 * 4) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(Al + key * kPS + c4 * 4) = make_uint2(l01, l23);
        }
        for (int u = tid; u < 256 * 8; u += 256) {     // 256 weight rows x 64 halves
            const int n = u >> 3, c8 = u & 7;
            const uint16_t* src = (n < kNope ? wk16 + (static_cast<size_t>(h) * kNope + n) * kR : wv16 + (static_cast<size_t>(h) * kVD + (n - kNope)) * kR) + kc * 64 + c8 * 8;
            *reinterpret_cast<uint4*>(Ws + n * kPS + c8 * 8) = __ldg(reinterpret_cast<const uint4*>(src));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#if defined(L32_MLA_VOLTA)
            // C6: the warp's two weight fragments depend only on (ks, q): load them once per k-step for all four m, not once per m
            // (2 fragment loads per k-step instead of 8).  The m16n8k16 path's b[][] register loads are not needed here.
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) nvcuda::wmma::load_matrix_sync(fb[q], Ws + (32 * w + 16 * q) * kPS + 16 * ks, kPS);
#else
            uint32_t b[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* p = Ws + (32 * w + 8 * nt + g) * kPS + 16 * ks + 2 * tq;
                b[nt][0] = *reinterpret_cast<const uint32_t*>(p);
                b[nt][1] = *reinterpret_cast<const uint32_t*>(p + 8);
            }
#endif
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#if defined(L32_MLA_VOLTA)
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
                nvcuda::wmma::load_matrix_sync(fa, Ah + (16 * m) * kPS + 16 * ks, kPS);
                nvcuda::wmma::load_matrix_sync(fl, Al + (16 * m) * kPS + 16 * ks, kPS);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    nvcuda::wmma::mma_sync(accA[m][q], fa, fb[q], accA[m][q]);
                    nvcuda::wmma::mma_sync(accX[m][q], fl, fb[q], accX[m][q]);
                }
#else
                uint32_t ah[4], al[4];
                const int off = (16 * m + (lane & 15)) * kPS + 16 * ks + 8 * (lane >> 4);
                ldsm4(ah, Ah + off);
                ldsm4(al, Al + off);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma16816(accA[m][nt], ah, b[nt][0], b[nt][1]);
                    mma16816(accX[m][nt], al, b[nt][0], b[nt][1]);
                }
#endif
            }
        }
    }
    constexpr float kUnscale = 1.0f / 256.0f;
#if defined(L32_MLA_VOLTA)
    // the accumulator tiles below alias Ah / Al / Ws, and warp w's tile overlaps operands every other warp reads: no warp may store
    // into them until all 8 warps have issued their last load_matrix_sync of the final k chunk.  Without this barrier a fast warp
    // overwrote a slow warp's A / B operands with fp32 accumulator bits (racecheck WAR at load_matrix_sync vs store_matrix_sync),
    // giving wrong and run-to-run different K / V on the V100.  Block-uniform: every thread of the block reaches it.
    __syncthreads();
#endif
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#if defined(L32_MLA_VOLTA)
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(accA_cw, accA[m][0], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(accA_cw + 256, accA[m][1], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(accX_cw, accX[m][0], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(accX_cw + 256, accX[m][1], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
        if (vt != 0 && 32 * w >= kNope) {   // E33 (warp-uniform: warps 4-7 hold V): dim-major [H][S / 32][128][32]; same values per element
            const int q = lane >> 4, c = lane & 15, dim = 32 * w - kNope + 16 * q + c;
            uint32_t hv[8], lv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // keys 16 m + 2 i, + 1 of dim: element (row, col) of tile q at q 256 + row 16 + col
                const int e0 = q * 256 + (2 * i) * 16 + c, e1 = e0 + 16;
                const float v0 = (accA_cw[e0] + accX_cw[e0] * kInv2048) * kUnscale;
                const float v1 = (accA_cw[e1] + accX_cw[e1] * kInv2048) * kUnscale;
                split2(v0, v1, hv[i], lv[i]);
            }
            const int key0 = kb + 16 * m;
            const size_t o = (static_cast<size_t>(h) * S + (key0 & ~31)) * kVD + static_cast<size_t>(dim) * 32 + (key0 & 31);
            reinterpret_cast<uint4*>(Vhi + o)[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
            reinterpret_cast<uint4*>(Vhi + o)[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
            reinterpret_cast<uint4*>(Vlo + o)[0] = make_uint4(lv[0], lv[1], lv[2], lv[3]);
            reinterpret_cast<uint4*>(Vlo + o)[1] = make_uint4(lv[4], lv[5], lv[6], lv[7]);
            continue;
        }
#endif
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = kb + 16 * m + g + 8 * rr, col = 32 * w + 8 * nt + 2 * tq;
                const float v0 = (MLA_GET(accA, m, nt, 2 * rr) + MLA_GET(accX, m, nt, 2 * rr) * kInv2048) * kUnscale;
                const float v1 = (MLA_GET(accA, m, nt, 2 * rr + 1) + MLA_GET(accX, m, nt, 2 * rr + 1) * kInv2048) * kUnscale;
                uint32_t hi, lo;
                split2(v0, v1, hi, lo);
                if (col < kNope) {
                    const size_t o = (static_cast<size_t>(h) * S + row) * kQK + col;
                    *reinterpret_cast<uint32_t*>(Khi + o) = hi;
                    *reinterpret_cast<uint32_t*>(Klo + o) = lo;
                } else {
                    const size_t o = (static_cast<size_t>(h) * S + row) * kVD + (col - kNope);
                    *reinterpret_cast<uint32_t*>(Vhi + o) = hi;
                    *reinterpret_cast<uint32_t*>(Vlo + o) = lo;
                }
            }
    }
#endif
}

// the rope part of the keys: k_pe (shared by all heads) split into the planes at columns 128..191.  grid (S / 32, H), 256 threads
__global__ void mla_exp_rope_kernel(const float* __restrict__ cache, int lat_stride, __half* __restrict__ Khi, __half* __restrict__ Klo, int S, int k0, int nvalid) {
    const int h = blockIdx.y, key = blockIdx.x * 32 + (threadIdx.x >> 3), jp = threadIdx.x & 7;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
    if (key < nvalid) {
        const float* src = cache + static_cast<size_t>(k0 + key) * lat_stride + kR + jp * 8;
        a = *reinterpret_cast<const float4*>(src);
        b = *reinterpret_cast<const float4*>(src + 4);
    }
    uint32_t hh[4], ll[4];
    // k_pe goes in at true scale, like the projected K_nope (the planes carry no 1/256 factor: the projection's kUnscale cancels the x 256
    // of the fp16 weights, nothing more)
    split2(a.x, a.y, hh[0], ll[0]);
    split2(a.z, a.w, hh[1], ll[1]);
    split2(b.x, b.y, hh[2], ll[2]);
    split2(b.z, b.w, hh[3], ll[3]);
    const size_t o = (static_cast<size_t>(h) * S + key) * kQK + kNope + jp * 8;
    *reinterpret_cast<uint4*>(Khi + o) = make_uint4(hh[0], hh[1], hh[2], hh[3]);
    *reinterpret_cast<uint4*>(Klo + o) = make_uint4(ll[0], ll[1], ll[2], ll[3]);
}

// ---------------------------------------------------------------------------------------------------------------- attention over one slab
// grid (ceil(N / (16 WARPS)), H), 32 WARPS threads.  A warp owns 16 query rows (tokens) of one head; Q (192 deep, hi + lo) stays in registers, S = Q K^T by 3 mma per product, the online softmax
// runs in registers (a row's 32 scores of a tile sit in the 4 lanes of a quad), P is split into hi / lo A fragments straight from the accumulators, O += P V with the V fragments read by ldmatrix.trans.
// The state (O, m, l) of the rows is read from / written to global memory at the slab boundaries.
constexpr size_t kStageBytes = (2 * kBK * kKS + 2 * kBK * kVS) * sizeof(__half);
// sm_70 only: the WMMA path stages Q (16 rows/warp x 192 dims x 2 planes x 4 warps) in shared memory, so load_matrix_sync
// can take it as an operand (WMMA reads operands from memory, unlike the m16n8k16 kernels that keep Q in registers).
// Q rows are padded to kQS halves (400 B): a 384 B row stride is 0 mod 128 B, so every row started on bank 0 and each WMMA A load
// (16 rows) and the staging stores hit the same banks; 400 B puts row r on bank 4r, as the K tiles' kKS already does.
constexpr int kQS = kQK + 8;
constexpr size_t kQBytes = 4 * 16 * kQS * 2 * sizeof(__half);
// sm_70 score tiles c1 / cx: stored column-major with ld kCwLd so the per-lane read-back (row g [+8], column 2tq [+1]) touches
// address 40 tq + g -- all 32 banks -- where the row-major ld-16 layout read 8 banks (4-way conflicts).  2 tiles per warp and array;
// they start where Vs/Vl will and run 3,072 B past the stage, so the sm_70 block needs kSmem70 bytes (97,280 of the 98,304 allowed).
constexpr int kCwLd = 20, kCwTile = 16 * kCwLd;
constexpr size_t kCwBytes70 = 2 * 4 * 2 * kCwTile * sizeof(float);
constexpr size_t kKRegion = 2 * kBK * kKS * sizeof(__half);
constexpr size_t kSmem70 = kQBytes + (kKRegion + kCwBytes70 > kStageBytes ? kKRegion + kCwBytes70 : kStageBytes);

// SPLITX (sm_70 only, E9b): the hi*lo and lo*hi cross terms get their own accumulator chains, summed in fp32 before the staging.  More
// independent chains (6 per QK pass, 12 per P.V pass) and one round-to-nearest add in place of the tensor core's truncating
// accumulation of the second cross term -- results change (expected: closer to fp32), so it is opt-in (STRATA_L32_MLA_SPLITX=1).
template <int WARPS, bool SPLITX = false>
__global__ void __launch_bounds__(32 * WARPS, 1) mla_exp_attn_kernel(const float* __restrict__ q, const __half* __restrict__ Khi, const __half* __restrict__ Klo, const __half* __restrict__ Vhi,
                                                                     const __half* __restrict__ Vlo, float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S,
                                                                     int nk_valid, int first, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    extern __shared__ __align__(16) unsigned char smem_raw[];
#if defined(L32_MLA_VOLTA)
    // sm_70 region map: Q tiles (hi+lo, 16 rows/warp) up top; below them the single stage [Ks|Kl] doubles during the
    // tile's lifetime as [Psh|Psl (from softmax)] then [TcwA|TcwX (frag accumulator tiles)]; [Vs|Vl] doubles as the
    // score tiles c1/cx until V is actually needed.
    __half* Qs = reinterpret_cast<__half*>(smem_raw);
    __half* Ql = Qs + WARPS * 16 * kQS;
    unsigned char* stage = smem_raw + kQBytes;
    __half* Ksh[2] = {reinterpret_cast<__half*>(stage), reinterpret_cast<__half*>(stage + kStageBytes)};
    float* c1_cw = reinterpret_cast<float*>(stage + kKRegion);   // c1/cx tiles live where Vs/Vl will (and 3 KB past them)
    float* cx_cw = c1_cw + WARPS * 2 * kCwTile;
    __half* Psh = reinterpret_cast<__half*>(stage);                                      // P tiles land on the dead Ks/Kl
    __half* Psl = Psh + WARPS * 16 * kBK;
    float* TcwA_cw = reinterpret_cast<float*>(Psl + WARPS * 16 * kBK);              // the f-th dim pair's output tiles alias Ks/Kl too
    float* TcwX_cw = TcwA_cw + WARPS * 512;                                         // (P 8 KB + TcwA 8 KB + TcwX 8 KB = 24 KB ≤ the 25 KB of [Ks|Kl])
#else
    __half* Ksh[2] = {reinterpret_cast<__half*>(smem_raw), reinterpret_cast<__half*>(smem_raw + kStageBytes)};
#endif
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
    // longest blocks first: under the causal mask a higher row block sees more slab keys, so the reversed x order dispatches those
    // first and leaves the shortest for the last wave; the head stays on y, so the blocks of one head run together and share its K/V
    // slab in L2.  Every block computes the same rows as before, independently of the others.
    const int h = blockIdx.y, row0 = static_cast<int>(gridDim.x - 1 - blockIdx.x) * 16 * WARPS;
    if (row0 >= N) return;
    const int t_last = min(N - 1, row0 + 16 * WARPS - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);   // slab keys that any row of the block can see
    const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    if (ntiles == 0 && !first) return;
    const int ta = row0 + w * 16 + g, tb = ta + 8;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));

    // query (hi / lo): the m16n8k16 path keeps its 12 k-steps of 16 in registers; sm_70 stages them in the Q tiles instead
#if defined(L32_MLA_VOLTA)
#pragma unroll
    for (int ks = 0; ks < 12; ++ks)
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int t = (part & 1) ? tb : ta, d = 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
            float2 v = make_float2(0.f, 0.f);
            if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
            // true scale, as on the m16n8k16 path: the K / V planes are true values (kUnscale in the projection only undoes the fp16 x 256
            // weight conversion), so Q takes no extra factor.  (The fork's x256 here, with rope x1/256 and output x256, made the nope scores
            // 256x too large.)  |q| >= 65520 is clamped instead of splitting into Inf / -Inf and a NaN row.
            v.x = sat_f16_split(v.x);
            v.y = sat_f16_split(v.y);
            uint32_t hi, lo;
            split2(v.x, v.y, hi, lo);
            const int rl = 8 * (part & 1) + g;   // the warp's row the pair belongs to
            *reinterpret_cast<uint32_t*>(Qs + (w * 16 + rl) * kQS + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = hi;
            *reinterpret_cast<uint32_t*>(Ql + (w * 16 + rl) * kQS + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = lo;
        }
#else
    uint32_t qh[12][4], ql[12][4];
#pragma unroll
    for (int ks = 0; ks < 12; ++ks)
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int t = (part & 1) ? tb : ta, d = 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
            float2 v = make_float2(0.f, 0.f);
            if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
            split2(v.x, v.y, qh[ks][part], ql[ks][part]);
        }
#endif

    float acc[16][4];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;   // l: this lane's partial sum (the quad's sum is the row's)
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    if (!first) {
        if (ta < N) {
            const size_t ra = static_cast<size_t>(ta) * H + h;
            m_a = ML[ra * 2];
            l_a = tq == 0 ? ML[ra * 2 + 1] : 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { const float2 v = *reinterpret_cast<const float2*>(Oacc + ra * kVD + 8 * i + 2 * tq); acc[i][0] = v.x; acc[i][1] = v.y; }
        }
        if (tb < N) {
            const size_t rb = static_cast<size_t>(tb) * H + h;
            m_b = ML[rb * 2];
            l_b = tq == 0 ? ML[rb * 2 + 1] : 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { const float2 v = *reinterpret_cast<const float2*>(Oacc + rb * kVD + 8 * i + 2 * tq); acc[i][2] = v.x; acc[i][3] = v.y; }
        }
    }

    auto load_tile = [&](int j, int stage) {
        __half* Ks = Ksh[stage];
        __half* Kl = Ks + kBK * kKS;
        __half* Vs = Kl + kBK * kKS;
        __half* Vl = Vs + kBK * kVS;
        const size_t kbase = (static_cast<size_t>(h) * S + kBK * j) * kQK, vbase = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#if defined(L32_MLA_VOLTA)
        // sm_70 (no cp.async): every global load of the tile is issued before the first shared store, so the thread waits for one
        // global latency per tile instead of one per loop trip (the copy loop's store needed its own load back before the next trip
        // issued).  48 registers for the 12 chunks, live only here.  Same bytes to the same places.
        constexpr int kKPer = kBK * 24 / (32 * WARPS);
        static_assert(kBK * 24 % (32 * WARPS) == 0, "K tile chunks must split evenly over the block");
        uint4 kh[kKPer], kl[kKPer];
#pragma unroll
        for (int k = 0; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            kh[k] = *reinterpret_cast<const uint4*>(Khi + kbase + static_cast<size_t>(r) * kQK + c * 8);
            kl[k] = *reinterpret_cast<const uint4*>(Klo + kbase + static_cast<size_t>(r) * kQK + c * 8);
        }
#pragma unroll
        for (int k = 0; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            *reinterpret_cast<uint4*>(Ks + r * kKS + c * 8) = kh[k];
            *reinterpret_cast<uint4*>(Kl + r * kKS + c * 8) = kl[k];
        }
        (void)vbase;
#else
        for (int u = tid; u < kBK * 24; u += 32 * WARPS) {   // 32 rows x 24 chunks of 8 halves
            const int r = u / 24, c = u - r * 24;
            cp_async16(Ks + r * kKS + c * 8, Khi + kbase + static_cast<size_t>(r) * kQK + c * 8);
            cp_async16(Kl + r * kKS + c * 8, Klo + kbase + static_cast<size_t>(r) * kQK + c * 8);
        }
#endif
#if !defined(L32_MLA_VOLTA)
        for (int u = tid; u < kBK * 16; u += 32 * WARPS) {   // 32 rows x 16 chunks (sm_70 loads V only after the scores, the region holds the score tiles until then)
            const int r = u >> 4, c = u & 15;
            cp_async16(Vs + r * kVS + c * 8, Vhi + vbase + static_cast<size_t>(r) * kVD + c * 8);
            cp_async16(Vl + r * kVS + c * 8, Vlo + vbase + static_cast<size_t>(r) * kVD + c * 8);
        }
#endif
    };

#if __CUDA_ARCH__ >= 800
    constexpr int kNS = 2;   // two stages: the next tile is copied (cp.async) while this one is computed
#else
    constexpr int kNS = 1;   // Turing: no cp.async and 64 KB of shared memory per block: one stage, the tile is loaded right before it is used (the loop's closing __syncthreads frees it)
#endif
#if defined(L32_MLA_VOLTA)
    // sm_70 has no cp.async: V's bytes ride into shared memory through registers one phase ahead of when they are read,
    // so the global latency of tile j + 1 hides behind the mma work of tile j instead of stalling the (1 block / SM) warp
    // right before use.  (K stays a plain load_tile: pipelining K through registers measurably changed results here -- most
    // likely the projection race C7 fixed, which made every run differ.)
    constexpr int kVPer = kBK * 16 / (32 * WARPS);   // 4 chunks per thread at 4 warps (the only sm_70 launch); 2 at 8
    uint4 rv_[kVPer], rw_[kVPer];
    auto ldg_v = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < kVPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            rv_[k] = *reinterpret_cast<const uint4*>(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw_[k] = *reinterpret_cast<const uint4*>(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto sts_v = [&](void) {
        __half* Ks = Ksh[0]; __half* Kl = Ks + kBK * kKS; __half* Vs = Kl + kBK * kKS; __half* Vl = Vs + kBK * kVS;
#pragma unroll
        for (int k = 0; k < kVPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            *reinterpret_cast<uint4*>(Vs + r * kVS + c * 8) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + r * kVS + c * 8) = rw_[k];
        }
    };
    if (ntiles > 0) { ldg_v(0); }
#endif
    if (kNS == 2) {
        if (ntiles > 0) load_tile(0, 0);
        cp_async_commit();
    }
    for (int j = 0; j < ntiles; ++j) {
#if defined(L32_MLA_VOLTA)
        load_tile(j, 0);   // K direct (one warp-group-wide copy); V already arrived through rv_ / rw_
#else
        if (kNS == 2) {
            if (j + 1 < ntiles) load_tile(j + 1, (j + 1) & 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            load_tile(j, 0);
        }
#endif
        __syncthreads();
        const __half* Ks = Ksh[kNS == 2 ? (j & 1) : 0];
        const __half* Kl = Ks + kBK * kKS;
        const __half* Vs = Kl + kBK * kKS;
        const __half* Vl = Vs + kBK * kVS;

        // ---- scores of the warp's 16 rows against 32 keys
        float c1[4][4], cx[4][4];
#if defined(L32_MLA_VOLTA)
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[2], wcx[2], wcy[2];   // wcy: lo*hi (SPLITX only)
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); nvcuda::wmma::fill_fragment(wcx[1], 0.f);
        if (SPLITX) { nvcuda::wmma::fill_fragment(wcy[0], 0.f); nvcuda::wmma::fill_fragment(wcy[1], 0.f); }
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
            nvcuda::wmma::load_matrix_sync(fa, Qs + (w * 16) * kQS + 16 * ks, kQS);
            nvcuda::wmma::load_matrix_sync(fl, Ql + (w * 16) * kQS + 16 * ks, kQS);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                nvcuda::wmma::load_matrix_sync(bh, Ks + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::load_matrix_sync(bl, Kl + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::mma_sync(wc1[q], fa, bh, wc1[q]);
                nvcuda::wmma::mma_sync(wcx[q], fa, bl, wcx[q]);
                if (SPLITX) nvcuda::wmma::mma_sync(wcy[q], fl, bh, wcy[q]);
                else        nvcuda::wmma::mma_sync(wcx[q], fl, bh, wcx[q]);
            }
        }
        if (SPLITX) {   // element-wise on two fragments of one type: no layout is assumed
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < wcx[q].num_elements; ++t) wcx[q].x[t] += wcy[q].x[t];
        }
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 2 * kCwTile, wc1[0], kCwLd, nvcuda::wmma::mem_col_major);
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 2 * kCwTile + kCwTile, wc1[1], kCwLd, nvcuda::wmma::mem_col_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 2 * kCwTile, wcx[0], kCwLd, nvcuda::wmma::mem_col_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 2 * kCwTile + kCwTile, wcx[1], kCwLd, nvcuda::wmma::mem_col_major);
        __syncwarp();
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tl = g + 4 * (i & 2);                          // the pair's query row inside the warp's 16
                const int col = 8 * (n & 1) + 2 * tq + (i & 1);          // its key column inside the 16-key tile n >> 1
                c1[n][i] = c1_cw[w * 2 * kCwTile + (n >> 1) * kCwTile + col * kCwLd + tl];   // column-major: (row, col) at col * ld + row
                cx[n][i] = cx_cw[w * 2 * kCwTile + (n >> 1) * kCwTile + col * kCwLd + tl];
            }
#else
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) { c1[n][i] = 0.f; cx[n][i] = 0.f; }
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            uint32_t bh[4][2], bl[4][2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int mt = lane >> 3, key = 16 * p + 8 * (mt >> 1) + (lane & 7), dim = 16 * ks + 8 * (mt & 1);
                uint32_t r[4];
                ldsm4(r, Ks + key * kKS + dim);
                bh[2 * p][0] = r[0]; bh[2 * p][1] = r[1]; bh[2 * p + 1][0] = r[2]; bh[2 * p + 1][1] = r[3];
                ldsm4(r, Kl + key * kKS + dim);
                bl[2 * p][0] = r[0]; bl[2 * p][1] = r[1]; bl[2 * p + 1][0] = r[2]; bl[2 * p + 1][1] = r[3];
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                mma16816(c1[n], qh[ks], bh[n][0], bh[n][1]);
                mma16816(cx[n], qh[ks], bl[n][0], bl[n][1]);
                mma16816(cx[n], ql[ks], bh[n][0], bh[n][1]);
            }
        }
#endif

        // ---- online softmax (rows a: elements 0, 1 of every n-tile; rows b: 2, 3)
        float s[4][4];
        float mx_a = neg_inf, mx_b = neg_inf;
        // a tile whose every (row, key) pair is visible to all 16 rows of the warp skips the per-element mask: its last key is valid and
        // causally visible to the warp's first row (the tightest bound), and all 16 rows exist.  Warp-uniform; same score expression.
        const int t_first = row0 + w * 16, key_last = kBK * j + kBK - 1;
        const bool all_vis = key_last < nk_valid && k0 + key_last <= pos0 + t_first && t_first + 15 < N;
        if (all_vis) {
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = (c1[n][i] + cx[n][i] * kInv2048) * scale;
                    s[n][i] = v;
                    if (i & 2) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
                }
        } else {
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int key_local = kBK * j + 8 * n + 2 * tq + (i & 1);
                    const int qpos = (i & 2) ? qb_pos : qa_pos;
                    const bool vis = key_local < nk_valid && k0 + key_local <= qpos && ((i & 2) ? tb : ta) < N;
                    const float v = vis ? (c1[n][i] + cx[n][i] * kInv2048) * scale : neg_inf;
                    s[n][i] = v;
                    if (i & 2) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
                }
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        float corr_a, corr_b;
        if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : expf(m_a - mn_a);
        if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : expf(m_b - mn_b);
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float mn = (i & 2) ? mn_b : mn_a;
                const float p = (mn == neg_inf || s[n][i] == neg_inf) ? 0.0f : expf(s[n][i] - mn);
                s[n][i] = p;
                if (i & 2) ps_b += p; else ps_a += p;
            }
        l_a = l_a * corr_a + ps_a;
        l_b = l_b * corr_b + ps_b;
        m_a = mn_a;
        m_b = mn_b;

        // ---- O = O corr + P V
        // corr is exactly 1.0f for a row whose max did not move (and x * 1.0f == x), so a tile where no row of the warp moved skips the
        // 64 multiplies without changing a bit; the vote is warp-uniform, so nothing diverges around the warp-wide mma calls below
        if (__any_sync(0xffffffffu, corr_a != 1.0f || corr_b != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 16; ++i) { acc[i][0] *= corr_a; acc[i][1] *= corr_a; acc[i][2] *= corr_b; acc[i][3] *= corr_b; }
        }
#if defined(L32_MLA_VOLTA)
        __syncthreads();   // every warp has its scores in registers now: V may take the region that held them
        sts_v();
        if (j + 1 < ntiles) ldg_v(j + 1);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {   // P tiles (hi / lo): the warp's 16 rows x 32 keys, rows g and g+8 per lane
            uint32_t h2, l2;
            split2(s[n][0], s[n][1], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g) * kBK + 8 * n + 2 * tq) = l2;
            split2(s[n][2], s[n][3], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = l2;
        }
        __syncwarp();   // the warp's P tiles are complete before any lane's load_matrix_sync reads another lane's writes
        // P (hi / lo) of each 16-key half depends only on kk: load its fragments once per tile, not once per (f, e) -- 4 loads, not 32
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp[2], bq[2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            nvcuda::wmma::load_matrix_sync(bp[kk], Psh + w * 512 + 16 * kk, kBK);   // (rows = 16 keys, cols = 16 tokens)
            nvcuda::wmma::load_matrix_sync(bq[kk], Psl + w * 512 + 16 * kk, kBK);
        }
        // E9a: kPVT 16-dim tiles (16 dims x 16 tokens) per pass -- 2 kPVT independent accumulator chains in flight instead of 4, for
        // the HMMA dependency latency run 1 showed (wait stalls lead).  Each element's chain is unchanged (kk 0 then 1, the same three
        // products in the same order) and so is acc += A + X / 2048, so the result does not depend on kPVT.  TcwA / TcwX hold two
        // tiles per warp, so a pass drains in kPVT / 2 halves.  -DL32_MLA_PV_TILES=2 builds the previous two-tile loop.
        constexpr int kPVT = L32_MLA_PV_TILES;
#pragma unroll
        for (int f = 0; f < 8 / kPVT; ++f) {   // pass f: dims 16 kPVT f .. +16 kPVT, acc rows 2 kPVT f .. +2 kPVT
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc[kPVT], wtmp[kPVT], wtmq[kPVT];   // wtmq: lo*hi (SPLITX only)
#pragma unroll
            for (int e = 0; e < kPVT; ++e) {
                nvcuda::wmma::fill_fragment(wacc[e], 0.f); nvcuda::wmma::fill_fragment(wtmp[e], 0.f);
                if (SPLITX) nvcuda::wmma::fill_fragment(wtmq[e], 0.f);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int e = 0; e < kPVT; ++e) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> fa, fl;
                    nvcuda::wmma::load_matrix_sync(fa, Vs + (16 * kk) * kVS + 16 * (kPVT * f + e), kVS);   // (rows = 16 dims, cols = 16 keys)
                    nvcuda::wmma::load_matrix_sync(fl, Vl + (16 * kk) * kVS + 16 * (kPVT * f + e), kVS);
                    nvcuda::wmma::mma_sync(wacc[e], fa, bp[kk], wacc[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fa, bq[kk], wtmp[e]);
                    if (SPLITX) nvcuda::wmma::mma_sync(wtmq[e], fl, bp[kk], wtmq[e]);
                    else        nvcuda::wmma::mma_sync(wtmp[e], fl, bp[kk], wtmp[e]);
                }
            }
            if (SPLITX) {
#pragma unroll
                for (int e = 0; e < kPVT; ++e)
#pragma unroll
                    for (int t = 0; t < wtmp[e].num_elements; ++t) wtmp[e].x[t] += wtmq[e].x[t];
            }
#pragma unroll
            for (int hf = 0; hf < kPVT / 2; ++hf) {   // tiles 2 hf and 2 hf + 1 of the pass through the two Tcw slots
                __syncwarp();
                nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512, wacc[2 * hf], 16, nvcuda::wmma::mem_row_major);
                nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512 + 256, wacc[2 * hf + 1], 16, nvcuda::wmma::mem_row_major);
                nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512, wtmp[2 * hf], 16, nvcuda::wmma::mem_row_major);
                nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512 + 256, wtmp[2 * hf + 1], 16, nvcuda::wmma::mem_row_major);
                __syncwarp();
                const int i0 = 2 * kPVT * f + 4 * hf;   // a multiple of 4: (i >> 1) & 1 picks the slot
#pragma unroll
                for (int i = i0; i < i0 + 4; ++i)
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int k = ((i >> 1) & 1) * 256 + (8 * (i & 1) + 2 * tq + (jj & 1)) * 16 + g + ((jj & 2) ? 8 : 0);
                        acc[i][jj] += TcwA_cw[w * 512 + k] + kInv2048 * TcwX_cw[w * 512 + k];
                    }
            }
        }
#else
        uint32_t ph[2][4], pl[2][4];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {   // 16-key halves of the tile: n-tiles 2 kk and 2 kk + 1
            split2(s[2 * kk][0], s[2 * kk][1], ph[kk][0], pl[kk][0]);
            split2(s[2 * kk][2], s[2 * kk][3], ph[kk][1], pl[kk][1]);
            split2(s[2 * kk + 1][0], s[2 * kk + 1][1], ph[kk][2], pl[kk][2]);
            split2(s[2 * kk + 1][2], s[2 * kk + 1][3], ph[kk][3], pl[kk][3]);
        }
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {   // pairs of 8-wide d-tiles
            float tmp[2][4];
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int i = 0; i < 4; ++i) tmp[e][i] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int mt = lane >> 3, key = 16 * kk + 8 * (mt & 1) + (lane & 7), dim = 16 * dp + 8 * (mt >> 1);
                uint32_t rh[4], rl[4];
                ldsm4t(rh, Vs + key * kVS + dim);
                ldsm4t(rl, Vl + key * kVS + dim);
                mma16816(acc[2 * dp], ph[kk], rh[0], rh[1]);
                mma16816(tmp[0], ph[kk], rl[0], rl[1]);
                mma16816(tmp[0], pl[kk], rh[0], rh[1]);
                mma16816(acc[2 * dp + 1], ph[kk], rh[2], rh[3]);
                mma16816(tmp[1], ph[kk], rl[2], rl[3]);
                mma16816(tmp[1], pl[kk], rh[2], rh[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[2 * dp][i] += tmp[0][i] * kInv2048; acc[2 * dp + 1][i] += tmp[1][i] * kInv2048; }
        }
#endif
        __syncthreads();   // the stage is free for the load of tile j + 2
    }

    // ---- state out
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    if (ta < N) {
        const size_t ra = static_cast<size_t>(ta) * H + h;
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + ra * kVD + 8 * i + 2 * tq) = make_float2(acc[i][0], acc[i][1]);
        if (tq == 0) { ML[ra * 2] = m_a; ML[ra * 2 + 1] = l_a; }
    }
    if (tb < N) {
        const size_t rb = static_cast<size_t>(tb) * H + h;
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + rb * kVD + 8 * i + 2 * tq) = make_float2(acc[i][2], acc[i][3]);
        if (tq == 0) { ML[rb * 2] = m_b; ML[rb * 2 + 1] = l_b; }
    }
#endif
}

#if L32_MLA_FRAG
// ---------------------------------------------------------------------------------------------------------------- sm_70 fragment path
// Plan items E10 + C3 + E5.  The staged sm_70 kernel above round-trips every score tile (c1 / cx) and every P.V result (TcwA / TcwX) through
// shared memory because it assumes nothing about the WMMA fragment layout, and keeps Q (51 KB) in shared memory: 97 KB per block, one
// 4-warp block per SM, latency bound (V100 runs 1-2: tensor pipe ~25% active, "wait" the top stall).  Here the accumulator layout is
// known (checked on the device by mla_exp_probe70_kernel before the host picks this kernel), so
//   - E10: the scores are read straight out of the QK accumulators;
//   - C3:  O lives in eight persistent accumulator fragments (O^T tiles, 16 dims x 16 tokens) across the slab;
//   - E5:  Q is split into hi / lo planes in global memory once per prefill call (mla_exp_qsplit_kernel) and loaded from there;
// which leaves the K tile (P and V take its place after QK), the first kQSM k-steps of Q and a 256 B corr table: 48,384 B per block
// (see Attn70<4>::kSmem), so two blocks (8 warps) fit on an SM.  E17 adds an 8-warp shape (one block of 128 rows per SM, 95,744 B),
// opt-in (STRATA_L32_MLA_WARPS70=8): it shares each K / V tile between twice as many rows and holds more of Q (see Attn70), but run 5
// measured it 1-3% slower than two 4-warp blocks.
// Per element, P and O are computed by the same expressions on the same values as the staged kernel; the row sum l is added in a
// different lane grouping (the lanes own other keys of a row), so results move at ULP level.

// sm_70 WMMA f32 accumulator map: element t of lane l holds (row acc_r, col acc_c) of the 16x16 tile.  Documented by ai-bond
// (mma_m16n16k16.h, BSD-3) and consistent with CUTLASS / TurboMind / upstream's mma884; the probe checks it before it is relied on.
__device__ __forceinline__ int acc_r(int l, int t) { return (l & 1) + ((l >> 4) & 1) * 4 + ((l >> 2) & 1) * 8 + (t & 2); }
__device__ __forceinline__ int acc_c(int l, int t) { return (l & 10) + (t & 1) + (t & 4); }
// sm_70 WMMA half matrix_a row_major map (run 7's layout dump): lane l holds all 16 columns of row a_row(l), element t = column t;
// lanes l and l ^ 8 hold the same row.  Note a_row(l) = acc_r(l, 0) + 2 ((l >> 1) & 1): the A rows are the accumulator's rows.
__device__ __forceinline__ int a_row(int l) { return (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4; }
// sm_70 WMMA half matrix_b col_major map (run 7's dump): lane l holds all 16 rows (k) of column b_col(l), element t = row t; lanes l and
// l ^ 4 hold the same column.  In memory both maps read 16 contiguous halves at (row or column) * ld.
__device__ __forceinline__ int b_col(int l) { return (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4; }

// one warp; *ok_out = 1 when a tile loaded with load_matrix_sync AND two mma_sync results follow acc_r / acc_c on every lane, a
// matrix_a row_major fragment follows a_row (E11 / E21 build A fragments by hand) and a matrix_b col_major one follows b_col (E22)
__global__ void mla_exp_probe70_kernel(int* __restrict__ ok_out) {
#if defined(L32_MLA_VOLTA)
    __shared__ float pr[256];
    __shared__ __half ar[256], br[256], ac[256], bc[256], ai[256];
    const int lane = threadIdx.x;
    for (int e = lane; e < 256; e += 32) {
        const int r = e >> 4, c = e & 15;
        ai[e] = __int2half_rn(e);   // exact in fp16
        pr[e] = static_cast<float>(e);
        ar[e] = __float2half(c == 0 ? static_cast<float>(r) : 0.f);   // A[r][0] = r, B[0][c] = 1   ->  (A B)[r][c] = r
        br[e] = __float2half(r == 0 ? 1.f : 0.f);
        ac[e] = __float2half(c == 0 ? 1.f : 0.f);                       // A[r][0] = 1, B[0][c] = c   ->  (A B)[r][c] = c
        bc[e] = __float2half(r == 0 ? static_cast<float>(c) : 0.f);
    }
    __syncwarp();
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fp, fr, fc;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb;
    nvcuda::wmma::load_matrix_sync(fp, pr, 16, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::fill_fragment(fr, 0.f);
    nvcuda::wmma::fill_fragment(fc, 0.f);
    nvcuda::wmma::load_matrix_sync(fa, ar, 16);
    nvcuda::wmma::load_matrix_sync(fb, br, 16);
    nvcuda::wmma::mma_sync(fr, fa, fb, fr);
    nvcuda::wmma::load_matrix_sync(fa, ac, 16);
    nvcuda::wmma::load_matrix_sync(fb, bc, 16);
    nvcuda::wmma::mma_sync(fc, fa, fb, fc);
    bool ok = fp.num_elements == 8;
    for (int t = 0; t < 8 && t < fp.num_elements; ++t) {
        ok = ok && fp.x[t] == static_cast<float>(acc_r(lane, t) * 16 + acc_c(lane, t));
        ok = ok && fr.x[t] == static_cast<float>(acc_r(lane, t));
        ok = ok && fc.x[t] == static_cast<float>(acc_c(lane, t));
    }
    nvcuda::wmma::load_matrix_sync(fa, ai, 16);
    ok = ok && fa.num_elements == 16;
    for (int t = 0; t < 16 && t < fa.num_elements; ++t) ok = ok && __half2int_rn(fa.x[t]) == a_row(lane) * 16 + t;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fbc;
    nvcuda::wmma::load_matrix_sync(fbc, ai, 16);   // element (k, n) at ai[16 n + k] = 16 n + k
    ok = ok && fbc.num_elements == 16;
    for (int t = 0; t < 16 && t < fbc.num_elements; ++t) ok = ok && __half2int_rn(fbc.x[t]) == b_col(lane) * 16 + t;
    ok = __all_sync(0xffffffffu, ok);
    if (lane == 0) *ok_out = ok ? 1 : 0;
#else
    if (threadIdx.x == 0) *ok_out = 0;
#endif
}

// Q fp32 [N][H][192] -> hi / lo fp16 planes (rows N .. Npad-1 zero), the same split2 / clamp as the staged kernel's Q staging, so the
// fragments loaded from here hold the same bits.  grid (Npad, H), 96 threads (one dim pair each)
// Layout (E18): [H][Npad / 16][12 k-steps][16 rows][16 dims], i.e. every 16 x 16 fragment tile is 512 contiguous bytes.  A row-major
// [H][Npad][192] plane put each of a fragment's 16 rows in its own 128 B line, so every Q fragment load from global memory made 16 L1
// tag lookups for 256 useful bytes; run 5's source-level profile charged ~13% of the kernel's stall samples to "lg throttle" on those
// loads and ~9% to the MMAs waiting for them.  In tile order a fragment load touches 4 lines.  A 16-row block starts at the same offset
// as before ((h Npad + t0) 192 halves), so only the order inside a block changes.
__device__ __forceinline__ size_t qtile_off(int h, int Npad, int t, int d) {
    return (static_cast<size_t>(h) * Npad + (t & ~15)) * kQK + (d >> 4) * 256 + (t & 15) * 16 + (d & 15);
}
__global__ void mla_exp_qsplit_kernel(const float* __restrict__ q, __half* __restrict__ Qhi, __half* __restrict__ Qlo, int N, int Npad, int H) {
    const int t = blockIdx.x, h = blockIdx.y, d = 2 * static_cast<int>(threadIdx.x);
    float2 v = make_float2(0.f, 0.f);
    if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
    v.x = sat_f16_split(v.x);
    v.y = sat_f16_split(v.y);
    uint32_t hi, lo;
    split2(v.x, v.y, hi, lo);
    const size_t o = qtile_off(h, Npad, t, d);   // d even: d and d + 1 share a 16-dim block
    *reinterpret_cast<uint32_t*>(Qhi + o) = hi;
    *reinterpret_cast<uint32_t*>(Qlo + o) = lo;
}

// Shared memory of the fragment kernel, two shapes (E17):
//   4 warps (64 rows), two blocks per SM, <= 48 KB each; 8 warps (128 rows), one block per SM, <= 96 KB.
//   region A  [Ks | Kl] during QK, then [Vs | Vl] during P.V (E11: 18,432 B with the 144-half V stride; P stays in registers), the
//             24,576 B of K for either shape (E22: unpadded rows; 25,600 B with -DL32_MLA_KSWZ=0).  With -DL32_MLA_PREG=0:
//             [Psh | Psl | Vs | Vl], 4 warps 8,192 + 17,408 = 25,600 B, 8 warps 16,384 + 17,408 = 33,792 B (P is per warp, K and V
//             are shared by every warp of the block);
//   Q tiles   the first kQSM k-steps of Q (hi + lo, 16 rows per warp), staged once per block: their QK loads stop going to global
//             memory, where run 3 measured Q as the DRAM traffic (re-read every key tile, ~47% of DRAM peak);
//   corr      [WARPS][16] floats (the O^T path only: not allocated with E11).
// 4 warps with E11 + E21 + E22: 24,576 + 24,576 (kQSM 6, unpadded) = 49,152 B, exactly the half of the SM's 98,304 B that keeps two
// blocks per SM (Volta reserves no shared memory per block; the host prints the occupancy it gets).
// -DL32_MLA_QSM=0..6 sets kQSM of the 4-warp shape (0: every Q k-step from global, as in run 3; 6 needs the unpadded E22 rows, so it is
// the default only with E11, E21 and E22 on, 5 otherwise), -DL32_MLA_QSM8=0..8 the 8-warp one (8, unpadded: 90,112 B, likewise the
// default only with E11, E21 and E22 on, 7 otherwise).
// The 8-warp shape loads each K / V tile once for 128 rows instead of 64 (half the K / V traffic per row), keeps 7 of Q's 12 k-steps in
// shared memory instead of 5, and its smaller per-thread share of a tile leaves the registers for K to come through registers one tile
// ahead (C4 + E12, -DL32_MLA_KPREF8=1; off by default since run 5 found it spills).  Every warp's arithmetic is the 4-warp kernel's,
// in the same order.
#ifndef L32_MLA_QSM
#define L32_MLA_QSM ((L32_MLA_PREG != 0 && L32_MLA_QSWZ != 0 && L32_MLA_KSWZ != 0) ? 6 : 5)   // expanded where used: the switches below
#endif
#ifndef L32_MLA_QSM8
#define L32_MLA_QSM8 (L32_MLA_KVSEP != 0 ? 6 : (L32_MLA_PREG != 0 && L32_MLA_QSWZ != 0 && L32_MLA_KSWZ != 0) ? 8 : 7)   // expanded where used
#endif
#ifndef L32_MLA_KPREF8
#define L32_MLA_KPREF8 1   // run 5 spilled with it (STACK 8); run 11 (kQSM 8, E22-E25): STACK 0 and the fastest line, so on
#endif
// E19: O / l state rows staged through shared memory at the start and end of a slab, so global O traffic is whole 512 B rows of
// float4 instead of scattered 4 B accesses at half sector efficiency (run 5: ~4% of stall samples).  Row stride 132 floats (16 B
// aligned).  Used when region A + the Q tiles hold WARPS x 16 rows of it (not with -DL32_MLA_QSM=0 on 4 warps).
constexpr int kOSLd = kVD + 4;
// E11: P made in registers from the score accumulators (shuffles into matrix_a row_major fragments, map a_row) and O kept token-major
// (O = P V, rows = tokens, the score rows: the O rescale is lane-local, no corr table).  P no longer passes through shared memory, so
// V gets a 144-half row stride: as a row_major matrix_b it is then free of bank conflicts (136 gave run 6's 2-way conflicts on the V
// loads, but 144 did not fit next to P).  -DL32_MLA_PREG=0 builds the P-through-shared-memory, O^T path of runs 3-7.
#ifndef L32_MLA_PREG
#define L32_MLA_PREG 1
#endif
// E21: the Q tiles' rows 8-15 rotated by 4 chunks of 16 B (mod the row's 2 kQSM + 1 chunks) and loaded by hand along a_row.  With any
// plain stride, rows r and r + 8 of a matrix_a load share a bank group (they are in one 8-lane phase), which load_matrix_sync cannot
// avoid.  -DL32_MLA_QSWZ=0 keeps plain rows and load_matrix_sync.
#ifndef L32_MLA_QSWZ
#define L32_MLA_QSWZ 1
#endif
// E22: K tile rows unpadded (192 halves = 384 B = 24 chunks of 16 B) with row r's chunks XOR-swizzled by r & 7 (a bijection inside each
// aligned group of 8 chunks), and the QK matrix_b col_major K fragments loaded by hand: lane l holds key row b_col(l), dims 16 ks .. +15,
// i.e. two 16 B chunks.  A load phase (8 lanes) reads 4 distinct key rows, r & 7 distinct, so 4 distinct bank groups; the stores'
// phases cover 8 consecutive chunks of one row.  This frees 1 KB of K padding; with E21's tiles unpadded too (even kQSM: chunk c of
// row r XOR ((r >> 1) & 1 | (r >> 2) & 2), which gives every 8-lane phase of the a_row loads 8 distinct bank groups at a 12-chunk
// stride, and also removes the 2-way conflicts run 8 found on E21's rotation where it wrapped, chunks 7-9) and no corr table (E11),
// the 4-warp shape fits a sixth Q k-step in shared memory.  Same bits.  -DL32_MLA_KSWZ=0 restores the padded K rows (kKS) and
// load_matrix_sync, and kQSM 5 with E21's rotated rows.
#ifndef L32_MLA_KSWZ
#define L32_MLA_KSWZ 1
#endif
// E23 (E23b since run 9): the global loads of the first L32_MLA_KEARLY of each thread's K(j + 1) chunks per plane (4 warps: 0..6) are
// issued right after the last P.V(j) MMAs, before the closing barrier, and stored at the top of tile j + 1 (run 8: the K stores at the
// loop top waited on their own loads, ~4.3% of stall samples, plus ~1.6% lg throttle, with nothing to overlap them).  The other chunks
// are loaded at the loop top as before (C4a).  Each early chunk costs 8 registers (hi + lo) from the last P.V pass to the next loop
// top.  Run 9: all 6 (48 registers) spilled <4, false> (STACK 136, ~35% slower), so the default is 0 (run 9's head) and run 10 sweeps
// smaller counts.  The early chunks of K(0) are loaded with V(0) before the loop.
#ifndef L32_MLA_KEARLY
#define L32_MLA_KEARLY 0
#endif
static_assert(L32_MLA_KEARLY >= 0, "L32_MLA_KEARLY counts K chunks per plane per thread (0 = all at the loop top)");
// E26 (opt-in): K / V tile loads with ld.global.cg (L2 only) instead of the read-only L1 path.  K / V stream through once per block
// per tile (~40 KB per tile per block), so through L1 they mostly evict the Q k-steps that QK re-reads from global memory every
// tile (run 10: ~4.5% of stall samples on MMAs waiting for those).  Same bits.
#ifndef L32_MLA_KVCG
#define L32_MLA_KVCG 0
#endif
// E27 (opt-in): the 4-warp QK interleave of the 8-warp shape (both key blocks' K fragments first, then the MMAs alternating between
// accumulators: no two dependent MMAs back to back).  16 more registers live during QK.  Same bits.
#ifndef L32_MLA_ILV4
#define L32_MLA_ILV4 0
#endif
// E32: the QK interleave on the 8-warp shape.  Off by default since run 12 (39.37 ms without it against 39.94 with it at slab 4,096:
// 1.4% faster, exact; the 16 registers of the second key block's K fragments cost more than the back-to-back MMAs they avoid).
// -DL32_MLA_ILV8=1 turns it back on.
#ifndef L32_MLA_ILV8
#define L32_MLA_ILV8 0
#endif
// E29 (sweep): -DL32_MLA_QKUNR=n unrolls QK's shared-memory and global k-step loops n at a time instead of fully (12 k-steps x 2 key
// blocks x 3 MMAs of 16 HMMA each: ~1,850 SASS instructions per tile), for instruction-cache misses (run 10: no_inst ~7% at 4 warps,
// run 11: 3.4% at 8).  0 = fully unrolled.  Same MMAs in the same order: same bits.
#ifndef L32_MLA_QKUNR
#define L32_MLA_QKUNR 0
#endif
constexpr int kQKUnroll70 = L32_MLA_QKUNR > 0 ? L32_MLA_QKUNR : 1;
// E30 (sweep, 8 warps): separate K and V regions.  Region A held K during QK and V during P.V, which costs 4 barriers per tile (K
// visible / K reads done / V visible / V reads done); run 11's 8-warp line spent 5.9% of its stall samples at barriers, one block per
// SM covering none of it.  With K (24,576 B) and V (18,432 B) side by side, K(j + 1) and V(j + 1) are loaded into registers after
// softmax(j), fly during the P build and P.V(j), and are stored after the closing barrier: 2 barriers per tile, and no register
// prefetch is held through QK.  The cost: Q keeps 6 k-steps in shared memory instead of 8 (92,160 B), 2 more from global.  Requires
// E11 (-DL32_MLA_PREG=1).  Same bits.  Default since run 14 (with E36 = 1: run 13's fastest byte-identical line, 38.40 ms vs 39.46,
// STACK 0); -DL32_MLA_KVSEP=0 restores the shared K / V region.
#ifndef L32_MLA_KVSEP
#define L32_MLA_KVSEP (L32_MLA_PREG != 0 ? 1 : 0)
#endif
// E31 (sweep): the global Q k-steps loaded by hand along a_row (two 16 B __ldg per plane, the read-only path) instead of
// load_matrix_sync's generic loads (run 11: lg throttle 2.8% on them).  Same bits.
#ifndef L32_MLA_QLDG
#define L32_MLA_QLDG 0
#endif
// E33 (sweep): V dim-major.  The projection writes the V planes of the fragment path as [H][S / 32][128 dims][32 keys] (staged and sm_80+
// paths keep [H][S][128]), V tiles sit in shared memory as 128 unpadded rows of 32 keys (chunk c of dim row r at c ^ ((r >> 1) & 1):
// conflict-free for both the stores and the loads), and P.V's V operand is a matrix_b col_major fragment loaded by hand like K's (E22):
// lane l holds dim row 16 e + b_col(l), keys 16 kk .. +15, two 16 B loads per fragment instead of load_matrix_sync's four 8 B row_major
// loads (run 12: 128 LDS.64 per warp and tile, 2.8% of stall samples, mostly MIO).  16,384 B of V instead of 18,432.  Same products in
// the same k order; expected same bits (the HMMA reads its B operand in .COL instead of .ROW mode; the gate checks it).
#ifndef L32_MLA_VT
#define L32_MLA_VT 0
#endif
// E34 (opt-in, changes results): softmax in base 2.  log2(e) is folded into the score scale, the running max m is kept (and stored in
// ML between slabs, which only this kernel reads back) in log2 units, the max is taken on the unscaled scores, and
// p = ex2.approx.ftz(fma(s, scale log2 e, -m)): one FFMA and one MUFU.EX2 per element instead of the FMUL and the ~8-instruction
// accurate expf (18 exponentials per warp and tile, ~130 instructions of ~3,300).  ex2.approx is within 2 ulp; the moved bits are
// ULP-level, so it needs a new golden file (docs/V100_CLAUDE_FIXES_TESTING.md section 24) before it can be the default.
#ifndef L32_MLA_EXP2
#define L32_MLA_EXP2 0
#endif
// E35 (sweep): the per-block prologue's global loads overlapped.  The Q tile loads, K(0)'s register chunks and V(0) are issued before
// the O state is staged, and the Q tiles are stored after the staging barrier (run 12: the prologue's two load-then-store phases were
// ~8.8% of stall samples at 8 warps, one block per SM covering none of it).  Up to ~100 more registers live during the staging.  Same
// bits.
#ifndef L32_MLA_PROLOG
#define L32_MLA_PROLOG 0
#endif
// E36 (sweep, with E30): shorter register live ranges for the separate-K/V prefetch (run 12: E30 halved the barrier stalls but spilled,
// STACK 44).  1: V(j + 1)'s loads are issued after the first P.V pass instead of after softmax; 2: K(j + 1)'s too.  Same bits.
// Default 1 since run 14 (run 13: 1 removed E30's spill and was the fastest line; 2 was 0.6% slower).
#ifndef L32_MLA_KVLATE
#define L32_MLA_KVLATE 1
#endif
// E37 (sweep, with E30): ping-pong.  All 8 warps meet at two block barriers per tile, so they run softmax and the P build at the same
// time and the tensor pipe idles there (run 13, kvsepl1: tensor pipe active 56.9%, ~20% of stall samples in the softmax / P build
// stretch with no HMMA in flight; two warps per scheduler cannot cover it).  With E37 the block barriers inside the tile loop go.  The
// warps form two groups of 4, the leaders and the loaders (warps 4-7, or the odd warps with -DL32_MLA_PPG=1), which hand the K and V
// regions over with named barriers (bar.arrive by one group, bar.sync by the other, 256 threads):
//   K(j + 1): each thread still loads its own E30 chunks after softmax(j).  The loaders store theirs after their P build, once the
//     leaders are done reading K(j) (KD0); the leaders store theirs after their P.V(j), once the loaders are done reading K(j) (KD1).
//     KR0 / KR1: each group's half is stored; the other group waits on it at the top of tile j + 1 (which also shows a group its own
//     half: the barrier completes only when all of its threads arrive).
//   V(j + 1): the loaders move all of it (twice the chunks per thread), loaded after their first P.V(j) pass and stored after their
//     P.V(j), once the leaders are done reading V(j) (VD); the leaders wait on it before P.V(j + 1) (VR).
// No barrier makes the leaders wait on a later phase of the loaders, and the loaders do a little more per tile, so they fall behind by
// up to one P.V phase and stay there: one group's softmax runs while the other's MMAs issue.  -DL32_MLA_PP=2 also starts the loaders'
// first QK only after the leaders' (the lag from the start).  Each scheduler holds warps w and w + 4 (or w and w + 1, which
// -DL32_MLA_PPG=1 assumes), one from each group.  The arithmetic of every warp is unchanged: same bits.
#ifndef L32_MLA_PP
#define L32_MLA_PP 0
#endif
#ifndef L32_MLA_PPG
#define L32_MLA_PPG 0
#endif
// E38 (sweep): the P build's shuffles from a lane to itself (x = y = 0: 8 of the 32 SHFL per warp and tile) become register copies of
// the value the lane would have sent itself.  Same bits.
#ifndef L32_MLA_NOSELF
#define L32_MLA_NOSELF 0
#endif
__device__ __forceinline__ void bar_sync_n(int id, int n) {   // E37: named barrier, n threads (a multiple of 32)
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive_n(int id, int n) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ float ex2_approx(float x) {   // E34: MUFU.EX2; ex2(-inf) = +0, as expf(-inf)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint4 ldg_kv(const __half* p) {
#if L32_MLA_KVCG
    return __ldcg(reinterpret_cast<const uint4*>(p));
#else
    return __ldg(reinterpret_cast<const uint4*>(p));   // ld.global.nc, the read-only path the __restrict__ loads took
#endif
}
constexpr bool kPreg70 = L32_MLA_PREG != 0;
constexpr int kVS70 = kPreg70 ? kVD + 16 : kVS;   // V row stride (halves) in the fragment kernel: 288 B = 72 words, 8 mod 32
constexpr int kKS70 = L32_MLA_KSWZ ? kQK : kKS;   // K row stride (halves) in the fragment kernel (E22)
constexpr size_t kKRegion70 = 2 * kBK * kKS70 * sizeof(__half);
constexpr bool kVt70 = L32_MLA_VT != 0 && kPreg70;                 // E33 (needs E11's matrix_b V operand)
constexpr int kVPlane70 = kVt70 ? kVD * kBK : kBK * kVS70;         // halves of one V plane in shared memory
static_assert(L32_MLA_VT == 0 || kPreg70, "E33 (L32_MLA_VT) needs E11 (L32_MLA_PREG=1)");
static_assert(L32_MLA_KVLATE >= 0 && L32_MLA_KVLATE <= 2, "L32_MLA_KVLATE must be 0, 1 or 2");
static_assert(L32_MLA_QSM >= 0 && L32_MLA_QSM <= 6, "L32_MLA_QSM must be 0..6 (6 only with unpadded K and Q tiles, see E22)");
static_assert(L32_MLA_QSM8 >= 0 && L32_MLA_QSM8 <= 8, "L32_MLA_QSM8 must be 0..8");
static_assert(L32_MLA_KVSEP == 0 || kPreg70, "E30 (L32_MLA_KVSEP) needs E11 (L32_MLA_PREG=1)");
static_assert(L32_MLA_PP == 0 || L32_MLA_KVSEP != 0, "E37 (L32_MLA_PP) needs E30 (L32_MLA_KVSEP=1)");
template <int WARPS>
struct Attn70 {
    static constexpr int kQSM = WARPS == 8 ? L32_MLA_QSM8 : L32_MLA_QSM;   // k-steps 0 .. kQSM-1 come from shared memory (E20)
    static constexpr bool kQXor = L32_MLA_QSWZ != 0 && L32_MLA_KSWZ != 0 && kQSM % 2 == 0;   // E22: unpadded, XOR-swizzled Q tile rows
    static constexpr bool kQX8 = kQXor && (2 * kQSM) % 8 == 0;   // row of a multiple of 8 chunks: XOR over 8 chunks (else over 4)
    static constexpr int kQSLd = 16 * kQSM + (kQXor ? 0 : 8);   // row stride (halves) of a warp's Q tile: 192 B at kQSM = 6, 256 B at 8
    static constexpr size_t kQTileBytes = kQSM > 0 ? static_cast<size_t>(WARPS) * 2 * 16 * kQSLd * sizeof(__half) : 0;
    static constexpr size_t kPVBytes = ((kPreg70 ? 0 : 2 * WARPS * 16 * kBK) + 2 * kVPlane70) * sizeof(__half);   // [P +] V
    static constexpr bool kKVSep = WARPS == 8 && L32_MLA_KVSEP != 0 && kPreg70;   // E30: K and V side by side, 2 barriers per tile
    static constexpr bool kPP = kKVSep && L32_MLA_PP != 0;                          // E37: ping-pong groups, named barriers
    static constexpr size_t kVBytes70 = 2 * kVPlane70 * sizeof(__half);
    static constexpr size_t kRegionA = kKVSep ? kKRegion70 + kVBytes70 : (kPVBytes > kKRegion70 ? kPVBytes : kKRegion70);
    static constexpr size_t kCorrBytes = kPreg70 ? 0 : WARPS * 16 * sizeof(float);
    static constexpr size_t kSmem = kRegionA + kQTileBytes + kCorrBytes;   // 4 warps 49,152 B (E22); 8 warps 90,112 B (kQSM 8), 92,160 B (E30)
    static constexpr int kVPer = kBK * 16 / (32 * WARPS), kKPer = kBK * 24 / (32 * WARPS);   // 16 B chunks per thread per plane
    static constexpr bool kPrefK = WARPS == 8 && L32_MLA_KPREF8 != 0 && !kKVSep;   // K through registers one tile ahead
    // K chunks per plane per thread that reach shared memory through rk_ / rl_ (loaded during the previous tile); the rest are loaded at
    // the loop top.  kPrefK: all, issued after sts_v.  E30: all, issued after softmax.  E23b: L32_MLA_KEARLY, after the last P.V MMAs.
    static constexpr int kKE = (kPrefK || kKVSep) ? kKPer : (L32_MLA_KEARLY < kKPer ? L32_MLA_KEARLY : kKPer);
    static constexpr bool kKEarly = !kPrefK && !kKVSep && kKE > 0;
    // QK: both key tiles' B fragments first, then the MMAs interleaved (8 warps unless -DL32_MLA_ILV8=0; E27 on 4 warps)
    static constexpr bool kIlv = WARPS == 8 ? L32_MLA_ILV8 != 0 : L32_MLA_ILV4 != 0;
    static constexpr bool kOStage = kRegionA + kQTileBytes >= static_cast<size_t>(WARPS) * 16 * kOSLd * sizeof(float);   // E19
};
static_assert(Attn70<4>::kRegionA == kKRegion70 || !kPreg70, "4 warps: V must fit in the K region");
static_assert(Attn70<4>::kSmem <= 48 * 1024, "the 4-warp fragment kernel must keep two blocks per SM");
static_assert(Attn70<8>::kSmem <= 96 * 1024, "the 8-warp fragment kernel must fit the 96 KB of a Volta SM");
static_assert(Attn70<4>::kVPer * 32 * 4 == kBK * 16 && Attn70<8>::kKPer * 32 * 8 == kBK * 24, "tile chunks must split evenly over the threads");
static_assert(L32_MLA_QSM == 0 || Attn70<4>::kOStage, "4 warps: E19 staging must fit in region A + the Q tiles");

// grid (Npad / (16 WARPS), H), 32 WARPS threads (WARPS warps of 16 query rows).  SPLITX as in mla_exp_attn_kernel (E9b).
template <int WARPS, bool SPLITX>
__global__ void __launch_bounds__(32 * WARPS, 8 / WARPS) mla_exp_attn70_kernel(const __half* __restrict__ Qhi, const __half* __restrict__ Qlo, int Npad, const __half* __restrict__ Khi,
                                                                const __half* __restrict__ Klo, const __half* __restrict__ Vhi, const __half* __restrict__ Vlo,
                                                                float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S, int nk_valid,
                                                                int first, float scale) {
#if defined(L32_MLA_VOLTA)
    using C = Attn70<WARPS>;
    constexpr int kQSM = C::kQSM, kQSLd = C::kQSLd, kVPer = C::kVPer, kKPer = C::kKPer;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ks = reinterpret_cast<__half*>(smem_raw);             // region A during QK (rows of kKS70 halves, E22 swizzle: kchunk)
    __half* Kl = Ks + kBK * kKS70;
    __half* Psh = Ks;                                             // region A during P.V: [P (hi / lo), unless E11] then V (hi / lo)
    __half* Psl = Psh + WARPS * 16 * kBK;
    __half* Vs = C::kKVSep ? Ks + 2 * kBK * kKS70 : kPreg70 ? Ks : Psl + WARPS * 16 * kBK;   // E30: V after K
    __half* Vl = Vs + kVPlane70;
    __half* Qt = reinterpret_cast<__half*>(smem_raw + C::kRegionA);   // [WARPS][hi, lo][16][kQSLd]: Q k-steps 0 .. kQSM-1 (E20)
    float* corr_sh = reinterpret_cast<float*>(smem_raw + C::kRegionA + C::kQTileBytes);   // [WARPS][16]: every token's corr (O^T only)
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h = blockIdx.y, row0 = static_cast<int>(gridDim.x - 1 - blockIdx.x) * 16 * WARPS;   // longest blocks first (C5)
    if (row0 >= N) return;
    const int t_last = min(N - 1, row0 + 16 * WARPS - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);
    const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    if (ntiles == 0 && !first) return;
    const int t_first = row0 + w * 16;
    // score layout: this lane holds rows r0 and r0 + 2 of the warp's 16; lanes l, l^2, l^8, l^10 share them (4 keys each per 16-key tile)
    const int r0 = acc_r(lane, 0);
    const int ta = t_first + r0, tb = ta + 2;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const bool owner = (lane & 10) == 0;   // one lane per row pair writes m / l / corr
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));
    const __half* qh = Qhi + (static_cast<size_t>(h) * Npad + t_first) * kQK;   // the warp's 16-row block: 12 tiles of 16 x 16 (E18)
    const __half* ql = Qlo + (static_cast<size_t>(h) * Npad + t_first) * kQK;
    __half* qth = Qt + w * 2 * 16 * kQSLd;   // this warp's Q tiles (hi, then lo)
    __half* qtl = qth + 16 * kQSLd;
    float* ostage = reinterpret_cast<float*>(smem_raw) + w * 16 * kOSLd;   // E19: this warp's O rows, staged (region A + Q tiles)
    // Q tile chunk map.  E22 (even kQSM): chunk c of row r at c ^ f(r), f(r) = (r >> 1) & 1 | (r >> 2) & 2, a bijection inside each
    // aligned group of 4 chunks.  E21 (odd kQSM, or -DL32_MLA_KSWZ=0): rows 8-15 rotated by 4 chunks of 16 B (a bijection on the row's
    // kQRowC chunks, padding chunk included).
    constexpr int kQRowC = kQSLd / 8 > 0 ? kQSLd / 8 : 1;
    auto qchunk = [&](int r, int c) -> int {
        if (C::kQX8) return c ^ ((r & 3) | ((r >> 1) & 4));            // 16-chunk rows (kQSM 8): 8 rows per phase, 8 groups
        if (C::kQXor) return c ^ (((r >> 1) & 1) | ((r >> 2) & 2));
        return L32_MLA_QSWZ ? (c + 4 * ((r >> 3) & 1)) % kQRowC : c;
    };
    // K tile chunk map (E22): chunk c of key row r at c ^ (r & 7)
    auto kchunk = [&](int r, int c) -> int { return L32_MLA_KSWZ ? c ^ (r & 7) : c; };
    constexpr bool kExp2 = L32_MLA_EXP2 != 0;
    const float sc2 = scale * 1.44269504088896341f;   // E34: scale log2(e); scores, m and mu in log2 units
    const int arow = a_row(lane);   // the Q row (and, with E11, the P row) this lane's matrix_a fragments hold
    const int bcol = b_col(lane);   // the key row (of each 16-key block) this lane's QK matrix_b fragments hold (E22)

    // V through registers one tile ahead.  K: chunks 0 .. kKE-1 through registers loaded during the previous tile (E23b after its P.V
    // MMAs, or with kPrefK after sts_v), chunks kKE .. kKPer-1 with all loads issued before the stores at the loop top (C4a)
    uint4 rv_[kVPer], rw_[kVPer];
    auto ldg_v = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < kVPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            rv_[k] = ldg_kv(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw_[k] = ldg_kv(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto sts_v = [&]() {   // the global tile is 512 contiguous chunks per plane in either layout; E33 rows are dims, not keys
#pragma unroll
        for (int k = 0; k < kVPer; ++k) {
            const int u = tid + 32 * WARPS * k;
            const int o = kVt70 ? (u >> 2) * kBK + 8 * ((u & 3) ^ ((u >> 3) & 1)) : (u >> 4) * kVS70 + (u & 15) * 8;
            *reinterpret_cast<uint4*>(Vs + o) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + o) = rw_[k];
        }
    };
    constexpr int kKE = C::kKE;
    constexpr int kKVLate = C::kKVSep ? L32_MLA_KVLATE : 0;   // E36
    uint4 rk_[kKE > 0 ? kKE : 1], rl_[kKE > 0 ? kKE : 1];   // K(j + 1)'s first kKE chunks, in flight across the end of tile j
    auto ldg_k = [&](int j) {   // chunks 0 .. kKE-1 into registers
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kQK;
#pragma unroll
        for (int k = 0; k < kKE; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            rk_[k] = ldg_kv(Khi + b + static_cast<size_t>(r) * kQK + c * 8);
            rl_[k] = ldg_kv(Klo + b + static_cast<size_t>(r) * kQK + c * 8);
        }
    };
    auto ld_k = [&](int j) {   // loop top: chunks kKE .. kKPer-1 from global (all issued first), then every chunk into shared memory
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kQK;
        uint4 kh[kKPer], kl[kKPer];
#pragma unroll
        for (int k = kKE; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            kh[k] = ldg_kv(Khi + b + static_cast<size_t>(r) * kQK + c * 8);
            kl[k] = ldg_kv(Klo + b + static_cast<size_t>(r) * kQK + c * 8);
        }
#pragma unroll
        for (int k = 0; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            *reinterpret_cast<uint4*>(Ks + r * kKS70 + 8 * kchunk(r, c)) = k < kKE ? rk_[k < kKE ? k : 0] : kh[k];
            *reinterpret_cast<uint4*>(Kl + r * kKS70 + 8 * kchunk(r, c)) = k < kKE ? rl_[k < kKE ? k : 0] : kl[k];
        }
    };
    // E37: the loader group's V copies.  gt = thread index inside the group (16 WARPS threads), twice the chunks per thread of the
    // block-wide copies; same global and shared offsets.
    constexpr bool kPP = C::kPP;
    constexpr bool kPPLag = kPP && L32_MLA_PP >= 2;
    constexpr int kGT = 16 * WARPS;   // threads per group
    const bool g1 = L32_MLA_PPG ? (w & 1) != 0 : w >= WARPS / 2;
    const int gt = L32_MLA_PPG ? (w >> 1) * 32 + lane : tid - kGT;
    constexpr int kVPer1 = kPP ? 2 * kVPer : 1;
    uint4 rv1_[kVPer1], rw1_[kVPer1];
    auto ldg_v1 = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < kVPer1; ++k) {
            const int u = gt + kGT * k, r = u >> 4, c = u & 15;
            rv1_[k] = ldg_kv(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw1_[k] = ldg_kv(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto st_v1 = [&]() {
#pragma unroll
        for (int k = 0; k < kVPer1; ++k) {
            const int u = gt + kGT * k;
            const int o = kVt70 ? (u >> 2) * kBK + 8 * ((u & 3) ^ ((u >> 3) & 1)) : (u >> 4) * kVS70 + (u & 15) * 8;
            *reinterpret_cast<uint4*>(Vs + o) = rv1_[k];
            *reinterpret_cast<uint4*>(Vl + o) = rw1_[k];
        }
    };
    constexpr int kBarKD0 = 1, kBarKD1 = 2, kBarKR0 = 3, kBarKR1 = 4, kBarVD = 5, kBarVR = 6;   // E37 (0 is __syncthreads)
    constexpr int kBlk = 32 * WARPS;
    // QK's K fragment (matrix_b col_major, rows = 16 dims of k-step ks, cols = keys 16 q .. +15).  E22: by hand, the two swizzled chunks
    // of key row 16 q + bcol (same bits as load_matrix_sync on padded rows); else load_matrix_sync.
    using KFrag = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major>;
    auto ld_kb = [&](KFrag& f, const __half* plane, int q, int ks) {
        if (L32_MLA_KSWZ) {
            const int kr = 16 * q + bcol;
            const __half* row = plane + kr * kKS70;
            reinterpret_cast<uint4*>(&f.x[0])[0] = *reinterpret_cast<const uint4*>(row + 8 * kchunk(kr, 2 * ks));
            reinterpret_cast<uint4*>(&f.x[0])[1] = *reinterpret_cast<const uint4*>(row + 8 * kchunk(kr, 2 * ks + 1));
        } else {
            nvcuda::wmma::load_matrix_sync(f, plane + 16 * q * kKS70 + 16 * ks, kKS70);
        }
    };
    // O: oacc[d] element e = (token t_first + o_tok(e), dim 16 d + o_dim(e)); token-major with E11 (the score rows), else O^T
    auto o_tok = [&](int e) { return kPreg70 ? acc_r(lane, e) : acc_c(lane, e); };
    auto o_dim = [&](int e) { return kPreg70 ? acc_c(lane, e) : acc_r(lane, e); };
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> oacc[8];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;   // l: this lane's partial sum (the four lanes' sum is the row's)
#pragma unroll
    for (int d = 0; d < 8; ++d) nvcuda::wmma::fill_fragment(oacc[d], 0.f);
    // Q tile chunk u (of 2 x 16 rows x 2 kQSM per warp): source in the global tile planes, destination in the warp's swizzled tiles
    constexpr int kQRowCh = kQSM > 0 ? 2 * kQSM : 1;   // 16 B chunks per row of one plane: 2 per k-step
    constexpr int kQChunks = 16 * kQRowCh;             // per plane
    constexpr int kQPer = 2 * kQChunks / 32;           // per lane
    static_assert(2 * kQChunks % 32 == 0, "the Q tile copy must split evenly over the warp");
    auto q_src = [&](int u) -> const __half* {
        const int pl = u / kQChunks, rem = u - pl * kQChunks, r = rem / kQRowCh, c = rem - r * kQRowCh;
        return (pl ? ql : qh) + (c >> 1) * 256 + r * 16 + 8 * (c & 1);
    };
    auto q_dst = [&](int u) -> __half* {
        const int pl = u / kQChunks, rem = u - pl * kQChunks, r = rem / kQRowCh, c = rem - r * kQRowCh;
        return (pl ? qtl : qth) + r * kQSLd + 8 * qchunk(r, c);
    };
    constexpr bool kProlog = WARPS == 8 && L32_MLA_PROLOG != 0;   // 8 warps only: on 4 warps it spilled (STACK 32) and two blocks per SM cover it
    uint4 rq_[kProlog && kQSM > 0 ? kQPer : 1];
    if (kProlog) {   // E35: the block's first global loads all leave before the O staging
        if (kQSM > 0) {
#pragma unroll
            for (int i = 0; i < kQPer; ++i) rq_[i] = *reinterpret_cast<const uint4*>(q_src(lane + 32 * i));
        }
        if (ntiles > 0) {
            if (kKE > 0) ldg_k(0);
            ldg_v(0);
        }
    }
    if (!first) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; m_a = ML[r * 2]; l_a = owner ? ML[r * 2 + 1] : 0.f; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; m_b = ML[r * 2]; l_b = owner ? ML[r * 2 + 1] : 0.f; }
        if (C::kOStage) {   // E19: whole O rows with 16 B loads into shared memory, then into the O fragments (same values)
#pragma unroll   // E24: all 16 loads in flight before the stores (unroll 4 left run 8's first stores waiting, ~1.2% at slab 1024)
            for (int i = 0; i < 16; ++i) {
                const int tok = t_first + i;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (tok < N) v = *reinterpret_cast<const float4*>(Oacc + (static_cast<size_t>(tok) * H + h) * kVD + 4 * lane);
                *reinterpret_cast<float4*>(ostage + i * kOSLd + 4 * lane) = v;
            }
            __syncwarp();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float* src = ostage + o_tok(e) * kOSLd + o_dim(e);
#pragma unroll
                for (int d = 0; d < 8; ++d) oacc[d].x[e] = src[16 * d];
            }
            __syncthreads();   // every warp is done with its staging rows before any warp writes its Q tiles or K over them
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = t_first + o_tok(e);
                if (tok < N) {
                    const float* src = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + o_dim(e);
#pragma unroll
                    for (int d = 0; d < 8; ++d) oacc[d].x[e] = src[16 * d];
                }
            }
        }
    }
    if (kQSM > 0) {   // the warp copies its own 16 rows x k-steps 0 .. kQSM-1 of both planes (same bits as the global planes; E20)
        if (kProlog) {   // E35: loaded before the O staging
#pragma unroll
            for (int i = 0; i < kQPer; ++i) *reinterpret_cast<uint4*>(q_dst(lane + 32 * i)) = rq_[i];
        } else {
#pragma unroll   // E24: every load (12 per lane at kQSM 6) in flight before the stores (run 8: ~2.9% of samples at slab 1024 waited here)
            for (int u = lane; u < 2 * kQChunks; u += 32) *reinterpret_cast<uint4*>(q_dst(u)) = *reinterpret_cast<const uint4*>(q_src(u));
        }
    }   // visible to the warp's loads after the first __syncthreads of the tile loop

    if (ntiles > 0) {
        if (!kProlog) {
            if (kKE > 0) ldg_k(0);
            ldg_v(0);
        }
        if (C::kKVSep) { ld_k(0); sts_v(); }   // E30: tile 0 straight in; tile j + 1 is stored at the end of tile j
    }
    for (int j = 0; j < ntiles; ++j) {
        if (!C::kKVSep) ld_k(j);         // K(j): the rest of its chunks from global, then all of it into shared memory
        if (!kPP || j == 0) __syncthreads();   // K(j) [E30: and V(j)] in shared memory (and, on the first tile, every warp's Q tiles)
        else bar_sync_n(g1 ? kBarKR1 : kBarKR0, kBlk);   // E37: the other group's half of K(j) (and this group's own) stored
        if (kPPLag && j == 0 && g1 && ntiles > 1) bar_sync_n(kBarKD0, kBlk);   // E37 (PP=2): the loaders start after the leaders' QK(0)

        // ---- scores of the warp's 16 rows against 32 keys: Q k-steps 0 .. kQSM-1 from the Q tiles, kQSM .. 11 from global (L1 / L2).
        // E20: the shared-memory k-steps come first, so the global Q loads (hoisted to the top by the compiler) land while those MMAs
        // run; run 6 had the first MMAs waiting on them (~6.5% of stall samples).  The k-step order is unchanged (bit-identical).
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[2], wcx[2], wcy[2];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); nvcuda::wmma::fill_fragment(wcx[1], 0.f);
        if (SPLITX) { nvcuda::wmma::fill_fragment(wcy[0], 0.f); nvcuda::wmma::fill_fragment(wcy[1], 0.f); }
        // one k-step of both key blocks; from_smem is a constant in every loop below (fully unrolled: ks < kQSM)
        auto qk_step = [&](int ks, bool from_smem) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
            if (from_smem) {
                if (L32_MLA_QSWZ) {   // E21: row arow, columns 16 ks .. +15, from the rotated chunks (same bits as load_matrix_sync)
                    const int c0 = qchunk(arow, 2 * ks), c1 = qchunk(arow, 2 * ks + 1);
                    reinterpret_cast<uint4*>(&fa.x[0])[0] = *reinterpret_cast<const uint4*>(qth + arow * kQSLd + 8 * c0);
                    reinterpret_cast<uint4*>(&fa.x[0])[1] = *reinterpret_cast<const uint4*>(qth + arow * kQSLd + 8 * c1);
                    reinterpret_cast<uint4*>(&fl.x[0])[0] = *reinterpret_cast<const uint4*>(qtl + arow * kQSLd + 8 * c0);
                    reinterpret_cast<uint4*>(&fl.x[0])[1] = *reinterpret_cast<const uint4*>(qtl + arow * kQSLd + 8 * c1);
                } else {
                    nvcuda::wmma::load_matrix_sync(fa, qth + 16 * ks, kQSLd);
                    nvcuda::wmma::load_matrix_sync(fl, qtl + 16 * ks, kQSLd);
                }
            } else if (L32_MLA_QLDG) {   // E31: row arow of the contiguous 16 x 16 tile, two 16 B read-only loads per plane
                const __half* gh = qh + 256 * ks + 16 * arow;
                const __half* gl = ql + 256 * ks + 16 * arow;
                reinterpret_cast<uint4*>(&fa.x[0])[0] = __ldg(reinterpret_cast<const uint4*>(gh));
                reinterpret_cast<uint4*>(&fa.x[0])[1] = __ldg(reinterpret_cast<const uint4*>(gh + 8));
                reinterpret_cast<uint4*>(&fl.x[0])[0] = __ldg(reinterpret_cast<const uint4*>(gl));
                reinterpret_cast<uint4*>(&fl.x[0])[1] = __ldg(reinterpret_cast<const uint4*>(gl + 8));
            } else {           // one contiguous 16 x 16 tile (E18)
                nvcuda::wmma::load_matrix_sync(fa, qh + 256 * ks, 16);
                nvcuda::wmma::load_matrix_sync(fl, ql + 256 * ks, 16);
            }
            if (C::kIlv) {   // same MMAs into each accumulator in the same order, but no two dependent MMAs back to back (bit-identical)
                KFrag bh[2], bl[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    ld_kb(bh[q], Ks, q, ks);
                    ld_kb(bl[q], Kl, q, ks);
                }
#pragma unroll
                for (int q = 0; q < 2; ++q) nvcuda::wmma::mma_sync(wc1[q], fa, bh[q], wc1[q]);
#pragma unroll
                for (int q = 0; q < 2; ++q) nvcuda::wmma::mma_sync(wcx[q], fa, bl[q], wcx[q]);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if (SPLITX) nvcuda::wmma::mma_sync(wcy[q], fl, bh[q], wcy[q]);
                    else        nvcuda::wmma::mma_sync(wcx[q], fl, bh[q], wcx[q]);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    KFrag bh, bl;
                    ld_kb(bh, Ks, q, ks);
                    ld_kb(bl, Kl, q, ks);
                    nvcuda::wmma::mma_sync(wc1[q], fa, bh, wc1[q]);
                    nvcuda::wmma::mma_sync(wcx[q], fa, bl, wcx[q]);
                    if (SPLITX) nvcuda::wmma::mma_sync(wcy[q], fl, bh, wcy[q]);
                    else        nvcuda::wmma::mma_sync(wcx[q], fl, bh, wcx[q]);
                }
            }
        };
#if L32_MLA_QKUNR == 0
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) qk_step(ks, ks < kQSM);
#else
#pragma unroll (kQKUnroll70)
        for (int ks = 0; ks < kQSM; ++ks) qk_step(ks, true);
#pragma unroll (kQKUnroll70)
        for (int ks = kQSM; ks < 12; ++ks) qk_step(ks, false);
#endif
        if (SPLITX) {
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) wcx[q].x[t] += wcy[q].x[t];
        }
        if (kPP && j + 1 < ntiles) bar_arrive_n(g1 ? kBarKD1 : kBarKD0, kBlk);   // E37: this group is done reading K(j)

        // ---- online softmax straight from the accumulators (E10): element t of tile q = (row acc_r(lane, t), key 16 q + acc_c(lane, t))
        // E25: branch-free.  Run 9's SASS had a BSSY / BRA / BSYNC block around every element's mask and every element's expf (up to
        // 32 per tile; ~7% of stall samples on the branch instructions plus 2.3% branch_resolving).  The mask is now one warp-uniform
        // branch per tile around a select loop, and p = expf(s - mn) runs unconditionally: expf(-inf) = +0 is what the guarded form
        // stored, and a row with nothing visible yet (mn = -inf, so every s = -inf) subtracts 0 instead of -inf.  Same bits.
        float s[2][8];
        float mx_a = neg_inf, mx_b = neg_inf;
        const int key_last = kBK * j + kBK - 1;
        const bool all_vis = key_last < nk_valid && k0 + key_last <= pos0 + t_first && t_first + 15 < N;   // E3, warp-uniform
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int t = 0; t < 8; ++t) s[q][t] = kExp2 ? wc1[q].x[t] + wcx[q].x[t] * kInv2048 : (wc1[q].x[t] + wcx[q].x[t] * kInv2048) * scale;
        if (!all_vis) {
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const bool rb = (t & 2) != 0;
                    const int key_local = kBK * j + 16 * q + acc_c(lane, t);
                    const bool vis = key_local < nk_valid && k0 + key_local <= (rb ? qb_pos : qa_pos) && (rb ? tb : ta) < N;
                    s[q][t] = vis ? s[q][t] : neg_inf;
                }
        }
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t & 2) mx_b = fmaxf(mx_b, s[q][t]); else mx_a = fmaxf(mx_a, s[q][t]);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
        if (kExp2) { mx_a *= sc2; mx_b *= sc2; }   // E34: max of the unscaled scores, then into log2 units (scale > 0; -inf stays -inf)
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        float corr_a, corr_b;
        if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : kExp2 ? ex2_approx(m_a - mn_a) : expf(m_a - mn_a);
        if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : kExp2 ? ex2_approx(m_b - mn_b) : expf(m_b - mn_b);
        float ps_a = 0.f, ps_b = 0.f;
        const float mu_a = (mn_a == neg_inf) ? 0.0f : mn_a, mu_b = (mn_b == neg_inf) ? 0.0f : mn_b;   // E25: per row, not per element
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float mu = (t & 2) ? mu_b : mu_a;
                const float p = kExp2 ? ex2_approx(fmaf(s[q][t], sc2, -mu)) : expf(s[q][t] - mu);   // E34: one FFMA + MUFU.EX2
                s[q][t] = p;
                if (t & 2) ps_b += p; else ps_a += p;
            }
        l_a = l_a * corr_a + ps_a;
        l_b = l_b * corr_b + ps_b;
        m_a = mn_a;
        m_b = mn_b;

        // ---- O = O corr (E2 skip as before).  E11: O element e is token row r0 + (e & 2), this lane's own corr_a / corr_b.  O^T: element
        // e belongs to token acc_c(lane, e), whose corr the row's owner lane publishes through corr_sh.
        if (!kPreg70) {
            if (owner) { corr_sh[w * 16 + r0] = corr_a; corr_sh[w * 16 + r0 + 2] = corr_b; }
            __syncwarp();
        }
        if (__any_sync(0xffffffffu, corr_a != 1.0f || corr_b != 1.0f)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c = kPreg70 ? ((e & 2) ? corr_b : corr_a) : corr_sh[w * 16 + acc_c(lane, e)];
#pragma unroll
                for (int d = 0; d < 8; ++d) oacc[d].x[e] *= c;
            }
        }
        if (!C::kKVSep) {
            __syncthreads();   // every warp is done reading Ks / Kl: region A becomes P + V
            sts_v();           // V(j), prefetched into registers one tile ago
            if (j + 1 < ntiles) {
                ldg_v(j + 1);                   // V(j + 1) flies during P.V(j) and QK(j + 1)
                if (C::kPrefK) ldg_k(j + 1);    // K(j + 1) flies during P.V(j)
            }
        } else if (j + 1 < ntiles) {   // E30: K(j + 1) and V(j + 1) fly during the P build and P.V(j); stored after the closing barrier
            if (kKVLate < 2 || kPP) ldg_k(j + 1);   // E36: 2 issues it after the first P.V pass instead (not with E37)
            if (kKVLate < 1 && !kPP) ldg_v(j + 1);  // E36: 1 or 2 issues it after the first P.V pass instead; E37: the loaders, later
        }

        // ---- P (hi / lo).  split2 packs elements t, t+1 (adjacent keys of one row) into one hi and one lo half2.
        // E11: into matrix_a row_major fragments pa / pq (rows = tokens, cols = 16 keys of block q) by shuffles.  Lane L needs row
        // arow = r0 + 2 l1 (all 16 keys); the four lanes L ^ (2x + 8y) hold its key pairs {0,1} / {4,5} + 2 a + 8 b with a = l1 ^ x,
        // b = l3 ^ y, in their t & 2 == 2 l1(L) elements.  Each source picks that row for its readers (row bit l1(S) ^ x), and each
        // reader moves what it got from x, y into word a + 4 b (+ 2) with two swap stages on its own l1, l3.  No shared memory.
        // O^T path: P to shared memory (rows = tokens, cols = keys), then into matrix_b col_major fragments.
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> pa[2], pq[2];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp[2], bq[2];
        if (kPreg70) {
            const bool l1 = (lane & 2) != 0, l3 = (lane & 8) != 0;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint32_t hv[4], lv[4];   // index (t >> 1): t = 0 row r0 keys c0 + {0,1}; 2 row r0 + 2; 4 row r0 keys + {4,5}; 6 row r0 + 2
#pragma unroll
                for (int t = 0; t < 8; t += 2) split2(s[q][t], s[q][t + 1], hv[t >> 1], lv[t >> 1]);
                uint32_t rh[2][2][2], rl[2][2][2];   // [x][y][keys +0 / +4] as received
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const bool rs = l1 != (x != 0);   // the row this lane sends for readers L = this lane ^ (2 x + 8 y): r0 + 2 (l1 ^ x)
                    const uint32_t sh0 = rs ? hv[1] : hv[0], sh1 = rs ? hv[3] : hv[2];
                    const uint32_t sl0 = rs ? lv[1] : lv[0], sl1 = rs ? lv[3] : lv[2];
#pragma unroll
                    for (int y = 0; y < 2; ++y) {
                        const int src = lane ^ (2 * x + 8 * y);
                        if (L32_MLA_NOSELF && x == 0 && y == 0) {   // E38: from this lane itself
                            rh[0][0][0] = sh0; rh[0][0][1] = sh1; rl[0][0][0] = sl0; rl[0][0][1] = sl1;
                        } else {
                            rh[x][y][0] = __shfl_sync(0xffffffffu, sh0, src);
                            rh[x][y][1] = __shfl_sync(0xffffffffu, sh1, src);
                            rl[x][y][0] = __shfl_sync(0xffffffffu, sl0, src);
                            rl[x][y][1] = __shfl_sync(0xffffffffu, sl1, src);
                        }
                    }
                }
                uint32_t* ph = reinterpret_cast<uint32_t*>(&pa[q].x[0]);
                uint32_t* pl = reinterpret_cast<uint32_t*>(&pq[q].x[0]);
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int b = 0; b < 2; ++b)
#pragma unroll
                        for (int c4 = 0; c4 < 2; ++c4) {   // word a + 2 c4 + 4 b holds keys 2 a + 8 b + 4 c4 + {0,1}: from x = a ^ l1, y = b ^ l3
                            const uint32_t h00 = rh[a][b][c4], h10 = rh[a ^ 1][b][c4], h01 = rh[a][b ^ 1][c4], h11 = rh[a ^ 1][b ^ 1][c4];
                            const uint32_t l00 = rl[a][b][c4], l10 = rl[a ^ 1][b][c4], l01 = rl[a][b ^ 1][c4], l11 = rl[a ^ 1][b ^ 1][c4];
                            const uint32_t hy0 = l1 ? h10 : h00, hy1 = l1 ? h11 : h01;
                            const uint32_t ly0 = l1 ? l10 : l00, ly1 = l1 ? l11 : l01;
                            ph[a + 2 * c4 + 4 * b] = l3 ? hy1 : hy0;
                            pl[a + 2 * c4 + 4 * b] = l3 ? ly1 : ly0;
                        }
            }
        } else {
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    uint32_t h2, l2;
                    split2(s[q][t], s[q][t + 1], h2, l2);
                    const int o = (w * 16 + acc_r(lane, t)) * kBK + 16 * q + acc_c(lane, t);
                    *reinterpret_cast<uint32_t*>(Psh + o) = h2;
                    *reinterpret_cast<uint32_t*>(Psl + o) = l2;
                }
        }
        if (kPP && g1 && j + 1 < ntiles) {   // E37: the loaders' half of K(j + 1) over K(j), once the leaders are done reading it
            if (!(kPPLag && j == 0)) bar_sync_n(kBarKD0, kBlk);   // (PP=2 waited for it before QK(0))
            ld_k(j + 1);
            bar_arrive_n(kBarKR0, kBlk);
        }
        if (kPP && j > 0 && !g1) bar_sync_n(kBarVR, kBlk);   // E37: V(j), stored by the loaders after their P.V(j - 1)
        if (!C::kKVSep) __syncthreads();   // V(j) (stored by every thread) [and the warp's P tiles] are visible
        if (!kPreg70) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                nvcuda::wmma::load_matrix_sync(bp[kk], Psh + w * 512 + 16 * kk, kBK);   // (rows = 16 keys, cols = 16 tokens)
                nvcuda::wmma::load_matrix_sync(bq[kk], Psl + w * 512 + 16 * kk, kBK);
            }
        }

        // ---- O += P V (E11; O^T += V^T P^T otherwise), kPVT dim tiles per pass (E9a); per element acc += A + X / 2048 (C3), with the
        // same products in the same order: A = Ph Vh, X = Pl Vh then Ph Vl
        constexpr int kPVT = L32_MLA_PV_TILES;
#pragma unroll
        for (int f = 0; f < 8 / kPVT; ++f) {
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc[kPVT], wtmp[kPVT], wtmq[kPVT];
#pragma unroll
            for (int e = 0; e < kPVT; ++e) {
                nvcuda::wmma::fill_fragment(wacc[e], 0.f); nvcuda::wmma::fill_fragment(wtmp[e], 0.f);
                if (SPLITX) nvcuda::wmma::fill_fragment(wtmq[e], 0.f);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int e = 0; e < kPVT; ++e) {
                    if (kVt70) {   // E33: (rows = 16 keys, cols = 16 dims) col_major: dim row 16 (kPVT f + e) + bcol, keys 16 kk .. +15
                        KFrag vb, vc;
                        const int dr = 16 * (kPVT * f + e) + bcol, sw = (dr >> 1) & 1;
                        const __half* rh = Vs + dr * kBK;
                        const __half* rl = Vl + dr * kBK;
                        reinterpret_cast<uint4*>(&vb.x[0])[0] = *reinterpret_cast<const uint4*>(rh + 8 * ((2 * kk) ^ sw));
                        reinterpret_cast<uint4*>(&vb.x[0])[1] = *reinterpret_cast<const uint4*>(rh + 8 * ((2 * kk + 1) ^ sw));
                        reinterpret_cast<uint4*>(&vc.x[0])[0] = *reinterpret_cast<const uint4*>(rl + 8 * ((2 * kk) ^ sw));
                        reinterpret_cast<uint4*>(&vc.x[0])[1] = *reinterpret_cast<const uint4*>(rl + 8 * ((2 * kk + 1) ^ sw));
                        nvcuda::wmma::mma_sync(wacc[e], pa[kk], vb, wacc[e]);
                        nvcuda::wmma::mma_sync(wtmp[e], pq[kk], vb, wtmp[e]);
                        if (SPLITX) nvcuda::wmma::mma_sync(wtmq[e], pa[kk], vc, wtmq[e]);
                        else        nvcuda::wmma::mma_sync(wtmp[e], pa[kk], vc, wtmp[e]);
                    } else if (kPreg70) {
                        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> vb, vc;
                        nvcuda::wmma::load_matrix_sync(vb, Vs + (16 * kk) * kVS70 + 16 * (kPVT * f + e), kVS70);   // (rows = 16 keys, cols = 16 dims)
                        nvcuda::wmma::load_matrix_sync(vc, Vl + (16 * kk) * kVS70 + 16 * (kPVT * f + e), kVS70);
                        nvcuda::wmma::mma_sync(wacc[e], pa[kk], vb, wacc[e]);
                        nvcuda::wmma::mma_sync(wtmp[e], pq[kk], vb, wtmp[e]);
                        if (SPLITX) nvcuda::wmma::mma_sync(wtmq[e], pa[kk], vc, wtmq[e]);
                        else        nvcuda::wmma::mma_sync(wtmp[e], pa[kk], vc, wtmp[e]);
                    } else {
                        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> fa, fl;
                        nvcuda::wmma::load_matrix_sync(fa, Vs + (16 * kk) * kVS70 + 16 * (kPVT * f + e), kVS70);   // (rows = 16 dims, cols = 16 keys)
                        nvcuda::wmma::load_matrix_sync(fl, Vl + (16 * kk) * kVS70 + 16 * (kPVT * f + e), kVS70);
                        nvcuda::wmma::mma_sync(wacc[e], fa, bp[kk], wacc[e]);
                        nvcuda::wmma::mma_sync(wtmp[e], fa, bq[kk], wtmp[e]);
                        if (SPLITX) nvcuda::wmma::mma_sync(wtmq[e], fl, bp[kk], wtmq[e]);
                        else        nvcuda::wmma::mma_sync(wtmp[e], fl, bp[kk], wtmp[e]);
                    }
                }
            }
            // E23b: K(j + 1)'s first kKE chunks leave for registers once the last pass's MMAs are issued (pa / pq and the V fragments are dead by now); they are
            // stored at the top of tile j + 1, after the closing barrier
            if (C::kKEarly && f == 8 / kPVT - 1 && j + 1 < ntiles) ldg_k(j + 1);
            if (kPP && g1 && f == 0 && j + 1 < ntiles) ldg_v1(j + 1);   // E37: the loader group's V(j + 1), as E36 = 1
            if (!kPP && kKVLate > 0 && f == 0 && j + 1 < ntiles) {   // E36 (E30 only): after the first pass's MMAs
                if (kKVLate >= 2) ldg_k(j + 1);
                ldg_v(j + 1);
            }
#pragma unroll
            for (int e = 0; e < kPVT; ++e)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (SPLITX) wtmp[e].x[t] += wtmq[e].x[t];
                    oacc[kPVT * f + e].x[t] += wacc[e].x[t] + kInv2048 * wtmp[e].x[t];
                }
        }
        if (kPP) {   // E37: no block barrier
            if (j + 1 < ntiles) {
                if (g1) {   // V(j + 1) over V(j), once the leaders are done reading it
                    bar_sync_n(kBarVD, kBlk);
                    st_v1();
                    bar_arrive_n(kBarVR, kBlk);
                } else {    // done with V(j); the leaders' half of K(j + 1) over K(j), once the loaders are done reading it
                    bar_arrive_n(kBarVD, kBlk);
                    bar_sync_n(kBarKD1, kBlk);
                    ld_k(j + 1);
                    bar_arrive_n(kBarKR1, kBlk);
                }
            }
        } else {
            __syncthreads();   // region A (P + V) is free for K(j + 1) [E30: every warp is done with K(j) and V(j)]
            if (C::kKVSep && j + 1 < ntiles) { ld_k(j + 1); sts_v(); }   // E30: from registers (kKE = all chunks); the loop top's barrier shows them
        }
    }

    // ---- state out: l over the row's four lanes; O element-wise (tokens past N are skipped, so a tail warp needs no special case)
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 8);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 8);
    if (owner) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; ML[r * 2] = m_a; ML[r * 2 + 1] = l_a; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; ML[r * 2] = m_b; ML[r * 2 + 1] = l_b; }
    }
    if (C::kOStage) {   // E19: O fragments into shared memory, then whole rows out with 16 B stores (same values)
        __syncthreads();   // every warp is done with region A and its Q tiles (also when the slab had no tiles for this block)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float* dst = ostage + o_tok(e) * kOSLd + o_dim(e);
#pragma unroll
            for (int d = 0; d < 8; ++d) dst[16 * d] = oacc[d].x[e];
        }
        __syncwarp();
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const int tok = t_first + i;
            if (tok < N) *reinterpret_cast<float4*>(Oacc + (static_cast<size_t>(tok) * H + h) * kVD + 4 * lane) =
                *reinterpret_cast<const float4*>(ostage + i * kOSLd + 4 * lane);
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = t_first + o_tok(e);
            if (tok < N) {
                float* dst = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + o_dim(e);
#pragma unroll
                for (int d = 0; d < 8; ++d) dst[16 * d] = oacc[d].x[e];
            }
        }
    }
#endif
}
#endif  // L32_MLA_FRAG

// out[t][h][v] = O / l * sigmoid(gate[t][h]).  grid (N, H), 128 threads
__global__ void mla_exp_final_kernel(const float* __restrict__ Oacc, const float* __restrict__ ML, const float* __restrict__ gate, float* __restrict__ out, int H) {
    const size_t th = static_cast<size_t>(blockIdx.x) * H + blockIdx.y;
    const float l = ML[th * 2 + 1];
    const float mult = l > 0.0f ? 1.0f / l : 0.0f;
    const float gv = 1.0f / (1.0f + expf(-gate[th]));
    out[th * kVD + threadIdx.x] = Oacc[th * kVD + threadIdx.x] * mult * gv;   // V planes are true scale: O / l is the output
}

template <typename K>
void set_smem_attr(K kern, size_t bytes, const char* name) { set_dyn_smem(kern, bytes, 0, name); }

constexpr int round64(int n) { return (n + 63) / 64 * 64; }
constexpr int round128(int n) { return (n + 127) / 128 * 128; }

#if L32_MLA_FRAG
// E17 / E28: which shape of the sm_70 fragment kernel runs.  STRATA_L32_MLA_WARPS70=4 or 8 forces one (read once).  Otherwise (E28,
// since run 11 measured the 8-warp shape with the K prefetch 5.4% faster at N = 2048): 8 warps when the 128-row blocks number at least
// L32_MLA_AUTO8PCT percent of the SMs, else 4 warps (a short chunk keeps the 4-warp shape's two blocks per SM and 64-row padding).
// Run 12's crossover (H = 32, 80 SMs): 4 warps faster at 32 blocks (n = 128), 8 warps faster at 64 blocks (n = 256, by 4.8%) and above,
// so the threshold is half the SMs (it was all of them).
#ifndef L32_MLA_AUTO8PCT
#define L32_MLA_AUTO8PCT 50
#endif
int frag_warps_env() {   // 0 = auto
    static const int w = [] {
        const char* e = std::getenv("STRATA_L32_MLA_WARPS70");
        return e == nullptr ? 0 : e[0] == '8' ? 8 : e[0] == '4' ? 4 : 0;
    }();
    return w;
}
int frag_warps(int N, int H, int dev) {
    const int forced = frag_warps_env();
    if (forced != 0) return forced;
    static int nsm[64] = {};
    int sms = 80;
    if (dev >= 0 && dev < 64) {
        if (nsm[dev] == 0) cudaDeviceGetAttribute(&nsm[dev], cudaDevAttrMultiProcessorCount, dev);
        if (nsm[dev] > 0) sms = nsm[dev];
    }
    return static_cast<long long>(round128(N) / 128) * H * 100 >= static_cast<long long>(L32_MLA_AUTO8PCT) * sms ? 8 : 4;
}

template <int WARPS, bool SPLITX>
void prep_attn70() {
    set_smem_attr(mla_exp_attn70_kernel<WARPS, SPLITX>, Attn70<WARPS>::kSmem, "mla_exp_attn70_kernel");
    check_cuda(cudaFuncSetAttribute(mla_exp_attn70_kernel<WARPS, SPLITX>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared),
               "mla_exp_attn70_kernel carveout");
}

template <int WARPS, bool SPLITX>
void launch_attn70(const __half* Qhi, const __half* Qlo, int Npad, const __half* Khi, const __half* Klo, const __half* Vhi, const __half* Vlo, float* Oacc,
                   float* ML, int N, int H, int pos0, int k0, int slab, int nvalid, float scale, cudaStream_t s) {
    mla_exp_attn70_kernel<WARPS, SPLITX><<<dim3(Npad / (16 * WARPS), H), 32 * WARPS, Attn70<WARPS>::kSmem, s>>>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H,
                                                                                                         pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
}
#endif

#if L32_MLA_FRAG
bool cur_dev_v70() {
    int dev = 0, ma = 0, mi = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
    return ma == 7 && mi < 5;
}

// once per device: may the sm_70 fragment kernel run?  No with STRATA_L32_MLA_FRAG=0, or when the accumulator-layout probe fails.  The probe
// needs one synchronisation, so a stream under graph capture gets the staged kernel (and the probe waits for a later, uncaptured call).
bool frag_path_ok(int dev, cudaStream_t s) {
    static int state[64] = {};   // 0 unknown, 1 on, 2 off
    if (dev < 0 || dev >= 64) return false;
    if (state[dev] != 0) return state[dev] == 1;
    const char* e = std::getenv("STRATA_L32_MLA_FRAG");
    if (e != nullptr && e[0] == '0') {
        state[dev] = 2;
        std::fprintf(stderr, "ling32: sm_70 expanded-MLA attention: staged kernel (STRATA_L32_MLA_FRAG=0)\n");
        return false;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return false;
    int* d = nullptr;
    int ok = 0;
    check_cuda(cudaMalloc(&d, sizeof(int)), "mla_exp probe alloc");
    mla_exp_probe70_kernel<<<1, 32, 0, s>>>(d);
    check_cuda(cudaGetLastError(), "mla_exp_probe70_kernel launch");
    check_cuda(cudaMemcpyAsync(&ok, d, sizeof(int), cudaMemcpyDeviceToHost, s), "mla_exp probe copy");
    check_cuda(cudaStreamSynchronize(s), "mla_exp probe sync");
    check_cuda(cudaFree(d), "mla_exp probe free");
    state[dev] = ok == 1 ? 1 : 2;
    if (ok != 1) {
        std::fprintf(stderr, "ling32: sm_70 expanded-MLA attention: staged kernel (accumulator layout probe FAILED)\n");
        return false;
    }
    // the occupancy the runtime grants each shape (E22 puts the 4-warp block at exactly 48 KB: this line shows that two still fit)
    int nb4 = 0, nb8 = 0;
    prep_attn70<4, false>();
    prep_attn70<8, false>();
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb4, mla_exp_attn70_kernel<4, false>, 32 * 4, Attn70<4>::kSmem), "mla_exp occupancy");
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb8, mla_exp_attn70_kernel<8, false>, 32 * 8, Attn70<8>::kSmem), "mla_exp occupancy");
    const int wf = frag_warps_env();
    std::fprintf(stderr,
                 "ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok; 4 warps x %d block%s / SM, %zu B shared; "
                 "8 warps x %d block%s / SM, %zu B shared; shape %s)\n",
                 nb4, nb4 == 1 ? "" : "s", Attn70<4>::kSmem, nb8, nb8 == 1 ? "" : "s", Attn70<8>::kSmem,
                 wf == 8 ? "8 (forced)" : wf == 4 ? "4 (forced)" : "auto");
    return true;
}
#endif

}  // namespace

bool mla_exp_ok(int nope, int rope, int vhead, int kv_lora) { return nope == kNope && rope == kRope && vhead == kVD && kv_lora == kR; }

// bytes of the workspace for chunks of up to nmax tokens, H heads, slab keys per slab
size_t mla_exp_workspace_bytes(int nmax, int H, int slab) {
    const size_t kv = static_cast<size_t>(H) * slab * (2 * kQK + 2 * kVD) * sizeof(__half);
    const size_t st = static_cast<size_t>(nmax) * H * (kVD + 2) * sizeof(float);
    size_t qp = 0;   // sm_70 fragment kernel: Q hi / lo planes [H][round128(nmax)][192] (either shape), 256-byte aligned after the state
#if L32_MLA_FRAG
    if (cur_dev_v70()) qp = 2 * static_cast<size_t>(H) * round128(nmax) * kQK * sizeof(__half) + 256;
#endif
    return kv + st + qp + 256;
}

void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) {
    mla_exp_cvt_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(bf16_in, fp16_out, n);
    check_cuda(cudaGetLastError(), "mla_exp_cvt_kernel launch");
}

// q [N][H][192] (nope then rope), cache fp32 [kv][lat_stride] (c 512 then k_pe 64), out [N][H][128] (already times sigmoid(gate)).  pos0 = cache position of token 0; the keys are 0 .. pos0 + N - 1.
void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                     size_t ws_bytes, int slab, cudaStream_t s) {
    if (slab <= 0 || (slab % 64) != 0 || (slab % kBK) != 0) { std::fprintf(stderr, "ling32: expanded MLA slab must be a multiple of 64\n"); std::abort(); }
    char* p = static_cast<char*>(ws);
    const size_t kpl = static_cast<size_t>(H) * slab * kQK, vpl = static_cast<size_t>(H) * slab * kVD;
    __half* Khi = reinterpret_cast<__half*>(p);
    __half* Klo = Khi + kpl;
    __half* Vhi = Klo + kpl;
    __half* Vlo = Vhi + vpl;
    float* Oacc = reinterpret_cast<float*>(Vlo + vpl);
    float* ML = Oacc + static_cast<size_t>(N) * H * kVD;
    if (static_cast<size_t>(reinterpret_cast<char*>(ML + static_cast<size_t>(N) * H * 2) - p) > ws_bytes) { std::fprintf(stderr, "ling32: expanded MLA workspace too small\n"); std::abort(); }
    const size_t proj_smem = (2 * kPBM * kPS + 256 * kPS) * sizeof(__half);
    int ccmaj = 0, ccmin = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&ccmin, cudaDevAttrComputeCapabilityMinor, dev);
    const bool v70 = (ccmaj == 7 && ccmin < 5);   // Volta: 4 warps (the Q tiles + one stage must fit its 96 KB)
    const size_t attn_smem = v70 ? kSmem70 : (ccmaj >= 8 ? 2 : 1) * kStageBytes;   // Turing: one stage (43 KB; two would not fit its 64 KB)
    // E9b, sm_70 only: STRATA_L32_MLA_SPLITX=1 runs the attention with separate cross-term chains (results change; see the kernel)
    static const bool splitx = [] { const char* e = std::getenv("STRATA_L32_MLA_SPLITX"); return e != nullptr && e[0] == '1'; }();
    const bool v70x = v70 && splitx;
    // sm_70 fragment kernel: needs the Q planes to fit in the caller's workspace (sized by mla_exp_workspace_bytes) and a passing probe
    bool frag = false;
#if L32_MLA_FRAG
    const int w70 = v70 ? frag_warps(N, H, dev) : 4;   // E17 / E28 shape; the Q planes are padded to whole blocks of its 16 * w70 rows
#else
    const int w70 = 4;
#endif
    const int Npad = w70 == 8 ? round128(N) : round64(N);
    __half* Qhi = nullptr;
    __half* Qlo = nullptr;
#if L32_MLA_FRAG
    if (v70) {
        const uintptr_t qa = (reinterpret_cast<uintptr_t>(ML + static_cast<size_t>(N) * H * 2) + 255) & ~static_cast<uintptr_t>(255);
        const size_t qpl = static_cast<size_t>(H) * Npad * kQK;
        const size_t need = static_cast<size_t>(qa - reinterpret_cast<uintptr_t>(p)) + 2 * qpl * sizeof(__half);
        if (need <= ws_bytes && frag_path_ok(dev, s)) {
            frag = true;
            Qhi = reinterpret_cast<__half*>(qa);
            Qlo = Qhi + qpl;
        }
    }
#endif
    set_smem_attr(mla_exp_proj_kernel, proj_smem, "mla_exp_proj_kernel");
    int vt = 0;   // E33: the fragment path reads dim-major V planes
#if L32_MLA_FRAG
    vt = frag && kVt70 ? 1 : 0;
#endif
#if L32_MLA_FRAG
    if (frag) {
        // 48 KB (4 warps, two blocks) or 88 KB (8 warps, one block) per block: ask for the largest shared-memory carveout (L1 keeps the rest)
        if (w70 == 8) {
            if (splitx) prep_attn70<8, true>(); else prep_attn70<8, false>();
        } else {
            if (splitx) prep_attn70<4, true>(); else prep_attn70<4, false>();
        }
        mla_exp_qsplit_kernel<<<dim3(Npad, H), kQK / 2, 0, s>>>(q, Qhi, Qlo, N, Npad, H);   // once per call: every slab reads the same planes
        check_cuda(cudaGetLastError(), "mla_exp_qsplit_kernel launch");
    } else
#endif
    if (v70x) set_smem_attr(mla_exp_attn_kernel<4, true>, attn_smem, "mla_exp_attn_kernel");
    else if (v70) set_smem_attr(mla_exp_attn_kernel<4>, attn_smem, "mla_exp_attn_kernel");
    else set_smem_attr(mla_exp_attn_kernel<8>, attn_smem, "mla_exp_attn_kernel");
    const int total = pos0 + N;
    for (int k0 = 0; k0 < total; k0 += slab) {
        const int nvalid = std::min(slab, total - k0);
        mla_exp_proj_kernel<<<dim3(slab / kPBM, H), 256, proj_smem, s>>>(cache, lat_stride, wk16, wv16, Khi, Klo, Vhi, Vlo, slab, k0, nvalid, vt);
        mla_exp_rope_kernel<<<dim3(slab / 32, H), 256, 0, s>>>(cache, lat_stride, Khi, Klo, slab, k0, nvalid);
#if L32_MLA_FRAG
        if (frag) {
            if (w70 == 8) {
                if (splitx) launch_attn70<8, true>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, scale, s);
                else        launch_attn70<8, false>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, scale, s);
            } else {
                if (splitx) launch_attn70<4, true>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, scale, s);
                else        launch_attn70<4, false>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, scale, s);
            }
        } else
#endif
        if (v70x)
            mla_exp_attn_kernel<4, true><<<dim3((N + 63) / 64, H), 128, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        else if (v70)
            mla_exp_attn_kernel<4><<<dim3((N + 63) / 64, H), 128, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        else
            mla_exp_attn_kernel<8><<<dim3((N + 127) / 128, H), 256, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        check_cuda(cudaGetLastError(), "mla_exp slab launch");
    }
    mla_exp_final_kernel<<<dim3(N, H), kVD, 0, s>>>(Oacc, ML, gate, out, H);
    check_cuda(cudaGetLastError(), "mla_exp_final_kernel launch");
}

}  // namespace strata::ling32::gpu

#endif  // !STRATA_USE_HIP
