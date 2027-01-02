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
#if defined(L32_MLA_SMALLTILE) && !defined(L32_MLA_BIGTILE)
constexpr int kBK = 16;                 // occupancy probe: 16 keys/tile so Q(C1) + stage fits 48 KB -> 2 blocks/SM, 8 warps
#else
constexpr int kBK = 32;                 // keys per attention tile
#endif
constexpr int kKS = kQK + 8, kVS = kVD + 8;   // smem row strides (halves): 400 B / 272 B rows, conflict-free for ldmatrix
constexpr float kInv2048 = 1.0f / 2048.0f;
constexpr int kPBM = 64, kPS = 72;      // projection: keys per block, smem row stride (halves)

__device__ __forceinline__ uint32_t h2bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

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
                                                              __half* __restrict__ Khi, __half* __restrict__ Klo, __half* __restrict__ Vhi, __half* __restrict__ Vlo, int S, int k0, int nvalid) {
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
        for (int n = 0; n < 4; ++n)   // proj is dim-side: never shrinks with kBK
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
            uint32_t b[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* p = Ws + (32 * w + 8 * nt + g) * kPS + 16 * ks + 2 * tq;
                b[nt][0] = *reinterpret_cast<const uint32_t*>(p);
                b[nt][1] = *reinterpret_cast<const uint32_t*>(p + 8);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#if defined(L32_MLA_VOLTA)
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
                nvcuda::wmma::load_matrix_sync(fa, Ah + (16 * m) * kPS + 16 * ks, kPS);
                nvcuda::wmma::load_matrix_sync(fl, Al + (16 * m) * kPS + 16 * ks, kPS);
#pragma unroll
                for (int q = 0; q < 2; ++q) {   // proj is dim-side: never shrinks with kBK
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb;
                    nvcuda::wmma::load_matrix_sync(fb, Ws + (32 * w + 16 * q) * kPS + 16 * ks, kPS);
                    nvcuda::wmma::mma_sync(accA[m][q], fa, fb, accA[m][q]);
                    nvcuda::wmma::mma_sync(accX[m][q], fl, fb, accX[m][q]);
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
    uint32_t hh[4], ll[4];   // planes carry true values: the weight conversion's x256 is already undone by the proj kernel's kUnscale, so k_pe stages raw here (the old 1/256 here was the false-convention bug)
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
// L32_MLA_C1 (restructure): stage only ONE 96-dim half at a time (stride 96+8=104, re-staged every tile); each fragment
// still accumulates the same 12 k-chunks in the same order (half 0 ks 0..5, then half 1), so results are bit-identical.
constexpr int kQH = 96 + 8;
#if defined(L32_MLA_C1)
constexpr int kQStride = kQH;
#if defined(L32_MLA_SMALLTILE)
constexpr int kEWarps = 2;                  // probe: 2 warps x 16 rows; Q(halves) + one 16-key stage = 34.8 KB -> 2 blocks/SM on Volta
#else
constexpr int kEWarps = 4;
#endif
constexpr size_t kQBytes = 4 * 16 * kQH * 2 * sizeof(__half);
#else
constexpr int kQStride = kQK;
constexpr int kEWarps = 4;
constexpr size_t kQBytes = 4 * 16 * kQK * 2 * sizeof(__half);
#endif

#if defined(L32_MLA_PHASE_TIMERS)   // P0 measurement only: block (0,0) warp-scheduler clock64 deltas per phase; no effect unless -D'd
__device__ unsigned long long g_mla_phase[4];   // [0] K-load+sync  [1] score mma+readback  [2] softmax  [3] PV+V-staging
#define MLA_PT_INIT() unsigned long long pt_prev_ = (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) ? clock64() : 0ull
#define MLA_PT(i)   do { if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) { const unsigned long long now_ = clock64(); atomicAdd(&g_mla_phase[i], now_ - pt_prev_); pt_prev_ = now_; } } while (0)
#else
#define MLA_PT_INIT()
#define MLA_PT(i)
#endif
#if defined(L32_MLA_MUFU)   // probe: softmax exps as single ex2.approx MUFU ops (2-ulp rel), not the multi-instruction accurate expf
#define MLA_EXP(x) __expf(x)
#else
#define MLA_EXP(x) expf(x)
#endif
template <int WARPS>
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
    __half* Ql = Qs + WARPS * 16 * kQStride;
    unsigned char* stage = smem_raw + WARPS * 16 * kQStride * 2 * sizeof(__half);
    __half* Ksh[2] = {reinterpret_cast<__half*>(stage), reinterpret_cast<__half*>(stage + kStageBytes)};
    float* c1_cw = reinterpret_cast<float*>(stage + 2 * kBK * kKS * sizeof(__half));   // c1/cx tiles live where Vs/Vl will
    float* cx_cw = c1_cw + WARPS * 16 * kBK;
    __half* Psh = reinterpret_cast<__half*>(stage);                                      // P tiles land on the dead Ks/Kl
    __half* Psl = Psh + WARPS * 16 * kBK;
    float* TcwA_cw = reinterpret_cast<float*>(Psl + WARPS * 16 * kBK);              // the f-th dim pair's output tiles alias Ks/Kl too
    float* TcwX_cw = TcwA_cw + WARPS * 512;                                         // (P 8 KB + TcwA 8 KB + TcwX 8 KB = 24 KB ≤ the 25 KB of [Ks|Kl])
#else
    __half* Ksh[2] = {reinterpret_cast<__half*>(smem_raw), reinterpret_cast<__half*>(smem_raw + kStageBytes)};
#endif
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.y, row0 = blockIdx.x * 16 * WARPS;
    if (row0 >= N) return;
    const int t_last = min(N - 1, row0 + 16 * WARPS - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);   // slab keys that any row of the block can see
    const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    if (ntiles == 0 && !first) return;
    const int ta = row0 + w * 16 + g, tb = ta + 8;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));

    // query (hi / lo): the m16n8k16 path keeps its 12 k-steps of 16 in registers; sm_70 stages them in the Q tiles instead
#if defined(L32_MLA_C1)
    // (C1: each 96-dim half is staged, at stride kQH, at the head of its score pass inside the tile loop below)
#elif defined(L32_MLA_VOLTA)
#pragma unroll
    for (int ks = 0; ks < 12; ++ks)
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int t = (part & 1) ? tb : ta, d = 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
            float2 v = make_float2(0.f, 0.f);
            if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);   // Q stages raw (the x256 is only the fp16 weight-storage convention in cvt/proj, cancelled by kUnscale); K/V planes emerge true-valued, so this mirrors the m16n8k16 path exactly
            uint32_t hi, lo;
            split2(v.x, v.y, hi, lo);
            const int rl = 8 * (part & 1) + g;   // the warp's row the pair belongs to
            *reinterpret_cast<uint32_t*>(Qs + (w * 16 + rl) * kQK + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = hi;
            *reinterpret_cast<uint32_t*>(Ql + (w * 16 + rl) * kQK + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = lo;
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
        constexpr int kKPer = (kBK * 24 + 32 * WARPS - 1) / (32 * WARPS);
        /* 16-key probe tiles may split unevenly; guarded below */
        uint4 kh[kKPer], kl[kKPer];
#pragma unroll
        for (int k = 0; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k; if (u >= kBK * 24) break; const int r = u / 24, c = u - r * 24;
            kh[k] = *reinterpret_cast<const uint4*>(Khi + kbase + static_cast<size_t>(r) * kQK + c * 8);
            kl[k] = *reinterpret_cast<const uint4*>(Klo + kbase + static_cast<size_t>(r) * kQK + c * 8);
        }
#pragma unroll
        for (int k = 0; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k; if (u >= kBK * 24) break; const int r = u / 24, c = u - r * 24;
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
        MLA_PT_INIT();
        __syncthreads();   // C0's sibling: every warp's previous-tile P/TcwA reads are done before the K staging below re-stages [Ks|Kl], which aliases those slices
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
        MLA_PT(0);   // K (and pre-registered V) landed
        const __half* Ks = Ksh[kNS == 2 ? (j & 1) : 0];
        const __half* Kl = Ks + kBK * kKS;
        const __half* Vs = Kl + kBK * kKS;
        const __half* Vl = Vs + kBK * kVS;

        // ---- scores of the warp's 16 rows against 32 keys
        float c1[kBK / 8][4], cx[kBK / 8][4];
#if defined(L32_MLA_C1)
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[kBK / 16], wcx[kBK / 16];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); if (kBK == 32) nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); if (kBK == 32) nvcuda::wmma::fill_fragment(wcx[1], 0.f);
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {   // one 96-dim Q half at a time; per-fragment k-chunk order 0..11 is unchanged
#pragma unroll
            for (int ks = 0; ks < 6; ++ks)
#pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int t = (part & 1) ? tb : ta, d = 96 * hb + 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
                    float2 v = make_float2(0.f, 0.f);
                    if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
                    uint32_t hi, lo;
                    split2(v.x, v.y, hi, lo);
                    const int rl = 8 * (part & 1) + g;
                    *reinterpret_cast<uint32_t*>(Qs + (w * 16 + rl) * kQH + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = hi;
                    *reinterpret_cast<uint32_t*>(Ql + (w * 16 + rl) * kQH + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = lo;
                }
            __syncwarp();
#pragma unroll
            for (int ks = 0; ks < 6; ++ks) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
                nvcuda::wmma::load_matrix_sync(fa, Qs + (w * 16) * kQH + 16 * ks, kQH);
                nvcuda::wmma::load_matrix_sync(fl, Ql + (w * 16) * kQH + 16 * ks, kQH);
#pragma unroll
                for (int q = 0; q < kBK / 16; ++q) {   // proj is dim-side: never shrinks with kBK
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                    nvcuda::wmma::load_matrix_sync(bh, Ks + 16 * q * kKS + 96 * hb + 16 * ks, kKS);
                    nvcuda::wmma::load_matrix_sync(bl, Kl + 16 * q * kKS + 96 * hb + 16 * ks, kKS);
                    nvcuda::wmma::mma_sync(wc1[q], fa, bh, wc1[q]);
                    nvcuda::wmma::mma_sync(wcx[q], fa, bl, wcx[q]);
                    nvcuda::wmma::mma_sync(wcx[q], fl, bh, wcx[q]);
                }
            }
        }
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 16 * kBK, wc1[0], 16, nvcuda::wmma::mem_row_major);
        if (kBK == 32) nvcuda::wmma::store_matrix_sync(c1_cw + w * 512 + 256, wc1[1], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 16 * kBK, wcx[0], 16, nvcuda::wmma::mem_row_major);
        if (kBK == 32) nvcuda::wmma::store_matrix_sync(cx_cw + w * 512 + 256, wcx[1], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)   // proj is dim-side: never shrinks with kBK
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tl = g + 4 * (i & 2);   // the pair's query row inside the warp's 16
                c1[n][i] = c1_cw[w * 16 * kBK + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
                cx[n][i] = cx_cw[w * 16 * kBK + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
            }
#elif defined(L32_MLA_VOLTA)
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[kBK / 16], wcx[kBK / 16];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); if (kBK == 32) nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); if (kBK == 32) nvcuda::wmma::fill_fragment(wcx[1], 0.f);
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
            nvcuda::wmma::load_matrix_sync(fa, Qs + (w * 16) * kQK + 16 * ks, kQK);
            nvcuda::wmma::load_matrix_sync(fl, Ql + (w * 16) * kQK + 16 * ks, kQK);
#pragma unroll
            for (int q = 0; q < kBK / 16; ++q) {   // proj is dim-side: never shrinks with kBK
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                nvcuda::wmma::load_matrix_sync(bh, Ks + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::load_matrix_sync(bl, Kl + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::mma_sync(wc1[q], fa, bh, wc1[q]);
                nvcuda::wmma::mma_sync(wcx[q], fa, bl, wcx[q]);
                nvcuda::wmma::mma_sync(wcx[q], fl, bh, wcx[q]);
            }
        }
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 16 * kBK, wc1[0], 16, nvcuda::wmma::mem_row_major);
        if (kBK == 32) nvcuda::wmma::store_matrix_sync(c1_cw + w * 512 + 256, wc1[1], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 16 * kBK, wcx[0], 16, nvcuda::wmma::mem_row_major);
        if (kBK == 32) nvcuda::wmma::store_matrix_sync(cx_cw + w * 512 + 256, wcx[1], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)   // proj is dim-side: never shrinks with kBK
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tl = g + 4 * (i & 2);   // the pair's query row inside the warp's 16
                c1[n][i] = c1_cw[w * 16 * kBK + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
                cx[n][i] = cx_cw[w * 16 * kBK + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
            }
#else
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)   // proj is dim-side: never shrinks with kBK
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
            for (int n = 0; n < kBK / 8; ++n)   // proj is dim-side: never shrinks with kBK {
                mma16816(c1[n], qh[ks], bh[n][0], bh[n][1]);
                mma16816(cx[n], qh[ks], bl[n][0], bl[n][1]);
                mma16816(cx[n], ql[ks], bh[n][0], bh[n][1]);
            }
        }
#endif

        MLA_PT(1);   // scores read back
        // ---- online softmax (rows a: elements 0, 1 of every n-tile; rows b: 2, 3)
        float s[kBK / 8][4];
        float mx_a = neg_inf, mx_b = neg_inf;
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)   // proj is dim-side: never shrinks with kBK
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key_local = kBK * j + 8 * n + 2 * tq + (i & 1);
                const int qpos = (i & 2) ? qb_pos : qa_pos;
                const bool vis = key_local < nk_valid && k0 + key_local <= qpos && ((i & 2) ? tb : ta) < N;
                const float v = vis ? (c1[n][i] + cx[n][i] * kInv2048) * scale : neg_inf;
                s[n][i] = v;
                if (i & 2) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        float corr_a, corr_b;
        if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : MLA_EXP(m_a - mn_a);
        if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : MLA_EXP(m_b - mn_b);
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)   // proj is dim-side: never shrinks with kBK
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float mn = (i & 2) ? mn_b : mn_a;
                const float p = (mn == neg_inf || s[n][i] == neg_inf) ? 0.0f : MLA_EXP(s[n][i] - mn);
                s[n][i] = p;
                if (i & 2) ps_b += p; else ps_a += p;
            }
        l_a = l_a * corr_a + ps_a;
        l_b = l_b * corr_b + ps_b;
        m_a = mn_a;
        m_b = mn_b;
        MLA_PT(2);   // softmax done

        // ---- O = O corr + P V
#pragma unroll
        for (int i = 0; i < 16; ++i) { acc[i][0] *= corr_a; acc[i][1] *= corr_a; acc[i][2] *= corr_b; acc[i][3] *= corr_b; }
#if defined(L32_MLA_VOLTA)
        __syncthreads();   // every warp has its scores in registers now: V may take the region that held them
        sts_v();
        if (j + 1 < ntiles) ldg_v(j + 1);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n) {   // P tiles (hi / lo): the warp's 16 rows x kBK keys, rows g and g+8 per lane
            uint32_t h2, l2;
            split2(s[n][0], s[n][1], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g) * kBK + 8 * n + 2 * tq) = l2;
            split2(s[n][2], s[n][3], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = l2;
        }
        __syncwarp();   // C0: the P tiles above are complete before any lane's load_matrix_sync reads them (independent thread scheduling)
#pragma unroll
        for (int f = 0; f < 4; ++f) {   // dim-block pairs (16 dim x 16): acc rows 2f and 2f + 1
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc[2], wtmp[2];
            nvcuda::wmma::fill_fragment(wacc[0], 0.f); nvcuda::wmma::fill_fragment(wacc[1], 0.f);
            nvcuda::wmma::fill_fragment(wtmp[0], 0.f); nvcuda::wmma::fill_fragment(wtmp[1], 0.f);
#pragma unroll
            for (int kk = 0; kk < kBK / 16; ++kk) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> fa, fl;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp, bq;
                    nvcuda::wmma::load_matrix_sync(fa, Vs + (16 * kk) * kVS + 16 * (2 * f + e), kVS);   // (rows = 16 dims, cols = 16 keys)
                    nvcuda::wmma::load_matrix_sync(fl, Vl + (16 * kk) * kVS + 16 * (2 * f + e), kVS);
                    nvcuda::wmma::load_matrix_sync(bp, Psh + w * 16 * kBK + 16 * kk, kBK);                    // (rows = 16 keys, cols = 16 tokens)
                    nvcuda::wmma::load_matrix_sync(bq, Psl + w * 16 * kBK + 16 * kk, kBK);
                    nvcuda::wmma::mma_sync(wacc[e], fa, bp, wacc[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fa, bq, wtmp[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fl, bp, wtmp[e]);
                }
            }
            __syncwarp();
            nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512, wacc[0], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512 + 256, wacc[1], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512, wtmp[0], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512 + 256, wtmp[1], 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int i = 4 * f; i < 4 * f + 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k = ((i >> 1) & 1) * 256 + (8 * (i & 1) + 2 * tq + (j & 1)) * 16 + g + ((j & 2) ? 8 : 0);
                    acc[i][j] += TcwA_cw[w * 512 + k] + kInv2048 * TcwX_cw[w * 512 + k];
                }
        }
#else
        uint32_t ph[2][4], pl[2][4];
#pragma unroll
        for (int kk = 0; kk < kBK / 16; ++kk) {   // 16-key halves of the tile: n-tiles 2 kk and 2 kk + 1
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
            for (int kk = 0; kk < kBK / 16; ++kk) {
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
        MLA_PT(3);         // PV + V-staging done for this tile
    }

    // ---- state out
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    if (ta < N) {
        const size_t ra = static_cast<size_t>(ta) * H + h;
#if defined(L32_MLA_DBG)
        if (blockIdx.y == 26)
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 4; ++j) printf("SLOT c%d_%dp%dn%d k%3d tok%3d j%d t%d v=%.9g\n", ntiles, k0, pos0, N, i, row0 + w * 16 + g + ((j & 2) ? 8 : 0), j, tq, acc[i][j]);
#endif
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + ra * kVD + 8 * i + 2 * tq) = make_float2(acc[i][0], acc[i][1]);
#if defined(L32_MLA_DBG)
        if (blockIdx.y == 26 && tq == 0) printf("EPI c%d_%dp%dn%d tok%d dg1000 v=%.9g\n", ntiles, k0, pos0, N, row0 + w * 16 + g, m_a);
        if (blockIdx.y == 26 && tq == 1) printf("EPI c%d_%dp%dn%d tok%d dg1001 v=%.9g\n", ntiles, k0, pos0, N, row0 + w * 16 + g, l_a);
#endif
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

#if defined(L32_MLA_NATIVE)
// The native-order sm_70 attention, REWRITTEN FROM SCRATCH (2027-01-02): the pair geometry (two warps sharing one token
// group, split by key half) failed relabeling attempts 1..3; this kernel drops it.  As in the default path, warp w owns
// 16 WHOLE tokens (rows row0 + 16w + {g, g+8}): the score pass covers ALL kBK keys of the tile and the full 192 dims,
// so each accumulator slot receives exactly one (token, dim) full-key sum, and every fragment is staged and read back
// ONCE, at the same site, with the default path's verified expressions (no cross-site relabeling is possible).
// kEWarps = 4 warps x 16 tokens = 64 rows/block; Q 49.2 KB + [Ks|Kl -> P -> TcwA/TcwX] 25.6 + [Vs|Vl -> c1/cx] 17.4 = 92.2 KB.
template <int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 1) mla_exp_attn70k_kernel(const float* __restrict__ q, const __half* __restrict__ Khi, const __half* __restrict__ Klo, const __half* __restrict__ Vhi,
                                                                        const __half* __restrict__ Vlo, float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S,
                                                                        int nk_valid, int first, float scale) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Qs = reinterpret_cast<__half*>(smem_raw);
    __half* Ql = Qs + WARPS * 16 * kQK;
    unsigned char* stage = smem_raw + WARPS * 16 * kQK * 2 * sizeof(__half);
    __half* Ks = reinterpret_cast<__half*>(stage);
    __half* Kl = Ks + kBK * kKS;
    __half* Vs = Kl + kBK * kKS;
    __half* Vl = Vs + kBK * kVS;
    float* c1_cw = reinterpret_cast<float*>(stage + 2 * kBK * kKS * sizeof(__half));   // c1/cx tiles live where Vs/Vl will
    float* cx_cw = c1_cw + WARPS * 16 * kBK;
    __half* Psh = reinterpret_cast<__half*>(stage);                                     // K is dead once the scores are read back: P, then TcwA/TcwX alias it
    __half* Psl = Psh + WARPS * 16 * kBK;
    float* TcwA_cw = reinterpret_cast<float*>(Psl + WARPS * 16 * kBK);
    float* TcwX_cw = TcwA_cw + WARPS * 512;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.y, row0 = blockIdx.x * 16 * WARPS;
    if (row0 >= N) return;
    const int t_last = min(N - 1, row0 + 16 * WARPS - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);   // slab keys that any row of the block can see
    const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    if (ntiles == 0 && !first) return;
    const int ta = row0 + w * 16 + g, tb = ta + 8;   // the warp's 16 tokens
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));

    // query (hi / lo): every k-step's 16 dims are staged once, full stride, at the warp's row pair (the default's map)
#pragma unroll
    for (int ks = 0; ks < 12; ++ks)
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int t = (part & 1) ? tb : ta, d = 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
            float2 v = make_float2(0.f, 0.f);
            if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
            uint32_t hi, lo;
            split2(v.x, v.y, hi, lo);
            const int rl = 8 * (part & 1) + g;
            *reinterpret_cast<uint32_t*>(Qs + (w * 16 + rl) * kQK + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = hi;
            *reinterpret_cast<uint32_t*>(Ql + (w * 16 + rl) * kQK + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = lo;
        }

    float acc[16][4];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;   // l: this lane's partial (the quad's sum is the row's)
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

    constexpr int kKPer = (kBK * 24 + 32 * WARPS - 1) / (32 * WARPS);
    constexpr int kVPer = kBK * 16 / (32 * WARPS);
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
#pragma unroll
        for (int k = 0; k < kVPer; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            *reinterpret_cast<uint4*>(Vs + r * kVS + c * 8) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + r * kVS + c * 8) = rw_[k];
        }
    };
    uint4 kh_[kKPer], kl_[kKPer];
    auto ldg_k = [&](int j) {   // K's bytes ride into shared memory through registers one phase ahead of when they are read (V already did; K now joins it -- the old "changed results" worry was the projection race C7 fixed)
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kQK;
#pragma unroll
        for (int k = 0; k < kKPer; ++k) {
            const int u = tid + 32 * WARPS * k; if (u >= kBK * 24) break; const int r = u / 24, c = u - r * 24;
            kh_[k] = *reinterpret_cast<const uint4*>(Khi + b + static_cast<size_t>(r) * kQK + c * 8);
            kl_[k] = *reinterpret_cast<const uint4*>(Klo + b + static_cast<size_t>(r) * kQK + c * 8);
        }
    };
    if (ntiles > 0) { ldg_k(0); ldg_v(0); }
    for (int j = 0; j < ntiles; ++j) {
        MLA_PT_INIT();
        __syncthreads();   // the stage is free for tile j
        {   // K's registers land in the stage (tile j + 1's preload was issued once its smem died, inside the previous pass)
#pragma unroll
            for (int k = 0; k < kKPer; ++k) {
                const int u = tid + 32 * WARPS * k; if (u >= kBK * 24) break; const int r = u / 24, c = u - r * 24;
                *reinterpret_cast<uint4*>(Ks + r * kKS + c * 8) = kh_[k];
                *reinterpret_cast<uint4*>(Kl + r * kKS + c * 8) = kl_[k];
            }
        }
        __syncthreads();
        MLA_PT(0);   // K landed, V pre-registered
        // ---- scores of the warp's 16 rows against all kBK keys of the tile
        float c1[kBK / 8][4], cx[kBK / 8][4];
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[kBK / 16], wcx[kBK / 16];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); if (kBK == 32) nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); if (kBK == 32) nvcuda::wmma::fill_fragment(wcx[1], 0.f);
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
            nvcuda::wmma::load_matrix_sync(fa, Qs + (w * 16) * kQK + 16 * ks, kQK);
            nvcuda::wmma::load_matrix_sync(fl, Ql + (w * 16) * kQK + 16 * ks, kQK);
#pragma unroll
            for (int q = 0; q < kBK / 16; ++q) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                nvcuda::wmma::load_matrix_sync(bh, Ks + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::load_matrix_sync(bl, Kl + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::mma_sync(wc1[q], fa, bh, wc1[q]);
                nvcuda::wmma::mma_sync(wcx[q], fa, bl, wcx[q]);
                nvcuda::wmma::mma_sync(wcx[q], fl, bh, wcx[q]);
            }
        }
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 16 * kBK, wc1[0], 16, nvcuda::wmma::mem_row_major);
        if (kBK == 32) nvcuda::wmma::store_matrix_sync(c1_cw + w * 512 + 256, wc1[1], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 16 * kBK, wcx[0], 16, nvcuda::wmma::mem_row_major);
        if (kBK == 32) nvcuda::wmma::store_matrix_sync(cx_cw + w * 512 + 256, wcx[1], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tl = g + 4 * (i & 2);   // the pair's query row inside the warp's 16
                c1[n][i] = c1_cw[w * 16 * kBK + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
                cx[n][i] = cx_cw[w * 16 * kBK + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
            }
        MLA_PT(1);   // scores read back
        if (j + 1 < ntiles) ldg_k(j + 1);   // the next tile's K leaves global while softmax/PV run
        // ---- online softmax (rows a: elements 0, 1 of every n-tile; rows b: 2, 3)
        float s[kBK / 8][4];
        float mx_a = neg_inf, mx_b = neg_inf;
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key_local = kBK * j + 8 * n + 2 * tq + (i & 1);
                const int qpos = (i & 2) ? qb_pos : qa_pos;
                const bool vis = key_local < nk_valid && k0 + key_local <= qpos && ((i & 2) ? tb : ta) < N;
                const float v = vis ? (c1[n][i] + cx[n][i] * kInv2048) * scale : neg_inf;
                s[n][i] = v;
                if (i & 2) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        float corr_a, corr_b;
        if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : MLA_EXP(m_a - mn_a);
        if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : MLA_EXP(m_b - mn_b);
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float mn = (i & 2) ? mn_b : mn_a;
                const float p = (mn == neg_inf || s[n][i] == neg_inf) ? 0.0f : MLA_EXP(s[n][i] - mn);
                s[n][i] = p;
                if (i & 2) ps_b += p; else ps_a += p;
            }
        l_a = l_a * corr_a + ps_a;
        l_b = l_b * corr_b + ps_b;
        m_a = mn_a;
        m_b = mn_b;
        MLA_PT(2);   // softmax done

        // ---- O = O corr + P V
#pragma unroll
        for (int i = 0; i < 16; ++i) { acc[i][0] *= corr_a; acc[i][1] *= corr_a; acc[i][2] *= corr_b; acc[i][3] *= corr_b; }
        __syncthreads();   // every warp has its scores in registers now: V may take the region that held them
        sts_v();
        if (j + 1 < ntiles) ldg_v(j + 1);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < kBK / 8; ++n) {   // P tiles (hi / lo): the warp's 16 rows x kBK keys, rows g and g+8 per lane
            uint32_t h2, l2;
            split2(s[n][0], s[n][1], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g) * kBK + 8 * n + 2 * tq) = l2;
            split2(s[n][2], s[n][3], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = l2;
        }
        __syncwarp();   // the P tiles are complete before any lane's load_matrix_sync reads them
#pragma unroll
        for (int f = 0; f < 4; ++f) {   // dim-block pairs (16 dim x 16): acc rows 2f and 2f + 1
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc[2], wtmp[2];
            nvcuda::wmma::fill_fragment(wacc[0], 0.f); nvcuda::wmma::fill_fragment(wacc[1], 0.f);
            nvcuda::wmma::fill_fragment(wtmp[0], 0.f); nvcuda::wmma::fill_fragment(wtmp[1], 0.f);
#pragma unroll
            for (int kk = 0; kk < kBK / 16; ++kk) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> fa, fl;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp, bq;
                    nvcuda::wmma::load_matrix_sync(fa, Vs + (16 * kk) * kVS + 16 * (2 * f + e), kVS);   // (rows = 16 dims, cols = 16 keys)
                    nvcuda::wmma::load_matrix_sync(fl, Vl + (16 * kk) * kVS + 16 * (2 * f + e), kVS);
                    nvcuda::wmma::load_matrix_sync(bp, Psh + w * 16 * kBK + 16 * kk, kBK);               // (rows = 16 keys, cols = 16 tokens)
                    nvcuda::wmma::load_matrix_sync(bq, Psl + w * 16 * kBK + 16 * kk, kBK);
                    nvcuda::wmma::mma_sync(wacc[e], fa, bp, wacc[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fa, bq, wtmp[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fl, bp, wtmp[e]);
                }
            }
            __syncwarp();
            nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512, wacc[0], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512 + 256, wacc[1], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512, wtmp[0], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512 + 256, wtmp[1], 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int i = 4 * f; i < 4 * f + 4; ++i)
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int k = ((i >> 1) & 1) * 256 + (8 * (i & 1) + 2 * tq + (jj & 1)) * 16 + g + ((jj & 2) ? 8 : 0);
                    acc[i][jj] += TcwA_cw[w * 512 + k] + kInv2048 * TcwX_cw[w * 512 + k];
                }
        }
        MLA_PT(3);   // PV + V-staging done for this tile
    }

    // ---- state out
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    if (ta < N) {
        const size_t ra = static_cast<size_t>(ta) * H + h;
#if defined(L32_MLA_DBG)
        if (blockIdx.y == 26)
            for (int i = 0; i < 16; ++i)
                for (int j = 0; j < 4; ++j) printf("SLOT c%d_%dp%dn%d k%3d tok%3d j%d t%d v=%.9g\n", ntiles, k0, pos0, N, i, row0 + w * 16 + g + ((j & 2) ? 8 : 0), j, tq, acc[i][j]);
#endif
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + ra * kVD + 8 * i + 2 * tq) = make_float2(acc[i][0], acc[i][1]);
#if defined(L32_MLA_DBG)
        if (blockIdx.y == 26 && tq == 0) printf("EPI c%d_%dp%dn%d tok%d dg1000 v=%.9g\n", ntiles, k0, pos0, N, row0 + w * 16 + g, m_a);
        if (blockIdx.y == 26 && tq == 1) printf("EPI c%d_%dp%dn%d tok%d dg1001 v=%.9g\n", ntiles, k0, pos0, N, row0 + w * 16 + g, l_a);
#endif
        if (tq == 0) { ML[ra * 2] = m_a; ML[ra * 2 + 1] = l_a; }
    }
    if (tb < N) {
        const size_t rb = static_cast<size_t>(tb) * H + h;
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + rb * kVD + 8 * i + 2 * tq) = make_float2(acc[i][2], acc[i][3]);
        if (tq == 0) { ML[rb * 2] = m_b; ML[rb * 2 + 1] = l_b; }
    }
}
#endif

// U16 (plan E10 + C3 + E5): sm_70 fragment-path build switch, default OFF here so a plain sm_70 build stays byte-identical to golden (unlike
// the other branch, where it is the default).  Native builds opt in with -DL32_MLA_FRAG=1; STRATA_L32_MLA_FRAG=0 still turns it off at run
// time, and a failed accumulator-layout probe turns it off by itself.  The PV switch is shared with the staged kernel.
#ifndef L32_MLA_FRAG
#define L32_MLA_FRAG 0
#endif
#ifndef L32_MLA_PV_TILES
#define L32_MLA_PV_TILES 4
#endif
static_assert(L32_MLA_PV_TILES == 2 || L32_MLA_PV_TILES == 4, "L32_MLA_PV_TILES must be 2 or 4");

// keeps an operand's hi / lo split finite: a value fp16 rounds to +-Inf (|x| >= 65520) would make hi = Inf and lo = -Inf, and the cross
// terms hi*lo + lo*hi = NaN would spread through the whole row.  Inputs below 65520 pass unchanged, and NaN stays NaN.
__device__ __forceinline__ float sat_f16_split(float x) { return (fabsf(x) < 65520.0f || isnan(x)) ? x : copysignf(65504.0f, x); }

constexpr int round64(int n) { return (n + 63) / 64 * 64; }


#if L32_MLA_FRAG
// ---------------------------------------------------------------------------------------------------------------- sm_70 fragment path
// Plan items E10 + C3 + E5.  The staged sm_70 kernel above round-trips every score tile (c1 / cx) and every P.V result (TcwA / TcwX) through
// shared memory because it assumes nothing about the WMMA fragment layout, and keeps Q (51 KB) in shared memory: 97 KB per block, one
// 4-warp block per SM, latency bound (V100 runs 1-2: tensor pipe ~25% active, "wait" the top stall).  Here the accumulator layout is
// known (checked on the device by mla_exp_probe70_kernel before the host picks this kernel), so
//   - E10: the scores are read straight out of the QK accumulators;
//   - C3:  O lives in eight persistent accumulator fragments (O^T tiles, 16 dims x 16 tokens) across the slab;
//   - E5:  Q is split into hi / lo planes in global memory once per prefill call (mla_exp_qsplit_kernel) and loaded from there;
// which leaves K + V tiles (P aliases K) and a 256 B corr table: 43,264 B per block, so two blocks (8 warps) fit on an SM.
// Per element, P and O are computed by the same expressions on the same values as the staged kernel; the row sum l is added in a
// different lane grouping (the lanes own other keys of a row), so results move at ULP level.

// sm_70 WMMA f32 accumulator map: element t of lane l holds (row acc_r, col acc_c) of the 16x16 tile.  Documented by ai-bond
// (mma_m16n16k16.h, BSD-3) and consistent with CUTLASS / TurboMind / upstream's mma884; the probe checks it before it is relied on.
__device__ __forceinline__ int acc_r(int l, int t) { return (l & 1) + ((l >> 4) & 1) * 4 + ((l >> 2) & 1) * 8 + (t & 2); }
__device__ __forceinline__ int acc_c(int l, int t) { return (l & 10) + (t & 1) + (t & 4); }

// one warp; *ok_out = 1 when a tile loaded with load_matrix_sync AND two mma_sync results follow acc_r / acc_c on every lane
__global__ void mla_exp_probe70_kernel(int* __restrict__ ok_out) {
#if defined(L32_MLA_VOLTA)
    __shared__ float pr[256];
    __shared__ __half ar[256], br[256], ac[256], bc[256];
    const int lane = threadIdx.x;
    for (int e = lane; e < 256; e += 32) {
        const int r = e >> 4, c = e & 15;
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
    ok = __all_sync(0xffffffffu, ok);
    if (lane == 0) *ok_out = ok ? 1 : 0;
#else
    if (threadIdx.x == 0) *ok_out = 0;
#endif
}

// Q fp32 [N][H][192] -> hi / lo fp16 planes [H][Npad][192] (rows N .. Npad-1 zero), the same split2 / clamp as the staged kernel's Q
// staging, so the fragments loaded from here hold the same bits.  grid (Npad, H), 96 threads (one dim pair each)
__global__ void mla_exp_qsplit_kernel(const float* __restrict__ q, __half* __restrict__ Qhi, __half* __restrict__ Qlo, int N, int Npad, int H) {
    const int t = blockIdx.x, h = blockIdx.y, d = 2 * static_cast<int>(threadIdx.x);
    float2 v = make_float2(0.f, 0.f);
    if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
    v.x = sat_f16_split(v.x);
    v.y = sat_f16_split(v.y);
    uint32_t hi, lo;
    split2(v.x, v.y, hi, lo);
    const size_t o = (static_cast<size_t>(h) * Npad + t) * kQK + d;
    *reinterpret_cast<uint32_t*>(Qhi + o) = hi;
    *reinterpret_cast<uint32_t*>(Qlo + o) = lo;
}

constexpr size_t kSmem70F = kStageBytes + 4 * 16 * sizeof(float);   // [Ks | Kl | Vs | Vl] + corr[4 warps][16]: 43,264 B, two blocks per SM
constexpr size_t kSmem70D = kStageBytes + (2 * 2 * 32 * 32 + 64) * sizeof(float);   // U22 SPLIT-D: stage + PART 16 KB + corr 64: 59,648 B, one 8-warp block per SM (Q lives in fragments, not smem)
constexpr size_t kSmem70SO = kStageBytes + size_t(2 * 2 * 64 * 40) * sizeof(__half) + 2 * 64 * sizeof(float);   // U24 S/O: stage 43 KB + P planes x2 tiles 20 KB + corr x2 512 B = 64,000 B

// grid (Npad / 64, H), 128 threads (4 warps of 16 query rows).  SPLITX = E9b, opt-in here via STRATA_L32_MLA_SPLITX (the staged kernels have no such switch).
// U19 (split-KV, flash-decoding): with nsplit > 1 each block of grid.z covers slab keys [z * npz * 32, min((z + 1) * npz, ntiles) * 32), nsplit == ntiles_all / nsplit rounded up, and writes an independent partial
// (O at Oacc + slot * slot_o, m / l at ML + slot * slot_m); the host launches one slab per call and mla_exp_merge70_kernel folds the slots back exactly.  nsplit == 1 (default): z = 0, slot_o / slot_m add nothing, byte-identical.
template <bool SPLITX>
__global__ void __launch_bounds__(128, 2) mla_exp_attn70_kernel(const __half* __restrict__ Qhi, const __half* __restrict__ Qlo, int Npad, const __half* __restrict__ Khi,
                                                                const __half* __restrict__ Klo, const __half* __restrict__ Vhi, const __half* __restrict__ Vlo,
                                                                float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S, int nk_valid,
                                                                int first, float scale, int nsplit, size_t slot_o, size_t slot_m) {
#if defined(L32_MLA_VOLTA)
    constexpr int WARPS = 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ks = reinterpret_cast<__half*>(smem_raw);
    __half* Kl = Ks + kBK * kKS;
    __half* Vs = Kl + kBK * kKS;
    __half* Vl = Vs + kBK * kVS;
    float* corr_sh = reinterpret_cast<float*>(Vl + kBK * kVS);   // [WARPS][16]: every token's corr, for the O^T layout
    __half* Psh = Ks;                                             // P tiles (hi / lo) take Ks / Kl once every warp's QK is done.  U18 probe: stride 36 (odd in WORDS) instead of 32 -- P rows land on all 32 banks
    constexpr int kPB = 40;   // multiple of 8 halves (the fragment loads vectorize to 16 B) but odd in WORDS: rows rotate banks
    __half* Psl = Psh + WARPS * 16 * kPB;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h = blockIdx.y, row0 = static_cast<int>(gridDim.x - 1 - blockIdx.x) * 16 * WARPS;   // longest blocks first (C5)
    if (row0 >= N && nsplit == 1) return;   // chain blocks past the tokens hold no state and exit; split mode must still write each of its tokens' per-slot m / l / O (it never reads them back, and the merge skips slots with m = -inf)
    const int t_last = min(N - 1, row0 + 16 * WARPS - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);
    const int ntiles_all = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;   // this block's token window sees these tiles of the slab
    const int z = static_cast<int>(blockIdx.z);                      // U19: this block covers tiles [j0, j1) of them, and writes slot z (z = 0, j0 = 0, j1 = all when nsplit == 1)
    const int npz = (ntiles_all + nsplit - 1) / nsplit;
    const int j0 = z * npz, j1 = min(ntiles_all, j0 + npz);
    if (j1 == 0 && !first) return;
    Oacc += static_cast<size_t>(z) * slot_o;
    ML += static_cast<size_t>(z) * slot_m;
    const int t_first = row0 + w * 16;
    // score layout: this lane holds rows r0 and r0 + 2 of the warp's 16; lanes l, l^2, l^8, l^10 share them (4 keys each per 16-key tile)
    const int r0 = acc_r(lane, 0);
    const int ta = t_first + r0, tb = ta + 2;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const bool owner = (lane & 10) == 0;   // one lane per row pair writes m / l / corr
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));
    const __half* qh = Qhi + (static_cast<size_t>(h) * Npad + t_first) * kQK;
    const __half* ql = Qlo + (static_cast<size_t>(h) * Npad + t_first) * kQK;

    // O^T: oacc[d] element e = (dim 16 d + acc_r(lane, e), token t_first + acc_c(lane, e))
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> oacc[8];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;   // l: this lane's partial sum (the four lanes' sum is the row's)
#pragma unroll
    for (int d = 0; d < 8; ++d) nvcuda::wmma::fill_fragment(oacc[d], 0.f);
    if (!first) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; m_a = ML[r * 2]; l_a = owner ? ML[r * 2 + 1] : 0.f; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; m_b = ML[r * 2]; l_b = owner ? ML[r * 2 + 1] : 0.f; }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = t_first + acc_c(lane, e);
            if (tok < N) {
                const float* src = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + acc_r(lane, e);
#pragma unroll
                for (int d = 0; d < 8; ++d) oacc[d].x[e] = src[16 * d];
            }
        }
    }

    // V through registers one tile ahead; K with all loads issued before the stores (C4a)
    uint4 rv_[4], rw_[4];
    auto ldg_v = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            rv_[k] = *reinterpret_cast<const uint4*>(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw_[k] = *reinterpret_cast<const uint4*>(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto sts_v = [&]() {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            *reinterpret_cast<uint4*>(Vs + r * kVS + c * 8) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + r * kVS + c * 8) = rw_[k];
        }
    };
    auto ld_k = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kQK;
        uint4 kh[6], kl[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            kh[k] = *reinterpret_cast<const uint4*>(Khi + b + static_cast<size_t>(r) * kQK + c * 8);
            kl[k] = *reinterpret_cast<const uint4*>(Klo + b + static_cast<size_t>(r) * kQK + c * 8);
        }
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int u = tid + 32 * WARPS * k, r = u / 24, c = u - r * 24;
            *reinterpret_cast<uint4*>(Ks + r * kKS + c * 8) = kh[k];
            *reinterpret_cast<uint4*>(Kl + r * kKS + c * 8) = kl[k];
        }
    };
#if defined(L32_MLA_PHASE_TIMERS)
    MLA_PT_INIT();   // same P0 pattern as the staged kernel: [0] load [1] score [2] softmax [3] PV
#endif
    if (j1 > j0) ldg_v(j0);
    for (int j = j0; j < j1; ++j) {
        ld_k(j);
        sts_v();                         // the V region is free: no score tiles are staged in it any more
        if (j + 1 < j1) ldg_v(j + 1);
        __syncthreads();                 // K(j) and V(j) are in shared memory
        MLA_PT(0);
        // ---- scores of the warp's 16 rows against 32 keys: Q from global (L1 / L2), K from shared memory
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[2], wcx[2], wcy[2];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); nvcuda::wmma::fill_fragment(wcx[1], 0.f);
        if (SPLITX) { nvcuda::wmma::fill_fragment(wcy[0], 0.f); nvcuda::wmma::fill_fragment(wcy[1], 0.f); }
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
            nvcuda::wmma::load_matrix_sync(fa, qh + 16 * ks, kQK);
            nvcuda::wmma::load_matrix_sync(fl, ql + 16 * ks, kQK);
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
        if (SPLITX) {
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) wcx[q].x[t] += wcy[q].x[t];
        }

        MLA_PT(1);
        // ---- online softmax straight from the accumulators (E10): element t of tile q = (row acc_r(lane, t), key 16 q + acc_c(lane, t))
        float s[2][8];
        float mx_a = neg_inf, mx_b = neg_inf;
        const int key_last = kBK * j + kBK - 1;
        const bool all_vis = key_last < nk_valid && k0 + key_last <= pos0 + t_first && t_first + 15 < N;   // E3, warp-uniform
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const bool rb = (t & 2) != 0;
                float v = (wc1[q].x[t] + wcx[q].x[t] * kInv2048) * scale;
                if (!all_vis) {
                    const int key_local = kBK * j + 16 * q + acc_c(lane, t);
                    const bool vis = key_local < nk_valid && k0 + key_local <= (rb ? qb_pos : qa_pos) && (rb ? tb : ta) < N;
                    if (!vis) v = neg_inf;
                }
                s[q][t] = v;
                if (rb) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        float corr_a, corr_b;
        if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : __expf(m_a - mn_a);
        if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : __expf(m_b - mn_b);
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float mn = (t & 2) ? mn_b : mn_a;
                const float p = (mn == neg_inf || s[q][t] == neg_inf) ? 0.0f : __expf(s[q][t] - mn);
                s[q][t] = p;
                if (t & 2) ps_b += p; else ps_a += p;
            }
        l_a = l_a * corr_a + ps_a;
        l_b = l_b * corr_b + ps_b;
        m_a = mn_a;
        m_b = mn_b;

        // ---- O = O corr: O^T element e belongs to token acc_c(lane, e), whose corr the row's owner lane publishes (E2 skip as before)
        if (owner) { corr_sh[w * 16 + r0] = corr_a; corr_sh[w * 16 + r0 + 2] = corr_b; }
        __syncwarp();
        if (__any_sync(0xffffffffu, corr_a != 1.0f || corr_b != 1.0f)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c = corr_sh[w * 16 + acc_c(lane, e)];
#pragma unroll
                for (int d = 0; d < 8; ++d) oacc[d].x[e] *= c;
            }
        }
        __syncthreads();   // every warp is done reading Ks / Kl: the P tiles may take them

        // ---- P (hi / lo) to shared memory, rows = tokens, cols = keys; elements t, t+1 are adjacent keys of one row
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int t = 0; t < 8; t += 2) {
                uint32_t h2, l2;
                split2(s[q][t], s[q][t + 1], h2, l2);
                const int o = (w * 16 + acc_r(lane, t)) * kPB + 16 * q + acc_c(lane, t);
                *reinterpret_cast<uint32_t*>(Psh + o) = h2;
                *reinterpret_cast<uint32_t*>(Psl + o) = l2;
            }
        __syncwarp();   // the warp's P tiles are complete before load_matrix_sync reads other lanes' writes
        MLA_PT(2);
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp[2], bq[2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            nvcuda::wmma::load_matrix_sync(bp[kk], Psh + w * 16 * kPB + 16 * kk, kPB);   // (rows = 16 keys, cols = 16 tokens)
            nvcuda::wmma::load_matrix_sync(bq[kk], Psl + w * 16 * kPB + 16 * kk, kPB);
        }

        // ---- O^T += V^T P^T, kPVT dim tiles per pass (E9a); the per-element sum is the staged kernel's acc += A + X / 2048 (C3)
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
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> fa, fl;
                    nvcuda::wmma::load_matrix_sync(fa, Vs + (16 * kk) * kVS + 16 * (kPVT * f + e), kVS);   // (rows = 16 dims, cols = 16 keys)
                    nvcuda::wmma::load_matrix_sync(fl, Vl + (16 * kk) * kVS + 16 * (kPVT * f + e), kVS);
                    nvcuda::wmma::mma_sync(wacc[e], fa, bp[kk], wacc[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fa, bq[kk], wtmp[e]);
                    if (SPLITX) nvcuda::wmma::mma_sync(wtmq[e], fl, bp[kk], wtmq[e]);
                    else        nvcuda::wmma::mma_sync(wtmp[e], fl, bp[kk], wtmp[e]);
                }
            }
#pragma unroll
            for (int e = 0; e < kPVT; ++e)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (SPLITX) wtmp[e].x[t] += wtmq[e].x[t];
                    oacc[kPVT * f + e].x[t] += wacc[e].x[t] + kInv2048 * wtmp[e].x[t];
                }
        }
        __syncthreads();   // P (in Ks / Kl) and V are free for tile j + 1
        MLA_PT(3);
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
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int tok = t_first + acc_c(lane, e);
        if (tok < N) {
            float* dst = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + acc_r(lane, e);
#pragma unroll
            for (int d = 0; d < 8; ++d) dst[16 * d] = oacc[d].x[e];
        }
    }
#endif
}

// U22 SPLIT-D (1Cat/llama.cpp-v100 pattern): 8 warps = 2 groups x 4; group g owns QK dims [96g,96g+96) and VD dims [64g,64g+64).
// Both groups touch ALL 64 rows of the block's window; the warp's 16-row x 96-dim x 2-plane Q slice is loaded into fragments ONCE (48 regs -- U13's Q-in-fragments finally fits because D halved) and never re-read per tile.
// Partial inner products stay in registers; the PARTNER group's score partials travel through smem (PART) to the owner group, which finalizes, softmaxes (exactly the chain's recursion) and writes the shared P plane.  Row ownership: group g softmaxes rows [32g, 32g+32) (owner warp index u = w&3 covers 16 rows, exactly today's per-warp count); inactive-group warps idle at the barrier -- per-warp softmax cost is UNCHANGED.
// Numerics: one fp32 add ORDER change (partialA + partialB summed per phase instead of per-k-seg) -- the same ULP class the split-KV gate round already certified.  Chain (nsplit==1) and split (nsplit>1) both supported; state layout identical.
__global__ void __launch_bounds__(256, 1) mla_exp_attn70d_kernel(const __half* __restrict__ Qhi, const __half* __restrict__ Qlo, int Npad, const __half* __restrict__ Khi,
                                                                 const __half* __restrict__ Klo, const __half* __restrict__ Vhi, const __half* __restrict__ Vlo,
                                                                 float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S, int nk_valid,
                                                                 int first, float scale, int nsplit, size_t slot_o, size_t slot_m) {
#if defined(L32_MLA_VOLTA)
    constexpr int kQHD = kQK / 2, kVHD = kVD / 2, kPBd = 40;   // per-group dim halves; P plane stride as in the chain kernel
    extern __shared__ __align__(16) unsigned char smem_raw[];   // [Ks|Kl|Vs|Vl] exactly as the chain kernel, then PART and corr
    __half* Ks = reinterpret_cast<__half*>(smem_raw);
    __half* Kl = Ks + kBK * kKS;
    __half* Vs = Kl + kBK * kKS;
    __half* Vl = Vs + kBK * kVS;
    float* PD = reinterpret_cast<float*>(Vl + kBK * kVS);        // PART: [2 owner-groups][2 planes(c1,cx)][32 rows][32 keys] floats = 16 KB, SEPARATE (V must live through PV while partials still live)
    float* corr_sh = PD + 2 * 2 * 32 * 32;                        // [64]
    __half* Psh = Ks;                                             // P planes alias Ks (both dead once every warp's score is done); 2 x 64 x 40 halves = 10.2 KB <= Ks + Kl
    __half* Psl = Psh + 64 * kPBd;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = w >> 2, u = w & 3;                              // group / row-slice (this warp's 16 rows are GLOBAL rows u*16..u*16+15, both groups cover all 64)
    const bool act = (g == 0) == (u < 2);                         // softmax-owner warp: group g owns rows [32g, 32g+32) -> u = 2g + {0,1}; !act warps route their partials through PD
    const int h = blockIdx.y, row0 = static_cast<int>(gridDim.x - 1 - blockIdx.x) * 64;
    if (row0 >= N && nsplit == 1) return;
    const int t_last = min(N - 1, row0 + 63);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);
    const int ntiles_all = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    const int z = static_cast<int>(blockIdx.z);
    const int npz = (ntiles_all + nsplit - 1) / nsplit;
    const int j0 = z * npz, j1 = min(ntiles_all, j0 + npz);
    if (j1 == 0 && !first) return;
    Oacc += static_cast<size_t>(z) * slot_o;
    ML += static_cast<size_t>(z) * slot_m;
    const int t_first = row0 + u * 16;                                        // this warp's 16 rows (both groups cover all 64)
    const int r0 = acc_r(lane, 0);
    const int ta = t_first + r0, tb = ta + 2;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const bool owner = (lane & 10) == 0;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> oacc[4];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) nvcuda::wmma::fill_fragment(oacc[d], 0.f);
    if (!first) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; m_a = ML[r * 2]; l_a = owner ? ML[r * 2 + 1] : 0.f; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; m_b = ML[r * 2]; l_b = owner ? ML[r * 2 + 1] : 0.f; }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = t_first + acc_c(lane, e);
            if (tok < N) {
                const float* src = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + g * kVHD + acc_r(lane, e);
#pragma unroll
                for (int d = 0; d < 4; ++d) oacc[d].x[e] = src[16 * d];
            }
        }
    }

    // ---- Q in fragments ONCE: this warp's 16 rows x 96 dims x 2 planes (the win: no per-tile Q loads, half-D is why U13 could fit)
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa[6], fl[6];
    {
        const __half* qh = Qhi + (static_cast<size_t>(h) * Npad + row0 + u * 16) * kQK + g * kQHD;
        const __half* ql = Qlo + (static_cast<size_t>(h) * Npad + row0 + u * 16) * kQK + g * kQHD;
#pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            nvcuda::wmma::load_matrix_sync(fa[ks], qh + 16 * ks, kQK);
            nvcuda::wmma::load_matrix_sync(fl[ks], ql + 16 * ks, kQK);
        }
    }

    uint4 rv_[2], rw_[2];
    auto ldg_v = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int uu = tid + 256 * k, r = uu >> 4, c = uu & 15;
            rv_[k] = *reinterpret_cast<const uint4*>(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw_[k] = *reinterpret_cast<const uint4*>(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto sts_v = [&]() {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int uu = tid + 256 * k, r = uu >> 4, c = uu & 15;
            *reinterpret_cast<uint4*>(Vs + static_cast<size_t>(r) * kVS + c * 8) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + static_cast<size_t>(r) * kVS + c * 8) = rw_[k];
        }
    };
    auto ld_k = [&](int j) {                                                        // full K tile exactly as the chain kernel; each group's score loop reads only its 96-col half at g*kQHD
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kQK;
        uint4 kh[3], kl[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int uu = tid + 256 * k, r = uu / 24, c = uu - 24 * (uu / 24);
            kh[k] = *reinterpret_cast<const uint4*>(Khi + b + static_cast<size_t>(r) * kQK + c * 8);
            kl[k] = *reinterpret_cast<const uint4*>(Klo + b + static_cast<size_t>(r) * kQK + c * 8);
            *reinterpret_cast<uint4*>(Ks + static_cast<size_t>(r) * kKS + c * 8) = kh[k];
            *reinterpret_cast<uint4*>(Kl + static_cast<size_t>(r) * kKS + c * 8) = kl[k];
        }
    };
    if (j1 > j0) ldg_v(j0);
    for (int j = j0; j < j1; ++j) {
        ld_k(j);
        sts_v();
        if (j + 1 < j1) ldg_v(j + 1);
        __syncthreads();                                                            // K(j), V(j) live
        // ---- score: this group's 96-dim half only; Q from fragments (loaded once), K from shared at g*kQHD.  wc1 = Qhi.Khi sum, wcx = the two cross sums (exactly the chain kernel's SPLITX-off folding).
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[2], wcx[2];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); nvcuda::wmma::fill_fragment(wcx[1], 0.f);
#pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                nvcuda::wmma::load_matrix_sync(bh, Ks + static_cast<size_t>(16 * q) * kKS + g * kQHD + 16 * ks, kKS);
                nvcuda::wmma::load_matrix_sync(bl, Kl + static_cast<size_t>(16 * q) * kKS + g * kQHD + 16 * ks, kKS);
                nvcuda::wmma::mma_sync(wc1[q], fa[ks], bh, wc1[q]);
                nvcuda::wmma::mma_sync(wcx[q], fa[ks], bl, wcx[q]);
                nvcuda::wmma::mma_sync(wcx[q], fl[ks], bh, wcx[q]);
            }
        }
        // ---- the !act warps' partials (rows owned by the other group) travel through PD; pairs (t, t+1) are adjacent keys of one row, float2-aligned like the P stores
        if (!act) {
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    const int o = (u >> 1) * 2, rl = (u & 1) * 16 + acc_r(lane, t);   // owner group (own g excluded by !act), local row
                    *reinterpret_cast<float2*>(PD + (size_t(o + 0) * 32 + rl) * 32 + 16 * q + acc_c(lane, t)) = make_float2(wc1[q].x[t], wc1[q].x[t + 1]);
                    *reinterpret_cast<float2*>(PD + (size_t(o + 1) * 32 + rl) * 32 + 16 * q + acc_c(lane, t)) = make_float2(wcx[q].x[t], wcx[q].x[t + 1]);
                }
        }
        __syncthreads();                                                            // partials live; all score reads of Ks/Kl done: P planes may occupy them
        // ---- owner warps: final logit = (c1_self + c1_partner) + 2^-11 (cx_self + cx_partner), times scale; then the chain's exact online recursion; write corr + P for the owner rows
        if (act) {
            float s[2][8];
            float mx_a = neg_inf, mx_b = neg_inf;
            const int key_last = kBK * j + kBK - 1;
            const bool all_vis = key_last < nk_valid && k0 + key_last <= pos0 + t_first && t_first + 15 < N;
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int rl = (u & 1) * 16 + acc_r(lane, t), key = 16 * q + acc_c(lane, t);
                    const float p1 = PD[(size_t(g * 2 + 0) * 32 + rl) * 32 + key];
                    const float p2 = PD[(size_t(g * 2 + 1) * 32 + rl) * 32 + key];
                    const bool rb = (t & 2) != 0;
                    float v = ((wc1[q].x[t] + p1) + kInv2048 * (wcx[q].x[t] + p2)) * scale;
                    if (!all_vis) {
                        const int key_local = kBK * j + key;
                        const bool vis = key_local < nk_valid && k0 + key_local <= (rb ? qb_pos : qa_pos) && (rb ? tb : ta) < N;
                        if (!vis) v = neg_inf;
                    }
                    s[q][t] = v;
                    if (rb) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
                }
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
            const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
            float corr_a, corr_b;
            if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : __expf(m_a - mn_a);
            if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : __expf(m_b - mn_b);
            float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float mn = (t & 2) ? mn_b : mn_a;
                    const float p = (mn == neg_inf || s[q][t] == neg_inf) ? 0.0f : __expf(s[q][t] - mn);
                    s[q][t] = p;
                    if (t & 2) ps_b += p; else ps_a += p;
                }
            l_a = l_a * corr_a + ps_a;
            l_b = l_b * corr_b + ps_b;
            m_a = mn_a;
            m_b = mn_b;
            if (owner) { corr_sh[u * 16 + r0] = corr_a; corr_sh[u * 16 + r0 + 2] = corr_b; }
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    uint32_t h2, l2;
                    split2(s[q][t], s[q][t + 1], h2, l2);
                    const int o = u * 16 + acc_r(lane, t);
                    *reinterpret_cast<uint32_t*>(Psh + size_t(o) * kPBd + 16 * q + acc_c(lane, t)) = h2;
                    *reinterpret_cast<uint32_t*>(Psl + size_t(o) * kPBd + 16 * q + acc_c(lane, t)) = l2;
                }
        }
        __syncthreads();                                                            // P planes and corr live for BOTH groups
        // ---- every warp rescales its own oacc (its rows' corr was written by the owner group) and runs PV over its group's dim half, exactly the chain kernel's O^T layout
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float c = corr_sh[u * 16 + acc_c(lane, e)];
#pragma unroll
            for (int d = 0; d < 4; ++d) oacc[d].x[e] *= c;
        }
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp[2], bq[2];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            nvcuda::wmma::load_matrix_sync(bp[kk], Psh + size_t(u * 16) * kPBd + 16 * kk, kPBd);
            nvcuda::wmma::load_matrix_sync(bq[kk], Psl + size_t(u * 16) * kPBd + 16 * kk, kPBd);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc[4], wtmp[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) { nvcuda::wmma::fill_fragment(wacc[e], 0.f); nvcuda::wmma::fill_fragment(wtmp[e], 0.f); }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> av, bv;
                nvcuda::wmma::load_matrix_sync(av, Vs + static_cast<size_t>(16 * kk) * kVS + g * kVHD + 16 * e, kVS);
                nvcuda::wmma::load_matrix_sync(bv, Vl + static_cast<size_t>(16 * kk) * kVS + g * kVHD + 16 * e, kVS);
                nvcuda::wmma::mma_sync(wacc[e], av, bp[kk], wacc[e]);
                nvcuda::wmma::mma_sync(wtmp[e], av, bq[kk], wtmp[e]);
                nvcuda::wmma::mma_sync(wtmp[e], bv, bp[kk], wtmp[e]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int t = 0; t < 8; ++t) oacc[e].x[t] += wacc[e].x[t] + kInv2048 * wtmp[e].x[t];
        }
        __syncthreads();                                                            // P (Ks/Kl) and V free for tile j + 1
    }

    // ---- state out and O^T store: only owner (act) warps carry m / l
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 8);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 8);
    if (act && owner) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; ML[r * 2] = m_a; ML[r * 2 + 1] = l_a; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; ML[r * 2] = m_b; ML[r * 2 + 1] = l_b; }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int tok = t_first + acc_c(lane, e);
        if (tok < N) {
            float* dst = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + g * kVHD + acc_r(lane, e);
#pragma unroll
            for (int d = 0; d < 4; ++d) dst[16 * d] = oacc[d].x[e];
        }
    }
#endif
}

#endif  // L32_MLA_FRAG
#if L32_MLA_FRAG
// U24 S/O (xormal/V100-SM_70-Flash-Attn-2-v1 pattern, notes-to-self translated): 8 warps split by PHASE, not by dim.  Warps 0..3 = S: full-D Q for their 16-row strip lives in fragments ONCE (96 regs -- fits because O warps carry no Q), run the chain's EXACT score + online softmax for strip w, publish P(t)+corr(t) to smem.  Warps 4..7 = O: hold the full-D accumulator oacc[8] (64 regs) and run PV of the PREVIOUS tile from P[(s-1)&1] while S is still on ALU/SFU softmax -- softmax never idles the tensor pipe anymore (their ceiling map: 18% softmax with HMMA idle, Q reads 10%).  K/V stay single-buffered (our two fp16 planes cannot double in 96 KB); every step: LDG next tiles -> S score(s) || O PV(s-1) -> barrier -> STS K(s+1)/V(s) -> barrier.  Numerics: identical products, identical per-output chain -- nothing moved but WHICH warp runs it and WHEN.
__global__ void __launch_bounds__(256, 1) mla_exp_attn70so_kernel(const __half* __restrict__ Qhi, const __half* __restrict__ Qlo, int Npad, const __half* __restrict__ Khi,
                                                                  const __half* __restrict__ Klo, const __half* __restrict__ Vhi, const __half* __restrict__ Vlo,
                                                                  float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S, int nk_valid,
                                                                  int first, float scale, int nsplit, size_t slot_o, size_t slot_m) {
#if defined(L32_MLA_VOLTA)
    constexpr int kPBs = 40;   // P plane row stride, as the chain kernel
    extern __shared__ __align__(16) unsigned char smem_raw[];   // [Ks|Kl|Vs|Vl] as the chain kernel, then P planes x2 tiles, then corr x2 tiles
    __half* Ks = reinterpret_cast<__half*>(smem_raw);
    __half* Kl = Ks + kBK * kKS;
    __half* Vs = Kl + kBK * kKS;
    __half* Vl = Vs + kBK * kVS;
    __half* PB = reinterpret_cast<__half*>(Vl + kBK * kVS);              // [2 buffers][Psh|Psl][64 rows][kPBs] halves
    float* CSh = reinterpret_cast<float*>(PB + 2 * 2 * 64 * kPBs);       // [2][64] corr per tile buffer
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const bool isS = w < 4;
    const int u = w & 3;                                                 // strip: S warp w scores rows 16u..16u+15; O warp 4+u PVs the SAME rows one tile later
    const int h = blockIdx.y, row0 = static_cast<int>(gridDim.x - 1 - blockIdx.x) * 64;
    if (row0 >= N && nsplit == 1) return;
    const int t_last = min(N - 1, row0 + 63);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);
    const int ntiles_all = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    const int z = static_cast<int>(blockIdx.z);
    const int npz = (ntiles_all + nsplit - 1) / nsplit;
    const int j0 = z * npz, j1 = min(ntiles_all, j0 + npz);
    if (j1 == 0 && !first) return;
    Oacc += static_cast<size_t>(z) * slot_o;
    ML += static_cast<size_t>(z) * slot_m;
    const int t_first = row0 + u * 16;
    const int r0 = acc_r(lane, 0);
    const int ta = t_first + r0, tb = ta + 2;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const bool owner = (lane & 10) == 0;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> oacc[8];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;
    if (!isS) {
#pragma unroll
        for (int d = 0; d < 8; ++d) nvcuda::wmma::fill_fragment(oacc[d], 0.f);
        if (!first) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = t_first + acc_c(lane, e);
                if (tok < N) {
                    const float* src = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + acc_r(lane, e);
#pragma unroll
                    for (int d = 0; d < 8; ++d) oacc[d].x[e] = src[16 * d];
                }
            }
        }
    }
    // ---- S: continuation slabs resume the chain mid-flight -- the running m/l are the S warps' state, exactly the chain kernel's state-in
    if (isS && !first) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; m_a = ML[r * 2]; l_a = owner ? ML[r * 2 + 1] : 0.f; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; m_b = ML[r * 2]; l_b = owner ? ML[r * 2 + 1] : 0.f; }
    }
    // ---- S: full-D Q in fragments ONCE (192 dims x 2 planes = 96 regs; O warps never touch it)
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa[12], fl[12];
    if (isS) {
        const __half* qh = Qhi + (static_cast<size_t>(h) * Npad + row0 + u * 16) * kQK;
        const __half* ql = Qlo + (static_cast<size_t>(h) * Npad + row0 + u * 16) * kQK;
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            nvcuda::wmma::load_matrix_sync(fa[ks], qh + 16 * ks, kQK);
            nvcuda::wmma::load_matrix_sync(fl[ks], ql + 16 * ks, kQK);
        }
    }
    uint4 rv_[2], rw_[2];
    auto stage_k = [&](int j) {                                        // load+store in one shot, temporaries dead at once (as the chain kernel's K path): a step-long live range for 6 uint4 is what spilled the S/O kernel
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kQK;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int uu = tid + 256 * k, r = uu / 24, c = uu - 24 * (uu / 24);
            const uint4 kh = *reinterpret_cast<const uint4*>(Khi + b + static_cast<size_t>(r) * kQK + c * 8);
            const uint4 kl = *reinterpret_cast<const uint4*>(Klo + b + static_cast<size_t>(r) * kQK + c * 8);
            *reinterpret_cast<uint4*>(Ks + static_cast<size_t>(r) * kKS + c * 8) = kh;
            *reinterpret_cast<uint4*>(Kl + static_cast<size_t>(r) * kKS + c * 8) = kl;
        }
    };
    auto ldg_v = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int uu = tid + 256 * k, r = uu >> 4, c = uu & 15;
            rv_[k] = *reinterpret_cast<const uint4*>(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw_[k] = *reinterpret_cast<const uint4*>(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto sts_v = [&]() {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int uu = tid + 256 * k, r = uu >> 4, c = uu & 15;
            *reinterpret_cast<uint4*>(Vs + static_cast<size_t>(r) * kVS + c * 8) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + static_cast<size_t>(r) * kVS + c * 8) = rw_[k];
        }
    };
    if (j1 > j0) stage_k(j0);
    __syncthreads();                                                            // K(j0) live
    for (int s = j0; s <= j1; ++s) {
        const bool more = s < j1;
        if (more) ldg_v(s);                                                   // V(s) rides the global pipeline in rv_/rw_ while both roles compute; K is single-shot (stage_k) -- its 6 live uint4s were half the spill
        if (isS && s < j1) {
            // ---- score the strip over ALL 192 dims, exactly the chain's folding (SPLITX-off); no PART -- one warp owns its rows end to end
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[2], wcx[2];
            nvcuda::wmma::fill_fragment(wc1[0], 0.f); nvcuda::wmma::fill_fragment(wc1[1], 0.f);
            nvcuda::wmma::fill_fragment(wcx[0], 0.f); nvcuda::wmma::fill_fragment(wcx[1], 0.f);
#pragma unroll
            for (int ks = 0; ks < 12; ++ks) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                    nvcuda::wmma::load_matrix_sync(bh, Ks + static_cast<size_t>(16 * q) * kKS + 16 * ks, kKS);
                    nvcuda::wmma::load_matrix_sync(bl, Kl + static_cast<size_t>(16 * q) * kKS + 16 * ks, kKS);
                    nvcuda::wmma::mma_sync(wc1[q], fa[ks], bh, wc1[q]);
                    nvcuda::wmma::mma_sync(wcx[q], fa[ks], bl, wcx[q]);
                    nvcuda::wmma::mma_sync(wcx[q], fl[ks], bh, wcx[q]);
                }
            }
            float s_[2][8];
            float mx_a = neg_inf, mx_b = neg_inf;
            const int key_last = kBK * s + kBK - 1;
            const bool all_vis = key_last < nk_valid && k0 + key_last <= pos0 + t_first && t_first + 15 < N;
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const bool rb = (t & 2) != 0;
                    float v = (wc1[q].x[t] + kInv2048 * wcx[q].x[t]) * scale;
                    if (!all_vis) {
                        const int key_local = kBK * s + 16 * q + acc_c(lane, t);
                        const bool vis = key_local < nk_valid && k0 + key_local <= (rb ? qb_pos : qa_pos) && (rb ? tb : ta) < N;
                        if (!vis) v = neg_inf;
                    }
                    s_[q][t] = v;
                    if (rb) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
                }
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
            const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
            float corr_a, corr_b;
            if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : __expf(m_a - mn_a);
            if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : __expf(m_b - mn_b);
            float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float mn = (t & 2) ? mn_b : mn_a;
                    const float p = (mn == neg_inf || s_[q][t] == neg_inf) ? 0.0f : __expf(s_[q][t] - mn);
                    s_[q][t] = p;
                    if (t & 2) ps_b += p; else ps_a += p;
                }
            l_a = l_a * corr_a + ps_a;
            l_b = l_b * corr_b + ps_b;
            m_a = mn_a;
            m_b = mn_b;
            if (owner) { CSh[(s & 1) * 64 + u * 16 + r0] = corr_a; CSh[(s & 1) * 64 + u * 16 + r0 + 2] = corr_b; }
            __half* psh = PB + (s & 1) * 2 * 64 * kPBs;
            __half* psl = psh + 64 * kPBs;
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    uint32_t h2, l2;
                    split2(s_[q][t], s_[q][t + 1], h2, l2);
                    const int o = u * 16 + acc_r(lane, t);
                    *reinterpret_cast<uint32_t*>(psh + size_t(o) * kPBs + 16 * q + acc_c(lane, t)) = h2;
                    *reinterpret_cast<uint32_t*>(psl + size_t(o) * kPBs + 16 * q + acc_c(lane, t)) = l2;
                }
        }
        if (!isS && s > j0) {
            // ---- PV of tile s-1: rescale by that tile's corr, mma with the P the S warps published ONE STEP AGO -- this HMMA is what softmax used to starve
            const int b = (s - 1) & 1;
            __half* psh = PB + b * 2 * 64 * kPBs;
            __half* psl = psh + 64 * kPBs;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c = CSh[b * 64 + u * 16 + acc_c(lane, e)];
#pragma unroll
                for (int d = 0; d < 8; ++d) oacc[d].x[e] *= c;
            }
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp[2], bq[2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                nvcuda::wmma::load_matrix_sync(bp[kk], psh + size_t(u * 16) * kPBs + 16 * kk, kPBs);
                nvcuda::wmma::load_matrix_sync(bq[kk], psl + size_t(u * 16) * kPBs + 16 * kk, kPBs);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int e2 = 0; e2 < 8; ++e2) {
                    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc, wtmp;
                    nvcuda::wmma::fill_fragment(wacc, 0.f); nvcuda::wmma::fill_fragment(wtmp, 0.f);
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> av, bv;
                    nvcuda::wmma::load_matrix_sync(av, Vs + static_cast<size_t>(16 * kk) * kVS + 16 * e2, kVS);
                    nvcuda::wmma::load_matrix_sync(bv, Vl + static_cast<size_t>(16 * kk) * kVS + 16 * e2, kVS);
                    nvcuda::wmma::mma_sync(wacc, av, bp[kk], wacc);
                    nvcuda::wmma::mma_sync(wtmp, av, bq[kk], wtmp);
                    nvcuda::wmma::mma_sync(wtmp, bv, bp[kk], wtmp);
#pragma unroll
                    for (int t = 0; t < 8; ++t) oacc[e2].x[t] += wacc.x[t] + kInv2048 * wtmp.x[t];
                }
            }
        }
        __syncthreads();                                                        // old K/V reads done; new P/corr visible
        if (more) { stage_k(s + 1); sts_v(); }                                  // K(s+1), V(s) in place
        __syncthreads();                                                        // next tile live for both roles
    }

    // ---- state out (S warps) and O^T store (O warps)
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 8);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 8);
    if (isS && owner) {
        if (ta < N) { const size_t r = static_cast<size_t>(ta) * H + h; ML[r * 2] = m_a; ML[r * 2 + 1] = l_a; }
        if (tb < N) { const size_t r = static_cast<size_t>(tb) * H + h; ML[r * 2] = m_b; ML[r * 2 + 1] = l_b; }
    }
    if (!isS)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int tok = t_first + acc_c(lane, e);
        if (tok < N) {
            float* dst = Oacc + (static_cast<size_t>(tok) * H + h) * kVD + acc_r(lane, e);
#pragma unroll
            for (int d = 0; d < 8; ++d) dst[16 * d] = oacc[d].x[e];
        }
    }
#endif
}

#endif  // L32_MLA_FRAG
#if L32_MLA_FRAG
bool cur_dev_v70() {
    int dev = 0, ma = 0, mi = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
    return ma == 7 && mi < 5;
}

// U19: key-splits per slab for the fragment kernel (STRATA_L32_MLA_SPLIT, default unset/1 = the chain path unchanged).  Chosen so (Npad/64)*H*split fills whole 160-slot waves: 1024 blocks * 2 = 12.8 waves of 160 beats 6.4.
int split70() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_L32_MLA_SPLIT");
        return e != nullptr ? atoi(e) : 1;
    }();
    return v;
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
    std::fprintf(stderr, "ling32: sm_70 expanded-MLA attention: %s\n",
                 ok == 1 ? "fragment kernel (accumulator layout probe ok, 2 blocks / SM)" : "staged kernel (accumulator layout probe FAILED)");
    return ok == 1;
}
#endif
// out[t][h][v] = O / l * sigmoid(gate[t][h]).  grid (N, H), 128 threads
__global__ void mla_exp_final_kernel(const float* __restrict__ Oacc, const float* __restrict__ ML, const float* __restrict__ gate, float* __restrict__ out, int H) {
    const size_t th = static_cast<size_t>(blockIdx.x) * H + blockIdx.y;
    const float l = ML[th * 2 + 1];
    const float mult = l > 0.0f ? 1.0f / l : 0.0f;
    const float gv = 1.0f / (1.0f + expf(-gate[th]));
    out[th * kVD + threadIdx.x] = Oacc[th * kVD + threadIdx.x] * mult * gv;   // planes carry true values; the output is already true here
}

#if L32_MLA_FRAG
// U19 split-KV merge: one thread per (token, head, dim) folds the per-slot partials back with the same online-softmax recursion the chain used across slabs, so the result moves at ULP level, not by a scheme.  Slot g = c * nsplit + z holds m / l = -inf / 0 exactly when it held no key the token could see (the kernel masked and still wrote), so a plain max-test skips it.  grid (N, H), kVD threads.
__global__ void mla_exp_merge70_kernel(const float* __restrict__ Os, const float* __restrict__ Ms, float* __restrict__ out, const float* __restrict__ gate,
                                       int N, int H, int pos0, int total, int slab, int nsplit) {
    const size_t th = static_cast<size_t>(blockIdx.x) * H + blockIdx.y;   // token t = blockIdx.x, head h = blockIdx.y
    const int t = static_cast<int>(blockIdx.x), v = static_cast<int>(threadIdx.x);
    const size_t so = static_cast<size_t>(N) * H * kVD, sm = static_cast<size_t>(N) * H * 2;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));
    float m = neg_inf, l = 0.f, num = 0.f;
    for (int c = 0; c * slab < total; ++c) {
        const int k0 = c * slab, nv = min(slab, total - k0);
        const int nvis = min(nv, pos0 + t + 1 - k0);
        if (nvis <= 0) continue;
        const int ntl = (nvis + kBK - 1) / kBK, npz = (ntl + nsplit - 1) / nsplit;
        for (int z = 0; z < nsplit; ++z) {
            if (z * npz >= ntl) break;   // the attn kernel's slot z had no tiles for a token with nvis tiles (t <= t_last of its block, so npz here >= npz there; there j0 < ntiles_all held)
            const size_t g = static_cast<size_t>(c) * nsplit + z;
            const float mg = Ms[g * sm + th * 2], lg = Ms[g * sm + th * 2 + 1];
            if (mg == neg_inf) continue;
            const float mn = fmaxf(m, mg), e = __expf(mg - mn), cr = (m == neg_inf) ? 0.0f : __expf(m - mn);
            num = num * cr + Os[g * so + th * kVD + v] * e;
            l = l * cr + lg * e;
            m = mn;
        }
    }
    const float mult = l > 0.0f ? 1.0f / l : 0.0f;
    const float gv = 1.0f / (1.0f + expf(-gate[th]));
    out[th * kVD + v] = num * mult * gv;
}
#endif

template <typename K>
void set_smem_attr(K kern, size_t bytes, const char* name) { set_dyn_smem(kern, bytes, 0, name); }

}  // namespace

bool mla_exp_ok(int nope, int rope, int vhead, int kv_lora) { return nope == kNope && rope == kRope && vhead == kVD && kv_lora == kR; }

// bytes of the workspace for chunks of up to nmax tokens, H heads, slab keys per slab.  total_max = the largest pos0 + N (keys) a call can see; only needed when U19 split-KV is on (one state region per (slab, slot) pair).
size_t mla_exp_workspace_bytes(int nmax, int H, int slab, int total_max) {
    const size_t kv = static_cast<size_t>(H) * slab * (2 * kQK + 2 * kVD) * sizeof(__half);
#if L32_MLA_FRAG
    const size_t slots = split70() > 1 ? static_cast<size_t>(split70()) * static_cast<size_t>((std::max(total_max, nmax) + slab - 1) / slab) : 1;
#else
    const size_t slots = 1;
#endif
    const size_t st = slots * static_cast<size_t>(nmax) * H * (kVD + 2) * sizeof(float);
    size_t qp = 0;   // sm_70 fragment kernel: Q hi / lo planes [H][round64(nmax)][192], 256-byte aligned after the state
#if L32_MLA_FRAG
    if (cur_dev_v70()) qp = 2 * static_cast<size_t>(H) * round64(nmax) * kQK * sizeof(__half) + 256;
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
#if L32_MLA_FRAG
    const int splitz = split70();   // U19: > 1 = split-KV; every (slab, slot) keeps its own Oacc / ML region so the merge kernel can fold them exactly
    const size_t slots = splitz > 1 ? static_cast<size_t>((pos0 + N + slab - 1) / slab) * splitz : 1;
#else
    const size_t slots = 1;
#endif
    float* Oacc = reinterpret_cast<float*>(Vlo + vpl);
    float* ML = Oacc + slots * static_cast<size_t>(N) * H * kVD;   // all Oacc slots first, then all m / l slots
    float* const state_end = ML + slots * static_cast<size_t>(N) * H * 2;
    if (static_cast<size_t>(reinterpret_cast<char*>(state_end) - p) > ws_bytes) { std::fprintf(stderr, "ling32: expanded MLA workspace too small\n"); std::abort(); }
    const size_t proj_smem = (2 * kPBM * kPS + 256 * kPS) * sizeof(__half);
    int ccmaj = 0, ccmin = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&ccmin, cudaDevAttrComputeCapabilityMinor, dev);
    const bool v70 = (ccmaj == 7 && ccmin < 5);   // Volta: 4 warps (the Q tiles + one stage must fit its 96 KB)
    const size_t attn_smem = v70 ? static_cast<size_t>(kEWarps) * 16 * kQStride * 2 * sizeof(__half) + kStageBytes : (ccmaj >= 8 ? 2 : 1) * kStageBytes;   // Turing: one stage (43 KB; two would not fit its 64 KB)
    // sm_70 fragment kernel: needs the Q planes to fit in the caller's workspace (sized by mla_exp_workspace_bytes) and a passing probe
    bool frag = false;
    const int Npad = round64(N);
    __half* Qhi = nullptr;
    __half* Qlo = nullptr;
#if L32_MLA_FRAG
    if (v70) {
        const uintptr_t qa = (reinterpret_cast<uintptr_t>(state_end) + 255) & ~static_cast<uintptr_t>(255);
        const size_t qpl = static_cast<size_t>(H) * Npad * kQK;
        const size_t need = static_cast<size_t>(qa - reinterpret_cast<uintptr_t>(p)) + 2 * qpl * sizeof(__half);
        if (need <= ws_bytes && frag_path_ok(dev, s)) {
            frag = true;
            Qhi = reinterpret_cast<__half*>(qa);
            Qlo = Qhi + qpl;
        }
    }
    static const bool splitx = [] { const char* e = std::getenv("STRATA_L32_MLA_SPLITX"); return e != nullptr && e[0] == '1'; }();   // E9b: separate cross-term chains (fragment kernel only)
    static const bool splitd = [] { const char* e = std::getenv("STRATA_L32_MLA_SPLITD"); return e == nullptr || e[0] != '0'; }();   // U22: Split-D 8-warp kernel (2 groups x half-D, Q in fragments) is the DEFAULT frag path (-19%); STRATA_L32_MLA_SPLITD=0 restores the chain kernel
    static const bool so = [] { const char* e = std::getenv("STRATA_L32_MLA_SO"); return e != nullptr && e[0] == '1'; }();   // U24: S/O phase-split prototype (xormal pattern); experimental, default OFF; wins dispatch when on
#endif
#if defined(L32_MLA_NATIVE)
    const size_t attn_smem_n = static_cast<size_t>(kEWarps) * 16 * kQK * 2 * sizeof(__half) + kStageBytes;   // the from-scratch native kernel: Q (full stride) 49.2 KB + one stage [Ks|Kl -> P -> Tcw] + [Vs|Vl -> c1/cx] 43 KB = 92.2 KB
    const bool native = v70;
    if (native) set_smem_attr(mla_exp_attn70k_kernel<kEWarps>, attn_smem_n, "mla_exp_attn70k_kernel");
#endif
    set_smem_attr(mla_exp_proj_kernel, proj_smem, "mla_exp_proj_kernel");
#if L32_MLA_FRAG
    if (frag) {
        // 43 KB per block: ask for the largest shared-memory carveout so two blocks fit on an SM (L1 keeps the rest)
        if (so) {
            set_smem_attr(mla_exp_attn70so_kernel, kSmem70SO, "mla_exp_attn70so_kernel");
            check_cuda(cudaFuncSetAttribute(mla_exp_attn70so_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared), "mla_exp_attn70so_kernel carveout");
        }
        if (splitd) {
            set_smem_attr(mla_exp_attn70d_kernel, kSmem70D, "mla_exp_attn70d_kernel");
            check_cuda(cudaFuncSetAttribute(mla_exp_attn70d_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared), "mla_exp_attn70d_kernel carveout");
        }
        if (splitx) {
            set_smem_attr(mla_exp_attn70_kernel<true>, kSmem70F, "mla_exp_attn70_kernel");
            check_cuda(cudaFuncSetAttribute(mla_exp_attn70_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared), "mla_exp_attn70_kernel carveout");
        } else {
            set_smem_attr(mla_exp_attn70_kernel<false>, kSmem70F, "mla_exp_attn70_kernel");
            check_cuda(cudaFuncSetAttribute(mla_exp_attn70_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared), "mla_exp_attn70_kernel carveout");
        }
        mla_exp_qsplit_kernel<<<dim3(Npad, H), kQK / 2, 0, s>>>(q, Qhi, Qlo, N, Npad, H);   // once per call: every slab reads the same planes
        check_cuda(cudaGetLastError(), "mla_exp_qsplit_kernel launch");
    } else
#endif
    if (v70) set_smem_attr(mla_exp_attn_kernel<kEWarps>, attn_smem, "mla_exp_attn_kernel");
    else set_smem_attr(mla_exp_attn_kernel<8>, attn_smem, "mla_exp_attn_kernel");
    const int total = pos0 + N;
    for (int k0 = 0; k0 < total; k0 += slab) {
        const int nvalid = std::min(slab, total - k0);
        mla_exp_proj_kernel<<<dim3(slab / kPBM, H), 256, proj_smem, s>>>(cache, lat_stride, wk16, wv16, Khi, Klo, Vhi, Vlo, slab, k0, nvalid);
        mla_exp_rope_kernel<<<dim3(slab / 32, H), 256, 0, s>>>(cache, lat_stride, Khi, Klo, slab, k0, nvalid);
#if L32_MLA_FRAG
        if (frag) {
            const size_t so_n = static_cast<size_t>(N) * H * kVD, sm_n = static_cast<size_t>(N) * H * 2;
            const size_t slot0 = splitz > 1 ? static_cast<size_t>(k0 / slab) * splitz : 0;   // this slab's first partial region; z inside adds the rest
            const int first = (k0 == 0 || splitz > 1) ? 1 : 0;   // split mode never chains: every slot starts fresh and the merge folds
            if (so)
                mla_exp_attn70so_kernel<<<dim3(Npad / 64, H, splitz), 256, kSmem70SO, s>>>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc + slot0 * so_n, ML + slot0 * sm_n, N, H, pos0, k0, slab, nvalid, first, scale, splitz, so_n, sm_n);
            else if (splitd)
                mla_exp_attn70d_kernel<<<dim3(Npad / 64, H, splitz), 256, kSmem70D, s>>>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc + slot0 * so_n, ML + slot0 * sm_n, N, H, pos0, k0, slab, nvalid, first, scale, splitz, so_n, sm_n);
            else if (splitx)
                mla_exp_attn70_kernel<true><<<dim3(Npad / 64, H, splitz), 128, kSmem70F, s>>>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc + slot0 * so_n, ML + slot0 * sm_n, N, H, pos0, k0, slab, nvalid, first, scale, splitz, so_n, sm_n);
            else
                mla_exp_attn70_kernel<false><<<dim3(Npad / 64, H, splitz), 128, kSmem70F, s>>>(Qhi, Qlo, Npad, Khi, Klo, Vhi, Vlo, Oacc + slot0 * so_n, ML + slot0 * sm_n, N, H, pos0, k0, slab, nvalid, first, scale, splitz, so_n, sm_n);
        } else
#endif
#if defined(L32_MLA_NATIVE)
        if (native)
            mla_exp_attn70k_kernel<kEWarps><<<dim3((N + 16 * kEWarps - 1) / (16 * kEWarps), H), 32 * kEWarps, attn_smem_n, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        else
#endif
        if (v70)
            mla_exp_attn_kernel<kEWarps><<<dim3((N + 16 * kEWarps - 1) / (16 * kEWarps), H), 32 * kEWarps, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        else
            mla_exp_attn_kernel<8><<<dim3((N + 127) / 128, H), 256, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        check_cuda(cudaGetLastError(), "mla_exp slab launch");
    }
#if defined(L32_MLA_PHASE_TIMERS)
    cudaStreamSynchronize(s);
    { unsigned long long ph[4]; cudaMemcpyFromSymbol(ph, g_mla_phase, sizeof ph);
      std::fprintf(stderr, "PHASE_CYCLES kload=%llu score=%llu softmax=%llu pv=%llu\n", ph[0], ph[1], ph[2], ph[3]); }
#endif
#if L32_MLA_FRAG
    if (frag && splitz > 1) {
        mla_exp_merge70_kernel<<<dim3(N, H), kVD, 0, s>>>(Oacc, ML, out, gate, N, H, pos0, total, slab, splitz);
        check_cuda(cudaGetLastError(), "mla_exp_merge70_kernel launch");
    } else
#endif
    mla_exp_final_kernel<<<dim3(N, H), kVD, 0, s>>>(Oacc, ML, gate, out, H);
    check_cuda(cudaGetLastError(), "mla_exp_final_kernel launch");
}

}  // namespace strata::ling32::gpu

#endif  // !STRATA_USE_HIP
