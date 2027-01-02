// Strata. src/dsv41/ds4_attn70.cuh - BM-V4a: the chunked prompt's packed-KV sparse attention on a Volta's tensor cores (sm_70 WMMA
// 16x16x16, F16 in, F32 accumulation).  Included by ds4_kernels.cu inside its namespace, after sparse_attn_wmma_cuda_kernel (it uses
// kThreads, AttnRows, kv_row_bytes, kKvFp4, e4m3_value, e2m1_val14, bf16f).  DS4_ATTN_WMMA70=1 turns it on (off by default) on a
// compute capability 7.0 device whose build holds sm_70 code for it; elsewhere the body is empty and the dispatch never picks it.
//
// Why: on a V100 the prompt's sparse attention runs sparse_attn_packed_kernel - scalar F32 dot products, a warp a key row, the
// decoded rows staged in shared memory - because the matrix-core kernels (HIP's sparse_attn_wmma_kernel, CUDA's
// sparse_attn_wmma_cuda_kernel: mma.m16n8k16 + ldmatrix) need sm_80.  This is the same algorithm as those two (a block = one query's
// 16 heads, a tile = 16 keys; the scores Q K^T as the matrix product of the 16 heads' queries by the tile's keys, each warp a 64-dim
// slice summed in shared memory; the online softmax a head a 16-lane group; P V with each warp owning 64 output dims) on the WMMA API:
//   - Q as four A fragments a warp held in registers for the whole block (loaded once through the key tile's shared memory);
//   - the key tile decoded to F16 once and read as B of both products (col_major for Q K^T, row_major for P V);
//   - the running O rescaled and finished in the accumulator fragments without assuming their layout: a 16 x 16 F32 tile of the
//     heads' factors (row h = head h's factor) is loaded as an accumulator fragment of the same type, so element i of both holds the
//     same (row, column) - the multiply is element-wise (ling32_mla_exp.cu's rule: no fragment .x layout assumed);
//   - (BM2-3) the one place that does assume a layout: the score slices go to shared memory by hand with the measured accumulator map
//     (a7_acc_r / a7_acc_c), as swizzled float2 stores, because store_matrix_sync's ld-16 store was bank conflicted.  A wrong map would
//     scramble the scores, so (BM2-6d) attn_wmma70_enabled runs ds4_wmma70_probe.cuh's probe once a device before it picks this kernel
//     and keeps the scalar packed kernel (with one log line) when the accumulator map fails; ds4_q10_cuda_test --attn70 prints it;
//   - each staging thread works out its own row's address (no pointer table and no barrier for it), and the next tile's raw bytes are
//     loaded into registers while the tensor cores work on this one (register prefetch, bm_lessons 10: STACK 0 checked by ptxas -v).
// The sums are the tensor cores' order, not sparse_attn_packed_kernel's scalar lanes': the outputs differ in the last places (as
// DS4_FAST_ATTN's do on sm_80 / gfx12).  The K / V values are F16: the window's BF16 rows rounded to F16 (as the sm_80 kernel does;
// attention rows are normed, far inside F16's range), the packed rows exactly (an E2M1 code x an E4M3 scale fits F16).
// ds4_q10_cuda_test --attn70 compares it with the scalar kernel (relative error, the same shapes at 4K-32K keys) and times both.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include "ds4_wmma70_probe.cuh"

constexpr int kA7Heads = 16;   // heads a block (the matrices' rows)
constexpr int kA7Keys = 16;    // keys a tile
constexpr int kA7D = 512;      // the head dim
// halves a tile row: 512 + 16 (BM2-3; it was 512 + 8).  The P V B fragments (matrix_b row_major, the P V loop below) read rows
// k = (l & 3) + 4 j, 4 halves at column 8 ((l >> 3) & 1) + 4 (l >> 4): in one half-warp phase of the LDS.64, rows 0-3 at two column
// blocks 16 bytes apart.  A 1040-byte row (520) moves row r + 1 by those same 16 bytes, so row r's second block and row r + 1's first
// share banks (2-way); a 1056-byte row (528) moves it by 32 bytes and the 8 words of a phase fall in 8 different bank pairs.  The
// Q K^T B loads (col_major, rows 0-3 of a phase, 16 bytes each) stay conflict-free, the one-off Q A loads keep the r / r + 8 pairing
// any 16-byte-multiple row has (bm_lessons 15).  The pad columns are never read: the same values, 256 more bytes of shared memory.
constexpr int kA7Ld = 528;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// BM2-3: the sm_70 WMMA F32 accumulator map (run 7's dump, docs/bench-results/2026-12-31-v100-claude-fixes-run7/results/wmma-layout.txt;
// CuTe's SM70_8x8_32b; ling32_mla_exp.cu's acc_r / acc_c): element t of lane l is (row a7_acc_r, column a7_acc_c) of the 16 x 16 tile,
// elements t and t + 1 (t even) two adjacent columns.  Used only for the score slices' store into part (below).
__device__ __forceinline__ int a7_acc_r(int l, int t) { return (l & 1) + ((l >> 4) & 1) * 4 + ((l >> 2) & 1) * 8 + (t & 2); }
__device__ __forceinline__ int a7_acc_c(int l, int t) { return (l & 10) + (t & 1) + (t & 4); }
// part's column swizzle: column c of row r at c ^ a7_part_swz(r).  A float2 store's half-warp phase holds rows r and r + 8 (bit 2 of the
// lane) at the same columns; with 16-float rows their words share banks (store_matrix_sync's ld-16 STS.64 took 4 wavefronts a store,
// twice the minimum, by the wavefront model).  Flipping column bit 2 (4 floats: a float2 pair stays whole) on rows 8-15 puts the 16 float2
// of a phase in 16 different bank pairs: 2 wavefronts.  The reader (thread (h, k), 32 contiguous floats a warp) stays conflict-free.
__device__ __forceinline__ int a7_part_swz(int r) { return ((r >> 3) & 1) << 2; }
__device__ __forceinline__ uint32_t a7_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t a7_bf2_to_h2(uint32_t w) {   // two BF16 -> two F16 (round to nearest)
    return a7_h2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
// unpack32's values (32 of a packed row: 16 code bytes, two E4M3 scale bytes) from registers, as F16 pairs: the BF16 values unpack32
// makes (exact), then to F16 (exact too: a code x a scale x 2^14 has at most 3 significant bits times the scale's 4)
__device__ __forceinline__ void a7_unpack32_h(uint4 cw, uint32_t sc2, uint4* dst) {
    const float k0 = e4m3_value(sc2 & 0xffu) * 16384.0f, k1 = e4m3_value((sc2 >> 8) & 0xffu) * 16384.0f;
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
        const float ks = i < 8 ? k0 : k1;
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;
        // (unpack32 keeps the upper 16 bits: BF16 of lo / hi, exact; the same values here)
        o[i] = a7_h2(__uint_as_float(__float_as_uint(lo) & 0xffff0000u), __uint_as_float(__float_as_uint(hi) & 0xffff0000u));
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
    dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}
#endif

__global__ void __launch_bounds__(kThreads, 2) sparse_attn_wmma70_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                                                                        const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                                        int sel_stride, AttnRows ar, const float* __restrict__ sink,
                                                                        int heads, float scale, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half ks[kA7Keys * kA7Ld];      // the key tile as F16 (and Q, once, before the first tile)
    __shared__ __align__(32) float part[8][kA7Heads * kA7Keys];   // the 8 warps' 64-dim slices of the scores
    __shared__ __align__(32) __half ps[kA7Heads * kA7Keys];      // the tile's probabilities, F16
    __shared__ __align__(32) float fac[kA7Heads * kA7Keys];      // row h: head h's factor (the tile's rescale, then 1 / the denominator)
    __shared__ float m_run[kA7Heads], den[kA7Heads];
    const int tid = (int) threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.y, hb = blockIdx.x * kA7Heads;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * kA7D;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, kA7D);
    const int total = n_win + n_sel;
    // Q: the 16 heads' rows as F16 through ks, then four A fragments a warp (dims 64 wp .. +64) kept in registers
    for (int i = tid; i < kA7Heads * kA7D / 2; i += kThreads) {
        const int h = i / (kA7D / 2), c = 2 * (i % (kA7D / 2));
        const float2 v = *reinterpret_cast<const float2*>(q + ((size_t) t * heads + hb + h) * kA7D + c);
        *reinterpret_cast<uint32_t*>(ks + h * kA7Ld + c) = a7_h2(v.x, v.y);
    }
    if (tid < kA7Heads) {
        m_run[tid] = -1e30f;
        den[tid] = 0.0f;
    }
    __syncthreads();
    const int k0 = wp * 64;
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fq[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) wm::load_matrix_sync(fq[s], ks + k0 + s * 16, kA7Ld);
    wm::fragment<wm::accumulator, 16, 16, 16, float> fo[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) wm::fill_fragment(fo[f], 0.0f);
    // the staging: thread (sr, part) - row sr of the tile, its 32 values 32 part ..; its raw bytes prefetched a tile ahead
    const int sr = tid >> 4, part_id = tid & 15;
    uint4 raw[4];
    bool raw_win = false, raw_ok = false;
    auto fetch = [&](int j) {   // key j's bytes of this thread (a window row: 64 BF16 bytes; a packed row: 16 code bytes, 2 scale bytes)
        raw_ok = j < total;
        raw_win = j < n_win;
        if (!raw_ok) return;
        if (raw_win) {
            const uint4* src = reinterpret_cast<const uint4*>(wbase + (size_t) j * kA7D + part_id * 32);
            raw[0] = src[0];
            raw[1] = src[1];
            raw[2] = src[2];
            raw[3] = src[3];
        } else {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
            raw[0] = *reinterpret_cast<const uint4*>(rr + part_id * 16);
            raw[1].x = *reinterpret_cast<const uint16_t*>(rr + 256 + part_id * 2);
        }
    };
    fetch(sr);
    __syncthreads();   // (every warp has its Q fragments: ks is the key tile's from here)
    for (int t0 = 0; t0 < total; t0 += kA7Keys) {
        const int nt = min(kA7Keys, total - t0);
        {   // the tile's rows into ks as F16 (rows past the tile's end zero: P V reads all 16 rows, 0 x garbage could be NaN)
            uint4* dst = reinterpret_cast<uint4*>(ks + sr * kA7Ld + part_id * 32);
            if (!raw_ok) {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst[0] = z;
                dst[1] = z;
                dst[2] = z;
                dst[3] = z;
            } else if (raw_win) {
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    dst[u] = make_uint4(a7_bf2_to_h2(raw[u].x), a7_bf2_to_h2(raw[u].y), a7_bf2_to_h2(raw[u].z), a7_bf2_to_h2(raw[u].w));
            } else {
                a7_unpack32_h(raw[0], raw[1].x, dst);
            }
        }
        __syncthreads();
        fetch(t0 + kA7Keys + sr);   // (the next tile's bytes in flight while the products run)
        {   // the scores: this warp's 64 dims of the 16 heads x 16 keys
            wm::fragment<wm::accumulator, 16, 16, 16, float> fs;
            wm::fill_fragment(fs, 0.0f);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fk;   // (k = dim, n = key): key n's row at ks + n kA7Ld
                wm::load_matrix_sync(fk, ks + k0 + s * 16, kA7Ld);
                wm::mma_sync(fs, fq[s], fk, fs);
            }
            // (BM2-3: by hand, float2 with part's swizzle, instead of store_matrix_sync's row-major ld 16: the same values at permuted
            // columns, read back through the same swizzle below - the sums are unchanged)
            static_assert(sizeof(fs.x) == 8 * sizeof(float), "an sm_70 F32 accumulator fragment holds 8 floats");
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const int r = a7_acc_r(lane, e), c = a7_acc_c(lane, e);
                *reinterpret_cast<float2*>(&part[wp][r * kA7Keys + (c ^ a7_part_swz(r))]) = make_float2(fs.x[e], fs.x[e + 1]);
            }
        }
        __syncthreads();
        {   // the online softmax: thread (h, k) - 16 lanes a head; the 8 slices summed in warp order (the sm_80 kernel's)
            const int h = tid >> 4, k = tid & 15;
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) a += part[w][h * kA7Keys + (k ^ a7_part_swz(h))];
            const float sc = k < nt ? a * scale : -INFINITY;
            float m = sc;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float mo = m_run[h], mn = fmaxf(mo, m);
            const float p = expf(sc - mn);
            ps[h * kA7Keys + k] = __float2half_rn(p);
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float rs = expf(mo - mn);
            fac[h * kA7Keys + k] = rs;
            if (k == 0) {
                den[h] = den[h] * rs + sum;
                m_run[h] = mn;
            }
        }
        __syncthreads();
        {   // O = O x the rescale + P V (this warp's 64 output dims)
            wm::fragment<wm::accumulator, 16, 16, 16, float> fr;
            wm::load_matrix_sync(fr, fac, kA7Keys, wm::mem_row_major);
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fp;
            wm::load_matrix_sync(fp, ps, kA7Keys);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
#pragma unroll
                for (int i = 0; i < fo[f].num_elements; ++i) fo[f].x[i] *= fr.x[i];
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> fv;   // (k = key, n = dim)
                wm::load_matrix_sync(fv, ks + k0 + f * 16, kA7Ld);
                wm::mma_sync(fo[f], fp, fv, fo[f]);
            }
        }
        __syncthreads();   // (ks, ps and fac are the next tile's)
    }
    {   // the finish: row h times 1 / (its denominator + the sink's share), straight from the fragments to the output rows
        const int h = tid >> 4, k = tid & 15;
        fac[h * kA7Keys + k] = 1.0f / (den[h] + expf(sink[hb + h] - m_run[h]));
    }
    __syncthreads();
    wm::fragment<wm::accumulator, 16, 16, 16, float> fr;
    wm::load_matrix_sync(fr, fac, kA7Keys, wm::mem_row_major);
#pragma unroll
    for (int f = 0; f < 4; ++f) {
#pragma unroll
        for (int i = 0; i < fo[f].num_elements; ++i) fo[f].x[i] *= fr.x[i];
        wm::store_matrix_sync(out + ((size_t) t * heads + hb) * kA7D + k0 + f * 16, fo[f], kA7D, wm::mem_row_major);
    }
#else
    (void) q; (void) win; (void) ckv; (void) sel; (void) sel_stride;
    (void) ar; (void) sink; (void) heads; (void) scale; (void) out;
#endif
}
#endif   // !STRATA_USE_HIP && !STRATA_METAL
