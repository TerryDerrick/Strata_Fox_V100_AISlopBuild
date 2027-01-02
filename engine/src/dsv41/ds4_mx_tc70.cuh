// Strata. src/dsv41/ds4_mx_tc70.cuh - BM-V4b (also the review's BM-R22): the MXFP4 experts' prompt sets on a Volta (sm_70), the same
// arithmetic as mx_set_tc_kernel (ds4_gguf.cu) in fewer, fuller steps.  Included by ds4_gguf.cu right after mx_set_tc_kernel (it
// uses SetK, BM, BN, kThreads, e8m0_half, lut_init, swiglu).  DS4_MOE884=1 turns it on (off by default), on a device of compute
// capability 7.0 whose build holds sm_70 code; elsewhere the kernel body is empty and the dispatch never picks it.
//
// Why: mx_set_tc_kernel (the official-precision flagship's prompt experts, every expert of 17 rows or more) spends a 32-value MXFP4
// block a step: two block barriers, 16 byte loads and 8 scalar F32 loads a thread, then 2 x 2 (gate and up: 2 x 4) WMMA products a
// warp from shared memory padded to 40 halves a row - the tensor cores wait on the loads and the barriers.  Here:
//   - two MXFP4 blocks (64 values of K) a step: half the barriers, twice the products between them;
//   - the next step's weights and inputs loaded into registers while the current step's products run (register prefetch;
//     bm_lessons 10 - it must not spill: ptxas -v reports STACK 0 for both instantiations);
//   - the inputs as float4 / uint4 vector loads where the rows allow it (a uniform check; scalar loads otherwise, the same values);
//   - each thread decodes a row's 8 code bytes to 16 values at once (both nibbles), written as two 16-byte stores;
//   - the fragments loaded by hand from shared memory with the measured sm_70 maps (docs/bench-results/*run7*/results/
//     wmma-layout.txt; engine/src/ling32/ling32_mla_exp.cu a_row / b_col): a lane's A row / B column is 16 contiguous halves, two
//     LDS.128 - and the 16-byte chunks XOR-swizzled by bit 3 of the row, so the 8 lanes of a phase (rows 0-3 and 8-11 of a tile)
//     fall in 8 different bank groups (bm_lessons 8, 15: a padded stride alone leaves rows r and r + 8 in one phase).
// The bits: the same F16 operands (a weight is __float2half_rn(code x 2^e) as before, an input __float2half_rn(x) / the F16 row
// itself), the same mma_sync instructions in the same order on every fragment (block by block, k-steps 0 then 16, gate then up),
// and the same epilogue - so the outputs are mx_set_tc_kernel's byte for byte.  ds4_q10_cuda_test --moe884 compares them (and
// times both); the fragment maps are the one assumption a wrong map would break, and that test catches it.  BM2-6d: so that a
// toolkit that lowers the fragments differently cannot give wrong numbers silently, mx_tc70_ok also runs ds4_wmma70_probe.cuh's
// probe once a device before it picks this kernel, and keeps mx_set_tc_kernel (with one log line) when the A / B maps fail.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include "ds4_wmma70_probe.cuh"
constexpr int kMx70Ld = 72;   // halves a tile row: 64 values of K + 8 (16-byte chunks 0..7 used, XOR-swizzled; chunk 8 unused)
constexpr int kMx70Ks = 2;    // MXFP4 blocks a step

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// the half offset of 16-byte chunk c (0..7) of tile row r: chunk c ^ 4 on rows 8..15 of every 16 (bm_lessons 8)
__device__ __forceinline__ int mx70_at(int r, int c) { return r * kMx70Ld + ((c ^ (((r >> 3) & 1) << 2)) << 3); }
// sm_70 WMMA maps (run 7's dump): matrix_a row_major - lane l holds row a_row(l), element t = column t; matrix_b col_major - lane l
// holds column b_col(l), element t = row t (ling32_mla_exp.cu's)
__device__ __forceinline__ int mx70_a_row(int l) { return (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4; }
__device__ __forceinline__ int mx70_b_col(int l) { return (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4; }
template <typename Frag>
__device__ __forceinline__ void mx70_frag(Frag& f, const __half* tile, int r, int c) {   // 16 halves: chunks c, c + 1 of row r
    static_assert(sizeof(f.x) == 32, "an sm_70 F16 A / B fragment holds 16 halves");
    uint4 v[2];
    v[0] = *reinterpret_cast<const uint4*>(tile + mx70_at(r, c));
    v[1] = *reinterpret_cast<const uint4*>(tile + mx70_at(r, c + 1));
    memcpy(f.x, v, 32);
}
__device__ __forceinline__ uint32_t mx70_h2(float a, float b) {   // (two __float2half_rn, packed: the same bits)
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

template <bool GATE_UP>
__global__ void __launch_bounds__(kThreads, GATE_UP ? 2 : 3) mx_set_tc70_kernel(const SetK a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    namespace wm = nvcuda::wmma;
    constexpr int NM = GATE_UP ? 2 : 1;
    struct Tiles {
        __half x[BM * kMx70Ld], w[NM][BN * kMx70Ld];
    };
    struct Out {
        float g[BM][BN + 4], u[GATE_UP ? BM : 1][BN + 4];
    };
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles) > sizeof(Out) ? sizeof(Tiles) : sizeof(Out)];
    __shared__ float lut[16];
    __shared__ int src[BM];
    Tiles& T = *reinterpret_cast<Tiles*>(smem);
    Out& O = *reinterpret_cast<Out*>(smem);
    lut_init(lut);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BM;
    if (r0 >= hi || hi - lo <= a.skip_le || (a.skip_ge > 0 && hi - lo >= a.skip_ge)) return;   // (uniform, as mx_set_tc_kernel's)
    const int nr = min(BM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = mx_row_bytes(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < BM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    // the loads: thread (tr, tq) - tile row tr; weights: block tq >> 1 of the step, code bytes 8 (tq & 1) .. +8 (values 8 (tq & 1) + j
    // and 16 + 8 (tq & 1) + j); inputs: the step's values 16 tq .. +16
    const int tr = tid >> 2, tq = tid & 3, wb = tq >> 1, wh = tq & 1;
    const int sr = src[tr];
    const uint8_t* wrow[NM];
#pragma unroll
    for (int m = 0; m < NM; ++m) wrow[m] = blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb + (size_t) wb * kMxBytes + 1 + 8 * wh;
    // vector input loads where every row's start and this thread's 16 values are 16-byte aligned (uniform across the grid)
    const bool xvec = GATE_UP ? ((a.ldx & 3) == 0 && (((uintptr_t) a.xf) & 15u) == 0)
                              : ((a.ldx & 7) == 0 && (((uintptr_t) a.xh) & 15u) == 0);
    uint32_t wq[NM][2], ws[NM];   // the prefetched code bytes (8: two words) and the scale byte of each matrix
    uint32_t xq[8];               // the prefetched 16 inputs as F16 pairs
    auto load = [&](int s) {
        const size_t kb_off = (size_t) (s * kMx70Ks) * kMxBytes;
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const uint8_t* p = wrow[m] + kb_off;   // (code byte 0 of the thread's 8; the scale at p - 1 - 8 wh)
            ws[m] = p[-1 - 8 * wh];
            uint32_t w0 = 0, w1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0 |= (uint32_t) p[j] << (8 * j);
                w1 |= (uint32_t) p[4 + j] << (8 * j);
            }
            wq[m][0] = w0;
            wq[m][1] = w1;
        }
        const int k0 = s * kMx70Ks * kMxBlock + tq * 16;
        if (sr < 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) xq[i] = 0u;   // (__float2half_rn(0.0f) twice)
        } else if (GATE_UP) {
            const float* xr = a.xf + (size_t) sr * a.ldx + k0;
            if (xvec) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = *reinterpret_cast<const float4*>(xr + 4 * i);
                    xq[2 * i] = mx70_h2(v.x, v.y);
                    xq[2 * i + 1] = mx70_h2(v.z, v.w);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) xq[i] = mx70_h2(xr[2 * i], xr[2 * i + 1]);
            }
        } else {
            const __half* xr = a.xh + (size_t) sr * a.ldx + k0;
            if (xvec) {
                const uint4 v0 = *reinterpret_cast<const uint4*>(xr), v1 = *reinterpret_cast<const uint4*>(xr + 8);
                xq[0] = v0.x, xq[1] = v0.y, xq[2] = v0.z, xq[3] = v0.w;
                xq[4] = v1.x, xq[5] = v1.y, xq[6] = v1.z, xq[7] = v1.w;
            } else {
                const uint16_t* xs = reinterpret_cast<const uint16_t*>(xr);
#pragma unroll
                for (int i = 0; i < 8; ++i) xq[i] = (uint32_t) xs[2 * i] | ((uint32_t) xs[2 * i + 1] << 16);
            }
        }
    };
    auto store = [&]() {   // the prefetched registers into the tiles (weights decoded exactly as mx_set_tc_kernel's)
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const float d = e8m0_half(ws[m]);
            uint32_t vl[4], vh[4];
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const uint32_t b0 = (wq[m][j >> 2] >> (8 * (j & 3))) & 0xffu, b1 = (wq[m][(j + 1) >> 2] >> (8 * ((j + 1) & 3))) & 0xffu;
                vl[j >> 1] = mx70_h2(lut[b0 & 15u] * d, lut[b1 & 15u] * d);
                vh[j >> 1] = mx70_h2(lut[b0 >> 4] * d, lut[b1 >> 4] * d);
            }
            __half* w = T.w[m];
            *reinterpret_cast<uint4*>(w + mx70_at(tr, wb * 4 + wh)) = make_uint4(vl[0], vl[1], vl[2], vl[3]);
            *reinterpret_cast<uint4*>(w + mx70_at(tr, wb * 4 + 2 + wh)) = make_uint4(vh[0], vh[1], vh[2], vh[3]);
        }
        *reinterpret_cast<uint4*>(T.x + mx70_at(tr, 2 * tq)) = make_uint4(xq[0], xq[1], xq[2], xq[3]);
        *reinterpret_cast<uint4*>(T.x + mx70_at(tr, 2 * tq + 1)) = make_uint4(xq[4], xq[5], xq[6], xq[7]);
    };
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;   // the warp's 16 rows, its 2 x 16 outputs (mx_set_tc_kernel's split)
    const int ar = wm_ * 16 + mx70_a_row(lane), bc = mx70_b_col(lane);
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[2], fu[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        wm::fill_fragment(fg[j], 0.0f);
        wm::fill_fragment(fu[j], 0.0f);
    }
    const int steps = K / (kMx70Ks * kMxBlock);   // (the dispatch takes K % 64 == 0 only)
    load(0);
    for (int s = 0; s < steps; ++s) {
        store();
        __syncthreads();
        if (s + 1 < steps) load(s + 1);   // (in flight while the products below run)
#pragma unroll
        for (int b = 0; b < kMx70Ks; ++b)
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                const int c = (b * 32 + kk) >> 3;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
                mx70_frag(fa, T.x, ar, c);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
                    mx70_frag(fb, T.w[0], (wn + j) * 16 + bc, c);
                    wm::mma_sync(fg[j], fa, fb, fg[j]);
                    if (GATE_UP) {
                        mx70_frag(fb, T.w[NM - 1], (wn + j) * 16 + bc, c);
                        wm::mma_sync(fu[j], fa, fb, fu[j]);
                    }
                }
            }
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) {
        wm::store_matrix_sync(&O.g[wm_ * 16][(wn + j) * 16], fg[j], BN + 4, wm::mem_row_major);
        if (GATE_UP) wm::store_matrix_sync(&O.u[wm_ * 16][(wn + j) * 16], fu[j], BN + 4, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < BM * BN; i += kThreads) {
        const int r = i / BN, c = i % BN;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
        if (GATE_UP) a.h[lr * a.ldo + c0 + c] = __float2half_rn(swiglu(O.g[r][c], O.u[r][c], a.limit));
        else a.y[lr * a.ldo + c0 + c] = O.g[r][c];
    }
#else
    (void) a;
#endif
}

// DS4_MOE884=1 (off by default): mx_set_tc70_kernel for the MXFP4 sets on a compute capability 7.0 device whose build holds sm_70
// code for it and whose fragment maps pass the BM2-6d probe (decided once a device); DS4_MOE884_FORCE=0/1 is the test programs'
// override (ds4_q10_cuda_test --moe884)
inline int& mx_tc70_force() {
    static int f = -1;
    return f;
}
// a compute capability 7.0 device whose build holds sm_70 code for the kernel (cached a device)
inline bool mx_tc70_device(int dev) {
    static std::atomic<int> cache[16];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 16) return false;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        int maj = 0, mnr = 0;
        cudaFuncAttributes at{};
        const bool yes = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj == 7 && mnr == 0 &&
                         cudaFuncGetAttributes(&at, mx_set_tc70_kernel<true>) == cudaSuccess && at.binaryVersion == 70;
        if (!yes) (void) cudaGetLastError();
        c = yes ? 2 : 1;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c == 2;
}
// s: the stream the set is about to run on (the probe runs there once; while s is being captured the old kernel is kept for now)
inline bool mx_tc70_ok(int K, cudaStream_t s) {
    if (K % (kMx70Ks * kMxBlock) != 0) return false;
    const int f = mx_tc70_force();
    if (f == 0) return false;
    static const bool env = std::getenv("DS4_MOE884") != nullptr && std::atoi(std::getenv("DS4_MOE884")) != 0;
    if (f < 0 && !env) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !mx_tc70_device(dev)) return false;
    static std::atomic<int> maps_ok[16];   // 0 unknown, 1 no, 2 yes
    int c = maps_ok[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        const int bits = wmma70_probe(s);
        if (bits < 0) return false;   // (not decided yet: asked again at the next set)
        constexpr int need = kW70MapA | kW70MapB;
        c = (bits & need) == need ? 2 : 1;
        std::fprintf(stderr, "ds4: DS4_MOE884 on GPU%d: sm_70 WMMA fragment probe %s (maps 0x%x, need 0x%x)%s\n", dev,
                     c == 2 ? "ok" : "FAILED", bits, need, c == 2 ? "" : " - keeping mx_set_tc_kernel");
        maps_ok[dev].store(c, std::memory_order_relaxed);
    }
    return c == 2;
}
// (tests) the probe's bits on the current device, -1 when it is not a 7.0 device with sm_70 code for the kernel
inline int mx_tc70_probe_bits(cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !mx_tc70_device(dev)) return -1;
    return wmma70_probe(s);
}
#endif
