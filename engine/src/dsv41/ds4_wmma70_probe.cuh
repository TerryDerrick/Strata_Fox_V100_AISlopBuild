// Strata. src/dsv41/ds4_wmma70_probe.cuh - BM2-6d: a run-time check of the sm_70 WMMA fragment maps that dsv41's hand-written
// fragment code relies on.  Included (inside their anonymous namespace) by ds4_mx_tc70.cuh (ds4_gguf.cu) and ds4_attn70.cuh
// (ds4_kernels.cu); each translation unit gets its own copy of the kernel and of the per-device result, so the probe runs at most
// once a device in each of the two (one 32-thread launch and one synchronisation each).
//
// Why: PTX does not specify how a WMMA fragment's elements map to the matrix - it is whatever nvcc lowers load_matrix_sync to - but
//   - mx_set_tc70_kernel (BM-V4b, DS4_MOE884) fills matrix_a row_major and matrix_b col_major fragments by hand from shared memory
//     (mx70_frag: lane l's row a_row(l) / column b_col(l), element t = column / row t), and
//   - sparse_attn_wmma70_kernel (BM-V4a, DS4_ATTN_WMMA70) stores the score accumulators by hand (BM2-3: a7_acc_r / a7_acc_c).
// Both maps were measured on a V100 with CUDA 12.x (docs/bench-results/2026-12-31-v100-claude-fixes-run7/results/wmma-layout.txt) and
// agree with CuTe's mma_traits_sm70.hpp, but a different toolkit could lower the fragments differently and the kernels would then give
// wrong numbers without any error.  So before either kernel is picked on a device, wmma70_probe() runs wmma70_probe_kernel: it loads
// known tiles with load_matrix_sync (and multiplies two with mma_sync) and reports which of the maps hold on every lane.  A kernel whose
// map failed is never picked; its caller logs that once and keeps the kernel it replaced (mx_set_tc_kernel / the scalar packed
// attention), which use no hand-written fragments.  ling32_mla_exp.cu's mla_exp_probe70_kernel is the model.
//
// Values: every probed element is a small integer (fp16-exact), and the product is 16 r + c, exact in F32, so a map either matches
// exactly or the probe fails.  DS4_WMMA70_PROBE_FAIL=1 (tests only) reports every map as failed, to exercise the fallback.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
// (included inside a namespace: the including file provides <mma.h>, <cuda_fp16.h>, <atomic> and <cstdlib>)

constexpr int kW70MapA = 1;     // matrix_a row_major: lane l holds row w70_a_row(l), element t = column t
constexpr int kW70MapB = 2;     // matrix_b col_major: lane l holds column w70_b_col(l), element t = row (k) t
constexpr int kW70MapAcc = 4;   // F32 accumulator (a loaded tile and an mma_sync result): element t at (w70_acc_r, w70_acc_c)
constexpr int kW70MapAll = kW70MapA | kW70MapB | kW70MapAcc;

// the maps (run 7's dump); the kernels keep their own copies (mx70_a_row / mx70_b_col, a7_acc_r / a7_acc_c) - the same expressions
__host__ __device__ __forceinline__ int w70_a_row(int l) { return (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4; }
__host__ __device__ __forceinline__ int w70_b_col(int l) { return (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4; }
__host__ __device__ __forceinline__ int w70_acc_r(int l, int t) { return (l & 1) + ((l >> 4) & 1) * 4 + ((l >> 2) & 1) * 8 + (t & 2); }
__host__ __device__ __forceinline__ int w70_acc_c(int l, int t) { return (l & 10) + (t & 1) + (t & 4); }

// one warp; *out = the kW70Map* bits whose map holds on all 32 lanes (0 on anything but sm_70 code)
__global__ void __launch_bounds__(32) wmma70_probe_kernel(int* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half hm[256];    // hm[e] = e: A row_major (r, c) = 16 r + c; B col_major (k, n) = 16 n + k
    __shared__ __align__(32) float fm[256];     // fm[e] = e: accumulator (r, c) = 16 r + c
    __shared__ __align__(32) __half pa[256];    // A[r][0] = r, A[r][1] = 1 (row major), the rest 0
    __shared__ __align__(32) __half pb[256];    // B[0][c] = 16, B[1][c] = c (row major), the rest 0: (A B)[r][c] = 16 r + c
    const int lane = (int) threadIdx.x;
    for (int e = lane; e < 256; e += 32) {
        const int r = e >> 4, c = e & 15;
        hm[e] = __int2half_rn(e);
        fm[e] = (float) e;
        pa[e] = __int2half_rn(c == 0 ? r : c == 1 ? 1 : 0);
        pb[e] = __int2half_rn(r == 0 ? 16 : r == 1 ? c : 0);
    }
    __syncwarp();
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> fa;
    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> fb;
    wm::fragment<wm::accumulator, 16, 16, 16, float> fc, fp;
    wm::load_matrix_sync(fa, hm, 16);
    wm::load_matrix_sync(fb, hm, 16);
    wm::load_matrix_sync(fc, fm, 16, wm::mem_row_major);
    bool a_ok = fa.num_elements == 16, b_ok = fb.num_elements == 16, c_ok = fc.num_elements == 8;
    for (int t = 0; t < 16 && t < fa.num_elements; ++t) a_ok = a_ok && __half2int_rn(fa.x[t]) == w70_a_row(lane) * 16 + t;
    for (int t = 0; t < 16 && t < fb.num_elements; ++t) b_ok = b_ok && __half2int_rn(fb.x[t]) == w70_b_col(lane) * 16 + t;
    for (int t = 0; t < 8 && t < fc.num_elements; ++t) c_ok = c_ok && fc.x[t] == (float) (w70_acc_r(lane, t) * 16 + w70_acc_c(lane, t));
    // an mma_sync result follows the same map (the attention stores one by hand)
    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> fbr;
    wm::load_matrix_sync(fa, pa, 16);
    wm::load_matrix_sync(fbr, pb, 16);
    wm::fill_fragment(fp, 0.0f);
    wm::mma_sync(fp, fa, fbr, fp);
    for (int t = 0; t < 8 && t < fp.num_elements; ++t) c_ok = c_ok && fp.x[t] == (float) (w70_acc_r(lane, t) * 16 + w70_acc_c(lane, t));
    a_ok = __all_sync(0xffffffffu, a_ok);
    b_ok = __all_sync(0xffffffffu, b_ok);
    c_ok = __all_sync(0xffffffffu, c_ok);
    if (lane == 0) *out = (a_ok ? kW70MapA : 0) | (b_ok ? kW70MapB : 0) | (c_ok ? kW70MapAcc : 0);
#else
    if (threadIdx.x == 0) *out = 0;
#endif
}

// The kW70Map* bits that hold on the current device (probed on stream s the first time, then cached a device), or -1 when the probe
// cannot run now: s is being captured into a graph (the probe needs a synchronisation), or the device number is out of range.  The
// caller then keeps the old kernel for this call and asks again next time.  A launch or copy error counts as every map failed.
inline int wmma70_probe(cudaStream_t s) {
    static std::atomic<int> state[64];   // 0 unknown, else 1 + the bits
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return -1;
    }
    const int st = state[dev].load(std::memory_order_relaxed);
    if (st != 0) return st - 1;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return -1;
    }
    int* d = nullptr;
    int bits = 0;
    bool ok = cudaMalloc(&d, sizeof(int)) == cudaSuccess;
    if (ok) {
        wmma70_probe_kernel<<<1, 32, 0, s>>>(d);
        ok = cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(&bits, d, sizeof(int), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;
    }
    if (d != nullptr) cudaFree(d);
    if (!ok) {
        (void) cudaGetLastError();
        bits = 0;
    }
    static const bool force_fail = std::getenv("DS4_WMMA70_PROBE_FAIL") != nullptr && std::atoi(std::getenv("DS4_WMMA70_PROBE_FAIL")) != 0;
    if (force_fail) bits = 0;
    state[dev].store(bits + 1, std::memory_order_relaxed);
    return bits;
}
#endif   // !STRATA_USE_HIP && !STRATA_METAL
