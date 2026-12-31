// tests/ling32/ling32_mla_exp_test.cu - the expanded-form MLA prefill (ling32_mla_exp.cu) against the engine's absorbed pipeline (mla_qabs + mla_attn, the fp32 scalar kernel + mla_out) and against the
// exact tensor-core absorbed kernel, on random data of the real geometry (H heads, nope 128, rope 64, vhead 128, kv_lora 512, fp32 latent cache), for several (tokens, position) shapes and slab sizes.
//   ling32_mla_exp_test [bench | bench-only] [golden <file> | check <file>]
//     "bench": also times a 2048-token chunk at 16384 context (against the current tensor-core path on sm_80+)
//     "bench-only": the bench without the parity cases, so a profiler's launch counts start at the bench (docs/V100_CLAUDE_FIXES_TESTING.md)
//     "golden <file>" / "check <file>": write / compare every parity case's output byte for byte (the exactness gate)
//     "layout": print the WMMA operand fragment maps of this device (16x16x16 half), then exit
//     "compare <file>": like "check", but reports how far each case is from the golden output (floats that differ, largest absolute
//     and ULP difference) instead of failing on the first moved bit: for changes that move bits on purpose (E34) and a re-baseline
//     "mma884": checks the raw mma.m8n8k4 fragment maps against WMMA 16x16x16 and which k-step order reproduces WMMA's bits, then exits
//     bench options: "n=<tokens>" (default 2048), "ctx=<context>" (default 16384: pos0 = ctx - n), "slabs=<a,b,...>" (default
//     1024,2048,4096; each a multiple of 64)
//   Runs on sm_70+ (the Volta WMMA path); the exact tensor-core reference comparison needs sm_80+.
#include "ling32_kernels.hpp"

#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <mma.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::ling32::gpu;
using strata::ling32::LatentFmt;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

#if defined(STRATA_USE_HIP)
// The HIP build has the expanded-form MLA under the names mla_exph_* (ling32_mla_exp_hip.cu: WMMA kernel, the cache format is an argument); this test's cache is the fp32 latent cache (cfmt 0).
inline void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) { mla_exph_convert_weights(bf16_in, n, fp16_out, s); }
inline size_t mla_exp_workspace_bytes(int nmax, int H, int slab) { return mla_exph_workspace_bytes(nmax, H, slab); }
inline void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                            size_t ws_bytes, int slab, cudaStream_t s) {
    mla_exph_prefill(q, cache, lat_stride, 0, wk16, wv16, gate, out, N, H, pos0, scale, ws, ws_bytes, slab, s);
}
#endif

namespace {
int g_fail = 0;
void check(bool ok, const char* what, double v) {
    std::printf("  %-96s %s  (%.3g)\n", what, ok ? "ok" : "FAIL", v);
    if (!ok) ++g_fail;
}
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }

// golden output: "golden <file>" writes every parity case's expanded output to <file> in case order, "check <file>" compares each case
// byte for byte against it -- the exactness gate for changes that must not move a single bit (the tolerance checks stay as they are)
std::string g_golden_mode, g_golden_path;
size_t g_golden_off = 0;
void golden_io(const std::vector<float>& out, const char* what) {
    if (g_golden_mode.empty()) return;
    const size_t n = out.size() * sizeof(float);
    char buf[200];
    if (g_golden_mode == "golden") {
        FILE* f = std::fopen(g_golden_path.c_str(), g_golden_off ? "ab" : "wb");
        const bool ok = f && std::fwrite(out.data(), 1, n, f) == n;
        if (f) std::fclose(f);
        std::snprintf(buf, sizeof(buf), "%s: golden output written", what);
        check(ok, buf, ok ? 0.0 : 1.0);
    } else if (g_golden_mode == "compare") {
        std::vector<float> ref(out.size());
        FILE* f = std::fopen(g_golden_path.c_str(), "rb");
        const bool rd = f && std::fseek(f, static_cast<long>(g_golden_off), SEEK_SET) == 0 && std::fread(ref.data(), 1, n, f) == n;
        if (f) std::fclose(f);
        size_t ndiff = 0;
        double mabs = 0;
        long long mulp = 0;
        for (size_t i = 0; rd && i < out.size(); ++i) {
            int32_t a, b;
            std::memcpy(&a, &out[i], 4);
            std::memcpy(&b, &ref[i], 4);
            if (a == b) continue;
            ++ndiff;
            mabs = std::max(mabs, static_cast<double>(std::fabs(out[i] - ref[i])));
            const long long oa = a < 0 ? -static_cast<long long>(a & 0x7fffffff) : a;   // sign-magnitude to a monotonic integer line
            const long long ob = b < 0 ? -static_cast<long long>(b & 0x7fffffff) : b;
            mulp = std::max(mulp, oa > ob ? oa - ob : ob - oa);
        }
        if (!rd) std::printf("  %-96s %s\n", what, "compare: golden file unreadable or too short");
        else std::printf("  %-60s vs golden: %zu of %zu floats differ, max |diff| %.3g, max %lld ulp\n", what, ndiff, out.size(), mabs, mulp);
        if (!rd) ++g_fail;
    } else {
        std::vector<char> ref(n);
        FILE* f = std::fopen(g_golden_path.c_str(), "rb");
        const bool ok = f && std::fseek(f, static_cast<long>(g_golden_off), SEEK_SET) == 0 && std::fread(ref.data(), 1, n, f) == n &&
                        std::memcmp(ref.data(), out.data(), n) == 0;
        if (f) std::fclose(f);
        std::snprintf(buf, sizeof(buf), "%s: byte-identical to golden output", what);
        check(ok, buf, ok ? 0.0 : 1.0);
    }
    g_golden_off += n;
}

template <class F> double time_ms(F f, int reps) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    f();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) f();
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}

struct Data {
    int H, kv_cap;
    std::vector<float> q, cache, gate;
    std::vector<uint16_t> wk, wv;
    float *dq, *dcache, *dgate;
    uint16_t *dwk, *dwv, *dwk16, *dwv16;
};

Data make_data(int H, int N_cap, int kv_cap, unsigned seed) {
    Data d;
    d.H = H; d.kv_cap = kv_cap;
    const int NOPE = 128, ROPE = 64, QW = NOPE + ROPE, R = 512, W = R + ROPE, V = 128;
    const float scale = 1.0f / std::sqrt(192.0f);
    const float sq = std::sqrt(10.0f / (scale * std::sqrt(static_cast<float>(W))));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    d.q.resize(static_cast<size_t>(N_cap) * H * QW);
    d.cache.resize(static_cast<size_t>(kv_cap) * W);
    d.gate.resize(static_cast<size_t>(N_cap) * H);
    d.wk.resize(static_cast<size_t>(H) * NOPE * R);
    d.wv.resize(static_cast<size_t>(H) * V * R);
    for (auto& v : d.q) v = nd(rng) * 0.5f;
    for (auto& v : d.cache) v = nd(rng);
    for (auto& v : d.gate) v = nd(rng);
    for (auto& v : d.wk) v = f2bf(nd(rng) * 0.06f);
    for (auto& v : d.wv) v = f2bf(nd(rng) * 0.06f);
    (void)sq;
    CK(cudaMalloc(&d.dq, d.q.size() * 4)); CK(cudaMalloc(&d.dcache, d.cache.size() * 4)); CK(cudaMalloc(&d.dgate, d.gate.size() * 4));
    CK(cudaMalloc(&d.dwk, d.wk.size() * 2)); CK(cudaMalloc(&d.dwv, d.wv.size() * 2)); CK(cudaMalloc(&d.dwk16, d.wk.size() * 2)); CK(cudaMalloc(&d.dwv16, d.wv.size() * 2));
    CK(cudaMemcpy(d.dq, d.q.data(), d.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dcache, d.cache.data(), d.cache.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dgate, d.gate.data(), d.gate.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dwk, d.wk.data(), d.wk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.dwv, d.wv.data(), d.wv.size() * 2, cudaMemcpyHostToDevice));
    mla_exp_convert_weights(d.dwk, d.wk.size(), d.dwk16, 0);
    mla_exp_convert_weights(d.dwv, d.wv.size(), d.dwv16, 0);
    CK(cudaDeviceSynchronize());
    return d;
}

void run_case(const Data& d, int N, int pos0, int slab, bool also_exact_tc) {
    const int H = d.H, NOPE = 128, ROPE = 64, R = 512, W = R + ROPE, V = 128;
    const float scale = 1.0f / std::sqrt(192.0f);
    float *qabs, *ctx, *ref, *ref2, *out, *ctx2;
    CK(cudaMalloc(&qabs, static_cast<size_t>(N) * H * R * 4)); CK(cudaMalloc(&ctx, static_cast<size_t>(N) * H * R * 4)); CK(cudaMalloc(&ctx2, static_cast<size_t>(N) * H * R * 4));
    CK(cudaMalloc(&ref, static_cast<size_t>(N) * H * V * 4)); CK(cudaMalloc(&ref2, static_cast<size_t>(N) * H * V * 4)); CK(cudaMalloc(&out, static_cast<size_t>(N) * H * V * 4));
    int* dpos;
    CK(cudaMalloc(&dpos, 4));
    CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
    mla_qabs(d.dq, d.dwk, qabs, N, H, NOPE, ROPE, R, 0);
    mla_attn(qabs, d.dq, d.dcache, dpos, ctx, N, H, NOPE, ROPE, R, scale, true, 0);
    mla_out(ctx, d.dwv, d.dgate, ref, N, H, V, R, 0);
    const size_t wsb = mla_attn_fast_workspace(N, H, NOPE, ROPE, R, pos0 + N, LatentFmt::F32, 2);
    void* ws;
    CK(cudaMalloc(&ws, wsb + 16));
    if (also_exact_tc) {
        mla_attn_fast(qabs, d.dq, d.dcache, dpos, ctx2, N, H, NOPE, ROPE, R, scale, LatentFmt::F32, pos0 + N, 2, ws, wsb, 0);
        mla_out(ctx2, d.dwv, d.dgate, ref2, N, H, V, R, 0);
    }
    const size_t eb = mla_exp_workspace_bytes(N, H, slab);
    void* ews;
    CK(cudaMalloc(&ews, eb));
    mla_exp_prefill(d.dq, d.dcache, W, d.dwk16, d.dwv16, d.dgate, out, N, H, pos0, scale, ews, eb, slab, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> r(static_cast<size_t>(N) * H * V), r2(r.size()), o(r.size());
    CK(cudaMemcpy(r.data(), ref, r.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(r2.data(), ref2, r.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.data(), out, r.size() * 4, cudaMemcpyDeviceToHost));
    double md = 0, mr = 0, md2 = 0;
    bool finite = true;
    for (size_t i = 0; i < r.size(); ++i) {
        if (!std::isfinite(o[i])) finite = false;
        md = std::max(md, static_cast<double>(std::fabs(o[i] - r[i])));
        mr = std::max(mr, static_cast<double>(std::fabs(r[i])));
        if (also_exact_tc) md2 = std::max(md2, static_cast<double>(std::fabs(o[i] - r2[i])));
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "N=%d pos0=%d slab=%d: expanded vs absorbed fp32 scalar (max |ref| %.3f)", N, pos0, slab, mr);
    check(finite && md < 2e-5 * std::max(1.0, mr), buf, md);
    if (also_exact_tc) {
        std::snprintf(buf, sizeof(buf), "N=%d pos0=%d slab=%d: expanded vs absorbed exact tensor-core kernel", N, pos0, slab);
        check(md2 < 3e-5 * std::max(1.0, mr), buf, md2);
    }
    std::snprintf(buf, sizeof(buf), "N=%d pos0=%d slab=%d H=%d", N, pos0, slab, H);
    golden_io(o, buf);
    cudaFree(qabs); cudaFree(ctx); cudaFree(ctx2); cudaFree(ref); cudaFree(ref2); cudaFree(out); cudaFree(dpos); cudaFree(ws); cudaFree(ews);
}
#if !defined(STRATA_USE_HIP)
// "layout": which matrix element every lane holds in each 16x16x16 half WMMA operand fragment on this device.  The fragment kernel's
// next steps (P built in registers, swizzled conflict-free loads) need these maps; they are not documented for sm_70.  A 16 x 16
// matrix whose element at storage index i holds the value i (exact in fp16) is loaded into all four operand kinds and the
// accumulator; each lane writes the values it got.
__global__ void wmma_layout_kernel(int* out) {
    __shared__ __align__(32) __half m[256];
    __shared__ __align__(32) float mf[256];
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) { m[i] = __int2half_rn(i); mf[i] = static_cast<float>(i); }
    __syncwarp();
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> ar;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> ac;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> br;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bc;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> cr;
    nvcuda::wmma::load_matrix_sync(ar, m, 16);
    nvcuda::wmma::load_matrix_sync(ac, m, 16);
    nvcuda::wmma::load_matrix_sync(br, m, 16);
    nvcuda::wmma::load_matrix_sync(bc, m, 16);
    nvcuda::wmma::load_matrix_sync(cr, mf, 16, nvcuda::wmma::mem_row_major);
    int* o = out + lane * 5 * 33;
    o[0] = ar.num_elements; for (int t = 0; t < ar.num_elements && t < 32; ++t) o[1 + t] = __half2int_rn(ar.x[t]);
    o += 33; o[0] = ac.num_elements; for (int t = 0; t < ac.num_elements && t < 32; ++t) o[1 + t] = __half2int_rn(ac.x[t]);
    o += 33; o[0] = br.num_elements; for (int t = 0; t < br.num_elements && t < 32; ++t) o[1 + t] = __half2int_rn(br.x[t]);
    o += 33; o[0] = bc.num_elements; for (int t = 0; t < bc.num_elements && t < 32; ++t) o[1 + t] = __half2int_rn(bc.x[t]);
    o += 33; o[0] = cr.num_elements; for (int t = 0; t < cr.num_elements && t < 32; ++t) o[1 + t] = static_cast<int>(cr.x[t]);
}

// prints, per fragment kind and lane, the (row, col) of the matrix each element t holds: row-major storage index i = 16 row + col,
// column-major i = 16 col + row (A: rows = M, cols = K; B: rows = K, cols = N; accumulator: rows = M, cols = N)
void dump_wmma_layout() {
    int* d = nullptr;
    CK(cudaMalloc(&d, 32 * 5 * 33 * sizeof(int)));
    CK(cudaMemset(d, 0xff, 32 * 5 * 33 * sizeof(int)));
    wmma_layout_kernel<<<1, 32>>>(d);
    CK(cudaGetLastError());
    std::vector<int> h(32 * 5 * 33);
    CK(cudaMemcpy(h.data(), d, h.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaFree(d));
    const char* names[5] = {"matrix_a row_major", "matrix_a col_major", "matrix_b row_major", "matrix_b col_major", "accumulator (row_major store)"};
    const bool colmaj[5] = {false, true, false, true, false};
    for (int k = 0; k < 5; ++k) {
        std::printf("WMMA layout %s: elements per lane %d\n", names[k], h[k * 33]);
        for (int lane = 0; lane < 32; ++lane) {
            const int* o = h.data() + lane * 5 * 33 + k * 33;
            std::printf("  lane %2d:", lane);
            for (int t = 0; t < o[0] && t < 32; ++t) {
                const int i = o[1 + t];
                const int r = colmaj[k] ? i % 16 : i / 16, c = colmaj[k] ? i / 16 : i % 16;
                std::printf(" (%d,%d)", r, c);
            }
            std::printf("\n");
        }
    }
}

// "mma884" (R0 of the raw-MMA plan, docs/V100_CLAUDE_FIXES_TESTING.md section 24): can the fragment kernel's WMMA 16x16x16 products be
// written as raw mma.sync.m8n8k4 (row.col, f16 -> f32) and give the same bits?  WMMA on sm_70 issues 4 m8n8k4 per 16x16x16; each of
// the warp's four quad-pairs (lanes with the same bits 2 and 3) computes one 8x8 block.  The raw fragments are built from the maps the
// kernel already uses (a_row, b_col, acc_r / acc_c, copied here): lane l takes A row a_row(l), k = 4 s .. 4 s + 3 for step s, and B
// column b_col(l), the same k.  Block 0 checks the maps with small integers (every order gives the exact sum); blocks 1.. use operands
// spread over many binades, where the result depends on the order of the k-steps, and compare k order 0-1-2-3 and 3-2-1-0 against WMMA.
__device__ __forceinline__ int t_acc_r(int l, int t) { return (l & 1) + ((l >> 4) & 1) * 4 + ((l >> 2) & 1) * 8 + (t & 2); }
__device__ __forceinline__ int t_acc_c(int l, int t) { return (l & 10) + (t & 1) + (t & 4); }
__device__ __forceinline__ int t_a_row(int l) { return (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4; }
__device__ __forceinline__ int t_b_col(int l) { return (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4; }
__device__ __forceinline__ uint32_t t_pack(__half a, __half b) {
    __half2 h = __halves2half2(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void t_mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}
// one warp per block; A row-major [16][16], B column-major [16 n][16 k], C row-major [16][16] per block.  out per block: [3][256]
// floats: WMMA, raw order 0-3, raw order 3-0, each at row-major index 16 row + col
__global__ void mma884_kernel(const __half* A, const __half* B, const float* C, float* out) {
    const int lane = threadIdx.x, blk = blockIdx.x;
    A += blk * 256; B += blk * 256; C += blk * 256; out += blk * 3 * 256;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc;
    nvcuda::wmma::load_matrix_sync(fa, A, 16);
    nvcuda::wmma::load_matrix_sync(fb, B, 16);
    nvcuda::wmma::load_matrix_sync(fc, C, 16, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::mma_sync(fc, fa, fb, fc);
    nvcuda::wmma::store_matrix_sync(out, fc, 16, nvcuda::wmma::mem_row_major);
    const int ar = t_a_row(lane), bc = t_b_col(lane);
    for (int order = 0; order < 2; ++order) {
        float d[8];
        for (int t = 0; t < 8; ++t) d[t] = C[t_acc_r(lane, t) * 16 + t_acc_c(lane, t)];
        for (int i = 0; i < 4; ++i) {
            const int st = order == 0 ? i : 3 - i, k = 4 * st;
            const __half* a = A + ar * 16 + k;   // row ar, k .. k + 3
            const __half* b = B + bc * 16 + k;   // column bc, k .. k + 3
            t_mma884(d, t_pack(a[0], a[1]), t_pack(a[2], a[3]), t_pack(b[0], b[1]), t_pack(b[2], b[3]));
        }
        for (int t = 0; t < 8; ++t) out[(1 + order) * 256 + t_acc_r(lane, t) * 16 + t_acc_c(lane, t)] = d[t];
    }
}
int check_mma884() {
    const int nblk = 65;
    std::vector<__half> A(nblk * 256), B(nblk * 256);
    std::vector<float> C(nblk * 256), O(nblk * 3 * 256);
    std::mt19937 rng(884);
    std::uniform_real_distribution<float> u01(1.0f, 2.0f);
    std::uniform_int_distribution<int> ex(-14, 14), sg(0, 1), small(-3, 3);
    for (int b = 0; b < nblk; ++b)
        for (int i = 0; i < 256; ++i) {
            if (b == 0) {   // exact: products and sums of small integers
                A[b * 256 + i] = __float2half(static_cast<float>(small(rng)));
                B[b * 256 + i] = __float2half(static_cast<float>(small(rng)));
                C[b * 256 + i] = static_cast<float>(small(rng));
            } else {        // many binades: rounding depends on the summation order
                A[b * 256 + i] = __float2half((sg(rng) ? -1.f : 1.f) * u01(rng) * std::ldexp(1.0f, ex(rng)));
                B[b * 256 + i] = __float2half((sg(rng) ? -1.f : 1.f) * u01(rng) * std::ldexp(1.0f, ex(rng)));
                C[b * 256 + i] = (sg(rng) ? -1.f : 1.f) * u01(rng) * std::ldexp(1.0f, ex(rng));
            }
        }
    __half *dA, *dB;
    float *dC, *dO;
    CK(cudaMalloc(&dA, A.size() * 2)); CK(cudaMalloc(&dB, B.size() * 2)); CK(cudaMalloc(&dC, C.size() * 4)); CK(cudaMalloc(&dO, O.size() * 4));
    CK(cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, B.data(), B.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice));
    mma884_kernel<<<nblk, 32>>>(dA, dB, dC, dO);
    CK(cudaGetLastError());
    CK(cudaMemcpy(O.data(), dO, O.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dO);
    // block 0 against the exact host product too (the maps must be right before the order question means anything)
    int bad_exact = 0, bad_map = 0;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            float ref = C[r * 16 + c];
            for (int k = 0; k < 16; ++k) ref += __half2float(A[r * 16 + k]) * __half2float(B[c * 16 + k]);
            if (O[r * 16 + c] != ref) ++bad_exact;
            if (O[256 + r * 16 + c] != ref || O[512 + r * 16 + c] != ref) ++bad_map;
        }
    check(bad_exact == 0, "mma884: WMMA 16x16x16 exact on small integers (elements wrong)", bad_exact);
    check(bad_map == 0, "mma884: raw m8n8k4 maps (a_row, b_col, acc_r / acc_c) exact on small integers (elements wrong)", bad_map);
    long long same[2] = {0, 0};
    double mdiff[2] = {0, 0};
    const long long total = static_cast<long long>(nblk - 1) * 256;
    for (int b = 1; b < nblk; ++b)
        for (int i = 0; i < 256; ++i) {
            const float w = O[b * 768 + i];
            for (int o = 0; o < 2; ++o) {
                const float v = O[b * 768 + (1 + o) * 256 + i];
                if (std::memcmp(&v, &w, 4) == 0) ++same[o];
                else mdiff[o] = std::max(mdiff[o], static_cast<double>(std::fabs(v - w)) / std::max(1e-30, static_cast<double>(std::fabs(w))));
            }
        }
    std::printf("  mma884: k order 0-1-2-3: %lld of %lld elements bit-identical to WMMA (max relative diff %.3g)\n", same[0], total, mdiff[0]);
    std::printf("  mma884: k order 3-2-1-0: %lld of %lld elements bit-identical to WMMA (max relative diff %.3g)\n", same[1], total, mdiff[1]);
    std::printf("  mma884: %s\n", same[0] == total ? "raw m8n8k4 in k order 0-3 reproduces WMMA bit for bit" :
                                    same[1] == total ? "raw m8n8k4 in k order 3-0 reproduces WMMA bit for bit" : "neither order reproduces WMMA");
    std::printf(g_fail ? "FAIL (%d failures)\n" : "PASS (0 failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
#endif
}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    // sm_70 has its own WMMA path in ling32_mla_exp.cu (L32_MLA_VOLTA); the absorbed exact tensor-core reference (mla_attn_fast) is
    // only compared on sm_80+, the fp32 scalar reference runs everywhere
    if (prop.major < 7) { std::printf("needs sm_70+: skipped\n"); return 0; }
    const bool exact_tc = prop.major >= 8;
    bool bench = false, parity = true;
    int bench_n = 2048, bench_ctx = 16384;
    std::vector<int> bench_slabs = {1024, 2048, 4096};
    for (int i = 1; i < argc; ++i) {   // [bench | bench-only] [golden <file> | check <file>] [n=..] [ctx=..] [slabs=..]
        const std::string a = argv[i];
        if (a.rfind("n=", 0) == 0) { bench_n = std::atoi(a.c_str() + 2); continue; }
        if (a.rfind("ctx=", 0) == 0) { bench_ctx = std::atoi(a.c_str() + 4); continue; }
        if (a.rfind("slabs=", 0) == 0) {
            bench_slabs.clear();
            const char* c = a.c_str() + 6;
            while (*c != 0) {
                const int v = std::atoi(c);
                if (v > 0 && v % 64 == 0) bench_slabs.push_back(v);
                while (*c != 0 && *c != ',') ++c;
                if (*c == ',') ++c;
            }
            continue;
        }
        if (a == "bench") bench = true;
        else if (a == "bench-only") { bench = true; parity = false; }   // profiling: the bench's launches come first (no parity cases before them)
        else if ((a == "golden" || a == "check" || a == "compare") && i + 1 < argc) { g_golden_mode = a; g_golden_path = argv[++i]; }
#if !defined(STRATA_USE_HIP)
        else if (a == "layout") { dump_wmma_layout(); return 0; }   // WMMA operand fragment maps of this device, then exit
        else if (a == "mma884") return check_mma884();                 // raw m8n8k4 maps and k order against WMMA, then exit
#endif
    }
    if (parity) {
        {
            Data d = make_data(4, 96, 1500, 11);
            run_case(d, 40, 0, 64, exact_tc);        // first chunk, slab = 1 tile pair
            run_case(d, 70, 0, 256, exact_tc);
            run_case(d, 96, 1000, 128, exact_tc);    // later chunk: keys of earlier chunks in several slabs
            run_case(d, 33, 1400, 512, exact_tc);
            run_case(d, 17, 63, 64, exact_tc);       // ragged edges
        }
        {
            Data d = make_data(32, 300, 3600, 5);   // the real head count
            run_case(d, 300, 3000, 1024, exact_tc);
            run_case(d, 129, 0, 2048, exact_tc);
        }
    }
    if (bench) {
        if (bench_n < 1 || bench_ctx < bench_n || bench_slabs.empty()) { std::printf("bad bench options (n=%d ctx=%d)\n", bench_n, bench_ctx); return 1; }
        const int H = 32, N = bench_n, pos0 = bench_ctx - bench_n, W = 576, R = 512, NOPE = 128, ROPE = 64, V = 128;
        Data d = make_data(H, N, pos0 + N, 3);
        const float scale = 1.0f / std::sqrt(192.0f);
        float *qabs, *ctx, *ref, *out;
        CK(cudaMalloc(&qabs, static_cast<size_t>(N) * H * R * 4)); CK(cudaMalloc(&ctx, static_cast<size_t>(N) * H * R * 4));
        CK(cudaMalloc(&ref, static_cast<size_t>(N) * H * V * 4)); CK(cudaMalloc(&out, static_cast<size_t>(N) * H * V * 4));
        int* dpos;
        CK(cudaMalloc(&dpos, 4));
        CK(cudaMemcpy(dpos, &pos0, 4, cudaMemcpyHostToDevice));
        const size_t wsb = mla_attn_fast_workspace(N, H, NOPE, ROPE, R, pos0 + N, LatentFmt::F32, 2);
        void* ws;
        CK(cudaMalloc(&ws, wsb + 16));
        double t_abs = 0;
        if (exact_tc) {
            t_abs = time_ms([&] {
                mla_qabs(d.dq, d.dwk, qabs, N, H, NOPE, ROPE, R, 0);
                mla_attn_fast(qabs, d.dq, d.dcache, dpos, ctx, N, H, NOPE, ROPE, R, scale, LatentFmt::F32, pos0 + N, 2, ws, wsb, 0);
                mla_out(ctx, d.dwv, d.dgate, ref, N, H, V, R, 0);
            }, 2);
            std::printf("N=%d context=%d: absorbed exact tensor-core path (qabs + attention + out): %.2f ms\n", N, pos0 + N, t_abs);
        } else {
            std::printf("N=%d context=%d: absorbed exact tensor-core baseline needs sm_80+: not timed\n", N, pos0 + N);
        }
        // achieved tensor throughput of the expanded form: row r sees keys 0 .. pos0 + r (causal), and a (query, key, head) pair costs
        // 1,920 tensor FLOPs (3 split products x (192 score + 128 value) MACs x 2); 1 V100 peaks at 125 TFLOP/s (SXM2, 1,530 MHz)
        double pairs = 0;
        for (int r = 0; r < N; ++r) pairs += static_cast<double>(pos0 + r + 1);
        pairs *= H;
        for (int slab : bench_slabs) {
            const size_t eb = mla_exp_workspace_bytes(N, H, slab);
            void* ews;
            CK(cudaMalloc(&ews, eb));
            const double t = time_ms([&] { mla_exp_prefill(d.dq, d.dcache, W, d.dwk16, d.dwv16, d.dgate, out, N, H, pos0, scale, ews, eb, slab, 0); }, 2);
            const double tflops = 1920.0 * pairs / (t * 1e-3) / 1e12;
            if (exact_tc) std::printf("  expanded, slab %d keys (workspace %.0f MB): %.2f ms  (x%.2f)  %.1f tensor TFLOP/s\n", slab, eb / 1048576.0, t, t_abs / t, tflops);
            else std::printf("  expanded, slab %d keys (workspace %.0f MB): %.2f ms  %.1f tensor TFLOP/s\n", slab, eb / 1048576.0, t, tflops);
            cudaFree(ews);
        }
    }
    std::printf(g_fail ? "FAIL (%d failures)\n" : "PASS (0 failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
