// tests/ling32/ling32_mla_exp_test.cu - the expanded-form MLA prefill (ling32_mla_exp.cu) against the engine's absorbed pipeline (mla_qabs + mla_attn, the fp32 scalar kernel + mla_out) and against the
// exact tensor-core absorbed kernel, on random data of the real geometry (H heads, nope 128, rope 64, vhead 128, kv_lora 512, fp32 latent cache), for several (tokens, position) shapes and slab sizes.
//   ling32_mla_exp_test [bench | bench-only] [golden <file> | check <file>]
//     "bench": also times a 2048-token chunk at 16384 context (against the current tensor-core path on sm_80+)
//     "bench-only": the bench without the parity cases, so a profiler's launch counts start at the bench (docs/V100_CLAUDE_FIXES_TESTING.md)
//     "golden <file>" / "check <file>": write / compare every parity case's output byte for byte (the exactness gate)
//     "layout": print the WMMA operand fragment maps of this device (16x16x16 half), then exit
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
        else if ((a == "golden" || a == "check") && i + 1 < argc) { g_golden_mode = a; g_golden_path = argv[++i]; }
#if !defined(STRATA_USE_HIP)
        else if (a == "layout") { dump_wmma_layout(); return 0; }   // WMMA operand fragment maps of this device, then exit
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
