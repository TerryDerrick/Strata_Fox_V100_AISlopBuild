// tests/ling32/ling32_mla_exp_test.cu - the expanded-form MLA prefill (ling32_mla_exp.cu) against the engine's absorbed pipeline (mla_qabs + mla_attn, the fp32 scalar kernel + mla_out) and against the
// exact tensor-core absorbed kernel, on random data of the real geometry (H heads, nope 128, rope 64, vhead 128, kv_lora 512, fp32 latent cache), for several (tokens, position) shapes and slab sizes.
//   ling32_mla_exp_test [bench]      with "bench": also times a 2048-token chunk at 16384 context against the current tensor-core path
#include "ling32_kernels.hpp"

#include <cuda_runtime.h>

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
// T0 (sm_70 restructure plan): "golden <file>" appends each case's out, "check <file>" compares byte for byte. This is
// how the sm_70 path gets an exact-equality fence: every later fix must match the golden bytes, or (for changes that
// re-group sums) stay inside the fp64 tolerance.
std::string g_mode;          // "", "bench", "golden", "check"
std::string g_gpath;
size_t g_off = 0;
void golden_io(const std::vector<float>& out) {
    if (g_mode != "golden" && g_mode != "check") return;
    const size_t n = out.size() * sizeof(float);
    if (g_mode == "golden") {
        FILE* f = std::fopen(g_gpath.c_str(), g_off ? "ab" : "wb");
        if (!f) { std::printf("golden: cannot open %s\n", g_gpath.c_str()); std::exit(2); }
        std::fwrite(out.data(), 1, n, f); std::fclose(f);
    } else {
        std::vector<char> ref(n);
        FILE* f = std::fopen(g_gpath.c_str(), "rb");
        if (f) std::fseek(f, static_cast<long>(g_off), SEEK_SET);
        const bool rd = f && std::fread(ref.data(), 1, n, f) == n;
        const bool ok = rd && std::memcmp(ref.data(), out.data(), n) == 0;
        if (f) std::fclose(f);
        check(ok, "byte-identical to golden output", ok ? 0.0 : 1.0);
    }
    g_off += n;
}
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }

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
    if (g_mode == "dbg") {   // temporary: first NaN and first big-diff, with the o/r values
        size_t fn = (size_t)-1, fb = 0;
        double bm = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            if (fn == (size_t)-1 && !std::isfinite(o[i])) fn = i;
            const double dd = std::fabs(o[i] - r[i]);
            if (dd > bm) { bm = dd; fb = i; }
        }
        std::printf("DBG N=%d pos0=%d: firstNaN t=%zu h=%zu d=%zu o=%g r=%g | bigdiff t=%zu h=%zu d=%zu o=%.6f r=%.6f\n", N, pos0,
                    fn == (size_t)-1 ? 0 : fn / (d.H * 128), fn == (size_t)-1 ? 0 : (fn / 128) % d.H, fn == (size_t)-1 ? 0 : fn % 128,
                    fn == (size_t)-1 ? 0.f : o[fn], fn == (size_t)-1 ? 0.f : r[fn], fb / (d.H * 128), (fb / 128) % d.H, fb % 128, o[fb], r[fb]);
        // independent fp64 truth for the big-diff element (absorbed math, bf16 weights decoded exactly)
        auto bf = [](uint16_t u) { uint32_t x = static_cast<uint32_t>(u) << 16; float f; std::memcpy(&f, &x, 4); return static_cast<double>(f); };
        const size_t tt = fb / (d.H * 128), hh = (fb / 128) % d.H, dcol = fb % 128;
        const double sc = 1.0 / std::sqrt(192.0);
        std::vector<double> qab(512, 0.0);
        for (int r_ = 0; r_ < 512; ++r_) { double a = 0; for (int m = 0; m < 128; ++m) a += d.q[(tt * d.H + hh) * 192 + m] * bf(d.wk[(hh * 128 + m) * 512 + r_]); qab[r_] = a; }
        const size_t nk = static_cast<size_t>(pos0) + tt + 1;
        double mx = -1e300, den = 0;
        std::vector<double> sk(nk);
        for (size_t k = 0; k < nk; ++k) {
            double a = 0;
            for (int r_ = 0; r_ < 512; ++r_) a += qab[r_] * d.cache[k * 576 + r_];
            for (int j = 0; j < 64; ++j) a += d.q[(tt * d.H + hh) * 192 + 128 + j] * d.cache[k * 576 + 512 + j];
            sk[k] = a * sc; if (sk[k] > mx) mx = sk[k];
        }
        double vv = 0;
        for (size_t k = 0; k < nk; ++k) den += std::exp(sk[k] - mx);
        for (size_t k = 0; k < nk; ++k) { const double p = std::exp(sk[k] - mx) / den; double a = 0; for (int r_ = 0; r_ < 512; ++r_) a += bf(d.wv[(hh * 128 + dcol) * 512 + r_]) * d.cache[k * 576 + r_]; vv += p * a; }
        const double gv = 1.0 / (1.0 + std::exp(-static_cast<double>(d.gate[tt * d.H + hh])));
        std::printf("     truth(fp64 absorbed) = %.6f (gate %.6f)\n", vv * gv, gv);
        {   // what the kernel's own online-softmax state holds for this row: Oacc row (dims 0..3) and ML (m, l), vs fp64 expectation
            const size_t kpl = (size_t)d.H * slab * 192, vpl = (size_t)d.H * slab * 128;
            float* OA = reinterpret_cast<float*>(static_cast<char*>(ews) + 4 * (kpl + vpl));
            float* MLp = OA + static_cast<size_t>(N) * d.H * 128;
            const size_t rr = tt * d.H + hh;
            float mld[2], oad[4];
            CK(cudaMemcpy(mld, MLp + rr * 2, 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(oad, OA + rr * 128, 16, cudaMemcpyDeviceToHost));
            std::printf("     STATE m,l=%.7g %.7g (exp %.7g %.7g) Oacc0..3:", mld[0], mld[1], mx, den);
            for (int i = 0; i < 4; ++i) std::printf(" %.7g", oad[i]);
            std::printf(" | exp:");
            for (int i = 0; i < 4; ++i) { double e = 0; for (size_t k = 0; k < nk; ++k) { double a = 0; for (int r_ = 0; r_ < 512; ++r_) a += bf(d.wv[(hh * 128 + i) * 512 + r_]) * d.cache[k * 576 + r_]; e += std::exp(sk[k] - mx) * a; } std::printf(" %.7g", e); }
            std::printf("\n");
        }
        { auto pr8=[&](int hh2,int t0){ std::printf("SAMP h%d t%d o:",hh2,t0); for(int i=0;i<8;++i) std::printf(" %.6g", o[((size_t)t0*d.H+hh2)*128+i]); std::printf(" | r:"); for(int i=0;i<8;++i) std::printf(" %.6g", r[((size_t)t0*d.H+hh2)*128+i]); std::printf(" || o+64:"); for(int i=0;i<4;++i) std::printf(" %.6g", o[((size_t)t0*d.H+hh2)*128+64+i]); std::printf(" | r+64:"); for(int i=0;i<4;++i) std::printf(" %.6g", r[((size_t)t0*d.H+hh2)*128+64+i]); std::printf("\n"); }; pr8(0,0); pr8(2,0); }
        for (int hh2 = 0; hh2 < d.H; ++hh2) {
            int nb = 0, nn = 0; size_t dlo = 999, dhi = 0, tlo = 9999, thi = 0;
            for (size_t i = 0; i < r.size(); ++i) {
                const size_t t_ = i / (d.H * 128), h_ = (i / 128) % d.H, dc_ = i % 128;
                if (h_ != static_cast<size_t>(hh2)) continue;
                if (!std::isfinite(o[i])) { ++nn; continue; }
                if (std::fabs(o[i] - r[i]) > 2e-5 * std::max(1.0, mr)) { ++nb; if (dc_ < dlo) dlo = dc_; if (dc_ > dhi) dhi = dc_; if (t_ < tlo) tlo = t_; if (t_ > thi) thi = t_; }
            }
            std::printf("HIST h%d finite-bad=%d nan=%d d %zu..%zu t %zu..%zu\n", hh2, nb, nn, dlo, dhi, tlo, thi);
        }
    }
    if (also_exact_tc) {
        std::snprintf(buf, sizeof(buf), "N=%d pos0=%d slab=%d: expanded vs absorbed exact tensor-core kernel", N, pos0, slab);
        check(md2 < 3e-5 * std::max(1.0, mr), buf, md2);
    }
    golden_io(o);   // golden/check mode: exact-equality fence for the sm_70 path
    cudaFree(qabs); cudaFree(ctx); cudaFree(ctx2); cudaFree(ref); cudaFree(ref2); cudaFree(out); cudaFree(dpos); cudaFree(ws); cudaFree(ews);
}
}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 7) { std::printf("needs sm_70+: skipped\n"); return 0; }
    const bool exact_tc = prop.major >= 8;   // the absorbed exact tensor-core reference (mma884): sm_80+ only
    if (argc > 1 && (std::string(argv[1]) == "golden" || std::string(argv[1]) == "check" || std::string(argv[1]) == "dbg")) { g_mode = argv[1]; if (argc > 2) g_gpath = argv[2]; }
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    {
        Data d = make_data(4, 96, 1500, 11);
        run_case(d, 1, 0, 64, exact_tc);   // probe: one key, softmax degenerate (isolates score path vs V path)
        run_case(d, 2, 0, 64, exact_tc);
        run_case(d, 40, 0, 64, exact_tc);    // first chunk, slab = 1 tile pair
        run_case(d, 70, 0, 256, exact_tc);
        run_case(d, 96, 1000, 128, exact_tc); // later chunk: keys of earlier chunks in several slabs
        run_case(d, 33, 1, 2048, exact_tc); run_case(d, 33, 31, 2048, exact_tc); run_case(d, 33, 32, 2048, exact_tc); run_case(d, 33, 33, 2048, exact_tc); run_case(d, 33, 64, 2048, exact_tc); run_case(d, 33, 969, 2048, exact_tc); run_case(d, 33, 1400, 2048, exact_tc);
        run_case(d, 17, 63, 64, exact_tc);    // ragged edges
    }
    {
        Data d = make_data(32, 300, 3600, 5);   // the real head count
        run_case(d, 300, 3000, 1024, exact_tc);
        run_case(d, 129, 0, 2048, exact_tc);
    }
    if (bench) {
        const int H = 32, N = 2048, pos0 = 14336, W = 576, R = 512, NOPE = 128, ROPE = 64, V = 128;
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
        const double t_abs = time_ms([&] {
            mla_qabs(d.dq, d.dwk, qabs, N, H, NOPE, ROPE, R, 0);
            mla_attn_fast(qabs, d.dq, d.dcache, dpos, ctx, N, H, NOPE, ROPE, R, scale, LatentFmt::F32, pos0 + N, 2, ws, wsb, 0);
            mla_out(ctx, d.dwv, d.dgate, ref, N, H, V, R, 0);
        }, 2);
        std::printf("N=%d context=%d: absorbed exact tensor-core path (qabs + attention + out): %.2f ms\n", N, pos0 + N, t_abs);
        for (int slab : {1024, 2048, 4096}) {
            const size_t eb = mla_exp_workspace_bytes(N, H, slab);
            void* ews;
            CK(cudaMalloc(&ews, eb));
            const double t = time_ms([&] { mla_exp_prefill(d.dq, d.dcache, W, d.dwk16, d.dwv16, d.dgate, out, N, H, pos0, scale, ews, eb, slab, 0); }, 2);
            std::printf("  expanded, slab %d keys (workspace %.0f MB): %.2f ms  (x%.2f)\n", slab, eb / 1048576.0, t, t_abs / t);
            cudaFree(ews);
        }
    }
    std::printf(g_fail ? "FAIL (%d failures)\n" : "PASS (0 failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
