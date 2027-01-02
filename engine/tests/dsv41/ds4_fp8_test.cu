// engine/tests/dsv41/ds4_fp8_test.cu
// GPU parity test (and --bench) of the official checkpoint's FP8 trunk in strata-dsv41 (ds4_gguf.cu, gg::kFmtFP8: E4M3
// codes with a ue8m0 scale a 32 values of a row, 32x32 blocks in the official checkpoint):
//   1. rows(): the decoded FP16 rows of an FP16-exact matrix and the BF16 rows of any matrix are the exact weights,
//      bit for bit (E4M3 value times a power of two, computed here in double).
//   2. mv(): the decode matvec (1..16 activations, aligned and unaligned paths, bias / alpha) against an F64 reference;
//      scales from 2^-25 to 2^10 (outside FP16's range: the kernels scale in F32).
//   3. fp8_gemm(): the exact prompt product - the WMMA path (sm_70+, 32x32-uniform scales) and the plain F32 path
//      (any device, any scales) - against an F64 reference of the FP16-rounded activations times the exact weights,
//      partial tiles, beta; and a matrix whose scaled weights FP16 cannot hold (2^-28), where decoded FP16 rows lose
//      them and fp8_gemm keeps them: why the prefill's auto mode sends such matrices to fp8_gemm.
// Tolerance: |gpu - ref| <= 1e-5 * sum |w x| (F32 sums of up to 8192 products, any order) - the weights themselves are
// exact, so a decode or scale error shows as a difference of whole values, far past it.
// Exit 0: pass, 1: a failure, 77: no CUDA device (ctest SKIP_RETURN_CODE).  --bench: matvec GB/s (FP8 against BF16 of the
// same shapes) and fp8_gemm TFLOPS at the official trunk's shapes.

#include "ds4_gguf.cuh"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gg = strata::ds4::gguf;
namespace x3 = strata::dsv41k::exl3;

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

double e4m3(uint8_t c) {   // exact (no NaN codes in these matrices)
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (c & 0x80) ? -v : v;
}

// a host FP8 matrix: codes [n][k], scales [n][k / 32] (uniform over 32 rows when tile32)
struct HostFp8 {
    int n = 0, k = 0;
    std::vector<uint8_t> codes, scales;
    double w(int r, int c) const { return e4m3(codes[(size_t) r * k + c]) * std::ldexp(1.0, (int) scales[(size_t) r * (k / 32) + c / 32] - 127); }
};

HostFp8 make_fp8(int n, int k, int emin, int emax, bool tile32, std::mt19937& rng, bool small_codes = false) {
    HostFp8 h;
    h.n = n, h.k = k;
    h.codes.resize((size_t) n * k);
    h.scales.resize((size_t) n * (k / 32));
    std::uniform_int_distribution<int> cd(0, 255), ed(emin + 127, emax + 127), sm(1, 7);
    for (auto& c : h.codes) {
        int v = small_codes ? sm(rng) | (cd(rng) & 0x80) : cd(rng);
        if ((v & 0x7f) == 0x7f) v &= 0xfe;   // (no NaN codes: the loader refuses them)
        c = (uint8_t) v;
    }
    for (int r = 0; r < n; ++r)
        for (int b = 0; b < k / 32; ++b)
            h.scales[(size_t) r * (k / 32) + b] = tile32 && (r & 31) != 0 ? h.scales[(size_t) (r & ~31) * (k / 32) + b]
                                                                          : (uint8_t) ed(rng);
    return h;
}

struct DevFp8 {
    uint8_t* codes = nullptr;
    uint8_t* scales = nullptr;
    x3::Mat m;
    DevFp8(const HostFp8& h, int flags) {
        CK(cudaMalloc(&codes, h.codes.size()));
        CK(cudaMalloc(&scales, h.scales.size()));
        CK(cudaMemcpy(codes, h.codes.data(), h.codes.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(scales, h.scales.data(), h.scales.size(), cudaMemcpyHostToDevice));
        m.fmt = gg::kFmtFP8;
        m.raw = codes;
        m.sc = scales;
        m.k = h.k;
        m.n = h.n;
        m.ld = h.k;
        m.sld = h.k / 32;
        m.K = flags;
    }
    ~DevFp8() {
        cudaFree(codes);
        cudaFree(scales);
    }
};

template <class T>
T* dev_copy(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T) + 64));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T>
std::vector<T> host_copy(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ---- 1. rows()
void test_rows() {
    std::mt19937 rng(1214);
    const HostFp8 h = make_fp8(96, 256, -15, 7, true, rng);   // FP16-exact by construction
    DevFp8 d(h, gg::kFp8F16Exact | gg::kFp8Tile32);
    uint16_t* out = nullptr;
    CK(cudaMalloc(&out, (size_t) h.n * h.k * 2));
    for (int bf = 0; bf < 2; ++bf) {
        gg::rows(d.m, out, bf != 0, 0);
        CK(cudaDeviceSynchronize());
        const std::vector<uint16_t> got = host_copy(out, (size_t) h.n * h.k);
        int bad = 0;
        for (int r = 0; r < h.n; ++r)
            for (int c = 0; c < h.k; ++c) {
                const float v = (float) h.w(r, c);   // exact in F32
                uint16_t want;
                if (bf) {
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    want = (uint16_t) (u >> 16);   // (exact: the low 16 bits are zero)
                } else {
                    want = strata::kernels::f16_from_f32(v);
                }
                bad += got[(size_t) r * h.k + c] != want;
            }
        CHECK(bad == 0, "rows(%s): %d of %d weights not the exact value", bf ? "bf16" : "f16", bad, h.n * h.k);
    }
    // a view of rows 32..95 moves the codes and the scales together
    const x3::Mat v = gg::view(d.m, 32, 64);
    gg::rows(v, out, true, 0);
    CK(cudaDeviceSynchronize());
    const std::vector<uint16_t> got = host_copy(out, (size_t) 64 * h.k);
    int bad = 0;
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < h.k; ++c) {
            const float f = (float) h.w(32 + r, c);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            bad += got[(size_t) r * h.k + c] != (uint16_t) (u >> 16);
        }
    CHECK(bad == 0, "rows(view 32..95): %d weights wrong", bad);
    cudaFree(out);
    std::printf("  rows: exact FP16 / BF16 decode, views: %s\n", g_failures ? "FAIL" : "ok");
}

// ---- 2. mv()
void test_mv() {
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int shapes[][2] = {{64, 256}, {512, 5120}, {96, 1280}};
    int fails0 = g_failures;
    for (const auto& sh : shapes) {
        const int n = sh[0], k = sh[1];
        const HostFp8 h = make_fp8(n, k, -25, 10, false, rng);
        DevFp8 d(h, 0);
        for (int nc : {1, 2, 3, 8, 16}) {
            for (int misalign = 0; misalign < 2; ++misalign) {
                const size_t xcs = (size_t) k + (misalign ? 1 : 0);   // (odd stride + offset: the one-code-a-lane path)
                std::vector<float> x((size_t) nc * xcs + 4), bias(n);
                for (auto& v : x) v = nd(rng);
                for (auto& v : bias) v = nd(rng);
                float* dx = dev_copy(x);
                float* db = dev_copy(bias);
                float* dy = nullptr;
                CK(cudaMalloc(&dy, (size_t) nc * n * 4));
                x3::MvJob j;
                j.m = &d.m;
                j.xf = dx + misalign;
                j.y = dy;
                j.bias = misalign ? db : nullptr;
                j.alpha = misalign ? 0.5f : 1.0f;
                j.ncol = nc;
                j.xf_cs = xcs;
                j.y_cs = (size_t) n;
                CHECK(gg::mv(&j, 1, 0), "mv returned false (n %d k %d nc %d)", n, k, nc);
                CK(cudaDeviceSynchronize());
                const std::vector<float> y = host_copy(dy, (size_t) nc * n);
                double worst = 0.0;
                for (int c = 0; c < nc; ++c)
                    for (int r = 0; r < n; ++r) {
                        double ref = 0.0, mag = 0.0;
                        for (int i = 0; i < k; ++i) {
                            const double t = h.w(r, i) * (double) x[(size_t) c * xcs + misalign + i];
                            ref += t;
                            mag += std::fabs(t);
                        }
                        ref = j.alpha * ref + (j.bias ? bias[r] : 0.0);
                        const double err = std::fabs((double) y[(size_t) c * n + r] - ref) / (mag * j.alpha + 1e-300 + (j.bias ? std::fabs(bias[r]) : 0.0));
                        worst = std::max(worst, err);
                    }
                CHECK(worst <= 1e-5, "mv n %d k %d nc %d %s: relative error %.3g", n, k, nc, misalign ? "unaligned" : "aligned", worst);
                cudaFree(dx);
                cudaFree(db);
                cudaFree(dy);
            }
        }
    }
    std::printf("  mv: 3 shapes x 1..16 activations x aligned/unaligned: %s\n", g_failures == fails0 ? "ok" : "FAIL");
}

// ---- 3. fp8_gemm()
double gemm_check(const HostFp8& h, const x3::Mat& m, int rows, float beta, std::mt19937& rng, bool simt) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int ldx = h.k, ldy = h.n;
    std::vector<uint16_t> x16((size_t) rows * ldx);
    for (auto& v : x16) v = strata::kernels::f16_from_f32(nd(rng));
    std::vector<float> y0((size_t) rows * ldy);
    for (auto& v : y0) v = nd(rng);
    uint16_t* dx = dev_copy(x16);
    float* dy = dev_copy(y0);
    gg::fp8_gemm_force_simt(simt);
    const bool ok = gg::fp8_gemm(m, dx, ldx, rows, dy, ldy, beta, 0);
    gg::fp8_gemm_force_simt(false);
    CK(cudaDeviceSynchronize());
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: fp8_gemm returned false\n");
        return 1.0;
    }
    const std::vector<float> y = host_copy(dy, (size_t) rows * ldy);
    double worst = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < h.n; ++c) {
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < h.k; ++i) {
                const double t = (double) strata::kernels::f32_from_f16(x16[(size_t) r * ldx + i]) * h.w(c, i);
                ref += t;
                mag += std::fabs(t);
            }
            const double yb = beta != 0.0f ? beta * (double) y0[(size_t) r * ldy + c] : 0.0;
            worst = std::max(worst, std::fabs((double) y[(size_t) r * ldy + c] - (ref + yb)) / (mag + std::fabs(yb) + 1e-300));
        }
    cudaFree(dx);
    cudaFree(dy);
    return worst;
}

void test_gemm() {
    std::mt19937 rng(7);
    int fails0 = g_failures;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    const int shapes[][2] = {{96, 256}, {256, 1024}, {64, 512}};
    for (const auto& sh : shapes) {
        const HostFp8 h = make_fp8(sh[0], sh[1], -25, 10, true, rng);   // 32x32 blocks, scales past FP16's range
        DevFp8 d(h, gg::kFp8Tile32);
        for (int rows : {1, 37, 64, 200}) {
            for (int simt = 0; simt < 2; ++simt) {
                const float beta = rows == 37 ? 0.5f : 0.0f;
                const double e = gemm_check(h, d.m, rows, beta, rng, simt != 0);
                CHECK(e <= 1e-5, "fp8_gemm %s n %d k %d rows %d beta %.1f: relative error %.3g", simt ? "f32" : (major >= 7 ? "wmma" : "f32"),
                      h.n, h.k, rows, beta, e);
            }
        }
    }
    {   // per-row scales (not 32x32): the plain F32 path whatever the device
        const HostFp8 h = make_fp8(64, 256, -20, 5, false, rng);
        DevFp8 d(h, 0);
        const double e = gemm_check(h, d.m, 50, 0.0f, rng, false);
        CHECK(e <= 1e-5, "fp8_gemm per-row scales: relative error %.3g", e);
    }
    std::printf("  fp8_gemm: %s path + F32 path, partial tiles, beta, per-row scales: %s\n", major >= 7 ? "WMMA" : "(no sm_70: F32)",
                g_failures == fails0 ? "ok" : "FAIL");
}

// ---- 4. why: weights FP16 cannot hold (2^-9 codes at a 2^-19 scale = 2^-28, under FP16's 2^-24)
void test_outside_f16() {
    std::mt19937 rng(19);
    int fails0 = g_failures;
    HostFp8 h = make_fp8(64, 256, -19, -19, true, rng, true);   // subnormal codes (values 2^-9 .. 7 2^-9) at 2^-19
    DevFp8 d(h, gg::kFp8Tile32);                                 // (no kFp8F16Exact: the loader's check would say so)
    uint16_t* w16 = nullptr;
    CK(cudaMalloc(&w16, (size_t) h.n * h.k * 2));
    gg::rows(d.m, w16, false, 0);
    CK(cudaDeviceSynchronize());
    const std::vector<uint16_t> f16 = host_copy(w16, (size_t) h.n * h.k);
    int lost = 0;
    for (size_t i = 0; i < f16.size(); ++i)
        lost += (double) strata::kernels::f32_from_f16(f16[i]) != h.w((int) (i / h.k), (int) (i % h.k));
    CHECK(lost > 0, "expected FP16 rows to lose some 2^-28 weights (lost %d)", lost);
    const double e = gemm_check(h, d.m, 40, 0.0f, rng, false);
    CHECK(e <= 1e-5, "fp8_gemm on weights outside FP16: relative error %.3g", e);
    CHECK(!gg::fp8_predecodable(d.m), "fp8_predecodable() true for a matrix without kFp8F16Exact (DS4_FP8_PREFILL set?)");
    cudaFree(w16);
    std::printf("  outside FP16: FP16 rows lose %d of %zu weights, fp8_gemm exact: %s\n", lost, f16.size(),
                g_failures == fails0 ? "ok" : "FAIL");
}

// ---- --bench
float time_ms(const std::function<void()>& f, int iters) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

void bench() {
    std::mt19937 rng(3);
    std::printf("\nbench (matvec, 1 activation: FP8 codes + scales against BF16 of the same shape)\n");
    const int shapes[][2] = {{32768, 1280}, {5120, 8192}, {1024, 4096}, {2304, 5120}, {5120, 2304}, {25600, 6144}};
    for (const auto& sh : shapes) {
        const int n = sh[0], k = sh[1];
        const HostFp8 h = make_fp8(n, k, -14, -8, true, rng);
        DevFp8 d(h, gg::kFp8F16Exact | gg::kFp8Tile32);
        std::vector<uint16_t> bf((size_t) n * k, 0x3c00);
        uint16_t* dbf = dev_copy(bf);
        x3::Mat mb;
        mb.fmt = gg::kFmtBF16;
        mb.raw = dbf;
        mb.k = k;
        mb.n = n;
        std::vector<float> x(k, 0.01f);
        float* dx = dev_copy(x);
        float* dy = nullptr;
        CK(cudaMalloc(&dy, (size_t) n * 4));
        x3::MvJob j;
        j.m = &d.m;
        j.xf = dx;
        j.y = dy;
        time_ms([&] { gg::mv(&j, 1, 0); }, 500);   // (a clock warm-up: the first shape on an idle card reads low)
        const float t8 = time_ms([&] { gg::mv(&j, 1, 0); }, 200);
        j.m = &mb;
        const float t16 = time_ms([&] { gg::mv(&j, 1, 0); }, 200);
        const double b8 = (double) n * k * 33.0 / 32.0, b16 = (double) n * k * 2.0;
        std::printf("  %6d x %5d: FP8 %7.1f us (%6.1f GB/s)   BF16 %7.1f us (%6.1f GB/s)   FP8/BF16 time %.2f\n", n, k,
                    t8 * 1e3, b8 / (t8 * 1e-3) / 1e9, t16 * 1e3, b16 / (t16 * 1e-3) / 1e9, t8 / t16);
        cudaFree(dbf);
        cudaFree(dx);
        cudaFree(dy);
    }
    std::printf("bench (fp8_gemm, the exact prompt product)\n");
    const int gshapes[][3] = {{25600, 6144, 512}, {32768, 1280, 512}, {5120, 8192, 512}};
    for (const auto& sh : gshapes) {
        const int n = sh[0], k = sh[1], rows = sh[2];
        const HostFp8 h = make_fp8(n, k, -19, -8, true, rng);
        DevFp8 d(h, gg::kFp8Tile32);
        std::vector<uint16_t> x16((size_t) rows * k, 0x2e66);
        uint16_t* dx = dev_copy(x16);
        float* dy = nullptr;
        CK(cudaMalloc(&dy, (size_t) rows * n * 4));
        for (int simt = 0; simt < 2; ++simt) {
            gg::fp8_gemm_force_simt(simt != 0);
            const float t = time_ms([&] { gg::fp8_gemm(d.m, dx, k, rows, dy, n, 0.0f, 0); }, 10);
            std::printf("  %6d x %5d x %4d rows: %s %8.2f ms (%6.2f TFLOPS)\n", n, k, rows, simt ? "F32 " : "WMMA", t,
                        2.0 * n * k * rows / (t * 1e-3) / 1e12);
        }
        gg::fp8_gemm_force_simt(false);
        cudaFree(dx);
        cudaFree(dy);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device found\n");
        return 77;
    }
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    std::printf("ds4_fp8_test on %s (sm_%d%d): the official FP8 trunk's kernels against F64 references\n", p.name, p.major, p.minor);
    if (std::getenv("DS4_FP8_PREFILL") != nullptr) std::printf("  (DS4_FP8_PREFILL is set: unset it for this test)\n");
    test_rows();
    test_mv();
    test_gemm();
    test_outside_f16();
    if (gg::launch_errors() > 0) {
        std::fprintf(stderr, "FAIL: %d kernel launch error(s)\n", gg::launch_errors());
        ++g_failures;
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL ds4_fp8_test CHECKS PASSED\n");
    if (do_bench) bench();
    return 0;
}
