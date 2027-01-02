// tests/ling32/ling32_v3_test.cu - BM-V3: the sm_70 tile of the tensor-core prefill GEMMs (ling32_volta.cuh) against the default sm_70 path.
//   ling32_v3_test            (no model file; random S_K weights)
//
// On a compute capability 7.0 device (V100):
//   1. g_volta_v3 = 2 (V3 tile, the old WMMA chain) must be BIT-IDENTICAL to g_volta_v3 = 0 (the default volta_group_step path): the trunk GEMM (gemm_sk_tc) for S4/5/6/8_K,
//      tc_mode 0 and 2, partial row / token tiles, accumulate on and off; the grouped experts (moe_tc_gu / moe_tc_dn) with mixed codes (S4 / S5 / S6 gate-up, S8 down: both code
//      classes), tile widths 16 / 32.
//   2. g_volta_v3 = 1 (tc_mode bit 1 modelled: a fresh accumulator per 16-k MMA) against a float64 reference: the largest error relative to sum |w x| must stay within 2x the default
//      path's (+1e-7), i.e. the modelled mode is no worse; the printed errors are the numbers to compare with other cards (mode 2 there).
// On any other device the V3 tile is never taken (volta_v3_active() == 0): the test says so and checks that setting g_volta_v3 changes nothing (exit 0).
#include "ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::ling32;
using namespace strata::ling32::gpu;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
int sbytes(int code) { return code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }
// random S_K superblocks with finite scales: D = 2^-k-ish in [1e-3, 3e-2], scale bytes 32..255
void fill_sk(uint8_t* p, size_t nsb, int code, std::mt19937& rng) {
    for (size_t i = 0; i < nsb * sbytes(code); ++i) p[i] = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> dd(1e-3f, 3e-2f);
    for (size_t i = 0; i < nsb; ++i) {
        const __half d = __float2half(dd(rng));
        std::memcpy(p + i * sbytes(code), &d, 2);
        for (int g = 0; g < 4; ++g) p[i * sbytes(code) + 2 + g] = static_cast<uint8_t>(32 + rng() % 224);
    }
}
// dequantised row r of an S_K matrix (K / 256 superblocks), the engine's definition (ling32_dev.cuh: q * D * u / 255, S4/5/6 q = v - half)
void deq_row(const uint8_t* W, int code, int K, int r, std::vector<double>& out) {
    const int nsb = K / 256, B = sbytes(code);
    out.assign(K, 0.0);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = W + (static_cast<size_t>(r) * nsb + sb) * B;
        __half h;
        std::memcpy(&h, blk, 2);
        const double D = __half2float(h);
        const uint8_t* pl = blk + 6;
        for (int i = 0; i < 256; ++i) {
            double q;
            if (code == 8) q = static_cast<int8_t>(pl[i]);
            else {
                uint32_t v = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15u);
                if (code == 5) v |= ((pl[128 + (i >> 3)] >> (i & 7)) & 1u) << 4;
                if (code == 6) v |= ((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3u) << 4;
                q = static_cast<double>(v) - (code == 4 ? 7.5 : code == 5 ? 15.5 : 31.5);
            }
            out[sb * 256 + i] = q * D * (blk[2 + i / 64] / 255.0);
        }
    }
}
std::vector<float> run_gemm(int v3, int mode, const uint8_t* dW, int code, int rows, int K, const float* dx, int N, bool acc, float* dout) {
    g_volta_v3 = v3;
    g_tc_mode = mode;
    CK(cudaMemset(dout, 0, size_t(N) * rows * 4));
    gemm_sk_tc(dW, code, rows, K, dx, N, dout, rows, false, 0);
    if (acc) gemm_sk_tc(dW, code, rows, K, dx, N, dout, rows, true, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> h(size_t(N) * rows);
    CK(cudaMemcpy(h.data(), dout, h.size() * 4, cudaMemcpyDeviceToHost));
    return h;
}
}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    g_volta_v3 = 1;
    const bool volta = volta_v3_active() != 0;   // on cc 7.0 the first call runs the BM2-6l fragment-map probe
    std::printf("ling32_v3_test: %s, cc %d.%d: %s\n", prop.name, prop.major, prop.minor, volta ? "V3 tile active (STRATA_L32_V3 path)" : "V3 tile not taken (not cc 7.0, or the fragment-map probe failed): checking that g_volta_v3 changes nothing");
    {   // BM2-6l: the probe's verdict.  A failed probe turns V3 off by itself (the comparisons below would then compare the default path with itself), so on cc 7.0 it is a FAIL here.
        const int ps = volta_v3_probe_state();
        std::printf("  BM2-6l WMMA fragment-map probe: %s\n", ps < 0 ? "not applicable (not cc 7.0)" : ps == 1 ? "ok" : ps == 2 ? "FAILED (V3 falls back to the default sm_70 path)" : "not run");
        if (prop.major == 7 && prop.minor == 0) check(ps == 1, "BM2-6l fragment-map probe passed on cc 7.0");
    }
    std::printf("  BM2-5l S4 LOP3 decode inside V3: %s (STRATA_L32_S4_LOP3)\n", s4_lop3_on() ? "on" : "off");
    std::mt19937 rng(20270102);
    std::normal_distribution<float> nd(0.f, 1.f);

    std::printf("[trunk GEMM gemm_sk_tc: V3 (chain) vs default bit for bit; V3 (modelled) vs float64]\n");
    struct Shape { int rows, K, N; };
    const Shape shapes[] = {{64, 256, 16}, {100, 512, 21}, {192, 1024, 64}, {130, 2560, 70}, {256, 768, 130}, {64, 4096, 200}};
    for (int code : {4, 5, 6, 8}) {
        for (const Shape& sh : shapes) {
            std::vector<uint8_t> W(size_t(sh.rows) * (sh.K / 256) * sbytes(code));
            fill_sk(W.data(), W.size() / sbytes(code), code, rng);
            std::vector<float> x(size_t(sh.N) * sh.K);
            float grp = 1.0f;
            for (size_t i = 0; i < x.size(); ++i) {   // each 64-group scaled by 10^-U(0, 6): real activations span decades
                if (i % 64 == 0) grp = std::pow(10.0f, -6.0f * std::uniform_real_distribution<float>(0.f, 1.f)(rng));
                x[i] = nd(rng) * grp;
            }
            uint8_t* dW;
            float *dx, *dout;
            CK(cudaMalloc(&dW, W.size()));
            CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dout, size_t(sh.N) * sh.rows * 4));
            const std::string tag = "S" + std::to_string(code) + "_K rows " + std::to_string(sh.rows) + " K " + std::to_string(sh.K) + " N " + std::to_string(sh.N);
            for (int mode : {0, 2}) {
                for (bool acc : {false, true}) {
                    const auto a = run_gemm(0, mode, dW, code, sh.rows, sh.K, dx, sh.N, acc, dout);
                    const auto b = run_gemm(2, mode, dW, code, sh.rows, sh.K, dx, sh.N, acc, dout);
                    size_t diff = 0;
                    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
                    check(diff == 0, tag + " tc_mode " + std::to_string(mode) + (acc ? " +acc" : "") + ": V3=2 == default (" + std::to_string(diff) + " differ)");
                    if (code == 4) {   // BM2-5l: the V3 tile with the old S4 decode (STRATA_L32_S4_LOP3=0) gives the same bits as with the LOP3 one
                        const int keep = g_s4_lop3;
                        g_s4_lop3 = 0;
                        const auto c = run_gemm(2, mode, dW, code, sh.rows, sh.K, dx, sh.N, acc, dout);
                        g_s4_lop3 = keep;
                        size_t d2 = 0;
                        for (size_t i = 0; i < b.size(); ++i) d2 += std::memcmp(&b[i], &c[i], 4) != 0;
                        check(d2 == 0, tag + " tc_mode " + std::to_string(mode) + (acc ? " +acc" : "") + ": V3=2 S4 LOP3 == old S4 decode (" + std::to_string(d2) + " differ)");
                    }
                }
            }
            {   // modelled mode 2 vs float64 (and the default path's error for comparison)
                const auto a = run_gemm(0, 2, dW, code, sh.rows, sh.K, dx, sh.N, false, dout);
                const auto m = run_gemm(1, 2, dW, code, sh.rows, sh.K, dx, sh.N, false, dout);
                double e0 = 0, e1 = 0;
                bool finite = true;
                std::vector<double> wr;
                for (int r = 0; r < sh.rows; ++r) {
                    deq_row(W.data(), code, sh.K, r, wr);
                    for (int t = 0; t < sh.N; ++t) {
                        double ref = 0, mag = 0;
                        for (int i = 0; i < sh.K; ++i) { const double p = wr[i] * x[size_t(t) * sh.K + i]; ref += p; mag += std::fabs(p); }
                        const float va = a[size_t(t) * sh.rows + r], vm = m[size_t(t) * sh.rows + r];
                        finite = finite && std::isfinite(vm);
                        e0 = std::fmax(e0, std::fabs(va - ref) / (mag + 1e-30));
                        e1 = std::fmax(e1, std::fabs(vm - ref) / (mag + 1e-30));
                    }
                }
                char b[160];
                std::snprintf(b, sizeof b, " tc_mode 2: V3=1 (modelled) err %.2e vs default (chain) %.2e (of sum|w x|)", e1, e0);
                check(finite && e1 <= 2.0 * e0 + 1e-7, tag + b);
            }
            cudaFree(dW); cudaFree(dx); cudaFree(dout);
        }
    }

    std::printf("[grouped experts moe_tc_gu / moe_tc_dn: V3 (chain) vs default bit for bit]\n");
    {
        const int D = 512, I = 256, E = 16, top_k = 4;
        const int gu_codes[4] = {4, 5, 6, 5}, dn_codes[4] = {5, 8, 4, 6};   // an S8 expert forces the two-class launch
        std::vector<size_t> off(E);
        std::vector<ExpertDesc> descs(E);
        size_t total = 0;
        for (int e = 0; e < E; ++e) {
            const int gc = gu_codes[e % 4], dc = dn_codes[e % 4];
            const size_t gu_b = size_t(2 * I) * (D / 256) * sbytes(gc), dn_b = size_t(D) * (I / 256) * sbytes(dc);
            descs[e] = ExpertDesc{total, gc, dc, int(2 * I + gu_b), int(2 * I + gu_b + dn_b)};
            total += (2 * I + gu_b + dn_b + 255) / 256 * 256;
        }
        std::vector<uint8_t> h(total);
        for (int e = 0; e < E; ++e) {
            uint8_t* sl = h.data() + descs[e].off;
            for (int i = 0; i < I; ++i) { const __half v = __float2half(1.0f + (rng() & 7) / 8.0f); std::memcpy(sl + 2 * i, &v, 2); }
            fill_sk(sl + 2 * I, size_t(2 * I) * (D / 256), descs[e].gu_code, rng);
            fill_sk(sl + descs[e].dn_off, size_t(D) * (I / 256), descs[e].dn_code, rng);
        }
        set_moe_max_code(8);
        uint8_t* dsec;
        ExpertDesc* dd;
        CK(cudaMalloc(&dsec, h.size()));
        CK(cudaMemcpy(dsec, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dd, E * sizeof(ExpertDesc)));
        CK(cudaMemcpy(dd, descs.data(), E * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
        for (int N : {24, 150}) {   // average pairs per expert 6 / 37.5: tile widths 16 / 32
            const int P = N * top_k;
            std::vector<int> idx(P);
            for (int t = 0; t < N; ++t) {
                std::vector<int> perm(E);
                for (int e = 0; e < E; ++e) perm[e] = e;
                for (int k = 0; k < top_k; ++k) { std::swap(perm[k], perm[k + rng() % (E - k)]); idx[t * top_k + k] = perm[k]; }
            }
            std::vector<float> x(size_t(N) * D), act(size_t(P) * I);
            for (auto& v : x) v = nd(rng);
            for (auto& v : act) v = nd(rng) * 0.1f;
            int* didx;
            float *dx, *dact, *gu, *ye;
            CK(cudaMalloc(&didx, P * 4));
            CK(cudaMemcpy(didx, idx.data(), P * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dx, x.size() * 4));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dact, act.size() * 4));
            CK(cudaMemcpy(dact, act.data(), act.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&gu, size_t(P) * 2 * I * 4));
            CK(cudaMalloc(&ye, size_t(P) * D * 4));
            MoeTcWork w;
            moe_tc_alloc(w, P, E);
            for (int mode : {0, 2}) {
                std::vector<float> g[3], y[3];
                for (int v : {0, 2, 3}) {   // 3: V3=2 with the old S4 decode (BM2-5l off)
                    g_volta_v3 = v == 3 ? 2 : v;
                    const int keep = g_s4_lop3;
                    if (v == 3) g_s4_lop3 = 0;
                    g_tc_mode = mode;
                    CK(cudaMemset(gu, 0, size_t(P) * 2 * I * 4));
                    CK(cudaMemset(ye, 0, size_t(P) * D * 4));
                    moe_tc_route(w, didx, P, 0);
                    moe_tc_gu(w, dsec, dd, 0, nullptr, P, top_k, D, I, dx, gu, 0);
                    moe_tc_dn(w, dsec, dd, 0, nullptr, P, top_k, D, I, dact, ye, 0);
                    CK(cudaDeviceSynchronize());
                    g_s4_lop3 = keep;
                    const int k = v == 0 ? 0 : v == 2 ? 1 : 2;
                    g[k].resize(size_t(P) * 2 * I);
                    y[k].resize(size_t(P) * D);
                    CK(cudaMemcpy(g[k].data(), gu, g[k].size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(y[k].data(), ye, y[k].size() * 4, cudaMemcpyDeviceToHost));
                }
                size_t dg = 0, dy = 0;
                for (size_t i = 0; i < g[0].size(); ++i) dg += std::memcmp(&g[0][i], &g[1][i], 4) != 0;
                for (size_t i = 0; i < y[0].size(); ++i) dy += std::memcmp(&y[0][i], &y[1][i], 4) != 0;
                check(dg == 0 && dy == 0, "moe N " + std::to_string(N) + " tc_mode " + std::to_string(mode) + ": V3=2 == default (gate/up " + std::to_string(dg) + ", down " + std::to_string(dy) + " differ)");
                size_t dg3 = 0, dy3 = 0;
                for (size_t i = 0; i < g[1].size(); ++i) dg3 += std::memcmp(&g[1][i], &g[2][i], 4) != 0;
                for (size_t i = 0; i < y[1].size(); ++i) dy3 += std::memcmp(&y[1][i], &y[2][i], 4) != 0;
                check(dg3 == 0 && dy3 == 0, "moe N " + std::to_string(N) + " tc_mode " + std::to_string(mode) + ": V3=2 S4 LOP3 == old S4 decode (gate/up " + std::to_string(dg3) + ", down " + std::to_string(dy3) + " differ)");
            }
            moe_tc_free(w);
            cudaFree(didx); cudaFree(dx); cudaFree(dact); cudaFree(gu); cudaFree(ye);
        }
        cudaFree(dsec);
        cudaFree(dd);
    }
    std::printf("[BM-R47 gemv_s8p1 (packed S8_K decode GEMV): NR = 2 / 4 rows per warp vs 1, bit for bit (any GPU); timing at the lm_head shape]\n");
    {
        for (const Shape& sh : {Shape{1001, 2560, 1}, Shape{157184, 2560, 1}, Shape{77, 256, 1}}) {
            std::vector<uint8_t> W(size_t(sh.rows) * (sh.K / 256) * sbytes(8));
            fill_sk(W.data(), W.size() / sbytes(8), 8, rng);
            std::vector<float> x(sh.K);
            for (auto& v : x) v = nd(rng);
            uint8_t* dW;
            int8_t* dq;
            float *dsc, *dx, *dout;
            CK(cudaMalloc(&dW, W.size()));
            CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dq, size_t(sh.rows) * sh.K));
            CK(cudaMalloc(&dsc, size_t(sh.rows) * (sh.K / 64) * 4));
            repack_s8(dW, sh.rows, sh.K, dq, dsc, 0);
            CK(cudaMalloc(&dx, sh.K * 4));
            CK(cudaMemcpy(dx, x.data(), sh.K * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dout, size_t(sh.rows) * 4));
            std::vector<float> res[3];
            double ms[3] = {0, 0, 0};
            const int nrs[3] = {1, 2, 4};
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            for (int k = 0; k < 3; ++k) {
                g_s8p1_nr = nrs[k];
                CK(cudaMemset(dout, 0, size_t(sh.rows) * 4));
                gemv_s8p1(dq, dsc, sh.rows, sh.K, dx, dout, false, 0);
                gemv_s8p1(dq, dsc, sh.rows, sh.K, dx, dout, true, 0);
                CK(cudaDeviceSynchronize());
                res[k].resize(sh.rows);
                CK(cudaMemcpy(res[k].data(), dout, size_t(sh.rows) * 4, cudaMemcpyDeviceToHost));
                cudaEventRecord(e0);
                for (int it = 0; it < 50; ++it) gemv_s8p1(dq, dsc, sh.rows, sh.K, dx, dout, false, 0);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float t = 0;
                cudaEventElapsedTime(&t, e0, e1);
                ms[k] = t / 50.0;
            }
            for (int k = 1; k < 3; ++k) {
                size_t diff = 0;
                for (int r = 0; r < sh.rows; ++r) diff += std::memcmp(&res[0][r], &res[k][r], 4) != 0;
                char b[200];
                std::snprintf(b, sizeof b, "gemv_s8p1 rows %d K %d: NR=%d == NR=1 (%zu differ); %.4f ms vs %.4f ms per call", sh.rows, sh.K, nrs[k], diff, ms[k], ms[0]);
                check(diff == 0, b);
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaFree(dW); cudaFree(dq); cudaFree(dsc); cudaFree(dx); cudaFree(dout);
        }
        g_s8p1_nr = 1;
    }
    if (volta) {   // BM2-6l fallback: a failed probe (forced through the test hook) must switch V3 off, once, with the log line
        std::printf("[BM2-6l: forced probe failure -> the default sm_70 path]\n");
        g_volta_v3_probe_fail = 1;
        volta_v3_probe_reset();
        g_volta_v3 = 1;
        const int a = volta_v3_active();
        const int b = volta_v3_active();
        check(a == 0 && b == 0 && volta_v3_probe_state() == 2, "a failed probe turns V3 off (volta_v3_active() == 0, state 2)");
        g_volta_v3_probe_fail = 0;
        volta_v3_probe_reset();
        check(volta_v3_active() == 1 && volta_v3_probe_state() == 1, "a passing probe after the reset turns it back on");
    }
    g_volta_v3 = 0;
    g_tc_mode = 0;
    std::printf(g_fail ? "ling32_v3_test: %d FAILED\n" : "ling32_v3_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
