// engine/tests/dsv41/ds4_mx_tier_test.cpp - BM-V1d: the MXFP4 CPU lane (ds4_gguf_cpu.cpp) on this build and CPU: every vector tier the
// CPU runs gives the scalar tier's bits (ds4_mx_kern.inc: one summation order for every tier), and the tier the engine picks.  MSVC
// defines no __FMA__ / __AVX512VNNI__ and the file gets no /arch flag: its tiers are chosen at run time by CPUID and their
// intrinsics compile without /arch, so a Windows build still runs AVX2 / AVX-512 here - this test shows which, on the box.
#include "ds4_gguf_cpu.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
using namespace strata::ds4::gguf;
int main() {
    const int K = 7168, R = 96, N = 4;
    const size_t rb = (size_t) K / 32 * 17;
    std::vector<uint8_t> w(rb * R);
    unsigned s = 12345;
    for (auto& b : w) { s = s * 1664525u + 1013904223u; b = (uint8_t) (s >> 24); }
    for (size_t b = 0; b < w.size() / 17; ++b) w[b * 17] = (uint8_t) (115 + b % 12);
    std::vector<uint8_t> act(mx_act_bytes(K) * N);
    std::vector<float> x(K);
    const void* ap[N];
    for (int i = 0; i < N; ++i) {
        for (auto& v : x) { s = s * 1664525u + 1013904223u; v = (float) ((int) (s >> 16) - 32768) / 4096.0f; }
        mx_quant_blocks_scalar(x.data(), 0, K / 32, act.data() + i * mx_act_bytes(K), K);
        ap[i] = act.data() + i * mx_act_bytes(K);
    }
    std::vector<float> ref(R * N), got(R * N);
    float* rp[N]; float* gp[N];
    for (int i = 0; i < N; ++i) { rp[i] = ref.data() + i * R; gp[i] = got.data() + i * R; }
    mx_rows_tier(kMxScalar, w.data(), rb, K, 0, R, ap, N, rp, 0);
    int bad = 0;
    for (int t = 1; t < kMxTiers; ++t) {
        if (!mx_tier_ok(t)) { std::printf("tier %s: not on this CPU\n", mx_tier_name(t)); continue; }
        mx_rows_tier(t, w.data(), rb, K, 0, R, ap, N, gp, 0);
        const bool same = std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0;
        bad += !same;
        std::printf("tier %s: %s the scalar tier's bits\n", mx_tier_name(t), same ? "same as" : "DIFFERS from");
    }
    std::printf("picked: %s (%s)\n", mx_tier_name(mx_tier()), mx_tier_report());
    std::printf(bad ? "ds4_mx_tier_test: FAILED (%d tiers differ)\n" : "ds4_mx_tier_test: ALL PASS\n", bad);
    return bad;
}
