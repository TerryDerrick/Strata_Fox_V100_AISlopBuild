// tests/ling32/ling32_bm2_test.cu - batch 2 (docs/v100-bigmodels/batch2-ling32.md): the bit-identity checks of the BM2 items that need no model file.
//   ling32_bm2_test            (any CUDA device; the numbers are printed so the V100 run can be compared with others)
//
//   BM2-5l  the LOP3 S4_K decode (ling32_dev.cuh decode8_s4_lop3, used by the BM-V3 tile) against load_w8<4> + decode8_int<4>: every one of the 2^32 payload words, i.e. every
//           byte value in every byte position with every neighbour, must give the same 8 fp16 bit patterns.
#include "ling32_kernels.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace strata::ling32;
using namespace strata::ling32::gpu;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("ling32_bm2_test: %s, cc %d.%d\n", prop.name, prop.major, prop.minor);

    std::printf("[BM2-5l: S4_K LOP3 decode vs the default decode, all 2^32 payload words]\n");
    {
        const auto t0 = std::chrono::steady_clock::now();
        unsigned first = 0;
        const long long bad = s4_lop3_selfcheck(0, &first);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char b[200];
        if (bad > 0) std::snprintf(b, sizeof b, "decode8_s4_lop3 == decode8_int<4>(load_w8<4>) for every word: %lld differ, first 0x%08x (%.0f ms)", bad, first, ms);
        else std::snprintf(b, sizeof b, "decode8_s4_lop3 == decode8_int<4>(load_w8<4>) for every word: %lld differ (%.0f ms)", bad, ms);   // -1: launch error
        check(bad == 0, b);
    }

    std::printf(g_fail ? "ling32_bm2_test: %d FAILED\n" : "ling32_bm2_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
