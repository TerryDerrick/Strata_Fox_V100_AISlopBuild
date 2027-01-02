// ling32_cpu_expert_simd_test (BM-V1b): the three CPU expert kernels of ling32_cpu_expert.cpp (scalar fmaf loop, AVX2 with scalar unpack, AVX2 with vector unpack) against
// each other, bit for bit, on the host: no GPU needed.  ling32_cpu_expert_test (CUDA) ties the kernels to the GPU's gemv_sk; this one proves the Windows build's new AVX2 path
// (/arch:AVX2, CPUID dispatch) returns exactly what the scalar loop every MSVC build ran before returned.  When the CPU or the build lacks AVX2 it checks the scalar kernel
// alone and says so (exit 0).
//
// usage: ling32_cpu_expert_simd_test            (ctest entry)
//        ling32_cpu_expert_simd_test bench      (single-thread ms per slab for each kernel)
#include "ling32_cpu_expert.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ling32;

namespace {

// float -> IEEE half bits (round to nearest even), enough for the scale field of a superblock
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {   // subnormal half
        if (exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

}  // namespace

// `bench`: one thread, a routed expert's gate-sized slab (rows x K = 512 x 4096, code 4 / 6 / 8) through each kernel, ms per slab (best of 5)
namespace {
int bench() {
    const int rows = 512, K = 4096, nsb = K / 256;
    for (int code : {4, 6, 8}) {
        std::mt19937 rng(7u + code);
        std::vector<uint8_t> W(static_cast<size_t>(rows) * nsb * cpu_sk_bytes(code));
        for (auto& b : W) b = static_cast<uint8_t>(rng() & 0xFF);
        for (size_t i = 0; i < W.size(); i += cpu_sk_bytes(code)) { W[i] = 0x00; W[i + 1] = 0x2C; }   // D = 1/16
        std::vector<float> x(K), xT(K), out(rows);
        for (auto& v : x) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) * 1e-3f;
        sk_transpose_x(x.data(), K, xT.data());
        const struct { const char* name; CpuSkKernel k; } ks[] = {{"scalar", CpuSkKernel::Scalar}, {"avx2-ref", CpuSkKernel::Avx2Ref}, {"avx2-fast", CpuSkKernel::Avx2Fast}};
        for (const auto& kk : ks) {
            double best = 1e30;
            bool ran = true;
            for (int rep = 0; rep < 5 && ran; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                ran = sk_rows_kernel(kk.k, W.data(), code, nsb, 0, rows, xT.data(), out.data());
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            if (ran) std::printf("bench code %d %-9s %8.3f ms per %dx%d slab\n", code, kk.name, best, rows, K);
            else std::printf("bench code %d %-9s (not available)\n", code, kk.name);
        }
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) return bench();
    const bool avx2 = sk_cpu_has_avx2();
    std::printf("ling32_cpu_expert_simd_test: AVX2 kernels %s\n", avx2 ? "available (scalar vs avx2-ref vs avx2-fast)" : "NOT available on this CPU / build (scalar only)");
    int fails = 0, total = 0;
    for (int code : {4, 5, 6, 8}) {
        for (int seed = 1; seed <= 12; ++seed) {
            std::mt19937 rng(static_cast<unsigned>(code * 1000 + seed));
            const int rows = 37 + 9 * seed, nsb = 1 + (seed % 7);
            const int K = nsb * 256, kb = cpu_sk_bytes(code);
            std::vector<uint8_t> W(static_cast<size_t>(rows) * nsb * kb);
            for (auto& b : W) b = static_cast<uint8_t>(rng() & 0xFF);
            // scales: the normal range, plus half subnormals and large values (the subnormal branch of half_to_float vs _cvtsh_ss; finite only, NaN payloads are not compared)
            std::uniform_real_distribution<float> dd(0.001f, 0.3f), xx(-4.0f, 4.0f), big(100.0f, 60000.0f);
            for (int r = 0; r < rows; ++r)
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = W.data() + (static_cast<size_t>(r) * nsb + sb) * kb;
                    const unsigned pick = rng() % 8;
                    float d = dd(rng);
                    if (pick == 0) d = static_cast<float>(1 + rng() % 1023) * (1.0f / 16777216.0f);   // exact half subnormals
                    else if (pick == 1) d = big(rng);
                    if (rng() & 1) d = -d;
                    const uint16_t h = f2h(d);
                    blk[0] = static_cast<uint8_t>(h & 0xFF);
                    blk[1] = static_cast<uint8_t>(h >> 8);
                }
            std::vector<float> x(K);
            for (auto& v : x) v = xx(rng);
            if (seed % 5 == 0)   // some exact zeros and tiny values in the activation
                for (int i = 0; i < K; i += 7) x[i] = (i % 14) ? 0.0f : 1e-30f;
            std::vector<float> xT(K), ref(rows), o1(rows, -1.0f), o2(rows, -1.0f), o3(rows, -1.0f);
            sk_transpose_x(x.data(), K, xT.data());
            sk_rows_kernel(CpuSkKernel::Scalar, W.data(), code, nsb, 0, rows, xT.data(), ref.data());
            // sub-ranges too (the co-exec pool splits rows between threads)
            const int mid = rows / 3;
            sk_rows_exact(W.data(), code, nsb, 0, mid, xT.data(), o1.data());
            sk_rows_exact(W.data(), code, nsb, mid, rows, xT.data(), o1.data());
            struct V { const char* name; CpuSkKernel k; std::vector<float>* out; } vs[] = {
                {"auto", CpuSkKernel::Auto, &o1}, {"avx2-ref", CpuSkKernel::Avx2Ref, &o2}, {"avx2-fast", CpuSkKernel::Avx2Fast, &o3}};
            if (avx2) {
                sk_rows_kernel(CpuSkKernel::Avx2Ref, W.data(), code, nsb, 0, rows, xT.data(), o2.data());
                sk_rows_kernel(CpuSkKernel::Avx2Fast, W.data(), code, nsb, 0, rows, xT.data(), o3.data());
            } else if (sk_rows_kernel(CpuSkKernel::Avx2Fast, W.data(), code, nsb, 0, rows, xT.data(), o3.data())) {
                std::printf("FAIL: an AVX2 kernel ran although sk_cpu_has_avx2() is false\n");
                ++fails;
            }
            for (const V& v : vs) {
                if (!avx2 && v.k != CpuSkKernel::Auto) continue;
                ++total;
                int diff = 0;
                for (int r = 0; r < rows; ++r)
                    if (std::memcmp(&ref[r], &(*v.out)[r], 4) != 0) {
                        if (diff < 3) std::printf("  code %d seed %d %s row %d: scalar %.9g (0x%08x) vs %.9g\n", code, seed, v.name, r, ref[r], [&] { uint32_t u; std::memcpy(&u, &ref[r], 4); return u; }(), (*v.out)[r]);
                        ++diff;
                    }
                if (diff) {
                    ++fails;
                    std::printf("code %d seed %d %s: %d of %d rows differ from the scalar kernel\n", code, seed, v.name, diff, rows);
                }
            }
        }
    }
    std::printf(fails ? "ling32_cpu_expert_simd_test: %d of %d comparisons FAILED\n" : "ling32_cpu_expert_simd_test: all %d comparisons bit-identical\n", fails ? fails : total, total);
    return fails ? 1 : 0;
}
