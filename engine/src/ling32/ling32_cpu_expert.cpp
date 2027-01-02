// src/ling32/ling32_cpu_expert.cpp - see ling32_cpu_expert.hpp
//
// This file is the baseline half: the scalar fmaf kernel (every CPU), the activation transpose, the CPUID + XGETBV check and the dispatch.  The AVX2 kernels live in
// ling32_cpu_expert_avx2.cpp, the only file compiled with a wide instruction-set flag (BM-V1b: MSVC builds used to run the scalar loop always; see the top of that file).
#include "ling32_cpu_expert.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#include <immintrin.h>   // _xgetbv
#endif

namespace strata::ling32 {

namespace {

#include "ling32_cpu_expert_sk.inc"

// the scalar kernel: the 32 lanes one after another, the fma chains with std::fmaf (correctly rounded on every compiler and CPU, with or without FMA hardware), so the result is
// the AVX2 kernels' bit for bit (ling32_cpu_expert_simd_test checks the three against each other on the host, ling32_cpu_expert_test against the GPU)
template <int CODE>
void rows_scalar(const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out) {
    constexpr int kBytes = cpu_sk_bytes(CODE);
    alignas(32) float qT[256];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowp = W + static_cast<size_t>(r) * nsb * kBytes;
        float lane[32] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            unpack_q<CODE>(blk + 6, qT);
            const float* x = xT + static_cast<size_t>(sb) * 256;
            for (int l = 0; l < 32; ++l) {
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) s = std::fmaf(qT[j * 32 + l], x[j * 32 + l], s);
                const float eff = D * (static_cast<float>(blk[2 + (l >> 3)]) / 255.0f);
                lane[l] = std::fmaf(eff, s, lane[l]);
            }
        }
        for (int o = 16; o >= 1; o >>= 1)
            for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
        out[r] = lane[0];
    }
}

void rows_scalar_code(const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out) {
    switch (code) {
    case 4: rows_scalar<4>(W, nsb, r0, r1, xT, out); break;
    case 5: rows_scalar<5>(W, nsb, r0, r1, xT, out); break;
    case 6: rows_scalar<6>(W, nsb, r0, r1, xT, out); break;
    default: rows_scalar<8>(W, nsb, r0, r1, xT, out); break;
    }
}

// AVX2 + FMA + F16C in the CPU and YMM state enabled by the OS (XCR0 bits 1 and 2); the same checks as glimmer's detect_x86_simd.  Plain cpuid / xgetbv, no wide instruction,
// so it is safe to run on any x86-64.
bool cpu_has_avx2_fma_f16c() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4] = {0, 0, 0, 0};
    __cpuidex(r, 0, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    const unsigned c1 = static_cast<unsigned>(r[2]);
    if (!(c1 & (1u << 27)) || !(c1 & (1u << 28)) || !(c1 & (1u << 12)) || !(c1 & (1u << 29))) return false;   // OSXSAVE, AVX, FMA, F16C
    if ((_xgetbv(0) & 0x6u) != 0x6u) return false;
    __cpuidex(r, 7, 0);
    return (static_cast<unsigned>(r[1]) & (1u << 5)) != 0;   // AVX2
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    auto cpuid = [](unsigned leaf, unsigned sub, unsigned o[4]) {
        __asm__ __volatile__("cpuid" : "=a"(o[0]), "=b"(o[1]), "=c"(o[2]), "=d"(o[3]) : "a"(leaf), "c"(sub));
    };
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7) return false;
    cpuid(1, 0, r);
    if (!(r[2] & (1u << 27)) || !(r[2] & (1u << 28)) || !(r[2] & (1u << 12)) || !(r[2] & (1u << 29))) return false;
    unsigned lo = 0, hi = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));   // xgetbv without -mxsave
    if ((lo & 0x6u) != 0x6u) return false;
    cpuid(7, 0, r);
    return (r[1] & (1u << 5)) != 0;
#else
    return false;
#endif
}

}  // namespace

bool sk_cpu_has_avx2() {
    static const bool ok = sk_rows_avx2_compiled() && cpu_has_avx2_fma_f16c();
    return ok;
}

void sk_transpose_x(const float* x, int K, float* xT) {
    for (int sb = 0; sb < K / 256; ++sb)
        for (int lane = 0; lane < 32; ++lane)
            for (int j = 0; j < 8; ++j) xT[sb * 256 + j * 32 + lane] = x[sb * 256 + lane * 8 + j];
}

bool sk_rows_kernel(CpuSkKernel k, const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out) {
    if (k == CpuSkKernel::Auto) k = sk_cpu_has_avx2() ? CpuSkKernel::Avx2Fast : CpuSkKernel::Scalar;
    if (k == CpuSkKernel::Scalar) {
        rows_scalar_code(W, code, nsb, r0, r1, xT, out);
        return true;
    }
    if (!sk_cpu_has_avx2()) return false;
    return sk_rows_avx2(W, code, nsb, r0, r1, xT, out, k == CpuSkKernel::Avx2Fast);
}

void sk_rows_exact(const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out) {
    // STRATA_L32_CPU_KERNEL: unset = the fastest kernel the CPU runs (AVX2 vector unpack, else scalar); =ref: the first AVX2 kernel (scalar unpack), for A/B runs; =scalar: the plain
    // fmaf loop (what every MSVC build ran before BM-V1b).  All three are bit-identical; the switch only moves time.
    static const CpuSkKernel kind = [] {
        const char* e = std::getenv("STRATA_L32_CPU_KERNEL");
        if (e && std::strcmp(e, "ref") == 0) return sk_cpu_has_avx2() ? CpuSkKernel::Avx2Ref : CpuSkKernel::Scalar;
        if (e && std::strcmp(e, "scalar") == 0) return CpuSkKernel::Scalar;
        return CpuSkKernel::Auto;
    }();
    sk_rows_kernel(kind, W, code, nsb, r0, r1, xT, out);
}

}  // namespace strata::ling32
