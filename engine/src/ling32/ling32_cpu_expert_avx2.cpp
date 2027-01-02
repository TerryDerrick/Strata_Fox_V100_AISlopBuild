// src/ling32/ling32_cpu_expert_avx2.cpp - the AVX2 + FMA + F16C kernels of ling32_cpu_expert.cpp (see ling32_cpu_expert.hpp), in their own file since BM-V1b.
//
// Why a separate file: the file-level instruction-set flag.  GCC / Clang got -mavx2 -mfma -mf16c on the whole of ling32_cpu_expert.cpp; MSVC got nothing (CMakeLists skipped the
// flags for MSVC), and MSVC never defines __FMA__ (not even under /arch:AVX2), so the `#if defined(__AVX2__) && defined(__FMA__)` guard was false and the Windows build ran the
// scalar fmaf loop: `--cpu-coexec` on Windows was several times slower than on Linux for no reason.  This file is compiled with /arch:AVX2 (MSVC; it defines __AVX2__ only, but the
// FMA and F16C intrinsics are usable without a flag and every AVX2 CPU has both) or -mavx2 -mfma -mf16c (GCC / Clang).  The baseline file is compiled WITHOUT a wide flag on MSVC
// and calls in here only after a CPUID + XGETBV check (sk_cpu_has_avx2), so a CPU without AVX2 runs the scalar kernel instead of faulting.
//
// Bit-identical to the scalar kernel (and so to the GPU): every output lane is the same fma chain in the same order: s = fma(q_j, x_j, s) for j = 0..7, then acc = fma(eff, s, acc)
// with eff = D * (scale / 255) rounded once as a float product; the 32 lane sums are added by the same scalar butterfly.  Contraction must stay OFF so the compiler cannot fuse
// D * (scale / 255) or the butterfly adds into anything else: MSVC 19.44 /fp:precise (the default) does not contract (only /fp:contract or /fp:fast do; checked: no vfmadd in
// a*b+c under /arch:AVX2, 11 under /arch:AVX2 /fp:contract), and GCC / Clang get -ffp-contract=off (CMakeLists).
#include "ling32_cpu_expert.hpp"

#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define LING32_CPU_AVX2 1
#endif

namespace strata::ling32 {

#if LING32_CPU_AVX2

namespace {

#include "ling32_cpu_expert_sk.inc"

// the first AVX2 kernel (STRATA_L32_CPU_KERNEL=ref): scalar unpack into qT, then the fma chains with the 32 lanes as 4 x 8 SIMD lanes
template <int CODE>
void rows_ref(const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out) {
    constexpr int kBytes = cpu_sk_bytes(CODE);
    alignas(32) float qT[256];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowp = W + static_cast<size_t>(r) * nsb * kBytes;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            unpack_q<CODE>(blk + 6, qT);
            const float* x = xT + static_cast<size_t>(sb) * 256;
            __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int j = 0; j < 8; ++j)
                for (int v = 0; v < 4; ++v) s[v] = _mm256_fmadd_ps(_mm256_load_ps(qT + j * 32 + v * 8), _mm256_loadu_ps(x + j * 32 + v * 8), s[v]);
            for (int v = 0; v < 4; ++v) {
                const float eff = D * (static_cast<float>(blk[2 + v]) / 255.0f);
                acc[v] = _mm256_fmadd_ps(_mm256_set1_ps(eff), s[v], acc[v]);
            }
        }
        alignas(32) float lane[32];
        for (int v = 0; v < 4; ++v) _mm256_store_ps(lane + v * 8, acc[v]);
        for (int o = 16; o >= 1; o >>= 1)
            for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
        out[r] = lane[0];
    }
}

// The same arithmetic as rows_ref (same q values, same fma order, same accumulation), but the 256 weights of a superblock are unpacked with vector shifts instead of 256 scalar
// steps: lane l of a superblock owns 8 consecutive weights, which sit in one 32-bit word (code 4: nibble j of dword l; code 5: the same plus bit j of byte l of the second plane;
// code 6: the same plus 2 bits j of word16 l), so q_j for 8 lanes is (word >> 4j) & 15 [| (hi >> j) & 1 << 4].  Integer -> float conversion and the - kHalf are exact, so the result is bit-identical.
template <int CODE>
void rows_fast(const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out) {
    constexpr int kBytes = cpu_sk_bytes(CODE);
    constexpr float kHalf = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : 31.5f;
    const __m256 vhalf = _mm256_set1_ps(kHalf);
    const __m256i m15 = _mm256_set1_epi32(15);
    const __m256i m1 = _mm256_set1_epi32(1);
    const __m256i m3 = _mm256_set1_epi32(3);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowp = W + static_cast<size_t>(r) * nsb * kBytes;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * kBytes), _MM_HINT_T0);
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk[0] | (blk[1] << 8))));   // F16C (MSVC has no _cvtsh_ss); exact, like half_to_float
            const uint8_t* pl = blk + 6;
            const float* x = xT + static_cast<size_t>(sb) * 256;
            __m256i d[4], h[4];
            for (int v = 0; v < 4; ++v) {
                d[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + v * 32));
                if (CODE == 5) h[v] = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 128 + v * 8)));
                if (CODE == 6) h[v] = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128 + v * 16)));
            }
            __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
#define L32_STEP(J)                                                                                              \
    for (int v = 0; v < 4; ++v) {                                                                                \
        __m256i qi = _mm256_and_si256(_mm256_srli_epi32(d[v], 4 * (J)), m15);                                   \
        if (CODE == 5) qi = _mm256_or_si256(qi, _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h[v], (J)), m1), 4));          \
        if (CODE == 6) qi = _mm256_or_si256(qi, _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h[v], 2 * (J)), m3), 4));      \
        const __m256 q = _mm256_sub_ps(_mm256_cvtepi32_ps(qi), vhalf);                                           \
        s[v] = _mm256_fmadd_ps(q, _mm256_loadu_ps(x + (J) * 32 + v * 8), s[v]);                                  \
    }
            L32_STEP(0) L32_STEP(1) L32_STEP(2) L32_STEP(3) L32_STEP(4) L32_STEP(5) L32_STEP(6) L32_STEP(7)
#undef L32_STEP
            for (int v = 0; v < 4; ++v) {
                const float eff = D * (static_cast<float>(blk[2 + v]) / 255.0f);
                acc[v] = _mm256_fmadd_ps(_mm256_set1_ps(eff), s[v], acc[v]);
            }
        }
        alignas(32) float lane[32];
        for (int v = 0; v < 4; ++v) _mm256_store_ps(lane + v * 8, acc[v]);
        for (int o = 16; o >= 1; o >>= 1)
            for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
        out[r] = lane[0];
    }
}

}  // namespace

bool sk_rows_avx2_compiled() { return true; }

bool sk_rows_avx2(const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out, bool fast) {
    if (fast) {
        switch (code) {   // code 8 has no vector unpack: the ref kernel below
        case 4: rows_fast<4>(W, nsb, r0, r1, xT, out); return true;
        case 5: rows_fast<5>(W, nsb, r0, r1, xT, out); return true;
        case 6: rows_fast<6>(W, nsb, r0, r1, xT, out); return true;
        default: break;
        }
    }
    switch (code) {
    case 4: rows_ref<4>(W, nsb, r0, r1, xT, out); break;
    case 5: rows_ref<5>(W, nsb, r0, r1, xT, out); break;
    case 6: rows_ref<6>(W, nsb, r0, r1, xT, out); break;
    default: rows_ref<8>(W, nsb, r0, r1, xT, out); break;
    }
    return true;
}

#else

bool sk_rows_avx2_compiled() { return false; }
bool sk_rows_avx2(const uint8_t*, int, int, int, int, const float*, float*, bool) { return false; }

#endif

}  // namespace strata::ling32
