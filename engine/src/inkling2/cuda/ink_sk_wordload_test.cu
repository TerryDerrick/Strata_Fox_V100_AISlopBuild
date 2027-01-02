// engine/src/inkling2/cuda/ink_sk_wordload_test.cu - BM-R60: the aligned word loads of the S_K decode experts (STRATA_INK_SK_WORD_LOADS=1) against
// the shipped 16-bit loads, bit for bit, plus an A/B timing of the real decode kernels (k_ink_moe_gu_sk_fmt / k_ink_moe_dn_sk_fmt, MAX_M 1 and 4).
//
//   part 1: sk_unpack64_g_to_u32_wl<FMT> == sk_unpack64_g_to_u32<FMT> for every group g of many superblocks at both 2-byte alignments (S2..S8_K)
//   part 2: one synthetic expert (random codes, finite scales), gate/up and down kernels with WL = false and WL = true: h_f32 / y_pair byte-identical,
//           then the time of each (the expert body is 2.5..9 MiB, so the L2 of a V100 (6 MiB) does not hold the larger formats: close to decode)
// No model file. Exit 0 = all identical, 1 = a mismatch, 77 = no CUDA device.
//
// Build (from the repo root, MSVC x64 prompt, CUDA 12.8):
//   nvcc -std=c++20 -O2 --expt-relaxed-constexpr -arch=sm_70 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -DWIN32_LEAN_AND_MEAN
//        -Iengine/src/inkling2/cuda -Iengine/src/inkling2 -Iengine/include engine/src/inkling2/cuda/ink_sk_wordload_test.cu -o ink_sk_wordload_test.exe
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "ink_cuda.cuh"
#include "ink_kernels.cuh"
#include "ink_moe_cuda.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink;

#define TCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <int FMT>
__global__ void k_unpack_ab(const uint8_t* buf, int nsb, int base_off, uint32_t* out_a, uint32_t* out_b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nsb * 4) return;
    const int sb = i >> 2, g = i & 3;
    const uint8_t* pl = buf + base_off + (size_t)sb * ink_sb_bytes(FMT) + 6;
    uint32_t wa[16], wb[16];
    sk_unpack64_g_to_u32<FMT>(pl, g, wa);
    sk_unpack64_g_to_u32_wl<FMT>(pl, g, wb);
#pragma unroll
    for (int k = 0; k < 16; ++k) { out_a[(size_t)i * 16 + k] = wa[k]; out_b[(size_t)i * 16 + k] = wb[k]; }
}

template <int FMT>
static int part1(std::mt19937& rng) {
    const int nsb = 4096;
    int bad = 0;
    for (int base_off : {0, 2}) {   // superblocks alternate 4-byte alignment anyway (4k+2 bytes each); the base shifts the pattern
        std::vector<uint8_t> h((size_t)nsb * ink_sb_bytes(FMT) + 64);
        for (auto& b : h) b = (uint8_t)(rng() & 0xFF);
        uint8_t* d = nullptr;
        uint32_t *da = nullptr, *db = nullptr;
        TCK(cudaMalloc(&d, h.size()));
        TCK(cudaMalloc(&da, (size_t)nsb * 64 * 4));
        TCK(cudaMalloc(&db, (size_t)nsb * 64 * 4));
        TCK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
        k_unpack_ab<FMT><<<(nsb * 4 + 127) / 128, 128>>>(d, nsb, base_off, da, db);
        TCK(cudaDeviceSynchronize());
        std::vector<uint32_t> a((size_t)nsb * 64), b((size_t)nsb * 64);
        TCK(cudaMemcpy(a.data(), da, a.size() * 4, cudaMemcpyDeviceToHost));
        TCK(cudaMemcpy(b.data(), db, b.size() * 4, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
        std::printf("  part1 fmt=%d base+%d: %zu groups, %zu differing words  %s\n", FMT, base_off, (size_t)nsb * 4, diff, diff ? "FAIL" : "PASS");
        bad += diff != 0;
        cudaFree(d); cudaFree(da); cudaFree(db);
    }
    return bad;
}

template <int FMT, int MAX_M, bool WL>
static float run_gu(const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb, const InkQ8_1_G64* x, float* h, int reps) {
    dim3 grid(kInkInter / 32, 1);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    k_ink_moe_gu_sk_fmt<FMT, MAX_M, WL><<<grid, 128>>>(s4, ex, tb, x, h);
    cudaEventRecord(a);
    for (int r = 0; r < reps; ++r) k_ink_moe_gu_sk_fmt<FMT, MAX_M, WL><<<grid, 128>>>(s4, ex, tb, x, h);
    cudaEventRecord(b);
    TCK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1000.0f / reps;
}
template <int FMT, int MAX_M, bool WL>
static float run_dn(const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb, const InkQ8_1_G64* hq, const float* tw, float* y, int reps) {
    dim3 grid(kInkInter / 32, 1);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    k_ink_moe_dn_sk_fmt<FMT, MAX_M, WL><<<grid, 128>>>(s4, ex, tb, hq, tw, y);
    cudaEventRecord(a);
    for (int r = 0; r < reps; ++r) k_ink_moe_dn_sk_fmt<FMT, MAX_M, WL><<<grid, 128>>>(s4, ex, tb, hq, tw, y);
    cudaEventRecord(b);
    TCK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1000.0f / reps;
}

template <int FMT, int MAX_M>
static int part2(std::mt19937& rng, int reps) {
    constexpr int SB = ink_sb_bytes(FMT);
    const int M = MAX_M;                                        // tokens routed to the one expert
    const size_t row_b = (size_t)(kInkHidden / 256) * SB;       // a gate or up row (9 superblocks)
    const size_t gu_bytes = (size_t)2 * kInkInter * row_b;
    const size_t dn_off = (size_t)kInkInter * 2 + gu_bytes;     // inv scales, gate/up rows, then the down pairs
    const size_t body = dn_off + (size_t)(kInkHidden / 2) * 9 * SB + 64;
    std::vector<uint8_t> hb(body);
    for (auto& b : hb) b = (uint8_t)(rng() & 0xFF);
    for (int f = 0; f < kInkInter; ++f) { hb[2 * f] = 0x00; hb[2 * f + 1] = 0x3C; }   // the per-feature inverse scale: fp16 1.0
    auto fix_sb = [&](size_t off) { hb[off] = 0x00; hb[off + 1] = 0x2C; };            // each superblock's fp16 scale: 0.0625 (finite)
    for (size_t r = 0; r < (size_t)2 * kInkInter; ++r) for (int s = 0; s < 9; ++s) fix_sb((size_t)kInkInter * 2 + r * row_b + (size_t)s * SB);
    for (size_t r = 0; r < (size_t)kInkHidden / 2; ++r) for (int s = 0; s < 9; ++s) fix_sb(dn_off + r * 9 * SB + (size_t)s * SB);
    std::vector<InkQ8_1_G64> hx((size_t)M * (kInkHidden / 64)), hh((size_t)M * (kInkInter / 64));
    auto fill_q = [&](std::vector<InkQ8_1_G64>& v) {
        for (auto& q : v) {
            int sum = 0;
            for (int i = 0; i < 64; ++i) { q.qs[i] = (int8_t)((int)(rng() % 255) - 127); sum += q.qs[i]; }
            q.d = 0.01f + (float)(rng() % 1000) * 1e-5f;
            q.s = q.d * (float)sum;
        }
    };
    fill_q(hx);
    fill_q(hh);
    InkExpertDev ed{};
    ed.body_off = 0; ed.dn_off = (uint32_t)dn_off; ed.gu_code = (uint8_t)FMT; ed.dn_code = (uint8_t)FMT; ed.tier = 0;
    std::vector<int32_t> cnt(128, 0), off(129, 0), active(128, 0), pairs(M), tok(M);
    cnt[0] = M;
    for (int e = 1; e < 129; ++e) off[e] = M;
    for (int i = 0; i < M; ++i) { pairs[i] = i * 8; tok[i] = i; }
    int32_t nact = 1;
    uint8_t* d_s4; InkExpertDev* d_ex; InkQ8_1_G64 *d_x, *d_h; float *d_hf, *d_tw, *d_y;
    int32_t *d_cnt, *d_off, *d_act, *d_nact, *d_pairs, *d_tok;
    TCK(cudaMalloc(&d_s4, body)); TCK(cudaMemcpy(d_s4, hb.data(), body, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_ex, sizeof(ed) * 128)); TCK(cudaMemcpy(d_ex, &ed, sizeof(ed), cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_x, hx.size() * sizeof(InkQ8_1_G64))); TCK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(InkQ8_1_G64), cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_h, hh.size() * sizeof(InkQ8_1_G64))); TCK(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(InkQ8_1_G64), cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_hf, (size_t)M * kInkInter * 4));
    TCK(cudaMalloc(&d_y, (size_t)M * 8 * kInkHidden * 4));
    std::vector<float> tw((size_t)M * 8, 0.125f);
    TCK(cudaMalloc(&d_tw, tw.size() * 4)); TCK(cudaMemcpy(d_tw, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_cnt, 128 * 4)); TCK(cudaMemcpy(d_cnt, cnt.data(), 128 * 4, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_off, 129 * 4)); TCK(cudaMemcpy(d_off, off.data(), 129 * 4, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_act, 128 * 4)); TCK(cudaMemcpy(d_act, active.data(), 128 * 4, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_nact, 4)); TCK(cudaMemcpy(d_nact, &nact, 4, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_pairs, M * 4)); TCK(cudaMemcpy(d_pairs, pairs.data(), M * 4, cudaMemcpyHostToDevice));
    TCK(cudaMalloc(&d_tok, M * 4)); TCK(cudaMemcpy(d_tok, tok.data(), M * 4, cudaMemcpyHostToDevice));
    InkMoeTables tb{};
    tb.cnt = d_cnt; tb.off = d_off; tb.active = d_act; tb.nact = d_nact; tb.pairs = d_pairs; tb.tok_idx = d_tok;

    std::vector<float> h0((size_t)M * kInkInter), h1(h0.size()), y0((size_t)M * 8 * kInkHidden), y1(y0.size());
    TCK(cudaMemset(d_hf, 0, h0.size() * 4)); TCK(cudaMemset(d_y, 0, y0.size() * 4));
    const float tg0 = run_gu<FMT, MAX_M, false>(d_s4, d_ex, tb, d_x, d_hf, reps);
    TCK(cudaMemcpy(h0.data(), d_hf, h0.size() * 4, cudaMemcpyDeviceToHost));
    const float td0 = run_dn<FMT, MAX_M, false>(d_s4, d_ex, tb, d_h, d_tw, d_y, reps);
    TCK(cudaMemcpy(y0.data(), d_y, y0.size() * 4, cudaMemcpyDeviceToHost));
    TCK(cudaMemset(d_hf, 0, h0.size() * 4)); TCK(cudaMemset(d_y, 0, y0.size() * 4));
    const float tg1 = run_gu<FMT, MAX_M, true>(d_s4, d_ex, tb, d_x, d_hf, reps);
    TCK(cudaMemcpy(h1.data(), d_hf, h1.size() * 4, cudaMemcpyDeviceToHost));
    const float td1 = run_dn<FMT, MAX_M, true>(d_s4, d_ex, tb, d_h, d_tw, d_y, reps);
    TCK(cudaMemcpy(y1.data(), d_y, y1.size() * 4, cudaMemcpyDeviceToHost));
    const bool same = std::memcmp(h0.data(), h1.data(), h0.size() * 4) == 0 && std::memcmp(y0.data(), y1.data(), y0.size() * 4) == 0;
    std::printf("  part2 fmt=%d M=%d: gate/up %.2f -> %.2f us (x%.2f)  down %.2f -> %.2f us (x%.2f)  outputs %s\n", FMT, M, tg0, tg1, tg0 / tg1, td0, td1,
                td0 / td1, same ? "byte-identical PASS" : "DIFFER FAIL");
    cudaFree(d_s4); cudaFree(d_ex); cudaFree(d_x); cudaFree(d_h); cudaFree(d_hf); cudaFree(d_y); cudaFree(d_tw);
    cudaFree(d_cnt); cudaFree(d_off); cudaFree(d_act); cudaFree(d_nact); cudaFree(d_pairs); cudaFree(d_tok);
    return same ? 0 : 1;
}

template <int FMT>
static int all_of(std::mt19937& rng, int reps) {
    return part1<FMT>(rng) + part2<FMT, 1>(rng, reps) + part2<FMT, 4>(rng, reps);
}

int main(int argc, char** argv) {
    int reps = 200;
    for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    std::printf("BM-R60 S_K word loads vs 16-bit loads on %s (sm_%d%d), %d reps\n", p.name, p.major, p.minor, reps);
    std::mt19937 rng(20270102u);
    int bad = 0;
    bad += all_of<FMT_S2_K>(rng, reps);
    bad += all_of<FMT_S3_K>(rng, reps);
    bad += all_of<FMT_S4_K>(rng, reps);
    bad += all_of<FMT_S5_K>(rng, reps);
    bad += all_of<FMT_S6_K>(rng, reps);
    bad += all_of<FMT_S8_K>(rng, reps);
    std::printf("%s\n", bad ? "SOME MISMATCHES (FAIL)" : "ALL BYTE-IDENTICAL (PASS)");
    return bad ? 1 : 0;
}
