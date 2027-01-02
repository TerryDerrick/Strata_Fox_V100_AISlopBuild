// engine/tests/dsv41/ds4_q10_cuda_test.cu
// Cleanroom CUDA GPU unit test for strata-dsv41:
//   1. Q1_0 (qt=41) CUDA dequant_rows (F16 + BF16), f16_rows, mv (dense GEMV), gate_up, down vs FP64 ref
//   2. CUDA engram_dequant & engram_dequant_tok for all 3 formats: BF16 (fmt=4), Q8_0 (fmt=5), IQ4_NL (fmt=2)

#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_kernels.cuh"
#include "ds4_q10_cpu.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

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
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

double ref_q10_elem(const uint8_t* blk, int j) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = (double) strata::kernels::f32_from_f16(dh);
    return ((blk[2 + (j >> 3)] >> (j & 7)) & 1) ? d : -d;
}

double ref_bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}

void test_cuda_q10() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    CHECK(iq::supported(iq::kQ1_0), "iq::supported(Q1_0) must be true");
    CHECK(iq::f16_rows_ok(iq::kQ1_0), "iq::f16_rows_ok(Q1_0) must be true");
    CHECK(iq::block_values(iq::kQ1_0) == 128, "Q1_0 block_values must be 128");
    CHECK(iq::block_bytes(iq::kQ1_0) == 18, "Q1_0 block_bytes must be 18");
    CHECK(std::strcmp(iq::name(iq::kQ1_0), "Q1_0") == 0, "Q1_0 name mismatch");

    constexpr int D = 512;
    constexpr int FF = 256;
    constexpr int T = 4;
    const size_t gu_rb = (size_t) (D / 128) * 18;
    const size_t d_rb = (size_t) (FF / 128) * 18;

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    auto make_q10 = [&](int rows, int cols) {
        std::vector<uint8_t> m((size_t) rows * (size_t) (cols / 128) * 18);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* p = m.data() + ((size_t) r * (cols / 128) + b) * 18;
                const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.25f);
                std::memcpy(p, &dh, 2);
                for (int i = 0; i < 16; ++i) p[2 + i] = (uint8_t) bdist(rng);
            }
        return m;
    };

    const auto h_w1 = make_q10(FF, D);
    const auto h_w3 = make_q10(FF, D);
    const auto h_w2 = make_q10(D, FF);

    // Pack one expert blob: [w1 | w3 | w2] at 256-byte aligned offsets
    const size_t off_w1 = 0;
    const size_t off_w3 = (h_w1.size() + 255u) & ~255u;
    const size_t off_w2 = (off_w3 + h_w3.size() + 255u) & ~255u;
    const size_t blob_bytes = off_w2 + h_w2.size();
    std::vector<uint8_t> h_blob(blob_bytes, 0);
    std::memcpy(h_blob.data() + off_w1, h_w1.data(), h_w1.size());
    std::memcpy(h_blob.data() + off_w3, h_w3.data(), h_w3.size());
    std::memcpy(h_blob.data() + off_w2, h_w2.data(), h_w2.size());

    std::vector<float> h_x((size_t) T * D);
    for (float& v : h_x) v = fdist(rng);

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_hid = nullptr, *d_y = nullptr, *d_mv = nullptr;
    uint16_t *d_deq16 = nullptr, *d_f16 = nullptr;
    int8_t *d_xq = nullptr, *d_hq = nullptr;
    float *d_xd = nullptr, *d_hd = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;

    CK(cudaMalloc(&d_blob, blob_bytes));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_deq16, (size_t) FF * D * 2));
    CK(cudaMalloc(&d_f16, (size_t) FF * D * 2));
    CK(cudaMalloc(&d_hid, (size_t) T * FF * 4));
    CK(cudaMalloc(&d_y, (size_t) T * D * 4));
    CK(cudaMalloc(&d_mv, (size_t) T * FF * 4));
    CK(cudaMalloc(&d_xq, (size_t) T * D));
    CK(cudaMalloc(&d_xd, (size_t) T * (D / 32) * 4));
    CK(cudaMalloc(&d_hq, (size_t) T * FF));
    CK(cudaMalloc(&d_hd, (size_t) T * (FF / 32) * 4));
    CK(cudaMalloc(&d_grp_ptr, sizeof(unsigned long long)));
    CK(cudaMalloc(&d_grp_start, 2 * sizeof(int)));
    CK(cudaMalloc(&d_grp_ent, T * sizeof(int)));
    CK(cudaMalloc(&d_n_groups, sizeof(int)));

    CK(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    const uint8_t* d_w1 = d_blob + off_w1;

    // 1. dequant_rows (F16)
    CHECK(iq::dequant_rows(iq::kQ1_0, d_w1, gu_rb, D, FF, d_deq16, /*bf16=*/false, 0),
          "iq::dequant_rows(Q1_0, F16) returned false");
    std::vector<uint16_t> h_deq16((size_t) FF * D);
    CK(cudaMemcpy(h_deq16.data(), d_deq16, h_deq16.size() * 2, cudaMemcpyDeviceToHost));
    double deq_err = 0.0;
    for (int r = 0; r < FF; ++r)
        for (int c = 0; c < D; ++c) {
            const double ref = ref_q10_elem(h_w1.data() + (size_t) r * gu_rb + (size_t) (c / 128) * 18, c & 127);
            deq_err = std::max(deq_err, std::abs((double) strata::kernels::f32_from_f16(h_deq16[(size_t) r * D + c]) - ref));
        }
    CHECK(deq_err == 0.0, "CUDA Q1_0 dequant_rows(F16) max_err=%g", deq_err);

    // 2. f16_rows
    CHECK(iq::f16_rows(iq::kQ1_0, d_w1, D, FF, d_f16, D, 0), "iq::f16_rows(Q1_0) returned false");
    std::vector<uint16_t> h_f16((size_t) FF * D);
    CK(cudaMemcpy(h_f16.data(), d_f16, h_f16.size() * 2, cudaMemcpyDeviceToHost));
    double f16_err = 0.0;
    for (int r = 0; r < FF; ++r)
        for (int c = 0; c < D; ++c) {
            const double ref = ref_q10_elem(h_w1.data() + (size_t) r * gu_rb + (size_t) (c / 128) * 18, c & 127);
            f16_err = std::max(f16_err, std::abs((double) strata::kernels::f32_from_f16(h_f16[(size_t) r * D + c]) - ref));
        }
    CHECK(f16_err == 0.0, "CUDA Q1_0 f16_rows max_err=%g", f16_err);

    // 3. Quantize activations with act_q8k and verify mv + gate_up + down against FP64 ref
    gg::act_q8k(d_x, T, D, d_xq, d_xd, 0);

    // 3a. iq::mv
    iq::MvJob job;
    job.w = d_w1;
    job.ld = gu_rb;
    job.type = iq::kQ1_0;
    job.k = D;
    job.n = FF;
    job.ncol = T;
    job.xq = d_xq;
    job.xd = d_xd;
    job.y = d_mv;
    job.ycs = FF;
    CHECK(iq::mv(&job, 1, 0), "iq::mv(Q1_0) returned false");

    // 3b. iq::gate_up + iq::down (1 group with T entries: entry e = (t << 3) | 0)
    const unsigned long long h_gptr = reinterpret_cast<unsigned long long>(d_blob);
    const int h_gstart[2] = {0, T};
    int h_gent[T];
    for (int t = 0; t < T; ++t) h_gent[t] = t << 3;
    const int h_ngrp = 1;
    CK(cudaMemcpy(d_grp_ptr, &h_gptr, sizeof(h_gptr), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_start, h_gstart, sizeof(h_gstart), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_ent, h_gent, sizeof(h_gent), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_n_groups, &h_ngrp, sizeof(h_ngrp), cudaMemcpyHostToDevice));

    iq::Args a;
    a.grp_ptr = d_grp_ptr;
    a.grp_start = d_grp_start;
    a.grp_ent = d_grp_ent;
    a.n_groups = d_n_groups;
    a.tr[0] = off_w1;
    a.tr[1] = off_w3;
    a.tr[2] = off_w2;
    a.n_embd = D;
    a.n_ff = FF;
    a.limit = 10.0f;
    a.xq = d_xq;
    a.xd = d_xd;
    a.hq = d_hq;
    a.hd = d_hd;
    a.h = d_hid;
    a.part = d_y;
    a.tg = iq::kQ1_0;
    a.td = iq::kQ1_0;

    // Wait: gate_up writes h[e] indexed by entry e (where e = t << 3), so allocate T*8 slots!
    // Use compact entry ids: token t -> entry e = t << 3 means h/part/hq/hd must have T*8 entries.
    // Reallocate d_hid, d_y, d_hq, d_hd for T*8 entries so e = t << 3 is in-bounds!
    cudaFree(d_hid); cudaFree(d_y); cudaFree(d_hq); cudaFree(d_hd);
    const int E_SLOTS = T * 8;
    CK(cudaMalloc(&d_hid, (size_t) E_SLOTS * FF * 4));
    CK(cudaMalloc(&d_y, (size_t) E_SLOTS * D * 4));
    CK(cudaMalloc(&d_hq, (size_t) E_SLOTS * FF));
    CK(cudaMalloc(&d_hd, (size_t) E_SLOTS * (FF / 32) * 4));
    CK(cudaMemset(d_hid, 0, (size_t) E_SLOTS * FF * 4));
    CK(cudaMemset(d_y, 0, (size_t) E_SLOTS * D * 4));
    a.hq = d_hq;
    a.hd = d_hd;
    a.h = d_hid;
    a.part = d_y;

    CHECK(iq::gate_up(a, 1, T, 0), "iq::gate_up(Q1_0) returned false");
    gg::act_q8k(d_hid, E_SLOTS, FF, d_hq, d_hd, 0);
    CHECK(iq::down(a, 1, T, 0), "iq::down(Q1_0) returned false");

    std::vector<float> h_mv((size_t) T * FF);
    std::vector<float> h_hid((size_t) E_SLOTS * FF), h_y((size_t) E_SLOTS * D);
    std::vector<int8_t> h_xq((size_t) T * D), h_hq((size_t) E_SLOTS * FF);
    std::vector<float> h_xd((size_t) T * (D / 32)), h_hd((size_t) E_SLOTS * (FF / 32));
    CK(cudaMemcpy(h_mv.data(), d_mv, h_mv.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hid.data(), d_hid, h_hid.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hq.data(), d_hq, h_hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hd.data(), d_hd, h_hd.size() * 4, cudaMemcpyDeviceToHost));

    auto ref_dot_q8 = [](const uint8_t* w, const int8_t* q, const float* d, int K) {
        double acc = 0.0;
        for (int b = 0; b < K / 128; ++b) {
            const uint8_t* wb = w + (size_t) b * 18;
            uint16_t dh;
            std::memcpy(&dh, wb, 2);
            const double dw = (double) strata::kernels::f32_from_f16(dh);
            for (int sb = 0; sb < 4; ++sb) {
                int64_t isum = 0;
                for (int j = 0; j < 32; ++j) {
                    const int idx = sb * 32 + j;
                    const int bit = (wb[2 + (idx >> 3)] >> (idx & 7)) & 1;
                    isum += bit ? (int64_t) q[b * 128 + idx] : -(int64_t) q[b * 128 + idx];
                }
                acc += dw * (double) d[b * 4 + sb] * (double) isum;
            }
        }
        return acc;
    };

    double mv_err = 0.0, gu_err = 0.0, dn_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const int e = t << 3;
        for (int r = 0; r < FF; ++r) {
            const double g = ref_dot_q8(h_w1.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                        h_xd.data() + (size_t) t * (D / 32), D);
            const double u = ref_dot_q8(h_w3.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                        h_xd.data() + (size_t) t * (D / 32), D);
            mv_err = std::max(mv_err, std::abs((double) h_mv[(size_t) t * FF + r] - g));
            const double ggv = std::min(g, (double) a.limit);
            const double uuv = std::max(-(double) a.limit, std::min((double) a.limit, u));
            const double ref = (ggv / (1.0 + std::exp(-ggv))) * uuv;
            gu_err = std::max(gu_err, std::abs((double) h_hid[(size_t) e * FF + r] - ref));
        }
        for (int r = 0; r < D; ++r) {
            const double ref = ref_dot_q8(h_w2.data() + (size_t) r * d_rb, h_hq.data() + (size_t) e * FF,
                                          h_hd.data() + (size_t) e * (FF / 32), FF);
            dn_err = std::max(dn_err, std::abs((double) h_y[(size_t) e * D + r] - ref));
        }
    }
    CHECK(mv_err < 1e-4, "CUDA Q1_0 mv max_err=%g", mv_err);
    CHECK(gu_err < 1e-4, "CUDA Q1_0 gate_up max_err=%g", gu_err);
    CHECK(dn_err < 1e-4, "CUDA Q1_0 down max_err=%g", dn_err);
    std::printf("  [GPU Q1_0] deq=%.1e f16=%.1e mv=%.3e gate_up=%.3e down=%.3e PASS\n",
                deq_err, f16_err, mv_err, gu_err, dn_err);

    // 5. Prompt-set Q1_0 (set_gate_up + set_down with 32 rows: exercises HIP WMMA hipk::set_kernel_r<kQ1_0> on gfx11/12 & CUDA TC/scalar)
    {
        constexpr int R = 32;
        std::vector<float> h_xf((size_t) R * D);
        std::vector<uint16_t> h_xf16((size_t) R * D);
        std::vector<int> h_idx(R);
        for (int r = 0; r < R; ++r) {
            h_idx[r] = r;
            for (int c = 0; c < D; ++c) {
                const float v = fdist(rng);
                h_xf[(size_t) r * D + c] = v;
                h_xf16[(size_t) r * D + c] = strata::kernels::f16_from_f32(v);
            }
        }
        const int h_bounds[2] = {0, R};
        int *d_b = nullptr, *d_ix = nullptr;
        float *d_xf = nullptr, *d_sy = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        CK(cudaMalloc(&d_b, sizeof(h_bounds)));
        CK(cudaMalloc(&d_ix, (size_t) R * sizeof(int)));
        CK(cudaMalloc(&d_xf, (size_t) R * D * sizeof(float)));
        CK(cudaMalloc(&d_xf16, (size_t) R * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) R * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) R * D * sizeof(float)));
        CK(cudaMemcpy(d_b, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ix, h_idx.data(), (size_t) R * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf, h_xf.data(), (size_t) R * D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf16, h_xf16.data(), (size_t) R * D * sizeof(uint16_t), cudaMemcpyHostToDevice));

        iq::SetArgs sa{};
        sa.wbase = d_blob;
        sa.stride = blob_bytes;
        sa.tr[0] = off_w1;
        sa.tr[1] = off_w3;
        sa.tr[2] = off_w2;
        sa.bounds = d_b;
        sa.row0 = 0;
        sa.max_rows = R;
        sa.n_exp = 1;
        sa.n_embd = D;
        sa.n_ff = FF;
        sa.limit = 0.0f;
        sa.xf = d_xf;
        sa.xf16 = d_xf16;
        sa.idx = d_ix;
        sa.ldx = D;
        sa.h = d_h16;
        sa.ldo = FF;
        sa.tg = iq::kQ1_0;
        sa.td = iq::kQ1_0;

        const long long launches_before = iq::hipk_launches();
        CHECK(iq::set_gate_up(sa, nullptr), "iq::set_gate_up(Q1_0, 32 rows) failed");
        sa.xh = d_h16;
        sa.ldx = FF;
        sa.y = d_sy;
        sa.ldo = D;
        CHECK(iq::set_down(sa, nullptr), "iq::set_down(Q1_0, 32 rows) failed");
        CK(cudaDeviceSynchronize());
        const long long launches_after = iq::hipk_launches();

        std::vector<uint16_t> h_h16((size_t) R * FF);
        std::vector<float> h_sy((size_t) R * D);
        CK(cudaMemcpy(h_h16.data(), d_h16, (size_t) R * FF * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sy.data(), d_sy, (size_t) R * D * sizeof(float), cudaMemcpyDeviceToHost));

        double max_h_err = 0.0, max_y_err = 0.0;
        std::vector<double> ref_h((size_t) R * FF);
        for (int r = 0; r < R; ++r) {
            for (int o = 0; o < FF; ++o) {
                double gv = 0.0, uv = 0.0;
                const uint8_t* gr = h_w1.data() + (size_t) o * gu_rb;
                const uint8_t* ur = h_w3.data() + (size_t) o * gu_rb;
                for (int c = 0; c < D; ++c) {
                    const double xv = (double) strata::kernels::f32_from_f16(h_xf16[(size_t) r * D + c]);
                    gv += xv * ref_q10_elem(gr + (size_t) (c / 128) * 18, c & 127);
                    uv += xv * ref_q10_elem(ur + (size_t) (c / 128) * 18, c & 127);
                }
                const double hv = (gv / (1.0 + std::exp(-gv))) * uv;
                const float h_got = strata::kernels::f32_from_f16(h_h16[(size_t) r * FF + o]);
                ref_h[(size_t) r * FF + o] = (double) strata::kernels::f32_from_f16(strata::kernels::f16_from_f32((float) hv));
                max_h_err = std::max(max_h_err, std::abs((double) h_got - hv));
            }
            for (int o = 0; o < D; ++o) {
                double dv = 0.0;
                const uint8_t* dr = h_w2.data() + (size_t) o * d_rb;
                for (int c = 0; c < FF; ++c) {
                    dv += ref_h[(size_t) r * FF + c] * ref_q10_elem(dr + (size_t) (c / 128) * 18, c & 127);
                }
                max_y_err = std::max(max_y_err, std::abs((double) h_sy[(size_t) r * D + o] - dv));
            }
        }
        CHECK(max_h_err < 1.5e-2, "GPU Q1_0 set_gate_up max_err=%g", max_h_err);
        CHECK(max_y_err < 2.5e-2, "GPU Q1_0 set_down max_err=%g", max_y_err);
        std::printf("  [GPU Q1_0 set_gate_up+set_down (32 rows, hipk_delta=%lld)] h_err=%.3e y_err=%.3e PASS\n",
                    (long long) (launches_after - launches_before), max_h_err, max_y_err);
        cudaFree(d_b);
        cudaFree(d_ix);
        cudaFree(d_xf);
        cudaFree(d_xf16);
        cudaFree(d_h16);
        cudaFree(d_sy);
    }

    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_deq16); cudaFree(d_f16);
    cudaFree(d_hid); cudaFree(d_y); cudaFree(d_mv);
    cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
    cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
}

void test_cuda_engram_3formats() {
    using namespace strata::ds4;
    constexpr int T = 3;
    constexpr int cols = 4;
    constexpr int hd = 256;
    constexpr size_t row_stride = 512;  // max(256, BF16=512, Q8_0=272)
    constexpr size_t per_tok = (size_t) cols * (row_stride + hd / 32);

    std::mt19937 rng(999);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);

    uint8_t* d_rows = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_rows, (size_t) T * per_tok));
    CK(cudaMalloc(&d_out, (size_t) T * cols * hd * 4));

    // Format 4: BF16 (1214 safetensors)
    {
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride);
                for (int e = 0; e < hd; ++e) {
                    const float f = fdist(rng);
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    dst[e] = (uint16_t) (u >> 16);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 4, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride);
                for (int e = 0; e < hd; ++e)
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref_bf16_to_f64(src[e])));
            }
        CHECK(err == 0.0, "CUDA Engram BF16 (fmt=4) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=4 BF16] max_err=%.1e PASS\n", err);
    }

    // Format 5: Q8_0 GGUF
    {
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint8_t* dst = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* blk = dst + (size_t) b * 34;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.1f);
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) bdist(rng);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 5, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint8_t* src = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int e = 0; e < hd; ++e) {
                    const uint8_t* blk = src + (size_t) (e / 32) * 34;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const double ref = (double) strata::kernels::f32_from_f16(dh) * (double) (int8_t) blk[2 + (e & 31)];
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref));
                }
            }
        CHECK(err < 1e-6, "CUDA Engram Q8_0 (fmt=5) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=5 Q8_0] max_err=%.3e PASS\n", err);
    }

    // Format 2: IQ4_NL GGUF with padded row_stride=512
    {
        static constexpr int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint8_t* dst = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* blk = dst + (size_t) b * 18;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.1f);
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) bdist(rng);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 2, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint8_t* src = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int e = 0; e < hd; ++e) {
                    const uint8_t* blk = src + (size_t) (e / 32) * 18;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const int j = e & 31;
                    const uint8_t q = blk[2 + (j & 15)];
                    const int nib = (j < 16) ? (q & 0x0f) : (q >> 4);
                    const double ref = (double) strata::kernels::f32_from_f16(dh) * (double) kIq4[nib];
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref));
                }
            }
        CHECK(err < 1e-6, "CUDA Engram IQ4_NL (fmt=2) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=2 IQ4_NL] max_err=%.3e PASS\n", err);
    }

    cudaFree(d_rows);
    cudaFree(d_out);
}

void test_cuda_q5k_and_wmma() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // 1. Q5_K dequant_rows (k=1280 like wq_b, non-multiple of 1024!) + mv (NC=1 vs NC=6 bit-exact!)
    constexpr int K = 1280;
    constexpr int N = 131;  // non-multiple of 32 to test edge warps
    constexpr int T = 6;
    const size_t rb = (size_t) (K / 256) * 176;
    const size_t ld = (rb + 15u) & ~15u;  // 16-byte aligned (880 is already 16-byte aligned!)

    std::vector<uint8_t> h_w((size_t) N * ld, 0);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* p = h_w.data() + (size_t) r * ld + (size_t) b * 176;
            const uint16_t d = strata::kernels::f16_from_f32(fdist(rng) * 0.05f);
            const uint16_t dm = strata::kernels::f16_from_f32(std::abs(fdist(rng)) * 0.02f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 176; ++i) p[i] = (uint8_t) bdist(rng);
        }
    }
    auto ref_q5k_val = [](const uint8_t* blk, int idx) -> float {
        const int ib = idx >> 5;
        const int j = idx & 31;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&dm16, blk + 2, 2);
        const float d = strata::kernels::f32_from_f16(d16);
        const float dm = strata::kernels::f32_from_f16(dm16);
        const uint8_t* scb = blk + 4;
        int sc, m;
        if (ib < 4) {
            sc = scb[ib] & 63;
            m = scb[ib + 4] & 63;
        } else {
            sc = (scb[ib + 4] & 15) | ((scb[ib - 4] >> 6) << 4);
            m = (scb[ib + 4] >> 4) | ((scb[ib] >> 6) << 4);
        }
        const uint8_t* qs = blk + 48 + 32 * (ib >> 1);
        const uint8_t* qh = blk + 16;
        const int q = ((qs[j] >> (4 * (ib & 1))) & 15) | (((qh[j] >> ib) & 1) << 4);
        return (d * (float) sc) * (float) q - (dm * (float) m);
    };

    uint8_t* d_w = nullptr;
    uint16_t* d_dq = nullptr;
    float *d_x = nullptr, *d_y6 = nullptr, *d_y1 = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xd = nullptr;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_dq, (size_t) N * K * 2));
    CK(cudaMalloc(&d_x, (size_t) T * K * 4));
    CK(cudaMalloc(&d_xq, (size_t) T * K));
    CK(cudaMalloc(&d_xd, (size_t) T * (K / 32) * 4));
    CK(cudaMalloc(&d_y6, (size_t) T * N * 4));
    CK(cudaMalloc(&d_y1, (size_t) N * 4));

    CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    std::vector<float> h_x((size_t) T * K);
    for (float& v : h_x) v = fdist(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // Q5_K dequant_rows (F16)
    CHECK(iq::dequant_rows(iq::kQ5_K, d_w, ld, K, N, d_dq, false, 0), "iq::dequant_rows(Q5_K, F16) failed");
    std::vector<uint16_t> h_dq((size_t) N * K);
    CK(cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * 2, cudaMemcpyDeviceToHost));
    double dq_err = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < K; ++c) {
            const float ref = ref_q5k_val(h_w.data() + (size_t) r * ld + (size_t) (c / 256) * 176, c & 255);
            const float ref16 = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(ref));
            const float got = strata::kernels::f32_from_f16(h_dq[(size_t) r * K + c]);
            dq_err = std::max(dq_err, std::abs((double) got - (double) ref16));
        }
    CHECK(dq_err < 1e-4, "CUDA Q5_K dequant_rows(F16) max_err=%g", dq_err);

    // Q5_K mv: NC=6 vs FP64 ref AND NC=1 bit-exact match with col 0 of NC=6!
    gg::act_q8k(d_x, T, K, d_xq, d_xd, 0);
    iq::MvJob j6{};
    j6.w = d_w; j6.ld = ld; j6.type = iq::kQ5_K; j6.k = K; j6.n = N; j6.ncol = T;
    j6.xq = d_xq; j6.xd = d_xd; j6.y = d_y6; j6.ycs = N;
    CHECK(iq::mv(&j6, 1, 0), "iq::mv(Q5_K, NC=6) failed");
    iq::MvJob j1 = j6;
    j1.ncol = 1; j1.y = d_y1;
    CHECK(iq::mv(&j1, 1, 0), "iq::mv(Q5_K, NC=1) failed");

    std::vector<float> h_y6((size_t) T * N), h_y1(N);
    std::vector<int8_t> h_xq((size_t) T * K);
    std::vector<float> h_xd((size_t) T * (K / 32));
    CK(cudaMemcpy(h_y6.data(), d_y6, h_y6.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));

    double mv6_err = 0.0;
    int bit_diffs = 0;
    for (int r = 0; r < N; ++r) {
        if (std::memcmp(&h_y1[r], &h_y6[r], 4) != 0) ++bit_diffs;
        for (int t = 0; t < T; ++t) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) {
                const double wv = (double) ref_q5k_val(h_w.data() + (size_t) r * ld + (size_t) (c / 256) * 176, c & 255);
                const double xv = (double) h_xq[(size_t) t * K + c] * (double) h_xd[(size_t) t * (K / 32) + (c >> 5)];
                acc += wv * xv;
            }
            mv6_err = std::max(mv6_err, std::abs((double) h_y6[(size_t) t * N + r] - acc));
        }
    }
    CHECK(mv6_err < 1e-3, "CUDA Q5_K mv(NC=6) max_err=%g", mv6_err);
    CHECK(bit_diffs == 0, "CUDA Q5_K mv NC=1 vs NC=6 bit_diffs=%d", bit_diffs);

    // 2. Cleanroom WMMA FP16->FP32 GEMM (sm_70+) or Pascal (sm_6x) safe rejection + f16_to_f32 check
#if !defined(STRATA_USE_HIP)
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    constexpr int GM = 100, GN = 192, GK = 256;
    std::vector<uint16_t> h_a((size_t) GM * GK), h_b((size_t) GN * GK);
    std::vector<float> h_c0((size_t) GM * GN), h_c((size_t) GM * GN);
    for (auto& v : h_a) v = strata::kernels::f16_from_f32(fdist(rng) * 0.5f);
    for (auto& v : h_b) v = strata::kernels::f16_from_f32(fdist(rng) * 0.5f);
    for (auto& v : h_c0) v = fdist(rng);

    uint16_t *d_a = nullptr, *d_b = nullptr;
    float* d_c = nullptr;
    CK(cudaMalloc(&d_a, h_a.size() * 2));
    CK(cudaMalloc(&d_b, h_b.size() * 2));
    CK(cudaMalloc(&d_c, h_c.size() * 4));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_c, h_c0.data(), h_c0.size() * 4, cudaMemcpyHostToDevice));

    if (cc_major >= 7) {
        CHECK(!iq::use_fp32_dense_gemm(), "sm_%d0+ should not default to Pascal FP32 dense GEMM", cc_major);
        CHECK(iq::gemm_f16_f32_wmma(d_b, GK, d_a, GK, d_c, GN, GM, GN, GK, 1.5f, 0), "gemm_f16_f32_wmma failed");
        CK(cudaMemcpy(h_c.data(), d_c, h_c.size() * 4, cudaMemcpyDeviceToHost));
        double gemm_err = 0.0;
        for (int r = 0; r < GM; ++r)
            for (int c = 0; c < GN; ++c) {
                double acc = 1.5 * (double) h_c0[(size_t) r * GN + c];
                for (int k = 0; k < GK; ++k)
                    acc += (double) strata::kernels::f32_from_f16(h_a[(size_t) r * GK + k]) *
                           (double) strata::kernels::f32_from_f16(h_b[(size_t) c * GK + k]);
                gemm_err = std::max(gemm_err, std::abs((double) h_c[(size_t) r * GN + c] - acc));
            }
        CHECK(gemm_err < 1e-3, "CUDA WMMA GEMM max_err=%g", gemm_err);
        std::printf("  [CUDA Q5_K + WMMA] dq=%.2e mv6=%.3e bit_diffs=%d wmma=%.3e PASS\n",
                    dq_err, mv6_err, bit_diffs, gemm_err);
    } else {
        CHECK(iq::use_fp32_dense_gemm(), "Pascal (sm_%dx) must default to FP32 dense GEMM", cc_major);
        CHECK(!iq::gemm_f16_f32_wmma(d_b, GK, d_a, GK, d_c, GN, GM, GN, GK, 1.5f, 0),
              "Pascal (sm_%dx) must reject WMMA GEMM cleanly", cc_major);
        float* d_af = nullptr;
        CK(cudaMalloc(&d_af, (size_t) GM * GK * sizeof(float)));
        iq::f16_to_f32(d_a, GK, d_af, GK, GM, GK, 0);
        std::vector<float> h_af((size_t) GM * GK);
        CK(cudaMemcpy(h_af.data(), d_af, h_af.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double f16_f32_err = 0.0;
        for (size_t i = 0; i < h_a.size(); ++i)
            f16_f32_err = std::max(f16_f32_err, std::abs((double) h_af[i] - (double) strata::kernels::f32_from_f16(h_a[i])));
        CHECK(f16_f32_err == 0.0, "Pascal f16_to_f32 max_err=%g", f16_f32_err);
        cudaFree(d_af);
        std::printf("  [CUDA Q5_K + Pascal FP32] dq=%.2e mv6=%.3e bit_diffs=%d f16_to_f32=%.1e wmma_rejected=ok PASS\n",
                    dq_err, mv6_err, bit_diffs, f16_f32_err);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
#else
    std::printf("  [HIP Q5_K] dq=%.2e mv6=%.3e bit_diffs=%d PASS\n", dq_err, mv6_err, bit_diffs);
#endif

    cudaFree(d_w); cudaFree(d_dq); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
    cudaFree(d_y6); cudaFree(d_y1);
}

void bench_q10_1214() {
    namespace iq = strata::ds4::gguf::iq;

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
#if defined(STRATA_USE_HIP)
    const char* arch = prop.gcnArchName;
#else
    const char* arch = "cuda";
#endif
    std::printf("\n=== Q1_0 1214 MoE Benchmark (D=5120, FF=2304) on %s (%s) ===\n", prop.name, arch);

    constexpr int D = 5120, FF = 2304, NEXP = 8, GROUPS = 6;
    const size_t gu_rb = (size_t) (D / 128) * 18;
    const size_t dn_rb = (size_t) (FF / 128) * 18;
    const size_t gu_bytes = (size_t) FF * gu_rb;
    const size_t dn_bytes = (size_t) D * dn_rb;
    const size_t off_w1 = 0;
    const size_t off_w3 = (gu_bytes + 255) & ~(size_t) 255;
    const size_t off_w2 = (off_w3 + gu_bytes + 255) & ~(size_t) 255;
    const size_t stride = (off_w2 + dn_bytes + 255) & ~(size_t) 255;

    uint8_t* d_wb = nullptr;
    CK(cudaMalloc(&d_wb, stride * NEXP));
    CK(cudaMemset(d_wb, 0x3c, stride * NEXP));

    {
        constexpr int MAX_T = 8;
        int8_t *d_xq = nullptr, *d_hq = nullptr;
        float *d_xd = nullptr, *d_hd = nullptr, *d_hid = nullptr, *d_part = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;
        CK(cudaMalloc(&d_xq, (size_t) MAX_T * D));
        CK(cudaMalloc(&d_xd, (size_t) MAX_T * (D / 32) * 4));
        CK(cudaMalloc(&d_hq, (size_t) MAX_T * 8 * FF));
        CK(cudaMalloc(&d_hd, (size_t) MAX_T * 8 * (FF / 32) * 4));
        CK(cudaMalloc(&d_hid, (size_t) MAX_T * 8 * FF * 4));
        CK(cudaMalloc(&d_part, (size_t) MAX_T * 8 * D * 4));
        CK(cudaMalloc(&d_grp_ptr, GROUPS * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_grp_start, (GROUPS + 1) * sizeof(int)));
        CK(cudaMalloc(&d_grp_ent, MAX_T * GROUPS * sizeof(int)));
        CK(cudaMalloc(&d_n_groups, sizeof(int)));
        CK(cudaMemset(d_xq, 1, (size_t) MAX_T * D));
        CK(cudaMemset(d_xd, 0x3f, (size_t) MAX_T * (D / 32) * 4));
        CK(cudaMemset(d_hq, 1, (size_t) MAX_T * 8 * FF));
        CK(cudaMemset(d_hd, 0x3f, (size_t) MAX_T * 8 * (FF / 32) * 4));

        std::vector<unsigned long long> h_ptr(GROUPS);
        for (int g = 0; g < GROUPS; ++g) h_ptr[g] = (unsigned long long) (uintptr_t) (d_wb + (size_t) g * stride);
        CK(cudaMemcpy(d_grp_ptr, h_ptr.data(), GROUPS * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        const int ng = GROUPS;
        CK(cudaMemcpy(d_n_groups, &ng, sizeof(int), cudaMemcpyHostToDevice));

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int ne : {1, 4, 8}) {
            std::vector<int> h_st(GROUPS + 1), h_ent(GROUPS * ne);
            for (int g = 0; g <= GROUPS; ++g) h_st[g] = g * ne;
            for (int g = 0; g < GROUPS; ++g)
                for (int t = 0; t < ne; ++t) h_ent[g * ne + t] = (t << 3) + g;
            CK(cudaMemcpy(d_grp_start, h_st.data(), (GROUPS + 1) * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_grp_ent, h_ent.data(), GROUPS * ne * sizeof(int), cudaMemcpyHostToDevice));

            iq::Args a{};
            a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
            a.tr[0] = off_w1; a.tr[1] = off_w3; a.tr[2] = off_w2;
            a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
            a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
            a.h = d_hid; a.part = d_part;
            a.tg = iq::kQ1_0; a.td = iq::kQ1_0;

            for (int i = 0; i < 5; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
            CK(cudaDeviceSynchronize());
            constexpr int ITERS = 40;
            CK(cudaEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double per_ms = ms / ITERS;
            const double bytes = (double) GROUPS * (2.0 * gu_bytes + dn_bytes);
            std::printf("  [Decode Q1_0 6-exp ne=%d] %.3f ms/layer (%.1f GB/s)\n", ne, per_ms, bytes / (per_ms * 1e6));
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
        cudaFree(d_hid); cudaFree(d_part); cudaFree(d_grp_ptr);
        cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
    }

    {
        constexpr int MAX_R = 256;
        const int tot_r = NEXP * MAX_R;
        int *d_b = nullptr, *d_ix = nullptr;
        float *d_xf = nullptr, *d_sy = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        CK(cudaMalloc(&d_b, (NEXP + 1) * sizeof(int)));
        CK(cudaMalloc(&d_ix, (size_t) tot_r * sizeof(int)));
        CK(cudaMalloc(&d_xf, (size_t) tot_r * D * sizeof(float)));
        CK(cudaMalloc(&d_xf16, (size_t) tot_r * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) tot_r * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) tot_r * D * sizeof(float)));
        std::vector<int> h_ix(tot_r);
        for (int i = 0; i < tot_r; ++i) h_ix[i] = i;
        CK(cudaMemcpy(d_ix, h_ix.data(), (size_t) tot_r * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_xf, 0x3c, (size_t) tot_r * D * sizeof(float)));
        CK(cudaMemset(d_xf16, 0x3c, (size_t) tot_r * D * sizeof(uint16_t)));

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int R : {32, 64, 128, 256}) {
            std::vector<int> h_b(NEXP + 1);
            for (int e = 0; e <= NEXP; ++e) h_b[e] = e * R;
            CK(cudaMemcpy(d_b, h_b.data(), (NEXP + 1) * sizeof(int), cudaMemcpyHostToDevice));
            iq::SetArgs sa{};
            sa.wbase = d_wb; sa.stride = stride;
            sa.tr[0] = off_w1; sa.tr[1] = off_w3; sa.tr[2] = off_w2;
            sa.bounds = d_b; sa.row0 = 0; sa.max_rows = R; sa.n_exp = NEXP;
            sa.n_embd = D; sa.n_ff = FF; sa.limit = 7.0f;
            sa.xf = d_xf; sa.xf16 = d_xf16; sa.idx = d_ix;
            sa.tg = iq::kQ1_0; sa.td = iq::kQ1_0;
            iq::SetArgs sd = sa;
            sa.ldx = D; sa.h = d_h16; sa.ldo = FF;
            sd.xh = d_h16; sd.ldx = FF; sd.y = d_sy; sd.ldo = D;

            for (int mode : {0, 1}) {
                if (mode == 1 && !iq::hipk_force(1)) continue;
                iq::hipk_force(mode);
                const long long b0 = iq::hipk_launches();
                for (int i = 0; i < 3; ++i) { iq::set_gate_up(sa, nullptr); iq::set_down(sd, nullptr); }
                CK(cudaDeviceSynchronize());
                constexpr int ITERS = 15;
                CK(cudaEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) { iq::set_gate_up(sa, nullptr); iq::set_down(sd, nullptr); }
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                const long long b1 = iq::hipk_launches();
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double per_ms = ms / ITERS;
                const double flops = (double) NEXP * R * (6.0 * D * FF);
                std::printf("  [Prefill Q1_0 8exp x %3d rows | hipk=%d (delta=%lld)] %.3f ms (%.2f TFLOPS)\n",
                            R, mode, (long long) (b1 - b0), per_ms, flops / (per_ms * 1e9));
            }
            iq::hipk_force(-1);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_b); cudaFree(d_ix); cudaFree(d_xf); cudaFree(d_xf16); cudaFree(d_h16); cudaFree(d_sy);
    }
    cudaFree(d_wb);
}

// Regression test for #11671: partial WMMA/packed attention tiles (n_win = 1..15 at query positions 0..14)
// must stay strictly finite and match exact softmax reference n/(n+1) for zero Q/sinks and BF16 window=1.0.
void test_sparse_attn_partial_tile_finite() {
    constexpr int T = 32;
    constexpr int H = 16;
    constexpr int D = 512;
    constexpr int WIN = 64;
    const size_t q_elems = (size_t) T * H * D;
    const size_t win_rows = (size_t) (WIN + T);
    const size_t win_elems = win_rows * D;

    std::vector<uint16_t> h_win(win_elems, 0x3f80u);   // BF16 +1.0f
    float* d_q = nullptr;
    uint16_t* d_win = nullptr;
    uint8_t* d_ckv = nullptr;
    int* d_sel = nullptr;
    float* d_sink = nullptr;
    float* d_out = nullptr;

    CK(cudaMalloc(&d_q, q_elems * sizeof(float)));
    CK(cudaMalloc(&d_win, win_elems * sizeof(uint16_t)));
    CK(cudaMalloc(&d_ckv, 512));
    CK(cudaMalloc(&d_sel, (size_t) T * 16 * sizeof(int)));
    CK(cudaMalloc(&d_sink, (size_t) H * sizeof(float)));
    CK(cudaMalloc(&d_out, q_elems * sizeof(float)));

    CK(cudaMemset(d_q, 0, q_elems * sizeof(float)));
    CK(cudaMemcpy(d_win, h_win.data(), win_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_ckv, 0, 512));
    CK(cudaMemset(d_sel, 0, (size_t) T * 16 * sizeof(int)));
    CK(cudaMemset(d_sink, 0, (size_t) H * sizeof(float)));

    strata::ds4::AttnRows ar{};
    ar.gen = 1;
    ar.p0 = 0;
    ar.t0 = 0;
    ar.win = WIN;
    ar.R = 0;
    ar.kcap = 0;

    std::vector<float> h_out(q_elems, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        CK(cudaMemset(d_out, 0x7f, q_elems * sizeof(float)));   // poison output with NaNs before launch
        strata::ds4::sparse_attn(d_q, d_win, d_ckv, d_sel, 16, ar, d_sink, H, D, T,
                                 1.0f / std::sqrt((float) D), d_out, 0, strata::ds4::kKvFp4, 0, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost));
        int nonfinite = 0;
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const double n = (double) (t + 1);
            const double want = n / (n + 1.0);
            for (int h = 0; h < H; ++h) {
                for (int c = 0; c < D; ++c) {
                    const float v = h_out[((size_t) t * H + h) * D + c];
                    if (!std::isfinite(v)) {
                        ++nonfinite;
                    } else {
                        max_err = std::max(max_err, std::abs((double) v - want));
                    }
                }
            }
        }
        CHECK(nonfinite == 0, "sparse_attn partial-tile iter=%d had %d nonfinite outputs", iter, nonfinite);
        CHECK(max_err < 1e-3, "sparse_attn partial-tile iter=%d max_err=%g (expected < 1e-3)", iter, max_err);
    }

    cudaFree(d_q);
    cudaFree(d_win);
    cudaFree(d_ckv);
    cudaFree(d_sel);
    cudaFree(d_sink);
    cudaFree(d_out);
    std::printf("  [PASS] sparse_attn partial-tile finiteness & accuracy (#11671)\n");
}


// ---- BM-V4b: the sm_70 MXFP4 set kernels (mx_set_tc70_kernel, DS4_MOE884) against mx_set_tc_kernel, byte for byte, and timed.
// Random MXFP4 experts (scales 2^-13 .. 2^7: every weight a normal F16), experts of 8 rows (the light kernels'), 17, 40, 64, 100
// and 129 rows (the tiles', partial and whole), gate/up with the clamped SwiGLU into F16 rows, then down into F32 rows.
namespace moe884 {
struct Set {
    int n_exp = 0, n_embd = 4096, n_ff = 2048, total = 0, max_rows = 0;
    size_t stride = 0, tr[3] = {0, 0, 0};
    uint8_t* d_w = nullptr;
    int* d_bounds = nullptr;
    int* d_idx = nullptr;
    float* d_x = nullptr;
    uint16_t* d_h = nullptr;
    float* d_y = nullptr;
};
void make(Set& S, const std::vector<int>& rows, uint32_t seed) {
    S.n_exp = (int) rows.size();
    const size_t gb = (size_t) S.n_ff * (S.n_embd / 32) * 17, db = (size_t) S.n_embd * (S.n_ff / 32) * 17;
    S.tr[0] = 0;
    S.tr[1] = gb;
    S.tr[2] = 2 * gb;
    S.stride = 2 * gb + db;
    std::vector<uint8_t> w(S.stride * (size_t) S.n_exp);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) rng();
    for (int e = 0; e < S.n_exp; ++e)   // the E8M0 scale bytes: 115 .. 135
        for (int r = 0; r < 3; ++r) {
            const size_t n = r < 2 ? gb / 17 : db / 17;
            uint8_t* m = w.data() + (size_t) e * S.stride + S.tr[r];
            for (size_t b = 0; b < n; ++b) m[b * 17] = (uint8_t) (115 + rng() % 21);
        }
    std::vector<int> bounds(1, 0);
    for (int r : rows) bounds.push_back(bounds.back() + r);
    S.total = bounds.back();
    S.max_rows = *std::max_element(rows.begin(), rows.end());
    std::vector<float> x((size_t) S.total * S.n_embd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    std::vector<int> idx((size_t) S.total);
    for (int i = 0; i < S.total; ++i) idx[(size_t) i] = (i * 7919) % S.total;   // (a permutation: gate/up gather rows)
    CK(cudaMalloc(&S.d_w, w.size()));
    CK(cudaMemcpy(S.d_w, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&S.d_bounds, bounds.size() * sizeof(int)));
    CK(cudaMemcpy(S.d_bounds, bounds.data(), bounds.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&S.d_idx, idx.size() * sizeof(int)));
    CK(cudaMemcpy(S.d_idx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&S.d_x, x.size() * sizeof(float)));
    CK(cudaMemcpy(S.d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&S.d_h, (size_t) S.total * S.n_ff * 2));
    CK(cudaMalloc(&S.d_y, (size_t) S.total * S.n_embd * 4));
}
void drop(Set& S) {
    cudaFree(S.d_w); cudaFree(S.d_bounds); cudaFree(S.d_idx); cudaFree(S.d_x); cudaFree(S.d_h); cudaFree(S.d_y);
}
strata::dsv41k::exl3::SetArgs args(const Set& S) {
    strata::dsv41k::exl3::SetArgs a{};
    a.wbase = S.d_w;
    a.stride = S.stride;
    a.lay.fmt = strata::ds4::gguf::kFmtMXFP4;
    for (int r = 0; r < 3; ++r) a.lay.trellis[r] = S.tr[r];
    a.n_exp = S.n_exp;
    a.bounds = S.d_bounds;
    a.row0 = 0;
    a.max_rows = S.max_rows;
    a.n_embd = S.n_embd;
    a.n_ff = S.n_ff;
    a.limit = 10.0f;
    return a;
}
void gate_up(const Set& S) {
    strata::ds4::gguf::set_gate_up(args(S), S.d_x, S.n_embd, S.d_idx, S.d_h, S.n_ff, 0);
}
void down(const Set& S) {
    strata::ds4::gguf::set_down(args(S), S.d_h, S.n_ff, S.d_y, S.n_embd, 0);
}
}  // namespace moe884

// ---- BM2-6d: the sm_70 WMMA fragment probe (ds4_wmma70_probe.cuh) that the dispatch runs before it picks a kernel with hand-written
// fragments.  Prints the maps found; on a 7.0 device the maps `need` must hold.  With DS4_WMMA70_PROBE_FAIL=1 (the probe forced to
// fail) it checks the fallback instead: force(1) must report the kernel unavailable.  Returns false when the caller's parity cannot run.
bool probe70(const char* who, int bits, int need, bool (*force)(int)) {
    const bool forced_fail = std::getenv("DS4_WMMA70_PROBE_FAIL") != nullptr && std::atoi(std::getenv("DS4_WMMA70_PROBE_FAIL")) != 0;
    if (bits < 0) {
        std::printf("  [SKIP] BM2-6d WMMA fragment probe (%s): not a compute capability 7.0 device with sm_70 code\n", who);
        return true;   // (the caller's own skip follows)
    }
    const bool ok = (bits & need) == need;
    std::printf("  [%s] BM2-6d WMMA fragment probe (%s): maps 0x%x - matrix_a row_major %s, matrix_b col_major %s, accumulator %s; "
                "needs 0x%x%s\n",
                forced_fail ? (ok ? "FAIL" : "PASS") : (ok ? "PASS" : "FAIL"), who, bits, (bits & 1) ? "ok" : "WRONG",
                (bits & 2) ? "ok" : "WRONG", (bits & 4) ? "ok" : "WRONG", need, forced_fail ? " (DS4_WMMA70_PROBE_FAIL=1)" : "");
    if (forced_fail) {
        const bool picked = force(1);
        force(-1);
        CHECK(!ok && !picked, "BM2-6d %s: DS4_WMMA70_PROBE_FAIL=1 but the kernel was still picked", who);
        std::printf("  [%s] BM2-6d %s fallback: the kernel is %s with the probe failed\n", !picked ? "PASS" : "FAIL", who,
                    picked ? "STILL PICKED" : "not picked (the old kernel runs)");
        return false;
    }
    CHECK(ok, "BM2-6d %s: the sm_70 WMMA fragment probe found maps 0x%x, the kernel needs 0x%x", who, bits, need);
    return true;
}

void test_moe884(bool bench) {
    namespace gg = strata::ds4::gguf;
    if (!probe70("mx_set_tc70", gg::moe884_probe(), 1 | 2, gg::moe884_force)) return;
    if (!gg::moe884_force(1)) {
        gg::moe884_force(-1);
        std::printf("  [SKIP] BM-V4b mx_set_tc70 parity: not a compute capability 7.0 device with sm_70 code\n");
        return;
    }
    moe884::Set S;
    moe884::make(S, {8, 17, 40, 64, 100, 129}, 1234u);
    const size_t nh = (size_t) S.total * S.n_ff, ny = (size_t) S.total * S.n_embd;
    std::vector<uint16_t> h_ref(nh), h_new(nh);
    std::vector<float> y_ref(ny), y_new(ny);
    gg::moe884_force(0);
    CK(cudaMemset(S.d_h, 0xff, nh * 2));
    moe884::gate_up(S);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_ref.data(), S.d_h, nh * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemset(S.d_y, 0xff, ny * 4));
    moe884::down(S);   // (down over the reference h)
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y_ref.data(), S.d_y, ny * 4, cudaMemcpyDeviceToHost));
    gg::moe884_force(1);
    CK(cudaMemset(S.d_h, 0xff, nh * 2));
    moe884::gate_up(S);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_new.data(), S.d_h, nh * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(S.d_h, h_ref.data(), nh * 2, cudaMemcpyHostToDevice));   // (down over the same h as the reference's)
    CK(cudaMemset(S.d_y, 0xff, ny * 4));
    moe884::down(S);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y_new.data(), S.d_y, ny * 4, cudaMemcpyDeviceToHost));
    size_t dh = 0, dy = 0;
    for (size_t i = 0; i < nh; ++i) dh += h_ref[i] != h_new[i];
    for (size_t i = 0; i < ny; ++i) dy += std::memcmp(&y_ref[i], &y_new[i], 4) != 0;
    CHECK(dh == 0, "BM-V4b set_gate_up: %zu of %zu F16 outputs differ from mx_set_tc_kernel's", dh, nh);
    CHECK(dy == 0, "BM-V4b set_down: %zu of %zu F32 outputs differ from mx_set_tc_kernel's", dy, ny);
    if (dh == 0 && dy == 0)
        std::printf("  [PASS] BM-V4b mx_set_tc70 (DS4_MOE884) = mx_set_tc_kernel byte for byte (gate/up %zu, down %zu values)\n", nh, ny);
    moe884::drop(S);
    if (bench) {   // a prompt chunk's sets: 48 experts of 17 .. 112 rows (the experts of 16 rows or fewer are the light kernels' either way)
        std::vector<int> rows;
        std::mt19937 rng(99);
        for (int e = 0; e < 48; ++e) rows.push_back(17 + (int) (rng() % 96));
        moe884::Set B;
        moe884::make(B, rows, 4321u);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        double ms[2][2] = {};
        for (int mode = 0; mode < 2; ++mode) {
            gg::moe884_force(mode);
            for (int w = 0; w < 3; ++w) { moe884::gate_up(B); moe884::down(B); }
            for (int part = 0; part < 2; ++part) {
                CK(cudaEventRecord(e0));
                for (int it = 0; it < 20; ++it) part == 0 ? moe884::gate_up(B) : moe884::down(B);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float t = 0;
                CK(cudaEventElapsedTime(&t, e0, e1));
                ms[mode][part] = t / 20.0;
            }
        }
        std::printf("  [BENCH BM-V4b] 48 experts, %d rows: gate/up %.3f -> %.3f ms (%.2fx), down %.3f -> %.3f ms (%.2fx)  (mx_set_tc -> mx_set_tc70)\n",
                    B.total, ms[0][0], ms[1][0], ms[0][0] / ms[1][0], ms[0][1], ms[1][1], ms[0][1] / ms[1][1]);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        moe884::drop(B);
    }
    gg::moe884_force(-1);
}

// ---- BM2-7d: Q8_0 matrices in 36-byte blocks (gg::kFmtQ8_0P, DS4_Q8_PACK36) against the 34-byte form, byte for byte.  Random
// matrices (random FP16 scales, random int8) at shapes that take every Q8_0 kernel - q8_mv_kernel staged (NC 1, an even block count)
// and unstaged (an odd block count), q8_mv_sm_kernel NR 1 / 2 (NC 2..16) - plus a view that starts at an odd row, a two-job call with
// one matrix of each form, and rows() (the chunk path's dequantisation, F16 and BF16).  The packed kernels read the same words, so
// every output must match exactly.  --bench times the NC = 1 matvec of both forms at the trunk's decode shapes.
namespace q8pack {
struct Mat2 {
    int n = 0, k = 0;
    uint8_t* d34 = nullptr;
    uint8_t* d36 = nullptr;
    strata::dsv41k::exl3::Mat m34, m36;
};
void make(Mat2& M, int n, int k, std::mt19937& rng) {
    namespace gg = strata::ds4::gguf;
    M.n = n;
    M.k = k;
    const size_t nb = (size_t) n * (k / 32);
    std::vector<uint8_t> h34(nb * gg::kQ8Bytes), h36(nb * gg::kQ8PBytes);
    std::uniform_real_distribution<float> ud(1e-3f, 2e-2f);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = h34.data() + b * gg::kQ8Bytes;
        const uint16_t dh = strata::kernels::f16_from_f32((b % 7 == 3) ? -ud(rng) : ud(rng));
        std::memcpy(p, &dh, 2);
        for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) qd(rng);
    }
    gg::q8_repack36(h34.data(), nb, h36.data());
    CK(cudaMalloc(&M.d34, h34.size()));
    CK(cudaMalloc(&M.d36, h36.size()));
    CK(cudaMemcpy(M.d34, h34.data(), h34.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(M.d36, h36.data(), h36.size(), cudaMemcpyHostToDevice));
    M.m34 = {};
    M.m34.fmt = gg::kFmtQ8_0;
    M.m34.raw = M.d34;
    M.m34.k = k;
    M.m34.n = n;
    M.m34.ld = (int) gg::q8_row_bytes(k);
    M.m36 = M.m34;
    M.m36.fmt = gg::kFmtQ8_0P;
    M.m36.raw = M.d36;
    M.m36.ld = (int) gg::q8p_row_bytes(k);
}
void drop(Mat2& M) {
    cudaFree(M.d34);
    cudaFree(M.d36);
}
// y = m x for nc activations (xf_cs = k, y_cs = n), returned from the device
std::vector<float> mv1(const strata::dsv41k::exl3::Mat& m, const float* dx, int nc, float* dy) {
    strata::dsv41k::exl3::MvJob j;
    j.m = &m;
    j.xf = dx;
    j.y = dy;
    j.ncol = nc;
    j.xf_cs = (size_t) m.k;
    j.y_cs = (size_t) m.n;
    CHECK(strata::ds4::gguf::mv(&j, 1, 0), "BM2-7d mv returned false (fmt %d n %d k %d nc %d)", m.fmt, m.n, m.k, nc);
    CK(cudaDeviceSynchronize());
    std::vector<float> y((size_t) nc * m.n);
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    return y;
}
}  // namespace q8pack

void test_q8pack(bool bench) {
    namespace gg = strata::ds4::gguf;
    namespace x3 = strata::dsv41k::exl3;
    std::mt19937 rng(7007);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // {n, k}: 8 blocks a row; 41 (odd: the unstaged kernel); 224 (a trunk width); 3100 rows (q8_mv_sm_kernel NR 2 at NC 2..8)
    const int shapes[][2] = {{64, 256}, {77, 1312}, {512, 7168}, {3100, 1024}};
    bool all_ok = true;
    for (const auto& sh : shapes) {
        q8pack::Mat2 M;
        q8pack::make(M, sh[0], sh[1], rng);
        const int n = M.n, k = M.k;
        std::vector<float> x((size_t) 16 * k);
        for (auto& v : x) v = nd(rng);
        float *dx = nullptr, *dy = nullptr, *dy2 = nullptr;
        CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dy, (size_t) 16 * n * 4));
        CK(cudaMalloc(&dy2, (size_t) 16 * n * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        for (int nc : {1, 2, 3, 6, 8, 16}) {
            const std::vector<float> a = q8pack::mv1(M.m34, dx, nc, dy), b = q8pack::mv1(M.m36, dx, nc, dy);
            const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
            all_ok = all_ok && same;
            CHECK(same, "BM2-7d mv n %d k %d nc %d: the 36-byte blocks' outputs differ from the 34-byte blocks'", n, k, nc);
        }
        {   // a view from row 3 (an odd byte offset in the 34-byte form's rows when k / 32 is odd)
            const x3::Mat v34 = gg::view(M.m34, 3, n - 3), v36 = gg::view(M.m36, 3, n - 3);
            for (int nc : {1, 4}) {
                const std::vector<float> a = q8pack::mv1(v34, dx, nc, dy), b = q8pack::mv1(v36, dx, nc, dy);
                const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
                all_ok = all_ok && same;
                CHECK(same, "BM2-7d mv view n %d k %d nc %d: outputs differ", n - 3, k, nc);
            }
        }
        {   // one call, a job of each form (the Q8_0 and kFmtQ8_0P lists launch side by side)
            x3::MvJob j[2];
            for (int i = 0; i < 2; ++i) {
                j[i].m = i == 0 ? &M.m34 : &M.m36;
                j[i].xf = dx;
                j[i].y = i == 0 ? dy : dy2;
                j[i].ncol = 1;
                j[i].xf_cs = (size_t) k;
                j[i].y_cs = (size_t) n;
            }
            CHECK(gg::mv(j, 2, 0), "BM2-7d mv (two jobs) returned false");
            CK(cudaDeviceSynchronize());
            std::vector<float> a((size_t) n), b((size_t) n);
            CK(cudaMemcpy(a.data(), dy, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), dy2, b.size() * 4, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
            all_ok = all_ok && same;
            CHECK(same, "BM2-7d mv two jobs n %d k %d: outputs differ", n, k);
        }
        for (int bf = 0; bf < 2; ++bf) {   // rows(): the chunk path's F16 / BF16 rows
            uint16_t *r34 = nullptr, *r36 = nullptr;
            const size_t nv = (size_t) n * k;
            CK(cudaMalloc(&r34, nv * 2));
            CK(cudaMalloc(&r36, nv * 2));
            gg::rows(M.m34, r34, bf != 0, 0);
            gg::rows(M.m36, r36, bf != 0, 0);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> a(nv), b(nv);
            CK(cudaMemcpy(a.data(), r34, nv * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), r36, nv * 2, cudaMemcpyDeviceToHost));
            const bool same = std::memcmp(a.data(), b.data(), nv * 2) == 0;
            all_ok = all_ok && same;
            CHECK(same, "BM2-7d rows(%s) n %d k %d: the 36-byte blocks' rows differ", bf ? "BF16" : "F16", n, k);
            cudaFree(r34);
            cudaFree(r36);
        }
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dy2);
        q8pack::drop(M);
    }
    if (all_ok)
        std::printf("  [PASS] BM2-7d Q8_0 in 36-byte blocks = the 34-byte blocks byte for byte (mv NC 1..16, a view, two jobs, rows F16 / BF16)\n");
    if (!bench) return;
    // NC = 1 decode matvec, both forms, at the trunk's shapes (n x k as the engine's [out][in]); 200 launches each after a warm-up
    const int bshapes[][2] = {{1280, 5120}, {5120, 8192}, {32768, 1280}, {7168, 2048}};
    for (const auto& sh : bshapes) {
        q8pack::Mat2 M;
        q8pack::make(M, sh[0], sh[1], rng);
        float *dx = nullptr, *dy = nullptr;
        std::vector<float> x((size_t) M.k);
        for (auto& v : x) v = nd(rng);
        CK(cudaMalloc(&dx, x.size() * 4));
        CK(cudaMalloc(&dy, (size_t) M.n * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        float ms[2] = {0.0f, 0.0f};
        for (int rep = 0; rep < 2; ++rep)   // (the first pass warms the clocks)
            for (int form = 0; form < 2; ++form) {
                x3::MvJob j;
                j.m = form == 0 ? &M.m34 : &M.m36;
                j.xf = dx;
                j.y = dy;
                j.ncol = 1;
                j.xf_cs = (size_t) M.k;
                j.y_cs = (size_t) M.n;
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0));
                CK(cudaEventCreate(&e1));
                for (int it = 0; it < 20; ++it) gg::mv(&j, 1, 0);
                CK(cudaEventRecord(e0));
                for (int it = 0; it < 200; ++it) gg::mv(&j, 1, 0);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float t = 0.0f;
                CK(cudaEventElapsedTime(&t, e0, e1));
                ms[form] = t / 200.0f;
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
        const double mb34 = (double) M.n * gg::q8_row_bytes(M.k) / 1e6, mb36 = (double) M.n * gg::q8p_row_bytes(M.k) / 1e6;
        std::printf("  [BENCH BM2-7d] Q8_0 mv NC 1, %d x %d: 34-byte blocks %.2f us (%.0f GB/s) -> 36-byte %.2f us (%.0f GB/s), %.3fx\n", M.n,
                    M.k, ms[0] * 1e3, mb34 / ms[0], ms[1] * 1e3, mb36 / ms[1], ms[0] / ms[1]);
        cudaFree(dx);
        cudaFree(dy);
        q8pack::drop(M);
    }
}

// ---- BM-V4a: the sm_70 WMMA prompt attention (sparse_attn_wmma70_kernel, DS4_ATTN_WMMA70) against the scalar packed kernel.
// The chunked prompt's shape (AttnRows gen: a 128-row window, compress ratio 4, kcap selected packed rows) at 4K and 32K positions;
// the tensor cores' sums are another order and the K / V operands F16, so the check is a tolerance: the largest error within
// 5e-3 of the largest output (the FP16 path's ~1e-3), every output finite.  --bench times both.
void test_attn70(bool bench) {
    namespace sd = strata::ds4;
    if (!probe70("sparse_attn_wmma70", sd::attn_wmma70_probe(), 4, sd::attn_wmma70_force)) return;
    if (!sd::attn_wmma70_force(1)) {
        sd::attn_wmma70_force(-1);
        std::printf("  [SKIP] BM-V4a sparse_attn_wmma70 parity: not a compute capability 7.0 device with sm_70 code\n");
        return;
    }
    test_sparse_attn_partial_tile_finite();   // (#11671's partial tiles, now through the WMMA kernel)
    struct Shape {
        long long p0;
        int kcap;
    };
    const Shape shapes[] = {{4096, 1024}, {16384, 2048}, {32768, 4096}};
    constexpr int H = 64, D = 512, T = 64, WIN = 128, R = 4;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const Shape& sh : shapes) {
        const int n_rows = (int) (sh.p0 / R) + T;   // the compressed rows the selections index
        const size_t crow = sd::kv_row_bytes(sd::kKvFp4, D);
        std::vector<float> q((size_t) T * H * D), sink(H);
        for (float& v : q) v = 0.08f * nd(rng);
        for (float& v : sink) v = nd(rng);
        std::vector<uint16_t> win((size_t) (WIN + T) * D);
        for (uint16_t& v : win) {
            const float f = 0.5f * nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t) (u >> 16);
        }
        std::vector<uint8_t> ckv((size_t) n_rows * crow);
        for (size_t r = 0; r < (size_t) n_rows; ++r) {
            uint8_t* row = ckv.data() + r * crow;
            for (int i = 0; i < 256; ++i) row[i] = (uint8_t) rng();
            for (int i = 256; i < 288; ++i) row[i] = (uint8_t) (0x28 + rng() % 24);   // (E4M3 scales ~ 2^-4 .. 2^1)
        }
        std::vector<int> sel((size_t) T * sh.kcap);
        for (int& v : sel) v = (int) (rng() % (unsigned) n_rows);
        float *d_q, *d_sink, *d_out;
        uint16_t* d_win;
        uint8_t* d_ckv;
        int* d_sel;
        CK(cudaMalloc(&d_q, q.size() * 4));
        CK(cudaMalloc(&d_sink, sink.size() * 4));
        CK(cudaMalloc(&d_out, q.size() * 4));
        CK(cudaMalloc(&d_win, win.size() * 2));
        CK(cudaMalloc(&d_ckv, ckv.size()));
        CK(cudaMalloc(&d_sel, sel.size() * 4));
        CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sink, sink.data(), sink.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_win, win.data(), win.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ckv, ckv.data(), ckv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        sd::AttnRows ar{};
        ar.gen = 1;
        ar.p0 = sh.p0;
        ar.t0 = 0;
        ar.win = WIN;
        ar.R = R;
        ar.kcap = sh.kcap;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> o_ref(q.size()), o_new(q.size());
        auto run = [&](int mode) {
            sd::attn_wmma70_force(mode);
            sd::sparse_attn(d_q, d_win, d_ckv, d_sel, sh.kcap, ar, d_sink, H, D, T, scale, d_out, 0, sd::kKvFp4, 0, nullptr);
        };
        CK(cudaMemset(d_out, 0x7f, q.size() * 4));
        run(0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(o_ref.data(), d_out, q.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemset(d_out, 0x7f, q.size() * 4));
        run(1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(o_new.data(), d_out, q.size() * 4, cudaMemcpyDeviceToHost));
        double amax = 0, emax = 0, esum = 0;
        size_t bad = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            if (!std::isfinite(o_new[i])) { ++bad; continue; }
            amax = std::max(amax, (double) std::fabs(o_ref[i]));
            const double e = std::fabs((double) o_new[i] - (double) o_ref[i]);
            emax = std::max(emax, e);
            esum += e;
        }
        CHECK(bad == 0, "BM-V4a attn70 p0=%lld: %zu outputs not finite", sh.p0, bad);
        CHECK(emax <= 5e-3 * amax, "BM-V4a attn70 p0=%lld: max error %.3e against max |out| %.3e", sh.p0, emax, amax);
        std::printf("  [%s] BM-V4a sparse_attn_wmma70 vs packed (p0 %lld, %d selected + window): max err %.2e (%.2e of max |out|), mean %.2e\n",
                    bad == 0 && emax <= 5e-3 * amax ? "PASS" : "FAIL", sh.p0, sh.kcap, emax, emax / std::max(1e-30, amax),
                    esum / (double) q.size());
        if (bench) {
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            double ms[2];
            for (int mode = 0; mode < 2; ++mode) {
                for (int w = 0; w < 2; ++w) run(mode);
                CK(cudaEventRecord(e0));
                for (int it = 0; it < 10; ++it) run(mode);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float t = 0;
                CK(cudaEventElapsedTime(&t, e0, e1));
                ms[mode] = t / 10.0;
            }
            std::printf("  [BENCH BM-V4a] p0 %lld, %d queries x %d heads, %d keys each: packed %.3f ms -> wmma70 %.3f ms (%.2fx)\n", sh.p0, T, H,
                        sh.kcap + WIN, ms[0], ms[1], ms[0] / ms[1]);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(d_q); cudaFree(d_sink); cudaFree(d_out); cudaFree(d_win); cudaFree(d_ckv); cudaFree(d_sel);
    }
    sd::attn_wmma70_force(-1);
}

// ---- BM-R23: route / route_publish with the picks by one warp (DS4_ROUTE_WARP) against the block version, byte for byte: 10000
// tokens of random logits at n = 256, 384 and 1024 with ties (values on a coarse grid), +-inf, NaNs and all-NaN rows (the fallback).
void test_route_warp() {
    namespace sd = strata::ds4;
    const int ns[3] = {256, 384, 1024};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    bool all_ok = true;
    for (int n : ns) {
        constexpr int T = 10000, K = 6;
        std::vector<float> lg((size_t) T * 1024), bias(1024);
        for (float& b : bias) b = 0.25f * std::round(4.0f * nd(rng)) * 0.1f;
        for (int t = 0; t < T; ++t) {
            float* r = lg.data() + (size_t) t * 1024;
            const int kind = t % 50;
            for (int i = 0; i < 1024; ++i) {
                float v = std::round(nd(rng) * 4.0f) / 4.0f;   // (a coarse grid: many ties)
                if (kind == 1 && i % 7 == 0) v = std::numeric_limits<float>::quiet_NaN();
                if (kind == 2 && i % 11 == 0) v = std::numeric_limits<float>::infinity();
                if (kind == 3 && i % 13 == 0) v = -std::numeric_limits<float>::infinity();
                if (kind == 4) v = std::numeric_limits<float>::quiet_NaN();   // (every gate input non-finite: the fallback picks)
                if (kind == 5 && i < n - 3) v = std::numeric_limits<float>::quiet_NaN();   // (fewer finite than k)
                r[i] = v;
            }
        }
        std::vector<unsigned long long> vram(1024);
        for (auto& v : vram) v = (rng() & 1) ? 0ull : 0x1000ull + (rng() & 0xffff);
        float *d_lg, *d_bias, *d_w, *d_x;
        int* d_idx;
        unsigned long long *d_vram, *d_plan;
        CK(cudaMalloc(&d_lg, lg.size() * 4));
        CK(cudaMalloc(&d_bias, 1024 * 4));
        CK(cudaMalloc(&d_w, (size_t) T * sd::kPicks * 4));
        CK(cudaMalloc(&d_idx, (size_t) T * sd::kPicks * 4));
        CK(cudaMalloc(&d_vram, 1024 * 8));
        CK(cudaMalloc(&d_plan, (size_t) T * sd::kPicks * 8));
        CK(cudaMalloc(&d_x, 64 * 4));
        CK(cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bias, bias.data(), 1024 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vram, vram.data(), 1024 * 8, cudaMemcpyHostToDevice));
        const size_t np = (size_t) T * sd::kPicks;
        std::vector<int> i0(np), i1(np);
        std::vector<float> w0(np), w1(np);
        std::vector<unsigned long long> p0(np), p1(np);
        for (int which = 0; which < 2; ++which) {   // route, then route_publish
            for (int mode = 0; mode < 2; ++mode) {
                sd::route_warp_force(mode);
                CK(cudaMemset(d_idx, 0xff, np * 4));
                CK(cudaMemset(d_w, 0xff, np * 4));
                CK(cudaMemset(d_plan, 0xff, np * 8));
                if (which == 0) sd::route(d_lg, d_bias, n, K, T, 2.5f, d_idx, d_w, 0);
                else sd::route_publish(d_lg, d_bias, n, K, T, 2.5f, d_vram, d_x, 64, d_idx, d_w, d_plan, nullptr, 0, 0);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(mode ? i1.data() : i0.data(), d_idx, np * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(mode ? w1.data() : w0.data(), d_w, np * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(mode ? p1.data() : p0.data(), d_plan, np * 8, cudaMemcpyDeviceToHost));
            }
            const bool same = std::memcmp(i0.data(), i1.data(), np * 4) == 0 && std::memcmp(w0.data(), w1.data(), np * 4) == 0 &&
                              (which == 0 || std::memcmp(p0.data(), p1.data(), np * 8) == 0);
            CHECK(same, "BM-R23 %s n=%d: the warp picks differ from the block picks", which ? "route_publish" : "route", n);
            all_ok = all_ok && same;
        }
        cudaFree(d_lg); cudaFree(d_bias); cudaFree(d_w); cudaFree(d_idx); cudaFree(d_vram); cudaFree(d_plan); cudaFree(d_x);
    }
    sd::route_warp_force(-1);
    if (all_ok) std::printf("  [PASS] BM-R23 route / route_publish warp picks = block picks byte for byte (3 x 10000 tokens, ties, inf, NaN)\n");
}

// ---- BM-R20: the decode's attention kernel (sparse_attn_kernel<true, 8> at one query, <true, 0> at a few) with the lean variant
// (DS4_ATTN_LEAN) against the original, byte for byte, at 4K and 32K positions (the selected rows 512 / 2048 / 8192 deep), and timed.
void test_attn_lean(bool bench) {
    namespace sd = strata::ds4;
    constexpr int H = 64, D = 512, WIN = 128;
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int kcaps[3] = {512, 2048, 8192};
    bool all_ok = true;
    for (int kcap : kcaps) {
        for (int T : {1, 4}) {
            const int n_rows = kcap * 4;
            const size_t crow = sd::kv_row_bytes(sd::kKvFp4, D);
            std::vector<float> q((size_t) T * H * D), sink(H);
            for (float& v : q) v = 0.08f * nd(rng);
            for (float& v : sink) v = nd(rng);
            std::vector<uint16_t> win((size_t) (WIN + T) * D);
            for (uint16_t& v : win) {
                const float f = 0.5f * nd(rng);
                uint32_t u;
                std::memcpy(&u, &f, 4);
                v = (uint16_t) (u >> 16);
            }
            std::vector<uint8_t> ckv((size_t) n_rows * crow);
            for (size_t r = 0; r < (size_t) n_rows; ++r) {
                uint8_t* row = ckv.data() + r * crow;
                for (int i = 0; i < 256; ++i) row[i] = (uint8_t) rng();
                for (int i = 256; i < 288; ++i) row[i] = (uint8_t) (0x28 + rng() % 24);
            }
            std::vector<int> sel((size_t) T * kcap);
            for (int& v : sel) v = (int) (rng() % (unsigned) n_rows);
            sd::AttnRows ar{};
            for (int t = 0; t < T; ++t) {
                ar.win0[t] = t + 1;
                ar.nwin[t] = WIN;
                ar.nsel[t] = kcap - 37 * t;   // (a partial last tile, different per query)
            }
            float *d_q, *d_sink, *d_out;
            uint16_t *d_win, *d_rows;
            uint8_t* d_ckv;
            int* d_sel;
            CK(cudaMalloc(&d_q, q.size() * 4));
            CK(cudaMalloc(&d_sink, H * 4));
            CK(cudaMalloc(&d_out, q.size() * 4));
            CK(cudaMalloc(&d_win, win.size() * 2));
            CK(cudaMalloc(&d_ckv, ckv.size()));
            CK(cudaMalloc(&d_sel, sel.size() * 4));
            CK(cudaMalloc(&d_rows, (size_t) T * kcap * D * 2));
            CK(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sink, sink.data(), H * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_win, win.data(), win.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ckv, ckv.data(), ckv.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
            sd::AttnScratch scr;
            scr.rows = d_rows;
            scr.max_t = T;
            scr.cap = kcap;
            const float scale = 1.0f / std::sqrt((float) D);
            auto run = [&](int mode) {
                sd::attn_lean_force(mode);
                sd::sparse_attn(d_q, d_win, d_ckv, d_sel, kcap, ar, d_sink, H, D, T, scale, d_out, 0, sd::kKvFp4, -1, &scr);
            };
            std::vector<float> o0(q.size()), o1(q.size());
            for (int mode = 0; mode < 2; ++mode) {
                CK(cudaMemset(d_out, 0x7f, q.size() * 4));
                run(mode);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(mode ? o1.data() : o0.data(), d_out, q.size() * 4, cudaMemcpyDeviceToHost));
            }
            const bool same = std::memcmp(o0.data(), o1.data(), q.size() * 4) == 0;
            CHECK(same, "BM-R20 sparse_attn lean T=%d kcap=%d: outputs differ from sparse_attn_kernel's", T, kcap);
            all_ok = all_ok && same;
            if (bench) {
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0));
                CK(cudaEventCreate(&e1));
                double ms[2];
                for (int mode = 0; mode < 2; ++mode) {
                    for (int w = 0; w < 3; ++w) run(mode);
                    CK(cudaEventRecord(e0));
                    for (int it = 0; it < 50; ++it) run(mode);
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    float tm = 0;
                    CK(cudaEventElapsedTime(&tm, e0, e1));
                    ms[mode] = tm / 50.0;
                }
                std::printf("  [BENCH BM-R20] T=%d, %d selected + %d window rows, %d heads: %.4f -> %.4f ms (%.2fx) (unpack + attention)\n", T, kcap,
                            WIN, H, ms[0], ms[1], ms[0] / ms[1]);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            cudaFree(d_q); cudaFree(d_sink); cudaFree(d_out); cudaFree(d_win); cudaFree(d_ckv); cudaFree(d_sel); cudaFree(d_rows);
        }
    }
    sd::attn_lean_force(-1);
    if (all_ok) std::printf("  [PASS] BM-R20 lean decode attention = sparse_attn_kernel byte for byte (T 1 / 4, 512 .. 8192 rows)\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, only_moe = false, only_attn = false, only_route = false, only_lean = false, only_q8p = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        if (std::strcmp(argv[i], "--moe884") == 0) only_moe = true;
        if (std::strcmp(argv[i], "--attn70") == 0) only_attn = true;
        if (std::strcmp(argv[i], "--route") == 0) only_route = true;
        if (std::strcmp(argv[i], "--attn-lean") == 0) only_lean = true;
        if (std::strcmp(argv[i], "--q8pack") == 0) only_q8p = true;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device found\n");
        return 77;
    }
    if (only_moe || only_attn || only_route || only_lean || only_q8p) {   // (BM-V4a / V4b / R20 / R23 / BM2-7d: parity, --bench their timings)
        if (only_moe) test_moe884(do_bench);
        if (only_attn) test_attn70(do_bench);
        if (only_route) test_route_warp();
        if (only_lean) test_attn_lean(do_bench);
        if (only_q8p) test_q8pack(do_bench);
        if (g_failures > 0) {
            std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
            return 1;
        }
        std::printf("ALL ds4_q10_cuda_test sm_70 CHECKS PASSED!\n");
        return 0;
    }
    std::printf("Running strata-dsv41 GPU Q1_0 + Q5_K + WMMA + 3-format Engram tests...\n");
    test_cuda_q10();
    test_cuda_engram_3formats();
    test_cuda_q5k_and_wmma();
    test_sparse_attn_partial_tile_finite();
    test_moe884(false);   // (BM-V4b / BM-V4a: SKIP off a V100)
    test_attn70(false);
    test_route_warp();
    test_attn_lean(false);
    test_q8pack(false);
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL ds4_q10_cuda_test CHECKS PASSED!\n");
    if (do_bench) bench_q10_1214();
    return 0;
}
