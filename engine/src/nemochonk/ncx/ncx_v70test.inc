// ncx_v70test.inc - `ncx v70test`: parity + microbench of the sm_70 (Volta) tensor-core paths of the v100-bigmodels work, no model.
//   BM-V5a  GDP chunk-16 WY scan on WMMA (NCX_GDP_WY70)  vs  the sm_70 default k_gdp_scan_prompt_v70 (FP32 scalar), and vs the generic scan
//   BM-V5b  DSA MQA prefill on WMMA for BF16 / Q8_0 / Q4_0 KV (NCX_MQA_V70Q for the quantised caches)  vs  nc_mqa_attention (scalar split-KV)
// Random inputs of the real shapes (24 GDP heads, 16 MQA heads x 256, dense and sparse top-2048). Reports cos / relative L2 / max |diff| and the
// time per call of each side; exit 0 when every case is within its tolerance (the WMMA paths use FP16 operands with FP32 accumulation, the
// references FP32, so the tolerance is the FP16 rounding budget, not bit identity; the golden run decides whether a default flips).
//   ncx v70test [gdp|mqa]      (default: both)      NCX_V70TEST_T=<tokens> changes the long GDP case (default 1024 = the V100 --tmax)
// Included by ncx_main.cu before main().
#if !defined(STRATA_USE_HIP)
namespace v70t {
struct Cmp { double cos = 0, rel = 0, maxd = 0; };
static Cmp cmp(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0, nd = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
        const double d = (double)a[i] - b[i];
        nd += d * d; mx = std::max(mx, std::fabs(d));
    }
    Cmp c;
    c.cos = dot / (std::sqrt(na * nb) + 1e-30);
    c.rel = std::sqrt(nd / (na + 1e-30));
    c.maxd = mx;
    return c;
}
static float bf2f_h(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static std::vector<float> dl_bf16(const bf16* d, size_t n) {
    std::vector<uint16_t> h(n);
    CK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = bf2f_h(h[i]);
    return f;
}
static std::vector<float> dl_f32(const float* d, size_t n) {
    std::vector<float> f(n);
    CK(cudaMemcpy(f.data(), d, n * 4, cudaMemcpyDeviceToHost));
    return f;
}
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float u() { s = s * 1664525u + 1013904223u; return (float)((s >> 8) & 0xffffff) / 16777216.f; }   // [0, 1)
    float sym(float a) { return (u() * 2.f - 1.f) * a; }
};

// ---- BM-V5a ----
static int gdp(int T_long) {
    constexpr int H = 24, FS = 18528, Q_OFF = 0, K_OFF = 3072, V_OFF = 12288, D_OFF = 18432, B_OFF = 18456;
    constexpr size_t WY_CHUNK = 36880;   // gdppp::WY_CHUNK_BYTES (ncx_gdp_prefill.cuh)
    int bad = 0;
    const int Ts[] = {T_long, 100};
    for (int T : Ts) {
        Rng r(777u + (uint32_t)T);
        std::vector<uint16_t> hf((size_t)T * FS);
        for (int t = 0; t < T; ++t) {
            uint16_t* row = &hf[(size_t)t * FS];
            for (int c = 0; c < FS; ++c) {
                float v = r.sym(1.f);
                if (c >= D_OFF && c < B_OFF) v = r.sym(2.f);        // decay logits
                else if (c >= B_OFF) v = r.sym(2.f);                // beta logits
                else if (c < K_OFF) v = r.sym(1.5f) + (c % 7 == 0 ? 0.5f : 0.f);
                (void)Q_OFF; (void)V_OFF;
                row[c] = f2bf(v);
            }
        }
        std::vector<float> hA(H), hdt(H), hs0((size_t)H * 64 * 128);
        for (int h = 0; h < H; ++h) { hA[h] = std::log(1.f + 15.f * r.u()); hdt[h] = r.sym(1.f); }
        for (auto& v : hs0) v = r.sym(0.05f);
        bf16 *df, *o_ref, *o_new, *o_gen;
        float *dA, *ddt, *s_ref, *s_new, *s_gen;
        const size_t no = (size_t)T * H * 64, ns = hs0.size();
        const int n_chunks = (T + 15) / 16;
        const size_t ws_bytes = (size_t)n_chunks * H * WY_CHUNK;
        void* ws = nullptr;
        CK(cudaMalloc(&df, hf.size() * 2));
        CK(cudaMalloc(&o_ref, no * 2)); CK(cudaMalloc(&o_new, no * 2)); CK(cudaMalloc(&o_gen, no * 2));
        CK(cudaMalloc(&dA, H * 4)); CK(cudaMalloc(&ddt, H * 4));
        CK(cudaMalloc(&s_ref, ns * 4)); CK(cudaMalloc(&s_new, ns * 4)); CK(cudaMalloc(&s_gen, ns * 4));
        CK(cudaMalloc(&ws, ws_bytes));
        CK(cudaMemcpy(df, hf.data(), hf.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice));
        auto reset = [&](float* s) { CK(cudaMemcpy(s, hs0.data(), ns * 4, cudaMemcpyHostToDevice)); };
        const float dlb = -1e30f;
        auto run = [&](int variant, float* s, bf16* o) { return ncx::gdp_scan_variant(variant, df, dA, ddt, s, o, ws, ws_bytes, T, H, dlb, nullptr); };
        reset(s_ref); reset(s_new); reset(s_gen);
        const bool ok_ref = run(1, s_ref, o_ref);
        const bool ok_new = run(2, s_new, o_new);
        const bool ok_gen = run(0, s_gen, o_gen);
        CK(cudaDeviceSynchronize());
        if (!ok_ref || !ok_new) {
            std::printf("[SKIP] GDP T=%d: variant unavailable here (ref %d, wy70 %d; both need sm_70)\n", T, ok_ref, ok_new);
            cudaFree(df); cudaFree(o_ref); cudaFree(o_new); cudaFree(o_gen); cudaFree(dA); cudaFree(ddt); cudaFree(s_ref); cudaFree(s_new); cudaFree(s_gen); cudaFree(ws);
            continue;
        }
        const auto oref = dl_bf16(o_ref, no), onew = dl_bf16(o_new, no), ogen = dl_bf16(o_gen, no);
        const auto sref = dl_f32(s_ref, ns), snew = dl_f32(s_new, ns), sgen = dl_f32(s_gen, ns);
        const Cmp co = cmp(oref, onew), cs = cmp(sref, snew), cg = cmp(oref, ogen);
        // timing: 5 calls each, state reset outside the timed region is not needed for speed (the values stay bounded)
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int i = 0; i < 5; ++i) run(1, s_ref, o_ref);
        cudaEventRecord(e1);
        for (int i = 0; i < 5; ++i) run(2, s_new, o_new);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0, ms_new = 0;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_new, e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        const bool pass = co.cos > 0.9995 && co.rel < 3e-2 && cs.cos > 0.9995 && cs.rel < 3e-2;
        bad += !pass;
        std::printf("[%s] GDP WY70 vs scan_prompt_v70, T=%d: out cos=%.7f rel=%.2e max=%.3e | state cos=%.7f rel=%.2e | generic-vs-v70 out cos=%.7f rel=%.2e"
                    " | v70 %.3f ms, wy70 %.3f ms (%.2fx)\n",
                    pass ? "PASS" : "FAIL", T, co.cos, co.rel, co.maxd, cs.cos, cs.rel, cg.cos, cg.rel, ms_ref / 5, ms_new / 5, ms_ref / (ms_new + 1e-9f));
        (void)sgen;
        cudaFree(df); cudaFree(o_ref); cudaFree(o_new); cudaFree(o_gen); cudaFree(dA); cudaFree(ddt); cudaFree(s_ref); cudaFree(s_new); cudaFree(s_gen); cudaFree(ws);
    }
    return bad;
}

// ---- BM-V5b ----
static void quant_row_q8(const float* x, uint8_t* out) {   // 8 blocks x {fp16 d, 32 int8}
    for (int b = 0; b < 8; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.f;
        const __half hd = __float2half(d);
        std::memcpy(out + b * 34, &hd, 2);
        const float dd = __half2float(hd);
        for (int i = 0; i < 32; ++i) {
            const int qv = dd > 0 ? (int)std::lrintf(x[b * 32 + i] / dd) : 0;
            out[b * 34 + 2 + i] = (uint8_t)(int8_t)std::max(-127, std::min(127, qv));
        }
    }
}
static void quant_row_q4(const float* x, uint8_t* out) {   // 8 blocks x {fp16 d, 16 B: low nibble = element e, high = e + 16}
    for (int b = 0; b < 8; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 7.f;
        const __half hd = __float2half(d);
        std::memcpy(out + b * 18, &hd, 2);
        const float dd = __half2float(hd);
        auto q = [&](float v) { const int qv = dd > 0 ? (int)std::lrintf(v / dd) + 8 : 8; return (uint8_t)std::max(0, std::min(15, qv)); };
        for (int e = 0; e < 16; ++e) out[b * 18 + 2 + e] = (uint8_t)(q(x[b * 32 + e]) | (q(x[b * 32 + 16 + e]) << 4));
    }
}
static int mqa() {
    int dev = 0;
    cudaGetDevice(&dev);
    const bool force70 = std::getenv("NCX_V70_FORCE") && std::atoi(std::getenv("NCX_V70_FORCE")) != 0;   // see gdp_scan_variant_impl
    const int smv = (force70 && nc_device_sm_version(dev) >= 70) ? 70 : nc_device_sm_version(dev);
    int bad = 0;
    constexpr int HQ = 16, D = 256, TOPK = 2048;
    struct Case { int T, pos; bool sparse; int fmt; };
    const Case cases[] = {
        {64, 2048, false, 0}, {64, 4096, true, 0},
        {64, 2048, false, 1}, {64, 4096, true, 1},
        {64, 2048, false, 2}, {64, 4096, true, 2},
        {512, 3584, true, 1},
    };
    const char* fname[] = {"BF16", "Q8_0", "Q4_0"};
    for (const Case& c : cases) {
        const int kv_len = c.pos + c.T;
        Rng r(4000u + (uint32_t)(c.T * 7 + c.fmt * 3 + (c.sparse ? 1 : 0)));
        std::vector<uint16_t> hq((size_t)c.T * HQ * D);
        std::vector<float> fk((size_t)kv_len * D), fv((size_t)kv_len * D);
        for (auto& v : hq) v = f2bf(r.sym(0.6f));
        for (auto& v : fk) v = r.sym(0.6f);
        for (auto& v : fv) v = r.sym(0.6f);
        const size_t rb = c.fmt == 0 ? (size_t)D * 2 : (c.fmt == 1 ? 272u : 144u);
        std::vector<uint8_t> hk((size_t)kv_len * rb), hv((size_t)kv_len * rb);
        for (int p = 0; p < kv_len; ++p) {
            if (c.fmt == 0) {
                for (int i = 0; i < D; ++i) {
                    const uint16_t kb = f2bf(fk[(size_t)p * D + i]), vb = f2bf(fv[(size_t)p * D + i]);
                    std::memcpy(&hk[(size_t)p * rb + i * 2], &kb, 2);
                    std::memcpy(&hv[(size_t)p * rb + i * 2], &vb, 2);
                }
            } else if (c.fmt == 1) {
                quant_row_q8(&fk[(size_t)p * D], &hk[(size_t)p * rb]);
                quant_row_q8(&fv[(size_t)p * D], &hv[(size_t)p * rb]);
            } else {
                quant_row_q4(&fk[(size_t)p * D], &hk[(size_t)p * rb]);
                quant_row_q4(&fv[(size_t)p * D], &hv[(size_t)p * rb]);
            }
        }
        std::vector<int32_t> hsp;
        if (c.sparse) {
            hsp.resize((size_t)c.T * TOPK);
            for (int t = 0; t < c.T; ++t) {
                const int max_p = c.pos + t;
                for (int i = 0; i < TOPK; ++i) hsp[(size_t)t * TOPK + i] = (int)(((uint64_t)i * 2654435761u + t) % (uint64_t)(max_p + 1));
            }
        }
        bf16 *dq, *o_ref, *o_new;
        uint8_t *dk, *dv;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        const size_t nq = hq.size();
        const int slots = std::max(c.T, 32);
        CK(cudaMalloc(&dq, nq * 2)); CK(cudaMalloc(&o_ref, nq * 2)); CK(cudaMalloc(&o_new, nq * 2));
        CK(cudaMalloc(&dk, hk.size())); CK(cudaMalloc(&dv, hv.size()));
        CK(cudaMalloc(&dso, (size_t)slots * HQ * D * 4)); CK(cudaMalloc(&dsml, (size_t)slots * HQ * 2 * 4));
        if (c.sparse) { CK(cudaMalloc(&dsp, hsp.size() * 4)); CK(cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice)); }
        CK(cudaMemcpy(dq, hq.data(), nq * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice));
        const NcKvType kt = c.fmt == 0 ? NcKvType::BF16 : (c.fmt == 1 ? NcKvType::Q8_0 : NcKvType::Q4_0);
        auto run_ref = [&]() { nc_mqa_attention(dq, dk, dv, dsp, TOPK, o_ref, dso, dsml, c.pos, c.T, HQ, D, nullptr, nullptr, kt, false); };
        auto run_new = [&]() { return ncx::launch_mqa_prefill_whole_row(dq, dk, dv, dsp, TOPK, o_new, c.pos, c.T, HQ, smv, c.fmt, nullptr); };
        run_ref();
        const bool took = run_new();
        CK(cudaDeviceSynchronize());
        if (!took || smv != 70) {
            std::printf("[SKIP] MQA %s %s T=%d: the sm_70 WMMA kernel did not run here (sm_%d)\n", fname[c.fmt], c.sparse ? "sparse" : "dense", c.T, smv);
        } else {
            const Cmp m = cmp(dl_bf16(o_ref, nq), dl_bf16(o_new, nq));
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            cudaEventRecord(e0);
            for (int i = 0; i < 5; ++i) run_ref();
            cudaEventRecord(e1);
            for (int i = 0; i < 5; ++i) run_new();
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            float ms_ref = 0, ms_new = 0;
            cudaEventElapsedTime(&ms_ref, e0, e1);
            cudaEventElapsedTime(&ms_new, e1, e2);
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            const bool pass = m.cos > 0.9999 && m.maxd < 2e-2;
            bad += !pass;
            std::printf("[%s] MQA WMMA v70 %s %s T=%d kv=%d: cos=%.7f rel=%.2e max=%.3e | scalar %.3f ms, wmma %.3f ms (%.2fx)\n", pass ? "PASS" : "FAIL",
                        fname[c.fmt], c.sparse ? "sparse" : "dense", c.T, kv_len, m.cos, m.rel, m.maxd, ms_ref / 5, ms_new / 5, ms_ref / (ms_new + 1e-9f));
        }
        cudaFree(dq); cudaFree(o_ref); cudaFree(o_new); cudaFree(dk); cudaFree(dv); cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return bad;
}
// ---- BM-N1 kernels (any CUDA card): the exact row-scaled route must be bit-identical to the old conversion where nothing saturates, exact where
// something does, and the audit counts must be right ----
static int n1() {
    int bad = 0;
    const int M = 37, K = 3072, N = 512;
    Rng r(99);
    std::vector<uint16_t> hx((size_t)M * K);
    for (auto& v : hx) v = f2bf((r.u() < 0.5f ? -1.f : 1.f) * (0.01f + 3.f * r.u()));   // |x| >= 0.01: no accidental FP16 subnormals
    // row 5: one value above the FP16 range; row 9: a big row (x 2^20); row 11: tiny nonzero values (subnormal in FP16)
    hx[(size_t)5 * K + 17] = f2bf(1.0e5f);
    for (int k = 0; k < K; ++k) hx[(size_t)9 * K + k] = f2bf(bf2f_h(hx[(size_t)9 * K + k]) * 1048576.f);
    for (int k = 0; k < 8; ++k) hx[(size_t)11 * K + k] = f2bf(1.0e-6f);
    bf16* dx; __half *h_old, *h_new; float *rs, *c, *y0, *y1; unsigned long long* cnt;
    CK(cudaMalloc(&dx, hx.size() * 2)); CK(cudaMalloc(&h_old, hx.size() * 2)); CK(cudaMalloc(&h_new, hx.size() * 2));
    CK(cudaMalloc(&rs, M * 4)); CK(cudaMalloc(&c, (size_t)M * N * 4)); CK(cudaMalloc(&y0, (size_t)M * N * 4)); CK(cudaMalloc(&y1, (size_t)M * N * 4));
    CK(cudaMalloc(&cnt, 3 * 8)); CK(cudaMemset(cnt, 0, 3 * 8));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    ncx::launch_bf16_to_h(dx, h_old, hx.size(), nullptr);
    ncx::launch_bf16_to_h_rowscale(dx, M, K, h_new, rs, nullptr);
    ncx::launch_f16_range_bf16(dx, hx.size(), cnt, nullptr);
    std::vector<uint16_t> a(hx.size()), b(hx.size());
    std::vector<float> hrs(M);
    unsigned long long hc[3];
    CK(cudaMemcpy(a.data(), h_old, a.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), h_new, b.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hrs.data(), rs, M * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hc, cnt, sizeof hc, cudaMemcpyDeviceToHost));
    int rows_diff = 0;
    for (int m = 0; m < M; ++m) {
        const bool scaled = hrs[m] != 1.0f;
        const bool same = std::memcmp(&a[(size_t)m * K], &b[(size_t)m * K], (size_t)K * 2) == 0;
        if (!scaled && !same) ++rows_diff;          // unscaled rows must be bit-identical to k_bf16_to_h
        if (scaled != (m == 5 || m == 9)) ++rows_diff;
        if (scaled) {                               // scaled rows: 2^e * FP16 value == the BF16 value (no saturation left), where FP16 can hold it
            for (int k = 0; k < K; ++k) {
                const float want = bf2f_h(hx[(size_t)m * K + k]);
                const float got = __half2float(*reinterpret_cast<const __half*>(&b[(size_t)m * K + k])) * hrs[m];
                if (std::fabs(got - want) > std::fabs(want) * 1.0e-3f + hrs[m] * 6.0e-8f) { ++rows_diff; break; }
            }
        }
    }
    // saturating: the 1e5 of row 5 and every |x| > 65504 of row 9; subnormal: the 8 tiny values of row 11 (plus any of row 9 below 2^-14: none)
    unsigned long long want_sat = 1;
    for (int k = 0; k < K; ++k) want_sat += std::fabs(bf2f_h(hx[(size_t)9 * K + k])) > 65504.f;
    const bool cnt_ok = hc[0] == want_sat && hc[1] == 8 && hc[2] == 0;
    // slice_out_scaled with rs == 1 for every row must equal slice_out bit for bit
    std::vector<float> hcm((size_t)M * N), ones(M, 1.0f);
    for (auto& v : hcm) v = r.sym(100.f);
    CK(cudaMemcpy(c, hcm.data(), hcm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(rs, ones.data(), M * 4, cudaMemcpyHostToDevice));
    ncx::launch_slice_out_f32(c, M, 256, N, 128, y0, nullptr);
    ncx::launch_slice_out_scaled_f32(c, M, 256, N, 128, rs, nullptr, y1, nullptr);
    std::vector<float> o0((size_t)M * N), o1((size_t)M * N);
    CK(cudaMemcpy(o0.data(), y0, o0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o1.data(), y1, o1.size() * 4, cudaMemcpyDeviceToHost));
    bool slice_ok = true;
    for (int m = 0; m < M && slice_ok; ++m) slice_ok = std::memcmp(&o0[(size_t)m * N + 128], &o1[(size_t)m * N + 128], 256 * 4) == 0;
    const bool pass = rows_diff == 0 && cnt_ok && slice_ok;
    bad += !pass;
    std::printf("[%s] N1 row-scaled FP16: %d bad rows (scales row5=%g row9=%g), audit sat=%llu/%llu sub=%llu/8 nf=%llu, slice_out_scaled(rs=1)==slice_out: %s\n",
                pass ? "PASS" : "FAIL", rows_diff, hrs[5], hrs[9], hc[0], want_sat, hc[1], hc[2], slice_ok ? "yes" : "NO");
    cudaFree(dx); cudaFree(h_old); cudaFree(h_new); cudaFree(rs); cudaFree(c); cudaFree(y0); cudaFree(y1); cudaFree(cnt);
    return bad;
}
}  // namespace v70t

static int cmd_v70test(int argc, char** argv) {
#if defined(_WIN32)
    _putenv_s("NCX_MQA_V70Q", "1");   // read once by the launcher: set before its first call
#else
    setenv("NCX_MQA_V70Q", "1", 1);
#endif
    const std::string which = argc > 2 ? argv[2] : "all";
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp pr{};
    cudaGetDeviceProperties(&pr, dev);
    std::printf("v70test on %s (sm_%d%d)\n", pr.name, pr.major, pr.minor);
    const char* te = std::getenv("NCX_V70TEST_T");
    const int T_long = te ? std::max(32, std::atoi(te)) : 1024;
    int bad = 0;
    if (which == "all" || which == "gdp") bad += v70t::gdp(T_long);
    if (which == "all" || which == "mqa") bad += v70t::mqa();
    if (which == "all" || which == "n1") bad += v70t::n1();
    std::printf("v70test %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
#else
static int cmd_v70test(int, char**) { std::printf("v70test: CUDA only\n"); return 2; }
#endif
