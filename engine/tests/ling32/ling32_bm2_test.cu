// tests/ling32/ling32_bm2_test.cu - batch 2 (docs/v100-bigmodels/batch2-ling32.md): the bit-identity checks of the BM2 items that need no model file.
//   ling32_bm2_test            (any CUDA device; the numbers are printed so the V100 run can be compared with others)
//
//   BM2-5l  the LOP3 S4_K decode (ling32_dev.cuh decode8_s4_lop3, used by the BM-V3 tile) against load_w8<4> + decode8_int<4>: every one of the 2^32 payload words, i.e. every
//           byte value in every byte position with every neighbour, must give the same 8 fp16 bit patterns.
//   BM2-7l  the packed (aligned) form of the S4 / S5 / S6 expert slabs: pack_expert_region against a host model of the layout, the host unpack helper, and every GPU reader of the
//           expert slabs on packed vs file-layout copies of the same random slabs at the real shapes (D 2560, I 768), bit for bit: moe_gu / moe_dn (float and Q8 activations),
//           moe_experts_fused, a slab table mixing packed and unpacked slabs, and the grouped tensor-core tiles (tc_mode 0 / 2, tile widths 16 / 32, BM-V3 on cc 7.0).
#include "ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
// random S_K superblocks with finite scales (the ling32_v3_test generator)
void fill_sk(uint8_t* p, size_t nsb, int code, std::mt19937& rng) {
    for (size_t i = 0; i < nsb * sbytes(code); ++i) p[i] = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> dd(1e-3f, 3e-2f);
    for (size_t i = 0; i < nsb; ++i) {
        const __half d = __float2half(dd(rng));
        std::memcpy(p + i * sbytes(code), &d, 2);
        for (int g = 0; g < 4; ++g) p[i * sbytes(code) + 2 + g] = static_cast<uint8_t>(32 + rng() % 224);
    }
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

    std::printf("[BM2-7l: row_dot over packed S4/S5/S6 expert slabs vs the file layout, bit for bit (decode kernels, fused kernel, grouped tensor-core tiles)]\n");
    {
        // the real routed-expert shapes (D 2560, I 768: K = 2560 / 768 -> 10 / 3 superblocks per row, so row starts alternate between 4-aligned and 2-aligned addresses), mixed codes,
        // one S8 down matrix (stays in the file layout) and one slab at an odd offset (stays in the file layout: the kernels must tell it apart)
        const int D = 2560, I = 768, E = 12, top_k = 8;
        const int gu_codes[6] = {4, 5, 6, 4, 6, 5}, dn_codes[6] = {5, 4, 6, 8, 4, 6};
        std::vector<ExpertDesc> descs(E);
        size_t total = 0;
        for (int e = 0; e < E; ++e) {
            const int gc = gu_codes[e % 6], dc = dn_codes[e % 6];
            const size_t gu_b = size_t(2 * I) * (D / 256) * sbytes(gc), dn_b = size_t(D) * (I / 256) * sbytes(dc);
            const size_t body = 2 * I + gu_b + dn_b;
            const size_t off = total + (e == 7 ? 1 : 0);   // expert 7: an odd slab address
            descs[e] = ExpertDesc{off, gc, dc, int(2 * I + gu_b), int(body)};
            total = (off + body + 255) / 256 * 256;
        }
        std::mt19937 rng(20270103);
        std::vector<uint8_t> h(total);
        for (auto& b : h) b = static_cast<uint8_t>(rng());
        for (int e = 0; e < E; ++e) {
            uint8_t* sl = h.data() + descs[e].off;
            for (int i = 0; i < I; ++i) { const __half v = __float2half(1.0f + (rng() & 7) / 8.0f); std::memcpy(sl + 2 * i, &v, 2); }
            fill_sk(sl + 2 * I, size_t(2 * I) * (D / 256), descs[e].gu_code, rng);
            fill_sk(sl + descs[e].dn_off, size_t(D) * (I / 256), descs[e].dn_code, rng);
        }
        uint8_t *d_plain, *d_pk;
        ExpertDesc* dd;
        CK(cudaMalloc(&d_plain, h.size()));
        CK(cudaMalloc(&d_pk, h.size()));
        CK(cudaMemcpy(d_plain, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pk, h.data(), h.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dd, E * sizeof(ExpertDesc)));
        CK(cudaMemcpy(dd, descs.data(), E * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
        const long long npk = pack_expert_region(d_pk, h.size(), descs.data(), descs.size(), D, I, 0);
        CK(cudaDeviceSynchronize());
        // expected: every S4/5/6 matrix of an even-address slab (experts other than 7): gate/up always, down unless S8
        long long want = 0;
        for (int e = 0; e < E; ++e) if (e != 7) want += 1 + (descs[e].dn_code != 8);
        check(npk == want, "pack_expert_region packed " + std::to_string(npk) + " matrices (expected " + std::to_string(want) + ")");
        {   // the packed bytes against an independent host model of the layout, and nothing outside the packed matrices moved
            std::vector<uint8_t> got(h.size());
            CK(cudaMemcpy(got.data(), d_pk, got.size(), cudaMemcpyDeviceToHost));
            std::vector<uint8_t> ref = h;
            for (int e = 0; e < E; ++e) {
                if (e == 7) continue;
                auto pack_mat = [&](size_t off, int code, size_t nsbt) {
                    if (code < 4 || code > 6) return;
                    const int B = sbytes(code), P = B - 6;
                    for (size_t i = 0; i < nsbt; ++i) {
                        const size_t o = off + i * B;
                        const bool a2 = ((reinterpret_cast<uintptr_t>(d_pk) + o) & 2) != 0;
                        uint8_t tmp[262];
                        std::memcpy(tmp, h.data() + o, B);
                        uint8_t* dst = ref.data() + o;
                        // packed: payload at the 4-aligned position, the fp16 D in the two bytes left over, the 4 group scales last
                        std::memcpy(dst + (a2 ? 2 : 0), tmp + 6, P);
                        std::memcpy(dst + (a2 ? 0 : P), tmp, 2);
                        std::memcpy(dst + P + 2, tmp + 2, 4);
                    }
                };
                pack_mat(descs[e].off + 2 * I, descs[e].gu_code, size_t(2 * I) * (D / 256));
                pack_mat(descs[e].off + descs[e].dn_off, descs[e].dn_code, size_t(D) * (I / 256));
            }
            size_t diff = 0;
            for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != got[i];
            check(diff == 0, "packed bytes == the host model of the layout (" + std::to_string(diff) + " bytes differ)");
            // the host unpack helper (the tier store's TIER_CHECK path) restores the file bytes of every packed slab
            size_t udiff = 0;
            for (int e = 0; e < E; ++e) {
                std::vector<uint8_t> sl(got.begin() + descs[e].off, got.begin() + descs[e].off + descs[e].body_bytes);
                sk_unpack_slab_host(sl.data(), reinterpret_cast<uintptr_t>(d_pk) + descs[e].off, descs[e], D, I);
                udiff += std::memcmp(sl.data(), h.data() + descs[e].off, sl.size()) != 0;
            }
            check(udiff == 0, "sk_unpack_slab_host restores the file bytes (" + std::to_string(udiff) + " slabs differ)");
        }
        uintptr_t lo = 0, hi = 0;
        expert_pack_range(lo, hi);
        check(lo == reinterpret_cast<uintptr_t>(d_pk) && hi == lo + h.size(), "the packed region is registered");
        // decode kernels: every expert once per 8-expert set, float and Q8 activations, gate/up and down; the same token / pair inputs on both copies
        const int nsets = 3;
        std::vector<int> idx(size_t(nsets) * top_k);
        for (int i = 0; i < nsets * top_k; ++i) idx[i] = (i * 5) % E;
        std::vector<float> hx(D), hact(size_t(top_k) * I);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : hx) v = nd(rng);
        for (auto& v : hact) v = nd(rng) * 0.1f;
        int *didx, *ctr;
        float *x, *act, *gu, *ye, *gu2, *ye2;
        void *xq, *aq;
        CK(cudaMalloc(&didx, idx.size() * 4));
        CK(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&ctr, 32 * 4));
        CK(cudaMemset(ctr, 0, 32 * 4));
        CK(cudaMalloc(&x, D * 4));
        CK(cudaMemcpy(x, hx.data(), D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&act, hact.size() * 4));
        CK(cudaMemcpy(act, hact.data(), hact.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&xq, size_t(D / 64) * sizeof(Q8Blk)));
        CK(cudaMalloc(&aq, size_t(top_k) * (I / 64) * sizeof(Q8Blk)));
        quant_q8(x, static_cast<Q8Blk*>(xq), 1, D, false, 0);
        quant_q8(act, static_cast<Q8Blk*>(aq), top_k, I, false, 0);
        CK(cudaMalloc(&gu, size_t(top_k) * 2 * I * 4)); CK(cudaMalloc(&ye, size_t(top_k) * D * 4));
        CK(cudaMalloc(&gu2, size_t(top_k) * 2 * I * 4)); CK(cudaMalloc(&ye2, size_t(top_k) * D * 4));
        auto fetch = [&](float* p, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; };
        auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) { size_t n = 0; for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0; return n; };
        size_t dgu = 0, dye = 0, dguq = 0, dyeq = 0, dfg = 0, dfy = 0;
        for (int set = 0; set < nsets; ++set) {
            const int* ip = didx + set * top_k;
            for (int q8 = 0; q8 < 2; ++q8) {
                moe_gu(d_plain, dd, 0, ip, 1, top_k, E, D, I, q8 ? xq : static_cast<const void*>(x), q8 != 0, gu, 0, nullptr);
                moe_dn(d_plain, dd, 0, ip, 1, top_k, E, D, I, q8 ? aq : static_cast<const void*>(act), q8 != 0, ye, 0, nullptr);
                moe_gu(d_pk, dd, 0, ip, 1, top_k, E, D, I, q8 ? xq : static_cast<const void*>(x), q8 != 0, gu2, 0, nullptr);
                moe_dn(d_pk, dd, 0, ip, 1, top_k, E, D, I, q8 ? aq : static_cast<const void*>(act), q8 != 0, ye2, 0, nullptr);
                CK(cudaDeviceSynchronize());
                const size_t a = ndiff(fetch(gu, size_t(top_k) * 2 * I), fetch(gu2, size_t(top_k) * 2 * I)), b = ndiff(fetch(ye, size_t(top_k) * D), fetch(ye2, size_t(top_k) * D));
                (q8 ? dguq : dgu) += a;
                (q8 ? dyeq : dye) += b;
            }
            if (moe_experts_fused_ok(top_k, D, I)) {
                moe_experts_fused(d_plain, dd, 0, ip, top_k, D, I, x, 7.0f, true, gu, ye, ctr, nullptr, 0);
                moe_experts_fused(d_pk, dd, 0, ip, top_k, D, I, x, 7.0f, true, gu2, ye2, ctr, nullptr, 0);
                CK(cudaDeviceSynchronize());
                dfg += ndiff(fetch(gu, size_t(top_k) * 2 * I), fetch(gu2, size_t(top_k) * 2 * I));
                dfy += ndiff(fetch(ye, size_t(top_k) * D), fetch(ye2, size_t(top_k) * D));
            }
        }
        check(dgu == 0 && dye == 0, "moe_gu / moe_dn float activations: packed == file layout (" + std::to_string(dgu) + " / " + std::to_string(dye) + " differ)");
        check(dguq == 0 && dyeq == 0, "moe_gu / moe_dn Q8 activations: packed == file layout (" + std::to_string(dguq) + " / " + std::to_string(dyeq) + " differ)");
        check(dfg == 0 && dfy == 0, "moe_experts_fused: packed == file layout (" + std::to_string(dfg) + " / " + std::to_string(dfy) + " differ)");
        {   // the slab table path (tier store): table entries pointing into the packed region and outside it
            std::vector<const uint8_t*> tab(E);
            for (int e = 0; e < E; ++e) tab[e] = ((e & 1) ? d_pk : d_plain) + descs[e].off;
            const uint8_t** dtab;
            CK(cudaMalloc(&dtab, E * sizeof(void*)));
            CK(cudaMemcpy(dtab, tab.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
            size_t dt = 0;
            for (int set = 0; set < nsets; ++set) {
                const int* ip = didx + set * top_k;
                moe_gu(d_plain, dd, 0, ip, 1, top_k, E, D, I, x, false, gu, 0, nullptr);
                moe_gu(nullptr, dd, 0, ip, 1, top_k, E, D, I, x, false, gu2, 0, dtab);
                moe_dn(d_plain, dd, 0, ip, 1, top_k, E, D, I, act, false, ye, 0, nullptr);
                moe_dn(nullptr, dd, 0, ip, 1, top_k, E, D, I, act, false, ye2, 0, dtab);
                CK(cudaDeviceSynchronize());
                dt += ndiff(fetch(gu, size_t(top_k) * 2 * I), fetch(gu2, size_t(top_k) * 2 * I)) + ndiff(fetch(ye, size_t(top_k) * D), fetch(ye2, size_t(top_k) * D));
            }
            check(dt == 0, "slab table mixing packed and file-layout slabs == file layout (" + std::to_string(dt) + " differ)");
            cudaFree(dtab);
        }
        {   // the grouped tensor-core tiles (prefill) read the packed region too: tc_mode 0 and 2, tile widths 16 / 32, BM-V3 on and off where it applies
            for (int N : {24, 150}) {
                const int P = N * top_k;
                std::vector<int> pidx(P);
                for (int t = 0; t < N; ++t) {
                    std::vector<int> perm(E);
                    for (int e = 0; e < E; ++e) perm[e] = e;
                    for (int k = 0; k < top_k; ++k) { std::swap(perm[k], perm[k + rng() % (E - k)]); pidx[t * top_k + k] = perm[k]; }
                }
                std::vector<float> hxx(size_t(N) * D), haa(size_t(P) * I);
                for (auto& v : hxx) v = nd(rng);
                for (auto& v : haa) v = nd(rng) * 0.1f;
                int* dpidx;
                float *dxx, *daa, *g1, *g2, *y1, *y2;
                CK(cudaMalloc(&dpidx, P * 4));
                CK(cudaMemcpy(dpidx, pidx.data(), P * 4, cudaMemcpyHostToDevice));
                CK(cudaMalloc(&dxx, hxx.size() * 4));
                CK(cudaMemcpy(dxx, hxx.data(), hxx.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMalloc(&daa, haa.size() * 4));
                CK(cudaMemcpy(daa, haa.data(), haa.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMalloc(&g1, size_t(P) * 2 * I * 4)); CK(cudaMalloc(&g2, size_t(P) * 2 * I * 4));
                CK(cudaMalloc(&y1, size_t(P) * D * 4)); CK(cudaMalloc(&y2, size_t(P) * D * 4));
                MoeTcWork w;
                moe_tc_alloc(w, P, E);
                set_moe_max_code(8);
                for (int v3 : {0, 2}) {
                    for (int mode : {0, 2}) {
                        g_volta_v3 = v3;
                        g_tc_mode = mode;
                        moe_tc_route(w, dpidx, P, 0);
                        moe_tc_gu(w, d_plain, dd, 0, nullptr, P, top_k, D, I, dxx, g1, 0);
                        moe_tc_dn(w, d_plain, dd, 0, nullptr, P, top_k, D, I, daa, y1, 0);
                        moe_tc_gu(w, d_pk, dd, 0, nullptr, P, top_k, D, I, dxx, g2, 0);
                        moe_tc_dn(w, d_pk, dd, 0, nullptr, P, top_k, D, I, daa, y2, 0);
                        CK(cudaDeviceSynchronize());
                        const size_t a = ndiff(fetch(g1, size_t(P) * 2 * I), fetch(g2, size_t(P) * 2 * I)), b = ndiff(fetch(y1, size_t(P) * D), fetch(y2, size_t(P) * D));
                        check(a == 0 && b == 0, "moe_tc N " + std::to_string(N) + " tc_mode " + std::to_string(mode) + (volta_v3_active() ? " (BM-V3 tile)" : v3 ? " (V3 n/a: default tile)" : "") +
                                                    ": packed == file layout (" + std::to_string(a) + " / " + std::to_string(b) + " differ)");
                    }
                }
                g_volta_v3 = 0;
                g_tc_mode = 0;
                moe_tc_free(w);
                cudaFree(dpidx); cudaFree(dxx); cudaFree(daa); cudaFree(g1); cudaFree(g2); cudaFree(y1); cudaFree(y2);
            }
        }
        clear_expert_pack_range(d_pk);
        expert_pack_range(lo, hi);
        check(lo == hi, "the registration is cleared");
        cudaFree(didx); cudaFree(ctr); cudaFree(x); cudaFree(act); cudaFree(xq); cudaFree(aq); cudaFree(gu); cudaFree(ye); cudaFree(gu2); cudaFree(ye2);
        cudaFree(d_plain); cudaFree(d_pk); cudaFree(dd);
    }

    std::printf(g_fail ? "ling32_bm2_test: %d FAILED\n" : "ling32_bm2_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
