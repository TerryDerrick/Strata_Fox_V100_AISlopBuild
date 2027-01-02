// src/ling32/ling32_wmma70_probe.cuh - BM2-6l: a run-time check of the sm_70 WMMA fragment maps that the BM-V3 tile (ling32_volta.cuh) writes by hand.
//
// Why: PTX does not specify the register layout of a WMMA fragment (it is whatever nvcc lowers wmma.load / wmma.mma to), yet v3_tile fills frag.x[] itself
// (two 16-byte loads per A / B fragment along v3_a_row / v3_b_col) and reads the accumulators in place (v3_acc_r / v3_acc_c).  The maps are the ones run 7 measured
// (docs/bench-results/*run7*/results/wmma-layout.txt), and CuTe's mma_traits_sm70.hpp agrees with them, but a future nvcc could lower WMMA differently and the tile would then
// compute wrong numbers without any error.  The expanded-MLA attention kernel has the same exposure and checks it with mla_exp_probe70_kernel (ling32_mla_exp.cu); this is the
// same idea for V3, kept in its own header so the two files stay independent (ling32_mla_exp.cu is not touched).
//
// What wmma70_probe_warp checks, on every lane of one warp (the host runs it once per device before the first V3 launch and falls back to the default sm_70 path if it fails):
//   1. the fragment sizes V3 assumes: 16 halves for matrix_a / matrix_b, 8 floats for the accumulator (a compile-time constant of mma.h: a static_assert);
//   2. load_matrix_sync agrees with the maps: an A row_major fragment of the 16x16 matrix M[r][c] = 16 r + c holds row v3_a_row(l), element t = column t; a B col_major fragment
//      holds column v3_b_col(l), element t = row (k) t; an accumulator loaded from the same matrix holds (v3_acc_r(l, t), v3_acc_c(l, t));
//   3. the way V3 actually uses them: A and B fragments filled BY HAND (the same uint4 stores v3_tile's load_a / mma_terms make) from two small integer matrices, one mma_sync into a
//      zeroed accumulator and a second one chained on it (V3's k16 chain), then every accumulator element read in place against the exact product computed on the lanes.  The
//      entries are small integers (|A| <= 7, |B| <= 5, 32 terms), so the fp32 sums are exact whatever the tensor core's internal order: any map error shows as a wrong value.
// The second matrix pair of step 3 is the transpose pattern of the first, so a swapped row / column map cannot pass both.
#pragma once

#include "ling32_volta.cuh"

namespace strata::ling32::gpu {
namespace dev {

#if defined(L32_VOLTA_PATH)
// one warp; sm: 4 x 256 halves, mf: 256 floats of shared memory (both 16-byte aligned).  Returns the same verdict on every lane.
__device__ inline bool wmma70_probe_warp(int lane, __half* sm, float* mf) {
    using namespace nvcuda;
    __half* mi = sm;          // M[r][c] = 16 r + c (exact in fp16)
    __half* ma = sm + 256;    // A of step 3, row-major [m][k]
    __half* mb = sm + 512;    // B of step 3, stored [n][k] (column-major, the way V3 holds the token tiles)
    __half* mb2 = sm + 768;   // B of the chained second MMA, [n][k]
    auto av = [](int m, int k) { return ((m * 5 + k * 3) % 15) - 7; };    // |.| <= 7
    auto bv = [](int k, int n) { return ((k * 7 + n * 2) % 11) - 5; };    // |.| <= 5
    auto bv2 = [](int k, int n) { return ((n * 7 + k * 2) % 11) - 5; };   // the transposed pattern
    for (int e = lane; e < 256; e += 32) {
        const int r = e >> 4, c = e & 15;
        mi[e] = __int2half_rn(e);
        ma[e] = __int2half_rn(av(r, c));
        mb[e] = __int2half_rn(bv(c, r));    // mb[n][k] = B[k][n]
        mb2[e] = __int2half_rn(bv2(c, r));
    }
    __syncwarp();
    bool ok = true;
    {   // 1 + 2: sizes and load_matrix_sync against the maps
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        static_assert(decltype(fa)::num_elements == 16 && decltype(fb)::num_elements == 16 && decltype(fc)::num_elements == 8, "the fragment sizes V3 assumes");
        wmma::load_matrix_sync(fa, mi, 16);
        wmma::load_matrix_sync(fb, mi, 16);   // col_major: element (k, n) at mi[16 n + k] = 16 n + k
#pragma unroll
        for (int t = 0; t < 16; ++t) ok = ok && __half2int_rn(fa.x[t]) == v3_a_row(lane) * 16 + t;
#pragma unroll
        for (int t = 0; t < 16; ++t) ok = ok && __half2int_rn(fb.x[t]) == v3_b_col(lane) * 16 + t;
        for (int e = lane; e < 256; e += 32) mf[e] = static_cast<float>(e);
        __syncwarp();
        wmma::load_matrix_sync(fc, mf, 16, wmma::mem_row_major);
#pragma unroll
        for (int t = 0; t < 8; ++t) ok = ok && fc.x[t] == static_cast<float>(v3_acc_r(lane, t) * 16 + v3_acc_c(lane, t));
    }
    {   // 3: hand-filled fragments (V3's stores), chained mma_sync, accumulators read in place
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb, fb2;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        const __half* ar = ma + v3_a_row(lane) * 16;
        const __half* br = mb + v3_b_col(lane) * 16;
        const __half* br2 = mb2 + v3_b_col(lane) * 16;
        reinterpret_cast<uint4*>(&fa.x[0])[0] = *reinterpret_cast<const uint4*>(ar);
        reinterpret_cast<uint4*>(&fa.x[0])[1] = *reinterpret_cast<const uint4*>(ar + 8);
        reinterpret_cast<uint4*>(&fb.x[0])[0] = *reinterpret_cast<const uint4*>(br);
        reinterpret_cast<uint4*>(&fb.x[0])[1] = *reinterpret_cast<const uint4*>(br + 8);
        reinterpret_cast<uint4*>(&fb2.x[0])[0] = *reinterpret_cast<const uint4*>(br2);
        reinterpret_cast<uint4*>(&fb2.x[0])[1] = *reinterpret_cast<const uint4*>(br2 + 8);
        wmma::fill_fragment(acc, 0.0f);
        wmma::mma_sync(acc, fa, fb, acc);
        wmma::mma_sync(acc, fa, fb2, acc);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int m = v3_acc_r(lane, t), n = v3_acc_c(lane, t);
            int ref = 0;
#pragma unroll
            for (int k = 0; k < 16; ++k) ref += av(m, k) * (bv(k, n) + bv2(k, n));
            ok = ok && acc.x[t] == static_cast<float>(ref);
        }
    }
    return __all_sync(0xFFFFFFFFu, ok);
}
#endif

}  // namespace dev
}  // namespace strata::ling32::gpu
