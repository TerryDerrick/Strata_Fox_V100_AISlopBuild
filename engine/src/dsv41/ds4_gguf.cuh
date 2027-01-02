// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_gguf.cuh - a GGUF's weights on the device for maya-ds4 (unsloth's DeepSeek-V4.1-Flash-1017 GGUFs,
// tools/ds4/pack_gguf.py): the dense matrices in BF16 and the routed experts in MXFP4.  They stand in for
// strata::dsv41k::exl3's matrices and experts (an x3::Mat with fmt kFmtBF16, an x3::ExpertLayout with fmt kFmtMXFP4)
// with the same arguments and the same results' layout, so the engine's paths (decode, verify windows, chunked prompts,
// tensor parallel) take either format.
//
// MXFP4 is ggml's block_mxfp4: 32 values in 17 bytes, an E8M0 scale e then 16 bytes of E2M1 codes - value j of the
// block in byte j's low nibble (j < 16) or byte j - 16's high nibble, worth kvalues[code] * 2^(e - 128) with kvalues
// {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} (the E2M1 values doubled).  A matrix is [out][in / 32] blocks
// (row r = output r), as the GGUF stores it, so an expert's blob is its gate, up and down matrices one after another.
// Every product is an F32 sum of exactly dequantised weights times F32 activations, and a window's entry gets the bits
// the token path gives it (the same kernel, the same order).
#pragma once

#include "strata/dsv41/exl3.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace strata::ds4::gguf {

namespace x3 = strata::dsv41k::exl3;

constexpr int kFmtBF16 = 1;    // x3::Mat::fmt
constexpr int kFmtMXFP4 = 2;   // x3::ExpertLayout::fmt (and an expert's matrix as an x3::Mat)
constexpr int kFmtQ8_0 = 3;    // x3::Mat::fmt: ggml's Q8_0, an FP16 scale and 32 int8 in 34 bytes (UD-Q4_K_XL's dense)
constexpr int kFmtGG = 4;      // x3::Mat::fmt: ggml's low-bit block type m.K (ds4_iq.cuh's: IQ2_XXS ..
                               // Q4_K), [n][k / 256]
constexpr int kFmtFP8 = 5;     // x3::Mat::fmt: the official checkpoint's FP8 trunk (tools/ds4/official_to_gguf.py's
                               // GGUF type 200 "MXFP8" rows): raw = E4M3 codes [n][ld], sc = ue8m0 scales [n][sld] (one a
                               // 32 codes of a row: the 32x32 block's scale on each of its rows), flags in m.K (below)
constexpr int kFmtQ8_0P = 6;   // x3::Mat::fmt: BM2-7d, a kFmtQ8_0 matrix repacked at load (DS4_Q8_PACK36=1): 36-byte blocks,
                               // the 32 int8 at bytes 0-31 (4-byte aligned), the FP16 scale at bytes 32-33, two zero bytes
constexpr int kMxBlock = 32, kMxBytes = 17, kQ8Bytes = 34, kQ8PBytes = 36;
constexpr int kMx8Bytes = 33;    // a GGUF MXFP8 block: [ue8m0 scale][32 E4M3 codes]
constexpr int kTypeMXFP4 = 39;   // ggml's type id
constexpr int kTypeMXFP8 = 200;  // Strata-private GGUF type (official_to_gguf.py), loaded as dtype "MXFP8"

// kFmtFP8's m.K flags (set by the loader from the matrix's scales and codes, ds4_model.cu mat_fp8):
//   kFp8F16Exact: every weight (E4M3 value times its power-of-two scale) is an FP16 value - the prefill may decode the
//                 matrix to FP16 rows (rows()) and take cuBLAS / the FP16 WMMA GEMM with no rounding of a weight.  True
//                 when each block's exponent is within [-15, 7] (E4M3's values are multiples of 2^-9 below 448: times
//                 2^-15 .. 2^7 they stay multiples of FP16's 2^-24 below 65504), or when the codes of the blocks outside
//                 that range happen to fit.
//   kFp8Tile32:   the scales are uniform over each aligned group of 32 rows (the official 32x32 blocks) - what the exact
//                 FP8 WMMA GEMM (fp8_gemm) needs to scale a warp's 32 outputs by one number a k block.
constexpr int kFp8F16Exact = 1, kFp8Tile32 = 2;

/// How the prefill multiplies an FP8 matrix: DS4_FP8_PREFILL=auto (default: decoded FP16 rows + the usual GEMM where the
/// weights are FP16-exact, fp8_gemm elsewhere), exact (fp8_gemm for every FP8 matrix: the A/B of the two), f16 (decoded
/// FP16 rows for every FP8 matrix, rounding the weights that do not fit: a diagnostic only).
/// (Inline, read once: the SYCL build compiles ds4_model.cu against this header with a gguf layer of its own.)
inline int fp8_prefill_mode() {   // 0 auto, 1 exact, 2 f16
    static const int mode = [] {
        const char* v = std::getenv("DS4_FP8_PREFILL");
        if (v == nullptr || *v == 0 || std::strcmp(v, "auto") == 0) return 0;
        if (std::strcmp(v, "exact") == 0) return 1;
        if (std::strcmp(v, "f16") == 0) return 2;
        std::fprintf(stderr, "ds4: DS4_FP8_PREFILL=%s unknown (auto | exact | f16): auto\n", v);
        return 0;
    }();
    return mode;
}
/// Whether the prefill may decode m to FP16 rows (gg::rows + a library GEMM) - always for the other formats.
inline bool fp8_predecodable(const x3::Mat& m) {
    if (m.fmt != kFmtFP8) return true;
    const int mode = fp8_prefill_mode();
    return mode == 2 || (mode == 0 && (m.K & kFp8F16Exact) != 0);
}
/// y[r][c] = sum over 32-wide k blocks b of scale(c, b) * (sum_j x16[r][32 b + j] * E4M3(c, 32 b + j)) (+ beta y), r < rows,
/// c < m.n: the FP8 matrix's exact product - each block's FP16 products summed in F32, then scaled in F32 (a power of two:
/// exact), never a scaled weight in FP16.  WMMA (sm_70+, kFp8Tile32 matrices) or a plain F32 kernel (any other device
/// or matrix).  False (printed) when m is not an FP8 matrix or the launch fails.
bool fp8_gemm(const x3::Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s);
/// (tests) 0: fp8_gemm picks (WMMA where it can), 1: always the plain F32 kernel.
void fp8_gemm_force_simt(bool on);

/// Bytes of an MXFP4 row of k values (k % 32 == 0), and of a matrix of n such rows.
__host__ __device__ inline size_t mx_row_bytes(int64_t k) { return (size_t) (k / kMxBlock) * kMxBytes; }
__host__ __device__ inline size_t mx_bytes(int64_t n, int64_t k) { return (size_t) n * mx_row_bytes(k); }
__host__ __device__ inline size_t q8_row_bytes(int64_t k) { return (size_t) (k / 32) * kQ8Bytes; }
__host__ __device__ inline size_t q8p_row_bytes(int64_t k) { return (size_t) (k / 32) * kQ8PBytes; }

/// BM2-7d: nb Q8_0 blocks (34 bytes: FP16 scale, 32 int8) -> kFmtQ8_0P blocks (36 bytes: the 32 int8, the scale, two zero bytes),
/// host memory; the same bytes moved, so every kernel reads the same weights.
inline void q8_repack36(const uint8_t* src, size_t nb, uint8_t* dst) {
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* s = src + b * kQ8Bytes;
        uint8_t* d = dst + b * kQ8PBytes;
        std::memcpy(d, s + 2, 32);
        d[32] = s[0];
        d[33] = s[1];
        d[34] = 0;
        d[35] = 0;
    }
}
/// BM2-7d: whether the Q8_0 dense matrices loaded onto device `dev` are repacked to kFmtQ8_0P: DS4_Q8_PACK36=1 (off by default)
/// on a CUDA device of compute capability 7.x (the V100 the aligned loads were made for; the sm_120 dense kernels, Metal, HIP and
/// SYCL only read kFmtQ8_0).  Every CUDA reader of these matrices - mv's Q8_0 kernels, rows (the chunk path's dequantisation),
/// view - takes both formats; the CPU lane reads the model file, never these device copies.  Costs 36 / 34 of their VRAM (+5.9 %).
bool q8_pack36(int dev);

/// A GGUF expert layer (x3::ExpertLayout::fmt kFmtMXFP4: block-quantized experts read in place) keeps each role's ggml
/// type in lay.K[r] (r: gate, up, down; 0 = MXFP4): MXFP4 takes these kernels, the low-bit types ds4_iq.cuh's
/// (gate and up of one type).  Roles of one layer may differ (down of another type); MXFP4 and a low-bit type do not
/// mix.
inline int expert_type(const x3::ExpertLayout& l, int r) { return l.K[r] == 0 ? kTypeMXFP4 : l.K[r]; }
inline bool mx_experts(const x3::ExpertLayout& l) {
    return expert_type(l, 0) == kTypeMXFP4 && expert_type(l, 1) == kTypeMXFP4 && expert_type(l, 2) == kTypeMXFP4;
}
/// Bytes of a row of k values of an expert type (0: not one the device kernels take, or k not whole blocks).
size_t type_row_bytes(int type, int64_t k);
/// Values a block of an expert type (32: MXFP4, 256: the low-bit ones; 0: neither).
int type_block(int type);
/// The type's name (ggml's), "?" when unknown.
const char* type_name(int type);
/// Whether the device kernels take this type (MXFP4 is its own path; the i-quants and K-quants ds4_iq.cu instantiates).
/// A false here with a layout known to type_row_bytes() means the CPU lane reads it and it must not enter the VRAM tier.
bool type_on_device(int type);
/// Whether the *chunk* path's expert tile GEMM (ds4_mm.metal on Metal) takes this type.  IQ1_M has a matvec kernel on
/// Metal but no tile kernel there, so a prompt in chunks would stream it to the GPU and stop; false here means the
/// prompts must run in windows instead (ds4_model.cu switches, and says so).
bool type_on_chunk(int type);

/// The per-stream scratch of the MXFP4 experts on the current device (once per stream, as x3::prepare).
bool prepare(cudaStream_t s);

/// x3::mv's contract for GGUF matrices (F32 activations): each job's m->fmt kFmtBF16 (raw = BF16 [n][ld], ld values a
/// row), kFmtMXFP4 (raw = MXFP4 [n][k / 32] blocks, ld bytes a row; 0: mx_row_bytes(k)) - an expert's matrix in VRAM -,
/// kFmtQ8_0 (raw = Q8_0 [n][k / 32] blocks, ld bytes a row; 0: q8_row_bytes(k); kFmtQ8_0P: the same in 36-byte blocks) or kFmtFP8 (raw = E4M3 [n][ld] bytes,
/// sc = ue8m0 [n][sld]: each 32-code block's F32 dot scaled in F32).
bool mv(const x3::MvJob* jobs, int n, cudaStream_t s);
/// The columns [c0, c0 + nc) of such a matrix: its rows c0 .. c0 + nc - 1, a contiguous range.
x3::Mat view(const x3::Mat& m, int c0, int nc);
/// x3::reconstruct_rows' layout from a BF16 or Q8_0 (either block layout) matrix: dst[r][c] = W[c][r] (n rows of k values), F16 or BF16
/// bits (a Q8_0 weight rounded to them).
void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s);

/// x3::moe_gate_up / moe_down / win_experts / set_gate_up / set_down for a GGUF's experts (lay.fmt == kFmtMXFP4; the
/// roles' types in lay.K, see expert_type).
void moe_gate_up(const x3::MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const x3::MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);
bool win_experts(const x3::WinArgs& a, cudaStream_t s);
bool win_experts_compute(const x3::WinArgs& a, cudaStream_t s, bool quant_x = true);
void win_experts_finish(const x3::WinArgs& a, cudaStream_t s);
void set_gate_up(const x3::SetArgs& a, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s);
void set_down(const x3::SetArgs& a, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s);
/// (tests, BM-V4b) the sm_70 MXFP4 set kernels: -1 the DS4_MOE884 rule, 0 off (mx_set_tc_kernel), 1 on where the device and build have
/// them; returns whether that mode can run here (mode 1 on anything but a 7.0 device with sm_70 code: false)
bool moe884_force(int mode);
/// (tests, BM2-6d) the sm_70 WMMA fragment probe on the current device: its bits (1 matrix_a row_major, 2 matrix_b col_major, 4 the
/// F32 accumulator; mx_set_tc70_kernel needs 1 | 2), or -1 when this is not a 7.0 device with sm_70 code for the kernel
int moe884_probe();

/// (tests) rows of k values (k % 256 == 0, rows k apart) rounded as the CPU lane rounds a low-bit expert's activations
/// (ggml's Q8_K): q[r][k] int8 and d[r][k / 32] (each 256's scale in its eight 32-blocks) - what the low-bit experts'
/// kernels take (unless DS4_IQ_Q8K=0)
void act_q8k(const float* x, int rows, int k, int8_t* q, float* d, cudaStream_t s);

/// Launch failures of these kernels since the process started (each is also printed).
int launch_errors();

}  // namespace strata::ds4::gguf
