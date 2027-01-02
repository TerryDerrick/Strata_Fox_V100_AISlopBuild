# External reference sources for the sm_70 comparisons

These are copies of the specific upstream files that [EXTERNAL_COMPARISON.md](../EXTERNAL_COMPARISON.md) studied, kept so the
comparisons can be checked and acted on without searching for them again.

- **They are references only.** Nothing here is built, nothing includes them, and no Fox code was copied from them.
- They keep their upstream bytes and line endings, as fetched on 2027-01-02. `.gitattributes` marks them `-text` and vendored.
- Each folder carries its project's licence file. All of them are permissive (MIT, Apache-2.0, BSD-3).
  - If code from here ever goes into Fox, keep the licence header and notice, and say so in the commit.
  - **1CatAI's projects (MITNC, the no-Claude licence) are deliberately not here.**
- **Not included:** the LMSYS SGLang blog (no licence stated), the llama.cpp discussions (web pages), and the FlashMoE / ProMoE
  papers (arXiv licence, no reuse rights). Their links are in EXTERNAL_COMPARISON.md.
- **File names:** where a name is flattened (`include_cute_arch_mma_sm70.hpp` is `include/cute/arch/mma_sm70.hpp`), the
  underscores stand for the upstream path separators.

## decode-gemv/: comparison 1 (decode GEMVs)

| Folder | Source | Licence | Files | Supports |
| --- | --- | --- | --- | --- |
| `llama.cpp/` | ggml-org/llama.cpp, master `d8a3455` (2027-01-02); the PR #29753 diff (merge `42d958167a`) | MIT | `mmvq.cu`, `mmvq.cuh`, `mmvq-config.cuh`, **`mmvq-config-volta.cuh`** (the Volta launch table: threads, rows, vdr per type and ncols), `mmvq-config-turing.cuh`, `vecdotq.cuh` (the q8_1 dot products), `common.cuh`, `pr29753-volta-to-turing-table.diff` | "Start here" #4 (the bit-exact 2-warp Volta MMVQ), and the core `native_mmvq.cu` launch-table sweep. Compare `mmvq-config-volta.cuh` with our Volta table (`native_mmvq.cu` ~7403) and WARPS=4 (~108). |
| `llamacpp-v100-anyei/` | anyei/llamacpp-v100, commit `b912d1b1e` (a fork of llama.cpp) | MIT (llama.cpp's, inherited; the copy is llama.cpp's LICENSE) | `b912d1b1e.diff`: the `MMVQ_PARAMETERS_VOLTA` table and its notes (nwarps 8 and 1 both regress; about 65 % of V100 bandwidth) | The same as above: the measured Volta choices. |
| `qengine/` | Haru-neo/qengine, commit `f9e6c407` (2026-10-11) | Apache-2.0 (no NOTICE file upstream) | **`quant_gemv.cuh`** (`gemv_q8_0_q8`: the 36 B aligned Q8_0 repack, DP4A, int32 per 32 then one FP32 convert; multi-token variants), `q8_0_gemm.cuh`, `dequant.cuh`, `attention.cuh` (split-K FlashAttention for prefill, log-sum-exp merge), `turboquant.cuh` (the 3-bit KV: WHT + Lloyd-Max), `bench_hfma2_gemm.cu` (HFMA2 with FP32 promotion per 32), `bench_attn_decode.cu`, `README.md` (numbers) | "Start here" #7 (aligned repack: ling32 `row_dot`, dsv41 `q8_mv_kernel`); the ling32 `gemv_s8p1` HFMA2 A/B; 3-bit KV (X10). |

## tensor-core/: comparison 2 (tensor-core layouts and int4 GEMM)

| Folder | Source | Licence | Files | Supports |
| --- | --- | --- | --- | --- |
| `cutlass/` | NVIDIA/cutlass, commit `c01754ffdfe8` | BSD-3 (`LICENSE.txt`) | **`include_cute_atom_mma_traits_sm70.hpp`** (the official quad-pair thread/value layouts: `SM70_QuadPair`, `SM70_8x4_Row/Col`, `SM70_8x8_32b`), `include_cute_arch_mma_sm70.hpp`, `include_cutlass_arch_mma_sm70.h`, **`include_cutlass_layout_tensor_op_multiplicand_sm70.h`** (`VoltaTensorOpMultiplicandCongruous/Crosswise`: the swizzles), **`include_cutlass_gemm_warp_mma_tensor_op_tile_iterator_sm70.h`** (the fragment iterators, the spatially interleaved rows), `include_cutlass_gemm_warp_mma_tensor_op_sm70.h`, `include_cutlass_gemm_threadblock_default_mma_core_sm70.h`, `include_cutlass_epilogue_warp_volta_tensor_op_policy.h`, `include_cutlass_epilogue_warp_tile_iterator_volta_tensor_op.h` | The fragment-map check (our maps agree), the r / r+8 bank rule and swizzles, "start here" #1 (i8h pitch), #3 (dsv41 kA7Ld) and #6 (probe gates or raw m8n8k4), and T7 / T10. |
| `lmdeploy-turbomind/` | InternLM/lmdeploy, commit `32ba26927e29` (from `src/turbomind/kernels/gemm/…` and `kernels/attention/quantization.h`) | Apache-2.0 | **`kernel_sm70_884_4.cu`** (the sm70 int4 kernels) and `_8`, `_16`; **`arch_config_sm70_s884.h`** (tile shapes and stages); `arch_mma_sm70.h` (`SM70_MMA_884`: M8×N32×K8); `arch_operand_sm70_s884.h` (operand pre-pack); `arch_smem_copy_sm70.h`; **`mainloop_sm70.h`** (2 stages, one barrier per CTA_K tile, k+1 fragments during k's MMAs); `iterator_sm70.h`; `tiled_mma.h`; `transform.h`; **`convert_v3.cu`** / `convert.cuh` (the weight pre-pack); `cast.cu`; `format.h`; `smem_copy.h`; **`quantization.h`** (`cvt_f16x8_u4`: the LOP3 / PRMT magic-number int4 → fp16, and `fuse_scales_and_zeros`) | "Start here" #5 (LOP3 decode: ling32 S4, core q4s), T5 (int4 kept in smem), T6 (the M8×N32 small-M atom), T8 (the Inkling mainloop). |

## ssd/: comparison 3 (SSD expert streaming)

| Folder | Source | Licence | Files | Supports |
| --- | --- | --- | --- | --- |
| `llama.cpp-pr33248/` | ggml-org/llama.cpp PR #33248 (merged 2026-12-28): the disk-backed MoE host cache | MIT | `pr33248-disk-backed-moe-host-cache.diff` (the whole PR): an LRU host tier, pinned in ≤ 512 MiB chunks with a pageable fallback | C-SSD1 / C-SSD2 (core stage buffers and pinning), the RAM-tier sizing rules. |
| `koren1712-expert-streaming-win/` | koren1712/llama.cpp, branch `expert-streaming-win`, head `b5e2daa4922e` (base `c8ae9a750c6c`) | MIT (llama.cpp's) | `ggml_src_ggml-backend.cpp` (the Windows expert streaming: buffered overlapped reads, the slab cache), `ggml_include_ggml-backend.h`, `src_llama-model-loader.cpp`, `ggml_src_ggml-cpu_ggml-cpu.c`, `README.md` and `docs_report.txt` (the measured negative results), `docs_slab_fitted_regime.md` (working-set-sized caches) | The Windows exposure review: C-SSD3 (`FILE_FLAG_RANDOM_ACCESS`), the "never pair buffered reads with a RAM tier" rule, and sizing residency to the working set. |

## Study-only material (never in git): `study-only/`

This material may be studied but not redistributed or used, so it lives in `study-only/`, which git ignores (`.gitignore`).
`fetch_study_only.ps1` fills it on any machine:

```
powershell -NoProfile -File docs\v100-bigmodels\reference\fetch_study_only.ps1              # papers + blog
powershell -NoProfile -File docs\v100-bigmodels\reference\fetch_study_only.ps1 -What 1catai # 1CatAI: run it yourself
```

| Set | What | Why it is not committed |
| --- | --- | --- |
| `papers` | FlashMoE, ProMoE, MoE-Infinity, the SSD-offload energy study, SparkAttention, FastAttention, Dissecting Volta, Markidis (tensor-core programmability), TurboMind (PDFs) | arXiv's licence gives distribution rights to arXiv only; the repository is publicly reachable |
| `blog` | LMSYS "SGLang SSD Expert Pack" (HTML) | no licence stated, so all rights reserved |
| `1catai` | 1CatAI/1Cat-vLLM and 1CatAI/1CatRT (shallow clones) | **MITNC-1.0: its Section 2 names Anthropic, Claude and Claude Code as Excluded Parties, with all rights reserved, including access.** Fetch and study it yourself. A Claude session must not run that part or read the folder, and no code from it goes into Fox. Any copy must keep the licence notice and Section 2. |

## Using them in a test

- **Launch shapes, layouts, tile shapes:** compare numbers and structure with our kernel (the file:line pairs are in
  EXTERNAL_COMPARISON.md), then A/B on the box with the switch the proposal names.
- **Bit-exact tricks** (LOP3 decode, aligned repack, pitch changes): write the Fox version in our own code. Check it with an
  exhaustive or parity test against our current path, not against these files: their numerics conventions differ.
- Don't add these files to any CMake target.
