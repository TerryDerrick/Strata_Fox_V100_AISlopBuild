# External designs compared with the Fox code (sm_70 / V100)

This follows up [EXTERNAL_RESEARCH.md](EXTERNAL_RESEARCH.md) with three read-only studies (2027-01-02). Each compares
public code with ours, file by file:
1. decode GEMVs: llama.cpp's Volta tables and qengine
2. tensor-core layouts and int4 GEMM: CUTLASS and LMDeploy TurboMind
3. SSD expert streaming: SGLang Expert Pack and llama.cpp's disk streaming, including a Windows PCIe 3 report

Caveats:
- **Nothing here has been built or run.**
- Gains marked (inferred) are estimates.
- Bank-conflict counts come from a wavefront model, not ncu.
- No external code was copied. Licences are listed in each section.
- **The upstream files each study read are kept in [reference/](reference/README.md)**, with their licences and commits.

## Start here: cheap, bit-identical, high value

| # | Change | Where | Why |
| --- | --- | --- | --- |
| 1 | **`I8H_LDH` 136 → 140** | core `engine/src/kernels/cuda/i8h_volta.cuh:25` | Every A and B LDS.64 of the Volta int8-as-FP16 experts is a 2-way bank conflict (16 B pitch), despite its "bank spread" comment. Exact integer sums, so bit-identical. About 10–20 % of that mainloop (inferred). |
| 2 | **Skip `mt=1` when cnt ≤ 16** | ncx `ncx_oldtc_experts.cuh:86` (the second kernel already has this guard, :387) | Up to half the MMAs on small expert items are spent on rows never stored. |
| 3 | **`kA7Ld` 520 → 528** | dsv41 `ds4_attn70.cuh:28` (BM-V4a) | Removes the P·V B 2-way conflict; +256 B smem. |
| 4 | **Bit-exact 2-warp Volta MMVQ** (`STRATA_SM70_MMVQ_NW_EXACT`) | core `native_mmvq.cu` (ncols=1 K-quants) | What llama.cpp's +1.8–3.2 % Volta tuning does, without breaking our multi_exact contract. Use the `ad102_warps` / `HALF_WARPS` two-accumulator pattern. |
| 5 | **LOP3 magic nibble→fp16 decode** | ling32 S4 (`ling32_dev.cuh:69, 403`), core q4s TC | TurboMind's trick: about half the ops per 8 weights; exact integers. |
| 6 | **Probe gates for hand-written WMMA fragments** | ling32 V3; dsv41 `mx_set_tc70` and `sparse_attn_wmma70` | PTX doesn't specify the WMMA register layout; only attn70 checks it at run time. Correctness insurance. |
| 7 | **Aligned repack of unaligned quant blocks** | ling32 `row_dot` (byte loads at odd addresses); dsv41 `q8_mv_kernel` (34 B blocks) | qengine's 36 B-aligned Q8_0 halves weight transactions. Bit-identical if each lane's order is kept. |
| 8 | **Core SSD tier: remove the two extra host copies per miss** | core `expert_source.cpp:3878` (scratch → memcpy → pageable stage → driver bounce) | Fix the stage-buffer reuse race (wait on `stage_ev_`), pin stage buffers, read unbuffered straight into aligned stage buffers. |
| 9 | **A/B the BM-S5a mapped shape's `FILE_FLAG_RANDOM_ACCESS`** | core `expert_source.cpp:1486` | The repo's own note says that flag "cost 14x" on the mapping handle. |
| 10 | **Env-only sweeps on the box** | `DS4_STORE_POLICY=1`, `DS4_READ_SPLIT`, `DS4_STORE_THREADS`, `STRATA_L32_S8P1_NR`, ling32 `pf_lead` | No code needed. |

Corrections to EXTERNAL_RESEARCH.md:
- X1's nwarps change is **not** bit-identical in the llama.cpp kernel design; item 4 above is the exact variant.
- qengine's LLM decode is **DP4A, not HFMA2**. HFMA2 can only help where we do FP32 I2F+FFMA (ling32 `gemv_s8p1`).
- bm_lessons lesson 5's "acc rows follow the same map" as A is loose (see section 2).

---

## Decode GEMVs: llama.cpp's Volta tables and qengine, compared with our engines

Source: a read-only study on 2027-01-02. Figures are the projects' own unless marked (inferred).

### llama.cpp / anyei Volta MMVQ tables

**What llama.cpp did:**
- PR #29753 (merge `42d958167a`) routes Volta to `MMVQ_PARAMETERS_TURING`:
  - K-quants at ncols=1: 2 warps, 1 row
  - other types: 4 warps
  - ncols 2–4: 4 warps, 2 rows; ncols 5–8: 2 warps, 2 rows
  - GENERIC (Volta's old path) ran 4 warps.
  - Claimed +3.17 % tg (V100 PCIe, Qwen3.8-27B Q4_K_M). The "bit-identical perplexity" evidence is only the printed value (6.3697).
- anyei/llamacpp-v100 `b912d1b1e` (MIT): a Volta table equal to Turing at ncols=1; nwarps 8 and 1 both regress; +1.8 %; decode at about 65 % of V100 bandwidth.
- llama.cpp master `d8a3455` now has `mmvq-config-volta.cuh` (refactor #36068):
  - K-quants: 64 threads, 1 row, vdr 2 (small-K: 2 rows)
  - Q4_0 / Q8_0 / IQ4_NL: 128 threads (small-K: 4 rows)
  - ncols 2–4: 128 threads, 2 rows; ncols 5–8: 64 threads, 2 rows
  - IQ4_XS and MXFP4: vdr 4
  - no prefetch

**Correction to X1:** changing nwarps here is **not bit-identical**. It changes which K-blocks each thread sums, and how the warp partials are added. In our core it would also break the multi_exact contract (`native_mmvq.cu:1377-1381`, `mmvq_multi_parity.cpp`; kIlRows relies on it).
- A **bit-exact 2-warp** version is possible: each thread keeps accumulators for virtual tids t and t+64, added in the stock order. This is the `ad102_warps` / `HALF_WARPS` pattern (`native_mmvq.cu:1733-1745, 2423`).

**Our sm_70 decode GEMVs:**

| Engine / kernel | file:line | Threads; rows | Loads | Activation | K-split |
| --- | --- | --- | --- | --- | --- |
| core `native_q4_k_mmvq_kernel` | `native_mmvq.cu:108` (WARPS=4), `:672-700`, launch `:5970-5980` | 128; 1 row (small-K 4) | 32-bit | q8_1 | 4 warps over K |
| core, 2–4 columns | `:1381` multi_exact, `:2040` upstream layout, kIlRows_70 `:6774`, `STRATA_SM70_TABLE` `:7370/7403` | 4 warps, 1 row | 32-bit | q8_1 | same |
| ncx `k_gemv_q8dg` (trunk_dp on Volta, `ncx_arch.hpp:320`) | `ncx_sm86_trunk.cuh:139-195` | 256; 1 row per warp | 16 B `ld.cs`, whole row issued early | 16-bit as two int8 planes | none |
| ling32 `gemv_sk` / `row_dot` / `moe_gemv` | `ling32_kernels.cu:58-92`, `ling32_dev.cuh:110-150`, `ling32_layers.cu:1454` | 128; 1 row per warp | **byte loads at odd addresses** (134/262 B superblocks) | q8_1 g64 or FP32 | none |
| ling32 `gemv_s8p1` / `_n` | `ling32_kernels.cu:447-586` | 128; NR rows per warp | 8 B weights + 32 B FP32 activation per 8 | FP32 FFMA | none |
| dsv41 `mv_kernel`, `light_kernel(_rows)` | `ds4_iq.cu:2474, 3068-3131` | 256; 1 row per warp | 2× int4 activation | int8 per 32 | lane per sub-block |
| dsv41 `q8_mv_kernel` | `ds4_gguf.cu:831` | 256; 1 row per warp | 34 B blocks (unaligned) | int8 | lane per block |
| glimmer `k_q4k_vec` | `glimmer_v70.cu:373-420` | 128; 16-row prepacked tile | 16 B | q8_1 | 4 warps, fixed tree |

### qengine (Haru-neo/qengine `f9e6c407`, Apache-2.0)

- **The LLM decode GEMV is DP4A, not HFMA2.** HFMA2 is used only by the vision encoder and a prefill GEMM microbench (half2 accumulation flushed to FP32 per 32 elements; claims about 24 TFLOP HFMA2 vs 17 TFLOP DP4A).
- `gemv_q8_0_q8` (`src/quant_gemv.cuh:279`):
  - one row per block, 128 threads (256 at K ≥ 8192)
  - Q8_0 repacked at load into a **36 B aligned block**, so 8× u32 loads; +6 % VRAM, "halves weight transactions"
  - q8_1 activation quantised once and shared across q/k/v
  - int32 per 32 weights, then one FP32 convert
  - no split-K; a row-tile variant gave "no win, BW-bound"
  - multi-token variants for spec-verify
- **Attention:** decode is three unfused scalar kernels. Split-K FlashAttention (FP32 m/l/o partials, log-sum-exp merge) is for prefill, 1.46x at 18K.
- **3-bit KV** (TurboQuant): 128-value blocks, random-sign WHT, 8-level Lloyd-Max plus an FP32 norm, 52 B per block (4.9x smaller). It costs 27B generation 11.4 → 7.6 t/s at 18K.
- **Numbers:**
  - 9B Q8_0: 70.4 vs llama.cpp 46.6 t/s; prefill at 297 tokens 594 vs 199
  - 27B over 3 GPUs: 27.1 vs 17.7 t/s
  - HBM ceiling measured at 818 GB/s
  - (inferred) Most of the gain over llama.cpp is launch fusion and llama.cpp's throttled cuBLAS on CMP cards, not the GEMV.

**What it means for us:**
- For int8 weights, dp4a (4 MACs per instruction) beats HFMA2 (2 MACs), so there is **no HFMA2 for the core, ncx, dsv41 or glimmer dp4a paths**.
- HFMA2 helps only where we use FP32 I2F + FFMA: ling32 `gemv_s8p1` / `gemv_s8p` and the FP32 branch of `row_dot`.
- The aligned-repack idea applies to our unaligned formats: ling32 `row_dot` byte loads, dsv41 34 B `q8_mv` blocks.

### Proposals

| Engine | Kernel | Change (switch; values) | Expected gain (inferred) | Bit-identical? | Test |
| --- | --- | --- | --- | --- | --- |
| core | ncols=1 K-quants | `STRATA_SM70_MMVQ_NW_EXACT=1`: 2 warps, 2 virtual-thread accumulators | most of llama.cpp's +2–3 % if it comes from occupancy and ILP | **yes** | `b6_mmvq_bench` memcmp vs the 4-warp kernel |
| core | ncols=1 K-quants | `STRATA_SM70_MMVQ_NW` ∈ {1,2,4,8}; `STRATA_SM70_SMALLK_ROWS` ∈ {1,2,4} | +2–4 % GEMV time | no (breaks multi_exact) | `b6_mmvq_bench`, `mmvq_multi_parity` |
| core | 2–8 columns | `native_mmvq_set_multi_exact(false)` on Volta (the upstream layout = llama.cpp's table) plus `STRATA_MMVQ_IL_ROWS` | a few % at verify windows | no | `mmvq_il_parity --bench` |
| ncx | `k_gemv_q8dg` | `NCX_DP_RPW` ∈ {1,2} for K ≤ 2048; `NCX_DP_BLK` ∈ {128,256} | more loads in flight at small K | yes | `ncx tkbench` |
| ling32 | `gemv_s8p1` | existing `STRATA_L32_S8P1_NR` ∈ {1,2,4} on V100 | fewer activation re-reads | yes | `ling32_bench`, `ling32_sy_bench` |
| ling32 | `gemv_s8p1` / `gemv_s8p` M=1..8 | `STRATA_L32_S8_HFMA2=1`: fp16 activation, int8→half via the 0x6400 magic trick, HFMA2, FP32 promotion per 64-group | 2–4x fewer issue slots, half the activation bytes | no (gate by golden top-1/KL; needs \|x\| < ~500 or an amax guard) | `ling32_bench` + golden |
| ling32 | `row_dot` (S4/S5/S6 experts) | load-time aligned repack so each lane reads one u32/uint2 word plus its scale | 4–8x fewer load instructions | yes, if each lane's order is kept | `ling32_selfcheck`, `ling32_bench` |
| dsv41 | `q8_mv_kernel` | 36 B aligned repack; try 4 warps per row for small n | fewer transactions | yes (repack); no (4 warps per row) | dsv41 parity + golden |
| glimmer | `k_q4k_vec` | `GLIMMER_V70_VEC_WARPS` ∈ {2,4,8} | more parallelism at small K | no | glimmer parity + golden |

**Licences:** llama.cpp MIT, anyei MIT, qengine Apache-2.0. Ideas only; no code was copied.

---

## Tensor-core layouts (CUTLASS) and int4×fp16 GEMM (LMDeploy TurboMind), compared with our kernels

Source: a read-only study on 2027-01-02.
- CUTLASS: NVIDIA/cutlass@c01754ffdfe8, BSD-3.
- LMDeploy: InternLM/lmdeploy@32ba26927e29, Apache-2.0.
- Bank-conflict figures come from a Python wavefront model, not ncu. No code was copied.

### Our fragment maps agree with CUTLASS

CuTe's `mma_traits_sm70.hpp` confirms every map we measured:
- `SM70_QuadPair` = lanes 0–3 plus 16–19; local t = (l&3) + 4·(l>>4).
- TN A (`SM70_8x4_Row`): t holds row t, k 0..3.
- NN/NT (`SM70_8x4_Col`): t holds k = t&3 and 4 consecutive m.
- F32 accumulator (`SM70_8x8_32b`): row = (l&1) + 2·i₁ + 4·(l>>4), col = 2·((l>>1)&1) + i₀ + 4·i₂. This is exactly `wmma-layout.txt` and `v3_acc_r/c`.

WMMA 16×16×16 is 4 × `mma.m8n8k4` in k order, with quad pair q computing C block (8·(q&1), 8·(q>>1)). So A is duplicated on l and l^8, and B on l and l^4.
- **Doc fix:** bm_lessons lesson 5 says "the acc rows follow the same map" as A. They don't within a quad pair. The code is right.

### Why rows r and r+8 collide, and how to avoid it

An LDS.128 is served in 8-lane phases. For A, lanes 0–7 read rows {0–3, 8–11}, and with any 16 B-multiple pitch 8·P ≡ 0 mod 128, so r and r+8 share a bank group. CUTLASS avoids WMMA's row order altogether:
- A "spatially interleaved" 32×32 warp tile feeds lane l rows (l&3) + 4j + 8·b2 + 16·b4.
- `VoltaTensorOpMultiplicandCrosswise` adds a nested XOR swizzle.

**Rules for our kernels:**
- **A, dense 128 B-multiple rows:** chunk `c ^ ((r&3) | ((r>>3)&1)<<2)`. The usual `c ^ (r&7)` still leaves a 2-way conflict for A; it is fine for B col_major.
- **A, odd-chunk pitch:** `c ^ (((r>>3)&1)<<2)`.
- **Raw mma only:** feed rows (l&3) + 4·b2 + 8·b4 (the CUTLASS / BM-R32 order); then any odd-chunk pitch is conflict-free with no XOR.
- **LDS.64 (half-warp phases):** the pitch in 8 B units must be odd, or use that row order.
- **Accumulator float2 stores to row-major floats:** index `^ ((r&1)<<1 | ((r>>3)&1)<<3)`, or `^ 2·((r>>3)&1)` for 16-float rows.

### Our kernels under those rules (model wavefronts)

| Kernel | State | Fix |
| --- | --- | --- |
| ling32 attn70 (`ling32_mla_exp.cu:1107-1113`) | Q/K/VT swizzles conflict-free. Only the O staging read at :1227 (stride 132) is 2-way, once per slab. | low priority |
| ling32 V3 (`ling32_volta.cuh`) | `v3_swz` and kV3Ld=72 conflict-free. Epilogue at :272 is 4-way, once per tile. | float2 + XOR (low priority) |
| dsv41 mx_set_tc70 (`ds4_mx_tc70.cuh`) | Loads clean. Weight stores at :147-148 are 2-way (about 2 % of wavefronts). Bigger cost: one stage with 2 barriers per 64 k. | 8-chunk pitch with the dense XOR; double-buffer |
| dsv41 sparse_attn_wmma70 (`ds4_attn70.cuh:28`) | P·V B loads at :191 are 2-way; `part` store at :155 is 4-way. Bigger cost: 4 barriers per 16-key tile, P through smem. | **kA7Ld 520 → 528** (same bits); P in registers later |
| hy4 `k_attend_wmma` N70 (`mla_attn.hip.cpp:1334`) | sP LDS.64 with PP=72 is 2-way. Scores use 32 shuffles per tile (:1204). | its own sm70 pitch (76 or 20, as `k_attend_host_kv70`'s P70=20); permuted key order + `d8p` gives 16 shuffles, same bits |
| hy4 `k_head_gemm` (:2122) | B loads in natural order with HG_LD=72 are 2-way. | the BM-R32 row order + `sm70_d8p_to_fv8` at :2167, same bits |
| hy4-gguf mla_hmma_legacy | Loads conflict-free (580 pitch). `Sp` scalar store at :785 is 4-way. LDS.64 per HMMA. | float2 + `^2·((r>>3)&1)`; LDS.128 at pitch 584 with the permuted rows |
| core V7b scorer (`qsa_select.cu:939-1060`) | Conflict-free; LDS:HMMA 1:1. `red` store at :1060 is 4-way, once per tile. | LDS.128 with the same swizzle halves the load instructions, same bits |
| **core i8h_volta (`i8h_volta.cuh:25, 164-165`)** | **I8H_LDH=136 is a 16 B pitch, so every A and B LDS.64 is 2-way**, despite the "bank spread" comment | **I8H_LDH 136 → 140 (or 132)**, bit-identical (exact integer sums). Likely the largest gain here: about 10–20 % of the mainloop. |

**Correctness flags:**
1. V3, mx_set_tc70 and attn70 write `frag.x[]` by hand, but PTX leaves the WMMA fragment layout unspecified (it is whatever nvcc lowers it to). Only attn70 has a probe (`mla_exp_probe70_kernel`). **Add a probe gate to V3 and ds4 mx_set_tc70 / sparse_attn_wmma70, or move them to raw `mma.m8n8k4`**, whose layout PTX documents, as CUTLASS does.
2. hy4's `qp_m = qp>>1` convention is the opposite of WMMA's (qp&1). It is consistent internally, but never mix `ocd[]` with WMMA accumulators.

### TurboMind sm70 int4×fp16

- **Warp atom `SM70_MMA_884`:** M8×N32×K8, 2 HMMA per call. All quad pairs share the 8 activation rows, and each takes 8 weight columns. A tile of 8 tokens wastes nothing at small M.
- **Pre-pack:** weights become u16, are transposed to (n,k), then put in fragment order. Each lane's 8 k nibbles are one uint32, and a warp atom is 128 B contiguous, so every load and store is linear.
- **Dequant `cvt_f16x8_u4`:**
  - `lop3(x, 0x000f000f, 0x64006400, …)` gives 1024+q.
  - The top nibbles use mask 0x00f000f0 with 0x54005400, giving 64+q, plus one `prmt`.
  - Then `sub.f16x2`: 4 LOP3 + 1 PRMT + 4 HSUB2 per 8 values.
- **Scales and zeros:** packed half2 (s, −z·s), fragment-packed; one HFMA2 applies both. MXFP4 builds the scale as `ue8m0<<10`, then HMUL2.
- **Mainloop:**
  - int4 stays int4 in smem (¼ the bytes) and is dequantised per fragment after the LDS.
  - 2 stages.
  - The global→register prefetch at k=0 and the register→smem store at the last k-iteration give **one barrier per CTA_K tile**.
  - The fragments and dequant for k+1 overlap the MMAs of k.
- **Tiles:** from 128×256×16 down to small-M 8/16/32/48 × {128,256}; split-K and indexed-A (MoE) variants.

### Proposals

| # | Change | Where | Gain (inferred) | Bit-identical | Test |
| --- | --- | --- | --- | --- | --- |
| T1 | **I8H_LDH 136 → 140** | `i8h_volta.cuh:25` | 10–20 % of that mainloop | yes | `native_i8_parity` |
| T2 | kA7Ld 520 → 528 | `ds4_attn70.cuh:28` | removes a 2-way conflict | yes | V4a parity |
| T3 | Skip `mt=1` when cnt ≤ 16 (the second ncx kernel already has this guard, :387) | `ncx_oldtc_experts.cuh:86` | up to 50 % of MMAs on small items | yes | prefill golden |
| T4 | LOP3 magic nibble→fp16: 4 LOP3 (0x5400 form) + one exact HFMA2 `(64+q)·2−143 = 2q−15` + PRMT for k order | `ling32_dev.cuh:69, 403` (S4 decode), q4s TC decode | about 30 → 15 ops per 8 weights; 3–8 % of the V3 tile | yes (exact integers) | exhaustive 256-byte check; `ling32_kernel_test` V3=2 |
| T5 | int4 kept in smem, dequantised straight into A fragments (drops the 8 KB fp16 tile) | V3 `ling32_volta.cuh`; q4s TC | 5–15 %, maybe 3 blocks/SM | yes | V3=2 gate |
| T6 | An M8×N32 raw-m8n8k4 atom for expert groups of ≤ 8 tokens | ling32 moe_tc, ncx, Inkling TR=16, grouped experts | up to 2x MMA on small groups; 5–20 % at mid prompts | yes if k order is kept | bit compare over a 1..16-token histogram |
| T7 | Hand-loaded token A fragments with the dense XOR on unpadded 128 B rows | `strata_hmma_grouped_experts.cuh:264` (6 of 8 loads are 2-way) | 5–10 %, frees 10 KB | yes | q4s expert golden |
| T8 | fp16 activations once per layer; 2-stage ping-pong, 1 barrier per tile (the TurboMind mainloop) | Inkling `k_ink_moe_wmma_f16` (BK=32, :5062; f32→f16 redone for each of 18 N blocks) | 20–40 % of that kernel | yes (same clamp and rn, same k order) | golden bit compare |
| T9 | E2M1 via a register PRMT table instead of the smem LUT | Inkling `s_e2m1` (:5161); ds4 `lut[]` (:143) | small to medium | yes (ds4: while the scale fits fp16, else fall back) | exhaustive codes × scales |
| T10 | Port the V3 hand-loaded tile to the core q4s Volta path | `q4s_expert.cu:1316` (load_matrix_sync plus a store_matrix_sync round trip) | V3-like | V3=2 style | q4s gate |
| T11 | Probe gates for the hand-written WMMA fragments (V3, ds4 ×2), or move to raw m8n8k4 | see the correctness flags | correctness insurance | — | probe kernel in each test |

---

## SSD tiers: SGLang Expert Pack and llama.cpp disk streaming, compared with our engines

Source: a read-only study on 2027-01-02.
- `gh` was unavailable, so the discussions were read from their HTML pages and the PR, commit and fork through the REST API.
- The SGLang code wasn't readable at the blog's commit, so the SGLang points come from the blog.
- The Windows report is koren1712's fork `koren1712/llama.cpp`, branch `expert-streaming-win` (README, docs/report.html, docs/slab_fitted_regime.md).

### Where we stand

| Design point | Theirs (numbers) | Ours | Verdict |
| --- | --- | --- | --- |
| One aligned block per (layer, expert) | SGLang: offset = data_start + (layer·E + e)·stride. Pack 147 GB for DeepSeek-V4-Flash. | core experts.bin (`expert_source.cpp:3793-3797`); dsv41 / hy4 per-role aligned reads (`ds4_store.hpp:505-530`); ling32 slabs | match |
| Direct I/O into pinned staging | SGLang `direct_io=true`, 12–16 stage slots | ling32 into a pinned ring; dsv41 in place into store slots (`ds4_pool.hpp:262`); hy4 IOCP into its arena. **core: unbuffered read into a VirtualAlloc scratch, then a `memcpy` to a stage buffer (`expert_source.cpp:3878`). Stage buffers are pageable by default because pinning corrupted IQ3_S (`:2492-2495`), so the driver adds a bounce copy.** | **core is missing it (two extra host copies per miss)** |
| Byte-budgeted GPU cache, LFU+LRU, active top-k protected | SGLang 46–54 % hit with 21 GiB (DeepSeek); 1.7–2.0 GB SSD per token; about 1.9 tok/s decode | dsv41 heat-decay plus protection, then LRU (`ds4_model.cu:1929-1932, 10909-10930`); ling32 LRU with prediction guard (`ling32_tier_store.cu:431`); core: no eviction, profile plus adaptive swaps (`expert_cache.hpp:220`) | dsv41 better; ling32 and core weaker |
| Pinned memory as bounded staging, no host cache | SGLang none. llama.cpp PR #33248 (merged 2026-12-28): an LRU host tier, 5.4 → 20.1 t/s with 16 GiB; pinned in ≤512 MiB chunks with a pageable fallback | all four have RAM tiers (right for a 192 GB box); dsv41 8 GiB floor (`ds4_model.cu:8099-8119`); core WDDM cap (`expert_source.cpp:4698-4744`) | better for this box |
| Prefetch or prediction | SGLang none. ProMoE learned MLP predictor: 84.7 % accurate vs 58–67 % for the simpler predictors; 2.07x decode | core BM-S5a plus gate (`:1467-1533, 2690-2722`); dsv41 look-ahead off with the store ("62 % right", `ds4_model.cu:8159-8161`); ling32 lead 2 with rank gate | ahead of SGLang; a learned predictor is missing |
| Replacement policy | FlashMoE: an NN on recency and frequency trained on Belady traces. LRU 73 % vs Belady 86 %; 34 % of LRU's victims come back within 5 steps; +7–22 % tok/s | hy4 two-timescale heat, persisted (`expert_heat.hpp:11-52`), is closest; dsv41 store defaults to LRU (`ds4_model.hpp:54`, LFU-decay optional `ds4_store.hpp:478-484`) | dsv41's default is the weakest |

### The Windows negative results (koren1712: i7-8700K, PCIe 3, RTX 4080, 32 GB DDR4)

**Read speeds:**
- mmap page faults: 377 MB/s, against WinSAT's 2.98 GB/s
- 64 KiB random unbuffered reads: 287 MB/s
- 16 MiB unbuffered reads: flat at 2.38 GB/s whatever the thread count
- best case: 2.80 GB/s, from buffered overlapped reads of up to 64 MiB, 12 workers

**Generation:** 0.43 → 0.75 t/s. The limit is bytes per token: 4.13 GB.

**Caches that cut bytes but lost time:**
- no cache: 0.66 t/s (132 GB read)
- 16 GiB slab: 0.60 t/s (76 GB read)
- 20 GiB slab: 0.53 t/s (59 GB read)
- 24 GiB slab: 0.12 t/s (collapse)

The cause: the slab was pageable demand-commit memory, and buffered reads kept the same bytes in the standby list too. That double residency broke a 32 GB box. When the working set fit, an 8 GiB slab beat a 16 GiB one (8.70 vs 7.16 t/s): **residency beyond the working set is dead weight.**

**Our exposure on the 192 GB box:**
- **Memory collapse: low.** The dsv41, hy4 and ling32 RAM tiers read unbuffered.
- **Core BM-S5a "mapped" shape: exposed.**
  - Buffered `ReadFile` into a scratch buffer (`expert_source.cpp:1663-1676`) is an extra copy.
  - The handles are opened with `FILE_FLAG_RANDOM_ACCESS` (`:1486`), the flag our own note says "cost 14x" on the mapping handle (`:1859-1869`).
- **NTFS unbuffered-while-mapped slowdown** (our note `:3765-3768`: 3.4 vs 10.4 GB/s on PCIe 5). dsv41 and hy4 keep the GGUF mapped while reading it unbuffered. On a Gen3 drive this is probably below the drive's ceiling, but measure it.
- **Queue depth and small I/O: covered.** dsv41 8 threads on MB-sized reads; hy4 32 in flight; ling32 16–32.
- **Pinning under TCC:** check that core's `gpu_shared_memory_budget` does not clamp pinning to the WDDM segment when the card runs in TCC mode.
- **Defender:** real-time scanning can stall the first open of huge GGUFs. A folder exclusion or a Dev Drive is the owner's choice.

### Proposals (gains inferred)

**Core:**
- **C-SSD1:** fix the stage-buffer reuse race (wait on `stage_ev_` before reuse), then pin stage buffers by default on big-RAM boxes. Removes the driver bounce copy; H2D about 1.5–2x on PCIe 3. Risk: medium (the old IQ3_S corruption). Test: the 0.1.41 IQ3_S 4096-token gate, identical output.
- **C-SSD2:** unbuffered reads straight into 4 KiB-aligned stage buffers when the expert is one contiguous window (experts.bin), skipping the scratch `memcpy`. About 10–20 % per miss. Risk: low.
- **C-SSD3:** BM-S5a mapped shape: A/B no flag vs `FILE_FLAG_RANDOM_ACCESS` vs `STRATA_IO_PF_PVM=1`, warm and cold.
- **C-SSD4:** VRAM tier eviction using recency and frequency (hy4's heat as a template). +5–10 %. Risk: medium.

**dsv41:**
- **D-SSD1:** `DS4_STORE_POLICY=1` (LFU-decay) vs LRU, then try hy4's two-timescale heat.
- **D-SSD2:** sweep `DS4_READ_SPLIT` 2/4 and `DS4_STORE_THREADS` 8/16 on Gen3.
- **D-SSD3:** keep `DS4_AHEAD` off unless guesses are above about 75 % right.
- **D-SSD4:** the mirror only with a second drive.

**hy4:**
- **H-SSD1:** replace parity striping over the mirror with least-busy selection, like dsv41's DriveSet (`ssd_store.hpp:1302-1308`).
- **H-SSD2:** measure the share of exact-bounce jobs.
- Its persisted heat is already our best policy; it matches #27149's calibrated pinning (42 % vs 6 % hit).

**ling32:**
- **L-SSD1:** heat-scored eviction for dynamic VRAM slots, keeping the prediction guard. +3–8 % hit.
- **L-SSD2:** sweep `pf_lead` 2/3 and the 8 MiB in-flight cap on Gen3.

**All engines:** size residency to the working set, not the maximum; never pair buffered reads with a RAM tier.

**Licences:**
- SGLang: Apache-2.0 (code not examined).
- llama.cpp and koren1712's fork: MIT.
- LMSYS blog: no licence stated.
- FlashMoE and ProMoE papers: no reuse rights (arXiv licence).

No code was copied.
