# Fox V100 (sm_70): expanded-MLA tensor-core work

This fork gives the Ling32 expanded-MLA prefill attention a fast tensor-core path on the Tesla V100 (sm_70). Upstream's fast paths
assume sm_75 or newer (cp.async, ldmatrix, `mma` m16n8k16), which Volta does not have. The work is on branch `Claude-Fixes`. Each
batch was checked and benchmarked on a real V100-SXM2-32GB before the next one was written.

**Result (final build, run 15):** one 2,048-token prefill chunk at 16k context (32 heads, slab 4,096) went from **89.6 ms to
38.1 ms (2.35x faster, 21.6 to about 50.7 tensor TFLOP/s)**, every output bit unchanged since run 4. The output now matches the fp32 reference. Before the fixes it was wrong, and differed
from run to run.

- How to build, check and profile a batch: [docs/V100_CLAUDE_FIXES_TESTING.md](docs/V100_CLAUDE_FIXES_TESTING.md) (one section
  per run).
- Raw results of every hardware run: [docs/bench-results/](docs/bench-results/) (`*-v100-claude-fixes-run*`).
- Releases: this fork publishes its own signed Windows releases (tag `vX.Y.Z-Fox`): upstream's release plus the fork's changes, with
  the Windows engines, Control and installer rebuilt and everything else carried from upstream. How: [tools/fork/README.md](tools/fork/README.md).

### How every change is checked

- **Bit-exactness:** the test's `check <file>` mode compares every parity case byte for byte with a golden file from run 4
  (`docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`). Every speed change since run 4 has had to keep every
  bit of the output. A few changes, listed below as "changes results", moved bits on purpose.
- **Accuracy:** every case must also stay within 2e-5 relative of an fp32 reference. Errors are currently about 1e-7 to 3e-6.
- **Memory safety:** compute-sanitizer (racecheck, synccheck, memcheck) must be clean on every new code path.
- **No spills:** every kernel that ships must build with STACK 0. A build that spills is left out of the run.
- **Benchmarks:** every new build is timed in the same session as a control build. Timings drift about 3.5% between days with the
  clocks locked at 1,455 MHz, so the step gains below compare against the control. The running totals mix sessions.

### Speed, run by run

N = 2,048 tokens, 16k context, 32 heads, slab 4,096 keys. "Step" is the gain over that run's control build, measured in the same
session.

| Run | What changed | ms | Step | vs base |
| --- | --- | ---: | ---: | ---: |
| base | upstream fork kernels (`cec12b6`) | 89.6 | | 1.00x |
| 1-2 | race fix (C7), shared-memory padding and loop clean-ups (C0-C6, E2, E3, E9a) | 70.0 | -22% | 1.28x |
| 3 | new fragment kernel: scores and O stay in registers, two blocks per SM (E10, C3, E5); output-scale bug fixed (C8) | 66.4 | -5% | 1.35x |
| 4 | part of Q kept in shared memory (E5b) | 55.8 | -16% | 1.61x |
| 5 | first 8-warp shape (E17): 1% slower, so it stayed off | 57.8 | +1% | |
| 6 | Q stored as 16x16 tiles, O state staged through shared memory (E18, E19) | 47.7 | -17% | 1.88x |
| 7 | Q's first k-steps from shared memory (E20) | 47.1 | -1.3% | 1.90x |
| 8 | P built in registers, bank conflicts removed (E11, E21) | 44.5 | -5.5% | 2.01x |
| 9 | unpadded, swizzled K and Q tiles (E22, E24); early K loads (E23) spilled and were turned off | 44.8 | -1.4% at slab 1,024, flat at 4,096 | 2.00x |
| 10 | branch-free softmax (E25) | 42.0 | -6.0% | 2.14x |
| 11 | 8-warp shape with K prefetch (kQSM 8, KPREF8) | 39.8 | -5.4% | 2.25x |
| 12 | 8 warps chosen automatically for large chunks (E28); ten-build sweep | 39.9 | same as control | 2.24x |
| 12 (sweep) | 8-warp QK interleave off (`ILV8=0`), the default from run 13 | 39.4 | -1.4% | 2.28x |
| 13 | separate K and V regions with V loads issued late (E30 + E36), the 8-warp default from run 14 | 38.4 | -2.7% | 2.33x |
| 14 | E30 + E36 as the default (38.19 ms, same as control); ping-pong warp groups (E37) slower in every variant; no self-shuffles in the P build (E38), the default from run 15 | 38.1 | -0.3% | 2.35x |
| 15 | **final build**: E38 as the default, E37 removed; every check, all 12 sanitizer runs and the STACK gate passed | 38.13 | -0.1% | 2.35x |

**Base-2 softmax (E34, `-DL32_MLA_EXP2=1`), an opt-in switch:** 37.41 ms in run 15 (-1.9% against the 38.13 ms default; 2.40x
against the base). It moves output bits by rounding only (at most 3.6e-7 absolute, inside the 2e-5 tolerance). In runs 13 to 15 every
shape and switch combination gave the same new bits, byte for byte, as the candidate golden file
(`docs/bench-results/2026-12-31-v100-claude-fixes-run13/results/frag13-exp2.bin`). The owner chose to keep it as a switch
(2027-01-01), so the default stays bit-identical to run 4. Builds that turn it on are checked against the candidate file.

### What changed and why

#### Correctness fixes (these change results on purpose)

| ID | Change | Why |
| --- | --- | --- |
| C7 | `__syncthreads()` in the sm_70 projection kernel before the accumulator tiles overwrite the operand memory | Run 1 found that one warp could overwrite another warp's operands while they were still being read. Every expanded-MLA K/V was wrong, and different on every run. |
| C8 | removed the fork's Q x256 / rope x1/256 / output x256 "plane-scale compensation" | It made every expanded-MLA output wrong on every architecture (found by run 2). |
| B1 | Q values that fp16 would round to Inf are clamped to +-65504 | Stops one huge operand from turning a whole tile into NaN through the hi/lo cross terms. Finite results are unchanged. |
| E9b | `STRATA_L32_MLA_SPLITX=1`: separate lo x hi accumulator chains (opt-in) | Gives more independent MMA chains. It measured slower on the V100, so it stays off. |

#### Speed changes to the attention kernel (all bit-identical)

The attention splits every fp32 operand into fp16 hi and lo halves and uses three tensor-core products per multiply. A V100 has
no async copies and no `ldmatrix`, so every operand passes through registers or shared memory. Most of the work below is about
keeping the tensor cores fed under those limits.

| ID | Change | Why |
| --- | --- | --- |
| C0-C2 | `__syncwarp` after the P writes; Q rows padded, scores staged column-major; P fragments loaded once per tile | Removes a latent hazard and the 4-way bank conflicts on score read-back. Stops reloading the same fragments. |
| E2, E3 | skip the O rescale when no row max moved; mask-free score pass for fully visible tiles | Removes work that does not change the result. |
| C5 | longest attention blocks dispatched first | Causal blocks differ in length. Starting the long ones first shortens the tail. |
| C4a, C6 | all K global loads issued before the shared stores; projection weight fragments loaded once per k-step | More loads in flight, fewer redundant loads. |
| E9a | P·V computes four output tiles per pass | Eight independent accumulator chains instead of four hide the tensor-core latency. |
| E10, C3, E5 | **new fragment kernel** (`mla_exp_attn70_kernel`): scores, softmax and O stay in WMMA fragments, Q comes from global memory, 43 KB shared memory | The staged kernel needed 97 KB per block, so only one block fit per SM. This kernel fits two. Probe-gated; `STRATA_L32_MLA_FRAG=0` falls back. |
| E5b, E20 | some Q k-steps live in shared memory (now 6 of 12 on 4 warps, 8 of 12 on 8 warps), and QK starts with them | Q was re-read from DRAM/L2 for every key tile. Starting with the shared-memory k-steps gives the global loads time to land. |
| E18, E19 | Q planes stored as contiguous 16x16 tiles; O state loaded and stored with 16-byte accesses through shared memory | Whole-line loads instead of scattered ones at every slab start and end (-17% in run 6). |
| E11 | P built in registers by warp shuffles and fed straight back as the A operand; O kept token-major | Removes the P round trip through shared memory and one barrier per tile. |
| E21, E22 | XOR-swizzled, unpadded K and Q tiles; K fragments loaded by hand (2 x 16-byte loads); a probe checks the fragment maps | Removes the remaining bank conflicts (14x fewer, then 3.5M down to 0.4M per launch) and frees enough shared memory for one more Q k-step. |
| E24 | per-block copies fully unrolled | All loads go out before the first store. |
| E25 | branch-free online softmax: one warp-uniform mask branch per tile, unconditional `expf` | The compiler had wrapped every element in a branch (about 9% of stall samples). This gave the biggest single step since run 6 (-6%). |
| E17, KPREF8, E28 | 8-warp shape: each K/V tile is shared by 128 query rows and K is prefetched through registers. The shape is chosen per call: 8 warps when the 128-row blocks cover at least half the SMs (run 13; it was all the SMs), else 4 warps | Halves K/V traffic per row. It only paid off after the earlier changes freed enough registers for the prefetch (-5.4%). Short chunks keep the 4-warp shape's two blocks per SM. At 256 tokens 8 warps measured 4.8% faster, hence the half-SM rule; run 13 confirmed the rule picks the faster shape at 128, 256, 384 and 512 tokens. `STRATA_L32_MLA_WARPS70=4` or `8` forces a shape. |
| ILV8 off | 8 warps: the QK MMAs run in program order instead of interleaved across the two key blocks | The compiler schedules them better on its own (-1.4%, run 12). |
| E30 + E36 | 8 warps: K and V in separate shared-memory regions (2 barriers per tile instead of 4), with the next V tile's loads issued after the first P·V pass | Barrier stalls halved (5.7% to 2.4% of samples). E30 alone spilled (STACK 44); issuing V late shortens the register live ranges and removes the spill (-2.7%, run 13). |
| E38 | the P build copies the 8 values per tile that a lane would shuffle to itself instead of shuffling them | Small but consistent (-0.26% in every round of run 14, -0.1% against run 14's head in run 15). |

#### Tried and not kept

All of these except E37 stay available as build switches. They are documented in the testing guide.

| Switch | Idea | Result |
| --- | --- | --- |
| E23 `L32_MLA_KEARLY` | issue K(j+1) loads before the end-of-tile barrier | spilled (STACK 136, 35% slower); partial versions spilled or lost |
| E26 `L32_MLA_KVCG` | K/V loads cached in L2 only | -1.1% on run 13's head, but a wash on the separate-K/V default (38.17 against 38.19 ms, run 14) |
| E27 `L32_MLA_ILV4` | QK MMA interleave on 4 warps | no change |
| E29 `L32_MLA_QKUNR` | partial QK unroll | 1% slower |
| E31 `L32_MLA_QLDG` | read-only path for the global Q loads | no change |
| `L32_MLA_PV_TILES=2` | two P·V output tiles per pass | spilled on 8 warps |
| E33 `L32_MLA_VT` | V tiles stored dim-major, so each V fragment is two 16-byte loads instead of four 8-byte ones | half the V load instructions, same bits, but no faster (the loads were not the bottleneck); spilled with E30 |
| E35 `L32_MLA_PROLOG` | the block's first global loads issued before the O state is staged | 0.1% slower on 8 warps; spilled on 4 warps |
| E36 `L32_MLA_KVLATE=2` | K's loads issued late as well as V's | 0.6% slower than V alone |
| E37 (removed) | ping-pong: two groups of 4 warps hand the K and V tiles over with named barriers instead of block barriers, so one group's softmax can overlap the other's MMAs | slower in every variant (+2.8% to +6.4%, run 14); the tensor pipe stayed 56.6% busy. One variant also raced (a missing barrier inside the loader group). Removed after run 14; the code is in `a9d04e1`. |
| larger slabs | 8,192 or 16,384 keys per slab | flat (within 1%) |

#### Engine fixes outside the attention kernel

| ID | Change | Why | Checked |
| --- | --- | --- | --- |
| F3 | batched GDN state commit under `STRATA_GDN_SPLIT=1` (upstream PR #12091) | one commit for all layers instead of one per layer | bitwise equal to the per-layer commit |
| F4 | `STRATA_GU_NT512` on by default for compute capability 7.0 | turns the 512-wide gate/up path on for Volta by default (it was opt-in) | not yet run with a model |
| F5 | router kernels index their registers statically | dynamic indexing pushed arrays to local memory | STACK 0 / LOCAL 0 on all four router kernels |
| F8 | `prompt_attn_v70_kernel` skips the padding row block when G <= 8 | the block did no useful work | memcheck clean, parity pass |

### Status

The attention work is finished: run 15 verified the final build (every criterion met: exact against `frag3.bin`, the `exp2`
switch exact against its own golden file, all sanitizers clean, STACK 0, the shape rule right at every size). Results:
`docs/bench-results/2027-01-01-v100-claude-fixes-run15/`.

Open items:

- **The model on sm_70 does not use this kernel by default.** The runner turns the expanded-MLA prefill on by itself only on
  sm_75 and newer. On a V100 it stays opt-in with `--mla-prefill expanded`; otherwise prefill uses the scalar latent-attention
  kernel. The kernel is checked against the fp32 reference, but it has never run inside the full model on sm_70.
- **End-to-end model timing will not be run** (no Ling-3.2-Air `.strata` file on the V100 box). The script stays in the repo
  for anyone who has the file: `engine/tests/ling32/ling32_v100_model_bench.py` (testing guide section 26).
- The `exp2` softmax stays an opt-in switch (owner's decision, 2027-01-01).
- Not planned: a raw `mma.m8n8k4` rewrite. Run 13 showed raw m8n8k4 in k order 0-3 reproduces WMMA bit for bit, so it is
  possible without moving bits, but it is a large rewrite with an uncertain gain.

### Credits

- **basalt-main** (reviewed; patterns ported, not code):
  - padded and swizzled row strides for conflict-free fragment loads;
  - operand saturation at +-65504;
  - longest-block-first ordering.
- **CUDA 12.8 WMMA headers** (header-only, inlined): every GEMM stays engine-owned, so the hi/lo planes and the MLA structure stay
  fusable. No cuBLAS.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12 GiB card), Balanced (22.64 GB · 24 GiB card), Ultra (28.08 GB · 32 GiB card) |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), plus IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (and v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (dual v3.5 + v2), plus extended UD/Q8 catalog |

Built-in companions: **MTP / DFlash-2 drafter** (on by default), **Vision** (dynamic elastic GPU vision across all VRAM sizes), and optional **Loop (2 steps)** adapter.

Every pack starts on a 6 GiB graphics card or a 16 GiB Mac, supports automatic 2-GPU Tensor Parallelism (`TP=2`) on matched NVIDIA cards, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · full 4.25-bit MXFP4), Compact (35.53 GiB), plus Kujirachan CHiPS-Abliterated Ultra & Compact |
| **Community GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB native MXFP4, streams on 24 GB Macs), Q4\_K\_M, MXFP4\_MOE, Q8\_0, official BF16 + MXFP4 |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB, on by default on supported GPUs) and **Pixtral Vision** (1.62 GiB, native GPU on NVIDIA, AMD, and Apple Silicon).

Starts on an 8 GiB graphics card with RAM or SSD overflow, supports automatic 2-GPU Tensor Parallelism (`TP=2`), continuous text batching (`--parallel 1..4` on CUDA), and up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + shared BF16 (118.0 GiB) or compact IQ4\_NL (33.19 GiB) Engram |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + shared FP8 Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + shared IQ4\_NL Engram (33.19 GiB) |
| **Legacy Hy4.0 `.strata`** | Local SQ-64, SQ-96, SQ-128 packs remain supported |

Built-in companions: **DFly2.1 drafter** (`Q8_0`, on by default) and **Vision** (`mmproj-Q8_0`, 748 MiB). Runs across NVIDIA, AMD, Intel Arc, and Apple Silicon with up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc (Windows), and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Model guide](docs/DEEPSEEK41.md)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), plus extended UD catalog |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO & Unsloth variants |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Model guide](docs/MUSE_GLIMMER.md)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

Built-in sidecars: **DFlash-2 drafter** (0.55 GB) and **Vision** (0.64 GB).

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

> [!IMPORTANT]
> **Official Download Sources Only:** Strata has **no standalone download website**. Download Strata only from:
> - **GitHub Releases:** [github.com/Niko1221/Strata/releases](https://github.com/Niko1221/Strata/releases/latest)
> - **Windows WinGet:** `winget install Niko1221.Strata`
> - **Docker (GHCR):** `ghcr.io/niko1221/strata`
> - **Model weights:** Official [huggingface.co/strata-engine](https://huggingface.co/strata-engine) and SHA-256-pinned repositories linked above (plus ModelScope mirrors verified by Strata's built-in checksums)
>
> Third-party lookalike websites using Strata's name (such as `strata-ai[.]net`) are **not affiliated with Strata** and have been reported distributing malware. Never run shell or PowerShell commands from untrusted websites or unknown tracker comments.

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Files: `Strata-0.2.49-windows-x64-setup.exe` · `Strata-0.2.49-linux-x86_64.AppImage` · `Strata-0.2.49-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/TerryDerrick/Strata_Fox_V100_AISlopBuild/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<a href="https://github.com/wengzhiwen"><img src="https://images.weserv.nl/?url=github.com/wengzhiwen.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="wengzhiwen" title="wengzhiwen"></a>
<a href="https://github.com/philosopherkk"><img src="https://images.weserv.nl/?url=github.com/philosopherkk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="philosopherkk" title="philosopherkk"></a>
<a href="https://github.com/hassanhabib"><img src="https://images.weserv.nl/?url=github.com/hassanhabib.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hassanhabib" title="hassanhabib"></a>
<a href="https://github.com/tori3ama"><img src="https://images.weserv.nl/?url=github.com/tori3ama.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tori3ama" title="tori3ama"></a>
<a href="https://github.com/ChihweiLHBird"><img src="https://images.weserv.nl/?url=github.com/ChihweiLHBird.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ChihweiLHBird" title="ChihweiLHBird"></a>
<a href="https://github.com/tinokahnefend"><img src="https://images.weserv.nl/?url=github.com/tinokahnefend.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tinokahnefend" title="tinokahnefend"></a>
<a href="https://github.com/Sabatha781"><img src="https://images.weserv.nl/?url=github.com/Sabatha781.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Sabatha781" title="Sabatha781"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

