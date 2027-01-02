# sm_70 / V100: what other projects do, and what we could borrow

A web survey (2027-01-02) of public V100 and sm_70 AI projects, papers and forum threads. It looks for patterns, fixes and
kernel ideas that the Fox engines could use. This is a backlog to act on later.

Caveats:
- **Nothing here has been tried in our code, and most figures are the projects' own, unverified.**
- **Licences:** check each one before reusing code. Reuse ideas, not code, unless the licence allows it.
  - **1CatAI's projects (1Cat-vLLM and 1CatRT) use the MITNC no-Claude licence: ideas only, never their code.**
  - MIT, Apache-2.0 and BSD-3 code may be reused with its notice.

## The landscape

| Project / source | What it is | Licence | Why it matters to us |
| --- | --- | --- | --- |
| [llama.cpp PR #29753 (release b11335)](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11335) | Routes sm_70 to the Turing MMVQ nwarps table instead of GENERIC (nwarps=4) for K-quant batch-1 decode | MIT | **+3.2 % decode on a V100 32 GB**, perplexity bit-identical. The tuning comes from the fork below. |
| [anyei/llamacpp-v100](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b11335) (commit b912d1b1e) | V100-focused llama.cpp fork with a dedicated `MMVQ_PARAMETERS_VOLTA` table | MIT | Tuned rows-per-block / nwarps for Volta GEMV; compare with our Volta MMVQ table. |
| [ggml `mma.cuh`](https://git.mitjafelicijan.com/r/llmnpc/raw/llama.cpp/ggml/src/ggml-cuda/mma.cuh) | llama.cpp's tensor-core PTX wrapper. It has a Volta index permutation, switched off with `GGML_CUDA_MMA_NO_VOLTA_PERM` | MIT | How llama.cpp maps m8n8k4 quad-pair fragments for MMQ on Volta; cross-check against our measured maps. |
| [1CatAI/1Cat-vLLM](https://www.sourcepulse.org/projects/29732850) | vLLM fork for V100: AWQ 4-bit on Volta, a `FLASH_ATTN_V100` prefill and decode backend; validated on 4x V100 32 GB, CUDA 12.8 | **MITNC: ideas only** | Shows that AWQ int4 and FA-style attention are practical on sm_70. |
| [haohervchb/GooseLLM](https://github.com/haohervchb/GooseLLM) | vLLM for V100 with a custom FlashAttention-2 kernel (`csrc/flash_attention_v100`, from "ai-bond") | check | A second independent Volta FA2; compare its tiling and softmax with our attn70 and V4a. |
| [sirCamp/flash-attention-legacy](https://github.com/sirCamp/flash-attention-legacy) | From-scratch FA2 on WMMA for Pascal and Volta: d=64/128, FP16, MHA/GQA/MQA; benched on a V100-SXM2-32GB (faster than eager from N≥2048) | check | GQA/MQA handling on Volta WMMA. Relevant to dsv41 V4a, glimmer split70/prefill70 and ncx MQA. |
| [FastAttention paper](https://arxiv.org/pdf/2410.16663) | Ports FA2 to Volta. Says FA2's softmax, causal masking and transposed layouts only work on Ampere+, so it redesigns the SRAM layout with CuTe for Volta | paper | The layout redesign is the part we have solved by hand (tile-order Q, swizzle); check for ideas we haven't used. |
| [SparkAttention paper](https://arxiv.org/pdf/2502.12784) | Volta MHA on m8n8k4 with a custom online softmax and kernel fusion; 1.80x average (up to 2.46x) over PyTorch on V100 | paper | m8n8k4-native attention and softmax designs (aimed at training, but the forward pass applies). |
| [Haru-neo/qengine](https://github.com/Haru-neo/qengine) ([write-up](https://dev.to/haru-neo/i-wrote-a-custom-cuda-inference-engine-to-run-qwen35-27b-on-130-mining-cards-732)) | A from-scratch engine for Qwen3.5/3.6 hybrids on CMP 100-210 cards (throttled V100 dies, sm_70). Avoids tensor cores: DP4A int8 and HFMA2 FP16 SIMD, a hand-written Q8_0 prefill, fused and split-K FlashAttention, 3-bit KV; reports +30–50 % decode over llama.cpp | check | A V100-family engine built around DP4A/HFMA2. For small-M decode, HFMA2 (about 31 TFLOPS FP16 SIMD on V100) may beat a tensor-core path whose overhead dominates. 3-bit KV for long context. |
| [LMDeploy TurboMind W4A16](https://lmdeploy.readthedocs.io/en/latest/quantization/w4a16.html) ([paper](https://arxiv.org/pdf/2508.15601)) | Lists V100 (sm70) for AWQ/GPTQ int4 INT4×FP16 GEMM | Apache-2.0 | A production int4×fp16 GEMM that includes an sm70 path. Study it for our Q4 / S4 expert GEMMs. |
| [Max73333/Qwen3.8-27B-GPTQ-Int4-V100](https://huggingface.co/Max73333/Qwen3.8-27B-GPTQ-Int4-V100) (pmaxx73/qwen38-v100) | GPTQ int4 on a V100-SXM2-32GB via patched vLLM, because newer AWQ/compressed-tensors kernels need cc ≥ 7.5 | check | Which GPTQ kernel it patched to run on sm_70. |
| [NVIDIA forum: V100 small-M Q4_K GEMM](https://forums.developer.nvidia.com/t/v100-small-m-q4-k-gemm-bottleneck-raw-gguf-layout-vs-prepacked-weight-cache/372844) ([summary](https://oracore.dev/en/news/v100-raw-gguf-vs-prepacked-weight-cache-en)) | Raw GGUF Q4_K vs a prepacked weight cache for batched decode (Qwen3-8B Q4_K_M, 73 tok/s at batch 4) | forum | The answer given: prepack the hottest GEMM path; `.cg` / `.ca` modifiers are "rarely the first lever" on V100. This matches our run-11 finding that `__ldcg` was a wash. |
| [FasterTransformer](https://www.github.com/NVIDIA/FasterTransformer) ([GPT guide](https://www.github.com/NVIDIA/FasterTransformer/blob/main/docs/gpt_guide.md)) | V100 MHA kernel in FP16 (v4.0); weight-only INT8 works on Volta (FP16 compute), full INT8 needs SM ≥ 7.5 | Apache-2.0 | Weight-only INT8 GEMV/GEMM on Volta with FP16 compute: the pattern for our 8-bit trunks (ncx S8_K, ling32 S8). |
| [CUTLASS / CuTe sm70 MMA atoms](https://docs.nvidia.com/cutlass/4.5.0/media/docs/cpp/cute/0t_mma_atom.html) (`mma_sm70.hpp`); [GTC 2019 CUTLASS deck](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9593-cutensor-high-performance-tensor-operations-in-cuda-v2.pdf) | The official quad-pair thread/value layouts for HMMA.884; spatially interleaved accumulator tiles; 16 B shared-memory access phases | BSD-3 | The reference for hand-loaded fragments and conflict-free smem layouts. Check our maps against `mma_sm70.hpp`. |
| [Dissecting Volta via microbenchmarking](https://arxiv.org/pdf/1804.06826) ([notes](https://kayzee3327.github.io/the-cuda-cache/blog/volta-details-via-microbenchmarking)) | Volta's register file has **2 banks × 64 bit**. An FFMA conflicts only when all three 32-bit sources are in one bank. Reuse-cache flags; register remapping gave up to 15 %. Latencies: L1 hit ~28 cycles, L2 hit ~193, L2 miss ~375, TLB miss ~1029 | paper | Sizing prefetch distances; a SASS-level bank-conflict check for the hottest loops. |
| [Markidis et al., NVIDIA Tensor Core programmability](https://arxiv.org/abs/1803.04014v1) | Tensor cores reach about 83 TFLOPS of the 125 TFLOPS peak on V100 in mixed precision | paper | A realistic ceiling for our GEMM kernels. |

**Larger-than-RAM MoE (the SSD tier):**

| Project / source | Idea | Why it matters to us |
| --- | --- | --- |
| [SGLang SSD Expert Pack (LMSYS)](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/) | Each (layer, expert) is one contiguous, independently addressable block; direct I/O; pinned memory only as **bounded staging**, not a host cache; async H2D; a GPU expert cache. Notes that a wrong prediction costs SSD bandwidth, staging and cache space, and the real expert still has to be read | Confirms our design (dsv41 repack = one fixed-stride blob per expert; ds-perf prefetch and staging). The "bounded staging, not a host cache" point matters for RAM-short boxes. |
| [FlashMoE](https://arxiv.org/html/2601.17063v1) | ML-based cache replacement approximating Belady's optimal policy for SSD-backed experts | A replacement-policy idea for dsv41's RAM store, hy4's `SsdExpertStore` heat eviction, and the core expert cache. |
| [ProMoE](https://arxiv.org/html/2410.22134v2) | Proactive prefetching: reactive misses leave the read on the critical path | Supports the router look-ahead prefetch (core S5a, ds-perf S4b). |
| [MoE-Infinity](https://ar5iv.labs.arxiv.org/html/2401.14361) | Activation-aware expert offloading, tracing which experts a request uses | Profile-driven residency (core `--expert-profile`, ling32 rank tables). |
| [llama.cpp #23324](https://github.com/ggml-org/llama.cpp/discussions/23324) / PR #33248 / [#27149](https://github.com/ggml-org/llama.cpp/discussions/23324) | Disk-backed MoE expert streaming and a host cache, **including a Windows/CUDA build with measured negative results** (RTX 4080, 32 GB RAM) | The Windows negative results are directly relevant to our Windows SSD work. Read them before tuning S5a/S4b. |
| [SSD offloading energy study](https://arxiv.org/html/2508.06978v1) | SSD-backed experts for DeepSeek-R1 cost about 4.9x the energy per token of HBM-resident experts | Set expectations for the official-precision DeepSeek run. |
| [Micro-Expert-Router](https://dev.to/randyap8wq/i-built-a-rust-inference-engine-that-streams-moe-expert-weights-from-nvme-ssds-no-gpu-required-3bie) | io_uring + O_DIRECT expert streaming (Rust, Linux) | Linux-side only; our Windows path uses IOCP plus NO_BUFFERING. |

**FP8 on a GPU without FP8:** no public V100 FP8 GEMM was found.
- [Intel FP8-Emulation-Toolkit](https://github.com/IntelLabs/FP8-Emulation-Toolkit) lists V100 as supported; it is PyTorch, useful as a reference.
- [NVIDIA ModelOpt `weight_dequant`](https://nvidia.github.io/Model-Optimizer/pr-preview/pr-2507/reference/generated/modelopt.torch.kernels.quantization.gemm.fp8_kernel.html) follows DeepSeek-V3's block-scaled FP8, but it is Triton, and **Triton does not support GPUs older than sm_80**.
- Our BM-S2 exact E4M3 path (decode to FP16, power-of-two scale in FP32) is ahead of what exists publicly.

**Toolchain facts to remember:**
- vLLM ≥ 0.20 wheels dropped sm_70 ([forum](https://discuss.vllm.ai/t/support-for-v100-sm-70-on-vllm-0-20/2605)).
- Triton needs sm_80+.
- flash-linear-attention's build omits compute_70 unless added by hand ([forum](https://discuss.pytorch.org/t/use-flash-linear-attention-on-sm-70-gpu/226039)).
- CUDA 13 cannot target sm_70. Keep the cuda12 packages carrying sm_70, as `build_cuda_windows.py` and the family scripts do today.

## Action items (ranked by expected value for effort)

| # | Idea | Where in Fox | Source | Effort / risk |
| --- | --- | --- | --- | --- |
| X1 | **Volta MMVQ / GEMV launch table.** Compare our Volta rows-per-block and nwarps choices with llama.cpp's Turing-table routing and anyei's `MMVQ_PARAMETERS_VOLTA`, then sweep nwarps/rows on the box. Bit-identical: only the launch shape changes. | core `native_mmvq.cu` (Volta table ~7403), ncx `trunk_dp` GEMV, ling32 `gemv_sk`/`moe_gemv`, glimmer `k_q4k_vec` | llama.cpp #29753, anyei fork (MIT) | small / low |
| X2 | **HFMA2 instead of tensor cores for small-M decode.** For M ≤ 4 the tensor-core setup (fragment loads, conversions, smem) can dominate. An HFMA2 (half2 FMA) GEMV with FP32 accumulation every k-block, or DP4A for int8 weights, as qengine does on sm_70 dies. A/B against our current decode kernels. | ling32 decode (`row_dot`, R45), dsv41 light rows, ncx, glimmer T=1 | qengine | medium / medium (bits change if accumulation changes) |
| X3 | **Check our fragment maps against CUTLASS `mma_sm70.hpp`** and llama.cpp's Volta permutation (`GGML_CUDA_MMA_NO_VOLTA_PERM`). It also explains the rows r / r+8 shared-phase bank conflicts we found: use CUTLASS's spatially interleaved accumulators and 16 B phase rules. | every hand-loaded m8n8k4/WMMA kernel (ling32 attn70, V3, dsv41 V4b, hy4 V6/R31, core V7b) | CUTLASS (BSD-3), ggml (MIT) | small / low |
| X4 | **Study TurboMind's sm70 int4×fp16 GEMM** (weight layout, dequant in registers, tile shapes) for our S4/Q4 expert GEMMs and the AWQ-style path on Volta. | core q4s experts, ling32 V3 MoE, inkling `k_ink_moe_wmma_f16*` | LMDeploy (Apache-2.0) | medium / medium |
| X5 | **A prepacked weight layout for the hottest decode GEMMs** (load-time repack into 16 B-aligned, fragment-ordered rows), instead of reading raw GGUF blocks. This is the forum thread's answer, and the same idea as ling32 `s8_packed` and Inkling R60. | core MMVQ paths, glimmer Q4_K, ncx S8_K trunk | NVIDIA forum; qengine | medium / low (needs VRAM for the packed copy, or an in-place repack) |
| X6 | **Look at GooseLLM's and sirCamp's Volta FA2 kernels**, and at the SparkAttention/FastAttention papers, for GQA/MQA tiling and online-softmax tricks we haven't used. Feed them into dsv41 V4a, glimmer split70 (R41) and ncx MQA (V5b). **Not 1Cat's backend: ideas only.** | the attention kernels above | GooseLLM, sirCamp (check licences), papers | small to read |
| X7 | **Volta register-bank check on the hottest loops.** 2 banks × 64 bit; an FFMA stalls only when all three sources share a bank. Dump SASS (`cuobjdump -sass`) for attn70, the V3 tile and the FP8 matvec, and count same-bank FFMA triples. If many, try reordering operands or accumulators in source, or a register-allocation hint. | ling32 attn70 / V3, dsv41 FP8 matvec | Volta microbenchmark paper | small to measure / hard to fix |
| X8 | **Prefetch distance from measured latencies** (L2 hit ~193 cycles, miss ~375). Check that our register prefetch covers at least one L2 miss, especially in the FP8 matvec, which reached only about 190 GB/s on sm_75. | dsv41 BM-S2 matvec, core R4, ling32 R47 | microbenchmark paper | small / low |
| X9 | **SSD tier policy:** treat pinned host memory as bounded staging, not a cache, on RAM-short boxes; try a learned or Belady-approximate replacement for the expert RAM store; read llama.cpp's Windows negative results before tuning. | dsv41 RAM store and mirror, hy4 `SsdExpertStore`, core expert cache, ling32 tier store | SGLang, FlashMoE, ProMoE, llama.cpp #23324 | medium / medium |
| X10 | **3-bit KV cache for very long context on 32 GB** (qengine fits 256K for a 27B over 3x16 GB). Consider for glimmer and inkling, where KV dominates VRAM at long context. | glimmer KV, inkling KV | qengine | large / medium (accuracy) |
| X11 | **Weight-only INT8 with FP16 compute** (FasterTransformer's Volta mode) for the 8-bit trunks: dequantise to FP16 in registers and run HMMA, instead of dp4a, for prefill-sized M. | ncx S8_K trunk prefill (replaces the N2 FP16 cache idea without its VRAM cost), ling32 S8 trunk | FasterTransformer (Apache-2.0) | medium / medium |
| X12 | **The GPTQ-on-V100 patch** (pmaxx73/qwen38-v100): see which kernel was patched for cc 7.0 and whether it shows a cheaper int4 path than ours. | reference | HF model card | small to read |

## Already in line with what others found

- `__ldcg` / cache modifiers: a wash in our run 11, and "rarely the first lever" per the forum.
- No Triton, no cp.async, no ldmatrix on sm_70: every Volta project works around these, as we do.
- The expert-blob-per-(layer, expert) layout and router look-ahead prefetch are the same design SGLang's Expert Pack and ProMoE describe.
