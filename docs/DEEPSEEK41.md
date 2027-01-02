# DeepSeek-V4.1-Flash-1214 (`strata-dsv41`)

Strata runs [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) directly from 5-shard [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) files on its dedicated shape engine (`strata-dsv41`, package shape `dsv41`), with no pack conversion step.

## Quick start

```sh
strata launch --family deepseek41 --model GSQ-RCO-IQ1_S --plan
strata launch --family deepseek41 --model GSQ-RCO-IQ1_S --yes --no-tui
```

## Supported quantizations

| Build | Bit width | 5-shard total | MoE experts | Recommended hardware |
| --- | ---: | ---: | ---: | --- |
| **GSQ-RCO-IQ1\_S** *(default)* | 1.50 bpw | 96.71 GiB | 91.87 GiB | 12–24 GiB GPU + 96–128 GiB RAM |
| **GSQ-RCO-IQ1\_M** | 1.75 bpw | 112.73 GiB | 107.89 GiB | 16–32 GiB GPU + 128 GiB RAM |
| **GSQ-RCO-IQ2\_XXS** | 2.00 bpw | 129.27 GiB | 124.21 GiB | 24–32 GiB GPU + 128–192 GiB RAM or UMA |

The dense trunk is ~5.8 GiB and stays pinned on the GPU, while hot experts fill remaining VRAM and cold experts spill automatically to host RAM or SSD.

## Official precision (`Official-FP8`)

DeepSeek's own weights, not re-quantized: the FP8 trunk (E4M3, one ue8m0 scale per 32x32 block) and the FP4 routed experts (E2M1, one ue8m0 scale per 32 values).

```sh
strata launch --family deepseek41 --model Official-FP8 --plan
strata launch --family deepseek41 --model Official-FP8 --yes --no-tui
```

| | Size | What it is |
| --- | ---: | --- |
| Download | 475.25 GiB | the 48 official shards (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), `config.json`, the index, and the 5.8 MB first shard of the GSQ-RCO IQ1_S build (tokenizer, chat template and Engram hash tables), into `<models>/deepseek41/official` |
| Repacked model | 278.31 GiB | `DeepSeek-V4.1-Flash-1214-Official-FP8.gguf`: 268.95 GiB of experts as MXFP4, the FP8 trunk as MXFP8 rows, BF16/F32 tensors as they are |
| Engram | 189.13 GiB | read from the official shards 47-48 where they lie (`--engram <47>,<48>`) |
| GPU trunk | 8.13 GiB | the FP8 matrices (6.57) + the LM head (1.23) + small tensors; the embedding table stays in pinned host memory |

Setup downloads the shards, then runs the repack once (`tools/ds4/official_to_gguf.py --verify`). The repack is lossless and streams one shard at a time, with a few hundred MB of RAM:
- **Experts:** the FP4 codes and their scale bytes become ggml MXFP4 blocks by a nibble permutation. This is byte-identical to the DSpark-3 GGUF's MXFP4 copy of the same official experts.
- **Trunk:** each 32x32 block's scale is repeated on its 32 rows (Strata-private GGUF type 200, `MXFP8`), so the trunk takes 1/32 more bytes.
- **Verify:** `--verify` decodes sample tensors from both files and asserts bit equality.

Disk: about 800 GB while both the shards and the GGUF are there. Shards 1-46 can be deleted by hand after the repack has verified; 47-48 are the Engram table.

**Placement:** the trunk stays on the GPU, and the experts go VRAM, then RAM, then the SSD. On cards of 32 GB or less, the drafter runs `auto` and vision runs on the CPU, so more VRAM goes to experts. For a 32 GB card with 192 GB of RAM, the plan is about 20.8 GiB of experts in VRAM, 179 GiB in RAM and 69 GiB streamed from the SSD.

**Context:** the default 131,072 stands. On a 32 GB card, trunk + drafter trunk + KV + reserve come to about 11.2 GiB. The plan lowers the context only when the experts would get less than 2 GiB of VRAM.

**Engine:** the FP8 trunk runs on CUDA and HIP; Metal and SYCL refuse it with the reason.
- **Decode:** exact. Each weight is the E4M3 value decoded exactly, and each 32-value block's F32 dot product is scaled in F32.
- **Prefill, default:** a matrix whose scaled weights are all FP16 values is decoded to FP16 rows for the usual GEMM. A matrix with weights outside FP16's range takes an exact FP8 kernel (WMMA on sm_70+, F32 elsewhere): in the official checkpoint, the Engram `wkv` has blocks at 2^-19.
- **`DS4_FP8_PREFILL`:** `auto` (the default), `exact` (the FP8 kernel for every matrix, for an A/B) or `f16` (diagnostic only: rounds the weights that do not fit FP16).

## Built-in companions

- **Engram table (3-format auto-selection):** Strata automatically selects the best local Engram table beside the model in priority order:
  1. `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` (**103.00 GiB**, default download)
  2. `DeepSeek-V4.1-Flash-1214-Engram-Q8_0.gguf` (**100.8 GiB**, local sidecar / custom mirror)
  3. Official 1214 MXFP8 safetensors (`model-00047-of-00048.safetensors` + `model-00048-of-00048.safetensors`, **189.12 GiB**)
- **DSpark-3 MoE drafter:** `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` (**7.92 GiB**), ON by default with adaptive backoff.
- **Vision:** `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (**0.48 GiB**) or `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` (**0.91 GiB**).

## Hardware support

- **NVIDIA (CUDA):** Windows x86-64, Linux x86-64, and NVIDIA DGX Spark (Linux ARM64)
- **AMD (HIP):** Windows and Linux
- **Intel Arc (SYCL):** Windows (Linux SYCL is planned for a later release)
- **Apple Silicon (Metal):** macOS ARM64

Context scales up to 1M tokens (`1,048,576`; default `131,072`). Sampling defaults follow the official model card (`temperature=1.0`, `top_p=1.0`), with reasoning effort levels `none`, `low`, `medium`, `high` *(default)*, and `max`.
