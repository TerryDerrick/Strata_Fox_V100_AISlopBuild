# V100 BigModels: DeepSeek-V4.1-Flash at official precision (`ds-official`, Run B)

This guide covers running DeepSeek-V4.1-Flash-1214 at DeepSeek's own precision in `strata-dsv41`: the FP8 trunk (E4M3, one ue8m0 scale per 32x32 block) and the FP4 experts (E2M1, one ue8m0 scale per 32 values). Nothing is re-quantized.

The box is one Tesla V100-SXM2-32GB with 192 GB of RAM and an NVMe SSD. The trunk stays on the GPU. The experts go to VRAM, then RAM, and the rest stream from the SSD. The Engram table is read from the official shards where they lie.

Branch: `bm/ds-official`. All three items belong to **Run B**. Save results in `docs/bench-results/2027-01-XX-v100-bigmodels-runB/ds-official/`.

## What changed

| ID | What | Switch (default) |
| --- | --- | --- |
| BM-S1 | `tools/ds4/official_to_gguf.py` repacks the 48 official shards into one GGUF that the engine loads. It is lossless and streams shard by shard with a few hundred MB of RAM.<br>- **Experts:** FP4 + ue8m0 become ggml MXFP4 by a nibble permutation. This is byte-identical to the DSpark-3 GGUF's MXFP4 copy of the same official experts, checked on real bytes.<br>- **FP8 trunk:** becomes GGUF type 200 `MXFP8` rows, with each 32x32 block's scale repeated on its 32 rows.<br>- **BF16 / F32 tensors:** copied byte for byte.<br>- **Engram:** left in shards 47-48.<br>- **Metadata** (tokenizer, chat template, Engram hash tables): taken from a GSQ-RCO shard `00001`.<br>`--verify`, `--verify-only` and `--verify-all` dequantise from both files and assert bit equality. `tools/ds4/ds41_tokens.py` encodes and decodes ids for the checks. | none (an offline tool). `--trunk fp8` is the default; `bf16` is lossless at 2x the trunk bytes; `q8_0` is lossy. |
| BM-S2 | The FP8 trunk type in dsv41 (`gg::kFmtFP8`):<br>- **Loader:** type 200 → dtype `MXFP8`. `mat_fp8` splits the codes and scales onto the device, flags each matrix FP16-exact and/or 32-row-uniform, and refuses NaN codes.<br>- **Decode matvec:** `fp8_mv_kernel`. E4M3 is decoded exactly by a bit shift into FP16, and each 32-block's F32 dot product is scaled in F32.<br>- **Prefill, FP16-exact matrices:** exact FP16 rows (`rows()`), then the usual cuBLAS / WMMA GEMM.<br>- **Prefill, other matrices:** `fp8_gemm`. On sm_70+ it is a WMMA kernel: two m16n16k16 MMAs per 32-wide k block into a zeroed F32 fragment, times the block's scale in F32. Other devices, or non-uniform scales, get a plain F32 kernel.<br>- **Other backends:** Metal and SYCL refuse the FP8 trunk with the reason. The CPU lane never reads trunk weights, so it needs no FP8 path. | `DS4_FP8_PREFILL=auto` (default) \| `exact` \| `f16`. The new paths only run for a model with FP8 matrices, so the GSQ-RCO builds run exactly as before. |
| BM-S3 | The launcher's `Official-FP8` build (`dsv41_family.py`, `dsv41_fit.py`, `setup.py`, `modelstate.py`):<br>- **Selection:** chosen by name, never recommended.<br>- **Download:** the 48 shards (475.25 GiB), config, index and the GSQ IQ1_S shard 00001, into `<models>/deepseek41/official`.<br>- **Repack:** `official_to_gguf.py --verify` writes `DeepSeek-V4.1-Flash-1214-Official-FP8.gguf` (278.31 GiB).<br>- **Launch:** `--engram <47>,<48>`, with DSpark `auto` and CPU vision on cards of 32 GB or less.<br>- **Context:** lowered only if the experts would get less than 2 GiB of VRAM. The V100 keeps 131,072 (see Placement). | none. `--model Official-FP8` (aliases: `official`, `fp8`). |

### Placement on the V100 (the plan's numbers)

**VRAM:**
- 8.13 GiB trunk: 6.57 GiB of FP8 matrices, 1.23 GiB LM head and 0.33 GiB of small tensors. The 1.23 GiB embedding table stays in pinned RAM.
- 1.18 GiB DSpark trunk.
- 1.0 GiB KV at 131,072.
- 0.9 GiB reserve.

That leaves **about 20.8 GiB of experts in VRAM**. The plan then puts about 179 GiB of experts in RAM and streams about 69 GiB from the SSD.

**Context:** the default 131,072 fits; the context was not lowered.

**Engram:** the 189 GiB Engram table is also read from the SSD, through the OS page cache, in competition with the expert RAM tier. Watch for this in the logs.

## Build on the box (PowerShell, repository root)

`tools/packaging/dsv41/build.py` turns tests off and builds every architecture, so use plain CMake:

```powershell
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 && cmake -G Ninja -S engine\src\dsv41 -B build\dsv41-v100 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON && cmake --build build\dsv41-v100 --target strata-dsv41 ds4_fp8_test ds4_q10_cuda_test ds4_q10_test ds4_rules_test ds4_sched_test'
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;$env:PATH"
```

The Python tests need numpy, regex and pytest:

```powershell
python -I -m pytest -q tools\ds4\test_official_to_gguf.py                           # 21 tests (synthetic checkpoint + 16 KB of real bytes)
python -I -m pytest -q terminal\tests\terminal\test_dsv41_official.py terminal\tests\terminal\test_dsv41_family.py
```

**Pass:** all of them pass.

## Run B test plan

Set these once. Put the models on the NVMe:

```powershell
$M   = "D:\models\deepseek41"                 # change to the real folder
$OFF = "$M\official"
$GG  = "$M\DeepSeek-V4.1-Flash-1214-Official-FP8.gguf"
$EG  = "$OFF\model-00047-of-00048.safetensors,$OFF\model-00048-of-00048.safetensors"
$EXE = ".\build\dsv41-v100\strata-dsv41.exe"
$R   = "docs\bench-results\2027-01-XX-v100-bigmodels-runB\ds-official"; New-Item -ItemType Directory -Force $R | Out-Null
```

### 1. Download the official checkpoint

Pick one of two ways.

**(a) The launcher, which also repacks (step 2):**

```powershell
strata launch --family deepseek41 --model Official-FP8 --plan     # the plan: save its output as $R\plan.txt
strata launch --family deepseek41 --model Official-FP8 --yes --no-tui
```

The launcher downloads into `<models>\deepseek41\official`: 48 shards, `config.json`, `model.safetensors.index.json`, and `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf` (5.8 MB of metadata). It then runs the repack with `--verify`. The released engine cannot run the FP8 trunk; only this branch's build can. So for steps 3-5, use `$EXE` as below, or copy `strata-dsv41.exe` over the installed component's.

**(b) By hand (parallel downloads, usually faster):**

```powershell
pip install -U "huggingface_hub[cli]"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir $OFF --include "model-*.safetensors" "config.json" "model.safetensors.index.json"
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf --local-dir $OFF
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --local-dir $M
```

**Size:** 510,296,712,944 bytes (475.25 GiB) plus about 7.5 MB. Shards 47 and 48 are 101.5 GB each.

**Time:** about 1.2 h at 1 Gbit/s (about 115 MB/s), 2.4 h at 500 Mbit/s and 12 h at 100 Mbit/s.

**Disk:** about 800 GB free, for the shards plus the repacked GGUF.

**Record:** the wall time and the average MB/s, in `$R\download.txt`.

### 2. Repack, then verify

```powershell
Measure-Command { python -I tools\ds4\official_to_gguf.py --src $OFF --meta "$OFF\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf" --out $GG --verify 2>&1 | Tee-Object $R\repack.log } | Out-File -Append $R\repack.log
python -I tools\ds4\official_to_gguf.py --src $OFF --meta "$OFF\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf" --out $GG --verify-only --verify-samples 512 2>&1 | Tee-Object $R\verify512.log
```

Skip the first command if the launcher already repacked. To check every tensor, add `--verify-all` to the second command; it reads the whole output again.

**What it does:** it reads about 290 GB of the shards (none of 47-48) and writes 298,831,551,488 bytes plus about 6 MB of header. The log prints GiB and MB/s per shard.

**Expect:** 10-30 minutes, limited by the SSD. The expert conversion runs on min(8, CPUs) threads; `--threads N` changes that.

**Pass:**
- `wrote 278.3x GiB (1044 tensors)`, and `DeepSeek-V4.1-Flash-1214-Official-FP8.gguf` exists with no `.part` beside it.
- `verify: OK - ... bit-identical` from both commands.
- Any `verify:` difference, a `NaN code` or a `NaN scale` stops the run as a failure.

### 3. FP8 parity test program

```powershell
.\build\dsv41-v100\ds4_fp8_test.exe 2>&1 | Tee-Object $R\fp8_test.log
.\build\dsv41-v100\ds4_fp8_test.exe --bench 2>&1 | Tee-Object $R\fp8_bench.log
```

**What it checks:**
- **rows():** FP16 rows of an FP16-exact matrix and BF16 rows of any matrix equal the exact weights bit for bit.
- **mv():** 1-16 activations, aligned and unaligned paths, against an F64 reference, with scales from 2^-25 to 2^10.
- **fp8_gemm:** the WMMA path and the F32 path, partial tiles, beta, and per-row scales.
- **Weights FP16 cannot hold (2^-28):** FP16 rows lose them, and fp8_gemm stays exact.

**Pass:** `ALL ds4_fp8_test CHECKS PASSED`, exit 0. The tolerance is 1e-5 × Σ|w·x|.

**Reference:** on a local RTX 2070 Max-Q (sm_75, running the sm_70 binary), this program passes.

**Bench, for the record** (the same local card): the FP8 matvec took 0.8-0.9x BF16's time for half the bytes, at about 190 GB/s; it is instruction-bound on that card. `fp8_gemm` WMMA ran at 5-9.8 TFLOPS.

**V100 expectation:** the V100 has about 2x more instructions per byte of bandwidth, so expect the FP8 matvec at or below 0.6x BF16's time. Report the table.

### 4. Run the model

Run each command in its own PowerShell window. While decoding, log the SSD in a second window:

```powershell
Get-Counter '\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Reads/sec' -SampleInterval 1 -MaxSamples 300 | Export-Counter -Path $R\ssd-<step>.csv -FileFormat CSV
```

**(a) A short greedy prompt:**

```powershell
$ids = python -I tools\ds4\ds41_tokens.py encode --gguf $GG --bos --text "The capital of France is"
& $EXE --model $GG --engram $EG --dspark off --vision off --max-context 131072 --eos 1 --verbose --ids $ids --n 48 2> $R\greedy.log > $R\greedy.ids
python -I tools\ds4\ds41_tokens.py decode --gguf $GG --ids-file $R\greedy.ids | Tee-Object $R\greedy.txt
```

**Record from `greedy.log`:**
- The load and placement lines: `ds4: expert share ...` (VRAM experts), `ds4: RAM tier: N experts (X GB of RAM) ...`, and `... read in place from the model's files` (the SSD part).
- Any `FP8 weights outside FP16's exact range` lines. Expect only the two `layers.{1,14}.engram.wkv`.
- `prompt: ...` and `decode: N tokens in T ms (X tok/s) ...`.

**(b) A 4K prompt, then tokens/s.** The prompt is the quant-quality texts, cut to 4096 tokens:

```powershell
Get-Content terminal\data\quant_quality\v1\code.txt,terminal\data\quant_quality\v1\docs.txt,terminal\data\quant_quality\v1\english.txt,terminal\data\quant_quality\v1\multilingual.txt,terminal\data\quant_quality\v1\agent.txt | Set-Content -Encoding utf8 $R\p4k.txt
$ids4k = python -I tools\ds4\ds41_tokens.py encode --gguf $GG --bos --file $R\p4k.txt --max 4096
& $EXE --model $GG --engram $EG --dspark off --vision off --max-context 131072 --eos 1 --verbose --ids $ids4k --n 256 2> $R\p4k.log > $R\p4k.ids
$env:DS4_FP8_PREFILL = "exact"; & $EXE --model $GG --engram $EG --dspark off --vision off --max-context 131072 --eos 1 --verbose --ids $ids4k --n 256 2> $R\p4k-exact.log > $R\p4k-exact.ids; Remove-Item Env:DS4_FP8_PREFILL
& $EXE --model $GG --engram $EG --dspark-gguf "$M\dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf" --dspark auto --vision off --max-context 131072 --eos 1 --verbose --ids $ids4k --n 256 2> $R\p4k-dspark.log > $R\p4k-dspark.ids
```

**Record:**
- From each log: the `prompt:` line (prefill tok/s) and the `decode:` line (tok/s, and the CPU-lane and streamed expert counts on that line).
- The `ssd-*.csv` mean and peak read rates.
- The VRAM / RAM / SSD GiB from the placement lines, in `$R\summary.md`.

**Pass:**
- Every run finishes with no `ds4 gguf` launch error.
- `p4k.ids` and `p4k-exact.ids` agree on at least their first 32 tokens. The two prefill paths hold the same weights and differ only in summation order in the Engram `wkv`.

**Default flip:** `DS4_FP8_PREFILL` goes to `exact` only if `p4k-exact.log`'s prompt time is ≤ 1.02x `p4k.log`'s; otherwise `auto` stays.

### 5. Coherence check

There is no exact reference for the official weights on this box, so there are three checks.

**(a) Sanity prompts.** Run step 4a's command with each text below (`--n 64`), and save the decoded text to `$R\sanity-<n>.txt`:
- `The capital of France is`
- `def fibonacci(n):`
- `Q: What is 17 * 23?\nA:`
- `The three primary colors are`

**Pass:** fluent, on-topic continuations, and factually right where there is a fact: Paris; a working Fibonacci; 391.

**Fail:** repeated tokens, or text in the wrong language or script. Either points at a decode or scale bug.

**(b) Perplexity, and a loose KL against IQ2_XXS.** This uses the engine's `--score` and `terminal\tools\quant_quality.py`. Both runs use the same official Engram shards, so only the trunk and experts differ:

```powershell
python terminal\tools\strata_tokenizer.py --gguf $GG --out $R\tok
python terminal\tools\quant_quality.py ids --tokenizer $R\tok\tokenizer --out $R\ds41.ids.json
& $EXE --model $GG --engram $EG --dspark off --vision off --eos 1 --score $R\ds41.ids.json --score-out $R\official.tsv 2> $R\score-official.log
& $EXE --model "$M\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf" --engram $EG --dspark off --vision off --eos 1 --score $R\ds41.ids.json --score-out $R\iq2xxs.tsv 2> $R\score-iq2xxs.log
python terminal\tools\quant_quality.py compare $R\official.tsv $R\iq2xxs.tsv --segments | Tee-Object $R\kl-official-vs-iq2xxs.txt
```

The IQ2_XXS run needs its 5 shards in `$M`.

**Pass:**
- Official perplexity is finite on every segment, with overall perplexity ≤ 1.02x IQ2_XXS's. The official precision should score as well as or better than 2 bpw.
- Top-1 agreement of IQ2_XXS with the official run is ≥ 75%.
- Mean KL(official ‖ IQ2_XXS) is < 0.5 nats.

**Fail:** a broken FP8 or FP4 decode shows as perplexity in the hundreds and agreement under 30%.

**(c) Prefill-path parity on the real model:**

```powershell
$env:DS4_FP8_PREFILL = "exact"; & $EXE --model $GG --engram $EG --dspark off --vision off --eos 1 --score $R\ds41.ids.json --score-out $R\official-exact.tsv 2> $R\score-official-exact.log; Remove-Item Env:DS4_FP8_PREFILL
python terminal\tools\quant_quality.py compare $R\official.tsv $R\official-exact.tsv | Tee-Object $R\kl-auto-vs-exact.txt
```

**Pass:** top-1 agreement ≥ 99.5% and mean KL < 1e-3.

## Files to save under `docs/bench-results/2027-01-XX-v100-bigmodels-runB/ds-official/`

- `plan.txt`
- `download.txt`
- `repack.log`
- `verify512.log`
- `fp8_test.log`
- `fp8_bench.log`
- `greedy.log` and `greedy.txt`
- `p4k*.log`
- `ssd-*.csv`
- `sanity-*.txt`
- `score-*.log`
- `kl-*.txt`
- a `summary.md`: download time; repack time; VRAM / RAM / SSD GiB; prefill and decode tok/s, with and without DSpark; SSD MB/s; perplexity and agreement

You do not need to keep the `.tsv` files or `ds41.ids.json`; they are large and can be regenerated.

## Checked here, and not

**Checked here:**
- All of the new code builds for sm_70 with STACK 0: `fp8_mv_kernel` 26-74 registers, `fp8_gemm_wmma_kernel` 124 registers / 18,432 B smem, `fp8_gemm_simt_kernel` 63, `fp8_rows_kernel` 24.
- `ds4_gguf.cu`, `ds4_model.cu` and `ds4_fp8_test.cu` also compile for sm_86.
- The dsv41 unit tests run, and `ds4_fp8_test` passes on an sm_75 laptop card.
- All Python tests pass.
- The repack plan matches the real checkpoint's 48 headers: 1044 tensors and 278.31 GiB.

**Not checked here:**
- The engine loading the real Official GGUF. That needs the 510 GB download.
- The launcher's download-and-repack flow.
- HIP, Metal and SYCL compiles.
- The V100 itself.
