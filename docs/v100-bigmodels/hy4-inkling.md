# V100 BigModels: Hy4 and Inkling (branch bm/hy4-inkling)

This guide covers what branch `bm/hy4-inkling` changed in the two Hy4 programs (`strata-hy4`, the SQ `.strata` engine, and `strata-hy4-gguf`, the Hy4.1-Flash GGUF engine) and in Inkling (`strata-inkling`). For each change it gives the switch, the test run it belongs to, and how to build, test and judge it on the V100 box: Tesla V100-SXM2-32GB (sm_70), 192 GB RAM, Windows 11, MSVC 14.44, CUDA 12.8. All commands are PowerShell, run from the repo root.

Both engines fit entirely in this box (32 GB VRAM + 192 GB RAM). So the work is V100 speed, one SSD-tier item (BM-H1) that needs a simulated low-RAM run, and making Inkling buildable on Windows.

**Nothing here has run on a GPU.** On the dev PC only per-file `nvcc` compile checks were made; section 8 lists them. The owner's rule is now "no full builds on the dev PC", so every full build below runs first on the box.

## Contents
1. [Model files and outputs](#1-model-files-and-outputs)
2. [Builds on the box](#2-builds-on-the-box)
3. [Run A: kernel tests that need no model (run these first)](#3-run-a-kernel-tests-that-need-no-model)
4. [Run A: tests and benches with models](#4-run-a-model-tests-and-benches)
5. [Run B: BM-H1, the hy4-gguf SSD tier](#5-run-b-bm-h1-the-hy4-gguf-ssd-tier)
6. [Guide-only sweeps of existing switches](#6-guide-only-sweeps)
7. [Items checked and not changed, or skipped](#7-items-checked-and-not-changed-or-skipped)
8. [What was checked on the dev PC](#8-what-was-checked-on-the-dev-pc)

## Switches at a glance

| ID | Engine | Switch | Default | Run | Bit-identical to default? |
|---|---|---|---|---|---|
| BM-V6 | strata-hy4 | `HY4_SM70_NATIVE=1` (env) | 0 | A | No: the FP32 summation order changes; checked with a tolerance |
| BM-R30 | strata-hy4-gguf | none (always on) | on | A | Yes wherever the old code was finite; only would-be infs change |
| BM-R31 | strata-hy4-gguf | `STRATA_HY4_FLASH_MLA70_ROWB=1` (env) | 0 | A | Expected yes: same products, same k-steps |
| BM-R32 | strata-hy4 | build flag `-DHY4_SM70_GEMM_LEGACY` turns it **off** | on | A | Yes (same data into the same MMAs) |
| BM-H1 | strata-hy4-gguf | `STRATA_HY4_FLASH_SSD_GBPS=auto` (env) | fixed 4.5 GB/s | B | Only the superchunk size can change (no numerics) |
| BM-I1 | strata-inkling | `STRATA_INK_DFLASH2_F16=1` (env) | 0 | A | No: drafts change; the target still verifies every token |
| BM-R60 | strata-inkling | `STRATA_INK_SK_WORD_LOADS=1` (env) | 0 | A | Expected yes: same words, same dp4a order |
| BM-P1 | packaging | `tools/packaging/inkling/build_windows.py`; `release_fox.py plan --with-inkling` | off in the release | none | n/a |

What decides each default flip is in that item's section.

---

## 1. Model files and outputs

| Name in this guide | File | Used by |
|---|---|---|
| `$HY4SQ` | Hy4-Flash SQ `.strata` pack (SQ-128 or SQ-64), e.g. `D:\models\Hy4-Flash-SQ-128.strata` | strata-hy4 |
| `$HY4ENG` | the Engram file that ships with it, e.g. `Engram-Q8.strata` | strata-hy4 (`--engram`) |
| `$HY4GG` | Hy4.1-Flash GGUF, Q4_K_M (first shard), e.g. `D:\models\Hy4.1-Flash-Q4_K_M-00001-of-000NN.gguf` | strata-hy4-gguf |
| `$HY4PACK` | the pack directory the GGUF engine uses (`--pack`) | strata-hy4-gguf |
| `$INK` | an Inkling-2-Mini SQ `.strata` build whose experts are S_K (S2..S8) | strata-inkling |
| `$INKDF2` | its DFlash2 drafter, `dflash2.safetensors` (beside the model, or point `STRATA_INK_DFLASH2` at it) | BM-I1 |
| `ids.txt` | a token-id prompt file (about 512 ids) for strata-hy4 `--tokens` and strata-inkling `--prompt-ids @ids.txt` | all |

Set them once per PowerShell session, for example:

```powershell
$HY4SQ="D:\models\Hy4-Flash-SQ-128.strata"; $HY4ENG="D:\models\Engram-Q8.strata"
$HY4GG="D:\models\Hy4.1-Flash-Q4_K_M-00001-of-00004.gguf"; $HY4PACK="D:\models\hy4pack"
$INK="D:\models\Inkling-2-Mini-SQ.strata"
$R="docs\bench-results\2027-01-XX-v100-bigmodels-runA"; New-Item -ItemType Directory -Force $R | Out-Null
```

Save every output file named in this guide under `docs/bench-results/2027-01-XX-v100-bigmodels-run<A|B>/` (use `$R`). Lock the clocks as in earlier runs, and compare timings only within one session.

---

## 2. Builds on the box

Every build uses MSVC 14.44 and CUDA 12.8. Run them from an "x64 Native Tools" PowerShell, or `cmd /c` after `vcvars64.bat`.

### 2.1 Both Hy4 programs (strata-hy4 and strata-hy4-gguf), sm_70 only

`tools/packaging/hy4/build_cuda.py` builds a fat binary for all of CUDA 12's architectures. Use `--archs 70` for the test runs, because one architecture builds much faster:

```powershell
python -I tools/packaging/hy4/build_cuda.py --variant cuda12 --platform windows-x86_64 --archs 70 --build-dir build-hy4-70 --out out-hy4-70
```

The test programs are not in ALL. Build them in the same build directory:

```powershell
cmake --build build-hy4-70 --target strata-hy4-mla-test hy4_flash_tc_legacy_test
```

### 2.2 The BM-R32 A/B build (strata-hy4 with the old sm_70 GEMM loops)

BM-R32 is on by default. This second build turns it off, for the byte-compare in 4.2:

```powershell
cmake -G Ninja -S engine -B build-hy4-70-legacy -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_HY4=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF "-DCMAKE_CUDA_ARCHITECTURES=70-real" "-DCMAKE_CUDA_FLAGS=-DHY4_SM70_GEMM_LEGACY"
cmake --build build-hy4-70-legacy --target strata-hy4
```

### 2.3 strata-inkling (BM-P1, new Windows script)

```powershell
python -I tools/packaging/inkling/build_windows.py --variant cuda12 --archs 70 --cuda-root "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8" --vcvars "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat" --build-dir build-ink-70 --out out-ink-70
```

- The script configures `engine/src/inkling2` (Ninja, Release, `STRATA_ENABLE_CUDA=ON`, `STRATA_INK_CUDA_ARCHS=70`, `STRATA_INK_VERSION` = the engine version) and builds the target `strata-inkling`.
- It then stages and packages the result with `package_engine.py --shape inkling2`: package id `strata-inkling`, folder `<ver>-windows-x86_64-cuda-cuda12`, bundled CUDA / VC runtime DLLs. `release/verify_pkg_manifest.py` checks the package.
- The script fails if `strata-inkling.exe --version` does not print exactly `strata-inkling <engine version>`. The version now comes from `engine/CMakeLists.txt` (0.1.100.1 on this branch; 0.1.101 after the 0.2.49 merge). Before this change it printed `0.1.83`.
- Pass `--dry-run` to see the plan without building. Leave `--archs` out for a release build (it then covers `60;61;70;75;80;86;89;120`).

**Pass:** the script ends without an error, and `out-ink-70` holds the package folder. Save the console log as `$R\p1-inkling-build.log`.

The test build of R60 (3.3) is a single `nvcc` command.

### 2.4 Release (not for the test runs)

`python tools/fork/release_fox.py plan --with-inkling ...` adds the Windows CUDA Inkling packages to the rebuilt families. Those packages are then built by `build` and `assemble`, and dropped from the carried upstream rules. **Without the flag, the release is exactly as before**; the unit tests in `tools/packaging/inkling/test_build_windows.py` check that.

---

## 3. Run A: kernel tests that need no model

Run these first. They need only the builds from section 2.

### 3.1 BM-V6: native sm_70 MLA attention in strata-hy4 (`HY4_SM70_NATIVE`)

**What changed**
- `k_attend_host_kv` is the CUDA decode and verify attention (M ≤ 16, and every Q8-KV launch). On sm_70 it ran each m16n8k16 through `mma_16816_sm70`, which is a `__noinline__` call with about 20 shuffles and 2 HMMA.884, half of whose products are thrown away. ptxas showed a 272-byte stack for it.
- The new kernel `k_attend_host_kv70` computes Q@Kᵀ and P@V natively, 16x16 per warp per HMMA.884, with no shuffles in either inner loop:
  - Q@Kᵀ splits K into quarters per warp and uses a bank-conflict-free key order.
  - P@V reads V straight from the row-major tile with `mma.m8n8k4.row.row`: one LDS.64 per B fragment instead of four scalar loads.
  - sP pitch is 20.
  - The epilogue writes from the HMMA layout.
- In the prefill kernel `k_attend_wmma<true>`, P@V uses the same row-major-B HMMA instead of four scalar `sV` loads, and the epilogue is native.
- The default kernels are unchanged: the sm_70 SASS of all 79 default kernels in `mla_attn.hip.cpp` is byte-identical to before.
- Registers and STACK (sm_70):

  | Kernel | Before | After |
  |---|---|---|
  | `k_attend_host_kv<fp16>` | 134 regs, stack 272 | `host_kv70<fp16>`: 154 regs, **stack 0** |
  | `k_attend_host_kv<q8>` | 126 regs, stack 272 | `host_kv70<q8>`: 146 regs, **stack 0** |
  | `k_attend_wmma` | 243 regs, stack 0 | `k_attend_wmma<true>`: 172 regs, stack 0 |

  Static smem is 42.2–42.7 KB (under 48 KB).

**Switch:** the env `HY4_SM70_NATIVE=1` (default 0). It acts only on a device of compute capability 7.0; tests can force it with `g_mla_sm70_native`. Run A.

**Test**
```powershell
# 1) native vs default on the same data (FP16 and Q8 KV; decode, verify, prefill) with timings
build-hy4-70\strata-hy4-mla-test.exe --sm70-ab | Tee-Object $R\v6-mla-ab.txt
# 2) the double-precision reference tests on the native kernels, and on the default kernels for comparison
$env:HY4_SM70_NATIVE="1"; build-hy4-70\strata-hy4-mla-test.exe --perf | Tee-Object $R\v6-mla-ref-native.txt
$env:HY4_SM70_NATIVE="0"; build-hy4-70\strata-hy4-mla-test.exe --perf | Tee-Object $R\v6-mla-ref-default.txt
Remove-Item Env:HY4_SM70_NATIVE
# 3) optional: the real-layer cases with the model
$env:HY4_SM70_NATIVE="1"; build-hy4-70\strata-hy4-mla-test.exe --model $HY4SQ | Tee-Object $R\v6-mla-real-native.txt; Remove-Item Env:HY4_SM70_NATIVE
```

**Pass**
- `--sm70-ab` prints `ALL PASSED`: every `AB` line has rel < 3e-3, and none is NaN.
- Both reference runs print `ALL PASSED`: rel_max < 2e-3 against double precision, as before.
- `differing halves` shows how many outputs differ by at least one ulp. Expect a non-zero count, because the order of the FP32 sums differs.
- If `AB` lines show rel around 1 (wrong values), the `.row.row` fragment map is wrong. Keep the default, and save the output for me.

**Bench:** the `AB` lines give default ms and native ms per shape. `--perf` gives the decode/prefill timings in both modes.

**Flip the default** when all three runs pass, native is faster on the decode lines (M = 1, 8, 16) and on the prefill lines, and the end-to-end check in 4.1 is good.

### 3.2 BM-R30 and BM-R31: hy4-gguf sm_70 MLA (`mla_hmma_sm70_k`)

**BM-R30** (always on)
- Q and the FP32 KV now go to FP16 with the indexer's ±65504 clamp (`f2h2_sat`). This applies to the sm_70 and sm_75 kernels' Q load and the FP32 KV loader.
- For |x| < 65520 the result is bit-identical. Only values that used to become inf (which made the whole score row NaN) now become ±65504.
- The SASS of the default kernels differs from before only by added FMNMX instructions: 72 per kernel, 216 for FP32 KV.
- It was not shown that q_abs or the KV ever reach 65504 on real prompts. This removes the failure mode at no cost.

**BM-R31** (`STRATA_HY4_FLASH_MLA70_ROWB=1`, default 0)
- P@V builds each B fragment with one LDS.64 through `mma.m8n8k4.row.row`, instead of 4 scalar `__half_as_ushort` loads and 2 packs.
- The column blocks are remapped so the 16-lane phase is bank-conflict-free. The epilogue uses the same map.
- Every output element gets the same 16 products in the same k-steps, so the result is expected to be bit-identical.
- Registers (sm_70): 118–122 with ROWB against 120–123 without, STACK 0 for all 8 instantiations, under `__launch_bounds__(256, 2)`.
- Not done: keeping Q in registers (optional in the review). The kernel is already at about 122 of the 128 registers that (256,2) allows.

**Test** (no model)
```powershell
$env:HY4_TC_DUMP="$R\r31-rowb0.bin"; $env:STRATA_HY4_FLASH_MLA70_ROWB="0"; build-hy4-70\hy4_flash_tc_legacy_test.exe | Tee-Object $R\r31-tc-rowb0.txt
$env:HY4_TC_DUMP="$R\r31-rowb1.bin"; $env:STRATA_HY4_FLASH_MLA70_ROWB="1"; build-hy4-70\hy4_flash_tc_legacy_test.exe | Tee-Object $R\r31-tc-rowb1.txt
Remove-Item Env:HY4_TC_DUMP, Env:STRATA_HY4_FLASH_MLA70_ROWB
fc.exe /b $R\r31-rowb0.bin $R\r31-rowb1.bin > $R\r31-fc.txt; "fc exit $LASTEXITCODE"
```
The test covers several cases, each with its own n_split from `mla_hmma_legacy_suggest_splits`.

**Pass**
- Both runs print PASS on every MLA line.
- `fc` reports "no differences encountered" (exit 0).
- The hmma ms column is lower at ROWB=1.

**Flip the default** when the dump is byte-identical and ROWB=1 is faster.

### 3.3 BM-R60: Inkling S_K decode experts, aligned word loads (`STRATA_INK_SK_WORD_LOADS`)

**What changed**
- S_K superblocks are 4k+2 bytes, so each 32-byte group is only 2-byte aligned. `ld32_u` was two 16-bit loads: 16 per group, about 32 sectors per warp instruction.
- The `WL` instantiations of `k_ink_moe_gu_sk_fmt` / `k_ink_moe_dn_sk_fmt` read the same bytes with aligned 4-byte loads plus `__funnelshift_r`: 9 loads per group instead of 16 (17 instead of 32 for S8_K).
- The words and the dp4a order are unchanged. S1_5 keeps its byte loads.
- Default kernels: all 600 are SASS-identical to before.
- Registers for the 36 WL kernels (sm_70): 76–80 at M=1, 83–90 at M=4, 140–168 at M=16. All have STACK 0, and also on sm_86.
- Upstream 0.2.49 (152fb9b85) does not touch these kernels. It changes only the dispatch around them, so this change re-applies on the merged tree.

**Switch:** the env `STRATA_INK_SK_WORD_LOADS=1` (default 0). Run A.

**Test** (no model)
```powershell
nvcc -std=c++20 -O2 --expt-relaxed-constexpr -arch=sm_70 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -DWIN32_LEAN_AND_MEAN -Iengine/src/inkling2/cuda -Iengine/src/inkling2 -Iengine/include -lcublas engine/src/inkling2/cuda/ink_sk_wordload_test.cu -o ink_sk_wordload_test.exe
.\ink_sk_wordload_test.exe --reps 200 | Tee-Object $R\r60-wordload-test.txt
```

**Pass:** every part1 and part2 line says PASS, and the exit code is 0. Part 2 is a byte-identical `h_f32` / `y_pair` at M = 1 and 4. The A/B timings per format are printed too.

**Flip the default** when this passes, 4.4 shows an identical fingerprint, and decode tok/s goes up.

---

## 4. Run A: model tests and benches

### 4.1 strata-hy4 end to end: BM-V6 and BM-R32 (needs `$HY4SQ`, `$HY4ENG`, `ids.txt`)

The output is the logits of a greedy run. Each run writes `logits.npy` into its `--out` folder.

```powershell
$run = { param($exe, $tag) & $exe --model $HY4SQ --engram $HY4ENG --tokens ids.txt --gen 64 --greedy --det 1 --save-logits --out "$R\$tag" 2>&1 | Tee-Object "$R\$tag.log" }
New-Item -ItemType Directory -Force "$R\hy4-default","$R\hy4-native","$R\hy4-legacy" | Out-Null
$env:HY4_SM70_NATIVE="0"; & $run build-hy4-70\strata-hy4.exe hy4-default
$env:HY4_SM70_NATIVE="1"; & $run build-hy4-70\strata-hy4.exe hy4-native
$env:HY4_SM70_NATIVE="0"; & $run build-hy4-70-legacy\strata-hy4.exe hy4-legacy
Remove-Item Env:HY4_SM70_NATIVE
fc.exe /b $R\hy4-default\logits.npy $R\hy4-legacy\logits.npy > $R\r32-fc.txt; "R32 fc exit $LASTEXITCODE"
```

The programs run from the build directories of section 2 (`build-hy4-70`, `build-hy4-70-legacy`).

**BM-R32 pass:** the default and legacy `logits.npy` are byte-identical (fc exit 0).
- What R32 changed: the sm_70 GEMM main loops (`gemm_mainloop_bk` and `gemm_mainloop_splitk` in `skwmma.hip.h`) read B rows in a bank-conflict-free order. The old order put rows r and r+8 in one LDS.128 phase, because the pitch is 4 banks per row. R32 also converts the accumulators with `sm70_d8p_to_fv8` (16 shuffles instead of 32), and prefetches A two 8-k steps ahead in a register ring. On the dev PC, every GEMM kernel that uses these loops (`k_gemm`, `k_gemm_s`, `k_moe_gu_gemm`, `k_moe_dn_gemm`, the `_i8` variants) compiled for sm_70 with STACK 0 and no spills, at 114–128 registers.
- Prefill speed: compare the prefill tok/s lines of the two logs.
- If the logits differ, R32 is broken. Build without it (2.2) and report.

**BM-V6 end to end:** `hy4-native` against `hy4-default`.
- Logits will not be byte-identical.
- The generated token ids (see the log) should match for most of the 64 tokens.
- The decode tok/s lines show the speed-up.
- Save the three logs.

### 4.2 strata-hy4-gguf BM-R31 end to end (needs `$HY4GG`, `$HY4PACK`)

Run a short greedy generation twice, with `STRATA_HY4_FLASH_MLA70_ROWB` at 0 and at 1. Use the same prompt and `--context` as your usual hy4-gguf bench. Compare the generated text and the decode tok/s line. Save both logs as `$R\r31-gguf-rowb0.log` and `$R\r31-gguf-rowb1.log`.

**Pass:** identical text, and faster decode at 1.

### 4.3 Inkling BM-I1: DFlash2 drafter in FP16 tensor-core mode (needs `$INK` + `$INKDF2`)

**What changed:** below sm_80 the drafter ran its GEMMs in FP32. With `STRATA_INK_DFLASH2_F16=1` (default 0, sm_70 and newer, only when the drafter would otherwise take its FP32 path):
- Its BF16 matrices (fc, K/V, the conv projections, the selector) are converted to FP16 once, at load. Values beyond ±65504 saturate, and the load log prints the count of saturated and flushed values.
- The GEMMs run as `cublasGemmEx` 16F × 16F → 32F on the tensor cores.
- The block weights stay on the dp4a GEMVs.
- This is not bit-identical: drafts can change. The target still verifies every token, so the output text is unchanged; only acceptance can move.
- Upstream 0.2.49 does not touch the drafter.

```powershell
$env:STRATA_INK_DFLASH2_F16="0"; build-ink-70\strata-inkling.exe --spec-check 64 --native $INK --prompt-ids "@ids.txt" 2>&1 | Tee-Object $R\i1-speccheck-f16-0.txt
$env:STRATA_INK_DFLASH2_F16="1"; build-ink-70\strata-inkling.exe --spec-check 64 --native $INK --prompt-ids "@ids.txt" 2>&1 | Tee-Object $R\i1-speccheck-f16-1.txt
foreach ($p in 1,4) { foreach ($v in 0,1) { $env:STRATA_INK_DFLASH2_F16="$v"; build-ink-70\strata-inkling.exe --bench --native $INK --prompt-len 512 --gen 256 --parallel $p 2>&1 | Tee-Object "$R\i1-bench-p$p-f16-$v.txt" } }
Remove-Item Env:STRATA_INK_DFLASH2_F16
```

`--bench` uses `STRATA_INK_BENCH_CORPUS` if you set it, as in earlier Inkling benches.

**Pass**
- Both spec-checks print "speculative vs plain ... identical".
- Acceptance (emitted per step) at F16=1 is no more than about 2% below F16=0.

**Flip the default** if acceptance holds and decode tok/s goes up at `--parallel` 1 and 4.

### 4.4 Inkling BM-R60 end to end (needs `$INK`)

```powershell
foreach ($v in 0,1) { $env:STRATA_INK_SK_WORD_LOADS="$v"; build-ink-70\strata-inkling.exe --spec-check 64 --native $INK --prompt-ids "@ids.txt" 2>&1 | Tee-Object "$R\r60-speccheck-wl$v.txt"
  build-ink-70\strata-inkling.exe --bench --native $INK --prompt-len 512 --gen 256 2>&1 | Tee-Object "$R\r60-bench-wl$v.txt" }
Remove-Item Env:STRATA_INK_SK_WORD_LOADS
```

**Pass:** the `[spec-check] fingerprint (plain logits + ids)` line is identical at 0 and 1, and decode tok/s is higher at 1.

---

## 5. Run B: BM-H1, the hy4-gguf SSD tier

**What changed**
- The prefill superchunk rule of the SSD expert store assumed the drive reads 4.5 GB/s (`STRATA_HY4_FLASH_SSD_GBPS`, forward.cu `prefill_chunk_max`).
- With `STRATA_HY4_FLASH_SSD_GBPS=auto`, the store measures the drive once when it opens (`HY4_FLASH_SSD_PROBE` line). It uses 4 threads × 4 unbuffered 16 MiB reads spread over the largest expert shard, 256 MiB in total, and the superchunk rule uses the measured number.
- A number (e.g. `3.1`) still overrides. Unset, it stays at 4.5, as before.
- The probe reports 0 and keeps 4.5 when the shard cannot be opened unbuffered (buffered reads would measure the OS cache).

**Simulating a low-RAM box on the 192 GB box.** The SSD tier normally never engages here. Force it with:
- `STRATA_HY4_FLASH_SSD_STORE=1`: the Direct-IO store, even when RAM is enough.
- `STRATA_HY4_FLASH_SSD_RAM_GIB=<N>`: caps the store's RAM tier. Use 24 to simulate a 64 GB PC, or 8 for a 32 GB one.
- `STRATA_HY4_FLASH_SSD_DIRECT=1` (the default): keeps the reads unbuffered, so the Windows file cache does not hide the drive.

Reboot, or at least close other programs, before the first run, so the shards are not in the standby list.

```powershell
# the drive itself (no model): sequential read of the largest shard, for reference
winsat disk -seq -read -drive D > $R\h1-winsat.txt
$env:STRATA_HY4_FLASH_SSD_STORE="1"; $env:STRATA_HY4_FLASH_SSD_RAM_GIB="24"
foreach ($g in "4.5","auto") { $env:STRATA_HY4_FLASH_SSD_GBPS=$g
  build-hy4-70\strata-hy4-gguf.exe --native $HY4GG --pack $HY4PACK --context 32768 <your usual 8K-prompt bench arguments> 2>&1 | Tee-Object "$R\h1-ssd24-gbps-$g.log" }
$env:STRATA_HY4_FLASH_SSD_RAM_GIB="8"; $env:STRATA_HY4_FLASH_SSD_GBPS="auto"
build-hy4-70\strata-hy4-gguf.exe --native $HY4GG --pack $HY4PACK --context 32768 <same arguments> 2>&1 | Tee-Object "$R\h1-ssd8-auto.log"
Remove-Item Env:STRATA_HY4_FLASH_SSD_STORE, Env:STRATA_HY4_FLASH_SSD_RAM_GIB, Env:STRATA_HY4_FLASH_SSD_GBPS
```

**What to read in the logs**
- `HY4_FLASH_SSD_STORE active=1 backend=... direct=1`: the tier is on, and unbuffered.
- `HY4_FLASH_SSD_PROBE ... gbps=`: the measured speed. Compare it with winsat.
- `HY4_FLASH_SSD_SUPERCHUNK tokens=... drive_gbps=`: the chosen superchunk.
- The prefill and decode tok/s lines.

**Pass:** the probe is within about 20% of the winsat sequential read, and prefill at `auto` is no slower than at `4.5`.

**Flip:** if the probe is stable over 2–3 runs and `auto` is at least as fast, make `auto` the default. That is a one-line change in the `drive_gbps` lambda.

**Optional sweep** (same setup): `STRATA_HY4_FLASH_SSD_THREADS` = 4, 8, 16, with `auto`. Save the logs as `h1-threads-<n>.log`.

---

## 6. Guide-only sweeps

These switches already exist; no code changed for them. Run each on the Run A builds with the `$HY4SQ` end-to-end command of 4.1, or the Inkling bench of 4.3, and save each log as `sweep-<switch>-<value>.log`. Keep the default unless a value wins clearly (more than 3%) in the same session.

| Engine | Switch | Values | Why on V100 |
|---|---|---|---|
| strata-hy4 | `HY4_HOST_KV_STAGE` | unset (auto), 0, 1 | host-KV staging kernel vs `k_attend_wmma` for M > 16. Run with `HY4_SM70_NATIVE=1` too: the native kernel changes the balance |
| strata-hy4 | `--mla-blocks` | 96, 192 (default), 384 | decode split-K target blocks (80 SMs) |
| strata-hy4 | `HY4_DP4A` | unset, 0, 1 | dp4a vs FP16 paths on a card without int8 tensor cores |
| strata-hy4 | `HY4_CUBLAS_PF` | unset, 0, 1 | cuBLAS prefill GEMMs vs the S_K WMMA kernels (R32 sped the latter up) |
| strata-hy4 | `--decode-graphs` / `--no-decode-graphs` | both | launch overhead on Windows TCC |
| strata-hy4 | `HY4_KV_Q8` | 0, 1 | Q8 KV now also runs the native kernel (`HY4_SM70_NATIVE=1`) |
| strata-hy4-gguf | `STRATA_HY4_FLASH_MLA70_ROWB` | 0, 1 | see 3.2 |

For the native-kernel sweeps, `mla_test --perf` (3.1) prints a `split sweep` line per decode shape. Use it to pick `--mla-blocks` without a model.

---

## 7. Items checked and not changed, or skipped

- **BM-V1e (MSVC SIMD macros)**, checked with no change needed.
  - The hy4 CPU code (`hy4_cpu_experts.cpp`, `hy4_cpu_k512.cpp`, hy4-gguf `own_rows*`, `fused_gu_cpu.cpp`, `vision_cpu.cpp`) gates on explicit defines (`OWN_VNNI`), on `_MSC_VER`, or on `__AVX2__`/`__AVX512F__` (which MSVC does define under `/arch`). It never gates on `__FMA__`, `__F16C__` or `__AVX512VNNI__` alone (`vision_cpu.cpp` already has `|| defined(_MSC_VER)`).
  - The Inkling host kernels gate on `__AVX2__` and `__AVX512F/BW/VL/DQ__`. MSVC defines all of these with the `/arch` flags the CMake sets.
  - The compile database of this branch's builds shows `/arch:AVX2` on `hy4_cpu_experts.cpp`, `own_rows_avx2.cpp`, `fused_gu_cpu.cpp`, `vision_cpu.cpp`, `ink_host_avx2.cpp`, and `/arch:AVX512` on `hy4_cpu_k512.cpp`, `own_rows_vnni.cpp`, `ink_host_avx512.cpp` and the quant AVX-512 tiers.
  - The shared quant files already carry the MSVC `__AVX512VNNI__` workaround.
  - One leftover outside the release path: the standalone `engine/src/hy4flash/run/CMakeLists.txt` compiles `src/quant/sk_codecs.cpp` without `/arch`, whose `#elif __AVX512F__ && __AVX512VNNI__` tier MSVC never takes. The release build (root CMake, `build_cuda.py`) does not use that file.
- **BM-R33 (Run C)** skipped: it needs an FP16 `iq` produced upstream, or a wider pool tile with a double-buffered sQ. That means changing the indexer's producer and buffers in `indexer.cu` as well. Not small; left for a later run.
- **BM-R34 (Run C)** skipped: the stage-ahead register prefetch in `fused_moe_sm70_k` must fit 128 registers under (256,2) with STACK 0. The kernel is a long multi-format template, and this needs a per-format rework plus a box byte-compare of ha_out/dm_out for Q2_K/Q4_K/Q8_0. Too big for this run.
- **BM-R35** skipped: the claim is right (FP32 `pooled` read and converted per token). But storing a clamped FP16 mirror means a third pooled-key buffer beside `pooled` and `pooled_132`, with allocation and every writer in `indexer.cu` (`commit_pooled_k`, the host-pooled variant, restore). Not the small kernel-only change it looked like.
- **BM-R61 / BM-R62 (Inkling, Run C)** skipped. Both claims were confirmed:
  - R61 needs a new FP16 activation buffer in the MoE workspace, allocated by the runner.
  - R62 means rewriting the TR=16 kernel's smem tiles and loaders for BK=64.
  - Neither is small. Upstream 0.2.49 does not cover them either.

---

## 8. What was checked on the dev PC

No GPU, and (by the owner's rule) no full builds.
- **Per-file `nvcc` compile checks for sm_70 and sm_86** with `-Xptxas -v` (CUDA 12.8, MSVC 14.44): `mla_attn.hip.cpp`, `mla_hmma_legacy.cu`, and the Inkling CUDA backend unit with the R60 test. `hy4_main.hip.cpp` (skwmma, R32) for sm_70 only. The R32 code sits entirely inside the `__CUDA_ARCH__ == 700` branch, and the shared header was re-checked through `mla_attn.hip.cpp` on sm_86. `forward.cu` (H1) for sm_70 with the build's exact flags.
- **SASS identity** of the default kernels (cuobjdump against HEAD):
  - `mla_attn.hip.cpp`: 79/79 identical.
  - Inkling: 600/600 identical.
  - `mla_hmma_legacy.cu`: the sm_70 kernels differ only by the R30 FMNMX clamps; no other instruction changed.
- **Earlier full builds** (before the rule change) linked `strata-hy4`, `strata-hy4-gguf`, `strata-hy4-mla-test`, `hy4_flash_tc_legacy_test` and `strata-inkling` for sm_70. This used a local cuBLAS import-library workaround, because this PC's CUDA 12.8 has no cuBLAS. `strata-inkling --version` printed `strata-inkling 0.1.100.1`.
- **Python:** `python -I -m unittest discover -s tools/packaging/inkling` (10/10 OK), `tools/packaging/release/test_release_tools.py` (44 OK), and the build_windows.py `--dry-run`.
