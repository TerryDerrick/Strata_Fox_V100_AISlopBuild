# V100 BigModels: ling32 + glimmer (branch `bm/ling32-glimmer`)

Box: Windows 11, MSVC 14.44, CUDA 12.8, one Tesla V100-SXM2-32GB (sm_70), 192 GB RAM, PCIe Gen3 x16 (about 12 GB/s).
All commands run in PowerShell from the repo root. Save every output file named below under
`docs/bench-results/2027-01-XX-v100-bigmodels-run<A|B|C>/ling32-glimmer/`.

Every new path is behind a switch and off by default, except the two changes proven bit-identical
(BM-V1b, the AVX2 CPU expert kernel; BM-V1b glimmer F16C). Those two are on by default, and the reason is given below.

| ID | What | Switch (default) | Run |
| --- | --- | --- | --- |
| BM-V1b | ling32 `--cpu-coexec` AVX2 kernels on MSVC with CPUID dispatch; glimmer CPU FFN F16C on MSVC; glimmer AVX-512 VNNI kernels now compiled on MSVC | `STRATA_L32_CPU_KERNEL` (unset = AVX2 fast; `ref`, `scalar`); `STRATA_GLIMMER_CPU_SIMD` (unset = avx2 on MSVC; `avx512`, `base`) | A |
| BM-S5d | ling32 tier B with a pinned front and a pageable tail above the Windows pin cap | `STRATA_L32_PAGEABLE_TAIL=1` (off); test hook `STRATA_L32_WIN_PIN_CAP_GIB=N` | A |
| BM-V3 | ling32 sm_70 prefill trunk GEMM and grouped MoE: register-prefetched single weight stage, hand-loaded WMMA fragments, accumulators read in place, tc_mode bit 1 modelled | `STRATA_L32_V3=1` (modelled) / `=2` (old chain, bit-identical) (off) | A |
| BM-R47 | ling32 `gemv_s8p1` (packed S8 trunk and lm_head decode GEMV) with 2 or 4 rows per warp | `STRATA_L32_S8P1_NR=2` / `4` (1) | A |
| BM-V2b | ling32 `--mtp on` in tier B against off (sweep only) | `--mtp` | A |
| glimmer sweep | glimmer Q4_K vs Q6_K vs Q8_0 builds on the V100 (sweep only) | `--model` | A |

Not done (see the end): BM-V8, BM-G1, BM-G2, BM-R40..R46.

## Model files

No model file is needed for the kernel tests (steps 1-3). Run those first.

- **Ling-3.2-Air**: the box has no `.strata` file today. Download the SQ-96 pack (80.88 GiB) and the MTP sidecar:
  `strata launch --family ling-3.2-air --model SQ-96 --plan` lists the missing files, then one `strata launch --family ling-3.2-air --model SQ-96`
  downloads `Ling-3.2-Air-SQ-96.strata`, `Ling-3.2-Air-MTP.strata` (and `Ling-3.2-Air-Vision.strata`) into the models folder.
  Below, `$L32` is the full path of `Ling-3.2-Air-SQ-96.strata` and `$MTP` the full path of `Ling-3.2-Air-MTP.strata`.
- **Muse-Glimmer 1.5 30B**: `strata launch --family glimmer --model UD-Q4_K_XL` (15.7 GB), `UD-Q6_K_XL` (26.2 GB), `Q8_0` (29.6 GB).
  `$GQ4`, `$GQ6`, `$GQ8` are the full paths of the three `.gguf` files. Only the sweep needs all three; BM-V1b's glimmer check needs none.

## Builds

```powershell
$vc = '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44'
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
# ling32 engine + all its tests (about 9 minutes)
cmd /c "$vc && cmake -G Ninja -S engine/src/ling32 -B build-bm-l32 -DCMAKE_BUILD_TYPE=Release -DLING32_VENDORED_ZSTD=ON -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 && cmake --build build-bm-l32 -j 12"
# glimmer engine + unit tests
cmd /c "$vc && cmake -G Ninja -S engine/src/glimmer -B build-bm-gl -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_BUILD_TESTS=ON && cmake --build build-bm-gl -j 12"
```

Lock the clocks as in the earlier runs (SM 1455 MHz) before any timing. Compare timings only within one session.

## Step 1 (no model): CPU tests, BM-V1b

```powershell
ctest --test-dir build-bm-l32 -R "ling32_cpu_expert|ling32_tier_planner|ling32_reader|ling32_codec" --output-on-failure *> v1b-ctest.txt
build-bm-l32\ling32_cpu_expert_simd_test.exe bench *> v1b-cpu-bench.txt
build-bm-gl\glimmer_unit_tests.exe --filter test_cpu_ffn *> v1b-glimmer-cpu-ffn.txt
$env:STRATA_GLIMMER_CPU_SIMD = "avx512"; build-bm-gl\glimmer_unit_tests.exe --filter test_cpu_ffn *> v1b-glimmer-cpu-ffn-avx512.txt; Remove-Item Env:STRATA_GLIMMER_CPU_SIMD
```

- `ling32_cpu_expert_test` (GPU) compares every CPU kernel (auto, scalar, avx2-ref, avx2-fast) with the GPU's `gemv_sk`, bit for bit.
- `ling32_cpu_expert_simd_test` compares the three CPU kernels with each other (run locally: all 144 comparisons bit-identical on an i7-10750H).
- The glimmer test runs Base vs AVX2 (and AVX-512 VNNI when the CPU has it) with its existing tolerances.

**Pass**: every line `ok` / "bit-identical"; the glimmer test passes.

**Why the ling32 default is on**: the AVX2 kernels run the same fma chain per lane as the scalar `std::fmaf` loop, in the same order. MSVC /fp:precise does not contract (checked: no `vfmadd` for `a*b+c` under /arch:AVX2, 11 under /arch:AVX2 /fp:contract). The local bench, one thread on a 512x4096 slab: S4 10.4 → 0.31 ms, S6 12.5 → 0.72 ms, S8 6.9 → 3.3 ms.

**Why the glimmer F16C change is on**: the F16C conversion is exact for every finite half, the same as the bit-twiddling fallback (checked locally: the old and new AVX2 outputs were identical across 25 qtypes). Only a signalling-NaN scale would differ (it is quietened).

**Flip**: `STRATA_GLIMMER_CPU_SIMD=avx512` becomes the Windows default only if the box CPU has AVX-512 VNNI, the test passes, and step 6's glimmer CPU-FFN runs are faster with greedy output unchanged in a spot check. The AVX-512 kernels are not bit-identical to the AVX2 ones.

## Step 2 (no model): BM-V3 and BM-R47 parity

```powershell
build-bm-l32\ling32_v3_test.exe *> v3-parity.txt
ctest --test-dir build-bm-l32 -R "ling32_kernel_test|ling32_model_test|ling32_forward_test" --output-on-failure *> v3-ctest-default.txt
$env:STRATA_L32_V3 = "2"; ctest --test-dir build-bm-l32 -R "ling32_forward_test|ling32_model_test" --output-on-failure *> v3-ctest-v3chain.txt
$env:STRATA_L32_V3 = "1"; ctest --test-dir build-bm-l32 -R "ling32_kernel_test|ling32_forward_test" --output-on-failure *> v3-ctest-v3model.txt; Remove-Item Env:STRATA_L32_V3
```

What `ling32_v3_test` checks:

1. `STRATA_L32_V3=2` against the default sm_70 path, **bit for bit**: the trunk GEMM for S4/5/6/8_K, tc_mode 0 and 2, partial tiles, with and without accumulate; the grouped experts with mixed codes (both code classes) and tile widths 16/32.
2. `=1` (tc_mode bit 1 modelled: a fresh accumulator per 16-k MMA) against float64. Its error must be at most 2x the default path's + 1e-7. Both errors are printed, so the V100 mode-2 numerics can be compared with other cards.
3. BM-R47: `gemv_s8p1` with NR 2 and 4 against NR 1, bit for bit, plus ms per call at the lm_head shape (157184 x 2560).

**Pass**: all `ok`, and the ctest runs pass with each setting.

## Step 3 (no model): kernel benches

```powershell
foreach ($v in 0,2,1) { $env:STRATA_L32_V3 = "$v"; build-bm-l32\ling32_bench.exe gemm *> "v3-bench-gemm-v$v.txt"; build-bm-l32\ling32_bench.exe moe *> "v3-bench-moe-v$v.txt" }
Remove-Item Env:STRATA_L32_V3
```

Compare the tensor-core GEMM column (N ≥ 16) and the "grouped" column (N ≥ 64) across v0 / v2 / v1.

Register and stack use (ptxas, sm_70, local). Every V3 kernel has STACK 0; the default kernels have 16 B.

| kernel | regs | stack |
| --- | --- | --- |
| gemm_sk_tc70 chain (S4 / S5 / S6 / S8) | 168 / 202 / 208 / 220 | 0 |
| gemm_sk_tc70 modelled (S4 / S5 / S6 / S8) | 214 / 222 / 228 / 240 | 0 |
| moe_tc70 TN 32 / 64 (`__launch_bounds__(128, 2)`: without the hint ptxas capped TN 16 at 168 registers and spilled 16 B) | 218-224 / 244-250 | 0 |
| moe_tc70 TN 16 (chain / modelled) | 184 / 177 | 0 |
| gemv_s8p1n NR 2 / 4 | 56 / 56 | 0 |

Shared memory per V3 trunk block (tc_mode 2): S8 45.3 KB, S4 37.1 KB. That is two blocks per SM, against one for the default S8 block (67 KB).

## Step 4 (model: `$L32` + `$MTP`): BM-V3 end to end

```powershell
# deterministic token files (once)
(0..4095 | ForEach-Object { 1000 + (($_ * 7919) % 140000) }) -join "," | Set-Content -Encoding ascii tok4k.txt
(0..16383 | ForEach-Object { 1000 + (($_ * 7919) % 140000) }) -join "," | Set-Content -Encoding ascii tok16k.txt
build-bm-l32\strata-ling32.exe --selfcheck $L32 *> v3-selfcheck.txt
foreach ($v in 0,2,1) {
  $env:STRATA_L32_V3 = "$v"
  build-bm-l32\strata-ling32.exe --model $L32 --tokens tok4k.txt --gen 64 --temp 0 --profile *> "v3-e2e-4k-v$v.txt"
  build-bm-l32\strata-ling32.exe --model $L32 --tokens tok16k.txt --ctx 20480 --gen 64 --temp 0 --profile *> "v3-e2e-16k-v$v.txt"
}
Remove-Item Env:STRATA_L32_V3
```

The engine takes token ids. `tok4k.txt` / `tok16k.txt` are made once (step 4 header); the content does not matter for speed, and the identity checks compare runs on the same file.
The lines to record: `prefill: N tokens in S s (X tok/s)`, `generated N tokens in S s (Y tok/s)` and the `GEN:` ids.

- **Pass**: v2's generated ids are byte-identical to v0's.
- **v1** changes numerics (it now matches the other cards' tc_mode 2). Compare its ids with v0 and with an RTX-class run if one is available. Check perplexity/coherence by reading.
- **Flip `STRATA_L32_V3=2` to the default** if v2 prefill tok/s beats v0. It is bit-identical, so there is no risk to quality.
- **Flip `=1`** only if it is as fast as v2 and its ids agree with v0 on most of the 64 tokens (a first divergence after 30 or more tokens is normal for a numerics change).

## Step 5 (model: `$L32`): BM-S5d pageable tail

The box has 192 GB, so its pin cap (about 95 GiB) already holds the whole tier. Rehearse a 128 GB PC: pin cap 63.5 GiB, free RAM 120 GiB.

```powershell
build-bm-l32\strata-ling32.exe --plan $L32 --hw-vram-gib 32 --hw-ram-gib 120 --ram-budget-gib 63.5 *> s5d-plan-cap.txt
build-bm-l32\strata-ling32.exe --plan $L32 --hw-vram-gib 32 --hw-ram-gib 120 --ram-budget-gib 112 --hw-pin-gib 63.5 *> s5d-plan-tail.txt
$env:STRATA_L32_WIN_PIN_CAP_GIB = "63.5"
build-bm-l32\strata-ling32.exe --model $L32 --ram-budget-gib 63.5 --tokens tok4k.txt --gen 128 --temp 0 *> s5d-run-tierC.txt
$env:STRATA_L32_PAGEABLE_TAIL = "1"
build-bm-l32\strata-ling32.exe --model $L32 --ram-budget-gib 112 --tokens tok4k.txt --gen 128 --temp 0 *> s5d-run-tail.txt
Remove-Item Env:STRATA_L32_PAGEABLE_TAIL, Env:STRATA_L32_WIN_PIN_CAP_GIB
ctest --test-dir build-bm-l32 -R ling32_tier_planner_test --output-on-failure *> s5d-planner-test.txt
```

- **Pass**: the first plan is tier C. The second is tier B with "RAM tier X GiB pinned + Y GiB pageable tail (BM-S5d)". The tail run logs "ordinary pages instead, 62.x GiB of the front pinned by registration" (reason: the plan's pin cap), then verifies the slabs and generates. The ids are identical to the tier C run (same arithmetic; only the memory tier differs).
- **Flip** `STRATA_L32_PAGEABLE_TAIL` to the default if decode tok/s of the tail run beats the tier C run. It is expected to, because driver-staged pageable copies outrun 3 GB/s SSD reads.

## Step 6: sweeps and the remaining A/Bs

BM-R47 (model `$L32`): the engine's decode uses `gemv_s8p1` for the packed S8 trunk and the lm_head.

```powershell
foreach ($n in 1,2,4) { $env:STRATA_L32_S8P1_NR = "$n"; build-bm-l32\strata-ling32.exe --model $L32 --tokens tok4k.txt --gen 256 --temp 0 *> "r47-decode-nr$n.txt" }
Remove-Item Env:STRATA_L32_S8P1_NR
```

- **Pass**: identical ids for nr 1, 2 and 4.
- **Flip** to the fastest NR (it is bit-identical).

BM-V1b end to end (model `$L32`): CPU co-execution of cold experts, the old scalar kernel against the new default.

```powershell
$env:STRATA_L32_CPU_KERNEL = "scalar"; build-bm-l32\strata-ling32.exe --model $L32 --tier hybrid --cpu-coexec 4 --tokens tok4k.txt --gen 256 --temp 0 *> v1b-coexec-scalar.txt
Remove-Item Env:STRATA_L32_CPU_KERNEL; build-bm-l32\strata-ling32.exe --model $L32 --tier hybrid --cpu-coexec 4 --tokens tok4k.txt --gen 256 --temp 0 *> v1b-coexec-avx2.txt
```

- **Pass**: identical `GEN:` ids. The store's CPU line (experts per layer, wait times) shows less CPU wait with AVX2.
- Also note whether `--cpu-coexec` pays at all on this box against a run without it.

BM-V2b (model `$L32` + `$MTP`): MTP in tier B over the 12 GB/s link.

```powershell
build-bm-l32\strata-ling32.exe --model $L32 --tier hybrid --tokens tok4k.txt --gen 256 --temp 0 *> v2b-mtp-off.txt
build-bm-l32\strata-ling32.exe --model $L32 --tier hybrid --mtp $MTP --spec mtp --tokens tok4k.txt --gen 256 --temp 0 *> v2b-mtp-on.txt
```

Compare decode tok/s and the acceptance line. `--mtp-auto` says no on the V100 because the link is below 16 GB/s; if v2b-mtp-on is faster, report it so the rule can change.

Glimmer builds (models `$GQ4`, `$GQ6`, `$GQ8`):

```powershell
foreach ($m in @{n="q4";p=$GQ4}, @{n="q6";p=$GQ6}, @{n="q8";p=$GQ8}) {
  strata launch --family glimmer --model-path $m.p --context 8k --bench *> "glimmer-sweep-$($m.n).txt"
}
```

If `--model-path/--bench` are not the right flags for this release, run the engine directly as the earlier glimmer runs did. Record prefill tok/s (1K, 4K) and decode tok/s for each build. This decides whether `glimmer_fit.recommend()` should pick a different build on sm_70. It picks UD-Q6_K_XL at 30 GB or more today. Upstream v0.2.49 added Volta Q5_K/Q6_K verify and cuBLAS prefill, so measure with the merged tree.

## Not done, and why

- **BM-G1** (tiles70 Q5_K/Q6_K): upstream 471bc7623 adds Volta m8n8k4 kernels for Q5_K/Q6_K/Q8_0/Q4_K/NVFP4 (verify T=4..16) and a tensor-op cuBLAS prefill, so the glimmer sweep above decides whether any T=1 gap is left. The recommend() change is not justified before the sweep.
- **BM-R40..R44** (glimmer k_f16_perm clamp, split70 T=1, tiles70 k_block T=1, q4k_vec nseg, prefill70 P in registers): the same upstream commit rewrites these paths (fused multi-matrix v70/tiles70 QKVG and Gate+Up; `q4k_vec` with nseg 2..4 covers R43). They are left for a pass on the merged tree.
- **BM-G2** (glimmer KV slab spill to disk): not started. Priority and time went to V3.
- **BM-V8** (WMMA decode-MLA split at 64K or more): not started (Run C, optional).
- **BM-R45** (row_dot NR rows per warp), **BM-R46** (KDA decode split): not started. Tier-B decode on the V100 is bound by the 12 GB/s link, so these rank below the items done.

## What was checked on the build PC (no GPU, no full builds)

- BM-V1b: `ling32_cpu_expert_simd_test` built and run, with all 144 comparisons bit-identical and the bench above. The glimmer CPU FFN files were compiled singly with cl (/arch:AVX2, /arch:AVX512), and an old-vs-new harness over 25 qtypes gave identical AVX2 and Base outputs. The AVX-512 object is now real code (311 KB; it was 1.6 KB of stubs). The glimmer engine itself was not built: the local CUDA 12.8 has no cuBLAS, so the glimmer CMake stops at `CUDA::cublas`.
- BM-S5d: `strata-ling32` and `ling32_tier_planner_test` built (MSVC, sm_70) and the planner test passed without the fixture. The fixture part runs under ctest on the box.
- BM-V3 / BM-R47: per-file nvcc checks of `ling32_kernels.cu` and `ling32_moe_tc.cu` for sm_70 (ptxas -v, the table above) and sm_86, plus `ling32_v3_test.cu` and `ling32_cpu_expert_test.cu` for sm_70. No full ling32 build with these changes, no link and no GPU run. Step 2 on the box is the first run.
