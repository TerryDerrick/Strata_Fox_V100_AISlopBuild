# Batch 2, area dsv41-ncx: BM2-2, BM2-3, BM2-6d, BM2-7d (branch `bm2/dsv41-ncx`)

Items from [EXTERNAL_COMPARISON.md](EXTERNAL_COMPARISON.md) "Start here" (#2, #3, #6, #7). Box: one Tesla V100-SXM2-32GB (sm_70), Windows,
MSVC 14.44, CUDA 12.8. Builds and conventions are the existing guides': [nemochonk.md](nemochonk.md) (`build-nc70`, `$NCX`, `$U`,
`$R`, golden A/B) and [ds-perf.md](ds-perf.md) (`build\dsv41-bm`, `$M`, `$E`, `bm\ids*.txt`, `DS4_NO_EOS=1`, clocks locked at 1455 MHz).
Nothing here has run on a GPU yet: every file was compiled per file only (`nvcc -c -Xptxas -v`, sm_70 and sm_86).

| Item | Engine | Switch (default) | Bits |
| --- | --- | --- | --- |
| BM2-2 skip the empty second tile | ncx | `NCX_OLDTC_SKIP16` (**1**, on; `0` = the old MMAs, for the A/B) | bit-identical (the skipped rows are never stored) |
| BM2-3 `kA7Ld` 520 -> 528, swizzled score store | dsv41 | none (inside the opt-in `DS4_ATTN_WMMA70`, default 0) | identical to the old attn70 kernel |
| BM2-6d WMMA fragment probe gate | dsv41 | none (inside `DS4_MOE884` / `DS4_ATTN_WMMA70`); test knob `DS4_WMMA70_PROBE_FAIL` (0) | no value change |
| BM2-7d Q8_0 in 36-byte blocks | dsv41 | `DS4_Q8_PACK36` (**0**, off) | bit-identical (same words, same order); +5.9 % VRAM on the Q8_0 matrices |

Builds (unchanged): `cmake --build build-nc70 --target ncx` (nemochonk.md §1) and `cmake --build build/dsv41-bm -j 12` (ds-perf.md;
`ds4_q10_cuda_test` is in it).

---

## BM2-2 (ncx): v1 grouped FP16 experts skip tile 1 when a work item has <= 16 pairs

**What:** `k_expert_w1_h` / `k_expert_w2_h` (`engine/src/nemochonk/ncx/ncx_oldtc_experts.cuh`) ran both 16-pair A tiles (`mma_tile`, 2
A loads + 2 MMAs per k16 step) on every work item. With `cnt <= 16`, tile 1 holds only the zero rows the staging writes for `q >= cnt`,
and `write_out` never stores a row of it (`m < cnt` fails for every `m >= 16`). Now `nmt = 1` skips its loads and MMAs, as the v2 kernels'
`item_mma` (`mt * 16 < cnt`) already does. `acc[0]` gets the same `mma_sync` sequence on the same operands, so every stored value is the
same. These v1 kernels are Turing's grouped path, and Volta's when the v2 kernels do not apply (`NCX_OLDTC2=0`, a pair list, or
`np % K10 != 0`); on the V100's normal prefill the v2 kernels run, so force v1 with `NCX_OLDTC2=0` to test it.

**ptxas sm_70** (before -> after): `k_expert_w1_h` 96 -> 94 registers, `k_expert_w2_h` 128 -> 96 registers; 0 stack, 0 spills both.
(The v2 kernels `k_expert_w1_h2` / `k_expert_w2_h2` report 16 / 8 bytes of stack with a few spill bytes on sm_70: that is the base,
not this change.) sm_86 compiles.

**Test:** `ncx v70test` does not cover the grouped experts, so the prefill golden A/B, both arms with the v1 kernels forced, one binary:

```powershell
$env:NCX_OLDTC2="0"; $env:NCX_OLDTC_SKIP16="0"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\bm2_2_old --ctx 8192 --tmax 1024 2> $R\bm2_2_old.log
$env:NCX_OLDTC2="0"; $env:NCX_OLDTC_SKIP16="";  & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\bm2_2_new --ctx 8192 --tmax 1024 2> $R\bm2_2_new.log
python -I engine\tests\nemochonk\ncx_golden_cmp.py $R\bm2_2_old $R\bm2_2_new --json $R\bm2_2.cmp.json
$env:NCX_OLDTC2="0"; $env:NCX_OLDTC_SKIP16="0"; $env:NCX_PROF="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 16 --ctx 8192 > $R\bm2_2_old_bench.json 2> $R\bm2_2_old_bench.log
$env:NCX_OLDTC2="0"; $env:NCX_OLDTC_SKIP16="";  $env:NCX_PROF="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 16 --ctx 8192 > $R\bm2_2_new_bench.json 2> $R\bm2_2_new_bench.log
Remove-Item Env:NCX_OLDTC2, Env:NCX_OLDTC_SKIP16, Env:NCX_PROF -ErrorAction SilentlyContinue
```

**Pass:** `ncx_golden_cmp` exit 0 (byte-identical). The `x_w1` / `x_w2` phases of `NCX_PROF` in the new log are not slower. The default
is already on (provably bit-identical); if the golden ever differs, set `NCX_OLDTC_SKIP16=0` and send both logs.

---

## BM2-3 (dsv41): attn70 `kA7Ld` 520 -> 528 and a swizzled float2 score store

**What:** `sparse_attn_wmma70_kernel` (`engine/src/dsv41/ds4_attn70.cuh`, BM-V4a, opt-in `DS4_ATTN_WMMA70`):
- **`kA7Ld` 528.** The P.V `matrix_b row_major` loads (sm_70 WMMA: lane l reads rows k = (l&3) + 4j, 4 halves at column
  8((l>>3)&1) + 4(l>>4); LDS.64 in half-warp phases) put rows 0-3 at two 16-byte column blocks in one phase. With a 1040-byte row, row
  r's second block and row r+1's first share banks: 4 wavefronts a load, against 2. With a 1056-byte row it is 2 (the minimum). Checked
  with a wavefront model on the measured maps (`docs/bench-results/2026-12-31-v100-claude-fixes-run7/results/wmma-layout.txt`): the
  Q K^T `col_major` loads stay at the minimum and the one-off Q A loads are 2-way at both pitches (bm_lessons 15). The pad is never read.
- **The `part` store.** `store_matrix_sync(part[wp], fs, 16)` compiled to 4 STS.64, each taking 4 wavefronts (rows r and r+8 of a phase on
  the same banks). It now stores by hand with the measured accumulator map, as float2 at column `c ^ 4*((r>>3)&1)` (EXTERNAL_COMPARISON
  section 2's rule for 16-float rows), which takes 2 wavefronts. The softmax reader uses the same swizzle and sums the 8 slices in the same
  warp order, so the scores are the same bits.
- Not changed (found on the way): the key-tile staging STS.128 (`ks + sr * kA7Ld + part_id * 32`) is 4-way, independent of `kA7Ld`
  (a thread's 64 contiguous bytes, 8 threads of a phase 64 bytes apart). Fixing it needs another thread-to-chunk map; left for later.

**ptxas sm_70:** 125 registers, 0 stack, 0 spills (unchanged); smem 26,496 -> 26,752 B. Still 2 blocks/SM (the registers decide it:
125 x 256 threads; smem would allow 3). SASS: the same 128 HMMA and the same LDS / STS counts as before. sm_86 compiles (the body is
sm_70-only).

**Test:**
```powershell
build\dsv41-bm\ds4_q10_cuda_test.exe --attn70 --bench > runC-bm2-attn70.txt
```
**Pass:** `[PASS] BM2-6d WMMA fragment probe (sparse_attn_wmma70)` and every `[PASS] BM-V4a sparse_attn_wmma70 vs packed` line (max error
<= 5e-3 of max |out|, all finite). The inputs are seeded, so the printed `max err` / `mean` must equal the earlier run's
`runC-attn70.txt` digit for digit if that run used the same test source (same bits); `[BENCH BM-V4a]` wmma70 ms should drop.
Model A/B: the BM-V4a `attn` arm of ds-perf.md Run C, unchanged. The switch stays off until BM-V4a's own flip rule (prompt >= 5 % faster at
16K and 32K, ids hold) is met.

---

## BM2-6d (dsv41): run-time probe gate for the hand-written WMMA fragments

**What:** `engine/src/dsv41/ds4_wmma70_probe.cuh` (new). PTX does not specify the WMMA register layout; `mx_set_tc70_kernel`
(`DS4_MOE884`) fills `matrix_a row_major` / `matrix_b col_major` fragments by hand, and `sparse_attn_wmma70_kernel` (`DS4_ATTN_WMMA70`) now
stores its score accumulators by hand (BM2-3). (Before BM2-3 attn70 assumed no map: its rescale multiplies fragments element-wise with a
fragment loaded by `load_matrix_sync` of the same type, which is layout-independent.)
- `wmma70_probe_kernel` (one warp, modelled on ling32's `mla_exp_probe70_kernel`) loads known tiles with `load_matrix_sync`, multiplies
  two with `mma_sync` (result 16r + c, exact), and reports which maps hold on all lanes: bit 1 A row_major, bit 2 B col_major, bit 4 the
  F32 accumulator (both a loaded tile and an `mma_sync` result).
- `wmma70_probe(s)` runs it once a device (in each of ds4_gguf.cu and ds4_kernels.cu) on the caller's stream; while that stream is
  being captured into a graph it returns "not yet" and the old kernel runs for that call.
- `mx_tc70_ok(K, s)` needs bits 1|2, `attn_wmma70_enabled(s)` needs bit 4. A failure prints one line
  (`ds4: DS4_MOE884 on GPU0: sm_70 WMMA fragment probe FAILED (maps 0x.., need 0x3) - keeping mx_set_tc_kernel`, likewise
  `DS4_ATTN_WMMA70 ... keeping the scalar packed attention`) and keeps the old kernel. A pass prints the same line with `ok`.
- `DS4_WMMA70_PROBE_FAIL=1` (test knob, default 0) forces the probe to report failure, to exercise the fallback.
- Test hooks: `gguf::moe884_probe()`, `attn_wmma70_probe()`; `ds4_q10_cuda_test --moe884 / --attn70` print the probe line first.

**ptxas sm_70:** `wmma70_probe_kernel` 35 registers, 0 stack, 2,560 B smem; `mx_set_tc70_kernel` <gate/up> 122 / <down> 80 registers and
attn70 125, 0 stack (unchanged; the mx_set_tc70 SASS is identical to the base). sm_86 compiles.

**Test:**
```powershell
build\dsv41-bm\ds4_q10_cuda_test.exe --moe884 --bench > runC-bm2-moe884.txt
build\dsv41-bm\ds4_q10_cuda_test.exe --attn70 > runC-bm2-probe-attn70.txt
$env:DS4_WMMA70_PROBE_FAIL="1"; build\dsv41-bm\ds4_q10_cuda_test.exe --moe884 --attn70 > runC-bm2-probe-fail.txt; Remove-Item Env:DS4_WMMA70_PROBE_FAIL
```
**Pass:** first two files: `[PASS] BM2-6d WMMA fragment probe (mx_set_tc70): maps 0x7` and `(sparse_attn_wmma70): maps 0x7`, then the
existing `[PASS] BM-V4b ... byte for byte` / BM-V4a lines, exit 0. Third file: both probe lines `[PASS] ... maps 0x0 ... (DS4_WMMA70_PROBE_FAIL=1)`
and `[PASS] BM2-6d ... fallback: the kernel is not picked`, exit 0. In the model runs with `DS4_MOE884=1` / `DS4_ATTN_WMMA70=1`, stderr
shows the `... fragment probe ok` line once per device. Nothing to flip: the gate is part of the two opt-in kernels.

---

## BM2-7d (dsv41): Q8_0 matrices repacked into 36-byte blocks

**What:** `DS4_Q8_PACK36=1` (off by default). At load (`mat_bf16` in `ds4_model.cu`), each Q8_0 dense matrix is repacked on the host into
`gg::kFmtQ8_0P` blocks: the 32 int8 at bytes 0-31 (4-byte aligned), the FP16 scale at 32-33, two zero bytes. A block is 9 aligned words,
so `q8_mv_kernel` (and the other Q8_0 kernels) read whole words: in the staged NC = 1 decode kernel the smem reads lose the funnel
shifts (SASS: 264 -> 240 instructions, SHF 27 -> 6) and become conflict-free (34-byte blocks put lanes i and i+16 on one bank: 2-way),
and the unstaged kernel (odd block count) does 9 word loads instead of 34 byte loads. The values are the same words in the same
`dp4a` / `fmaf` order, so the outputs are bit-identical. qengine's `block_q8_0_aligned` is the idea; the code is ours.

**Every reader of those matrices** (the device copy is the only copy: the host vector is dropped after the upload, as before):
- `gg::mv`: packed matrices go to their own job list (f = 3) and to the **same kernels and the same choice among them** as the 34-byte
  form (`q8_mv_kernel<NC, ST, P>`, `q8_mv_sm_kernel<NC, NR, P>`, the same `vec` rule), so NC 1..16 are all bit-identical.
- `gg::rows` (the chunk path's F16 / BF16 dequantisation for the prompt GEMMs): `q8_rows_kernel<true>`, same product.
- `gg::view` / `row_stride`: 36-byte row stride.
- sm_120 dense kernels (`ds4_sm120_ops.cu`), Metal, HIP, SYCL: read only `kFmtQ8_0` (an unknown format is refused there, never misread);
  the switch only applies on CUDA devices of compute capability 7.x (`gg::q8_pack36(dev)`), so they never see a packed matrix.
- CPU lane: reads expert bytes from the model file, never these device copies. Not affected.
- No separate copy is kept: **VRAM cost 36 / 34 of the Q8_0 matrices' bytes (+5.9 %)**, taken through the same `dalloc` accounting.

**ptxas sm_70** (packed variants; the 34-byte kernels' SASS is byte-identical to the base): `q8_mv_kernel<1, staged>` 48 registers,
9,216 B smem (34-byte: 54, 8,704); `<1, unstaged>` 32 (31); `q8_mv_sm_kernel<2,1>` 100 (80), the other NC 46-80, equal to or near the
34-byte ones; `q8_rows_kernel<true>` 24. All 0 stack, 0 spills. sm_86 compiles.

**Test** (new `--q8pack` mode; random matrices, no model):
```powershell
build\dsv41-bm\ds4_q10_cuda_test.exe --q8pack --bench > runA-bm2-q8pack.txt
```
**Pass:** `[PASS] BM2-7d Q8_0 in 36-byte blocks = the 34-byte blocks byte for byte (...)`, exit 0 (shapes 64x256, 77x1312 odd blocks,
512x7168, 3100x1024; NC 1, 2, 3, 6, 8, 16; a view from row 3; a two-job call with one matrix of each form; rows F16 and BF16).
`[BENCH BM2-7d] Q8_0 mv NC 1, n x k: 34-byte ... -> 36-byte ...` gives both times and GB/s at the trunk shapes (1280x5120, 5120x8192,
32768x1280, 7168x2048).

Model A/B (only matters for a GGUF whose dense tensors are Q8_0, e.g. UD-Q4_K_XL; on IQ2_XXS the trunk may not be Q8_0 - check the log
for the dense format and say so):
```powershell
foreach ($arm in "base","q8p") {
  Remove-Item Env:DS4_* -ErrorAction SilentlyContinue; $env:DS4_NO_EOS="1"
  if ($arm -eq "q8p") { $env:DS4_Q8_PACK36="1" }
  build\dsv41-bm\strata-dsv41.exe --model $M --engram $E --ids "@bm\ids4k.txt" --n 128 --max-context 40960 -v > "runA-bm2-q8p-$arm.ids" 2> "runA-bm2-q8p-$arm.log"
}
fc.exe /b runA-bm2-q8p-base.ids runA-bm2-q8p-q8p.ids
```
**Pass / flip:** ids identical (`fc` "no differences"), and the bench lines 36-byte <= 34-byte at every shape. Flip `DS4_Q8_PACK36` on
only if the NC 1 bench is >= 3 % faster on the large shapes **and** `decode: ... tok/s` is not lower; the 5.9 % VRAM comes out of the
expert pool, so also compare the pool / hit-rate lines in the two logs. Expect a small kernel gain at most: the staged path already read
whole coalesced words from global memory; the packing removes the shifts and the bank conflict of its shared-memory side.

---

## Runner steps (for run_bm.ps1)

| Id | Phase | Cmd | Out file | Pass regex | MinFreeMiB |
| --- | --- | --- | --- | --- | --- |
| C.nc.bm2-2.old-golden | model | `$env:NCX_OLDTC2="0"; $env:NCX_OLDTC_SKIP16="0"; ncx golden --model $U --prompts $AbPrompts --out $RnC\bm2_2_old --ctx 8192 --tmax 1024` | `$RnC\bm2_2_old.log` | (exit 0) | 24000 |
| C.nc.bm2-2.new-golden | model | `$env:NCX_OLDTC2="0"; ncx golden ... --out $RnC\bm2_2_new --ctx 8192 --tmax 1024` (NCX_OLDTC_SKIP16 unset) | `$RnC\bm2_2_new.log` | (exit 0) | 24000 |
| C.nc.bm2-2.cmp | correct | `python -I engine\tests\nemochonk\ncx_golden_cmp.py $RnC\bm2_2_old $RnC\bm2_2_new --json $RnC\bm2_2.cmp.json` | `$RnC\bm2_2.cmp.txt` | exit code 0 (identity, as the other NcCmp steps) | 0 |
| C.nc.bm2-2.bench-old | bench | `$env:NCX_OLDTC2="0"; $env:NCX_OLDTC_SKIP16="0"; $env:NCX_PROF="1"; ncx bench --model $U --prompts $AbPrompts --ids 4096 --gen 16 --ctx 8192` | `$RnC\bm2_2_old_bench.json` (+ `.log`) | `"prefill_tok_s"` | 24000 |
| C.nc.bm2-2.bench-new | bench | same with NCX_OLDTC_SKIP16 unset | `$RnC\bm2_2_new_bench.json` (+ `.log`) | `"prefill_tok_s"` | 24000 |
| C.ds.bm2-3.attn70 | correct | `build\dsv41-bm\ds4_q10_cuda_test.exe --attn70 --bench` | `$RpC\runC-bm2-attn70.txt` | `ALL ds4_q10_cuda_test sm_70 CHECKS PASSED` | 4000 |
| C.ds.bm2-6d.moe884 | correct | `build\dsv41-bm\ds4_q10_cuda_test.exe --moe884 --bench` | `$RpC\runC-bm2-moe884.txt` | `\[PASS\] BM2-6d WMMA fragment probe \(mx_set_tc70\)` and `ALL ds4_q10_cuda_test sm_70 CHECKS PASSED` | 4000 |
| C.ds.bm2-6d.probe-fail | correct | `$env:DS4_WMMA70_PROBE_FAIL="1"; build\dsv41-bm\ds4_q10_cuda_test.exe --moe884 --attn70` (clear the variable after) | `$RpC\runC-bm2-probe-fail.txt` | `\[PASS\] BM2-6d sparse_attn_wmma70 fallback` and `ALL ds4_q10_cuda_test sm_70 CHECKS PASSED` | 2000 |
| A.ds.bm2-7d.q8pack | correct | `build\dsv41-bm\ds4_q10_cuda_test.exe --q8pack` | `$RpA\runA-bm2-q8pack.txt` | `\[PASS\] BM2-7d Q8_0 in 36-byte blocks` | 2000 |
| A.ds.bm2-7d.q8pack-bench | bench | `build\dsv41-bm\ds4_q10_cuda_test.exe --q8pack --bench` | `$RpA\runA-bm2-q8pack-bench.txt` | `\[BENCH BM2-7d\] Q8_0 mv NC 1, 7168 x 2048` | 2000 |
| A.ds.bm2-7d.model-base | model | `DS4_NO_EOS=1; strata-dsv41.exe --model $M --engram $E --ids "@bm\ids4k.txt" --n 128 --max-context 40960 -v` | `$RpA\runA-bm2-q8p-base.ids` (+ `.log`) | `decode: .* tok/s` (in the log) | 30000 |
| A.ds.bm2-7d.model-q8p | model | same with `DS4_Q8_PACK36=1` | `$RpA\runA-bm2-q8p-q8p.ids` (+ `.log`) | `decode: .* tok/s` (in the log); then `.ids` byte-equal to base | 30000 |

Needs: the nc steps `build.nc`, `prep.nc-prompts`, the Ultra pack (`$U`); the ds steps `build.dsv41-bm` (and `$M`, `$E` for the model
steps). Save to the runs' folders as the existing guides say.
