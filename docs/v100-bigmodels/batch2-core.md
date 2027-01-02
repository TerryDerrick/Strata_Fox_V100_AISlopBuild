# V100 BigModels batch 2: the core engine (`strata-engine`), branch `bm2/core`

This guide covers the core items of batch 2, taken from the "Start here" table of [EXTERNAL_COMPARISON.md](EXTERNAL_COMPARISON.md), for
one Tesla V100-SXM2-32GB (sm_70) on Windows 11 with MSVC 14.44 and CUDA 12.8. For each item it gives what changed, the switch and its
default, the box commands, the pass criteria and what decides a default. Nothing here ran on a GPU: each touched file was only compiled on
its own (see [What was checked locally](#what-was-checked-locally)).

## At a glance

| ID | What | Switch (default) | Commit |
| --- | --- | --- | --- |
| BM2-1 | `I8H_LDH` 136 -> 140: the Volta int8-as-FP16 expert kernel's A/B LDS.64 become conflict-free | none: bit-identical, **on** | `fafe79b07` |
| BM2-4 | bit-exact 2-warp ncols=1 MMVQ for Q3_K / Q4_K / Q5_K / Q6_K on Volta | `STRATA_SM70_MMVQ_NW_EXACT=1` (off) | `47c3d832f` |
| BM2-5c fix | the 4P+8C q4s producers decoded `q - 8` instead of `q - 7.5` (a real bug, found on the way) | none: correctness fix, **on** | `b0fe964c5` |
| BM2-5c | LOP3 magic nibble->fp16 decode for q4s code 4 (`k_q4s_tc` and the 4P+8C producers) | `STRATA_Q4S_LOP3=1` (off) | `5242c3d73` |
| BM2-8a | the stage-buffer reuse race behind `STRATA_STAGE_PIN=1`: five consumers never announced their copies | none for pageable buffers (no change); `STRATA_STAGE_PIN=1` stays opt-in | `93197cba5` |
| BM2-8b | unbuffered experts.bin reads straight into sector-aligned stage buffers (no scratch, no memcpy) | `STRATA_STAGE_DIRECT=1` (off) | `b6eea64df` |
| BM2-9 | the BM-S5a mapped prefetch handles without `FILE_FLAG_RANDOM_ACCESS` | `STRATA_IO_PF_RANDOM=0` (unset = the flag, as before) | `9739bc104` |

New environment variables for the settings register (status `opt-in`): `STRATA_SM70_MMVQ_NW_EXACT`, `STRATA_Q4S_LOP3`,
`STRATA_STAGE_DIRECT`, `STRATA_IO_PF_RANDOM`. `STRATA_STAGE_PIN` already exists.

## Building on the box

As in [core.md](core.md#building-on-the-box): plain CMake from `engine/`, the same `$common` options, the two build dirs. Add these
targets to the ones core.md builds:

```powershell
cmake --build build-bm-flash -j 12 --target strata native_i8_parity b6_mmvq_bench mmvq_multi_parity prefill_expert_paths_bench file_expert_source_test
cmake --build build-bm-q4 -j 12 --target strata q4s_parity file_expert_source_test
```

Lock the clocks (`nvidia-smi -lgc 1455`) before any timing and compare only within one session. Save everything under
`docs/bench-results/2027-01-XX-v100-bigmodels-batch2/core/` (`$out` below), with the stderr of every engine run.

---

## BM2-1: `I8H_LDH` 136 -> 140 (bit-identical, on)

**What changed** (`src/kernels/cuda/i8h_volta.cuh`). The Volta form of the int8 expert kernels (tile code 5, the prompt path's pick on a
V100 from 160 entries an expert) reads each quad pair's A row and B column with one LDS.64 per k-step. A 64-bit shared load is served per
half warp: half warp 0 touches rows r0+0..3 and r0+8..11, half warp 1 rows r0+4..7 and r0+12..15. A 136-half pitch is 272 B = 17 x 16 B, so
rows r and r+8 are 17 x 128 B apart, in the same banks: every A and every B load was a 2-way conflict. 140 halves = 280 B = 35 x 8 B, an odd
8 B pitch: the 8 rows of a half warp land in 16 distinct bank pairs (checked with a bank model of the kernel's own addresses: 136 -> 2-way,
132 and 140 -> conflict-free). The stage stores stay 2-way at any pitch, as before (8 of them per 64 loads).

Shared memory: at most 45,312 B a block (IQ2_XXS / IQ3_S, with their 2 KB grid and 2 KB sign tables) against 44,288 B. That is below 48 KB,
so no opt-in attribute, and two blocks take 90,624 B of the 96 KB carveout, the same as before: the occupancy stays 2 blocks (16 warps) per
SM. 132 would save 1 KB and be as good for the loads; 140 was kept because it is the item as written and costs nothing in occupancy.

**Why bit-identical.** Only shared-memory addresses move. Every product, every integer partial sum (exact in FP32: at most 32 products of
127 x 127) and every epilogue operation is the same, in the same order.

**Test** (default-shape build). `native_i8_parity` never reached tile 5 before: its checks ask for tile 5 only on K-quant pairs, which
tile 5 does not cover, so those calls fell back to tile 4. The new `--i8h` mode runs every pair tile 5 covers with `STRATA_I8_TM=5`
against `STRATA_I8_TM=2` on the same plans:

```powershell
build-bm-flash\native_i8_parity.exe --i8h > $out\BM2-1-i8h.txt
```

**Pass.** Every `i8h ...` line says `tile 5 vs tile 2 same`, no `FAIL`, last line `native_i8_parity --i8h: all ok (N format/shape rows on
tile 5)` with N > 0. Exit 77 means the card did not take tile 5 (not a V100, or `STRATA_I8_SM70=0`). Optional, with a second build of the
parent commit `4a2bd981a`: its `hash5` values equal this build's line for line (the build-to-build proof; the tile-5-vs-tile-2 check above
already proves the bits within one build).

**Bench.** One prompt layer of Flash-Next experts, tile 5 against tile 3 in the same run (the tile the Volta rule picks below 160 entries):

```powershell
build-bm-flash\prefill_expert_paths_bench.exe --shape=flash --tokens=8192,20000 "--only=IQ3_S / IQ4_NL" "--only=IQ3_XXS / IQ4_NL" "--only=IQ2_S / Q2_0" --i8-tm=3,5 --no-mmq --no-fp16 --no-fused --no-grp --no-ref > $out\BM2-1-bench.txt
```

**Reading it.** The `I8t5` row's hash must equal the `I8t3` row's in every table (the tiles only group entries). The i8_expert_rule.hpp
comment has the old tile-5 / tile-3 ratios (0.96 vs 0.95 of MMQ at 8,192 tokens, 0.86 vs 0.82 at 26,000). **Default:** already on. If
`I8t5` now beats `I8t3` clearly at 8,192 tokens, lowering `kI8hMinAvg` (160) is the follow-up; that needs a sweep at 2,048-8,192 tokens.

## BM2-4: bit-exact 2-warp Volta MMVQ (`STRATA_SM70_MMVQ_NW_EXACT=1`, off)

**What changed** (`src/kernels/cuda/native_mmvq.cu`, `include/strata/kernels/native_mmvq.hpp`, `src/kernels/b6_mmvq_bench.cpp`).
llama.cpp runs the K-quants at ncols = 1 on 64 threads on Volta (+1.8-3.2 % decode) by giving each thread a different share of K and
grouping the warp partials differently. That is not bit-identical, and it would break the multi_exact contract (a multi-column call's
column j must be bitwise the single-column call). `sm70_kq_mmvq_nw2_kernel` runs 2 warps where thread t plays both stock threads t and t+64:

- one accumulator per virtual thread, each fed the stock thread's K blocks in the stock order. Virtual thread t+64 starts 64/T blocks later
  with the same kqs, because 64 is a multiple of T.
- warp 0 adds the four virtual warps' partials in the stock order, (((w0 + w1) + w2) + w3), then runs the same XOR tree.
- the same dot functions, rows per block and small-K test, so the same grid.

The output is bitwise the 4-warp kernel's. The switch is read at first use, and it applies only on a compute capability 7.0 / 7.2 device
(a per-device check). `native_mmvq_set_sm70_nw_exact(1 / 0 / -1)` overrides it for benches.

**Test and bench** (default-shape build):

```powershell
build-bm-flash\b6_mmvq_bench.exe 500 0 nw2 > $out\BM2-4-b6-nw2.txt
$env:STRATA_SM70_MMVQ_NW_EXACT = "1"; build-bm-flash\mmvq_multi_parity.exe > $out\BM2-4-multi-parity.txt; Remove-Item Env:STRATA_SM70_MMVQ_NW_EXACT
```

`b6_mmvq_bench ... nw2`: A = the stock kernels, B = the 2-warp ones, at the model's shapes plus Q3_K and the small-K launch of each K-quant
(`nw2 ...` rows: 4 rows a block, a partial last block). Per row and width it prints A ms, B ms and `B=A, A=1col, B=1col` (memcmp).

**Pass.** The header line has no `NOT TAKEN`. Every row reads `ok ok ok`, no `DIFF` / `NONFINITE`, and the last line is `b6_mmvq_bench: ok`.
mmvq_multi_parity ends `mmvq_multi_parity: ok.`

**Decode** (Flash-Next IQ2_XS or IQ3_XXS, greedy, the usual serve setup, with and without `STRATA_SM70_MMVQ_NW_EXACT=1`): decode tok/s,
median of 6 answers of 512 tokens. The greedy text must be identical.

**Default flip:** on if `B ms` < `A ms` at cols 1 for the K-quant rows, in particular `head Q5_K` and the `gdn ...` Q4_K / Q5_K / Q6_K rows,
and decode tok/s is not lower. If one format or the small-K launch is slower (`nw2 sK Q3_K` uses 235 registers against the stock 119), keep
that one on the stock kernel. Tell the coordinator which; it is a one-line change in the launcher.

## BM2-5c fix: the 4P+8C q4s decode used `q - 8` (correctness, on)

**What was wrong** (`src/kernels/cuda/strata_hmma_grouped_experts.cuh`, `decode8_scaled_h2`). The producer decode of `k_q4s_hmma_4p8c` is
the Volta / Turing default for q4_lite prompts (`STRATA_HMMA_GROUPED`). It computed `(magic(q) - (8388608.0f + sk_half(C))) * eff`. But
8388608 + 7.5 is not a float (the spacing at 2^23 is 1), so the constant rounded to 8388616 and every code-4 weight decoded as
`(q - 8) * eff` instead of `(q - 7.5) * eff`. Codes 2 / 3 / 5 / 6 likewise lost their half step.

Every other decode uses the true zero point: the CPU reference (`q4_moe_cpu.cpp`), the scalar GPU decode (`decode_q8_f32`) and `k_q4s_tc`
(2q - 15). The difference is IEEE single arithmetic, not the card. A host emulation of the old and fixed decodes differs in 3.3M of 4.1M
half2 words over a sweep of fp16 scales.

**Fix.** Subtract 2^23 first and the zero point second: both steps are exact, so the product is rounded once, as in the reference. The
signed codes are unchanged bit for bit.

**Test** (q4_lite build): `build-bm-q4\q4s_parity.exe > $out\BM2-5c-q4s-parity.txt`. **Pass:** `PASS [4b]` at the normal input scale
(before the fix this line should have failed on a V100: an error of about 0.1 rel_l2 against 5e-4), and `PASS [5]` with `4P+8C default vs
(q - 7.5) * eff 0 of ... halves differ`. End-to-end (q4_lite, Qwen4-35B-A3B-UD-Q4_K_M or the IQ2_S trunk40, a 32K prompt): needles 3/3. The
prompt output differs from the previous build; that is the fix. If `[4b]` still fails, report the `max_rel_l2` values: the fix commit
reverts on its own.

## BM2-5c: LOP3 magic nibble->fp16 decode (`STRATA_Q4S_LOP3=1`, off)

**What changed** (`src/kernels/cuda/q4s_expert.cu`, `strata_hmma_grouped_experts.cuh`, `include/strata/kernels/q4s_expert.hpp`,
`src/kernels/q4s_parity.cpp`). Code 4 keeps eight 4-bit codes per lane in four bytes, value i = nibble i (low nibble first, k order),
zero point 7.5. Both default decodes first spread the nibbles into bytes (`unpack8<4>`, about 14 integer ops). Our own version of the
TurboMind idea (`cvt_f16x8_u4` in reference/tensor-core/lmdeploy-turbomind/quantization.h; ideas only) has two forms:

- `k_q4s_tc` (the Volta WMMA tile when `STRATA_HMMA_GROUPED=0`, and other cards' fallback tile): `decode8_q4_lop3`. One PRMT puts byte k of
  (w << 4) in the low half and byte k of w in the high half. One LOP3, `(p & 0x00F000F0) | 0x54005400`, leaves each nibble under the
  0x5400 exponent, reading 64 + q. One HFMA2, `x * 2 - 143`, gives 2q - 15. That is 1 SHL + 4 PRMT + 4 LOP3 + 4 HFMA2 per eight values,
  against about 14 + 4 PRMT + 4 HSUB2 + 4 HFMA2.
- `k_q4s_hmma_4p8c` producers: `decode8_scaled_h2_q4nib`. Each nibble goes in the top half of a byte under the float magic (2^23 + 16q).
  Subtracting 2^23 + 120 leaves 16 (q - 7.5) exactly, and multiplying by eff / 16 (exact: a power of two) gives the same real number as
  (q - 7.5) * eff, so the same float and the same FP16 rounding. It saves the spread and one float subtract per value. The producers are
  probably not the 4P+8C bottleneck (the consumer warps' WMMA is), so expect little there.

**Why bit-identical.** In the FP16 form every intermediate is an integer FP16 holds exactly, and 2q - 15 is odd (never a signed zero). The
float form is exact up to the one multiply the default also rounds. The nibble order is k order and the zero point is a constant, so
nothing in the q4s format gets in the way. `q4s_parity [5]` (`q4s_lop3_selfcheck`) runs every byte value at every byte position through
both forms and the defaults, and the scaled form over all 63,488 finite fp16 block scales x six scale bytes. Only code 4 takes the new
kernel instances.

**Test** (q4_lite build):

```powershell
build-bm-q4\q4s_parity.exe > $out\BM2-5c-lop3-off.txt
$env:STRATA_Q4S_LOP3 = "1"; build-bm-q4\q4s_parity.exe > $out\BM2-5c-lop3-on.txt; Remove-Item Env:STRATA_Q4S_LOP3
```

**Pass.** Both: `PASS [5] ... 0 of ... differ` three times, every `[4a]` / `[4b]` PASS, and the `[4b]` `max_rel_l2` / `max_abs` values equal
in the two files (code 4 ran the new decode in the `on` file).

**Bench** (q4_lite, a model with code-4 experts, a fixed 8K prompt, prompt tok/s from `--stats`), four arms: base; `STRATA_Q4S_LOP3=1`;
`STRATA_HMMA_GROUPED=0`; `STRATA_HMMA_GROUPED=0 STRATA_Q4S_LOP3=1` (the last two time `k_q4s_tc`, where the decode is inline with the
MMAs). Greedy output identical within each pair. **Default flip:** on if either pair is faster and the outputs are identical.

## BM2-8a: the stage-buffer reuse race behind `STRATA_STAGE_PIN=1`

**The race** (`src/core/expert_source.cpp` comment at `STAGE_PIN_DEFAULT`, `src/program/generate.cpp`, `src/core/peer_experts.cpp`).
Pinned stage buffers corrupted IQ3_S decode after a 4096-token prompt in the 0.1.41 gate (48 tokens of id 0). The #1237 fence that
followed works like this: `note_async_read` records an event after a copy, and `claim_stage` waits on it before it refills the buffer. But
it covers only copies that announce themselves. These consumers queued a `cudaMemcpyAsync` out of a `blob_stable()` / `blob()` pointer,
which is a stage buffer whenever the tier is staged, and never announced it:

- the adaptive tier's swap-ins, in serve and generate mode, one at a time (`adapt_copy_h2d`) and batched (`copy_blobs`). This is the decode
  path after a long prompt.
- the elastic K/V refills.
- the tp2 startup fill.
- `PeerExperts::adapt`.

With page-locked buffers such a copy can still be reading a buffer that `claim_stage` has already handed to the next blob. With pageable
buffers the driver copies before the call returns, which is why the default never saw it. Each now calls `note_async_read(b, stream)`. For
a pageable buffer that returns at once, so the default is unchanged.

**Switch.** `STRATA_STAGE_PIN=1` (existing, opt-in; `STAGE_PIN_DEFAULT` stays 0).

## BM2-8b: unbuffered reads straight into the stage buffers (`STRATA_STAGE_DIRECT=1`, off)

**What changed** (`src/core/expert_source.cpp`, `include/strata/core/expert_source.hpp`). On Windows the unbuffered tier read every miss
into the thread's scratch and then memcpy'd it into its stage buffer. With `STRATA_STAGE_DIRECT=1`, when the reads are unbuffered and the
pack is experts.bin:

- the stage buffers are sector-aligned and one sector longer than a sector-rounded blob.
- each blob sits at its file offset modulo the sector (packed experts.bin blobs are rarely aligned), so the aligned window around it starts
  at the buffer.
- `read_direct` reads that window into the buffer itself, as a request of its own, with no memcpy.

With `STRATA_STAGE_PIN=1` as well, the buffers are `cudaHostAlloc`'d (page-aligned), which gives C-SSD1 and C-SSD2 together. The engine
prints `STRATA_STAGE_DIRECT=1: blobs read straight into ...` at the first buffer, and a closing line with the direct reads and, with
pinning, the refills that had to wait for a copy.

**Trade-off.** Each blob is now its own request, where the scratch path merges neighbours into requests of up to 32 MiB (NTFS slows small
unbuffered reads of a mapped file: see the read_direct comment). The box decides.

### BM2-8 tests (both parts)

1. Host test (either build, no GPU needed for this part): `build-bm-flash\file_expert_source_test.exe > $out\BM2-8-fes-test.txt`.
   **Pass:** last line `file_expert_source_test: PASS`, and a line `stage-direct reads N` with N >= 14 (7 experts x 2 layers, every blob
   memcmp'd against the file, no mapping fallbacks).
2. Model gate (default-shape build; Flash-Next IQ3_S if the box has it, else IQ3_XXS; `--ssd-experts` or `--resident-budget-gib 16`; serve
   with the adaptive tier as usual; a fixed 4096-token prompt, then 512 greedy tokens; the same prompt set per arm):
   - `base`: nothing set
   - `pin`: `STRATA_STAGE_PIN=1`
   - `direct`: `STRATA_STAGE_DIRECT=1`
   - `pin-direct`: `STRATA_STAGE_PIN=1 STRATA_STAGE_DIRECT=1`

   Record decode tok/s (median of 6 answers of 512 tokens), the prompt time, `--stats`, and the closing `FileExpertSource:` line.

**Pass.** Greedy output byte-identical to `base` in every arm: no token-0 runs, identical SHA-256 of the answers. `pin` was the failing arm
in 0.1.41; if it still differs, report the first differing token and the `refills waited` count.

**Default flip** (owner): `STRATA_STAGE_PIN` on by default (`STAGE_PIN_DEFAULT 1`, which already keeps pageable buffers on low-RAM boxes)
if `pin` is identical and not slower. `STRATA_STAGE_DIRECT` on if `direct` (or `pin-direct`) decodes faster than `base` (`pin`) and is
identical.

## BM2-9: mapped prefetch without `FILE_FLAG_RANDOM_ACCESS` (`STRATA_IO_PF_RANDOM=0`)

**What changed** (`src/core/expert_source.cpp`, `set_io_prefetch`). The Windows mapped io prefetch (`STRATA_IO_PREFETCH=1`, no unbuffered
tier) reads each predicted experts.bin blob with a buffered ReadFile on handles opened with `FILE_FLAG_RANDOM_ACCESS`. That is the flag the
mapping's own handle once lost 14x to: it also lets the cache manager drop the file's pages quickly. `STRATA_IO_PF_RANDOM=0` opens the
handles with `FILE_ATTRIBUTE_NORMAL` and prints so once. Unset, or any other value, keeps the flag as before. Only when the bytes reach the
file cache can change, not which bytes the mapping reads.

**Test** (default-shape build, the mapped tier: no `--resident-budget-gib` / `--ssd-experts`; the core.md BM-S5a test 2 setup), three arms:
- `pf`: `STRATA_IO_PREFETCH=1`
- `pf-norand`: `STRATA_IO_PREFETCH=1 STRATA_IO_PF_RANDOM=0`
- `pf-pvm`: `STRATA_IO_PREFETCH=1 STRATA_IO_PF_PVM=1`

Run each arm once cold (after a reboot or `RAMMap -Et`) and once warm. Record decode tok/s, `STRATA_IO_STATS=1`'s `pf_used` / `pf_unused`,
and Task Manager's standby size after the run.

**Pass.** Greedy output identical in every arm. **Default flip:** drop the flag (make 0 the default) if `pf-norand` is at least as fast
warm and faster cold, without a larger standby list pushing the RAM copy out.

---

## Runner steps

For run_bm.ps1 (the coordinator adds them). `$out` = `docs/bench-results/2027-01-XX-v100-bigmodels-batch2/core`. Steps without a pass
regex are manual (the engine serve setup).

| Id | Phase | Cmd | Out file | Pass regex | MinFreeMiB |
| --- | --- | --- | --- | --- | --- |
| B2.core.1.i8h | correct | `build-bm-flash\native_i8_parity.exe --i8h` | BM2-1-i8h.txt | `native_i8_parity --i8h: all ok \(\d+ format/shape rows` (and no `FAIL`; exit 77 = skip) | 1024 |
| B2.core.1.bench | bench | `build-bm-flash\prefill_expert_paths_bench.exe --shape=flash --tokens=8192,20000 "--only=IQ3_S / IQ4_NL" "--only=IQ3_XXS / IQ4_NL" "--only=IQ2_S / Q2_0" --i8-tm=3,5 --no-mmq --no-fp16 --no-fused --no-grp --no-ref` | BM2-1-bench.txt | `^RESULT ` (exit 0); then the I8t3 and I8t5 hashes equal per table | 6144 |
| B2.core.4.b6 | bench | `build-bm-flash\b6_mmvq_bench.exe 500 0 nw2` | BM2-4-b6-nw2.txt | `b6_mmvq_bench: ok` (and no `NOT TAKEN`) | 2048 |
| B2.core.4.multi | correct | env `STRATA_SM70_MMVQ_NW_EXACT=1`; `build-bm-flash\mmvq_multi_parity.exe` | BM2-4-multi-parity.txt | `mmvq_multi_parity: ok\.` | 1024 |
| B2.core.4.decode | model | serve, Flash-Next, with / without `STRATA_SM70_MMVQ_NW_EXACT=1`; decode tok/s, greedy text | BM2-4-decode-<arm>.log | manual: identical text | - |
| B2.core.5c.off | correct | `build-bm-q4\q4s_parity.exe` | BM2-5c-lop3-off.txt | `PASS \[5\] .*vs decode8_int_h 0 of .*nibble vs default 0 of .*eff 0 of` and `PASS \[4b\]` | 1024 |
| B2.core.5c.on | correct | env `STRATA_Q4S_LOP3=1`; `build-bm-q4\q4s_parity.exe` | BM2-5c-lop3-on.txt | as B2.core.5c.off | 1024 |
| B2.core.5c.cmp | correct | compare the `[4b]` `max_rel_l2=` values of the two files (as A.core.R2.cmp) | BM2-5c-4b-compare.txt | `SAME` | 0 |
| B2.core.5c.prompt | model | q4_lite 8K prompt; arms base / `STRATA_Q4S_LOP3=1` / `STRATA_HMMA_GROUPED=0` / both; prompt tok/s, greedy text; needles 32K on base | BM2-5c-prompt-<arm>.log | manual: identical text within each pair, needles 3/3 | - |
| B2.core.8.host | correct | `build-bm-flash\file_expert_source_test.exe` | BM2-8-fes-test.txt | `file_expert_source_test: PASS` and `stage-direct reads (1[4-9]\|[2-9]\d\|\d{3,})` | 0 |
| B2.core.8.gate | model | serve, IQ3_S (or IQ3_XXS) Flash-Next, `--ssd-experts`, 4096-token prompt + 512 greedy; arms base / pin / direct / pin-direct | BM2-8-<arm>.log | manual: answers' SHA-256 equal to base | - |
| B2.core.9.mapped | model | serve, mapped tier, arms pf / pf-norand / pf-pvm, cold and warm | BM2-9-<arm>-<cold\|warm>.log | manual: identical text; tok/s | - |

---

## What was checked locally

No GPU and no full build (the owner's rule). Each touched file was compiled on its own with the q4_lite build's own command line
(`strata-bm-builds/core-c/compile_commands.json`, paths moved to this worktree), with `-Xptxas -v` for the .cu files, for sm_70 and sm_86.

| File | sm_70 | sm_86 | New / changed kernels (ptxas sm_70) |
| --- | --- | --- | --- |
| `iq_kernels.cu` (with `i8h_volta.cuh`) | ok | ok | `i8h_kernel` instances: 94-125 registers, 0 stack, 0 spill |
| `native_mmvq.cu` | ok | ok | `sm70_kq_mmvq_nw2_kernel` large-K / small-K: Q3_K 100/235, Q4_K 54/78, Q5_K 56/88, Q6_K 52/90 registers (stock: 62/119, 38/70, 40/76, 40/72); 0 stack, 0 spill |
| `q4s_expert.cu` (with `strata_hmma_grouped_experts.cuh`) | ok | ok | `k_q4s_tc` L3: 126/127 registers (as the default instances), 0 stack; `k_q4s_hmma_4p8c` every instance, default and L3: 168 registers, 32 B stack (as before), 0 spill; `k_q4s_lop3_selfcheck`: 40 registers, 0 stack. sm_86 `k_q4s_tc<4>`: 94/96 registers, 0 stack |
| `expert_source.cpp`, `generate.cpp`, `peer_experts.cpp` (cl.exe; generate and peer_experts also with `STRATA_HAVE_Q4S` undefined) | ok | - | - |
| `native_i8_parity.cpp`, `b6_mmvq_bench.cpp`, `q4s_parity.cpp`, `file_expert_source_test.cpp` (cl.exe) | ok | - | - |

Other local checks:
- **BM2-1:** a per-half-warp bank model of `i8h_kernel`'s A, B and store addresses: 136 -> 2-way loads; 132 and 140 -> conflict-free loads;
  stores 2-way at all three pitches.
- **BM2-5c:** a host emulation (IEEE single / half, round-to-nearest-even) of the decodes.
  - `decode8_q4_lop3` vs `decode8_int_h<4>`: 0 of 1,024 words differ.
  - `decode8_scaled_h2_q4nib` vs the fixed `decode8_scaled_h2<4>`: 0 differ over 4,008 scales x 256 words.
  - the old decode vs the fixed one: 3,338,120 half2 words differ (the bug).

Not checked here:
- every GPU behaviour, including the bit-identity claims (the tests above make each one a box check).
- the default-shape (Flash-Next) compile of the host files.
- Linux: `STRATA_STAGE_DIRECT` is Windows-only and does nothing there (the host test checks that).
- HIP: the new MMVQ and LOP3 code is CUDA-only (`__HIPCC__` guards); the HIP compile was not checked.
