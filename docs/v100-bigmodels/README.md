# V100 BigModels: runs A, B, C and D

This branch (`Claude-BigModels`) does two things:
1. Runs models that are bigger than VRAM + RAM by streaming from the SSD. The flagship is DeepSeek-V4.1-Flash at its
   official FP8/FP4 precision (510 GB).
2. Brings the V100 (sm_70) paths of every engine up to the techniques of the Ling32 MLA work.

The branch sits on top of the upstream v0.2.49 merge (`merge/v0.2.49`). Engines build as 0.1.101, or 0.1.101.1 after
`release_fox.py prepare`.

**Nothing here has been built in full or run on a GPU.** On the dev PC, the changed `.cu` files were compile-checked one at a
time for sm_70 (and sm_86 where relevant), with ptxas register and stack counts, and the Python tests were run. The first full
builds happen on the box, so expect a fix or two. Send the failing log and I'll fix it.

**Every new path is behind a switch and off by default**, unless its section says it is bit-identical or a confirmed
correctness fix. Each item's section gives its switch, its test, what passing means, and when a default should flip.

## The guides

| Area | Guide | Runs |
| --- | --- | --- |
| Core engine (Qwen3.8-Flash-Next, q4_lite) | [core.md](core.md) | A, C |
| DeepSeek-V4.1 at official precision | [ds-official.md](ds-official.md) | B |
| DeepSeek-V4.1: SSD reads and sm_70 kernels | [ds-perf.md](ds-perf.md) | A, B, C |
| Ling32 + Glimmer | [ling32-glimmer.md](ling32-glimmer.md) | A, C |
| NemoChonk (Mistral 5) | [nemochonk.md](nemochonk.md) | A, C |
| Hy4 (both programs) + Inkling | [hy4-inkling.md](hy4-inkling.md) | A, B |
| Batch 2, core engine | [batch2-core.md](batch2-core.md) | D |
| Batch 2, Ling32 | [batch2-ling32.md](batch2-ling32.md) | D |
| Batch 2, DeepSeek-V4.1 + NemoChonk | [batch2-dsv41-ncx.md](batch2-dsv41-ncx.md) | D |

## Before the runs

1. **Check out the branch.**
   ```
   git fetch origin
   git checkout Claude-BigModels
   git pull
   ```
2. **Start the downloads early.** The last two are large.

   | Model | For | Size |
   | --- | --- | --- |
   | Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (2 shards); q4_lite: Qwen4-35B-A3B IQ2_S-trunk40 or UD-Q4_K_M | core | see core.md |
   | Ling-3.2-Air SQ-96 + the MTP sidecar | ling32 | 80.9 + 0.9 GiB |
   | Glimmer UD-Q4_K_XL, UD-Q6_K_XL, Q8_0 | glimmer sweep | 10.7–29.6 GB |
   | NemoChonk-Nano-95B-A7B Ultra | nemochonk | 47.2 GiB |
   | Hy4 SQ-128 (strata-hy4) and a Q4_K_M GGUF (strata-hy4-gguf) | hy4 | see hy4-inkling.md §1 |
   | Inkling-2-Mini SQ build (+ the DFlash2 drafter) | inkling | see hy4-inkling.md §1 |
   | DeepSeek-V4.1-Flash GSQ-RCO IQ2_XXS + the Engram | ds-perf (runs B, C) | 129 GiB + 103 GiB |
   | **DeepSeek-V4.1-Flash-1214 official shards** (deepseek-ai) | ds-official (run B) | **475 GiB download, then a 278 GiB repack** |

3. **Lock the clocks** (`nvidia-smi -lgc 1455`). Compare speeds only within one session, as in runs 1–15.

## Run A: kernels, Windows SSD paths, decode items

Kernel tests that need no model come first in every guide. Run them before the model tests.

- **core.md, "Run A":**
  - S5a: Windows io prefetch and decode gate
  - S5b: prompt planner inputs
  - R1: non-resident KV pages, a correctness fix, on
  - R2: FP16 range of the q4_lite experts
  - R4: HC reads, a row ahead
  - V1a, and the V2a sweep
- **ds-perf.md, "Run A":**
  - V1d: CPU lane check
  - R20: lean decode attention
  - R23: warp routing picks
- **ling32-glimmer.md, steps 1–6:**
  - V1b: MSVC SIMD, on, bit-identical
  - V3: sm_70 prefill tile
  - R47: S8 GEMV rows
  - S5d: pageable tail
  - the MTP and Glimmer build sweeps
- **nemochonk.md:**
  - the kernel tests
  - S5e: unbuffered reads
  - N1: FP16 range audit
  - N2: FP16 trunk cache
  - the V2c sweep
- **hy4-inkling.md §3–4:**
  - V6: native sm_70 MLA
  - R30: FP16 clamp, on
  - R31: row-major B
  - R32: sm_70 GEMM loops, on, with a legacy A/B build
  - I1: FP16 drafter
  - R60: word loads
- **From the upstream merge:** `gdn_parity` on the default shape, with and without `STRATA_GDN_SPLIT=1`. It must pass in both
  cases. This confirms keeping the fork's batched GDN commit over upstream's q4_lite-only rule. Build it in core.md's
  `build-bm-flash` folder (add `gdn_parity` to the target list), then run:
  ```
  build-bm-flash\gdn_parity.exe > gdn-default.txt
  $env:STRATA_GDN_SPLIT=1; build-bm-flash\gdn_parity.exe > gdn-split.txt; Remove-Item Env:STRATA_GDN_SPLIT
  ```

## Run B: big models from the SSD

- **ds-official.md (the flagship):**
  1. Download the official checkpoint.
  2. Repack with `--verify`.
  3. FP8 parity test.
  4. Model runs with the placement log and the SSD read counters.
  5. Coherence check against the IQ2_XXS build.
- **ds-perf.md, "Run B":**
  - expert reads over several drives (`DS4_STORE_MIRROR`; needs a second drive with a copy)
  - the `expert reads:` stats line
  - the warm-up into the RAM store
  - the read-ahead, threads and split sweep
- **hy4-inkling.md §5:** H1, the hy4-gguf SSD tier with a capped RAM tier so that the SSD really runs on the 192 GB box, and
  the drive-speed probe.

## Run C: prompt kernels

- **core.md, "Run C":**
  - V7a: sm_80 gates lifted
  - V7b: Volta block scorer
  - V7b: Q4_0-KV prompt attention
  - R6: padding skip, on, bit-identical
- **ds-perf.md, "Run C":**
  - V4a: WMMA prompt attention
  - V4b: m8n8k4 MXFP4 expert kernel
  - the 16K/32K prompt A/B
- **nemochonk.md:**
  - V5a: GDP scan on WMMA
  - V5b: quantised-KV MQA on WMMA

## Run D: batch 2 (start-here list)

The "Start here" items of [EXTERNAL_COMPARISON.md](EXTERNAL_COMPARISON.md), in three guides:
[batch2-core.md](batch2-core.md), [batch2-ling32.md](batch2-ling32.md) and [batch2-dsv41-ncx.md](batch2-dsv41-ncx.md), plus
item 10's env-only sweeps (`DS4_STORE_POLICY`, `DS4_READ_SPLIT`, `DS4_STORE_THREADS`, `STRATA_L32_S8P1_NR`,
`STRATA_L32_PF_LEAD`). These items are **on by default**, so the box must confirm them:
- **BM2-1:** the `I8H_LDH` 136 -> 140 pitch (bit-identical): `native_i8_parity --i8h`.
- **The q4s zero-point fix** (commit `b0fe964c5`, BM2-5c fix): a correctness fix that changes q4_lite prompt output on
  Volta/Turing. `q4s_parity` `[5]` must say `(q - 7.5) * eff 0 of ...`, and needles must stay 3/3.
- **BM2-2:** ncx `NCX_OLDTC_SKIP16=1` (skip the empty second tile): golden byte-identical with the v1 kernels forced.
- **The ling32 V3 LOP3 decode** (BM2-5l, on inside the opt-in `STRATA_L32_V3`): `ling32_bm2_test`, `ling32_v3_test`, and
  identical `GEN:` ids with LOP3 on and off.
- **The probe gates** (BM2-6l ling32 V3, BM2-6d dsv41 `DS4_MOE884` / `DS4_ATTN_WMMA70`): probe `ok` on the box, and the
  forced-failure fallback works.

## Results

Save each run under `docs/bench-results/2027-01-XX-v100-bigmodels-run<A|B|C|D>/<area>/`. The file names are listed in each
guide. Keep every engine run's stderr, because it says which path each switch took. Commit the folders, push, and tell me
"results are up". I'll read them, decide which defaults can flip, and fix what failed.

## Running it unattended

`tools/fork/v100_bm/run_bm.ps1` runs the guides' commands from a data table: every build, every no-model correctness test,
every no-model bench and every model test that has a concrete command. Steps that need the serve setup, the needle bench, a
build of a parent commit or a human judgement are listed as MANUAL, with the guide section. Windows PowerShell 5.1.

**Set up once.** Copy `tools/fork/v100_bm/models.example.psd1` to `tools/fork/v100_bm/models.psd1` and fill in the model
paths (one key per placeholder in the guides: `$L32`, `$U`, `$HY4SQ`, ...) and `ReloadCommand`, the command that starts the
driving model. A step whose key is empty is SKIPPED with "set <key> in the models file".

**Run D: batch 2 (start-here list).** Ids `D.*`, from the "Runner steps" tables of [batch2-core.md](batch2-core.md),
[batch2-ling32.md](batch2-ling32.md) and [batch2-dsv41-ncx.md](batch2-dsv41-ncx.md), plus EXTERNAL_COMPARISON.md item 10's
sweeps. It needs no new models-file keys (it uses `$L32`, `$U`, `DsPerfM` / `DsPerfE`), and `-Run D` alone builds what it
runs. Steps that an A/B/C step already runs with the same command are not repeated: those steps also list run D and keep
their output in their own run folder (`A.l32.V3.ctest-v3chain`, `A.l32.R47.*`, and `B.dsperf.base`, `lfu`, `split2`,
`split4`, `thr16`, `ids-cmp`). Confirm the default-on items first: BM2-1 i8h pitch, the q4s zero-point fix `b0fe964c5`
(changes q4_lite output on Volta/Turing), BM2-2 ncx skip16, the ling32 V3 LOP3, and the probe gates (see
[Run D](#run-d-batch-2-start-here-list)).

**The driver's flow** (the LLM agent on this V100 holds about 30 of 32 GB VRAM and 150 of 192 GB RAM, can unload itself, and
cannot reload itself):
1. Run `powershell -NoProfile -File tools\fork\v100_bm\start_bm.ps1 -Run A,B,C,D` (the default; add any `run_bm.ps1`
   parameter, e.g. `-Run D` for batch 2 alone). It starts
   `run_bm.ps1 -Unattended` detached (through WMI, so it is not a child of the driver), writes
   `docs\bench-results\<date>-v100-bigmodels-runner\runner.json` (launcher and runner PID, start time, log paths) and returns.
2. Unload.
3. After the reload, read `runner-done.json` (end reason, counts per result, the summary paths) and then each run's
   `SUMMARY.md`.

**Phases and passes.** Each step has a phase: `build` (CMake / `tools/packaging` builds, CPU and RAM only), `correct` (parity
tests, self-tests, CPU tests), `bench` (the no-model benches) and `model`. The runner works in two passes:
- **Pass 1, shared:** the builds (with `-Jobs 8` in unattended and shared mode; RAM is tight next to the driver) and the
  correctness steps that fit next to the driver. Before each correctness step, free VRAM and free RAM are checked against the
  step's `MinFreeMiB` / `MinFreeRamGiB`; a step that does not fit is deferred. Results of correctness tests are valid on a
  shared card, but their timings are not: the summary marks such steps `shared`.
- **Idle wait:** the card counts as idle when other processes hold at most `-IdleMiB` (1024) of VRAM
  (`nvidia-smi --query-compute-apps`) and free RAM is at least `-IdleRamGiB` (120). It polls every 30 s for up to
  `-IdleWaitMin` minutes (60 in unattended mode, 0 otherwise).
- **Pass 2:** the deferred correctness steps, then the benches (clocks locked with `nvidia-smi -lgc 1455`; a failure to lock,
  e.g. without admin, is logged and the run continues unlocked), then the model steps. Model steps also check RAM: the official
  DeepSeek path needs 160 GiB free.

**If the card never frees** within `-IdleWaitMin`, every step that needs the idle card is SKIPPED with the reason (which
processes held how much, and the free RAM). Steps that do not need the card still run: deferred correctness steps that now fit,
downloads, the repack, and the comparison steps. The summaries, `runner-done.json` and the reload still happen. The same holds
after `-MaxHours` (12), a crash, or a failed step: the end of the run is a `finally` block.

**Outputs.** Per run: `docs\bench-results\<date>-v100-bigmodels-run<A|B|C|D>\<area>\` with the file names the guides give (a few
extra, named in the step table: compare files, `.prompt-ids.txt` inputs, stdout of runs whose stderr is the guide's log), plus
`SUMMARY.md` and `summary.json` (every step: result PASS / FAIL / INFO / SKIPPED / MANUAL, time, output file, reason or guide
section), rewritten after every step. The runner folder `...-runner\` holds `runner.json`, `runner.log`,
`runner-console.log`, `runner-done.json`, `build\<id>.log` and `inputs\` (the generated id and token files).

**Resuming.** A finished step writes `<area>\.done\<id>.json`; the next run with the same `-Stamp` (default: today) skips it
unless `-Force` (or `-RetryFailed` for FAIL markers) is given, or one of its builds changed. Builds always run; Ninja makes a
no-change build quick.

**Other modes and switches.** `-SharedOnly` runs the builds and the correctness steps that fit next to the loaded driver, then
stops. `-DryRun` lists every step with its env, commands, output and why it would run or skip. `-Only` / `-Skip` take step-id
wildcards (`-Only 'A.core.*'`). `-AllowDownload` is needed for the 475 GiB official DeepSeek download. `-LockClocks off`
leaves the clocks alone. The runner deletes nothing outside the out folders; it only replaces its own output files.

## Not done in this batch (see each guide's "not done" section)

- **Mistral 5 at full precision.** The Ultra pack has an 8-bit trunk, not BF16. Running Mistral's original BF16 trunk needs a
  new loader in ncx.
- **Left out for size, or because they need profiler data first:**
  - core: S5c, V7c, R7–R11
  - dsv41: R21, the m8n8k4 kernel for the IQ types
  - ling32: R45, R46, V8
  - glimmer: G2
  - hy4 / inkling: R33–R35, R61, R62
  - nemochonk: R51
- **Taken over by upstream v0.2.49's new Volta kernels:** glimmer G1 and R40–R44.
