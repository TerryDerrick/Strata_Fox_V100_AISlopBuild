# ds-perf: strata-dsv41 on the V100 (SSD-bound experts, sm_70 kernels)

Branch `bm/ds-perf`. Engine `strata-dsv41` (`engine/src/dsv41`). Every new path is **off by default**; the defaults are byte-identical
to v0.2.48-Fox. Run A = decode kernels and CPU lane, Run B = SSD / RAM-store tuning, Run C = prompt kernels.

| ID | What | Switch (default) | Run |
|----|------|------------------|-----|
| BM-S4a | expert reads spread over several drives (mirror / partial copies) | `DS4_STORE_MIRROR=<dir\|file>[;...]` (unset) | B |
| BM-S4b | expert-read stats line, per-N-token log, warm-up into the RAM store | `DS4_STORE_LOG=N` (0), `DS4_STORE_DRIVE_STATS=1` (0), `DS4_WARM_STORE=1` (0) | B |
| BM-V1d | MSVC CPU-lane tier check (no code change needed) | none (test `ds4_mx_tier_test`) | A |
| BM-R20 | lean decode attention (q in registers, 2 barriers a tile), same bits | `DS4_ATTN_LEAN=1` (0) | A |
| BM-R23 | routing picks by one warp, same bits | `DS4_ROUTE_WARP=1` (0) | A |
| BM-V4a | sm_70 WMMA prompt sparse attention | `DS4_ATTN_WMMA70=1` (0) | C |
| BM-V4b | sm_70 MXFP4 prompt-expert sets (covers review BM-R22 for MXFP4), same bits | `DS4_MOE884=1` (0) | C |
| (sweep) | split-KV attention on the V100 (existing code, policy-off on sm_70) | `DS4_ATTN_SPLIT=1` (auto: off on sm_70) | C |

Not done: BM-R21 (m8n8k4 index scorer) - see the end. IQ-type m8n8k4 sets (BM-V4b's "IQ where feasible") - not done; MXFP4 first.

## Build (all runs)

From the repo root in a **VS 2022 x64 developer PowerShell** (`& "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64`, then `cd` back to the repo root), CUDA 12.8 on PATH:

```powershell
cmake -G Ninja -S engine/src/dsv41 -B build/dsv41-bm -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/dsv41-bm -j 12
```

This gives `build\dsv41-bm\strata-dsv41.exe` and the tests (`ds4_q10_cuda_test.exe`, `ds4_drives_test.exe`, `ds4_mx_tier_test.exe`, ...).
(`tools/packaging/dsv41/build.py --backend cuda --variant cuda12` builds the package with the tests off; not needed for these runs.)

Host tests first (no GPU; all must pass; `ds4_mv_arch_test` has 2 failures on the base already - RX 6700/7900 vision defaults - ignore it):

```powershell
foreach ($t in "ds4_q10_test","ds4_drives_test","ds4_mx_tier_test","ds4_sched_test","ds4_rules_test","ds4_chunk_unwind_test") { & "build\dsv41-bm\$t.exe"; "$t exit $LASTEXITCODE" } *> bm-host-tests.txt
```

### Model files and prompts

- **IQ2_XXS GGUF** (129.27 GiB, 5 shards) from `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`; download if the box lacks it:
  `hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "*IQ2_XXS*" --local-dir D:\models\dsv41-iq2xxs`
  `$M` below = the first shard (`...-00001-of-00005.gguf`). `$E` = the Engram file the box already uses (IQ4_NL, 103 GiB).
- The official-precision flagship (the ds-official branch's repack) when it exists: the same commands with its model path. The RAM
  store and the mirror apply to GGUF-format packs only (`pk.gguf`); say so in the results if the repack is not GGUF-format.
- Prompt id files (deterministic; the same files for every arm):

```powershell
mkdir bm -Force | Out-Null
foreach ($n in 4096,16384,32768) { python -c "import random;r=random.Random($n);print(','.join(str(r.randrange(1000,120000)) for _ in range($n)))" > "bm\ids$($n/1024)k.txt" }
```

Common: `$env:DS4_NO_EOS="1"` (decode exactly `--n` tokens). Each arm's stdout holds the generated ids (`tok,tok,...`), stderr the stats.
Clear every arm's variables between runs (`Remove-Item Env:DS4_*`). Lock clocks as usual (SM 1455 MHz) for Run A and C.

---

## Run A - decode kernels, CPU lane

### BM-V1d (CPU lane on MSVC)
Finding: dsv41's CPU lane (MXFP4 `ds4_gguf_cpu.cpp` + `ds4_mx_kern.inc`, IQ types via `strata_quant`) does not depend on `__FMA__` /
`__AVX512VNNI__`: MXFP4 tiers are picked by CPUID at run time and their intrinsics compile without `/arch` (the disassembly is VEX-encoded);
`strata_quant`'s x86 files get per-file `/arch:AVX2` / `/arch:AVX512` and define `__AVX512VNNI__` for MSVC already. So no code change.
Locally (AVX2 laptop): the AVX2 tier gives the scalar tier's bits. On the box:

```powershell
build\dsv41-bm\ds4_mx_tier_test.exe > runA-mx-tier.txt
```
Pass: every tier the CPU runs says "same as the scalar tier's bits", exit 0; note which tier is "picked" (expect avx512 / avx512vnni on a Xeon).
Known gap (not bit-identical, not changed): MSVC never defines `__AVXVNNI__`, so `strata_quant`'s AVX2 file never takes AVX-VNNI on an
Alder Lake-class CPU (irrelevant on a Xeon with AVX-512).

### BM-R20 / BM-R23 (decode)
```powershell
build\dsv41-bm\ds4_q10_cuda_test.exe --route > runA-route.txt
build\dsv41-bm\ds4_q10_cuda_test.exe --attn-lean --bench > runA-attn-lean.txt
```
Pass: `[PASS] BM-R23 ... byte for byte` and `[PASS] BM-R20 ... byte for byte`, exit 0. The bench lines give the kernel A/B
(`[BENCH BM-R20] T=1, 8192 selected ...`).

Model A/B (IQ2_XXS; ctx 4K and 32K):
```powershell
foreach ($p in "4k","32k") {
  foreach ($arm in "base","lean","route","both") {
    Remove-Item Env:DS4_* -ErrorAction SilentlyContinue; $env:DS4_NO_EOS="1"
    if ($arm -eq "lean" -or $arm -eq "both") { $env:DS4_ATTN_LEAN="1" }
    if ($arm -eq "route" -or $arm -eq "both") { $env:DS4_ROUTE_WARP="1" }
    build\dsv41-bm\strata-dsv41.exe --model $M --engram $E --ids "@bm\ids$p.txt" --n 128 --max-context 40960 > "runA-$p-$arm.ids" 2> "runA-$p-$arm.log"
  }
}
```
Pass: every arm's `.ids` identical to `base` (`fc.exe /b runA-4k-base.ids runA-4k-lean.ids`). Flip the default (both are bit-identical)
when the ids match and `decode: ... tok/s` is not lower (>= 1% faster, or the kernel bench clearly faster and tok/s flat).

Save to `docs/bench-results/2027-01-XX-v100-bigmodels-runA/`: `bm-host-tests.txt`, `runA-*.txt`, `runA-*.log`, `runA-*.ids`.

---

## Run B - SSD-bound expert reads

The flagship reads ~100 GB of experts from the SSD; to reproduce that with the IQ2_XXS build on 192 GB, cap the RAM store:
`--ssd-cache 40` (GB). Every arm: 4K prompt, 256 tokens, `DS4_STORE_LOG=32` (a line every 32 tokens: the first lines are the warm-up after
the prompt), `-v`. The end of stderr has the new `expert reads:` line (a token: VRAM / streamed / CPU lane = RAM tier + store hits + store
misses, SSD MB demand vs guesses, MB/s, the CPU lane's wait, per-drive MB/s), next to the existing `store:` and `lookahead:` lines.

```powershell
function RunB($name, $extra) {
  Remove-Item Env:DS4_* -ErrorAction SilentlyContinue
  $env:DS4_NO_EOS="1"; $env:DS4_STORE_LOG="32"; $env:DS4_STORE_DRIVE_STATS="1"
  foreach ($kv in $extra) { $k,$v = $kv -split "=",2; Set-Item "Env:$k" $v }
  build\dsv41-bm\strata-dsv41.exe --model $M --engram $E --ids "@bm\ids4k.txt" --n 256 --ssd-cache 40 -v > "runB-$name.ids" 2> "runB-$name.log"
}
RunB "base0"   @("DS4_STORE_DRIVE_STATS=0")        # the default, exactly (no DriveSet)
RunB "base"    @()                                 # + per-drive counters (must be within noise of base0)
RunB "thr4"    @("DS4_STORE_THREADS=4")
RunB "thr16"   @("DS4_STORE_THREADS=16")
RunB "thr32"   @("DS4_STORE_THREADS=32")
RunB "split2"  @("DS4_READ_SPLIT=2")               # each >= 2 MB matrix read as 2 / 4 overlapped reads (queue depth)
RunB "split4"  @("DS4_READ_SPLIT=4")
RunB "t16s4"   @("DS4_STORE_THREADS=16","DS4_READ_SPLIT=4")
RunB "ahead"   @("DS4_AHEAD=1")                    # the router's read-ahead of predicted experts (exists; off with the store by default)
RunB "warmst"  @("DS4_WARM_STORE=1")               # the after-prompt warm-up into the store, not the page cache
RunB "nowarm"  @("DS4_WARM_GB=0")                  # no after-prompt warm-up at all
RunB "prio"    @("DS4_IO_PRIO=1")                  # reader threads at high priority
RunB "lfu"     @("DS4_STORE_POLICY=1")
RunB "iostat"  @("DS4_IO_STATS=1")                 # queue wait / read / copy ms per job at exit
# BM-S4a: only with a second drive holding a copy of the model's GGUF shards (whole or some of them), e.g. E:\dsv41-iq2xxs
RunB "mirror"  @("DS4_STORE_MIRROR=E:\dsv41-iq2xxs")
RunB "mir-t16" @("DS4_STORE_MIRROR=E:\dsv41-iq2xxs","DS4_STORE_THREADS=16")
```
Also once with the store off, for scale: `--ssd-cache 0` (page cache only) as `runB-pcache`.

The mirror's start lines say which drive is which (`DS4_STORE_MIRROR: drive d1 = ... (5 of 5 files)`); a wrong copy is refused there.
Copy with `robocopy D:\models\dsv41-iq2xxs E:\dsv41-iq2xxs *IQ2_XXS* /J` (unbuffered).

Pass / decide:
- **Answers:** every arm's `.ids` identical to `base` (all of these only change where and when bytes are read). Any difference is a bug.
- **S4a mirror:** the `drives:` part shows both drives carrying reads; flip nothing (a path is needed), but record tok/s vs `base`
  (expect close to 2x the SSD-bound share with two similar drives).
- **Threads / split / prio / policy:** flip a default if the steady-state tok/s (the `tokens 128..256` lines and the `decode:` line) is
  >= 5% better in two repeats and the first interval is not worse.
- **Warm-up:** compare the `tokens 0..32` and `32..64` lines of `base`, `warmst`, `nowarm` (the 2.8 -> 8 tok/s start). Flip
  `DS4_WARM_STORE` on when its first 64 tokens are faster and the steady state is not worse.
- **ahead:** flip on with the store if tok/s improves (it was measured 4.5 vs 4.7 on another box, worse).

Save `runB-*.log`, `runB-*.ids` to `docs/bench-results/2027-01-XX-v100-bigmodels-runB/`, plus `diskspd` / CrystalDiskMark numbers for each drive
if at hand (the ceiling the `MB/s` figures compare against).

---

## Run C - prompt kernels

### Kernel parity and bench
```powershell
build\dsv41-bm\ds4_q10_cuda_test.exe > runC-cuda-test.txt          # everything, incl. SKIP/PASS lines for the new kernels
build\dsv41-bm\ds4_q10_cuda_test.exe --moe884 --bench > runC-moe884.txt
build\dsv41-bm\ds4_q10_cuda_test.exe --attn70 --bench > runC-attn70.txt
```
Pass:
- BM-V4b: `[PASS] BM-V4b mx_set_tc70 (DS4_MOE884) = mx_set_tc_kernel byte for byte`. It is exact by construction (same F16 operands, same
  `mma_sync` sequence); a failure means the hand-loaded fragment maps (run 7's `wmma-layout.txt`) do not hold here - keep it off and send the
  log. `[BENCH BM-V4b]` gives gate/up and down ms, mx_set_tc -> mx_set_tc70.
- BM-V4a: `[PASS] BM-V4a sparse_attn_wmma70 vs packed` at p0 4K / 16K / 32K (max error <= 5e-3 of max |out|, all finite) and the
  #11671 partial-tile line. `[BENCH BM-V4a]` gives packed -> wmma70 ms.

Registers (ptxas sm_70, local): mx_set_tc70<gate/up> 122 regs (old 94), <down> 80 (old 64), sparse_attn_wmma70 125 regs 26.5 KB smem,
sparse_attn_kernel<true,8,lean> 128 (old 98), route_kernel<warp> 48 (old 27); all 0 stack, 0 spills. (Occupancy: mx_set_tc70 down 3 blocks/SM
vs 4; the others unchanged.)

### Model A/B, 16K and 32K prompts (IQ2_XXS, and the official-precision model if available)
```powershell
foreach ($p in "16k","32k") {
  foreach ($arm in "base","moe","attn","both","split") {
    Remove-Item Env:DS4_* -ErrorAction SilentlyContinue; $env:DS4_NO_EOS="1"
    if ($arm -eq "moe"  -or $arm -eq "both") { $env:DS4_MOE884="1" }
    if ($arm -eq "attn" -or $arm -eq "both") { $env:DS4_ATTN_WMMA70="1" }
    if ($arm -eq "split") { $env:DS4_ATTN_SPLIT="1" }            # the split-KV decode attention on the V100 (no code change)
    build\dsv41-bm\strata-dsv41.exe --model $M --engram $E --ids "@bm\ids$p.txt" --n 64 --max-context 40960 -v > "runC-$p-$arm.ids" 2> "runC-$p-$arm.log"
  }
}
```
Read `prompt: N tokens in X ms (Y tok/s ...)` and `decode: ... tok/s` from each log.
Note: `DS4_MOE884` only changes MXFP4 experts (the official-precision model, the drafter); on IQ2_XXS its effect is the drafter's and
any MXFP4 layers only - the flagship run is the one that decides it.

Pass / decide:
- `moe`: ids identical to `base` (byte-identical kernel). Flip `DS4_MOE884` on when the prompt tok/s is better (>= 3%) on the MXFP4 model.
- `attn`: the kernel test passes; ids identical to `base` for the first 32 tokens at least (the sums are in another order, so a late
  divergence can happen; report the first differing position). Flip on when the prompt is >= 5% faster at 16K and 32K and the ids hold.
- `split`: decode tok/s vs `base` (ids may differ in late tokens: the merge order differs in the last place). Flip the sm_70 policy only if
  decode is >= 3% faster at 32K.

Save `runC-*.txt`, `runC-*.log`, `runC-*.ids` to `docs/bench-results/2027-01-XX-v100-bigmodels-runC/`.

---

## Notes per item

**BM-S4a** (`ds4_drives.hpp`, `ds4_pool.hpp`, `ds4_store.hpp`, `ds4_model.cu` init_drives): each path in `DS4_STORE_MIRROR` (`;` or `,`
separated) is a directory with copies under the same file names (partial copies fine) or, for a one-file model, the file. A copy must have
the primary's size and the same bytes in 5 sampled 4 KB blocks, else it is refused with a message. The RAM store's reads and the prompt
stream's (the flow path's) unbuffered reads go to the drive with the fewest bytes in flight holding the file, ties to the one that read the
least; a failed read on a copy is retried on the primary, then buffered. Windows opens copies with FILE_FLAG_NO_BUFFERING|RANDOM_ACCESS and no
mapping (the primary's mapped-file unbuffered reads take a slower path - the per-drive ms a read will show whether that matters).

**BM-S4b**: `expert reads:` line at the end of every CLI decode with the store on (or a DriveSet); `DS4_STORE_LOG=N` prints it every N
tokens; `DS4_STORE_DRIVE_STATS=1` makes the per-drive counters without a mirror. `DS4_WARM_STORE=1`: after a prompt of >= 512 tokens the
last rows' picks go into the store (behind the demand reads, not cancelled by the lookahead, bounded by the store less reserve+64 slots)
instead of the page cache - with the store the CPU lane reads unbuffered, so the default page-cache warm-up spends SSD bandwidth on bytes
the decode never reads. Read-ahead of the router's predicted experts already exists (`DS4_AHEAD=1` with the store); thread count
(`DS4_STORE_THREADS`, 8) and per-read queue depth (`DS4_READ_SPLIT`, 1) already exist - Run B sweeps them.

**BM-R22** (review): covered for MXFP4 by BM-V4b (the same kernel family, all expert sizes from 17 rows up).

**BM-R21** (review: m8n8k4 index scorer): not done - it needs a new prefill scorer plus a top-k overlap / KL harness on 16K prompts, too big
for this pass next to V4a/V4b; it is not bit-identical. The hy4 template (`indexer_hmma_legacy.cu`) fits; a follow-up item.
