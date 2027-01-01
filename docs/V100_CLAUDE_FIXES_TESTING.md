# Testing and profiling the Claude-Fixes branch on a V100

This guide checks branch `Claude-Fixes` on a real Tesla V100 and profiles the Ling32 expanded-MLA attention kernel. Nothing on the
branch has been compiled or run yet: it was written on a machine without a CUDA toolkit or a V100. Plan on about two hours plus
build time.

The run answers four questions:

1. Does the branch build for sm_70 without register spills?
2. Are the seven MLA kernel changes bit-identical to the base kernel?
3. Are the four engine changes (F3, F4, F5, F8) correct?
4. Is the MLA attention kernel limited by shared-memory bandwidth or by tensor-core dependency latency? The answer decides which
   fixes come next (section 12).

Sections 2-9 are the core run. Section 10 covers the engine fixes; section 11 lists what to send back.

> **Second run (after 2026-12-30):** the first V100 run found a shared-memory race in the sm_70 projection kernel. It was
> there before this branch, made every expanded-MLA result wrong, and made results differ from run to run. Commit C7 fixes
> it. Four phase 2 performance commits (C4a, E9a, E9b, C6) were added after it, so one run tests them all. For that run,
> follow **section 13**: it lists the new commits, the trees, which steps to repeat, and the pass criteria.
>
> **Third run:** run 2 cleared the race but showed a second pre-existing bug. The fork's "plane-scale compensation"
> (Q ×256, rope ×1/256, output ×256) made every expanded-MLA output wrong, on sm_80+ as well. C8 removes it. The same run also
> tests a new sm_70 attention kernel that fits two blocks per SM (`9882b1a`). See **section 14**.
>
> **Fourth run:** run 3 passed everything. E5b (`eafe3d2`) keeps part of Q in shared memory to cut the fragment
> kernel's DRAM traffic. It must be byte-identical to run 3's fragment kernel. See **section 15**.
>
> **Fifth run:** run 4 passed everything and was 16% faster. E17 (`42d5bb7`) adds an 8-warp shape of the fragment
> kernel with K prefetched through registers. It must be byte-identical to the 4-warp kernel. See **section 16**.
>
> **Sixth run:** run 5 was exact, but the 8-warp shape was 1-3% slower, so 4 warps is the default again. E18 and E19
> (`75c8f95`) change how Q and the O state are laid out in memory. Both must be byte-identical. See **section 17**.
>
> **Seventh run:** run 6 was exact and 17% faster. E20 (`16bddfd`) changes which Q k-steps live in shared memory, and the test
> gains a WMMA fragment-layout dump for the next batch. See **section 18**.
>
> **Eighth run:** with run 7's layout maps, E11 builds P in registers and E21 removes shared-memory bank conflicts
> (`2ebbdff`). See **section 19**.
>
> **Ninth run:** run 8 was exact and about 6% faster. E22, E23 and E24 (`a065614`) unpad and swizzle the K and Q
> tiles (one more Q k-step fits in shared memory), move K's global loads ahead of the end-of-tile barrier and batch the
> per-block copies. See **section 20**.
>
> **Tenth run:** run 9's E23 spilled, so the head ran without it. E25 (`1f8e439`) removes the per-element branches
> from the softmax, and E23b makes the early K load partial, swept over three builds. See **section 21**.
>
> **Eleventh run:** run 10 was exact and 6.5% faster. Run 11 is a sweep (`66c16f3`): the 8-warp shape with 8 Q
> k-steps in shared memory and an optional K prefetch, L2-only K/V loads (E26) and the 4-warp QK interleave (E27). The default
> 4-warp kernel is unchanged. See **section 22**.
>
> **Twelfth run:** run 11's 8-warp shape with the K prefetch won by 5.4%, so it is now the default for large chunks
> (`262d58c`; small chunks keep 4 warps). The run is a large sweep of ten builds: separate K/V regions (2 barriers per tile),
> partial QK unroll, read-only Q loads and more, plus shape-crossover and slab-size benches. See **section 23**.
>
> **Thirteenth run:** run 12's fastest line (no 8-warp QK interleave) is now the default, and the shape rule picks 8
> warps from half the SMs' worth of blocks (`9eb6f89`). Thirteen trees sweep dim-major V (E33), a prologue overlap (E35) and late
> K/V loads for the separate-region layout (E36). They also measure a base-2 softmax (E34) that moves bits on purpose and write a
> candidate golden file for it. See **section 24**.
>
> **Fourteenth run:** run 13's fastest byte-identical line (separate K/V regions with late V loads, 2.7% faster) is the
> 8-warp default. The main experiment is ping-pong warp groups (E37): no block barriers in the tile loop, so one group's softmax can
> overlap the other group's matrix work. Fourteen trees, with E34 checked against run 13's candidate golden file. See
> **section 25**.
>
> **Fifteenth run (final, done):** ping-pong (E37) was slower in every variant and is removed. The P build without
> self-shuffles (E38) is the default. One default build and the same build with the base-2 softmax get the full check, sanitizer,
> bench and profile pass, with no sweep. See **section 26**. Every criterion was met except the end-to-end model timing, which
> needs the Ling-3.2-Air `.strata` file. It will not be run on this box; the step stays for anyone who has the file.

## 1. What is on the branch

Base: `fox-v100` at `cec12b6`. One fix per commit, oldest first. IDs refer to the fix plan in the analysis document.

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `c20a0bc` | T0 | `ling32_mla_exp_test` runs on sm_70; `golden` / `check` byte-for-byte modes | test only |
| `9b56e50` | T1 | bench prints achieved tensor TFLOP/s | test only |
| `ca27bc9` | C0 | `__syncwarp()` after the P writes | identical |
| `aa1c38e` | C1 | Q rows padded to 200 halves; score staging column-major, stride 20; sm_70 shared memory 97,280 B | identical |
| `29ea6a0` | C2 | P fragments loaded once per tile | identical |
| `3af57b9` | E2 | O rescale skipped when no row max moved | identical |
| `fd61704` | E3 | mask-free score pass for fully visible tiles | identical |
| `2f507d8` | C5 | longest attention blocks dispatched first | identical |
| `b8c5d04` | B1 | Q values fp16 would round to Inf clamped to 65504 | identical for every finite result |
| `d179bb0` | F3 | batched GDN state commit under `STRATA_GDN_SPLIT=1` (upstream PR #12091) | identical |
| `fdf4726` | F4 | `STRATA_GU_NT512` on by default for compute capability 7.0 | identical |
| `bb4180c` | F5 | router kernels: no dynamic register index (no local-memory spill) | identical |
| `299c5ab` | F8 | `prompt_attn_v70_kernel` skips the padding row block when G <= 8 | identical |
| (later) | - | `bench-only` mode for profiling, and this guide | test / docs only |
| `8a67f75` | C7 | sm_70 projection kernel: `__syncthreads()` before the accumulator tiles overwrite the operand memory (race found by run 1) | **fixes wrong, nondeterministic K / V** |
| `c5c47cd` | C4a | sm_70 K tile: all global loads before the shared stores | identical |
| `dc1551f` | E9a | sm_70 P.V: four output tiles per pass (`-DL32_MLA_PV_TILES=2` builds the old loop) | identical |
| `2306468` | E9b | sm_70 separate lo*hi accumulator chains under `STRATA_L32_MLA_SPLITX=1` | identical unset; changes results set |
| `80ba6b2` | C6 | sm_70 projection: weight fragments once per k-step | identical |
| `413f7b4` | C8 | remove the fork's Q ×256 / rope ×1/256 / output ×256 (all architectures) | **fixes wrong output** (changes results by design) |
| `9882b1a` | E10 + C3 + E5 | new sm_70 kernel: scores and O in fragments, Q from global, 43 KB shared memory, two blocks per SM; probe-gated, `STRATA_L32_MLA_FRAG=0` / `-DL32_MLA_FRAG=0` fall back | ULP-level vs the staged kernel |
| `eafe3d2` | E5b | fragment kernel: V into the K region after QK; last 5 Q k-steps in shared memory (48,384 B, 2 blocks per SM); `-DL32_MLA_QSM=0..5` | identical to `9882b1a`'s fragment kernel |
| `42d5bb7` | E17 + C4 / E12 | fragment kernel, 8-warp shape (default): K / V tiles shared by 128 rows, 7 Q k-steps in shared memory (95,744 B, 1 block per SM), K through registers one tile ahead, QK MMAs interleaved; `STRATA_L32_MLA_WARPS70=4` runs the 4-warp kernel; `-DL32_MLA_QSM8=0..7`, `-DL32_MLA_KPREF8=0` | identical to the 4-warp fragment kernel |
| `75c8f95` | E18 + E19 | Q planes stored as contiguous 16 x 16 tiles; O state staged through shared memory at slab start and end; 4 warps default again (`STRATA_L32_MLA_WARPS70=8` opts in), K prefetch off by default | identical |
| `16bddfd` | E20 | Q tiles hold k-steps 0 .. 4 (were 7 .. 11), so QK starts with shared-memory MMAs; test `layout` mode dumps the WMMA fragment maps | identical |
| `2ebbdff` | E11 + E21 | P built in registers by shuffles, O token-major, V stride 144 (conflict-free); Q tile rows 8-15 rotated and loaded by hand; probe checks the matrix_a map; `-DL32_MLA_PREG=0` / `-DL32_MLA_QSWZ=0` fall back | identical expected (E11 swaps MMA operand roles: see section 19) |
| `a065614` | E22 + E23 + E24 | unpadded XOR-swizzled K and Q tiles, K fragments loaded by hand, 6 Q k-steps in shared memory (49,152 B); K(j + 1) loads issued before the end-of-tile barrier; per-block copies batched; probe checks the matrix_b map; `-DL32_MLA_KSWZ=0` / `-DL32_MLA_KEARLY=0` fall back | identical |
| `1f8e439` | E25 + E23b | branch-free online softmax (one warp-uniform mask branch per tile, unconditional `expf`); `-DL32_MLA_KEARLY=N` loads N of 6 K chunks early (default 0: E23 spilled in run 9) | identical |
| `66c16f3` | E26 + E27 + 8-warp kQSM 8 | sweep switches: `-DL32_MLA_KVCG=1` (K/V loads L2 only), `-DL32_MLA_ILV4=1` (4-warp QK interleave); the 8-warp shape keeps 8 Q k-steps in shared memory (unpadded, XOR over 8 chunks); 4-warp default unchanged | identical |
| `262d58c` | E28-E32 | 8 warps + K prefetch by default for large chunks (automatic shape); sweep switches `-DL32_MLA_KVSEP=1` (separate K/V regions, 2 barriers per tile), `-DL32_MLA_QKUNR=n`, `-DL32_MLA_QLDG=1`, `-DL32_MLA_ILV8=0`; test bench options `n=`, `ctx=`, `slabs=` | identical |
| `9eb6f89` | E32 default + E28 rule + E33-E36 | no 8-warp QK interleave by default; 8 warps from blocks >= half the SMs; sweep switches `-DL32_MLA_VT=1` (dim-major V, hand-loaded col_major V fragments), `-DL32_MLA_PROLOG=1` (prologue loads overlapped), `-DL32_MLA_KVLATE=1/2` (with E30), `-DL32_MLA_EXP2=1` (base-2 softmax); test `compare <file>` and `mma884` modes | identical; E34 changes results (ULP level) |
| `76a7332` | E35 8 warps only | the run 13 build list from a local compile check | identical |
| `a9d04e1` | E30 + E36 default, E37, E38 | separate K/V regions with V loads late by default on 8 warps; sweep switches `-DL32_MLA_PP=1/2` (ping-pong warp groups with named barriers), `-DL32_MLA_PPG=1` (even / odd groups), `-DL32_MLA_NOSELF=1` (no self-shuffles in the P build) | identical |
| `48f4dbc` | E38 default, E37 removed | the final build: P build without self-shuffles by default; the ping-pong switches and named barriers are gone | identical |

## 2. Requirements

- One Tesla V100 (SXM2 or PCIe, 16 or 32 GB) with nothing else running on it.
- Linux. The commands below are bash; adapt them on Windows.
- A CUDA 12.x toolkit (12.8 was used upstream; CUDA 13 cannot target Volta), a host compiler that toolkit accepts, CMake 3.24 or
  newer, and Python 3.
- From the toolkit: `compute-sanitizer`, `cuobjdump`, Nsight Systems (`nsys`) and Nsight Compute (`ncu`). If your `ncu` reports
  the V100 as unsupported, install an older Nsight Compute release that still supports Volta.
- Root, or the right to lock clocks and read GPU performance counters (`ncu` may need `sudo`, or the driver option
  `NVreg_RestrictProfilingToAdminUsers=0`).

## 3. Prepare two trees

The **base** tree has the original kernels with the branch's test harness, so both builds run the same test code. The **head**
tree is the branch tip.

```sh
git clone https://github.com/TerryDerrick/Strata_Fox_V100_AISlopBuild.git strata
cd strata
git switch Claude-Fixes
git worktree add ../strata-base 9b56e50                                                  # T1: kernels identical to cec12b6
git -C ../strata-base checkout Claude-Fixes -- engine/tests/ling32/ling32_mla_exp_test.cu   # the branch's newest test harness
mkdir -p results
```

All commands below run from `strata/` (the head tree). Results go into `results/`.

## 4. Lock the GPU

```sh
export CUDA_VISIBLE_DEVICES=0
sudo nvidia-smi -i 0 -pm 1
sudo nvidia-smi -i 0 -lgc 1530,1530          # V100-SXM2; on a V100-PCIe use 1380,1380
nvidia-smi -i 0 -q -d CLOCK,POWER,PERFORMANCE > results/gpu-state.txt
nvidia-smi -i 0 --query-gpu=name,memory.total,driver_version,power.limit,clocks.sm,clocks.mem --format=csv >> results/gpu-state.txt
```

During every timed run, the "Clocks Event Reasons" (older drivers: "Clocks Throttle Reasons") in
`nvidia-smi -q -d PERFORMANCE` should all be "Not Active". Reset the clocks when finished with `sudo nvidia-smi -i 0 -rgc`.

## 5. Build the MLA test in both trees

Ling32 is its own CMake project. Its default architecture is 86, so `-DLING32_CUDA_ARCH=70` is required. `-Xptxas -v` puts each
kernel's register and spill counts into the build log.

```sh
for t in ../strata-base .; do
  cmake -S $t/engine/src/ling32 -B $t/build-ling32 -DCMAKE_BUILD_TYPE=Release \
        -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_FLAGS="-Xptxas -v"
  cmake --build $t/build-ling32 --target ling32_mla_exp_test -j 2>&1 | tee $t/build-ling32.log
done
cp ../strata-base/build-ling32.log results/base-build.log
cp build-ling32.log results/head-build.log
```

Then record each kernel's registers, stack and local memory (`--list` reads the built library; no GPU needed):

```sh
python3 tools/check_cuda_spills.py --list $(find ../strata-base/build-ling32 -name 'libling32_gpu.a') \
  | grep -E 'mla_exp_(attn|proj|rope|final)' > results/base-resources.csv
python3 tools/check_cuda_spills.py --list $(find build-ling32 -name 'libling32_gpu.a') \
  | grep -E 'mla_exp_(attn|proj|rope|final)' > results/head-resources.csv
```

**Pass:** both builds succeed, and `mla_exp_attn_kernel<4>` on sm_70 shows STACK 0 and LOCAL 0 in the head build. Note its
register count in both. If the build fails, send the log; that is the most useful result there is at this stage.

If `ling32_mla_exp_test` is not directly in `build-ling32/`, find it with `find build-ling32 -name ling32_mla_exp_test` and use
that path below.

## 6. Exactness: golden output

The base build writes every parity case's output; the head build compares its own output byte for byte.

```sh
../strata-base/build-ling32/ling32_mla_exp_test golden results/base.bin | tee results/base-parity.txt
./build-ling32/ling32_mla_exp_test check results/base.bin           | tee results/head-check.txt
```

**Pass:** both end with `PASS (0 failures)`, and every `byte-identical to golden output` line in `head-check.txt` says `ok`. All
seven MLA commits are meant to be bit-identical on these inputs. B1 only changes values with |q * 256| >= 65520, which the test
data never reaches.

**If a check fails**, find the first failing commit:

```sh
for c in ca27bc9 aa1c38e 29ea6a0 3af57b9 fd61704 2f507d8 b8c5d04; do
  git worktree add ../strata-$c $c
  git -C ../strata-$c checkout Claude-Fixes -- engine/tests/ling32/ling32_mla_exp_test.cu
  cmake -S ../strata-$c/engine/src/ling32 -B ../strata-$c/build-ling32 -DCMAKE_BUILD_TYPE=Release \
        -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 > /dev/null
  cmake --build ../strata-$c/build-ling32 --target ling32_mla_exp_test -j > /dev/null
  echo "== $c"; ../strata-$c/build-ling32/ling32_mla_exp_test check results/base.bin | tail -n 3
done 2>&1 | tee results/bisect.txt
```

## 7. Races and memory errors

```sh
compute-sanitizer --tool racecheck --racecheck-report hazard ./build-ling32/ling32_mla_exp_test > results/head-racecheck.txt 2>&1
compute-sanitizer --tool synccheck ./build-ling32/ling32_mla_exp_test > results/head-synccheck.txt 2>&1
compute-sanitizer --tool memcheck  ./build-ling32/ling32_mla_exp_test > results/head-memcheck.txt 2>&1
```

**Pass:** `ERROR SUMMARY: 0 errors` in each file, and `RACECHECK SUMMARY: 0 hazards displayed`. Racecheck is slow on the
32-head cases; tens of minutes is normal. If anything is reported, run the same three commands on the base build for comparison.

## 8. Speed: the bench

`bench-only` times one 2,048-token chunk at 16,384 context (32 heads) with slabs of 1,024, 2,048 and 4,096 keys, and skips the
parity cases. Interleave the two builds, three rounds each:

```sh
for i in 1 2 3; do
  ../strata-base/build-ling32/ling32_mla_exp_test bench-only | tee -a results/base-bench.txt
  ./build-ling32/ling32_mla_exp_test bench-only              | tee -a results/head-bench.txt
done
```

Each line prints time in ms and achieved tensor TFLOP/s. The TFLOP/s figure counts 1,920 tensor FLOPs per (query, key, head) pair,
from the 3-product fp16 split over 192 score + 128 value MACs. A V100-SXM2 peaks at 125 TFLOP/s at 1,530 MHz.

## 9. Profiles

### 9.1 Nsight Systems: time per kernel

```sh
nsys profile -o results/base-nsys --stats=true ../strata-base/build-ling32/ling32_mla_exp_test bench-only > results/base-nsys-stats.txt
nsys profile -o results/head-nsys --stats=true ./build-ling32/ling32_mla_exp_test bench-only              > results/head-nsys-stats.txt
```

The CUDA GPU kernel summary in the stats shows how the time splits between `mla_exp_attn_kernel`, `mla_exp_proj_kernel`,
`mla_exp_rope_kernel` and `mla_exp_final_kernel`.

### 9.2 Nsight Compute: why the attention kernel takes that long

This profiles one interior slab launch. With `bench-only`, the first 16 attention launches are the slab-1,024 warm-up call;
skipping 4 lands on the slab starting at key 4,096, which every row of the chunk sees in full. `--clock-control none` keeps the
clocks locked in section 4 (by default `ncu` would set its own).

```sh
for side in base head; do
  bin=./build-ling32/ling32_mla_exp_test; [ $side = base ] && bin=../strata-base/build-ling32/ling32_mla_exp_test
  sudo -E ncu --kernel-name regex:mla_exp_attn_kernel --launch-skip 4 --launch-count 1 --clock-control none \
       --section SpeedOfLight --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
       --section MemoryWorkloadAnalysis_Tables --section SchedulerStats --section WarpStateStats \
       --section Occupancy --section LaunchStats --section InstructionStats --section SourceCounters \
       --import-source yes -o results/$side-attn $bin bench-only
  ncu --import results/$side-attn.ncu-rep --page raw     --csv > results/$side-attn-raw.csv
  ncu --import results/$side-attn.ncu-rep --page details --csv > results/$side-attn-details.csv
done
```

Then collect the specific counters the analysis needs into one small CSV per build:

```sh
M=gpu__time_duration.sum,\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,\
sm__inst_executed_pipe_tensor.sum,\
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_wait_per_warp_active.pct,\
smsp__warp_issue_stalled_not_selected_per_warp_active.pct,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,\
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
launch__shared_mem_per_block_dynamic,\
launch__occupancy_limit_shared_mem,\
launch__occupancy_limit_registers,\
lts__t_sector_hit_rate.pct,\
dram__throughput.avg.pct_of_peak_sustained_elapsed
sudo -E ncu --kernel-name regex:mla_exp_attn_kernel --launch-skip 4 --launch-count 1 --clock-control none --csv --metrics $M \
     ../strata-base/build-ling32/ling32_mla_exp_test bench-only > results/base-metrics.csv
sudo -E ncu --kernel-name regex:mla_exp_attn_kernel --launch-skip 4 --launch-count 1 --clock-control none --csv --metrics $M \
     ./build-ling32/ling32_mla_exp_test bench-only > results/head-metrics.csv
```

If `ncu` rejects a metric name, drop it and list what this version calls it with `ncu --query-metrics --chip gv100 | grep <part>`.
Note the replacement in the results README.

What each counter tells:

| Counter | Meaning |
| --- | --- |
| `gpu__time_duration.sum` | kernel time for one slab |
| `sm__pipe_tensor_cycles_active...pct` | how busy the tensor cores are |
| `sm__inst_executed_pipe_tensor.sum` | HMMA instructions; must be equal in base and head (no fix changes the math) |
| stall reasons (`short_scoreboard`, `mio_throttle`, `math_pipe_throttle`, `barrier`, `long_scoreboard`, ...) | what warps wait for |
| `l1tex__data_bank_conflicts_..._shared_op_ld/st` | shared-memory bank conflicts; C1 should cut these |
| `l1tex__data_pipe_lsu_wavefronts_..._shared_op_ld/st` | shared-memory traffic; C2 should cut loads by about 15% |
| `sm__warps_active...pct`, `launch__occupancy_limit_*` | achieved occupancy and what limits it |
| `lts__t_sector_hit_rate.pct`, `dram__throughput...` | L2 reuse of the K/V slab, HBM load |

Optionally, repeat 9.2 with `--kernel-name regex:mla_exp_proj_kernel` and output names `base-proj` / `head-proj`.

## 10. The engine fixes (F3, F4, F5, F8)

These live in the main engine, which builds separately from Ling32.

```sh
cmake -S engine -B build-engine -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON
cmake --build build-engine --target gdn_parity qsa_prompt_attn_parity -j 2>&1 | tee results/engine-build.log
```

**F3: batched GDN commit.**

```sh
ctest --test-dir build-engine -R '^gdn_parity' --output-on-failure | tee results/f3-gdn-parity.txt
```

Pass: `gdn_parity` and `gdn_parity_split` both pass, and the split run prints `gdn_commit_layers == per-layer commit ... bitwise`.
A `*** NOT LAUNCHED ***` line is a failure.

**F5: router spill fix.** Build the kernel library (any target that links `strata_kernels` builds it), then:

```sh
LIB=$(find build-engine -name 'libstrata_kernels.a' | head -n 1)
python3 tools/check_cuda_spills.py --list "$LIB" | grep -E 'route' > results/f5-router-spills.csv
python3 tools/check_cuda_spills.py "$LIB" > results/f5-spill-check.txt; echo "exit $?" >> results/f5-spill-check.txt
```

Pass: STACK 0 and LOCAL 0 on sm_70 for `route`, `route_multi`, `route_topk` and `route_prior_k`. Exit 0 from the full check. If
it reports that the router entries in `tools/cuda_spill_baseline.json` are no longer needed, note that.

**F8: padding row block skip.** This only acts on a G = 8 model, so it needs a q4_lite build. Check memory safety and parity
there, and on the default geometry (G = 12):

```sh
cmake -S engine -B build-q4 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4 --target qsa_prompt_attn_parity -j
P4=$(find build-q4 -name qsa_prompt_attn_parity -type f | head -n 1)
P12=$(find build-engine -name qsa_prompt_attn_parity -type f | head -n 1)
compute-sanitizer --tool memcheck "$P4" 4096 256 1 > results/f8-memcheck-g8.txt 2>&1
"$P4"  32768 2048 5 | tee results/f8-parity-g8.txt
"$P12" 32768 2048 5 | tee results/f8-parity-g12.txt
```

Pass: `ERROR SUMMARY: 0 errors`, and PASS on every format in both parity runs (exit code 0). For a strict check, build the same
target in `../strata-base` and compare: the printed errors should be identical to the last digit.

**F4: `STRATA_GU_NT512` default.** This needs a model run: Qwen4-35B-A3B with K-quant experts (for example UD-Q4_K_XL) on a
q4_lite engine. Use your usual launch command twice: once with `STRATA_GU_NT512=0` (the old default) and once without it. Compare
three prompts at temperature 0 (the outputs must be identical) and decode tok/s. Skip this if the model is not at hand.

## 11. What to send back

Put everything in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes/` on this branch (or zip the `results/` folder). Add a
`README.md` filled in from this template:

```markdown
# V100 results for Claude-Fixes

- GPU (model, VRAM, SXM2 / PCIe):
- Driver / CUDA toolkit / host compiler / Nsight Compute version:
- Clocks locked at (see gpu-state.txt):
- Head commit tested (git rev-parse --short HEAD):

## Build (section 5)
- Builds: base ok / failed, head ok / failed
- mla_exp_attn_kernel<4>, sm_70: base REG __ STACK __ LOCAL __ | head REG __ STACK __ LOCAL __

## Exactness (section 6)
- head-check.txt: PASS / FAIL (failing lines; bisect result if run)

## Sanitizers (section 7)
- racecheck: __ hazards | synccheck: __ errors | memcheck: __ errors

## Bench (section 8, median of 3)
| Slab | Base ms | Base TFLOP/s | Head ms | Head TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | | | | |
| 2048 | | | | |
| 4096 | | | | |

## Kernel time split (section 9.1, head)
- attn __ % | proj __ % | rope __ % | final __ %

## Nsight Compute, attention kernel, launch 5 (section 9.2)
| Counter | Base | Head |
| --- | ---: | ---: |
| time (us) | | |
| tensor pipe active % | | |
| HMMA instructions | | |
| stall: short scoreboard % | | |
| stall: MIO throttle % | | |
| stall: math pipe throttle % | | |
| stall: barrier % | | |
| stall: long scoreboard % | | |
| shared load bank conflicts | | |
| shared store bank conflicts | | |
| shared load wavefronts | | |
| shared store wavefronts | | |
| achieved occupancy % | | |
| registers / thread | | |
| dynamic shared memory / block | | |
| L2 hit rate % | | |

## Engine fixes (section 10)
- F3 gdn_parity / gdn_parity_split:
- F5 router STACK / LOCAL on sm_70, spill check exit code:
- F8 memcheck (G = 8), parity G = 8, parity G = 12:
- F4 (if run): outputs identical? decode tok/s with STRATA_GU_NT512=0 vs default:

## Anything unexpected
```

Files, all under `results/`: `gpu-state.txt`, `base-build.log`, `head-build.log`, `base-resources.csv`, `head-resources.csv`,
`base-parity.txt`, `head-check.txt`, `bisect.txt` (if run), the three sanitizer files, `base-bench.txt`, `head-bench.txt`,
`*-nsys-stats.txt`, `*-attn.ncu-rep`, `*-attn-raw.csv`, `*-attn-details.csv`, `*-metrics.csv`, `engine-build.log` and the `f3-` /
`f5-` / `f8-` files. The `.ncu-rep` and `.nsys-rep` files are the most useful; include them even if large.

## 12. How the results are used

The head build's profile decides the next phase of the fix plan:

| What the profile shows | Reading | Next |
| --- | --- | --- |
| Bench near 24 ms (about 80 TFLOP/s); MIO-throttle and short-scoreboard stalls lead; many shared-memory wavefronts per HMMA | shared-memory bound | phase 3 (accumulators out of shared memory) first |
| Bench near 90-100 ms (about 20 TFLOP/s); tensor pipe active below about 25%; MIO stalls not leading | dependency-latency bound | phase 2 (more independent accumulator chains), then the occupancy options in phase 4 |
| Large share of barrier or long-scoreboard stalls | exposed global loads | bring the K register prefetch (C4 + E12) forward |
| Head no faster than base, conflicts unchanged | C1 / C2 not taking effect | check the build used the head tree and `-DLING32_CUDA_ARCH=70` |

When finished, remove the extra trees with `git worktree remove ../strata-base` (and `../strata-<commit>` for any bisect trees),
and reset the clocks with `sudo nvidia-smi -i 0 -rgc`.

## 13. Second run: the C7 race fix plus the phase 2 batch

Run 2 tests everything after run 1 in one pass: the projection race fix (C7) and four performance commits chosen from run 1's
profile.

### What run 1 found

Results are in `docs/bench-results/2026-12-30-v100-claude-fixes/`. The speed results stand: head is about 19% faster than base
(89.5 to 72.5 ms at slab 4,096), shared-load bank conflicts fell 60%, and the HMMA count did not change. The correctness results
do not stand:

- Every expanded-vs-fp32 check failed on both trees, by about 1e3, with NaN on some cases.
- The base binary did not reproduce its own golden file.

Racecheck showed the cause. In `mla_exp_proj_kernel`'s sm_70 path, each warp stores its WMMA accumulators into a 4 KB tile that
overlaps `Ah` / `Al` / `Ws`, with no barrier after the k loop. A fast warp overwrote operands a slower warp was still loading
(WAR: `load_matrix_sync` at mma.hpp:91 / :103 vs `store_matrix_sync` at mma.hpp:474, shared offsets `0x10` and `0x6010`). K and V
came out wrong and different on each run, so the attention output and the bisect could not mean anything. The bug predates this
branch: base has it too.

The profile put the attention kernel in the dependency-latency row of section 12: tensor pipe 24% active, `wait` the leading
stall (22%), then MIO throttle (18%), long scoreboard 11%, short scoreboard down to 8%.

### What is new since run 1

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `8a67f75` | C7 | projection: `__syncthreads()` before the accumulator tiles overwrite the operands | **fixes wrong, nondeterministic K / V** |
| `c5c47cd` | C4a | attention: all K tile global loads issued before the shared stores (one global latency per tile, not six) | identical |
| `dc1551f` | E9a | attention P.V: four 16-dim output tiles per pass (8 accumulator chains, was 4) | identical |
| `2306468` | E9b | attention: separate lo*hi accumulator chains, only with `STRATA_L32_MLA_SPLITX=1` | identical when unset; changes results when set |
| `80ba6b2` | C6 | projection: weight fragments loaded once per k-step (2 loads, was 8) | identical |

E15 (software-pipelined QK loads) was left out: short-scoreboard stalls were already down to 8%, and it costs about 48 registers
on a kernel at 252.

**Register risk.** E9a adds about 32 registers in P.V, and the kernel was at 252 of 255. If the head build shows STACK or LOCAL
above 0 for `mla_exp_attn_kernel<4>`, also build with `-DL32_MLA_PV_TILES=2`, which builds the old two-tile loop exactly (see
"If the head build spills" below). The SPLITX kernel `mla_exp_attn_kernel<4, true>` needs 16-32 more registers again. A spill
there does not affect the default path, but report it.

### Trees

C7 is a correctness fix, so it goes into every tree that runs the kernels. The golden file must be made again from a base that
has C7.

| Tree | Contents | Used for |
| --- | --- | --- |
| `../strata-base` | T1 kernels (`9b56e50`) + C7 + the branch's test harness | golden file, base bench |
| `../strata-mid` (recommended) | run 1's head + C7 (`147b01f`) | bench only: separates the phase 2 gain from run 1's |
| `.` (head) | `Claude-Fixes` tip | everything |

```sh
git -C . pull                                                             # head now includes C7 and the phase 2 batch
git -C ../strata-base cherry-pick --no-commit 8a67f75                     # base = T1 kernels + C7 ...
git -C ../strata-base checkout Claude-Fixes -- engine/tests/ling32/ling32_mla_exp_test.cu   # ... + the newest test harness
git worktree add ../strata-mid 147b01f
git -C ../strata-mid checkout Claude-Fixes -- engine/tests/ling32/ling32_mla_exp_test.cu
```

Build all three as in section 5 (add `../strata-mid` to the loop), and record resources for base and head as before.

### Steps

| Step | Trees | Note |
| --- | --- | --- |
| 5. Build + resources | base, mid, head | check `mla_exp_attn_kernel<4>` and `<4, true>` STACK / LOCAL on head |
| 6. Golden / check | base, head | base determinism check first (below) |
| 6. Bisect | only if `check` on head fails | commit list and C7 rule below |
| 7. Sanitizers | head (base too if head reports anything) | racecheck must now show 0 hazards |
| 8. Bench | base, mid, head interleaved, median of 3 | loop below |
| SPLITX | head | parity and bench with `STRATA_L32_MLA_SPLITX=1` (below) |
| 9.1 Nsight Systems | head | the projection's share should fall (C6) |
| 9.2 Nsight Compute | head; head with SPLITX if time allows | base's profile from run 1 is still valid for the attention kernel |
| 10. Engine fixes | no | F3 / F5 / F8 passed in run 1; nothing they touch changed |

Base determinism check (new): the base tree must reproduce its own golden file before head is compared with it.

```sh
../strata-base/build-ling32/ling32_mla_exp_test golden results/base.bin | tee results/base-parity.txt
../strata-base/build-ling32/ling32_mla_exp_test check  results/base.bin | tee results/base-recheck.txt
./build-ling32/ling32_mla_exp_test              check  results/base.bin | tee results/head-check.txt
```

Bench (section 8, with the mid tree added):

```sh
for round in 1 2 3; do
  for t in ../strata-base ../strata-mid .; do
    echo "=== $t round $round"; $t/build-ling32/ling32_mla_exp_test bench-only
  done
done 2>&1 | tee results/bench-3way.txt
```

SPLITX (E9b). The flag is read once per process, so set it on the command line:

```sh
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test            | tee results/head-splitx-parity.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test bench-only | tee results/head-splitx-bench.txt
```

`head-splitx-parity.txt` is not compared with the golden file. What matters are the numbers in brackets on the
`expanded vs absorbed fp32 scalar` lines. Compare them with the same lines in `head-check.txt`: SPLITX should be the same or
smaller on every case.

Bisect, if `head-check.txt` has a byte-identical FAIL. The commits that must be identical, in order:
`ca27bc9 aa1c38e 29ea6a0 3af57b9 fd61704 2f507d8 b8c5d04` (before C7), then `c5c47cd dc1551f 2306468 80ba6b2` (after C7). Use the
section 6 loop over all eleven. For the seven **before** C7, add `git -C ../strata-$c cherry-pick --no-commit 8a67f75` after the
`worktree add`; the four after C7 already contain it.

If the head build spills, build a second head with the two-tile P.V loop and run the check and bench on it too:

```sh
cmake -S engine/src/ling32 -B build-ling32-pv2 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 \
      -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_PV_TILES=2"
cmake --build build-ling32-pv2 --target ling32_mla_exp_test -j 2>&1 | tee results/head-pv2-build.log
./build-ling32-pv2/ling32_mla_exp_test check results/base.bin | tee results/head-pv2-check.txt
./build-ling32-pv2/ling32_mla_exp_test bench-only            | tee results/head-pv2-bench.txt
```

### Pass criteria for run 2

1. `base-recheck.txt`: every `byte-identical to golden output` line says `ok`. If not, a race is still there: send the
   racecheck output for base.
2. `base-parity.txt` and `head-check.txt`: the `expanded vs absorbed fp32 scalar` lines pass (tolerance 2e-5 relative). If they
   fail by a **small** amount (about 1e-5 to 1e-3, no NaN), the race is gone and what is left is the precision of the Volta
   three-product split. Send the numbers; SPLITX is the first thing that may help.
3. `head-check.txt`: every byte-identical line says `ok`. This is the exactness gate for all eleven identical commits.
4. `head-racecheck.txt`: `RACECHECK SUMMARY: 0 hazards displayed`. Synccheck and memcheck: 0 errors.
5. Head build: STACK 0 and LOCAL 0 for `mla_exp_attn_kernel<4>`. The `<4, true>` line is reported, not gated.
6. Bench: head faster than mid. In the head profile, tensor pipe active should rise above run 1's 24%, and `wait` and
   long-scoreboard stalls should fall.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run2/`, using the same names as run 1 plus
`base-recheck.txt`, `bench-3way.txt`, `head-splitx-parity.txt`, `head-splitx-bench.txt`, and the `head-pv2-*` files if that
build was needed. Fill in the README template from section 11 for the steps that were repeated, and add one line each for:
mid bench ms, SPLITX bench ms, SPLITX max diffs vs default, and the `<4, true>` registers / STACK / LOCAL.

## 14. Third run: the plane-scale fix (C8) plus the fragment kernel

Run 3 tests two things in one pass: C8, which should finally make the expanded-MLA output correct, and a new sm_70 attention
kernel that fits two blocks per SM.

### What run 2 found

Results are in `docs/bench-results/2026-12-30-v100-claude-fixes-run2/`.

- **C7 worked:** racecheck shows 0 hazards, and base reproduces its own golden file byte for byte.
- **All eleven identical commits held:** head matched the base golden file on every case.
- **Speed:** head 70.0 ms vs mid 72.7 ms vs base 89.6 ms at slab 4,096. Long-scoreboard stalls halved (C4a); `wait` and
  MIO throttle still lead. Achieved occupancy is 6.25%: one 4-warp block per SM, limited by 97 KB of shared memory.
- **The fp32 check still failed by about 1e3 on every case, deterministically, at base and head, with or without SPLITX.**

That error comes from fork commit `9a8012e`. Its "plane-scale compensation" (Q ×256, rope ×1/256, output ×256) assumed the
K / V planes carry a 1/256 scale. They do not: the projection's `kUnscale` only undoes the ×256 of the fp16 weights, so the
planes hold true values (upstream `83cd95f` works at true scale throughout). On sm_70 the nope scores came out 256× too large,
so softmax collapsed onto one key, and every output was ×256. The rope and output changes are in kernels shared by **every
architecture**, and sm_80+ uses the expanded form by default for prefill chunks of 1,024+ tokens. So in this fork, Ling32
prefill on Ampere and newer has been wrong since that commit too.

### What is new since run 2

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `413f7b4` | C8 | remove the fork's Q ×256 / rope ×1/256 / output ×256 (all architectures) | **fixes wrong output**; changes results by design |
| `9882b1a` | E10 + C3 + E5 | new sm_70 kernel `mla_exp_attn70_kernel`, used by default (below) | ULP-level vs the staged kernel |

The new kernel:

- **E10:** reads the scores straight from the WMMA accumulators.
- **C3:** keeps O in fragments for the whole slab.
- **E5:** loads Q from global hi / lo planes made once per call.

That cuts shared memory from 97,280 to 43,264 B per block, so **two blocks (8 warps) fit on an SM**. It is only used when all
of these hold; otherwise the previous (staged) kernel runs unchanged:

1. it is compiled in (`-DL32_MLA_FRAG=0` leaves it out);
2. `STRATA_L32_MLA_FRAG` is not `0`;
3. a one-time device probe confirms the WMMA accumulator layout.

The program prints which kernel it uses, once, on stderr:
`ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 2 blocks / SM)` or a `staged kernel ...`
line with the reason. **Save that line**; it says which kernel every result below came from.

The new kernel computes each P and O element exactly as the staged one does, but each row sum is added in a different lane
grouping. So its output differs from the staged kernel's at ULP level, and the byte-identical gate applies to the staged kernel
(`STRATA_L32_MLA_FRAG=0`). On sm_70 the workspace grows by H × round64(N) × 192 × 4 B (about 50 MB for N = 2,048, H = 32).

### Trees

The golden file must be remade from a base with C7 **and** C8. Base predates B1, so C8 cannot be cherry-picked there; it comes
as a patch instead:

```sh
git -C . pull                                                              # head now includes C8 and the fragment kernel
git -C ../strata-base reset -q --hard 9b56e50                              # start base clean (drops run 2's C7 / harness edits)
git -C ../strata-base cherry-pick --no-commit 8a67f75                      # C7
git -C ../strata-base apply --ignore-whitespace ../strata/docs/patches/c8-pre-b1.patch   # C8 for trees before B1
git -C ../strata-base checkout Claude-Fixes -- engine/tests/ling32/ling32_mla_exp_test.cu
```

(Adjust `../strata/` to the head tree's directory name.) The mid tree is not needed for run 3.

**If the head build fails** in `mla_exp_attn70_kernel`, `mla_exp_probe70_kernel` or `mla_exp_qsplit_kernel`, send the log, then
rebuild head with `-DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_FRAG=0"` and run everything below except the fragment-kernel steps.
C8 can still be verified that way.

### Steps

| Step | Trees | Note |
| --- | --- | --- |
| 5. Build + resources | base, head | head adds `mla_exp_attn70_kernel<false>` / `<true>`: record REG / STACK / LOCAL |
| 6. Golden / recheck | base | as before |
| 6. Check, staged kernel | head with `STRATA_L32_MLA_FRAG=0` | byte-identical gate for all eleven identical commits + C8 |
| 6. Check, fragment kernel | head (default) | tolerance lines must pass; byte-identical lines are expected to FAIL (ULP-level) |
| SPLITX parity | head (default) | compare its bracket numbers with the fragment check's |
| 7. Sanitizers | head (default): racecheck, synccheck, memcheck | the new kernel reuses shared memory differently: racecheck is required |
| 8. Bench | base, head staged, head fragment, interleaved, median of 3 | loop below |
| 9.2 Nsight Compute | head (default) | kernel name changed: see below |
| sm_80+ check (optional) | any Ampere or newer GPU | confirms C8 repairs the default path there |

```sh
../strata-base/build-ling32/ling32_mla_exp_test golden results/base.bin                  | tee results/base-parity.txt
../strata-base/build-ling32/ling32_mla_exp_test check  results/base.bin                  | tee results/base-recheck.txt
STRATA_L32_MLA_FRAG=0 ./build-ling32/ling32_mla_exp_test check results/base.bin 2>&1    | tee results/head-staged-check.txt
./build-ling32/ling32_mla_exp_test check results/base.bin 2>&1                          | tee results/head-frag-check.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test 2>&1                         | tee results/head-frag-splitx-parity.txt
```

Bench:

```sh
for round in 1 2 3; do
  echo "=== base round $round";          ../strata-base/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head staged round $round";   STRATA_L32_MLA_FRAG=0 ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== head fragment round $round"; ./build-ling32/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run3.txt
```

Nsight Compute: the fragment kernel is `mla_exp_attn70_kernel`, so use `--kernel-name regex:mla_exp_attn70_kernel` in place of
`regex:mla_exp_attn_kernel` (same `--launch-skip 4 --launch-count 1`, sections and metrics as section 9.2). Also record
`launch__occupancy_limit_shared_mem`, `launch__occupancy_limit_registers` and `sm__warps_active.avg.pct_of_peak_sustained_active`.
The plan expects a shared-memory limit of 2 blocks and achieved occupancy near 12.5% (was 1 and 6.25%).

Optional sm_80+ check. If an Ampere or newer GPU is at hand, build the head tree there with its own architecture (for example
`-DLING32_CUDA_ARCH=86`) and run `ling32_mla_exp_test` with no arguments. On sm_80+ it also runs the absorbed exact tensor-core
comparison. Every line should say `ok`.

Bisect, only if `head-staged-check.txt` has a byte-identical FAIL. Every tree needs C7 and C8; run each with
`STRATA_L32_MLA_FRAG=0` (only relevant from `9882b1a` on):
- the six commits before B1 (`ca27bc9 aa1c38e 29ea6a0 3af57b9 fd61704 2f507d8`): cherry-pick `8a67f75`, then
  `git apply --ignore-whitespace` the patch above;
- `b8c5d04`: cherry-pick `8a67f75`, then `413f7b4`;
- `c5c47cd dc1551f 2306468 80ba6b2`: cherry-pick `413f7b4` only.

### Pass criteria for run 3

1. `base-recheck.txt` and `head-staged-check.txt`: every byte-identical line says `ok`.
2. `base-parity.txt`, `head-staged-check.txt` and `head-frag-check.txt`: the `expanded vs absorbed fp32 scalar` lines **pass**
   (2e-5 relative). The fragment kernel's numbers should be within a few ULP of the staged kernel's. If the staged kernel fails
   by a small amount (about 1e-5 to 1e-3), that is the Volta split's precision: send the numbers with the SPLITX ones. A failure
   of about 1e2 or more means something else is wrong: send everything.
3. stderr shows `fragment kernel (accumulator layout probe ok ...)`. If it says the probe FAILED, the layout map is wrong for
   this device: everything ran on the staged kernel, and the fragment-kernel results are void.
4. Head racecheck: 0 hazards. Synccheck and memcheck: 0 errors.
5. Build: STACK 0 and LOCAL 0 for `mla_exp_attn70_kernel<false>` (the `<true>` line is reported, not gated).
6. Bench: head fragment faster than head staged. In the profile: occupancy limit by shared memory 2, achieved occupancy above
   6.25%, tensor pipe active above run 2's 25%.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run3/`:

- build logs and resources;
- `base-parity.txt`, `base-recheck.txt`, `head-staged-check.txt`, `head-frag-check.txt`, `head-frag-splitx-parity.txt`;
- the three sanitizer files and `bench-run3.txt`;
- the head `.ncu-rep` with its metrics CSV;
- the sm_80+ output, if run.

Add a short README in the section 11 format, including the stderr kernel line.

## 15. Fourth run: part of Q back in shared memory (E5b)

### What run 3 found

Results are in `docs/bench-results/2026-12-30-v100-claude-fixes-run3/`. Everything passed:

- The fp32 errors are 1e-7 to 3e-6.
- The staged kernel's byte gate held.
- The layout probe passed, and the sanitizers were clean.

Bench at slab 4,096: base 89.7 ms, staged 69.9 ms, fragment kernel 66.4 ms. The fragment kernel reached 2 blocks per SM
(occupancy 12.4%), but its top stall became long scoreboard (23.7%), with DRAM at 47% of peak and the L2 hit rate down from 94%
to 72%. That is Q: every block re-reads its 48 KB of Q from global memory on every key tile, about 24 GB per bench prefill.

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `eafe3d2` | E5b | fragment kernel: V moves into the K region after QK, which frees 17 KB; the last 5 of Q's 12 k-steps stay in shared memory (48,384 B per block, still 2 blocks per SM) | **byte-identical to run 3's fragment kernel**; Q global traffic -42% |

`-DL32_MLA_QSM=0..5` sets how many Q k-steps stay in shared memory. 0 is for A/B timing: all of Q from global, with V still
moving into the K region.

### Trees

| Tree | Contents | Used for |
| --- | --- | --- |
| `../strata-run3` | `1e54cc6` (run 3's head) | golden file from run 3's fragment kernel; bench reference |
| `.` (head) | `Claude-Fixes` tip | everything |
| `build-ling32-qsm0` (optional) | head built with `-DL32_MLA_QSM=0` | splits the gain between the V move and the Q tiles |

```sh
git -C . pull
git worktree add ../strata-run3 1e54cc6
```

Build both as in section 5. For the optional A/B build, add `-DL32_MLA_QSM=0` to `CMAKE_CUDA_FLAGS` in a second build
directory of the head tree.

### Steps

```sh
../strata-run3/build-ling32/ling32_mla_exp_test golden results/frag3.bin 2>&1 | tee results/run3-frag-parity.txt
./build-ling32/ling32_mla_exp_test              check  results/frag3.bin 2>&1 | tee results/head-check.txt
STRATA_L32_MLA_FRAG=0 ./build-ling32/ling32_mla_exp_test 2>&1                 | tee results/head-staged-parity.txt
for round in 1 2 3; do
  echo "=== run3 round $round"; ../strata-run3/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round"; ./build-ling32/ling32_mla_exp_test bench-only
  # optional: echo "=== qsm0 round $round"; ./build-ling32-qsm0/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run4.txt
```

Then racecheck, synccheck and memcheck on head (section 7; the shared-memory layout changed, so racecheck is required), and one
Nsight Compute profile of head with `--kernel-name regex:mla_exp_attn70_kernel` (section 14's metric list).

### Pass criteria for run 4

1. Both `run3-frag-parity.txt` and `head-check.txt` start with the `fragment kernel (accumulator layout probe ok ...)` line.
2. `head-check.txt`: every line `ok`, including every byte-identical line. This change must not move a bit; any difference
   means a race or a layout mistake, so send racecheck output with it.
3. `head-staged-parity.txt`: the staged kernel still passes (this change does not touch it).
4. Racecheck 0 hazards, synccheck and memcheck 0 errors.
5. Build: `mla_exp_attn70_kernel<false>` STACK 0 / LOCAL 0; dynamic shared memory 48,384 B.
6. Bench: head faster than run 3's head. In the profile: occupancy limit by shared memory still 2 blocks; DRAM throughput and
   long-scoreboard stalls lower than run 3's 46.9% / 23.7%, and the L2 hit rate higher than 72%.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run4/`: the build logs and resources, the three text
results above, `bench-run4.txt`, the sanitizer files, and the head `.ncu-rep` with its metrics CSV. Add a short README in the
section 11 format.

## 16. Fifth run: the 8-warp fragment kernel (E17) with K prefetch

### What run 4 found

Results are in `docs/bench-results/2026-12-30-v100-claude-fixes-run4/`. Everything passed:

- E5b matched run 3's fragment kernel byte for byte.
- The staged kernel still passed, and the sanitizers were clean.
- `<false>` built with STACK 0 and 48,384 B of shared memory.

Bench at slab 4,096: run 3's fragment kernel 66.2 ms, E5b 55.8 ms (-16%), E5b with `QSM=0` 64.6 ms. So nearly all of the gain
came from the Q k-steps in shared memory, not from moving V. In the profile, DRAM dropped from 47% to 13% of peak and the L2 hit
rate rose from 72% to 89%. Long-scoreboard stalls fell from 23.7% to 16.5%, and the tensor pipe rose from 28.5% to 34.2% active.
The stalls are now spread evenly: long scoreboard 16.5%, wait 15.3%, short scoreboard 14.4%, MIO throttle 13.8%.

**One gap needs explaining.** In Nsight Compute, the profiled launch got only 2.3% faster (3,930 to 3,841 µs), against 16% in the
bench. Also, 16 launches of 3.84 ms add up to more than the whole 57.9 ms slab-1,024 bench. One explanation fits: in long runs
the GPU drops below its locked clock when it reaches the power limit. A clock lock does not override that limit. E5b's lower
DRAM traffic would draw less power. Run 5 measures this directly: per-kernel times from Nsight Systems during the real bench, and
an `nvidia-smi` log of clocks, power and throttle reasons.

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `42d5bb7` | E17 + C4 / E12 | fragment kernel, new 8-warp shape (default): one 128-row block per SM, 95,744 B of shared memory; K through registers one tile ahead; QK MMAs interleaved | **byte-identical to the 4-warp fragment kernel** (run 3 / run 4 golden) |

Why 8 warps:

- **K and V traffic halves.** Today each 4-warp block loads every K and V tile for its 64 rows, and the two blocks on an SM load
  the same tiles separately. One 8-warp block loads each tile once for 128 rows.
- **More of Q stays in shared memory.** The K tile it no longer duplicates frees room for 7 of Q's 12 k-steps instead of 5. Q
  reads from global memory per row fall from 7/12 to 5/12.
- **K can be prefetched.** Each thread's share of a tile load halves (V: 2 chunks per plane instead of 4; K: 3 instead of 6).
  That frees the registers to load K(j + 1) during P·V(j), as V already is (C4 + E12). The 4-warp kernel cannot do that without
  spilling.
- **QK MMAs interleave.** QK loads both key tiles' B fragments first and alternates the MMAs between accumulators, so no MMA
  waits on the one just before it. Each accumulator still receives the same MMAs in the same order.

The cost is one block per SM: all 8 warps meet at every `__syncthreads()`, where two 4-warp blocks could cover each other's
waits (barrier stalls were 2.1%). The bench decides whether the 8-warp shape stays the default.

Switches:

- `STRATA_L32_MLA_WARPS70=4` (run time) runs the 4-warp kernel. Its code is unchanged from run 4, so it is the reference.
- `-DL32_MLA_KPREF8=0` (build) turns off the K prefetch.
- `-DL32_MLA_QSM8=0..7` (build) sets how many Q k-steps the 8-warp shape keeps in shared memory.

On sm_70 the Q planes are now padded to a multiple of 128 rows; the workspace grows by at most 64 rows.

The stderr line names the shape:

- default: `fragment kernel (accumulator layout probe ok, 8 warps x 1 block / SM)`;
- with `STRATA_L32_MLA_WARPS70=4`: `fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM)`.

### Trees

Only the head tree is needed. Both references are in it: the 4-warp kernel (via the switch) and the run 3 / run 4 golden file,
committed as `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`. A second build directory is optional:

| Build | Flags | Used for |
| --- | --- | --- |
| `build-ling32` | as in section 5 | everything |
| `build-ling32-nokpref` (optional) | add `-DL32_MLA_KPREF8=0` to `CMAKE_CUDA_FLAGS` | separates the K prefetch gain from the 8-warp shape |

### Steps

Build and record resources as in section 5. New lines to record: `mla_exp_attn70_kernel<8, false>` and `<8, true>` REG / STACK /
LOCAL (the 4-warp lines are now `<4, false>` / `<4, true>`).

```sh
git -C . pull
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
STRATA_L32_MLA_WARPS70=4 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w4-check.txt
./build-ling32/ling32_mla_exp_test                          check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0    ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-staged-parity.txt
```

Sanitizers (section 7) on the default 8-warp kernel. Racecheck is required: the barrier pattern and the K stores changed.

Bench with a clock log. Start the log in a second terminal, run the bench, then stop the log (Ctrl+C):

```sh
nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv -lms 200 > results/smi-bench-run5.csv
```

```sh
for round in 1 2 3; do
  echo "=== w4 round $round"; STRATA_L32_MLA_WARPS70=4 ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== w8 round $round"; ./build-ling32/ling32_mla_exp_test bench-only
  # optional: echo "=== w8 nokpref round $round"; ./build-ling32-nokpref/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run5.txt
```

Nsight Systems (section 9.1), one run per shape. This gives the kernel times in a normal run, with no replay:

```sh
STRATA_L32_MLA_WARPS70=4 nsys profile -o results/w4-nsys --stats=true ./build-ling32/ling32_mla_exp_test bench-only > results/w4-nsys-stats.txt
nsys profile -o results/w8-nsys --stats=true ./build-ling32/ling32_mla_exp_test bench-only > results/w8-nsys-stats.txt
```

Nsight Compute: the run 4 metric script (`ncu-metrics-run4.ps1`) once per shape, saved as `w4-metrics.csv` and `w8-metrics.csv`
(set `STRATA_L32_MLA_WARPS70=4` for the first). Then one saved report of the 8-warp kernel with source-level stall sampling,
exported as text:

```sh
ncu --kernel-name regex:mla_exp_attn70_kernel --launch-skip 4 --launch-count 1 --clock-control none --section WarpStateStats --section SourceCounters --import-source yes -o results/w8 ./build-ling32/ling32_mla_exp_test bench-only
ncu --import results/w8.ncu-rep --page source --print-source sass --csv > results/w8-source.csv
```

If your `ncu` does not accept `--print-source`, send the `.ncu-rep` on its own.

### Pass criteria for run 5

1. The stderr lines name the right shape (above).
2. `head-w4-check.txt`: every line `ok`. The 4-warp kernel is unchanged.
3. `head-w8-check.txt`: every line `ok`, **including every byte-identical line**. A difference means a race or an indexing
   mistake in the 8-warp shape: send the racecheck output with it.
4. `head-staged-parity.txt`: passes (untouched).
5. 8-warp racecheck 0 hazards; synccheck and memcheck 0 errors.
6. Build: `<8, false>` and `<4, false>` STACK 0 / LOCAL 0. If `<8, false>` spills, rebuild with `-DL32_MLA_KPREF8=0`, report both
   resource lines, and run the rest on that build.
7. Bench: either result is useful. If the 8-warp shape is slower than the 4-warp one, the default flips back. In the 8-warp
   profile, compare barrier stalls, long scoreboard, DRAM throughput and L2 hit rate with the 4-warp profile.
8. Clock log: does `clocks.sm` stay at 1530 MHz through the bench, or drop with a power or thermal throttle reason? If it drops,
   say which shape was running.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run5/`:

- build logs and resources;
- the three check / parity files and the sanitizer files;
- `bench-run5.txt` and `smi-bench-run5.csv`;
- both `*-nsys-stats.txt` files;
- `w4-metrics.csv`, `w8-metrics.csv`, `w8.ncu-rep` and `w8-source.csv`.

Add a short README in the section 11 format, including both stderr kernel lines.

## 17. Sixth run: Q planes in tile order (E18) and O state through shared memory (E19)

### What run 5 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run5/`.

- **Exactness:** the 8-warp shape matched the run 3 / 4 golden byte for byte, and the sanitizers were clean.
- **Speed:** the 8-warp shape was 1-3% slower than the 4-warp kernel. DRAM traffic halved and short-scoreboard stalls fell, but
  barrier stalls doubled (2.1% to 4.3%). The default is back to 4 warps.
- **K prefetch spilled:** `<8, false>` built with STACK 8, so `-DL32_MLA_KPREF8` now defaults to 0.
- **Clocks:** the SM clock stayed at its 1455 MHz lock through every round, with no throttle reason. So the run 4 gap between
  Nsight Compute and the bench is not power or thermal throttling.
- **4-warp drift:** the 4-warp kernel benched at 57.8 ms (slab 4,096), against 55.8 ms in run 4. Its source logic and resource
  use (255 registers, STACK 0) are unchanged, and earlier sessions reproduced to within 0.3%. Run 6 includes run 4's tree as a
  control to find out whether that is session variance or a code-generation change.

The source-level stall sampling (`w8-source.csv`) showed where time goes. The two cheapest problems to fix:

- **Q loads from global memory:** about 13% of all stall samples were "lg throttle" on the Q fragment loads, and about 9% were
  MMAs waiting for them. With Q stored row by row, each fragment load made 16 L1 tag lookups (one 128 B line per row) for 256
  useful bytes.
- **O state at slab start and end:** about 4% of samples. The O^T fragment layout made every load and store a scattered 4 B access
  at half sector efficiency.

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `75c8f95` | E18 | Q hi / lo planes stored as 16 x 16 tiles (512 contiguous bytes each): a fragment load touches 4 lines, not 16 | **byte-identical** (same values, different order in memory) |
| `75c8f95` | E19 | each warp stages its 16 O rows through shared memory at slab start and end, so global O traffic is whole rows of float4 | **byte-identical** |
| `75c8f95` | - | `STRATA_L32_MLA_WARPS70` defaults to 4 (`=8` opts in); `-DL32_MLA_KPREF8` defaults to 0 | - |

Both changes apply to both shapes. Shared memory is unchanged: 48,384 B for 4 warps, 95,744 B for 8.

The stderr line is back to `fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM)` by default.

### Trees

| Tree | Contents | Used for |
| --- | --- | --- |
| `.` (head) | `Claude-Fixes` tip | everything |
| `../strata-run4` | `4095de4` (run 4's head) | bench control: the 4-warp kernel as run 4 built it |
| `../strata-run5` (optional) | `f128998` (run 5's head) | with `STRATA_L32_MLA_WARPS70=4`, separates session drift from code generation |

```sh
git -C . pull
git worktree add ../strata-run4 4095de4
git worktree add ../strata-run5 f128998     # optional
```

Build each as in section 5. If you build the optional run 5 tree, also save
`cuobjdump -sass` of `mla_exp_attn70_kernel` from the run 4 and run 5 builds (`run4-attn70.sass`, `run5-attn70.sass`). A diff of
those two shows whether templating changed the 4-warp code.

### Steps

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
./build-ling32/ling32_mla_exp_test                          check $G 2>&1 | tee results/head-w4-check.txt
STRATA_L32_MLA_WARPS70=8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0    ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-staged-parity.txt
```

Sanitizers (section 7) on the default 4-warp kernel. Racecheck is required: E19 reuses region A and the Q tiles for O at both ends
of a slab.

```sh
for round in 1 2 3; do
  echo "=== run4 round $round"; ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round"; ./build-ling32/ling32_mla_exp_test bench-only
  # optional: echo "=== run5-w4 round $round"; STRATA_L32_MLA_WARPS70=4 ../strata-run5/build-ling32/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run6.txt
```

Nsight Compute on head (default 4 warps): the run 5 metric script as `head-metrics.csv`, plus the source-level report and export
from section 16 (`head.ncu-rep`, `head-source.csv`).

### Pass criteria for run 6

1. `head-w4-check.txt` and `head-w8-check.txt`: every line `ok`, **including every byte-identical line**. A difference means a
   layout mistake in E18 or E19: send the racecheck output with it.
2. `head-staged-parity.txt`: passes (untouched).
3. Racecheck 0 hazards; synccheck and memcheck 0 errors.
4. Build: `<4, false>` STACK 0 / LOCAL 0; shared memory 48,384 B.
5. Bench: head faster than the run 4 tree at every slab.
6. Profile: lower "lg throttle" (`stall_lg`) in the source export, and lower long-scoreboard stalls than run 5's 4-warp 16.9%.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run6/`:

- build logs and resources (head, run 4 tree, and the run 5 tree if built);
- the three check / parity files and the sanitizer files;
- `bench-run6.txt`;
- `head-metrics.csv`, `head.ncu-rep` and `head-source.csv`;
- the two `.sass` files, if made.

Add a short README in the section 11 format, including the stderr kernel line.

## 18. Seventh run: first Q k-steps in shared memory (E20) and the WMMA layout dump

### What run 6 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run6/`. Everything passed:

- E18 and E19 matched the golden file byte for byte, on both shapes.
- The sanitizers were clean.
- `<4, false>` built with STACK 0.

Bench at slab 4,096: head 47.7 ms, against 57.8 ms for both control trees (**-17%**). Against the original base (89.7 ms) the
expanded prefill now takes 53% of the time, a 1.88x speed-up. In the profile:

- the global-load throttle on the Q loads fell from 15.3% to 0.8% of stall samples;
- the tensor pipe rose from 33.8% to 42.2% active;
- DRAM traffic fell to 9.9% of peak.

The SASS diff settled the run 5 drift. The run 4 and run 5 builds of the 4-warp kernel are the same 4,096 instructions, and both
trees bench at 57.8 ms today. So run 4's 55.8 ms was session variance, about 3.5% between days. Compare results only within one
session.

The source-level profile now shows:

- **Waits are the top stall (19%):** MMA dependency chains, now that global traffic is mostly gone.
- **QK's first MMAs still wait on Q:** about 6.5% of samples. They read k-steps 0 and up from global memory, and the compiler
  hoists those loads to the top of the loop, right before their MMAs.
- **The loop-top K load is exposed:** about 4.4%. The 4-warp kernel has no registers left to prefetch K.
- **P·V is about 26% of samples:** V fragment loads are mio-bound with 2-way bank conflicts. The P stores and loads go through
  shared memory too.
- **Instruction-cache misses (`no_inst`): 5.7%,** spread over the whole kernel (about 4,200 instructions, fully unrolled).

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `16bddfd` | E20 | the Q tiles hold k-steps 0 .. 4 instead of 7 .. 11, so QK starts with shared-memory MMAs while the global Q loads land | **byte-identical** (each accumulator still sums k-steps 0 .. 11 in order) |
| `16bddfd` | - | `ling32_mla_exp_test layout` prints this device's WMMA fragment maps | test only |

The layout dump is the groundwork for the next batch. P·V and the shared-memory bank conflicts can only be fixed by building
fragments by hand. That means P made in registers from the scores (E11), and K / V loaded from swizzled tiles. Both need to know
which matrix element each lane holds in each operand fragment. NVIDIA does not document that for sm_70, and a wrong guess would
waste a run.

### Trees

| Tree | Contents | Used for |
| --- | --- | --- |
| `.` (head) | `Claude-Fixes` tip | everything |
| `../strata-run4`, moved to `d0bdf96` | run 6's head | bench control (same session) |

```sh
git -C . pull
git -C ../strata-run4 checkout -q d0bdf96     # reuse run 6's control worktree as run 6's head
```

Rebuild both as in section 5.

### Steps

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
./build-ling32/ling32_mla_exp_test layout                               > results/wmma-layout.txt
./build-ling32/ling32_mla_exp_test                          check $G 2>&1 | tee results/head-w4-check.txt
STRATA_L32_MLA_WARPS70=8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0    ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-staged-parity.txt
for round in 1 2 3; do
  echo "=== run6 round $round"; ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round"; ./build-ling32/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run7.txt
```

Then:

- racecheck, synccheck and memcheck on head (section 7). Racecheck is required: the Q tiles now hold different k-steps;
- Nsight Compute on head: the run 6 metric script as `head-metrics.csv`, plus the source-level report and export (`head.ncu-rep`,
  `head-source.csv`), as in section 16.

### Pass criteria for run 7

1. `head-w4-check.txt` and `head-w8-check.txt`: every line `ok`, including every byte-identical line.
2. `head-staged-parity.txt` passes.
3. Racecheck 0 hazards; synccheck and memcheck 0 errors.
4. Build: `<4, false>` STACK 0 / LOCAL 0, 48,384 B.
5. Bench: head faster than run 6's head at every slab (expected a few percent).
6. Source export: fewer long-scoreboard samples on QK's first MMAs than run 6.
7. `wmma-layout.txt`: five tables (matrix_a row / col major, matrix_b row / col major, accumulator), 32 lanes each. The
   accumulator table must match the probe's map; if it does not, say so.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run7/`:

- build logs and resources;
- `wmma-layout.txt`;
- the three check / parity files and the sanitizer files;
- `bench-run7.txt`;
- `head-metrics.csv`, `head.ncu-rep` and `head-source.csv`.

Add a short README in the section 11 format.

## 19. Eighth run: P in registers (E11) and conflict-free shared-memory loads (E21)

### What run 7 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run7/`.

- **Exactness:** E20 matched the golden file byte for byte, and the sanitizers were clean.
- **Speed:** 47.1 ms against run 6's 47.7 ms at slab 4,096 (about 1.2% faster). Long-scoreboard stalls fell from 15.3% to 10.6%
  of samples. The tensor pipe was 43.4% active.
- **Top costs now:** MMA dependency waits (19%), and MIO throttle plus short scoreboard (about 26%, mostly P·V's shared-memory
  traffic).
- **Layout dump:** the accumulator table matched the probe's map, and the four operand tables were regular. The key facts:
  - **matrix_a row_major:** lane `l` holds all 16 columns of row `(l & 3) + 8 ((l >> 2) & 1) + 4 ((l >> 4) & 1)`, and lanes `l`
    and `l ^ 8` hold the same row. These are exactly the accumulator's rows.
  - **matrix_b row_major:** lane `l` holds rows (k) `(l & 3) + 4 g` and columns (n) `8 ((l >> 3) & 1) + 4 ((l >> 4) & 1) + 0..3`,
    and lanes `l` and `l ^ 4` hold the same data.

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `2ebbdff` | E11 | P built in registers from the scores (16 shuffles per 16-key block) as a matrix_a fragment; O = P V kept token-major, so the O rescale is lane-local; P no longer goes through shared memory, which frees room for a conflict-free 144-half V stride | byte-identical expected, but see below |
| `2ebbdff` | E21 | Q tile rows 8-15 rotated by 4 chunks of 16 B and loaded by hand, removing the 2-way bank conflicts on the shared-memory Q loads | byte-identical |
| `2ebbdff` | - | the probe also checks the matrix_a map, falling back to the staged kernel if it fails | - |

Switches, to isolate either change:

- `-DL32_MLA_PREG=0` builds the previous P path (through shared memory, O^T).
- `-DL32_MLA_QSWZ=0` restores plain Q tile rows and `load_matrix_sync`.

**About exactness.** E21 moves data only. E11 computes every output element from the same products in the same order (Ph·Vh,
then Pl·Vh and Ph·Vl). But it swaps the MMA operand roles: P is now the A operand instead of the B operand. I expect the tensor core
to sum identically either way, but that is not guaranteed. If the byte-identical lines fail while every tolerance line passes:

1. rebuild with `-DL32_MLA_PREG=0` and check again;
2. if that build is byte-identical, the operand swap is the only difference, at ULP level. In that case the golden file gets
   re-baselined from the E11 build, as it was in run 3.

A failure of more than a few ULP means a shuffle or placement mistake. Send the check output.

### Trees

| Tree | Contents | Used for |
| --- | --- | --- |
| `.` (head) | `Claude-Fixes` tip | everything |
| `../strata-run4`, moved to `16bddfd` | run 7's head | bench control (same session) |
| `build-ling32-noreg` (only if needed) | head with `-DL32_MLA_PREG=0` | exactness fallback above |

```sh
git -C . pull
git -C ../strata-run4 checkout -q 16bddfd
```

### Steps

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
./build-ling32/ling32_mla_exp_test                          check $G 2>&1 | tee results/head-w4-check.txt
STRATA_L32_MLA_WARPS70=8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0    ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1  ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-splitx-parity.txt
for round in 1 2 3; do
  echo "=== run7 round $round"; ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round"; ./build-ling32/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run8.txt
```

Then:

- racecheck, synccheck and memcheck on head (section 7). Racecheck is required: region A's use during P·V changed;
- Nsight Compute on head: the metric script as `head-metrics.csv`, plus `head.ncu-rep` and `head-source.csv`.

### Pass criteria for run 8

1. stderr shows `fragment kernel (accumulator layout probe ok ...)`. If the probe now fails, the matrix_a map check failed: send
   `wmma-layout.txt` again from this build (`ling32_mla_exp_test layout`).
2. `head-w4-check.txt` and `head-w8-check.txt`: every tolerance line `ok`. Byte-identical lines: see "About exactness" above.
3. `head-staged-parity.txt` passes. `head-splitx-parity.txt`: tolerance lines pass.
4. Racecheck 0 hazards; synccheck and memcheck 0 errors.
5. Build: `<4, false>` STACK 0 / LOCAL 0, 48,384 B.
6. Bench: head faster than run 7's head at every slab.
7. Profile: fewer shared-load bank conflicts and less MIO throttle than run 7 (13.7%).

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run8/`:

- build logs and resources;
- the four check / parity files and the sanitizer files;
- `bench-run8.txt`;
- `head-metrics.csv`, `head.ncu-rep` and `head-source.csv`;
- the `-DL32_MLA_PREG=0` check, if it was needed.

Add a short README in the section 11 format.

## 20. Ninth run: unpadded swizzled tiles (E22), K loads over the barrier (E23), per-block copies (E24)

### What run 8 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run8/`.

- **Exactness:** E11 + E21 matched the golden file byte for byte (the MMA operand swap moved no bits). Sanitizers clean.
- **Speed:** 44.53 ms against run 7's 47.14 ms at slab 4,096 (about 5.5% faster; about 2.0x over the original base). Shared-load
  bank conflicts fell 14x and MIO throttle fell from 13.7% to 5.6%. The tensor pipe was 46.8% active.
- **Source-level profile (launch 5, slab 1,024):**
  - 13.4% of stall samples sit between the first two barriers, with no MMAs: the K stores at the top of each key tile wait on
    their own global loads (about 4.3%, plus 1.6% load-queue throttle). There is nothing to overlap them with.
  - The per-block copies (Q tiles about 2.9%, O state about 1.2%) also wait on their loads. These shrink at larger slabs.
  - QK MMAs waiting on the global Q k-steps: about 5%.
  - The only shared loads that still conflict are 6 of E21's Q-tile loads (2-way). The rotation by 4 chunks wraps around the
    11-chunk row for chunks 7-9 (k-steps 3 and 4), which puts rows r and r + 8 back in one bank group. That accounts for exactly
    those 6 instructions (3 chunk positions x 2 planes).

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `a065614` | E22 | K tile rows unpadded (384 B) with an XOR swizzle and QK's K fragments loaded by hand. Q tile rows unpadded with an XOR swizzle that has no wrap-around. With E11's corr table gone, the 4-warp block fits a sixth Q k-step in shared memory: 49,152 B, exactly half an SM | byte-identical |
| `a065614` | E23 | K(j + 1)'s global loads issued right after the last P·V(j) MMAs, before the closing barrier, and stored at the top of the next tile; K(0) loaded with V(0) before the loop | byte-identical |
| `a065614` | E24 | the per-block Q tile copy and O state loads have all their loads in flight before the stores | byte-identical |
| `a065614` | - | the probe also checks the matrix_b col_major map (E22 loads K fragments by hand); the stderr line now prints the blocks per SM the runtime grants and the shared-memory size | - |

Switches, to isolate a change:

- `-DL32_MLA_KSWZ=0` restores padded K rows, `load_matrix_sync` for K, and kQSM 5 with E21's rotated Q rows.
- `-DL32_MLA_KEARLY=0` loads K at the top of each tile, as in runs 2-8.
- `-DL32_MLA_QSM=5` keeps E22's K layout but stores only 5 Q k-steps (47,104 B).

**Register risk.** E23 holds K(j + 1) in 48 registers per thread across the end of each tile. `<4, false>` was at 255 registers
in run 8 with no spill. If the build log now shows STACK above 0 for `<4, false>`, E23 is the cause: use the
`build-ling32-kearly0` build below as the head for the remaining steps, and say so in the README.

**Occupancy risk.** 49,152 B per block leaves exactly 2 blocks on a 96 KB SM only if the runtime reserves nothing per block.
Volta reserves nothing, so I expect 2. The stderr line now shows the real number. If it says `x 1 block / SM`, stop and rebuild head
with `-DL32_MLA_QSM=5`, then use that build as the head.

### Trees

| Tree | Contents | Used for |
| --- | --- | --- |
| `.` (head) | `Claude-Fixes` tip | everything |
| `../strata-run4`, moved to `2ebbdff` | run 8's head | bench control (same session) |
| `build-ling32-kearly0` | head with `-DL32_MLA_KEARLY=0` added to `CMAKE_CUDA_FLAGS` | separates E23's gain from E22's (and the fallback if E23 spills) |

```sh
git -C . pull
git -C ../strata-run4 checkout -q 2ebbdff
```

Build head and the control as in section 5. Build the third tree into its own directory:

```sh
cmake -S engine/src/ling32 -B build-ling32-kearly0 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 \
      -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_KEARLY=0"
cmake --build build-ling32-kearly0 --target ling32_mla_exp_test -j 2>&1 | tee results/kearly0-build.log
```

### Steps

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
./build-ling32/ling32_mla_exp_test                          check $G 2>&1 | tee results/head-w4-check.txt
STRATA_L32_MLA_WARPS70=8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
./build-ling32-kearly0/ling32_mla_exp_test                  check $G 2>&1 | tee results/kearly0-check.txt
STRATA_L32_MLA_FRAG=0    ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1  ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-splitx-parity.txt
for round in 1 2 3; do
  echo "=== run8 round $round";    ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== kearly0 round $round"; ./build-ling32-kearly0/ling32_mla_exp_test bench-only
  echo "=== head round $round";    ./build-ling32/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run9.txt
```

Then:

- racecheck, synccheck and memcheck on head (section 7). Racecheck is required: K(j + 1) now reaches shared memory from
  registers loaded before the barrier, and the K and Q tile layouts changed;
- Nsight Compute on head: the metric script as `head-metrics.csv`, plus `head.ncu-rep` and `head-source.csv`.

### Pass criteria for run 9

1. stderr shows `fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM, 49152 B shared)`. If the probe fails, the
   new matrix_b check failed: send `wmma-layout.txt` from this build (`ling32_mla_exp_test layout`).
2. `head-w4-check.txt`, `head-w8-check.txt` and `kearly0-check.txt`: every line `ok`, including the byte-identical lines. Any byte
   difference here is a bug, not rounding.
3. `head-staged-parity.txt` passes. `head-splitx-parity.txt`: tolerance lines pass.
4. Racecheck 0 hazards; synccheck and memcheck 0 errors.
5. Build: `<4, false>` STACK 0 / LOCAL 0 at 49,152 B. `<4, true>` (SPLITX) spilled 80 bytes in run 8 and may spill more: report it, but
   it does not fail the run.
6. Bench: head faster than run 8's head at every slab. The kearly0 column shows E22 + E24 alone.
7. Profile: no shared-load bank conflicts on the Q-tile or K loads; fewer long-scoreboard samples on the K stores at the top of
   the tile; fewer HMMAs waiting on global Q (one k-step fewer from global memory).

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run9/`:

- build logs and resources for head, kearly0 and the control;
- the check, parity and sanitizer files;
- `bench-run9.txt`;
- `head-metrics.csv`, `head.ncu-rep` and `head-source.csv`.

Add a short README in the section 11 format.

## 21. Tenth run: branch-free softmax (E25) and a sweep of partial early K loads (E23b)

### What run 9 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run9/`.

- **E23 spilled.** With all of K(j + 1) held in registers, `<4, false>` went to STACK 136 and ran about 35% slower. The
  `-DL32_MLA_KEARLY=0` build became the head, as section 20 planned.
- **E22 + E24 (the head):** byte-identical, sanitizers clean, 2 blocks per SM at 49,152 B. Shared-load bank conflicts fell from
  3.5 million to 0.4 million, and long-scoreboard stalls fell from 13.3% to 9.6%. Speed: 1.4% faster at slab 1,024, level at 2,048,
  0.4% slower at 4,096 (within session noise).
- **Why the stall reduction didn't show up as speed.** The per-instruction export shows that the online softmax compiles into a
  real branch around every score element's `expf`. Run 9's compiler also branched per element on the causal mask. The branch
  instructions (BSSY, BSYNC, BMOV, BRA and the FSETP feeding them) held about 7% of stall samples, plus 2.3% branch-resolving. The
  loop-top K stores still wait on their own loads (the top instruction, 3.95%).

### What is new

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `1f8e439` | E25 | softmax without per-element branches: the causal mask is one warp-uniform branch per tile around a select loop, and `expf` runs unconditionally (`expf(-inf)` is +0, which is what the guarded form stored) | byte-identical |
| `1f8e439` | E23b | `-DL32_MLA_KEARLY=N` loads only the first N of each thread's 6 K chunks per plane early (8 registers each); the rest load at the top of the tile as before. **Default 0**, which is run 9's head | byte-identical at every N |

### Builds

| Build directory | Flags added to `CMAKE_CUDA_FLAGS` | Used for |
| --- | --- | --- |
| `build-ling32` (head) | none | E25 alone on top of run 9's head |
| `build-ling32-kearly2` | `-DL32_MLA_KEARLY=2` | 2 chunks early (16 registers) |
| `build-ling32-kearly3` | `-DL32_MLA_KEARLY=3` | 3 chunks early (24 registers) |
| `build-ling32-kearly6pv2` | `-DL32_MLA_KEARLY=6 -DL32_MLA_PV_TILES=2` | all of K early, with half as many P·V accumulators live in the last pass |
| `../strata-run4/build-ling32` at `a065614` | `-DL32_MLA_KEARLY=0` | control: run 9's head, same session |

```sh
git -C . pull
git -C ../strata-run4 checkout -q a065614
cmake -S ../strata-run4/engine/src/ling32 -B ../strata-run4/build-ling32 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON \
      -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_KEARLY=0"
cmake --build ../strata-run4/build-ling32 --target ling32_mla_exp_test -j 2>&1 | tee results/run9-build.log
```

Build head as in section 5. Build each sweep tree the same way as the control above, into its own directory, with its flags, and
tee each log to `results/<name>-build.log`.

**Spill gate.** Read the `<4, false>` line in each sweep build log. **Leave out of every later step any sweep build where
`<4, false>` shows STACK above 0**, and list them in the README. If all three spill, run the steps below with head and the
control only.

### Steps

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
./build-ling32/ling32_mla_exp_test                          check $G 2>&1 | tee results/head-w4-check.txt
STRATA_L32_MLA_WARPS70=8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0    ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1  ./build-ling32/ling32_mla_exp_test           2>&1 | tee results/head-splitx-parity.txt
# each sweep build that passed the spill gate (NAME = kearly2, kearly3, kearly6pv2):
./build-ling32-NAME/ling32_mla_exp_test check $G 2>&1 | tee results/NAME-check.txt
for round in 1 2 3; do
  echo "=== run9 round $round"; ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round"; ./build-ling32/ling32_mla_exp_test bench-only
  # one line per sweep build that passed the spill gate:
  echo "=== NAME round $round"; ./build-ling32-NAME/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run10.txt
```

Then:

- racecheck, synccheck and memcheck on head (section 7). If a sweep build beats head in the bench, run racecheck on that build too
  (its K stores come from registers loaded before the barrier);
- Nsight Compute on the **fastest** build at slab 4,096 that passed the spill gate (head if none beats it): the metric script as
  `<name>-metrics.csv`, plus `<name>.ncu-rep` and `<name>-source.csv`. Say in the README which build it was.

### Pass criteria for run 10

1. stderr shows `fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM, 49152 B shared)`.
2. Every check file: every line `ok`, including the byte-identical lines. A byte difference is a bug.
3. `head-staged-parity.txt` passes. `head-splitx-parity.txt`: tolerance lines pass.
4. Racecheck 0 hazards; synccheck and memcheck 0 errors.
5. Head build: `<4, false>` STACK 0.
6. Bench: head faster than the run 9 control at every slab (E25 alone). The sweep columns show whether any early-K count pays.
7. Profile: no BSSY / BSYNC blocks around the softmax `expf`s in the source export; fewer `branch_resolving` and `no_inst` samples.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run10/`:

- every build log and the resources for each build (mark the ones the spill gate dropped);
- the check, parity and sanitizer files;
- `bench-run10.txt`;
- the metrics CSV, `.ncu-rep` and source CSV of the profiled build.

Add a short README in the section 11 format.

## 22. Eleventh run: a sweep of the 8-warp shape (kQSM 8, K prefetch), L2-only K/V loads (E26) and the 4-warp QK interleave (E27)

### What run 10 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run10/`.

- **E25 (branch-free softmax):** byte-identical, sanitizers clean, 41.95 ms against 44.64 ms at slab 4,096 (about 6.5% faster at
  every slab). Cumulative: 2.14x over the original 89.7 ms. The tensor pipe reached 52.5% active.
- **Early K (E23b) does not fit 4 warps:** 2 and 3 chunks spilled, and all 6 with `PV_TILES=2` was 5.8% slower than head. The
  4-warp kernel has no registers to spare.
- **What remains:**
  - The load of each K tile at the top of the loop: 13% of samples, and its stores waiting on their own loads are still the top
    instruction (5.4%).
  - QK's MMAs waiting on the 6 Q k-steps that come from global memory: about 4.5%. Each 4-warp block re-reads 24 KB of them
    every key tile. Two blocks need 48 KB, more than the 32 KB of L1 left beside the shared memory, and K/V stream through the
    same L1. So Q effectively comes from L2 every tile.
  - Instruction cache misses (`no_inst`) about 7%: the unrolled loop body is about 3,500 SASS instructions.

### What is new

This run is a sweep. **The default 4-warp kernel is unchanged from run 10**, so head with 4 warps is also the reference.

| Commit | ID | Change | Expected result |
| --- | --- | --- | --- |
| `66c16f3` | - | 8-warp shape: 8 of Q's 12 k-steps in shared memory (was 7), unpadded with a conflict-free XOR swizzle; 90,112 B | byte-identical |
| `66c16f3` | E26 | `-DL32_MLA_KVCG=1`: K/V tile loads go through L2 only (`ld.global.cg`), leaving L1 to the Q k-steps | byte-identical |
| `66c16f3` | E27 | `-DL32_MLA_ILV4=1`: the 8-warp QK interleave (no two dependent MMAs back to back) on 4 warps; 16 more registers during QK | byte-identical |

The 8-warp shape (`STRATA_L32_MLA_WARPS70=8`) now has two reasons to be faster than in run 5:

- each thread's share of a K/V tile is half the 4-warp share, so the K prefetch (`-DL32_MLA_KPREF8=1`, which spilled 8 bytes in run
  5) may fit;
- the loop-top load latency, which nothing overlaps, is paid once per tile for 128 rows instead of 64.

It also has one more Q k-step in shared memory. Against it: one block per SM, so nothing covers a barrier wait (run 5: 1-3% slower).

### Builds

| Build directory | Flags added to `CMAKE_CUDA_FLAGS` | Kernels that must have STACK 0 |
| --- | --- | --- |
| `build-ling32` (head) | none | `<4, false>` and `<8, false>` |
| `build-ling32-kpref8` | `-DL32_MLA_KPREF8=1` | `<8, false>` |
| `build-ling32-kvcg` | `-DL32_MLA_KVCG=1` | `<4, false>` and `<8, false>` |
| `build-ling32-ilv4` | `-DL32_MLA_ILV4=1` | `<4, false>` |

Build head as in section 5 and each sweep tree as in section 21. No control tree is needed: head with 4 warps is run 10's code. Its
`<4, false>` resource line should read 255 / STACK 0, and its bench should match run 10's head to within the usual session drift.

**Spill gate:** drop any bench line below whose kernel shows STACK above 0 in its build, and list it in the README.

### Steps

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
W8="env STRATA_L32_MLA_WARPS70=8"
./build-ling32/ling32_mla_exp_test             check $G 2>&1 | tee results/head-w4-check.txt
$W8 ./build-ling32/ling32_mla_exp_test         check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0   ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-splitx-parity.txt
$W8 ./build-ling32-kpref8/ling32_mla_exp_test  check $G 2>&1 | tee results/kpref8-w8-check.txt
./build-ling32-kvcg/ling32_mla_exp_test        check $G 2>&1 | tee results/kvcg-w4-check.txt
$W8 ./build-ling32-kvcg/ling32_mla_exp_test    check $G 2>&1 | tee results/kvcg-w8-check.txt
./build-ling32-ilv4/ling32_mla_exp_test        check $G 2>&1 | tee results/ilv4-w4-check.txt
for round in 1 2 3; do
  echo "=== head-w4 round $round";   ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== head-w8 round $round";   $W8 ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== kpref8-w8 round $round"; $W8 ./build-ling32-kpref8/ling32_mla_exp_test bench-only
  echo "=== kvcg-w4 round $round";   ./build-ling32-kvcg/ling32_mla_exp_test bench-only
  echo "=== kvcg-w8 round $round";   $W8 ./build-ling32-kvcg/ling32_mla_exp_test bench-only
  echo "=== ilv4-w4 round $round";   ./build-ling32-ilv4/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run11.txt
```

(On Windows PowerShell, set `$env:STRATA_L32_MLA_WARPS70='8'` before each 8-warp line and remove it afterwards, as in run 5.)

If time is short, drop the `ilv4` build and its lines first.

Then:

- racecheck, synccheck and memcheck on head with 4 warps **and with 8 warps** (section 7). The 8-warp Q tiles changed layout. Run
  racecheck on the fastest sweep build too, if it beats head-w4;
- Nsight Compute on the **fastest line at slab 4,096** that passed the spill gate (with `STRATA_L32_MLA_WARPS70=8` set when it is an
  8-warp line; the kernel name is then `mla_exp_attn70_kernel<8, false>`): the metric script as `<line>-metrics.csv`, plus
  `<line>.ncu-rep` and `<line>-source.csv`.

### Pass criteria for run 11

1. stderr for head with 8 warps shows `8 warps x 1 block / SM, 90112 B shared`; with 4 warps `4 warps x 2 blocks / SM, 49152 B
   shared`.
2. Every check file: every line `ok`, including the byte-identical lines.
3. `head-staged-parity.txt` passes. `head-splitx-parity.txt`: tolerance lines pass.
4. Racecheck 0 hazards on both shapes; synccheck and memcheck 0 errors.
5. head `<4, false>` and `<8, false>`: STACK 0.
6. The bench table: one column per line. Nothing has to win. The point is to find out which, if any, of these beats head-w4.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run11/`:

- every build log and resources file (mark anything the spill gate dropped);
- the check, parity and sanitizer files;
- `bench-run11.txt`;
- the metrics CSV, `.ncu-rep` and source CSV of the profiled line.

Add a short README in the section 11 format, with the bench as a table of medians per line and slab.

## 23. Twelfth run: 8 warps by default, and a ten-build sweep (E28-E32)

This run is deliberately large: one session covers what would otherwise take four or five runs.

### What run 11 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run11/`.

- **The 8-warp shape with the K prefetch won:** 39.75 ms against the 4-warp head's 42.00 ms at slab 4,096 (5.4% faster), and
  faster at every slab. Exact, sanitizers clean on both shapes. 2.26x over the original 89.7 ms.
- **Without the prefetch, the 8-warp build spilled** (STACK 16) while the prefetch build did not. L2-only K/V loads (E26) and the 4-warp
  interleave (E27) changed nothing measurable.
- **The 8-warp profile:**
  - long-scoreboard fell to 5.6% and `no_inst` to 3.4% (they were the 4-warp shape's two biggest costs);
  - **barriers 5.9%**: each tile has 4 barriers because K and V share one region, and with one block per SM nothing covers
    the waits;
  - **load-queue throttle 6.3%**: half on the global Q k-steps, half on the 10-load K/V prefetch burst;
  - the once-per-block prologue (O state, Q tiles) is about 9% at slab 1,024, uncovered for the same reason.

### What is new (commit `262d58c`)

**Defaults:**

| ID | Change |
| --- | --- |
| - | `L32_MLA_KPREF8` is now 1 |
| E28 | the shape is picked per call. 8 warps when the 128-row blocks give every SM at least one block (`(round128(N) / 128) x H >= SM count`), else 4 warps. At the bench's N = 2048, H = 32 that is 512 blocks: 8 warps. `STRATA_L32_MLA_WARPS70=4` or `8` still forces a shape. |
| - | the stderr line now reports both shapes' occupancy and the mode (`shape auto`, or `4 (forced)` / `8 (forced)`) |
| - | test: `bench-only` takes `n=<tokens>`, `ctx=<context>` (default 16384) and `slabs=<a,b,...>` |

**Switches for the sweep (all byte-identical):**

| ID | Flag | Change |
| --- | --- | --- |
| E30 | `-DL32_MLA_KVSEP=1` | 8 warps: K and V in separate regions. K(j + 1) and V(j + 1) are loaded after the softmax of tile j, fly during P·V, and are stored after the closing barrier: **2 barriers per tile instead of 4**, and nothing prefetched is held through QK. Q keeps 6 k-steps in shared memory instead of 8 (92,160 B). |
| E29 | `-DL32_MLA_QKUNR=n` | QK's k-step loops unrolled n at a time instead of fully (smaller code, fewer instruction-cache misses) |
| E31 | `-DL32_MLA_QLDG=1` | the global Q k-steps loaded by hand through the read-only path instead of `load_matrix_sync` |
| E32 | `-DL32_MLA_ILV8=0` | no QK interleave on 8 warps |
| E26 | `-DL32_MLA_KVCG=1` | (run 11) L2-only K/V loads, now on the 8-warp shape with the prefetch |
| - | `-DL32_MLA_QSM8=6` | 8 warps with 6 Q k-steps in shared memory and no KVSEP: separates E30's barrier gain from its Q cost |
| - | `-DL32_MLA_PV_TILES=2` | P·V with 2 output tiles per pass on 8 warps (more registers free, fewer MMA chains) |

The 4-warp idea E28 from my earlier note ("V loaded later") is dropped. It only freed registers on 4 warps, which now only run
short chunks.

### Builds

Eleven trees. All but the control are this tip with different flags:

| Build directory | Flags added to `CMAKE_CUDA_FLAGS` | Kernels that must have STACK 0 |
| --- | --- | --- |
| `build-ling32` (head) | none | `<4, false>` and `<8, false>` |
| `../strata-run4/build-ling32` at `66c16f3` | `-DL32_MLA_KPREF8=1` | `<8, false>` (control: run 11's winner) |
| `build-ling32-kvsep` | `-DL32_MLA_KVSEP=1` | `<8, false>` |
| `build-ling32-qsm6` | `-DL32_MLA_QSM8=6` | `<8, false>` |
| `build-ling32-kvcg` | `-DL32_MLA_KVCG=1` | `<8, false>` |
| `build-ling32-noilv8` | `-DL32_MLA_ILV8=0` | `<8, false>` |
| `build-ling32-qku2` | `-DL32_MLA_QKUNR=2` | `<4, false>` and `<8, false>` |
| `build-ling32-qku4` | `-DL32_MLA_QKUNR=4` | `<4, false>` and `<8, false>` |
| `build-ling32-qldg` | `-DL32_MLA_QLDG=1` | `<4, false>` and `<8, false>` |
| `build-ling32-pv2` | `-DL32_MLA_PV_TILES=2` | `<8, false>` |
| `build-ling32-combo` | `-DL32_MLA_KVSEP=1 -DL32_MLA_KVCG=1 -DL32_MLA_QLDG=1` | `<8, false>` |

```sh
git -C . pull
git -C ../strata-run4 checkout -q 66c16f3
cmake -S ../strata-run4/engine/src/ling32 -B ../strata-run4/build-ling32 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON \
      -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_KPREF8=1"
cmake --build ../strata-run4/build-ling32 --target ling32_mla_exp_test -j 2>&1 | tee results/control-build.log
# head as in section 5, then each sweep tree:
build() {   # build <name> "<flags>"
  cmake -S engine/src/ling32 -B build-ling32-$1 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 \
        -DCMAKE_CUDA_FLAGS="-Xptxas -v $2"
  cmake --build build-ling32-$1 --target ling32_mla_exp_test -j 2>&1 | tee results/$1-build.log
}
build kvsep  "-DL32_MLA_KVSEP=1"
build qsm6   "-DL32_MLA_QSM8=6"
build kvcg   "-DL32_MLA_KVCG=1"
build noilv8 "-DL32_MLA_ILV8=0"
build qku2   "-DL32_MLA_QKUNR=2"
build qku4   "-DL32_MLA_QKUNR=4"
build qldg   "-DL32_MLA_QLDG=1"
build pv2    "-DL32_MLA_PV_TILES=2"
build combo  "-DL32_MLA_KVSEP=1 -DL32_MLA_KVCG=1 -DL32_MLA_QLDG=1"
```

**Spill gate:** a build whose required kernels show STACK above 0 is left out of every later step. List it in the README with its
STACK numbers. If head's `<8, false>` spills, stop and send the build logs: the default would then be wrong.

### Steps

Exactness. At the parity cases' sizes the automatic rule picks 4 warps for most cases, so the 8-warp code is checked with the shape
forced:

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
W4="env STRATA_L32_MLA_WARPS70=4"; W8="env STRATA_L32_MLA_WARPS70=8"
./build-ling32/ling32_mla_exp_test     check $G 2>&1 | tee results/head-auto-check.txt
$W4 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w4-check.txt
$W8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0   ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-splitx-parity.txt
for b in kvsep qsm6 kvcg noilv8 qku2 qku4 qldg pv2 combo; do        # skip any build the spill gate dropped
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w8-check.txt
done
for b in qku2 qku4 qldg; do                                          # these also change the 4-warp kernel
  $W4 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w4-check.txt
done
```

Main bench (N = 2048; every sweep line runs the automatic shape, which is 8 warps here):

```sh
for round in 1 2 3; do
  echo "=== control-w8 round $round"; $W8 ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round";       ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== head-w4 round $round";    $W4 ./build-ling32/ling32_mla_exp_test bench-only
  for b in kvsep qsm6 kvcg noilv8 qku2 qku4 qldg pv2 combo; do       # skip dropped builds
    echo "=== $b round $round"; ./build-ling32-$b/ling32_mla_exp_test bench-only
  done
done 2>&1 | tee results/bench-run12.txt
```

Shape crossover (checks the automatic rule; for H = 32 on 80 SMs it picks 4 warps at n = 128 and 256, and 8 warps at 512 and
1024):

```sh
for round in 1 2; do
  for n in 128 256 512 1024; do
    echo "=== n=$n w4 round $round"; $W4 ./build-ling32/ling32_mla_exp_test bench-only n=$n slabs=4096
    echo "=== n=$n w8 round $round"; $W8 ./build-ling32/ling32_mla_exp_test bench-only n=$n slabs=4096
  done
done 2>&1 | tee results/bench-run12-n.txt
```

Slab size (the engine's slab is a setting, `mla_exp_slab`; this shows whether a larger one pays):

```sh
for round in 1 2; do
  echo "=== slabs round $round"; ./build-ling32/ling32_mla_exp_test bench-only slabs=2048,4096,8192,16384
done 2>&1 | tee results/bench-run12-slab.txt
```

(On Windows PowerShell, set `$env:STRATA_L32_MLA_WARPS70` before a forced line and remove it afterwards, as in runs 5 and 11.)

Sanitizers (section 7): racecheck, synccheck and memcheck on:

- head with `STRATA_L32_MLA_WARPS70=4`;
- head with `STRATA_L32_MLA_WARPS70=8`;
- `kvsep` with `STRATA_L32_MLA_WARPS70=8`. **Required**: E30 changes which barriers protect K and V;
- `combo` with `STRATA_L32_MLA_WARPS70=8`.

Name them `<build>-<w4|w8>-<racecheck|synccheck|memcheck>.txt`.

Nsight Compute (kernel `mla_exp_attn70_kernel<8, false>` for an 8-warp line):

- the **fastest line at slab 4,096**: the metric script as `<line>-metrics.csv`, plus `<line>.ncu-rep` and `<line>-source.csv`;
- **also `kvsep`, if it is not the fastest**, with the same three files: its barrier counts decide whether E30 is worth
  developing further.

### Pass criteria for run 12

1. stderr from head: `fragment kernel (accumulator layout probe ok; 4 warps x 2 blocks / SM, 49152 B shared; 8 warps x 1 block / SM,
   90112 B shared; shape auto)`. In `kvsep` and `combo` the 8-warp size reads 92160 B.
2. Every check file: every line `ok`, including the byte-identical lines.
3. `head-staged-parity.txt` passes. `head-splitx-parity.txt`: tolerance lines pass.
4. Every sanitizer file: racecheck 0 hazards, synccheck and memcheck 0 errors.
5. Head `<4, false>` and `<8, false>` STACK 0.
6. Bench: `head` matches `control-w8` to within session drift (same code path at N = 2048). The other lines are the sweep: nothing
   has to win.
7. Crossover: for each n, which shape is faster, and whether the automatic rule picked it.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run12/`:

- every build log and resources file (mark the builds the spill gate dropped);
- every check, parity and sanitizer file;
- `bench-run12.txt`, `bench-run12-n.txt`, `bench-run12-slab.txt`;
- the profile files.

README in the section 11 format. Please include three tables:

- the main bench as medians per line and slab;
- the crossover as medians per n for w4 and w8;
- the slab sweep as medians per slab.

## 24. Thirteenth run: no 8-warp interleave, dim-major V, prologue overlap, base-2 softmax (E33-E36)

This run is large again: thirteen trees, a raw-MMA layout check, and a candidate new golden file. Every build was compiled here
first (CUDA 12.8.93, MSVC 14.44), so they should build cleanly and the STACK numbers are known in advance.

### What run 12 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run12/`.

- **Exact, clean, no head spills:** every check passed, including the builds that spilled, and every sanitizer was clean.
- **Head (automatic shape = 8 warps)** matched run 11's winner within drift: 39.94 against 39.75 ms at slab 4,096.
- **Sweep winner: no 8-warp QK interleave** (`noilv8`), 39.37 ms, 1.4% faster than head, exact. L2-only K/V loads (`kvcg`) gave
  0.8%. Partial QK unroll lost about 1%. Read-only Q loads changed nothing.
- **Separate K/V regions (E30)** worked as designed: barrier stalls fell from 5.7% to 2.6%. But the build spilled (STACK 44), held
  only 6 Q k-steps in shared memory and was 0.7% slower. The combination with `kvcg` and `qldg` also spilled (STACK 32), yet was
  the second-fastest line (39.55 ms). Without the spill, E30 should win.
- **Shape rule:** at n = 256 (64 blocks of 128 rows on 80 SMs) 8 warps was 4.8% faster, but the rule picked 4. At n = 128
  (32 blocks) 4 warps was faster.
- **Slab size:** 2,048 to 16,384 were within 1%.
- **Profile of the fastest line** (8 warps, slab 4,096):
  - QK is 49% of stall samples and P·V 34%;
  - the two prologue phases are 8.8%;
  - the barrier before P·V is 3%;
  - stalls by reason: wait (fixed-latency dependencies) 16%, short scoreboard 8.5%, LG throttle 6.4% (global Q k-steps plus the
    K/V prefetch burst), MIO 6.2%, barrier 5.8%;
  - P·V's V fragments are 128 `LDS.64` per warp and tile.

### What is new (commit `9eb6f89a1`)

**Defaults (exact):**

| ID | Change |
| --- | --- |
| E32 | `L32_MLA_ILV8` is now 0: no QK interleave on 8 warps (run 12's winner) |
| E28 | 8 warps when the 128-row blocks number at least **half** the SMs (`L32_MLA_AUTO8PCT`, default 50; it was 100). For H = 32 on 80 SMs: 4 warps at n <= 128, 8 warps from n = 129 (64 blocks). |

**Switches:**

| ID | Flag | Change | Bits |
| --- | --- | --- | --- |
| E33 | `-DL32_MLA_VT=1` | V dim-major. On the fragment path the projection writes the V planes as `[H][S/32][128 dims][32 keys]`, V sits in shared memory as 128 unpadded rows of 32 keys (XOR swizzle, conflict-free), and P·V's V operand is a `matrix_b` col_major fragment loaded by hand. That is 2 `LDS.128` per fragment instead of 4 `LDS.64`, and 16,384 B of V instead of 18,432. The staged and sm_80+ paths keep the old layout. | expected identical (gate) |
| E34 | `-DL32_MLA_EXP2=1` | base-2 softmax. log2(e) is folded into the scale, the max is taken on unscaled scores, and m is kept in log2 units (also in `ML` between slabs). `p = ex2.approx.ftz(fma(s, scale·log2e, -m))`: one FFMA and one `MUFU.EX2` per element instead of an FMUL and the ~8-instruction accurate `expf`. | **changes results** (ULP level) |
| E35 | `-DL32_MLA_PROLOG=1` | 8 warps only: the per-block prologue's global loads overlapped. Q tile loads, K(0)'s register chunks and V(0) are issued before the O state is staged, and the Q tiles are stored after the staging barrier. (On 4 warps it spilled, and two blocks per SM already cover the prologue there.) | identical |
| E36 | `-DL32_MLA_KVLATE=1` / `2` | with E30 only: V(j+1)'s loads (1), or K(j+1)'s and V(j+1)'s (2), are issued after the first P·V pass instead of after softmax. This shortens their register live range, aiming to remove E30's spill. | identical |

**Test:**

- `compare <file>`: like `check`, but each case reports how many floats differ from the golden file and the largest absolute and
  ULP difference, instead of a pass/fail line. The tolerance lines still run.
- `mma884`: R0 of the raw-MMA plan. It builds raw `mma.sync.m8n8k4` fragments from the kernel's own maps and compares them with
  WMMA 16x16x16:
  - exact small-integer products (are the maps right?);
  - 16,384 elements over many binades, in k-step order 0-1-2-3 and 3-2-1-0 (which order, if either, gives WMMA's bits?).

### Re-baselining for E34

E34 moves output bits on purpose, so its byte-identical lines against `frag3.bin` are expected to fail. This run **only measures
it and writes a candidate golden file**. It does not change the gate.

1. `compare` against `frag3.bin` shows how far each case moved. Every tolerance line must still pass.
2. The 4-warp `exp2` build writes `results/frag13-exp2.bin` with `golden`.
3. The 8-warp `exp2` build and both shapes of `all` (E34 + E33 + E35 + E26) must be byte-identical to that candidate. That keeps
   the gate's guarantee that every shape and switch gives the same bits.

If the owner approves after this run, `frag13-exp2.bin` becomes the gate for E34 builds and E34 becomes the default. `frag3.bin`
stays the gate for builds without E34.

### Builds

Thirteen trees. All but the control are this tip with different flags.

| Build directory | Flags added to `CMAKE_CUDA_FLAGS` | Kernels that must have STACK 0 |
| --- | --- | --- |
| `build-ling32` (head) | none | `<4, false>` and `<8, false>` |
| `../strata-run4/build-ling32` at `262d58c` | `-DL32_MLA_ILV8=0` | `<8, false>` (control: run 12's winner) |
| `build-ling32-vt` | `-DL32_MLA_VT=1` | `<4, false>` and `<8, false>` |
| `build-ling32-prolog` | `-DL32_MLA_PROLOG=1` | `<4, false>` and `<8, false>` |
| `build-ling32-exp2` | `-DL32_MLA_EXP2=1` | `<4, false>` and `<8, false>` |
| `build-ling32-kvcg` | `-DL32_MLA_KVCG=1` | `<4, false>` and `<8, false>` |
| `build-ling32-kvsep` | `-DL32_MLA_KVSEP=1` | `<8, false>` |
| `build-ling32-kvsepl1` | `-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=1` | `<8, false>` |
| `build-ling32-kvsepl2` | `-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=2` | `<8, false>` |
| `build-ling32-exact` | `-DL32_MLA_VT=1 -DL32_MLA_PROLOG=1 -DL32_MLA_KVCG=1` | `<4, false>` and `<8, false>` |
| `build-ling32-all` | `-DL32_MLA_VT=1 -DL32_MLA_PROLOG=1 -DL32_MLA_KVCG=1 -DL32_MLA_EXP2=1` | `<4, false>` and `<8, false>` |
| `build-ling32-kvsepcg` | `-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=2 -DL32_MLA_KVCG=1` | `<8, false>` |
| `build-ling32-kvsepx` | `-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=2 -DL32_MLA_KVCG=1 -DL32_MLA_EXP2=1` | `<8, false>` |

```sh
git -C . pull
git -C ../strata-run4 checkout -q 262d58c
cmake -S ../strata-run4/engine/src/ling32 -B ../strata-run4/build-ling32 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON \
      -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_ILV8=0"
cmake --build ../strata-run4/build-ling32 --target ling32_mla_exp_test -j 2>&1 | tee results/control-build.log
# head as in section 5, then each sweep tree:
build() {   # build <name> "<flags>"
  cmake -S engine/src/ling32 -B build-ling32-$1 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 \
        -DCMAKE_CUDA_FLAGS="-Xptxas -v $2"
  cmake --build build-ling32-$1 --target ling32_mla_exp_test -j 2>&1 | tee results/$1-build.log
}
build vt        "-DL32_MLA_VT=1"
build prolog    "-DL32_MLA_PROLOG=1"
build exp2      "-DL32_MLA_EXP2=1"
build kvcg      "-DL32_MLA_KVCG=1"
build kvsep     "-DL32_MLA_KVSEP=1"
build kvsepl1   "-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=1"
build kvsepl2   "-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=2"
build exact     "-DL32_MLA_VT=1 -DL32_MLA_PROLOG=1 -DL32_MLA_KVCG=1"
build all       "-DL32_MLA_VT=1 -DL32_MLA_PROLOG=1 -DL32_MLA_KVCG=1 -DL32_MLA_EXP2=1"
build kvsepcg   "-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=2 -DL32_MLA_KVCG=1"
build kvsepx    "-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=2 -DL32_MLA_KVCG=1 -DL32_MLA_EXP2=1"
```

**Expected STACK** (compiled here with the same CUDA 12.8.93 `ptxas` and MSVC 14.44 as the V100 box, so the numbers should
match):

| Build | `<4, false>` | `<8, false>` |
| --- | ---: | ---: |
| head, control, `vt`, `prolog`, `exp2`, `kvcg`, `exact`, `all` | 0 | 0 |
| `kvsepl1`, `kvsepl2`, `kvsepcg`, `kvsepx` | 0 | 0 |
| `kvsep` | 0 | **24** (E30 alone still spills; run 12 had 44 with the interleave on) |

Separate K/V together with E33 (24-32) or E35 (48) also spilled here, so those combinations are not in the run.

**Spill gate:** as in run 12, run every build anyway, and list each build's STACK numbers in the README. A spilled line's timing
still tells us something (run 12's spilled `combo` was second-fastest). If head's `<4, false>` or `<8, false>` spills, stop and
send the build logs.

### Steps

Raw-MMA layout check (seconds):

```sh
./build-ling32/ling32_mla_exp_test mma884 2>&1 | tee results/mma884.txt
```

Exactness. Byte-identical builds use `check` against `frag3.bin`. E34 builds use `compare`, then the candidate.

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
W4="env STRATA_L32_MLA_WARPS70=4"; W8="env STRATA_L32_MLA_WARPS70=8"
./build-ling32/ling32_mla_exp_test     check $G 2>&1 | tee results/head-auto-check.txt
$W4 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w4-check.txt
$W8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0   ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-splitx-parity.txt
for b in vt prolog kvcg exact; do                                  # these change both shapes
  $W4 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w4-check.txt
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w8-check.txt
done
for b in kvsep kvsepl1 kvsepl2 kvsepcg; do                         # 8 warps only
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w8-check.txt
done
# E34: distance from frag3.bin (tolerance lines must pass), candidate golden, then the other shapes / switches against it
C=results/frag13-exp2.bin
$W4 ./build-ling32-exp2/ling32_mla_exp_test compare $G 2>&1 | tee results/exp2-w4-compare.txt
$W8 ./build-ling32-exp2/ling32_mla_exp_test compare $G 2>&1 | tee results/exp2-w8-compare.txt
$W4 ./build-ling32-exp2/ling32_mla_exp_test golden $C  2>&1 | tee results/exp2-w4-golden.txt
$W8 ./build-ling32-exp2/ling32_mla_exp_test check $C   2>&1 | tee results/exp2-w8-check13.txt
$W4 ./build-ling32-all/ling32_mla_exp_test  check $C   2>&1 | tee results/all-w4-check13.txt
$W8 ./build-ling32-all/ling32_mla_exp_test  check $C   2>&1 | tee results/all-w8-check13.txt
$W8 ./build-ling32-kvsepx/ling32_mla_exp_test check $C  2>&1 | tee results/kvsepx-w8-check13.txt
```

Main bench (N = 2048; every line runs the automatic shape, which is 8 warps here):

```sh
for round in 1 2 3; do
  echo "=== control-w8 round $round"; $W8 ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round";       ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== head-w4 round $round";    $W4 ./build-ling32/ling32_mla_exp_test bench-only
  for b in vt prolog exp2 kvcg kvsep kvsepl1 kvsepl2 kvsepcg kvsepx exact all; do
    echo "=== $b round $round"; ./build-ling32-$b/ling32_mla_exp_test bench-only
  done
done 2>&1 | tee results/bench-run13.txt
```

Shape crossover (checks the new rule: for H = 32 on 80 SMs it picks 4 warps at n = 128 and 8 warps at 256 and above). The `auto`
line must match the faster of w4 and w8 at each n:

```sh
for round in 1 2; do
  for n in 128 256 384 512; do
    echo "=== n=$n auto round $round"; ./build-ling32/ling32_mla_exp_test bench-only n=$n slabs=4096
    echo "=== n=$n w4 round $round";   $W4 ./build-ling32/ling32_mla_exp_test bench-only n=$n slabs=4096
    echo "=== n=$n w8 round $round";   $W8 ./build-ling32/ling32_mla_exp_test bench-only n=$n slabs=4096
  done
done 2>&1 | tee results/bench-run13-n.txt
```

Small chunks with the best switches (the 4-warp kernel also changes under E33, E35 and E34):

```sh
for round in 1 2; do
  for b in exact all; do
    echo "=== $b n=128 round $round"; ./build-ling32-$b/ling32_mla_exp_test bench-only n=128 slabs=4096
    echo "=== $b n=512 round $round"; ./build-ling32-$b/ling32_mla_exp_test bench-only n=512 slabs=4096
  done
done 2>&1 | tee results/bench-run13-small.txt
```

(On Windows PowerShell, set `$env:STRATA_L32_MLA_WARPS70` before a forced line and remove it afterwards, as in runs 5, 11 and 12.)

Sanitizers (section 7): racecheck, synccheck and memcheck on:

- head with `STRATA_L32_MLA_WARPS70=4` and `=8`;
- `vt` with `=4` and `=8`. **Required**: E33 changes the projection's V write-out and the V layout in shared memory;
- `prolog` with `=4` and `=8`. **Required**: E35 moves the Q tile stores relative to the staging barrier;
- `kvsepl2` with `=8`;
- `kvsepcg` with `=8`;
- `all` with `=8`.

Name them `<build>-<w4|w8>-<racecheck|synccheck|memcheck>.txt`.

Nsight Compute (kernel `mla_exp_attn70_kernel<8, false>`, launch 5 as before): the metric script as `<line>-metrics.csv`, plus
`<line>.ncu-rep` and `<line>-source.csv`, for:

- the **fastest byte-identical line** at slab 4,096;
- **`all`** (the fastest E34 line, if `all` is not);
- the **fastest `kvsep*` line** (if it is not one of the above).

### Pass criteria for run 13

1. stderr from head: `... 4 warps x 2 blocks / SM, 49152 B shared; 8 warps x 1 block / SM, 90112 B shared; shape auto)`. `vt`,
   `prolog`, `exp2`, `exact` and `all` read the same. Every `kvsep*` build reads 92160 B for 8 warps.
2. `mma884.txt`: both small-integer lines `ok`. Report which k order (if either) gives all 16,384 elements bit-identical.
3. Every `check` file against `frag3.bin`: every line `ok`, including the byte-identical lines. **If `vt` fails only the
   byte-identical lines** (its tolerance lines pass), report it rather than treating it as a bug: then the `.COL` operand mode moves
   bits, and E33 joins E34's re-baseline.
4. `exp2-*-compare.txt`: every tolerance line `ok`. Report the per-case "floats differ / max |diff| / max ulp" lines.
5. `exp2-w8-check13.txt`, `all-w4-check13.txt`, `all-w8-check13.txt` and `kvsepx-w8-check13.txt`: every byte-identical line `ok`
   against the candidate.
   If `all` fails here but `vt` passed criterion 3, report it.
6. Head parity files as before (staged pass; SPLITX tolerance lines pass).
7. Every sanitizer file: racecheck 0 hazards, synccheck and memcheck 0 errors.
8. STACK as in the expected table above (head `<4, false>` and `<8, false>` 0).
9. Bench: `head` matches `control-w8` within session drift (same code path at N = 2048). The rest is the sweep: nothing has to win.
10. Crossover: at each n, whether `auto` matches the faster shape.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run13/`:

- every build log and resources file (mark spilled builds, with their STACK numbers);
- `mma884.txt`;
- every check, compare, golden, parity and sanitizer file, **and `frag13-exp2.bin`**;
- `bench-run13.txt`, `bench-run13-n.txt`, `bench-run13-small.txt`;
- the profile files.

README in the section 11 format, with these tables:

- spill gate per build;
- main bench as medians per line and slab;
- crossover as medians per n for auto, w4 and w8;
- the small-chunk bench as medians;
- the E34 compare summary per case (floats differing, max ulp).

## 25. Fourteenth run: separate K/V by default, ping-pong warp groups (E37), self-shuffles (E38)

Fourteen trees plus the control. Every build was compiled here first with the same CUDA 12.8.93 `ptxas` and MSVC 14.44 as the V100
box, so they should build cleanly and the STACK numbers are known in advance (table below).

### What run 13 found

Results are in `docs/bench-results/2026-12-31-v100-claude-fixes-run13/`.

- **Exact and clean.** Every byte-identical check passed against `frag3.bin`, including `vt`, so dim-major V (E33) kept every bit.
  Every sanitizer was clean. The 4-warp `prolog`, `exact` and `all` builds are STACK 0 after `76a7332`.
- **Raw MMA (`mma884`):** raw `mma.m8n8k4` in k order 0-1-2-3 gives all 16,384 elements bit-identical to WMMA 16x16x16 (order
  3-2-1-0 only 4,626). A raw-MMA rewrite would not need to move bits.
- **Head** (run 12's winner as the default) matched the control within drift: 39.46 against 39.30 ms at slab 4,096.
- **Sweep winner: `kvsepl1`** (separate K/V regions, V loads after the first P·V pass): 38.40 ms, 2.7% faster than head,
  byte-identical, STACK 0. E36 removed E30's spill, and the barrier stalls dropped to 2.4% of samples. `kvsepl2` (K late as well)
  was 38.62.
- **No gain:** `vt` 39.46 (half the V load instructions, same time), `prolog` 39.51. `kvsep` alone (STACK 44) 40.17, and the stale
  `kvsepvt` / `kvsepall` builds (STACK 44 / 52) were slower again.
- **L2-only K/V loads (`kvcg`):** 39.03, -1.1%.
- **E34 (base-2 softmax):** 38.69 alone (-1.9%), `all` 38.52. Against `frag3.bin` every case stayed within tolerance: at most
  3.6e-7 absolute (but up to 1.4M ulp on values near zero). The candidate `frag13-exp2.bin` is written, and `exp2` w8 and `all`
  w4 and w8 are byte-identical to it.
- **Shape rule:** `auto` picked the faster shape at n = 128, 256, 384 and 512.
- **Profile of `kvsepl1`:** tensor pipe active 56.9%. Per warp and tile there are 1,920 HMMA and about 1,270 other instructions.
  Roughly 45% of samples are in QK, 34% in P·V and about 20% in the softmax and P build, where no HMMA is in flight. All 8
  warps meet at two block barriers per tile, so they all reach softmax at the same time. With only two warps per scheduler, nothing
  covers that stretch.

### What is new (commit `a9d04e1`)

**Default (exact, measured in run 13):**

| ID | Change |
| --- | --- |
| E30 + E36 | `L32_MLA_KVSEP` defaults to 1 (whenever `L32_MLA_PREG` is on) and `L32_MLA_KVLATE` to 1: run 13's `kvsepl1` is the 8-warp head. The 8-warp kernel now uses 92,160 B of shared memory and keeps 6 Q k-steps in shared memory. `-DL32_MLA_KVSEP=0` restores the old 8-warp layout. The 4-warp kernel is unchanged. |

**Switches:**

| ID | Flag | Change | Bits |
| --- | --- | --- | --- |
| E37 | `-DL32_MLA_PP=1` | **ping-pong** (8 warps, with E30). The tile loop has no block barriers. The warps form two groups of four, the leaders (warps 0-3) and the loaders (warps 4-7). They hand over the K and V regions with named barriers (`bar.arrive` by one group, `bar.sync` by the other). Each thread still loads its own K chunks after softmax. The loaders store their half after their P build, and the leaders store theirs after their P·V. The loaders move all of V (twice the chunks per thread), stored after their P·V. No barrier makes the leaders wait on a later phase of the loaders, so the loaders fall behind by up to one P·V phase. Then one group's softmax runs while the other group's MMAs issue. | identical |
| E37 | `-DL32_MLA_PP=2` | as 1, but the loaders also start their first QK only after the leaders finish theirs, so the groups are out of phase from the first tile | identical |
| E37 | `-DL32_MLA_PPG=1` | with E37: the groups are the even and odd warps instead of 0-3 / 4-7. E37 assumes each scheduler holds one warp of each group. That holds for 0-3 / 4-7 if warp w runs on scheduler w mod 4, and for even / odd if it runs on scheduler w / 2. The faster of `pp` and `ppodd` shows which mapping is real. | identical |
| E38 | `-DL32_MLA_NOSELF=1` | the P build's 8 shuffles per tile from a lane to itself become register copies (both shapes) | identical |

### Builds

All but the control are this tip with different flags.

| Build directory | Flags added to `CMAKE_CUDA_FLAGS` | What it measures |
| --- | --- | --- |
| `build-ling32` (head) | none | new default (separate K/V, V late) |
| `../strata-run4/build-ling32` at `76a7332` | `-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=1` | control: run 13's winner, the same code path as head |
| `build-ling32-kvsep0` | `-DL32_MLA_KVSEP=0` | run 13's head layout on this tip |
| `build-ling32-kvcg` | `-DL32_MLA_KVCG=1` | L2-only K/V loads on the new default |
| `build-ling32-noself` | `-DL32_MLA_NOSELF=1` | E38 |
| `build-ling32-exp2` | `-DL32_MLA_EXP2=1` | E34 on the new default |
| `build-ling32-cgx` | `-DL32_MLA_KVCG=1 -DL32_MLA_EXP2=1` | E26 + E34 |
| `build-ling32-pp` | `-DL32_MLA_PP=1` | E37 |
| `build-ling32-pp2` | `-DL32_MLA_PP=2` | E37, out of phase from the first tile |
| `build-ling32-ppodd` | `-DL32_MLA_PP=1 -DL32_MLA_PPG=1` | E37 with even / odd groups |
| `build-ling32-ppcg` | `-DL32_MLA_PP=1 -DL32_MLA_KVCG=1` | E37 + E26 |
| `build-ling32-ppexact` | `-DL32_MLA_PP=1 -DL32_MLA_KVCG=1 -DL32_MLA_NOSELF=1` | every exact switch |
| `build-ling32-ppx` | `-DL32_MLA_PP=1 -DL32_MLA_EXP2=1` | E37 + E34 |
| `build-ling32-ppall` | `-DL32_MLA_PP=1 -DL32_MLA_KVCG=1 -DL32_MLA_NOSELF=1 -DL32_MLA_EXP2=1` | everything |

```sh
git -C . pull
git -C ../strata-run4 checkout -q 76a7332
cmake -S ../strata-run4/engine/src/ling32 -B ../strata-run4/build-ling32 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON \
      -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=1"
cmake --build ../strata-run4/build-ling32 --target ling32_mla_exp_test -j 2>&1 | tee results/control-build.log
# head as in section 5, then each sweep tree:
build() {   # build <name> "<flags>"
  cmake -S engine/src/ling32 -B build-ling32-$1 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 \
        -DCMAKE_CUDA_FLAGS="-Xptxas -v $2"
  cmake --build build-ling32-$1 --target ling32_mla_exp_test -j 2>&1 | tee results/$1-build.log
}
build kvsep0    "-DL32_MLA_KVSEP=0"
build kvcg      "-DL32_MLA_KVCG=1"
build noself    "-DL32_MLA_NOSELF=1"
build exp2      "-DL32_MLA_EXP2=1"
build cgx       "-DL32_MLA_KVCG=1 -DL32_MLA_EXP2=1"
build pp        "-DL32_MLA_PP=1"
build pp2       "-DL32_MLA_PP=2"
build ppodd     "-DL32_MLA_PP=1 -DL32_MLA_PPG=1"
build ppcg      "-DL32_MLA_PP=1 -DL32_MLA_KVCG=1"
build ppexact   "-DL32_MLA_PP=1 -DL32_MLA_KVCG=1 -DL32_MLA_NOSELF=1"
build ppx       "-DL32_MLA_PP=1 -DL32_MLA_EXP2=1"
build ppall     "-DL32_MLA_PP=1 -DL32_MLA_KVCG=1 -DL32_MLA_NOSELF=1 -DL32_MLA_EXP2=1"
```

**Expected STACK** (compiled here):

| Build | `<4, false>` | `<8, false>` |
| --- | ---: | ---: |
| head, control, `kvsep0`, `kvcg`, `noself`, `exp2`, `cgx` | 0 | 0 |
| `pp`, `pp2`, `ppodd`, `ppcg`, `ppexact`, `ppx`, `ppall` | 0 | 0 |

The opt-in SPLITX kernels spill as before (`<8, true>`: 80 B on head, 136 B with E37), which the gate does not cover. `ptxas`
reports "used 16 barriers" for the E37 kernels, because their barrier ids are registers. That is expected, and it does not limit
occupancy at one block per SM.

**Spill gate:** as before, run every build anyway, and list each build's STACK numbers in the README.

### Steps

Exactness. Byte-identical builds use `check` against `frag3.bin`. E34 builds use `check` against run 13's candidate
`frag13-exp2.bin`, which they must match byte for byte. That is the same gate E34 would use if it is approved.

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
C=docs/bench-results/2026-12-31-v100-claude-fixes-run13/results/frag13-exp2.bin
W4="env STRATA_L32_MLA_WARPS70=4"; W8="env STRATA_L32_MLA_WARPS70=8"
./build-ling32/ling32_mla_exp_test     check $G 2>&1 | tee results/head-auto-check.txt
$W4 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w4-check.txt
$W8 ./build-ling32/ling32_mla_exp_test check $G 2>&1 | tee results/head-w8-check.txt
STRATA_L32_MLA_FRAG=0   ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-staged-parity.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32/ling32_mla_exp_test 2>&1 | tee results/head-splitx-parity.txt
STRATA_L32_MLA_SPLITX=1 ./build-ling32-pp/ling32_mla_exp_test 2>&1 | tee results/pp-splitx-parity.txt   # E37 in <8, true>
for b in kvcg noself; do                                           # these change both shapes
  $W4 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w4-check.txt
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w8-check.txt
done
for b in kvsep0 pp pp2 ppodd ppcg ppexact; do                      # 8 warps only
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w8-check.txt
done
for b in exp2 cgx; do
  $W4 ./build-ling32-$b/ling32_mla_exp_test check $C 2>&1 | tee results/$b-w4-check13.txt
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $C 2>&1 | tee results/$b-w8-check13.txt
done
for b in ppx ppall; do
  $W8 ./build-ling32-$b/ling32_mla_exp_test check $C 2>&1 | tee results/$b-w8-check13.txt
done
$W4 ./build-ling32-ppall/ling32_mla_exp_test check $C 2>&1 | tee results/ppall-w4-check13.txt   # E38 + E26 + E34 on 4 warps
```

E37 is a new synchronisation scheme, so also run each `pp*` check **three more times** (a race shows up as a run-to-run
difference). Every repeat must pass:

```sh
for i in 1 2 3; do
  for b in pp pp2 ppodd ppexact; do
    $W8 ./build-ling32-$b/ling32_mla_exp_test check $G 2>&1 | tee results/$b-w8-check-rep$i.txt
  done
done
```

Main bench (N = 2,048; every line runs the automatic shape, which is 8 warps here):

```sh
for round in 1 2 3; do
  echo "=== control-w8 round $round"; $W8 ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round";       ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== head-w4 round $round";    $W4 ./build-ling32/ling32_mla_exp_test bench-only
  for b in kvsep0 kvcg noself exp2 cgx pp pp2 ppodd ppcg ppexact ppx ppall; do
    echo "=== $b round $round"; ./build-ling32-$b/ling32_mla_exp_test bench-only
  done
done 2>&1 | tee results/bench-run14.txt
```

Shape crossover again: the 8-warp kernel changed, so check the rule still picks the faster shape. Run it for head and for E37,
whose 8-warp kernel may move the crossover:

```sh
for round in 1 2; do
  for n in 128 256 384 512; do
    for b in head pp; do
      d=build-ling32; [ $b = head ] || d=build-ling32-$b
      echo "=== $b n=$n auto round $round"; ./$d/ling32_mla_exp_test bench-only n=$n slabs=4096
      echo "=== $b n=$n w4 round $round";   $W4 ./$d/ling32_mla_exp_test bench-only n=$n slabs=4096
      echo "=== $b n=$n w8 round $round";   $W8 ./$d/ling32_mla_exp_test bench-only n=$n slabs=4096
    done
  done
done 2>&1 | tee results/bench-run14-n.txt
```

(On Windows PowerShell, set `$env:STRATA_L32_MLA_WARPS70` before a forced line and remove it afterwards, as in runs 5 and 11-13.)

Sanitizers (section 7): racecheck, synccheck and memcheck on:

- head with `STRATA_L32_MLA_WARPS70=4` and `=8`. **Required**: the 8-warp default changed;
- `pp`, `pp2`, `ppodd` and `ppall` with `=8`. **Required**: E37 replaces the block barriers with named barriers. synccheck must
  report 0 errors, which also covers barrier misuse;
- `noself` with `=4`.

Name them `<build>-<w4|w8>-<racecheck|synccheck|memcheck>.txt`.

Nsight Compute (kernel `mla_exp_attn70_kernel<8, false>`, launch 5 as before): the metric script as `<line>-metrics.csv`, plus
`<line>.ncu-rep` and `<line>-source.csv`, for:

- **head**;
- the **fastest `pp*` line** (the key number is tensor pipe active, 56.9% in run 13);
- the **fastest line overall**, if it is neither.

### Pass criteria for run 14

1. stderr from head: `... 4 warps x 2 blocks / SM, 49152 B shared; 8 warps x 1 block / SM, 92160 B shared; shape auto)`. Every
   build except `kvsep0` reads the same. `kvsep0` reads 90112 B for 8 warps.
2. Every `check` file against `frag3.bin`, including every `pp*` repeat: every line `ok`, including the byte-identical lines.
3. Every `check13` file against `frag13-exp2.bin`: every line `ok`.
4. Parity files: staged passes; SPLITX tolerance lines pass for head and `pp`.
5. Every sanitizer file: racecheck 0 hazards, synccheck and memcheck 0 errors.
6. STACK as in the expected table (head `<4, false>` and `<8, false>` 0). **If head's `<8, false>` spills, stop and send the
   build logs.**
7. Bench: `head` matches `control-w8` within session drift (same code path). The rest is the sweep: nothing has to win.
8. Crossover: at each n, whether `auto` matches the faster shape, for head and for `pp`.

**If a `pp*` build hangs** (a deadlock would show as the test never finishing), stop it, note which build and which step, and
carry on with the rest. Synccheck on that build is the most useful file to send back.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run14/`:

- every build log and resources file (mark spilled builds, with their STACK numbers);
- every check, repeat, parity and sanitizer file;
- `bench-run14.txt` and `bench-run14-n.txt`;
- the profile files.

README in the section 11 format, with these tables:

- spill gate per build;
- main bench as medians per line and slab;
- crossover as medians per n, for auto, w4 and w8 of head and `pp`;
- the Nsight table (time, tensor pipe active, the stall reasons, as in run 13).

## 26. Fifteenth run: the final build

This is the last planned run. It has no sweep: one default build and the same build with the base-2 softmax get the full pass
(checks, sanitizers, bench, crossover, profile), against run 14's head as the control. Every build was compiled here first with the
same CUDA 12.8.93 `ptxas` and MSVC 14.44 as the V100 box.

### What run 14 found

Results are in `docs/bench-results/2027-01-01-v100-claude-fixes-run14/`.

- **Exact.** Every byte-identical check passed against `frag3.bin`, including the 12 ping-pong repeats. Every E34 build matched
  `frag13-exp2.bin` byte for byte.
- **Head** (separate K/V with late V loads as the default) matched the control: 38.19 against 38.18 ms at slab 4,096.
- **Ping-pong (E37): no gain.** Every variant was slower than head: `ppexact` 39.22, `pp` 39.28, `ppodd` 40.12, `pp2` 40.62. The
  tensor pipe stayed at 56.6% active (`ppall`), and the "no instruction" and long-scoreboard stalls went up. The groups do not
  settle half a phase apart: with only two warps per scheduler, one group's softmax cannot cover the other's MMAs.
- **`pp2` raced.** racecheck reported 120 errors: a write at line 1189 (`ld_k`'s K store) against reads at lines 1229-1230 (QK's K
  fragment loads). This is a real bug in the PP=2 variant, not a benign report. PP=2 skipped the loader group's K barrier on tile
  0, so one loader warp could store K(1) while another loader warp still read K(0). The checks passed only because the warps
  happened to run in step. E37 is removed in this build, so the bug goes with it.
- **E38 (`noself`):** 38.09 ms, 0.26% faster than head in every round (38.12 / 38.08 / 38.09 against 38.16 / 38.19). It is
  byte-identical and sanitizer-clean, so it is now the default.
- **L2-only K/V loads (`kvcg`):** 38.17, a wash on the separate-K/V layout. It stays off.
- **E34 (`exp2`):** 37.39 ms, -2.1%. `cgx` (with `kvcg`) 37.35, the fastest line, but `kvcg` adds nothing.
- **Shape rule:** `auto` picked the faster shape at every n, for head and for `pp`.

### What is new (commit `48f4dbc`)

| ID | Change |
| --- | --- |
| E38 | `L32_MLA_NOSELF` defaults to 1. `-DL32_MLA_NOSELF=0` restores the shuffles. |
| E37 | removed (the `L32_MLA_PP` and `L32_MLA_PPG` switches, the named-barrier helpers, the loader group's V copies). The kernels report "used 1 barriers" again. The code is in `a9d04e1`. |

Everything else is unchanged. Removing E37's dead code shifted the compiler's instruction order slightly in `<8, false>` (same
instructions, same count, a few dozen reordered). This run re-checks the final build instead of relying on run 14's results.

### Builds

| Build directory | Flags added to `CMAKE_CUDA_FLAGS` | What it measures |
| --- | --- | --- |
| `build-ling32` (head) | none | **the final default** (E30 + E36 + E38) |
| `build-ling32-exp2` | `-DL32_MLA_EXP2=1` | the final default plus E34, which stays an opt-in switch (the owner's decision): this verifies the switch |
| `../strata-run4/build-ling32` at `a9d04e1` | none | control: run 14's head |

```sh
git -C . pull
git -C ../strata-run4 checkout -q a9d04e1
cmake -S ../strata-run4/engine/src/ling32 -B ../strata-run4/build-ling32 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON \
      -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_FLAGS="-Xptxas -v"
cmake --build ../strata-run4/build-ling32 --target ling32_mla_exp_test -j 2>&1 | tee results/control-build.log
# head as in section 5, then:
cmake -S engine/src/ling32 -B build-ling32-exp2 -DCMAKE_BUILD_TYPE=Release -DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 \
      -DCMAKE_CUDA_FLAGS="-Xptxas -v -DL32_MLA_EXP2=1"
cmake --build build-ling32-exp2 --target ling32_mla_exp_test -j 2>&1 | tee results/exp2-build.log
```

**Expected STACK** (compiled here):

| Build | `<4, false>` | `<8, false>` | `<4, true>` | `<8, true>` |
| --- | ---: | ---: | ---: | ---: |
| head, `exp2`, control | 0 | 0 | 40 | 80 |

The SPLITX kernels (`<*, true>`) are opt-in and outside the gate, as before. All four kernels report "used 1 barriers".

### Steps

Exactness. Head against `frag3.bin`, `exp2` against `frag13-exp2.bin`, both byte for byte, on every shape:

```sh
G=docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin
C=docs/bench-results/2026-12-31-v100-claude-fixes-run13/results/frag13-exp2.bin
W4="env STRATA_L32_MLA_WARPS70=4"; W8="env STRATA_L32_MLA_WARPS70=8"
for b in head exp2; do
  d=build-ling32; [ $b = head ] || d=build-ling32-$b
  g=$G; [ $b = head ] || g=$C
  ./$d/ling32_mla_exp_test        2>&1 | tee results/$b-parity.txt        # default test: parity against the fp32 reference
  ./$d/ling32_mla_exp_test     check $g 2>&1 | tee results/$b-auto-check.txt
  $W4 ./$d/ling32_mla_exp_test check $g 2>&1 | tee results/$b-w4-check.txt
  $W8 ./$d/ling32_mla_exp_test check $g 2>&1 | tee results/$b-w8-check.txt
  STRATA_L32_MLA_FRAG=0   ./$d/ling32_mla_exp_test 2>&1 | tee results/$b-staged-parity.txt
  STRATA_L32_MLA_SPLITX=1 ./$d/ling32_mla_exp_test 2>&1 | tee results/$b-splitx-parity.txt
done
```

Main bench (N = 2,048), 3 rounds:

```sh
for round in 1 2 3; do
  echo "=== control round $round"; ../strata-run4/build-ling32/ling32_mla_exp_test bench-only
  echo "=== head round $round";    ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== head-w4 round $round"; $W4 ./build-ling32/ling32_mla_exp_test bench-only
  echo "=== exp2 round $round";    ./build-ling32-exp2/ling32_mla_exp_test bench-only
  echo "=== exp2-w4 round $round"; $W4 ./build-ling32-exp2/ling32_mla_exp_test bench-only
done 2>&1 | tee results/bench-run15.txt
```

Shape crossover for both builds, 2 rounds:

```sh
for round in 1 2; do
  for n in 128 256 384 512; do
    for b in head exp2; do
      d=build-ling32; [ $b = head ] || d=build-ling32-$b
      echo "=== $b n=$n auto round $round"; ./$d/ling32_mla_exp_test bench-only n=$n slabs=4096
      echo "=== $b n=$n w4 round $round";   $W4 ./$d/ling32_mla_exp_test bench-only n=$n slabs=4096
      echo "=== $b n=$n w8 round $round";   $W8 ./$d/ling32_mla_exp_test bench-only n=$n slabs=4096
    done
  done
done 2>&1 | tee results/bench-run15-n.txt
```

(On Windows PowerShell, set `$env:STRATA_L32_MLA_WARPS70` before a forced line and remove it afterwards, as in runs 5 and 11-14.)

Sanitizers (section 7): racecheck, synccheck and memcheck on head and `exp2`, each with `STRATA_L32_MLA_WARPS70=4` and `=8`
(12 files, named `<build>-<w4|w8>-<racecheck|synccheck|memcheck>.txt`). All are required: this is the build that ships.

Nsight Compute (kernel `mla_exp_attn70_kernel<8, false>`, launch 5 as before): the metric script as `<line>-metrics.csv`, plus
`<line>.ncu-rep` and `<line>-source.csv`, for head and `exp2`.

### End-to-end model timing

Every number so far times one attention call. This step times the real model: prefill and decode at 2K, 8K and 16K prompt
tokens, and the GPU time of each prefill split by section (embedding, KDA, MLA projections, **MLA attention**, MoE experts,
lm_head). That shows what share of a real prefill the MLA attention is, and so how much any further attention work can still gain.

**On a V100 the model does not use the expanded-MLA kernel unless asked.** The runner switches it on by default only on sm_80
and newer. On sm_70 prefill uses the scalar latent-attention kernel, unless the run passes `--mla-prefill expanded`. The script
times both, and says how far the outputs move between them (the two forms sum in a different order, so they are not
bit-identical).

Requirements: the Ling-3.2-Air `.strata` file on the box, and Python 3 (standard library only). Build the runner in both trees
(the first build of `strata-ling32` compiles the whole engine and takes a while):

```sh
cmake --build build-ling32      --target strata-ling32 -j 2>&1 | tee results/runner-build.log
cmake --build build-ling32-exp2 --target strata-ling32 -j 2>&1 | tee results/runner-exp2-build.log
MODEL=/path/to/Ling-3.2-Air.strata
python -I engine/tests/ling32/ling32_v100_model_bench.py build-ling32/Release/strata-ling32.exe $MODEL results/model-bench \
       --alt exp2=build-ling32-exp2/Release/strata-ling32.exe 2>&1 | tee results/model-bench.txt
```

(The `Release/` directory is MSVC's. A single-config generator puts the runner directly in the build directory.)

What it runs, three legs with two passes each (one model load per pass, six in all):

| Leg | Runner | MLA prefill |
| --- | --- | --- |
| `absorbed` | head | the sm_70 default: the scalar latent-attention kernel |
| `expanded` | head | `--mla-prefill expanded`: the fragment kernel from this work |
| `exp2` | the `exp2` tree | `--mla-prefill expanded` with the base-2 softmax |

- **Timing pass:** a warm-up prompt, then each length twice (median), each followed by 32 greedy decode steps.
- **Profile pass:** each length once with `--profile`, with no decode.

Every job dumps its last-position logits, and the script checks them:
- repeats of a leg must be bit-identical, and the profile pass must match the timing pass;
- for `expanded` and `exp2` against `absorbed`, it reports the largest logit difference, whether the top token agrees, and how
  many generated ids agree.

It also checks that the expanded legs printed the fragment-kernel line, so the expanded form really ran.

By default the prompts are pseudo-random token ids, which is fine for timing but routes the experts differently from real text. If
you have a tokenized text prompt, pass it with `--tokens ids.txt` and it is tiled to each length. If 16K does not fit, use
`--lens 2048,8192`.

Optional, if Nsight Systems is installed: split the kernel bench's 38 ms by kernel (projection, rope, attention, final merge):

```sh
nsys profile -o results/bench-nsys --force-overwrite true --stats=true ./build-ling32/ling32_mla_exp_test bench-only slabs=4096 \
     2>&1 | tee results/bench-nsys.txt
```

### Pass criteria for run 15

1. stderr from both builds: `... 4 warps x 2 blocks / SM, 49152 B shared; 8 warps x 1 block / SM, 92160 B shared; shape auto)`.
2. Head: the default test passes, and every line of every `check` file against `frag3.bin` is `ok`.
3. `exp2`: the default test passes (2e-5 tolerance), and every line of every `check` file against `frag13-exp2.bin` is `ok`.
4. Staged and SPLITX parity pass for both.
5. All 12 sanitizer files: racecheck 0 hazards, synccheck and memcheck 0 errors.
6. STACK as in the table (`<4, false>` and `<8, false>` 0). **If either spills, stop and send the build logs.**
7. Bench: head is at or below the control (expected about 0.25% faster, from E38). `exp2` about 2% below head.
8. Crossover: at each n, whether `auto` matches the faster shape, for both builds.
9. Model timing: `summary.md` ends in **PASS** (every leg ran, no NaN, repeats bit-identical, the expanded legs ran the fragment
   kernel). The top token at each length should agree between `expanded` and `absorbed`. If it does not, report it: it is not a
   gate, but it matters before the expanded form becomes the sm_70 default.

### What to send back

Put the files in `docs/bench-results/<yyyy-mm-dd>-v100-claude-fixes-run15/`:

- the three build logs and resources files;
- every parity, check and sanitizer file;
- `bench-run15.txt` and `bench-run15-n.txt`;
- the profile files;
- from `results/model-bench/`: `summary.md`, `summary.json` and the six `*.log` files, plus `model-bench.txt`. **Leave out the
  per-pass directories**: they hold the logit dumps, about 25 MB;
- `bench-nsys.txt`, if you ran it.

README in the section 11 format, with these tables:

- spill gate per build;
- the pass criteria, each marked met or not;
- main bench as medians per line and slab;
- crossover as medians per n, for auto, w4 and w8 of both builds;
- the Nsight table (time, tensor pipe active, the stall reasons, as in run 14);
- the model timing: the prefill / decode table, and the section table for `absorbed` and `expanded` at 16K, copied from
  `summary.md`.
