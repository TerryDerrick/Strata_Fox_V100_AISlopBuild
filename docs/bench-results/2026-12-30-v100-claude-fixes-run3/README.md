# V100 results for Claude-Fixes (run 3)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, Nsight Systems 2024.6.2.225, compute-sanitizer 12.8.55
- Clocks locked at: SM 1530 / 1530 MHz (same box, UAC lock as runs 1-2)
- Head commit tested (git rev-parse --short HEAD): 1e54cc6a0 (C8 + E10/C3/E5 fragment kernel + docs)
- Trees: base = 9b56e50 + cherry-picked C7 (8a67f75) + `docs/patches/c8-pre-b1.patch` + branch test harness; head = Claude-Fixes tip. No mid tree this run.

## Kernel line (stderr)
- fragment runs: `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 2 blocks / SM)`
- staged runs: `ling32: sm_70 expanded-MLA attention: staged kernel (STRATA_L32_MLA_FRAG=0)`

## Build (section 5)
- Builds: base ok, head ok (`-Xptxas -v` in the logs)
- Head sm_70 kernels: `mla_exp_attn70_kernel<false>` REG 255 STACK 0 LOCAL 0 (gate met); `<true>` REG 255 STACK 16 LOCAL 0 (reported); staged `<4,0>` 255/0/0, `<4,1>` 255/32/0; `attn70` dynamic shared memory 43,264 B per block (was 97,280); probe70 36 regs / static shm 3,072 B.

## Exactness (section 6)
- base-parity.txt: PASS (0 failures) — every expanded-vs-absorbed line now ok at 1.34e-07 .. 3.34e-06 (C8 removed the 256x plane-scale error; the old ~1e3 gap is gone).
- base-recheck.txt: PASS — base reproduces its own golden byte for byte.
- head-staged-check.txt (FRAG=0): PASS (0 failures) — all 7 byte-identical ok AND tolerance ok (2.15e-06 .. 3.34e-06). The eleven identical commits + C8 hold.
- head-frag-check.txt (default): exit 1 with exactly 7 FAILs, all of them the expected ULP-level byte-identical lines; every tolerance line ok and bracket values within a few ULP of the staged ones (1.86e-07 vs 1.79e-07, 1.38e-07 vs 1.34e-07, 1.49e-07 vs 1.64e-07; identical elsewhere).
- head-frag-splitx-parity.txt: exit 0, bracket values identical to the frag check — SPLITX no longer matters now the scale is right.

## Sanitizers (section 7)
- racecheck (fragment kernel): `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3, base / head staged / head fragment)
| Slab | Base ms | Head staged ms | Head fragment ms | Frag TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 92.37 | 72.08 | 67.17 | 28.7 |
| 2048 | 90.52 | 70.42 | 65.67 | 29.4 |
| 4096 | 89.67 | 69.88 | 66.38 | 29.0 |

Fragment faster than staged on every slab (run-2 gate kept: fragment 66.4 vs staged 69.9 at 4096).

## Nsight Compute, mla_exp_attn70_kernel, launch 5 (section 9.2)
`--kernel-name regex:mla_exp_attn70_kernel --launch-skip 4 --launch-count 1`, --clock-control none; run-2 staged column for comparison:

| Counter | Fragment (run 3) | Staged (run 2) |
| --- | ---: | ---: |
| time (us) | 3,930.0 | 4,277.3 |
| tensor pipe active % | 28.46 | 25.03 |
| HMMA instructions | 251,658,240 | 251,658,240 |
| achieved occupancy % | 12.42 | 6.25 |
| occupancy limit (registers / shared mem) | 2 blocks / 2 blocks | 2 blocks / 1 block |
| dynamic shared memory / block | 43,264 | 97,280 |
| stall: long scoreboard % | 23.70 | 5.77 |
| stall: wait % | 12.80 | 22.96 |
| stall: MIO throttle % | 11.39 | 20.73 |
| stall: short scoreboard % | 12.61 | 8.57 |
| stall: barrier % | 2.08 | 1.45 |
| shared load bank conflicts | 37,870,314 | 113,246,208 |
| shared load wavefronts | 126,001,847 | 247,463,936 |
| L2 hit rate % | 72.11 | 93.93 |
| DRAM throughput % of peak | 46.94 | 4.24 |

Criterion 6 read: shared-memory limit now 2 blocks, achieved occupancy 12.42% (> 6.25%), tensor pipe 28.46% (> 25%). The profile changed shape: with E5's global hi/lo Q planes, long-scoreboard (global-load latency, 23.7%) is now the leading stall, DRAM throughput jumped 4.2 to 46.9% and L2 hit fell 93.9 to 72.1% — the kernel is now partly global-memory-latency bound rather than pure dependency-latency.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.

## Anything unexpected
1. Everything the run-3 criteria asked for: base/head exactness now PASS end to end; C8 fixed the wrong-output root cause found in run 2.
2. The fragment kernel trades the old shared-memory pressure for global-load latency (long scoreboard 23.7% is the new leading stall); still, it is faster everywhere.
