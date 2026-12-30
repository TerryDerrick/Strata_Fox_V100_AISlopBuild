# V100 results for Claude-Fixes (run 4)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1530 / 1530 MHz (same box, UAC lock as runs 1-3)
- Head commit tested (git rev-parse --short HEAD): 4095de4bc (E5b on top of run 3's tip)
- Trees: run 3 head = 1e54cc6 (`../strata-run3`, golden source + bench reference); head = Claude-Fixes tip (E5b, QSM default 5); head built with `-DL32_MLA_QSM=0` in `build-ling32-qsm0` for the A/B split.

## Kernel line (stderr)
- fragment runs: `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 2 blocks / SM)`
- staged runs: `ling32: sm_70 expanded-MLA attention: staged kernel (STRATA_L32_MLA_FRAG=0)`

## Build (section 5)
- Builds: run3 tree ok, head ok, head-qsm0 ok (`-Xptxas -v` in the logs)
- Head sm_70 kernels: `mla_exp_attn70_kernel<false>` REG 255 STACK 0 LOCAL 0 (gate met); `<true>` REG 255 STACK 24 LOCAL 0 (reported); `attn70` dynamic shared memory **48,384 B** per block (run-3 fragment: 43,264 B) — still 2 blocks per SM.

## Exactness (section 6)
- run3-frag-parity.txt: run 3's fragment kernel wrote its golden (exit 0).
- head-check.txt: **PASS (0 failures)** — every line ok, including all 7 byte-identical lines against run 3's fragment golden. E5b did not move a bit; the ULP-level FAILs run 3 showed against the *staged* golden are gone because the golden here is the fragment kernel's own output.
- head-staged-parity.txt: PASS (0 failures) — staged kernel untouched.

## Sanitizers (section 7)
- racecheck (fragment kernel): `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3, run-3 fragment / head E5b / head QSM=0)
| Slab | Run-3 frag ms | Head E5b (QSM=5) ms | Head E5b TFLOP/s | QSM=0 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 67.01 | 57.88 | 33.4 | 65.83 |
| 2048 | 65.53 | 55.91 | 34.6 | 64.20 |
| 4096 | 66.22 | 55.80 | 34.6 | 64.60 |

E5b is ~16% faster than run 3's fragment kernel on every slab (criterion 6 met). The QSM=0 column splits the gain: with all of Q back in global memory the kernel is only ~2% faster than run 3, so essentially the whole win comes from the 5 Q k-steps in shared memory, not from the V-into-K move.

## Nsight Compute, mla_exp_attn70_kernel, launch 5 (section 14 metric list)
`--kernel-name regex:mla_exp_attn70_kernel --launch-skip 4 --launch-count 1`, --clock-control none; run-3 fragment column for comparison:

| Counter | E5b (run 4) | Fragment (run 3) |
| --- | ---: | ---: |
| time (us) | 3,841.4 | 3,930.0 |
| tensor pipe active % | 34.24 | 28.46 |
| HMMA instructions | 251,658,240 | 251,658,240 |
| achieved occupancy % | 12.45 | 12.42 |
| occupancy limit (registers / shared mem) | 2 blocks / 2 blocks | 2 blocks / 2 blocks |
| dynamic shared memory / block | 48,384 | 43,264 |
| stall: long scoreboard % | 16.46 | 23.70 |
| stall: wait % | 15.25 | 12.80 |
| stall: MIO throttle % | 13.79 | 11.39 |
| stall: short scoreboard % | 14.35 | 12.61 |
| stall: barrier % | 2.13 | 2.08 |
| shared load bank conflicts | 48,433,541 | 37,870,314 |
| shared load wavefronts | 147,065,893 | 126,001,847 |
| L2 hit rate % | 89.09 | 72.11 |
| DRAM throughput % of peak | 13.21 | 46.94 |

Criterion 6 read: shared-memory limit still 2 blocks; DRAM throughput 13.21% (was 46.94%), long-scoreboard stall 16.46% (was 23.70%), L2 hit rate 89.09% (was 72.11%) — all three moved the right way. The kernel is back to dependency-latency bound (wait/short-scoreboard now co-lead with long-scoreboard); bank conflicts and shared wavefronts rose with the Q-tile shared loads, as expected.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
