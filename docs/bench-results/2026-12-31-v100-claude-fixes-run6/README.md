# V100 results for Claude-Fixes (run 6)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, Nsight Systems 2024.6.2.225, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (UAC lock, same box and task as runs 1-5)
- Head commit tested (git rev-parse --short HEAD): d0bdf96fa tip incl. E18 + E19 (75c8f95)
- Trees: head = Claude-Fixes tip (E18 Q planes in tile order + E19 O state through shared memory, 4-warp default); control = `../strata-run4` at 4095de4 (run 4's head); control 2 = `../strata-run5` at f128998 with `STRATA_L32_MLA_WARPS70=4`. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Kernel line (stderr)
- default (4-warp, E18+E19): `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM)`
- staged (`STRATA_L32_MLA_FRAG=0`): `staged kernel (STRATA_L32_MLA_FRAG=0)`

## Build (section 5)
- Builds: head ok, run4 tree ok, run5 tree ok (`-Xptxas -v` in the logs)
- Head sm_70 fragment kernels: `<4, false>` REG 255 STACK 0 LOCAL 0 (gate met, 48,384 B dynamic shared); `<4, true>` 255/16/0; `<8, false>` 255/0/0; `<8, true>` 255/0/0 (E17's shape no longer spills either).

## Exactness (section 6)
- head-w4-check.txt: **PASS (0 failures)** — every line ok including all 7 byte-identical lines against run 4's fragment golden. E18's tile-order Q planes and E19's shared-memory O staging did not move a bit.
- head-w8-check.txt: PASS (0 failures) — same on the 8-warp shape.
- head-staged-parity.txt: PASS (0 failures).

## Sanitizers (section 7, default 4-warp kernel)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3)
| Slab | run4 tree (control) | run5 tree w4 (control) | head (E18+E19) | head TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 60.36 | 60.35 | **49.80** | 38.8 |
| 2048 | 58.19 | 58.20 | **47.93** | 40.3 |
| 4096 | 57.76 | 57.73 | **47.74** | 40.4 |

Head is ~17% faster than both control trees at every slab (criterion 5 met). The two control trees bench identically to 0.05 ms of each other.

## The run-4-vs-run-5 "4-warp drift" (criterion: explain it)
`run4-attn70-w4.sass` vs `run5-attn70-w4.sass` (the `<4,false>` function from each tree): **4096 instructions each, 0 diffs after register renaming**. Same code, yet run 4's session recorded 55.8 ms where today both old trees read 57.8. So the drift is session/environment variance, not a code-generation change — and E18+E19's gain (57.8 → 47.8) is far outside that noise band.

## Nsight Compute, mla_exp_attn70_kernel<4,false>, launch 5 (`head-metrics.csv`)
| Counter | Head E18+E19 (run 6) | run 5 4-warp |
| --- | ---: | ---: |
| time (us) | 2,764.0 | 3,458.4 |
| tensor pipe active % | 42.21 | 33.82 |
| HMMA instructions | 251,658,240 | 251,658,240 |
| achieved occupancy % | 12.43 | 12.47 |
| dynamic shared memory / block | 48,384 | 48,384 |
| stall: long scoreboard % | 15.05 | 16.93 |
| stall: wait % | 19.05 | 15.04 |
| stall: short scoreboard % | 10.89 | 14.02 |
| stall: MIO throttle % | 10.56 | 13.40 |
| stall: barrier % | 2.60 | 2.06 |
| L2 hit rate % | 91.10 | 89.57 |
| DRAM throughput % of peak | 9.92 | 15.24 |

Criterion 6: long-scoreboard 15.05% < run 5's 16.9%, and in the source export (`head-source.csv`, 144,882 stall samples) `stall_lg` is **1,180 samples = 0.8%**, against 15.3% in run 5's 8-warp source export — the tile-order Q planes collapsed the global-load throttle exactly as predicted. `stall_long_sb` share in the source export: 15.3%. `wait` is now the leading stall (19.05%): with global traffic mostly gone, the kernel is back to plain MMA dependency chains.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
