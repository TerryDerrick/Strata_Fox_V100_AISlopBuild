# V100 results for Claude-Fixes (run 7)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (same box and lock task as runs 1-6)
- Head commit tested (git rev-parse --short HEAD): 16bddfd (E20 first Q k-steps in shared memory + WMMA layout dump)
- Trees: head = Claude-Fixes tip; control = `../strata-run4` at d0bdf96 (run 6's head, same-session reference). Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Kernel line (stderr)
- default (4-warp): `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM)`
- staged (`STRATA_L32_MLA_FRAG=0`): `staged kernel (STRATA_L32_MLA_FRAG=0)`

## Build (section 5)
- Builds: head ok, run4 control ok (`-Xptxas -v` in the logs)
- Head sm_70 fragment kernels: `<4, false>` REG 255 STACK 0 LOCAL 0 (gate met), 48,384 B dynamic shared; `<4, true>` 255/16/0; `<8, false>` 255/0/0; `<8, true>` 255/0/0.

## WMMA layout dump (`wmma-layout.txt`, criterion 7)
Five tables, 32 lanes each (160 lane rows): matrix_a row/col major and matrix_b row/col major (16 elements per lane), accumulator row_major store (8 per lane). The accumulator table matches the probe's `acc_r/acc_c` map (lines 771-772 of ling32_mla_exp.cu) exactly — e.g. lane 0: (0,0)(0,1)(2,0)(2,1)(0,4)(0,5)(2,4)(2,5).

## Exactness (section 6)
- head-w4-check.txt: PASS (0 failures) — every line ok including all byte-identical lines. E20 (Q tiles now hold k-steps 0..4, not 7..11) did not move a bit.
- head-w8-check.txt: PASS (0 failures).
- head-staged-parity.txt: PASS (0 failures).

## Sanitizers (section 7)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3)
| Slab | run6 head (control) | head E20 | head TFLOP/s |
| ---: | ---: | ---: | ---: |
| 1024 | 49.74 | **49.28** | 39.2 |
| 2048 | 47.93 | **47.36** | 40.8 |
| 4096 | 47.73 | **47.11** | 41.0 |

Head is faster than run 6's head at every slab (criterion 5 met) — ~0.9-1.3%, the "a few percent" the doc expected for moving Q's *first* k-steps into shared memory.

## Nsight Compute, mla_exp_attn70_kernel<4,false>, launch 5 (`head-metrics.csv`)
| Counter | E20 (run 7) | run 6 head |
| --- | ---: | ---: |
| time (us) | 2,709.0 | 2,764.0 |
| tensor pipe active % | 43.38 | 42.21 |
| achieved occupancy % | 12.49 | 12.43 |
| dynamic shared memory / block | 48,384 | 48,384 |
| stall: wait % | 18.99 | 19.05 |
| stall: long scoreboard % | 10.17 | 15.05 |
| stall: short scoreboard % | 12.91 | 10.89 |
| stall: MIO throttle % | 13.67 | 10.56 |
| stall: barrier % | 2.93 | 2.60 |
| L2 hit rate % | 90.49 | 91.10 |
| DRAM throughput % of peak | 9.26 | 9.92 |

Criterion 6 in the source export (`head-source.csv`, 142,433 stall samples): `stall_long_sb` = 15,065 samples = **10.6%**, down from run 6's 15.3% — QK's first MMAs now start on shared-memory Q while the global Q loads land. `stall_lg` holds at 0.7% (1,031). `wait` (19%) and `mio_throttle` + `short_sb` (~26%, the P·V fragment traffic) are now the top costs, exactly what the layout dump is groundwork for (E11 P in registers, swizzled K/V tiles).

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
