# V100 results for Claude-Fixes (run 8)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (same box and lock task as runs 1-7)
- Head commit tested (git rev-parse --short HEAD): 2ebbdff5 (E11 P in registers + E21 conflict-free loads) on top of fca8cfa (docs)
- Trees: head = Claude-Fixes tip; control = `../strata-run4` at 16bddfd (run 7's head, same-session reference). Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Kernel line (stderr)
- default (4-warp): `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM)` — the matrix_a map check passed too (no staged fallback).

## Build (section 5)
- Builds: head ok, run7 control ok (`-Xptxas -v` in the logs)
- Head sm_70 fragment kernels: `<4, false>` REG 255 STACK 0 LOCAL 0 (gate met, 48,384 B dynamic shared); `<4, true>` 255/80/0 (reported — SPLITX now spills more with P in registers); `<8, false>` 255/0/0; `<8, true>` 255/0/0.

## Exactness (section 6)
- head-w4-check.txt: **PASS (0 failures)** — every line ok including byte-identical. The operand swap (P as matrix_a) did not move a bit, so no re-baseline and no `-DL32_MLA_PREG=0` fallback was needed.
- head-w8-check.txt: PASS (0 failures).
- head-staged-parity.txt: PASS (0 failures). head-splitx-parity.txt: PASS (0 failures).

## Sanitizers (section 7)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3)
| Slab | run7 head (control) | head E11+E21 | head TFLOP/s |
| ---: | ---: | ---: | ---: |
| 1024 | 49.26 | **46.11** | 41.9 |
| 2048 | 47.29 | **44.37** | 43.6 |
| 4096 | 47.14 | **44.53** | 43.4 |

Head is faster at every slab (criterion 6 met): ~6% over run 7. Cumulative vs the original base (89.7 ms): expanded prefill now takes 50% of the time, ~2.0x.

## Nsight Compute, mla_exp_attn70_kernel<4,false>, launch 5 (`head-metrics.csv`)
| Counter | E11+E21 (run 8) | run 7 head |
| --- | ---: | ---: |
| time (us) | 2,513.4 | 2,709.0 |
| tensor pipe active % | 46.83 | 43.38 |
| achieved occupancy % | 12.49 | 12.49 |
| dynamic shared memory / block | 48,384 | 48,384 |
| shared load bank conflicts | 3,542,055 | 49,170,687 |
| shared load wavefronts | 98,440,593 | 148,334,477 |
| stall: wait % | 19.31 | 18.99 |
| stall: MIO throttle % | 5.58 | 13.67 |
| stall: short scoreboard % | 9.50 | 12.91 |
| stall: long scoreboard % | 13.32 | 10.17 |
| stall: barrier % | 2.37 | 2.93 |
| L2 hit rate % | 88.06 | 90.49 |
| DRAM throughput % of peak | 11.78 | 9.26 |

Criterion 7 met: bank conflicts fell 14x (P stopped round-tripping through shared memory; the 144-half V stride and E21's rotated Q tiles are conflict-free), and MIO throttle fell 13.7% → 5.6% (source export: mio 7,373 of 131,089 samples = 5.6%, short_sb 9.8%). `wait` (19.3%, MMA dependency chains) is now by far the top stall, with long-scoreboard 13.3% second.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
