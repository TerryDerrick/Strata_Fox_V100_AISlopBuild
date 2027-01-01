# V100 results for Claude-Fixes (run 10)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (re-locked at the start of this session; it had drifted to 1530 after run 9's `-rgc`)
- Head commit tested (git rev-parse --short HEAD): 1f8e439 (E25 branch-free softmax + E23b default-off early K)
- Trees: head = `build-ling32` (E25 alone, KEARLY default 0 = run 9's head + E25); control = `../strata-run4` at a065614 with `-DL32_MLA_KEARLY=0` (run 9's head, same session); sweep builds kearly2/kearly3 (dropped by spill gate) and kearly6pv2. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Spill gate
| Build | `<4, false>` | Gate |
| --- | --- | --- |
| head | 255 REG / **STACK 0** / LOCAL 0 (gate met) | pass |
| kearly6pv2 | 255 / **STACK 0** / 0 | pass — took part in checks + bench |
| kearly2 | 255 / STACK 32 / 0 | **dropped** (spills) |
| kearly3 | 255 / STACK 40 / 0 | **dropped** (spills) |
| control (a065614, KEARLY=0) | 255 / STACK 0 / 0 | reference |

SPLITX `<4, true>` variants (reported only): head 64, kearly6pv2 164.

## Kernel line (stderr)
- head: `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM, 49152 B shared)` — criterion 1 met exactly.

## Exactness (section 6)
- head-w4-check.txt: **PASS (0 failures)** — every line ok including byte-identical (E25's branch-free softmax stores the same values: `expf(-inf)` = +0).
- head-w8-check.txt: PASS (0 failures). head-staged-parity.txt: PASS (0 failures). head-splitx-parity.txt: PASS (0 failures). kearly6pv2-check.txt: PASS (0 failures).

## Sanitizers (section 7)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors. (kearly6pv2 did not beat head, so no extra racecheck was required.)

## Bench (section 8, median of 3)
| Slab | run9 head (control) | head E25 | kearly6pv2 | head TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 45.46 | **42.50** | 44.18 | 45.5 |
| 2048 | 44.39 | **41.53** | 43.22 | 46.5 |
| 4096 | 44.64 | **41.95** | 44.38 | 46.2 |

Criterion 6 met: head is faster at every slab (~6.5%) — E25 alone is the biggest single-step win of the series. No early-K sweep count beat head (the default 0 stays best; kearly6pv2 helps slightly over its own base but not past E25 alone).

## Nsight Compute, mla_exp_attn70_kernel<4,false>, launch 5, head (fastest) build (`head-metrics.csv`)
| Counter | E25 (run 10) | run 9 head |
| --- | ---: | ---: |
| time (us) | 2,294.6 | 2,485.6 |
| tensor pipe active % | 52.46 | 47.57 |
| achieved occupancy % | 12.47 | 12.47 |
| dynamic shared memory / block | 49,152 | 49,152 |
| shared load bank conflicts | 443,635 | 412,973 |
| stall: wait % | 17.97 | 20.36 |
| stall: branch resolving % | 0.29 | — |
| stall: no instruction % | 6.91 | — |
| stall: not selected % | 10.21 | — |
| stall: long scoreboard % | 11.35 | 9.60 |
| stall: MIO throttle % | 6.00 | 5.28 |
| L2 hit rate % | 87.56 | 90.96 |

Criterion 7 met: the source export (117,087 stall samples) has **no BSSY/BSYNC/BRA rows at all** around the softmax, branch-resolving is 0.29% of samples, and the branch-era overhead is gone — total stall samples fell from run 9's 128,485 and tensor-pipe activity reached 52.5%, a new session high. `wait` (18%) and long-scoreboard (11.4%) remain; the softmax branch removal is fully banked.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
