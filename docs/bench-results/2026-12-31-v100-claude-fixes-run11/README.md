# V100 results for Claude-Fixes (run 11)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (re-locked at the start of this session; it had drifted to 1530)
- Head commit tested (git rev-parse --short HEAD): 66c16f3 (8-warp kQSM 8 + E26 L2-only K/V + E27 interleave sweep switches)
- Trees: head = `build-ling32` (4-warp line is run 10's code + the 8-warp shape change); sweeps `build-ling32-kpref8`, `-kvcg`, `-ilv4`. No control tree needed (head-w4 is the reference). Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Spill gate
| Build | `<4,false>` | `<8,false>` | Gate |
| --- | --- | --- | --- |
| head | 255 / **STACK 0** | 255 / STACK 16 | head-w4 line passes; **head-w8 dropped** |
| kpref8 | — | 255 / **STACK 0** | passes (the prefetch build is the one that fits) |
| kvcg | 255 / **STACK 0** | 255 / STACK 16 | kvcg-w4 passes; kvcg-w8 dropped |
| ilv4 | 255 / **STACK 0** | 255 / STACK 16 | ilv4-w4 passes |

Default `<8,true>` (SPLITX) lines reported only: head 28, kpref8 52.

## Kernel line (stderr)
- head w8: `fragment kernel (accumulator layout probe ok, 8 warps x 1 block / SM, 90112 B shared)` — criterion 1 met exactly.
- head w4: `4 warps x 2 blocks / SM, 49152 B shared` (unchanged from run 10).

## Exactness (section 6)
- head-w4, head-w8, kpref8-w8, kvcg-w4, kvcg-w8, ilv4-w4: **all PASS (0 failures)** — every line ok including byte-identical.
- head-staged-parity.txt: PASS (0 failures). head-splitx-parity.txt: PASS (0 failures).

## Sanitizers (section 7)
- 4 warps: racecheck `0 hazards displayed (0 errors, 0 warnings)`. 8 warps: racecheck `0 hazards (0 errors, 0 warnings)`. synccheck/memcheck: 0 errors on both shapes.

## Bench (section 8, median of 3)
| Line | 1024 | 2048 | 4096 | 4096 TFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| head-w4 (reference) | 42.56 | 41.58 | 42.00 | 46.1 |
| head-w8 (dropped by gate) | 43.13 | 41.14 | 40.63 | — |
| **kpref8-w8** | **42.34** | **40.17** | **39.75** | 48.7 |
| kvcg-w4 | 42.66 | 41.63 | 41.87 | 46.2 |
| ilv4-w4 | 42.59 | 41.56 | 41.97 | 46.1 |

The sweep found a winner: **kpref8-w8 beats head-w4 at every slab** — 5.4% at 4096 (39.75 vs 42.00 ms). The 8-warp shape pays off once the K prefetch fits (run 5's shape spilled; kQSM 8 + prefetch does not). kvcg-w4 is a wash (~0.1% at 4096, within drift); ilv4-w4 is indistinguishable from reference — the interleave's 16 extra registers just displace other values.

## Nsight Compute, mla_exp_attn70_kernel<8,false> (kpref8-w8, fastest at 4096), launch 5 (`kpref8-w8-metrics.csv`)
| Counter | kpref8-w8 (run 11) | run 10 head-w4 |
| --- | ---: | ---: |
| time (us) | 2,260.9 | 2,294.6 |
| tensor pipe active % | 52.23 | 52.46 |
| achieved occupancy % | 12.50 (1 block/SM) | 12.47 (2 blocks/SM) |
| dynamic shared memory / block | 90,112 | 49,152 |
| shared load bank conflicts | 361,800 | 443,635 |
| stall: wait % | 16.18 | 17.97 |
| stall: long scoreboard % | 5.63 | 11.35 |
| stall: no instruction % | 3.43 | 6.91 |
| stall: barrier % | 5.75 | 2.66 |
| L2 hit rate % | 90.02 | 87.56 |
| DRAM throughput % of peak | 7.86 | 11.40 |

Source export (117,383 stall samples): long-scoreboard 5.6% — the 8-warp shape's loop-top K latency is now half the rows per tile and the prefetch covers it; `no_inst` 3.4% (fewer loop bodies per row). Barrier rose 2.7% → 5.8%, the expected cost of one block per SM covering nothing. Q's 8 shared k-steps (kQSM 8) cut the global-Q waits to 6.3% (`stall_lg`).

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
