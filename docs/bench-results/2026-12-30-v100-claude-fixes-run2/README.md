# V100 results for Claude-Fixes (run 2)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, Nsight Systems 2024.6.2.225, compute-sanitizer 12.8.55
- Clocks locked at (see run-1 gpu-state.txt): SM 1530 / 1530 MHz (locked via UAC for this run; same box as run 1)
- Head commit tested (git rev-parse --short HEAD): 6a9b4ad95 (C7 + C4a + E9a + E9b + C6 + both docs commits)
- Trees: base = 9b56e50 + cherry-picked C7 (8a67f75) + branch test harness; mid = 147b01f (run-1 head + C7) + harness; head = Claude-Fixes tip. Same PowerShell/MSVC adaptations as run 1 (cuda-tools mirror, elevated ncu).

## Build (section 5)
- Builds: base ok, mid ok, head ok (same flags as run 1, `-Xptxas -v` in the log)
- mla_exp_attn_kernel<4>, sm_70: base REG 254 STACK 0 LOCAL 0 | head REG 255 STACK 0 LOCAL 0 (gate met, no fallback build needed; proj 188, rope 26, final 17)
- The SPLITX instance `<4, true>` (reported, not gated): REG 255 STACK 32 LOCAL 0 — the E9b chain copies keep a 32 B per-thread array in local memory on this kernel; it does not affect the default path.

## Exactness (section 6)
- base-parity.txt: all 7 expanded-vs-absorbed tolerance lines still FAIL, but now with the SAME deterministic numbers at base and at head (1.18e+03 / 1.18e+03 / 1.11e+03 / 1.03e+03 / 934 / 1.41e+03 / 1.28e+03; no NaN anywhere).
- base-recheck.txt: PASS — base reproduces its own golden byte-for-byte on all 7 cases. C7 fixed the nondeterminism.
- head-check.txt: PASS on the gate — all 7 byte-identical lines ok (all eleven "identical" commits hold on this box). The remaining gap vs the fp32 absorbed reference is a stable ~1e2–1e3-scale error, not the 1e-5..1e-3 band the run-2 note expected, so it is reported as-is: the sm_70 expanded path still disagrees with the absorbed scalar reference on every case, deterministically.

## Sanitizers (section 7)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)` — was 100 hazards / 10M errors at run 1. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8 with mid, median of 3)
| Slab | Base ms | Mid ms | Head ms | Head TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 92.42 | 74.81 | 72.20 | 26.7 |
| 2048 | 90.54 | 73.28 | 70.68 | 27.2 |
| 4096 | 89.60 | 72.66 | 70.02 | 27.5 |

Head is faster than mid on every slab (the phase-2 batch adds ~2.3–2.6 ms of the run-1 head gain's share on top of C7).

## SPLITX (E9b)
- head-splitx-parity.txt: bracket values identical to head-check (1.18e+03 ... 1.28e+03) — no better, no worse, on this box.
- head-splitx-bench.txt: 73.60 / 71.68 / 71.06 ms (slab 1024/2048/4096) — slightly SLOWER than the default path's 72.20 / 70.68 / 70.02; SPLITX does not help the V100 here.

## Kernel time split (section 9.1, head)
- attn 88.9% | proj 10.6% | rope 0.3% | final 0.2% — the projection's share fell from run 1's 12.3% as C6 planned.

## Nsight Compute, attention kernel, launch 5 (section 9.2, head)
`<4>` instance, grid (32,32) block (128), --clock-control none; "run 1 head" column for comparison:

| Counter | Head (run 2) | Head (run 1) |
| --- | ---: | ---: |
| time (us) | 4,277.3 | 4,444.8 |
| tensor pipe active % | 25.03 | 24.01 |
| HMMA instructions | 251,658,240 | 251,658,240 |
| stall: wait % | 22.96 | 22.28 |
| stall: MIO throttle % | 20.73 | 17.79 |
| stall: short scoreboard % | 8.57 | 8.31 |
| stall: long scoreboard % | 5.77 | 11.28 |
| stall: barrier % | 1.45 | 1.47 |
| shared load bank conflicts | 113,246,208 | 113,246,208 |
| shared store bank conflicts | 35,828,256 | 36,484,280 |
| shared load wavefronts | 247,463,936 | 247,463,936 |
| shared store wavefronts | 69,775,904 | 70,431,928 |
| achieved occupancy % | 6.25 | 6.25 |
| registers / thread | 255 | 252 |
| dynamic shared memory / block | 97,280 | 97,280 |
| L2 hit rate % | 93.93 | 93.88 |
| DRAM throughput % of peak | 4.24 | 4.19 |

Criterion 6 read: tensor pipe rose above run 1's 24.01 (25.03), long-scoreboard fell hard (11.28 to 5.77, C4a's K-prefetch as planned); wait did NOT fall (22.28 to 22.96) and MIO throttle rose (17.79 to 20.73). The kernel is still dependency-latency bound with wait + MIO leading at 6.25% occupancy (one block per SM, dynamic shared memory limited).

## Anything unexpected
1. The exactness picture is now deterministic and identical at base and head everywhere, so every run-2 pass criterion except #2 (small residual) is met; the ~1e3-scale expanded-vs-absorbed error is what's left to fix and SPLITX did not shrink it (bracket values identical), consistent with the error being structural to the sm_70 split path rather than an exposure race.
2. `<4, true>` (SPLITX) compiles at REG 255 STACK 32 (local 0): reported per the doc; the default `<4>` path is clean.
3. Head's gains continue to stack: 70.02 ms at slab 4096 vs mid's 72.66.
4. ncu ran elevated as in run 1; every metric name still accepted unchanged. ncu SPLITX profile not run (optional "if time allows" step).
