# V100 results for Claude-Fixes (run 12)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (re-locked at the start of this session; it had drifted to 1530)
- Head commit tested (git rev-parse --short HEAD): 262d58c (E28-E32: 8-warp + K prefetch by default, auto shape, separate K/V, partial QK unroll, read-only Q)
- Trees: head = `build-ling32`; control = `../strata-run4` at 66c16f3 with `-DL32_MLA_KPREF8=1` (run 11's winner); sweeps kvsep, qsm6, kvcg, noilv8, qku2, qku4, qldg, pv2, combo. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Spill gate (all builds still ran per request)
| Build | `<4,false>` | `<8,false>` | Gate |
| --- | --- | --- | --- |
| head | 255 / **STACK 0** | 255 / **STACK 0** | pass (criterion 5 met) |
| control (66c16f3+KPREF8) | 255 / 0 | 255 / 0 | pass |
| **kvsep** | 255 / 0 | 255 / **STACK 44** | **dropped** — still checked/sanitized/benched per request |
| qsm6 | 255 / 0 | 255 / 0 | pass |
| kvcg | 255 / 0 | 255 / 0 | pass |
| noilv8 | 255 / 0 | 255 / 0 | pass |
| qku2 | 255 / 0 | 255 / 0 | pass |
| qku4 | 255 / 0 | 255 / 0 | pass |
| qldg | 255 / 0 | 255 / 0 | pass |
| **pv2** | 255 / 0 | 255 / **STACK 32** | **dropped** — ran anyway |
| **combo** | 255 / 0 | 255 / **STACK 32** | **dropped** — ran anyway |

SPLITX `<4,true>`/`<8,true>` lines are in the resources CSVs.

## Kernel line (stderr)
- head (auto): `fragment kernel (accumulator layout probe ok; 4 warps x 2 blocks / SM, 49152 B shared; 8 warps x 1 block / SM, 90112 B shared; shape auto)` — criterion 1 met exactly; kvsep reads 92,160 B as expected.

## Exactness (section 6)
- head-auto, head-w4, head-w8, qsm6-w8, kvcg-w8, noilv8-w8, qku2-w8/w4, qku4-w8/w4, qldg-w8/w4: **all PASS (0 failures)**, byte-identical preserved.
- Gate-dropped builds ran anyway: kvsep-w8, pv2-w8, combo-w8 — **all PASS (0 failures)**.
- head-staged-parity.txt: PASS (0 failures). head-splitx-parity.txt: PASS (0 failures).

## Sanitizers (section 7)
- head w4 + w8: racecheck `0 hazards (0 errors, 0 warnings)`; synccheck/memcheck 0 errors.
- kvsep w8 and combo w8 (run anyway): racecheck 0 hazards; synccheck/memcheck 0 errors.

## Main bench — medians of 3 (N = 2048, slabs 1024/2048/4096)
| Line | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| head (auto = 8 warps) | 42.40 | 40.38 | 39.94 |
| head-w4 | 42.61 | 41.68 | 42.02 |
| control-w8 (run 11 winner) | 42.30 | 40.18 | 39.75 |
| kvsep (dropped) | 42.16 | 40.40 | 40.21 |
| qsm6 | 42.57 | 40.56 | 40.26 |
| kvcg | 41.99 | 40.03 | 39.62 |
| **noilv8** | **41.84** | **39.81** | **39.37** |
| qku2 | 42.85 | 40.83 | 40.37 |
| qku4 | 42.75 | 40.68 | 40.22 |
| qldg | 42.21 | 40.17 | 39.76 |
| pv2 (dropped) | 42.18 | 40.29 | 39.89 |
| combo (dropped) | 41.44 | 39.68 | 39.55 |

Criterion 6: head vs control-w8 is within session drift (same code path; ~0.2-0.5%, sign flips between slabs). Sweep winner: **noilv8** (no 8-warp interleave) by ~1% over head; kvcg/combo similar; qku2/qku4 (partial unroll) are the only clear losses; qsm6 confirms E30's Q cost.

## Shape crossover — medians of 2 (slab 4096)
| n | blocks/SM check | rule picks | w4 | w8 | rule picked the faster shape? |
| --- | --- | ---: | ---: | ---: | --- |
| 128 | 32 < 80 | 4 warps | **12.49** | 12.77 | yes |
| 256 | 64 < 80 | 4 warps | 13.43 | **12.79** | **no — 8 warps is 4.8% faster** |
| 512 | 128 ≥ 80 | 8 warps | 18.29 | **17.52** | yes |
| 1024 | 256 ≥ 80 | 8 warps | 27.10 | **26.56** | yes |

## Slab size — head (auto), medians of 2
| Slab | 2048 | 4096 | 8192 | 16384 |
| --- | ---: | ---: | ---: | ---: |
| ms | 40.31 | 39.90 | **39.85** | 40.21 |

Flat to ~1%: the slab size does not matter at N = 2048.

## Nsight Compute, launch 5, `<8,false>`
| Counter | noilv8 (fastest) | kvsep (dropped) |
| --- | ---: | ---: |
| time (us) | 2,223.3 | 2,233.7 |
| tensor pipe active % | 53.20 | 53.09 |
| dynamic shared memory / block | 90,112 | 92,160 |
| stall: wait % | 16.17 | 20.49 |
| stall: barrier % | 5.71 | 2.58 |
| stall: long scoreboard % | 4.13 | 7.93 |
| stall: short scoreboard % | 8.54 | 7.49 |
| stall: MIO throttle % | 6.17 | 8.37 |
| stall: LG throttle % | 6.15 | 1.98 |
| stall: no instruction % | 3.53 | 2.63 |

kvsep's barrier theory is visible — barrier stalls 5.7% → 2.6% — but it moves the wait elsewhere (wait 20.5%, long_sb 7.9%: only 6 Q k-steps left in shared memory) and its extra shared size costs occupancy headroom, so it does not beat head. Worth keeping as a building block, not as-is.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
