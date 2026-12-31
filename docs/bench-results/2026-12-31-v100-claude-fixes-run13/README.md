# V100 results for Claude-Fixes (run 13)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (still locked from run 12's session)
- Head commit tested (git rev-parse --short HEAD): 76a733265 — E33-E36 landed at 9eb6f89; 76a733265 arrived mid-session (E35 restricted to 8 warps only: the 4-warp E35 spilled STACK 32/52 and two blocks/SM already cover its prologue). prolog/exact/all were rebuilt at the new tip and their checks and the small-chunk bench re-run; the 8-warp paths the main bench measures were unchanged.
- Trees: head = `build-ling32`; control = `../strata-run4` at 262d58c with `-DL32_MLA_ILV8=0` (run 12's winner); 11 sweep trees. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`; candidate golden written: `results/frag13-exp2.bin`.

## mma884 (raw-MMA layout, criterion 2)
Both small-integer lines ok (WMMA 16x16x16 exact; raw m8n8k4 maps exact). **k order 0-1-2-3: all 16,384 of 16,384 elements bit-identical to WMMA (max relative diff 0)**; order 3-2-1-0 only 4,626/16,384 (max rel diff 2.44e-05). Raw m8n8k4 in k order 0→3 reproduces WMMA bit for bit.

## Spill gate (all builds ran anyway; medians below include the spilled ones)
| Build | `<4,false>` | `<8,false>` |
| --- | --- | --- |
| head | 255 / **STACK 0** (criterion 8 met) | 255 / **STACK 0** |
| control (262d58c+ILV8=0) | 255 / 0 | 255 / 0 |
| vt | 255 / 0 | 255 / 0 |
| prolog | 255 / **STACK 0** (76a733265) | 255 / 0 |
| exp2 | 255 / 0 | 255 / 0 |
| kvcg | 255 / 0 | 255 / 0 |
| kvsep | 255 / 0 | 255 / STACK 44 |
| **kvsepl1** | 255 / 0 | 255 / **STACK 0** (E36 fixed E30's spill) |
| kvsepl2 | 255 / 0 | 255 / 0 |
| kvsepvt | 255 / 0 | 255 / STACK 44 |
| exact | 255 / **STACK 0** (76a733265) | 255 / 0 |
| all | 255 / **STACK 0** (76a733265) | 255 / 0 |
| kvsepall | 255 / 0 | 255 / STACK 52 |

## Exactness
- head-auto/w4/w8 + vt, prolog, kvcg, exact (w4+w8, re-run on the rebuilt trees) + kvsep, kvsepl1, kvsepl2, kvsepvt, kvsepall (w8): **all PASS (0 failures)** vs frag3.bin — every byte-identical line ok; **vt kept bits**, so E33 needed no re-baseline.
- head-staged-parity / head-splitx-parity: PASS (0 failures).
- `all` vs frag3.bin: exactly the 7 byte-identical lines FAIL, tolerance ok — E34's ULP-level change, by design (criterion 5 wording); it passes against the candidate.
- E34 compare vs frag3.bin: 7 tolerance lines ok, PASS (0 failures); distances below.
- Candidate golden `frag13-exp2.bin` written (exp2 w4 `golden`); exp2-w8, all-w4, all-w8 check against it: **PASS (0 failures)** — every shape/switch combo gives the same bits.

## E34 compare summary (per case, both shapes identical)
| Case | floats differ | max \|diff\| | max ulp |
| --- | ---: | ---: | ---: |
| N=40 slab=64 | 12,322 / 20,480 | 2.38e-07 | 6,255 |
| N=70 slab=256 | 23,062 / 35,840 | 2.38e-07 | 6,730 |
| N=96 slab=128 | 39,815 / 49,152 | 5.96e-08 | 30,107 |
| N=33 slab=512 | 13,658 / 16,896 | 4.47e-08 | 6,727 |
| N=17 slab=64 | 6,246 / 8,704 | 8.94e-08 | 3,044 |
| N=300 slab=1024 H=32 | 1,017,668 / 1,228,800 | 7.45e-08 | 1,400,942 |
| N=129 slab=2048 H=32 | 355,797 / 528,384 | 3.58e-07 | 201,263 |

## Sanitizers
racecheck `0 hazards (0 errors, 0 warnings)`, synccheck 0 errors, memcheck 0 errors on: head w4 + w8, vt w4 + w8, prolog w4 + w8, kvsepl2 w8, kvsepvt w8, all w8.

## Main bench — medians of 3 (N = 2048)
| Line | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| head (auto = 8 warps) | 41.81 | 39.77 | 39.46 |
| head-w4 | 42.65 | 41.60 | 41.78 |
| control-w8 (run 12 winner) | 41.78 | 39.77 | 39.30 |
| vt | 42.10 | 39.91 | 39.46 |
| prolog | 41.99 | 39.95 | 39.51 |
| exp2 | 41.14 | 39.12 | 38.69 |
| kvcg | 41.25 | 39.37 | 39.03 |
| kvsep | 42.11 | 40.41 | 40.17 |
| **kvsepl1** | **40.15** | **38.62** | **38.40** |
| kvsepl2 | 40.68 | 38.91 | 38.62 |
| kvsepvt | 41.64 | 39.87 | 39.75 |
| exact | 41.73 | 39.62 | 39.25 |
| all | 40.84 | 38.84 | 38.52 |
| kvsepall | 42.41 | 40.83 | 41.13 |

Head matches control-w8 within drift (criterion 9). Winner: **kvsepl1 — 38.40 ms, 2.7% over head**, and E36 fixed E30's spill so the separate-regions design now pays (barrier 2.4% of samples). `all` (E33+E35+E26+E34) is the fastest E34 line at 38.52, byte-identical to its own candidate. Cumulative vs the original 89.7 ms base: **2.34x**.

## Shape crossover — medians of 2 (slab 4096)
| n | rule picks | auto | w4 | w8 | auto == faster shape? |
| --- | --- | ---: | ---: | ---: | --- |
| 128 | 4 warps | 12.51 | **12.51** | 12.65 | yes |
| 256 | 8 warps | 12.66 | 13.42 | **12.66** | yes |
| 384 | 8 warps | 17.22 | 17.62 | **17.23** | yes |
| 512 | 8 warps | 17.31 | 18.28 | **17.31** | yes |

The half-SM rule fixes run 12's n=256 mismatch (criterion 10).

## Small chunks — medians of 2 (rebuilt trees, 4-warp shape)
| Line | n=128 | n=512 |
| --- | ---: | ---: |
| exact | 12.25 | 17.19 |
| all | **12.09** | **16.96** |

## Nsight Compute, launch 5, `<8,false>`
| Counter | kvsepl1 (fastest byte-identical + fastest kvsep*) | all |
| --- | ---: | ---: |
| time (us) | 2,109.3 | 2,175.7 |
| tensor pipe active % | 56.86 | 54.32 |
| shared memory / block | 92,160 | 90,112 |
| stall: wait % | 19.54 | 16.66 |
| stall: barrier % | 2.39 | 4.56 |
| stall: short scoreboard % | 8.56 | 10.27 |
| stall: long scoreboard % | 4.83 | 5.33 |
| stall: MIO throttle % | 7.29 | 6.79 |
| stall: LG throttle % | 1.54 | 5.66 |
| L2 hit rate % | 90.56 | 90.14 |

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
