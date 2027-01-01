# V100 results for Claude-Fixes (run 15 — the final build)

- GPU: Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (locked for all bench numbers)
- Head commit tested (git rev-parse --short HEAD): 48f4dbc (E38 default; E37 removed)
- Trees: head = `build-ling32` (final default E30+E36+E38); exp2 = `build-ling32-exp2` (default + E34 as opt-in); control = `../strata-run4` at a9d04e1 (run 14's head). Goldens: frag3.bin (head), frag13-exp2.bin (exp2).

## Spill gate
| Build | `<4,false>` | `<8,false>` | `<4,true>` | `<8,true>` |
| --- | ---: | ---: | ---: | ---: |
| head | 255 / **0** | 255 / **0** | 255 / 64 | 255 / 224 |
| exp2 | 255 / **0** | 255 / **0** | 255 / 64 | 255 / 224 |
| control | 255 / **0** | 255 / **0** | 255 / 64 | 255 / 224 |

Gate met (both `false` shapes STACK 0). The `<*,true>` SPLITX kernels measured 64/224, not the guide table's 40/80 — opt-in, outside the gate, noted only. All attn70 kernels "used 1 barriers" (E37's 16-barrier report is gone with it).

## Pass criteria
| # | Criterion | Result |
| --- | --- | --- |
| 1 | head + exp2 stderr read 49152/92160 B, shape auto | **met** (both, exactly) |
| 2 | head default test + every check vs frag3 ok | **met** (6/6 files PASS, 0 failures) |
| 3 | exp2 default test + every check vs frag13-exp2 ok | **met** (6/6 files PASS, 0 failures) |
| 4 | staged + SPLITX parity pass, both | **met** (4/4 PASS) |
| 5 | all 12 sanitizer files clean | **met** (0 hazards, 0 errors) |
| 6 | STACK as table | **met** (see gate table) |
| 7 | head at or below control; exp2 ~2% below head | **met** — head 38.13 vs control 38.17 (-0.1%, E38's edge is smaller here than the expected 0.25%); exp2 37.41 (-1.9%) |
| 8 | auto matches the faster shape, both builds | **met** — auto==w8 at 256/384/512; at 128 auto==w4 and w8 is 0.3-0.5% faster, within drift |
| 9 | model timing PASS | **not run — no Ling-3.2-Air .strata file on this box** (nsys also not installed, so the optional per-kernel split was skipped) |

## Main bench — medians of 3, locked 1455 MHz (N = 2,048)
| Line | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| control (run 14 head) | 39.97 | 38.39 | 38.17 |
| head (final default) | 40.03 | 38.36 | **38.13** |
| head-w4 | 42.25 | 41.25 | 41.57 |
| exp2 (opt-in E34) | 39.24 | **37.59** | **37.41** |
| exp2-w4 | 41.63 | 40.66 | 40.99 |

Cumulative vs the original 89.7 ms base: **2.35x default, 2.40x with E34**.

## Shape crossover — medians of 2 (slab 4096)
| Build | n | auto | w4 | w8 | auto == faster shape? |
| --- | --- | ---: | ---: | ---: | --- |
| head | 128 | 12.48 | 12.49 | 12.43 | yes (w8 faster by 0.4%, within drift) |
| head | 256 | 12.47 | 13.41 | 12.46 | yes |
| head | 384 | 16.81 | 17.59 | 16.81 | yes |
| head | 512 | 16.93 | 18.18 | 16.94 | yes |
| exp2 | 128 | 12.35 | 12.34 | 12.29 | yes (same drift note) |
| exp2 | 256 | 12.32 | 13.20 | 12.32 | yes |
| exp2 | 384 | 16.57 | 17.63 | 16.56 | yes |
| exp2 | 512 | 16.68 | 18.01 | 16.69 | yes |

## Nsight Compute, launch 5, `<8,false>`
| Counter | head | exp2 |
| --- | ---: | ---: |
| time (us) | 2,094.1 | 2,056.2 |
| tensor pipe active % | 56.66 | 58.02 |
| shared memory / block | 92,160 | 92,160 |
| stall: wait % | 19.71 | 19.15 |
| stall: barrier % | 2.37 | 1.93 |
| stall: short scoreboard % | 8.60 | 9.53 |
| stall: long scoreboard % | 5.23 | 6.26 |
| stall: MIO throttle % | 6.91 | 6.99 |
| stall: no instruction % | 3.43 | 3.40 |
| stall: LG throttle % | 1.61 | 1.93 |
| L2 hit rate % | 90.36 | 90.44 |

## Not tested on this box
- End-to-end Ling-3.2-Air model timing (criteria step "model timing") — no `.strata` model file here; per-kernel nsys split — nsys not installed.
- sm_80+ — no Ampere-or-newer GPU on this box.
