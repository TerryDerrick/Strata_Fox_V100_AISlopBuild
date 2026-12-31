# V100 results for Claude-Fixes (run 14)

- GPU: Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz
- Head commit tested (git rev-parse --short HEAD): a9d04e1 (E30+E36 default on 8 warps; E37 ping-pong warp groups; E38 no self-shuffles)
- Trees: head = `build-ling32`; control = `../strata-run4` at 76a7332 with `-DL32_MLA_KVSEP=1 -DL32_MLA_KVLATE=1` (run 13's winner); 12 sweep trees. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`; candidate golden: `docs/bench-results/2026-12-31-v100-claude-fixes-run13/results/frag13-exp2.bin`.

## Spill gate
All builds: REG 255, `<4,false>` and `<8,false>` **STACK 0** (criterion 6 met). The opt-in SPLITX kernels (`<8,true>`) spill 224 B on head, 444 B with E37 — not gate-covered. `ptxas` reports "used 16 barriers" on the E37 kernels (named barrier ids are registers); expected, does not limit occupancy at 1 block/SM.

## Exactness
- head-auto/w4/w8, kvcg, noself, kvsep0 (w4+w8) + pp, pp2, ppodd, ppcg, ppexact (w8): **all PASS (0 failures)** vs frag3.bin.
- E34 lines (exp2, cgx, ppx, ppall) check vs frag13-exp2.bin: **all PASS (0 failures)**.
- head-staged-parity / head-splitx-parity / pp-splitx-parity: PASS (0 failures).
- pp* checks re-run ×3 each (12 repeats): **every repeat PASS** — no run-to-run difference, so the named-barrier hand-off is not a race (except pp2, see below).

## Sanitizers
racecheck / synccheck / memcheck, 0 errors except:

| Build | racecheck | synccheck | memcheck |
| --- | --- | --- | --- |
| head w4, head w8 | 0 hazards | 0 | 0 |
| pp w8 | 0 hazards | 0 | 0 |
| **pp2 w8** | **100 shown / 120 errors** | 0 | 0 |
| ppodd w8 | 0 hazards | 0 | 0 |
| ppall w8 | 0 hazards | 0 | 0 |
| noself w4 | 0 hazards | 0 | 0 |

pp2 (PP=2, loaders start their first QK only after the leaders finish theirs) reports Write/Read races between the two warp groups. The races are benign on this box: synccheck 0 and all pp2 checks passed ×4 (bit-identical to frag3 every time), but racecheck flags the out-of-phase hand-off — flag it, do not treat as clean.

## Main bench — medians of 3 (N = 2048)
| Line | 1024 | 2048 | 4096 |
| --- | ---: | ---: | ---: |
| head (new default) | 40.07 | 38.42 | 38.19 |
| head-w4 | 42.43 | 41.36 | 41.78 |
| control-w8 (run 13 winner) | 40.01 | 38.48 | 38.18 |
| kvsep0 (old 8-warp layout) | 41.75 | 39.73 | 39.23 |
| kvcg | 39.90 | 38.39 | 38.17 |
| noself | 39.98 | 38.36 | **38.09** |
| exp2 | 39.28 | 37.66 | 37.39 |
| **cgx** | **39.27** | **37.59** | **37.35** |
| pp | 40.78 | 39.25 | 39.28 |
| pp2 | 41.80 | 40.34 | 40.62 |
| ppodd | 41.76 | 40.02 | 40.12 |
| ppcg | 40.77 | 39.28 | 39.29 |
| ppexact | 40.67 | 39.12 | 39.22 |
| ppx | 40.00 | 38.56 | 38.77 |
| ppall | 40.00 | 38.55 | 38.76 |

Head == control-w8 within drift (38.19 vs 38.18, criterion 7). Winner: **cgx (E26+E34) — 37.35 ms**, 2.2% under head; E34 is the only thing that gains here. **No E37 win: every ping-pong line is slower than head** — one group's softmax does not cover the other's MMAs here. ppexact 39.22 vs exp2 37.66 (E34 alone beats E37-included).

## Shape crossover — medians of 2 (slab 4096)
| n | auto | w4 | w8 | auto == faster shape? |
| --- | ---: | ---: | ---: | --- |
| head 128 | 12.50 | 12.50 | 12.45 | yes (tie, w8 marginally faster, within drift) |
| head 256 | 12.48 | 13.38 | 12.48 | yes |
| head 384 | 16.80 | 17.62 | 16.80 | yes |
| head 512 | 16.93 | 18.26 | 16.94 | yes |
| pp 128 | 12.49 | 12.49 | 12.65 | yes |
| pp 256 | 12.66 | 13.41 | 12.67 | yes |
| pp 384 | 17.13 | 17.56 | 17.16 | yes |
| pp 512 | 17.26 | 18.18 | 17.25 | yes |

The half-SM rule still picks the faster shape for head and for E37 (criterion 8).

## Nsight Compute, launch 5, `<8,false>`
| Counter | head | ppall | cgx (fastest) |
| --- | ---: | ---: | ---: |
| time (us) | 2,130.1 | 2,119.6 | 2,076.4 |
| tensor pipe active % | 56.63 | 56.62 | 58.34 |
| shared memory / block | 92,160 | 92,160 | 92,160 |
| stall: wait % | 19.62 | 21.14 | 19.37 |
| stall: barrier % | 2.29 | 2.93 | 2.15 |
| stall: short scoreboard % | 8.46 | 7.19 | 9.71 |
| stall: long scoreboard % | 5.11 | 7.27 | 6.15 |
| stall: MIO throttle % | 7.28 | 4.80 | 6.74 |
| stall: no instruction % | 3.28 | 7.93 | 3.14 |
| L2 hit rate % | 90.37 | 88.92 | 90.63 |

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
