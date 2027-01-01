# V100 results for Claude-Fixes (run 5)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, Nsight Systems 2024.6.2.225, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (the box's UAC lock as in runs 1-4; max boost 1530 was never the lock value — corrected here)
- Head commit tested (git rev-parse --short HEAD): f1289980b (E17 8-warp fragment kernel + docs)
- Trees: head only. Everything below ran on `build-ling32-nokpref` (`-DL32_MLA_KPREF8=0`) per criterion 6 — see Build. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Kernel line (stderr)
- default (8-warp): `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 8 warps x 1 block / SM)`
- `STRATA_L32_MLA_WARPS70=4`: `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM)`
- staged (`STRATA_L32_MLA_FRAG=0`): `staged kernel (STRATA_L32_MLA_FRAG=0)`

## Build (section 5)
- Builds: head ok, head-nokpref ok (`-Xptxas -v` in the logs)
- Head sm_70 fragment kernels, default build (E17, K prefetch on): `mla_exp_attn70_kernel<8, false>` REG 255 **STACK 8** LOCAL 0 (spills); `<8, true>` 255/40/0; `<4, false>` 255/0/0; `<4, true>` 255/24/0.
- Same, nokpref build (`-DL32_MLA_KPREF8=0`, used for every number below): `<8, false>` 255/**0**/0 — gate met; `<8, true>` 255/8/0; `<4, false>` 255/0/0.
- `attn70` dynamic shared memory: 48,384 B (4-warp) / 95,744 B (8-warp, 1 block per SM).

## Exactness (section 6)
- head-w4-check.txt: PASS (0 failures) — unchanged 4-warp kernel ok on all lines.
- head-w8-check.txt: **PASS (0 failures)** — every line ok including all 7 byte-identical lines against run 4's fragment golden. E17's 8-warp shape did not move a bit.
- head-staged-parity.txt: PASS (0 failures).

## Sanitizers (section 7, 8-warp default shape)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3, nokpref build; w4 = run-4's kernel, w8 = E17 shape)
| Slab | w4 (4-warp, ref) ms | w8 (E17, no K-prefetch) ms | w8 TFLOP/s |
| ---: | ---: | ---: | ---: |
| 1024 | 60.36 | 62.29 | 31.0 |
| 2048 | 58.23 | 59.12 | 32.7 |
| 4096 | 57.82 | 58.38 | 33.1 |

The 8-warp shape is **slower** on every slab (and these w8 numbers are without the K prefetch, which could not be measured with prefetch on because `<8, false>` spills on the default build). Per criterion 7, the default flips back to 4 warps; this run gives no evidence the E17 shape should replace it.

## Clock log (criterion 8) — `smi-bench-run5.csv`, 200 ms sampling
`clocks.sm` stayed at **1455 MHz for all 36 samples across all 6 bench rounds, on both shapes; throttle-reason bitfield 0x0000000000000000 in every sample; peak power 281 W**. The GPU never dropped below the locked clock, so the run-4 gap (profiled launch 2.3% faster vs 16% bench) is NOT clock/thermal/power droop on this box.

## Nsight Systems (section 9.1, one run per shape, `*-kern-sum.txt`)
| Kernel | w4 total | w8 total |
| --- | ---: | ---: |
| mla_exp_attn70_kernel (84 launches) | 965.76 ms (83.5%) | 1,035.13 ms (85.8%) |
| mla_exp_proj_kernel | 182.22 ms (15.8%) | 163.09 ms (13.5%) |
| rope / qsplit / final / cvt / probe | 8.49 ms | 7.66 ms |
| **total** | **1,156.47 ms** | **1,205.88 ms** |

## Nsight Compute, mla_exp_attn70_kernel, launch 5 (`w4-metrics.csv`, `w8-metrics.csv`)
| Counter | w8 (E17 shape) | w4 (4-warp ref) |
| --- | ---: | ---: |
| time (us) | 3,570.8 | 3,458.4 |
| tensor pipe active % | 33.18 | 33.82 |
| HMMA instructions | 251,658,240 | 251,658,240 |
| achieved occupancy % | 12.49 | 12.47 |
| occupancy limit (registers / shared mem) | 1 block / 1 block | 2 blocks / 2 blocks |
| dynamic shared memory / block | 95,744 | 48,384 |
| stall: barrier % | 4.29 | 2.06 |
| stall: long scoreboard % | 15.92 | 16.93 |
| stall: wait % | 14.18 | 15.04 |
| stall: MIO throttle % | 11.92 | 13.40 |
| stall: short scoreboard % | 8.78 | 14.02 |
| shared load bank conflicts | 52,428,800 | 48,419,874 |
| L2 hit rate % | 89.38 | 89.57 |
| DRAM throughput % of peak | 7.81 | 15.24 |

Reading: the shape did what it said on the box — DRAM throughput halved (15.2 → 7.8%, each K/V tile loaded once per 128 rows instead of twice per 64) and short-scoreboard fell — but barrier stalls doubled (2.1 → 4.3%), all 8 warps meet at every barrier on one block, and net of it the shape is ~1% slower in the isolated launch and ~1% slower in the bench. `w8.ncu-rep` / `w8-source.csv` carry the source-level stall sampling.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
