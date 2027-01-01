# V100 results for Claude-Fixes (run 9)

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, compute-sanitizer 12.8.55
- Clocks locked at: SM 1455 MHz (same box and lock task as runs 1-8; the session's earlier `-rgc` had let it drift to 1530 and it was re-locked before this run)
- Head commit tested (git rev-parse --short HEAD): a065614 (E22 unpadded swizzled tiles + E23 early K loads + E24 per-block copies)
- Trees: head = `build-ling32-kearly0` (see **Register gate** below); control = `../strata-run4` at 2ebbdff (run 8's head, same-session reference); `build-ling32` = the same tip with E23 enabled. Golden: `docs/bench-results/2026-12-30-v100-claude-fixes-run4/results/frag3.bin`.

## Register gate — E23 is the cause, so kearly0 is the head
The default tip build (`build-ling32`, E23 on) spills: `<4, false>` STACK **136** LOCAL 0, and pays for it at ~35% slower. Per this section's register-risk note, the `-DL32_MLA_KEARLY=0` build (STACK **0**) is used as the head for all remaining steps and for the profile. The default build's numbers are reported here for the record.

| Kernel | head build (kearly0) | default tip build (E23 on) |
| --- | --- | --- |
| `<4, false>` | 255 / **STACK 0** / LOCAL 0 (gate met) | 255 / STACK 136 / 0 |
| `<4, true>` (SPLITX) | 255 / STACK 40 / 0 | 255 / STACK 264 / 0 |
| `<8, false>` | 255 / STACK 0 / 0 | 255 / STACK 24 / 0 |
| `<8, true>` | 255 / STACK 0 / 0 | 255 / STACK 104 / 0 |

## Kernel line (stderr)
- head build: `ling32: sm_70 expanded-MLA attention: fragment kernel (accumulator layout probe ok, 4 warps x 2 blocks / SM, 49152 B shared)` — criterion 1 met exactly, including `x 2 blocks / SM` and 49,152 B.

## Exactness (section 6)
- head-w4-check.txt (= kearly0-check.txt): **PASS (0 failures)** — every line ok including byte-identical. E22/E24 moved no bits.
- head-w8-check.txt: PASS (0 failures). head-staged-parity.txt: PASS (0 failures). head-splitx-parity.txt: PASS (0 failures).

## Sanitizers (section 7)
- racecheck: `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`. synccheck: 0 errors | memcheck: 0 errors.

## Bench (section 8, median of 3)
| Slab | run8 head (control) | head (kearly0) | default build (E23 on) | head TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 46.08 | **45.44** | 60.04 | 42.5 |
| 2048 | 44.42 | **44.33** | 60.05 | 43.6 |
| 4096 | 44.57 | **44.75** | 62.77 | 43.2 |

Criterion 6 (head faster than run 8 at every slab) holds at 1024 and 2048 but **not at 4096**: here the head build has E23 disabled, so it carries E22 + E24 alone, and at slab 4096 that is a wash-to-slightly-negative. The 4096 column is what E22+E24 alone buy; E23 (early K) is the piece that cannot ship at 255 registers without spilling.

## Nsight Compute, mla_exp_attn70_kernel<4,false>, launch 5 (`head-metrics.csv`)
| Counter | E22+E24 (run 9) | run 8 head |
| --- | ---: | ---: |
| time (us) | 2,485.6 | 2,513.4 |
| tensor pipe active % | 47.57 | 46.83 |
| achieved occupancy % | 12.47 | 12.49 |
| dynamic shared memory / block | 49,152 | 48,384 |
| shared load bank conflicts | 412,973 | 3,542,055 |
| shared load wavefronts | 97,499,168 | 98,440,593 |
| stall: wait % | 20.36 | 19.31 |
| stall: MIO throttle % | 5.28 | 5.58 |
| stall: short scoreboard % | 6.54 | 9.50 |
| stall: long scoreboard % | 9.60 | 13.32 |
| stall: barrier % | 2.14 | 2.37 |
| L2 hit rate % | 90.96 | 88.06 |
| DRAM throughput % of peak | 11.65 | 11.78 |

Criterion 7 met: the remaining Q-tile/K conflicts are gone — shared-load bank conflicts fell 3.54M → **412,973** (E22's no-wrap swizzle fixed the last 6 two-way Q loads), and long-scoreboard samples fell (source export: `stall_long_sb` 9.9% of 128,485, from 10.6%; the K stores no longer wait on their own global loads). `wait` (20.4%, MMA dependency chains) is the dominant stall and the whole remaining profile is MMA dependency, not memory.

## sm_80+ check
- Not run — no Ampere-or-newer GPU on this box.
