# V100 results for Claude-Fixes

- GPU (model, VRAM, SXM2 / PCIe): Tesla V100-SXM2-32GB, 32 GB, SXM2 (80 SMs), nothing else running on it
- Driver / CUDA toolkit / host compiler / Nsight Compute version: 576.57 / 12.8.93 / MSVC 19.44 (VS 2022 BuildTools) / Nsight Compute 2025.1.0.14, Nsight Systems 2024.6.2.225, compute-sanitizer 12.8.55
- Clocks locked at (see gpu-state.txt): SM 1530 / 1530 MHz (`nvidia-smi -lgc` via elevation; persistence mode and clock-policy are not changeable on this platform, shown as a warning)
- Head commit tested (git rev-parse --short HEAD): 3377185f1
- Windows note: the doc's bash steps were adapted to PowerShell + MSVC; the CUDA install here is nvcc-only, so cuobjdump, cu++filt, nvdisasm, compute-sanitizer, Nsight Compute and Nsight Systems were installed from the CUDA 12.8 redist archives, and cuBLAS was added to a toolkit mirror (`CUDACXX` = the mirror) because Program Files is not writable. `-Xptxas -v` numbers and `check_cuda_spills.py --list` (via cuobjdump) both feed the resources CSVs.
- Multi-config generator note: every build ran with `--config Release`; bench runs print `PASS (0 failures)` for the harness counter, which is 0 in `bench-only` mode (no parity cases run there).

## Build (section 5)
- Builds: base ok, head ok (both built with `-DLING32_CUDA=ON -DLING32_CUDA_ARCH=70 -DCMAKE_CUDA_ARCHITECTURES=70 -Xptxas -v`)
- mla_exp_attn_kernel<4>, sm_70: base REG 254 STACK 0 LOCAL 0 | head REG 252 STACK 0 LOCAL 0 (attn<8> same; proj 191, rope 26, final 17 identical both trees; head's dynamic shared memory 97,280 B as C1 planned, base 92,160 B)

## Exactness (section 6)
- head-check.txt: FAIL — all 7 tolerance checks (expanded vs absorbed fp32 scalar) FAIL on BOTH trees (max diff 1.18e+03 vs max |ref| 2.104, and NaN output on the H=32 cases), so the exactness gate cannot pass here regardless of the fixes; head differs byte-wise from the base golden on 3 of 7 cases (N=40/64, N=96/128, N=129/2048).
- The base binary also fails byte-identity against its OWN golden on 4 of 7 cases when re-run (different set each run, and per-case max-diff values shift run-to-run): the sm_70 WMMA path's output is nondeterministic on this box, so per-commit byte diffs from the bisect cannot be pinned to one commit.
- Bisect (section 6, all 7 kernel commits): every one of ca27bc9 aa1c38e 29ea6a0 3af57b9 fd61704 2f507d8 b8c5d04 shows the identical picture — same 7 tolerance FAILs, byte-identical FAILs on the same 3 H≠exact cases. The breakage is in the shared sm_70 WMMA (L32_MLA_VOLTA) path written before this branch's fixes, not in one of them.

## Sanitizers (section 7)
- racecheck: 100 hazards displayed (10,000,000 errors, 0 warnings) on head; base: 100 hazards (5,936,768 errors, 4,063,232 warnings). All are potential WAR hazards inside the WMMA calls themselves: read at `nvcuda::wmma::load_matrix_sync` (mma.hpp:91) vs write at `store_matrix_sync` (mma.hpp:474) on the same shared bytes — present at base (pre-branch kernel), still present at head. Output shown is capped at 100 of the reported hazards (print-limit defaults).
- synccheck: 0 errors | memcheck: 0 errors

## Bench (section 8, median of 3)
| Slab | Base ms | Base TFLOP/s | Head ms | Head TFLOP/s |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 92.41 | 20.9 | 74.82 | 25.8 |
| 2048 | 90.43 | 21.4 | 73.06 | 26.5 |
| 4096 | 89.50 | 21.6 | 72.47 | 26.7 |

Round-to-round spread was under 0.35 ms (clocks locked, one process at a time, base/head interleaved each round). Head is about 19% faster on every slab.

## Kernel time split (section 9.1, head)
- attn 87.1% | proj 12.3% | rope 0.1% | final 0.4% (base: attn 92.9% | proj 6.8% | rope 0.2% | final 0.1%; from cuda_gpu_kern_sum over the full bench-only run; the proj share grows because attn shrank)

## Nsight Compute, attention kernel, launch 5 (section 9.2)
`--launch-skip 4 --launch-count 1`, attn_kernel<4>, grid (32,32) block (128), `--clock-control none`:

| Counter | Base | Head |
| --- | ---: | ---: |
| time (us) | 5,622.6 | 4,444.8 |
| tensor pipe active % | 18.54 | 24.01 |
| HMMA instructions | 251,658,240 | 251,658,240 |
| stall: short scoreboard % | 31.95 | 8.31 |
| stall: MIO throttle % | 15.06 | 17.79 |
| stall: math pipe throttle % | 0.02 | 0.03 |
| stall: barrier % | 1.85 | 1.47 |
| stall: long scoreboard % | 10.63 | 11.28 |
| stall: wait % | 16.93 | 22.28 |
| shared load bank conflicts | 281,018,368 | 113,246,208 |
| shared store bank conflicts | 30,495,054 | 36,484,280 |
| shared load wavefronts | 427,819,008 | 247,463,936 |
| shared store wavefronts | 64,442,702 | 70,431,928 |
| achieved occupancy % | 6.25 | 6.25 |
| registers / thread | 254 | 252 |
| dynamic shared memory / block | 92,160 | 97,280 |
| L2 hit rate % | 93.70 | 93.88 |
| occupancy limit (registers / shared mem) | 2 blocks / 1 block | 2 blocks / 1 block |
| DRAM throughput % of peak | 3.37 | 4.19 |

HMMA instruction count is equal in base and head, as required (no fix changed the math). C1 cut shared-load conflicts 60% and shared-load wavefronts 42%; C2's one-load-per-tile shows in the same load wavefront number; head trades them for slightly more STORE traffic.

Reading per section 12: head sits at ~72-75 ms / ~26 TFLOP/s with tensor pipe still below ~25%, achieved occupancy 6.25% (one block per SM, limited by dynamic shared memory) and head's leading stalls now `wait` (22.3%) then `mio_throttle` (17.8%) rather than shared-memory conflicts. Closest row in the section-12 table: dependency-latency bound at low occupancy → phase 2 (more independent accumulator chains), then the occupancy options in phase 4. C1/C2 are clearly taking effect (conflicts moved, HMMA identical, head faster).

## Engine fixes (section 10)
- F3 gdn_parity / gdn_parity_split: both Passed (exit 0); the split run (STRATA_GDN_SPLIT=1) prints `gdn_commit_layers == per-layer commit      bitwise (8 cases, 5 layers)`; no `*** NOT LAUNCHED ***` line.
- F5 router STACK / LOCAL on sm_70, spill check exit code: `route` 48/0/0, `route_multi` 48/0/0, `route_topk<256,8>` 32/0/0, `route_prior_k` 80/0/0 — STACK 0 and LOCAL 0 on all four (route_resident_k keeps its designed STACK 40, the sm_86 baseline entry's value). Full check exit 1 ONLY because `tools/cuda_spill_baseline.json` has no sm_70 entries ("no baseline for sm_70: its 579 violations cannot be told from new ones (baselines: sm_120, sm_75, sm_86)") — an sm_70 baseline needs to be added, none of the 579 are router kernels.
- F8 memcheck (G = 8), parity G = 8, parity G = 12: memcheck `4096 256 1` → ERROR SUMMARY: 0 errors; q4_lite parity `32768 2048 5` → exit 0, PASS on every format (int8 IMMA, int8, fp16, edges; GATEHASH 14650fb0739d0383); default-geometry (G = 12) parity `32768 2048 5` → exit 0, PASS on every format.
- F4: not run — no Qwen4-35B-A3B (UD-Q4_K_XL) at hand on this box, so `STRATA_GU_NT512` default was not exercised by a model run.

## Anything unexpected
1. The whole expanded-MLA sm_70 path is numerically wrong AND nondeterministic on this box, at base as well as at head (see Exactness): outputs are ~1e2–1e5x off the absorbed fp32 reference, NaN on the H=32 cases, and identical binaries disagree with themselves byte-for-byte run-to-run on 3-4 of 7 cases. The racecheck WAR hazards sit inside the WMMA load/store_matrix_sync staging (mma.hpp:91 vs mma.hpp:474) — the L32_MLA_VOLTA staging path pre-dates this branch's commits and needs its own fix (the C0 __syncwarp as written does not remove them).
2. Because of (1), the "bit-identical to cec12b6" gate and the per-commit bisect cannot attribute byte diffs to a single commit on this machine; the observed per-commit byte-diff sets match the nondeterminism pattern, and the exactness verdict for the branch on sm_70 is: cannot pass until the WMMA staging race is fixed.
3. ncu needs elevation for GPU counters on this box (ERR_NVGPUCTRPERM otherwise); the runs above were executed through UAC elevation with --clock-control none. ncu accepted every metric name in section 9.2 unchanged (no renames needed).
4. On this platform persistence mode and the lock-clock policy flag are not supported (treated as warnings); the SM clock lock itself took effect (verified 1530 MHz in gpu-state.txt).
5. The CUDA install was nvcc-only; the missing redist packages (cuobjdump, cu++filt, nvdisasm, sanitizer API, Nsight Compute/Systems, cuBLAS) were installed to the workspace instead of Program Files, which is not writable from the agent shell.
6. Head's gains are real and large (89.5→72.5 ms per chunk at 4096 slab) even though its correctness gate is red for the same reason base's is.
