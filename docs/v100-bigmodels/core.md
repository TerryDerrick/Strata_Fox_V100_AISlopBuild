# V100 BigModels: the core engine (`strata-engine`), branch `bm/core`

This guide covers the `bm/core` work for one Tesla V100-SXM2-32GB (sm_70) on Windows 11, with MSVC 14.44 and CUDA 12.8. For each item
it gives the switch, its default, the run it belongs to, how to build and test it on the box, and what decides whether a default
flips. Nothing here ran on a GPU. Each file was only compile-checked with nvcc or cl.exe: the owner's rule allows no full builds on
the development PC. The results of those checks are in [What was checked locally](#what-was-checked-locally).

## At a glance

| ID | What | Switch (default) | Run |
| --- | --- | --- | --- |
| BM-S5a | io prefetch + decode gate on Windows: the look-ahead's predicted experts are read ahead, unbuffered into stage buffers or buffered into the file cache | `STRATA_IO_PREFETCH=1` (off on Windows); `STRATA_IO_PF_PVM=1` (off); the existing `STRATA_IO_PF_*` knobs | A |
| BM-S5b | Windows room for the decode gate and the prompt host planner (free + standby memory), plus the Windows drive class for the planner | room: always (it is read only when io prefetch is on); planner inputs: `STRATA_PREFILL_HOST_PLAN_WIN=1` (off) | A |
| BM-S5c | KV SSD spill on Windows | **not done** (see [Skipped](#skipped-or-not-done)) | - |
| BM-V1a | MSVC vector-path audit of the core's CPU code | `-DSTRATA_MSVC_Q4LITE_AVX512=ON` (CMake, OFF) | A |
| BM-V2a | sweep of `STRATA_PF_WMMA=1` and `STRATA_Q8_INPLACE=1` (guide only) | unchanged (off) | A |
| BM-V7a | sm_70 allowed through the router_fuse, qsa_index and KQP `major >= 8` gates | `STRATA_SM70_UNGATE=1` or a list `router,qsa_index,kqp` (off) | C |
| BM-V7b | Volta 3xFP16 QSA block scorer on `mma.m8n8k4` | `STRATA_SELECT_F16=3` on sm_70 (off) | C |
| BM-V7b | Q4_0-KV prompt attention on the Volta m8n8k4 kernel | `STRATA_PROMPT_ATTN_Q4_V70=1` (off) | C |
| BM-V7c | Volta DFlash2 drafter paths | **not done** | - |
| BM-R1 | non-resident KV pages masked in the sm_70 / sm_75 prompt attention softmax | none: a correctness fix, **on** (output unchanged while every page is resident) | A |
| BM-R2 | FP16 range of the 4P+8C q4_lite expert kernel (per-token power-of-two scale) | `STRATA_HMMA_ACT_SCALE=1` (off) | A |
| BM-R4 | HC read kernels issue weight loads a row ahead | `STRATA_GR_V2_PREFETCH=1` (off) | A |
| BM-R6 | 4P+8C consumers skip tiles of zero padding | none: bit-identical, **on** | C |
| BM-R3, R5, R7-R11 | reviewer speed and precision items | **not done** (reasons below) | - |

Commits on `bm/core`, oldest first: `23db20ad4` V7a, `5a60e485d` V7b scorer, `0c4263d0d` V7b Q4_0 KV, `0c88a8692` R1, `e26ffbd2d` S5a,
`0925c5909` S5b, `9c66ae256` R2, `0d6237546` V1a, `9abd210d0` R6, `0c63f2479` S5a (working-set skip), `afda555d9` R4, then this guide.

## Building on the box

The packaging script `tools/packaging/build_cuda_windows.py` insists on exactly CUDA 12.9 or 13.0, so on CUDA 12.8 build with plain
CMake from `engine/`. The options below are the script's own `cuda12` set (see its `args = [...]`), with tests on and only sm_70. The
default shape is Qwen3.8-Flash-Next (48 layers, 512 experts, top-10). The `q4_lite` shape (Qwen4-35B-A3B class) is a separate
build, because the geometry is fixed at compile time.

In PowerShell from the repository root, in a shell that has run
`& "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"`
(or inside `cmd /c "vcvars64.bat -vcvars_ver=14.44 && ..."`):

```powershell
$cu = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8"
$common = @("-G","Ninja","-DCMAKE_BUILD_TYPE=Release","-DSTRATA_ENABLE_CUDA=ON","-DSTRATA_BUILD_TESTS=ON","-DSTRATA_NATIVE_EXPERTS=ON",
            "-DSTRATA_PORTABLE=ON","-DSTRATA_EXPERIMENTAL_SM60=ON","-DCMAKE_CUDA_ARCHITECTURES=70",
            "-DCMAKE_CUDA_COMPILER=$cu/bin/nvcc.exe","-DCUDAToolkit_ROOT=$cu")
# default shape (Qwen3.8-Flash-Next)
cmake -S engine -B build-bm-flash @common
cmake --build build-bm-flash -j 12 --target strata qsa_prompt_attn_parity qsa_select_bench fused_gr_bench gr_multi_parity sm70_ungate_test nv_defaults_test
# q4_lite shape (Qwen4-35B-A3B class)
cmake -S engine -B build-bm-q4 @common -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=128
cmake --build build-bm-q4 -j 12 --target strata q4s_parity qsa_prompt_attn_parity qsa_select_bench sparse_check qsa_index_check
```

For BM-V1a, add `-DSTRATA_MSVC_Q4LITE_AVX512=ON` to a second configure (see that item). Before a run, lock the clocks as in the
earlier runs (`nvidia-smi -lgc 1455`) and compare only within one session.

**Models.** The box's model files are not known, so pick from what is there:
- default shape: the smallest realistic Flash-Next GGUF is `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-0000{1,2}-of-00002.gguf`. The next up is
  `...-IQ3_XXS-...`; both have two shards, and you pass the first shard.
- q4_lite: `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-trunk40.gguf` (smallest), or `Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`.
- Synthetic tests (`*_parity`, `*_check`, `qsa_select_bench`, `fused_gr_bench`, `sm70_ungate_test`) need no model.

End-to-end runs below use the engine with the usual serve setup (your run `.bat` / `strata-*.json` with the engine path pointing at
`build-bm-*\strata.exe`). The switches are environment variables, and the engine flags go in the engine arguments. Speed comes from the
engine's `--stats` lines. Recall comes from `terminal\tools\needle_bench.py` against the running server (`--lengths 32k --depths
10,50,90`).

Save everything under `docs/bench-results/2027-01-XX-v100-bigmodels-run<A|C>/core/`, with the stderr of every engine run (it prints
which path each switch took).

---

## Run A

### BM-S5a: io prefetch and the decode gate on Windows

**What changed** (`engine/src/core/expert_source.cpp`, `engine/include/strata/core/expert_source.hpp`, a log line in
`engine/src/program/generate.cpp`). On Linux, io prefetch reads the experts the router look-ahead predicts on I/O threads while the
current layer computes. The decode gate closes that read-ahead when the page cache has no room for it (below 55%) or when it stops
paying. On Windows, `set_io_prefetch` was a no-op. It now has two shapes:

- **Unbuffered** (`--resident-budget-gib` / `--ssd-experts`, the shape for a model larger than RAM). Each prediction is read into a
  stage buffer by `read_direct`, the existing overlapped `FILE_FLAG_NO_BUFFERING` reader, on the I/O workers. The layer that asks for
  it then finds it staged. The gate's room test does not apply (the bytes go to stage buffers, not the file cache). Only its
  usefulness test closes the read-ahead: less than 10% of the read-ahead bytes used, or less than 128 MB read ahead in 16 windows.
  Linux keeps its rule: no io prefetch with unbuffered readers.
- **Mapped** (no budget: the file cache holds what it can). `experts.bin`: each predicted blob is read with a buffered `ReadFile`
  (`FILE_FLAG_RANDOM_ACCESS`) into a scratch buffer. That does the Linux pread's job: the pages land in the file cache, where the
  mapping reads them. With `STRATA_IO_PF_PVM=1` the workers call `PrefetchVirtualMemory` on the mapped range instead, then touch a
  byte per page. A GGUF read in place is staged, as on Linux. The room test uses BM-S5b's free + standby memory.

Windows has no `mincore`. A mapped blob whose four sampled pages are in the process's working set (`K32QueryWorkingSetEx`) is
skipped. Any other blob is read, including one that is only on the standby list. Such a read is a copy out of the file cache, not a
disk read, and the usefulness test closes the read-ahead when it does not pay. The GGUF-in-place and unbuffered shapes stage every
prediction.

**Switches.** `STRATA_IO_PREFETCH=1` turns it on. It stays **off by default on Windows** (`linux_io_defaults()` is false there) until
this run has measured it. The existing knobs apply unchanged: `STRATA_IO_PF_THREADS` (8), `STRATA_IO_PF_GATE=0` (the gate off),
`STRATA_IO_PF_GATE_LO`/`_HI`/`_USEFUL`, `STRATA_IO_PREFETCH_DEPTH` (2 with io prefetch), `STRATA_IO_PF_STAGE=1` (mapped experts.bin:
stage instead of fill), `STRATA_IO_PF_SCHED=1`. New: `STRATA_IO_PF_PVM=1`. The engine prints
`strata generate: Windows io prefetch (BM-S5a, opt-in): ...` with the shape it took.

**Tests** (default-shape build; IQ2_XS Flash-Next; greedy; the same prompt set for every arm):

1. Unbuffered SSD tier. Use the engine args you normally serve with, plus `--ssd-experts` (or `--resident-budget-gib 16`):
   - arm `base`: nothing set
   - arm `pf`: `STRATA_IO_PREFETCH=1`
   - arm `pf-nogate`: `STRATA_IO_PREFETCH=1 STRATA_IO_PF_GATE=0`
   - arm `pf-t16`: `STRATA_IO_PREFETCH=1 STRATA_IO_PF_THREADS=16`

   Per arm: decode tok/s on three 512-token answers after a 4K prompt, and needle_bench 32K. Add `STRATA_IO_STATS=1` to get the
   read-ahead used / unused counts (`pf_used`, `pf_unused`) in the stats lines.
2. Mapped tier (no `--resident-budget-gib` / `--ssd-experts`): arms `base`, `pf` and `pf-pvm` (`STRATA_IO_PREFETCH=1
   STRATA_IO_PF_PVM=1`). With 192 GB the file cache soon holds a small model's experts, so this arm mainly checks correctness and the
   cost of the workers' extra copies. Run it once right after a cold start (reboot, or `RAMMap -Et` to empty the standby list) to see
   the read-ahead work, then again warm.
3. Repeat test 1 with the q4_lite build and Qwen4-35B-A3B-UD-Q4_K_M (`--ssd-experts`).

**Pass criteria.** Greedy output is byte-identical to `base` in every arm: io prefetch changes only when bytes are read, never which
bytes. Needles 3/3. No crash or hang over 20 minutes of serving. Save `S5a-<arm>.log` and `S5a-summary.md`.

**Default flip** (owner): turn the Windows default on for the unbuffered shape if `pf` decodes at least 5% faster than `base` on
both builds and the gate holds (`gate_flips` small, no slowdown when the GPU holds every expert). Do the same for the mapped shape
separately. The ReadFile vs PVM choice follows test 2.

### BM-S5b: Windows room for the gate and the prompt host planner

**What changed.** The survey said the planner "does nothing on Windows". That is not quite right: `host_plan_chunk`
(`generate.cpp`) runs on Windows, but with three weak inputs:
- `sample_host_memory()`: `min(ullAvailPhys, commit available)`, so the file cache's room is clamped by the commit limit, which the
  file cache does not use
- an assumed 1.5 GB/s drive
- a page cache of 0 whenever the tier reads unbuffered. That is correct, so it is unchanged.

The changes:
- `gate_cache_room()` (`expert_source.cpp`), behind `cache_room_ratio()`, has a Windows branch: `GlobalMemoryStatusEx().ullAvailPhys`.
  Microsoft defines it as the free + zeroed + **standby** lists, and the clean file cache sits on the standby list. So it is
  `MemAvailable`'s counterpart, and no `NtQuerySystemInformation(SystemMemoryListInformation)` read is needed. It is read only by the
  decode gate (S5a) and the planner below. Default runs without io prefetch are not affected.
- `STRATA_PREFILL_HOST_PLAN_WIN=1`: the planner's page cache becomes that free + standby figure (less the same 1.2 GiB slack), and
  `drive_read_gbps` asks Windows for the drive class: `IOCTL_STORAGE_QUERY_PROPERTY`, with a seek penalty giving 0.15 GB/s, the NVMe
  bus 2.5 GB/s, and another SSD 0.45 GB/s (the Linux figures). `STRATA_SSD_GBPS` still overrides.

**Why opt-in.** Only the prompt's chunk and ring shape change, never the weights or the routing. But a different chunk changes where
the prompt GEMMs round, so prompt logits can differ in the last bits, and that is not "never changes results".

**Test** (default-shape build, mapped tier, no budget; RAM limited so the file set does not fit, e.g. IQ3_XXS with the RAM copy off or
`--resident-budget-gib 8`; a 20K-token prompt):
- arm `base`: nothing set
- arm `win`: `STRATA_PREFILL_HOST_PLAN_WIN=1`
- arm `win-fast`: `STRATA_PREFILL_HOST_PLAN_WIN=1 STRATA_SSD_GBPS=3.0`

Record the `strata: prefill plan inputs:` and `chunk ... ->` lines, the prompt time, and the file bytes read (`--stats`).

**Pass.** The plan line in `win` names the drive (`C: is NVMe`) and a page cache close to Task Manager's Available. No crash. The
answer is the same as `base`, or differs only late. Save `S5b-<arm>.log`.

**Default flip.** On if `win` is not slower than `base` on the 20K prompt, and faster (Linux measured 2.46x at 450 MB/s) whenever
the file set does not fit.

### BM-R1: non-resident KV pages in the Volta / Turing prompt attention (correctness, default on)

**What changed** (`engine/src/kernels/cuda/qsa_prompt_attn.cu`). `prompt_attn_v70_kernel` (sm_70) and `prompt_attn_kernel` (the
sm_75 v1 kernel) masked only the cells past the chunk. A cell whose page the KV streaming left non-resident (page table -1, row -1)
had K gathered as zeros and scored 0 instead of -inf, so it took a share of the softmax. The decode kernel and the newer kernels
(`S.valid`) mask it. Now:
- the v70 kernel takes one warp ballot of the chunk's rows (`CH == 32`, one cell per lane). A per-element test pushed the FP16
  instance over 128 registers and spilled 4 B, which the ballot avoids.
- the v1 kernel tests `S.row[c] >= 0`. Its PREFETCH variant now also stores the prefetched rows to `S.row`.

While every page is resident, the output is unchanged.

**Test** (either build, no model):
`build-bm-q4\qsa_prompt_attn_parity.exe 32768 2048 5 > R1-parity.txt`. New cases: `(non-resident pages)`, with every 7th page -1
for int8, FP16 and Q4_0 KV. The Q4_0 case runs on the V100 only with `STRATA_PROMPT_ATTN_Q4_V70=1` (V7b), else it is skipped.

**Pass.** Every line PASS and `FAILURES: 0`. The `NEWHASH` of the cases without holes is equal to a build of the parent commit
`0c4263d0d`: bit-identical while every page is resident.

### BM-R2: FP16 range of the Volta / Turing 4P+8C q4_lite expert kernel

**Checked.** Confirmed: `k_q4s_hmma_4p8c` (the Volta default via `STRATA_HMMA_GROUPED=1`) converts the FP32 activations with a bare
`__float22half2_rn`. A down projection whose SwiGLU output reaches 65520 becomes inf. Values below about 6e-5 lose precision as
FP16 subnormals, and below 6e-8 they become 0. The hi+lo kernel (`k_q4s_split_act`) scales per 64 values, but the 4P+8C one does not.
Whether real activations get there was not measured (no GPU here).

**Fix** (`STRATA_HMMA_ACT_SCALE=1`, opt-in; `strata_hmma_grouped_experts.cuh`, `q4s_expert.cu`). A pre-pass takes each token's
largest |x| over the whole row. A token whose exponent is above 14 or below -8 is multiplied by 2^(14-e) before the FP16 rounding,
and its output row by 2^(e-14) after the FP32 accumulation. Both are exact powers of two, so a token inside [2^-8, 2^15) is not
scaled and keeps its bits. A separate template instance is used: the default kernel is unchanged.

**Test** (q4_lite build, no model):
- `build-bm-q4\q4s_parity.exe > R2-default.txt`
- `$env:STRATA_HMMA_ACT_SCALE="1"; build-bm-q4\q4s_parity.exe > R2-scale.txt; Remove-Item Env:STRATA_HMMA_ACT_SCALE`

New cases `[4c]` use inputs x1e5 and x1e-6. Without the switch they print `INFO` with the error, which is the evidence of the
problem (expect inf/NaN or rel_l2 near 1). With it they are a gate at rel_l2 <= 5e-4.

**Pass.** R2-scale: all PASS. R2-default: [4a]/[4b] PASS, with [4b]'s max_rel_l2 equal in both files (the in-range case does not
change).

**Default flip.** On if R2-default shows the failure, R2-scale passes, and a q4_lite prompt (needles, 32K) is unchanged or better
with no measurable prompt slowdown. The pre-pass reads each row once more.

### BM-R4: HC read kernels, weights a row ahead (bit-identical)

**What changed** (`fused_gr.cu`). `gr_down_q8_sm70_v2_kernel` and `gr_up_q8_split_v2_kernel`, the Volta defaults through
`STRATA_GR_Q8_DOWN_MODE=2` / `UP_MODE=2`, now issue row 0's weight loads before the activation staging and its barrier, and row r+1's
while row r computes (a register double buffer). The loads and the arithmetic are the same, in the same order. The down variant runs
for T <= 6 only: at T = 7 and 8 its double buffer spilled under the 3-blocks-per-SM bound, so no such instance is compiled.

**Switch.** `STRATA_GR_V2_PREFETCH=1` (off).

**Test** (default-shape build):
- `build-bm-flash\fused_gr_bench.exe 500 1 8 > R4-base.txt`
- `$env:STRATA_GR_V2_PREFETCH="1"; build-bm-flash\fused_gr_bench.exe 500 1 8 > R4-pf.txt`
- `build-bm-flash\gr_multi_parity.exe`, with and without the switch.

**Pass.** Every `hash` in R4-pf equals R4-base, `0 differing`, and gr_multi_parity passes. **Default flip:** on if the fast-path
time (`fast ... us`) drops at T = 1..6 and decode tok/s (Flash-Next IQ2_XS, greedy, output identical) is not lower.

### BM-V1a: MSVC and the core's CPU vector paths

**Audit.** MSVC never defines `__FMA__`, `__F16C__` or `__AVX512VNNI__`. The core's CPU code does not depend on them:
- The CPU expert kernels (`src/kernels/cpu/*_avx2.cpp`, `*_avx512.cpp`, `expert.cpp`) and the quant tiers (`src/quant/x86/*`) get
  per-file `/arch:AVX2` / `/arch:AVX512` on MSVC (`cmake/backends/cpu.cmake`, `quant.cmake`).
- The runtime dispatch reads cpuid with `__cpuidex` / `_xgetbv` (`expert_layout.cpp`, `q4s_cpu.cpp`).
- The MSVC macro gaps are handled where they matter: `tier_common.hpp` treats MSVC `__AVX2__` as F16C, and `dot_avx512.cpp` /
  `act_avx512.cpp` define `__AVX512VNNI__` under MSVC `/arch:AVX512`.
- `sk_codecs.cpp`'s compile-time `__AVX512VNNI__` branch is not used on x86, where the tiered build (`STRATA_SK_X86_TIERS`) runs.
- The `__FMA__` / `__F16C__` tests left in `iq_avx1.cpp`, `q2_avx1.cpp` and `act_avx.cpp` are `#error` guards for the AVX1 tier.
- strata-engine's q4_lite CPU rows (`q4s_active_isa`) pick AVX-512 on MSVC at run time.
- ggml-cpu (vendored) defines `__FMA__` / `__F16C__` for MSVC itself (`ggml-cpu-impl.h`). Its MSVC native configure does not detect
  AVX512-VNNI, but the core's default x86 build uses Strata's own quant layer, not ggml-cpu's rows.

**The one real gap.** q4lite's own CPU MoE pools (`SpecMoeCpuPool`, the `STRATA_RDNA23` pool) compile their AVX-512 tier only when
`Q4LITE_HAVE_RDNA23_AVX512` is set, and CMake set it for GCC and Clang only. The code already reads cpuid on MSVC
(`rdna23_avx512_supported`). `-DSTRATA_MSVC_Q4LITE_AVX512=ON` now sets it for cl.exe / clang-cl. It is OFF by default: the tier is
bit-exact to the scalar expert by design (`-ffp-contract=off`, `/fp:precise` on MSVC), but that has not been run on Windows.
strata-engine does not call these pools. Its own rows already have AVX-512.

**Test.** Configure a third build dir with `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_MSVC_Q4LITE_AVX512=ON` and run the q4lite CPU
self-test (`rdna23_cpu_moe_selftest` / `q4s_layout_cpu_test`, whichever the build lists under `ctest -N -R "q4s|rdna23"`):
`ctest --test-dir build-bm-q4-avx512 -R "q4s|rdna23" --output-on-failure > V1a-ctest.txt`. **Pass:** 0 ULP, all pass. **Default
flip:** ON after that passes.

### BM-V2a: sweep of STRATA_PF_WMMA=1 and STRATA_Q8_INPLACE=1 (guide only; the owner decides the defaults)

Both change bits (FP16 activations in the MoE prompt GEMM, and the Q8_0 in-place sum order). docs/NVIDIA_V100.md reports +10-13%
prompt and +6.5% decode. One V100, default-shape build, Flash-Next IQ2_XS, int8 KV, greedy:

| Arm | Env |
| --- | --- |
| `base` | none |
| `wmma` | `STRATA_PF_WMMA=1` |
| `inplace` | `STRATA_Q8_INPLACE=1` |
| `both` | `STRATA_PF_WMMA=1 STRATA_Q8_INPLACE=1` |

For each arm:
- needle_bench: `--lengths 32k,64k --depths 10,50,90`
- a 64K prompt's read speed (tok/s) and TTFT
- decode tok/s, median of 6 answers of 512 tokens
- greedy output of three fixed prompts (code, prose, 64K). Save the text and its SHA-256.

**Reading it.** Needles must stay 6/6. A greedy answer that differs is expected, but it must stay coherent: read the diffs. A flip is
worth it if the speed-up holds (+8% prompt for `wmma`, +5% decode for `inplace`) at no needle cost. Save `V2a-<arm>.log`,
`V2a-needles-<arm>.json` and `V2a-summary.md`.

---

## Run C

### BM-V7a: the four `major >= 8` gates

**Audit** (`include/strata/kernels/sm70_ungate.hpp` has the details):

| Gate | Kernel content | Decision |
| --- | --- | --- |
| `router_fuse.cu` `device_ok` (`STRATA_ROUTER_FUSE=1`) | FP32 FMA, shuffles, atomics, 11.5 KB static smem | ungated behind `router` |
| `qsa_index.cu` `device_ok` (`STRATA_QSA_INDEX_FUSE=1`) | FP32, `__half` conversions, shuffles, atomics | ungated behind `qsa_index` |
| `kqp_parallel.hpp` `kqp_parallel_card_props_ok` (`STRATA_KQP_PARALLEL`) | a policy gate. Each sm_80 kernel it reaches keeps its own gate and falls back on sm_70 | ungated behind `kqp` |
| `head_wide.cu` `prepare_lab` / `device` (`STRATA_HEAD_WIDE`) | int8 `mma.m8n8k16` + `cp.async`, compiled only for `__CUDA_ARCH__ >= 800` | **stays gated** |

**Switch.** `STRATA_SM70_UNGATE=1` (or `all`), or a list such as `router,qsa_index`. Unset: as before. Only compute capability 7.x is
affected.

**Tests.**
- `build-bm-flash\sm70_ungate_test.exe` (CPU-only)
- `$env:STRATA_SM70_UNGATE="1"; build-bm-q4\sparse_check.exe > V7a-sparse.txt; build-bm-q4\qsa_index_check.exe > V7a-index.txt`.
  The last line must be `VERDICT: SAME` (the fused router / indexer against the engine's chains, byte for byte).
- End-to-end (q4_lite, Qwen4-35B-A3B-UD-Q4_K_M): decode tok/s and greedy output with `STRATA_ROUTER_FUSE=1 STRATA_QSA_INDEX_FUSE=1`,
  with and without `STRATA_SM70_UNGATE=1`. The output must be identical.
- KQP: `STRATA_KQP_PARALLEL=1` with and without `STRATA_SM70_UNGATE=kqp`. Prompt speed only; the output must be identical.

**Default flip.** Each gate separately, when it is faster and bit-identical.

### BM-V7b: the Volta QSA block scorer (3xFP16 on mma.m8n8k4)

**What changed** (`qsa_select.cu`). `block_scores_sm70_fp16x3_kernel` is the Ozaki 3xFP16 contract of the sm_80 scorer: hi/lo FP16
split, three products in FP32, heads summed in order. It runs on `mma.sync.m8n8k4`:
- 128 threads; 16 queries x 8 tiles of 32 blocks per CTA
- the split Q planes held in smem for all tiles
- XOR-swizzled planes, the next key tile prefetched in registers
- exactly 48 KiB smem, 2 CTAs per SM

The k steps are 4 wide instead of 16, so the scores are not bitwise those of the sm_80 kernel or of the warp kernel.
ptxas sm_70: 164 registers, 0 stack, 49,152 B smem.

**Switch.** `STRATA_SELECT_F16=3` on a Volta card (the same opt-in as on sm_80+). It prints
`qsa select: Volta Ozaki 3xFP16 scorer on mma.m8n8k4`.

**Test:**
- `build-bm-flash\qsa_select_bench.exe 131072 256 3 262144 > V7b-sel-base.txt`
- `$env:STRATA_SELECT_F16="3"; build-bm-flash\qsa_select_bench.exe 131072 256 3 262144 > V7b-sel-f16x3.txt`
- repeat both at `32768 256 3 262144`

**Pass.** `PASS ... accuracy vs FP64`: the fast scorer's error is at most 4x the warp kernel's, or 1e-5 of the score scale. The last
line gives the time (`scores <warp> -> <fast> ms`). In the base run the line reads `fast scorer not available` (SIMT / warp only).
**Default flip:** when the fast scorer time beats the warp scorer, the needles
(64K, default shape) are unchanged, and greedy differs at most late.

### BM-V7b: Q4_0-KV prompt attention on the Volta kernel

**What changed** (`qsa_prompt_attn.cu`). `prompt_attn_v70_kernel` gains mode 4 (`--kv q4_0`). K and V are exact int8 codes (code - 8)
unpacked from the q4_0 blocks. K's per-32-dim scale is applied in FP32 in the scores, folding after each 32-dim half. V's scale is
folded into p per quad pair, using the largest magnitude (q4_0 scales are signed). Before this, the sm_70 Q4_0 prompt ran the decode
kernel one query at a time. ptxas sm_70: 106 registers, 0 stack. `qsa_prompt_attn_parity` runs its Q4_0 cases on sm_70 when the
switch is set.

**Switch.** `STRATA_PROMPT_ATTN_Q4_V70=1` (off). `STRATA_PROMPT_ATTN_Q4=0` still forces the old kernel.

**Test:** `$env:STRATA_PROMPT_ATTN_Q4_V70="1"; build-bm-q4\qsa_prompt_attn_parity.exe 32768 2048 5 > V7b-q4-parity.txt` (also `1500
1500 5`). **Pass:** the `q4_0` lines (with and without holes) PASS: vs FP64 within 4x the FP32 kernel's error, and new vs old within
1e-4 of the scale. The per-chunk time should beat the old kernel's. End-to-end: q4_lite `--kv q4_0`, a 32K prompt, prompt tok/s with
and without the switch, needles 3/3.

### BM-R6: 4P+8C consumers skip zero-padding tiles (bit-identical, on)

`k_q4s_hmma_4p8c`'s consumer warps multiplied all 6 row tiles even when the expert's tile held fewer tokens (kMCap 192, about 64 on
average). A warp-uniform guard skips a 16-row tile wholly past `nt`. The epilogue never stores those rows, so the output is
bit-identical. It is a guard, not a break, so the loop stays unrolled and the accumulators stay in registers (ptxas sm_70: 168
registers, 32 B stack as before, 0 spill). It also runs on sm_75.

**Test.** `build-bm-q4\q4s_parity.exe` passes with [4b] rel_l2 unchanged from the parent commit. Time a q4_lite 8K prompt (prompt
tok/s) against the parent commit `0d6237546`. If it is slower, revert; there is no switch.

---

## Skipped or not done

- **BM-S5c (KV SSD spill on Windows): not done.** The Linux spill is part of the "lazy" KV host arena (`layer.cpp` ~1876-1914, all
  `#if defined(__linux__)`). It reserves an address range with `mmap(MAP_NORESERVE)` or an unlinked `mkstemp` file, pins only the
  steps in use, and releases them (`KvLazy`, with the madvise and `cudaHostRegister` bookkeeping around it). A Windows port means
  porting that whole arena (`VirtualAlloc` reserve/commit or a `FILE_FLAG_DELETE_ON_CLOSE` section, ranged `cudaHostRegister`,
  `DiscardVirtualMemory`), not only the file. That is too large for this pass. BM-R1 fixes the masking such a spill would need.
- **BM-V7c (Volta DFlash2 drafter): not done.** It needs two new kernels (a BF16-free attention and an i8h INT8 GEMM) and their
  dispatch. The drafter is 7-10% slower than plain decode on the V100, so it would not be the default there even when faster. Also,
  upstream `ad19a3964` (v0.2.49) changes `dflash2.cpp` / `vhead_bitplane.cu`, so this work should follow that merge.
- **BM-R3 (int8 p.v `vup`/`vdown`): not done.** `vup * vdown` is 1 within 2^-24 relative. That is below the FP16 rounding of p that
  follows. It is opt-in by nature, and the fix needs a kernel flag for every kernel that uses the pair.
- **BM-R5: not done as such.** R1's ballot replaced the per-element row test. The remaining `x == -INF ? 0 : exp2f` is a select, not
  a branch.
- **BM-R7, R8, R9, R10, R11: not done.** Each is a restructure of a hot kernel that needs on-box ncu iteration (V gather, p.v B
  operand, i8h 32x32 tile, the k_q4s_tc register stage, the PF_WMMA X double buffer). The reviewer's descriptions are plausible, and
  the lessons (10, 12) apply. They stay for a follow-up with the profiler.

## What was checked locally

No GPU and no full build (the owner's rule). Each touched file was compiled alone with the build's own flags (from a q4_lite
`compile_commands.json`), with `-Xptxas -v` for the .cu files.

| File | sm_70 | other | New-kernel ptxas (sm_70) |
| --- | --- | --- | --- |
| `qsa_select.cu` | ok | sm_86 ok | `block_scores_sm70_fp16x3_kernel` 164 regs, 0 stack, 0 spill |
| `qsa_prompt_attn.cu` | ok | sm_75 ok, sm_86 ok | v70 mode 0: 132 regs (was 128), mode 1: 128, mode 3: 127, mode 4 (new): 106; all 0 stack. sm_75 v1 kernels: 0 stack |
| `q4s_expert.cu` + `strata_hmma_grouped_experts.cuh` | ok | sm_75 ok, sm_86 ok | 4P+8C sm_70, every C / DN / SC instance: 168 regs, 32 B stack (as before; not a spill), 0 spill. sm_75: C = 1, 7: 48 B stack / 4 B spill, the same as the parent commit. C = 3, 5 went from 48 B / 4 B spill to 32 B / 0 with R6 |
| `fused_gr.cu` | ok | sm_86 ok | v2 down/up, PF: 39-80 regs, 0 stack for the instances that can launch |
| `expert_source.cpp`, `generate.cpp` (cl.exe, q4_lite flags) | ok | - | - |
| `q4s_parity.cpp`, `qsa_prompt_attn_parity.cpp` (cl.exe) | ok | - | - |
| `q4_moe_cpu.cpp`, `q4_moe_cpu_rdna23.cpp` with `Q4LITE_HAVE_RDNA23_AVX512` (cl.exe) | ok | - | - |

The settings register (`terminal/data/settings-register.json`, `tools/settings_register.py --check`) does not list the new names
`STRATA_IO_PF_PVM`, `STRATA_PREFILL_HOST_PLAN_WIN`, `STRATA_HMMA_ACT_SCALE`, `STRATA_GR_V2_PREFETCH`, `STRATA_SM70_UNGATE` and
`STRATA_PROMPT_ATTN_Q4_V70`. The Ling32 `STRATA_L32_MLA_*` names were already missing. The generated file was left alone to avoid
merge conflicts: after the merge, run `python tools/settings_register.py` and give those names status `opt-in`.

Not checked here:
- The default-shape (Flash-Next) compile of `expert_source.cpp` and `generate.cpp`. The new code has no geometry dependence, but the
  box's default-shape build is the first real compile.
- Linux: the Linux branches were kept textually, and `io_direct_pf_` is never set there.
- Every GPU behaviour.
