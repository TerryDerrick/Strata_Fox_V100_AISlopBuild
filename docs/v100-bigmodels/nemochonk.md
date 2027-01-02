# NemoChonk on the V100: v100-bigmodels work (branch `bm/nemochonk`)

Engine: Mistral 5 NemoChonk-Nano-95B-A7B, program `ncx` (shipped as `strata-nemochonk.exe`). Box: one Tesla V100-SXM2-32GB (sm_70),
192 GB RAM, Windows 11, MSVC 14.44, CUDA 12.8. Every new path is behind a switch and off by default unless the item says it is provably
bit-identical. Results go under `docs/bench-results/2027-01-XX-v100-bigmodels-run<A|B|C>/`.

## 0. First: what the Ultra pack really holds (read before the N-items)

The Ultra pack (`NemoChonk-Nano-95B-A7B-Ultra.strata`, 47.22 GiB) does **not** carry a BF16 trunk. Its manifest (section 0, read over HTTP
Range from `strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata` at revision d3b31049) lists 805 trunk tensors:

| format | tensors | bytes | what |
|---|---|---|---|
| S8_K (8-bit, 64-column scales, FWHT-128 rotated) | 146 | 4.566 GiB | every large linear: `w_gdp_in`, `wo`, `wq`, dense FFN `w1`/`w2`, shared experts, `tok_embeddings`, `output` |
| BF16 | 156 | 0.385 GiB | router `gate`, latent `routed_expert_up/down_proj`, DSA `wk`/`wv`, indexer, `w_conv1d` |
| F32 / U8 | 503 | 0.002 GiB | norms, biases, logits |

The experts keep the original MXFP4 (42.22 GiB). So "full precision" on this pack means "MXFP4 experts at their official precision plus an
8-bit trunk"; a BF16 trunk would need the original 63 GB safetensors, which `ncx` does not load. The V100 prefill runs the S8_K trunk
through `trunk_f16` (dequantise to FP16 + cuBLAS FP16 tensor cores) and the small BF16 matrices through `k_bf16_gemm_wmma`.

## 1. Build on the box

From the repo root in PowerShell (x64 Native Tools not needed: build.py calls vcvars):

```powershell
# one architecture = a much faster build; the package default (cuda12) is 61;70;75;80;86;89;90;120a
python tools/packaging/nemochonk/build.py --backend cuda --variant cuda12 --cuda-archs 70 --build-dir build-nc70 --out dist-nc70
# or plain CMake (the ncx tree):
cmake -G Ninja -S engine/src/nemochonk -B build-nc70 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-nc70 --target ncx ncx_win_direct_test
```

The program is `build-nc70\ncx.exe`. `120a` (in the default cuda12 list) needs CUDA >= 12.8; the separate `ncx_sm120` library is only
built when 120 is in the list, so `--cuda-archs 70` skips it entirely. CUDA 12.8 + MSVC 14.44 on the development PC compiled
`ncx_sm120_v3.cu` for `sm_120a` per file without errors (warnings only), so `120a` is fine with CUDA 12.8 on MSVC; the full default
list was not built (owner's rule: no full builds on that PC).

## 2. Model files

| test | needs |
|---|---|
| `ncx_win_direct_test`, `ncx v70test` | nothing (no model) |
| everything else | the **Ultra** pack (main); Compact optional for the A/B of V2c |

Download Ultra with the Control (Models, NemoChonk, Ultra, Download) or the CLI, then find the path:

```powershell
strata install --family nemochonk --model Ultra --yes
strata models explain nemochonk/Ultra                      # prints where the .strata file is
$U = "<path printed above>\NemoChonk-Nano-95B-A7B-Ultra.strata"
$NCX = ".\build-nc70\ncx.exe"
$R = "docs\bench-results\2027-01-XX-v100-bigmodels-runA"; mkdir $R
python -I engine\tests\nemochonk\ncx_golden_cmp.py --make-prompts $R\ab_prompts.json   # 6 prompts, 84..6000 tokens, no tokenizer needed
```

Common commands used below (run each from the repo root; `NCX_*` set in the same shell, cleared with `Remove-Item Env:NCX_...`):

```powershell
# golden: per-position top-64 logits of every prompt -> <dir>\<id>.bin (tmax 1024 = the V100 default)
& $NCX golden --model $U --prompts $R\ab_prompts.json --out <dir> --ctx 8192 --tmax 1024 2> <dir>.log
# bench: prefill 4096 tok/s + decode 128 tok/s, JSON on stdout (NCX_PROF=1 adds the per-phase prefill breakdown on stderr)
& $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 128 --ctx 8192 > <name>.json 2> <name>.log
# A/B of two golden folders: byte identity, top-1 agreement, KL over the base top-64
python -I engine\tests\nemochonk\ncx_golden_cmp.py <base dir> <new dir> --json <name>.cmp.json
```

Take the baseline once per run, with no switch set: `golden -> $R\base`, `bench -> $R\base_bench.json`. Lock the clocks as in earlier runs
and compare only within one session. If you have the teacher set of the sp-fleet runs (10 prompts, 1403 positions), also run
`golden --teacher-dir <teacher>`: the reference quality line for the V100 is **top-1 92.09 % / KL 0.0839** (ncx_arch.hpp, VOLTA entry).

## 3. Items

### Kernel tests first (no model)

```powershell
.\build-nc70\ncx_win_direct_test.exe D:\ncx_wd_test.bin   > $R\win_direct_test.txt   # use a path on the SSD that holds the packs
& $NCX v70test                                              > $R\v70test.txt 2>&1
```

`ncx_win_direct_test` must print `PASS` with every case `unbuffered`. `ncx v70test` must print `v70test PASS` (it lists the GDP and MQA
lines described under V5a / V5b with the time of each side, and the `N1 row-scaled FP16` line: the exact route is bit-identical to the old
conversion on rows inside the FP16 range, exact on the two rows that leave it, and the audit counts are right). `ncx v70test gdp|mqa|n1`
runs one part. `NCX_V70_FORCE=1` runs the sm_70 parts on a newer card, but only with a binary built for `70` alone (the driver JIT-compiles
the compute_70 PTX, so the sm_70 kernel bodies run): a functional check, not a timing. Save both files.

Before the box: `ncx` was built (sm_70, MSVC 14.44, CUDA 12.8) with every item except the last `v70test` edits (the `n1` part and
`NCX_V70_FORCE`), which were compile-checked per file only; `ncx_win_direct_test` was built and passed on the development PC. No GPU path
of any item has run yet: the box run is the first execution.

### BM-S5e: unbuffered overlapped expert reads on Windows (Run A)

- **What:** `Pack::pread_direct` (ncx_pack.cpp) reads expert slabs with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`: the sector-aligned
  span goes into a per-reader page-aligned bounce buffer in up to 4 pieces in flight, then the wanted bytes are copied out (straight into the
  destination when offset, length and address are aligned). Used by `pread_expert` (.strata and single-file .gguf) and by the span loop of
  `pread_experts_batch`. A volume that refuses unbuffered handles, or any failed read, falls back to the old buffered `ReadFile`.
  The KV spill file stays buffered: its row-sized unaligned writes would need read-modify-write, and it is created
  `FILE_ATTRIBUTE_TEMPORARY`, so on a 192 GB box it lives in the file cache, which is what you want for it.
- **Switch:** `NCX_WIN_DIRECT=1`, default **0**. Bytes delivered are the file's bytes: bit-identical by construction.
- **Test:** `ncx_win_direct_test` (above). Then the pack at a RAM budget that forces SSD streaming, so the reads matter:
  ```powershell
  $env:NCX_WIN_DIRECT=""; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 256 --ctx 8192 --ram-gib 24 > $R\s5e_off.json 2> $R\s5e_off.log
  $env:NCX_WIN_DIRECT="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 256 --ctx 8192 --ram-gib 24 > $R\s5e_on.json 2> $R\s5e_on.log
  $env:NCX_WIN_DIRECT="1"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\s5e_golden --ctx 8192 --tmax 1024 --ram-gib 24
  ```
  Do the baseline golden for this item with the same `--ram-gib 24`. Watch the Task Manager "Cached" memory during both runs (note it).
- **Pass / flip:** golden byte-identical (`ncx_golden_cmp` exit 0); decode tok/s with `NCX_WIN_DIRECT=1` >= off and no read errors in the
  log. Flip the default when decode is >= 3 % faster at a streaming budget, or equal speed with clearly less cached memory.

### BM-N1: BF16 / FP16 range audit of the trunk (Run A)

- **Evidence gathered here** (HTTP Range fetch of the real Ultra pack, 711 MB: all 156 BF16 trunk tensors and 12 S8_K tensors of layers
  0, 1, 5, 70, 71, dequantised exactly as `k_dequant_q8_h` does, FWHT included): 531 M values, **0 above 65504**, largest |w| = 2.39
  (BF16 `routed_expert_up_proj`) and 1.90 (S8_K `ffn.w2`). 0.4 % of the values are nonzero below 2^-14: they become FP16 subnormals with
  an absolute error <= 2^-25 = 3e-8, far below the 2^-11 relative rounding of a normal weight (about 5e-6 at |w| = 0.01). Activations: the
  relu^2 inputs of `w2` are clamped at CLAMP^2 = 256, the other GEMM inputs are RMS-normed or attention averages. **So the old FP16 path is
  not known to saturate anything; no correctness bug was found.** The runtime counter below settles the activation side on real prompts.
- **What:** `NCX_F16_AUDIT` scans every trunk matrix the FP16 path converts at load (temporary buffers, freed before the expert pool is
  sized) and logs `[ncx] f16-audit: N trunk matrices ... saturating / subnormal / non-finite`, plus one line per flagged matrix.
  `NCX_F16_AUDIT=2` also counts the activations of every FP16 trunk GEMM and every sm_70 BF16 WMMA GEMM and prints
  `[ncx] f16-audit activations: ...` at exit. `NCX_F16_ROWSCALE=1` is the exact route: activation rows (and S8_K rows the audit flagged)
  are scaled by a power of two into range and the outputs scaled back; rows inside the range get the scale 1.0 (bit-identical there).
- **Switches:** `NCX_F16_AUDIT` default **1** on sm_70 / sm_75 (log only, nothing else changes; 0 = off), `2` = + activation counts.
  `NCX_F16_ROWSCALE` default **0**.
- **Test:**
  ```powershell
  $env:NCX_F16_AUDIT="2"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\n1_audit --ctx 8192 --tmax 1024 2> $R\n1_audit.log
  $env:NCX_F16_AUDIT=""; $env:NCX_F16_ROWSCALE="1"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\n1_rowscale --ctx 8192 --tmax 1024 2> $R\n1_rowscale.log
  python -I engine\tests\nemochonk\ncx_golden_cmp.py $R\base $R\n1_audit
  python -I engine\tests\nemochonk\ncx_golden_cmp.py $R\base $R\n1_rowscale
  ```
- **Pass / flip:** both golden folders byte-identical to base. `n1_audit.log` should show `0 saturating` for the weights and for the
  activations. **If the activation line reports any saturating value**, the old path changed values: then `n1_rowscale` will differ from
  base (that difference is the fix) and `NCX_F16_ROWSCALE` should default on; send the log lines.

### BM-N2: FP16 trunk weights cached across prefill GEMMs (Run A)

- **What:** `NCX_F16_CACHE=1` dequantises the S8_K layer weights to FP16 once at load (the same kernel `trunk_f16` runs per GEMM) into one
  VRAM arena; `trunk_f16` then reads them. Same bytes into the same cuBLAS call: bit-identical. It costs about **6 GiB** on Ultra, taken
  before the expert pool is sized (the pool gets that much less), so decode may lose pool hits. The estimate of the gain: per 1024-token
  chunk the dequant moves about 9 GiB (3 GiB int8 read + 6 GiB FP16 write), tens of ms against about 1.3 s of chunk time, so expect
  **1-3 % prefill**, more at small `--tmax`.
- **Switches:** `NCX_F16_CACHE` default **0**; `NCX_F16_CACHE_GIB=<GiB>` caps it (matrices taken in layer order).
- **Test:**
  ```powershell
  $env:NCX_F16_CACHE="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 128 --ctx 8192 > $R\n2_bench.json 2> $R\n2_bench.log
  $env:NCX_F16_CACHE="1"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\n2_golden --ctx 8192 --tmax 1024
  $env:NCX_F16_CACHE="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 128 --ctx 8192 --tmax 512 > $R\n2_bench_t512.json
  ```
  (and the base bench at `--tmax 512` for the last one). The log line `NCX_F16_CACHE: N trunk matrices held as FP16 (x GiB)` must appear.
- **Pass / flip:** golden byte-identical. Flip only if prefill gains >= 3 % **and** decode loses < 1 % (compare `expert_hit_rate` and
  `decode_tok_s` in the JSON). With a 6 GiB pool cost a flip is unlikely for Ultra; it may pay for Compact.

### BM-V2c: A/B sweep of existing switches (Run A, guide only)

No code. Each line is one bench + one golden, compared with the base:

| run | settings |
|---|---|
| v2c_ppdp4a | `$env:NCX_PP_DP4A="1"` (Pascal DP4A trunk prefill; off on Volta today) |
| v2c_gdp4a2 | `$env:NCX_GROUPED_DP4A="2"` (DP4A X16 grouped expert prefill; Volta uses FP16 WMMA grouped experts) |
| v2c_tmax2048 | `--tmax 2048` on the command line (Volta default 1024) |

```powershell
$env:NCX_PP_DP4A="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 128 --ctx 8192 > $R\v2c_ppdp4a.json
$env:NCX_PP_DP4A="1"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\v2c_ppdp4a --ctx 8192 --tmax 1024
```
(same for the other two; for tmax also run the golden with `--tmax 2048`). **Flip** a setting when prefill gains >= 5 % and the A/B keeps
top-1 agreement >= 99.5 % with KL mean <= 2e-3 (these paths change arithmetic), confirmed by the teacher line if you have it.

### BM-V5a: GDP chunk-16 WY scan on the sm_70 tensor cores (Run C)

- **What:** `k_gdp_wy_prep_c16_v70` + `k_gdp_wy_scan_c16_v70` (ncx_gdp_prefill.cuh): the sm_75 chunkwise WY algorithm (same workspace, same
  scalar forward substitutions) with the three matrix products on WMMA: the Gram as 9 lower-triangle 16x16x16 tiles, the projection and
  the rank-48 state update as m32n8k16 with the FP32 state held in the accumulator fragment across chunks. Replaces the per-token scalar
  `k_gdp_scan_prompt_v70` for the 32 GDP layers when on. ptxas sm_70: prep 96 registers, 0 stack, 47.1 KiB smem (2 blocks/SM);
  scan 124 registers, 0 stack, 24 KiB smem. Not bit-identical to anything (WMMA summation order, FP16 operands as on sm_75).
- **Switch:** `NCX_GDP_WY70=1`, default **0** (needs T >= 32 per chunk; decode is unchanged).
- **Test:** `ncx v70test gdp` lines `GDP WY70 vs scan_prompt_v70, T=1024` and `T=100`: out / state cos >= 0.9995 and rel-L2 < 3e-2, plus the
  time of both sides. Then
  ```powershell
  $env:NCX_GDP_WY70="1"; $env:NCX_PROF="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096 --gen 128 --ctx 8192 > $R\v5a_bench.json 2> $R\v5a_bench.log
  $env:NCX_PROF=""; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\v5a_golden --ctx 8192 --tmax 1024
  python -I engine\tests\nemochonk\ncx_golden_cmp.py $R\base $R\v5a_golden --json $R\v5a.cmp.json
  ```
  (and a base bench with `NCX_PROF=1` for the `g_scan` phase comparison).
- **Pass / flip:** v70test PASS; golden A/B top-1 >= 99.5 %, KL mean <= 2e-3 (teacher line within 0.1 of 92.09 / 0.0839 if available);
  PP4096 faster. Flip the default when all three hold.

### BM-V5b: DSA MQA prefill on WMMA for a quantised KV cache (Run C)

- **Found:** the sm_70 WMMA MQA kernel already exists (`k_mqa_prefill_wmma_v70`, `NCX_MQA_V70`, on by default) but only for a BF16 KV cache;
  a Q8_0 / Q4_0 cache (auto-selected at long contexts to keep pool room) fell back to `nc_mqa_attention`'s scalar split-KV path. The
  indexer also already has an sm_70 WMMA kernel (`k_dsa_indexer_scores_wmma_v70`).
- **What:** the kernel takes the KV format as a template: Q8_0 / Q4_0 rows are dequantised to FP16 in registers during the register
  prefetch of the next key tile (`mqa70::kvq_to_h8`, the arithmetic of the sm_75 kernel's staging). BF16 is unchanged (bit-identical).
- **Switch:** `NCX_MQA_V70Q=1`, default **0**.
- **Test:** `ncx v70test mqa` lines `MQA WMMA v70 {BF16,Q8_0,Q4_0} {dense,sparse}`: cos >= 0.9999 and max |diff| < 2e-2 against
  `nc_mqa_attention` (this also gives the existing BF16 kernel its first parity test). Then at a context where the engine picks Q8_0:
  ```powershell
  & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096,32768 --gen 64 --ctx 65536 --kv q8_0 > $R\v5b_off.json
  $env:NCX_MQA_V70Q="1"; & $NCX bench --model $U --prompts $R\ab_prompts.json --ids 4096,32768 --gen 64 --ctx 65536 --kv q8_0 > $R\v5b_on.json
  & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\v5b_base_q8 --ctx 8192 --tmax 1024 --kv q8_0
  $env:NCX_MQA_V70Q="1"; & $NCX golden --model $U --prompts $R\ab_prompts.json --out $R\v5b_q8 --ctx 8192 --tmax 1024 --kv q8_0
  python -I engine\tests\nemochonk\ncx_golden_cmp.py $R\v5b_base_q8 $R\v5b_q8
  ```
- **Pass / flip:** v70test PASS; golden A/B top-1 >= 99.5 %, KL mean <= 2e-3; prefill at 32768 faster. Flip when all hold.
- The `nc_unit_test` MQA / indexer tests stay skipped below sm_80: they test the nc_kernels.cu sm_80 BF16 `mma.sync` kernels of the other
  engine tree (`strata-nemochonk` PR engine), which have no sm_70 version; the shipped ncx sm_70 kernels are covered by `ncx v70test`.

### BM-V1c: MSVC SIMD macros in the CPU expert code (audit, no change)

The ncx CPU experts (`ncx_cpu_expert*.cpp`) never test `__FMA__` / `__F16C__` / `__AVX512VNNI__`: the ISA tiers are chosen at run time
(`cpu_has`), the tier TUs get `/arch:AVX2` or `/arch:AVX512` from CMake on MSVC, and AVX-VNNI is a CMake compile check
(`NCX_CPUX_HAVE_AVXVNNI`). `nc_cpu_mxfp4_avx2.cpp` already accepts `_MSC_VER` in place of `__FMA__` / `__F16C__`, and the vision CPU code
defines its target macros for MSVC. Only `pack/nemochonk_cpu_kernels.cpp` (the integration-pack tree, not built for the ncx package) tests
`__AVX512VNNI__` / `__AVXVNNI__`; on MSVC it silently takes its non-VNNI branch, which is correct, only slower. Nothing to fix for the box.

### Build helper: `build.py --cuda-archs` help

The help now prints the real defaults from the tables (cuda12 = `61;70;75;80;86;89;90;120a`, 120a needs CUDA >= 12.8).

### Review items

- **BM-R50 (dm prequant reuse): not done, the premise does not hold for the packs this box runs.** In a `.strata` pack the GDP input
  projection is one fused S8_K matrix (`w_gdp_in`, 18528 x 3072) and one `qlin` call; the six-call path is `split_in`, which only GGUF
  builds have, and there the parts are IQ codecs that use the IQ GEMV (which already has `x_prequant`) or the fused `launch_gdp_in_iq6`
  kernel. At T = 1 no two dm / qsub GEMVs of a `.strata` layer share an input, so there is nothing to reuse.
- **BM-R51 (grouped FP16 experts, 2x4 warp tile): deferred.** The claim is right (1 B + up to 4 A `load_matrix_sync` per 4 MMAs), but at
  `--tmax 1024` a work item holds about 20 pairs on average (10240 routed pairs / 512 experts), so most items fill 1-2 of the 4 A tiles and
  the A reloads the change saves are few; the remap also rewrites the epilogues of both `k_expert_w1_h2` and `k_expert_w2_h2`. Worth a
  measurement run (`NCX_PROF=1` grouped-expert phase at PP4096) before the refactor.

## 4. Files to save per run

Run A: `win_direct_test.txt`, `base*`, `s5e_*`, `n1_*`, `n2_*`, `v2c_*`, all `.cmp.json`, and the logs. Run C: `v70test.txt`, `v5a_*`,
`v5b_*`. Keep every `*.log` (the `[ncx]` lines carry the switch confirmations and the audit counts).
