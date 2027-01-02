# V100 BigModels: runs A, B and C

This branch (`Claude-BigModels`) does two things:
1. Runs models that are bigger than VRAM + RAM by streaming from the SSD. The flagship is DeepSeek-V4.1-Flash at its
   official FP8/FP4 precision (510 GB).
2. Brings the V100 (sm_70) paths of every engine up to the techniques of the Ling32 MLA work.

The branch sits on top of the upstream v0.2.49 merge (`merge/v0.2.49`). Engines build as 0.1.101, or 0.1.101.1 after
`release_fox.py prepare`.

**Nothing here has been built in full or run on a GPU.** On the dev PC, the changed `.cu` files were compile-checked one at a
time for sm_70 (and sm_86 where relevant), with ptxas register and stack counts, and the Python tests were run. The first full
builds happen on the box, so expect a fix or two. Send the failing log and I'll fix it.

**Every new path is behind a switch and off by default**, unless its section says it is bit-identical or a confirmed
correctness fix. Each item's section gives its switch, its test, what passing means, and when a default should flip.

## The guides

| Area | Guide | Runs |
| --- | --- | --- |
| Core engine (Qwen3.8-Flash-Next, q4_lite) | [core.md](core.md) | A, C |
| DeepSeek-V4.1 at official precision | [ds-official.md](ds-official.md) | B |
| DeepSeek-V4.1: SSD reads and sm_70 kernels | [ds-perf.md](ds-perf.md) | A, B, C |
| Ling32 + Glimmer | [ling32-glimmer.md](ling32-glimmer.md) | A, C |
| NemoChonk (Mistral 5) | [nemochonk.md](nemochonk.md) | A, C |
| Hy4 (both programs) + Inkling | [hy4-inkling.md](hy4-inkling.md) | A, B |

## Before the runs

1. **Check out the branch.**
   ```
   git fetch origin
   git checkout Claude-BigModels
   git pull
   ```
2. **Start the downloads early.** The last two are large.

   | Model | For | Size |
   | --- | --- | --- |
   | Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (2 shards); q4_lite: Qwen4-35B-A3B IQ2_S-trunk40 or UD-Q4_K_M | core | see core.md |
   | Ling-3.2-Air SQ-96 + the MTP sidecar | ling32 | 80.9 + 0.9 GiB |
   | Glimmer UD-Q4_K_XL, UD-Q6_K_XL, Q8_0 | glimmer sweep | 10.7–29.6 GB |
   | NemoChonk-Nano-95B-A7B Ultra | nemochonk | 47.2 GiB |
   | Hy4 SQ-128 (strata-hy4) and a Q4_K_M GGUF (strata-hy4-gguf) | hy4 | see hy4-inkling.md §1 |
   | Inkling-2-Mini SQ build (+ the DFlash2 drafter) | inkling | see hy4-inkling.md §1 |
   | DeepSeek-V4.1-Flash GSQ-RCO IQ2_XXS + the Engram | ds-perf (runs B, C) | 129 GiB + 103 GiB |
   | **DeepSeek-V4.1-Flash-1214 official shards** (deepseek-ai) | ds-official (run B) | **475 GiB download, then a 278 GiB repack** |

3. **Lock the clocks** (`nvidia-smi -lgc 1455`). Compare speeds only within one session, as in runs 1–15.

## Run A: kernels, Windows SSD paths, decode items

Kernel tests that need no model come first in every guide. Run them before the model tests.

- **core.md, "Run A":**
  - S5a: Windows io prefetch and decode gate
  - S5b: prompt planner inputs
  - R1: non-resident KV pages, a correctness fix, on
  - R2: FP16 range of the q4_lite experts
  - R4: HC reads, a row ahead
  - V1a, and the V2a sweep
- **ds-perf.md, "Run A":**
  - V1d: CPU lane check
  - R20: lean decode attention
  - R23: warp routing picks
- **ling32-glimmer.md, steps 1–6:**
  - V1b: MSVC SIMD, on, bit-identical
  - V3: sm_70 prefill tile
  - R47: S8 GEMV rows
  - S5d: pageable tail
  - the MTP and Glimmer build sweeps
- **nemochonk.md:**
  - the kernel tests
  - S5e: unbuffered reads
  - N1: FP16 range audit
  - N2: FP16 trunk cache
  - the V2c sweep
- **hy4-inkling.md §3–4:**
  - V6: native sm_70 MLA
  - R30: FP16 clamp, on
  - R31: row-major B
  - R32: sm_70 GEMM loops, on, with a legacy A/B build
  - I1: FP16 drafter
  - R60: word loads
- **From the upstream merge:** `gdn_parity` on the default shape, with and without `STRATA_GDN_SPLIT=1`. It must pass in both
  cases. This confirms keeping the fork's batched GDN commit over upstream's q4_lite-only rule. Build it in core.md's
  `build-bm-flash` folder (add `gdn_parity` to the target list), then run:
  ```
  build-bm-flash\gdn_parity.exe > gdn-default.txt
  $env:STRATA_GDN_SPLIT=1; build-bm-flash\gdn_parity.exe > gdn-split.txt; Remove-Item Env:STRATA_GDN_SPLIT
  ```

## Run B: big models from the SSD

- **ds-official.md (the flagship):**
  1. Download the official checkpoint.
  2. Repack with `--verify`.
  3. FP8 parity test.
  4. Model runs with the placement log and the SSD read counters.
  5. Coherence check against the IQ2_XXS build.
- **ds-perf.md, "Run B":**
  - expert reads over several drives (`DS4_STORE_MIRROR`; needs a second drive with a copy)
  - the `expert reads:` stats line
  - the warm-up into the RAM store
  - the read-ahead, threads and split sweep
- **hy4-inkling.md §5:** H1, the hy4-gguf SSD tier with a capped RAM tier so that the SSD really runs on the 192 GB box, and
  the drive-speed probe.

## Run C: prompt kernels

- **core.md, "Run C":**
  - V7a: sm_80 gates lifted
  - V7b: Volta block scorer
  - V7b: Q4_0-KV prompt attention
  - R6: padding skip, on, bit-identical
- **ds-perf.md, "Run C":**
  - V4a: WMMA prompt attention
  - V4b: m8n8k4 MXFP4 expert kernel
  - the 16K/32K prompt A/B
- **nemochonk.md:**
  - V5a: GDP scan on WMMA
  - V5b: quantised-KV MQA on WMMA

## Results

Save each run under `docs/bench-results/2027-01-XX-v100-bigmodels-run<A|B|C>/<area>/`. The file names are listed in each
guide. Keep every engine run's stderr, because it says which path each switch took. Commit the folders, push, and tell me
"results are up". I'll read them, decide which defaults can flip, and fix what failed.

## Not done in this batch (see each guide's "not done" section)

- **Mistral 5 at full precision.** The Ultra pack has an 8-bit trunk, not BF16. Running Mistral's original BF16 trunk needs a
  new loader in ncx.
- **Left out for size, or because they need profiler data first:**
  - core: S5c, V7c, R7–R11
  - dsv41: R21, the m8n8k4 kernel for the IQ types
  - ling32: R45, R46, V8
  - glimmer: G2
  - hy4 / inkling: R33–R35, R61, R62
  - nemochonk: R51
- **Taken over by upstream v0.2.49's new Volta kernels:** glimmer G1 and R40–R44.
