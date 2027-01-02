# V100 BigModels batch 2: ling32 (branch `bm2/ling32`)

Three items from [EXTERNAL_COMPARISON.md](EXTERNAL_COMPARISON.md) "Start here" (rows 5, 6, 7; sections 1 and 2):

| ID | What | Switch (default) | Bit-identical? |
| --- | --- | --- | --- |
| BM2-5l | LOP3 magic nibble->fp16 decode of S4_K in the BM-V3 sm_70 tile | `STRATA_L32_S4_LOP3` (**on inside V3**; `=0` off). V3 itself stays opt-in (`STRATA_L32_V3`), so the default path is unchanged | yes, proven for all 2^32 payload words |
| BM2-6l | Run-time probe of the hand-written WMMA fragment maps before BM-V3 runs; fallback to the default sm_70 path on failure | none (always on when `STRATA_L32_V3` is set on a cc 7.0 device) | n/a (a gate) |
| BM2-7l | Aligned in-place repack of the GPU-resident S4/S5/S6 expert slabs, so `row_dot` reads whole words | `STRATA_L32_ROWDOT_PACK=1` (off) | yes (same values, same arithmetic per lane) |

Box, builds and clock locking: as in [ling32-glimmer.md](ling32-glimmer.md) ("Builds": `build-bm-l32`, about 9 minutes).
The new test target is `ling32_bm2_test` (no model, a ctest entry). Save outputs under
`docs/bench-results/<date>-v100-bigmodels-run<X>/ling32-batch2/`.

**Nothing here has been built in full or run on a GPU.** Every touched `.cu` was compiled on its own with nvcc 12.8 for sm_70
(ptxas `-v`) and sm_86; the bit-level formulas were checked with Python emulations (below).

## BM2-5l: LOP3 S4 decode (`ling32_dev.cuh` `decode8_s4_lop3`, used in `ling32_volta.cuh` `v3_tile`)

**What changed.** `load_w8<4>` + `decode8_int<4>` spent most of their ~30 operations per 8 weights spreading 8 nibbles over 8
bytes before the `0x64` byte trick. `decode8_s4_lop3` takes the 4 raw payload bytes `x`:
- `y_i = prmt(x << 4, x)` puts byte i of `x << 4` in byte 0 (bits 4..7 = the low nibble = weight 2i) and byte i of `x` in
  byte 2 (bits 20..23 = the high nibble = weight 2i+1);
- one `lop3` `(y_i & 0x00F000F0) | 0x54005400` gives the half2 `(64 + q_2i, 64 + q_2i+1)` (0x5400 is 64 with a 1/16 step),
  already in k order;
- one `hfma2` `(64 + q) * 2 - 143 = 2q - 15`: the odd integer the default decode makes for S4 (`2q - 2 * 7.5`).

1 SHL + 4 PRMT + 4 LOP3 + 4 HFMA2 per 8 weights. The V3 decode thread reads its 16 payload bytes with 5 aligned LDS and 4 funnel
shifts (`load16_any`) instead of 16 byte loads. Every intermediate is a small integer (exact in fp16) and the fma rounds once,
so the halves are the same bits; `ling32_bm2_test` checks all 2^32 payload words against `decode8_int<4>(load_w8<4>)` on the
device, and a Python bit emulation of PRMT / LOP3 / HFMA2 agreed on 8192 words (every byte value in every position).

**Why on by default inside V3:** provably identical, and V3 is opt-in, so no default path changes. `STRATA_L32_S4_LOP3=0`
restores the old decode inside V3 for A/B. The flag is a kernel argument: as a template parameter, the grouped-expert kernel
held two S4 tile bodies and its TN 64 variants spilled.

**Test and bench.**
```powershell
build-bm-l32\ling32_bm2_test.exe *> bm2-test.txt                  # BM2-5l section: all 2^32 words
build-bm-l32\ling32_v3_test.exe *> bm2-v3-test.txt                 # V3=2 == default (now with LOP3), and LOP3 == old decode inside V3 (S4 trunk + grouped experts)
$env:STRATA_L32_V3 = "2"; ctest --test-dir build-bm-l32 -R "ling32_forward_test|ling32_model_test" --output-on-failure *> bm2-5l-ctest-v3.txt; Remove-Item Env:STRATA_L32_V3
# model ($L32): prefill with V3=2, LOP3 on vs off (SQ-96's routed experts are mostly S4)
$env:STRATA_L32_V3 = "2"
foreach ($l in "1","0") { $env:STRATA_L32_S4_LOP3 = $l; build-bm-l32\strata-ling32.exe --model $L32 --tokens tok4k.txt --gen 64 --temp 0 --profile *> "bm2-5l-e2e-4k-lop3$l.txt" }
Remove-Item Env:STRATA_L32_V3, Env:STRATA_L32_S4_LOP3
```
(`tok4k.txt`: ling32-glimmer.md step 4.) The no-model `ling32_bench gemm` / `moe` shapes are S8 / S6 / S5, so the LOP3 gain
only shows in the model run.

**Pass:** `ling32_bm2_test: all passed` (the 5l line says `0 differ`); `ling32_v3_test: all passed` (every
`S4 LOP3 == old S4 decode` line `ok`); ctest 100 %; the two e2e runs print identical `GEN:` ids.
**Flip:** nothing to flip (on inside V3 already). Turn it off (`=0`) only if `lop3 1` prefill tok/s is lower than `lop3 0`.

## BM2-6l: fragment-map probe for BM-V3 (`ling32_wmma70_probe.cuh`, `ling32_kernels.cu` `volta_v3_active`)

**What changed.** V3 fills `frag.x[]` by hand along run 7's measured maps (`v3_a_row`, `v3_b_col`) and reads the accumulators
in place (`v3_acc_r`, `v3_acc_c`); PTX does not specify that layout. The new header's `wmma70_probe_warp` (one warp) checks:
1. the fragment sizes (16 / 16 / 8, a static_assert);
2. `load_matrix_sync` against the four maps on a 16x16 matrix `M[r][c] = 16r + c`;
3. V3's actual usage: A and B fragments filled by hand with the same `uint4` stores as `v3_tile`, two chained `mma_sync`, and
   every accumulator element read in place against the exact integer product (small integers: exact in fp32).

`volta_v3_active(stream)` runs it once per device at the first V3 launch (one sync; a stream under graph capture takes the
default path until an uncaptured call probes, and the engine always runs a shape uncaptured before capturing it). On failure it
logs once — `ling32: BM-V3 sm_70 tile (STRATA_L32_V3=N): WMMA fragment-map probe FAILED ...; the default sm_70 path is used` —
and V3 stays off. On success it logs `... WMMA fragment-map probe ok`. The attn70 probe in `ling32_mla_exp.cu` is untouched.

**Test.** `ling32_v3_test` (above) prints `BM2-6l WMMA fragment-map probe: ok`, fails on cc 7.0 if the probe fails, and forces
a failure through a test hook to check the fallback (`a failed probe turns V3 off`).
**Pass:** the probe line says `ok`, both fallback lines `ok`. In the e2e runs with `STRATA_L32_V3` set, the log shows `probe ok`.
**Flip:** none. If the probe ever fails on the box, V3 numbers are meaningless on that toolchain: report the log.

## BM2-7l: aligned repack of the resident expert slabs (`STRATA_L32_ROWDOT_PACK=1`)

**What changed.** An S4/S5/S6 superblock is 134/166/198 B (2 mod 4), so `row_dot` read each lane's nibble word, D and group
scale with 7..9 byte loads at odd addresses. At load time the switch permutes each GPU-resident superblock **in place** (same
size) so that its payload starts on a 4-byte boundary. For a superblock at device address A (A even; P = payload bytes):

| form | bytes |
| --- | --- |
| file | `[D:2][u:4][payload:P]` |
| packed, A % 4 == 0 | `[payload:P][D:2][u:4]` |
| packed, A % 4 == 2 | `[D:2][payload:P][u:4]` |

A lane then reads one aligned 16-bit D, one scale byte, one 32-bit nibble word (+ one S5 byte / one aligned S6 pair) and builds
the same two words `load_w8` builds; the arithmetic per lane is unchanged, so results are bit-identical.

- **Readers.** Every GPU reader of the expert slabs knows the form by the address (inside the registered region, even, code 4..6;
  `pk_packed`): `moe_gu` / `moe_dn` (new `PK` template variant, taken only while a region is registered), `moe_experts_fused`
  (same), the grouped tensor-core tiles `moe_tc` (default path: a block-uniform `pk` flag adjusts three pointers) and the BM-V3
  grouped tile. The packing kernel (`sk_pack_kernel`) and the host unpack model (`sk_unpack_slab_host`) follow the same table.
- **VRAM cost: 0** (a permutation inside each superblock; no copy is kept).
- **Tier store: the resident prefix only.** With the tier store, the hot prefix on the card (`vram`, `[0, vp)`) is packed right
  after the fill and the verify. The dynamic slots (filled from RAM or the SSD), the RAM tier, the SSD ring and the MTP sidecar
  keep the file layout and are read as before: the kernels tell the two apart per matrix by the address, so a slot needs no
  repack and the CPU co-execution (`--cpu-coexec`) still reads the file bytes. In Mode A the single expert block (`sec4_`) is
  packed; chunked (`STRATA_L32_SEGMENTED` / fallback) and mapped experts are not. One region per process.
- `STRATA_L32_TIER_CHECK=1` unpacks hot-prefix items on the host before comparing them with the file.
- S8 and the MTP sidecar's S2/S3 are never packed; HIP and SYCL never pack (the switch is ignored there).
- The engine logs `tier store: BM2-7l: N S4/S5/S6 expert matrices of the hot prefix ... packed ...` (or
  `ling32: BM2-7l: N ... packed in place` in Mode A).

**Test and bench.**
```powershell
build-bm-l32\ling32_bm2_test.exe *> bm2-test.txt   # BM2-7l section: packed vs file layout at D 2560 / I 768, all readers
$env:STRATA_L32_ROWDOT_PACK = "1"
ctest --test-dir build-bm-l32 -R "ling32_kernel_test|ling32_model_test|ling32_forward_test|ling32_mtp_tier_regress" --output-on-failure *> bm2-7l-ctest-pack.txt
Remove-Item Env:STRATA_L32_ROWDOT_PACK
build-bm-l32\ling32_bench.exe rowdotpack *> bm2-7l-bench.txt
# model ($L32, tier B on the box): decode over the packed hot prefix vs the file layout
foreach ($p in "0","1") { $env:STRATA_L32_ROWDOT_PACK = $p; build-bm-l32\strata-ling32.exe --model $L32 --tokens tok4k.txt --gen 256 --temp 0 *> "bm2-7l-decode-pack$p.txt" }
Remove-Item Env:STRATA_L32_ROWDOT_PACK
```
`ling32_bm2_test`'s 7l section: the device pack against an independent host model of the layout (and nothing else moved), the
host unpack helper, then `moe_gu` / `moe_dn` (float and Q8 activations), `moe_experts_fused`, a slab table mixing packed and
unpacked slabs, and `moe_tc` (tc_mode 0 / 2, tile widths 16 / 32, BM-V3 on cc 7.0), each on packed vs file-layout copies of the
same random slabs, bit for bit. The slabs include an S8 down matrix and a slab at an odd address (both left in the file layout).
`ling32_mtp_tier_regress` runs tiers A / B / C with the sidecar and requires byte-identical dumps: with the switch on, tier A
(Mode A block) and tier B (hot prefix) are packed and tier C is not.

**Pass:** `ling32_bm2_test: all passed`; ctest 100 % with the switch on; the bench ends `bit-identical`; the two decode runs
print identical `GEN:` ids and the pack1 log shows the `BM2-7l ... packed` line.
**Flip `STRATA_L32_ROWDOT_PACK` to the default** when the pack1 decode tok/s beats pack0 by at least 1 % (same session,
clocks locked) and everything above passes. The bench's `moe_gu + moe_dn` lines show the kernel-level effect; on the box, tier-B
decode is link-bound, so the e2e gain can be small even when the kernels gain.

## Runner steps

Area `ling32-batch2`, all `Needs = build.l32`. `$L32` and `tok4k.txt` as in ling32-glimmer.md. `$passCtest` is run_bm.ps1's
existing ctest pass check (`100% tests passed`).

| Id | Phase | Env | Cmd | Out file | Pass regex | MinFreeMiB |
| --- | --- | --- | --- | --- | --- | --- |
| l32.BM2.test | correct | | `build-bm-l32\ling32_bm2_test.exe` | `bm2-test.txt` | `ling32_bm2_test: all passed` | 1024 |
| l32.BM2.v3-test | correct | | `build-bm-l32\ling32_v3_test.exe` | `bm2-v3-test.txt` | `BM2-6l WMMA fragment-map probe: ok[\s\S]*ling32_v3_test: all passed` | 2048 |
| l32.BM2-5l.ctest-v3 | correct | `STRATA_L32_V3=2` | `ctest --test-dir build-bm-l32 -R "ling32_forward_test\|ling32_model_test" --output-on-failure` | `bm2-5l-ctest-v3.txt` | `100% tests passed` | 1024 |
| l32.BM2-7l.ctest-pack | correct | `STRATA_L32_ROWDOT_PACK=1` | `ctest --test-dir build-bm-l32 -R "ling32_kernel_test\|ling32_model_test\|ling32_forward_test\|ling32_mtp_tier_regress" --output-on-failure` | `bm2-7l-ctest-pack.txt` | `100% tests passed` | 2048 |
| l32.BM2-7l.bench | bench | | `build-bm-l32\ling32_bench.exe rowdotpack` | `bm2-7l-bench.txt` | `: 0 of \d+\s+bit-identical` | 4096 |
| l32.BM2-5l.e2e-lop3-1 | model | `STRATA_L32_V3=2`, `STRATA_L32_S4_LOP3=1` | `build-bm-l32\strata-ling32.exe --model $L32 --tokens tok4k.txt --gen 64 --temp 0 --profile` | `bm2-5l-e2e-4k-lop31.txt` | `probe ok[\s\S]*generated \d+ tokens` | 30000 |
| l32.BM2-5l.e2e-lop3-0 | model | `STRATA_L32_V3=2`, `STRATA_L32_S4_LOP3=0` | same | `bm2-5l-e2e-4k-lop30.txt` | `generated \d+ tokens` | 30000 |
| l32.BM2-7l.decode-pack0 | model | `STRATA_L32_ROWDOT_PACK=0` | `build-bm-l32\strata-ling32.exe --model $L32 --tokens tok4k.txt --gen 256 --temp 0` | `bm2-7l-decode-pack0.txt` | `generated \d+ tokens` | 30000 |
| l32.BM2-7l.decode-pack1 | model | `STRATA_L32_ROWDOT_PACK=1` | same | `bm2-7l-decode-pack1.txt` | `BM2-7l: \d+ S4/S5/S6[\s\S]*generated \d+ tokens` | 30000 |

Compare steps (MANUAL or a compare script): the `GEN:` lines of `lop3-1` vs `lop3-0`, and of `pack0` vs `pack1`, must be
identical; record prefill tok/s (5l) and decode tok/s (7l).

## Registers and stack (ptxas, sm_70, local)

New or changed kernels (base = the branch before batch 2). STACK 0 for every new kernel and every V3 kernel; the default
`moe_tc_kernel` keeps its existing 16 B stack frame.

| kernel | item | regs (base -> new) | stack |
| --- | --- | --- | --- |
| `gemm_sk_tc70_kernel` S4 chain, tc_mode 0 / 2 (V3) | 5l | 168 -> 168 / 168 -> 168 | 0 |
| `gemm_sk_tc70_kernel` S4 fresh (V3=1) | 5l | 214 -> 216 | 0 |
| `gemm_sk_tc70_kernel` S5 / S6 / S8 (all variants) | 5l (argument only) | unchanged (202-240) | 0 |
| `moe_tc70_kernel` TN 16 chain / fresh (V3) | 5l, 7l | 184 -> 188 / 177 -> 175-176 | 0 |
| `moe_tc70_kernel` TN 32 chain / fresh (V3) | 5l, 7l | 222-224 -> 222-224 / 218-219 -> 217-219 | 0 |
| `moe_tc70_kernel` TN 64 chain / fresh (V3; built, not launched: `tn_for` picks 16 / 32) | 5l, 7l | 244-246 -> 252 / 250 -> 255 | 0 |
| `moe_tc_kernel` (default grouped tiles), TN 16 / 32 / 64 | 7l (`pk` flag) | 127-128 -> 127-128 / 162-163 -> 164-165 / 236-252 -> 233-250 | 16 (as before) |
| `moe_gemv_kernel` PK = false (default) | 7l | 48 -> 48 | 0 |
| `moe_gemv_kernel` PK = true (gu f32 / gu Q8 / dn f32 / dn Q8) | 7l | new: 55 / 48 / 56 / 40 | 0 |
| `moe_experts_fused_kernel` PK = false / true | 7l | 71 -> 71 / new 79 | 0 |
| `sk_pack_kernel` (load time) | 7l | new: 18 | 0 |
| `volta_v3_probe_kernel` | 6l | new: 56 | 0 |
| `s4_lop3_check_kernel` (test) | 5l | new: 24 | 0 |

The default `moe_tc_kernel` register counts move by at most a few registers (the `pk` pointer selects); none crosses an
allocation step (163 and 165 both round to 168 per thread: 3 blocks per SM at TN 32, as before). Its results are unchanged
with the switch off (pk is false for every matrix).

## What was checked on the build PC (no GPU, no full build)

- nvcc 12.8, one file at a time, sm_70 with `-Xptxas -v` and sm_86: `ling32_kernels.cu`, `ling32_moe_tc.cu`,
  `ling32_layers.cu`, `ling32_model.cu`, `ling32_tier_store.cu`, and the tests `ling32_bm2_test.cu`, `ling32_v3_test.cu`,
  `ling32_bench.cu` (sm_70). No link, no GPU run.
- Python bit emulations: the LOP3 decode vs the default decode (every byte value in every position, 8192 words), the
  `load_w8_pk` nibble spread vs `load_w8` (200 000 random words), and the pack kernel's byte map vs the test's host model vs the
  host unpack, for all three codes and both address phases. All identical.
