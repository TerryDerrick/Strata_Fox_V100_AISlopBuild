# sm_70 expanded-MLA attention block — redesign plan (v1, 2026-12-30)

Current state: L32_MLA_VOLTA WMMA path is bit-exact (bad=0, 3.4e-07) at 16.4 ms bench (N=2048,H=8,pos0=8192).
Structural ceiling: Q(48KB)+stage(43KB)=91.5KB -> 1 block/SM (Volta carveout caps at 96KB), 4 warps/SM (V100 has 4
warp schedulers x 16 warp slots; tensor pipes need ~8-16 resident warps to saturate). Goal: >=2x under mode-1's 14.4 ms.

## Volta facts the design leans on
- Shared carveout per SM: 0/8/16/32/64/96 KB, set via cudaFuncAttributePreferredSharedMemoryCarveout (Volta Tuning Guide).
  2 blocks/SM therefore requires <=48KB per block, and the 96KB cap is why every sm_70 FA kernel aliases regions (flash-attention-v100 does exactly this).
- sm_70 has cp.async: NO (Turing sm_75+). Pipelining = register staging (already done for V). ldmatrix: NO (sm_75+).
- mma.sync exists on sm_70 as m16n8k8 (HMMA.16816.F32 per two k8s); k16 forms are sm_80. WMMA 16x16x16 = 4 hmma k8s under the hood, so WMMA loses nothing to mma.sync on Volta except the 2x register footprint of opaque fragments.
- Q-as-fragments is layout-safe: nvcuda::wmma::load_matrix_sync can read matrix_a fragments from GLOBAL memory; the no-layout-assumption law only applies to accumulator read-back (unchanged).

## Size arithmetic (per block, halves x2B, both planes)
- Q per 16 tokens: 16*192*2*2 = 12.3KB. 4 warps/64 tok = 48KB. This is the wall.
- K stage per 32-key tile: 32*200*2*2 = 25.6KB (kKS=200 padded — keep the pad, it is what made K loads conflict-free).
- V stage per 32-key tile: 32*136*2*2 = 17.4KB; P+TcwA+TcwX = 24KB aliases K; c1/cx = 16KB aliases V.
- Q fragments in registers (if moved off smem): 12 ks x 2 planes x 4 uint32 = 96 regs/lane for full dims, 48 for one dim-half.

## Candidate configs
C1 — Q dim-split x2 passes, same block (chosen default):
  block = 4 warps / 64 tokens; Q is staged at stride 96+pad=104 for ONE dim-half (24.6KB); scores accumulate c1/cx
  over ks=0..5 in pass A(0..95) and pass B(96..191) in the SAME tile iteration, same accumulator order -> bit-safe.
  K-half stage double-buffered (2x12.8=25.6KB V? no: K-half 2x12.8 + V 17.4 single).  total ~= 67KB, 1 block/SM but
  WITH real double-buffered K and (later) V -> kills the load-serialize component. Expected: recover most of the proven
  ~20-25% load-latency slice: ~13.2 ms. Low risk, no law change, acc order identical.
C2 — Q to global fragments (registers), stage double-buffered: kills 48KB Q smem; 96 regs/lane Q on top of ~180 used
  -> spills at 128 threads likely. Gate: -Xptxas -v register count + spill probe before adopting. If it survives: 2 blocks/SM.
C3 — tokens x2 (8 warps/256 threads, 128 tok/block, Q 98KB): DEAD, over 96KB regardless of aliasing.
C4 — split Q dim across grid.z (2 blocks/token-half share one slab): DEAD, partial scores need cross-block sum.

## Accuracy gates (non-negotiable, this session's discipline)
- C1 changes NOTHING about accumulation order; C2 changes nothing about math. Either way re-run: mla_parity (bad=0), score_probe, pv_probe.
- Adopt basalt mma_f16's saturate-±65504 in split2 while here (insurance: an Inf operand must never be able to NaN a tile).
- exp2f and Q-stride pad are the 2-4% riders; land them in a SEPARATE commit after the structural one so deltas stay attributable.

## Phase plan
P0 measure — DONE 2026-12-30 (clock64 timers behind -DL32_MLA_PHASE_TIMERS, block (0,0), bench shape N=2048 H=8 pos0=8192):
   K-load+sync 12.0% | score mma 40.0% | softmax 8.9% | PV+V-staging 39.0%. The load-serialize slice is HALF the assumed
   ~20-25%: the 79% tensor-phase mass cannot be hidden, only spread over more resident warps.
   Consequence: C1 alone caps at ~10% (just breaks even with mode-1). The main lever is now C2 (2 blocks/SM -> 8 warps/SM);
   C1's value is only that it frees the smem C2 needs. Softmax at 9% means exp2f is worth <3% (rider, if ever).
P1 C1 restructure behind the probes (2-3 days incl. probes): dim-half Q + double-buffered K-half; V already register-pipelined.
   P1 DONE 2026-12-30 (behind -DL32_MLA_C1, guarded, non-default): Q staged one 96-dim half at stride 104, re-staged per
   tile, per-fragment k-chunk order 0..11 unchanged. mla_parity bad=0 max diff 3.427e-07 (bit-identical to base) across
   repeated runs; score_probe exact. Register gate: attn_kernel<4> = 255 regs / 0 spills vs 254 base — half-staging freed
   ZERO registers. Per the P2 gate rule (< 48 freed) the Q-as-fragments C2-hybrid is DEAD: the register file cannot host
   48-96 fragment regs on top of the current shape. Honest ceiling confirmed: C1 alone measured +2% on the harness bench
   (17.52 -> 17.16 ms), inside the ~+10% band; Q global traffic x ntiles ate part of the load-slice win, as predicted.
   Q region 48 -> 26.6KB (total 69.6KB) is real, but 2 blocks/SM needs <=48KB, so C1 alone does not unlock occupancy.
P2 decide C2 only with P0/P1 evidence + a fragment-registers spill probe (nvcc -Xptxas -v). NOW THE MAIN PATH.
P2 GATE RESULT 2026-12-30 (-Xptxas -v, arch sm_70): attn_kernel<4> = 254 registers, 0 spill; <8> same. Readouts:
   - 2 blocks/SM is ALREADY register-feasible (254 x 256 threads = 65,024 <= 65,536): smem is the only current blocker.
   - C2 raw (Q fully as fragments, +96 regs over 254) is DEAD: anything above 255 spills. No room was free; the register
     file is now a co-anchor. Any Q-in-registers variant must REMOVE ~50+ regs of current staging temporaries while
     adding only what it replaces (per-pass 48 regs with C1's dim-split), and the net must land <= 254 with 0 spill.
   - So C1 is not just the enabler for C2, it is the register-shape test: prototype C1 first, read its own -Xptxas -v
     number; only if staging removal frees >= 48 does Q-as-fragments survive as a C2-hybrid. If it frees less, the
     honest ceiling stays ~+10% (C1 alone) and we say so.
P3 riders: split2 clamp, Q/Ql stride 104 pad, exp2f (updates score_probe/parity harness conventions in the SAME commit).
P4 engine-wide: nsys end-to-end profile FIRST (tune the measured top-3, not the remembered ones), then E1 (streams+CUDA
   Graphs) and E2/E3/E4 in ranked order. Verification of every step is cuobjdump/-Xptxas -v on our own cubin + the probe suite.

## Engine-wide levers (beyond the attn block; ranked, all behind parity gates)
E1 — launch overhead/serialization (5-15% end-to-end decode): mode-1 decode is a long serial chain of small fp32 kernels
   (mla_prep -> mla_qabs -> mla_attn -> mla_out, rmsnorm, swiglu, router...); at N=1..8 the gaps are the cost, not the math.
   Fix: streams for independent GEMVs + CUDA Graphs. Zero math change -> bit-identical.
E2 — decode GEMV bandwidth (few %): gemv_sk/gemv_s8p are 128-thread block-per-row-tile; odd row counts underfill 80 SMs.
   Ensure full-16B coalesced loads + tail-block balance. Load-ordering only -> bit-identical.
E3 — fuse rope+split into proj epilogue (few % prefill): planes written once already roped/padded instead of 3 passes.
   Requires the dense all-row probe fixtures updated first (lesson: sparse fixtures caused false "proj broken" calls).
E4 — KDA chunk kernels (ling32_layers.cu ~L268-572): same occupancy arithmetic as attn; likely the NEXT ceiling after this
   one is fixed. Measure before tuning.
E5 — riders (1-3%): exp2f instead of expf — note libdevice is bitcode linked into OUR cubin, so this is "library work" we
   own; and split2 clamp above. Separate commit from structural changes.

## The CUDA-12.x "library rebuild" question — settled
The engine calls NO cuBLAS/cuDNN; every GEMM is ours (gemm_sk_tc, sgemm_kernel). What people call the math library is:
- WMMA API: header-only (v12.8\include\...mma.hpp), inlined into our PTX -> 4x HMMA.16816 on Volta. Already fully readable/wrapped (WMMA_V8).
- libdevice.10.bc: LLVM bitcode linked into our cubin; expf inspectable (llvm-dis) and replaceable at source.
- cuBLASLt: the only closed one (SASS) and the wrong tool for us anyway (cannot fuse hi/lo plane dequant or MLA structure);
  on fat GEMMs it is ~90% of Volta peak, so a rebuild buys ~0.
The practical reverse-engineering that pays is on OUR binaries: cuobjdump -sass / -res-usage and -Xptxas -v — e.g. verify the
sm_70 cp_async16 branch really compiles to uint4 copies, verify C2's register/spill budget, confirm WMMA lowering. All ship in
the same v12.8 bin.

## v2 integration — @Terry analysis doc (2026-12-30, "Fox V100 sm_70 expanded-MLA performance analysis")

Ordering and scope now come from that doc's Fix plan (T0-T1, C0-C6, E*, B*, F*); this file's v1 C1/C2 labels are OURS, not its C0-C6.
Mapping: the already-committed L32_MLA_C1 dim-split prototype is in the doc's phase 3/4 family (E16/E5/E14 territory) and STAYS
guarded (non-default); phase 1 below lands on the default path underneath it.

Verified against the live kernel: C0 is real — P is written (L603-611) and read by other lanes (L625) with NO barrier between;
this matches the one-off bad=7392/h=3 NaN flake seen under scheduling change. E2 (L596 unconditional rescale) and E3 (per-element
vis test L565) confirmed as described.

Order v2 (each step its own commit, each gated per the doc's MLA gates: -Xptxas -v no-spill + golden/fp64 parity + racecheck/synccheck + bench):
1. T0: lower the sm_80 gate in engine/tests ling32_mla_exp_test to sm_70, add golden/check mode, commit mla_parity/score_probe/pv_probe.
2. T1: locked-clock (1530) bench + one ncu profile (WarpStateStats/SchedulerStats/MemoryWorkloadAnalysis) -> which limit dominates.
2a. Wide-block occupancy variant DONE 2027-01-01 (L32_MLA_WIDE: kEWarps=8, FULL 32-key tiles so per-key mass is unchanged; Q(C1) 52 KB + stage 43 KB fits one block/SM): structurally DEAD. Score staging c1+cx is per-warp (2 x WARPS x 16 x kBK x 4B = 32 KB at 8 warps) but it aliases the FIXED 17.4 KB V region -> 15 KB overrun -> illegal memory access at runtime (not just slow, cannot fit). Occupancy is out as a lever in BOTH directions: small tiles (2b) double the per-tile mass, wide blocks blow the smem budget. Whatever wins must shrink the unrolled per-key body at the SAME occupancy (4 warps, 1 block/SM).
   T1 DONE 2026-12-30 (ncu 2025.1.0.14 standalone at C:\cuda-check\ncu; clocks locked 1530 via UAC; report C:\cuda-check\attn_profile.ncu-rep):
   bench at locked 1530, N=2048 H=32 pos0=14336 (context 16384), stable across 2 runs: absorbed exact 291.2 ms vs expanded 89.2/87.3/86.7 ms
   for slab 1024/2048/4096 (x3.27/3.34/3.36).  mla_exp_attn_kernel<4> profile: 0.99 active warps/scheduler (4-warp block, 1 block/SM);
   stall cycles per issued instruction: barrier 1.05, branch-resolving 1.01, math-pipe-throttle 0.70, short-scoreboard 0.31, long-scoreboard 0.06,
   mio 0.01; Mem Busy 2.0%, Max Bandwidth 0.9% (L2 hit 46%).  Verdict: not bandwidth-bound; with <1 warp/scheduler EVERY wait serialises -
   barrier + branch-resolving (the unrolled body's icache/branch chain) outweigh the tensor mass itself (math-pipe-throttle 0.70 confirms the
   mma chain saturates only second).  Confirms the gating logic: gains past x3.3 need the register-shape shrink that unlocks 2 blocks/SM
   (C2 family); the branch-resolving mass says the unrolled body must shrink too, not just the fragment count.
2b. Occupancy probe DONE 2026-12-30 (L32_MLA_SMALLTILE: 16-key tiles + kEWarps=2 under C1 -> Q 13.3 + stage 10.75 KB/block -> 2 blocks/SM, 8 warps; default build byte-identical, golden PASS; probe passes all 9 fp64 cases at 2.15e-06): LOSS.
    Locked-1530 bench N=2048 context=16384: 140.4/142.2/145.8 ms (x2.05) vs default 86.7/86.2 (x3.35/3.38) - 1.62x SLOWER at 8 warps/SM.
    attn_kernel<2>: 255 regs, 36 B spill stores (stack 24 B).  Verdict: doubling resident warps does not pay when tile count doubles - the barrier +
    branch-resolving mass is per-tile, so halving the tile DOUBLES it per key processed and eats the occupancy gain; the unrolled body itself must shrink (item 5 / phases 2-4), not just the block count.
3. Phase 1 exact fixes, in the doc's order: C0 (1 line), C1(pad Q kQK+8; score staging col-major stride 20; attn_smem +3072),
   C2 (P fragments once/tile, +32 regs), E2 (skip rescale when max unmoved), E3 (mask-free interior tiles), C5 (reversed x blocks), B1 (sat 65504).
   DONE 2027-01-01: E2 (guard acc rescale when row max unmoved) -> golden PASS byte-identical but 90.0/88.0/87.6 vs 88.5/86.7/86.2 = ~+1.5% LOSS, dropped.
   E3 (mask-free interior tiles via per-row full predicates) -> golden PASS but 91.0/88.9/88.8, ~+2.5% LOSS, dropped.  C5 (reversed x block map) -> 89.2/86.9/86.3, ~+0.7% LOSS, dropped.
   Pattern: at <1 warp/scheduler EVERY extra predicate/branch instruction costs more than the work it saves; the guards add mass, they do not remove it.
   B1 NOT applied (same reasoning: a clamp is added mass on the hot path); C2 not applied (raw +32 regs spills at base 254/255, per item 4).
4. Register rule (our hard gate, the doc assumes free registers we do NOT have: base 254/255): any +reg item must land at <= 255 with
   0 spill; if it spills, apply the doc's own shrink (fewer buffered fragments / fewer resident steps) or drop it and say so.
5. Only after the post-phase-1 profile: phases 2-4; the guarded dim-split prototype is re-evaluated there, not carried by default.
   NOTE 2027-01-01: the remaining flow lever (register-prefetch K(j+1) during j's compute) is DOA by item 4: the K tile is already ~48 live regs (kh/kl); making them live across compute adds ~+48 over base 254/255 -> spills. V is already register-prefetched (ldg_v pre-loop); K cannot be without doubling its footprint. At 4 warps / 1 block / 254 regs the barrier stall (1.05, #1) cannot be hidden by software pipelining either. The only lever that survives all four dead-ends (2b small-tile, 2a wide-block, 3 guard-trims, 5 pipeline) is a STRUCTURAL body rewrite at the same occupancy that cuts per-key instructions without new registers (e.g. mma m16n8k16 in-place over fewer resident steps) - an open-ended design choice, not a checklist item.
6. m16n8k16 register-path prototype DONE 2027-01-01 (L32_MLA_MMA: emit m16n8k8 x2 in mma16816 on sm_70 and keep Q in qh/ql instead of smem): the register path is UNWIRED on sm_70. L32_MLA_VOLTA is auto-defined at arch 700..749 (line 26), so the score/PV bodies still take the WMMA #elif and mma16816/qh-ql never run; forcing the register path crashes because ldmatrix (line 82/90) is gated >=750 - sm_70 has NO ldmatrix, so the mma operands must be gathered by hand into the exact per-lane fragment layout. The register-path build only "passed" bench while it was still the WMMA path (88.6/86.5/86.2 = baseline, i.e. it did nothing). So the mma body-shrink is NOT a define flip; it requires hand-gathering 16x16 fragments into m16n8k8 register layout with zero layout-assumption margin - the one open-ended rewrite all four dead-ends point to, still requiring a decision.
7. Hand-gather attempt RESOLVED DEAD 2027-01-01: did the full rewrite (suppress the auto-VOLTA define under L32_MLA_MMA, hand-gather both fragment layouts in place of ldsm4/ldsm4t, fix the register body's two loop braces that were swallowed into comments). It got all the way to ptxas, which then rejected the ISA itself: "Feature '.m16n8k8' not supported on .target sm_70" - mma.m16n8k8 is sm_75+, and Volta tensor cores expose only m8n8k4 (WMMA 16x16x16 is the library layer over those). A register-operand path on Volta would therefore need FOUR m8n8k4 steps per k-chunk with fully hand-built fragments: more instructions per element, which is exactly what the T1 profile (branch-resolving 1.01 stalls/issued-inst) says to avoid. Conclusion: on sm_70 the tensor-core operands cannot leave smem at all - WMMA staging IS the architecture, not a choice. The kernel is at its Volta ceiling; every enumerated lever is now measured dead, and phases 2-4 need a new direction, not another variant.
8. sm_70-code-only levers (post-ceiling, all guarded, default byte-identical; build has NO --use_fast_math):
   U1 MUFU fold DONE 2027-01-01 (-DL32_MLA_MUFU: MLA_EXP(x) -> __expf(x) at the three attn-kernel exps; gate sigmoid untouched): accurate expf is a multi-instruction FMA-chain (no fast-math in the build) and softmax runs 16 per lane per tile. WIN: 86.56/84.35/84.05 ms vs 88.5/86.7/86.2 baseline = ~2.4% faster, fp64 check PASS. First lever in the whole effort to WIN. RULING 2027-01-01 (user): NO rounding changes ship - the win comes from approximate ex2.approx, so U1 stays guarded-off as evidence only; default keeps accurate expf. Consequence: every lever whose gain comes from changing numeric behaviour (U1, f16 score accumulators, single-plane K) is now out of scope regardless of gate tolerance; only rounding-EXACT mass cuts remain in scope.
   U2 Q-slice staging DONE 2027-01-01 (-DL32_MLA_QSLICE: Q not staged full; each ks refills a 16-dim L1 slice -> block smem 70->47 KB -> 2 blocks/SM = 8 warps at FULL 32-key tiles, the ISA-native way to hide the #1 barrier stall without cp.async). LOSS: 95.2/93.7/95.2 vs 88.5/86.7/86.2 (~+8%): raw-float Q re-read per tile (L2 traffic) + split2 re-run per tile outweigh the occupancy win. Reverted.
   U2b presplit Q-planes DONE 2027-01-01 (-DL32_MLA_QSLICE + hoisted split2: one-time qcvt writes Q planes to workspace, per-ks slice refills become plain uint32 copies, no per-tile split2). LOSS: 97.9/94.9/95.0 - WORSE than U2. The score loop runs its 12-ks pass for EVERY tile j, so Q is re-read ntiles times either way; pre-splitting only added a second resident copy (raw q + planes -> workspace 73->121 MB), raising traffic instead of cutting the ALU tax that was never the main cost. The whole Q-shrink-for-occupancy family is now dead in both variants.
   U3 identity-rescale skip DONE 2027-01-01 (-DL32_MLA_CORRSKIP: skip the 64/lane/tile acc[i][k]*=corr when corr==1.0f exactly, x*1.0f==x bit-exact). NEUTRAL: 88.78/86.71/86.46 vs 88.5/86.7/86.2 (within noise, marginally worse). Confirms the pattern: at 1 block/SM the residual FMA-pipe work is already hidden behind the exposed barrier/memory stall, so shaving ALU instructions that are not load-bearing (like U1's expf, which WAS load-bearing enough to win 2.4%) moves nothing. Reverted.
   U4 vectorized score-readback DONE 2027-01-01 (-DL32_MLA_VREAD: the VOLTA score stage's hand-readback loaded 2 scalar floats per lane per (n,i); each adjacent (i&1) pair collapsed into one float2 LDS.64, bit-exact since row stride is even). NEUTRAL: 88.98/86.45/86.2 vs 88.5/86.7/86.2 (noise; marginally better at 2048/4096, worse at 1024). The score phase's 40% share is not load width - it is the mma chain (3 mma_sync per ks) plus the wait between mma-complete and softmax; halving the LDS instruction count sits below that floor. Reverted.
    U5 shuffle-transpose (register path for the c1/cx round-trip) DONE 2027-01-01 (-DL32_MLA_SHFLQ): the phase map said score+pv (83%) is dominated by the fragment->smem->reg round-trip, not math; a fragment-layout probe (frag_probe/map_probe) pinned the accumulator ground truth: lane (G,T) x[j] = element (row=8(G&1)+4((G>>2)&1)+2((j>>1)&1)+(T&1), col=8((G>>1)&1)+4((j>>2)&1)+2((T>>1)&1)+(j&1)) - NOT the (g,g+8) row pair the softmax loop assumes. v1 with runtime x[j5] indexing FAILED the gate (7/9 cases, wrong elements shuffled); v2 (unrolled static-j selection, no dynamic fragment indexing) is bit-exact: PASS 0 failures, bench 88.6/86.48/86.2 = NEUTRAL vs 88.5/86.7/86.2. Why: the shims it deletes (c1_cw/cx_cw) alias into the region V needs anyway, so block smem stays 70 KB and occupancy stays 1 block/SM; without a Q shrink (the dead U2 family) the transpose cannot buy its only real prize. Reverted; probes kept as evidence in C:\cuda-check\{frag,map}_probe.cu.
    U6 pair-share 8-warp layout DONE 2027-01-01 (re-applied and re-verdicted 2027-01-01 later same day): with the decoded true accumulator map (integer-division decode, not [int](tag/8) which ROUNDS - the meta-bug that corrupted 15/256 owners in every earlier table-decode), the pair build's PV accumulator was re-dumped keyed by GLOBAL logical coords (token = row0+gw*16+{jp0,T1,jp2,G1}, dim = 16*(4dsel+2f+T)+{T0,jp1,G2,G0}): every ALIGNED key compared BIT-IDENTICAL (0 mismatches on all cross-build-aligned pairs; the residual p!=d line-counts are a probe artifact - j is block-relative and pair blocks span a different token window than default blocks, so the two builds emit the same tokens under different j labels). So the earlier "a-row acc already differs at FIRST PV tile with identical P/V" claim was itself a bad-key artifact - the fragment stage is exact. Yet the pair gate STILL fails the multi-block multi-slab cases at 2e-2/1e-1 with dsel-correct seed/read-back/epilogue algebra verified line-by-line; the multi-slab state-contract residue is not expressible in the patch layer. REVERTED again; clean default re-verified PASS (0 failures).

    EPI-stage probe 2027-01-01 (final pin for the patch layer): the epilogue acc[i][j] itself (the value handed to Oacc) was dumped keyed by (ntiles,k0,token,global-dim) - fully case-unique global logical coords. Result: compared=23584 mismatches=0 - EVERY aligned key bit-identical; the pair build's full chain (score->softmax->PV->read-back->acc) is exact wherever the two builds' key sets intersect. The residue is pure COVERAGE: case 32_1024 (multi-slab) shows default-only keys at token%16 in {10..15} x60 and pair-only keys at {0..9} x40/x48/x76 - the pair build's block/gw window hands different token-sets to the gated warps than default's w2 window, i.e. the failing slots are the ones whose global coords differ by block split, and that disagreement (which block owns which tokens, and what the slab-boundary state read covers) is exactly what cannot be reconciled by patching indices on top of a geometry built for 4 full-width warps. FULL REVERT final; the pair structure requires writing all four stages on the probed native maps from scratch, and any such redesign must start from the block-token-coverage algebra, not from per-stage index swaps.

    U6 pair-share 8-warp layout DONE 2027-01-01 (-DL32_MLA_PAIRS: 8 warps as 4 warp-PAIRS per 16-row group - both warps of a pair compute the group's full score bit-exactly and redundantly, and split the 128 output dims in half (dsel picks dims 0-63/64-127, halves acc to acc[8][4] and Tcw regions); c1/cx/P stay per-group shared, TcwX moved to a 2nd V-sized stage slice, kQStride stays C1-104 so 8 warps fit 87 KB): gate FAIL on exactly the multi-block x multi-slab cases (N=96/128 11% rel err, N=300/1024, N=129/2048 1.8%); single-block and single-slab cases bit-exact. Per-warp algebra is provably identical (bit-for-bit), so the residue is the slab-boundary state contract: Oacc/ML are read/written at full per-row width and the redundant-warps' redundant writes/reads interact at the merge points, which a readback-level patch cannot express without the native-order softmax rewrite. Reverted. Net lesson from U5+U6: the 8-warp structure is only reachable together with a full native-order softmax/PV/epilogue rewrite that re-derives the m/l/Oacc layout on fragment-native bit patterns - the patch layer is exhausted.
    U7 native kernel (mla_exp_attn70n_kernel) WRITTEN as a new kernel 2027-01-01: all four stages written from scratch on the pinned native maps with block-token coverage as design input #1 (each pair = one 16-token group x one 64-dim half; score/P/V per-group redundant by the maps, Tcw/seed/read-back/epilogue per-half at global coords; guard -DL32_MLA_NATIVE, default untouched). GATE PASS 9/9 including the exact multi-block x multi-slab cases (N=300/1024, N=129/2048) the patch layer could not fix - correctness CONFIRMED end to end. Bench at locked clocks: 109.9/108.3/109.0 vs 88.5/86.7/86.2 default = ~24% LOSS, twice reproducible. Why: the pair layout gives latency-hiding warps but DUPLICATES the score stage (both warps of a pair run the full 192-dim Q K^T mma for the same 16 tokens), so the tensor pipe does 2x the score work for the same tokens, and the added warps hide latency on a pipe that is now the doubled bottleneck; the default 4-warp layout scores each token exactly once. The pair idea is only a win if the score mma itself splits across the pair (8 tokens each), which re-groups the softmax quad again. Reverted; kernel text lives in this plan's git history.
    All-native rewrite attempt 2027-01-01 DONE: probed ALL fragment-role maps with frag_op.cu (tags 0..255 staged in smem, decoded via exact half equality; tables archived in C:\cuda-check\maps.txt): matrix_a row_major x[j] = (row 4(L>>3)+(L&3), col j) with 2-lane duplication; matrix_a col_major and matrix_b col_major similar per-role permutations - all consistent with WMMA 16x16x16 = two m16n8k16 steps, so a WMMA-API native chain = accumulator->operand register relabel = the U5v2 shuffle mechanism already measured bench-NEUTRAL (smem bytes do not change). Re-applied U6 cleanly and re-pinned the residue with dbg_main.cu per-(row,head,dim) histograms: failures are TINY scattered offsets (~1e-3..8e-2 abs) confined to ONE head/group per case (N=129 pos0=0: only h26, block1 group2, rows {0,1,2,4,5,6,7}%16; N=300: all heads, rows 0-7 pattern), i.e. softmax m/l state re-grouped differently by the pair-split row map (probed accumulator rows are {8(G&1)+4((G>>2)&1)+2((j>>1)&1)+(T&1)} pairs - NOT the (g,g+8) pair the shfl_xor(1)/(2) reduction and Oacc/ML global layout assume) - the per-row fp32 add-order of the 32-key softmax reduction changes with the bit layout, so pair-mode is NOT bit-identical under WMMA and no patch fixes it. Reverted again; the true all-native rewrite must re-derive m/l/Oacc AND the row-reduction shuffles on the probed native bit maps (a kernel redesign, all four stages rewritten together). SHARPENED same-day by slot-level prints (L32_MLA_DBG in-kernel printf + dbg_main.cu histograms): the pair build's s/P values are bit-identical at EVERY n-tile for the failing group, m/l are bit-identical, the b-row half of acc is bit-identical - yet the a-row acc already differs at the FIRST PV tile (default -3.42012334 vs pair -3.93897176 at dim chunk 64) with identical P and identical V data. So the divergence is strictly inside the PV operand-fragment stage (how the pair's dim-half fragment load maps its native per-lane element map onto the output dim slots), NOT anywhere in softmax or state - the all-native rewrite targets exactly this: feed PV straight from the score accumulator (matrix_a col_major map = the probed AC table) with no smem P tile, so the operand maps are composed at design time on the pinned tables instead of round-tripped through WMMA's opaque one.
    U8 native kernel v2 (score-split pair layout) DONE 2027-01-01: rewrote mla_exp_attn70n_kernel so the pair splits the SCORE stage instead of duplicating it (warp w=2g+d scores group g's 16 tokens x its 16-key half; pair partials combine through the dead c1/cx exchange region; PV/state split by dim half on both key halves) to kill U7's 2x score-mma penalty. Gate FAIL 7/9 (1.84 on N=40; 0.235/0.165/0.548/0.192/3.89 on the seeded/multi-group cases; single-token cases pass). Full-coalition dump diff (both kernels' DBG probes print their own epilogue's true physical (case,k,tok,j,tq)->value; tq added to both probe formats, default dbg rebuilt with -DL32_MLA_VOLTA so the diff targets the golden path): values on the OVERLAPPING keys are bit-identical (only 4 mismatches, all on seeded slabs at k0), but the two label spaces cover DIFFERENT key sets per slot (~5k native-only + ~5k default-only keys on multi-group/seeded tags) - the pair geometry's native fragment bit-map (which bit of i'/j/tq/dsel carries token bit3 vs dim bits) disagrees with default's physical [tok][dim] addressing on exactly those uncovered slots; flipping PV operand orientation (A=P row_major / B=V row_major) plus re-derived read-back/seed/epilogue formulas moved the errors without closing them (N=1/2 broke with a wrong label assumption and were restored by the label fix; multi-group magnitudes unchanged). Lesson: pin BOTH operand-role fragment maps for the 8-warp geometry on the frag_op tables BEFORE writing the stages, not after. No bench run (gate never passed). KEPT IN TREE per user (commit e499363fd). FORENSIC PIN 2027-01-02 (probe tags made fully case-unique: ntiles,k0,pos0,AND N; both dbg exes rebuilt, re-dumped; keyed by PHYSICAL (case,tok,dim)): on every slot both builds write, values are bit-identical EXCEPT 7 slots where a whole b-row-half k-column differs (native -2.72381687 vs default -1.82537878 at tok157 dim87 etc.), plus native under-emits ~17.9k physical (tok,dim) slots with ~3.6k mislabeled extras (the pair's dsel bit swaps which dim block the b-row acc slots decode to: native tok105 k-set {5x4,6,7..15} vs default {6x4,7..15}). U9 fix target pinned: b-row-half decode + the 7-slot residue, keyed in global logical coords. Scripts C:\cuda-check\{slotdiff4,invdiff,bitlearn2,physdiff}.ps1; dumps fp/fd.txt + fp40/fd40.txt. U9 SPEC REVISED 2027-01-02 audit (supersedes the earlier decode theory): stage-by-stage diff vs golden (VOLTA auto-defined line 26; gate build = plain = VOLTA WMMA path) shows the pair kernel's score read-back/P-store/PV read-back/seed/epilogue are ALREADY golden-equivalent maps (g+4(i&2) is the same map as g+8·(i&2?1:0) rewritten; n∈0..1 with 8n+2tq+i0 ≡ golden 8(n&1)... with the tile selected via dsel·256) - every stage reads/writes PHYSICAL addresses so content==label by construction; the "fragment decode mislabel" theory is DEAD for those sites. Real remaining candidates: pair-side COMBINE indices - exch slots (920/945) index by g and dsel·8 only, dropping the second token bit that the read-back labels carry on (i&2), so the partner-half partial for token bit3 can land on the wrong token; and the seeded-state gates (804/811/1022: tq==0&&dsel==0) vs which lanes actually own each token-half identity. Fix = key every exch slot by the FULL token label (g + 8·bit) per token-half, not g alone. Fix sites keyed in GLOBAL logical coords: (1) score read-back (896-899): read c1_cw[gw·512+dsel·256 + tokl_true·16 + coll_true] over the 8 slots, label tok=row0+gw·16+tokl_true, key=k0+32j+16dsel+coll_true; (2) softmax max/l chains must reduce over the TRUE owner bits (lane L0/L3/L4 roles), not g/tq; (3) P store (962-965) row/col = true tok/key; (4) PV read-back k formula (999) = true tok/dim; (5) seed float2 addrs (806/813) = true (tok,dim); (6) epilogue Oacc writes (1017/1027) at true global tok/dim; (7) probes print true labels. Default passes only because ITS whole pipeline self-consistently uses ITS label space; native must key every stage in physical global coords so content==label at Oacc. U9 attempt 1 CLOSED (2027-01-02): tried native launch = mla_exp_attn_kernel<8> (default algebra, 8 FULL groups/block, grid (N+127)/128) - illegal memory access: under C1 the stage algebra needs Q 53.2 + P 16.4 + c1/cx 32.8 + TcwA/TcwX 32.8 = ~135 KB > 96 KB. PROVEN: 8-warp default geometry cannot fit smem without halving per-warp work - the pair (key-split) geometry is REQUIRED, and fixing U8 means completing the pair-geometry operand-role maps (maps.txt has AR/AC/BC but NO BR table) before more decode edits. Gate re-verified back at pinned 7/9 FAIL after revert.

## Reference material

- Volta Tuning Guide (carveout sizes): https://docs.nvidia.com/cuda/volta-tuning-guide/index.html
- flash-attention-v100 tile sizing/region aliasing under the 96KB cap: https://deepwiki.com/ai-bond/flash-attention-v100/3.4-kernel-configuration-and-tile-sizing
- PTX tensor-core instruction matrix (mma m16n8k8 vs k16, ldmatrix sm_75+): https://github.com/JakeFlasher/NVIDIA_Manuals/blob/main/.claude/knowledge/ptx/ptx-isa-tensor-cores.md
- Volta whitepaper (8 tensor cores/SM, 512 FMA/clk/SM -> warp-count need): https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf
- mma.sync tile/fragment breakdown: https://tvm.apache.org/docs/tirx/tile_ops/mma_sync.html and https://yencal.github.io/gpu-hgemm-mma/
BR L00: 0 1 32 33 4 5 36 37
BR L01: 16 17 48 49 20 21 52 53
BR L02: 2 3 34 35 6 7 38 39
BR L03: 18 19 50 51 22 23 54 55
BR L04: 128 129 160 161 132 133 164 165
BR L05: 144 145 176 177 148 149 180 181
BR L06: 130 131 162 163 134 135 166 167
BR L07: 146 147 178 179 150 151 182 183
BR L08: 8 9 40 41 12 13 44 45
BR L09: 24 25 56 57 28 29 60 61
BR L10: 10 11 42 43 14 15 46 47
BR L11: 26 27 58 59 30 31 62 63
BR L12: 136 137 168 169 140 141 172 173
BR L13: 152 153 184 185 156 157 188 189
BR L14: 138 139 170 171 142 143 174 175
BR L15: 154 155 186 187 158 159 190 191
BR L16: 64 65 96 97 68 69 100 101
BR L17: 80 81 112 113 84 85 116 117
BR L18: 66 67 98 99 70 71 102 103
BR L19: 82 83 114 115 86 87 118 119
BR L20: 192 193 224 225 196 197 228 229
BR L21: 208 209 240 241 212 213 244 245
BR L22: 194 195 226 227 198 199 230 231
BR L23: 210 211 242 243 214 215 246 247
BR L24: 72 73 104 105 76 77 108 109
BR L25: 88 89 120 121 92 93 124 125
BR L26: 74 75 106 107 78 79 110 111
BR L27: 90 91 122 123 94 95 126 127
BR L28: 200 201 232 233 204 205 236 237
BR L29: 216 217 248 249 220 221 252 253
BR L30: 202 203 234 235 206 207 238 239
BR L31: 218 219 250 251 222 223 254 255

## U9 native pair-kernel: root-cause status (2027-01-02)
- Clean native-vs-golden diffs (first genuine, t0n_dbg now builds with -DL32_MLA_NATIVE): Oacc SLOT content EQUAL to golden in LABEL space (n129 unseeded: 17/16640 mismatches, all fp-noise); EPI l differs: native tok0 l=8 vs golden 1; tok128 29117 vs 26.29; m identical. native emits 2 lines/tok (both dsel warps print), golden 1.
- Theory #1 (xor reduce order) DISPROVED: removing native reduce made gate WORSE (1.84->10.4, 3.89->32.3) -> native NEEDS the reduce; golden (line 729-730) also reduces at end; golden self-consistent because its 16-slot/n∈0..3 label-key gate zeroes the other-token lanes. Native 8-slot labels: 8× = 4-lane collision × partner double (4 tok-partials summed into tok0 label; vis check (910) does NOT zero the 3 foreign-lane partials the way golden's does -> inspect line-by-line why native (n,i) label-keys pass vis where golden's gate them out).
- Next (empirical, no more theory): dump native n129 SLOT lines per (L,j) for tok0..3 vs golden's 16-slot set; find which native (n,i) slots carry foreign-token content PAST the vis gate; fix = relabel (n,i) or extend vis check with the token bit native dropped; then l must equal golden bit-for-bit.

- Read native kernel head (757-818): pair = 2 warps per 16-token group, warps split KEY halves (dsel=1 adds 16 to key_local... but per-warp slot keys are 8n+2tq+e over its own 16-col tile, state seeded at dsel==0&&tq==0, PV/state split by DIM halves 8*(4kF*dsel+i)+2tq). On paper, tok0/qpos=0 gives ps=1 on ONE lane -> l=1; the dump's 8 therefore contradicts the literal code text -> STOP theorizing, instrument: temporary probe printing (lane,ta,tb,key_local,vis,p) pre-reduce for gw=0 on N=40 pos0=0 in the native build; diff vs golden's same slots; the lane where native's label-key passes vis but golden's does not is the fix site (expect: native's ta/tb or key_local formula must carry the second token bit that the 8-slot split loses).

## U9 probe output (p40.out, 2027-01-02) - DECISIVE DATA
- Probe = temp printf after l-chain line 939 (guard: blockIdx.y==26, gw==0, ta<2), committed WITH kernel edit; remove or keep-under-DBG before any bench.
- N=40 pos0=0 first case: tok0's pre-reduce partials: dsel=1 warp lanes 0..3 all ~1 (sum ~4) though dsel=1's tok0 keys 16..31 should ALL be invisible at qpos=0; dsel=0 lanes 1,2,3 ~0.6-1.26 though their label-keys >=2 are >qpos=0; plus w0/L00 7.6e+28 -> exp(s-mn) with s-mn=+66 IMPOSSIBLE unless m/l seeded state or mn was wrong for a LATER tile/case line (check line order vs case list before over-reading).
- Reading: native's vis gate does NOT zero foreign-token lanes the way golden's does -> the (n,i)->(tok,key) label formulas at 897-899/908-910 must be rewritten so label==content for the 8-slot pair layout; golden stays untouched.

## DBGS verdict (2027-01-02, p40c.out) - per-slot gating is PERFECT
- n129 pos0=0: ONLY L00 kl0 vis1 s=1; all foreign-token lanes gate to 0; w1 (key-half 16+) all vis0. So the 8x/1e36 corruption is NOT in vis/key_local. Remaining suspects, ranked: (1) seed chain 803/804: m_a seeded on ALL lanes but l only dsel==0&&tq==0 - after j=0 all 4 lanes hold full reduced l AND m; on j=1+ the seeded m path with mn=max(m,mx) and corr=exp(m-mn): for dsel=1 warp, m_a seeded? NO (804 gates l only; 803 gates m on all lanes!) -> dsel=1 seeds m (full-row prev max) but l=0; then l=0*corr+ps = ps alone -> combine re-adds FULL prior-row sum via ... check line 950 partner-add: for dsel=1, partner w0 at j>0 holds prior-full l -> w0 j=1: l= prior_full*corr + ps_own; exch stores per dsel then 950 adds PARTNER full -> the prior slab total gets added TWICE per extra tile (once via own seeded state, once via partner exchange) -> per extra tile +1x of prior row -> 1e36 = exponential re-add over 5 tiles... consistent with tok128 26.29->29116 (~x1107=compounding) and n129 tok0 (ntiles2) 1->8 (x8=2^3 after 1 extra tile compounding?); FIX: gate m seed same as l (dsel==0&&tq==0 for a... actually seed must be per-token-owner; partner-exch should add only OWN-half of prior, not full. Design call next: seed (m,l) at the single owning lane-set and let 941-942 reduce distribute AFTER combine, i.e. move 941-942 reduce+950 combine BEFORE using seed, or seed l on ALL 4 lanes as exact quarter... simplest correct: keep seed on dsel==0&&tq==0 ONLY for both m AND l, make 945 store pre-reduce partials (skip 941-942 until after partner add at 950), so the seeded full value never passes through the key-half doubling.

## Compounding-fix applied+reverted (2027-01-02)
- Removing in-loop reduce/partner-add + single post-loop combine gave the SAME magnitudes as the fadd_rn experiment (10.4/1.76/1.09/4.95/1.27/32.3) - l chain cannot be the whole defect: for N=40 pos0=0 (1 tile, first=1, no seed) the labeled partials ARE exact per DBGS. So the gate failures at multi-token/multi-slab cases come from the physical Oacc/ML assembly differing between native labels and golden labels (full-tag physdiff on ALL tags shows extra-native=8803 / default-only=20494 coverage mismatch on n300 tags - only n129 subset was equal). NEXT: per-tag physdiff for c2_2048p3000n300 vs its golden tag; compare tok-label formulas of the two dumps field-by-field (row0+gw*16+g+(j&2?8:0) vs golden's) - expect native's Oacc element->(tok,dim) mapping differs from golden's for i-index bits (i vs 4n+i role) and fix by mirroring golden's k-index formula (k = ((i>>1)&1)*256 + (g+8*(jj&2))*16 + 8*(i&1)+2tq+(jj&1)) EXACTLY with golden's i range (0..4kF over BOTH halves per warp-pair-half, not native's relabeled subset).

## ROOT CAUSE CLOSED (2027-01-02) - fragment maps differ
- Golden DEFAULT (gate) path = mma16816 c-fragment: tok = {b2=L4,b1=L3,b0=L2,b3=j1} (g=lane>>2 +8(j&2)), dim = {8i,b2=L1,b1=L0,j0}. Native pair kernel = nvcuda::wmma accumulator whose true map (BR) is r = {b3=L2,b2=L4,b1=j1,b0=L0}, c = {b3=L3,b2=j2,b1=L1,b0=j0}. Native copied golden's formulas verbatim -> every stage's labels mislabel the wmma content (explains everything: tok0 absorbing 4 true tokens' partials -> 8x l; and why fixing l-chain alone never moves gate).
- FIX = rewrite native's label algebra to its OWN map, everywhere: Q stage t,d (867/872: t = row0+gw*16 + 8((lane>>2)&1)+4((lane>>4)&1)+((lane>>1)&1) ... per-slot (i&2)->b1 handled via loop), read-back (897-899): row = 8((lane>>2)&1)+4((lane>>4)&1)+((i&2)?2:0)+(lane&1) wait bits: r={b3=L2,b2=L4,b1=i&2,b0=L0} addr row*16 + col, col c={b3=L3,b2=n&1,b1=L1,b0=i&1}; key_local (908): k = 32j +16dsel+8((lane>>3)&1)+4(n&1)+2((lane>>1)&1)+(i&1); ta/tb/qa/qb (792-793) per-token; Oacc k-index (1000,1009) same treatment; ML/EPI tok labels (1015,1020,1021) = true tok bits. All label-space content then matches golden physically and gate passes by the same argument golden does.
