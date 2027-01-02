// include/strata/kernels/sm70_ungate.hpp - BM-V7a: let a kernel or policy gated on compute capability 8.0+ run on a Volta card (sm_70) where the
// gated code uses no sm_80-only instruction.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Several opt-in paths test `major >= 8` although their kernels are plain FP32 / integer code that ptxas already builds for sm_70 in every sm_70 engine (the
// gate was written when only Ampere and newer cards were measured).  Audited (docs/v100-bigmodels/core.md, BM-V7a):
//   router    router_fuse.cu  FP32 FMA (.ftz) + shuffles + atomics, 11.5 KB static shared memory: nothing sm_80-only.        STRATA_ROUTER_FUSE=1 path.
//   qsa_index qsa_index.cu    FP32 + __half conversions + shuffles + atomics (s26_tsum.cuh sums): nothing sm_80-only.        STRATA_QSA_INDEX_FUSE=1 path.
//   kqp       kqp_parallel.hpp a POLICY gate (STRATA_KQP_PARALLEL), not a kernel: every sm_80 tensor-core kernel it reaches keeps its own gate
//             (iq_kernels.cu kqp_sm80_tc major >= 8; moe_tc_kq_w64.cuh binaryVersion >= 80; qsa_decode_attn.cu attn_dec_fp16tc_on binaryVersion >= 80),
//             so on sm_70 those sub-paths fall back to the DP4A / FP32 kernels as they do for the switch off.
// Not ungated: head_wide.cu (STRATA_HEAD_WIDE) - its kernels are int8 mma.sync.m8n8k16 + cp.async, compiled only under __CUDA_ARCH__ >= 800 (the sm_70
// binary has empty bodies), so the binaryVersion >= 80 test must stay.
//
// STRATA_SM70_UNGATE: unset / 0 (the default) = every gate as before.  1 / all = every gate above.  Otherwise a comma list of the names
// (router,qsa_index,kqp).  Only compute capability 7.x is affected; 8.0+ and older cards are exactly as before.
#pragma once

#include <cstdlib>
#include <cstring>

namespace strata::kernels {

/// Pure: whether `spec` (the value of STRATA_SM70_UNGATE) ungates `gate`.
inline bool sm70_ungate_spec(const char* spec, const char* gate) {
    if (spec == nullptr || spec[0] == '\0' || gate == nullptr) return false;
    if ((spec[0] == '0' && spec[1] == '\0')) return false;
    if (std::strcmp(spec, "1") == 0 || std::strcmp(spec, "all") == 0) return true;
    const size_t n = std::strlen(gate);
    for (const char* p = spec; *p != '\0';) {
        const char* e = std::strchr(p, ',');
        const size_t len = e != nullptr ? (size_t) (e - p) : std::strlen(p);
        if (len == n && std::strncmp(p, gate, n) == 0) return true;
        if (e == nullptr) break;
        p = e + 1;
    }
    return false;
}

/// Whether a card of compute capability `major` passes a gate that was `major >= 8`: 8+ always, 7.x only when STRATA_SM70_UNGATE names `gate`.
inline bool sm80_gate_or_sm70_ungated(int major, const char* gate) {
    if (major >= 8) return true;
    return major == 7 && sm70_ungate_spec(std::getenv("STRATA_SM70_UNGATE"), gate);
}

}  // namespace strata::kernels
