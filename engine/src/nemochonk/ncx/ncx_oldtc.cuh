// ncx_oldtc.cuh - prefill on tensor cores for Volta (sm_70) and Turing (sm_75), where TF32 and BF16 tensor cores do not exist (sp-pp-old lane).
// Included by ncx_kernels.cu (NVIDIA only).
//
// Trunk (M > 8 rows): the S8_K weights used to be dequantised to BF16 and handed to nc_bf16_linear, which on sm_70/75 without a scratch pointer fell back
// to a loop of 4-row GEMVs (one pass over the whole weight matrix per 4 tokens). Here the weights are dequantised to FP16 (the inverse FWHT128 is applied
// to the weights exactly as before), the activation is converted bf16 -> fp16, and cuBLAS runs an FP16 tensor-core GEMM with FP32 accumulation
// (ncx_main.cu qlin / qlin_f32). Weights keep 11 significant bits (q * scale rounded once), activations 11 bits (bf16 values are exact in FP16 unless
// their magnitude leaves [6e-5, 65504]; values above the range saturate).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

// q8 -> FP16 [N,K] (with the inverse FWHT128 over the columns), block per row (same arithmetic as k_dequant_q8, rounded to FP16 instead of BF16)
__global__ void k_dequant_q8_h(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __half* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
        __syncthreads();
    }
}
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st) {
    k_dequant_q8_h<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
}

// scalar fallback (any alignment / tail)
__global__ void k_bf16_to_h(const __nv_bfloat16* __restrict__ x, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[i]), -65504.f), 65504.f));
}

// sp-oldtc-glue: 8 elements per thread (16-byte loads/stores); identical arithmetic to k_bf16_to_h
__global__ void k_bf16_to_h_vec(const __nv_bfloat16* __restrict__ x, __half* __restrict__ out, size_t n) {
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i + 8u <= n) {
        const uint4 xb = *reinterpret_cast<const uint4*>(x + i);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xb);
        __half2 h[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[k]);
            f.x = fminf(fmaxf(f.x, -65504.f), 65504.f);
            f.y = fminf(fmaxf(f.y, -65504.f), 65504.f);
            h[k] = __float22half2_rn(f);
        }
        *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(h);
    } else {
        for (size_t j = i; j < n; ++j) out[j] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[j]), -65504.f), 65504.f));
    }
}
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st) {
    if (!n) return;
    if ((((uintptr_t)x | (uintptr_t)out) & 15u) == 0u && n >= 8u) {
        const size_t per = (size_t)256 * 8u;
        k_bf16_to_h_vec<<<(unsigned)((n + per - 1) / per), 256, 0, st>>>(x, out, n);
        return;
    }
    k_bf16_to_h<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, out, n);
}

// ---- BM-N1: FP16 range audit and the exact (power-of-two row-scaled) FP16 path for sm_70 / sm_75 ----
// BF16 -> FP16 is exact only inside [2^-14, 65504]: above, the clamps above saturate at 65504 (a wrong value, not an Inf); below, values
// become FP16 subnormals (absolute error <= 2^-25, negligible against the 2^-11 relative rounding of a normal weight) and under 2^-25
// flush to 0. The audit counts, per matrix or per activation batch, the values that would saturate (cnt[0]), the nonzero values under the
// normal range (cnt[1]) and the non-finite ones (cnt[2]). It only reads: nothing the GEMMs see changes.
__device__ __forceinline__ void f16_range_tally(float v, unsigned& sat, unsigned& sub, unsigned& nf) {
    const float a = fabsf(v);
    nf += !(a <= 3.402823466e+38f);                         // NaN or Inf
    sat += (a > 65504.f) && (a <= 3.402823466e+38f);
    sub += (a > 0.f) && (a < 6.103515625e-05f);             // 2^-14
}
__device__ __forceinline__ void f16_range_flush(unsigned sat, unsigned sub, unsigned nf, unsigned long long* cnt) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sat += __shfl_xor_sync(0xffffffffu, sat, o);
        sub += __shfl_xor_sync(0xffffffffu, sub, o);
        nf += __shfl_xor_sync(0xffffffffu, nf, o);
    }
    if ((threadIdx.x & 31) == 0) {
        if (sat) atomicAdd(cnt + 0, (unsigned long long)sat);
        if (sub) atomicAdd(cnt + 1, (unsigned long long)sub);
        if (nf) atomicAdd(cnt + 2, (unsigned long long)nf);
    }
}
// the values k_dequant_q8_h rounds to FP16 (same arithmetic up to the clamp), tallied instead of written
__global__ void k_f16_range_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, unsigned long long* __restrict__ cnt) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    unsigned sat = 0, sub = 0, nf = 0;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        f16_range_tally(v, sat, sub, nf);
        __syncthreads();
    }
    f16_range_flush(sat, sub, nf, cnt);
}
void launch_f16_range_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, unsigned long long* cnt, cudaStream_t st) {
    k_f16_range_q8<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, cnt);
}
__global__ void k_f16_range_bf16(const __nv_bfloat16* __restrict__ x, size_t n, unsigned long long* __restrict__ cnt) {
    unsigned sat = 0, sub = 0, nf = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        f16_range_tally(__bfloat162float(x[i]), sat, sub, nf);
    f16_range_flush(sat, sub, nf, cnt);
}
void launch_f16_range_bf16(const __nv_bfloat16* x, size_t n, unsigned long long* cnt, cudaStream_t st) {
    if (n) k_f16_range_bf16<<<(unsigned)std::min<size_t>((n + 255) / 256, 1024), 256, 0, st>>>(x, n, cnt);
}

// Exact FP16 route (NCX_F16_ROWSCALE=1): every activation row m is multiplied by 2^-e_m, e_m >= 0 the smallest exponent that brings its
// largest magnitude to <= 65504, and the GEMM output row is multiplied back by 2^e_m (rs[m]). Powers of two are exact in FP16 and FP32
// (FP32 accumulation, no overflow at these sizes), so C = 2^e_m * (2^-e_m A) W is the true product wherever the old path saturated.
// Where no value of a row leaves the range (every row of every measured prompt so far: see docs/v100-bigmodels/nemochonk.md), e_m = 0,
// the scale is 1.0f and both the FP16 input and the output are bit-identical to k_bf16_to_h + k_slice_out. Non-finite rows keep e = 0.
__device__ __forceinline__ float f16_pow2_for(float amax) {
    if (!(amax > 65504.f) || !(amax <= 3.402823466e+38f)) return 1.0f;
    float s = 1.0f;
    while (amax > 65504.f) { amax *= 0.5f; s *= 2.0f; }   // at most 114 halvings for a finite float
    return s;
}
__global__ void __launch_bounds__(256) k_bf16_to_h_rowscale(const __nv_bfloat16* __restrict__ x, int K, __half* __restrict__ out, float* __restrict__ rs) {
    __shared__ float s_red[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * K;
    float amax = 0.f;
    for (int c = tid; c < K; c += 256) amax = fmaxf(amax, fabsf(__bfloat162float(xr[c])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) s_red[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float a = tid < 8 ? s_red[tid] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        if (tid == 0) s_red[0] = a;
    }
    __syncthreads();
    const float up = f16_pow2_for(s_red[0]);
    const float dn = 1.0f / up;   // exact: up is a power of two
    if (tid == 0) rs[row] = up;
    __half* orow = out + (size_t)row * K;
    for (int c = tid; c < K; c += 256) orow[c] = __float2half_rn(fminf(fmaxf(__bfloat162float(xr[c]) * dn, -65504.f), 65504.f));
}
void launch_bf16_to_h_rowscale(const __nv_bfloat16* x, int M, int K, __half* out, float* rs, cudaStream_t st) {
    if (M > 0 && K > 0) k_bf16_to_h_rowscale<<<M, 256, 0, st>>>(x, K, out, rs);
}
// q8 -> FP16 like k_dequant_q8_h, with row n of the weight multiplied by 2^-e_n (cs[n] = 2^e_n) when its largest dequantised magnitude
// exceeds 65504 (only for a matrix the load-time audit flagged; the values are recomputed in a second pass, FWHT included).
__global__ void k_dequant_q8_h_rowscale(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __half* __restrict__ out, float* __restrict__ cs) {
    __shared__ float s[128];
    __shared__ float s_red[4];
    const int row = blockIdx.x, tid = threadIdx.x;
    float amax = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        float dn = 1.0f;
        if (pass == 1) {
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            if ((tid & 31) == 0) s_red[tid >> 5] = amax;
            __syncthreads();
            const float up = f16_pow2_for(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])));
            dn = 1.0f / up;
            if (tid == 0) cs[row] = up;
        }
        for (int cb = 0; cb < K; cb += 128) {
            const size_t idx = (size_t)row * K + cb + tid;
            float v = (float)q[idx] * sc[idx >> 6];
            if (fwht) {
                s[tid] = v;
                __syncthreads();
                fwht128_smem(s, tid);
                v = s[tid];
            }
            if (pass == 0) amax = fmaxf(amax, fabsf(v));
            else out[idx] = __float2half_rn(fminf(fmaxf(v * dn, -65504.f), 65504.f));
            __syncthreads();
        }
    }
}
void launch_dequant_q8_h_rowscale(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, float* cs, cudaStream_t st) {
    k_dequant_q8_h_rowscale<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out, cs);
}
// c[M][nn] -> y[M][N] like k_slice_out, times rs[m] (activation row scale) and cs[n0 + j] (weight row scale) when given
template <typename OutT>
__global__ void k_slice_out_scaled(const float* __restrict__ c, int M, int nn, int N, int n0, const float* __restrict__ rs, const float* __restrict__ cs, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * nn) return;
    const int m = (int)(i / nn), j = (int)(i % nn);
    float v = c[i];
    if (rs) v *= rs[m];
    if (cs) v *= cs[n0 + j];
    y[(size_t)m * N + n0 + j] = cvt_out<OutT>(v);
}
void launch_slice_out_scaled_bf16(const float* c, int M, int nn, int N, int n0, const float* rs, const float* cs, __nv_bfloat16* y, cudaStream_t st) {
    const size_t n = (size_t)M * nn;
    k_slice_out_scaled<__nv_bfloat16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, rs, cs, y);
}
void launch_slice_out_scaled_f32(const float* c, int M, int nn, int N, int n0, const float* rs, const float* cs, float* y, cudaStream_t st) {
    const size_t n = (size_t)M * nn;
    k_slice_out_scaled<float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, rs, cs, y);
}

// c[M][nn] (float, the GEMM tile of the output columns n0 .. n0+nn) -> y[M][N]
// scalar fallback
template <typename OutT>
__global__ void k_slice_out(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * nn) return;
    const int m = (int)(i / nn), j = (int)(i % nn);
    y[(size_t)m * N + n0 + j] = cvt_out<OutT>(c[i]);
}

// sp-oldtc-glue: 8 columns per thread, no per-element div/mod, 16-byte stores when aligned
template <typename OutT>
__global__ void k_slice_out_vec(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const int m = blockIdx.y;
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (j >= nn) return;
    const float* src = c + (size_t)m * nn + j;
    OutT* dst = y + (size_t)m * N + n0 + j;
    if (j + 8 <= nn) {
        const float4 a = *reinterpret_cast<const float4*>(src);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        alignas(16) OutT o[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = cvt_out<OutT>(v[k]);
        if constexpr (sizeof(OutT) == 4) {
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&o[0]);
            *reinterpret_cast<float4*>(dst + 4) = *reinterpret_cast<const float4*>(&o[4]);
        } else {
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&o[0]);
        }
    } else {
        for (int k = 0; k < nn - j; ++k) dst[k] = cvt_out<OutT>(src[k]);
    }
}
template <typename OutT>
static void launch_slice_out_impl(const float* c, int M, int nn, int N, int n0, OutT* y, cudaStream_t st) {
    const bool vec = (((uintptr_t)c | (uintptr_t)y) & 15u) == 0u && (nn & 7) == 0 && (N & 7) == 0 && (n0 & 7) == 0 && nn >= 8;
    if (vec) {
        const int bx = ((nn >> 3) + 127) / 128;
        dim3 grid((unsigned)bx, (unsigned)M);
        k_slice_out_vec<OutT><<<grid, 128, 0, st>>>(c, M, nn, N, n0, y);
        return;
    }
    const size_t n = (size_t)M * nn;
    k_slice_out<OutT><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    launch_slice_out_impl<__nv_bfloat16>(c, M, nn, N, n0, y, st);
}
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    launch_slice_out_impl<float>(c, M, nn, N, n0, y, st);
}
