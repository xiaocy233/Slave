#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace qwenedge::native {

__device__ __forceinline__ float nvfp4_e2m1_lut(uint32_t nibble) {
    const uint32_t mag = nibble & 7u;
    float v = (mag == 0u) ? 0.0f
            : (mag == 1u) ? 0.5f
            : (mag == 2u) ? 1.0f
            : (mag == 3u) ? 1.5f
            : (mag == 4u) ? 2.0f
            : (mag == 5u) ? 3.0f
            : (mag == 6u) ? 4.0f
                          : 6.0f;
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ __half2 nvfp4_e2m1x2_to_f16x2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    const uint32_t in = byte;
    asm volatile("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(out) : "r"(in));
    return *reinterpret_cast<__half2 *>(&out);
#else
    return __floats2half2_rn(nvfp4_e2m1_lut(byte & 0xFu), nvfp4_e2m1_lut(byte >> 4));
#endif
}

__device__ __forceinline__ __half2 nvfp4_e4m3x2_to_f16x2(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return *reinterpret_cast<__half2 *>(&out);
#else
    __nv_fp8_e4m3 a, b;
    a.__x = uint8_t(pair & 0xFFu);
    b.__x = uint8_t(pair >> 8);
    return __floats2half2_rn(float(a), float(b));
#endif
}

__device__ __forceinline__ float nvfp4_e4m3_to_f32(uint8_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    return __low2float(nvfp4_e4m3x2_to_f16x2(uint16_t(bits)));
#else
    __nv_fp8_e4m3 fp8;
    fp8.__x = bits;
    return float(fp8);
#endif
}

__device__ __forceinline__ uint8_t nvfp4_f32_to_ue4m3(float v) {
    v = fminf(fmaxf(v, 0.0f), 448.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(v), "f"(0.0f));
    return uint8_t(out & 0x7Fu);
#else
    __nv_fp8_e4m3 fp8(v);
    return fp8.__x & 0x7Fu;
#endif
}

__device__ __forceinline__ uint8_t nvfp4_f32x2_to_e2m1x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t pair;
    asm volatile("{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1; mov.b32 %0, {tmp, 0, 0, 0}; }"
                 : "=r"(pair) : "f"(a), "f"(b));
    return uint8_t(pair & 0xFFu);
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = x < 0.0f ? 8u : 0u;
        float ax = fabsf(x);
        uint8_t m = ax < 0.25f ? 0u : ax < 0.75f ? 1u : ax < 1.25f ? 2u :
                    ax < 1.75f ? 3u : ax < 2.5f  ? 4u : ax < 3.5f  ? 5u :
                    ax < 5.0f  ? 6u : 7u;
        return uint8_t(s | m);
    };
    return uint8_t(q1(a) | (q1(b) << 4));
#endif
}

// ----------------------------------------------------------------------------
// Vectorized dynamic per-row activation quantization: FP32/FP16 [rows, K] -> NVFP4
// 1 warp (32 threads) per row; 4 elements per lane -> 128 elements per step,
// 4 lanes per 16-element scale group -> 2 shuffles + coalesced uint16 stores!
// K must be a multiple of 128 (or 64).
// ----------------------------------------------------------------------------
template <typename SrcT>
__global__ void nvfp4_quantize_rows_kernel(const SrcT *__restrict__ src,
                                           uint8_t *__restrict__ dst_nib,
                                           uint8_t *__restrict__ dst_sc,
                                           float *__restrict__ dst_sc2,
                                           int rows, int K) {
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp_in_blk;
    if (row >= rows) return;

    const SrcT *x = src + size_t(row) * K;
    const int K4 = K >> 2;
    float row_max = 0.0f;

    auto load4 = [&](int idx4) -> float4 {
        if constexpr (sizeof(SrcT) == 4) {
            return reinterpret_cast<const float4 *>(x)[idx4];
        } else {
            const uint2 u = reinterpret_cast<const uint2 *>(x)[idx4];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        }
    };

    for (int idx4 = lane; idx4 < K4; idx4 += 32) {
        const float4 v = load4(idx4);
        const float m0 = fmaxf(fabsf(v.x), fabsf(v.y));
        const float m1 = fmaxf(fabsf(v.z), fabsf(v.w));
        row_max = fmaxf(row_max, fmaxf(m0, m1));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
    }

    const float sc2 = row_max > 0.0f ? (row_max / (6.0f * 256.0f)) : 1.0f;
    const float inv_sc2 = row_max > 0.0f ? ((6.0f * 256.0f) / row_max) : 0.0f;
    if (lane == 0) dst_sc2[row] = sc2;

    uint16_t *out_nib16 = reinterpret_cast<uint16_t *>(dst_nib + size_t(row) * (K >> 1));
    uint8_t  *out_sc    = dst_sc + size_t(row) * (K >> 4);

    // 4 lanes per 16-element group; 8 groups per warp step (128 elements)
    const int grp_sub = lane & 3;
    for (int base4 = 0; base4 < K4; base4 += 32) {
        const int idx4 = base4 + lane;
        const bool in_bounds = (idx4 < K4);
        const float4 v = in_bounds ? load4(idx4) : make_float4(0.f, 0.f, 0.f, 0.f);
        float gmax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 2));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xFFFFFFFFu, gmax, 1));

        if (in_bounds) {
            const uint8_t sc_u8 = nvfp4_f32_to_ue4m3((gmax / 6.0f) * inv_sc2);
            const float eff_s = nvfp4_e4m3_to_f32(sc_u8) * sc2;
            const float inv_eff = eff_s > 0.0f ? (1.0f / eff_s) : 0.0f;
            const uint8_t b0 = nvfp4_f32x2_to_e2m1x2(v.x * inv_eff, v.y * inv_eff);
            const uint8_t b1 = nvfp4_f32x2_to_e2m1x2(v.z * inv_eff, v.w * inv_eff);
            out_nib16[idx4] = uint16_t(b0) | (uint16_t(b1) << 8);
            if (grp_sub == 0) {
                out_sc[idx4 >> 2] = sc_u8;
            }
        }
    }
}

// XOR-swizzle helper for 64-byte rows (4 uint4 chunks/row) -> zero SMEM bank conflicts!
__device__ __forceinline__ int nvfp4_swz_u4(int row, int u4_col) {
    return u4_col ^ (row & 3);
}
__device__ __forceinline__ int nvfp4_swz_u32(int row, int u32_col) {
    return u32_col ^ ((row & 3) << 2);
}


__device__ __forceinline__ float nvfp4_dot_pair32_f16(uint4 nib16, uint16_t sc_pair, const __half2 *__restrict__ x16) {
    const __half2 sc2 = nvfp4_e4m3x2_to_f16x2(sc_pair);
    // Group 0 (bytes 0..7 -> nib16.x, nib16.y -> 8 __half2)
    __half2 acc0 = __float2half2_rn(0.0f);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.x >>  0)), x16[0], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.x >>  8)), x16[1], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.x >> 16)), x16[2], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.x >> 24)), x16[3], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.y >>  0)), x16[4], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.y >>  8)), x16[5], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.y >> 16)), x16[6], acc0);
    acc0 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.y >> 24)), x16[7], acc0);
    // Group 1 (bytes 8..15 -> nib16.z, nib16.w -> 8 __half2)
    __half2 acc1 = __float2half2_rn(0.0f);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.z >>  0)), x16[8],  acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.z >>  8)), x16[9],  acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.z >> 16)), x16[10], acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.z >> 24)), x16[11], acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.w >>  0)), x16[12], acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.w >>  8)), x16[13], acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.w >> 16)), x16[14], acc1);
    acc1 = __hfma2(nvfp4_e2m1x2_to_f16x2(uint8_t(nib16.w >> 24)), x16[15], acc1);

    const float s0 = (__low2float(acc0) + __high2float(acc0)) * __low2float(sc2);
    const float s1 = (__low2float(acc1) + __high2float(acc1)) * __high2float(sc2);
    return s0 + s1;
}

} // namespace qwenedge::native
