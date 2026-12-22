#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwenedge::native::qsa_nvfp4 {

// Orthonormal 256-point Fast Walsh-Hadamard Transform (self-inverse, scale = 1/16).
// Lane l (0..31) holds 8 consecutive elements [8*l .. 8*l + 7].
// Since H_256 = H_32 (x) H_8, applying 3 in-register butterflies (bits 0..2) followed by
// 5 warp shuffles (bits 3..7) computes the exact 256-point FWHT with ZERO shared memory.
__device__ __forceinline__ void fwht256_cont8(float (&r)[8], int lane, float scale) {
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] *= scale;
    // Bit 0 (stride 1)
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = r[i], b = r[i + 1];
        r[i] = a + b; r[i + 1] = a - b;
    }
    // Bit 1 (stride 2)
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = r[i],     b0 = r[i + 2];
        const float a1 = r[i + 1], b1 = r[i + 3];
        r[i] = a0 + b0; r[i + 2] = a0 - b0;
        r[i + 1] = a1 + b1; r[i + 3] = a1 - b1;
    }
    // Bit 2 (stride 4)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = r[i], b = r[i + 4];
        r[i] = a + b; r[i + 4] = a - b;
    }
    // Bits 3..7 (warp shuffles across lanes 0..31)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = r[i];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, h, 32);
            v = ((lane & h) == 0) ? (v + v2) : (v2 - v);
        }
        r[i] = v;
    }
}

// Orthonormal 256-point FWHT for a 256-thread block (1 element per thread, col = 0..255).
// Uses ONLY ONE __syncthreads() via warp-level H_32 + register H_8 dot product.
__device__ __forceinline__ float fwht256_block256(float y, float *smem256, int col) {
    const int lane = col & 31;
    const int warp = col >> 5;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float y2 = __shfl_xor_sync(0xffffffffu, y, h, 32);
        y = ((lane & h) == 0) ? (y + y2) : (y2 - y);
    }
    smem256[col] = y;
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float xw = smem256[(w << 5) | lane];
        acc += (__popc(warp & w) & 1) ? -xw : xw;
    }
    return acc * 0.0625f;
}

__device__ __forceinline__ uint8_t e4m3_encode(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ __half e4m3_to_half(uint8_t q) {
    return __half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q), __NV_E4M3));
}

__device__ __forceinline__ float e4m3_to_float(uint8_t q) {
    return __half2float(e4m3_to_half(q));
}

__device__ __forceinline__ uint8_t group_scale_e4m3(float amax) {
    return e4m3_encode(fmaxf(amax, 6.0f * 0.001953125f) * (1.0f / 6.0f));
}

__device__ __forceinline__ uint32_t e2m1_code_sw(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

// Quantize 8 floats against scale `s` into 8 packed E2M1 nibbles (elem 2j in low nibble, 2j+1 in high).
__device__ __forceinline__ uint32_t pack_e2m1_x8(const float (&r)[8], float inv_s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned short b0, b1, b2, b3;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(b0) : "f"(r[0] * inv_s), "f"(r[1] * inv_s));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(b1) : "f"(r[2] * inv_s), "f"(r[3] * inv_s));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(b2) : "f"(r[4] * inv_s), "f"(r[5] * inv_s));
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(b3) : "f"(r[6] * inv_s), "f"(r[7] * inv_s));
    return uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
#else
    uint32_t out = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = fminf(fmaxf(r[i] * inv_s, -6.0f), 6.0f);
        out |= (e2m1_code_sw(q) << (4 * i));
    }
    return out;
#endif
}

__device__ __forceinline__ float e2m1_value14(uint32_t c) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(((c & 8u) << 12) | ((c & 7u) << 9))));
}

// Decode 8 packed E2M1 nibbles + 1 E4M3 scale byte -> 8 FP16 values (uint4).
__device__ __forceinline__ uint4 dequant_nvfp4_x8_h8(uint32_t packed, uint8_t scale_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}" : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(packed));
    const __half2 sc2 = __half2half2(e4m3_to_half(scale_byte));
    const __half2 r0 = __hmul2(*reinterpret_cast<const __half2 *>(&h0), sc2);
    const __half2 r1 = __hmul2(*reinterpret_cast<const __half2 *>(&h1), sc2);
    const __half2 r2 = __hmul2(*reinterpret_cast<const __half2 *>(&h2), sc2);
    const __half2 r3 = __hmul2(*reinterpret_cast<const __half2 *>(&h3), sc2);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t *>(&r0);
    out.y = *reinterpret_cast<const uint32_t *>(&r1);
    out.z = *reinterpret_cast<const uint32_t *>(&r2);
    out.w = *reinterpret_cast<const uint32_t *>(&r3);
    return out;
#else
    const float s = e4m3_to_float(scale_byte) * 16384.0f;
    __half2 h[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t b = (packed >> (8 * e)) & 0xffu;
        h[e] = __floats2half2_rn(e2m1_value14(b & 15u) * s, e2m1_value14(b >> 4) * s);
    }
    return *reinterpret_cast<const uint4 *>(h);
#endif
}

// Decode 8 packed E2M1 nibbles -> 8 unscaled floats (caller multiplies by e4m3_to_float(sc) once!).
// On sm_80/89 returns value * 2^-14 so caller multiplies by e4m3_to_float(sc) * 16384.0f.
__device__ __forceinline__ float nvfp4_raw_scale_factor(uint8_t scale_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    return e4m3_to_float(scale_byte);
#else
    return e4m3_to_float(scale_byte) * 16384.0f;
#endif
}

__device__ __forceinline__ void dequant_nvfp4_x8_raw_f32(uint32_t packed, float (&v)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}" : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(packed));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&h3));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = e2m1_value14((packed >> (4 * i)) & 15u);
    }
#endif
}

} // namespace qwenedge::native::qsa_nvfp4
