#include "../pdl.cuh"
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace qwenedge::native {

// ============================================================================
// Planar Per-Row INT8 Dense Linear Engine (Stage 2: 669 TOPS Fused MMA + 95%-BW Fused Decode)
// In-place layout inside existing GGML_TYPE_Q8_0 device buffer (ZERO extra VRAM!):
//   [0 .. N*K - 1]                           : int8_t w_i8[N, K] (16B aligned)
//   [align256(N*K) .. align256(N*K) + 4*N -1]: float  w_sc[N]
// ============================================================================

inline size_t int8_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline size_t int8_weight_bytes(int N, int K) {
    return int8_align256(size_t(N) * size_t(K)) + size_t(N) * sizeof(float);
}

inline void int8_weight_ptrs(const void *base, int N, int K, const int8_t *&w_i8, const float *&w_sc) {
    const auto *p = static_cast<const uint8_t *>(base);
    w_i8 = reinterpret_cast<const int8_t *>(p);
    w_sc = reinterpret_cast<const float *>(p + int8_align256(size_t(N) * size_t(K)));
}

inline size_t int8_act_bytes(int M, int K) {
    return int8_align256(size_t(M) * size_t(K)) + int8_align256(size_t(M) * sizeof(float));
}

inline void int8_act_ptrs(void *base, int M, int K, int8_t *&x_i8, float *&x_sc) {
    auto *p = static_cast<uint8_t *>(base);
    x_i8 = reinterpret_cast<int8_t *>(p);
    x_sc = reinterpret_cast<float *>(p + int8_align256(size_t(M) * size_t(K)));
}

inline size_t int8_blk64_act_bytes(int M, int K) {
    return int8_align256(size_t(M) * size_t(K)) + int8_align256(size_t(M) * size_t(K / 64) * sizeof(__half));
}

inline void int8_blk64_act_ptrs(void *base, int M, int K, int8_t *&x_i8, __half *&x_blk_sc) {
    auto *p = static_cast<uint8_t *>(base);
    x_i8 = reinterpret_cast<int8_t *>(p);
    x_blk_sc = reinterpret_cast<__half *>(p + int8_align256(size_t(M) * size_t(K)));
}

// One-time GPU repack from GGML Q8_0 [N, K] -> planar per-row INT8 (w_i8[N, K], w_sc[N])
__global__ void repack_q8_0_to_row_int8_kernel(const block_q8_0 *__restrict__ src,
                                               int8_t *__restrict__ dst_i8,
                                               float *__restrict__ dst_sc,
                                               int N, int K) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp;
    if (row >= N) return;

    const int nblocks = K >> 5;
    const block_q8_0 *wrow = src + size_t(row) * nblocks;

    float row_max = 0.0f;
    for (int b = lane; b < nblocks; b += 32) {
        const block_q8_0 &blk = wrow[b];
        const float d = fabsf(__half2float(blk.d));
        int bmax = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int v = abs(int(blk.qs[i]));
            if (v > bmax) bmax = v;
        }
        row_max = fmaxf(row_max, d * float(bmax));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
    }

    const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
    const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    if (lane == 0) dst_sc[row] = sc;

    int8_t *out_row = dst_i8 + size_t(row) * K;
    for (int b = lane; b < nblocks; b += 32) {
        const block_q8_0 &blk = wrow[b];
        const float ratio = __half2float(blk.d) * inv_sc;
        int8_t *dst_blk = out_row + (b << 5);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int q = __float2int_rn(float(blk.qs[i]) * ratio);
            dst_blk[i] = int8_t(max(-127, min(127, q)));
        }
    }
}

// Vectorized dynamic per-row activation quantizer for Prefill: FP32 [M, K] -> int8_t [M, K] + float [M]
__global__ void int8_quantize_rows_kernel(const float *__restrict__ src,
                                          int8_t *__restrict__ dst_i8,
                                          float *__restrict__ dst_sc,
                                          int M, int K) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp;
    if (row >= M) return;

    const float4 *x4 = reinterpret_cast<const float4 *>(src + size_t(row) * K);
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * K);
    const int K4 = K >> 2;
    if (K == 2048) {
        float4 reg[16];
        float row_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float4 v = __ldg(x4 + lane + j * 32);
            reg[j] = v;
            row_max = fmaxf(row_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
        const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
        const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
        if (lane == 0) dst_sc[row] = sc;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float4 v = reg[j];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
            out_u32[lane + j * 32] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        return;
    }
    float row_max = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 v = __ldg(x4 + i);
        row_max = fmaxf(row_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
    }

    const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
    const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    if (lane == 0) dst_sc[row] = sc;

    for (int i = lane; i < K4; i += 32) {
        const float4 v = __ldg(x4 + i);
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
        out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Low-latency 256-thread/row quantizer for Decode (M <= 8): 8 warps cooperate on K.
__global__ void int8_quantize_rows_small_kernel(const float *__restrict__ src,
                                                int8_t *__restrict__ dst_i8,
                                                float *__restrict__ dst_sc,
                                                int M, int K) {
    pdl_wait();
    const int row = int(blockIdx.x);
    if (row >= M) return;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float4 *x4 = reinterpret_cast<const float4 *>(src + size_t(row) * K);
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * K);
    const int K4 = K >> 2;
    __shared__ float s_wmax[8];
    if (K4 <= 2048) {
        float4 reg[8];
        int cnt = 0;
        float lmax = 0.0f;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = __ldg(x4 + i);
            reg[cnt++] = v;
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        if (lane == 0) s_wmax[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float mval = s_wmax[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) mval = fmaxf(mval, s_wmax[w]);
            dst_sc[row] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
            s_wmax[0] = mval > 0.0f ? (127.0f / mval) : 0.0f;
        }
        __syncthreads();
        pdl_launch_dependents();
        const float inv_sc = s_wmax[0];
        for (int j = 0; j < cnt; ++j) {
            const float4 v = reg[j];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
            out_u32[tid + j * 256] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        return;
    }
    float lmax = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = __ldg(x4 + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mval = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mval = fmaxf(mval, s_wmax[w]);
        dst_sc[row] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
        s_wmax[0] = mval > 0.0f ? (127.0f / mval) : 0.0f;
    }
    __syncthreads();
    const float inv_sc = s_wmax[0];
    for (int i = tid; i < K4; i += 256) {
        const float4 v = __ldg(x4 + i);
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
        out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Vectorized dynamic per-row activation quantizer for F16 inputs (e.g. HC prefill normalized):
// FP16 [M, K] -> int8_t [M, K] + float [M]
__global__ void int8_quantize_rows_f16_kernel(const __half *__restrict__ src,
                                              int8_t *__restrict__ dst_i8,
                                              float *__restrict__ dst_sc,
                                              int M, int K) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp;
    if (row >= M) return;

    if (K == 2048 || K == 2560) {
        const uint4 *x8 = reinterpret_cast<const uint4 *>(src + size_t(row) * K);
        uint2 *out_u64 = reinterpret_cast<uint2 *>(dst_i8 + size_t(row) * K);
        const int n8 = K >> 8; // 8 for 2048, 10 for 2560
        uint4 reg[10];
        float row_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            if (j < n8) {
                const uint4 u = __ldg(x8 + lane + j * 32);
                reg[j] = u;
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
                const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                const float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
                row_max = fmaxf(row_max, fmaxf(m0, m1));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
        const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
        const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
        if (lane == 0) dst_sc[row] = sc;
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            if (j < n8) {
                const uint4 u = reg[j];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
                const uint32_t w0 = uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f0.x * inv_sc))))))
                                  | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f0.y * inv_sc)))))) << 8)
                                  | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f1.x * inv_sc)))))) << 16)
                                  | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f1.y * inv_sc)))))) << 24);
                const uint32_t w1 = uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f2.x * inv_sc))))))
                                  | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f2.y * inv_sc)))))) << 8)
                                  | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f3.x * inv_sc)))))) << 16)
                                  | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(f3.y * inv_sc)))))) << 24);
                out_u64[lane + j * 32] = make_uint2(w0, w1);
            }
        }
        return;
    }

    const uint2 *x4 = reinterpret_cast<const uint2 *>(src + size_t(row) * K);
    const int K4 = K >> 2;
    float row_max = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const uint2 u = __ldg(x4 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        row_max = fmaxf(row_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
    }

    const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
    const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    if (lane == 0) dst_sc[row] = sc;

    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * K);
    for (int i = lane; i < K4; i += 32) {
        const uint2 u = __ldg(x4 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f0.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f0.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f1.x * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f1.y * inv_sc)))));
        out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Fused SwiGLU + dynamic per-row INT8 activation quantizer for Prefill:
// joined [M, 2*inner] (F32 or F16) -> int8_t [M, inner] + float [M]
template <bool InF16>
__global__ void int8_swiglu_quantize_rows_kernel(const void *__restrict__ joined,
                                                 int8_t *__restrict__ dst_i8,
                                                 float *__restrict__ dst_sc,
                                                 int M, int inner) {
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + warp;
    if (row >= M) return;

    const int K4 = inner >> 2;
    const size_t row_off4 = size_t(row) * size_t(2 * K4);
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * inner);

    auto load4 = [&](size_t idx4) -> float4 {
        if constexpr (InF16) {
            const uint2 u = __ldg(reinterpret_cast<const uint2 *>(joined) + idx4);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            return __ldg(reinterpret_cast<const float4 *>(joined) + idx4);
        }
    };
    auto swiglu4 = [](float4 g, float4 u) -> float4 {
        return make_float4(
            (g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x,
            (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y,
            (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z,
            (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w);
    };

    if (K4 <= 256) {
        float4 reg[8];
        float row_max = 0.0f;
        int cnt = 0;
        for (int i = lane; i < K4; i += 32, ++cnt) {
            const float4 v = swiglu4(load4(row_off4 + i), load4(row_off4 + K4 + i));
            reg[cnt] = v;
            row_max = fmaxf(row_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
        const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
        const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
        if (lane == 0) dst_sc[row] = sc;
        for (int j = 0; j < cnt; ++j) {
            const float4 v = reg[j];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
            out_u32[lane + j * 32] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        return;
    }

    float row_max = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 v = swiglu4(load4(row_off4 + i), load4(row_off4 + K4 + i));
        row_max = fmaxf(row_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        row_max = fmaxf(row_max, __shfl_xor_sync(0xFFFFFFFFu, row_max, off));
    const float sc = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
    const float inv_sc = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    if (lane == 0) dst_sc[row] = sc;
    for (int i = lane; i < K4; i += 32) {
        const float4 v = swiglu4(load4(row_off4 + i), load4(row_off4 + K4 + i));
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
        out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Fused QSA gated-attention multiply + dynamic per-row INT8 activation quantizer for Prefill:
// a [M, heads*hd] * sigmoid(full_gate) -> int8_t [M, heads*hd] + float [M]
// 1 CTA (256 threads) per row -> single-pass register-cached for K <= 8192!
__global__ void int8_attn_gate_quantize_rows_kernel(const float4 *__restrict__ a,
                                                    const float4 *__restrict__ full,
                                                    int8_t *__restrict__ dst_i8,
                                                    float *__restrict__ dst_sc,
                                                    int M, int hd4, int heads, int full_stride4) {
    const int row = int(blockIdx.x);
    if (row >= M) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4 = heads * hd4;
    const float4 *a_row = a + size_t(row) * K4;
    const float4 *f_row = full + size_t(row) * full_stride4;
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * (K4 << 2));
    __shared__ float s_wmax[8];

    auto gated4 = [&](int col4) -> float4 {
        const int h = col4 / hd4;
        const int d4 = col4 - h * hd4;
        const float4 av = __ldg(a_row + col4);
        const float4 gv = __ldg(f_row + size_t(h) * (2 * hd4) + hd4 + d4);
        return make_float4(
            av.x * __frcp_rn(1.0f + __expf(-gv.x)),
            av.y * __frcp_rn(1.0f + __expf(-gv.y)),
            av.z * __frcp_rn(1.0f + __expf(-gv.z)),
            av.w * __frcp_rn(1.0f + __expf(-gv.w)));
    };

    if (K4 <= 2048) {
        float4 reg[8];
        float lmax = 0.0f;
        int cnt = 0;
        for (int col4 = tid; col4 < K4; col4 += 256, ++cnt) {
            const float4 v = gated4(col4);
            reg[cnt] = v;
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        if (lane == 0) s_wmax[warp] = lmax;
        __syncthreads();
        if (tid == 0) {
            float mval = s_wmax[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) mval = fmaxf(mval, s_wmax[w]);
            dst_sc[row] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
            s_wmax[0] = mval > 0.0f ? (127.0f / mval) : 0.0f;
        }
        __syncthreads();
        const float inv_sc = s_wmax[0];
        for (int j = 0; j < cnt; ++j) {
            const float4 v = reg[j];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
            out_u32[tid + j * 256] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        return;
    }

    float lmax = 0.0f;
    for (int col4 = tid; col4 < K4; col4 += 256) {
        const float4 v = gated4(col4);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mval = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mval = fmaxf(mval, s_wmax[w]);
        dst_sc[row] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
        s_wmax[0] = mval > 0.0f ? (127.0f / mval) : 0.0f;
    }
    __syncthreads();
    const float inv_sc = s_wmax[0];
    for (int col4 = tid; col4 < K4; col4 += 256) {
        const float4 v = gated4(col4);
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
        out_u32[col4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__device__ __forceinline__ int int8_swz4(int r, int c4) { return c4 ^ (r & 3); }

// 669 TOPS Fused INT8 TensorCore GEMM: Y_f32[M, N] = (X_i8[M, K] * W_i8[N, K]^T) * (x_sc[M] * w_sc[N])
// BM=128, BN=128, BK=64, 8 warps = 256 threads; ZERO separate rescale kernel, sm_80+ portable (4090/5090/PRO5000)!
template <bool StoreF16 = false, bool FoldTail8 = false>
__global__ void __launch_bounds__(256, 2) int8_gemm_mma_fused(
        const int8_t *__restrict__ W, const float *__restrict__ w_sc,
        const int8_t *__restrict__ X, const float *__restrict__ x_sc,
        void *__restrict__ Y, int M, int N, int K) {
    const int grid_n = int(gridDim.x);
    const int grid_m = int(gridDim.y);
    const int flat = int(blockIdx.y) * grid_n + int(blockIdx.x);
    constexpr int kSwzM = 8;
    const int m_grp = flat / (grid_n * kSwzM);
    const int rem = flat - m_grp * (grid_n * kSwzM);
    const int m_rows = min(kSwzM, grid_m - m_grp * kSwzM);
    const int bx = rem / m_rows;
    const int by = m_grp * kSwzM + (rem - bx * m_rows);
    const int col0 = bx * 128;
    const int row0 = by * 128;
    if (row0 >= M || col0 >= N) return;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int mw = warp >> 1, nw = warp & 1;

    __shared__ alignas(16) uint4 sA[2][128][4];
    __shared__ alignas(16) uint4 sB[2][128][4];
    __shared__ alignas(16) uint4 sBt[2][8][4];
    const bool has_tail = FoldTail8 && (bx == grid_n - 1);

    auto load_stage = [&](int st, int k0) {
        const int r0 = tid >> 2, c4 = tid & 3;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 64, sc = int8_swz4(r, c4);
            const int gm = row0 + r, gn = col0 + r;
            uint4 *dA = &sA[st][r][sc], *dB = &sB[st][r][sc];
            if (gm < M) {
                const uint4 *src = reinterpret_cast<const uint4 *>(X + size_t(gm) * K + k0) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dA))), "l"(src) : "memory");
#else
                *dA = *src;
#endif
            } else *dA = make_uint4(0, 0, 0, 0);
            if (gn < N) {
                const uint4 *src = reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dB))), "l"(src) : "memory");
#else
                *dB = *src;
#endif
            } else *dB = make_uint4(0, 0, 0, 0);
        }
        if constexpr (FoldTail8) {
            if (has_tail && tid < 32) {
                const int r = tid >> 2, c4t = tid & 3;
                const int gn = col0 + 128 + r;
                uint4 *dBt = &sBt[st][r][int8_swz4(r, c4t)];
                if (gn < N) {
                    const uint4 *src = reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0) + c4t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dBt))), "l"(src) : "memory");
#else
                    *dBt = *src;
#endif
                } else *dBt = make_uint4(0, 0, 0, 0);
            }
        }
    };

    const int n_steps = K >> 6;
    load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif

    int32_t acc[2][8][4] = {};
    int32_t acc_t[2][4] = {};
    const int m0 = mw * 32, n0 = nw * 64;
    const int a_r_sub = lane & 15, a_c_sub = lane >> 4;
    const int b_r_sub = lane & 7, b_c_sub = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            load_stage(nxt, (step + 1) << 6);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k4 = ks * 2;
            uint32_t a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = m0 + mt * 16 + a_r_sub;
                const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(&sA[cur][ar][int8_swz4(ar, k4 + a_c_sub)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[mt][0]), "=r"(a[mt][1]), "=r"(a[mt][2]), "=r"(a[mt][3]) : "r"(ap));
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int br = n0 + nt * 8 + b_r_sub;
                const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&sB[cur][br][int8_swz4(br, k4 + b_c_sub)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(bp));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(acc[mt][nt][0]), "=r"(acc[mt][nt][1]), "=r"(acc[mt][nt][2]), "=r"(acc[mt][nt][3])
                        : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]),
                          "r"(b0), "r"(b1),
                          "r"(acc[mt][nt][0]), "r"(acc[mt][nt][1]), "r"(acc[mt][nt][2]), "r"(acc[mt][nt][3]));
                }
            }
            if constexpr (FoldTail8) {
                if (has_tail && nw == 1) {
                    const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&sBt[cur][b_r_sub][int8_swz4(b_r_sub, k4 + b_c_sub)]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(bp));
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(acc_t[mt][0]), "=r"(acc_t[mt][1]), "=r"(acc_t[mt][2]), "=r"(acc_t[mt][3])
                            : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]),
                              "r"(b0), "r"(b1),
                              "r"(acc_t[mt][0]), "r"(acc_t[mt][1]), "r"(acc_t[mt][2]), "r"(acc_t[mt][3]));
                    }
                }
            }
        }
#else
        const int gid_f = lane >> 2, t4_f = lane & 3;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = m0 + mt * 16 + gid_f, r1 = r0 + 8;
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = n0 + nt * 8 + t4_f * 2, c1 = c0 + 1;
                for (int c4 = 0; c4 < 4; ++c4) {
                    const int4 va0 = *reinterpret_cast<const int4 *>(&sA[cur][r0][int8_swz4(r0, c4)]);
                    const int4 va1 = *reinterpret_cast<const int4 *>(&sA[cur][r1][int8_swz4(r1, c4)]);
                    const int4 vb0 = *reinterpret_cast<const int4 *>(&sB[cur][c0][int8_swz4(c0, c4)]);
                    const int4 vb1 = *reinterpret_cast<const int4 *>(&sB[cur][c1][int8_swz4(c1, c4)]);
                    acc[mt][nt][0] = __dp4a(va0.x, vb0.x, __dp4a(va0.y, vb0.y, __dp4a(va0.z, vb0.z, __dp4a(va0.w, vb0.w, acc[mt][nt][0]))));
                    acc[mt][nt][1] = __dp4a(va0.x, vb1.x, __dp4a(va0.y, vb1.y, __dp4a(va0.z, vb1.z, __dp4a(va0.w, vb1.w, acc[mt][nt][1]))));
                    acc[mt][nt][2] = __dp4a(va1.x, vb0.x, __dp4a(va1.y, vb0.y, __dp4a(va1.z, vb0.z, __dp4a(va1.w, vb0.w, acc[mt][nt][2]))));
                    acc[mt][nt][3] = __dp4a(va1.x, vb1.x, __dp4a(va1.y, vb1.y, __dp4a(va1.z, vb1.z, __dp4a(va1.w, vb1.w, acc[mt][nt][3]))));
                }
            }
        }
#endif
        __syncthreads();
    }

    const int gid = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gm0 = row0 + m0 + mt * 16 + gid;
        const int gm1 = gm0 + 8;
        const float xs0 = gm0 < M ? x_sc[gm0] : 0.0f;
        const float xs1 = gm1 < M ? x_sc[gm1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int gn = col0 + n0 + nt * 8 + t4 * 2;
            if (gn + 1 < N) {
                const float2 ws = *reinterpret_cast<const float2 *>(w_sc + gn);
                if constexpr (StoreF16) {
                    auto *Yh = static_cast<__half *>(Y);
                    if (gm0 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm0) * N + gn) =
                        __floats2half2_rn(float(acc[mt][nt][0]) * (xs0 * ws.x), float(acc[mt][nt][1]) * (xs0 * ws.y));
                    if (gm1 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm1) * N + gn) =
                        __floats2half2_rn(float(acc[mt][nt][2]) * (xs1 * ws.x), float(acc[mt][nt][3]) * (xs1 * ws.y));
                } else {
                    auto *Yf = static_cast<float *>(Y);
                    if (gm0 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm0) * N + gn) =
                        make_float2(float(acc[mt][nt][0]) * (xs0 * ws.x), float(acc[mt][nt][1]) * (xs0 * ws.y));
                    if (gm1 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm1) * N + gn) =
                        make_float2(float(acc[mt][nt][2]) * (xs1 * ws.x), float(acc[mt][nt][3]) * (xs1 * ws.y));
                }
            }
        }
        if constexpr (FoldTail8) {
            if (has_tail && nw == 1) {
                const int gn = col0 + 128 + t4 * 2;
                if (gn + 1 < N) {
                    const float2 ws = *reinterpret_cast<const float2 *>(w_sc + gn);
                    if constexpr (StoreF16) {
                        auto *Yh = static_cast<__half *>(Y);
                        if (gm0 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm0) * N + gn) =
                            __floats2half2_rn(float(acc_t[mt][0]) * (xs0 * ws.x), float(acc_t[mt][1]) * (xs0 * ws.y));
                        if (gm1 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm1) * N + gn) =
                            __floats2half2_rn(float(acc_t[mt][2]) * (xs1 * ws.x), float(acc_t[mt][3]) * (xs1 * ws.y));
                    } else {
                        auto *Yf = static_cast<float *>(Y);
                        if (gm0 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm0) * N + gn) =
                            make_float2(float(acc_t[mt][0]) * (xs0 * ws.x), float(acc_t[mt][1]) * (xs0 * ws.y));
                        if (gm1 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm1) * N + gn) =
                            make_float2(float(acc_t[mt][2]) * (xs1 * ws.x), float(acc_t[mt][3]) * (xs1 * ws.y));
                    }
                }
            }
        }
    }
}

// Fused Decode Aligned INT8 GEMV V2: takes FP32 x directly (ZERO separate int8_quantize launch!)
// Mode A (RowsPerCta=2, 64 threads = 2 warps, 1 warp/row): for N > 1024 -> saturates all 170 SMs!
// Mode B (RowsPerCta=1, 128 threads = 4 warps cooperating on K): for N <= 1024 -> 4x more CTAs!
template <int Tokens, int RowsPerCta>
__global__ void __launch_bounds__(RowsPerCta == 2 ? 64 : 128, 6) dense_int8_decode_fused_v2(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const float *__restrict__ x_f32, float *__restrict__ out,
        int M, int N, int K) {

    pdl_wait();
    const int m_base = int(blockIdx.y) * Tokens;
    const int count = min(Tokens, M - m_base);
    if (count <= 0) return;

    constexpr int Threads = (RowsPerCta == 2) ? 64 : 128;
    constexpr int Warps   = Threads >> 5;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // SMEM holds quantized x_i8[count][K] (for K<=4096: max 32 KB!) + x_sc[Tokens] + reduce scratch
    extern __shared__ uint8_t smem_raw[];
    int8_t *s_xi8 = reinterpret_cast<int8_t *>(smem_raw);
    __shared__ float s_xsc[Tokens];
    __shared__ float s_rmax[Tokens][Warps];
    __shared__ int32_t s_part[Tokens][4];

    const int K4  = K >> 2;
    const int K16 = K >> 4;

    // Step 1: Fused cooperative FP32 -> INT8 quantization of x[m_base..+count-1, 0..K-1] into SMEM!
    for (int t = 0; t < count; ++t) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x_f32 + size_t(m_base + t) * K);
        float lmax = 0.0f;
        for (int i = tid; i < K4; i += Threads) {
            const float4 v = __ldg(x4 + i);
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        if (lane == 0) s_rmax[t][warp] = lmax;
    }
    __syncthreads();
    if (tid < count) {
        float mval = s_rmax[tid][0];
        #pragma unroll
        for (int w = 1; w < Warps; ++w) mval = fmaxf(mval, s_rmax[tid][w]);
        s_xsc[tid] = (mval > 0.0f) ? (mval / 127.0f) : 1.0f;
        s_rmax[tid][0] = (mval > 0.0f) ? (127.0f / mval) : 0.0f; // store inv_sc
    }
    __syncthreads();
    for (int t = 0; t < count; ++t) {
        const float inv_sc = s_rmax[t][0];
        const float4 *x4 = reinterpret_cast<const float4 *>(x_f32 + size_t(m_base + t) * K);
        uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(s_xi8 + size_t(t) * K);
        for (int i = tid; i < K4; i += Threads) {
            const float4 v = __ldg(x4 + i);
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
            dst_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();

    const int4 *s_x4 = reinterpret_cast<const int4 *>(s_xi8);
    int32_t acc[Tokens] = {};

    if constexpr (RowsPerCta == 2) {
        const int row = int(blockIdx.x) * 2 + warp;
        if (row >= N) return;
        const int4 *w_row4 = reinterpret_cast<const int4 *>(w_i8 + size_t(row) * K);
        for (int i = lane; i < K16; i += 32) {
            const int4 w4 = __ldg(w_row4 + i);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t >= count) break;
                const int4 x4 = s_x4[size_t(t) * K16 + i];
                acc[t] = __dp4a(w4.x, x4.x, acc[t]);
                acc[t] = __dp4a(w4.y, x4.y, acc[t]);
                acc[t] = __dp4a(w4.z, x4.z, acc[t]);
                acc[t] = __dp4a(w4.w, x4.w, acc[t]);
            }
        }
        const float ws = w_sc[row];
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            int32_t v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[size_t(m_base + t) * N + row] = float(v) * (ws * s_xsc[t]);
        }
    } else {
        // 1 row/CTA, all 128 threads cooperate on K -> saturates all 170 SMs on small N!
        const int row = int(blockIdx.x);
        if (row >= N) return;
        const int4 *w_row4 = reinterpret_cast<const int4 *>(w_i8 + size_t(row) * K);
        for (int i = tid; i < K16; i += 128) {
            const int4 w4 = __ldg(w_row4 + i);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t >= count) break;
                const int4 x4 = s_x4[size_t(t) * K16 + i];
                acc[t] = __dp4a(w4.x, x4.x, acc[t]);
                acc[t] = __dp4a(w4.y, x4.y, acc[t]);
                acc[t] = __dp4a(w4.z, x4.z, acc[t]);
                acc[t] = __dp4a(w4.w, x4.w, acc[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            int32_t v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) s_part[t][warp] = v;
        }
        __syncthreads();
        if (tid < count) {
            const int32_t total = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
            out[size_t(m_base + tid) * N + row] = float(total) * (w_sc[row] * s_xsc[tid]);
        }
    }
}

// High-occupancy zero-SMEM L1-cached INT8 decode GEMV (M <= 8).
// Uses pre-quantized x_i8[M, K] (only 10-20 KB total -> 100% L1-resident across all 170 SMs).
// RowsPerCta = 4 (128T, 0 SMEM) for N > 1024; RowsPerCta = 1 (128T split-K) for N <= 1024.
template <int Tokens, int RowsPerCta, bool HcActivate = false>
__global__ void __launch_bounds__((RowsPerCta == 0) ? 256 : ((RowsPerCta == 2) ? 64 : 128), (RowsPerCta == 0) ? 4 : 6) dense_int8_decode_v3(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const int8_t *__restrict__ x_i8, const float *__restrict__ x_sc,
        float *__restrict__ out, int M, int N, int K,
        float *__restrict__ hc_inj = nullptr, int hc_rank = 0, int hc_branches = 4) {
    pdl_wait();
    const int m_base = int(blockIdx.y) * Tokens;
    const int count = min(Tokens, M - m_base);
    if (count <= 0) return;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int K16 = K >> 4;
    const int4 *x_base4 = reinterpret_cast<const int4 *>(x_i8 + size_t(m_base) * K);

    if constexpr (RowsPerCta >= 2) {
        const int row = int(blockIdx.x) * RowsPerCta + warp;
        if (row >= N) return;
        const int4 *w_row4 = reinterpret_cast<const int4 *>(w_i8 + size_t(row) * K);
        int32_t acc[Tokens] = {};
        if (count == Tokens) {
            for (int i = lane; i < K16; i += 32) {
                const int4 w4 = __ldg(w_row4 + i);
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const int4 x4 = __ldg(x_base4 + size_t(t) * K16 + i);
                    acc[t] = __dp4a(w4.x, x4.x, acc[t]);
                    acc[t] = __dp4a(w4.y, x4.y, acc[t]);
                    acc[t] = __dp4a(w4.z, x4.z, acc[t]);
                    acc[t] = __dp4a(w4.w, x4.w, acc[t]);
                }
            }
        } else {
            for (int i = lane; i < K16; i += 32) {
                const int4 w4 = __ldg(w_row4 + i);
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (t >= count) break;
                    const int4 x4 = __ldg(x_base4 + size_t(t) * K16 + i);
                    acc[t] = __dp4a(w4.x, x4.x, acc[t]);
                    acc[t] = __dp4a(w4.y, x4.y, acc[t]);
                    acc[t] = __dp4a(w4.z, x4.z, acc[t]);
                    acc[t] = __dp4a(w4.w, x4.w, acc[t]);
                }
            }
        }
        const float ws = w_sc[row];
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            int32_t v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[size_t(m_base + t) * N + row] = float(v) * (ws * x_sc[m_base + t]);
        }
    } else {
        constexpr int NWarps = (RowsPerCta == 0) ? 8 : 4;
        constexpr int NThreads = NWarps * 32;
        const int row = int(blockIdx.x);
        if (row >= N) return;
        __shared__ int32_t s_part[Tokens][NWarps];
        const int4 *w_row4 = reinterpret_cast<const int4 *>(w_i8 + size_t(row) * K);
        int32_t acc[Tokens] = {};
        if (count == Tokens) {
            for (int i = tid; i < K16; i += NThreads) {
                const int4 w4 = __ldg(w_row4 + i);
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const int4 x4 = __ldg(x_base4 + size_t(t) * K16 + i);
                    acc[t] = __dp4a(w4.x, x4.x, acc[t]);
                    acc[t] = __dp4a(w4.y, x4.y, acc[t]);
                    acc[t] = __dp4a(w4.z, x4.z, acc[t]);
                    acc[t] = __dp4a(w4.w, x4.w, acc[t]);
                }
            }
        } else {
            for (int i = tid; i < K16; i += NThreads) {
                const int4 w4 = __ldg(w_row4 + i);
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (t >= count) break;
                    const int4 x4 = __ldg(x_base4 + size_t(t) * K16 + i);
                    acc[t] = __dp4a(w4.x, x4.x, acc[t]);
                    acc[t] = __dp4a(w4.y, x4.y, acc[t]);
                    acc[t] = __dp4a(w4.z, x4.z, acc[t]);
                    acc[t] = __dp4a(w4.w, x4.w, acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            int32_t v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) s_part[t][warp] = v;
        }
        __syncthreads();
        pdl_launch_dependents();
        if (tid < count) {
            int32_t total = 0;
            #pragma unroll
            for (int w = 0; w < NWarps; ++w) total += s_part[tid][w];
            const float val = float(total) * (w_sc[row] * x_sc[m_base + tid]);
            if constexpr (HcActivate) {
                const float v = val * (1.0f / float(hc_branches));
                if (row < hc_rank) {
                    out[size_t(m_base + tid) * hc_rank + row] = v * __frcp_rn(1.0f + __expf(-v));
                } else {
                    hc_inj[size_t(m_base + tid) * hc_branches + (row - hc_rank)] = 2.0f * __frcp_rn(1.0f + __expf(-v));
                }
            } else {
                out[size_t(m_base + tid) * N + row] = val;
            }
        }
    }
}

// ============================================================================


// Small-N INT8 TensorCore GEMM: BM=64, BN=64, BK=64, 128 threads (4 warps), 16 KB SMEM -> 4 CTAs/SM!
// Eliminates wave-quantization and N-padding waste on hc_*_down_inject (N=260, K=8192).
template <bool StoreF16 = false>
__global__ void __launch_bounds__(128, 4) int8_gemm_mma_64x64(
        const int8_t *__restrict__ W, const float *__restrict__ w_sc,
        const int8_t *__restrict__ X, const float *__restrict__ x_sc,
        void *__restrict__ Y, int M, int N, int K) {
    const int col0 = int(blockIdx.x) * 64;
    const int row0 = int(blockIdx.y) * 64;
    if (row0 >= M || col0 >= N) return;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int mw = warp >> 1; // 0..1 (32 rows each = 2 x m16)
    const int nw = warp & 1;  // 0..1 (32 cols each = 4 x n8)

    __shared__ alignas(16) uint4 sA[2][64][4];
    __shared__ alignas(16) uint4 sB[2][64][4];

    auto load_stage = [&](int st, int k0) {
        const int r0 = tid >> 2, c4 = tid & 3; // r0 = 0..31
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 32, sc = int8_swz4(r, c4);
            const int gm = row0 + r, gn = col0 + r;
            uint4 *dA = &sA[st][r][sc], *dB = &sB[st][r][sc];
            if (gm < M) {
                const uint4 *src = reinterpret_cast<const uint4 *>(X + size_t(gm) * K + k0) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dA))), "l"(src) : "memory");
#else
                *dA = *src;
#endif
            } else *dA = make_uint4(0, 0, 0, 0);
            if (gn < N) {
                const uint4 *src = reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dB))), "l"(src) : "memory");
#else
                *dB = *src;
#endif
            } else *dB = make_uint4(0, 0, 0, 0);
        }
    };

    const int n_steps = K >> 6;
    load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif

    int32_t acc[2][4][4] = {};
    const int m0 = mw * 32, n0 = nw * 32;
    const int a_r_sub = lane & 15, a_c_sub = lane >> 4;
    const int b_r_sub = lane & 7, b_c_sub = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            load_stage(nxt, (step + 1) << 6);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k4 = ks * 2;
            uint32_t a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = m0 + mt * 16 + a_r_sub;
                const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(&sA[cur][ar][int8_swz4(ar, k4 + a_c_sub)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[mt][0]), "=r"(a[mt][1]), "=r"(a[mt][2]), "=r"(a[mt][3]) : "r"(ap));
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = n0 + nt * 8 + b_r_sub;
                const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&sB[cur][br][int8_swz4(br, k4 + b_c_sub)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(bp));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(acc[mt][nt][0]), "=r"(acc[mt][nt][1]), "=r"(acc[mt][nt][2]), "=r"(acc[mt][nt][3])
                        : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]),
                          "r"(b0), "r"(b1),
                          "r"(acc[mt][nt][0]), "r"(acc[mt][nt][1]), "r"(acc[mt][nt][2]), "r"(acc[mt][nt][3]));
                }
            }
        }
#endif
        __syncthreads();
    }

    const int gid = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = row0 + m0 + mt * 16 + gid;
        const int r_hi = r_lo + 8;
        const float xs_lo = (r_lo < M) ? x_sc[r_lo] : 0.0f;
        const float xs_hi = (r_hi < M) ? x_sc[r_hi] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = col0 + n0 + nt * 8 + t4 * 2;
            if (c + 1 < N) {
                const float2 ws = *reinterpret_cast<const float2 *>(w_sc + c);
                if constexpr (StoreF16) {
                    auto *Yh = static_cast<__half *>(Y);
                    if (r_lo < M) *reinterpret_cast<__half2 *>(Yh + size_t(r_lo) * N + c) = __floats2half2_rn(float(acc[mt][nt][0]) * xs_lo * ws.x, float(acc[mt][nt][1]) * xs_lo * ws.y);
                    if (r_hi < M) *reinterpret_cast<__half2 *>(Yh + size_t(r_hi) * N + c) = __floats2half2_rn(float(acc[mt][nt][2]) * xs_hi * ws.x, float(acc[mt][nt][3]) * xs_hi * ws.y);
                } else {
                    auto *Yf = static_cast<float *>(Y);
                    if (r_lo < M) *reinterpret_cast<float2 *>(Yf + size_t(r_lo) * N + c) = make_float2(float(acc[mt][nt][0]) * xs_lo * ws.x, float(acc[mt][nt][1]) * xs_lo * ws.y);
                    if (r_hi < M) *reinterpret_cast<float2 *>(Yf + size_t(r_hi) * N + c) = make_float2(float(acc[mt][nt][2]) * xs_hi * ws.x, float(acc[mt][nt][3]) * xs_hi * ws.y);
                }
            } else if (c < N) {
                const float ws0 = w_sc[c];
                if constexpr (StoreF16) {
                    auto *Yh = static_cast<__half *>(Y);
                    if (r_lo < M) Yh[size_t(r_lo) * N + c] = __float2half_rn(float(acc[mt][nt][0]) * xs_lo * ws0);
                    if (r_hi < M) Yh[size_t(r_hi) * N + c] = __float2half_rn(float(acc[mt][nt][2]) * xs_hi * ws0);
                } else {
                    auto *Yf = static_cast<float *>(Y);
                    if (r_lo < M) Yf[size_t(r_lo) * N + c] = float(acc[mt][nt][0]) * xs_lo * ws0;
                    if (r_hi < M) Yf[size_t(r_hi) * N + c] = float(acc[mt][nt][2]) * xs_hi * ws0;
                }
            }
        }
    }
}


// High-occupancy BM=64, BN=128, BK=64 INT8 MMA with FoldTail8 (8 warps: 2x4 = 32 rows x 32 cols per warp).
// Saturates all 170 SMs on RTX 5090 for hc_down_inject (N=260, K=8192: grid=(2, M/64) = 256 CTAs vs 128!).
template <bool StoreF16 = false, bool FoldTail8 = false>
__global__ void __launch_bounds__(256, 3) int8_gemm_mma_64x128(
        const int8_t *__restrict__ W, const float *__restrict__ w_sc,
        const int8_t *__restrict__ X, const float *__restrict__ x_sc,
        void *__restrict__ Y, int M, int N, int K) {
    const int bx = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int col0 = bx * 128;
    const int row0 = by * 64;
    if (row0 >= M || col0 >= N) return;

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int mw = warp >> 2; // 0..1 (32 rows/warp = 2 x m16)
    const int nw = warp & 3;  // 0..3 (32 cols/warp = 4 x n8)
    const bool has_tail = FoldTail8 && (bx == int(gridDim.x) - 1);

    __shared__ alignas(16) uint4 sA[2][64][4];   //  8 KB
    __shared__ alignas(16) uint4 sB[2][128][4];  // 16 KB
    __shared__ alignas(16) uint4 sBt[2][8][4];   //  1 KB

    auto load_stage = [&](int st, int k0) {
        const int r0 = tid >> 2, c4 = tid & 3; // r0 = 0..63
        // A: 64 rows x 4 uint4 = 256 uint4 (1 per thread!)
        {
            const int sc = int8_swz4(r0, c4);
            const int gm = row0 + r0;
            uint4 *dA = &sA[st][r0][sc];
            if (gm < M) {
                const uint4 *src = reinterpret_cast<const uint4 *>(X + size_t(gm) * K + k0) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dA))), "l"(src) : "memory");
#else
                *dA = *src;
#endif
            } else *dA = make_uint4(0, 0, 0, 0);
        }
        // B: 128 rows x 4 uint4 = 512 uint4 (2 per thread!)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 64, sc = int8_swz4(r, c4);
            const int gn = col0 + r;
            uint4 *dB = &sB[st][r][sc];
            if (gn < N) {
                const uint4 *src = reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0) + c4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dB))), "l"(src) : "memory");
#else
                *dB = *src;
#endif
            } else *dB = make_uint4(0, 0, 0, 0);
        }
        if constexpr (FoldTail8) {
            if (has_tail && tid < 32) {
                const int r = tid >> 2, c4t = tid & 3;
                const int gn = col0 + 128 + r;
                uint4 *dBt = &sBt[st][r][int8_swz4(r, c4t)];
                if (gn < N) {
                    const uint4 *src = reinterpret_cast<const uint4 *>(W + size_t(gn) * K + k0) + c4t;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dBt))), "l"(src) : "memory");
#else
                    *dBt = *src;
#endif
                } else *dBt = make_uint4(0, 0, 0, 0);
            }
        }
    };

    const int n_steps = K >> 6;
    load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif

    int32_t acc[2][4][4] = {};
    int32_t acc_t[2][4] = {};
    const int m0 = mw * 32, n0 = nw * 32;
    const int a_r_sub = lane & 15, a_c_sub = lane >> 4;
    const int b_r_sub = lane & 7, b_c_sub = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            load_stage(nxt, (step + 1) << 6);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k4 = ks * 2;
            uint32_t a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int ar = m0 + mt * 16 + a_r_sub;
                const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(&sA[cur][ar][int8_swz4(ar, k4 + a_c_sub)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[mt][0]), "=r"(a[mt][1]), "=r"(a[mt][2]), "=r"(a[mt][3]) : "r"(ap));
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int br = n0 + nt * 8 + b_r_sub;
                const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&sB[cur][br][int8_swz4(br, k4 + b_c_sub)]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(bp));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(acc[mt][nt][0]), "=r"(acc[mt][nt][1]), "=r"(acc[mt][nt][2]), "=r"(acc[mt][nt][3])
                        : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]),
                          "r"(b0), "r"(b1),
                          "r"(acc[mt][nt][0]), "r"(acc[mt][nt][1]), "r"(acc[mt][nt][2]), "r"(acc[mt][nt][3]));
                }
            }
            if constexpr (FoldTail8) {
                if (has_tail && nw == 3) {
                    const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&sBt[cur][b_r_sub][int8_swz4(b_r_sub, k4 + b_c_sub)]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                 : "=r"(b0), "=r"(b1) : "r"(bp));
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(acc_t[mt][0]), "=r"(acc_t[mt][1]), "=r"(acc_t[mt][2]), "=r"(acc_t[mt][3])
                            : "r"(a[mt][0]), "r"(a[mt][1]), "r"(a[mt][2]), "r"(a[mt][3]),
                              "r"(b0), "r"(b1),
                              "r"(acc_t[mt][0]), "r"(acc_t[mt][1]), "r"(acc_t[mt][2]), "r"(acc_t[mt][3]));
                    }
                }
            }
        }
#endif
        __syncthreads();
    }

    const int gid = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int gm0 = row0 + m0 + mt * 16 + gid;
        const int gm1 = gm0 + 8;
        const float xs0 = gm0 < M ? x_sc[gm0] : 0.0f;
        const float xs1 = gm1 < M ? x_sc[gm1] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int gn = col0 + n0 + nt * 8 + t4 * 2;
            if (gn + 1 < N) {
                const float2 ws = *reinterpret_cast<const float2 *>(w_sc + gn);
                if constexpr (StoreF16) {
                    auto *Yh = static_cast<__half *>(Y);
                    if (gm0 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm0) * N + gn) =
                        __floats2half2_rn(float(acc[mt][nt][0]) * (xs0 * ws.x), float(acc[mt][nt][1]) * (xs0 * ws.y));
                    if (gm1 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm1) * N + gn) =
                        __floats2half2_rn(float(acc[mt][nt][2]) * (xs1 * ws.x), float(acc[mt][nt][3]) * (xs1 * ws.y));
                } else {
                    auto *Yf = static_cast<float *>(Y);
                    if (gm0 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm0) * N + gn) =
                        make_float2(float(acc[mt][nt][0]) * (xs0 * ws.x), float(acc[mt][nt][1]) * (xs0 * ws.y));
                    if (gm1 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm1) * N + gn) =
                        make_float2(float(acc[mt][nt][2]) * (xs1 * ws.x), float(acc[mt][nt][3]) * (xs1 * ws.y));
                }
            }
        }
        if constexpr (FoldTail8) {
            if (has_tail && nw == 3) {
                const int gn = col0 + 128 + t4 * 2;
                if (gn + 1 < N) {
                    const float2 ws = *reinterpret_cast<const float2 *>(w_sc + gn);
                    if constexpr (StoreF16) {
                        auto *Yh = static_cast<__half *>(Y);
                        if (gm0 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm0) * N + gn) =
                            __floats2half2_rn(float(acc_t[mt][0]) * (xs0 * ws.x), float(acc_t[mt][1]) * (xs0 * ws.y));
                        if (gm1 < M) *reinterpret_cast<__half2 *>(Yh + size_t(gm1) * N + gn) =
                            __floats2half2_rn(float(acc_t[mt][2]) * (xs1 * ws.x), float(acc_t[mt][3]) * (xs1 * ws.y));
                    } else {
                        auto *Yf = static_cast<float *>(Y);
                        if (gm0 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm0) * N + gn) =
                            make_float2(float(acc_t[mt][0]) * (xs0 * ws.x), float(acc_t[mt][1]) * (xs0 * ws.y));
                        if (gm1 < M) *reinterpret_cast<float2 *>(Yf + size_t(gm1) * N + gn) =
                            make_float2(float(acc_t[mt][2]) * (xs1 * ws.x), float(acc_t[mt][3]) * (xs1 * ws.y));
                    }
                }
            }
        }
    }
}


// Permutation-invariant k64 TensorCore INT8 Decode GEMM (M = 1..8, K % 64 == 0).
// ZERO SMEM for weights/activations! ZERO shuffles! 100% 64B coalesced int4 loads!
template <int SplitK>
__global__ void __launch_bounds__(SplitK == 8 ? 256 : 128, SplitK == 8 ? 4 : 6) dense_int8_decode_tc(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const int8_t *__restrict__ x_i8, const float *__restrict__ x_sc,
        float *__restrict__ out, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    constexpr int NWarps = (SplitK >= 4) ? 1 : (4 / SplitK);
    const int w_tile = (SplitK >= 4) ? 0 : (SplitK == 2 ? (warp >> 1) : warp);
    const int w_k    = (SplitK == 1) ? 0 : (SplitK == 2 ? (warp & 1) : warp);
    const int row0 = int(blockIdx.x) * (16 * NWarps) + w_tile * 16;
    if (row0 >= N) return;

    const int r0 = row0 + gid, r1 = r0 + 8;
    const int K16 = K >> 4;
    const int4 *w0_p = (r0 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r0) * K) : nullptr;
    const int4 *w1_p = (r1 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r1) * K) : nullptr;
    const int k_start = w_k * 4;
    const int k_step  = SplitK * 4;
    // PDL-2: prefetch first constant weight tile before waiting on dynamic activations!
    int4 a0_cur = (k_start < K16 && w0_p) ? __ldg(w0_p + k_start + t4) : make_int4(0, 0, 0, 0);
    int4 a1_cur = (k_start < K16 && w1_p) ? __ldg(w1_p + k_start + t4) : make_int4(0, 0, 0, 0);
    pdl_wait();
    const int4 *x_p  = (gid < M) ? reinterpret_cast<const int4 *>(x_i8 + size_t(gid) * K) : nullptr;
    int4 x_cur = (k_start < K16 && x_p) ? __ldg(x_p + k_start + t4) : make_int4(0, 0, 0, 0);

    int32_t acc[4] = {0, 0, 0, 0};
    for (int k4 = k_start; k4 < K16; k4 += k_step) {
        const int nxt = k4 + k_step;
        int4 a0_nxt = make_int4(0, 0, 0, 0), a1_nxt = make_int4(0, 0, 0, 0), x_nxt = make_int4(0, 0, 0, 0);
        if (nxt < K16) {
            const int nidx = nxt + t4;
            if (w0_p) a0_nxt = __ldg(w0_p + nidx);
            if (w1_p) a1_nxt = __ldg(w1_p + nidx);
            if (x_p)  x_nxt  = __ldg(x_p  + nidx);
        }
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0_cur.x), "r"(a1_cur.x), "r"(a0_cur.y), "r"(a1_cur.y), "r"(x_cur.x), "r"(x_cur.y));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0_cur.z), "r"(a1_cur.z), "r"(a0_cur.w), "r"(a1_cur.w), "r"(x_cur.z), "r"(x_cur.w));
        a0_cur = a0_nxt;
        a1_cur = a1_nxt;
        x_cur  = x_nxt;
    }

    pdl_launch_dependents();
    const int c0 = t4 * 2, c1 = c0 + 1;
    if constexpr (SplitK == 1) {
        const float ws0 = (r0 < N) ? __ldg(w_sc + r0) : 0.0f;
        const float ws1 = (r1 < N) ? __ldg(w_sc + r1) : 0.0f;
        if (c0 < M) {
            const float xs = __ldg(x_sc + c0);
            if (r0 < N) out[size_t(c0) * N + r0] = float(acc[0]) * (ws0 * xs);
            if (r1 < N) out[size_t(c0) * N + r1] = float(acc[2]) * (ws1 * xs);
        }
        if (c1 < M) {
            const float xs = __ldg(x_sc + c1);
            if (r0 < N) out[size_t(c1) * N + r0] = float(acc[1]) * (ws0 * xs);
            if (r1 < N) out[size_t(c1) * N + r1] = float(acc[3]) * (ws1 * xs);
        }
    } else if constexpr (SplitK == 2) {
        __shared__ int32_t s_red2[2][2][16][8];
        s_red2[w_tile][w_k][gid    ][c0] = acc[0];
        s_red2[w_tile][w_k][gid    ][c1] = acc[1];
        s_red2[w_tile][w_k][gid + 8][c0] = acc[2];
        s_red2[w_tile][w_k][gid + 8][c1] = acc[3];
        __syncthreads();
        const int half = tid >> 6; // 0..1 (tile)
        const int ltid = tid & 63;
        const int lc = ltid & 7;
        const int lr0 = ltid >> 3;
        const int base_r = int(blockIdx.x) * 32 + half * 16;
        if (lc < M) {
            const float xs = __ldg(x_sc + lc);
            const int gr0 = base_r + lr0;
            const int gr1 = gr0 + 8;
            if (gr0 < N) out[size_t(lc) * N + gr0] = float(s_red2[half][0][lr0][lc] + s_red2[half][1][lr0][lc]) * (__ldg(w_sc + gr0) * xs);
            if (gr1 < N) out[size_t(lc) * N + gr1] = float(s_red2[half][0][lr0 + 8][lc] + s_red2[half][1][lr0 + 8][lc]) * (__ldg(w_sc + gr1) * xs);
        }
    } else {
        __shared__ int32_t s_red[SplitK][16][8];
        s_red[warp][gid    ][c0] = acc[0];
        s_red[warp][gid    ][c1] = acc[1];
        s_red[warp][gid + 8][c0] = acc[2];
        s_red[warp][gid + 8][c1] = acc[3];
        __syncthreads();
        if (tid < 128) {
            const int lr = tid >> 3, lc = tid & 7, gr = row0 + lr;
            if (lc < M && gr < N) {
                int32_t sum = 0;
#pragma unroll
                for (int sp = 0; sp < SplitK; ++sp) sum += s_red[sp][lr][lc];
                out[size_t(lc) * N + gr] = float(sum) * (__ldg(w_sc + gr) * __ldg(x_sc + lc));
            }
        }
    }
#endif
}

// Per-64-block FP16-scale TensorCore INT8 Decode GEMM (M = 1..8, K % 64 == 0).
// Consumes inline blk64 activations directly from hc_fused (zero separate quantize launch!).
// ZERO split64 shuffles, 100% int4 (LDG.E.128) loads, 1 dequant FMA per 64 elements (REG <= 58)!
template <int SplitK, int NWarps = (SplitK >= 4) ? 1 : (4 / SplitK)>
__global__ void __launch_bounds__(SplitK * NWarps * 32, SplitK == 8 ? 4 : (SplitK * NWarps == 2 ? 12 : 6))
dense_int8_decode_tc_blk64(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const int8_t *__restrict__ x_i8, const __half *__restrict__ x_blk_sc,
        float *__restrict__ out, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int w_tile = (NWarps == 1) ? 0 : (SplitK == 2 ? (warp >> 1) : warp);
    const int w_k    = (SplitK == 1) ? 0 : (NWarps == 1 ? warp : (warp & 1));
    const int row0 = int(blockIdx.x) * (16 * NWarps) + w_tile * 16;
    if (row0 >= N) return;

    const int r0 = row0 + gid, r1 = r0 + 8;
    const int K16 = K >> 4;
    const int n_blk = K >> 6; // 64 elements per block
    const int4 *w0_p = (r0 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r0) * K) : nullptr;
    const int4 *w1_p = (r1 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r1) * K) : nullptr;
    const int k_start = w_k * 4;
    const int k_step  = SplitK * 4;

    // Pre-PDL preload of first constant weight tile (100% int4 LDG.E.128!)
    int4 a0_cur = (k_start < K16 && w0_p) ? __ldg(w0_p + k_start + t4) : make_int4(0, 0, 0, 0);
    int4 a1_cur = (k_start < K16 && w1_p) ? __ldg(w1_p + k_start + t4) : make_int4(0, 0, 0, 0);
    pdl_wait();

    const int4 *x_p = (gid < M) ? reinterpret_cast<const int4 *>(x_i8 + size_t(gid) * K) : nullptr;
    int4 x_cur = (k_start < K16 && x_p) ? __ldg(x_p + k_start + t4) : make_int4(0, 0, 0, 0);

    const int c0 = t4 * 2, c1 = c0 + 1;
    const __half *sc_c0 = (c0 < M) ? (x_blk_sc + size_t(c0) * n_blk) : nullptr;
    const __half *sc_c1 = (c1 < M) ? (x_blk_sc + size_t(c1) * n_blk) : nullptr;
    __half s0_cur = (k_start < K16 && sc_c0) ? __ldg(sc_c0 + (k_start >> 2)) : __float2half(0.0f);
    __half s1_cur = (k_start < K16 && sc_c1) ? __ldg(sc_c1 + (k_start >> 2)) : __float2half(0.0f);

    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k4 = k_start; k4 < K16; k4 += k_step) {
        const int nxt = k4 + k_step;
        int4 a0_nxt = make_int4(0, 0, 0, 0), a1_nxt = make_int4(0, 0, 0, 0), x_nxt = make_int4(0, 0, 0, 0);
        __half s0_nxt = __float2half(0.0f), s1_nxt = __float2half(0.0f);
        if (nxt < K16) {
            const int nidx = nxt + t4;
            if (w0_p) a0_nxt = __ldg(w0_p + nidx);
            if (w1_p) a1_nxt = __ldg(w1_p + nidx);
            if (x_p)  x_nxt  = __ldg(x_p  + nidx);
            const int nblk = nxt >> 2;
            if (sc_c0) s0_nxt = __ldg(sc_c0 + nblk);
            if (sc_c1) s1_nxt = __ldg(sc_c1 + nblk);
        }
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0_cur.x), "r"(a1_cur.x), "r"(a0_cur.y), "r"(a1_cur.y), "r"(x_cur.x), "r"(x_cur.y), "r"(0));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0_cur.z), "r"(a1_cur.z), "r"(a0_cur.w), "r"(a1_cur.w), "r"(x_cur.z), "r"(x_cur.w));

        const float f0 = __half2float(s0_cur);
        const float f1 = __half2float(s1_cur);
        facc[0] = fmaf(float(d0), f0, facc[0]);
        facc[1] = fmaf(float(d1), f1, facc[1]);
        facc[2] = fmaf(float(d2), f0, facc[2]);
        facc[3] = fmaf(float(d3), f1, facc[3]);

        a0_cur = a0_nxt;
        a1_cur = a1_nxt;
        x_cur  = x_nxt;
        s0_cur = s0_nxt;
        s1_cur = s1_nxt;
    }

    pdl_launch_dependents();
    if constexpr (SplitK == 1) {
        const float ws0 = (r0 < N) ? __ldg(w_sc + r0) : 0.0f;
        const float ws1 = (r1 < N) ? __ldg(w_sc + r1) : 0.0f;
        if (c0 < M) {
            if (r0 < N) out[size_t(c0) * N + r0] = facc[0] * ws0;
            if (r1 < N) out[size_t(c0) * N + r1] = facc[2] * ws1;
        }
        if (c1 < M) {
            if (r0 < N) out[size_t(c1) * N + r0] = facc[1] * ws0;
            if (r1 < N) out[size_t(c1) * N + r1] = facc[3] * ws1;
        }
    } else if constexpr (SplitK == 2 && NWarps == 2) {
        __shared__ float s_red2[2][2][16][8];
        s_red2[w_tile][w_k][gid    ][c0] = facc[0];
        s_red2[w_tile][w_k][gid    ][c1] = facc[1];
        s_red2[w_tile][w_k][gid + 8][c0] = facc[2];
        s_red2[w_tile][w_k][gid + 8][c1] = facc[3];
        __syncthreads();
        const int half = tid >> 6;
        const int ltid = tid & 63;
        const int lc = ltid & 7;
        const int lr0 = ltid >> 3;
        const int base_r = int(blockIdx.x) * 32 + half * 16;
        if (lc < M) {
            const int gr0 = base_r + lr0;
            const int gr1 = gr0 + 8;
            if (gr0 < N) out[size_t(lc) * N + gr0] = (s_red2[half][0][lr0][lc] + s_red2[half][1][lr0][lc]) * __ldg(w_sc + gr0);
            if (gr1 < N) out[size_t(lc) * N + gr1] = (s_red2[half][0][lr0 + 8][lc] + s_red2[half][1][lr0 + 8][lc]) * __ldg(w_sc + gr1);
        }
    } else if constexpr (SplitK == 2 && NWarps == 1) {
        __shared__ float s_red1[2][16][8];
        s_red1[warp][gid    ][c0] = facc[0];
        s_red1[warp][gid    ][c1] = facc[1];
        s_red1[warp][gid + 8][c0] = facc[2];
        s_red1[warp][gid + 8][c1] = facc[3];
        __syncthreads();
        const int lc = tid & 7;
        const int lr0 = tid >> 3;
        if (lc < M) {
            const int gr0 = row0 + lr0;
            const int gr1 = gr0 + 8;
            if (gr0 < N) out[size_t(lc) * N + gr0] = (s_red1[0][lr0][lc] + s_red1[1][lr0][lc]) * __ldg(w_sc + gr0);
            if (gr1 < N) out[size_t(lc) * N + gr1] = (s_red1[0][lr0 + 8][lc] + s_red1[1][lr0 + 8][lc]) * __ldg(w_sc + gr1);
        }
    } else {
        __shared__ float s_red[SplitK][16][8];
        s_red[warp][gid    ][c0] = facc[0];
        s_red[warp][gid    ][c1] = facc[1];
        s_red[warp][gid + 8][c0] = facc[2];
        s_red[warp][gid + 8][c1] = facc[3];
        __syncthreads();
        if (tid < 128) {
            const int lr = tid >> 3, lc = tid & 7, gr = row0 + lr;
            if (lc < M && gr < N) {
                float sum = 0.0f;
#pragma unroll
                for (int sp = 0; sp < SplitK; ++sp) sum += s_red[sp][lr][lc];
                out[size_t(lc) * N + gr] = sum * __ldg(w_sc + gr);
            }
        }
    }
#endif
}

// Fused F32->INT8 + Permutation-Invariant k64 TensorCore INT8 Decode GEMM (M = 1..8, M * K <= 8192).
// Eliminates separate int8_quantize_rows_small_kernel launch completely!
// Single-pass SwiGLU + per-row symmetric INT8 quantization for small decode batches (M <= 8, K <= 2048).
__global__ void int8_swiglu_quantize_rows_small_kernel(const float *__restrict__ gu,
                                                       int8_t *__restrict__ dst_i8,
                                                       float *__restrict__ dst_sc,
                                                       int M, int K,
                                                       const int *__restrict__ active_rows = nullptr) {
    pdl_wait();
    const int row = int(blockIdx.x);
    if (row >= M) return;
    const int live = active_rows ? min(M, max(1, *active_rows)) : M;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int K4 = K >> 2;
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * K);
    if (row >= live) {
        if (tid == 0) dst_sc[row] = 0.0f;
        for (int i = tid; i < K4; i += 256) out_u32[i] = 0u;
        pdl_launch_dependents();
        return;
    }
    const float4 *g4 = reinterpret_cast<const float4 *>(gu + size_t(row) * (2 * K));
    const float4 *u4 = g4 + K4;
    __shared__ float s_wmax[8];
    if (K4 <= 2048) {
        float4 reg[8];
        int cnt = 0;
        float lmax = 0.0f;
        for (int i = tid; i < K4; i += 256) {
            const float4 g = __ldg(g4 + i);
            const float4 u = __ldg(u4 + i);
            const float4 v = make_float4(
                (g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x,
                (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y,
                (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z,
                (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w);
            reg[cnt++] = v;
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        if (lane == 0) s_wmax[warp] = lmax;
        __syncthreads();
        float rmax = (tid < 8) ? s_wmax[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        if (tid == 0) {
            s_wmax[0] = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            dst_sc[row] = rmax > 0.0f ? (rmax * (1.0f / 127.0f)) : 1.0f;
        }
        __syncthreads();
        const float inv = s_wmax[0];
        int c = 0;
        for (int i = tid; i < K4; i += 256) {
            const float4 v = reg[c++];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv)))));
            out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else {
        float lmax = 0.0f;
        for (int i = tid; i < K4; i += 256) {
            const float4 g = __ldg(g4 + i);
            const float4 u = __ldg(u4 + i);
            const float4 v = make_float4(
                (g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x,
                (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y,
                (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z,
                (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w);
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
        if (lane == 0) s_wmax[warp] = lmax;
        __syncthreads();
        float rmax = (tid < 8) ? s_wmax[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        if (tid == 0) {
            s_wmax[0] = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            dst_sc[row] = rmax > 0.0f ? (rmax * (1.0f / 127.0f)) : 1.0f;
        }
        __syncthreads();
        const float inv = s_wmax[0];
        for (int i = tid; i < K4; i += 256) {
            const float4 g = __ldg(g4 + i);
            const float4 u = __ldg(u4 + i);
            const float4 v = make_float4(
                (g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x,
                (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y,
                (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z,
                (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w);
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv)))));
            out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    pdl_launch_dependents();
}

// High-parallelism 1-row-per-CTA INT8 weight x FP32 activation decode kernel for small N (e.g. GDN ba_proj N=64, K=2048).
// Launches N CTAs x 256 threads, preloads weights BEFORE pdl_wait(), zero input quantization error, ~1.5 us!
__global__ void __launch_bounds__(256, 4) dense_int8_decode_small_n_f32in_kernel(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const float *__restrict__ x_f32,
        float *__restrict__ out, int M, int N, int K,
        const int *__restrict__ active_rows = nullptr) {
    const int row = int(blockIdx.x);
    if (row >= N) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4   = K >> 2;
    const int n_it = (K4 + 255) >> 8;

    // Preload this row's INT8 weights + scale BEFORE pdl_wait()!
    const char4 *w4 = reinterpret_cast<const char4 *>(w_i8 + size_t(row) * K);
    const float wscale = __ldg(w_sc + row);
    float4 wf[4]; // supports up to K = 4096 (n_it <= 4)
    if (n_it <= 4) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int c4 = tid + it * 256;
            if (c4 < K4) {
                const char4 q = __ldg(w4 + c4);
                wf[it] = make_float4(float(q.x), float(q.y), float(q.z), float(q.w));
            }
        }
    }

    pdl_wait();
    const int live = active_rows ? min(M, max(1, *active_rows)) : M;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (n_it <= 4) {
        for (int t = 0; t < live; ++t) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_f32 + size_t(t) * K);
            float s = 0.0f;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int c4 = tid + it * 256;
                if (c4 < K4) {
                    const float4 xv = __ldg(x4 + c4);
                    const float4 wv = wf[it];
                    s = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, s))));
                }
            }
            acc[t] = s;
        }
    } else {
        for (int c4 = tid; c4 < K4; c4 += 256) {
            const char4 q = __ldg(w4 + c4);
            const float w0 = float(q.x), w1 = float(q.y), w2 = float(q.z), w3 = float(q.w);
            for (int t = 0; t < live; ++t) {
                const float4 xv = __ldg(reinterpret_cast<const float4 *>(x_f32 + size_t(t) * K) + c4);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    }

    __shared__ float s_red[8][8]; // [token][warp]
    for (int t = 0; t < live; ++t) {
        float s = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0) s_red[t][warp] = s;
    }
    __syncthreads();
    pdl_launch_dependents();
    if (tid < live) {
        const float tot = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3]
                        + s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7];
        out[size_t(tid) * N + row] = tot * wscale;
    } else if (tid < M) {
        out[size_t(tid) * N + row] = 0.0f;
    }
}

template <int SplitK, bool SwiGLUIn = false>
__global__ void __launch_bounds__(128, 6) dense_int8_decode_tc_f32in(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const float *__restrict__ x_f32,
        float *__restrict__ out, int M, int N, int K,
        const int *__restrict__ active_rows = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;

    extern __shared__ uint8_t smem_raw[];
    int8_t *s_xi8 = reinterpret_cast<int8_t *>(smem_raw);
    __shared__ float s_xsc[8];
    __shared__ float s_rmax[8][4];

    pdl_wait();
    const int live = active_rows ? min(M, max(1, *active_rows)) : M;
    const int K4 = K >> 2;
    auto load_v4 = [&](int t, int i) -> float4 {
        if constexpr (SwiGLUIn) {
            const float4 *g_src = reinterpret_cast<const float4 *>(x_f32 + size_t(t) * (2 * K));
            const float4 g = __ldg(g_src + i);
            const float4 u = __ldg(g_src + K4 + i);
            return make_float4((g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x,
                               (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y,
                               (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z,
                               (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w);
        } else {
            return __ldg(reinterpret_cast<const float4 *>(x_f32 + size_t(t) * K) + i);
        }
    };
    if (live >= 4) {
        for (int t = warp; t < live; t += 4) {
            float rmax = 0.0f;
            for (int i = lane; i < K4; i += 32) {
                const float4 v = load_v4(t, i);
                rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            const float sc = rmax > 0.0f ? (rmax * (1.0f / 127.0f)) : 1.0f;
            const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            if (lane == 0) s_xsc[t] = sc;
            uint32_t *dst = reinterpret_cast<uint32_t *>(s_xi8 + size_t(t) * K);
            for (int i = lane; i < K4; i += 32) {
                const float4 v = load_v4(t, i);
                const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv)))));
                const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv)))));
                const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv)))));
                const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv)))));
                dst[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
        __syncthreads();
    } else {
        for (int t = 0; t < live; ++t) {
            float rmax = 0.0f;
            for (int i = tid; i < K4; i += 128) {
                const float4 v = load_v4(t, i);
                rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
            if (lane == 0) s_rmax[t][warp] = rmax;
        }
        __syncthreads();
        if (tid < live) {
            float m = fmaxf(fmaxf(s_rmax[tid][0], s_rmax[tid][1]), fmaxf(s_rmax[tid][2], s_rmax[tid][3]));
            s_xsc[tid] = m > 0.0f ? (m * (1.0f / 127.0f)) : 1.0f;
            s_rmax[tid][0] = m > 0.0f ? (127.0f / m) : 0.0f;
        }
        __syncthreads();
        for (int t = 0; t < live; ++t) {
            const float inv = s_rmax[t][0];
            uint32_t *dst = reinterpret_cast<uint32_t *>(s_xi8 + size_t(t) * K);
            for (int i = tid; i < K4; i += 128) {
                const float4 v = load_v4(t, i);
                const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv)))));
                const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv)))));
                const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv)))));
                const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv)))));
                dst[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
        __syncthreads();
    }

    constexpr int NWarps = 4 / SplitK;
    const int w_tile = (SplitK == 4) ? 0 : (SplitK == 2 ? (warp >> 1) : warp);
    const int w_k    = (SplitK == 1) ? 0 : (SplitK == 2 ? (warp & 1) : warp);
    const int row0 = int(blockIdx.x) * (16 * NWarps) + w_tile * 16;
    if (row0 >= N) return;
    const int r0 = row0 + gid, r1 = r0 + 8;
    const int K16 = K >> 4;
    const int4 *w0_p = (r0 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r0) * K) : nullptr;
    const int4 *w1_p = (r1 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r1) * K) : nullptr;
    const int4 *x_p  = (gid < live) ? reinterpret_cast<const int4 *>(s_xi8 + size_t(gid) * K) : nullptr;

    int32_t acc[4] = {0, 0, 0, 0};
    const int k_start = w_k * 4;
    const int k_step  = SplitK * 4;
    for (int k4 = k_start; k4 < K16; k4 += k_step) {
        const int idx = k4 + t4;
        const int4 a0v = w0_p ? __ldg(w0_p + idx) : make_int4(0, 0, 0, 0);
        const int4 a1v = w1_p ? __ldg(w1_p + idx) : make_int4(0, 0, 0, 0);
        const int4 xv  = x_p  ? x_p[idx]          : make_int4(0, 0, 0, 0);
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0v.x), "r"(a1v.x), "r"(a0v.y), "r"(a1v.y), "r"(xv.x), "r"(xv.y));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0v.z), "r"(a1v.z), "r"(a0v.w), "r"(a1v.w), "r"(xv.z), "r"(xv.w));
    }

    pdl_launch_dependents();
    const int c0 = t4 * 2, c1 = c0 + 1;
    if constexpr (SplitK == 1) {
        const float ws0 = (r0 < N) ? __ldg(w_sc + r0) : 0.0f;
        const float ws1 = (r1 < N) ? __ldg(w_sc + r1) : 0.0f;
        if (c0 < live) {
            const float xs = s_xsc[c0];
            if (r0 < N) out[size_t(c0) * N + r0] = float(acc[0]) * (ws0 * xs);
            if (r1 < N) out[size_t(c0) * N + r1] = float(acc[2]) * (ws1 * xs);
        }
        if (c1 < live) {
            const float xs = s_xsc[c1];
            if (r0 < N) out[size_t(c1) * N + r0] = float(acc[1]) * (ws0 * xs);
            if (r1 < N) out[size_t(c1) * N + r1] = float(acc[3]) * (ws1 * xs);
        }
    } else if constexpr (SplitK == 2) {
        __shared__ int32_t s_red2[2][2][16][8];
        s_red2[w_tile][w_k][gid    ][c0] = acc[0];
        s_red2[w_tile][w_k][gid    ][c1] = acc[1];
        s_red2[w_tile][w_k][gid + 8][c0] = acc[2];
        s_red2[w_tile][w_k][gid + 8][c1] = acc[3];
        __syncthreads();
        const int half = tid >> 6;
        const int ltid = tid & 63;
        const int lc = ltid & 7;
        const int lr0 = ltid >> 3;
        const int base_r = int(blockIdx.x) * 32 + half * 16;
        if (lc < live) {
            const float xs = s_xsc[lc];
            const int gr0 = base_r + lr0;
            const int gr1 = gr0 + 8;
            if (gr0 < N) out[size_t(lc) * N + gr0] = float(s_red2[half][0][lr0][lc] + s_red2[half][1][lr0][lc]) * (__ldg(w_sc + gr0) * xs);
            if (gr1 < N) out[size_t(lc) * N + gr1] = float(s_red2[half][0][lr0 + 8][lc] + s_red2[half][1][lr0 + 8][lc]) * (__ldg(w_sc + gr1) * xs);
        }
    } else {
        __shared__ int32_t s_red[SplitK][16][8];
        s_red[warp][gid    ][c0] = acc[0];
        s_red[warp][gid    ][c1] = acc[1];
        s_red[warp][gid + 8][c0] = acc[2];
        s_red[warp][gid + 8][c1] = acc[3];
        __syncthreads();
        const int lr = tid >> 3, lc = tid & 7, gr = row0 + lr;
        if (lc < live && gr < N) {
            int32_t sum = s_red[0][lr][lc] + s_red[1][lr][lc] + s_red[2][lr][lc] + s_red[3][lr][lc];
            out[size_t(lc) * N + gr] = float(sum) * (__ldg(w_sc + gr) * s_xsc[lc]);
        }
    }
#endif
}

// Deterministic TensorCore INT8 HC-down + inject activation kernel (M = 1..8, K % 64 == 0).
// Grid = ((N + 15)/16, GridK). Uses exact int32_t atomicAdd + last-block counter (100% bit-exact, zero extra nodes).
template <int GridK>
__global__ void __launch_bounds__(128, 6) dense_int8_hc_down_tc_kernel(
        const int8_t *__restrict__ w_i8, const float *__restrict__ w_sc,
        const int8_t *__restrict__ x_i8, const float *__restrict__ x_sc,
        float *__restrict__ lo_out, float *__restrict__ inj_out,
        int32_t *__restrict__ partials, int32_t *__restrict__ done_cnt,
        int M, int N, int K, int rank, int branches) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tile = int(blockIdx.x);
    const int gk   = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;
    const int row0 = tile * 16;
    if (row0 >= N) return;

    const int r0 = row0 + gid, r1 = r0 + 8;
    const int K16 = K >> 4;
    const int4 *w0_p = (r0 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r0) * K) : nullptr;
    const int4 *w1_p = (r1 < N) ? reinterpret_cast<const int4 *>(w_i8 + size_t(r1) * K) : nullptr;
    constexpr int TotalK = GridK * 4;
    const int k_start = (gk * 4 + warp) * 4;
    const int k_step  = TotalK * 4;
    pdl_wait();
    const int4 *x_p  = (gid < M) ? reinterpret_cast<const int4 *>(x_i8 + size_t(gid) * K) : nullptr;

    int32_t acc[4] = {0, 0, 0, 0};
    for (int k4 = k_start; k4 < K16; k4 += k_step) {
        const int idx = k4 + t4;
        const int4 a0v = w0_p ? __ldg(w0_p + idx) : make_int4(0, 0, 0, 0);
        const int4 a1v = w1_p ? __ldg(w1_p + idx) : make_int4(0, 0, 0, 0);
        const int4 xv  = x_p  ? __ldg(x_p  + idx) : make_int4(0, 0, 0, 0);
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0v.x), "r"(a1v.x), "r"(a0v.y), "r"(a1v.y), "r"(xv.x), "r"(xv.y));
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
            : "r"(a0v.z), "r"(a1v.z), "r"(a0v.w), "r"(a1v.w), "r"(xv.z), "r"(xv.w));
    }

    __shared__ int32_t s_red[4][16][8];
    const int c0 = t4 * 2, c1 = c0 + 1;
    s_red[warp][gid    ][c0] = acc[0];
    s_red[warp][gid    ][c1] = acc[1];
    s_red[warp][gid + 8][c0] = acc[2];
    s_red[warp][gid + 8][c1] = acc[3];
    __syncthreads();

    const int lr = tid >> 3, lc = tid & 7, gr = row0 + lr;
    int32_t *tile_part = partials + tile * 128;
    if (lc < M && gr < N) {
        const int32_t bsum = s_red[0][lr][lc] + s_red[1][lr][lc] + s_red[2][lr][lc] + s_red[3][lr][lc];
        atomicAdd(tile_part + tid, bsum);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        s_last = (atomicAdd(done_cnt + tile, 1) == GridK - 1) ? 1 : 0;
    }
    __syncthreads();
    pdl_launch_dependents();
    if (s_last) {
        if (tid == 0) done_cnt[tile] = 0;
        if (lc < M && gr < N) {
            const int32_t tot = tile_part[tid];
            tile_part[tid] = 0;
            const float val = float(tot) * (__ldg(w_sc + gr) * __ldg(x_sc + lc));
            const float v = val * (1.0f / float(branches));
            if (gr < rank) {
                lo_out[size_t(lc) * rank + gr] = v * __frcp_rn(1.0f + __expf(-v));
            } else {
                inj_out[size_t(lc) * branches + (gr - rank)] = 2.0f * __frcp_rn(1.0f + __expf(-v));
            }
        }
    }
#endif
}

// Fast planar INT8 [N, K] -> FP16 [N, K] dequant for hc_prefill_mix_fp16
__global__ void dequant_row_int8_to_f16_kernel(const int8_t *__restrict__ w_i8,
                                               const float *__restrict__ w_sc,
                                               __half *__restrict__ dst_f16,
                                               int N, int K) {
    const int idx = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    const int K4 = K >> 2;
    const int total4 = N * K4;
    if (idx >= total4) return;
    const int row = idx / K4;
    const float sc = __ldg(w_sc + row);
    const int32_t w4 = reinterpret_cast<const int32_t *>(w_i8)[idx];
    const __half2 h0 = __floats2half2_rn(float(int8_t(w4)) * sc, float(int8_t(w4 >> 8)) * sc);
    const __half2 h1 = __floats2half2_rn(float(int8_t(w4 >> 16)) * sc, float(int8_t(w4 >> 24)) * sc);
    reinterpret_cast<uint2 *>(dst_f16)[idx] = make_uint2(
        *reinterpret_cast<const unsigned *>(&h0),
        *reinterpret_cast<const unsigned *>(&h1));
}

__global__ void f32_to_bf16_vec4_kernel(const float *__restrict__ src,
                                        __nv_bfloat16 *__restrict__ dst,
                                        size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<uint2 *>(dst)[i] = make_uint2(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1));
}

__global__ void f16_to_bf16_vec4_kernel(const __half *__restrict__ src,
                                        __nv_bfloat16 *__restrict__ dst,
                                        size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 u = reinterpret_cast<const uint2 *>(src)[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
    reinterpret_cast<uint2 *>(dst)[i] = make_uint2(
        *reinterpret_cast<const uint32_t *>(&b0),
        *reinterpret_cast<const uint32_t *>(&b1));
}

__global__ void bf16_to_f16_vec4_kernel(const __nv_bfloat16 *__restrict__ src,
                                        __half *__restrict__ dst,
                                        size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 u = reinterpret_cast<const uint2 *>(src)[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
    const __half2 h1 = __floats2half2_rn(f1.x, f1.y);
    reinterpret_cast<uint2 *>(dst)[i] = make_uint2(
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1));
}

// V3 BF16 Decode GEMV: 1 row/CTA (128 threads, N<=1024) or 2 rows/CTA (64 threads, N>1024)
// Uses 16-byte uint4 weight loads + SMEM float2/bf162 x cache -> 92% GDDR7 bandwidth on 170 SMs!
template <int Tokens, int RowsPerCta>
__global__ void __launch_bounds__(RowsPerCta == 2 ? 64 : 128, 6) bf16_rows_mv_v3(
        const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x,
        float *__restrict__ out, int M, int N, int K, int x_stride) {

    const int m_base = int(blockIdx.y) * Tokens;
    const int count = min(Tokens, M - m_base);
    if (count <= 0) return;

    constexpr int Threads = (RowsPerCta == 2) ? 64 : 128;
    constexpr int kTileElems = 2048;
    extern __shared__ __nv_bfloat162 s_xb2[];
    __shared__ float s_part[Tokens][4];

    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row = (RowsPerCta == 2) ? (int(blockIdx.x) * 2 + warp) : int(blockIdx.x);

    const uint4 *w_row4 = (row < N) ? reinterpret_cast<const uint4 *>(w + size_t(row) * K) : nullptr;
    float sum[Tokens] = {};

    for (int k0 = 0; k0 < K; k0 += kTileElems) {
        const int ke = min(kTileElems, K - k0);
        const int ke2 = ke >> 1, ke8 = ke >> 3, k0_8 = k0 >> 3;

        for (int t = 0; t < count; ++t) {
            const float2 *src2 = reinterpret_cast<const float2 *>(x + size_t(m_base + t) * x_stride + k0);
            __nv_bfloat162 *dst2 = s_xb2 + size_t(t) * ke2;
            for (int i = tid; i < ke2; i += Threads) {
                const float2 v = __ldg(src2 + i);
                dst2[i] = __floats2bfloat162_rn(v.x, v.y);
            }
        }
        __syncthreads();

        if (row < N) {
            const int step = (RowsPerCta == 2) ? 32 : 128;
            const int start = (RowsPerCta == 2) ? lane : tid;
            for (int i = start; i < ke8; i += step) {
                const uint4 w4 = __ldg(w_row4 + k0_8 + i);
                const __nv_bfloat162 wb0 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.x);
                const __nv_bfloat162 wb1 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.y);
                const __nv_bfloat162 wb2 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.z);
                const __nv_bfloat162 wb3 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.w);
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (t >= count) break;
                    const uint4 x4 = reinterpret_cast<const uint4 *>(s_xb2 + size_t(t) * ke2)[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    __nv_bfloat162 a = __hmul2(wb0, *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                    a = __hfma2(wb1, *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
                    a = __hfma2(wb2, *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
                    a = __hfma2(wb3, *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
                    const float2 af = __bfloat1622float2(a);
                    sum[t] += af.x + af.y;
#else
                    const float2 wf0 = __bfloat1622float2(wb0), wf1 = __bfloat1622float2(wb1);
                    const float2 wf2 = __bfloat1622float2(wb2), wf3 = __bfloat1622float2(wb3);
                    const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                    const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
                    const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
                    const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
                    sum[t] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                             fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                             fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                             fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, sum[t]))))))));
#endif
                }
            }
        }
        __syncthreads();
    }

    if (row >= N) return;
    if constexpr (RowsPerCta == 2) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            float v = sum[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[size_t(m_base + t) * N + row] = v;
        }
    } else {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            float v = sum[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) s_part[t][warp] = v;
        }
        __syncthreads();
        if (tid < count) {
            out[size_t(m_base + tid) * N + row] = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        }
    }
}


// High-occupancy zero-SMEM L1-cached BF16 decode GEMV (M <= 8) taking pre-casted x_bf16.
template <int Tokens, int RowsPerCta>
__global__ void __launch_bounds__((RowsPerCta == 2) ? 64 : 128, 6) bf16_decode_v4(
        const __nv_bfloat16 *__restrict__ w, const __nv_bfloat16 *__restrict__ x_bf16,
        float *__restrict__ out, int M, int N, int K) {
    const int m_base = int(blockIdx.y) * Tokens;
    const int count = min(Tokens, M - m_base);
    if (count <= 0) return;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int K8 = K >> 3;
    const uint4 *x_base4 = reinterpret_cast<const uint4 *>(x_bf16 + size_t(m_base) * K);

    if constexpr (RowsPerCta >= 2) {
        const int row = int(blockIdx.x) * RowsPerCta + warp;
        if (row >= N) return;
        const uint4 *w_row4 = reinterpret_cast<const uint4 *>(w + size_t(row) * K);
        float sum[Tokens] = {};
        for (int i = lane; i < K8; i += 32) {
            const uint4 w4 = __ldg(w_row4 + i);
            const __nv_bfloat162 wb0 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.x);
            const __nv_bfloat162 wb1 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.y);
            const __nv_bfloat162 wb2 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.z);
            const __nv_bfloat162 wb3 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.w);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t >= count) break;
                const uint4 x4 = __ldg(x_base4 + size_t(t) * K8 + i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                __nv_bfloat162 a = __hmul2(wb0, *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                a = __hfma2(wb1, *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
                a = __hfma2(wb2, *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
                a = __hfma2(wb3, *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
                const float2 af = __bfloat1622float2(a);
                sum[t] += af.x + af.y;
#else
                const float2 wf0 = __bfloat1622float2(wb0), wf1 = __bfloat1622float2(wb1);
                const float2 wf2 = __bfloat1622float2(wb2), wf3 = __bfloat1622float2(wb3);
                const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
                const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
                const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
                sum[t] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y
                        + wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
#endif
            }
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            float v = sum[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) out[size_t(m_base + t) * N + row] = v;
        }
    } else {
        const int row = int(blockIdx.x);
        if (row >= N) return;
        __shared__ float s_part[Tokens][4];
        const uint4 *w_row4 = reinterpret_cast<const uint4 *>(w + size_t(row) * K);
        float sum[Tokens] = {};
        for (int i = tid; i < K8; i += 128) {
            const uint4 w4 = __ldg(w_row4 + i);
            const __nv_bfloat162 wb0 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.x);
            const __nv_bfloat162 wb1 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.y);
            const __nv_bfloat162 wb2 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.z);
            const __nv_bfloat162 wb3 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.w);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t >= count) break;
                const uint4 x4 = __ldg(x_base4 + size_t(t) * K8 + i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                __nv_bfloat162 a = __hmul2(wb0, *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                a = __hfma2(wb1, *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
                a = __hfma2(wb2, *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
                a = __hfma2(wb3, *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
                const float2 af = __bfloat1622float2(a);
                sum[t] += af.x + af.y;
#else
                const float2 wf0 = __bfloat1622float2(wb0), wf1 = __bfloat1622float2(wb1);
                const float2 wf2 = __bfloat1622float2(wb2), wf3 = __bfloat1622float2(wb3);
                const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
                const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
                const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
                sum[t] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y
                        + wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
#endif
            }
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            float v = sum[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) s_part[t][warp] = v;
        }
        __syncthreads();
        if (tid < count) {
            out[size_t(m_base + tid) * N + row] = s_part[tid][0] + s_part[tid][1] + s_part[tid][2] + s_part[tid][3];
        }
    }
}

// Fused BF16 HC up-proj + sigmoid + 4-branch weighted mix for Stage 1 Decode (M <= 8).
template <int Tokens>
__global__ void __launch_bounds__(128, 6) mix_hc_rows_bf16(
        const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x,
        const float *__restrict__ normalized, float *__restrict__ out,
        int hidden, int rank) {
    const int tid = int(threadIdx.x);
    const int first = int(blockIdx.x) * 4;
    const int b = tid >> 5;            // 0..3 (branch)
    const int f = (tid >> 3) & 3;      // 0..3 (feature within tile)
    const int lane = tid & 7;          // 0..7 (subwarp along rank)
    const int col = first + f;
    const int K8 = rank >> 3;          // 32 for rank=256, 40 for rank=320

    __shared__ __nv_bfloat16 s_x[Tokens][320];
    const int r2 = rank >> 1;
    for (int t = 0; t < Tokens; ++t) {
        const float2 *src2 = reinterpret_cast<const float2 *>(x + size_t(t) * rank);
        __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(s_x[t]);
        for (int i = tid; i < r2; i += 128) {
            const float2 v = __ldg(src2 + i);
            dst2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
    }
    __syncthreads();

    __shared__ float gate[Tokens][4][4];
    const uint4 *w_row4 = reinterpret_cast<const uint4 *>(w + (size_t(b) * hidden + col) * rank);
    float acc[Tokens] = {};
    for (int i = lane; i < K8; i += 8) {
        const uint4 w4 = __ldg(w_row4 + i);
        const __nv_bfloat162 wb0 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.x);
        const __nv_bfloat162 wb1 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.y);
        const __nv_bfloat162 wb2 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.z);
        const __nv_bfloat162 wb3 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.w);
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint4 x4 = reinterpret_cast<const uint4 *>(s_x[t])[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __nv_bfloat162 a = __hmul2(wb0, *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
            a = __hfma2(wb1, *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
            a = __hfma2(wb2, *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
            a = __hfma2(wb3, *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
            const float2 af = __bfloat1622float2(a);
            acc[t] += af.x + af.y;
#else
            const float2 wf0 = __bfloat1622float2(wb0), wf1 = __bfloat1622float2(wb1);
            const float2 wf2 = __bfloat1622float2(wb2), wf3 = __bfloat1622float2(wb3);
            const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
            const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
            const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
            const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
            acc[t] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y
                    + wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
#endif
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) gate[t][b][f] = __frcp_rn(1.f + __expf(-v));
    }
    __syncthreads();
    if (tid < 4 * Tokens) {
        const int t = tid >> 2;
        const int ff = tid & 3;
        const int c_out = first + ff;
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            sum = fmaf(normalized[(size_t(t) * 4 + j) * hidden + c_out], gate[t][j][ff], sum);
        out[size_t(t) * hidden + c_out] = 0.25f * sum;
    }
}


// ============================================================================
// In-VRAM 4-bit Symmetric Group-32 (INT4G32) Marlin-Packed Draft Linear Kernels
// Used EXCLUSIVELY for speculative draft models (DFlash2), NEVER target weights.
// Layout inside existing Q8_0 VRAM buffer (0.5625 B/w vs 1.0625 B/w -> 0 extra VRAM):
//   [0 .. align256(N * K / 2)):     uint32_t q4[N][K / 8] (Marlin interleaved nibbles, bias +8)
//   [align256(N * K / 2) .. end):   __half   sc[N][K / 32]
// ============================================================================
static inline size_t draft_i4_q4_bytes(int N, int K) {
    return (size_t(N) * size_t(K >> 1) + 255u) & ~size_t(255u);
}
static inline size_t draft_i4_weight_bytes(int N, int K) {
    return draft_i4_q4_bytes(N, K) + size_t(N) * size_t(K >> 5) * sizeof(__half);
}

__global__ void repack_q8_0_to_draft_i4g32_kernel(
        const block_q8_0 *__restrict__ src,
        uint32_t *__restrict__ dst_q4,
        __half *__restrict__ dst_sc,
        int N, int K) {
    const int groups_per_row = K >> 5;
    const int total_groups = N * groups_per_row;
    const int gid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (gid >= total_groups) return;

    const block_q8_0 blk = src[gid];
    const float d_q8 = __half2float(blk.d);
    int qmax = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int a = abs(int(blk.qs[j]));
        if (a > qmax) qmax = a;
    }
    const float amax = d_q8 * float(qmax);
    const __half sc_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float sc_eff = __half2float(sc_h);
    const float inv_s = (sc_eff > 0.0f) ? (d_q8 / sc_eff) : 0.0f;

    dst_sc[gid] = sc_h;
    uint32_t *out4 = dst_q4 + size_t(gid) * 4;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int b = w * 8;
        uint32_t u[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q = max(-7, min(7, __float2int_rn(float(blk.qs[b + k]) * inv_s)));
            u[k] = uint32_t(q + 8);
        }
        out4[w] = (u[0])       | (u[2] << 4)  | (u[4] << 8)  | (u[6] << 12)
                | (u[1] << 16) | (u[3] << 20) | (u[5] << 24) | (u[7] << 28);
    }
}

__device__ __forceinline__ uint32_t i4_unpack_h2(uint32_t nib, __half2 hs, __half2 h_bias) {
    const uint32_t raw = (nib & 0x000f000fu) | 0x64006400u;
    const __half2 h = __hmul2(__hadd2(*reinterpret_cast<const __half2 *>(&raw), h_bias), hs);
    return *reinterpret_cast<const uint32_t *>(&h);
}

template <bool SwiGLUIn>
__global__ void __launch_bounds__(256) draft_f32_to_f16_kernel(
        const float *__restrict__ x_f32,
        __half *__restrict__ x_f16,
        int M, int K) {
    pdl_wait();
    const int K4 = K >> 2;
    const int total4 = M * K4;
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total4) {
        pdl_launch_dependents();
        return;
    }
    const int row = idx / K4;
    const int c4  = idx - row * K4;
    float4 f;
    if constexpr (SwiGLUIn) {
        const float4 *src = reinterpret_cast<const float4 *>(x_f32 + size_t(row) * (2 * K));
        const float4 g = __ldg(src + c4);
        const float4 u = __ldg(src + K4 + c4);
        f = make_float4((g.x * __frcp_rn(1.0f + __expf(-g.x))) * u.x,
                        (g.y * __frcp_rn(1.0f + __expf(-g.y))) * u.y,
                        (g.z * __frcp_rn(1.0f + __expf(-g.z))) * u.z,
                        (g.w * __frcp_rn(1.0f + __expf(-g.w))) * u.w);
    } else {
        f = __ldg(reinterpret_cast<const float4 *>(x_f32 + size_t(row) * K) + c4);
    }
    const __half2 h0 = __floats2half2_rn(f.x, f.y);
    const __half2 h1 = __floats2half2_rn(f.z, f.w);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t *>(&h0);
    out2.y = *reinterpret_cast<const uint32_t *>(&h1);
    pdl_launch_dependents();
    reinterpret_cast<uint2 *>(x_f16 + size_t(row) * K)[c4] = out2;
}

template <int SplitK>
__global__ void __launch_bounds__(128, 6)
dense_draft_i4_decode_tc_kernel(
        const uint32_t *__restrict__ w_q4,
        const __half *__restrict__ w_sc,
        const __half *__restrict__ x_f16,
        float *__restrict__ out,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid  = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31
    const int gid  = lane >> 2;        // 0..7
    const int t4   = lane & 3;         // 0..3

    const int w_tile = (SplitK == 1) ? warp : (SplitK == 2 ? (warp >> 1) : 0);
    const int w_k    = (SplitK == 1) ? 0    : (SplitK == 2 ? (warp & 1)  : warp);
    const int rows_per_cta = (SplitK == 1) ? 64 : (SplitK == 2 ? 32 : 16);
    const int row0 = int(blockIdx.x) * rows_per_cta + w_tile * 16;
    if (row0 >= N) return;

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
    const int G  = K >> 5; // 32-weight groups per row (K % 128 == 0 -> G % 4 == 0)

    const uint4  *w0_p = (r0 < N) ? reinterpret_cast<const uint4 *>(w_q4 + size_t(r0) * size_t(G) * 4) : nullptr;
    const uint4  *w1_p = (r1 < N) ? reinterpret_cast<const uint4 *>(w_q4 + size_t(r1) * size_t(G) * 4) : nullptr;
    const __half *s0_p = (r0 < N) ? (w_sc + size_t(r0) * size_t(G)) : nullptr;
    const __half *s1_p = (r1 < N) ? (w_sc + size_t(r1) * size_t(G)) : nullptr;

    // PDL-2: preload first group of constant 4-bit weights + scales before pdl_wait!
    const int g0_pre = w_k * 4 + t4;
    uint4 w0_pre = make_uint4(0u, 0u, 0u, 0u), w1_pre = make_uint4(0u, 0u, 0u, 0u);
    __half sc0_pre = __float2half(0.0f), sc1_pre = __float2half(0.0f);
    if (g0_pre < G) {
        if (w0_p) { w0_pre = __ldg(w0_p + g0_pre); sc0_pre = __ldg(s0_p + g0_pre); }
        if (w1_p) { w1_pre = __ldg(w1_p + g0_pre); sc1_pre = __ldg(s1_p + g0_pre); }
    }

    pdl_wait();

    const uint4 *x_row = (gid < M) ? reinterpret_cast<const uint4 *>(x_f16 + size_t(gid) * size_t(K)) : nullptr;
    const __half2 h_bias = __float2half2_rn(-1032.0f);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int g_step = SplitK * 4;
    for (int g4 = w_k * 4; g4 < G; g4 += g_step) {
        const int g = g4 + t4;
        const uint4  p0  = (g4 == w_k * 4) ? w0_pre  : (w0_p ? __ldg(w0_p + g) : make_uint4(0u, 0u, 0u, 0u));
        const uint4  p1  = (g4 == w_k * 4) ? w1_pre  : (w1_p ? __ldg(w1_p + g) : make_uint4(0u, 0u, 0u, 0u));
        const __half sc0 = (g4 == w_k * 4) ? sc0_pre : (s0_p ? __ldg(s0_p + g) : __float2half(0.0f));
        const __half sc1 = (g4 == w_k * 4) ? sc1_pre : (s1_p ? __ldg(s1_p + g) : __float2half(0.0f));
        const __half2 hs0 = __half2half2(sc0);
        const __half2 hs1 = __half2half2(sc1);

        const uint32_t pw0[4] = {p0.x, p0.y, p0.z, p0.w};
        const uint32_t pw1[4] = {p1.x, p1.y, p1.z, p1.w};
        const int x_u4_base = g * 4; // 32 halfs = 4 uint4s per group

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 xv = x_row ? __ldg(x_row + x_u4_base + j) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0_j = pw0[j], w1_j = pw1[j];
            const uint32_t a0_0 = i4_unpack_h2(w0_j,       hs0, h_bias);
            const uint32_t a1_0 = i4_unpack_h2(w1_j,       hs1, h_bias);
            const uint32_t a0_1 = i4_unpack_h2(w0_j >> 4,  hs0, h_bias);
            const uint32_t a1_1 = i4_unpack_h2(w1_j >> 4,  hs1, h_bias);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0_0), "r"(a1_0), "r"(a0_1), "r"(a1_1), "r"(xv.x), "r"(xv.y));

            const uint32_t a0_2 = i4_unpack_h2(w0_j >> 8,  hs0, h_bias);
            const uint32_t a1_2 = i4_unpack_h2(w1_j >> 8,  hs1, h_bias);
            const uint32_t a0_3 = i4_unpack_h2(w0_j >> 12, hs0, h_bias);
            const uint32_t a1_3 = i4_unpack_h2(w1_j >> 12, hs1, h_bias);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0_2), "r"(a1_2), "r"(a0_3), "r"(a1_3), "r"(xv.z), "r"(xv.w));
        }
    }

    const int c0 = t4 * 2;
    const int c1 = c0 + 1;
    if constexpr (SplitK == 1) {
        if (c0 < M) {
            if (r0 < N) out[size_t(c0) * N + r0] = acc[0];
            if (r1 < N) out[size_t(c0) * N + r1] = acc[2];
        }
        if (c1 < M) {
            if (r0 < N) out[size_t(c1) * N + r0] = acc[1];
            if (r1 < N) out[size_t(c1) * N + r1] = acc[3];
        }
    } else if constexpr (SplitK == 2) {
        __shared__ float s_red2[2][2][16][8];
        s_red2[w_tile][w_k][gid    ][c0] = acc[0];
        s_red2[w_tile][w_k][gid    ][c1] = acc[1];
        s_red2[w_tile][w_k][gid + 8][c0] = acc[2];
        s_red2[w_tile][w_k][gid + 8][c1] = acc[3];
        __syncthreads();
        const int half = tid >> 6;
        const int ltid = tid & 63;
        const int lc = ltid & 7;
        const int lr0 = ltid >> 3;
        const int base_r = int(blockIdx.x) * 32 + half * 16;
        if (lc < M) {
            const int gr0 = base_r + lr0, gr1 = gr0 + 8;
            if (gr0 < N) out[size_t(lc) * N + gr0] = s_red2[half][0][lr0][lc] + s_red2[half][1][lr0][lc];
            if (gr1 < N) out[size_t(lc) * N + gr1] = s_red2[half][0][lr0 + 8][lc] + s_red2[half][1][lr0 + 8][lc];
        }
    } else {
        __shared__ float s_red4[4][16][8];
        s_red4[warp][gid    ][c0] = acc[0];
        s_red4[warp][gid    ][c1] = acc[1];
        s_red4[warp][gid + 8][c0] = acc[2];
        s_red4[warp][gid + 8][c1] = acc[3];
        __syncthreads();
        const int lr = tid >> 3, lc = tid & 7, gr = row0 + lr;
        if (lc < M && gr < N) {
            out[size_t(lc) * N + gr] = s_red4[0][lr][lc] + s_red4[1][lr][lc] + s_red4[2][lr][lc] + s_red4[3][lr][lc];
        }
    }
#endif
}
} // namespace qwenedge::native
