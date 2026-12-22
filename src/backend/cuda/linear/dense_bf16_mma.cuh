#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwenedge::native {

__device__ __forceinline__ int bf16_mma_swz32(int row, int c8) {
    // 32 bf16 cols = 4 chunks of 8 bf16 (16B each): XOR with (row & 3) for zero bank conflicts.
    return (c8 ^ (row & 3)) << 3;
}

__device__ __forceinline__ void bf16_mma_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}

// High-throughput BF16 TensorCore GEMM with fused F32->BF16 activation load.
// BM=128, BN=64, BK=32, 256 threads (8 warps: 4x2, each warp computes 32x32 = 2x4 m16n8 tiles).
// 24 KB SMEM -> up to 4 CTAs/SM on sm_89/sm_120, 2x weight reuse vs BM=64.
// Handles arbitrary N (including N=257 router+shared_gate) with zero cuBLAS align1 fallback.
template <bool F16In = false>
__global__ void __launch_bounds__(256, 3)
bf16_prefill_mma_f32in_kernel(const __nv_bfloat16 *__restrict__ w_bf16,
                              const void *__restrict__ x_ptr,
                              float *__restrict__ out,
                              int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n0 = int(blockIdx.x) * 64;
    const int m0 = int(blockIdx.y) * 128;
    if (n0 >= N || m0 >= M) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1; // 0..3 (32 rows/warp = 2 x m16)
    const int warp_n = warp & 1;  // 0..1 (32 cols/warp = 4 x n8)

    __shared__ alignas(16) __nv_bfloat16 sA[2][128][32]; // 16 KB
    __shared__ alignas(16) __nv_bfloat16 sB[2][64][32];  //  8 KB

    auto load_stage = [&](int stage, int k0) {
        // B: 64 rows x 4 chunks of 8 bf16 = 256 uint4 (1 cp.async per thread!)
        {
            const int r = tid >> 2;
            const int c8 = tid & 3;
            const int gn = n0 + r;
            uint4 *dstB = reinterpret_cast<uint4 *>(&sB[stage][r][bf16_mma_swz32(r, c8)]);
            if (gn < N) {
                bf16_mma_cp16(dstB, w_bf16 + size_t(gn) * K + k0 + (c8 << 3));
            } else {
                *dstB = make_uint4(0, 0, 0, 0);
            }
        }
        // A: 128 rows x 4 chunks of 8 f32 -> 8 bf16 = 512 chunks (2 per thread)
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int gm = m0 + r;
            uint4 vA = make_uint4(0, 0, 0, 0);
            if (gm < M) {
                if constexpr (F16In) {
                    const uint4 h = __ldg(reinterpret_cast<const uint4 *>(static_cast<const __half *>(x_ptr) + size_t(gm) * K + k0 + (c8 << 3)));
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h.y));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&h.z));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&h.w));
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
                    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x, f3.y);
                    vA = make_uint4(*reinterpret_cast<const uint32_t *>(&b0),
                                    *reinterpret_cast<const uint32_t *>(&b1),
                                    *reinterpret_cast<const uint32_t *>(&b2),
                                    *reinterpret_cast<const uint32_t *>(&b3));
                } else {
                    const float4 *src = reinterpret_cast<const float4 *>(static_cast<const float *>(x_ptr) + size_t(gm) * K + k0 + (c8 << 3));
                    const float4 f0 = __ldg(src);
                    const float4 f1 = __ldg(src + 1);
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                    vA = make_uint4(*reinterpret_cast<const uint32_t *>(&b0),
                                    *reinterpret_cast<const uint32_t *>(&b1),
                                    *reinterpret_cast<const uint32_t *>(&b2),
                                    *reinterpret_cast<const uint32_t *>(&b3));
                }
            }
            *reinterpret_cast<uint4 *>(&sA[stage][r][bf16_mma_swz32(r, c8)]) = vA;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int n_steps = K >> 5;
    load_stage(0, 0);

    float acc[2][4][4] = {};
    const int a_row_base = warp_m * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_c8_off = lane >> 4;
    const int b_row_base = warp_n * 32 + (lane & 7);
    const int b_c8_off = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        if (step + 1 < n_steps) {
            load_stage(cur ^ 1, (step + 1) << 5);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = a_row_base + mi * 16;
                const unsigned a_addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sA[cur][ar][bf16_mma_swz32(ar, ks * 2 + a_c8_off)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(a_addr));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                unsigned b0, b1;
                const int br = b_row_base + ni * 8;
                const unsigned b_addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sB[cur][br][bf16_mma_swz32(br, ks * 2 + b_c8_off)]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(b_addr));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + warp_m * 32 + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n0 + warp_n * 32 + ni * 8 + tid4 * 2;
            if (r0 < M) {
                if (c0 + 1 < N) {
                    out[size_t(r0) * N + c0]     = acc[mi][ni][0];
                    out[size_t(r0) * N + c0 + 1] = acc[mi][ni][1];
                } else if (c0 < N) {
                    out[size_t(r0) * N + c0] = acc[mi][ni][0];
                }
            }
            if (r1 < M) {
                if (c0 + 1 < N) {
                    out[size_t(r1) * N + c0]     = acc[mi][ni][2];
                    out[size_t(r1) * N + c0 + 1] = acc[mi][ni][3];
                } else if (c0 < N) {
                    out[size_t(r1) * N + c0] = acc[mi][ni][2];
                }
            }
        }
    }
#endif
}

} // namespace qwenedge::native
