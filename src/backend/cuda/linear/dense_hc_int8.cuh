#include "../pdl.cuh"
#pragma once

#include "dense_int8.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwenedge::native {

__device__ __forceinline__ int hc_i8_swz64(int row, int c16) {
    return (c16 ^ (row & 3)) << 4;
}

__device__ __forceinline__ void hc_i8_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(addr), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}

// High-throughput Prefill 4-way HC up-projection + sigmoid + 0.25 * branch mix using INT8 TensorCore MMA.
// BM=128, BN=64, 256 threads (8 warps: 4x2, each warp owns 32 rows x 32 cols = 2 x 4 m16n8k32 tiles).
// - Reads pre-quantized lo_i8 [M, K] + lo_sc [M] ONCE into SMEM (32 KB for K=256, 40 KB for K=320),
//   eliminating 32x redundant quantization & halving weight DRAM reads vs BM=64!
// - When LeanNorm == true: reads R_f16 (combined) + inv_rms[M, 4] + gamma[4, hidden] on-the-fly,
//   eliminating the 16 KB/token `normalized` DRAM buffer completely!
template <bool LeanNorm, bool RIsF16, bool OutF16 = false>
__global__ void __launch_bounds__(256, 2)
hc_mix_mma_int8_kernel(const int8_t *__restrict__ w_i8,
                       const float *__restrict__ w_sc,
                       const int8_t *__restrict__ lo_i8,
                       const float *__restrict__ lo_sc,
                       const void *__restrict__ r_ptr,
                       const float *__restrict__ inv_rms,
                       const float *__restrict__ gamma,
                       void *__restrict__ out,
                       int M, int hidden, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n0 = int(blockIdx.x) * 64;
    const int m0 = int(blockIdx.y) * 128;
    if (n0 >= hidden || m0 >= M) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1; // 0..3 (32 rows/warp = 2 x m16)
    const int warp_n = warp & 1;  // 0..1 (32 cols/warp = 4 x n8)
    const int k_steps = K >> 6;   // 4 for K=256, 5 for K=320

    extern __shared__ __align__(16) uint8_t smem_raw[];
    // s_x[k_steps][128][64] (32 KB for K=256, 40 KB for K=320)
    // s_w[2][64][64] (8 KB), aliased with s_r[64][64] (8 KB, loaded in 2 halves of 64 rows!)
    int8_t *s_x = reinterpret_cast<int8_t *>(smem_raw);
    const size_t sx_bytes = size_t(k_steps) * 8192;
    int8_t *s_w = reinterpret_cast<int8_t *>(smem_raw + sx_bytes);
    float *s_x_sc = reinterpret_cast<float *>(smem_raw + sx_bytes + 8192);
    float *s_w_sc = s_x_sc + 128;
    float *s_gam  = s_w_sc + 64;
    float *s_irms = s_gam + 64; // [128] for current branch b

    // 1. Load pre-quantized lo_i8 [m0..m0+127, 0..K-1] into swizzled s_x ONCE via cp.async!
    if (tid < 128) {
        const int gm = m0 + tid;
        s_x_sc[tid] = (gm < M) ? __ldg(lo_sc + gm) : 0.0f;
    }
    {
        const int r_base = tid >> 2; // 0..63
        const int c16 = tid & 3;     // 0..3
        for (int ks = 0; ks < k_steps; ++ks) {
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int r = r_base + hi * 64;
                const int gm = m0 + r;
                int8_t *dst = s_x + ks * 8192 + r * 64 + hc_i8_swz64(r, c16);
                if (gm < M) {
                    hc_i8_cp16(dst, lo_i8 + size_t(gm) * K + (ks << 6) + (c16 << 4));
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    float out_acc[2][4][4] = {};
    const int a_row_base = warp_m * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_c16_off = lane >> 4;
    const int b_row_base = warp_n * 32 + (lane & 7);
    const int b_c16_off = (lane >> 3) & 1;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int lc0 = warp_n * 32 + tid4 * 2;
    const int w_ld_r = tid >> 2;     // 0..63
    const int w_ld_c16 = tid & 3;    // 0..3
    const int w_ld_swz = w_ld_r * 64 + hc_i8_swz64(w_ld_r, w_ld_c16);

    for (int b = 0; b < 4; ++b) {
        const size_t w_row_base = size_t(b) * hidden + n0;
        const int8_t *wb_ptr = w_i8 + (w_row_base + w_ld_r) * K + (w_ld_c16 << 4);
        if (tid < 64) {
            s_w_sc[tid] = __ldg(w_sc + w_row_base + tid);
            if constexpr (LeanNorm) s_gam[tid] = __ldg(gamma + size_t(b) * hidden + n0 + tid);
        }
        if constexpr (LeanNorm) {
            if (tid < 128) {
                const int gm = m0 + tid;
                s_irms[tid] = (gm < M) ? __ldg(inv_rms + size_t(gm) * 4 + b) : 0.0f;
            }
        }
        hc_i8_cp16(s_w + w_ld_swz, wb_ptr);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (tid < 128) {
            const int gm_p = m0 + tid;
            if (gm_p < M) {
                const size_t r_elem = (size_t(gm_p) * 4 + b) * hidden + n0;
                const char *rp = RIsF16
                    ? (reinterpret_cast<const char *>(static_cast<const __half *>(r_ptr) + r_elem))
                    : (reinterpret_cast<const char *>(static_cast<const float *>(r_ptr) + r_elem));
                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(rp));
            }
        }

        int32_t acc[2][4][4] = {};
        for (int ks = 0; ks < k_steps; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < k_steps) {
                hc_i8_cp16(s_w + (cur ^ 1) * 4096 + w_ld_swz, wb_ptr + ((ks + 1) << 6));
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const int8_t *sx_k = s_x + ks * 8192;
            const int8_t *sw_k = s_w + cur * 4096;
#pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                unsigned a[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int ar = a_row_base + mi * 16;
                    const unsigned a_addr = static_cast<unsigned>(
                        __cvta_generic_to_shared(sx_k + ar * 64 + hc_i8_swz64(ar, k_sub * 2 + a_c16_off)));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a[mi][0]), "=r"(a[mi][1]), "=r"(a[mi][2]), "=r"(a[mi][3]) : "r"(a_addr));
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    unsigned b0, b1;
                    const int br = b_row_base + ni * 8;
                    const unsigned b_addr = static_cast<unsigned>(
                        __cvta_generic_to_shared(sw_k + br * 64 + hc_i8_swz64(br, k_sub * 2 + b_c16_off)));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr));
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(acc[mi][ni][0]), "+r"(acc[mi][ni][1]), "+r"(acc[mi][ni][2]), "+r"(acc[mi][ni][3])
                            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b0), "r"(b1));
                    }
                }
            }
            if (ks + 1 < k_steps) __syncthreads();
        }

        // Direct coalesced __ldg of R_f16/R_f32 across ALL 8 warps in parallel (zero SMEM stall, zero 16 __syncthreads!)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int ar0 = warp_m * 32 + mi * 16 + gid;
            const int ar1 = ar0 + 8;
            const float xs0 = s_x_sc[ar0];
            const float xs1 = s_x_sc[ar1];
            const float ir0 = LeanNorm ? s_irms[ar0] : 1.0f;
            const float ir1 = LeanNorm ? s_irms[ar1] : 1.0f;
            const int gm0 = m0 + ar0, gm1 = m0 + ar1;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc = lc0 + ni * 8;
                const float ws0 = s_w_sc[lc];
                const float ws1 = s_w_sc[lc + 1];
                const float g00 = float(acc[mi][ni][0]) * xs0 * ws0;
                const float g01 = float(acc[mi][ni][1]) * xs0 * ws1;
                const float g10 = float(acc[mi][ni][2]) * xs1 * ws0;
                const float g11 = float(acc[mi][ni][3]) * xs1 * ws1;
                float2 rv0, rv1;
                if constexpr (RIsF16) {
                    const __half *rh = static_cast<const __half *>(r_ptr);
                    rv0 = (gm0 < M) ? __half22float2(__ldg(reinterpret_cast<const __half2 *>(rh + (size_t(gm0) * 4 + b) * hidden + n0 + lc))) : make_float2(0.f, 0.f);
                    rv1 = (gm1 < M) ? __half22float2(__ldg(reinterpret_cast<const __half2 *>(rh + (size_t(gm1) * 4 + b) * hidden + n0 + lc))) : make_float2(0.f, 0.f);
                } else {
                    const float *rf = static_cast<const float *>(r_ptr);
                    rv0 = (gm0 < M) ? __ldg(reinterpret_cast<const float2 *>(rf + (size_t(gm0) * 4 + b) * hidden + n0 + lc)) : make_float2(0.f, 0.f);
                    rv1 = (gm1 < M) ? __ldg(reinterpret_cast<const float2 *>(rf + (size_t(gm1) * 4 + b) * hidden + n0 + lc)) : make_float2(0.f, 0.f);
                }
                if constexpr (LeanNorm) {
                    const float gam0 = s_gam[lc];
                    const float gam1 = s_gam[lc + 1];
                    rv0.x *= ir0 * gam0;
                    rv0.y *= ir0 * gam1;
                    rv1.x *= ir1 * gam0;
                    rv1.y *= ir1 * gam1;
                }
                out_acc[mi][ni][0] = fmaf(rv0.x, __frcp_rn(1.0f + __expf(-g00)), out_acc[mi][ni][0]);
                out_acc[mi][ni][1] = fmaf(rv0.y, __frcp_rn(1.0f + __expf(-g01)), out_acc[mi][ni][1]);
                out_acc[mi][ni][2] = fmaf(rv1.x, __frcp_rn(1.0f + __expf(-g10)), out_acc[mi][ni][2]);
                out_acc[mi][ni][3] = fmaf(rv1.y, __frcp_rn(1.0f + __expf(-g11)), out_acc[mi][ni][3]);
            }
        }
        if (b + 1 < 4) __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + warp_m * 32 + mi * 16 + gid;
        const int gm1 = gm0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + lc0 + ni * 8;
            if constexpr (OutF16) {
                __half *out_h = static_cast<__half *>(out);
                if (gm0 < M) {
                    *reinterpret_cast<__half2 *>(out_h + size_t(gm0) * hidden + col) =
                        __floats2half2_rn(0.25f * out_acc[mi][ni][0], 0.25f * out_acc[mi][ni][1]);
                }
                if (gm1 < M) {
                    *reinterpret_cast<__half2 *>(out_h + size_t(gm1) * hidden + col) =
                        __floats2half2_rn(0.25f * out_acc[mi][ni][2], 0.25f * out_acc[mi][ni][3]);
                }
            } else {
                float *out_f = static_cast<float *>(out);
                if (gm0 < M) {
                    *reinterpret_cast<float2 *>(out_f + size_t(gm0) * hidden + col) =
                        make_float2(0.25f * out_acc[mi][ni][0], 0.25f * out_acc[mi][ni][1]);
                }
                if (gm1 < M) {
                    *reinterpret_cast<float2 *>(out_f + size_t(gm1) * hidden + col) =
                        make_float2(0.25f * out_acc[mi][ni][2], 0.25f * out_acc[mi][ni][3]);
                }
            }
        }
    }
#endif
}

// Fast TensorCore m16n8k32 Decode HC up-projection + sigmoid + 0.25 * branch mix (T = 1..8, K = 256 or 320).
// Grid: hidden / 16 (128 CTAs for hidden=2048 -> 4x fewer lo quantizations vs 512 CTAs!), 4 warps = 4 branches x 16 cols!
template <int Tokens, int K>
__global__ void __launch_bounds__(128, 6)
mix_hc_rows_i8_kernel(const int8_t *__restrict__ w_i8,
                      const float *__restrict__ w_sc,
                      const float *__restrict__ lo_f32,
                      const float *__restrict__ normalized,
                      float *__restrict__ out,
                      int hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) int8_t s_lo[Tokens][K];
    __shared__ float s_lo_sc[Tokens];
    __shared__ float s_part[4][Tokens][16];

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..3 = branch b!
    const int lane = tid & 31;
    const int gid  = lane >> 2;  // 0..7
    const int t4   = lane & 3;   // 0..3
    const int col0 = int(blockIdx.x) * 16;
    // PDL-2: preload first constant w_up chunk + scales before waiting on lo_f32!
    const int b_pre  = warp;
    const int r0_pre = b_pre * hidden + col0 + gid;
    const int r1_pre = r0_pre + 8;
    const int4 *w0_pre_p = reinterpret_cast<const int4 *>(w_i8 + size_t(r0_pre) * K);
    const int4 *w1_pre_p = reinterpret_cast<const int4 *>(w_i8 + size_t(r1_pre) * K);
    const int4 a0_pre0 = __ldg(w0_pre_p + t4);
    const int4 a1_pre0 = __ldg(w1_pre_p + t4);
    const float ws0_pre = __ldg(w_sc + r0_pre);
    const float ws1_pre = __ldg(w_sc + r1_pre);
    pdl_wait();
    constexpr int k4 = K / 4;
    for (int t = warp; t < Tokens; t += 4) {
        float rmax = 0.0f;
        float4 tmp[3];
        int ni = 0;
        const float4 *src = reinterpret_cast<const float4 *>(lo_f32 + size_t(t) * K);
        for (int i = lane; i < k4; i += 32) {
            const float4 v = __ldg(src + i);
            tmp[ni++] = v;
            rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        const float sc = rmax > 0.0f ? (rmax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
        if (lane == 0) s_lo_sc[t] = sc;
        int it = 0;
        for (int i = lane; i < k4; i += 32) {
            const float4 v = tmp[it++];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_s)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_s)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_s)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_s)))));
            reinterpret_cast<uint32_t *>(s_lo[t])[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();

    // Warp b computes 16 cols (col0..col0+15) x Tokens using permutation-invariant k64 m16n8k32!
    const int b = warp;
    const int r0 = b * hidden + col0 + gid;
    const int r1 = r0 + 8;
    const int4 *w0_p = reinterpret_cast<const int4 *>(w_i8 + size_t(r0) * K);
    const int4 *w1_p = reinterpret_cast<const int4 *>(w_i8 + size_t(r1) * K);
    const int4 *x_p  = (gid < Tokens) ? reinterpret_cast<const int4 *>(s_lo[gid]) : nullptr;

    int32_t acc[4] = {0, 0, 0, 0};
    constexpr int K16 = K / 16;
#pragma unroll
    for (int k4_i = 0; k4_i < K16; k4_i += 4) {
        const int idx = k4_i + t4;
        const int4 a0v = (k4_i == 0) ? a0_pre0 : __ldg(w0_p + idx);
        const int4 a1v = (k4_i == 0) ? a1_pre0 : __ldg(w1_p + idx);
        const int4 xv  = x_p ? x_p[idx] : make_int4(0, 0, 0, 0);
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
    const float ws0 = ws0_pre;
    const float ws1 = ws1_pre;
    const int c0 = t4 * 2, c1 = c0 + 1;
    if (c0 < Tokens) {
        const float ls = s_lo_sc[c0];
        const float g0 = float(acc[0]) * (ls * ws0);
        const float g2 = float(acc[2]) * (ls * ws1);
        const float nv0 = __ldg(normalized + (size_t(c0) * 4 + b) * hidden + col0 + gid);
        const float nv2 = __ldg(normalized + (size_t(c0) * 4 + b) * hidden + col0 + gid + 8);
        s_part[b][c0][gid    ] = nv0 * __frcp_rn(1.0f + __expf(-g0));
        s_part[b][c0][gid + 8] = nv2 * __frcp_rn(1.0f + __expf(-g2));
    }
    if (c1 < Tokens) {
        const float ls = s_lo_sc[c1];
        const float g1 = float(acc[1]) * (ls * ws0);
        const float g3 = float(acc[3]) * (ls * ws1);
        const float nv1 = __ldg(normalized + (size_t(c1) * 4 + b) * hidden + col0 + gid);
        const float nv3 = __ldg(normalized + (size_t(c1) * 4 + b) * hidden + col0 + gid + 8);
        s_part[b][c1][gid    ] = nv1 * __frcp_rn(1.0f + __expf(-g1));
        s_part[b][c1][gid + 8] = nv3 * __frcp_rn(1.0f + __expf(-g3));
    }
    __syncthreads();

    if (tid < Tokens * 16) {
        const int t = tid >> 4;
        const int j = tid & 15;
        out[size_t(t) * hidden + col0 + j] =
            0.25f * (s_part[0][t][j] + s_part[1][t][j] + s_part[2][t][j] + s_part[3][t][j]);
    }
#endif
}

} // namespace qwenedge::native
