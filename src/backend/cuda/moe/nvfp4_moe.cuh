#include "../pdl.cuh"
#pragma once
#include "backend/cuda/moe/nvfp4_common.cuh"
#include "offload/dual_prefill.cuh"
#include "offload/expert_cache.cuh"

namespace qwenedge::native {

__device__ __forceinline__ const uint8_t *nvfp4_resolve_expert(
        const char *gpu_base, const RingSegs &ring,
        int loc, int cap_l, int ring_loc_base, size_t expert_bytes) {
    if (loc < cap_l) {
        return reinterpret_cast<const uint8_t *>(gpu_base + size_t(loc) * expert_bytes);
    }
    const int r = loc - ring_loc_base;
    #pragma unroll
    for (int s = 0; s < kRingMaxSegs; ++s) {
        if (s < ring.count && r < ring.start[s + 1]) {
            return reinterpret_cast<const uint8_t *>(ring.base[s] + size_t(r - ring.start[s]) * expert_bytes);
        }
    }
    return nullptr;
}

__device__ __forceinline__ void nvfp4_cp_async_8(void *smem_dst, const void *glob_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem_dst))), "l"(glob_src) : "memory");
#else
    *reinterpret_cast<uint2 *>(smem_dst) = *reinterpret_cast<const uint2 *>(glob_src);
#endif
}

__device__ __forceinline__ void nvfp4_cp_async_16(void *smem_dst, const void *glob_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem_dst))), "l"(glob_src) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(glob_src);
#endif
}

// ============================================================================
// Prefill Grouped MoE V4: Fused Gate + Up + SiLU*Up -> FP16 mid[jobs, inner]
// BM = 128 tokens (2x weight reuse vs BM=64!), BN = 64 cols (64 Gate + 64 Up), BK = 128
// Full async cp.async (nibbles 16B + scales 8B) + ldmatrix.x4 / ldmatrix.x2, 37 KB SMEM (2 CTAs/SM)
// ============================================================================
__global__ void __launch_bounds__(256, 2) nvfp4_dual_gate_up_mma(
        const char *__restrict__ gate_gpu, RingSegs gate_ring,
        const char *__restrict__ up_gpu,   RingSegs up_ring,
        const float *__restrict__ gate_sc2, const float *__restrict__ up_sc2,
        int K, int N, size_t expert_bytes,
        int cap_l, int loc_lo, int loc_hi, int ring_loc_base,
        const int *__restrict__ dual_map,
        const uint8_t *__restrict__ x_nib, const uint8_t *__restrict__ x_sc,
        const float *__restrict__ x_sc2,
        const DualTile *__restrict__ tiles, const int *__restrict__ sorted_jobs,
        int top, uint8_t *__restrict__ mid_nib, uint8_t *__restrict__ mid_sc) {

    const DualTile tile = tiles[blockIdx.y];
    if (tile.count <= 0) return;
    const int loc = dual_map[tile.expert];
    if (loc < loc_lo || loc >= loc_hi) return;

    const uint8_t *g_base = nvfp4_resolve_expert(gate_gpu, gate_ring, loc, cap_l, ring_loc_base, expert_bytes);
    const uint8_t *u_base = nvfp4_resolve_expert(up_gpu,   up_ring,   loc, cap_l, ring_loc_base, expert_bytes);
    if (!g_base || !u_base) return;

    const int col0 = int(blockIdx.x) * 64;
    if (col0 >= N) return;

    const int K2  = K >> 1;
    const int K16 = K >> 4;
    const uint8_t *g_nib_all = g_base;
    const uint8_t *g_sc_all  = g_base + size_t(N) * K2;
    const uint8_t *u_nib_all = u_base;
    const uint8_t *u_sc_all  = u_base + size_t(N) * K2;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_warp = warp >> 1; // 0..3 (each 32 tokens = 2 x m16)
    const int n_warp = warp & 1;  // 0..1 (each 32 cols = 4 x n8)

    __shared__ alignas(16) uint32_t sA_nib[2][128][16];
    __shared__ alignas(16) uint32_t sBg_nib[2][64][16];
    __shared__ alignas(16) uint32_t sBu_nib[2][64][16];
    __shared__ alignas(16) uint32_t sA_sc[2][128][2];
    __shared__ alignas(16) uint32_t sBg_sc[2][64][2];
    __shared__ alignas(16) uint32_t sBu_sc[2][64][2];
    __shared__ int s_tok[128];
    __shared__ int s_job[128];

    if (tid < 128) {
        if (tid < tile.count) {
            const int job = sorted_jobs[tile.offset + tid];
            s_job[tid] = job;
            s_tok[tid] = job / top;
        } else {
            s_job[tid] = -1;
            s_tok[tid] = -1;
        }
    }
    __syncthreads();

    auto load_stage = [&](int stage, int k0) {
        const int r = tid >> 2; // 0..63
        const int c = tid & 3;  // 0..3
        const int sc_col = nvfp4_swz_u4(r, c);
        const int gr = col0 + r;

        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int ar = r + bi * 64;
            const int tok = s_tok[ar];
            uint4 *dstA = reinterpret_cast<uint4 *>(sA_nib[stage][ar]) + sc_col;
            if (tok >= 0) {
                nvfp4_cp_async_16(dstA, reinterpret_cast<const uint4 *>(x_nib + size_t(tok) * K2 + (k0 >> 1)) + c);
            } else {
                *dstA = make_uint4(0, 0, 0, 0);
            }
        }

        uint4 *dstBg = reinterpret_cast<uint4 *>(sBg_nib[stage][r]) + sc_col;
        uint4 *dstBu = reinterpret_cast<uint4 *>(sBu_nib[stage][r]) + sc_col;
        if (gr < N) {
            nvfp4_cp_async_16(dstBg, reinterpret_cast<const uint4 *>(g_nib_all + size_t(gr) * K2 + (k0 >> 1)) + c);
            nvfp4_cp_async_16(dstBu, reinterpret_cast<const uint4 *>(u_nib_all + size_t(gr) * K2 + (k0 >> 1)) + c);
        } else {
            *dstBg = make_uint4(0, 0, 0, 0);
            *dstBu = make_uint4(0, 0, 0, 0);
        }

        if (tid < 128) {
            const int t_id = s_tok[tid];
            if (t_id >= 0)
                nvfp4_cp_async_8(sA_sc[stage][tid], x_sc + size_t(t_id) * K16 + (k0 >> 4));
            else
                *reinterpret_cast<uint2 *>(sA_sc[stage][tid]) = make_uint2(0, 0);
        } else if (tid < 192) {
            const int rt = tid - 128;
            const int grt = col0 + rt;
            if (grt < N)
                nvfp4_cp_async_8(sBg_sc[stage][rt], g_sc_all + size_t(grt) * K16 + (k0 >> 4));
            else
                *reinterpret_cast<uint2 *>(sBg_sc[stage][rt]) = make_uint2(0, 0);
        } else {
            const int rt = tid - 192;
            const int grt = col0 + rt;
            if (grt < N)
                nvfp4_cp_async_8(sBu_sc[stage][rt], u_sc_all + size_t(grt) * K16 + (k0 >> 4));
            else
                *reinterpret_cast<uint2 *>(sBu_sc[stage][rt]) = make_uint2(0, 0);
        }
    };

    const int n_steps = K >> 7;
    load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif

    float acc_g[2][4][4] = {};
    float acc_u[2][4][4] = {};
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_base = m_warp * 32;
    const int n0 = n_warp * 32;
    const int a_ld_sub = lane & 15;
    const int a_ld_u4_off = (lane >> 4);
    const int b_ld_sub = lane & 7;
    const int b_ld_u4_off = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            load_stage(nxt, (step + 1) << 7);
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

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            const int k_u4_base = ks * 2;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            uint32_t sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m0 = m_base + mi * 16;
                const int a_ld_row = m0 + a_ld_sub;
                const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(
                    reinterpret_cast<const uint4 *>(sA_nib[cur][a_ld_row]) + nvfp4_swz_u4(a_ld_row, k_u4_base + a_ld_u4_off)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0[mi]), "=r"(a1[mi]), "=r"(a2[mi]), "=r"(a3[mi]) : "r"(ap));
                const int r_lo = m0 + group_id;
                const int r_hi = m0 + group_id + 8;
                sfa[mi] = 0u;
                if (tid_in_group == 0)      sfa[mi] = sA_sc[cur][r_lo][ks];
                else if (tid_in_group == 1) sfa[mi] = sA_sc[cur][r_hi][ks];
            }

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int b_row = n0 + nt * 8 + b_ld_sub;
                const int b_col = nvfp4_swz_u4(b_row, k_u4_base + b_ld_u4_off);
                uint32_t bg0, bg1, bu0, bu1;
                const unsigned bgp = static_cast<unsigned>(__cvta_generic_to_shared(
                    reinterpret_cast<const uint4 *>(sBg_nib[cur][b_row]) + b_col));
                const unsigned bup = static_cast<unsigned>(__cvta_generic_to_shared(
                    reinterpret_cast<const uint4 *>(sBu_nib[cur][b_row]) + b_col));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(bg0), "=r"(bg1) : "r"(bgp));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(bu0), "=r"(bu1) : "r"(bup));

                const int ncol = n0 + nt * 8 + group_id;
                const uint32_t sfbg = (tid_in_group == 0) ? sBg_sc[cur][ncol][ks] : 0u;
                const uint32_t sfbu = (tid_in_group == 0) ? sBu_sc[cur][ncol][ks] : 0u;

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
                        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
                        : "=f"(acc_g[mi][nt][0]), "=f"(acc_g[mi][nt][1]), "=f"(acc_g[mi][nt][2]), "=f"(acc_g[mi][nt][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
                          "r"(bg0), "r"(bg1),
                          "f"(acc_g[mi][nt][0]), "f"(acc_g[mi][nt][1]), "f"(acc_g[mi][nt][2]), "f"(acc_g[mi][nt][3]),
                          "r"(sfa[mi]), "h"(uint16_t(0)), "h"(uint16_t(0)),
                          "r"(sfbg), "h"(uint16_t(0)), "h"(uint16_t(0))
                    );
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
                        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
                        : "=f"(acc_u[mi][nt][0]), "=f"(acc_u[mi][nt][1]), "=f"(acc_u[mi][nt][2]), "=f"(acc_u[mi][nt][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
                          "r"(bu0), "r"(bu1),
                          "f"(acc_u[mi][nt][0]), "f"(acc_u[mi][nt][1]), "f"(acc_u[mi][nt][2]), "f"(acc_u[mi][nt][3]),
                          "r"(sfa[mi]), "h"(uint16_t(0)), "h"(uint16_t(0)),
                          "r"(sfbu), "h"(uint16_t(0)), "h"(uint16_t(0))
                    );
                }
            }
#else
            const int kbase = ks * 8;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m0 = m_base + mi * 16;
                const int r_lo = m0 + group_id;
                const int r_hi = m0 + group_id + 8;
                const uint32_t sc_a0 = sA_sc[cur][r_lo][ks], sc_a1 = sA_sc[cur][r_hi][ks];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = n0 + nt * 8 + tid_in_group * 2;
                    const int c1 = c0 + 1;
                    const uint32_t sc_g0 = sBg_sc[cur][c0][ks], sc_g1 = sBg_sc[cur][c1][ks];
                    const uint32_t sc_u0 = sBu_sc[cur][c0][ks], sc_u1 = sBu_sc[cur][c1][ks];
                    for (int kg = 0; kg < 4; ++kg) {
                        const float sa0 = nvfp4_e4m3_to_f32((sc_a0 >> (kg*8)) & 0xFFu);
                        const float sa1 = nvfp4_e4m3_to_f32((sc_a1 >> (kg*8)) & 0xFFu);
                        const float sg0 = nvfp4_e4m3_to_f32((sc_g0 >> (kg*8)) & 0xFFu);
                        const float sg1 = nvfp4_e4m3_to_f32((sc_g1 >> (kg*8)) & 0xFFu);
                        const float su0 = nvfp4_e4m3_to_f32((sc_u0 >> (kg*8)) & 0xFFu);
                        const float su1 = nvfp4_e4m3_to_f32((sc_u1 >> (kg*8)) & 0xFFu);
                        float dg00=0,dg01=0,dg10=0,dg11=0,du00=0,du01=0,du10=0,du11=0;
                        for (int w = 0; w < 2; ++w) {
                            const int uw = kbase + kg * 2 + w;
                            uint32_t wa0 = sA_nib[cur][r_lo][nvfp4_swz_u32(r_lo, uw)];
                            uint32_t wa1 = sA_nib[cur][r_hi][nvfp4_swz_u32(r_hi, uw)];
                            uint32_t wg0 = sBg_nib[cur][c0][nvfp4_swz_u32(c0, uw)];
                            uint32_t wg1 = sBg_nib[cur][c1][nvfp4_swz_u32(c1, uw)];
                            uint32_t wu0 = sBu_nib[cur][c0][nvfp4_swz_u32(c0, uw)];
                            uint32_t wu1 = sBu_nib[cur][c1][nvfp4_swz_u32(c1, uw)];
                            for (int n = 0; n < 8; ++n) {
                                const float fa0 = nvfp4_e2m1_lut((wa0 >> (n*4)) & 15u);
                                const float fa1 = nvfp4_e2m1_lut((wa1 >> (n*4)) & 15u);
                                const float fg0 = nvfp4_e2m1_lut((wg0 >> (n*4)) & 15u);
                                const float fg1 = nvfp4_e2m1_lut((wg1 >> (n*4)) & 15u);
                                const float fu0 = nvfp4_e2m1_lut((wu0 >> (n*4)) & 15u);
                                const float fu1 = nvfp4_e2m1_lut((wu1 >> (n*4)) & 15u);
                                dg00 += fa0*fg0; dg01 += fa0*fg1; dg10 += fa1*fg0; dg11 += fa1*fg1;
                                du00 += fa0*fu0; du01 += fa0*fu1; du10 += fa1*fu0; du11 += fa1*fu1;
                            }
                        }
                        acc_g[mi][nt][0] += dg00*(sa0*sg0); acc_g[mi][nt][1] += dg01*(sa0*sg1);
                        acc_g[mi][nt][2] += dg10*(sa1*sg0); acc_g[mi][nt][3] += dg11*(sa1*sg1);
                        acc_u[mi][nt][0] += du00*(sa0*su0); acc_u[mi][nt][1] += du01*(sa0*su1);
                        acc_u[mi][nt][2] += du10*(sa1*su0); acc_u[mi][nt][3] += du11*(sa1*su1);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }

    const float gsc2 = gate_sc2[tile.expert];
    const float usc2 = up_sc2[tile.expert];
    const int N2 = N >> 1;
    const int N16 = N >> 4;
    const int base_lane = group_id * 4;
    auto silu_f32 = [](float g, float u) -> float {
        return (g / (1.0f + __expf(-g))) * u;
    };
    auto emit_nvfp4_sb = [&](int job, int c_sb, float v0, float v1, float v2, float v3) {
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        const uint8_t sc_u8 = nvfp4_f32_to_ue4m3(bmax * (1.0f / 6.0f));
        const float sc_f = nvfp4_e4m3_to_f32(sc_u8);
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const uint32_t ba = nvfp4_f32x2_to_e2m1x2(v0 * inv, v1 * inv);
        const uint32_t bb = nvfp4_f32x2_to_e2m1x2(v2 * inv, v3 * inv);
        const uint32_t a0 = __shfl_sync(0xffffffffu, ba, base_lane + 0);
        const uint32_t a1 = __shfl_sync(0xffffffffu, ba, base_lane + 1);
        const uint32_t a2 = __shfl_sync(0xffffffffu, ba, base_lane + 2);
        const uint32_t a3 = __shfl_sync(0xffffffffu, ba, base_lane + 3);
        const uint32_t b0 = __shfl_sync(0xffffffffu, bb, base_lane + 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, bb, base_lane + 1);
        const uint32_t b2 = __shfl_sync(0xffffffffu, bb, base_lane + 2);
        const uint32_t b3 = __shfl_sync(0xffffffffu, bb, base_lane + 3);
        if (tid_in_group == 0 && job >= 0 && c_sb < N) {
            const uint32_t w0 = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
            const uint32_t w1 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            *reinterpret_cast<uint2 *>(mid_nib + size_t(job) * N2 + (c_sb >> 1)) = make_uint2(w0, w1);
            mid_sc[size_t(job) * N16 + (c_sb >> 4)] = sc_u8;
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int m0 = m_base + mi * 16;
        const int r_lo = m0 + group_id;
        const int r_hi = m0 + group_id + 8;
        const int j_lo = s_job[r_lo], t_lo = s_tok[r_lo];
        const int j_hi = s_job[r_hi], t_hi = s_tok[r_hi];
        const float xs_lo = t_lo >= 0 ? x_sc2[t_lo] : 0.0f;
        const float xs_hi = t_hi >= 0 ? x_sc2[t_hi] : 0.0f;
        const float g_lo = xs_lo * gsc2, u_lo = xs_lo * usc2;
        const float g_hi = xs_hi * gsc2, u_hi = xs_hi * usc2;
        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int nt0 = sb * 2, nt1 = sb * 2 + 1;
            const int c_sb = col0 + n0 + sb * 16;
            emit_nvfp4_sb(j_lo, c_sb,
                          silu_f32(acc_g[mi][nt0][0] * g_lo, acc_u[mi][nt0][0] * u_lo),
                          silu_f32(acc_g[mi][nt0][1] * g_lo, acc_u[mi][nt0][1] * u_lo),
                          silu_f32(acc_g[mi][nt1][0] * g_lo, acc_u[mi][nt1][0] * u_lo),
                          silu_f32(acc_g[mi][nt1][1] * g_lo, acc_u[mi][nt1][1] * u_lo));
            emit_nvfp4_sb(j_hi, c_sb,
                          silu_f32(acc_g[mi][nt0][2] * g_hi, acc_u[mi][nt0][2] * u_hi),
                          silu_f32(acc_g[mi][nt0][3] * g_hi, acc_u[mi][nt0][3] * u_hi),
                          silu_f32(acc_g[mi][nt1][2] * g_hi, acc_u[mi][nt1][2] * u_hi),
                          silu_f32(acc_g[mi][nt1][3] * g_hi, acc_u[mi][nt1][3] * u_hi));
        }
    }
}

// ============================================================================
// Prefill Grouped MoE V4: Down Projection + Coalesced SMEM-Staged v4.f32 Reduce
// BM = 128 jobs (2x weight reuse!), BN = 128 cols, BK = 128, 36 KB SMEM (2 CTAs/SM)
// ============================================================================
__global__ void __launch_bounds__(256, 2) nvfp4_dual_down_mma(
        const char *__restrict__ down_gpu, RingSegs down_ring,
        const float *__restrict__ down_sc2,
        int K, int N, size_t expert_bytes,
        int cap_l, int loc_lo, int loc_hi, int ring_loc_base,
        const int *__restrict__ dual_map,
        const uint8_t *__restrict__ mid_nib, const uint8_t *__restrict__ mid_sc,
        const float *__restrict__ mid_sc2,
        const DualTile *__restrict__ tiles, const int *__restrict__ sorted_jobs,
        const float *__restrict__ route_weights, int top,
        float *__restrict__ output) {

    const DualTile tile = tiles[blockIdx.y];
    if (tile.count <= 0) return;
    const int loc = dual_map[tile.expert];
    if (loc < loc_lo || loc >= loc_hi) return;

    const uint8_t *d_base = nvfp4_resolve_expert(down_gpu, down_ring, loc, cap_l, ring_loc_base, expert_bytes);
    if (!d_base) return;

    const int col0 = int(blockIdx.x) * 128;
    if (col0 >= N) return;

    const int K2  = K >> 1;
    const int K16 = K >> 4;
    const uint8_t *d_nib_all = d_base;
    const uint8_t *d_sc_all  = d_base + size_t(N) * K2;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_warp = warp >> 1; // 0..3 (32 jobs = 2 x m16)
    const int n_warp = warp & 1;  // 0..1 (64 cols = 8 x n8)

    // Union mainloop SMEM (36 KB) with 2-pass epilogue coalescing buffer (32 KB) -> fits 2 CTAs/SM!
    __shared__ union {
        struct {
            alignas(16) uint32_t sA_nib[2][128][16];
            alignas(16) uint32_t sB_nib[2][128][16];
            alignas(16) uint32_t sA_sc[2][128][2];
            alignas(16) uint32_t sB_sc[2][128][2];
        } ml;
        alignas(16) float s_out[64][128];
    } smem;
    __shared__ int s_job[128];
    __shared__ int s_tok[128];

    if (tid < 128) {
        if (tid < tile.count) {
            const int job = sorted_jobs[tile.offset + tid];
            s_job[tid] = job;
            s_tok[tid] = job / top;
        } else {
            s_job[tid] = -1;
            s_tok[tid] = -1;
        }
    }
    __syncthreads();

    auto load_stage = [&](int stage, int k0) {
        const int r = tid >> 2; // 0..63
        const int c = tid & 3;
        const int sc_col = nvfp4_swz_u4(r, c);

        #pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int ar = r + bi * 64;
            const int job = s_job[ar];
            uint4 *dstA = reinterpret_cast<uint4 *>(smem.ml.sA_nib[stage][ar]) + sc_col;
            if (job >= 0) {
                nvfp4_cp_async_16(dstA, reinterpret_cast<const uint4 *>(mid_nib + size_t(job) * K2 + (k0 >> 1)) + c);
            } else {
                *dstA = make_uint4(0, 0, 0, 0);
            }

            const int br = ar;
            const int gr = col0 + br;
            uint4 *dstB = reinterpret_cast<uint4 *>(smem.ml.sB_nib[stage][br]) + sc_col;
            if (gr < N) {
                nvfp4_cp_async_16(dstB, reinterpret_cast<const uint4 *>(d_nib_all + size_t(gr) * K2 + (k0 >> 1)) + c);
            } else {
                *dstB = make_uint4(0, 0, 0, 0);
            }
        }

        if (tid < 128) {
            const int j = s_job[tid];
            if (j >= 0)
                nvfp4_cp_async_8(smem.ml.sA_sc[stage][tid], mid_sc + size_t(j) * K16 + (k0 >> 4));
            else
                *reinterpret_cast<uint2 *>(smem.ml.sA_sc[stage][tid]) = make_uint2(0, 0);
        } else {
            const int br = tid - 128;
            const int gr = col0 + br;
            if (gr < N)
                nvfp4_cp_async_8(smem.ml.sB_sc[stage][br], d_sc_all + size_t(gr) * K16 + (k0 >> 4));
            else
                *reinterpret_cast<uint2 *>(smem.ml.sB_sc[stage][br]) = make_uint2(0, 0);
        }
    };

    const int n_steps = K >> 7;
    load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif

    float acc[2][8][4] = {};
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;
    const int m_base = m_warp * 32;
    const int n0 = n_warp * 64;
    const int a_ld_sub = lane & 15;
    const int a_ld_u4_off = (lane >> 4);
    const int b_ld_sub = lane & 7;
    const int b_ld_u4_off = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
            load_stage(nxt, (step + 1) << 7);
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

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            const int k_u4_base = ks * 2;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            uint32_t sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m0 = m_base + mi * 16;
                const int a_ld_row = m0 + a_ld_sub;
                const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(
                    reinterpret_cast<const uint4 *>(smem.ml.sA_nib[cur][a_ld_row]) + nvfp4_swz_u4(a_ld_row, k_u4_base + a_ld_u4_off)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0[mi]), "=r"(a1[mi]), "=r"(a2[mi]), "=r"(a3[mi]) : "r"(ap));
                const int r_lo = m0 + group_id;
                const int r_hi = m0 + group_id + 8;
                sfa[mi] = 0u;
                if (tid_in_group == 0)      sfa[mi] = smem.ml.sA_sc[cur][r_lo][ks];
                else if (tid_in_group == 1) sfa[mi] = smem.ml.sA_sc[cur][r_hi][ks];
            }

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int b_row = n0 + nt * 8 + b_ld_sub;
                const int b_col = nvfp4_swz_u4(b_row, k_u4_base + b_ld_u4_off);
                uint32_t b0, b1;
                const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(
                    reinterpret_cast<const uint4 *>(smem.ml.sB_nib[cur][b_row]) + b_col));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b0), "=r"(b1) : "r"(bp));
                const int ncol = n0 + nt * 8 + group_id;
                const uint32_t sfb = (tid_in_group == 0) ? smem.ml.sB_sc[cur][ncol][ks] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
                        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
                        : "=f"(acc[mi][nt][0]), "=f"(acc[mi][nt][1]), "=f"(acc[mi][nt][2]), "=f"(acc[mi][nt][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]),
                          "r"(b0), "r"(b1),
                          "f"(acc[mi][nt][0]), "f"(acc[mi][nt][1]), "f"(acc[mi][nt][2]), "f"(acc[mi][nt][3]),
                          "r"(sfa[mi]), "h"(uint16_t(0)), "h"(uint16_t(0)),
                          "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0))
                    );
                }
            }
#else
            const int kbase = ks * 8;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m0 = m_base + mi * 16;
                const int r_lo = m0 + group_id;
                const int r_hi = m0 + group_id + 8;
                const uint32_t sc_a0 = smem.ml.sA_sc[cur][r_lo][ks], sc_a1 = smem.ml.sA_sc[cur][r_hi][ks];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c0 = n0 + nt * 8 + tid_in_group * 2;
                    const int c1 = c0 + 1;
                    const uint32_t sc_b0 = smem.ml.sB_sc[cur][c0][ks], sc_b1 = smem.ml.sB_sc[cur][c1][ks];
                    for (int kg = 0; kg < 4; ++kg) {
                        const float sa0 = nvfp4_e4m3_to_f32((sc_a0 >> (kg*8)) & 0xFFu);
                        const float sa1 = nvfp4_e4m3_to_f32((sc_a1 >> (kg*8)) & 0xFFu);
                        const float sb0 = nvfp4_e4m3_to_f32((sc_b0 >> (kg*8)) & 0xFFu);
                        const float sb1 = nvfp4_e4m3_to_f32((sc_b1 >> (kg*8)) & 0xFFu);
                        float d00=0,d01=0,d10=0,d11=0;
                        for (int w = 0; w < 2; ++w) {
                            const int uw = kbase + kg * 2 + w;
                            uint32_t wa0 = smem.ml.sA_nib[cur][r_lo][nvfp4_swz_u32(r_lo, uw)];
                            uint32_t wa1 = smem.ml.sA_nib[cur][r_hi][nvfp4_swz_u32(r_hi, uw)];
                            uint32_t wb0 = smem.ml.sB_nib[cur][c0][nvfp4_swz_u32(c0, uw)];
                            uint32_t wb1 = smem.ml.sB_nib[cur][c1][nvfp4_swz_u32(c1, uw)];
                            for (int n = 0; n < 8; ++n) {
                                const float fa0 = nvfp4_e2m1_lut((wa0 >> (n*4)) & 15u);
                                const float fa1 = nvfp4_e2m1_lut((wa1 >> (n*4)) & 15u);
                                const float fb0 = nvfp4_e2m1_lut((wb0 >> (n*4)) & 15u);
                                const float fb1 = nvfp4_e2m1_lut((wb1 >> (n*4)) & 15u);
                                d00 += fa0*fb0; d01 += fa0*fb1; d10 += fa1*fb0; d11 += fa1*fb1;
                            }
                        }
                        acc[mi][nt][0] += d00*(sa0*sb0); acc[mi][nt][1] += d01*(sa0*sb1);
                        acc[mi][nt][2] += d10*(sa1*sb0); acc[mi][nt][3] += d11*(sa1*sb1);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }

    const float dsc2 = down_sc2[tile.expert];
    const int gc = col0 + lane * 4;
    const int n_passes = (tile.count > 64) ? 2 : 1;
    for (int pass = 0; pass < n_passes; ++pass) {
        const int r_off = pass * 64;
        if ((m_warp >> 1) == pass) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int local_m0 = (m_warp & 1) * 32 + mi * 16;
                const int r_lo = r_off + local_m0 + group_id;
                const int r_hi = r_off + local_m0 + group_id + 8;
                const int j_lo = s_job[r_lo];
                const int j_hi = s_job[r_hi];
                const float w_lo = j_lo >= 0 ? ((mid_sc2 ? mid_sc2[j_lo] : 1.0f) * dsc2 * route_weights[j_lo]) : 0.0f;
                const float w_hi = j_hi >= 0 ? ((mid_sc2 ? mid_sc2[j_hi] : 1.0f) * dsc2 * route_weights[j_hi]) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int lc = n0 + nt * 8 + tid_in_group * 2;
                    *reinterpret_cast<float2 *>(&smem.s_out[local_m0 + group_id][lc]) =
                        make_float2(acc[mi][nt][0] * w_lo, acc[mi][nt][1] * w_lo);
                    *reinterpret_cast<float2 *>(&smem.s_out[local_m0 + group_id + 8][lc]) =
                        make_float2(acc[mi][nt][2] * w_hi, acc[mi][nt][3] * w_hi);
                }
            }
        }
        __syncthreads();
        const int pass_rows = min(64, tile.count - r_off);
        if (gc + 3 < N) {
            for (int lr = warp; lr < pass_rows; lr += 8) {
                const int tok = s_tok[r_off + lr];
                const float4 v = *reinterpret_cast<const float4 *>(&smem.s_out[lr][lane * 4]);
                float *dst = output + size_t(tok) * N + gc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                             :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                atomicAdd(dst + 0, v.x);
                atomicAdd(dst + 1, v.y);
                atomicAdd(dst + 2, v.z);
                atomicAdd(dst + 3, v.w);
#endif
            }
        } else if (gc < N) {
            for (int lr = warp; lr < pass_rows; lr += 8) {
                const int tok = s_tok[r_off + lr];
                for (int k = 0; k < 4 && gc + k < N; ++k) {
                    atomicAdd(&output[size_t(tok) * N + gc + k], smem.s_out[lr][lane * 4 + k]);
                }
            }
        }
        if (pass + 1 < n_passes) __syncthreads();
    }
}

// ============================================================================

// ============================================================================
// High-ILP Direct-Register NVFP4 Decode MoE (M = 1..16, ZERO plan kernel, ZERO memset):
//   1. nvfp4_decode_gate_up_v2_kernel:
//        - blockIdx.y == 0 zeroes output[] in parallel (0 extra kernel launch!)
//        - 2x K-unrolled __ldg prefetches both halves of K in flight simultaneously
//        - writes FP16 SwiGLU activation to mid_h (2x less DRAM/L2 traffic)
//   2. nvfp4_decode_down_v2_kernel:
//        - grid = (N / 32, count) -> 512 CTAs at M=1 (3 waves on 170 SMs!) and 3072 at M=6
//        - 1 KB SMEM for mid_h[job] -> max occupancy (6+ CTAs/SM), L2 reuses hot experts at 5+ TB/s
//        - 2 rows per 16-lane subwarp (2x ILP) + fire-and-forget red.relaxed.gpu.global.add.f32
// ============================================================================
__global__ void __launch_bounds__(256, 6) nvfp4_decode_gate_up_v2_kernel(
        const char *__restrict__ gate_gpu, const char *__restrict__ up_gpu,
        const float *__restrict__ gate_sc2, const float *__restrict__ up_sc2,
        int K, int N, size_t expert_bytes,
        const float *__restrict__ x,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        int top, int n_out_floats,
        __half *__restrict__ mid_h,
        float *__restrict__ output,
        const int *__restrict__ active_rows = nullptr) {

    pdl_wait();
    const int tid = int(threadIdx.x);
    const int job = int(blockIdx.y);

    // Zero output[] using the grid.x CTAs of job == 0 (completely free, zero extra launch!).
    if (output && job == 0) {
        const int n4 = n_out_floats >> 2;
        const int stride4 = int(gridDim.x) * 256;
        float4 *out4 = reinterpret_cast<float4 *>(output);
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int idx = int(blockIdx.x) * 256 + tid; idx < n4; idx += stride4) {
            out4[idx] = z;
        }
    }

    if (active_rows) {
        const int live = max(1, *active_rows);
        if (job >= live * top) {
            pdl_launch_dependents();
            return;
        }
    }
    const int raw_exp = raw_ids[job];
    const int slot = active_slots ? active_slots[job] : raw_exp;
    if (slot < 0) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ __half2 s_x[]; // K/2 __half2s (4 KB for K=2048, 5 KB for K=2560)
    const int tok = job / top;
    const float4 *x_src4 = reinterpret_cast<const float4 *>(x + size_t(tok) * K);
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = x_src4[i];
        s_x[2 * i + 0] = __floats2half2_rn(v.x, v.y);
        s_x[2 * i + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= N) return;

    const int K2  = K >> 1;
    const int K32 = K >> 5;
    const uint8_t *g_base = reinterpret_cast<const uint8_t *>(gate_gpu + size_t(slot) * expert_bytes);
    const uint8_t *u_base = reinterpret_cast<const uint8_t *>(up_gpu   + size_t(slot) * expert_bytes);
    const uint4    *g_nib = reinterpret_cast<const uint4 *>(g_base + size_t(row) * K2);
    const uint16_t *g_sc  = reinterpret_cast<const uint16_t *>(g_base + size_t(N) * K2 + size_t(row) * (K >> 4));
    const uint4    *u_nib = reinterpret_cast<const uint4 *>(u_base + size_t(row) * K2);
    const uint16_t *u_sc  = reinterpret_cast<const uint16_t *>(u_base + size_t(N) * K2 + size_t(row) * (K >> 4));

    float sum_g = 0.0f, sum_u = 0.0f;
    for (int p = lane; p < K32; p += 32) {
        const __half2 *x16 = s_x + (p << 4);
        const uint4    gn = __ldg(g_nib + p);
        const uint16_t gs = __ldg(g_sc  + p);
        const uint4    un = __ldg(u_nib + p);
        const uint16_t us = __ldg(u_sc  + p);
        sum_g += nvfp4_dot_pair32_f16(gn, gs, x16);
        sum_u += nvfp4_dot_pair32_f16(un, us, x16);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
        sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
    }
    pdl_launch_dependents();
    if (lane == 0) {
        const float gv = sum_g * gate_sc2[raw_exp];
        const float uv = sum_u * up_sc2[raw_exp];
        const float silu = gv / (1.0f + __expf(-gv));
        mid_h[size_t(job) * N + row] = __float2half_rn(silu * uv);
    }
}

__global__ void __launch_bounds__(256, 6) nvfp4_decode_down_v2_kernel(
        const char *__restrict__ down_gpu, const float *__restrict__ down_sc2,
        int K, int N, size_t expert_bytes,
        const __half *__restrict__ mid_h,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        const float *__restrict__ route_weights, int top,
        float *__restrict__ output,
        const int *__restrict__ active_rows = nullptr) {

    pdl_wait();
    const int job = int(blockIdx.y);
    if (active_rows && job >= max(1, *active_rows) * top) return;
    const int raw_exp = raw_ids[job];
    const int slot = active_slots ? active_slots[job] : raw_exp;
    if (slot < 0) return;

    extern __shared__ __half2 s_mid[]; // K/2 __half2s (1 KB for K=512, 1.25 KB for K=640!)
    const int tid = int(threadIdx.x);
    const int K_u4 = K >> 3; // 64 uint4 for K=512
    const uint4 *src4 = reinterpret_cast<const uint4 *>(mid_h + size_t(job) * K);
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_mid);
    for (int i = tid; i < K_u4; i += 256) {
        dst4[i] = src4[i];
    }
    __syncthreads();

    // 16 sub-warps of 16 lanes, 2 output rows per sub-warp -> 32 output rows per CTA!
    const int sub_warp = tid >> 4; // 0..15
    const int lane16   = tid & 15; // 0..15
    const int row0 = int(blockIdx.x) * 32 + sub_warp;
    const int row1 = row0 + 16;

    const int K2  = K >> 1;
    const int K32 = K >> 5; // 16 for K=512 -> 1 iteration!
    const uint8_t *d_base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(slot) * expert_bytes);
    const uint8_t *sc_base = d_base + size_t(N) * K2;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (row1 < N) {
        const uint4    *nib0 = reinterpret_cast<const uint4 *>(d_base + size_t(row0) * K2);
        const uint16_t *sc0  = reinterpret_cast<const uint16_t *>(sc_base + size_t(row0) * (K >> 4));
        const uint4    *nib1 = reinterpret_cast<const uint4 *>(d_base + size_t(row1) * K2);
        const uint16_t *sc1  = reinterpret_cast<const uint16_t *>(sc_base + size_t(row1) * (K >> 4));
        for (int p = lane16; p < K32; p += 16) {
            const uint4    n0 = __ldg(nib0 + p);
            const uint16_t s0 = __ldg(sc0  + p);
            const uint4    n1 = __ldg(nib1 + p);
            const uint16_t s1 = __ldg(sc1  + p);
            const __half2 *m16 = s_mid + (p << 4);
            acc0 += nvfp4_dot_pair32_f16(n0, s0, m16);
            acc1 += nvfp4_dot_pair32_f16(n1, s1, m16);
        }
    } else if (row0 < N) {
        const uint4    *nib0 = reinterpret_cast<const uint4 *>(d_base + size_t(row0) * K2);
        const uint16_t *sc0  = reinterpret_cast<const uint16_t *>(sc_base + size_t(row0) * (K >> 4));
        for (int p = lane16; p < K32; p += 16) {
            acc0 += nvfp4_dot_pair32_f16(__ldg(nib0 + p), __ldg(sc0 + p), s_mid + (p << 4));
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off, 16);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off, 16);
    }

    pdl_launch_dependents();
    if (lane16 == 0) {
        const int tok = job / top;
        const float w = down_sc2[raw_exp] * route_weights[job];
        auto add_out = [&](int r, float val) {
            float *dst = output + size_t(tok) * N + r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(dst), "f"(val) : "memory");
#else
            atomicAdd(dst, val);
#endif
        };
        if (row0 < N) add_out(row0, acc0 * w);
        if (row1 < N) add_out(row1, acc1 * w);
    }
}


// Copy x and raw_ids into Split-owned buffers on the main stream before forking
// NVFP4 resident experts onto resident_branch.stream so ggml_gallocr can safely
// reuse the input activation/route buffers during concurrent Shared FFN execution.

// Deterministic, zero-atomic NVFP4 decode down projection:
//   - Grid: (ceil(N/16), rows) -> 16 output rows per CTA (1 row per 16-lane sub-warp), 256 threads
//   - Loads s_mid[top][K] (8 KB for top=8, K=512) once per token CTA -> 6+ CTAs/SM
//   - Loops k = 0..top-1 in strict fixed order with 1-stage global prefetch for K=512 (K32=16)
//   - Single 4-step shuffle after all experts + direct store (ZERO atomics, ZERO stack spill, 100% bit-deterministic!)

// Multi-expert-per-CTA NVFP4 gate+up kernel:
//   - Grid: (ceil(N/8), rows * 2) -> each CTA handles 4 experts of 1 token (half of top=8)
//   - Converts s_x[K] (4 KB) ONCE per 4 experts (4x less x conversion + 4x fewer CTAs!)
//   - At live=4: 64*8 = 512 CTAs = 3.01 waves on 170 SMs (99.6% SM utilization!)
__global__ void __launch_bounds__(256, 4) nvfp4_decode_gate_up_v3_kernel(
        const char *__restrict__ gate_gpu, const char *__restrict__ up_gpu,
        const float *__restrict__ gate_sc2, const float *__restrict__ up_sc2,
        int K, int N, size_t expert_bytes,
        const float *__restrict__ x,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        int top,
        __half *__restrict__ mid_h,
        const int *__restrict__ active_rows = nullptr) {

    pdl_wait();
    const int tid = int(threadIdx.x);
    const int tok = int(blockIdx.y) >> 1;
    const int half_idx = int(blockIdx.y) & 1;
    if (active_rows && tok >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }

    const int half_top = (top + 1) >> 1;
    const int k_begin = half_idx * half_top;
    const int k_end = min(top, k_begin + half_top);
    if (k_begin >= k_end) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ __half2 s_x[]; // K/2 __half2s (4 KB for K=2048)
    const float4 *x_src4 = reinterpret_cast<const float4 *>(x + size_t(tok) * K);
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = x_src4[i];
        s_x[2 * i + 0] = __floats2half2_rn(v.x, v.y);
        s_x[2 * i + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= N) {
        pdl_launch_dependents();
        return;
    }

    const int K2  = K >> 1;
    const int K32 = K >> 5;
    const size_t row_nib = size_t(row) * K2;
    const size_t row_sc  = size_t(N) * K2 + size_t(row) * (K >> 4);

    for (int k = k_begin; k < k_end; ++k) {
        const int job = tok * top + k;
        const int raw_exp = raw_ids[job];
        const int slot = active_slots ? active_slots[job] : raw_exp;
        if (slot < 0) continue;

        const uint8_t *g_base = reinterpret_cast<const uint8_t *>(gate_gpu + size_t(slot) * expert_bytes);
        const uint8_t *u_base = reinterpret_cast<const uint8_t *>(up_gpu   + size_t(slot) * expert_bytes);
        const uint4    *g_nib = reinterpret_cast<const uint4 *>(g_base + row_nib);
        const uint16_t *g_sc  = reinterpret_cast<const uint16_t *>(g_base + row_sc);
        const uint4    *u_nib = reinterpret_cast<const uint4 *>(u_base + row_nib);
        const uint16_t *u_sc  = reinterpret_cast<const uint16_t *>(u_base + row_sc);

        float sum_g = 0.0f, sum_u = 0.0f;
        for (int p = lane; p < K32; p += 32) {
            const __half2 *x16 = s_x + (p << 4);
            const uint4    gn = __ldg(g_nib + p);
            const uint16_t gs = __ldg(g_sc  + p);
            const uint4    un = __ldg(u_nib + p);
            const uint16_t us = __ldg(u_sc  + p);
            sum_g += nvfp4_dot_pair32_f16(gn, gs, x16);
            sum_u += nvfp4_dot_pair32_f16(un, us, x16);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off);
            sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off);
        }
        if (lane == 0) {
            const float gv = sum_g * gate_sc2[raw_exp];
            const float uv = sum_u * up_sc2[raw_exp];
            const float silu = gv / (1.0f + __expf(-gv));
            mid_h[size_t(job) * N + row] = __float2half_rn(silu * uv);
        }
    }
    pdl_launch_dependents();
}

// v4: 16-lane sub-warp (16 rows/CTA), 2 experts/CTA, software-pipelined K-loop.
// Eliminates 50% tail-lane idleness on K=2560 (K32=80=5x16) and doubles CTA parallelism on 110 SMs.
__device__ __forceinline__ bool nvfp4_slot_is_pending(int slot, const ExpertTransfer *pending, int n_pend) {
    for (int i = 0; i < n_pend; ++i) {
        if (pending[i].slot == slot) return true;
    }
    return false;
}

__global__ void __launch_bounds__(256, 4) nvfp4_decode_gate_up_v4_kernel(
        const char *__restrict__ gate_gpu, const char *__restrict__ up_gpu,
        const float *__restrict__ gate_sc2, const float *__restrict__ up_sc2,
        int K, int N, size_t expert_bytes,
        const float *__restrict__ x,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        int top, int k_chunks,
        __half *__restrict__ mid_h,
        const int *__restrict__ active_rows = nullptr,
        const ExpertTransfer *__restrict__ pending = nullptr,
        const int *__restrict__ pending_count = nullptr,
        int phase = 0) {

    pdl_wait();
    const int n_pend = (phase != 0 && pending_count) ? *pending_count : 0;
    if (phase == 2 && n_pend == 0) {
        pdl_launch_dependents();
        return;
    }
    const int tid = int(threadIdx.x);
    const int tok = int(blockIdx.y) / k_chunks;
    const int chunk_idx = int(blockIdx.y) - tok * k_chunks;
    if (active_rows && tok >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }
    const int k_begin = chunk_idx * 2;
    const int k_end = min(top, k_begin + 2);
    if (k_begin >= k_end) {
        pdl_launch_dependents();
        return;
    }

    int c_raw[2] = {-1, -1};
    int c_slot[2] = {-1, -1};
    bool any_work = false;
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        const int k = k_begin + ki;
        if (k >= k_end) continue;
        const int job = tok * top + k;
        const int raw_exp = raw_ids[job];
        int slot = active_slots ? active_slots[job] : raw_exp;
        if (slot >= 0 && phase != 0 && pending && n_pend > 0) {
            const bool is_p = nvfp4_slot_is_pending(slot, pending, n_pend);
            if ((phase == 1) == is_p) slot = -1;
        }
        c_raw[ki] = raw_exp;
        c_slot[ki] = slot;
        if (slot >= 0) any_work = true;
    }
    if (!any_work) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ __half2 s_x[]; // K/2 __half2s
    const float4 *x_src4 = reinterpret_cast<const float4 *>(x + size_t(tok) * K);
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = x_src4[i];
        s_x[2 * i + 0] = __floats2half2_rn(v.x, v.y);
        s_x[2 * i + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int sub_warp = tid >> 4; // 0..15
    const int lane16   = tid & 15; // 0..15
    const int row = int(blockIdx.x) * 16 + sub_warp;
    if (row >= N) {
        pdl_launch_dependents();
        return;
    }

    const int K2  = K >> 1;
    const int K32 = K >> 5;
    const size_t row_nib = size_t(row) * K2;
    const size_t row_sc  = size_t(N) * K2 + size_t(row) * (K >> 4);

    for (int ki = 0; ki < 2; ++ki) {
        const int slot = c_slot[ki];
        if (slot < 0) continue;
        const int k = k_begin + ki;
        const int job = tok * top + k;
        const int raw_exp = c_raw[ki];

        const uint8_t *g_base = reinterpret_cast<const uint8_t *>(gate_gpu + size_t(slot) * expert_bytes);
        const uint8_t *u_base = reinterpret_cast<const uint8_t *>(up_gpu   + size_t(slot) * expert_bytes);
        const uint4    *g_nib = reinterpret_cast<const uint4 *>(g_base + row_nib);
        const uint16_t *g_sc  = reinterpret_cast<const uint16_t *>(g_base + row_sc);
        const uint4    *u_nib = reinterpret_cast<const uint4 *>(u_base + row_nib);
        const uint16_t *u_sc  = reinterpret_cast<const uint16_t *>(u_base + row_sc);

        float sum_g = 0.0f, sum_u = 0.0f;
        uint4    gn = __ldg(g_nib + lane16);
        uint16_t gs = __ldg(g_sc  + lane16);
        uint4    un = __ldg(u_nib + lane16);
        uint16_t us = __ldg(u_sc  + lane16);
        for (int p = lane16; p < K32; p += 16) {
            const int pn = p + 16;
            uint4 gn_n{}, un_n{};
            uint16_t gs_n = 0, us_n = 0;
            if (pn < K32) {
                gn_n = __ldg(g_nib + pn);
                gs_n = __ldg(g_sc  + pn);
                un_n = __ldg(u_nib + pn);
                us_n = __ldg(u_sc  + pn);
            }
            const __half2 *x16 = s_x + (p << 4);
            sum_g += nvfp4_dot_pair32_f16(gn, gs, x16);
            sum_u += nvfp4_dot_pair32_f16(un, us, x16);
            gn = gn_n; gs = gs_n; un = un_n; us = us_n;
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off, 16);
            sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off, 16);
        }
        if (lane16 == 0) {
            const float gv = sum_g * gate_sc2[raw_exp];
            const float uv = sum_u * up_sc2[raw_exp];
            const float silu = gv / (1.0f + __expf(-gv));
            mid_h[size_t(job) * N + row] = __float2half_rn(silu * uv);
        }
    }
    pdl_launch_dependents();
}

// 16 rows/CTA (128 threads = 8 sub-warps x 2 rows, dim3((N+15)/16, rows))
// + specialized K32=20 & Hit-Before-Demand phases (phase=0 all, 1 hits, 2 misses).
__global__ void __launch_bounds__(128, 4) nvfp4_decode_down_det_kernel(
        const char *__restrict__ down_gpu, const float *__restrict__ down_sc2,
        int K, int N, size_t expert_bytes,
        const __half *__restrict__ mid_h,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        const float *__restrict__ route_weights, int top,
        float *__restrict__ output,
        const int *__restrict__ active_rows = nullptr,
        const ExpertTransfer *__restrict__ pending = nullptr,
        const int *__restrict__ pending_count = nullptr,
        int phase = 0) {

    pdl_wait();
    const int n_pend = (phase != 0 && pending_count) ? *pending_count : 0;
    if (phase == 2 && n_pend == 0) {
        pdl_launch_dependents();
        return;
    }
    const int tok = int(blockIdx.y);
    if (active_rows && tok >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ __half2 s_mid[]; // top * (K/2) __half2s
    __shared__ int   s_slot[16];
    __shared__ float s_w[16];
    __shared__ int   s_any;

    const int tid = int(threadIdx.x);
    const int job0 = tok * top;
    if (tid == 0) s_any = 0;
    __syncthreads();
    if (tid < top) {
        const int job = job0 + tid;
        const int raw_exp = raw_ids[job];
        int slot = active_slots ? active_slots[job] : raw_exp;
        if (slot >= 0 && phase != 0 && pending && n_pend > 0) {
            const bool is_p = nvfp4_slot_is_pending(slot, pending, n_pend);
            if ((phase == 1) == is_p) slot = -1;
        }
        s_slot[tid] = slot;
        s_w[tid] = (slot >= 0) ? (down_sc2[raw_exp] * route_weights[job]) : 0.0f;
        if (slot >= 0) atomicOr(&s_any, 1);
    }
    __syncthreads();
    if (phase == 2 && s_any == 0) {
        pdl_launch_dependents();
        return;
    }

    if (s_any) {
        const int row_u4 = K >> 3;
        if (phase == 2) {
            for (int k = 0; k < top; ++k) {
                if (s_slot[k] < 0) continue;
                const uint4 *src4 = reinterpret_cast<const uint4 *>(mid_h + size_t(job0 + k) * K);
                uint4 *dst4 = reinterpret_cast<uint4 *>(s_mid + size_t(k) * (K >> 1));
                for (int i = tid; i < row_u4; i += 128) dst4[i] = src4[i];
            }
        } else {
            const int total_u4 = (top * K) >> 3;
            const uint4 *src4 = reinterpret_cast<const uint4 *>(mid_h + size_t(job0) * K);
            uint4 *dst4 = reinterpret_cast<uint4 *>(s_mid);
            for (int i = tid; i < total_u4; i += 128) dst4[i] = src4[i];
        }
    }
    __syncthreads();

    const int sub_warp = tid >> 4; // 0..7
    const int lane16   = tid & 15; // 0..15
    const int row0 = int(blockIdx.x) * 16 + sub_warp;
    const int row1 = row0 + 8;
    if (row0 >= N) {
        pdl_launch_dependents();
        return;
    }

    const int K2  = K >> 1;
    const int K32 = K >> 5;
    const size_t r0_nib = size_t(row0) * K2;
    const size_t r0_sc  = size_t(N) * K2 + size_t(row0) * (K >> 4);
    const size_t r1_nib = size_t(row1) * K2;
    const size_t r1_sc  = size_t(N) * K2 + size_t(row1) * (K >> 4);

    float tot0 = 0.0f, tot1 = 0.0f;
    if (s_any) {
        if (K32 == 16 && row1 < N) {
            for (int k = 0; k < top; ++k) {
                const int slot = s_slot[k];
                if (slot < 0) continue;
                const uint8_t *base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(slot) * expert_bytes);
                const uint4    n0 = __ldg(reinterpret_cast<const uint4 *>(base + r0_nib) + lane16);
                const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t *>(base + r0_sc) + lane16);
                const uint4    n1 = __ldg(reinterpret_cast<const uint4 *>(base + r1_nib) + lane16);
                const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t *>(base + r1_sc) + lane16);
                const __half2 *m16 = s_mid + size_t(k) * 256 + (lane16 << 4);
                const float wk = s_w[k];
                tot0 = fmaf(nvfp4_dot_pair32_f16(n0, s0, m16), wk, tot0);
                tot1 = fmaf(nvfp4_dot_pair32_f16(n1, s1, m16), wk, tot1);
            }
        } else if (K32 == 20 && row1 < N) {
            const bool has_hi = (lane16 < 4);
            for (int k = 0; k < top; ++k) {
                const int slot = s_slot[k];
                if (slot < 0) continue;
                const uint8_t *base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(slot) * expert_bytes);
                const uint4    *p0n = reinterpret_cast<const uint4 *>(base + r0_nib);
                const uint16_t *p0s = reinterpret_cast<const uint16_t *>(base + r0_sc);
                const uint4    *p1n = reinterpret_cast<const uint4 *>(base + r1_nib);
                const uint16_t *p1s = reinterpret_cast<const uint16_t *>(base + r1_sc);
                const uint4    n0 = __ldg(p0n + lane16);
                const uint16_t s0 = __ldg(p0s + lane16);
                const uint4    n1 = __ldg(p1n + lane16);
                const uint16_t s1 = __ldg(p1s + lane16);
                uint4 n0h{}, n1h{};
                uint16_t s0h = 0, s1h = 0;
                if (has_hi) {
                    n0h = __ldg(p0n + lane16 + 16);
                    s0h = __ldg(p0s + lane16 + 16);
                    n1h = __ldg(p1n + lane16 + 16);
                    s1h = __ldg(p1s + lane16 + 16);
                }
                const __half2 *mk = s_mid + size_t(k) * 320;
                const __half2 *m0 = mk + (lane16 << 4);
                float a0 = nvfp4_dot_pair32_f16(n0, s0, m0);
                float a1 = nvfp4_dot_pair32_f16(n1, s1, m0);
                if (has_hi) {
                    const __half2 *m1 = mk + ((lane16 + 16) << 4);
                    a0 += nvfp4_dot_pair32_f16(n0h, s0h, m1);
                    a1 += nvfp4_dot_pair32_f16(n1h, s1h, m1);
                }
                const float wk = s_w[k];
                tot0 = fmaf(a0, wk, tot0);
                tot1 = fmaf(a1, wk, tot1);
            }
        } else {
            for (int k = 0; k < top; ++k) {
                const int slot = s_slot[k];
                if (slot < 0) continue;
                const uint8_t *base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(slot) * expert_bytes);
                const __half2 *mk = s_mid + size_t(k) * (K >> 1);
                const float wk = s_w[k];
                float a0 = 0.0f, a1 = 0.0f;
                for (int p = lane16; p < K32; p += 16) {
                    const uint4    n0 = __ldg(reinterpret_cast<const uint4 *>(base + r0_nib) + p);
                    const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t *>(base + r0_sc) + p);
                    const __half2 *m16 = mk + (p << 4);
                    a0 += nvfp4_dot_pair32_f16(n0, s0, m16);
                    if (row1 < N) {
                        const uint4    n1 = __ldg(reinterpret_cast<const uint4 *>(base + r1_nib) + p);
                        const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t *>(base + r1_sc) + p);
                        a1 += nvfp4_dot_pair32_f16(n1, s1, m16);
                    }
                }
                tot0 = fmaf(a0, wk, tot0);
                tot1 = fmaf(a1, wk, tot1);
            }
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tot0 += __shfl_down_sync(0xFFFFFFFFu, tot0, off, 16);
        tot1 += __shfl_down_sync(0xFFFFFFFFu, tot1, off, 16);
    }

    pdl_launch_dependents();
    if (lane16 == 0) {
        if (phase == 2) {
            output[size_t(tok) * N + row0] += tot0;
            if (row1 < N) output[size_t(tok) * N + row1] += tot1;
        } else {
            output[size_t(tok) * N + row0] = tot0;
            if (row1 < N) output[size_t(tok) * N + row1] = tot1;
        }
    }
}

__global__ void nvfp4_copy_decode_inputs_kernel(
        const float *__restrict__ x_src, float *__restrict__ x_dst, int n_x,
        const int *__restrict__ ids_src, int *__restrict__ ids_dst,
        const float *__restrict__ w_src, float *__restrict__ w_dst, int n_ids) {
    const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int stride = int(gridDim.x) * int(blockDim.x);
    const int n_x4 = n_x >> 2;
    const float4 *xs4 = reinterpret_cast<const float4 *>(x_src);
    float4 *xd4 = reinterpret_cast<float4 *>(x_dst);
    for (int i = tid; i < n_x4; i += stride) xd4[i] = xs4[i];
    for (int i = (n_x4 << 2) + tid; i < n_x; i += stride) x_dst[i] = x_src[i];
    for (int i = tid; i < n_ids; i += stride) {
        ids_dst[i] = ids_src[i];
        if (w_src && w_dst) w_dst[i] = w_src[i];
    }
}


} // namespace qwenedge::native
