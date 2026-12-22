#pragma once

#include "../pdl.cuh"
#include "dense_int8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace qwenedge::native::hc_fused {

constexpr int kMaxTokens = 8;
constexpr int kSyncSlots = 16; // Ring of cache-line-isolated sync slots for PDL + CUDA Graph safety

struct alignas(256) HcCtr {
    unsigned v;
};

struct HcSync {
    HcCtr q;
    HcCtr down;
    HcCtr up;
    HcCtr rt;
    HcCtr exit;
};

struct ScratchPool {
    HcSync *sync = nullptr;  // [kSyncSlots]
    float  *cnp  = nullptr;  // [kSyncSlots][kMaxTokens * 8 * 324]
    float  *cns  = nullptr;  // [kSyncSlots][kMaxTokens * 8]
};

constexpr int kMaxDownStride = 324; // max(256+4, 320+4), divisible by 4

inline ScratchPool &scratch_pool(int dev) {
    static ScratchPool pools[16];
    auto &p = pools[dev];
    if (!p.sync) {
        const size_t sync_b = size_t(kSyncSlots) * sizeof(HcSync);
        const size_t cnp_b  = size_t(kSyncSlots) * kMaxTokens * 8 * kMaxDownStride * sizeof(float);
        const size_t cns_b  = size_t(kSyncSlots) * kMaxTokens * 8 * sizeof(float);
        cudaMalloc(&p.sync, sync_b);
        cudaMalloc(&p.cnp,  cnp_b);
        cudaMalloc(&p.cns,  cns_b);
        cudaMemset(p.sync, 0, sync_b);
    }
    return p;
}

inline int device_sm_count(int dev) {
    static std::atomic<int> sms[16];
    int v = sms[dev].load(std::memory_order_acquire);
    if (v > 0) return v;
    int c = 0;
    cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
    if (c <= 0) c = 128;
    sms[dev].store(c, std::memory_order_release);
    return c;
}

__device__ __forceinline__ unsigned ld_acquire_u32(const unsigned *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile unsigned *>(p);
#endif
}

__device__ __forceinline__ unsigned atom_release_add_u32(unsigned *p, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned old;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, val);
#endif
}

__device__ __forceinline__ unsigned atom_acq_rel_add_u32(unsigned *p, unsigned val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, val);
#endif
}

__device__ __forceinline__ float4 ldcg_f4(const float4 *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ float ldcg_f1(const float *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void stcg_f1(float *p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ uint32_t hc_rt_ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float hc_rt_ordered_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}

// Identical warp TopK to router.cu (reading logits via __ldcg for cross-CTA L2 coherence).
template <int REG, int KT>
__device__ __forceinline__ void hc_rt_warp_route_row(const float *__restrict__ logits,
                                                     int32_t *__restrict__ ids,
                                                     float *__restrict__ weights,
                                                     int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = ldcg_f1(logits + lane + i * 32);
    float maximum = values[0];
#pragma unroll
    for (int i = 1; i < REG; ++i) maximum = fmaxf(maximum, values[i]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    maximum = hc_rt_ordered_float(__reduce_max_sync(0xffffffffu, hc_rt_ordered_bits(maximum)));
#else
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, mask));
#endif
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = __expf(values[i] - maximum);
        sum += values[i];
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    const float reciprocal = 1.0f / sum;
    uint32_t ob[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        float v = values[i] * reciprocal;
        if (__isnanf(v)) v = -3.402823466e+38f;
        ob[i] = hc_rt_ordered_bits(v);
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;
    for (int rank = 0; rank < KT; ++rank) {
        uint32_t local_max = ob[0];
        int local_i = 0;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (ob[i] > local_max) {
                local_max = ob[i];
                local_i = i;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t top = __reduce_max_sync(0xffffffffu, local_max);
        const int cand = (local_max == top) ? (lane + local_i * 32) : 0x7fffffff;
        const int expert = int(__reduce_min_sync(0xffffffffu, uint32_t(cand)));
#else
        uint32_t top = local_max;
        int expert = lane + local_i * 32;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, top, mask);
            const int oe = __shfl_xor_sync(0xffffffffu, expert, mask);
            if (o > top || (o == top && oe < expert)) { top = o; expert = oe; }
        }
#endif
        const float best = hc_rt_ordered_float(top);
        if ((expert & 31) == lane) {
            const int win_i = expert >> 5;
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                if (i == win_i) ob[i] = 0u;
            }
        }
        if (lane == rank) {
            mine = expert;
            selected = best;
        }
        selected_sum += best;
    }
    const float inv_sel = 1.0f / fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < KT) {
        ids[lane] = mine;
        weights[lane] = selected * inv_sel;
    }
}

__device__ __forceinline__ float4 load_f4_opt16(const void *ptr, size_t idx4, bool is_f16) {
    if (is_f16) {
        const uint2 u = __ldg(reinterpret_cast<const uint2 *>(ptr) + idx4);
        const __half2 h0 = *reinterpret_cast<const __half2 *>(&u.x);
        const __half2 h1 = *reinterpret_cast<const __half2 *>(&u.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return __ldg(reinterpret_cast<const float4 *>(ptr) + idx4);
}

__device__ __forceinline__ float load_f1_opt16(const void *ptr, size_t idx, bool is_f16) {
    if (is_f16) {
        return __half2float(__ldg(reinterpret_cast<const __half *>(ptr) + idx));
    }
    return __ldg(reinterpret_cast<const float *>(ptr) + idx);
}

__device__ __forceinline__ void cp16_cg(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}

// ============================================================================
// Single-Launch Half-Stream Fused HC Decode Kernel v3
// - Bank-conflict-free +16B padded SMEM + pre-PDL cp.async preload of W_down & W_up
// - Release-semantic atomics (zero 256-thread __threadfence!), zero nanosleep overshoot
// - Early pdl_launch_dependents() at midpoint so downstream router/qkvz preloads weights
//   on freed down SMs CONCURRENTLY with the up phase!
// - Vectorized float4 __ldcg cnp reads in cn_lo (4x fewer load instructions)
// ============================================================================
template <int Width, int Rank>
struct FusedSmem {
    static constexpr int kCnW          = Width / 2;
    static constexpr int kCnWPad       = kCnW + 16;
    static constexpr int kRankPad      = (Rank >= 320) ? Rank : (Rank + 16); // fits < 96 KB for 64ch/CTA!
    static constexpr int kRtRowsPerCta = (Width == 2048) ? 4 : 11;
    union {
        struct {
            alignas(16) int8_t  wdn[32][kCnWPad];
            alignas(16) int8_t  x[kMaxTokens][kCnWPad];
            int32_t acc[2][4][16][8];
            float   xsc[kMaxTokens];
            float   wsc[32];
        } dn;
        struct {
            alignas(16) int8_t  wup[256][kRankPad];
            alignas(16) float   r_val[kMaxTokens][4][64]; // overwritten in-place with mix!
            alignas(16) int8_t  lo_i8[kMaxTokens][kRankPad];
            float   wup_sc[4][64];
            float   gam[4][64];
            float   irms[kMaxTokens][4];
            float   lo_sc[kMaxTokens];
        } up;
        struct {
            alignas(16) uint16_t w[kRtRowsPerCta][Width];
            float warp_sums[kRtRowsPerCta][4][8];
            int is_last;
        } rt;
    };
    int s_item;
};

template <int Width, int Rank, bool Post, bool WriteComb, bool WithRouter = false>
__global__ void __launch_bounds__(256, 1)
hc_fused_halfstream_i8_kernel(
        const float  *__restrict__ input,
        const float  *__restrict__ gamma,
        const int8_t *__restrict__ w_down_i8,
        const float  *__restrict__ w_down_sc,
        const int8_t *__restrict__ w_up_i8,
        const float  *__restrict__ w_up_sc,
        const void   *__restrict__ branch,
        const float  *__restrict__ gate,
        int branch_stride, int gate_stride, bool br_f16,
        const void   *__restrict__ shared,
        bool sh_f16, int sh_stride,
        const float  *__restrict__ sh_gate, int sh_gate_stride,
        float *__restrict__ combined_out,
        float *__restrict__ mixed_out,
        float *__restrict__ inj_out,
        HcSync *__restrict__ sy,
        float *__restrict__ cnp,
        float *__restrict__ cns,
        int M, int N_down, float eps,
        const int *__restrict__ active_rows,
        const float *__restrict__ w_inject_f32,
        int8_t *__restrict__ mixed_i8_out = nullptr,
        __half *__restrict__ mixed_blk_sc_out = nullptr,
        const uint16_t *__restrict__ rt_words = nullptr,
        int rt_rows = 0, int rt_experts = 0, int rt_topk = 0,
        float *__restrict__ rt_logits_out = nullptr,
        int32_t *__restrict__ rt_ids_out = nullptr,
        float *__restrict__ rt_weights_out = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using S = FusedSmem<Width, Rank>;
    constexpr int kCnW      = Width / 2;
    constexpr int kCnW4     = kCnW / 4;
    constexpr int kCnW16    = kCnW / 16;
    constexpr int kRank4    = Rank / 4;
    constexpr int kRank16   = Rank / 16;
    constexpr int kNu       = Width / 64;
    const int rg_count      = (N_down + 31) >> 5;
    const int cn_nd         = 8 * rg_count;
    (void)rt_experts;
    const int n_rt          = WithRouter ? ((rt_rows + S::kRtRowsPerCta - 1) / S::kRtRowsPerCta) : 0;
    const int total_items   = cn_nd + kNu + n_rt;
    const bool use_queue    = (int(gridDim.x) < total_items);

    extern __shared__ __align__(16) uint8_t smem_raw[];
    S &s = *reinterpret_cast<S *>(smem_raw);

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int t4   = lane & 3;

    int item;
    if (use_queue) {
        if (tid == 0) {
            s.s_item = int(atomicAdd(&sy->q.v, 1u));
        }
        __syncthreads();
        item = s.s_item;
    } else {
        item = int(blockIdx.x);
    }

    auto issue_down_preload = [&](int it) {
        const int hs      = it & 7;
        const int rg      = it >> 3;
        const int b       = hs >> 1;
        const int col_off = (hs & 1) * kCnW;
        const int row0    = rg * 32;
        const int K_full  = Width * 4;
        const size_t hs_byte_off = size_t(b) * Width + col_off;
        const int nrows = min(32, N_down - row0);
        const int total_w16 = nrows * kCnW16;
        for (int idx = tid; idx < total_w16; idx += 256) {
            const int r_loc = idx / kCnW16;
            const int k16   = idx - r_loc * kCnW16;
            cp16_cg(&s.dn.wdn[r_loc][k16 << 4],
                    w_down_i8 + size_t(row0 + r_loc) * K_full + hs_byte_off + (k16 << 4));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (tid < nrows) {
            s.dn.wsc[tid] = __ldg(w_down_sc + row0 + tid);
        }
    };

    auto issue_up_preload = [&](int it) {
        const int slice = it - cn_nd;
        const int c0    = slice * 64;
        constexpr int kTotalW16 = 256 * kRank16;
        for (int idx = tid; idx < kTotalW16; idx += 256) {
            const int r_loc = idx / kRank16;
            const int k16   = idx - r_loc * kRank16;
            const int b     = r_loc >> 6;
            const int d     = r_loc & 63;
            const size_t w_row = size_t(b) * Width + c0 + d;
            cp16_cg(&s.up.wup[r_loc][k16 << 4], w_up_i8 + w_row * Rank + (k16 << 4));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        {
            const int b = tid >> 6;
            const int d = tid & 63;
            const size_t idx = size_t(b) * Width + c0 + d;
            s.up.wup_sc[b][d] = __ldg(w_up_sc + idx);
            s.up.gam[b][d]    = __ldg(gamma   + idx);
        }
    };

    auto issue_rt_preload = [&](int it) {
        if constexpr (WithRouter) {
            const int rt_blk = it - (cn_nd + kNu);
            const int r0 = rt_blk * S::kRtRowsPerCta;
            const int nr = min(S::kRtRowsPerCta, rt_rows - r0);
            constexpr int kW16 = Width / 8; // 16-byte chunks per BF16 row (256 for 2048, 320 for 2560)
            const int total16 = nr * kW16;
            for (int idx = tid; idx < total16; idx += 256) {
                const int r = idx / kW16;
                const int c16 = idx - r * kW16;
                cp16_cg(&s.rt.w[r][c16 * 8], rt_words + size_t(r0 + r) * Width + c16 * 8);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
    };

    bool staged = false;
    if (item < total_items) {
        if (item < cn_nd)             issue_down_preload(item);
        else if (item < cn_nd + kNu)  issue_up_preload(item);
        else                          issue_rt_preload(item);
        staged = true;
    }
    pdl_wait();
    const int live = active_rows ? min(M, max(1, *active_rows)) : M;
    const bool has_inject = (inj_out != nullptr) && (N_down >= Rank + 4 || w_inject_f32 != nullptr);
    bool pdl_triggered = false;


    while (item < total_items) {
        if (item < cn_nd) {
            if (!staged) issue_down_preload(item);
            const int hs       = item & 7;
            const int rg       = item >> 3;
            const int b        = hs >> 1;
            const int col_off  = (hs & 1) * kCnW;
            const int col_off4 = col_off >> 2;
            const int row0     = rg * 32;

            if (warp < live) {
                const int t = warp;
                const float4 *gam4 = reinterpret_cast<const float4 *>(gamma + size_t(b) * Width + col_off);
                const size_t r_base4 = ((size_t(t) * 4 + b) * Width + col_off) >> 2;
                const float gain = Post ? __ldg(gate + size_t(t) * gate_stride + b) : 0.0f;
                const float sh_g = (Post && shared && sh_gate)
                    ? __frcp_rn(1.0f + __expf(-__ldg(sh_gate + size_t(t) * sh_gate_stride)))
                    : ((Post && shared) ? 1.0f : 0.0f);
                const size_t br_base4 = Post ? (size_t(t) * size_t(branch_stride >> 2) + col_off4) : 0;
                const size_t sh_base4 = (Post && shared) ? (size_t(t) * size_t(sh_stride >> 2) + col_off4) : 0;

                constexpr int kPerLane4 = kCnW4 / 32;
                float4 y_reg[kPerLane4];
                float ss = 0.0f;
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < kPerLane4; ++i) {
                    const int c4 = i * 32 + lane;
                    float4 x4 = __ldg(reinterpret_cast<const float4 *>(input) + r_base4 + c4);
                    if constexpr (Post) {
                        float4 b4 = load_f4_opt16(branch, br_base4 + c4, br_f16);
                        if (shared) {
                            const float4 s4 = load_f4_opt16(shared, sh_base4 + c4, sh_f16);
                            b4.x = fmaf(s4.x, sh_g, b4.x);
                            b4.y = fmaf(s4.y, sh_g, b4.y);
                            b4.z = fmaf(s4.z, sh_g, b4.z);
                            b4.w = fmaf(s4.w, sh_g, b4.w);
                        }
                        x4.x = fmaf(b4.x, gain, x4.x);
                        x4.y = fmaf(b4.y, gain, x4.y);
                        x4.z = fmaf(b4.z, gain, x4.z);
                        x4.w = fmaf(b4.w, gain, x4.w);
                    }
                    ss = fmaf(x4.x, x4.x, fmaf(x4.y, x4.y, fmaf(x4.z, x4.z, fmaf(x4.w, x4.w, ss))));
                    const float4 g4 = __ldg(gam4 + c4);
                    const float4 y4 = make_float4(x4.x * g4.x, x4.y * g4.y, x4.z * g4.z, x4.w * g4.w);
                    y_reg[i] = y4;
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w))));
                }
                if (rg == 0) {
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
                    if (lane == 0) cns[t * 8 + hs] = ss;
                    if (w_inject_f32 != nullptr && inj_out != nullptr) {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float4 *wi4 = reinterpret_cast<const float4 *>(
                                w_inject_f32 + size_t(r) * (4 * Width) + size_t(b) * Width + col_off);
                            float acc_i = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < kPerLane4; ++i) {
                                const float4 w4 = __ldg(wi4 + i * 32 + lane);
                                acc_i = fmaf(y_reg[i].x, w4.x,
                                        fmaf(y_reg[i].y, w4.y,
                                        fmaf(y_reg[i].z, w4.z,
                                        fmaf(y_reg[i].w, w4.w, acc_i))));
                            }
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) acc_i += __shfl_xor_sync(0xffffffffu, acc_i, off);
                            if (lane == 0) {
                                cnp[(t * 8 + hs) * kMaxDownStride + (Rank + r)] = acc_i;
                            }
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                const float sc  = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
                const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                if (lane == 0) s.dn.xsc[t] = sc;

                uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(s.dn.x[t]);
                #pragma unroll
                for (int i = 0; i < kPerLane4; ++i) {
                    const int c4 = i * 32 + lane;
                    const float4 y4 = y_reg[i];
                    const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(y4.x * inv)))));
                    const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(y4.y * inv)))));
                    const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(y4.z * inv)))));
                    const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(y4.w * inv)))));
                    dst_u32[c4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            const int rm = warp >> 2;
            const int kw = warp & 3;
            const int lr0 = rm * 16 + gid;
            const int lr1 = lr0 + 8;
            const int r0  = row0 + lr0;
            const int r1  = row0 + lr1;
            const int4 *w0_p = (r0 < N_down) ? reinterpret_cast<const int4 *>(s.dn.wdn[lr0]) : nullptr;
            const int4 *w1_p = (r1 < N_down) ? reinterpret_cast<const int4 *>(s.dn.wdn[lr1]) : nullptr;
            const int4 *x_p  = (gid < live)  ? reinterpret_cast<const int4 *>(s.dn.x[gid]) : nullptr;

            int32_t acc[4] = {0, 0, 0, 0};
            #pragma unroll 4
            for (int k4 = kw * 4; k4 < kCnW16; k4 += 16) {
                const int idx = k4 + t4;
                const int4 a0v = w0_p ? w0_p[idx] : make_int4(0, 0, 0, 0);
                const int4 a1v = w1_p ? w1_p[idx] : make_int4(0, 0, 0, 0);
                const int4 xv  = x_p  ? x_p[idx]  : make_int4(0, 0, 0, 0);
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
            const int c0_t = t4 * 2, c1_t = c0_t + 1;
            s.dn.acc[rm][kw][gid    ][c0_t] = acc[0];
            s.dn.acc[rm][kw][gid    ][c1_t] = acc[1];
            s.dn.acc[rm][kw][gid + 8][c0_t] = acc[2];
            s.dn.acc[rm][kw][gid + 8][c1_t] = acc[3];
            __syncthreads();

            const int lr = tid >> 3;
            const int lt = tid & 7;
            const int gr = row0 + lr;
            if (lt < live && gr < N_down) {
                const int rm_o = lr >> 4;
                const int lr_o = lr & 15;
                const int32_t sum_k = s.dn.acc[rm_o][0][lr_o][lt] + s.dn.acc[rm_o][1][lr_o][lt]
                                    + s.dn.acc[rm_o][2][lr_o][lt] + s.dn.acc[rm_o][3][lr_o][lt];
                cnp[(lt * 8 + hs) * kMaxDownStride + gr] = float(sum_k) * (s.dn.wsc[lr] * s.dn.xsc[lt]);
            }
            __syncthreads();
            if (tid == 0) atom_release_add_u32(&sy->down.v, 1u);
            if (!use_queue) {
                pdl_launch_dependents();
                pdl_triggered = true;
            }
        } else if (item < cn_nd + kNu) {
            if (!staged) issue_up_preload(item);
            const int slice = item - cn_nd;
            const int c0    = slice * 64;

            const int total_r = live * 256;
            for (int idx = tid; idx < total_r; idx += 256) {
                const int t = idx >> 8;
                const int rem = idx & 255;
                const int b = rem >> 6;
                const int d = rem & 63;
                const size_t r_off = (size_t(t) * 4 + b) * Width + c0 + d;
                float x = __ldg(input + r_off);
                if constexpr (Post) {
                    float bv = load_f1_opt16(branch, size_t(t) * branch_stride + c0 + d, br_f16);
                    if (shared) {
                        const float sv = load_f1_opt16(shared, size_t(t) * sh_stride + c0 + d, sh_f16);
                        const float sh_g = sh_gate
                            ? __frcp_rn(1.0f + __expf(-__ldg(sh_gate + size_t(t) * sh_gate_stride)))
                            : 1.0f;
                        bv = fmaf(sv, sh_g, bv);
                    }
                    const float gain = __ldg(gate + size_t(t) * gate_stride + b);
                    x = fmaf(bv, gain, x);
                }
                s.up.r_val[t][b][d] = x;
                if constexpr (WriteComb) {
                    combined_out[r_off] = x;
                }
            }
            if constexpr (WriteComb) {
                if (live < M) {
                    const int tail_r = (M - live) * 256;
                    for (int idx = tid; idx < tail_r; idx += 256) {
                        const int t = live + (idx >> 8);
                        const int rem = idx & 255;
                        const int b = rem >> 6;
                        const int d = rem & 63;
                        combined_out[(size_t(t) * 4 + b) * Width + c0 + d] = 0.0f;
                    }
                }
            }

            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            if (tid == 0) {
                while (ld_acquire_u32(&sy->down.v) < unsigned(cn_nd)) {}
            }
            __syncthreads();
            // Early PDL trigger: downstream router/qkvz can preload constant weights on freed down SMs
            // while up CTAs run cn_lo + W_up MMA! (pdl_wait in downstream still waits for our full exit.)
            if (!use_queue) {
                pdl_launch_dependents();
                pdl_triggered = true;
            }

            if (tid < live * 4) {
                const int t = tid >> 2;
                const int b = tid & 3;
                const float ss = cns[t * 8 + b * 2] + cns[t * 8 + b * 2 + 1];
                s.up.irms[t][b] = rsqrtf(ss * (1.0f / float(Width)) + eps);
            }
            __syncthreads();

            if (has_inject && slice == 0 && tid < live * 4) {
                const int t = tid >> 2;
                const int j = tid & 3;
                float sum = 0.0f;
                #pragma unroll
                for (int hs = 0; hs < 8; ++hs) {
                    sum = fmaf(cnp[(t * 8 + hs) * kMaxDownStride + (Rank + j)], s.up.irms[t][hs >> 1], sum);
                }
                const float v = sum * 0.25f;
                inj_out[t * 4 + j] = 2.0f * __frcp_rn(1.0f + __expf(-v));
            }
            if (has_inject && slice == 0 && live < M && tid < (M - live) * 4) {
                const int t = live + (tid >> 2);
                const int j = tid & 3;
                inj_out[t * 4 + j] = 0.0f;
            }

            // 4. Vectorized float4 __ldcg cnp read -> SiLU(lo/4) -> quantize to s.up.lo_i8
            if (warp < live) {
                const int t = warp;
                constexpr int kStride4 = kMaxDownStride / 4;
                constexpr int kPerLaneF4 = (kRank4 + 31) / 32; // 2 (256) or 3 (320)
                float4 lv[kPerLaneF4];
                float rmax = 0.0f;
                const float ir0 = s.up.irms[t][0], ir1 = s.up.irms[t][1];
                const float ir2 = s.up.irms[t][2], ir3 = s.up.irms[t][3];
                const float4 *cnp4 = reinterpret_cast<const float4 *>(cnp + size_t(t) * 8 * kMaxDownStride);
                #pragma unroll
                for (int i = 0; i < kPerLaneF4; ++i) {
                    const int r4 = i * 32 + lane;
                    if (r4 < kRank4) {
                        const float4 p0 = ldcg_f4(cnp4 + 0 * kStride4 + r4);
                        const float4 p1 = ldcg_f4(cnp4 + 1 * kStride4 + r4);
                        const float4 p2 = ldcg_f4(cnp4 + 2 * kStride4 + r4);
                        const float4 p3 = ldcg_f4(cnp4 + 3 * kStride4 + r4);
                        const float4 p4 = ldcg_f4(cnp4 + 4 * kStride4 + r4);
                        const float4 p5 = ldcg_f4(cnp4 + 5 * kStride4 + r4);
                        const float4 p6 = ldcg_f4(cnp4 + 6 * kStride4 + r4);
                        const float4 p7 = ldcg_f4(cnp4 + 7 * kStride4 + r4);
                        const float sx = 0.25f * (ir0 * (p0.x + p1.x) + ir1 * (p2.x + p3.x) + ir2 * (p4.x + p5.x) + ir3 * (p6.x + p7.x));
                        const float sy_ = 0.25f * (ir0 * (p0.y + p1.y) + ir1 * (p2.y + p3.y) + ir2 * (p4.y + p5.y) + ir3 * (p6.y + p7.y));
                        const float sz = 0.25f * (ir0 * (p0.z + p1.z) + ir1 * (p2.z + p3.z) + ir2 * (p4.z + p5.z) + ir3 * (p6.z + p7.z));
                        const float sw = 0.25f * (ir0 * (p0.w + p1.w) + ir1 * (p2.w + p3.w) + ir2 * (p4.w + p5.w) + ir3 * (p6.w + p7.w));
                        const float4 yv = make_float4(
                            sx  * __frcp_rn(1.0f + __expf(-sx)),
                            sy_ * __frcp_rn(1.0f + __expf(-sy_)),
                            sz  * __frcp_rn(1.0f + __expf(-sz)),
                            sw  * __frcp_rn(1.0f + __expf(-sw)));
                        lv[i] = yv;
                        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w))));
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
                const float sc  = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
                if (lane == 0) s.up.lo_sc[t] = sc;
                uint32_t *lo_u32 = reinterpret_cast<uint32_t *>(s.up.lo_i8[t]);
                #pragma unroll
                for (int i = 0; i < kPerLaneF4; ++i) {
                    const int r4 = i * 32 + lane;
                    if (r4 < kRank4) {
                        const float4 yv = lv[i];
                        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(yv.x * inv)))));
                        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(yv.y * inv)))));
                        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(yv.z * inv)))));
                        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(yv.w * inv)))));
                        lo_u32[r4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    }
                }
            }
            __syncthreads();

            const int b     = warp >> 1;
            const int ch    = warp & 1;
            const int d0    = ch * 32 + gid;
            const int d1    = d0 + 8;
            const int d2    = d0 + 16;
            const int d3    = d0 + 24;
            const int4 *w0p = reinterpret_cast<const int4 *>(s.up.wup[b * 64 + d0]);
            const int4 *w1p = reinterpret_cast<const int4 *>(s.up.wup[b * 64 + d1]);
            const int4 *w2p = reinterpret_cast<const int4 *>(s.up.wup[b * 64 + d2]);
            const int4 *w3p = reinterpret_cast<const int4 *>(s.up.wup[b * 64 + d3]);
            const int4 *xp  = (gid < live) ? reinterpret_cast<const int4 *>(s.up.lo_i8[gid]) : nullptr;

            int32_t acc0[4] = {0, 0, 0, 0};
            int32_t acc1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int k4 = 0; k4 < kRank16; k4 += 4) {
                const int idx = k4 + t4;
                const int4 xv  = xp ? xp[idx] : make_int4(0, 0, 0, 0);
                const int4 a0v = w0p[idx];
                const int4 a1v = w1p[idx];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                    : "r"(a0v.x), "r"(a1v.x), "r"(a0v.y), "r"(a1v.y), "r"(xv.x), "r"(xv.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(acc0[0]), "+r"(acc0[1]), "+r"(acc0[2]), "+r"(acc0[3])
                    : "r"(a0v.z), "r"(a1v.z), "r"(a0v.w), "r"(a1v.w), "r"(xv.z), "r"(xv.w));
                const int4 a2v = w2p[idx];
                const int4 a3v = w3p[idx];
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                    : "r"(a2v.x), "r"(a3v.x), "r"(a2v.y), "r"(a3v.y), "r"(xv.x), "r"(xv.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(acc1[0]), "+r"(acc1[1]), "+r"(acc1[2]), "+r"(acc1[3])
                    : "r"(a2v.z), "r"(a3v.z), "r"(a2v.w), "r"(a3v.w), "r"(xv.z), "r"(xv.w));
            }
            const int t_a = t4 * 2, t_b = t_a + 1;
            const float wsc0 = s.up.wup_sc[b][d0], wsc1 = s.up.wup_sc[b][d1];
            const float wsc2 = s.up.wup_sc[b][d2], wsc3 = s.up.wup_sc[b][d3];
            const float gam0 = s.up.gam[b][d0],    gam1 = s.up.gam[b][d1];
            const float gam2 = s.up.gam[b][d2],    gam3 = s.up.gam[b][d3];
            if (t_a < live) {
                const float lsc = s.up.lo_sc[t_a];
                const float ir  = s.up.irms[t_a][b];
                s.up.r_val[t_a][b][d0] = (s.up.r_val[t_a][b][d0] * ir * gam0) * __frcp_rn(1.0f + __expf(-float(acc0[0]) * (wsc0 * lsc)));
                s.up.r_val[t_a][b][d1] = (s.up.r_val[t_a][b][d1] * ir * gam1) * __frcp_rn(1.0f + __expf(-float(acc0[2]) * (wsc1 * lsc)));
                s.up.r_val[t_a][b][d2] = (s.up.r_val[t_a][b][d2] * ir * gam2) * __frcp_rn(1.0f + __expf(-float(acc1[0]) * (wsc2 * lsc)));
                s.up.r_val[t_a][b][d3] = (s.up.r_val[t_a][b][d3] * ir * gam3) * __frcp_rn(1.0f + __expf(-float(acc1[2]) * (wsc3 * lsc)));
            }
            if (t_b < live) {
                const float lsc = s.up.lo_sc[t_b];
                const float ir  = s.up.irms[t_b][b];
                s.up.r_val[t_b][b][d0] = (s.up.r_val[t_b][b][d0] * ir * gam0) * __frcp_rn(1.0f + __expf(-float(acc0[1]) * (wsc0 * lsc)));
                s.up.r_val[t_b][b][d1] = (s.up.r_val[t_b][b][d1] * ir * gam1) * __frcp_rn(1.0f + __expf(-float(acc0[3]) * (wsc1 * lsc)));
                s.up.r_val[t_b][b][d2] = (s.up.r_val[t_b][b][d2] * ir * gam2) * __frcp_rn(1.0f + __expf(-float(acc1[1]) * (wsc2 * lsc)));
                s.up.r_val[t_b][b][d3] = (s.up.r_val[t_b][b][d3] * ir * gam3) * __frcp_rn(1.0f + __expf(-float(acc1[3]) * (wsc3 * lsc)));
            }
            __syncthreads();

            if (warp < live) {
                const int t = warp;
                const int d = lane;
                const float v0 = (s.up.r_val[t][0][d]      + s.up.r_val[t][1][d]      + s.up.r_val[t][2][d]      + s.up.r_val[t][3][d])      * 0.25f;
                const float v1 = (s.up.r_val[t][0][d + 32] + s.up.r_val[t][1][d + 32] + s.up.r_val[t][2][d + 32] + s.up.r_val[t][3][d + 32]) * 0.25f;
                mixed_out[size_t(t) * Width + c0 + d]      = v0;
                mixed_out[size_t(t) * Width + c0 + 32 + d] = v1;
                if (mixed_i8_out) {
                    float rmax = fmaxf(fabsf(v0), fabsf(v1));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
                    const float sc  = (rmax > 0.0f) ? (rmax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
                    mixed_i8_out[size_t(t) * Width + c0 + d]      = int8_t(max(-127, min(127, __float2int_rn(v0 * inv))));
                    mixed_i8_out[size_t(t) * Width + c0 + 32 + d] = int8_t(max(-127, min(127, __float2int_rn(v1 * inv))));
                    if (d == 0) mixed_blk_sc_out[size_t(t) * (Width / 64) + slice] = __float2half(sc);
                }
            } else if (warp < M) {
                const int t = warp;
                const int d = lane;
                mixed_out[size_t(t) * Width + c0 + d]      = 0.0f;
                mixed_out[size_t(t) * Width + c0 + 32 + d] = 0.0f;
                if (mixed_i8_out) {
                    mixed_i8_out[size_t(t) * Width + c0 + d]      = 0;
                    mixed_i8_out[size_t(t) * Width + c0 + 32 + d] = 0;
                    if (d == 0) mixed_blk_sc_out[size_t(t) * (Width / 64) + slice] = __float2half(0.0f);
                }
            }
            if constexpr (WithRouter) {
                __syncthreads();
                if (tid == 0) atom_release_add_u32(&sy->up.v, 1u);
            }
        } else if constexpr (WithRouter) {
            if (!staged) issue_rt_preload(item);
            const int rt_blk = item - (cn_nd + kNu);
            const int r0 = rt_blk * S::kRtRowsPerCta;
            const int nr = min(S::kRtRowsPerCta, rt_rows - r0);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            if (tid == 0) {
                while (ld_acquire_u32(&sy->up.v) < unsigned(kNu)) {}
            }
            __syncthreads();

            constexpr int kPairs4 = Width >> 2; // 512 (Width=2048) or 640 (Width=2560)
            const float4 *mix4 = reinterpret_cast<const float4 *>(mixed_out);
            for (int t0 = 0; t0 < live; t0 += 4) {
                const int nt = min(4, live - t0);
                float4 x0[4], x1[4];
                float4 x2[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (q < nt) {
                        const float4 *row_x4 = mix4 + size_t(t0 + q) * kPairs4;
                        x0[q] = ldcg_f4(row_x4 + tid);
                        x1[q] = ldcg_f4(row_x4 + tid + 256);
                        if constexpr (Width == 2560) {
                            x2[q] = (tid < 128) ? ldcg_f4(row_x4 + tid + 512) : make_float4(0.f, 0.f, 0.f, 0.f);
                        }
                    } else {
                        x0[q] = make_float4(0.f, 0.f, 0.f, 0.f);
                        x1[q] = make_float4(0.f, 0.f, 0.f, 0.f);
                        x2[q] = make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                }
                #pragma unroll
                for (int r = 0; r < S::kRtRowsPerCta; ++r) {
                    if (r < nr) {
                        const uint2 *wp = reinterpret_cast<const uint2 *>(&s.rt.w[r][0]);
                        const uint2 w0 = wp[tid];
                        const uint2 w1 = wp[tid + 256];
                        const float a0 = __uint_as_float(w0.x << 16);
                        const float a1 = __uint_as_float(w0.x & 0xffff0000u);
                        const float a2 = __uint_as_float(w0.y << 16);
                        const float a3 = __uint_as_float(w0.y & 0xffff0000u);
                        const float b0 = __uint_as_float(w1.x << 16);
                        const float b1 = __uint_as_float(w1.x & 0xffff0000u);
                        const float b2 = __uint_as_float(w1.y << 16);
                        const float b3 = __uint_as_float(w1.y & 0xffff0000u);
                        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                        if constexpr (Width == 2560) {
                            if (tid < 128) {
                                const uint2 w2 = wp[tid + 512];
                                c0 = __uint_as_float(w2.x << 16);
                                c1 = __uint_as_float(w2.x & 0xffff0000u);
                                c2 = __uint_as_float(w2.y << 16);
                                c3 = __uint_as_float(w2.y & 0xffff0000u);
                            }
                        }
                        float acc[4];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float v = fmaf(a0, x0[q].x, fmaf(a1, x0[q].y, fmaf(a2, x0[q].z, a3 * x0[q].w)));
                            v = fmaf(b0, x1[q].x, fmaf(b1, x1[q].y, fmaf(b2, x1[q].z, fmaf(b3, x1[q].w, v))));
                            if constexpr (Width == 2560) {
                                if (tid < 128) {
                                    v = fmaf(c0, x2[q].x, fmaf(c1, x2[q].y, fmaf(c2, x2[q].z, fmaf(c3, x2[q].w, v))));
                                }
                            }
                            acc[q] = v;
                        }
                        // 4-way interleaved warp reduction (only 2 shuffles/elem instead of 5!)
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], off);
                            acc[1] += __shfl_xor_sync(0xffffffffu, acc[1], off);
                            acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], off);
                            acc[3] += __shfl_xor_sync(0xffffffffu, acc[3], off);
                        }
                        if (lane == 0) {
                            s.rt.warp_sums[r][0][warp] = acc[0];
                            s.rt.warp_sums[r][1][warp] = acc[1];
                            s.rt.warp_sums[r][2][warp] = acc[2];
                            s.rt.warp_sums[r][3][warp] = acc[3];
                        }
                    }
                }
                __syncthreads();
                const int n_out = nr * nt;
                if (tid < n_out) {
                    const int r = tid / nt;
                    const int q = tid - r * nt;
                    const float tot = (s.rt.warp_sums[r][q][0] + s.rt.warp_sums[r][q][1])
                                    + (s.rt.warp_sums[r][q][2] + s.rt.warp_sums[r][q][3])
                                    + (s.rt.warp_sums[r][q][4] + s.rt.warp_sums[r][q][5])
                                    + (s.rt.warp_sums[r][q][6] + s.rt.warp_sums[r][q][7]);
                    stcg_f1(rt_logits_out + size_t(t0 + q) * rt_rows + r0 + r, tot);
                }
                if (t0 + 4 < live) __syncthreads();
            }
            // Zero tail rows in [live, M) if any
            for (int t = live; t < M; ++t) {
                if (tid < nr) stcg_f1(rt_logits_out + size_t(t) * rt_rows + r0 + tid, 0.0f);
            }
            __syncthreads();
            if (tid == 0) {
                s.rt.is_last = (atom_acq_rel_add_u32(&sy->rt.v, 1u) == unsigned(n_rt - 1)) ? 1 : 0;
            }
            __syncthreads();
            if (s.rt.is_last) {
                if (warp < live) {
                    if constexpr (Width == 2048) {
                        hc_rt_warp_route_row<8, 8>(
                            rt_logits_out + size_t(warp) * rt_rows,
                            rt_ids_out + size_t(warp) * 8,
                            rt_weights_out + size_t(warp) * 8, lane);
                    } else {
                        hc_rt_warp_route_row<16, 10>(
                            rt_logits_out + size_t(warp) * rt_rows,
                            rt_ids_out + size_t(warp) * 10,
                            rt_weights_out + size_t(warp) * 10, lane);
                    }
                } else if (warp < M) {
                    if (lane < rt_topk) {
                        rt_ids_out[size_t(warp) * rt_topk + lane] = lane;
                        rt_weights_out[size_t(warp) * rt_topk + lane] = 0.0f;
                    }
                }
            }
        }
        staged = false;
        if (!use_queue) break;
        __syncthreads();
        if (tid == 0) {
            s.s_item = int(atomicAdd(&sy->q.v, 1u));
        }
        __syncthreads();
        item = s.s_item;
    }

    if (!pdl_triggered) pdl_launch_dependents();
    if (tid == 0) {
        if (atom_acq_rel_add_u32(&sy->exit.v, 1u) == unsigned(gridDim.x - 1)) {
            sy->q.v = 0u;
            sy->down.v = 0u;
            sy->up.v = 0u;
            sy->rt.v = 0u;
            sy->exit.v = 0u;
        }
    }
#endif
}

template <int Width, int Rank, bool Post, bool WriteComb, bool WithRouter = false>
inline void launch_impl(const float *input, const float *gamma,
                        const int8_t *w_down_i8, const float *w_down_sc,
                        const int8_t *w_up_i8, const float *w_up_sc,
                        const void *branch, const float *gate,
                        int branch_stride, int gate_stride, bool br_f16,
                        const void *shared, bool sh_f16, int sh_stride,
                        const float *sh_gate, int sh_gate_stride,
                        float *combined_out, float *mixed_out, float *inj_out,
                        int M, int N_down, float eps, const int *active_rows,
                        int slot, cudaStream_t stream,
                        const float *w_inject_f32 = nullptr,
                        int8_t *mixed_i8_out = nullptr,
                        __half *mixed_blk_sc_out = nullptr,
                        const uint16_t *rt_words = nullptr,
                        int rt_rows = 0, int rt_experts = 0, int rt_topk = 0,
                        float *rt_logits_out = nullptr,
                        int32_t *rt_ids_out = nullptr,
                        float *rt_weights_out = nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    auto &pool = scratch_pool(dev);
    const int sms = device_sm_count(dev);
    const int rg_count = (N_down + 31) >> 5;
    constexpr int kRtRows = FusedSmem<Width, Rank>::kRtRowsPerCta;
    const int n_rt = WithRouter ? ((rt_rows + kRtRows - 1) / kRtRows) : 0;
    const int total_items = 8 * rg_count + (Width / 64) + n_rt;
    const int grid = sms < total_items ? sms : total_items;

    constexpr int smem_bytes = int(sizeof(FusedSmem<Width, Rank>));
    if constexpr (smem_bytes > 49152) {
        static std::atomic<bool> configured[16];
        if (!configured[dev].load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(hc_fused_halfstream_i8_kernel<Width, Rank, Post, WriteComb, WithRouter>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
            configured[dev].store(true, std::memory_order_release);
        }
    }
    const int sidx = slot & (kSyncSlots - 1);
    HcSync *sy = pool.sync + sidx;
    float *cnp = pool.cnp + size_t(sidx) * kMaxTokens * 8 * kMaxDownStride;
    float *cns = pool.cns + size_t(sidx) * kMaxTokens * 8;

    launch_pdl(hc_fused_halfstream_i8_kernel<Width, Rank, Post, WriteComb, WithRouter>,
               dim3(grid), dim3(256), smem_bytes, stream,
               input, gamma, w_down_i8, w_down_sc, w_up_i8, w_up_sc,
               branch, gate, branch_stride, gate_stride, br_f16,
               shared, sh_f16, sh_stride, sh_gate, sh_gate_stride,
               combined_out, mixed_out, inj_out,
               sy, cnp, cns, M, N_down, eps, active_rows, w_inject_f32, mixed_i8_out, mixed_blk_sc_out,
               rt_words, rt_rows, rt_experts, rt_topk, rt_logits_out, rt_ids_out, rt_weights_out);
}

} // namespace qwenedge::native::hc_fused
