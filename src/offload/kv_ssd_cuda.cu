#include "backend/cuda/pdl.cuh"
#include "kv_ssd.hpp"
#include "graph/dflash_tree_abi.h"
#include "qsa_nvfp4.cuh"
#include "qsa_union_prefill.cuh"
#include "backend/cuda/dispatch.hpp"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwenedge::native {
namespace {

void check_cuda(cudaError_t err, const char *what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

void require_cuda_op(ggml_tensor *, int, int, void *) {
    GGML_ABORT("QSA SSD CUDA operator invoked on non-CUDA backend");
}

__device__ __forceinline__ uint32_t qsa_sys_load_u32(const uint32_t *p) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t *>(p);
#endif
}

__device__ __forceinline__ void qsa_sys_store_u32(uint32_t *p, uint32_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile uint32_t *>(p) = v;
#endif
}

// Write [128, n] FP32 raw index keys into circular GPU FP16 ring [128, ring_cap] at (pos % ring_cap).
__global__ void qsa_write_raw_ring_kernel(const float *__restrict__ k_raw,
                                          int raw_stride,
                                          __half *__restrict__ raw_ring,
                                          const int *__restrict__ positions,
                                          int ring_cap) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    int pos = positions[row];
    int slot = pos % ring_cap;
    if (slot < 0) slot += ring_cap;
    raw_ring[size_t(slot) * 128 + tid] = __float2half(k_raw[size_t(row) * raw_stride + tid]);
}

// Incrementally pool, RMSNorm, and NeoX-RoPE newly completed 4-token blocks in [pos0 / 4, (pos0 + n) / 4).
template <bool IsFp8 = false>
__global__ void qsa_pool_norm_rope_kernel(const __half *__restrict__ raw_ring,
                                          void *__restrict__ pooled_keys,
                                          const float *__restrict__ k_norm,
                                          const int *__restrict__ positions,
                                          int n_tokens,
                                          int ring_cap,
                                          int max_groups,
                                          int rot_dims,
                                          float eps,
                                          float theta_scale) {
    pdl_wait();
    const int pos0 = positions[0];
    const int b_start = pos0 / 4;
    const int b_end = (pos0 + n_tokens) / 4;
    const int b = b_start + int(blockIdx.x);
    if (b < 0 || b >= b_end || b >= max_groups) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x; // 0..127
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int slot = (4 * b + j) % ring_cap;
        sum += __half2float(raw_ring[size_t(slot) * 128 + tid]);
    }
    const float mean = sum * 0.25f;

    __shared__ float warp_sums[4];
    __shared__ float normed[128];

    float sq = mean * mean;
    sq = warp_reduce_sum<32>(sq);
    if ((tid & 31) == 0)
        warp_sums[tid >> 5] = sq;
    __syncthreads();

    if (tid == 0)
        warp_sums[0] = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    __syncthreads();

    const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / 128.0f) + eps);
    normed[tid] = mean * inv_rms * k_norm[tid];
    __syncthreads();

    auto store_elem = [&](int idx, float v) {
        if constexpr (IsFp8) {
            static_cast<uint8_t *>(pooled_keys)[size_t(b) * 128 + idx] =
                uint8_t(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        } else {
            static_cast<__half *>(pooled_keys)[size_t(b) * 128 + idx] = __float2half(v);
        }
    };
    const int half_rot = rot_dims >> 1;
    if (tid < half_rot) {
        const float theta = float(4 * b) * powf(theta_scale, float(tid));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = normed[tid];
        const float x1 = normed[tid + half_rot];
        store_elem(tid,            x0 * c - x1 * s);
        store_elem(tid + half_rot, x0 * s + x1 * c);
    } else if (tid >= rot_dims) {
        store_elem(tid, normed[tid]);
    }
    pdl_launch_dependents();
}

void launch_update_index_keys(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *k_raw = out->src[0];
    auto *raw_ring = out->src[1];
    auto *pooled = out->src[2];
    auto *k_norm = out->src[3];
    auto *positions = out->src[4];

    const int n_tokens = int(k_raw->ne[1]);
    const int ring_cap = int(raw_ring->ne[1]);
    const int max_groups = int(pooled->ne[1]);
    const int rot_dims = out->op_params[6];
    float eps = 1e-6f, theta_scale = 1.0f;
    std::memcpy(&eps, out->op_params + 7, sizeof(float));
    std::memcpy(&theta_scale, out->op_params + 14, sizeof(float));

    const int raw_stride = int(k_raw->nb[1] / sizeof(float));
    qsa_write_raw_ring_kernel<<<n_tokens, 128, 0, stream>>>(
        static_cast<const float *>(k_raw->data), raw_stride,
        static_cast<__half *>(raw_ring->data),
        static_cast<const int *>(positions->data), ring_cap);

    const int max_new_blocks = (n_tokens + 3) / 4;
    if (max_new_blocks > 0) {
        if (pooled->type == GGML_TYPE_I8) {
            qsa_pool_norm_rope_kernel<true><<<max_new_blocks, 128, 0, stream>>>(
                static_cast<const __half *>(raw_ring->data),
                pooled->data,
                static_cast<const float *>(k_norm->data),
                static_cast<const int *>(positions->data),
                n_tokens, ring_cap, max_groups, rot_dims, eps, theta_scale);
        } else {
            qsa_pool_norm_rope_kernel<false><<<max_new_blocks, 128, 0, stream>>>(
                static_cast<const __half *>(raw_ring->data),
                pooled->data,
                static_cast<const float *>(k_norm->data),
                static_cast<const int *>(positions->data),
                n_tokens, ring_cap, max_groups, rot_dims, eps, theta_scale);
        }
    }
}

__device__ __forceinline__ uint64_t qsa_rank_key(float score, int group) {
    const uint32_t bits = (score > 0.0f) ? __float_as_uint(score) : 0u;
    return (uint64_t(bits) << 32) | (0xffffffffu - uint32_t(group));
}

__device__ __forceinline__ void qsa_emit_selected_blocks(const float *__restrict__ row_scores,
                                                         int32_t *__restrict__ dst,
                                                         int complete,
                                                         int visible,
                                                         int pool,
                                                         int top,
                                                         uint64_t cutoff,
                                                         int *warp_totals,
                                                         int &s_out_blocks) {
    constexpr int THREADS = 256;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int tail_start = complete * pool;

    for (int base = 0; base < complete; base += THREADS) {
        const int g = base + tid;
        const bool keep = (g < complete) && (qsa_rank_key(row_scores[g], g) >= cutoff);
        const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
        if (lane == 0)
            warp_totals[warp] = __popc(ballot);
        __syncthreads();

        int warp_prefix = 0;
#pragma unroll
        for (int w = 0; w < warp; ++w)
            warp_prefix += warp_totals[w];
        int block_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            block_total += warp_totals[w];

        if (keep) {
            const int rank = s_out_blocks + warp_prefix + __popc(ballot & lane_mask);
            if (rank < top) {
                const int out_idx = rank * pool;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < pool)
                        dst[out_idx + j] = g * pool + j;
                }
            }
        }
        __syncthreads();
        if (tid == 0)
            s_out_blocks += block_total;
        __syncthreads();
    }

    for (int i = s_out_blocks * pool + tid; i < top * pool; i += THREADS)
        dst[i] = -1;

    if (tid < pool - 1) {
        const int c = tail_start + tid;
        dst[top * pool + tid] = (c < visible) ? c : -1;
    }
}

// Fast in-register CUB BlockRadixSort selector for contexts up to Items * 256 * 4 tokens (<= 12K tokens).
template <int Items>
__global__ void qsa_select_cells_cub_kernel(const float *__restrict__ scores,
                                            int score_stride,
                                            const int *__restrict__ positions,
                                            int32_t *__restrict__ out_cells,
                                            int n_sel,
                                            int pool,
                                            int top) {
    constexpr int THREADS = 256;
    using Sort = cub::BlockRadixSort<uint64_t, THREADS, Items>;
    __shared__ typename Sort::TempStorage sort_storage;
    __shared__ uint64_t s_cutoff;
    __shared__ int warp_totals[8];
    __shared__ int s_out_blocks;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int visible = positions[row] + 1;
    const int complete = visible / pool;
    int32_t *dst = out_cells + size_t(row) * n_sel;

    if (complete <= top) {
        for (int i = tid; i < n_sel; i += THREADS)
            dst[i] = (i < visible) ? i : -1;
        return;
    }

    const float *row_scores = scores + size_t(row) * score_stride;
    uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int g = tid + j * THREADS;
        keys[j] = (g < complete) ? qsa_rank_key(row_scores[g], g) : 0ull;
    }
    Sort(sort_storage).SortDescending(keys);
    if (tid == (top - 1) / Items)
        s_cutoff = keys[(top - 1) % Items];
    if (tid == 0)
        s_out_blocks = 0;
    __syncthreads();

    qsa_emit_selected_blocks(row_scores, dst, complete, visible, pool, top, s_cutoff, warp_totals, s_out_blocks);
}

// High-throughput 2-pass fast-path (12-bit histogram + combined collect & CUB boundary sort,
// with 12+10+10 exact radix fallback) QSA cell selector.
// Templated on THREADS: 1024 threads/row for Decode (rows <= 16) to saturate memory bandwidth
// with few rows, 256 threads/row for Prefill. 100% bit-exact deterministic ascending-index tie-break.
template <int THREADS>
__global__ void qsa_select_cells_kernel(const float *__restrict__ scores,
                                        int score_stride,
                                        const int *__restrict__ positions,
                                        int32_t *__restrict__ out_cells,
                                        int n_sel,
                                        int pool,
                                        int top) {
    constexpr int WARPS = THREADS / 32;
    constexpr int kIntItems  = 1024 / THREADS; // 4 for 256, 1 for 1024
    constexpr int kCandItems = 2048 / THREADS; // 8 for 256, 2 for 1024
    using IntSort  = cub::BlockRadixSort<int, THREADS, kIntItems>;
    using CandSort = cub::BlockRadixSort<uint64_t, THREADS, kCandItems>;

    struct SharedStorage {
        int sel[1024];
        union {
            uint32_t hist[4096];
            uint64_t cand[2048];
            int      ties[1024];
            typename IntSort::TempStorage  int_sort;
            typename CandSort::TempStorage cand_sort;
        } u;
    };
    __shared__ SharedStorage smem;
    uint32_t *hist = smem.u.hist;
    __shared__ uint32_t s_b_hi;
    __shared__ uint32_t s_b_mid;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_zero_total;
    __shared__ uint32_t s_bucket_cnt;
    __shared__ uint32_t s_eq_total;
    __shared__ uint32_t s_sel_cnt;
    __shared__ uint32_t s_tie_cnt;
    __shared__ int s_need;
    __shared__ int s_tie_rem;
    __shared__ int warp_totals[WARPS];
    __shared__ int warp_eq_totals[WARPS];
    __shared__ int s_out_blocks;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int visible = positions[row] + 1;
    const int complete = visible / pool;
    int32_t *dst = out_cells + size_t(row) * n_sel;

    if (complete <= top) {
        for (int i = tid; i < n_sel; i += THREADS)
            dst[i] = (i < visible) ? i : -1;
        return;
    }

    const float *row_scores = scores + size_t(row) * score_stride;
    const bool vec4_ok = ((uintptr_t(row_scores) & 15u) == 0u);
    const int vec4_n = vec4_ok ? (complete >> 2) : 0;
    const auto *row_v4 = reinterpret_cast<const float4 *>(row_scores);
    const int tail_start = complete * pool;

    for (int i = tid; i < 4096; i += THREADS)
        hist[i] = 0;
    if (tid == 0) {
        s_zero_total = 0;
        s_need = top;
        s_out_blocks = 0;
    }
    __syncthreads();

    // Pass 1: vectorized float4 top-12-bit histogram (bits 31..20); <=0 accumulated in registers.
    uint32_t zero_cnt = 0;
    for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
        const float4 f = __ldg(&row_v4[i4]);
        if (f.x > 0.0f) atomicAdd(&hist[__float_as_uint(f.x) >> 20], 1u); else ++zero_cnt;
        if (f.y > 0.0f) atomicAdd(&hist[__float_as_uint(f.y) >> 20], 1u); else ++zero_cnt;
        if (f.z > 0.0f) atomicAdd(&hist[__float_as_uint(f.z) >> 20], 1u); else ++zero_cnt;
        if (f.w > 0.0f) atomicAdd(&hist[__float_as_uint(f.w) >> 20], 1u); else ++zero_cnt;
    }
    for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS) {
        const float s = __ldg(&row_scores[g]);
        if (s > 0.0f)
            atomicAdd(&hist[__float_as_uint(s) >> 20], 1u);
        else
            ++zero_cnt;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
    if (lane == 0 && zero_cnt > 0) {
        atomicAdd(&hist[0], zero_cnt);
        atomicAdd(&s_zero_total, zero_cnt);
    }
    __syncthreads();

    if (tid < 32) {
        int acc = 0;
        for (int base = 4096 - 32; base >= 0; base -= 32) {
            const int b = base + (31 - tid);
            const int c = int(hist[b]);
            int pref = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, pref, off);
                if (tid >= off)
                    pref += n;
            }
            const uint32_t hit = __ballot_sync(0xffffffffu, acc + pref >= s_need);
            if (hit) {
                const int win_lane = __ffs(hit) - 1;
                if (tid == win_lane) {
                    s_b_hi = uint32_t(b);
                    s_need -= (acc + pref - c);
                    s_bucket_cnt = uint32_t(c);
                }
                break;
            }
            acc += __shfl_sync(0xffffffffu, pref, 31);
        }
    }
    __syncthreads();

    // Fast 2-pass path: when boundary bucket has <= 2048 entries, skip passes 2 & 3 completely!
    // Collect strictly-above elements directly into smem.sel and boundary elements into smem.u.cand,
    // then CUB-sort smem.u.cand by (~score_bits, group_idx) for 100% bit-exact selection.
    if (s_b_hi > 0u && s_bucket_cnt <= 2048u && top <= 1024) {
        if (tid == 0) {
            s_sel_cnt = 0;
            s_tie_cnt = 0;
        }
        __syncthreads();

        const uint32_t b_hi = s_b_hi;
        auto collect2 = [&](float s, int g) {
            if (s > 0.0f) {
                const uint32_t u = __float_as_uint(s);
                const uint32_t b = u >> 20;
                if (b > b_hi) {
                    const uint32_t idx = atomicAdd(&s_sel_cnt, 1u);
                    if (idx < uint32_t(top))
                        smem.sel[idx] = g;
                } else if (b == b_hi) {
                    const uint32_t cidx = atomicAdd(&s_tie_cnt, 1u);
                    if (cidx < 2048u)
                        smem.u.cand[cidx] = (uint64_t(~u) << 32) | uint64_t(uint32_t(g));
                }
            }
        };

        for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
            const float4 f = __ldg(&row_v4[i4]);
            const int g0 = i4 << 2;
            collect2(f.x, g0 + 0);
            collect2(f.y, g0 + 1);
            collect2(f.z, g0 + 2);
            collect2(f.w, g0 + 3);
        }
        for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS)
            collect2(__ldg(&row_scores[g]), g);
        __syncthreads();

        const int base_cnt = int(s_sel_cnt);
        const int cand_cnt = int(s_tie_cnt);
        const int need_rem = s_need;
        if (need_rem > 0 && cand_cnt > 0) {
            uint64_t cand_keys[kCandItems];
#pragma unroll
            for (int j = 0; j < kCandItems; ++j) {
                const int k = tid + j * THREADS;
                cand_keys[j] = (k < cand_cnt) ? smem.u.cand[k] : UINT64_MAX;
            }
            __syncthreads();
            CandSort(smem.u.cand_sort).Sort(cand_keys);
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kCandItems; ++j) {
                const int rank = tid * kCandItems + j;
                if (rank < need_rem && base_cnt + rank < top)
                    smem.sel[base_cnt + rank] = int(cand_keys[j] & 0xffffffffu);
            }
            __syncthreads();
        }

        const int total_sel = (base_cnt + need_rem < top) ? (base_cnt + need_rem) : top;
        int sel_keys[kIntItems];
#pragma unroll
        for (int j = 0; j < kIntItems; ++j) {
            const int k = tid + j * THREADS;
            sel_keys[j] = (k < total_sel) ? smem.sel[k] : 0x7fffffff;
        }
        __syncthreads();
        IntSort(smem.u.int_sort).Sort(sel_keys);
        __syncthreads();

#pragma unroll
        for (int j = 0; j < kIntItems; ++j) {
            const int rank = tid * kIntItems + j;
            if (rank < top) {
                const int g = sel_keys[j];
                const int out_idx = rank * pool;
                if (g < 0x7fffffff) {
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        if (m < pool)
                            dst[out_idx + m] = g * pool + m;
                } else {
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        if (m < pool)
                            dst[out_idx + m] = -1;
                }
            }
        }
        if (tid < pool - 1) {
            const int c = tail_start + tid;
            dst[top * pool + tid] = (c < visible) ? c : -1;
        }
        return;
    }

    // Exact 12+10+10 radix fallback when boundary bucket > 2048 entries, zero bucket, or top > 1024.
    if (s_b_hi == 0u && s_zero_total == s_bucket_cnt) {
        if (tid == 0) {
            s_thresh = 0u;
            s_tie_rem = s_need;
            s_eq_total = s_bucket_cnt;
        }
        __syncthreads();
    } else {
        for (int i = tid; i < 1024; i += THREADS)
            hist[i] = 0;
        __syncthreads();

        const uint32_t b_hi = s_b_hi;
        if (b_hi > 0u) {
            for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
                const float4 f = __ldg(&row_v4[i4]);
                if (f.x > 0.0f) { const uint32_t u = __float_as_uint(f.x); if ((u >> 20) == b_hi) atomicAdd(&hist[(u >> 10) & 0x3ffu], 1u); }
                if (f.y > 0.0f) { const uint32_t u = __float_as_uint(f.y); if ((u >> 20) == b_hi) atomicAdd(&hist[(u >> 10) & 0x3ffu], 1u); }
                if (f.z > 0.0f) { const uint32_t u = __float_as_uint(f.z); if ((u >> 20) == b_hi) atomicAdd(&hist[(u >> 10) & 0x3ffu], 1u); }
                if (f.w > 0.0f) { const uint32_t u = __float_as_uint(f.w); if ((u >> 20) == b_hi) atomicAdd(&hist[(u >> 10) & 0x3ffu], 1u); }
            }
            for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS) {
                const float s = __ldg(&row_scores[g]);
                if (s > 0.0f) {
                    const uint32_t bits = __float_as_uint(s);
                    if ((bits >> 20) == b_hi)
                        atomicAdd(&hist[(bits >> 10) & 0x3ffu], 1u);
                }
            }
        } else {
            uint32_t z2 = 0;
            for (int g = tid; g < complete; g += THREADS) {
                const float s = __ldg(&row_scores[g]);
                if (s > 0.0f) {
                    const uint32_t bits = __float_as_uint(s);
                    if ((bits >> 20) == 0u)
                        atomicAdd(&hist[(bits >> 10) & 0x3ffu], 1u);
                } else {
                    ++z2;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                z2 += __shfl_down_sync(0xffffffffu, z2, off);
            if (lane == 0 && z2 > 0)
                atomicAdd(&hist[0], z2);
        }
        __syncthreads();

        if (tid < 32) {
            int acc = 0;
            for (int base = 1024 - 32; base >= 0; base -= 32) {
                const int b = base + (31 - tid);
                const int c = int(hist[b]);
                int pref = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, pref, off);
                    if (tid >= off)
                        pref += n;
                }
                const uint32_t hit = __ballot_sync(0xffffffffu, acc + pref >= s_need);
                if (hit) {
                    const int win_lane = __ffs(hit) - 1;
                    if (tid == win_lane) {
                        s_b_mid = uint32_t(b);
                        s_need -= (acc + pref - c);
                    }
                    break;
                }
                acc += __shfl_sync(0xffffffffu, pref, 31);
            }
        }
        __syncthreads();

        for (int i = tid; i < 1024; i += THREADS)
            hist[i] = 0;
        __syncthreads();

        const uint32_t top22 = (s_b_hi << 10) | s_b_mid;
        if (top22 > 0u) {
            for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
                const float4 f = __ldg(&row_v4[i4]);
                if (f.x > 0.0f) { const uint32_t u = __float_as_uint(f.x); if ((u >> 10) == top22) atomicAdd(&hist[u & 0x3ffu], 1u); }
                if (f.y > 0.0f) { const uint32_t u = __float_as_uint(f.y); if ((u >> 10) == top22) atomicAdd(&hist[u & 0x3ffu], 1u); }
                if (f.z > 0.0f) { const uint32_t u = __float_as_uint(f.z); if ((u >> 10) == top22) atomicAdd(&hist[u & 0x3ffu], 1u); }
                if (f.w > 0.0f) { const uint32_t u = __float_as_uint(f.w); if ((u >> 10) == top22) atomicAdd(&hist[u & 0x3ffu], 1u); }
            }
            for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS) {
                const float s = __ldg(&row_scores[g]);
                if (s > 0.0f) {
                    const uint32_t bits = __float_as_uint(s);
                    if ((bits >> 10) == top22)
                        atomicAdd(&hist[bits & 0x3ffu], 1u);
                }
            }
        } else {
            uint32_t z3 = 0;
            for (int g = tid; g < complete; g += THREADS) {
                const float s = __ldg(&row_scores[g]);
                if (s > 0.0f) {
                    const uint32_t bits = __float_as_uint(s);
                    if ((bits >> 10) == 0u)
                        atomicAdd(&hist[bits & 0x3ffu], 1u);
                } else {
                    ++z3;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                z3 += __shfl_down_sync(0xffffffffu, z3, off);
            if (lane == 0 && z3 > 0)
                atomicAdd(&hist[0], z3);
        }
        __syncthreads();

        if (tid < 32) {
            int acc = 0;
            for (int base = 1024 - 32; base >= 0; base -= 32) {
                const int b = base + (31 - tid);
                const int c = int(hist[b]);
                int pref = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, pref, off);
                    if (tid >= off)
                        pref += n;
                }
                const uint32_t hit = __ballot_sync(0xffffffffu, acc + pref >= s_need);
                if (hit) {
                    const int win_lane = __ffs(hit) - 1;
                    if (tid == win_lane) {
                        s_thresh = (top22 << 10) | uint32_t(b);
                        s_tie_rem = s_need - (acc + pref - c);
                        s_eq_total = uint32_t(c);
                    }
                    break;
                }
                acc += __shfl_sync(0xffffffffu, pref, 31);
            }
        }
        __syncthreads();
    }

    const uint32_t thresh = s_thresh;

    if (top <= 1024 && s_eq_total <= 1024u) {
        if (tid == 0) {
            s_sel_cnt = 0;
            s_tie_cnt = 0;
        }
        __syncthreads();

        const int want_ties = s_tie_rem;
        auto consider = [&](float s, int g) {
            const uint32_t u = (s > 0.0f) ? __float_as_uint(s) : 0u;
            if (u > thresh) {
                const uint32_t idx = atomicAdd(&s_sel_cnt, 1u);
                if (idx < uint32_t(top))
                    smem.sel[idx] = g;
            } else if (u == thresh && want_ties > 0) {
                const uint32_t tidx = atomicAdd(&s_tie_cnt, 1u);
                if (tidx < 1024u)
                    smem.u.ties[tidx] = g;
            }
        };

        for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
            const float4 f = __ldg(&row_v4[i4]);
            const int g0 = i4 << 2;
            consider(f.x, g0 + 0);
            consider(f.y, g0 + 1);
            consider(f.z, g0 + 2);
            consider(f.w, g0 + 3);
        }
        for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS)
            consider(__ldg(&row_scores[g]), g);
        __syncthreads();

        const int base_cnt = int(s_sel_cnt);
        const int tie_cnt = int(s_tie_cnt);
        if (want_ties > 0 && tie_cnt > 0) {
            if (tie_cnt > want_ties) {
                int tie_keys[kIntItems];
#pragma unroll
                for (int j = 0; j < kIntItems; ++j) {
                    const int k = tid + j * THREADS;
                    tie_keys[j] = (k < tie_cnt) ? smem.u.ties[k] : 0x7fffffff;
                }
                __syncthreads();
                IntSort(smem.u.int_sort).Sort(tie_keys);
                __syncthreads();
#pragma unroll
                for (int j = 0; j < kIntItems; ++j) {
                    const int rank = tid * kIntItems + j;
                    if (rank < want_ties && base_cnt + rank < top)
                        smem.sel[base_cnt + rank] = tie_keys[j];
                }
            } else {
                for (int k = tid; k < want_ties && k < tie_cnt; k += THREADS) {
                    if (base_cnt + k < top)
                        smem.sel[base_cnt + k] = smem.u.ties[k];
                }
            }
            __syncthreads();
        }

        const int total_sel = (base_cnt + want_ties < top) ? (base_cnt + want_ties) : top;
        int sel_keys[kIntItems];
#pragma unroll
        for (int j = 0; j < kIntItems; ++j) {
            const int k = tid + j * THREADS;
            sel_keys[j] = (k < total_sel) ? smem.sel[k] : 0x7fffffff;
        }
        __syncthreads();
        IntSort(smem.u.int_sort).Sort(sel_keys);
        __syncthreads();

#pragma unroll
        for (int j = 0; j < kIntItems; ++j) {
            const int rank = tid * kIntItems + j;
            if (rank < top) {
                const int g = sel_keys[j];
                const int out_idx = rank * pool;
                if (g < 0x7fffffff) {
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        if (m < pool)
                            dst[out_idx + m] = g * pool + m;
                } else {
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        if (m < pool)
                            dst[out_idx + m] = -1;
                }
            }
        }
        if (tid < pool - 1) {
            const int c = tail_start + tid;
            dst[top * pool + tid] = (c < visible) ? c : -1;
        }
        return;
    }

    for (int base = 0; base < complete; base += THREADS) {
        const int g = base + tid;
        uint32_t bits = 0u;
        if (g < complete) {
            const float s = __ldg(&row_scores[g]);
            bits = (s > 0.0f) ? __float_as_uint(s) : 0u;
        }
        const bool gt = (g < complete) && (bits > thresh);
        bool keep = gt;

        const int tie_rem = s_tie_rem;
        int block_eq = 0;
        if (tie_rem > 0) {
            const bool eq = (g < complete) && (bits == thresh);
            const uint32_t eq_ballot = __ballot_sync(0xffffffffu, eq);
            if (lane == 0)
                warp_eq_totals[warp] = __popc(eq_ballot);
            __syncthreads();

            int eq_prefix = 0;
            for (int w = 0; w < warp; ++w)
                eq_prefix += warp_eq_totals[w];
            for (int w = 0; w < WARPS; ++w)
                block_eq += warp_eq_totals[w];

            if (eq && (eq_prefix + __popc(eq_ballot & lane_mask)) < tie_rem)
                keep = true;
        }

        const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
        if (lane == 0)
            warp_totals[warp] = __popc(ballot);
        __syncthreads();

        int warp_prefix = 0;
        for (int w = 0; w < warp; ++w)
            warp_prefix += warp_totals[w];
        int block_total = 0;
        for (int w = 0; w < WARPS; ++w)
            block_total += warp_totals[w];

        if (keep) {
            const int rank = s_out_blocks + warp_prefix + __popc(ballot & lane_mask);
            if (rank < top) {
                const int out_idx = rank * pool;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < pool)
                        dst[out_idx + j] = g * pool + j;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_out_blocks += block_total;
            if (block_eq > 0)
                s_tie_rem = (tie_rem > block_eq) ? (tie_rem - block_eq) : 0;
        }
        __syncthreads();
    }

    for (int i = s_out_blocks * pool + tid; i < top * pool; i += THREADS)
        dst[i] = -1;

    if (tid < pool - 1) {
        const int c = tail_start + tid;
        dst[top * pool + tid] = (c < visible) ? c : -1;
    }
}

void launch_select_cells(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *scores = out->src[0];
    auto *positions = out->src[1];
    const int groups = int(scores->ne[0]);
    const int rows = int(out->ne[1]);
    const int n_sel = int(out->ne[0]);
    const int pool = out->op_params[6];
    const int top = out->op_params[7];
    const int score_stride = int(scores->nb[1] / sizeof(float));

    const auto *sc_ptr = static_cast<const float *>(scores->data);
    const auto *pos_ptr = static_cast<const int *>(positions->data);
    auto *dst_ptr = static_cast<int32_t *>(out->data);

    if (groups <= 1024 && top <= 1024) {
        qsa_select_cells_cub_kernel<4><<<rows, 256, 0, stream>>>(
            sc_ptr, score_stride, pos_ptr, dst_ptr, n_sel, pool, top);
    } else if (groups <= 2048 && top <= 2048) {
        qsa_select_cells_cub_kernel<8><<<rows, 256, 0, stream>>>(
            sc_ptr, score_stride, pos_ptr, dst_ptr, n_sel, pool, top);
    } else if (groups <= 3072 && top <= 3072) {
        qsa_select_cells_cub_kernel<12><<<rows, 256, 0, stream>>>(
            sc_ptr, score_stride, pos_ptr, dst_ptr, n_sel, pool, top);
    } else {
        qsa_select_cells_kernel<256><<<rows, 256, 0, stream>>>(
            sc_ptr, score_stride, pos_ptr, dst_ptr, n_sel, pool, top);
    }
}

// Early-publish positions + selected cells into mapped QsaMailbox ring before QKV projections.
__global__ void qsa_mailbox_publish_gather_kernel(QsaMailbox *box,
                                                  int global_layer,
                                                  int rows,
                                                  int cap,
                                                  int has_sel,
                                                  int n_sel,
                                                  int sel_stride,
                                                  const int32_t *__restrict__ positions,
                                                  const int32_t *__restrict__ sel) {
    if (box->timed_out)
        return;
    const int tid = threadIdx.x;
    const uint32_t next_seq = box->gather_published + 1;

    if (tid == 0) {
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (!box->timed_out && (next_seq - qsa_sys_load_u32(&box->ingest_completed)) > uint32_t(kQsaMailboxRing)) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 15000000000ull) {
                box->timed_out = 1;
                __threadfence_system();
                break;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(128);
#endif
        }
    }
    __syncthreads();
    if (box->timed_out)
        return;

    QsaMailboxSlot &slot = box->slots[next_seq & (kQsaMailboxRing - 1)];
    if (tid == 0) {
        slot.op = QSA_MAILBOX_GATHER_AND_INGEST;
        slot.layer = global_layer;
        slot.rows = rows;
        slot.cap = cap;
        slot.has_sel = has_sel;
        slot.n_sel = n_sel;
    }
    if (tid < rows)
        slot.pos[tid] = positions[tid];

    if (has_sel) {
        const int total = rows * n_sel;
        if (sel_stride == n_sel && ((reinterpret_cast<uintptr_t>(sel) | reinterpret_cast<uintptr_t>(slot.sel)) & 15u) == 0) {
            const auto *src4 = reinterpret_cast<const int4 *>(sel);
            auto *dst4 = reinterpret_cast<int4 *>(slot.sel);
            const int n4 = total >> 2;
            for (int i = tid; i < n4; i += blockDim.x)
                dst4[i] = src4[i];
            for (int i = (n4 << 2) + tid; i < total; i += blockDim.x)
                slot.sel[i] = sel[i];
        } else if (sel_stride == n_sel) {
            for (int i = tid; i < total; i += blockDim.x)
                slot.sel[i] = sel[i];
        } else {
            for (int i = tid; i < total; i += blockDim.x)
                slot.sel[i] = sel[(i / n_sel) * sel_stride + (i % n_sel)];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0)
        qsa_sys_store_u32(&box->gather_published, next_seq);
}

// Export newly computed kf/vf [rows * row_bytes] to mapped QsaMailboxSlot in a single block for async host/SSD ingest.
__global__ void qsa_mailbox_export_kv_kernel(QsaMailbox *box,
                                             const uint4 *__restrict__ kf,
                                             const uint4 *__restrict__ vf,
                                             int total_u4) {
    if (box->timed_out)
        return;
    const uint32_t seq = box->gather_published;
    QsaMailboxSlot &slot = box->slots[seq & (kQsaMailboxRing - 1)];
    auto *dk = reinterpret_cast<uint4 *>(slot.k_cur);
    auto *dv = reinterpret_cast<uint4 *>(slot.v_cur);
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        dk[i] = kf[i];
        dv[i] = vf[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
        qsa_sys_store_u32(&box->kv_published, seq);
}

__global__ void qsa_mailbox_wait_gather_kernel(QsaMailbox *box) {
    if (box->timed_out)
        return;
    const uint32_t seq = box->gather_published;
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (!box->timed_out && int32_t(qsa_sys_load_u32(&box->gather_completed) - seq) < 0) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 > 15000000000ull) {
            box->timed_out = 1;
            __threadfence_system();
            return;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(128);
#endif
    }
}

__global__ void qsa_mailbox_publish_write_kernel(QsaMailbox *box,
                                                 int global_layer,
                                                 int rows,
                                                 int total_u4,
                                                 const uint4 *__restrict__ kf,
                                                 const uint4 *__restrict__ vf,
                                                 const int32_t *__restrict__ positions) {
    if (box->timed_out)
        return;
    const int tid = threadIdx.x;
    const uint32_t next_seq = box->gather_published + 1;

    if (tid == 0) {
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (!box->timed_out && (next_seq - qsa_sys_load_u32(&box->ingest_completed)) > uint32_t(kQsaMailboxRing)) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 15000000000ull) {
                box->timed_out = 1;
                __threadfence_system();
                break;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(128);
#endif
        }
    }
    __syncthreads();
    if (box->timed_out)
        return;

    QsaMailboxSlot &slot = box->slots[next_seq & (kQsaMailboxRing - 1)];
    if (tid == 0) {
        slot.op = QSA_MAILBOX_WRITE_ONLY;
        slot.layer = global_layer;
        slot.rows = rows;
        slot.cap = 0;
        slot.has_sel = 0;
        slot.n_sel = 0;
    }
    if (tid < rows)
        slot.pos[tid] = positions[tid];

    auto *dk = reinterpret_cast<uint4 *>(slot.k_cur);
    auto *dv = reinterpret_cast<uint4 *>(slot.v_cur);
    for (int i = tid; i < total_u4; i += blockDim.x) {
        dk[i] = kf[i];
        dv[i] = vf[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        qsa_sys_store_u32(&box->kv_published, next_seq);
        qsa_sys_store_u32(&box->gather_published, next_seq);
    }
}

__global__ void qsa_mailbox_wait_ingest_kernel(QsaMailbox *box, int32_t *out_flag) {
    if (!box->timed_out) {
        const uint32_t seq = box->gather_published;
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (!box->timed_out && int32_t(qsa_sys_load_u32(&box->ingest_completed) - seq) < 0) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 > 15000000000ull) {
                box->timed_out = 1;
                __threadfence_system();
                break;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(128);
#endif
        }
    }
    *out_flag = 1;
}

// Fused CUDA-Graph-safe scatter + KV/mask assembler (64 threads = exact 1024B / 16B row width, zero idle warps).
// Single-read PCIe/VRAM path: missed cells are read from staging ONCE into registers and written simultaneously
// to both out_k/out_v and persistent k_cache/v_cache, cutting PCIe mapped traffic in half.
__global__ void qsa_scatter_and_assemble_kernel(uint4 *__restrict__ out_k,
                                                uint4 *__restrict__ out_v,
                                                uint4 *__restrict__ out_mask,
                                                uint4 *__restrict__ k_cache,
                                                uint4 *__restrict__ v_cache,
                                                const uint4 *__restrict__ kf_cur,
                                                const uint4 *__restrict__ vf_cur,
                                                const uint8_t *__restrict__ staging,
                                                int cap,
                                                int query_rows,
                                                int vecs_per_row) {
    __shared__ uint64_t s_off_missed_k;
    __shared__ uint64_t s_off_missed_v;
    __shared__ uint64_t s_off_mask;
    __shared__ int32_t s_active_cells;
    __shared__ int32_t s_mask_stride;
    __shared__ int32_t s_cur_slot;
    __shared__ int32_t s_code;
    __shared__ int32_t s_prom_slot;

    const int idx = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid == 0) {
        const auto *hdr = reinterpret_cast<const QsaDevicePlanHeader *>(staging);
        s_off_missed_k = hdr->off_missed_k;
        s_off_missed_v = hdr->off_missed_v;
        s_off_mask = hdr->off_mask;
        const int32_t active = hdr->active_cells;
        s_active_cells = active;
        s_mask_stride = hdr->mask_stride;
        s_cur_slot = (kf_cur && idx < hdr->cur_rows) ? hdr->cur_promote[idx] : -1;
        int32_t code = 0;
        int32_t prom = -1;
        if (idx < active) {
            code = reinterpret_cast<const int32_t *>(staging + hdr->off_src_ids)[idx];
            if (code < 0 && code > -kQsaDirectCurBase && hdr->has_promotions) {
                const int m = (-code) - 1;
                prom = reinterpret_cast<const int32_t *>(staging + hdr->off_promote)[m];
            }
        }
        s_code = code;
        s_prom_slot = prom;
    }
    __syncthreads();

    // 1. Scatter newly promoted current-step cells directly on GPU (only blocks 0..cur_rows-1).
    if (k_cache && v_cache && s_cur_slot > 0) {
        uint4 *dk = k_cache + size_t(s_cur_slot) * vecs_per_row;
        uint4 *dv = v_cache + size_t(s_cur_slot) * vecs_per_row;
        const uint4 *sk = kf_cur + size_t(idx) * vecs_per_row;
        const uint4 *sv = vf_cur + size_t(idx) * vecs_per_row;
        for (int j = tid; j < vecs_per_row; j += blockDim.x) {
            dk[j] = sk[j];
            dv[j] = sv[j];
        }
    }

    // 2. Assemble compact K and V rows [0 .. cap - 1] & fuse historical cache promotion from registers.
    uint4 *dk = out_k + size_t(idx) * vecs_per_row;
    uint4 *dv = out_v + size_t(idx) * vecs_per_row;
    if (idx >= s_active_cells) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        for (int j = tid; j < vecs_per_row; j += blockDim.x) {
            dk[j] = zero;
            dv[j] = zero;
        }
    } else {
        const int code = s_code;
        if (code > 0) {
            const uint4 *sk = k_cache + size_t(code) * vecs_per_row;
            const uint4 *sv = v_cache + size_t(code) * vecs_per_row;
            for (int j = tid; j < vecs_per_row; j += blockDim.x) {
                dk[j] = sk[j];
                dv[j] = sv[j];
            }
        } else if (code <= -kQsaDirectCurBase) {
            const int tok = (-code) - kQsaDirectCurBase;
            const uint4 *sk = kf_cur + size_t(tok) * vecs_per_row;
            const uint4 *sv = vf_cur + size_t(tok) * vecs_per_row;
            for (int j = tid; j < vecs_per_row; j += blockDim.x) {
                dk[j] = sk[j];
                dv[j] = sv[j];
            }
        } else {
            const int m = (-code) - 1;
            const auto *sk = reinterpret_cast<const uint4 *>(staging + s_off_missed_k) + size_t(m) * vecs_per_row;
            const auto *sv = reinterpret_cast<const uint4 *>(staging + s_off_missed_v) + size_t(m) * vecs_per_row;
            const int pslot = (k_cache && v_cache) ? s_prom_slot : -1;
            if (pslot > 0) {
                uint4 *pk = k_cache + size_t(pslot) * vecs_per_row;
                uint4 *pv = v_cache + size_t(pslot) * vecs_per_row;
                for (int j = tid; j < vecs_per_row; j += blockDim.x) {
                    const uint4 rk = sk[j];
                    const uint4 rv = sv[j];
                    dk[j] = rk;
                    dv[j] = rv;
                    pk[j] = rk;
                    pv[j] = rv;
                }
            } else {
                for (int j = tid; j < vecs_per_row; j += blockDim.x) {
                    dk[j] = sk[j];
                    dv[j] = sv[j];
                }
            }
        }
    }

    // 3. Expand compact [mask_stride, query_rows] FP16 mask into [cap, query_rows] with -inf tail fill on GPU.
    const int dst_row_u4 = cap / 8;
    const int src_row_u4 = s_mask_stride / 8;
    const int total_mask_u4 = dst_row_u4 * query_rows;
    const auto *src_mask = reinterpret_cast<const uint4 *>(staging + s_off_mask);
    const uint4 neg_inf_u4 = make_uint4(0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u);
    const int gstride = int(gridDim.x) * int(blockDim.x);
    for (int i = idx * int(blockDim.x) + tid; i < total_mask_u4; i += gstride) {
        const int r = i / dst_row_u4;
        const int col_u4 = i - r * dst_row_u4;
        out_mask[i] = (col_u4 < src_row_u4) ? src_mask[size_t(r) * src_row_u4 + col_u4] : neg_inf_u4;
    }
}

void launch_assemble_kv(ggml_tensor *out, cudaStream_t stream, void *ctx_ptr) {
    const auto *p = static_cast<const QsaCudaAssembleArgs *>(ctx_ptr);
    const int vecs = p->row_bytes / int(sizeof(uint4));
    auto *base = static_cast<uint8_t *>(out->data);
    const size_t kv_plane = size_t(p->cap) * size_t(p->row_bytes);
    auto *out_k = reinterpret_cast<uint4 *>(base);
    auto *out_v = reinterpret_cast<uint4 *>(base + kv_plane);
    auto *out_mask = reinterpret_cast<uint4 *>(base + 2 * kv_plane);
    const auto *staging = static_cast<const uint8_t *>(p->d_staging);

    qsa_scatter_and_assemble_kernel<<<p->cap, 64, 0, stream>>>(
        out_k, out_v, out_mask,
        static_cast<uint4 *>(p->d_k_cache),
        static_cast<uint4 *>(p->d_v_cache),
        nullptr, nullptr,
        staging, p->cap, p->query_rows, vecs);
}

void launch_mailbox_publish_gather(ggml_tensor *out, cudaStream_t stream, void *) {
    QsaMailbox *dev_box = nullptr;
    std::memcpy(&dev_box, out->op_params + 4, sizeof(void *));
    const int global_layer = out->op_params[6];
    const int cap = out->op_params[7];
    const int has_sel = out->op_params[14];

    const auto *pos = out->src[0];
    const int rows = int(pos->ne[0]);
    const int32_t *sel_ptr = nullptr;
    int n_sel = 0, sel_stride = 0;
    if (has_sel) {
        const auto *sel = out->src[1];
        sel_ptr = static_cast<const int32_t *>(sel->data);
        n_sel = int(sel->ne[0]);
        sel_stride = int(sel->nb[1] / sizeof(int32_t));
    }

    qsa_mailbox_publish_gather_kernel<<<1, 256, 0, stream>>>(
        dev_box, global_layer, rows, cap, has_sel, n_sel, sel_stride,
        static_cast<const int32_t *>(pos->data), sel_ptr);
}

void launch_mailbox_finish_gather(ggml_tensor *out, cudaStream_t stream, void *ctx_ptr) {
    const auto *ctx = static_cast<const QsaLayerDeviceCtx *>(ctx_ptr);
    const int cap = out->op_params[6];
    const int query_rows = out->op_params[7];
    const int vecs = ctx->row_bytes / int(sizeof(uint4));
    const int total_u4 = query_rows * vecs;

    const auto *kf = reinterpret_cast<const uint4 *>(out->src[1]->data);
    const auto *vf = reinterpret_cast<const uint4 *>(out->src[2]->data);

    qsa_mailbox_export_kv_kernel<<<1, 256, 0, stream>>>(ctx->d_mailbox, kf, vf, total_u4);
    qsa_mailbox_wait_gather_kernel<<<1, 1, 0, stream>>>(ctx->d_mailbox);

    auto *base = static_cast<uint8_t *>(out->data);
    const size_t kv_plane = size_t(cap) * size_t(ctx->row_bytes);
    auto *out_k = reinterpret_cast<uint4 *>(base);
    auto *out_v = reinterpret_cast<uint4 *>(base + kv_plane);
    auto *out_mask = reinterpret_cast<uint4 *>(base + 2 * kv_plane);

    qsa_scatter_and_assemble_kernel<<<cap, 64, 0, stream>>>(
        out_k, out_v, out_mask,
        static_cast<uint4 *>(ctx->d_k_cache),
        static_cast<uint4 *>(ctx->d_v_cache),
        kf, vf,
        static_cast<const uint8_t *>(ctx->d_mailbox_staging),
        cap, query_rows, vecs);
}

void launch_mailbox_write_only(ggml_tensor *out, cudaStream_t stream, void *ctx_ptr) {
    const auto *ctx = static_cast<const QsaLayerDeviceCtx *>(ctx_ptr);
    const int global_layer = out->op_params[6];
    const int rows = out->op_params[7];
    const int vecs = ctx->row_bytes / int(sizeof(uint4));
    const int total_u4 = rows * vecs;

    const auto *kf = reinterpret_cast<const uint4 *>(out->src[0]->data);
    const auto *vf = reinterpret_cast<const uint4 *>(out->src[1]->data);
    const auto *pos = static_cast<const int32_t *>(out->src[2]->data);

    qsa_mailbox_publish_write_kernel<<<1, 256, 0, stream>>>(
        ctx->d_mailbox, global_layer, rows, total_u4, kf, vf, pos);
    qsa_mailbox_wait_ingest_kernel<<<1, 1, 0, stream>>>(
        ctx->d_mailbox, static_cast<int32_t *>(out->data));
}

} // namespace

bool qsa_cuda_fp8_index_supported() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const bool ok = (major > 8) || (major == 8 && minor >= 9);
    cached.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

void qsa_cuda_alloc_device(void **ptr, size_t bytes) {
    check_cuda(cudaMalloc(ptr, bytes), "cudaMalloc QSA cache");
}

void qsa_cuda_free_device(void *ptr) {
    if (ptr)
        cudaFree(ptr);
}

void qsa_cuda_memset_device(void *ptr, int value, size_t bytes) {
    check_cuda(cudaMemset(ptr, value, bytes), "cudaMemset QSA cache");
}

void qsa_cuda_alloc_pinned(void **ptr, size_t bytes) {
    check_cuda(cudaHostAlloc(ptr, bytes, cudaHostAllocDefault), "cudaHostAlloc QSA staging");
}

void qsa_cuda_alloc_mapped(void **host_ptr, void **dev_ptr, size_t bytes) {
    check_cuda(cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped), "cudaHostAllocMapped QSA mailbox");
    check_cuda(cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0), "cudaHostGetDevicePointer QSA mailbox");
}

void qsa_cuda_free_pinned(void *ptr) {
    if (ptr)
        cudaFreeHost(ptr);
}

void *qsa_cuda_create_stream() {
    cudaStream_t s = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate QSA");
    return s;
}

void qsa_cuda_destroy_stream(void *s) {
    if (s)
        cudaStreamDestroy(static_cast<cudaStream_t>(s));
}

void qsa_cuda_upload_sync(void *dst_dev, const void *src_pinned, size_t bytes, void *stream) {
    auto s = static_cast<cudaStream_t>(stream);
    check_cuda(cudaMemcpyAsync(dst_dev, src_pinned, bytes, cudaMemcpyHostToDevice, s), "QSA H2D upload");
    check_cuda(cudaStreamSynchronize(s), "QSA H2D sync");
}

Tensor *qsa_cuda_update_index_keys(ggml_context *c, Tensor *k_raw, Tensor *raw_ring,
                                   Tensor *pooled_keys, Tensor *k_norm, Tensor *positions,
                                   int pool, int rot, float eps, float base) {
    GGML_ASSERT(pool == 4 && k_raw->ne[0] == 128 && raw_ring->ne[0] == 128 && pooled_keys->ne[0] == 128);
    GGML_ASSERT(k_raw->type == GGML_TYPE_F32 && raw_ring->type == GGML_TYPE_F16 &&
                (pooled_keys->type == GGML_TYPE_F16 || pooled_keys->type == GGML_TYPE_I8) && k_norm->type == GGML_TYPE_F32);
    Tensor *args[]{k_raw, raw_ring, pooled_keys, k_norm, positions};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 5, require_cuda_op, 1, nullptr);
    const float theta_scale = std::pow(base, -2.0f / float(rot));
    node->op_params[6] = rot;
    std::memcpy(node->op_params + 7, &eps, sizeof(float));
    std::memcpy(node->op_params + 14, &theta_scale, sizeof(float));
    qwenedge_cuda_attach(node, launch_update_index_keys, nullptr);
    ggml_set_name(node, "qsa_update_index_keys");
    return node;
}

Tensor *qsa_cuda_select_cells(ggml_context *c, Tensor *scores, Tensor *positions,
                              Tensor *dep, int pool, int top) {
    GGML_ASSERT(pool == 4 && top > 0 && scores->type == GGML_TYPE_F32);
    const int n_sel = top * pool + (pool - 1);
    Tensor *args[]{scores, positions, dep};
    const int n_args = dep ? 3 : 2;
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, n_sel, scores->ne[1], 1, 1, args, n_args, require_cuda_op, 1, nullptr);
    node->op_params[6] = pool;
    node->op_params[7] = top;
    qwenedge_cuda_attach(node, launch_select_cells, nullptr);
    ggml_set_name(node, "qsa_select_cells");
    return node;
}

Tensor *qsa_cuda_assemble_kv(ggml_context *c, Tensor *gather_dep, size_t total_bytes,
                             const QsaCudaAssembleArgs &args) {
    Tensor *inputs[]{gather_dep};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(total_bytes), 1, 1, 1, inputs, 1, require_cuda_op, 1, nullptr);
    static_assert(sizeof(void *) == 8);
    std::memcpy(node->op_params + 4, &args.d_k_cache, sizeof(void *));
    std::memcpy(node->op_params + 6, &args.d_v_cache, sizeof(void *));
    std::memcpy(node->op_params + 14, &args.d_staging, sizeof(void *));
    const uint64_t packed = (uint64_t(uint32_t(args.cap)) << 32) |
                            (uint64_t(uint16_t(args.query_rows)) << 16) |
                            uint64_t(uint16_t(args.row_bytes));
    qwenedge_cuda_attach(node, [](ggml_tensor *out, cudaStream_t stream, void *packed_ptr) {
        QsaCudaAssembleArgs a{};
        std::memcpy(&a.d_k_cache, out->op_params + 4, sizeof(void *));
        std::memcpy(&a.d_v_cache, out->op_params + 6, sizeof(void *));
        std::memcpy(&a.d_staging, out->op_params + 14, sizeof(void *));
        const uint64_t pk = reinterpret_cast<uintptr_t>(packed_ptr);
        a.row_bytes = int(pk & 0xffffu);
        a.query_rows = int((pk >> 16) & 0xffffu);
        a.cap = int(uint32_t(pk >> 32));
        launch_assemble_kv(out, stream, &a);
    }, reinterpret_cast<void *>(static_cast<uintptr_t>(packed)));
    ggml_set_name(node, "qsa_assemble_kv");
    return node;
}

Tensor *qsa_cuda_mailbox_publish_gather(ggml_context *c, Tensor *positions, Tensor *sel_or_dep,
                                        QsaMailbox *dev_box, int global_layer, int cap, bool has_sel) {
    Tensor *inputs[]{positions, sel_or_dep};
    const int n_inputs = sel_or_dep ? 2 : 1;
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, inputs, n_inputs, require_cuda_op, 1, nullptr);
    std::memcpy(node->op_params + 4, &dev_box, sizeof(void *));
    node->op_params[6] = global_layer;
    node->op_params[7] = cap;
    node->op_params[14] = int(has_sel);
    qwenedge_cuda_attach(node, launch_mailbox_publish_gather, nullptr);
    ggml_set_name(node, "qsa_mailbox_publish");
    return node;
}

Tensor *qsa_cuda_mailbox_finish_gather(ggml_context *c, Tensor *pub_dep, Tensor *kf, Tensor *vf,
                                       size_t total_bytes, const QsaLayerDeviceCtx *dev_ctx,
                                       int cap, int query_rows) {
    GGML_ASSERT(ggml_is_contiguous(kf) && ggml_is_contiguous(vf));
    Tensor *inputs[]{pub_dep, kf, vf};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(total_bytes), 1, 1, 1, inputs, 3, require_cuda_op, 1, nullptr);
    node->op_params[6] = cap;
    node->op_params[7] = query_rows;
    qwenedge_cuda_attach(node, launch_mailbox_finish_gather, const_cast<QsaLayerDeviceCtx *>(dev_ctx));
    ggml_set_name(node, "qsa_mailbox_assemble");
    return node;
}

Tensor *qsa_cuda_mailbox_write_only(ggml_context *c, Tensor *kf, Tensor *vf, Tensor *positions,
                                    const QsaLayerDeviceCtx *dev_ctx, int global_layer, int rows) {
    GGML_ASSERT(ggml_is_contiguous(kf) && ggml_is_contiguous(vf));
    Tensor *inputs[]{kf, vf, positions};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, inputs, 3, require_cuda_op, 1, nullptr);
    node->op_params[6] = global_layer;
    node->op_params[7] = rows;
    qwenedge_cuda_attach(node, launch_mailbox_write_only, const_cast<QsaLayerDeviceCtx *>(dev_ctx));
    ggml_set_name(node, "qsa_mailbox_write");
    return node;
}


namespace {

// ============================================================================
// Direct CUDA Sparse QSA FlashAttention + Zero-Sync Pinned-Host KV Write
// Works transparently on both GPU VRAM KV and cudaHostAllocMapped Pinned RAM KV.
// ============================================================================

// Safety margin (in cells) reserved in the GPU hot ring so that any speculative
// verify rollback (up to 16 rejected draft tokens written ahead of committed pos)
// can never alias or corrupt a historical cell still treated as hot.
constexpr int kQsaHotRollbackGuard = 32;

__global__ void qsa_write_kv_mapped_kernel(const float *__restrict__ k_cur,
                                           const float *__restrict__ v_cur,
                                           const int *__restrict__ positions,
                                           __half *__restrict__ k_dst,
                                           __half *__restrict__ v_dst,
                                           __half *__restrict__ k_hot,
                                           __half *__restrict__ v_hot,
                                           int hot_cells, int hot_mask,
                                           int kv_elems, int rows) {
    const int row = int(blockIdx.y);
    const int idx2 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int half2_elems = kv_elems >> 1;
    if (row >= rows || idx2 >= half2_elems) return;
    const int pos = positions[row];
    const float2 kf = reinterpret_cast<const float2 *>(k_cur + size_t(row) * kv_elems)[idx2];
    const float2 vf = reinterpret_cast<const float2 *>(v_cur + size_t(row) * kv_elems)[idx2];
    const __half2 kh2 = __float22half2_rn(kf);
    const __half2 vh2 = __float22half2_rn(vf);
    reinterpret_cast<__half2 *>(k_dst + size_t(pos) * kv_elems)[idx2] = kh2;
    reinterpret_cast<__half2 *>(v_dst + size_t(pos) * kv_elems)[idx2] = vh2;
    // Dual-write into GDDR7 hot ring. Guard `row >= rows - hot_cells` prevents
    // concurrent CTA write-races when a prefill chunk is larger than the ring.
    if (k_hot && hot_cells > 0 && row >= rows - hot_cells) {
        const int hslot = hot_mask ? (pos & hot_mask) : (pos % hot_cells);
        reinterpret_cast<__half2 *>(k_hot + size_t(hslot) * kv_elems)[idx2] = kh2;
        reinterpret_cast<__half2 *>(v_hot + size_t(hslot) * kv_elems)[idx2] = vh2;
    }
}

// Quantized QSA KV writer (head_dim=256): 1 warp (32 threads) per 32-element group.
// Fmt == 3 (NVFP4): FWHT-256 + 16-elem E2M1+E4M3 pack for both K and V -> 144 B/head ([128 B nibbles][16 B E4M3 scales]).
// 1 warp (32 threads) per (head, is_v, row); lane owns 8 consecutive dims [8*lane .. 8*lane+7].
__global__ void qsa_write_kv_nvfp4_kernel(const float *__restrict__ k_cur,
                                          const float *__restrict__ v_cur,
                                          const int *__restrict__ positions,
                                          uint8_t *__restrict__ k_dst,
                                          uint8_t *__restrict__ v_dst,
                                          uint8_t *__restrict__ k_hot,
                                          uint8_t *__restrict__ v_hot,
                                          int hot_cells, int hot_mask, int kv_heads) {
    const int row = int(blockIdx.y);
    const int pos = positions[row];
    if (pos < 0) return;
    const int bid = int(blockIdx.x);
    const bool is_v = (bid >= kv_heads);
    const int h = is_v ? (bid - kv_heads) : bid;
    const int lane = int(threadIdx.x); // 0..31

    const float *src = (is_v ? v_cur : k_cur) + (size_t(row) * kv_heads + h) * 256 + lane * 8;
    const float4 a0 = *reinterpret_cast<const float4 *>(src);
    const float4 a1 = *reinterpret_cast<const float4 *>(src + 4);
    float r[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    qsa_nvfp4::fwht256_cont8(r, lane, 0.0625f);

    float amax = fmaxf(fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3]))),
                       fmaxf(fmaxf(fabsf(r[4]), fabsf(r[5])), fmaxf(fabsf(r[6]), fabsf(r[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const uint8_t sc_byte = qsa_nvfp4::group_scale_e4m3(amax);
    const float s = qsa_nvfp4::e4m3_to_float(sc_byte);
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    const uint32_t packed = qsa_nvfp4::pack_e2m1_x8(r, inv_s);

    auto store_row = [&](uint8_t *base, int cell_row) {
        if (!base) return;
        uint8_t *dst = base + (size_t(cell_row) * kv_heads + h) * 144;
        reinterpret_cast<uint32_t *>(dst)[lane] = packed;
        if ((lane & 1) == 0) dst[128 + (lane >> 1)] = sc_byte;
    };
    store_row(is_v ? v_dst : k_dst, pos);
    if (hot_cells > 0) {
        const int hrow = hot_mask ? (pos & hot_mask) : (pos % hot_cells);
        store_row(is_v ? v_hot : k_hot, hrow);
    }
}

// Fmt == 1 (Q8):   K & V each 272 B/head ([256 int8][8 fp16 scales])
// Fmt == 2 (K8V4): K 272 B/head ([256 int8][8 fp16 scales]), V 160 B/head ([128 uint8 nibbles][8 half2(scale,min)])
template <int Fmt>
__global__ void qsa_write_kv_quant_kernel(const float *__restrict__ k_cur,
                                          const float *__restrict__ v_cur,
                                          const int *__restrict__ positions,
                                          uint8_t *__restrict__ k_dst,
                                          uint8_t *__restrict__ v_dst,
                                          uint8_t *__restrict__ k_hot,
                                          uint8_t *__restrict__ v_hot,
                                          int hot_cells, int hot_mask,
                                          int kv_heads, int rows) {
    const int row = int(blockIdx.y);
    const int grp_all = int(blockIdx.x);
    if (row >= rows || grp_all >= kv_heads * 8) return;
    const int kvh  = grp_all >> 3;
    const int grp  = grp_all & 7;
    const int lane = int(threadIdx.x);
    const int pos  = positions[row];
    const int kv_elems = kv_heads * 256;
    const int elem_off = (kvh << 8) + (grp << 5) + lane;
    const float kf = k_cur[size_t(row) * kv_elems + elem_off];
    const float vf = v_cur[size_t(row) * kv_elems + elem_off];
    const bool do_hot = (k_hot != nullptr) && (hot_cells > 0) && (row >= rows - hot_cells);
    const int hslot = do_hot ? (hot_mask ? (pos & hot_mask) : (pos % hot_cells)) : 0;

    // K: per-32 symmetric INT8 + FP16 scale (272 B/head).
    float kamax = fabsf(kf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, off));
    const float kscale = kamax * (1.0f / 127.0f);
    const float kinv   = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
    const int8_t kq    = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kf * kinv))));
    const __half ksh   = __float2half_rn(kscale);
    const size_t k_off = (size_t(pos) * kv_heads + kvh) * 272;
    reinterpret_cast<int8_t *>(k_dst + k_off)[(grp << 5) + lane] = kq;
    if (lane == 0) reinterpret_cast<__half *>(k_dst + k_off + 256)[grp] = ksh;
    if (do_hot) {
        const size_t kh_off = (size_t(hslot) * kv_heads + kvh) * 272;
        reinterpret_cast<int8_t *>(k_hot + kh_off)[(grp << 5) + lane] = kq;
        if (lane == 0) reinterpret_cast<__half *>(k_hot + kh_off + 256)[grp] = ksh;
    }

    if constexpr (Fmt == 1) {
        // V: per-32 symmetric INT8 + FP16 scale (272 B/head).
        float vamax = fabsf(vf);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, off));
        const float vscale = vamax * (1.0f / 127.0f);
        const float vinv   = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        const int8_t vq    = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf * vinv))));
        const __half vsh   = __float2half_rn(vscale);
        const size_t v_off = (size_t(pos) * kv_heads + kvh) * 272;
        reinterpret_cast<int8_t *>(v_dst + v_off)[(grp << 5) + lane] = vq;
        if (lane == 0) reinterpret_cast<__half *>(v_dst + v_off + 256)[grp] = vsh;
        if (do_hot) {
            const size_t vh_off = (size_t(hslot) * kv_heads + kvh) * 272;
            reinterpret_cast<int8_t *>(v_hot + vh_off)[(grp << 5) + lane] = vq;
            if (lane == 0) reinterpret_cast<__half *>(v_hot + vh_off + 256)[grp] = vsh;
        }
    } else {
        // V: per-32 asymmetric 4-bit (0..15) + FP16 (scale, min) pair (160 B/head).
        float vmin = vf, vmax = vf;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, off));
            vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
        }
        const float span   = vmax - vmin;
        const float vscale = span * (1.0f / 15.0f);
        const float vinv   = (span > 0.0f) ? (15.0f / span) : 0.0f;
        const uint32_t vq  = uint32_t(max(0, min(15, __float2int_rn((vf - vmin) * vinv))));
        const uint32_t vqh = __shfl_xor_sync(0xffffffffu, vq, 1);
        const uint8_t pack = uint8_t(vq | (vqh << 4));
        const __half2 vsm  = __floats2half2_rn(vscale, vmin);
        const size_t v_off = (size_t(pos) * kv_heads + kvh) * 160;
        if ((lane & 1) == 0) v_dst[v_off + (grp << 4) + (lane >> 1)] = pack;
        if (lane == 0) reinterpret_cast<__half2 *>(v_dst + v_off + 128)[grp] = vsm;
        if (do_hot) {
            const size_t vh_off = (size_t(hslot) * kv_heads + kvh) * 160;
            if ((lane & 1) == 0) v_hot[vh_off + (grp << 4) + (lane >> 1)] = pack;
            if (lane == 0) reinterpret_cast<__half2 *>(v_hot + vh_off + 128)[grp] = vsm;
        }
    }
}

// High-throughput coalesced Sparse QSA Prefill (head_dim = 256, GQA = 8 or 12).
// cell_map sentinel protocol: -1 = unmarked (via 0xff memset), -2 = marked / overflow, >= 0 = staged slot.
__global__ void qsa_dedup_gather_kv_kernel(const void *__restrict__ k_src,
                                           const void *__restrict__ v_src,
                                           const void *__restrict__ k_hot,
                                           const void *__restrict__ v_hot,
                                           int hot_cells, int hot_mask,
                                           const int *__restrict__ positions,
                                           int total_rows,
                                           void *__restrict__ k_dst,
                                           void *__restrict__ v_dst,
                                           const int *__restrict__ unique_cells,
                                           const int *__restrict__ unique_cnt,
                                           int max_stage, int k_u4_stride, int v_u4_stride) {
    const int total = unique_cnt ? *unique_cnt : max_stage;
    if (total <= 0 || total > max_stage) return;
    const int lane = int(threadIdx.x);
    const int max_pos = (positions && total_rows > 0) ? positions[total_rows - 1] : -1;
    const int hot_start = (k_hot && hot_cells > kQsaHotRollbackGuard && max_pos >= 0)
        ? max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard))
        : (max_pos + 1);
    const auto *ks_cold = reinterpret_cast<const uint4 *>(k_src);
    const auto *vs_cold = reinterpret_cast<const uint4 *>(v_src);
    const auto *ks_hot = reinterpret_cast<const uint4 *>(k_hot);
    const auto *vs_hot = reinterpret_cast<const uint4 *>(v_hot);
    auto *kd = reinterpret_cast<uint4 *>(k_dst);
    auto *vd = reinterpret_cast<uint4 *>(v_dst);
    for (int slot = int(blockIdx.x); slot < total; slot += int(gridDim.x)) {
        const int c = unique_cells ? unique_cells[slot] : slot;
        const bool is_hot = (ks_hot != nullptr) && (c >= hot_start) && (c <= max_pos);
        const int src_row = is_hot ? (hot_mask ? (c & hot_mask) : (c % hot_cells)) : c;
        if (lane < k_u4_stride) {
            const uint4 *ks = is_hot ? ks_hot : ks_cold;
            __stcg(kd + size_t(slot) * k_u4_stride + lane, __ldcs(ks + size_t(src_row) * k_u4_stride + lane));
        }
        if (lane < v_u4_stride) {
            const uint4 *vs = is_hot ? vs_hot : vs_cold;
            __stcg(vd + size_t(slot) * v_u4_stride + lane, __ldcs(vs + size_t(src_row) * v_u4_stride + lane));
        }
    }
}

// Persistent inter-tile delta staging for pinned-host QSA Prefill:
// Only cold (host-resident) cells not already present in cell_map are inserted and fetched over PCIe.
// Hot GPU ring cells are read directly from k_hot/v_hot via bit-30 tagging (0x40000000) without staging.
__global__ void qsa_dedup_insert_cold_kernel(const int *__restrict__ sel_ids,
                                             int *__restrict__ cell_map,
                                             int *__restrict__ unique_cells,
                                             int *__restrict__ state,
                                             const int *__restrict__ positions,
                                             int total_rows, int hot_cells, bool has_hot,
                                             int total_refs, int window, int max_stage,
                                             bool only_if_reset) {
    if (only_if_reset && state[2] == 0) return;
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total_refs) return;
    const int c = sel_ids[idx];
    if (c < 0 || c >= window) return;
    if (has_hot && hot_cells > kQsaHotRollbackGuard && positions && total_rows > 0) {
        const int max_pos = positions[total_rows - 1];
        if (max_pos >= 0) {
            const int hot_start = max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard));
            if (c >= hot_start && c <= max_pos) return;
        }
    }
    if (cell_map[c] != -1) return;
    if (atomicCAS(&cell_map[c], -1, -2) == -1) {
        const int slot = atomicAdd(&state[0], 1);
        if (slot < max_stage) {
            unique_cells[slot] = c;
            cell_map[c] = slot;
        }
    }
}

__global__ void qsa_dedup_reset_if_full_kernel(int *__restrict__ cell_map,
                                               const int *__restrict__ state,
                                               int window, int max_stage) {
    if (state[0] <= max_stage) return;
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int c = idx; c < window; c += stride)
        cell_map[c] = -1;
}

__global__ void qsa_dedup_finish_reset_kernel(int *__restrict__ state, int max_stage) {
    if (threadIdx.x == 0 && state[0] > max_stage) {
        state[0] = 0;
        state[1] = 0;
        state[2] = 1;
    }
}

// ============================================================================
// Persistent 1-layer contiguous GPU staging buffer for mapped-host QSA prefill.
// One contiguous H2D cudaMemcpyAsync per QSA layer per G-chunk group (55 GB/s CE DMA)
// replaces hundreds of uncoalesced scatter PCIe reads and runs full-speed qsa_union.
// ============================================================================
struct QsaPrefillLayerStage {
    void       *k_dev       = nullptr;
    void       *v_dev       = nullptr;
    size_t      k_cap       = 0;
    size_t      v_cap       = 0;
    const void *staged_k_ov = nullptr;
    int         staged_upto = 0;
    int         group_pos   = -1;
};

static std::mutex g_qsa_stage_mu;
static QsaPrefillLayerStage g_qsa_stage[16];

static int current_cuda_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    return (dev >= 0 && dev < 16) ? dev : 0;
}

bool qsa_cuda_impl_reserve_prefill_layer_stage(size_t k_bytes, size_t v_bytes, size_t min_free_bytes) {
    if (k_bytes == 0 || v_bytes == 0) return false;
    const int dev = current_cuda_dev();
    std::lock_guard<std::mutex> lock(g_qsa_stage_mu);
    auto &st = g_qsa_stage[dev];
    if (st.k_cap >= k_bytes && st.v_cap >= v_bytes && st.k_dev && st.v_dev) {
        st.staged_k_ov = nullptr;
        st.staged_upto = 0;
        return true;
    }
    if (st.k_dev) { cudaFree(st.k_dev); st.k_dev = nullptr; st.k_cap = 0; }
    if (st.v_dev) { cudaFree(st.v_dev); st.v_dev = nullptr; st.v_cap = 0; }
    st.staged_k_ov = nullptr;
    st.staged_upto = 0;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    // Keep >= 2.0 GiB free for the G-chunk grouped prefill graph arena.
    if (free_b < k_bytes + v_bytes + min_free_bytes) return false;
    if (cudaMalloc(&st.k_dev, k_bytes) != cudaSuccess ||
        cudaMalloc(&st.v_dev, v_bytes) != cudaSuccess) {
        cudaGetLastError();
        if (st.k_dev) { cudaFree(st.k_dev); st.k_dev = nullptr; }
        if (st.v_dev) { cudaFree(st.v_dev); st.v_dev = nullptr; }
        return false;
    }
    st.k_cap = k_bytes;
    st.v_cap = v_bytes;
    return true;
}

void qsa_cuda_impl_release_prefill_layer_stage() {
    const int dev = current_cuda_dev();
    std::lock_guard<std::mutex> lock(g_qsa_stage_mu);
    auto &st = g_qsa_stage[dev];
    if (st.k_dev) { cudaFree(st.k_dev); st.k_dev = nullptr; }
    if (st.v_dev) { cudaFree(st.v_dev); st.v_dev = nullptr; }
    st.k_cap = 0;
    st.v_cap = 0;
    st.staged_k_ov = nullptr;
    st.staged_upto = 0;
}

static thread_local int g_prefill_max_pos = 0;
void qsa_cuda_impl_set_prefill_max_pos(int max_pos) { g_prefill_max_pos = max_pos; }
void qsa_cuda_impl_set_prefill_group_pos(int group_pos) {
    const int dev = current_cuda_dev();
    std::lock_guard<std::mutex> lock(g_qsa_stage_mu);
    auto &st = g_qsa_stage[dev];
    st.group_pos = group_pos;
    st.staged_k_ov = nullptr;
    st.staged_upto = 0;
}

static bool qsa_cuda_has_prefill_layer_stage(size_t need_k, size_t need_v) {
    const int dev = current_cuda_dev();
    std::lock_guard<std::mutex> lock(g_qsa_stage_mu);
    const auto &st = g_qsa_stage[dev];
    return st.k_dev != nullptr && st.v_dev != nullptr && st.k_cap >= need_k && st.v_cap >= need_v;
}

// ============================================================================
// Persistent Clock-LRU GPU KV cache for mapped-host QSA Decode (rows <= 16).
// Keeps k_hot/v_hot warm across Decode rounds (~95%+ hit rate on anchor/recent cells)
// with single-CTA lock-free resolution (100% CUDA-Graph capturable).
// ============================================================================
struct QsaLruState {
    int32_t *cell_to_slot = nullptr;
    int32_t *slot_cell    = nullptr;
    int32_t *slot_stamp   = nullptr;
    int32_t *slot_ref     = nullptr;
    int32_t *miss_cells   = nullptr;
    int32_t *miss_slots   = nullptr;
    int32_t *ctl          = nullptr; // [0]=epoch, [1]=hand, [2]=placed
    int      max_cells    = 0;
    int      hot_cells    = 0;
    int      last_window  = 0;
};

static std::mutex g_qsa_lru_mu;
static std::unordered_map<const void *, QsaLruState> g_qsa_lru_map;

static void free_lru_state(QsaLruState &st) {
    if (st.cell_to_slot) cudaFree(st.cell_to_slot);
    if (st.slot_cell)    cudaFree(st.slot_cell);
    if (st.slot_stamp)   cudaFree(st.slot_stamp);
    if (st.slot_ref)     cudaFree(st.slot_ref);
    if (st.miss_cells)   cudaFree(st.miss_cells);
    if (st.miss_slots)   cudaFree(st.miss_slots);
    if (st.ctl)          cudaFree(st.ctl);
    st = {};
}

__global__ void qsa_lru_reset_kernel(int32_t *cell_to_slot, int32_t *slot_cell,
                                     int32_t *slot_stamp, int32_t *slot_ref,
                                     int32_t *ctl, int max_cells, int hot_cells) {
    const int i0 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int st = int(gridDim.x) * int(blockDim.x);
    for (int i = i0; i < max_cells; i += st) cell_to_slot[i] = -1;
    for (int i = i0; i < hot_cells; i += st) {
        slot_cell[i]  = -1;
        slot_stamp[i] = -1;
        slot_ref[i]   = 0;
    }
    if (i0 < 16) ctl[i0] = 0;
}

void qsa_cuda_impl_free_lru_for_hot(const void *k_hot_ptr) {
    if (!k_hot_ptr) return;
    std::lock_guard<std::mutex> lock(g_qsa_lru_mu);
    auto it = g_qsa_lru_map.find(k_hot_ptr);
    if (it != g_qsa_lru_map.end()) {
        free_lru_state(it->second);
        g_qsa_lru_map.erase(it);
    }
}


static QsaLruState *ensure_qsa_lru_host(const void *k_hot_ptr, int window, int hot_cells) {
    if (!k_hot_ptr || hot_cells < 1024 || window <= 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_qsa_lru_mu);
    auto &st = g_qsa_lru_map[k_hot_ptr];
    const int want_cells = std::max(window + 4096, 65536);
    if (!st.cell_to_slot || st.hot_cells != hot_cells || st.max_cells < window) {
        free_lru_state(st);
        const int cap_cells = std::max(want_cells, (window + 65535) & ~65535);
        if (cudaMalloc(&st.cell_to_slot, size_t(cap_cells) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.slot_cell,    size_t(hot_cells) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.slot_stamp,   size_t(hot_cells) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.slot_ref,     size_t(hot_cells) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.miss_cells,   size_t(hot_cells) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.miss_slots,   size_t(hot_cells) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.ctl,          16 * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            free_lru_state(st);
            return nullptr;
        }
        st.max_cells = cap_cells;
        st.hot_cells = hot_cells;
        st.last_window = window;
        qsa_lru_reset_kernel<<<128, 256>>>(
            st.cell_to_slot, st.slot_cell, st.slot_stamp, st.slot_ref, st.ctl,
            st.max_cells, st.hot_cells);
        cudaDeviceSynchronize();
        return &st;
    }
    if (window + 64 < st.last_window) {
        qsa_lru_reset_kernel<<<128, 256>>>(
            st.cell_to_slot, st.slot_cell, st.slot_stamp, st.slot_ref, st.ctl,
            st.max_cells, st.hot_cells);
        cudaDeviceSynchronize();
    }
    st.last_window = window;
    return &st;
}

static QsaLruState *find_qsa_lru_ready(const void *k_hot_ptr, int window, int hot_cells) {
    std::lock_guard<std::mutex> lock(g_qsa_lru_mu);
    auto it = g_qsa_lru_map.find(k_hot_ptr);
    if (it == g_qsa_lru_map.end()) return nullptr;
    auto &st = it->second;
    if (!st.cell_to_slot || st.hot_cells != hot_cells || st.max_cells < window) return nullptr;
    return &st;
}

__device__ __forceinline__ int qsa_lru_block_scan(int v, int *warp_sums, int &total) {
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// Single-CTA (1024 threads) Clock-LRU resolver + remapper for Decode (rows <= 16).
// Phase 0: invalidate newly written positions (prevents stale KV on speculative rollback).
// Phase 1: stamp hits and deduplicate misses via shared counter.
// Phase 2: Clock sweep assigns victim slots in k_hot/v_hot.
// Phase 3: write remapped slot indices for qsa_sparse_decode_split_256.
__global__ void __launch_bounds__(1024, 1)
qsa_lru_resolve_decode_kernel(const int32_t *__restrict__ sel_ids,
                              const int32_t *__restrict__ positions,
                              const int32_t *__restrict__ active_rows,
                              int32_t *__restrict__ cell_to_slot,
                              int32_t *__restrict__ slot_cell,
                              int32_t *__restrict__ slot_stamp,
                              int32_t *__restrict__ slot_ref,
                              int32_t *__restrict__ miss_cells,
                              int32_t *__restrict__ miss_slots,
                              int32_t *__restrict__ ctl,
                              int32_t *__restrict__ remapped,
                              int rows, int n_sel, int max_cells, int hot_cells) {
    __shared__ int s_need;
    __shared__ int s_cut;
    __shared__ int warp_sums[32];
    const int tid = int(threadIdx.x);
    const int live = active_rows ? min(rows, max(1, *active_rows)) : rows;
    const int total_refs = live * n_sel;
    const int epoch = ctl[0] + 1;

    if (tid == 0) s_need = 0;

    // Phase 0: invalidate positions freshly written in this round (handles speculative rollback overwrite).
    if (tid < live && positions != nullptr) {
        const int p = positions[tid];
        if (p >= 0 && p < max_cells) {
            const int old_sl = cell_to_slot[p];
            if (old_sl >= 0) {
                cell_to_slot[p] = -1;
                slot_cell[old_sl] = -1;
                slot_ref[old_sl] = 0;
            }
        }
    }
    __syncthreads();

    // Phase 1: hit-stamp and deduplicate misses.
    for (int idx = tid; idx < total_refs; idx += 1024) {
        const int c = sel_ids[idx];
        if (c < 0 || c >= max_cells) continue;
        const int sl = cell_to_slot[c];
        if (sl >= 0) {
            slot_stamp[sl] = epoch;
            slot_ref[sl] = 1;
        } else if (sl == -1 && atomicCAS(&cell_to_slot[c], -1, -2) == -1) {
            const int m = atomicAdd(&s_need, 1);
            if (m < hot_cells) miss_cells[m] = c;
            else cell_to_slot[c] = -1;
        }
    }
    __syncthreads();

    // Phase 2: Clock victim sweep (only if any misses).
    const int raw_need = s_need;
    const int need = min(raw_need, hot_cells);
    int hand = ctl[1];
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * hot_cells; scanned += 1024) {
        const int j = (hand + tid) % hot_cells;
        const bool mine = (slot_stamp[j] == epoch);
        const bool cand = !mine && (slot_cell[j] < 0 || slot_ref[j] == 0);
        int total = 0;
        const int rank = qsa_lru_block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (tid == 0) s_cut = 1024;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = tid + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            miss_slots[got + rank] = j;
            slot_stamp[j] = epoch;
        } else if (tid < cut && !mine) {
            slot_ref[j] = 0;
        }
        got += min(total, want);
        hand = (hand + cut) % hot_cells;
        __syncthreads();
    }

    const int placed = min(got, need);
    for (int k = tid; k < need; k += 1024) {
        const int c = miss_cells[k];
        if (k >= placed) {
            cell_to_slot[c] = -1;
            continue;
        }
        const int sl = miss_slots[k];
        const int old_c = slot_cell[sl];
        if (old_c >= 0 && old_c < max_cells) cell_to_slot[old_c] = -1;
        slot_cell[sl] = c;
        slot_stamp[sl] = epoch;
        slot_ref[sl] = 1;
        cell_to_slot[c] = sl;
    }
    if (tid == 0) {
        ctl[0] = epoch;
        ctl[1] = hand;
        ctl[2] = placed;
    }
    __syncthreads();

    // Phase 3: write remapped k_hot/v_hot slot indices.
    for (int idx = tid; idx < total_refs; idx += 1024) {
        const int c = sel_ids[idx];
        remapped[idx] = (c >= 0 && c < max_cells) ? cell_to_slot[c] : -1;
    }
}

__global__ void qsa_lru_copy_misses_kernel(const void *__restrict__ k_raw,
                                           const void *__restrict__ v_raw,
                                           void *__restrict__ k_hot,
                                           void *__restrict__ v_hot,
                                           const int32_t *__restrict__ miss_cells,
                                           const int32_t *__restrict__ miss_slots,
                                           const int32_t *__restrict__ ctl,
                                           int k_u4_stride, int v_u4_stride) {
    const int placed = ctl[2];
    if (placed <= 0) return;
    const int warps_per_cta = int(blockDim.x) >> 5;
    const int warp_id = int(blockIdx.x) * warps_per_cta + (int(threadIdx.x) >> 5);
    const int n_warps = int(gridDim.x) * warps_per_cta;
    const int lane = int(threadIdx.x) & 31;
    const auto *ks = reinterpret_cast<const uint4 *>(k_raw);
    const auto *vs = reinterpret_cast<const uint4 *>(v_raw);
    auto *kd = reinterpret_cast<uint4 *>(k_hot);
    auto *vd = reinterpret_cast<uint4 *>(v_hot);
    const int max_s = k_u4_stride > v_u4_stride ? k_u4_stride : v_u4_stride;
    for (int m = warp_id; m < placed; m += n_warps) {
        const int c  = miss_cells[m];
        const int sl = miss_slots[m];
        const uint4 *ks_row = ks + size_t(c)  * k_u4_stride;
        const uint4 *vs_row = vs + size_t(c)  * v_u4_stride;
        uint4       *kd_row = kd + size_t(sl) * k_u4_stride;
        uint4       *vd_row = vd + size_t(sl) * v_u4_stride;
        if (k_u4_stride <= 64 && v_u4_stride <= 64) {
            uint4 k0{}, k1{}, v0{}, v1{};
            if (lane < k_u4_stride)      k0 = __ldcs(ks_row + lane);
            if (lane + 32 < k_u4_stride) k1 = __ldcs(ks_row + lane + 32);
            if (lane < v_u4_stride)      v0 = __ldcs(vs_row + lane);
            if (lane + 32 < v_u4_stride) v1 = __ldcs(vs_row + lane + 32);
            if (lane < k_u4_stride)      __stcg(kd_row + lane, k0);
            if (lane + 32 < k_u4_stride) __stcg(kd_row + lane + 32, k1);
            if (lane < v_u4_stride)      __stcg(vd_row + lane, v0);
            if (lane + 32 < v_u4_stride) __stcg(vd_row + lane + 32, v1);
        } else {
            for (int i = lane; i < max_s; i += 32) {
                uint4 kv{}, vv{};
                if (i < k_u4_stride) kv = __ldcs(ks_row + i);
                if (i < v_u4_stride) vv = __ldcs(vs_row + i);
                if (i < k_u4_stride) __stcg(kd_row + i, kv);
                if (i < v_u4_stride) __stcg(vd_row + i, vv);
            }
        }
    }
}

__global__ void qsa_dedup_gather_cold_delta_kernel(const void *__restrict__ k_src,
                                                   const void *__restrict__ v_src,
                                                   void *__restrict__ k_dst,
                                                   void *__restrict__ v_dst,
                                                   const int *__restrict__ unique_cells,
                                                   const int *__restrict__ state,
                                                   int max_stage, int k_u4_stride, int v_u4_stride) {
    const int total = state[0];
    const int prev  = state[1];
    if (total <= prev || total > max_stage) return;
    const int lane = int(threadIdx.x);
    const auto *ks = reinterpret_cast<const uint4 *>(k_src);
    const auto *vs = reinterpret_cast<const uint4 *>(v_src);
    auto *kd = reinterpret_cast<uint4 *>(k_dst);
    auto *vd = reinterpret_cast<uint4 *>(v_dst);
    for (int slot = prev + int(blockIdx.x); slot < total; slot += int(gridDim.x)) {
        const int c = unique_cells[slot];
        if (lane < k_u4_stride)
            __stcg(kd + size_t(slot) * k_u4_stride + lane, __ldcs(ks + size_t(c) * k_u4_stride + lane));
        if (lane < v_u4_stride)
            __stcg(vd + size_t(slot) * v_u4_stride + lane, __ldcs(vs + size_t(c) * v_u4_stride + lane));
    }
}

__global__ void qsa_dedup_remap_hotcold_kernel(const int *__restrict__ sel_ids,
                                               const int *__restrict__ cell_map,
                                               int *__restrict__ state,
                                               const int *__restrict__ positions,
                                               int total_rows, int hot_cells, int hot_mask, bool has_hot,
                                               int *__restrict__ remapped,
                                               int total_refs, int window, int max_stage) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total_refs) return;
    const int total = state[0];
    const int c = sel_ids[idx];
    bool is_hot = false;
    if (has_hot && hot_cells > kQsaHotRollbackGuard && positions && total_rows > 0) {
        const int max_pos = positions[total_rows - 1];
        if (max_pos >= 0) {
            const int hot_start = max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard));
            is_hot = (c >= hot_start && c <= max_pos);
        }
    }
    if (c < 0 || c >= window) {
        remapped[idx] = -1;
    } else if (is_hot) {
        const int hrow = hot_mask ? (c & hot_mask) : (c % hot_cells);
        remapped[idx] = hrow | 0x40000000;
    } else if (total <= max_stage) {
        const int mapped = cell_map[c];
        remapped[idx] = (mapped >= 0) ? mapped : -1;
    } else {
        remapped[idx] = c;
    }
    if (idx == 0) {
        state[1] = total;
        state[2] = 0;
    }
}

// L2-resident open-addressed GPU hash-table cold-only dedup for Decode (rows <= 16).
// Eliminates 4 MB cell_map memset + 1M-entry compact scan per layer per round at 1M context,
// and skips copying hot GPU ring cells into k_stage/v_stage.
static int qsa_decode_ht_cap(int max_stage) {
    int cap = 4096;
    const int target = max_stage * 2;
    while (cap < target && cap < (1 << 20)) cap <<= 1;
    return cap;
}

__global__ void qsa_dedup_ht_insert_cold_kernel(const int *__restrict__ sel_ids,
                                                int *__restrict__ ht_keys,
                                                int *__restrict__ ht_vals,
                                                int *__restrict__ unique_cells,
                                                int *__restrict__ state,
                                                const int *__restrict__ positions,
                                                int total_rows, int hot_cells, bool has_hot,
                                                int total_refs, int window, int max_stage, int ht_mask,
                                                const int *__restrict__ active_rows = nullptr, int n_sel = 0) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int live_refs = (active_rows && n_sel > 0) ? min(total_refs, max(1, *active_rows) * n_sel) : total_refs;
    if (idx >= live_refs) return;
    const int c = sel_ids[idx];
    if (c < 0 || c >= window) return;
    if (has_hot && hot_cells > kQsaHotRollbackGuard && positions && total_rows > 0) {
        const int max_pos = positions[total_rows - 1];
        if (max_pos >= 0) {
            const int hot_start = max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard));
            if (c >= hot_start && c <= max_pos) return;
        }
    }
    uint32_t h = (uint32_t(c) * 2654435761u) & uint32_t(ht_mask);
    for (int probe = 0; probe <= ht_mask; ++probe) {
        const int cur = ht_keys[h];
        if (cur == c) return;
        if (cur == -1) {
            const int prev = atomicCAS(&ht_keys[h], -1, c);
            if (prev == -1) {
                const int slot = atomicAdd(&state[0], 1);
                if (slot < max_stage) {
                    unique_cells[slot] = c;
                    ht_vals[h] = slot;
                }
                return;
            }
            if (prev == c) return;
        }
        h = (h + 1u) & uint32_t(ht_mask);
    }
}

__global__ void qsa_dedup_ht_remap_hotcold_kernel(const int *__restrict__ sel_ids,
                                                  const int *__restrict__ ht_keys,
                                                  const int *__restrict__ ht_vals,
                                                  const int *__restrict__ state,
                                                  const int *__restrict__ positions,
                                                  int total_rows, int hot_cells, int hot_mask, bool has_hot,
                                                  int *__restrict__ remapped,
                                                  int total_refs, int window, int max_stage, int ht_mask,
                                                  const int *__restrict__ active_rows = nullptr, int n_sel = 0) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int live_refs = (active_rows && n_sel > 0) ? min(total_refs, max(1, *active_rows) * n_sel) : total_refs;
    if (idx >= live_refs) return;
    const int total = state[0];
    const int c = sel_ids[idx];
    bool is_hot = false;
    if (has_hot && hot_cells > kQsaHotRollbackGuard && positions && total_rows > 0) {
        const int max_pos = positions[total_rows - 1];
        if (max_pos >= 0) {
            const int hot_start = max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard));
            is_hot = (c >= hot_start && c <= max_pos);
        }
    }
    if (c < 0 || c >= window) {
        remapped[idx] = -1;
    } else if (is_hot) {
        const int hrow = hot_mask ? (c & hot_mask) : (c % hot_cells);
        remapped[idx] = hrow | 0x40000000;
    } else if (total <= max_stage) {
        uint32_t h = (uint32_t(c) * 2654435761u) & uint32_t(ht_mask);
        int mapped = -1;
        for (int probe = 0; probe <= ht_mask; ++probe) {
            const int k = ht_keys[h];
            if (k == c) { mapped = ht_vals[h]; break; }
            if (k == -1) break;
            h = (h + 1u) & uint32_t(ht_mask);
        }
        remapped[idx] = mapped;
    } else {
        remapped[idx] = c;
    }
}

__device__ __forceinline__ float qsa_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
        float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
        uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void qsa_cp_async_16_pred(void *smem_ptr, const void *gmem_ptr, int src_bytes) {
#if __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(gmem_ptr), "r"(src_bytes));
#else
    (void) smem_ptr; (void) gmem_ptr; (void) src_bytes;
#endif
}

// High-throughput TensorCore FP16 Sparse QSA Prefill (head_dim=256, GQA=8|12, sm_80..sm_120).
// 1 CTA = 128 threads (4 warps) computes ALL GQA heads of 1 query row against KTile=32 KV rows per step
// using mma.sync.aligned.m16n8k16 for BOTH QK^T and PV, keeping O_acc in registers.
template <bool CacheL1 = true>
__device__ __forceinline__ void qsa_cp_async_16(void *smem_ptr, const void *gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    if constexpr (CacheL1) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem_ptr) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem_ptr) : "memory");
    }
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

__device__ __forceinline__ int qsa_swz_col8(int row, int col_half) {
    return ((col_half >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ uint4 qsa_dequant_q8_to_h8(uint2 q8, __half sc_h) {
    const __half2 sc2 = __half2half2(sc_h);
    const uint32_t bias_u32 = 0x64806480u;
    const __half2 bias2 = *reinterpret_cast<const __half2 *>(&bias_u32);
    const uint32_t ux = q8.x ^ 0x80808080u;
    const uint32_t uy = q8.y ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(ux, 0x64006400u, 0x7150u);
    const uint32_t p1 = __byte_perm(ux, 0x64006400u, 0x7352u);
    const uint32_t p2 = __byte_perm(uy, 0x64006400u, 0x7150u);
    const uint32_t p3 = __byte_perm(uy, 0x64006400u, 0x7352u);
    const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias2), sc2);
    const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p1), bias2), sc2);
    const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p2), bias2), sc2);
    const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p3), bias2), sc2);
    uint4 res;
    res.x = *reinterpret_cast<const uint32_t *>(&h0);
    res.y = *reinterpret_cast<const uint32_t *>(&h1);
    res.z = *reinterpret_cast<const uint32_t *>(&h2);
    res.w = *reinterpret_cast<const uint32_t *>(&h3);
    return res;
}

__device__ __forceinline__ uint4 qsa_dequant_v4_to_h8(uint32_t q4, __half2 sm_h2) {
    const __half2 sc2 = __low2half2(sm_h2);
    const __half2 mn2 = __high2half2(sm_h2);
    const uint32_t bias_u32 = 0x64006400u;
    const __half2 bias2 = *reinterpret_cast<const __half2 *>(&bias_u32);
    const uint32_t p0 = bias_u32 | (q4 & 0x0000000fu) | ((q4 & 0x000000f0u) << 12);
    const uint32_t p1 = bias_u32 | ((q4 >> 8) & 0x0000000fu) | ((q4 & 0x0000f000u) << 4);
    const uint32_t p2 = bias_u32 | ((q4 >> 16) & 0x0000000fu) | ((q4 >> 4) & 0x000f0000u);
    const uint32_t p3 = bias_u32 | ((q4 >> 24) & 0x0000000fu) | ((q4 >> 12) & 0x000f0000u);
    const __half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&p0), bias2), sc2, mn2);
    const __half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&p1), bias2), sc2, mn2);
    const __half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&p2), bias2), sc2, mn2);
    const __half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&p3), bias2), sc2, mn2);
    uint4 res;
    res.x = *reinterpret_cast<const uint32_t *>(&h0);
    res.y = *reinterpret_cast<const uint32_t *>(&h1);
    res.z = *reinterpret_cast<const uint32_t *>(&h2);
    res.w = *reinterpret_cast<const uint32_t *>(&h3);
    return res;
}

template <int GQA, bool AllowFallback, int Fmt = 0>
__global__ void __launch_bounds__(256, 3) qsa_sparse_prefill_256(
        const float *__restrict__ q,
        const void *__restrict__ k_cache,
        const void *__restrict__ v_cache,
        const void *__restrict__ k_fallback,
        const void *__restrict__ v_fallback,
        const void *__restrict__ k_hot,
        const void *__restrict__ v_hot,
        int hot_cells, int hot_mask,
        const int *__restrict__ unique_cnt,
        int max_stage,
        const int *__restrict__ sel_ids,
        const int *__restrict__ positions,
        float *__restrict__ out,
        int kv_heads, int n_sel, float scale) {
    const bool use_fallback = AllowFallback && (unique_cnt && *unique_cnt > max_stage);
    constexpr int D = 256;
    constexpr int KTile = 32;

    const int kvh = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;        // 0..31
    const int wg = warp >> 2;         // 0..1 (split-D for QK^T)
    const int w4 = warp & 3;          // 0..3
    const int gid = lane >> 2;        // 0..7
    const int tid4 = lane & 3;        // 0..3
    const int heads = kv_heads * GQA;
    const size_t kv_stride_u4 = size_t(kv_heads) * (D / 8);
    const size_t kvh_u4_off = size_t(kvh) * (D / 8);

    // Union s_q with s_k: Q is loaded once into q_reg[8][4] before the KV loop (saves 8.25 KB SMEM & 512 ldmatrix/CTA).
    // XOR-swizzled [KTile][256] eliminates padding and 100% of ldmatrix SMEM bank conflicts.
    __shared__ union {
        alignas(16) __half q[16][D];
        alignas(16) __half k[KTile][D];
    } s_qk;
    __shared__ alignas(16) __half s_v_fp16[Fmt == 0 ? KTile : 1][Fmt == 0 ? D : 1]; // 16 KB only for FP16
    __shared__ alignas(16) uint4  s_raw_kv[Fmt == 0 ? 1 : (KTile * 17)];
    __shared__ alignas(16) float  s_scores[2][GQA][32];
    __shared__ alignas(16) __half s_p[16][40];          // 1.25 KB (bank-conflict-free stride 40)
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int   s_cells[2][KTile];

    if constexpr (Fmt == 3) {
        for (int h = warp; h < 16; h += 8) {
            const int d = lane * 8;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (h < GQA) {
                const float4 *qp = reinterpret_cast<const float4 *>(
                    q + (size_t(row) * heads + kvh * GQA + h) * D + d);
                const float4 q0 = qp[0], q1 = qp[1];
                float vr[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                qsa_nvfp4::fwht256_cont8(vr, lane, scale * 0.0625f);
                __half2 h2[4] = {
                    __floats2half2_rn(vr[0], vr[1]), __floats2half2_rn(vr[2], vr[3]),
                    __floats2half2_rn(vr[4], vr[5]), __floats2half2_rn(vr[6], vr[7])
                };
                val = *reinterpret_cast<const uint4 *>(h2);
            }
            *reinterpret_cast<uint4 *>(&s_qk.q[h][qsa_swz_col8(h, d)]) = val;
        }
    } else {
        for (int idx = tid; idx < 16 * (D / 2); idx += 256) {
            const int h = idx >> 7;
            const int d2 = (idx & 127) * 2;
            __half2 val = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
            if (h < GQA) {
                const float2 qf = *reinterpret_cast<const float2 *>(
                    q + (size_t(row) * heads + kvh * GQA + h) * D + d2);
                val = __float22half2_rn(make_float2(qf.x * scale, qf.y * scale));
            }
            const int swz_d2 = qsa_swz_col8(h, d2) + (d2 & 7);
            *reinterpret_cast<__half2 *>(&s_qk.q[h][swz_d2]) = val;
        }
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    if constexpr (GQA < 16) {
        for (int i = tid; i < (16 - GQA) * 32; i += 256) {
            s_p[GQA + (i >> 5)][i & 31] = __float2half_rn(0.0f);
        }
    }

    const int *row_sel = sel_ids ? (sel_ids + size_t(row) * n_sel) : nullptr;
    const int count = row_sel ? n_sel : (positions[row] + 1);
    const auto *k_u4     = reinterpret_cast<const uint4 *>(k_cache) + kvh_u4_off;
    const auto *v_u4     = reinterpret_cast<const uint4 *>(v_cache) + kvh_u4_off;
    const auto *k_fb_u4  = k_fallback ? (reinterpret_cast<const uint4 *>(k_fallback) + kvh_u4_off) : nullptr;
    const auto *v_fb_u4  = v_fallback ? (reinterpret_cast<const uint4 *>(v_fallback) + kvh_u4_off) : nullptr;
    const auto *k_hot_u4 = k_hot ? (reinterpret_cast<const uint4 *>(k_hot) + kvh_u4_off) : nullptr;
    const auto *v_hot_u4 = v_hot ? (reinterpret_cast<const uint4 *>(v_hot) + kvh_u4_off) : nullptr;

    if (tid < KTile) {
        s_cells[0][tid] = (tid < count) ? (row_sel ? row_sel[tid] : tid) : -1;
    }
    __syncthreads();

    const int k0 = w4 * 8;
    const int d_start = wg * 128;
    const int a_row = lane & 15;
    const int a_col_off = (lane >> 4) * 8;
    const int b_row = k0 + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) * 8;

    // Cache Q fragment in registers across all KTile iterations (eliminates 512 ldmatrix.x4/CTA).
    uint32_t q_reg[8][4];
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        const int dk = d_start + ki * 16;
#if __CUDA_ARCH__ >= 800
        const unsigned ap = static_cast<unsigned>(
            __cvta_generic_to_shared(&s_qk.q[a_row][qsa_swz_col8(a_row, dk + a_col_off)]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(q_reg[ki][0]), "=r"(q_reg[ki][1]), "=r"(q_reg[ki][2]), "=r"(q_reg[ki][3]) : "r"(ap));
#else
        const int c0_0 = qsa_swz_col8(gid,     dk)     + 2 * tid4;
        const int c0_1 = qsa_swz_col8(gid + 8, dk)     + 2 * tid4;
        const int c1_0 = qsa_swz_col8(gid,     dk + 8) + 2 * tid4;
        const int c1_1 = qsa_swz_col8(gid + 8, dk + 8) + 2 * tid4;
        q_reg[ki][0] = *reinterpret_cast<const uint32_t *>(&s_qk.q[gid][c0_0]);
        q_reg[ki][1] = *reinterpret_cast<const uint32_t *>(&s_qk.q[gid + 8][c0_1]);
        q_reg[ki][2] = *reinterpret_cast<const uint32_t *>(&s_qk.q[gid][c1_0]);
        q_reg[ki][3] = *reinterpret_cast<const uint32_t *>(&s_qk.q[gid + 8][c1_1]);
#endif
    }
    __syncthreads();

    constexpr int kKU4 = (Fmt == 0) ? 32 : (Fmt == 3 ? 9 : 17);
    constexpr int kVU4 = (Fmt == 0) ? 32 : (Fmt == 1 ? 17 : (Fmt == 2 ? 10 : 9));
    const size_t k_stride_u4 = size_t(kv_heads) * kKU4;
    const size_t v_stride_u4 = size_t(kv_heads) * kVU4;
    const auto *kq_u4     = reinterpret_cast<const uint4 *>(k_cache) + size_t(kvh) * kKU4;
    const auto *kq_fb_u4  = k_fallback ? (reinterpret_cast<const uint4 *>(k_fallback) + size_t(kvh) * kKU4) : nullptr;
    const auto *kq_hot_u4 = k_hot ? (reinterpret_cast<const uint4 *>(k_hot) + size_t(kvh) * kKU4) : nullptr;
    const auto *vq_u4     = reinterpret_cast<const uint4 *>(v_cache) + size_t(kvh) * kVU4;
    const auto *vq_fb_u4  = v_fallback ? (reinterpret_cast<const uint4 *>(v_fallback) + size_t(kvh) * kVU4) : nullptr;
    const auto *vq_hot_u4 = v_hot ? (reinterpret_cast<const uint4 *>(v_hot) + size_t(kvh) * kVU4) : nullptr;

    auto issue_raw_async = [&]<int U4PerRow>(uint4 *dst_raw, const uint4 *src_u4, const uint4 *fb_u4,
                                             const uint4 *hot_u4, size_t stride_u4, const int *cells_arr) {
        auto load1 = [&](int r, int c) {
            const int cell = cells_arr[r];
            if (cell >= 0) {
                uint4 *smem_dst = &dst_raw[r * U4PerRow + c];
                if constexpr (!AllowFallback) {
                    qsa_cp_async_16<true>(smem_dst, src_u4 + size_t(cell) * stride_u4 + c);
                } else if (cell & 0x40000000) {
                    const int hrow = cell & 0x3fffffff;
                    qsa_cp_async_16<true>(smem_dst, hot_u4 + size_t(hrow) * stride_u4 + c);
                } else if (!use_fallback) {
                    qsa_cp_async_16<true>(smem_dst, src_u4 + size_t(cell) * stride_u4 + c);
                } else {
                    *smem_dst = __ldcs(fb_u4 + size_t(cell) * stride_u4 + c);
                }
            }
        };
        if constexpr (U4PerRow == 17) {
            // 16 coalesced threads/row load 256B data in 2 steps; 32 threads load scales
            load1(tid >> 4, tid & 15);
            load1(16 + (tid >> 4), tid & 15);
            if (tid < 32) load1(tid, 16);
        } else if constexpr (U4PerRow == 10) {
            // 8 coalesced threads/row load all 32 rows of 128B nibbles in 1 pass; 64 threads load 2 scale u4s
            load1(tid >> 3, tid & 7);
            if (tid < 64) load1(tid >> 1, 8 + (tid & 1));
        } else if constexpr (U4PerRow == 9) {
            // 8 coalesced threads/row load all 32 rows of 128B nibbles in 1 pass; 32 threads load 16B scales
            load1(tid >> 3, tid & 7);
            if (tid < 32) load1(tid, 8);
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };

    auto issue_k_async = [&](const int *cells_arr) {
        if constexpr (Fmt == 0) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int u = step * 256 + tid;
                const int r = u >> 5;
                const int c4 = u & 31;
                const int cell = cells_arr[r];
                uint4 *smem_dst = reinterpret_cast<uint4 *>(&s_qk.k[r][(c4 ^ (r & 7)) * 8]);
                if (cell >= 0) {
                    if constexpr (!AllowFallback) {
                        qsa_cp_async_16<false>(smem_dst, k_u4 + size_t(cell) * kv_stride_u4 + c4);
                    } else if (cell & 0x40000000) {
                        const int hrow = cell & 0x3fffffff;
                        qsa_cp_async_16<true>(smem_dst, k_hot_u4 + size_t(hrow) * kv_stride_u4 + c4);
                    } else if (!use_fallback) {
                        qsa_cp_async_16<true>(smem_dst, k_u4 + size_t(cell) * kv_stride_u4 + c4);
                    } else {
                        *smem_dst = __ldcs(k_fb_u4 + size_t(cell) * kv_stride_u4 + c4);
                    }
                } else {
                    *smem_dst = make_uint4(0, 0, 0, 0);
                }
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
#endif
        } else {
            issue_raw_async.template operator()<kKU4>(s_raw_kv, kq_u4, kq_fb_u4, kq_hot_u4, k_stride_u4, cells_arr);
        }
    };

    auto issue_v_async = [&](const int *cells_arr) {
        if constexpr (Fmt == 0) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int u = step * 256 + tid;
                const int r = u >> 5;
                const int c4 = u & 31;
                const int cell = cells_arr[r];
                uint4 *smem_dst = reinterpret_cast<uint4 *>(&s_v_fp16[r][(c4 ^ (r & 7)) * 8]);
                if (cell >= 0) {
                    if constexpr (!AllowFallback) {
                        qsa_cp_async_16<false>(smem_dst, v_u4 + size_t(cell) * kv_stride_u4 + c4);
                    } else if (cell & 0x40000000) {
                        const int hrow = cell & 0x3fffffff;
                        qsa_cp_async_16<true>(smem_dst, v_hot_u4 + size_t(hrow) * kv_stride_u4 + c4);
                    } else if (!use_fallback) {
                        qsa_cp_async_16<true>(smem_dst, v_u4 + size_t(cell) * kv_stride_u4 + c4);
                    } else {
                        *smem_dst = __ldcs(v_fb_u4 + size_t(cell) * kv_stride_u4 + c4);
                    }
                } else {
                    *smem_dst = make_uint4(0, 0, 0, 0);
                }
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;" ::: "memory");
#endif
        } else {
            issue_raw_async.template operator()<kVU4>(s_raw_kv, vq_u4, vq_fb_u4, vq_hot_u4, v_stride_u4, cells_arr);
        }
    };

    auto unpack_raw_q8 = [&](__half (&dst_buf)[KTile][D], const uint4 *raw_buf, const int *cells_arr) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int u = step * 256 + tid;
            const int r = u >> 5;
            const int c4 = u & 31;
            const int grp = c4 >> 2;
            uint4 *smem_dst = reinterpret_cast<uint4 *>(&dst_buf[r][(c4 ^ (r & 7)) * 8]);
            if (cells_arr[r] >= 0) {
                const uint4 *row_raw = &raw_buf[r * 17];
                const uint2 q8 = reinterpret_cast<const uint2 *>(row_raw)[c4];
                const __half sc_h = reinterpret_cast<const __half *>(row_raw + 16)[grp];
                *smem_dst = qsa_dequant_q8_to_h8(q8, sc_h);
            } else {
                *smem_dst = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto unpack_raw_v4 = [&](__half (&dst_buf)[KTile][D], const uint4 *raw_buf, const int *cells_arr) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int u = step * 256 + tid;
            const int r = u >> 5;
            const int c4 = u & 31;
            const int grp = c4 >> 2;
            uint4 *smem_dst = reinterpret_cast<uint4 *>(&dst_buf[r][(c4 ^ (r & 7)) * 8]);
            if (cells_arr[r] >= 0) {
                const uint4 *row_raw = &raw_buf[r * 10];
                const uint32_t q4 = reinterpret_cast<const uint32_t *>(row_raw)[c4];
                const __half2 sm_h2 = reinterpret_cast<const __half2 *>(row_raw + 8)[grp];
                *smem_dst = qsa_dequant_v4_to_h8(q4, sm_h2);
            } else {
                *smem_dst = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto unpack_raw_nvfp4 = [&](__half (&dst_buf)[KTile][D], const uint4 *raw_buf, const int *cells_arr) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int u = step * 256 + tid;
            const int r = u >> 5;
            const int c4 = u & 31;
            uint4 *smem_dst = reinterpret_cast<uint4 *>(&dst_buf[r][(c4 ^ (r & 7)) * 8]);
            if (cells_arr[r] >= 0) {
                const uint4 *row_raw = &raw_buf[r * 9];
                const uint32_t q4 = reinterpret_cast<const uint32_t *>(row_raw)[c4];
                const uint8_t sc = reinterpret_cast<const uint8_t *>(row_raw + 8)[c4 >> 1];
                *smem_dst = qsa_nvfp4::dequant_nvfp4_x8_h8(q4, sc);
            } else {
                *smem_dst = make_uint4(0, 0, 0, 0);
            }
        }
    };

    if (count > 0) {
        issue_k_async(s_cells[0]);
    }

    // 8 warps x 32 cols = 256 cols (4 tiles of N=8 per warp -> half the accumulator registers).
    float o_acc[4][4]{};
    int cur = 0;

    for (int base = 0; base < count; base += KTile) {
        const int nxt = cur ^ 1;
        const int next_base = base + KTile;

#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if constexpr (Fmt == 3) {
            unpack_raw_nvfp4(s_qk.k, s_raw_kv, s_cells[cur]);
            __syncthreads();
            issue_v_async(s_cells[cur]);
        } else if constexpr (Fmt != 0) {
            unpack_raw_q8(s_qk.k, s_raw_kv, s_cells[cur]);
            __syncthreads();
            issue_v_async(s_cells[cur]);
        } else {
            issue_v_async(s_cells[cur]);
        }
        if (next_base < count && tid < KTile) {
            const int idx = next_base + tid;
            s_cells[nxt][tid] = (idx < count) ? (row_sel ? row_sel[idx] : idx) : -1;
        }

        // Split-D QK^T: FP16-accumulator mma (2x TensorCore rate on sm_89/sm_120); q is pre-scaled.
        uint32_t acc_h[2] = {0u, 0u};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int dk = d_start + ki * 16;
            uint32_t b[2];
#if __CUDA_ARCH__ >= 800
            const unsigned bp = static_cast<unsigned>(
                __cvta_generic_to_shared(&s_qk.k[b_row][qsa_swz_col8(b_row, dk + b_col_off)]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                         : "=r"(b[0]), "=r"(b[1]) : "r"(bp));
#else
            const int bk0 = qsa_swz_col8(k0 + gid, dk)     + 2 * tid4;
            const int bk1 = qsa_swz_col8(k0 + gid, dk + 8) + 2 * tid4;
            b[0] = *reinterpret_cast<const uint32_t *>(&s_qk.k[k0 + gid][bk0]);
            b[1] = *reinterpret_cast<const uint32_t *>(&s_qk.k[k0 + gid][bk1]);
#endif
            mma_m16n8k16_f16_f16(acc_h, q_reg[ki], b);
        }
        const float2 sc0 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_h[0]));
        s_scores[wg][gid][k0 + 2 * tid4]         = sc0.x;
        s_scores[wg][gid][k0 + 2 * tid4 + 1]     = sc0.y;
        if constexpr (GQA > 8) {
            if (gid + 8 < GQA) {
                const float2 sc1 = __half22float2(*reinterpret_cast<const __half2 *>(&acc_h[1]));
                s_scores[wg][gid + 8][k0 + 2 * tid4]     = sc1.x;
                s_scores[wg][gid + 8][k0 + 2 * tid4 + 1] = sc1.y;
            }
        }
        __syncthreads();

        // 8-warp online softmax (at most 2 heads/warp), summing split-D partials in registers.
        const bool valid_key = (s_cells[cur][lane] >= 0);
        for (int h = warp; h < GQA; h += 8) {
            const float val = valid_key ? (s_scores[0][h][lane] + s_scores[1][h][lane]) : -1e30f;
            const float row_max = qsa_warp_max32(val);
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, row_max);
            const float alpha = __expf(m_old - m_new);
            const float p = valid_key ? __expf(val - m_new) : 0.0f;
            const float p_sum = warp_reduce_sum<32>(p);
            s_p[h][lane] = __float2half_rn(p);
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + p_sum;
                s_alpha[h] = alpha;
            }
        }

#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if constexpr (Fmt == 1) {
            unpack_raw_q8(s_qk.k, s_raw_kv, s_cells[cur]);
            __syncthreads();
            if (next_base < count) issue_k_async(s_cells[nxt]);
        } else if constexpr (Fmt == 2) {
            unpack_raw_v4(s_qk.k, s_raw_kv, s_cells[cur]);
            __syncthreads();
            if (next_base < count) issue_k_async(s_cells[nxt]);
        } else if constexpr (Fmt == 3) {
            unpack_raw_nvfp4(s_qk.k, s_raw_kv, s_cells[cur]);
            __syncthreads();
            if (next_base < count) issue_k_async(s_cells[nxt]);
        } else {
            if (next_base < count) issue_k_async(s_cells[nxt]);
        }

        const float a0 = s_alpha[gid];
        const float a1 = (GQA > 8) ? s_alpha[gid + 8] : 1.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= a0;
            o_acc[nt][1] *= a0;
            if constexpr (GQA > 8) {
                o_acc[nt][2] *= a1;
                o_acc[nt][3] *= a1;
            }
        }

#pragma unroll
        for (int k = 0; k < KTile; k += 16) {
            uint32_t a[4];
#if __CUDA_ARCH__ >= 800
            const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(&s_p[a_row][k + a_col_off]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(ap));
#else
            a[0] = *reinterpret_cast<const uint32_t *>(&s_p[gid][k + 2 * tid4]);
            a[1] = *reinterpret_cast<const uint32_t *>(&s_p[gid + 8][k + 2 * tid4]);
            a[2] = *reinterpret_cast<const uint32_t *>(&s_p[gid][k + 2 * tid4 + 8]);
            a[3] = *reinterpret_cast<const uint32_t *>(&s_p[gid + 8][k + 2 * tid4 + 8]);
#endif
            const int v_row = k + (lane & 15);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b[2];
#if __CUDA_ARCH__ >= 800
                const __half *v_ptr = (Fmt == 0)
                    ? &s_v_fp16[v_row][qsa_swz_col8(v_row, warp * 32 + nt * 8)]
                    : &s_qk.k[v_row][qsa_swz_col8(v_row, warp * 32 + nt * 8)];
                const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(v_ptr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(bp));
#else
                const int col_base = warp * 32 + nt * 8;
                const int r0 = k + 2 * tid4, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
                const auto &vbuf = (Fmt == 0) ? s_v_fp16 : s_qk.k;
                const __half2 v0 = __halves2half2(
                    vbuf[r0][qsa_swz_col8(r0, col_base) + gid],
                    vbuf[r1][qsa_swz_col8(r1, col_base) + gid]);
                const __half2 v1 = __halves2half2(
                    vbuf[r2][qsa_swz_col8(r2, col_base) + gid],
                    vbuf[r3][qsa_swz_col8(r3, col_base) + gid]);
                b[0] = *reinterpret_cast<const uint32_t *>(&v0);
                b[1] = *reinterpret_cast<const uint32_t *>(&v1);
#endif
                mma_m16n8k16_f16_f32(o_acc[nt], a, b);
            }
        }
        cur = nxt;
    }

    const float inv0 = (gid < GQA && s_l[gid] > 0.f) ? (1.0f / s_l[gid]) : 0.0f;
    const float inv1 = (gid + 8 < GQA && s_l[gid + 8] > 0.f) ? (1.0f / s_l[gid + 8]) : 0.0f;
    if constexpr (Fmt == 3) {
        __syncthreads();
        float *s_out = reinterpret_cast<float *>(&s_qk.k[0][0]); // 16 * 256 floats = 16 KB
        if (gid < GQA) {
            float *o0 = s_out + size_t(gid) * D + warp * 32;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float2 *>(o0 + nt * 8 + 2 * tid4) =
                    make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        }
        if (gid + 8 < GQA) {
            float *o1 = s_out + size_t(gid + 8) * D + warp * 32;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float2 *>(o1 + nt * 8 + 2 * tid4) =
                    make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        }
        __syncthreads();
        for (int h = warp; h < GQA; h += 8) {
            const float4 *sp = reinterpret_cast<const float4 *>(s_out + size_t(h) * D + lane * 8);
            const float4 a0 = sp[0], a1 = sp[1];
            float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            qsa_nvfp4::fwht256_cont8(v, lane, 0.0625f);
            float4 *dst = reinterpret_cast<float4 *>(
                out + (size_t(row) * heads + kvh * GQA + h) * D + lane * 8);
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    } else {
        if (gid < GQA) {
            float *o0 = out + (size_t(row) * heads + kvh * GQA + gid) * D + warp * 32;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float2 *>(o0 + nt * 8 + 2 * tid4) =
                    make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        }
        if (gid + 8 < GQA) {
            float *o1 = out + (size_t(row) * heads + kvh * GQA + gid + 8) * D + warp * 32;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                *reinterpret_cast<float2 *>(o1 + nt * 8 + 2 * tid4) =
                    make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        }
    }
}


constexpr int kQsaDecodeSplits = 32;

template <int GQA, int Fmt = 0>
__global__ void qsa_sparse_decode_split_256(const float *__restrict__ q,
                                            const void *__restrict__ k_cache,
                                            const void *__restrict__ v_cache,
                                            const void *__restrict__ k_fallback,
                                            const void *__restrict__ v_fallback,
                                            const void *__restrict__ k_hot,
                                            const void *__restrict__ v_hot,
                                            int hot_cells, int hot_mask,
                                            int total_rows, bool cold_is_mapped,
                                            const int *__restrict__ unique_cnt,
                                            int max_stage,
                                            const int *__restrict__ sel_ids,
                                            const int *__restrict__ positions,
                                            float *__restrict__ partial_buf,
                                            int kv_heads, int n_sel, float scale,
                                            const int *__restrict__ active_rows = nullptr,
                                            int n_splits = kQsaDecodeSplits) {
    pdl_wait();
    if (active_rows && int(blockIdx.y) >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }
    const bool fallback_to_cold = (unique_cnt && *unique_cnt > max_stage);
    if (fallback_to_cold) {
        k_cache = k_fallback;
        v_cache = v_fallback;
    }
    const bool use_direct_cold_mapped = cold_is_mapped && (k_cache == k_fallback || fallback_to_cold);
    constexpr int D = 256;
    constexpr int KBatch = GQA;
    constexpr int kKU4 = (Fmt == 0) ? 32 : (Fmt == 3 ? 9 : 17);
    constexpr int kVU4 = (Fmt == 0) ? 32 : (Fmt == 1 ? 17 : (Fmt == 2 ? 10 : 9));
    const int kvh = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int sp  = int(blockIdx.z);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qh = kvh * GQA + warp;
    const int heads = kv_heads * GQA;
    const size_t k_stride_u4 = size_t(kv_heads) * kKU4;
    const size_t v_stride_u4 = size_t(kv_heads) * kVU4;
    const size_t kvh_k_off   = size_t(kvh) * kKU4;
    const size_t kvh_v_off   = size_t(kvh) * kVU4;

    const float *q_ptr = q + (size_t(row) * heads + qh) * D + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4 *>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
    float q_reg[8] = {q0.x * scale, q0.y * scale, q0.z * scale, q0.w * scale,
                      q1.x * scale, q1.y * scale, q1.z * scale, q1.w * scale};
    if constexpr (Fmt == 3) {
        qsa_nvfp4::fwht256_cont8(q_reg, lane, 0.0625f);
    }

    __shared__ uint4 s_k[2][KBatch][kKU4];
    __shared__ uint4 s_v[2][KBatch][kVU4];
    __shared__ int s_cells[2][KBatch];

    const int *row_sel = sel_ids ? (sel_ids + size_t(row) * n_sel) : nullptr;
    const int count = row_sel ? n_sel : (positions[row] + 1);
    const int chunk = (count + n_splits - 1) / n_splits;
    const int idx_begin = sp * chunk;
    const int idx_end = min(count, idx_begin + chunk);

    float m_val = -1e30f;
    float l_sum = 0.0f;
    float acc[8]{};
    __half2 qh2[4];
    if constexpr (Fmt == 3) {
        qh2[0] = __floats2half2_rn(q_reg[0], q_reg[1]);
        qh2[1] = __floats2half2_rn(q_reg[2], q_reg[3]);
        qh2[2] = __floats2half2_rn(q_reg[4], q_reg[5]);
        qh2[3] = __floats2half2_rn(q_reg[6], q_reg[7]);
    }

    const auto *k_u4 = reinterpret_cast<const uint4 *>(k_cache) + kvh_k_off;
    const auto *v_u4 = reinterpret_cast<const uint4 *>(v_cache) + kvh_v_off;
    const auto *k_hot_u4 = k_hot ? (reinterpret_cast<const uint4 *>(k_hot) + kvh_k_off) : nullptr;
    const auto *v_hot_u4 = v_hot ? (reinterpret_cast<const uint4 *>(v_hot) + kvh_v_off) : nullptr;
    const int max_pos = (k_hot_u4 && total_rows > 0) ? positions[total_rows - 1] : -1;
    const int hot_start = (k_hot_u4 && hot_cells > kQsaHotRollbackGuard && max_pos >= 0)
        ? max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard))
        : (max_pos + 1);

    auto issue_stage = [&](int stage, int base) {
        const int idx = base + warp;
        const int c_load = (idx < idx_end) ? (row_sel ? __ldg(row_sel + idx) : idx) : -1;
        if (lane == 0) s_cells[stage][warp] = c_load;
        if (c_load >= 0) {
            const bool is_tagged_hot = (c_load & 0x40000000) != 0;
            const bool is_raw_hot = !is_tagged_hot && (unique_cnt == nullptr || fallback_to_cold) &&
                                    (k_hot_u4 != nullptr) && (c_load >= hot_start) && (c_load <= max_pos);
            const bool is_hot = is_tagged_hot || is_raw_hot;
            const int src_row = is_tagged_hot ? (c_load & 0x3fffffff)
                              : (is_raw_hot ? (hot_mask ? (c_load & hot_mask) : (c_load % hot_cells)) : c_load);
            const uint4 *ks = is_hot ? k_hot_u4 : k_u4;
            const uint4 *vs = is_hot ? v_hot_u4 : v_u4;
            const size_t koff = size_t(src_row) * k_stride_u4 + lane;
            const size_t voff = size_t(src_row) * v_stride_u4 + lane;
#if __CUDA_ARCH__ >= 800
            if (is_hot || !use_direct_cold_mapped) {
                if (lane < kKU4) {
                    const unsigned dk = static_cast<unsigned>(__cvta_generic_to_shared(&s_k[stage][warp][lane]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dk), "l"(ks + koff) : "memory");
                }
                if (lane < kVU4) {
                    const unsigned dv = static_cast<unsigned>(__cvta_generic_to_shared(&s_v[stage][warp][lane]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dv), "l"(vs + voff) : "memory");
                }
            } else {
                if (lane < kKU4) s_k[stage][warp][lane] = __ldcs(ks + koff);
                if (lane < kVU4) s_v[stage][warp][lane] = __ldcs(vs + voff);
            }
#else
            if (lane < kKU4) s_k[stage][warp][lane] = __ldg(ks + koff);
            if (lane < kVU4) s_v[stage][warp][lane] = __ldg(vs + voff);
#endif
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };

    if (idx_begin < idx_end) {
        issue_stage(0, idx_begin);
    }

    int stage = 0;
    const int grp = lane >> 2;
    for (int base = idx_begin; base < idx_end; base += KBatch, stage ^= 1) {
        const int next_base = base + KBatch;
        if (next_base < idx_end) {
            issue_stage(stage ^ 1, next_base);
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

#pragma unroll
        for (int b = 0; b < KBatch; ++b) {
            if (s_cells[stage][b] < 0) continue;
            float dot = 0.0f;
            if constexpr (Fmt == 0) {
                const uint4 ku = s_k[stage][b][lane];
                const __half2 *kh2 = reinterpret_cast<const __half2 *>(&ku);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __half22float2(kh2[j]);
                    dot = fmaf(q_reg[2 * j], kf.x, dot);
                    dot = fmaf(q_reg[2 * j + 1], kf.y, dot);
                }
            } else if constexpr (Fmt == 3) {
                const uint32_t kw = reinterpret_cast<const uint32_t *>(&s_k[stage][b][0])[lane];
                const uint8_t ksc_b = reinterpret_cast<const uint8_t *>(&s_k[stage][b][8])[lane >> 1];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
                unsigned h0, h1, h2, h3;
                asm("{ .reg .b8 b0, b1, b2, b3;\n"
                    "  mov.b32 {b0, b1, b2, b3}, %4;\n"
                    "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
                    "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
                    "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
                    "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
                    "}" : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(kw));
                __half2 dh = __hmul2(qh2[0], *reinterpret_cast<const __half2 *>(&h0));
                dh = __hfma2(qh2[1], *reinterpret_cast<const __half2 *>(&h1), dh);
                dh = __hfma2(qh2[2], *reinterpret_cast<const __half2 *>(&h2), dh);
                dh = __hfma2(qh2[3], *reinterpret_cast<const __half2 *>(&h3), dh);
                const float2 df = __half22float2(dh);
                dot = (df.x + df.y) * qsa_nvfp4::nvfp4_raw_scale_factor(ksc_b);
#else
                float kv[8];
                qsa_nvfp4::dequant_nvfp4_x8_raw_f32(kw, kv);
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(q_reg[j], kv[j], dot);
                dot *= qsa_nvfp4::nvfp4_raw_scale_factor(ksc_b);
#endif
            } else {
                const uint2 ku = reinterpret_cast<const uint2 *>(&s_k[stage][b][0])[lane];
                const float ks = __half2float(reinterpret_cast<const __half *>(&s_k[stage][b][16])[grp]);
                dot = fmaf(q_reg[0], float(int8_t(ku.x & 0xffu)), dot);
                dot = fmaf(q_reg[1], float(int8_t((ku.x >> 8) & 0xffu)), dot);
                dot = fmaf(q_reg[2], float(int8_t((ku.x >> 16) & 0xffu)), dot);
                dot = fmaf(q_reg[3], float(int8_t((ku.x >> 24) & 0xffu)), dot);
                dot = fmaf(q_reg[4], float(int8_t(ku.y & 0xffu)), dot);
                dot = fmaf(q_reg[5], float(int8_t((ku.y >> 8) & 0xffu)), dot);
                dot = fmaf(q_reg[6], float(int8_t((ku.y >> 16) & 0xffu)), dot);
                dot = fmaf(q_reg[7], float(int8_t((ku.y >> 24) & 0xffu)), dot);
                dot *= ks;
            }
            dot = warp_reduce_sum<32>(dot);

            const float m_new = fmaxf(m_val, dot);
            const float alpha = __expf(m_val - m_new);
            const float p = __expf(dot - m_new);
            l_sum = l_sum * alpha + p;
            m_val = m_new;

            if constexpr (Fmt == 0) {
                const uint4 vu = s_v[stage][b][lane];
                const __half2 *vh2 = reinterpret_cast<const __half2 *>(&vu);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 vf = __half22float2(vh2[j]);
                    acc[2 * j]     = fmaf(p, vf.x, acc[2 * j] * alpha);
                    acc[2 * j + 1] = fmaf(p, vf.y, acc[2 * j + 1] * alpha);
                }
            } else if constexpr (Fmt == 1) {
                const uint2 vu = reinterpret_cast<const uint2 *>(&s_v[stage][b][0])[lane];
                const float pv = p * __half2float(reinterpret_cast<const __half *>(&s_v[stage][b][16])[grp]);
                acc[0] = fmaf(pv, float(int8_t(vu.x & 0xffu)), acc[0] * alpha);
                acc[1] = fmaf(pv, float(int8_t((vu.x >> 8) & 0xffu)), acc[1] * alpha);
                acc[2] = fmaf(pv, float(int8_t((vu.x >> 16) & 0xffu)), acc[2] * alpha);
                acc[3] = fmaf(pv, float(int8_t((vu.x >> 24) & 0xffu)), acc[3] * alpha);
                acc[4] = fmaf(pv, float(int8_t(vu.y & 0xffu)), acc[4] * alpha);
                acc[5] = fmaf(pv, float(int8_t((vu.y >> 8) & 0xffu)), acc[5] * alpha);
                acc[6] = fmaf(pv, float(int8_t((vu.y >> 16) & 0xffu)), acc[6] * alpha);
                acc[7] = fmaf(pv, float(int8_t((vu.y >> 24) & 0xffu)), acc[7] * alpha);
            } else if constexpr (Fmt == 3) {
                const uint32_t vw = reinterpret_cast<const uint32_t *>(&s_v[stage][b][0])[lane];
                const uint8_t vsc_b = reinterpret_cast<const uint8_t *>(&s_v[stage][b][8])[lane >> 1];
                const float pv = p * qsa_nvfp4::nvfp4_raw_scale_factor(vsc_b);
                float vv[8];
                qsa_nvfp4::dequant_nvfp4_x8_raw_f32(vw, vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(pv, vv[j], acc[j] * alpha);
            } else {
                const uint32_t vw = reinterpret_cast<const uint32_t *>(&s_v[stage][b][0])[lane];
                const float2 vsm  = __half22float2(reinterpret_cast<const __half2 *>(&s_v[stage][b][8])[grp]);
                const float p_sc  = p * vsm.x;
                const float p_mn  = p * vsm.y;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j] = fmaf(p_sc, float((vw >> (4 * j)) & 15u), fmaf(acc[j], alpha, p_mn));
                }
            }
        }
        __syncthreads();
    }

    // Store per-(row, qh, sp) record: 256 floats of unnormalized acc + m + l_sum = 258 floats.
    pdl_launch_dependents();
    float *rec = partial_buf + ((size_t(row) * heads + qh) * kQsaDecodeSplits + sp) * (D + 4);
    *reinterpret_cast<float4 *>(rec + lane * 8)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4 *>(rec + lane * 8 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        rec[D]     = m_val;
        rec[D + 1] = l_sum;
    }
}


// ============================================================================
// FP16 Tensor Core (m16n8k16 + ldmatrix.x4 / ldmatrix.x4.trans)
// FlashDecoding for Sparse QSA Decode (GQA=8 NVFP4 on 35B, GQA=12 Q8 on FN).
// VT=16 KV entries/tile, NW=(GQA==8 ? 2 : 4) warps (d_half=0..1 x hg=0..HG-1),
// 13.6 KB SMEM (NVFP4 -> 3 CTAs/SM) / 18.2 KB SMEM (Q8 -> 2 CTAs/SM) in 48 KB!
// ============================================================================
__device__ __forceinline__ uint32_t qtc_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}
__device__ __forceinline__ float qtc_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void qtc_ldsm_x4(uint32_t (&r)[4], const void *p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void qtc_ldsm_x4_t(uint32_t (&r)[4], const void *p) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void qtc_mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 qtc_expand_q8_x8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2 *>(&bits), *reinterpret_cast<const __half2 *>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned *>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ void qtc_cp_wait(int pending) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    switch (pending) {
        case 0: asm volatile("cp.async.wait_group 0;\n" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;\n" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;\n" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 3;\n" ::: "memory"); break;
    }
#else
    (void)pending;
#endif
}

template <int Fmt, int VT, int VROW> struct QtcTileStorage;
template <int VT, int VROW> struct QtcTileStorage<0, VT, VROW> {
    alignas(16) __half s_tile[2][VT][VROW]; // [0]=K, [1]=V (direct cp.async, 33,792 B)
};
template <int VT, int VROW> struct QtcTileStorage<1, VT, VROW> {
    alignas(16) uint4  s_raw[2][VT][17];    // [0]=K, [1]=V (17,408 B)
    alignas(16) __half s_tile[VT][VROW];    // 16,896 B (total 34,304 B)
};
template <int VT, int VROW> struct QtcTileStorage<3, VT, VROW> {
    alignas(16) uint4  s_raw[2][2][VT][9];  // [stg2][kv2][32][9] (18,432 B)
    alignas(16) __half s_tile[VT][VROW];    // 16,896 B (total 35,328 B)
};

// Zero-D-Split VT=32 Tensor Core FlashDecoding for Sparse QSA Decode:
// Supports Fmt=0 (FP16), Fmt=1 (Q8), Fmt=3 (NVFP4) for GQA=8 (35B) & GQA=12 (Flash-Next).
// 128 threads (4 warps, 2 CTAs/SM in <=36 KB static SMEM).
// Zero s_kq SMEM, zero softmax barrier, register-only probability transpose, 1-time VCombine merge.
template <int GQA, int Fmt>
__global__ void __launch_bounds__(128, 2)
qsa_sparse_decode_tc_256(const float *__restrict__ q,
                         const void *__restrict__ k_cache,
                         const void *__restrict__ v_cache,
                         const void *__restrict__ k_fallback,
                         const void *__restrict__ v_fallback,
                         const void *__restrict__ k_hot,
                         const void *__restrict__ v_hot,
                         int hot_cells, int hot_mask,
                         int total_rows, bool cold_is_mapped,
                         const int *__restrict__ unique_cnt,
                         int max_stage,
                         const int *__restrict__ sel_ids,
                         const int *__restrict__ positions,
                         float *__restrict__ partial_buf,
                         int kv_heads, int n_sel, float scale,
                         const int *__restrict__ active_rows,
                         int n_splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    if (active_rows && int(blockIdx.y) >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }
    const bool fallback_to_cold = (unique_cnt && *unique_cnt > max_stage);
    if (fallback_to_cold) {
        k_cache = k_fallback;
        v_cache = v_fallback;
    }
    const bool use_direct_cold_mapped = cold_is_mapped && (k_cache == k_fallback || fallback_to_cold);

    constexpr int D    = 256;
    constexpr int VT   = 32;
    constexpr int VROW = D + 8; // 264 halfs = 528 B (zero ldmatrix bank conflicts)
    constexpr int kU4  = (Fmt == 0) ? 32 : (Fmt == 3 ? 9 : 17);
    constexpr int HG   = (GQA + 7) / 8; // 1 for GQA=8, 2 for GQA=12
    constexpr int NW   = 4;
    constexpr int NT   = 128;

    const int kvh   = int(blockIdx.x);
    const int row   = int(blockIdx.y);
    const int sp    = int(blockIdx.z);
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;  // 0..3
    const int lane  = tid & 31;  // 0..31
    const int gid   = lane >> 2; // 0..7
    const int lid   = lane & 3;  // 0..3

    // GQA=8: warps 0,1 compute (hg=0, w=0/1); warps 2,3 help stage & expand.
    // GQA=12: warps 0,1 compute hg=0 (heads 0..7), warps 2,3 compute hg=1 (heads 8..11).
    const bool live_w = (GQA == 8) ? (warp < 2) : true;
    const int  hg     = (GQA == 8) ? 0 : (warp >> 1);
    const int  w      = warp & 1; // 0: keys 0..15, 1: keys 16..31
    const int  h_base = hg * 8;
    const int  heads  = kv_heads * GQA;

    struct VCombine {
        float acc[HG][8][D];
        float m[HG][8];
        float l[HG][8];
    };
    union SmemUnion {
        QtcTileStorage<Fmt, VT, VROW> ts;
        VCombine cb;
    };
    __shared__ alignas(16) SmemUnion smu;
    __shared__ int s_cells[4][VT];

    // Preload full D=256 Q fragment [16][2] in FP16 for compute warps
    uint32_t qf[16][2];
    const int q_local_h = h_base + gid;
    if constexpr (Fmt == 3) {
        // Rotate all GQA query heads ONCE with FWHT-256 into ts.s_tile[0..GQA-1][0..255]
        for (int h = warp; h < GQA; h += NW) {
            const float *qp = q + (size_t(row) * heads + size_t(kvh) * GQA + h) * D;
            float r[8];
            const float4 q0 = __ldg(reinterpret_cast<const float4 *>(qp + lane * 8));
            const float4 q1 = __ldg(reinterpret_cast<const float4 *>(qp + lane * 8 + 4));
            r[0] = q0.x; r[1] = q0.y; r[2] = q0.z; r[3] = q0.w;
            r[4] = q1.x; r[5] = q1.y; r[6] = q1.z; r[7] = q1.w;
            qsa_nvfp4::fwht256_cont8(r, lane, 0.0625f);
            __half2 *dst = reinterpret_cast<__half2 *>(&smu.ts.s_tile[h][lane * 8]);
            dst[0] = __floats2half2_rn(r[0], r[1]);
            dst[1] = __floats2half2_rn(r[2], r[3]);
            dst[2] = __floats2half2_rn(r[4], r[5]);
            dst[3] = __floats2half2_rn(r[6], r[7]);
        }
        __syncthreads();
        if (live_w && q_local_h < GQA) {
            const __half2 *qp = reinterpret_cast<const __half2 *>(&smu.ts.s_tile[q_local_h][2 * lid]);
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                qf[k][0] = *reinterpret_cast<const uint32_t *>(qp + 8 * k);
                qf[k][1] = *reinterpret_cast<const uint32_t *>(qp + 8 * k + 4);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) qf[k][0] = qf[k][1] = 0u;
        }
        __syncthreads();
    } else {
        if (live_w && q_local_h < GQA) {
            const float *q_ptr = q + (size_t(row) * heads + size_t(kvh) * GQA + q_local_h) * D + 2 * lid;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float2 x0 = __ldg(reinterpret_cast<const float2 *>(q_ptr + 16 * k));
                const float2 x1 = __ldg(reinterpret_cast<const float2 *>(q_ptr + 16 * k + 8));
                qf[k][0] = qtc_pack_h2(x0.x, x0.y);
                qf[k][1] = qtc_pack_h2(x1.x, x1.y);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) qf[k][0] = qf[k][1] = 0u;
        }
    }

    const int *row_sel = sel_ids ? (sel_ids + size_t(row) * n_sel) : nullptr;
    const int count = row_sel ? n_sel : (positions[row] + 1);
    const int chunk = (count + n_splits - 1) / n_splits;
    const int idx_begin = sp * chunk;
    const int idx_end   = min(count, idx_begin + chunk);

    const size_t stride_u4 = size_t(kv_heads) * kU4;
    const size_t kvh_off   = size_t(kvh) * kU4;
    const auto *k_u4     = reinterpret_cast<const uint4 *>(k_cache) + kvh_off;
    const auto *v_u4     = reinterpret_cast<const uint4 *>(v_cache) + kvh_off;
    const auto *k_hot_u4 = k_hot ? (reinterpret_cast<const uint4 *>(k_hot) + kvh_off) : nullptr;
    const auto *v_hot_u4 = v_hot ? (reinterpret_cast<const uint4 *>(v_hot) + kvh_off) : nullptr;
    const int max_pos    = (k_hot_u4 && total_rows > 0) ? positions[total_rows - 1] : -1;
    const int hot_start  = (k_hot_u4 && hot_cells > kQsaHotRollbackGuard && max_pos >= 0)
        ? max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard))
        : (max_pos + 1);

    auto load_cells = [&](int cslot, int base) {
        if (tid < VT) {
            const int idx = base + tid;
            s_cells[cslot][tid] = (idx < idx_end) ? (row_sel ? __ldg(row_sel + idx) : idx) : -1;
        }
    };

    auto resolve_src = [&](int c_load, const uint4 *src_cold, const uint4 *src_hot, bool &is_hot_out) -> const uint4 * {
        const bool is_tagged_hot = (c_load & 0x40000000) != 0;
        const bool is_raw_hot = !is_tagged_hot && (unique_cnt == nullptr || fallback_to_cold) &&
                                (src_hot != nullptr) && (c_load >= hot_start) && (c_load <= max_pos);
        is_hot_out = is_tagged_hot || is_raw_hot;
        const int src_row = is_tagged_hot ? (c_load & 0x3fffffff)
                          : (is_raw_hot ? (hot_mask ? (c_load & hot_mask) : (c_load % hot_cells)) : c_load);
        return (is_hot_out ? src_hot : src_cold) + size_t(src_row) * stride_u4;
    };

    auto stage_kv = [&](int cslot, int stg, int which_kv) {
        const uint4 *src_cold = (which_kv == 0) ? k_u4 : v_u4;
        const uint4 *src_hot  = (which_kv == 0) ? k_hot_u4 : v_hot_u4;
        if constexpr (Fmt == 0) {
            (void)stg;
            for (int j = tid; j < VT * 32; j += NT) {
                const int c = j >> 5;
                const int u = j & 31;
                const int c_load = s_cells[cslot][c];
                uint4 *dst_p = reinterpret_cast<uint4 *>(&smu.ts.s_tile[which_kv][c][u * 8]);
                if (c_load >= 0) {
                    bool is_hot = false;
                    const uint4 *src_p = resolve_src(c_load, src_cold, src_hot, is_hot) + u;
                    if (is_hot || !use_direct_cold_mapped) {
                        const unsigned dst_sm = static_cast<unsigned>(__cvta_generic_to_shared(dst_p));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_sm), "l"(src_p) : "memory");
                    } else {
                        *dst_p = __ldcs(src_p);
                    }
                } else {
                    const unsigned dst_sm = static_cast<unsigned>(__cvta_generic_to_shared(dst_p));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst_sm), "l"(src_cold) : "memory");
                }
            }
        } else {
            uint4 (*dst_arr)[kU4] = nullptr;
            if constexpr (Fmt == 3) dst_arr = smu.ts.s_raw[stg][which_kv];
            else                    dst_arr = smu.ts.s_raw[which_kv];
            for (int j = tid; j < VT * kU4; j += NT) {
                const int c = j / kU4;
                const int u = j % kU4;
                const int c_load = s_cells[cslot][c];
                if (c_load >= 0) {
                    bool is_hot = false;
                    const uint4 *src_p = resolve_src(c_load, src_cold, src_hot, is_hot) + u;
                    if (is_hot || !use_direct_cold_mapped) {
                        const unsigned dst_sm = static_cast<unsigned>(__cvta_generic_to_shared(&dst_arr[c][u]));
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_sm), "l"(src_p) : "memory");
                    } else {
                        dst_arr[c][u] = __ldcs(src_p);
                    }
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto expand_kv = [&](int stg, int which_kv, int cslot) {
        if constexpr (Fmt != 0) {
            const uint4 (*src_arr)[kU4] = nullptr;
            if constexpr (Fmt == 3) src_arr = smu.ts.s_raw[stg][which_kv];
            else                    src_arr = smu.ts.s_raw[which_kv];
#pragma unroll
            for (int c = warp; c < VT; c += NW) {
                uint4 h8;
                if (s_cells[cslot][c] >= 0) {
                    if constexpr (Fmt == 3) {
                        const uint32_t kw = reinterpret_cast<const uint32_t *>(&src_arr[c][0])[lane];
                        const uint8_t scb = reinterpret_cast<const uint8_t *>(&src_arr[c][8])[lane >> 1];
                        h8 = qsa_nvfp4::dequant_nvfp4_x8_h8(kw, scb);
                    } else {
                        const uint2 ku = reinterpret_cast<const uint2 *>(&src_arr[c][0])[lane];
                        const __half ks = reinterpret_cast<const __half *>(&src_arr[c][16])[lane >> 2];
                        h8 = qtc_expand_q8_x8(ku, ks);
                    }
                } else {
                    h8 = make_uint4(0u, 0u, 0u, 0u);
                }
                *reinterpret_cast<uint4 *>(&smu.ts.s_tile[c][lane * 8]) = h8;
            }
        }
    };

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const float sl2 = scale * kLog2E;
    const float NEG = -INFINITY;

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m_run[2] = {NEG, NEG};
    float l_run[2] = {0.0f, 0.0f};

    const int ntiles = (idx_begin < idx_end) ? ((idx_end - idx_begin + VT - 1) / VT) : 0;

    auto compute_k_softmax = [&](const __half (*k_tile)[VROW], int cslot,
                                 uint32_t &pb0, uint32_t &pb1, float (&al)[2]) {
        pb0 = 0u; pb1 = 0u;
        al[0] = 1.0f; al[1] = 1.0f;
        if (!live_w) return;
        float sq[4][4] = {};
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t af[4];
            qtc_ldsm_x4(af, &k_tile[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]);
            qtc_mma_16816(sq[k & 3], af, qf[k][0], qf[k][1]);
        }
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
        const bool v0 = (s_cells[cslot][w * 16 + gid] >= 0);
        const bool v1 = (s_cells[cslot][w * 16 + gid + 8] >= 0);
        const float x0 = v0 ? (sc[0] * sl2) : NEG;
        const float x1 = v0 ? (sc[1] * sl2) : NEG;
        const float x2 = v1 ? (sc[2] * sl2) : NEG;
        const float x3 = v1 ? (sc[3] * sl2) : NEG;
        float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
        const float b0 = (mn0 == NEG) ? 0.0f : mn0;
        const float b1 = (mn1 == NEG) ? 0.0f : mn1;
        al[0] = (mn0 == NEG) ? 1.0f : qtc_ex2(m_run[0] - mn0);
        al[1] = (mn1 == NEG) ? 1.0f : qtc_ex2(m_run[1] - mn1);
        m_run[0] = mn0;
        m_run[1] = mn1;
        const float p0 = qtc_ex2(x0 - b0), p1 = qtc_ex2(x1 - b1);
        const float p2 = qtc_ex2(x2 - b0), p3 = qtc_ex2(x3 - b1);
        l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
        l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
        const uint32_t pk0 = qtc_pack_h2(p0, p1), pk1 = qtc_pack_h2(p2, p3);
        const int src = lid * 8 + (gid >> 1);
        const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
        pb0 = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
        pb1 = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
    };

    auto compute_v_acc = [&](const __half (*v_tile)[VROW], uint32_t pb0, uint32_t pb1, const float (&al)[2]) {
        if (!live_w) return;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            acc[n][0] *= al[0];
            acc[n][1] *= al[1];
            acc[n][2] *= al[0];
            acc[n][3] *= al[1];
            uint32_t af[4];
            qtc_ldsm_x4_t(af, &v_tile[w * 16 + (lane & 7) + (lane >> 4) * 8][n * 16 + ((lane >> 3) & 1) * 8]);
            qtc_mma_16816(acc[n], af, pb0, pb1);
        }
    };

    if constexpr (Fmt == 0) {
        if (ntiles > 0) {
            load_cells(0, idx_begin);
            __syncthreads();
            stage_kv(0, 0, 0); // K0 -> s_tile[0]
            stage_kv(0, 0, 1); // V0 -> s_tile[1]
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int cur = i & 3;
            const int nxt = (i + 1) & 3;
            const bool has_nxt = (i + 1 < ntiles);
            if (has_nxt) load_cells(nxt, idx_begin + (i + 1) * VT);

            qtc_cp_wait(1);
            __syncthreads();
            uint32_t pb0, pb1;
            float al[2];
            compute_k_softmax(smu.ts.s_tile[0], cur, pb0, pb1, al);
            __syncthreads();
            if (has_nxt) stage_kv(nxt, 0, 0); // K_{i+1} -> s_tile[0]
            qtc_cp_wait(has_nxt ? 1 : 0);
            __syncthreads();
            compute_v_acc(smu.ts.s_tile[1], pb0, pb1, al);
            __syncthreads();
            if (has_nxt) stage_kv(nxt, 0, 1); // V_{i+1} -> s_tile[1]
        }
    } else if constexpr (Fmt == 3) {
        const int pro = min(2, ntiles);
        if (pro > 0) {
            for (int j = 0; j < pro; ++j) load_cells(j & 3, idx_begin + j * VT);
            __syncthreads();
            for (int j = 0; j < pro; ++j) {
                stage_kv(j & 3, j & 1, 0);
                stage_kv(j & 3, j & 1, 1);
            }
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int cur = i & 3;
            const int stg = i & 1;
            const int issued = 2 * min(ntiles, 2 + i);
            const bool more = (i + 2 < ntiles);
            if (more) load_cells((i + 2) & 3, idx_begin + (i + 2) * VT);

            qtc_cp_wait(issued - (2 * i + 1));
            __syncthreads();
            expand_kv(stg, 0, cur);
            __syncthreads();
            if (more) stage_kv((i + 2) & 3, stg, 0);

            uint32_t pb0, pb1;
            float al[2];
            compute_k_softmax(smu.ts.s_tile, cur, pb0, pb1, al);

            qtc_cp_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();
            expand_kv(stg, 1, cur);
            __syncthreads();
            if (more) stage_kv((i + 2) & 3, stg, 1);

            compute_v_acc(smu.ts.s_tile, pb0, pb1, al);
            __syncthreads();
        }
    } else {
        // Fmt == 1 (Q8): STG=1, K_{i+1} overlaps K_i MMA, V_{i+1} overlaps V_i MMA
        if (ntiles > 0) {
            load_cells(0, idx_begin);
            __syncthreads();
            stage_kv(0, 0, 0);
            stage_kv(0, 0, 1);
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int cur = i & 3;
            const int nxt = (i + 1) & 3;
            const bool has_nxt = (i + 1 < ntiles);
            if (has_nxt) load_cells(nxt, idx_begin + (i + 1) * VT);

            qtc_cp_wait(1);
            __syncthreads();
            expand_kv(0, 0, cur);
            __syncthreads();
            if (has_nxt) stage_kv(nxt, 0, 0);

            uint32_t pb0, pb1;
            float al[2];
            compute_k_softmax(smu.ts.s_tile, cur, pb0, pb1, al);

            qtc_cp_wait(has_nxt ? 1 : 0);
            __syncthreads();
            expand_kv(0, 1, cur);
            __syncthreads();
            if (has_nxt) stage_kv(nxt, 0, 1);

            compute_v_acc(smu.ts.s_tile, pb0, pb1, al);
            __syncthreads();
        }
    }

    // Reduce l_run across the 8 entry-groups (gid = 0..7)
    if (live_w) {
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
        }
    }

    // One-time merge: w==1 writes partial into smu.cb, w==0 merges and writes partial_buf
    __syncthreads();
    if (live_w && w == 1) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            smu.cb.acc[hg][2 * lid    ][16 * n + gid    ] = acc[n][0];
            smu.cb.acc[hg][2 * lid + 1][16 * n + gid    ] = acc[n][1];
            smu.cb.acc[hg][2 * lid    ][16 * n + gid + 8] = acc[n][2];
            smu.cb.acc[hg][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
        }
        if (gid == 0) {
            smu.cb.m[hg][2 * lid    ] = m_run[0];
            smu.cb.m[hg][2 * lid + 1] = m_run[1];
            smu.cb.l[hg][2 * lid    ] = l_run[0];
            smu.cb.l[hg][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    pdl_launch_dependents();
    if (!live_w || w != 0) return;

    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = smu.cb.m[hg][2 * lid + j];
        const float l1 = smu.cb.l[hg][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = (l_run[j] > 0.0f) ? qtc_ex2(m_run[j] - mc[j]) : 0.0f;
        w1[j] = (l1       > 0.0f) ? qtc_ex2(m1       - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }

    const int h0 = h_base + 2 * lid;
    const int h1 = h0 + 1;
    if (h0 < GQA) {
        float *rec0 = partial_buf + ((size_t(row) * heads + size_t(kvh) * GQA + h0) * kQsaDecodeSplits + sp) * (D + 4);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            rec0[16 * n + gid    ] = fmaf(smu.cb.acc[hg][2 * lid][16 * n + gid    ], w1[0], acc[n][0] * w0[0]);
            rec0[16 * n + gid + 8] = fmaf(smu.cb.acc[hg][2 * lid][16 * n + gid + 8], w1[0], acc[n][2] * w0[0]);
        }
        if (gid == 0) {
            rec0[D    ] = (mc[0] > -1e29f) ? (mc[0] * kLn2) : -1e30f;
            rec0[D + 1] = l_run[0];
        }
    }
    if (h1 < GQA) {
        float *rec1 = partial_buf + ((size_t(row) * heads + size_t(kvh) * GQA + h1) * kQsaDecodeSplits + sp) * (D + 4);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            rec1[16 * n + gid    ] = fmaf(smu.cb.acc[hg][2 * lid + 1][16 * n + gid    ], w1[1], acc[n][1] * w0[1]);
            rec1[16 * n + gid + 8] = fmaf(smu.cb.acc[hg][2 * lid + 1][16 * n + gid + 8], w1[1], acc[n][3] * w0[1]);
        }
        if (gid == 0) {
            rec1[D    ] = (mc[1] > -1e29f) ? (mc[1] * kLn2) : -1e30f;
            rec1[D + 1] = l_run[1];
        }
    }
#endif
}

template <bool ApplyFwht = false>
__global__ void __launch_bounds__(256) qsa_sparse_decode_reduce_256(
        const float *__restrict__ partial_buf,
        float *__restrict__ out,
        const float *__restrict__ gate_full,
        int full_stride,
        int heads,
        const int *__restrict__ active_rows = nullptr,
        int n_splits = kQsaDecodeSplits) {
    constexpr int D = 256;
    static_assert(kQsaDecodeSplits == 32, "qsa_sparse_decode_reduce_256 assumes <= 32 splits");
    pdl_wait();
    const int qh  = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int col = int(threadIdx.x); // 0..255
    if (active_rows && row >= max(1, *active_rows)) {
        out[(size_t(row) * heads + qh) * D + col] = 0.0f;
        pdl_launch_dependents();
        return;
    }
    const float *base = partial_buf + (size_t(row) * heads + qh) * kQsaDecodeSplits * (D + 4);

    // Preload up to 32 split partials in parallel BEFORE warp-0 softmax weight reduction!
    float xp[16], xp2[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
        xp[j] = (j < n_splits) ? __ldg(base + j * (D + 4) + col) : 0.0f;
    if (n_splits > 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
            xp2[j] = (16 + j < n_splits) ? __ldg(base + (16 + j) * (D + 4) + col) : 0.0f;
    }

    __shared__ float s_w[kQsaDecodeSplits];
    __shared__ uint32_t s_act_mask;
    __shared__ float s_inv_l;

    // Warp 0 loads all splits' (m_sp, l_sp) ONCE while xp[16] DRAM loads are in flight.
    if (col < 32) {
        const bool in_sp = (col < n_splits);
        const float m_sp = in_sp ? __ldg(base + col * (D + 4) + D) : -1e30f;
        const float l_sp = in_sp ? __ldg(base + col * (D + 4) + D + 1) : 0.0f;
        const bool act   = in_sp && (l_sp > 0.0f);
        const uint32_t act_mask = __ballot_sync(0xffffffffu, act);
        float m_max = act ? m_sp : -1e30f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
        const float w_sp = act ? __expf(m_sp - m_max) : 0.0f;
        float total_l = act ? (l_sp * w_sp) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            total_l += __shfl_xor_sync(0xffffffffu, total_l, off);
        s_w[col] = w_sp;
        if (col == 0) {
            s_act_mask = act_mask;
            s_inv_l    = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
        }
    }
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        sum = fmaf(xp[j], s_w[j], sum);
    if (n_splits > 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j)
            sum = fmaf(xp2[j], s_w[16 + j], sum);
    }
    float val = sum * s_inv_l;
    if constexpr (ApplyFwht) {
        __shared__ float s_xs[D];
        val = qsa_nvfp4::fwht256_block256(val, s_xs, col);
    }
    if (gate_full != nullptr) {
        const float gv = __ldg(gate_full + size_t(row) * full_stride + size_t(qh) * (2 * D) + D + col);
        val *= 1.0f / (1.0f + __expf(-gv));
    }
    pdl_launch_dependents();
    out[(size_t(row) * heads + qh) * D + col] = val;
}
__global__ void qsa_apply_gate_inplace_vec4_kernel(float4 *__restrict__ a, const float4 *__restrict__ full,
                                                   int hd4, int heads, int full_stride4, int total4) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total4) return;
    const int d4 = idx % hd4, rem = idx / hd4, h = rem % heads, row = rem / heads;
    const float4 av = a[idx];
    const float4 gv = full[size_t(row) * full_stride4 + size_t(h) * (2 * hd4) + hd4 + d4];
    auto sig = [](float v) -> float { return 1.0f / (1.0f + expf(-v)); };
    a[idx] = make_float4(av.x * sig(gv.x), av.y * sig(gv.y), av.z * sig(gv.z), av.w * sig(gv.w));
}

static constexpr int kQsaMaxPrefillStage = 131072;
static constexpr int kQsaPrefillQueryTile = 256;

static size_t align16_floats(size_t n) { return (n + 3u) & ~size_t(3u); }

__global__ void qsa_f32_to_f16_vec2_kernel(const float *__restrict__ src,
                                           __half *__restrict__ dst,
                                           int n_half2) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n_half2) return;
    const float2 v = reinterpret_cast<const float2 *>(src)[i];
    reinterpret_cast<__half2 *>(dst)[i] = __float22half2_rn(v);
}

__global__ void qsa_f32_to_e4m3_vec4_kernel(const float *__restrict__ src,
                                            uint8_t *__restrict__ dst,
                                            int n_vec4) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    const uint32_t b01 = uint32_t(__nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3));
    const uint32_t b23 = uint32_t(__nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3));
    reinterpret_cast<uint32_t *>(dst)[i] = b01 | (b23 << 16);
}

__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem_ptr) {
#if __CUDA_ARCH__ >= 800
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#endif
}

// Fused TensorCore FP16 QSA Indexer GEMM + 4-head ReLU-Sum + 64-group Chunk-Max (d=128, heads=4).
// Eliminates the intermediate [groups, 4, tile] raw_f16 tensor and qsa_relu_sum4 pass (6x less scratch/DRAM),
// skips causal-future tiles, and emits non-negative FP16 bit-ordered scores + chunk_max for Pass-2 pruning.
__global__ void __launch_bounds__(256, 3) qsa_indexer_relu_sum4_mma128_kernel(
        const __half *__restrict__ pooled,
        const __half *__restrict__ q_f16,
        const int *__restrict__ positions,
        uint16_t *__restrict__ scores_u16,
        uint16_t *__restrict__ chunk_max_u16,
        int groups, int scores_stride, int n_chunks,
        int cur, int pool) {
#if __CUDA_ARCH__ >= 800
    const int g_base = int(blockIdx.x) * 128;
    const int r_base = int(blockIdx.y) * 32;
    const int r_cnt  = min(32, cur - r_base);
    if (r_cnt <= 0 || g_base >= groups) return;

    const int tid  = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31

    // Causal early-out across all rows in this 32-row tile (safe even for non-monotonic positions).
    __shared__ int s_skip;
    if (warp == 0) {
        int cmax = (lane < r_cnt) ? ((positions[r_base + lane] + 1) / pool) : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            cmax = max(cmax, __shfl_xor_sync(0xffffffffu, cmax, off));
        if (lane == 0) s_skip = (g_base >= cmax) ? 1 : 0;
    }
    __syncthreads();
    if (s_skip) return;

    constexpr int BK = 32;
    // Zero-padding 16B XOR-swizzled [128][32] tiles: 32 KB total (enables 3 CTAs/SM under MaxShared).
    union SharedMem {
        struct {
            __half a[2][128][BK]; // 16 KB
            __half b[2][128][BK]; // 16 KB
        } ab;
        __half out[32][128 + 8];  // 8.5 KB (reused after K-loop)
    };
    __shared__ alignas(16) SharedMem smem;

    auto issue_stage = [&](int stage, int k_off) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256; // 0..511
            const int m   = idx >> 2;       // 0..127
            const int k8  = idx & 3;        // 0..3
            const int g   = g_base + m;
            const bool valid = g < groups;
            void *dst = &smem.ab.a[stage][m][(k8 ^ ((m >> 1) & 3)) << 3];
            qsa_cp_async_16_pred(dst, pooled + size_t(valid ? g : 0) * 128 + k_off + (k8 << 3), valid ? 16 : 0);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256; // 0..511
            const int n   = idx >> 2;       // 0..127 (32 rows x 4 heads)
            const int k8  = idx & 3;        // 0..3
            const int qr  = n >> 2;         // 0..31
            const bool valid = qr < r_cnt;
            void *dst = &smem.ab.b[stage][n][(k8 ^ ((n >> 1) & 3)) << 3];
            qsa_cp_async_16_pred(dst, q_f16 + size_t(valid ? (r_base * 4 + n) : 0) * 128 + k_off + (k8 << 3), valid ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // 8 warps: wm in 0..3 (32 groups = 2x16), wn in 0..1 (64 cols = 16 rows x 4 heads = 8x8)
    const int wm = warp >> 1;
    const int wn = warp & 1;

    uint32_t acc[2][8][2] = {}; // FP16x2 accumulators: 2x TensorCore rate on sm_89/sm_120 & -32 regs/thread

    issue_stage(0, 0);

    // K = 128 in 4 stages of BK = 32 (double-buffered cp.async)
    const int a_r_off = lane & 15;
    const int a_k8_hi = (lane >> 4) & 1;
    const int b_r_off = ((lane >> 4) << 3) + (lane & 7);
    const int b_k8_hi = (lane >> 3) & 1;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < 4) {
            issue_stage(stage ^ 1, (ks + 1) * BK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k8_base = kk << 1;
            uint32_t fa[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = wm * 32 + mi * 16 + a_r_off;
                const int ak8 = (k8_base + a_k8_hi) ^ ((ar >> 1) & 3);
                ldmatrix_x4(fa[mi], &smem.ab.a[stage][ar][ak8 << 3]);
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int br = wn * 64 + np * 16 + b_r_off;
                const int bk8 = (k8_base + b_k8_hi) ^ ((br >> 1) & 3);
                uint32_t fb[4];
                ldmatrix_x4(fb, &smem.ab.b[stage][br][bk8 << 3]);
                const uint32_t b0[2] = {fb[0], fb[1]};
                const uint32_t b1[2] = {fb[2], fb[3]};
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f16_f16(acc[mi][np * 2 + 0], fa[mi], b0);
                    mma_m16n8k16_f16_f16(acc[mi][np * 2 + 1], fa[mi], b1);
                }
            }
        }
        if (ks + 1 < 4) __syncthreads();
    }

    __syncthreads();

    // Epilogue: 4-head ReLU + sum in FP32 via xor-1 shuffle, stage to smem.out[32][128+8].
    const int gid  = lane >> 2; // 0..7
    const int tid4 = lane & 3;  // 0..3
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int m0 = wm * 32 + mi * 16 + gid;
        const int m1 = m0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int rl = wn * 16 + ni * 2 + (tid4 >> 1);
            const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&acc[mi][ni][0]));
            const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&acc[mi][ni][1]));
            float s0 = fmaxf(h0.x, 0.0f) + fmaxf(h0.y, 0.0f);
            float s1 = fmaxf(h1.x, 0.0f) + fmaxf(h1.y, 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            if ((tid4 & 1) == 0) {
                smem.out[rl][m0] = __float2half_rn(fminf(s0, 65504.0f));
                smem.out[rl][m1] = __float2half_rn(fminf(s1, 65504.0f));
            }
        }
    }
    __syncthreads();

    // Coalesced 128-bit stores to scores_u16 + 64-group chunk_max_u16 via unsigned 16-bit max.
    const int sub    = tid & 15; // 0..15 (16 x 8 halfs = 128 groups)
    const int r_half = tid >> 4; // 0..15
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int rl = r_half + pass * 16;
        if (rl >= r_cnt) continue;
        const int r_glob = r_base + rl;
        const int g_off  = sub * 8;
        const int g_glob = g_base + g_off;
        const uint4 v = *reinterpret_cast<const uint4 *>(&smem.out[rl][g_off]);
        uint16_t *row_dst = scores_u16 + size_t(r_glob) * scores_stride;
        if (g_glob + 7 < groups) {
            *reinterpret_cast<uint4 *>(row_dst + g_glob) = v;
        } else if (g_glob < groups) {
            const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
            for (int k = 0; k < 8 && g_glob + k < groups; ++k)
                row_dst[g_glob + k] = vu[k];
        }
        uint16_t m = 0u;
        if (g_glob < groups) {
            const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
            const int valid = min(8, groups - g_glob);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (k < valid && vu[k] > m) m = vu[k];
        }
        m = max(m, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(m), 1)));
        m = max(m, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(m), 2)));
        m = max(m, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(m), 4)));
        if ((sub & 7) == 0) {
            const int chunk_id = (g_base >> 6) + (sub >> 3);
            if (chunk_id < n_chunks)
                chunk_max_u16[size_t(r_glob) * n_chunks + chunk_id] = m;
        }
    }
#endif
}

// Memory-bandwidth-optimal Decode/Verify QSA Indexer kernel for small row counts (cur <= 8, d=128, heads=4).
// Reads pooled_f16 ONCE across all cur rows (4 threads/group, 64 groups/block = 1 chunk) with FP32 accumulation.
// FP16 TensorCore (m16n8k16) fused QSA decode indexer scorer + chunk_max + optional L2 10-bit histogram.
// Geometry: 4 warps (128 threads)/CTA = 64 groups/CTA, K=128 (8 k-tiles of 16), 4 indexer heads.
// Each MMA tile N=8 computes 2 decode rows x 4 heads simultaneously (24 MMAs vs 1024 scalar FMAs!).

// Fused TensorCore FP8 E4M3 (m16n8k32, f16 accum) QSA Prefill Indexer GEMM + 4-head ReLU-Sum + Chunk-Max.
// Halves pooled_index_keys DRAM traffic, halves K-stages (2x BK=64) & MMAs on sm_89+ (RTX 4090 / 5090 / PRO 5000).
__global__ void __launch_bounds__(256, 3) qsa_indexer_relu_sum4_mma128_e4m3_kernel(
        const uint8_t *__restrict__ pooled_e4m3,
        const uint8_t *__restrict__ q_e4m3,
        const int *__restrict__ positions,
        uint16_t *__restrict__ scores_u16,
        uint16_t *__restrict__ chunk_max_u16,
        int groups, int scores_stride, int n_chunks,
        int cur, int pool) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int g_base = int(blockIdx.x) * 128;
    const int r_base = int(blockIdx.y) * 32;
    const int r_cnt  = min(32, cur - r_base);
    if (r_cnt <= 0 || g_base >= groups) return;

    const int tid  = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31

    __shared__ int s_skip;
    if (warp == 0) {
        int cmax = (lane < r_cnt) ? ((positions[r_base + lane] + 1) / pool) : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            cmax = max(cmax, __shfl_xor_sync(0xffffffffu, cmax, off));
        if (lane == 0) s_skip = (g_base >= cmax) ? 1 : 0;
    }
    __syncthreads();
    if (s_skip) return;

    constexpr int BK = 64; // 64 e4m3 bytes = 4 x 16B chunks -> 2 stages cover full K=128
    union SharedMem {
        struct {
            uint8_t a[2][128][BK]; // 16 KB
            uint8_t b[2][128][BK]; // 16 KB
        } ab;
        __half out[32][128 + 8];   // 8.5 KB (reused after K-loop)
    };
    __shared__ alignas(16) SharedMem smem;

    auto issue_stage = [&](int stage, int k_off) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256; // 0..511
            const int m   = idx >> 2;       // 0..127
            const int k16 = idx & 3;        // 0..3
            const int g   = g_base + m;
            const bool valid = g < groups;
            void *dst = &smem.ab.a[stage][m][(k16 ^ ((m >> 1) & 3)) << 4];
            qsa_cp_async_16_pred(dst, pooled_e4m3 + size_t(valid ? g : 0) * 128 + k_off + (k16 << 4), valid ? 16 : 0);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256; // 0..511
            const int n   = idx >> 2;       // 0..127 (32 rows x 4 heads)
            const int k16 = idx & 3;        // 0..3
            const int qr  = n >> 2;         // 0..31
            const bool valid = qr < r_cnt;
            void *dst = &smem.ab.b[stage][n][(k16 ^ ((n >> 1) & 3)) << 4];
            qsa_cp_async_16_pred(dst, q_e4m3 + size_t(valid ? (r_base * 4 + n) : 0) * 128 + k_off + (k16 << 4), valid ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const int wm = warp >> 1;
    const int wn = warp & 1;

    uint32_t acc[2][8][2] = {};
    issue_stage(0, 0);

    const int a_r_off  = lane & 15;
    const int a_k16_hi = (lane >> 4) & 1;
    const int b_r_off  = ((lane >> 4) << 3) + (lane & 7);
    const int b_k16_hi = (lane >> 3) & 1;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int stage = ks;
        if (ks == 0) {
            issue_stage(1, BK);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k16_base = kk << 1;
            uint32_t fa[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar   = wm * 32 + mi * 16 + a_r_off;
                const int ak16 = (k16_base + a_k16_hi) ^ ((ar >> 1) & 3);
                ldmatrix_x4(fa[mi], &smem.ab.a[stage][ar][ak16 << 4]);
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int br   = wn * 64 + np * 16 + b_r_off;
                const int bk16 = (k16_base + b_k16_hi) ^ ((br >> 1) & 3);
                uint32_t fb[4];
                ldmatrix_x4(fb, &smem.ab.b[stage][br][bk16 << 4]);
                const uint32_t b0[2] = {fb[0], fb[1]};
                const uint32_t b1[2] = {fb[2], fb[3]};
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k32_f16_e4m3(acc[mi][np * 2 + 0], fa[mi], b0);
                    mma_m16n8k32_f16_e4m3(acc[mi][np * 2 + 1], fa[mi], b1);
                }
            }
        }
        if (ks == 0) __syncthreads();
    }

    __syncthreads();

    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int m0 = wm * 32 + mi * 16 + gid;
        const int m1 = m0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int rl = wn * 16 + ni * 2 + (tid4 >> 1);
            const float2 h0 = __half22float2(*reinterpret_cast<const __half2 *>(&acc[mi][ni][0]));
            const float2 h1 = __half22float2(*reinterpret_cast<const __half2 *>(&acc[mi][ni][1]));
            float s0 = fmaxf(h0.x, 0.0f) + fmaxf(h0.y, 0.0f);
            float s1 = fmaxf(h1.x, 0.0f) + fmaxf(h1.y, 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            if ((tid4 & 1) == 0) {
                smem.out[rl][m0] = __float2half_rn(fminf(s0, 65504.0f));
                smem.out[rl][m1] = __float2half_rn(fminf(s1, 65504.0f));
            }
        }
    }
    __syncthreads();

    const int sub    = tid & 15;
    const int r_half = tid >> 4;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int rl = r_half + pass * 16;
        if (rl >= r_cnt) continue;
        const int r_glob = r_base + rl;
        const int g_off  = sub * 8;
        const int g_glob = g_base + g_off;
        const uint4 v = *reinterpret_cast<const uint4 *>(&smem.out[rl][g_off]);
        uint16_t *row_dst = scores_u16 + size_t(r_glob) * scores_stride;
        if (g_glob + 7 < groups) {
            *reinterpret_cast<uint4 *>(row_dst + g_glob) = v;
        } else if (g_glob < groups) {
            const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
            for (int k = 0; k < 8 && g_glob + k < groups; ++k)
                row_dst[g_glob + k] = vu[k];
        }
        uint16_t m = 0u;
        if (g_glob < groups) {
            const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
            const int valid = min(8, groups - g_glob);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                if (k < valid && vu[k] > m) m = vu[k];
        }
        m = max(m, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(m), 1)));
        m = max(m, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(m), 2)));
        m = max(m, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(m), 4)));
        if ((sub & 7) == 0) {
            const int chunk_id = (g_base >> 6) + (sub >> 3);
            if (chunk_id < n_chunks)
                chunk_max_u16[size_t(r_glob) * n_chunks + chunk_id] = m;
        }
    }
#endif
}

constexpr int kQsaHistShards = 16;

__global__ void __launch_bounds__(128, 2) qsa_indexer_relu_sum4_decode_kernel(
        const __half *__restrict__ pooled,
        const __half *__restrict__ q_f16,
        const int *__restrict__ positions,
        uint16_t *__restrict__ scores_u16,
        uint16_t *__restrict__ chunk_max_u16,
        int groups,
        int scores_stride,
        int n_chunks,
        int rows,
        int pool,
        const int *__restrict__ active_rows = nullptr,
        uint32_t *__restrict__ g_hist = nullptr,
        int chunks_per_cta = 1,
        bool is_tree = false) {
    pdl_wait();
    const int c_start  = int(blockIdx.x) * chunks_per_cta;
    const int c_end    = min(n_chunks, c_start + chunks_per_cta);
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int live     = active_rows ? min(rows, max(1, *active_rows)) : rows;

    __shared__ int s_complete[8];
    __shared__ int s_cmax;
    if (tid == 0) {
        int cmax = 0;
        const int tree_base_g = is_tree ? (positions[0] / pool) : 0;
        for (int r = 0; r < live; ++r) {
            const int cr = (positions[r] + 1) / pool;
            s_complete[r] = is_tree ? tree_base_g : cr;
            cmax = max(cmax, cr);
        }
        for (int r = live; r < 8; ++r) s_complete[r] = 0;
        s_cmax = cmax;
    }
    __syncthreads();
    const int cmax = s_cmax;
    if (c_start * 64 >= cmax) return;
    const int c_eff_end = min(c_end, (cmax + 63) >> 6);
    const int n_steps   = c_eff_end - c_start;
    if (n_steps <= 0) return;

    constexpr int STR = 136;
    __shared__ alignas(16) __half sK[2][64][STR];   // 34,816 B (true double-buffered!)
    __shared__ alignas(16) __half sQ[32][STR];      //  8,704 B
    __shared__ alignas(16) uint16_t s_out_u16[8][64]; // 1,024 B (all rows, single flush barrier!)
    __shared__ uint16_t s_wmax[8][4];               //     64 B (total ~44.6 KB -> 2 CTAs/SM!)

    const int q_rows = live * 4;
    for (int qr = tid >> 4; qr < q_rows; qr += 8) {
        const int c4 = tid & 15;
        const auto *qp = reinterpret_cast<const uint4 *>(q_f16 + size_t(qr) * 128);
        *reinterpret_cast<uint4 *>(&sQ[qr][c4 * 8]) = __ldg(&qp[c4]);
    }

    const int c4 = tid & 15;
    const int r0_ld = tid >> 4;
    auto prefetch_k_chunk = [&](int stage, int cid) {
        const int gb = cid * 64;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r_loc = r0_ld + it * 8;
            const int g = gb + r_loc;
            void *dst = &sK[stage][r_loc][c4 * 8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            const void *src = (g < groups) ? static_cast<const void *>(pooled + size_t(g) * 128 + c4 * 8) : static_cast<const void *>(pooled);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(g < groups ? 16 : 0) : "memory");
#else
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < groups) v = __ldg(reinterpret_cast<const uint4 *>(pooled + size_t(g) * 128) + c4);
            *reinterpret_cast<uint4 *>(dst) = v;
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    prefetch_k_chunk(0, c_start);

    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    const int a_row_ld = warp * 16 + (lane & 15);
    const int a_col_ld = (lane >> 4) * 8;
    const int b_row_off = lane & 7;
    const int b_col_ld  = ((lane >> 3) & 1) * 8;

    const int hist_shard = int(blockIdx.x) & (kQsaHistShards - 1);

    const int n_pairs = (live + 1) >> 1;
    for (int st = 0; st < n_steps; ++st) {
        const int chunk_id = c_start + st;
        const int g_base   = chunk_id * 64;
        const int cur_s    = st & 1;
        const int nxt_s    = cur_s ^ 1;
        if (st + 1 < n_steps) {
            prefetch_k_chunk(nxt_s, chunk_id + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();

        const int g0 = g_base + warp * 16 + gid;
        const int g1 = g0 + 8;

        for (int p = 0; p < n_pairs; ++p) {
            const int r0 = p * 2;
            const int r1 = r0 + 1;
            const int q_base = p * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[cur_s][a_row_ld][k0 + a_col_ld]));
                const uint32_t addr_b = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[q_base + b_row_off][k0 + b_col_ld]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_a));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr_b));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
#else
            const int n_lo = q_base + tid4 * 2;
            const int n_hi = n_lo + 1;
            for (int k = 0; k < 128; ++k) {
                const float k0v = __half2float(sK[cur_s][warp * 16 + gid][k]);
                const float k1v = __half2float(sK[cur_s][warp * 16 + gid + 8][k]);
                const float q0v = (n_lo < q_rows) ? __half2float(sQ[n_lo][k]) : 0.0f;
                const float q1v = (n_hi < q_rows) ? __half2float(sQ[n_hi][k]) : 0.0f;
                d0 = fmaf(k0v, q0v, d0); d1 = fmaf(k0v, q1v, d1);
                d2 = fmaf(k1v, q0v, d2); d3 = fmaf(k1v, q1v, d3);
            }
#endif
            float s_lo = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            float s_hi = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1);
            s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1);

            const int comp0 = s_complete[r0];
            const int comp1 = (r1 < live) ? s_complete[r1] : 0;
            const bool is_r0 = (tid4 == 0);
            const bool is_r1 = (tid4 == 2 && r1 < live);
            const int my_comp = is_r0 ? comp0 : comp1;

            uint16_t u0 = 0u, u1 = 0u;
            const int loc0 = warp * 16 + gid;
            if (is_r0 || is_r1) {
                if (g0 < my_comp) u0 = __half_as_ushort(__float2half_rn(fminf(s_lo, 65504.0f)));
                if (g1 < my_comp) u1 = __half_as_ushort(__float2half_rn(fminf(s_hi, 65504.0f)));
                const int r_slot = is_r0 ? r0 : r1;
                s_out_u16[r_slot][loc0]     = u0;
                s_out_u16[r_slot][loc0 + 8] = u1;
            }



            uint16_t wm = max(u0, u1);
            wm = max(wm, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(wm), 4)));
            wm = max(wm, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(wm), 8)));
            wm = max(wm, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(wm), 16)));
            if (lane == 0) s_wmax[r0][warp] = wm;
            if (lane == 2 && r1 < live) s_wmax[r1][warp] = wm;
        }
        __syncthreads();

        // Single coalesced flush of ALL live rows' scores + chunk_max!
        if (tid < live * 8) {
            const int r = tid >> 3;
            const int t8 = tid & 7;
            const int g_off = g_base + t8 * 8;
            if (g_off + 7 < groups) {
                *reinterpret_cast<uint4 *>(scores_u16 + size_t(r) * scores_stride + g_off) =
                    *reinterpret_cast<const uint4 *>(&s_out_u16[r][t8 * 8]);
            } else {
                for (int j = 0; j < 8; ++j)
                    if (g_off + j < groups) scores_u16[size_t(r) * scores_stride + g_off + j] = s_out_u16[r][t8 * 8 + j];
            }
        } else if (tid >= 64 && tid < 64 + live) {
            const int r = tid - 64;
            const uint16_t cm = max(max(s_wmax[r][0], s_wmax[r][1]), max(s_wmax[r][2], s_wmax[r][3]));
            chunk_max_u16[size_t(r) * n_chunks + chunk_id] = cm;
        }

        // 32-lane warp-batched emit into 16-way sharded g_hist (64x lower L2 atomic contention!).
        if (g_hist != nullptr) {
            for (int idx = warp; idx < live * 2; idx += 4) {
                const int r = idx >> 1;
                const int loc = ((idx & 1) << 5) + lane;
                const uint16_t u = s_out_u16[r][loc];
                const bool valid = (g_base + loc < s_complete[r]) && (u > 0u);
                const uint32_t act = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const uint32_t bin = uint32_t(u >> 5);
                    const uint32_t same = __match_any_sync(act, bin);
                    if (lane == __ffs(same) - 1)
                        atomicAdd(g_hist + (size_t(r) * kQsaHistShards + hist_shard) * 1024 + bin,
                                  uint32_t(__popc(same)));
                }
            }
        }
    }
    pdl_launch_dependents();
}


// FP8 E4M3 TensorCore (m16n8k32, f32 accum) Decode/Verify QSA Indexer kernel (d=128, heads=4).
// Cuts pooled_index_keys DRAM read traffic in HALF (128B vs 256B/group) and SMEM to 24.1 KB (4 CTAs/SM).
template <bool QIsFp8 = false>
__global__ void __launch_bounds__(128, 4) qsa_indexer_relu_sum4_decode_e4m3_kernel(
        const uint8_t *__restrict__ pooled_e4m3,
        const void *__restrict__ q_ptr,
        const int *__restrict__ positions,
        uint16_t *__restrict__ scores_u16,
        uint16_t *__restrict__ chunk_max_u16,
        int groups,
        int scores_stride,
        int n_chunks,
        int rows,
        int pool,
        const int *__restrict__ active_rows = nullptr,
        uint32_t *__restrict__ g_hist = nullptr,
        int chunks_per_cta = 1,
        bool is_tree = false) {
    pdl_wait();
    const int c_start  = int(blockIdx.x) * chunks_per_cta;
    const int c_end    = min(n_chunks, c_start + chunks_per_cta);
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int live     = active_rows ? min(rows, max(1, *active_rows)) : rows;

    __shared__ int s_complete[8];
    __shared__ int s_cmax;
    if (tid == 0) {
        int cmax = 0;
        const int tree_base_g = is_tree ? (positions[0] / pool) : 0;
        for (int r = 0; r < live; ++r) {
            const int cr = (positions[r] + 1) / pool;
            s_complete[r] = is_tree ? tree_base_g : cr;
            cmax = max(cmax, cr);
        }
        for (int r = live; r < 8; ++r) s_complete[r] = 0;
        s_cmax = cmax;
    }
    __syncthreads();
    const int cmax = s_cmax;
    if (c_start * 64 >= cmax) return;
    const int c_eff_end = min(c_end, (cmax + 63) >> 6);
    const int n_steps   = c_eff_end - c_start;
    if (n_steps <= 0) return;

    constexpr int STR = 144; // 128 + 16B padding: 16B aligned, bank-conflict-free for ldmatrix
    __shared__ alignas(16) uint8_t sK[2][64][STR];    // 18,432 B (half of FP16!)
    __shared__ alignas(16) uint8_t sQ[32][STR];       //  4,608 B
    __shared__ alignas(16) uint16_t s_out_u16[8][64]; //  1,024 B
    __shared__ uint16_t s_wmax[8][4];                 //     64 B (total ~24.1 KB -> 4 CTAs/SM!)

    const int q_rows = live * 4;
    const int c8     = tid & 7;
    const int r0_ld  = tid >> 3;
    if constexpr (QIsFp8) {
        const auto *q_u8 = static_cast<const uint8_t *>(q_ptr);
        for (int qr = r0_ld; qr < q_rows; qr += 16) {
            const auto *qp = reinterpret_cast<const uint4 *>(q_u8 + size_t(qr) * 128);
            *reinterpret_cast<uint4 *>(&sQ[qr][c8 * 16]) = __ldg(&qp[c8]);
        }
    } else {
        const auto *q_f16 = static_cast<const __half *>(q_ptr);
        const int total_v4 = q_rows * 32;
        for (int idx = tid; idx < total_v4; idx += 128) {
            const int qr = idx >> 5;
            const int c4 = idx & 31;
            const uint2 h4 = __ldg(reinterpret_cast<const uint2 *>(q_f16 + size_t(qr) * 128) + c4);
            const __half2 h01 = *reinterpret_cast<const __half2 *>(&h4.x);
            const __half2 h23 = *reinterpret_cast<const __half2 *>(&h4.y);
            const uint32_t b01 = uint32_t(__nv_cvt_halfraw2_to_fp8x2(__half2_raw(h01), __NV_SATFINITE, __NV_E4M3));
            const uint32_t b23 = uint32_t(__nv_cvt_halfraw2_to_fp8x2(__half2_raw(h23), __NV_SATFINITE, __NV_E4M3));
            *reinterpret_cast<uint32_t *>(&sQ[qr][c4 * 4]) = b01 | (b23 << 16);
        }
    }

    auto prefetch_k_chunk = [&](int stage, int cid) {
        const int gb = cid * 64;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r_loc = r0_ld + it * 16;
            const int g = gb + r_loc;
            void *dst = &sK[stage][r_loc][c8 * 16];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            const void *src = (g < groups) ? static_cast<const void *>(pooled_e4m3 + size_t(g) * 128 + c8 * 16)
                                           : static_cast<const void *>(pooled_e4m3);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(g < groups ? 16 : 0) : "memory");
#else
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < groups) v = __ldg(reinterpret_cast<const uint4 *>(pooled_e4m3 + size_t(g) * 128) + c8);
            *reinterpret_cast<uint4 *>(dst) = v;
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    prefetch_k_chunk(0, c_start);

    const int gid  = lane >> 2;
    const int tid4 = lane & 3;
    const int a_row_ld = warp * 16 + (lane & 15);
    const int a_col_ld = (lane >> 4) * 16;
    const int b_row_off = lane & 7;
    const int b_col_ld  = ((lane >> 3) & 1) * 16;
    const int hist_shard = int(blockIdx.x) & (kQsaHistShards - 1);

    const int n_pairs = (live + 1) >> 1;
    for (int st = 0; st < n_steps; ++st) {
        const int chunk_id = c_start + st;
        const int g_base   = chunk_id * 64;
        const int cur_s    = st & 1;
        const int nxt_s    = cur_s ^ 1;
        if (st + 1 < n_steps) {
            prefetch_k_chunk(nxt_s, chunk_id + 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();

        const int g0 = g_base + warp * 16 + gid;
        const int g1 = g0 + 8;

        for (int p = 0; p < n_pairs; ++p) {
            const int r0 = p * 2;
            const int r1 = r0 + 1;
            const int q_base = p * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 32) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sK[cur_s][a_row_ld][k0 + a_col_ld]));
                const uint32_t addr_b = static_cast<uint32_t>(__cvta_generic_to_shared(&sQ[q_base + b_row_off][k0 + b_col_ld]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_a));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(addr_b));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
#else
            const int n_lo = q_base + tid4 * 2;
            const int n_hi = n_lo + 1;
            for (int k = 0; k < 128; ++k) {
                const float k0v = __half2float(__half(__nv_cvt_fp8_to_halfraw(sK[cur_s][warp * 16 + gid][k], __NV_E4M3)));
                const float k1v = __half2float(__half(__nv_cvt_fp8_to_halfraw(sK[cur_s][warp * 16 + gid + 8][k], __NV_E4M3)));
                const float q0v = (n_lo < q_rows) ? __half2float(__half(__nv_cvt_fp8_to_halfraw(sQ[n_lo][k], __NV_E4M3))) : 0.0f;
                const float q1v = (n_hi < q_rows) ? __half2float(__half(__nv_cvt_fp8_to_halfraw(sQ[n_hi][k], __NV_E4M3))) : 0.0f;
                d0 = fmaf(k0v, q0v, d0); d1 = fmaf(k0v, q1v, d1);
                d2 = fmaf(k1v, q0v, d2); d3 = fmaf(k1v, q1v, d3);
            }
#endif
            float s_lo = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f);
            float s_hi = fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1);
            s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1);

            const int comp0 = s_complete[r0];
            const int comp1 = (r1 < live) ? s_complete[r1] : 0;
            const bool is_r0 = (tid4 == 0);
            const bool is_r1 = (tid4 == 2 && r1 < live);
            const int my_comp = is_r0 ? comp0 : comp1;

            uint16_t u0 = 0u, u1 = 0u;
            const int loc0 = warp * 16 + gid;
            if (is_r0 || is_r1) {
                if (g0 < my_comp) u0 = __half_as_ushort(__float2half_rn(fminf(s_lo, 65504.0f)));
                if (g1 < my_comp) u1 = __half_as_ushort(__float2half_rn(fminf(s_hi, 65504.0f)));
                const int r_slot = is_r0 ? r0 : r1;
                s_out_u16[r_slot][loc0]     = u0;
                s_out_u16[r_slot][loc0 + 8] = u1;
            }

            uint16_t wm = max(u0, u1);
            wm = max(wm, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(wm), 4)));
            wm = max(wm, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(wm), 8)));
            wm = max(wm, uint16_t(__shfl_xor_sync(0xffffffffu, unsigned(wm), 16)));
            if (lane == 0) s_wmax[r0][warp] = wm;
            if (lane == 2 && r1 < live) s_wmax[r1][warp] = wm;
        }
        __syncthreads();

        if (tid < live * 8) {
            const int r = tid >> 3;
            const int t8 = tid & 7;
            const int g_off = g_base + t8 * 8;
            if (g_off + 7 < groups) {
                *reinterpret_cast<uint4 *>(scores_u16 + size_t(r) * scores_stride + g_off) =
                    *reinterpret_cast<const uint4 *>(&s_out_u16[r][t8 * 8]);
            } else {
                for (int j = 0; j < 8; ++j)
                    if (g_off + j < groups) scores_u16[size_t(r) * scores_stride + g_off + j] = s_out_u16[r][t8 * 8 + j];
            }
        } else if (tid >= 64 && tid < 64 + live) {
            const int r = tid - 64;
            const uint16_t cm = max(max(s_wmax[r][0], s_wmax[r][1]), max(s_wmax[r][2], s_wmax[r][3]));
            chunk_max_u16[size_t(r) * n_chunks + chunk_id] = cm;
        }

        if (g_hist != nullptr) {
            for (int idx = warp; idx < live * 2; idx += 4) {
                const int r = idx >> 1;
                const int loc = ((idx & 1) << 5) + lane;
                const uint16_t u = s_out_u16[r][loc];
                const bool valid = (g_base + loc < s_complete[r]) && (u > 0u);
                const uint32_t act = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const uint32_t bin = uint32_t(u >> 5);
                    const uint32_t same = __match_any_sync(act, bin);
                    if (lane == __ffs(same) - 1)
                        atomicAdd(g_hist + (size_t(r) * kQsaHistShards + hist_shard) * 1024 + bin,
                                  uint32_t(__popc(same)));
                }
            }
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ uint64_t qsa_rank_key_u16(uint16_t u, int group) {
    return (uint64_t(u) << 32) | (0xffffffffu - uint32_t(group));
}

template <int Items>
__global__ void qsa_select_cells_cub_f16_kernel(const uint16_t *__restrict__ scores_u16,
                                                int score_stride,
                                                const int *__restrict__ positions,
                                                int32_t *__restrict__ out_cells,
                                                int n_sel,
                                                int pool,
                                                int top) {
    constexpr int THREADS = 256;
    using Sort = cub::BlockRadixSort<uint64_t, THREADS, Items>;
    __shared__ typename Sort::TempStorage sort_storage;
    __shared__ uint64_t s_cutoff;
    __shared__ int warp_totals[8];
    __shared__ int s_out_blocks;

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int visible = positions[row] + 1;
    const int complete = visible / pool;
    int32_t *dst = out_cells + size_t(row) * n_sel;

    if (complete <= top) {
        for (int i = tid; i < n_sel; i += THREADS)
            dst[i] = (i < visible) ? i : -1;
        return;
    }

    const uint16_t *row_scores = scores_u16 + size_t(row) * score_stride;
    uint64_t keys[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int g = tid + j * THREADS;
        keys[j] = (g < complete) ? qsa_rank_key_u16(row_scores[g], g) : 0ull;
    }
    Sort(sort_storage).SortDescending(keys);
    if (tid == (top - 1) / Items)
        s_cutoff = keys[(top - 1) % Items];
    if (tid == 0)
        s_out_blocks = 0;
    __syncthreads();

    const uint64_t cutoff = s_cutoff;
    const int tail_start = complete * pool;
    for (int base = 0; base < complete; base += THREADS) {
        const int g = base + tid;
        const bool keep = (g < complete) && (qsa_rank_key_u16(row_scores[g], g) >= cutoff);
        const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) warp_totals[warp] = __popc(ballot);
        __syncthreads();
        int warp_prefix = 0, block_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) warp_prefix += warp_totals[w];
            block_total += warp_totals[w];
        }
        if (keep) {
            const int rank = s_out_blocks + warp_prefix + __popc(ballot & lane_mask);
            if (rank < top) {
                const int out_idx = rank * pool;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j < pool) dst[out_idx + j] = g * pool + j;
            }
        }
        __syncthreads();
        if (tid == 0) s_out_blocks += block_total;
        __syncthreads();
    }
    for (int i = s_out_blocks * pool + tid; i < top * pool; i += THREADS)
        dst[i] = -1;
    if (tid < pool - 1) {
        const int c = tail_start + tid;
        dst[top * pool + tid] = (c < visible) ? c : -1;
    }
}

// High-throughput FP16 + 64-group chunk_max QSA cell selector.
// Non-negative FP16 bit patterns are 15-bit monotonic unsigned ints (0..31743):
//   - Pass 1: 128-bit uint4 loads (8 scores/load) into a compact 1024-bin (4 KB) histogram + O(1) parallel scan.
//   - Pass 2: chunk_max pruning skips ~90-98% of 64-group chunks without loading scores_u16!
//   - Fallback: exact 5-bit (32-bin) sub-histogram for ties / large boundary bins, 100% deterministic ascending-index.
template <int THREADS>
__global__ void qsa_select_cells_f16_kernel(const uint16_t *__restrict__ scores_u16,
                                            int score_stride,
                                            const uint16_t *__restrict__ chunk_max_u16,
                                            int n_chunks,
                                            const int *__restrict__ positions,
                                            int32_t *__restrict__ out_cells,
                                            int n_sel,
                                            int pool,
                                            int top,
                                            const int *__restrict__ active_rows = nullptr,
                                            uint32_t *__restrict__ precomputed_hist = nullptr) {
    pdl_wait();
    if (active_rows && int(blockIdx.x) >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }
    constexpr int WARPS     = THREADS / 32;
    constexpr int kIntItems = 1024 / THREADS; // 4 for 256, 1 for 1024
    using IntSort = cub::BlockRadixSort<int, THREADS, kIntItems>;

    struct SharedStorage {
        int sel[1024];
        int ties[1024];
        uint32_t active_chunks[256];
        union {
            uint32_t hist[4][1024]; // 16 KB: 4-way warp-privatized Pass 1 histogram
            uint32_t cand32[2048];  //  8 KB: compact ((u & 31) << 24) | g
            typename IntSort::TempStorage int_sort;
        } u;
    };
    __shared__ alignas(16) SharedStorage smem;
    __shared__ uint32_t s_b_hi;
    __shared__ uint32_t s_b_lo;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_zero_total;
    __shared__ uint32_t s_bucket_cnt;
    __shared__ uint32_t s_sel_cnt;
    __shared__ uint32_t s_tie_cnt;
    __shared__ uint32_t s_eq_tie_cnt;
    __shared__ uint32_t s_act_cnt;
    __shared__ uint32_t s_sub_thresh;
    __shared__ uint32_t s_sub_tie_total;
    __shared__ int s_sub_tie_rem;
    __shared__ int s_need;
    __shared__ int s_tie_rem;
    __shared__ int s_out_blocks;
    __shared__ uint32_t s_scan_warp[8];
    __shared__ uint32_t s_sub_hist[32];
    __shared__ int warp_totals[WARPS];
    __shared__ int warp_eq_totals[WARPS];

    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const int visible  = positions[row] + 1;
    const int complete = visible / pool;
    int32_t *dst = out_cells + size_t(row) * n_sel;

    if (complete <= top) {
        if (precomputed_hist != nullptr) {
            uint32_t *gh = precomputed_hist + size_t(row) * 1024;
            for (int i = tid; i < 1024; i += THREADS) gh[i] = 0u;
        }
        for (int i = tid; i < n_sel; i += THREADS)
            dst[i] = (i < visible) ? i : -1;
        return;
    }

    const uint16_t *row_scores = scores_u16 + size_t(row) * score_stride;
    const uint16_t *row_cmax   = chunk_max_u16 + size_t(row) * n_chunks;
    const int vec8_n = complete >> 3;
    const auto *row_v8 = reinterpret_cast<const uint4 *>(row_scores);
    const int tail_start = complete * pool;

    if (tid == 0) {
        s_b_lo       = 0u;
        s_zero_total = 0u;
        s_need       = top;
        s_out_blocks = 0;
    }
    uint32_t c3 = 0u, c2 = 0u, c1 = 0u, c0 = 0u, sum4 = 0u, wpref = 0u;
    int blk = 0;
    if (precomputed_hist != nullptr) {
        uint32_t *gh = precomputed_hist + size_t(row) * 1024;
        if (tid < 256) {
            blk = 255 - tid;
            const int b0 = blk * 4;
            c0 = gh[b0 + 0]; c1 = gh[b0 + 1]; c2 = gh[b0 + 2]; c3 = gh[b0 + 3];
            gh[b0 + 0] = 0u; gh[b0 + 1] = 0u; gh[b0 + 2] = 0u; gh[b0 + 3] = 0u;
            sum4 = c3 + c2 + c1 + c0;
            wpref = sum4;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, wpref, off);
                if (lane >= off) wpref += n;
            }
            if (lane == 31) s_scan_warp[warp] = wpref;
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t wp = (lane < 8) ? s_scan_warp[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, wp, off);
                if (lane >= off) wp += n;
            }
            if (lane < 8) s_scan_warp[lane] = wp;
            if (lane == 7) s_zero_total = (uint32_t(complete) > wp) ? (uint32_t(complete) - wp) : 0u;
        }
        __syncthreads();
        if (tid == 255) {
            const uint32_t zt = s_zero_total;
            c0 += zt;
            sum4 += zt;
            wpref += zt;
        }
    } else {
    auto *hist_flat4 = reinterpret_cast<uint4 *>(&smem.u.hist[0][0]);
    for (int i = tid; i < 1024; i += THREADS)
        hist_flat4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    uint32_t *whist = smem.u.hist[warp & 3];
    const int full_chunks = complete >> 6;

    // Exact Pass-0 chunk_max lower-bound pre-filter:
    // Any full chunk c < full_chunks has >=1 valid element == row_cmax[c].
    // Therefore if >= top full chunks satisfy (row_cmax[c] >> 5) >= b_lo, then >= top
    // valid elements satisfy (score >> 5) >= b_lo, proving b_hi >= b_lo with 0 false negatives.
    // All chunks with row_cmax[c] < (b_lo << 5) can be skipped completely in Pass 1 (~85-90% at 1M!).
    if (full_chunks > top + 64) {
        for (int c = tid; c < full_chunks; c += THREADS) {
            const uint32_t cm = __ldg(&row_cmax[c]);
            if (cm) atomicAdd(&whist[cm >> 5], 1u);
        }
        __syncthreads();

        uint32_t c3 = 0u, c2 = 0u, c1 = 0u, c0 = 0u, sum4 = 0u, wpref = 0u;
        int blk = 0;
        if (tid < 256) {
            blk = 255 - tid;
            auto hsum = [&](int b) -> uint32_t {
                return smem.u.hist[0][b] + smem.u.hist[1][b] + smem.u.hist[2][b] + smem.u.hist[3][b];
            };
            c3 = hsum(blk * 4 + 3);
            c2 = hsum(blk * 4 + 2);
            c1 = hsum(blk * 4 + 1);
            c0 = hsum(blk * 4 + 0);
            sum4 = c3 + c2 + c1 + c0;
            wpref = sum4;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, wpref, off);
                if (lane >= off) wpref += n;
            }
            if (lane == 31) s_scan_warp[warp] = wpref;
        }
        __syncthreads();
        if (warp == 0) {
            uint32_t wp = (lane < 8) ? s_scan_warp[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, wp, off);
                if (lane >= off) wp += n;
            }
            if (lane < 8) s_scan_warp[lane] = wp;
        }
        __syncthreads();
        if (tid < 256) {
            const uint32_t wbase = (warp > 0) ? s_scan_warp[warp - 1] : 0u;
            const uint32_t excl  = wbase + wpref - sum4;
            const uint32_t incl  = excl + sum4;
            const uint32_t need  = uint32_t(top);
            if (excl < need && incl >= need) {
                uint32_t acc = excl;
                if (acc + c3 >= need) s_b_lo = uint32_t(blk * 4 + 3);
                else if ((acc += c3) + c2 >= need) s_b_lo = uint32_t(blk * 4 + 2);
                else if ((acc += c2) + c1 >= need) s_b_lo = uint32_t(blk * 4 + 1);
                else s_b_lo = uint32_t(blk * 4 + 0);
            }
        }
        __syncthreads();
        for (int i = tid; i < 1024; i += THREADS)
            hist_flat4[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
    }

    const uint32_t b_lo   = s_b_lo;
    const uint32_t min_lo = b_lo << 5;

    // Pass 1: 128-bit uint4 vectorized 10-bit histogram into 4-way warp-privatized SMEM.
    if (b_lo > 0u) {
        // Pruned Pass 1: visit only full chunks with row_cmax[c] >= min_lo, plus the partial tail chunk.
        for (int cb = 0; cb < full_chunks; cb += 256) {
            if (tid == 0) s_act_cnt = 0u;
            __syncthreads();
            if (tid < 256) {
                const int c = cb + tid;
                const bool active = (c < full_chunks) && (__ldg(&row_cmax[c]) >= uint16_t(min_lo));
                const uint32_t bal = __ballot_sync(0xffffffffu, active);
                uint32_t base_idx = 0u;
                if (lane == 0 && bal)
                    base_idx = atomicAdd(&s_act_cnt, uint32_t(__popc(bal)));
                base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
                if (active)
                    smem.active_chunks[base_idx + uint32_t(__popc(bal & lane_mask))] = uint32_t(c);
            }
            __syncthreads();
            const int n_act = int(s_act_cnt);
            if (n_act == 0) continue;
            const int total_v8 = n_act * 8;
            for (int k = tid; k < total_v8; k += THREADS) {
                const int c  = int(smem.active_chunks[k >> 3]);
                const int g0 = (c << 6) + ((k & 7) << 3);
                const uint4 v = __ldg(reinterpret_cast<const uint4 *>(row_scores + g0));
                if ((v.x | v.y | v.z | v.w) == 0u) continue;
                const uint32_t u0 = v.x & 0xffffu, u1 = v.x >> 16;
                const uint32_t u2 = v.y & 0xffffu, u3 = v.y >> 16;
                const uint32_t u4 = v.z & 0xffffu, u5 = v.z >> 16;
                const uint32_t u6 = v.w & 0xffffu, u7 = v.w >> 16;
                if (u0 >= min_lo) atomicAdd(&whist[u0 >> 5], 1u);
                if (u1 >= min_lo) atomicAdd(&whist[u1 >> 5], 1u);
                if (u2 >= min_lo) atomicAdd(&whist[u2 >> 5], 1u);
                if (u3 >= min_lo) atomicAdd(&whist[u3 >> 5], 1u);
                if (u4 >= min_lo) atomicAdd(&whist[u4 >> 5], 1u);
                if (u5 >= min_lo) atomicAdd(&whist[u5 >> 5], 1u);
                if (u6 >= min_lo) atomicAdd(&whist[u6 >> 5], 1u);
                if (u7 >= min_lo) atomicAdd(&whist[u7 >> 5], 1u);
            }
            __syncthreads();
        }
        for (int g = (full_chunks << 6) + tid; g < complete; g += THREADS) {
            const uint32_t u = __ldg(&row_scores[g]);
            if (u >= min_lo) atomicAdd(&whist[u >> 5], 1u);
        }
        __syncthreads();
    } else {
        uint32_t zero_cnt = 0u;
        for (int i8 = tid; i8 < vec8_n; i8 += THREADS) {
            const uint4 v = __ldg(&row_v8[i8]);
            if ((v.x | v.y | v.z | v.w) == 0u) {
                zero_cnt += 8u;
                continue;
            }
            const uint32_t u0 = v.x & 0xffffu, u1 = v.x >> 16;
            const uint32_t u2 = v.y & 0xffffu, u3 = v.y >> 16;
            const uint32_t u4 = v.z & 0xffffu, u5 = v.z >> 16;
            const uint32_t u6 = v.w & 0xffffu, u7 = v.w >> 16;
            if (u0) atomicAdd(&whist[u0 >> 5], 1u); else ++zero_cnt;
            if (u1) atomicAdd(&whist[u1 >> 5], 1u); else ++zero_cnt;
            if (u2) atomicAdd(&whist[u2 >> 5], 1u); else ++zero_cnt;
            if (u3) atomicAdd(&whist[u3 >> 5], 1u); else ++zero_cnt;
            if (u4) atomicAdd(&whist[u4 >> 5], 1u); else ++zero_cnt;
            if (u5) atomicAdd(&whist[u5 >> 5], 1u); else ++zero_cnt;
            if (u6) atomicAdd(&whist[u6 >> 5], 1u); else ++zero_cnt;
            if (u7) atomicAdd(&whist[u7 >> 5], 1u); else ++zero_cnt;
        }
        for (int g = (vec8_n << 3) + tid; g < complete; g += THREADS) {
            const uint32_t u = __ldg(&row_scores[g]);
            if (u) atomicAdd(&whist[u >> 5], 1u); else ++zero_cnt;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            zero_cnt += __shfl_down_sync(0xffffffffu, zero_cnt, off);
        if (lane == 0 && zero_cnt > 0u) {
            atomicAdd(&smem.u.hist[0][0], zero_cnt);
            atomicAdd(&s_zero_total, zero_cnt);
        }
        __syncthreads();
    }

    // O(1) parallel descending scan of 1024 bins using 256 threads (summing 4 privatized copies).
    if (tid < 256) {
        blk = 255 - tid;
        auto hsum = [&](int b) -> uint32_t {
            return smem.u.hist[0][b] + smem.u.hist[1][b] + smem.u.hist[2][b] + smem.u.hist[3][b];
        };
        c3 = hsum(blk * 4 + 3);
        c2 = hsum(blk * 4 + 2);
        c1 = hsum(blk * 4 + 1);
        c0 = hsum(blk * 4 + 0);
        sum4 = c3 + c2 + c1 + c0;
        wpref = sum4;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wpref, off);
            if (lane >= off) wpref += n;
        }
        if (lane == 31) s_scan_warp[warp] = wpref;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t wp = (lane < 8) ? s_scan_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wp, off);
            if (lane >= off) wp += n;
        }
        if (lane < 8) s_scan_warp[lane] = wp;
    }
    __syncthreads();
    } // end else (precomputed_hist == nullptr)
    if (tid < 256) {
        const uint32_t wbase = (warp > 0) ? s_scan_warp[warp - 1] : 0u;
        const uint32_t excl  = wbase + wpref - sum4;
        const uint32_t incl  = excl + sum4;
        const uint32_t need  = uint32_t(top);
        if (excl < need && incl >= need) {
            uint32_t acc = excl;
            if (acc + c3 >= need) {
                s_b_hi = uint32_t(blk * 4 + 3); s_need = int(need - acc); s_bucket_cnt = c3;
            } else if ((acc += c3) + c2 >= need) {
                s_b_hi = uint32_t(blk * 4 + 2); s_need = int(need - acc); s_bucket_cnt = c2;
            } else if ((acc += c2) + c1 >= need) {
                s_b_hi = uint32_t(blk * 4 + 1); s_need = int(need - acc); s_bucket_cnt = c1;
            } else {
                acc += c1;
                s_b_hi = uint32_t(blk * 4 + 0); s_need = int(need - acc); s_bucket_cnt = c0;
            }
        }
    }
    __syncthreads();

    const uint32_t b_hi = s_b_hi;
    const uint16_t min_u = uint16_t(b_hi << 5);
    const int complete_chunks = (complete + 63) >> 6;
    bool handled_fast_sub = false;

    // Fast 2-pass path with chunk_max pruning + 32-bin 5-bit sub-histogram (zero 64-bit CandSort!).
    if (b_hi > 0u && s_bucket_cnt <= 2048u && top <= 1024 && complete < (1 << 24)) {
        if (tid == 0) {
            s_sel_cnt = 0u;
            s_tie_cnt = 0u;
        }
        if (tid < 32) s_sub_hist[tid] = 0u;
        __syncthreads();

        for (int cb = 0; cb < complete_chunks; cb += 256) {
            if (tid == 0) s_act_cnt = 0u;
            __syncthreads();
            if (tid < 256) {
                const int c = cb + tid;
                const bool active = (c < complete_chunks) && (__ldg(&row_cmax[c]) >= min_u);
                const uint32_t bal = __ballot_sync(0xffffffffu, active);
                uint32_t base_idx = 0u;
                if (lane == 0 && bal)
                    base_idx = atomicAdd(&s_act_cnt, uint32_t(__popc(bal)));
                base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
                if (active)
                    smem.active_chunks[base_idx + uint32_t(__popc(bal & lane_mask))] = uint32_t(c);
            }
            __syncthreads();
            const int n_act = int(s_act_cnt);
            if (n_act == 0) continue;
            const int total_v8 = n_act * 8;
            for (int k = tid; k < total_v8; k += THREADS) {
                const int c  = int(smem.active_chunks[k >> 3]);
                const int g0 = (c << 6) + ((k & 7) << 3);
                if (g0 >= complete) continue;
                const uint4 v = __ldg(reinterpret_cast<const uint4 *>(row_scores + g0));
                const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int g = g0 + j;
                    if (g < complete) {
                        const uint32_t u = vu[j];
                        if (u >= uint32_t(min_u)) {
                            if ((u >> 5) > b_hi) {
                                const uint32_t idx = atomicAdd(&s_sel_cnt, 1u);
                                if (idx < uint32_t(top)) smem.sel[idx] = g;
                            } else {
                                const uint32_t sub = u & 31u;
                                atomicAdd(&s_sub_hist[sub], 1u);
                                const uint32_t cidx = atomicAdd(&s_tie_cnt, 1u);
                                if (cidx < 2048u)
                                    smem.u.cand32[cidx] = (sub << 24) | uint32_t(g);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Resolve exact 5-bit cutoff in 1 warp shuffle (< 10 ns).
        const int need_rem = s_need;
        const int cand_cnt = int(s_tie_cnt);
        if (tid < 32) {
            const int sub_b = 31 - tid;
            const int c = int(s_sub_hist[sub_b]);
            int pref = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, pref, off);
                if (tid >= off) pref += n;
            }
            const uint32_t hit = __ballot_sync(0xffffffffu, pref >= need_rem);
            if (hit) {
                const int win_lane = __ffs(hit) - 1;
                if (tid == win_lane) {
                    s_sub_thresh    = uint32_t(31 - win_lane);
                    s_sub_tie_rem   = need_rem - (pref - c);
                    s_sub_tie_total = uint32_t(c);
                }
            }
        }
        __syncthreads();

        if (s_sub_tie_total <= 1024u) {
            const uint32_t sub_thresh = s_sub_thresh;
            const int sub_tie_rem     = s_sub_tie_rem;
            const bool take_all_ties  = (s_sub_tie_total <= uint32_t(sub_tie_rem));
            if (tid == 0) s_eq_tie_cnt = 0u;
            __syncthreads();

            for (int k = tid; k < cand_cnt; k += THREADS) {
                const uint32_t cv  = smem.u.cand32[k];
                const uint32_t sub = cv >> 24;
                const int g        = int(cv & 0xffffffu);
                if (sub > sub_thresh || (sub == sub_thresh && take_all_ties)) {
                    const uint32_t idx = atomicAdd(&s_sel_cnt, 1u);
                    if (idx < uint32_t(top)) smem.sel[idx] = g;
                } else if (sub == sub_thresh) {
                    const uint32_t tidx = atomicAdd(&s_eq_tie_cnt, 1u);
                    if (tidx < 1024u) smem.ties[tidx] = g;
                }
            }
            __syncthreads();

            const int bit_width = max(1, 32 - __clz(complete));
            const int sentinel  = (1 << bit_width) - 1;

            if (!take_all_ties && sub_tie_rem > 0 && s_eq_tie_cnt > 0u) {
                const int eq_cnt = int(s_eq_tie_cnt);
                int tie_keys[kIntItems];
#pragma unroll
                for (int j = 0; j < kIntItems; ++j) {
                    const int k = tid + j * THREADS;
                    tie_keys[j] = (k < eq_cnt) ? smem.ties[k] : sentinel;
                }
                __syncthreads();
                IntSort(smem.u.int_sort).Sort(tie_keys, 0, bit_width);
                __syncthreads();
                const int base_cnt = int(s_sel_cnt);
#pragma unroll
                for (int j = 0; j < kIntItems; ++j) {
                    const int rank = tid * kIntItems + j;
                    if (rank < sub_tie_rem && base_cnt + rank < top)
                        smem.sel[base_cnt + rank] = tie_keys[j];
                }
                __syncthreads();
                if (tid == 0)
                    s_sel_cnt = uint32_t(min(top, base_cnt + sub_tie_rem));
                __syncthreads();
            }

            const int total_sel = min(top, int(s_sel_cnt));
            int sel_keys[kIntItems];
#pragma unroll
            for (int j = 0; j < kIntItems; ++j) {
                const int k = tid + j * THREADS;
                sel_keys[j] = (k < total_sel) ? smem.sel[k] : sentinel;
            }
            __syncthreads();
            IntSort(smem.u.int_sort).Sort(sel_keys, 0, bit_width);
            __syncthreads();

#pragma unroll
            for (int j = 0; j < kIntItems; ++j) {
                const int rank = tid * kIntItems + j;
                if (rank < top) {
                    const int g = sel_keys[j];
                    const int out_idx = rank * pool;
                    if (g < sentinel) {
#pragma unroll
                        for (int m = 0; m < 4; ++m)
                            if (m < pool) dst[out_idx + m] = g * pool + m;
                    } else {
#pragma unroll
                        for (int m = 0; m < 4; ++m)
                            if (m < pool) dst[out_idx + m] = -1;
                    }
                }
            }
            if (tid < pool - 1) {
                const int c = tail_start + tid;
                dst[top * pool + tid] = (c < visible) ? c : -1;
            }
            return;
        } else {
            if (tid == 0) {
                s_thresh  = (b_hi << 5) | s_sub_thresh;
                s_tie_rem = s_sub_tie_rem;
            }
            __syncthreads();
            handled_fast_sub = true;
        }
    }

    // Exact 5-bit (32-bin) fallback for zero-boundary, large tie bucket, or top > 1024.
    if (!handled_fast_sub) {
        if (b_hi == 0u && s_zero_total == s_bucket_cnt) {
            if (tid == 0) {
                s_thresh  = 0u;
                s_tie_rem = s_need;
            }
            __syncthreads();
        } else {
            if (tid < 32) s_sub_hist[tid] = 0u;
            __syncthreads();
            for (int cb = 0; cb < complete_chunks; cb += 256) {
                if (tid == 0) s_act_cnt = 0u;
                __syncthreads();
                if (tid < 256) {
                    const int c = cb + tid;
                    const bool active = (c < complete_chunks) && (b_hi == 0u || __ldg(&row_cmax[c]) >= min_u);
                    const uint32_t bal = __ballot_sync(0xffffffffu, active);
                    uint32_t base_idx = 0u;
                    if (lane == 0 && bal)
                        base_idx = atomicAdd(&s_act_cnt, uint32_t(__popc(bal)));
                    base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
                    if (active)
                        smem.active_chunks[base_idx + uint32_t(__popc(bal & lane_mask))] = uint32_t(c);
                }
                __syncthreads();
                const int n_act = int(s_act_cnt);
                const int total_v8 = n_act * 8;
                for (int k = tid; k < total_v8; k += THREADS) {
                    const int c  = int(smem.active_chunks[k >> 3]);
                    const int g0 = (c << 6) + ((k & 7) << 3);
                    if (g0 >= complete) continue;
                    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(row_scores + g0));
                    const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int g = g0 + j;
                        if (g < complete) {
                            const uint32_t u = vu[j];
                            if ((u >> 5) == b_hi)
                                atomicAdd(&s_sub_hist[u & 31u], 1u);
                        }
                    }
                }
                __syncthreads();
            }
            if (tid < 32) {
                const int sub_b = 31 - tid;
                const int c = int(s_sub_hist[sub_b]);
                int pref = c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int n = __shfl_up_sync(0xffffffffu, pref, off);
                    if (tid >= off) pref += n;
                }
                const uint32_t hit = __ballot_sync(0xffffffffu, pref >= s_need);
                if (hit) {
                    const int win_lane = __ffs(hit) - 1;
                    if (tid == win_lane) {
                        s_thresh  = (b_hi << 5) | uint32_t(31 - win_lane);
                        s_tie_rem = s_need - (pref - c);
                    }
                }
            }
            __syncthreads();
        }
    }

    const uint32_t thresh = s_thresh;
    for (int base = 0; base < complete; base += THREADS) {
        const int g = base + tid;
        bool gt = false, eq = false;
        if (g < complete && (thresh == 0u || __ldg(&row_cmax[g >> 6]) >= uint16_t(thresh))) {
            const uint32_t u = __ldg(&row_scores[g]);
            gt = (u > thresh);
            eq = (u == thresh);
        }
        const int tie_rem = s_tie_rem;
        bool keep = gt;
        int block_eq = 0;
        if (tie_rem > 0) {
            const uint32_t eq_bal = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) warp_eq_totals[warp] = __popc(eq_bal);
            __syncthreads();
            int eq_prefix = 0;
            for (int w = 0; w < WARPS; ++w) {
                if (w < warp) eq_prefix += warp_eq_totals[w];
                block_eq += warp_eq_totals[w];
            }
            if (eq && (eq_prefix + __popc(eq_bal & lane_mask)) < tie_rem)
                keep = true;
        }
        const uint32_t bal = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) warp_totals[warp] = __popc(bal);
        __syncthreads();
        int warp_prefix = 0, block_total = 0;
        for (int w = 0; w < WARPS; ++w) {
            if (w < warp) warp_prefix += warp_totals[w];
            block_total += warp_totals[w];
        }
        if (keep) {
            const int rank = s_out_blocks + warp_prefix + __popc(bal & lane_mask);
            if (rank < top) {
                const int out_idx = rank * pool;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j < pool) dst[out_idx + j] = g * pool + j;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_out_blocks += block_total;
            if (block_eq > 0)
                s_tie_rem = (tie_rem > block_eq) ? (tie_rem - block_eq) : 0;
        }
        __syncthreads();
    }
    for (int i = s_out_blocks * pool + tid; i < top * pool; i += THREADS)
        dst[i] = -1;
    if (tid < pool - 1) {
        const int c = tail_start + tid;
        dst[top * pool + tid] = (c < visible) ? c : -1;
    }
}

static int qsa_select_tile_rows(int groups, int rows) {
    // Fused scores_u16 (2B) + chunk_max_u16 (2B/64) ~= 2.03B per (group, row).
    // Keep scratch <= 98 MiB (zero extra VRAM vs previous 96 MiB cap at 1M) while keeping
    // tile >= 192 at 1M (> 170 SMs on 5090) and 512 at <= 200K (multiples of 32).
    const int64_t scores_stride = (int64_t(groups) + 7) & ~int64_t(7);
    const int64_t n_chunks      = (int64_t(groups) + 63) / 64;
    const int64_t row_bytes     = (scores_stride + n_chunks) * 2;
    const int64_t budget        = 98ll << 20;
    int tile = 512;
    if (row_bytes * tile > budget) tile = 256;
    if (row_bytes * tile > budget) tile = 192;
    while (tile > 32 && row_bytes * tile > budget) tile -= 32;
    return std::min(rows, tile);
}

// ---------------------------------------------------------------------------
// Fast 256-thread SMEM-cached exact top-K selector for complete <= 8192 (up to 32K ctx).
// Single coalesced uint4 DRAM read, 2-way privatized 1024-bin histogram, 32-bin sub-hist,
// and strictly ascending blocked prefix-sum emission with ZERO radix sort & ZERO 2nd DRAM read.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) qsa_select_cells_reg_f16_kernel(
        const uint16_t *__restrict__ scores_u16,
        int score_stride,
        const int *__restrict__ positions,
        int32_t *__restrict__ out_cells,
        int n_sel,
        int pool,
        int top,
        const int *__restrict__ active_rows = nullptr) {
    pdl_wait();
    if (active_rows && int(blockIdx.x) >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    __shared__ uint16_t s_scores[8192];
    __shared__ uint32_t s_hist[2][1024];
    __shared__ uint32_t s_scan[WARPS];
    __shared__ uint32_t s_sub_hist[32];
    __shared__ uint32_t s_b_hi;
    __shared__ uint32_t s_thresh;
    __shared__ int s_need;
    __shared__ int s_tie_rem;
    __shared__ int s_warp_pref[WARPS];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int visible = positions[row] + 1;
    const int complete = visible / pool;
    int32_t *dst = out_cells + size_t(row) * n_sel;

    if (complete <= top) {
        for (int i = tid; i < n_sel; i += THREADS)
            dst[i] = (i < visible) ? i : -1;
        return;
    }

    // Zero 2x1024 histogram (512 uint4 = 2 per thread)
    auto *h4 = reinterpret_cast<uint4 *>(&s_hist[0][0]);
    h4[tid] = make_uint4(0u, 0u, 0u, 0u);
    h4[tid + 256] = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 32) s_sub_hist[tid] = 0u;
    __syncthreads();

    const uint16_t *row_scores = scores_u16 + size_t(row) * score_stride;
    uint32_t *whist = s_hist[warp & 1];
    const int vec8_n = complete >> 3;
    const auto *row_v8 = reinterpret_cast<const uint4 *>(row_scores);
    auto *smem_v8 = reinterpret_cast<uint4 *>(s_scores);

    for (int i8 = tid; i8 < vec8_n; i8 += THREADS) {
        const uint4 v = __ldg(row_v8 + i8);
        smem_v8[i8] = v;
        atomicAdd(&whist[(v.x & 0xffffu) >> 5], 1u);
        atomicAdd(&whist[(v.x >> 16) >> 5], 1u);
        atomicAdd(&whist[(v.y & 0xffffu) >> 5], 1u);
        atomicAdd(&whist[(v.y >> 16) >> 5], 1u);
        atomicAdd(&whist[(v.z & 0xffffu) >> 5], 1u);
        atomicAdd(&whist[(v.z >> 16) >> 5], 1u);
        atomicAdd(&whist[(v.w & 0xffffu) >> 5], 1u);
        atomicAdd(&whist[(v.w >> 16) >> 5], 1u);
    }
    for (int g = (vec8_n << 3) + tid; g < complete; g += THREADS) {
        const uint16_t u = __ldg(row_scores + g);
        s_scores[g] = u;
        atomicAdd(&whist[uint32_t(u) >> 5], 1u);
    }
    __syncthreads();

    // O(1) parallel descending scan of 1024 coarse bins
    const int blk = 255 - tid;
    const uint32_t c3 = s_hist[0][blk * 4 + 3] + s_hist[1][blk * 4 + 3];
    const uint32_t c2 = s_hist[0][blk * 4 + 2] + s_hist[1][blk * 4 + 2];
    const uint32_t c1 = s_hist[0][blk * 4 + 1] + s_hist[1][blk * 4 + 1];
    const uint32_t c0 = s_hist[0][blk * 4 + 0] + s_hist[1][blk * 4 + 0];
    const uint32_t sum4 = c3 + c2 + c1 + c0;
    uint32_t wpref = sum4;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, wpref, off);
        if (lane >= off) wpref += n;
    }
    if (lane == 31) s_scan[warp] = wpref;
    __syncthreads();
    if (warp == 0) {
        uint32_t wp = (lane < WARPS) ? s_scan[lane] : 0u;
#pragma unroll
        for (int off = 1; off < WARPS; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wp, off);
            if (lane >= off) wp += n;
        }
        if (lane < WARPS) s_scan[lane] = wp;
    }
    __syncthreads();
    {
        const uint32_t wbase = (warp > 0) ? s_scan[warp - 1] : 0u;
        const uint32_t excl = wbase + wpref - sum4;
        const uint32_t incl = excl + sum4;
        const uint32_t need = uint32_t(top);
        if (excl < need && incl >= need) {
            uint32_t acc = excl;
            if (acc + c3 >= need) {
                s_b_hi = uint32_t(blk * 4 + 3); s_need = int(need - acc);
            } else if ((acc += c3) + c2 >= need) {
                s_b_hi = uint32_t(blk * 4 + 2); s_need = int(need - acc);
            } else if ((acc += c2) + c1 >= need) {
                s_b_hi = uint32_t(blk * 4 + 1); s_need = int(need - acc);
            } else {
                acc += c1;
                s_b_hi = uint32_t(blk * 4 + 0); s_need = int(need - acc);
            }
        }
    }
    __syncthreads();

    // 32-bin sub-histogram from SMEM (zero DRAM traffic)
    const uint32_t b_hi = s_b_hi;
    for (int g = tid; g < complete; g += THREADS) {
        const uint32_t u = s_scores[g];
        if ((u >> 5) == b_hi) atomicAdd(&s_sub_hist[u & 31u], 1u);
    }
    __syncthreads();

    if (tid < 32) {
        const int sub_b = 31 - tid;
        const int c = int(s_sub_hist[sub_b]);
        int pref = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, pref, off);
            if (tid >= off) pref += n;
        }
        const uint32_t hit = __ballot_sync(0xffffffffu, pref >= s_need);
        if (hit) {
            const int win_lane = __ffs(hit) - 1;
            if (tid == win_lane) {
                s_thresh = (b_hi << 5) | uint32_t(31 - win_lane);
                s_tie_rem = s_need - (pref - c);
            }
        }
    }
    __syncthreads();

    // Strictly ascending blocked pass: exact tie-breaking + zero radix sort
    const uint32_t thresh = s_thresh;
    const int tie_rem = s_tie_rem;
    const int B = (complete + THREADS - 1) >> 8;
    const int g0 = tid * B;
    const int g1 = min(complete, g0 + B);

    int gt_cnt = 0, eq_cnt = 0;
    for (int g = g0; g < g1; ++g) {
        const uint32_t u = s_scores[g];
        if (u > thresh) ++gt_cnt;
        else if (u == thresh) ++eq_cnt;
    }

    auto block_excl_scan = [&](int val) -> int {
        int wp = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wp, off);
            if (lane >= off) wp += n;
        }
        if (lane == 31) s_warp_pref[warp] = wp;
        __syncthreads();
        if (warp == 0) {
            int p = (lane < WARPS) ? s_warp_pref[lane] : 0;
#pragma unroll
            for (int off = 1; off < WARPS; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, p, off);
                if (lane >= off) p += n;
            }
            if (lane < WARPS) s_warp_pref[lane] = p;
        }
        __syncthreads();
        const int wbase = (warp > 0) ? s_warp_pref[warp - 1] : 0;
        return wbase + wp - val;
    };

    const int eq_base = block_excl_scan(eq_cnt);
    __syncthreads();
    const int take_eq = max(0, min(eq_cnt, tie_rem - eq_base));
    const int my_sel = gt_cnt + take_eq;
    int out_idx = block_excl_scan(my_sel);

    int local_eq = 0;
    for (int g = g0; g < g1; ++g) {
        const uint32_t u = s_scores[g];
        bool pick = (u > thresh);
        if (!pick && u == thresh) {
            pick = (local_eq < take_eq);
            ++local_eq;
        }
        if (pick) {
            const int p = out_idx * pool;
            const int base_cell = g * pool;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < pool) dst[p + m] = base_cell + m;
            }
            ++out_idx;
        }
    }

    // Tail cells [complete * pool .. visible - 1] + -1 padding
    const int tail_start = complete * pool;
    const int tail_len = visible - tail_start;
    const int base_out = top * pool;
    for (int j = tid; j < n_sel - base_out; j += THREADS)
        dst[base_out + j] = (j < tail_len) ? (tail_start + j) : -1;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Multi-CTA FP16 QSA Top-K Cell Selector (16 CTAs/row = 128 CTAs for 200K/1M!)
// Consumes the fused 10-bit histogram from qsa_indexer_relu_sum4_decode_kernel,
// splits chunk_max-pruned Pass 2 across 16 CTAs per decode row, then finishes
// exact deterministic top-K + ascending 512-int sort in a 256-thread CTA/row.
// ---------------------------------------------------------------------------
constexpr int kQsaMultiParts = 16;
constexpr int kQsaMultiMaxCand = 8192;

__device__ __forceinline__ void qsa_scan_hist1024_desc(
        const uint32_t *__restrict__ gh,
        int complete,
        int top,
        int tid,
        int lane,
        int warp,
        uint32_t *s_scan_warp,
        uint32_t &out_b_hi,
        int &out_need,
        uint32_t &out_bucket_cnt,
        uint32_t &out_zero_total) {
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, sum4 = 0u, wpref = 0u;
    int blk = 0;
    if (tid < 256) {
        blk = 255 - tid;
        const int b0 = blk * 4;
#pragma unroll
        for (int sh = 0; sh < kQsaHistShards; ++sh) {
            const uint4 v = *reinterpret_cast<const uint4 *>(gh + size_t(sh) * 1024 + b0);
            c0 += v.x; c1 += v.y; c2 += v.z; c3 += v.w;
        }
        sum4 = c0 + c1 + c2 + c3;
        wpref = sum4;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wpref, off);
            if (lane >= off) wpref += n;
        }
        if (lane == 31) s_scan_warp[warp] = wpref;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t wp = (lane < 8) ? s_scan_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wp, off);
            if (lane >= off) wp += n;
        }
        if (lane < 8) s_scan_warp[lane] = wp;
        if (lane == 7) s_scan_warp[8] = (uint32_t(complete) > wp) ? (uint32_t(complete) - wp) : 0u;
    }
    __syncthreads();
    out_zero_total = s_scan_warp[8];
    if (tid == 255) {
        c0 += out_zero_total;
        sum4 += out_zero_total;
        wpref += out_zero_total;
    }
    if (tid < 256) {
        const uint32_t wbase = (warp > 0) ? s_scan_warp[warp - 1] : 0u;
        const uint32_t excl  = wbase + wpref - sum4;
        const uint32_t incl  = excl + sum4;
        const uint32_t need  = uint32_t(top);
        if (excl < need && incl >= need) {
            uint32_t acc = excl;
            if (acc + c3 >= need) {
                s_scan_warp[9] = uint32_t(blk * 4 + 3); s_scan_warp[10] = need - acc; s_scan_warp[11] = c3;
            } else if ((acc += c3) + c2 >= need) {
                s_scan_warp[9] = uint32_t(blk * 4 + 2); s_scan_warp[10] = need - acc; s_scan_warp[11] = c2;
            } else if ((acc += c2) + c1 >= need) {
                s_scan_warp[9] = uint32_t(blk * 4 + 1); s_scan_warp[10] = need - acc; s_scan_warp[11] = c1;
            } else {
                acc += c1;
                s_scan_warp[9] = uint32_t(blk * 4 + 0); s_scan_warp[10] = need - acc; s_scan_warp[11] = c0;
            }
        }
    }
    __syncthreads();
    out_b_hi       = s_scan_warp[9];
    out_need       = int(s_scan_warp[10]);
    out_bucket_cnt = s_scan_warp[11];
}

__device__ __forceinline__ void qsa_write_group_cells(int32_t *__restrict__ dst, int slot, int g, int pool) {
    const int out_idx = slot * pool;
    if (pool == 4) {
        const int base = g * 4;
        dst[out_idx + 0] = base + 0;
        dst[out_idx + 1] = base + 1;
        dst[out_idx + 2] = base + 2;
        dst[out_idx + 3] = base + 3;
    } else {
        for (int m = 0; m < pool; ++m) dst[out_idx + m] = g * pool + m;
    }
}

// Single-launch fused multi-CTA QSA Top-K selector (16 CTAs/row):
//   Phase 1 (all 16 CTAs/row): scan 4-shard 10-bit histogram once, prune chunks via chunk_max_u16,
//     write strictly-above groups directly to out_cells, collect boundary-bin candidates + 5-bit sub-hist.
//   Phase 2 (last arriving CTA/row): zero histogram/counters, pick remaining groups from boundary bin
//     (exact tie-break via IntSort1/IntSort4 only when needed), skip redundant final output sort since
//     downstream sparse attention & dedup/LRU kernels are permutation-invariant over selected groups.
__global__ void __launch_bounds__(256, 4) qsa_select_multi_fused_f16_kernel(
        const uint16_t *__restrict__ scores_u16,
        int score_stride,
        const uint16_t *__restrict__ chunk_max_u16,
        int n_chunks,
        const int *__restrict__ positions,
        int32_t *__restrict__ out_cells,
        uint32_t *__restrict__ g_hist,
        uint32_t *__restrict__ g_sub_hist,
        uint32_t *__restrict__ g_cand_buf,
        uint32_t *__restrict__ g_counters,
        int n_sel,
        int pool,
        int top,
        const int *__restrict__ active_rows) {
    pdl_wait();
    const int part = int(blockIdx.x);
    const int row  = int(blockIdx.y);
    if (active_rows && row >= max(1, *active_rows)) {
        return;
    }

    const int tid  = int(threadIdx.x); // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t lane_mask = (1u << lane) - 1u;

    const int visible  = positions[row] + 1;
    const int complete = visible / pool;
    int32_t *dst       = out_cells + size_t(row) * n_sel;
    uint32_t *gh       = g_hist + size_t(row) * kQsaHistShards * 1024;
    uint32_t *gsh      = g_sub_hist + size_t(row) * 32;
    uint32_t *gcnt     = g_counters + size_t(row) * 4;

    if (complete <= top) {
        if (part == 0) {
#pragma unroll
            for (int sh = 0; sh < kQsaHistShards; ++sh)
                *reinterpret_cast<uint4 *>(gh + size_t(sh) * 1024 + tid * 4) = make_uint4(0u, 0u, 0u, 0u);
            if (tid < 32) gsh[tid] = 0u;
            if (tid < 4) gcnt[tid] = 0u;
            for (int i = tid; i < n_sel; i += 256)
                dst[i] = (i < visible) ? i : -1;
            __threadfence();
            pdl_launch_dependents();
        }
        return;
    }

    struct Smem {
        struct {
            uint32_t act_chunks[256];
        } u;
    };
    __shared__ alignas(16) Smem sm;
    __shared__ uint32_t s_scan[12];
    __shared__ uint32_t s_sub[32];
    __shared__ uint32_t s_act_cnt;
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_sel_cnt;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_eq_cnt;
    __shared__ uint32_t s_sub_thresh;
    __shared__ int s_sub_tie_rem;
    __shared__ int s_out_blocks;
    __shared__ int s_warp_tot[8];
    __shared__ int s_warp_eq[8];

    if (tid < 32) s_sub[tid] = 0u;
    if (tid < 12) s_scan[tid] = 0u;
    __syncthreads();

    uint32_t b_hi = 0u, bucket_cnt = 0u, zero_total = 0u;
    int need_rem = top;
    qsa_scan_hist1024_desc(gh, complete, top, tid, lane, warp,
                           s_scan, b_hi, need_rem, bucket_cnt, zero_total);

    const bool fast_part_ok = (b_hi > 0u && bucket_cnt <= uint32_t(kQsaMultiMaxCand) &&
                               top <= 1024 && complete < (1 << 24));
    const uint16_t *row_scores = scores_u16 + size_t(row) * score_stride;
    const uint16_t *row_cmax   = chunk_max_u16 + size_t(row) * n_chunks;
    uint32_t *row_cand         = g_cand_buf + size_t(row) * kQsaMultiMaxCand;
    const int complete_chunks  = (complete + 63) >> 6;
    const uint16_t min_u       = uint16_t(b_hi << 5);

    if (fast_part_ok) {
        const int c_per = (complete_chunks + kQsaMultiParts - 1) / kQsaMultiParts;
        const int c_beg = part * c_per;
        const int c_end = min(complete_chunks, c_beg + c_per);
        uint32_t *cnt_sel  = gcnt + 0;
        uint32_t *cnt_cand = gcnt + 1;

        for (int cb = c_beg; cb < c_end; cb += 256) {
            if (tid == 0) s_act_cnt = 0u;
            __syncthreads();
            const int c = cb + tid;
            const bool active = (c < c_end) && (__ldg(&row_cmax[c]) >= min_u);
            const uint32_t bal = __ballot_sync(0xffffffffu, active);
            uint32_t base_idx = 0u;
            if (lane == 0 && bal)
                base_idx = atomicAdd(&s_act_cnt, uint32_t(__popc(bal)));
            base_idx = __shfl_sync(0xffffffffu, base_idx, 0);
            if (active)
                sm.u.act_chunks[base_idx + uint32_t(__popc(bal & lane_mask))] = uint32_t(c);
            __syncthreads();

            const int n_act = int(s_act_cnt);
            if (n_act == 0) continue;
            const int total_v8 = n_act * 8;
            const int total_v8_pad = (total_v8 + 255) & ~255;
            for (int k = tid; k < total_v8_pad; k += 256) {
                const bool valid_k = (k < total_v8);
                const int ch = valid_k ? int(sm.u.act_chunks[k >> 3]) : 0;
                const int g0 = valid_k ? ((ch << 6) + ((k & 7) << 3)) : complete;
                const uint4 v = (g0 < complete) ? __ldg(reinterpret_cast<const uint4 *>(row_scores + g0))
                                                : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
                uint32_t gt_mask = 0u, eq_mask = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int g = g0 + j;
                    if (valid_k && g < complete) {
                        const uint32_t bin = uint32_t(vu[j]) >> 5;
                        if (bin > b_hi) gt_mask |= (1u << j);
                        else if (bin == b_hi) eq_mask |= (1u << j);
                    }
                }
                int n_gt = __popc(gt_mask);
                int p_gt = n_gt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int x = __shfl_up_sync(0xffffffffu, p_gt, off);
                    if (lane >= off) p_gt += x;
                }
                const int tot_gt = __shfl_sync(0xffffffffu, p_gt, 31);
                if (tot_gt > 0) {
                    uint32_t base_gt = 0u;
                    if (lane == 0) base_gt = atomicAdd(cnt_sel, uint32_t(tot_gt));
                    base_gt = __shfl_sync(0xffffffffu, base_gt, 0) + uint32_t(p_gt - n_gt);
                    for (uint32_t m = gt_mask; m; m &= (m - 1u)) {
                        const int j = __ffs(m) - 1;
                        if (base_gt < uint32_t(top)) qsa_write_group_cells(dst, int(base_gt), g0 + j, pool);
                        ++base_gt;
                    }
                }
                int n_eq = __popc(eq_mask);
                int p_eq = n_eq;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int x = __shfl_up_sync(0xffffffffu, p_eq, off);
                    if (lane >= off) p_eq += x;
                }
                const int tot_eq = __shfl_sync(0xffffffffu, p_eq, 31);
                if (tot_eq > 0) {
                    uint32_t base_eq = 0u;
                    if (lane == 0) base_eq = atomicAdd(cnt_cand, uint32_t(tot_eq));
                    base_eq = __shfl_sync(0xffffffffu, base_eq, 0) + uint32_t(p_eq - n_eq);
                    for (uint32_t m = eq_mask; m; m &= (m - 1u)) {
                        const int j = __ffs(m) - 1;
                        const uint32_t sub = uint32_t(vu[j]) & 31u;
                        atomicAdd(&s_sub[sub], 1u);
                        if (base_eq < uint32_t(kQsaMultiMaxCand))
                            row_cand[base_eq] = (sub << 24) | uint32_t(g0 + j);
                        ++base_eq;
                    }
                }
            }
            __syncthreads();
        }

        if (tid < 32 && s_sub[tid] > 0u)
            atomicAdd(gsh + tid, s_sub[tid]);
    }

    // Flush all per-thread global writes before announcing CTA arrival.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_is_last = (atomicAdd(&gcnt[2], 1u) == uint32_t(kQsaMultiParts - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last arriving CTA for this row: all 16 parts finished reading gh and writing dst/row_cand/gsh/gcnt.
#pragma unroll
    for (int sh = 0; sh < kQsaHistShards; ++sh)
        *reinterpret_cast<uint4 *>(gh + size_t(sh) * 1024 + tid * 4) = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 32) {
        s_sub[tid] = __ldcg(gsh + tid);
        gsh[tid] = 0u;
    }
    if (tid == 0) {
        s_sel_cnt       = __ldcg(gcnt + 0);
        s_cand_cnt      = __ldcg(gcnt + 1);
        gcnt[0] = 0u; gcnt[1] = 0u; gcnt[2] = 0u; gcnt[3] = 0u;
        s_eq_cnt        = 0u;
        s_sub_thresh    = 0u;
        s_sub_tie_rem   = 0;
        s_out_blocks    = 0;
    }
    __syncthreads();

    const int tail_start = complete * pool;
    const int cand_cnt   = int(s_cand_cnt);
    const bool fast_ok   = fast_part_ok && (cand_cnt <= kQsaMultiMaxCand);

    if (fast_ok) {
        if (tid < 32) {
            const int sub_b = 31 - tid;
            const int c = int(s_sub[sub_b]);
            int pref = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, pref, off);
                if (tid >= off) pref += n;
            }
            const uint32_t hit = __ballot_sync(0xffffffffu, pref >= need_rem);
            if (hit) {
                const int wl = __ffs(hit) - 1;
                if (tid == wl) {
                    s_sub_thresh    = uint32_t(31 - wl);
                    s_sub_tie_rem   = need_rem - (pref - c);
                }
            }
        }
        __syncthreads();

        {
            const uint32_t sub_thresh = s_sub_thresh;
            const uint32_t tie_lim    = uint32_t(max(0, s_sub_tie_rem));
            const int cand_pad = (cand_cnt + 255) & ~255;
            for (int i = tid; i < cand_pad; i += 256) {
                const bool ok         = (i < cand_cnt);
                const uint32_t packed = ok ? __ldcg(row_cand + i) : 0u;
                const uint32_t sub    = packed >> 24;
                const int g           = int(packed & 0x00ffffffu);
                bool take             = ok && (sub > sub_thresh);
                const bool is_tie     = ok && (sub == sub_thresh);
                const uint32_t b_eq   = __ballot_sync(0xffffffffu, is_tie);
                if (b_eq) {
                    uint32_t tbase = 0u;
                    if (lane == 0) tbase = atomicAdd(&s_eq_cnt, uint32_t(__popc(b_eq)));
                    tbase = __shfl_sync(0xffffffffu, tbase, 0);
                    if (is_tie && (tbase + uint32_t(__popc(b_eq & lane_mask)) < tie_lim))
                        take = true;
                }
                const uint32_t b_sel = __ballot_sync(0xffffffffu, take);
                if (b_sel) {
                    uint32_t base = 0u;
                    if (lane == 0) base = atomicAdd(&s_sel_cnt, uint32_t(__popc(b_sel)));
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take) {
                        const uint32_t idx = base + uint32_t(__popc(b_sel & lane_mask));
                        if (idx < uint32_t(top)) qsa_write_group_cells(dst, int(idx), g, pool);
                    }
                }
            }
            __syncthreads();

            const int total_sel = min(top, int(s_sel_cnt));
            for (int i = total_sel * pool + tid; i < top * pool; i += 256) dst[i] = -1;
            if (tid < pool - 1) {
                const int c = tail_start + tid;
                dst[top * pool + tid] = (c < visible) ? c : -1;
            }
            __threadfence();
            pdl_launch_dependents();
            return;
        }
    }

    // Rare exact fallback (b_hi == 0, large tie bucket > 8192, or sub_tie_total > 1024).
    uint32_t thresh = 0u;
    int tie_rem = need_rem;
    if (b_hi == 0u && zero_total == bucket_cnt) {
        thresh = 0u;
        tie_rem = need_rem;
    } else {
        if (tid < 32) s_sub[tid] = 0u;
        __syncthreads();
        for (int cb = 0; cb < complete_chunks; cb += 256) {
            if (tid == 0) s_act_cnt = 0u;
            __syncthreads();
            const int c = cb + tid;
            const bool act = (c < complete_chunks) && (b_hi == 0u || __ldg(&row_cmax[c]) >= min_u);
            const uint32_t bal = __ballot_sync(0xffffffffu, act);
            uint32_t bidx = 0u;
            if (lane == 0 && bal) bidx = atomicAdd(&s_act_cnt, uint32_t(__popc(bal)));
            bidx = __shfl_sync(0xffffffffu, bidx, 0);
            if (act) sm.u.act_chunks[bidx + uint32_t(__popc(bal & lane_mask))] = uint32_t(c);
            __syncthreads();
            const int n_act = int(s_act_cnt);
            for (int k = tid; k < n_act * 8; k += 256) {
                const int ch = int(sm.u.act_chunks[k >> 3]);
                const int g0 = (ch << 6) + ((k & 7) << 3);
                if (g0 >= complete) continue;
                const uint4 v = __ldg(reinterpret_cast<const uint4 *>(row_scores + g0));
                const uint16_t *vu = reinterpret_cast<const uint16_t *>(&v);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (g0 + j < complete && (uint32_t(vu[j]) >> 5) == b_hi)
                        atomicAdd(&s_sub[vu[j] & 31u], 1u);
            }
            __syncthreads();
        }
        if (tid < 32) {
            const int sub_b = 31 - tid;
            const int c = int(s_sub[sub_b]);
            int pref = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, pref, off);
                if (tid >= off) pref += n;
            }
            const uint32_t hit = __ballot_sync(0xffffffffu, pref >= need_rem);
            if (hit) {
                const int wl = __ffs(hit) - 1;
                if (tid == wl) {
                    s_sub_thresh  = (b_hi << 5) | uint32_t(31 - wl);
                    s_sub_tie_rem = need_rem - (pref - c);
                }
            }
        }
        __syncthreads();
        thresh  = s_sub_thresh;
        tie_rem = s_sub_tie_rem;
    }

    int rem_ties = tie_rem;
    for (int base = 0; base < complete && s_out_blocks < top; base += 256) {
        const int g = base + tid;
        const uint32_t u = (g < complete) ? uint32_t(__ldg(&row_scores[g])) : 0u;
        const bool gt = (g < complete) && (u > thresh);
        const bool eq = (g < complete) && (u == thresh);
        const uint32_t b_eq = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) s_warp_eq[warp] = __popc(b_eq);
        __syncthreads();
        int eq_pref = 0, eq_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_pref += s_warp_eq[w];
            eq_tot += s_warp_eq[w];
        }
        const bool keep = gt || (eq && (eq_pref + __popc(b_eq & lane_mask) < rem_ties));
        const uint32_t b_kp = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) s_warp_tot[warp] = __popc(b_kp);
        __syncthreads();
        int wp = 0, bt = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) wp += s_warp_tot[w];
            bt += s_warp_tot[w];
        }
        if (keep) {
            const int rank = s_out_blocks + wp + __popc(b_kp & lane_mask);
            if (rank < top) qsa_write_group_cells(dst, rank, g, pool);
        }
        __syncthreads();
        if (tid == 0) s_out_blocks += bt;
        rem_ties = max(0, rem_ties - eq_tot);
        __syncthreads();
    }
    for (int i = s_out_blocks * pool + tid; i < top * pool; i += 256) dst[i] = -1;
    if (tid < pool - 1) {
        const int c = tail_start + tid;
        dst[top * pool + tid] = (c < visible) ? c : -1;
    }
    __threadfence();
    pdl_launch_dependents();
}

// 2-Stream Concurrent QSA Decode Indexer Context & Fused Kernels
// ---------------------------------------------------------------------------
struct QsaHiCtx {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
    float *k_raw = nullptr;   // [8, 128]
    float *q_raw = nullptr;   // [8, 512]
    uint32_t *hist = nullptr;     // [8, 1024] persistent zeroed 10-bit histogram
    uint32_t *sub_hist = nullptr; // [8, 32]   persistent zeroed 5-bit sub-histogram
    uint32_t *cand_buf = nullptr; // [8, 8192] boundary-bin candidates
    uint32_t *counters = nullptr; // [8, 4]    persistent zeroed atomic counters
    bool inited = false;
};

static QsaHiCtx &qsa_hi_ctx() {
    static QsaHiCtx ctx[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    auto &c = ctx[dev];
    if (!c.inited) {
        int lo = 0, hi = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&lo, &hi), "qsa_hi prio");
        if (lo != hi)
            check_cuda(cudaStreamCreateWithPriority(&c.stream, cudaStreamNonBlocking, hi), "qsa_hi stream");
        else
            check_cuda(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking), "qsa_hi stream");
        check_cuda(cudaEventCreateWithFlags(&c.ready, cudaEventDisableTiming), "qsa_hi ready");
        check_cuda(cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming), "qsa_hi done");
        check_cuda(cudaMalloc(&c.k_raw, 4 * (8 * 128 + 8 * 512) * sizeof(float)), "qsa_hi scratch");
        c.q_raw = c.k_raw + 4 * 8 * 128;
        check_cuda(cudaMalloc(&c.hist, 8 * kQsaHistShards * 1024 * sizeof(uint32_t)), "qsa_hi hist");
        check_cuda(cudaMemset(c.hist, 0, 8 * kQsaHistShards * 1024 * sizeof(uint32_t)), "qsa_hi hist zero");
        check_cuda(cudaMalloc(&c.sub_hist, 8 * 32 * sizeof(uint32_t)), "qsa_hi sub_hist");
        check_cuda(cudaMemset(c.sub_hist, 0, 8 * 32 * sizeof(uint32_t)), "qsa_hi sub_hist zero");
        check_cuda(cudaMalloc(&c.cand_buf, 8 * kQsaMultiMaxCand * sizeof(uint32_t)), "qsa_hi cand_buf");
        check_cuda(cudaMalloc(&c.counters, 8 * 4 * sizeof(uint32_t)), "qsa_hi counters");
        check_cuda(cudaMemset(c.counters, 0, 8 * 4 * sizeof(uint32_t)), "qsa_hi counters zero");
        c.inited = true;
    }
    return c;
}

// Tensor Core BF16 fused indexer.k_proj (128 rows) + indexer.q_proj (512 rows) reading FP32 x directly.
// 40 CTAs (16 rows/CTA) x 8 warps (256 threads, 8-way K-split) -> ~4 us instead of 20.8 us!
__global__ void __launch_bounds__(128, 4) qsa_indexer_bf16_kq_tc_kernel(
        const float *__restrict__ x_f32,
        const __nv_bfloat16 *__restrict__ w_ik,
        const __nv_bfloat16 *__restrict__ w_iq,
        float *__restrict__ k_raw,
        float *__restrict__ q_raw,
        int M, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // SplitK=4 across blockIdx.y (0..3) -> 40*4 = 160 CTAs saturating 170 SMs in 1 wave!
    // Double-buffered 16B coalesced cp.async weight staging (8 contiguous threads = 128B cacheline/row)
    // + pre-PDL weight preload + ldmatrix.x4 -> ~3 us instead of 13 us!
    const int split = int(blockIdx.y); // 0..3
    const int k_sub = K >> 2;
    const int k_off = split * k_sub;
    extern __shared__ __nv_bfloat16 s_x[];          // [8][k_sub] BF16 (8 KB for K=2048, 10 KB for K=2560)
    __shared__ alignas(16) __nv_bfloat16 s_w[2][16][72]; // 4,608 B double-buffered weight tile (bank-conflict-free)
    __shared__ float s_part[4][16][8];              // [warp4][row16][tok8] = 2 KB

    const int tid  = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;         // 0..31
    const int gid  = lane >> 2;        // 0..7
    const int t4   = lane & 3;         // 0..3

    const int row0 = int(blockIdx.x) * 16; // 0, 16, ..., 624
    const bool is_k = (row0 < 128);
    const int local_row0 = is_k ? row0 : (row0 - 128);
    const __nv_bfloat16 *w_base = (is_k ? w_ik : w_iq) + size_t(local_row0) * K + k_off;

    const int wr = tid >> 3;   // 0..15
    const int wc8 = tid & 7;   // 0..7 (8 BF16 = 16 B)
    auto stage_w = [&](int st, int kt) {
        const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[st][wr][wc8 * 8]));
        const void *src = static_cast<const void *>(w_base + size_t(wr) * K + kt + wc8 * 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(src) : "memory");
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Preload tile 0 weights BEFORE pdl_wait() so DRAM latency hides behind upstream hc_fused epilogue!
    stage_w(0, 0);
    pdl_wait();

    const int k_sub4 = k_sub >> 2;
    const int K4 = K >> 2;
    const float4 *x_src4 = reinterpret_cast<const float4 *>(x_f32);
    uint2 *sx_u2 = reinterpret_cast<uint2 *>(s_x);
    const int total_u2 = 8 * k_sub4;
    for (int i = tid; i < total_u2; i += 128) {
        const int t = i / k_sub4;
        const int c4 = i - t * k_sub4;
        if (t < M) {
            const float4 v = __ldg(x_src4 + size_t(t) * K4 + (k_off >> 2) + c4);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
            sx_u2[i] = make_uint2(*reinterpret_cast<const uint32_t *>(&b0),
                                  *reinterpret_cast<const uint32_t *>(&b1));
        } else {
            sx_u2[i] = make_uint2(0u, 0u);
        }
    }

    const uint32_t *x_t = reinterpret_cast<const uint32_t *>(s_x + size_t(gid) * k_sub);
    const int a_row = lane & 15;
    const int a_col = (warp << 4) + ((lane >> 4) << 3);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int n_tiles = k_sub >> 6; // k_sub / 64 (8 for K=2048, 10 for K=2560)
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1;
        const int nxt = cur ^ 1;
        if (ti + 1 < n_tiles) {
            stage_w(nxt, (ti + 1) << 6);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        uint32_t a0, a1, a2, a3;
        const uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[cur][a_row][a_col]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr_a));
        const int ko = (((ti << 6) + (warp << 4)) >> 1) + t4;
        const uint32_t b0 = x_t[ko];
        const uint32_t b1 = x_t[ko + 4];
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        __syncthreads();
    }

    s_part[warp][gid][2 * t4 + 0]     = d0;
    s_part[warp][gid][2 * t4 + 1]     = d1;
    s_part[warp][gid + 8][2 * t4 + 0] = d2;
    s_part[warp][gid + 8][2 * t4 + 1] = d3;
    __syncthreads();

    pdl_launch_dependents();
    const int r = tid >> 3; // 0..15
    const int t = tid & 7;  // 0..7
    if (t < M) {
        const float sum = s_part[0][r][t] + s_part[1][r][t] + s_part[2][r][t] + s_part[3][r][t];
        if (is_k) k_raw[size_t(split) * (8 * 128) + size_t(t) * 128 + (local_row0 + r)] = sum;
        else      q_raw[size_t(split) * (8 * 512) + size_t(t) * 512 + (local_row0 + r)] = sum;
    }
#else
    (void)x_f32; (void)w_ik; (void)w_iq; (void)k_raw; (void)q_raw; (void)M; (void)K;
#endif
}

// Fused BF16 indexer.k_proj (128 rows) + indexer.q_proj (512 rows) reading FP32 x directly.
template <int Tokens>
__global__ void __launch_bounds__(64, 6) qsa_indexer_bf16_kq_f32in_kernel(
        const float *__restrict__ x_f32,
        const __nv_bfloat16 *__restrict__ w_ik,
        const __nv_bfloat16 *__restrict__ w_iq,
        float *__restrict__ k_raw,
        float *__restrict__ q_raw,
        int M, int K) {
    pdl_wait();
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = int(blockIdx.x) * 2 + warp; // 0..639
    if (row >= 640) {
        pdl_launch_dependents();
        return;
    }

    const bool is_k = (row < 128);
    const int local_row = is_k ? row : (row - 128);
    const uint4 *w_row4 = reinterpret_cast<const uint4 *>((is_k ? w_ik : w_iq) + size_t(local_row) * K);
    const float4 *x_base4 = reinterpret_cast<const float4 *>(x_f32);
    const int K8 = K >> 3;
    const int K4 = K >> 2;

    float sum[Tokens] = {};
    for (int i = lane; i < K8; i += 32) {
        const uint4 w4 = __ldg(w_row4 + i);
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.x));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.y));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.z));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.w));
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= M) break;
            const float4 x0 = __ldg(x_base4 + size_t(t) * K4 + (i << 1));
            const float4 x1 = __ldg(x_base4 + size_t(t) * K4 + (i << 1) + 1);
            sum[t] = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y, fmaf(wf1.x, x0.z, fmaf(wf1.y, x0.w, sum[t]))));
            sum[t] = fmaf(wf2.x, x1.x, fmaf(wf2.y, x1.y, fmaf(wf3.x, x1.z, fmaf(wf3.y, x1.w, sum[t]))));
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (t >= M) break;
        float v = sum[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            if (is_k) k_raw[size_t(t) * 128 + local_row] = v;
            else q_raw[size_t(t) * 512 + local_row] = v;
        }
    }
    pdl_launch_dependents();
}

// Fused raw_ring write + indexer.q RMSNorm + NeoX RoPE + FP16 conversion (1 launch instead of 3).
__global__ void qsa_dec_idx_write_and_qnorm_f16_kernel(
        const float *__restrict__ k_raw,
        __half *__restrict__ raw_ring,
        int ring_cap,
        const float *__restrict__ q_raw,
        const float *__restrict__ q_norm,
        __half *__restrict__ q_f16,
        const int *__restrict__ positions,
        int n_tokens,
        int rot_dims,
        float eps,
        float theta_scale,
        int n_splits = 1,
        float *__restrict__ tree_k_dst = nullptr) {
    pdl_wait();
    const int bid = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..127
    if (bid < n_tokens) {
        int slot = positions[bid] % ring_cap;
        if (slot < 0) slot += ring_cap;
        float kv = k_raw[size_t(bid) * 128 + tid];
        if (n_splits == 4) {
            kv += k_raw[(8 * 128) + size_t(bid) * 128 + tid]
                + k_raw[(16 * 128) + size_t(bid) * 128 + tid]
                + k_raw[(24 * 128) + size_t(bid) * 128 + tid];
        }
        if (tree_k_dst) tree_k_dst[size_t(bid) * 128 + tid] = kv;
        else raw_ring[size_t(slot) * 128 + tid] = __float2half(kv);
        pdl_launch_dependents();
        return;
    }
    const int qidx = bid - n_tokens;
    const int row = qidx >> 2;
    float v = q_raw[size_t(qidx) * 128 + tid];
    if (n_splits == 4) {
        v += q_raw[(8 * 512) + size_t(qidx) * 128 + tid]
           + q_raw[(16 * 512) + size_t(qidx) * 128 + tid]
           + q_raw[(24 * 512) + size_t(qidx) * 128 + tid];
    }

    __shared__ float warp_sums[4];
    __shared__ float normed[128];
    float sq = warp_reduce_sum<32>(v * v);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) warp_sums[0] = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    __syncthreads();

    const float inv_rms = rsqrtf(warp_sums[0] * (1.0f / 128.0f) + eps);
    normed[tid] = v * inv_rms * q_norm[tid];
    __syncthreads();

    __half *dst = q_f16 + size_t(qidx) * 128;
    const int half_rot = rot_dims >> 1;
    if (tid < half_rot) {
        const float theta = float(positions[row]) * powf(theta_scale, float(tid));
        float sn, cs;
        __sincosf(theta, &sn, &cs);
        const float x0 = normed[tid];
        const float x1 = normed[tid + half_rot];
        dst[tid] = __float2half(x0 * cs - x1 * sn);
        dst[tid + half_rot] = __float2half(x0 * sn + x1 * cs);
    } else if (tid >= rot_dims) {
        dst[tid] = __float2half(normed[tid]);
    }
    pdl_launch_dependents();
}


// In-place boundary-group score patch for CUDA DFlash2 Tree (<= 2 boundary groups per row -> ~1.5 us!).
__global__ void qsa_tree_branch_scores_u16_kernel(
        const __half *__restrict__ raw_ring,
        const float *__restrict__ tree_k_dst,
        const float *__restrict__ w_ik_n,
        const __half *__restrict__ q_f16,
        const int *__restrict__ positions,
        const DFlashTreeRow *__restrict__ tree,
        uint16_t *__restrict__ scores_u16,
        uint16_t *__restrict__ chunk_max_u16,
        uint32_t *__restrict__ g_hist,
        int ring_cap,
        int scores_stride,
        int n_chunks,
        int heads,
        int rot_dims,
        float eps,
        float theta_scale) {
    pdl_wait();
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x); // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos0 = positions[0];
    const int first = pos0 / 4;
    const int end   = (positions[row] + 1) / 4;
    if (first >= end) {
        pdl_launch_dependents();
        return;
    }

    __shared__ float s_partial[4];
    __shared__ float s_normed[128];
    const uint32_t anc_bits = tree[row].ancestors;

    for (int g = first; g < end; ++g) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4 * g + j;
            if (p < pos0) {
                int slot = p % ring_cap;
                if (slot < 0) slot += ring_cap;
                sum += __half2float(raw_ring[size_t(slot) * 128 + tid]);
            } else {
                uint32_t bits = anc_bits;
                for (int k = pos0; k < p; ++k) bits &= bits - 1u;
                const int src = __ffs(bits) - 1;
                sum += __half2float(__float2half_rn(tree_k_dst[size_t(src) * 128 + tid]));
            }
        }
        const float mean = sum * 0.25f;
        const float sq = warp_reduce_sum<32>(mean * mean);
        if (lane == 0) s_partial[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((s_partial[0] + s_partial[1] + s_partial[2] + s_partial[3]) * (1.0f / 128.0f) + eps);
        s_normed[tid] = mean * inv * w_ik_n[tid];
        __syncthreads();

        float val = s_normed[tid];
        if (tid < rot_dims) {
            const int half_rot = rot_dims >> 1;
            const int j = (tid < half_rot) ? tid : (tid - half_rot);
            const float angle = float(g * 4) * powf(theta_scale, float(j));
            float sn, cs;
            __sincosf(angle, &sn, &cs);
            val = (tid < half_rot) ? (val * cs - s_normed[j + half_rot] * sn)
                                   : (s_normed[j] * sn + val * cs);
        }
        val = __half2float(__float2half_rn(val));
        float total = 0.0f;
        __syncthreads();
        for (int h = 0; h < heads; ++h) {
            const float qv = __half2float(q_f16[(size_t(row) * heads + h) * 128 + tid]);
            const float dot = warp_reduce_sum<32>(val * qv);
            if (lane == 0) s_partial[warp] = dot;
            __syncthreads();
            if (tid == 0) {
                const float hdot = s_partial[0] + s_partial[1] + s_partial[2] + s_partial[3];
                if (hdot > 0.0f) total += hdot;
            }
            __syncthreads();
        }
        if (tid == 0) {
            const uint16_t u_new = __half_as_ushort(__float2half_rn(fminf(total, 65504.0f)));
            scores_u16[size_t(row) * scores_stride + g] = u_new;
            const int cid = g >> 6;
            uint16_t &cm = chunk_max_u16[size_t(row) * n_chunks + cid];
            if (u_new > cm) cm = u_new;
            if (g_hist != nullptr && u_new > 0u) {
                atomicAdd(g_hist + (size_t(row) * kQsaHistShards) * 1024 + uint32_t(u_new >> 5), 1u);
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void qsa_tree_cells_inplace_kernel(
        int *__restrict__ sel,
        const int *__restrict__ positions,
        const DFlashTreeRow *__restrict__ tree,
        int n_sel,
        int rows) {
    pdl_wait();
    const int x = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int y = int(blockIdx.y);
    if (x >= n_sel || y >= rows) {
        pdl_launch_dependents();
        return;
    }
    int cell = sel[size_t(y) * n_sel + x];
    const int start = positions[0];
    if (cell >= start) {
        const int depth = cell - start;
        cell = -1;
        uint32_t bits = tree[y].ancestors;
        while (bits) {
            const int row = __ffs(bits) - 1;
            bits &= bits - 1u;
            if (int(tree[row].depth) == depth) {
                cell = start + row;
                break;
            }
        }
        sel[size_t(y) * n_sel + x] = cell;
    }
    pdl_launch_dependents();
}

void launch_qsa_index_select_hi(ggml_tensor *out, cudaStream_t stream, void *user_data) {
    auto &hi = qsa_hi_ctx();
    const auto *x_f32    = out->src[0];
    const auto *w_ik     = out->src[1];
    const auto *w_ik_n   = out->src[2];
    const auto *w_iq     = out->src[3];
    const auto *w_iq_n   = out->src[4];
    auto       *raw_ring = out->src[5];
    auto       *pooled   = out->src[6];
    const auto *pos      = out->src[7];

    const int p4       = out->op_params[4];
    const int heads    = p4 & 0xff;
    const int pool     = (p4 >> 8) & 0x7f;
    const bool is_tree = ((p4 >> 15) & 1) != 0;
    const int top      = (p4 >> 16) & 0xffff;
    const int p5       = out->op_params[5];
    const int rows     = p5 & 0xffff;
    const int rot_dims = (p5 >> 16) & 0xffff;
    const int groups   = out->op_params[6];
    float eps = 1e-6f, theta_scale = 1.0f;
    std::memcpy(&eps, out->op_params + 7, sizeof(float));
    std::memcpy(&theta_scale, out->op_params + 14, sizeof(float));

    const int K        = int(x_f32->ne[0]);
    const int ring_cap = int(raw_ring->ne[1]);
    const int n_sel    = top * pool + (pool - 1);
    const int scores_stride = (groups + 7) & ~7;
    const int n_chunks      = (groups + 63) / 64;

    auto *out_i32 = static_cast<int32_t *>(out->data);
    size_t off_f32 = align16_floats(size_t(n_sel) * rows);
    auto *q_f16 = reinterpret_cast<__half *>(out_i32 + off_f32);
    off_f32 += align16_floats((size_t(128) * heads * rows + 1) / 2);
    auto *scores_u16 = reinterpret_cast<uint16_t *>(out_i32 + off_f32);
    off_f32 += align16_floats((size_t(scores_stride) * rows + 1) / 2);
    auto *chunk_max_u16 = reinterpret_cast<uint16_t *>(out_i32 + off_f32);

    check_cuda(cudaEventRecord(hi.ready, stream), "qsa_hi ready record");
    check_cuda(cudaStreamWaitEvent(hi.stream, hi.ready, 0), "qsa_hi ready wait");

    const auto *xf = static_cast<const float *>(x_f32->data);
    const auto *wik_ptr = static_cast<const __nv_bfloat16 *>(w_ik->data);
    const auto *wiq_ptr = static_cast<const __nv_bfloat16 *>(w_iq->data);
    int kq_splits = 1;
    if (rows >= 2 && rows <= 8 && (K & 255) == 0 && size_t(8) * size_t(K >> 2) * sizeof(__nv_bfloat16) <= 40 * 1024) {
        kq_splits = 4;
        launch_pdl(qsa_indexer_bf16_kq_tc_kernel, dim3(40, 4), dim3(128),
                   size_t(8) * size_t(K >> 2) * sizeof(__nv_bfloat16), hi.stream,
                   xf, wik_ptr, wiq_ptr, hi.k_raw, hi.q_raw, rows, K);
    } else if (rows == 1) {
        launch_pdl(qsa_indexer_bf16_kq_f32in_kernel<1>, dim3(320), dim3(64), 0, hi.stream, xf, wik_ptr, wiq_ptr, hi.k_raw, hi.q_raw, rows, K);
    } else if (rows <= 2) {
        launch_pdl(qsa_indexer_bf16_kq_f32in_kernel<2>, dim3(320), dim3(64), 0, hi.stream, xf, wik_ptr, wiq_ptr, hi.k_raw, hi.q_raw, rows, K);
    } else if (rows <= 4) {
        launch_pdl(qsa_indexer_bf16_kq_f32in_kernel<4>, dim3(320), dim3(64), 0, hi.stream, xf, wik_ptr, wiq_ptr, hi.k_raw, hi.q_raw, rows, K);
    } else {
        launch_pdl(qsa_indexer_bf16_kq_f32in_kernel<8>, dim3(320), dim3(64), 0, hi.stream, xf, wik_ptr, wiq_ptr, hi.k_raw, hi.q_raw, rows, K);
    }

    const auto *pos_ptr = static_cast<const int *>(pos->data);
    const DFlashTreeRow *tree_ptr = (is_tree && out->src[8]) ? static_cast<const DFlashTreeRow *>(out->src[8]->data) : nullptr;
    float *tree_k_ptr = (is_tree && user_data) ? static_cast<float *>(static_cast<ggml_tensor *>(user_data)->data) : nullptr;
    const int *act_ptr = (!is_tree && out->src[8]) ? static_cast<const int *>(out->src[8]->data) : nullptr;

    launch_pdl(qsa_dec_idx_write_and_qnorm_f16_kernel, dim3(rows * 5), dim3(128), 0, hi.stream,
        hi.k_raw, static_cast<__half *>(raw_ring->data), ring_cap,
        hi.q_raw, static_cast<const float *>(w_iq_n->data), q_f16,
        pos_ptr, rows, rot_dims, eps, theta_scale, kq_splits, tree_k_ptr);

    const bool pooled_fp8 = (pooled->type == GGML_TYPE_I8);
    const int max_new_blocks = (rows + 3) / 4;
    if (!is_tree && max_new_blocks > 0) {
        if (pooled_fp8) {
            launch_pdl(qsa_pool_norm_rope_kernel<true>, dim3(max_new_blocks), dim3(128), 0, hi.stream,
                static_cast<const __half *>(raw_ring->data),
                pooled->data,
                static_cast<const float *>(w_ik_n->data),
                pos_ptr, rows, ring_cap, int(pooled->ne[1]), rot_dims, eps, theta_scale);
        } else {
            launch_pdl(qsa_pool_norm_rope_kernel<false>, dim3(max_new_blocks), dim3(128), 0, hi.stream,
                static_cast<const __half *>(raw_ring->data),
                pooled->data,
                static_cast<const float *>(w_ik_n->data),
                pos_ptr, rows, ring_cap, int(pooled->ne[1]), rot_dims, eps, theta_scale);
        }
    }

    const bool use_reg = (groups <= 8192 && top <= 1024);
    uint32_t *hist_ptr = (!use_reg && rows <= 8 && top <= 1024) ? hi.hist : nullptr;
    const int cpc = (n_chunks > 170) ? std::max(1, (n_chunks + 339) / 340) : 1;
    if (pooled_fp8) {
        launch_pdl(qsa_indexer_relu_sum4_decode_e4m3_kernel<false>, dim3((n_chunks + cpc - 1) / cpc), dim3(128), 0, hi.stream,
            static_cast<const uint8_t *>(pooled->data), static_cast<const void *>(q_f16), pos_ptr, scores_u16, chunk_max_u16,
            groups, scores_stride, n_chunks, rows, pool, act_ptr, hist_ptr, cpc, is_tree);
    } else {
        launch_pdl(qsa_indexer_relu_sum4_decode_kernel, dim3((n_chunks + cpc - 1) / cpc), dim3(128), 0, hi.stream,
            static_cast<const __half *>(pooled->data), q_f16, pos_ptr, scores_u16, chunk_max_u16,
            groups, scores_stride, n_chunks, rows, pool, act_ptr, hist_ptr, cpc, is_tree);
    }

    if (is_tree && tree_ptr && tree_k_ptr) {
        launch_pdl(qsa_tree_branch_scores_u16_kernel, dim3(rows), dim3(128), 0, hi.stream,
            static_cast<const __half *>(raw_ring->data), tree_k_ptr,
            static_cast<const float *>(w_ik_n->data), q_f16, pos_ptr, tree_ptr,
            scores_u16, chunk_max_u16, hist_ptr, ring_cap, scores_stride, n_chunks,
            heads, rot_dims, eps, theta_scale);
    }

    if (use_reg) {
        launch_pdl(qsa_select_cells_reg_f16_kernel, dim3(rows), dim3(256), 0, hi.stream,
            scores_u16, scores_stride, pos_ptr, out_i32, n_sel, pool, top, act_ptr);
    } else if (hist_ptr != nullptr && top <= 1024) {
        launch_pdl(qsa_select_multi_fused_f16_kernel, dim3(kQsaMultiParts, rows), dim3(256), 0, hi.stream,
            scores_u16, scores_stride, chunk_max_u16, n_chunks, pos_ptr, out_i32,
            hi.hist, hi.sub_hist, hi.cand_buf, hi.counters, n_sel, pool, top, act_ptr);
    } else {
        launch_pdl(qsa_select_cells_f16_kernel<1024>, dim3(rows), dim3(1024), 0, hi.stream,
            scores_u16, scores_stride, chunk_max_u16, n_chunks, pos_ptr, out_i32, n_sel, pool, top, act_ptr, hist_ptr);
    }
    if (is_tree && tree_ptr) {
        launch_pdl(qsa_tree_cells_inplace_kernel, dim3((n_sel + 255) / 256, rows), dim3(256), 0, hi.stream,
            out_i32, pos_ptr, tree_ptr, n_sel, rows);
    }
    check_cuda(cudaEventRecord(hi.done, hi.stream), "qsa_hi done record");
    check_cuda(cudaPeekAtLastError(), "qsa_cuda_index_select_hi");
}

void launch_qsa_select_tiled(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *pooled = out->src[0];
    const auto *q_f32  = out->src[1];
    const auto *pos    = out->src[2];
    const int d             = int(pooled->ne[0]);
    const int alloc_groups  = int(pooled->ne[1]);
    const int heads         = out->op_params[4];
    const int pool          = out->op_params[5];
    const int top           = out->op_params[6];
    const int rows          = out->op_params[7];
    const int n_sel         = top * pool + (pool - 1);
    const int alloc_tile    = qsa_select_tile_rows(alloc_groups, rows);
    const int alloc_stride  = (alloc_groups + 7) & ~7;
    const int alloc_chunks  = (alloc_groups + 63) / 64;
    const size_t alloc_scores_f32 = align16_floats((size_t(alloc_stride) * alloc_tile + 1) / 2);
    const size_t alloc_scores_u16 = alloc_scores_f32 * 2;
    const size_t alloc_cmax_u16   = size_t(alloc_chunks) * size_t(alloc_tile);

    const int groups = (g_prefill_max_pos > 0)
        ? std::max(1, std::min(alloc_groups, (g_prefill_max_pos + 1) / pool))
        : alloc_groups;
    const int scores_stride = (groups + 7) & ~7;
    const int n_chunks      = (groups + 63) / 64;
    static int cached_sms[16] = {};
    const int dev = current_cuda_dev();
    int sms = (dev >= 0 && dev < 16) ? cached_sms[dev] : 0;
    if (sms <= 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 64;
        if (dev >= 0 && dev < 16) cached_sms[dev] = sms;
    }
    // qsa_select_cells_f16_kernel<256> occupies 3 CTAs/SM (~26.3 KiB SMEM, 40 regs).
    // Snap tile_max to exact multiples of 3*SMs (510 on 5090, 384 on 4090, 330 on PRO 5000)
    // to eliminate 2-CTA tail waves (e.g. 512 = 510 + 2) and reuse pooled_index_keys on early chunks.
    const int wave = std::max(32, 3 * sms);
    int max_fit = std::min(rows, 2048);
    max_fit = std::min(max_fit, int(alloc_scores_u16 / size_t(std::max(1, scores_stride))));
    max_fit = std::min(max_fit, int(alloc_cmax_u16 / size_t(std::max(1, n_chunks))));
    int tile_max = max_fit;
    if (tile_max >= wave) tile_max = (tile_max / wave) * wave;
    else if (tile_max >= 32) tile_max &= ~31;
    tile_max = std::max(1, tile_max);

    auto *out_i32 = static_cast<int32_t *>(out->data);
    size_t off_f32 = align16_floats(size_t(n_sel) * rows);
    auto *q_f16 = reinterpret_cast<__half *>(out_i32 + off_f32);
    off_f32 += align16_floats((size_t(d) * heads * rows + 1) / 2);
    auto *scores_u16 = reinterpret_cast<uint16_t *>(out_i32 + off_f32);
    off_f32 += alloc_scores_f32;
    auto *chunk_max_u16 = reinterpret_cast<uint16_t *>(out_i32 + off_f32);

    const bool pooled_fp8 = (pooled->type == GGML_TYPE_I8);
    auto *q_e4m3 = reinterpret_cast<uint8_t *>(q_f16);
    if (pooled_fp8) {
        const int q_vec4 = (d * heads * rows) >> 2;
        qsa_f32_to_e4m3_vec4_kernel<<<(q_vec4 + 255) / 256, 256, 0, stream>>>(
            static_cast<const float *>(q_f32->data), q_e4m3, q_vec4);
    } else {
        const int q_half2 = (d * heads * rows) >> 1;
        qsa_f32_to_f16_vec2_kernel<<<(q_half2 + 255) / 256, 256, 0, stream>>>(
            static_cast<const float *>(q_f32->data), q_f16, q_half2);
    }

    const auto *pooled_ptr      = static_cast<const __half *>(pooled->data);
    const auto *pooled_e4m3_ptr = static_cast<const uint8_t *>(pooled->data);
    const auto *pos_ptr         = static_cast<const int *>(pos->data);

    for (int first = 0; first < rows; first += tile_max) {
        const int cur = std::min(tile_max, rows - first);
        const __half  *q_tile      = q_f16 + size_t(first) * heads * d;
        const uint8_t *q_tile_e4m3 = q_e4m3 + size_t(first) * heads * d;
        const int *pos_tile        = pos_ptr + first;
        int32_t *dst_tile          = out_i32 + size_t(first) * n_sel;

        if (cur <= 8) {
            const int cpc = 1;
            if (pooled_fp8) {
                launch_pdl(qsa_indexer_relu_sum4_decode_e4m3_kernel<true>, dim3((n_chunks + cpc - 1) / cpc), dim3(128), 0, stream,
                    pooled_e4m3_ptr, static_cast<const void *>(q_tile_e4m3), pos_tile, scores_u16, chunk_max_u16,
                    groups, scores_stride, n_chunks, cur, pool, static_cast<const int *>(nullptr),
                    static_cast<uint32_t *>(nullptr), cpc, false);
            } else {
                launch_pdl(qsa_indexer_relu_sum4_decode_kernel, dim3((n_chunks + cpc - 1) / cpc), dim3(128), 0, stream,
                    pooled_ptr, q_tile, pos_tile, scores_u16, chunk_max_u16,
                    groups, scores_stride, n_chunks, cur, pool, static_cast<const int *>(nullptr),
                    static_cast<uint32_t *>(nullptr), cpc, false);
            }
        } else if (pooled_fp8) {
            static bool idx_fp8_carveout_set = false;
            if (!idx_fp8_carveout_set) {
                cudaFuncSetAttribute(qsa_indexer_relu_sum4_mma128_e4m3_kernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                idx_fp8_carveout_set = true;
            }
            const dim3 grid((groups + 127) / 128, (cur + 31) / 32);
            qsa_indexer_relu_sum4_mma128_e4m3_kernel<<<grid, 256, 0, stream>>>(
                pooled_e4m3_ptr, q_tile_e4m3, pos_tile, scores_u16, chunk_max_u16,
                groups, scores_stride, n_chunks, cur, pool);
        } else {
            static bool idx_carveout_set = false;
            if (!idx_carveout_set) {
                cudaFuncSetAttribute(qsa_indexer_relu_sum4_mma128_kernel,
                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                idx_carveout_set = true;
            }
            const dim3 grid((groups + 127) / 128, (cur + 31) / 32);
            qsa_indexer_relu_sum4_mma128_kernel<<<grid, 256, 0, stream>>>(
                pooled_ptr, q_tile, pos_tile, scores_u16, chunk_max_u16,
                groups, scores_stride, n_chunks, cur, pool);
        }

        if (groups <= 1024 && top <= 1024) {
            qsa_select_cells_cub_f16_kernel<4><<<cur, 256, 0, stream>>>(
                scores_u16, scores_stride, pos_tile, dst_tile, n_sel, pool, top);
        } else if (groups <= 2048 && top <= 2048) {
            qsa_select_cells_cub_f16_kernel<8><<<cur, 256, 0, stream>>>(
                scores_u16, scores_stride, pos_tile, dst_tile, n_sel, pool, top);
        } else if (groups <= 3072 && top <= 3072) {
            qsa_select_cells_cub_f16_kernel<12><<<cur, 256, 0, stream>>>(
                scores_u16, scores_stride, pos_tile, dst_tile, n_sel, pool, top);
        } else if (groups <= 8192 && top <= 1024) {
            if (cur <= 16) {
                launch_pdl(qsa_select_cells_reg_f16_kernel, dim3(cur), dim3(256), 0, stream,
                    scores_u16, scores_stride, pos_tile, dst_tile, n_sel, pool, top, static_cast<const int *>(nullptr));
            } else {
                qsa_select_cells_reg_f16_kernel<<<cur, 256, 0, stream>>>(
                    scores_u16, scores_stride, pos_tile, dst_tile, n_sel, pool, top);
            }
        } else if (cur <= 16) {
            launch_pdl(qsa_select_cells_f16_kernel<1024>, dim3(cur), dim3(1024), 0, stream,
                scores_u16, scores_stride, chunk_max_u16, n_chunks, pos_tile, dst_tile, n_sel, pool, top, static_cast<const int *>(nullptr), static_cast<uint32_t *>(nullptr));
        } else {
            qsa_select_cells_f16_kernel<256><<<cur, 256, 0, stream>>>(
                scores_u16, scores_stride, chunk_max_u16, n_chunks, pos_tile, dst_tile, n_sel, pool, top);
        }
    }
    check_cuda(cudaPeekAtLastError(), "qsa_cuda_select_tiled");
}

void launch_qsa_sparse_attn(ggml_tensor *out, cudaStream_t stream, void *ctx) {
    if (ctx != nullptr) {
        check_cuda(cudaStreamWaitEvent(stream, qsa_hi_ctx().done, 0), "qsa_hi wait");
    }
    const auto *q = out->src[0];
    const auto *k_src = out->src[1];
    const auto *v_src = out->src[2];
    const auto *positions = out->src[3];

    const void *k_ov = nullptr, *v_ov = nullptr;
    std::memcpy(&k_ov, out->op_params + 4, sizeof(void *));
    std::memcpy(&v_ov, out->op_params + 6, sizeof(void *));
    const int packed_dims = out->op_params[14];
    const int kv_heads = packed_dims & 0x0f;
    const int fmt_code = (packed_dims >> 4) & 0x03;
    const QsaKvFormat kv_fmt = fmt_code == 3 ? QsaKvFormat::NVFP4
                             : fmt_code == 2 ? QsaKvFormat::K8V4
                             : fmt_code == 1 ? QsaKvFormat::Q8
                                             : QsaKvFormat::F16;
    const bool has_sel  = (packed_dims & 0x40) != 0;
    const bool has_hot  = (packed_dims & 0x80) != 0;
    const bool has_gate = (packed_dims & (1 << 30)) != 0;
    const bool has_act  = (packed_dims & (1 << 31)) != 0;
    const int window = (packed_dims >> 8) & 0x3fffff;
    int sidx = 4;
    const auto *sel_ids = has_sel  ? out->src[sidx++] : nullptr;
    const auto *k_hot_t = has_hot  ? out->src[sidx++] : nullptr;
    const auto *v_hot_t = has_hot  ? out->src[sidx++] : nullptr;
    const auto *gate_t  = has_gate ? out->src[sidx++] : nullptr;
    const auto *act_t   = has_act  ? out->src[sidx++] : nullptr;
    const float *gate_ptr = gate_t ? static_cast<const float *>(gate_t->data) : nullptr;
    const int *act_ptr = act_t ? static_cast<const int *>(act_t->data) : nullptr;
    const int full_stride = gate_t ? int(gate_t->nb[1] / sizeof(float)) : 0;

    const int head_dim = 256;
    const int heads = int(q->ne[1]);
    const int rows = int(q->ne[2]);
    const int gqa = heads / kv_heads;
    const int n_sel = sel_ids ? int(sel_ids->ne[0]) : 0;
    float scale = 0.0625f;
    std::memcpy(&scale, out->op_params + 15, sizeof(float));

    const size_t k_head_b = qsa_cuda_k_head_bytes(head_dim, kv_fmt);
    const size_t v_head_b = qsa_cuda_v_head_bytes(head_dim, kv_fmt);
    const int k_u4_stride = int(size_t(kv_heads) * k_head_b / 16);
    const int v_u4_stride = int(size_t(kv_heads) * v_head_b / 16);
    const int gather_threads = std::max(k_u4_stride, v_u4_stride);

    // For All-GPU quantized KV (k_ov == nullptr && kv_fmt != F16), k_src is the qsa_write_kv_mapped
    // dependency node whose src[3]/src[4] hold the device l.k / l.v byte buffers.
    const void *k_raw = k_ov ? k_ov : ((kv_fmt != QsaKvFormat::F16) ? k_src->src[3]->data : k_src->data);
    const void *v_raw = v_ov ? v_ov : ((kv_fmt != QsaKvFormat::F16) ? k_src->src[4]->data : v_src->data);
    const void *k_hot = k_hot_t ? k_hot_t->data : nullptr;
    const void *v_hot = v_hot_t ? v_hot_t->data : nullptr;
    const int hot_cells = k_hot_t ? int(k_hot_t->ne[1]) : 0;
    const int hot_mask = (hot_cells > 0 && (hot_cells & (hot_cells - 1)) == 0) ? (hot_cells - 1) : 0;
    const auto *q_ptr = static_cast<const float *>(q->data);
    const auto *pos_ptr = static_cast<const int *>(positions->data);
    const auto *sel_ptr = sel_ids ? static_cast<const int *>(sel_ids->data) : nullptr;
    auto *out_ptr = static_cast<float *>(out->data);

    GGML_ASSERT(gqa == 8 || gqa == 12);

    const size_t out_floats = size_t(head_dim) * heads * rows;
    const size_t dec_floats = rows <= 16 ? size_t(kQsaDecodeSplits) * (head_dim + 4) * heads * rows : 0;
    float *partial = out_ptr + out_floats;

    const bool all_hot_guaranteed = (k_ov != nullptr) && (k_hot != nullptr) &&
                                    (hot_cells > kQsaHotRollbackGuard) &&
                                    (window > 0) && (window <= hot_cells - kQsaHotRollbackGuard);

    const void *k_use = all_hot_guaranteed ? k_hot : k_raw;
    const void *v_use = all_hot_guaranteed ? v_hot : v_raw;
    const void *k_hot_decode = (!all_hot_guaranteed && k_ov != nullptr && rows <= 16) ? k_hot : nullptr;
    const void *v_hot_decode = (!all_hot_guaranteed && k_ov != nullptr && rows <= 16) ? v_hot : nullptr;
    bool cold_is_mapped = (k_ov != nullptr) && !all_hot_guaranteed;
    const int *sel_use = sel_ptr;
    const int *d_ucnt = nullptr;
    int max_stage = 0;

    auto dispatch_prefill = [&](bool allow_fb, int cur_rows,
                                const float *qt, const void *ku, const void *vu,
                                const int *uc, int ms, const int *su, const int *pt, float *ot,
                                const float *gt) {
        auto run = [&]<int G, bool FB, int F>() {
            if constexpr (!FB) {
                if (cur_rows >= 32) {
                    const bool ok = gt != nullptr
                        ? qsa_union::launch_qsa_union_prefill<F, true>(
                              qt, ku, vu, su, pt, ot, gt, full_stride, cur_rows, n_sel, kv_heads, G, scale, stream, g_prefill_max_pos)
                        : qsa_union::launch_qsa_union_prefill<F, false>(
                              qt, ku, vu, su, pt, ot, nullptr, 0, cur_rows, n_sel, kv_heads, G, scale, stream, g_prefill_max_pos);
                    if (ok) return;
                }
            }
            if constexpr (F != 0) {
                static bool pf_carveout_set = false;
                if (!pf_carveout_set) {
                    cudaFuncSetAttribute(qsa_sparse_prefill_256<G, FB, F>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    pf_carveout_set = true;
                }
            }
            qsa_sparse_prefill_256<G, FB, F><<<dim3(kv_heads, cur_rows), 256, 0, stream>>>(
                qt, ku, vu, k_raw, v_raw, k_hot, v_hot, hot_cells, hot_mask,
                uc, ms, su, pt, ot, kv_heads, n_sel, scale);
            if (gt != nullptr) {
                const int total4 = (cur_rows * heads * head_dim) >> 2;
                qsa_apply_gate_inplace_vec4_kernel<<<(total4 + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4 *>(ot), reinterpret_cast<const float4 *>(gt),
                    head_dim >> 2, heads, full_stride >> 2, total4);
            }
        };
        auto run_fmt = [&]<int G, bool FB>() {
            if (fmt_code == 0) run.template operator()<G, FB, 0>();
            else if (fmt_code == 1) run.template operator()<G, FB, 1>();
            else if (fmt_code == 2) run.template operator()<G, FB, 2>();
            else run.template operator()<G, FB, 3>();
        };
        if (gqa == 8) {
            if (allow_fb) run_fmt.template operator()<8, true>();
            else run_fmt.template operator()<8, false>();
        } else {
            if (allow_fb) run_fmt.template operator()<12, true>();
            else run_fmt.template operator()<12, false>();
        }
    };

    if (k_ov != nullptr && !all_hot_guaranteed && window > 0 && rows > 16) {
        const size_t k_row_b = size_t(kv_heads) * k_head_b;
        const size_t v_row_b = size_t(kv_heads) * v_head_b;
        const size_t need_k = size_t(window) * k_row_b;
        const size_t need_v = size_t(window) * v_row_b;
        void *st_k = nullptr, *st_v = nullptr;
        int copy_from = 0;
        int copy_end  = window;
        {
            const int dev = current_cuda_dev();
            std::lock_guard<std::mutex> lock(g_qsa_stage_mu);
            auto &st = g_qsa_stage[dev];
            if (st.k_dev && st.v_dev && st.k_cap >= need_k && st.v_cap >= need_v) {
                st_k = st.k_dev;
                st_v = st.v_dev;
                if (st.staged_k_ov == k_ov && st.staged_upto > 0) {
                    copy_from = st.staged_upto;
                    copy_end  = std::min(window, st.staged_upto + rows);
                } else {
                    copy_from = 0;
                    copy_end  = (st.group_pos >= 0) ? std::min(window, st.group_pos + rows) : window;
                }
                st.staged_k_ov = k_ov;
                st.staged_upto = copy_end;
            }
        }
        if (st_k && st_v) {
            if (copy_end > copy_from) {
                const size_t off_k = size_t(copy_from) * k_row_b;
                const size_t off_v = size_t(copy_from) * v_row_b;
                const size_t len_k = size_t(copy_end - copy_from) * k_row_b;
                const size_t len_v = size_t(copy_end - copy_from) * v_row_b;
                check_cuda(cudaMemcpyAsync(static_cast<char *>(st_k) + off_k,
                                           static_cast<const char *>(k_ov) + off_k,
                                           len_k, cudaMemcpyDefault, stream), "qsa_stage_k");
                check_cuda(cudaMemcpyAsync(static_cast<char *>(st_v) + off_v,
                                           static_cast<const char *>(v_ov) + off_v,
                                           len_v, cudaMemcpyDefault, stream), "qsa_stage_v");
            }
            dispatch_prefill(false, rows, q_ptr, st_k, st_v, nullptr, 0, sel_ptr, pos_ptr, out_ptr, gate_ptr);
            check_cuda(cudaPeekAtLastError(), "qsa_cuda_sparse_attn");
            return;
        }
    }

    if (k_ov != nullptr && !all_hot_guaranteed && window > 0 && sel_ptr != nullptr && rows > 16) {
        size_t off = align16_floats(out_floats + dec_floats);
        max_stage = std::min(window, kQsaMaxPrefillStage);
        int *ucnt = reinterpret_cast<int *>(out_ptr + off); off += 4;
        int *cell_map = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(window));
        int *unique_cells = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(max_stage));
        int *remapped = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(std::min(rows, kQsaPrefillQueryTile)) * n_sel);
        void *k_stage = out_ptr + off;
        off += align16_floats((size_t(max_stage) * kv_heads * k_head_b + 3) / 4);
        void *v_stage = out_ptr + off;

        const bool has_hot_ring = (k_hot != nullptr && hot_cells > kQsaHotRollbackGuard);
        const int g_blocks = std::min(max_stage, 2048);
        const int reset_blocks = std::min((window + 255) / 256, 1024);
        cudaMemsetAsync(ucnt, 0, 4 * sizeof(int), stream);
        cudaMemsetAsync(cell_map, 0xff, size_t(window) * sizeof(int), stream);

        for (int r0 = 0; r0 < rows; r0 += kQsaPrefillQueryTile) {
            const int cur_rows = std::min(kQsaPrefillQueryTile, rows - r0);
            const int total_refs = cur_rows * n_sel;
            const int *sel_tile = sel_ptr + size_t(r0) * n_sel;
            const int ref_blocks = (total_refs + 255) / 256;

            qsa_dedup_insert_cold_kernel<<<ref_blocks, 256, 0, stream>>>(
                sel_tile, cell_map, unique_cells, ucnt, pos_ptr, rows, hot_cells, has_hot_ring,
                total_refs, window, max_stage, false);
            qsa_dedup_reset_if_full_kernel<<<reset_blocks, 256, 0, stream>>>(
                cell_map, ucnt, window, max_stage);
            qsa_dedup_finish_reset_kernel<<<1, 1, 0, stream>>>(ucnt, max_stage);
            qsa_dedup_insert_cold_kernel<<<ref_blocks, 256, 0, stream>>>(
                sel_tile, cell_map, unique_cells, ucnt, pos_ptr, rows, hot_cells, has_hot_ring,
                total_refs, window, max_stage, true);
            qsa_dedup_gather_cold_delta_kernel<<<g_blocks, gather_threads, 0, stream>>>(
                k_raw, v_raw, k_stage, v_stage, unique_cells, ucnt, max_stage, k_u4_stride, v_u4_stride);
            qsa_dedup_remap_hotcold_kernel<<<ref_blocks, 256, 0, stream>>>(
                sel_tile, cell_map, ucnt, pos_ptr, rows, hot_cells, hot_mask, has_hot_ring,
                remapped, total_refs, window, max_stage);

            dispatch_prefill(true, cur_rows,
                             q_ptr + size_t(r0) * heads * head_dim, k_stage, v_stage,
                             ucnt, max_stage, remapped, pos_ptr + r0,
                             out_ptr + size_t(r0) * heads * head_dim,
                             gate_ptr ? (gate_ptr + size_t(r0) * full_stride) : nullptr);
        }
        check_cuda(cudaPeekAtLastError(), "qsa_cuda_sparse_attn");
        return;
    }

    if (k_ov != nullptr && !all_hot_guaranteed && window > 0 && rows <= 16 && sel_ptr != nullptr &&
        k_hot != nullptr && v_hot != nullptr && hot_cells >= std::max(1024, rows * n_sel)) {
        if (auto *lru = find_qsa_lru_ready(k_hot, window, hot_cells)) {
            const size_t off = align16_floats(out_floats + dec_floats);
            int32_t *remapped = reinterpret_cast<int32_t *>(out_ptr + off);
            qsa_lru_resolve_decode_kernel<<<1, 1024, 0, stream>>>(
                sel_ptr, pos_ptr, act_ptr,
                lru->cell_to_slot, lru->slot_cell, lru->slot_stamp, lru->slot_ref,
                lru->miss_cells, lru->miss_slots, lru->ctl, remapped,
                rows, n_sel, lru->max_cells, lru->hot_cells);
            qsa_lru_copy_misses_kernel<<<256, 128, 0, stream>>>(
                k_raw, v_raw, const_cast<void *>(k_hot), const_cast<void *>(v_hot),
                lru->miss_cells, lru->miss_slots, lru->ctl, k_u4_stride, v_u4_stride);
            k_use = k_hot;
            v_use = v_hot;
            k_hot_decode = nullptr;
            v_hot_decode = nullptr;
            sel_use = remapped;
            d_ucnt = nullptr;
            max_stage = 0;
            cold_is_mapped = false;
        }
    } else if (k_ov != nullptr && !all_hot_guaranteed && window > 0 && rows > 1) {
        size_t off = align16_floats(out_floats + dec_floats);
        if (sel_ptr != nullptr) {
            max_stage = std::min(window, rows * n_sel);
            const int ht_cap  = qsa_decode_ht_cap(max_stage);
            const int ht_mask = ht_cap - 1;
            int *ucnt = reinterpret_cast<int *>(out_ptr + off); off += 4;
            int *ht_keys = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(ht_cap));
            int *ht_vals = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(ht_cap));
            int *unique_cells = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(max_stage));
            int *remapped = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(rows) * n_sel);
            void *k_stage = out_ptr + off;
            off += align16_floats((size_t(max_stage) * kv_heads * k_head_b + 3) / 4);
            void *v_stage = out_ptr + off;

            const bool has_hot_ring = (k_hot != nullptr && hot_cells > kQsaHotRollbackGuard);
            const int total_refs = rows * n_sel;
            const int ref_blocks = (total_refs + 255) / 256;
            cudaMemsetAsync(ucnt, 0, 4 * sizeof(int), stream);
            cudaMemsetAsync(ht_keys, 0xff, size_t(ht_cap) * sizeof(int), stream);
            qsa_dedup_ht_insert_cold_kernel<<<ref_blocks, 256, 0, stream>>>(
                sel_ptr, ht_keys, ht_vals, unique_cells, ucnt, pos_ptr, rows, hot_cells, has_hot_ring,
                total_refs, window, max_stage, ht_mask, act_ptr, n_sel);
            const int g_blocks = std::min(max_stage, 2048);
            qsa_dedup_gather_cold_delta_kernel<<<g_blocks, gather_threads, 0, stream>>>(
                k_raw, v_raw, k_stage, v_stage, unique_cells, ucnt, max_stage, k_u4_stride, v_u4_stride);
            qsa_dedup_ht_remap_hotcold_kernel<<<ref_blocks, 256, 0, stream>>>(
                sel_ptr, ht_keys, ht_vals, ucnt, pos_ptr, rows, hot_cells, hot_mask, has_hot_ring,
                remapped, total_refs, window, max_stage, ht_mask, act_ptr, n_sel);
            k_use = k_stage;
            v_use = v_stage;
            sel_use = remapped;
            d_ucnt = ucnt;
        } else {
            max_stage = window;
            void *k_stage = out_ptr + off;
            off += align16_floats((size_t(max_stage) * kv_heads * k_head_b + 3) / 4);
            void *v_stage = out_ptr + off;
            const int g_blocks = std::min(max_stage, 1024);
            qsa_dedup_gather_kv_kernel<<<g_blocks, gather_threads, 0, stream>>>(
                k_raw, v_raw, k_hot, v_hot, hot_cells, hot_mask, pos_ptr, rows,
                k_stage, v_stage, nullptr, nullptr, max_stage, k_u4_stride, v_u4_stride);
            k_use = k_stage;
            v_use = v_stage;
        }
    }

    if (rows <= 16) {
        const bool use_tc = (fmt_code == 0 || fmt_code == 1 || fmt_code == 3) && (gqa == 8 || gqa == 12);
        const int n_splits = use_tc ? ((kv_heads <= 4 && rows <= 8) ? kQsaDecodeSplits : 16) : kQsaDecodeSplits;
        auto run_dec = [&]<int G, int F>() {
            launch_pdl(qsa_sparse_decode_split_256<G, F>, dim3(kv_heads, rows, n_splits), dim3(G * 32), 0, stream,
                q_ptr, k_use, v_use, k_raw, v_raw, k_hot_decode, v_hot_decode, hot_cells, hot_mask,
                rows, cold_is_mapped, d_ucnt, max_stage, sel_use, pos_ptr, partial, kv_heads, n_sel, scale, act_ptr, n_splits);
        };
        auto run_tc = [&]<int G, int F>() {
            launch_pdl(qsa_sparse_decode_tc_256<G, F>, dim3(kv_heads, rows, n_splits), dim3(128), 0, stream,
                q_ptr, k_use, v_use, k_raw, v_raw, k_hot_decode, v_hot_decode, hot_cells, hot_mask,
                rows, cold_is_mapped, d_ucnt, max_stage, sel_use, pos_ptr, partial, kv_heads, n_sel, scale, act_ptr, n_splits);
        };
        if (gqa == 8) {
            if (fmt_code == 0) run_tc.template operator()<8, 0>();
            else if (fmt_code == 1) run_tc.template operator()<8, 1>();
            else if (fmt_code == 2) run_dec.template operator()<8, 2>();
            else run_tc.template operator()<8, 3>();
        } else {
            if (fmt_code == 0) run_tc.template operator()<12, 0>();
            else if (fmt_code == 1) run_tc.template operator()<12, 1>();
            else if (fmt_code == 2) run_dec.template operator()<12, 2>();
            else run_tc.template operator()<12, 3>();
        }
        if (fmt_code == 3) {
            launch_pdl(qsa_sparse_decode_reduce_256<true>, dim3(heads, rows), dim3(256), 0, stream,
                partial, out_ptr, gate_ptr, full_stride, heads, act_ptr, n_splits);
        } else {
            launch_pdl(qsa_sparse_decode_reduce_256<false>, dim3(heads, rows), dim3(256), 0, stream,
                partial, out_ptr, gate_ptr, full_stride, heads, act_ptr, n_splits);
        }
    } else {
        dispatch_prefill(d_ucnt != nullptr, rows, q_ptr, k_use, v_use, d_ucnt, max_stage, sel_use, pos_ptr, out_ptr, gate_ptr);
    }
    check_cuda(cudaPeekAtLastError(), "qsa_cuda_sparse_attn");
}

} // namespace

Tensor *qsa_cuda_write_kv_mapped(ggml_context *c, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                 void *k_dev_ptr, void *v_dev_ptr, int kv_stride_elems,
                                 Tensor *k_gpu_hot, Tensor *v_gpu_hot, QsaKvFormat kv_format) {
    GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
    if (!ggml_is_contiguous(k_cur)) k_cur = ggml_cont(c, k_cur);
    if (!ggml_is_contiguous(v_cur)) v_cur = ggml_cont(c, v_cur);
    const bool has_hot = (k_gpu_hot != nullptr && v_gpu_hot != nullptr);
    Tensor *args[]{k_cur, v_cur, positions, k_gpu_hot, v_gpu_hot};
    const int n_args = has_hot ? 5 : 3;
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, n_args, require_cuda_op, 1, nullptr);
    std::memcpy(node->op_params + 4, &k_dev_ptr, sizeof(void *));
    std::memcpy(node->op_params + 6, &v_dev_ptr, sizeof(void *));
    const int fmt_code = kv_format == QsaKvFormat::NVFP4 ? 3 : (kv_format == QsaKvFormat::K8V4 ? 2 : (kv_format == QsaKvFormat::Q8 ? 1 : 0));
    node->op_params[14] = (kv_stride_elems & 0x0fffffff) | ((fmt_code & 0x3) << 28);
    node->op_params[15] = int(k_cur->ne[2]);
    qwenedge_cuda_attach(node, [](ggml_tensor *t, cudaStream_t stream, void *) {
        void *k_dev = nullptr, *v_dev = nullptr;
        std::memcpy(&k_dev, t->op_params + 4, sizeof(void *));
        std::memcpy(&v_dev, t->op_params + 6, sizeof(void *));
        const int elems = t->op_params[14] & 0x0fffffff;
        const int fmt_code = (t->op_params[14] >> 28) & 0x3;
        const int rows = t->op_params[15];
        auto *k_t3 = t->src[3];
        auto *v_t4 = t->src[4];
        // When k_dev == nullptr, All-GPU quantized mode writes directly into t->src[3]/src[4] (no hot ring).
        void *k_dst = k_dev ? k_dev : (k_t3 ? k_t3->data : nullptr);
        void *v_dst = v_dev ? v_dev : (v_t4 ? v_t4->data : nullptr);
        void *k_hot = (k_dev && k_t3) ? k_t3->data : nullptr;
        void *v_hot = (v_dev && v_t4) ? v_t4->data : nullptr;
        const int hot_cells = (k_dev && k_t3) ? int(k_t3->ne[1]) : 0;
        const int hot_mask = (hot_cells > 0 && (hot_cells & (hot_cells - 1)) == 0) ? (hot_cells - 1) : 0;
        if (fmt_code == 0) {
            const int half2_elems = elems >> 1;
            qsa_write_kv_mapped_kernel<<<dim3((half2_elems + 127) / 128, rows), 128, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data),
                static_cast<const float *>(t->src[1]->data),
                static_cast<const int *>(t->src[2]->data),
                static_cast<__half *>(k_dst),
                static_cast<__half *>(v_dst),
                static_cast<__half *>(k_hot), static_cast<__half *>(v_hot),
                hot_cells, hot_mask, elems, rows);
        } else if (fmt_code == 1) {
            const int kv_heads = elems >> 8;
            qsa_write_kv_quant_kernel<1><<<dim3(kv_heads * 8, rows), 32, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data),
                static_cast<const float *>(t->src[1]->data),
                static_cast<const int *>(t->src[2]->data),
                static_cast<uint8_t *>(k_dst),
                static_cast<uint8_t *>(v_dst),
                static_cast<uint8_t *>(k_hot), static_cast<uint8_t *>(v_hot),
                hot_cells, hot_mask, kv_heads, rows);
        } else if (fmt_code == 2) {
            const int kv_heads = elems >> 8;
            qsa_write_kv_quant_kernel<2><<<dim3(kv_heads * 8, rows), 32, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data),
                static_cast<const float *>(t->src[1]->data),
                static_cast<const int *>(t->src[2]->data),
                static_cast<uint8_t *>(k_dst),
                static_cast<uint8_t *>(v_dst),
                static_cast<uint8_t *>(k_hot), static_cast<uint8_t *>(v_hot),
                hot_cells, hot_mask, kv_heads, rows);
        } else {
            const int kv_heads = elems >> 8;
            qsa_write_kv_nvfp4_kernel<<<dim3(kv_heads * 2, rows), 32, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data),
                static_cast<const float *>(t->src[1]->data),
                static_cast<const int *>(t->src[2]->data),
                static_cast<uint8_t *>(k_dst),
                static_cast<uint8_t *>(v_dst),
                static_cast<uint8_t *>(k_hot), static_cast<uint8_t *>(v_hot),
                hot_cells, hot_mask, kv_heads);
        }
        check_cuda(cudaPeekAtLastError(), "qsa_write_kv_mapped");
    }, nullptr);
    ggml_set_name(node, "qsa_write_kv_mapped");
    return node;
}

Tensor *qsa_cuda_index_select_hi(ggml_context *c, ggml_backend_t backend,
                                 Tensor *x_f32, Tensor *w_ik_bf16, Tensor *w_ik_norm,
                                 Tensor *w_iq_bf16, Tensor *w_iq_norm,
                                 Tensor *raw_ring, Tensor *pooled_f16, Tensor *positions,
                                 int groups, int heads, int pool, int top,
                                 int rot_dims, float eps, float base,
                                 Tensor *active_rows,
                                 Tensor *tree_rows,
                                 Tensor *tree_k_dst) {
    (void)backend;
    const int rows = int(x_f32->ne[1]);
    GGML_ASSERT(rows >= 1 && rows <= 8 && heads == 4 && pool == 4 && x_f32->type == GGML_TYPE_F32);
    GGML_ASSERT(w_ik_bf16->type == GGML_TYPE_BF16 && w_iq_bf16->type == GGML_TYPE_BF16);
    GGML_ASSERT(raw_ring->type == GGML_TYPE_F16 && (pooled_f16->type == GGML_TYPE_F16 || pooled_f16->type == GGML_TYPE_I8));
    const bool is_tree = (tree_rows != nullptr && tree_k_dst != nullptr);
    GGML_ASSERT(!is_tree || active_rows == nullptr);
    (void)qsa_hi_ctx();

    const int n_sel = top * pool + (pool - 1);
    const int scores_stride = (groups + 7) & ~7;
    const int n_chunks = (groups + 63) / 64;
    size_t total_i32 = align16_floats(size_t(n_sel) * rows);
    total_i32 += align16_floats((size_t(128) * heads * rows + 1) / 2);
    total_i32 += align16_floats((size_t(scores_stride) * rows + 1) / 2);
    total_i32 += align16_floats((size_t(n_chunks) * rows + 1) / 2);

    Tensor *args[9]{x_f32, w_ik_bf16, w_ik_norm, w_iq_bf16, w_iq_norm, raw_ring, pooled_f16, positions,
                    is_tree ? tree_rows : active_rows};
    const int n_args = (is_tree || active_rows) ? 9 : 8;
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, int64_t(total_i32), 1, 1, 1,
                                args, n_args, require_cuda_op, 1, nullptr);
    node->op_params[4] = (heads & 0xff) | ((pool & 0x7f) << 8) | (is_tree ? 0x8000 : 0) | ((top & 0xffff) << 16);

    node->op_params[5] = (rows & 0xffff) | ((rot_dims & 0xffff) << 16);
    node->op_params[6] = groups;
    std::memcpy(node->op_params + 7, &eps, sizeof(float));
    const float theta_scale = std::pow(base, -2.0f / float(rot_dims));
    std::memcpy(node->op_params + 14, &theta_scale, sizeof(float));
    qwenedge_cuda_attach(node, launch_qsa_index_select_hi, is_tree ? static_cast<void *>(tree_k_dst) : nullptr);
    ggml_set_name(node, "qsa_index_select_hi");
    return ggml_view_2d(c, node, n_sel, rows, size_t(n_sel) * sizeof(int32_t), 0);
}

bool qsa_cuda_reserve_prefill_layer_stage(size_t k_bytes, size_t v_bytes, size_t min_free_bytes) {
    return qsa_cuda_impl_reserve_prefill_layer_stage(k_bytes, v_bytes, min_free_bytes);
}
void qsa_cuda_release_prefill_layer_stage() {
    qsa_cuda_impl_release_prefill_layer_stage();
}
void qsa_cuda_warmup_prefill(int prefill_rows) {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_build_kernel);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_attn_kernel<1, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_warp_gqa12_q8_kernel<true>);
    cudaFuncSetAttribute(qsa_union::qsa_warp_gqa12_q8_kernel<true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(sizeof(qsa_union::WarpQ8Gqa12Smem)));
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_attn_kernel<3, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_split_d_kernel<1, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_split_d_nvfp4_kernel<true>);
    cudaFuncGetAttributes(&attr, qsa_select_cells_reg_f16_kernel<256>);
    cudaFuncGetAttributes(&attr, qsa_select_cells_f16_kernel<256>);
    cudaFuncGetAttributes(&attr, qsa_indexer_relu_sum4_mma128_kernel);
    cudaFuncSetAttribute(qsa_union::qsa_union_attn_kernel<3, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(sizeof(qsa_union::UnionSmem<3>)));
    cudaFuncSetAttribute(qsa_union::qsa_split_d_nvfp4_kernel<true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(sizeof(qsa_union::SplitNv4Smem)));
    cudaFuncSetAttribute(qsa_union::qsa_union_attn_kernel<1, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(sizeof(qsa_union::UnionSmem<1>)));
    cudaFuncSetAttribute(qsa_union::qsa_split_d_kernel<1, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(sizeof(qsa_union::SplitSmem<1>)));
    const int groups = std::max(512, (std::max(prefill_rows, 4096) + 256 + qsa_union::UQ - 1) / qsa_union::UQ);
    (void)qsa_union::ensure_union_scratch(groups);
    cudaGetLastError();
}

void qsa_cuda_set_prefill_group_pos(int group_pos) {
    qsa_cuda_impl_set_prefill_group_pos(group_pos);
}
void qsa_cuda_set_prefill_max_pos(int max_pos) {
    qsa_cuda_impl_set_prefill_max_pos(max_pos);
}
void qsa_cuda_free_lru_for_hot(const void *k_hot_ptr) {
    qsa_cuda_impl_free_lru_for_hot(k_hot_ptr);
}

Tensor *qsa_cuda_sparse_attn(ggml_context *c, Tensor *q, Tensor *k_src_or_dep, Tensor *v_src_or_null,
                             Tensor *sel_ids_or_null, Tensor *positions,
                             const void *k_dev_override, const void *v_dev_override,
                             int kv_heads, int head_dim, int window, float scale,
                             Tensor *k_gpu_hot, Tensor *v_gpu_hot, QsaKvFormat kv_format,
                             Tensor *gate_full, bool wait_qsa_hi, Tensor *active_rows) {
    GGML_ASSERT(q->type == GGML_TYPE_F32 && head_dim == 256 && kv_heads > 0 && kv_heads < 16 && window < (1 << 24));
    if (!ggml_is_contiguous(q)) q = ggml_cont(c, q);
    const int heads = int(q->ne[1]), rows = int(q->ne[2]);
    const int n_sel = sel_ids_or_null ? int(sel_ids_or_null->ne[0]) : 0;
    const bool has_sel = (sel_ids_or_null != nullptr);
    const bool has_hot = (k_gpu_hot != nullptr && v_gpu_hot != nullptr);
    const int hot_cells = has_hot ? int(k_gpu_hot->ne[1]) : 0;
    const bool all_hot_guaranteed = (k_dev_override != nullptr) && has_hot &&
                                    (hot_cells > kQsaHotRollbackGuard) &&
                                    (window > 0) && (window <= hot_cells - kQsaHotRollbackGuard);
    const size_t k_head_b = qsa_cuda_k_head_bytes(head_dim, kv_format);
    const size_t v_head_b = qsa_cuda_v_head_bytes(head_dim, kv_format);
    const size_t out_floats = size_t(head_dim) * heads * rows;
    const size_t dec_floats = rows <= 16 ? size_t(kQsaDecodeSplits) * (head_dim + 4) * heads * rows : 0;
    size_t total_floats = out_floats + dec_floats;
    const bool use_lru_decode = (k_dev_override != nullptr && !all_hot_guaranteed && window > 0 &&
        rows <= 16 && has_sel && has_hot && hot_cells >= std::max(1024, rows * n_sel));
    const bool use_layer_stage_prefill = (k_dev_override != nullptr && !all_hot_guaranteed && window > 0 &&
        rows > 16 && qsa_cuda_has_prefill_layer_stage(size_t(window) * kv_heads * k_head_b,
                                                      size_t(window) * kv_heads * v_head_b));
    if (use_lru_decode) {
        // Initialize LRU device state on host outside CUDA Graph capture (skip measure_only dummy pointers).
        if (k_gpu_hot->data != k_gpu_hot && k_gpu_hot->buffer != nullptr) {
            ensure_qsa_lru_host(k_gpu_hot->data, window, hot_cells);
        }
        total_floats = align16_floats(total_floats) + align16_floats(size_t(rows) * n_sel);
    } else if (k_dev_override != nullptr && !all_hot_guaranteed && window > 0 && rows > 1 && !use_layer_stage_prefill) {
        total_floats = align16_floats(total_floats);
        if (has_sel) {
            const int max_stage = rows <= 16 ? std::min(window, rows * n_sel)
                                             : std::min(window, kQsaMaxPrefillStage);
            total_floats += 4;
            if (rows <= 16) {
                const int ht_cap = qsa_decode_ht_cap(max_stage);
                total_floats += 2 * align16_floats(size_t(ht_cap));
            } else {
                total_floats += align16_floats(size_t(window));
            }
            total_floats += align16_floats(size_t(max_stage));
            const int remap_rows = rows <= 16 ? rows : std::min(rows, kQsaPrefillQueryTile);
            total_floats += align16_floats(size_t(remap_rows) * n_sel);
            total_floats += align16_floats((size_t(max_stage) * kv_heads * k_head_b + 3) / 4);
            total_floats += align16_floats((size_t(max_stage) * kv_heads * v_head_b + 3) / 4);
        } else {
            total_floats += align16_floats((size_t(window) * kv_heads * k_head_b + 3) / 4);
            total_floats += align16_floats((size_t(window) * kv_heads * v_head_b + 3) / 4);
        }
    }
    Tensor *v_arg = v_src_or_null ? v_src_or_null : k_src_or_dep;
    Tensor *args[9]{q, k_src_or_dep, v_arg, positions, nullptr, nullptr, nullptr, nullptr, nullptr};
    int n_args = 4;
    if (has_sel) args[n_args++] = sel_ids_or_null;
    if (has_hot) {
        args[n_args++] = k_gpu_hot;
        args[n_args++] = v_gpu_hot;
    }
    if (gate_full) args[n_args++] = gate_full;
    if (active_rows) args[n_args++] = active_rows;
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(total_floats), 1, 1, 1,
                                args, n_args, require_cuda_op, 1, nullptr);
    std::memcpy(node->op_params + 4, &k_dev_override, sizeof(void *));
    std::memcpy(node->op_params + 6, &v_dev_override, sizeof(void *));
    const int fmt_code = kv_format == QsaKvFormat::NVFP4 ? 3 : (kv_format == QsaKvFormat::K8V4 ? 2 : (kv_format == QsaKvFormat::Q8 ? 1 : 0));
    GGML_ASSERT(window < (1 << 22));
    node->op_params[14] = (kv_heads & 0x0f) | ((fmt_code & 0x3) << 4) | (has_sel ? 0x40 : 0) | (has_hot ? 0x80 : 0) |
                          ((window & 0x3fffff) << 8) | (gate_full ? (1 << 30) : 0) | (active_rows ? (1 << 31) : 0);
    std::memcpy(node->op_params + 15, &scale, sizeof(float));
    qwenedge_cuda_attach(node, launch_qsa_sparse_attn, wait_qsa_hi ? reinterpret_cast<void *>(uintptr_t(1)) : nullptr);
    ggml_set_name(node, "qsa_sparse_attn");
    return ggml_view_3d(c, node, head_dim, heads, rows,
                        size_t(head_dim) * sizeof(float),
                        size_t(head_dim) * heads * sizeof(float), 0);
}

Tensor *qsa_cuda_select_tiled(ggml_context *c, ggml_backend_t backend, Tensor *pooled_f16, Tensor *q_f32,
                              Tensor *positions, Tensor *index_dep,
                              int heads, int pool, int top) {
    GGML_ASSERT(backend != nullptr && (pooled_f16->type == GGML_TYPE_F16 || pooled_f16->type == GGML_TYPE_I8) && q_f32->type == GGML_TYPE_F32 && heads == 4);
    if (!ggml_is_contiguous(q_f32)) q_f32 = ggml_cont(c, q_f32);
    auto *cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    // Ensure the GGML CUDA backend's cuBLAS handle is initialized on host before any CUDA Graph capture.
    (void)cuda_ctx->cublas_handle();
    const int d = int(pooled_f16->ne[0]);
    const int groups = int(pooled_f16->ne[1]);
    const int rows = int(q_f32->ne[1]) / heads;
    const int n_sel = top * pool + (pool - 1);
    const int tile_max = qsa_select_tile_rows(groups, rows);

    const int scores_stride = (groups + 7) & ~7;
    const int n_chunks      = (groups + 63) / 64;
    size_t total_i32 = align16_floats(size_t(n_sel) * rows);
    total_i32 += align16_floats((size_t(d) * heads * rows + 1) / 2);
    total_i32 += align16_floats((size_t(scores_stride) * tile_max + 1) / 2);
    total_i32 += align16_floats((size_t(n_chunks) * tile_max + 1) / 2);

    Tensor *args[]{pooled_f16, q_f32, positions, index_dep};
    const int n_args = index_dep ? 4 : 3;
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, int64_t(total_i32), 1, 1, 1,
                                args, n_args, require_cuda_op, 1, nullptr);
    node->op_params[4] = heads;
    node->op_params[5] = pool;
    node->op_params[6] = top;
    node->op_params[7] = rows;
    qwenedge_cuda_attach(node, launch_qsa_select_tiled, cuda_ctx);
    ggml_set_name(node, "qsa_select_tiled");
    return ggml_view_2d(c, node, n_sel, rows, size_t(n_sel) * sizeof(int32_t), 0);
}

void cuda_warm_qsa_modules() {
    static std::atomic<bool> warmed{false};
    if (warmed.exchange(true, std::memory_order_acq_rel)) return;
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_build_kernel);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_attn_kernel<1, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_attn_kernel<2, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_union_attn_kernel<3, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_split_d_kernel<1, true>);
    cudaFuncGetAttributes(&attr, qsa_union::qsa_split_d_nvfp4_kernel<true>);
    (void)qsa_union::ensure_union_scratch(512);
    cudaGetLastError();
}

} // namespace qwenedge::native
