#include "kv_ssd.hpp"
#include "backend/cuda/dispatch.hpp"
#include "ggml-cuda/common.cuh"
#include "ggml-backend-impl.h"
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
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
__global__ void qsa_pool_norm_rope_kernel(const __half *__restrict__ raw_ring,
                                          __half *__restrict__ pooled_keys,
                                          const float *__restrict__ k_norm,
                                          const int *__restrict__ positions,
                                          int n_tokens,
                                          int ring_cap,
                                          int max_groups,
                                          int rot_dims,
                                          float eps,
                                          float theta_scale) {
    const int pos0 = positions[0];
    const int b_start = pos0 / 4;
    const int b_end = (pos0 + n_tokens) / 4;
    const int b = b_start + int(blockIdx.x);
    if (b < 0 || b >= b_end || b >= max_groups)
        return;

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

    __half *dst = pooled_keys + size_t(b) * 128;
    const int half_rot = rot_dims >> 1;
    if (tid < half_rot) {
        const float theta = float(4 * b) * powf(theta_scale, float(tid));
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = normed[tid];
        const float x1 = normed[tid + half_rot];
        dst[tid] = __float2half(x0 * c - x1 * s);
        dst[tid + half_rot] = __float2half(x0 * s + x1 * c);
    } else if (tid >= rot_dims) {
        dst[tid] = __float2half(normed[tid]);
    }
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
        qsa_pool_norm_rope_kernel<<<max_new_blocks, 128, 0, stream>>>(
            static_cast<const __half *>(raw_ring->data),
            static_cast<__half *>(pooled->data),
            static_cast<const float *>(k_norm->data),
            static_cast<const int *>(positions->data),
            n_tokens, ring_cap, max_groups, rot_dims, eps, theta_scale);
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

// High-throughput 3-pass (11+11+10 bit) float radix + ascending-index tie-break selector for arbitrary long contexts (up to 2^30 blocks).
// Skips zeroed ReLU entries without shared atomic contention, cutting 100K/200K selection latency by ~5x while remaining 100% bit-exact.
__global__ void qsa_select_cells_kernel(const float *__restrict__ scores,
                                        int score_stride,
                                        const int *__restrict__ positions,
                                        int32_t *__restrict__ out_cells,
                                        int n_sel,
                                        int pool,
                                        int top) {
    constexpr int THREADS = 256;
    using IntSort = cub::BlockRadixSort<int, THREADS, 4>;
    union SharedStorage {
        uint32_t hist[2048];
        struct {
            typename IntSort::TempStorage sort_temp;
            int sel[1024];
            int ties[1024];
        } emit;
    };
    __shared__ SharedStorage smem;
    uint32_t *hist = smem.hist;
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
    __shared__ int warp_totals[8];
    __shared__ int warp_eq_totals[8];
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

    for (int i = tid; i < 2048; i += THREADS)
        hist[i] = 0;
    if (tid == 0) {
        s_zero_total = 0;
        s_need = top;
        s_out_blocks = 0;
    }
    __syncthreads();

    // Pass 1: vectorized float4 top-11-bit histogram; <=0 scores accumulated in registers without shared atomic contention.
    uint32_t zero_cnt = 0;
    for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
        const float4 f = __ldg(&row_v4[i4]);
        if (f.x > 0.0f) atomicAdd(&hist[__float_as_uint(f.x) >> 21], 1u); else ++zero_cnt;
        if (f.y > 0.0f) atomicAdd(&hist[__float_as_uint(f.y) >> 21], 1u); else ++zero_cnt;
        if (f.z > 0.0f) atomicAdd(&hist[__float_as_uint(f.z) >> 21], 1u); else ++zero_cnt;
        if (f.w > 0.0f) atomicAdd(&hist[__float_as_uint(f.w) >> 21], 1u); else ++zero_cnt;
    }
    for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS) {
        const float s = __ldg(&row_scores[g]);
        if (s > 0.0f)
            atomicAdd(&hist[__float_as_uint(s) >> 21], 1u);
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
        for (int base = 2048 - 32; base >= 0; base -= 32) {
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

    if (s_b_hi == 0u && s_zero_total == s_bucket_cnt) {
        if (tid == 0) {
            s_thresh = 0u;
            s_tie_rem = s_need;
            s_eq_total = s_bucket_cnt;
        }
        __syncthreads();
    } else {
        // Pass 2: middle 11 bits (bits 20..10) among elements matching s_b_hi.
        for (int i = tid; i < 2048; i += THREADS)
            hist[i] = 0;
        __syncthreads();

        const uint32_t b_hi = s_b_hi;
        if (b_hi > 0u) {
            for (int i4 = tid; i4 < vec4_n; i4 += THREADS) {
                const float4 f = __ldg(&row_v4[i4]);
                if (f.x > 0.0f) { const uint32_t u = __float_as_uint(f.x); if ((u >> 21) == b_hi) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u); }
                if (f.y > 0.0f) { const uint32_t u = __float_as_uint(f.y); if ((u >> 21) == b_hi) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u); }
                if (f.z > 0.0f) { const uint32_t u = __float_as_uint(f.z); if ((u >> 21) == b_hi) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u); }
                if (f.w > 0.0f) { const uint32_t u = __float_as_uint(f.w); if ((u >> 21) == b_hi) atomicAdd(&hist[(u >> 10) & 0x7ffu], 1u); }
            }
            for (int g = (vec4_n << 2) + tid; g < complete; g += THREADS) {
                const float s = __ldg(&row_scores[g]);
                if (s > 0.0f) {
                    const uint32_t bits = __float_as_uint(s);
                    if ((bits >> 21) == b_hi)
                        atomicAdd(&hist[(bits >> 10) & 0x7ffu], 1u);
                }
            }
        } else {
            uint32_t z2 = 0;
            for (int g = tid; g < complete; g += THREADS) {
                const float s = __ldg(&row_scores[g]);
                if (s > 0.0f) {
                    const uint32_t bits = __float_as_uint(s);
                    if ((bits >> 21) == 0u)
                        atomicAdd(&hist[(bits >> 10) & 0x7ffu], 1u);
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
            for (int base = 2048 - 32; base >= 0; base -= 32) {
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

        // Pass 3: low 10 bits (bits 9..0) among elements matching top 22 bits.
        for (int i = tid; i < 1024; i += THREADS)
            hist[i] = 0;
        __syncthreads();

        const uint32_t top22 = (s_b_hi << 11) | s_b_mid;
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
    const int tail_start = complete * pool;

    // Fast zero-barrier float4 collect + CUB radix sort emit (eliminates ~600 CTA barriers at 200K context!).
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
                    smem.emit.sel[idx] = g;
            } else if (u == thresh && want_ties > 0) {
                const uint32_t tidx = atomicAdd(&s_tie_cnt, 1u);
                if (tidx < 1024u)
                    smem.emit.ties[tidx] = g;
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
                int tie_keys[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k = tid + j * THREADS;
                    tie_keys[j] = (k < tie_cnt) ? smem.emit.ties[k] : 0x7fffffff;
                }
                IntSort(smem.emit.sort_temp).Sort(tie_keys);
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int rank = tid * 4 + j;
                    if (rank < want_ties && base_cnt + rank < top)
                        smem.emit.sel[base_cnt + rank] = tie_keys[j];
                }
            } else {
                for (int k = tid; k < want_ties && k < tie_cnt; k += THREADS) {
                    if (base_cnt + k < top)
                        smem.emit.sel[base_cnt + k] = smem.emit.ties[k];
                }
            }
            __syncthreads();
        }

        const int total_sel = (base_cnt + want_ties < top) ? (base_cnt + want_ties) : top;
        int sel_keys[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = tid + j * THREADS;
            sel_keys[j] = (k < total_sel) ? smem.emit.sel[k] : 0x7fffffff;
        }
        IntSort(smem.emit.sort_temp).Sort(sel_keys);
        __syncthreads();

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rank = tid * 4 + j;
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

    // Fallback Emit Pass when s_eq_total > 1024 (degenerate >1024 exact-tie input) or top > 1024.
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
#pragma unroll
            for (int w = 0; w < warp; ++w)
                eq_prefix += warp_eq_totals[w];
#pragma unroll
            for (int w = 0; w < 8; ++w)
                block_eq += warp_eq_totals[w];

            if (eq && (eq_prefix + __popc(eq_ballot & lane_mask)) < tie_rem)
                keep = true;
        }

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
        qsa_select_cells_kernel<<<rows, 256, 0, stream>>>(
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
                pooled_keys->type == GGML_TYPE_F16 && k_norm->type == GGML_TYPE_F32);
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

// High-throughput coalesced Sparse QSA Prefill (head_dim = 256, GQA = 8 or 12).
// cell_map sentinel protocol: -1 = unmarked (via 0xff memset), -2 = marked / overflow, >= 0 = staged slot.
__global__ void qsa_dedup_mark_kernel(const int *__restrict__ sel_ids,
                                      int *__restrict__ cell_map,
                                      int total_refs, int window) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total_refs) return;
    const int c = sel_ids[idx];
    if (c >= 0 && c < window) cell_map[c] = -2;
}

__global__ void qsa_dedup_compact_kernel(int *__restrict__ cell_map,
                                         int *__restrict__ unique_cells,
                                         int *__restrict__ unique_cnt,
                                         int window, int max_stage) {
    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int lane = int(threadIdx.x) & 31;
    const bool active = (c < window) && (cell_map[c] == -2);
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (!mask) return;
    const int count = __popc(mask);
    int base = 0;
    if (lane == 0) base = atomicAdd(unique_cnt, count);
    base = __shfl_sync(0xffffffffu, base, 0);
    if (active) {
        const int rank = __popc(mask & ((1u << lane) - 1u));
        const int slot = base + rank;
        if (slot < max_stage) {
            cell_map[c] = slot;
            unique_cells[slot] = c;
        }
    }
}

__global__ void qsa_dedup_gather_kv_kernel(const __half *__restrict__ k_src,
                                           const __half *__restrict__ v_src,
                                           const __half *__restrict__ k_hot,
                                           const __half *__restrict__ v_hot,
                                           int hot_cells, int hot_mask,
                                           const int *__restrict__ positions,
                                           int total_rows,
                                           __half *__restrict__ k_dst,
                                           __half *__restrict__ v_dst,
                                           const int *__restrict__ unique_cells,
                                           const int *__restrict__ unique_cnt,
                                           int max_stage, int kv_u4_stride) {
    const int total = unique_cnt ? *unique_cnt : max_stage;
    if (total <= 0 || total > max_stage) return;
    const int lane = int(threadIdx.x); // 0..kv_u4_stride-1 (64 threads for kv_heads=2, D=256)
    if (lane >= kv_u4_stride) return;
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
        const uint4 *ks = is_hot ? ks_hot : ks_cold;
        const uint4 *vs = is_hot ? vs_hot : vs_cold;
        const uint4 kv = __ldcs(ks + size_t(src_row) * kv_u4_stride + lane);
        const uint4 vv = __ldcs(vs + size_t(src_row) * kv_u4_stride + lane);
        __stcg(kd + size_t(slot) * kv_u4_stride + lane, kv);
        __stcg(vd + size_t(slot) * kv_u4_stride + lane, vv);
    }
}

__global__ void qsa_dedup_remap_sel_kernel(const int *__restrict__ sel_ids,
                                           const int *__restrict__ cell_map,
                                           const int *__restrict__ unique_cnt,
                                           int *__restrict__ remapped,
                                           int total_refs, int window, int max_stage) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= total_refs) return;
    const int c = sel_ids[idx];
    if (c < 0 || c >= window) {
        remapped[idx] = -1;
    } else if (*unique_cnt <= max_stage) {
        const int mapped = cell_map[c];
        remapped[idx] = (mapped >= 0) ? mapped : -1;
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

// High-throughput TensorCore FP16 Sparse QSA Prefill (head_dim=256, GQA=8|12, sm_80..sm_120).
// 1 CTA = 128 threads (4 warps) computes ALL GQA heads of 1 query row against KTile=32 KV rows per step
// using mma.sync.aligned.m16n8k16 for BOTH QK^T and PV, keeping O_acc in registers.
__device__ __forceinline__ void qsa_cp_async_16(void *smem_ptr, const void *gmem_ptr) {
#if __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
#endif
}

template <int GQA, bool AllowFallback>
__global__ void __launch_bounds__(128, 2) qsa_sparse_prefill_256(
        const float *__restrict__ q,
        const __half *__restrict__ k_cache,
        const __half *__restrict__ v_cache,
        const __half *__restrict__ k_fallback,
        const __half *__restrict__ v_fallback,
        const int *__restrict__ unique_cnt,
        int max_stage,
        const int *__restrict__ sel_ids,
        const int *__restrict__ positions,
        float *__restrict__ out,
        int kv_heads, int n_sel, float scale) {
    const bool use_fallback = AllowFallback && (unique_cnt && *unique_cnt > max_stage);
    if constexpr (AllowFallback) {
        if (use_fallback) {
            k_cache = k_fallback;
            v_cache = v_fallback;
        }
    }
    constexpr int D = 256;
    constexpr int DP = 256 + 8; // +8 halfs = 16B padding to eliminate bank conflicts
    constexpr int KTile = 32;

    const int kvh = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;        // 0..3
    const int lane = tid & 31;        // 0..31
    const int gid = lane >> 2;        // 0..7
    const int tid4 = lane & 3;        // 0..3
    const int heads = kv_heads * GQA;
    const size_t kv_stride_u4 = size_t(kv_heads) * (D / 8); // 32 uint4 per head
    const size_t kvh_u4_off = size_t(kvh) * (D / 8);

    __shared__ alignas(16) __half s_q[16][DP];       // 8.25 KB
    __shared__ alignas(16) __half s_k[KTile][DP];    // 16.5 KB
    __shared__ alignas(16) __half s_v[KTile][DP];    // 16.5 KB
    __shared__ alignas(16) float  s_scores[16][36];  // 2.3 KB
    __shared__ alignas(16) __half s_p[16][32];       // 1.0 KB
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int   s_cells[2][KTile];

    // Load Q[row, kvh*GQA + 0..GQA-1, 0..255] -> s_q[0..15][0..255] as prescaled FP16.
    for (int idx = tid; idx < 16 * (D / 2); idx += 128) {
        const int h = idx >> 7;        // 0..15
        const int d2 = (idx & 127) * 2;
        __half2 val = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
        if (h < GQA) {
            const float2 qf = *reinterpret_cast<const float2 *>(
                q + (size_t(row) * heads + kvh * GQA + h) * D + d2);
            val = __float22half2_rn(make_float2(qf.x * scale, qf.y * scale));
        }
        *reinterpret_cast<__half2 *>(&s_q[h][d2]) = val;
    }
    if (tid < 16) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }

    const int *row_sel = sel_ids ? (sel_ids + size_t(row) * n_sel) : nullptr;
    const int count = row_sel ? n_sel : (positions[row] + 1);
    const auto *k_u4 = reinterpret_cast<const uint4 *>(k_cache) + kvh_u4_off;
    const auto *v_u4 = reinterpret_cast<const uint4 *>(v_cache) + kvh_u4_off;

    // Preload cells[0] and issue cp.async for K[tile=0].
    if (tid < KTile) {
        s_cells[0][tid] = (tid < count) ? (row_sel ? row_sel[tid] : tid) : -1;
    }
    __syncthreads();

    auto issue_kv_async = [&](__half (&dst_buf)[KTile][DP], const uint4 *src_u4, const int *cells_arr) {
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int u = step * 128 + tid;
            const int r = u >> 5;   // 0..31
            const int c4 = u & 31;  // 0..31 (each = 8 halfs)
            const int cell = cells_arr[r];
            uint4 *smem_dst = reinterpret_cast<uint4 *>(&dst_buf[r][c4 * 8]);
            if (cell >= 0) {
                if constexpr (!AllowFallback) {
                    qsa_cp_async_16(smem_dst, src_u4 + size_t(cell) * kv_stride_u4 + c4);
                } else if (!use_fallback) {
                    qsa_cp_async_16(smem_dst, src_u4 + size_t(cell) * kv_stride_u4 + c4);
                } else {
                    *smem_dst = __ldcs(src_u4 + size_t(cell) * kv_stride_u4 + c4);
                }
            } else {
                *smem_dst = make_uint4(0, 0, 0, 0);
            }
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };

    if (count > 0) {
        issue_kv_async(s_k, k_u4, s_cells[0]);
    }

    // Each warp owns 64 columns of D=256 (8 tiles of N=8).
    float o_acc[8][4]{};
    int cur = 0;

    for (int base = 0; base < count; base += KTile) {
        const int nxt = cur ^ 1;
        const int next_base = base + KTile;

#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();

        // Issue V[base] async into s_v while QK^T MMA + online softmax execute!
        issue_kv_async(s_v, v_u4, s_cells[cur]);
        if (next_base < count && tid < KTile) {
            const int idx = next_base + tid;
            s_cells[nxt][tid] = (idx < count) ? (row_sel ? row_sel[idx] : idx) : -1;
        }

        // QK^T: Warp w computes S[0..15, w*8 .. w*8+7] via 16x mma.m16n8k16 with ldmatrix!
        float acc_s[4] = {0.f, 0.f, 0.f, 0.f};
        const int k0 = warp * 8;
        const int a_row = lane & 15;
        const int a_col_off = (lane >> 4) * 8;
        const int b_row = k0 + (lane & 7);
        const int b_col_off = ((lane >> 3) & 1) * 8;
#pragma unroll 4
        for (int k = 0; k < D; k += 16) {
            uint32_t a[4], b[2];
#if __CUDA_ARCH__ >= 800
            const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(&s_q[a_row][k + a_col_off]));
            const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&s_k[b_row][k + b_col_off]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(ap));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                         : "=r"(b[0]), "=r"(b[1]) : "r"(bp));
#else
            const __half *sq0 = &s_q[gid][2 * tid4];
            const __half *sq1 = &s_q[gid + 8][2 * tid4];
            const __half *sk0 = &s_k[k0 + gid][2 * tid4];
            a[0] = *reinterpret_cast<const uint32_t *>(sq0 + k);
            a[1] = *reinterpret_cast<const uint32_t *>(sq1 + k);
            a[2] = *reinterpret_cast<const uint32_t *>(sq0 + k + 8);
            a[3] = *reinterpret_cast<const uint32_t *>(sq1 + k + 8);
            b[0] = *reinterpret_cast<const uint32_t *>(sk0 + k);
            b[1] = *reinterpret_cast<const uint32_t *>(sk0 + k + 8);
#endif
            mma_m16n8k16_f16_f32(acc_s, a, b);
        }
        s_scores[gid][k0 + 2 * tid4]         = acc_s[0];
        s_scores[gid][k0 + 2 * tid4 + 1]     = acc_s[1];
        s_scores[gid + 8][k0 + 2 * tid4]     = acc_s[2];
        s_scores[gid + 8][k0 + 2 * tid4 + 1] = acc_s[3];
        __syncthreads();

        // Online softmax across 32 keys (warp w handles heads w, w+4, w+8).
        const bool valid_key = (s_cells[cur][lane] >= 0);
        for (int h = warp; h < 16; h += 4) {
            if (h < GQA) {
                const float val = valid_key ? s_scores[h][lane] : -1e30f;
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
            } else {
                s_p[h][lane] = __float2half_rn(0.0f);
            }
        }

        // Wait for V[base] to land in s_v (and s_p/s_alpha from softmax to be visible).
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();

        // Issue K[base+32] async into s_k while PV MMA executes!
        if (next_base < count) {
            issue_kv_async(s_k, k_u4, s_cells[nxt]);
        }

        // Rescale o_acc by s_alpha.
        const float a0 = s_alpha[gid];
        const float a1 = s_alpha[gid + 8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a0;
            o_acc[nt][1] *= a0;
            o_acc[nt][2] *= a1;
            o_acc[nt][3] *= a1;
        }

        // PV: O[0..15, warp*64 + nt*8 .. +7] += P[0..15, 0..31] @ V[0..31, warp*64 + nt*8 .. +7]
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
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b[2];
#if __CUDA_ARCH__ >= 800
                const unsigned bp = static_cast<unsigned>(__cvta_generic_to_shared(&s_v[v_row][warp * 64 + nt * 8]));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(bp));
#else
                const int d_col = warp * 64 + nt * 8 + gid;
                const __half2 v0 = __halves2half2(s_v[k + 2 * tid4][d_col],     s_v[k + 2 * tid4 + 1][d_col]);
                const __half2 v1 = __halves2half2(s_v[k + 2 * tid4 + 8][d_col], s_v[k + 2 * tid4 + 9][d_col]);
                b[0] = *reinterpret_cast<const uint32_t *>(&v0);
                b[1] = *reinterpret_cast<const uint32_t *>(&v1);
#endif
                mma_m16n8k16_f16_f32(o_acc[nt], a, b);
            }
        }
        cur = nxt;
    }

    // Normalize and write out[row, kvh*GQA + h, d].
    const float inv0 = (gid < GQA && s_l[gid] > 0.f) ? (1.0f / s_l[gid]) : 0.0f;
    const float inv1 = (gid + 8 < GQA && s_l[gid + 8] > 0.f) ? (1.0f / s_l[gid + 8]) : 0.0f;
    if (gid < GQA) {
        float *o0 = out + (size_t(row) * heads + kvh * GQA + gid) * D + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *reinterpret_cast<float2 *>(o0 + nt * 8 + 2 * tid4) =
                make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
        }
    }
    if (gid + 8 < GQA) {
        float *o1 = out + (size_t(row) * heads + kvh * GQA + gid + 8) * D + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *reinterpret_cast<float2 *>(o1 + nt * 8 + 2 * tid4) =
                make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
        }
    }
}

constexpr int kQsaDecodeSplits = 16;

// Split-K FlashDecoding for Sparse QSA Decode (n <= 16).
// Saturates all SMs with kv_heads * n * 16 CTAs.
template <int GQA>
__global__ void qsa_sparse_decode_split_256(const float *__restrict__ q,
                                            const __half *__restrict__ k_cache,
                                            const __half *__restrict__ v_cache,
                                            const __half *__restrict__ k_fallback,
                                            const __half *__restrict__ v_fallback,
                                            const __half *__restrict__ k_hot,
                                            const __half *__restrict__ v_hot,
                                            int hot_cells, int hot_mask,
                                            int total_rows, bool cold_is_mapped,
                                            const int *__restrict__ unique_cnt,
                                            int max_stage,
                                            const int *__restrict__ sel_ids,
                                            const int *__restrict__ positions,
                                            float *__restrict__ partial_buf,
                                            int kv_heads, int n_sel, float scale) {
    const bool fallback_to_cold = (unique_cnt && *unique_cnt > max_stage);
    if (fallback_to_cold) {
        k_cache = k_fallback;
        v_cache = v_fallback;
    }
    const bool use_direct_cold_mapped = cold_is_mapped && (k_cache == k_fallback || fallback_to_cold);
    constexpr int D = 256;
    constexpr int KBatch = GQA;
    const int kvh = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int sp  = int(blockIdx.z);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int qh = kvh * GQA + warp;
    const int heads = kv_heads * GQA;
    const size_t kv_stride_u4 = size_t(kv_heads) * (D / 8);
    const size_t kvh_u4_off = size_t(kvh) * (D / 8);

    const float *q_ptr = q + (size_t(row) * heads + qh) * D + lane * 8;
    const float4 q0 = *reinterpret_cast<const float4 *>(q_ptr);
    const float4 q1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
    float q_reg[8] = {q0.x * scale, q0.y * scale, q0.z * scale, q0.w * scale,
                      q1.x * scale, q1.y * scale, q1.z * scale, q1.w * scale};

    __shared__ uint4 s_k[2][KBatch][32];
    __shared__ uint4 s_v[2][KBatch][32];
    __shared__ int s_cells[2][KBatch];

    const int *row_sel = sel_ids ? (sel_ids + size_t(row) * n_sel) : nullptr;
    const int count = row_sel ? n_sel : (positions[row] + 1);
    const int chunk = (count + kQsaDecodeSplits - 1) / kQsaDecodeSplits;
    const int idx_begin = sp * chunk;
    const int idx_end = min(count, idx_begin + chunk);

    float m_val = -1e30f;
    float l_sum = 0.0f;
    float acc[8]{};

    const auto *k_u4 = reinterpret_cast<const uint4 *>(k_cache) + kvh_u4_off;
    const auto *v_u4 = reinterpret_cast<const uint4 *>(v_cache) + kvh_u4_off;
    const auto *k_hot_u4 = k_hot ? (reinterpret_cast<const uint4 *>(k_hot) + kvh_u4_off) : nullptr;
    const auto *v_hot_u4 = v_hot ? (reinterpret_cast<const uint4 *>(v_hot) + kvh_u4_off) : nullptr;
    const int max_pos = (k_hot_u4 && total_rows > 0) ? positions[total_rows - 1] : -1;
    const int hot_start = (k_hot_u4 && hot_cells > kQsaHotRollbackGuard && max_pos >= 0)
        ? max(0, max_pos + 1 - (hot_cells - kQsaHotRollbackGuard))
        : (max_pos + 1);

    auto issue_stage = [&](int stage, int base) {
        const int idx = base + warp;
        const int c_load = (idx < idx_end) ? (row_sel ? __ldg(row_sel + idx) : idx) : -1;
        if (lane == 0) s_cells[stage][warp] = c_load;
        if (c_load >= 0) {
            const bool is_hot = (k_hot_u4 != nullptr) && (c_load >= hot_start) && (c_load <= max_pos);
            const int src_row = is_hot ? (hot_mask ? (c_load & hot_mask) : (c_load % hot_cells)) : c_load;
            const uint4 *ks = is_hot ? k_hot_u4 : k_u4;
            const uint4 *vs = is_hot ? v_hot_u4 : v_u4;
            const size_t off = size_t(src_row) * kv_stride_u4 + lane;
#if __CUDA_ARCH__ >= 800
            if (is_hot || !use_direct_cold_mapped) {
                const unsigned dk = static_cast<unsigned>(__cvta_generic_to_shared(&s_k[stage][warp][lane]));
                const unsigned dv = static_cast<unsigned>(__cvta_generic_to_shared(&s_v[stage][warp][lane]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dk), "l"(ks + off) : "memory");
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dv), "l"(vs + off) : "memory");
            } else {
                s_k[stage][warp][lane] = __ldcs(ks + off);
                s_v[stage][warp][lane] = __ldcs(vs + off);
            }
#else
            s_k[stage][warp][lane] = __ldg(ks + off);
            s_v[stage][warp][lane] = __ldg(vs + off);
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
            const uint4 ku = s_k[stage][b][lane];
            const __half2 *kh2 = reinterpret_cast<const __half2 *>(&ku);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __half22float2(kh2[j]);
                dot = fmaf(q_reg[2 * j], kf.x, dot);
                dot = fmaf(q_reg[2 * j + 1], kf.y, dot);
            }
            dot = warp_reduce_sum<32>(dot);

            const float m_new = fmaxf(m_val, dot);
            const float alpha = __expf(m_val - m_new);
            const float p = __expf(dot - m_new);
            l_sum = l_sum * alpha + p;
            m_val = m_new;

            const uint4 vu = s_v[stage][b][lane];
            const __half2 *vh2 = reinterpret_cast<const __half2 *>(&vu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 vf = __half22float2(vh2[j]);
                acc[2 * j]     = fmaf(p, vf.x, acc[2 * j] * alpha);
                acc[2 * j + 1] = fmaf(p, vf.y, acc[2 * j + 1] * alpha);
            }
        }
        __syncthreads();
    }

    // Store per-(row, qh, sp) record: 256 floats of unnormalized acc + m + l_sum = 258 floats.
    float *rec = partial_buf + ((size_t(row) * heads + qh) * kQsaDecodeSplits + sp) * (D + 4);
    *reinterpret_cast<float4 *>(rec + lane * 8)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4 *>(rec + lane * 8 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        rec[D]     = m_val;
        rec[D + 1] = l_sum;
    }
}

__global__ void qsa_sparse_decode_reduce_256(const float *__restrict__ partial_buf,
                                             float *__restrict__ out,
                                             int heads) {
    constexpr int D = 256;
    const int qh = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int col = int(threadIdx.x); // 0..255
    const float *base = partial_buf + (size_t(row) * heads + qh) * kQsaDecodeSplits * (D + 4);

    float m_max = -1e30f;
#pragma unroll
    for (int sp = 0; sp < kQsaDecodeSplits; ++sp) {
        const float l_sp = base[sp * (D + 4) + D + 1];
        if (l_sp > 0.0f) m_max = fmaxf(m_max, base[sp * (D + 4) + D]);
    }
    float total_l = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kQsaDecodeSplits; ++sp) {
        const float l_sp = base[sp * (D + 4) + D + 1];
        if (l_sp > 0.0f) {
            const float w = __expf(base[sp * (D + 4) + D] - m_max);
            total_l += l_sp * w;
            sum = fmaf(base[sp * (D + 4) + col], w, sum);
        }
    }
    out[(size_t(row) * heads + qh) * D + col] = total_l > 0.0f ? (sum / total_l) : 0.0f;
}

static constexpr int kQsaMaxPrefillStage = 131072;
static constexpr int kQsaPrefillQueryTile = 128;

static size_t align16_floats(size_t n) { return (n + 3u) & ~size_t(3u); }

__global__ void qsa_f32_to_f16_vec2_kernel(const float *__restrict__ src,
                                           __half *__restrict__ dst,
                                           int n_half2) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n_half2) return;
    const float2 v = reinterpret_cast<const float2 *>(src)[i];
    reinterpret_cast<__half2 *>(dst)[i] = __float22half2_rn(v);
}

__global__ void qsa_relu_sum4_f16_vec4_kernel(const __half *__restrict__ raw_f16,
                                              float *__restrict__ out_f32,
                                              int groups, int rows) {
    const int row = int(blockIdx.y);
    const int g4 = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int g = g4 * 4;
    if (row >= rows || g >= groups) return;
    const size_t base = size_t(row) * 4 * groups + g;
    if ((groups & 3) == 0 && g + 3 < groups) {
        const uint2 ua = *reinterpret_cast<const uint2 *>(raw_f16 + base);
        const uint2 ub = *reinterpret_cast<const uint2 *>(raw_f16 + base + size_t(groups));
        const uint2 uc = *reinterpret_cast<const uint2 *>(raw_f16 + base + size_t(groups) * 2);
        const uint2 ud = *reinterpret_cast<const uint2 *>(raw_f16 + base + size_t(groups) * 3);
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2 *>(&ua.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2 *>(&ua.y));
        const float2 b0 = __half22float2(*reinterpret_cast<const __half2 *>(&ub.x));
        const float2 b1 = __half22float2(*reinterpret_cast<const __half2 *>(&ub.y));
        const float2 c0 = __half22float2(*reinterpret_cast<const __half2 *>(&uc.x));
        const float2 c1 = __half22float2(*reinterpret_cast<const __half2 *>(&uc.y));
        const float2 d0 = __half22float2(*reinterpret_cast<const __half2 *>(&ud.x));
        const float2 d1 = __half22float2(*reinterpret_cast<const __half2 *>(&ud.y));
        float4 s;
        s.x = fmaxf(a0.x, 0.0f) + fmaxf(b0.x, 0.0f) + fmaxf(c0.x, 0.0f) + fmaxf(d0.x, 0.0f);
        s.y = fmaxf(a0.y, 0.0f) + fmaxf(b0.y, 0.0f) + fmaxf(c0.y, 0.0f) + fmaxf(d0.y, 0.0f);
        s.z = fmaxf(a1.x, 0.0f) + fmaxf(b1.x, 0.0f) + fmaxf(c1.x, 0.0f) + fmaxf(d1.x, 0.0f);
        s.w = fmaxf(a1.y, 0.0f) + fmaxf(b1.y, 0.0f) + fmaxf(c1.y, 0.0f) + fmaxf(d1.y, 0.0f);
        *reinterpret_cast<float4 *>(out_f32 + size_t(row) * groups + g) = s;
    } else {
        for (int k = 0; k < 4 && g + k < groups; ++k) {
            const size_t p = base + k;
            out_f32[size_t(row) * groups + g + k] =
                fmaxf(__half2float(raw_f16[p]), 0.0f) +
                fmaxf(__half2float(raw_f16[p + size_t(groups)]), 0.0f) +
                fmaxf(__half2float(raw_f16[p + size_t(groups) * 2]), 0.0f) +
                fmaxf(__half2float(raw_f16[p + size_t(groups) * 3]), 0.0f);
        }
    }
}

static int qsa_select_tile_rows(int groups, int rows) {
    // Keep raw_f16 (groups * 4 * tile * 2B) + sum_f32 (groups * tile * 4B) = groups * tile * 12B <= ~128 MiB.
    int tile = 128;
    while (tile > 32 && int64_t(groups) * int64_t(tile) * 12 > (128ll << 20)) tile /= 2;
    return std::min(rows, tile);
}

void launch_qsa_select_tiled(ggml_tensor *out, cudaStream_t stream, void *ctx_ptr) {
    const auto *pooled = out->src[0];
    const auto *q_f32  = out->src[1];
    const auto *pos    = out->src[2];
    const int d        = int(pooled->ne[0]);
    const int groups   = int(pooled->ne[1]);
    const int heads    = out->op_params[4];
    const int pool     = out->op_params[5];
    const int top      = out->op_params[6];
    const int rows     = out->op_params[7];
    const int n_sel    = top * pool + (pool - 1);
    const int tile_max = qsa_select_tile_rows(groups, rows);

    auto *out_i32 = static_cast<int32_t *>(out->data);
    size_t off_f32 = align16_floats(size_t(n_sel) * rows);
    auto *q_f16 = reinterpret_cast<__half *>(out_i32 + off_f32);
    off_f32 += align16_floats((size_t(d) * heads * rows + 1) / 2);
    auto *raw_f16 = reinterpret_cast<__half *>(out_i32 + off_f32);
    off_f32 += align16_floats((size_t(groups) * heads * tile_max + 1) / 2);
    auto *sum_f32 = reinterpret_cast<float *>(out_i32 + off_f32);

    const int q_half2 = (d * heads * rows) >> 1;
    qsa_f32_to_f16_vec2_kernel<<<(q_half2 + 255) / 256, 256, 0, stream>>>(
        static_cast<const float *>(q_f32->data), q_f16, q_half2);

    auto *cuda_ctx = static_cast<ggml_backend_cuda_context *>(ctx_ptr);
    cublasHandle_t handle = cuda_ctx->cublas_handle();
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const auto *pooled_ptr = static_cast<const __half *>(pooled->data);
    const auto *pos_ptr = static_cast<const int *>(pos->data);

    for (int first = 0; first < rows; first += tile_max) {
        const int cur = std::min(tile_max, rows - first);
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            groups, heads * cur, d,
            &alpha,
            pooled_ptr, CUDA_R_16F, d,
            q_f16 + size_t(first) * heads * d, CUDA_R_16F, d,
            &beta,
            raw_f16, CUDA_R_16F, groups,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx failed in qsa_select_tiled");

        const int g4_count = (groups + 3) / 4;
        qsa_relu_sum4_f16_vec4_kernel<<<dim3((g4_count + 255) / 256, cur), 256, 0, stream>>>(
            raw_f16, sum_f32, groups, cur);

        int32_t *dst_tile = out_i32 + size_t(first) * n_sel;
        const int *pos_tile = pos_ptr + first;
        if (groups <= 1024 && top <= 1024) {
            qsa_select_cells_cub_kernel<4><<<cur, 256, 0, stream>>>(
                sum_f32, groups, pos_tile, dst_tile, n_sel, pool, top);
        } else if (groups <= 2048 && top <= 2048) {
            qsa_select_cells_cub_kernel<8><<<cur, 256, 0, stream>>>(
                sum_f32, groups, pos_tile, dst_tile, n_sel, pool, top);
        } else if (groups <= 3072 && top <= 3072) {
            qsa_select_cells_cub_kernel<12><<<cur, 256, 0, stream>>>(
                sum_f32, groups, pos_tile, dst_tile, n_sel, pool, top);
        } else {
            qsa_select_cells_kernel<<<cur, 256, 0, stream>>>(
                sum_f32, groups, pos_tile, dst_tile, n_sel, pool, top);
        }
    }
    check_cuda(cudaPeekAtLastError(), "qsa_cuda_select_tiled");
}

void launch_qsa_sparse_attn(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *q = out->src[0];
    const auto *k_src = out->src[1];
    const auto *v_src = out->src[2];
    const auto *positions = out->src[3];

    const void *k_ov = nullptr, *v_ov = nullptr;
    std::memcpy(&k_ov, out->op_params + 4, sizeof(void *));
    std::memcpy(&v_ov, out->op_params + 6, sizeof(void *));
    const int packed_dims = out->op_params[14];
    const int kv_heads = packed_dims & 0x3f;
    const bool has_sel = (packed_dims & 0x40) != 0;
    const bool has_hot = (packed_dims & 0x80) != 0;
    const int window = (packed_dims >> 8) & 0xffffff;
    int sidx = 4;
    const auto *sel_ids = has_sel ? out->src[sidx++] : nullptr;
    const auto *k_hot_t = has_hot ? out->src[sidx++] : nullptr;
    const auto *v_hot_t = has_hot ? out->src[sidx++] : nullptr;

    const int head_dim = 256;
    const int heads = int(q->ne[1]);
    const int rows = int(q->ne[2]);
    const int gqa = heads / kv_heads;
    const int n_sel = sel_ids ? int(sel_ids->ne[0]) : 0;
    float scale = 0.0625f;
    std::memcpy(&scale, out->op_params + 15, sizeof(float));

    const auto *k_raw = static_cast<const __half *>(k_ov ? k_ov : k_src->data);
    const auto *v_raw = static_cast<const __half *>(v_ov ? v_ov : v_src->data);
    const auto *k_hot = k_hot_t ? static_cast<const __half *>(k_hot_t->data) : nullptr;
    const auto *v_hot = v_hot_t ? static_cast<const __half *>(v_hot_t->data) : nullptr;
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

    const __half *k_use = all_hot_guaranteed ? k_hot : k_raw;
    const __half *v_use = all_hot_guaranteed ? v_hot : v_raw;
    const __half *k_hot_decode = (!all_hot_guaranteed && k_ov != nullptr && rows == 1) ? k_hot : nullptr;
    const __half *v_hot_decode = (!all_hot_guaranteed && k_ov != nullptr && rows == 1) ? v_hot : nullptr;
    const bool cold_is_mapped = (k_ov != nullptr) && !all_hot_guaranteed;
    const int *sel_use = sel_ptr;
    const int *d_ucnt = nullptr;
    int max_stage = 0;

    if (k_ov != nullptr && !all_hot_guaranteed && window > 0 && sel_ptr != nullptr && rows > 16) {
        // Tile prefill queries into 128-row batches so unique KV cells stay within VRAM stage cap.
        size_t off = align16_floats(out_floats + dec_floats);
        const int kv_u4_stride = kv_heads * (head_dim / 8);
        max_stage = std::min(window, kQsaMaxPrefillStage);
        int *ucnt = reinterpret_cast<int *>(out_ptr + off); off += 4;
        int *cell_map = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(window));
        int *unique_cells = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(max_stage));
        int *remapped = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(std::min(rows, kQsaPrefillQueryTile)) * n_sel);
        auto *k_stage = reinterpret_cast<__half *>(out_ptr + off);
        off += align16_floats((size_t(max_stage) * kv_heads * head_dim + 1) / 2);
        auto *v_stage = reinterpret_cast<__half *>(out_ptr + off);

        for (int r0 = 0; r0 < rows; r0 += kQsaPrefillQueryTile) {
            const int cur_rows = std::min(kQsaPrefillQueryTile, rows - r0);
            const int total_refs = cur_rows * n_sel;
            const int *sel_tile = sel_ptr + size_t(r0) * n_sel;
            cudaMemsetAsync(ucnt, 0, sizeof(int), stream);
            cudaMemsetAsync(cell_map, 0xff, size_t(window) * sizeof(int), stream);
            qsa_dedup_mark_kernel<<<(total_refs + 255) / 256, 256, 0, stream>>>(
                sel_tile, cell_map, total_refs, window);
            qsa_dedup_compact_kernel<<<(window + 255) / 256, 256, 0, stream>>>(
                cell_map, unique_cells, ucnt, window, max_stage);
            const int g_blocks = std::min(max_stage, 2048);
            // Pass full batch pos_ptr + rows so hot_start reflects the post-write ring tail.
            qsa_dedup_gather_kv_kernel<<<g_blocks, kv_u4_stride, 0, stream>>>(
                k_raw, v_raw, k_hot, v_hot, hot_cells, hot_mask, pos_ptr, rows,
                k_stage, v_stage, unique_cells, ucnt, max_stage, kv_u4_stride);
            qsa_dedup_remap_sel_kernel<<<(total_refs + 255) / 256, 256, 0, stream>>>(
                sel_tile, cell_map, ucnt, remapped, total_refs, window, max_stage);

            const float *q_tile = q_ptr + size_t(r0) * heads * head_dim;
            float *o_tile = out_ptr + size_t(r0) * heads * head_dim;
            const int *p_tile = pos_ptr + r0;
            if (gqa == 8) {
                qsa_sparse_prefill_256<8, true><<<dim3(kv_heads, cur_rows), 128, 0, stream>>>(
                    q_tile, k_stage, v_stage, k_raw, v_raw, ucnt, max_stage, remapped, p_tile, o_tile, kv_heads, n_sel, scale);
            } else {
                qsa_sparse_prefill_256<12, true><<<dim3(kv_heads, cur_rows), 128, 0, stream>>>(
                    q_tile, k_stage, v_stage, k_raw, v_raw, ucnt, max_stage, remapped, p_tile, o_tile, kv_heads, n_sel, scale);
            }
        }
        check_cuda(cudaPeekAtLastError(), "qsa_cuda_sparse_attn");
        return;
    }

    if (k_ov != nullptr && !all_hot_guaranteed && window > 0 && rows > 1) {
        size_t off = align16_floats(out_floats + dec_floats);
        const int kv_u4_stride = kv_heads * (head_dim / 8); // 64 for kv_heads=2, D=256
        if (sel_ptr != nullptr) {
            max_stage = std::min(window, rows * n_sel);
            int *ucnt = reinterpret_cast<int *>(out_ptr + off); off += 4;
            int *cell_map = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(window));
            int *unique_cells = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(max_stage));
            int *remapped = reinterpret_cast<int *>(out_ptr + off); off += align16_floats(size_t(rows) * n_sel);
            auto *k_stage = reinterpret_cast<__half *>(out_ptr + off);
            off += align16_floats((size_t(max_stage) * kv_heads * head_dim + 1) / 2);
            auto *v_stage = reinterpret_cast<__half *>(out_ptr + off);

            const int total_refs = rows * n_sel;
            cudaMemsetAsync(ucnt, 0, sizeof(int), stream);
            cudaMemsetAsync(cell_map, 0xff, size_t(window) * sizeof(int), stream);
            qsa_dedup_mark_kernel<<<(total_refs + 255) / 256, 256, 0, stream>>>(
                sel_ptr, cell_map, total_refs, window);
            qsa_dedup_compact_kernel<<<(window + 255) / 256, 256, 0, stream>>>(
                cell_map, unique_cells, ucnt, window, max_stage);
            const int g_blocks = std::min(max_stage, 2048);
            qsa_dedup_gather_kv_kernel<<<g_blocks, kv_u4_stride, 0, stream>>>(
                k_raw, v_raw, k_hot, v_hot, hot_cells, hot_mask, pos_ptr, rows,
                k_stage, v_stage, unique_cells, ucnt, max_stage, kv_u4_stride);
            qsa_dedup_remap_sel_kernel<<<(total_refs + 255) / 256, 256, 0, stream>>>(
                sel_ptr, cell_map, ucnt, remapped, total_refs, window, max_stage);
            k_use = k_stage;
            v_use = v_stage;
            sel_use = remapped;
            d_ucnt = ucnt;
        } else {
            // Dense prefix (window <= 2048): stage all `window` cells into VRAM once (hot-first)!
            max_stage = window;
            auto *k_stage = reinterpret_cast<__half *>(out_ptr + off);
            off += align16_floats((size_t(max_stage) * kv_heads * head_dim + 1) / 2);
            auto *v_stage = reinterpret_cast<__half *>(out_ptr + off);
            const int g_blocks = std::min(max_stage, 1024);
            qsa_dedup_gather_kv_kernel<<<g_blocks, kv_u4_stride, 0, stream>>>(
                k_raw, v_raw, k_hot, v_hot, hot_cells, hot_mask, pos_ptr, rows,
                k_stage, v_stage, nullptr, nullptr, max_stage, kv_u4_stride);
            k_use = k_stage;
            v_use = v_stage;
        }
    }

    if (rows <= 16) {
        if (gqa == 8) {
            qsa_sparse_decode_split_256<8><<<dim3(kv_heads, rows, kQsaDecodeSplits), 8 * 32, 0, stream>>>(
                q_ptr, k_use, v_use, k_raw, v_raw, k_hot_decode, v_hot_decode, hot_cells, hot_mask,
                rows, cold_is_mapped, d_ucnt, max_stage, sel_use, pos_ptr, partial, kv_heads, n_sel, scale);
        } else {
            qsa_sparse_decode_split_256<12><<<dim3(kv_heads, rows, kQsaDecodeSplits), 12 * 32, 0, stream>>>(
                q_ptr, k_use, v_use, k_raw, v_raw, k_hot_decode, v_hot_decode, hot_cells, hot_mask,
                rows, cold_is_mapped, d_ucnt, max_stage, sel_use, pos_ptr, partial, kv_heads, n_sel, scale);
        }
        qsa_sparse_decode_reduce_256<<<dim3(heads, rows), 256, 0, stream>>>(partial, out_ptr, heads);
    } else {
        if (gqa == 8) {
            if (d_ucnt)
                qsa_sparse_prefill_256<8, true><<<dim3(kv_heads, rows), 128, 0, stream>>>(
                    q_ptr, k_use, v_use, k_raw, v_raw, d_ucnt, max_stage, sel_use, pos_ptr, out_ptr, kv_heads, n_sel, scale);
            else
                qsa_sparse_prefill_256<8, false><<<dim3(kv_heads, rows), 128, 0, stream>>>(
                    q_ptr, k_use, v_use, k_raw, v_raw, d_ucnt, max_stage, sel_use, pos_ptr, out_ptr, kv_heads, n_sel, scale);
        } else {
            if (d_ucnt)
                qsa_sparse_prefill_256<12, true><<<dim3(kv_heads, rows), 128, 0, stream>>>(
                    q_ptr, k_use, v_use, k_raw, v_raw, d_ucnt, max_stage, sel_use, pos_ptr, out_ptr, kv_heads, n_sel, scale);
            else
                qsa_sparse_prefill_256<12, false><<<dim3(kv_heads, rows), 128, 0, stream>>>(
                    q_ptr, k_use, v_use, k_raw, v_raw, d_ucnt, max_stage, sel_use, pos_ptr, out_ptr, kv_heads, n_sel, scale);
        }
    }
    check_cuda(cudaPeekAtLastError(), "qsa_cuda_sparse_attn");
}

} // namespace

Tensor *qsa_cuda_write_kv_mapped(ggml_context *c, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                 void *k_dev_ptr, void *v_dev_ptr, int kv_stride_elems,
                                 Tensor *k_gpu_hot, Tensor *v_gpu_hot) {
    GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
    if (!ggml_is_contiguous(k_cur)) k_cur = ggml_cont(c, k_cur);
    if (!ggml_is_contiguous(v_cur)) v_cur = ggml_cont(c, v_cur);
    const bool has_hot = (k_gpu_hot != nullptr && v_gpu_hot != nullptr);
    Tensor *args[]{k_cur, v_cur, positions, k_gpu_hot, v_gpu_hot};
    const int n_args = has_hot ? 5 : 3;
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, n_args, require_cuda_op, 1, nullptr);
    std::memcpy(node->op_params + 4, &k_dev_ptr, sizeof(void *));
    std::memcpy(node->op_params + 6, &v_dev_ptr, sizeof(void *));
    node->op_params[14] = kv_stride_elems;
    node->op_params[15] = int(k_cur->ne[2]);
    qwenedge_cuda_attach(node, [](ggml_tensor *t, cudaStream_t stream, void *) {
        void *k_dev = nullptr, *v_dev = nullptr;
        std::memcpy(&k_dev, t->op_params + 4, sizeof(void *));
        std::memcpy(&v_dev, t->op_params + 6, sizeof(void *));
        const int elems = t->op_params[14], rows = t->op_params[15];
        const int half2_elems = elems >> 1;
        auto *k_hot_t = t->src[3];
        auto *v_hot_t = t->src[4];
        __half *k_hot = k_hot_t ? static_cast<__half *>(k_hot_t->data) : nullptr;
        __half *v_hot = v_hot_t ? static_cast<__half *>(v_hot_t->data) : nullptr;
        const int hot_cells = k_hot_t ? int(k_hot_t->ne[1]) : 0;
        const int hot_mask = (hot_cells > 0 && (hot_cells & (hot_cells - 1)) == 0) ? (hot_cells - 1) : 0;
        qsa_write_kv_mapped_kernel<<<dim3((half2_elems + 127) / 128, rows), 128, 0, stream>>>(
            static_cast<const float *>(t->src[0]->data),
            static_cast<const float *>(t->src[1]->data),
            static_cast<const int *>(t->src[2]->data),
            static_cast<__half *>(k_dev),
            static_cast<__half *>(v_dev),
            k_hot, v_hot, hot_cells, hot_mask, elems, rows);
        check_cuda(cudaPeekAtLastError(), "qsa_write_kv_mapped");
    }, nullptr);
    ggml_set_name(node, "qsa_write_kv_mapped");
    return node;
}

Tensor *qsa_cuda_sparse_attn(ggml_context *c, Tensor *q, Tensor *k_src_or_dep, Tensor *v_src_or_null,
                             Tensor *sel_ids_or_null, Tensor *positions,
                             const void *k_dev_override, const void *v_dev_override,
                             int kv_heads, int head_dim, int window, float scale,
                             Tensor *k_gpu_hot, Tensor *v_gpu_hot) {
    GGML_ASSERT(q->type == GGML_TYPE_F32 && head_dim == 256 && kv_heads > 0 && kv_heads < 64 && window < (1 << 24));
    if (!ggml_is_contiguous(q)) q = ggml_cont(c, q);
    const int heads = int(q->ne[1]), rows = int(q->ne[2]);
    const int n_sel = sel_ids_or_null ? int(sel_ids_or_null->ne[0]) : 0;
    const bool has_sel = (sel_ids_or_null != nullptr);
    const bool has_hot = (k_gpu_hot != nullptr && v_gpu_hot != nullptr);
    const int hot_cells = has_hot ? int(k_gpu_hot->ne[1]) : 0;
    const bool all_hot_guaranteed = (k_dev_override != nullptr) && has_hot &&
                                    (hot_cells > kQsaHotRollbackGuard) &&
                                    (window > 0) && (window <= hot_cells - kQsaHotRollbackGuard);
    const size_t out_floats = size_t(head_dim) * heads * rows;
    const size_t dec_floats = rows <= 16 ? size_t(kQsaDecodeSplits) * (head_dim + 4) * heads * rows : 0;
    size_t total_floats = out_floats + dec_floats;
    if (k_dev_override != nullptr && !all_hot_guaranteed && window > 0 && rows > 1) {
        total_floats = align16_floats(total_floats);
        if (has_sel) {
            const int max_stage = rows <= 16 ? std::min(window, rows * n_sel)
                                             : std::min(window, kQsaMaxPrefillStage);
            total_floats += 4;
            total_floats += align16_floats(size_t(window));
            total_floats += align16_floats(size_t(max_stage));
            const int remap_rows = rows <= 16 ? rows : std::min(rows, kQsaPrefillQueryTile);
            total_floats += align16_floats(size_t(remap_rows) * n_sel);
            total_floats += 2 * align16_floats((size_t(max_stage) * kv_heads * head_dim + 1) / 2);
        } else {
            total_floats += 2 * align16_floats((size_t(window) * kv_heads * head_dim + 1) / 2);
        }
    }
    Tensor *v_arg = v_src_or_null ? v_src_or_null : k_src_or_dep;
    Tensor *args[7]{q, k_src_or_dep, v_arg, positions, nullptr, nullptr, nullptr};
    int n_args = 4;
    if (has_sel) args[n_args++] = sel_ids_or_null;
    if (has_hot) {
        args[n_args++] = k_gpu_hot;
        args[n_args++] = v_gpu_hot;
    }
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(total_floats), 1, 1, 1,
                                args, n_args, require_cuda_op, 1, nullptr);
    std::memcpy(node->op_params + 4, &k_dev_override, sizeof(void *));
    std::memcpy(node->op_params + 6, &v_dev_override, sizeof(void *));
    node->op_params[14] = (kv_heads & 0x3f) | (has_sel ? 0x40 : 0) | (has_hot ? 0x80 : 0) | ((window & 0xffffff) << 8);
    std::memcpy(node->op_params + 15, &scale, sizeof(float));
    qwenedge_cuda_attach(node, launch_qsa_sparse_attn, nullptr);
    ggml_set_name(node, "qsa_sparse_attn");
    return ggml_view_3d(c, node, head_dim, heads, rows,
                        size_t(head_dim) * sizeof(float),
                        size_t(head_dim) * heads * sizeof(float), 0);
}

Tensor *qsa_cuda_select_tiled(ggml_context *c, ggml_backend_t backend, Tensor *pooled_f16, Tensor *q_f32,
                              Tensor *positions, Tensor *index_dep,
                              int heads, int pool, int top) {
    GGML_ASSERT(backend != nullptr && pooled_f16->type == GGML_TYPE_F16 && q_f32->type == GGML_TYPE_F32 && heads == 4);
    if (!ggml_is_contiguous(q_f32)) q_f32 = ggml_cont(c, q_f32);
    auto *cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    // Ensure the GGML CUDA backend's cuBLAS handle is initialized on host before any CUDA Graph capture.
    (void)cuda_ctx->cublas_handle();
    const int d = int(pooled_f16->ne[0]);
    const int groups = int(pooled_f16->ne[1]);
    const int rows = int(q_f32->ne[1]) / heads;
    const int n_sel = top * pool + (pool - 1);
    const int tile_max = qsa_select_tile_rows(groups, rows);

    size_t total_i32 = align16_floats(size_t(n_sel) * rows);
    total_i32 += align16_floats((size_t(d) * heads * rows + 1) / 2);
    total_i32 += align16_floats((size_t(groups) * heads * tile_max + 1) / 2);
    total_i32 += align16_floats(size_t(groups) * tile_max);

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

} // namespace qwenedge::native
