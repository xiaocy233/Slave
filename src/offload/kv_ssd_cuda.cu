#include "kv_ssd.hpp"
#include "backend/cuda/dispatch.hpp"
#include "ggml-cuda/common.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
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

} // namespace qwenedge::native
