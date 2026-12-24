#include "../pdl.cuh"
#include "backend/cuda/dispatch.hpp"
#include "router.hpp"
#include "iq_moe.h"
#include <cuda_runtime.h>

namespace qwenedge::native {
namespace {

template <bool Sum> __device__ __forceinline__ float warp_reduce(float x) {
    for (int delta = 16; delta; delta /= 2) {
        float peer = __shfl_xor_sync(0xffffffffu, x, delta);
        if constexpr (Sum)
            x += peer;
        else
            x = fmaxf(x, peer);
    }
    return x;
}

template <bool Sum, int Experts> __device__ __forceinline__ float block_reduce(float x, float *scratch) {
    int lane = threadIdx.x % 32;
    x = warp_reduce<Sum>(x);
    if (lane == 0)
        scratch[threadIdx.x / 32] = x;
    __syncthreads();
    return warp_reduce<Sum>(lane < Experts / 32 ? scratch[lane] : (Sum ? 0.f : -INFINITY));
}

// A single warp selects the top-K in registers. For tied selected
// probabilities GGML's strict bitonic exchanges can permute equal IDs.
// Only this rare case walks the same exchange network.
template <int Experts, int Used>
__global__ void route_kernel(const float *logits, int *ids, float *weights, int stride) {
    int tid = threadIdx.x, row = blockIdx.x, lane = tid % 32;
    __shared__ float scratch[Experts / 32], prob[Experts];
    __shared__ int winner[Used], order[Experts];
    float x = logits[row * stride + tid];
    const float m = block_reduce<false, Experts>(x, scratch);
    const float expval = expf(x - m);
    __syncthreads();
    const float sum = block_reduce<true, Experts>(expval, scratch);
    const float p = expval * (1.f / sum);
    prob[tid] = p;
    __syncthreads();

    if (tid < 32) {
        float values[Experts / 32];
#pragma unroll
        for (int i = 0; i < Experts / 32; ++i)
            values[i] = prob[32 * i + lane];
#pragma unroll
        for (int k = 0; k < Used; ++k) {
            float best = values[0];
            int slot = 0;
#pragma unroll
            for (int i = 1; i < Experts / 32; ++i)
                if (values[i] > best) {
                    best = values[i];
                    slot = i;
                }
            const float row_best = warp_reduce<false>(best);
            const unsigned int mask = __ballot_sync(0xffffffffu, best == row_best);
            const int chosen = mask ? __ffs(mask) - 1 : 0;
            if (lane == chosen) {
                winner[k] = 32 * slot + lane;
                values[slot] = -INFINITY;
            }
        }
    }
    __syncthreads();
    bool tie = !isfinite(p);
#pragma unroll
    for (int k = 0; k < Used; ++k)
        tie |= (p == prob[winner[k]] && tid != winner[k]);
    if (__syncthreads_or(tie)) {
        order[tid] = tid;
        __syncthreads();
        for (int span = 2; span <= Experts; span *= 2)
            for (int distance = span / 2; distance; distance /= 2) {
                const int other = tid ^ distance;
                if (other > tid) {
                    int a = order[tid], b = order[other];
                    if (tid & span ? prob[a] > prob[b] : prob[a] < prob[b]) {
                        order[tid] = b;
                        order[other] = a;
                    }
                }
                __syncthreads();
            }
        if (tid < Used)
            winner[tid] = order[tid];
        __syncthreads();
    }
    if (tid < 32) {
        const float value = lane < Used ? prob[winner[lane]] : 0.f;
        const float norm = fmaxf(warp_reduce<true>(value), 6.103515625e-5f);
        if (lane < Used) {
            ids[row * Used + lane] = winner[lane];
            weights[row * Used + lane] = value / norm;
        }
    }
}

void launch(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *ids = static_cast<int *>(out->data);
    const int k = int(out->ne[0]);
    const int n_exp = int(out->src[0]->ne[0]);
    auto *scores = reinterpret_cast<float *>(ids + size_t(k) * out->ne[1]);
    const auto *logits = static_cast<const float *>(out->src[0]->data);
    const int stride = int(out->src[0]->nb[1] / 4);
    if (n_exp == 512 && k == 10)
        route_kernel<512, 10><<<unsigned(out->ne[1]), 512, 0, stream>>>(logits, ids, scores, stride);
    else
        route_kernel<256, 8><<<unsigned(out->ne[1]), 256, 0, stream>>>(logits, ids, scores, stride);
}

// Keep the reference float2 loads, FMA order and two-level 256-thread
// reduction. Four causal verification rows share each router weight load.
__global__ void project_router_four(const float2 *weights, const float2 *inputs,
                                    float *out, int rows, int stride) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr int pairs = 1024;
    const float2 *w = weights + size_t(blockIdx.x) * pairs;
    float sums[4]{};
#pragma unroll
    for (int j = 0; j < pairs; j += 256) {
        const auto a = w[j + tid];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const auto x = inputs[t * stride + j + tid];
            sums[t] = fmaf(a.x, x.x, sums[t]);
            sums[t] = fmaf(a.y, x.y, sums[t]);
        }
    }
    __shared__ float partial[4][8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float v = warp_reduce<true>(sums[t]);
        if (lane == 0) partial[t][warp] = v;
    }
    __syncthreads();
    if (warp < 4) {
        float v = warp_reduce<true>(lane < 8 ? partial[warp][lane] : 0.f);
        if (lane == 0) out[warp * rows + blockIdx.x] = v;
    }
}
void invalid(ggml_tensor *, int, int, void *) { GGML_ABORT("route256x8 requires CUDA"); }
} // namespace

ggml_tensor *router_projection_four(ggml_context *c, ggml_tensor *weight, ggml_tensor *x) {
    ggml_tensor *inputs[]{weight, x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], 4, 1, 1, inputs, 2, invalid, 1, nullptr);
    qwenedge_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        project_router_four<<<unsigned(t->ne[0]), 256, 0, stream>>>(static_cast<const float2 *>(t->src[0]->data),
            static_cast<const float2 *>(t->src[1]->data), static_cast<float *>(t->data),
            int(t->ne[0]), int(t->src[1]->nb[1] / sizeof(float2)));
    }, nullptr);
    return out;
}
bool supports_fused_route(const ggml_tensor *logits, int top_k) {
    return ((top_k == 8 && logits->ne[0] == 256) || (top_k == 10 && logits->ne[0] == 512)) &&
           ggml_is_matrix(logits) && logits->type == GGML_TYPE_F32 && logits->nb[0] == sizeof(float);
}
ggml_tensor *route256x8(ggml_context *c, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights) {
    const int k = logits->ne[0] == 512 ? 10 : 8;
    GGML_ASSERT(supports_fused_route(logits, k));
    ggml_tensor *inputs[]{logits};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, k, logits->ne[1], 2, 1, inputs, 1, invalid, 1, nullptr);
    qwenedge_cuda_attach(out, launch, nullptr);
    ggml_set_name(out, k == 10 ? "route512x10" : "route256x8");
    ids = ggml_view_2d(c, out, k, logits->ne[1], out->nb[1], 0);
    static_assert(sizeof(int32_t) == sizeof(float));
    ids->type = GGML_TYPE_I32;
    weights = ggml_view_2d(c, out, k, logits->ne[1], out->nb[1], out->nb[2]);
    return out;
}
ggml_tensor *draft_q4_experts(ggml_context *c, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
                              ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights, ggml_tensor *shared) {
    ggml_tensor *gate_inputs[]{gate, up, x, ids};
    const int64_t block_bytes = x->ne[0] / (2048 / 32);
    auto *mid = ggml_custom_4d(c, GGML_TYPE_I8, 16 * block_bytes, 8, 1, 1, gate_inputs, 4, invalid, 1, nullptr);
    qwenedge_cuda_attach(mid, [](ggml_tensor *t, cudaStream_t stream, void *) {
        if (run_draft_q4_gate(t->src[0]->data, t->src[1]->data, t->src[2]->data,
                              static_cast<const int *>(t->src[3]->data), t->data, stream) != cudaSuccess)
            GGML_ABORT("Q4 draft gate/up failed");
    }, nullptr);
    ggml_tensor *down_inputs[]{mid, down, ids, weights, shared};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, 2048, 1, 1, 1, down_inputs, 5, invalid, 1, nullptr);
    qwenedge_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        if (run_draft_q4_down(t->src[1]->data, t->src[0]->data, static_cast<const int *>(t->src[2]->data),
                              static_cast<const float *>(t->src[3]->data), static_cast<const float *>(t->src[4]->data),
                              static_cast<float *>(t->data), stream) != cudaSuccess)
            GGML_ABORT("Q4 draft down projection failed");
    }, nullptr);
    return out;
}
ggml_tensor *draft_nvfp4_experts(ggml_context *c, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
                                 ggml_tensor *gate_sc2, ggml_tensor *up_sc2, ggml_tensor *down_sc2,
                                 ggml_tensor *x, ggml_tensor *raw_ids, ggml_tensor *slots,
                                 ggml_tensor *weights, ggml_tensor *shared) {
    const int K = int(x->ne[0]);
    const int N = int(gate->ne[1]);
    const int top = int(raw_ids->ne[0]);
    ggml_tensor *gate_inputs[]{gate, up, gate_sc2, up_sc2, x, raw_ids, slots};
    auto *mid = ggml_custom_4d(c, GGML_TYPE_F16, N, top, 1, 1, gate_inputs, 7, invalid, 1, nullptr);
    qwenedge_cuda_attach(mid, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const int K = int(t->src[4]->ne[0]);
        const int N = int(t->ne[0]);
        const int top = int(t->ne[1]);
        if (run_draft_nvfp4_gate(t->src[0]->data, t->src[1]->data,
                                 static_cast<const float *>(t->src[2]->data),
                                 static_cast<const float *>(t->src[3]->data),
                                 K, N, t->src[0]->nb[2],
                                 static_cast<const float *>(t->src[4]->data),
                                 static_cast<const int *>(t->src[5]->data),
                                 static_cast<const int *>(t->src[6]->data),
                                 top, t->data, stream) != cudaSuccess)
            GGML_ABORT("NVFP4 draft gate/up failed");
    }, nullptr, /*capturable=*/true);
    ggml_tensor *down_inputs[]{mid, down, down_sc2, raw_ids, slots, weights, shared};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, K, 1, 1, 1, down_inputs, 7, invalid, 1, nullptr);
    qwenedge_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const int down_K = int(t->src[0]->ne[0]);
        const int down_N = int(t->ne[0]);
        const int top = int(t->src[0]->ne[1]);
        if (run_draft_nvfp4_down(t->src[1]->data,
                                 static_cast<const float *>(t->src[2]->data),
                                 down_K, down_N, t->src[1]->nb[2],
                                 t->src[0]->data,
                                 static_cast<const int *>(t->src[3]->data),
                                 static_cast<const int *>(t->src[4]->data),
                                 static_cast<const float *>(t->src[5]->data),
                                 top,
                                 static_cast<const float *>(t->src[6]->data),
                                 static_cast<float *>(t->data), stream) != cudaSuccess)
            GGML_ABORT("NVFP4 draft down projection failed");
    }, nullptr, /*capturable=*/true);
    return out;
}
namespace {
// High-word tensors are created only after every low word has been verified zero.
__device__ __forceinline__ float restored_float(unsigned word) { return __uint_as_float(word << 16); }
__global__ void restore_routers(const unsigned short *words, float *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = restored_float(words[i]);
}
template<int Columns, bool Aligned2>
__global__ void router_words_mv(const unsigned short *words, const float *x, float *out,
                                int pairs, int rows, int stride) {
    pdl_wait();
    const auto *w = reinterpret_cast<const unsigned *>(words + size_t(blockIdx.x) * size_t(pairs) * 2);
    float values[Columns]{};
    if constexpr (Aligned2) {
        const auto *x2 = reinterpret_cast<const float2 *>(x);
        const int stride2 = stride / 2, tid = threadIdx.x;
        for (int base = 0; base < pairs; base += 256) {
            const int k = base + tid;
            const unsigned pair = w[k];
            const float a = restored_float(pair), b = __uint_as_float(pair & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < Columns; ++j) {
                const float2 xv = x2[j * stride2 + k];
                values[j] = fmaf(a, xv.x, values[j]);
                values[j] = fmaf(b, xv.y, values[j]);
            }
        }
    } else {
        for (int k = threadIdx.x; k < pairs; k += blockDim.x) {
            const unsigned pair = w[k];
            const float a = restored_float(pair), b = __uint_as_float(pair & 0xffff0000u);
#pragma unroll
            for (int j = 0; j < Columns; ++j) {
                values[j] = fmaf(a, x[j * stride + 2*k], values[j]);
                values[j] = fmaf(b, x[j * stride + 2*k + 1], values[j]);
            }
        }
    }
    __shared__ float warp_sums[Columns][8];
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
        const float sum = warp_reduce<true>(values[j]);
        if (!(threadIdx.x & 31)) warp_sums[j][threadIdx.x / 32] = sum;
    }
    __syncthreads();
    if (threadIdx.x < Columns * 32) {
        const int col = threadIdx.x / 32, lane = threadIdx.x % 32;
        const float value = warp_reduce<true>(lane < 8 ? warp_sums[col][lane] : 0.f);
        if (!lane) out[col * rows + blockIdx.x] = value;
    }
}
}
ggml_tensor *router_word_product(ggml_context *c, ggml_tensor *words, ggml_tensor *x) {
    if (x->ne[1] > 8 || x->nb[0] != sizeof(float) || (words->ne[0] % 512) != 0) {
        auto *raw = ggml_custom_4d(c, GGML_TYPE_F32, words->ne[0], words->ne[1], 1, 1, &words, 1, invalid, 1, nullptr);
        qwenedge_cuda_attach(raw, [](ggml_tensor *t, cudaStream_t stream, void *) {
            const int count = int(ggml_nelements(t));
            restore_routers<<<(count+255)/256,256,0,stream>>>(static_cast<const unsigned short *>(t->src[0]->data),
                                                             static_cast<float *>(t->data),count);
        }, nullptr);
        return ggml_mul_mat(c,raw,x);
    }
    ggml_tensor *ins[]{words,x};
    auto *out = ggml_custom_4d(c,GGML_TYPE_F32,words->ne[1],x->ne[1],1,1,ins,2,invalid,1,nullptr);
    qwenedge_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const unsigned short *>(t->src[0]->data);
        const auto *x = static_cast<const float *>(t->src[1]->data);
        auto *y = static_cast<float *>(t->data);
        const int pairs = int(t->src[0]->ne[0] / 2);
        const int rows = int(t->ne[0]), stride = int(t->src[1]->nb[1] / sizeof(float));
        const bool aligned = (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && (stride & 1) == 0;
        auto dispatch = [&]<bool A>() {
            switch (t->ne[1]) {
                case 1: router_words_mv<1, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                case 2: router_words_mv<2, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                case 3: router_words_mv<3, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                case 4: router_words_mv<4, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                case 5: router_words_mv<5, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                case 6: router_words_mv<6, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                case 7: router_words_mv<7, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
                default: router_words_mv<8, A><<<rows,256,0,stream>>>(w,x,y,pairs,rows,stride); break;
            }
        };
        if (aligned) dispatch.template operator()<true>();
        else dispatch.template operator()<false>();
        if (cudaPeekAtLastError() != cudaSuccess) GGML_ABORT("Router projection launch failed");
    }, nullptr);
    return out;
}

namespace {
__device__ __forceinline__ uint32_t rt_ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float rt_ordered_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) != 0 ? (k ^ 0x80000000u) : ~k);
}
__device__ __forceinline__ float rt_ldcg(const float *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}
__device__ __forceinline__ void rt_stcg(float *p, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    *p = v;
#endif
}

template <int REG, int KT>
__device__ __forceinline__ void rt_warp_route_row(const float *__restrict__ logits,
                                                  int32_t *__restrict__ ids,
                                                  float *__restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) values[i] = rt_ldcg(logits + lane + i * 32);
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = fmaxf(maximum, values[i]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    maximum = rt_ordered_float(__reduce_max_sync(0xffffffffu, rt_ordered_bits(maximum)));
#else
    maximum = warp_reduce<false>(maximum);
#endif
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_reduce<true>(sum);
    uint32_t ord[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (isnan(values[i])) values[i] = -3.402823466e+38f;
        ord[i] = rt_ordered_bits(values[i]);
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;
#pragma unroll
    for (int rank = 0; rank < KT; ++rank) {
        uint32_t best_o = ord[0];
        int best_s = 0;
#pragma unroll
        for (int i = 1; i < REG; ++i) {
            if (ord[i] > best_o) {
                best_o = ord[i];
                best_s = i;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t top = __reduce_max_sync(0xffffffffu, best_o);
        const int expert = static_cast<int>(__reduce_min_sync(0xffffffffu, best_o == top ? uint32_t(best_s * 32 + lane) : 0xffffffffu));
#else
        unsigned long long cand = (static_cast<unsigned long long>(best_o) << 32) | uint32_t(~(best_s * 32 + lane));
        for (int off = 16; off > 0; off >>= 1) {
            unsigned long long peer = __shfl_xor_sync(0xffffffffu, cand, off);
            if (peer > cand) cand = peer;
        }
        const uint32_t top = static_cast<uint32_t>(cand >> 32);
        const int expert = static_cast<int>(~static_cast<uint32_t>(cand));
#endif
        const float best = rt_ordered_float(top);
        if ((expert & 31) == lane) {
            const int ws = expert >> 5;
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                if (i == ws) ord[i] = 0u;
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

template <int Columns, int Experts, int TopK, bool Aligned4>
__global__ void __launch_bounds__(256, 2) router_words_mv_route_kernel(
                                             const unsigned short *__restrict__ words,
                                             const float *__restrict__ x,
                                             float *__restrict__ logits_out,
                                             int32_t *__restrict__ ids_out,
                                             float *__restrict__ weights_out,
                                             int32_t *__restrict__ done_cnt,
                                             int pairs, int rows, int stride) {
    // 4 rows per CTA -> 65 CTAs for 257 rows (35B), 129 CTAs for 513 rows (FN):
    // 1 single wave on BOTH models, 2x fewer x reads, 2x less atomic contention, uint2/float4 vector loads!
    const int base_r = int(blockIdx.x) * 4;
    const int tid = int(threadIdx.x);
    const int quads = pairs >> 1; // 512 for K=2048 (2 steps), 640 for K=2560 (3 steps)
    const uint2 *w_ptr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        w_ptr[r] = (base_r + r < rows)
            ? reinterpret_cast<const uint2 *>(words + size_t(base_r + r) * size_t(pairs) * 2)
            : nullptr;
    }
    // Pre-PDL preload of ALL constant bf16 router weights for 4 rows (up to 3 steps = 3072 dim!)
    uint2 w_pre[4][3];
    const int n_steps = (quads + 255) >> 8;
    if constexpr (Aligned4) {
        if (n_steps <= 3) {
#pragma unroll
            for (int st = 0; st < 3; ++st) {
                const int k = (st << 8) + tid;
                if (k < quads) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        w_pre[r][st] = w_ptr[r] ? __ldg(w_ptr[r] + k) : make_uint2(0u, 0u);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) w_pre[r][st] = make_uint2(0u, 0u);
                }
            }
        }
    }
    pdl_wait();

    float v[4][Columns]{};
    if constexpr (Aligned4) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        const int stride4 = stride >> 2;
        if (n_steps <= 3) {
#pragma unroll
            for (int st = 0; st < 3; ++st) {
                const int k = (st << 8) + tid;
                if (k < quads) {
                    float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint2 p = w_pre[r][st];
                        a0[r] = restored_float(p.x);
                        a1[r] = __uint_as_float(p.x & 0xffff0000u);
                        a2[r] = restored_float(p.y);
                        a3[r] = __uint_as_float(p.y & 0xffff0000u);
                    }
#pragma unroll
                    for (int j = 0; j < Columns; ++j) {
                        const float4 xv = __ldg(x4 + j * stride4 + k);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            v[r][j] = fmaf(a0[r], xv.x, fmaf(a1[r], xv.y, fmaf(a2[r], xv.z, fmaf(a3[r], xv.w, v[r][j]))));
                        }
                    }
                }
            }
        } else {
            for (int base = 0; base < quads; base += 256) {
                const int k = base + tid;
                if (k < quads) {
                    float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint2 p = w_ptr[r] ? __ldg(w_ptr[r] + k) : make_uint2(0u, 0u);
                        a0[r] = restored_float(p.x);
                        a1[r] = __uint_as_float(p.x & 0xffff0000u);
                        a2[r] = restored_float(p.y);
                        a3[r] = __uint_as_float(p.y & 0xffff0000u);
                    }
#pragma unroll
                    for (int j = 0; j < Columns; ++j) {
                        const float4 xv = __ldg(x4 + j * stride4 + k);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            v[r][j] = fmaf(a0[r], xv.x, fmaf(a1[r], xv.y, fmaf(a2[r], xv.z, fmaf(a3[r], xv.w, v[r][j]))));
                        }
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < pairs; k += 256) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (base_r + r < rows) {
                    const unsigned p = __ldg(reinterpret_cast<const unsigned *>(words + size_t(base_r + r) * size_t(pairs) * 2) + k);
                    const float a = restored_float(p), b = __uint_as_float(p & 0xffff0000u);
#pragma unroll
                    for (int j = 0; j < Columns; ++j) {
                        v[r][j] = fmaf(a, x[j * stride + 2 * k], fmaf(b, x[j * stride + 2 * k + 1], v[r][j]));
                    }
                }
            }
        }
    }

    __shared__ float warp_sums[4][Columns][8];
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (base_r + r < rows) {
#pragma unroll
            for (int j = 0; j < Columns; ++j) {
                const float sv = warp_reduce<true>(v[r][j]);
                if (lane == 0) warp_sums[r][j][warp] = sv;
            }
        }
    }
    __syncthreads();
    if (warp < Columns) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (base_r + r < rows) {
                const float val = warp_reduce<true>(lane < 8 ? warp_sums[r][warp][lane] : 0.f);
                if (lane == 0) rt_stcg(logits_out + warp * rows + base_r + r, val);
            }
        }
    }
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        unsigned old_v;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old_v) : "l"(done_cnt) : "memory");
        s_last = (int(old_v) == int(gridDim.x) - 1) ? 1 : 0;
    }
    __syncthreads();
    pdl_launch_dependents();
    if (s_last) {
        if (tid == 0) *done_cnt = 0;
        if (warp < Columns) {
            rt_warp_route_row<Experts / 32, TopK>(
                logits_out + warp * rows, ids_out + warp * TopK, weights_out + warp * TopK, lane);
        }
    }
}

int32_t *router_done_counter() {
    static int32_t *s_cnt[16]{};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (!s_cnt[dev]) {
        if (cudaMalloc(&s_cnt[dev], sizeof(int32_t)) != cudaSuccess ||
            cudaMemset(s_cnt[dev], 0, sizeof(int32_t)) != cudaSuccess)
            GGML_ABORT("Failed to allocate router sync counter");
    }
    return s_cnt[dev];
}
} // namespace

ggml_tensor *router_words_route(ggml_context *c, ggml_tensor *words, ggml_tensor *x, int experts, int top_k,
                                ggml_tensor *&logits_out, ggml_tensor *&ids_out, ggml_tensor *&weights_out) {
    GGML_ASSERT(x->ne[1] >= 1 && x->ne[1] <= 8 && x->nb[0] == sizeof(float) && (words->ne[0] % 512) == 0);
    GGML_ASSERT((experts == 256 && top_k == 8) || (experts == 512 && top_k == 10));
    GGML_ASSERT(words->ne[1] >= experts);
    (void)router_done_counter();
    const int rows = int(words->ne[1]);
    const int cols = int(x->ne[1]);
    const size_t logits_bytes = ((size_t(rows) * cols * sizeof(float) + 255u) & ~size_t(255u));
    const size_t ids_bytes    = ((size_t(top_k) * cols * sizeof(int32_t) + 255u) & ~size_t(255u));
    const size_t wt_bytes     = ((size_t(top_k) * cols * sizeof(float) + 255u) & ~size_t(255u));
    ggml_tensor *ins[]{words, x};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(logits_bytes + ids_bytes + wt_bytes), 1, 1, 1, ins, 2, invalid, 1, nullptr);
    node->op_params[6] = experts;
    node->op_params[7] = top_k;
    qwenedge_cuda_attach(node, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const unsigned short *>(t->src[0]->data);
        const auto *x = static_cast<const float *>(t->src[1]->data);
        const int pairs = int(t->src[0]->ne[0] / 2);
        const int rows  = int(t->src[0]->ne[1]);
        const int cols  = int(t->src[1]->ne[1]);
        const int stride = int(t->src[1]->nb[1] / sizeof(float));
        const int experts = t->op_params[6];
        const int top_k   = t->op_params[7];
        const size_t logits_bytes = ((size_t(rows) * cols * sizeof(float) + 255u) & ~size_t(255u));
        const size_t ids_bytes    = ((size_t(top_k) * cols * sizeof(int32_t) + 255u) & ~size_t(255u));
        auto *base = static_cast<uint8_t *>(t->data);
        auto *l_ptr = reinterpret_cast<float *>(base);
        auto *i_ptr = reinterpret_cast<int32_t *>(base + logits_bytes);
        auto *w_ptr = reinterpret_cast<float *>(base + logits_bytes + ids_bytes);
        int32_t *cnt = router_done_counter();
        const bool aligned = (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (stride & 3) == 0 &&
                             (reinterpret_cast<uintptr_t>(w) & 7u) == 0 && (pairs & 1) == 0;
        const dim3 grid((rows + 3) / 4);
        auto run = [&]<int E, int K, bool A>() {
            switch (cols) {
                case 1: launch_pdl(router_words_mv_route_kernel<1, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                case 2: launch_pdl(router_words_mv_route_kernel<2, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                case 3: launch_pdl(router_words_mv_route_kernel<3, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                case 4: launch_pdl(router_words_mv_route_kernel<4, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                case 5: launch_pdl(router_words_mv_route_kernel<5, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                case 6: launch_pdl(router_words_mv_route_kernel<6, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                case 7: launch_pdl(router_words_mv_route_kernel<7, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
                default: launch_pdl(router_words_mv_route_kernel<8, E, K, A>, grid, dim3(256), 0, stream, w, x, l_ptr, i_ptr, w_ptr, cnt, pairs, rows, stride); break;
            }
        };
        if (experts == 256) {
            if (aligned) run.template operator()<256, 8, true>();
            else run.template operator()<256, 8, false>();
        } else {
            if (aligned) run.template operator()<512, 10, true>();
            else run.template operator()<512, 10, false>();
        }
        if (cudaPeekAtLastError() != cudaSuccess) GGML_ABORT("Fused router_words_route launch failed");
    }, nullptr, /*capturable=*/true);
    logits_out = ggml_view_2d(c, node, rows, cols, size_t(rows) * sizeof(float), 0);
    logits_out->type = GGML_TYPE_F32;
    logits_out->nb[0] = sizeof(float);
    ids_out = ggml_view_2d(c, node, top_k, cols, size_t(top_k) * sizeof(int32_t), logits_bytes);
    ids_out->type = GGML_TYPE_I32;
    ids_out->nb[0] = sizeof(int32_t);
    weights_out = ggml_view_2d(c, node, top_k, cols, size_t(top_k) * sizeof(float), logits_bytes + ids_bytes);
    weights_out->type = GGML_TYPE_F32;
    weights_out->nb[0] = sizeof(float);
    ggml_set_name(node, "router_words_route");
    return node;
}

void cuda_warmup_router_ops() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, route_kernel<256, 8>);
    cudaFuncGetAttributes(&attr, route_kernel<512, 10>);
    cudaGetLastError();
}

} // namespace qwenedge::native
