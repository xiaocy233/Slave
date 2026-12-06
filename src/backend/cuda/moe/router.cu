#include "backend/cuda/dispatch.hpp"
#include "router.hpp"
#include "iq_moe.h"
#include <cuda_runtime.h>

namespace slave::native {
namespace {
constexpr int experts = 256, used = 8;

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

template <bool Sum> __device__ __forceinline__ float block_reduce(float x, float *scratch) {
    int lane = threadIdx.x % 32;
    x = warp_reduce<Sum>(x);
    if (lane == 0)
        scratch[threadIdx.x / 32] = x;
    __syncthreads();
    return warp_reduce<Sum>(lane < experts / 32 ? scratch[lane] : (Sum ? 0.f : -INFINITY));
}

// A single warp selects the top eight in registers. For tied selected
// probabilities GGML's strict bitonic exchanges can permute equal IDs.
// Only this rare case walks the same exchange network.
__global__ void route(const float *logits, int *ids, float *weights, int stride) {
    int tid = threadIdx.x, row = blockIdx.x, lane = tid % 32;
    __shared__ float scratch[8], prob[experts];
    __shared__ int winner[used], order[experts];
    float x = logits[row * stride + tid];
    const float m = block_reduce<false>(x, scratch);
    const float expval = expf(x - m);
    __syncthreads();
    const float sum = block_reduce<true>(expval, scratch);
    const float p = expval * (1.f / sum);
    prob[tid] = p;
    __syncthreads();

    if (tid < 32) {
        float values[experts / 32];
#pragma unroll
        for (int i = 0; i < experts / 32; ++i)
            values[i] = prob[32 * i + lane];
#pragma unroll
        for (int k = 0; k < used; ++k) {
            float best = values[0];
            int slot = 0;
#pragma unroll
            for (int i = 1; i < experts / 32; ++i)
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
    for (int k = 0; k < used; ++k)
        tie |= (p == prob[winner[k]] && tid != winner[k]);
    if (__syncthreads_or(tie)) {
        order[tid] = tid;
        __syncthreads();
        for (int span = 2; span <= experts; span *= 2)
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
        if (tid < used)
            winner[tid] = order[tid];
        __syncthreads();
    }
    if (tid < 32) {
        const float value = lane < used ? prob[winner[lane]] : 0.f;
        const float norm = fmaxf(warp_reduce<true>(value), 6.103515625e-5f);
        if (lane < used) {
            ids[row * used + lane] = winner[lane];
            weights[row * used + lane] = value / norm;
        }
    }
}

void launch(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *ids = static_cast<int *>(out->data);
    auto *scores = reinterpret_cast<float *>(ids + used * out->ne[1]);
    route<<<unsigned(out->ne[1]), experts, 0, stream>>>(static_cast<const float *>(out->src[0]->data), ids,
                                                        scores, int(out->src[0]->nb[1] / 4));
}

// Keep the reference float2 loads, FMA order and two-level 256-thread
// reduction. Four causal verification rows share each router weight load.
__global__ void project_router_four(const float2 *weights, const float2 *inputs,
                                    float *out, int rows, int stride,
                                    const float2 *second, int first_rows) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    constexpr int pairs = 1024;
    const float2 *w = blockIdx.x < first_rows ? weights + blockIdx.x * pairs :
                                                second + (blockIdx.x - first_rows) * pairs;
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

ggml_tensor *router_projection_four(ggml_context *c, ggml_tensor *weight, ggml_tensor *x, ggml_tensor *second) {
    ggml_tensor *inputs[]{weight, x, second};
    const int64_t rows = weight->ne[1] + (second ? second->ne[1] : 0);
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, rows, 4, 1, 1, inputs, second ? 3 : 2, invalid, 1, nullptr);
    slave_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        project_router_four<<<unsigned(t->ne[0]), 256, 0, stream>>>(static_cast<const float2 *>(t->src[0]->data),
            static_cast<const float2 *>(t->src[1]->data), static_cast<float *>(t->data),
            int(t->ne[0]), int(t->src[1]->nb[1] / sizeof(float2)),
            t->src[2] ? static_cast<const float2 *>(t->src[2]->data) : nullptr, int(t->src[0]->ne[1]));
    }, nullptr);
    return out;
}
bool supports_fused_route(const ggml_tensor *logits, int top_k) {
    return top_k == used && logits->ne[0] == experts && ggml_is_matrix(logits) &&
           logits->type == GGML_TYPE_F32 && logits->nb[0] == sizeof(float);
}
ggml_tensor *route256x8(ggml_context *c, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights) {
    GGML_ASSERT(supports_fused_route(logits, used));
    ggml_tensor *inputs[]{logits};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, used, logits->ne[1], 2, 1, inputs, 1, invalid, 1, nullptr);
    slave_cuda_attach(out, launch, nullptr);
    ggml_set_name(out, "route256x8");
    ids = ggml_view_2d(c, out, used, logits->ne[1], out->nb[1], 0);
    static_assert(sizeof(int32_t) == sizeof(float));
    ids->type = GGML_TYPE_I32;
    weights = ggml_view_2d(c, out, used, logits->ne[1], out->nb[1], out->nb[2]);
    return out;
}
namespace {
__global__ void sum_shared(const float *down, const float *weights, const float *shared, float *out, int width) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= width) return;
    float sum = __fmul_rn(down[d], weights[0]);
#pragma unroll
    for (int e = 1; e < 8; ++e)
        sum = __fadd_rn(sum, __fmul_rn(down[e * width + d], weights[e]));
    out[d] = __fadd_rn(sum, shared[d]);
}
}
ggml_tensor *routed_sum8(ggml_context *c, ggml_tensor *down, ggml_tensor *weights, ggml_tensor *shared) {
    ggml_tensor *inputs[]{down, weights, shared};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, down->ne[0], 1, 1, 1, inputs, 3, invalid, 1, nullptr);
    slave_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const int width = int(t->ne[0]);
        sum_shared<<<(width + 127) / 128, 128, 0, stream>>>(static_cast<const float *>(t->src[0]->data),
            static_cast<const float *>(t->src[1]->data), static_cast<const float *>(t->src[2]->data),
            static_cast<float *>(t->data), width);
        if (cudaPeekAtLastError() != cudaSuccess) GGML_ABORT("MTP expert sum launch failed");
    }, nullptr);
    return out;
}
ggml_tensor *draft_q4_experts(ggml_context *c, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
                              ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights, ggml_tensor *shared) {
    ggml_tensor *gate_inputs[]{gate, up, x, ids};
    const int64_t block_bytes = x->ne[0] / (2048 / 32);
    auto *mid = ggml_custom_4d(c, GGML_TYPE_I8, 16 * block_bytes, 8, 1, 1, gate_inputs, 4, invalid, 1, nullptr);
    slave_cuda_attach(mid, [](ggml_tensor *t, cudaStream_t stream, void *) {
        if (run_draft_q4_gate(t->src[0]->data, t->src[1]->data, t->src[2]->data,
                              static_cast<const int *>(t->src[3]->data), t->data, stream) != cudaSuccess)
            GGML_ABORT("Q4 draft gate/up failed");
    }, nullptr);
    ggml_tensor *down_inputs[]{mid, down, ids, weights, shared};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, 2048, 1, 1, 1, down_inputs, 5, invalid, 1, nullptr);
    slave_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        if (run_draft_q4_down(t->src[1]->data, t->src[0]->data, static_cast<const int *>(t->src[2]->data),
                              static_cast<const float *>(t->src[3]->data), static_cast<const float *>(t->src[4]->data),
                              static_cast<float *>(t->data), stream) != cudaSuccess)
            GGML_ABORT("Q4 draft down projection failed");
    }, nullptr);
    return out;
}
namespace {
// High-word tensors are created only after every low word has been verified zero.
__device__ __forceinline__ float restored_float(unsigned word) { return __uint_as_float(word << 16); }
__global__ void restore_routers(const unsigned short *words, float *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = restored_float(words[i]);
}
template<int Columns>
__global__ void router_words_mv(const unsigned short *words, const float *x, float *out, int rows, int stride) {
    const auto *w = reinterpret_cast<const unsigned *>(words + blockIdx.x * 2048);
    float values[Columns]{};
    for (int k = threadIdx.x; k < 1024; k += blockDim.x) {
        const unsigned pair = w[k];
        const float a = restored_float(pair), b = __uint_as_float(pair & 0xffff0000u);
#pragma unroll
        for (int j = 0; j < Columns; ++j) {
            values[j] = fmaf(a, x[j * stride + 2*k], values[j]);
            values[j] = fmaf(b, x[j * stride + 2*k + 1], values[j]);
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
    if (x->ne[1] > 4 || x->nb[0] != sizeof(float)) {
        auto *raw = ggml_custom_4d(c, GGML_TYPE_F32, words->ne[0], words->ne[1], 1, 1, &words, 1, invalid, 1, nullptr);
        slave_cuda_attach(raw, [](ggml_tensor *t, cudaStream_t stream, void *) {
            const int count = int(ggml_nelements(t));
            restore_routers<<<(count+255)/256,256,0,stream>>>(static_cast<const unsigned short *>(t->src[0]->data),
                                                             static_cast<float *>(t->data),count);
        }, nullptr);
        return ggml_mul_mat(c,raw,x);
    }
    ggml_tensor *ins[]{words,x};
    auto *out = ggml_custom_4d(c,GGML_TYPE_F32,words->ne[1],x->ne[1],1,1,ins,2,invalid,1,nullptr);
    slave_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const unsigned short *>(t->src[0]->data);
        const auto *x = static_cast<const float *>(t->src[1]->data);
        auto *y = static_cast<float *>(t->data);
        const int rows = int(t->ne[0]), stride = int(t->src[1]->nb[1] / sizeof(float));
        switch (t->ne[1]) {
            case 1: router_words_mv<1><<<rows,256,0,stream>>>(w,x,y,rows,stride); break;
            case 2: router_words_mv<2><<<rows,256,0,stream>>>(w,x,y,rows,stride); break;
            case 3: router_words_mv<3><<<rows,256,0,stream>>>(w,x,y,rows,stride); break;
            default: router_words_mv<4><<<rows,256,0,stream>>>(w,x,y,rows,stride); break;
        }
        if (cudaPeekAtLastError() != cudaSuccess) GGML_ABORT("Router projection launch failed");
    }, nullptr);
    return out;
}
} // namespace slave::native
