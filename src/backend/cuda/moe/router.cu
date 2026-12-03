#include "backend/cuda/dispatch.hpp"
#include "router.hpp"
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
void invalid(ggml_tensor *, int, int, void *) { GGML_ABORT("route256x8 requires CUDA"); }
} // namespace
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
} // namespace slave::native
