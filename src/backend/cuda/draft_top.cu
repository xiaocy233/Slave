#include "dispatch.hpp"
#include "graph/spec_ops.hpp"
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>

namespace qwenedge::native {
namespace {
constexpr int threads = 256;
struct Winner {
    float score;
    int id;
};
struct Partial {
    Winner best;
    float sum;
};

__device__ unsigned tie_rank(unsigned id) {
    // GGML row argmax uses 1024 threads, striding through the row, and
    // descending XOR shuffles on lane IDs, then on warp IDs. At a tie
    // lane 0 retains the earlier source in that visitation order.
    const unsigned warp = (id >> 5) & 31, lane = id & 31;
    return ((__brev(warp) >> 27) << 27) | ((__brev(lane) >> 27) << 22) | (id >> 10);
}
__device__ Winner choose(Winner a, Winner b) {
    if (b.id < 0)
        return a;
    if (b.score > a.score || (b.score == a.score && tie_rank(b.id) < tie_rank(a.id)))
        return b;
    return a;
}
__device__ Winner warp_best(Winner v) {
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        Winner peer{__shfl_xor_sync(0xffffffffu, v.score, step), __shfl_xor_sync(0xffffffffu, v.id, step)};
        v = choose(v, peer);
    }
    return v;
}
__device__ Winner block_best(Winner v, Winner *shared) {
    int lane = threadIdx.x & 31;
    v = warp_best(v);
    if (lane == 0)
        shared[threadIdx.x >> 5] = v;
    __syncthreads();
    v = lane < threads / 32 ? shared[lane] : Winner{-FLT_MAX, -1};
    return warp_best(v);
}
__device__ float warp_sum(float v) {
#pragma unroll
    for (int step = 16; step; step >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, step);
    return v;
}
__device__ float block_sum(float v, float *shared) {
    int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0)
        shared[threadIdx.x >> 5] = v;
    __syncthreads();
    return warp_sum(lane < threads / 32 ? shared[lane] : 0.f);
}

__global__ void partial_max(const float *logits, Partial *scratch, int vocab, int parts) {
    int row = blockIdx.y, part = blockIdx.x;
    const float *x = logits + size_t(row) * vocab;
    Winner v{-FLT_MAX, -1};
    for (int i = part * threads + threadIdx.x; i < vocab; i += parts * threads) {
        float z = x[i];
        if (z > -FLT_MAX)
            v = choose(v, {z, i});
    }
    __shared__ Winner shared[threads / 32];
    v = block_best(v, shared);
    if (threadIdx.x == 0)
        scratch[row * parts + part].best = v;
}

__global__ void partial_sum(const float *logits, Partial *scratch, int vocab, int parts) {
    int row = blockIdx.y, part = blockIdx.x;
    scratch += row * parts;
    __shared__ Winner ws[threads / 32];
    __shared__ float sums[threads / 32];
    Winner v = threadIdx.x < parts ? scratch[threadIdx.x].best : Winner{-FLT_MAX, -1};
    const float m = block_best(v, ws).score;
    const float *x = logits + size_t(row) * vocab;
    float sum = 0.f;
    for (int i = part * threads + threadIdx.x; i < vocab; i += parts * threads)
        sum += expf(x[i] - m);
    sum = block_sum(sum, sums);
    if (threadIdx.x == 0)
        scratch[part].sum = sum;
}

template <bool Scored> __global__ void finish(const Partial *scratch, int *output, int rows, int parts) {
    int row = blockIdx.x;
    scratch += row * parts;
    __shared__ Winner ws[threads / 32];
    __shared__ float sums[threads / 32];
    Winner v = threadIdx.x < parts ? scratch[threadIdx.x].best : Winner{-FLT_MAX, -1};
    v = block_best(v, ws);
    float sum = 0.f;
    if constexpr (Scored)
        sum = block_sum(threadIdx.x < parts ? scratch[threadIdx.x].sum : 0.f, sums);
    if (threadIdx.x == 0) {
        output[row] = v.id;
        if constexpr (Scored)
            reinterpret_cast<float *>(output + rows)[row] = 1.f / sum;
    }
}

void launch_max(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *x = out->src[0];
    int parts = int(out->ne[0] / 3);
    partial_max<<<dim3(parts, unsigned(x->ne[1])), threads, 0, stream>>>(
        static_cast<const float *>(x->data), static_cast<Partial *>(out->data), int(x->ne[0]), parts);
}
void launch_result(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *x = out->src[0], *s = out->src[1];
    int parts = int(s->ne[0] / 3), rows = int(x->ne[1]);
    auto *scratch = static_cast<Partial *>(s->data);
    auto *dst = static_cast<int *>(out->data);
    if (out->ne[1] == 2) {
        partial_sum<<<dim3(parts, rows), threads, 0, stream>>>(static_cast<const float *>(x->data), scratch,
                                                               int(x->ne[0]), parts);
        finish<true><<<rows, threads, 0, stream>>>(scratch, dst, rows, parts);
    } else
        finish<false><<<rows, threads, 0, stream>>>(scratch, dst, rows, parts);
}
void invalid(ggml_tensor *, int, int, void *) { GGML_ABORT("draft_top requires CUDA"); }
} // namespace
ggml_tensor *draft_top(ggml_context *c, ggml_tensor *x, bool scored, ggml_tensor *&ids,
                       ggml_tensor *&confidence) {
    static_assert(sizeof(Partial) == 3 * sizeof(float));
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_contiguous(x) || x->ne[0] < 1024)
        return nullptr;
    int device, parts, coop, shared;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&parts, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || parts <= 0 ||
        parts >= threads || x->ne[0] > INT_MAX - parts * threads)
        return nullptr;
    // Match the pinned cooperative softmax reduction geometry exactly.
    // Other geometries keep the regular GGML operators.
    if (scored &&
        (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device) != cudaSuccess || !coop ||
         cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess ||
         ((x->ne[0] + 31) / 32 * 32 + 32) * sizeof(float) <= size_t(shared) || x->ne[0] / x->ne[1] <= 8192))
        return nullptr;
    ggml_tensor *args[]{x};
    auto *p = ggml_custom_4d(c, GGML_TYPE_F32, 3 * parts, x->ne[1], 1, 1, args, 1, invalid, 1, nullptr);
    ggml_set_name(p, "draft_top_partials");
    qwenedge_cuda_attach(p, launch_max, nullptr);
    ggml_tensor *args2[]{x, p};
    auto *result =
        ggml_custom_4d(c, GGML_TYPE_I32, x->ne[1], scored ? 2 : 1, 1, 1, args2, 2, invalid, 1, nullptr);
    ggml_set_name(result, "draft_top_result");
    qwenedge_cuda_attach(result, launch_result, nullptr);
    ids = ggml_view_1d(c, result, x->ne[1], 0);
    if (scored) {
        confidence = ggml_view_1d(c, result, x->ne[1], x->ne[1] * sizeof(float));
        confidence->type = GGML_TYPE_F32;
    }
    return result;
}
} // namespace qwenedge::native
