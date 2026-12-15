#include "common.cuh"
#include "dispatch.hpp"
#include "prefill_ops.hpp"
#include <cstring>

namespace qwenedge::native {
namespace {
void require_cuda(ggml_tensor *, int, int, void *) { GGML_ABORT("Prefill operation requires CUDA"); }

template <bool Post>
__global__ void hc_prefill_normalize(const float *input, const float *scale, const float *branch, const float *gate,
                                     int branch_stride, int gate_stride, int branches, float epsilon, float *normalized,
                                     float *combined) {
    constexpr int width = 2048, threads = 256, values = width / threads;
    const int row = blockIdx.x, h = row % branches, token = row / branches;
    const size_t base = size_t(row) * width;
    float v[values], sum = 0.f;
    const float gain = Post ? gate[size_t(token) * gate_stride + h] : 0.f;
#pragma unroll
    for (int j = 0; j < values; ++j) {
        const int col = threadIdx.x + j * threads;
        v[j] = input[base + col];
        if constexpr (Post) {
            v[j] = fmaf(branch[size_t(token) * branch_stride + col], gain, v[j]);
            combined[base + col] = v[j];
        }
        sum = fmaf(v[j], v[j], sum);
    }
    __shared__ float partial[threads / 32];
    sum = block_reduce<block_reduce_method::SUM, threads>(sum, partial);
    const float inv = rsqrtf(sum / width + epsilon);
#pragma unroll
    for (int j = 0; j < values; ++j) {
        const int col = threadIdx.x + j * threads;
        normalized[base + col] = (v[j] * inv) * scale[h * width + col];
    }
}
void launch_normalize(const float *input, const float *scale, const float *branch, const float *gate, int branch_stride,
                      int gate_stride, int rows, int branches, float epsilon, float *normalized, float *combined,
                      cudaStream_t stream) {
    if (combined)
        hc_prefill_normalize<true><<<rows * branches, 256, 0, stream>>>(
            input, scale, branch, gate, branch_stride, gate_stride, branches, epsilon, normalized, combined);
    else
        hc_prefill_normalize<false><<<rows * branches, 256, 0, stream>>>(input, scale, nullptr, nullptr, 0, 0, branches,
                                                                         epsilon, normalized, nullptr);
}
void launch_norm(ggml_tensor *t, cudaStream_t stream, void *) {
    auto *x = t->src[0];
    const bool post = t->src[2] != nullptr;
    const size_t count = ggml_nelements(x);
    auto *out = static_cast<float *>(t->data);
    float eps;
    std::memcpy(&eps, t->op_params + 6, sizeof eps);
    launch_normalize(static_cast<const float *>(x->data), static_cast<const float *>(t->src[1]->data),
                     post ? static_cast<const float *>(t->src[2]->data) : nullptr,
                     post ? static_cast<const float *>(t->src[3]->data) : nullptr, post ? int(t->src[2]->nb[1] / 4) : 0,
                     post ? int(t->src[3]->nb[1] / 4) : 0, int(x->ne[2]), int(x->ne[1]), eps, post ? out + count : out,
                     post ? out : nullptr, stream);
}
} // namespace

ggml_tensor *hc_prefill_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps, ggml_tensor *&normalized,
                             ggml_tensor **combined) {
    const int64_t width = x->ne[0], branches = x->ne[1], rows = x->ne[2], count = ggml_nelements(x);
    GGML_ASSERT(width == 2048 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == width * branches);
    GGML_ASSERT(!combined || (x->op == GGML_OP_DSV4_HC_POST && !x->src[3]));
    ggml_tensor *args[]{combined ? x->src[1] : x, scale, x->src[0], x->src[2]};
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, count * (combined ? 2 : 1), 1, 1, 1, args, combined ? 4 : 2,
                             require_cuda, 1, nullptr);
    const size_t plane = count * sizeof(float);
    if (combined)
        *combined = ggml_view_3d(c, t, width, branches, rows, width * 4, width * branches * 4, 0);
    normalized = ggml_view_3d(c, t, width, branches, rows, width * 4, width * branches * 4, combined ? plane : 0);
    std::memcpy(t->op_params + 6, &eps, sizeof eps);
    qwenedge_cuda_attach(t, launch_norm, nullptr);
    ggml_set_name(t, "hc_prefill_norm");
    return t;
}
} // namespace qwenedge::native
