#include "round.hpp"
#include "graph/spec_ops.hpp"
#include "dispatch.hpp"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/unary.cuh"

namespace slave::native {
namespace {
__global__ void fill_mask(const int *positions, unsigned short *mask, int width, int sliding,
                          bool bidirectional) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width)
        return;
    const int pos = positions[row];
    const int end = bidirectional ? positions[gridDim.y - 1] : pos;
    const int start = sliding ? pos + 1 - sliding : 0;
    mask[size_t(row) * width + col] = col >= start && col <= end ? 0 : 0xfc00;
}

void launch(ggml_tensor *out, cudaStream_t stream, void *) {
    fill_mask<<<dim3((out->ne[0] + 255) / 256, out->ne[1]), 256, 0, stream>>>(
        static_cast<const int *>(out->src[0]->data), static_cast<unsigned short *>(out->data),
        int(out->ne[0]), out->op_params[6], out->op_params[7] != 0);
}
template <int Width, bool Shared>
__global__ void sum_norm(const float *residual, const float *branch, const float *scale, const float *shared,
                         const float *gate, int gate_stride, float *sum, float *norm, block_q8_1 *packed,
                         float eps) {
    constexpr int threads = 1024;
    const int row = blockIdx.x;
    float x[Width / threads], square = 0.f, coeff = 0.f;
    if constexpr (Shared)
        coeff = 1.f / (1.f + expf(-gate[row * gate_stride]));
#pragma unroll
    for (int j = 0; j < Width / threads; ++j) {
        const int i = row * Width + j * threads + threadIdx.x;
        float value = branch[i];
        if constexpr (Shared)
            value = __fadd_rn(value, __fmul_rn(shared[i], coeff));
        x[j] = residual[i] + value;
        sum[i] = x[j];
        square = fmaf(x[j], x[j], square);
    }
    __shared__ float sums[32];
    square = block_reduce<block_reduce_method::SUM, threads>(square, sums);
    const float inv = rsqrtf(square * (1.f / Width) + eps);
#pragma unroll
    for (int j = 0; j < Width / threads; ++j) {
        const int col = j * threads + threadIdx.x;
        const float value = inv * x[j] * scale[col];
        norm[row * Width + col] = value;
        if (packed) {
            const float maximum = warp_reduce_max<32>(fabsf(value));
            const float sum = warp_reduce_sum<32>(value);
            const float d = maximum / 127.f;
            auto &block = packed[(row * Width + col) / 32];
            block.qs[col % 32] = maximum == 0.f ? 0 : int8_t(roundf(value / d));
            if ((col % 32) == 0)
                block.ds = make_half2(d, sum);
        }
    }
}
void launch_norm(ggml_tensor *out, cudaStream_t stream, void *) {
    auto src = [&](int i) { return out->src[i] ? static_cast<const float *>(out->src[i]->data) : nullptr; };
    float eps;
    std::memcpy(&eps, out->op_params + 6, sizeof eps);
    const int width = int(out->src[0]->ne[0]), rows = int(out->src[0]->ne[1]);
    auto *sum = static_cast<float *>(out->data);
    auto *packed = out->op_params[7] ? reinterpret_cast<block_q8_1 *>(sum + 2 * width * rows) : nullptr;
    auto run = [&]<int Width, bool Shared>() {
        const int stride = Shared ? int(out->src[4]->nb[1] / sizeof(float)) : 0;
        sum_norm<Width, Shared><<<rows, 1024, 0, stream>>>(src(0), src(1), src(2), src(3), src(4), stride,
                                                           sum, sum + width * rows, packed, eps);
    };
    if (width == 2048) {
        if (out->src[3])
            run.template operator()<2048, true>();
        else
            run.template operator()<2048, false>();
    } else {
        if (out->src[3])
            run.template operator()<4096, true>();
        else
            run.template operator()<4096, false>();
    }
}
__global__ void live_prefix(const float *scores, int *rows, int proposals) {
    int prefix = 0;
    while (prefix < proposals && scores[prefix] >= 0.15f)
        ++prefix;
    // Verify one low-confidence boundary token too. If correct it is free to commit.
    *rows = min(proposals + 1, prefix + 2);
}
void launch_prefix(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *input = out->src[0];
    live_prefix<<<1, 1, 0, stream>>>(static_cast<const float *>(input->data), static_cast<int *>(out->data),
                                     int(ggml_nelements(input)));
}
struct FeatureRows {
    const float *data[8];
    size_t stride[8];
};
__global__ void gather_features(FeatureRows inputs, float *out, int width, int count) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, tap = blockIdx.y, row = blockIdx.z;
    if (col < width)
        out[(row * count + tap) * width + col] = inputs.data[tap][row * inputs.stride[tap] + col];
}
void launch_features(ggml_tensor *out, cudaStream_t stream, void *) {
    FeatureRows inputs{};
    const int count = out->op_params[6], width = int(out->src[0]->ne[0]);
    for (int i = 0; i < count; ++i) {
        inputs.data[i] = static_cast<const float *>(out->src[i]->data);
        inputs.stride[i] = out->src[i]->nb[1] / sizeof(float);
    }
    gather_features<<<dim3((width + 255) / 256, count, out->ne[1]), 256, 0, stream>>>(
        inputs, static_cast<float *>(out->data), width, count);
}
template <bool SwiGLU>
__global__ void standard_quant(const float *src, block_q8_1 *out, int width, int stride) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width)
        return;
    float x = src[row * stride + col];
    if constexpr (SwiGLU)
        x = ggml_cuda_op_silu_single(x) * src[row * stride + col + width];
    const float maxval = warp_reduce_max<32>(fabsf(x));
    const float sum = warp_reduce_sum<32>(x), d = maxval / 127.f;
    auto &b = out[(row * width + col) / 32];
    b.qs[col % 32] = maxval == 0.f ? 0 : int8_t(roundf(x / d));
    if (col % 32 == 0)
        b.ds = make_half2(d, sum);
}
void launch_quant(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *x = out->src[0];
    if (out->op_params[6]) {
        const int width = int(x->ne[0]) / 2;
        standard_quant<true><<<dim3((width + 255) / 256, x->ne[1]), 256, 0, stream>>>(
            static_cast<const float *>(x->data), static_cast<block_q8_1 *>(out->data), width,
            int(x->nb[1] / 4));
        return;
    }
    standard_quant<false><<<dim3((x->ne[0] + 255) / 256, x->ne[1]), 256, 0, stream>>>(
        static_cast<const float *>(x->data), static_cast<block_q8_1 *>(out->data), int(x->ne[0]),
        int(x->nb[1] / 4));
}
void require_cuda(ggml_tensor *, int, int, void *) { GGML_ABORT("round_mask requires CUDA"); }
} // namespace
ggml_tensor *round_add_norm(ggml_context *c, ggml_tensor *residual, ggml_tensor *branch, ggml_tensor *scale,
                            ggml_tensor *shared, ggml_tensor *gate, float eps, ggml_tensor *&sum,
                            ggml_tensor *&normalized, ggml_tensor **q8) {
    const int64_t width = residual->ne[0], rows = residual->ne[1];
    GGML_ASSERT(supports_round_norm(width) && ggml_is_matrix(residual) &&
                ggml_is_contiguous(residual) && ggml_is_contiguous(branch) &&
                ggml_are_same_shape(residual, branch) && residual->type == GGML_TYPE_F32 &&
                branch->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
                ggml_nelements(scale) == width && ggml_is_contiguous(scale));
    GGML_ASSERT(!shared ||
                (ggml_are_same_shape(residual, shared) && ggml_is_contiguous(shared) &&
                 shared->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && gate->ne[0] == 1));
    ggml_tensor *inputs[]{residual, branch, scale, shared, gate};
    const int64_t row_bytes = width / 32 * sizeof(block_q8_1);
    const size_t plane = width * rows * sizeof(float);
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, (2 * plane + (q8 ? rows * row_bytes : 0)) / sizeof(float),
                                1, 1, 1, inputs, shared ? 5 : 3, require_cuda, 1, nullptr);
    node->op_params[7] = q8 != nullptr;
    std::memcpy(node->op_params + 6, &eps, sizeof eps);
    ggml_set_name(node, "residual_norm");
    slave_cuda_attach(node, launch_norm, nullptr);
    sum = ggml_view_2d(c, node, width, rows, width * sizeof(float), 0);
    normalized = ggml_view_2d(c, node, width, rows, width * sizeof(float), plane);
    if (q8) {
        auto *view = ggml_view_2d(c, node, row_bytes / sizeof(float), rows, row_bytes, 2 * plane);
        view->type = GGML_TYPE_I8;
        view->ne[0] = row_bytes;
        view->nb[0] = 1;
        *q8 = view;
    }
    return node;
}
ggml_tensor *round_swiglu_q8(ggml_context *c, ggml_tensor *x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[0] % 64 == 0);
    ggml_tensor *inputs[]{x};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, x->ne[0] / 64 * sizeof(block_q8_1), x->ne[1], 1, 1, inputs,
                                1, require_cuda, 1, nullptr);
    node->op_params[6] = 1;
    slave_cuda_attach(node, launch_quant, nullptr);
    ggml_set_name(node, "swiglu_q8");
    return node;
}
ggml_tensor *round_quantize(ggml_context *c, ggml_tensor *x) {
    if (x->nb[0] != sizeof(float))
        x = ggml_cont(c, x);
    ggml_tensor *inputs[]{x};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, x->ne[0] / 32 * sizeof(block_q8_1), x->ne[1], 1, 1, inputs,
                                1, require_cuda, 1, nullptr);
    slave_cuda_attach(node, launch_quant, nullptr);
    return node;
}
bool supports_round_q8_product(const ggml_tensor *weight) {
    return weight->type == GGML_TYPE_Q6_K && ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
           weight->buffer && !ggml_backend_buffer_is_host(weight->buffer) && weight->ne[0] % 512 == 0;
}
ggml_tensor *round_q8_product(ggml_context *c, ggml_tensor *weight, ggml_tensor *q8) {
    ggml_tensor *inputs[]{weight, q8};
    auto *product =
        ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q8->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    slave_attach_q8_product(product);
    ggml_set_name(product, "mmvq_prequantized");
    return product;
}
ggml_tensor *join_features(ggml_context *c, ggml_tensor **rows, int count) {
    GGML_ASSERT(count >= 2 && count <= 8);
    for (int i = 0; i < count; ++i)
        GGML_ASSERT(ggml_are_same_shape(rows[0], rows[i]) && rows[i]->type == GGML_TYPE_F32 &&
                    rows[i]->nb[0] == sizeof(float) && ggml_is_matrix(rows[i]));
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, rows[0]->ne[0] * count, rows[0]->ne[1], 1, 1, rows, count,
                                require_cuda, 1, nullptr);
    node->op_params[6] = count;
    slave_cuda_attach(node, launch_features, nullptr);
    ggml_set_name(node, "dflash_features");
    return node;
}
ggml_tensor *round_live(ggml_context *c, ggml_tensor *confidence) {
    ggml_tensor *inputs[]{confidence};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, inputs, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(node, launch_prefix, nullptr);
    ggml_set_name(node, "draft_live_rows");
    return node;
}
int independent_query_group(int window, int dim, int heads, int kv_heads) {
    int device, major, minor, sms;
    if (window <= 0 || window % 256 || dim != 256 || heads != 16 || kv_heads != 2 ||
        cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        major != 12 ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        minor != 0 || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
        return 1;
    // A single query has one output tile per KV head and 64 K/V positions per tile.
    // Give each tile a stream-K block so its reduction order matches serial decoding.
    const int blocks_per_query = kv_heads * (window / 64);
    return std::max(1, sms / blocks_per_query);
}
ggml_tensor *round_mask(ggml_context *c, ggml_tensor *positions, int width, int sliding, bool bidirectional) {
    ggml_tensor *inputs[]{positions};
    auto *node =
        ggml_custom_4d(c, GGML_TYPE_F16, width, positions->ne[0], 1, 1, inputs, 1, require_cuda, 1, nullptr);
    node->op_params[6] = sliding;
    node->op_params[7] = bidirectional;
    ggml_set_name(node, "round_mask");
    slave_cuda_attach(node, launch, nullptr);
    return node;
}
} // namespace slave::native
