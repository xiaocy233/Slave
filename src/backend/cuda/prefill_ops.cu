#include "common.cuh"
#include "dispatch.hpp"
#include "prefill_ops.hpp"
#include <cuda_fp16.h>
#include <cstring>

namespace qwenedge::native {
namespace {
void require_cuda(ggml_tensor *, int, int, void *) { GGML_ABORT("Prefill operation requires CUDA"); }

template <bool Post, bool F16Norm, int Width, int Threads>
__global__ void hc_prefill_normalize(const float *__restrict__ input, const float *__restrict__ scale,
                                     const float *__restrict__ branch, const float *__restrict__ gate,
                                     int branch_stride, int gate_stride, int branches, float epsilon,
                                     void *__restrict__ normalized, float *__restrict__ combined) {
    constexpr int vecs = (Width / 4) / Threads;
    const int row = int(blockIdx.x), h = row % branches, token = row / branches;
    const size_t base4 = size_t(row) * (Width / 4);
    const auto *in4 = reinterpret_cast<const float4 *>(input) + base4;
    const auto *sc4 = reinterpret_cast<const float4 *>(scale + size_t(h) * Width);
    auto *cb4 = Post ? (reinterpret_cast<float4 *>(combined) + base4) : nullptr;
    const auto *br4 = Post ? reinterpret_cast<const float4 *>(branch + size_t(token) * branch_stride) : nullptr;
    const float gain = Post ? gate[size_t(token) * gate_stride + h] : 0.f;

    float4 v[vecs];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < vecs; ++j) {
        const int col4 = int(threadIdx.x) + j * Threads;
        float4 x4 = in4[col4];
        if constexpr (Post) {
            const float4 b4 = br4[col4];
            x4.x = fmaf(b4.x, gain, x4.x);
            x4.y = fmaf(b4.y, gain, x4.y);
            x4.z = fmaf(b4.z, gain, x4.z);
            x4.w = fmaf(b4.w, gain, x4.w);
            cb4[col4] = x4;
        }
        v[j] = x4;
        sum = fmaf(x4.x, x4.x, sum);
        sum = fmaf(x4.y, x4.y, sum);
        sum = fmaf(x4.z, x4.z, sum);
        sum = fmaf(x4.w, x4.w, sum);
    }
    __shared__ float partial[Threads / 32];
    sum = block_reduce<block_reduce_method::SUM, Threads>(sum, partial);
    const float inv = rsqrtf(sum / float(Width) + epsilon);
#pragma unroll
    for (int j = 0; j < vecs; ++j) {
        const int col4 = int(threadIdx.x) + j * Threads;
        const float4 s4 = sc4[col4];
        const float4 out4 = make_float4((v[j].x * inv) * s4.x, (v[j].y * inv) * s4.y,
                                        (v[j].z * inv) * s4.z, (v[j].w * inv) * s4.w);
        if constexpr (F16Norm) {
            const __half2 h0 = __float22half2_rn(make_float2(out4.x, out4.y));
            const __half2 h1 = __float22half2_rn(make_float2(out4.z, out4.w));
            (reinterpret_cast<uint2 *>(normalized) + base4)[col4] =
                make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
        } else {
            (reinterpret_cast<float4 *>(normalized) + base4)[col4] = out4;
        }
    }
}

void launch_normalize(const float *input, const float *scale, const float *branch, const float *gate, int branch_stride,
                      int gate_stride, int width, int rows, int branches, float epsilon, void *normalized, float *combined,
                      bool f16_norm, cudaStream_t stream) {
    auto dispatch = [&]<bool F16>() {
        if (width == 2048) {
            if (combined)
                hc_prefill_normalize<true, F16, 2048, 256><<<rows * branches, 256, 0, stream>>>(
                    input, scale, branch, gate, branch_stride, gate_stride, branches, epsilon, normalized, combined);
            else
                hc_prefill_normalize<false, F16, 2048, 256><<<rows * branches, 256, 0, stream>>>(
                    input, scale, nullptr, nullptr, 0, 0, branches, epsilon, normalized, nullptr);
        } else {
            if (combined)
                hc_prefill_normalize<true, F16, 2560, 128><<<rows * branches, 128, 0, stream>>>(
                    input, scale, branch, gate, branch_stride, gate_stride, branches, epsilon, normalized, combined);
            else
                hc_prefill_normalize<false, F16, 2560, 128><<<rows * branches, 128, 0, stream>>>(
                    input, scale, nullptr, nullptr, 0, 0, branches, epsilon, normalized, nullptr);
        }
    };
    if (f16_norm) dispatch.template operator()<true>();
    else dispatch.template operator()<false>();
}

void launch_norm(ggml_tensor *t, cudaStream_t stream, void *) {
    auto *x = t->src[0];
    const bool post = t->src[2] != nullptr;
    const bool f16_norm = t->op_params[7] != 0;
    const size_t count = ggml_nelements(x);
    auto *out = static_cast<float *>(t->data);
    float eps;
    std::memcpy(&eps, t->op_params + 6, sizeof eps);
    void *norm_dst = post ? static_cast<void *>(out + count) : static_cast<void *>(out);
    launch_normalize(static_cast<const float *>(x->data), static_cast<const float *>(t->src[1]->data),
                     post ? static_cast<const float *>(t->src[2]->data) : nullptr,
                     post ? static_cast<const float *>(t->src[3]->data) : nullptr, post ? int(t->src[2]->nb[1] / 4) : 0,
                     post ? int(t->src[3]->nb[1] / 4) : 0, int(x->ne[0]), int(x->ne[2]), int(x->ne[1]), eps,
                     norm_dst, post ? out : nullptr, f16_norm, stream);
}

__global__ void cast_f32_to_f16_v4(const float4 *__restrict__ src, uint2 *__restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
    __half2 h0 = __floats2half2_rn(v.x, v.y);
    __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const unsigned *>(&h0);
    u.y = *reinterpret_cast<const unsigned *>(&h1);
    dst[i] = u;
}

__global__ void cast_f16_to_f32_v4(const uint2 *__restrict__ src, float4 *__restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 u = src[i];
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    dst[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Vectorized HC post-injection: reads branch[h..h+3] ONCE across all 4 residual streams.
__global__ void hc_post_vec4_kernel(const float *__restrict__ branch, const float *__restrict__ residual,
                                    const float *__restrict__ gate, float *__restrict__ out,
                                    int hidden4, int branch_stride4, int gate_stride, int rows) {
    const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden4) return;
    const int row = idx / hidden4;
    const int c4 = idx % hidden4;
    const float4 b = reinterpret_cast<const float4 *>(branch)[size_t(row) * branch_stride4 + c4];
    const float *g = gate + size_t(row) * gate_stride;
    const float g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];
    const auto *res4 = reinterpret_cast<const float4 *>(residual) + size_t(row) * 4 * hidden4 + c4;
    auto *out4 = reinterpret_cast<float4 *>(out) + size_t(row) * 4 * hidden4 + c4;
    const float4 r0 = res4[0 * hidden4];
    const float4 r1 = res4[1 * hidden4];
    const float4 r2 = res4[2 * hidden4];
    const float4 r3 = res4[3 * hidden4];
    out4[0 * hidden4] = make_float4(fmaf(g0, b.x, r0.x), fmaf(g0, b.y, r0.y), fmaf(g0, b.z, r0.z), fmaf(g0, b.w, r0.w));
    out4[1 * hidden4] = make_float4(fmaf(g1, b.x, r1.x), fmaf(g1, b.y, r1.y), fmaf(g1, b.z, r1.z), fmaf(g1, b.w, r1.w));
    out4[2 * hidden4] = make_float4(fmaf(g2, b.x, r2.x), fmaf(g2, b.y, r2.y), fmaf(g2, b.z, r2.z), fmaf(g2, b.w, r2.w));
    out4[3 * hidden4] = make_float4(fmaf(g3, b.x, r3.x), fmaf(g3, b.y, r3.y), fmaf(g3, b.z, r3.z), fmaf(g3, b.w, r3.w));
}

void launch_cast_vec4(ggml_tensor *t, cudaStream_t stream, void *) {
    const auto *x = t->src[0];
    const size_t n4 = ggml_nelements(x) / 4;
    const int blocks = int((n4 + 255) / 256);
    if (x->type == GGML_TYPE_F32 && t->type == GGML_TYPE_F16) {
        cast_f32_to_f16_v4<<<blocks, 256, 0, stream>>>(
            static_cast<const float4 *>(x->data), static_cast<uint2 *>(t->data), n4);
    } else if (x->type == GGML_TYPE_F16 && t->type == GGML_TYPE_F32) {
        cast_f16_to_f32_v4<<<blocks, 256, 0, stream>>>(
            static_cast<const uint2 *>(x->data), static_cast<float4 *>(t->data), n4);
    } else {
        GGML_ABORT("cuda_cast_vec4 unsupported types");
    }
}

void launch_hc_post_vec4(ggml_tensor *t, cudaStream_t stream, void *) {
    const auto *branch = t->src[0];
    const auto *residual = t->src[1];
    const auto *gate = t->src[2];
    const int hidden4 = int(residual->ne[0]) / 4;
    const int rows = int(residual->ne[2]);
    const int branch_stride4 = int(branch->nb[1] / sizeof(float4));
    const int gate_stride = int(gate->nb[1] / sizeof(float));
    const int total = rows * hidden4;
    hc_post_vec4_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const float *>(branch->data), static_cast<const float *>(residual->data),
        static_cast<const float *>(gate->data), static_cast<float *>(t->data),
        hidden4, branch_stride4, gate_stride, rows);
}

} // namespace

ggml_tensor *hc_prefill_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps, ggml_tensor *&normalized,
                             ggml_tensor **combined, bool f16_norm) {
    const int64_t width = x->ne[0], branches = x->ne[1], rows = x->ne[2], count = ggml_nelements(x);
    GGML_ASSERT((width == 2048 || width == 2560) && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == width * branches);
    GGML_ASSERT(!combined || (x->op == GGML_OP_DSV4_HC_POST && !x->src[3]));
    ggml_tensor *args[]{combined ? x->src[1] : x, scale, x->src[0], x->src[2]};
    const int64_t norm_f32_elems = f16_norm ? (count / 2) : count;
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, (combined ? count : 0) + norm_f32_elems, 1, 1, 1, args, combined ? 4 : 2,
                             require_cuda, 1, nullptr);
    const size_t plane = count * sizeof(float);
    if (combined)
        *combined = ggml_view_3d(c, t, width, branches, rows, width * 4, width * branches * 4, 0);
    if (f16_norm) {
        normalized = ggml_view_3d(c, t, width / 2, branches, rows, width * 2, width * branches * 2, combined ? plane : 0);
        normalized->type = GGML_TYPE_F16;
        normalized->ne[0] = width;
        normalized->nb[0] = 2;
    } else {
        normalized = ggml_view_3d(c, t, width, branches, rows, width * 4, width * branches * 4, combined ? plane : 0);
    }
    std::memcpy(t->op_params + 6, &eps, sizeof eps);
    t->op_params[7] = f16_norm ? 1 : 0;
    qwenedge_cuda_attach(t, launch_norm, nullptr);
    ggml_set_name(t, "hc_prefill_norm");
    return t;
}

ggml_tensor *cuda_cast_vec4(ggml_context *c, ggml_tensor *x, ggml_type dst_type) {
    GGML_ASSERT(ggml_is_contiguous(x) && (ggml_nelements(x) % 4) == 0);
    ggml_tensor *args[]{x};
    auto *t = ggml_custom_4d(c, dst_type, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(t, launch_cast_vec4, nullptr);
    ggml_set_name(t, dst_type == GGML_TYPE_F16 ? "cuda_cast_f16_v4" : "cuda_cast_f32_v4");
    return t;
}

ggml_tensor *hc_prefill_post_vec4(ggml_context *c, ggml_tensor *branch, ggml_tensor *residual, ggml_tensor *gate) {
    GGML_ASSERT(residual->type == GGML_TYPE_F32 && ggml_is_contiguous(residual) && residual->ne[1] == 4 && (residual->ne[0] % 4) == 0);
    GGML_ASSERT(branch->type == GGML_TYPE_F32 && branch->nb[0] == sizeof(float) && (branch->nb[1] % 16) == 0);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && gate->nb[0] == sizeof(float));
    ggml_tensor *args[]{branch, residual, gate};
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2], residual->ne[3],
                             args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(t, launch_hc_post_vec4, nullptr);
    ggml_set_name(t, "hc_prefill_post_vec4");
    return t;
}
} // namespace qwenedge::native
