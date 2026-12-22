#include <cublas_v2.h>
#include "pdl.cuh"
#include "common.cuh"
#include "dispatch.hpp"
#include "prefill_ops.hpp"
static inline size_t int8_align256(size_t n) { return (n + 255u) & ~size_t(255u); }
static inline size_t int8_act_bytes(int M, int K) { return int8_align256(size_t(M) * size_t(K)) + int8_align256(size_t(M) * sizeof(float)); }
static inline void int8_act_ptrs(void *base, int M, int K, int8_t *&x_i8, float *&x_sc) {
    auto *p = static_cast<uint8_t *>(base);
    x_i8 = reinterpret_cast<int8_t *>(p);
    x_sc = reinterpret_cast<float *>(p + int8_align256(size_t(M) * size_t(K)));
}
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstring>
#include <deque>
#include <mutex>

namespace qwenedge::native {
namespace {
void require_cuda(ggml_tensor *, int, int, void *) { GGML_ABORT("Prefill operation requires CUDA"); }

static __device__ __forceinline__ float4 load_x4(const void *__restrict__ p, size_t idx4, int dtype) {
    if (dtype == 1) {
        const uint2 u = reinterpret_cast<const uint2 *>(p)[idx4];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    if (dtype == 2) {
        const uint2 u = reinterpret_cast<const uint2 *>(p)[idx4];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    return reinterpret_cast<const float4 *>(p)[idx4];
}

static __device__ __forceinline__ void load_x8(const void *__restrict__ p, size_t idx8, int dtype, float (&o)[8]) {
    if (dtype == 1) {
        const uint4 u = reinterpret_cast<const uint4 *>(p)[idx8];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
        o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
        return;
    }
    if (dtype == 2) {
        const uint4 u = reinterpret_cast<const uint4 *>(p)[idx8];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.w));
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
        o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
        return;
    }
    const float4 a = reinterpret_cast<const float4 *>(p)[idx8 * 2];
    const float4 b = reinterpret_cast<const float4 *>(p)[idx8 * 2 + 1];
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

static __device__ __forceinline__ uint4 pack_f16x8(const float (&v)[8]) {
    const __half2 h0 = __float22half2_rn(make_float2(v[0], v[1]));
    const __half2 h1 = __float22half2_rn(make_float2(v[2], v[3]));
    const __half2 h2 = __float22half2_rn(make_float2(v[4], v[5]));
    const __half2 h3 = __float22half2_rn(make_float2(v[6], v[7]));
    return make_uint4(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1),
                      *reinterpret_cast<const unsigned *>(&h2), *reinterpret_cast<const unsigned *>(&h3));
}

static __device__ __forceinline__ uint32_t pack_i8x4_f(float a, float b, float c, float d, float inv_sc) {
    const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(a * inv_sc)))));
    const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(b * inv_sc)))));
    const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(c * inv_sc)))));
    const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(d * inv_sc)))));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ uint2 pack_f16x4(float4 v) {
    const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    return make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
}

template <bool Post, bool F16In, bool F16Norm, bool WriteComb, bool F16Comb, int Width, int Threads>
__global__ void hc_prefill_normalize(const void *__restrict__ input, const float *__restrict__ scale,
                                     const float *__restrict__ branch, const float *__restrict__ gate,
                                     int branch_stride, int gate_stride, int branches, float epsilon,
                                     void *__restrict__ normalized, void *__restrict__ combined) {
    constexpr int vecs = (Width / 4) / Threads;
    const int row = int(blockIdx.x), h = row % branches, token = row / branches;
    const size_t base4 = size_t(row) * (Width / 4);
    const auto *sc4 = reinterpret_cast<const float4 *>(scale + size_t(h) * Width);
    const auto *br4 = Post ? reinterpret_cast<const float4 *>(branch + size_t(token) * branch_stride) : nullptr;
    const float gain = Post ? gate[size_t(token) * gate_stride + h] : 0.f;

    float4 v[vecs];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < vecs; ++j) {
        const int col4 = int(threadIdx.x) + j * Threads;
        float4 x4;
        if constexpr (F16In) {
            x4 = load_x4(input, base4 + col4, true);
        } else {
            x4 = reinterpret_cast<const float4 *>(input)[base4 + col4];
        }
        if constexpr (Post) {
            const float4 b4 = br4[col4];
            x4.x = fmaf(b4.x, gain, x4.x);
            x4.y = fmaf(b4.y, gain, x4.y);
            x4.z = fmaf(b4.z, gain, x4.z);
            x4.w = fmaf(b4.w, gain, x4.w);
        }
        if constexpr (WriteComb) {
            if constexpr (F16Comb) {
                reinterpret_cast<uint2 *>(combined)[base4 + col4] = pack_f16x4(x4);
            } else {
                reinterpret_cast<float4 *>(combined)[base4 + col4] = x4;
            }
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
            reinterpret_cast<uint2 *>(normalized)[base4 + col4] = pack_f16x4(out4);
        } else {
            reinterpret_cast<float4 *>(normalized)[base4 + col4] = out4;
        }
    }
}

void launch_norm(ggml_tensor *t, cudaStream_t stream, void *) {
    auto *x = t->src[0];
    const bool f16_in = x->type == GGML_TYPE_F16;
    const bool post = t->src[2] != nullptr;
    const int flags = t->op_params[7];
    const bool f16_norm = (flags & 1) != 0;
    const bool f16_comb = (flags & 2) != 0;
    const bool write_comb = (flags & 4) != 0;
    const int width = int(x->ne[0]), branches = int(x->ne[1]), rows = int(x->ne[2]);
    const size_t count = ggml_nelements(x);
    const size_t comb_bytes = write_comb ? count * (f16_comb ? sizeof(__half) : sizeof(float)) : 0;
    auto *base = static_cast<uint8_t *>(t->data);
    void *comb_ptr = write_comb ? static_cast<void *>(base) : nullptr;
    void *norm_ptr = static_cast<void *>(base + comb_bytes);
    float eps;
    std::memcpy(&eps, t->op_params + 6, sizeof eps);
    const float *scale = static_cast<const float *>(t->src[1]->data);
    const float *br = post ? static_cast<const float *>(t->src[2]->data) : nullptr;
    const float *gt = post ? static_cast<const float *>(t->src[3]->data) : nullptr;
    const int br_s = post ? int(t->src[2]->nb[1] / 4) : 0;
    const int gt_s = post ? int(t->src[3]->nb[1] / 4) : 0;

    auto dispatch = [&]<bool P, bool FI, bool FN, bool WC, bool FC>() {
        if (width == 2048)
            hc_prefill_normalize<P, FI, FN, WC, FC, 2048, 256><<<rows * branches, 256, 0, stream>>>(
                x->data, scale, br, gt, br_s, gt_s, branches, eps, norm_ptr, comb_ptr);
        else
            hc_prefill_normalize<P, FI, FN, WC, FC, 2560, 128><<<rows * branches, 128, 0, stream>>>(
                x->data, scale, br, gt, br_s, gt_s, branches, eps, norm_ptr, comb_ptr);
    };
    auto d3 = [&]<bool P, bool FI, bool FN>() {
        if (!write_comb) dispatch.template operator()<P, FI, FN, false, false>();
        else if (f16_comb) dispatch.template operator()<P, FI, FN, true, true>();
        else dispatch.template operator()<P, FI, FN, true, false>();
    };
    auto d2 = [&]<bool P, bool FI>() {
        if (f16_norm) d3.template operator()<P, FI, true>();
        else d3.template operator()<P, FI, false>();
    };
    if (post) {
        if (f16_in) d2.template operator()<true, true>();
        else d2.template operator()<true, false>();
    } else {
        if (f16_in) d2.template operator()<false, true>();
        else d2.template operator()<false, false>();
    }
}

__global__ void cast_f32_to_f16_v4(const float4 *__restrict__ src, uint2 *__restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    dst[i] = pack_f16x4(src[i]);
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
template <bool F16In, bool F16Out>
__global__ void hc_post_vec4_kernel(const void *__restrict__ branch, int br_dtype, const void *__restrict__ residual,
                                    const float *__restrict__ gate, void *__restrict__ out,
                                    int hidden4, int branch_stride4, int gate_stride, int rows) {
    const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden4) return;
    const int row = idx / hidden4;
    const int c4 = idx % hidden4;
    const size_t br_idx = size_t(row) * branch_stride4 + c4;
    const float4 b = br_dtype ? load_x4(branch, br_idx, br_dtype)
                              : reinterpret_cast<const float4 *>(branch)[br_idx];
    const float *g = gate + size_t(row) * gate_stride;
    const float g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];
    const size_t base = size_t(row) * 4 * hidden4 + c4;
    float4 r0, r1, r2, r3;
    if constexpr (F16In) {
        r0 = load_x4(residual, base + 0 * hidden4, true);
        r1 = load_x4(residual, base + 1 * hidden4, true);
        r2 = load_x4(residual, base + 2 * hidden4, true);
        r3 = load_x4(residual, base + 3 * hidden4, true);
    } else {
        const auto *res4 = reinterpret_cast<const float4 *>(residual) + base;
        r0 = res4[0 * hidden4];
        r1 = res4[1 * hidden4];
        r2 = res4[2 * hidden4];
        r3 = res4[3 * hidden4];
    }
    const float4 o0 = make_float4(fmaf(g0, b.x, r0.x), fmaf(g0, b.y, r0.y), fmaf(g0, b.z, r0.z), fmaf(g0, b.w, r0.w));
    const float4 o1 = make_float4(fmaf(g1, b.x, r1.x), fmaf(g1, b.y, r1.y), fmaf(g1, b.z, r1.z), fmaf(g1, b.w, r1.w));
    const float4 o2 = make_float4(fmaf(g2, b.x, r2.x), fmaf(g2, b.y, r2.y), fmaf(g2, b.z, r2.z), fmaf(g2, b.w, r2.w));
    const float4 o3 = make_float4(fmaf(g3, b.x, r3.x), fmaf(g3, b.y, r3.y), fmaf(g3, b.z, r3.z), fmaf(g3, b.w, r3.w));
    if constexpr (F16Out) {
        auto *out2 = reinterpret_cast<uint2 *>(out) + base;
        out2[0 * hidden4] = pack_f16x4(o0);
        out2[1 * hidden4] = pack_f16x4(o1);
        out2[2 * hidden4] = pack_f16x4(o2);
        out2[3 * hidden4] = pack_f16x4(o3);
    } else {
        auto *out4 = reinterpret_cast<float4 *>(out) + base;
        out4[0 * hidden4] = o0;
        out4[1 * hidden4] = o1;
        out4[2 * hidden4] = o2;
        out4[3 * hidden4] = o3;
    }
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
    const int br_dtype = (branch->type == GGML_TYPE_F16) ? 1 : (branch->type == GGML_TYPE_BF16 ? 2 : 0);
    const int branch_stride4 = int(branch->nb[1] / (br_dtype ? sizeof(uint2) : sizeof(float4)));
    const int gate_stride = int(gate->nb[1] / sizeof(float));
    const int total = rows * hidden4;
    const bool f16_in = residual->type == GGML_TYPE_F16;
    const bool f16_out = t->type == GGML_TYPE_F16;
    const int blocks = (total + 255) / 256;
    if (f16_in && f16_out)
        hc_post_vec4_kernel<true, true><<<blocks, 256, 0, stream>>>(
            branch->data, br_dtype, residual->data,
            static_cast<const float *>(gate->data), t->data, hidden4, branch_stride4, gate_stride, rows);
    else if (f16_in)
        hc_post_vec4_kernel<true, false><<<blocks, 256, 0, stream>>>(
            branch->data, br_dtype, residual->data,
            static_cast<const float *>(gate->data), t->data, hidden4, branch_stride4, gate_stride, rows);
    else if (f16_out)
        hc_post_vec4_kernel<false, true><<<blocks, 256, 0, stream>>>(
            branch->data, br_dtype, residual->data,
            static_cast<const float *>(gate->data), t->data, hidden4, branch_stride4, gate_stride, rows);
    else
        hc_post_vec4_kernel<false, false><<<blocks, 256, 0, stream>>>(
            branch->data, br_dtype, residual->data,
            static_cast<const float *>(gate->data), t->data, hidden4, branch_stride4, gate_stride, rows);
}

__global__ void attn_gate_mul_vec4_kernel(const float4 *__restrict__ a, const float4 *__restrict__ full,
                                          float4 *__restrict__ out, int hd4, int heads, int full_stride4, int total4) {
    const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int d4 = idx % hd4;
    const int rem = idx / hd4;
    const int h = rem % heads;
    const int row = rem / heads;
    const float4 av = a[idx];
    const float4 gv = full[size_t(row) * full_stride4 + size_t(h) * (2 * hd4) + hd4 + d4];
    auto sig = [](float v) -> float { return 1.0f / (1.0f + expf(-v)); };
    out[idx] = make_float4(av.x * sig(gv.x), av.y * sig(gv.y), av.z * sig(gv.z), av.w * sig(gv.w));
}

void launch_attn_gate_mul_vec4(ggml_tensor *t, cudaStream_t stream, void *) {
    const auto *a = t->src[0];
    const auto *full = t->src[1];
    const int hd4 = t->op_params[6] / 4;
    const int heads = t->op_params[7];
    const int full_stride4 = int(full->nb[1] / sizeof(float4));
    const int total4 = int(ggml_nelements(a) / 4);
    attn_gate_mul_vec4_kernel<<<(total4 + 255) / 256, 256, 0, stream>>>(
        static_cast<const float4 *>(a->data), static_cast<const float4 *>(full->data),
        static_cast<float4 *>(t->data), hd4, heads, full_stride4, total4);
}

template <bool F16In>
__global__ void hc_mean_copy_vec4_kernel(const void *__restrict__ x, float4 *__restrict__ dst,
                                         int h4, int src_row0, int dst_row0, int count) {
    const int idx = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    const int total4 = count * h4;
    if (idx >= total4) return;
    const int r = idx / h4;
    const int c4 = idx % h4;
    const size_t src_base4 = size_t(src_row0 + r) * (4 * size_t(h4)) + c4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const size_t off = src_base4 + size_t(b) * h4;
        if constexpr (F16In) {
            const float4 v = load_x4(x, off, true);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        } else {
            const float4 v = reinterpret_cast<const float4 *>(x)[off];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    dst[size_t(dst_row0 + r) * h4 + c4] = make_float4(0.25f * acc.x, 0.25f * acc.y, 0.25f * acc.z, 0.25f * acc.w);
}

void launch_hc_mean_copy_vec4(ggml_tensor *t, cudaStream_t stream, void *) {
    const auto *x = t->src[0];
    auto *dst = t->src[1];
    const int h4 = int(x->ne[0] / 4);
    const uint32_t packed = static_cast<uint32_t>(t->op_params[6]);
    const int src_row0 = int(packed >> 16);
    const int dst_row0 = int(packed & 0xFFFFu);
    const int count = t->op_params[7];
    const int total4 = count * h4;
    if (total4 <= 0) return;
    const int blocks = (total4 + 255) / 256;
    if (x->type == GGML_TYPE_F16) {
        hc_mean_copy_vec4_kernel<true><<<blocks, 256, 0, stream>>>(
            x->data, static_cast<float4 *>(dst->data), h4, src_row0, dst_row0, count);
    } else {
        hc_mean_copy_vec4_kernel<false><<<blocks, 256, 0, stream>>>(
            x->data, static_cast<float4 *>(dst->data), h4, src_row0, dst_row0, count);
    }
}

// Single-pass fused HC [optional post-add] + RMSNorm + per-token INT8 quantize (grid=rows, block=256).
// Reads branch[token] ONCE across all 4 branches, supports F16 residual in/out to halve DRAM traffic,
// and caches normalized[4*Width] in SMEM (16-20 KB) so INT8 quantization pays ZERO extra global reads.
template <bool Post, bool F16In, bool F16Norm, bool WriteComb, bool F16Comb, bool SkipNorm, int Width>
__global__ void __launch_bounds__(256, 3) hc_prefill_norm_int8_kernel(
        const void *__restrict__ input, const float *__restrict__ scale,
        const void *__restrict__ branch, const float *__restrict__ gate,
        int branch_stride, int gate_stride, float epsilon,
        void *__restrict__ normalized, void *__restrict__ combined,
        int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
        float *__restrict__ inv_rms_out,
        int br_dtype, const void *__restrict__ shared, bool sh_f16, int sh_stride,
        const float *__restrict__ sh_gate, int sh_gate_stride,
        const float *__restrict__ w_inject = nullptr, float *__restrict__ inj_out = nullptr) {
    constexpr int W4 = Width / 4;
    constexpr int vecs = W4 / 256;
    const int token = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    __shared__ __half s_norm[4 * Width];
    __shared__ float s_partial[8];
    __shared__ float s_inv_sc;

    const size_t br_base4 = Post ? size_t(token) * size_t(branch_stride >> 2) : 0;
    const size_t sh_base4 = (Post && shared) ? size_t(token) * size_t(sh_stride >> 2) : 0;
    const float sh_g = (Post && shared && sh_gate)
        ? __frcp_rn(1.0f + __expf(-__ldg(sh_gate + size_t(token) * sh_gate_stride)))
        : (Post && shared ? 1.0f : 0.0f);
    float4 br_cache[(W4 % 256) == 0 ? vecs : 3];
    if constexpr (Post) {
        if constexpr ((W4 % 256) == 0) {
            #pragma unroll
            for (int j = 0; j < vecs; ++j) {
                const int col4 = tid + j * 256;
                float4 b4 = br_dtype ? load_x4(branch, br_base4 + col4, br_dtype)
                                     : reinterpret_cast<const float4 *>(branch)[br_base4 + col4];
                if (shared) {
                    const float4 s4 = sh_f16 ? load_x4(shared, sh_base4 + col4, true)
                                             : reinterpret_cast<const float4 *>(shared)[sh_base4 + col4];
                    b4.x = fmaf(s4.x, sh_g, b4.x);
                    b4.y = fmaf(s4.y, sh_g, b4.y);
                    b4.z = fmaf(s4.z, sh_g, b4.z);
                    b4.w = fmaf(s4.w, sh_g, b4.w);
                }
                br_cache[j] = b4;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int col4 = tid + j * 256;
                if (col4 < W4) {
                    float4 b4 = br_dtype ? load_x4(branch, br_base4 + col4, br_dtype)
                                         : reinterpret_cast<const float4 *>(branch)[br_base4 + col4];
                    if (shared) {
                        const float4 s4 = sh_f16 ? load_x4(shared, sh_base4 + col4, true)
                                                 : reinterpret_cast<const float4 *>(shared)[sh_base4 + col4];
                        b4.x = fmaf(s4.x, sh_g, b4.x);
                        b4.y = fmaf(s4.y, sh_g, b4.y);
                        b4.z = fmaf(s4.z, sh_g, b4.z);
                        b4.w = fmaf(s4.w, sh_g, b4.w);
                    }
                    br_cache[j] = b4;
                }
            }
        }
    }

    float tok_max = 0.0f;
    for (int h = 0; h < 4; ++h) {
        const size_t row = size_t(token) * 4 + h;
        const size_t base4 = row * W4;
        const auto *sc4 = reinterpret_cast<const float4 *>(scale + size_t(h) * Width);
        const float gain = Post ? gate[size_t(token) * gate_stride + h] : 0.f;

        float sum = 0.0f;
        if constexpr ((W4 % 256) == 0) {
            float4 v[vecs];
            #pragma unroll
            for (int j = 0; j < vecs; ++j) {
                const int col4 = tid + j * 256;
                float4 x4;
                if constexpr (F16In) {
                    x4 = load_x4(input, base4 + col4, true);
                } else {
                    x4 = reinterpret_cast<const float4 *>(input)[base4 + col4];
                }
                if constexpr (Post) {
                    const float4 b4 = br_cache[j];
                    x4.x = fmaf(b4.x, gain, x4.x);
                    x4.y = fmaf(b4.y, gain, x4.y);
                    x4.z = fmaf(b4.z, gain, x4.z);
                    x4.w = fmaf(b4.w, gain, x4.w);
                }
                if constexpr (WriteComb) {
                    if constexpr (F16Comb) {
                        reinterpret_cast<uint2 *>(combined)[base4 + col4] = pack_f16x4(x4);
                    } else {
                        reinterpret_cast<float4 *>(combined)[base4 + col4] = x4;
                    }
                }
                v[j] = x4;
                sum = fmaf(x4.x, x4.x, sum);
                sum = fmaf(x4.y, x4.y, sum);
                sum = fmaf(x4.z, x4.z, sum);
                sum = fmaf(x4.w, x4.w, sum);
            }
            sum = block_reduce<block_reduce_method::SUM, 256>(sum, s_partial);
            const float inv = rsqrtf(sum / float(Width) + epsilon);
            if constexpr (SkipNorm) {
                if (tid == 0) inv_rms_out[size_t(token) * 4 + h] = inv;
            }
            uint2 *s_dst = reinterpret_cast<uint2 *>(s_norm + size_t(h) * Width);
            #pragma unroll
            for (int j = 0; j < vecs; ++j) {
                const int col4 = tid + j * 256;
                const float4 s4 = sc4[col4];
                const float4 out4 = make_float4((v[j].x * inv) * s4.x, (v[j].y * inv) * s4.y,
                                                (v[j].z * inv) * s4.z, (v[j].w * inv) * s4.w);
                tok_max = fmaxf(tok_max, fmaxf(fmaxf(fabsf(out4.x), fabsf(out4.y)), fmaxf(fabsf(out4.z), fabsf(out4.w))));
                const uint2 u = pack_f16x4(out4);
                s_dst[col4] = u;
                if constexpr (!SkipNorm) {
                    if constexpr (F16Norm) {
                        reinterpret_cast<uint2 *>(normalized)[base4 + col4] = u;
                    } else {
                        reinterpret_cast<float4 *>(normalized)[base4 + col4] = out4;
                    }
                }
            }
        } else {
            float4 v[3];
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int col4 = tid + j * 256;
                if (col4 < W4) {
                    float4 x4;
                    if constexpr (F16In) {
                        x4 = load_x4(input, base4 + col4, true);
                    } else {
                        x4 = reinterpret_cast<const float4 *>(input)[base4 + col4];
                    }
                    if constexpr (Post) {
                        const float4 b4 = br_cache[j];
                        x4.x = fmaf(b4.x, gain, x4.x);
                        x4.y = fmaf(b4.y, gain, x4.y);
                        x4.z = fmaf(b4.z, gain, x4.z);
                        x4.w = fmaf(b4.w, gain, x4.w);
                    }
                    if constexpr (WriteComb) {
                        if constexpr (F16Comb) {
                            reinterpret_cast<uint2 *>(combined)[base4 + col4] = pack_f16x4(x4);
                        } else {
                            reinterpret_cast<float4 *>(combined)[base4 + col4] = x4;
                        }
                    }
                    v[j] = x4;
                    sum = fmaf(x4.x, x4.x, sum);
                    sum = fmaf(x4.y, x4.y, sum);
                    sum = fmaf(x4.z, x4.z, sum);
                    sum = fmaf(x4.w, x4.w, sum);
                }
            }
            sum = block_reduce<block_reduce_method::SUM, 256>(sum, s_partial);
            const float inv = rsqrtf(sum / float(Width) + epsilon);
            if constexpr (SkipNorm) {
                if (tid == 0) inv_rms_out[size_t(token) * 4 + h] = inv;
            }
            uint2 *s_dst = reinterpret_cast<uint2 *>(s_norm + size_t(h) * Width);
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int col4 = tid + j * 256;
                if (col4 < W4) {
                    const float4 s4 = sc4[col4];
                    const float4 out4 = make_float4((v[j].x * inv) * s4.x, (v[j].y * inv) * s4.y,
                                                    (v[j].z * inv) * s4.z, (v[j].w * inv) * s4.w);
                    tok_max = fmaxf(tok_max, fmaxf(fmaxf(fabsf(out4.x), fabsf(out4.y)), fmaxf(fabsf(out4.z), fabsf(out4.w))));
                    const uint2 u = pack_f16x4(out4);
                    s_dst[col4] = u;
                    if constexpr (!SkipNorm) {
                        if constexpr (F16Norm) {
                            reinterpret_cast<uint2 *>(normalized)[base4 + col4] = u;
                        } else {
                            reinterpret_cast<float4 *>(normalized)[base4 + col4] = out4;
                        }
                    }
                }
            }
        }
    }

    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) tok_max = fmaxf(tok_max, __shfl_xor_sync(0xFFFFFFFFu, tok_max, off));
    if (lane == 0) s_partial[warp] = tok_max;
    __syncthreads();
    if (tid == 0) {
        float mval = s_partial[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mval = fmaxf(mval, s_partial[w]);
        dst_sc[token] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
        s_inv_sc = mval > 0.0f ? (127.0f / mval) : 0.0f;
    }
    __syncthreads();
    const float inv_sc = s_inv_sc;
    const uint2 *s_src = reinterpret_cast<const uint2 *>(s_norm);
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(token) * (4 * Width));
    for (int i = tid; i < 4 * W4; i += 256) {
        const uint2 u = s_src[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f0.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f0.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f1.x * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(f1.y * inv_sc)))));
        out_u32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (w_inject && inj_out) {
        __shared__ float s_inj_fb[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 *wi4 = reinterpret_cast<const float4 *>(w_inject + size_t(r) * (4 * Width));
            float acc = 0.0f;
            for (int i = tid; i < 4 * W4; i += 256) {
                const uint2 u = s_src[i];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                const float4 w4 = __ldg(wi4 + i);
                acc = fmaf(f0.x, w4.x, fmaf(f0.y, w4.y, fmaf(f1.x, w4.z, fmaf(f1.y, w4.w, acc))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) s_inj_fb[r][warp] = acc;
        }
        __syncthreads();
        if (tid < 4) {
            float sum_i = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum_i += s_inj_fb[tid][w];
            inj_out[size_t(token) * 4 + tid] = 2.0f * __frcp_rn(1.0f + __expf(-0.25f * sum_i));
        }
    }
}


// Fast 512-thread (4 branches x 128 threads) register-resident uint4-vectorized HC Prefill [post+shared] + RMSNorm + INT8.
// Zero s_norm SMEM, 100% occupancy (3 CTAs/SM on sm_120), 128-bit coalesced F16/BF16 loads/stores, 64-bit INT8 stores, 2 syncs total.
template <bool Post, bool F16In, bool WriteComb, bool F16Comb, bool HasInj, int Width>
__global__ void __launch_bounds__(512, 2) hc_prefill_norm_int8_fast_kernel(
        const void *__restrict__ input, const float *__restrict__ scale,
        const void *__restrict__ branch, const float *__restrict__ gate,
        int branch_stride, int gate_stride, float epsilon,
        void *__restrict__ combined,
        int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
        float *__restrict__ inv_rms_out,
        int br_dtype, const void *__restrict__ shared, bool sh_f16, int sh_stride,
        const float *__restrict__ sh_gate, int sh_gate_stride,
        const float *__restrict__ w_inject, float *__restrict__ inj_out) {
    constexpr int W8 = Width / 8;           // 256 for 2048, 320 for 2560
    constexpr int NV = (W8 + 127) / 128;    // 2 for 2048, 3 for 2560
    const int token = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int h     = tid >> 7;             // 0..3
    const int ltid  = tid & 127;            // 0..127
    const int lwarp = ltid >> 5;            // 0..3
    const int lane  = ltid & 31;            // 0..31

    __shared__ float s_sum[4][4];
    __shared__ float s_max[4][4];
    __shared__ float s_inj[4][16];

    const size_t base8 = (size_t(token) * 4 + h) * W8;
    const size_t br_base8 = Post ? size_t(token) * size_t(branch_stride >> 3) : 0;
    const size_t sh_base8 = (Post && shared) ? size_t(token) * size_t(sh_stride >> 3) : 0;
    const float gain = Post ? __ldg(gate + size_t(token) * gate_stride + h) : 0.0f;
    const float sh_g = (Post && shared && sh_gate)
        ? __frcp_rn(1.0f + __expf(-__ldg(sh_gate + size_t(token) * sh_gate_stride)))
        : (Post && shared ? 1.0f : 0.0f);

    float v[NV][8];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int col8 = ltid + j * 128;
        if (W8 % 128 == 0 || col8 < W8) {
            load_x8(input, base8 + col8, F16In ? 1 : 0, v[j]);
            if constexpr (Post) {
                float b[8];
                load_x8(branch, br_base8 + col8, br_dtype, b);
                if (shared) {
                    float shv[8];
                    load_x8(shared, sh_base8 + col8, sh_f16 ? 1 : 0, shv);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) b[e] = fmaf(shv[e], sh_g, b[e]);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) v[j][e] = fmaf(b[e], gain, v[j][e]);
            }
            if constexpr (WriteComb) {
                if constexpr (F16Comb) {
                    reinterpret_cast<uint4 *>(combined)[base8 + col8] = pack_f16x8(v[j]);
                } else {
                    reinterpret_cast<float4 *>(combined)[(base8 + col8) * 2]     = make_float4(v[j][0], v[j][1], v[j][2], v[j][3]);
                    reinterpret_cast<float4 *>(combined)[(base8 + col8) * 2 + 1] = make_float4(v[j][4], v[j][5], v[j][6], v[j][7]);
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) sum = fmaf(v[j][e], v[j][e], sum);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_sum[h][lwarp] = sum;
    __syncthreads();

    const float bsum = s_sum[h][0] + s_sum[h][1] + s_sum[h][2] + s_sum[h][3];
    const float inv = rsqrtf(bsum / float(Width) + epsilon);
    if (ltid == 0) inv_rms_out[size_t(token) * 4 + h] = inv;

    const float4 *sc4 = reinterpret_cast<const float4 *>(scale + size_t(h) * Width);
    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int col8 = ltid + j * 128;
        if (W8 % 128 == 0 || col8 < W8) {
            const float4 s0 = __ldg(sc4 + col8 * 2);
            const float4 s1 = __ldg(sc4 + col8 * 2 + 1);
            v[j][0] = (v[j][0] * inv) * s0.x;
            v[j][1] = (v[j][1] * inv) * s0.y;
            v[j][2] = (v[j][2] * inv) * s0.z;
            v[j][3] = (v[j][3] * inv) * s0.w;
            v[j][4] = (v[j][4] * inv) * s1.x;
            v[j][5] = (v[j][5] * inv) * s1.y;
            v[j][6] = (v[j][6] * inv) * s1.z;
            v[j][7] = (v[j][7] * inv) * s1.w;
            #pragma unroll
            for (int e = 0; e < 8; ++e) lmax = fmaxf(lmax, fabsf(v[j][e]));
        }
    }
    if constexpr (HasInj) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 *wi4 = reinterpret_cast<const float4 *>(
                w_inject + size_t(r) * (4 * Width) + size_t(h) * Width);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < NV; ++j) {
                const int col8 = ltid + j * 128;
                if (W8 % 128 == 0 || col8 < W8) {
                    const float4 w0 = __ldg(wi4 + col8 * 2);
                    const float4 w1 = __ldg(wi4 + col8 * 2 + 1);
                    acc = fmaf(v[j][0], w0.x, fmaf(v[j][1], w0.y, fmaf(v[j][2], w0.z, fmaf(v[j][3], w0.w, acc))));
                    acc = fmaf(v[j][4], w1.x, fmaf(v[j][5], w1.y, fmaf(v[j][6], w1.z, fmaf(v[j][7], w1.w, acc))));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) s_inj[r][h * 4 + lwarp] = acc;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_max[h][lwarp] = lmax;
    __syncthreads();

    if constexpr (HasInj) {
        if (tid < 4) {
            float sum_i = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) sum_i += s_inj[tid][k];
            inj_out[size_t(token) * 4 + tid] = 2.0f * __frcp_rn(1.0f + __expf(-0.25f * sum_i));
        }
    }

    float mval = (lane < 16) ? s_max[lane >> 2][lane & 3] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) mval = fmaxf(mval, __shfl_xor_sync(0xFFFFFFFFu, mval, off));
    mval = __shfl_sync(0xFFFFFFFFu, mval, 0);
    if (tid == 0) dst_sc[token] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
    const float inv_sc = mval > 0.0f ? (127.0f / mval) : 0.0f;

    uint2 *out_u2 = reinterpret_cast<uint2 *>(dst_i8 + size_t(token) * (4 * Width)) + size_t(h) * W8;
    #pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int col8 = ltid + j * 128;
        if (W8 % 128 == 0 || col8 < W8) {
            const uint32_t lo = pack_i8x4_f(v[j][0], v[j][1], v[j][2], v[j][3], inv_sc);
            const uint32_t hi = pack_i8x4_f(v[j][4], v[j][5], v[j][6], v[j][7], inv_sc);
            out_u2[col8] = make_uint2(lo, hi);
        }
    }
}

// Fast 4-branch-parallel register-resident HC Decode [post-add + shared] + RMSNorm + INT8 quantize (rows <= 8).
// 1024 threads = 4 branch groups x 256 threads: ALL 4 branches run simultaneously with ZERO s_norm SMEM and only 2 syncs!
template <bool Post, bool WriteComb, int Width>
__global__ void __launch_bounds__(1024, 1) hc_decode_norm_int8_kernel(
        const float *__restrict__ input, const float *__restrict__ scale,
        const void *__restrict__ branch, const float *__restrict__ gate,
        int branch_stride, int gate_stride, float epsilon,
        float *__restrict__ normalized, float *__restrict__ combined,
        int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
        int br_dtype, const void *__restrict__ shared, bool sh_f16, int sh_stride,
        const float *__restrict__ sh_gate, int sh_gate_stride) {
    pdl_wait();
    constexpr int W4 = Width / 4; // 512 for 2048, 640 for 2560
    const int token = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int h     = tid >> 8;   // 0..3 (branch!)
    const int ltid  = tid & 255;  // 0..255 (within branch)
    const int lwarp = ltid >> 5;  // 0..7
    const int lane  = ltid & 31;  // 0..31

    __shared__ float s_sum[4][8];
    __shared__ float s_max[4][8];
    __shared__ float s_inv_sc;

    const size_t base4 = (size_t(token) * 4 + h) * W4;
    const float4 *in4 = reinterpret_cast<const float4 *>(input) + base4;
    const float4 *sc4 = reinterpret_cast<const float4 *>(scale + size_t(h) * Width);
    const float gain = Post ? __ldg(gate + size_t(token) * gate_stride + h) : 0.0f;
    const size_t br_base4 = Post ? size_t(token) * size_t(branch_stride >> 2) : 0;
    const size_t sh_base4 = (Post && shared) ? size_t(token) * size_t(sh_stride >> 2) : 0;
    const float sh_g = (Post && shared && sh_gate)
        ? __frcp_rn(1.0f + __expf(-__ldg(sh_gate + size_t(token) * sh_gate_stride)))
        : (Post && shared ? 1.0f : 0.0f);

    constexpr int nvecs = (W4 + 255) / 256; // 2 for 2048, 3 for 2560
    float4 v[nvecs];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < nvecs; ++j) {
        const int col4 = ltid + j * 256;
        if (col4 < W4) {
            float4 x4 = __ldg(in4 + col4);
            if constexpr (Post) {
                float4 b4 = br_dtype ? load_x4(branch, br_base4 + col4, br_dtype)
                                     : __ldg(reinterpret_cast<const float4 *>(branch) + br_base4 + col4);
                if (shared) {
                    const float4 s4 = sh_f16 ? load_x4(shared, sh_base4 + col4, true)
                                             : __ldg(reinterpret_cast<const float4 *>(shared) + sh_base4 + col4);
                    b4.x = fmaf(s4.x, sh_g, b4.x);
                    b4.y = fmaf(s4.y, sh_g, b4.y);
                    b4.z = fmaf(s4.z, sh_g, b4.z);
                    b4.w = fmaf(s4.w, sh_g, b4.w);
                }
                x4.x = fmaf(b4.x, gain, x4.x);
                x4.y = fmaf(b4.y, gain, x4.y);
                x4.z = fmaf(b4.z, gain, x4.z);
                x4.w = fmaf(b4.w, gain, x4.w);
            }
            if constexpr (WriteComb) {
                reinterpret_cast<float4 *>(combined)[base4 + col4] = x4;
            }
            v[j] = x4;
            sum = fmaf(x4.x, x4.x, sum);
            sum = fmaf(x4.y, x4.y, sum);
            sum = fmaf(x4.z, x4.z, sum);
            sum = fmaf(x4.w, x4.w, sum);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_sum[h][lwarp] = sum;
    __syncthreads();

    float bsum = s_sum[h][0] + s_sum[h][1] + s_sum[h][2] + s_sum[h][3]
               + s_sum[h][4] + s_sum[h][5] + s_sum[h][6] + s_sum[h][7];
    const float inv = rsqrtf(bsum / float(Width) + epsilon);

    float lmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < nvecs; ++j) {
        const int col4 = ltid + j * 256;
        if (col4 < W4) {
            const float4 s4 = __ldg(sc4 + col4);
            const float4 out4 = make_float4((v[j].x * inv) * s4.x, (v[j].y * inv) * s4.y,
                                            (v[j].z * inv) * s4.z, (v[j].w * inv) * s4.w);
            v[j] = out4;
            reinterpret_cast<float4 *>(normalized)[base4 + col4] = out4;
            lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(out4.x), fabsf(out4.y)), fmaxf(fabsf(out4.z), fabsf(out4.w))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_max[h][lwarp] = lmax;
    __syncthreads();

    if (tid == 0) {
        float mval = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int w = 0; w < 8; ++w) mval = fmaxf(mval, s_max[b][w]);
        }
        dst_sc[token] = mval > 0.0f ? (mval / 127.0f) : 1.0f;
        s_inv_sc = mval > 0.0f ? (127.0f / mval) : 0.0f;
    }
    __syncthreads();

    pdl_launch_dependents();
    const float inv_sc = s_inv_sc;
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(token) * (4 * Width)) + size_t(h) * W4;
    #pragma unroll
    for (int j = 0; j < nvecs; ++j) {
        const int col4 = ltid + j * 256;
        if (col4 < W4) {
            const float4 o = v[j];
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(o.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(o.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(o.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(o.w * inv_sc)))));
            out_u32[col4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

struct NormInt8Ctx {
    const float *w_inject;
    void        *wait_event;
};

static NormInt8Ctx *alloc_norm_int8_ctx(const NormInt8Ctx &v) {
    static std::mutex mu;
    static std::deque<NormInt8Ctx> pool;
    std::lock_guard<std::mutex> lock(mu);
    for (auto &e : pool) {
        if (e.w_inject == v.w_inject && e.wait_event == v.wait_event) return &e;
    }
    pool.push_back(v);
    return &pool.back();
}

void launch_norm_int8(ggml_tensor *t, cudaStream_t stream, void *opaque) {
    const auto *ctx = static_cast<const NormInt8Ctx *>(opaque);
    if (ctx && ctx->wait_event) {
        const cudaError_t e = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(ctx->wait_event), 0);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
    auto *x = t->src[0];
    const bool f16_in = x->type == GGML_TYPE_F16;
    const bool post = t->src[2] != nullptr;
    const int flags = t->op_params[7];
    const bool f16_norm = (flags & 1) != 0;
    const bool f16_comb = (flags & 2) != 0;
    const bool write_comb = (flags & 4) != 0;
    const bool skip_norm = (flags & 8) != 0;
    const bool has_w_inj = (flags & 16) != 0;
    const int width = int(x->ne[0]), rows = int(x->ne[2]);
    const int K = width * 4;
    const size_t count = ggml_nelements(x);
    const size_t comb_bytes = write_comb ? count * (f16_comb ? sizeof(__half) : sizeof(float)) : 0;
    const size_t norm_bytes = skip_norm ? (size_t(rows) * 4 * sizeof(float)) : (count * (f16_norm ? sizeof(__half) : sizeof(float)));
    const size_t inj_bytes = has_w_inj ? (size_t(rows) * 4 * sizeof(float)) : 0;
    const size_t qx_off = int8_align256(comb_bytes + norm_bytes + inj_bytes);
    auto *base = static_cast<uint8_t *>(t->data);
    void *comb_ptr = write_comb ? static_cast<void *>(base) : nullptr;
    void *norm_ptr = skip_norm ? nullptr : static_cast<void *>(base + comb_bytes);
    float *irms_ptr = skip_norm ? reinterpret_cast<float *>(base + comb_bytes) : nullptr;
    const float *w_inj_ptr = (has_w_inj && ctx) ? ctx->w_inject : nullptr;
    float *inj_ptr = has_w_inj ? reinterpret_cast<float *>(base + comb_bytes + norm_bytes) : nullptr;
    int8_t *x_i8 = nullptr;
    float *x_sc = nullptr;
    int8_act_ptrs(base + qx_off, rows, K, x_i8, x_sc);
    float eps;
    std::memcpy(&eps, t->op_params + 6, sizeof eps);
    const float *scale = static_cast<const float *>(t->src[1]->data);
    const void *br = post ? t->src[2]->data : nullptr;
    const int br_dtype = !post ? 0 : (t->src[2]->type == GGML_TYPE_F16 ? 1 : (t->src[2]->type == GGML_TYPE_BF16 ? 2 : 0));
    const float *gt = post ? static_cast<const float *>(t->src[3]->data) : nullptr;
    const int br_s = post ? int(t->src[2]->nb[1] / (br_dtype ? sizeof(uint16_t) : sizeof(float))) : 0;
    const int gt_s = post ? int(t->src[3]->nb[1] / 4) : 0;
    const void *sh = (post && t->src[4]) ? t->src[4]->data : nullptr;
    const bool sh_f16 = (post && t->src[4]) && t->src[4]->type == GGML_TYPE_F16;
    const int sh_s = (post && t->src[4]) ? int(t->src[4]->nb[1] / (sh_f16 ? sizeof(ggml_fp16_t) : sizeof(float))) : 0;
    const float *sh_gt = (post && t->src[5]) ? static_cast<const float *>(t->src[5]->data) : nullptr;
    const int sh_gt_s = (post && t->src[5]) ? int(t->src[5]->nb[1] / 4) : 0;

    if (rows <= 8 && !skip_norm && !f16_in && !f16_norm && !f16_comb) {
        auto run_dec = [&]<bool P, bool WC>() {
            if (width == 2048)
                launch_pdl(hc_decode_norm_int8_kernel<P, WC, 2048>, dim3(rows), dim3(1024), 0, stream,
                    static_cast<const float *>(x->data), scale, br, gt, br_s, gt_s, eps,
                    static_cast<float *>(norm_ptr), static_cast<float *>(comb_ptr),
                    x_i8, x_sc, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s);
            else
                launch_pdl(hc_decode_norm_int8_kernel<P, WC, 2560>, dim3(rows), dim3(1024), 0, stream,
                    static_cast<const float *>(x->data), scale, br, gt, br_s, gt_s, eps,
                    static_cast<float *>(norm_ptr), static_cast<float *>(comb_ptr),
                    x_i8, x_sc, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s);
        };
        if (post) {
            if (write_comb) run_dec.template operator()<true, true>();
            else run_dec.template operator()<true, false>();
        } else {
            if (write_comb) run_dec.template operator()<false, true>();
            else run_dec.template operator()<false, false>();
        }
        return;
    }

    const bool fast_align =
        ((reinterpret_cast<uintptr_t>(x->data) & 15u) == 0) &&
        (!write_comb || (reinterpret_cast<uintptr_t>(comb_ptr) & 15u) == 0) &&
        (!post || (((reinterpret_cast<uintptr_t>(br) & 15u) == 0) && (br_s & 7) == 0)) &&
        (!sh || (((reinterpret_cast<uintptr_t>(sh) & 15u) == 0) && (sh_s & 7) == 0));

    auto dispatch = [&]<bool P, bool FI, bool FN, bool WC, bool FC>() {
        if (skip_norm && fast_align) {
            if (has_w_inj) {
                if (width == 2048)
                    hc_prefill_norm_int8_fast_kernel<P, FI, WC, FC, true, 2048><<<rows, 512, 0, stream>>>(
                        x->data, scale, br, gt, br_s, gt_s, eps, comb_ptr, x_i8, x_sc, irms_ptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s, w_inj_ptr, inj_ptr);
                else
                    hc_prefill_norm_int8_fast_kernel<P, FI, WC, FC, true, 2560><<<rows, 512, 0, stream>>>(
                        x->data, scale, br, gt, br_s, gt_s, eps, comb_ptr, x_i8, x_sc, irms_ptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s, w_inj_ptr, inj_ptr);
            } else {
                if (width == 2048)
                    hc_prefill_norm_int8_fast_kernel<P, FI, WC, FC, false, 2048><<<rows, 512, 0, stream>>>(
                        x->data, scale, br, gt, br_s, gt_s, eps, comb_ptr, x_i8, x_sc, irms_ptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s, nullptr, nullptr);
                else
                    hc_prefill_norm_int8_fast_kernel<P, FI, WC, FC, false, 2560><<<rows, 512, 0, stream>>>(
                        x->data, scale, br, gt, br_s, gt_s, eps, comb_ptr, x_i8, x_sc, irms_ptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s, nullptr, nullptr);
            }
        } else if (skip_norm) {
            if (width == 2048)
                hc_prefill_norm_int8_kernel<P, FI, false, WC, FC, true, 2048><<<rows, 256, 0, stream>>>(
                    x->data, scale, br, gt, br_s, gt_s, eps, nullptr, comb_ptr, x_i8, x_sc, irms_ptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s, w_inj_ptr, inj_ptr);
            else
                hc_prefill_norm_int8_kernel<P, FI, false, WC, FC, true, 2560><<<rows, 256, 0, stream>>>(
                    x->data, scale, br, gt, br_s, gt_s, eps, nullptr, comb_ptr, x_i8, x_sc, irms_ptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s, w_inj_ptr, inj_ptr);
        } else {
            if (width == 2048)
                hc_prefill_norm_int8_kernel<P, FI, FN, WC, FC, false, 2048><<<rows, 256, 0, stream>>>(
                    x->data, scale, br, gt, br_s, gt_s, eps, norm_ptr, comb_ptr, x_i8, x_sc, nullptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s);
            else
                hc_prefill_norm_int8_kernel<P, FI, FN, WC, FC, false, 2560><<<rows, 256, 0, stream>>>(
                    x->data, scale, br, gt, br_s, gt_s, eps, norm_ptr, comb_ptr, x_i8, x_sc, nullptr, br_dtype, sh, sh_f16, sh_s, sh_gt, sh_gt_s);
        }
    };
    auto d3 = [&]<bool P, bool FI, bool FN>() {
        if (!write_comb) dispatch.template operator()<P, FI, FN, false, false>();
        else if (f16_comb) dispatch.template operator()<P, FI, FN, true, true>();
        else dispatch.template operator()<P, FI, FN, true, false>();
    };
    auto d2 = [&]<bool P, bool FI>() {
        if (f16_norm) d3.template operator()<P, FI, true>();
        else d3.template operator()<P, FI, false>();
    };
    if (post) {
        if (f16_in) d2.template operator()<true, true>();
        else d2.template operator()<true, false>();
    } else {
        if (f16_in) d2.template operator()<false, true>();
        else d2.template operator()<false, false>();
    }
}

} // namespace

ggml_tensor *hc_prefill_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps, ggml_tensor *&normalized,
                             ggml_tensor **combined, bool f16_norm,
                             ggml_tensor *post_branch, ggml_tensor *post_gate, bool f16_combined) {
    const int64_t width = x->ne[0], branches = x->ne[1], rows = x->ne[2], count = ggml_nelements(x);
    const bool f16_in = x->type == GGML_TYPE_F16;
    GGML_ASSERT((width == 2048 || width == 2560) && (x->type == GGML_TYPE_F32 || f16_in) && ggml_is_contiguous(x));
    GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == width * branches);
    ggml_tensor *in_t = x, *br_t = nullptr, *gt_t = nullptr;
    if (post_branch != nullptr) {
        GGML_ASSERT(post_gate != nullptr && combined != nullptr);
        br_t = post_branch;
        gt_t = post_gate;
    } else if (!f16_in && combined != nullptr && x->op == GGML_OP_DSV4_HC_POST && !x->src[3]) {
        in_t = x->src[1];
        br_t = x->src[0];
        gt_t = x->src[2];
    }
    const bool post = br_t != nullptr;
    const bool write_comb = combined != nullptr;
    const size_t csz = f16_combined ? sizeof(ggml_fp16_t) : sizeof(float);
    const size_t nsz = f16_norm ? sizeof(ggml_fp16_t) : sizeof(float);
    const size_t comb_bytes = write_comb ? count * csz : 0;
    const size_t norm_bytes = count * nsz;
    ggml_tensor *args[]{in_t, scale, br_t, gt_t};
    auto *t = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(comb_bytes + norm_bytes), 1, 1, 1, args, post ? 4 : 2,
                             require_cuda, 1, nullptr);
    if (write_comb) {
        *combined = ggml_view_3d(c, t, width, branches, rows, width * csz, width * branches * csz, 0);
        (*combined)->type = f16_combined ? GGML_TYPE_F16 : GGML_TYPE_F32;
        (*combined)->nb[0] = csz;
    }
    normalized = ggml_view_3d(c, t, width, branches, rows, width * nsz, width * branches * nsz, comb_bytes);
    normalized->type = f16_norm ? GGML_TYPE_F16 : GGML_TYPE_F32;
    normalized->nb[0] = nsz;
    std::memcpy(t->op_params + 6, &eps, sizeof eps);
    t->op_params[7] = (f16_norm ? 1 : 0) | (f16_combined ? 2 : 0) | (write_comb ? 4 : 0);
    qwenedge_cuda_attach(t, launch_norm, nullptr);
    ggml_set_name(t, f16_in ? "hc_prefill_norm_f16in" : "hc_prefill_norm");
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

ggml_tensor *hc_prefill_post_vec4(ggml_context *c, ggml_tensor *branch, ggml_tensor *residual, ggml_tensor *gate,
                                  ggml_type dst_type) {
    GGML_ASSERT((residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_F16) &&
                ggml_is_contiguous(residual) && residual->ne[1] == 4 && (residual->ne[0] % 4) == 0);
    GGML_ASSERT(((branch->type == GGML_TYPE_F32 && branch->nb[0] == sizeof(float)) || (branch->type == GGML_TYPE_F16 && branch->nb[0] == sizeof(ggml_fp16_t))) && (branch->nb[1] % 8) == 0);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && gate->nb[0] == sizeof(float));
    GGML_ASSERT(dst_type == GGML_TYPE_F32 || dst_type == GGML_TYPE_F16);
    ggml_tensor *args[]{branch, residual, gate};
    auto *t = ggml_custom_4d(c, dst_type, residual->ne[0], residual->ne[1], residual->ne[2], residual->ne[3],
                             args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(t, launch_hc_post_vec4, nullptr, /*capturable=*/true);
    ggml_set_name(t, dst_type == GGML_TYPE_F16 ? "hc_prefill_post_vec4_f16" : "hc_prefill_post_vec4");
    return t;
}

ggml_tensor *cuda_attn_gate_mul_vec4(ggml_context *c, ggml_tensor *a, ggml_tensor *full, int head_dim, int heads) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && (head_dim % 4) == 0);
    GGML_ASSERT(full->type == GGML_TYPE_F32 && full->nb[0] == sizeof(float) && (full->nb[1] % 16) == 0);
    ggml_tensor *args[]{a, full};
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, a->ne[0], a->ne[1], a->ne[2], a->ne[3], args, 2, require_cuda, 1, nullptr);
    t->op_params[6] = head_dim;
    t->op_params[7] = heads;
    qwenedge_cuda_attach(t, launch_attn_gate_mul_vec4, nullptr);
    ggml_set_name(t, "cuda_attn_gate_mul_vec4");
    return t;
}

ggml_tensor *cuda_hc_mean_copy_vec4(ggml_context *c, ggml_tensor *x, ggml_tensor *dst,
                                    int src_row0, int dst_row0, int count) {
    GGML_ASSERT((x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x));
    GGML_ASSERT(x->ne[1] == 4 && (x->ne[0] % 4) == 0);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && dst->ne[0] == x->ne[0]);
    ggml_tensor *args[]{x, dst};
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, 1, 1, 1, 1, args, 2, require_cuda, 1, nullptr);
    GGML_ASSERT(src_row0 >= 0 && src_row0 < 65536 && dst_row0 >= 0 && dst_row0 < 65536);
    t->op_params[6] = int32_t((uint32_t(src_row0) << 16) | uint32_t(dst_row0));
    t->op_params[7] = count;
    qwenedge_cuda_attach(t, launch_hc_mean_copy_vec4, nullptr);
    ggml_set_name(t, "cuda_hc_mean_copy_vec4");
    return t;
}

ggml_tensor *hc_prefill_norm_int8(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps,
                                  ggml_tensor *&normalized, ggml_tensor *&x_int8,
                                  ggml_tensor **combined, bool f16_norm,
                                  ggml_tensor *post_branch, ggml_tensor *post_gate, bool f16_combined,
                                  ggml_tensor **inv_rms_out,
                                  ggml_tensor *post_shared, ggml_tensor *post_shared_gate,
                                  void *wait_event,
                                  ggml_tensor *w_inject, ggml_tensor **inj_out) {
    const bool f16_in = x->type == GGML_TYPE_F16;
    ggml_tensor *in_t = x, *br_t = nullptr, *gt_t = nullptr, *sh_t = nullptr, *sh_gt_t = nullptr;
    if (post_branch != nullptr) {
        GGML_ASSERT(post_gate != nullptr && combined != nullptr);
        br_t = post_branch;
        gt_t = post_gate;
        if (post_shared != nullptr) {
            sh_t = post_shared;
            sh_gt_t = post_shared_gate;
        }
    } else if (!f16_in && combined != nullptr && x->op == GGML_OP_DSV4_HC_POST && !x->src[3]) {
        in_t = x->src[1];
        br_t = x->src[0];
        gt_t = x->src[2];
    }
    const bool post = br_t != nullptr;
    const bool write_comb = combined != nullptr;
    const int64_t width = in_t->ne[0], branches = in_t->ne[1], rows = in_t->ne[2];
    const size_t count = ggml_nelements(in_t);
    const size_t csz = f16_combined ? sizeof(ggml_fp16_t) : sizeof(float);
    const size_t nsz = f16_norm ? sizeof(ggml_fp16_t) : sizeof(float);
    const bool skip_norm = (inv_rms_out != nullptr);
    const bool has_w_inj = skip_norm && w_inject != nullptr && inj_out != nullptr;
    const size_t comb_bytes = write_comb ? count * csz : 0;
    const size_t norm_bytes = skip_norm ? (size_t(rows) * branches * sizeof(float)) : (count * nsz);
    const size_t inj_bytes = has_w_inj ? (size_t(rows) * branches * sizeof(float)) : 0;
    const size_t qx_off = int8_align256(comb_bytes + norm_bytes + inj_bytes);
    const size_t qx_bytes = int8_act_bytes(int(rows), int(width * branches));
    ggml_tensor *args[]{in_t, scale, br_t, gt_t, sh_t, sh_gt_t};
    const int nargs = !post ? 2 : (sh_gt_t ? 6 : (sh_t ? 5 : 4));
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(qx_off + qx_bytes), 1, 1, 1,
                                args, nargs, require_cuda, 1, nullptr);
    if (write_comb) {
        *combined = ggml_view_3d(c, node, width, branches, rows, width * csz, width * branches * csz, 0);
        (*combined)->type = f16_combined ? GGML_TYPE_F16 : GGML_TYPE_F32;
        (*combined)->nb[0] = csz;
    }
    if (skip_norm) {
        *inv_rms_out = ggml_view_2d(c, node, branches, rows, branches * sizeof(float), comb_bytes);
        (*inv_rms_out)->type = GGML_TYPE_F32;
        (*inv_rms_out)->nb[0] = sizeof(float);
        if (has_w_inj) {
            *inj_out = ggml_view_2d(c, node, branches, rows, branches * sizeof(float), comb_bytes + norm_bytes);
            (*inj_out)->type = GGML_TYPE_F32;
            (*inj_out)->nb[0] = sizeof(float);
        }
        normalized = write_comb ? *combined : in_t;
    } else {
        normalized = ggml_view_3d(c, node, width, branches, rows, width * nsz, width * branches * nsz, comb_bytes);
        normalized->type = f16_norm ? GGML_TYPE_F16 : GGML_TYPE_F32;
        normalized->nb[0] = nsz;
    }
    x_int8 = ggml_view_1d(c, node, int64_t(qx_bytes), qx_off);
    x_int8->op_params[6] = int(width * branches);
    x_int8->op_params[7] = int(rows);
    std::memcpy(node->op_params + 6, &eps, sizeof eps);
    node->op_params[7] = (f16_norm ? 1 : 0) | (f16_combined ? 2 : 0) | (write_comb ? 4 : 0) | (skip_norm ? 8 : 0) | (has_w_inj ? 16 : 0);
    auto *ctx = alloc_norm_int8_ctx(NormInt8Ctx{
        has_w_inj ? static_cast<const float *>(w_inject->data) : nullptr,
        wait_event});
    qwenedge_cuda_attach(node, launch_norm_int8, ctx, /*capturable=*/true);
    ggml_set_name(node, "hc_prefill_norm_int8");
    return node;
}


ggml_tensor *cuda_concat_rows_v4(ggml_context *c, ggml_tensor *const *srcs, int count) {
    GGML_ASSERT(count >= 2 && count <= 4);
    const ggml_type tp = srcs[0]->type;
    const int64_t ne0 = srcs[0]->ne[0];
    int64_t total_rows = 0;
    ggml_tensor *args[4]{};
    for (int i = 0; i < count; ++i) {
        GGML_ASSERT(srcs[i]->type == tp && srcs[i]->ne[0] == ne0 && ggml_is_contiguous(srcs[i]));
        total_rows += srcs[i]->ne[1];
        args[i] = srcs[i];
    }
    auto *out = ggml_custom_4d(c, tp, ne0, total_rows, 1, 1, args, count, require_cuda, 1, nullptr);
    out->op_params[6] = count;
    qwenedge_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        const int n_src = t->op_params[6];
        char *dst = static_cast<char *>(t->data);
        for (int i = 0; i < n_src; ++i) {
            const size_t nbytes = ggml_nbytes(t->src[i]);
            if (cudaMemcpyAsync(dst, t->src[i]->data, nbytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                GGML_ABORT("cuda_concat_rows_v4 memcpy failed");
            dst += nbytes;
        }
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "cuda_concat_rows_v4");
    return out;
}

void cuda_warmup_prefill_ops() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<false, true, false, false, false, 2048>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<true,  true, true,  true,  false, 2048>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<false, true, false, false, false, 2560>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<true,  true, true,  true,  false, 2560>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<false, false, false, false, false, 2560>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<true,  false, true,  true,  false, 2560>);
    cudaFuncGetAttributes(&attr, hc_post_vec4_kernel<true,  true>);
    cudaFuncGetAttributes(&attr, hc_post_vec4_kernel<true,  false>);
    cudaFuncGetAttributes(&attr, hc_mean_copy_vec4_kernel<true>);
    cudaFuncGetAttributes(&attr, hc_mean_copy_vec4_kernel<false>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<false, true, false, false, true, 2048>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<true,  true, true,  true,  true, 2048>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<false, true, false, false, true, 2560>);
    cudaFuncGetAttributes(&attr, hc_prefill_norm_int8_fast_kernel<true,  true, true,  true,  true, 2560>);
    // Pre-initialize cuBLAS SM120 GEMM library so lazy cuKernelGetFunction never stalls prefill.
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
        void *tmp = nullptr;
        if (cudaMalloc(&tmp, 16 * 16 * 4 * 3) == cudaSuccess) {
            cudaMemset(tmp, 0, 16 * 16 * 4 * 3);
            const float alpha = 1.0f, beta = 0.0f;
            auto *a = static_cast<char *>(tmp);
            auto *b = a + 16 * 16 * 4;
            auto *c = b + 16 * 16 * 4;
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, a, CUDA_R_16BF, 16, b, CUDA_R_16BF, 16, &beta, c, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, a, CUDA_R_16F,  16, b, CUDA_R_16F,  16, &beta, c, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &alpha, a, CUDA_R_32F,  16, b, CUDA_R_32F,  16, &beta, c, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaDeviceSynchronize();
            cudaFree(tmp);
        }
        cublasDestroy(h);
    }
    cudaGetLastError();
}

} // namespace qwenedge::native
