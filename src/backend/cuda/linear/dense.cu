#include "dense.hpp"
#include "backend/cuda/dispatch.hpp"
#include "q6_compact.cuh"
#include "q8_long.cuh"
#include "offload/registered_weights.hpp"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/vecdotq.cuh"

namespace slave::native {
namespace {
void require_cuda(Tensor *, int, int, void *) { GGML_ABORT("Q6 projection requires CUDA"); }

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// One warp owns an output row. Load each eight-weight group once for the
// entire verification prefix. Warps in a block share the packed input rows.
template<int Tokens>
__global__ void q8_small_rows(const block_q8_0 *w, const block_q8_1 *x, float *out, int blocks, int rows) {
    extern __shared__ int input_words[];
    constexpr int words = sizeof(block_q8_1) / sizeof(int);
    for (int i = threadIdx.x; i < blocks * Tokens * words; i += blockDim.x)
        input_words[i] = reinterpret_cast<const int *>(x)[i];
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int pair = 2 * (lane % 4);
    const auto *input = reinterpret_cast<const block_q8_1 *>(input_words);
    float sum[Tokens]{};
    for (int i = lane / 4; i < blocks; i += 8) {
        const auto &weight = w[size_t(row) * blocks + i];
        int v[2] = {get_int_b2(weight.qs, pair), get_int_b2(weight.qs, pair + 1)};
        const float d = __half2float(weight.d);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto &q = input[t * blocks + i];
            int u[2] = {get_int_b4(q.qs, pair), get_int_b4(q.qs, pair + 1)};
            sum[t] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2float(q.ds));
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float value = warp_reduce_sum<32>(sum[t]);
        if (!lane) out[t * rows + row] = value;
    }
}

// The HC low rank is 256. All eight Q8 blocks of one output row
// fit in a subwarp. Consume four branches while the scores are local.
template<int Tokens>
__global__ void mix_hc_rows(const block_q8_0 *w, const block_q8_1 *x, const float *normalized, float *out) {
    constexpr int hidden = 2048, blocks = 8, features = 4, branches = 4;
    constexpr int words = features * blocks * sizeof(block_q8_0) / sizeof(uint4);
    __shared__ uint4 tile[branches][words];
    __shared__ float gate[Tokens][branches][features];
    const int tid = threadIdx.x, first = blockIdx.x * features;
    for (int k = tid; k < branches * words; k += blockDim.x) {
        const auto *base = reinterpret_cast<const uint4 *>(w + (size_t(k / words) * hidden + first) * blocks);
        tile[k / words][k % words] = base[k % words];
    }
    __syncthreads();
    const int b = tid / blocks / features, f = (tid / blocks) % features, lane = tid % blocks;
    const auto &row = reinterpret_cast<const block_q8_0 *>(tile[b])[f * blocks + lane];
    int weights[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = get_int_b2(row.qs, j);
    const float scale = __half2float(row.d);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const auto &a = x[t * blocks + lane];
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = __dp4a(weights[j], get_int_b4(a.qs, j), dot);
        const float score = warp_reduce_sum<blocks>(dot * (scale * __low2float(a.ds)));
        if (!lane) gate[t][b][f] = 1.f / (1.f + expf(-score));
    }
    __syncthreads();
    if (tid < features * Tokens) {
        const int t = tid / features, col = first + tid % features;
        float sum = 0;
#pragma unroll
        for (int j = 0; j < branches; ++j)
            sum = fmaf(normalized[(t * branches + j) * hidden + col], gate[t][j][tid % features], sum);
        out[t * hidden + col] = .25f * sum;
    }
}
void launch_hc_mix(Tensor *out, cudaStream_t stream, void *) {
    auto run = [&]<int T>() {
        mix_hc_rows<T><<<512, 128, 0, stream>>>(static_cast<const block_q8_0 *>(out->src[0]->data),
            static_cast<const block_q8_1 *>(out->src[1]->data), static_cast<const float *>(out->src[2]->data),
            static_cast<float *>(out->data));
    };
    switch (out->ne[1]) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    default: GGML_ABORT("Unsupported HC row count");
    }
}

template<int Tokens>
__global__ void bf16_rows_mv(const __nv_bfloat162 *w, const float2 *x, float *out, int pairs, int rows, int stride2) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const auto *wr = w + size_t(row) * pairs;
    float sum[Tokens]{};
    for (int k = tid; k < pairs; k += 256) {
        const float2 wf = __bfloat1622float2(wr[k]);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float2 xf = x[size_t(t) * stride2 + k];
            sum[t] = fmaf(wf.x, xf.x, sum[t]);
            sum[t] = fmaf(wf.y, xf.y, sum[t]);
        }
    }
    __shared__ float partial[Tokens][8];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float v = warp_reduce_sum<32>(sum[t]);
        if (!lane) partial[t][warp] = v;
    }
    __syncthreads();
    if (warp < Tokens) {
        const float v = warp_reduce_sum<32>(lane < 8 ? partial[warp][lane] : 0.f);
        if (!lane) out[size_t(warp) * rows + row] = v;
    }
}

void launch_q8_rows(Tensor *out, cudaStream_t stream, void *) {
    const auto *weight = out->src[0];
    const int blocks = int(weight->ne[0] / 32), rows = int(weight->ne[1]), nt = int(out->ne[1]);
    const size_t shared = size_t(nt) * blocks * sizeof(block_q8_1);
    const int threads = rows >= 1024 ? 256 : 128;
    const int per_block = threads / 32;
    auto launch = [&]<int N>() {
        q8_small_rows<N><<<(rows + per_block - 1) / per_block, threads, shared, stream>>>(
            static_cast<const block_q8_0 *>(weight->data), static_cast<const block_q8_1 *>(out->src[1]->data),
            static_cast<float *>(out->data), blocks, rows);
    };
    switch (nt) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    default: GGML_ABORT("Unsupported Q8 verification row count");
    }
    check(cudaPeekAtLastError());
}

void launch_standard(Tensor *out, cudaStream_t stream, void *) {
    auto *q = static_cast<const block_q8_1 *>(out->src[0]->data);
    auto *w = static_cast<const block_q6_K *>(out->src[1]->data);
    auto *y = static_cast<float *>(out->data);
    auto *live = out->src[2] ? static_cast<const int *>(out->src[2]->data) : nullptr;
    const int k = int(out->src[1]->ne[0]), rows = int(out->ne[0]);
    switch (out->ne[1]) {
    case 1:
        if (k == 2048)
            raw_q6::vocabulary_one<8><<<rows / 8, 256, 0, stream>>>(w, q, y);
        else
            raw_q6::standard_width<1>(w, q, y, k, rows, live, stream);
        break;
    case 2: raw_q6::standard_width<2>(w, q, y, k, rows, live, stream); break;
    case 3: raw_q6::standard_width<3>(w, q, y, k, rows, live, stream); break;
    case 4: raw_q6::standard_width<4>(w, q, y, k, rows, live, stream); break;
    case 5: raw_q6::standard_width<5>(w, q, y, k, rows, live, stream); break;
    case 6: raw_q6::standard_width<6>(w, q, y, k, rows, live, stream); break;
    case 7: raw_q6::standard_width<7>(w, q, y, k, rows, live, stream); break;
    case 8: raw_q6::standard_width<8>(w, q, y, k, rows, live, stream); break;
    default: GGML_ABORT("invalid Q6 tile width");
    }
    check(cudaPeekAtLastError());
}

// Score template-independent vocabulary groups using the full verifier's
// logits. Only draft computation uses these groups, including after rollback.
__global__ void tile_peaks(const float *logits, int vocab, int rows, float *out, int width) {
    const int tid = threadIdx.x, id = blockIdx.x * 128 + tid;
    float peak = -INFINITY;
    for (int t = 0; t < rows; ++t) peak = fmaxf(peak, logits[t * vocab + id]);
    const int lanes = min(32, width);
    for (int step = lanes / 2; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (width <= 32) {
        if (!(tid & (width - 1))) out[id / width] = peak;
        return;
    }
    __shared__ float warps[4];
    if (!(tid & 31)) warps[tid / 32] = peak;
    __syncthreads();
    if (!(tid & (width - 1))) {
        float v = fmaxf(warps[tid / 32], warps[tid / 32 + 1]);
        if (width == 128) v = fmaxf(v, fmaxf(warps[2], warps[3]));
        out[id / width] = v;
    }
}
__global__ void absolute_token(const int *local, const int *tiles, int *out, int width) {
    *out = tiles[*local / width] * width + *local % width;
}
// The packed maximum carries the FP32 logit in its high bits and the global token ID below.
__global__ void compact_tile_peaks(const unsigned long long *partial, int groups, int rows,
                                   float *out, int per_tile) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= groups / per_tile) return;
    unsigned long long best = 0;
    for (int row = 0; row < rows; ++row)
        for (int i = 0; i < per_tile; ++i)
            best = max(best, partial[row * groups + tile * per_tile + i]);
    const unsigned ordered = best >> 32;
    out[tile] = best ? __uint_as_float(ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu)) : -INFINITY;
}
} // namespace

class MappedEmbedding {
  public:
    RegisteredWeights storage;
    Tensor *weight = nullptr;
    const void *device = nullptr;
};

std::shared_ptr<MappedEmbedding> map_token_embedding(Tensor *weight, const void *bytes) {
    if (!ggml_is_matrix(weight) || !ggml_is_contiguous(weight) ||
        (weight->type != GGML_TYPE_Q6_K && weight->type != GGML_TYPE_Q8_0 &&
         weight->type != GGML_TYPE_IQ4_NL)) return {};
    auto mapped = std::make_shared<MappedEmbedding>();
    mapped->storage.pin({{bytes, ggml_nbytes(weight)}});
    mapped->device = mapped->storage.alias(bytes, ggml_nbytes(weight));
    if (!mapped->device) return {};
    mapped->weight = weight;
    return mapped;
}

Tensor *mapped_embedding_rows(ggml_context *c, MappedEmbedding &mapped, Tensor *weight, Tensor *ids) {
    if (mapped.weight != weight || !ggml_is_vector(ids)) return nullptr;
    Tensor *args[]{ids};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[0], ids->ne[0], 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *user) {
        const auto &table = *static_cast<const MappedEmbedding *>(user);
        const auto *w = table.weight;
        const auto *ids = t->src[0];
        get_rows_cuda(table.device, w->type, static_cast<const int32_t *>(ids->data), t->data, t->type,
                      w->ne[0], w->nb[1], w->nb[2], w->nb[3], ids->ne[0], 1, 1,
                      ids->nb[0], ids->nb[1], ids->nb[2], t->nb[1], t->nb[2], t->nb[3], stream);
        check(cudaPeekAtLastError());
    }, &mapped);
    return out;
}

Tensor *vocabulary_partial_peaks(ggml_context *c, Tensor *partial, int per_tile) {
    auto *peaks = ggml_custom_4d(c, GGML_TYPE_F32, partial->ne[0] / per_tile, 1,
                                 1, 1, &partial, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(peaks, [](Tensor *t, cudaStream_t stream, void *) {
        auto *src = t->src[0];
        compact_tile_peaks<<<(int(t->ne[0]) + 127) / 128, 128, 0, stream>>>(
            static_cast<const unsigned long long *>(src->data), int(src->ne[0]), int(src->ne[1]),
            static_cast<float *>(t->data), int(src->ne[0] / t->ne[0]));
        check(cudaPeekAtLastError());
    }, nullptr);
    return peaks;
}
Tensor *vocabulary_peaks(ggml_context *c, Tensor *logits, int width) {
    Tensor *args[]{logits};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, logits->ne[0] / width, 1, 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        auto *x = t->src[0];
        tile_peaks<<<int(x->ne[0] / 128), 128, 0, stream>>>(
            static_cast<const float *>(x->data), int(x->ne[0]), int(x->ne[1]), static_cast<float *>(t->data),
            int(x->ne[0] / t->ne[0]));
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *vocabulary_subset(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *tiles, int width) {
    Tensor *args[]{weight, q8, tiles};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, tiles->ne[0] * width, 1, 1, 1, args, 3, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        raw_q6::vocabulary_one<8><<<int(t->ne[0] / 8), 256, 0, stream>>>(
            static_cast<const block_q6_K *>(t->src[0]->data), static_cast<const block_q8_1 *>(t->src[1]->data),
            static_cast<float *>(t->data), static_cast<const int *>(t->src[2]->data), int(t->ne[0] / t->src[2]->ne[0]));
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *vocabulary_token(ggml_context *c, Tensor *local, Tensor *tiles, int width) {
    Tensor *args[]{local, tiles};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, require_cuda, 1, nullptr);
    out->op_params[6] = width;
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        absolute_token<<<1, 1, 0, stream>>>(static_cast<const int *>(t->src[0]->data),
            static_cast<const int *>(t->src[1]->data), static_cast<int *>(t->data), t->op_params[6]);
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}

Tensor *dense_standard(ggml_context *c, Tensor *w, Tensor *q, Tensor *live) {
    Tensor *inputs[]{q, w, live};
    auto *result = ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], q->ne[1], 1, 1, inputs, live ? 3 : 2,
                                  require_cuda, 1, nullptr);
    slave_cuda_attach(result, launch_standard, nullptr);
    return result;
}
Tensor *vocabulary_argmax(ggml_context *c, Tensor *weight, Tensor *q8, int tiles, Tensor *selected, int width) {
    Tensor *args[]{weight, q8, selected};
    const int64_t rows = selected ? selected->ne[0] * width : weight->ne[1];
    const int groups = int((rows + tiles * 8 - 1) / (tiles * 8));
    auto *partial = ggml_custom_4d(c, GGML_TYPE_I64, groups, q8->ne[1], 1, 1, args, selected ? 3 : 2, require_cuda, 1, nullptr);
    partial->op_params[6] = width;
    slave_cuda_attach(partial, [](Tensor *p, cudaStream_t stream, void *ctx) {
        const auto *w = static_cast<const block_q6_K *>(p->src[0]->data);
        const auto *x = static_cast<const block_q8_1 *>(p->src[1]->data);
        const auto *ids = p->src[2] ? static_cast<const int *>(p->src[2]->data) : nullptr;
        auto *out = static_cast<unsigned long long *>(p->data);
        const int groups = int(p->ne[0]), rows = int(p->src[0]->ne[1]);
        auto launch = [&]<int N>() {
            switch (reinterpret_cast<intptr_t>(ctx)) {
            case 1: raw_q6::vocabulary_best<1, N><<<groups, 256, 0, stream>>>(w, x, out, rows, ids, p->op_params[6]); break;
            case 2: raw_q6::vocabulary_best<2, N><<<groups, 256, 0, stream>>>(w, x, out, rows, ids, p->op_params[6]); break;
            case 8: raw_q6::vocabulary_best<8, N><<<groups, 256, 0, stream>>>(w, x, out, rows, ids, p->op_params[6]); break;
            default: raw_q6::vocabulary_best<4, N><<<groups, 256, 0, stream>>>(w, x, out, rows, ids, p->op_params[6]); break;
            }
        };
        switch (p->ne[1]) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        default: launch.template operator()<4>();
        }
        check(cudaPeekAtLastError());
    }, reinterpret_cast<void *>(intptr_t(tiles)));
    auto *result = ggml_custom_4d(c, GGML_TYPE_I32, q8->ne[1], 1, 1, 1, &partial, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(result, [](Tensor *o, cudaStream_t stream, void *) {
        raw_q6::vocabulary_finish<<<int(o->ne[0]), 256, 0, stream>>>(static_cast<const unsigned long long *>(o->src[0]->data),
                                                                     int(o->src[0]->ne[0]), static_cast<int *>(o->data));
        check(cudaPeekAtLastError());
    }, nullptr);
    return result;
}
Tensor *dense_q8_rows(ggml_context *c, Tensor *weight, Tensor *q) {
    Tensor *inputs[]{weight, q};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    slave_cuda_attach(out, launch_q8_rows, nullptr);
    ggml_set_name(out, "q8_small_rows");
    return out;
}
Tensor *dense_bf16_rows(ggml_context *c, Tensor *weight, Tensor *x) {
    Tensor *inputs[]{weight, x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const __nv_bfloat162 *>(t->src[0]->data);
        const auto *x = static_cast<const float2 *>(t->src[1]->data);
        auto *y = static_cast<float *>(t->data);
        const int pairs = int(t->src[0]->ne[0] / 2), rows = int(t->ne[0]);
        const int stride2 = int(t->src[1]->nb[1] / sizeof(float2));
        switch (t->ne[1]) {
        case 1: bf16_rows_mv<1><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 2: bf16_rows_mv<2><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 3: bf16_rows_mv<3><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        default: bf16_rows_mv<4><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    ggml_set_name(out, "bf16_rows_mv");
    return out;
}
Tensor *hc_q8_down(ggml_context *c, Tensor *weight, Tensor *q) {
    Tensor *args[]{weight, q};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const block_q8_0 *>(t->src[0]->data);
        const auto *a = static_cast<const block_q8_1 *>(t->src[1]->data);
        const int rows = int(t->ne[0]);
        auto *out = static_cast<float *>(t->data);
        switch (t->ne[1]) {
        case 1: hc_down_rows<1, 4><<<rows, 128, 0, stream>>>(w, a, out, rows); break;
        case 2: hc_down_rows<2, 4><<<rows, 128, 0, stream>>>(w, a, out, rows); break;
        case 3: hc_down_rows<3, 4><<<rows, 128, 0, stream>>>(w, a, out, rows); break;
        default: hc_down_rows<4, 4><<<rows, 128, 0, stream>>>(w, a, out, rows); break;
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *hc_q8_mix(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *normalized) {
    Tensor *inputs[]{weight, q8, normalized};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, 2048, q8->ne[1], 1, 1, inputs, 3, require_cuda, 1, nullptr);
    slave_cuda_attach(out, launch_hc_mix, nullptr);
    ggml_set_name(out, "hc_project_mix");
    return out;
}
bool dense_q6_weight(const Tensor *w) {
    return w->type == GGML_TYPE_Q6_K && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           raw_q6::supported_shape(int(w->ne[0]), int(w->ne[1]));
}
bool supports_dense_q6() {
    int device, major;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    return major >= 8;
}
} // namespace slave::native
