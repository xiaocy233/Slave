#include "dflash.hpp"
#include "dispatch.hpp"
#include "backend/metal/dispatch.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdlib>

namespace qwenedge::native {
namespace {
constexpr int top = 16, rank = 256;

__global__ void conv(float *out, const float *x, const float *dynamic, const float *base,
                     const float *residual, int h, int rows, int phase) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * rows) return;
    const int row = i / h, c = i % h, groups = h / 16, slot = 2 * phase;
    float y = x[i] * (base[slot * h + c] + dynamic[row * 4 * groups + slot * groups + c / 16]);
    if (row) y += x[i - h] * (base[(slot + 1) * h + c] + dynamic[row * 4 * groups + (slot + 1) * groups + c / 16]);
    out[i] = phase ? y + residual[i] : y;
}

__global__ void positions(int *out, const int *pos, int count, int capacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = pos[i] % capacity;
}

__global__ void gather(__half *out, const __half *past, const float *current, const int *pos,
                       int h, int span, int ring, int rows, int sliding) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * span) return;
    const int row = i / h, c = i % h, old = min(pos[0], sliding - 1), start = pos[0] - old;
    out[i] = row < old ? past[((start + row) % ring) * h + c]
                      : row < old + rows ? __float2half_rn(current[(row - old) * h + c]) : __float2half_rn(0.f);
}

__global__ void mask(__half *out, const int *pos, int columns, int rows, int sliding, bool causal) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= columns * rows) return;
    const int row = i / columns, col = i % columns;
    const int old = min(pos[0], sliding - 1);
    const int first = max(0, old + row + 1 - sliding);
    const int last = old + (causal ? row : rows - 1);
    out[i] = __float2half_rn(col >= first && col <= last ? 0.f : -INFINITY);
}

__device__ bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

__device__ void insert(float (&values)[top], int (&ids)[top], float value, int id) {
    if (!isfinite(value) || !better(value, id, values[top - 1], ids[top - 1])) return;
    int j = top - 1;
    while (j > 0 && better(value, id, values[j - 1], ids[j - 1])) {
        values[j] = values[j - 1]; ids[j] = ids[j - 1]; --j;
    }
    values[j] = value; ids[j] = id;
}

__device__ void next(float (&values)[top], int (&ids)[top], float &value, int &id) {
    value = values[0]; id = ids[0];
    for (int d = 16; d; d >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, d);
        const int other_id = __shfl_xor_sync(0xffffffffu, id, d);
        if (better(other, other_id, value, id)) { value = other; id = other_id; }
    }
    if (ids[0] == id) {
        for (int k = 0; k < top - 1; ++k) { values[k] = values[k + 1]; ids[k] = ids[k + 1]; }
        values[top - 1] = -INFINITY; ids[top - 1] = INT_MAX;
    }
}

__global__ void candidates(float *out, const float *logits, int vocab, int shards, size_t stride, const int *token_ids) {
    const int lane = threadIdx.x, shard = blockIdx.x, row = blockIdx.y;
    const int width = (vocab + shards - 1) / shards, end = min((shard + 1) * width, vocab);
    float values[top]; int ids[top];
    for (int k = 0; k < top; ++k) { values[k] = -INFINITY; ids[k] = INT_MAX; }
    for (int id = shard * width + lane; id < end; id += 32)
        insert(values, ids, logits[size_t(row) * stride + id], token_ids ? token_ids[id] : id);
    out += (row * shards + shard) * 2 * top;
    for (int k = 0; k < top; ++k) {
        float value; int id; next(values, ids, value, id);
        if (!lane) { out[k] = value; reinterpret_cast<int *>(out + top)[k] = id; }
    }
}

__device__ float bf16(uint16_t x) { return __uint_as_float(unsigned(x) << 16); }

// Each thread retains only its best remaining value. After a winner is
// removed, only its owner rescans (at most 16 values at the full vocabulary).
__global__ void candidates_block(float *out, const float *logits, int vocab, int shards, size_t stride,
                                  const int *token_ids) {
    __shared__ float values[4096], warp_values[8];
    __shared__ int warp_ids[8], warp_indices[8], winner;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.y, shard = blockIdx.x, width = (vocab + shards - 1) / shards;
    const int offset = shard * width, count = min(width, vocab - offset);
    float best = -INFINITY; int id = INT_MAX, index = -1;
    for (int i = tid; i < width; i += 256) {
        float value = i < count ? logits[size_t(row) * stride + offset + i] : -INFINITY;
        if (!isfinite(value)) value = -INFINITY;
        values[i] = value;
        const int token = i < count ? (token_ids ? token_ids[offset + i] : offset + i) : INT_MAX;
        if (isfinite(value) && better(value, token, best, id)) { best = value; id = token; index = i; }
    }
    __syncthreads();
    out += (row * shards + shard) * 2 * top;
    for (int k = 0; k < top; ++k) {
        if (k && winner >= 0 && winner % 256 == tid) {
            best = -INFINITY; id = INT_MAX; index = -1;
            for (int i = tid; i < count; i += 256) {
                const float value = values[i];
                const int token = token_ids ? token_ids[offset + i] : offset + i;
                if (isfinite(value) && better(value, token, best, id)) { best = value; id = token; index = i; }
            }
        }
        float value = best; int token = id, at = index;
        for (int step = 16; step; step >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, value, step);
            const int t = __shfl_xor_sync(0xffffffffu, token, step), p = __shfl_xor_sync(0xffffffffu, at, step);
            if (better(v, t, value, token)) { value = v; token = t; at = p; }
        }
        if (!lane) { warp_values[warp] = value; warp_ids[warp] = token; warp_indices[warp] = at; }
        __syncthreads();
        if (!tid) {
            for (int w = 1; w < 8; ++w)
                if (better(warp_values[w], warp_ids[w], value, token)) {
                    value = warp_values[w]; token = warp_ids[w]; at = warp_indices[w];
                }
            out[k] = value; reinterpret_cast<int *>(out + top)[k] = token;
            winner = at;
            if (at >= 0) values[at] = -INFINITY;
        }
        __syncthreads();
    }
}

// Top-16 merging has no dependency between proposed positions.
__global__ void merge_candidates(const float *parts, float *unary, int *choices, int vocab, int shards) {
    const int row = blockIdx.x, lane = threadIdx.x;
    float values[top]; int ids[top];
    for (int k = 0; k < top; ++k) { values[k] = -INFINITY; ids[k] = INT_MAX; }
    for (int j = lane; j < shards * top; j += 32) {
        const float *p = parts + (row * shards + j / top) * 2 * top;
        const int id = reinterpret_cast<const int *>(p + top)[j % top];
        if (id >= 0 && id < vocab) insert(values, ids, p[j % top], id);
    }
    for (int k = 0; k < top; ++k) {
        float value; int id; next(values, ids, value, id);
        if (!lane) { unary[row * top + k] = value; choices[row * top + k] = id; }
    }
}

// Precompute the score for every possible preceding candidate. Only the
// short walk depends on the previous selection, not these matrix products.
__global__ void selector_pairs(const float *unary, const int *choices, const float *hidden,
                               const uint16_t *pred, const uint16_t *succ, const int *anchor,
                               int vocab, float cap, float *pairs) {
    const int block = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = block ? 1 + (block - 1) / top : 0;
    const int previous = block ? choices[(row - 1) * top + (block - 1) % top] : anchor[0];
    __shared__ float product[rank];
    product[threadIdx.x] = previous >= 0 && previous < vocab ?
        bf16(pred[size_t(previous) * rank + threadIdx.x]) * hidden[row * rank + threadIdx.x] : 0.f;
    __syncthreads();
    for (int j = 0; j < 2; ++j) {
        const int candidate = warp * 2 + j, token = choices[row * top + candidate];
        float edge = 0.f;
        if (previous >= 0 && previous < vocab && token >= 0 && token < vocab) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                edge += product[lane * 8 + i] * bf16(succ[size_t(token) * rank + lane * 8 + i]);
        }
        for (int step = 16; step; step >>= 1) edge += __shfl_xor_sync(0xffffffffu, edge, step);
        if (!lane) {
            float score = previous >= 0 && previous < vocab && token >= 0 && token < vocab ? unary[row * top + candidate] + edge : -INFINITY;
            if (cap > 0 && isfinite(score)) score = cap * tanhf(score / cap);
            pairs[block * top + candidate] = score;
        }
    }
}

__global__ void selector_walk(int *out, const float *pairs, const int *choices, const int *anchor, int rows, int vocab) {
    if (threadIdx.x) return;
    int previous = anchor[0], block = 0;
    for (int row = 0; row < rows; ++row) {
        int token = INT_MAX, best_j = 0;
        float best = -INFINITY;
        const float *scores = pairs + block * top;
        if (previous >= 0 && previous < vocab) {
            for (int j = 0; j < top; ++j) {
                const int candidate = choices[row * top + j];
                if (candidate < vocab && isfinite(scores[j]) && better(scores[j], candidate, best, token)) {
                    best = scores[j]; token = candidate; best_j = j;
                }
            }
        }
        float sum = 0.f;
        if (previous >= 0 && previous < vocab)
            for (int j = 0; j < top; ++j)
                if (choices[row * top + j] < vocab) sum += expf(scores[j] - best);
        previous = out[row] = token < vocab ? token : -1;
        reinterpret_cast<float *>(out + rows)[row] = isfinite(sum) && sum > 0 ? 1.f / sum : 0.f;
        block = 1 + row * top + best_j;
    }
}

void launch(ggml_tensor *out, cudaStream_t stream, void *context) {
    const auto *a = out->src[0], *b = out->src[1];
    const int blocks = int((ggml_nelements(out) + 255) / 256);
    switch (out->op_params[6]) {
    case SM_DFLASH_CONV:
        conv<<<blocks, 256, 0, stream>>>(static_cast<float *>(out->data), static_cast<const float *>(a->data),
            static_cast<const float *>(b->data), static_cast<const float *>(out->src[2]->data),
            static_cast<const float *>(out->src[3]->data), int(out->ne[0]), int(out->ne[1]), out->op_params[7]);
        break;
    case SM_DFLASH_POSITIONS:
        positions<<<blocks, 256, 0, stream>>>(static_cast<int *>(out->data), static_cast<const int *>(a->data),
            int(ggml_nelements(out)), out->op_params[7]);
        break;
    case SM_DFLASH_GATHER_KV:
        gather<<<blocks, 256, 0, stream>>>(static_cast<__half *>(out->data), static_cast<const __half *>(a->data),
            static_cast<const float *>(b->data), static_cast<const int *>(out->src[2]->data),
            int(out->ne[0]), int(out->ne[1]), int(a->ne[1]), int(b->ne[1]), out->op_params[7]);
        break;
    case SM_DFLASH_MASK:
        mask<<<blocks, 256, 0, stream>>>(static_cast<__half *>(out->data), static_cast<const int *>(a->data),
            int(out->ne[0]), int(out->ne[1]), out->op_params[7], bool(out->op_params[15]));
        break;
    case SM_DFLASH_CANDIDATES: {
        const int shards = int(out->ne[0] / (2 * top));
        if ((out->op_params[7] + shards - 1) / shards <= 4096) {
            candidates_block<<<dim3(shards, unsigned(out->ne[1])), 256, 0, stream>>>(static_cast<float *>(out->data),
                static_cast<const float *>(a->data), out->op_params[7], shards, a->nb[1] / sizeof(float),
                b ? static_cast<const int *>(b->data) : nullptr);
            break;
        }
        candidates<<<dim3(shards, unsigned(out->ne[1])), 32, 0, stream>>>(static_cast<float *>(out->data),
            static_cast<const float *>(a->data), out->op_params[7], shards, a->nb[1] / sizeof(float),
            b ? static_cast<const int *>(b->data) : nullptr);
        break;
    }
    case SM_DFLASH_SELECT: {
        const auto *mapped = static_cast<const MappedDflashCodebooks *>(context);
        const auto *pred = mapped ? mapped->predecessor : static_cast<const uint16_t *>(out->src[2]->data);
        const auto *succ = mapped ? mapped->successor : static_cast<const uint16_t *>(out->src[3]->data);
        const auto *anchor = static_cast<const int *>(out->src[mapped ? 2 : 4]->data);
        float cap; std::memcpy(&cap, out->op_params + 15, sizeof(cap));
        const int rows = int(b->ne[1]);
        auto *result = static_cast<int *>(out->data);
        float *unary = reinterpret_cast<float *>(result + (2 * rows + 31) / 32 * 32);
        int *choices = reinterpret_cast<int *>(unary + rows * top);
        float *pairs = reinterpret_cast<float *>(choices + rows * top);
        const int vocab = out->op_params[7];
        merge_candidates<<<rows, 32, 0, stream>>>(static_cast<const float *>(a->data), unary, choices,
                                                 vocab, int(a->ne[0] / (2 * top)));
        const int pred_count = 1 + (rows - 1) * top;
        selector_pairs<<<pred_count, 256, 0, stream>>>(unary, choices,
            static_cast<const float *>(b->data), pred, succ, anchor, vocab, cap, pairs);
        if (!out->op_params[14]) selector_walk<<<1, 32, 0, stream>>>(result, pairs, choices, anchor, rows, vocab);
        break;
    }
    default: GGML_ABORT("Unknown DFlash CUDA operation");
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) GGML_ABORT("DFlash CUDA: %s", cudaGetErrorString(error));
}
}

MappedDflashCodebooks::~MappedDflashCodebooks() { if (host) cudaFreeHost(host); }
std::shared_ptr<MappedDflashCodebooks> map_dflash_codebooks(const ggml_tensor *pred, const ggml_tensor *succ) {
    GGML_ASSERT(pred->type == GGML_TYPE_BF16 && succ->type == GGML_TYPE_BF16 && ggml_are_same_shape(pred, succ));
    GGML_ASSERT(pred->ne[0] == 256 && ggml_is_contiguous(pred) && ggml_is_contiguous(succ));
    auto mapped = std::make_shared<MappedDflashCodebooks>();
    const size_t bytes = ggml_nbytes(pred);
    auto error = cudaHostAlloc(&mapped->host, 2 * bytes, cudaHostAllocPortable | cudaHostAllocMapped);
    if (error != cudaSuccess) GGML_ABORT("DFlash mapped codebooks: %s", cudaGetErrorString(error));
    std::memcpy(mapped->host, pred->data, bytes);
    std::memcpy(static_cast<char *>(mapped->host) + bytes, succ->data, bytes);
    void *alias = nullptr;
    error = cudaHostGetDevicePointer(&alias, mapped->host, 0);
    if (error != cudaSuccess) GGML_ABORT("DFlash codebook alias: %s", cudaGetErrorString(error));
    mapped->predecessor = static_cast<const uint16_t *>(alias);
    mapped->successor = reinterpret_cast<const uint16_t *>(static_cast<const char *>(alias) + bytes);
    return mapped;
}
void dflash_cuda_attach(ggml_tensor *out, MappedDflashCodebooks *mapped) { qwenedge_cuda_attach(out, launch, mapped); }
} // namespace qwenedge::native
