#include "dflash.hpp"
#include "dispatch.hpp"
#include "backend/metal/dispatch.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <type_traits>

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

// Coalesced SMEM-cached selector_pairs: 1 block per row loads each pred and
// succ codebook row ONCE using 16-byte uint4 bursts (16x less PCIe traffic
// and 8x better coalescing than per-predecessor strided 2-byte reads).
__global__ void selector_pairs(const float *unary, const int *choices, const float *hidden,
                               const uint16_t *pred, const uint16_t *succ, const int *anchor,
                               int vocab, float cap, float *pairs) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int num_preds = row == 0 ? 1 : top;
    const int base_block = row == 0 ? 0 : (1 + (row - 1) * top);

    __shared__ float s_hidden[rank];
    __shared__ float s_prod[top][rank];
    __shared__ uint4 s_succ[top][rank / 8];
    __shared__ int s_pred_tok[top];
    __shared__ int s_succ_tok[top];
    __shared__ float s_unary[top];

    s_hidden[tid] = hidden[row * rank + tid];
    if (tid < top) {
        s_succ_tok[tid] = choices[row * top + tid];
        s_unary[tid] = unary[row * top + tid];
        s_pred_tok[tid] = row == 0 ? (tid == 0 ? anchor[0] : -1) : choices[(row - 1) * top + tid];
    }
    __syncthreads();

    for (int p = warp; p < num_preds; p += 8) {
        const int prev = s_pred_tok[p];
        if (prev >= 0 && prev < vocab) {
            const uint4 v = reinterpret_cast<const uint4 *>(pred + size_t(prev) * rank)[lane];
            const float *h = s_hidden + lane * 8;
            float *dst = s_prod[p] + lane * 8;
            dst[0] = bf16(v.x & 0xffffu) * h[0];
            dst[1] = bf16(v.x >> 16) * h[1];
            dst[2] = bf16(v.y & 0xffffu) * h[2];
            dst[3] = bf16(v.y >> 16) * h[3];
            dst[4] = bf16(v.z & 0xffffu) * h[4];
            dst[5] = bf16(v.z >> 16) * h[5];
            dst[6] = bf16(v.w & 0xffffu) * h[6];
            dst[7] = bf16(v.w >> 16) * h[7];
        }
    }
    for (int c = warp; c < top; c += 8) {
        const int tok = s_succ_tok[c];
        if (tok >= 0 && tok < vocab) {
            s_succ[c][lane] = reinterpret_cast<const uint4 *>(succ + size_t(tok) * rank)[lane];
        }
    }
    __syncthreads();

    const int total_pairs = num_preds * top;
    for (int pair_idx = warp; pair_idx < total_pairs; pair_idx += 8) {
        const int p = pair_idx / top;
        const int c = pair_idx % top;
        const int prev = s_pred_tok[p];
        const int tok = s_succ_tok[c];
        float edge = 0.f;
        if (prev >= 0 && prev < vocab && tok >= 0 && tok < vocab) {
            const uint4 sv = s_succ[c][lane];
            const float *pr = s_prod[p] + lane * 8;
            edge = pr[0] * bf16(sv.x & 0xffffu)
                 + pr[1] * bf16(sv.x >> 16)
                 + pr[2] * bf16(sv.y & 0xffffu)
                 + pr[3] * bf16(sv.y >> 16)
                 + pr[4] * bf16(sv.z & 0xffffu)
                 + pr[5] * bf16(sv.z >> 16)
                 + pr[6] * bf16(sv.w & 0xffffu)
                 + pr[7] * bf16(sv.w >> 16);
        }
        for (int step = 16; step; step >>= 1) edge += __shfl_xor_sync(0xffffffffu, edge, step);
        if (!lane) {
            float score = prev >= 0 && prev < vocab && tok >= 0 && tok < vocab ? s_unary[c] + edge : -INFINITY;
            if (cap > 0 && isfinite(score)) score = cap * tanhf(score / cap);
            pairs[(base_block + p) * top + c] = score;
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
        selector_pairs<<<rows, 256, 0, stream>>>(unary, choices,
            static_cast<const float *>(b->data), pred, succ, anchor, vocab, cap, pairs);
        if (!out->op_params[14]) selector_walk<<<1, 32, 0, stream>>>(result, pairs, choices, anchor, rows, vocab);
        break;
    }
    default: GGML_ABORT("Unknown DFlash CUDA operation");
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) GGML_ABORT("DFlash CUDA: %s", cudaGetErrorString(error));
}

constexpr int kDflashRingSplits = 16;
constexpr int kDflashRingTile = 16;

// Direct circular-ring Split-K FlashAttention for DFlash2 (head_dim == 128).
// Grid: (kDflashRingSplits, kv_heads, n_rows) fills SMs at ~94% utilization on 5090
// while L2 serves shared ring_k/ring_v across rows; uses hardware __expf().
__global__ void dflash_ring_attn_split(
    const float *__restrict__ q,
    const float *__restrict__ cur_k,
    const float *__restrict__ cur_v,
    const __half *__restrict__ ring_k,
    const __half *__restrict__ ring_v,
    const int *__restrict__ pos_ptr,
    float *__restrict__ part_acc,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    int heads, int kv_heads, int n_rows, int v_stride,
    int ring, int sliding, bool causal) {

    const int split = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int row = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = heads / kv_heads;
    const int q_h = kv_h * gqa + warp;

    const int pos0 = pos_ptr[0];
    const int old = max(0, min(pos0, sliding - 1));
    const int start = pos0 - old;
    const int first = max(0, old + row + 1 - sliding);
    const int last = old + (causal ? row : (n_rows - 1));
    const int total_keys = last - first + 1;

    const int chunk = (total_keys + kDflashRingSplits - 1) / kDflashRingSplits;
    const int col_begin = first + split * chunk;
    const int col_end = min(last + 1, col_begin + chunk);

    const int slot = ((row * heads + q_h) * kDflashRingSplits + split);

    if (col_begin >= col_end) {
        if (warp < gqa && lane == 0) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.f;
        }
        return;
    }

    constexpr float kScale = 0.08838834764831844f; // 1 / sqrt(128)
    float4 q_vec = make_float4(0.f, 0.f, 0.f, 0.f);
    if (warp < gqa) {
        q_vec = reinterpret_cast<const float4 *>(q + (size_t(row) * heads + q_h) * 128)[lane];
        q_vec.x *= kScale;
        q_vec.y *= kScale;
        q_vec.z *= kScale;
        q_vec.w *= kScale;
    }

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float m = -INFINITY;
    float l = 0.f;

    __shared__ __half s_k[kDflashRingTile][128];
    __shared__ __half s_v[kDflashRingTile][128];

    const int kv_dim = kv_heads * 128;
    const int kv_off = kv_h * 128;

    for (int base = col_begin; base < col_end; base += kDflashRingTile) {
        const int tile = min(kDflashRingTile, col_end - base);
        for (int idx = tid; idx < tile * 16; idx += blockDim.x) {
            const int r_t = idx >> 4;
            const int c16 = idx & 15;
            const int col = base + r_t;
            if (col < old) {
                const int ring_row = (start + col) % ring;
                const size_t roff = size_t(ring_row) * kv_dim + kv_off;
                reinterpret_cast<uint4 *>(s_k[r_t])[c16] =
                    reinterpret_cast<const uint4 *>(ring_k + roff)[c16];
                reinterpret_cast<uint4 *>(s_v[r_t])[c16] =
                    reinterpret_cast<const uint4 *>(ring_v + roff)[c16];
            } else {
                const int cur = col - old;
                const float *kp = cur_k + (size_t(cur) * kv_heads + kv_h) * 128 + c16 * 8;
                const float *vp = cur_v + size_t(cur) * v_stride + kv_off + c16 * 8;
                const float4 kf0 = reinterpret_cast<const float4 *>(kp)[0];
                const float4 kf1 = reinterpret_cast<const float4 *>(kp)[1];
                const float4 vf0 = reinterpret_cast<const float4 *>(vp)[0];
                const float4 vf1 = reinterpret_cast<const float4 *>(vp)[1];
                __half2 kh[4] = {
                    __floats2half2_rn(kf0.x, kf0.y), __floats2half2_rn(kf0.z, kf0.w),
                    __floats2half2_rn(kf1.x, kf1.y), __floats2half2_rn(kf1.z, kf1.w)
                };
                __half2 vh[4] = {
                    __floats2half2_rn(vf0.x, vf0.y), __floats2half2_rn(vf0.z, vf0.w),
                    __floats2half2_rn(vf1.x, vf1.y), __floats2half2_rn(vf1.z, vf1.w)
                };
                reinterpret_cast<uint4 *>(s_k[r_t])[c16] = *reinterpret_cast<const uint4 *>(kh);
                reinterpret_cast<uint4 *>(s_v[r_t])[c16] = *reinterpret_cast<const uint4 *>(vh);
            }
        }
        __syncthreads();

        if (warp < gqa) {
#pragma unroll
            for (int j = 0; j < kDflashRingTile; ++j) {
                if (j >= tile) break;
                const uint2 kv2 = reinterpret_cast<const uint2 *>(s_k[j])[lane];
                const float2 k0 = __half22float2(*reinterpret_cast<const __half2 *>(&kv2.x));
                const float2 k1 = __half22float2(*reinterpret_cast<const __half2 *>(&kv2.y));
                float dot = q_vec.x * k0.x + q_vec.y * k0.y + q_vec.z * k1.x + q_vec.w * k1.y;
                dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);

                const float m_new = fmaxf(m, dot);
                const float alpha = __expf(m - m_new);
                const float p = __expf(dot - m_new);
                l = l * alpha + p;
                m = m_new;

                const uint2 vv2 = reinterpret_cast<const uint2 *>(s_v[j])[lane];
                const float2 v0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv2.x));
                const float2 v1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv2.y));
                acc.x = acc.x * alpha + p * v0.x;
                acc.y = acc.y * alpha + p * v0.y;
                acc.z = acc.z * alpha + p * v1.x;
                acc.w = acc.w * alpha + p * v1.y;
            }
        }
        __syncthreads();
    }

    if (warp < gqa) {
        reinterpret_cast<float4 *>(part_acc + size_t(slot) * 128)[lane] = acc;
        if (lane == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
    }
}

__global__ void dflash_ring_attn_reduce(
    const float *__restrict__ part_acc,
    const float *__restrict__ part_m,
    const float *__restrict__ part_l,
    float *__restrict__ out,
    int heads) {

    const int q_h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int base = (row * heads + q_h) * kDflashRingSplits;

    float m_max = -INFINITY;
#pragma unroll
    for (int s = 0; s < kDflashRingSplits; ++s) {
        const float ms = part_m[base + s];
        if (ms > m_max) m_max = ms;
    }

    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float l_sum = 0.f;
#pragma unroll
    for (int s = 0; s < kDflashRingSplits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.f) {
            const float w = __expf(part_m[base + s] - m_max);
            l_sum += ls * w;
            const float4 a = reinterpret_cast<const float4 *>(part_acc + size_t(base + s) * 128)[lane];
            acc.x += a.x * w;
            acc.y += a.y * w;
            acc.z += a.z * w;
            acc.w += a.w * w;
        }
    }
    const float inv = l_sum > 0.f ? (1.f / l_sum) : 0.f;
    acc.x *= inv;
    acc.y *= inv;
    acc.z *= inv;
    acc.w *= inv;
    reinterpret_cast<float4 *>(out + (size_t(row) * heads + q_h) * 128)[lane] = acc;
}

void launch_ring_attn(ggml_tensor *work, cudaStream_t stream, void *) {
    const auto *q = work->src[0];
    const auto *k = work->src[1];
    const auto *v = work->src[2];
    const auto *ring_k = work->src[3];
    const auto *ring_v = work->src[4];
    const auto *pos = work->src[5];

    const int heads = int(q->ne[1]);
    const int n_rows = int(q->ne[2]);
    const int kv_heads = int(k->ne[1]);
    const int gqa = heads / kv_heads;
    const int v_stride = int(v->nb[1] / sizeof(float));
    const int ring = int(ring_k->ne[1]);
    const int sliding = work->op_params[7];
    const bool causal = work->op_params[8] != 0;

    auto *base = static_cast<float *>(work->data);
    const size_t out_elems = size_t(n_rows) * heads * 128;
    const size_t acc_elems = out_elems * kDflashRingSplits;
    const size_t ml_elems = size_t(n_rows) * heads * kDflashRingSplits;
    float *part_acc = base + out_elems;
    float *part_m = part_acc + acc_elems;
    float *part_l = part_m + ml_elems;

    dflash_ring_attn_split<<<dim3(kDflashRingSplits, kv_heads, n_rows), gqa * 32, 0, stream>>>(
        static_cast<const float *>(q->data),
        static_cast<const float *>(k->data),
        static_cast<const float *>(v->data),
        static_cast<const __half *>(ring_k->data),
        static_cast<const __half *>(ring_v->data),
        static_cast<const int *>(pos->data),
        part_acc, part_m, part_l,
        heads, kv_heads, n_rows, v_stride, ring, sliding, causal);
    dflash_ring_attn_reduce<<<dim3(heads, n_rows), 32, 0, stream>>>(
        part_acc, part_m, part_l, base, heads);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) GGML_ABORT("DFlash ring attn CUDA: %s", cudaGetErrorString(error));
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

ggml_tensor *cuda_dflash_attention(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                   ggml_tensor *ring_k, ggml_tensor *ring_v, ggml_tensor *positions,
                                   int sliding, bool causal) {
    if (!q || !k || !v || !ring_k || !ring_v || !positions) return nullptr;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(q) || !ggml_is_contiguous(k) ||
        v->nb[0] != sizeof(float) || (v->nb[1] % 16) != 0 || (v->view_offs % 16) != 0)
        return nullptr;
    if (q->ne[0] != 128 || k->ne[0] != 128 || q->ne[2] != k->ne[2] || q->ne[3] != 1 || k->ne[3] != 1)
        return nullptr;
    const int heads = int(q->ne[1]), kv_heads = int(k->ne[1]), n_rows = int(q->ne[2]);
    if (kv_heads <= 0 || heads <= 0 || (heads % kv_heads) != 0 || (heads / kv_heads) > 16 ||
        n_rows <= 0 || n_rows > 8)
        return nullptr;
    if (!ggml_is_matrix(v) || v->ne[0] != kv_heads * 128 || v->ne[1] != n_rows)
        return nullptr;
    if (ring_k->type != GGML_TYPE_F16 || ring_v->type != GGML_TYPE_F16 ||
        !ggml_is_matrix(ring_k) || !ggml_are_same_shape(ring_k, ring_v) ||
        !ggml_is_contiguous(ring_k) || !ggml_is_contiguous(ring_v) ||
        ring_k->ne[0] != kv_heads * 128 || ring_k->ne[1] <= 0)
        return nullptr;
    if (positions->type != GGML_TYPE_I32 || ggml_nelements(positions) < n_rows)
        return nullptr;

    const int64_t total_elems = int64_t(n_rows) * heads * (128 + kDflashRingSplits * 130);
    auto *work = ggml_new_tensor_1d(c, GGML_TYPE_F32, total_elems);
    work->op = GGML_OP_CUSTOM;
    work->src[0] = q;
    work->src[1] = k;
    work->src[2] = v;
    work->src[3] = ring_k;
    work->src[4] = ring_v;
    work->src[5] = positions;
    work->op_params[7] = sliding;
    work->op_params[8] = causal ? 1 : 0;
    ggml_set_name(work, "cuda.dflash.ring_attn");
    qwenedge_cuda_attach(work, launch_ring_attn, nullptr);
    return ggml_view_3d(c, work, 128, heads, n_rows, 128 * sizeof(float), heads * 128 * sizeof(float), 0);
}
} // namespace qwenedge::native
