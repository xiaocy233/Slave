#include "round.hpp"
#include "graph/dflash_tree_abi.h"
#include "graph/spec_ops.hpp"
#include "dispatch.hpp"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/unary.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace qwenedge::native {
namespace {
__global__ void unpack_iq4_rows(const block_iq4_nl *blocks, float *values, int pairs) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= pairs) return;
    const auto &block = blocks[i / 16];
    const int lane = i % 16;
    const int q = block.qs[lane];
    const float d = __half2float(block.d);
    float *out = values + (i / 16)*32 + lane;
    out[0] = d * kvalues_iq4nl[q & 15];
    out[16] = d * kvalues_iq4nl[q >> 4];
}
__global__ void unpack_q8_0_rows(const block_q8_0 *blocks, float *values, int total_blocks) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int blk = idx >> 3;
    if (blk >= total_blocks) return;
    const int g = idx & 7;
    const auto &block = blocks[blk];
    const float d = __half2float(block.d);
    const int off = g << 2;
    const float4 v = make_float4(
        d * float(block.qs[off + 0]),
        d * float(block.qs[off + 1]),
        d * float(block.qs[off + 2]),
        d * float(block.qs[off + 3]));
    reinterpret_cast<float4 *>(values + size_t(blk) * 32 + off)[0] = v;
}
__device__ __forceinline__ uint32_t ple_system_read_u32(const uint32_t *p) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t *>(p);
#endif
}
__global__ void publish_ple_mailbox(const int *ids, const int *positions, int count, PleMailbox *box) {
    if (box->timed_out) return;
    const int tid = threadIdx.x;
    if (tid < count) box->tokens[tid] = ids[tid];
    if (tid == 0) {
        box->pos = positions[0];
        box->count = count;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const uint32_t next = box->published + 1;
#if __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&box->published), "r"(next) : "memory");
#else
        *reinterpret_cast<volatile uint32_t *>(&box->published) = next;
#endif
    }
}
__device__ __forceinline__ uint32_t ple_system_read_u32_relaxed(const uint32_t *p) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t *>(p);
#endif
}
__global__ void wait_ple_mailbox_ready(PleMailbox *box) {
    if (threadIdx.x != 0) return;
    const uint32_t seq = ple_system_read_u32(&box->published);
    uint64_t start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    while (!box->timed_out && ple_system_read_u32(&box->completed) != seq) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start > 5000000000ull) {
            box->timed_out = 1;
            __threadfence_system();
            break;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
}
// Coalesced 32-bit PCIe system-scope reads into shared memory (32 IQ4_NL blocks = 576 bytes = 144 u32 per CTA).
__global__ void unpack_ple_iq4_coalesced(const PleMailbox *box, const block_iq4_nl *blocks,
                                         float *values, int total_blocks) {
    if (box->timed_out) return;
    constexpr int kBlocksPerCta = 32;
    constexpr int kBytesPerCta = kBlocksPerCta * int(sizeof(block_iq4_nl)); // 576 bytes (multiple of 4)
    constexpr int kWordsPerCta = kBytesPerCta / 4; // 144 u32 words
    __shared__ uint32_t smem[kWordsPerCta];
    const int base_blk = int(blockIdx.x) * kBlocksPerCta;
    const int n_blks = min(kBlocksPerCta, total_blocks - base_blk);
    if (n_blks <= 0) return;
    const int n_words = (n_blks * int(sizeof(block_iq4_nl)) + 3) / 4;
    const auto *src_u32 = reinterpret_cast<const uint32_t *>(blocks + base_blk);
    for (int w = int(threadIdx.x); w < n_words; w += int(blockDim.x))
        smem[w] = ple_system_read_u32_relaxed(src_u32 + w);
    __syncthreads();
    const auto *s_blocks = reinterpret_cast<const block_iq4_nl *>(smem);
    const int total_pairs = n_blks * 16;
    for (int p = int(threadIdx.x); p < total_pairs; p += int(blockDim.x)) {
        const int b = p >> 4;
        const int lane = p & 15;
        const auto &blk = s_blocks[b];
        const int q = blk.qs[lane];
        const float d = __half2float(blk.d);
        float *out = values + size_t(base_blk + b) * 32 + lane;
        out[0] = d * kvalues_iq4nl[q & 15];
        out[16] = d * kvalues_iq4nl[q >> 4];
    }
}

// Fused PLE query/key RMSNorm + scaled dot + signed-sqrt-sigmoid gate + value gating + conv RMSNorm.
// Replaces 15 separate kernels in Plan::ple() with ONE single CTA-per-(hc, token) pass!
__global__ void __launch_bounds__(256, 4) ple_gate_norm_kernel(
        const float *__restrict__ x,
        const float *__restrict__ key,
        const float *__restrict__ val,
        const float *__restrict__ g_q,
        const float *__restrict__ g_k,
        const float *__restrict__ g_c,
        float *__restrict__ gated_out,
        float *__restrict__ normed_out,
        int hidden, int hc, float eps) {
    const int h = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int w4 = hidden >> 2;
    const size_t xk_base4 = (size_t(tok) * hc + h) * w4;
    const size_t v_base4  = size_t(tok) * w4;
    const size_t g_base4  = size_t(h) * w4;

    const float4 *x4p  = reinterpret_cast<const float4 *>(x) + xk_base4;
    const float4 *k4p  = reinterpret_cast<const float4 *>(key) + xk_base4;
    const float4 *v4p  = reinterpret_cast<const float4 *>(val) + v_base4;
    const float4 *gq4p = reinterpret_cast<const float4 *>(g_q) + g_base4;
    const float4 *gk4p = reinterpret_cast<const float4 *>(g_k) + g_base4;
    const float4 *gc4p = reinterpret_cast<const float4 *>(g_c) + g_base4;

    float sx = 0.f, sk = 0.f, sdot = 0.f;
    for (int i = tid; i < w4; i += 256) {
        const float4 xv = x4p[i];
        const float4 kv = k4p[i];
        const float4 gqv = gq4p[i];
        const float4 gkv = gk4p[i];
        sx   += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        sk   += kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        sdot += (xv.x * gqv.x) * (kv.x * gkv.x) + (xv.y * gqv.y) * (kv.y * gkv.y) +
                (xv.z * gqv.z) * (kv.z * gkv.z) + (xv.w * gqv.w) * (kv.w * gkv.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sx   += __shfl_xor_sync(0xffffffffu, sx, o);
        sk   += __shfl_xor_sync(0xffffffffu, sk, o);
        sdot += __shfl_xor_sync(0xffffffffu, sdot, o);
    }
    __shared__ float s_buf[3][8];
    if (lane == 0) { s_buf[0][warp] = sx; s_buf[1][warp] = sk; s_buf[2][warp] = sdot; }
    __syncthreads();
    if (warp == 0) {
        float a = lane < 8 ? s_buf[0][lane] : 0.f;
        float b = lane < 8 ? s_buf[1][lane] : 0.f;
        float d = lane < 8 ? s_buf[2][lane] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            a += __shfl_xor_sync(0xffffffffu, a, o);
            b += __shfl_xor_sync(0xffffffffu, b, o);
            d += __shfl_xor_sync(0xffffffffu, d, o);
        }
        if (lane == 0) {
            const float inv_x = rsqrtf(a / float(hidden) + eps);
            const float inv_k = rsqrtf(b / float(hidden) + eps);
            const float score = d * (inv_x * inv_k * rsqrtf(float(hidden)));
            const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
            const float sgn = score > 0.f ? 1.f : (score < 0.f ? -1.f : 0.f);
            s_buf[0][0] = __frcp_rn(1.f + __expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    const float gate = s_buf[0][0];

    float4 *gd_out = reinterpret_cast<float4 *>(gated_out) + xk_base4;
    float sg = 0.f;
    for (int i = tid; i < w4; i += 256) {
        const float4 vv = v4p[i];
        const float4 gv = make_float4(vv.x * gate, vv.y * gate, vv.z * gate, vv.w * gate);
        gd_out[i] = gv;
        sg += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sg += __shfl_xor_sync(0xffffffffu, sg, o);
    if (lane == 0) s_buf[0][warp] = sg;
    __syncthreads();
    if (warp == 0) {
        float a = lane < 8 ? s_buf[0][lane] : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) s_buf[0][0] = rsqrtf(a / float(hidden) + eps);
    }
    __syncthreads();
    const float inv_g = s_buf[0][0];

    float4 *nm_out = reinterpret_cast<float4 *>(normed_out) + xk_base4;
    for (int i = tid; i < w4; i += 256) {
        const float4 gv = gd_out[i];
        const float4 gc = gc4p[i];
        nm_out[i] = make_float4(gv.x * inv_g * gc.x, gv.y * inv_g * gc.y,
                                gv.z * inv_g * gc.z, gv.w * inv_g * gc.w);
    }
}


template <bool IsQ8>
__global__ void __launch_bounds__(32, 16) ple_direct_gather_kernel(
        const int *__restrict__ ids,
        const int *__restrict__ prev_tokens,
        PleDevMap map,
        PleHashParams hp,
        int width,
        int row_bytes,
        float *__restrict__ out) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int lane = int(threadIdx.x);

    uint32_t row = 0;
    if (lane == 0) {
        uint64_t mixed = uint64_t(uint32_t(ids[t])) * hp.multipliers[0];
        bool cut = false;
        const int j_target = (h / hp.per_gram) + 1;
        for (int j = 1; j <= j_target; ++j) {
            const int prev = (t >= j) ? ids[t - j] : prev_tokens[j - 1 - t];
            cut = cut || (prev == hp.eos);
            mixed ^= uint64_t(uint32_t(cut ? hp.eos : prev)) * hp.multipliers[j];
        }
        row = static_cast<uint32_t>(hp.offsets[h] + mixed % hp.moduli[h]);
    }
    row = __shfl_sync(0xffffffffu, row, 0);

    const size_t byte_off = size_t(row) * size_t(row_bytes);
    const uint8_t *src = nullptr;
    for (int c = 0; c < map.n_chunks; ++c) {
        if (byte_off >= map.chunk_start[c] && byte_off + size_t(row_bytes) <= map.chunk_end[c]) {
            src = reinterpret_cast<const uint8_t *>(map.dev_base[c] + (byte_off - map.chunk_start[c]));
            break;
        }
    }
    float *dst = out + (size_t(t) * size_t(hp.n_heads) + size_t(h)) * size_t(width);
    if (!src) {
        for (int i = lane; i < width; i += 32) dst[i] = 0.f;
        return;
    }

    __shared__ uint32_t s_raw[144]; // up to 576 bytes (128-wide Q8_0=136B, IQ4_NL=72B, 256-wide Q8_0=272B)
    const int n_words = (row_bytes + 3) >> 2;
    if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
        const auto *src_u32 = reinterpret_cast<const uint32_t *>(src);
        for (int w = lane; w < n_words; w += 32) s_raw[w] = src_u32[w];
    } else {
        auto *s_u8 = reinterpret_cast<uint8_t *>(s_raw);
        for (int b = lane; b < row_bytes; b += 32) s_u8[b] = src[b];
    }
    __syncwarp();

    const int n_blocks = width >> 5;
    if constexpr (IsQ8) {
        const auto *blks = reinterpret_cast<const block_q8_0 *>(s_raw);
        for (int b = 0; b < n_blocks; ++b) {
            const float d = __half2float(blks[b].d);
            dst[b * 32 + lane] = d * float(blks[b].qs[lane]);
        }
    } else {
        const auto *blks = reinterpret_cast<const block_iq4_nl *>(s_raw);
        for (int b = 0; b < n_blocks; ++b) {
            const float d = __half2float(blks[b].d);
            const int q = blks[b].qs[lane & 15];
            const int val = (lane < 16) ? kvalues_iq4nl[q & 15] : kvalues_iq4nl[q >> 4];
            dst[b * 32 + lane] = d * float(val);
        }
    }
}

__global__ void unpack_ple_q8_0_coalesced(const PleMailbox *box, const block_q8_0 *blocks,
                                          float *values, int total_blocks) {
    if (box->timed_out) return;
    constexpr int kBlocksPerCta = 32;
    constexpr int kBytesPerCta = kBlocksPerCta * int(sizeof(block_q8_0)); // 1088 bytes (multiple of 4)
    constexpr int kWordsPerCta = kBytesPerCta / 4; // 272 u32 words
    __shared__ uint32_t smem[kWordsPerCta];
    const int base_blk = int(blockIdx.x) * kBlocksPerCta;
    const int n_blks = min(kBlocksPerCta, total_blocks - base_blk);
    if (n_blks <= 0) return;
    const int n_words = (n_blks * int(sizeof(block_q8_0)) + 3) / 4;
    const auto *src_u32 = reinterpret_cast<const uint32_t *>(blocks + base_blk);
    for (int w = int(threadIdx.x); w < n_words; w += int(blockDim.x))
        smem[w] = ple_system_read_u32_relaxed(src_u32 + w);
    __syncthreads();
    const auto *s_blocks = reinterpret_cast<const block_q8_0 *>(smem);
    const int tid = int(threadIdx.x);
    const int b = tid >> 3;
    if (b < n_blks) {
        const int g = tid & 7;
        const auto &blk = s_blocks[b];
        const float d = __half2float(blk.d);
        const int off = g << 2;
        const float4 v = make_float4(
            d * float(blk.qs[off + 0]),
            d * float(blk.qs[off + 1]),
            d * float(blk.qs[off + 2]),
            d * float(blk.qs[off + 3]));
        reinterpret_cast<float4 *>(values + size_t(base_blk + b) * 32 + off)[0] = v;
    }
}
__device__ __forceinline__ float ple_exact_silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}
__device__ __forceinline__ float ple_tap_f32(float v) { return v; }
__device__ __forceinline__ float ple_tap_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float ple_tap_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename TapT>
__global__ void ple_state_conv4(const float *normed, float *state, int slot_stride, const int *back,
                                const TapT *taps, const float *gated, const float *residual,
                                float *result, int channels, int tokens, int ngram, int slots, const DFlashTreeRow *tree) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    const int h = 3 * ngram;
    float buf[24];
    const float *old = state + size_t(*back) * slot_stride + size_t(ch) * h;
    for (int k = 0; k < h; ++k) buf[k] = old[k];
    if (tree) {
        const TapT *w = taps + 4 * ch;
        const float w0 = ple_tap_f32(w[0]), w1 = ple_tap_f32(w[1]), w2 = ple_tap_f32(w[2]), w3 = ple_tap_f32(w[3]);
        for (int t = 0; t < tokens; ++t) {
            const size_t idx = size_t(t) * channels + ch;
            const float *parent = t ? state + size_t(tokens - 1 - tree[t].parent) * slot_stride + size_t(ch) * h : buf;
            float *dst = state + size_t(tokens - 1 - t) * slot_stride + size_t(ch) * h;
            float value = __fmul_rn(parent[0], w0);
            value = __fadd_rn(value, __fmul_rn(parent[ngram], w1));
            value = __fadd_rn(value, __fmul_rn(parent[2*ngram], w2));
            value = __fadd_rn(value, __fmul_rn(normed[idx], w3));
            for (int k = 1; k < h; ++k) dst[k-1] = parent[k];
            dst[h-1] = normed[idx];
            result[idx] = __fadd_rn(residual[idx], __fadd_rn(gated[idx], ple_exact_silu(value)));
        }
        return;
    }
    for (int t = 0; t < tokens; ++t) buf[h + t] = normed[size_t(t) * channels + ch];
    for (int j = 0; j < slots; ++j) {
        float *dst = state + size_t(j) * slot_stride + size_t(ch) * h;
        for (int k = 0; k < h; ++k) dst[k] = buf[tokens - j + k];
    }
    const TapT *w = taps + 4 * ch;
    const float w0 = ple_tap_f32(w[0]), w1 = ple_tap_f32(w[1]), w2 = ple_tap_f32(w[2]), w3 = ple_tap_f32(w[3]);
    for (int t = 0; t < tokens; ++t) {
        float value = __fmul_rn(buf[t], w0);
        value = __fadd_rn(value, __fmul_rn(buf[t + ngram], w1));
        value = __fadd_rn(value, __fmul_rn(buf[t + 2 * ngram], w2));
        value = __fadd_rn(value, __fmul_rn(buf[t + 3 * ngram], w3));
        const size_t idx = size_t(t) * channels + ch;
        result[idx] = __fadd_rn(residual[idx], __fadd_rn(gated[idx], ple_exact_silu(value)));
    }
}
template <typename TapT>
__global__ void ple_prefill_conv4_v4(const float *__restrict__ normed, const float *__restrict__ state,
                                     int slot_stride, const int *__restrict__ snapshot,
                                     const TapT *__restrict__ taps, const float *__restrict__ gated,
                                     const float *__restrict__ residual, float *__restrict__ result,
                                     int channels, int tokens, int ngram) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int ch = c4 << 2;
    if (ch >= channels || t >= tokens) return;
    const int h = 3 * ngram;
    const size_t ch4_stride = size_t(channels) >> 2;
    const auto *normed4 = reinterpret_cast<const float4 *>(normed);
    const auto *gated4 = reinterpret_cast<const float4 *>(gated);
    const auto *res4 = reinterpret_cast<const float4 *>(residual);
    auto *out4 = reinterpret_cast<float4 *>(result);

    float4 x0, x1, x2;
    const float4 x3 = normed4[size_t(t) * ch4_stride + c4];
    if (t >= h) {
        x0 = normed4[size_t(t - 3 * ngram) * ch4_stride + c4];
        x1 = normed4[size_t(t - 2 * ngram) * ch4_stride + c4];
        x2 = normed4[size_t(t - ngram) * ch4_stride + c4];
    } else {
        const float *prev = state + size_t(*snapshot) * size_t(slot_stride);
        auto load_tap = [&](int off) -> float4 {
            const int src_t = t + off - h;
            if (src_t >= 0) return normed4[size_t(src_t) * ch4_stride + c4];
            const int k = t + off;
            return make_float4(prev[size_t(ch + 0) * h + k],
                               prev[size_t(ch + 1) * h + k],
                               prev[size_t(ch + 2) * h + k],
                               prev[size_t(ch + 3) * h + k]);
        };
        x0 = load_tap(0);
        x1 = load_tap(ngram);
        x2 = load_tap(2 * ngram);
    }

    const float4 g = gated4[size_t(t) * ch4_stride + c4];
    const float4 r = res4[size_t(t) * ch4_stride + c4];
    const TapT *w0p = taps + 4 * (ch + 0);
    const TapT *w1p = taps + 4 * (ch + 1);
    const TapT *w2p = taps + 4 * (ch + 2);
    const TapT *w3p = taps + 4 * (ch + 3);

    auto eval_lane = [&](float a0, float a1, float a2, float a3, const TapT *wp, float gv, float rv) -> float {
        float v = __fmul_rn(a0, ple_tap_f32(wp[0]));
        v = __fadd_rn(v, __fmul_rn(a1, ple_tap_f32(wp[1])));
        v = __fadd_rn(v, __fmul_rn(a2, ple_tap_f32(wp[2])));
        v = __fadd_rn(v, __fmul_rn(a3, ple_tap_f32(wp[3])));
        return __fadd_rn(rv, __fadd_rn(gv, ple_exact_silu(v)));
    };

    out4[size_t(t) * ch4_stride + c4] = make_float4(
        eval_lane(x0.x, x1.x, x2.x, x3.x, w0p, g.x, r.x),
        eval_lane(x0.y, x1.y, x2.y, x3.y, w1p, g.y, r.y),
        eval_lane(x0.z, x1.z, x2.z, x3.z, w2p, g.z, r.z),
        eval_lane(x0.w, x1.w, x2.w, x3.w, w3p, g.w, r.w));
}
__global__ void ple_prefill_save_state(const float *__restrict__ normed, float *__restrict__ state,
                                       int slot_stride, int channels, int tokens, int h, int slots) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    const int j = blockIdx.z;
    if (ch >= channels || k >= h || j >= slots) return;
    const int src_t = tokens - j - h + k;
    state[size_t(j) * slot_stride + size_t(ch) * h + k] = normed[size_t(src_t) * channels + ch];
}
template <typename TapT>
__global__ void ple_conv_four(const float *history, const TapT *taps, const float *gated,
                              const float *residual, float *result, int channels, int stride, int dilation) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (channel >= channels) return;
    const float *x = history + size_t(channel)*stride + token;
    const TapT *w = taps + 4*channel;
    float value = __fmul_rn(x[0], ple_tap_f32(w[0]));
#pragma unroll
    for (int j=1; j<4; ++j)
        value = __fadd_rn(value, __fmul_rn(x[j*dilation], ple_tap_f32(w[j])));
    const size_t i = size_t(token)*channels+channel;
    result[i] = __fadd_rn(residual[i], __fadd_rn(gated[i], ple_exact_silu(value)));
}
__global__ void gate_attention_rows(const float *attention, const float *query, block_q8_1 *out,
                                    int width, int stride, int head_dim) {
    const int row=blockIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
    const int head=col/head_dim;
    const float gate=query[size_t(row)*stride+(2*head+1)*head_dim+col%head_dim];
    const float v=attention[size_t(row)*width+col]*(1.f/(1.f+expf(-gate)));
    const float maximum=warp_reduce_max<32>(fabsf(v)), sum=warp_reduce_sum<32>(v);
    const float d=maximum/127.f;
    auto &block=out[(size_t(row)*width+col)/32];
    block.qs[col%32]=maximum==0.f ? 0 : int8_t(roundf(v/d));
    if (!(col%32)) block.ds=make_half2(d,sum);
}
__global__ void fill_mask(const int *positions, unsigned short *mask, int width, int sliding,
                          bool bidirectional) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width)
        return;
    const int pos = positions[row];
    const int end = bidirectional ? positions[gridDim.y - 1] : pos;
    const int start = sliding > 0 ? pos + 1 - sliding : 0;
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
template<bool Post, int Width = 2048, int Threads = 1024>
__global__ void hc_normalize_pack(const float *x, const float *scales, float *normalized,
                                  block_q8_1 *packed, int branches, float eps,
                                  const float *branch, const float *gates, float *combined) {
    constexpr int Elems = Width / Threads;
    const int row = blockIdx.x, pos = row * Width + threadIdx.x;
    float vals[Elems];
    float local_ss = 0.f;
    const int first = (row / branches) * Width + threadIdx.x;
    const float gate = Post ? gates[row] : 0.f;
#pragma unroll
    for (int j = 0; j < Elems; ++j) {
        float v = x[pos + j * Threads];
        if constexpr (Post) {
            v = fmaf(branch[first + j * Threads], gate, v);
            combined[pos + j * Threads] = v;
        }
        vals[j] = v;
        local_ss = fmaf(v, v, local_ss);
    }
    __shared__ float partial[32];
    const float ss = block_reduce<block_reduce_method::SUM, Threads>(local_ss, partial);
    const float inv = rsqrtf(ss / Width + eps);
#pragma unroll
    for (int j = 0; j < Elems; ++j) {
        const int col = threadIdx.x + j * Threads, k = pos + j * Threads;
        const float v = inv * vals[j] * scales[(row % branches) * Width + col];
        normalized[k] = v;
        const float maximum = warp_reduce_max<32>(fabsf(v)), sum = warp_reduce_sum<32>(v);
        const float d = maximum / 127.f;
        auto &block = packed[k / 32];
        block.qs[col % 32] = maximum == 0.f ? 0 : int8_t(roundf(v / d));
        if (!(col % 32)) block.ds = make_half2(d, sum);
    }
}
void launch_hc_norm(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *x = out->src[0];
    const int width = int(x->ne[0]);
    const int rows = int(x->ne[1] * x->ne[2]);
    auto *dst = static_cast<float *>(out->data);
    float eps;
    std::memcpy(&eps, out->op_params + 6, sizeof eps);
    const auto *input = static_cast<const float *>(x->data);
    const auto *scale = static_cast<const float *>(out->src[1]->data);
    const auto count = ggml_nelements(x);
    const int branches = int(x->ne[1]);
    if (width == 2560) {
        if (out->src[2])
            hc_normalize_pack<true, 2560, 512><<<rows, 512, 0, stream>>>(input, scale, dst + count,
                reinterpret_cast<block_q8_1 *>(dst + 2 * count), branches, eps,
                static_cast<const float *>(out->src[2]->data), static_cast<const float *>(out->src[3]->data), dst);
        else
            hc_normalize_pack<false, 2560, 512><<<rows, 512, 0, stream>>>(input, scale, dst,
                reinterpret_cast<block_q8_1 *>(dst + count), branches, eps, nullptr, nullptr, nullptr);
    } else {
        if (out->src[2])
            hc_normalize_pack<true, 2048, 1024><<<rows, 1024, 0, stream>>>(input, scale, dst + count,
                reinterpret_cast<block_q8_1 *>(dst + 2 * count), branches, eps,
                static_cast<const float *>(out->src[2]->data), static_cast<const float *>(out->src[3]->data), dst);
        else
            hc_normalize_pack<false, 2048, 1024><<<rows, 1024, 0, stream>>>(input, scale, dst,
                reinterpret_cast<block_q8_1 *>(dst + count), branches, eps, nullptr, nullptr, nullptr);
    }
}
template<bool Pack>
__global__ void hc_branches(const float *projection, float *low, float *injection, block_q8_1 *packed,
                            int rank, int branches, int inj_split) {
    const int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= (inj_split == 0 ? rank : rank + branches)) return;
    const int stride = rank + branches * inj_split;
    if (col < rank) {
        const float v = projection[t*stride+col] * (1.f / branches);
        const float value = ggml_cuda_op_silu_single(v);
        low[t*rank+col] = value;
        if constexpr (Pack) {
            const float maximum = warp_reduce_max<32>(fabsf(value)), sum = warp_reduce_sum<32>(value);
            const float d = maximum/127.f;
            auto &b = packed[(t*rank+col)/32];
            b.qs[col%32] = maximum == 0.f ? 0 : int8_t(roundf(value/d));
            if (!(col%32)) b.ds = make_half2(d,sum);
        }
    } else {
        const int b_idx = col - rank;
        float acc = 0.f;
        const float *p = projection + t * stride + rank + b_idx * inj_split;
        for (int k = 0; k < inj_split; ++k) acc += p[k];
        const float v = acc * (1.f / branches);
        injection[t*branches+b_idx] = 2.f * (1.f / (1.f + expf(-v)));
    }
}
void launch_hc_activate(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *x = out->src[0];
    const int branches = out->op_params[6];
    const bool no_inject = (out->op_params[7] & (1 << 8)) != 0;
    const int inj_split = no_inject ? 0 : ((((out->op_params[7] >> 1) & 0x7f) > 0) ? ((out->op_params[7] >> 1) & 0x7f) : 1);
    const int rank = int(x->ne[0]) - branches * inj_split;
    const int rows = int(x->ne[1]);
    auto *dst = static_cast<float *>(out->data);
    const int out_cols = no_inject ? rank : (rank + branches);
    const auto grid = dim3((out_cols+127)/128,rows);
    auto *gates = no_inject ? nullptr : (dst + size_t(rank)*rows);
    if (out->op_params[7] & 1)
        hc_branches<true><<<grid,128,0,stream>>>(static_cast<const float *>(x->data),dst,gates,
            reinterpret_cast<block_q8_1 *>(dst + size_t(out_cols) * rows),rank,branches,inj_split);
    else hc_branches<false><<<grid,128,0,stream>>>(static_cast<const float *>(x->data),dst,gates,nullptr,rank,branches,inj_split);
}
__device__ __forceinline__ unsigned long long qsa_key(float value, int group) {
    return (static_cast<unsigned long long>(__float_as_uint(fmaxf(value, 0.f))) << 32) |
           (0xffffffffu - unsigned(group));
}
template<int Items>
__global__ void select_qsa_groups(const float *scores, const int *positions, unsigned short *mask,
                                  int count, int window, int pool, int top) {
    constexpr int threads = 128;
    using Sort = cub::BlockRadixSort<unsigned long long,threads,Items>;
    __shared__ typename Sort::TempStorage scratch;
    __shared__ unsigned long long cutoff;
    const int row = blockIdx.x, visible = positions[row] + 1, complete = visible / pool;
    scores += row * count;
    mask += row * window;
    if (complete > top) {
        unsigned long long keys[Items];
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            const int id = threadIdx.x + j*threads;
            keys[j] = id < complete ? qsa_key(scores[id],id) : 0;
        }
        Sort(scratch).SortDescending(keys);
        if (threadIdx.x == (top-1)/Items) cutoff = keys[(top-1)%Items];
        __syncthreads();
    }
    for (int col = threadIdx.x; col < window; col += threads) {
        const int group = col / pool;
        const bool kept = col < visible && (complete <= top || group >= complete ||
                                            qsa_key(scores[group],group) >= cutoff);
        mask[col] = kept ? 0 : 0xfc00;
    }
}
__global__ void select_qsa_groups_large(const float *scores, const int *positions, unsigned short *mask,
                                        int count, int window, int pool, int top) {
    constexpr int threads = 256;
    __shared__ int hist[256];
    __shared__ int s_pos_total;
    __shared__ unsigned long long cutoff;
    const int row = blockIdx.x, visible = positions[row] + 1, complete = visible / pool;
    scores += size_t(row) * count;
    mask += size_t(row) * window;
    if (complete > top) {
        if (threadIdx.x == 0) s_pos_total = 0;
        __syncthreads();
        int local_pos = 0;
        for (int id = threadIdx.x; id < complete; id += threads)
            local_pos += (scores[id] > 0.f);
        if (local_pos) atomicAdd(&s_pos_total, local_pos);
        __syncthreads();
        const bool positive_only = s_pos_total >= top;

        unsigned long long prefix_val = 0, prefix_mask = 0;
        int rank = top - 1;
        for (int b = 7; b >= 0; --b) {
            const int shift = b * 8;
            hist[threadIdx.x] = 0;
            __syncthreads();
            for (int id = threadIdx.x; id < complete; id += threads) {
                const float sc = scores[id];
                if (positive_only && !(sc > 0.f)) continue;
                const unsigned long long k = qsa_key(sc, id);
                if ((k & prefix_mask) == prefix_val)
                    atomicAdd(&hist[(k >> shift) & 0xffu], 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int chosen = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    const int c = hist[bin];
                    if (rank < c) {
                        chosen = bin;
                        break;
                    }
                    rank -= c;
                }
                cutoff = prefix_val | (static_cast<unsigned long long>(chosen) << shift);
            }
            __syncthreads();
            prefix_val = cutoff;
            prefix_mask |= (0xffull << shift);
        }
    }
    if (pool == 4 && (window & 3) == 0 && ((reinterpret_cast<uintptr_t>(mask) & 7u) == 0u)) {
        const int n_groups = window >> 2;
        auto *mask64 = reinterpret_cast<unsigned long long *>(mask);
        for (int g = threadIdx.x; g < n_groups; g += threads) {
            const int col = g << 2;
            if (col >= visible) {
                mask64[g] = 0xfc00fc00fc00fc00ull;
            } else if (col + 4 <= visible) {
                const bool kept = complete <= top || g >= complete || qsa_key(scores[g], g) >= cutoff;
                mask64[g] = kept ? 0ull : 0xfc00fc00fc00fc00ull;
            } else {
                for (int j = 0; j < 4; ++j)
                    mask[col + j] = (col + j < visible) ? 0 : 0xfc00;
            }
        }
        return;
    }
    for (int col = threadIdx.x; col < window; col += threads) {
        const int group = col / pool;
        const bool kept = col < visible && (complete <= top || group >= complete ||
                                            qsa_key(scores[group], group) >= cutoff);
        mask[col] = kept ? 0 : 0xfc00;
    }
}
// Scores are laid out as [position, head, group]. Reduce in head order
// without materializing a ReLU tensor and a new matrix for each head.
__global__ void sum_qsa_heads(const float *raw, float *total, int groups, int heads, int rows) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    for (int row = blockIdx.y; row < rows; row += gridDim.y) {
        const float *p = raw + size_t(row) * heads * groups + group;
        float sum = fmaxf(*p, 0.f);
        for (int head = 1; head < heads; ++head)
            sum += fmaxf(p[size_t(head) * groups], 0.f);
        total[size_t(row) * groups + group] = sum;
    }
}
void launch_qsa_mask(ggml_tensor *out, cudaStream_t stream, void *) {
    const int count = int(out->src[0]->ne[0]);
    auto run = [&]<int Items>() {
        select_qsa_groups<Items><<<out->ne[1],128,0,stream>>>(static_cast<const float *>(out->src[0]->data),
            static_cast<const int *>(out->src[1]->data),static_cast<unsigned short *>(out->data),
            count,int(out->ne[0]),out->op_params[6],out->op_params[7]);
    };
    if (count <= 256) run.template operator()<2>();
    else if (count <= 512) run.template operator()<4>();
    else if (count <= 1024) run.template operator()<8>();
    else select_qsa_groups_large<<<out->ne[1],256,0,stream>>>(static_cast<const float *>(out->src[0]->data),
        static_cast<const int *>(out->src[1]->data),static_cast<unsigned short *>(out->data),
        count,int(out->ne[0]),out->op_params[6],out->op_params[7]);
}
__global__ void live_prefix(const float *scores, int *rows, int proposals, float threshold) {
    if (threshold <= 0.f) {
        *rows = proposals + 1;
        return;
    }
    float chain = 1.f;
    int prefix = 0;
    while (prefix < proposals) {
        chain *= scores[prefix];
        if (!(chain >= threshold)) break;
        ++prefix;
    }
    // Anchor + kept high-confidence chain (at least 2 rows when proposals >= 1 so 1st draft is always tried).
    *rows = min(proposals + 1, max(proposals > 0 ? 2 : 1, prefix + 1));
}
void launch_prefix(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *input = out->src[0];
    live_prefix<<<1, 1, 0, stream>>>(static_cast<const float *>(input->data), static_cast<int *>(out->data),
                                     int(ggml_nelements(input)), reinterpret_cast<const float *>(out->op_params)[6]);
}
__device__ __forceinline__ float dflash2_cal_acc(float p) {
    return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
         : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
}
__global__ void live_prefix_adaptive(const float *__restrict__ scores, const int *__restrict__ rule_bits,
                                     int *__restrict__ out_pair, int proposals, int dflash2) {
    const float slope_r = __int_as_float(rule_bits[0]);
    const float acc_scale = __int_as_float(rule_bits[1]);
    float c = 1.0f, e = 1.0f;
    float bc = 1.0f, be = 0.0f;
    float best_rate = 1.0f;
    int best_t = 1;
    float best_base_exp = 0.0f;
    for (int i = 0; i < proposals; ++i) {
        const float raw = scores[i];
        const float base_p = dflash2 ? dflash2_cal_acc(raw) : raw;
        const float step_p = fminf(0.99f, fmaxf(0.01f, base_p * acc_scale));
        c *= step_p;
        e += c;
        bc *= base_p;
        be += bc;
        const int t = i + 2;
        const float rate = e / (1.0f + slope_r * float(t - 1));
        if (rate > best_rate) {
            best_rate = rate;
            best_t = t;
            best_base_exp = be;
        }
    }
    out_pair[0] = best_t;
    out_pair[1] = __float_as_int(best_base_exp);
}
void launch_prefix_adaptive(ggml_tensor *out, cudaStream_t stream, void *) {
    auto *scores = out->src[0];
    auto *rule = out->src[1];
    live_prefix_adaptive<<<1, 1, 0, stream>>>(
        static_cast<const float *>(scores->data), static_cast<const int *>(rule->data),
        static_cast<int *>(out->data), int(ggml_nelements(scores)), out->op_params[6]);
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
__global__ void standard_quant(const float *__restrict__ src, block_q8_1 *__restrict__ out, int width, int stride) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width)
        return;
    float x = src[size_t(row) * stride + col];
    if constexpr (SwiGLU) {
        const float up = src[size_t(row) * stride + col + width];
        x = (x / (1.f + __expf(-x))) * up;
    }
    const float maxval = warp_reduce_max<32>(fabsf(x));
    const float sum = warp_reduce_sum<32>(x);
    const float d = maxval * (1.f / 127.f);
    const float inv_d = maxval == 0.f ? 0.f : (127.f / maxval);
    auto &b = out[(row * width + col) / 32];
    b.qs[col & 31] = int8_t(__float2int_rn(x * inv_d));
    if ((col & 31) == 0)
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
// One warp encodes one 256-wide head. The per-head (K,V) scales and
// row layout match the Metal cache, including physical rows in tree mode.
__global__ void store_qsa_q8(const float *k, const float *v, const int *pos,
                             int8_t *qk, int8_t *qv, float2 *scales,
                             size_t kh, size_t kr, size_t vh, size_t vr, int capacity) {
    const unsigned lane = threadIdx.x, row = blockIdx.x, head = blockIdx.y;
    const int index = pos[row];
    if (unsigned(index) >= unsigned(capacity)) return;
    const size_t dst = size_t(index) * gridDim.y + head;
    k += row * kr + head * kh;
    v += row * vr + head * vh;
    float keys[8], values[8], km = 0, vm = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        keys[j] = k[lane + 32*j];
        values[j] = v[lane + 32*j];
        km = fmaxf(km, fabsf(keys[j]));
        vm = fmaxf(vm, fabsf(values[j]));
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        km = fmaxf(km, __shfl_xor_sync(0xffffffff, km, delta));
        vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, delta));
    }
    if (lane == 0) scales[dst] = make_float2(km / 127.f, vm / 127.f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t i = dst * 256 + lane + 32*j;
        qk[i] = km > 0 ? int8_t(__float2int_rn(keys[j] * 127.f / km)) : 0;
        qv[i] = vm > 0 ? int8_t(__float2int_rn(values[j] * 127.f / vm)) : 0;
    }
}

// Feed the existing dense/sparse Flash Attention code a temporary FP16
// window. GGML reuses this workspace across layers. Seed-only writes skip it.
__global__ void read_qsa_q8(const int8_t *qk, const int8_t *qv, const float2 *scales, half *out) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    const auto scale = scales[blockIdx.x];
    out[i] = __float2half(qk[i] * scale.x);
    out[size_t(gridDim.x) * 256 + i] = __float2half(qv[i] * scale.y);
}

void require_cuda(ggml_tensor *, int, int, void *) { GGML_ABORT("round_mask requires CUDA"); }
} // namespace
ggml_tensor *cuda_qsa_cache_q8(ggml_context *c, ggml_tensor *k, ggml_tensor *v, ggml_tensor *positions,
                                ggml_tensor *qk, ggml_tensor *qv, ggml_tensor *scales, int window) {
    GGML_ASSERT(k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 && k->ne[0] == 256 &&
                ggml_are_same_shape(k, v) && positions->type == GGML_TYPE_I32 &&
                qk->type == GGML_TYPE_I8 && qv->type == GGML_TYPE_I8 && scales->type == GGML_TYPE_F32 &&
                qk->ne[0] == k->ne[1] * 256 && window >= 0 && window <= qk->ne[1]);
    ggml_tensor *args[]{k, v, positions, qk, qv, scales};
    auto *node = ggml_custom_4d(c, window ? GGML_TYPE_F16 : GGML_TYPE_I32, window ? 256 : 1,
                                window ? k->ne[1] : 1, window ? window : 1, window ? 2 : 1,
                                args, 6, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(node, [](ggml_tensor *out, cudaStream_t stream, void *) {
        auto *keys = out->src[0], *values = out->src[1];
        auto *qk = static_cast<int8_t *>(out->src[3]->data);
        auto *qv = static_cast<int8_t *>(out->src[4]->data);
        auto *scales = static_cast<float2 *>(out->src[5]->data);
        const dim3 grid(unsigned(keys->ne[2]), unsigned(keys->ne[1]));
        store_qsa_q8<<<grid, 32, 0, stream>>>(
            static_cast<const float *>(keys->data), static_cast<const float *>(values->data),
            static_cast<const int *>(out->src[2]->data), qk, qv, scales, keys->nb[1] / 4,
            keys->nb[2] / 4, values->nb[1] / 4, values->nb[2] / 4, int(out->src[3]->ne[1]));
        if (out->ne[3] == 2)
            read_qsa_q8<<<unsigned(out->ne[1] * out->ne[2]), 256, 0, stream>>>(
                qk, qv, scales, static_cast<half *>(out->data));
    }, nullptr);
    ggml_set_name(node, "qsa_cache_q8");
    return node;
}
ggml_tensor *qsa_relu_sum(ggml_context *c, ggml_tensor *raw, int heads) {
    GGML_ASSERT(raw->type == GGML_TYPE_F32 && ggml_is_contiguous(raw) && ggml_is_matrix(raw) &&
                heads > 0 && raw->ne[1] % heads == 0);
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, raw->ne[0], raw->ne[1] / heads, 1, 1,
                                &raw, 1, require_cuda, 1, nullptr);
    node->op_params[6] = heads;
    qwenedge_cuda_attach(node, [](ggml_tensor *out, cudaStream_t stream, void *) {
        const int groups = int(out->ne[0]), rows = int(out->ne[1]);
        const dim3 grid((groups + 127) / 128, rows < 65535 ? rows : 65535);
        sum_qsa_heads<<<grid, 128, 0, stream>>>(static_cast<const float *>(out->src[0]->data),
            static_cast<float *>(out->data), groups, out->op_params[6], rows);
    }, nullptr);
    ggml_set_name(node, "qsa_relu_sum");
    return node;
}
ggml_tensor *qsa_block_mask(ggml_context *c, ggml_tensor *scores, ggml_tensor *positions,
                            int window, int pool, int top, ggml_tensor *dep) {
    GGML_ASSERT(scores->type == GGML_TYPE_F32 && ggml_is_contiguous(scores) && scores->ne[0] > 0 && top > 0);
    ggml_tensor *args[]{scores,positions,dep};
    auto *node = ggml_custom_4d(c, GGML_TYPE_F16, window,scores->ne[1],1,1,args,dep ? 3 : 2,require_cuda,1,nullptr);
    node->op_params[6] = pool;
    node->op_params[7] = top;
    qwenedge_cuda_attach(node,launch_qsa_mask,nullptr);
    ggml_set_name(node,"qsa_block_mask");
    return node;
}
ggml_tensor *hc_norm_q8(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps,
                        ggml_tensor *&normalized, ggml_tensor *&packed, ggml_tensor **combined) {
    const int64_t width = x->ne[0], branches = x->ne[1], rows = x->ne[2];
    const int64_t row_bytes = width * branches / 32 * sizeof(block_q8_1);
    const size_t plane = ggml_nelements(x) * sizeof(float);
    const size_t offset = combined ? plane : 0;
    ggml_tensor *args[]{combined ? x->src[1] : x, scale, x->src[0], x->src[2]};
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, (offset + plane + rows*row_bytes)/sizeof(float), 1, 1, 1,
                                args, combined ? 4 : 2, require_cuda, 1, nullptr);
    if (combined) *combined = ggml_view_3d(c,node,width,branches,rows,width*sizeof(float),width*branches*sizeof(float),0);
    normalized = ggml_view_3d(c,node,width,branches,rows,width*sizeof(float),width*branches*sizeof(float),offset);
    packed = ggml_view_2d(c,node,row_bytes/sizeof(float),rows,row_bytes,offset+plane);
    packed->type = GGML_TYPE_I8;
    packed->ne[0] = row_bytes;
    packed->nb[0] = 1;
    std::memcpy(node->op_params + 6, &eps, sizeof eps);
    qwenedge_cuda_attach(node, launch_hc_norm, nullptr);
    ggml_set_name(node, "hc_norm_q8");
    return node;
}
ggml_tensor *hc_activate(ggml_context *c, ggml_tensor *x, int branches,
                         ggml_tensor *&low, ggml_tensor *&injection, ggml_tensor **packed, int inj_split) {
    const bool no_inject = (inj_split == 0);
    const int64_t rank = x->ne[0] - int64_t(branches) * inj_split, rows = x->ne[1];
    const int64_t out_cols = no_inject ? rank : (rank + branches);
    const int64_t out_elems = out_cols * rows;
    ggml_tensor *args[]{x};
    GGML_ASSERT(!packed || rank % 32 == 0);
    const int64_t bytes = packed ? rank / 32 * sizeof(block_q8_1) : 0;
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, out_elems + bytes*rows/sizeof(float), 1, 1, 1, args, 1, require_cuda, 1, nullptr);
    node->op_params[6] = branches;
    node->op_params[7] = (packed != nullptr ? 1 : 0) | (no_inject ? (1 << 8) : (inj_split << 1));
    low = ggml_view_2d(c,node,rank,rows,rank*sizeof(float),0);
    if (!no_inject)
        injection = ggml_view_2d(c,node,branches,rows,branches*sizeof(float),rank*rows*sizeof(float));
    if (packed) {
        *packed = ggml_view_2d(c,node,bytes/sizeof(float),rows,bytes,out_elems*sizeof(float));
        (*packed)->type = GGML_TYPE_I8;
        (*packed)->ne[0] = bytes;
        (*packed)->nb[0] = 1;
    }
    qwenedge_cuda_attach(node, launch_hc_activate, nullptr);
    ggml_set_name(node, "hc_activations");
    return node;
}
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
    qwenedge_cuda_attach(node, launch_norm, nullptr);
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
ggml_tensor *attention_gate_q8(ggml_context *c, ggml_tensor *a, ggml_tensor *q, int head_dim) {
    ggml_tensor *inputs[]{a,q};
    auto *out=ggml_custom_4d(c,GGML_TYPE_I8,a->ne[0]/32*sizeof(block_q8_1),a->ne[1],1,1,inputs,2,require_cuda,1,nullptr);
    out->op_params[6]=head_dim;
    qwenedge_cuda_attach(out,[](ggml_tensor *t,cudaStream_t stream,void *) {
        const auto *a=t->src[0], *q=t->src[1];
        gate_attention_rows<<<dim3(a->ne[0]/128,a->ne[1]),128,0,stream>>>(
            static_cast<const float *>(a->data),static_cast<const float *>(q->data),
            static_cast<block_q8_1 *>(t->data),int(a->ne[0]),int(q->nb[1]/sizeof(float)),t->op_params[6]);
    },nullptr);
    return out;
}
ggml_tensor *round_swiglu_q8(ggml_context *c, ggml_tensor *x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->ne[0] % 64 == 0);
    ggml_tensor *inputs[]{x};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, x->ne[0] / 64 * sizeof(block_q8_1), x->ne[1], 1, 1, inputs,
                                1, require_cuda, 1, nullptr);
    node->op_params[6] = 1;
    qwenedge_cuda_attach(node, launch_quant, nullptr);
    ggml_set_name(node, "swiglu_q8");
    return node;
}
ggml_tensor *round_quantize(ggml_context *c, ggml_tensor *x) {
    if (x->nb[0] != sizeof(float))
        x = ggml_cont(c, x);
    ggml_tensor *inputs[]{x};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I8, x->ne[0] / 32 * sizeof(block_q8_1), x->ne[1], 1, 1, inputs,
                                1, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(node, launch_quant, nullptr);
    return node;
}

const PleDevMap *ple_direct_register_cuda(const void *host_ptr, size_t total_bytes) {
    if (!host_ptr || total_bytes == 0) return nullptr;
    int dev = 0, can_map = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) != cudaSuccess ||
        !can_map) {
        cudaGetLastError();
        return nullptr;
    }
    struct Key {
        int dev;
        const void *ptr;
        bool operator==(const Key &o) const { return dev == o.dev && ptr == o.ptr; }
    };
    struct Hash {
        size_t operator()(const Key &k) const {
            return std::hash<const void *>{}(k.ptr) ^ (size_t(k.dev) * 2654435761ull);
        }
    };
    struct OwnedPleMap {
        PleDevMap map{};
        std::vector<void *> host_bufs;
        ~OwnedPleMap() {
            for (void *p : host_bufs) {
                if (p) cudaFreeHost(p);
            }
        }
    };
    static std::mutex mu;
    static std::unordered_map<Key, std::unique_ptr<OwnedPleMap>, Hash> cache;
    std::lock_guard<std::mutex> lock(mu);
    const Key key{dev, host_ptr};
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second ? &it->second->map : nullptr;
    }

#ifdef __linux__
    {
        FILE *fp = std::fopen("/proc/meminfo", "r");
        size_t avail_kb = 0, free_kb = 0;
        if (fp) {
            char line[256];
            while (std::fgets(line, sizeof(line), fp)) {
                unsigned long long v = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) avail_kb = size_t(v);
                else if (std::sscanf(line, "MemFree: %llu kB", &v) == 1) free_kb = size_t(v);
            }
            std::fclose(fp);
        }
        const size_t avail_b = std::max(avail_kb, free_kb) * 1024ull;
        if (avail_b < total_bytes + (16ull << 30)) {
            cache.emplace(key, nullptr);
            return nullptr;
        }
    }
#endif

    // Copy PLE table into pure anonymous cudaHostAlloc chunks (NEVER call cudaHostRegister
    // on file-backed GGUF mmap pages). Overlap chunk boundaries by 4096 B (>= max row_bytes 576 B)
    // so no N-gram row ever straddles a chunk boundary.
    constexpr size_t kChunkStep = size_t(2) << 30;
    constexpr size_t kOverlap = 4096;
    auto entry = std::make_unique<OwnedPleMap>();
    const char *src_bytes = static_cast<const char *>(host_ptr);
    size_t cursor = 0;
    while (cursor < total_bytes) {
        if (entry->map.n_chunks >= PleDevMap::kMaxChunks) {
            cache.emplace(key, nullptr);
            return nullptr;
        }
        const size_t lo = (cursor >= kOverlap) ? (cursor - kOverlap) : 0;
        const size_t hi = std::min(total_bytes, cursor + kChunkStep);
        const size_t span = hi - lo;
        void *h_buf = nullptr;
        if (cudaHostAlloc(&h_buf, span, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || !h_buf) {
            cudaGetLastError();
            cache.emplace(key, nullptr);
            return nullptr;
        }
        void *dev_ptr = nullptr;
        if (cudaHostGetDevicePointer(&dev_ptr, h_buf, 0) != cudaSuccess || !dev_ptr) {
            cudaGetLastError();
            cudaFreeHost(h_buf);
            cache.emplace(key, nullptr);
            return nullptr;
        }
        std::memcpy(h_buf, src_bytes + lo, span);
        entry->host_bufs.push_back(h_buf);
        const int idx = entry->map.n_chunks++;
        entry->map.chunk_start[idx] = lo;
        entry->map.chunk_end[idx] = hi;
        entry->map.dev_base[idx] = static_cast<const char *>(dev_ptr);
        cursor = hi;
    }
#ifdef __linux__
    {
        const long ps = sysconf(_SC_PAGESIZE);
        if (ps > 0 && total_bytes >= size_t(ps) * 2) {
            const uintptr_t p = uintptr_t(ps);
            const uintptr_t a = (reinterpret_cast<uintptr_t>(host_ptr) + p - 1) & ~(p - 1);
            const uintptr_t b = (reinterpret_cast<uintptr_t>(host_ptr) + total_bytes) & ~(p - 1);
            if (b > a) (void)madvise(reinterpret_cast<void *>(a), size_t(b - a), MADV_DONTNEED);
        }
    }
#endif
    const PleDevMap *ret = &entry->map;
    cache.emplace(key, std::move(entry));
    return ret;
}

struct PleDirectCtx {
    PleDevMap map;
    PleHashParams hp;
    int width;
    int row_bytes;
    int n_tokens;
    ggml_type src_type;
};

ggml_tensor *ple_direct_gather_cuda(ggml_context *c, ggml_tensor *ids, ggml_tensor *prev_tokens,
                                    ggml_tensor *dep, const PleDevMap *dev_map,
                                    const PleHashParams &hp, int width, int row_bytes,
                                    int n_tokens, ggml_type src_type) {
    if (!dev_map || row_bytes > 576 || (width & 31) != 0) return nullptr;
    ggml_tensor *inputs[]{ids, prev_tokens, dep};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, width, n_tokens * hp.n_heads, 1, 1,
                               inputs, dep ? 3 : 2, require_cuda, 1, nullptr);
    static std::mutex ctx_mu;
    static std::vector<std::unique_ptr<PleDirectCtx>> ctx_pool;
    PleDirectCtx *ctx = nullptr;
    {
        std::lock_guard<std::mutex> lock(ctx_mu);
        ctx_pool.push_back(std::make_unique<PleDirectCtx>(PleDirectCtx{*dev_map, hp, width, row_bytes, n_tokens, src_type}));
        ctx = ctx_pool.back().get();
    }
    qwenedge_cuda_attach(out, [](ggml_tensor *dst, cudaStream_t stream, void *user) {
        const auto *ctx = static_cast<const PleDirectCtx *>(user);
        const dim3 grid(ctx->hp.n_heads, ctx->n_tokens);
        if (ctx->src_type == GGML_TYPE_Q8_0) {
            ple_direct_gather_kernel<true><<<grid, 32, 0, stream>>>(
                static_cast<const int *>(dst->src[0]->data),
                static_cast<const int *>(dst->src[1]->data),
                ctx->map, ctx->hp, ctx->width, ctx->row_bytes,
                static_cast<float *>(dst->data));
        } else {
            ple_direct_gather_kernel<false><<<grid, 32, 0, stream>>>(
                static_cast<const int *>(dst->src[0]->data),
                static_cast<const int *>(dst->src[1]->data),
                ctx->map, ctx->hp, ctx->width, ctx->row_bytes,
                static_cast<float *>(dst->data));
        }
    }, ctx);
    ggml_set_name(out, "ple_direct_gather_cuda");
    return out;
}

ggml_tensor *ple_mailbox_publish(ggml_context *c, ggml_tensor *ids, ggml_tensor *positions, PleMailbox *device_box) {
    ggml_tensor *inputs[]{ids, positions};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(node, [](ggml_tensor *t, cudaStream_t stream, void *ctx) {
        const int count = int(ggml_nelements(t->src[0]));
        publish_ple_mailbox<<<1, 32, 0, stream>>>(
            static_cast<const int *>(t->src[0]->data),
            static_cast<const int *>(t->src[1]->data),
            count, static_cast<PleMailbox *>(ctx));
    }, device_box);
    ggml_set_name(node, "ple_mailbox_publish");
    return node;
}
ggml_tensor *ple_mailbox_unpack_iq4(ggml_context *c, ggml_tensor *dep0, ggml_tensor *dep1,
                                    PleMailbox *device_box, const void *device_rows, int width, int total_rows,
                                    ggml_type src_type) {
    ggml_tensor *inputs[]{dep0, dep1};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, width, total_rows, 1, 1, inputs, 2, require_cuda, 1, nullptr);
    std::memcpy(out->op_params + 6, &device_rows, sizeof(device_rows));
    out->op_params[14] = int32_t(src_type);
    qwenedge_cuda_attach(out, [](ggml_tensor *dst, cudaStream_t stream, void *ctx) {
        const void *rows = nullptr;
        std::memcpy(&rows, dst->op_params + 6, sizeof(rows));
        const int total_blocks = int(ggml_nelements(dst) / 32);
        auto *box = static_cast<PleMailbox *>(ctx);
        wait_ple_mailbox_ready<<<1, 1, 0, stream>>>(box);
        if (ggml_type(dst->op_params[14]) == GGML_TYPE_Q8_0) {
            unpack_ple_q8_0_coalesced<<<(total_blocks + 31) / 32, 256, 0, stream>>>(
                box, static_cast<const block_q8_0 *>(rows),
                static_cast<float *>(dst->data), total_blocks);
        } else {
            unpack_ple_iq4_coalesced<<<(total_blocks + 31) / 32, 256, 0, stream>>>(
                box, static_cast<const block_iq4_nl *>(rows),
                static_cast<float *>(dst->data), total_blocks);
        }
    }, device_box);
    ggml_set_name(out, "ple_mailbox_unpack");
    return out;
}

void ple_gate_norm_cuda(ggml_context *c, ggml_tensor *x, ggml_tensor *key, ggml_tensor *val,
                        ggml_tensor *g_q, ggml_tensor *g_k, ggml_tensor *g_c, float eps,
                        ggml_tensor *&gated_out, ggml_tensor *&normed_out) {
    const int hidden = int(x->ne[0]), hc = int(x->ne[1]), n = int(x->ne[2]);
    ggml_tensor *inputs[]{x, key, val, g_q, g_k, g_c};
    auto *pack = ggml_custom_4d(c, GGML_TYPE_F32, hidden, hc, n, 2, inputs, 6, require_cuda, 1, nullptr);
    pack->op_params[6] = hidden;
    pack->op_params[7] = hc;
    std::memcpy(pack->op_params + 14, &eps, sizeof(float));
    qwenedge_cuda_attach(pack, [](ggml_tensor *dst, cudaStream_t stream, void *) {
        const int hidden = dst->op_params[6];
        const int hc = dst->op_params[7];
        const int n = int(dst->ne[2]);
        float eps = 1e-6f;
        std::memcpy(&eps, dst->op_params + 14, sizeof(float));
        float *gated_p = static_cast<float *>(dst->data);
        float *normed_p = gated_p + size_t(hidden) * hc * n;
        ple_gate_norm_kernel<<<dim3(hc, n), 256, 0, stream>>>(
            static_cast<const float *>(dst->src[0]->data),
            static_cast<const float *>(dst->src[1]->data),
            static_cast<const float *>(dst->src[2]->data),
            static_cast<const float *>(dst->src[3]->data),
            static_cast<const float *>(dst->src[4]->data),
            static_cast<const float *>(dst->src[5]->data),
            gated_p, normed_p, hidden, hc, eps);
    }, nullptr);
    ggml_set_name(pack, "ple_gate_norm_cuda");
    const size_t plane_bytes = size_t(hidden) * hc * n * sizeof(float);
    gated_out  = ggml_view_3d(c, pack, hidden, hc, n, pack->nb[1], pack->nb[2], 0);
    normed_out = ggml_view_3d(c, pack, hidden, hc, n, pack->nb[1], pack->nb[2], plane_bytes);
}

ggml_tensor *ple_state_convolution(ggml_context *c, ggml_tensor *normed, ggml_tensor *state,
                                   ggml_tensor *back, ggml_tensor *taps, ggml_tensor *gated,
                                   ggml_tensor *residual, int ngram, int slots, ggml_tensor *tree) {
    ggml_tensor *inputs[]{normed, state, back, taps, gated, residual, tree};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2], 1,
                               inputs, tree ? 7 : 6, require_cuda, 1, nullptr);
    out->op_params[6] = ngram;
    out->op_params[7] = slots;
    qwenedge_cuda_attach(out, [](ggml_tensor *dst, cudaStream_t stream, void *) {
        const int channels = int(dst->ne[0] * dst->ne[1]), tokens = int(dst->ne[2]);
        auto *st = dst->src[1];
        auto run_state = [&]<typename TapT>() {
            ple_state_conv4<TapT><<<(channels + 127) / 128, 128, 0, stream>>>(
                static_cast<const float *>(dst->src[0]->data),
                static_cast<float *>(st->data), int(st->nb[1] / sizeof(float)),
                static_cast<const int *>(dst->src[2]->data),
                static_cast<const TapT *>(dst->src[3]->data),
                static_cast<const float *>(dst->src[4]->data),
                static_cast<const float *>(dst->src[5]->data),
                static_cast<float *>(dst->data), channels, tokens, dst->op_params[6], dst->op_params[7],
                dst->src[6] ? static_cast<const DFlashTreeRow *>(dst->src[6]->data) : nullptr);
        };
        if (dst->src[3]->type == GGML_TYPE_F32) run_state.template operator()<float>();
        else if (dst->src[3]->type == GGML_TYPE_BF16) run_state.template operator()<__nv_bfloat16>();
        else run_state.template operator()<__half>();
    }, nullptr);
    ggml_set_name(out, "ple_state_conv4");
    return out;
}
ggml_tensor *unpack_ple_rows(ggml_context *c, ggml_tensor *rows) {
    ggml_tensor *inputs[]{rows};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, rows->ne[0], rows->ne[1], 1, 1, inputs, 1,
        [](ggml_tensor *, int, int, void *) { GGML_ABORT("Packed PLE rows require CUDA"); }, 1, nullptr);
    qwenedge_cuda_attach(out, [](ggml_tensor *dst, cudaStream_t stream, void *) {
        if (dst->src[0]->type == GGML_TYPE_Q8_0) {
            const int total_blocks = int(ggml_nelements(dst) / 32);
            const int threads = total_blocks * 8;
            unpack_q8_0_rows<<<(threads + 255) / 256, 256, 0, stream>>>(
                static_cast<const block_q8_0 *>(dst->src[0]->data), static_cast<float *>(dst->data), total_blocks);
        } else {
            const int pairs = int(ggml_nelements(dst) / 2);
            unpack_iq4_rows<<<(pairs + 127)/128,128,0,stream>>>(
                static_cast<const block_iq4_nl *>(dst->src[0]->data), static_cast<float *>(dst->data), pairs);
        }
    }, nullptr);
    return out;
}
ggml_tensor *ple_convolution(ggml_context *c, ggml_tensor *history, ggml_tensor *taps,
                             ggml_tensor *gated, ggml_tensor *residual) {
    ggml_tensor *inputs[]{history,taps,gated,residual};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2], 1,
                               inputs,4,require_cuda,1,nullptr);
    qwenedge_cuda_attach(out, [](ggml_tensor *dst, cudaStream_t stream, void *) {
        const int channels = int(dst->ne[0]*dst->ne[1]), tokens = int(dst->ne[2]);
        const int stride = int(dst->src[0]->ne[0]);
        auto run_conv = [&]<typename TapT>() {
            ple_conv_four<TapT><<<dim3((channels+127)/128,tokens),128,0,stream>>>(
                static_cast<const float *>(dst->src[0]->data), static_cast<const TapT *>(dst->src[1]->data),
                static_cast<const float *>(dst->src[2]->data), static_cast<const float *>(dst->src[3]->data),
                static_cast<float *>(dst->data),channels,stride,(stride-tokens)/3);
        };
        if (dst->src[1]->type == GGML_TYPE_F32) run_conv.template operator()<float>();
        else if (dst->src[1]->type == GGML_TYPE_BF16) run_conv.template operator()<__nv_bfloat16>();
        else run_conv.template operator()<__half>();
    }, nullptr);
    return out;
}
ggml_tensor *ple_prefill_convolution(ggml_context *c, ggml_tensor *normed, ggml_tensor *state,
                                     ggml_tensor *snapshot, ggml_tensor *taps, ggml_tensor *gated,
                                     ggml_tensor *residual, int ngram, int slots) {
    ggml_tensor *inputs[]{normed, state, snapshot, taps, gated, residual};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2], 1,
                               inputs, 6, require_cuda, 1, nullptr);
    out->op_params[6] = ngram;
    out->op_params[7] = slots;
    qwenedge_cuda_attach(out, [](ggml_tensor *dst, cudaStream_t stream, void *) {
        const int channels = int(dst->ne[0] * dst->ne[1]), tokens = int(dst->ne[2]);
        const int ngram = dst->op_params[6], slots = dst->op_params[7], h = 3 * ngram;
        auto *st = dst->src[1];
        const int slot_stride = int(st->nb[1] / sizeof(float));
        const int ch4 = channels >> 2;
        auto run_pf = [&]<typename TapT>() {
            ple_prefill_conv4_v4<TapT><<<dim3((ch4 + 127) / 128, tokens), 128, 0, stream>>>(
                static_cast<const float *>(dst->src[0]->data),
                static_cast<const float *>(st->data), slot_stride,
                static_cast<const int *>(dst->src[2]->data),
                static_cast<const TapT *>(dst->src[3]->data),
                static_cast<const float *>(dst->src[4]->data),
                static_cast<const float *>(dst->src[5]->data),
                static_cast<float *>(dst->data), channels, tokens, ngram);
        };
        if (dst->src[3]->type == GGML_TYPE_F32) run_pf.template operator()<float>();
        else if (dst->src[3]->type == GGML_TYPE_BF16) run_pf.template operator()<__nv_bfloat16>();
        else run_pf.template operator()<__half>();
        ple_prefill_save_state<<<dim3((channels + 127) / 128, h, slots), 128, 0, stream>>>(
            static_cast<const float *>(dst->src[0]->data),
            static_cast<float *>(st->data), slot_stride, channels, tokens, h, slots);
    }, nullptr);
    ggml_set_name(out, "ple_prefill_conv4");
    return out;
}
bool supports_round_q8_product(const ggml_tensor *weight) {
    return ggml_is_matrix(weight) && ggml_is_contiguous(weight) &&
           weight->buffer && !ggml_backend_buffer_is_host(weight->buffer) &&
           ((weight->type == GGML_TYPE_Q6_K && weight->ne[0] % 512 == 0) ||
            (weight->type == GGML_TYPE_Q8_0 && weight->ne[0] % 32 == 0));
}
ggml_tensor *round_q8_product(ggml_context *c, ggml_tensor *weight, ggml_tensor *q8) {
    ggml_tensor *inputs[]{weight, q8};
    auto *product =
        ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q8->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_attach_q8_product(product);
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
    qwenedge_cuda_attach(node, launch_features, nullptr);
    ggml_set_name(node, "dflash_features");
    return node;
}
ggml_tensor *round_live(ggml_context *c, ggml_tensor *confidence, float threshold) {
    ggml_tensor *inputs[]{confidence};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, inputs, 1, require_cuda, 1, nullptr);
    std::memcpy(node->op_params + 6, &threshold, sizeof(threshold));
    qwenedge_cuda_attach(node, launch_prefix, nullptr);
    ggml_set_name(node, "draft_live_rows");
    return node;
}
ggml_tensor *round_live_adaptive(ggml_context *c, ggml_tensor *confidence, ggml_tensor *rule_params, bool dflash2) {
    ggml_tensor *inputs[]{confidence, rule_params};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 2, 1, 1, 1, inputs, 2, require_cuda, 1, nullptr);
    node->op_params[6] = dflash2 ? 1 : 0;
    qwenedge_cuda_attach(node, launch_prefix_adaptive, nullptr);
    ggml_set_name(node, "draft_live_rows_adaptive");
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
    qwenedge_cuda_attach(node, launch, nullptr);
    return node;
}
} // namespace qwenedge::native
