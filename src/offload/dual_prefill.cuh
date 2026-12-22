#include <cuda_bf16.h>
#pragma once
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include "vecdotq.cuh"
#include "expert_cache.cuh"

namespace qwenedge::native {

struct MatrixView {
    const char *bytes;
    ggml_type type;
    int cols, rows;
    size_t row_bytes, expert_bytes;
};

struct DualTile {
    int expert;
    int offset;
    int count;
};

struct SeedCopy {
    int src_expert;
    int ring_rank;
    int victim_expert;
    int dst_slot;
    int votes;
};

struct DmaSpan {
    int first_expert;
    int first_rank;
    int count;
};

// The staged ring may span several VRAM regions: a dedicated buffer and cache slots lent by
// other layers for the duration of a prefill. Ring rank r lives in the segment s with
// start[s] <= r < start[s + 1], at base[s] + (r - start[s]) * expert_bytes.
constexpr int kRingMaxSegs = 8;
struct RingSegs {
    const char *base[kRingMaxSegs];
    int start[kRingMaxSegs + 1];
    int count;
};

inline RingSegs single_ring_segment(const char *base, int experts = INT_MAX) {
    RingSegs r{};
    if (base) {
        r.base[0] = base;
        r.start[1] = experts;
        r.count = 1;
    }
    return r;
}

constexpr int kDualTileTokens  = 32;
// A 64-token tile avoids reserving a third accumulator bank for experts
// receiving about 64 tokens (2048 rows * top-8 / 256 experts). Validated
// against 32/96-token tiles on SM120; the quantized dot products are unchanged.
constexpr int kDualSuperChunks = 2;
constexpr int kDualSuperTokens = kDualTileTokens * kDualSuperChunks;
constexpr int kDualRowTile     = 32;
constexpr int kDualSramStride  = 68; // 64 int32s + 4 pad => 272B/row (16B-aligned, bank-conflict-free)

enum class DualQuantKind : int {
    Unsupported = 0,
    Iq3Xxs      = 1,
    Iq3S        = 2,
    Iq4Xs       = 3,
    Q4K         = 4,
    Q5K         = 5,
    Q5_1        = 6,
    Q8_0        = 7,
};

inline DualQuantKind classify_dual_quant(ggml_type type) {
    switch (type) {
    case GGML_TYPE_IQ3_XXS: return DualQuantKind::Iq3Xxs;
    case GGML_TYPE_IQ3_S:   return DualQuantKind::Iq3S;
    case GGML_TYPE_IQ4_XS:  return DualQuantKind::Iq4Xs;
    case GGML_TYPE_Q4_K:    return DualQuantKind::Q4K;
    case GGML_TYPE_Q5_K:    return DualQuantKind::Q5K;
    case GGML_TYPE_Q5_1:    return DualQuantKind::Q5_1;
    case GGML_TYPE_Q8_0:    return DualQuantKind::Q8_0;
    default:                return DualQuantKind::Unsupported;
    }
}

// Single-block (256 or 512 thread) histogram + prefix sum + flat tile map builder.
// Zero host synchronization: pads unused tail entries in `tiles[0..max_tiles-1]` with count=0.
__global__ void build_dual_buckets(const int *__restrict__ ids, int total_jobs, int max_tiles,
                                   int total_experts, int *__restrict__ cursors, DualTile *__restrict__ tiles,
                                   int tile_tokens = kDualSuperTokens) {
    __shared__ int counts[512];
    __shared__ int job_prefix[512];
    __shared__ int tile_prefix[512];

    const int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();

    for (int j = tid; j < total_jobs; j += total_experts) {
        const int e = ids[j];
        if (unsigned(e) < unsigned(total_experts)) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    const int c = counts[tid];
    const int nt = (c + tile_tokens - 1) / tile_tokens;
    job_prefix[tid] = c;
    tile_prefix[tid] = nt;
    __syncthreads();

    for (int step = 1; step < total_experts; step <<= 1) {
        const int add_j = tid >= step ? job_prefix[tid - step] : 0;
        const int add_t = tid >= step ? tile_prefix[tid - step] : 0;
        __syncthreads();
        job_prefix[tid] += add_j;
        tile_prefix[tid] += add_t;
        __syncthreads();
    }

    const int job_start  = job_prefix[tid] - c;
    const int tile_start = tile_prefix[tid] - nt;
    const int total_tiles = tile_prefix[total_experts - 1];
    cursors[tid] = job_start;

    for (int t = 0; t < nt; ++t) {
        const int off = t * tile_tokens;
        if (tile_start + t < max_tiles) {
            tiles[tile_start + t] = {tid, job_start + off, min(tile_tokens, c - off)};
        }
    }
    for (int t = total_tiles + tid; t < max_tiles; t += total_experts) {
        tiles[t] = {0, 0, 0};
    }
}


// Multi-CTA histogram + single-CTA prefix/tile builder (10x faster than 1-CTA build_dual_buckets!)
__global__ void dual_bucket_hist_kernel(const int *__restrict__ ids, int total_jobs,
                                        int total_experts, int *__restrict__ global_counts) {
    __shared__ int s_cnt[512];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < total_experts; i += int(blockDim.x)) s_cnt[i] = 0;
    __syncthreads();

    const int stride = int(gridDim.x) * int(blockDim.x);
    for (int j = int(blockIdx.x) * int(blockDim.x) + tid; j < total_jobs; j += stride) {
        const int e = __ldg(ids + j);
        if (unsigned(e) < unsigned(total_experts)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();
    for (int i = tid; i < total_experts; i += int(blockDim.x)) {
        const int v = s_cnt[i];
        if (v) atomicAdd(&global_counts[i], v);
    }
}

__global__ void dual_bucket_finish_kernel(int *__restrict__ global_counts, int max_tiles,
                                          int total_experts, int *__restrict__ cursors,
                                          DualTile *__restrict__ tiles,
                                          int tile_tokens = kDualSuperTokens) {
    __shared__ int job_prefix[512];
    __shared__ int tile_prefix[512];

    const int tid = int(threadIdx.x);
    const int c = global_counts[tid];
    global_counts[tid] = 0; // self-reset for next call (zero cudaMemsetAsync!)
    const int nt = (c + tile_tokens - 1) / tile_tokens;
    job_prefix[tid] = c;
    tile_prefix[tid] = nt;
    __syncthreads();

    for (int step = 1; step < total_experts; step <<= 1) {
        const int add_j = tid >= step ? job_prefix[tid - step] : 0;
        const int add_t = tid >= step ? tile_prefix[tid - step] : 0;
        __syncthreads();
        job_prefix[tid] += add_j;
        tile_prefix[tid] += add_t;
        __syncthreads();
    }

    const int job_start   = job_prefix[tid] - c;
    const int tile_start  = tile_prefix[tid] - nt;
    const int total_tiles = tile_prefix[total_experts - 1];
    cursors[tid] = job_start;

    for (int t = 0; t < nt; ++t) {
        const int off = t * tile_tokens;
        if (tile_start + t < max_tiles) {
            tiles[tile_start + t] = {tid, job_start + off, min(tile_tokens, c - off)};
        }
    }
    for (int t = total_tiles + tid; t < max_tiles; t += total_experts) {
        tiles[t] = {0, 0, 0};
    }
}

__global__ void scatter_dual_jobs(const int *__restrict__ ids, int total_jobs, int total_experts,
                                  int *__restrict__ cursors, int *__restrict__ sorted_jobs) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total_jobs) return;
    const int e = ids[j];
    if (unsigned(e) < unsigned(total_experts)) {
        const int pos = atomicAdd(&cursors[e], 1);
        sorted_jobs[pos] = j;
    }
}

__host__ __device__ constexpr bool dual_is_half_sb(DualQuantKind k) {
    return k == DualQuantKind::Q5_1 || k == DualQuantKind::Q8_0;
}

__host__ __device__ constexpr bool dual_is_split_q4k(DualQuantKind k) {
    return k == DualQuantKind::Q4K;
}

__host__ __device__ constexpr int dual_act_stages(DualQuantKind k) {
    return (k == DualQuantKind::Q4K || k == DualQuantKind::Q5_1) ? 2 : 1;
}

// Words per staged raw weight row (multiple of 4 words = 16 B for cp.async).
// Q4K splits 144B superblock into two 128-elem halves (80B hdr+qs0, 64B qs1) -> 24 words (96B).
// Q5_1/Q8_0 stage 4 blocks (128 K-elems) per step -> 24 / 36 words.
// Other K/IQ quants stage 1 full 256-elem superblock per step.
__host__ __device__ constexpr int dual_raw_words(DualQuantKind k) {
    return k == DualQuantKind::Q5K    ? 48   // 176 B -> 44 words, rounded to 16B
         : k == DualQuantKind::Q8_0   ? 36   // 4 * 34 B = 136 B + skew, rounded to 16B
         : k == DualQuantKind::Iq4Xs  ? 36   // 136 B + skew, rounded to 16B
         : k == DualQuantKind::Iq3S   ? 36   // 110 B + skew + 16B bank-conflict pad (avoid 32-word bank-0 alias)
         : k == DualQuantKind::Iq3Xxs ? 36   //  98 B + up to 15B skew (8x16B cp.async) + bank-conflict pad
         : k == DualQuantKind::Q4K    ? 24   // split half: max 80 B -> 20 words + skew, rounded to 16B
                                      : 24;  // Q5_1: 4 * 24 B = 96 B (16B aligned) -> 24 words
}

__host__ __device__ constexpr bool dual_need_sum(DualQuantKind k) {
    return k == DualQuantKind::Q4K || k == DualQuantKind::Q5K || k == DualQuantKind::Q5_1;
}

__host__ __device__ constexpr int dual_grid_len(DualQuantKind k) {
    return k == DualQuantKind::Iq3S ? 512 : k == DualQuantKind::Iq3Xxs ? 256 : 1;
}

constexpr int kDualV3Rows       = 128;  // 8 warps x 16 weight rows/warp (64 Gate+Up feats or 128 Down outs)
constexpr int kDualV3HalfStride = 36;   // 32 int32s (128 K elems) + 4 pad (16B aligned)
constexpr int kDualMagicBiasInt = 0x4B400000;
constexpr float kDualMagicBiasF = 12582912.0f;

template <DualQuantKind Kind>
struct DualMmaSmem {
    union {
        struct {
            alignas(16) uint32_t raw_blk[2][kDualV3Rows][dual_raw_words(Kind)];
            alignas(16) int      y_qs[dual_act_stages(Kind)][kDualSuperTokens][kDualV3HalfStride];
            alignas(16) uint4    q4k_hdr[dual_is_split_q4k(Kind) ? kDualV3Rows : 1];
            __half2 y_ds[dual_act_stages(Kind)][kDualSuperTokens][4];
            unsigned grid[dual_grid_len(Kind)];
        } compute;
        struct {
            // Interleaved Gate/Up computes SwiGLU in registers -> only 1 float buffer needed!
            alignas(16) float mid[kDualSuperTokens][65];
        } epilogue_gu;
        struct {
            alignas(16) float out[kDualSuperTokens][129];
        } epilogue_dn;
    };
    int jobs[kDualSuperTokens];
    int tokens[kDualSuperTokens];
};

__device__ __forceinline__ unsigned dual_signed_iq_word(unsigned magnitudes, unsigned nibble) {
    const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
    return (magnitudes ^ (bits * 255u)) + bits;
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_init_quant_table(DualMmaSmem<Kind> &s, int tid) {
    if constexpr (Kind == DualQuantKind::Iq3Xxs) {
        s.compute.grid[tid] = (iq3xxs_grid[tid] >> 1) & 0x7f7f7f7fu;
    } else if constexpr (Kind == DualQuantKind::Iq3S) {
        s.compute.grid[tid]       = iq3s_grid[tid];
        s.compute.grid[tid + 256] = iq3s_grid[tid + 256];
    }
}

template <DualQuantKind Kind>
__device__ __forceinline__ constexpr size_t dual_step_bytes() {
    if constexpr (Kind == DualQuantKind::Iq3Xxs) return sizeof(block_iq3_xxs);
    if constexpr (Kind == DualQuantKind::Iq3S)   return sizeof(block_iq3_s);
    if constexpr (Kind == DualQuantKind::Iq4Xs)  return sizeof(block_iq4_xs);
    if constexpr (Kind == DualQuantKind::Q5K)    return sizeof(block_q5_K);
    if constexpr (Kind == DualQuantKind::Q5_1)   return 4 * sizeof(block_q5_1);
    if constexpr (Kind == DualQuantKind::Q8_0)   return 4 * sizeof(block_q8_0);
    return sizeof(block_q4_K);
}

// Compute source pointer for local weight row r in [0..127].
// When InterleaveGU is true: row r maps to feature (r >> 4)*8 + (r & 7), matrix = (r & 8) ? up : gate.
// Thus within each warp's m16 tile, rows 0..7 are Gate[f0..f7] and rows 8..15 are Up[f0..f7]!
template <bool InterleaveGU>
__device__ __forceinline__ const char *dual_v3_row_base(
        const char *base0, const char *base1, size_t row_bytes, int row_base, int total_rows, int r, bool &valid) {
    if constexpr (InterleaveGU) {
        const int feat = row_base + ((r >> 4) << 3) + (r & 7);
        valid = (feat < total_rows);
        const char *b = (r & 8) ? base1 : base0;
        return b + size_t(feat) * row_bytes;
    } else {
        const int row = row_base + r;
        valid = (row < total_rows);
        return base0 + size_t(row) * row_bytes;
    }
}

// Prefetch 128 weight rows for K-step `kstep` (or half-step `khalf` for split Q4K) via cp.async.
// Does NOT commit cp.async group so caller can fuse act + weight cp.async into one group!
template <DualQuantKind Kind, bool InterleaveGU>
__device__ __forceinline__ void dual_prefetch_v3_raw_nocommit(
        DualMmaSmem<Kind> &s, int stage,
        const char *base0, const char *base1, size_t row_bytes,
        int row_base, int total_rows, int kidx, int valid_subs, int tid) {
    const int sub_lane = tid & 15;
    const int row_grp  = tid >> 4; // 0..15 (16 rows per iter x 8 iters = 128 rows across 256 threads)

    if constexpr (Kind == DualQuantKind::Q4K) {
        // Split 144B block_q4_K: half 0 copies 80B (5 x uint4 -> 640 total = 3 iters);
        // half 1 copies 64B (4 x uint4 -> 512 total = 2 iters). Zero idle lanes!
        const int sb = kidx >> 1;
        const int half = kidx & 1;
        const size_t blk_off = size_t(sb) * sizeof(block_q4_K) + (half ? 80u : 0u);
        if (half) {
            // 128 rows x 4 uint4 = 512 uint4 -> 2 full 256-thread passes!
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx >> 2;
                const int v = idx & 3;
                bool valid;
                const char *rptr = dual_v3_row_base<InterleaveGU>(base0, base1, row_bytes, row_base, total_rows, r, valid);
                if (valid) {
                    const auto *src16 = reinterpret_cast<const uint4 *>(rptr + blk_off) + v;
                    auto *dst16 = reinterpret_cast<uint4 *>(s.compute.raw_blk[stage][r]) + v;
#if __CUDA_ARCH__ >= 800
                    const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src16) : "memory");
#else
                    *dst16 = *src16;
#endif
                }
            }
        } else {
            // 128 rows x 5 uint4 = 640 uint4 -> 3 passes (256, 256, 128)!
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int idx = iter * 256 + tid;
                if (idx < 640) {
                    const int r = idx / 5;
                    const int v = idx - r * 5;
                    bool valid;
                    const char *rptr = dual_v3_row_base<InterleaveGU>(base0, base1, row_bytes, row_base, total_rows, r, valid);
                    if (valid) {
                        const auto *src16 = reinterpret_cast<const uint4 *>(rptr + blk_off) + v;
                        auto *dst16 = reinterpret_cast<uint4 *>(s.compute.raw_blk[stage][r]) + v;
#if __CUDA_ARCH__ >= 800
                        const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src16) : "memory");
#else
                        *dst16 = *src16;
#endif
                    }
                }
            }
        }
        return;
    }
    if constexpr (Kind == DualQuantKind::Q5_1) {
        // 4 x 24B = 96B = 6 uint4 per row (16B aligned when row_bytes % 16 == 0 and valid_subs == 4) -> 768 uint4 = 3 full 256-thread passes!
        if (valid_subs == 4 && (row_bytes & 15u) == 0 && (reinterpret_cast<uintptr_t>(base0) & 15u) == 0 &&
            (!InterleaveGU || (reinterpret_cast<uintptr_t>(base1) & 15u) == 0)) {
            const size_t blk_off = size_t(kidx) * (4 * sizeof(block_q5_1));
            #pragma unroll
            for (int iter = 0; iter < 3; ++iter) {
                const int idx = iter * 256 + tid;
                const int r = idx / 6;
                const int v = idx - r * 6;
                bool valid;
                const char *rptr = dual_v3_row_base<InterleaveGU>(base0, base1, row_bytes, row_base, total_rows, r, valid);
                if (valid) {
                    const auto *src16 = reinterpret_cast<const uint4 *>(rptr + blk_off) + v;
                    auto *dst16 = reinterpret_cast<uint4 *>(s.compute.raw_blk[stage][r]) + v;
#if __CUDA_ARCH__ >= 800
                    const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src16) : "memory");
#else
                    *dst16 = *src16;
#endif
                }
            }
            return;
        }
    }

    constexpr size_t StepBytes = dual_step_bytes<Kind>();
    constexpr int MaxWords = int((StepBytes + 6) / 4);
    const size_t load_bytes = (Kind == DualQuantKind::Q5_1) ? size_t(valid_subs) * sizeof(block_q5_1)
                            : (Kind == DualQuantKind::Q8_0) ? size_t(valid_subs) * sizeof(block_q8_0)
                                                            : StepBytes;
    #pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int r = iter * 16 + row_grp;
        bool valid;
        const char *rptr = dual_v3_row_base<InterleaveGU>(base0, base1, row_bytes, row_base, total_rows, r, valid);
        if (!valid) continue;
        const char *src_ptr = rptr + size_t(kidx) * StepBytes;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(src_ptr);
        if constexpr (Kind == DualQuantKind::Q5K || Kind == DualQuantKind::Q5_1) {
            if ((addr & 15u) == 0 && (load_bytes & 15u) == 0) {
                const int vecs = int(load_bytes >> 4);
                const auto *src16 = reinterpret_cast<const uint4 *>(src_ptr);
                auto *dst16 = reinterpret_cast<uint4 *>(s.compute.raw_blk[stage][r]);
                if (sub_lane < vecs) {
#if __CUDA_ARCH__ >= 800
                    const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16 + sub_lane));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src16 + sub_lane) : "memory");
#else
                    dst16[sub_lane] = src16[sub_lane];
#endif
                }
                continue;
            }
        } else if constexpr (Kind == DualQuantKind::Q8_0) {
            // 4 x 34B = 136B (8B aligned whenever K%128==0) + 0/8B skew <= 144B == 9 x 16B (single pass, zero loop!).
            if ((addr & 7u) == 0 && (load_bytes & 7u) == 0) {
                const unsigned skew = unsigned(addr & 15u);
                const int vecs = int((load_bytes + skew + 15u) >> 4);
                const auto *src16 = reinterpret_cast<const uint4 *>(addr & ~uintptr_t(15));
                auto *dst16 = reinterpret_cast<uint4 *>(s.compute.raw_blk[stage][r]);
                if (sub_lane < vecs) {
#if __CUDA_ARCH__ >= 800
                    const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16 + sub_lane));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src16 + sub_lane) : "memory");
#else
                    dst16[sub_lane] = src16[sub_lane];
#endif
                }
                continue;
            }
        } else if constexpr (Kind == DualQuantKind::Iq3Xxs || Kind == DualQuantKind::Iq3S || Kind == DualQuantKind::Iq4Xs) {
            // Align down to 16B boundary: 98B/110B + <=15B skew <= 125B (8x16B), 136B (8B aligned) + 0/8B skew <= 144B (9x16B).
            const unsigned skew = unsigned(addr & 15u);
            const int vecs = int((load_bytes + skew + 15u) >> 4);
            const auto *src16 = reinterpret_cast<const uint4 *>(addr & ~uintptr_t(15));
            auto *dst16 = reinterpret_cast<uint4 *>(s.compute.raw_blk[stage][r]);
            if (sub_lane < vecs) {
#if __CUDA_ARCH__ >= 800
                const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16 + sub_lane));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_smem), "l"(src16 + sub_lane) : "memory");
#else
                dst16[sub_lane] = src16[sub_lane];
#endif
            }
            continue;
        }
        const unsigned skew = unsigned(addr & 3u);
        const int words = int((load_bytes + skew + 3u) >> 2);
        const auto *aligned_src = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
        #pragma unroll
        for (int w = sub_lane; w < MaxWords; w += 16) {
            if (w < words) {
#if __CUDA_ARCH__ >= 800
                const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(&s.compute.raw_blk[stage][r][w]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst_smem), "l"(aligned_src + w) : "memory");
#else
                s.compute.raw_blk[stage][r][w] = aligned_src[w];
#endif
            }
        }
    }
}

// Load 4 Q8_1 blocks (128 K-elems) for all tile_cnt tokens into y_qs[astage], y_ds[astage].
// 256 threads == 64 tokens * 4 sub-blocks -> 1 sub-block per thread (single pass, zero loop!).
template <bool BroadcastToken, bool NeedSum, DualQuantKind Kind>
__device__ __forceinline__ void dual_load_act_v3_half(
        DualMmaSmem<Kind> &s, int astage, const block_q8_1 *input_q8,
        int tile_cnt, int k_blocks_q8, int kb_base, int tid) {
    const int tok = tid >> 2;
    const int sub = tid & 3;
    if (tok >= tile_cnt) return;
    const int src_row = BroadcastToken ? s.tokens[tok] : s.jobs[tok];
    auto *dst = reinterpret_cast<int4 *>(&s.compute.y_qs[astage][tok][sub * 8]);
    const int kb = kb_base + sub;
    if (src_row >= 0 && kb < k_blocks_q8) {
        const block_q8_1 &b = input_q8[size_t(src_row) * k_blocks_q8 + kb];
        s.compute.y_ds[astage][tok][sub] = __ldg(&b.ds);
        const int *q8 = reinterpret_cast<const int *>(b.qs);
        dst[0] = make_int4(__ldg(q8 + 0), __ldg(q8 + 1), __ldg(q8 + 2), __ldg(q8 + 3));
        dst[1] = make_int4(__ldg(q8 + 4), __ldg(q8 + 5), __ldg(q8 + 6), __ldg(q8 + 7));
    } else {
        s.compute.y_ds[astage][tok][sub] = __float2half2_rn(0.f);
        dst[0] = dst[1] = make_int4(0, 0, 0, 0);
    }
}

// Asynchronous cp.async activation staging fused into the weight cp.async group (ActStages == 2).
template <bool BroadcastToken, bool NeedSum, DualQuantKind Kind>
__device__ __forceinline__ void dual_prefetch_act_v3_nocommit(
        DualMmaSmem<Kind> &s, int astage, const block_q8_1 *input_q8,
        int tile_cnt, int k_blocks_q8, int kb_base, int tid) {
#if __CUDA_ARCH__ >= 800
    const int tok = tid >> 2;
    const int sub = tid & 3;
    if (tok >= tile_cnt) return;
    const int src_row = BroadcastToken ? s.tokens[tok] : s.jobs[tok];
    const int kb = kb_base + sub;
    if (src_row >= 0 && kb < k_blocks_q8) {
        const block_q8_1 &b = input_q8[size_t(src_row) * k_blocks_q8 + kb];
        const unsigned ds_smem = static_cast<unsigned>(__cvta_generic_to_shared(&s.compute.y_ds[astage][tok][sub]));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ds_smem), "l"(&b.ds) : "memory");
        const int *q8 = reinterpret_cast<const int *>(b.qs);
        int *qs_dst = &s.compute.y_qs[astage][tok][sub * 8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const unsigned q_smem = static_cast<unsigned>(__cvta_generic_to_shared(qs_dst + w));
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(q_smem), "l"(q8 + w) : "memory");
        }
    } else {
        s.compute.y_ds[astage][tok][sub] = __float2half2_rn(0.f);
        auto *dst = reinterpret_cast<int4 *>(&s.compute.y_qs[astage][tok][sub * 8]);
        dst[0] = dst[1] = make_int4(0, 0, 0, 0);
    }
#else
    dual_load_act_v3_half<BroadcastToken, NeedSum>(s, astage, input_q8, tile_cnt, k_blocks_q8, kb_base, tid);
#endif
}

template <DualQuantKind Kind>
__device__ __forceinline__ float2 dual_load_sb_dm(
        const DualMmaSmem<Kind> &s, int wstage, int r_local, const char *blk_ptr, int half_flag, bool valid) {
    if (!valid) return make_float2(0.f, 0.f);
    if constexpr (Kind == DualQuantKind::Q4K) {
        const uint8_t *hdr = half_flag
            ? reinterpret_cast<const uint8_t *>(&s.compute.q4k_hdr[r_local])
            : reinterpret_cast<const uint8_t *>(s.compute.raw_blk[wstage][r_local]);
        return __half22float2(*reinterpret_cast<const __half2 *>(hdr));
    } else if constexpr (Kind == DualQuantKind::Q5K) {
        return __half22float2(reinterpret_cast<const block_q5_K *>(blk_ptr)->dm);
    } else if constexpr (Kind == DualQuantKind::Iq4Xs) {
        return make_float2(__half2float(reinterpret_cast<const block_iq4_xs *>(blk_ptr)->d), 0.f);
    } else if constexpr (Kind == DualQuantKind::Iq3Xxs) {
        return make_float2(__half2float(reinterpret_cast<const block_iq3_xxs *>(blk_ptr)->d) * 0.5f, 0.f);
    } else if constexpr (Kind == DualQuantKind::Iq3S) {
        return make_float2(__half2float(reinterpret_cast<const block_iq3_s *>(blk_ptr)->d), 0.f);
    } else {
        return make_float2(0.f, 0.f);
    }
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_decode_v3_row(
        const DualMmaSmem<Kind> &s, int wstage, int r_local, const char *blk_ptr,
        const float2 dm, int sub, int half_flag, int c, bool valid,
        int &a_lo, int &a_hi, float &w_scale, float &w_min) {
    if (!valid) {
        a_lo = 0; a_hi = 0; w_scale = 0.f; w_min = 0.f;
        return;
    }
    if constexpr (Kind == DualQuantKind::Q4K) {
        // Header is at raw_blk[wstage][r_local] on half 0, or cached in q4k_hdr[r_local] on half 1.
        const uint8_t *hdr = half_flag
            ? reinterpret_cast<const uint8_t *>(&s.compute.q4k_hdr[r_local])
            : reinterpret_cast<const uint8_t *>(s.compute.raw_blk[wstage][r_local]);
        const uint8_t *qs_half = reinterpret_cast<const uint8_t *>(s.compute.raw_blk[wstage][r_local]) + (half_flag ? 0 : 16);
        const uint8_t *scales = hdr + 4;
        int sc, m;
        if (sub < 4) {
            sc = scales[sub] & 63;
            m  = scales[sub + 4] & 63;
        } else {
            sc = (scales[sub + 4] & 0xF) | ((scales[sub - 4] >> 6) << 4);
            m  = (scales[sub + 4] >> 4)  | ((scales[sub]     >> 6) << 4);
        }
        w_scale = dm.x * float(sc);
        w_min   = dm.y * float(m);
        const int local_sub = sub & 3;
        const int chunk  = local_sub >> 1; // 0 or 1 within this 64B half
        const int hi_nib = (local_sub & 1) * 4;
        a_lo = (get_int_b4(qs_half, chunk * 8 + c)     >> hi_nib) & 0x0F0F0F0F;
        a_hi = (get_int_b4(qs_half, chunk * 8 + c + 4) >> hi_nib) & 0x0F0F0F0F;
    } else if constexpr (Kind == DualQuantKind::Q5K) {
        const auto &b = *reinterpret_cast<const block_q5_K *>(blk_ptr);
        int sc, m;
        if (sub < 4) {
            sc = b.scales[sub] & 63;
            m  = b.scales[sub + 4] & 63;
        } else {
            sc = (b.scales[sub + 4] & 0xF) | ((b.scales[sub - 4] >> 6) << 4);
            m  = (b.scales[sub + 4] >> 4)  | ((b.scales[sub]     >> 6) << 4);
        }
        w_scale = dm.x * float(sc);
        w_min   = dm.y * float(m);
        const int chunk  = sub >> 1;
        const int hi_nib = (sub & 1) * 4;
        a_lo = ((get_int_b4(b.qs, chunk * 8 + c)     >> hi_nib) & 0x0F0F0F0F) |
               (((get_int_b4(b.qh, c)     >> sub) & 0x01010101) << 4);
        a_hi = ((get_int_b4(b.qs, chunk * 8 + c + 4) >> hi_nib) & 0x0F0F0F0F) |
               (((get_int_b4(b.qh, c + 4) >> sub) & 0x01010101) << 4);
    } else if constexpr (Kind == DualQuantKind::Q5_1) {
        const auto &b = *(reinterpret_cast<const block_q5_1 *>(blk_ptr) + sub);
        const float2 bdm = __half22float2(b.dm);
        w_scale = bdm.x;
        w_min   = -bdm.y;
        const uint32_t qh = uint32_t(get_int_b4(b.qh, 0));
        const int qs4 = get_int_b4(b.qs, c);
        const uint32_t h_lo = (qh >> (4 * c)) & 0xFu;
        const uint32_t h_hi = (qh >> (16 + 4 * c)) & 0xFu;
        const int m_lo = int((h_lo * 0x02040810u) & 0x10101010u);
        const int m_hi = int((h_hi * 0x02040810u) & 0x10101010u);
        a_lo = (qs4 & 0x0F0F0F0F) | m_lo;
        a_hi = ((qs4 >> 4) & 0x0F0F0F0F) | m_hi;
    } else if constexpr (Kind == DualQuantKind::Q8_0) {
        const auto &b = *(reinterpret_cast<const block_q8_0 *>(blk_ptr) + sub);
        w_scale = __half2float(b.d);
        w_min   = 0.f;
        a_lo = get_int_b2(b.qs, c);
        a_hi = get_int_b2(b.qs, c + 4);
    } else if constexpr (Kind == DualQuantKind::Iq4Xs) {
        const auto &b = *reinterpret_cast<const block_iq4_xs *>(blk_ptr);
        const int ls = (((b.scales_l[sub >> 1] >> (4 * (sub & 1))) & 15) |
                        (((b.scales_h >> (2 * sub)) & 3) << 4)) - 32;
        w_scale = dm.x * float(ls);
        w_min   = 0.f;
        const int2 pair = get_int_from_table_16(get_int_b4(b.qs, 4 * sub + c), kvalues_iq4nl);
        a_lo = pair.x;
        a_hi = pair.y;
    } else if constexpr (Kind == DualQuantKind::Iq3Xxs) {
        const auto &b = *reinterpret_cast<const block_iq3_xxs *>(blk_ptr);
        const unsigned lo0  = unsigned(get_int_b2(b.qs, 2 * sub));
        const unsigned lo1  = unsigned(get_int_b2(b.qs, 2 * sub + 1));
        const unsigned meta = unsigned(get_int_b2(b.qs, 16 + sub));
        const int ls = int(meta >> 28);
        w_scale = dm.x * float(2 * ls + 1);
        w_min   = 0.f;
        const unsigned idx0 = (lo0 >> (8 * c)) & 255u;
        const unsigned sb0  = unpack_ksigns(meta >> (7 * (c >> 1))) & 255u;
        const unsigned nib0 = (sb0 >> (4 * (c & 1))) & 15u;
        a_lo = int(dual_signed_iq_word(s.compute.grid[idx0], nib0));
        const unsigned idx1 = (lo1 >> (8 * c)) & 255u;
        const unsigned sb1  = unpack_ksigns(meta >> (7 * ((c + 4) >> 1))) & 255u;
        const unsigned nib1 = (sb1 >> (4 * (c & 1))) & 15u;
        a_hi = int(dual_signed_iq_word(s.compute.grid[idx1], nib1));
    } else if constexpr (Kind == DualQuantKind::Iq3S) {
        const auto &b = *reinterpret_cast<const block_iq3_s *>(blk_ptr);
        const unsigned lo0   = unsigned(get_int_b2(b.qs, 2 * sub));
        const unsigned lo1   = unsigned(get_int_b2(b.qs, 2 * sub + 1));
        const unsigned high  = b.qh[sub];
        const unsigned signs = unsigned(get_int_b2(b.signs, sub));
        const int ls = 1 + 2 * ((b.scales[sub >> 1] >> (4 * (sub & 1))) & 15);
        w_scale = dm.x * float(ls);
        w_min   = 0.f;
        const unsigned code0 = ((lo0 >> (8 * c)) & 255u) | (((high >> c) & 1u) << 8);
        const unsigned code1 = ((lo1 >> (8 * c)) & 255u) | (((high >> (c + 4)) & 1u) << 8);
        a_lo = int(dual_signed_iq_word(s.compute.grid[code0], (signs >> (4 * c)) & 15u));
        a_hi = int(dual_signed_iq_word(s.compute.grid[code1], (signs >> (4 * (c + 4))) & 15u));
    }
}

// Compute 4 sub-blocks (128 K-elems) using 32-bit shared ldmatrix.m8n8.x4 + paired mma.sync.
template <DualQuantKind Kind>
__device__ __forceinline__ void dual_mma_v3_half(
        const DualMmaSmem<Kind> &s, int wstage, int astage,
        int r0_local, int r1_local,
        const char *blk0, const char *blk1,
        bool valid0, bool valid1,
        int sub_offset, int half_flag, int valid_subs, int tile_cnt, int n_pairs,
        float (&acc)[8][4]) {
    const int lane = threadIdx.x;
    const int c = lane & 3;
    constexpr bool NeedSum = dual_need_sum(Kind);
    const float2 dm0 = dual_load_sb_dm<Kind>(s, wstage, r0_local, blk0, half_flag, valid0);
    const float2 dm1 = dual_load_sb_dm<Kind>(s, wstage, r1_local, blk1, half_flag, valid1);

    #pragma unroll
    for (int hs = 0; hs < 4; ++hs) {
        if (hs >= valid_subs) break;
        const int sub = sub_offset + hs;
        int A[4];
        float sw0, m0, sw1, m1;
        dual_decode_v3_row<Kind>(s, wstage, r0_local, blk0, dm0, sub, half_flag, c, valid0, A[0], A[2], sw0, m0);
        dual_decode_v3_row<Kind>(s, wstage, r1_local, blk1, dm1, sub, half_flag, c, valid1, A[1], A[3], sw1, m1);

        const float bias0 = -kDualMagicBiasF * sw0;
        const float bias1 = -kDualMagicBiasF * sw1;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p >= n_pairs) break;
            const int n0 = p * 2;
            const int n1 = n0 + 1;
            const int tok_base0 = n0 * 8;
            const int tok_base1 = n1 * 8;
#if __CUDA_ARCH__ >= 800
            int B0, B1, B2, B3;
            {
                // lanes 0..7: tile n0 col0; 8..15: tile n0 col1; 16..23: tile n1 col0; 24..31: tile n1 col1
                const int b_row = tok_base0 + (lane & 7) + ((lane >> 4) * 8);
                const int b_col = hs * 8 + ((lane >> 3) & 1) * 4;
                const int *b_ptr = &s.compute.y_qs[astage][b_row < tile_cnt ? b_row : 0][b_col];
                const unsigned b_smem = static_cast<unsigned>(__cvta_generic_to_shared(b_ptr));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(B0), "=r"(B1), "=r"(B2), "=r"(B3) : "r"(b_smem));
            }
            int C0[4] = {kDualMagicBiasInt, kDualMagicBiasInt, kDualMagicBiasInt, kDualMagicBiasInt};
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(C0[0]), "+r"(C0[1]), "+r"(C0[2]), "+r"(C0[3])
                : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B0), "r"(B1));
            const bool has_n1 = (tok_base1 < tile_cnt);
            int C1[4] = {kDualMagicBiasInt, kDualMagicBiasInt, kDualMagicBiasInt, kDualMagicBiasInt};
            if (has_n1) {
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(C1[0]), "+r"(C1[1]), "+r"(C1[2]), "+r"(C1[3])
                    : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B2), "r"(B3));
            }
            {
                const int t0 = tok_base0 + 2 * c;
                const int t1 = t0 + 1;
                const float2 ds0 = __half22float2(s.compute.y_ds[astage][t0][hs]);
                const float2 ds1 = __half22float2(s.compute.y_ds[astage][t1][hs]);
                if constexpr (NeedSum) {
                    acc[n0][0] = fmaf(fmaf(__int_as_float(C0[0]), sw0, bias0), ds0.x, fmaf(-m0, ds0.y, acc[n0][0]));
                    acc[n0][1] = fmaf(fmaf(__int_as_float(C0[1]), sw0, bias0), ds1.x, fmaf(-m0, ds1.y, acc[n0][1]));
                    acc[n0][2] = fmaf(fmaf(__int_as_float(C0[2]), sw1, bias1), ds0.x, fmaf(-m1, ds0.y, acc[n0][2]));
                    acc[n0][3] = fmaf(fmaf(__int_as_float(C0[3]), sw1, bias1), ds1.x, fmaf(-m1, ds1.y, acc[n0][3]));
                } else {
                    acc[n0][0] = fmaf(fmaf(__int_as_float(C0[0]), sw0, bias0), ds0.x, acc[n0][0]);
                    acc[n0][1] = fmaf(fmaf(__int_as_float(C0[1]), sw0, bias0), ds1.x, acc[n0][1]);
                    acc[n0][2] = fmaf(fmaf(__int_as_float(C0[2]), sw1, bias1), ds0.x, acc[n0][2]);
                    acc[n0][3] = fmaf(fmaf(__int_as_float(C0[3]), sw1, bias1), ds1.x, acc[n0][3]);
                }
            }
            if (has_n1) {
                const int t0 = tok_base1 + 2 * c;
                const int t1 = t0 + 1;
                const float2 ds0 = __half22float2(s.compute.y_ds[astage][t0][hs]);
                const float2 ds1 = __half22float2(s.compute.y_ds[astage][t1][hs]);
                if constexpr (NeedSum) {
                    acc[n1][0] = fmaf(fmaf(__int_as_float(C1[0]), sw0, bias0), ds0.x, fmaf(-m0, ds0.y, acc[n1][0]));
                    acc[n1][1] = fmaf(fmaf(__int_as_float(C1[1]), sw0, bias0), ds1.x, fmaf(-m0, ds1.y, acc[n1][1]));
                    acc[n1][2] = fmaf(fmaf(__int_as_float(C1[2]), sw1, bias1), ds0.x, fmaf(-m1, ds0.y, acc[n1][2]));
                    acc[n1][3] = fmaf(fmaf(__int_as_float(C1[3]), sw1, bias1), ds1.x, fmaf(-m1, ds1.y, acc[n1][3]));
                } else {
                    acc[n1][0] = fmaf(fmaf(__int_as_float(C1[0]), sw0, bias0), ds0.x, acc[n1][0]);
                    acc[n1][1] = fmaf(fmaf(__int_as_float(C1[1]), sw0, bias0), ds1.x, acc[n1][1]);
                    acc[n1][2] = fmaf(fmaf(__int_as_float(C1[2]), sw1, bias1), ds0.x, acc[n1][2]);
                    acc[n1][3] = fmaf(fmaf(__int_as_float(C1[3]), sw1, bias1), ds1.x, acc[n1][3]);
                }
            }
#else
            for (int sub_n = 0; sub_n < 2; ++sub_n) {
                const int nn = n0 + sub_n;
                const int tb = nn * 8;
                if (tb >= tile_cnt) break;
                int C[4] = {0, 0, 0, 0};
                const int y0a = s.compute.y_qs[astage][tb + 2 * c + 0][hs * 8 + c];
                const int y0b = s.compute.y_qs[astage][tb + 2 * c + 0][hs * 8 + c + 4];
                const int y1a = s.compute.y_qs[astage][tb + 2 * c + 1][hs * 8 + c];
                const int y1b = s.compute.y_qs[astage][tb + 2 * c + 1][hs * 8 + c + 4];
                C[0] = __dp4a(A[2], y0b, __dp4a(A[0], y0a, 0));
                C[1] = __dp4a(A[2], y1b, __dp4a(A[0], y1a, 0));
                C[2] = __dp4a(A[3], y0b, __dp4a(A[1], y0a, 0));
                C[3] = __dp4a(A[3], y1b, __dp4a(A[1], y1a, 0));
                #pragma unroll
                for (int off = 1; off < 4; off <<= 1) {
                    C[0] += __shfl_xor_sync(0xffffffffu, C[0], off);
                    C[1] += __shfl_xor_sync(0xffffffffu, C[1], off);
                    C[2] += __shfl_xor_sync(0xffffffffu, C[2], off);
                    C[3] += __shfl_xor_sync(0xffffffffu, C[3], off);
                }
                const int t0 = tb + 2 * c, t1 = t0 + 1;
                const float2 ds0 = __half22float2(s.compute.y_ds[astage][t0][hs]);
                const float2 ds1 = __half22float2(s.compute.y_ds[astage][t1][hs]);
                acc[nn][0] = fmaf(float(C[0]) * sw0, ds0.x, acc[nn][0]);
                acc[nn][1] = fmaf(float(C[1]) * sw0, ds1.x, acc[nn][1]);
                acc[nn][2] = fmaf(float(C[2]) * sw1, ds0.x, acc[nn][2]);
                acc[nn][3] = fmaf(float(C[3]) * sw1, ds1.x, acc[nn][3]);
                if constexpr (NeedSum) {
                    acc[nn][0] = fmaf(-m0, ds0.y, acc[nn][0]);
                    acc[nn][1] = fmaf(-m0, ds1.y, acc[nn][1]);
                    acc[nn][2] = fmaf(-m1, ds0.y, acc[nn][2]);
                    acc[nn][3] = fmaf(-m1, ds1.y, acc[nn][3]);
                }
            }
#endif
        }
    }
}

__device__ __forceinline__ const char *resolve_dual_expert_ptr(
        const char *slot_base, const RingSegs &ring, size_t expert_bytes, int cap, int ring_loc_base, int loc) {
    if (loc < cap) return slot_base + size_t(loc) * expert_bytes;
    const int rank = loc - ring_loc_base;
    const char *base = ring.base[0];
    int first = ring.start[0];
    #pragma unroll
    for (int s = 1; s < kRingMaxSegs; ++s) {
        if (s < ring.count && rank >= ring.start[s]) {
            base = ring.base[s];
            first = ring.start[s];
        }
    }
    return base + size_t(rank - first) * expert_bytes;
}

// Fused Dual-Base Grouped Gate + Up + SwiGLU + Q8_1 Quantization v3:
// 8 warps (256 threads) -> 64 output features (128 interleaved Gate/Up weight rows) per CTA!
// Interleaving Gate[0..7] and Up[0..7] inside each warp's m16 tile computes SwiGLU in registers!
// Launch: grid((inner + 63) / 64, max_tiles), block(32, 8), dynamic smem = sizeof(DualMmaSmem<Kind>).
template <DualQuantKind Kind>
__global__ __launch_bounds__(256, 2) void dual_gate_up_mma_q8(
        const char *__restrict__ gate_slots, const RingSegs gate_ring,
        const char *__restrict__ up_slots,   const RingSegs up_ring,
        int cols, int rows_out, size_t row_bytes, size_t expert_bytes,
        int cap, int loc_lo, int loc_hi, int ring_loc_base,
        const int *__restrict__ dual_loc, const block_q8_1 *__restrict__ input_q8,
        const DualTile *__restrict__ tiles, const int *__restrict__ sorted_jobs,
        int top, block_q8_1 *__restrict__ mid_q8) {
    const DualTile tile = tiles[blockIdx.y];
    if (tile.count <= 0) return;
    const int loc = dual_loc[tile.expert];
    if (loc < loc_lo || loc >= loc_hi) return;

    extern __shared__ char raw_smem[];
    auto &s = *reinterpret_cast<DualMmaSmem<Kind> *>(raw_smem);

    const int lane = threadIdx.x;
    const int wy   = threadIdx.y; // 0..7 -> features wy*8 .. wy*8+7 (gate = r0..r7, up = r8..r15)
    const int tid  = wy * 32 + lane;
    const int row_base = int(blockIdx.x) * 64;
    const int n_tiles = (tile.count + 7) >> 3;
    const int n_pairs = (n_tiles + 1) >> 1;

    if (tid < kDualSuperTokens) {
        const int job = (tid < tile.count) ? sorted_jobs[tile.offset + tid] : -1;
        s.jobs[tid] = job;
        s.tokens[tid] = job < 0 ? -1 : job / top;
    }
    dual_init_quant_table<Kind>(s, tid);

    const char *g_base = resolve_dual_expert_ptr(gate_slots, gate_ring, expert_bytes, cap, ring_loc_base, loc);
    const char *u_base = resolve_dual_expert_ptr(up_slots,   up_ring,   expert_bytes, cap, ring_loc_base, loc);

    const int g = lane >> 2;
    const int r0_local = wy * 16 + g;     // Gate row
    const int r1_local = r0_local + 8;    // Up row (same feature!)
    const int feat = row_base + wy * 8 + g;
    const bool valid_f = feat < rows_out;

    float acc[8][4]{};

    const int k_blocks_q8 = cols / 32;
    constexpr bool HalfSb   = dual_is_half_sb(Kind);
    constexpr bool SplitQ4K = dual_is_split_q4k(Kind);
    constexpr bool NeedSum  = dual_need_sum(Kind);
    constexpr size_t StepBytes = dual_step_bytes<Kind>();
    const int k_halves = (k_blocks_q8 + 3) / 4;

    constexpr int ActStages = dual_act_stages(Kind);
    __syncthreads(); // ensure s.tokens/jobs & grid are visible before loading act 0
    if (k_halves > 0) {
        const int init_subs = (HalfSb || SplitQ4K) ? min(4, k_blocks_q8) : min(8, k_blocks_q8);
        dual_prefetch_v3_raw_nocommit<Kind, true>(s, 0, g_base, u_base, row_bytes, row_base, rows_out, 0, init_subs, tid);
        if constexpr (ActStages == 2) {
            dual_prefetch_act_v3_nocommit<true, NeedSum>(s, 0, input_q8, tile.count, k_blocks_q8, 0, tid);
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }

    for (int kh = 0; kh < k_halves; ++kh) {
        const int astage = (ActStages == 2) ? (kh & 1) : 0;
        const int wstage = (HalfSb || SplitQ4K) ? (kh & 1) : ((kh >> 1) & 1);
        const int half_flag = kh & 1;

        if constexpr (HalfSb || SplitQ4K) {
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
            if constexpr (SplitQ4K) {
                if (!half_flag && tid < kDualV3Rows) {
                    s.compute.q4k_hdr[tid] = *reinterpret_cast<const uint4 *>(s.compute.raw_blk[wstage][tid]);
                }
            }
            if (kh + 1 < k_halves) {
                const int nxt_subs = min(4, k_blocks_q8 - (kh + 1) * 4);
                dual_prefetch_v3_raw_nocommit<Kind, true>(s, wstage ^ 1, g_base, u_base, row_bytes, row_base, rows_out, kh + 1, nxt_subs, tid);
                if constexpr (ActStages == 2) {
                    dual_prefetch_act_v3_nocommit<true, NeedSum>(s, astage ^ 1, input_q8, tile.count, k_blocks_q8, (kh + 1) * 4, tid);
                }
#if __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            }
            if constexpr (ActStages == 1) {
                dual_load_act_v3_half<true, NeedSum>(s, 0, input_q8, tile.count, k_blocks_q8, kh * 4, tid);
                __syncthreads();
            }
            const int vsubs = min(4, k_blocks_q8 - kh * 4);
            auto half_skew = [&](const char *ptr) -> unsigned {
                if constexpr (SplitQ4K) return 0u;
                const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
                if constexpr (Kind == DualQuantKind::Q8_0) {
                    const size_t lb = size_t(vsubs) * sizeof(block_q8_0);
                    if ((a & 7u) == 0 && (lb & 7u) == 0) return unsigned(a & 15u);
                }
                return unsigned(a & 3u);
            };
            const unsigned skew0 = half_skew(g_base + size_t(feat) * row_bytes + size_t(kh) * StepBytes);
            const unsigned skew1 = half_skew(u_base + size_t(feat) * row_bytes + size_t(kh) * StepBytes);
            const char *blk0 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r0_local]) + skew0;
            const char *blk1 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r1_local]) + skew1;
            const int sub_off = SplitQ4K ? (half_flag * 4) : 0;
            dual_mma_v3_half<Kind>(s, wstage, astage, r0_local, r1_local, blk0, blk1, valid_f, valid_f,
                                   sub_off, half_flag, vsubs, tile.count, n_pairs, acc);
        } else {
            const int sb = kh >> 1;
            if (!half_flag) {
#if __CUDA_ARCH__ >= 800
                asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            }
            __syncthreads();
            if (!half_flag && (sb + 1) * 8 < k_blocks_q8) {
                const int nxt_subs = min(8, k_blocks_q8 - (sb + 1) * 8);
                dual_prefetch_v3_raw_nocommit<Kind, true>(s, wstage ^ 1, g_base, u_base, row_bytes, row_base, rows_out, sb + 1, nxt_subs, tid);
#if __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            }
            if constexpr (ActStages == 2) {
                if (kh + 1 < k_halves) {
                    dual_load_act_v3_half<true, NeedSum>(s, astage ^ 1, input_q8, tile.count, k_blocks_q8, (kh + 1) * 4, tid);
                }
            } else {
                dual_load_act_v3_half<true, NeedSum>(s, 0, input_q8, tile.count, k_blocks_q8, kh * 4, tid);
                __syncthreads();
            }
            const int vsubs = min(4, k_blocks_q8 - kh * 4);
            constexpr uintptr_t kSkewMask = (Kind == DualQuantKind::Iq3Xxs || Kind == DualQuantKind::Iq3S || Kind == DualQuantKind::Iq4Xs) ? 15u : 3u;
            const unsigned skew0 = unsigned(reinterpret_cast<uintptr_t>(g_base + size_t(feat) * row_bytes + size_t(sb) * StepBytes) & kSkewMask);
            const unsigned skew1 = unsigned(reinterpret_cast<uintptr_t>(u_base + size_t(feat) * row_bytes + size_t(sb) * StepBytes) & kSkewMask);
            const char *blk0 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r0_local]) + skew0;
            const char *blk1 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r1_local]) + skew1;
            dual_mma_v3_half<Kind>(s, wstage, astage, r0_local, r1_local, blk0, blk1, valid_f, valid_f,
                                   half_flag * 4, half_flag, vsubs, tile.count, n_pairs, acc);
        }
    }

    // Epilogue: acc[n][0] = Gate[feat, t0], acc[n][2] = Up[feat, t0] -> REGISTER SwiGLU!
    __syncthreads();
    const int c = lane & 3;
    const int lf = wy * 8 + g; // 0..63
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= n_tiles) break;
        const int t0 = n * 8 + 2 * c;
        const int t1 = t0 + 1;
        if (t0 < tile.count) {
            const float gv = acc[n][0], uv = acc[n][2];
            s.epilogue_gu.mid[t0][lf] = (gv / (1.f + __expf(-gv))) * uv;
        }
        if (t1 < tile.count) {
            const float gv = acc[n][1], uv = acc[n][3];
            s.epilogue_gu.mid[t1][lf] = (gv / (1.f + __expf(-gv))) * uv;
        }
    }
    __syncthreads();

    // 8 warps quantize 2 blocks of 32 features (blockIdx.x * 2 + 0, + 1) across all tile.count tokens!
    const int mid_blocks = rows_out / 32;
    const int blk0_idx = int(blockIdx.x) * 2;
    for (int idx = wy; idx < tile.count * 2; idx += 8) {
        const int tok = idx >> 1;
        const int sub_blk = idx & 1;
        const int job = s.jobs[tok];
        const int col = sub_blk * 32 + lane;
        const float val = (row_base + col < rows_out) ? s.epilogue_gu.mid[tok][col] : 0.f;
        float amax = fabsf(val), sum = val;
        #pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
            sum += __shfl_xor_sync(0xffffffffu, sum, step);
        }
        const float scale = amax * (1.f / 127.f);
        const float inv_s = amax == 0.f ? 0.f : (127.f / amax);
        auto &out_blk = mid_q8[size_t(job) * mid_blocks + blk0_idx + sub_blk];
        out_blk.qs[lane] = int8_t(__float2int_rn(val * inv_s));
        if (lane == 0) {
            out_blk.ds = make_half2(scale, sum);
        }
    }
}

// Grouped Down-projection MMA v3: 8 warps (256 threads) owning 128 disjoint output rows per CTA!
// Launch: grid((rows_out + 127) / 128, max_tiles), block(32, 8), dynamic smem = sizeof(DualMmaSmem<Kind>).
template <DualQuantKind Kind>
__global__ __launch_bounds__(256, 2) void dual_down_mma(
        const char *__restrict__ down_slots, const RingSegs down_ring,
        int cols, int rows_out, size_t row_bytes, size_t expert_bytes,
        int cap, int loc_lo, int loc_hi, int ring_loc_base,
        const int *__restrict__ dual_loc, const block_q8_1 *__restrict__ mid_q8,
        const DualTile *__restrict__ tiles, const int *__restrict__ sorted_jobs,
        const float *__restrict__ weights, int top, float *__restrict__ output) {
    const DualTile tile = tiles[blockIdx.y];
    if (tile.count <= 0) return;
    const int loc = dual_loc[tile.expert];
    if (loc < loc_lo || loc >= loc_hi) return;

    extern __shared__ char raw_smem[];
    auto &s = *reinterpret_cast<DualMmaSmem<Kind> *>(raw_smem);

    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int tid  = wy * 32 + lane;
    const int row_base = int(blockIdx.x) * 128;
    const int n_tiles = (tile.count + 7) >> 3;
    const int n_pairs = (n_tiles + 1) >> 1;

    if (tid < kDualSuperTokens) {
        s.jobs[tid] = (tid < tile.count) ? sorted_jobs[tile.offset + tid] : -1;
    }
    dual_init_quant_table<Kind>(s, tid);

    const char *d_base = resolve_dual_expert_ptr(down_slots, down_ring, expert_bytes, cap, ring_loc_base, loc);

    const int g = lane >> 2;
    const int r0_local = wy * 16 + g;
    const int r1_local = r0_local + 8;
    const int gr0 = row_base + r0_local;
    const int gr1 = row_base + r1_local;
    const bool valid0 = gr0 < rows_out;
    const bool valid1 = gr1 < rows_out;

    float acc[8][4]{};

    const int k_blocks_q8 = cols / 32;
    constexpr bool HalfSb   = dual_is_half_sb(Kind);
    constexpr bool SplitQ4K = dual_is_split_q4k(Kind);
    constexpr bool NeedSum  = dual_need_sum(Kind);
    constexpr size_t StepBytes = dual_step_bytes<Kind>();
    const int k_halves = (k_blocks_q8 + 3) / 4;

    constexpr int ActStages = dual_act_stages(Kind);
    __syncthreads();
    if (k_halves > 0) {
        const int init_subs = (HalfSb || SplitQ4K) ? min(4, k_blocks_q8) : min(8, k_blocks_q8);
        dual_prefetch_v3_raw_nocommit<Kind, false>(s, 0, d_base, nullptr, row_bytes, row_base, rows_out, 0, init_subs, tid);
        if constexpr (ActStages == 2) {
            dual_prefetch_act_v3_nocommit<false, NeedSum>(s, 0, mid_q8, tile.count, k_blocks_q8, 0, tid);
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }

    for (int kh = 0; kh < k_halves; ++kh) {
        const int astage = (ActStages == 2) ? (kh & 1) : 0;
        const int wstage = (HalfSb || SplitQ4K) ? (kh & 1) : ((kh >> 1) & 1);
        const int half_flag = kh & 1;

        if constexpr (HalfSb || SplitQ4K) {
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
            if constexpr (SplitQ4K) {
                if (!half_flag && tid < kDualV3Rows) {
                    s.compute.q4k_hdr[tid] = *reinterpret_cast<const uint4 *>(s.compute.raw_blk[wstage][tid]);
                }
            }
            if (kh + 1 < k_halves) {
                const int nxt_subs = min(4, k_blocks_q8 - (kh + 1) * 4);
                dual_prefetch_v3_raw_nocommit<Kind, false>(s, wstage ^ 1, d_base, nullptr, row_bytes, row_base, rows_out, kh + 1, nxt_subs, tid);
                if constexpr (ActStages == 2) {
                    dual_prefetch_act_v3_nocommit<false, NeedSum>(s, astage ^ 1, mid_q8, tile.count, k_blocks_q8, (kh + 1) * 4, tid);
                }
#if __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            }
            if constexpr (ActStages == 1) {
                dual_load_act_v3_half<false, NeedSum>(s, 0, mid_q8, tile.count, k_blocks_q8, kh * 4, tid);
                __syncthreads();
            }
            const int vsubs = min(4, k_blocks_q8 - kh * 4);
            auto half_skew = [&](const char *ptr) -> unsigned {
                if constexpr (SplitQ4K) return 0u;
                const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
                if constexpr (Kind == DualQuantKind::Q8_0) {
                    const size_t lb = size_t(vsubs) * sizeof(block_q8_0);
                    if ((a & 7u) == 0 && (lb & 7u) == 0) return unsigned(a & 15u);
                }
                return unsigned(a & 3u);
            };
            const unsigned skew0 = half_skew(d_base + size_t(gr0) * row_bytes + size_t(kh) * StepBytes);
            const unsigned skew1 = half_skew(d_base + size_t(gr1) * row_bytes + size_t(kh) * StepBytes);
            const char *blk0 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r0_local]) + skew0;
            const char *blk1 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r1_local]) + skew1;
            const int sub_off = SplitQ4K ? (half_flag * 4) : 0;
            dual_mma_v3_half<Kind>(s, wstage, astage, r0_local, r1_local, blk0, blk1, valid0, valid1,
                                   sub_off, half_flag, vsubs, tile.count, n_pairs, acc);
        } else {
            const int sb = kh >> 1;
            if (!half_flag) {
#if __CUDA_ARCH__ >= 800
                asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            }
            __syncthreads();
            if (!half_flag && (sb + 1) * 8 < k_blocks_q8) {
                const int nxt_subs = min(8, k_blocks_q8 - (sb + 1) * 8);
                dual_prefetch_v3_raw_nocommit<Kind, false>(s, wstage ^ 1, d_base, nullptr, row_bytes, row_base, rows_out, sb + 1, nxt_subs, tid);
#if __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            }
            if constexpr (ActStages == 2) {
                if (kh + 1 < k_halves) {
                    dual_load_act_v3_half<false, NeedSum>(s, astage ^ 1, mid_q8, tile.count, k_blocks_q8, (kh + 1) * 4, tid);
                }
            } else {
                dual_load_act_v3_half<false, NeedSum>(s, 0, mid_q8, tile.count, k_blocks_q8, kh * 4, tid);
                __syncthreads();
            }
            const int vsubs = min(4, k_blocks_q8 - kh * 4);
            constexpr uintptr_t kSkewMask = (Kind == DualQuantKind::Iq3Xxs || Kind == DualQuantKind::Iq3S || Kind == DualQuantKind::Iq4Xs) ? 15u : 3u;
            const unsigned skew0 = unsigned(reinterpret_cast<uintptr_t>(d_base + size_t(gr0) * row_bytes + size_t(sb) * StepBytes) & kSkewMask);
            const unsigned skew1 = unsigned(reinterpret_cast<uintptr_t>(d_base + size_t(gr1) * row_bytes + size_t(sb) * StepBytes) & kSkewMask);
            const char *blk0 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r0_local]) + skew0;
            const char *blk1 = reinterpret_cast<const char *>(s.compute.raw_blk[wstage][r1_local]) + skew1;
            dual_mma_v3_half<Kind>(s, wstage, astage, r0_local, r1_local, blk0, blk1, valid0, valid1,
                                   half_flag * 4, half_flag, vsubs, tile.count, n_pairs, acc);
        }
    }

    __syncthreads();
    const int c = lane & 3;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= n_tiles) break;
        const int t0 = n * 8 + 2 * c;
        const int t1 = t0 + 1;
        if (t0 < tile.count) {
            s.epilogue_dn.out[t0][r0_local] = acc[n][0];
            s.epilogue_dn.out[t0][r1_local] = acc[n][2];
        }
        if (t1 < tile.count) {
            s.epilogue_dn.out[t1][r0_local] = acc[n][1];
            s.epilogue_dn.out[t1][r1_local] = acc[n][3];
        }
    }
    __syncthreads();

    for (int t = wy; t < tile.count; t += 8) {
        const int job = s.jobs[t];
        const int token = job / top;
        const float w_tok = weights[job];
        float *dst = output + size_t(token) * rows_out + row_base;
        #pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
            const int col = s4 * 32 + lane;
            if (row_base + col < rows_out) {
                const float val = w_tok * s.epilogue_dn.out[t][col];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(dst + col), "f"(val) : "memory");
#else
                atomicAdd(dst + col, val);
#endif
            }
        }
    }
}

// Trailing-32-token decode-cache seeding planner (100% GPU-resident, zero host stall).
// Ranks uncached experts activated in the last `min(32, rows)` tokens by count (ties by recency),
// pairs them with cold slots unused in the trailing window, and emits D2D copy descriptors
// without mutating `dual_loc` while `gate/up/down` are still reading the current layout.
__global__ void plan_trailing_seed_gpu(
        CacheState cache, const int *__restrict__ dual_loc, int cap,
        const int *__restrict__ ids, int rows, int top, int total_experts,
        SeedCopy *__restrict__ out_copies, int *__restrict__ out_count, int *__restrict__ tail_votes_out) {
    __shared__ int votes[512];
    __shared__ int last_pos[512];
    __shared__ int requests[512];
    __shared__ int victims[512];
    __shared__ int misses, available;

    const int e = threadIdx.x;
    votes[e] = 0;
    last_pos[e] = -1;
    if (e == 0) {
        misses = 0;
        available = 0;
    }
    __syncthreads();

    const int tail_rows = min(32, rows);
    const int first_job = (rows - tail_rows) * top;
    const int total_jobs = rows * top;
    for (int j = first_job + e; j < total_jobs; j += total_experts) {
        const int id = ids[j];
        if (unsigned(id) < unsigned(total_experts)) {
            atomicAdd(&votes[id], 1);
            atomicMax(&last_pos[id], j - first_job);
        }
    }
    __syncthreads();

    const int slot = cache.slots[e];
    const int used = votes[e];
    tail_votes_out[e] = used;

    const bool miss   = (used > 0 && slot < 0);
    const bool victim = (used == 0 && slot >= 0);
    if (miss)   atomicAdd(&misses, 1);
    if (victim) atomicAdd(&available, 1);
    __syncthreads();

    const int loads = min(misses, available);
    if (e == 0) *out_count = loads;

    if (loads > 0) {
        uint64_t key = UINT64_MAX;
        if (miss) {
            // Sort ascending: higher vote count first, ties broken by more recent (higher last_pos).
            const uint32_t inv_votes   = uint32_t(max(0, 1024 - used));
            const uint32_t inv_recency = uint32_t(max(0, 1024 - (last_pos[e] + 1)));
            key = (uint64_t(inv_votes) << 32) | uint64_t(inv_recency);
        } else if (victim) {
            // Coldest victim first: lowest frequency, lowest last_use, lowest slot.
            key = (uint64_t(1) << 63) |
                  (uint64_t(unsigned(cache.frequency[e])) << 42) |
                  (uint64_t(unsigned(cache.last_use[e])) << 10) |
                  uint64_t(unsigned(slot));
        }
        if (total_experts == 512)
            rank_cache_pow2<512>(key, e, misses, loads, requests, victims);
        else
            rank_cache_pow2<256>(key, e, misses, loads, requests, victims);
    }
    __syncthreads();

    if (e < loads) {
        const int src = requests[e];
        const int old = victims[e];
        const int dst = cache.slots[old];
        const int rank = dual_loc[src] - cap;
        out_copies[e] = {src, rank, old, dst, votes[src]};
    }
}

// Full-Prefill accumulated-vote D2D cache seeder (100% GPU-resident, zero host sync).
// Pairs highest-voted uncached experts currently sitting in the layer's VRAM ring with the
// coldest resident experts in non-borrowed slots [0, cap_l), stopping once incoming <= resident votes.
__global__ void plan_prefill_vote_seed_gpu(
        CacheState cache, const int *__restrict__ dual_loc, int cap_l,
        const int *__restrict__ acc_votes, int total_experts,
        SeedCopy *__restrict__ out_copies, int *__restrict__ out_count) {
    __shared__ int votes[512];
    __shared__ int requests[512];
    __shared__ int victims[512];
    __shared__ int misses, available;

    const int e = threadIdx.x;
    const int v = acc_votes[e];
    votes[e] = v;
    if (e == 0) {
        misses = 0;
        available = 0;
    }
    __syncthreads();

    const int slot = cache.slots[e];
    const int dloc = dual_loc[e];
    const bool valid  = (slot >= 0 && slot < cap_l);
    const bool miss   = (v > 0 && !valid && dloc >= cap_l);
    const bool victim = valid;
    if (miss)   atomicAdd(&misses, 1);
    if (victim) atomicAdd(&available, 1);
    __syncthreads();

    const int max_pairs = min(misses, available);
    if (max_pairs > 0) {
        uint64_t key = UINT64_MAX;
        if (miss) {
            // Sort ascending: highest votes first.
            const uint32_t inv_v = uint32_t(max(0, 0x3FFFFFFF - v));
            key = (uint64_t(inv_v) << 10) | uint64_t(unsigned(e));
        } else if (victim) {
            // Sort ascending: lowest votes first (coldest resident first).
            key = (uint64_t(1) << 63) |
                  (uint64_t(unsigned(min(v, 0x3FFFFFFF))) << 10) |
                  uint64_t(unsigned(slot));
        }
        if (total_experts == 512)
            rank_cache_pow2<512>(key, e, misses, max_pairs, requests, victims);
        else
            rank_cache_pow2<256>(key, e, misses, max_pairs, requests, victims);
    }
    __syncthreads();

    if (e == 0) {
        int loads = 0;
        for (int i = 0; i < max_pairs; ++i) {
            const int src = requests[i];
            const int old = victims[i];
            if (votes[src] <= votes[old]) break;
            const int dst = cache.slots[old];
            const int rank = dual_loc[src] - cap_l;
            out_copies[loads++] = {src, rank, old, dst, votes[src]};
        }
        *out_count = loads;
    }
}

__global__ void commit_prefill_vote_seed_gpu(
        CacheState cache, const SeedCopy *__restrict__ copies,
        const int *__restrict__ count_ptr, const int *__restrict__ acc_votes, int cap_l) {
    __shared__ int max_vote;
    const int e = threadIdx.x;
    if (e == 0) {
        *cache.epoch = 1;
        max_vote = 1;
    }
    __syncthreads();

    const int loads = *count_ptr;
    if (e < loads) {
        const auto cp = copies[e];
        cache.slots[cp.victim_expert] = -1;
        cache.slots[cp.src_expert]    = cp.dst_slot;
    }
    atomicMax(&max_vote, acc_votes[e]);
    __syncthreads();

    const int slot = cache.slots[e];
    const int v = acc_votes[e];
    if (v > 0) {
        const int mv = max_vote;
        const int scaled = min(4096, max(64, int((int64_t(v) * 4096 + mv - 1) / mv)));
        cache.frequency[e] = scaled;
        cache.last_use[e]  = (slot >= 0 && slot < cap_l) ? 1 : 0;
    } else {
        cache.frequency[e] = 0;
        cache.last_use[e]  = 0;
    }
    if (v > 0) cache.last_routed[e] = 1;
}

__global__ void copy_seeded_pair_d2d(
        const SeedCopy *__restrict__ copies, const int *__restrict__ count_ptr,
        int rank_lo, int rank_hi,
        const RingSegs ring0, uint4 *__restrict__ slot0, size_t stride0,
        const RingSegs ring1, uint4 *__restrict__ slot1, size_t stride1) {
    const int n = *count_ptr;
    if (n <= 0) return;
    const size_t total0 = size_t(n) * stride0;
    const size_t total1 = size_t(n) * stride1;
    const size_t step   = size_t(gridDim.x) * blockDim.x;
    const size_t eb0 = stride0 * sizeof(uint4);
    const size_t eb1 = stride1 * sizeof(uint4);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total0 + total1; idx += step) {
        if (idx < total0) {
            const int c = int(idx / stride0);
            const auto cp = copies[c];
            if (cp.ring_rank < rank_lo || cp.ring_rank >= rank_hi) continue;
            const size_t off = idx % stride0;
            const auto *src = reinterpret_cast<const uint4 *>(
                resolve_dual_expert_ptr(nullptr, ring0, eb0, 0, rank_lo, cp.ring_rank));
            slot0[size_t(cp.dst_slot) * stride0 + off] = src[off];
        } else {
            const size_t idx1 = idx - total0;
            const int c = int(idx1 / stride1);
            const auto cp = copies[c];
            if (cp.ring_rank < rank_lo || cp.ring_rank >= rank_hi) continue;
            const size_t off = idx1 % stride1;
            const auto *src = reinterpret_cast<const uint4 *>(
                resolve_dual_expert_ptr(nullptr, ring1, eb1, 0, rank_lo, cp.ring_rank));
            slot1[size_t(cp.dst_slot) * stride1 + off] = src[off];
        }
    }
}

__global__ void copy_seeded_single_d2d(
        const SeedCopy *__restrict__ copies, const int *__restrict__ count_ptr,
        int rank_lo, int rank_hi,
        const RingSegs ring2, uint4 *__restrict__ slot2, size_t stride2) {
    const int n = *count_ptr;
    if (n <= 0) return;
    const size_t total2 = size_t(n) * stride2;
    const size_t step   = size_t(gridDim.x) * blockDim.x;
    const size_t eb2 = stride2 * sizeof(uint4);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total2; idx += step) {
        const int c = int(idx / stride2);
        const auto cp = copies[c];
        if (cp.ring_rank < rank_lo || cp.ring_rank >= rank_hi) continue;
        const size_t off = idx % stride2;
        const auto *src = reinterpret_cast<const uint4 *>(
            resolve_dual_expert_ptr(nullptr, ring2, eb2, 0, rank_lo, cp.ring_rank));
        slot2[size_t(cp.dst_slot) * stride2 + off] = src[off];
    }
}

__global__ void commit_trailing_seed_gpu(
        CacheState cache, const SeedCopy *__restrict__ copies,
        const int *__restrict__ count_ptr, const int *__restrict__ tail_votes) {
    const int e = threadIdx.x;
    if (e == 0) ++*cache.epoch;
    __syncthreads();

    const int epoch = *cache.epoch;
    const int loads = *count_ptr;
    if (e < loads) {
        const auto cp = copies[e];
        cache.slots[cp.victim_expert] = -1;
        cache.slots[cp.src_expert]    = cp.dst_slot;
    }
    __syncthreads();

    const int used = tail_votes[e];
    if (used > 0) {
        if (cache.slots[e] >= 0) {
            cache.frequency[e] += used;
            cache.last_use[e]   = epoch;
        }
        cache.last_routed[e] = epoch;
    }
}

__global__ void stream_dma_span_h2d(const uint4 *__restrict__ src, uint4 *__restrict__ dst, size_t count) {
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
        dst[i] = __ldcs(src + i);
    }
}

__global__ void add_dual_shared(const void *__restrict__ routed, const float *__restrict__ shared,
                                float *__restrict__ dst, int count, bool routed_bf16 = false) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = count >> 2;
    if (i4 < n4) {
        float4 r;
        if (routed_bf16) {
            const uint2 u = reinterpret_cast<const uint2 *>(routed)[i4];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
            r = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            r = reinterpret_cast<const float4 *>(routed)[i4];
        }
        const float4 s = reinterpret_cast<const float4 *>(shared)[i4];
        reinterpret_cast<float4 *>(dst)[i4] = make_float4(r.x + s.x, r.y + s.y, r.z + s.z, r.w + s.w);
    } else {
        const int base = n4 << 2;
        const int tail = i4 - n4;
        if (base + tail < count) {
            const float rv = routed_bf16
                ? __bfloat162float(static_cast<const __nv_bfloat16 *>(routed)[base + tail])
                : static_cast<const float *>(routed)[base + tail];
            dst[base + tail] = rv + shared[base + tail];
        }
    }
}

// Generic dual-base fallback for any non-IQ3/IQ4/Q4_K quantization format.
template <typename RowDotFn>
__global__ void dual_fallback_gate_up(
        MatrixView gate_slots, const char *gate_ring,
        MatrixView up_slots,   const char *up_ring,
        int cap, const int *dual_loc, const block_q8_1 *input_q8,
        const int *ids, int top, float *mid, RowDotFn dot_fn) {
    const int job = blockIdx.y;
    const int loc = dual_loc[ids[job]];
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= gate_slots.rows) return;
    MatrixView gv = gate_slots, uv = up_slots;
    int phys = loc;
    if (loc >= cap) {
        gv.bytes = gate_ring;
        uv.bytes = up_ring;
        phys = loc - cap;
    }
    const auto *x = input_q8 + size_t(job / top) * (gate_slots.cols / 32);
    const float g = dot_fn(gv, phys, row, x);
    const float u = dot_fn(uv, phys, row, x);
    if (threadIdx.x % 32 == 0) {
        mid[size_t(job) * gate_slots.rows + row] = (g / (1.f + expf(-g))) * u;
    }
}

template <typename RowDotFn>
__global__ void dual_fallback_down(
        MatrixView down_slots, const char *down_ring,
        int cap, const int *dual_loc, const block_q8_1 *mid_q8,
        const int *ids, const float *weights, float *partial, RowDotFn dot_fn) {
    const int job = blockIdx.y;
    const int loc = dual_loc[ids[job]];
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= down_slots.rows) return;
    MatrixView dv = down_slots;
    int phys = loc;
    if (loc >= cap) {
        dv.bytes = down_ring;
        phys = loc - cap;
    }
    const float v = dot_fn(dv, phys, row, mid_q8 + size_t(job) * (down_slots.cols / 32));
    if (threadIdx.x % 32 == 0) {
        partial[size_t(job) * down_slots.rows + row] = weights[job] * v;
    }
}

__global__ void reduce_all_routed(const float *part, int top, int width, float *y) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (col >= width) return;
    float sum = 0.f;
    for (int j = token * top; j < (token + 1) * top; ++j)
        sum += part[size_t(j) * width + col];
    y[size_t(token) * width + col] = sum;
}

} // namespace qwenedge::native
