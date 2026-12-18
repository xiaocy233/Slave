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
                                   int total_experts, int *__restrict__ cursors, DualTile *__restrict__ tiles) {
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
    const int nt = (c + kDualSuperTokens - 1) / kDualSuperTokens;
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
        const int off = t * kDualSuperTokens;
        if (tile_start + t < max_tiles) {
            tiles[tile_start + t] = {tid, job_start + off, min(kDualSuperTokens, c - off)};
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

__host__ __device__ constexpr int dual_raw_words(DualQuantKind k) {
    return k == DualQuantKind::Q8_0   ? 72
         : k == DualQuantKind::Q5_1   ? 52
         : k == DualQuantKind::Q5K    ? 48
         : k == DualQuantKind::Q4K    ? 40
         : k == DualQuantKind::Iq4Xs  ? 36
         : k == DualQuantKind::Iq3S   ? 32
                                      : 28;
}

__host__ __device__ constexpr bool dual_need_sum(DualQuantKind k) {
    return k == DualQuantKind::Q4K || k == DualQuantKind::Q5K || k == DualQuantKind::Q5_1;
}

__host__ __device__ constexpr int dual_grid_len(DualQuantKind k) {
    return k == DualQuantKind::Iq3S ? 512 : k == DualQuantKind::Iq3Xxs ? 256 : 1;
}

template <DualQuantKind Kind>
struct DualMmaSmem {
    alignas(16) int      w_qs[kDualRowTile][kDualSramStride];
    alignas(16) int      y_qs[kDualSuperTokens][kDualSramStride];
    alignas(16) uint32_t raw_blk[2][kDualRowTile][dual_raw_words(Kind)];
    float w_d[kDualRowTile];
    union {
        int   w_ls[kDualRowTile][8];
        float w_d_sub[kDualRowTile][8];
    };
    float w_min[dual_need_sum(Kind) ? kDualRowTile : 1][8];
    float y_d[kDualSuperTokens][8];
    float y_s[dual_need_sum(Kind) ? kDualSuperTokens : 1][8];
    int   jobs[kDualSuperTokens];
    int   tokens[kDualSuperTokens];
    unsigned grid[dual_grid_len(Kind)];
};

__device__ __forceinline__ unsigned dual_signed_iq_word(unsigned magnitudes, unsigned nibble) {
    const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
    return (magnitudes ^ (bits * 255u)) + bits;
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_init_quant_table(DualMmaSmem<Kind> &s, int tid) {
    if constexpr (Kind == DualQuantKind::Iq3Xxs) {
        if (tid < 256) s.grid[tid] = (iq3xxs_grid[tid] >> 1) & 0x7f7f7f7fu;
    } else if constexpr (Kind == DualQuantKind::Iq3S) {
        for (int k = tid; k < 512; k += 256) s.grid[k] = iq3s_grid[k];
    }
}

template <DualQuantKind Kind>
__device__ __forceinline__ constexpr size_t dual_block_bytes() {
    if constexpr (Kind == DualQuantKind::Iq3Xxs) return sizeof(block_iq3_xxs);
    if constexpr (Kind == DualQuantKind::Iq3S)   return sizeof(block_iq3_s);
    if constexpr (Kind == DualQuantKind::Iq4Xs)  return sizeof(block_iq4_xs);
    if constexpr (Kind == DualQuantKind::Q5K)    return sizeof(block_q5_K);
    if constexpr (Kind == DualQuantKind::Q5_1)   return 8 * sizeof(block_q5_1);
    if constexpr (Kind == DualQuantKind::Q8_0)   return 8 * sizeof(block_q8_0);
    return sizeof(block_q4_K);
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_prefetch_weight_raw(
        DualMmaSmem<Kind> &s, int stage, const char *w_base, size_t row_bytes,
        int row_base, int total_rows, int kbx, int valid_subs, int tid) {
    constexpr size_t BlkBytes = dual_block_bytes<Kind>();
    constexpr int MaxWords = int((BlkBytes + 6) / 4);
    const size_t load_bytes = (Kind == DualQuantKind::Q5_1) ? size_t(valid_subs) * sizeof(block_q5_1)
                            : (Kind == DualQuantKind::Q8_0) ? size_t(valid_subs) * sizeof(block_q8_0)
                                                            : BlkBytes;
    const int sub_lane = tid & 15;
    const int row_grp  = tid >> 4; // 0..15 (16 rows per iteration across 256 threads)
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int r = iter * 16 + row_grp;
        const int row = row_base + r;
        if (row < total_rows) {
            const char *src_ptr = w_base + size_t(row) * row_bytes + size_t(kbx) * BlkBytes;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(src_ptr);
            if constexpr (Kind == DualQuantKind::Q4K || Kind == DualQuantKind::Q5K ||
                          Kind == DualQuantKind::Q5_1 || Kind == DualQuantKind::Q8_0) {
                if ((addr & 15u) == 0 && (load_bytes & 15u) == 0) {
                    const int vecs = int(load_bytes >> 4);
                    const auto *src16 = reinterpret_cast<const uint4 *>(src_ptr);
                    auto *dst16 = reinterpret_cast<uint4 *>(s.raw_blk[stage][r]);
                    constexpr int MaxV16 = int((BlkBytes + 15) / 16);
                    #pragma unroll
                    for (int v = sub_lane; v < MaxV16; v += 16) {
                        if (v < vecs) {
#if __CUDA_ARCH__ >= 800
                            const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst16 + v));
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                                         :: "r"(dst_smem), "l"(src16 + v) : "memory");
#else
                            dst16[v] = src16[v];
#endif
                        }
                    }
                    continue;
                }
            } else if constexpr (Kind == DualQuantKind::Iq4Xs) {
                if ((addr & 7u) == 0 && (load_bytes & 7u) == 0) {
                    const int vecs = int(load_bytes >> 3);
                    const auto *src8 = reinterpret_cast<const uint2 *>(src_ptr);
                    auto *dst8 = reinterpret_cast<uint2 *>(s.raw_blk[stage][r]);
                    constexpr int MaxV8 = int((BlkBytes + 7) / 8);
                    #pragma unroll
                    for (int v = sub_lane; v < MaxV8; v += 16) {
                        if (v < vecs) {
#if __CUDA_ARCH__ >= 800
                            const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(dst8 + v));
                            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                                         :: "r"(dst_smem), "l"(src8 + v) : "memory");
#else
                            dst8[v] = src8[v];
#endif
                        }
                    }
                    continue;
                }
            }
            const unsigned skew = unsigned(addr & 3u);
            const int words = int((load_bytes + skew + 3u) >> 2);
            const auto *aligned_src = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
            #pragma unroll
            for (int w = sub_lane; w < MaxWords; w += 16) {
                if (w < words) {
#if __CUDA_ARCH__ >= 800
                    const unsigned dst_smem = static_cast<unsigned>(__cvta_generic_to_shared(&s.raw_blk[stage][r][w]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                                 :: "r"(dst_smem), "l"(aligned_src + w) : "memory");
#else
                    s.raw_blk[stage][r][w] = aligned_src[w];
#endif
                }
            }
        }
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_unpack_weight_superblock(
        DualMmaSmem<Kind> &s, int stage, const char *w_base, size_t row_bytes,
        int row_base, int total_rows, int kbx, int valid_subs, int tid) {
    constexpr size_t BlkBytes = dual_block_bytes<Kind>();
    // 256 threads == 32 rows * 8 sub-blocks: exactly 1 sub-block per thread.
    {
        const int idx = tid;
        const int r   = idx / 8;
        const int sub = idx % 8;
        const int row = row_base + r;
        if (row >= total_rows || sub >= valid_subs) {
            if (sub == 0) s.w_d[r] = 0.f;
            s.w_ls[r][sub] = 0;
            if constexpr (Kind == DualQuantKind::Q5_1 || Kind == DualQuantKind::Q8_0) s.w_d_sub[r][sub] = 0.f;
            if constexpr (Kind == DualQuantKind::Q4K || Kind == DualQuantKind::Q5K || Kind == DualQuantKind::Q5_1)
                s.w_min[r][sub] = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) s.w_qs[r][sub * 8 + j] = 0;
            return;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(w_base + size_t(row) * row_bytes + size_t(kbx) * BlkBytes);
        const char *blk_ptr = reinterpret_cast<const char *>(s.raw_blk[stage][r]) + (addr & 3u);
        int fragment[8];
        if constexpr (Kind == DualQuantKind::Iq3Xxs) {
            const auto &b = *reinterpret_cast<const block_iq3_xxs *>(blk_ptr);
            if (sub == 0) s.w_d[r] = __half2float(b.d);
            const unsigned lo0  = unsigned(get_int_b2(b.qs, 2 * sub));
            const unsigned lo1  = unsigned(get_int_b2(b.qs, 2 * sub + 1));
            const unsigned meta = unsigned(get_int_b2(b.qs, 16 + sub));
            s.w_ls[r][sub] = int(meta >> 28);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned index     = ((j < 4 ? lo0 : lo1) >> (8 * (j % 4))) & 255u;
                const unsigned sign_byte = unpack_ksigns(meta >> (7 * (j / 2))) & 255u;
                const unsigned nibble    = (sign_byte >> (4 * (j % 2))) & 15u;
                fragment[j]   = int(dual_signed_iq_word(s.grid[index], nibble));
            }
        } else if constexpr (Kind == DualQuantKind::Iq3S) {
            const auto &b = *reinterpret_cast<const block_iq3_s *>(blk_ptr);
            if (sub == 0) s.w_d[r] = __half2float(b.d);
            const unsigned lo0   = unsigned(get_int_b2(b.qs, 2 * sub));
            const unsigned lo1   = unsigned(get_int_b2(b.qs, 2 * sub + 1));
            const unsigned high  = b.qh[sub];
            const unsigned signs = unsigned(get_int_b2(b.signs, sub));
            s.w_ls[r][sub] = 1 + 2 * ((b.scales[sub / 2] >> (4 * (sub % 2))) & 15);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned code   = (((j < 4 ? lo0 : lo1) >> (8 * (j % 4))) & 255u) | (((high >> j) & 1u) << 8);
                const unsigned nibble = (signs >> (4 * j)) & 15u;
                fragment[j] = int(dual_signed_iq_word(s.grid[code], nibble));
            }
        } else if constexpr (Kind == DualQuantKind::Iq4Xs) {
            const auto &b = *reinterpret_cast<const block_iq4_xs *>(blk_ptr);
            if (sub == 0) s.w_d[r] = __half2float(b.d);
            s.w_ls[r][sub] = (((b.scales_l[sub / 2] >> (4 * (sub % 2))) & 15) |
                              (((b.scales_h >> (2 * sub)) & 3) << 4)) - 32;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int2 pair = get_int_from_table_16(get_int_b4(b.qs, 4 * sub + j), kvalues_iq4nl);
                fragment[j]     = pair.x;
                fragment[j + 4] = pair.y;
            }
        } else if constexpr (Kind == DualQuantKind::Q4K) {
            const auto &b = *reinterpret_cast<const block_q4_K *>(blk_ptr);
            const float2 dm = __half22float2(b.dm);
            if (sub == 0) s.w_d[r] = dm.x;
            int sc, m;
            if (sub < 4) {
                sc = b.scales[sub] & 63;
                m  = b.scales[sub + 4] & 63;
            } else {
                sc = (b.scales[sub + 4] & 0xF) | ((b.scales[sub - 4] >> 6) << 4);
                m  = (b.scales[sub + 4] >> 4)  | ((b.scales[sub]     >> 6) << 4);
            }
            s.w_ls[r][sub]  = sc;
            s.w_min[r][sub] = dm.y * float(m);
            const int chunk  = sub / 2;
            const int hi_nib = (sub % 2) * 4;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                fragment[j] = (get_int_b4(b.qs, chunk * 8 + j) >> hi_nib) & 0x0F0F0F0F;
            }
        } else if constexpr (Kind == DualQuantKind::Q5K) {
            const auto &b = *reinterpret_cast<const block_q5_K *>(blk_ptr);
            const float2 dm = __half22float2(b.dm);
            if (sub == 0) s.w_d[r] = dm.x;
            int sc, m;
            if (sub < 4) {
                sc = b.scales[sub] & 63;
                m  = b.scales[sub + 4] & 63;
            } else {
                sc = (b.scales[sub + 4] & 0xF) | ((b.scales[sub - 4] >> 6) << 4);
                m  = (b.scales[sub + 4] >> 4)  | ((b.scales[sub]     >> 6) << 4);
            }
            s.w_ls[r][sub]  = sc;
            s.w_min[r][sub] = dm.y * float(m);
            const int chunk  = sub / 2;
            const int hi_nib = (sub % 2) * 4;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q4 = (get_int_b4(b.qs, chunk * 8 + j) >> hi_nib) & 0x0F0F0F0F;
                const int qh = ((get_int_b4(b.qh, j) >> sub) & 0x01010101) << 4;
                fragment[j] = q4 | qh;
            }
        } else if constexpr (Kind == DualQuantKind::Q5_1) {
            const auto &b = *(reinterpret_cast<const block_q5_1 *>(blk_ptr) + sub);
            const float2 dm = __half22float2(b.dm);
            s.w_d_sub[r][sub] = dm.x;
            s.w_min[r][sub]   = -dm.y; // block_q5_1 is d*q + m; negate for unified -m*sB formula
            const uint32_t qh = uint32_t(get_int_b4(b.qh, 0));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qs4 = get_int_b4(b.qs, j);
                const uint32_t h_lo = (qh >> (4 * j)) & 0xFu;
                const uint32_t h_hi = (qh >> (16 + 4 * j)) & 0xFu;
                const int m_lo = int(((h_lo & 1u) << 4) | ((h_lo & 2u) << 11) | ((h_lo & 4u) << 18) | ((h_lo & 8u) << 25));
                const int m_hi = int(((h_hi & 1u) << 4) | ((h_hi & 2u) << 11) | ((h_hi & 4u) << 18) | ((h_hi & 8u) << 25));
                fragment[j]     = (qs4 & 0x0F0F0F0F) | m_lo;
                fragment[j + 4] = ((qs4 >> 4) & 0x0F0F0F0F) | m_hi;
            }
        } else if constexpr (Kind == DualQuantKind::Q8_0) {
            const auto &b = *(reinterpret_cast<const block_q8_0 *>(blk_ptr) + sub);
            s.w_d_sub[r][sub] = __half2float(b.d);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                fragment[j] = get_int_b2(b.qs, j);
            }
        }
        // One aligned vector per half of the MMA fragment.
        auto *dst = reinterpret_cast<int4 *>(&s.w_qs[r][sub * 8]);
        dst[0] = make_int4(fragment[0], fragment[1], fragment[2], fragment[3]);
        dst[1] = make_int4(fragment[4], fragment[5], fragment[6], fragment[7]);
    }
}

template <bool BroadcastToken, bool NeedSum, DualQuantKind Kind>
__device__ __forceinline__ void dual_load_act_superblock(
        DualMmaSmem<Kind> &s, const block_q8_1 *input_q8, int tile_cnt, int k_blocks_q8, int kbx, int tid) {
    const int total_subs = tile_cnt * 8;
    for (int idx = tid; idx < total_subs; idx += 256) {
        const int tok = idx >> 3;
        const int sub = idx & 7;
        const int src_row = BroadcastToken ? s.tokens[tok] : s.jobs[tok];
        auto *dst = reinterpret_cast<int4 *>(&s.y_qs[tok][sub * 8]);
        const int kb = kbx * 8 + sub;
        if (src_row >= 0 && kb < k_blocks_q8) {
            const block_q8_1 &b = input_q8[size_t(src_row) * k_blocks_q8 + kb];
            const float2 ds = __half22float2(b.ds);
            s.y_d[tok][sub] = ds.x;
            if constexpr (NeedSum) s.y_s[tok][sub] = ds.y;
            const int *q8 = reinterpret_cast<const int *>(b.qs);
            dst[0] = make_int4(q8[0], q8[1], q8[2], q8[3]);
            dst[1] = make_int4(q8[4], q8[5], q8[6], q8[7]);
        } else {
            s.y_d[tok][sub] = 0.f;
            if constexpr (NeedSum) s.y_s[tok][sub] = 0.f;
            dst[0] = dst[1] = make_int4(0, 0, 0, 0);
        }
    }
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_mma_superblock(
        const DualMmaSmem<Kind> &s, int tile_cnt, float (&acc)[2][4]) {
    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int warp_r = (wy >> 2) * 16;
    const int warp_c = (wy & 3) * 16;
    if (warp_c >= tile_cnt) return;

    const int g = lane / 4;
    const int c = lane % 4;
    const int row0 = warp_r + g;
    const int row1 = warp_r + g + 8;
    const float d_row0 = s.w_d[row0];
    const float d_row1 = s.w_d[row1];
    float b_acc[2][4]{};

    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        int A[4];
        const int *a_ptr = &s.w_qs[warp_r + (lane % 16)][sub * 8 + (lane / 16) * 4];
#if __CUDA_ARCH__ >= 800
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(A[0]), "=r"(A[1]), "=r"(A[2]), "=r"(A[3])
                     : "l"(a_ptr));
#else
        A[0] = s.w_qs[row0][sub * 8 + c];
        A[1] = s.w_qs[row1][sub * 8 + c];
        A[2] = s.w_qs[row0][sub * 8 + c + 4];
        A[3] = s.w_qs[row1][sub * 8 + c + 4];
#endif
        const int ls0 = s.w_ls[row0][sub];
        const int ls1 = s.w_ls[row1][sub];

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int tok_base = warp_c + n * 8;
            if (tok_base >= tile_cnt) break;
            int B0, B1;
#if __CUDA_ARCH__ >= 800
            {
                const int b_row = tok_base + (lane & 7);
                const int b_col = sub * 8 + ((lane >> 3) & 1) * 4;
                const int *b_ptr = &s.y_qs[b_row < tile_cnt ? b_row : 0][b_col];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
                             : "=r"(B0), "=r"(B1) : "l"(b_ptr));
            }
#else
            B0 = s.y_qs[tok_base + g][sub * 8 + c];
            B1 = s.y_qs[tok_base + g][sub * 8 + c + 4];
#endif
            int C[4] = {0, 0, 0, 0};
#if __CUDA_ARCH__ >= 800
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3])
                : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B0), "r"(B1));
#else
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int w0 = s.w_qs[row0][sub * 8 + kk];
                const int w1 = s.w_qs[row1][sub * 8 + kk];
                const int y0 = s.y_qs[tok_base + 2 * c + 0][sub * 8 + kk];
                const int y1 = s.y_qs[tok_base + 2 * c + 1][sub * 8 + kk];
                C[0] = __dp4a(w0, y0, C[0]);
                C[1] = __dp4a(w0, y1, C[1]);
                C[2] = __dp4a(w1, y0, C[2]);
                C[3] = __dp4a(w1, y1, C[3]);
            }
#endif
            const int t0 = tok_base + 2 * c;
            const int t1 = tok_base + 2 * c + 1;
            const float dB0 = s.y_d[t0][sub];
            const float dB1 = s.y_d[t1][sub];

            if constexpr (Kind == DualQuantKind::Iq3Xxs) {
                const int scale0 = 2 * ls0 + 1, scale1 = 2 * ls1 + 1;
                b_acc[n][0] = fmaf(dB0, float((scale0 * C[0]) / 2), b_acc[n][0]);
                b_acc[n][1] = fmaf(dB1, float((scale0 * C[1]) / 2), b_acc[n][1]);
                b_acc[n][2] = fmaf(dB0, float((scale1 * C[2]) / 2), b_acc[n][2]);
                b_acc[n][3] = fmaf(dB1, float((scale1 * C[3]) / 2), b_acc[n][3]);
            } else if constexpr (Kind == DualQuantKind::Iq3S || Kind == DualQuantKind::Iq4Xs) {
                const float f0 = float(ls0), f1 = float(ls1);
                b_acc[n][0] = fmaf(f0 * dB0, float(C[0]), b_acc[n][0]);
                b_acc[n][1] = fmaf(f0 * dB1, float(C[1]), b_acc[n][1]);
                b_acc[n][2] = fmaf(f1 * dB0, float(C[2]), b_acc[n][2]);
                b_acc[n][3] = fmaf(f1 * dB1, float(C[3]), b_acc[n][3]);
            } else if constexpr (Kind == DualQuantKind::Q4K || Kind == DualQuantKind::Q5K) {
                const float f0 = float(ls0), f1 = float(ls1);
                const float mA0 = s.w_min[row0][sub];
                const float mA1 = s.w_min[row1][sub];
                const float sB0 = s.y_s[t0][sub];
                const float sB1 = s.y_s[t1][sub];
                b_acc[n][0] = fmaf(f0 * dB0, float(C[0]), b_acc[n][0]);
                b_acc[n][1] = fmaf(f0 * dB1, float(C[1]), b_acc[n][1]);
                b_acc[n][2] = fmaf(f1 * dB0, float(C[2]), b_acc[n][2]);
                b_acc[n][3] = fmaf(f1 * dB1, float(C[3]), b_acc[n][3]);
                acc[n][0] = fmaf(-mA0, sB0, acc[n][0]);
                acc[n][1] = fmaf(-mA0, sB1, acc[n][1]);
                acc[n][2] = fmaf(-mA1, sB0, acc[n][2]);
                acc[n][3] = fmaf(-mA1, sB1, acc[n][3]);
            } else if constexpr (Kind == DualQuantKind::Q5_1) {
                const float sA0 = s.w_d_sub[row0][sub];
                const float sA1 = s.w_d_sub[row1][sub];
                const float mA0 = s.w_min[row0][sub];
                const float mA1 = s.w_min[row1][sub];
                const float sB0 = s.y_s[t0][sub];
                const float sB1 = s.y_s[t1][sub];
                acc[n][0] = fmaf(sA0 * dB0, float(C[0]), fmaf(-mA0, sB0, acc[n][0]));
                acc[n][1] = fmaf(sA0 * dB1, float(C[1]), fmaf(-mA0, sB1, acc[n][1]));
                acc[n][2] = fmaf(sA1 * dB0, float(C[2]), fmaf(-mA1, sB0, acc[n][2]));
                acc[n][3] = fmaf(sA1 * dB1, float(C[3]), fmaf(-mA1, sB1, acc[n][3]));
            } else if constexpr (Kind == DualQuantKind::Q8_0) {
                const float sA0 = s.w_d_sub[row0][sub];
                const float sA1 = s.w_d_sub[row1][sub];
                acc[n][0] = fmaf(sA0 * dB0, float(C[0]), acc[n][0]);
                acc[n][1] = fmaf(sA0 * dB1, float(C[1]), acc[n][1]);
                acc[n][2] = fmaf(sA1 * dB0, float(C[2]), acc[n][2]);
                acc[n][3] = fmaf(sA1 * dB1, float(C[3]), acc[n][3]);
            }
        }
    }
    if constexpr (Kind == DualQuantKind::Iq3Xxs || Kind == DualQuantKind::Iq3S ||
                  Kind == DualQuantKind::Iq4Xs || Kind == DualQuantKind::Q4K || Kind == DualQuantKind::Q5K) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            acc[n][0] = fmaf(d_row0, b_acc[n][0], acc[n][0]);
            acc[n][1] = fmaf(d_row0, b_acc[n][1], acc[n][1]);
            acc[n][2] = fmaf(d_row1, b_acc[n][2], acc[n][2]);
            acc[n][3] = fmaf(d_row1, b_acc[n][3], acc[n][3]);
        }
    }
}

__device__ __forceinline__ const char *resolve_dual_expert_ptr(
        const char *slot_base, const RingSegs &ring, size_t expert_bytes, int cap, int ring_loc_base, int loc) {
    if (loc < cap) return slot_base + size_t(loc) * expert_bytes;
    const int rank = loc - ring_loc_base;
    const char *base = ring.base[0];
    int first = ring.start[0];
    // Constant indices keep the by-value ring descriptors in parameter space.
    // A dynamic subscript forces each thread to copy both descriptors to a
    // 208-byte local stack frame before resolving the expert's segment.
    #pragma unroll
    for (int s = 1; s < kRingMaxSegs; ++s) {
        if (s < ring.count && rank >= ring.start[s]) {
            base = ring.base[s];
            first = ring.start[s];
        }
    }
    return base + size_t(rank - first) * expert_bytes;
}

// Fused Dual-Base Grouped Gate + Up + SwiGLU + Q8_1 Quantization (INT8 TensorCore MMA).
// Processes 2 row tiles (64 output rows) per CTA sharing a single y_qs activation load
// across all 4 MMA passes (gate0, up0, gate1, up1) — 2x less input_q8 DRAM traffic!
// Launch: grid((inner + 63) / 64, max_tiles), block(32, 8), dynamic smem = sizeof(DualMmaSmem).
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
    const int wy   = threadIdx.y;
    const int tid  = wy * 32 + lane;
    const int row_base0 = int(blockIdx.x) * (2 * kDualRowTile);
    const int row_base1 = row_base0 + kDualRowTile;
    const bool has_r1   = (row_base1 < rows_out);

    if (tid < kDualSuperTokens) {
        const int job = (tid < tile.count) ? sorted_jobs[tile.offset + tid] : -1;
        s.jobs[tid] = job;
        s.tokens[tid] = job < 0 ? -1 : job / top;
    }
    dual_init_quant_table<Kind>(s, tid);

    const char *g_base = resolve_dual_expert_ptr(gate_slots, gate_ring, expert_bytes, cap, ring_loc_base, loc);
    const char *u_base = resolve_dual_expert_ptr(up_slots,   up_ring,   expert_bytes, cap, ring_loc_base, loc);

    float gate_acc0[2][4]{}, up_acc0[2][4]{};
    float gate_acc1[2][4]{}, up_acc1[2][4]{};

    const int k_blocks_q8   = cols / 32;
    const int k_superblocks = (k_blocks_q8 + 7) / 8;
    constexpr bool NeedSum  = dual_need_sum(Kind);

    if (k_superblocks > 0) {
        dual_prefetch_weight_raw<Kind>(s, 0, g_base, row_bytes, row_base0, rows_out, 0, min(8, k_blocks_q8), tid);
    }

    for (int kbx = 0; kbx < k_superblocks; ++kbx) {
        const int valid_subs = min(8, k_blocks_q8 - kbx * 8);
        const int nxt_subs   = (kbx + 1 < k_superblocks) ? min(8, k_blocks_q8 - (kbx + 1) * 8) : 0;

        // 1. gate[rt=0, kbx] + load y[kbx] ONCE into SMEM; prefetch up[rt=0, kbx]
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        dual_prefetch_weight_raw<Kind>(s, 1, u_base, row_bytes, row_base0, rows_out, kbx, valid_subs, tid);
        dual_unpack_weight_superblock<Kind>(s, 0, g_base, row_bytes, row_base0, rows_out, kbx, valid_subs, tid);
        dual_load_act_superblock<true, NeedSum>(s, input_q8, tile.count, k_blocks_q8, kbx, tid);
        __syncthreads();
        dual_mma_superblock<Kind>(s, tile.count, gate_acc0);

        // 2. up[rt=0, kbx]; prefetch gate[rt=1, kbx] (or gate[rt=0, kbx+1])
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if (has_r1) {
            dual_prefetch_weight_raw<Kind>(s, 0, g_base, row_bytes, row_base1, rows_out, kbx, valid_subs, tid);
        } else if (kbx + 1 < k_superblocks) {
            dual_prefetch_weight_raw<Kind>(s, 0, g_base, row_bytes, row_base0, rows_out, kbx + 1, nxt_subs, tid);
        }
        dual_unpack_weight_superblock<Kind>(s, 1, u_base, row_bytes, row_base0, rows_out, kbx, valid_subs, tid);
        __syncthreads();
        dual_mma_superblock<Kind>(s, tile.count, up_acc0);

        if (has_r1) {
            // 3. gate[rt=1, kbx] reusing y[kbx]; prefetch up[rt=1, kbx]
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
            dual_prefetch_weight_raw<Kind>(s, 1, u_base, row_bytes, row_base1, rows_out, kbx, valid_subs, tid);
            dual_unpack_weight_superblock<Kind>(s, 0, g_base, row_bytes, row_base1, rows_out, kbx, valid_subs, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, tile.count, gate_acc1);

            // 4. up[rt=1, kbx] reusing y[kbx]; prefetch gate[rt=0, kbx+1]
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
            if (kbx + 1 < k_superblocks) {
                dual_prefetch_weight_raw<Kind>(s, 0, g_base, row_bytes, row_base0, rows_out, kbx + 1, nxt_subs, tid);
            }
            dual_unpack_weight_superblock<Kind>(s, 1, u_base, row_bytes, row_base1, rows_out, kbx, valid_subs, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, tile.count, up_acc1);
        }
    }

    const int warp_r = (wy >> 2) * 16;
    const int warp_c = (wy & 3) * 16;
    const int g = lane / 4;
    const int c = lane % 4;
    const int mid_blocks = rows_out / 32;

    constexpr int pitch = kDualRowTile + 1;
    static_assert(kDualSuperTokens * pitch <= kDualRowTile * kDualSramStride);
    auto *mid_f32 = reinterpret_cast<float (*)[pitch]>(s.w_qs);

    auto emit_tile = [&](int rb, int blk_idx, const float (&ga)[2][4], const float (&ua)[2][4]) {
        __syncthreads();
        if (warp_c < tile.count) {
            const int r0 = warp_r + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int t0 = warp_c + n * 8 + 2 * c;
                const int t1 = t0 + 1;
                if (t0 < tile.count) {
                    const float gv0 = ga[n][0], uv0 = ua[n][0];
                    const float gv2 = ga[n][2], uv2 = ua[n][2];
                    mid_f32[t0][r0] = (gv0 / (1.f + __expf(-gv0))) * uv0;
                    mid_f32[t0][r1] = (gv2 / (1.f + __expf(-gv2))) * uv2;
                }
                if (t1 < tile.count) {
                    const float gv1 = ga[n][1], uv1 = ua[n][1];
                    const float gv3 = ga[n][3], uv3 = ua[n][3];
                    mid_f32[t1][r0] = (gv1 / (1.f + __expf(-gv1))) * uv1;
                    mid_f32[t1][r1] = (gv3 / (1.f + __expf(-gv3))) * uv3;
                }
            }
        }
        __syncthreads();

        for (int tok = wy; tok < tile.count; tok += 8) {
            const int job = s.jobs[tok];
            const float val = (rb + lane < rows_out) ? mid_f32[tok][lane] : 0.f;
            float amax = fabsf(val), sum = val;
            #pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
                sum += __shfl_xor_sync(0xffffffffu, sum, step);
            }
            const float scale = amax * (1.f / 127.f);
            const float inv_s = amax == 0.f ? 0.f : (127.f / amax);
            auto &out_blk = mid_q8[size_t(job) * mid_blocks + blk_idx];
            out_blk.qs[lane] = int8_t(__float2int_rn(val * inv_s));
            if (lane == 0) {
                out_blk.ds = make_half2(scale, sum);
            }
        }
    };

    emit_tile(row_base0, int(blockIdx.x) * 2, gate_acc0, up_acc0);
    if (has_r1) emit_tile(row_base1, int(blockIdx.x) * 2 + 1, gate_acc1, up_acc1);
}

// Grouped Down-projection MMA with 4 row-tiles (128 output rows) per CTA sharing
// a single mid_q8 activation load — 4x less mid_q8 DRAM traffic & 4x fewer CTAs!
// Launch: grid((rows_out + 127) / 128, max_tiles), block(32, 8), dynamic smem = sizeof(DualMmaSmem).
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
    constexpr int kDownRowTiles = 4;
    const int row_base0 = int(blockIdx.x) * (kDownRowTiles * kDualRowTile);

    if (tid < kDualSuperTokens) {
        s.jobs[tid] = (tid < tile.count) ? sorted_jobs[tile.offset + tid] : -1;
    }
    dual_init_quant_table<Kind>(s, tid);

    const char *d_base = resolve_dual_expert_ptr(down_slots, down_ring, expert_bytes, cap, ring_loc_base, loc);

    float down_acc[kDownRowTiles][2][4]{};

    const int k_blocks_q8   = cols / 32;
    const int k_superblocks = (k_blocks_q8 + 7) / 8;
    constexpr bool NeedSum  = dual_need_sum(Kind);

    if (k_superblocks > 0) {
        dual_prefetch_weight_raw<Kind>(s, 0, d_base, row_bytes, row_base0, rows_out, 0, min(8, k_blocks_q8), tid);
    }

    int cur_stage = 0;
    for (int kbx = 0; kbx < k_superblocks; ++kbx) {
        const int valid_subs = min(8, k_blocks_q8 - kbx * 8);
        #pragma unroll
        for (int rt = 0; rt < kDownRowTiles; ++rt) {
            const int rb = row_base0 + rt * kDualRowTile;
            if (rb >= rows_out) break;
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();

            const int nxt_stage = cur_stage ^ 1;
            const int next_rb = row_base0 + (rt + 1) * kDualRowTile;
            if (rt + 1 < kDownRowTiles && next_rb < rows_out) {
                dual_prefetch_weight_raw<Kind>(s, nxt_stage, d_base, row_bytes, next_rb, rows_out, kbx, valid_subs, tid);
            } else if (kbx + 1 < k_superblocks) {
                const int nxt_subs = min(8, k_blocks_q8 - (kbx + 1) * 8);
                dual_prefetch_weight_raw<Kind>(s, nxt_stage, d_base, row_bytes, row_base0, rows_out, kbx + 1, nxt_subs, tid);
            }

            dual_unpack_weight_superblock<Kind>(s, cur_stage, d_base, row_bytes, rb, rows_out, kbx, valid_subs, tid);
            if (rt == 0) {
                dual_load_act_superblock<false, NeedSum>(s, mid_q8, tile.count, k_blocks_q8, kbx, tid);
            }
            __syncthreads();

            dual_mma_superblock<Kind>(s, tile.count, down_acc[rt]);
            cur_stage = nxt_stage;
        }
    }

    const int warp_r = (wy >> 2) * 16;
    const int warp_c = (wy & 3) * 16;
    const int g = lane / 4;
    const int c = lane % 4;
    constexpr int pitch = kDualRowTile + 1;
    static_assert(kDualSuperTokens * pitch <= kDualRowTile * kDualSramStride);
    auto *partials = reinterpret_cast<float (*)[pitch]>(s.w_qs);
    const int out_r0 = warp_r + g;
    const int out_r1 = out_r0 + 8;

    #pragma unroll
    for (int rt = 0; rt < kDownRowTiles; ++rt) {
        const int rb = row_base0 + rt * kDualRowTile;
        if (rb >= rows_out) break;
        __syncthreads();
        if (warp_c < tile.count) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int t0 = warp_c + n * 8 + 2 * c;
                const int t1 = t0 + 1;
                if (t0 < tile.count) {
                    partials[t0][out_r0] = down_acc[rt][n][0];
                    partials[t0][out_r1] = down_acc[rt][n][2];
                }
                if (t1 < tile.count) {
                    partials[t1][out_r0] = down_acc[rt][n][1];
                    partials[t1][out_r1] = down_acc[rt][n][3];
                }
            }
        }
        __syncthreads();
        for (int t = wy; t < tile.count; t += 8) {
            const int job = s.jobs[t];
            if (rb + lane < rows_out) {
                const int token = job / top;
                atomicAdd(&output[size_t(token) * rows_out + rb + lane], weights[job] * partials[t][lane]);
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

__global__ void copy_seeded_pair_d2d(
        const SeedCopy *__restrict__ copies, const int *__restrict__ count_ptr,
        int rank_lo, int rank_hi,
        const uint4 *__restrict__ ring0, uint4 *__restrict__ slot0, size_t stride0,
        const uint4 *__restrict__ ring1, uint4 *__restrict__ slot1, size_t stride1) {
    const int n = *count_ptr;
    if (n <= 0) return;
    const size_t total0 = size_t(n) * stride0;
    const size_t total1 = size_t(n) * stride1;
    const size_t step   = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total0 + total1; idx += step) {
        if (idx < total0) {
            const int c = int(idx / stride0);
            const auto cp = copies[c];
            if (cp.ring_rank < rank_lo || cp.ring_rank >= rank_hi) continue;
            const size_t off = idx % stride0;
            slot0[size_t(cp.dst_slot) * stride0 + off] = ring0[size_t(cp.ring_rank - rank_lo) * stride0 + off];
        } else {
            const size_t idx1 = idx - total0;
            const int c = int(idx1 / stride1);
            const auto cp = copies[c];
            if (cp.ring_rank < rank_lo || cp.ring_rank >= rank_hi) continue;
            const size_t off = idx1 % stride1;
            slot1[size_t(cp.dst_slot) * stride1 + off] = ring1[size_t(cp.ring_rank - rank_lo) * stride1 + off];
        }
    }
}

__global__ void copy_seeded_single_d2d(
        const SeedCopy *__restrict__ copies, const int *__restrict__ count_ptr,
        int rank_lo, int rank_hi,
        const uint4 *__restrict__ ring2, uint4 *__restrict__ slot2, size_t stride2) {
    const int n = *count_ptr;
    if (n <= 0) return;
    const size_t total2 = size_t(n) * stride2;
    const size_t step   = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total2; idx += step) {
        const int c = int(idx / stride2);
        const auto cp = copies[c];
        if (cp.ring_rank < rank_lo || cp.ring_rank >= rank_hi) continue;
        const size_t off = idx % stride2;
        slot2[size_t(cp.dst_slot) * stride2 + off] = ring2[size_t(cp.ring_rank - rank_lo) * stride2 + off];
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

__global__ void add_dual_shared(const float *__restrict__ routed, const float *__restrict__ shared,
                                float *__restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = routed[i] + shared[i];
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
