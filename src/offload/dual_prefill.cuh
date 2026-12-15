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
};

inline DualQuantKind classify_dual_quant(ggml_type type) {
    switch (type) {
    case GGML_TYPE_IQ3_XXS: return DualQuantKind::Iq3Xxs;
    case GGML_TYPE_IQ3_S:   return DualQuantKind::Iq3S;
    case GGML_TYPE_IQ4_XS:  return DualQuantKind::Iq4Xs;
    case GGML_TYPE_Q4_K:    return DualQuantKind::Q4K;
    default:                return DualQuantKind::Unsupported;
    }
}

// Single-block 256-thread histogram + prefix sum + flat M_TILE=32 tile map builder.
// Zero host synchronization: pads unused tail entries in `tiles[0..max_tiles-1]` with count=0.
__global__ void build_dual_buckets(const int *__restrict__ ids, int total_jobs, int max_tiles,
                                   int *__restrict__ cursors, DualTile *__restrict__ tiles) {
    __shared__ int counts[256];
    __shared__ int job_prefix[256];
    __shared__ int tile_prefix[256];

    const int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();

    for (int j = tid; j < total_jobs; j += 256) {
        const int e = ids[j];
        if (unsigned(e) < 256u) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    const int c = counts[tid];
    const int nt = (c + kDualSuperTokens - 1) / kDualSuperTokens;
    job_prefix[tid] = c;
    tile_prefix[tid] = nt;
    __syncthreads();

    for (int step = 1; step < 256; step <<= 1) {
        const int add_j = tid >= step ? job_prefix[tid - step] : 0;
        const int add_t = tid >= step ? tile_prefix[tid - step] : 0;
        __syncthreads();
        job_prefix[tid] += add_j;
        tile_prefix[tid] += add_t;
        __syncthreads();
    }

    const int job_start  = job_prefix[tid] - c;
    const int tile_start = tile_prefix[tid] - nt;
    const int total_tiles = tile_prefix[255];
    cursors[tid] = job_start;

    for (int t = 0; t < nt; ++t) {
        const int off = t * kDualSuperTokens;
        if (tile_start + t < max_tiles) {
            tiles[tile_start + t] = {tid, job_start + off, min(kDualSuperTokens, c - off)};
        }
    }
    for (int t = total_tiles + tid; t < max_tiles; t += 256) {
        tiles[t] = {0, 0, 0};
    }
}

__global__ void scatter_dual_jobs(const int *__restrict__ ids, int total_jobs,
                                  int *__restrict__ cursors, int *__restrict__ sorted_jobs) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total_jobs) return;
    const int e = ids[j];
    if (unsigned(e) < 256u) {
        const int pos = atomicAdd(&cursors[e], 1);
        sorted_jobs[pos] = j;
    }
}

struct DualMmaSmem {
    alignas(16) int      w_qs[kDualRowTile][kDualSramStride];
    alignas(16) int      y_qs[kDualTileTokens][kDualSramStride];
    alignas(16) uint32_t raw_blk[kDualRowTile][40];
    float w_d[kDualRowTile];
    int   w_ls[kDualRowTile][8];
    float w_min[kDualRowTile][8];
    float y_d[kDualTileTokens][8];
    float y_s[kDualTileTokens][8];
    int   jobs[kDualSuperTokens];
    int   tokens[kDualSuperTokens];
    unsigned grid[512];
};

__device__ __forceinline__ unsigned dual_signed_iq_word(unsigned magnitudes, unsigned nibble) {
    const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
    return (magnitudes ^ (bits * 255u)) + bits;
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_init_quant_table(DualMmaSmem &s, int tid) {
    if constexpr (Kind == DualQuantKind::Iq3Xxs) {
        // Every IQ3_XXS magnitude is even (including the 62 outlier).
        // Halving before the integer dot product removes one signed divide
        // and an add per accumulator; the scale expression below is exact.
        for (int k = tid; k < 256; k += 128) s.grid[k] = (iq3xxs_grid[k] >> 1) & 0x7f7f7f7fu;
    } else if constexpr (Kind == DualQuantKind::Iq3S) {
        for (int k = tid; k < 512; k += 128) s.grid[k] = iq3s_grid[k];
    }
}

template <DualQuantKind Kind>
__device__ __forceinline__ constexpr size_t dual_block_bytes() {
    if constexpr (Kind == DualQuantKind::Iq3Xxs) return sizeof(block_iq3_xxs);
    if constexpr (Kind == DualQuantKind::Iq3S)   return sizeof(block_iq3_s);
    if constexpr (Kind == DualQuantKind::Iq4Xs)  return sizeof(block_iq4_xs);
    return sizeof(block_q4_K);
}

template <DualQuantKind Kind>
__device__ __forceinline__ void dual_load_weight_superblock(
        DualMmaSmem &s, const char *w_base, size_t row_bytes, int row_base, int total_rows, int kbx, int tid) {
    // Stage 1: 16 contiguous threads per row perform coalesced 64-byte aligned burst loads into shared memory.
    // This eliminates narrow 2B/4B uncoalesced transactions over PCIe mapped host memory.
    constexpr size_t BlkBytes = dual_block_bytes<Kind>();
    constexpr int MaxWords = int((BlkBytes + 5) / 4);
    const int sub_lane = tid & 15;
    const int row_grp  = tid >> 4; // 0..7 (8 rows per iteration across 128 threads)
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int r = iter * 8 + row_grp;
        const int row = row_base + r;
        if (row < total_rows) {
            const char *src_ptr = w_base + size_t(row) * row_bytes + size_t(kbx) * BlkBytes;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(src_ptr);
            const unsigned skew = unsigned(addr & 3u);
            const int words = int((BlkBytes + skew + 3u) >> 2);
            const auto *aligned_src = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3));
            #pragma unroll
            for (int w = sub_lane; w < MaxWords; w += 16) {
                if (w < words) s.raw_blk[r][w] = aligned_src[w];
            }
        }
    }
    __syncthreads();

    // Stage 2: Unpack all 32 rows x 8 sub-blocks purely from shared memory.
    for (int idx = tid; idx < kDualRowTile * 8; idx += 128) {
        const int r   = idx / 8;
        const int sub = idx % 8;
        const int row = row_base + r;
        if (row >= total_rows) {
            if (sub == 0) s.w_d[r] = 0.f;
            s.w_ls[r][sub] = 0;
            if constexpr (Kind == DualQuantKind::Q4K) s.w_min[r][sub] = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) s.w_qs[r][sub * 8 + j] = 0;
            continue;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(w_base + size_t(row) * row_bytes + size_t(kbx) * BlkBytes);
        const char *blk_ptr = reinterpret_cast<const char *>(s.raw_blk[r]) + (addr & 3u);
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
        }
        // One aligned vector per half of the MMA fragment.
        auto *dst = reinterpret_cast<int4 *>(&s.w_qs[r][sub * 8]);
        dst[0] = make_int4(fragment[0], fragment[1], fragment[2], fragment[3]);
        dst[1] = make_int4(fragment[4], fragment[5], fragment[6], fragment[7]);
    }
}

template <bool BroadcastToken, bool NeedSum>
__device__ __forceinline__ void dual_load_act_superblock(
        DualMmaSmem &s, const block_q8_1 *input_q8, int job_base, int k_blocks_q8, int kbx, int tid) {
    for (int idx = tid; idx < kDualTileTokens * 8; idx += 128) {
        const int tok = idx / 8;
        const int sub = idx % 8;
        const int src_row = BroadcastToken ? s.tokens[job_base + tok] : s.jobs[job_base + tok];
        auto *dst = reinterpret_cast<int4 *>(&s.y_qs[tok][sub * 8]);
        if (src_row >= 0) {
            const block_q8_1 &b = input_q8[size_t(src_row) * k_blocks_q8 + kbx * 8 + sub];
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
        const DualMmaSmem &s, int tile_cnt, float (&acc)[2][4]) {
    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int warp_r = (wy / 2) * 16;
    const int warp_c = (wy % 2) * 16;
    if (warp_c >= tile_cnt) return;

    const int g = lane / 4;
    const int c = lane % 4;
    const int row0 = warp_r + g;
    const int row1 = warp_r + g + 8;
    const float d_row0 = s.w_d[row0];
    const float d_row1 = s.w_d[row1];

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
            const int B0 = s.y_qs[tok_base + g][sub * 8 + c];
            const int B1 = s.y_qs[tok_base + g][sub * 8 + c + 4];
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
                const int s00 = (scale0 * C[0]) / 2;
                const int s01 = (scale0 * C[1]) / 2;
                const int s10 = (scale1 * C[2]) / 2;
                const int s11 = (scale1 * C[3]) / 2;
                acc[n][0] += (d_row0 * dB0) * float(s00);
                acc[n][1] += (d_row0 * dB1) * float(s01);
                acc[n][2] += (d_row1 * dB0) * float(s10);
                acc[n][3] += (d_row1 * dB1) * float(s11);
            } else if constexpr (Kind == DualQuantKind::Iq3S || Kind == DualQuantKind::Iq4Xs) {
                const float sA0 = d_row0 * float(ls0);
                const float sA1 = d_row1 * float(ls1);
                acc[n][0] += (sA0 * dB0) * float(C[0]);
                acc[n][1] += (sA0 * dB1) * float(C[1]);
                acc[n][2] += (sA1 * dB0) * float(C[2]);
                acc[n][3] += (sA1 * dB1) * float(C[3]);
            } else if constexpr (Kind == DualQuantKind::Q4K) {
                const float sA0 = d_row0 * float(ls0);
                const float sA1 = d_row1 * float(ls1);
                const float mA0 = s.w_min[row0][sub];
                const float mA1 = s.w_min[row1][sub];
                const float sB0 = s.y_s[t0][sub];
                const float sB1 = s.y_s[t1][sub];
                acc[n][0] += (sA0 * dB0) * float(C[0]) - mA0 * sB0;
                acc[n][1] += (sA0 * dB1) * float(C[1]) - mA0 * sB1;
                acc[n][2] += (sA1 * dB0) * float(C[2]) - mA1 * sB0;
                acc[n][3] += (sA1 * dB1) * float(C[3]) - mA1 * sB1;
            }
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

// Fused Dual-Base Grouped Gate + Up + SwiGLU + Q8_1 Quantization (INT8 TensorCore MMA, kDualSuperTokens/CTA).
// Launch: grid(inner / 32, max_tiles), block(32, 4), dynamic smem = sizeof(DualMmaSmem).
template <DualQuantKind Kind>
__global__ __launch_bounds__(128, 2) void dual_gate_up_mma_q8(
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
    auto &s = *reinterpret_cast<DualMmaSmem *>(raw_smem);

    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int tid  = wy * 32 + lane;
    const int row_base = int(blockIdx.x) * kDualRowTile;

    for (int k = tid; k < kDualSuperTokens; k += 128) {
        s.jobs[k] = (k < tile.count) ? sorted_jobs[tile.offset + k] : -1;
        // All K blocks of a routed job read the same input token.
        s.tokens[k] = s.jobs[k] < 0 ? -1 : s.jobs[k] / top;
    }
    dual_init_quant_table<Kind>(s, tid);
    __syncthreads();

    const char *g_base = resolve_dual_expert_ptr(gate_slots, gate_ring, expert_bytes, cap, ring_loc_base, loc);
    const char *u_base = resolve_dual_expert_ptr(up_slots,   up_ring,   expert_bytes, cap, ring_loc_base, loc);

    float gate_acc[kDualSuperChunks][2][4]{};
    float up_acc[kDualSuperChunks][2][4]{};

    const int num_chunks    = (tile.count + kDualTileTokens - 1) / kDualTileTokens;
    const int k_superblocks = cols / 256;
    const int k_blocks_q8   = cols / 32;
    constexpr bool NeedSum  = (Kind == DualQuantKind::Q4K);

    if (num_chunks == 1) {
        for (int kbx = 0; kbx < k_superblocks; ++kbx) {
            dual_load_act_superblock<true, NeedSum>(s, input_q8, 0, k_blocks_q8, kbx, tid);
            dual_load_weight_superblock<Kind>(s, g_base, row_bytes, row_base, rows_out, kbx, tid);
            __syncthreads();

            dual_mma_superblock<Kind>(s, tile.count, gate_acc[0]);
            __syncthreads();

            dual_load_weight_superblock<Kind>(s, u_base, row_bytes, row_base, rows_out, kbx, tid);
            __syncthreads();

            dual_mma_superblock<Kind>(s, tile.count, up_acc[0]);
            __syncthreads();
        }
    } else {
        for (int kbx = 0; kbx < k_superblocks; ++kbx) {
            // Keep the second activation tile in shared memory across
            // gate and up. The weight unpack uses disjoint scratch space.
            static_assert(kDualSuperChunks == 2);
            const int tail = tile.count - kDualTileTokens;
            dual_load_act_superblock<true, NeedSum>(s, input_q8, 0, k_blocks_q8, kbx, tid);
            dual_load_weight_superblock<Kind>(s, g_base, row_bytes, row_base, rows_out, kbx, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, kDualTileTokens, gate_acc[0]);
            __syncthreads();
            dual_load_act_superblock<true, NeedSum>(s, input_q8, kDualTileTokens, k_blocks_q8, kbx, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, tail, gate_acc[1]);
            __syncthreads();
            dual_load_weight_superblock<Kind>(s, u_base, row_bytes, row_base, rows_out, kbx, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, tail, up_acc[1]);
            __syncthreads();
            dual_load_act_superblock<true, NeedSum>(s, input_q8, 0, k_blocks_q8, kbx, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, kDualTileTokens, up_acc[0]);
            __syncthreads();
        }
    }

    auto *mid_f32 = reinterpret_cast<float (*)[33]>(&s.w_qs[0][0]);
    const int warp_r = (wy / 2) * 16;
    const int warp_c = (wy % 2) * 16;
    const int g = lane / 4;
    const int c = lane % 4;
    const int r0 = warp_r + g;
    const int r1 = warp_r + g + 8;
    const int mid_blocks = rows_out / 32;

    #pragma unroll
    for (int ch = 0; ch < kDualSuperChunks; ++ch) {
        if (ch >= num_chunks) break;
        const int job_base = ch * kDualTileTokens;
        const int sub_cnt  = min(kDualTileTokens, tile.count - job_base);
        if (warp_c < sub_cnt) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int t0 = warp_c + n * 8 + 2 * c;
                const int t1 = t0 + 1;
                if (t0 < sub_cnt) {
                    const float gv0 = gate_acc[ch][n][0], uv0 = up_acc[ch][n][0];
                    const float gv2 = gate_acc[ch][n][2], uv2 = up_acc[ch][n][2];
                    mid_f32[t0][r0] = (gv0 / (1.f + expf(-gv0))) * uv0;
                    mid_f32[t0][r1] = (gv2 / (1.f + expf(-gv2))) * uv2;
                }
                if (t1 < sub_cnt) {
                    const float gv1 = gate_acc[ch][n][1], uv1 = up_acc[ch][n][1];
                    const float gv3 = gate_acc[ch][n][3], uv3 = up_acc[ch][n][3];
                    mid_f32[t1][r0] = (gv1 / (1.f + expf(-gv1))) * uv1;
                    mid_f32[t1][r1] = (gv3 / (1.f + expf(-gv3))) * uv3;
                }
            }
        }
        __syncthreads();

        for (int tok = wy; tok < sub_cnt; tok += 4) {
            const int job = s.jobs[job_base + tok];
            const float val = (row_base + lane < rows_out) ? mid_f32[tok][lane] : 0.f;
            float amax = fabsf(val), sum = val;
            #pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, step));
                sum += __shfl_xor_sync(0xffffffffu, sum, step);
            }
            const float scale = amax / 127.f;
            auto &out_blk = mid_q8[size_t(job) * mid_blocks + blockIdx.x];
            out_blk.qs[lane] = amax == 0.f ? 0 : int8_t(roundf(val / scale));
            if (lane == 0) {
                out_blk.ds = make_half2(scale, sum);
            }
        }
        __syncthreads();
    }
}

// Write each weighted expert contribution separately for the ordered reduction.
// Launch: grid((rows_out + 31) / 32, max_tiles), block(32, 4), dynamic smem = sizeof(DualMmaSmem).
template <DualQuantKind Kind>
__global__ __launch_bounds__(128, 3) void dual_down_mma(
        const char *__restrict__ down_slots, const RingSegs down_ring,
        int cols, int rows_out, size_t row_bytes, size_t expert_bytes,
        int cap, int loc_lo, int loc_hi, int ring_loc_base,
        const int *__restrict__ dual_loc, const block_q8_1 *__restrict__ mid_q8,
        const DualTile *__restrict__ tiles, const int *__restrict__ sorted_jobs,
        const float *__restrict__ weights, float *__restrict__ output) {
    const DualTile tile = tiles[blockIdx.y];
    if (tile.count <= 0) return;
    const int loc = dual_loc[tile.expert];
    if (loc < loc_lo || loc >= loc_hi) return;

    extern __shared__ char raw_smem[];
    auto &s = *reinterpret_cast<DualMmaSmem *>(raw_smem);

    const int lane = threadIdx.x;
    const int wy   = threadIdx.y;
    const int tid  = wy * 32 + lane;
    const int row_base = int(blockIdx.x) * kDualRowTile;

    for (int k = tid; k < kDualSuperTokens; k += 128) {
        s.jobs[k] = (k < tile.count) ? sorted_jobs[tile.offset + k] : -1;
    }
    dual_init_quant_table<Kind>(s, tid);
    __syncthreads();

    const char *d_base = resolve_dual_expert_ptr(down_slots, down_ring, expert_bytes, cap, ring_loc_base, loc);

    float down_acc[kDualSuperChunks][2][4]{};

    const int num_chunks    = (tile.count + kDualTileTokens - 1) / kDualTileTokens;
    const int k_superblocks = cols / 256;
    const int k_blocks_q8   = cols / 32;
    constexpr bool NeedSum  = (Kind == DualQuantKind::Q4K);

    for (int kbx = 0; kbx < k_superblocks; ++kbx) {
        dual_load_weight_superblock<Kind>(s, d_base, row_bytes, row_base, rows_out, kbx, tid);
        #pragma unroll
        for (int ch = 0; ch < kDualSuperChunks; ++ch) {
            if (ch >= num_chunks) break;
            const int job_base = ch * kDualTileTokens;
            const int sub_cnt  = min(kDualTileTokens, tile.count - job_base);
            dual_load_act_superblock<false, NeedSum>(s, mid_q8, job_base, k_blocks_q8, kbx, tid);
            __syncthreads();
            dual_mma_superblock<Kind>(s, sub_cnt, down_acc[ch]);
            __syncthreads();
        }
    }

    const int warp_r = (wy / 2) * 16;
    const int warp_c = (wy % 2) * 16;
    const int g = lane / 4;
    const int c = lane % 4;
    // Reuse the consumed weights to transpose the tensor-core registers.
    // Each warp then stores a full contiguous row for one routed job.
    constexpr int pitch = kDualRowTile + 1;
    static_assert(kDualSuperTokens * pitch <= kDualRowTile * kDualSramStride);
    auto *partials = reinterpret_cast<float (*)[pitch]>(s.w_qs);
    const int out_r0 = warp_r + g;
    const int out_r1 = out_r0 + 8;

    #pragma unroll
    for (int ch = 0; ch < kDualSuperChunks; ++ch) {
        if (ch >= num_chunks) break;
        const int job_base = ch * kDualTileTokens;
        const int sub_cnt  = min(kDualTileTokens, tile.count - job_base);
        if (warp_c >= sub_cnt) continue;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int t0 = warp_c + n * 8 + 2 * c;
            const int t1 = t0 + 1;
            if (t0 < sub_cnt) {
                partials[job_base + t0][out_r0] = down_acc[ch][n][0];
                partials[job_base + t0][out_r1] = down_acc[ch][n][2];
            }
            if (t1 < sub_cnt) {
                partials[job_base + t1][out_r0] = down_acc[ch][n][1];
                partials[job_base + t1][out_r1] = down_acc[ch][n][3];
            }
        }
    }
    __syncthreads();
    for (int t = wy; t < tile.count; t += 4) {
        const int job = s.jobs[t];
        if (row_base + lane < rows_out)
            output[size_t(job) * rows_out + row_base + lane] = weights[job] * partials[t][lane];
    }
}

// Trailing-32-token decode-cache seeding planner (100% GPU-resident, zero host stall).
// Ranks uncached experts activated in the last `min(32, rows)` tokens by count (ties by recency),
// pairs them with cold slots unused in the trailing window, and emits D2D copy descriptors
// without mutating `dual_loc` while `gate/up/down` are still reading the current layout.
__global__ void plan_trailing_seed_gpu(
        CacheState cache, const int *__restrict__ dual_loc, int cap,
        const int *__restrict__ ids, int rows, int top,
        SeedCopy *__restrict__ out_copies, int *__restrict__ out_count, int *__restrict__ tail_votes_out) {
    __shared__ int votes[256];
    __shared__ int last_pos[256];
    __shared__ int requests[256];
    __shared__ int victims[256];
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
    for (int j = first_job + e; j < total_jobs; j += 256) {
        const int id = ids[j];
        if (unsigned(id) < 256u) {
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
        rank_cache_256(key, e, misses, loads, requests, victims);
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
