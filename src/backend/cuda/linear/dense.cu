#include <cublas_v2.h>
#include "runtime/performance_policy.hpp"
#include "dense.hpp"
#include <deque>
#include "backend/cuda/kernel_probe.cuh"
#include "backend/cuda/dispatch.hpp"
#include "q6_compact.cuh"
#include "q8_long.cuh"
#include "dense_int8.cuh"
#include "dense_int8_tma.cuh"
#include "dense_bf16_mma.cuh"
#include "dense_hc_int8.cuh"
#include "dense_hc_fused.cuh"
#include "q80p_head.cuh"
#include "offload/registered_weights.hpp"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/vecdotq.cuh"

namespace qwenedge::native {
namespace {
void require_cuda(Tensor *, int, int, void *) { GGML_ABORT("Q6 projection requires CUDA"); }

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// AF4G64: each group has eight 32-bit words of low/high nibbles,
// followed by BF16 scale and offset. Eight lanes share one group.
// Keep the contribution of the affine offset in the same Q8 domain.
template<int Tokens, bool CacheX>
__global__ void af4_rows(const uint32_t *__restrict__ weights, const block_q8_1 *__restrict__ x,
                         float *__restrict__ out, int groups, int rows, int tokens) {
    extern __shared__ int x_smem[];
    const int first = int(blockIdx.y) * Tokens;
    const int count = min(Tokens, tokens - first);
    const block_q8_1 *x_src = x + size_t(first) * groups * 2;
    if constexpr (CacheX) {
        const int total_words = count * groups * 2 * int(sizeof(block_q8_1) / sizeof(int));
        const int vec4_n = total_words >> 2;
        const auto *src4 = reinterpret_cast<const int4 *>(x_src);
        auto *dst4 = reinterpret_cast<int4 *>(x_smem);
        for (int i = int(threadIdx.x); i < vec4_n; i += int(blockDim.x)) dst4[i] = src4[i];
        for (int i = (vec4_n << 2) + int(threadIdx.x); i < total_words; i += int(blockDim.x))
            x_smem[i] = reinterpret_cast<const int *>(x_src)[i];
        __syncthreads();
    }
    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    if (row >= rows) return;
    const int lane = int(threadIdx.x) & 31, pair = 2 * (lane & 3);
    const int sub_blk = (lane & 7) >> 2;
    const auto *x_use = CacheX ? reinterpret_cast<const block_q8_1 *>(x_smem) : x_src;
    float sum[Tokens]{};
    for (int g = lane >> 3; g < groups; g += 4) {
        const auto *group = weights + (size_t(row) * groups + g) * 9;
        const uint32_t meta = __ldg(group + 8), bits = __ldg(group + (lane & 7));
        const float scale = __uint_as_float(meta << 16);
        const float bias = __uint_as_float(meta & 0xffff0000u);
        const int lo = bits & 0x0f0f0f0f, hi = (bits >> 4) & 0x0f0f0f0f;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= count) break;
            const auto &a = x_use[(t * groups + g) * 2 + sub_blk];
            const int u = get_int_b4(a.qs, pair), v = get_int_b4(a.qs, pair + 1);
            const int dot = __dp4a(hi, v, __dp4a(lo, u, 0));
            const int total = __dp4a(0x01010101, v, __dp4a(0x01010101, u, 0));
            sum[t] += __low2float(a.ds) * (scale * dot + bias * total);
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (t >= count) break;
        const float v = warp_reduce_sum<32>(sum[t]);
        if (!lane) out[size_t(first + t) * rows + row] = v;
    }
}

// Tensor-Core m16n8k32 INT8 kernel for AF4G64 weights x block_q8_1 activations.
// Zero weight repacking, zero extra VRAM; SplitK = 4 (128 threads/CTA, 16 output rows x up to 8 tokens).
template<int Tokens>
__global__ void __launch_bounds__(128, 6) af4_rows_tc(
        const uint32_t *__restrict__ weights, const block_q8_1 *__restrict__ x,
        float *__restrict__ out, int groups, int rows, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;
    const int row0  = int(blockIdx.x) * 16;
    const int r0    = row0 + gid;
    const int r1    = r0 + 8;
    const int first = int(blockIdx.y) * Tokens;
    const int count = min(Tokens, tokens - first);

    const uint32_t *w0_base = (r0 < rows) ? (weights + size_t(r0) * size_t(groups) * 9) : nullptr;
    const uint32_t *w1_base = (r1 < rows) ? (weights + size_t(r1) * size_t(groups) * 9) : nullptr;
    const block_q8_1 *x_base = x + size_t(first) * size_t(groups) * 2;

    const int w_off_lo = (t4 >> 1);
    const int w_off_hi = 2 + (t4 >> 1);
    const int shift    = (t4 & 1) * 4;
    const int c0       = t4 * 2;
    const int c1       = c0 + 1;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int g = warp; g < groups; g += 4) {
        const uint32_t *g0 = w0_base ? (w0_base + size_t(g) * 9) : nullptr;
        const uint32_t *g1 = w1_base ? (w1_base + size_t(g) * 9) : nullptr;
        const uint32_t meta0 = g0 ? __ldg(g0 + 8) : 0u;
        const uint32_t meta1 = g1 ? __ldg(g1 + 8) : 0u;
        const float sc0   = __uint_as_float(meta0 << 16);
        const float bias0 = __uint_as_float(meta0 & 0xffff0000u);
        const float sc1   = __uint_as_float(meta1 << 16);
        const float bias1 = __uint_as_float(meta1 & 0xffff0000u);

#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int sbo = sb * 4;
            const int a0 = g0 ? int((__ldg(g0 + sbo + w_off_lo) >> shift) & 0x0f0f0f0fu) : 0;
            const int a1 = g1 ? int((__ldg(g1 + sbo + w_off_lo) >> shift) & 0x0f0f0f0fu) : 0;
            const int a2 = g0 ? int((__ldg(g0 + sbo + w_off_hi) >> shift) & 0x0f0f0f0fu) : 0;
            const int a3 = g1 ? int((__ldg(g1 + sbo + w_off_hi) >> shift) & 0x0f0f0f0fu) : 0;

            int b0 = 0, b1 = 0;
            if (gid < count) {
                const block_q8_1 &xb = x_base[(size_t(gid) * groups + g) * 2 + sb];
                b0 = get_int_b4(xb.qs, t4);
                b1 = get_int_b4(xb.qs, 4 + t4);
            }
            int32_t cd[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+r"(cd[0]), "+r"(cd[1]), "+r"(cd[2]), "+r"(cd[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            if (c0 < count) {
                const float2 ds0 = __half22float2(__ldg(&x_base[(size_t(c0) * groups + g) * 2 + sb].ds));
                acc[0] = fmaf(float(cd[0]), sc0 * ds0.x, fmaf(bias0, ds0.y, acc[0]));
                acc[2] = fmaf(float(cd[2]), sc1 * ds0.x, fmaf(bias1, ds0.y, acc[2]));
            }
            if (c1 < count) {
                const float2 ds1 = __half22float2(__ldg(&x_base[(size_t(c1) * groups + g) * 2 + sb].ds));
                acc[1] = fmaf(float(cd[1]), sc0 * ds1.x, fmaf(bias0, ds1.y, acc[1]));
                acc[3] = fmaf(float(cd[3]), sc1 * ds1.x, fmaf(bias1, ds1.y, acc[3]));
            }
        }
    }

    __shared__ float s_red[4][16][8];
    s_red[warp][gid    ][c0] = acc[0];
    s_red[warp][gid    ][c1] = acc[1];
    s_red[warp][gid + 8][c0] = acc[2];
    s_red[warp][gid + 8][c1] = acc[3];
    __syncthreads();

    const int lr = tid >> 3;
    const int lt = tid & 7;
    const int gr = row0 + lr;
    if (lt < count && gr < rows) {
        out[size_t(first + lt) * rows + gr] =
            s_red[0][lr][lt] + s_red[1][lr][lt] + s_red[2][lr][lt] + s_red[3][lr][lt];
    }
#else
    (void)weights; (void)x; (void)out; (void)groups; (void)rows; (void)tokens;
#endif
}

// Double-buffered cp.async 128-bit weight staging Q8_0 decode kernel.
// Eliminates unaligned 2-byte global loads, hides GDDR7 latency, and uses 4 warps/CTA
// for near-100% SM wave utilization across 170 SMs (RTX 5090) and 128 SMs (RTX 4090).
template<int Tokens>
__global__ void __launch_bounds__(128, 4) q8_staged_rows(
        const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
        float *__restrict__ out, int blocks, int rows) {
    constexpr int Warps = 4;
    constexpr int TileB = 16; // 16 * 34 B = 544 B = 34 uint4 per row (16B aligned! Works for H=2048, 2560, 4096, 6144, 8192, 10240!)
    constexpr int RowU4 = (TileB * sizeof(block_q8_0)) / 16; // 34
    constexpr int TileU4 = Warps * RowU4; // 136 uint4 per buffer (2176 B)

    __shared__ alignas(16) uint4 w_buf[2][TileU4];
    __shared__ alignas(16) block_q8_1 x_tile[Tokens * TileB];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pair = 2 * (lane & 3);
    const int row0 = int(blockIdx.x) * Warps;
    const int my_row = row0 + warp;

    auto issue_w_tile = [&](int buf_idx, int b0) {
        const size_t tile_off_b = size_t(b0);
        uint4 *dst = w_buf[buf_idx];
#pragma unroll
        for (int idx = tid; idx < TileU4; idx += 128) {
            const int r = idx / RowU4;
            const int c = idx % RowU4;
            const int gr = row0 + r;
            if (gr < rows) {
                const auto *src = reinterpret_cast<const uint4 *>(w + size_t(gr) * blocks + tile_off_b) + c;
#if __CUDA_ARCH__ >= 800
                const unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(dst + idx));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(src) : "memory");
#else
                dst[idx] = *src;
#endif
            }
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };

    float sum[Tokens]{};
    const int num_tiles = blocks / TileB;
    if (num_tiles > 0) issue_w_tile(0, 0);

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int b0 = tile * TileB;
        const int cur = tile & 1;
        // Load Tokens * TileB block_q8_1 into x_tile while cp.async fetches weights.
        constexpr int x_words = (Tokens * TileB * int(sizeof(block_q8_1))) / int(sizeof(int));
        const int x_w_per_tok = (TileB * int(sizeof(block_q8_1))) / int(sizeof(int));
        auto *x_dst = reinterpret_cast<int *>(x_tile);
        for (int i = tid; i < x_words; i += 128) {
            const int t = i / x_w_per_tok;
            const int off = i % x_w_per_tok;
            x_dst[i] = reinterpret_cast<const int *>(x + size_t(t) * blocks + b0)[off];
        }
        if (tile + 1 < num_tiles) issue_w_tile(cur ^ 1, b0 + TileB);
#if __CUDA_ARCH__ >= 800
        if (tile + 1 < num_tiles)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();

        if (my_row < rows) {
            const auto *wb = reinterpret_cast<const block_q8_0 *>(w_buf[cur] + warp * RowU4);
#pragma unroll
            for (int i = lane >> 2; i < TileB; i += 8) {
                const auto &weight = wb[i];
                int v[2] = {get_int_b2(weight.qs, pair), get_int_b2(weight.qs, pair + 1)};
                const float d = __half2float(weight.d);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const auto &q = x_tile[t * TileB + i];
                    int u[2] = {get_int_b4(q.qs, pair), get_int_b4(q.qs, pair + 1)};
                    sum[t] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2float(q.ds));
                }
            }
        }
        __syncthreads();
    }

    if (my_row < rows) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float value = warp_reduce_sum<32>(sum[t]);
            if (!lane) out[size_t(t) * rows + my_row] = value;
        }
    }
}

// Branchless 2-block-pair K-ILP Q8_0 x Q8_1 matvec:
// Preserves full CTA occupancy (1 row/warp) while eliminating warp divergence on
// 34-byte block_q8_0 alignment: even block uses 3x LDG.32 + funnelshift, odd block
// uses 2x aligned LDG.32 with zero shifts, and both blocks overlap in flight.
template<int Tokens>
__global__ void q8_small_rows(const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
                              float *__restrict__ out, int blocks, int rows) {
    extern __shared__ int input_words[];
    constexpr int words = sizeof(block_q8_1) / sizeof(int);
    const int total_w = blocks * Tokens * words;
    const int vec4_n = total_w >> 2;
    const auto *src4 = reinterpret_cast<const int4 *>(x);
    auto *dst4 = reinterpret_cast<int4 *>(input_words);
    for (int i = int(threadIdx.x); i < vec4_n; i += int(blockDim.x)) dst4[i] = src4[i];
    for (int i = (vec4_n << 2) + int(threadIdx.x); i < total_w; i += int(blockDim.x))
        input_words[i] = reinterpret_cast<const int *>(x)[i];
    __syncthreads();

    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);
    if (row >= rows) return;
    const int lane = int(threadIdx.x) & 31;
    const int pair = 2 * (lane & 3);
    const auto *input = reinterpret_cast<const block_q8_1 *>(input_words);
    const block_q8_0 *wrow = w + size_t(row) * blocks;
    float sum[Tokens]{};

    const bool even_base = ((reinterpret_cast<uintptr_t>(wrow) & 2) == 0);
    if (even_base && (blocks & 1) == 0) {
        for (int i = (lane >> 2) * 2; i < blocks; i += 16) {
            const auto &w0 = wrow[i];
            const auto &w1 = wrow[i + 1];
            const float d0 = __half2float(w0.d);
            const float d1 = __half2float(w1.d);
            // w0.qs is at 2 mod 4 (3x aligned uint32 + funnelshift); w1.qs is at 0 mod 4 (2x aligned uint32).
            const uint32_t *p0 = reinterpret_cast<const uint32_t *>(reinterpret_cast<uintptr_t>(w0.qs + pair * 4) - 2);
            const uint32_t a0 = __ldg(p0), b0 = __ldg(p0 + 1), c0 = __ldg(p0 + 2);
            const int v0_0 = int(__funnelshift_r(a0, b0, 16));
            const int v0_1 = int(__funnelshift_r(b0, c0, 16));
            const uint32_t *p1 = reinterpret_cast<const uint32_t *>(w1.qs + pair * 4);
            const int v1_0 = int(__ldg(p1));
            const int v1_1 = int(__ldg(p1 + 1));
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const auto &q0 = input[t * blocks + i];
                const int u0_0 = get_int_b4(q0.qs, pair);
                const int u0_1 = get_int_b4(q0.qs, pair + 1);
                const int dp0 = __dp4a(v0_0, u0_0, __dp4a(v0_1, u0_1, 0));
                sum[t] += float(dp0) * (d0 * __low2float(q0.ds));

                const auto &q1 = input[t * blocks + i + 1];
                const int u1_0 = get_int_b4(q1.qs, pair);
                const int u1_1 = get_int_b4(q1.qs, pair + 1);
                const int dp1 = __dp4a(v1_0, u1_0, __dp4a(v1_1, u1_1, 0));
                sum[t] += float(dp1) * (d1 * __low2float(q1.ds));
            }
        }
    } else {
        for (int i = lane >> 2; i < blocks; i += 8) {
            const auto &weight = wrow[i];
            int v[2] = {get_int_b2(weight.qs, pair), get_int_b2(weight.qs, pair + 1)};
            const float d = __half2float(weight.d);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const auto &q = input[t * blocks + i];
                int u[2] = {get_int_b4(q.qs, pair), get_int_b4(q.qs, pair + 1)};
                sum[t] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2float(q.ds));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float value = warp_reduce_sum<32>(sum[t]);
        if (!lane) out[size_t(t) * rows + row] = value;
    }
}

// The HC low rank is 256. All eight Q8 blocks of one output row
// fit in a subwarp. Consume four branches while the scores are local.
template<int Tokens, bool Pack>
__global__ void __launch_bounds__(Pack ? 1024 : 128) mix_hc_rows(const block_q8_0 *w, const block_q8_1 *x, const float *normalized, float *out) {
    constexpr int hidden = 2048, blocks = 8, features = Pack ? 32 : 4, branches = 4;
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
        const float value = .25f * sum;
        out[t * hidden + col] = value;
        if constexpr (Pack) {
            // A full warp owns one contiguous activation block. Round exactly
            // as in standard_quant for the shared FFN and narrow routed batches.
            const float maximum = warp_reduce_max<32>(fabsf(value));
            const float scale = __fdividef(maximum, 127.f);
            const float total = warp_reduce_sum<32>(value);
            auto *packed = reinterpret_cast<block_q8_1 *>(out + Tokens * hidden);
            auto &dst = packed[(t * hidden + col) / 32];
            dst.qs[col % 32] = maximum == 0.f ? 0 : int8_t(roundf(__fdividef(value, scale)));
            if (col % 32 == 0) dst.ds = make_half2(scale, total);
            if constexpr (Tokens > 4) {
                // Wider routed batches use pack_rows' precise division. Reuse
                // the warp reductions without changing either branch's rounding.
                auto &routed = packed[(Tokens * hidden + t * hidden + col) / 32];
                const float d = maximum / 127.f;
                routed.qs[col % 32] = maximum == 0.f ? 0 : int8_t(roundf(value / d));
                if (col % 32 == 0) routed.ds = make_half2(d, total);
            }
        }
    }
}
// H=2560, rank=320 (10 Q8_0 blocks per row) fused HC up + sigmoid + weighted branch mix + optional Q8_1 pack.
template<int Tokens, bool Pack>
__global__ void __launch_bounds__(Pack ? 512 : 256) mix_hc_rows_2560(
        const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
        const float *__restrict__ normalized, float *__restrict__ out) {
    constexpr int hidden = 2560, blocks = 10, features = Pack ? 32 : 4, branches = 4;
    constexpr int words = features * blocks * sizeof(block_q8_0) / sizeof(uint4); // 85 (Pack=0) or 680 (Pack=1)
    __shared__ alignas(16) uint4 tile[branches][words];
    __shared__ float gate[Tokens][branches][features];
    const int tid = int(threadIdx.x), first = int(blockIdx.x) * features;
    for (int k = tid; k < branches * words; k += int(blockDim.x)) {
        const auto *base = reinterpret_cast<const uint4 *>(w + (size_t(k / words) * hidden + first) * blocks);
        tile[k / words][k % words] = base[k % words];
    }
    __syncthreads();

    constexpr int sub_f = Pack ? 8 : 4;
    constexpr int reps = features / sub_f;
    const int b = tid / (sub_f * 16);
    const int f0 = (tid / 16) % sub_f;
    const int lane = tid & 15;
    const auto *b_rows = reinterpret_cast<const block_q8_0 *>(tile[b]);
#pragma unroll
    for (int rep = 0; rep < reps; ++rep) {
        const int f = rep * sub_f + f0;
        int weights[8];
        float scale = 0.f;
        if (lane < blocks) {
            const auto &row = b_rows[f * blocks + lane];
#pragma unroll
            for (int j = 0; j < 8; ++j) weights[j] = get_int_b2(row.qs, j);
            scale = __half2float(row.d);
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float part = 0.f;
            if (lane < blocks) {
                const auto &a = x[t * blocks + lane];
                int dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = __dp4a(weights[j], get_int_b4(a.qs, j), dot);
                part = dot * (scale * __low2float(a.ds));
            }
            const float score = warp_reduce_sum<16>(part);
            if (!lane) gate[t][b][f] = 1.f / (1.f + expf(-score));
        }
    }
    __syncthreads();
    if (tid < features * Tokens) {
        const int t = tid / features, f = tid % features, col = first + f;
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < branches; ++j)
            sum = fmaf(normalized[(t * branches + j) * hidden + col], gate[t][j][f], sum);
        const float value = 0.25f * sum;
        out[t * hidden + col] = value;
        if constexpr (Pack) {
            const float maximum = warp_reduce_max<32>(fabsf(value));
            const float scale = __fdividef(maximum, 127.f);
            const float total = warp_reduce_sum<32>(value);
            auto *packed = reinterpret_cast<block_q8_1 *>(out + Tokens * hidden);
            auto &dst = packed[(t * hidden + col) / 32];
            dst.qs[col & 31] = maximum == 0.f ? 0 : int8_t(roundf(__fdividef(value, scale)));
            if ((col & 31) == 0) dst.ds = make_half2(scale, total);
            if constexpr (Tokens > 4) {
                auto &routed = packed[(Tokens * hidden + t * hidden + col) / 32];
                const float d = maximum / 127.f;
                routed.qs[col & 31] = maximum == 0.f ? 0 : int8_t(roundf(value / d));
                if ((col & 31) == 0) routed.ds = make_half2(d, total);
            }
        }
    }
}

void launch_hc_mix(Tensor *out, cudaStream_t stream, void *) {
    const int hidden = int(out->src[2]->ne[0]);
    const bool pack = out->ne[0] > hidden;
    auto run = [&]<int T>() {
        auto *w = static_cast<const block_q8_0 *>(out->src[0]->data);
        auto *x = static_cast<const block_q8_1 *>(out->src[1]->data);
        auto *norm = static_cast<const float *>(out->src[2]->data);
        auto *dst = static_cast<float *>(out->data);
        if (hidden == 2560) {
            if (pack)
                mix_hc_rows_2560<T, true><<<80, 512, 0, stream>>>(w, x, norm, dst);
            else
                mix_hc_rows_2560<T, false><<<640, 256, 0, stream>>>(w, x, norm, dst);
        } else {
            if (pack)
                mix_hc_rows<T, true><<<64, 1024, 0, stream>>>(w, x, norm, dst);
            else
                mix_hc_rows<T, false><<<512, 128, 0, stream>>>(w, x, norm, dst);
        }
    };
    switch (out->ne[1]) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    case 5: run.template operator()<5>(); break;
    case 6: run.template operator()<6>(); break;
    case 7: run.template operator()<7>(); break;
    case 8: run.template operator()<8>(); break;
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
    const int blocks = int(weight->ne[0] / 32), rows = int(weight->ne[1]), total_nt = int(out->ne[1]);
    const auto *w_ptr = static_cast<const block_q8_0 *>(weight->data);
    const auto *x_base = static_cast<const block_q8_1 *>(out->src[1]->data);
    auto *y_base = static_cast<float *>(out->data);
    for (int t0 = 0; t0 < total_nt; t0 += 8) {
        const int nt = std::min(8, total_nt - t0);
        const auto *x_ptr = x_base + size_t(t0) * blocks;
        auto *y_ptr = y_base + size_t(t0) * rows;
        auto launch = [&]<int N>() {
            const size_t shared = size_t(N) * blocks * sizeof(block_q8_1);
            if (shared <= 49152) {
                const int threads = rows <= 512 ? 64 : rows < 2048 ? 128 : 256;
                const int per_block = threads / 32;
                q8_small_rows<N><<<(rows + per_block - 1) / per_block, threads, shared, stream>>>(
                    w_ptr, x_ptr, y_ptr, blocks, rows);
            } else {
                q8_staged_rows<N><<<(rows + 3) / 4, 128, 0, stream>>>(
                    w_ptr, x_ptr, y_ptr, blocks, rows);
            }
        };
        switch (nt) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
        default: GGML_ABORT("Unsupported Q8 verification row count");
        }
    }
    check(cudaPeekAtLastError());
}

__device__ __forceinline__ int q6_word(const block_q6_K &w, int sub, int word) {
    const int pos = sub * 16 + word * 4;
    const unsigned low = raw_q6::u32_a2(w.ql, ((pos / 128) * 64 + pos % 64) / 4);
    const unsigned high = raw_q6::u32_a2(w.qh, ((pos / 128) * 32 + pos % 32) / 4);
    const unsigned q = ((low >> ((pos % 128 >= 64) ? 4 : 0)) & 0x0f0f0f0fu) |
                       (((high >> (2 * ((pos % 128) / 32))) << 4) & 0x30303030u);
    return int((q + 0x60606060u) ^ 0x80808080u);
}

// Every 16-element Q6 subgroup has its own original signed scale. Integer
// MMA evaluates that subgroup exactly; floating-point scaling follows it.
__global__ void q6_mma_rows(const block_q6_K *weights, const block_q8_1 *x, float *out,
                            int rows, int tokens, const int *indices) {
#if __CUDA_ARCH__ >= 800
    constexpr int Warps = 8, blocks = 8;
    const int lane = threadIdx.x & 31, group = lane / 4, col = 2 * (lane & 3);
    const int warp = threadIdx.x / 32, first = blockIdx.x * 16;
    constexpr int row_words = blocks * sizeof(block_q6_K) / sizeof(uint4);
    __shared__ uint4 packed[16 * row_words];
    for (int i = threadIdx.x; i < 16 * row_words; i += blockDim.x) {
        const auto *row = weights + size_t(indices[first + i / row_words]) * blocks;
        const auto *source = reinterpret_cast<const uint4 *>(row) + i % row_words;
        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(packed + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(source) : "memory");
    }
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const auto *w = reinterpret_cast<const block_q6_K *>(packed);
    float accum[4]{};
    for (int k = warp; k < blocks * 16; k += Warps) {
        const int b6 = k / 16, sub = k % 16, offset = lane & 3;
        const auto &a0 = w[group * blocks + b6];
        const auto &a1 = w[(group + 8) * blocks + b6];
        const int aa0 = q6_word(a0, sub, offset), aa1 = q6_word(a1, sub, offset);
        const auto &b = x[(group < tokens ? group : 0) * blocks * 8 + k / 2];
        const int bb = group < tokens ? get_int_b4(b.qs, (sub & 1) * 4 + offset) : 0;
        int dot[4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
                     : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3])
                     : "r"(aa0), "r"(aa1), "r"(bb));
        const float d0 = __half2float(a0.d) * a0.scales[sub], d1 = __half2float(a1.d) * a1.scales[sub];
        const float scale = group < tokens ? __low2float(b.ds) : 0.f;
        const float s0 = __shfl_sync(0xffffffffu, scale, col * 4);
        const float s1 = __shfl_sync(0xffffffffu, scale, (col + 1) * 4);
        accum[0] = fmaf(float(dot[0]), d0 * s0, accum[0]);
        accum[1] = fmaf(float(dot[1]), d0 * s1, accum[1]);
        accum[2] = fmaf(float(dot[2]), d1 * s0, accum[2]);
        accum[3] = fmaf(float(dot[3]), d1 * s1, accum[3]);
    }
    __shared__ float partial[Warps][128];
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[warp][lane * 4 + i] = accum[i];
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        accum[i] = partial[0][lane * 4 + i];
#pragma unroll
        for (int v = 1; v < Warps; ++v) accum[i] += partial[v][lane * 4 + i];
    }
    if (col < tokens) {
        out[col * rows + first + group] = accum[0];
        out[col * rows + first + group + 8] = accum[2];
    }
    if (col + 1 < tokens) {
        out[(col + 1) * rows + first + group] = accum[1];
        out[(col + 1) * rows + first + group + 8] = accum[3];
    }
#else
    asm("trap;");
#endif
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
    logits += blockIdx.y * vocab;
    out += blockIdx.y * (vocab / width);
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
    partial += blockIdx.y * groups;
    out += blockIdx.y * (groups / per_tile);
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
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *user) {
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

Tensor *vocabulary_partial_peaks(ggml_context *c, Tensor *partial, int per_tile, bool per_row) {
    auto *peaks = ggml_custom_4d(c, GGML_TYPE_F32, partial->ne[0] / per_tile, per_row ? partial->ne[1] : 1,
                                 1, 1, &partial, 1, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(peaks, [](Tensor *t, cudaStream_t stream, void *) {
        auto *src = t->src[0];
        compact_tile_peaks<<<dim3((t->ne[0] + 127) / 128, t->ne[1]), 128, 0, stream>>>(
            static_cast<const unsigned long long *>(src->data), int(src->ne[0]), int(src->ne[1] / t->ne[1]),
            static_cast<float *>(t->data), int(src->ne[0] / t->ne[0]));
        check(cudaPeekAtLastError());
    }, nullptr);
    return peaks;
}
Tensor *vocabulary_peaks(ggml_context *c, Tensor *logits, int width, bool per_row) {
    Tensor *args[]{logits};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, logits->ne[0] / width, per_row ? logits->ne[1] : 1, 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        auto *x = t->src[0];
        tile_peaks<<<dim3(x->ne[0] / 128, t->ne[1]), 128, 0, stream>>>(
            static_cast<const float *>(x->data), int(x->ne[0]), int(x->ne[1] / t->ne[1]), static_cast<float *>(t->data),
            int(x->ne[0] / t->ne[0]));
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
namespace {
__global__ void expand_vocabulary_tiles(const int *tiles, int *ids, int count, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) ids[i] = tiles[i / width] * width + i % width;
}
}
Tensor *vocabulary_tile_ids(ggml_context *c, Tensor *tiles, int width) {
    GGML_ASSERT(tiles->type == GGML_TYPE_I32 && ggml_is_vector(tiles) && width > 0);
    auto *out = ggml_custom_4d(c, GGML_TYPE_I32, tiles->ne[0] * width, 1, 1, 1,
                               &tiles, 1, require_cuda, 1, nullptr);
    out->op_params[6] = width;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        expand_vocabulary_tiles<<<int((t->ne[0] + 255) / 256), 256, 0, stream>>>(
            static_cast<const int *>(t->src[0]->data), static_cast<int *>(t->data),
            int(t->ne[0]), t->op_params[6]);
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
namespace {
void launch_indexed_head(const block_q6_K *w, const block_q8_1 *q, const int *ids,
                         float *out, int columns, int rows, bool mma, cudaStream_t stream) {
    if (mma) {
        q6_mma_rows<<<columns / 16, 256, 0, stream>>>(w, q, out, columns, rows, ids);
    } else {
        auto launch = [&]<int T>() {
            raw_q6::indexed_vocabulary<T><<<columns / 4, 128, 0, stream>>>(w, q, out, columns, ids);
        };
        switch (rows) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
        default: GGML_ABORT("Invalid indexed vocabulary width");
        }
    }
    check(cudaPeekAtLastError());
}
template <int Tokens>
__global__ void q8_indexed_vocabulary(const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
                                      float *__restrict__ out, int blocks, int columns, const int *__restrict__ ids) {
    extern __shared__ int input_words[];
    constexpr int words = sizeof(block_q8_1) / sizeof(int);
    for (int i = threadIdx.x; i < blocks * Tokens * words; i += blockDim.x)
        input_words[i] = reinterpret_cast<const int *>(x)[i];
    __syncthreads();
    const int col = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x) / 32;
    if (col >= columns) return;
    const int row = ids[col];
    const int lane = threadIdx.x & 31, pair = 2 * (lane & 3);
    const auto *input = reinterpret_cast<const block_q8_1 *>(input_words);
    float sum[Tokens]{};
    for (int i = lane >> 2; i < blocks; i += 8) {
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
        const float val = warp_reduce_sum<32>(sum[t]);
        if (!lane) out[size_t(t) * columns + col] = val;
    }
}
__global__ void q8_vocabulary_subset_one(const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
                                         float *__restrict__ out, const int *__restrict__ tiles,
                                         int blocks, int group, int columns) {
    extern __shared__ int input_words[];
    constexpr int words = sizeof(block_q8_1) / sizeof(int);
    for (int i = threadIdx.x; i < blocks * words; i += blockDim.x)
        input_words[i] = reinterpret_cast<const int *>(x)[i];
    __syncthreads();
    const int col = int(blockIdx.x) * (int(blockDim.x) / 32) + int(threadIdx.x) / 32;
    if (col >= columns) return;
    const int row = tiles[col / group] * group + col % group;
    const int lane = threadIdx.x & 31, pair = 2 * (lane & 3);
    const auto *input = reinterpret_cast<const block_q8_1 *>(input_words);
    float sum = 0.f;
    for (int i = lane >> 2; i < blocks; i += 8) {
        const auto &weight = w[size_t(row) * blocks + i];
        int v[2] = {get_int_b2(weight.qs, pair), get_int_b2(weight.qs, pair + 1)};
        const float d = __half2float(weight.d);
        const auto &q = input[i];
        int u[2] = {get_int_b4(q.qs, pair), get_int_b4(q.qs, pair + 1)};
        sum += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2float(q.ds));
    }
    sum = warp_reduce_sum<32>(sum);
    if (!lane) out[col] = sum;
}
template <int Tokens>
__global__ void bf16_indexed_vocabulary(const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x,
                                        float *__restrict__ out, int K, int cols, const int *__restrict__ ids) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = int(threadIdx.x);
    const int K2 = K >> 1;
    for (int t = 0; t < Tokens; ++t) {
        const float2 *x2 = reinterpret_cast<const float2 *>(x + size_t(t) * K);
        __nv_bfloat162 *sx2 = reinterpret_cast<__nv_bfloat162 *>(s_x + size_t(t) * K);
        for (int i = tid; i < K2; i += int(blockDim.x)) {
            const float2 v = __ldg(x2 + i);
            sx2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int col = int(blockIdx.x) * 8 + warp;
    if (col >= cols) return;
    const int row = ids[col];
    const int K8 = K >> 3;
    const uint4 *w4_ptr = reinterpret_cast<const uint4 *>(w + size_t(row) * K);
    const uint4 *sx4 = reinterpret_cast<const uint4 *>(s_x);
    float sum[Tokens]{};
    for (int i = lane; i < K8; i += 32) {
        const uint4 w4 = __ldg(w4_ptr + i);
        const __nv_bfloat162 wb0 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.x);
        const __nv_bfloat162 wb1 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.y);
        const __nv_bfloat162 wb2 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.z);
        const __nv_bfloat162 wb3 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.w);
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const uint4 x4 = sx4[size_t(t) * K8 + i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __nv_bfloat162 a = __hmul2(wb0, *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
            a = __hfma2(wb1, *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
            a = __hfma2(wb2, *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
            a = __hfma2(wb3, *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
            const float2 af = __bfloat1622float2(a);
            sum[t] += af.x + af.y;
#else
            const float2 wf0 = __bfloat1622float2(wb0), wf1 = __bfloat1622float2(wb1);
            const float2 wf2 = __bfloat1622float2(wb2), wf3 = __bfloat1622float2(wb3);
            const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
            const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
            const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
            const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
            sum[t] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y
                    + wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
#endif
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float val = warp_reduce_sum<32>(sum[t]);
        if (!lane) out[size_t(t) * cols + col] = val;
    }
}
// Fused Q8_0 vocabulary argmax over groups of vocabulary_group_rows (64) rows, matching raw_q6::vocabulary_best output.
template <int Tokens>
__global__ void q8_vocabulary_best(const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
                                   unsigned long long *__restrict__ out, int blocks, int total_rows,
                                   const int *__restrict__ active_rows = nullptr) {
    extern __shared__ int input_words[];
    const int live = active_rows ? min(Tokens, max(1, *active_rows)) : Tokens;
    constexpr int words = sizeof(block_q8_1) / sizeof(int);
    for (int i = threadIdx.x; i < blocks * live * words; i += blockDim.x)
        input_words[i] = reinterpret_cast<const int *>(x)[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pair = 2 * (lane & 3);
    const int group = int(blockIdx.x);
    const int base_row = group * vocabulary_group_rows;
    const auto *input = reinterpret_cast<const block_q8_1 *>(input_words);
    unsigned long long best[Tokens]{};
    // 8 warps per block, 8 rows per warp = 64 rows = vocabulary_group_rows
    for (int r = warp; r < vocabulary_group_rows; r += 8) {
        const int row = base_row + r;
        if (row >= total_rows) break;
        float sum[Tokens]{};
        for (int i = lane >> 2; i < blocks; i += 8) {
            const auto &weight = w[size_t(row) * blocks + i];
            int v[2] = {get_int_b2(weight.qs, pair), get_int_b2(weight.qs, pair + 1)};
            const float d = __half2float(weight.d);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t < live) {
                    const auto &q = input[t * blocks + i];
                    int u[2] = {get_int_b4(q.qs, pair), get_int_b4(q.qs, pair + 1)};
                    sum[t] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2float(q.ds));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t < live) {
                const float val = warp_reduce_sum<32>(sum[t]);
                if (!lane) {
                    const unsigned long long key = raw_q6::logit_key(val, unsigned(row));
                    if (key > best[t]) best[t] = key;
                }
            }
        }
    }
    __shared__ unsigned long long warp_best[Tokens][8];
    if (!lane) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) warp_best[t][warp] = (t < live) ? best[t] : 0ull;
    }
    __syncthreads();
    if (warp == 0 && lane < Tokens) {
        unsigned long long winner = 0ull;
        if (lane < live) {
            winner = warp_best[lane][0];
#pragma unroll
            for (int w_idx = 1; w_idx < 8; ++w_idx)
                if (warp_best[lane][w_idx] > winner) winner = warp_best[lane][w_idx];
        }
        out[size_t(lane) * gridDim.x + group] = winner;
    }
}

__global__ void bf16_vocabulary_subset_one(const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x,
                                           float *__restrict__ out, const int *__restrict__ tiles,
                                           int K, int group, int cols) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = int(threadIdx.x);
    const int K2 = K >> 1;
    const float2 *x2 = reinterpret_cast<const float2 *>(x);
    __nv_bfloat162 *sx2 = reinterpret_cast<__nv_bfloat162 *>(s_x);
    for (int i = tid; i < K2; i += int(blockDim.x)) {
        const float2 v = __ldg(x2 + i);
        sx2[i] = __floats2bfloat162_rn(v.x, v.y);
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int col = int(blockIdx.x) * 8 + warp;
    if (col >= cols) return;
    const int row = tiles[col / group] * group + col % group;
    const int K8 = K >> 3;
    const uint4 *w4_ptr = reinterpret_cast<const uint4 *>(w + size_t(row) * K);
    const uint4 *x4_ptr = reinterpret_cast<const uint4 *>(s_x);
    float sum = 0.f;
    for (int i = lane; i < K8; i += 32) {
        const uint4 w4 = __ldg(w4_ptr + i);
        const uint4 x4 = x4_ptr[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __nv_bfloat162 a = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.x), *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
        a = __hfma2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.y), *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
        a = __hfma2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.z), *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
        a = __hfma2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.w), *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
        const float2 af = __bfloat1622float2(a);
        sum += af.x + af.y;
#else
        const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.x));
        const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.y));
        const float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.z));
        const float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&w4.w));
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
        const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
        const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
        sum += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y
             + wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
#endif
    }
    sum = warp_reduce_sum<32>(sum);
    if (!lane) out[col] = sum;
}

template <int Tokens>
__global__ void bf16_vocabulary_best(const __nv_bfloat16 *__restrict__ w, const float *__restrict__ x,
                                     unsigned long long *__restrict__ out, int K, int total_rows) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = int(threadIdx.x);
    const int K2 = K >> 1;
    for (int t = 0; t < Tokens; ++t) {
        const float2 *x2 = reinterpret_cast<const float2 *>(x + size_t(t) * K);
        __nv_bfloat162 *sx2 = reinterpret_cast<__nv_bfloat162 *>(s_x + size_t(t) * K);
        for (int i = tid; i < K2; i += int(blockDim.x)) {
            const float2 v = __ldg(x2 + i);
            sx2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int group = int(blockIdx.x);
    const int base_row = group * vocabulary_group_rows;
    const int K8 = K >> 3;
    const uint4 *sx4 = reinterpret_cast<const uint4 *>(s_x);
    unsigned long long best[Tokens]{};
    for (int r = warp; r < vocabulary_group_rows; r += 8) {
        const int row = base_row + r;
        if (row >= total_rows) break;
        const uint4 *w4_ptr = reinterpret_cast<const uint4 *>(w + size_t(row) * K);
        float sum[Tokens]{};
        for (int i = lane; i < K8; i += 32) {
            const uint4 w4 = __ldg(w4_ptr + i);
            const __nv_bfloat162 wb0 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.x);
            const __nv_bfloat162 wb1 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.y);
            const __nv_bfloat162 wb2 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.z);
            const __nv_bfloat162 wb3 = *reinterpret_cast<const __nv_bfloat162 *>(&w4.w);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 x4 = sx4[size_t(t) * K8 + i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                __nv_bfloat162 a = __hmul2(wb0, *reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                a = __hfma2(wb1, *reinterpret_cast<const __nv_bfloat162 *>(&x4.y), a);
                a = __hfma2(wb2, *reinterpret_cast<const __nv_bfloat162 *>(&x4.z), a);
                a = __hfma2(wb3, *reinterpret_cast<const __nv_bfloat162 *>(&x4.w), a);
                const float2 af = __bfloat1622float2(a);
                sum[t] += af.x + af.y;
#else
                const float2 wf0 = __bfloat1622float2(wb0), wf1 = __bfloat1622float2(wb1);
                const float2 wf2 = __bfloat1622float2(wb2), wf3 = __bfloat1622float2(wb3);
                const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.x));
                const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.y));
                const float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.z));
                const float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x4.w));
                sum[t] += wf0.x * xf0.x + wf0.y * xf0.y + wf1.x * xf1.x + wf1.y * xf1.y
                        + wf2.x * xf2.x + wf2.y * xf2.y + wf3.x * xf3.x + wf3.y * xf3.y;
#endif
            }
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float val = warp_reduce_sum<32>(sum[t]);
            if (!lane) {
                const unsigned long long key = raw_q6::logit_key(val, unsigned(row));
                if (key > best[t]) best[t] = key;
            }
        }
    }
    __shared__ unsigned long long warp_best[Tokens][8];
    if (!lane) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) warp_best[t][warp] = best[t];
    }
    __syncthreads();
    if (warp == 0 && lane < Tokens) {
        unsigned long long winner = warp_best[lane][0];
        #pragma unroll
        for (int w_i = 1; w_i < 8; ++w_i)
            if (warp_best[lane][w_i] > winner) winner = warp_best[lane][w_i];
        out[size_t(lane) * gridDim.x + group] = winner;
    }
}
void indexed_head_gpu(Tensor *t, cudaStream_t stream, void *) {
    if (t->src[0]->type == GGML_TYPE_BF16) {
        const int K = int(t->src[0]->ne[0]), cols = int(t->ne[0]), nt = int(t->ne[1]);
        const size_t shared = size_t(nt) * K * sizeof(__nv_bfloat16);
        const int threads = 256, per_block = threads / 32;
        auto run = [&]<int N>() {
            bf16_indexed_vocabulary<N><<<(cols + per_block - 1) / per_block, threads, shared, stream>>>(
                static_cast<const __nv_bfloat16 *>(t->src[0]->data),
                static_cast<const float *>(t->src[1]->data),
                static_cast<float *>(t->data), K, cols, static_cast<const int *>(t->src[2]->data));
        };
        switch (nt) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
        default: GGML_ABORT("Invalid BF16 indexed vocabulary width");
        }
        check(cudaPeekAtLastError());
        return;
    }
    if (t->src[0]->type == GGML_TYPE_Q8_0) {
        const int blocks = int(t->src[0]->ne[0] / 32), cols = int(t->ne[0]), nt = int(t->ne[1]);
        if (q80p::is_repacked(t->src[0]->data)) {
            q80p::launch_indexed_vocabulary(t->src[0]->data, static_cast<const block_q8_1 *>(t->src[1]->data),
                                            static_cast<float *>(t->data), blocks, cols, nt,
                                            static_cast<const int *>(t->src[2]->data), stream);
            check(cudaPeekAtLastError());
            return;
        }
        const size_t shared = size_t(nt) * blocks * sizeof(block_q8_1);
        const int threads = 256, per_block = threads / 32;
        auto run = [&]<int N>() {
            q8_indexed_vocabulary<N><<<(cols + per_block - 1) / per_block, threads, shared, stream>>>(
                static_cast<const block_q8_0 *>(t->src[0]->data),
                static_cast<const block_q8_1 *>(t->src[1]->data),
                static_cast<float *>(t->data), blocks, cols, static_cast<const int *>(t->src[2]->data));
        };
        switch (nt) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
        default: GGML_ABORT("Invalid Q8 indexed vocabulary width");
        }
        check(cudaPeekAtLastError());
        return;
    }
    launch_indexed_head(static_cast<const block_q6_K *>(t->src[0]->data),
        static_cast<const block_q8_1 *>(t->src[1]->data), static_cast<const int *>(t->src[2]->data),
        static_cast<float *>(t->data), int(t->ne[0]), int(t->ne[1]), t->op_params[6] > 0, stream);
}
__global__ void initialize_head_probe(block_q8_1 *q, int blocks, int *ids, int count, int width, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < blocks) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) { int value = (i * 13 + j * 7) % 17 - 8; q[i].qs[j] = value; sum += value; }
        q[i].ds = make_half2(.01f, sum * .01f);
    }
    // Spread full vocabulary tiles over the resident head, like the actual indexed layout.
    if (i < count) ids[i] = ((i / width * 17) % (vocab / width)) * width + i % width;
}
KernelChoice calibrate_indexed_head(Tensor *t) {
    const int rows = int(t->ne[1]), columns = int(t->ne[0]), width = t->op_params[7];
    if (!supports_dense_q6() || rows < 1 || rows > 8 || width < 1 ||
        t->src[0]->ne[1] % width || !t->src[0]->data) return {};
    try {
        KernelProbe probe;
        const int blocks = rows * 64;
        if (!probe.initialize(size_t(blocks) * sizeof(block_q8_1) + columns * sizeof(int) +
                              size_t(columns) * rows * sizeof(float))) return {};
        auto *q = probe.allocate<block_q8_1>(blocks);
        auto *ids = probe.allocate<int>(columns);
        auto *out = probe.allocate<float>(size_t(columns) * rows);
        initialize_head_probe<<<(std::max(columns, blocks) + 255) / 256, 256, 0, probe.stream>>>(
            q, blocks, ids, columns, width, int(t->src[0]->ne[1]));
        probe_check(cudaStreamSynchronize(probe.stream));
        auto launch = [&](bool mma) {
            launch_indexed_head(static_cast<const block_q6_K *>(t->src[0]->data), q, ids,
                                out, columns, rows, mma, probe.stream);
        };
        auto reference = probe.capture([&] { launch(false); });
        auto candidate = probe.capture([&] { launch(true); });
        return probe.compare(reference, candidate);
    } catch (const ProbeMemoryUnavailable &) { return {}; }
}
}
bool dense_int8_eligible(const Tensor *w) {
    if (!w || w->type != GGML_TYPE_Q8_0 || w->view_src || !w->buffer || ggml_backend_buffer_is_host(w->buffer))
        return false;
    // nextn.eh_proj concatenates [fc_embedding | fc_hidden] (~25x row-max ratio); keep exact Q8_0 block-32.
    if (std::strstr(w->name, "nextn.eh_proj") != nullptr) return false;
    if (!ggml_is_contiguous(w) || !ggml_is_matrix(w)) return false;
    if ((w->ne[0] % 64) != 0 || w->ne[0] < 128 || w->ne[1] > 32768 || (w->ne[1] % 4) != 0) return false;
    return int8_weight_bytes(int(w->ne[1]), int(w->ne[0])) <= ggml_nbytes(w);
}

bool dense_draft_i4_eligible(const Tensor *weight) {
    // Lossless INT8 (dense_int8_decode_tc) preserves DFlash2 acceptance on Q8_0 drafts
    // with negligible (~0.7%) latency overhead vs symmetric RTN 4-bit repacking.
    (void)weight;
    return false;
}

bool dense_draft_i4_repack_inplace(Tensor *weight) {
    if (!dense_draft_i4_eligible(weight) || !weight->data) return false;
    const int K = int(weight->ne[0]), N = int(weight->ne[1]);
    const size_t need = draft_i4_weight_bytes(N, K);
    void *tmp = nullptr;
    if (cudaMalloc(&tmp, need) != cudaSuccess || !tmp) {
        cudaGetLastError();
        return false;
    }
    auto *dst_q4 = static_cast<uint32_t *>(tmp);
    auto *dst_sc = reinterpret_cast<__half *>(static_cast<uint8_t *>(tmp) + draft_i4_q4_bytes(N, K));
    const int total_groups = N * (K >> 5);
    repack_q8_0_to_draft_i4g32_kernel<<<(total_groups + 255) / 256, 256, 0, 0>>>(
        static_cast<const block_q8_0 *>(weight->data), dst_q4, dst_sc, N, K);
    const cudaError_t e1 = cudaMemcpy(weight->data, tmp, need, cudaMemcpyDeviceToDevice);
    const cudaError_t e2 = cudaDeviceSynchronize();
    cudaFree(tmp);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

static __half *draft_i4_f16_scratch(size_t need_elems) {
    static __half *s_buf[16]{};
    static size_t s_cap[16]{};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    const size_t cap = std::max<size_t>(need_elems, 8u * 16384u);
    if (!s_buf[dev] || s_cap[dev] < cap) {
        if (s_buf[dev]) cudaFree(s_buf[dev]);
        if (cudaMalloc(&s_buf[dev], cap * sizeof(__half)) != cudaSuccess)
            GGML_ABORT("Failed to allocate draft_i4 FP16 scratch");
        s_cap[dev] = cap;
    }
    return s_buf[dev];
}

Tensor *dense_draft_i4_product_f32(ggml_context *c, Tensor *weight, Tensor *x_f32, bool swiglu_in) {
    const int N = int(weight->ne[1]), M = int(x_f32->ne[1]);
    (void)draft_i4_f16_scratch(size_t(M) * size_t(weight->ne[0]));
    Tensor *args[] = {weight, x_f32};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, N, M, 1, 1, args, 2, require_cuda, 1, nullptr);
    out->op_params[4] = swiglu_in ? 1 : 0;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *x = t->src[1];
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = int(x->ne[1]);
        const bool swiglu = t->op_params[4] != 0;
        const auto *w_base = static_cast<const uint8_t *>(w->data);
        const auto *w_q4 = reinterpret_cast<const uint32_t *>(w_base);
        const auto *w_sc = reinterpret_cast<const __half *>(w_base + draft_i4_q4_bytes(N, K));
        const auto *xp   = static_cast<const float *>(x->data);
        auto *op         = static_cast<float *>(t->data);
        __half *x_f16 = draft_i4_f16_scratch(size_t(M) * size_t(K));
        const int total4 = M * (K >> 2);
        if (swiglu) {
            launch_pdl(draft_f32_to_f16_kernel<true>, dim3((total4 + 255) / 256), dim3(256), 0, stream, xp, x_f16, M, K);
        } else {
            launch_pdl(draft_f32_to_f16_kernel<false>, dim3((total4 + 255) / 256), dim3(256), 0, stream, xp, x_f16, M, K);
        }
        if (N >= 6144) {
            launch_pdl(dense_draft_i4_decode_tc_kernel<1>, dim3((N + 63) / 64), dim3(128), 0, stream,
                       w_q4, w_sc, x_f16, op, M, N, K);
        } else if (N >= 4096) {
            launch_pdl(dense_draft_i4_decode_tc_kernel<2>, dim3((N + 31) / 32), dim3(128), 0, stream,
                       w_q4, w_sc, x_f16, op, M, N, K);
        } else {
            launch_pdl(dense_draft_i4_decode_tc_kernel<4>, dim3((N + 15) / 16), dim3(128), 0, stream,
                       w_q4, w_sc, x_f16, op, M, N, K);
        }
        if (cudaPeekAtLastError() != cudaSuccess) GGML_ABORT("dense_draft_i4_product_f32 failed");
    }, nullptr);
    ggml_set_name(out, swiglu_in ? "dense_draft_i4_swiglu_f32" : "dense_draft_i4_f32");
    return out;
}

bool dense_int8_repack_inplace(Tensor *weight) {
    if (!dense_int8_eligible(weight) || !weight->data) return false;
    const int K = int(weight->ne[0]), N = int(weight->ne[1]);
    const size_t need = int8_weight_bytes(N, K);
    void *tmp = nullptr;
    if (cudaMalloc(&tmp, need) != cudaSuccess || !tmp) {
        cudaGetLastError();
        return false;
    }
    auto *dst_i8 = static_cast<int8_t *>(tmp);
    auto *dst_sc = reinterpret_cast<float *>(static_cast<uint8_t *>(tmp) + int8_align256(size_t(N) * size_t(K)));
    repack_q8_0_to_row_int8_kernel<<<(N + 3) / 4, 128, 0, 0>>>(
        static_cast<const block_q8_0 *>(weight->data), dst_i8, dst_sc, N, K);
    const cudaError_t e1 = cudaMemcpy(weight->data, tmp, need, cudaMemcpyDeviceToDevice);
    const cudaError_t e2 = cudaDeviceSynchronize();
    cudaFree(tmp);
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

void dense_int8_repack_batch(std::vector<Tensor *> &weights, std::unordered_set<const void *> &done) {
    cudaDeviceSynchronize();
    size_t max_need = 0;
    std::vector<Tensor *> todo;
    todo.reserve(weights.size());
    std::unordered_set<const void *> seen_ptr;
    for (auto *w : weights) {
        if (!w || !w->data || done.count(w->data) || !dense_int8_eligible(w)) continue;
        if (!seen_ptr.insert(w->data).second) continue;
        const size_t need = int8_weight_bytes(int(w->ne[1]), int(w->ne[0]));
        if (need > max_need) max_need = need;
        todo.push_back(w);
    }
    if (todo.empty() || max_need == 0) return;
    void *tmp = nullptr;
    if (cudaMalloc(&tmp, max_need) != cudaSuccess || !tmp) {
        cudaGetLastError();
        return;
    }
    for (auto *w : todo) {
        const int K = int(w->ne[0]), N = int(w->ne[1]);
        const size_t need = int8_weight_bytes(N, K);
        auto *dst_i8 = static_cast<int8_t *>(tmp);
        auto *dst_sc = reinterpret_cast<float *>(static_cast<uint8_t *>(tmp) + int8_align256(size_t(N) * size_t(K)));
        repack_q8_0_to_row_int8_kernel<<<(N + 3) / 4, 128, 0, 0>>>(
            static_cast<const block_q8_0 *>(w->data), dst_i8, dst_sc, N, K);
        if (cudaMemcpyAsync(w->data, tmp, need, cudaMemcpyDeviceToDevice, 0) != cudaSuccess) {
            cudaGetLastError();
            cudaDeviceSynchronize();
            cudaFree(tmp);
            return;
        }
        done.insert(w->data);
    }
    cudaDeviceSynchronize();
    cudaFree(tmp);
}

Tensor *dense_int8_quantize(ggml_context *c, Tensor *x) {
    GGML_ASSERT(ggml_is_matrix(x) && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && (x->ne[0] % 4) == 0);
    const int K = int(x->ne[0]), M = int(x->ne[1]);
    Tensor *args[] = {x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(int8_act_bytes(M, K)), 1, 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    out->op_params[6] = K;
    out->op_params[7] = M;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const int K = t->op_params[6], M = t->op_params[7];
        int8_t *x_i8 = nullptr;
        float *x_sc = nullptr;
        int8_act_ptrs(t->data, M, K, x_i8, x_sc);
        if (t->src[0]->type == GGML_TYPE_F16) {
            int8_quantize_rows_f16_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
                static_cast<const __half *>(t->src[0]->data), x_i8, x_sc, M, K);
        } else if (M <= 8) {
            launch_pdl(int8_quantize_rows_small_kernel, dim3(M), dim3(256), 0, stream,
                static_cast<const float *>(t->src[0]->data), x_i8, x_sc, M, K);
        } else {
            int8_quantize_rows_kernel<<<(M + 3) / 4, 128, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data), x_i8, x_sc, M, K);
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_quantize");
    return out;
}

Tensor *dense_int8_swiglu_quantize(ggml_context *c, Tensor *joined) {
    GGML_ASSERT(ggml_is_matrix(joined) && (joined->type == GGML_TYPE_F32 || joined->type == GGML_TYPE_F16) &&
                (joined->ne[0] % 8) == 0);
    const int inner = int(joined->ne[0] / 2), M = int(joined->ne[1]);
    Tensor *args[] = {joined};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(int8_act_bytes(M, inner)), 1, 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    out->op_params[6] = inner;
    out->op_params[7] = M;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const int inner = t->op_params[6], M = t->op_params[7];
        int8_t *x_i8 = nullptr;
        float *x_sc = nullptr;
        int8_act_ptrs(t->data, M, inner, x_i8, x_sc);
        if (t->src[0]->type == GGML_TYPE_F16) {
            int8_swiglu_quantize_rows_kernel<true><<<(M + 3) / 4, 128, 0, stream>>>(
                t->src[0]->data, x_i8, x_sc, M, inner);
        } else {
            int8_swiglu_quantize_rows_kernel<false><<<(M + 3) / 4, 128, 0, stream>>>(
                t->src[0]->data, x_i8, x_sc, M, inner);
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_swiglu_quantize");
    return out;
}

Tensor *dense_int8_attn_gate_quantize(ggml_context *c, Tensor *a, Tensor *full, int head_dim, int heads) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && full->type == GGML_TYPE_F32 && (head_dim % 4) == 0);
    const int K = head_dim * heads, M = int(a->ne[1]);
    Tensor *args[] = {a, full};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(int8_act_bytes(M, K)), 1, 1, 1,
                               args, 2, require_cuda, 1, nullptr);
    out->op_params[5] = head_dim / 4;
    out->op_params[6] = heads;
    out->op_params[7] = M;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const int hd4 = t->op_params[5], heads = t->op_params[6], M = t->op_params[7];
        const int K = hd4 * 4 * heads;
        const int full_stride4 = int(t->src[1]->nb[1] / sizeof(float4));
        int8_t *x_i8 = nullptr;
        float *x_sc = nullptr;
        int8_act_ptrs(t->data, M, K, x_i8, x_sc);
        int8_attn_gate_quantize_rows_kernel<<<M, 256, 0, stream>>>(
            static_cast<const float4 *>(t->src[0]->data),
            static_cast<const float4 *>(t->src[1]->data),
            x_i8, x_sc, M, hd4, heads, full_stride4);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_attn_gate_quantize");
    return out;
}

Tensor *dense_int8_product(ggml_context *c, Tensor *weight, Tensor *qx, bool prefill, bool f16_out) {
    const int K = int(weight->ne[0]), N = int(weight->ne[1]), M = qx->op_params[7];
    if (f16_out) GGML_ASSERT(prefill && M >= 16 && (N & 1) == 0 && (K & 63) == 0);
    Tensor *args[] = {weight, qx};
    auto *out = ggml_custom_4d(c, f16_out ? GGML_TYPE_F16 : GGML_TYPE_F32, N, M, 1, 1, args, 2, require_cuda, 1, nullptr);
    out->op_params[6] = K;
    out->op_params[7] = (prefill ? 1 : 0) | (f16_out ? 2 : 0);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *qx = t->src[1];
        const int K = t->op_params[6];
        const bool is_pf = (t->op_params[7] & 1) != 0;
        const bool out_f16 = (t->op_params[7] & 2) != 0;
        const int N = int(w->ne[1]);
        const int M = int(t->ne[1]);
        const int8_t *w_i8 = nullptr;
        const float *w_sc = nullptr;
        int8_weight_ptrs(w->data, N, K, w_i8, w_sc);
        auto *y_ptr = static_cast<float *>(t->data);
        if (qx->op_params[6] == 1 && !is_pf && M <= 8 && (K & 63) == 0) {
            int8_t *x_i8 = nullptr;
            __half *x_blk_sc = nullptr;
            int8_blk64_act_ptrs(qx->data, M, K, x_i8, x_blk_sc);
            if (N >= 4096) {
                launch_pdl(dense_int8_decode_tc_blk64<2, 1>, dim3((N + 15) / 16), dim3(64), 0, stream,
                           w_i8, w_sc, x_i8, x_blk_sc, y_ptr, M, N, K);
            } else if (K >= 2048 && (K & 511) == 0) {
                launch_pdl(dense_int8_decode_tc_blk64<8>, dim3((N + 15) / 16), dim3(256), 0, stream,
                           w_i8, w_sc, x_i8, x_blk_sc, y_ptr, M, N, K);
            } else {
                launch_pdl(dense_int8_decode_tc_blk64<4>, dim3((N + 15) / 16), dim3(128), 0, stream,
                           w_i8, w_sc, x_i8, x_blk_sc, y_ptr, M, N, K);
            }
            check(cudaPeekAtLastError());
            return;
        }
        int8_t *x_i8 = nullptr;
        float *x_sc = nullptr;
        int8_act_ptrs(qx->data, M, K, x_i8, x_sc);
        if (is_pf && M >= 16 && (N & 1) == 0 && (K & 63) == 0) {
            const int n_rem = N & 127;
            auto launch_mma = [&]<bool F16>() {
                if (i8_tma::try_launch<F16>(w_i8, w_sc, x_i8, x_sc, t->data, M, N, K, stream)) {
                    return;
                }
                if (N > 128 && n_rem > 0 && n_rem <= 8 && M >= 128) {
                    const dim3 grid(N >> 7, (M + 127) / 128);
                    int8_gemm_mma_fused<F16, true><<<grid, 256, 0, stream>>>(w_i8, w_sc, x_i8, x_sc, t->data, M, N, K);
                } else if (N <= 256 || (N <= 512 && M < 256)) {
                    const dim3 grid((N + 63) / 64, (M + 63) / 64);
                    int8_gemm_mma_64x64<F16><<<grid, 128, 0, stream>>>(w_i8, w_sc, x_i8, x_sc, t->data, M, N, K);
                } else {
                    const dim3 grid((N + 127) / 128, (M + 127) / 128);
                    int8_gemm_mma_fused<F16, false><<<grid, 256, 0, stream>>>(w_i8, w_sc, x_i8, x_sc, t->data, M, N, K);
                }
            };
            if (out_f16) launch_mma.template operator()<true>();
            else launch_mma.template operator()<false>();
        } else if (M <= 8 && N >= 512 && (K & 63) == 0) {
            if (N >= 4096) {
                launch_pdl(dense_int8_decode_tc<2>, dim3((N + 31) / 32), dim3(128), 0, stream, w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K);
            } else if (K >= 2048 && (K & 511) == 0) {
                launch_pdl(dense_int8_decode_tc<8>, dim3((N + 15) / 16), dim3(256), 0, stream, w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K);
            } else {
                launch_pdl(dense_int8_decode_tc<4>, dim3((N + 15) / 16), dim3(128), 0, stream, w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K);
            }
        } else {
            const int tile_t = std::min(M, 8);
            const int grid_y = (M + tile_t - 1) / tile_t;
            auto launch_t = [&]<int T>() {
                if (N <= 512 && K >= 4096) {
                    launch_pdl(dense_int8_decode_v3<T, 0, false>, dim3(N, grid_y), dim3(256), 0, stream,
                        w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K, (float *)nullptr, 0, 4);
                } else if (N <= 1024) {
                    launch_pdl(dense_int8_decode_v3<T, 1, false>, dim3(N, grid_y), dim3(128), 0, stream,
                        w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K, (float *)nullptr, 0, 4);
                } else if (N <= 4096) {
                    launch_pdl(dense_int8_decode_v3<T, 2, false>, dim3((N + 1) / 2, grid_y), dim3(64), 0, stream,
                        w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K, (float *)nullptr, 0, 4);
                } else {
                    launch_pdl(dense_int8_decode_v3<T, 4, false>, dim3((N + 3) / 4, grid_y), dim3(128), 0, stream,
                        w_i8, w_sc, x_i8, x_sc, y_ptr, M, N, K, (float *)nullptr, 0, 4);
                }
            };
            switch (tile_t) {
            case 1: launch_t.template operator()<1>(); break;
            case 2: launch_t.template operator()<2>(); break;
            case 3: launch_t.template operator()<3>(); break;
            case 4: launch_t.template operator()<4>(); break;
            case 5: launch_t.template operator()<5>(); break;
            case 6: launch_t.template operator()<6>(); break;
            case 7: launch_t.template operator()<7>(); break;
            default: launch_t.template operator()<8>(); break;
            }
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, prefill ? "dense_int8_prefill_mma" : "dense_int8_decode_lk");
    return out;
}

Tensor *dense_int8_decode_fused(ggml_context *c, Tensor *weight, Tensor *x) {
    const int K = int(weight->ne[0]), N = int(weight->ne[1]), M = int(x->ne[1]);
    Tensor *args[] = {weight, x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, N, M, 1, 1, args, 2, require_cuda, 1, nullptr);
    out->op_params[6] = K;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *x = t->src[1];
        const int K = t->op_params[6];
        const int N = int(w->ne[1]);
        const int M = int(t->ne[1]);
        const int8_t *w_i8 = nullptr;
        const float *w_sc = nullptr;
        int8_weight_ptrs(w->data, N, K, w_i8, w_sc);
        const auto *x_ptr = static_cast<const float *>(x->data);
        auto *y_ptr = static_cast<float *>(t->data);
        const int tile_t = std::min(M, 8);
        const size_t smem = size_t(tile_t) * size_t(K);
        const int grid_y = (M + tile_t - 1) / tile_t;
        auto launch_f = [&]<int T>() {
            if (N <= 1024)
                dense_int8_decode_fused_v2<T, 1><<<dim3(N, grid_y), 128, smem, stream>>>(w_i8, w_sc, x_ptr, y_ptr, M, N, K);
            else
                dense_int8_decode_fused_v2<T, 2><<<dim3((N + 1) / 2, grid_y), 64, smem, stream>>>(w_i8, w_sc, x_ptr, y_ptr, M, N, K);
        };
        switch (tile_t) {
        case 1: launch_f.template operator()<1>(); break;
        case 2: launch_f.template operator()<2>(); break;
        case 3: launch_f.template operator()<3>(); break;
        case 4: launch_f.template operator()<4>(); break;
        case 5: launch_f.template operator()<5>(); break;
        case 6: launch_f.template operator()<6>(); break;
        case 7: launch_f.template operator()<7>(); break;
        default: launch_f.template operator()<8>(); break;
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_decode_fused");
    return out;
}


Tensor *dense_int8_product_f32(ggml_context *c, Tensor *weight, Tensor *x_f32, bool swiglu_in, Tensor *active_rows) {
    const int K = int(weight->ne[0]), N = int(weight->ne[1]), M = int(x_f32->ne[1]);
    GGML_ASSERT(M >= 1 && M <= 8 && (K & 63) == 0 && size_t(M) * size_t(K) <= 49152);
    Tensor *args[] = {weight, x_f32, active_rows};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, N, M, 1, 1, args, active_rows ? 3 : 2, require_cuda, 1, nullptr);
    out->op_params[6] = swiglu_in ? 1 : 0;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *x = t->src[1];
        const int *act_ptr = t->src[2] ? static_cast<const int *>(t->src[2]->data) : nullptr;
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = int(x->ne[1]);
        const bool swiglu = t->op_params[6] != 0;
        const int8_t *w_i8 = nullptr;
        const float *w_sc = nullptr;
        int8_weight_ptrs(w->data, N, K, w_i8, w_sc);
        const size_t smem = size_t(M) * size_t(K);
        auto go = [&]<bool SW>() {
            if (N >= 4096)
                launch_pdl(dense_int8_decode_tc_f32in<1, SW>, dim3((N + 63) / 64), dim3(128), smem, stream,
                    w_i8, w_sc, static_cast<const float *>(x->data), static_cast<float *>(t->data), M, N, K, act_ptr);
            else
                launch_pdl(dense_int8_decode_tc_f32in<4, SW>, dim3((N + 15) / 16), dim3(128), smem, stream,
                    w_i8, w_sc, static_cast<const float *>(x->data), static_cast<float *>(t->data), M, N, K, act_ptr);
        };
        if (swiglu) go.template operator()<true>();
        else go.template operator()<false>();
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_product_f32");
    return out;
}

namespace {
struct SharedHiCtx {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
    float  *mid = nullptr;
    int8_t *x_i8 = nullptr;
    float  *x_sc = nullptr;
    int8_t *mid_i8 = nullptr;
    float  *mid_sc = nullptr;
    size_t mid_floats = 0;
    bool inited = false;
    bool pending_wait = false;
};
SharedHiCtx &shared_hi_ctx() {
    static SharedHiCtx ctx;
    if (!ctx.inited) {
        int lo = 0, hi = 0;
        check(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        if (lo != hi)
            check(cudaStreamCreateWithPriority(&ctx.stream, cudaStreamNonBlocking, hi));
        else
            check(cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ctx.ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&ctx.done, cudaEventDisableTiming));
        ctx.mid_floats = 8 * 4096;
        check(cudaMalloc(&ctx.mid,    ctx.mid_floats * sizeof(float)));
        check(cudaMalloc(&ctx.x_i8,   8 * 4096 * sizeof(int8_t)));
        check(cudaMalloc(&ctx.x_sc,   8 * sizeof(float)));
        check(cudaMalloc(&ctx.mid_i8, 8 * 2048 * sizeof(int8_t)));
        check(cudaMalloc(&ctx.mid_sc, 8 * sizeof(float)));
        ctx.inited = true;
    }
    return ctx;
}
} // namespace

void *dense_int8_shared_hi_done_event() {
    auto &ctx = shared_hi_ctx();
    return ctx.inited ? static_cast<void *>(ctx.done) : nullptr;
}

void dense_int8_shared_hi_sync_if_pending(void *cuda_stream) {
    auto &ctx = shared_hi_ctx();
    if (ctx.inited && ctx.pending_wait) {
        check(cudaStreamWaitEvent(static_cast<cudaStream_t>(cuda_stream), ctx.done, 0));
        ctx.pending_wait = false;
    }
}


namespace {
struct DFlashTapPtrs {
    const float *p[DFlashInjectSpec::kMaxTaps];
};
struct DFlashLayerPtrs {
    const float *k_norm[DFlashInjectSpec::kMaxLayers];
    __half *ring_k[DFlashInjectSpec::kMaxLayers];
    __half *ring_v[DFlashInjectSpec::kMaxLayers];
    int kv_n[DFlashInjectSpec::kMaxLayers];
    int k_off[DFlashInjectSpec::kMaxLayers];
    int v_off[DFlashInjectSpec::kMaxLayers];
    int rk_stride[DFlashInjectSpec::kMaxLayers];
    int rv_stride[DFlashInjectSpec::kMaxLayers];
};

__global__ void dflash_concat_quant_i8_kernel(DFlashTapPtrs taps, int n_taps, int hidden,
                                               int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int h4 = hidden >> 2;
    const int K = n_taps * hidden;
    __shared__ float s_max[16];
    __shared__ float s_inv;

    float local_max = 0.f;
    for (int t = 0; t < n_taps; ++t) {
        const float4 *src4 = reinterpret_cast<const float4 *>(taps.p[t] + size_t(row) * hidden);
        for (int i = tid; i < h4; i += blockDim.x) {
            const float4 v = __ldg(src4 + i);
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    const float wm = warp_reduce_max<32>(local_max);
    if ((tid & 31) == 0) s_max[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0) {
        float rm = 0.f;
        const int nwarps = int(blockDim.x) >> 5;
        for (int w = 0; w < nwarps; ++w) rm = fmaxf(rm, s_max[w]);
        dst_sc[row] = rm > 0.f ? (rm / 127.f) : 1.f;
        s_inv = rm > 0.f ? (127.f / rm) : 0.f;
    }
    __syncthreads();
    const float inv = s_inv;
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(row) * K);
    for (int t = 0; t < n_taps; ++t) {
        const float4 *src4 = reinterpret_cast<const float4 *>(taps.p[t] + size_t(row) * hidden);
        uint32_t *dst4 = out_u32 + t * h4;
        for (int i = tid; i < h4; i += blockDim.x) {
            const float4 v = __ldg(src4 + i);
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv)))));
            dst4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

__global__ void dflash_concat_quant_q8_1_kernel(DFlashTapPtrs taps, int n_taps, int hidden,
                                                 block_q8_1 *__restrict__ dst) {
    const int col = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int row = int(blockIdx.y);
    const int K = n_taps * hidden;
    if (col >= K) return;
    const int t = col / hidden;
    const int c = col - t * hidden;
    const float x = taps.p[t][size_t(row) * hidden + c];
    const float maxval = warp_reduce_max<32>(fabsf(x));
    const float sum = warp_reduce_sum<32>(x);
    const float d = maxval * (1.f / 127.f);
    const float inv_d = maxval == 0.f ? 0.f : (127.f / maxval);
    auto &b = dst[(row * K + col) / 32];
    b.qs[col & 31] = int8_t(__float2int_rn(x * inv_d));
    if ((col & 31) == 0) b.ds = make_half2(d, sum);
}

template <bool ToInt8>
__global__ void dflash_norm_quant_kernel(const float *__restrict__ src, const float *__restrict__ w,
                                          int hidden, float eps, void *__restrict__ dst_data,
                                          float *__restrict__ dst_sc) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    extern __shared__ float s_y[];
    __shared__ float s_red[16];
    __shared__ float s_inv;

    const float *xrow = src + size_t(row) * hidden;
    float sq = 0.f;
    for (int c = tid; c < hidden; c += blockDim.x) {
        const float v = xrow[c];
        sq = fmaf(v, v, sq);
    }
    const float wsq = warp_reduce_sum<32>(sq);
    if (lane == 0) s_red[warp] = wsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        const int nwarps = int(blockDim.x) >> 5;
        for (int i = 0; i < nwarps; ++i) tot += s_red[i];
        s_inv = rsqrtf(tot / float(hidden) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    if constexpr (ToInt8) {
        float lmax = 0.f;
        for (int c = tid; c < hidden; c += blockDim.x) {
            const float y = xrow[c] * inv * w[c];
            s_y[c] = y;
            lmax = fmaxf(lmax, fabsf(y));
        }
        const float wm = warp_reduce_max<32>(lmax);
        if (lane == 0) s_red[warp] = wm;
        __syncthreads();
        if (tid == 0) {
            float rm = 0.f;
            const int nwarps = int(blockDim.x) >> 5;
            for (int i = 0; i < nwarps; ++i) rm = fmaxf(rm, s_red[i]);
            dst_sc[row] = rm > 0.f ? (rm / 127.f) : 1.f;
            s_inv = rm > 0.f ? (127.f / rm) : 0.f;
        }
        __syncthreads();
        const float inv_sc = s_inv;
        int8_t *out_row = static_cast<int8_t *>(dst_data) + size_t(row) * hidden;
        for (int c = tid; c < hidden; c += blockDim.x) {
            out_row[c] = int8_t(max(-127, min(127, __float2int_rn(s_y[c] * inv_sc))));
        }
    } else {
        auto *out_q8 = static_cast<block_q8_1 *>(dst_data) + size_t(row) * (hidden / 32);
        for (int b = warp; b < hidden / 32; b += int(blockDim.x) >> 5) {
            const int c = b * 32 + lane;
            const float y = xrow[c] * inv * w[c];
            const float maxval = warp_reduce_max<32>(fabsf(y));
            const float sum = warp_reduce_sum<32>(y);
            const float d = maxval * (1.f / 127.f);
            const float inv_d = maxval == 0.f ? 0.f : (127.f / maxval);
            out_q8[b].qs[lane] = int8_t(__float2int_rn(y * inv_d));
            if (lane == 0) out_q8[b].ds = make_half2(d, sum);
        }
    }
}

__global__ void dflash_inject_kv_ring_write_kernel(
        const float *__restrict__ kv_buf, size_t kv_layer_stride,
        const int *__restrict__ positions, DFlashLayerPtrs lp,
        int kv_heads, int head_dim, int rot, int ring_cap, float eps, float base) {
    const int h = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int layer = int(blockIdx.z);
    const int tid = int(threadIdx.x); // 0..head_dim-1 (128)
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    const float *lbuf = kv_buf + size_t(layer) * kv_layer_stride + size_t(row) * lp.kv_n[layer];
    const float k_raw = lbuf[lp.k_off[layer] + h * head_dim + tid];
    const float v_raw = lbuf[lp.v_off[layer] + h * head_dim + tid];

    const float wsq = warp_reduce_sum<32>(k_raw * k_raw);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsq;
    __syncthreads();
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv = rsqrtf(tot / float(head_dim) + eps);
    const float kn = k_raw * inv * lp.k_norm[layer][tid];
    s_k[tid] = kn;
    __syncthreads();

    const int pos = positions[row];
    float k_out = kn;
    if (tid < rot) {
        const int half = rot >> 1;
        const int p = tid < half ? tid : (tid - half);
        const float angle = float(pos) * powf(base, -2.f * float(p) / float(rot));
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        const float x0 = s_k[p];
        const float x1 = s_k[p + half];
        k_out = (tid < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
    }
    const int slot = pos % ring_cap;
    lp.ring_k[layer][size_t(slot) * lp.rk_stride[layer] + h * head_dim + tid] = __float2half_rn(k_out);
    lp.ring_v[layer][size_t(slot) * lp.rv_stride[layer] + h * head_dim + tid] = __float2half_rn(v_raw);
}

struct InjectSideCtx {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
    int8_t *fc_i8 = nullptr;
    float *fc_sc = nullptr;
    block_q8_1 *fc_q8 = nullptr;
    float *fc_out = nullptr;
    int8_t *fused_i8 = nullptr;
    float *fused_sc = nullptr;
    block_q8_1 *fused_q8 = nullptr;
    float *kv_out = nullptr;
    bool inited = false;
};

InjectSideCtx &inject_side_ctx() {
    static InjectSideCtx ctx[16]{};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    auto &c = ctx[dev];
    if (!c.inited) {
        int lo = 0, hi = 0;
        check(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        if (lo != hi)
            check(cudaStreamCreateWithPriority(&c.stream, cudaStreamNonBlocking, hi));
        else
            check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&c.ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming));
        check(cudaMalloc(&c.fc_i8, size_t(8) * 8 * 4096));
        check(cudaMalloc(&c.fc_sc, size_t(16) * sizeof(float)));
        check(cudaMalloc(&c.fc_q8, size_t(8) * (8 * 4096 / 32) * sizeof(block_q8_1)));
        check(cudaMalloc(&c.fc_out, size_t(8) * 4096 * sizeof(float)));
        check(cudaMalloc(&c.fused_i8, size_t(8) * 4096));
        check(cudaMalloc(&c.fused_sc, size_t(16) * sizeof(float)));
        check(cudaMalloc(&c.fused_q8, size_t(8) * (4096 / 32) * sizeof(block_q8_1)));
        check(cudaMalloc(&c.kv_out, size_t(DFlashInjectSpec::kMaxLayers) * 8 * 4096 * sizeof(float)));
        c.inited = true;
    }
    return c;
}

void launch_inject_gemm(int kind, const void *w_data, int K, int N, int M,
                        const int8_t *x_i8, const float *x_sc, const block_q8_1 *x_q8,
                        float *y_out, cudaStream_t s) {
    if (kind == 0) {
        const int8_t *w_i8 = nullptr;
        const float *w_sc = nullptr;
        int8_weight_ptrs(w_data, N, K, w_i8, w_sc);
        if (M <= 8 && N >= 512 && (K & 63) == 0) {
            if (N >= 4096) {
                launch_pdl(dense_int8_decode_tc<2>, dim3((N + 31) / 32), dim3(128), 0, s, w_i8, w_sc, x_i8, x_sc, y_out, M, N, K);
            } else if (K >= 2048 && (K & 511) == 0) {
                launch_pdl(dense_int8_decode_tc<8>, dim3((N + 15) / 16), dim3(256), 0, s, w_i8, w_sc, x_i8, x_sc, y_out, M, N, K);
            } else {
                launch_pdl(dense_int8_decode_tc<4>, dim3((N + 15) / 16), dim3(128), 0, s, w_i8, w_sc, x_i8, x_sc, y_out, M, N, K);
            }
        } else {
            auto run_v3 = [&]<int T>() {
                if (N <= 512 && K >= 4096)
                    launch_pdl(dense_int8_decode_v3<T, 0, false>, dim3(N, 1), dim3(256), 0, s,
                        w_i8, w_sc, x_i8, x_sc, y_out, M, N, K, (float *)nullptr, 0, 4);
                else if (N <= 1024)
                    launch_pdl(dense_int8_decode_v3<T, 1, false>, dim3(N, 1), dim3(128), 0, s,
                        w_i8, w_sc, x_i8, x_sc, y_out, M, N, K, (float *)nullptr, 0, 4);
                else
                    launch_pdl(dense_int8_decode_v3<T, 2, false>, dim3((N + 1) / 2, 1), dim3(64), 0, s,
                        w_i8, w_sc, x_i8, x_sc, y_out, M, N, K, (float *)nullptr, 0, 4);
            };
            switch (M) {
            case 1: run_v3.template operator()<1>(); break;
            case 2: run_v3.template operator()<2>(); break;
            case 3: run_v3.template operator()<3>(); break;
            case 4: run_v3.template operator()<4>(); break;
            case 5: run_v3.template operator()<5>(); break;
            case 6: run_v3.template operator()<6>(); break;
            case 7: run_v3.template operator()<7>(); break;
            default: run_v3.template operator()<8>(); break;
            }
        }
    } else if (kind == 1) {
        const int groups = K / 64;
        const auto *w_ptr = static_cast<const uint32_t *>(w_data);
        if (M >= 2 && groups >= 4) {
            const dim3 grid((N + 15) / 16, 1);
            af4_rows_tc<8><<<grid, 128, 0, s>>>(w_ptr, x_q8, y_out, groups, N, M);
        } else {
            const int threads = N >= 2048 ? 256 : 128, warps = threads / 32;
            const size_t smem = size_t(M) * groups * 2 * sizeof(block_q8_1);
            const dim3 grid((N + warps - 1) / warps, 1);
            if (smem <= 45056)
                af4_rows<1, true><<<grid, threads, smem, s>>>(w_ptr, x_q8, y_out, groups, N, M);
            else
                af4_rows<1, false><<<grid, threads, 0, s>>>(w_ptr, x_q8, y_out, groups, N, M);
        }
    } else {
        const int blocks = K / 32;
        const auto *w_ptr = static_cast<const block_q8_0 *>(w_data);
        auto run_q8 = [&]<int T>() {
            const size_t shared = size_t(M) * blocks * sizeof(block_q8_1);
            if (shared <= 49152) {
                const int threads = N <= 512 ? 64 : N < 2048 ? 128 : 256;
                const int per_block = threads / 32;
                q8_small_rows<T><<<(N + per_block - 1) / per_block, threads, shared, s>>>(w_ptr, x_q8, y_out, blocks, N);
            } else {
                q8_staged_rows<T><<<(N + 3) / 4, 128, 0, s>>>(w_ptr, x_q8, y_out, blocks, N);
            }
        };
        switch (M) {
        case 1: run_q8.template operator()<1>(); break;
        case 2: run_q8.template operator()<2>(); break;
        case 3: run_q8.template operator()<3>(); break;
        case 4: run_q8.template operator()<4>(); break;
        case 5: run_q8.template operator()<5>(); break;
        case 6: run_q8.template operator()<6>(); break;
        case 7: run_q8.template operator()<7>(); break;
        default: run_q8.template operator()<8>(); break;
        }
    }
}
} // namespace

Tensor *cuda_dflash_inject_run(ggml_context *c, Tensor *positions, Tensor *const *taps, int n_taps,
                               const DFlashInjectSpec &spec) {
    GGML_ASSERT(n_taps >= 1 && n_taps <= DFlashInjectSpec::kMaxTaps);
    GGML_ASSERT(spec.n_layers >= 1 && spec.n_layers <= DFlashInjectSpec::kMaxLayers);
    GGML_ASSERT(spec.n_rows >= 1 && spec.n_rows <= 8 && spec.head_dim == 128 && spec.hidden <= 4096);
    (void)inject_side_ctx();
    Tensor *args[1 + DFlashInjectSpec::kMaxTaps];
    args[0] = positions;
    for (int i = 0; i < n_taps; ++i) args[1 + i] = taps[i];
    auto *tok = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 1 + n_taps, require_cuda, 1, nullptr);
    static std::mutex spec_mu;
    static std::vector<std::unique_ptr<DFlashInjectSpec>> spec_pool;
    DFlashInjectSpec *sp = nullptr;
    {
        std::lock_guard<std::mutex> lock(spec_mu);
        spec_pool.push_back(std::make_unique<DFlashInjectSpec>(spec));
        sp = spec_pool.back().get();
    }
    qwenedge_cuda_attach(tok, [](Tensor *t, cudaStream_t stream, void *user) {
        const auto &sp = *static_cast<const DFlashInjectSpec *>(user);
        auto &ctx = inject_side_ctx();
        cudaStream_t s = stream;
        if (sp.async_side_stream) {
            check(cudaEventRecord(ctx.ready, stream));
            check(cudaStreamWaitEvent(ctx.stream, ctx.ready, 0));
            s = ctx.stream;
        }
        DFlashTapPtrs tp{};
        for (int i = 0; i < sp.n_taps; ++i) tp.p[i] = static_cast<const float *>(t->src[1 + i]->data);
        const int M = sp.n_rows;
        const int K_fc = sp.fc_k;
        if (sp.fc_kind == 0) {
            dflash_concat_quant_i8_kernel<<<M, 512, 0, s>>>(tp, sp.n_taps, sp.hidden, ctx.fc_i8, ctx.fc_sc);
        } else {
            dflash_concat_quant_q8_1_kernel<<<dim3((K_fc + 255) / 256, M), 256, 0, s>>>(tp, sp.n_taps, sp.hidden, ctx.fc_q8);
        }
        launch_inject_gemm(sp.fc_kind, sp.fc_data, K_fc, sp.fc_n, M, ctx.fc_i8, ctx.fc_sc, ctx.fc_q8, ctx.fc_out, s);

        bool need_i8 = false, need_q8 = false;
        for (int l = 0; l < sp.n_layers; ++l) {
            if (sp.kv_kind[l] == 0) need_i8 = true;
            else need_q8 = true;
        }
        const size_t norm_smem = size_t(sp.hidden) * sizeof(float);
        if (need_i8) {
            dflash_norm_quant_kernel<true><<<M, 512, norm_smem, s>>>(
                ctx.fc_out, sp.enc_norm_w, sp.hidden, sp.eps, ctx.fused_i8, ctx.fused_sc);
        }
        if (need_q8) {
            dflash_norm_quant_kernel<false><<<M, 512, 0, s>>>(
                ctx.fc_out, sp.enc_norm_w, sp.hidden, sp.eps, ctx.fused_q8, nullptr);
        }
        constexpr size_t kKvLayerStride = size_t(8) * 4096;
        DFlashLayerPtrs lp{};
        for (int l = 0; l < sp.n_layers; ++l) {
            float *dst_kv = ctx.kv_out + size_t(l) * kKvLayerStride;
            launch_inject_gemm(sp.kv_kind[l], sp.kv_data[l], sp.hidden, sp.kv_n[l], M,
                               ctx.fused_i8, ctx.fused_sc, ctx.fused_q8, dst_kv, s);
            lp.k_norm[l] = sp.k_norm_w[l];
            lp.ring_k[l] = static_cast<__half *>(sp.ring_k[l]);
            lp.ring_v[l] = static_cast<__half *>(sp.ring_v[l]);
            lp.kv_n[l] = sp.kv_n[l];
            lp.k_off[l] = sp.k_off[l];
            lp.v_off[l] = sp.v_off[l];
            lp.rk_stride[l] = sp.ring_k_stride[l];
            lp.rv_stride[l] = sp.ring_v_stride[l];
        }
        dflash_inject_kv_ring_write_kernel<<<dim3(sp.kv_heads, M, sp.n_layers), 128, 0, s>>>(
            ctx.kv_out, kKvLayerStride, static_cast<const int *>(t->src[0]->data), lp,
            sp.kv_heads, sp.head_dim, sp.rot, sp.ring_cap, sp.eps, sp.base);
        if (sp.async_side_stream) {
            check(cudaEventRecord(ctx.done, s));
        }
        check(cudaPeekAtLastError());
    }, sp, /*capturable=*/true);
    ggml_set_name(tok, spec.async_side_stream ? "dflash_inject_async" : "dflash_inject_fused");
    return tok;
}

Tensor *cuda_dflash_inject_join(ggml_context *c, Tensor *dep_picks, Tensor *inject_tok,
                                Tensor *positions, Tensor *const *taps, int n_taps) {
    Tensor *args[3 + DFlashInjectSpec::kMaxTaps];
    args[0] = dep_picks;
    args[1] = inject_tok;
    args[2] = positions;
    const int keep = n_taps <= 7 ? n_taps : 7;
    for (int i = 0; i < keep; ++i) args[3 + i] = taps[i];
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 3 + keep, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(node, [](Tensor *, cudaStream_t stream, void *) {
        auto &ctx = inject_side_ctx();
        check(cudaStreamWaitEvent(stream, ctx.done, 0));
    }, nullptr, /*capturable=*/true);
    ggml_set_name(node, "dflash_inject_join");
    return node;
}

Tensor *dense_int8_shared_ffn_hi(ggml_context *c, Tensor *gate_up_w, Tensor *down_w, Tensor *x_f32, Tensor *active_rows, Tensor *qx_blk32) {
    const int K_in   = int(gate_up_w->ne[0]), N_gu   = int(gate_up_w->ne[1]);
    const int K_down = int(down_w->ne[0]),    N_down = int(down_w->ne[1]);
    const int M = int(x_f32->ne[1]);
    GGML_ASSERT(M >= 1 && M <= 8 && N_gu == 2 * K_down && (K_in & 63) == 0 && (K_down & 63) == 0);
    GGML_ASSERT(size_t(M) * size_t(K_in) <= 24576 && size_t(M) * size_t(N_gu) <= 8 * 4096);
    (void)shared_hi_ctx();
    const bool use_blk32 = qx_blk32 != nullptr && qx_blk32->op_params[6] == 1;
    Tensor *args[5];
    int n_args = 0;
    args[n_args++] = gate_up_w;
    args[n_args++] = down_w;
    args[n_args++] = use_blk32 ? qx_blk32 : x_f32;
    if (active_rows) args[n_args++] = active_rows;
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, N_down, M, 1, 1, args, n_args, require_cuda, 1, nullptr);
    out->op_params[6] = use_blk32 ? 1 : 0;
    out->op_params[7] = M;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        auto &ctx = shared_hi_ctx();
        const auto *gu_w = t->src[0];
        const auto *dn_w = t->src[1];
        const auto *x    = t->src[2];
        const int *act_ptr = t->src[3] ? static_cast<const int *>(t->src[3]->data) : nullptr;
        const int K_in   = int(gu_w->ne[0]), N_gu   = int(gu_w->ne[1]);
        const int K_down = int(dn_w->ne[0]), N_down = int(dn_w->ne[1]);
        const int M      = t->op_params[7];
        const bool use_blk32 = (t->op_params[6] == 1);
        const int8_t *gu_i8 = nullptr, *dn_i8 = nullptr;
        const float  *gu_sc = nullptr, *dn_sc = nullptr;
        int8_weight_ptrs(gu_w->data, N_gu,   K_in,   gu_i8, gu_sc);
        int8_weight_ptrs(dn_w->data, N_down, K_down, dn_i8, dn_sc);

        check(cudaEventRecord(ctx.ready, stream));
        check(cudaStreamWaitEvent(ctx.stream, ctx.ready, 0));
        if (use_blk32) {
            int8_t *x_i8 = nullptr;
            __half *x_blk_sc = nullptr;
            int8_blk64_act_ptrs(x->data, M, K_in, x_i8, x_blk_sc);
            launch_pdl(dense_int8_decode_tc_blk64<8>, dim3((N_gu + 15) / 16), dim3(256), 0, ctx.stream,
                       gu_i8, gu_sc, x_i8, x_blk_sc, ctx.mid, M, N_gu, K_in);
        } else {
            launch_pdl(int8_quantize_rows_small_kernel, dim3(M), dim3(256), 0, ctx.stream,
                       static_cast<const float *>(x->data), ctx.x_i8, ctx.x_sc, M, K_in);
            launch_pdl(dense_int8_decode_tc<8>, dim3((N_gu + 15) / 16), dim3(256), 0, ctx.stream,
                       gu_i8, gu_sc, ctx.x_i8, ctx.x_sc, ctx.mid, M, N_gu, K_in);
        }
        launch_pdl(int8_swiglu_quantize_rows_small_kernel, dim3(M), dim3(256), 0, ctx.stream,
                   ctx.mid, ctx.mid_i8, ctx.mid_sc, M, K_down, act_ptr);
        if (K_down >= 2048 && (K_down & 511) == 0) {
            launch_pdl(dense_int8_decode_tc<8>, dim3((N_down + 15) / 16), dim3(256), 0, ctx.stream,
                       dn_i8, dn_sc, ctx.mid_i8, ctx.mid_sc, static_cast<float *>(t->data), M, N_down, K_down);
        } else {
            launch_pdl(dense_int8_decode_tc<4>, dim3((N_down + 15) / 16), dim3(128), 0, ctx.stream,
                       dn_i8, dn_sc, ctx.mid_i8, ctx.mid_sc, static_cast<float *>(t->data), M, N_down, K_down);
        }
        check(cudaEventRecord(ctx.done, ctx.stream));
        ctx.pending_wait = true;
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_shared_ffn_hi");
    return out;
}

__global__ void __launch_bounds__(256) dense_f32_small_n_hi_kernel(
        const float *__restrict__ w, const float *__restrict__ x, float *__restrict__ out,
        int M, int N, int K, const int *__restrict__ active_rows) {
    const int row = int(blockIdx.x);
    if (row >= N) return;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int live = active_rows ? min(M, max(1, *active_rows)) : M;
    const int K4 = K >> 2;
    const float4 *wp = reinterpret_cast<const float4 *>(w + size_t(row) * K);
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 wv = __ldg(wp + i);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < live) {
                const float4 xv = __ldg(reinterpret_cast<const float4 *>(x + size_t(t) * K) + i);
                acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
            }
        }
    }
    __shared__ float s_red[8][8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < live) {
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) s_red[t][warp] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
        if (tid < live) {
            #pragma unroll
            for (int w_i = 0; w_i < 8; ++w_i) sum += s_red[tid][w_i];
        }
        out[size_t(tid) * N + row] = sum;
    }
}

Tensor *dense_int8_product_hi(ggml_context *c, Tensor *weight, Tensor *x_f32, Tensor *active_rows) {
    GGML_ASSERT(weight && x_f32 && x_f32->type == GGML_TYPE_F32 && x_f32->ne[1] <= 8);
    (void)shared_hi_ctx();
    Tensor *args[]{weight, x_f32, active_rows};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x_f32->ne[1], 1, 1,
                               args, active_rows ? 3 : 2, require_cuda, 1, nullptr);
    out->op_params[6] = (weight->type == GGML_TYPE_F32) ? 1 : 0;
    qwenedge_cuda_attach(out, [](ggml_tensor *t, cudaStream_t stream, void *) {
        auto &ctx = shared_hi_ctx();
        const auto *w = t->src[0], *x = t->src[1];
        const int *act_ptr = t->src[2] ? static_cast<const int *>(t->src[2]->data) : nullptr;
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = int(x->ne[1]);
        check(cudaEventRecord(ctx.ready, stream));
        check(cudaStreamWaitEvent(ctx.stream, ctx.ready, 0));
        if (t->op_params[6] == 1) {
            dense_f32_small_n_hi_kernel<<<dim3(N), dim3(256), 0, ctx.stream>>>(
                static_cast<const float *>(w->data), static_cast<const float *>(x->data),
                static_cast<float *>(t->data), M, N, K, act_ptr);
        } else {
            const int8_t *w_i8 = nullptr;
            const float  *w_sc = nullptr;
            int8_weight_ptrs(w->data, N, K, w_i8, w_sc);
            if (N <= 256 && (K & 3) == 0) {
                launch_pdl(dense_int8_decode_small_n_f32in_kernel, dim3(N), dim3(256), 0, ctx.stream,
                           w_i8, w_sc, static_cast<const float *>(x->data), static_cast<float *>(t->data), M, N, K, act_ptr);
            } else {
                launch_pdl(dense_int8_decode_tc_f32in<4, false>, dim3((N + 15) / 16), dim3(128),
                           size_t(M) * size_t(K), ctx.stream,
                           w_i8, w_sc, static_cast<const float *>(x->data), static_cast<float *>(t->data), M, N, K, act_ptr);
            }
        }
        check(cudaEventRecord(ctx.done, ctx.stream));
        ctx.pending_wait = true;
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_int8_product_hi");
    return out;
}


static void hc_down_scratch(int32_t *&partials, int32_t *&done) {
    static int32_t *s_part[16]{};
    static int32_t *s_done[16]{};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    if (!s_part[dev]) {
        // Up to 64 tiles (N <= 1024) * 128 ints + 64 counters
        check(cudaMalloc(&s_part[dev], 64 * 128 * sizeof(int32_t)));
        check(cudaMemset(s_part[dev], 0, 64 * 128 * sizeof(int32_t)));
        check(cudaMalloc(&s_done[dev], 64 * sizeof(int32_t)));
        check(cudaMemset(s_done[dev], 0, 64 * sizeof(int32_t)));
    }
    partials = s_part[dev];
    done = s_done[dev];
}

Tensor *dense_int8_hc_down_activate(ggml_context *c, Tensor *merged_weight, Tensor *qx, int branches,
                                    Tensor *&lo_out, Tensor *&inj_out) {
    const int N = int(merged_weight->ne[1]), M = qx->op_params[7];
    const int rank = N - branches;
    GGML_ASSERT(M >= 1 && M <= 8 && branches == 4 && rank > 0);
    Tensor *args[] = {merged_weight, qx};
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(N) * M, 1, 1, 1, args, 2, require_cuda, 1, nullptr);
    node->op_params[6] = rank;
    node->op_params[7] = branches;
    qwenedge_cuda_attach(node, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *qx = t->src[1];
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = qx->op_params[7];
        const int rank = t->op_params[6], branches = t->op_params[7];
        const int8_t *w_i8 = nullptr;
        const float *w_sc = nullptr;
        int8_weight_ptrs(w->data, N, K, w_i8, w_sc);
        int8_t *x_i8 = nullptr;
        float *x_sc = nullptr;
        int8_act_ptrs(qx->data, M, K, x_i8, x_sc);
        auto *lo_ptr = static_cast<float *>(t->data);
        auto *inj_ptr = lo_ptr + size_t(rank) * size_t(M);
        if (M >= 6 && (K & 63) == 0 && N <= 1024) {
            int32_t *partials = nullptr, *done = nullptr;
            hc_down_scratch(partials, done);
            const int n_tiles = (N + 15) / 16;
            launch_pdl(dense_int8_hc_down_tc_kernel<8>, dim3(n_tiles, 8), dim3(128), 0, stream,
                w_i8, w_sc, x_i8, x_sc, lo_ptr, inj_ptr, partials, done, M, N, K, rank, branches);
            check(cudaPeekAtLastError());
            return;
        }
        auto launch = [&]<int T>() {
            launch_pdl(dense_int8_decode_v3<T, 0, true>, dim3(N, 1), dim3(256), 0, stream,
                w_i8, w_sc, x_i8, x_sc, lo_ptr, M, N, K, inj_ptr, rank, branches);
        };
        switch (M) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        default: launch.template operator()<8>(); break;
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(node, "dense_int8_hc_down_activate");
    { int32_t *p_ = nullptr, *d_ = nullptr; hc_down_scratch(p_, d_); }
    lo_out = ggml_view_2d(c, node, rank, M, size_t(rank) * sizeof(float), 0);
    inj_out = ggml_view_2d(c, node, branches, M, size_t(branches) * sizeof(float), size_t(rank) * size_t(M) * sizeof(float));
    return node;
}

Tensor *dense_bf16_cast(ggml_context *c, Tensor *x) {
    GGML_ASSERT(ggml_is_matrix(x) && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && (x->ne[0] % 4) == 0);
    Tensor *args[] = {x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_BF16, x->ne[0], x->ne[1], 1, 1, args, 1, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const size_t n4 = ggml_nelements(t) / 4;
        if (t->src[0]->type == GGML_TYPE_F16) {
            f16_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
                static_cast<const __half *>(t->src[0]->data),
                static_cast<__nv_bfloat16 *>(t->data), n4);
        } else {
            f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data),
                static_cast<__nv_bfloat16 *>(t->data), n4);
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_bf16_cast");
    return out;
}

Tensor *dense_bf16_prefill_cublas(ggml_context *c, Tensor *weight, Tensor *x_bf16) {
    Tensor *args[] = {weight, x_bf16};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x_bf16->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = int(a->ne[1]);
        auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
        if (!handle) GGML_ABORT("dense_bf16_prefill_cublas missing GGML cuBLAS handle");
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w->data, CUDA_R_16BF, K,
                         a->data, CUDA_R_16BF, K,
                         &beta,
                         t->data, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            GGML_ABORT("dense_bf16_prefill_cublas cublasGemmEx failed");
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(out, "dense_bf16_prefill_cublas");
    return out;
}

Tensor *dense_bf16_prefill_mma(ggml_context *c, Tensor *weight, Tensor *x_in) {
    GGML_ASSERT((weight->type == GGML_TYPE_BF16 || weight->type == GGML_TYPE_I16) &&
                (x_in->type == GGML_TYPE_F32 || x_in->type == GGML_TYPE_F16) && (weight->ne[0] % 64) == 0);
    Tensor *args[] = {weight, x_in};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x_in->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *x = t->src[1];
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = int(x->ne[1]);
        const dim3 grid((N + 63) / 64, (M + 127) / 128);
        if (x->type == GGML_TYPE_F16) {
            bf16_prefill_mma_f32in_kernel<true><<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(w->data),
                x->data, static_cast<float *>(t->data), M, N, K);
        } else {
            bf16_prefill_mma_f32in_kernel<false><<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(w->data),
                x->data, static_cast<float *>(t->data), M, N, K);
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_bf16_prefill_mma");
    return out;
}

Tensor *dense_bf16_decode_v4(ggml_context *c, Tensor *weight, Tensor *x_bf16) {
    GGML_ASSERT(weight->type == GGML_TYPE_BF16 && x_bf16->type == GGML_TYPE_BF16);
    const int N = int(weight->ne[1]), M = int(x_bf16->ne[1]);
    Tensor *args[] = {weight, x_bf16};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, N, M, 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *x = t->src[1];
        const int K = int(w->ne[0]), N = int(w->ne[1]), M = int(t->ne[1]);
        const auto *wb = static_cast<const __nv_bfloat16 *>(w->data);
        const auto *xb = static_cast<const __nv_bfloat16 *>(x->data);
        auto *y = static_cast<float *>(t->data);
        const int tile_t = std::min(M, 8);
        const int grid_y = (M + tile_t - 1) / tile_t;
        auto launch_b = [&]<int T>() {
            if (N <= 1024)
                bf16_decode_v4<T, 1><<<dim3(N, grid_y), 128, 0, stream>>>(wb, xb, y, M, N, K);
            else if (N <= 4096)
                bf16_decode_v4<T, 2><<<dim3((N + 1) / 2, grid_y), 64, 0, stream>>>(wb, xb, y, M, N, K);
            else
                bf16_decode_v4<T, 4><<<dim3((N + 3) / 4, grid_y), 128, 0, stream>>>(wb, xb, y, M, N, K);
        };
        switch (tile_t) {
        case 1: launch_b.template operator()<1>(); break;
        case 2: launch_b.template operator()<2>(); break;
        case 3: launch_b.template operator()<3>(); break;
        case 4: launch_b.template operator()<4>(); break;
        case 5: launch_b.template operator()<5>(); break;
        case 6: launch_b.template operator()<6>(); break;
        case 7: launch_b.template operator()<7>(); break;
        default: launch_b.template operator()<8>(); break;
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "dense_bf16_decode_v4");
    return out;
}


Tensor *hc_bf16_mix(ggml_context *c, Tensor *weight, Tensor *lo, Tensor *normalized) {
    Tensor *args[] = {weight, lo, normalized};
    const int64_t hidden = normalized->ne[0], rows = lo->ne[1];
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, hidden, rows, 1, 1, args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const __nv_bfloat16 *>(t->src[0]->data);
        const auto *x = static_cast<const float *>(t->src[1]->data);
        const auto *norm = static_cast<const float *>(t->src[2]->data);
        auto *dst = static_cast<float *>(t->data);
        const int hidden = int(t->ne[0]), rows = int(t->ne[1]), rank = int(t->src[0]->ne[0]);
        auto launch = [&]<int T>() {
            mix_hc_rows_bf16<T><<<hidden / 4, 128, 0, stream>>>(w, x, norm, dst, hidden, rank);
        };
        switch (rows) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        default: launch.template operator()<8>(); break;
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "hc_bf16_mix");
    return out;
}

Tensor *dense_af4_rows(ggml_context *c, Tensor *weight, Tensor *q8) {
    GGML_ASSERT(weight->ne[0] % 36 == 0 && q8->ne[0] == weight->ne[0] / 36 * 2 * sizeof(block_q8_1));
    Tensor *args[]{weight, q8};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q8->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const int rows = int(t->ne[0]), tokens = int(t->ne[1]), groups = int(t->src[0]->ne[0] / 36);
        const auto *w_ptr = static_cast<const uint32_t *>(t->src[0]->data);
        const auto *x_ptr = static_cast<const block_q8_1 *>(t->src[1]->data);
        auto *y_ptr = static_cast<float *>(t->data);
        if (tokens >= 2 && groups >= 4) {
            const dim3 grid((rows + 15) / 16, (tokens + 7) / 8);
            af4_rows_tc<8><<<grid, 128, 0, stream>>>(w_ptr, x_ptr, y_ptr, groups, rows, tokens);
        } else {
            const int threads = rows >= 2048 ? 256 : 128, warps = threads / 32;
            const size_t smem = size_t(tokens) * groups * 2 * sizeof(block_q8_1);
            const dim3 grid((rows + warps - 1) / warps, 1);
            if (smem <= 45056)
                af4_rows<1, true><<<grid, threads, smem, stream>>>(w_ptr, x_ptr, y_ptr, groups, rows, tokens);
            else
                af4_rows<1, false><<<grid, threads, 0, stream>>>(w_ptr, x_ptr, y_ptr, groups, rows, tokens);
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *dense_indexed_vocabulary(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *ids, int tile_width) {
    GGML_ASSERT(((weight->type == GGML_TYPE_Q6_K && weight->ne[0] == 2048) ||
                 (weight->type == GGML_TYPE_Q8_0 && weight->ne[0] % 32 == 0) ||
                 (weight->type == GGML_TYPE_BF16 && weight->ne[0] % 8 == 0)) && ids->ne[0] % 16 == 0);
    Tensor *args[]{weight, q8, ids};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, ids->ne[0], q8->ne[1], 1, 1, args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, indexed_head_gpu, nullptr);
    out->op_params[6] = (weight->type == GGML_TYPE_Q8_0 || weight->type == GGML_TYPE_BF16) ? 0 : -1;
    out->op_params[7] = tile_width;
    return out;
}
void prepare_indexed_vocabulary(ggml_cgraph *graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto *t = ggml_graph_node(graph, i);
        if (qwenedge_cuda_op(t).launch != indexed_head_gpu || t->op_params[6] != -1) continue;
        int device = 0; probe_check(cudaGetDevice(&device));
        KernelShape shape{device, KernelFamily::IndexedHead, int(t->ne[1]), int(t->ne[0]),
                          t->op_params[7], int(t->src[0]->ne[1])};
        t->op_params[6] = select_cuda_kernel(shape, [&] { return calibrate_indexed_head(t); }).accelerated;
    }
}
Tensor *vocabulary_subset(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *tiles, int width) {
    Tensor *args[]{weight, q8, tiles};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, tiles->ne[0] * width, 1, 1, 1, args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        if (t->src[0]->type == GGML_TYPE_BF16) {
            const int K = int(t->src[0]->ne[0]), cols = int(t->ne[0]);
            const int group = int(t->ne[0] / t->src[2]->ne[0]);
            const size_t shared = size_t(K) * sizeof(__nv_bfloat16);
            bf16_vocabulary_subset_one<<<(cols + 7) / 8, 256, shared, stream>>>(
                static_cast<const __nv_bfloat16 *>(t->src[0]->data),
                static_cast<const float *>(t->src[1]->data),
                static_cast<float *>(t->data), static_cast<const int *>(t->src[2]->data),
                K, group, cols);
            check(cudaPeekAtLastError());
            return;
        }
        if (t->src[0]->type == GGML_TYPE_Q8_0) {
            const int blocks = int(t->src[0]->ne[0] / 32), cols = int(t->ne[0]);
            const int group = int(t->ne[0] / t->src[2]->ne[0]);
            if (q80p::is_repacked(t->src[0]->data)) {
                q80p::launch_subset_one(t->src[0]->data, static_cast<const block_q8_1 *>(t->src[1]->data),
                                        static_cast<float *>(t->data), static_cast<const int *>(t->src[2]->data),
                                        blocks, group, cols, stream);
                check(cudaPeekAtLastError());
                return;
            }
            const size_t shared = size_t(blocks) * sizeof(block_q8_1);
            q8_vocabulary_subset_one<<<(cols + 7) / 8, 256, shared, stream>>>(
                static_cast<const block_q8_0 *>(t->src[0]->data),
                static_cast<const block_q8_1 *>(t->src[1]->data),
                static_cast<float *>(t->data), static_cast<const int *>(t->src[2]->data),
                blocks, group, cols);
            check(cudaPeekAtLastError());
            return;
        }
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
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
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
    qwenedge_cuda_attach(result, launch_standard, nullptr);
    return result;
}
void q80p_ensure_repacked(Tensor *weight) {
    if (weight && weight->type == GGML_TYPE_Q8_0 && weight->data &&
        (weight->ne[0] == 2048 || weight->ne[0] == 2560) && weight->ne[1] >= 32768) {
        q80p::ensure_repacked(weight->data, int(weight->ne[1]), int(weight->ne[0] / 32));
    }
}

void q80p_ensure_proxy2(Tensor *weight, size_t min_headroom) {
    if (weight && weight->type == GGML_TYPE_Q8_0 && weight->data &&
        (weight->ne[0] == 2048 || weight->ne[0] == 2560) && weight->ne[1] >= 65536) {
        q80p::ensure_proxy2(weight->data, int(weight->ne[1]), int(weight->ne[0] / 32), min_headroom);
    }
}

bool q80p_has_proxy2(Tensor *weight) {
    return weight && weight->data && q80p::has_proxy2(weight->data);
}

void q80p_ensure_unpacked(Tensor *weight) {
    if (weight && weight->type == GGML_TYPE_Q8_0 && weight->data &&
        (weight->ne[0] == 2048 || weight->ne[0] == 2560)) {
        q80p::ensure_unpacked(weight->data, int(weight->ne[1]), int(weight->ne[0] / 32));
    }
}

bool dense_vocabulary_top16_supported(const Tensor *weight, int rows) {
    return weight && weight->type == GGML_TYPE_Q8_0 && weight->data && weight->buffer &&
           !ggml_backend_buffer_is_host(weight->buffer) &&
           (weight->ne[0] == 2048 || weight->ne[0] == 2560) &&
           weight->ne[1] >= 32768 && rows >= 1 && rows <= 15;
}

Tensor *dense_vocabulary_top16(ggml_context *c, Tensor *weight, Tensor *q8) {
    GGML_ASSERT(dense_vocabulary_top16_supported(weight, int(q8->ne[1])));
    Tensor *args[]{weight, q8};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, q80p::kTop16Shards * 32, q8->ne[1], 1, 1,
                               args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *x = static_cast<const block_q8_1 *>(t->src[1]->data);
        GGML_ASSERT(q80p::is_repacked(w->data));
        q80p::launch_vocabulary_top16(w->data, x, static_cast<float *>(t->data),
                                      int(w->ne[0] / 32), int(w->ne[1]), int(t->ne[1]), stream);
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}

Tensor *vocabulary_argmax(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *active_rows) {
    if (weight->type == GGML_TYPE_Q8_0 && weight->data &&
        (weight->ne[0] == 2048 || weight->ne[0] == 2560) && weight->ne[1] >= 32768) {
        q80p::ensure_repacked(weight->data, int(weight->ne[1]), int(weight->ne[0] / 32));
    }
    Tensor *args[]{weight, q8, active_rows};
    const int groups = int((weight->ne[1] + vocabulary_group_rows - 1) / vocabulary_group_rows);
    auto *partial = ggml_custom_4d(c, GGML_TYPE_I64, groups, q8->ne[1], 1, 1, args, active_rows ? 3 : 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(partial, [](Tensor *p, cudaStream_t stream, void *) {
        const auto *x = static_cast<const block_q8_1 *>(p->src[1]->data);
        auto *out = static_cast<unsigned long long *>(p->data);
        const int groups = int(p->ne[0]), rows = int(p->src[0]->ne[1]);
        if (p->src[0]->type == GGML_TYPE_BF16) {
            const auto *wb = static_cast<const __nv_bfloat16 *>(p->src[0]->data);
            const auto *xf = static_cast<const float *>(p->src[1]->data);
            const int K = int(p->src[0]->ne[0]);
            const int nt = int(p->ne[1]);
            auto launch_bf = [&]<int N>(const float *xp, unsigned long long *op) {
                const size_t shared = size_t(N) * K * sizeof(__nv_bfloat16);
                bf16_vocabulary_best<N><<<groups, 256, shared, stream>>>(wb, xp, op, K, rows);
            };
            if (nt <= 8 && size_t(nt) * K * sizeof(__nv_bfloat16) <= 49152) {
                switch (nt) {
                case 1: launch_bf.template operator()<1>(xf, out); break;
                case 2: launch_bf.template operator()<2>(xf, out); break;
                case 3: launch_bf.template operator()<3>(xf, out); break;
                case 4: launch_bf.template operator()<4>(xf, out); break;
                case 5: launch_bf.template operator()<5>(xf, out); break;
                case 6: launch_bf.template operator()<6>(xf, out); break;
                case 7: launch_bf.template operator()<7>(xf, out); break;
                default: launch_bf.template operator()<8>(xf, out); break;
                }
            } else {
                for (int first = 0; first < nt; first += 4) {
                    const int chunk = std::min(4, nt - first);
                    const float *xp = xf + size_t(first) * K;
                    unsigned long long *op = out + size_t(first) * groups;
                    switch (chunk) {
                    case 1: launch_bf.template operator()<1>(xp, op); break;
                    case 2: launch_bf.template operator()<2>(xp, op); break;
                    case 3: launch_bf.template operator()<3>(xp, op); break;
                    default: launch_bf.template operator()<4>(xp, op); break;
                    }
                }
            }
            check(cudaPeekAtLastError());
            return;
        }
        if (p->src[0]->type == GGML_TYPE_Q8_0) {
            const auto *wq8 = static_cast<const block_q8_0 *>(p->src[0]->data);
            const int *act_ptr = p->src[2] ? static_cast<const int *>(p->src[2]->data) : nullptr;
            const int blocks = int(p->src[0]->ne[0] / 32);
            const int nt = int(p->ne[1]);
            if (q80p::is_repacked(p->src[0]->data) && nt <= 8 && (blocks == 64 || blocks == 80)) {
                q80p::launch_vocabulary_best(p->src[0]->data, x, out, blocks, groups, rows, nt, act_ptr, stream);
                check(cudaPeekAtLastError());
                return;
            }
            auto launch_q8 = [&]<int N>(const block_q8_1 *xp, unsigned long long *op, const int *ap) {
                const size_t shared = size_t(N) * blocks * sizeof(block_q8_1);
                q8_vocabulary_best<N><<<groups, 256, shared, stream>>>(wq8, xp, op, blocks, rows, ap);
            };
            if (nt <= 8 && size_t(nt) * blocks * sizeof(block_q8_1) <= 49152) {
                switch (nt) {
                case 1: launch_q8.template operator()<1>(x, out, act_ptr); break;
                case 2: launch_q8.template operator()<2>(x, out, act_ptr); break;
                case 3: launch_q8.template operator()<3>(x, out, act_ptr); break;
                case 4: launch_q8.template operator()<4>(x, out, act_ptr); break;
                case 5: launch_q8.template operator()<5>(x, out, act_ptr); break;
                case 6: launch_q8.template operator()<6>(x, out, act_ptr); break;
                case 7: launch_q8.template operator()<7>(x, out, act_ptr); break;
                default: launch_q8.template operator()<8>(x, out, act_ptr); break;
                }
            } else {
                for (int first = 0; first < nt; first += 4) {
                    switch (std::min<int>(4, nt - first)) {
                    case 1: launch_q8.template operator()<1>(x, out, nullptr); break;
                    case 2: launch_q8.template operator()<2>(x, out, nullptr); break;
                    case 3: launch_q8.template operator()<3>(x, out, nullptr); break;
                    default: launch_q8.template operator()<4>(x, out, nullptr); break;
                    }
                    x += 4 * blocks;
                    out += 4 * groups;
                }
            }
            check(cudaPeekAtLastError());
            return;
        }
        const auto *w = static_cast<const block_q6_K *>(p->src[0]->data);
        auto launch = [&]<int N>() {
            raw_q6::vocabulary_best<vocabulary_group_rows / 8, N><<<groups, 256, 0, stream>>>(w, x, out, rows);
        };
        if (wide_vocab_policy(int(p->ne[1]))) {
            if (p->ne[1] == 5) launch.template operator()<5>();
            else launch.template operator()<6>();
            check(cudaPeekAtLastError());
            return;
        }
        // Keep the four-row kernel's register footprint for wider verification
        // batches. Each chunk has the same independent per-token reduction.
        for (int first = 0; first < p->ne[1]; first += 4) {
            switch (std::min<int64_t>(4, p->ne[1] - first)) {
            case 1: launch.template operator()<1>(); break;
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            default: launch.template operator()<4>();
            }
            x += 4 * (p->src[0]->ne[0] / 32);
            out += 4 * groups;
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    auto *result = ggml_custom_4d(c, GGML_TYPE_I32, q8->ne[1], 1, 1, 1, &partial, 1, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(result, [](Tensor *o, cudaStream_t stream, void *) {
        raw_q6::vocabulary_finish<<<int(o->ne[0]), 256, 0, stream>>>(static_cast<const unsigned long long *>(o->src[0]->data),
                                                                     int(o->src[0]->ne[0]), static_cast<int *>(o->data));
        check(cudaPeekAtLastError());
    }, nullptr);
    return result;
}
Tensor *dense_q8_rows(ggml_context *c, Tensor *weight, Tensor *q) {
    Tensor *inputs[]{weight, q};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, launch_q8_rows, nullptr);
    ggml_set_name(out, "q8_small_rows");
    return out;
}
Tensor *dense_bf16_rows(ggml_context *c, Tensor *weight, Tensor *x) {
    Tensor *inputs[]{weight, x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const __nv_bfloat162 *>(t->src[0]->data);
        const auto *x = static_cast<const float2 *>(t->src[1]->data);
        auto *y = static_cast<float *>(t->data);
        const int K = int(t->src[0]->ne[0]), rows = int(t->ne[0]), M = int(t->ne[1]);
        const int x_stride = int(t->src[1]->nb[1] / sizeof(float));
        if ((K & 7) == 0 && (x_stride & 1) == 0 && M >= 1 && M <= 8) {
            const auto *wb = static_cast<const __nv_bfloat16 *>(t->src[0]->data);
            const auto *xf = static_cast<const float *>(t->src[1]->data);
            const size_t smem = size_t(M) * size_t(std::min(K, 2048)) * sizeof(__nv_bfloat16);
            auto launch_b = [&]<int T>() {
                if (rows <= 1024)
                    bf16_rows_mv_v3<T, 1><<<dim3(rows, 1), 128, smem, stream>>>(wb, xf, y, M, rows, K, x_stride);
                else
                    bf16_rows_mv_v3<T, 2><<<dim3((rows + 1) / 2, 1), 64, smem, stream>>>(wb, xf, y, M, rows, K, x_stride);
            };
            switch (M) {
            case 1: launch_b.template operator()<1>(); break;
            case 2: launch_b.template operator()<2>(); break;
            case 3: launch_b.template operator()<3>(); break;
            case 4: launch_b.template operator()<4>(); break;
            case 5: launch_b.template operator()<5>(); break;
            case 6: launch_b.template operator()<6>(); break;
            case 7: launch_b.template operator()<7>(); break;
            default: launch_b.template operator()<8>(); break;
            }
            check(cudaPeekAtLastError());
            return;
        }
        const int pairs = K / 2;
        const int stride2 = int(t->src[1]->nb[1] / sizeof(float2));
        switch (t->ne[1]) {
        case 1: bf16_rows_mv<1><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 2: bf16_rows_mv<2><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 3: bf16_rows_mv<3><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 4: bf16_rows_mv<4><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 5: bf16_rows_mv<5><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 6: bf16_rows_mv<6><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 7: bf16_rows_mv<7><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        case 8: bf16_rows_mv<8><<<rows, 256, 0, stream>>>(w, x, y, pairs, rows, stride2); break;
        default: GGML_ABORT("Unsupported BF16 row count");
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    ggml_set_name(out, "bf16_rows_mv");
    return out;
}
Tensor *hc_q8_down(ggml_context *c, Tensor *weight, Tensor *q) {
    Tensor *args[]{weight, q};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = static_cast<const block_q8_0 *>(t->src[0]->data);
        const auto *a = static_cast<const block_q8_1 *>(t->src[1]->data);
        const int rows = int(t->ne[0]);
        const int blocks = int(t->src[0]->ne[0] / 32);
        auto *out = static_cast<float *>(t->data);
        auto run = [&]<int T>() {
            if (blocks == 320)
                hc_down_rows<T, 4, 320><<<rows, 128, 0, stream>>>(w, a, out, rows);
            else
                hc_down_rows<T, 4, 256><<<rows, 128, 0, stream>>>(w, a, out, rows);
        };
        switch (t->ne[1]) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
        default: GGML_ABORT("Unsupported HC down row count");
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *hc_q8_down_inject(ggml_context *c, Tensor *down_weight, Tensor *inject_weight, Tensor *q, Tensor *normalized) {
    Tensor *args[]{down_weight, q, inject_weight, normalized};
    const int64_t total_rows = down_weight->ne[1] + inject_weight->ne[1] * 4;
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, total_rows, q->ne[1], 1, 1, args, 4, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *dw = static_cast<const block_q8_0 *>(t->src[0]->data);
        const auto *a  = static_cast<const block_q8_1 *>(t->src[1]->data);
        const auto *iw = static_cast<const float *>(t->src[2]->data);
        const auto *xn = static_cast<const float *>(t->src[3]->data);
        const int down_rows = int(t->src[0]->ne[1]);
        const int inj_rows  = int(t->src[2]->ne[1]);
        const int blocks    = int(t->src[0]->ne[0] / 32);
        auto *out = static_cast<float *>(t->data);
        auto run = [&]<int T>() {
            if (blocks == 320)
                hc_down_inject_rows<T, 4, 320, 4><<<down_rows + inj_rows * 4, 128, 0, stream>>>(
                    dw, a, iw, xn, out, down_rows, inj_rows);
            else
                hc_down_inject_rows<T, 4, 256, 4><<<down_rows + inj_rows * 4, 128, 0, stream>>>(
                    dw, a, iw, xn, out, down_rows, inj_rows);
        };
        switch (t->ne[1]) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
        default: GGML_ABORT("Unsupported HC down+inject row count");
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    ggml_set_name(out, "hc_q8_down_inject");
    return out;
}
Tensor *hc_q8_mix(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *normalized,
                  Tensor **packed, Tensor *&routed) {
    Tensor *inputs[]{weight, q8, normalized};
    const int64_t hidden = normalized->ne[0];
    const int64_t bytes = packed ? (hidden / 32) * sizeof(block_q8_1) : 0;
    const int copies = q8->ne[1] > 4 ? 2 : 1;
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, hidden + copies * bytes / sizeof(float), q8->ne[1],
                               1, 1, inputs, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, launch_hc_mix, nullptr);
    ggml_set_name(out, "hc_project_mix");
    if (packed) {
        const int64_t rows = q8->ne[1];
        auto view = [&](int i) {
            auto *v = ggml_view_2d(c, out, bytes / sizeof(float), rows, bytes,
                                   rows * (hidden * sizeof(float) + i * bytes));
            v->type = GGML_TYPE_I8;
            v->ne[0] = bytes;
            v->nb[0] = 1;
            return v;
        };
        *packed = view(0);
        routed = copies == 2 ? view(1) : *packed;
        return ggml_view_2d(c, out, hidden, rows, hidden * sizeof(float), 0);
    }
    return out;
}

namespace {
static size_t align256_bytes(size_t n) { return (n + 255u) & ~size_t(255u); }

__global__ void dequant_q6_k_to_f16(const block_q6_K *__restrict__ w, __half *__restrict__ dst, int total_blocks) {
    const int blk_idx = int(blockIdx.x);
    if (blk_idx >= total_blocks) return;
    const block_q6_K &b = w[blk_idx];
    const float d = __half2float(b.d);
    const int tid = int(threadIdx.x); // 0..63, 4 elements per thread = 256 elements per block
    const int ip = tid >> 5;          // 0 or 1 (which 128-elem half)
    const int il = tid & 31;          // 0..31
    const int is = 8 * ip + (il >> 4);
    const uint8_t *ql = b.ql + 64 * ip;
    const uint8_t *qh = b.qh + 32 * ip;
    const int8_t  *sc = b.scales;
    const uint8_t ql0 = ql[il];
    const uint8_t ql1 = ql[il + 32];
    const uint8_t qhv = qh[il];
    const int8_t q1 = int8_t(((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
    const int8_t q2 = int8_t(((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
    const int8_t q3 = int8_t(((ql0 >> 4)  | (((qhv >> 4) & 3) << 4)) - 32);
    const int8_t q4 = int8_t(((ql1 >> 4)  | (((qhv >> 6) & 3) << 4)) - 32);
    __half *out = dst + size_t(blk_idx) * 256 + 128 * ip;
    out[il +  0] = __float2half_rn(d * float(sc[is + 0]) * float(q1));
    out[il + 32] = __float2half_rn(d * float(sc[is + 2]) * float(q2));
    out[il + 64] = __float2half_rn(d * float(sc[is + 4]) * float(q3));
    out[il + 96] = __float2half_rn(d * float(sc[is + 6]) * float(q4));
}

__global__ void dequant_q8_0_to_f16(const block_q8_0 *__restrict__ w, __half *__restrict__ dst, int total_blocks) {
    // 1 warp (32 threads) per block_q8_0 (32 elements), 8 warps = 256 threads/CTA
    const int blk = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    if (blk >= total_blocks) return;
    const int lane = int(threadIdx.x) & 31;
    const block_q8_0 &b = w[blk];
    const float d = __half2float(b.d);
    dst[size_t(blk) * 32 + lane] = __float2half_rn(d * float(b.qs[lane]));
}

__global__ void f32_to_f16_vec4(const float *__restrict__ src, __half *__restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = reinterpret_cast<const float4 *>(src)[i];
        const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        reinterpret_cast<uint2 *>(dst)[i] = make_uint2(*reinterpret_cast<const unsigned *>(&h0),
                                                       *reinterpret_cast<const unsigned *>(&h1));
    }
}

__global__ void f16_to_f32_vec4(const __half *__restrict__ src, float *__restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        const uint2 h = reinterpret_cast<const uint2 *>(src)[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&h.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&h.y));
        reinterpret_cast<float4 *>(dst)[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

// Fused dsv4_hc_pre directly from FP16 gates [4*H, M] and FP32 normalized [H, 4, M] -> FP32 out [H, M]
// Eliminates writing and re-reading 67-84 MB of FP32 hc_up intermediate!
template <bool NormF16>
__global__ void hc_pre_from_f16_vec4(const __half *__restrict__ gates_f16,
                                     const void *__restrict__ norm_ptr,
                                     float *__restrict__ out_f32,
                                     int hidden, int rows) {
    const int h4 = hidden >> 2;
    const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = rows * h4;
    if (idx >= total) return;
    const int r = idx / h4;
    const int c4 = idx % h4;
    const size_t base4 = size_t(r) * (4 * h4) + c4;
    const auto *g4 = reinterpret_cast<const uint2 *>(gates_f16);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const size_t off = base4 + size_t(b) * h4;
        const uint2 gh = g4[off];
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2 *>(&gh.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2 *>(&gh.y));
        float4 nv;
        if constexpr (NormF16) {
            const uint2 nh = reinterpret_cast<const uint2 *>(norm_ptr)[off];
            const float2 n0 = __half22float2(*reinterpret_cast<const __half2 *>(&nh.x));
            const float2 n1 = __half22float2(*reinterpret_cast<const __half2 *>(&nh.y));
            nv = make_float4(n0.x, n0.y, n1.x, n1.y);
        } else {
            nv = reinterpret_cast<const float4 *>(norm_ptr)[off];
        }
        // Match ggml_dsv4_hc_pre_gated: sum_b(norm[b] * sigmoid(gate[b])) * 0.25f
        acc.x = fmaf(nv.x, __frcp_rn(1.f + __expf(-g0.x)), acc.x);
        acc.y = fmaf(nv.y, __frcp_rn(1.f + __expf(-g0.y)), acc.y);
        acc.z = fmaf(nv.z, __frcp_rn(1.f + __expf(-g1.x)), acc.z);
        acc.w = fmaf(nv.w, __frcp_rn(1.f + __expf(-g1.y)), acc.w);
    }
    reinterpret_cast<float4 *>(out_f32)[idx] = make_float4(0.25f * acc.x, 0.25f * acc.y, 0.25f * acc.z, 0.25f * acc.w);
}

__device__ __forceinline__ int hc_swiz_off(int row, int col8) {
    return (row << 5) + ((col8 ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ unsigned hc_smem_addr(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void hc_cp_async16_ca(void *dst, const void *src, int src_bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(hc_smem_addr(dst)), "l"(src), "r"(src_bytes));
#else
    (void) dst; (void) src; (void) src_bytes;
#endif
}
__device__ __forceinline__ void hc_cp_async16_ca_full(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(hc_smem_addr(dst)), "l"(src));
#else
    (void) dst; (void) src;
#endif
}

// Fused HC prefill mix: computes gates[m, b, c] = W_up[b*hidden+c, :] . lo[m, :] via FP16-accum MMA
// (matching CUBLAS_COMPUTE_16F throughput/precision), stages norm[64][64] with 128B coalesced cp.async
// through s_w (zero extra SMEM -> 40 KB for K=256, 48 KB for K=320 -> 2 CTAs/SM under MaxShared),
// and stores out[64][64] with 256B coalesced float4 through dead s_x.
template <bool NormF16>
__global__ void __launch_bounds__(256, 2)
hc_mix_mma_f16_kernel(const __half *__restrict__ w_f16,
                      const __half *__restrict__ x_f16,
                      const void *__restrict__ norm_ptr,
                      float *__restrict__ out_f32,
                      int hidden, int M, int K) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) __half smem[];
    const int k_steps = K >> 5; // K / 32
    __half *s_x = smem;                                 // [k_steps][64][32] (>= 16 KB for K>=128)
    __half *s_w = smem + (size_t(k_steps) << 11);       // [2][64][32] (8 KB; reused as s_norm[64][64])

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1; // 0..3 (16 rows each)
    const int wn = warp & 1;  // 0..1 (32 cols each)

    const int m_tile = int(blockIdx.y) * 64;
    const int n_tile = int(blockIdx.x) * 64;

    const int ld_row = tid >> 2;  // 0..63
    const int ld_col8 = tid & 3;  // 0..3 (8 halfs = 16B)
    const int ld_off = hc_swiz_off(ld_row, ld_col8);

    // Load entire x tile [64, K] once into SMEM and reuse across all 4 branches.
    const int m_glob = m_tile + ld_row;
    const bool m_valid = m_glob < M;
    const int x_src_bytes = m_valid ? 16 : 0;
    const __half *x_row_ptr = x_f16 + size_t(m_valid ? m_glob : 0) * K + (ld_col8 << 3);
    for (int ks = 0; ks < k_steps; ++ks) {
        hc_cp_async16_ca(s_x + (ks << 11) + ld_off, x_row_ptr + (ks << 5), x_src_bytes);
    }

    // Prefetch branch 0, ks = 0 of W_up into s_w[0].
    const __half *w_base_ptr = w_f16 + size_t(n_tile + ld_row) * K + (ld_col8 << 3);
    hc_cp_async16_ca_full(s_w + ld_off, w_base_ptr);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    float out_acc[4][4] = {};
    const int lr0 = wm * 16 + (lane >> 2);
    const int lr1 = lr0 + 8;
    const int r0 = m_tile + lr0;
    const int r1 = m_tile + lr1;
    const int lc0 = wn * 32 + ((lane & 3) << 1);
    const int c0 = n_tile + lc0;
    const int a_row = wm * 16 + (lane & 15);
    const int a_c8_base = (lane >> 4) & 1;
    const int b_row_base = wn * 32 + (lane & 7);
    const int b_c8_base = (lane >> 3) & 1;

    // Cooperative 128B-coalesced norm[64][64] loader indices (8 threads per 128B row).
    const int nr_row0 = tid >> 3;         // 0..31
    const int nr_row1 = nr_row0 + 32;     // 32..63
    const int nr_col8 = tid & 7;          // 0..7
    const int nr_swiz0 = (nr_row0 << 6) + ((nr_col8 ^ (nr_row0 & 7)) << 3);
    const int nr_swiz1 = (nr_row1 << 6) + ((nr_col8 ^ (nr_row1 & 7)) << 3);
    const int nr_bytes0 = (m_tile + nr_row0 < M) ? 16 : 0;
    const int nr_bytes1 = (m_tile + nr_row1 < M) ? 16 : 0;
    const int nr_gm0 = (m_tile + nr_row0 < M) ? (m_tile + nr_row0) : 0;
    const int nr_gm1 = (m_tile + nr_row1 < M) ? (m_tile + nr_row1) : 0;

    for (int b = 0; b < 4; ++b) {
        const __half *w_b_ptr = w_base_ptr + size_t(b) * size_t(hidden) * K;
        unsigned gate[4][2] = {}; // FP16x2 accumulators (2x TensorCore throughput on sm_89/sm_120)

        for (int ks = 0; ks < k_steps; ++ks) {
            const int stage = ks & 1;
            if (ks + 1 < k_steps) {
                const int next_stage = (ks + 1) & 1;
                hc_cp_async16_ca_full(s_w + (next_stage << 11) + ld_off, w_b_ptr + ((ks + 1) << 5));
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            const __half *sx_k = s_x + (ks << 11);
            const __half *sw_k = s_w + (stage << 11);

#pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                unsigned a0, a1, a2, a3;
                const unsigned a_addr = hc_smem_addr(sx_k + hc_swiz_off(a_row, (k_sub << 1) + a_c8_base));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    unsigned b0, b1;
                    const unsigned b_addr = hc_smem_addr(sw_k + hc_swiz_off(b_row_base + (ni << 3), (k_sub << 1) + b_c8_base));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(gate[ni][0]), "+r"(gate[ni][1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            if (ks + 1 < k_steps) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }

        if constexpr (NormF16) {
            __syncthreads();
            const auto *norm_h = static_cast<const __half *>(norm_ptr);
            hc_cp_async16_ca(s_w + nr_swiz0, norm_h + (size_t(nr_gm0) * 4 + b) * hidden + n_tile + (nr_col8 << 3), nr_bytes0);
            hc_cp_async16_ca(s_w + nr_swiz1, norm_h + (size_t(nr_gm1) * 4 + b) * hidden + n_tile + (nr_col8 << 3), nr_bytes1);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc = lc0 + (ni << 3);
                const int c8 = lc >> 3;
                const int sub = lc & 7;
                const float2 g0 = __half22float2(*reinterpret_cast<const __half2 *>(&gate[ni][0]));
                const float2 g1 = __half22float2(*reinterpret_cast<const __half2 *>(&gate[ni][1]));
                const float2 nv0 = __half22float2(*reinterpret_cast<const __half2 *>(
                    s_w + (lr0 << 6) + ((c8 ^ (lr0 & 7)) << 3) + sub));
                const float2 nv1 = __half22float2(*reinterpret_cast<const __half2 *>(
                    s_w + (lr1 << 6) + ((c8 ^ (lr1 & 7)) << 3) + sub));
                out_acc[ni][0] = fmaf(nv0.x, __frcp_rn(1.f + __expf(-g0.x)), out_acc[ni][0]);
                out_acc[ni][1] = fmaf(nv0.y, __frcp_rn(1.f + __expf(-g0.y)), out_acc[ni][1]);
                out_acc[ni][2] = fmaf(nv1.x, __frcp_rn(1.f + __expf(-g1.x)), out_acc[ni][2]);
                out_acc[ni][3] = fmaf(nv1.y, __frcp_rn(1.f + __expf(-g1.y)), out_acc[ni][3]);
            }
            if (b + 1 < 4) {
                __syncthreads();
                hc_cp_async16_ca_full(s_w + ld_off, w_base_ptr + size_t(b + 1) * size_t(hidden) * K);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        } else {
            __syncthreads();
            if (b + 1 < 4) {
                hc_cp_async16_ca_full(s_w + ld_off, w_base_ptr + size_t(b + 1) * size_t(hidden) * K);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            const auto *norm_f = static_cast<const float *>(norm_ptr);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = c0 + (ni << 3);
                const float2 g0 = __half22float2(*reinterpret_cast<const __half2 *>(&gate[ni][0]));
                const float2 g1 = __half22float2(*reinterpret_cast<const __half2 *>(&gate[ni][1]));
                if (r0 < M) {
                    const float2 nv0 = __ldg(reinterpret_cast<const float2 *>(norm_f + (size_t(r0) * 4 + b) * hidden + col));
                    out_acc[ni][0] = fmaf(nv0.x, __frcp_rn(1.f + __expf(-g0.x)), out_acc[ni][0]);
                    out_acc[ni][1] = fmaf(nv0.y, __frcp_rn(1.f + __expf(-g0.y)), out_acc[ni][1]);
                }
                if (r1 < M) {
                    const float2 nv1 = __ldg(reinterpret_cast<const float2 *>(norm_f + (size_t(r1) * 4 + b) * hidden + col));
                    out_acc[ni][2] = fmaf(nv1.x, __frcp_rn(1.f + __expf(-g1.x)), out_acc[ni][2]);
                    out_acc[ni][3] = fmaf(nv1.y, __frcp_rn(1.f + __expf(-g1.y)), out_acc[ni][3]);
                }
            }
            if (b + 1 < 4) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    // Reuse dead s_x (>= 16 KB) as float s_out[64][64] for 256B-coalesced float4 global stores.
    __syncthreads();
    float *s_out = reinterpret_cast<float *>(s_x);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int lc = lc0 + (ni << 3);
        *reinterpret_cast<float2 *>(s_out + (lr0 << 6) + lc) =
            make_float2(0.25f * out_acc[ni][0], 0.25f * out_acc[ni][1]);
        *reinterpret_cast<float2 *>(s_out + (lr1 << 6) + lc) =
            make_float2(0.25f * out_acc[ni][2], 0.25f * out_acc[ni][3]);
    }
    __syncthreads();

    const int st_row0 = tid >> 4; // 0..15
    const int st_col4 = tid & 15; // 0..15 (16 x float4 = 64 floats = 256B per row)
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int lr = st_row0 + (rr << 4);
        const int gr = m_tile + lr;
        if (gr < M) {
            reinterpret_cast<float4 *>(out_f32 + size_t(gr) * hidden + n_tile)[st_col4] =
                reinterpret_cast<const float4 *>(s_out + (lr << 6))[st_col4];
        }
    }
#else
    (void) w_f16; (void) x_f16; (void) norm_ptr; (void) out_f32; (void) hidden; (void) M; (void) K;
#endif
}

} // namespace

Tensor *dense_q6_prefill_fp16(ggml_context *c, Tensor *weight, Tensor *x, bool f16_out) {
    Tensor *inputs[]{weight, x};
    auto *out = ggml_custom_4d(c, f16_out ? GGML_TYPE_F16 : GGML_TYPE_F32,
                               weight->ne[1], x->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]);
        const int M = int(a->ne[1]);
        const bool direct_f16 = (t->type == GGML_TYPE_F16);
        const size_t w_bytes = align256_bytes(size_t(K) * N * sizeof(__half));
        const size_t x_bytes = align256_bytes(size_t(K) * M * sizeof(__half));
        const size_t y_bytes = direct_f16 ? 0 : align256_bytes(size_t(N) * M * sizeof(__half));
        size_t actual = 0;
        auto *base = static_cast<uint8_t *>(qwenedge_cuda_pool_alloc(w_bytes + x_bytes + y_bytes, &actual));
        if (!base) GGML_ABORT("dense_q6_prefill_fp16 GGML pool alloc failed");
        auto *w_f16 = reinterpret_cast<__half *>(base);
        auto *x_f16 = reinterpret_cast<__half *>(base + w_bytes);
        auto *y_f16 = direct_f16 ? static_cast<__half *>(t->data)
                                 : reinterpret_cast<__half *>(base + w_bytes + x_bytes);
        auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
        if (!handle) GGML_ABORT("dense_q6_prefill_fp16 missing GGML cuBLAS handle");
        const int nblocks = int(size_t(K) * N / 256);
        dequant_q6_k_to_f16<<<nblocks, 64, 0, stream>>>(
            static_cast<const block_q6_K *>(w->data), w_f16, nblocks);
        const size_t xn4 = (size_t(K) * M) / 4;
        f32_to_f16_vec4<<<int((xn4 + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(a->data), x_f16, xn4);
        cublasSetStream(handle, stream);
        const __half alpha = __float2half_rn(1.0f);
        const __half beta  = __float2half_rn(0.0f);
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f16, CUDA_R_16F, K,
                         x_f16, CUDA_R_16F, K,
                         &beta,
                         y_f16, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            GGML_ABORT("dense_q6_prefill_fp16 cublasGemmEx failed");
        if (!direct_f16) {
            const size_t yn4 = (size_t(N) * M) / 4;
            f16_to_f32_vec4<<<int((yn4 + 255) / 256), 256, 0, stream>>>(
                y_f16, static_cast<float *>(t->data), yn4);
        }
        qwenedge_cuda_pool_free(base, actual);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(out, f16_out ? "dense_q6_prefill_fp16_out" : "dense_q6_prefill_fp16");
    return out;
}

bool supports_fp16_prefill_gemm() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return free_b >= (128ull << 20);
}

Tensor *dense_q8_prefill_fp16(ggml_context *c, Tensor *weight, Tensor *x) {
    Tensor *inputs[]{weight, x};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], x->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]);
        const int M = int(a->ne[1]);
        const bool a_is_f16 = (a->type == GGML_TYPE_F16);
        const size_t w_bytes = align256_bytes(size_t(K) * N * sizeof(__half));
        const int M_tile = std::min(M, 2048);
        const size_t x_bytes = a_is_f16 ? 0 : align256_bytes(size_t(K) * M_tile * sizeof(__half));
        const size_t y_bytes = align256_bytes(size_t(N) * M_tile * sizeof(__half));
        size_t actual = 0;
        auto *base = static_cast<uint8_t *>(qwenedge_cuda_pool_alloc(w_bytes + x_bytes + y_bytes, &actual));
        if (!base) GGML_ABORT("dense_q8_prefill_fp16 GGML pool alloc failed");
        auto *w_f16 = reinterpret_cast<__half *>(base);
        auto *x_f16 = reinterpret_cast<__half *>(base + w_bytes);
        auto *y_f16 = reinterpret_cast<__half *>(base + w_bytes + x_bytes);
        auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
        if (!handle) GGML_ABORT("dense_q8_prefill_fp16 missing GGML cuBLAS handle");
        if (w->type == GGML_TYPE_BF16) {
            const size_t wn4 = (size_t(K) * N) / 4;
            bf16_to_f16_vec4_kernel<<<int((wn4 + 255) / 256), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(w->data), w_f16, wn4);
        } else if (t->op_params[6] != 0) {
            const int8_t *w_i8 = nullptr;
            const float *w_sc = nullptr;
            int8_weight_ptrs(w->data, N, K, w_i8, w_sc);
            const int total4 = int(size_t(K) * N / 4);
            dequant_row_int8_to_f16_kernel<<<(total4 + 255) / 256, 256, 0, stream>>>(w_i8, w_sc, w_f16, N, K);
        } else {
            const int nblocks = int(size_t(K) * N / 32);
            dequant_q8_0_to_f16<<<(nblocks + 7) / 8, 256, 0, stream>>>(
                static_cast<const block_q8_0 *>(w->data), w_f16, nblocks);
        }
        cublasSetStream(handle, stream);
        const __half alpha = __float2half_rn(1.0f);
        const __half beta  = __float2half_rn(0.0f);
        for (int m0 = 0; m0 < M; m0 += M_tile) {
            const int mc = std::min(M_tile, M - m0);
            const __half *x_ptr = nullptr;
            if (a_is_f16) {
                x_ptr = static_cast<const __half *>(a->data) + size_t(m0) * K;
            } else {
                const size_t xn4 = (size_t(K) * mc) / 4;
                f32_to_f16_vec4<<<int((xn4 + 255) / 256), 256, 0, stream>>>(
                    static_cast<const float *>(a->data) + size_t(m0) * K, x_f16, xn4);
                x_ptr = x_f16;
            }
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, mc, K,
                             &alpha,
                             w_f16, CUDA_R_16F, K,
                             x_ptr, CUDA_R_16F, K,
                             &beta,
                             y_f16, CUDA_R_16F, N,
                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                GGML_ABORT("dense_q8_prefill_fp16 cublasGemmEx failed");
            const size_t yn4 = (size_t(N) * mc) / 4;
            f16_to_f32_vec4<<<int((yn4 + 255) / 256), 256, 0, stream>>>(
                y_f16, static_cast<float *>(t->data) + size_t(m0) * N, yn4);
        }
        qwenedge_cuda_pool_free(base, actual);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(out, "dense_q8_prefill_fp16");
    return out;
}

Tensor *hc_down_inject_prefill_fp16(ggml_context *c, Tensor *down_weight, Tensor *inject_weight, Tensor *x) {
    Tensor *inputs[]{down_weight, inject_weight, x};
    const int64_t n_out = down_weight->ne[1] + inject_weight->ne[1];
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, n_out, x->ne[1], 1, 1, inputs, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *dw = t->src[0];
        const auto *iw = t->src[1];
        const auto *a  = t->src[2];
        const int K = int(dw->ne[0]);
        const int N_down = int(dw->ne[1]);
        const int N_inj  = int(iw->ne[1]);
        const int N = N_down + N_inj;
        const int M = int(a->ne[1]);
        const bool a_is_f16 = (a->type == GGML_TYPE_F16);
        const size_t w_bytes = align256_bytes(size_t(K) * N * sizeof(__half));
        const int M_tile = std::min(M, 2048);
        const size_t x_bytes = a_is_f16 ? 0 : align256_bytes(size_t(K) * M_tile * sizeof(__half));
        const size_t y_bytes = align256_bytes(size_t(N) * M_tile * sizeof(__half));
        size_t actual = 0;
        auto *base = static_cast<uint8_t *>(qwenedge_cuda_pool_alloc(w_bytes + x_bytes + y_bytes, &actual));
        if (!base) GGML_ABORT("hc_down_inject_prefill_fp16 GGML pool alloc failed");
        auto *w_f16 = reinterpret_cast<__half *>(base);
        auto *x_f16 = reinterpret_cast<__half *>(base + w_bytes);
        auto *y_f16 = reinterpret_cast<__half *>(base + w_bytes + x_bytes);
        auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
        if (!handle) GGML_ABORT("hc_down_inject_prefill_fp16 missing GGML cuBLAS handle");
        const int nblocks = int(size_t(K) * N_down / 32);
        dequant_q8_0_to_f16<<<(nblocks + 7) / 8, 256, 0, stream>>>(
            static_cast<const block_q8_0 *>(dw->data), w_f16, nblocks);
        const size_t inj4 = (size_t(K) * N_inj) / 4;
        f32_to_f16_vec4<<<int((inj4 + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(iw->data), w_f16 + size_t(K) * N_down, inj4);
        cublasSetStream(handle, stream);
        const __half alpha = __float2half_rn(1.0f);
        const __half beta  = __float2half_rn(0.0f);
        for (int m0 = 0; m0 < M; m0 += M_tile) {
            const int mc = std::min(M_tile, M - m0);
            const __half *x_ptr = nullptr;
            if (a_is_f16) {
                x_ptr = static_cast<const __half *>(a->data) + size_t(m0) * K;
            } else {
                const size_t xn4 = (size_t(K) * mc) / 4;
                f32_to_f16_vec4<<<int((xn4 + 255) / 256), 256, 0, stream>>>(
                    static_cast<const float *>(a->data) + size_t(m0) * K, x_f16, xn4);
                x_ptr = x_f16;
            }
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, mc, K,
                             &alpha,
                             w_f16, CUDA_R_16F, K,
                             x_ptr, CUDA_R_16F, K,
                             &beta,
                             y_f16, CUDA_R_16F, N,
                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                GGML_ABORT("hc_down_inject_prefill_fp16 cublasGemmEx failed");
            const size_t yn4 = (size_t(N) * mc) / 4;
            f16_to_f32_vec4<<<int((yn4 + 255) / 256), 256, 0, stream>>>(
                y_f16, static_cast<float *>(t->data) + size_t(m0) * N, yn4);
        }
        qwenedge_cuda_pool_free(base, actual);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(out, "hc_down_inject_prefill_fp16");
    return out;
}


Tensor *hc_prefill_mix_int8(ggml_context *c, Tensor *up_weight, Tensor *lo, Tensor *residual_or_norm,
                            Tensor *inv_rms_or_null, Tensor *gamma_or_null, bool f16_out) {
    const bool lean = (inv_rms_or_null != nullptr && gamma_or_null != nullptr);
    auto *lo_q = dense_int8_quantize(c, lo);
    Tensor *args[5]{up_weight, lo_q, residual_or_norm, inv_rms_or_null, gamma_or_null};
    const int64_t hidden = residual_or_norm->ne[0];
    const int64_t rows = lo->ne[1];
    auto *out = ggml_custom_4d(c, f16_out ? GGML_TYPE_F16 : GGML_TYPE_F32, hidden, rows, 1, 1, args, lean ? 5 : 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *lo_q = t->src[1];
        const auto *r_t = t->src[2];
        const auto *irms_t = t->src[3];
        const auto *gam_t = t->src[4];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]);
        const int M = lo_q->op_params[7];
        const int hidden = int(r_t->ne[0]);
        const int8_t *w_i8 = static_cast<const int8_t *>(w->data);
        const float *w_sc = reinterpret_cast<const float *>(
            static_cast<const uint8_t *>(w->data) + int8_align256(size_t(N) * size_t(K)));
        int8_t *lo_i8 = nullptr;
        float *lo_sc = nullptr;
        int8_act_ptrs(lo_q->data, M, K, lo_i8, lo_sc);
        const int k_steps = K >> 6;
        const size_t smem_bytes = size_t(k_steps) * 8192 + 8192 + (128 + 64 + 64 + 128) * sizeof(float);
        const dim3 grid(hidden / 64, (M + 127) / 128);
        const bool lean = (irms_t != nullptr && gam_t != nullptr);
        const bool r_f16 = (r_t->type == GGML_TYPE_F16);
        const bool o_f16 = (t->type == GGML_TYPE_F16);
        auto launch = [&]<bool L, bool F16, bool OF16>() {
            if (smem_bytes > 49152) {
                static bool opt_in = false;
                if (!opt_in) {
                    cudaFuncSetAttribute(hc_mix_mma_int8_kernel<L, F16, OF16>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
                    opt_in = true;
                }
            }
            hc_mix_mma_int8_kernel<L, F16, OF16><<<grid, 256, smem_bytes, stream>>>(
                w_i8, w_sc, lo_i8, lo_sc, r_t->data,
                L ? static_cast<const float *>(irms_t->data) : nullptr,
                L ? static_cast<const float *>(gam_t->data) : nullptr,
                t->data, M, hidden, K);
        };
        auto disp = [&]<bool L, bool F16>() {
            if (o_f16) launch.template operator()<L, F16, true>();
            else launch.template operator()<L, F16, false>();
        };
        if (lean) {
            if (r_f16) disp.template operator()<true, true>();
            else disp.template operator()<true, false>();
        } else {
            if (r_f16) disp.template operator()<false, true>();
            else disp.template operator()<false, false>();
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "hc_prefill_mix_int8");
    return out;
}




namespace {
struct HcFusedNodeCtx {
    const float  *gamma;
    const int8_t *w_down_i8;
    const float  *w_down_sc;
    const int8_t *w_up_i8;
    const float  *w_up_sc;
    const float  *w_inject_f32;
    void         *wait_event;
    float         eps;
    int           width;
    int           rank;
    int           n_down;
    int           rows;
    int           slot;
    bool          post;
    bool          write_comb;
    bool          has_inj;
    bool          has_shared;
    bool          has_sh_gate;
    bool            has_active;
    bool            has_q8;
    const uint16_t *rt_words;
    int             rt_rows;
    int             rt_experts;
    int             rt_topk;
};

static HcFusedNodeCtx *alloc_hc_fused_ctx(const HcFusedNodeCtx &v) {
    static std::mutex mu;
    static std::deque<HcFusedNodeCtx> pool;
    std::lock_guard<std::mutex> lock(mu);
    for (auto &e : pool) {
        if (e.gamma == v.gamma && e.w_down_i8 == v.w_down_i8 && e.w_up_i8 == v.w_up_i8 &&
            e.w_inject_f32 == v.w_inject_f32 &&
            e.wait_event == v.wait_event && e.width == v.width && e.rank == v.rank &&
            e.n_down == v.n_down && e.rows == v.rows && e.slot == v.slot &&
            e.post == v.post && e.write_comb == v.write_comb && e.has_inj == v.has_inj &&
            e.has_shared == v.has_shared && e.has_sh_gate == v.has_sh_gate && e.has_active == v.has_active &&
            e.has_q8 == v.has_q8 && e.rt_words == v.rt_words &&
            e.rt_rows == v.rt_rows && e.rt_experts == v.rt_experts && e.rt_topk == v.rt_topk) {
            return &e;
        }
    }
    pool.push_back(v);
    return &pool.back();
}

static void launch_hc_fused_halfstream_i8(Tensor *t, cudaStream_t stream, void *opaque) {
    const auto *ctx = static_cast<const HcFusedNodeCtx *>(opaque);
    if (ctx->wait_event) {
        if (ctx->wait_event == dense_int8_shared_hi_done_event()) {
            dense_int8_shared_hi_sync_if_pending(stream);
        } else {
            const cudaError_t e = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(ctx->wait_event), 0);
            if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
    }
    int idx = 0;
    const Tensor *in_t  = t->src[idx++];
    const Tensor *br_t  = ctx->post ? t->src[idx++] : nullptr;
    const Tensor *gt_t  = ctx->post ? t->src[idx++] : nullptr;
    const Tensor *sh_t  = (ctx->post && ctx->has_shared) ? t->src[idx++] : nullptr;
    const Tensor *sgt_t = (ctx->post && ctx->has_sh_gate) ? t->src[idx++] : nullptr;
    const Tensor *act_t = ctx->has_active ? t->src[idx++] : nullptr;

    const int M = ctx->rows;
    const int width = ctx->width;
    const size_t mix_elems  = size_t(width) * M;
    const size_t inj_elems  = ctx->has_inj ? (size_t(4) * M) : 0;
    const size_t comb_elems = ctx->write_comb ? (size_t(width) * 4 * M) : 0;
    const size_t q8_off_f32 = (mix_elems + inj_elems + comb_elems + 63u) & ~size_t(63u);
    const size_t q8_f32     = ctx->has_q8 ? ((int8_blk64_act_bytes(M, width) + 3u) / 4u) : 0u;
    const size_t rt_log_off = (q8_off_f32 + q8_f32 + 63u) & ~size_t(63u);
    const size_t rt_ids_off = (rt_log_off + size_t(ctx->rt_rows) * M + 63u) & ~size_t(63u);
    const size_t rt_w_off   = (rt_ids_off + size_t(ctx->rt_topk) * M + 63u) & ~size_t(63u);
    float *base = static_cast<float *>(t->data);
    float *mix_out  = base;
    float *inj_out  = ctx->has_inj ? (base + mix_elems) : nullptr;
    float *comb_out = ctx->write_comb ? (base + mix_elems + inj_elems) : nullptr;
    int8_t *mix_i8  = nullptr;
    __half *mix_sc  = nullptr;
    if (ctx->has_q8) int8_blk64_act_ptrs(base + q8_off_f32, M, width, mix_i8, mix_sc);
    const bool has_rt = (ctx->rt_words != nullptr);
    float   *rt_log_out = has_rt ? (base + rt_log_off) : nullptr;
    int32_t *rt_ids_out = has_rt ? reinterpret_cast<int32_t *>(base + rt_ids_off) : nullptr;
    float   *rt_w_out   = has_rt ? (base + rt_w_off) : nullptr;

    const bool br_f16 = br_t && br_t->type == GGML_TYPE_F16;
    const bool sh_f16 = sh_t && sh_t->type == GGML_TYPE_F16;
    const int br_s  = br_t  ? int(br_t->nb[1]  / (br_f16 ? sizeof(ggml_fp16_t) : sizeof(float))) : 0;
    const int gt_s  = gt_t  ? int(gt_t->nb[1]  / sizeof(float)) : 0;
    const int sh_s  = sh_t  ? int(sh_t->nb[1]  / (sh_f16 ? sizeof(ggml_fp16_t) : sizeof(float))) : 0;
    const int sgt_s = sgt_t ? int(sgt_t->nb[1] / sizeof(float)) : 0;
    const int *act_ptr = act_t ? static_cast<const int *>(act_t->data) : nullptr;

    auto go = [&]<int W, int R, bool P, bool WC, bool WR>() {
        hc_fused::launch_impl<W, R, P, WC, WR>(
            static_cast<const float *>(in_t->data), ctx->gamma,
            ctx->w_down_i8, ctx->w_down_sc, ctx->w_up_i8, ctx->w_up_sc,
            br_t ? br_t->data : nullptr, gt_t ? static_cast<const float *>(gt_t->data) : nullptr,
            br_s, gt_s, br_f16,
            sh_t ? sh_t->data : nullptr, sh_f16, sh_s,
            sgt_t ? static_cast<const float *>(sgt_t->data) : nullptr, sgt_s,
            comb_out, mix_out, inj_out,
            M, ctx->n_down, ctx->eps, act_ptr, ctx->slot, stream, ctx->w_inject_f32, mix_i8, mix_sc,
            ctx->rt_words, ctx->rt_rows, ctx->rt_experts, ctx->rt_topk, rt_log_out, rt_ids_out, rt_w_out);
    };
    auto go_pwc = [&]<int W, int R>() {
        if (has_rt) {
            if (ctx->post && ctx->write_comb)      go.template operator()<W, R, true,  true,  true>();
            else if (ctx->post)                    go.template operator()<W, R, true,  false, true>();
            else if (ctx->write_comb)              go.template operator()<W, R, false, true,  true>();
            else                                   go.template operator()<W, R, false, false, true>();
        } else {
            if (ctx->post && ctx->write_comb)      go.template operator()<W, R, true,  true,  false>();
            else if (ctx->post)                    go.template operator()<W, R, true,  false, false>();
            else if (ctx->write_comb)              go.template operator()<W, R, false, true,  false>();
            else                                   go.template operator()<W, R, false, false, false>();
        }
    };
    if (width == 2048 && ctx->rank == 256)      go_pwc.template operator()<2048, 256>();
    else if (width == 2560 && ctx->rank == 320) go_pwc.template operator()<2560, 320>();
    check(cudaPeekAtLastError());
}
} // namespace

Tensor *hc_decode_fused_halfstream_i8(
        ggml_context *c, Tensor *input, Tensor *gamma, Tensor *merged_down, Tensor *up_weight,
        float eps, Tensor *&combined_out, Tensor **inj_out,
        Tensor *branch, Tensor *gate, Tensor *shared, Tensor *shared_gate,
        Tensor *active_rows, void *wait_event, Tensor *inject_weight, Tensor **mixed_q8_out,
        Tensor *rt_words, int rt_experts, int rt_topk,
        Tensor **rt_logits_out, Tensor **rt_ids_out, Tensor **rt_weights_out) {
    const int width  = int(input->ne[0]);
    const int rows   = int(input->ne[2]);
    const int rank   = int(up_weight->ne[0]);
    const int n_down = int(merged_down->ne[1]);
    const bool post  = branch != nullptr && gate != nullptr;
    const bool write_comb = post;
    const float *w_inj_ptr = (inj_out != nullptr && inject_weight != nullptr)
        ? static_cast<const float *>(inject_weight->data) : nullptr;
    const bool has_inj = inj_out != nullptr && (n_down >= rank + 4 || w_inj_ptr != nullptr);
    const bool has_q8  = mixed_q8_out != nullptr;
    const bool has_rt  = rt_words != nullptr && rt_logits_out != nullptr && rt_ids_out != nullptr && rt_weights_out != nullptr;
    const int rt_rows  = has_rt ? int(rt_words->ne[1]) : 0;
    GGML_ASSERT((width == 2048 && rank == 256) || (width == 2560 && rank == 320));
    GGML_ASSERT(rows >= 1 && rows <= 8 && input->ne[1] == 4);
    if (has_rt) {
        GGML_ASSERT(int(rt_words->ne[0]) == width && rt_rows >= rt_experts);
        GGML_ASSERT((width == 2048 && rt_experts == 256 && rt_topk == 8) ||
                    (width == 2560 && rt_experts == 512 && rt_topk == 10));
    }

    const int8_t *wd_i8 = nullptr, *wu_i8 = nullptr;
    const float  *wd_sc = nullptr, *wu_sc = nullptr;
    int8_weight_ptrs(merged_down->data, n_down, width * 4, wd_i8, wd_sc);
    int8_weight_ptrs(up_weight->data, width * 4, rank, wu_i8, wu_sc);

    Tensor *args[6];
    int n_args = 0;
    args[n_args++] = input;
    if (post) {
        args[n_args++] = branch;
        args[n_args++] = gate;
        if (shared)      args[n_args++] = shared;
        if (shared_gate) args[n_args++] = shared_gate;
    }
    if (active_rows) args[n_args++] = active_rows;

    const size_t mix_elems  = size_t(width) * rows;
    const size_t inj_elems  = has_inj ? (size_t(4) * rows) : 0;
    const size_t comb_elems = write_comb ? (size_t(width) * 4 * rows) : 0;
    const size_t q8_off_f32 = (mix_elems + inj_elems + comb_elems + 63u) & ~size_t(63u);
    const size_t q8_bytes   = has_q8 ? int8_blk64_act_bytes(rows, width) : 0;
    const size_t q8_f32     = has_q8 ? ((q8_bytes + 3u) / 4u) : 0u;
    const size_t rt_log_off = (q8_off_f32 + q8_f32 + 63u) & ~size_t(63u);
    const size_t rt_ids_off = (rt_log_off + size_t(rt_rows) * rows + 63u) & ~size_t(63u);
    const size_t rt_w_off   = (rt_ids_off + size_t(rt_topk) * rows + 63u) & ~size_t(63u);
    const size_t total_f32  = has_rt
        ? (rt_w_off + size_t(rt_topk) * rows)
        : (has_q8 ? (q8_off_f32 + q8_f32) : (mix_elems + inj_elems + comb_elems));
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(total_f32),
                                1, 1, 1, args, n_args, require_cuda, 1, nullptr);

    static std::atomic<int> next_slot{0};
    const int slot = next_slot.fetch_add(1, std::memory_order_relaxed) & (hc_fused::kSyncSlots - 1);
    auto *ctx = alloc_hc_fused_ctx(HcFusedNodeCtx{
        static_cast<const float *>(gamma->data),
        wd_i8, wd_sc, wu_i8, wu_sc, w_inj_ptr, wait_event,
        eps, width, rank, n_down, rows, slot,
        post, write_comb, has_inj,
        post && shared != nullptr, post && shared_gate != nullptr, active_rows != nullptr, has_q8,
        has_rt ? static_cast<const uint16_t *>(rt_words->data) : nullptr,
        rt_rows, has_rt ? rt_experts : 0, has_rt ? rt_topk : 0});
    qwenedge_cuda_attach(node, launch_hc_fused_halfstream_i8, ctx, /*capturable=*/true);
    ggml_set_name(node, has_rt ? "hc_fused_halfstream_i8_rt" : "hc_fused_halfstream_i8");

    if (has_inj) {
        *inj_out = ggml_view_2d(c, node, 4, rows, 4 * sizeof(float), mix_elems * sizeof(float));
    }
    if (write_comb) {
        combined_out = ggml_view_3d(c, node, width, 4, rows,
                                    width * sizeof(float), size_t(width) * 4 * sizeof(float),
                                    (mix_elems + inj_elems) * sizeof(float));
    }
    if (has_q8) {
        auto *qv = ggml_view_1d(c, node, int64_t(q8_bytes / 4u), q8_off_f32 * sizeof(float));
        qv->type = GGML_TYPE_I8;
        qv->ne[0] = int64_t(q8_bytes);
        qv->nb[0] = 1;
        qv->nb[1] = q8_bytes;
        qv->nb[2] = q8_bytes;
        qv->nb[3] = q8_bytes;
        qv->op_params[6] = 1;
        qv->op_params[7] = rows;
        *mixed_q8_out = qv;
    }
    if (has_rt) {
        *rt_logits_out = ggml_view_2d(c, node, rt_rows, rows, size_t(rt_rows) * sizeof(float), rt_log_off * sizeof(float));
        auto *iv = ggml_view_2d(c, node, rt_topk, rows, size_t(rt_topk) * sizeof(int32_t), rt_ids_off * sizeof(float));
        iv->type = GGML_TYPE_I32;
        *rt_ids_out = iv;
        *rt_weights_out = ggml_view_2d(c, node, rt_topk, rows, size_t(rt_topk) * sizeof(float), rt_w_off * sizeof(float));
    }
    return ggml_view_2d(c, node, width, rows, width * sizeof(float), 0);
}

Tensor *hc_i8_mix(ggml_context *c, Tensor *up_weight, Tensor *lo_f32, Tensor *normalized) {
    Tensor *args[3]{up_weight, lo_f32, normalized};
    const int64_t hidden = normalized->ne[0];
    const int64_t rows = lo_f32->ne[1];
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, hidden, rows, 1, 1, args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *lo_t = t->src[1];
        const auto *norm_t = t->src[2];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]);
        const int M = int(lo_t->ne[1]);
        const int hidden = int(norm_t->ne[0]);
        const int8_t *w_i8 = static_cast<const int8_t *>(w->data);
        const float *w_sc = reinterpret_cast<const float *>(
            static_cast<const uint8_t *>(w->data) + int8_align256(size_t(N) * size_t(K)));
        const float *lo_ptr = static_cast<const float *>(lo_t->data);
        const float *norm_ptr = static_cast<const float *>(norm_t->data);
        float *dst = static_cast<float *>(t->data);
        auto go = [&]<int T>() {
            if (K == 256)
                launch_pdl(mix_hc_rows_i8_kernel<T, 256>, dim3(hidden / 16), dim3(128), 0, stream, w_i8, w_sc, lo_ptr, norm_ptr, dst, hidden);
            else
                launch_pdl(mix_hc_rows_i8_kernel<T, 320>, dim3(hidden / 16), dim3(128), 0, stream, w_i8, w_sc, lo_ptr, norm_ptr, dst, hidden);
        };
        switch (M) {
            case 1: go.template operator()<1>(); break;
            case 2: go.template operator()<2>(); break;
            case 3: go.template operator()<3>(); break;
            case 4: go.template operator()<4>(); break;
            case 5: go.template operator()<5>(); break;
            case 6: go.template operator()<6>(); break;
            case 7: go.template operator()<7>(); break;
            case 8: go.template operator()<8>(); break;
            default: GGML_ABORT("hc_i8_mix unsupported rows");
        }
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/true);
    ggml_set_name(out, "hc_i8_mix");
    return out;
}

Tensor *hc_prefill_mix_fp16(ggml_context *c, Tensor *up_weight, Tensor *lo, Tensor *normalized, bool planar_i8) {
    Tensor *inputs[]{up_weight, lo, normalized};
    const int64_t hidden = normalized->ne[0];
    const int64_t rows = lo->ne[1];
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, hidden, rows, 1, 1, inputs, 3, require_cuda, 1, nullptr);
    out->op_params[6] = planar_i8 ? 1 : 0;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const auto *norm = t->src[2];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]); // 4 * hidden
        const int M = int(a->ne[1]);
        const int hidden = int(norm->ne[0]);
        const size_t w_bytes = align256_bytes(size_t(K) * N * sizeof(__half));
        const bool fused_mma = (N == 4 * hidden) && ((hidden & 63) == 0) && ((K & 31) == 0) && (K >= 128 && K <= 320);
        const int M_tile = fused_mma ? M : std::min(M, 2048);
        const size_t x_bytes = align256_bytes(size_t(K) * M_tile * sizeof(__half));
        const size_t y_bytes = fused_mma ? 0 : align256_bytes(size_t(N) * M_tile * sizeof(__half));
        size_t actual = 0;
        auto *base = static_cast<uint8_t *>(qwenedge_cuda_pool_alloc(w_bytes + x_bytes + y_bytes, &actual));
        if (!base) GGML_ABORT("hc_prefill_mix_fp16 GGML pool alloc failed");
        auto *w_f16 = reinterpret_cast<__half *>(base);
        auto *x_f16 = reinterpret_cast<__half *>(base + w_bytes);
        if (w->type == GGML_TYPE_BF16) {
            const size_t wn4 = (size_t(K) * N) / 4;
            bf16_to_f16_vec4_kernel<<<int((wn4 + 255) / 256), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16 *>(w->data), w_f16, wn4);
        } else {
            const int nblocks = int(size_t(K) * N / 32);
            dequant_q8_0_to_f16<<<(nblocks + 7) / 8, 256, 0, stream>>>(
                static_cast<const block_q8_0 *>(w->data), w_f16, nblocks);
        }
        if (fused_mma) {
            const size_t xn4 = (size_t(K) * M) / 4;
            f32_to_f16_vec4<<<int((xn4 + 255) / 256), 256, 0, stream>>>(
                static_cast<const float *>(a->data), x_f16, xn4);
            const dim3 grid(hidden / 64, (M + 63) / 64);
            const size_t smem_bytes = size_t((K >> 5) + 2) * 4096;
            static bool carveout_set = false;
            if (!carveout_set) {
                cudaFuncSetAttribute(hc_mix_mma_f16_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(hc_mix_mma_f16_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                carveout_set = true;
            }
            if (norm->type == GGML_TYPE_F16)
                hc_mix_mma_f16_kernel<true><<<grid, 256, smem_bytes, stream>>>(
                    w_f16, x_f16, norm->data, static_cast<float *>(t->data), hidden, M, K);
            else
                hc_mix_mma_f16_kernel<false><<<grid, 256, smem_bytes, stream>>>(
                    w_f16, x_f16, norm->data, static_cast<float *>(t->data), hidden, M, K);
        } else {
            auto *y_f16 = reinterpret_cast<__half *>(base + w_bytes + x_bytes);
            auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
            if (!handle) GGML_ABORT("hc_prefill_mix_fp16 missing GGML cuBLAS handle");
            cublasSetStream(handle, stream);
            const __half alpha = __float2half_rn(1.0f);
            const __half beta  = __float2half_rn(0.0f);
            for (int m0 = 0; m0 < M; m0 += M_tile) {
                const int mc = std::min(M_tile, M - m0);
                const size_t xn4 = (size_t(K) * mc) / 4;
                f32_to_f16_vec4<<<int((xn4 + 255) / 256), 256, 0, stream>>>(
                    static_cast<const float *>(a->data) + size_t(m0) * K, x_f16, xn4);
                if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 N, mc, K,
                                 &alpha,
                                 w_f16, CUDA_R_16F, K,
                                 x_f16, CUDA_R_16F, K,
                                 &beta,
                                 y_f16, CUDA_R_16F, N,
                                 CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                    GGML_ABORT("hc_prefill_mix_fp16 cublasGemmEx failed");
                const int total4 = mc * (hidden >> 2);
                if (norm->type == GGML_TYPE_F16)
                    hc_pre_from_f16_vec4<true><<<(total4 + 255) / 256, 256, 0, stream>>>(
                        y_f16, static_cast<const __half *>(norm->data) + size_t(m0) * N,
                        static_cast<float *>(t->data) + size_t(m0) * hidden, hidden, mc);
                else
                    hc_pre_from_f16_vec4<false><<<(total4 + 255) / 256, 256, 0, stream>>>(
                        y_f16, static_cast<const float *>(norm->data) + size_t(m0) * N,
                        static_cast<float *>(t->data) + size_t(m0) * hidden, hidden, mc);
            }
        }
        qwenedge_cuda_pool_free(base, actual);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(out, "hc_prefill_mix_fp16");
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

void cuda_warmup_dense_ops() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, int8_quantize_rows_kernel);
    cudaFuncGetAttributes(&attr, int8_quantize_rows_f16_kernel);
    cudaFuncGetAttributes(&attr, int8_swiglu_quantize_rows_kernel<false>);
    cudaFuncGetAttributes(&attr, int8_swiglu_quantize_rows_kernel<true>);
    cudaFuncGetAttributes(&attr, hc_mix_mma_int8_kernel<true, true, true>);
    cudaFuncGetAttributes(&attr, hc_mix_mma_int8_kernel<true, false, true>);
    cudaFuncGetAttributes(&attr, hc_mix_mma_int8_kernel<true, true, false>);
    cudaFuncGetAttributes(&attr, af4_rows_tc<8>);
    cudaFuncGetAttributes(&attr, compact_tile_peaks);
    cudaGetLastError();
}
} // namespace qwenedge::native