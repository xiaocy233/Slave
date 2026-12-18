#include <cublas_v2.h>
#include "runtime/performance_policy.hpp"
#include "dense.hpp"
#include "backend/cuda/kernel_probe.cuh"
#include "backend/cuda/dispatch.hpp"
#include "q6_compact.cuh"
#include "q8_long.cuh"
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
    const int blocks = int(weight->ne[0] / 32), rows = int(weight->ne[1]), nt = int(out->ne[1]);
    auto launch = [&]<int N>() {
        const size_t shared = size_t(nt) * blocks * sizeof(block_q8_1);
        if (shared <= 49152) {
            const int threads = rows <= 512 ? 64 : rows < 2048 ? 128 : 256;
            const int per_block = threads / 32;
            q8_small_rows<N><<<(rows + per_block - 1) / per_block, threads, shared, stream>>>(
                static_cast<const block_q8_0 *>(weight->data), static_cast<const block_q8_1 *>(out->src[1]->data),
                static_cast<float *>(out->data), blocks, rows);
        } else {
            q8_staged_rows<N><<<(rows + 3) / 4, 128, 0, stream>>>(
                static_cast<const block_q8_0 *>(weight->data), static_cast<const block_q8_1 *>(out->src[1]->data),
                static_cast<float *>(out->data), blocks, rows);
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
// Fused Q8_0 vocabulary argmax over groups of vocabulary_group_rows (64) rows, matching raw_q6::vocabulary_best output.
template <int Tokens>
__global__ void q8_vocabulary_best(const block_q8_0 *__restrict__ w, const block_q8_1 *__restrict__ x,
                                   unsigned long long *__restrict__ out, int blocks, int total_rows) {
    extern __shared__ int input_words[];
    constexpr int words = sizeof(block_q8_1) / sizeof(int);
    for (int i = threadIdx.x; i < blocks * Tokens * words; i += blockDim.x)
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
                const auto &q = input[t * blocks + i];
                int u[2] = {get_int_b4(q.qs, pair), get_int_b4(q.qs, pair + 1)};
                sum[t] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, d, __low2float(q.ds));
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
        for (int w_idx = 1; w_idx < 8; ++w_idx)
            if (warp_best[lane][w_idx] > winner) winner = warp_best[lane][w_idx];
        out[size_t(lane) * gridDim.x + group] = winner;
    }
}
void indexed_head_gpu(Tensor *t, cudaStream_t stream, void *) {
    if (t->src[0]->type == GGML_TYPE_Q8_0) {
        const int blocks = int(t->src[0]->ne[0] / 32), cols = int(t->ne[0]), nt = int(t->ne[1]);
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
Tensor *dense_af4_rows(ggml_context *c, Tensor *weight, Tensor *q8) {
    GGML_ASSERT(weight->ne[0] % 36 == 0 && q8->ne[0] == weight->ne[0] / 36 * 2 * sizeof(block_q8_1));
    Tensor *args[]{weight, q8};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q8->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        const int rows = int(t->ne[0]), tokens = int(t->ne[1]), groups = int(t->src[0]->ne[0] / 36);
        const int threads = rows >= 2048 ? 256 : 128, warps = threads / 32;
        const auto *w_ptr = static_cast<const uint32_t *>(t->src[0]->data);
        const auto *x_ptr = static_cast<const block_q8_1 *>(t->src[1]->data);
        auto *y_ptr = static_cast<float *>(t->data);
        auto run = [&]<int T>() {
            const size_t smem = size_t(T) * groups * 2 * sizeof(block_q8_1);
            const dim3 grid((rows + warps - 1) / warps, (tokens + T - 1) / T);
            if (smem <= 45056)
                af4_rows<T, true><<<grid, threads, smem, stream>>>(w_ptr, x_ptr, y_ptr, groups, rows, tokens);
            else
                af4_rows<T, false><<<grid, threads, 0, stream>>>(w_ptr, x_ptr, y_ptr, groups, rows, tokens);
        };
        if (tokens <= 8) {
            switch (tokens) {
            case 1: run.template operator()<1>(); break;
            case 2: run.template operator()<2>(); break;
            case 3: run.template operator()<3>(); break;
            case 4: run.template operator()<4>(); break;
            case 5: run.template operator()<5>(); break;
            case 6: run.template operator()<6>(); break;
            case 7: run.template operator()<7>(); break;
            default: run.template operator()<8>(); break;
            }
        } else {
            run.template operator()<8>();
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *dense_indexed_vocabulary(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *ids, int tile_width) {
    GGML_ASSERT(((weight->type == GGML_TYPE_Q6_K && weight->ne[0] == 2048) ||
                 (weight->type == GGML_TYPE_Q8_0 && weight->ne[0] % 32 == 0)) && ids->ne[0] % 16 == 0);
    Tensor *args[]{weight, q8, ids};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, ids->ne[0], q8->ne[1], 1, 1, args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(out, indexed_head_gpu, nullptr);
    out->op_params[6] = weight->type == GGML_TYPE_Q8_0 ? 0 : -1;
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
        if (t->src[0]->type == GGML_TYPE_Q8_0) {
            const int blocks = int(t->src[0]->ne[0] / 32), cols = int(t->ne[0]);
            const int group = int(t->ne[0] / t->src[2]->ne[0]);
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
Tensor *vocabulary_argmax(ggml_context *c, Tensor *weight, Tensor *q8) {
    Tensor *args[]{weight, q8};
    const int groups = int((weight->ne[1] + vocabulary_group_rows - 1) / vocabulary_group_rows);
    auto *partial = ggml_custom_4d(c, GGML_TYPE_I64, groups, q8->ne[1], 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(partial, [](Tensor *p, cudaStream_t stream, void *) {
        const auto *x = static_cast<const block_q8_1 *>(p->src[1]->data);
        auto *out = static_cast<unsigned long long *>(p->data);
        const int groups = int(p->ne[0]), rows = int(p->src[0]->ne[1]);
        if (p->src[0]->type == GGML_TYPE_Q8_0) {
            const auto *wq8 = static_cast<const block_q8_0 *>(p->src[0]->data);
            const int blocks = int(p->src[0]->ne[0] / 32);
            const int nt = int(p->ne[1]);
            auto launch_q8 = [&]<int N>(const block_q8_1 *xp, unsigned long long *op) {
                const size_t shared = size_t(N) * blocks * sizeof(block_q8_1);
                q8_vocabulary_best<N><<<groups, 256, shared, stream>>>(wq8, xp, op, blocks, rows);
            };
            if (nt <= 8 && size_t(nt) * blocks * sizeof(block_q8_1) <= 49152) {
                switch (nt) {
                case 1: launch_q8.template operator()<1>(x, out); break;
                case 2: launch_q8.template operator()<2>(x, out); break;
                case 3: launch_q8.template operator()<3>(x, out); break;
                case 4: launch_q8.template operator()<4>(x, out); break;
                case 5: launch_q8.template operator()<5>(x, out); break;
                case 6: launch_q8.template operator()<6>(x, out); break;
                case 7: launch_q8.template operator()<7>(x, out); break;
                default: launch_q8.template operator()<8>(x, out); break;
                }
            } else {
                for (int first = 0; first < nt; first += 4) {
                    switch (std::min<int>(4, nt - first)) {
                    case 1: launch_q8.template operator()<1>(x, out); break;
                    case 2: launch_q8.template operator()<2>(x, out); break;
                    case 3: launch_q8.template operator()<3>(x, out); break;
                    default: launch_q8.template operator()<4>(x, out); break;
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
        const int pairs = int(t->src[0]->ne[0] / 2), rows = int(t->ne[0]);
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
static size_t align16_bytes(size_t n) { return (n + 15u) & ~size_t(15u); }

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
} // namespace

Tensor *dense_q6_prefill_fp16(ggml_context *c, Tensor *weight, Tensor *x) {
    Tensor *inputs[]{weight, x};
    const size_t K = size_t(weight->ne[0]), N = size_t(weight->ne[1]), M = size_t(x->ne[1]);
    const size_t out_bytes = align16_bytes(N * M * sizeof(float));
    const size_t w_bytes   = align16_bytes(K * N * sizeof(__half));
    const size_t x_bytes   = align16_bytes(K * M * sizeof(__half));
    const size_t y_bytes   = align16_bytes(N * M * sizeof(__half));
    const size_t total_f32 = (out_bytes + w_bytes + x_bytes + y_bytes + sizeof(float) - 1) / sizeof(float);
    auto *raw = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(total_f32), 1, 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(raw, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]);
        const int M = int(a->ne[1]);
        auto *base = static_cast<uint8_t *>(t->data);
        const size_t out_bytes = align16_bytes(size_t(N) * M * sizeof(float));
        const size_t w_bytes   = align16_bytes(size_t(K) * N * sizeof(__half));
        const size_t x_bytes   = align16_bytes(size_t(K) * M * sizeof(__half));
        auto *w_f16 = reinterpret_cast<__half *>(base + out_bytes);
        auto *x_f16 = reinterpret_cast<__half *>(base + out_bytes + w_bytes);
        auto *y_f16 = reinterpret_cast<__half *>(base + out_bytes + w_bytes + x_bytes);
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
        const size_t yn4 = (size_t(N) * M) / 4;
        f16_to_f32_vec4<<<int((yn4 + 255) / 256), 256, 0, stream>>>(
            y_f16, static_cast<float *>(t->data), yn4);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(raw, "dense_q6_prefill_fp16");
    return ggml_view_2d(c, raw, weight->ne[1], x->ne[1], size_t(weight->ne[1]) * sizeof(float), 0);
}

bool supports_fp16_prefill_gemm() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return free_b >= (512ull << 20); // Scratch is GGML graph-allocated & measured by ExpertWorkspace
}

Tensor *dense_q8_prefill_fp16(ggml_context *c, Tensor *weight, Tensor *x) {
    Tensor *inputs[]{weight, x};
    const size_t K = size_t(weight->ne[0]), N = size_t(weight->ne[1]), M = size_t(x->ne[1]);
    const bool a_is_f16 = (x->type == GGML_TYPE_F16);
    const size_t out_bytes = align16_bytes(N * M * sizeof(float));
    const size_t w_bytes   = align16_bytes(K * N * sizeof(__half));
    const size_t x_bytes   = a_is_f16 ? 0 : align16_bytes(K * M * sizeof(__half));
    const size_t y_bytes   = align16_bytes(N * M * sizeof(__half));
    const size_t total_f32 = (out_bytes + w_bytes + x_bytes + y_bytes + sizeof(float) - 1) / sizeof(float);
    auto *raw = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(total_f32), 1, 1, 1, inputs, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(raw, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]);
        const int M = int(a->ne[1]);
        const bool a_is_f16 = (a->type == GGML_TYPE_F16);
        auto *base = static_cast<uint8_t *>(t->data);
        const size_t out_bytes = align16_bytes(size_t(N) * M * sizeof(float));
        const size_t w_bytes   = align16_bytes(size_t(K) * N * sizeof(__half));
        const size_t x_bytes   = a_is_f16 ? 0 : align16_bytes(size_t(K) * M * sizeof(__half));
        auto *w_f16 = reinterpret_cast<__half *>(base + out_bytes);
        auto *x_f16 = reinterpret_cast<__half *>(base + out_bytes + w_bytes);
        auto *y_f16 = reinterpret_cast<__half *>(base + out_bytes + w_bytes + x_bytes);
        auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
        if (!handle) GGML_ABORT("dense_q8_prefill_fp16 missing GGML cuBLAS handle");
        const int nblocks = int(size_t(K) * N / 32);
        dequant_q8_0_to_f16<<<(nblocks + 7) / 8, 256, 0, stream>>>(
            static_cast<const block_q8_0 *>(w->data), w_f16, nblocks);
        const __half *x_ptr = nullptr;
        if (a_is_f16) {
            x_ptr = static_cast<const __half *>(a->data);
        } else {
            const size_t xn4 = (size_t(K) * M) / 4;
            f32_to_f16_vec4<<<int((xn4 + 255) / 256), 256, 0, stream>>>(
                static_cast<const float *>(a->data), x_f16, xn4);
            x_ptr = x_f16;
        }
        cublasSetStream(handle, stream);
        const __half alpha = __float2half_rn(1.0f);
        const __half beta  = __float2half_rn(0.0f);
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha,
                         w_f16, CUDA_R_16F, K,
                         x_ptr, CUDA_R_16F, K,
                         &beta,
                         y_f16, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            GGML_ABORT("dense_q8_prefill_fp16 cublasGemmEx failed");
        const size_t yn4 = (size_t(N) * M) / 4;
        f16_to_f32_vec4<<<int((yn4 + 255) / 256), 256, 0, stream>>>(
            y_f16, static_cast<float *>(t->data), yn4);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(raw, "dense_q8_prefill_fp16");
    return ggml_view_2d(c, raw, weight->ne[1], x->ne[1], size_t(weight->ne[1]) * sizeof(float), 0);
}

Tensor *hc_prefill_mix_fp16(ggml_context *c, Tensor *up_weight, Tensor *lo, Tensor *normalized) {
    Tensor *inputs[]{up_weight, lo, normalized};
    const int64_t hidden = normalized->ne[0];
    const int64_t rows = lo->ne[1];
    const size_t K = size_t(up_weight->ne[0]), N = size_t(up_weight->ne[1]), M = size_t(rows);
    const size_t out_bytes = align16_bytes(size_t(hidden) * M * sizeof(float));
    const size_t w_bytes   = align16_bytes(K * N * sizeof(__half));
    const size_t x_bytes   = align16_bytes(K * M * sizeof(__half));
    const size_t y_bytes   = align16_bytes(N * M * sizeof(__half));
    const size_t total_f32 = (out_bytes + w_bytes + x_bytes + y_bytes + sizeof(float) - 1) / sizeof(float);
    auto *raw = ggml_custom_4d(c, GGML_TYPE_F32, int64_t(total_f32), 1, 1, 1, inputs, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(raw, [](Tensor *t, cudaStream_t stream, void *) {
        const auto *w = t->src[0];
        const auto *a = t->src[1];
        const auto *norm = t->src[2];
        const int K = int(w->ne[0]);
        const int N = int(w->ne[1]); // 4 * hidden
        const int M = int(a->ne[1]);
        const int hidden = int(norm->ne[0]);
        auto *base = static_cast<uint8_t *>(t->data);
        const size_t out_bytes = align16_bytes(size_t(hidden) * M * sizeof(float));
        const size_t w_bytes   = align16_bytes(size_t(K) * N * sizeof(__half));
        const size_t x_bytes   = align16_bytes(size_t(K) * M * sizeof(__half));
        auto *w_f16 = reinterpret_cast<__half *>(base + out_bytes);
        auto *x_f16 = reinterpret_cast<__half *>(base + out_bytes + w_bytes);
        auto *y_f16 = reinterpret_cast<__half *>(base + out_bytes + w_bytes + x_bytes);
        auto handle = static_cast<cublasHandle_t>(qwenedge_cuda_active_cublas_handle());
        if (!handle) GGML_ABORT("hc_prefill_mix_fp16 missing GGML cuBLAS handle");
        const int nblocks = int(size_t(K) * N / 32);
        dequant_q8_0_to_f16<<<(nblocks + 7) / 8, 256, 0, stream>>>(
            static_cast<const block_q8_0 *>(w->data), w_f16, nblocks);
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
            GGML_ABORT("hc_prefill_mix_fp16 cublasGemmEx failed");
        const int total4 = M * (hidden >> 2);
        if (norm->type == GGML_TYPE_F16)
            hc_pre_from_f16_vec4<true><<<(total4 + 255) / 256, 256, 0, stream>>>(
                y_f16, norm->data, static_cast<float *>(t->data), hidden, M);
        else
            hc_pre_from_f16_vec4<false><<<(total4 + 255) / 256, 256, 0, stream>>>(
                y_f16, norm->data, static_cast<float *>(t->data), hidden, M);
        check(cudaPeekAtLastError());
    }, nullptr, /*capturable=*/false);
    ggml_set_name(raw, "hc_prefill_mix_fp16");
    return ggml_view_2d(c, raw, hidden, rows, size_t(hidden) * sizeof(float), 0);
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
} // namespace qwenedge::native
