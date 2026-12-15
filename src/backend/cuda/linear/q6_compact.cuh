#include "runtime/performance_policy.hpp"
#pragma once
#include "common.cuh"

#include "s26_tsum.cuh"

// Strata native_mmvq.cu's Q6_K integer decode and four-warp floating-point
// reduction. The CUDA module consumes the original GGUF bytes and the
// standard Q8_1 activations shared by dense and expert projections.
namespace qwenedge::raw_q6 {
__device__ __forceinline__ unsigned u32_a2(const unsigned char *p, int word) {
    const auto *h = reinterpret_cast<const unsigned short *>(p) + 2 * word;
    return unsigned(h[0]) | (unsigned(h[1]) << 16);
}
struct WarpAct {
    int first;
    float scale0;
    int second;
    float scale1;
};
struct Weight {
    int q0, q1, s0, s1;
    float d;
};
__device__ __forceinline__ Weight decode(const block_q6_K &w, int lane) {
    const unsigned low = u32_a2(w.ql, lane);
    const unsigned hi = u32_a2(w.qh, (lane / 16) * 8 + lane % 8) >> (2 * ((lane % 16) / 8));
    const unsigned c0 = (low & 0x0f0f0f0fu) | ((hi << 4) & 0x30303030u);
    const unsigned c1 = ((low >> 4) & 0x0f0f0f0fu) | (hi & 0x30303030u);
    const int sc = 8 * (lane / 16) + (lane % 16) / 4;
    return {int((c0 + 0x60606060u) ^ 0x80808080u), int((c1 + 0x60606060u) ^ 0x80808080u), w.scales[sc],
            w.scales[sc + 4], __half2float(w.d)};
}

template <int Elements> __device__ __forceinline__ void stage_row_group(uint4 *smem, const uint4 *gmem) {
    for (int i = threadIdx.x; i < Elements; i += blockDim.x) {
#if __CUDA_ARCH__ >= 800
        unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem + i) : "memory");
#else
        smem[i] = gmem[i];
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

__device__ __forceinline__ float witem(Weight w, WarpAct a) {
    int p0 = __dp4a(w.q0, a.first, 0) * w.s0, p1 = __dp4a(w.q1, a.second, 0) * w.s1;
    const float f0 = float(p0), f1 = float(p1);
    return w.d * fmaf(a.scale1, f1, a.scale0 * f0);
}

template <int NB>
__device__ __forceinline__ WarpAct standard_act(const block_q8_1 *x, int t, int b, int lane) {
    const int group = (lane / 16) * 4 + (lane % 16) / 8;
    const block_q8_1 *pair = x + t * (NB * 8) + b * 8 + group;
    const int word = lane % 8;
    return {reinterpret_cast<const int *>(pair[0].qs)[word], __low2float(pair[0].ds),
            reinterpret_cast<const int *>(pair[2].qs)[word], __low2float(pair[2].ds)};
}

template <int T, int Rows, int NB, bool Stage, bool Indexed = false>
__device__ __forceinline__ void project_tile(const block_q6_K *__restrict__ raw,
                                             const block_q8_1 *__restrict__ x, float *__restrict__ out, int m,
                                             unsigned char *scratch, const int *indices = nullptr) {
    constexpr int Bytes = Rows * NB * sizeof(block_q6_K);
    unsigned char *wbuf = scratch;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * Rows;
    const auto *w = raw + size_t(row) * NB;
    if constexpr (Stage) {
        static_assert(Bytes % 16 == 0);
        if constexpr (Indexed) {
            constexpr int RowWords = NB * sizeof(block_q6_K) / 16;
            for (int i = threadIdx.x; i < Bytes / 16; i += blockDim.x) {
                auto *destination = reinterpret_cast<uint4 *>(wbuf) + i;
                const auto *source = reinterpret_cast<const uint4 *>(raw + size_t(indices[row + i / RowWords]) * NB) + i % RowWords;
#if __CUDA_ARCH__ >= 800
                const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(source) : "memory");
#else
                *destination = *source;
#endif
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
        } else
            stage_row_group<Bytes / 16>(reinterpret_cast<uint4 *>(wbuf), reinterpret_cast<const uint4 *>(w));
        w = reinterpret_cast<const block_q6_K *>(wbuf);
    }
    float part[Rows][T] = {};
#pragma unroll
    for (int b = warp; b < NB; b += 4) {
        WarpAct act[T];
#pragma unroll
        for (int j = 0; j < T; j++) {
            act[j] = standard_act<NB>(x, j, b, lane);
        }
#pragma unroll
        for (int r = 0; r < Rows; r++) {
            const auto ww = decode(Indexed && !Stage ? raw[size_t(indices[row + r]) * NB + b] : w[r * NB + b], lane);
#pragma unroll
            for (int j = 0; j < T; j++)
                part[r][j] += witem(ww, act[j]);
        }
    }
    // Once all warps have consumed the staged GGUF rows, the same storage
    // may hold partial sums. Each stage in the live-width path is CTA-uniform.
    if constexpr (Stage)
        __syncthreads();
    auto *sh = reinterpret_cast<float (*)[Rows][T][32]>(scratch);
    if (warp) {
#pragma unroll
        for (int r = 0; r < Rows; r++)
#pragma unroll
            for (int j = 0; j < T; j++)
                sh[warp - 1][r][j][lane] = part[r][j];
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int P = strata::kernels::s26ts::pow2_ceil(T * Rows);
        float values[P] = {};
#pragma unroll
        for (int r = 0; r < Rows; r++) {
#pragma unroll
            for (int j = 0; j < T; j++) {
                float v = part[r][j];
#pragma unroll
                for (int s = 0; s < 3; s++)
                    v += sh[s][r][j][lane];
                values[r * T + j] = v;
            }
        }
        {
            float v = strata::kernels::s26ts::tsum<P>(values, lane);
            int idx = strata::kernels::s26ts::tsum_token<P>(lane);
            if (idx < T * Rows && lane == strata::kernels::s26ts::tsum_lane<P>(idx))
                out[size_t(idx % T) * m + row + idx / T] = v;
        }
    }
}

template <int T>
__global__ __launch_bounds__(128, 5) void indexed_vocabulary(const block_q6_K *w, const block_q8_1 *x,
                                                            float *y, int rows, const int *indices) {
    constexpr int weights = 4 * 8 * sizeof(block_q6_K), sums = 3 * 4 * T * 32 * sizeof(float);
    __shared__ __align__(16) unsigned char scratch[weights > sums ? weights : sums];
    project_tile<T, 4, 8, true, true>(w, x, y, rows, scratch, indices);
}

template <int T, int Rows, int NB, bool Stage>
__global__ __launch_bounds__(128, 5) void standard_kernel(const block_q6_K *w, const block_q8_1 *x, float *y,
                                                          int rows, const int *live) {
    constexpr int weights = Stage ? Rows * NB * sizeof(block_q6_K) : 0;
    constexpr int sums = 3 * Rows * T * 32 * sizeof(float);
    __shared__ __align__(16) unsigned char scratch[weights > sums ? weights : sums];
    const int active = live ? *live : T;
    int computed = T;
    if constexpr (T > 2) {
        if (active <= 2) {
            project_tile<2, Rows, NB, false>(w, x, y, rows, scratch);
            computed = 2;
        } else if constexpr (T > 4) {
            if (active <= 4) {
                project_tile<4, Rows, NB, Stage>(w, x, y, rows, scratch);
                computed = 4;
            } else
                project_tile<T, Rows, NB, Stage>(w, x, y, rows, scratch);
        } else
            project_tile<T, Rows, NB, Stage>(w, x, y, rows, scratch);
    } else
        project_tile<T, Rows, NB, Stage>(w, x, y, rows, scratch);
    const int tid = threadIdx.x;
    if (tid < Rows)
        for (int t = computed; t < T; ++t)
            y[t * rows + blockIdx.x * Rows + tid] = 0.f;
}

template <int T, int NB>
inline void standard_launch(const block_q6_K *w, const block_q8_1 *x, float *y, int rows, const int *live,
                            cudaStream_t stream) {
    if constexpr (T <= 2 || NB == 2)
        standard_kernel<T, 2, NB, false><<<rows / 2, 128, 0, stream>>>(w, x, y, rows, live);
    else if (rows <= 1024)
        standard_kernel<T, 2, NB, false><<<rows / 2, 128, 0, stream>>>(w, x, y, rows, live);
    else
        standard_kernel<T, 4, NB, true><<<rows / 4, 128, 0, stream>>>(w, x, y, rows, live);
}

// Give a warp complete output rows. Four independent accumulators retain the
// original four-warp block order, but their final sum stays in registers.
// This removes the staged-weight barrier and cross-warp partial-sum exchange.
template <int T, int Rows, int NB>
__global__ __launch_bounds__(128) void warp_kernel(const block_q6_K *__restrict__ w,
        const block_q8_1 *__restrict__ x, float *__restrict__ y, int rows, const int *live) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int computed = T;
    if (live && T > 2) computed = *live <= 2 ? 2 : T > 4 && *live <= 4 ? 4 : T;
    for (int group = blockIdx.x * 4 + warp; group * Rows < rows; group += gridDim.x * 4) {
        const int first = group * Rows;
        float accum[4][Rows][T]{};
#pragma unroll 1
        for (int base = 0; base < NB; base += 4) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                if (base + v < NB) {
                    WarpAct act[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) act[t] = standard_act<NB>(x, t, base + v, lane);
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const auto weight = decode(w[size_t(min(first + r, rows - 1)) * NB + base + v], lane);
#pragma unroll
                        for (int t = 0; t < T; ++t) accum[v][r][t] += witem(weight, act[t]);
                    }
                }
            }
        }
        constexpr int P = strata::kernels::s26ts::pow2_ceil(T * Rows);
        float values[P]{};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sum = accum[0][r][t];
                sum += accum[1][r][t];
                sum += accum[2][r][t];
                sum += accum[3][r][t];
                values[r * T + t] = sum;
            }
        }
        const float sum = strata::kernels::s26ts::tsum<P>(values, lane);
        const int item = strata::kernels::s26ts::tsum_token<P>(lane);
        if (item < T * Rows && lane == strata::kernels::s26ts::tsum_lane<P>(item) && first + item / T < rows)
            y[size_t(item % T) * rows + first + item / T] = item % T < computed ? sum : 0.f;
    }
}
template <int T>
inline void warp_width(const block_q6_K *w, const block_q8_1 *x, float *y, int k, int rows,
                       const int *live, cudaStream_t stream) {
    constexpr int R = T >= 4 ? 1 : 2;
    const int blocks = (rows + 4 * R - 1) / (4 * R);
    if (k == 512) warp_kernel<T, R, 2><<<blocks, 128, 0, stream>>>(w, x, y, rows, live);
    else if (k == 2048) warp_kernel<T, R, 8><<<blocks, 128, 0, stream>>>(w, x, y, rows, live);
    else warp_kernel<T, R, 16><<<blocks, 128, 0, stream>>>(w, x, y, rows, live);
}
template <int T>
inline void standard_width(const block_q6_K *w, const block_q8_1 *x, float *y, int k, int rows,
                           const int *live, cudaStream_t stream) {
    if constexpr (T == 2 || T == 3)
        if (qwenedge::native::warp_q6_policy(T, k, rows)) {
            warp_width<T>(w, x, y, k, rows, live, stream);
            return;
        }
    if (k == 512)
        standard_launch<T, 2>(w, x, y, rows, live, stream);
    else if (k == 2048)
        standard_launch<T, 8>(w, x, y, rows, live, stream);
    else
        standard_launch<T, 16>(w, x, y, rows, live, stream);
}
// For a one-row vocabulary projection, each warp owns one output logit.
// Coalescing the original 210-byte blocks across eight adjacent rows avoids
// launching one block for each vocabulary item.
template <int Blocks>
__global__ void vocabulary_one(const block_q6_K *weights, const block_q8_1 *x, float *out,
                               const int *tiles = nullptr, int group = 128) {
    constexpr int rows = 8;
    constexpr int bytes = rows * Blocks * sizeof(block_q6_K);
    __shared__ uint4 tile[bytes / sizeof(uint4)];
    const int row = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int base = blockIdx.x * rows;
    const int source = tiles ? tiles[base / group] * group + base % group : base;
    stage_row_group<bytes / sizeof(uint4)>(tile, reinterpret_cast<const uint4 *>(weights + size_t(source) * Blocks));
    const auto *w = reinterpret_cast<const block_q6_K *>(tile) + row * Blocks;
    float v = 0;
#pragma unroll
    for (int b = 0; b < Blocks; ++b)
        v += witem(decode(w[b], lane), standard_act<Blocks>(x, 0, b, lane));
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    if (!lane) out[base + row] = v;
}
inline bool supported_shape(int width, int rows) {
    return (width == 512 || width == 2048 || width == 4096) && rows > 0 && rows % 16 == 0;
}

// Each CTA scans adjacent vocabulary tiles. Stage the next tile while the
// warps evaluate the current one, then retain the highest logit and token ID.
// The unsigned ordering prefers the earlier token when finite logits tie.
__device__ __forceinline__ unsigned long long logit_key(float score, unsigned token) {
    if (isnan(score)) return 0;
    const unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
    const unsigned ordered = bits ^ (int(bits) < 0 ? 0xffffffffu : 0x80000000u);
    return (static_cast<unsigned long long>(ordered) << 32) | ~token;
}
__device__ __forceinline__ void issue_vocab_tile(uint4 *dest, const uint4 *source, int words) {
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
#if __CUDA_ARCH__ >= 800
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dest + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(source + i) : "memory");
#else
        dest[i] = source[i];
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template<int Tiles, int Tokens = 1>
__global__ void vocabulary_best(const block_q6_K *weights, const block_q8_1 *x,
                                unsigned long long *partial, int rows) {
    constexpr int blocks = 8, warps = 8;
    constexpr int words = blocks * warps * sizeof(block_q6_K) / sizeof(uint4);
    __shared__ uint4 tile[Tiles == 1 ? 1 : 2][words];
    __shared__ unsigned long long peaks[Tokens][warps];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = blockIdx.x * Tiles * warps;
    const auto *source = reinterpret_cast<const uint4 *>(weights + size_t(first) * blocks);
    unsigned long long best[Tokens]{};
    WarpAct act[Tokens][blocks];
#pragma unroll
    for (int j = 0; j < Tokens; ++j)
        for (int b = 0; b < blocks; ++b) act[j][b] = standard_act<blocks>(x, j, b, lane);
    issue_vocab_tile(tile[0], source, words);
    for (int t = 0; t < Tiles && first + t * warps < rows; ++t) {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncthreads();
        if constexpr (Tiles > 1)
            if (t + 1 < Tiles && first + (t + 1) * warps < rows)
                issue_vocab_tile(tile[(t + 1) & 1], source + (t + 1) * words, words);
        const block_q6_K *w = reinterpret_cast<const block_q6_K *>(tile[t & (Tiles == 1 ? 0 : 1)]) + warp * blocks;
        float values[Tokens]{};
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            const auto weight = decode(w[b], lane);
#pragma unroll
            for (int j = 0; j < Tokens; ++j)
                values[j] += witem(weight, act[j][b]);
        }
#pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            float v = values[j];
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
            if (!lane) {
                const int row = first + t * warps + warp;
                best[j] = max(best[j], logit_key(v, row));
            }
        }
    }
    if (!lane)
        for (int j = 0; j < Tokens; ++j) peaks[j][warp] = best[j];
    __syncthreads();
    for (int token = warp; token < Tokens; token += warps) {
        auto peak = lane < warps ? peaks[token][lane] : 0ull;
        for (int d = warps / 2; d; d >>= 1) peak = max(peak, __shfl_down_sync(0xffffffffu, peak, d));
        if (!lane) partial[token * gridDim.x + blockIdx.x] = peak;
    }
}
__global__ void vocabulary_finish(const unsigned long long *partial, int count, int *token) {
    partial += blockIdx.x*count;
    __shared__ unsigned long long peaks[8];
    unsigned long long best = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) best = max(best, partial[i]);
    for (int d = 16; d; d >>= 1) best = max(best, __shfl_down_sync(0xffffffffu, best, d));
    if (!(threadIdx.x % 32)) peaks[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        best = threadIdx.x < 8 ? peaks[threadIdx.x] : 0;
        for (int d = 4; d; d >>= 1) best = max(best, __shfl_down_sync(0xffffffffu, best, d));
        if (!threadIdx.x) token[blockIdx.x] = best ? int(~unsigned(best)) : 0;
    }
}

} // namespace qwenedge::raw_q6
