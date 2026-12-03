#pragma once
#include "common.cuh"

#include "s26_tsum.cuh"

// Strata native_mmvq.cu's Q6_K integer decode and four-warp floating-point
// reduction. The CUDA module consumes the original GGUF bytes and the
// standard Q8_1 activations shared by dense and expert projections.
namespace slave::raw_q6 {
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

template <int T, int Rows, int NB, bool Stage>
__device__ __forceinline__ void project_tile(const block_q6_K *__restrict__ raw,
                                             const block_q8_1 *__restrict__ x, float *__restrict__ out, int m,
                                             unsigned char *scratch) {
    constexpr int Bytes = Rows * NB * sizeof(block_q6_K);
    unsigned char *wbuf = scratch;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * Rows;
    const auto *w = raw + size_t(row) * NB;
    if constexpr (Stage) {
        static_assert(Bytes % 16 == 0);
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
            const auto ww = decode(w[r * NB + b], lane);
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
template <int T>
inline void standard_width(const block_q6_K *w, const block_q8_1 *x, float *y, int k, int rows,
                           const int *live, cudaStream_t stream) {
    if (k == 512)
        standard_launch<T, 2>(w, x, y, rows, live, stream);
    else if (k == 2048)
        standard_launch<T, 8>(w, x, y, rows, live, stream);
    else
        standard_launch<T, 16>(w, x, y, rows, live, stream);
}
inline bool supported_shape(int width, int rows) {
    return (width == 512 || width == 2048 || width == 4096) && rows > 0 && rows % 16 == 0;
}

} // namespace slave::raw_q6
