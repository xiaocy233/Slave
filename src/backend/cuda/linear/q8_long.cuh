#pragma once
#include "ggml-cuda/vecdotq.cuh"

namespace qwenedge::native {
template<int Tokens, int Warps, int Blocks = 256>
__global__ void hc_down_rows(const block_q8_0 *__restrict__ weights, const block_q8_1 *__restrict__ input,
                             float *__restrict__ output, int rows) {
    __shared__ float parts[Tokens][Warps][32];
    const int row = int(blockIdx.x), lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const auto *w = weights + size_t(row) * Blocks;
    float acc[Tokens]{};
    const int pair = 2 * (lane & 3);
    for (int b = 8 * warp + (lane >> 2); b < Blocks; b += 8 * Warps) {
        const auto &wb = w[b];
        int v[]{get_int_b2(wb.qs, pair), get_int_b2(wb.qs, pair + 1)};
        const float scale = __half2float(wb.d);
#pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            const auto &a = input[j * Blocks + b];
            int u[]{get_int_b4(a.qs, pair), get_int_b4(a.qs, pair + 1)};
            acc[j] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, scale, __low2float(a.ds));
        }
    }
#pragma unroll
    for (int j = 0; j < Tokens; ++j) parts[j][warp][lane] = acc[j];
    __syncthreads();
    for (int token = warp; token < Tokens; token += Warps) {
        float sum = parts[token][0][lane];
#pragma unroll
        for (int k = 1; k < Warps; ++k) sum += parts[token][k][lane];
        sum = warp_reduce_sum<32>(sum);
        if (!lane) output[token * rows + row] = sum;
    }
}

template<int Tokens, int Warps, int Blocks = 256, int InjSplit = 4>
__global__ void hc_down_inject_rows(const block_q8_0 *__restrict__ weights, const block_q8_1 *__restrict__ input,
                                    const float *__restrict__ inj_weights, const float *__restrict__ normalized,
                                    float *__restrict__ output, int down_rows, int inj_rows) {
    __shared__ float parts[Tokens][Warps][32];
    const int bid = int(blockIdx.x), lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    const int inj_ctas = inj_rows * InjSplit;
    const int total_cols = down_rows + inj_ctas;
    const bool is_inj = bid < inj_ctas;
    const int out_col = is_inj ? (down_rows + bid) : (bid - inj_ctas);
    float acc[Tokens]{};
    if (!is_inj) {
        const auto *w = weights + size_t(out_col) * Blocks;
        const int pair = 2 * (lane & 3);
        for (int b = 8 * warp + (lane >> 2); b < Blocks; b += 8 * Warps) {
            const auto &wb = w[b];
            int v[]{get_int_b2(wb.qs, pair), get_int_b2(wb.qs, pair + 1)};
            const float scale = __half2float(wb.d);
#pragma unroll
            for (int j = 0; j < Tokens; ++j) {
                const auto &a = input[j * Blocks + b];
                int u[]{get_int_b4(a.qs, pair), get_int_b4(a.qs, pair + 1)};
                acc[j] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, scale, __low2float(a.ds));
            }
        }
    } else {
        constexpr int kVec4 = (Blocks * 32) / 4;
        constexpr int kChunk = kVec4 / InjSplit;
        const int inj_r = bid / InjSplit;
        const int part  = bid % InjSplit;
        const int k0 = part * kChunk;
        const auto *iw4 = reinterpret_cast<const float4 *>(inj_weights) + size_t(inj_r) * kVec4;
        const auto *x4  = reinterpret_cast<const float4 *>(normalized);
        for (int k = k0 + int(threadIdx.x); k < k0 + kChunk; k += Warps * 32) {
            const float4 wv = __ldg(iw4 + k);
#pragma unroll
            for (int j = 0; j < Tokens; ++j) {
                const float4 xv = __ldg(x4 + size_t(j) * kVec4 + k);
                acc[j] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[j]))));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Tokens; ++j) parts[j][warp][lane] = acc[j];
    __syncthreads();
    for (int token = warp; token < Tokens; token += Warps) {
        float sum = parts[token][0][lane];
#pragma unroll
        for (int k = 1; k < Warps; ++k) sum += parts[token][k][lane];
        sum = warp_reduce_sum<32>(sum);
        if (!lane) output[token * total_cols + out_col] = sum;
    }
}
} // namespace qwenedge::native
