#pragma once
#include "ggml-cuda/vecdotq.cuh"

namespace qwenedge::native {
// The HC down projection has 260 output rows and 8192 input features.
// Divide one output row among several warps so even the narrow matrix
// can keep all SMs busy. Every token reuses the same original GGUF tile.
template<int Tokens, int Warps>
__global__ void hc_down_rows(const block_q8_0 *weights, const block_q8_1 *input,
                             float *output, int rows) {
    constexpr int blocks = 8192 / 32;
    __shared__ float parts[Tokens][Warps][32];
    const int row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto *w = weights + size_t(row) * blocks;
    float acc[Tokens]{};
    const int pair = 2 * (lane % 4);
    for (int b = 8 * warp + lane / 4; b < blocks; b += 8 * Warps) {
        const auto &wb = w[b];
        int v[]{get_int_b2(wb.qs, pair), get_int_b2(wb.qs, pair + 1)};
        const float scale = __half2float(wb.d);
#pragma unroll
        for (int j = 0; j < Tokens; ++j) {
            const auto &a = input[j * blocks + b];
            int u[]{get_int_b4(a.qs, pair), get_int_b4(a.qs, pair + 1)};
            acc[j] += vec_dot_q8_0_q8_1_impl<float, 2>(v, u, scale, __low2float(a.ds));
        }
    }
    for (int j = 0; j < Tokens; ++j) parts[j][warp][lane] = acc[j];
    __syncthreads();
    for (int token = warp; token < Tokens; token += Warps) {
        float sum = parts[token][0][lane];
        for (int k = 1; k < Warps; ++k) sum += parts[token][k][lane];
        sum = warp_reduce_sum<32>(sum);
        if (!lane) output[token * rows + row] = sum;
    }
}
} // namespace qwenedge::native
