#include "iq_moe.h"
#include "ggml-cuda/vecdotq.cuh"
#include "ggml-cuda/unary.cuh"

// The table expansion is a model-load operation, outside graph capture.
// Inspired by Strata's CUDA NibLoad. Layout and arithmetic are specific to ggml Q8_1.
namespace {

__global__ void quantize(const float *x, block_q8_1 *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int lane = i % 32;
    float v = x[i];
    float a = warp_reduce_max<32>(fabsf(v));
    float sum = warp_reduce_sum<32>(v);
    float d = a / 127.0f;
    y[i / 32].qs[lane] = a == 0 ? 0 : (int8_t)roundf(v / d);
    if (!lane)
        y[i / 32].ds = make_half2(d, sum);
}

template <int layout>
__device__ __forceinline__ float weight_dot(const void *w, int idx, const block_q8_1 &x) {
    const int sub = idx & 7;
    if constexpr (layout == 2)
        return vec_dot_iq4_xs_q8_1(w, &x - sub, idx / 8, 4 * sub);
    return vec_dot_iq3_s_q8_1(w, &x - sub, idx / 8, 2 * sub);
}

// Each half warp evaluates one expert for a single output element. The final
// ordered multiply/add matches the ggml chain across all eight experts.
template <int layout>
__global__ void down_weighted(const void *w, const block_q8_1 *x, const int *ids, const float *weights,
                              int rows, float *out) {
    constexpr int tile = 4, top = IqExpertKernel::top, groups = IqExpertKernel::inner / 32;
    __shared__ float partial[tile][top];
    int lane = threadIdx.x, expert = threadIdx.y, local_row = threadIdx.z;
    int row = blockIdx.x * tile + local_row, t = blockIdx.y;
    int job = t * top + expert;
    float r = weight_dot<layout>(w, (ids[job] * rows + row) * groups + lane, x[job * groups + lane]);
    r = warp_reduce_sum<16>(r);
    if (!lane)
        partial[local_row][expert] = r;
    __syncthreads();
    if (expert == 0 && lane == 0) {
        float sum = __fmul_rn(partial[local_row][0], weights[t * top]);
#pragma unroll
        for (int e = 1; e < top; e++)
            sum = fmaf(partial[local_row][e], weights[t * top + e], sum);
        out[t * rows + row] = sum;
    }
}

#include "iq_down_rows.cuh"
#include "iq_gate_rows.cuh"
#include "iq_gate_pack.cuh"
} // namespace

std::size_t iq_expert_scratch_bytes(int tokens) {
    constexpr int width = IqExpertKernel::hidden, inner = IqExpertKernel::inner, top = IqExpertKernel::top;
    const size_t activation_bytes = width / 32 * sizeof(block_q8_1);
    const size_t gated_bytes = tokens <= 2 ? 0 : inner * sizeof(float);
    return size_t(tokens) * (activation_bytes + top * (gated_bytes + inner / 32 * sizeof(block_q8_1)));
}

template <int layout>
static void launch_down(const IqExpertWeights &m, const block_q8_1 *q, const int *ids, const float *weights,
                        int tokens, float *out, cudaStream_t stream, const int *active) {
    constexpr int rows = IqExpertKernel::hidden, tile = 4;
    if (tokens == 1)
        down_weighted<layout><<<rows / tile, dim3(IqExpertKernel::inner / 32, IqExpertKernel::top, tile), 0, stream>>>(m.down, q, ids, weights, rows, out);
    else
        down_weighted_rows<layout, tile>
            <<<dim3(rows / tile, tokens), 128, 0, stream>>>(m.down, q, ids, weights, rows, out, active);
}

cudaError_t run_iq_experts(const IqExpertWeights &m, const float *x, const int *ids, const float *weights,
                           int tokens, float *out, void *scratch, std::size_t capacity, cudaStream_t stream,
                           const int *active, const void *prequantized) {
    constexpr int width = IqExpertKernel::hidden, inner = IqExpertKernel::inner, top = IqExpertKernel::top;
    if (tokens < 1 || tokens > IqExpertKernel::max_rows || capacity < iq_expert_scratch_bytes(tokens) || !scratch || !out ||
        !weights || !ids || !x)
        return cudaErrorInvalidValue;
    const int jobs = tokens * top;
    auto *input_space = static_cast<block_q8_1 *>(scratch);
    const auto *qx = static_cast<const block_q8_1 *>(prequantized);
    if (!qx) {
        quantize<<<tokens * width / 256, 256, 0, stream>>>(x, input_space, tokens * width);
        qx = input_space;
    }
    auto *mid = reinterpret_cast<float *>(input_space + tokens * (width / 32));
    auto *qh = reinterpret_cast<block_q8_1 *>(mid + (tokens <= 2 ? 0 : jobs * inner));
    if (tokens == 1)
        single_iq2_gate_q8<32>
            <<<dim3(inner / 32, jobs), dim3(32, 32), 0, stream>>>(m.up, m.gate, qx, ids, qh, active);
    else if (tokens == 2)
        single_iq2_gate_q8<16>
            <<<dim3(inner / 32, jobs), dim3(32, 16), 0, stream>>>(m.up, m.gate, qx, ids, qh, active);
    else {
        single_raw_iq2_gate_up<<<dim3(inner / 4, jobs), dim3(32, 4), 0, stream>>>(m.up, m.gate, qx, ids, mid,
                                                                            active);
        quantize<<<jobs * inner / 256, 256, 0, stream>>>(mid, qh, jobs * inner);
    }
    if (m.iq4_down)
        launch_down<2>(m, qh, ids, weights, tokens, out, stream, active);
    else
        launch_down<1>(m, qh, ids, weights, tokens, out, stream, active);
    return cudaGetLastError();
}
