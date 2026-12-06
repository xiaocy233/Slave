// Single-token GGUF Q4_K MoE in the Qwen4 draft block.
// The activation blocks use the same Q8_1 scales and sums as the native GGML dot.
namespace {
__global__ void draft_q4_gate_up(const block_q4_K *gate, const block_q4_K *up, const block_q8_1 *x,
                                 const int *ids, block_q8_1 *result) {
    constexpr int inner = 512, blocks = 2048 / QK_K;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int expert = ids[blockIdx.y], first = int(blockIdx.x) * 32;
    __shared__ float intermediate[32];
    for (int r = warp; r < 32; r += 8) {
        const int offset = (expert * inner + first + r) * blocks;
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int b = lane / 16; b < blocks; b += 2) {
            g += vec_dot_q4_K_q8_1(gate, x + b * 8, offset + b, 2 * (lane % 16));
            u += vec_dot_q4_K_q8_1(up, x + b * 8, offset + b, 2 * (lane % 16));
        }
        g = warp_reduce_sum<32>(g);
        u = warp_reduce_sum<32>(u);
        if (!lane) intermediate[r] = (g / (1.f + expf(-g))) * u;
    }
    __syncthreads();
    if (!warp) {
        const float v = intermediate[lane];
        const float scale = warp_reduce_max<32>(fabsf(v)) / 127.f;
        const float sum = warp_reduce_sum<32>(v);
        auto &out = result[blockIdx.y * (inner / 32) + blockIdx.x];
        out.qs[lane] = scale ? int8_t(roundf(v / scale)) : 0;
        if (!lane) out.ds = make_half2(scale, sum);
    }
}
__global__ void draft_q4_down(const block_q4_K *down, const block_q8_1 *mid, const int *ids,
                              const float *weights, const float *shared, float *out) {
    constexpr int width = 2048, blocks = 512 / QK_K;
    const int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    float sum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int b = lane / 16;
        const int offset = (ids[e] * width + row) * blocks;
        const float dot = vec_dot_q4_K_q8_1(down, mid + e * 16 + b * 8, offset + b, 2 * (lane % 16));
        const float v = warp_reduce_sum<32>(dot);
        sum = __fadd_rn(sum, __fmul_rn(v, weights[e]));
    }
    if (!lane) out[row] = __fadd_rn(sum, shared[row]);
}
}
cudaError_t run_draft_q4_gate(const void *gate, const void *up, const void *x, const int *ids,
                              void *out, cudaStream_t stream) {
    draft_q4_gate_up<<<dim3(16, 8), 256, 0, stream>>>(static_cast<const block_q4_K *>(gate),
        static_cast<const block_q4_K *>(up), static_cast<const block_q8_1 *>(x), ids, static_cast<block_q8_1 *>(out));
    return cudaPeekAtLastError();
}
cudaError_t run_draft_q4_down(const void *down, const void *mid, const int *ids, const float *weights,
                              const float *shared, float *out, cudaStream_t stream) {
    draft_q4_down<<<256, 256, 0, stream>>>(static_cast<const block_q4_K *>(down), static_cast<const block_q8_1 *>(mid),
                                          ids, weights, shared, out);
    return cudaPeekAtLastError();
}
