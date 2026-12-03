#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// The packed CUDA kernel has one compiled layout. Other geometries use GGML.
struct IqExpertKernel {
    static constexpr int hidden = 2048, inner = 512, top = 8, max_rows = 16;
    static constexpr bool supports_weights(int64_t k, int64_t m, int used) {
        return k == hidden && m == inner && used == top;
    }
};
// All three pointers borrow their model's contiguous, device-resident GGUF weights.
struct IqExpertWeights {
    const void *gate, *up, *down;
    bool iq4_down;
};
std::size_t iq_expert_scratch_bytes(int tokens);
cudaError_t run_iq_experts(const IqExpertWeights &, const float *x, const int *ids, const float *weights,
                           int tokens, float *out, void *scratch, std::size_t capacity, cudaStream_t stream,
                           const int *active_rows, const void *prequantized);
