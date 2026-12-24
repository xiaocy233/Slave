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
struct IqRouteGroups {
    int count, slot[32];
    unsigned voters[32];
};
struct IqExpertFill {
    const IqRouteGroups *groups = nullptr;
    bool async_stage = false;
    bool fused_output = false;
};
enum class IqGateFormat { iq2_s, iq3_s, iq3_xxs, iq4_xs };
// Called before graph capture; results are cached by device/format/rows/staging.
int choose_cached_gate_rows(IqGateFormat format, int rows, bool async_stage,
                            const void *gate, const void *up, int slots);
cudaError_t prepare_iq_input(const float *input, void *quantized, int elements, cudaStream_t stream);
cudaError_t run_cached_gate(IqGateFormat format, const void *gate, const void *up, const void *input_q8,
                            const int *slots, int tokens, float *mid, cudaStream_t stream,
                            void *packed_mid = nullptr, IqExpertFill fill = {});
cudaError_t run_cached_down(bool iq4, const void *down, const void *input_q8, const int *slots,
                            const float *weights, int tokens, float *out, cudaStream_t stream);
cudaError_t run_auto_down(bool iq4, const void *down, const void *input_q8, const int *slots,
                           const float *weights, int tokens, float *out, float *parts, cudaStream_t stream);
std::size_t iq_expert_scratch_bytes(int tokens);
cudaError_t run_iq_experts(const IqExpertWeights &, const float *x, const int *ids, const float *weights,
                           int tokens, float *out, void *scratch, std::size_t capacity, cudaStream_t stream,
                           const int *active_rows, const void *prequantized, bool cached = false,
                           IqExpertFill fill = {});

cudaError_t run_draft_q4_gate(const void *, const void *, const void *, const int *, void *, cudaStream_t);
cudaError_t run_draft_q4_down(const void *, const void *, const int *, const float *, const float *, float *, cudaStream_t);
cudaError_t run_draft_nvfp4_gate(const void *gate, const void *up, const float *gate_sc2, const float *up_sc2,
                                 int K, int N, std::size_t expert_bytes, const float *x,
                                 const int *raw_ids, const int *slots, int top, void *mid_h, cudaStream_t stream);
cudaError_t run_draft_nvfp4_down(const void *down, const float *down_sc2, int K, int N, std::size_t expert_bytes,
                                 const void *mid_h, const int *raw_ids, const int *slots, const float *weights,
                                 int top, const float *shared_add, float *out, cudaStream_t stream);
