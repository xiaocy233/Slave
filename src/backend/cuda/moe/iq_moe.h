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
struct IqGateWait {
    const int *fill_from = nullptr;
    cudaEvent_t ready = nullptr;
};
struct IqExpertFill {
    const int *logical_by_slot;
    const uint4 *gate_source, *up_source;
    uint4 *gate_dest, *up_dest;
    const IqRouteGroups *groups;
    float *down_partial;
    const uint4 *down_source;
    int host_slot_base;
    bool async_stage, single_voter;
    int persistent_blocks;
    int tile_rows;
    cudaEvent_t down_ready;
    bool fused_output;
};
enum class IqGateFormat { iq2_s, iq3_s, iq3_xxs, iq4_xs };
cudaError_t prepare_iq_input(const float *input, void *quantized, int elements, cudaStream_t stream);
cudaError_t run_cached_gate(IqGateFormat format, const void *gate, const void *up, const void *input_q8,
                            const int *slots, int tokens, float *mid, cudaStream_t stream,
                            void *packed_mid = nullptr, IqExpertFill fill = {});
cudaError_t run_cached_down(bool iq4, const void *down, const void *input_q8, const int *slots,
                            const float *weights, int tokens, float *out, cudaStream_t stream, IqExpertFill fill = {});
std::size_t iq_expert_scratch_bytes(int tokens);
cudaError_t run_iq_experts(const IqExpertWeights &, const float *x, const int *ids, const float *weights,
                           int tokens, float *out, void *scratch, std::size_t capacity, cudaStream_t stream,
                           const int *active_rows, const void *prequantized, bool cached = false,
                           IqExpertFill fill = {}, IqGateWait wait = {});

cudaError_t run_draft_q4_gate(const void *, const void *, const void *, const int *, void *, cudaStream_t);
cudaError_t run_draft_q4_down(const void *, const void *, const int *, const float *, const float *, float *, cudaStream_t);
