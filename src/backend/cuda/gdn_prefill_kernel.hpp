#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>

namespace qwenedge::native {
struct GdnPrefillInput {
    const float *qkv, *conv, *history;
    const int *back;
    const float *alpha, *beta, *bias, *decay;
    int rows, heads, qkv_stride, history_stride, alpha_stride, beta_stride;
    float epsilon;
};
size_t gdn_prefill_workspace_bytes(int rows, int heads);
void gdn_prefill_prepare_cuda(const GdnPrefillInput &, void *scratch, cudaStream_t);
void gdn_prefill_finish_cuda(const GdnPrefillInput &, const float *initial, const float *gate, int gate_stride,
                             const float *norm, void *scratch, float *out, float *next_state, float *next_history,
                             bool sigmoid, cudaStream_t);
} // namespace qwenedge::native
