#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>

namespace qwenedge::native {
struct GdnPrefillInput {
    const void *qkv;
    const float *conv, *history;
    const int *back;
    const float *alpha, *beta, *bias, *decay;
    int rows, heads, qkv_stride, history_stride, alpha_stride, beta_stride;
    float epsilon;
    bool qkv_f16 = false;
};
size_t gdn_prefill_workspace_bytes(int rows, int heads);
void gdn_prefill_prepare_cuda(const GdnPrefillInput &, void *scratch, cudaStream_t);
void gdn_prefill_finish_cuda(const GdnPrefillInput &, const float *initial, const void *gate, int gate_stride, bool gate_f16,
                             const float *norm, void *scratch, float *out, float *next_state, float *next_history,
                             bool sigmoid, cudaStream_t, int8_t *out_i8 = nullptr, float *out_sc = nullptr);
} // namespace qwenedge::native
