#pragma once
#include "ggml.h"

namespace qwenedge::native {
ggml_tensor *hc_prefill_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps, ggml_tensor *&normalized,
                             ggml_tensor **combined = nullptr, bool f16_norm = false,
                             ggml_tensor *post_branch = nullptr, ggml_tensor *post_gate = nullptr,
                             bool f16_combined = false);
ggml_tensor *hc_prefill_norm_int8(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps,
                                  ggml_tensor *&normalized, ggml_tensor *&x_int8,
                                  ggml_tensor **combined = nullptr, bool f16_norm = false,
                                  ggml_tensor *post_branch = nullptr, ggml_tensor *post_gate = nullptr,
                                  bool f16_combined = false, ggml_tensor **inv_rms_out = nullptr,
                                  ggml_tensor *post_shared = nullptr, ggml_tensor *post_shared_gate = nullptr,
                                  void *wait_event = nullptr,
                                  ggml_tensor *w_inject = nullptr, ggml_tensor **inj_out = nullptr);
ggml_tensor *cuda_cast_vec4(ggml_context *c, ggml_tensor *x, ggml_type dst_type);
ggml_tensor *hc_prefill_post_vec4(ggml_context *c, ggml_tensor *branch, ggml_tensor *residual, ggml_tensor *gate,
                                  ggml_type dst_type = GGML_TYPE_F32);
ggml_tensor *cuda_attn_gate_mul_vec4(ggml_context *c, ggml_tensor *a, ggml_tensor *full, int head_dim, int heads);
ggml_tensor *cuda_hc_mean_copy_vec4(ggml_context *c, ggml_tensor *x, ggml_tensor *dst, int src_row0, int dst_row0, int count);
ggml_tensor *cuda_concat_rows_v4(ggml_context *c, ggml_tensor *const *srcs, int count);
void cuda_warmup_prefill_ops();
}
