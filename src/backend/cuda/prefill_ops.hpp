#pragma once
#include "ggml.h"

namespace qwenedge::native {
ggml_tensor *hc_prefill_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *scale, float eps, ggml_tensor *&normalized,
                             ggml_tensor **combined = nullptr, bool f16_norm = false);
ggml_tensor *cuda_cast_vec4(ggml_context *c, ggml_tensor *x, ggml_type dst_type);
ggml_tensor *hc_prefill_post_vec4(ggml_context *c, ggml_tensor *branch, ggml_tensor *residual, ggml_tensor *gate);
}
