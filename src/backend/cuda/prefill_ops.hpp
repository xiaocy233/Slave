#pragma once
#include "ggml.h"

namespace qwenedge::native {
ggml_tensor *hc_prefill_norm(ggml_context *, ggml_tensor *input, ggml_tensor *scale, float epsilon,
                             ggml_tensor *&normalized, ggml_tensor **combined = nullptr);
}
