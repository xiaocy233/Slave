#pragma once
#include "ggml.h"

namespace slave::native {
bool supports_fused_route(const ggml_tensor *logits, int top_k);
// Two planes of 8 contiguous values per row. The ID view reinterprets the
// first plane as int32. Both views share the same graph dependency.
ggml_tensor *route256x8(ggml_context *c, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights);
} // namespace slave::native
