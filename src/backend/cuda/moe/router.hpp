#pragma once
#include "ggml.h"

namespace slave::native {
ggml_tensor *router_word_product(ggml_context *, ggml_tensor *words, ggml_tensor *x);
bool supports_fused_route(const ggml_tensor *logits, int top_k);
ggml_tensor *router_projection_four(ggml_context *c, ggml_tensor *weight, ggml_tensor *x,
                                    ggml_tensor *second = nullptr);
// Two planes of 8 contiguous values per row. The ID view reinterprets the
// first plane as int32. Both views share the same graph dependency.
ggml_tensor *route256x8(ggml_context *c, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights);
ggml_tensor *routed_sum8(ggml_context *, ggml_tensor *down, ggml_tensor *weights, ggml_tensor *shared);
ggml_tensor *draft_q4_experts(ggml_context *, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
                              ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights, ggml_tensor *shared);
} // namespace slave::native
