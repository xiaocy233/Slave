#pragma once
#include "ggml.h"

namespace qwenedge::native {
ggml_tensor *router_word_product(ggml_context *, ggml_tensor *words, ggml_tensor *x);
bool supports_fused_route(const ggml_tensor *logits, int top_k);
ggml_tensor *router_projection_four(ggml_context *c, ggml_tensor *weight, ggml_tensor *x);
// Two planes of 8 contiguous values per row. The ID view reinterprets the
// first plane as int32. Both views share the same graph dependency.
ggml_tensor *route256x8(ggml_context *c, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights);
ggml_tensor *router_words_route(ggml_context *c, ggml_tensor *words, ggml_tensor *x, int experts, int top_k,
                                ggml_tensor *&logits_out, ggml_tensor *&ids_out, ggml_tensor *&weights_out);
ggml_tensor *draft_q4_experts(ggml_context *, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
                              ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights, ggml_tensor *shared);
ggml_tensor *draft_nvfp4_experts(ggml_context *, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *down,
                                 ggml_tensor *gate_sc2, ggml_tensor *up_sc2, ggml_tensor *down_sc2,
                                 ggml_tensor *x, ggml_tensor *raw_ids, ggml_tensor *slots,
                                 ggml_tensor *weights, ggml_tensor *shared);
void cuda_warmup_router_ops();
} // namespace qwenedge::native
