#pragma once
#include "ggml.h"

namespace qwenedge::native {
// Scratch is graph-owned. The result exposes the new state and conv history so
// the graph orders their writes exactly as it does for the serial GDN path.
ggml_tensor *gdn_prefill_prepare(ggml_context *, ggml_tensor *qkv, ggml_tensor *conv, ggml_tensor *history,
                                 ggml_tensor *back, ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias,
                                 ggml_tensor *decay, float epsilon);
ggml_tensor *gdn_prefill_finish(ggml_context *, ggml_tensor *prepared, ggml_tensor *initial, ggml_tensor *gate,
                                ggml_tensor *norm, float epsilon, bool sigmoid, ggml_tensor **next_state,
                                ggml_tensor **next_history);
ggml_tensor *gdn_prefill_finish_i8(ggml_context *, ggml_tensor *prepared, ggml_tensor *initial, ggml_tensor *gate,
                                   ggml_tensor *norm, float epsilon, bool sigmoid, ggml_tensor **next_state,
                                   ggml_tensor **next_history);
} // namespace qwenedge::native
