#pragma once
#include "ggml.h"
namespace slave::native {
// Null when the pinned backend uses a different softmax reduction.
ggml_tensor *draft_top(ggml_context *, ggml_tensor *logits, bool scored, ggml_tensor *&ids,
                       ggml_tensor *&confidence);
} // namespace slave::native
