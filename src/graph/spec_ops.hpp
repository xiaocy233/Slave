#pragma once
#include "ggml.h"
namespace qwenedge::native {
// Return null when the backend requires its generic reduction.
ggml_tensor *draft_top(ggml_context *, ggml_tensor *logits, bool scored, ggml_tensor *&ids,
                       ggml_tensor *&confidence);
ggml_tensor *round_live(ggml_context *, ggml_tensor *confidence, float threshold = 0.15f);
ggml_tensor *round_mask(ggml_context *, ggml_tensor *positions, int width, int sliding, bool bidirectional);
} // namespace qwenedge::native
