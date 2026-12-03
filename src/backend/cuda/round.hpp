#pragma once
#include "ggml.h"

namespace slave::native {
inline bool supports_round_norm(int64_t width) { return width == 2048 || width == 4096; }
bool supports_round_q8_product(const ggml_tensor *weight);
ggml_tensor *round_add_norm(ggml_context *, ggml_tensor *residual, ggml_tensor *branch, ggml_tensor *scale,
                            ggml_tensor *shared, ggml_tensor *shared_gate, float eps, ggml_tensor *&sum,
                            ggml_tensor *&normalized, ggml_tensor **q8 = nullptr);
ggml_tensor *round_swiglu_q8(ggml_context *, ggml_tensor *pair);
ggml_tensor *round_quantize(ggml_context *, ggml_tensor *);
ggml_tensor *round_q8_product(ggml_context *, ggml_tensor *weight, ggml_tensor *q8);
ggml_tensor *join_features(ggml_context *, ggml_tensor **rows, int count);
ggml_tensor *round_live(ggml_context *, ggml_tensor *confidence);
int independent_query_group(int window, int dim, int heads, int kv_heads);
ggml_tensor *round_mask(ggml_context *, ggml_tensor *positions, int context_width, int sliding,
                        bool bidirectional);
} // namespace slave::native
