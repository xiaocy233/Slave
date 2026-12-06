#pragma once
#include "ggml.h"

namespace slave::native {
inline bool supports_round_norm(int64_t width) { return width == 2048 || width == 4096; }
bool supports_round_q8_product(const ggml_tensor *weight);
ggml_tensor *unpack_ple_rows(ggml_context *, ggml_tensor *rows);
ggml_tensor *ple_convolution(ggml_context *, ggml_tensor *history, ggml_tensor *taps,
                             ggml_tensor *gated, ggml_tensor *residual);
ggml_tensor *qsa_pool_keys(ggml_context *, ggml_tensor *raw, int ratio, int groups,
                           ggml_tensor *cache = nullptr, ggml_tensor *positions = nullptr);
ggml_tensor *hc_norm_q8(ggml_context *, ggml_tensor *x, ggml_tensor *scale, float eps,
                        ggml_tensor *&normalized, ggml_tensor *&packed, ggml_tensor **combined = nullptr);
ggml_tensor *hc_activate(ggml_context *, ggml_tensor *projection, int branches,
                         ggml_tensor *&low, ggml_tensor *&injection, ggml_tensor **packed = nullptr);
ggml_tensor *qsa_block_mask(ggml_context *, ggml_tensor *scores, ggml_tensor *positions,
                            int window, int pool, int top);
ggml_tensor *round_add_norm(ggml_context *, ggml_tensor *residual, ggml_tensor *branch, ggml_tensor *scale,
                            ggml_tensor *shared, ggml_tensor *shared_gate, float eps, ggml_tensor *&sum,
                            ggml_tensor *&normalized, ggml_tensor **q8 = nullptr);
ggml_tensor *round_swiglu_q8(ggml_context *, ggml_tensor *pair);
ggml_tensor *attention_gate_q8(ggml_context *, ggml_tensor *attention, ggml_tensor *query, int head_dim);
ggml_tensor *round_quantize(ggml_context *, ggml_tensor *);
ggml_tensor *round_q8_product(ggml_context *, ggml_tensor *weight, ggml_tensor *q8);
ggml_tensor *join_features(ggml_context *, ggml_tensor **rows, int count);
int independent_query_group(int window, int dim, int heads, int kv_heads);
} // namespace slave::native
