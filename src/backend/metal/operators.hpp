#pragma once
#include "ggml.h"
namespace slave::native {
ggml_tensor *metal_hc_combine(ggml_context *, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject);
ggml_tensor *metal_gdn128(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                          ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias, ggml_tensor *rate,
                          ggml_tensor *storage, ggml_tensor *control, int update_slots);
ggml_tensor *metal_restore_gdn(ggml_context *, ggml_tensor *bank, ggml_tensor *updates, ggml_tensor *control, int slots);
ggml_tensor *metal_mtp_pick(ggml_context *, ggml_tensor *head, ggml_tensor *hidden);
ggml_tensor *metal_add_norm(ggml_context *, ggml_tensor *residual, ggml_tensor *branch, ggml_tensor *scale,
                            float eps, ggml_tensor *&sum, ggml_tensor *&norm);
ggml_tensor *metal_features(ggml_context *, ggml_tensor **features, size_t count);
ggml_tensor *metal_gate_up(ggml_context *, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *x,
                           ggml_tensor *ids, ggml_tensor *live);
ggml_tensor *metal_expert_sum(ggml_context *, ggml_tensor *down, ggml_tensor *weights, ggml_tensor *shared,
                              ggml_tensor *live);
ggml_tensor *metal_live_ids(ggml_context *, ggml_tensor *ids, ggml_tensor *live);
ggml_tensor *metal_conv4(ggml_context *, ggml_tensor *qkv, ggml_tensor *kernel, ggml_tensor *bank,
                         ggml_tensor *back, ggml_tensor *&history);
ggml_tensor *metal_gate_norm(ggml_context *, ggml_tensor *attention, ggml_tensor *gate, ggml_tensor *scale,
                             float eps, bool sigmoid);
} // namespace slave::native
