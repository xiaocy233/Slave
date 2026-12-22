#pragma once
#include "ggml.h"

namespace qwenedge::native {
ggml_tensor *gdn_conv4(ggml_context *ctx, ggml_tensor *qkv, ggml_tensor *weights, ggml_tensor *history_bank,
                       ggml_tensor *back, int qk_channels = 0, float epsilon = 0.f, ggml_tensor *tree = nullptr,
                       ggml_tensor *active_rows = nullptr);
// Consumes normalized Q/K and convolved V, and writes rollback states by warp-owned column.
ggml_tensor *gdn_step128(ggml_context *, ggml_tensor *mixed, ggml_tensor *alpha, ggml_tensor *beta,
                         ggml_tensor *bias, ggml_tensor *decay, ggml_tensor *bank, ggml_tensor *back,
                         ggml_tensor *active, int record_slots = 0, ggml_tensor *tree = nullptr);
ggml_tensor *gdn_restore128(ggml_context *, ggml_tensor *bank, ggml_tensor *control, int heads, int slots);
ggml_tensor *gdn_gate_norm(ggml_context *, ggml_tensor *attn, ggml_tensor *gate, ggml_tensor *scale,
                           float epsilon, bool sigmoid = false, bool pack = false);
ggml_tensor *gdn_fused_conv_step128(ggml_context *, ggml_tensor *qkv, ggml_tensor *conv_w,
                                    ggml_tensor *conv_bank, ggml_tensor *conv_back,
                                    ggml_tensor *alpha, ggml_tensor *beta,
                                    ggml_tensor *bias, ggml_tensor *decay,
                                    ggml_tensor *state_bank, ggml_tensor *state_back,
                                    ggml_tensor *active, int groups, float epsilon, int record_slots = 0);
ggml_tensor *gdn_gate_norm_i8(ggml_context *, ggml_tensor *attn, ggml_tensor *gate, ggml_tensor *scale,
                              float epsilon, bool sigmoid = false, ggml_tensor *active_rows = nullptr,
                              ggml_tensor *qkv_for_conv_qk = nullptr, ggml_tensor *conv_bank = nullptr,
                              ggml_tensor *conv_back = nullptr, int qk_channels = 0);
} // namespace qwenedge::native
