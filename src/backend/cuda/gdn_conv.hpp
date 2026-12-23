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
ggml_tensor *gdn_mid_chain(ggml_context *ctx, int layer_idx,
                           ggml_tensor *w_qkv, ggml_tensor *w_z,
                           ggml_tensor *w_beta, ggml_tensor *w_alpha, bool ba_f32, ggml_tensor *w_out,
                           ggml_tensor *x_f32, ggml_tensor *qx_blk64,
                           ggml_tensor *conv_w, ggml_tensor *conv_bank, ggml_tensor *conv_back,
                           ggml_tensor *bias, ggml_tensor *decay, ggml_tensor *norm_w,
                           ggml_tensor *state_bank, ggml_tensor *state_back,
                           ggml_tensor *active_rows, int hk, int hv,
                           float epsilon, bool sigmoid_gate, int record_slots,
                           ggml_tensor *tree_rows = nullptr);
void cuda_warmup_gdn_ops();
} // namespace qwenedge::native
