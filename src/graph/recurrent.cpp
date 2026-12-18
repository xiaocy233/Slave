#include "plan.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/gdn_conv.hpp"
#include "backend/cuda/gdn_prefill.hpp"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>

namespace qwenedge::native {

Tensor *Plan::snapshot_index() {
    if (!snapshot)
        snapshot = control ? ggml_view_1d(c, control, 1, 2 * n * sizeof(int)) : input(GGML_TYPE_I32, 1);
    return snapshot;
}
Tensor *Plan::linear(int i, Tensor *x) {
    const auto &state = mem.layers[i];
    auto *kernel = weight(i, "ssm_conv1d.weight");
    const int d = s.state_dim, hk = s.k_groups, hv = s.v_groups, history = int(kernel->ne[0] - 1);
    const int channels = int(kernel->ne[1]);
    auto *qkv = project(i, "attn_qkv.weight", x, false);
    const int slots = pass == Pass::Prefill ? 1 : std::min(n, mem.slots);
#ifdef QWENEDGE_HAS_CUDA
    if ((pass == Pass::Prefill || pass == Pass::WarmPrefill) && devices.gpu && !mem.host_buffer &&
        s.hc > 1 && n >= 32 &&
        d == 128 && hk == 16 && (hv == 32 || hv == 48) && history == 3 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32 &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32) {
        auto *prepared = gdn_prefill_prepare(c, qkv, kernel, state.conv, snapshot_index(),
            project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
            weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), s.eps);
        ggml_backend_sched_set_tensor_backend(sched, prepared, devices.fast());
        auto *upd_ctrl = (continuation && chunk_index) ? continuation
            : (record_control ? record_control : mem.update_control);
        auto *initial = state.updates
            ? gdn_restore128(c, state.updates, upd_ctrl, hv, mem.slots)
            : ggml_get_rows(c, state.recurrent, snapshot_index());
        ggml_backend_sched_set_tensor_backend(sched, initial, devices.fast());
        Tensor *next_state = nullptr, *next_history = nullptr;
        auto *out = gdn_prefill_finish(c, prepared, initial, project(i, "attn_gate.weight", x, false),
            weight(i, "ssm_norm.weight"), s.eps, true, &next_state, &next_history);
        ggml_backend_sched_set_tensor_backend(sched, out->src[0], devices.fast());
        expand(ggml_cpy(c, next_state, ggml_view_1d(c, state.recurrent, d*d*hv, 0)));
        expand(ggml_cpy(c, next_history, ggml_view_1d(c, state.conv, history*channels, 0)));
        return project(i, "ssm_out.weight", out);
    }
#endif
    Tensor *mixed;
    bool conv_normalized = false;
#ifdef QWENEDGE_HAS_METAL
    const bool forward_tree = tree_rows && mem.metal_batch.fp16_kernels;
    if (devices.gpu && ((pass == Pass::Verify && slots == n) || pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
        history == 3 && kernel->type == GGML_TYPE_F32 &&
        kernel->buffer && !ggml_backend_buffer_is_host(kernel->buffer) && qkv->nb[0] == sizeof(float) &&
        ggml_is_contiguous(state.conv)) {
        const bool linear_verify = pass == Pass::Verify && !tree_rows && mem.metal_batch.fp16_kernels &&
                                n <= 8 && qkv->nb[1] % 16 == 0 &&
                                qkv->view_offs % 16 == 0 && s.hc > 1 && sm_device_has_ssd_linear();
        conv_normalized = d == 128 && ((slots == 1 && n >= 32) || (tree_rows && !forward_tree) || linear_verify);
        mixed = metal_conv4(c, qkv, kernel, state.conv, snapshot_index(), slots,
                            conv_normalized ? 2 * d * hk : 0, s.eps, tree_rows,
                            tree_rows && state.conv->ne[1] > mem.slots);
        ggml_backend_sched_set_tensor_backend(sched, mixed, devices.fast());
    } else
#endif
#ifdef QWENEDGE_HAS_CUDA
    if ((state.updates || model.gpu_moe || (split && target.canonical_q6)) &&
        pass == Pass::Verify && slots == n && devices.gpu && history == 3 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel)) {
        conv_normalized = d == 128;
        mixed = gdn_conv4(c, qkv, kernel, state.conv, snapshot_index(), conv_normalized ? 2 * d * hk : 0, s.eps, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, mixed, devices.fast());
    } else
#endif
    {
        auto *old = ggml_reshape_2d(c, ggml_get_rows(c, state.conv, snapshot_index()), history, channels);
        auto *conv = ggml_concat(c, old, ggml_transpose(c, qkv), 0);
        for (int j = 0; j < slots; ++j) {
            auto *src = ggml_view_2d(c, conv, history, channels, conv->nb[1], (n - j) * conv->nb[0]);
            auto *dst = ggml_view_2d(c, state.conv, history, channels, history * sizeof(float),
                                     j * state.conv->nb[1]);
            expand(ggml_cpy(c, src, dst));
        }
        mixed = ggml_silu(c, ggml_ssm_conv(c, conv, kernel));
    }
    auto view = [&](int h, int off) {
        return ggml_view_3d(c, mixed, d, h, n, d * sizeof(float), channels * sizeof(float),
                            off * sizeof(float));
    };
    auto normalize = [&](Tensor *t) {
        if (conv_normalized) return t;
        return ggml_scale(c, ggml_rms_norm(c, t, s.eps / d), 1.0f / std::sqrt(float(d)));
    };
    Tensor *attn = nullptr;
#ifdef QWENEDGE_HAS_METAL
    const bool chunked = (pass == Pass::Prefill || pass == Pass::WarmPrefill) && slots == 1 && n >= 32;
    if (((pass == Pass::Verify && slots == n) || chunked) && devices.gpu && d == 128 &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && ggml_nelements(weight(i, "ssm_dt.bias")) == hv &&
        weight(i, "ssm_a")->type == GGML_TYPE_F32 && ggml_nelements(weight(i, "ssm_a")) == hv) {
        attn = metal_gdn128(c, normalize(view(hk, 0)), normalize(view(hk, d * hk)), view(hv, 2 * d * hk),
                           project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
                           weight(i, "ssm_dt.bias"), weight(i, "ssm_a"),
                           state.updates ? state.updates : state.recurrent,
                           state.updates ? (continuation && chunk_index ? continuation : mem.update_control) : snapshot_index(),
                           state.updates ? mem.slots : 0, chunked,
                           prefill_scratch, tree_rows, mem.tree_tape);
        if (forward_tree) attn->op_params[10] = 1;
        if (pass == Pass::Verify && mem.metal_batch.fp16_kernels && !tree_rows &&
            state.updates && hv == 32 && n <= 8 && sm_device_has_ssd_linear())
            attn->op_params[11] = 1;
        if (chunked && pass == Pass::Prefill && mem.metal_batch.fp16_kernels && hv == 32)
            attn->op_params[11] = 1;
        ggml_backend_sched_set_tensor_backend(sched, attn, devices.fast());
    } else
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (conv_normalized &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32) {
        auto *step_ctrl = (continuation && chunk_index) ? continuation
            : (record_control ? record_control : mem.update_control);
        auto *y = gdn_step128(c, mixed, project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
                              weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), state.updates ? state.updates : state.recurrent,
                              state.updates ? step_ctrl : snapshot,
                              active_rows, state.updates ? mem.slots : 0, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, y, devices.fast());
        attn = ggml_view_3d(c, y, d, hv, n, d * sizeof(float), d * hv * sizeof(float), 0);
    } else
#endif
    {
        auto *q = normalize(view(hk, 0));
        auto *k = normalize(view(hk, d * hk));
        auto *v = view(hv, 2 * d * hk);
        auto *beta = ggml_sigmoid(c, project(i, "ssm_beta.weight", x));
        auto *alpha =
            ggml_softplus(c, ggml_add(c, project(i, "ssm_alpha.weight", x), weight(i, "ssm_dt.bias")));
        auto *g = ggml_mul(c, alpha, weight(i, "ssm_a"));
        Tensor *initial;
#ifdef QWENEDGE_HAS_CUDA
        if (state.updates) {
            GGML_ASSERT(slots == 1);
            auto *upd_ctrl = (continuation && chunk_index) ? continuation
                : (record_control ? record_control : mem.update_control);
            initial = gdn_restore128(c, state.updates, upd_ctrl, hv, mem.slots);
            ggml_backend_sched_set_tensor_backend(sched, initial, devices.fast());
        } else
#endif
#ifdef QWENEDGE_HAS_METAL
        if (state.updates) {
            initial = metal_restore_gdn(c, state.recurrent, state.updates, mem.update_control, mem.slots);
            ggml_backend_sched_set_tensor_backend(sched, initial, devices.fast());
        } else
#endif
            initial = ggml_get_rows(c, state.recurrent, snapshot);
        auto *init = ggml_reshape_4d(c, initial, d, d, hv, 1);
        auto *y = ggml_gated_delta_net(c, q, k, v, ggml_reshape_3d(c, g, 1, hv, n),
                                       ggml_reshape_3d(c, beta, 1, hv, n), init, slots);
        auto *next = ggml_view_2d(c, y, state.recurrent->ne[0], slots, state.recurrent->nb[1],
                                  size_t(d) * hv * n * sizeof(float));
        auto *dest =
            ggml_view_3d(c, state.recurrent, state.recurrent->ne[0], 1, slots, state.recurrent->nb[1],
                         state.recurrent->nb[1], 0);
        expand(ggml_cpy(c, next, dest));
        attn = ggml_view_3d(c, y, d, hv, n, d * sizeof(float), d * hv * sizeof(float), 0);
    }
    bool contiguous_gate = !conv_normalized;
#ifdef QWENEDGE_HAS_METAL
    if (s.hc > 1) contiguous_gate = false;
#endif
    auto *gate_proj = project(i, "attn_gate.weight", x, contiguous_gate);
    auto *z = ggml_view_3d(c, gate_proj, d, hv, n, d * sizeof(float), gate_proj->nb[1], 0);
#ifdef QWENEDGE_HAS_CUDA
    auto *scale = weight(i, "ssm_norm.weight");
    if (conv_normalized && scale->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float)) {
        auto *w = weight(i, "ssm_out.weight");
        const bool pack = s.hc > 1 && w->type == GGML_TYPE_Q8_0 &&
                          w->buffer && !ggml_backend_buffer_is_host(w->buffer) && ggml_is_contiguous(w);
        auto *out = gdn_gate_norm(c, attn, z, scale, s.eps, s.hc > 1, pack);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        if (pack) {
            const bool small_q8 = n >= 2 && n <= 8 && size_t(n) * size_t(w->ne[0] / 32) * 36 <= 49152 && w->ne[1] <= 16384;
            auto *projection = small_q8 ? dense_q8_rows(c, w, out) : round_q8_product(c, w, out);
            ggml_backend_sched_set_tensor_backend(sched, projection, devices.fast());
            return projection;
        }
        return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (pass == Pass::Verify || pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float) &&
        ggml_is_contiguous(attn)) {
        if (tree_rows && !forward_tree && attn->op == GGML_OP_CUSTOM && attn->src[9] == tree_rows) {
            auto*fused=metal_gdn_tree_gate(c,mixed,attn->src[3],attn->src[4],attn->src[5],attn->src[6],
                attn->src[7],attn->src[8],mem.slots,tree_rows,z,weight(i,"ssm_norm.weight"),hk,s.eps,s.hc>1);
            if(auto*with_conv=metal_gdn_tree_conv_gate(c,fused))fused=with_conv;
            ggml_backend_sched_set_tensor_backend(sched,fused,devices.fast());
            return project(i,"ssm_out.weight",ggml_reshape_2d(c,fused,d*hv,n));
        }
        auto *ow = weight(i, "ssm_out.weight");
        // The prefill projection accepts the same saturated half input
        // for a planar weight, even though its original GGUF tensor is on CPU.
        const bool planar = pass == Pass::Prefill && mem.metal_batch.fp16_kernels &&
            target.dense_plane_weights.contains(ow) && !model.projections.contains(ow) &&
            (ow->type == GGML_TYPE_Q6_K || ow->type == GGML_TYPE_Q8_0);
        const bool packed = n >= 256 && sm_device_has_mpp() &&
            (pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
            ggml_is_matrix(ow) && ggml_is_contiguous(ow) &&
            (planar || (ow->type == GGML_TYPE_Q8_0 && ow->buffer && !ggml_backend_buffer_is_host(ow->buffer)));
        auto *out = metal_gate_norm(c, attn, z, weight(i, "ssm_norm.weight"), s.eps, s.hc > 1, packed);
        if (pass == Pass::Verify && mem.metal_batch.fp16_kernels && s.hc > 1 && !tree_rows &&
            n <= 8 && d == 128 && hv == 32 && target.dense_plane_weights.contains(ow))
            out->op_params[9] = 1; // May fold the following BF16 pack into this gate.
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
    }
#endif
    auto *output_gate = s.hc > 1 ? ggml_sigmoid(c, z) : ggml_silu(c, z);
    auto *out = ggml_mul(c, norm(attn, weight(i, "ssm_norm.weight")), output_gate);
    return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
}

} // namespace qwenedge::native
