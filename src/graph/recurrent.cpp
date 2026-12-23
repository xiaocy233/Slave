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
    if (!snapshot) {
        snapshot = control ? ggml_view_1d(c, control, 1, 2 * n * sizeof(int)) : input(GGML_TYPE_I32, 1);
        if (!control && devices.gpu)
            ggml_backend_sched_set_tensor_backend(sched, snapshot, devices.fast());
    }
    return snapshot;
}
Tensor *Plan::linear(int i, Tensor *x) {
    const auto &state = mem.layers[i];
    auto *kernel = weight(i, "ssm_conv1d.weight");
    const int d = s.state_dim, hk = s.k_groups, hv = s.v_groups, history = int(kernel->ne[0] - 1);
    const int channels = int(kernel->ne[1]);
    const int slots = pass == Pass::Prefill ? 1 : std::min(n, mem.slots);
    Tensor *qkv = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    const bool cuda_gdn_prefill = (pass == Pass::Prefill || pass == Pass::WarmPrefill) && devices.gpu && !mem.host_buffer &&
        s.hc > 1 && n >= 32 &&
        d == 128 && hk == 16 && (hv == 32 || hv == 48) && history == 3 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32 &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32;
    Tensor *gate = nullptr;
    if (cuda_gdn_prefill && pass == Pass::Prefill && ggml_is_matrix(x) && x->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && x->ne[1] >= 256 && supports_fp16_prefill_gemm()) {
        auto can_q6_f16 = [&](Tensor *w) {
            return w && w->type == GGML_TYPE_Q6_K && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                   ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] == x->ne[0] &&
                   (w->ne[0] % 256) == 0 && (w->ne[1] % 4) == 0 && w->ne[1] <= 16384;
        };
        const int first = d * (2 * hk + hv), second = d * hv;
        if (model.architecture.graph == BlockGraph::HyperConnection) {
            if (auto *merged = model.find(model.layer_name(i + s.first_layer, "attn_qkv_gate.weight"));
                can_q6_f16(merged) && merged->ne[1] == first + second) {
                auto *both = dense_q6_prefill_fp16(c, merged, x, /*f16_out=*/true);
                ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
                qkv = ggml_view_2d(c, both, first, n, both->nb[1], 0);
                gate = ggml_view_2d(c, both, second, n, both->nb[1], size_t(first) * sizeof(ggml_fp16_t));
            }
        }
        if (!qkv) {
            if (auto *qkv_w = model.find(model.layer_name(i + s.first_layer, "attn_qkv.weight"));
                can_q6_f16(qkv_w) && qkv_w->ne[1] == first) {
                qkv = dense_q6_prefill_fp16(c, qkv_w, x, /*f16_out=*/true);
                ggml_backend_sched_set_tensor_backend(sched, qkv, devices.fast());
            }
        }
    }
    if (!qkv && cuda_gdn_prefill && pass == Pass::Prefill && !model.architecture.dflash2() &&
        ggml_is_matrix(x) && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x) && n >= 32) {
        const int first = d * (2 * hk + hv), second = d * hv;
        auto try_i8 = [&](Tensor *w) {
            if (!w || !dense_int8_eligible(w) || w->ne[0] != x->ne[0]) return false;
            if (model.int8_repacked.count(w->data) > 0) return true;
            if (dense_int8_repack_inplace(w)) {
                model.int8_repacked.insert(w->data);
                return true;
            }
            return false;
        };
        auto get_qx = [&]() {
            auto &qx = int8_x[x];
            if (!qx) {
                qx = dense_int8_quantize(c, x);
                ggml_backend_sched_set_tensor_backend(sched, qx, devices.fast());
            }
            return qx;
        };
        if (model.architecture.graph == BlockGraph::HyperConnection) {
            if (auto *merged = model.find(model.layer_name(i + s.first_layer, "attn_qkv_gate.weight"));
                try_i8(merged) && merged->ne[1] == first + second) {
                auto *both = dense_int8_product(c, merged, get_qx(), true, /*f16_out=*/true);
                ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
                qkv = ggml_view_2d(c, both, first, n, both->nb[1], 0);
                gate = ggml_view_2d(c, both, second, n, both->nb[1], size_t(first) * sizeof(ggml_fp16_t));
            }
        }
        if (!qkv) {
            auto *qkv_w = model.find(model.layer_name(i + s.first_layer, "attn_qkv.weight"));
            auto *gate_w = model.find(model.layer_name(i + s.first_layer, "attn_gate.weight"));
            auto pq = qkv_w ? model.projections.find(qkv_w) : model.projections.end();
            auto pg = gate_w ? model.projections.find(gate_w) : model.projections.end();
            if (pq != model.projections.end() && pg != model.projections.end() &&
                pq->second.matrix == pg->second.matrix && pq->second.offset == 0 &&
                pg->second.offset == first && pq->second.matrix->ne[1] == first + second &&
                try_i8(pq->second.matrix)) {
                auto *both = dense_int8_product(c, pq->second.matrix, get_qx(), true, /*f16_out=*/true);
                ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
                qkv = ggml_view_2d(c, both, first, n, both->nb[1], 0);
                gate = ggml_view_2d(c, both, second, n, both->nb[1], size_t(first) * sizeof(ggml_fp16_t));
            } else {
                if (qkv_w && pq == model.projections.end() && try_i8(qkv_w) && qkv_w->ne[1] == first) {
                    qkv = dense_int8_product(c, qkv_w, get_qx(), true, /*f16_out=*/true);
                    ggml_backend_sched_set_tensor_backend(sched, qkv, devices.fast());
                }
                if (gate_w && pg == model.projections.end() && try_i8(gate_w) && gate_w->ne[1] == second) {
                    gate = dense_int8_product(c, gate_w, get_qx(), true, /*f16_out=*/true);
                    ggml_backend_sched_set_tensor_backend(sched, gate, devices.fast());
                }
            }
        }
    }
    // Fused Persistent GDN Decode Megakernel (#3): replaces qkvz + ba + conv1d + GDN + gate_norm_i8 + out_proj
    if (!qkv && (state.updates || model.gpu_moe || (split && target.canonical_q6)) &&
        pass == Pass::Verify && slots == n && devices.gpu && !model.architecture.dflash2() &&
        n >= 1 && n <= 8 && d == 128 && history == 3 && hv <= 64 && hk <= 32 && (hv % hk) == 0 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        (x->ne[0] % 512) == 0 && x->ne[0] <= 2560 && ((d * hv) % 1024) == 0 && ((2 * hk + 2 * hv) * 8) <= 1024 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32 &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32) {
        auto qx_it = int8_x.find(x);
        if (qx_it != int8_x.end() && qx_it->second && qx_it->second->op_params[6] == 1) {
            const int first = d * (2 * hk + hv), second = d * hv;
            Tensor *w_qkv = nullptr, *w_z = nullptr;
            if (model.architecture.graph == BlockGraph::HyperConnection) {
                if (auto *m = model.find(model.layer_name(i + s.first_layer, "attn_qkv_gate.weight"));
                    m && m->ne[0] == x->ne[0] && m->ne[1] == first + second)
                    w_qkv = m;
            }
            if (!w_qkv) {
                auto *qw = model.find(model.layer_name(i + s.first_layer, "attn_qkv.weight"));
                auto *gw = model.find(model.layer_name(i + s.first_layer, "attn_gate.weight"));
                auto pq = qw ? model.projections.find(qw) : model.projections.end();
                auto pg = gw ? model.projections.find(gw) : model.projections.end();
                if (pq != model.projections.end() && pg != model.projections.end() &&
                    pq->second.matrix == pg->second.matrix && pq->second.offset == 0 &&
                    pg->second.offset == first && pq->second.matrix->ne[1] == first + second) {
                    w_qkv = pq->second.matrix;
                } else if (qw && gw && qw->ne[0] == x->ne[0] && qw->ne[1] == first &&
                           gw->ne[0] == x->ne[0] && gw->ne[1] == second) {
                    w_qkv = qw;
                    w_z = gw;
                }
            }
            Tensor *w_beta = model.find(model.layer_name(i + s.first_layer, "ssm_beta_alpha.weight"));
            Tensor *w_alpha = nullptr;
            if (!w_beta) {
                auto *wa = model.find(model.layer_name(i + s.first_layer, "ssm_alpha.weight"));
                auto *wb = model.find(model.layer_name(i + s.first_layer, "ssm_beta.weight"));
                if (wa && wb) {
                    auto ita = model.projections.find(wa), itb = model.projections.find(wb);
                    if (ita != model.projections.end() && itb != model.projections.end() &&
                        ita->second.matrix == itb->second.matrix && itb->second.offset == 0 && ita->second.offset == hv) {
                        w_beta = ita->second.matrix;
                    } else if (wb->ne[0] == x->ne[0] && wb->ne[1] == hv &&
                               wa->ne[0] == x->ne[0] && wa->ne[1] == hv) {
                        w_beta = wb;
                        w_alpha = wa;
                    }
                }
            }
            Tensor *w_out = weight(i, "ssm_out.weight");
            auto ensure_i8 = [&](Tensor *w) {
                if (!w || !dense_int8_eligible(w)) return false;
                if (model.int8_repacked.count(w->data) > 0) return true;
                if (dense_int8_repack_inplace(w)) {
                    model.int8_repacked.insert(w->data);
                    return true;
                }
                return false;
            };
            const bool qkvz_ok = w_qkv && ensure_i8(w_qkv) && (!w_z || ensure_i8(w_z));
            const bool out_ok  = w_out && w_out->ne[0] == second && w_out->ne[1] == x->ne[0] && ensure_i8(w_out);
            bool ba_f32 = false;
            bool ba_ok = false;
            auto is_dev_f32 = [](Tensor *w) {
                return w && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
                       w->buffer && !ggml_backend_buffer_is_host(w->buffer);
            };
            if (w_beta && !w_alpha && w_beta->ne[0] == x->ne[0] && w_beta->ne[1] == 2 * hv) {
                if (ensure_i8(w_beta)) { ba_ok = true; ba_f32 = false; }
                else if (is_dev_f32(w_beta)) { ba_ok = true; ba_f32 = true; }
            } else if (w_beta && w_alpha && w_beta->ne[0] == x->ne[0] && w_beta->ne[1] == hv &&
                       w_alpha->ne[0] == x->ne[0] && w_alpha->ne[1] == hv) {
                if (ensure_i8(w_beta) && ensure_i8(w_alpha)) { ba_ok = true; ba_f32 = false; }
                else if (is_dev_f32(w_beta) && is_dev_f32(w_alpha)) { ba_ok = true; ba_f32 = true; }
            }
            if (qkvz_ok && out_ok && ba_ok) {
                auto *step_ctrl = (continuation && chunk_index) ? continuation
                    : (record_control ? record_control : mem.update_control);
                auto *res = gdn_mid_chain(
                    c, i, w_qkv, w_z, w_beta, w_alpha, ba_f32, w_out, x, qx_it->second,
                    kernel, state.conv, snapshot_index(),
                    weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), weight(i, "ssm_norm.weight"),
                    state.updates ? state.updates : state.recurrent,
                    state.updates ? step_ctrl : snapshot_index(),
                    active_rows, hk, hv, s.eps, s.hc > 1, state.updates ? mem.slots : 0, tree_rows);
                ggml_backend_sched_set_tensor_backend(sched, res, devices.fast());
                return res;
            }
        }
    }
    if (!qkv) qkv = project(i, "attn_qkv.weight", x, false);
    if (cuda_gdn_prefill) {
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
        auto *w_out = weight(i, "ssm_out.weight");
        bool out_i8_ok = !model.architecture.dflash2() && dense_int8_eligible(w_out);
        if (out_i8_ok && model.int8_repacked.count(w_out->data) == 0) {
            if (dense_int8_repack_inplace(w_out)) model.int8_repacked.insert(w_out->data);
            else out_i8_ok = false;
        }
        if (out_i8_ok) {
            auto *qx = gdn_prefill_finish_i8(c, prepared, initial, gate ? gate : project(i, "attn_gate.weight", x, false),
                weight(i, "ssm_norm.weight"), s.eps, true, &next_state, &next_history);
            ggml_backend_sched_set_tensor_backend(sched, qx, devices.fast());
            expand(ggml_cpy(c, next_state, ggml_view_1d(c, state.recurrent, d*d*hv, 0)));
            expand(ggml_cpy(c, next_history, ggml_view_1d(c, state.conv, history*channels, 0)));
            const bool f16_ssm = (pass == Pass::Prefill && n >= 32 && s.hc == 4 && (s.hidden == 2048 || s.hidden == 2560));
            auto *res = dense_int8_product(c, w_out, qx, n >= 16, f16_ssm);
            ggml_backend_sched_set_tensor_backend(sched, res, devices.fast());
            return res;
        }
        auto *out = gdn_prefill_finish(c, prepared, initial, gate ? gate : project(i, "attn_gate.weight", x, false),
            weight(i, "ssm_norm.weight"), s.eps, true, &next_state, &next_history);
        ggml_backend_sched_set_tensor_backend(sched, out->src[0], devices.fast());
        expand(ggml_cpy(c, next_state, ggml_view_1d(c, state.recurrent, d*d*hv, 0)));
        expand(ggml_cpy(c, next_history, ggml_view_1d(c, state.conv, history*channels, 0)));
        return project(i, "ssm_out.weight", out);
    }
#else
    qkv = project(i, "attn_qkv.weight", x, false);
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
    bool cuda_fused_conv_step = false;
    Tensor *cuda_conv_back = nullptr;
    if ((state.updates || model.gpu_moe || (split && target.canonical_q6)) &&
        pass == Pass::Verify && slots == n && devices.gpu && history == 3 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel)) {
        conv_normalized = d == 128;
        if (pass == Pass::Verify && n <= 8 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
            Tensor *wba = model.find(model.layer_name(i + s.first_layer, "ssm_beta_alpha.weight"));
            if (!wba) {
                auto *wa = model.find(model.layer_name(i + s.first_layer, "ssm_alpha.weight"));
                auto *wb = model.find(model.layer_name(i + s.first_layer, "ssm_beta.weight"));
                if (wa && wb) {
                    auto ita = model.projections.find(wa), itb = model.projections.find(wb);
                    if (ita != model.projections.end() && itb != model.projections.end() &&
                        ita->second.matrix == itb->second.matrix)
                        wba = ita->second.matrix;
                }
            }
            if (wba && !joint_outputs.contains({wba, x})) {
                const bool ba_i8 = (wba->ne[0] & 63) == 0 && (wba->ne[1] & 15) == 0 &&
                    size_t(n) * size_t(wba->ne[0]) <= 32768 &&
                    (model.int8_repacked.count(wba->data) > 0 ||
                     (dense_int8_eligible(wba) && dense_int8_repack_inplace(wba) && model.int8_repacked.insert(wba->data).second));
                const bool ba_f32 = !ba_i8 && wba->type == GGML_TYPE_F32 && ggml_is_contiguous(wba) &&
                    wba->buffer && !ggml_backend_buffer_is_host(wba->buffer) &&
                    (wba->ne[0] & 3) == 0 && wba->ne[1] <= 256;
                if (ba_i8 || ba_f32) {
                    auto *ba_hi = dense_int8_product_hi(c, wba, x, active_rows);
                    ggml_backend_sched_set_tensor_backend(sched, ba_hi, devices.fast());
                    expand(ba_hi);
                    joint_outputs[{wba, x}] = ba_hi;
                }
            }
        }
        auto *out_w_chk = weight(i, "ssm_out.weight");
        auto *norm_w_chk = weight(i, "ssm_norm.weight");
        const bool can_fuse_gdn = conv_normalized && !tree_rows && n >= 1 && n <= 8 &&
            !model.architecture.dflash2() && hv <= 64 &&
            weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32 &&
            norm_w_chk->type == GGML_TYPE_F32 && dense_int8_eligible(out_w_chk) &&
            qkv->type == GGML_TYPE_F32 && qkv->nb[0] == sizeof(float);
        if (can_fuse_gdn) {
            cuda_fused_conv_step = true;
            cuda_conv_back = snapshot_index();
        } else {
            mixed = gdn_conv4(c, qkv, kernel, state.conv, snapshot_index(), conv_normalized ? 2 * d * hk : 0, s.eps, tree_rows,
                              pass == Pass::Verify ? active_rows : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, mixed, devices.fast());
        }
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
    if (cuda_fused_conv_step) {
        auto *step_ctrl = (continuation && chunk_index) ? continuation
            : (record_control ? record_control : mem.update_control);
        auto *y = gdn_fused_conv_step128(
            c, qkv, kernel, state.conv, cuda_conv_back,
            project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
            weight(i, "ssm_dt.bias"), weight(i, "ssm_a"),
            state.updates ? state.updates : state.recurrent,
            state.updates ? step_ctrl : snapshot,
            active_rows, hk, s.eps, state.updates ? mem.slots : 0);
        ggml_backend_sched_set_tensor_backend(sched, y, devices.fast());
        attn = ggml_view_3d(c, y, d, hv, n, d * sizeof(float), d * hv * sizeof(float), 0);
    } else if (conv_normalized &&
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
        if (!model.architecture.dflash2() && hv <= 64 && dense_int8_eligible(w)) {
            bool ready = model.int8_repacked.count(w->data) > 0;
            if (!ready && dense_int8_repack_inplace(w)) {
                model.int8_repacked.insert(w->data);
                ready = true;
            }
            if (ready) {
                auto *qx = gdn_gate_norm_i8(c, attn, z, scale, s.eps, s.hc > 1, active_rows,
                    cuda_fused_conv_step ? qkv : nullptr,
                    cuda_fused_conv_step ? state.conv : nullptr,
                    cuda_fused_conv_step ? cuda_conv_back : nullptr,
                    cuda_fused_conv_step ? (2 * d * hk) : 0);
                ggml_backend_sched_set_tensor_backend(sched, qx, devices.fast());
                auto *projection = dense_int8_product(c, w, qx, /*prefill=*/false);
                ggml_backend_sched_set_tensor_backend(sched, projection, devices.fast());
                return projection;
            }
        }
        const bool pack = s.hc > 1 && w->type == GGML_TYPE_Q8_0 && !dense_int8_eligible(w) &&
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
