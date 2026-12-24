#include "plan.hpp"
#include "backend/cuda/moe/gpu_moe.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/moe/router.hpp"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>

namespace qwenedge::native {

Tensor *Plan::ffn(int i, Tensor *x, Tensor **shared, Tensor **shared_gate) {
    const bool q4_mtp = s.hc > 1 && (pass == Pass::MtpFirst || pass == Pass::MtpNext || pass == Pass::MtpSeed);
    auto pair = [&](const char *gate_name, const char *up_name) -> Tensor * {
        if (pass != Pass::Verify && pass != Pass::Prefill && pass != Pass::WarmPrefill &&
            pass != Pass::Propose && pass != Pass::ProposeScored && !q4_mtp)
            return nullptr;
        auto *gate = weight(i, gate_name), *up = weight(i, up_name);
        const auto g = model.projections.find(gate), u = model.projections.find(up);
        if (g == model.projections.end() || u == model.projections.end() ||
            g->second.matrix != u->second.matrix || g->second.offset != 0 || u->second.offset != gate->ne[1] ||
            up->ne[1] != gate->ne[1] || g->second.matrix->ne[1] != 2 * gate->ne[1]) return nullptr;
        return mm(g->second.matrix, x);
    };
    if (!s.used) {
        if (auto *joined = pair("ffn_gate.weight", "ffn_up.weight")) {
#ifdef QWENEDGE_HAS_CUDA
            auto *dw = weight(i, "ffn_down.weight");
            if (devices.gpu && model.architecture.dflash2() && joined->ne[1] <= 8 &&
                joined->ne[0] == 2 * dw->ne[0] && dense_draft_i4_eligible(dw)) {
                bool ready = model.draft_i4_repacked.count(dw->data) > 0;
                if (!ready && model.int8_repacked.count(dw->data) == 0 && dense_draft_i4_repack_inplace(dw)) {
                    model.draft_i4_repacked.insert(dw->data);
                    ready = true;
                }
                if (ready) {
                    Tensor *jc = ggml_is_contiguous(joined) ? joined : ggml_cont(c, joined);
                    auto *down = dense_draft_i4_product_f32(c, dw, jc, /*swiglu_in=*/true);
                    ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
                    return down;
                }
            }
            if (devices.gpu && joined->ne[1] <= 8 && joined->ne[0] == 2 * dw->ne[0] &&
                (dw->ne[0] & 63) == 0 && size_t(joined->ne[1]) * size_t(dw->ne[0]) <= 8192 &&
                dense_int8_eligible(dw)) {
                bool ready = model.int8_repacked.count(dw->data) > 0;
                if (!ready && dense_int8_repack_inplace(dw)) {
                    model.int8_repacked.insert(dw->data);
                    ready = true;
                }
                if (ready) {
                    Tensor *jc = ggml_is_contiguous(joined) ? joined : ggml_cont(c, joined);
                    auto *down = dense_int8_product_f32(c, dw, jc, /*swiglu_in=*/true);
                    ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
                    return down;
                }
            }
#endif
            return project(i, "ffn_down.weight", ggml_swiglu(c, joined));
        }
        auto *hidden =
            ggml_swiglu_split(c, project(i, "ffn_gate.weight", x), project(i, "ffn_up.weight", x));
        return project(i, "ffn_down.weight", hidden);
    }
    const auto &routed_names = *model.architecture.routed;
    Tensor *logits = nullptr;
    Tensor *expert = nullptr, *weights = nullptr;
    Tensor *expert_jobs = nullptr;
    Tensor *pre_shared_down = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (pass == Pass::Verify && devices.gpu && n <= 8 &&
        split && split->supports_shared_join(n) &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        auto *gw = weight(i, "ffn_gate_shexp.weight"), *uw = weight(i, "ffn_up_shexp.weight"), *dw = weight(i, "ffn_down_shexp.weight");
        const auto gi = model.projections.find(gw), ui = model.projections.find(uw);
        if (gi != model.projections.end() && ui != model.projections.end() &&
            gi->second.matrix == ui->second.matrix && gi->second.offset == 0 &&
            ui->second.offset == gw->ne[1] && uw->ne[1] == gw->ne[1] &&
            gi->second.matrix->ne[1] == 2 * gw->ne[1]) {
            auto *gu_w = gi->second.matrix;
            if (gu_w->ne[0] == x->ne[0] && gu_w->ne[1] == 2 * dw->ne[0] &&
                (gu_w->ne[0] & 63) == 0 && (dw->ne[0] & 63) == 0 &&
                size_t(n) * size_t(gu_w->ne[0]) <= 24576 && size_t(n) * size_t(gu_w->ne[1]) <= 8 * 4096 &&
                dense_int8_eligible(gu_w) && dense_int8_eligible(dw)) {
                bool r1 = model.int8_repacked.count(gu_w->data) > 0 || dense_int8_repack_inplace(gu_w);
                bool r2 = model.int8_repacked.count(dw->data) > 0 || dense_int8_repack_inplace(dw);
                if (r1 && r2) {
                    model.int8_repacked.insert(gu_w->data);
                    model.int8_repacked.insert(dw->data);
                    Tensor *qx_sh = nullptr;
                    if (auto it = int8_x.find(x); it != int8_x.end() && it->second && it->second->op_params[6] == 1)
                        qx_sh = it->second;
                    pre_shared_down = dense_int8_shared_ffn_hi(c, gu_w, dw, x, active_rows, qx_sh);
                    ggml_backend_sched_set_tensor_backend(sched, pre_shared_down, devices.fast());
                    expand(pre_shared_down);
                }
            }
        }
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (auto fit = fused_routes.find(x); fit != fused_routes.end()) {
        auto *rw_raw = weight(i, "ffn_gate_inp.weight");
        Tensor *full_logits = fit->second.logits;
        expert = fit->second.ids;
        weights = fit->second.weights;
        logits = ggml_view_2d(c, full_logits, rw_raw->ne[1], n, full_logits->nb[1], 0);
    } else if (((pass == Pass::Verify && (model.resident_backbone || split)) || (q4_mtp && n == 1)) && devices.gpu && n <= 8 &&
        ((s.experts == 256 && s.used == 8) || (s.experts == 512 && s.used == 10)) &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float)) {
        auto *rw_raw = weight(i, "ffn_gate_inp.weight");
        Tensor *rw_mat = rw_raw;
        int64_t rw_off = 0;
        if (auto pit = model.projections.find(rw_raw); pit != model.projections.end()) {
            rw_mat = pit->second.matrix;
            rw_off = pit->second.offset;
        }
        if (rw_off == 0 && !joint_outputs.contains({rw_mat, x})) {
            if (auto wit = model.router_words.find(rw_mat); wit != model.router_words.end() &&
                (wit->second->ne[0] % 512) == 0 && wit->second->ne[1] >= s.experts) {
                Tensor *full_logits = nullptr;
                auto *rnode = router_words_route(c, wit->second, x, s.experts, s.used, full_logits, expert, weights);
                ggml_backend_sched_set_tensor_backend(sched, rnode, devices.fast());
                joint_outputs[{rw_mat, x}] = full_logits;
                logits = ggml_view_2d(c, full_logits, rw_raw->ne[1], n, full_logits->nb[1], 0);
            }
        }
    }
#endif
    if (!logits) logits = project(i, "ffn_gate_inp.weight", x, false);
#ifdef QWENEDGE_HAS_METAL
    if ((pass == Pass::Verify || pass == Pass::Prefill || pass == Pass::WarmPrefill || q4_mtp) &&
        devices.gpu && s.experts == 256 && s.used == 8 && !active_rows) {
        if (auto *route = metal_route_top8(c, logits, expert, weights, expert_jobs))
            ggml_backend_sched_set_tensor_backend(sched, route, devices.fast());
    }
    if (!expert)
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (!expert)
    if (((pass == Pass::Verify && (model.resident_backbone || split)) ||
         pass == Pass::Prefill || pass == Pass::WarmPrefill || q4_mtp) &&
        devices.gpu && supports_fused_route(logits, s.used)) {
        auto *route = route256x8(c, logits, expert, weights);
        ggml_backend_sched_set_tensor_backend(sched, route, devices.fast());
    } else
#endif
    {
        auto *probabilities = ggml_soft_max(c, ggml_is_contiguous(logits) ? logits : ggml_cont(c, logits));
        expert = ggml_argsort_top_k(c, probabilities, s.used);
        weights = ggml_get_rows(c, ggml_reshape_3d(c, probabilities, 1, s.experts, n), expert);
        weights = ggml_reshape_2d(c, weights, s.used, n);
        weights = ggml_div(c, weights, ggml_clamp(c, ggml_sum_rows(c, weights), 6.103515625e-5f, INFINITY));
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && s.hc > 1 && !split) {
            auto *normalized = ggml_reshape_3d(c, weights, 1, s.used, n);
            expand(normalized);
            weights = ggml_reshape_2d(c, normalized, s.used, n);
        }
#endif
    }
    auto shared_expert = [&](bool keep_parts = false, bool f16_down = false) {
        Tensor *down = nullptr;
        Tensor *joined = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        auto *dw = weight(i, "ffn_down_shexp.weight");
        if (pass == Pass::Prefill && n >= 32 && devices.gpu && !mem.host_buffer &&
            !model.architecture.dflash2() && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
            ggml_is_matrix(x) && dense_int8_eligible(dw)) {
            auto *gw = weight(i, "ffn_gate_shexp.weight"), *uw = weight(i, "ffn_up_shexp.weight");
            const auto gi = model.projections.find(gw), ui = model.projections.find(uw);
            if (gi != model.projections.end() && ui != model.projections.end() &&
                gi->second.matrix == ui->second.matrix && gi->second.offset == 0 &&
                ui->second.offset == gw->ne[1] && uw->ne[1] == gw->ne[1] &&
                gi->second.matrix->ne[1] == 2 * gw->ne[1] && gw->ne[1] == dw->ne[0] &&
                (dw->ne[0] % 8) == 0 && dense_int8_eligible(gi->second.matrix)) {
                auto *gu_w = gi->second.matrix;
                bool r1 = model.int8_repacked.count(gu_w->data) > 0 || dense_int8_repack_inplace(gu_w);
                bool r2 = model.int8_repacked.count(dw->data) > 0 || dense_int8_repack_inplace(dw);
                if (r1 && r2) {
                    model.int8_repacked.insert(gu_w->data);
                    model.int8_repacked.insert(dw->data);
                    Tensor *xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
                    auto &qx = int8_x[xc];
                    if (!qx) {
                        qx = dense_int8_quantize(c, xc);
                        ggml_backend_sched_set_tensor_backend(sched, qx, devices.fast());
                    }
                    joined = dense_int8_product(c, gu_w, qx, true, /*f16_out=*/true);
                    ggml_backend_sched_set_tensor_backend(sched, joined, devices.fast());
                    auto *qmid = dense_int8_swiglu_quantize(c, joined);
                    ggml_backend_sched_set_tensor_backend(sched, qmid, devices.fast());
                    down = dense_int8_product(c, dw, qmid, true, f16_down);
                    ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
                }
            }
        }
        if (!down) joined = pair("ffn_gate_shexp.weight", "ffn_up_shexp.weight");
        if (!down && joined && devices.gpu && n <= 8 && joined->ne[0] == 2 * dw->ne[0] &&
            (dw->ne[0] & 63) == 0 && dense_int8_eligible(dw)) {
            bool ready = model.int8_repacked.count(dw->data) > 0;
            if (!ready && dense_int8_repack_inplace(dw)) {
                model.int8_repacked.insert(dw->data);
                ready = true;
            }
            if (ready) {
                Tensor *jc = ggml_is_contiguous(joined) ? joined : ggml_cont(c, joined);
                auto *qmid = dense_int8_swiglu_quantize(c, jc);
                ggml_backend_sched_set_tensor_backend(sched, qmid, devices.fast());
                down = dense_int8_product(c, dw, qmid, /*prefill=*/false);
                ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
            }
        }
        const bool q4_shared = s.hc > 1 && (pass == Pass::Verify || q4_mtp) &&
            dw->type == GGML_TYPE_Q8_0 && !dense_int8_eligible(dw) && dw->buffer && !ggml_backend_buffer_is_host(dw->buffer) &&
            ggml_is_contiguous(dw) && ggml_is_matrix(dw) && dw->ne[0] % 32 == 0;
        if (!down && joined && devices.gpu && n <= 8 && joined->ne[0] == 2 * dw->ne[0] &&
            (q4_shared || (!split && model.gpu_moe && supports_round_q8_product(dw)))) {
            auto *q = round_swiglu_q8(c, joined);
            ggml_backend_sched_set_tensor_backend(sched, q, devices.fast());
            const bool small_q8 = s.hc > 1 && dw->type == GGML_TYPE_Q8_0 && n >= 2 && n <= 8 &&
                size_t(n) * size_t(dw->ne[0] / 32) * 36 <= 49152 && dw->ne[1] <= 16384;
            down = small_q8 ? dense_q8_rows(c, dw, q) :
                   target.canonical_q6 && n == 8 && dense_q6_weight(dw)
                       ? dense_standard(c, dw, q, active_rows) : round_q8_product(c, dw, q);
            ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
        }
#endif
#ifndef QWENEDGE_HAS_CUDA
        joined = pair("ffn_gate_shexp.weight", "ffn_up_shexp.weight");
#endif
        if (!down) {
            auto *mid = joined ? ggml_swiglu(c, joined)
                               : ggml_swiglu_split(c, project(i, "ffn_gate_shexp.weight", x), project(i, "ffn_up_shexp.weight", x));
            down = project(i, "ffn_down_shexp.weight", mid);
        }
        auto *scalar = project(i, "ffn_gate_inp_shexp.weight", x, false);
        if (keep_parts) {
            *shared = down;
            *shared_gate = scalar;
            return static_cast<Tensor *>(nullptr);
        }
        // The gate is a column view of the fused router projection. GPU unary kernels need a
        // contiguous source; a strided one would put SIGMOID on the CPU and split the graph per layer.
        if (devices.gpu && !ggml_is_contiguous(scalar))
            scalar = ggml_cont(c, scalar);
        return ggml_mul(c, down, ggml_sigmoid(c, scalar));
    };
    // During preparation, exercise only the shared GPU expert when the routed
    // weights live on the host. Residency and CPU expert workers belong to the real session.
    if (pass == Pass::WarmPrefill && ggml_backend_buffer_is_host(weight(i, routed_names.gate)->buffer))
        return shared_expert();
    if (split) {
        Tensor *predicted = nullptr, *staged = nullptr;
        const int future = i + 1;
        if (pass == Pass::Verify && future < s.layers && split->predicts(future)) {
            staged = split->stage(c, i, x, expert, weights, active_rows);
            if (staged) {
                ggml_backend_sched_set_tensor_backend(sched, staged, devices.fast());
                expand(staged);
            }
#ifdef QWENEDGE_HAS_METAL
            // HyperConnection models use HC-aligned pre-attention prefetch instead of unaligned adjacent-layer routing.
            if (s.hc <= 1)
#endif
            {
                auto *prediction = project(future, "ffn_gate_inp.weight", x, !split->ranks_predictions(n));
                predicted = split->ranks_predictions(n) ? prediction : ggml_argsort_top_k(c, prediction, s.used);
            }
        }
        Tensor *shared_x_q8 = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        if (auto it = routed_q8.find(x); it != routed_q8.end()) {
            shared_x_q8 = it->second;
        } else if (s.hc > 1 && pass == Pass::Verify && devices.gpu && n <= 4 && ggml_is_contiguous(x) && weight(i, routed_names.gate)->type != GGML_TYPE_I8) {
            auto &q = ggml_q8[x];
            if (!q) {
                q = round_quantize(c, x);
                ggml_backend_sched_set_tensor_backend(sched, q, devices.fast());
            }
            shared_x_q8 = q;
        }
#endif
        auto *routed = split->begin_predicted_active(c, i, x, expert, weights, predicted, staged, shared_x_q8,
                                                     pass == Pass::Verify ? active_rows : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, routed, devices.fast());
        expand(routed);
#ifdef QWENEDGE_HAS_METAL
        if (pending_hide_pa) {
            expand(pending_hide_pa);
            pending_hide_pa = nullptr;
        }
        if (pending_hide_kv) {
            expand(pending_hide_kv);
            pending_hide_kv = nullptr;
        }
#endif
        if (shared && shared_gate && split->supports_direct_routed(i, n)) {
            shared_expert(true);
            if (auto *direct = split->direct_routed(c, sched, devices.fast(), graph, routed, weights, *shared, *shared_gate, prefill_scratch))
                return direct;
        }
#ifdef QWENEDGE_HAS_CUDA
        if (shared && shared_gate && devices.gpu && split->fully_resident() && ((pass == Pass::Prefill && n >= 32) || (n <= 8 && pass == Pass::Verify)) && split->supports_shared_join(n)) {
            if (pre_shared_down) {
                *shared = pre_shared_down;
                *shared_gate = project(i, "ffn_gate_inp_shexp.weight", x, false);
                return routed;
            }
            shared_expert(true, pass == Pass::Prefill && n >= 32 && hc_prefill_f16_supported(s.hc, s.hidden));
            return routed;
        }
#endif
        Tensor *output = nullptr;
        if (split->supports_shared_join(n)) {
            Tensor *s_down = nullptr, *s_gate = nullptr;
            if (pre_shared_down) {
                s_down = pre_shared_down;
                s_gate = project(i, "ffn_gate_inp_shexp.weight", x, false);
            } else {
                shared = &s_down;
                shared_gate = &s_gate;
                shared_expert(true);
            }
            output = split->finish_gated(c, routed, s_down, s_gate, shared_x_q8, &prefill_scratch);
        } else {
            output = split->finish_gated(c, routed, shared_expert(), nullptr, shared_x_q8, &prefill_scratch);
        }
#ifdef QWENEDGE_HAS_METAL
        if (output->src[0] && qwenedge_metal_handles(output->src[0]))
            ggml_backend_sched_set_tensor_backend(sched, output->src[0], devices.fast());
#endif
        ggml_backend_sched_set_tensor_backend(sched, output, devices.fast());
        return output;
    }
    if (model.gpu_moe && pass == Pass::Verify) {
        auto q = ggml_q8.find(x);
        if (auto *routed = model.gpu_moe->routed(c, sched, devices.fast(), i, x, expert, weights, active_rows,
                                                 q == ggml_q8.end() ? nullptr : q->second)) {
            if (shared) {
                shared_expert(true);
                return routed;
            }
            return ggml_add(c, routed, shared_expert());
        }
    }
    auto *gate_w = weight(i, routed_names.gate);
    auto *up_w = weight(i, routed_names.up);
    auto *down_w = weight(i, routed_names.down);
#ifdef QWENEDGE_HAS_CUDA
    Tensor *raw_expert = expert;
    if (q4_mtp && model.mtp_cache) {
        expert = model.mtp_cache->gather(c, expert, gate_w, up_w, down_w);
        ggml_backend_sched_set_tensor_backend(sched, expert, devices.fast());
    }
#endif
    auto gpu_quant = [](Tensor *w) {
        return ggml_is_quantized(w->type) && w->buffer && !ggml_backend_buffer_is_host(w->buffer);
    };
#ifdef QWENEDGE_HAS_CUDA
    if (q4_mtp && devices.gpu && n == 1 && s.used == 8 &&
        gate_w->type == GGML_TYPE_Q4_K && up_w->type == GGML_TYPE_Q4_K && down_w->type == GGML_TYPE_Q4_K &&
        gate_w->ne[0] == 2048 && gate_w->ne[1] == 512 && ggml_are_same_shape(gate_w, up_w) &&
        down_w->ne[0] == 512 && down_w->ne[1] == 2048 && down_w->ne[2] == gate_w->ne[2] &&
        gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w) && ggml_is_contiguous(gate_w) &&
        ggml_is_contiguous(up_w) && ggml_is_contiguous(down_w)) {
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c, x);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        }
        auto *out = draft_q4_experts(c, gate_w, up_w, down_w, packed, expert, weights, shared_expert());
        for (auto *node : {out->src[0], out}) ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return out;
    }
    if (q4_mtp && devices.gpu && n == 1 && s.used > 0 && s.used <= 16 &&
        gate_w->type == GGML_TYPE_I8 && up_w->type == GGML_TYPE_I8 && down_w->type == GGML_TYPE_I8 &&
        gate_w->buffer && !ggml_backend_buffer_is_host(gate_w->buffer) &&
        up_w->buffer && !ggml_backend_buffer_is_host(up_w->buffer) &&
        down_w->buffer && !ggml_backend_buffer_is_host(down_w->buffer) &&
        ggml_is_contiguous(gate_w) && ggml_is_contiguous(up_w) && ggml_is_contiguous(down_w)) {
        auto *g_sc2 = model.find(model.layer_name(i + s.first_layer, "ffn_gate_exps.scale2"));
        auto *u_sc2 = model.find(model.layer_name(i + s.first_layer, "ffn_up_exps.scale2"));
        auto *d_sc2 = model.find(model.layer_name(i + s.first_layer, "ffn_down_exps.scale2"));
        if (g_sc2 && u_sc2 && d_sc2 && g_sc2->buffer && !ggml_backend_buffer_is_host(g_sc2->buffer)) {
            Tensor *xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
            if (xc != x) ggml_backend_sched_set_tensor_backend(sched, xc, devices.fast());
            auto *sh = shared_expert();
            if (!ggml_is_contiguous(sh)) {
                sh = ggml_cont(c, sh);
                ggml_backend_sched_set_tensor_backend(sched, sh, devices.fast());
            }
            auto *out = draft_nvfp4_experts(c, gate_w, up_w, down_w, g_sc2, u_sc2, d_sc2,
                                            xc, raw_expert, expert, weights, sh);
            for (auto *node : {out->src[0], out}) ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            return out;
        }
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (pass == Pass::Verify || s.hc > 1) && gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w)) {
        if ((pass == Pass::Prefill || pass == Pass::WarmPrefill) && n >= 256 && !active_rows && !(shared && shared_gate)) {
            Tensor *s_down = nullptr, *s_gate = nullptr;
            shared = &s_down;
            shared_gate = &s_gate;
            shared_expert(true);
            if (!ggml_is_contiguous(s_down))
                s_down = ggml_cont(c, s_down);
            if (auto *mpp_moe = metal_moe_prefill(c, prefill_scratch, x, expert, weights,
                                                  gate_w, up_w, down_w, s_down, s_gate)) {
                ggml_backend_sched_set_tensor_backend(sched, mpp_moe->src[0], devices.fast());
                ggml_backend_sched_set_tensor_backend(sched, mpp_moe, devices.fast());
                return mpp_moe;
            }
            shared = nullptr;
            shared_gate = nullptr;
        }
        if (active_rows)
            expert = metal_live_ids(c, expert, active_rows);
        auto *mid = (pass == Pass::Verify || q4_mtp)
                        ? metal_gate_up(c, gate_w, up_w, x, expert, active_rows, expert_jobs)
                        : nullptr;
        if (mid)
            ggml_backend_sched_set_tensor_backend(sched, mid, devices.fast());
        if (!mid) {
            auto *in = ggml_reshape_3d(c, x, s.hidden, 1, n);
            mid = ggml_swiglu_split(c, ggml_mul_mat_id(c, gate_w, in, expert),
                                    ggml_mul_mat_id(c, up_w, in, expert));
        }
        auto *down = !active_rows ? metal_down_exps(c, down_w, mid, expert_jobs ? expert_jobs : expert,
                                                    expert_jobs != nullptr)
                                  : nullptr;
        if (down)
            ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
        if (!down)
            down = ggml_mul_mat_id(c, down_w, mid, expert);
        if (shared && shared_gate && !active_rows) {
            shared_expert(true);
            return metal_expert_sum(c, down, weights, *shared, nullptr);
        }
        auto *result = metal_expert_sum(c, down, weights, shared_expert(), active_rows);
        ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
        return result;
    }
#endif
    const bool single_column = pass == Pass::Verify && n > 1 && devices.gpu &&
                               gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w);
    auto *in = x;
    if (single_column) {
        // Present one column with n * used expert jobs. Job slot*n + token
        // reads input column job % n and uses the single-token dot reduction.
        expert = ggml_cont_1d(c, ggml_transpose(c, expert), s.used * n);
    } else {
        in = ggml_reshape_3d(c, x, s.hidden, 1, n);
    }
    auto *gate = ggml_mul_mat_id(c, gate_w, in, expert);
    auto *up = ggml_mul_mat_id(c, up_w, in, expert);
    auto *mid = ggml_swiglu_split(c, gate, up);
    auto *down = ggml_mul_mat_id(c, down_w, mid, expert);
    if (single_column) {
        // Restore contiguous [hidden, slot, token] before weighting and summing.
        auto *jobs = ggml_reshape_3d(c, down, s.hidden, n, s.used);
        down = ggml_cont(c, ggml_permute(c, jobs, 0, 2, 1, 3));
    }
    auto *weighted = ggml_mul(c, down, ggml_reshape_3d(c, weights, 1, s.used, n));
    auto slot = [&](int j) {
        return ggml_view_2d(c, weighted, s.hidden, n, weighted->nb[2], j * weighted->nb[1]);
    };
    auto *routed = slot(0);
    for (int j = 1; j < s.used; ++j)
        routed = ggml_add(c, routed, slot(j));
    return ggml_add(c, routed, shared_expert());
}

} // namespace qwenedge::native
