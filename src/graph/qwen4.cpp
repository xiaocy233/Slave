#include "runtime/performance_policy.hpp"
#include "plan.hpp"
#include "runtime/prefill_schedule.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/operators.hpp"
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#ifdef QWENEDGE_HAS_CUDA
#include "ggml-cuda.h"
#include "backend/cuda/dispatch.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "backend/cuda/prefill_ops.hpp"
#include "backend/cuda/linear/dense.hpp"
#endif

namespace qwenedge::native {

Tensor *Plan::qwen4_pick(Tensor *x) {
    auto *w = target.output_weight();
#ifdef QWENEDGE_HAS_CUDA
    if (mem.sample_target) q80p_ensure_unpacked(w);
    auto *subset = source && s.first_layer ? source->proposal_tiles : nullptr;
    if (s.first_layer && mem.sampler && mem.sampler->rejection) {
        Tensor *scores = nullptr;
        if (subset) {
            Tensor *inp = (w->type == GGML_TYPE_BF16) ? (ggml_is_contiguous(x) ? x : ggml_cont(c, x)) : round_quantize(c, x);
            scores = vocabulary_subset(c, w, inp, subset, target.mtp_tile_width);
            if (inp != x) ggml_backend_sched_set_tensor_backend(sched, inp, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, scores, devices.fast());
        } else scores = mm(w, x);
        auto *pick = cuda_sample_mtp(c, scores, sampling_input(), mem.sampler->probabilities,
                                    subset, target.mtp_tile_width);
        ggml_backend_sched_set_tensor_backend(sched, pick, devices.fast());
        return pick;
    }
    const bool collect = mem.proposal_tiles && (pass == Pass::Prefill || pass == Pass::Verify);
    const bool compact_peaks = collect && compact_vocab_policy(int(x->ne[1]), int(w->ne[1])) &&
                               target.mtp_tile_width % vocabulary_group_rows == 0 && w->ne[1] % target.mtp_tile_width == 0;
    const bool q8_head = w->type == GGML_TYPE_Q8_0 && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                         ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % 32 == 0;
    const bool bf16_head = w->type == GGML_TYPE_BF16 && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                           ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % 8 == 0;
    if (!mem.sample_target && !subset && (!collect || compact_peaks) && devices.gpu && x->ne[1] <= 8 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) &&
        ((target.canonical_q6 && x->ne[0] == 2048 && dense_q6_weight(w)) || q8_head || bf16_head)) {
        Tensor *inp = bf16_head ? (ggml_is_contiguous(x) ? x : ggml_cont(c, x)) : round_quantize(c, x);
        auto *picked = vocabulary_argmax(c, w, inp, pass == Pass::Verify ? active_rows : nullptr);
        if (inp != x) ggml_backend_sched_set_tensor_backend(sched, inp, devices.fast());
        for (auto *node : {picked->src[0], picked})
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        if (compact_peaks) select_proposal_tiles(picked->src[0], target.mtp_tile_width / vocabulary_group_rows);
        return picked;
    }
    if (subset) {
        Tensor *inp = (w->type == GGML_TYPE_BF16) ? (ggml_is_contiguous(x) ? x : ggml_cont(c, x)) : round_quantize(c, x);
        auto *scores = vocabulary_subset(c, w, inp, subset, target.mtp_tile_width);
        auto *local = ggml_argmax(c, scores);
        auto *global = vocabulary_token(c, local, subset, target.mtp_tile_width);
        if (inp != x) ggml_backend_sched_set_tensor_backend(sched, inp, devices.fast());
        for (auto *node : {scores, local, global})
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return global;
    }
    if (collect) {
        auto *logits = mm(w, x);
        select_proposal_tiles(logits);
        return mem.sample_target ? logits : ggml_argmax(c, logits);
    }
#endif
    auto *logits = mm(w, x);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (target.dense_plane_weights.contains(w) ||
        (w->buffer && !ggml_backend_buffer_is_host(w->buffer)))) {
        Tensor *ids = nullptr, *unused = nullptr;
        auto *result = draft_top(c, logits, false, ids, unused);
        auto *partial = result->src[0];
        ggml_backend_sched_set_tensor_backend(sched, partial, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
        if (mem.proposal_tiles && (pass == Pass::Verify || pass == Pass::Prefill)) {
            const int num_tiles = int((logits->ne[0] + 255) / 256);
            if (auto *sel = metal_select_tiles(c, partial, mem.proposal_tile_ema,
                                               num_tiles, int(logits->ne[1]),
                                               int(mem.proposal_tiles->ne[0]), pass == Pass::Prefill)) {
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
                expand(ggml_cpy(c, sel, mem.proposal_tiles));
            }
        }
        return mem.sample_target ? logits : ids;
    }
#endif
    return mem.sample_target ? logits : ggml_argmax(c, logits);
}

Tensor *Plan::mix(Tensor *&x, int i, std::string name, Tensor **inject, Tensor *pre_normalized) {
    const int rows = int(x->ne[2]);
    auto w = [&](const char *part) {
        auto key = name + "_" + part + ".weight";
        return i < 0 ? model.get(key) : weight(i, key.c_str());
    };
    auto *gamma = ggml_reshape_2d(c, w("norm"), s.hidden, s.hc);
    auto *merged = i >= 0 ? model.find(model.layer_name(i + s.first_layer, (name + "_down_inject.weight").c_str())) : nullptr;
    Tensor *normalized = pre_normalized, *packed = nullptr, *lo = nullptr, *injection = nullptr;
#ifdef QWENEDGE_HAS_METAL
    Tensor *half_normalized = nullptr;
    if (!normalized && devices.gpu && !mem.host_buffer && inject && s.hidden == 2048 && s.hc == 4 &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma) &&
        x->op == GGML_OP_CUSTOM && x->op_params[6] == SM_HC_COMBINE &&
        ggml_is_contiguous(x->src[0]) && x->src[1]->nb[0] == sizeof(float) && x->src[2]->nb[0] == sizeof(float)) {
        auto *up_weight = w("up");
        const bool compact = sm_device_has_mpp() && rows >= 256 &&
            (pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
            up_weight->ne[0] == 256 && up_weight->ne[1] == 8192 && up_weight->type == GGML_TYPE_Q8_0 &&
            ((up_weight->buffer && !ggml_backend_buffer_is_host(up_weight->buffer)) || target.dense_plane_weights.contains(up_weight)) && ggml_is_contiguous(up_weight);
        auto *cn = metal_hc_combine_norm(c, x->src[0], x->src[1], x->src[2], gamma, s.eps, x, normalized,
                                        &half_normalized, compact);
        ggml_backend_sched_set_tensor_backend(sched, cn, devices.fast());
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    Tensor *packed_low = nullptr, *packed_i8 = nullptr, *hc_inv_rms = nullptr;
    const bool prefill = rows >= 32 &&
        (pass == Pass::Prefill || pass == Pass::WarmPrefill || pass == Pass::MtpSeed);
    if (!normalized && prefill && devices.gpu && !mem.host_buffer &&
        (s.hidden == 2048 || s.hidden == 2560) && s.hc == 4 &&
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x) &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma)) {
        const bool has_pending = pending_hc_post.residual == x;
        Tensor *post_br = nullptr, *post_gt = nullptr, *post_sh = nullptr, *post_sh_gt = nullptr;
        if (has_pending) {
            post_br = pending_hc_post.branch;
            post_gt = pending_hc_post.gate;
            post_sh = pending_hc_post.shared;
            post_sh_gt = pending_hc_post.shared_gate;
            pending_hc_post = {};
        }
        const bool f16_in = x->type == GGML_TYPE_F16;
        const bool legacy_post = !has_pending && !f16_in && inject && x->op == GGML_OP_DSV4_HC_POST && !x->src[3] &&
            ggml_is_contiguous(x->src[1]) && x->src[0]->nb[0] == sizeof(float) && x->src[2]->nb[0] == sizeof(float);
        const bool post = has_pending || legacy_post;
        const bool f16_comb = (pass == Pass::Prefill && rows >= 32 && i >= 0);
        const bool write_comb = post || (f16_in && !f16_comb);
        auto *up_chk = w("up");
        auto *down_chk = merged ? nullptr : (i >= 0 ? w("down") : nullptr);
        auto *inj_chk = (down_chk && inject) ? w("inject") : nullptr;
        const bool merged_fp16_ok = merged && (merged->type == GGML_TYPE_Q8_0 || merged->type == GGML_TYPE_BF16) &&
            merged->buffer && !ggml_backend_buffer_is_host(merged->buffer) && ggml_is_contiguous(merged) &&
            (merged->ne[1] % 4) == 0;
        const bool down_is_i8 = !merged && down_chk && model.int8_repacked.count(down_chk->data) > 0;
        const bool split_fp16_ok = !merged && down_chk && !down_is_i8 &&
            (down_chk->type == GGML_TYPE_Q8_0 || down_chk->type == GGML_TYPE_BF16) &&
            down_chk->buffer && !ggml_backend_buffer_is_host(down_chk->buffer) && ggml_is_contiguous(down_chk) &&
            (!inj_chk ? (down_chk->ne[1] % 4) == 0
                      : (inj_chk->type == GGML_TYPE_F32 && inj_chk->buffer &&
                         !ggml_backend_buffer_is_host(inj_chk->buffer) && ggml_is_contiguous(inj_chk) &&
                         inj_chk->ne[0] == down_chk->ne[0] && inj_chk->ne[1] == s.hc &&
                         ((down_chk->ne[1] + inj_chk->ne[1]) % 4) == 0));
        const bool use_f16_norm = pass == Pass::Prefill && rows >= 256 && (merged_fp16_ok || split_fp16_ok) &&
            (up_chk->type == GGML_TYPE_Q8_0 || up_chk->type == GGML_TYPE_BF16) &&
            up_chk->buffer && !ggml_backend_buffer_is_host(up_chk->buffer) && ggml_is_contiguous(up_chk) &&
            supports_fp16_prefill_gemm();
        const bool pf_merged_i8 = (merged && model.int8_repacked.count(merged->data) > 0) || down_is_i8;
        const bool up_is_i8 = up_chk && model.int8_repacked.count(up_chk->data) > 0;
        const bool split_inj_ok = down_is_i8 &&
            (!inject || (inj_chk && inj_chk->type == GGML_TYPE_F32 && inj_chk->buffer &&
                         !ggml_backend_buffer_is_host(inj_chk->buffer) && ggml_is_contiguous(inj_chk) &&
                         inj_chk->ne[0] == s.hidden * 4 && inj_chk->ne[1] == s.hc));
        const bool lean_hc_i8 = ((merged && model.int8_repacked.count(merged->data) > 0) || split_inj_ok) &&
            pass == Pass::Prefill && rows >= 32 && s.hc == 4 &&
            (s.hidden == 2048 || s.hidden == 2560) && up_chk->ne[1] == s.hidden * 4 &&
            (up_chk->ne[0] == 256 || up_chk->ne[0] == 320);
        if (pf_merged_i8) {
            auto *node = hc_prefill_norm_int8(c, x, gamma, s.eps, normalized, packed_i8,
                                              write_comb ? &x : nullptr, use_f16_norm,
                                              post_br, post_gt, f16_comb,
                                              lean_hc_i8 ? &hc_inv_rms : nullptr,
                                              post_sh, post_sh_gt, nullptr,
                                              (lean_hc_i8 && !merged && inject) ? inj_chk : nullptr,
                                              (lean_hc_i8 && !merged && inject) ? &injection : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        } else if (post_sh == nullptr && (!post_br || post_br->type == GGML_TYPE_F32)) {
            auto *node = hc_prefill_norm(c, x, gamma, s.eps, normalized,
                                         write_comb ? &x : nullptr, use_f16_norm,
                                         post_br, post_gt, f16_comb);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        }
    }
    if (!normalized && x->type == GGML_TYPE_F16 && devices.gpu) {
        if (pending_hc_post.residual == x) x = flush_hc_post(x, GGML_TYPE_F32);
        else {
            x = cuda_cast_vec4(c, x, GGML_TYPE_F32);
            ggml_backend_sched_set_tensor_backend(sched, x, devices.fast());
        }
    }
    auto *down_q8 = merged ? merged : (i >= 0 ? w("down") : nullptr);
    const bool merged_i8 = merged && devices.gpu && model.int8_repacked.count(merged->data) > 0;
    const bool split_down_i8 = !merged && down_q8 && devices.gpu && model.int8_repacked.count(down_q8->data) > 0;
    const bool merged_bf16 = merged && devices.gpu && merged->type == GGML_TYPE_BF16 &&
                             merged->buffer && !ggml_backend_buffer_is_host(merged->buffer);
    if (!normalized && devices.gpu && rows <= 8 && (s.hidden == 2048 || s.hidden == 2560) &&
        (merged_i8 || split_down_i8 || merged_bf16) && gamma->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        const bool has_pending = pending_hc_post.residual == x;
        Tensor *post_br = nullptr, *post_gt = nullptr, *post_sh = nullptr, *post_sh_gt = nullptr;
        if (has_pending) {
            post_br = pending_hc_post.branch;
            post_gt = pending_hc_post.gate;
            post_sh = pending_hc_post.shared;
            post_sh_gt = pending_hc_post.shared_gate;
            pending_hc_post = {};
        }
        const bool legacy_post = !has_pending && inject && x->op == GGML_OP_DSV4_HC_POST &&
                          !x->src[3] && ggml_is_contiguous(x->src[0]) && ggml_is_contiguous(x->src[1]) &&
                          ggml_is_contiguous(x->src[2]);
        const bool post = has_pending || legacy_post;
        Tensor *up_chk_dec = w("up");
        const bool up_dec_i8 = up_chk_dec && model.int8_repacked.count(up_chk_dec->data) > 0 &&
            hc_decode_fused_supported(s.hidden, up_chk_dec);
        Tensor *inj_dec = (!merged_i8 && split_down_i8 && inject) ? w("inject") : nullptr;
        const bool split_dec_ok = split_down_i8 &&
            (!inject || (inj_dec && inj_dec->type == GGML_TYPE_F32 && inj_dec->buffer &&
                         !ggml_backend_buffer_is_host(inj_dec->buffer) && ggml_is_contiguous(inj_dec) &&
                         inj_dec->ne[0] == s.hidden * 4 && inj_dec->ne[1] == s.hc));
        if ((merged_i8 || split_dec_ok) && up_dec_i8 && s.hc == 4 && (!post || has_pending || legacy_post)) {
            Tensor *in_x = legacy_post ? x->src[1] : x;
            Tensor *br_u = legacy_post ? x->src[0] : post_br;
            Tensor *gt_u = legacy_post ? x->src[2] : post_gt;
            void *wait_ev = nullptr;
            if (has_pending && post_sh != nullptr) {
                if (std::strcmp(post_sh->name, "dense_int8_shared_ffn_hi") == 0)
                    wait_ev = dense_int8_shared_hi_done_event();
                else if (split)
                    wait_ev = split->resident_done_event();
            }
            Tensor *mixed_q8 = nullptr;
            const bool want_q8 = (i >= 0 && (name == "hc_attn" || name == "hc_ffn"));
            Tensor *rt_words_t = nullptr, *rt_mat_t = nullptr;
            Tensor *rt_logits = nullptr, *rt_ids = nullptr, *rt_weights = nullptr;
            if (i >= 0 && name == "hc_ffn" && pass == Pass::Verify && (model.resident_backbone || split) &&
                rows <= 8 && s.used > 0 &&
                hc_decode_fused_router_supported(s.hidden, s.experts, s.used)) {
                auto *rw_raw = weight(i, "ffn_gate_inp.weight");
                Tensor *rw_mat = rw_raw;
                int64_t rw_off = 0;
                if (auto pit = model.projections.find(rw_raw); pit != model.projections.end()) {
                    rw_mat = pit->second.matrix;
                    rw_off = pit->second.offset;
                }
                if (rw_off == 0) {
                    if (auto wit = model.router_words.find(rw_mat); wit != model.router_words.end() &&
                        wit->second->ne[0] == s.hidden && wit->second->ne[1] >= s.experts) {
                        rt_words_t = wit->second;
                        rt_mat_t = rw_mat;
                    }
                }
            }
            Tensor *mixed_out = hc_decode_fused_halfstream_i8(
                c, in_x, gamma, merged_i8 ? merged : down_q8, up_chk_dec, s.eps,
                x, inject ? &injection : nullptr,
                br_u, gt_u, post_sh, post_sh_gt, active_rows, wait_ev,
                merged_i8 ? nullptr : inj_dec, want_q8 ? &mixed_q8 : nullptr,
                rt_words_t, rt_words_t ? s.experts : 0, rt_words_t ? s.used : 0,
                rt_words_t ? &rt_logits : nullptr, rt_words_t ? &rt_ids : nullptr, rt_words_t ? &rt_weights : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, mixed_out->view_src, devices.fast());
            if (mixed_q8) int8_x[mixed_out] = mixed_q8;
            if (rt_words_t && rt_logits && rt_ids && rt_weights) {
                joint_outputs[{rt_mat_t, mixed_out}] = rt_logits;
                fused_routes[mixed_out] = {rt_logits, rt_ids, rt_weights};
            }
            if (inject && injection) *inject = injection;
            return mixed_out;
        }
        if (merged_i8 || split_down_i8) {
            void *wait_ev = nullptr;
            if (has_pending && post_sh != nullptr) {
                if (std::strcmp(post_sh->name, "dense_int8_shared_ffn_hi") == 0)
                    wait_ev = dense_int8_shared_hi_done_event();
                else if (split)
                    wait_ev = split->resident_done_event();
            }
            auto *node = hc_prefill_norm_int8(c, x, gamma, s.eps, normalized, packed_i8,
                                              post ? &x : nullptr, false,
                                              post_br, post_gt, false, nullptr,
                                              post_sh, post_sh_gt, wait_ev);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        } else {
            auto *node = hc_prefill_norm(c, x, gamma, s.eps, normalized,
                                         post ? &x : nullptr, false,
                                         post_br, post_gt, false);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        }
    } else if (!normalized && devices.gpu && rows <= 8 && (s.hidden == 2048 || s.hidden == 2560) &&
        down_q8 && down_q8->type == GGML_TYPE_Q8_0 &&
        down_q8->buffer && !ggml_backend_buffer_is_host(down_q8->buffer) && gamma->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        const bool post = inject && x->op == GGML_OP_DSV4_HC_POST &&
                          !x->src[3] && ggml_is_contiguous(x->src[0]) && ggml_is_contiguous(x->src[1]) &&
                          ggml_is_contiguous(x->src[2]);
        auto *node = hc_norm_q8(c, x, gamma, s.eps, normalized, packed, post ? &x : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (pending_hc_post.residual == x) x = flush_hc_post(x, GGML_TYPE_F32);
#endif
    if (!normalized) normalized = norm(x, gamma);
    auto *flattened = ggml_reshape_2d(c, normalized, s.hidden * s.hc, rows);
#ifdef QWENEDGE_HAS_METAL
    if (half_normalized) flattened = half_normalized;
#endif
    Tensor *low = nullptr;
    if (merged) {
        const int rank = int(w("up")->ne[0]);
        if (!ggml_is_matrix(merged) || merged->ne[0] != flattened->ne[0] || merged->ne[1] != rank + s.hc)
            throw std::runtime_error("Invalid merged hyperconnection projection");
        Tensor *both = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        if (packed) {
            both = (rows <= 8 && (merged->ne[0] == 8192 || merged->ne[0] == 10240)) ? hc_q8_down(c, merged, packed)
                                                       : round_q8_product(c, merged, packed);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        } else if (packed_i8 && merged_i8 && rows <= 8 && s.hc == 4) {
            auto *node = dense_int8_hc_down_activate(c, merged, packed_i8, s.hc, lo, injection);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            if (inject) *inject = injection;
        } else if (packed_i8 && merged_i8) {
            both = dense_int8_product(c, merged, packed_i8, rows >= 16);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        } else if (merged_i8 && flattened->type == GGML_TYPE_F16) {
            auto *qx = dense_int8_quantize(c, flattened);
            ggml_backend_sched_set_tensor_backend(sched, qx, devices.fast());
            both = dense_int8_product(c, merged, qx, rows >= 16);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        } else if (flattened->type == GGML_TYPE_F16) {
            both = dense_q8_prefill_fp16(c, merged, flattened);
            if (both->view_src) ggml_backend_sched_set_tensor_backend(sched, both->view_src, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        }
#endif
        if (!lo) {
        if (!both) both = mm(merged, flattened);
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && (rows <= 8 ||
            (prefill &&
             both->type == GGML_TYPE_F32 && ggml_is_contiguous(both)))) {
            const bool pack = rank % 32 == 0 && rows <= 8 && !model.int8_repacked.count(w("up")->data);
            auto *node = hc_activate(c, both, s.hc, lo, injection, pack ? &packed_low : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            if (inject) *inject = injection;
        } else
#endif
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && both->type == GGML_TYPE_F32 &&
            both->nb[0] == sizeof(float)) {
            auto *node = metal_hc_activate(c, both, rank, s.hc, lo, inject ? &injection : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            if (inject) *inject = injection;
        } else
#endif
        {
            both = ggml_scale(c, both, 1.f / s.hc);
            low = ggml_view_2d(c, both, rank, rows, both->nb[1], 0);
#ifndef QWENEDGE_HAS_METAL
            if (rows > 1) low = ggml_cont(c, low);
#endif
            if (inject) {
                injection = ggml_view_2d(c, both, s.hc, rows, both->nb[1], size_t(rank) * sizeof(float));
#ifndef QWENEDGE_HAS_METAL
                if (rows > 1) injection = ggml_cont(c, injection);
#endif
            }
        }
        }
    } else {
        auto *down_w = w("down");
        Tensor *raw_down = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        const bool down_w_i8 = devices.gpu && model.int8_repacked.count(down_w->data) > 0;
        if (packed_i8 && down_w_i8) {
            raw_down = dense_int8_product(c, down_w, packed_i8, rows >= 16);
            ggml_backend_sched_set_tensor_backend(sched, raw_down, devices.fast());
            if ((!inject || injection != nullptr) && raw_down->type == GGML_TYPE_F32 && ggml_is_contiguous(raw_down)) {
                Tensor *unused_inj = nullptr;
                auto *node = hc_activate(c, raw_down, s.hc, lo, unused_inj, nullptr, 0);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                if (inject && injection) *inject = injection;
            }
        } else if (packed && !down_w_i8 && rows <= 8 && (down_w->ne[0] == 8192 || down_w->ne[0] == 10240)) {
            auto *inj_w = inject ? w("inject") : nullptr;
            if (inj_w && inj_w->type == GGML_TYPE_F32 && inj_w->buffer &&
                !ggml_backend_buffer_is_host(inj_w->buffer) && ggml_is_contiguous(inj_w) &&
                inj_w->ne[0] == down_w->ne[0] && inj_w->ne[1] == s.hc &&
                flattened->type == GGML_TYPE_F32 && ggml_is_contiguous(flattened)) {
                auto *both = hc_q8_down_inject(c, down_w, inj_w, packed, flattened);
                ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
                const bool pack = (down_w->ne[1] % 32) == 0;
                auto *node = hc_activate(c, both, s.hc, lo, injection, pack ? &packed_low : nullptr, 4);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                *inject = injection;
            } else {
                raw_down = hc_q8_down(c, down_w, packed);
                ggml_backend_sched_set_tensor_backend(sched, raw_down, devices.fast());
            }
        } else if (!down_w_i8 && flattened->type == GGML_TYPE_F16 && inject) {
            auto *both = hc_down_inject_prefill_fp16(c, down_w, w("inject"), flattened);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
            auto *node = hc_activate(c, both, s.hc, lo, injection, nullptr);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            *inject = injection;
        } else if (!down_w_i8 && flattened->type == GGML_TYPE_F16) {
            raw_down = dense_q8_prefill_fp16(c, down_w, flattened);
            if (raw_down->view_src) ggml_backend_sched_set_tensor_backend(sched, raw_down->view_src, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, raw_down, devices.fast());
        }
#endif
        if (!lo) {
            low = ggml_scale(c, raw_down ? raw_down : mm(down_w, flattened), 1.f / s.hc);
            if (inject) injection = ggml_scale(c, mm(w("inject"), flattened), 1.f / s.hc);
        }
    }
    if (!lo) {
        lo = ggml_silu(c, low);
#ifdef QWENEDGE_HAS_METAL
        if (inject) *inject = injection; // The Metal residual kernel consumes the pre-activation.
#else
        if (inject) *inject = ggml_scale(c, ggml_sigmoid(c, injection), 2.f);
#endif
    }
    auto *up = w("up");
#ifdef QWENEDGE_HAS_METAL
    auto plane_it=target.dense_plane_weights.find(up);
    auto *up_plane=plane_it==target.dense_plane_weights.end()?nullptr:plane_it->second;
    if(up_plane && rows>=1 && rows<=8 && devices.gpu && !mem.host_buffer &&
       s.hidden==2048 && s.hc==4 && up->ne[0]==256 && up->ne[1]==8192 &&
       up->type==GGML_TYPE_Q8_0 && ggml_is_contiguous(normalized)){
        const bool pack=name=="hc_ffn" && pass==Pass::Verify;
        auto *out=metal_hc_planes_mix(c,up_plane,lo,normalized,pack);
        auto *producer=out->view_src?out->view_src:out;
        ggml_backend_sched_set_tensor_backend(sched,producer->src[1],devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,producer,devices.fast());
        if(out->view_src)ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
        return out;
    }
    if (devices.gpu && !mem.host_buffer && rows >= 1 && rows <= 8 && s.hidden == 2048 && s.hc == 4 &&
        up->ne[0] == 256 && up->ne[1] == 8192 && up->type == GGML_TYPE_Q8_0 &&
        up->buffer && !ggml_backend_buffer_is_host(up->buffer) && ggml_is_contiguous(up) &&
        ggml_is_contiguous(normalized) && lo->type == GGML_TYPE_F32 && lo->nb[0] == sizeof(float)) {
        auto *out = metal_hc_q8_mix(c, up, lo, normalized);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && model.int8_repacked.count(up->data) > 0 &&
        pass == Pass::Prefill && rows >= 32 && s.hc == 4 &&
        (s.hidden % 64) == 0 && up->ne[1] == s.hidden * 4 && (up->ne[0] == 256 || up->ne[0] == 320) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(lo) && lo->type == GGML_TYPE_F32) {
        const bool out_f16 = (i >= 0) &&
            (name == "hc_attn" || (name == "hc_ffn" && split && rows >= 256 && split->supports_shared_join(rows)));
        auto *out = hc_prefill_mix_int8(c, up, lo, normalized, hc_inv_rms, hc_inv_rms ? gamma : nullptr, out_f16);
        ggml_backend_sched_set_tensor_backend(sched, out->src[1], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (devices.gpu && !mem.host_buffer && model.int8_repacked.count(up->data) == 0 &&
        pass == Pass::Prefill && rows >= 256 && s.hc == 4 &&
        (s.hidden % 4) == 0 && up->ne[1] == s.hidden * 4 && (up->ne[0] % 32) == 0 &&
        (up->type == GGML_TYPE_Q8_0 || up->type == GGML_TYPE_BF16) && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up) && ggml_is_contiguous(lo) &&
        lo->type == GGML_TYPE_F32 && supports_fp16_prefill_gemm()) {
        auto *out = hc_prefill_mix_fp16(c, up, lo, normalized, false);
        if (out->view_src) ggml_backend_sched_set_tensor_backend(sched, out->view_src, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (devices.gpu && rows <= 8 && s.hc == 4 &&
        ((s.hidden == 2048 && up->ne[0] == 256 && up->ne[1] == 8192) ||
         (s.hidden == 2560 && up->ne[0] == 320 && up->ne[1] == 10240)) &&
        up->type == GGML_TYPE_BF16 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up) && ggml_is_contiguous(lo) &&
        lo->type == GGML_TYPE_F32 && normalized->type == GGML_TYPE_F32) {
        auto *out = hc_bf16_mix(c, up, lo, normalized);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (devices.gpu && rows <= 8 && s.hc == 4 &&
        ((s.hidden == 2048 && up->ne[0] == 256 && up->ne[1] == 8192) ||
         (s.hidden == 2560 && up->ne[0] == 320 && up->ne[1] == 10240)) &&
        model.int8_repacked.count(up->data) > 0 && ggml_is_contiguous(normalized) &&
        lo->type == GGML_TYPE_F32 && ggml_is_contiguous(lo) && normalized->type == GGML_TYPE_F32) {
        auto *out = hc_i8_mix(c, up, lo, normalized);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (devices.gpu && rows <= 8 && s.hc == 4 &&
        ((s.hidden == 2048 && up->ne[0] == 256 && up->ne[1] == 8192) ||
         (s.hidden == 2560 && up->ne[0] == 320 && up->ne[1] == 10240)) &&
        model.int8_repacked.count(up->data) == 0 &&
        up->type == GGML_TYPE_Q8_0 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up)) {
        auto *a = packed_low ? packed_low : round_quantize(c, lo);
        Tensor *q8 = nullptr;
        const bool pack = name == "hc_ffn" && pass == Pass::Verify && split && split->supports_shared_join(rows) &&
                          model.int8_repacked.empty();
        Tensor *routed = nullptr;
        auto *out = hc_q8_mix(c, up, a, normalized, pack ? &q8 : nullptr, routed);
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, pack ? out->view_src : out, devices.fast());
        if (pack) {
            ggml_q8[out] = q8;
            routed_q8[out] = routed;
        }
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && (pass == Pass::Prefill || pass == Pass::WarmPrefill)) {
        if (auto *out = metal_dense_hc_mix(c, up, lo, normalized, prefill_scratch,up_plane)) {
            if (chunk_count > 1) reuse_layer_planes(out);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
#endif
    auto *gate = ggml_reshape_3d(c, mm(up, lo), s.hidden, s.hc, rows);
    return ggml_dsv4_hc_pre_gated(c, normalized, gate, 1.f / s.hc);
}
#ifdef QWENEDGE_HAS_CUDA
Tensor *Plan::flush_hc_post(Tensor *x, ggml_type dst_type) {
    if (pending_hc_post.residual != x) return x;
    auto p = pending_hc_post;
    pending_hc_post = {};
    auto *out = hc_prefill_post_vec4(c, p.branch, p.residual, p.gate, dst_type);
    ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
    return out;
}
#endif

Tensor *Plan::combine(Tensor *residual, Tensor *output, Tensor *inject) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && s.hc <= 32 && s.hidden % 32 == 0 &&
        ggml_is_contiguous(residual) && output->nb[0] == sizeof(float) && inject->nb[0] == sizeof(float)) {
        auto *out = metal_hc_combine(c, residual, output, inject);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    inject = ggml_scale(c, ggml_sigmoid(c, inject), 2.f);
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && ((pass == Pass::Prefill && residual->ne[2] >= 32) || (pass == Pass::Verify && residual->ne[2] <= 8)) &&
        (s.hidden == 2048 || s.hidden == 2560) && s.hc == 4 &&
        (residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_F16) && ggml_is_contiguous(residual) &&
        ((output->type == GGML_TYPE_F32 && output->nb[0] == sizeof(float)) || ((output->type == GGML_TYPE_F16 || output->type == GGML_TYPE_BF16) && output->nb[0] == sizeof(uint16_t))) && (output->nb[1] % 8) == 0 &&
        inject->type == GGML_TYPE_F32 && inject->nb[0] == sizeof(float)) {
        GGML_ASSERT(pending_hc_post.residual == nullptr);
        pending_hc_post = {residual, output, inject};
        return residual;
    }
#endif
    return ggml_dsv4_hc_post(c, output, residual, inject, nullptr);
}

void Plan::qwen4() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    bool need_dense_mask = false;
    for (int i = 0; i < s.layers; ++i) {
        bool mapped_kv = false;
#ifdef QWENEDGE_HAS_CUDA
        mapped_kv = mem.layers[i].uses_mapped_kv;
#endif
        if (!s.recurrent[i] && (s.swa.empty() || !s.swa[i]) && !mapped_kv &&
            !(mem.kv_ssd && mem.layers[i].pooled_index_keys) &&
            !(mem.layers[i].index_keys && window > s.index_budget))
            need_dense_mask = true;
    }
    if (need_dense_mask)
        mask = make_mask(0);
    if (!s.swa.empty()) swa_mask = make_mask(s.window);
    auto *emb = token_rows(target.get("token_embd.weight"));
    bool use_cuda_grouped = false;
#ifdef QWENEDGE_HAS_CUDA
    const int cuda_step = split ? split->cuda_grouped_step() : 2048;
    use_cuda_grouped = (pass == Pass::Prefill && devices.gpu && n > cuda_step && split && split->supports_cuda_grouped_prefill());
#endif
    auto *x = use_cuda_grouped ? emb : ggml_repeat_4d(c, ggml_reshape_3d(c, emb, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    Tensor *ple_pending = nullptr, *ple_emb = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    ple_pending = publish_ple_lookup();
#else
    if (s.ple_layer >= 0 && s.ple_layer < s.layers) {
        // Gather file-backed rows before the GPU backbone unless overlapped with Layer 0 on Metal.
        bool defer_ple = false;
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && pass == Pass::Verify && split && s.ple_layer > 0) {
            auto *table = model.get("per_layer_token_embd.weight");
            defer_ple = table->type == GGML_TYPE_IQ4_NL && table->buffer &&
                        ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table);
        }
#endif
        if (!defer_ple) {
            ple_emb = ple_embedding(nullptr, nullptr);
            expand(ple_emb);
        }
    }
#endif
    Tensor *next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if (pass == Pass::Prefill && mem.metal_batch.active() &&
        n > (prefill_shape.dense_first ? s.index_budget : mem.metal_batch.chunk_rows))
        x = grouped_prefill(x, ple_emb);
    else
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (use_cuda_grouped) {
        if (s.ple_layer >= 0 && s.ple_layer < s.layers) {
            ple_emb = ple_embedding(nullptr, nullptr);
        }
        x = cuda_grouped_prefill(x, ple_emb);
    } else
#endif
        for (int i = 0; i < s.layers; ++i)
            x = qwen4_layer(i, x, ple_emb, ple_pending, next_norm, {n});
#ifdef QWENEDGE_HAS_CUDA
    if (pending_hc_post.residual == x) {
        x = flush_hc_post(x, mem.final_hidden ? GGML_TYPE_F32 : GGML_TYPE_F16);
    }
    if (mem.final_hidden && x->type == GGML_TYPE_F16 && devices.gpu) {
        x = cuda_cast_vec4(c, x, GGML_TYPE_F32);
        ggml_backend_sched_set_tensor_backend(sched, x, devices.fast());
    }
#endif
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden * s.hc, n, f->nb[1], 0)));
    // Feature taps and MTP history above still see the complete prompt.
    // Only the last prompt position feeds the output head.
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    if (devices.gpu && (pass == Pass::Prefill || pass == Pass::WarmPrefill)) {
        x = ggml_view_3d(c, x, s.hidden, s.hc, 1, x->nb[1], x->nb[2], (x->ne[2] - 1) * x->nb[2]);
#ifdef QWENEDGE_HAS_CUDA
        if (x->type == GGML_TYPE_F16) {
            x = cuda_cast_vec4(c, x, GGML_TYPE_F32);
            ggml_backend_sched_set_tensor_backend(sched, x, devices.fast());
        }
#endif
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    Tensor *inject_async_tok = nullptr;
    std::vector<Tensor *> tap_views;
    if (joined_draft && !captured_features.empty()) {
        tap_views.reserve(joined_draft->shape.taps.size());
        bool ok = true;
        for (int layer : joined_draft->shape.taps) {
            if (layer < 0 || layer >= int(captured_features.size()) || !captured_features[layer]) { ok = false; break; }
            tap_views.push_back(captured_features[layer]);
        }
        if (ok) {
            inject_async_tok = try_cuda_dflash_inject(*joined_draft, tap_views, /*async_side=*/true);
            if (inject_async_tok) {
                expand(inject_async_tok);
                joined_inject_done = true;
            }
        }
    }
#endif
    if (!next_norm && x->ne[2] > 1 && (pass == Pass::Prefill || pass == Pass::WarmPrefill))
        x = ggml_view_3d(c, x, s.hidden, s.hc, 1, x->nb[1], x->nb[2], (x->ne[2] - 1) * x->nb[2]);
    auto *output = mix(x, -1, "output_hc", nullptr, next_norm);
    if (output->ne[1] > 1 && (pass == Pass::Prefill || pass == Pass::WarmPrefill))
        output = ggml_view_2d(c, output, s.hidden, 1, output->nb[1], (output->ne[1] - 1) * output->nb[1]);
    picks = qwen4_pick(output);
    ggml_set_output(picks);
    expand(picks);
#ifdef QWENEDGE_HAS_CUDA
    if (inject_async_tok) {
        auto *j = cuda_dflash_inject_join(c, picks, inject_async_tok, positions, tap_views.data(), int(tap_views.size()));
        ggml_backend_sched_set_tensor_backend(sched, j, devices.fast());
        expand(j);
    }
#endif
}

Tensor *Plan::qwen4_layer(int i, Tensor *x, Tensor *ple_emb, Tensor *ple_pending, Tensor *&next_norm, FeatureSpan capture) {
    auto record_feature = [&](int slot, Tensor *src_feat) {
        auto *f = mem.layers[slot].feature;
        if (!captured_features.empty()) {
            captured_features[slot] = src_feat;
        } else if (capture.rows > n) {
            const int first = feature_row_start(capture.rows, int(f->ne[1]));
            const int begin = std::max(first, capture.offset);
            const int count = capture.offset + n - begin;
            if (count > 0) {
                auto *src = ggml_view_2d(c, src_feat, s.hidden, count, src_feat->nb[1], size_t(begin - capture.offset) * src_feat->nb[1]);
                auto *dst = ggml_view_2d(c, f, s.hidden, count, f->nb[1], size_t(begin - first) * f->nb[1]);
                expand(ggml_cpy(c, src, dst));
            }
        } else if (n > f->ne[1]) {
            GGML_ASSERT(pass == Pass::Prefill);
            const int first = feature_row_start(n, int(f->ne[1]));
            auto *tail = ggml_view_2d(c, src_feat, s.hidden, n - first, src_feat->nb[1], size_t(first) * src_feat->nb[1]);
            expand(ggml_cpy(c, tail, f));
        } else {
            expand(ggml_cpy(c, src_feat, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
        }
    };
    if (mem.capture_hc_mean && capture.rows && mem.layers[i].feature) {
        // Raw HC stream mean before PLE and attention mixer (Qwen3.8-Flash-Next-DFlash2).
#ifdef QWENEDGE_HAS_CUDA
        if (pending_hc_post.residual == x)
            x = flush_hc_post(x, captured_features.empty() ? GGML_TYPE_F16 : GGML_TYPE_F32);
        auto *f = mem.layers[i].feature;
        if (devices.gpu && captured_features.empty() && s.hc == 4 && (s.hidden % 4) == 0 &&
            (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x)) {
            int src_row0 = 0, dst_row0 = 0, count = n;
            if (capture.rows > n) {
                const int first = feature_row_start(capture.rows, int(f->ne[1]));
                const int begin = std::max(first, capture.offset);
                count = capture.offset + n - begin;
                src_row0 = begin - capture.offset;
                dst_row0 = begin - first;
            } else if (n > f->ne[1]) {
                GGML_ASSERT(pass == Pass::Prefill);
                const int first = feature_row_start(n, int(f->ne[1]));
                src_row0 = first;
                count = n - first;
            }
            if (count > 0) {
                auto *node = cuda_hc_mean_copy_vec4(c, x, f, src_row0, dst_row0, count);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                expand(node);
            }
        } else
#endif
        {
#ifdef QWENEDGE_HAS_CUDA
            if (x->type == GGML_TYPE_F16 && devices.gpu) {
                x = cuda_cast_vec4(c, x, GGML_TYPE_F32);
                ggml_backend_sched_set_tensor_backend(sched, x, devices.fast());
            }
#endif
            auto *mean = ggml_view_2d(c, x, s.hidden, n, x->nb[2], 0);
            for (int b = 1; b < s.hc; ++b)
                mean = ggml_add(c, mean, ggml_view_2d(c, x, s.hidden, n, x->nb[2], size_t(b) * x->nb[1]));
            mean = ggml_scale(c, mean, 1.0f / float(s.hc));
            record_feature(i, mean);
        }
    }
    if (i == s.ple_layer) {
#ifdef QWENEDGE_HAS_CUDA
        if (pending_hc_post.residual == x) x = flush_hc_post(x, GGML_TYPE_F32);
        else if (x->type == GGML_TYPE_F16 && devices.gpu) {
            x = cuda_cast_vec4(c, x, GGML_TYPE_F32);
            ggml_backend_sched_set_tensor_backend(sched, x, devices.fast());
        }
#endif
        x = ple(i, x, ple_emb ? ple_emb : ple_embedding(x, ple_pending));
    }
    Tensor *inj = nullptr;
    auto *a = mix(x, i, "hc_attn", &inj, next_norm);
    // Qwen4 DFlash2 was trained on the next layer's normalized HC attention mix.
    if (!mem.capture_hc_mean && capture.rows && i > 0 && mem.layers[i - 1].feature) {
        record_feature(i - 1, a);
    }
    next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
    auto emit_kv_pref = [&](int target_ql, Tensor *x_src, bool defer_hide) {
        if (pass != Pass::Verify ||
            !mem.metal_batch.fp16_kernels || !mem.kv_ssd || !devices.gpu || mem.host_buffer ||
            window <= s.index_budget || n > 8 || s.hc <= 1 ||
            target_ql < 0 || target_ql >= s.layers || s.recurrent[target_ql])
            return;
        const int global_ql = target_ql + s.first_layer;
        const auto &view = mem.kv_ssd->metal_layer(global_ql);
        if (window <= view.direct_rows || !view.pref_selected) return;
        if (!mem.kv_ssd->metal_kv_overflows(global_ql)) return;
        auto *a_proxy = mix(x_src, target_ql, "hc_attn", nullptr, nullptr);
        auto *sel_p = qsa_select(target_ql, a_proxy, nullptr);
        auto *ptable = ggml_view_2d(c, view.pref_selected, sel_p->ne[0], n, sel_p->nb[1], 0);
        auto *ppub = metal_ssd_publish_selection(c, sel_p, ptable);
        ggml_backend_sched_set_tensor_backend(sched, ppub, devices.fast());
        auto *ev = kv_pref_fence(global_ql, view.pref_selected, ppub, /*do_expand=*/!defer_hide);
        if (defer_hide) pending_hide_kv = ev;
    };
    // When QSA KV overflows to SSD, run QSA MoE pre-attention inside the KV stall and trigger
    // expert prefetch strictly after SM_KV_READY so GDN-window KV prefetch runs uncontested.
    const bool qsa_overflows_here =
        !s.recurrent[i] && mem.kv_ssd && mem.kv_ssd->metal_kv_overflows(i + s.first_layer);
    current_hc_pre_attn = (qsa_overflows_here && pass == Pass::Verify &&
                           split && split->predicts(i) && n <= 8 && s.hc > 1 && devices.gpu && !mem.host_buffer)
                              ? x
                              : nullptr;
#endif
    auto *attention_result = s.recurrent[i] ? linear(i, a) : attention(i, a);
#ifdef QWENEDGE_HAS_METAL
    current_hc_pre_attn = nullptr;
#endif
    x = combine(x, attention_result, inj);
    auto *f = mix(x, i, "hc_ffn", &inj);
#ifdef QWENEDGE_HAS_METAL
    const bool has_next = (i + 1 < s.layers);
    const bool next_qsa_overflows =
        has_next && !s.recurrent[i + 1] && mem.kv_ssd && mem.kv_ssd->metal_kv_overflows(i + 1 + s.first_layer);
    const bool emit_deferred_next = has_next && (s.recurrent[i + 1] || !next_qsa_overflows);
    pending_hide_pa = nullptr;
    pending_hide_kv = nullptr;
    const bool can_hide_in_ffn =
        split && split->supports_direct_routed(i, n) && devices.gpu && !mem.host_buffer && n <= 8 && !active_rows;
    // Skip layer 0 -> layer 1 pre-attention (layer 0 is resident with zero FFN stall).
    if (pass == Pass::Verify && emit_deferred_next &&
        split && split->predicts(i + 1) && n <= 8 && s.hc > 1 && devices.gpu && !mem.host_buffer) {
        auto *f_next = mix(x, i + 1, "hc_ffn", nullptr, nullptr);
        auto *next_logits = project(i + 1, "ffn_gate_inp.weight", f_next, false);
        if (auto *pa = split->preattn_predict(c, i + 1, next_logits, /*immediate=*/can_hide_in_ffn)) {
            if (can_hide_in_ffn) pa->op_params[9] |= 4096;
            ggml_backend_sched_set_tensor_backend(sched, pa, devices.fast());
            if (can_hide_in_ffn) pending_hide_pa = pa;
            else expand(pa);
        }
    }
    emit_kv_pref(i + 1, x, can_hide_in_ffn);
    if (devices.gpu && !mem.host_buffer && n <= 8 &&
        (target.resident_backbone || (split && split->supports_direct_routed(i, n))) &&
        !active_rows && s.hidden == 2048 && s.hc == 4 && s.used == 8 && ggml_is_contiguous(x)) {
        Tensor *s_down = nullptr, *s_gate = nullptr;
        auto *routed = ffn(i, f, &s_down, &s_gate);
        if (pending_hide_kv) { expand(pending_hide_kv); pending_hide_kv = nullptr; }
        if (pending_hide_pa) { expand(pending_hide_pa); pending_hide_pa = nullptr; }
        if (routed && s_down && s_gate && ggml_is_contiguous(s_down) &&
            routed->op == GGML_OP_CUSTOM && routed->op_params[6] == SM_EXPERT_SUM) {
            Tensor *next_gamma = nullptr;
            if (i + 1 < s.layers && i + 1 != s.ple_layer)
                next_gamma = ggml_reshape_2d(c, weight(i + 1, "hc_attn_norm.weight"), s.hidden, s.hc);
            else if (i + 1 == s.layers && pass != Pass::Prefill && pass != Pass::WarmPrefill)
                next_gamma = ggml_reshape_2d(c, model.get("output_hc_norm.weight"), s.hidden, s.hc);
            auto *node = metal_expert_hc_combine(c, x, routed->src[0], routed->src[1], s_down, s_gate, inj,
                                                 next_gamma, s.eps, x, next_norm);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            return x;
        }
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && ((pass == Pass::Prefill && n >= 32) || (pass == Pass::Verify && n <= 8)) &&
        (s.hidden == 2048 || s.hidden == 2560) && s.hc == 4 &&
        split && split->supports_shared_join(n) && chunk_count <= 1 &&
        i + 1 < s.layers && i + 1 != s.ple_layer &&
        !(mem.capture_hc_mean && capture.rows && mem.layers[i + 1].feature) &&
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x)) {
        auto *next_m = model.find(model.layer_name(i + 1 + s.first_layer, "hc_attn_down_inject.weight"));
        auto *next_d = next_m ? nullptr : model.find(model.layer_name(i + 1 + s.first_layer, "hc_attn_down.weight"));
        const bool next_i8 = (next_m && model.int8_repacked.count(next_m->data) > 0) ||
                             (next_d && model.int8_repacked.count(next_d->data) > 0);
        if (next_i8) {
            Tensor *s_down = nullptr, *s_gate = nullptr;
            auto *routed = ffn(i, f, &s_down, &s_gate);
            if (routed && s_down && s_gate &&
                ((routed->type == GGML_TYPE_F32 && routed->nb[0] == sizeof(float)) || ((routed->type == GGML_TYPE_F16 || routed->type == GGML_TYPE_BF16) && routed->nb[0] == sizeof(uint16_t))) &&
                ((s_down->type == GGML_TYPE_F32 && s_down->nb[0] == sizeof(float)) || (s_down->type == GGML_TYPE_F16 && s_down->nb[0] == sizeof(ggml_fp16_t))) &&
                s_gate->type == GGML_TYPE_F32 && s_gate->ne[0] == 1 && s_gate->ne[1] == n &&
                inj->type == GGML_TYPE_F32 && inj->nb[0] == sizeof(float)) {
                GGML_ASSERT(pending_hc_post.residual == nullptr);
                pending_hc_post = {x, routed, inj, s_down, s_gate};
                return x;
            }
            return combine(x, routed, inj);
        }
    }
#endif
    auto *ffn_out = ffn(i, f);
#ifdef QWENEDGE_HAS_METAL
    if (pending_hide_kv) { expand(pending_hide_kv); pending_hide_kv = nullptr; }
    if (pending_hide_pa) { expand(pending_hide_pa); pending_hide_pa = nullptr; }
#endif
    return combine(x, ffn_out, inj);
}

#ifdef QWENEDGE_HAS_CUDA
Tensor *Plan::cuda_grouped_prefill(Tensor *x, Tensor *ple_emb) {
    const int total = n, step = split ? split->cuda_grouped_step() : 2048;
    const PrefillGroup grp{total, step};
    const bool absorb_rem = grp.absorb_tiny_tail();
    chunk_count = grp.chunks();
    const int head_rem = (!absorb_rem && chunk_count > 1 && (total % step) != 0) ? (total % step) : 0;
    auto *all_pos = positions;
    auto *first_snapshot = snapshot_index();
    continuation = input(GGML_TYPE_I32, 3);
    ggml_backend_sched_set_tensor_backend(sched, continuation, devices.fast());
    auto *zero = ggml_view_1d(c, continuation, 1, 0);
    std::vector<Tensor *> states(chunk_count);
    std::vector<Tensor *> ffn_in(chunk_count), ffn_inj(chunk_count);
    std::vector<int> chunk_n(chunk_count);
    Tensor *next_norm = nullptr;
    const int max_moe_b = std::max(1, std::min(chunk_count, split ? split->cuda_moe_batch_chunks() : 1));
    for (int i = 0; i < s.layers; ++i) {
        // Phase 1: Per-chunk Attention (GDN / QSA) + HC_attn + HC_ffn mix
        for (chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
            const int first = absorb_rem
                ? (chunk_index * (total / chunk_count) + std::min(chunk_index, total % chunk_count))
                : (head_rem
                    ? (chunk_index == 0 ? 0 : head_rem + (chunk_index - 1) * step)
                    : (chunk_index * step));
            n = absorb_rem
                ? (total / chunk_count + (chunk_index < (total % chunk_count) ? 1 : 0))
                : (head_rem
                    ? (chunk_index == 0 ? head_rem : step)
                    : std::min(step, total - first));
            chunk_n[chunk_index] = n;
            positions = ggml_view_1d(c, all_pos, n, first * sizeof(int32_t));
            snapshot = chunk_index ? zero : first_snapshot;
            auto *&state = states[chunk_index];
            if (!i) {
                auto *emb_chunk_x = ggml_view_2d(c, x, s.hidden, n, x->nb[1], first * x->nb[1]);
                state = ggml_repeat_4d(c, ggml_reshape_3d(c, emb_chunk_x, s.hidden, 1, n), s.hidden, s.hc, n, 1);
            } else if (state->type == GGML_TYPE_F16) {
                const bool need_f32 = (i == s.ple_layer) ||
                    n < 32 || (s.hidden != 2048 && s.hidden != 2560) || s.hc != 4 || bool(mem.host_buffer);
                if (need_f32) {
                    state = cuda_cast_vec4(c, state, GGML_TYPE_F32);
                    ggml_backend_sched_set_tensor_backend(sched, state, devices.fast());
                }
            }
            const FeatureSpan capture = FeatureSpan{chunk_index + 1 == chunk_count ? n : 0};
            if (mem.capture_hc_mean && capture.rows && mem.layers[i].feature) {
                if (pending_hc_post.residual == state)
                    state = flush_hc_post(state, captured_features.empty() ? GGML_TYPE_F16 : GGML_TYPE_F32);
                auto *f = mem.layers[i].feature;
                if (devices.gpu && captured_features.empty() && s.hc == 4 && (s.hidden % 4) == 0 &&
                    (state->type == GGML_TYPE_F32 || state->type == GGML_TYPE_F16) && ggml_is_contiguous(state)) {
                    int src_row0 = 0, dst_row0 = 0, count = n;
                    if (capture.rows > n) {
                        const int f0 = feature_row_start(capture.rows, int(f->ne[1]));
                        const int begin = std::max(f0, capture.offset);
                        count = capture.offset + n - begin;
                        src_row0 = begin - capture.offset;
                        dst_row0 = begin - f0;
                    } else if (n > f->ne[1]) {
                        const int f0 = feature_row_start(n, int(f->ne[1]));
                        src_row0 = f0;
                        count = n - f0;
                    }
                    if (count > 0) {
                        auto *node = cuda_hc_mean_copy_vec4(c, state, f, src_row0, dst_row0, count);
                        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                        expand(node);
                    }
                }
            }
            if (i == s.ple_layer) {
                if (pending_hc_post.residual == state) state = flush_hc_post(state, GGML_TYPE_F32);
                else if (state->type == GGML_TYPE_F16 && devices.gpu) {
                    state = cuda_cast_vec4(c, state, GGML_TYPE_F32);
                    ggml_backend_sched_set_tensor_backend(sched, state, devices.fast());
                }
                auto *emb_chunk = ple_emb
                    ? ggml_view_2d(c, ple_emb, ple_emb->ne[0], n, ple_emb->nb[1], first * ple_emb->nb[1])
                    : nullptr;
                state = ple(i, state, emb_chunk ? emb_chunk : ple_embedding(state, nullptr));
            }
            Tensor *attn_inj = nullptr;
            auto *a = mix(state, i, "hc_attn", &attn_inj, next_norm);
            if (!mem.capture_hc_mean && capture.rows && i > 0 && mem.layers[i - 1].feature) {
                auto *feat_dst = mem.layers[i - 1].feature;
                if (n > feat_dst->ne[1]) {
                    const int f0 = feature_row_start(n, int(feat_dst->ne[1]));
                    auto *src_v = ggml_view_2d(c, a, a->ne[0], n - f0, a->nb[1], size_t(f0) * a->nb[1]);
                    expand(ggml_cpy(c, src_v, ggml_view_2d(c, feat_dst, feat_dst->ne[0], n - f0, feat_dst->nb[1], 0)));
                } else {
                    expand(ggml_cpy(c, a, ggml_view_2d(c, feat_dst, feat_dst->ne[0], n, feat_dst->nb[1], 0)));
                }
            }
            next_norm = nullptr;
            auto *attention_result = s.recurrent[i] ? linear(i, a) : attention(i, a);
            state = combine(state, attention_result, attn_inj);
            ffn_inj[chunk_index] = nullptr;
            ffn_in[chunk_index] = mix(state, i, "hc_ffn", &ffn_inj[chunk_index]);
            GGML_ASSERT(pending_hc_post.residual == nullptr);
        }

        // Phase 2: Batched MoE + Shared FFN across up to max_moe_b chunks at once!
        // Cuts cold GDDR7 expert weight reads by 3-4x and eliminates tail-tile waste.
        for (int c0 = 0; c0 < chunk_count; c0 += max_moe_b) {
            const int c1 = std::min(chunk_count, c0 + max_moe_b);
            int batch_rows = 0;
            for (int k = c0; k < c1; ++k) batch_rows += chunk_n[k];

            Tensor *f_batch = ffn_in[c0];
            if (c1 - c0 >= 2) {
                f_batch = cuda_concat_rows_v4(c, ffn_in.data() + c0, c1 - c0);
                ggml_backend_sched_set_tensor_backend(sched, f_batch, devices.fast());
            }
            n = batch_rows;
            chunk_index = c0;
            auto *routed_batch = ffn(i, f_batch);

            int row_off = 0;
            for (int k = c0; k < c1; ++k) {
                n = chunk_n[k];
                chunk_index = k;
                Tensor *routed_k = (c1 - c0 == 1)
                    ? routed_batch
                    : ggml_view_2d(c, routed_batch, s.hidden, n, routed_batch->nb[1], size_t(row_off) * routed_batch->nb[1]);
                row_off += n;
                auto *&state = states[k];
                state = combine(state, routed_k, ffn_inj[k]);
                if (pending_hc_post.residual == state) {
                    state = flush_hc_post(state, (chunk_count >= 2 && i + 1 < s.layers) ? GGML_TYPE_F16 : GGML_TYPE_F32);
                } else if (chunk_count >= 2 && i + 1 < s.layers) {
                    if (state->type == GGML_TYPE_F16) {
                        // Already F16!
                    } else if (state->op == GGML_OP_DSV4_HC_POST && !state->src[3] &&
                        state->src[1]->ne[1] == 4 && (state->src[1]->ne[0] % 4) == 0 &&
                        state->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(state->src[1]) &&
                        state->src[0]->type == GGML_TYPE_F32 && state->src[0]->nb[0] == sizeof(float) &&
                        (state->src[0]->nb[1] % 16) == 0 &&
                        state->src[2]->type == GGML_TYPE_F32 && state->src[2]->nb[0] == sizeof(float)) {
                        state = hc_prefill_post_vec4(c, state->src[0], state->src[1], state->src[2], GGML_TYPE_F16);
                    } else {
                        state = cuda_cast_vec4(c, state, GGML_TYPE_F16);
                    }
                    ggml_backend_sched_set_tensor_backend(sched, state, devices.fast());
                } else if (state->op == GGML_OP_DSV4_HC_POST && !state->src[3] &&
                           state->src[1]->ne[1] == 4 && (state->src[1]->ne[0] % 4) == 0 &&
                           state->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(state->src[1]) &&
                           state->src[0]->type == GGML_TYPE_F32 && state->src[0]->nb[0] == sizeof(float) &&
                           (state->src[0]->nb[1] % 16) == 0 &&
                           state->src[2]->type == GGML_TYPE_F32 && state->src[2]->nb[0] == sizeof(float)) {
                    state = hc_prefill_post_vec4(c, state->src[0], state->src[1], state->src[2], GGML_TYPE_F32);
                    ggml_backend_sched_set_tensor_backend(sched, state, devices.fast());
                }
                expand(state);
            }
        }
    }
    positions = all_pos;
    snapshot = first_snapshot;
    chunk_index = 0;
    chunk_count = 1;
    n = total;
    return states.back();
}
#endif

} // namespace qwenedge::native
