#include "runtime/performance_policy.hpp"
#include "plan.hpp"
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
    auto *subset = source && s.first_layer ? source->proposal_tiles : nullptr;
    if (s.first_layer && mem.sampler && mem.sampler->rejection) {
        Tensor *scores = nullptr;
        if (subset) {
            auto *packed = round_quantize(c, x);
            scores = vocabulary_subset(c, w, packed, subset, target.mtp_tile_width);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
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
    if (!mem.sample_target && !subset && (!collect || compact_peaks) && devices.gpu && target.canonical_q6 && x->ne[1] <= 8 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[0] == 2048 && dense_q6_weight(w)) {
        auto *packed = round_quantize(c, x);
        auto *picked = vocabulary_argmax(c, w, packed);
        for (auto *node : {packed, picked->src[0], picked})
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        if (compact_peaks) select_proposal_tiles(picked->src[0], target.mtp_tile_width / vocabulary_group_rows);
        return picked;
    }
    if (subset) {
        auto *packed = round_quantize(c, x);
        auto *scores = vocabulary_subset(c, w, packed, subset, target.mtp_tile_width);
        auto *local = ggml_argmax(c, scores);
        auto *global = vocabulary_token(c, local, subset, target.mtp_tile_width);
        for (auto *node : {packed, scores, local, global})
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
            if (auto *sel = metal_select_tiles(c, partial, num_tiles, int(logits->ne[1]),
                                               int(mem.proposal_tiles->ne[0]))) {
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
    Tensor *packed_low = nullptr;
    const bool prefill = rows >= 32 &&
        (pass == Pass::Prefill || pass == Pass::WarmPrefill || pass == Pass::MtpSeed);
    if (!normalized && prefill && devices.gpu && !mem.host_buffer &&
        s.hidden == 2048 && s.hc == 4 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma)) {
        const bool post = inject && x->op == GGML_OP_DSV4_HC_POST && !x->src[3] &&
            ggml_is_contiguous(x->src[1]) && x->src[0]->nb[0] == sizeof(float) && x->src[2]->nb[0] == sizeof(float);
        auto *node = hc_prefill_norm(c, x, gamma, s.eps, normalized, post ? &x : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
    }
    if (!normalized && devices.gpu && rows <= 8 && s.hidden == 2048 && merged && merged->type == GGML_TYPE_Q8_0 &&
        merged->buffer && !ggml_backend_buffer_is_host(merged->buffer) && gamma->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        const bool post = inject && x->op == GGML_OP_DSV4_HC_POST &&
                          !x->src[3] && ggml_is_contiguous(x->src[0]) && ggml_is_contiguous(x->src[1]) &&
                          ggml_is_contiguous(x->src[2]);
        auto *node = hc_norm_q8(c, x, gamma, s.eps, normalized, packed, post ? &x : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
    }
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
            both = (rows <= 8 && merged->ne[0] == 8192) ? hc_q8_down(c, merged, packed)
                                                       : round_q8_product(c, merged, packed);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        }
#endif
        if (!both) both = mm(merged, flattened);
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && (rows <= 8 ||
            (prefill &&
             both->type == GGML_TYPE_F32 && ggml_is_contiguous(both)))) {
            const bool pack = rank % 32 == 0 && rows <= 8;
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
    } else {
        low = ggml_scale(c, mm(w("down"), flattened), 1.f / s.hc);
        if (inject) injection = ggml_scale(c, mm(w("inject"), flattened), 1.f / s.hc);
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
    if (devices.gpu && rows <= 8 && s.hidden == 2048 && s.hc == 4 && up->ne[0] == 256 &&
        up->ne[1] == 8192 && up->type == GGML_TYPE_Q8_0 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up)) {
        auto *a = packed_low ? packed_low : round_quantize(c, lo);
        Tensor *q8 = nullptr;
        const bool pack = name == "hc_ffn" && pass == Pass::Verify && split && split->supports_shared_join(rows);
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
    return ggml_dsv4_hc_post(c, output, residual, inject, nullptr);
}

void Plan::qwen4() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    bool need_dense_mask = false;
    for (int i = 0; i < s.layers; ++i) {
        if (!s.recurrent[i] && (s.swa.empty() || !s.swa[i]) &&
            !(mem.kv_ssd && mem.layers[i].pooled_index_keys) &&
            !(mem.layers[i].index_keys && window > s.index_budget))
            need_dense_mask = true;
    }
    if (need_dense_mask)
        mask = make_mask(0);
    if (!s.swa.empty()) swa_mask = make_mask(s.window);
    auto *emb = token_rows(target.get("token_embd.weight"));
    auto *x = ggml_repeat_4d(c, ggml_reshape_3d(c, emb, s.hidden, 1, n), s.hidden, s.hc, n, 1);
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
        for (int i = 0; i < s.layers; ++i)
            x = qwen4_layer(i, x, ple_emb, ple_pending, next_norm, {n});
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden * s.hc, n, f->nb[1], 0)));
    // Feature taps and MTP history above still see the complete prompt.
    // Only the last prompt position feeds the output head.
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    if (devices.gpu && (pass == Pass::Prefill || pass == Pass::WarmPrefill))
        x = ggml_view_3d(c, x, s.hidden, s.hc, 1, x->nb[1], x->nb[2], (x->ne[2] - 1) * x->nb[2]);
#endif
    auto *output = mix(x, -1, "output_hc", nullptr, next_norm);
    if (output->ne[1] > 1 && (pass == Pass::Prefill || pass == Pass::WarmPrefill))
        output = ggml_view_2d(c, output, s.hidden, 1, output->nb[1], (output->ne[1] - 1) * output->nb[1]);
    picks = qwen4_pick(output);
    ggml_set_output(picks);
    expand(picks);
}

Tensor *Plan::qwen4_layer(int i, Tensor *x, Tensor *ple_emb, Tensor *ple_pending, Tensor *&next_norm, FeatureSpan capture) {
    if (i == s.ple_layer)
        x = ple(i, x, ple_emb ? ple_emb : ple_embedding(x, ple_pending));
    Tensor *inj = nullptr;
    auto *a = mix(x, i, "hc_attn", &inj, next_norm);
    // Qwen4 DFlash2 was trained on the next layer's normalized HC attention mix.
    if (capture.rows && i > 0 && mem.layers[i - 1].feature) {
        auto *f = mem.layers[i - 1].feature;
        if (!captured_features.empty()) {
            captured_features[i - 1] = a;
        } else if (capture.rows > n) {
            // Keep the group's suffix in the existing tap buffer. Each
            // physical chunk contributes only its intersection with it.
            const int first = feature_row_start(capture.rows, int(f->ne[1]));
            const int begin = std::max(first, capture.offset);
            const int count = capture.offset + n - begin;
            if (count > 0) {
                auto *src = ggml_view_2d(c, a, s.hidden, count, a->nb[1], size_t(begin - capture.offset) * a->nb[1]);
                auto *dst = ggml_view_2d(c, f, s.hidden, count, f->nb[1], size_t(begin - first) * f->nb[1]);
                expand(ggml_cpy(c, src, dst));
            }
        } else if (n > f->ne[1]) {
            GGML_ASSERT(pass == Pass::Prefill);
            const int first = feature_row_start(n, int(f->ne[1]));
            auto *tail = ggml_view_2d(c, a, s.hidden, n - first, a->nb[1], size_t(first) * a->nb[1]);
            expand(ggml_cpy(c, tail, f));
        } else expand(ggml_cpy(c, a, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
    }
    next_norm = nullptr;
    auto *attention_result = s.recurrent[i] ? linear(i, a) : attention(i, a);
    x = combine(x, attention_result, inj);
    auto *f = mix(x, i, "hc_ffn", &inj);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && n <= 8 &&
        (target.resident_backbone || (split && split->supports_direct_routed(i, n))) &&
        !active_rows && s.hidden == 2048 && s.hc == 4 && s.used == 8 && ggml_is_contiguous(x)) {
        Tensor *s_down = nullptr, *s_gate = nullptr;
        auto *routed = ffn(i, f, &s_down, &s_gate);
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
    return combine(x, ffn(i, f), inj);
}

} // namespace qwenedge::native
