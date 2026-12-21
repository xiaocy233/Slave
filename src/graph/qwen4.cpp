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
    const bool q8_head = w->type == GGML_TYPE_Q8_0 && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                         ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % 32 == 0;
    if (!mem.sample_target && !subset && (!collect || compact_peaks) && devices.gpu && x->ne[1] <= 8 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) &&
        ((target.canonical_q6 && x->ne[0] == 2048 && dense_q6_weight(w)) || q8_head)) {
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
        (s.hidden == 2048 || s.hidden == 2560) && s.hc == 4 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma)) {
        const bool post = chunk_count == 1 && inject && x->op == GGML_OP_DSV4_HC_POST && !x->src[3] &&
            ggml_is_contiguous(x->src[1]) && x->src[0]->nb[0] == sizeof(float) && x->src[2]->nb[0] == sizeof(float);
        auto *up_chk = w("up");
        const bool full_res_vram = !split || split->resident_slots() >= s.experts;
        const bool use_f16_norm = full_res_vram && pass == Pass::Prefill && rows >= 256 && merged && merged->type == GGML_TYPE_Q8_0 &&
            merged->buffer && !ggml_backend_buffer_is_host(merged->buffer) && ggml_is_contiguous(merged) &&
            (merged->ne[1] % 4) == 0 && up_chk->type == GGML_TYPE_Q8_0 &&
            up_chk->buffer && !ggml_backend_buffer_is_host(up_chk->buffer) && ggml_is_contiguous(up_chk) &&
            supports_fp16_prefill_gemm();
        auto *node = hc_prefill_norm(c, x, gamma, s.eps, normalized, post ? &x : nullptr, use_f16_norm);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
    }
    auto *down_q8 = merged ? merged : (i >= 0 ? w("down") : nullptr);
    if (!normalized && devices.gpu && rows <= 8 && (s.hidden == 2048 || s.hidden == 2560) && down_q8 && down_q8->type == GGML_TYPE_Q8_0 &&
        down_q8->buffer && !ggml_backend_buffer_is_host(down_q8->buffer) && gamma->type == GGML_TYPE_F32 &&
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
            both = (rows <= 8 && (merged->ne[0] == 8192 || merged->ne[0] == 10240)) ? hc_q8_down(c, merged, packed)
                                                       : round_q8_product(c, merged, packed);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        } else if (flattened->type == GGML_TYPE_F16) {
            both = dense_q8_prefill_fp16(c, merged, flattened);
            if (both->view_src) ggml_backend_sched_set_tensor_backend(sched, both->view_src, devices.fast());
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
        auto *down_w = w("down");
        Tensor *raw_down = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        if (packed && rows <= 8 && (down_w->ne[0] == 8192 || down_w->ne[0] == 10240)) {
            raw_down = hc_q8_down(c, down_w, packed);
            ggml_backend_sched_set_tensor_backend(sched, raw_down, devices.fast());
        }
#endif
        low = ggml_scale(c, raw_down ? raw_down : mm(down_w, flattened), 1.f / s.hc);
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
    if ((!split || split->resident_slots() >= s.experts) &&
        devices.gpu && !mem.host_buffer && pass == Pass::Prefill && rows >= 256 && s.hc == 4 &&
        (s.hidden % 4) == 0 && up->ne[1] == s.hidden * 4 && (up->ne[0] % 32) == 0 &&
        up->type == GGML_TYPE_Q8_0 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up) && ggml_is_contiguous(lo) &&
        lo->type == GGML_TYPE_F32 && supports_fp16_prefill_gemm()) {
        auto *out = hc_prefill_mix_fp16(c, up, lo, normalized);
        if (out->view_src) ggml_backend_sched_set_tensor_backend(sched, out->view_src, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (devices.gpu && rows <= 8 && s.hc == 4 &&
        ((s.hidden == 2048 && up->ne[0] == 256 && up->ne[1] == 8192) ||
         (s.hidden == 2560 && up->ne[0] == 320 && up->ne[1] == 10240)) &&
        up->type == GGML_TYPE_Q8_0 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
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
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && pass == Pass::Prefill && chunk_count > 1 &&
        residual->ne[1] == 4 && (residual->ne[0] % 4) == 0 && residual->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(residual) && output->type == GGML_TYPE_F32 && output->nb[0] == sizeof(float) &&
        (output->nb[1] % 16) == 0 && inject->type == GGML_TYPE_F32 && inject->nb[0] == sizeof(float)) {
        auto *out = hc_prefill_post_vec4(c, output, residual, inject);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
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
    use_cuda_grouped = (pass == Pass::Prefill && devices.gpu && n > 2048 && split && split->supports_cuda_grouped_prefill());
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
        auto *mean = ggml_view_2d(c, x, s.hidden, n, x->nb[2], 0);
        for (int b = 1; b < s.hc; ++b)
            mean = ggml_add(c, mean, ggml_view_2d(c, x, s.hidden, n, x->nb[2], size_t(b) * x->nb[1]));
        mean = ggml_scale(c, mean, 1.0f / float(s.hc));
        record_feature(i, mean);
    }
    if (i == s.ple_layer)
        x = ple(i, x, ple_emb ? ple_emb : ple_embedding(x, ple_pending));
    Tensor *inj = nullptr;
    auto *a = mix(x, i, "hc_attn", &inj, next_norm);
    // Qwen4 DFlash2 was trained on the next layer's normalized HC attention mix.
    if (!mem.capture_hc_mean && capture.rows && i > 0 && mem.layers[i - 1].feature) {
        record_feature(i - 1, a);
    }
    next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
    auto emit_kv_pref = [&](int target_ql, Tensor *x_src, bool defer_hide) {
        if (pass != Pass::Verify || tree_verification ||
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
    if (pass == Pass::Verify && i > 0 && emit_deferred_next &&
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
    auto *ffn_out = ffn(i, f);
#ifdef QWENEDGE_HAS_METAL
    if (pending_hide_kv) { expand(pending_hide_kv); pending_hide_kv = nullptr; }
    if (pending_hide_pa) { expand(pending_hide_pa); pending_hide_pa = nullptr; }
#endif
    return combine(x, ffn_out, inj);
}

#ifdef QWENEDGE_HAS_CUDA
Tensor *Plan::cuda_grouped_prefill(Tensor *x, Tensor *ple_emb) {
    const int total = n, step = 2048;
    chunk_count = (total + step - 1) / step;
    const int head_rem = (chunk_count > 1 && (total % step) != 0) ? (total % step) : 0;
    auto *all_pos = positions;
    auto *first_snapshot = snapshot_index();
    continuation = input(GGML_TYPE_I32, 3);
    ggml_backend_sched_set_tensor_backend(sched, continuation, devices.fast());
    auto *zero = ggml_view_1d(c, continuation, 1, 0);
    std::vector<Tensor *> states(chunk_count);
    Tensor *next_norm = nullptr;
    for (int i = 0; i < s.layers; ++i) {
        for (chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
            const int first = head_rem
                ? (chunk_index == 0 ? 0 : head_rem + (chunk_index - 1) * step)
                : (chunk_index * step);
            n = head_rem
                ? (chunk_index == 0 ? head_rem : step)
                : std::min(step, total - first);
            positions = ggml_view_1d(c, all_pos, n, first * sizeof(int32_t));
            snapshot = chunk_index ? zero : first_snapshot;
            auto *&state = states[chunk_index];
            if (!i) {
                auto *emb_chunk_x = ggml_view_2d(c, x, s.hidden, n, x->nb[1], first * x->nb[1]);
                state = ggml_repeat_4d(c, ggml_reshape_3d(c, emb_chunk_x, s.hidden, 1, n), s.hidden, s.hc, n, 1);
            }
            else if (state->type == GGML_TYPE_F16) {
                state = cuda_cast_vec4(c, state, GGML_TYPE_F32);
                ggml_backend_sched_set_tensor_backend(sched, state, devices.fast());
            }
            auto *emb_chunk = (i == s.ple_layer && ple_emb)
                ? ggml_view_2d(c, ple_emb, ple_emb->ne[0], n, ple_emb->nb[1], first * ple_emb->nb[1])
                : nullptr;
            const FeatureSpan capture = FeatureSpan{chunk_index + 1 == chunk_count ? n : 0};
            state = qwen4_layer(i, state, emb_chunk, nullptr, next_norm, capture);
            if (chunk_count >= 2 && i + 1 < s.layers) {
                state = cuda_cast_vec4(c, state, GGML_TYPE_F16);
                ggml_backend_sched_set_tensor_backend(sched, state, devices.fast());
            }
            expand(state);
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
