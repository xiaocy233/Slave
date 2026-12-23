#include "plan.hpp"
#include "dflash_ops.hpp"
#include "dflash_policy.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>

namespace qwenedge::native {

void Plan::hybrid() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    if (!mem.kv_ssd) mask = make_mask(0);
    if (!s.swa.empty())
        swa_mask = make_mask(s.window);
    auto *x = token_rows(target.get("token_embd.weight"));
    Tensor *next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if (pass == Pass::Prefill && mem.metal_batch.active() && n > mem.metal_batch.chunk_rows)
        x = grouped_prefill(x, nullptr);
    else
#endif
    for (int i = 0; i < s.layers; ++i) {
        if (auto *f = mem.layers[i].feature) {
            if (!captured_features.empty()) captured_features[i] = x;
            else expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
        }
        auto *a = next_norm ? next_norm : norm(x, weight(i, "attn_norm.weight"));
        next_norm = nullptr;
        a = s.recurrent[i] ? linear(i, a) : attention(i, a);
        auto *post = weight(i, model.architecture.ffn_norm);
#ifdef QWENEDGE_HAS_METAL
        if (pass == Pass::Verify && model.resident_backbone && devices.gpu && !mem.host_buffer &&
            ggml_is_contiguous(x) && ggml_is_contiguous(a) && post->type == GGML_TYPE_F32) {
            auto *scale =
                i + 1 == s.layers ? model.get("output_norm.weight") : weight(i + 1, "attn_norm.weight");
            if (scale->type == GGML_TYPE_F32) {
                Tensor *post_norm;
                auto *node = metal_add_norm(c, x, a, post, s.eps, x, post_norm);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                auto *branch = ffn(i, post_norm);
                node = metal_add_norm(c, x, branch, scale, s.eps, x, next_norm);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                continue;
            }
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        auto *next_scale = i + 1 == s.layers ? model.get("output_norm.weight") : weight(i + 1, "attn_norm.weight");
        if (pass == Pass::Verify &&
            devices.gpu && !mem.host_buffer && !split && model.gpu_moe &&
            supports_round_norm(s.hidden) && post->type == GGML_TYPE_F32 && next_scale->type == GGML_TYPE_F32) {
            Tensor *post_norm, *shared = nullptr, *scalar = nullptr, *packed = nullptr;
            const bool prequant = n <= 8;
            auto *node = round_add_norm(c, x, a, post, nullptr, nullptr, s.eps, x, post_norm, prequant ? &packed : nullptr);
            if (packed) ggml_q8.emplace(post_norm, packed);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            auto *routed = ffn(i, post_norm, &shared, &scalar);
            node = round_add_norm(c, x, routed, next_scale, shared, scalar, s.eps, x, next_norm, prequant ? &packed : nullptr);
            if (packed) ggml_q8.emplace(next_norm, packed);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            continue;
        }
#endif
        x = ggml_add(c, x, a);
        x = ggml_add(c, x, ffn(i, norm(x, post)));
    }
    x = next_norm ? next_norm : norm(x, model.get("output_norm.weight"));
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
    if (pass == Pass::Prefill || pass == Pass::WarmPrefill)
        x = ggml_view_2d(c, x, s.hidden, 1, x->nb[1], (x->ne[1] - 1) * x->nb[1]);
    if (pass == Pass::Propose || pass == Pass::ProposeScored)
        x = ggml_view_2d(c, x, s.hidden, n - 1, x->nb[1], x->nb[1]);
    auto *logits = mm(target.output_weight(), x);
#ifdef QWENEDGE_HAS_CUDA
    select_proposal_tiles(logits);
#endif
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    if (devices.gpu &&
#ifdef QWENEDGE_HAS_CUDA
        !mem.sample_target &&
#endif
        (pass == Pass::Verify || pass == Pass::Propose || pass == Pass::ProposeScored ||
         (pass == Pass::Prefill && mem.proposal_tiles)) &&
        (target.dense_plane_weights.contains(target.output_weight()) ||
         (target.output_weight()->buffer && !ggml_backend_buffer_is_host(target.output_weight()->buffer)))) {
        if (auto *result = draft_top(c, logits, pass == Pass::ProposeScored, picks, confidence)) {
#ifdef QWENEDGE_HAS_METAL
            auto *partial = result->src[0];
#else
            auto *partial = result->src[1];
#endif
            ggml_backend_sched_set_tensor_backend(sched, partial, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
#ifdef QWENEDGE_HAS_METAL
            if (mem.proposal_tiles && (pass == Pass::Verify || pass == Pass::Prefill)) {
                const int num_tiles = int((logits->ne[0] + 255) / 256);
                if (auto *sel = metal_select_tiles(c, partial, mem.proposal_tile_ema,
                                               num_tiles, int(logits->ne[1]),
                                               int(mem.proposal_tiles->ne[0]), pass == Pass::Prefill)) {
                    ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
                    expand(ggml_cpy(c, sel, mem.proposal_tiles));
                }
            }
#endif
            ggml_set_output(result);
            expand(result);
            if (mem.sample_target) {
                picks = logits;
                ggml_set_output(picks);
            }
            expand(picks);
            if (confidence) expand(confidence);
            return;
        }
    }
#endif
    picks = mem.sample_target ? logits : ggml_argmax(c, logits);
    ggml_set_output(picks);
    expand(picks);
    if (pass == Pass::ProposeScored) {
        auto *probs = ggml_soft_max(c, logits);
        auto *by_token = ggml_reshape_3d(c, probs, 1, logits->ne[0], n - 1);
        confidence = ggml_get_rows(c, by_token, ggml_reshape_2d(c, picks, 1, n - 1));
        ggml_set_output(confidence);
        expand(confidence);
    }
}

} // namespace qwenedge::native
