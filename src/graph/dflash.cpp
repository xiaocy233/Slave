#include "graph.hpp"
#include "dflash_ops.hpp"
#ifdef SLAVE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#endif
#include <algorithm>
#include <cmath>

namespace slave::native {
void Plan::dflash2() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    auto *x = token_rows(target.get("token_embd.weight"));
    if (auto *mask_embedding = model.find("mask_embd.weight")) {
        auto *anchor = ggml_view_2d(c, x, s.hidden, 1, x->nb[1], 0);
        x = ggml_concat(c, anchor, ggml_repeat_4d(c, mask_embedding, s.hidden, n - 1, 1, 1), 1);
    }
    const int span = (std::min(window, s.window - 1 + n) + 63) / 64 * 64;
    auto *visible = dflash_mask(c, positions, span, s.window, s.draft_causal);
    for (int i = 0; i < s.layers; ++i) {
        auto *normed = norm(x, weight(i, "attn_norm.weight"));
        auto *dynamic = project(i, "attention_conv.weight", normed);
        auto *base = weight(i, "attention_conv.base_kernel");
        auto *input = dflash_conv(c, normed, dynamic, base, x, false);
        auto *q = rope(norm(ggml_reshape_3d(c, project(i, "attn_q.weight", input), s.head_dim, s.heads, n), weight(i, "attn_q_norm.weight")));
        auto *k = rope(norm(ggml_reshape_3d(c, project(i, "attn_k.weight", input), s.head_dim, s.kv_heads, n), weight(i, "attn_k_norm.weight")));
        auto *v = project(i, "attn_v.weight", input);
        k = dflash_gather_kv(c, mem.layers[i].k, ggml_cont_2d(c, k, s.head_dim * s.kv_heads, n), positions, span, s.window);
        v = dflash_gather_kv(c, mem.layers[i].v, v, positions, span, s.window);
        k = ggml_reshape_3d(c, k, s.head_dim, s.kv_heads, span);
        v = ggml_reshape_3d(c, v, s.head_dim, s.kv_heads, span);
        auto *attn = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3),
            ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), visible,
            1.f / std::sqrt(float(s.head_dim)), 0, 0);
        ggml_prec_set_acc(attn, GGML_PREC_F32);
        auto *branch = project(i, "attn_output.weight", ggml_reshape_2d(c, attn, s.head_dim * s.heads, n));
        x = dflash_conv(c, branch, dynamic, base, x, true);
        normed = norm(x, weight(i, "ffn_norm.weight"));
        dynamic = project(i, "mlp_conv.weight", normed);
        base = weight(i, "mlp_conv.base_kernel");
        input = dflash_conv(c, normed, dynamic, base, x, false);
        branch = ffn(i, input);
        x = dflash_conv(c, branch, dynamic, base, x, true);
    }
    x = norm(x, model.get("output_norm.weight"));
    x = ggml_view_2d(c, x, s.hidden, n - 1, x->nb[1], x->nb[1]);
    auto *head = target.output_weight();
    Tensor *logits = nullptr;
    Tensor *candidate_ids = nullptr;
    int candidate_count = model.number("dflash2.vocab_size");
#ifdef SLAVE_HAS_CUDA
    if (auto *tiles = source ? source->proposal_tiles : nullptr) {
        // Use the target's latest MTP vocabulary tiles, refreshed after prefill
        // and verification. Expand on device on every replay, never on the host.
        candidate_ids = vocabulary_tile_ids(c, tiles, target.mtp_tile_width);
        candidate_count = int(candidate_ids->ne[0]);
        auto *packed = round_quantize(c, x);
        logits = dense_indexed_vocabulary(c, head, packed, candidate_ids, target.mtp_tile_width);
        ggml_backend_sched_set_tensor_backend(sched, candidate_ids, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, logits, devices.fast());
    } else
#endif
        logits = mm(head, x);
    auto *hidden = mm(model.get("selector.weight"), x);
    auto *partial = dflash_candidates(c, logits, candidate_count, 64, candidate_ids);
    dflash_select(c, partial, hidden, model.get("selector.predecessor"), model.get("selector.successor"),
        ids, model.number("dflash2.vocab_size"), model.real("dflash2.logit_softcap", 0), picks, confidence,
        model.mapped_dflash_codebooks.get());
    ggml_set_output(picks);
    expand(picks);
    if (pass == Pass::ProposeScored) { ggml_set_output(confidence); expand(confidence); }
}
} // namespace slave::native
