#include "plan.hpp"
#include "runner.hpp"
#include "dflash_ops.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/dflash.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "cuda_tree.hpp"
#endif
#include "dflash_policy.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/operators.hpp"
#endif

namespace qwenedge::native {
void Plan::commit_tree() {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#ifdef QWENEDGE_HAS_METAL
    tree_commit_control = input(GGML_TYPE_I32, 4 + n);
#endif
    const bool batched = mem.fast_buffer && !mem.host_buffer;
    auto *state_base=batched?static_cast<char *>(ggml_backend_buffer_get_base(mem.fast_buffer.get())):nullptr;
    const size_t state_bytes=batched?ggml_backend_buffer_get_size(mem.fast_buffer.get()):0;
    auto add = [&](Tensor *storage, int kind, int columns, int start = 0, int slots = 0) {
        if(batched && storage->buffer==mem.fast_buffer.get()) {
            const size_t offset=static_cast<char *>(storage->data)-state_base;
            if(offset>state_bytes || ggml_nbytes(storage)>state_bytes-offset)
                throw std::runtime_error("Tree state lies outside its buffer");
            const uint32_t type=storage->type==GGML_TYPE_I8?2:storage->type==GGML_TYPE_F16?1:0;
            for(int col=0;col<columns;col+=256) {
                const uint32_t descriptor[]={uint32_t(offset),uint32_t(uint64_t(offset)>>32),uint32_t(kind),
                    uint32_t(columns),uint32_t(start),uint32_t(slots),type,uint32_t(col)};
                tree_commit_descriptors.insert(tree_commit_descriptors.end(),std::begin(descriptor),std::end(descriptor));
            }
            return;
        }
#ifdef QWENEDGE_HAS_CUDA
        throw std::runtime_error("CUDA tree commit requires a common device state buffer");
#else
        auto *node = metal_tree_commit(c, storage, tree_commit_control, kind, columns, start, slots);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        expand(node);
#endif
    };
    for (int i = 0; i < s.layers; ++i) {
        auto &l = mem.layers[i];
        if (l.k) { add(l.k, 1, int(l.k->ne[0])); add(l.v, 1, int(l.v->ne[0])); }
        if (l.qsa_scales) add(l.qsa_scales, 1, int(l.qsa_scales->ne[0]));
        if (l.conv) add(l.conv, l.conv->ne[1]>mem.slots?4:2, int(l.conv->ne[0]));
        if (l.ple) add(l.ple, 2, int(l.ple->ne[0]));
        if (l.updates) add(l.updates, 3, s.v_groups * (2 * s.state_dim + 4),
                          s.v_groups * s.state_dim * s.state_dim, mem.slots);
        else if (l.recurrent) throw std::runtime_error("Tree verification requires compact GDN records");
        if (l.feature) add(l.feature, 0, int(l.feature->ne[0]));
    }
    if(!tree_commit_descriptors.empty()) {
        auto *storage=ggml_new_tensor_1d(c,GGML_TYPE_I8,state_bytes);
        storage->buffer=mem.fast_buffer.get();storage->data=state_base;
        tree_commit_table=input(GGML_TYPE_I32,8,int(tree_commit_descriptors.size()/8));
#ifdef QWENEDGE_HAS_CUDA
        // Keep the immutable descriptor input live across graph replays.
        ggml_set_output(tree_commit_table);
        auto *node=cuda_tree_commit(c,storage,tree_commit_control,tree_commit_table);
#else
        auto *node=metal_tree_commit_batch(c,storage,tree_commit_control,tree_commit_table);
#endif
        ggml_backend_sched_set_tensor_backend(sched,tree_commit_table,devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
        expand(node);
    }
#ifdef QWENEDGE_HAS_CUDA
    if (mem.tree_tile_peaks) {
        auto *path = ggml_view_1d(c, tree_commit_control, n, 4 * sizeof(int));
        auto *peaks = cuda_tree_path_peaks(c, mem.tree_tile_peaks, path);
        ggml_backend_sched_set_tensor_backend(sched, peaks, devices.fast());
        auto *tiles = ggml_argsort_top_k(c, peaks, mem.proposal_tiles->ne[0]);
        expand(ggml_cpy(c, tiles, mem.proposal_tiles));
    }
#endif
    for(int i=0;i<s.layers;++i) {
        auto &l=mem.layers[i];
        if (l.tree_index_keys) {
            auto *path = ggml_view_1d(c, tree_commit_control, n, 4 * sizeof(int));
            auto *raw = ggml_get_rows(c, l.tree_index_keys, path);
#ifdef QWENEDGE_HAS_CUDA
            auto *update = qsa_cuda_update_index_keys(c, raw, l.index_keys, l.pooled_index_keys,
#else
            auto *update = metal_qsa_update_index_keys(c, raw, l.index_keys, l.pooled_index_keys,
#endif
                weight(i, "indexer.k_norm.weight"), positions, s.ratios[i+s.first_layer], s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, update, devices.fast());
            expand(update);
        }
    }
#else
    throw std::runtime_error("Tree commit requires a GPU");
#endif
}
void Runner::commit_tree(int pos, std::span<const int> path, Runner *draft) {
    if (path.empty() || path.front() != 0 || path.size() > 8)
        throw std::invalid_argument("Invalid tree acceptance path");
    for (size_t i = 1; i < path.size(); ++i)
        if (path[i] <= path[i - 1] || path[i] >= int(memory.tree_result.size) ||
            memory.tree_result.rows[path[i]].parent != path[i-1])
            throw std::invalid_argument("Acceptance path is not a connected tree path");
    run(Pass::CommitTree, pos, 0, path, nullptr, draft);
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    memory.update_rows = int(path.size());
#endif
    for (size_t i = 0; i < path.size() && !memory.token_history.empty(); ++i)
        memory.token_history[pos+i] = int(memory.tree_result.tokens[path[i]]);
}
void Plan::dflash2() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    auto *x = token_rows(target.get("token_embd.weight"));
    if (auto *mask_embedding = model.find("mask_embd.weight")) {
        auto *anchor = ggml_view_2d(c, x, s.hidden, 1, x->nb[1], 0);
        x = ggml_concat(c, anchor, ggml_repeat_4d(c, mask_embedding, s.hidden, n - 1, 1, 1), 1);
    }
    const int span = (std::min(window, s.window - 1 + n) + 63) / 64 * 64;
    bool cuda_ring = false;
#ifdef QWENEDGE_HAS_CUDA
    cuda_ring = devices.gpu && s.head_dim == 128 && n <= 8 && s.kv_heads > 0 &&
                (s.heads % s.kv_heads) == 0 && (s.heads / s.kv_heads) <= 16;
#endif
    auto *visible = cuda_ring ? nullptr : dflash_mask(c, positions, span, s.window, s.draft_causal);
    for (int i = 0; i < s.layers; ++i) {
        auto *normed = norm(x, weight(i, "attn_norm.weight"));
        auto *dynamic = project(i, "attention_conv.weight", normed);
        auto *base = weight(i, "attention_conv.base_kernel");
        auto *input = dflash_conv(c, normed, dynamic, base, x, false);
        bool vector_gather = false;
#ifdef QWENEDGE_HAS_METAL
        vector_gather = devices.gpu && n == 5 && !tree_proposal && source && source->metal_batch.fp16_kernels &&
                     s.window == 2048 && s.head_dim == 128 &&
                     s.heads == 16 && s.kv_heads == 2;
#endif
        const bool strided = devices.gpu && (n == 8 || vector_gather || cuda_ring);
        // The joined projection already holds Q/K/V in each token row.
        // RMS normalization accepts a row stride, and ring packing can read
        // V in place; copying each projection adds no useful computation.
        auto heads = [&](const char *name, int count) {
            auto *full = project(i, name, input, !strided);
            return ggml_view_3d(c, full, s.head_dim, count, n,
                                s.head_dim * sizeof(float), full->nb[1], 0);
        };
        auto *q = rope(norm(heads("attn_q.weight", s.heads), weight(i, "attn_q_norm.weight")));
        auto *k = rope(norm(heads("attn_k.weight", s.kv_heads), weight(i, "attn_k_norm.weight")));
        auto *v = project(i, "attn_v.weight", input, !strided);
        Tensor *attn = nullptr;
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && s.draft_causal && s.window == 2048) {
            attn = metal_dflash_attention(c, q, k, v, mem.layers[i].k, mem.layers[i].v, positions);
            if (attn) ggml_backend_sched_set_tensor_backend(sched, attn->view_src, devices.fast());
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (cuda_ring) {
            attn = cuda_dflash_attention(c, q, k, v, mem.layers[i].k, mem.layers[i].v, positions,
                                         s.window, s.draft_causal);
            if (attn) ggml_backend_sched_set_tensor_backend(sched, attn->view_src, devices.fast());
        }
#endif
        if (!attn) {
            if (!visible) visible = dflash_mask(c, positions, span, s.window, s.draft_causal);
            // RoPE already materializes K. Keep its original FP32 values
            // and the same FP16 gather and FP32 attention accumulation.
            auto *current_k = vector_gather && ggml_is_contiguous(k)
                                ? ggml_reshape_2d(c, k, s.head_dim * s.kv_heads, n)
                                : ggml_cont_2d(c, k, s.head_dim * s.kv_heads, n);
            k = dflash_gather_kv(c, mem.layers[i].k, current_k, positions, span, s.window);
            v = dflash_gather_kv(c, mem.layers[i].v, ggml_is_contiguous(v) ? v : ggml_cont(c, v), positions, span, s.window);
            if (vector_gather) k->op_params[12] = v->op_params[12] = 1;
            k = ggml_reshape_3d(c, k, s.head_dim, s.kv_heads, span);
            v = ggml_reshape_3d(c, v, s.head_dim, s.kv_heads, span);
            attn = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3),
                ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), visible,
                1.f / std::sqrt(float(s.head_dim)), 0, 0);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
        }
        auto *branch = project(i, "attn_output.weight", ggml_reshape_2d(c, attn, s.head_dim * s.heads, n));
        x = dflash_conv(c, branch, dynamic, base, x, true);
        normed = norm(x, weight(i, "ffn_norm.weight"));
        dynamic = project(i, "mlp_conv.weight", normed);
        base = weight(i, "mlp_conv.base_kernel");
        input = dflash_conv(c, normed, dynamic, base, x, false);
        branch = ffn(i, input);
        x = dflash_conv(c, branch, dynamic, base, x, true);
        if (mem.psi_z[0] && i < 5 && n <= 8 && (pass == Pass::Propose || pass == Pass::ProposeScored)) {
            auto *dst = ggml_view_2d(c, mem.psi_z[i], s.hidden, n, mem.psi_z[i]->nb[1], 0);
            auto *cp = ggml_cpy(c, x, dst);
            ggml_backend_sched_set_tensor_backend(sched, cp, devices.fast());
            expand(cp);
        }
    }
    x = norm(x, model.get("output_norm.weight"));
    x = ggml_view_2d(c, x, s.hidden, n - 1, x->nb[1], x->nb[1]);
    auto *head = target.output_weight();
    Tensor *logits = nullptr;
    Tensor *candidate_ids = nullptr;
    int candidate_count = model.dflash_vocab_size();
#ifdef QWENEDGE_HAS_CUDA
    Tensor *partial = nullptr;
    const bool use_fused_top16 =
        devices.gpu && !(source && source->proposal_tiles) &&
        !(source && source->sample_target) && !(mem.sampler && mem.sampler->rejection) &&
        !dflash_subset && head->ne[1] == model.dflash_vocab_size() &&
        dense_vocabulary_top16_supported(head, n - 1);
    if (use_fused_top16) {
        q80p_ensure_repacked(head);
        Tensor *inp = round_quantize(c, x);
        partial = dense_vocabulary_top16(c, head, inp);
        ggml_backend_sched_set_tensor_backend(sched, inp, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, partial, devices.fast());
    } else if (auto *tiles = source ? source->proposal_tiles : nullptr) {
        // Use the target's latest MTP vocabulary tiles, refreshed after prefill
        // and verification. Expand on device on every replay, never on the host.
        candidate_ids = vocabulary_tile_ids(c, tiles, target.mtp_tile_width);
        candidate_count = int(candidate_ids->ne[0]);
        Tensor *inp = (head->type == GGML_TYPE_BF16) ? (ggml_is_contiguous(x) ? x : ggml_cont(c, x)) : round_quantize(c, x);
        logits = dense_indexed_vocabulary(c, head, inp, candidate_ids, target.mtp_tile_width);
        ggml_backend_sched_set_tensor_backend(sched, candidate_ids, devices.fast());
        if (inp != x) ggml_backend_sched_set_tensor_backend(sched, inp, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, logits, devices.fast());
    } else
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && source && source->proposal_tiles && target.mtp_tile_width == 256) {
        if (auto it = target.dense_plane_weights.find(head);
            it != target.dense_plane_weights.end() &&
            (head->type == GGML_TYPE_Q6_K || head->type == GGML_TYPE_Q8_0)) {
            if (auto *tiled_logits = metal_dense_project_planes_tiles(
                    c, it->second, x, head->type, int(head->ne[1]), source->proposal_tiles, target.mtp_tile_width)) {
                candidate_ids = source->proposal_tiles;
                candidate_count = int(source->proposal_tiles->ne[0]) * target.mtp_tile_width;
                logits = tiled_logits;
                ggml_backend_sched_set_tensor_backend(sched, logits->src[1], devices.fast());
                ggml_backend_sched_set_tensor_backend(sched, logits, devices.fast());
            }
        }
    }
    if (!logits) {
        if (dflash_subset) {
            candidate_count = DFlashVocabulary::columns;
            GGML_ASSERT(head->ne[1] == DFlashVocabulary::vocabulary);
            auto *leading = ggml_view_2d(c, head, head->ne[0], DFlashVocabulary::leading, head->nb[1], 0);
            auto *trailing = ggml_view_2d(c, head, head->ne[0], head->ne[1] - DFlashVocabulary::trailing,
                                         head->nb[1], DFlashVocabulary::trailing * head->nb[1]);
            logits = ggml_concat(c, mm(leading, x), mm(trailing, x), 0);
        } else {
            logits = mm(head, x);
        }
    }
#else
    if (dflash_subset) {
        candidate_count = DFlashVocabulary::columns;
        GGML_ASSERT(head->ne[1] == DFlashVocabulary::vocabulary);
        auto *leading = ggml_view_2d(c, head, head->ne[0], DFlashVocabulary::leading, head->nb[1], 0);
        auto *trailing = ggml_view_2d(c, head, head->ne[0], head->ne[1] - DFlashVocabulary::trailing,
                                     head->nb[1], DFlashVocabulary::trailing * head->nb[1]);
        logits = ggml_concat(c, mm(leading, x), mm(trailing, x), 0);
    } else {
        logits = mm(head, x);
    }
#endif
    auto *hidden = mm(model.get("selector.weight"), x);
#ifndef QWENEDGE_HAS_CUDA
    if (tree_proposal) {
        GGML_ASSERT(n >= 2 && n <= int(QWENEDGE_DFLASH_QUERY_ROWS));
        tree_config = input(GGML_TYPE_I32, sizeof(DFlashTreeRequest) / 4);
        auto *selected = dflash_tree(c, logits, hidden, model.get("selector.predecessor"),
                                     model.get("selector.successor"), tree_config, candidate_ids);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        picks = ggml_view_1d(c, selected, sizeof(DFlashTreeResult) / 4, 0);
        ggml_set_output(picks);
        expand(picks);
        return;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (!partial) partial = dflash_candidates(c, logits, candidate_count, 64, candidate_ids, candidate_ids ? false : dflash_subset);
#else
    auto *partial = dflash_candidates(c, logits, candidate_count, 64, candidate_ids, candidate_ids ? false : dflash_subset);
#endif
    auto *selected = dflash_select(c, partial, hidden, model.get("selector.predecessor"), model.get("selector.successor"),
        ids, model.dflash_vocab_size(), model.real(model.architecture.key("logit_softcap"), 0), picks, confidence,
        model.mapped_dflash_codebooks.get());
#ifdef QWENEDGE_HAS_METAL
    // The GPU selector reserves seven independent position lists.
    const bool parallel_select = source && source->metal_batch.fp16_kernels && n >= 2 && n <= 8;
    partial->op_params[12] = selected->op_params[12] = int(parallel_select);
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (tree_proposal) {
        GGML_ASSERT(n >= 2 && n <= int(QWENEDGE_DFLASH_QUERY_ROWS));
        // The device scratch ends with the top IDs and transition scores.
        selected->op_params[14] = 1;
        const size_t words = cuda_lattice_words(n - 1);
        GGML_ASSERT(ggml_nbytes(selected) >= words * sizeof(int32_t));
        picks = ggml_view_1d(c, selected, words, ggml_nbytes(selected) - words * sizeof(int32_t));
        confidence = nullptr;
    } else if (mem.sampler && mem.sampler->rejection) {
        // Preserve the conditional edge logits. A sampled walk replaces
        // selector_walk and writes the exact per-step proposal law on device.
        static_assert(proposal_support == QWENEDGE_DFLASH_CANDIDATES);
        selected->op_params[14] = 1;
        auto *sampled = cuda_sample_dflash(c, selected, sampling_input(), mem.sampler->probabilities, n - 1);
        ggml_backend_sched_set_tensor_backend(sched, sampled, devices.fast());
        picks = ggml_view_1d(c, sampled, n - 1, 0);
        confidence = ggml_view_1d(c, sampled, n - 1, (n - 1) * sizeof(int));
        confidence->type = GGML_TYPE_F32;
    }
#else
    (void)selected;
#endif
    ggml_set_output(picks);
    expand(picks);
}
} // namespace qwenedge::native
