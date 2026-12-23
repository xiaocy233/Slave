#include "plan.hpp"
#include "dflash_ops.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "backend/cuda/prefill_ops.hpp"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>

namespace qwenedge::native {

Tensor *Plan::cache(Tensor *store, Tensor *x) {
    auto *rows = ggml_reshape_2d(c, x, s.head_dim * s.kv_heads, n);
    auto *indices = model.architecture.dflash2() ? dflash_positions(c, positions, int(store->ne[1])) :
                    tree_verification ? physical_positions : positions;
    auto *updated = ggml_set_rows(c, store, rows, indices);
    expand(updated);
    if (model.architecture.dflash2()) return updated;
    return ggml_view_3d(c, updated, s.head_dim, s.kv_heads, window,
                        ggml_row_size(store->type, s.head_dim), store->nb[1], 0);
}
Tensor *Plan::cache_q8(int i, Tensor *k, Tensor *v) {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    auto &l = mem.layers[i];
    auto *rows = tree_verification ? physical_positions : positions;
#ifdef QWENEDGE_HAS_CUDA
    auto *updated = cuda_qsa_cache_q8(c, k, v, rows, l.k, l.v, l.qsa_scales,
                                      pass == Pass::MtpSeed ? 0 : window);
#else
    auto *updated = metal_qsa_cache_q8(c, k, v, rows, l.k, l.v, l.qsa_scales);
#endif
    ggml_backend_sched_set_tensor_backend(sched, updated, devices.fast());
    expand(updated);
    return updated;
#else
    throw std::runtime_error("Q8 QSA KV requires CUDA or Metal");
#endif
}
Tensor *Plan::attention(int i, Tensor *x) {
    bool shared_qsa = bool(mem.kv_ssd);
#ifdef QWENEDGE_HAS_METAL
    shared_qsa |= mem.metal_batch.fp16_kernels && window > s.index_budget &&
                  (pass == Pass::Prefill || pass == Pass::Verify);
#endif
    if (shared_qsa && mem.layers[i].pooled_index_keys)
        return attention_qsa(i, x);
    const bool gated = model.architecture.gated_query;
    bool packed_gate = false;
#ifdef QWENEDGE_HAS_CUDA
    if (s.hc > 1 && devices.gpu && pass == Pass::Verify && n <= 8)
        packed_gate = gated && weight(i, "attn_output.weight")->type == GGML_TYPE_Q8_0 && !dense_int8_eligible(weight(i, "attn_output.weight"));
#endif
#ifdef QWENEDGE_HAS_CUDA
    const int qsa_ratio_hi = s.qsa_ratio(i);
    const bool cuda_quant_kv_hi = mem.layers[i].kv_format != QsaKvFormat::F16;
    const bool cuda_sparse_ok_hi = devices.gpu && (!tree_verification || (tree_rows && mem.layers[i].tree_index_keys)) &&
        (mem.layers[i].pooled_index_keys || cuda_quant_kv_hi) && qsa_ratio_hi > 0 &&
        s.head_dim == 256 && (s.heads == 8 * s.kv_heads || s.heads == 12 * s.kv_heads) &&
        !mem.layers[i].qsa_scales &&
        !(mem.host_buffer && mem.layers[i].k && mem.layers[i].k->buffer == mem.host_buffer.get());
    Tensor *sel_ids_hi = nullptr;
    if (cuda_sparse_ok_hi && (mem.layers[i].uses_mapped_kv || cuda_quant_kv_hi || window > s.index_budget) &&
        pass == Pass::Verify && n >= 1 && n <= 8 && window > s.index_budget &&
        mem.layers[i].index_keys && mem.layers[i].pooled_index_keys &&
        mem.layers[i].index_keys->type == GGML_TYPE_F16 &&
        (mem.layers[i].pooled_index_keys->type == GGML_TYPE_F16 || mem.layers[i].pooled_index_keys->type == GGML_TYPE_I8) &&
        qsa_ratio_hi == 4 && s.index_dim == 128 && s.index_heads == 4 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && (x->ne[0] & 7) == 0) {
        auto *w_ik = weight(i, "indexer.k_proj.weight");
        auto *w_iq = weight(i, "indexer.q_proj.weight");
        auto *w_ik_n = weight(i, "indexer.k_norm.weight");
        auto *w_iq_n = weight(i, "indexer.q_norm.weight");
        if (w_ik && w_iq && w_ik_n && w_iq_n &&
            w_ik->type == GGML_TYPE_BF16 && w_iq->type == GGML_TYPE_BF16 &&
            w_ik_n->type == GGML_TYPE_F32 && w_iq_n->type == GGML_TYPE_F32 &&
            w_ik->ne[0] == x->ne[0] && w_iq->ne[0] == x->ne[0] &&
            w_ik->ne[1] == 128 && w_iq->ne[1] == 512 &&
            !ggml_backend_buffer_is_host(w_ik->buffer) && !ggml_backend_buffer_is_host(w_iq->buffer)) {
            const int groups = (window + qsa_ratio_hi - 1) / qsa_ratio_hi;
            sel_ids_hi = qsa_cuda_index_select_hi(
                c, devices.fast(), x, w_ik, w_ik_n, w_iq, w_iq_n,
                mem.layers[i].index_keys, mem.layers[i].pooled_index_keys, positions,
                groups, s.index_heads, qsa_ratio_hi, s.index_budget / qsa_ratio_hi,
                s.rot, s.eps, s.base,
                (!tree_verification && pass == Pass::Verify) ? active_rows : nullptr,
                tree_verification ? tree_rows : nullptr,
                tree_verification ? mem.layers[i].tree_index_keys : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, sel_ids_hi->view_src, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, sel_ids_hi, devices.fast());
            expand(sel_ids_hi);
        }
    }
#endif
    const bool q_need_cont = !packed_gate
#ifdef QWENEDGE_HAS_METAL
        && !(pass == Pass::Prefill || pass == Pass::WarmPrefill)
#endif
#ifdef QWENEDGE_HAS_CUDA
        && false
#endif
        ;
    auto *full = project(i, "attn_q.weight", x, q_need_cont);
    const size_t stride = s.head_dim * full->nb[0] * (gated ? 2 : 1);
    auto *q = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], 0);
    q = rope(norm(q, weight(i, "attn_q_norm.weight")));
    auto *kp = project(i, "attn_k.weight", x, false);
    auto *k = ggml_view_3d(c, kp, s.head_dim, s.kv_heads, n, s.head_dim * kp->nb[0], kp->nb[1], 0);
    auto *v = ggml_reshape_3d(c, project(i, "attn_v.weight", x), s.head_dim, s.kv_heads, n);
    k = rope(norm(k, weight(i, "attn_k_norm.weight")));
#ifdef QWENEDGE_HAS_METAL
    if (mem.kv_ssd && model.architecture.graph == BlockGraph::Hybrid) {
        auto *a = metal_ssd_attention(i, q, k, v, nullptr);
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (gated) {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
        return project(i, "attn_output.weight", a);
    }
    if (mem.layers[i].qsa_scales) {
        auto &l = mem.layers[i];
        auto *dependency = cache_q8(i, k, v);
        Tensor *index_dep = l.index_keys ? store_index_keys(i, x) : nullptr;
        auto *selected = window > s.index_budget
            ? qsa_select(i, x, index_dep)
            : metal_qsa_dense_cells(c, positions, tree_rows, window);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        auto *keys = ggml_view_3d(c, l.k, s.head_dim, s.kv_heads, window, s.head_dim, l.k->nb[1], 0);
        auto *values = ggml_view_3d(c, l.v, s.head_dim, s.kv_heads, window, s.head_dim, l.v->nb[1], 0);
        auto *a = metal_qsa_sparse_attn(c, q, keys, values, selected,
            1.f / std::sqrt(float(s.head_dim)), prefill_scratch, l.qsa_scales, dependency);
        if (a->op_params[6] == SM_QSA_SPARSE_ATTN_REDUCE)
            ggml_backend_sched_set_tensor_backend(sched, a->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (gated) {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
        return project(i, "attn_output.weight", a);
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    const int qsa_ratio_cuda = s.qsa_ratio(i);
    const bool cuda_quant_kv = mem.layers[i].kv_format != QsaKvFormat::F16;
    const bool cuda_sparse_ok = devices.gpu &&
        (mem.layers[i].pooled_index_keys || cuda_quant_kv) && qsa_ratio_cuda > 0 &&
        s.head_dim == 256 && (s.heads == 8 * s.kv_heads || s.heads == 12 * s.kv_heads) &&
        !mem.layers[i].qsa_scales &&
        !(mem.host_buffer && mem.layers[i].k && mem.layers[i].k->buffer == mem.host_buffer.get());
    if (cuda_sparse_ok && (mem.layers[i].uses_mapped_kv || cuda_quant_kv || window > s.index_budget)) {
        Tensor *kv_pos = tree_verification ? physical_positions : positions;
        Tensor *k_dep = nullptr, *v_dep = nullptr;
        if (mem.layers[i].uses_mapped_kv) {
            const bool write_hot_direct = mem.layers[i].k_gpu_hot != nullptr &&
                mem.layers[i].gpu_hot_cells > 32 && window <= mem.layers[i].gpu_hot_cells - 32;
            k_dep = qsa_cuda_write_kv_mapped(c, k, v, kv_pos,
                mem.layers[i].k_mapped_dev, mem.layers[i].v_mapped_dev, s.kv_heads * s.head_dim,
                write_hot_direct ? mem.layers[i].k_gpu_hot : nullptr,
                write_hot_direct ? mem.layers[i].v_gpu_hot : nullptr,
                mem.layers[i].kv_format);
            ggml_backend_sched_set_tensor_backend(sched, k_dep, devices.fast());
            expand(k_dep);
        } else if (cuda_quant_kv) {
            k_dep = qsa_cuda_write_kv_mapped(c, k, v, kv_pos,
                nullptr, nullptr, s.kv_heads * s.head_dim,
                mem.layers[i].k, mem.layers[i].v, mem.layers[i].kv_format);
            ggml_backend_sched_set_tensor_backend(sched, k_dep, devices.fast());
            expand(k_dep);
        } else {
            k_dep = cache(mem.layers[i].k, k);
            v_dep = cache(mem.layers[i].v, v);
        }
        Tensor *idx_dep = (!sel_ids_hi && mem.layers[i].index_keys) ? store_index_keys(i, x) : nullptr;
        Tensor *sel_ids = sel_ids_hi ? sel_ids_hi : (window > s.index_budget ? qsa_select(i, x, idx_dep) : nullptr);
        if (tree_verification && !sel_ids) {
            sel_ids = cuda_tree_dense_cells(c, positions, tree_rows, window);
            ggml_backend_sched_set_tensor_backend(sched, sel_ids, devices.fast());
        }
        const bool fuse_qsa_gate = gated && !packed_gate && devices.gpu && !mem.host_buffer &&
            full->type == GGML_TYPE_F32 && full->nb[0] == sizeof(float) &&
            (s.head_dim % 4) == 0 && (full->nb[1] % 16) == 0 &&
            stride == size_t(s.head_dim) * 2 * sizeof(float);
        auto *a = qsa_cuda_sparse_attn(c, q, k_dep, v_dep, sel_ids, kv_pos,
            mem.layers[i].k_mapped_dev, mem.layers[i].v_mapped_dev,
            s.kv_heads, s.head_dim, window, 1.f / std::sqrt(float(s.head_dim)),
            mem.layers[i].k_gpu_hot, mem.layers[i].v_gpu_hot, mem.layers[i].kv_format,
            fuse_qsa_gate ? full : nullptr, sel_ids_hi != nullptr,
            pass == Pass::Verify ? active_rows : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, a->view_src, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (packed_gate && ggml_is_contiguous(a) && a->ne[0] % 128 == 0 && full->nb[0] == sizeof(float)) {
            auto *w = weight(i, "attn_output.weight");
            auto *q8 = attention_gate_q8(c, a, full, s.head_dim);
            const bool small_q8 = n >= 2 && n <= 8 &&
                size_t(n) * size_t(w->ne[0] / 32) * 36 <= 49152 && w->ne[1] <= 16384;
            auto *out = small_q8 ? dense_q8_rows(c, w, q8) : round_q8_product(c, w, q8);
            ggml_backend_sched_set_tensor_backend(sched, q8, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
        if (gated && !fuse_qsa_gate) {
            if (devices.gpu && !mem.host_buffer && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
                full->type == GGML_TYPE_F32 && full->nb[0] == sizeof(float) &&
                (s.head_dim % 4) == 0 && (full->nb[1] % 16) == 0 && stride == size_t(s.head_dim) * 2 * sizeof(float)) {
                a = cuda_attn_gate_mul_vec4(c, a, full, s.head_dim, s.heads);
                ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
            } else {
                auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
                a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
            }
        }
        return project(i, "attn_output.weight", a);
    }
    if (mem.layers[i].qsa_scales) {
        auto *kv = cache_q8(i, k, v);
        k = ggml_view_3d(c, kv, s.head_dim, s.kv_heads, window, kv->nb[1], kv->nb[2], 0);
        v = ggml_view_3d(c, kv, s.head_dim, s.kv_heads, window, kv->nb[1], kv->nb[2], kv->nb[3]);
    } else
#endif
    {
        k = cache(mem.layers[i].k, k);
        v = cache(mem.layers[i].v, v);
    }
    const bool cpu = mem.host_buffer && mem.layers[i].k->buffer == mem.host_buffer.get();
    const int qsa_ratio = s.qsa_ratio(i);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !cpu && mem.layers[i].pooled_index_keys && qsa_ratio > 0 &&
        window > s.index_budget && s.head_dim == 256 && s.kv_heads >= 1 &&
        s.heads % s.kv_heads == 0 && (s.heads / s.kv_heads) <= 16) {
        auto *idx_dep = store_index_keys(i, x);
        auto *sel_ids = qsa_select(i, x, idx_dep);
        Tensor *a = nullptr;
        if (n >= 256 && window <= 2048) {
            auto *visible = metal_qsa_selected_mask(c, sel_ids, window);
            ggml_backend_sched_set_tensor_backend(sched, visible, devices.fast());
            a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3),
                ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), visible,
                1.f / std::sqrt(float(s.head_dim)), 0, 0);
        } else a = metal_qsa_sparse_attn(c, q, k, v, sel_ids, 1.f / std::sqrt(float(s.head_dim)), prefill_scratch);
        if (a->op == GGML_OP_CUSTOM && a->op_params[6] == SM_QSA_SPARSE_ATTN_REDUCE)
            ggml_backend_sched_set_tensor_backend(sched, a->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (gated) {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
        return project(i, "attn_output.weight", a);
    }
#endif
    auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    auto *allowed = !s.swa.empty() && s.swa[i] ? swa_mask : mask;
    if (mem.layers[i].index_keys)
        allowed = qsa(i, x);
    const int32_t sparse_kv_max = (qsa_ratio > 0 && window > s.index_budget) ? (s.index_budget + qsa_ratio) : 0;
    auto *keys = perm(k), *values = perm(v);
    auto attend = [&](Tensor *query, Tensor *visible) {
        auto *result = ggml_flash_attn_ext(c, perm(query), keys, values, visible,
                                           1.f / std::sqrt(float(s.head_dim)), 0, 0);
        if (sparse_kv_max > 0)
            result->op_params[4] = sparse_kv_max;
        if (cpu)
            ggml_backend_sched_set_tensor_backend(sched, result, devices.cpu.get());
        return result;
    };
    Tensor *a = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (independent_queries < 0 && pass == Pass::Verify && devices.gpu && model.gpu_moe)
        independent_queries = independent_query_group(window, s.head_dim, s.heads, s.kv_heads);
    const int qsa_batch = (pass == Pass::Verify && devices.gpu && !cpu && mem.layers[i].index_keys &&
                           window % 256 == 0 && s.heads % s.kv_heads == 0 && (s.heads / s.kv_heads) >= 2) ? n : 1;
#else
    const int qsa_batch = 1;
#endif
    // Stream-K partitions a batched query by its physical row. Give each
    // tree branch the same reduction geometry regardless of sibling order.
    const int batch_group = tree_verification ? 1 : (mem.layers[i].index_keys ? qsa_batch : independent_queries);
    if (pass == Pass::Verify && devices.gpu && !cpu && n > 1 &&
        ggml_is_contiguous(allowed) && batch_group > 1) {
        // Schedule independent single-query sequences together. Each sequence
        // reads the same persistent KV addresses and has its own causal mask.
        auto broadcast_cache = [&](Tensor *t, int count) {
            auto *alias = ggml_view_tensor(c, t);
            alias->ne[3] = count;
            alias->nb[3] = 0;
            return alias;
        };
        for (int start = 0; start < n; start += batch_group) {
            const int count = std::min(batch_group, n - start);
            auto *qs = ggml_view_4d(c, q, s.head_dim, 1, s.heads, count,
                                    q->nb[1], q->nb[1], q->nb[2], start * q->nb[2]);
            auto *visible = ggml_view_4d(c, allowed, window, 1, 1, count, allowed->nb[1], allowed->nb[1],
                                         allowed->nb[1], start * allowed->nb[1]);
            auto *part = ggml_flash_attn_ext(c, qs, broadcast_cache(keys, count), broadcast_cache(values, count),
                                             visible, 1.f / std::sqrt(float(s.head_dim)), 0, 0);
            if (sparse_kv_max > 0)
                part->op_params[4] = sparse_kv_max;
            a = a ? ggml_concat(c, a, part, 3) : part;
        }
    } else if (pass == Pass::Verify && devices.gpu && !cpu && n > 1
#ifdef QWENEDGE_HAS_METAL
               && !(s.hc > 1)
#endif
    ) {
        // Each causal row uses the serial query geometry against the same KV cache.
        for (int row = 0; row < n; ++row) {
            auto *query = ggml_view_3d(c, q, q->ne[0], q->ne[1], 1, q->nb[1], q->nb[2], row * q->nb[2]);
            auto *visible = ggml_view_2d(c, allowed, window, 1, allowed->nb[1], row * allowed->nb[1]);
            auto *one = attend(query, visible);
            a = a ? ggml_concat(c, a, one, 2) : one;
        }
    } else
        a = attend(q, allowed);
    a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
#ifdef QWENEDGE_HAS_CUDA
    if (packed_gate && ggml_is_contiguous(a) && a->ne[0] % 128 == 0 && full->nb[0] == sizeof(float)) {
        auto *w = weight(i, "attn_output.weight");
        auto *q8 = attention_gate_q8(c, a, full, s.head_dim);
        const bool small_q8 = n >= 2 && n <= 8 &&
            size_t(n) * size_t(w->ne[0] / 32) * 36 <= 49152 && w->ne[1] <= 16384;
        auto *out = small_q8 ? dense_q8_rows(c, w, q8) : round_q8_product(c, w, q8);
        ggml_backend_sched_set_tensor_backend(sched, q8, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
    if (gated) {
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && !mem.host_buffer && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
            full->type == GGML_TYPE_F32 && full->nb[0] == sizeof(float) &&
            (s.head_dim % 4) == 0 && (full->nb[1] % 16) == 0 && stride == size_t(s.head_dim) * 2 * sizeof(float)) {
            a = cuda_attn_gate_mul_vec4(c, a, full, s.head_dim, s.heads);
            ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        } else
#endif
        {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
    }
    return project(i, "attn_output.weight", a);
}

} // namespace qwenedge::native
