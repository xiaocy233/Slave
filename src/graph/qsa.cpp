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

namespace {
// Sort only completed causal blocks. The unfinished tail is always visible.
void select_blocks(Tensor *dst, int ith, int nth, void *data) {
    auto *scores = dst->src[0];
    auto *p = static_cast<const int *>(dst->src[1]->data);
    auto *score = static_cast<const float *>(scores->data);
    auto *mask = static_cast<ggml_fp16_t *>(dst->data);
    int pool = int(intptr_t(data) & 0xffff), top = int(uintptr_t(data) >> 16);
    std::vector<int> order(scores->ne[0]);
    for (int row = ith; row < dst->ne[1]; row += nth) {
        int visible = p[row] + 1, complete = visible / pool;
        auto *out = mask + row * dst->ne[0];
        std::fill_n(out, dst->ne[0], ggml_fp16_t(0xfc00));
        if (complete <= top) {
            std::fill_n(out, visible, ggml_fp16_t(0));
            continue;
        }
        const float *probs = score + row * scores->ne[0];
        std::iota(order.begin(), order.begin() + complete, 0);
        std::partial_sort(
            order.begin(), order.begin() + top, order.begin() + complete,
            [&](int a, int b) { return probs[a] == probs[b] ? a < b : probs[a] > probs[b]; });
        for (int j = 0; j < top; ++j)
            std::fill_n(out + order[j] * pool, pool, ggml_fp16_t(0));
        std::fill(out + complete * pool, out + visible, ggml_fp16_t(0));
    }
}
// CPU fallbacks for compact incremental QSA index pooling & cell selection.
void update_index_keys_cpu(Tensor *dst, int ith, int, void *userdata) {
    if (ith != 0) return;
    auto *k_raw = dst->src[0];
    auto *raw_ring = dst->src[1];
    auto *pooled = dst->src[2];
    auto *k_norm = dst->src[3];
    auto *positions = dst->src[4];
    const int d = int(k_raw->ne[0]), n_tokens = int(k_raw->ne[1]);
    const int ring_cap = int(raw_ring->ne[1]), max_groups = int(pooled->ne[1]);
    const int rot_dims = dst->op_params[6];
    float eps = 1e-6f, theta_scale = 1.0f;
    std::memcpy(&eps, dst->op_params + 7, sizeof(float));
    std::memcpy(&theta_scale, dst->op_params + 14, sizeof(float));

    const auto *pos = static_cast<const int32_t *>(positions->data);
    const auto *norm_w = static_cast<const float *>(k_norm->data);
    auto *ring_f16 = static_cast<ggml_fp16_t *>(raw_ring->data);
    auto *pool_f16 = static_cast<ggml_fp16_t *>(pooled->data);

    for (int r = 0; r < n_tokens; ++r) {
        const auto *src = reinterpret_cast<const float *>(static_cast<const char *>(k_raw->data) + size_t(r) * k_raw->nb[1]);
        int slot = pos[r] % ring_cap;
        if (slot < 0) slot += ring_cap;
        auto *ring_row = ring_f16 + size_t(slot) * d;
        for (int j = 0; j < d; ++j) ring_row[j] = ggml_fp32_to_fp16(src[j]);
    }
    const int b_start = pos[0] / 4, b_end = (pos[0] + n_tokens) / 4;
    std::vector<float> buf(static_cast<size_t>(d));
    for (int b = b_start; b < b_end && b < max_groups; ++b) {
        float sq = 0.0f;
        for (int j = 0; j < d; ++j) {
            float sum = 0.0f;
            for (int m = 0; m < 4; ++m)
                sum += ggml_fp16_to_fp32(ring_f16[size_t((4 * b + m) % ring_cap) * d + j]);
            buf[j] = sum * 0.25f;
            sq += buf[j] * buf[j];
        }
        const float inv = 1.0f / std::sqrt(sq / float(d) + eps);
        for (int j = 0; j < d; ++j) buf[j] = buf[j] * inv * norm_w[j];
        auto *out = pool_f16 + size_t(b) * d;
        const int half_rot = rot_dims / 2;
        for (int j = 0; j < half_rot; ++j) {
            const float th = float(4 * b) * std::pow(theta_scale, float(j));
            const float c = std::cos(th), sn = std::sin(th);
            out[j] = ggml_fp32_to_fp16(buf[j] * c - buf[j + half_rot] * sn);
            out[j + half_rot] = ggml_fp32_to_fp16(buf[j] * sn + buf[j + half_rot] * c);
        }
        for (int j = rot_dims; j < d; ++j) out[j] = ggml_fp32_to_fp16(buf[j]);
    }
    *static_cast<int32_t *>(dst->data) = 1;
    (void)userdata;
}

void select_cells_cpu(Tensor *dst, int ith, int nth, void *data) {
    auto *scores = dst->src[0];
    const auto *p = static_cast<const int *>(dst->src[1]->data);
    const int pool = int(intptr_t(data) & 0xffff), top = int(uintptr_t(data) >> 16);
    const int n_sel = int(dst->ne[0]);
    std::vector<int> order(static_cast<size_t>(scores->ne[0]));
    for (int row = ith; row < dst->ne[1]; row += nth) {
        const int visible = p[row] + 1, complete = visible / pool;
        auto *out = reinterpret_cast<int32_t *>(static_cast<char *>(dst->data) + size_t(row) * dst->nb[1]);
        std::fill_n(out, n_sel, -1);
        if (complete <= top) {
            for (int c = 0; c < std::min(visible, n_sel); ++c) out[c] = c;
            continue;
        }
        const auto *probs = reinterpret_cast<const float *>(
            static_cast<const char *>(scores->data) + size_t(row) * scores->nb[1]);
        std::iota(order.begin(), order.begin() + complete, 0);
        std::partial_sort(
            order.begin(), order.begin() + top, order.begin() + complete,
            [&](int a, int b) {
                const float va = std::max(probs[a], 0.0f), vb = std::max(probs[b], 0.0f);
                return va == vb ? a < b : va > vb;
            });
        std::sort(order.begin(), order.begin() + top);
        for (int j = 0; j < top; ++j)
            for (int m = 0; m < pool; ++m)
                out[j * pool + m] = order[j] * pool + m;
        for (int m = 0; m < pool - 1 && complete * pool + m < visible; ++m)
            out[top * pool + m] = complete * pool + m;
    }
}
} // namespace

Tensor *Plan::store_index_keys(int i, Tensor *x) {
    if (mem.layers[i].pooled_index_keys) {
        const int r = s.ratios[i + s.first_layer];
        auto *k_raw = project(i, "indexer.k_proj.weight", x);
        auto *k_norm = weight(i, "indexer.k_norm.weight");
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        if (tree_verification) {
            auto *pending = mem.layers[i].tree_index_keys;
            if (!pending) throw std::runtime_error("Missing tree index scratch");
            auto *saved = ggml_cpy(c, k_raw, ggml_view_2d(c, pending, s.index_dim, n, pending->nb[1], 0));
            expand(saved);
            return saved;
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && !mem.host_buffer && k_norm->type == GGML_TYPE_F32) {
            auto *upd = qsa_cuda_update_index_keys(c, k_raw, mem.layers[i].index_keys,
                                                   mem.layers[i].pooled_index_keys, k_norm,
                                                   positions, r, s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, upd, devices.fast());
            expand(upd);
            return upd;
        }
#endif
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && k_norm->type == GGML_TYPE_F32 && s.index_dim == 128) {
            auto *upd = metal_qsa_update_index_keys(c, k_raw, mem.layers[i].index_keys,
                                                    mem.layers[i].pooled_index_keys, k_norm,
                                                    positions, r, s.rot, s.eps, s.base);
            if (upd->src[4]->op == GGML_OP_CUSTOM)
                ggml_backend_sched_set_tensor_backend(sched, upd->src[4], devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, upd, devices.fast());
            expand(upd);
            return upd;
        }
#endif
        Tensor *args[]{k_raw, mem.layers[i].index_keys, mem.layers[i].pooled_index_keys, k_norm, positions};
        auto *upd = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 5, update_index_keys_cpu, 1, nullptr);
        const float theta_scale = std::pow(s.base, -2.0f / float(s.rot));
        upd->op_params[6] = s.rot;
        std::memcpy(upd->op_params + 7, &s.eps, sizeof(float));
        std::memcpy(upd->op_params + 14, &theta_scale, sizeof(float));
        ggml_backend_sched_set_tensor_backend(sched, upd, devices.cpu.get());
        expand(upd);
        return upd;
    }
    auto *raw =
        ggml_set_rows(c, mem.layers[i].index_keys, project(i, "indexer.k_proj.weight", x), positions);
    expand(raw);
    return raw;
}

Tensor *Plan::qsa_head_scores(Tensor *raw, int groups, int heads, int rows, bool emit_cmax) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && raw->type == GGML_TYPE_F32 && raw->nb[0] == sizeof(float)) {
        auto *sum = metal_qsa_relu_sum(c, raw, groups, heads, rows, emit_cmax);
        ggml_backend_sched_set_tensor_backend(sched, sum, devices.fast());
        return sum;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && heads > 1 && raw->type == GGML_TYPE_F32 &&
        ggml_is_matrix(raw) && ggml_is_contiguous(raw) && raw->ne[0] == groups &&
        raw->ne[1] == int64_t(heads) * rows) {
        auto *sum = qsa_relu_sum(c, raw, heads);
        ggml_backend_sched_set_tensor_backend(sched, sum, devices.fast());
        return sum;
    }
#endif
    auto *scores = ggml_relu(c, raw);
    Tensor *sum = nullptr;
    for (int j = 0; j < heads; ++j) {
        auto *v = ggml_view_2d(c, scores, groups, rows, heads * scores->nb[1], j * scores->nb[1]);
        sum = sum ? ggml_add(c, sum, v) : ggml_cont(c, v);
    }
    return sum;
}
Tensor *Plan::qsa_select(int i, Tensor *x, Tensor *index_dep) {
    const int r = s.ratios[i + s.first_layer], d = s.index_dim, heads = s.index_heads;
    const int raw_groups = (window + r - 1) / r;
    // Use 64-aligned MPP fast_index for speculative KV prefetch (index_dep == nullptr) even on
    // non-64-aligned context lengths, while preserving exact FP32 verify & prefill numerics.
    const int aligned_groups = (raw_groups + 63) & ~63;
    const bool use_pref_align64 = (pass == Pass::Verify && index_dep == nullptr);
    const int groups = (use_pref_align64 && mem.layers[i].pooled_index_keys->ne[1] >= aligned_groups)
                           ? aligned_groups
                           : raw_groups;
    auto *pooled = ggml_view_2d(c, mem.layers[i].pooled_index_keys, d, groups,
                                mem.layers[i].pooled_index_keys->nb[1], 0);
    auto *q = ggml_reshape_3d(c, project(i, "indexer.q_proj.weight", x), d, heads, n);
    q = rope(norm(q, weight(i, "indexer.q_norm.weight")));
    const int top = s.index_budget / r;
    const int raw_n_sel = top * r + (r - 1);
#ifdef QWENEDGE_HAS_METAL
    const int n_sel = ((!mem.kv_ssd || mem.kv_ssd->metal()) && devices.gpu && !mem.host_buffer)
        ? ((raw_n_sel + 31) & ~31) : raw_n_sel;
#else
    const int n_sel = raw_n_sel;
#endif

    int rank_tile = groups > 65536 ? 16 : groups > 16384 ? 32 : 64;
#ifdef QWENEDGE_HAS_METAL
    // Linear verify with 5..16 rows has 20..64 index queries, using the same MM
    // reduction geometry as prefill. Shorter verifies can dispatch MV instead.
    // A tree also needs the per-branch correction below and is not monotonic.
    const bool linear_fast = pass == Pass::Verify && !tree_verification && n >= 1 && n <= 16;
    const bool fast_index = ((pass == Pass::Prefill && n >= 16) || linear_fast) &&
                            mem.metal_batch.fp16_kernels &&
                            d == 128 && heads == 4 && top == 512 && r == 4 &&
                            groups % 64 == 0 && q->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(q) && sm_device_has_mpp() && sm_device_has_ssd_qsa();
    if (fast_index) {
        rank_tile = 256;
        constexpr int64_t kMaxScoreBytes = 64ll << 20;
        while (rank_tile > 16 && int64_t(rank_tile) * int64_t(groups) * int64_t(sizeof(ggml_fp16_t)) > kMaxScoreBytes)
            rank_tile /= 2;
    }
#endif
    auto select_tile = [&](Tensor *q_flat, Tensor *pos_tile, int rows) -> Tensor * {
#ifdef QWENEDGE_HAS_METAL
        if (fast_index && (rows >= 16 || linear_fast || pass == Pass::Prefill)) {
            auto *scores = metal_ssd_qsa_scores(c, pooled, q_flat, pos_tile, index_dep);
            ggml_backend_sched_set_tensor_backend(sched, scores->src[1], devices.fast());
            if (rows < 16 && scores->src[1]->src[0])
                ggml_backend_sched_set_tensor_backend(sched, scores->src[1]->src[0], devices.fast());
            auto *sel = metal_qsa_select_cells(c, scores, pos_tile, n_sel, r, top, nullptr, true);
            ggml_backend_sched_set_tensor_backend(sched, scores, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            return sel;
        }
#endif
#ifdef QWENEDGE_HAS_METAL
        const bool want_relu_cmax = pass == Pass::Verify && !tree_verification &&
                                    mem.metal_batch.fp16_kernels && r == 4 && top == 512 &&
                                    groups >= 4096 && sm_device_has_mpp() && sm_device_has_ssd_qsa();
        auto *total = qsa_head_scores(mm(pooled, q_flat), groups, heads, rows, want_relu_cmax);
#else
        auto *total = qsa_head_scores(mm(pooled, q_flat), groups, heads, rows);
#endif
#ifdef QWENEDGE_HAS_METAL
        if (tree_verification) {
            auto *q3 = ggml_reshape_3d(c, q_flat, d, heads, rows);
            total = metal_tree_index_scores(c, total, q3, index_dep, mem.layers[i].index_keys,
                weight(i, "indexer.k_norm.weight"), positions, tree_rows, r, s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, total, devices.fast());
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && !mem.host_buffer && s.index_budget >= r) {
            if (tree_verification) {
                if (r != 4 || !index_dep) throw std::runtime_error("CUDA tree requires pooled QSA with ratio four");
                auto *q3 = ggml_reshape_3d(c, q_flat, d, heads, rows);
                total = cuda_tree_index_scores(c, total, q3, index_dep, mem.layers[i].index_keys,
                    weight(i, "indexer.k_norm.weight"), pos_tile, tree_rows, s.rot, s.eps, s.base);
                ggml_backend_sched_set_tensor_backend(sched, total, devices.fast());
            }
            if (!ggml_is_contiguous(total))
                total = ggml_cont(c, total);
            auto *sel = qsa_cuda_select_cells(c, total, pos_tile, index_dep, r, top);
            ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            if (tree_verification) {
                sel = cuda_tree_cells(c, sel, pos_tile, tree_rows);
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            }
            return sel;
        }
#endif
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && groups > 0 && s.index_budget >= r) {
            // Keep the small-row score reduction used by verification, but
            // use the parallel cutoff and stable compaction for both layouts.
            const bool parallel_verify = pass == Pass::Verify && mem.metal_batch.fp16_kernels &&
                                    r == 4 && top == 512 && ggml_is_contiguous(total) &&
                                    sm_device_has_mpp() && sm_device_has_ssd_qsa();
            auto *sel = metal_qsa_select_cells(c, total, pos_tile, n_sel, r, top, index_dep, parallel_verify);
            ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            if (tree_verification) {
                sel = metal_tree_cells(c, sel, positions, tree_rows);
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            }
            return sel;
        }
#endif
        Tensor *args[]{total, pos_tile, index_dep};
        auto packed = uintptr_t(top) << 16 | unsigned(r);
        auto *sel = ggml_custom_4d(c, GGML_TYPE_I32, n_sel, rows, 1, 1, args, index_dep ? 3 : 2,
                                   select_cells_cpu, GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
        ggml_backend_sched_set_tensor_backend(sched, sel, devices.cpu.get());
        return sel;
    };

#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && !tree_verification && s.index_budget >= r &&
        (pooled->type == GGML_TYPE_F16 || pooled->type == GGML_TYPE_I8) && q->type == GGML_TYPE_F32 &&
        d == 128 && heads == 4 && groups > 0) {
        auto *q2 = ggml_reshape_2d(c, q, d, heads * n);
        auto *sel = qsa_cuda_select_tiled(c, devices.fast(), pooled, q2, positions, index_dep, heads, r, top);
        ggml_backend_sched_set_tensor_backend(sched, sel->view_src, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
        return sel;
    }
#endif
    if (groups > 256 && n > rank_tile) {
        auto *q2 = ggml_reshape_2d(c, q, d, heads * n);
#ifdef QWENEDGE_HAS_METAL
        if (fast_index && pass == Pass::Prefill) {
            auto *qf16 = ggml_cast(c, q2, GGML_TYPE_F16);
            if (auto *sel = metal_ssd_qsa_tiled(c, pooled, qf16, positions, index_dep, prefill_scratch)) {
                ggml_backend_sched_set_tensor_backend(sched, qf16, devices.fast());
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
                return sel;
            }
        }
#endif
        std::vector<Tensor *> parts;
        parts.reserve((n + rank_tile - 1) / rank_tile);
        for (int first = 0; first < n; first += rank_tile) {
            const int rows = std::min(rank_tile, n - first);
            auto *qt = ggml_view_2d(c, q2, d, heads * rows, q2->nb[1], size_t(first * heads) * q2->nb[1]);
            auto *pt = ggml_view_1d(c, positions, rows, size_t(first) * sizeof(int32_t));
            parts.push_back(select_tile(qt, pt, rows));
        }
        while (parts.size() > 1) {
            std::vector<Tensor *> merged;
            merged.reserve((parts.size() + 1) / 2);
            for (size_t k = 0; k < parts.size(); k += 2) {
                if (k + 1 < parts.size()) {
                    auto *cat = ggml_concat(c, parts[k], parts[k + 1], 1);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
                    if (devices.gpu && !mem.host_buffer && s.index_budget >= r)
                        ggml_backend_sched_set_tensor_backend(sched, cat, devices.fast());
#endif
                    merged.push_back(cat);
                } else {
                    merged.push_back(parts[k]);
                }
            }
            parts.swap(merged);
        }
        return parts[0];
    }
    return select_tile(ggml_reshape_2d(c, q, d, heads * n), positions, n);
}


std::pair<Tensor *, Tensor *> Plan::project_qsa_kv(int i, Tensor *x) {
#ifdef QWENEDGE_HAS_CUDA
    auto *kp = project(i, "attn_k.weight", x, false);
    auto *k = rope(norm(ggml_view_3d(c, kp, s.head_dim, s.kv_heads, n, s.head_dim * kp->nb[0], kp->nb[1], 0),
                        weight(i, "attn_k_norm.weight")));
#else
    auto *k = rope(norm(ggml_reshape_3d(c, project(i, "attn_k.weight", x), s.head_dim, s.kv_heads, n),
                        weight(i, "attn_k_norm.weight")));
#endif
    auto *v = ggml_reshape_3d(c, project(i, "attn_v.weight", x), s.head_dim, s.kv_heads, n);
    return {k, v};
}

Tensor *Plan::attention_qsa(int i, Tensor *x) {
    const int global_layer = i + s.first_layer;
    const int r = s.ratios[global_layer];
    const bool gated = model.architecture.gated_query;
    const bool cpu = mem.host_buffer && mem.layers[i].pooled_index_keys->buffer == mem.host_buffer.get();
    bool packed_gate = false;
#ifdef QWENEDGE_HAS_CUDA
    if (s.hc > 1 && devices.gpu && pass == Pass::Verify && n <= 8)
        packed_gate = gated && weight(i, "attn_output.weight")->type == GGML_TYPE_Q8_0 && !dense_int8_eligible(weight(i, "attn_output.weight"));
#endif

    // Compute QSA index update + sparse selection first so decode mailbox overlaps host/SSD I/O with QKV math.
    auto *idx_dep = store_index_keys(i, x);
    bool select = window > s.index_budget;
#ifdef QWENEDGE_HAS_METAL
    if (prefill_shape.dense_first && !chunk_index) select = false;
#endif
    Tensor *sel = select ? qsa_select(i, x, idx_dep) : nullptr;
#ifdef QWENEDGE_HAS_METAL
    const bool metal_qsa = mem.metal_batch.fp16_kernels && (pass == Pass::Prefill || pass == Pass::Verify);
    if (metal_qsa && mem.kv_ssd && pass == Pass::Verify) {
        if (!sel) sel = metal_qsa_dense_cells(c, positions, tree_rows, window);
        ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
        const auto &view = mem.kv_ssd->metal_layer(global_layer);
        kv_direct = window <= view.direct_rows;
        if (!kv_direct) {
            kv_selection_width = int(sel->ne[0]);
            auto *table = ggml_view_2d(c, view.selected, sel->ne[0], n, sel->nb[1], 0);
            auto *published = metal_ssd_publish_selection(c, sel, table);
            ggml_backend_sched_set_tensor_backend(sched, published, devices.fast());
            kv_fence(global_layer, true, view.selected, published);
            sel = ggml_view_2d(c, view.mapped, sel->ne[0], n, sel->nb[1], 0);
        }
    }
#endif

    const bool use_mailbox = mem.kv_ssd && pass != Pass::Prefill && pass != Pass::WarmPrefill &&
                             mem.kv_ssd->can_use_mailbox(devices, cpu, global_layer, n, s.index_budget, r);
    Tensor *pub_node = nullptr;
    if (use_mailbox) {
        pub_node = mem.kv_ssd->mailbox_publish_gather(c, sched, devices, global_layer, window,
                                                      s.index_budget, r, positions,
                                                      sel ? sel : idx_dep, sel != nullptr);
        expand(pub_node);
    }

    const bool q_need_cont = !packed_gate
#ifdef QWENEDGE_HAS_CUDA
        && false
#endif
        ;
    auto *full = project(i, "attn_q.weight", x, q_need_cont);
    const size_t stride = s.head_dim * full->nb[0] * (gated ? 2 : 1);
    auto *q = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], 0);
    q = rope(norm(q, weight(i, "attn_q_norm.weight")));
    auto [k_cur, v_cur] = project_qsa_kv(i, x);

#ifdef QWENEDGE_HAS_METAL
    // Compute post-FFN(i-1) QSA MoE pre-attention logits strictly AFTER SM_KV_PUBLISH(i)
    // and BEFORE SM_KV_READY(i) so its GPU compute is hidden inside the KV resolve stall.
    // Defer SM_EXPERT_PREATTN until immediately AFTER SM_KV_READY(i) inside metal_ssd_attention
    // so NVMe expert prefetch never collides with QSA KV pread.
    pending_qsa_pre_logits = nullptr;
    if (current_hc_pre_attn && pass == Pass::Verify && split && split->predicts(i) &&
        n <= 8 && s.hc > 1 && devices.gpu && !mem.host_buffer) {
        Tensor *hc_in = current_hc_pre_attn;
        auto *f_pre = mix(hc_in, i, "hc_ffn", nullptr, nullptr);
        auto *pre_logits = project(i, "ffn_gate_inp.weight", f_pre, false);
        expand(pre_logits);
        pending_qsa_pre_logits = pre_logits;
    }
#endif

    auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    const float scale = 1.f / std::sqrt(float(s.head_dim));
    Tensor *a = nullptr;

#ifdef QWENEDGE_HAS_METAL
    if (metal_qsa) {
        if (mem.kv_ssd) {
            a = metal_ssd_attention(global_layer, q, k_cur, v_cur, sel);
            pending_qsa_pre_logits = nullptr;
        } else {
            auto *keys = cache(mem.layers[i].k, k_cur);
            auto *values = cache(mem.layers[i].v, v_cur);
            a = metal_qsa_attention(q, keys, values, sel);
        }
    } else
#endif
    {
    const int32_t sparse_kv_max = (r > 0 && select) ? (s.index_budget + r) : 0;
    auto broadcast_cache = [&](Tensor *t, int count) {
        auto *alias = ggml_view_tensor(c, t);
        alias->ne[3] = count;
        alias->nb[3] = 0;
        return alias;
    };
    const bool cuda_batch_verify_ok =
#ifdef QWENEDGE_HAS_CUDA
        devices.gpu && !cpu && s.heads % s.kv_heads == 0 && (s.heads / s.kv_heads) >= 2;
#else
        false;
#endif
    if (use_mailbox) {
        auto tile = mem.kv_ssd->mailbox_finish_gather(c, sched, devices, global_layer, window,
                                                      s.index_budget, r, pub_node, k_cur, v_cur);
        auto *keys = perm(tile.k), *values = perm(tile.v);
        auto attend = [&](Tensor *query, Tensor *visible) {
            auto *res = ggml_flash_attn_ext(c, perm(query), keys, values, visible, scale, 0, 0);
            if (sparse_kv_max > 0 && tile.cap > sparse_kv_max)
                res->op_params[4] = sparse_kv_max;
            return res;
        };
        if (pass == Pass::Verify && n > 1 && cuda_batch_verify_ok &&
            tile.cap % 256 == 0 && ggml_is_contiguous(tile.mask)) {
            auto *qs = ggml_view_4d(c, q, s.head_dim, 1, s.heads, n, q->nb[1], q->nb[1], q->nb[2], 0);
            auto *visible = ggml_view_4d(c, tile.mask, tile.cap, 1, 1, n,
                                         tile.mask->nb[1], tile.mask->nb[1], tile.mask->nb[1], 0);
            a = ggml_flash_attn_ext(c, qs, broadcast_cache(keys, n), broadcast_cache(values, n),
                                    visible, scale, 0, 0);
            if (sparse_kv_max > 0 && tile.cap > sparse_kv_max)
                a->op_params[4] = sparse_kv_max;
        } else if (pass == Pass::Verify && n > 1) {
            for (int row = 0; row < n; ++row) {
                auto *q_one = ggml_view_3d(c, q, q->ne[0], q->ne[1], 1, q->nb[1], q->nb[2], size_t(row) * q->nb[2]);
                auto *m_one = ggml_view_2d(c, tile.mask, tile.cap, 1, tile.mask->nb[1], size_t(row) * tile.mask->nb[1]);
                auto *one = attend(q_one, m_one);
                a = a ? ggml_concat(c, a, one, 2) : one;
            }
        } else {
            a = attend(q, tile.mask);
        }
    } else {
        const int max_tile = mem.kv_ssd->max_prefill_tile_rows(window);
        const int tile_rows = (sel && n > max_tile) ? max_tile : n;
        Tensor *written_dep = nullptr;
        if (tile_rows < n) {
            written_dep = mem.kv_ssd->write_batch(c, sched, devices, global_layer, k_cur, v_cur, positions, sel);
            expand(written_dep);
        }

        int next_prefill_layer = -1;
        if (pass == Pass::Prefill && n >= 128 && window > s.index_budget) {
            for (int j = i + 1; j < s.layers; ++j) {
                if (!s.recurrent[j] && s.ratios[j + s.first_layer] > 0) {
                    next_prefill_layer = j + s.first_layer;
                    break;
                }
            }
        }

        for (int first = 0; first < n; first += tile_rows) {
            const int rows = std::min(tile_rows, n - first);
            auto *q_tile = rows == n
                ? q
                : ggml_view_3d(c, q, q->ne[0], q->ne[1], rows, q->nb[1], q->nb[2], size_t(first) * q->nb[2]);
            auto *pos_tile = rows == n
                ? positions
                : ggml_view_1d(c, positions, rows, size_t(first) * sizeof(int32_t));
            auto *sel_tile = (!sel || rows == n)
                ? sel
                : ggml_view_2d(c, sel, sel->ne[0], rows, sel->nb[1], size_t(first) * sel->nb[1]);

            auto tile = mem.kv_ssd->gather_tile(c, sched, devices, global_layer, window, s.index_budget, r,
                                                k_cur, v_cur, positions, written_dep, sel_tile, pos_tile,
                                                first == 0 ? next_prefill_layer : -1, first + rows == n);
            auto *keys = perm(tile.k), *values = perm(tile.v);
            auto attend = [&](Tensor *query, Tensor *visible) {
                auto *res = ggml_flash_attn_ext(c, perm(query), keys, values, visible, scale, 0, 0);
                if (sparse_kv_max > 0 && tile.cap > sparse_kv_max)
                    res->op_params[4] = sparse_kv_max;
                if (cpu || !devices.gpu)
                    ggml_backend_sched_set_tensor_backend(sched, res, devices.cpu.get());
                return res;
            };

            Tensor *part = nullptr;
            if (pass == Pass::Verify && cuda_batch_verify_ok && rows > 1 &&
                tile.cap % 256 == 0 && ggml_is_contiguous(tile.mask)) {
                auto *qs = ggml_view_4d(c, q_tile, s.head_dim, 1, s.heads, rows,
                                        q_tile->nb[1], q_tile->nb[1], q_tile->nb[2], 0);
                auto *visible = ggml_view_4d(c, tile.mask, tile.cap, 1, 1, rows,
                                             tile.mask->nb[1], tile.mask->nb[1], tile.mask->nb[1], 0);
                part = ggml_flash_attn_ext(c, qs, broadcast_cache(keys, rows), broadcast_cache(values, rows),
                                           visible, scale, 0, 0);
                if (sparse_kv_max > 0 && tile.cap > sparse_kv_max)
                    part->op_params[4] = sparse_kv_max;
                part = ggml_reshape_3d(c, part, s.head_dim, s.heads, rows);
            } else if (pass == Pass::Verify && devices.gpu && !cpu && rows > 1) {
                for (int row = 0; row < rows; ++row) {
                    auto *q_one = ggml_view_3d(c, q_tile, q_tile->ne[0], q_tile->ne[1], 1,
                                               q_tile->nb[1], q_tile->nb[2], size_t(row) * q_tile->nb[2]);
                    auto *m_one = ggml_view_2d(c, tile.mask, tile.cap, 1,
                                               tile.mask->nb[1], size_t(row) * tile.mask->nb[1]);
                    auto *one = attend(q_one, m_one);
                    part = part ? ggml_concat(c, part, one, 2) : one;
                }
            } else {
                part = attend(q_tile, tile.mask);
            }
            a = a ? ggml_concat(c, a, part, 2) : part;
        }
    }
    }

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
            if (pass == Pass::Prefill && n >= 32 && !model.architecture.dflash2()) {
                auto *w_out = weight(i, "attn_output.weight");
                if (w_out && dense_int8_eligible(w_out) && w_out->ne[0] == s.head_dim * s.heads) {
                    bool ready = model.int8_repacked.count(w_out->data) > 0;
                    if (!ready && dense_int8_repack_inplace(w_out)) {
                        model.int8_repacked.insert(w_out->data);
                        ready = true;
                    }
                    if (ready) {
                        auto *q = dense_int8_attn_gate_quantize(c, a, full, s.head_dim, s.heads);
                        ggml_backend_sched_set_tensor_backend(sched, q, devices.fast());
                        const bool f16_o = (s.hc == 4 && (s.hidden == 2048 || s.hidden == 2560));
                        auto *out = dense_int8_product(c, w_out, q, true, f16_o);
                        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
                        return out;
                    }
                }
            }
            a = cuda_attn_gate_mul_vec4(c, a, full, s.head_dim, s.heads);
            ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        } else
#endif
        {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
    }
    auto *out = project(i, "attn_output.weight", a);
#ifdef QWENEDGE_HAS_METAL
    if (metal_qsa && gated && ((pass == Pass::Prefill && n >= 256) ||
                              (pass == Pass::Verify && n <= 8 && !tree_verification)))
        metal_fuse_ssd_gate(out);
#endif
    return out;
}
Tensor *Plan::qsa(int i, Tensor *x) {
    int r = s.ratios[i + s.first_layer], d = s.index_dim, heads = s.index_heads,
        groups = (window + r - 1) / r;
    auto *raw = store_index_keys(i, x);
    if (window <= s.index_budget)
        return mask;
#ifdef QWENEDGE_HAS_METAL
    if (tree_verification) {
        auto *selected = qsa_select(i, x, raw);
        auto *visible = metal_qsa_selected_mask(c, selected, window);
        ggml_backend_sched_set_tensor_backend(sched, visible, devices.fast());
        return visible;
    }
#endif
    Tensor *pooled = nullptr;
    Tensor *index_dep = nullptr;
    if (mem.layers[i].pooled_index_keys) {
        pooled = ggml_view_2d(c, mem.layers[i].pooled_index_keys, d, groups,
                              mem.layers[i].pooled_index_keys->nb[1], 0);
        index_dep = raw;
    } else {
        auto *all = ggml_view_2d(c, raw, d, groups * r, raw->nb[1], 0);
        auto *rows = ggml_cast(c, all, GGML_TYPE_F32);
        for (int j = 0; j < r; ++j) {
            auto *part = ggml_view_2d(c, rows, d, groups, r * rows->nb[1], j * rows->nb[1]);
            pooled = pooled ? ggml_add(c, pooled, part) : ggml_cont(c, part);
        }
        pooled = ggml_scale(c, pooled, 1.f / r);
        pooled = norm(pooled, weight(i, "indexer.k_norm.weight"));
        auto *pp = ggml_cast(c, ggml_arange(c, 0, float(groups * r), float(r)), GGML_TYPE_I32);
        pooled = ggml_rope_ext(c, ggml_reshape_3d(c, pooled, d, 1, groups), pp, nullptr, s.rot,
                               GGML_ROPE_TYPE_NEOX, 0, s.base, 1, 0, 1, 32, 1);
        pooled = ggml_reshape_2d(c, ggml_cast(c, pooled, GGML_TYPE_F16), d, groups);
    }
    auto *q = ggml_reshape_3d(c, project(i, "indexer.q_proj.weight", x), d, heads, n);
    q = rope(norm(q, weight(i, "indexer.q_norm.weight")));
    auto *total = qsa_head_scores(mm(pooled, ggml_reshape_2d(c, q, d, heads * n)), groups, heads, n);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && groups > 0 && s.index_budget >= r) {
        auto *node = metal_qsa_mask(c, total, positions, window, r, s.index_budget / r, index_dep);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return node;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && groups > 0 && s.index_budget >= r) {
        if (tree_verification) {
            if (r != 4 || !index_dep) throw std::runtime_error("CUDA tree requires pooled QSA with ratio four");
            total = cuda_tree_index_scores(c, total, q, index_dep, mem.layers[i].index_keys,
                weight(i, "indexer.k_norm.weight"), positions, tree_rows, s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, total, devices.fast());
        }
        auto *node = qsa_block_mask(c, total, positions, window, r, s.index_budget / r, index_dep);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        if (tree_verification) {
            node = cuda_tree_mask(c, positions, tree_rows, window, 0, node);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        }
        return node;
    }
#endif
    Tensor *args[] = {total, positions};
    auto packed = uintptr_t(s.index_budget / r) << 16 | unsigned(r);
    auto *selected = ggml_custom_4d(c, GGML_TYPE_F16, window, n, 1, 1, args, 2, select_blocks,
                                    GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
    ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    return selected;
}

} // namespace qwenedge::native
