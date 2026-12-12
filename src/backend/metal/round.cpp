#include "operators.hpp"
#include "dispatch.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "graph/spec_ops.hpp"
#include <algorithm>
namespace slave::native {
static void require_metal(ggml_tensor *, int, int, void *) { GGML_ABORT("Metal operation assigned to CPU"); }
static ggml_tensor *node(ggml_context *c, ggml_tensor *src, slave_metal_op op, ggml_type type, int width,
                         int rows, int a, int b, int d, int e) {
    auto *t = ggml_custom_4d(c, type, width, rows, 1, 1, &src, 1, require_metal, 1, nullptr);
    int params[]{op, a, b, d, e};
    std::copy_n(params, 5, t->op_params + 6);
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}
ggml_tensor *round_mask(ggml_context *c, ggml_tensor *pos, int width, int sliding, bool bidir) {
    return node(c, pos, SM_MASK, GGML_TYPE_F16, width, pos->ne[0], width, pos->ne[0], sliding, bidir);
}
ggml_tensor *round_live(ggml_context *c, ggml_tensor *score, float threshold) {
    GGML_ASSERT(threshold == 0.15f);
    return node(c, score, SM_PREFIX, GGML_TYPE_I32, 1, 1, ggml_nelements(score), 0, 0, 0);
}
ggml_tensor *draft_top(ggml_context *c, ggml_tensor *logits, bool scored, ggml_tensor *&ids,
                       ggml_tensor *&confidence) {
    int width = logits->ne[0], rows = logits->ne[1], tiles = (width + 255) / 256;
    auto *partial = node(c, logits, SM_TOP_TILES, GGML_TYPE_F32, 3 * tiles, rows, width,
                         logits->nb[1] / sizeof(float), tiles, scored);
    auto *result =
        node(c, partial, SM_TOP_REDUCE, GGML_TYPE_I32, rows * (1 + scored), 1, tiles, rows, 0, scored);
    ids = ggml_view_1d(c, result, rows, 0);
    if (scored) {
        confidence = ggml_view_1d(c, result, rows, rows * sizeof(int));
        confidence->type = GGML_TYPE_F32;
    }
    return result;
}

static ggml_tensor *op(ggml_context *c, slave_metal_op kind, ggml_type type, int64_t a, int64_t b, int64_t d,
                       std::initializer_list<ggml_tensor *> src) {
    ggml_tensor *inputs[GGML_MAX_SRC];
    std::copy(src.begin(), src.end(), inputs);
    auto *t = ggml_custom_4d(c, type, a, b, d, 1, inputs, src.size(), require_metal, 1, nullptr);
    t->op_params[6] = kind;
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}
ggml_tensor *metal_hc_combine(ggml_context *c, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject) {
    return op(c, SM_HC_COMBINE, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2],
              {residual, output, inject});
}
ggml_tensor *metal_hc_combine_norm(ggml_context *c, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject,
                                   ggml_tensor *gamma, float eps, ggml_tensor *&combined, ggml_tensor *&normalized,
                                   ggml_tensor **packed_normalized, bool compact) {
    const int64_t hidden = residual->ne[0], hc = residual->ne[1], rows = residual->ne[2];
    const int64_t total = hidden * hc * rows;
    compact = compact && packed_normalized && rows >= 256 && hidden == 2048 && hc == 4;
    const int64_t storage = compact ? total + total / 2 + hc * rows : 2 * total;
    auto *t = op(c, SM_HC_COMBINE_NORM, GGML_TYPE_F32, storage, 1, 1,
                 {residual, output, inject, gamma});
    t->op_params[7] = int(hidden);
    t->op_params[8] = int(hc);
    t->op_params[9] = int(rows);
    std::memcpy(t->op_params + 10, &eps, sizeof(float));
    t->op_params[11] = compact ? 2 : 0;
    combined = ggml_view_3d(c, t, hidden, hc, rows, hidden * sizeof(float), hidden * hc * sizeof(float), 0);
    normalized = compact ? nullptr : ggml_view_3d(c, t, hidden, hc, rows, hidden * sizeof(float),
                                                   hidden * hc * sizeof(float), size_t(total) * sizeof(float));
    if (packed_normalized) {
        *packed_normalized = nullptr;
        if (compact) {
            // The dense projection consumes the normalized half copy.
            // HC mixing reconstructs FP32 normalization from residual + RMS.
            auto *half_view = ggml_view_2d(c, t, hidden * hc / 2, rows,
                                          hidden * hc * sizeof(uint16_t), size_t(total) * sizeof(float));
            half_view->type = GGML_TYPE_F16;
            half_view->ne[0] *= 2;
            half_view->nb[0] = sizeof(uint16_t);
            *packed_normalized = half_view;
            normalized = ggml_reshape_3d(c, half_view, hidden, hc, rows);
        }
    }
    return t;
}
ggml_tensor *metal_hc_q8_mix(ggml_context *c, ggml_tensor *up, ggml_tensor *lo, ggml_tensor *normalized) {
    return op(c, SM_HC_Q8_MIX, GGML_TYPE_F32, normalized->ne[0], normalized->ne[2], 1, {up, lo, normalized});
}
ggml_tensor *metal_expert_hc_combine(ggml_context *c, ggml_tensor *residual, ggml_tensor *down,
                                     ggml_tensor *weights, ggml_tensor *s_down, ggml_tensor *s_gate,
                                     ggml_tensor *inject, ggml_tensor *gamma, float eps,
                                     ggml_tensor *&combined, ggml_tensor *&normalized) {
    const int64_t hidden = residual->ne[0], hc = residual->ne[1], rows = residual->ne[2];
    const int64_t total = hidden * hc * rows;
    const bool has_norm = gamma != nullptr;
    auto *t = has_norm ? op(c, SM_EXPERT_HC_COMBINE, GGML_TYPE_F32, 2 * total, 1, 1,
                            {residual, down, weights, s_down, s_gate, inject, gamma})
                       : op(c, SM_EXPERT_HC_COMBINE, GGML_TYPE_F32, total, 1, 1,
                            {residual, down, weights, s_down, s_gate, inject});
    t->op_params[7] = int(rows);
    t->op_params[8] = has_norm ? 1 : 0;
    std::memcpy(t->op_params + 9, &eps, sizeof(float));
    combined = ggml_view_3d(c, t, hidden, hc, rows, hidden * sizeof(float), hidden * hc * sizeof(float), 0);
    normalized = has_norm ? ggml_view_3d(c, t, hidden, hc, rows, hidden * sizeof(float),
                                         hidden * hc * sizeof(float), size_t(total) * sizeof(float))
                          : nullptr;
    return t;
}
ggml_tensor *metal_hc_activate(ggml_context *c, ggml_tensor *both, int rank, int hc,
                               ggml_tensor *&lo, ggml_tensor **inject) {
    const int rows = int(both->ne[1]);
    const int has_inj = inject != nullptr;
    auto *t = op(c, SM_HC_ACTIVATE, GGML_TYPE_F32, int64_t(rank + (has_inj ? hc : 0)) * rows, 1, 1, {both});
    t->op_params[7] = rank;
    t->op_params[8] = hc;
    t->op_params[9] = rows;
    t->op_params[10] = has_inj;
    lo = ggml_view_2d(c, t, rank, rows, rank * sizeof(float), 0);
    if (inject)
        *inject = ggml_view_2d(c, t, hc, rows, hc * sizeof(float), size_t(rank) * rows * sizeof(float));
    return t;
}
ggml_tensor *metal_ple_iq4(ggml_context *c, ggml_tensor *packed, ggml_tensor *dependency) {
    if (dependency)
        return op(c, SM_PLE_IQ4, GGML_TYPE_F32, packed->ne[0], packed->ne[1], 1, {packed, dependency});
    return op(c, SM_PLE_IQ4, GGML_TYPE_F32, packed->ne[0], packed->ne[1], 1, {packed});
}
ggml_tensor *metal_ple_conv(ggml_context *c, ggml_tensor *normed, ggml_tensor *state, ggml_tensor *snapshot,
                            ggml_tensor *kernel, ggml_tensor *gated, ggml_tensor *x, int ngram, int slots) {
    auto *t = op(c, SM_PLE_CONV, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2],
                 {normed, state, snapshot, kernel, gated, x});
    t->op_params[7] = ngram;
    t->op_params[8] = slots;
    return t;
}
ggml_tensor *metal_qsa_mask(ggml_context *c, ggml_tensor *scores, ggml_tensor *positions, int window, int pool, int top,
                            ggml_tensor *dependency) {
    auto *t = dependency ? op(c, SM_QSA_MASK, GGML_TYPE_F16, window, scores->ne[1], 1, {scores, positions, dependency})
                         : op(c, SM_QSA_MASK, GGML_TYPE_F16, window, scores->ne[1], 1, {scores, positions});
    t->op_params[7] = pool;
    t->op_params[8] = top;
    return t;
}
ggml_tensor *metal_qsa_update_index_keys(ggml_context *c, ggml_tensor *k_raw, ggml_tensor *raw_ring,
                                         ggml_tensor *pooled, ggml_tensor *k_norm, ggml_tensor *positions,
                                         int ratio, int rot_dims, float eps, float rope_base) {
    ggml_tensor *p;
    if (k_raw->ne[0] == 128 && k_raw->ne[1] <= 8) {
        p = op(c, SM_QSA_UPDATE_INDEX, GGML_TYPE_I32, 1, 1, 1, {k_raw, raw_ring, pooled, k_norm, positions});
    } else {
        auto *w = op(c, SM_QSA_WRITE_RING, GGML_TYPE_I32, 1, 1, 1, {k_raw, raw_ring, positions});
        p = op(c, SM_QSA_POOL_KEYS, GGML_TYPE_I32, 1, 1, 1, {raw_ring, pooled, k_norm, positions, w});
    }
    p->op_params[7] = int(k_raw->ne[1]);
    p->op_params[8] = ratio;
    p->op_params[9] = rot_dims;
    std::memcpy(p->op_params + 10, &eps, sizeof(float));
    const float theta_scale = std::pow(rope_base, -2.0f / float(rot_dims));
    std::memcpy(p->op_params + 11, &theta_scale, sizeof(float));
    return p;
}
ggml_tensor *metal_qsa_relu_sum(ggml_context *c, ggml_tensor *scores, int groups, int heads, int rows) {
    auto *t = op(c, SM_QSA_RELU_SUM, GGML_TYPE_F32, groups, rows, 1, {scores});
    t->op_params[7] = groups;
    t->op_params[8] = heads;
    t->op_params[9] = rows;
    return t;
}
ggml_tensor *metal_qsa_select_cells(ggml_context *c, ggml_tensor *scores, ggml_tensor *positions,
                                    int n_sel, int pool, int top, ggml_tensor *dependency) {
    auto *t = dependency ? op(c, SM_QSA_SELECT_CELLS, GGML_TYPE_I32, n_sel, scores->ne[1], 1, {scores, positions, dependency})
                         : op(c, SM_QSA_SELECT_CELLS, GGML_TYPE_I32, n_sel, scores->ne[1], 1, {scores, positions});
    t->op_params[7] = pool;
    t->op_params[8] = top;
    return t;
}
static ggml_tensor *ensure_prefill_scratch(ggml_context *, ggml_tensor *&, size_t);
ggml_tensor *metal_qsa_selected_mask(ggml_context *c, ggml_tensor *sel_ids, int window) {
    return op(c, SM_QSA_SELECTED_MASK, GGML_TYPE_F16, window, sel_ids->ne[1], 1, {sel_ids});
}
ggml_tensor *metal_qsa_sparse_attn(ggml_context *c, ggml_tensor *q, ggml_tensor *k_cache, ggml_tensor *v_cache,
                                   ggml_tensor *sel_ids, float scale, ggml_tensor *&scratch_slot) {
    const int rows = int(q->ne[2]);
    if (rows <= 8) {
        const int tiles = (int(sel_ids->ne[0]) + 31) / 32;
        const int target = rows == 1 ? 16 : (rows <= 4 ? 8 : 4);
        const int splits = std::clamp(tiles, 1, target);
        if (splits > 1) {
            auto *partial = op(c, SM_QSA_SPARSE_ATTN_SPLITK, GGML_TYPE_F32, 258 * q->ne[1], splits, rows,
                               {q, k_cache, v_cache, sel_ids});
            std::memcpy(partial->op_params + 7, &scale, sizeof(scale));
            partial->op_params[8] = splits;
            auto *reduced = op(c, SM_QSA_SPARSE_ATTN_REDUCE, GGML_TYPE_F32, q->ne[0], q->ne[1], rows, {partial});
            reduced->op_params[7] = splits;
            return reduced;
        }
    }
    auto *t = op(c, SM_QSA_SPARSE_ATTN, GGML_TYPE_F32, q->ne[0], q->ne[1], q->ne[2], {q, k_cache, v_cache, sel_ids});
    std::memcpy(t->op_params + 7, &scale, sizeof(float));
    if (sm_device_has_mpp() && rows >= 128 &&
        q->ne[0] == 256 && q->ne[1] == k_cache->ne[1] * 8 && sel_ids->ne[0] >= 1024 &&
        k_cache->ne[2] <= 16384) {
        SmQsaGroupOffsets lay;
        const bool quantized = k_cache->nb[1] == 512 &&
            k_cache->nb[2] == size_t(k_cache->ne[1])*512 && v_cache->nb[1] == k_cache->nb[1] &&
            v_cache->nb[2] == k_cache->nb[2];
        constexpr int query_group = 2;
        lay.init(uint32_t(rows), uint32_t(k_cache->ne[2]), uint32_t(k_cache->ne[1]), quantized, query_group);
        t->src[4] = ensure_prefill_scratch(c, scratch_slot, lay.scratch_bytes);
        t->op_params[8] = 1;
        t->op_params[9] = quantized;
        t->op_params[10] = query_group;
    }
    return t;
}
ggml_tensor *metal_gdn128(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                          ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias, ggml_tensor *rate,
                          ggml_tensor *storage, ggml_tensor *control, int update_slots, bool chunked,
                          ggml_tensor *&scratch_slot) {
    auto *node = op(c, chunked ? SM_GDN_CHUNK128 : SM_GDN128, GGML_TYPE_F32, v->ne[0], v->ne[1], v->ne[2],
                    {q, k, v, alpha, beta, bias, rate, storage, control});
    node->op_params[7] = update_slots;
    if (chunked && v->ne[2] >= 256 && sm_device_has_mpp()) {
        const size_t packet_bytes = size_t((v->ne[2]+15)/16)*v->ne[1]*9344;
        node->src[9] = ensure_prefill_scratch(c, scratch_slot, packet_bytes);
        node->op_params[8] = 1;
    }
    return node;
}
ggml_tensor *metal_restore_gdn(ggml_context *c, ggml_tensor *bank, ggml_tensor *updates, ggml_tensor *control,
                               int slots) {
    auto *node = op(c, SM_GDN_RESTORE, GGML_TYPE_F32, bank->ne[0], 1, 1, {updates, control});
    node->op_params[7] = slots;
    return node;
}
ggml_tensor *metal_mtp_pick(ggml_context *c, ggml_tensor *head, ggml_tensor *hidden) {
    constexpr int tile = 128;
    constexpr int min_tiles = 128;
    const int64_t block = ggml_blck_size(head->type);
    if (head->type != GGML_TYPE_Q6_K || !ggml_is_matrix(head) || !ggml_is_vector(hidden) ||
        head->ne[0] != hidden->ne[0] ||
        hidden->type != GGML_TYPE_F32 || !ggml_is_contiguous(hidden) || !ggml_is_contiguous(head) ||
        !head->buffer || ggml_backend_buffer_is_host(head->buffer) || head->ne[0] % (4 * block) ||
        head->ne[1] < min_tiles * tile)
        return nullptr;

    // Only the proposer screens candidates. The target verifies every position against its full vocabulary.
    const int64_t prefix = head->ne[0] / 4;
    auto *weights = ggml_view_2d(c, head, prefix, head->ne[1], head->nb[1], 0);
    auto *scores = ggml_mul_mat(c, weights, ggml_view_1d(c, hidden, prefix, 0));
    const int tiles = (head->ne[1] + tile - 1) / tile;
    auto *best = op(c, SM_MTP_RERANK, GGML_TYPE_F32, 3 * tiles, 1, 1, {scores, head, hidden});
    best->op_params[7] = tile;
    return node(c, best, SM_TOP_REDUCE, GGML_TYPE_I32, 1, 1, tiles, 1, 0, false);
}
ggml_tensor *metal_select_tiles(ggml_context *c, ggml_tensor *partial, int num_tiles, int rows, int top_k) {
    if (num_tiles < 1 || num_tiles > 2048 || top_k < 1 || top_k > num_tiles)
        return nullptr;
    auto *t = op(c, SM_SELECT_TILES, GGML_TYPE_I32, top_k, 1, 1, {partial});
    t->op_params[7] = num_tiles;
    t->op_params[8] = rows;
    return t;
}
ggml_tensor *metal_mtp_subset_pick(ggml_context *c, ggml_tensor *head, ggml_tensor *hidden, ggml_tensor *tiles) {
    if (!tiles || head->type != GGML_TYPE_Q6_K || !ggml_is_matrix(head) || !ggml_is_vector(hidden) ||
        head->ne[0] != hidden->ne[0] || hidden->type != GGML_TYPE_F32 || !ggml_is_contiguous(hidden) ||
        !ggml_is_contiguous(head) || !head->buffer || ggml_backend_buffer_is_host(head->buffer) ||
        head->ne[0] % 1024 != 0)
        return nullptr;
    const int k_tiles = int(tiles->ne[0]);
    const int groups = k_tiles * 16;
    auto *best = op(c, SM_MTP_SUBSET, GGML_TYPE_F32, 3 * groups, 1, 1, {head, hidden, tiles});
    return node(c, best, SM_TOP_REDUCE, GGML_TYPE_I32, 1, 1, groups, 1, 0, false);
}
ggml_tensor *metal_route_top8(ggml_context *c, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights,
                              ggml_tensor *&jobs) {
    if (logits->type != GGML_TYPE_F32 || logits->ne[0] != 256 || logits->nb[0] != sizeof(float) ||
        logits->ne[1] < 1 || logits->ne[2] != 1 || logits->ne[3] != 1)
        return nullptr;
    const int rows = int(logits->ne[1]);
    const bool dedup = rows == 4;
    const int total_ints = 16 * rows + (dedup ? 64 : 0);
    auto *route = op(c, SM_ROUTE_TOP8, GGML_TYPE_I32, total_ints, 1, 1, {logits});
    ids = ggml_view_2d(c, route, 8, rows, 8 * sizeof(int), 0);
    weights = ggml_view_2d(c, route, 8, rows, 8 * sizeof(float), 8 * rows * sizeof(int));
    weights->type = GGML_TYPE_F32;
    jobs = dedup ? ggml_view_2d(c, route, 2, 32, 2 * sizeof(int), 16 * rows * sizeof(int)) : nullptr;
    return route;
}
ggml_tensor *metal_gate_up(ggml_context *c, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *x,
                           ggml_tensor *ids, ggml_tensor *live, ggml_tensor *jobs) {
    if (gate->type != up->type || !ggml_are_same_shape(gate, up) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(up) || !ggml_is_contiguous(x) || x->ne[0] % 256)
        return nullptr;
    switch (gate->type) {
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        break;
    default:
        return nullptr;
    }
    if (!ggml_is_contiguous(ids))
        ids = ggml_cont(c, ids);
    if (jobs && !live) {
        auto *t = op(c, SM_GATE_UP, GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1],
                     {x, ids, gate, up, jobs});
        t->op_params[7] = 2;
        return t;
    }
    auto args = {x, ids, gate, up, live};
    return live ? op(c, SM_GATE_UP, GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1], args)
                : op(c, SM_GATE_UP, GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1], {x, ids, gate, up});
}
ggml_tensor *metal_gate_up_inplace(ggml_context *c, ggml_tensor *mid, ggml_tensor *gate, ggml_tensor *up,
                                   ggml_tensor *x, ggml_tensor *ids, ggml_tensor *jobs, ggml_tensor *dep) {
    if (!mid || !jobs || gate->type != up->type || !ggml_are_same_shape(gate, up) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(up) || !ggml_is_contiguous(x) || x->ne[0] % 256)
        return nullptr;
    auto *t = ggml_custom_inplace(c, mid, nullptr, 0, require_metal, 1, nullptr);
    t->src[0] = x;
    t->src[1] = ids;
    t->src[2] = gate;
    t->src[3] = up;
    t->src[4] = jobs;
    t->src[5] = mid;
    t->src[6] = dep;
    t->op_params[6] = SM_GATE_UP;
    t->op_params[7] = 3;
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}
ggml_tensor *metal_down_exps(ggml_context *c, ggml_tensor *down, ggml_tensor *mid, ggml_tensor *ids_or_jobs,
                             bool dedup) {
    if (!ids_or_jobs || !ggml_is_contiguous(down) || !ggml_is_contiguous(mid) || mid->ne[0] % 256 != 0 ||
        mid->ne[1] != 8 || (dedup ? mid->ne[2] != 4 :
            (mid->ne[2] < 1 || mid->ne[2] > 4)))
        return nullptr;
    switch (down->type) {
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        break;
    default:
        return nullptr;
    }
    if (!dedup && !ggml_is_contiguous(ids_or_jobs))
        ids_or_jobs = ggml_cont(c, ids_or_jobs);
    auto *t = op(c, SM_DOWN_EXPS, GGML_TYPE_F32, down->ne[1], mid->ne[1], mid->ne[2], {mid, down, ids_or_jobs});
    t->op_params[7] = dedup ? 2 : 0;
    return t;
}
ggml_tensor *metal_down_exps_inplace(ggml_context *c, ggml_tensor *out, ggml_tensor *down, ggml_tensor *mid,
                                     ggml_tensor *jobs) {
    if (!out || !jobs || !ggml_is_contiguous(down) || !ggml_is_contiguous(mid) || mid->ne[0] % 256 != 0 ||
        mid->ne[1] != 8 || mid->ne[2] != 4)
        return nullptr;
    auto *t = ggml_custom_inplace(c, out, nullptr, 0, require_metal, 1, nullptr);
    t->src[0] = mid;
    t->src[1] = down;
    t->src[2] = jobs;
    t->src[3] = out;
    t->op_params[6] = SM_DOWN_EXPS;
    t->op_params[7] = 3;
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}
ggml_tensor *metal_live_ids(ggml_context *c, ggml_tensor *ids, ggml_tensor *live) {
    return op(c, SM_LIVE_IDS, GGML_TYPE_I32, ids->ne[0], ids->ne[1], 1, {ids, live});
}
ggml_tensor *metal_expert_sum(ggml_context *c, ggml_tensor *down, ggml_tensor *weights, ggml_tensor *shared,
                              ggml_tensor *live) {
    return live ? op(c, SM_EXPERT_SUM, GGML_TYPE_F32, down->ne[0], down->ne[2], 1,
                     {down, weights, shared, live})
                : op(c, SM_EXPERT_SUM, GGML_TYPE_F32, down->ne[0], down->ne[2], 1, {down, weights, shared});
}
ggml_tensor *metal_conv4(ggml_context *c, ggml_tensor *qkv, ggml_tensor *kernel, ggml_tensor *bank,
                         ggml_tensor *back, int slots, int norm_columns, float eps) {
    auto *t = op(c, SM_CONV4, GGML_TYPE_F32, qkv->ne[0], qkv->ne[1], 1, {qkv, kernel, bank, back});
    t->op_params[7] = slots > 0 ? slots : int(qkv->ne[1]);
    t->op_params[8] = norm_columns;
    memcpy(t->op_params + 9, &eps, sizeof(eps));
    return t;
}
ggml_tensor *metal_gate_norm(ggml_context *c, ggml_tensor *attn, ggml_tensor *gate, ggml_tensor *scale,
                             float eps, bool sigmoid, bool packed_half) {
    auto *t = op(c, SM_GATE_NORM, packed_half ? GGML_TYPE_F16 : GGML_TYPE_F32,
                 attn->ne[0], attn->ne[1], attn->ne[2], {attn, gate, scale});
    memcpy(t->op_params + 7, &eps, sizeof(eps));
    t->op_params[8] = sigmoid;
    return t;
}
ggml_tensor *metal_add_norm(ggml_context *c, ggml_tensor *x, ggml_tensor *branch, ggml_tensor *scale,
                            float eps, ggml_tensor *&sum, ggml_tensor *&norm) {
    int64_t w = x->ne[0], n = x->ne[1];
    auto *t = op(c, SM_ADD_NORM, GGML_TYPE_F32, 2 * w * n, 1, 1, {x, branch, scale});
    memcpy(t->op_params + 7, &eps, sizeof(eps));
    sum = ggml_view_2d(c, t, w, n, w * sizeof(float), 0);
    norm = ggml_view_2d(c, t, w, n, w * sizeof(float), w * n * sizeof(float));
    return t;
}
ggml_tensor *metal_features(ggml_context *c, ggml_tensor **features, size_t count) {
    auto *x = features[0];
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, count * x->ne[0], x->ne[1], 1, 1, features, count,
                             require_metal, 1, nullptr);
    t->op_params[6] = SM_FEATURES;
    t->op_params[7] = count;
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}

static bool sm_moe_mpp_type(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ4_NL:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ4_XS:
        return true;
    default:
        return false;
    }
}

static ggml_tensor *ensure_prefill_scratch(ggml_context *c, ggml_tensor *&slot, size_t min_bytes) {
    const int64_t need = int64_t((min_bytes + 255) & ~size_t(255));
    if (!slot) {
        slot = ggml_new_tensor_1d(c, GGML_TYPE_I8, need);
    } else if (slot->ne[0] < need) {
        slot->ne[0] = need;
        slot->nb[1] = slot->nb[2] = slot->nb[3] = size_t(need);
    }
    return slot;
}

ggml_tensor *metal_dense_gemm(ggml_context *c, ggml_tensor *w, ggml_tensor *x, ggml_tensor *&scratch_slot) {
    if (!sm_device_has_mpp() || !w || !x || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
        w->ne[0] != x->ne[0] || !w->buffer || ggml_backend_buffer_is_host(w->buffer) ||
        !ggml_is_contiguous(w) || (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16) ||
        x->nb[0] != ggml_type_size(x->type) ||
        (x->nb[1] % (4 * ggml_type_size(x->type))) != 0 ||
        (x->type == GGML_TYPE_F16 && !ggml_is_contiguous(x)))
        return nullptr;
    const int64_t K = w->ne[0], N = w->ne[1], M = x->ne[1];
    if (M < 256 || K < 256 || N < 32)
        return nullptr;
    switch (w->type) {
    case GGML_TYPE_Q8_0:
        if (K % 32 != 0) return nullptr;
        break;
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        if (K % 256 != 0) return nullptr;
        break;
    default:
        return nullptr;
    }
    SmDenseGemmOffsets lay;
    lay.init(uint32_t(M), uint32_t(N), uint32_t(K));
    auto *scratch = ensure_prefill_scratch(c, scratch_slot, lay.scratch_bytes);
    auto *out = op(c, SM_DENSE_GEMM, GGML_TYPE_F32, N, M, 1, {w, x, scratch});
    out->op_params[7] = int(M);
    out->op_params[8] = int(N);
    out->op_params[9] = int(K);
    return out;
}

ggml_tensor *metal_dense_hc_mix(ggml_context *c, ggml_tensor *w, ggml_tensor *x, ggml_tensor *normalized,
                               ggml_tensor *&scratch_slot) {
    auto *producer = normalized ? normalized->view_src : nullptr;
    const bool compact = normalized && normalized->type == GGML_TYPE_F16 && producer &&
                         producer->op == GGML_OP_CUSTOM && producer->op_params[6] == SM_HC_COMBINE_NORM &&
                         producer->op_params[11] == 2;
    if (!normalized || (!compact && normalized->type != GGML_TYPE_F32) || !ggml_is_contiguous(normalized) ||
        normalized->ne[0] != 2048 || normalized->ne[1] != 4 || normalized->ne[2] != x->ne[1] ||
        w->ne[1] != 8192 || w->ne[0] != 256)
        return nullptr;
    auto *out = metal_dense_gemm(c, w, x, scratch_slot);
    if (!out) return nullptr;
    out->ne[0] /= 4;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) out->nb[i] /= 4;
    if (compact) {
        const int64_t rows = x->ne[1], total = 8192 * rows;
        out->src[3] = ggml_view_3d(c, producer, 2048, 4, rows, 2048 * sizeof(float),
                                  8192 * sizeof(float), 0);
        out->src[4] = producer->src[3];
        out->src[5] = ggml_view_2d(c, producer, 4, rows, 4 * sizeof(float),
                                  size_t(total + total / 2) * sizeof(float));
        out->op_params[11] = 1;
    } else out->src[3] = normalized;
    out->op_params[10] = 1;
    return out;
}

ggml_tensor *metal_moe_prefill(ggml_context *c, ggml_tensor *&scratch_slot,
                               ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights,
                               ggml_tensor *res_gate, ggml_tensor *res_up, ggml_tensor *res_down,
                               ggml_tensor *shared_down, ggml_tensor *shared_gate,
                               ggml_tensor *done_routed,
                               ggml_tensor *stg_gate, ggml_tensor *stg_up,
                               ggml_tensor *stg_down, int loc_mode) {
    if (!sm_device_has_mpp_k4() || !x || !ids || !weights || !shared_down)
        return nullptr;
    ggml_tensor *eff_rg = res_gate ? res_gate : stg_gate;
    ggml_tensor *eff_ru = res_up   ? res_up   : stg_up;
    ggml_tensor *eff_rd = res_down ? res_down : stg_down;
    ggml_tensor *eff_sg = stg_gate ? stg_gate : eff_rg;
    ggml_tensor *eff_su = stg_up   ? stg_up   : eff_ru;
    ggml_tensor *eff_sd = stg_down ? stg_down : eff_rd;
    if (!eff_rg || !eff_ru || !eff_rd || eff_rg->type != eff_ru->type ||
        !sm_moe_mpp_type(eff_rg->type) || !sm_moe_mpp_type(eff_rd->type))
        return nullptr;
    if ((loc_mode == 1 || loc_mode == 2) && !done_routed)
        return nullptr;
    if (loc_mode == 2 && (!stg_gate || !stg_up || !stg_down ||
                          stg_gate->type != eff_rg->type || stg_up->type != eff_ru->type ||
                          stg_down->type != eff_rd->type))
        return nullptr;

    const int64_t hidden = x->ne[0], rows = x->ne[1], top = ids->ne[0], inner = eff_rg->ne[1];
    if (rows < 256 || top != 8 || ids->ne[1] != rows || weights->ne[0] != top || weights->ne[1] != rows ||
        hidden % 256 != 0 || inner % 64 != 0 || inner % 32 != 0 ||
        eff_rg->ne[0] != hidden || eff_rd->ne[0] != inner || eff_rd->ne[1] != hidden ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || (x->nb[1] % (4 * sizeof(float))) != 0 ||
        shared_down->type != GGML_TYPE_F32 || shared_down->ne[0] != hidden || shared_down->ne[1] != rows ||
        shared_down->nb[0] != sizeof(float) || (shared_down->nb[1] % sizeof(float)) != 0)
        return nullptr;
    if (!ggml_is_contiguous(eff_rg) || !ggml_is_contiguous(eff_ru) || !ggml_is_contiguous(eff_rd) ||
        !ggml_is_contiguous(eff_sg) || !ggml_is_contiguous(eff_su) || !ggml_is_contiguous(eff_sd))
        return nullptr;

    if (!ggml_is_contiguous(ids))
        ids = ggml_cont(c, ids);
    if (!ggml_is_contiguous(weights))
        weights = ggml_cont(c, weights);
    if (shared_gate && (shared_gate->type != GGML_TYPE_F32 || shared_gate->ne[0] != 1 ||
                        shared_gate->ne[1] != rows || shared_gate->nb[0] != sizeof(float) ||
                        (shared_gate->nb[1] % sizeof(float)) != 0)) {
        shared_down = ggml_mul(c, shared_down, ggml_sigmoid(c, ggml_is_contiguous(shared_gate)
                                                                   ? shared_gate
                                                                   : ggml_cont(c, shared_gate)));
        shared_gate = nullptr;
    }

    constexpr uint32_t n_expert = 256;
    SmMoePrefillOffsets lay;
    lay.init(uint32_t(rows), uint32_t(top), n_expert, uint32_t(hidden), uint32_t(inner));
    auto *scratch = ensure_prefill_scratch(c, scratch_slot, lay.max_scratch_bytes);

    ggml_tensor *plan_hs = nullptr;
    if (loc_mode == 0) {
        plan_hs = op(c, SM_MOE_GU_PREFILL, GGML_TYPE_F32, int64_t(lay.plan_hs_bytes / sizeof(float)), 1, 1,
                     {x, ids, weights, scratch, eff_rg, eff_ru, eff_sg, eff_su});
    } else {
        plan_hs = op(c, SM_MOE_GU_PREFILL, GGML_TYPE_F32, int64_t(lay.plan_hs_bytes / sizeof(float)), 1, 1,
                     {x, ids, weights, scratch, eff_rg, eff_ru, eff_sg, eff_su, done_routed});
    }
    plan_hs->op_params[7]  = int(rows);
    plan_hs->op_params[8]  = int(top);
    plan_hs->op_params[9]  = int(hidden);
    plan_hs->op_params[10] = int(inner);
    plan_hs->op_params[11] = loc_mode;

    const bool has_gate = shared_gate != nullptr;
    ggml_tensor *out = has_gate
        ? op(c, SM_MOE_DN_PREFILL, GGML_TYPE_F32, hidden, rows, 1,
             {plan_hs, scratch, eff_rd, eff_sd, shared_down, shared_gate})
        : op(c, SM_MOE_DN_PREFILL, GGML_TYPE_F32, hidden, rows, 1,
             {plan_hs, scratch, eff_rd, eff_sd, shared_down});
    out->op_params[7]  = int(rows);
    out->op_params[8]  = int(top);
    out->op_params[9]  = int(hidden);
    out->op_params[10] = int(inner);
    out->op_params[11] = has_gate ? 1 : 0;

    return out;
}
} // namespace slave::native
