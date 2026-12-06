#include "operators.hpp"
#include "dispatch.h"
#include "ggml-backend.h"
#include <cstring>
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
ggml_tensor *round_live(ggml_context *c, ggml_tensor *score) {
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
ggml_tensor *metal_gdn128(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                          ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias, ggml_tensor *rate,
                          ggml_tensor *storage, ggml_tensor *control, int update_slots) {
    auto *node = op(c, SM_GDN128, GGML_TYPE_F32, v->ne[0], v->ne[1], v->ne[2],
                    {q, k, v, alpha, beta, bias, rate, storage, control});
    node->op_params[7] = update_slots;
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
ggml_tensor *metal_gate_up(ggml_context *c, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *x,
                           ggml_tensor *ids, ggml_tensor *live) {
    if (gate->type != up->type || !ggml_are_same_shape(gate, up) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(up) || !ggml_is_contiguous(x) || x->ne[0] % 256)
        return nullptr;
    switch (gate->type) {
    case GGML_TYPE_IQ2_S:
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
    auto args = {x, ids, gate, up, live};
    return live ? op(c, SM_GATE_UP, GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1], args)
                : op(c, SM_GATE_UP, GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1], {x, ids, gate, up});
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
                         ggml_tensor *back, ggml_tensor *&history) {
    int64_t channels = qkv->ne[0], rows = qkv->ne[1], plane = channels * rows;
    auto *t = op(c, SM_CONV4, GGML_TYPE_F32, plane * 4, 1, 1, {qkv, kernel, bank, back});
    history = ggml_view_2d(c, t, channels * 3, rows, channels * 3 * sizeof(float), plane * sizeof(float));
    return ggml_view_2d(c, t, channels, rows, channels * sizeof(float), 0);
}
ggml_tensor *metal_gate_norm(ggml_context *c, ggml_tensor *attn, ggml_tensor *gate, ggml_tensor *scale,
                             float eps, bool sigmoid) {
    auto *t = op(c, SM_GATE_NORM, GGML_TYPE_F32, attn->ne[0], attn->ne[1], attn->ne[2], {attn, gate, scale});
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
} // namespace slave::native
