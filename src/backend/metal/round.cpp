#include "operators.hpp"
#include "expert_miss_grid.hpp"
#include "dispatch.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "graph/spec_ops.hpp"
#include "graph/dflash_tree_abi.h"
#include "model/expert_planes.hpp"
#include <algorithm>
#include <unordered_map>
namespace qwenedge::native {
static void require_metal(ggml_tensor *, int, int, void *) { GGML_ABORT("Metal operation assigned to CPU"); }
static ggml_tensor *node(ggml_context *c, ggml_tensor *src, qwenedge_metal_op op, ggml_type type, int width,
                         int rows, int a, int b, int d, int e) {
    auto *t = ggml_custom_4d(c, type, width, rows, 1, 1, &src, 1, require_metal, 1, nullptr);
    int params[]{op, a, b, d, e};
    std::copy_n(params, 5, t->op_params + 6);
    t->op_params[14] = QWENEDGE_METAL_TAG;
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

static ggml_tensor *op(ggml_context *c, qwenedge_metal_op kind, ggml_type type, int64_t a, int64_t b, int64_t d,
                       std::initializer_list<ggml_tensor *> src) {
    ggml_tensor *inputs[GGML_MAX_SRC];
    std::copy(src.begin(), src.end(), inputs);
    auto *t = ggml_custom_4d(c, type, a, b, d, 1, inputs, src.size(), require_metal, 1, nullptr);
    t->op_params[6] = kind;
    t->op_params[14] = QWENEDGE_METAL_TAG;
    return t;
}
ggml_tensor *metal_kv_event(ggml_context *c, void *events, int ordinal, bool publish,
                            ggml_tensor *storage, ggml_tensor *dep, ggml_tensor *previous) {
    auto *t = op(c, publish ? SM_KV_PUBLISH : SM_KV_READY, GGML_TYPE_I32, 1, 1, 1,
                 {storage, dep, previous});
    t->op_params[7] = ordinal;
    std::memcpy(t->op_params + 10, &events, sizeof(events));
    ggml_set_name(t, publish ? "kv_publish" : "kv_ready");
    return t;
}
ggml_tensor *metal_kv_pref_publish(ggml_context *c, void *events, int ordinal,
                                   ggml_tensor *storage, ggml_tensor *dep, ggml_tensor *previous) {
    auto *t = op(c, SM_KV_PREF_PUBLISH, GGML_TYPE_I32, 1, 1, 1,
                 {storage, dep, previous});
    t->op_params[7] = ordinal;
    std::memcpy(t->op_params + 10, &events, sizeof(events));
    ggml_set_name(t, "kv_pref_publish");
    return t;
}
static constexpr int hc_packed_tag=0x48435031;
static bool hc_pack_rows(int rows){return rows>=1 && rows<=8;}
static void hc_pack_mark(ggml_tensor*t,int packed_words,int source_words){
    t->op_params[12]=hc_packed_tag;t->op_params[13]=packed_words;t->op_params[15]=source_words;
}
ggml_tensor *metal_hc_prepacked_bf16(ggml_context*c,ggml_tensor*x){
    if(!x || x->type!=GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_contiguous(x) || x->ne[1]>8)return nullptr;
    auto *root=x;size_t offset=0;
    while(root->view_src){offset+=root->view_offs;root=root->view_src;}
    if(root->op!=GGML_OP_CUSTOM || root->op_params[12]!=hc_packed_tag ||
       offset!=size_t(root->op_params[15])*4)return nullptr;
    auto *view=ggml_view_2d(c,root,x->ne[0]/2,16,x->ne[0]*2,size_t(root->op_params[13])*4);
    view->type=GGML_TYPE_BF16;view->ne[0]=x->ne[0];view->nb[0]=2;
    return view;
}
ggml_tensor *metal_hc_combine(ggml_context *c, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject) {
    return op(c, SM_HC_COMBINE, GGML_TYPE_F32, residual->ne[0], residual->ne[1], residual->ne[2],
              {residual, output, inject});
}
ggml_tensor *metal_tree_mask(ggml_context *c, ggml_tensor *positions, ggml_tensor *tree,
                            int window, int sliding, ggml_tensor *base) {
    auto *t = op(c, SM_TREE_MASK, GGML_TYPE_F16, window, positions->ne[0], 1, {positions, tree});
    t->src[2] = base;
    t->op_params[7] = sliding;
    return t;
}
ggml_tensor *metal_tree_index_scores(ggml_context *c, ggml_tensor *scores, ggml_tensor *query,
    ggml_tensor *current, ggml_tensor *ring, ggml_tensor *norm, ggml_tensor *positions, ggml_tensor *tree,
    int ratio, int rot_dims, float eps, float rope_base) {
    GGML_ASSERT(query->ne[0] == 128 && query->type == GGML_TYPE_F32 && current->ne[0] == 128);
    auto *t = op(c, SM_TREE_INDEX_SCORES, GGML_TYPE_F32, scores->ne[0], scores->ne[1], 1,
        {scores, query, current, ring, norm, positions, tree});
    t->op_params[7] = ratio; t->op_params[8] = rot_dims;
    const float theta = std::pow(rope_base, -2.f / float(rot_dims));
    std::memcpy(t->op_params + 9, &eps, 4); std::memcpy(t->op_params + 10, &theta, 4);
    return t;
}
ggml_tensor *metal_tree_cells(ggml_context *c, ggml_tensor *selected, ggml_tensor *positions, ggml_tensor *tree) {
    return op(c, SM_TREE_CELLS, GGML_TYPE_I32, selected->ne[0], selected->ne[1], 1,
              {selected, positions, tree});
}
ggml_tensor *metal_tree_commit(ggml_context *c, ggml_tensor *storage, ggml_tensor *control,
                              int kind, int columns, int start, int slots) {
    GGML_ASSERT(storage->type == GGML_TYPE_F32 || storage->type == GGML_TYPE_F16 || storage->type == GGML_TYPE_I8);
    auto *t = op(c, SM_TREE_COMMIT, GGML_TYPE_I32, 1, 1, 1, {storage, control});
    t->op_params[7] = kind; t->op_params[8] = columns;
    t->op_params[9] = start; t->op_params[10] = slots;
    return t;
}
ggml_tensor *metal_tree_commit_batch(ggml_context *c, ggml_tensor *storage, ggml_tensor *control, ggml_tensor *descriptors) {
    GGML_ASSERT(storage->type==GGML_TYPE_I8 && descriptors->type==GGML_TYPE_I32 && descriptors->ne[0]==8);
    return op(c,SM_TREE_COMMIT_BATCH,GGML_TYPE_I32,1,1,1,{storage,control,descriptors});
}
ggml_tensor *metal_hc_combine_norm(ggml_context *c, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject,
                                   ggml_tensor *gamma, float eps, ggml_tensor *&combined, ggml_tensor *&normalized,
                                   ggml_tensor **packed_normalized, bool compact) {
    const int64_t hidden = residual->ne[0], hc = residual->ne[1], rows = residual->ne[2];
    const int64_t total = hidden * hc * rows;
    compact = compact && packed_normalized && rows >= 256 && hidden == 2048 && hc == 4;
    const bool pack=hc_pack_rows(rows) && hidden==2048 && hc==4;
    const int64_t storage = compact ? total + total / 2 + hc * rows : 2 * total+(pack?hidden*hc*8:0);
    auto *t = op(c, SM_HC_COMBINE_NORM, GGML_TYPE_F32, storage, 1, 1,
                 {residual, output, inject, gamma});
    t->op_params[7] = int(hidden);
    t->op_params[8] = int(hc);
    t->op_params[9] = int(rows);
    std::memcpy(t->op_params + 10, &eps, sizeof(float));
    t->op_params[11] = compact ? 2 : 0;
    if(pack)hc_pack_mark(t,2*total,total);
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
    const bool pack=has_norm && hc_pack_rows(rows) && hidden==2048 && hc==4;
    auto *t = has_norm ? op(c, SM_EXPERT_HC_COMBINE, GGML_TYPE_F32, 2 * total+(pack?hidden*hc*8:0), 1, 1,
                            {residual, down, weights, s_down, s_gate, inject, gamma})
                       : op(c, SM_EXPERT_HC_COMBINE, GGML_TYPE_F32, total, 1, 1,
                            {residual, down, weights, s_down, s_gate, inject});
    t->op_params[7] = int(rows);
    t->op_params[8] = has_norm ? 1 : 0;
    if(pack)hc_pack_mark(t,2*total,total);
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
    const int64_t total=int64_t(rank+(has_inj?hc:0))*rows;
    const bool pack=hc_pack_rows(rows);
    const bool project = rank==256 && hc==4 &&
        rows>=1 && rows<=8 && both->op==GGML_OP_CUSTOM &&
        both->op_params[6]==SM_DENSE_PROJECT_PLANES && both->op_params[10]==4 &&
        both->ne[0]==rank+hc && both->op_params[9]==0;
    if (project) {
        // The split-K reducer already visits each projection element. Apply
        // the identical activation there and write the existing packed ABI.
        auto *t=op(c,SM_DENSE_PROJECT_PLANES,GGML_TYPE_F32,total+(pack?rank*8:0),1,1,
                   {both->src[0],both->src[1],both->src[2],both->src[3]});
        std::memcpy(t->op_params,both->op_params,sizeof(t->op_params));
        t->op_params[11]=rows|(has_inj<<16);
        if(pack)hc_pack_mark(t,total,0);
        lo=ggml_view_2d(c,t,rank,rows,rank*sizeof(float),0);
        if(inject)*inject=ggml_view_2d(c,t,hc,rows,hc*sizeof(float),size_t(rank)*rows*sizeof(float));
        return t;
    }
    auto *t = op(c, SM_HC_ACTIVATE, GGML_TYPE_F32, total+(pack?rank*8:0), 1, 1, {both});
    if(pack)hc_pack_mark(t,total,0);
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
                            ggml_tensor *kernel, ggml_tensor *gated, ggml_tensor *x, int ngram, int slots,
                            ggml_tensor *tree) {
    auto *t = op(c, SM_PLE_CONV, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2],
                 {normed, state, snapshot, kernel, gated, x});
    t->op_params[7] = ngram;
    t->op_params[8] = slots;
    t->src[6] = tree;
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
ggml_tensor *metal_ssd_qsa_scores(ggml_context *c, ggml_tensor *pool, ggml_tensor *queries,
                                  ggml_tensor *positions, ggml_tensor *dependency) {
    GGML_ASSERT(queries->ne[0] == 128 && queries->ne[1] == 4 * positions->ne[0]);
    if (positions->ne[0] < 16) {
        GGML_ASSERT(queries->type == GGML_TYPE_F32);
        queries = ggml_pad(c, queries, 0, 64 - int(queries->ne[1]), 0, 0);
    }
    if (queries->type != GGML_TYPE_F16)
        queries = ggml_cast(c, queries, GGML_TYPE_F16);
    const int64_t blocks = pool->ne[1];
    const bool use_cmax = (blocks % 64 == 0);
    auto *t = op(c, SM_SSD_QSA_SCORES, GGML_TYPE_F16,
                 use_cmax ? (blocks + blocks / 64) : blocks,
                 positions->ne[0], 1, {pool, queries, positions, dependency});
    t->op_params[7] = int(blocks);
    t->op_params[8] = use_cmax ? 1 : 0;
    return t;
}
ggml_tensor *metal_qsa_relu_sum(ggml_context *c, ggml_tensor *scores, int groups, int heads, int rows,
                                bool emit_cmax) {
    const int n_chunks = (emit_cmax && groups >= 4096) ? ((groups + 63) / 64) : 0;
    auto *t = op(c, SM_QSA_RELU_SUM, GGML_TYPE_F32, groups + n_chunks, rows, 1, {scores});
    t->op_params[7] = groups;
    t->op_params[8] = heads;
    t->op_params[9] = rows;
    t->op_params[10] = n_chunks;
    return t;
}
ggml_tensor *metal_qsa_select_cells(ggml_context *c, ggml_tensor *scores, ggml_tensor *positions,
                                    int n_sel, int pool, int top, ggml_tensor *dependency, bool ssd_index) {
    auto *t = dependency ? op(c, SM_QSA_SELECT_CELLS, GGML_TYPE_I32, n_sel, scores->ne[1], 1, {scores, positions, dependency})
                         : op(c, SM_QSA_SELECT_CELLS, GGML_TYPE_I32, n_sel, scores->ne[1], 1, {scores, positions});
    t->op_params[7] = pool;
    t->op_params[8] = top;
    t->op_params[9] = ssd_index;
    GGML_ASSERT(!ssd_index || (n_sel == 2080 && pool == 4 && top == 512 &&
                ggml_is_contiguous(scores)));
    return t;
}
// The verification mailbox has one writer and is consumed only after its
// publish event. Give the selector that destination before graph expansion,
// keeping scores, positions and any index update in their original bindings.
ggml_tensor *metal_ssd_publish_selection(ggml_context *c, ggml_tensor *selection, ggml_tensor *table) {
    if (!qwenedge_metal_handles(selection) || selection->op_params[6] != SM_QSA_SELECT_CELLS ||
        !selection->op_params[9] || selection->src[3] || table->type != GGML_TYPE_I32 ||
        !ggml_are_same_shape(selection, table) || !ggml_is_contiguous(table))
        return ggml_cpy(c, selection, table);
    auto *t = ggml_custom_inplace(c, table, nullptr, 0, require_metal, 1, nullptr);
    std::memcpy(t->op_params, selection->op_params, sizeof(t->op_params));
    const int inputs = selection->src[2] ? 3 : 2;
    std::copy_n(selection->src, inputs, t->src);
    t->src[inputs] = table;
    return t;
}
static ggml_tensor *ensure_prefill_scratch(ggml_context *, ggml_tensor *&, size_t);
ggml_tensor *metal_ssd_qsa_tiled(ggml_context *c, ggml_tensor *pool, ggml_tensor *queries,
                                  ggml_tensor *positions, ggml_tensor *dependency, ggml_tensor *&scratch) {
    const auto n = positions->ne[0], blocks = pool->ne[1];
    // Cap FP16 score scratch at 64 MiB while keeping power-of-2 row tiles >= 16.
    int tile = 256;
    constexpr int64_t kMaxScoreBytes = 64ll << 20;
    while (tile > 16 && int64_t(tile) * blocks * int64_t(sizeof(ggml_fp16_t)) > kMaxScoreBytes)
        tile /= 2;
    // Short final tiles may use GGML's vector reduction in the previous graph.
    if (n <= tile || (n % tile != 0 && n % tile < 16) || blocks <= 256 ||
        blocks % 64 || pool->type != GGML_TYPE_F16 || pool->ne[0] != 128 || !ggml_is_contiguous(pool) ||
        queries->type != GGML_TYPE_F16 || queries->ne[0] != 128 || queries->ne[1] != n * 4 ||
        !ggml_is_contiguous(queries) || positions->type != GGML_TYPE_I32 || !ggml_is_contiguous(positions) ||
        !sm_device_has_ssd_qsa()) return nullptr;
    const size_t score_bytes = size_t(blocks) * size_t(tile) * sizeof(ggml_fp16_t);
    const size_t cmax_bytes = size_t(blocks / 64) * size_t(tile) * sizeof(ggml_fp16_t);
    auto *scores = ensure_prefill_scratch(c, scratch, score_bytes + cmax_bytes);
    auto *t = op(c, SM_SSD_QSA_TILED, GGML_TYPE_I32, 2080, n, 1,
                 {pool, queries, positions, scores, dependency});
    t->op_params[7] = tile;
    return t;
}
ggml_tensor *metal_qsa_cache_q8(ggml_context *c,ggml_tensor *k,ggml_tensor *v,ggml_tensor *positions,ggml_tensor *qk,ggml_tensor *qv,ggml_tensor *scales){
    GGML_ASSERT(k->type==GGML_TYPE_F32&&v->type==GGML_TYPE_F32&&k->ne[0]==256);
    GGML_ASSERT(qk->type==GGML_TYPE_I8&&qv->type==GGML_TYPE_I8&&scales->type==GGML_TYPE_F32);
    return op(c,SM_QSA_CACHE_Q8,GGML_TYPE_I32,1,1,1,{k,v,positions,qk,qv,scales});
}
ggml_tensor *metal_qsa_dense_cells(ggml_context *c, ggml_tensor *positions, ggml_tensor *tree, int window) {
    auto *t = op(c, SM_QSA_DENSE_CELLS, GGML_TYPE_I32, (window + 31) & ~31, positions->ne[0], 1,
                 {positions, tree ? tree : positions});
    t->op_params[7] = tree != nullptr;
    t->op_params[8] = window;
    return t;
}
ggml_tensor *metal_qsa_selected_mask(ggml_context *c, ggml_tensor *sel_ids, int window) {
    return op(c, SM_QSA_SELECTED_MASK, GGML_TYPE_F16, window, sel_ids->ne[1], 1, {sel_ids});
}
ggml_tensor *metal_qsa_sparse_attn(ggml_context *c, ggml_tensor *q, ggml_tensor *k_cache, ggml_tensor *v_cache,
                                   ggml_tensor *sel_ids, float scale, ggml_tensor *&scratch_slot,ggml_tensor *kv_scales,ggml_tensor *cache_dependency, int logical_window) {
    const int rows = int(q->ne[2]);
    if(rows<=8 && logical_window<=24576 && sm_device_has_qsa_group() &&
       q->ne[0]==256 && q->ne[1]==k_cache->ne[1]*8 && k_cache->ne[2]<=24576){
        constexpr int splits=32;
        auto*partial=op(c,SM_QSA_SPARSE_ATTN_SPLITK,GGML_TYPE_F32,258*q->ne[1],splits,rows,{q,k_cache,v_cache,sel_ids});
        std::memcpy(partial->op_params+7,&scale,sizeof(scale));partial->op_params[8]=splits;partial->op_params[9]=1;
        SmQsaGroupOffsets lay;lay.init(rows,k_cache->ne[2],k_cache->ne[1],8);
        partial->src[4]=ensure_prefill_scratch(c,scratch_slot,lay.scratch_bytes);
        auto*reduced=op(c,SM_QSA_SPARSE_ATTN_REDUCE,GGML_TYPE_F32,q->ne[0],q->ne[1],rows,{partial});
        reduced->op_params[7]=splits;
        if (kv_scales) {
            GGML_ASSERT(k_cache->type == GGML_TYPE_I8 && v_cache->type == GGML_TYPE_I8);
            partial->src[5] = kv_scales;
            partial->src[6] = cache_dependency;
            partial->op_params[10] = 1;
            reduced->op_params[8] = 1; // Q8 splits always use the packed reduction layout.
        }
        return reduced;
    }
    if (kv_scales) {
        GGML_ASSERT(k_cache->type == GGML_TYPE_I8 && v_cache->type == GGML_TYPE_I8);
        if (rows <= 8) {
            const int tiles = (int(sel_ids->ne[0]) + 31) / 32;
            const int target = rows == 1 ? 16 : (rows <= 4 ? 8 : 4);
            const int splits = std::clamp(tiles, 1, target);
            if (splits > 1 && sm_device_has_mpp() && sm_device_has_ssd_verify() &&
                q->type == GGML_TYPE_F32 && q->ne[0] == 256 && q->ne[1] == 16 &&
                k_cache->ne[0] == 256 && k_cache->ne[1] == 2 &&
                ggml_are_same_shape(k_cache, v_cache) && ggml_are_same_stride(k_cache, v_cache) &&
                k_cache->nb[1] == 256 && (k_cache->nb[2] == 512 || k_cache->nb[2] == 1024) &&
                k_cache->ne[2] <= INT32_MAX / 1024 && sel_ids->type == GGML_TYPE_I32 &&
                sel_ids->ne[0] > 0 && (sel_ids->ne[0] % 32) == 0 && sel_ids->ne[1] == rows &&
                ggml_is_contiguous(sel_ids)) {
                auto *partial = op(c, SM_QSA_SPARSE_ATTN_SPLITK, GGML_TYPE_F32, 258 * q->ne[1], splits, rows,
                                   {q, k_cache, v_cache, sel_ids, nullptr, kv_scales, cache_dependency});
                std::memcpy(partial->op_params + 7, &scale, sizeof(scale));
                partial->op_params[8] = splits;
                partial->op_params[10] = 1;
                GGML_ASSERT(metal_ssd_stage_verify(c, partial, scratch_slot));
                auto *reduced = op(c, SM_QSA_SPARSE_ATTN_REDUCE, GGML_TYPE_F32, q->ne[0], q->ne[1], rows, {partial});
                reduced->op_params[7] = splits;
                return reduced;
            }
        }
        const bool grouped = sm_device_has_qsa_group() && k_cache->ne[2] <= 24576 && logical_window <= 24576;
        const bool ssd_flash_q8 = !grouped && rows > 8 && q->ne[0] == 256 && q->ne[1] == k_cache->ne[1] * 8 &&
                                  sm_device_has_ssd_flash();
        auto *t = op(c, (grouped || ssd_flash_q8) ? SM_QSA_SPARSE_ATTN : SM_QSA_ATTN_Q8,
                     GGML_TYPE_F32, q->ne[0], q->ne[1], rows,
                     {q, k_cache, v_cache, sel_ids, nullptr, kv_scales, cache_dependency});
        std::memcpy(t->op_params + 7, &scale, sizeof(scale));
        if (grouped) {
            SmQsaGroupOffsets lay;
            lay.init(rows, k_cache->ne[2], k_cache->ne[1], 2);
            t->src[4] = ensure_prefill_scratch(c, scratch_slot, lay.scratch_bytes);
            t->op_params[8] = 1;
            t->op_params[9] = 1;
        } else if (ssd_flash_q8) {
            t->op_params[10] = 1;
            t->op_params[11] = 1;
        }
        return t;
    }
    GGML_ASSERT(k_cache->type == GGML_TYPE_F16 && v_cache->type == GGML_TYPE_F16);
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
        k_cache->ne[2] <= 16384 && logical_window<=16384) {
        SmQsaGroupOffsets lay;
        constexpr int query_group = 2;
        lay.init(uint32_t(rows), uint32_t(k_cache->ne[2]), uint32_t(k_cache->ne[1]), query_group);
        t->src[4] = ensure_prefill_scratch(c, scratch_slot, lay.scratch_bytes);
        t->op_params[8] = 1;
        t->op_params[9] = 0;
    }
    return t;
}
bool metal_ssd_stage_verify(ggml_context *c, ggml_tensor *partial, ggml_tensor *&scratch) {
    if (!partial || partial->op != GGML_OP_CUSTOM || partial->op_params[14] != QWENEDGE_METAL_TAG ||
        partial->op_params[6] != SM_QSA_SPARSE_ATTN_SPLITK || partial->op_params[9] || partial->src[4])
        return false;
    const auto *q = partial->src[0], *k = partial->src[1], *v = partial->src[2], *ids = partial->src[3];
    const bool quantized = partial->op_params[10] != 0;
    const bool rows_ok = q->ne[2] >= 1 && q->ne[2] <= 8 && ids->ne[0] > 0 && (ids->ne[0] % 32) == 0 && ids->ne[1] == q->ne[2];
    const bool kv_ok = quantized
        ? (k->type == GGML_TYPE_I8 && v->type == GGML_TYPE_I8 && partial->src[5] != nullptr &&
           (k->nb[2] == 512 || k->nb[2] == 1024) && k->nb[1] == 256)
        : (k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
           (k->nb[2] == 1024 || k->nb[2] == 2048) && k->nb[1] == 512);
    if (q->type != GGML_TYPE_F32 || q->ne[0] != 256 || q->ne[1] != 16 || !rows_ok ||
        !kv_ok || k->ne[0] != 256 || k->ne[1] != 2 || !ggml_are_same_shape(k, v) || !ggml_are_same_stride(k, v) ||
        k->ne[2] > INT32_MAX / 1024 || ids->type != GGML_TYPE_I32 ||
        !ggml_is_contiguous(ids) || !sm_device_has_mpp() || !sm_device_has_ssd_verify()) return false;
    partial->src[4] = ensure_prefill_scratch(c, scratch, SmSsdVerifyOffsets(partial).bytes);
    partial->op_params[13] = 1;
    return true;
}

ggml_tensor *metal_gdn128(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                          ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias, ggml_tensor *rate,
                          ggml_tensor *storage, ggml_tensor *control, int update_slots, bool chunked,
                          ggml_tensor *&scratch_slot, ggml_tensor *tree, bool tape_records) {
    auto *node = op(c, chunked ? SM_GDN_CHUNK128 : SM_GDN128, GGML_TYPE_F32, v->ne[0], v->ne[1], v->ne[2],
                    {q, k, v, alpha, beta, bias, rate, storage, control});
    node->op_params[7] = update_slots;
    node->op_params[9] = chunked && update_slots > 0 && tape_records;
    if (tree) {
        GGML_ASSERT(!chunked && update_slots > 0 && v->ne[2] <= 8);
        node->src[9] = tree;
    }
    if (chunked && v->ne[2] >= 256 && sm_device_has_mpp()) {
        const size_t packet_bytes = size_t((v->ne[2]+15)/16)*v->ne[1]*9344;
        node->src[9] = ensure_prefill_scratch(c, scratch_slot, packet_bytes);
        node->op_params[8] = 1;
    }
    return node;
}
ggml_tensor *metal_gdn_tree_gate(ggml_context *c,ggml_tensor *mixed,ggml_tensor *alpha,ggml_tensor *beta,
    ggml_tensor *bias,ggml_tensor *rate,ggml_tensor *bank,ggml_tensor *control,int slots,
    ggml_tensor *tree,ggml_tensor *gate,ggml_tensor *scale,int hk,float eps,bool sigmoid) {
    GGML_ASSERT(mixed->type==GGML_TYPE_F32 && ggml_is_matrix(mixed) && mixed->ne[0]==128*(2*hk+gate->ne[1]));
    GGML_ASSERT(tree && slots>0 && mixed->ne[1]<=8 && gate->ne[0]==128);
    auto*t=op(c,SM_GDN_TREE_GATE,GGML_TYPE_F32,128,gate->ne[1],mixed->ne[1],
        {mixed,alpha,beta,bias,rate,bank,control,tree,gate});
    t->src[9]=scale;
    t->op_params[7]=slots;t->op_params[8]=hk;
    memcpy(t->op_params+9,&eps,4);t->op_params[10]=sigmoid;
    return t;
}
ggml_tensor *metal_gdn_tree_conv_gate(ggml_context*c,ggml_tensor*old) {
    if (old->op_params[6] != SM_GDN_TREE_GATE) return nullptr;
    // Keep the existing fusion policy independent of the history offset.
    // A full-width bank also serves shorter trees at the end of a request.
    if (old->op_params[7] != int(QWENEDGE_DFLASH_QUERY_ROWS)) return nullptr;
    auto*mixed=old->src[0];
    if(mixed->op!=GGML_OP_CUSTOM || mixed->op_params[6]!=SM_CONV4 ||
       !mixed->src[4] || !mixed->op_params[8] || !mixed->op_params[10])return nullptr;
    auto*qkv=mixed->src[0],*alpha=old->src[1],*beta=old->src[2],*gate=old->src[8];
    auto*packed=qkv->view_src,*ba=beta->view_src;
    const int hv=old->ne[1],hk=old->op_params[8],ch=128*(2*hk+hv);
    if(!packed || !ba || alpha->view_src!=ba || gate->view_src!=packed ||
       qkv->view_offs!=0 || beta->view_offs!=0 || alpha->view_offs!=size_t(hv)*4 ||
       gate->view_offs!=size_t(ch)*4 || packed->ne[0]!=ch+128*hv || ba->ne[0]!=2*hv ||
       packed->type!=GGML_TYPE_F32 || ba->type!=GGML_TYPE_F32)return nullptr;
    auto*t=op(c,SM_GDN_TREE_CONV_GATE,GGML_TYPE_F32,128,hv,old->ne[2],
        {packed,ba,mixed->src[2],old->src[3],old->src[4],old->src[5],old->src[6],old->src[7],mixed->src[1]});
    t->src[9]=old->src[9];std::memcpy(t->op_params+7,old->op_params+7,4*sizeof(int));
    return t;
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
ggml_tensor *metal_select_tiles(ggml_context *c, ggml_tensor *partial, ggml_tensor *tile_ema,
                                int num_tiles, int rows, int top_k, bool reset_ema) {
    if (num_tiles < 1 || num_tiles > 2048 || top_k < 1 || top_k > num_tiles)
        return nullptr;
    auto *t = tile_ema
        ? op(c, SM_SELECT_TILES, GGML_TYPE_I32, top_k, 1, 1, {partial, tile_ema})
        : op(c, SM_SELECT_TILES, GGML_TYPE_I32, top_k, 1, 1, {partial});
    t->op_params[7] = num_tiles;
    t->op_params[8] = rows;
    t->op_params[9] = (reset_ema ? 1 : 0) | (tile_ema ? 2 : 0);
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
// Keep the existing CPU four-row descriptor ABI, but coalesce its two
// groups once before projections. The GPU result is reused by gate/up/down.
static ggml_tensor* expert_merge_jobs(ggml_context*c,ggml_tensor*jobs,int rows,int hidden,int ffn,ggml_tensor*dependency=nullptr){
    if(!jobs||rows<1||rows>8)return jobs;
    const int count=int(jobs->ne[1]);
    auto*t=dependency?op(c,SM_EXPERT_MERGE_JOBS,GGML_TYPE_I32,4,count+7,1,{jobs,dependency})
                      :op(c,SM_EXPERT_MERGE_JOBS,GGML_TYPE_I32,4,count+7,1,{jobs});
    t->op_params[11]=1;
    t->op_params[7]=rows;
    t->op_params[8]=1;
    t->op_params[9]=hidden;
    t->op_params[10]=ffn;
    return t;
}
static bool expert_grouped_output(ggml_tensor *jobs) {
    return jobs && jobs->op==GGML_OP_CUSTOM &&
        jobs->op_params[6]==SM_EXPERT_MERGE_JOBS && jobs->op_params[8];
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
    const bool planes=sm_expert_plane_tensor(gate);
    if(planes){
        if(live){ids=metal_live_ids(c,ids,live);live=nullptr;}
        if(auto *mixed=metal_hc_expert_half(c,x)) x=mixed;
        if(x->type!=GGML_TYPE_F16){
            if(x->ne[1]<8)x=ggml_pad(c,x,0,8-x->ne[1],0,0);
            x=ggml_cast(c,x,GGML_TYPE_F16);
        }
    }
    if (!ggml_is_contiguous(ids))
        ids = ggml_cont(c, ids);
    if (jobs && !live) {
        if(planes)jobs=expert_merge_jobs(c,jobs,int(ids->ne[1]),int(gate->ne[0]),int(gate->ne[1]));
        auto *t = op(c, SM_GATE_UP, planes?GGML_TYPE_F16:GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1],
                     {x, ids, gate, up, jobs});
        t->op_params[7] = ids->ne[1] > 4 ? 4 : 2;
        t->op_params[8] = planes;
        t->op_params[9] = planes&&jobs->ne[0]==4;
        if(planes && expert_grouped_output(jobs)) {
            t->ne[3]=8;
            t->op_params[11]=1;
        }
        return t;
    }
    auto args = {x, ids, gate, up, live};
    auto*t = live ? op(c, SM_GATE_UP, planes?GGML_TYPE_F16:GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1], args)
                : op(c, SM_GATE_UP, planes?GGML_TYPE_F16:GGML_TYPE_F32, gate->ne[1], ids->ne[0], ids->ne[1], {x, ids, gate, up});
    t->op_params[8]=planes;return t;
}
ggml_tensor *metal_gate_up_inplace(ggml_context *c, ggml_tensor *mid, ggml_tensor *gate, ggml_tensor *up,
                                   ggml_tensor *x, ggml_tensor *ids, ggml_tensor *jobs, ggml_tensor *dep) {
    if (!mid || !jobs || gate->type != up->type || !ggml_are_same_shape(gate, up) || !ggml_is_contiguous(gate) ||
        !ggml_is_contiguous(up) || !ggml_is_contiguous(x) || x->ne[0] % 256)
        return nullptr;
    const bool planes=sm_expert_plane_tensor(gate);if(planes)if(x->type!=GGML_TYPE_F16){
            if(x->ne[1]<8)x=ggml_pad(c,x,0,8-x->ne[1],0,0);
            x=ggml_cast(c,x,GGML_TYPE_F16);
        }
    auto *t = ggml_custom_inplace(c, mid, nullptr, 0, require_metal, 1, nullptr);
    const bool host_grid = planes && jobs->op == GGML_OP_VIEW && jobs->ne[0] == 4 &&
                           jobs->ne[1] == 8 * ids->ne[1] + MetalMissGrid::grids;
    if(planes && !host_grid)jobs=expert_merge_jobs(c,jobs,int(ids->ne[1]),int(gate->ne[0]),int(gate->ne[1]),dep);
    t->op_params[12]=host_grid;
    t->op_params[8]=planes;
    t->op_params[9]=planes&&jobs->ne[0]==4;
    t->op_params[11]=mid->op_params[11];
    t->src[0] = x;
    t->src[1] = ids;
    t->src[2] = gate;
    t->src[3] = up;
    t->src[4] = jobs;
    t->src[5] = mid;
    t->src[6] = dep;
    t->op_params[6] = SM_GATE_UP;
    t->op_params[7] = ids->ne[1] > 4 ? 5 : 3;
    t->op_params[14] = QWENEDGE_METAL_TAG;
    return t;
}
ggml_tensor *metal_down_exps(ggml_context *c, ggml_tensor *down, ggml_tensor *mid, ggml_tensor *ids_or_jobs,
                             bool dedup, ggml_tensor **scratch_slot) {
    if (!ids_or_jobs || !ggml_is_contiguous(down) || !ggml_is_contiguous(mid) || mid->ne[0] % 256 != 0 ||
        mid->ne[1] != 8 || (mid->ne[2] < 1 || mid->ne[2] > 8))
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
    const bool planes=sm_expert_plane_tensor(down);if(planes&&mid->type!=GGML_TYPE_F16)mid=ggml_cast(c,mid,GGML_TYPE_F16);
    const bool merged=planes&&mid->op==GGML_OP_CUSTOM&&mid->op_params[6]==SM_GATE_UP&&mid->op_params[9];
    if(merged)ids_or_jobs=mid->src[4];
    auto *t = op(c, SM_DOWN_EXPS, GGML_TYPE_F32, down->ne[1], mid->ne[1], mid->ne[2], {mid, down, ids_or_jobs});
    t->op_params[8]=planes;t->op_params[9]=merged;
    const bool grouped=merged && mid->op_params[11];
    t->op_params[11]=grouped;
    t->op_params[7] = dedup ? (mid->ne[2] > 4 ? 4 : 2) : 0;
    if(planes&&!grouped){
        ggml_tensor*local=nullptr;
        t->src[4]=ensure_prefill_scratch(c,scratch_slot?*scratch_slot:local,size_t(mid->ne[2])*8*8*mid->ne[0]*2);
    }
    return t;
}
ggml_tensor *metal_down_exps_inplace(ggml_context *c, ggml_tensor *out, ggml_tensor *down, ggml_tensor *mid,
                                     ggml_tensor *jobs, ggml_tensor **scratch_slot) {
    if (!out || !jobs || !ggml_is_contiguous(down) || !ggml_is_contiguous(mid) || mid->ne[0] % 256 != 0 ||
        mid->ne[1] != 8 || (mid->ne[2] < 1 || mid->ne[2] > 8))
        return nullptr;
    const bool planes=sm_expert_plane_tensor(down);if(planes&&mid->type!=GGML_TYPE_F16)mid=ggml_cast(c,mid,GGML_TYPE_F16);
    const bool merged=planes&&mid->op==GGML_OP_CUSTOM&&mid->op_params[6]==SM_GATE_UP&&mid->op_params[9];
    if(merged)jobs=mid->src[4];
    auto *t = ggml_custom_inplace(c, out, nullptr, 0, require_metal, 1, nullptr);
    t->op_params[8]=planes;t->op_params[9]=merged;
    const bool grouped=merged && mid->op_params[11];
    t->op_params[11]=grouped;
    t->src[0] = mid;
    t->src[1] = down;
    t->src[2] = jobs;
    t->src[3] = out;
    t->op_params[12] = merged && mid->op_params[12];
    t->op_params[6] = SM_DOWN_EXPS;
    t->op_params[7] = mid->ne[2] > 4 ? 5 : 3;
    if(planes&&!grouped){
        ggml_tensor*local=nullptr;
        t->src[4]=ensure_prefill_scratch(c,scratch_slot?*scratch_slot:local,size_t(mid->ne[2])*8*8*mid->ne[0]*2);
    }
    t->op_params[14] = QWENEDGE_METAL_TAG;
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
                         ggml_tensor *back, int slots, int norm_columns, float eps, ggml_tensor *tree,
                         bool reserved_root) {
    auto *t = op(c, SM_CONV4, GGML_TYPE_F32, qkv->ne[0], qkv->ne[1], 1, {qkv, kernel, bank, back});
    t->op_params[7] = slots > 0 ? slots : int(qkv->ne[1]);
    t->op_params[8] = norm_columns;
    memcpy(t->op_params + 9, &eps, sizeof(eps));
    if (tree) {
        GGML_ASSERT(qkv->ne[1] <= 8 && qkv->ne[0] % 128 == 0);
        t->src[4] = tree;
        // Match the commit operator even when this verify has fewer rows
        // than the configured proposal width (including a one-row tail).
        GGML_ASSERT(!reserved_root || bank->ne[1] > qkv->ne[1]);
        t->op_params[10] = reserved_root;
    }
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
    t->op_params[14] = QWENEDGE_METAL_TAG;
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

ggml_tensor *metal_router_bf16_f32(ggml_context *c, ggml_tensor *w, ggml_tensor *x) {
    if (!w || !x || w->type!=GGML_TYPE_BF16 || x->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) ||
        w->ne[0]!=x->ne[0] || w->ne[0]%64 || x->ne[1]<1 || x->ne[1]>8 ||
        x->nb[0]!=sizeof(float) || x->nb[1]%16 || x->view_offs%16 || !sm_device_has_dflash_mpp()) return nullptr;
    return op(c,SM_ROUTER_BF16_F32,GGML_TYPE_F32,w->ne[1],x->ne[1],1,{w,x});
}

ggml_tensor *metal_dflash_project(ggml_context *c, ggml_tensor *w, ggml_tensor *x) {
    if (!w || !x || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) ||
        !w->buffer || ggml_backend_buffer_is_host(w->buffer) ||
        w->ne[0] != x->ne[0] || w->ne[0] < 256 || w->ne[0] % 32 ||
        x->ne[1] < 2 || x->ne[1] > 16 || x->nb[0] != sizeof(float) ||
        x->nb[1] % sizeof(float) || !sm_device_has_dflash_mpp())
        return nullptr;
    auto *packed = op(c, SM_DFLASH_PACK_BF16, GGML_TYPE_BF16, x->ne[0], 16, 1, {x});
    ggml_set_name(packed, "dflash_mpp.pack_bf16");
    auto *out = op(c, SM_DFLASH_PROJECT_BF16, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, {w, packed});
    ggml_format_name(out, "dflash_mpp.%s", w->name);
    return out;
}

// Only the projection requests this representation. Keep the graph's
// original FP32 gate intact for any other consumer.
static ggml_tensor *metal_ssd_gate_pack(ggml_context *c, ggml_tensor *x) {
    auto *g = x->view_src;
    if (!g || x->op != GGML_OP_RESHAPE || x->view_offs || !ggml_is_contiguous(x) ||
        g->op != GGML_OP_CUSTOM || g->op_params[14] != QWENEDGE_METAL_TAG ||
        g->op_params[6] != SM_GATE_NORM || g->op_params[9] != 1 || g->type != GGML_TYPE_F32 ||
        g->ne[0] != 128 || g->ne[1] != 32 || g->ne[2] != x->ne[1] || x->ne[0] != 4096 ||
        x->ne[1] < 1 || x->ne[1] > 8 || !ggml_is_matrix(x))
        return nullptr;
    if (!sm_device_has_ssd_linear()) return nullptr;
    auto *p = op(c, SM_GATE_NORM, GGML_TYPE_BF16, x->ne[0], 16, 1, {g->src[0], g->src[1], g->src[2]});
    p->op_params[7] = g->op_params[7];
    p->op_params[8] = g->op_params[8];
    return p;
}

ggml_tensor *metal_dense_project_planes(ggml_context *c, ggml_tensor *w, ggml_tensor *x,
    ggml_type type, int full_columns, int column_offset, int columns, ggml_tensor *&scratch_slot) {
    if (!w || !x || w->type!=GGML_TYPE_I8 || !ggml_is_matrix(x) || x->ne[0]%256 || x->ne[1]<1 ||
        (type!=GGML_TYPE_Q8_0 && type!=GGML_TYPE_Q6_K) || column_offset<0 || column_offset%32 || columns<1 ||
        column_offset+columns>full_columns || !sm_device_has_dflash_mpp()) return nullptr;
    const int K=int(x->ne[0]), M=int(x->ne[1]);
    if(M>=256 && (x->type==GGML_TYPE_F32 || (x->type==GGML_TYPE_F16 && ggml_is_contiguous(x))) &&
        x->nb[0]==ggml_type_size(x->type) && x->nb[1]%(4*ggml_type_size(x->type))==0) {
        SmDenseGemmOffsets lay;lay.init(M,columns,K);
        auto *scratch=ensure_prefill_scratch(c,scratch_slot,lay.scratch_bytes);
        auto *out=op(c,SM_DENSE_GEMM,GGML_TYPE_F32,columns,M,1,{w,x,scratch});
        out->op_params[7]=M;out->op_params[8]=columns;out->op_params[9]=K;
        out->op_params[12]=int(type)+1;out->op_params[13]=full_columns;out->op_params[15]=column_offset;
        return out;
    }
    if(x->type!=GGML_TYPE_F32 || x->nb[0]!=4 || x->nb[1]%4) return nullptr;
    auto *packed=metal_hc_prepacked_bf16(c,x);
    if (!packed && K == 4096 && M <= 8) packed = metal_ssd_gate_pack(c, x);
    if(!packed){packed=op(c,SM_DFLASH_PACK_BF16,GGML_TYPE_BF16,K,(M+15)/16*16,1,{x});
        ggml_set_name(packed,"dense_planes.pack_bf16");}
    const bool split=type==GGML_TYPE_Q8_0 &&
        K==8192 && columns<=320 && M<=8;
    auto *partials=split?ggml_new_tensor_1d(c,GGML_TYPE_F32,int64_t(columns)*M*4):nullptr;
    auto *out=op(c,SM_DENSE_PROJECT_PLANES,GGML_TYPE_F32,columns,M,1,{w,packed,partials});
    out->op_params[7]=int(type);out->op_params[8]=full_columns;out->op_params[9]=column_offset;
    out->op_params[10]=split?4:1;
    return out;
}

ggml_tensor *metal_dense_project_planes_tiles(ggml_context *c, ggml_tensor *w, ggml_tensor *x,
    ggml_type type, int full_columns, ggml_tensor *tiles, int tile_width) {
    if (!w || !x || !tiles || w->type != GGML_TYPE_I8 || !ggml_is_matrix(x) || x->ne[0] % 256 ||
        x->ne[1] < 1 || x->type != GGML_TYPE_F32 || x->nb[0] != 4 || x->nb[1] % 4 ||
        (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q6_K) || tile_width != 256 ||
        tiles->type != GGML_TYPE_I32 || tiles->ne[0] < 1 || full_columns % 256 ||
        !sm_device_has_dflash_mpp()) return nullptr;
    const int K = int(x->ne[0]), M = int(x->ne[1]);
    const int columns = int(tiles->ne[0]) * tile_width;
    auto *packed = op(c, SM_DFLASH_PACK_BF16, GGML_TYPE_BF16, K, (M + 15) / 16 * 16, 1, {x});
    ggml_set_name(packed, "dense_planes.pack_bf16");
    auto *out = op(c, SM_DENSE_PROJECT_PLANES, GGML_TYPE_F32, columns, M, 1, {w, packed, tiles});
    out->op_params[7] = int(type);
    out->op_params[8] = full_columns;
    out->op_params[9] = 0;
    out->op_params[10] = 2;
    return out;
}

ggml_tensor *metal_dflash_project_affine(ggml_context *c, ggml_tensor *w, ggml_tensor *x, int64_t columns) {
    if (!w || !x || w->type!=GGML_TYPE_I8 || x->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(x) || x->ne[0]%64 || x->ne[1]<1 || x->ne[1]>2048 ||
        x->nb[0]!=sizeof(float) || x->nb[1]%sizeof(float) || !sm_device_has_dflash_affine()) return nullptr;
    ggml_tensor *packed=nullptr;
    if (qwenedge_metal_handles(x) && x->op_params[6] == SM_FEATURES) {
        const int count=x->op_params[7];
        ggml_tensor *sources[9]{};ggml_tensor *indices=nullptr;
        bool valid=count>=2&&count<=8;
        const bool indexed=valid&&x->src[0]->op==GGML_OP_GET_ROWS;
        const int64_t width=valid?x->src[0]->ne[0]:0;
        for(int i=0;i<count&&valid;++i){
            auto*f=x->src[i];
            valid=f&&f->ne[0]==width&&f->ne[1]==x->ne[1]&&ggml_is_matrix(f);
            if(indexed){
                valid=valid&&f->op==GGML_OP_GET_ROWS&&f->src[1]->type==GGML_TYPE_I32&&ggml_is_contiguous(f->src[1]);
                if(!valid)break;
                if(i==0)indices=f->src[1];
                valid=f->src[1]==indices;
                f=f->src[0];
            }
            valid=valid&&f->type==GGML_TYPE_F32&&ggml_is_matrix(f)&&f->nb[0]==4&&f->nb[1]%4==0;
            sources[i]=f;
        }
        if(valid){
            sources[count]=indices;
            packed=ggml_custom_4d(c,GGML_TYPE_BF16,x->ne[0],(x->ne[1]+15)/16*16,1,1,
                                  sources,count+(indices?1:0),require_metal,1,nullptr);
            packed->op_params[6]=SM_DFLASH_FEATURE_PACK;packed->op_params[7]=count;
            packed->op_params[8]=x->ne[1];packed->op_params[9]=indexed;
            packed->op_params[14]=QWENEDGE_METAL_TAG;
        }
    }
    if(!packed)packed=op(c,SM_DFLASH_PACK_BF16,GGML_TYPE_BF16,x->ne[0],(x->ne[1]+15)/16*16,1,{x});
    ggml_set_name(packed,"dflash_mpp.pack_bf16");
    auto *out=op(c,SM_DFLASH_PROJECT_AF4,GGML_TYPE_F32,columns,x->ne[1],1,{w,packed});
    if (x->ne[1] > 64 && x->ne[0] >= 10240) out->op_params[7] = 64;
    ggml_format_name(out,"dflash_af4.%s",w->name);
    return out;
}

ggml_tensor *metal_dflash_attention(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                   ggml_tensor *ring_k, ggml_tensor *ring_v, ggml_tensor *positions) {
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(q) || !ggml_is_contiguous(k) || v->nb[0] != sizeof(float) || v->nb[1] % sizeof(float) ||
        q->ne[0] != 128 || q->ne[1] != 16 || q->ne[2] != 8 || q->ne[3] != 1 ||
        k->ne[0] != 128 || k->ne[1] != 2 || k->ne[2] != 8 || k->ne[3] != 1 ||
        !ggml_is_matrix(v) || v->ne[0] != 256 || v->ne[1] != 8 ||
        ring_k->type != GGML_TYPE_F16 || ring_v->type != GGML_TYPE_F16 ||
        !ggml_is_matrix(ring_k) || !ggml_are_same_shape(ring_k,ring_v) ||
        !ggml_is_contiguous(ring_k) || !ggml_is_contiguous(ring_v) ||
        ring_k->ne[0] != 256 || ring_k->ne[1] <= 0 || ring_k->ne[1] > 2048 || ring_k->ne[1] % 128 ||
        positions->type != GGML_TYPE_I32 || ggml_nelements(positions) != 8 ||
        !sm_device_has_dflash_ring()) return nullptr;
    auto *work = op(c, SM_DFLASH_RING_ATTN, GGML_TYPE_F32, SmDFlashRingOffsets::bytes / 4, 1, 1,
                    {q, k, v, ring_k, ring_v, positions});
    ggml_set_name(work, "dflash.ring_attention");
    return ggml_view_2d(c, work, 2048, 8, 2048 * sizeof(float), 0);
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

// Run on the complete SSD prefill graph, before measuring or allocating it.
// Both GDN projections already saturate and pack exactly the same FP32
// activation. Move that pack to the HC store only if every use permits it.
// In particular a DFlash feature tap must keep the original FP32 value.
void metal_pack_ssd_gdn_inputs(ggml_cgraph *graph) {
    if (!sm_device_has_ssd_hc_half()) return;
    constexpr unsigned qkvz = 1, rates = 2;
    std::unordered_map<ggml_tensor *, unsigned> inputs;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto *t = ggml_graph_node(graph, i);
        const bool dense = qwenedge_metal_handles(t) && t->op_params[6] == SM_DENSE_GEMM;
        if (dense && t->op_params[10] == 1 && !t->view_src && !t->data && !t->buffer &&
            !(t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) &&
            t->type == GGML_TYPE_F32 && t->ne[0] == 2048 && ggml_is_matrix(t) && ggml_is_contiguous(t))
            inputs.emplace(t, 0);
        if (t->view_src) inputs.erase(t->view_src);
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            auto *src = t->src[k];
            if (!src) continue;
            auto it = inputs.find(src);
            if (it == inputs.end()) continue;
            const auto *p = t->op_params;
            if (k != 1 || !dense || p[10] || p[9] != src->ne[0] || p[7] != src->ne[1] ||
                (p[8] != 12288 && p[8] != 64))
                inputs.erase(it);
            else
                it->second |= p[8] == 12288 ? qkvz : rates;
        }
    }
    for (const auto &[x, uses] : inputs) {
        if (uses != (qkvz | rates)) continue;
        x->type = GGML_TYPE_F16;
        for (auto &stride : x->nb) stride /= 2;
    }
}

// The output is an ordinary graph value. Its last consumer in this layer
// releases it even if later layers use the same scratch for other operators.
ggml_tensor *metal_ssd_unpack_planes(ggml_context *c, ggml_tensor *projection) {
    GGML_ASSERT(qwenedge_metal_handles(projection) && projection->op_params[6] == SM_DENSE_GEMM);
    const auto *p = projection->op_params;
    GGML_ASSERT(p[12] && p[13] == p[8] && !p[15]);
    auto *unpacked = op(c, SM_SSD_UNPACK_PLANES, GGML_TYPE_F16, p[9], p[8], 1, {projection->src[0]});
    unpacked->op_params[7] = p[12] - 1;
    return unpacked;
}

// Before graph expansion only. The private input pack of a plane projection
// uses BF16, while prefill's dense projection converts to saturated FP16.
bool metal_fuse_ssd_gate(ggml_tensor *projection) {
    if (!projection || !qwenedge_metal_handles(projection)) return false;
    const bool bf16 = projection->op_params[6] == SM_DENSE_PROJECT_PLANES;
    auto *pack = projection->src[1];
    if (bf16) {
        if (!pack || !qwenedge_metal_handles(pack) || pack->op_params[6] != SM_DFLASH_PACK_BF16 ||
            pack->type != GGML_TYPE_BF16 || pack->src[1] || pack->ne[1] != 16 ||
            !sm_device_has_ssd_gate_bf16()) return false;
    } else if (projection->op_params[6] != SM_DENSE_GEMM || projection->op_params[10] ||
               projection->src[3] || !sm_device_has_ssd_gate()) return false;
    auto *mul = bf16 ? pack->src[0] : pack;
    if (!mul || mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) return false;
    auto *x = mul->src[0], *sigmoid = mul->src[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || sigmoid->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || !ggml_are_same_shape(x, sigmoid))
        return false;
    auto *copy = sigmoid->src[0];
    if (!copy || copy->op != GGML_OP_CONT) return false;
    auto *gate = copy->src[0];
    if (!gate || gate->type != GGML_TYPE_F32 || gate->ne[0] != 256 || gate->ne[1] * 256 != x->ne[0] ||
        gate->ne[2] != x->ne[1] || gate->ne[3] != 1 || gate->nb[0] != sizeof(float) ||
        gate->nb[1] != 512 * sizeof(float) || gate->nb[2] % 16 || gate->view_offs % 16 ||
        x->view_offs % 16 || !ggml_is_matrix(x)) return false;
    if (bf16) {
        if (x->ne[0] != pack->ne[0] || x->ne[1] > 8) return false;
        pack->src[0] = x;
        pack->src[1] = gate;
        return true;
    }
    projection->src[1] = x;
    projection->src[3] = gate;
    projection->op_params[10] = 2;
    return true;
}

ggml_tensor *metal_hc_expert_half(ggml_context *c,ggml_tensor *x){
    if(!x || x->op!=GGML_OP_VIEW || !x->src[0])return nullptr;
    auto *root=x->src[0];
    if(root->op!=GGML_OP_CUSTOM || root->op_params[6]!=SM_HC_PLANES_MIX || !root->op_params[8])return nullptr;
    auto *view=ggml_view_2d(c,root,1024,8,2048*sizeof(uint16_t),size_t(root->op_params[7])*2048*sizeof(float));
    view->type=GGML_TYPE_F16;view->ne[0]=2048;view->nb[0]=sizeof(uint16_t);
    return view;
}
ggml_tensor *metal_hc_planes_mix(ggml_context *c,ggml_tensor *plane,ggml_tensor *x,ggml_tensor *normalized,bool pack_expert){
    GGML_ASSERT(x->type==GGML_TYPE_F32 && x->ne[0]==256 && x->ne[1]>=1 && x->ne[1]<=8);
    GGML_ASSERT(plane->type==GGML_TYPE_I8 && normalized->type==GGML_TYPE_F32 && ggml_is_contiguous(normalized));
    auto *packed=metal_hc_prepacked_bf16(c,x);
    if(!packed)packed=op(c,SM_DFLASH_PACK_BF16,GGML_TYPE_BF16,256,16,1,{x});
    const bool pack=hc_pack_rows(x->ne[1]);
    if(!pack_expert && !pack)return op(c,SM_HC_PLANES_MIX,GGML_TYPE_F32,2048,x->ne[1],1,{plane,packed,normalized});
    const int words=2048*x->ne[1]+(pack_expert?8192:0);
    auto *out=op(c,SM_HC_PLANES_MIX,GGML_TYPE_F32,words+(pack?16384:0),1,1,{plane,packed,normalized});
    out->op_params[7]=x->ne[1];out->op_params[8]=pack_expert;
    if(pack)hc_pack_mark(out,words,0);
    return ggml_view_2d(c,out,2048,x->ne[1],2048*sizeof(float),0);
}

ggml_tensor *metal_dense_hc_mix(ggml_context *c, ggml_tensor *w, ggml_tensor *x, ggml_tensor *normalized,
                               ggml_tensor *&scratch_slot,ggml_tensor *plane) {
    auto *producer = normalized ? normalized->view_src : nullptr;
    const bool compact = normalized && normalized->type == GGML_TYPE_F16 && producer &&
                         producer->op == GGML_OP_CUSTOM && producer->op_params[6] == SM_HC_COMBINE_NORM &&
                         producer->op_params[11] == 2;
    if (!normalized || (!compact && normalized->type != GGML_TYPE_F32) || !ggml_is_contiguous(normalized) ||
        normalized->ne[0] != 2048 || normalized->ne[1] != 4 || normalized->ne[2] != x->ne[1] ||
        w->ne[1] != 8192 || w->ne[0] != 256)
        return nullptr;
    if(plane && x->ne[1]<256)return nullptr;
    auto *out = plane?metal_dense_project_planes(c,plane,x,w->type,w->ne[1],0,w->ne[1],scratch_slot)
                    :metal_dense_gemm(c, w, x, scratch_slot);
    if (!out || out->op_params[6]!=SM_DENSE_GEMM) return nullptr;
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
    if (rows < (sm_expert_plane_tensor(eff_rg) ? 1 : 256) || top != 8 || ids->ne[1] != rows || weights->ne[0] != top || weights->ne[1] != rows ||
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
    plan_hs->op_params[12] = 0; // Selected only for SSD Prefill graphs.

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
    out->op_params[12] = 0;

    return out;
}
} // namespace qwenedge::native
