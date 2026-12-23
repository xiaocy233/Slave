#pragma once
#include "ggml.h"
namespace qwenedge::native {
ggml_tensor *metal_tree_commit_batch(ggml_context *, ggml_tensor *storage, ggml_tensor *control, ggml_tensor *descriptors);
ggml_tensor *metal_router_bf16_f32(ggml_context *, ggml_tensor *w, ggml_tensor *x);
ggml_tensor *metal_tree_mask(ggml_context *, ggml_tensor *positions, ggml_tensor *tree,
                            int window, int sliding, ggml_tensor *base = nullptr);
ggml_tensor *metal_tree_commit(ggml_context *, ggml_tensor *storage, ggml_tensor *control,
                              int kind, int columns, int start = 0, int slots = 0);
ggml_tensor *metal_tree_index_scores(ggml_context *, ggml_tensor *scores, ggml_tensor *query,
    ggml_tensor *current, ggml_tensor *ring, ggml_tensor *norm, ggml_tensor *positions, ggml_tensor *tree,
    int ratio, int rot_dims, float eps, float rope_base);
ggml_tensor *metal_tree_cells(ggml_context *, ggml_tensor *selected, ggml_tensor *positions, ggml_tensor *tree);
ggml_tensor *metal_hc_combine(ggml_context *, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject);
ggml_tensor *metal_hc_combine_norm(ggml_context *, ggml_tensor *residual, ggml_tensor *output, ggml_tensor *inject,
                                   ggml_tensor *gamma, float eps, ggml_tensor *&combined, ggml_tensor *&normalized,
                                   ggml_tensor **packed_normalized = nullptr, bool compact = false);
ggml_tensor *metal_hc_q8_mix(ggml_context *, ggml_tensor *up, ggml_tensor *lo, ggml_tensor *normalized);
ggml_tensor *metal_expert_hc_combine(ggml_context *, ggml_tensor *residual, ggml_tensor *down,
                                     ggml_tensor *weights, ggml_tensor *s_down, ggml_tensor *s_gate,
                                     ggml_tensor *inject, ggml_tensor *gamma, float eps,
                                     ggml_tensor *&combined, ggml_tensor *&normalized);
ggml_tensor *metal_hc_activate(ggml_context *, ggml_tensor *both, int rank, int hc, ggml_tensor *&lo, ggml_tensor **inject);
ggml_tensor *metal_ple_iq4(ggml_context *, ggml_tensor *packed, ggml_tensor *dependency = nullptr);
ggml_tensor *metal_ple_conv(ggml_context *, ggml_tensor *normed, ggml_tensor *state, ggml_tensor *snapshot,
                            ggml_tensor *kernel, ggml_tensor *gated, ggml_tensor *x, int ngram, int slots,
                            ggml_tensor *tree = nullptr);
ggml_tensor *metal_qsa_mask(ggml_context *, ggml_tensor *scores, ggml_tensor *positions, int window, int pool, int top,
                            ggml_tensor *dependency = nullptr);
ggml_tensor *metal_qsa_update_index_keys(ggml_context *, ggml_tensor *k_raw, ggml_tensor *raw_ring,
                                         ggml_tensor *pooled, ggml_tensor *k_norm, ggml_tensor *positions,
                                         int ratio, int rot_dims, float eps, float rope_base);
ggml_tensor *metal_qsa_relu_sum(ggml_context *, ggml_tensor *scores, int groups, int heads, int rows,
                                bool emit_cmax = false);
ggml_tensor *metal_ssd_qsa_scores(ggml_context *, ggml_tensor *pool, ggml_tensor *queries,
                                  ggml_tensor *positions, ggml_tensor *dependency = nullptr);
ggml_tensor *metal_ssd_qsa_tiled(ggml_context *, ggml_tensor *pool, ggml_tensor *queries,
                                 ggml_tensor *positions, ggml_tensor *dependency, ggml_tensor *&scratch);
ggml_tensor *metal_qsa_select_cells(ggml_context *, ggml_tensor *scores, ggml_tensor *positions,
                                    int n_sel, int pool, int top, ggml_tensor *dependency = nullptr,
                                    bool ssd_index = false);
ggml_tensor *metal_ssd_publish_selection(ggml_context *, ggml_tensor *selection, ggml_tensor *table);
ggml_tensor *metal_kv_event(ggml_context *, void *, int, bool, ggml_tensor *, ggml_tensor *, ggml_tensor *);
ggml_tensor *metal_kv_pref_publish(ggml_context *, void *, int, ggml_tensor *, ggml_tensor *, ggml_tensor *);
ggml_tensor *metal_qsa_sparse_attn(ggml_context *, ggml_tensor *q, ggml_tensor *k_cache, ggml_tensor *v_cache,
                                   ggml_tensor *sel_ids, float scale, ggml_tensor *&scratch,ggml_tensor *kv_scales=nullptr,ggml_tensor *cache_dependency=nullptr, int logical_window=0);
ggml_tensor *metal_qsa_dense_cells(ggml_context *, ggml_tensor *positions, ggml_tensor *tree, int window);
bool metal_ssd_stage_verify(ggml_context *, ggml_tensor *partial, ggml_tensor *&scratch);
ggml_tensor *metal_qsa_cache_q8(ggml_context *c,ggml_tensor *k,ggml_tensor *v,ggml_tensor *positions,ggml_tensor *qk,ggml_tensor *qv,ggml_tensor *scales);
ggml_tensor *metal_qsa_selected_mask(ggml_context *, ggml_tensor *sel_ids, int window);
ggml_tensor *metal_gdn128(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                          ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias, ggml_tensor *rate,
                          ggml_tensor *storage, ggml_tensor *control, int update_slots, bool chunked,
                          ggml_tensor *&scratch, ggml_tensor *tree = nullptr, bool tape_records = false);
ggml_tensor *metal_gdn_tree_gate(ggml_context *c,ggml_tensor *mixed,ggml_tensor *alpha,ggml_tensor *beta,
    ggml_tensor *bias,ggml_tensor *rate,ggml_tensor *bank,ggml_tensor *control,int slots,
    ggml_tensor *tree,ggml_tensor *gate,ggml_tensor *scale,int hk,float eps,bool sigmoid);
ggml_tensor *metal_gdn_tree_conv_gate(ggml_context *, ggml_tensor *);
ggml_tensor *metal_restore_gdn(ggml_context *, ggml_tensor *bank, ggml_tensor *updates, ggml_tensor *control, int slots);
ggml_tensor *metal_mtp_pick(ggml_context *, ggml_tensor *head, ggml_tensor *hidden);
ggml_tensor *metal_select_tiles(ggml_context *, ggml_tensor *partial, ggml_tensor *tile_ema, int num_tiles, int rows, int top_k, bool reset_ema);
ggml_tensor *metal_mtp_subset_pick(ggml_context *, ggml_tensor *head, ggml_tensor *hidden, ggml_tensor *tiles);
ggml_tensor *metal_route_top8(ggml_context *, ggml_tensor *logits, ggml_tensor *&ids, ggml_tensor *&weights,
                              ggml_tensor *&jobs);
ggml_tensor *metal_add_norm(ggml_context *, ggml_tensor *residual, ggml_tensor *branch, ggml_tensor *scale,
                            float eps, ggml_tensor *&sum, ggml_tensor *&norm);
ggml_tensor *metal_features(ggml_context *, ggml_tensor **features, size_t count);
ggml_tensor *metal_gate_up(ggml_context *, ggml_tensor *gate, ggml_tensor *up, ggml_tensor *x,
                           ggml_tensor *ids, ggml_tensor *live, ggml_tensor *jobs = nullptr);
ggml_tensor *metal_gate_up_inplace(ggml_context *, ggml_tensor *mid, ggml_tensor *gate, ggml_tensor *up,
                                   ggml_tensor *x, ggml_tensor *ids, ggml_tensor *jobs, ggml_tensor *dep);
ggml_tensor *metal_down_exps(ggml_context *, ggml_tensor *down, ggml_tensor *mid, ggml_tensor *ids_or_jobs,
                             bool dedup = true, ggml_tensor **scratch_slot = nullptr);
ggml_tensor *metal_down_exps_inplace(ggml_context *, ggml_tensor *out, ggml_tensor *down, ggml_tensor *mid,
                                     ggml_tensor *jobs, ggml_tensor **scratch_slot = nullptr);
ggml_tensor *metal_expert_sum(ggml_context *, ggml_tensor *down, ggml_tensor *weights, ggml_tensor *shared,
                              ggml_tensor *live);
ggml_tensor *metal_live_ids(ggml_context *, ggml_tensor *ids, ggml_tensor *live);
ggml_tensor *metal_conv4(ggml_context *, ggml_tensor *qkv, ggml_tensor *kernel, ggml_tensor *bank,
                         ggml_tensor *back, int slots = -1, int norm_columns = 0, float eps = 0,
                         ggml_tensor *tree = nullptr, bool reserved_root = false);
ggml_tensor *metal_gate_norm(ggml_context *, ggml_tensor *attention, ggml_tensor *gate, ggml_tensor *scale,
                             float eps, bool sigmoid, bool packed_half = false);
ggml_tensor *metal_dense_gemm(ggml_context *, ggml_tensor *w, ggml_tensor *x, ggml_tensor *&scratch_slot);
ggml_tensor *metal_ssd_unpack_planes(ggml_context *, ggml_tensor *projection);
bool metal_fuse_ssd_gate(ggml_tensor *projection);
void metal_pack_ssd_gdn_inputs(ggml_cgraph *graph);
// BF16 weights, BF16-rounded/padded input, FP32 output. DFlash proposals only.
ggml_tensor *metal_dense_project_planes(ggml_context *, ggml_tensor *packed, ggml_tensor *x,
    ggml_type type, int full_columns, int column_offset, int columns, ggml_tensor *&scratch);
ggml_tensor *metal_dense_project_planes_tiles(ggml_context *, ggml_tensor *packed, ggml_tensor *x,
    ggml_type type, int full_columns, ggml_tensor *tiles, int tile_width);
ggml_tensor *metal_dflash_project(ggml_context *, ggml_tensor *w, ggml_tensor *x);
ggml_tensor *metal_dflash_project_affine(ggml_context *, ggml_tensor *packed_weight, ggml_tensor *x, int64_t columns);
ggml_tensor *metal_dflash_attention(ggml_context *, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                   ggml_tensor *ring_k, ggml_tensor *ring_v, ggml_tensor *positions);
ggml_tensor *metal_hc_planes_mix(ggml_context *c,ggml_tensor *plane,ggml_tensor *x,ggml_tensor *normalized,bool pack_expert=false);
ggml_tensor *metal_hc_prepacked_bf16(ggml_context *,ggml_tensor *);
ggml_tensor *metal_hc_expert_half(ggml_context *c,ggml_tensor *x);
ggml_tensor *metal_dense_hc_mix(ggml_context *, ggml_tensor *w, ggml_tensor *x, ggml_tensor *normalized,
                               ggml_tensor *&scratch_slot,ggml_tensor *plane=nullptr);
ggml_tensor *metal_moe_prefill(ggml_context *, ggml_tensor *&scratch_slot,
                               ggml_tensor *x, ggml_tensor *ids, ggml_tensor *weights,
                               ggml_tensor *res_gate, ggml_tensor *res_up, ggml_tensor *res_down,
                               ggml_tensor *shared_down, ggml_tensor *shared_gate,
                               ggml_tensor *done_routed = nullptr,
                               ggml_tensor *stg_gate = nullptr, ggml_tensor *stg_up = nullptr,
                               ggml_tensor *stg_down = nullptr, int loc_mode = 0);
} // namespace qwenedge::native
