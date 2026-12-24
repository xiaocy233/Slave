#pragma once
#include <vector>
#include <unordered_set>
#include "model/model.hpp"

namespace qwenedge::native {
#ifdef QWENEDGE_HAS_CUDA
bool supports_dense_q6();
bool dense_q6_weight(const Tensor *weight);
Tensor *dense_indexed_vocabulary(ggml_context *, Tensor *weight, Tensor *q8, Tensor *ids, int tile_width);
void prepare_indexed_vocabulary(ggml_cgraph *);
std::shared_ptr<MappedEmbedding> map_token_embedding(Tensor *weight, const void *bytes);
Tensor *mapped_embedding_rows(ggml_context *, MappedEmbedding &, Tensor *weight, Tensor *ids);
Tensor *dense_standard(ggml_context *, Tensor *weight, Tensor *q8, Tensor *live);
inline constexpr int vocabulary_group_rows = 8 * 8; // Eight tiles per block and eight rows per tile.
Tensor *vocabulary_argmax(ggml_context *, Tensor *weight, Tensor *q8, Tensor *active_rows = nullptr);
Tensor *vocabulary_partial_peaks(ggml_context *, Tensor *partial, int groups_per_tile, bool per_row = false);
bool dense_int8_eligible(const Tensor *weight);
bool dense_int8_repack_inplace(Tensor *weight);
bool dense_draft_i4_eligible(const Tensor *weight);
bool dense_draft_i4_repack_inplace(Tensor *weight);
Tensor *dense_draft_i4_product_f32(ggml_context *c, Tensor *weight, Tensor *x_f32, bool swiglu_in = false);
void dense_int8_repack_batch(std::vector<Tensor *> &weights, std::unordered_set<const void *> &done);
Tensor *dense_int8_quantize(ggml_context *, Tensor *x);
Tensor *dense_int8_swiglu_quantize(ggml_context *, Tensor *joined);
Tensor *dense_int8_attn_gate_quantize(ggml_context *, Tensor *a, Tensor *full, int head_dim, int heads);
Tensor *dense_int8_product(ggml_context *, Tensor *weight, Tensor *qx, bool prefill, bool f16_out = false);
Tensor *dense_int8_product_f32(ggml_context *, Tensor *weight, Tensor *x_f32, bool swiglu_in = false, Tensor *active_rows = nullptr);
struct DFlashInjectSpec {
    static constexpr int kMaxTaps = 8;
    static constexpr int kMaxLayers = 8;
    int n_taps = 0, n_layers = 0, n_rows = 0;
    int hidden = 0, head_dim = 0, kv_heads = 0, rot = 0, ring_cap = 0;
    float eps = 1e-6f, base = 1000000.f;
    int fc_kind = 0; // 0=int8_repacked, 1=af4, 2=q8_0
    const void *fc_data = nullptr;
    int fc_k = 0, fc_n = 0;
    const float *enc_norm_w = nullptr;
    int kv_kind[kMaxLayers]{};
    const void *kv_data[kMaxLayers]{};
    int kv_n[kMaxLayers]{}, k_off[kMaxLayers]{}, v_off[kMaxLayers]{};
    const float *k_norm_w[kMaxLayers]{};
    void *ring_k[kMaxLayers]{}, *ring_v[kMaxLayers]{};
    int ring_k_stride[kMaxLayers]{}, ring_v_stride[kMaxLayers]{};
    bool async_side_stream = false;
};
Tensor *cuda_dflash_inject_run(ggml_context *c, Tensor *positions, Tensor *const *taps, int n_taps,
                               const DFlashInjectSpec &spec);
Tensor *cuda_dflash_inject_join(ggml_context *c, Tensor *dep_picks, Tensor *inject_tok, Tensor *positions, Tensor *const *taps, int n_taps);
Tensor *dense_int8_shared_ffn_hi(ggml_context *c, Tensor *gate_up_w, Tensor *down_w, Tensor *x_f32, Tensor *active_rows = nullptr, Tensor *qx_blk32 = nullptr);
Tensor *dense_int8_product_hi(ggml_context *c, Tensor *weight, Tensor *x_f32, Tensor *active_rows = nullptr);
void *dense_int8_shared_hi_done_event();
void dense_int8_shared_hi_sync_if_pending(void *cuda_stream);

Tensor *dense_int8_hc_down_activate(ggml_context *, Tensor *merged_weight, Tensor *qx, int branches,
                                    Tensor *&lo_out, Tensor *&inj_out);
Tensor *dense_int8_decode_fused(ggml_context *, Tensor *weight, Tensor *x);
Tensor *dense_bf16_cast(ggml_context *, Tensor *x);
Tensor *dense_bf16_prefill_cublas(ggml_context *, Tensor *weight, Tensor *x_bf16);
Tensor *dense_bf16_prefill_mma(ggml_context *, Tensor *weight, Tensor *x_f32);
Tensor *dense_bf16_decode_v4(ggml_context *, Tensor *weight, Tensor *x_bf16);
Tensor *hc_bf16_mix(ggml_context *, Tensor *weight, Tensor *lo, Tensor *normalized);
Tensor *dense_af4_rows(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *dense_q8_rows(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *dense_bf16_rows(ggml_context *, Tensor *weight, Tensor *x);
Tensor *dense_q6_prefill_fp16(ggml_context *, Tensor *weight, Tensor *x, bool f16_out = false);
Tensor *dense_q8_prefill_fp16(ggml_context *, Tensor *weight, Tensor *x);
Tensor *hc_down_inject_prefill_fp16(ggml_context *, Tensor *down_weight, Tensor *inject_weight, Tensor *x);
Tensor *hc_prefill_mix_fp16(ggml_context *, Tensor *up_weight, Tensor *lo, Tensor *normalized, bool planar_i8 = false);
Tensor *hc_prefill_mix_int8(ggml_context *, Tensor *up_weight, Tensor *lo, Tensor *residual_or_norm,
                            Tensor *inv_rms_or_null, Tensor *gamma_or_null, bool f16_out = false);
inline bool hc_prefill_f16_supported(int hc, int hidden) {
    return hc == 4 && (hidden == 2048 || hidden == 2560);
}
inline bool hc_decode_fused_supported(int hidden, const Tensor *up_weight) {
    if (!up_weight) return false;
    return (hidden == 2048 && up_weight->ne[0] == 256 && up_weight->ne[1] == 8192) ||
           (hidden == 2560 && up_weight->ne[0] == 320 && up_weight->ne[1] == 10240);
}
// Router fusion into hc_fused is profitable when down+up+router CTAs fit in a single wave (~170 SMs).
inline bool hc_decode_fused_router_supported(int hidden, int experts, int top_k) {
    return (hidden == 2048 && experts == 256 && top_k == 8) ||
           (hidden == 2560 && experts == 512 && top_k == 10);
}
Tensor *hc_decode_fused_halfstream_i8(
    ggml_context *, Tensor *input, Tensor *gamma, Tensor *merged_down, Tensor *up_weight,
    float eps, Tensor *&combined_out, Tensor **inj_out,
    Tensor *branch = nullptr, Tensor *gate = nullptr,
    Tensor *shared = nullptr, Tensor *shared_gate = nullptr,
    Tensor *active_rows = nullptr, void *wait_event = nullptr,
    Tensor *inject_weight = nullptr, Tensor **mixed_q8_out = nullptr,
    Tensor *rt_words = nullptr, int rt_experts = 0, int rt_topk = 0,
    Tensor **rt_logits_out = nullptr, Tensor **rt_ids_out = nullptr, Tensor **rt_weights_out = nullptr);
Tensor *hc_i8_mix(ggml_context *, Tensor *up_weight, Tensor *lo_f32, Tensor *normalized);
bool supports_fp16_prefill_gemm();
Tensor *hc_q8_down(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *hc_q8_down_inject(ggml_context *, Tensor *down_weight, Tensor *inject_weight, Tensor *q8, Tensor *normalized);
Tensor *hc_q8_mix(ggml_context *, Tensor *weight, Tensor *q8, Tensor *normalized,
                  Tensor **packed, Tensor *&routed);
Tensor *vocabulary_peaks(ggml_context *, Tensor *logits, int width, bool per_row = false);
Tensor *vocabulary_tile_ids(ggml_context *, Tensor *tiles, int width);
Tensor *vocabulary_subset(ggml_context *, Tensor *weight, Tensor *q8, Tensor *tiles, int width);
Tensor *vocabulary_token(ggml_context *, Tensor *local, Tensor *tiles, int width);
void q80p_ensure_repacked(Tensor *weight);
void q80p_ensure_proxy2(Tensor *weight, size_t min_headroom = (640ull << 20));
bool q80p_has_proxy2(Tensor *weight);
void q80p_ensure_unpacked(Tensor *weight);
bool dense_vocabulary_top16_supported(const Tensor *weight, int rows);
Tensor *dense_vocabulary_top16(ggml_context *, Tensor *weight, Tensor *q8);
#endif
void cuda_warmup_dense_ops();
} // namespace qwenedge::native
