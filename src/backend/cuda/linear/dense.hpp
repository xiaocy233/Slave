#pragma once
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
Tensor *vocabulary_argmax(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *vocabulary_partial_peaks(ggml_context *, Tensor *partial, int groups_per_tile, bool per_row = false);
Tensor *dense_af4_rows(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *dense_q8_rows(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *dense_bf16_rows(ggml_context *, Tensor *weight, Tensor *x);
Tensor *dense_q6_prefill_fp16(ggml_context *, Tensor *weight, Tensor *x);
Tensor *dense_q8_prefill_fp16(ggml_context *, Tensor *weight, Tensor *x);
Tensor *hc_prefill_mix_fp16(ggml_context *, Tensor *up_weight, Tensor *lo, Tensor *normalized);
bool supports_fp16_prefill_gemm();
Tensor *hc_q8_down(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *hc_q8_mix(ggml_context *, Tensor *weight, Tensor *q8, Tensor *normalized,
                  Tensor **packed, Tensor *&routed);
Tensor *vocabulary_peaks(ggml_context *, Tensor *logits, int width, bool per_row = false);
Tensor *vocabulary_tile_ids(ggml_context *, Tensor *tiles, int width);
Tensor *vocabulary_subset(ggml_context *, Tensor *weight, Tensor *q8, Tensor *tiles, int width);
Tensor *vocabulary_token(ggml_context *, Tensor *local, Tensor *tiles, int width);
#endif
} // namespace qwenedge::native
