#pragma once
#include "model/model.hpp"

namespace slave::native {
#ifdef SLAVE_HAS_CUDA
bool supports_dense_q6();
bool dense_q6_weight(const Tensor *weight);
std::shared_ptr<MappedEmbedding> map_token_embedding(Tensor *weight, const void *bytes);
Tensor *mapped_embedding_rows(ggml_context *, MappedEmbedding &, Tensor *weight, Tensor *ids);
Tensor *dense_standard(ggml_context *, Tensor *weight, Tensor *q8, Tensor *live);
Tensor *vocabulary_argmax(ggml_context *, Tensor *weight, Tensor *q8, int tiles, Tensor *selected = nullptr, int width = 128, bool planes = false);
Tensor *vocabulary_partial_peaks(ggml_context *, Tensor *partial, int groups_per_tile, int history);
Tensor *select_partial_tiles(ggml_context *, Tensor *partial, Tensor *destination, int groups_per_tile, int history);
Tensor *dense_q6_streamed(ggml_context *, Tensor *weight, Tensor *q8, int tiles);
Tensor *shared_q8_hidden(ggml_context *, Tensor *gate, Tensor *up, Tensor *activation, bool packed);
Tensor *dense_q8_rows(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *hc_q8_down(ggml_context *, Tensor *weight, Tensor *q8, int warps, bool staged);
Tensor *hc_q8_mix(ggml_context *, Tensor *weight, Tensor *q8, Tensor *normalized);
void upload_q8_panels(Tensor *weight, const void *original);
void upload_q8_planes(Tensor *weight, const void *original);
Tensor *dense_q8_planes(ggml_context *, Tensor *weight, Tensor *q8);
void upload_q6_planes(Tensor *weight, const void *original);
Tensor *dense_q6_planes(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *dense_q8_panel(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *vocabulary_peaks(ggml_context *, Tensor *logits, int width, int history = 0);
Tensor *vocabulary_subset(ggml_context *, Tensor *weight, Tensor *q8, Tensor *tiles, int width, bool planes = false);
Tensor *vocabulary_token(ggml_context *, Tensor *local, Tensor *tiles, int width);
#endif
} // namespace slave::native
