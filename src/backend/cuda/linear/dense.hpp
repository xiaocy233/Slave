#pragma once
#include "model/model.hpp"

namespace slave::native {
#ifdef SLAVE_HAS_CUDA
bool supports_dense_q6();
bool dense_q6_weight(const Tensor *weight);
std::shared_ptr<MappedEmbedding> map_token_embedding(Tensor *weight, const void *bytes);
Tensor *mapped_embedding_rows(ggml_context *, MappedEmbedding &, Tensor *weight, Tensor *ids);
Tensor *dense_standard(ggml_context *, Tensor *weight, Tensor *q8, Tensor *live);
Tensor *vocabulary_argmax(ggml_context *, Tensor *weight, Tensor *q8, int tiles, Tensor *selected = nullptr, int width = 128);
Tensor *vocabulary_partial_peaks(ggml_context *, Tensor *partial, int groups_per_tile);
Tensor *dense_q8_rows(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *dense_bf16_rows(ggml_context *, Tensor *weight, Tensor *x);
Tensor *hc_q8_down(ggml_context *, Tensor *weight, Tensor *q8);
Tensor *hc_q8_mix(ggml_context *, Tensor *weight, Tensor *q8, Tensor *normalized);
Tensor *vocabulary_peaks(ggml_context *, Tensor *logits, int width);
Tensor *vocabulary_subset(ggml_context *, Tensor *weight, Tensor *q8, Tensor *tiles, int width);
Tensor *vocabulary_token(ggml_context *, Tensor *local, Tensor *tiles, int width);
#endif
} // namespace slave::native
