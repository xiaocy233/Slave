#pragma once
#include "ggml.h"

namespace qwenedge::native {
ggml_tensor *cuda_tree_path_peaks(ggml_context *, ggml_tensor *peaks, ggml_tensor *path);
ggml_tensor *cuda_tree_commit(ggml_context *, ggml_tensor *storage, ggml_tensor *control,
                               ggml_tensor *descriptors);
ggml_tensor *cuda_tree_mask(ggml_context *, ggml_tensor *positions, ggml_tensor *tree,
                             int window, int sliding, ggml_tensor *selected);
ggml_tensor *cuda_tree_index_scores(ggml_context *, ggml_tensor *scores, ggml_tensor *query,
                                     ggml_tensor *pending, ggml_tensor *ring, ggml_tensor *gamma,
                                     ggml_tensor *positions, ggml_tensor *tree, int rot, float eps, float base);
ggml_tensor *cuda_tree_cells(ggml_context *, ggml_tensor *selected, ggml_tensor *positions, ggml_tensor *tree);
ggml_tensor *cuda_tree_dense_cells(ggml_context *, ggml_tensor *positions, ggml_tensor *tree, int window);
} // namespace qwenedge::native
