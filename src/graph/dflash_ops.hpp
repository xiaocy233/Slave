#pragma once
#include "ggml.h"

namespace qwenedge::native {
class MappedDflashCodebooks;
ggml_tensor *dflash_tree(ggml_context *, ggml_tensor *logits, ggml_tensor *hidden,
                        ggml_tensor *predecessor, ggml_tensor *successor, ggml_tensor *request,
                        ggml_tensor *tiles = nullptr);
ggml_tensor *dflash_conv(ggml_context *, ggml_tensor *input, ggml_tensor *dynamic,
                         ggml_tensor *base, ggml_tensor *residual, bool finish);
ggml_tensor *dflash_positions(ggml_context *, ggml_tensor *positions, int capacity);
ggml_tensor *dflash_gather_kv(ggml_context *, ggml_tensor *ring, ggml_tensor *current,
                              ggml_tensor *positions, int columns, int sliding);
ggml_tensor *dflash_mask(ggml_context *, ggml_tensor *positions, int columns, int sliding, bool causal);
ggml_tensor *dflash_candidates(ggml_context *, ggml_tensor *logits, int vocabulary, int shards = 64,
                              ggml_tensor *token_ids = nullptr, bool subset = false);
ggml_tensor *dflash_select(ggml_context *, ggml_tensor *candidates, ggml_tensor *hidden,
                           ggml_tensor *predecessor, ggml_tensor *successor, ggml_tensor *anchor,
                           int vocabulary, float softcap, ggml_tensor *&picks, ggml_tensor *&confidence,
                           MappedDflashCodebooks *mapped = nullptr);
} // namespace qwenedge::native
