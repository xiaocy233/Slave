#pragma once
#include "ggml.h"

namespace qwenedge::native {
constexpr int sample_rows = 16;
constexpr int proposal_support = 16;

// All random numbers are independent across roles. A tree uses one target
// variate per depth, and the history of each row contains only its ancestors.
struct SampleRow {
    double draw, accept;
    int recent[64];
};
struct SampleInput {
    double temperature, min_p, top_p, repeat_penalty;
    int top_k, vocab, proposals, draft_offset;
    double proposal_draw[sample_rows];
    SampleRow row[sample_rows];
};
struct SparseProposal {
    double prob[proposal_support];
    int id[proposal_support];
    int choice;
};
struct DeviceSampler {
    SampleInput input{};
    ggml_tensor *probabilities = nullptr;
    bool rejection = false;
};

ggml_tensor *cuda_sample_target(ggml_context *, ggml_tensor *logits, ggml_tensor *config,
                                const DeviceSampler &);
ggml_tensor *cuda_sample_dflash(ggml_context *, ggml_tensor *lattice, ggml_tensor *config,
                                ggml_tensor *probabilities, int rows);
ggml_tensor *cuda_sample_mtp(ggml_context *, ggml_tensor *logits, ggml_tensor *config,
                             ggml_tensor *probabilities, ggml_tensor *tiles, int tile_width);
} // namespace qwenedge::native
