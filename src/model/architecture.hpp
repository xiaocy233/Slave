#pragma once
#include <string>
#include <string_view>
#include <vector>
#include <cstdint>

namespace qwenedge::native {
struct Weights;
enum class Backend;
inline constexpr int dflash2_window = 2048;
void validate_draft(const Weights &target, const Weights &draft, int vocabulary, Backend backend);

enum class BlockGraph { Hybrid, HyperConnection, FeatureDraft };
struct RoutedWeights {
    const char *gate, *up, *down;
    bool contains(std::string_view name) const { return name == gate || name == up || name == down; }
};

struct ChatFormat {
    const char *start, *end, *end_text;
    const char *user_prefix, *assistant_prefix;
    const char *think_start, *think_end;
    bool reasoning_effort = false;
    const char *tool_call_start = "<tool_call>";
    const char *tool_call_end = "</tool_call>";
    const char *tool_response_start = "<tool_response>";
    const char *tool_response_end = "</tool_response>";
};

struct Architecture {
    std::string name;
    BlockGraph graph;
    const RoutedWeights *routed;
    bool gated_query;
    int full_attention_interval;
    const char *ffn_norm;
    const ChatFormat *chat;
    bool is_dflash2 = false;
    bool hc_mean_capture = false;

    bool feature_draft() const { return graph == BlockGraph::FeatureDraft; }
    bool accepts_feature_draft() const { return graph == BlockGraph::Hybrid || graph == BlockGraph::HyperConnection; }
    bool dflash2() const { return is_dflash2; }
    bool group_projections() const { return graph != BlockGraph::HyperConnection; }
    std::string key(const char *field) const { return name + "." + field; }
};
const Architecture &architecture_for(std::string_view name, bool dflash_selector = false);

struct ModelDimensions {
    int blocks, mtp_blocks, hidden, experts, used;
    explicit ModelDimensions(const Weights &);
    int target_blocks() const { return blocks - mtp_blocks; }
};

struct Shape {
    int layers, hidden, heads, kv_heads, head_dim, rot, experts, used, state_dim, k_groups, v_groups;
    int interval, window, mtp_layers, first_layer = 0;
    float eps, base;
    bool draft_causal = false;
    std::vector<int> swa, recurrent, taps;
    int hc = 1, ple_layer = -1, ngram = 0, per_gram = 0, eos = 0, index_budget = 0, index_heads = 0,
        index_dim = 0;
    std::vector<uint64_t> multipliers, offsets, moduli;
    std::vector<int> ratios;
    explicit Shape(const Weights &, bool head_only = false);
    int warmup_layers() const;
    // Shape indices are local. Embedded MTP starts after the target layers.
    int qsa_ratio(int i) const { return ratios.empty() ? 0 : ratios[first_layer + i]; }
    bool archives_kv(int i, BlockGraph graph) const {
        return !recurrent[i] && (graph == BlockGraph::Hybrid || qsa_ratio(i) > 0);
    }
};
} // namespace qwenedge::native
