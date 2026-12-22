#include "architecture.hpp"
#include "model.hpp"
#include <algorithm>
#include <stdexcept>

namespace qwenedge::native {
namespace {
constexpr RoutedWeights qwen_experts{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
constexpr ChatFormat qwen_chat{"<|im_start|>", "<|im_end|>", "<|endoftext|>",
                               "user\n", "assistant\n", "<think>", "</think>"};
constexpr ChatFormat qwen4_chat{"<|im_start|>", "<|im_end|>", "<|endoftext|>",
                                "user\n", "assistant\n", "<think>", "</think>", true};
const Architecture architectures[] = {
    {"qwen35", BlockGraph::Hybrid, nullptr, true, 4, "post_attention_norm.weight", &qwen_chat},
    {"qwen35moe", BlockGraph::Hybrid, &qwen_experts, true, 4, "post_attention_norm.weight", &qwen_chat},
    {"qwen4exp", BlockGraph::HyperConnection, &qwen_experts, true, 4, "post_attention_norm.weight", &qwen4_chat},
    {"dflash", BlockGraph::FeatureDraft, nullptr, false, 1, "ffn_norm.weight", nullptr, false, false},
    {"dflash2", BlockGraph::FeatureDraft, nullptr, false, 1, "ffn_norm.weight", nullptr, true, false},
    {"dflash", BlockGraph::FeatureDraft, nullptr, false, 1, "ffn_norm.weight", nullptr, true, true},
};
} // namespace

const Architecture &architecture_for(std::string_view name, bool dflash_selector) {
    if (name == "dflash" && dflash_selector)
        return architectures[5];
    for (const auto &arch : architectures)
        if (arch.name == name && !arch.hc_mean_capture)
            return arch;
    throw std::runtime_error("Unsupported GGUF architecture: " + std::string(name));
}

ModelDimensions::ModelDimensions(const Weights &m)
    : blocks(m.number(m.architecture.key("block_count"))),
      mtp_blocks(m.number(m.architecture.key("nextn_predict_layers"), 0)),
      hidden(m.number(m.architecture.key("embedding_length"))),
      experts(m.number(m.architecture.key("expert_count"), 0)),
      used(m.number(m.architecture.key("expert_used_count"), 0)) {
    if (blocks <= 0 || mtp_blocks < 0 || mtp_blocks >= blocks || hidden <= 0)
        throw std::runtime_error("Invalid GGUF layer count or embedding length");
    if (experts < 0 || used < 0 || used > experts ||
        (m.architecture.routed ? used == 0 : used != 0))
        throw std::runtime_error("Expert metadata differs from the declared feed-forward layout");
}

Shape::Shape(const Weights &m, bool head_only) {
    const auto &arch = m.architecture;
    const auto k = arch.name + ".";
    layers = m.dimensions.blocks;
    hidden = m.dimensions.hidden;
    mtp_layers = m.dimensions.mtp_blocks;
    heads = m.number(k + "attention.head_count");
    kv_heads = m.number(k + "attention.head_count_kv");
    head_dim = m.number(k + "attention.key_length");
    rot = m.number(k + "rope.dimension_count", head_dim);
    experts = m.dimensions.experts;
    used = m.dimensions.used;
    interval = m.number(k + "full_attention_interval", arch.full_attention_interval);
    state_dim = m.number(k + "ssm.state_size", 0);
    k_groups = m.number(k + "ssm.group_count", 0);
    v_groups = m.number(k + "ssm.time_step_rank", 0);
    eps = m.real(k + "attention.layer_norm_rms_epsilon", 1e-6f);
    base = m.real(k + "rope.freq_base", 10000);
    window = m.number(k + "attention.sliding_window", 0);
    draft_causal = arch.dflash2() && m.number(k + "attention.causal", 0);
    swa = m.integers(k + "attention.sliding_window_pattern");
    taps = m.integers(k + "target_layers");
    recurrent = m.integers(k + "attention.recurrent_layers");
    hc = m.number(k + "hyper_connection.count", 1);
    if (arch.graph == BlockGraph::HyperConnection) {
        auto pl = m.integers(k + "ple.layers");
        if (!pl.empty() && !head_only) {
            if (pl.size() != 1)
                throw std::runtime_error("Unsupported PLE layout");
            ple_layer = pl[0];
            ngram = m.number(k + "ple.ngram_size");
            per_gram = m.number(k + "ple.heads_per_ngram");
            eos = m.number(k + "ple.eos_token_id");
            multipliers = m.longs(k + "ple.layer_multipliers");
            offsets = m.longs(k + "ple.head_offsets");
            moduli = m.longs(k + "ple.head_vocab_sizes");
            if (ngram < 2 || per_gram <= 0 || multipliers.size() != size_t(ngram) ||
                offsets.size() != size_t((ngram - 1) * per_gram) || moduli.size() != offsets.size() ||
                std::find(moduli.begin(), moduli.end(), 0) != moduli.end())
                throw std::runtime_error("Invalid PLE hash metadata");
        }
        ratios = m.integers(k + "attention.compress_ratios");
        index_budget = m.number(k + "attention.indexer.top_k");
        index_dim = m.number(k + "attention.indexer.key_length");
        index_heads = m.number(k + "attention.indexer.head_count");
        if (hc < 2 || (!ratios.empty() && int(ratios.size()) != layers) || index_budget <= 0)
            throw std::runtime_error("Invalid Qwen4Exp metadata");
    }
    if (layers <= 0 || hidden <= 0 || heads <= 0 || kv_heads <= 0 || head_dim <= 0 || heads % kv_heads ||
        rot <= 0 || rot > head_dim || rot % 2 || interval <= 0 || used > experts ||
        (!swa.empty() && int(swa.size()) != layers) ||
        (!recurrent.empty() && int(recurrent.size()) != layers))
        throw std::runtime_error("Invalid model dimensions");
    if (!head_only && recurrent.empty()) {
        recurrent.resize(layers);
        for (int i = 0; i < layers; ++i)
            recurrent[i] = !arch.feature_draft() && (i + 1) % interval != 0;
    }
    if (head_only) {
        if (mtp_layers != 1)
            throw std::runtime_error("Expected one trained Qwen MTP head");
        first_layer = layers - 1;
        layers = 1;
        recurrent = {0};
    } else {
        layers -= mtp_layers;
        recurrent.resize(layers);
    }
    if (std::any_of(recurrent.begin(), recurrent.end(), [](int v) { return v != 0; }) &&
        (k_groups <= 0 || v_groups <= 0 || v_groups % k_groups || state_dim <= 0))
        throw std::runtime_error("Invalid recurrent layer dimensions");
}

int Shape::warmup_layers() const {
    // Cover each actual layer kind up to the cost of the standard four-layer probe.
    const int limit = std::min(layers, 4);
    int count = 1;
    while (count < limit && recurrent[count] == recurrent[0])
        ++count;
    return count == limit ? 1 : count + 1;
}

void validate_draft(const Weights &target, const Weights &draft, int vocabulary, Backend backend) {
    const bool mtp = !draft.architecture.feature_draft();
    if (mtp ? &draft.architecture != &target.architecture : !target.architecture.accepts_feature_draft())
        throw std::runtime_error("Incompatible target and draft architectures");
    if (draft.dimensions.hidden != target.dimensions.hidden)
        throw std::runtime_error("Draft hidden dimension differs from target");
    if (mtp) {
        if (draft.dimensions.mtp_blocks != 1) throw std::runtime_error("No compatible trained MTP head");
        return;
    }
    if (!draft.architecture.dflash2()) {
        if (target.architecture.graph == BlockGraph::HyperConnection)
            throw std::runtime_error("Qwen4 requires DFlash2 next-layer-mix features");
        return;
    }
    const Shape shape(draft);
    if (draft.architecture.hc_mean_capture) {
        if (target.architecture.graph != BlockGraph::HyperConnection ||
            draft.dflash_vocab_size() != vocabulary || shape.head_dim != 128 ||
            shape.window != dflash2_window ||
            draft.number(draft.architecture.key("selector_rank")) != 256 ||
            draft.number(draft.architecture.key("selector_top_k")) != 16 ||
            draft.number(draft.architecture.key("conv_kernel_size"), 2) != 2 ||
            draft.number(draft.architecture.key("conv_group_size"), 16) != 16)
            throw std::runtime_error("Incompatible Qwen4 DFlash2 (hc_mean) checkpoint");
        const int rev = draft.number(draft.architecture.key("converter_revision"), 0);
        if (rev == 2 && (backend != Backend::Cuda || draft.text(draft.architecture.key("projection_dtype")) != "af4"))
            throw std::runtime_error("DFlash2 revision 2 requires CUDA AF4G64");
        for (int tap : shape.taps)
            if (tap < 0 || tap >= target.dimensions.target_blocks())
                throw std::runtime_error("DFlash2 hc_mean capture is outside target layers");
        return;
    }
    const int revision = draft.number("dflash2.converter_revision", 0);
    if (revision == 2 && (backend != Backend::Cuda || draft.text("dflash2.projection_dtype") != "af4"))
        throw std::runtime_error("DFlash2 revision 2 requires CUDA AF4G64");
    if ((revision != 1 && revision != 2) || draft.text("dflash2.target_architecture") != target.architecture.name ||
        draft.text("dflash2.target_capture") != "next_layer_mix" || target.architecture.graph != BlockGraph::HyperConnection ||
        draft.number("dflash2.vocab_size") != vocabulary || shape.hidden != 2048 || shape.heads != 16 ||
        shape.kv_heads != 2 || shape.head_dim != 128 || shape.window != dflash2_window || !shape.draft_causal ||
        draft.number("dflash2.selector_rank") != 256 || draft.number("dflash2.selector_top_k") != 16)
        throw std::runtime_error("Incompatible Qwen4 DFlash2 checkpoint");
    for (int tap : shape.taps)
        if (tap < 0 || tap + 1 >= target.dimensions.target_blocks())
            throw std::runtime_error("DFlash2 next-layer capture is outside target layers");
}
} // namespace qwenedge::native
