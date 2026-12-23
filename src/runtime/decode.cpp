#include <cstring>
#include "session_state.hpp"
#include "draft_prefix.hpp"
#include "performance_policy.hpp"
#include "graph/dflash_policy.hpp"
#include "spec_io_controller.hpp"
#include <algorithm>

namespace qwenedge {
using namespace native;

namespace {
std::vector<int> lookup(std::span<const int> text, int width, int min_match = 1) {
    if (!width) return {};
    const int n = int(text.size());
    for (int length = std::min(8, n - 1); length >= min_match; --length)
        for (int end = n - 1; end >= std::max(length, n - 512); --end)
            if (std::equal(text.end() - length, text.end(), text.begin() + end - length))
                return {text.begin() + end, text.begin() + std::min(n, end + width)};
    return {};
}
} // namespace

int Session::State::sample_row(int row, int pick) {
#ifdef QWENEDGE_HAS_CUDA
    if (sampling_buffer) {
        if (pick < 0 || pick >= vocab.size()) throw std::runtime_error("Invalid CUDA sample");
        sampler.consume();
        return pick;
    }
#else
    (void)pick;
#endif
    const size_t size = size_t(model.output_weight()->ne[1]);
    const auto logits = std::span<const float>(target->memory.logits);
    if (row < 0 || (size_t(row) + 1) * size > logits.size())
        throw std::runtime_error("Missing target logits for verification row");
    return sampler.draw(logits.subspan(size_t(row) * size, std::min(size, size_t(vocab.size()))), history);
}

bool Session::State::use_static_draft_subset() const {
#ifdef QWENEDGE_HAS_CUDA
    // The CUDA head uses target-selected tiles or the full vocabulary.
    if (devices.gpu) return false;
#endif
    return drafter && drafter->architecture.dflash2() && vocab.size() == native::DFlashVocabulary::vocabulary;
}

bool Session::State::use_metal_spec_io() const {
#ifdef QWENEDGE_HAS_METAL
    return devices.gpu && split && !tree_dflash && draft && !mtp &&
           drafter && drafter->architecture.dflash2() && !cb.keep && o.draft_min_p <= 0.0f;
#else
    return false;
#endif
}

#ifdef QWENEDGE_HAS_METAL
bool Session::State::uses_mtp_chain(int steps) const {
    if (!mtp || steps < 2 || steps >= 8 || draft->shape.hc <= 1 || draft->memory.host_buffer) return false;
    auto *norm =
        (drafter ? *drafter : model).find(Weights::layer_name(draft->shape.first_layer, "hc_attn_norm.weight"));
    return norm && norm->buffer && !ggml_backend_buffer_is_host(norm->buffer);
}
#endif

Session::State::LinearRound Session::State::propose_linear(const RoundModes &modes, int k, int ceiling,
                                                           std::span<const int> continuation,
                                                           std::vector<float> *confidence, int round) {
    const bool reuse = !continuation.empty();
    const int draft_width = modes.joined_round ? ceiling : k;
    const int anchor = history.back();
    LinearRound result;
    auto &[block, picks, live, base_exp_acc, injected, seeded_mtp] = result;
    block.push_back(anchor);
#ifdef QWENEDGE_HAS_CUDA
    const bool sampled_draft = device_sampler.rejection && !reuse && k > 0;
    if (sampled_draft) sampler.prepare_draft(device_sampler.input, width, history);
#endif
    auto mtp_rows = [&](std::span<const int> proposals) {
        int rows = 1;
        for (int token : proposals.first(k)) {
            ++rows;
            if (vocab.stop(token)) break;
        }
        return rows;
    };
    if (reuse) {
        live = mtp_rows(continuation);
        block.insert(block.end(), continuation.begin(), continuation.end());
    } else if (modes.split_proposal && draft_width > 0 && k > 0) {
        block.resize(draft_width + 1, anchor);
        auto guesses = target->run(Pass::MtpPropose, position, rollback, block, nullptr, draft.get());
        live = mtp_rows(guesses);
        std::copy(guesses.begin(), guesses.end(), block.begin() + 1);
        split->live_rows(int(block.size()));
        autotune.prepare_round(round, int(block.size()));
        picks = target->run(Pass::VerifyKnown, position, rollback, block, nullptr, draft.get());
        seeded_mtp = true;
    } else if (modes.joined_round && draft_width > 0 && (!mtp || k > 0 || modes.joined_mtp)) {
        block.resize(draft_width + 1, mtp ? anchor : mask);
        if (split) split->live_rows(int(block.size()));
        autotune.prepare_round(round, int(block.size()));
        picks = target->run(Pass::Verify, position, rollback, block, nullptr, draft.get());
        if (mtp) {
            seeded_mtp = modes.joined_mtp;
            // The target computed every physical row. Stop tokens and the
            // output budget only shorten the logical proposal prefix.
            live = mtp_rows(picks);
        } else {
            injected = true;
            if (int(picks.size()) == 2 * draft_width + 3) {
                const int bits = picks.back();
                picks.pop_back();
                std::memcpy(&base_exp_acc, &bits, sizeof(float));
            }
            live = picks.back();
            picks.pop_back();
            if (live < 1 || live > draft_width + 1) throw std::runtime_error("Invalid GPU draft prefix");
            live = std::min(live, k + 1);
        }
        std::copy_n(picks.begin(), draft_width, block.begin() + 1);
        picks.erase(picks.begin(), picks.begin() + draft_width);
#ifdef QWENEDGE_HAS_METAL
    } else if (uses_mtp_chain(k)) {
        // PLE row hashes need the proposed IDs on the host, once per round.
        target->advise_ple(position, std::span<const int>(&anchor, 1));
        block.resize(k, anchor);
        auto proposals = draft->run(Pass::MtpChain, position, 0, block);
        block.resize(1);
        const int count = mtp_rows(proposals) - 1;
        block.insert(block.end(), proposals.begin(), proposals.begin() + count);
#endif
    } else if (mtp) {
        for (int i = 0; i < k; ++i) {
#ifdef QWENEDGE_HAS_CUDA
            if (sampled_draft) device_sampler.input.draft_offset = i;
#endif
            auto pick =
                draft->run(i ? Pass::MtpNext : Pass::MtpFirst, position + i, 0, std::span<const int>(block).last(1));
            if (pick.at(0) < 0 || pick[0] >= vocab.size()) throw std::runtime_error("MTP returned invalid proposal ID");
            block.push_back(pick[0]);
            if (vocab.stop(block.back())) break;
        }
    } else if (draft && k > 0) {
        int proposal_width = draft_width;
#ifdef QWENEDGE_HAS_CUDA
        // A causal draft cannot see the extra trailing mask positions.
        // Reuse the steady proposal graph for short output tails. Never
        // change the number of candidates offered to the target or callback.
        if (devices.gpu && drafter->architecture.dflash2() && !cb.keep && draft_width < width && ceiling == width &&
            draft->has_plan(confidence ? Pass::ProposeScored : Pass::Propose, width + 1))
            proposal_width = width;
#endif
        block.resize(proposal_width + 1, mask);
        const bool subset = use_static_draft_subset() && native::DFlashVocabulary::use_subset(history);
        const Pass proposal_pass = confidence ? Pass::ProposeScored : subset ? Pass::ProposeSubset : Pass::Propose;
        auto proposal = draft->run(proposal_pass, position, 0, block, confidence);
        if (proposal.size() != size_t(proposal_width) ||
            std::any_of(proposal.begin(), proposal.end(), [&](int id) { return id < 0 || id >= vocab.size(); }))
            throw std::runtime_error("DFlash returned invalid proposal IDs");
        block.resize(draft_width + 1);
        std::copy_n(proposal.begin(), draft_width, block.begin() + 1);
    } else {
        auto proposal = lookup(history, k);
        block.insert(block.end(), proposal.begin(), proposal.end());
    }
    return result;
}

void Session::State::decode(Output &output, int output_end, const RoundModes &modes, qwenedge_result &result,
                            bool active) {
    const bool dflash_suffix = !tree_dflash && draft && !mtp && drafter && drafter->architecture.dflash2() && !cb.keep;
    std::vector<float> confidence;
    const bool spec_io_on = use_metal_spec_io();
    const bool score = draft && !mtp && !tree_dflash && !cb.keep && (o.draft_min_p > 0 || spec_io_on);
    const bool fixed =
        split && (o.draft_min_p > 0) && model.architecture.accepts_feature_draft() && !(drafter && drafter->architecture.dflash2());
    const float min_confidence = o.draft_min_p;
    SuffixPolicy suffix_policy;
    native::SpecIoController spec_ctrl;
    native::PromptSuffixIndex prompt_sidx;
    native::FullSuffixIndex full_sidx;
    const bool use_full_suf = spec_io_on;
    if (spec_io_on) {
        if (use_full_suf) full_sidx.sync(history);
        else prompt_sidx.build(history);
    }
#ifdef QWENEDGE_HAS_CUDA
    FullSuffixIndex full_suffix;
    JoinedLiveController live_ctrl;
    const bool is_moe_offload = split && split->resident_slots() < model.dimensions.experts;
    const bool cuda_live_adapt = modes.joined_round && draft && !mtp && drafter && drafter->architecture.dflash2();
    live_ctrl.init(cuda_live_adapt, is_moe_offload, split ? split->resident_slots() : model.dimensions.experts,
                   model.dimensions.experts);
#endif
    if (split) split->decode_io(drafter && drafter->architecture.dflash2());
    while (active && int(history.size()) < output_end) {

        const auto round_start = Clock::now();

        // Run anchor-token expert prefetch before place() so it takes priority over generic background warming.
        if (split && !history.empty()) {
            const int anc = history.back();
            split->prefetch_for_tokens(std::span<const int>(&anc, 1), 6);
        }
        if (split) split->place(cb, result.rounds + 1);

        inject_committed();
        // Verification already returns a next token for its last live row.
        // The final output position never needs a draft or another expert row.
        const int remaining = output_end - int(history.size()) - 1;
#ifdef QWENEDGE_HAS_CUDA
        if (live_ctrl.active()) target->set_live_rule(live_ctrl.slope_ratio(), live_ctrl.acc_scale());
        const int target_w = width;
        const int ceiling = std::min(target_w, o.context - position - 1);
        if (dflash_suffix) full_suffix.sync(history);
        std::vector<int> continuation;
        if (dflash_suffix && suffix_policy.use(result.rounds) && remaining > 0) {
            const int s_len = std::min(width, o.context - position - 1);
            continuation = full_suffix.query(history, s_len);
            if (continuation.empty()) continuation = consensus_suffix(history, ceiling, /*long_scan=*/false);
        }
        const bool reuse = !continuation.empty() && int(continuation.size()) >= ceiling;
        const int depth = reuse ? int(continuation.size()) : target_w;
        const int k = std::min(depth, remaining);
#else
        const int ceiling = std::min(width, o.context - position - 1);
        if (spec_io_on) {
            if (use_full_suf) full_sidx.sync(history);
            else prompt_sidx.extend(history);
        }
        std::vector<int> continuation;
        if (use_full_suf && remaining > 0) {
            continuation = full_sidx.query(history, ceiling);
        } else if (spec_io_on && suffix_policy.use(result.rounds) && remaining > 0) {
            continuation = prompt_sidx.lookup_skip(history, ceiling);
        } else if (dflash_suffix && suffix_policy.use(result.rounds) && remaining > 0) {
            continuation = consensus_suffix(history, ceiling);
        }
        const bool reuse = !continuation.empty() && int(continuation.size()) == ceiling;
        const int depth = reuse ? ceiling : width;
        const int k = std::min(depth, remaining);
#endif
        const int anchor = history.back();
        // The tree mailbox reads the anchor and its descendants together.
        // Starting another PLE read here would serialize the two requests.
        bool warm_anchor = draft && !mtp && drafter && drafter->architecture.dflash2();
#if defined(QWENEDGE_HAS_CUDA) && defined(_WIN32)
        if (tree_dflash && k > 0 && model.has_windows_ple() && target->shape.ple_layer > 0) warm_anchor = false;
#endif
        if (warm_anchor) target->advise_ple(position, std::span<const int>(&anchor, 1));
        if (tree_dflash && k > 0) {
            active = verify_tree(output, output_end, k, round_start, result);
            continue;
        }
        confidence.clear();
        auto round =
            propose_linear(modes, k, ceiling, reuse ? std::span<const int>(continuation) : std::span<const int>{},
                           score ? &confidence : nullptr, result.rounds);
        auto &[block, picks, live, base_exp_acc, injected, seeded_mtp] = round;
        result.proposed += (mtp && live ? live : int(block.size())) - 1;
        if (cb.keep) {
            size_t kept = cb.keep(cb.user, position, block.data() + 1, block.size() - 1);
            if (kept >= block.size()) throw std::runtime_error("Draft policy returned an invalid prefix");
            block.resize(kept + 1);
        } else if (reuse && split) {
            const int prev_tok = history.size() >= 2 ? history[history.size() - 2] : anchor;
            split->psi_eval_token_only_round(block, prev_tok, position, history);
        } else if (spec_io_on && !reuse && !confidence.empty()) {
            const int max_k = int(block.size()) - 1;
            const bool streaming_moe = split && split->resident_slots() < model.dimensions.experts;
            const bool kv_ovf = kv_ssd && kv_ssd->metal() && position > 32768;
            if (split) split->set_kv_overflow(kv_ovf);
            size_t kept = spec_ctrl.choose_prefix(std::span<const float>(confidence).first(max_k), max_k, streaming_moe, kv_ovf);
            block.resize(1 + kept);
#ifdef QWENEDGE_HAS_METAL
            const bool psi_active = split && split->has_psi_bridge() && streaming_moe &&
                                    draft && draft->memory.psi_c_anchor && draft->memory.psi_z[0];
            if (psi_active) {
                const Tensor *emb_w = model.host_token_embedding ? model.host_token_embedding : model.get("token_embd.weight");
                const int prev_tok = history.size() >= 2 ? history[history.size() - 2] : anchor;
                const float *z_ptrs[5]{};
                for (int zi = 0; zi < 5; ++zi)
                    z_ptrs[zi] = static_cast<const float *>(draft->memory.psi_z[zi]->data);
                const auto *c_anc = static_cast<const ggml_fp16_t *>(draft->memory.psi_c_anchor->data);
                split->psi_launch_async(emb_w, block, prev_tok, z_ptrs, c_anc, position, history);
            }
#endif
        } else if (!confidence.empty() && min_confidence > 0.0f) {
            if (confidence.size() < block.size() - 1) throw std::runtime_error("Incomplete draft confidence vector");
            const size_t max_k = block.size() - 1;
            size_t kept = draft_prefix(std::span<const float>(confidence).first(max_k), min_confidence);
#ifdef QWENEDGE_HAS_CUDA
            // Snap adaptive prefix to odd discrete buckets {0, 1, 3, 5, 7} so CUDA captures <= 5 target graphs.
            if (devices.gpu && !cb.keep && width >= 5 && drafter && drafter->architecture.dflash2() && kept >= 2)
                kept = std::min(max_k, kept | size_t{1});
#endif
            block.resize(1 + kept);
        }
        if (!live) live = int(block.size());
        result.verified += live - 1;
        // The recurrent rollback distance counts physical rows, including the
        // causal tail skipped by resident kernels and padded CPU expert work.
        if (fixed) block.resize(std::min(width + 1, o.context - position), anchor);
        if (split) split->live_rows(live);
        // Prefetch one cold expert for the verified batch in the window before layer 0 runs.
        if (split && live > 0) {
            split->prefetch_for_tokens(std::span<const int>(block).first(size_t(live)), 1);
        }
        const int physical = int(block.size());
        if (picks.empty()) {
            autotune.prepare_round(result.rounds, physical);
#ifdef QWENEDGE_HAS_CUDA
            if (sampling_buffer)
                sampler.prepare_target(device_sampler.input, history, block,
                                       (device_sampler.rejection && !reuse && k > 0) ? live - 1 : 0);
#endif
            picks = target->run(Pass::Verify, position, rollback, block);
        }
        auto verify_end = Clock::now();
        block.resize(live);

        ++result.rounds;
        if ((result.rounds & 7) == 1) report_memory("decode");
        int keep = 1;
        for (;;) {
            if (o.sampling.needs_logits()) picks.at(keep - 1) = sample_row(keep - 1, picks.at(keep - 1));
            if (keep == int(block.size()) || block[keep] != picks[keep - 1]) break;
            ++result.accepted;
            active = output.emit(block[keep]);
            // On cancellation the last emitted token starts the next prefill,
            // just as it does when the single-token decoder stops at a callback.
            if (!active) break;
            ++keep;
        }
        // Only the emitted, materialized prefix survives. A bonus token stays
        // pending until the next verify or the next user turn's prefill.
        rollback = physical - keep;
#ifdef QWENEDGE_HAS_METAL
        if (kv_ssd && kv_ssd->metal() && model.architecture.graph == BlockGraph::HyperConnection)
            kv_ssd->commit_verified(position, keep);
#endif
        const double round_us = std::chrono::duration<double, std::micro>(verify_end - round_start).count();
        autotune.finish_round(result.rounds - 1, physical, keep, round_us);
        if (dflash_suffix) suffix_policy.observe(reuse, keep, round_us, result.rounds - 1);
        if (spec_io_on) spec_ctrl.observe_round(physical, keep, round_us / 1000.0, confidence, reuse);
#ifdef QWENEDGE_HAS_CUDA
        if (live_ctrl.active() && !reuse && injected && ceiling > 0 && k == ceiling)
            live_ctrl.observe(live, keep - 1, base_exp_acc, round_us);
#endif
        if (split && keep > 0) split->commit_verified_tokens(std::span<const int>(block).first(size_t(keep)));
        if (split && split->has_psi_bridge()) split->psi_end_round(keep, history);
        position += keep;
        if (seeded_mtp) target->commit_mtp(*draft, keep);
        deferred_rows = draft && !injected && !seeded_mtp ? keep : 0;
        if (!active || int(history.size()) == output_end) break;
        result.rollbacks += live > keep;
        active = output.emit(picks.at(keep - 1));
    }
}

} // namespace qwenedge
