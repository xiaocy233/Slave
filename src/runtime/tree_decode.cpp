#include "session_state.hpp"
#include "graph/dflash_policy.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "graph/cuda_tree.hpp"
#endif
#include <algorithm>
#include <cstring>

namespace qwenedge {
using namespace native;

TreeHistory::TreeHistory(const Vocab &vocab) {
    stop_tokens.fill(QWENEDGE_DFLASH_NO_TOKEN);
    size_t stops = 0;
    for (int token = 0; token < vocab.size(); ++token)
        if (vocab.stop(token)) {
            if (stops == stop_tokens.size()) throw std::runtime_error("Too many tree stop tokens");
            stop_tokens[stops++] = uint32_t(token);
        }
}

Runner *Session::State::tree_commit_draft() const {
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    return (draft && !draft->memory.host_buffer) ? draft.get() : nullptr;
#else
    return nullptr;
#endif
}

bool Session::State::verify_tree(Output &output, int end, int k, Clock::time_point round_start,
                                 qwenedge_result &result) {
    if (!tree_history) tree_history.emplace(vocab);
    auto &state = *tree_history;
    const int anchor = history.back();
    std::vector<int> block{anchor};
    bool active = true;
    // History includes the pending anchor but never rejected tree rows.
    // A short reply can skip tree verification entirely between updates.
    state.index.appendCommitted(history);
    native::DFlashTreeRequest request{};
    const auto &calibration = state.acceptance.acceptance();
    request.tree.depth = uint32_t(k);
    request.tree.children = QWENEDGE_DFLASH_TREE_CHILDREN;
    request.tree.slope = calibration.slope;
    std::copy(calibration.intercepts.begin(), calibration.intercepts.end(), request.tree.intercept);
    std::copy(state.stop_tokens.begin(), state.stop_tokens.end(), request.tree.stop_tokens);
    auto chain = state.index.proposals(request.tree.depth);
    request.tree.chain = uint32_t(chain.size());
    std::copy(chain.begin(), chain.end(), request.chain);
    const uint32_t match_length = state.index.match().length;
    for (unsigned depth = 0; depth < chain.size(); ++depth)
        for (unsigned agreement = 0; agreement < LookupAcceptance::kAgreements; ++agreement)
            request.chain_rates[depth * LookupAcceptance::kAgreements + agreement] =
                state.lookup_acceptance.rate(match_length, depth, LookupAgreement(agreement));
    draft->memory.tree_request = request;
    const bool subset = use_static_draft_subset() && native::DFlashVocabulary::use_subset(history);
    block.resize(k + 1, mask);

    auto packed = draft->run(subset ? Pass::ProposeTreeSubset : Pass::ProposeTree, position, 0, block);

#ifdef QWENEDGE_HAS_CUDA
    request.tree.anchor = uint32_t(anchor);
    const auto tree = native::cuda_select_tree(packed, request);
#else
    native::DFlashTreeResult tree{};
    if (packed.size() * sizeof(int) != sizeof(tree)) throw std::runtime_error("Invalid tree selector output");
    std::memcpy(&tree, packed.data(), sizeof(tree));
#endif
    // Keep all selected nodes, including siblings. The preorder
    // permutation only changes their storage order.
    auto &layout = target->memory.tree_result;
    layout = native::tree_preorder(tree, k);
    const int real_size = int(layout.size);
#ifdef QWENEDGE_HAS_CUDA
    // Pad short trees to fixed k+1 rows on CUDA so VerifyTree reuses a single captured CUDA Graph.
    const int pad_target = std::min(k + 1, o.context - position);
    if (devices.gpu && pad_target > real_size && pad_target <= int(QWENEDGE_DFLASH_QUERY_ROWS)) {
        for (int j = real_size; j < pad_target; ++j) {
            layout.rows[j] = {1u | (1u << uint32_t(j)), 0u, 1u};
            layout.tokens[j] = uint32_t(anchor);
        }
        layout.size = uint32_t(pad_target);
    }
#endif
    const int physical = int(layout.size);
    block.assign(layout.tokens, layout.tokens + physical);
    if (split) split->live_rows(physical);
    if (split && physical > 0)
        split->prefetch_for_tokens(std::span<const int>(block).first(size_t(physical)), 2);
#ifdef QWENEDGE_HAS_METAL
    const bool psi_tree_on = split && split->has_psi_bridge() &&
                             split->resident_slots() < model.dimensions.experts &&
                             draft && draft->memory.psi_c_anchor && draft->memory.psi_z[0];
    if (psi_tree_on) {
        const Tensor *emb_w = model.host_token_embedding ? model.host_token_embedding : model.get("token_embd.weight");
        const int prev_tok = history.size() >= 2 ? history[history.size() - 2] : anchor;
        const float *z_ptrs[5]{};
        for (int zi = 0; zi < 5; ++zi)
            z_ptrs[zi] = static_cast<const float *>(draft->memory.psi_z[zi]->data);
        const auto *c_anc = static_cast<const ggml_fp16_t *>(draft->memory.psi_c_anchor->data);
        split->psi_launch_async(emb_w, std::span<const int>(block).first(size_t(physical)), prev_tok, z_ptrs, c_anc);
    }
#endif
    autotune.prepare_round(result.rounds, physical);

#ifdef QWENEDGE_HAS_CUDA
    if (sampling_buffer) sampler.prepare_target(device_sampler.input, history, block, 0, &layout);
#endif
    auto picks = target->run(Pass::VerifyTree, position, rollback, block);
#ifdef QWENEDGE_HAS_METAL
    if (psi_tree_on) split->psi_end_round();
#endif

    result.proposed += real_size - 1;
    result.verified += real_size - 1;
    std::vector<int> path{0};
    for (;;) {
        int child = -1, row = path.back();
        if (o.sampling.needs_logits()) picks.at(row) = sample_row(row, picks.at(row));
        for (int j = row + 1; j < real_size; ++j)
            if (layout.rows[j].parent == row && block[j] == picks[row]) {
                child = j;
                break;
            }
        if (child < 0) break;
        ++result.accepted;
        active = output.emit(block[child]);
        if (!active) break;
        path.push_back(child);
    }

    if (split && !path.empty()) {
        int acc_toks[8];
        const size_t n_acc = std::min<size_t>(path.size(), 8);
        for (size_t i = 0; i < n_acc; ++i) acc_toks[i] = block[path[i]];
        split->commit_verified_tokens(std::span<const int>(acc_toks, n_acc));
    }
    target->commit_tree(position, path, tree_commit_draft());
#ifdef QWENEDGE_HAS_METAL
    if (kv_ssd) kv_ssd->commit_verified(position, int(path.size()), path);
#endif

    const auto done = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(done - round_start).count();

    std::vector<uint32_t> selected;
    for (int row : path)
        selected.push_back(uint32_t(picks.at(row)));
    const auto labels = DFlashAcceptance::treeLabels({tree.tree_tokens, tree.size}, {tree.tree_rows, tree.size},
                                                     {tree.scores, 2 * tree.size}, {tree.caps, tree.size}, selected);
    state.acceptance.observe(labels);
    if (!chain.empty()) {
        const auto outcome = lookupOutcome(chain, {tree.tree_tokens, tree.size}, {tree.tree_rows, tree.size}, tree.size,
                                           selected, tree.candidates);
        state.lookup_acceptance.observe(match_length, outcome.verified, outcome.accepted);
    }
    autotune.finish_round(result.rounds, physical, int(path.size()), ms * 1000);

    ++result.rounds;
    if ((result.rounds & 7) == 1) report_memory("decode-tree");
    position += int(path.size());
    rollback = 0;
    deferred_rows = tree_commit_draft() ? 0 : int(path.size());
    if (!active || int(history.size()) == end) return false;
    result.rollbacks += real_size > int(path.size());
    return output.emit(picks.at(path.back()));
}

} // namespace qwenedge
