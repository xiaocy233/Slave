#pragma once
#include "dflash_tree.hpp"
#include "dflash_lookup.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <span>
#include <stdexcept>

namespace qwenedge::native {
inline size_t cuda_lattice_words(unsigned positions) {
    constexpr size_t top = QWENEDGE_DFLASH_CANDIDATES;
    if (positions < 1 || positions > QWENEDGE_DFLASH_PROPOSAL_TOKENS)
        throw std::invalid_argument("Invalid CUDA DFlash2 proposal count");
    return (positions + 1 + (positions - 1) * top) * top;
}

inline DFlashTreeResult cuda_select_tree(std::span<const int> data, const DFlashTreeRequest &request) {
    constexpr unsigned top = QWENEDGE_DFLASH_CANDIDATES;
    constexpr unsigned capacity = QWENEDGE_DFLASH_QUERY_ROWS;
    const auto &p = request.tree;
    const unsigned positions = p.depth;
    if (p.chain > positions || data.size() != cuda_lattice_words(positions))
        throw std::invalid_argument("Invalid CUDA DFlash2 lattice");
    DFlashTreeResult result{};
    std::copy_n(data.begin(), positions * top, result.candidates);
    const auto pairs = data.subspan(positions * top);
    struct Edge {
        unsigned parent, token;
        float score, q, cap;
        int index;
    };
    std::array<Edge, capacity * (QWENEDGE_DFLASH_TREE_CHILDREN + 1)> queue;
    unsigned pending = 0;
    const auto push = [&](Edge e) {
        if (pending >= queue.size()) throw std::runtime_error("Invalid DFlash tree frontier");
        if (e.score >= 0 && e.token != QWENEDGE_DFLASH_NO_TOKEN &&
            std::find(std::begin(p.stop_tokens), std::end(p.stop_tokens), e.token) == std::end(p.stop_tokens))
            queue[pending++] = e;
    };
    auto rate = [&](unsigned depth) {
        auto agreement = lookupAgreement(request.chain[depth], depth, result.candidates);
        return request.chain_rates[depth * QWENEDGE_DFLASH_TREE_AGREEMENTS + unsigned(agreement)];
    };
    bool on_chain[capacity]{true};
    auto expand = [&](unsigned row, int previous, float score) {
        const unsigned depth = result.tree_rows[row].depth;
        if (depth >= p.depth) return;
        const bool lookup = on_chain[row] && depth < p.chain;
        float reserved = lookup ? rate(depth) : 0.f;
        if (lookup && (previous < 0 || depth == 0))
            push({row, request.chain[depth], score * reserved, -1.f, 1.f, -1});
        if (previous < 0) return;
        const unsigned edge = depth ? 1 + (depth - 1) * top + unsigned(previous) : 0;
        std::array<float, top> edges;
        std::memcpy(edges.data(), pairs.data() + edge * top, sizeof(edges));
        const float max_score = *std::max_element(edges.begin(), edges.end());
        if (!std::isfinite(max_score)) return;
        std::array<float, top> prob{};
        float mass = 0;
        for (unsigned k = 0; k < top; ++k) mass += prob[k] = std::exp(edges[k] - max_score);
        float left = 1.f - reserved, bound = score;
        for (unsigned c = 0; c < std::min(QWENEDGE_DFLASH_TREE_CHILDREN, p.children); ++c) {
            const int k = int(std::max_element(prob.begin(), prob.end()) - prob.begin());
            if (!(prob[k] > 0)) break;
            const float q = prob[k] / mass;
            prob[k] = 0;
            const unsigned token = result.candidates[depth * top + k];
            const bool joins = lookup && token == request.chain[depth];
            const float cap = std::clamp(left + (joins ? reserved : 0.f), 0.f, 1.f);
            const float v = std::clamp(q, 1.e-6f, 1.f - 1.e-6f);
            const float z = p.slope * std::log(v / (1.f - v)) + p.intercept[depth];
            const float own = std::min(cap, 1.f / (1.f + std::exp(-z)));
            left = joins ? cap - std::max(own, reserved) : left - own;
            if (joins) reserved = 0.f;
            bound = std::min(bound, score * own);
            push({row, token, bound, q, cap, k});
        }
    };
    result.tree_rows[0] = {1, QWENEDGE_DFLASH_TREE_ROOT, 0};
    result.tree_tokens[0] = p.anchor;
    result.scores[0] = result.scores[1] = result.caps[0] = 1.f;
    result.size = 1;
    expand(0, 0, 1.f);
    while (pending && result.size < positions + 1) {
        const auto best = std::max_element(queue.begin(), queue.begin() + pending,
            [](const Edge &a, const Edge &b) { return a.score < b.score; });
        const Edge edge = *best;
        std::move(best + 1, queue.begin() + pending, best);
        --pending;
        unsigned row = 1;
        while (row < result.size && (result.tree_rows[row].parent != edge.parent ||
                                     result.tree_tokens[row] != edge.token)) ++row;
        if (row == result.size) {
            const auto &parent = result.tree_rows[edge.parent];
            result.tree_rows[row] = {parent.ancestors | (1u << row), uint16_t(edge.parent), uint16_t(parent.depth + 1)};
            result.tree_tokens[row] = edge.token;
            result.scores[2*row+1] = edge.score;
            result.scores[2*row] = edge.q;
            result.caps[row] = edge.cap;
            on_chain[row] = on_chain[edge.parent] && parent.depth < p.chain && request.chain[parent.depth] == edge.token;
            ++result.size;
        } else if (edge.index >= 0 && result.scores[2*row] < 0.f) {
            result.scores[2*row] = edge.q;
            result.caps[row] = edge.cap;
        }
        expand(row, edge.index, edge.score);
    }
    return result;
}
}
