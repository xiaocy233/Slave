#pragma once
#include "options.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/sampling.hpp"
#include "graph/dflash_tree.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace qwenedge {
// Drafts only propose paths. Draw once per emitted target position, so
// unvisited siblings and discarded suffixes never advance the generator.
class TargetSampler {
    struct Candidate {
        double score;
        int id;
    };
    std::vector<Candidate> candidates;
    std::mt19937_64 rng;
#ifdef QWENEDGE_HAS_CUDA
    std::mt19937_64 speculative_rng;
    static double uniform(std::mt19937_64 &stream) { return double(stream() >> 11) * 0x1.0p-53; }
#endif
    uint64_t seed_value = 0;
    const SamplingOptions &options;

  public:
    explicit TargetSampler(const SamplingOptions &o) : options(o) {
        if (!o.greedy) {
            if (o.seed) seed_value = *o.seed;
            else {
                std::random_device random;
                seed_value = (uint64_t(random()) << 32) | random();
            }
            reset();
        }
    }
    uint64_t seed() const { return seed_value; }
    void reset() {
        rng.seed(seed_value);
#ifdef QWENEDGE_HAS_CUDA
        speculative_rng.seed(seed_value ^ UINT64_C(0x8e0c57ba35e70f39));
#endif
    }
#ifdef QWENEDGE_HAS_CUDA
    void prepare_draft(native::SampleInput &in, int rows, std::span<const int> history) {
        if (in.repeat_penalty != 1) {
            auto *recent = in.row[0].recent;
            const int n = std::min<int>(64, int(history.size()));
            std::reverse_copy(history.end() - n, history.end(), recent);
            std::fill(recent + n, recent + 64, -1);
        }
        for (int i = 0; i < rows; ++i) in.proposal_draw[i] = uniform(speculative_rng);
    }
    void prepare_target(native::SampleInput &in, std::span<const int> history, std::span<const int> block,
                        int proposals, const native::DFlashTreeLayout *tree = nullptr) {
        // The first token in a verify block is already in history.
        const int rows = block.empty() ? 1 : int(block.size());
        if (rows > native::sample_rows) throw std::runtime_error("Too many sampling rows");
        in.proposals = proposals;
        auto preview = rng;
        std::array<double, native::sample_rows> draws;
        for (int row = 0; row < rows; ++row) {
            draws[row] = uniform(preview);
            auto &r = in.row[row];
            r.draw = draws[tree ? tree->rows[row].depth : row];
            r.accept = row < proposals ? uniform(speculative_rng) : 0;
            if (in.repeat_penalty == 1) continue;
            int i = 0;
            for (int j = row; j > 0; j = tree ? tree->rows[j].parent : j - 1)
                r.recent[i++] = block[j];
            for (auto it = history.rbegin(); it != history.rend() && i < 64; ++it)
                r.recent[i++] = *it;
            std::fill(r.recent + i, r.recent + 64, -1);
        }
    }
    void consume() { (void)rng(); }
#endif

    int draw(std::span<const float> logits, std::span<const int> history) {
        const auto &o = options;
        candidates.resize(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            if (std::isnan(logits[i]) || logits[i] == INFINITY)
                throw std::runtime_error("Invalid target logit");
            candidates[i] = {logits[i], int(i)};
        }
        if (o.repeat_penalty != 1) {
            std::array<int, 64> recent;
            const auto count = std::min(recent.size(), history.size());
            std::copy_n(history.end() - count, count, recent.begin());
            const auto end = recent.begin() + count;
            std::sort(recent.begin(), end);
            const auto unique = std::unique(recent.begin(), end);
            for (auto it = recent.begin(); it != unique; ++it) {
                if (size_t(*it) >= logits.size()) continue;
                auto &score = candidates[*it].score;
                score = score < 0 ? score * o.repeat_penalty : score / o.repeat_penalty;
            }
        }
        const auto better = [](const Candidate &a, const Candidate &b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        };
        auto first = candidates.begin();
        auto end = candidates.end();
        if (first == end) throw std::runtime_error("Empty target vocabulary");
        const auto best = *std::min_element(first, end, better);
        if (!std::isfinite(best.score)) throw std::runtime_error("No finite target logit");
        if (o.greedy || o.top_k == 1) return best.id;
        if (o.top_k > 0 && size_t(o.top_k) < candidates.size()) {
            std::nth_element(first, first + o.top_k, end, better);
            end = first + o.top_k;
        }
        // p_i / p_max = exp((logit_i - max) / temperature).
        if (o.min_p > 0) {
            const double cutoff = best.score + o.temperature * std::log(o.min_p);
            end = std::remove_if(first, end, [&](const auto &c) { return c.score < cutoff; });
        }
        if (o.top_p < 1) std::sort(first, end, better);
        double mass = 0;
        for (auto it = first; it != end; ++it) {
            it->score = std::exp((it->score - best.score) / o.temperature);
            mass += it->score;
        }
        if (o.top_p < 1) {
            const double threshold = o.top_p * mass;
            mass = 0;
            for (auto it = first; it != end; ++it) {
                mass += it->score;
                if (mass >= threshold) {
                    end = it + 1;
                    break;
                }
            }
        }
        const double draw = double(rng() >> 11) * 0x1.0p-53 * mass;
        double cumulative = 0;
        for (auto it = first; it != end; ++it) {
            cumulative += it->score;
            if (draw < cumulative) return it->id;
        }
        return best.id;
    }
};
} // namespace qwenedge
