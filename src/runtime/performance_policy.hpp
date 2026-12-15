#pragma once
#include <algorithm>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

namespace qwenedge::native {
inline bool compact_vocab_policy(int rows, int columns) {
    return rows == 1 && columns >= 65536;
}
inline bool warp_q6_policy(int rows, int k, int columns) {
    return (rows == 2 || rows == 3) && k == 2048 && columns >= 4096 && columns <= 12288;
}
inline bool wide_vocab_policy(int rows) { return rows == 5 || rows == 6; }

inline std::vector<int> consensus_suffix(std::span<const int> text, int width) {
    const int n = int(text.size()), match = std::max(8, 2 * width);
    if (width <= 0 || n < match + width) return {};
    std::vector<int> candidate;
    int agreements = 0;
    // Require two historical continuations to agree; a single generic phrase
    // is not sufficient evidence to replace the learned draft.
    for (int end = n - width; end >= std::max(match, n - 512); --end) {
        if (!std::equal(text.end() - match, text.end(), text.begin() + end - match)) continue;
        std::vector<int> next(text.begin() + end, text.begin() + end + width);
        if (agreements && next != candidate) return {};
        candidate = std::move(next);
        ++agreements;
    }
    return agreements >= 2 ? candidate : std::vector<int>{};
}

// Compare useful tokens per wall time, not acceptance alone. Losing probes
// back off exponentially; periodic reference rounds detect workload changes.
// This selects the proposal source, never the CLI draft length or cutoff.
class SuffixPolicy {
    double reference_us_ = 0, suffix_us_ = 0;
    int samples_ = 0, next_probe_ = 16, backoff_ = 8;
  public:
    bool use(int round) const {
        return samples_ > 0 && round >= next_probe_;
    }
    void observe(bool suffix, int tokens, double us, int round) {
        if (tokens <= 0 || !(us > 0) || !std::isfinite(us)) return;
        const double cost = us / tokens;
        if (!suffix) {
            if (round < 8) return; // lazy graph construction is not a steady reference
            reference_us_ = samples_++ ? .8 * reference_us_ + .2 * cost : cost;
            return;
        }
        suffix_us_ = suffix_us_ ? .8 * suffix_us_ + .2 * cost : cost;
        const bool wins = reference_us_ > 0 && suffix_us_ < reference_us_ * .95;
        if (wins) {
            backoff_ = 8;
            next_probe_ = round + (round % 16 == 15 ? 2 : 1);
        } else {
            next_probe_ = round + backoff_;
            backoff_ = std::min(256, backoff_ * 2);
        }
    }
};
} // namespace qwenedge::native
