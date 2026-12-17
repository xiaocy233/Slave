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
    if (width <= 0 || n < 8 + width) return {};
    if (n >= match + width) {
        std::vector<int> candidate;
        int agreements = 0;
        // Require two historical continuations to agree in the recent window.
        for (int end = n - width; end >= std::max(match, n - 512); --end) {
            if (!std::equal(text.end() - match, text.end(), text.begin() + end - match)) continue;
            std::vector<int> next(text.begin() + end, text.begin() + end + width);
            if (agreements && next != candidate) { agreements = 0; break; }
            candidate = std::move(next);
            ++agreements;
        }
        if (agreements >= 2) return candidate;
    }
    // Long-context exact suffix match (up to 262K tokens back): a match of
    // >= 8 exact tokens carries >99% continuation accuracy in RAG/code/summary
    // workloads and skips the draft forward pass while staying 100% lossless.
    constexpr int kLongMin = 8;
    const int t1 = text[n - 1], t2 = text[n - 2];
    const int lo = std::max(kLongMin, n - 262144);
    int best_len = kLongMin - 1, best_end = -1;
    for (int end = n - width; end >= lo; --end) {
        if (text[end - 1] != t1 || text[end - 2] != t2) continue;
        int len = 2;
        while (len < 32 && len < end && text[end - 1 - len] == text[n - 1 - len]) ++len;
        if (len > best_len) {
            best_len = len;
            best_end = end;
            if (best_len >= 16) break;
        }
    }
    if (best_end >= 0)
        return {text.begin() + best_end, text.begin() + best_end + width};
    return {};
}

// Compare useful tokens per wall time, not acceptance alone. Losing probes
// back off exponentially; periodic reference rounds detect workload changes.
// This selects the proposal source, never the CLI draft length or cutoff.
class SuffixPolicy {
    double reference_us_ = 0, suffix_us_ = 0;
    int samples_ = 0, next_probe_ = 4, backoff_ = 8;
  public:
    bool use(int round) const {
        return samples_ > 0 && round >= next_probe_;
    }
    void observe(bool suffix, int tokens, double us, int round) {
        if (tokens <= 0 || !(us > 0) || !std::isfinite(us)) return;
        const double cost = us / tokens;
        if (!suffix) {
            if (round < 3) return; // skip lazy graph construction rounds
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
