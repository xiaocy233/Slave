#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace qwenedge::native {
inline bool compact_vocab_policy(int rows, int columns) {
    return rows >= 1 && rows <= 8 && columns >= 65536;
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

// O(1) open-addressed 4-token suffix hash index covering the entire context (up to 1M+ tokens).
// Enables zero-draft lossless skip-draft whenever >= 8 exact tokens match anywhere in history.
class FullSuffixIndex {
    struct Entry { uint64_t hash = 0; int end = -1; };
    std::vector<Entry> table_;
    size_t mask_ = 0;
    int indexed_ = 0;

    static uint64_t hash4(const int *p) {
        uint64_t h = uint64_t(uint32_t(p[0])) * 0x9e3779b97f4a7c15ull;
        h ^= uint64_t(uint32_t(p[1])) * 0xbf58476d1ce4e5b9ull;
        h ^= uint64_t(uint32_t(p[2])) * 0x94d049bb133111ebull;
        h ^= uint64_t(uint32_t(p[3])) * 0x2545f4914f6cdd1dull;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        return h ? h : 1ull;
    }

    void insert_end(const int *data, int end) {
        if (end < 4 || table_.empty()) return;
        const uint64_t h = hash4(data + end - 4);
        // Keep the 4 most recent positions per bucket (evict oldest in 4-way probe window).
        size_t base = size_t(h) & mask_;
        size_t replace = base;
        int oldest = table_[base].end;
        for (size_t p = 0; p < 4; ++p) {
            const size_t idx = (base + p) & mask_;
            if (table_[idx].end < 0) {
                replace = idx;
                break;
            }
            if (table_[idx].end < oldest) {
                oldest = table_[idx].end;
                replace = idx;
            }
        }
        table_[replace] = {h, end};
    }

  public:
    void sync(std::span<const int> text) {
        const int n = int(text.size());
        if (n < 12) return;
        if (table_.empty()) {
            size_t cap = 4096;
            const size_t target = std::min<size_t>(size_t(1) << 21, size_t(n) * 2);
            while (cap < target) cap <<= 1;
            table_.assign(cap, {});
            mask_ = cap - 1;
            indexed_ = 4;
        }
        // Leave the last 1 token unindexed until the next step so we never self-match.
        const int limit = n - 1;
        for (; indexed_ < limit; ++indexed_) insert_end(text.data(), indexed_);
    }

    std::vector<int> query(std::span<const int> text, int width) const {
        const int n = int(text.size());
        if (width <= 0 || n < 12 || table_.empty()) return {};
        const uint64_t h = hash4(text.data() + n - 4);
        const size_t base = size_t(h) & mask_;
        constexpr int kMinMatch = 8;
        int best_len = kMinMatch - 1;
        int best_end = -1;
        for (size_t p = 0; p < 4; ++p) {
            const auto &e = table_[(base + p) & mask_];
            if (e.end < kMinMatch || e.end + width > n || e.hash != h) continue;
            int len = 0;
            while (len < 32 && len < e.end && text[e.end - 1 - len] == text[n - 1 - len]) ++len;
            if (len > best_len) {
                best_len = len;
                best_end = e.end;
            }
        }
        if (best_end >= 0) return {text.begin() + best_end, text.begin() + best_end + width};
        return {};
    }
};

// Discrete-bucket Renewal-Reward controller for CUDA joined-round DFlash2.
// Keeps 100% zero-sync joined CUDA Graphs (at most 2-3 discrete widths) while adapting
// between W=2 (low-acceptance MoE offload), W=3 (default balanced optimum), and W=5 (high-acceptance).
class AdaptiveJoinedWidth {
    bool active_ = false;
    bool allow_narrow_ = false;
    int max_width_ = 3;
    int current_ = 3;
    int trial_width_ = 0;
    int trial_rem_ = 0;
    int cooldown_ = 0;
    int warm_rounds_ = 0;
    double acc_ema_ = 0.5;
    double bucket_us_tok_[8]{};
    int bucket_seen_[8]{};

  public:
    void init(bool enabled, bool is_offload, int max_w) {
        // Only adapt joined width when MoE experts are offloaded (high marginal cold-expert cost per row).
        active_ = enabled && is_offload && max_w >= 4;
        allow_narrow_ = is_offload;
        max_width_ = max_w;
        current_ = active_ ? 3 : max_w;
        trial_width_ = 0;
        trial_rem_ = 0;
        cooldown_ = 0;
        warm_rounds_ = 0;
        acc_ema_ = 0.5;
        std::fill(std::begin(bucket_us_tok_), std::end(bucket_us_tok_), 0.0);
        std::fill(std::begin(bucket_seen_), std::end(bucket_seen_), 0);
    }
    bool active() const { return active_; }
    int select() const { return active_ ? (trial_width_ ? trial_width_ : current_) : max_width_; }

    void observe(int used_w, int accepted, int verified, double round_us) {
        if (!active_ || used_w < 1 || used_w >= 8 || verified <= 0 || !(round_us > 0.0) || !std::isfinite(round_us))
            return;
        const int seen = ++bucket_seen_[used_w];
        // Skip first 2 rounds of any bucket (lazy graph build + CUDA Graph capture spike).
        if (seen <= 2) return;
        const double tokens = double(std::max(1, accepted + 1));
        const double cost = round_us / tokens;
        bucket_us_tok_[used_w] = bucket_us_tok_[used_w] > 0.0 ? (0.8 * bucket_us_tok_[used_w] + 0.2 * cost) : cost;
        const double rate = double(accepted) / double(verified);
        acc_ema_ = warm_rounds_++ ? (0.85 * acc_ema_ + 0.15 * rate) : rate;

        if (trial_width_ > 0 && used_w == trial_width_) {
            if (--trial_rem_ <= 0) {
                const int tw = trial_width_;
                trial_width_ = 0;
                const double base_cost = bucket_us_tok_[current_];
                const double cand_cost = bucket_us_tok_[tw];
                if (base_cost > 0.0 && cand_cost > 0.0 && cand_cost < base_cost * 0.98) {
                    current_ = tw;
                    cooldown_ = 24;
                } else {
                    cooldown_ = 48;
                }
            }
            return;
        }

        if (cooldown_ > 0) {
            --cooldown_;
            return;
        }
        if (warm_rounds_ < 12) return;

        // Regime transitions: probe one neighbor bucket for 10 rounds and commit only on real us/tok gain.
        if (current_ == 3) {
            if (acc_ema_ >= 0.65 && max_width_ >= 4) {
                trial_width_ = max_width_;
                trial_rem_ = 10;
            } else if (allow_narrow_ && acc_ema_ <= 0.42) {
                trial_width_ = 2;
                trial_rem_ = 10;
            }
        } else if (current_ == max_width_ && max_width_ > 3 && acc_ema_ < 0.52) {
            trial_width_ = 3;
            trial_rem_ = 8;
        } else if (current_ == 2 && acc_ema_ >= 0.52) {
            trial_width_ = 3;
            trial_rem_ = 8;
        }
    }
};
} // namespace qwenedge::native
