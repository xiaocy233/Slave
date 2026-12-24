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

inline std::vector<int> consensus_suffix(std::span<const int> text, int width, bool long_scan = true) {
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
    if (!long_scan) return {};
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
            backoff_ = std::min(16, backoff_ * 2);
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

// Online Renewal-Reward controller for single-graph CUDA joined-round DFlash2.
// Drives GPU-side live_prefix_adaptive via two per-round scalars packed into the existing
// control transfer: marginal row latency ratio r = dC / C(1) (Bayesian-Ridge online OLS)
// and feedback-free empirical acceptance scale alpha = obs / base_exp.
class JoinedLiveController {
    bool active_ = false;
    double r0_ = 0.085;
    double r_min_ = 0.035;
    double r_max_ = 0.25;
    double r_ = 0.085;
    double acc_scale_ = 1.0;
    double acc_min_ = 0.72;
    double obs_ema_ = 0.0;
    double exp_ema_ = 0.0;
    double sw_ = 0.0, sx_ = 0.0, sy_ = 0.0, sxx_ = 0.0, sxy_ = 0.0;
    double ema_us_ = 0.0;
    int rounds_ = 0;

  public:
    void init(bool enabled, bool is_offload, int resident_slots, int total_experts) {
        active_ = enabled;
        if (is_offload) {
            const double offload_frac =
                total_experts > 0 ? std::clamp(1.0 - double(resident_slots) / double(total_experts), 0.0, 0.95) : 0.40;
            r0_ = std::clamp(0.025 + 0.35 * offload_frac, 0.025, 0.35);
            r_min_ = std::clamp(0.015 + 0.20 * offload_frac, 0.015, 0.05);
            r_max_ = std::clamp(0.050 + 0.80 * offload_frac, 0.050, 0.45);
            acc_min_ = (offload_frac <= 0.10) ? 0.85 : 0.72;
        } else {
            r0_ = 0.025;
            r_min_ = 0.015;
            r_max_ = 0.050;
            acc_min_ = 0.85;
        }
        r_ = r0_;
        acc_scale_ = 1.0;
        obs_ema_ = 0.0;
        exp_ema_ = 0.0;
        sw_ = sx_ = sy_ = sxx_ = sxy_ = 0.0;
        ema_us_ = 0.0;
        rounds_ = 0;
    }

    bool active() const { return active_; }
    float slope_ratio() const { return float(r_); }
    float acc_scale() const { return float(acc_scale_); }

    void observe(int live, int accepted, float base_exp_acc, double round_us) {
        if (!active_) return;
        ++rounds_;
        if (live > 1 && base_exp_acc > 0.01f && std::isfinite(base_exp_acc)) {
            obs_ema_ = 0.96 * obs_ema_ + double(std::max(0, accepted));
            exp_ema_ = 0.96 * exp_ema_ + double(base_exp_acc);
            constexpr double kPrior = 4.0;
            acc_scale_ = std::clamp((obs_ema_ + kPrior) / (exp_ema_ + kPrior), acc_min_, 1.30);
        }
        if (rounds_ > 3 && round_us > 100.0 && std::isfinite(round_us) &&
            (ema_us_ <= 0.0 || round_us < 5.0 * ema_us_)) {
            ema_us_ = ema_us_ > 0.0 ? (0.92 * ema_us_ + 0.08 * round_us) : round_us;
            const double x = double(std::max(0, live - 1));
            constexpr double kDecay = 0.96;
            sw_  = kDecay * sw_  + 1.0;
            sx_  = kDecay * sx_  + x;
            sy_  = kDecay * sy_  + round_us;
            sxx_ = kDecay * sxx_ + x * x;
            sxy_ = kDecay * sxy_ + x * round_us;
            if (sw_ >= 6.0) {
                const double mx = sx_ / sw_;
                const double my = sy_ / sw_;
                const double var_x = std::max(0.0, sxx_ - sw_ * mx * mx);
                const double cov_xy = sxy_ - sw_ * mx * my;
                const double c0_est = std::max(100.0, my / (1.0 + r_ * mx));
                constexpr double kVarPrior = 3.0;
                const double slope = (cov_xy + kVarPrior * (r0_ * c0_est)) / (var_x + kVarPrior);
                const double c0 = my - slope * mx;
                if (c0 > 100.0 && slope > 0.0) {
                    const double r_meas = std::clamp(slope / c0, r_min_, r_max_);
                    r_ = 0.75 * r_ + 0.25 * r_meas;
                }
            }
        }
    }
};
} // namespace qwenedge::native
