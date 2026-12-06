#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>

namespace slave::native {

// Single sequence, greedy target, linear draft chain. Width counts proposals
// after the anchor. One instance per stable model, device placement and context
// window bucket. A user-owned truncation callback takes precedence.
template <std::size_t MaxWidth> class Budget {
    static_assert(MaxWidth > 0);
    struct Times {
        std::array<double, 9> recent{};
        std::size_t seen = 0;
        std::size_t size = 0;
        std::size_t next = 0;

        void add(double ms, bool steady) {
            if (!std::isfinite(ms) || ms <= 0)
                return;
            // A first visit can compile/instantiate a graph. Do not let it
            // predict future cycles of the same shape.
            if (++seen == 1 || !steady)
                return;
            recent[next] = ms;
            next = (next + 1) % recent.size();
            size = std::min(size + 1, recent.size());
        }
        std::optional<double> median() const {
            if (size < 3)
                return {};
            auto values = recent;
            std::sort(values.begin(), values.begin() + size);
            return (values[(size - 1) / 2] + values[size / 2]) / 2;
        }
    };
    struct Calibration {
        double bias = 0;
        double precision = 12;
        double predict(double p) const {
            const double odds_ratio = std::exp(bias);
            return p * odds_ratio / (1 - p + p * odds_ratio);
        }
        void add(double raw, bool hit) {
            const double p = predict(raw);
            precision = 12 + 0.99 * (precision - 12) + p * (1 - p);
            bias = std::clamp(0.99 * bias + (double(hit) - p) / precision, -2.0, 2.0);
        }
    };
    std::array<Times, MaxWidth + 1> times_{};
    std::array<Calibration, MaxWidth> calibration_{};
    static bool valid(float p) { return std::isfinite(p) && p >= 0 && p <= 1; }

  public:
    // A complete steady cycle runs proposals, verification and state handling.
    // cycle_ms should measure the complete round. skip graph-capture and
    // allocation outliers using stable=false when observable.
    void observe(std::span<const float> probabilities, std::size_t verified, std::size_t accepted,
                 double cycle_ms, bool stable = true) {
        if (verified > MaxWidth || verified > probabilities.size() || accepted > verified)
            return;
        times_[verified].add(cycle_ms, stable);
        // After the first rejection, or beyond the verified width, no label
        // exists. An entirely accepted truncated block supplies only positives.
        for (std::size_t i = 0; i < verified && i <= accepted; ++i)
            if (valid(probabilities[i]))
                calibration_[i].add(probabilities[i], i < accepted);
    }
    // Fall back to the existing policy while online timing data is sparse.
    // No synthetic exploration rounds. Missing widths are interpolated only
    // between measured endpoints; an extrapolated saving cannot select a width.
    std::size_t choose(std::span<const float> p, std::size_t fallback) const {
        const auto limit = std::min(p.size(), MaxWidth);
        fallback = std::min(fallback, limit);
        if (!limit || !std::all_of(p.begin(), p.begin() + limit, valid))
            return fallback;
        std::array<double, MaxWidth + 1> cost{};
        auto zero = times_[0].median();
        if (!zero || !times_[limit].median())
            return fallback;
        cost[0] = *zero;
        std::size_t left = 0;
        for (std::size_t right = 1; right <= limit; ++right) {
            auto m = times_[right].median();
            if (!m)
                continue;
            const double last = std::max(cost[left], *m);
            for (auto j = left + 1; j <= right; ++j)
                cost[j] = cost[left] + (last - cost[left]) * double(j - left) / double(right - left);
            left = right;
        }
        double expected = 1, survival = 1;
        std::array<double, MaxWidth + 1> rate{};
        rate[0] = 1 / cost[0];
        std::size_t best = 0;
        for (std::size_t i = 0; i < limit; ++i) {
            survival *= calibration_[i].predict(p[i]);
            expected += survival;
            rate[i + 1] = expected / cost[i + 1];
            if (rate[i + 1] > rate[best])
                best = i + 1;
        }
        // Keep the caller's established choice when timing noise could
        // determine the winner.
        return rate[best] > 1.03 * rate[fallback] ? best : fallback;
    }
};

// Embedded MTP always proposes from the full head. Select between two adjacent
// graph widths using the cost of a verification round and the probability of
// reaching each position in the draft. Only visited positions have labels.
class MtpDepthBudget {
    struct Width {
        int visits = 0;
        double ms = 0;
    };
    std::array<Width,5> width_{};
    std::array<double,4> hits_{3,3,3,3}, trials_{4,4,4,4};
    int steps_ = 0;
public:
    void observe(int depth, int accepted, double ms) {
        if (depth < 1 || depth > 4 || accepted < 0 || accepted > depth || !std::isfinite(ms) || ms <= 0) return;
        auto &w = width_[depth];
        ++steps_;
        if (++w.visits > 1) {
            const double bounded = w.ms ? std::clamp(ms,0.6*w.ms,1.6*w.ms) : ms;
            w.ms = w.ms ? 0.8*w.ms + 0.2*bounded : bounded;
        }
        for (int j = 0; j < depth && j <= accepted; ++j) {
            hits_[j] = .9*hits_[j] + int(j < accepted);
            trials_[j] = .9*trials_[j] + 1;
        }
    }
    int select(int max_depth, int previous) const {
        const int lower = max_depth-1;
        if (width_[max_depth].visits < 3) return max_depth;
        if (width_[lower].visits < 3) return lower;
        if (steps_ % 32 == 0) return previous == lower ? max_depth : lower;
        double expected = 1, survival = 1;
        for (int j = 0; j < lower; ++j) {
            survival *= hits_[j]/trials_[j];
            expected += survival;
        }
        const double shallow = expected/width_[lower].ms;
        const double deep = (expected+survival*hits_[lower]/trials_[lower])/width_[max_depth].ms;
        if (deep > shallow*1.025) return max_depth;
        if (shallow > deep*1.025) return lower;
        return previous;
    }
};
} // namespace slave::native
