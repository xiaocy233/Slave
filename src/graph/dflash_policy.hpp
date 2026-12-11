#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace slave::native {
// Splash's Qwen draft subset: English/code/Chinese and special tokens.
// Out-of-subset context restores the full draft head. Target scoring is unchanged.
struct DFlashVocabulary {
    static constexpr int vocabulary = 248320;
    static constexpr int leading = 148288;
    static constexpr int trailing = 248000;
    static constexpr int columns = leading + vocabulary - trailing;
    static constexpr int window = 64;
    static constexpr bool contains(int token) {
        return token >= 0 && token < vocabulary && (token < leading || token >= trailing);
    }
    static bool use_subset(std::span<const int> committed) {
        auto recent = committed.last(std::min<std::size_t>(committed.size(), window));
        return !recent.empty() && std::all_of(recent.begin(), recent.end(), contains);
    }
};

// Select a four- or eight-row linear verification block using measured cycle
// costs and calibrated conditional acceptance. This is not tree verification:
// it avoids paying for a long chain whose tail is unlikely to be reached.
class DFlashChainBudget {
    struct Cost {
        std::array<double, 9> recent{};
        unsigned seen = 0, count = 0, next = 0;
        void add(double ms) {
            if (!(ms > 0) || !std::isfinite(ms)) return;
            if (++seen == 1) return; // First shape can compile or allocate.
            recent[next] = ms;
            next = (next + 1) % recent.size();
            count = std::min<unsigned>(count + 1, recent.size());
        }
        double median() const {
            auto sorted = recent;
            std::sort(sorted.begin(), sorted.begin() + count);
            return count ? sorted[count / 2] : 0;
        }
    };
    struct Calibration {
        double bias = 0, precision = 12;
        double predict(float raw) const {
            const double p = std::clamp(double(raw), .0001, .9999);
            const double ratio = std::exp(bias);
            return p * ratio / (1 - p + p * ratio);
        }
        void observe(float raw, bool accepted) {
            const double p = predict(raw);
            precision = 12 + .99 * (precision - 12) + p * (1 - p);
            bias = std::clamp(.99 * bias + (double(accepted) - p) / precision, -2., 2.);
        }
    };
    std::array<Cost, 2> costs_{};
    std::array<Calibration, 7> calibration_{};
    static bool valid(float p) { return std::isfinite(p) && p >= 0 && p <= 1; }
  public:
    int choose(std::span<const float> probabilities, int available) const {
        available = std::max(0, std::min({available, int(probabilities.size()), 7}));
        if (available <= 3) return available;
        if (!std::all_of(probabilities.begin(), probabilities.begin() + available, valid)) return 3;
        // Exercise both real shapes early, using generated output, not separate
        // calibration work. Session warmup supplies these observations too.
        if (costs_[0].count < 3 || costs_[1].count < 3)
            return costs_[0].seen <= costs_[1].seen ? 3 : available;
        double expected = 1, survival = 1, short_expected = 1;
        for (int i = 0; i < available; ++i) {
            survival *= calibration_[i].predict(probabilities[i]);
            expected += survival;
            if (i == 2) short_expected = expected;
        }
        return expected / costs_[1].median() > 1.03 * short_expected / costs_[0].median() ? available : 3;
    }
    void observe(std::span<const float> probabilities, int verified, int accepted, int physical, double ms) {
        if (verified < 0 || accepted < 0 || accepted > verified || verified > int(probabilities.size())) return;
        if (physical == 4 || physical == 8) costs_[physical == 8].add(ms);
        // A rejection tests one edge; the unvisited suffix has no label.
        for (int i = 0; i < std::min(verified, 7) && i <= accepted; ++i)
            if (valid(probabilities[i])) calibration_[i].observe(probabilities[i], i < accepted);
    }
};
}
