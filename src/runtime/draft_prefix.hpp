#pragma once
#include <cstddef>
#include <span>

namespace qwenedge::native {
inline size_t draft_prefix(std::span<const float> probabilities, double threshold) {
    if (threshold <= 0) return probabilities.size();
    double chain = 1.0;
    size_t kept = 0;
    for (float probability : probabilities) {
        chain *= double(probability);
        if (!(chain >= threshold)) break;
        ++kept;
    }
    return kept;
}
} // namespace qwenedge::native
