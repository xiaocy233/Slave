#include "kernel_selection.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

namespace qwenedge::native {
namespace {
std::mutex choices_mutex;
std::map<KernelShape, KernelChoice> choices;
double median(std::array<double, 5> values) {
    std::sort(values.begin(), values.end());
    return values[2];
}
}
KernelChoice compare_kernel_samples(std::array<double, 5> reference, std::array<double, 5> candidate) {
    KernelChoice result;
    result.reference_us = median(reference);
    result.candidate_us = median(candidate);
    if (!std::isfinite(result.reference_us) || !std::isfinite(result.candidate_us) ||
        result.reference_us <= 0 || result.candidate_us <= 0) return result;
    int wins = 0;
    for (int i = 0; i < 5; ++i) {
        wins += candidate[i] < reference[i];
        reference[i] = std::abs(reference[i] - result.reference_us);
        candidate[i] = std::abs(candidate[i] - result.candidate_us);
    }
    // Require repeatable savings beyond timer/launch noise, not merely the best sample.
    result.uncertainty_us = std::max(0.25, 2.0 * (median(reference) + median(candidate)));
    result.measured = true;
    result.accelerated = wins >= 4 && result.reference_us - result.candidate_us > result.uncertainty_us;
    return result;
}
KernelChoice select_cuda_kernel(const KernelShape &shape, const std::function<KernelChoice()> &calibrate) {
    std::lock_guard lock(choices_mutex);
    if (auto it = choices.find(shape); it != choices.end()) return it->second;
    auto choice = calibrate();
    choices.emplace(shape, choice);
    return choice;
}
} // namespace qwenedge::native
