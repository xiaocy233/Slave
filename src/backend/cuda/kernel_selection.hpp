#pragma once
#include <array>
#include <compare>
#include <functional>

namespace qwenedge::native {
enum class KernelFamily { IndexedHead, ExpertGate };
// Device identity only keys measured results; it never supplies a preferred kernel.
struct KernelShape {
    int device = 0;
    KernelFamily family = KernelFamily::IndexedHead;
    int rows = 0, columns = 0, layout = 0, variant = 0;
    auto operator<=>(const KernelShape &) const = default;
};
struct KernelChoice {
    bool accelerated = false, measured = false;
    double reference_us = 0, candidate_us = 0, uncertainty_us = 0;
};
KernelChoice select_cuda_kernel(const KernelShape &, const std::function<KernelChoice()> &calibrate);
KernelChoice compare_kernel_samples(std::array<double, 5> reference, std::array<double, 5> candidate);
} // namespace qwenedge::native
