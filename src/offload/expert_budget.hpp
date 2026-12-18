#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

namespace qwenedge::native {
class Experts;

// Both readings use the same device API. The override is a startup allowance,
// independent of the physical capacity used to select backend capabilities.
struct ExpertBudget {
    size_t initial_free = 0, physical = 0, limit = 0;
    bool user_specified = false;
    static ExpertBudget from_device(size_t free, size_t total, std::optional<size_t> requested) {
        if (!total) throw std::runtime_error("Could not query device memory for expert placement");
#ifdef QWENEDGE_HAS_METAL
        // Single unified Metal safety reserve (command buffers, driver metadata, allocator slack).
        // Avoid stacked deductions across downstream modules when the user passes an explicit cap.
        const size_t reserve = requested.has_value() ? (size_t{192} << 20) : (size_t{256} << 20);
#elif defined(QWENEDGE_HAS_CUDA)
        const size_t reserve = requested.has_value() ? (size_t{256} << 20) : (size_t{512} << 20);
#else
        constexpr size_t reserve = size_t{200} << 20;
#endif
        const size_t available = requested.value_or(free);
        return {free, total, available - std::min(available, reserve), requested.has_value()};
    }
    size_t committed(size_t free_now) const {
        return initial_free - std::min(initial_free, free_now);
    }
};

struct ExpertWorkspace {
    size_t prefill = 0, decode = 0, context_growth = 0;
    size_t weights = 0, state = 0, unallocated_state = 0;
    size_t committed = 0, mtp_released = 0, short_prefill = 0, decode_saving = 0;
};
using MeasureExpertGraphs = std::function<ExpertWorkspace(Experts &)>;
struct ExpertAllocation { size_t resident = 0, staging = 0; };
struct ExpertPeaks {
    size_t prefill, decode, growth;
    size_t maximum() const { return std::max({prefill, decode, growth}); }
};
inline size_t add_bytes(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("Device memory budget exceeds address space");
    return a + b;
}
inline ExpertPeaks expert_peaks(const ExpertWorkspace &w, ExpertAllocation a) {
    const size_t shared = add_bytes(w.unallocated_state, a.resident);
    const size_t base = add_bytes(w.committed, shared);
    const size_t decode_base = base - std::min(w.decode_saving, w.committed);
    const size_t long_base = base - std::min(w.mtp_released, w.committed);
    // Short appends keep the draft cache and may reuse existing decode plans.
    const size_t long_prefill = add_bytes(add_bytes(long_base, w.prefill), a.staging);
    const size_t short_prefill = add_bytes(base, w.short_prefill);
    return {std::max(long_prefill, short_prefill), add_bytes(decode_base, w.decode),
            w.context_growth ? add_bytes(decode_base, w.context_growth) : 0};
}
inline bool expert_allocation_fits(size_t limit, const ExpertWorkspace &w, ExpertAllocation a) {
    return expert_peaks(w, a).maximum() <= limit;
}
template<class Cost>
int largest_expert_capacity(int maximum, size_t limit, const ExpertWorkspace &w, Cost cost) {
    // Different slot layouts can change or eliminate a staging bank.
    for (int slots = maximum; slots >= 0; --slots)
        if (expert_allocation_fits(limit, w, cost(slots))) return slots;
    return -1;
}
inline void log_expert_budget(const char *backend, int slots, size_t limit, ExpertAllocation a,
                              const ExpertWorkspace &w) {
    const auto p = expert_peaks(w, a);
    std::fprintf(stderr, "%s auto slots=%d budget=%zu committed=%zu weights=%zu state=%zu resident=%zu staging=%zu "
                 "mtp_released=%zu prefill_graph=%zu short_prefill_graph=%zu decode_graph=%zu "
                 "prefill_peak=%zu decode_peak=%zu growth_peak=%zu (bytes)\n",
                 backend, slots, limit, w.committed, w.weights, w.state, a.resident, a.staging, w.mtp_released,
                 w.prefill, w.short_prefill, w.decode, p.prefill, p.decode, p.growth);
}
} // namespace qwenedge::native
