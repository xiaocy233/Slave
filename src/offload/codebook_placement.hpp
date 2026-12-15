#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>

namespace qwenedge::native {
// A cold-start traffic estimate, not a device-model allowlist. Both candidate
// plans use the same PCIe link. Common expert traffic cancels in the comparison.
struct CodebookPlacement {
    size_t bytes = 0;
    double host_read_bytes = 0;
    int verify_rows = 1;
    bool device = false;

    void choose(int host_capacity, int device_capacity, int experts, int top, size_t dynamic_slot_bytes) {
        double extra_expert_bytes = 0;
        if (device_capacity < 0) { device = false; return; }
        if (experts > 0 && host_capacity > device_capacity) {
            // Expected distinct experts under an uninformative routing prior.
            // Count each expert once even when several verification rows use it.
            const double selected = double(std::clamp(top, 0, experts)) / experts;
            const double touched_fraction = 1.0 - std::pow(1.0 - selected, std::max(1, verify_rows));
            extra_expert_bytes = double(dynamic_slot_bytes) * (host_capacity - device_capacity) * touched_fraction;
        }
        // A tie keeps host placement and its extra cache capacity. GPU placement
        // wins only if saved selector traffic exceeds displaced-expert traffic.
        device = host_capacity < 0 || host_read_bytes > extra_expert_bytes;
    }
};

inline double selector_codebook_traffic(int rows, int candidates, size_t row_bytes) {
    if (rows <= 0 || candidates <= 0) return 0;
    const double predecessors = 1.0 + double(rows - 1) * candidates;
    // Each block shares a predecessor and reads every possible successor.
    return row_bytes * predecessors * (1.0 + candidates);
}
} // namespace qwenedge::native
