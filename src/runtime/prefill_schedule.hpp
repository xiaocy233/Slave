#pragma once
#include <algorithm>

namespace qwenedge::native {

struct PrefillGroup {
    int rows;
    int step;
    int chunks() const { return 1 + (rows - 1) / step; }
    int last_chunk() const { return 1 + (rows - 1) % step; }
};

// Stateless so the prefetcher and the actual dispatch see the same boundaries.
// A zero group capacity selects one physical chunk per graph.
struct PrefillSchedule {
    int prompt, chunk_rows, group_rows, minimum_tail;
    bool dense_prefix, short_prefix;
    int draft_suffix = 0;
    bool head_remainder = false;

    PrefillGroup at(int pos) const {
        const int step = pos == 0 && dense_prefix ? std::min(chunk_rows, 2048) : chunk_rows;
        const int remaining = prompt - pos;
        if (!group_rows || remaining <= step) return {std::min(step, remaining), step};
        int chunks = pos == 0 && short_prefix ? 2 : std::max(4, group_rows / chunk_rows);
        // With a small physical chunk the feature buffer holds only one
        // chunk. End the group before its required suffix exceeds that space.
        if (draft_suffix > step)
            chunks = std::clamp(1 + (remaining - draft_suffix) / step, 1, chunks);
        const int size = std::min({remaining, group_rows, chunks * step});
        if (head_remainder) return {size, step};
        const int tail = size % step;
        // Every chunk in a group must support staged expert loads.
        return {tail && tail < minimum_tail ? size - tail : size, step};
    }
};

} // namespace qwenedge::native
