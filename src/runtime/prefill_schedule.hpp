#pragma once
#include <algorithm>

namespace qwenedge::native {

struct PrefillGroup {
    int rows;
    int step;
    bool absorb_tiny_tail() const {
        if (rows <= step || step < 2048) return false;
        const int n = 1 + (rows - 1) / step;
        const int rem = rows % step;
        return n > 1 && rem > 0 && rem <= 256 && ((rows + n - 2) / (n - 1)) <= step + 256;
    }
    int chunks() const {
        int n = 1 + (rows - 1) / step;
        if (absorb_tiny_tail()) --n;
        return n;
    }
    int last_chunk() const {
        if (absorb_tiny_tail()) return rows / chunks();
        return 1 + (rows - 1) % step;
    }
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
        if (!group_rows || remaining <= step) {
            if (!group_rows && minimum_tail > 0 && !dense_prefix && prompt > chunk_rows) {
                const int rem = prompt % chunk_rows;
                if (rem > 0 && rem < minimum_tail) {
                    if (pos == 0 && chunk_rows >= 8192 && remaining <= chunk_rows + 1024)
                        return {remaining, remaining};
                    const int chunks = (prompt + chunk_rows - 1) / chunk_rows;
                    const int balanced = (prompt + chunks - 1) / chunks;
                    if (balanced >= minimum_tail && balanced <= chunk_rows)
                        return {std::min(balanced, remaining), chunk_rows};
                }
            }
            return {std::min(step, remaining), step};
        }
        int chunks = pos == 0 && short_prefix ? 2 : std::max(4, group_rows / chunk_rows);
        // With a small physical chunk the feature buffer holds only one
        // chunk. End the group before its required suffix exceeds that space.
        if (draft_suffix > step)
            chunks = std::clamp(1 + (remaining - draft_suffix) / step, 1, chunks);
        int size = std::min({remaining, group_rows, chunks * step});
        if (head_remainder) {
            if (remaining > size && remaining <= size + 256 && step >= 2048) {
                PrefillGroup cand{remaining, step};
                if (cand.absorb_tiny_tail() && cand.chunks() <= chunks) size = remaining;
            }
            return {size, step};
        }
        const int tail = size % step;
        // Every chunk in a group must support staged expert loads.
        return {tail && tail < minimum_tail ? size - tail : size, step};
    }
};

} // namespace qwenedge::native
