#pragma once
#include <algorithm>

namespace qwenedge::native {
// Row capacities shared by allocations, prefill and speculative graph reuse.
inline constexpr int prefill_chunk = 128;
inline constexpr int warmup_rows = 32;
inline constexpr int dflash2_window = 2048;
// Target features are stored as a suffix of the current physical chunk.
// The draft still sees its original absolute positions.
inline constexpr int feature_row_start(int rows, int capacity) {
    return std::max(0, rows - capacity);
}
inline int kv_window(int capacity, int end) {
    end = std::min(end, capacity);
    int window = std::min(256, capacity);
    while (window < end)
        window = std::min(capacity, window * 2);
    return window;
}
} // namespace qwenedge::native
