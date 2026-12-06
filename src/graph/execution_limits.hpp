#pragma once
#include <algorithm>

namespace slave::native {
// Row capacities shared by allocations, prefill and speculative graph reuse.
inline constexpr int prefill_chunk = 128;
inline constexpr int warmup_rows = 32;
inline int kv_window(int capacity, int end) {
    end = std::min(end, capacity);
    int window = std::min(256, capacity);
    while (window < end)
        window = std::min(capacity, window * 2);
    return window;
}
} // namespace slave::native
