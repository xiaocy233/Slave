#pragma once
#include <algorithm>
#include <cstdint>

namespace qwenedge::native {

// CPU counterpart of sm_expert_compact_jobs for the second stage only.
// Inputs are the coordinator's unique (slot, group-of-four) records, in
// first token order. A slot in both groups is always seen in group 0 first.
// The GPU still waits for SM_EXPERT_DONE before reading the descriptors.
struct MetalMissGrid {
    static constexpr int flag = 64;
    static constexpr int grids = 7;
    static constexpr int words(int rows) { return 4 * (8 * rows + grids); }

    static void pack(int *dst, int rows, int hidden, int inner, int count,
                     const int *slots, const uint32_t *masks) {
        const int capacity = rows * 8;
        int n = 0, columns = 0;
        struct Job {
            int slot;
            uint32_t lo, hi;
            bool small() const {
                const auto active = [](uint32_t v) {
                    // Each lane is 0..7 or 0xff. A live lane clears bit 7.
                    return __builtin_popcount(~v & 0x80808080u);
                };
                return active(lo) + active(hi) <= 2;
            }
        };
        Job jobs[64];
        for (int i = 0; i < count; ++i) {
            if (rows <= 4) {
                jobs[n++] = {slots[i], masks[i], UINT32_MAX};
                continue;
            }
            const int slot = slots[i] / 2;
            if ((slots[i] & 1) == 0) {
                jobs[n++] = {slot, masks[i], UINT32_MAX};
                continue;
            }
            int j = 0;
            while (j < n && jobs[j].slot != slot) ++j;
            if (j == n) jobs[n++] = {slot, UINT32_MAX, masks[i]};
            else jobs[j].hi = masks[i];
        }
        auto emit = [&](int i, int x, int y, int z, int w) {
            dst[4*i] = x;
            dst[4*i+1] = y;
            dst[4*i+2] = z;
            dst[4*i+3] = w;
        };
        for (int i = 0; i < n; ++i) columns += jobs[i].small();
        int col = 0, tile = columns;
        for (int i = 0; i < n; ++i) {
            const auto &job = jobs[i];
            emit(job.small() ? col++ : tile++, job.slot, int(job.lo), int(job.hi), 0);
        }
        std::fill(dst + 4*n, dst + 4*capacity, -1);
        const int gate = (inner + 31) / 32, down = (hidden + 63) / 64;
        emit(capacity,     gate, n, 1, 0);
        emit(capacity + 1, down, n, 1, 0);
        emit(capacity + 2, (inner + 255) / 256, n, 1, 0);
        emit(capacity + 3, gate, columns, 1, 0);
        emit(capacity + 4, down, columns, 1, 0);
        emit(capacity + 5, gate, n - columns, 1, columns);
        emit(capacity + 6, down, n - columns, 1, columns);
    }
};

} // namespace qwenedge::native
