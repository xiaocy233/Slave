#pragma once
#include <atomic>

namespace qwenedge::native {

// Lock-free urgent NVMe I/O counter shared between MetalExperts (demand MoE loads)
// and QsaSsdStore (demand KV reads + GDN-window async KV prefetch) so background
// speculative prefetch never contends with urgent synchronous or KV SSD reads.
inline std::atomic<int> &nvme_urgent_active() noexcept {
    static std::atomic<int> counter{0};
    return counter;
}

struct NvmeUrgentGuard {
    bool active = true;
    NvmeUrgentGuard() noexcept {
        nvme_urgent_active().fetch_add(1, std::memory_order_acq_rel);
    }
    explicit NvmeUrgentGuard(bool enable) noexcept : active(enable) {
        if (active) nvme_urgent_active().fetch_add(1, std::memory_order_acq_rel);
    }
    ~NvmeUrgentGuard() {
        if (active) nvme_urgent_active().fetch_sub(1, std::memory_order_release);
    }
    NvmeUrgentGuard(const NvmeUrgentGuard &) = delete;
    NvmeUrgentGuard &operator=(const NvmeUrgentGuard &) = delete;
};

} // namespace qwenedge::native
