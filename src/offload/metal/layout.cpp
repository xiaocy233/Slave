#include "layout.hpp"
#include <cstdio>
#include <mach/mach.h>

namespace qwenedge::native {

size_t metal_host_reclaimable_bytes(size_t page) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const auto host = mach_host_self();
    const auto status = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) return SIZE_MAX;

    // Disjoint XNU physical page sets:
    // - free_count: immediately free physical pages
    // - external_page_count: clean/file-backed UBC & mmap pages (evictable without swap)
    // - purgeable_count: volatile anonymous pages (subset of internal_page_count)
    // - non_purgeable_anon / 2: conservative 2:1 WKdm RAM compressor credit on idle desktop anonymous pages
    const size_t clean_pages = size_t(vm.free_count) + size_t(vm.external_page_count) + size_t(vm.purgeable_count);
    const size_t non_purgeable_anon =
        vm.internal_page_count > vm.purgeable_count ? (size_t(vm.internal_page_count) - size_t(vm.purgeable_count)) : 0;
    const size_t raw_reclaimable = page * (clean_pages + non_purgeable_anon / 2);
    // Reserve 512 MiB on unified RAM for host PleRowCache (384 MiB) + kernel/stack headroom.
    constexpr size_t host_headroom = size_t{512} << 20;
    return raw_reclaimable > host_headroom ? (raw_reclaimable - host_headroom) : 0;
}

} // namespace qwenedge::native

namespace qwenedge::native::metal {

MetalSlotLayout slot_layout(const std::vector<ExpertMatrices> &weights, int cap, int pin_layers,
                           bool movable, bool staging, ggml_backend_buffer_type_t buft, size_t page) {
    const int n_layers = int(weights.size()), total = int(weights.front().front()->ne[2]);
    const bool use_pools = !movable && pin_layers >= 0 && cap > 0 && cap < total;
    MetalSlotLayout layout;
    auto &init_slots = layout.slots;
    init_slots.assign(n_layers, cap);
    std::fill_n(init_slots.begin(), std::max(pin_layers, 0), total);

    std::array<size_t, 2> banks{};
    size_t ordinal = 0;
    for (int i = 0; i < n_layers; ++i) {
        const int slots = init_slots[i];
        if (staging && slots < total) {
            auto &bank = banks[ordinal++ % banks.size()];
            // A pooled layer may lend up to 48 of its slots during decode.
            // Price that cold set too: a subsequent prefill must not lose its
            // staged path merely because the same pool has different owners.
            const int guaranteed = use_pools ? std::min(slots, std::max(64, slots - 48)) : slots;
            bank = std::max(bank, BankLayout(buft, weights[i], total - guaranteed).bytes);
        }
        if (!slots) continue;
        if (use_pools && slots < total) {
            continue;
        } else if (!movable && cap == total) {
            for (auto *w : weights[i]) {
                const size_t offset = reinterpret_cast<uintptr_t>(w->data) % page;
                layout.bytes.resident += aligned_bytes(offset + ggml_nbytes(w), page);
            }
        } else {
            layout.bytes.resident += aligned_bytes(BankLayout(buft, weights[i], slots, false).bytes, page);
        }
    }
    if (use_pools) {
        constexpr int max_pool_slots = 1024;
        // Group dynamic layers with identical matrix geometry, then stripe across model depth
        // so high-entropy early layers share ARC pools with low-entropy middle/deep layers.
        std::vector<std::vector<int>> buckets;
        for (int i = 0; i < n_layers; ++i) {
            if (init_slots[i] <= 0 || init_slots[i] >= total) continue;
            int found = -1;
            for (size_t b = 0; b < buckets.size(); ++b) {
                const int ref = buckets[b].front();
                if (init_slots[ref] == init_slots[i] &&
                    std::equal(weights[i].begin(), weights[i].end(), weights[ref].begin(),
                               [](auto *w, auto *prev) { return w->type == prev->type && w->nb[2] == prev->nb[2]; })) {
                    found = int(b);
                    break;
                }
            }
            if (found < 0) {
                buckets.emplace_back();
                found = int(buckets.size()) - 1;
            }
            buckets[found].push_back(i);
        }
        for (const auto &b : buckets) {
            const int s = init_slots[b.front()];
            const int max_by_slots = std::max(1, max_pool_slots / std::max(1, s));
            // Keep 4-layer pools when initial slots > 80 so expand_for_decode retains full 256-slot headroom
            // (1024 / 4 = 256); use 8-layer strided pools on tighter budgets where decode cap <= 128.
            const int target_group = s <= 112 ? 8 : 4;
            const int gsz = std::min(target_group, max_by_slots);
            const int npools = std::max(1, (int(b.size()) + gsz - 1) / gsz);
            const size_t base = layout.pools.size();
            layout.pools.resize(base + npools);
            for (size_t idx = 0; idx < b.size(); ++idx)
                layout.pools[base + (idx % npools)].push_back(b[idx]);
        }
    }
    for (const auto &group : layout.pools) {
        int slots = 0;
        for (int i : group) slots += init_slots[i];
        for (auto *w : weights[group.front()])
            layout.bytes.resident += aligned_bytes(size_t(slots) * w->nb[2], page);
    }
    for (auto bytes : banks) layout.bytes.staging += aligned_bytes(bytes, page);
    return layout;
}

size_t metal_available(ggml_backend_t gpu, size_t page) {
    size_t available = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpu), &available, &total);
    const size_t host_available = metal_host_reclaimable_bytes(page);
    if (host_available != SIZE_MAX) {
        ggml_log_callback log;
        void *user;
        ggml_log_get(&log, &user);
        if (log) {
            char line[224];
            std::snprintf(line, sizeof(line),
                          "Metal memory working_set=%zu device_available=%zu host_reclaimable=%zu (bytes)\n",
                          total, available, host_available);
            log(GGML_LOG_LEVEL_INFO, line, user);
        }
        available = std::min(available, host_available);
    }
    return available;
}

} // namespace qwenedge::native::metal
