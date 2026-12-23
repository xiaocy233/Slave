#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#endif

namespace qwenedge::native {
class RegisteredWeights {
    struct Region { uintptr_t first, end; char *device; };
    struct ArenaSpan { char *host; char *device; size_t bytes; };
    std::vector<Region> regions;
    char *arena_base = nullptr;
    size_t arena_size = 0;
    std::vector<std::pair<void *, size_t>> arena_reg_chunks;
    std::unordered_map<const void *, ArenaSpan> arena_map;

    static size_t numa_node_free_bytes(int node) {
#ifdef __linux__
        std::string path = node >= 0
            ? ("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo")
            : "/proc/meminfo";
        std::ifstream f(path);
        std::string line;
        size_t free_kb = 0, avail_kb = 0;
        while (std::getline(f, line)) {
            if (line.find("MemFree:") != std::string::npos) {
                auto pos = line.find("MemFree:");
                free_kb = std::strtoull(line.c_str() + pos + 8, nullptr, 10);
            } else if (line.find("MemAvailable:") != std::string::npos) {
                auto pos = line.find("MemAvailable:");
                avail_kb = std::strtoull(line.c_str() + pos + 13, nullptr, 10);
            }
        }
        return std::max(free_kb, avail_kb) * 1024ull;
#else
        (void)node;
        return 0;
#endif
    }

  public:
    RegisteredWeights() = default;
    RegisteredWeights(const RegisteredWeights &) = delete;
    ~RegisteredWeights() {
        for (const auto &ch : arena_reg_chunks) cudaHostUnregister(ch.first);
#ifdef __linux__
        if (arena_base) munmap(arena_base, arena_size);
#endif
        for (const auto &r : regions) cudaHostUnregister(reinterpret_cast<void *>(r.first));
    }

    // Allocate a NUMA-local 2 MiB THP anonymous pinned arena for host-resident experts when the
    // GPU's local NUMA node has ample free RAM, eliminating cross-NUMA UPI traffic during PCIe H2D
    // and local-NUMA CPU expert evaluation. Falls back transparently to mmap ReadOnly pinning.
    bool pin_numa_arena(const std::vector<std::pair<const void *, size_t>> &tensors,
                        int gpu_numa_node, unsigned long interleave_nodemask = 0) {
#ifdef __linux__
        const bool multi_node = (interleave_nodemask && (interleave_nodemask & (interleave_nodemask - 1)) != 0);
        if (tensors.empty() || (!multi_node && (gpu_numa_node < 0 || gpu_numa_node >= 64))) return false;
        size_t total = 0;
        struct Item { const void *src; size_t bytes; size_t off; };
        std::vector<Item> items;
        items.reserve(tensors.size());
        constexpr size_t kAlign = 4096;
        constexpr size_t kChunk = size_t(2) << 30;
        for (const auto &[data, bytes] : tensors) {
            if (!data || !bytes) continue;
            total = (total + kAlign - 1) & ~(kAlign - 1);
            if (bytes <= kChunk && (total % kChunk) + bytes > kChunk) {
                total = ((total + kChunk - 1) / kChunk) * kChunk;
            }
            items.push_back({data, bytes, total});
            total += bytes;
        }
        total = (total + (2ull << 20) - 1) & ~((2ull << 20) - 1);
        if (total == 0) return false;
        const size_t free_b = numa_node_free_bytes(multi_node ? -1 : gpu_numa_node);
        if (free_b < total + (16ull << 30)) return false;

        void *mem = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED) return false;
#ifdef MADV_HUGEPAGE
        (void)madvise(mem, total, MADV_HUGEPAGE);
#endif
#ifdef __NR_mbind
        if (multi_node) {
            unsigned long mask = interleave_nodemask;
            // MPOL_INTERLEAVE (3): stripe 2 MiB THP pages across all NUMA sockets for 2x DDR5 bandwidth.
            (void)syscall(__NR_mbind, mem, total, 3, &mask, 64ul, 0u);
        } else {
            unsigned long mask = 1ul << gpu_numa_node;
            // MPOL_BIND (2): bind 2 MiB THP pages strictly to the GPU local NUMA node.
            (void)syscall(__NR_mbind, mem, total, 2, &mask, 64ul, 0u);
        }
#endif
        char *base = static_cast<char *>(mem);
        // Parallel fault + copy from GGUF page cache into local NUMA arena.
        {
            const size_t n_thr = std::min<size_t>(16, std::max<size_t>(1, items.size()));
            std::atomic<size_t> next{0};
            std::vector<std::thread> ts;
            ts.reserve(n_thr);
            for (size_t t = 0; t < n_thr; ++t) {
                ts.emplace_back([&]() {
                    for (;;) {
                        const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= items.size()) break;
                        std::memcpy(base + items[i].off, items[i].src, items[i].bytes);
                    }
                });
            }
            for (auto &th : ts) th.join();
        }
        // Register in 2 GiB chunks in parallel (matches cudaHostRegister limit and cuts startup latency).
        std::vector<std::pair<void *, size_t>> chunks;
        for (size_t off = 0; off < total; off += kChunk) {
            chunks.emplace_back(base + off, std::min(kChunk, total - off));
        }
        std::vector<char *> chunk_devs(chunks.size(), nullptr);
        std::atomic<bool> reg_ok{true};
        {
            int dev_id = 0;
            cudaGetDevice(&dev_id);
            const size_t n_thr = std::min<size_t>(6, chunks.size());
            std::atomic<size_t> next{0};
            std::vector<std::thread> ts;
            ts.reserve(n_thr);
            for (size_t t = 0; t < n_thr; ++t) {
                ts.emplace_back([&, dev_id]() {
                    cudaSetDevice(dev_id);
                    for (;;) {
                        const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= chunks.size()) break;
                        if (cudaHostRegister(chunks[i].first, chunks[i].second,
                                             cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
                            cudaGetLastError();
                            reg_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        char *alias = nullptr;
                        if (cudaHostGetDevicePointer(&alias, chunks[i].first, 0) != cudaSuccess) {
                            cudaGetLastError();
                            cudaHostUnregister(chunks[i].first);
                            reg_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        chunk_devs[i] = alias;
                    }
                });
            }
            for (auto &th : ts) th.join();
        }
        if (!reg_ok.load()) {
            for (size_t i = 0; i < chunks.size(); ++i)
                if (chunk_devs[i]) cudaHostUnregister(chunks[i].first);
            munmap(mem, total);
            return false;
        }
        arena_base = base;
        arena_size = total;
        arena_reg_chunks = std::move(chunks);
        arena_map.reserve(items.size() * 2);
        for (const auto &it : items) {
            const size_t ci = it.off / kChunk;
            const size_t in_c = it.off - ci * kChunk;
            // Only store alias if the tensor lies within a single registered chunk (always true for < 2 GiB tensors).
            char *dev_ptr = (in_c + it.bytes <= arena_reg_chunks[ci].second) ? (chunk_devs[ci] + in_c) : nullptr;
            arena_map[it.src] = {base + it.off, dev_ptr, it.bytes};
        }
        return true;
#else
        (void)tensors;
        (void)gpu_numa_node;
        return false;
#endif
    }

    void pin(const std::vector<std::pair<const void *, size_t>> &tensors,
             unsigned long interleave_nodemask = 0, int gpu_numa_node = -1) {
        if ((gpu_numa_node >= 0 || interleave_nodemask) &&
            pin_numa_arena(tensors, gpu_numa_node, interleave_nodemask)) {
            return;
        }
        int supported = 0, device = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&supported,cudaDevAttrHostRegisterReadOnlySupported,device) != cudaSuccess ||
            !supported) return;
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        const uintptr_t page = info.dwPageSize;
#else
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0) return;
        const uintptr_t page = uintptr_t(page_size);
#endif
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        for (const auto &[data,bytes] : tensors) {
            const auto at = reinterpret_cast<uintptr_t>(data);
            ranges.emplace_back(at/page*page,(at+bytes+page-1)/page*page);
        }
        std::sort(ranges.begin(),ranges.end());
        regions.reserve(ranges.size());
        for (size_t k=0; k<ranges.size();) {
            auto [first,end] = ranges[k++];
            constexpr uintptr_t kMaxPinSpan = uintptr_t(4) << 30;
            while (k<ranges.size() && ranges[k].first<=end &&
                   (std::max(end, ranges[k].second) - first) <= kMaxPinSpan) {
                end = std::max(end,ranges[k].second);
                ++k;
            }
            void *addr = reinterpret_cast<void *>(first);
#if defined(__linux__) && defined(__NR_mbind)
            if (interleave_nodemask && (interleave_nodemask & (interleave_nodemask - 1)) != 0) {
                unsigned long mask = interleave_nodemask;
                (void)syscall(__NR_mbind, addr, size_t(end - first), 3, &mask, 64ul, 2u);
            }
#else
            (void)interleave_nodemask;
#endif
            if (cudaHostRegister(addr,end-first,cudaHostRegisterMapped|cudaHostRegisterReadOnly) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            char *alias = nullptr;
            if (cudaHostGetDevicePointer(&alias,addr,0) != cudaSuccess) {
                cudaGetLastError();
                cudaHostUnregister(addr);
                continue;
            }
            regions.push_back({first,end,alias});
        }
    }
    const char *host_ptr(const void *data, size_t bytes) const {
        if (!arena_map.empty()) {
            auto it = arena_map.find(data);
            if (it != arena_map.end() && bytes <= it->second.bytes) return it->second.host;
        }
        return nullptr;
    }
    const char *alias(const void *data, size_t bytes) const {
        if (!arena_map.empty()) {
            auto it = arena_map.find(data);
            if (it != arena_map.end() && bytes <= it->second.bytes && it->second.device) return it->second.device;
        }
        const auto at = reinterpret_cast<uintptr_t>(data);
        for (const auto &region : regions)
            if (region.first<=at && at+bytes<=region.end) return region.device+(at-region.first);
        return nullptr;
    }
    size_t bytes() const {
        if (arena_size) return arena_size;
        size_t total = 0;
        for (const auto &region : regions) total += region.end-region.first;
        return total;
    }
};
} // namespace qwenedge::native
