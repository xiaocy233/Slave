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
#include <sched.h>
#include <sys/mman.h>
#endif
#endif

namespace qwenedge::native {

// Pure anonymous DMA-pinned host weight storage using cudaHostAlloc + cudaFreeHost.
// NEVER calls cudaHostRegister on file-backed mmap pages (which triggers NVIDIA's
// os_unlock_user_pages -> set_page_dirty_lock -> ext4_set_page_dirty kernel bug on Linux).
class RegisteredWeights {
    struct Span {
        uintptr_t src_begin;
        uintptr_t src_end;
        char *host;
        char *device;
        size_t bytes;
    };
    std::vector<std::pair<void *, size_t>> host_chunks;
    std::vector<Span> spans;
    std::unordered_map<const void *, size_t> exact_index;
    size_t total_pinned_bytes = 0;

    static size_t host_available_bytes(int node) {
#ifdef __linux__
        std::string path = node >= 0
            ? ("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo")
            : "/proc/meminfo";
        std::ifstream f(path);
        if (!f.is_open() && node >= 0) f.open("/proc/meminfo");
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
        if (avail_kb == 0 && free_kb == 0 && node >= 0) return host_available_bytes(-1);
        return std::max(free_kb, avail_kb) * 1024ull;
#else
        (void)node;
        return 0;
#endif
    }

    static void release_source_page_cache(const void *src, size_t bytes) {
#ifdef __linux__
        const long ps = sysconf(_SC_PAGESIZE);
        if (ps <= 0 || !src || bytes < size_t(ps) * 2) return;
        const uintptr_t p = uintptr_t(ps);
        const uintptr_t a = (reinterpret_cast<uintptr_t>(src) + p - 1) & ~(p - 1);
        const uintptr_t b = (reinterpret_cast<uintptr_t>(src) + bytes) & ~(p - 1);
        if (b > a) (void)madvise(reinterpret_cast<void *>(a), size_t(b - a), MADV_DONTNEED);
#else
        (void)src;
        (void)bytes;
#endif
    }

  public:
    RegisteredWeights() = default;
    RegisteredWeights(const RegisteredWeights &) = delete;
    RegisteredWeights &operator=(const RegisteredWeights &) = delete;
    ~RegisteredWeights() {
        for (const auto &ch : host_chunks) {
            if (ch.first) cudaFreeHost(ch.first);
        }
    }

    void pin(const std::vector<std::pair<const void *, size_t>> &tensors,
             unsigned long interleave_nodemask = 0, int gpu_numa_node = -1) {
        (void)interleave_nodemask;
        if (tensors.empty() || !host_chunks.empty()) return;

        int dev_id = 0;
        int can_map = 0;
        if (cudaGetDevice(&dev_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev_id) != cudaSuccess ||
            !can_map) {
            cudaGetLastError();
            return;
        }

        constexpr size_t kAlign = 256;
        constexpr size_t kChunkMax = size_t(2) << 30; // 2 GiB per cudaHostAlloc chunk
        struct PendingItem {
            const void *src;
            size_t bytes;
            size_t chunk_idx;
            size_t chunk_off;
        };
        std::vector<PendingItem> items;
        items.reserve(tensors.size());
        std::vector<size_t> chunk_sizes;

        size_t cur_off = 0;
        for (const auto &[data, bytes] : tensors) {
            if (!data || !bytes) continue;
            const size_t aligned_off = (cur_off + kAlign - 1) & ~(kAlign - 1);
            if (!chunk_sizes.empty() && bytes <= kChunkMax && aligned_off + bytes <= kChunkMax) {
                items.push_back({data, bytes, chunk_sizes.size() - 1, aligned_off});
                cur_off = aligned_off + bytes;
                chunk_sizes.back() = (cur_off + kAlign - 1) & ~(kAlign - 1);
            } else {
                const size_t c_size = (bytes + kAlign - 1) & ~(kAlign - 1);
                chunk_sizes.push_back(c_size);
                items.push_back({data, bytes, chunk_sizes.size() - 1, 0});
                cur_off = bytes;
            }
        }
        if (items.empty()) return;

        size_t total = 0;
        for (size_t cs : chunk_sizes) total += cs;
#ifdef __linux__
        // Require at least 16 GiB safety headroom in host RAM before pinning into DRAM.
        const size_t avail = host_available_bytes(-1);
        if (avail < total + (16ull << 30)) return;
        (void)gpu_numa_node;
#else
        (void)gpu_numa_node;
#endif

        std::vector<std::pair<void *, size_t>> allocs(chunk_sizes.size(), {nullptr, 0});
        std::vector<char *> dev_ptrs(chunk_sizes.size(), nullptr);
        for (size_t ci = 0; ci < chunk_sizes.size(); ++ci) {
            void *h_ptr = nullptr;
            if (cudaHostAlloc(&h_ptr, chunk_sizes[ci], cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || !h_ptr) {
                cudaGetLastError();
                for (auto &a : allocs) if (a.first) cudaFreeHost(a.first);
                return;
            }
            char *d_ptr = nullptr;
            if (cudaHostGetDevicePointer(&d_ptr, h_ptr, 0) != cudaSuccess || !d_ptr) {
                cudaGetLastError();
                cudaFreeHost(h_ptr);
                for (auto &a : allocs) if (a.first) cudaFreeHost(a.first);
                return;
            }
            allocs[ci] = {h_ptr, chunk_sizes[ci]};
            dev_ptrs[ci] = d_ptr;
        }

        // Parallel copy from GGUF mmap into anonymous cudaHostAlloc buffers, then drop clean file cache.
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
                        const auto &it = items[i];
                        char *dst = static_cast<char *>(allocs[it.chunk_idx].first) + it.chunk_off;
                        std::memcpy(dst, it.src, it.bytes);
                    }
                });
            }
            for (auto &th : ts) th.join();
        }

        host_chunks = std::move(allocs);
        total_pinned_bytes = total;
        spans.reserve(items.size());
        exact_index.reserve(items.size() * 2);
        for (const auto &it : items) {
            char *h_base = static_cast<char *>(host_chunks[it.chunk_idx].first) + it.chunk_off;
            char *d_base = dev_ptrs[it.chunk_idx] + it.chunk_off;
            const uintptr_t sb = reinterpret_cast<uintptr_t>(it.src);
            const size_t idx = spans.size();
            spans.push_back({sb, sb + it.bytes, h_base, d_base, it.bytes});
            exact_index.emplace(it.src, idx);
        }
    }

    const char *host_ptr(const void *data, size_t bytes) const {
        auto it = exact_index.find(data);
        if (it != exact_index.end() && bytes <= spans[it->second].bytes) {
            return spans[it->second].host;
        }
        const auto at = reinterpret_cast<uintptr_t>(data);
        for (const auto &s : spans) {
            if (s.src_begin <= at && at + bytes <= s.src_end) {
                return s.host + (at - s.src_begin);
            }
        }
        return nullptr;
    }

    const char *alias(const void *data, size_t bytes) const {
        auto it = exact_index.find(data);
        if (it != exact_index.end() && bytes <= spans[it->second].bytes) {
            return spans[it->second].device;
        }
        const auto at = reinterpret_cast<uintptr_t>(data);
        for (const auto &s : spans) {
            if (s.src_begin <= at && at + bytes <= s.src_end) {
                return s.device + (at - s.src_begin);
            }
        }
        return nullptr;
    }

    size_t bytes() const {
        return total_pinned_bytes;
    }
};

} // namespace qwenedge::native
