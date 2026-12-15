#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace qwenedge::native {
class RegisteredWeights {
    struct Region { uintptr_t first, end; char *device; };
    std::vector<Region> regions;
  public:
    RegisteredWeights() = default;
    RegisteredWeights(const RegisteredWeights &) = delete;
    ~RegisteredWeights() {
        for (const auto &r : regions) cudaHostUnregister(reinterpret_cast<void *>(r.first));
    }
    void pin(const std::vector<std::pair<const void *, size_t>> &tensors) {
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
            while (k<ranges.size() && ranges[k].first<end) {
                end = std::max(end,ranges[k].second);
                ++k;
            }
            void *addr = reinterpret_cast<void *>(first);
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
    const char *alias(const void *data, size_t bytes) const {
        const auto at = reinterpret_cast<uintptr_t>(data);
        for (const auto &region : regions)
            if (region.first<=at && at+bytes<=region.end) return region.device+(at-region.first);
        return nullptr;
    }
    size_t bytes() const {
        size_t total = 0;
        for (const auto &region : regions) total += region.end-region.first;
        return total;
    }
};
} // namespace qwenedge::native
