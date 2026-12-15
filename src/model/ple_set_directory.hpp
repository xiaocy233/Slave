#pragma once

#include <cstdint>
#include <memory>
#include <new>

namespace qwenedge::native {

// Translate a logical four-way PLE cache set to a physical one. Store
// positions plus one so an untouched entry stays zero. Neither the hash
// nor the replacement order within a set changes. The PLE reader owns the
// lock throughout lookup, I/O and insertion.
class PleSetDirectory {
    std::unique_ptr<uint32_t[]> locations;
    uint32_t used = 0;

  public:
    explicit PleSetDirectory(uint32_t count = 0)
        : locations(count ? new (std::nothrow) uint32_t[count]() : nullptr) {}

    explicit operator bool() const { return bool(locations); }
    // UINT32_MAX means a lookup for prefetch has no address yet.
    uint32_t lookup(uint32_t logical) const { return locations[logical] - 1; }

    uint32_t resolve(uint32_t logical) {
        auto &location = locations[logical];
        if (!location) location = ++used;
        return location - 1;
    }
};

} // namespace qwenedge::native
