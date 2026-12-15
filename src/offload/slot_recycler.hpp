#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace qwenedge::native {

class SlotRecycler final {
public:
  explicit SlotRecycler(uint32_t slots);

  [[nodiscard]] std::optional<uint32_t> find(uint64_t key) const noexcept;
  void touch(uint32_t slot, uint64_t load, bool chunk);
  [[nodiscard]] bool pinned(uint32_t slot, uint64_t load) const noexcept { return lastLoad_[slot] == load; }
  [[nodiscard]] uint32_t claim(uint64_t key, uint64_t load, bool chunk);
  void assign(uint32_t slot, uint64_t key, uint64_t load, bool chunk);
  void free(uint32_t slot);
  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(list_.size()); }

private:
  enum List : uint8_t { Free, Recent, Frequent };
  class KeyIndex final {
  public:
    static constexpr uint32_t kAbsent = UINT32_MAX;
    explicit KeyIndex(uint32_t keys);
    [[nodiscard]] uint32_t find(uint64_t key) const noexcept;
    void insert(uint64_t key, uint32_t value) noexcept;
    void erase(uint64_t key) noexcept;

  private:
    [[nodiscard]] size_t home(uint64_t key) const noexcept {
      return static_cast<size_t>((key * 0x9e3779b97f4a7c15ull) >> shift_);
    }
    [[nodiscard]] size_t next(size_t bucket) const noexcept { return (bucket + 1) & (keys_.size() - 1); }

    std::vector<uint64_t> keys_;
    std::vector<uint32_t> values_;
    uint32_t shift_ = 63;
  };
  struct Order final {
    uint32_t head = UINT32_MAX, tail = UINT32_MAX, count = 0;
  };
  struct Links final {
    std::vector<uint32_t> previous, next;
    void unlink(Order &order, uint32_t at) noexcept;
    void append(Order &order, uint32_t at) noexcept;
    void prepend(Order &order, uint32_t at) noexcept;
  };

  [[nodiscard]] Order &slots(List list) noexcept { return list == Recent ? recent_ : frequent_; }
  [[nodiscard]] Order &ghosts(List list) noexcept { return list == Recent ? recentGhosts_ : frequentGhosts_; }
  void unlink(uint32_t slot);
  void append(uint32_t slot, List list);
  void prepend(uint32_t slot, List list);
  [[nodiscard]] uint32_t oldest(List list, uint64_t load) const;
  [[nodiscard]] uint32_t replace(uint64_t load, bool frequentGhost);
  void evict(uint32_t slot, bool ghost);
  void addGhost(uint64_t key, List list);
  void dropGhost(uint32_t ghost);

  std::vector<uint8_t> list_, scan_;
  Links links_;
  std::vector<uint32_t> free_;
  std::vector<uint64_t> key_, lastLoad_;
  Order recent_, frequent_;
  KeyIndex slotOf_;
  std::vector<uint64_t> ghostKey_;
  std::vector<uint8_t> ghostList_;
  Links ghostLinks_;
  std::vector<uint32_t> freeGhosts_;
  Order recentGhosts_, frequentGhosts_;
  KeyIndex ghostOf_;
  uint64_t target_ = 0;
};

}
