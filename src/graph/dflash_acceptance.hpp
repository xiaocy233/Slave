#pragma once

#include "dflash_tree_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwenedge::native {

class DFlashAcceptance final {
public:
  static constexpr uint32_t kPositions = QWENEDGE_DFLASH_PROPOSAL_TOKENS;
  static constexpr uint32_t kRefitCycles = 64;
  static constexpr uint32_t kLabels = 4096;
  static constexpr double kSlopePrecision = 50.0;
  static constexpr double kInterceptPrecision = 4.0;
  [[nodiscard]] static constexpr double priorPrecision(uint32_t parameter) noexcept {
    return parameter ? kInterceptPrecision : kSlopePrecision;
  }

  struct Acceptance final {
    float slope = 0.0F;
    std::array<float, kPositions> intercepts{};
  };
  static constexpr Acceptance kPrior{0.7F, {0.0F, -0.35F, -0.8F, -0.75F, -0.75F, -0.85F, -0.45F}};

  struct Label final {
    uint32_t position = 0;
    float feature = 0.0F;
    bool accepted = false;
    float cap = 1.0F;
  };

  [[nodiscard]] static std::vector<Label> treeLabels(std::span<const uint32_t> tokens,
                                                     std::span<const DFlashTreeRow> rows,
                                                     std::span<const float> scores, std::span<const float> caps,
                                                     std::span<const uint32_t> selections);

  [[nodiscard]] const Acceptance &acceptance() const noexcept { return acceptance_; }
  void observe(std::span<const Label> labels);

private:
  [[nodiscard]] static Acceptance fit(std::span<const Label> labels, const Acceptance &start);
  Acceptance acceptance_ = kPrior;
  std::vector<Label> labels_;
  std::size_t next_ = 0;
  uint64_t cycles_ = 0;
};

}
