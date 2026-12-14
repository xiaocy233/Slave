// Adapted from Splash (Apache-2.0); see src/graph/splash/ORIGIN.md and LICENSE.
#pragma once

// Acceptance calibration ranks candidates during best-first expansion.
// A draft row's own chance, that the target selects its token where it
// accepted the row's parent, is logit(p) = slope * logit(q) +
// intercepts[position] for its draft probability q at its proposal position,
// at most its cap, what its parent's host chain child and earlier draws left
// of 1, and a row's chance its own times its parent's (DraftTreeParams):
// greedy lanes fit theirs to the last kLabels labels of their trees' rows,
// sampled lanes, whose drawn children their verify rows' rejection sampling
// accepts, apart.
#include "ExecutionGeometry.h"
#include "LaneRows.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace splash::model {

class VerifyBudget final {
public:
  static constexpr uint32_t kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  static constexpr uint32_t kLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  static constexpr uint32_t kRefitCycles = 64;
  static constexpr uint32_t kLabels = 4096;
  // The prior's precision on the slope and on each intercept: about twenty
  // labels' worth each (a label tells the slope about its logit squared, some
  // 2.5, times what it tells its intercept).
  static constexpr double kSlopePrecision = 50.0;
  static constexpr double kInterceptPrecision = 4.0;
  [[nodiscard]] static constexpr double priorPrecision(uint32_t parameter) noexcept {
    return parameter ? kInterceptPrecision : kSlopePrecision;
  }

  struct Acceptance final {
    float slope = 0.0F;
    std::array<float, kPositions> intercepts{};
    bool operator==(const Acceptance &) const = default;
  };
  // The fit of the measured targets' logged cycles (Qwen3.8-Flash-Next,
  // Qwen3.6-35B-A3B: slopes 0.65-0.71). It holds for trees' rows: on greedy
  // traced cycles of Qwen3.8-27B and Qwen3.6-35B-A3B, a tree of 16 rows has
  // its rows' own chances within 0.011 and 0.016 of the rate the target
  // accepts them at (over tenths of the chance), where a fit of those rows
  // pooled over both targets gives 0.016 and 0.008.
  static constexpr Acceptance kPrior{0.7F, {0.0F, -0.35F, -0.8F, -0.75F, -0.75F, -0.85F, -0.45F}};

  // A label: a draft row at proposal position `position` (its depth less
  // one), whose draft probability had logit `feature`, under a parent its
  // lane's walk accepted: whether the target selected the row's token there.
  // The model's chance of it is at most its `cap`, as its tree's was; where
  // the cap bounds it, the label tells the fit nothing.
  struct Label final {
    uint32_t position = 0;
    float feature = 0.0F;
    bool accepted = false;
    float cap = 1.0F;
    bool operator==(const Label &) const = default;
  };

  // A lane of a completed cycle: whether it samples, and its tree's labels
  // (treeLabels).
  struct Lane final {
    bool samples = false;
    std::vector<Label> labels;
  };

  // The labels of a lane's tree, its selector's rows in the order it took
  // them (ops::DraftSelectorBuffers: each row's token, its tree row, its
  // scores, pairs of its draft probability and its estimate, and its cap),
  // after a walk whose `selections`, the target's, are those of its path's
  // rows in order from its anchor's: each row whose parent is one of those
  // rows, labeled with whether the parent's selection is its token.
  // Only valid probabilities and caps in [0, 1] contribute labels.
  // A lookup-only child has no draft probability.
  [[nodiscard]] static std::vector<Label> treeLabels(std::span<const uint32_t> tokens,
                                                     std::span<const ops::TreeRow> rows,
                                                     std::span<const float> scores, std::span<const float> caps,
                                                     std::span<const uint32_t> selections);

  // The acceptance model of the lanes that sample, or of the greedy ones.
  [[nodiscard]] const Acceptance &acceptance(bool samples) const noexcept { return acceptance_[samples]; }
  // A completed cycle's lanes, whose labels it keeps.
  void observe(std::span<const Lane> lanes);

  // The labels kept of the lanes that sample, or of the greedy ones, oldest
  // first.
  [[nodiscard]] std::vector<Label> labels(bool samples) const;
  // The maximum a posteriori model of `labels` under the prior, by damped
  // Newton steps from `start`.
  [[nodiscard]] static Acceptance fit(std::span<const Label> labels, const Acceptance &start);

private:
  // The greedy lanes', then the sampled ones'.
  std::array<Acceptance, 2> acceptance_{kPrior, kPrior};
  std::array<std::vector<Label>, 2> labels_;
  std::array<size_t, 2> next_{};
  uint64_t cycles_ = 0;
};

} // namespace splash::model
