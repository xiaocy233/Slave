#pragma once

#include "dflash_tree_abi.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace qwenedge::native {

class LookupIndex final {
public:
  static constexpr uint32_t kMinimumMatch = 3;
  static constexpr uint32_t kLongestMatch = 64;

  struct Match final {
    uint32_t length = 0;
    uint32_t end = 0;

    bool operator==(const Match &) const = default;
  };

  LookupIndex();

  void append(std::span<const uint32_t> tokens);
  void appendCommitted(std::span<const int> history);
  [[nodiscard]] std::span<const uint32_t> tokens() const noexcept { return tokens_; }
  [[nodiscard]] Match match() const noexcept { return match_; }
  [[nodiscard]] std::span<const uint32_t> proposals(uint32_t count) const noexcept;

private:
  static constexpr uint32_t kNone = UINT32_MAX;

  struct State final {
    uint32_t length = 0;
    uint32_t link = kNone;
    uint32_t edges = kNone;
    uint32_t recent = 0;
  };
  struct Edge final {
    uint32_t from = 0;
    uint32_t token = 0;
    uint32_t to = 0;
    uint32_t next = kNone;
  };

  void extend(uint32_t token);
  [[nodiscard]] uint32_t find(uint32_t state, uint32_t token) const noexcept;
  void connect(uint32_t from, uint32_t token, uint32_t to);
  void place(uint32_t edge) noexcept;

  std::vector<uint32_t> tokens_;
  std::vector<State> states_;
  std::vector<Edge> edges_;
  std::vector<uint32_t> slots_;
  uint32_t last_ = 0;
  uint32_t capped_ = 0;
  Match match_;
};

enum class LookupAgreement : uint8_t {
  Top,
  Candidate,
  Absent,
  Unknown,
};

class LookupAcceptance final {
public:
  static constexpr uint32_t kLengthBuckets = 6;
  static constexpr uint32_t kDepthBuckets = 6;
  static constexpr uint32_t kAgreements = QWENEDGE_DFLASH_TREE_AGREEMENTS;
  using Table = std::array<std::array<std::array<float, kAgreements>, kDepthBuckets>, kLengthBuckets>;

  static constexpr Table kPrior{{
      {{{0.966F, 0.214F, 0.125F, 0.648F},
        {0.973F, 0.307F, 0.232F, 0.709F},
        {0.980F, 0.516F, 0.559F, 0.787F},
        {0.979F, 0.652F, 0.732F, 0.830F},
        {0.973F, 0.569F, 0.551F, 0.856F},
        {0.979F, 0.634F, 0.617F, 0.911F}}},
      {{{0.975F, 0.249F, 0.153F, 0.749F},
        {0.980F, 0.349F, 0.276F, 0.798F},
        {0.985F, 0.564F, 0.614F, 0.857F},
        {0.984F, 0.694F, 0.775F, 0.888F},
        {0.980F, 0.616F, 0.607F, 0.906F},
        {0.984F, 0.678F, 0.670F, 0.943F}}},
      {{{0.981F, 0.307F, 0.163F, 0.812F},
        {0.985F, 0.419F, 0.292F, 0.851F},
        {0.989F, 0.634F, 0.633F, 0.897F},
        {0.988F, 0.753F, 0.789F, 0.920F},
        {0.985F, 0.682F, 0.626F, 0.933F},
        {0.989F, 0.738F, 0.688F, 0.960F}}},
      {{{0.987F, 0.327F, 0.220F, 0.867F},
        {0.990F, 0.441F, 0.374F, 0.896F},
        {0.992F, 0.655F, 0.714F, 0.929F},
        {0.992F, 0.770F, 0.844F, 0.946F},
        {0.990F, 0.702F, 0.708F, 0.955F},
        {0.992F, 0.756F, 0.761F, 0.973F}}},
      {{{0.995F, 0.648F, 0.439F, 0.935F},
        {0.996F, 0.750F, 0.624F, 0.950F},
        {0.997F, 0.878F, 0.874F, 0.967F},
        {0.997F, 0.927F, 0.937F, 0.975F},
        {0.996F, 0.899F, 0.871F, 0.979F},
        {0.997F, 0.921F, 0.898F, 0.988F}}},
      {{{0.999F, 0.955F, 0.859F, 0.993F},
        {1.000F, 0.972F, 0.928F, 0.995F},
        {1.000F, 0.988F, 0.982F, 0.997F},
        {1.000F, 0.993F, 0.992F, 0.997F},
        {1.000F, 0.990F, 0.981F, 0.998F},
        {1.000F, 0.993F, 0.986F, 0.999F}}},
  }};
  static constexpr double kPriorLabels = 4.0;
  static constexpr double kHalfLife = 4096.0;

  [[nodiscard]] static uint32_t lengthBucket(uint32_t length);
  [[nodiscard]] static uint32_t depthBucket(uint32_t depth) noexcept;

  [[nodiscard]] float rate(uint32_t length, uint32_t depth, LookupAgreement agreement) const;
  void observe(uint32_t length, std::span<const LookupAgreement> verified, uint32_t accepted);

private:
  struct Count final {
    double accepted = 0.0;
    double labels = 0.0;
  };
  using Counts = std::array<std::array<std::array<Count, kAgreements>, kDepthBuckets>, kLengthBuckets>;
  Counts counts_{};
};

[[nodiscard]] LookupAgreement lookupAgreement(uint32_t token, uint32_t depth, std::span<const uint32_t> candidates);

struct LookupOutcome final {
  std::vector<LookupAgreement> verified;
  uint32_t accepted = 0;
};

[[nodiscard]] LookupOutcome lookupOutcome(std::span<const uint32_t> chain, std::span<const uint32_t> treeTokens,
                                          std::span<const DFlashTreeRow> tree, uint32_t verifyRows,
                                          std::span<const uint32_t> retained, std::span<const uint32_t> candidates);

}
