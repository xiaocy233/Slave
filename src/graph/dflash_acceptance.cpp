#include "dflash_acceptance.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace qwenedge::native {
namespace {

constexpr uint32_t kParameters = 1 + DFlashAcceptance::kPositions;
constexpr uint32_t kIterations = 16;

using Parameters = std::array<double, kParameters>;

Parameters solve(std::array<Parameters, kParameters> h, Parameters g) noexcept {
  for (size_t column = 0; column < kParameters; ++column) {
    size_t pivot = column;
    for (size_t row = column + 1; row < kParameters; ++row)
      if (std::fabs(h[row][column]) > std::fabs(h[pivot][column]))
        pivot = row;
    std::swap(h[column], h[pivot]);
    std::swap(g[column], g[pivot]);
    for (size_t row = column + 1; row < kParameters; ++row) {
      const double factor = h[row][column] / h[column][column];
      for (size_t k = column; k < kParameters; ++k)
        h[row][k] -= factor * h[column][k];
      g[row] -= factor * g[column];
    }
  }
  Parameters x{};
  for (size_t row = kParameters; row-- > 0;) {
    double sum = g[row];
    for (size_t k = row + 1; k < kParameters; ++k)
      sum -= h[row][k] * x[k];
    x[row] = sum / h[row][row];
  }
  return x;
}

double logit(double p) {
  p = std::clamp(p, 1.0e-6, 1.0 - 1.0e-6);
  return std::log(p / (1.0 - p));
}

bool valid(const DFlashAcceptance::Label &label) {
  return label.position < DFlashAcceptance::kPositions && std::isfinite(label.feature) && label.cap >= 0.0F &&
         label.cap <= 1.0F;
}

Parameters parametersOf(const DFlashAcceptance::Acceptance &acceptance) {
  Parameters parameters{acceptance.slope};
  for (uint32_t position = 0; position < DFlashAcceptance::kPositions; ++position)
    parameters[1 + position] = acceptance.intercepts[position];
  return parameters;
}

bool capped(const DFlashAcceptance::Label &label, double z) { return label.cap < 1.0F && z > logit(label.cap); }

double objective(std::span<const DFlashAcceptance::Label> labels, const Parameters &theta,
                 const Parameters &prior) {
  double value = 0.0;
  for (const DFlashAcceptance::Label &label : labels) {
    const double z = theta[0] * label.feature + theta[1 + label.position];
    if (capped(label, z)) {
      const double cap = std::clamp(double(label.cap), 1.0e-6, 1.0 - 1.0e-6);
      value -= label.accepted ? std::log(cap) : std::log1p(-cap);
      continue;
    }
    const double margin = label.accepted ? z : -z;
    value += margin > 0.0 ? std::log1p(std::exp(-margin)) : -margin + std::log1p(std::exp(margin));
  }
  for (uint32_t i = 0; i < kParameters; ++i)
    value += 0.5 * DFlashAcceptance::priorPrecision(i) * (theta[i] - prior[i]) * (theta[i] - prior[i]);
  return value;
}

}

std::vector<DFlashAcceptance::Label> DFlashAcceptance::treeLabels(std::span<const uint32_t> tokens,
                                                         std::span<const DFlashTreeRow> rows,
                                                         std::span<const float> scores, std::span<const float> caps,
                                                         std::span<const uint32_t> selections) {
  if (rows.empty() || tokens.size() != rows.size() || scores.size() != 2 * rows.size() || caps.size() != rows.size())
    throw std::invalid_argument("invalid DFlash tree");
  constexpr uint32_t kOff = UINT32_MAX;
  std::vector<uint32_t> place(rows.size(), kOff);
  place[0] = 0;
  std::vector<Label> labels;
  for (size_t row = 1; row < rows.size(); ++row) {
    const uint32_t parent = rows[row].parent;
    if (parent >= row)
      throw std::invalid_argument("invalid DFlash tree");
    const uint32_t at = place[parent];
    if (at == kOff || at >= selections.size())
      continue;
    const bool accepted = tokens[row] == selections[at];
    if (accepted)
      place[row] = at + 1;
    if (const float probability = scores[2 * row], cap = caps[row];
        probability >= 0.0F && probability <= 1.0F && cap >= 0.0F && cap <= 1.0F)
      labels.push_back({at, static_cast<float>(logit(probability)), accepted, cap});
  }
  return labels;
}

void DFlashAcceptance::observe(std::span<const Label> labels) {
  for (const Label &label : labels)
    if (!valid(label))
      throw std::invalid_argument("invalid DFlash acceptance label");
  for (const Label &label : labels) {
    if (labels_.size() < kLabels) {
      labels_.push_back(label);
    } else {
      labels_[next_] = label;
      next_ = (next_ + 1) % kLabels;
    }
  }
  if (++cycles_ % kRefitCycles || labels_.empty()) return;
  if (next_ == 0) {
    acceptance_ = fit(labels_, acceptance_);
  } else {
    const auto split = labels_.begin() + static_cast<std::ptrdiff_t>(next_);
    std::vector<Label> ordered(split, labels_.end());
    ordered.insert(ordered.end(), labels_.begin(), split);
    acceptance_ = fit(ordered, acceptance_);
  }
}

DFlashAcceptance::Acceptance DFlashAcceptance::fit(std::span<const Label> labels, const Acceptance &start) {
  const Parameters prior = parametersOf(kPrior);
  Parameters theta = parametersOf(start);
  double current = objective(labels, theta, prior);
  for (uint32_t iteration = 0; iteration < kIterations; ++iteration) {
    Parameters gradient{};
    std::array<Parameters, kParameters> hessian{};
    for (const Label &label : labels) {
      const uint32_t b = 1 + label.position;
      const double z = theta[0] * label.feature + theta[b];
      if (capped(label, z))
        continue;
      const double p = 1.0 / (1.0 + std::exp(-z));
      const double residual = p - (label.accepted ? 1.0 : 0.0);
      const double weight = p * (1.0 - p);
      gradient[0] += residual * label.feature;
      gradient[b] += residual;
      hessian[0][0] += weight * label.feature * label.feature;
      hessian[0][b] += weight * label.feature;
      hessian[b][0] += weight * label.feature;
      hessian[b][b] += weight;
    }
    for (uint32_t i = 0; i < kParameters; ++i) {
      gradient[i] += priorPrecision(i) * (theta[i] - prior[i]);
      hessian[i][i] += priorPrecision(i);
    }
    const Parameters step = solve(hessian, gradient);
    Parameters next{};
    double value = current, scale = 1.0;
    bool moved = false;
    for (uint32_t halving = 0; halving < 30 && !moved; ++halving, scale *= 0.5) {
      for (uint32_t i = 0; i < kParameters; ++i)
        next[i] = theta[i] - scale * step[i];
      value = objective(labels, next, prior);
      moved = value <= current;
    }
    if (!moved)
      break;
    double largest = 0.0;
    for (uint32_t i = 0; i < kParameters; ++i)
      largest = std::max(largest, std::fabs(next[i] - theta[i]));
    theta = next;
    current = value;
    if (largest < 1.0e-9)
      break;
  }
  Acceptance result{static_cast<float>(theta[0]), {}};
  for (uint32_t position = 0; position < kPositions; ++position)
    result.intercepts[position] = static_cast<float>(theta[1 + position]);
  return result;
}

}
