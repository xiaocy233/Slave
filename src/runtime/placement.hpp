#pragma once
#include "options.hpp"
#include "offload/experts.hpp"

namespace qwenedge {

native::ExpertBudget initial_expert_budget(const GenerationOptions &, const native::Weights &, const native::Devices &);
bool split_experts(const GenerationOptions &, const native::Weights &, const native::Devices &, bool custom_placement,
                   const native::ExpertBudget &);
#ifdef QWENEDGE_HAS_METAL
size_t estimate_metal_full_residency_bytes(const GenerationOptions &, const native::Weights &);
#endif

} // namespace qwenedge
