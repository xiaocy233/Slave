#pragma once
#include "ggml.h"
#include "ggml-cpu.h"
#include "cpu_pool.hpp"
#include <memory>

namespace slave::native {
// The CPU dot product consumes the same Q8_K activations as the reference.
class PackedExperts {
  public:
    virtual ~PackedExperts() = default;
    virtual void multiply(int expert, int count, const void *const *inputs, float *const *out) const = 0;
    virtual bool gate_up(const PackedExperts &up, int expert, int count, const void *const *inputs,
                         float *const *out) const = 0;
};
std::unique_ptr<PackedExperts> pack_experts(const ggml_tensor &, CpuPool &, size_t &budget);
ggml_from_float_t expert_quantizer(ggml_type);
} // namespace slave::native
