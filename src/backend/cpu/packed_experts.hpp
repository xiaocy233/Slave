#pragma once
#include "ggml.h"
#include "ggml-cpu.h"
#include "cpu_pool.hpp"
#include <memory>

namespace qwenedge::native {
// The CPU dot product consumes the same Q8_K activations as the reference.
class PackedExperts {
  public:
    virtual ~PackedExperts() = default;
    virtual void multiply(int expert, int count, const void *const *inputs, float *const *out,
                          int begin, int end) const = 0;
    virtual bool gate_up(const PackedExperts &up, int expert, int count, const void *const *inputs,
                         float *const *out, int begin, int end) const = 0;
};
std::unique_ptr<PackedExperts> pack_experts(const ggml_tensor &, CpuPool &, size_t &budget);
struct RawExpertOps {
    using Gate = void (*)(const void *, const void *, const void *, float *, int, int);
    using Down = void (*)(const void *, const void *, float *, int, int);
    using GatePair = void (*)(const void *, const void *, const void *const *, float *const *, int, int);
    using GateMulti = void (*)(const void *, const void *, int, const void *const *, float *const *, int, int);
    using DownMulti = void (*)(const void *, int, const void *const *, float *const *, int, int);
    Gate gate = nullptr;
    Down down = nullptr;
    GatePair pair = nullptr;
    GateMulti gate_multi = nullptr;
    DownMulti down_multi = nullptr;
};
RawExpertOps raw_expert_ops(ggml_type gate, ggml_type up, ggml_type down, int width, int inner);
ggml_from_float_t expert_quantizer(ggml_type);
} // namespace qwenedge::native
