#pragma once
#include "model/model.hpp"

namespace slave::native {
// Weights outlive every graph. Per-invocation scratch is part of the graph allocation.
class GpuMoe {
  public:
    virtual ~GpuMoe() = default;
    virtual Tensor *routed(ggml_context *, ggml_backend_sched_t, ggml_backend_t, int layer, Tensor *x,
                           Tensor *ids, Tensor *weights, Tensor *active_rows, Tensor *q8) const = 0;
};
#ifdef SLAVE_HAS_CUDA
std::unique_ptr<GpuMoe> prepare_gpu_moe(const Weights &, int layers);
#endif
} // namespace slave::native
