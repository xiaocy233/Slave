#pragma once
#include "model/model.hpp"

namespace qwenedge::native {
// Weights outlive every graph. Per-invocation scratch is part of the graph allocation.
class GpuMoe {
  public:
    virtual ~GpuMoe() = default;
    virtual Tensor *routed(ggml_context *, ggml_backend_sched_t, ggml_backend_t, int layer, Tensor *x,
                           Tensor *ids, Tensor *weights, Tensor *active_rows, Tensor *q8) const = 0;
};
#ifdef QWENEDGE_HAS_CUDA
std::unique_ptr<GpuMoe> prepare_gpu_moe(const Weights &, int layers);
class DraftExpertCache {
  public:
    virtual ~DraftExpertCache() = default;
    virtual int capacity() const = 0;
    virtual int max_capacity() const = 0;
    virtual size_t expert_bytes() const = 0;
    virtual size_t allocated_device_bytes() const = 0;
    virtual size_t releasable_bytes() const = 0;
    virtual void resize(int slots) = 0;
    virtual Tensor *gather(ggml_context *, Tensor *ids, Tensor *&gate, Tensor *&up, Tensor *&down) = 0;
};
std::shared_ptr<DraftExpertCache> make_draft_expert_cache(Weights &, ggml_backend_t, int slots);
#endif
} // namespace qwenedge::native
