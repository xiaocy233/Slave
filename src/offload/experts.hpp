#pragma once
#include "model/model.hpp"
#include "slave/inference.h"
namespace slave::native {
class Experts {
  public:
    virtual ~Experts() = default;
    virtual Tensor *begin(ggml_context *, int layer, Tensor *x, Tensor *ids, Tensor *weights) = 0;
    virtual Tensor *finish(ggml_context *, Tensor *routed, Tensor *shared) = 0;
    virtual void prepare() {}
    virtual void check() const = 0;
    virtual void stats(slave_result &) const = 0;
    virtual void place(const slave_callbacks &, int round) = 0;
    virtual void live_rows(int count) = 0;
};
#ifdef SLAVE_HAS_METAL
std::unique_ptr<Experts> make_metal_experts(const Weights &, ggml_backend_t, int capacity, int threads, int rows, bool movable);
#endif
#ifdef SLAVE_HAS_CUDA
std::unique_ptr<Experts> make_experts(const Weights &, int layers, int used, int resident, int threads,
                                      int max_rows);
#endif
} // namespace slave::native
