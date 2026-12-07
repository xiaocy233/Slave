#pragma once
#include "model/model.hpp"
#include "slave/inference.h"
namespace slave::native {
class Experts {
  public:
    virtual ~Experts() = default;
    virtual Tensor *begin(ggml_context *, int layer, Tensor *x, Tensor *ids, Tensor *weights) = 0;
    virtual bool predicts(int) const { return false; }
    virtual bool ranks_predictions(int) const { return false; }
    virtual bool four_row_router() const { return false; }
    virtual void link_prefetches(ggml_cgraph *) {}
    virtual Tensor *stage(ggml_context *, int, Tensor *, Tensor *, Tensor *) { return nullptr; }
    virtual Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                                    Tensor *, Tensor * = nullptr, Tensor * = nullptr) {
        return begin(c, i, x, ids, weights);
    }
    virtual bool supports_shared_join(int) const { return false; }
    virtual Tensor *finish(ggml_context *, Tensor *routed, Tensor *shared) = 0;
    virtual Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared, Tensor *gate, Tensor * = nullptr) {
        return finish(c, routed, gate ? ggml_mul(c, shared, ggml_sigmoid(c, gate)) : shared);
    }
    virtual void prepare() {}
    virtual void reserve_rows(int, bool = false) {}
    virtual void begin_prefill(int) {}
    virtual void begin_prefill_chunk(int, bool) {}
    virtual void end_prefill() {}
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
                                      int max_rows, int pin_layers, int prefetch, int cpu_cap);
#endif
} // namespace slave::native
