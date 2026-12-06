#pragma once
#include "model/model.hpp"
#include "slave/inference.h"
namespace slave::native {
class Experts {
  public:
    virtual ~Experts() = default;
    virtual Tensor *begin(ggml_context *, int layer, Tensor *x, Tensor *ids, Tensor *weights) = 0;
    virtual bool predicts(int) const { return false; }
    virtual int prediction_distance() const { return 1; }
    virtual bool ranks_predictions(int) const { return false; }
    virtual bool four_row_router() const { return false; }
    virtual bool predicts_before_attention() const { return false; }
    virtual Tensor *prefetch_before_attention(ggml_context *, int, Tensor *) { return nullptr; }
    virtual Tensor *calibrate(ggml_context *, int, Tensor *, Tensor *prediction, Tensor *, Tensor *) { return prediction; }
    virtual void link_prefetches(ggml_cgraph *) {}
    virtual Tensor *stage(ggml_context *, int, Tensor *, Tensor *, Tensor *) { return nullptr; }
    virtual Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights, Tensor *, Tensor * = nullptr) {
        return begin(c, i, x, ids, weights);
    }
    virtual Tensor *finish(ggml_context *, Tensor *routed, Tensor *shared) = 0;
    virtual void prepare() {}
    virtual void reserve_rows(int, bool = false) {}
    virtual void check() const = 0;
    virtual void stats(slave_result &) const = 0;
    virtual void place(const slave_callbacks &, int round) = 0;
    virtual void live_rows(int count) = 0;
    virtual void commit_rows(int) {}
    virtual void decode_begin() {}
};
#ifdef SLAVE_HAS_METAL
std::unique_ptr<Experts> make_metal_experts(const Weights &, ggml_backend_t, int capacity, int threads, int rows, bool movable);
#endif
#ifdef SLAVE_HAS_CUDA
std::unique_ptr<Experts> make_experts(const Weights &, int layers, int used, int resident, int threads,
                                      int max_rows, int pin_layers, int prefetch, int cpu_cap);
#endif
} // namespace slave::native
