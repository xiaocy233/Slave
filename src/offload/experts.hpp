#pragma once
#include "model/model.hpp"
#include "offload/tune_types.hpp"
#include "expert_budget.hpp"
#include "codebook_placement.hpp"
#include "qwenedge/inference.h"
#include <vector>
namespace qwenedge::native {
struct LayerCacheSnapshot {
    int layer = 0;
    int total_experts = 0;
    int capacity = 0;
    bool dynamic = false;
    uint64_t expert_bytes = 0;
    int gate_type = 0;
    int up_type = 0;
    int down_type = 0;
    int epoch = 0;
    std::vector<int> slots;
    std::vector<int> frequency;
    std::vector<int> last_use;
    std::vector<int> last_routed;
};
class Experts {
  public:
    virtual ~Experts() = default;
    virtual int resident_slots() const = 0;
    virtual size_t prefill_graph_bytes() const { return 0; }
    virtual int pinned_layers() const { return 0; }
    virtual Tensor *begin(ggml_context *, int layer, Tensor *x, Tensor *ids, Tensor *weights) = 0;
    virtual bool predicts(int) const { return false; }
    virtual bool ranks_predictions(int) const { return false; }
    virtual bool four_row_router() const { return false; }
    virtual void link_prefetches(ggml_cgraph *) {}
    virtual void prepare_kernels(ggml_cgraph *) {}
    virtual Tensor *stage(ggml_context *, int, Tensor *, Tensor *, Tensor *, Tensor * = nullptr) { return nullptr; }
    virtual Tensor *preattn_predict(ggml_context *, int, Tensor *, bool /*immediate*/ = false,
                                    Tensor * /*dep*/ = nullptr) { return nullptr; }
    virtual Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                                    Tensor *, Tensor * = nullptr, Tensor * = nullptr) {
        return begin(c, i, x, ids, weights);
    }
    virtual Tensor *begin_predicted_active(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                                           Tensor *prediction, Tensor *staged = nullptr, Tensor *packed_x = nullptr,
                                           Tensor * = nullptr) {
        return begin_predicted(c, i, x, ids, weights, prediction, staged, packed_x);
    }
    virtual bool supports_shared_join(int) const { return false; }
    virtual bool fully_resident() const { return false; }
    virtual void *resident_done_event() const { return nullptr; }
    virtual bool supports_direct_routed(int, int) const { return false; }
    virtual Tensor *direct_routed(ggml_context *, ggml_backend_sched_t, ggml_backend_t, ggml_cgraph *,
                                  Tensor *, Tensor *, Tensor *, Tensor *, Tensor *&) {
        return nullptr;
    }
    virtual Tensor *finish(ggml_context *, Tensor *routed, Tensor *shared) = 0;
    virtual Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared, Tensor *gate,
                                 Tensor * = nullptr, Tensor ** /*prefill_scratch*/ = nullptr) {
        return finish(c, routed, gate ? ggml_mul(c, shared, ggml_sigmoid(c, gate)) : shared);
    }
    virtual void prepare() {}
    virtual bool submit_async_ple(const Weights &, const Tensor &, std::span<const int>, Tensor *) { return false; }
    virtual bool submit_async_ple_warm(const Weights &, const Tensor &, std::span<const int>) { return false; }
    virtual void reserve_rows(int, bool = false) {}
    virtual void begin_prefill(int) {}
    virtual void begin_prefill_chunk(int, bool) {}
    virtual void begin_prefill_group(int rows, int, bool seed) { begin_prefill_chunk(rows, seed); }
    // True only when the same resident and staged slots stay valid until
    // all four chunks in a layer have finished reading the expert weights.
    virtual bool stable_group_slots(int) const { return false; }
    virtual bool supports_cuda_grouped_prefill() const { return false; }
    virtual int cuda_grouped_chunks() const { return 4; }
    virtual int cuda_moe_batch_chunks() const { return 1; }
    virtual int cuda_grouped_step() const { return 2048; }
    // Only a non-seeding group may omit unused final-layer routes.
    virtual bool can_skip_prefix_routes(int) const { return false; }
    virtual void end_prefill() {}
    virtual bool shrink_for_prefill() { return false; }
    virtual bool expand_for_decode(size_t /*extra_state_bytes*/ = 0) { return false; }
    virtual size_t decode_expand_budget(size_t /*extra_state_bytes*/ = 0) const { return 0; }
    virtual int pause_for_prefill(int) { return 0; }
    virtual void resume_after_prefill(int, ggml_backend_t) {}
    virtual void check() const = 0;
    virtual void stats(qwenedge_result &) const = 0;
    virtual void place(const qwenedge_callbacks &, int round) = 0;
    virtual void live_rows(int count) = 0;
    virtual void set_prefill_tokens(std::span<const int>) {}
    virtual void prefetch_for_tokens(std::span<const int>, int /*max_loads*/) {}
    virtual void commit_verified_tokens(std::span<const int>) {}
    virtual bool load_psi_bridge(const std::string &) { return false; }
    virtual void set_kv_overflow(bool) {}
    virtual void psi_invalidate_round() {}
    virtual bool has_psi_bridge() const { return false; }
    virtual void psi_launch_async(const Tensor *, std::span<const int>, int,
                                  const float *const [5], const ggml_fp16_t *,
                                  int /*pos*/ = 0, std::span<const int> /*history*/ = {}) {}
    virtual void psi_kick_async() {}
    virtual void psi_eval_token_only_round(std::span<const int>, int, int, std::span<const int>) { psi_invalidate_round(); }
    virtual void psi_end_round(int /*keep*/ = 0, std::span<const int> /*history*/ = {}) {}
    virtual void decode_io(bool) {}
    virtual bool supports_autotune() const { return false; }
    virtual void set_tuning_policy(int prefetch, int cpu_cap, bool fixed_policy, bool tunable_graph) {
        (void)prefetch;
        (void)cpu_cap;
        (void)fixed_policy;
        (void)tunable_graph;
    }
    virtual void get_tuning_policy(int &prefetch, int &cpu_cap) const {
        prefetch = 0;
        cpu_cap = 0;
    }
    virtual void set_cold_policy(int max_cold_rows, int demand_cap) {
        (void)max_cold_rows;
        (void)demand_cap;
    }
    virtual void prepare_tuning_round(int round_slot, bool record_routes, bool sample_timings,
                                      int probe_cpu_cap = -1) {
        (void)round_slot;
        (void)record_routes;
        (void)sample_timings;
        (void)probe_cpu_cap;
    }
    virtual const TuneLayerRecord *tuning_round_records(int round_slot, int &n_layers) const {
        (void)round_slot;
        n_layers = 0;
        return nullptr;
    }
    virtual void capture_cache_snapshot(std::vector<LayerCacheSnapshot> &out) const { out.clear(); }
    virtual void reset_dynamic_cache() {}
};
#ifdef QWENEDGE_HAS_METAL
size_t metal_host_reclaimable_bytes(size_t page);
inline constexpr int metal_min_staged_rows = 64;
#endif
#ifdef QWENEDGE_HAS_CUDA
ExpertBudget cuda_expert_budget(std::optional<size_t> requested);
#endif

#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
// The same request is used for fixed placement and graph-measured auto sizing.
// The backend consumes it synchronously and owns the resulting buffers.
struct ExpertConfig {
    int resident = -1, threads = 0, workspace_rows = 0;
    int prefetch = 0, cpu_cap = 0;
    bool movable = false, staging = false;
    int prefill_rows = 0, decode_rows = 0, pin_layers = -1;
    bool build_miss_grid = false;
    CodebookPlacement *codebooks = nullptr;
};

std::unique_ptr<Experts> make_experts(const Weights &, ggml_backend_t, const ExpertConfig &,
                                      const MeasureExpertGraphs &, const ExpertBudget &);
#endif
} // namespace qwenedge::native
