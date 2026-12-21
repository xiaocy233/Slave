#pragma once
#include "layout.hpp"
#include "storage.hpp"

namespace qwenedge::native::metal {

inline bool dedup_rows(int rows) {
    return rows >= 1 && rows <= 8;
}
// GPU hit descriptors and CPU miss descriptors must not share the boundary
// cache line. Partial groups otherwise place the CPU table inside the last
// 128-byte line written/read by the GPU hit stage (5 rows: byte 480).
inline int expert_job_storage_rows(int rows) {
    return (rows + 3) / 4 * 4;
}
inline bool direct_rows(int rows) {
    return rows >= 1 && rows <= 8;
}

inline bool zero_spill_type(ggml_type t) {
    switch (t) {
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        return true;
    default:
        return false;
    }
}

class MetalExperts final : public Experts {
    int hidden, inner, top, total, cap;
    int pin_layers, prefetch_budget, cpu_cap, cpu_threads;
    int workspace_rows = 0;
    int base_cap = 0;
    bool manual_slots = false, seed_decode_chunk = false;
    bool plane_layout = false, host_miss_grid = false;
    size_t prefill_graph_bytes = size_t{640} << 20;
    size_t decode_graph_bytes = size_t{640} << 20;
    size_t startup_proven_limit = 0;
    int warm_layer_cursor = 0;
    bool pool_resize_failed = false;
    ExpertBudget saved_budget{};
    ggml_backend_t saved_gpu = nullptr;
    ShardFiles shard_files;
    std::unique_ptr<void, decltype(&sm_storage_free)> storage{nullptr, sm_storage_free};
    CpuPool pool;
    std::unique_ptr<PrefetchWorker> prefetcher;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<std::unique_ptr<SlotPool>> slot_pools;
    std::unique_ptr<SlotPool> l0_decode_pool;
    bool l0_reclaimed = false;
    uint64_t cpu_jobs = 0, gpu_jobs = 0;
    std::exception_ptr failure;

    struct AsyncPleCtx {
        const Weights *model = nullptr;
        const Tensor *table = nullptr;
        void *dst = nullptr;
        const int *rows = nullptr;
        size_t count = 0;
        void *storage = nullptr;
        uint64_t sequence = 0;
    };
    struct AsyncPleWarmCtx {
        const Weights *model = nullptr;
        const Tensor *table = nullptr;
        const int *rows = nullptr;
        size_t count = 0;
    };
    dispatch_queue_t ple_queue = nullptr;
    dispatch_group_t ple_group = nullptr;
    std::vector<int> async_ple_rows, async_warm_rows;
    AsyncPleCtx async_ple_ctx{};
    AsyncPleWarmCtx async_warm_ctx{};
    mutable std::atomic<bool> async_ple_pending{false};
    mutable std::atomic<bool> async_warm_pending{false};

    static void run_async_ple(void *opaque);
    static void run_async_ple_warm(void *opaque);
    void wait_async_ple() const;

    std::thread coordinator;
    mutable std::mutex coord_mtx;
    mutable std::condition_variable coord_cv;
    volatile bool round_active = false;
    bool stopping = false;

    // Multi-bank (2 or opportunistic 3-bank) GPU cold-expert prefill staging (zero CPU vec_dot fallback)
    static constexpr int kDualMinChunkRows = metal_min_staged_rows;
    static constexpr int kStagingBanks = 2;
    size_t staging_limit = SIZE_MAX;
    struct StageReq {
        int dyn_ord;
        uint64_t gen;
    };
    Arena staging_arena;
    Buffer staging_buf[kStagingBanks];
    std::vector<int> dual_dyn_layers;
    bool dual_allocated = false;
    bool dual_chunk_active = false;
    uint64_t dual_chunk_gen = 0;
    int last_stage_ord = -1, stage_repeat = 0, group_chunks = 1;
    std::thread stage_thread;
    mutable std::mutex stage_mtx;
    std::condition_variable stage_cv;
    std::condition_variable stage_done_cv;
    std::deque<StageReq> stage_queue;
    bool stage_busy = false;
    bool stage_stopping = false;
    int bank_ready_ord[kStagingBanks]{-1, -1};
    uint64_t bank_ready_gen[kStagingBanks]{0, 0};
    std::exception_ptr stage_failure;

    // In grouped SSD prefill the final chunk still reads both banks of
    // weights (resident and staged). Record the suffix here and promote
    // only when the *next* layer allows reuse of this staging bank.
    static constexpr int kSeedExperts = 256, kSeedRows = 256;
    struct PendingSeed {
        Layer *layer = nullptr;
        std::array<uint32_t, kSeedExperts> hits{};
    };
    PendingSeed pending_seed[kStagingBanks];

    void finish_seed(int bank);

    struct ColdSpanLoadCtx {
        MetalExperts &self;
        Layer &layer;
    };
    static void load_cold_span_task(void *opaque, size_t task);
    void enqueue_stage_load(int dyn_ord, uint64_t gen);
    void wait_stage_idle();
    void stage_loop();

    // CPU cold outlier workspace
    static constexpr int max_scratch_experts = 16;
    size_t gate_expert_bytes = 0, up_expert_bytes = 0, down_expert_bytes = 0, total_expert_bytes = 0;
    size_t x_stride = 0, mid_stride = 0;
    std::vector<char> expert_scratch;
    std::vector<char> cpu_x, cpu_qmid;
    std::vector<float> cpu_mid, cpu_partial;
    std::vector<int> cold_jobs, expert_group_map;

    struct ColdGroup {
        int expert;
        int first_idx;
        int count;
    };
    std::vector<ColdGroup> groups;
    std::vector<int> group_jobs;

    static size_t storage_bytes_for(int rows, int hidden, int top);

    char *scratch_gate(int slot) { return expert_scratch.data() + size_t(slot) * total_expert_bytes; }
    char *scratch_up(int slot) { return scratch_gate(slot) + gate_expert_bytes; }
    char *scratch_down(int slot) { return scratch_up(slot) + up_expert_bytes; }

    struct DemandLoadCtx {
        ShardFiles &files;
        Layer &layer;
    };
    static void load_demand_matrix(void *opaque, size_t task);
    static void load_demand_expert_v2(void *opaque, size_t task);

    struct ScratchLoadCtx {
        MetalExperts &self;
        Layer &layer;
        int group_offset;
    };
    static void load_scratch_matrix(void *opaque, size_t task);

    struct TileWorkCtx {
        MetalExperts &self;
        Layer &layer;
        const float *weights;
        int group_offset;
        int group_count;
        int tiles;
        bool down_phase;
    };
    static void compute_tile(void *opaque, size_t index);

    struct QuantRowsCtx {
        MetalExperts &self;
        Layer &layer;
        const float *x;
        const int *row_list;
    };
    static void quantize_input_row(void *opaque, size_t idx);

    struct DeferredStats {
        int count = 0;
        int experts[64];
        int credits[64];
    };

    void apply_deferred_stats(Layer &l, const DeferredStats &ds);

    void plan_layer_cache(Layer &l, const int *ids, int map_rows, int credit_rows, bool predict,
                          int prefetch_limit, std::vector<Transfer> &transfers,
                          const int *pinned_list = nullptr, int n_pinned = 0, int forbid_layer = -1,
                          DeferredStats *deferred = nullptr, const float *margins = nullptr,
                          float min_margin = 0.0f);

    bool plan_preattn_prefetch(Layer &l, const int *pred_ids, const float *margins, int live,
                               int max_loads, float min_margin, int forbid_layer = -1);

    Layer *plan_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads = 2);

    void trigger_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads = 2);

    static void pack_dedup_job(int &num_unique, int *unique_slots, uint32_t *unique_masks,
                               int slot, int r, int k, int rows);
    static void flush_dedup_jobs(int *jobs_out, int cap_jobs, int num_unique, const int *unique_slots,
                                 const uint32_t *unique_masks);

    struct PendingPreAttn {
        Layer *layer = nullptr;
        int ids[64]{};
        float margins[64]{};
        int live = 0;
    } pending_preattn;
    int last_demand_layer = -1;
    bool last_demand_zero = true;

    void launch_pending_preattn(int forbid_layer = -1, bool zero_demand = false);

    // Zero-GPU Token-ID -> L0..L7 cold-expert predictor (bounded 4-occurrence ring per unique token).
    static constexpr int kTokPrefMinLayer = 0;
    static constexpr int kTokPrefMaxLayer = 7;
    static constexpr int kTokPrefLayers = kTokPrefMaxLayer - kTokPrefMinLayer + 1;
    static constexpr size_t kTokPrefMaxTracked = 65536;
    struct TokRing {
        uint8_t ring[4][8]{};
        uint8_t len = 0;
        uint8_t pos = 0;
        void push(const int *ids8) noexcept {
            for (int k = 0; k < 8; ++k) ring[pos][k] = uint8_t(ids8[k]);
            pos = uint8_t((pos + 1) & 3);
            if (len < 4) ++len;
        }
    };
    struct TokPrefState {
        std::vector<int32_t> tok_to_idx;
        std::array<std::vector<TokRing>, kTokPrefLayers> rings;
        std::vector<int> cur_prefill_chunk;
        std::array<int, kTokPrefLayers> cur_chunk_off{};
        std::array<std::array<int, 64>, kTokPrefLayers> last_dec_ids{};
        std::array<int, kTokPrefLayers> last_dec_live{};
    } tok_pref;
    void tok_observe_prefill(int layer, const int *ids, int live);
    void tok_observe_decode(int layer, const int *ids, int live);

    void handle_job(const sm_dispatched_job &dj);

    void coord_loop();

  public:
    ExpertWorkspace measure_layout(const std::vector<ExpertMatrices> &weights, const MetalSlotLayout &layout,
                                   bool movable, bool staging, const MeasureExpertGraphs &measure);

    MetalExperts(const Weights &m, ggml_backend_t gpu, int slots, int threads, int max_rows,
                 bool movable, int prefetch, int cpu_max, bool staging, const MeasureExpertGraphs &measure,
                 const ExpertBudget &budget, bool build_miss_grid);

    ~MetalExperts() override;

    void reserve_rows(int rows, bool trim = false) override;

    void begin_prefill(int total_new_rows) override;

    void begin_prefill_chunk(int chunk_rows, bool seed_decode_cache) override;

    void begin_prefill_group(int rows, int chunks, bool seed) override;
    bool can_skip_prefix_routes(int i) const override;
    bool stable_group_slots(int i) const override;
    void end_prefill() override;

    void parallel_copy_bytes(void *dst, const void *src, size_t bytes);

    static void prepare_pool_remap(PoolMapping *mapping, Tensor *res, const Tensor *w, int new_s);

    void resize_pool_matrix(Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w, int new_s, int copy_s,
                            PoolMapping *mapping = nullptr);

    bool expand_for_decode(size_t extra_state_bytes = 0) override;
    size_t decode_expand_budget(size_t extra_state_bytes = 0) const override;

    bool shrink_for_prefill() override;

    int pause_for_prefill(int trim_slots) override;

    void resume_after_prefill(int saved_slots, ggml_backend_t gpu) override;

    bool submit_async_ple_warm(const Weights &m, const Tensor &table, std::span<const int> rows) override;

    bool submit_async_ple(const Weights &m, const Tensor &table, std::span<const int> rows,
                          Tensor *ple_in) override;

    void prepare() override;

    bool predicts(int i) const override;

    bool ranks_predictions(int rows) const override;

    bool supports_shared_join(int rows) const override;

    bool supports_direct_routed(int i, int rows) const override;

    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights) override;

    Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                            Tensor *prediction, Tensor *, Tensor *) override;
    Tensor *preattn_predict(ggml_context *c, int i, Tensor *logits, bool immediate = false,
                            Tensor *dep = nullptr) override;

    Tensor *direct_routed(ggml_context *c, ggml_backend_sched_t sched, ggml_backend_t gpu,
                          ggml_cgraph *graph, Tensor *routed, Tensor *weights,
                          Tensor *shared_down, Tensor *shared_gate, Tensor *&scratch) override;

    Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared_down, Tensor *shared_gate,
                         Tensor *, Tensor **prefill_scratch) override;

    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override;

    int resident_slots() const override { return cap; }
    int pinned_layers() const override { return std::max(0, pin_layers); }
    void decode_io(bool enabled) override;
    void live_rows(int n) override;
    void set_prefill_tokens(std::span<const int> tokens) override;
    void prefetch_for_tokens(std::span<const int> tokens, int max_loads) override;
    void commit_verified_tokens(std::span<const int> accepted_tokens) override;

    void check() const override;

    void stats(qwenedge_result &r) const override;

    void warm_hot_layer_async(int max_vic = 5, bool free_only = false, int min_layer = 0);

    void place(const qwenedge_callbacks &cb, int round) override;
};

} // namespace qwenedge::native::metal
