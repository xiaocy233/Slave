#pragma once
#include "memory.hpp"
#include "pass.hpp"
#include <functional>
#include <map>
#include <unordered_map>

namespace qwenedge::native {

struct PleGraphLookup;
#ifdef QWENEDGE_HAS_CUDA
bool ple_needs_async_service(const PleGraphLookup &);
void service_ple_lookup(PleGraphLookup &);
void check_ple_lookup(const PleGraphLookup &);
#endif
struct DraftContext {
    const Weights &model;
    const Shape &shape;
    Memory &memory;
};

class Plan {
    Devices &devices;
    const Weights &model, &target;
    const Shape &s;
    Memory &mem;
    const Memory *source;
    Experts *split;
    Pass pass;
    PrefillShape prefill_shape;
    bool capture_decode = false;
    bool dflash_subset = false;
    bool tree_proposal = false, tree_verification = false;
    Tensor *tree_config = nullptr, *tree_rows = nullptr, *physical_positions = nullptr, *tree_commit_control = nullptr;
    Tensor *tree_commit_table = nullptr;
    std::vector<uint32_t> tree_commit_descriptors;
    int n, window, max_nodes;
    int independent_queries = -1;
    Arena arena_;
    ggml_context *c;
    ggml_cgraph *graph;
    Buffer transfer_buffer;
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    Tensor *continuation = nullptr;
    int chunk_index = 0, chunk_count = 1;
#endif
#ifdef QWENEDGE_HAS_CUDA
    struct PendingHcPost {
        Tensor *residual = nullptr;
        Tensor *branch = nullptr;
        Tensor *gate = nullptr;
        Tensor *shared = nullptr;
        Tensor *shared_gate = nullptr;
    };
    PendingHcPost pending_hc_post{};
    Tensor *flush_hc_post(Tensor *x, ggml_type dst_type = GGML_TYPE_F32);
    Tensor *cuda_grouped_prefill(Tensor *, Tensor *);
    const DraftContext *joined_draft = nullptr;
    bool joined_inject_done = false;
    Tensor *try_cuda_dflash_inject(const DraftContext &draft, const std::vector<Tensor *> &views, bool async_side);
#endif
#ifdef QWENEDGE_HAS_METAL
    std::shared_ptr<void> indirect;
    Tensor *kv_banks[2]{}, *kv_scale_banks[2]{}, *kv_event = nullptr;
    int kv_selection_width = 0;
    bool kv_direct = false, kv_grouped = false;
    std::map<Tensor *, Tensor *> layer_planes;
    void reuse_layer_planes(Tensor *);
    Tensor *grouped_prefill(Tensor *, Tensor *);
    Tensor *dense_ssd_attention(Tensor *, Tensor *, Tensor *, float);
    Tensor *metal_ssd_attention(int, Tensor *, Tensor *, Tensor *, Tensor *);
    Tensor *metal_qsa_attention(Tensor *q, Tensor *keys, Tensor *values, Tensor *selection,
                                Tensor *scales = nullptr, Tensor *cache_dep = nullptr);
    void kv_fence(int layer, bool publish, Tensor *storage, Tensor *dep);
    Tensor *kv_pref_fence(int layer, Tensor *storage, Tensor *dep, bool do_expand = true);
    Tensor *current_hc_pre_attn = nullptr;
    Tensor *pending_qsa_pre_logits = nullptr;
    Tensor *pending_hide_pa = nullptr;
    Tensor *pending_hide_kv = nullptr;
#endif
    Schedule owned_schedule;
    ggml_backend_sched_t sched;
    std::vector<Tensor *> captured_features;
    const std::vector<Tensor *> *direct_features = nullptr;
    Tensor *control = nullptr, *draft_ids = nullptr, *active_rows = nullptr;
    Tensor *record_control = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    Tensor *live_rule_control = nullptr, *active_rows_ext = nullptr;
#endif
    void fill_round_control(int *, int pos, int rollback, std::span<const int>) const;
    Plan(Plan &owner, const DraftContext &draft);
    Tensor *make_mask(int sliding);
    Tensor *snapshot_index();
    Tensor *ids = nullptr, *positions = nullptr, *snapshot = nullptr, *mask = nullptr, *swa_mask = nullptr,
           *picks = nullptr, *confidence = nullptr, *seed_rows = nullptr;
    Tensor *hash_rows = nullptr, *ple_input = nullptr, *ple_table = nullptr, *prefill_scratch = nullptr, *ple_prev = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    bool use_ple_staging = false;
#else
    Buffer ple_staging;
#endif
    std::shared_ptr<PleGraphLookup> ple_graph_lookup;
    std::vector<int> ple_indices;
    std::vector<float> ple_values;
    Tensor *embedding_rows = nullptr, *embedding_indices = nullptr;
    const Tensor *embedding_source = nullptr;
    std::vector<char> embedding_values;
    std::vector<int32_t> position_values;
#ifdef QWENEDGE_HAS_CUDA
    std::unordered_map<Tensor *, Tensor *> routed_q8;
    Tensor *pending_router_words = nullptr, *pending_router_weights = nullptr;
#endif
    std::unordered_map<Tensor *, Tensor *> ggml_q8;
    std::unordered_map<Tensor *, Tensor *> int8_x;
    struct FusedRoute { Tensor *logits; Tensor *ids; Tensor *weights; };
    std::unordered_map<Tensor *, FusedRoute> fused_routes;
    std::unordered_map<Tensor *, Tensor *> bf16_x;
    std::map<std::pair<Tensor *, Tensor *>, Tensor *> joint_outputs;
    std::vector<ggml_fp16_t> mask_values;
    Tensor *input(ggml_type, int, int = 1);
    void expand(Tensor *);
    Tensor *norm(Tensor *, Tensor *);
    Tensor *mm(Tensor *, Tensor *);
    Tensor *qwen4_pick(Tensor *);
#ifdef QWENEDGE_HAS_CUDA
    Tensor *sampling_control = nullptr;
    Tensor *publish_ple_lookup();
    Tensor *sampling_input();
    void select_proposal_tiles(Tensor *, int groups_per_tile = 0);
#endif
    Tensor *token_rows(Tensor *weight);
    Tensor *project(int, const char *, Tensor *, bool contiguous = true);
    Tensor *weight(int, const char *) const;
    Tensor *rope(Tensor *);
    Tensor *cache(Tensor *, Tensor *);
    Tensor *cache_q8(int, Tensor *, Tensor *);
    Tensor *attention(int, Tensor *);
    Tensor *linear(int, Tensor *);
    Tensor *ffn(int, Tensor *, Tensor **shared = nullptr, Tensor **shared_gate = nullptr);
    void build_model();
    void hybrid();
    void dflash2();
    void commit_tree();
    void inject(bool compacted = false);
    Tensor *mtp(Tensor *conditioning = nullptr);
    Tensor *mtp_tokens(const DraftContext &draft, int steps);
    void mtp_verify(const DraftContext &draft);
    void qwen4();
    struct FeatureSpan {
        int rows, offset = 0;
    };
    Tensor *qwen4_layer(int i, Tensor *x, Tensor *ple_emb, Tensor *ple_pending, Tensor *&next_norm, FeatureSpan capture);
    Tensor *qsa(int, Tensor *);
    Tensor *qsa_head_scores(Tensor *raw, int groups, int heads, int rows, bool emit_cmax = false);
    Tensor *qsa_select(int, Tensor *, Tensor *);
    Tensor *attention_qsa(int, Tensor *);
    std::pair<Tensor *, Tensor *> project_qsa_kv(int, Tensor *);
    Tensor *store_index_keys(int, Tensor *);
    Tensor *mix(Tensor *&, int, std::string, Tensor **, Tensor *pre_normalized = nullptr);
    Tensor *combine(Tensor *, Tensor *, Tensor *);
    Tensor *ple_embedding(Tensor *dependency, Tensor *published);
    Tensor *ple(int, Tensor *, Tensor *embedding);
    void hash(int, std::span<const int>, const std::function<void()> &after_signal = {});

  public:
    ~Plan();
    static int graph_capacity(const Shape &, const DraftContext *, Pass, int rows, const Memory &, bool gpu);
    Plan(Devices &, const Weights &, const Weights &target, const Shape &, Memory &,
         const Memory *source, Experts *, Pass, int, int, const DraftContext *draft = nullptr,
         size_t *measure_bytes = nullptr, Schedule reused_sched = nullptr, bool capture_decode = false,
         PrefillShape prefill_shape = {}, ggml_backend_buffer_type_t shared_fast_buft = nullptr);
    bool matches(PrefillShape shape) const { return prefill_shape == shape; }
    Schedule detach_schedule(int &out_max_nodes) {
        out_max_nodes = max_nodes;
        return std::move(owned_schedule);
    }
#ifdef QWENEDGE_HAS_METAL
    bool prepare_replay();
#endif
    bool has_round_record_control() const { return record_control != nullptr; }
    bool replayed = false;
    std::vector<int> run(int pos, int rollback, std::span<const int>, std::vector<float> *,
                         const std::function<void()> &after_hash = {}, int seed_offset = 0);
};

} // namespace qwenedge::native
