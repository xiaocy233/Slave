#pragma once
#include "model/model.hpp"
#include "model/kv_format.hpp"
#include "offload/experts.hpp"
#include "offload/kv_ssd.hpp"
#include "execution_limits.hpp"
#include "dflash_tree.hpp"
#include <array>
#include <functional>
#include <map>
#include <future>
#include <span>

namespace slave::native {
struct LayerState {
    Tensor *k = nullptr, *v = nullptr, *conv = nullptr, *recurrent = nullptr, *feature = nullptr;
    Tensor *ple = nullptr, *index_keys = nullptr, *pooled_index_keys = nullptr;
    Tensor *tree_index_keys = nullptr;
    Tensor *qsa_scales = nullptr;
#if defined(SLAVE_HAS_METAL) || defined(SLAVE_HAS_CUDA)
    Tensor *updates = nullptr;
#endif
};
struct PleGraphLookup;
#ifdef SLAVE_HAS_CUDA
bool ple_needs_async_service(const PleGraphLookup &);
void service_ple_lookup(PleGraphLookup &);
void check_ple_lookup(const PleGraphLookup &);
#endif
struct Memory {
    Arena fast_arena, host_arena;
    Buffer fast_buffer, host_buffer;
    size_t planned_fast_bytes = 0;
    std::shared_ptr<QsaSsdStore> kv_ssd;
    std::vector<LayerState> layers;
    std::vector<int> token_history;
    Tensor *final_hidden = nullptr, *pending = nullptr, *chain = nullptr;
    Tensor *proposal_tiles = nullptr;
    int capacity, slots;
    // Tree verification writes raw GDN tapes that must be folded before chunked Prefill.
    bool tree_tape;
    DFlashTreeRequest tree_request{};
    DFlashTreeResult tree_result{};
#if defined(SLAVE_HAS_METAL) || defined(SLAVE_HAS_CUDA)
    Tensor *update_control = nullptr;
    int update_rows = 0, read_half = 0;
#endif
    Memory(Devices &, const Weights &, const Shape &, int capacity, int snapshots, bool host_kv,
           std::span<const int> capture, bool capture_final, const slave_callbacks &, bool is_draft,
           int prefill_rows = prefill_chunk, bool growing = false,
           std::shared_ptr<QsaSsdStore> ssd = nullptr, bool measure_only = false,
           bool tree_verification = false, QsaKvFormat kv_format = QsaKvFormat::F16);
    void copy_to(Memory &, int live_positions) const;
    void reset();
};
enum class Pass { Prefill, Verify, Propose, ProposeScored, Inject, MtpSeed, MtpFirst, MtpNext, DraftVerify, VerifyKnown, MtpPropose, MtpChain, WarmPrefill, ProposeSubset, ProposeTree, ProposeTreeSubset, VerifyTree, CommitTree };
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
#ifdef SLAVE_HAS_METAL
    std::shared_ptr<void> indirect;
#endif
    Schedule owned_schedule;
    ggml_backend_sched_t sched;
    std::vector<Tensor *> captured_features;
    const std::vector<Tensor *> *direct_features = nullptr;
    Tensor *control = nullptr, *draft_ids = nullptr, *active_rows = nullptr;
    Tensor *record_control = nullptr;
    void fill_round_control(int *, int pos, int rollback, std::span<const int>) const;
    Plan(Plan &owner, const DraftContext &draft);
    Tensor *make_mask(int sliding);
    Tensor *snapshot_index();
    Tensor *ids = nullptr, *positions = nullptr, *snapshot = nullptr, *mask = nullptr, *swa_mask = nullptr,
           *picks = nullptr, *confidence = nullptr, *seed_rows = nullptr;
    Tensor *hash_rows = nullptr, *ple_input = nullptr, *ple_table = nullptr, *prefill_scratch = nullptr;
    Buffer ple_staging;
    std::shared_ptr<PleGraphLookup> ple_graph_lookup;
    std::vector<int> ple_indices;
    std::vector<float> ple_values;
    Tensor *embedding_rows = nullptr, *embedding_indices = nullptr;
    const Tensor *embedding_source = nullptr;
    std::vector<char> embedding_values;
    std::vector<int32_t> position_values;
    std::unordered_map<Tensor *, Tensor *> ggml_q8;
    std::map<std::pair<Tensor *, Tensor *>, Tensor *> joint_outputs;
    std::vector<ggml_fp16_t> mask_values;
    Tensor *input(ggml_type, int, int = 1);
    void expand(Tensor *);
    Tensor *norm(Tensor *, Tensor *);
    Tensor *mm(Tensor *, Tensor *);
    Tensor *qwen4_pick(Tensor *);
#ifdef SLAVE_HAS_CUDA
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
    void build();
    void dflash2();
    void commit_tree();
    void check_single_split(Pass p) const;
    void inject();
    Tensor *mtp(Tensor *conditioning = nullptr);
    Tensor *mtp_tokens(const DraftContext &draft, int steps);
    void mtp_verify(const DraftContext &draft);
    void qwen4();
    Tensor *qsa(int, Tensor *);
    Tensor *qsa_head_scores(Tensor *raw, int groups, int heads, int rows);
    Tensor *qsa_select(int, Tensor *, Tensor *);
    Tensor *attention_qsa_ssd(int, Tensor *);
    Tensor *store_index_keys(int, Tensor *);
    Tensor *mix(Tensor *&, int, std::string, Tensor **, Tensor *pre_normalized = nullptr);
    Tensor *combine(Tensor *, Tensor *, Tensor *);
    Tensor *ple_embedding(Tensor *dependency, Tensor *published);
    Tensor *ple(int, Tensor *, Tensor *embedding);
    void hash(int, std::span<const int>, const std::function<void()> &after_signal = {});

  public:
    ~Plan();
    Plan(Devices &, const Weights &, const Weights &target, const Shape &, Memory &,
         const Memory *source, Experts *, Pass, int, int, const DraftContext *draft = nullptr,
         size_t *measure_bytes = nullptr, Schedule reused_sched = nullptr, bool capture_decode = false);
    Schedule detach_schedule(int &out_max_nodes) {
        out_max_nodes = max_nodes;
        return std::move(owned_schedule);
    }
    bool prepare_replay();
    bool has_round_record_control() const { return record_control != nullptr; }
    bool replayed = false;
    std::vector<int> run(int pos, int rollback, std::span<const int>, std::vector<float> *,
                         const std::function<void()> &after_hash = {}, int seed_offset = 0);
};
class Runner {
    Devices &devices;
    Weights &model, &target;
    const Memory *source;
    Experts *split;
    int bucket = 0;
    bool capture_decode = false;

  public:
    uint64_t replays = 0;
    Shape shape;
    Memory memory;

  private:
    // A separate backend owns the recording stream and workspace; both backends
    // reference the same model weights and persistent KV/recurrent buffers.
    std::unique_ptr<Devices> recording_devices;
    struct PendingRound {
        int window = 0, rows = 0;
        std::future<std::unique_ptr<Plan>> plan;
    } pending;
    // Graphs reference state buffers. Release the graphs first.
    std::map<std::pair<Pass, int>, std::unique_ptr<Plan>> plans;
    Schedule recycled_prefill_sched;
    int recycled_prefill_nodes = 0;
    std::future<void> ple_prefetch_future;
    std::vector<int> next_ple_tokens;
    int next_ple_pos = 0;
    int prefill_window_hint = 0;
    int decode_window_hint = 0;

  public:
    int builds = 0, runs = 0;
    double build_milliseconds = 0;
    ~Runner();
    void start_recording(int pos, int rows, Runner &draft);
    void finish_recording();
    void release_plans();
    void release_prefill_plans();
    void recycle_prefill_plans();
    void reset();
    void advise_ple(int pos, std::span<const int> tokens);
    void queue_ple_prefetch(int pos, std::span<const int> tokens);
    void wait_ple_prefetch();
    void set_prefill_window_hint(int hint) { prefill_window_hint = hint; }
    void set_decode_window_hint(int hint) { decode_window_hint = hint; }
    void set_experts(Experts *ex) { split = ex; }
    size_t measure_graph(Pass, int rows, Experts *ex = nullptr, Runner *proposal = nullptr);
    void commit_mtp(Runner &draft, int accepted_rows);
    void commit_tree(int pos, std::span<const int> path);
    Runner(Devices &, Weights &, Weights &, int cap, int width, bool cpu_kv, const slave_callbacks &,
           std::span<const int> taps, const Memory *source = nullptr, Experts *split = nullptr,
           bool capture_final = false, int prefill_rows = prefill_chunk, bool growing = false,
           std::shared_ptr<QsaSsdStore> kv_ssd = nullptr, bool measure_only = false,
           bool tree_verification = false, QsaKvFormat kv_format = QsaKvFormat::F16,
           bool capture_decode = false);
    std::vector<int> run(Pass, int pos, int rollback, std::span<const int>,
                         std::vector<float> *confidence = nullptr, Runner *draft = nullptr,
                         int seed_offset = 0);
};
} // namespace slave::native
