#pragma once
#include "options.hpp"
#include "sampler.hpp"
#include "graph/runner.hpp"
#include "graph/dflash_acceptance.hpp"
#include "graph/dflash_lookup.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "offload/metal/auto_plan.hpp"
#endif
#include <chrono>

namespace qwenedge {

// One conversation owns every learned selector input. Resetting the optional
// drops the index, fitted labels and lookup statistics as a single unit.
struct TreeHistory {
    native::LookupIndex index;
    native::DFlashAcceptance acceptance;
    native::LookupAcceptance lookup_acceptance;
    std::array<uint32_t, QWENEDGE_DFLASH_STOP_TOKENS> stop_tokens;
    explicit TreeHistory(const native::Vocab &vocab);
};

struct Session::State {
    native::SavedTuneProfile loaded_profile{};
    bool has_loaded_profile = false;
    GenerationOptions o;
    TargetSampler sampler;
    qwenedge_callbacks cb;
    native::Devices devices;
    native::Weights model;
    native::ExpertBudget expert_budget;
    bool mixed;
    native::Vocab vocab;
    std::unique_ptr<native::Weights> drafter;
    std::unique_ptr<native::Experts> split;
    std::shared_ptr<native::QsaSsdStore> kv_ssd;
#ifdef QWENEDGE_HAS_CUDA
    native::Arena sampling_arena;
    native::Buffer sampling_buffer;
    native::DeviceSampler device_sampler;
#endif
    std::unique_ptr<native::Runner> target, draft;
    std::vector<uint8_t> target_host_kv, draft_host_kv;
    std::vector<int> history;
    int width, mask = -1, position = 0, rollback = 0, deferred_rows = 0;
    bool mtp = false, started = false, faulted = false;
    bool last_prefill_small = false;
    bool grow_q4_context = false, compact_q4 = false;
#ifdef QWENEDGE_HAS_METAL
    bool kv_host_auto = false;
    int solved_metal_chunks = 0;
    uint64_t avg_dyn_expert_bytes = 0;
#endif
    int allocated_prefill = 0, expert_workspace_rows = 0, trim_experts_above = 0;
    bool tree_dflash = false;
    bool cuda_moe_offload = false;
    std::optional<TreeHistory> tree_history;
    native::HardwareOffloadPlan hw_plan{};
    native::AutotuneController autotune{};
    uint64_t last_decode_cpu_assignments = 0;
    ReasoningEffort default_effort = ReasoningEffort::Auto;
    native::ToolRegistry default_tools{};
    ParsedOutput last_parsed{};
    size_t reported_metal_peak = 0;

    using Clock = std::chrono::steady_clock;
    static constexpr int kDualPrefillThreshold = 256;
    static constexpr int kMtpSeedSliceRows = 256;
    struct RoundModes {
        bool q4_graph, q4_proposal, joined_mtp, joined_round, split_proposal;
    };

    // A request owns emitted bytes and timing, never the conversation's KV.
    struct Output {
        State &session;
        Clock::time_point start;
        native::AssistantDeltaTracker tracker;
        std::string text;
        bool stopped_at_eos = false;
        Output(State &, Clock::time_point, bool thinking);
        bool emit(int token);
    };

    State(const GenerationOptions &, const qwenedge_callbacks &);
    ~State();
    void configure_target();
    native::Weights *load_draft(std::vector<int> &taps);
    native::KvBudget plan_kv(const native::Weights *draft_weights);
    void configure_vocabulary(const native::Weights *draft_weights);
    void open_archive(const native::KvBudget &);
    void bind_sampler(native::Runner &, native::Runner *);
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    void create_experts(const native::MeasureExpertGraphs &, native::CodebookPlacement &);
#endif
#ifdef QWENEDGE_HAS_METAL
    native::MetalAutoPlan resolve_metal_auto_plan(const native::Weights *draft_weights);
    void configure_metal_batch(bool measure_growth, bool auto_slots);
    bool uses_mtp_chain(int steps) const;
#endif
#ifdef QWENEDGE_HAS_CUDA
    const std::shared_ptr<native::DraftExpertCache> &draft_mtp_cache() const {
        return drafter ? drafter->mtp_cache : model.mtp_cache;
    }
    bool releases_mtp_cache(int new_rows) const;
    void allocate_sampler(const native::Weights *draft_weights);
#endif

    void report_memory(const char *phase);
    int sample_row(int row, int pick);
    bool use_static_draft_subset() const;
    bool use_metal_spec_io() const;
    RoundModes round_modes(const native::Experts *) const;
    int serial_prefill_rows(bool split_active, bool q4_graph, bool query_free) const;
    native::ExpertWorkspace measure_expert_graphs(native::Experts *, std::map<std::pair<native::Pass, int>, size_t> &);
    void reserve_q4_context(int required, int prefill);
    bool reuse_small_expert_pool() const;
    void release_plans();
    bool trim_expert_workspace();
    int prepare_prefill(int prompt, int limit);
    int prefill(int prompt, int limit, const RoundModes &);
    void seed_draft(int prompt, int pos, std::span<const int> chunk, bool discard_stage);
    void prepare_decode(int end, const RoundModes &, int resume_draft_slots);
    native::Runner *tree_commit_draft() const;
    void inject_committed();
    bool verify_tree(Output &, int end, int k, Clock::time_point, qwenedge_result &);
    struct LinearRound {
        std::vector<int> block, picks;
        int live = 0;
        float base_exp_acc = 0.0f;
        bool injected = false, seeded_mtp = false;
    };
    LinearRound propose_linear(const RoundModes &, int k, int ceiling, std::span<const int> continuation,
                               std::vector<float> *confidence, int round);
    void decode(Output &, int end, const RoundModes &, qwenedge_result &, bool active);

    void clear_history();
    void reset_storage();
    void reset();
    void reset_for_trial(int prefetch, int cpu_cap);
    qwenedge_result append(const std::string &text, int limit, std::string_view tools_override = {},
                           std::string_view effort_override = {}, std::string_view role = "user");
};

} // namespace qwenedge
