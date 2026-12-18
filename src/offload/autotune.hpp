#pragma once
#include "model/model.hpp"
#include "offload/experts.hpp"
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace qwenedge::native {

struct PolicyPair {
    int prefetch = 0;
    int cpu_cap = 0;
    bool operator==(const PolicyPair &o) const {
        return prefetch == o.prefetch && cpu_cap == o.cpu_cap;
    }
    bool operator!=(const PolicyPair &o) const { return !(*this == o); }
};

struct PolicyEvaluation {
    PolicyPair policy{};
    double predicted_tpot_ms = 0.0;
    double predicted_tok_s = 0.0;
    double measured_tpot_ms = 0.0;
    double measured_tok_s = 0.0;
    double exposed_copy_ms = 0.0;
    uint64_t prefetch_copies = 0;
    uint64_t demand_misses = 0;
    uint64_t cpu_assignments = 0;
    uint64_t total_assignments = 0;
    uint64_t gpu_hits = 0;
    bool measured = false;
};

struct EwmaStat {
    int count = 0;
    double value = 0.0;
    void add(double v, int max_window = 12) {
        if (!(v >= 0.0) || v > 1e9) return;
        ++count;
        const int w = std::min(count, std::max(1, max_window));
        value += (v - value) / double(w);
    }
};

struct ShapeCostModel {
    std::string key;
    uint64_t expert_bytes = 0;
    EwmaStat demand_copy_us;
    EwmaStat prefetch_copy_us;
    EwmaStat sync_us;
    EwmaStat cpu_base_us;
    EwmaStat cpu_slope_us;
    std::array<EwmaStat, kTuneMaxRows + 1> gpu_us{};
    std::array<EwmaStat, 33> cpu_exact_us{};

    double get_demand_us() const;
    double get_prefetch_us() const;
    double get_gpu_us(int rows) const;
    double get_cpu_us(int assignments, int cpu_threads) const;
    double get_sync_us() const;
};

struct DeviceCostProfile {
    std::string signature;
    std::string gpu_name;
    int cpu_threads = 1;
    std::array<EwmaStat, kTuneMaxRows + 1> residual_us{};
    std::map<std::string, ShapeCostModel> shapes;

    static std::string make_shape_key(int gate_type, int up_type, int down_type, uint64_t expert_bytes);
    double get_residual_us(int rows) const;
    ShapeCostModel &ensure_shape(const std::string &key, uint64_t expert_bytes, int threads);
    const ShapeCostModel *find_shape(const std::string &key) const;
};

struct HardwareOffloadPlan {
    std::string gpu_name;
    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t free_vram_after_backbone = 0;
    uint64_t backbone_vram_bytes = 0;
    uint64_t state_vram_bytes = 0;
    uint64_t workspace_vram_bytes = 0;
    uint64_t headroom_vram_bytes = 0;
    uint64_t pinned_expert_bytes = 0;
    uint64_t dynamic_expert_bytes = 0;
    uint64_t host_ram_available_bytes = 0;
    int logical_cpu_cores = 1;
    int total_moe_layers = 0;
    int experts_per_layer = 0;
    int top_k = 0;
    int pin_layers = 1;
    int gpu_experts = 16;
    int threads = 1;
    int expert_threads = 4;
    int draft_tokens = 3;
    int mtp_vocab_tiles = 0;
    int p_max = 8;
    int c_max = 12;
    double ssd_seq_gbps = 0.0;
    double ssd_rand_gbps = 0.0;
    double gpu_prefill_tps = 0.0;
};

struct TracedLayerRoutes {
    int16_t n_predicted = 0;
    int16_t n_actual = 0;
    std::array<uint16_t, kTuneMaxRouteIds> predicted{};
    std::array<uint16_t, kTuneMaxRouteIds> actual{};
};

struct TracedRound {
    int round_index = 0;
    int rows = 1;
    int committed_tokens = 1;
    PolicyPair executed{};
    double round_us = 0.0;
    std::vector<TracedLayerRoutes> layers;
};

struct SavedTuneProfile {
    HardwareOffloadPlan hardware{};
    PolicyPair selected{6, 8};
    DeviceCostProfile costs{};
    std::vector<PolicyEvaluation> replay_ranking;
    std::vector<PolicyEvaluation> device_trials;
};

uint64_t estimate_cuda_non_kv_vram(
    const Weights &target,
    const Weights *drafter,
    Devices &devices,
    int context,
    int prefill_rows,
    int draft_width,
    bool cpu_kv,
    bool use_kv_ssd,
    bool mixed);

HardwareOffloadPlan plan_hardware_offload(
    const Weights &target,
    const Weights *drafter,
    Devices &devices,
    int context,
    int prefill_rows,
    int draft_width,
    int requested_pin_layers,
    int requested_resident,
    int requested_threads,
    int requested_expert_threads,
    int requested_mtp_tiles,
    bool cpu_kv,
    bool use_kv_ssd,
    int kv_gpu_mb,
    std::optional<uint64_t> planned_gpu_kv_bytes = std::nullopt);

void save_tune_profile_json(const std::string &path, const SavedTuneProfile &profile);
bool load_tune_profile_json(const std::string &path, SavedTuneProfile &out, std::string *error = nullptr);

class AutotuneController {
  public:
    enum class Mode { Disabled, Online, OfflineCalibration };

    struct AdaptationEvent {
        int round = 0;
        PolicyPair from{};
        PolicyPair to{};
        double predicted_gain_pct = 0.0;
        const char *reason = "";
    };

    AutotuneController() = default;

    void init(Mode mode,
              Experts *experts,
              PolicyPair initial_policy,
              int top_k,
              int expert_threads,
              int p_max,
              int c_max,
              const DeviceCostProfile *initial_costs = nullptr);

    bool active() const { return mode_ != Mode::Disabled && experts_ != nullptr; }
    Mode mode() const { return mode_; }
    PolicyPair current_policy() const { return policy_; }
    const DeviceCostProfile &costs() const { return costs_; }
    const std::vector<AdaptationEvent> &events() const { return events_; }
    int traced_rounds() const { return int(window_.size()); }
    int sampled_rounds() const { return sampled_rounds_; }

    // Called at the start of a request (right after prefill finishes and decode cache is seeded).
    void begin_request();

    // Called right before target->run(Pass::Verify, ...) in the decode loop.
    void prepare_round(int decode_round, int physical_rows);

    // Called right after acceptance count is determined for the decode round.
    // May hot-update `policy_` and `experts_->set_tuning_policy(...)` mid-request if online rescue triggers.
    void finish_round(int decode_round, int physical_rows, int committed_tokens, double round_us);

    // Called at the end of a request (`Session::append`). Runs inter-request replay in Online mode.
    void end_request();

    // Evaluates (p, c) policies on the recorded trace window (`online_compact` uses a fast coarse+local grid).
    std::vector<PolicyEvaluation> rank_policies(int max_rounds = 0, bool online_compact = false) const;

    // Selects diverse top-K finalists + (0, 0) baseline + initial policy for device confirmation trials.
    std::vector<PolicyPair> pick_trial_finalists(const std::vector<PolicyEvaluation> &ranking,
                                                 PolicyPair baseline,
                                                 int max_finalists = 3) const;

  private:
    struct SimLayerState {
        int total = 0;
        int cap = 0;
        bool dynamic = false;
        int epoch = 0;
        std::string shape_key;
        uint64_t expert_bytes = 0;
        std::array<int32_t, 256> slots{};
        std::array<int32_t, 256> owner{};
        std::array<int32_t, 256> freq{};
        std::array<int32_t, 256> last_use{};
        std::array<int32_t, 256> last_routed{};
        std::array<int32_t, 256> pref_epoch{};
        std::vector<int32_t> ext_slots, ext_owner, ext_freq, ext_last_use, ext_last_routed, ext_pref_epoch;

        static SimLayerState from_snapshot(const LayerCacheSnapshot &s);
        void step(const uint16_t *ids, int n_ids, int rows, int limit, bool predict, int cpu_cap,
                  int &out_loads, int &out_cpu_jobs, int max_cold_rows = 1, int demand_cap = 0,
                  int *out_pref_hits = nullptr);
    };

    void learn_from_records(const TuneLayerRecord *records, int n_layers, int rows, double round_us,
                            PolicyPair executed);
    void advance_anchor_one_round(const TracedRound &oldest);
    PolicyEvaluation evaluate_single_policy(PolicyPair cand, size_t start_idx) const;
    bool try_adapt(int decode_round, size_t recent_window, double min_gain_ratio, const char *reason);
    void update_cold_policy();
    void compute_cold_policy(PolicyPair pol, int &max_cold_rows, int &demand_cap) const;

    Mode mode_ = Mode::Disabled;
    Experts *experts_ = nullptr;
    PolicyPair policy_{6, 8};
    PolicyPair round_executed_{6, 8};
    int top_k_ = 8;
    int expert_threads_ = 4;
    int p_max_ = 8;
    int c_max_ = 12;

    DeviceCostProfile costs_{};
    std::vector<SimLayerState> shape_prototypes_;
    std::vector<SimLayerState> anchor_state_;
    std::deque<TracedRound> window_;
    std::vector<AdaptationEvent> events_;

    bool has_warm_profile_ = false;
    bool round_recorded_ = false;
    bool round_sampled_ = false;
    bool force_next_sample_ = false;
    bool verify_adaptation_ = false;
    PolicyPair pre_adapt_policy_{};
    double pre_adapt_tpot_us_ = 0.0;
    double post_adapt_us_sum_ = 0.0;
    int post_adapt_tokens_ = 0;
    int post_adapt_rounds_ = 0;
    std::vector<PolicyPair> rejected_policies_;
    int burst_trace_rounds_ = 0;
    int round_slot_ = 0;
    int sampled_rounds_ = 0;
    int committed_since_sample_ = 0;
    int sample_token_interval_ = 64;
    int cooldown_rounds_ = 0;

    double baseline_round_us_ = 0.0;
    double recent_round_us_ = 0.0;
    int consecutive_slow_rounds_ = 0;
    int steady_rounds_ = 0;
};

} // namespace qwenedge::native
