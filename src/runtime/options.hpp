#pragma once
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include "model/chat_tools.hpp"
#include "model/kv_format.hpp"
#include "offload/autotune.hpp"
#include "qwenedge/inference.h"

namespace qwenedge {
enum class DFlashStrategy { Tree, Linear, Default };

struct SamplingOptions {
    bool greedy = true;
    double temperature = 1, top_p = 1, min_p = 0, repeat_penalty = 1;
    int top_k = 0;
    std::optional<uint64_t> seed;
    bool needs_logits() const { return !greedy || repeat_penalty != 1; }
};

struct GenerationOptions {
    SamplingOptions sampling;
    std::string model, draft, prompt, kv_ssd_dir, tune_profile, psi_weights;
    std::string reasoning_effort, tools_json;
    int tokens = 32, context = 512, threads = 8, width = -1, gpu_layers = -1, resident = -1;
    int pin_layers = -1, prefetch = 8, cpu_expert_cap = -1;
    int prefill_rows = 2048;
    bool prefill_rows_explicit = false;
    bool require_metal_batch = false; // CLI wide batches, independent of the C API's row limits
    int expert_threads = 0;
    int mtp_vocab_tiles = -1;
    float draft_min_p = 0; // optional confidence cutoff for feature drafts
    int kv_gpu_mb = QWENEDGE_KV_BUDGET_AUTO, kv_host_mb = QWENEDGE_KV_BUDGET_AUTO;
    std::optional<size_t> available_memory; // bytes available before loading model weights
    bool cpu_kv = false, chat = false, thinking = false;
    bool no_online_tune = false;
    bool memory_report = false, debug = false;
    DFlashStrategy dflash_strategy = DFlashStrategy::Default;
    QsaKvFormat kv_format = QsaKvFormat::F16;
    bool threads_explicit = false;
    bool expert_threads_explicit = false;
    bool prefetch_explicit = false;
    bool cpu_cap_explicit = false;
    bool mtp_tiles_explicit = false;
    bool offline_calibration_mode = false;
};
struct AutotuneOptions {
    GenerationOptions base;
    std::string output_path = "hardware-tune.json";
    int calibration_tokens = 192;
};
class Session {
    struct State;
    std::unique_ptr<State> state;
    friend native::SavedTuneProfile run_hardware_autotune(const AutotuneOptions &, std::ostream *);

  public:
    Session(const GenerationOptions &, const qwenedge_callbacks &);
    ~Session();
    qwenedge_result append(const std::string &text, int max_tokens);
    qwenedge_result append(const std::string &text, int max_tokens, std::string_view tools_json_override,
                        std::string_view reasoning_effort_override = {}, std::string_view role = "user");
    void reset();
    const ParsedOutput &last_output() const;
    bool has_dynamic_tuning() const;
    native::PolicyPair active_policy() const;
    const std::vector<native::AutotuneController::AdaptationEvent> &adaptation_events() const;
};
qwenedge_result generate(const GenerationOptions &options, const qwenedge_callbacks &callbacks);
native::SavedTuneProfile run_hardware_autotune(const AutotuneOptions &options, std::ostream *log = nullptr);
} // namespace qwenedge
