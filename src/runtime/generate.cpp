#include "session_state.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/replay.h"
#endif
#include <algorithm>
#include <cstdio>

namespace qwenedge {
using namespace native;

void Session::State::report_memory(const char *phase) {
#ifdef QWENEDGE_HAS_METAL
    if (!o.memory_report || !devices.gpu) return;
    const size_t allocated = sm_backend_allocated_bytes(devices.fast());
    reported_metal_peak = std::max(reported_metal_peak, allocated);
    std::fprintf(stderr, "QWENEDGE_MEMORY phase=%s metal_bytes=%zu metal_peak_bytes=%zu skipped_mtp_bytes=%zu\n", phase,
                 allocated, reported_metal_peak, model.skipped_mtp_bytes);
#else
    (void)phase;
#endif
}

Session::State::~State() {
    if (target) target->wait_ple_prefetch();
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
}

void Session::State::inject_committed() {
    if (!draft || !deferred_rows) return;
    int start = position - deferred_rows;
    draft->run(mtp ? Pass::MtpSeed : Pass::Inject, start, 0,
               std::span<const int>(history).subspan(start, deferred_rows));
    deferred_rows = 0;
}

bool Session::State::reuse_small_expert_pool() const {
#ifdef QWENEDGE_HAS_METAL
    return drafter && drafter->architecture.dflash2() &&
           model.architecture.graph == native::BlockGraph::HyperConnection;
#else
    return false;
#endif
}

void Session::State::clear_history() {
    history.clear();
    sampler.reset();
    tree_history.reset();
    last_parsed = {};
    position = 0;
    rollback = 0;
    deferred_rows = 0;
    started = false;
    faulted = false;
}

void Session::State::reset_storage() {
    target->wait_ple_prefetch();
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    if (kv_ssd) {
        kv_ssd->drain();
        kv_ssd->clear();
    }
    target->reset();
    if (draft) draft->reset();
}

void Session::State::reset() {
    reset_storage();
    if (split && !(last_prefill_small && reuse_small_expert_pool()) && split->shrink_for_prefill()) release_plans();
#ifdef QWENEDGE_HAS_METAL
    if (kv_ssd && kv_ssd->metal() && kv_ssd->shrink_metal_hot_for_prefill(devices)) release_plans();
#endif
    clear_history();
}

void Session::State::reset_for_trial(int prefetch, int cpu_cap) {
    reset_storage();
    autotune = {};
    if (split) {
        split->reset_dynamic_cache();
        split->prepare_tuning_round(0, false, false, -1);
        split->set_tuning_policy(prefetch, cpu_cap, /*fixed_policy=*/true, /*tunable_graph=*/true);
    }
    clear_history();
}

Session::Session(const GenerationOptions &o, const qwenedge_callbacks &cb) : state(std::make_unique<State>(o, cb)) {
}
Session::~Session() = default;
qwenedge_result Session::append(const std::string &text, int max_tokens) {
    return state->append(text, max_tokens);
}
qwenedge_result Session::append(const std::string &text, int max_tokens, std::string_view tools_json_override,
                                std::string_view reasoning_effort_override, std::string_view role) {
    return state->append(text, max_tokens, tools_json_override, reasoning_effort_override, role);
}
void Session::reset() {
    state->reset();
}
const ParsedOutput &Session::last_output() const {
    return state->last_parsed;
}
bool Session::has_dynamic_tuning() const {
    return state->split && state->split->supports_autotune();
}
native::PolicyPair Session::active_policy() const {
    if (state->autotune.active()) return state->autotune.current_policy();
    int p = state->o.prefetch, c = state->o.cpu_expert_cap < 0 ? 8 : state->o.cpu_expert_cap;
    if (state->split) state->split->get_tuning_policy(p, c);
    return {p, c};
}
const std::vector<native::AutotuneController::AdaptationEvent> &Session::adaptation_events() const {
    return state->autotune.events();
}

Session::State::Output::Output(State &s, Clock::time_point begin, bool thinking)
    : session(s), start(begin), tracker(thinking, s.vocab.think_start_id(), s.vocab.think_end_id(),
                                        s.vocab.tool_call_start_id(), s.vocab.tool_call_end_id()) {
}

bool Session::State::Output::emit(int token) {
    if (session.vocab.stop(token)) {
        stopped_at_eos = true;
        return false;
    }
    session.history.push_back(token);
    const auto piece = session.vocab.piece(token);
    text.append(piece);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    tracker.observe(token, piece, elapsed_ms);
    const auto &cb = session.cb;
    return !cb.token || cb.token(cb.user, token, piece.data(), piece.size()) != 0;
}

qwenedge_result Session::State::append(const std::string &text, int limit, std::string_view tools_override,
                                       std::string_view effort_override, std::string_view role) {
    if (faulted) throw std::runtime_error("Session cannot resume after a failed inference");
    if (text.empty() || limit < 1 || limit > o.context)
        throw std::invalid_argument("Invalid prompt or generation limit");
    const auto modes = round_modes(split.get());
    ReasoningEffort eff = effort_override.empty() ? default_effort : parse_reasoning_effort(effort_override);
    native::ToolRegistry override_tools;
    const native::ToolRegistry *active_tools = &default_tools;
    if (!tools_override.empty()) {
        override_tools = native::parse_tools_json(tools_override);
        active_tools = &override_tools;
    }
    const bool chat_on = o.chat || !effort_override.empty() || !tools_override.empty();
    const bool think_flag = (!effort_override.empty() && eff == ReasoningEffort::Off) ? false : o.thinking;
    const bool think_on = chat_on ? resolve_thinking_enabled(eff, think_flag) : think_flag;
    auto tokens = vocab.tokenize(text, chat_on, started, think_flag, eff, active_tools, role);
    if (tokens.empty() || history.size() + tokens.size() > size_t(o.context - limit))
        throw std::runtime_error("Prompt and requested output exceed --ctx");
    faulted = true;
    const auto start = Clock::now();
    const int prompt = int(history.size() + tokens.size());
    const int resume_draft_slots = prepare_prefill(prompt, limit);
    started = true;
    history.insert(history.end(), tokens.begin(), tokens.end());
    qwenedge_result result{}, before{};
    if (split) split->stats(before);
    const auto replays_before = target->replays;
    int plans_before = target->builds, runs_before = target->runs;

    const int next = prefill(prompt, limit, modes);
    Output output(*this, start, chat_on && think_on);
    const bool active = output.emit(next);
    autotune.begin_request();
    qwenedge_result after_prefill{};
    if (split) split->stats(after_prefill);
    const auto first = Clock::now();

    if (active && int(history.size()) < prompt + limit) prepare_decode(prompt + limit, modes, resume_draft_slots);
    decode(output, prompt + limit, modes, result, active);
#ifdef QWENEDGE_HAS_METAL
    // Complete the final partial pages and surface asynchronous write errors
    // while the caller can still handle a failed request.
    if (kv_ssd && kv_ssd->metal()) kv_ssd->drain();
#endif
    auto end = Clock::now();
    autotune.end_request();
    if (split) {
        split->stats(result);
        last_decode_cpu_assignments = result.cpu_assignments - after_prefill.cpu_assignments;
        result.cpu_assignments -= before.cpu_assignments;
        result.gpu_assignments -= before.gpu_assignments;
        result.captured_passes -= before.captured_passes;
    } else {
        last_decode_cpu_assignments = 0;
    }
    result.mode = mtp     ? "mtp"
                  : draft ? (drafter && drafter->architecture.dflash2() ? "dflash2" : "dflash")
                  : width ? "lookup"
                          : "target";
    report_memory("complete");
    result.prompt_tokens = prompt;
    result.generated = int(history.size()) - prompt;
    result.captured_passes += target->replays - replays_before;
    result.target_plans = target->builds - plans_before;
    result.target_runs = target->runs - runs_before;
    result.prefill_ms = std::chrono::duration<double, std::milli>(first - start).count();
    result.decode_ms = std::chrono::duration<double, std::milli>(end - first).count();
    const bool hit_length_cap = !output.stopped_at_eos && result.generated >= limit;
    last_parsed = native::parse_assistant_output(output.text, chat_on && think_on, active_tools, hit_length_cap);
    last_parsed.ttft_ms = output.tracker.ttft_ms() > 0.0 ? output.tracker.ttft_ms() : result.prefill_ms;
    last_parsed.first_answer_ms = output.tracker.first_answer_ms();
    last_parsed.first_delta_kind = output.tracker.first_delta_kind();
    last_parsed.total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    faulted = false;
    return result;
}
qwenedge_result generate(const GenerationOptions &o, const qwenedge_callbacks &cb) {
    return Session(o, cb).append(o.prompt, o.tokens);
}

} // namespace qwenedge
