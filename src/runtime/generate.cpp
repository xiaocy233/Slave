#include "options.hpp"
#ifdef SLAVE_HAS_METAL
#include "backend/metal/replay.h"
#endif
#include "graph/graph.hpp"
#ifdef SLAVE_HAS_CUDA
#include "backend/cuda/moe/gpu_moe.hpp"
#endif
#include "graph/execution_limits.hpp"
#include "draft_budget.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <iomanip>
#include <ostream>

namespace slave {
namespace {
GenerationOptions resolve_initial_options(GenerationOptions o, native::SavedTuneProfile *loaded_out,
                                          bool *has_loaded_out) {
    if (has_loaded_out) *has_loaded_out = false;
    if (!o.tune_profile.empty()) {
        native::SavedTuneProfile prof;
        std::string err;
        if (!native::load_tune_profile_json(o.tune_profile, prof, &err))
            throw std::runtime_error(err.empty() ? "Failed to load --tune-profile" : err);
        if (o.pin_layers < 0) o.pin_layers = prof.hardware.pin_layers;
        if (o.resident < 0) o.resident = prof.hardware.gpu_experts;
        if (!o.prefetch_explicit) o.prefetch = prof.selected.prefetch;
        if (!o.cpu_cap_explicit) o.cpu_expert_cap = prof.selected.cpu_cap;
        if (!o.threads_explicit && prof.hardware.threads > 0) o.threads = prof.hardware.threads;
        if (!o.expert_threads_explicit && o.expert_threads == 0 && prof.hardware.expert_threads > 0)
            o.expert_threads = prof.hardware.expert_threads;
        if (!o.mtp_tiles_explicit && o.mtp_vocab_tiles < 0 && prof.hardware.mtp_vocab_tiles > 0)
            o.mtp_vocab_tiles = prof.hardware.mtp_vocab_tiles;
        if (o.width < 0 && prof.hardware.draft_tokens > 0)
            o.width = prof.hardware.draft_tokens;
        if (loaded_out) *loaded_out = std::move(prof);
        if (has_loaded_out) *has_loaded_out = true;
    } else if (o.offline_calibration_mode && !o.threads_explicit) {
        // Reserve CPU cores for the parallel expert worker pool when backbone runs on GPU.
        if (o.gpu_layers != 0) o.threads = 1;
    }
    return o;
}
#ifdef SLAVE_HAS_METAL
constexpr int gpu_dflash_width = 2;
#else
constexpr int gpu_dflash_width = 5;
#endif
bool resident_round(const native::Weights &model) {
#ifdef SLAVE_HAS_METAL
    return model.resident_backbone && model.architecture.graph == native::BlockGraph::Hybrid;
#else
    return bool(model.gpu_moe);
#endif
}
bool split_experts(const GenerationOptions &o, const native::Weights &model, const native::Devices &devices,
                   bool place) {
#ifdef SLAVE_HAS_METAL
    if (!devices.gpu || !model.dimensions.used)
        return false;
    if (o.resident >= 0 || place)
        return true;
    if (o.gpu_layers >= 0)
        return false;
    size_t free, total;
    ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free, &total);
    return total && model.device_weight_bytes() > free - free / 8;
#else
    (void)model;
    (void)devices;
    (void)place;
    return o.offline_calibration_mode || o.resident >= 0 || o.gpu_layers < 0 || o.pin_layers >= 0;
#endif
}
native::Vocab load_target(native::Devices &devices, native::Weights &model, const GenerationOptions &o,
                          const slave_callbacks &cb, bool mixed) {
    using namespace native;
    // Tokenization tables read immutable GGUF metadata; uploads only bind tensor storage.
    auto policy = devices.gpu ? std::launch::async | std::launch::deferred : std::launch::deferred;
    auto tokenizer = std::async(policy, [&model] { return Vocab(model); });
    model.place_tensors(devices, o.gpu_layers, mixed);
    bool warm_hc = false;
#ifdef SLAVE_HAS_METAL
    warm_hc = model.architecture.graph == BlockGraph::HyperConnection && model.resident_backbone;
#endif
    auto *first = model.find(warm_hc ? "blk.0.hc_attn_norm.weight" : "blk.0.attn_norm.weight");
    if (!devices.gpu || (!warm_hc && model.architecture.graph != BlockGraph::Hybrid) || !first || !first->buffer ||
        ggml_backend_buffer_is_host(first->buffer))
        return tokenizer.get();

    try {
        // A bounded prefix exercises the prefill kernels on real weight formats.
        // Its state is released before allocating the user's KV and snapshots.
        Shape shape(model);
        shape.layers = shape.warmup_layers();
        const int window = kv_window(o.context, 1);
        const int rows = std::min(window, warmup_rows);
        Memory scratch(devices, model, shape, window, 0, o.cpu_kv || cb.host_kv != nullptr, {}, false, {}, false);
        Plan prefill(devices, model, model, shape, scratch, nullptr, nullptr, Pass::WarmPrefill, rows, window);
        prefill.run(0, 0, std::vector<int>(rows, 0), nullptr);
    } catch (const std::bad_alloc &) {
        // The real prompt can be smaller than the preparation batch.
    } catch (const std::runtime_error &) {
#ifdef SLAVE_HAS_METAL
        if (sm_backend_failed(devices.fast()))
            throw;
#endif
        // Recoverable warmup workspace failures leave the device available for append.
    }
    return tokenizer.get();
}

std::vector<int> lookup(std::span<const int> text, int width, int min_match = 1) {
    if (!width)
        return {};
    const int n = int(text.size());
    for (int length = std::min(8, n - 1); length >= min_match; --length)
        for (int end = n - 1; end >= std::max(length, n - 512); --end)
            if (std::equal(text.end() - length, text.end(), text.begin() + end - length))
                return {text.begin() + end, text.begin() + std::min(n, end + width)};
    return {};
}
} // namespace
using namespace native;
struct Session::State {
    SavedTuneProfile loaded_profile{};
    bool has_loaded_profile = false;
    GenerationOptions o;
    slave_callbacks cb;
    Devices devices;
    Weights model;
    bool mixed;
    Vocab vocab;
    std::unique_ptr<Weights> drafter;
    std::unique_ptr<Experts> split;
    std::shared_ptr<QsaSsdStore> kv_ssd;
    std::unique_ptr<Runner> target, draft;
    std::vector<int> history;
    int width, mask = -1, position = 0, rollback = 0, deferred_rows = 0;
    bool mtp = false, auto_mtp = false, started = false, faulted = false;
    bool grow_q4_context = false;
    int allocated_prefill = 0, expert_workspace_rows = 0, trim_experts_above = 0;
    Budget<16> budget;
    int budget_window = 0;
    HardwareOffloadPlan hw_plan{};
    AutotuneController autotune{};
    uint64_t last_decode_cpu_assignments = 0;
    State(const GenerationOptions &options, const slave_callbacks &callbacks)
        : o(resolve_initial_options(options, &loaded_profile, &has_loaded_profile)), cb(callbacks),
          devices(o.threads, o.gpu_layers), model(o.model),
          mixed(split_experts(o, model, devices, cb.place != nullptr)),
          vocab(load_target(devices, model, o, cb, mixed)), width(o.width < 0 ? 3 : o.width) {
        if (model.architecture.feature_draft())
            throw std::runtime_error("Expected a Qwen target checkpoint");
        // Fix target placement before loading an optional drafter. A change
        // of draft width must not move target experts between numeric backends.
        Weights *draft_weights = nullptr;
        std::vector<int> taps;
        if (!o.draft.empty()) {
            drafter = std::make_unique<Weights>(o.draft, devices, o.gpu_layers, false, true);
            draft_weights = drafter.get();
        } else if (width && model.dimensions.mtp_blocks > 0)
            draft_weights = &model;
        if (draft_weights) {
            mtp = !draft_weights->architecture.feature_draft();
            if ((mtp && &draft_weights->architecture != &model.architecture) ||
                (!mtp && !model.architecture.accepts_feature_draft()))
                throw std::runtime_error("Incompatible target and draft architectures");
            if (draft_weights->dimensions.hidden != model.dimensions.hidden)
                throw std::runtime_error("Draft hidden dimension differs from target");
            if (mtp) {
                if (draft_weights->dimensions.mtp_blocks != 1)
                    throw std::runtime_error("No compatible trained MTP head");
#ifdef SLAVE_HAS_METAL
                auto *gate = model.find(Weights::layer_name(0, "ffn_gate.weight"));
                auto_mtp = o.width < 0 && devices.gpu && resident_round(model) && !model.dimensions.used &&
                           !mixed && !o.cpu_kv && !cb.host_kv && !cb.place && !cb.keep &&
                           gate && gate->type == GGML_TYPE_Q4_K;
                if (auto_mtp) width = 6;
#endif
            } else {
                if (o.width < 0 && devices.gpu && (mixed || resident_round(model)))
                    width = gpu_dflash_width;
                taps = draft_weights->integers(draft_weights->architecture.key("target_layers"));
                mask = draft_weights->number("tokenizer.ggml.mask_token_id");
                width = std::min(width, draft_weights->number(draft_weights->architecture.key("block_size")) - 1);
                if (width < 1 || taps.empty() || mask < 0 || mask >= vocab.size())
                    throw std::runtime_error("Invalid DFlash metadata");
            }
        }

        if (!devices.gpu && o.resident > 0)
            throw std::runtime_error("--gpu-experts requires a visible GPU");
        const bool use_kv_ssd = !o.kv_ssd_dir.empty() && model.architecture.graph == BlockGraph::HyperConnection;
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
        bool compact_q4 = false;
        if (devices.gpu && mixed && model.architecture.graph == BlockGraph::HyperConnection && o.context > 512) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &available, &total);
#ifdef SLAVE_HAS_CUDA
            compact_q4 = total > 0 && total <= (size_t(10) << 30);
#else
            compact_q4 = total > 0 && total <= (size_t(16) << 30);
#endif
        }
        grow_q4_context = !use_kv_ssd && compact_q4 && !drafter && !o.cpu_kv && !cb.place && !cb.host_kv && !cb.keep;
#endif
#ifdef SLAVE_HAS_METAL
        if (devices.gpu && mixed && model.dimensions.used) {
            int work_rows = std::min(std::max(o.prefill_rows, std::max(width + 1, 16)), o.context);
            expert_workspace_rows = work_rows;
            if (grow_q4_context || (use_kv_ssd && compact_q4)) trim_experts_above = 256;
            split = make_metal_experts(model, devices.fast(), o.resident,
                                       o.expert_threads ? o.expert_threads : o.threads, work_rows,
                                       cb.place != nullptr, o.prefetch,
                                       o.cpu_expert_cap < 0 ? 0 : o.cpu_expert_cap, o.context);
        }
#endif
#ifdef SLAVE_HAS_CUDA
        if (devices.gpu && mixed && model.dimensions.used) {
            hw_plan = plan_hardware_offload(model, drafter.get(), devices, o.context, o.prefill_rows, width,
                                            o.pin_layers, o.resident,
                                            o.threads_explicit ? o.threads : 0,
                                            o.expert_threads_explicit ? o.expert_threads : o.expert_threads,
                                            o.mtp_vocab_tiles, o.cpu_kv, use_kv_ssd, o.kv_gpu_mb);
            if (o.offline_calibration_mode) {
                if (o.pin_layers < 0) o.pin_layers = hw_plan.pin_layers;
                if (o.resident < 0) o.resident = hw_plan.gpu_experts;
                if (!o.expert_threads_explicit && o.expert_threads == 0)
                    o.expert_threads = hw_plan.expert_threads;
                if (!o.mtp_tiles_explicit && o.mtp_vocab_tiles < 0 && hw_plan.mtp_vocab_tiles > 0)
                    o.mtp_vocab_tiles = hw_plan.mtp_vocab_tiles;
            }
            int count = model.dimensions.experts;
            int cap = o.resident >= 0 ? o.resident
                    : (o.pin_layers >= 0 ? hw_plan.gpu_experts : std::min(count, 16));
            hw_plan.gpu_experts = cap;
            if (o.pin_layers >= 0) hw_plan.pin_layers = o.pin_layers;
            const int eff_expert_threads = o.expert_threads ? o.expert_threads : o.threads;
            const int eff_cpu_cap = o.cpu_expert_cap < 0 ? 8 : o.cpu_expert_cap;
            hw_plan.expert_threads = eff_expert_threads;
            hw_plan.threads = o.threads;
            int work_rows = std::min(std::max(o.prefill_rows, width + 1), o.context);
            if (grow_q4_context) work_rows = std::min(work_rows, 128);
            expert_workspace_rows = work_rows;
            if (grow_q4_context || (use_kv_ssd && compact_q4)) trim_experts_above = 256;
            split = make_experts(model,
                                 model.dimensions.target_blocks(),
                                 model.dimensions.used, cap, eff_expert_threads,
                                 work_rows, cb.place != nullptr, o.prefetch,
                                 eff_cpu_cap, o.pin_layers);
            if (split && split->supports_autotune()) {
                const auto *init_costs = has_loaded_profile ? &loaded_profile.costs : nullptr;
                if (o.offline_calibration_mode) {
                    autotune.init(AutotuneController::Mode::OfflineCalibration, split.get(),
                                  {o.prefetch, eff_cpu_cap}, model.dimensions.used,
                                  eff_expert_threads, hw_plan.p_max, hw_plan.c_max, init_costs);
                } else if (!o.no_online_tune && !cb.place) {
                    autotune.init(AutotuneController::Mode::Online, split.get(),
                                  {o.prefetch, eff_cpu_cap}, model.dimensions.used,
                                  eff_expert_threads, hw_plan.p_max, hw_plan.c_max, init_costs);
                } else {
                    split->set_tuning_policy(o.prefetch, eff_cpu_cap,
                                             /*fixed_policy=*/true, /*tunable_graph=*/false);
                }
            }
        }
        model.warm_host_ple();
#endif
#ifdef SLAVE_HAS_METAL
        model.mtp_tile_width = 256;
        const auto valid_mtp_head_dim = [](int64_t d) { return d > 0 && d % 1024 == 0; };
#elif defined(SLAVE_HAS_CUDA)
        const auto valid_mtp_head_dim = [](int64_t d) { return d == 2048; };
#endif
        model.mtp_full_vocab = (o.mtp_vocab_tiles == 0);
        if (o.mtp_vocab_tiles > 0) {
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
            auto *v = model.output_weight();
            if (!devices.gpu || !mtp || width < 1 || model.architecture.graph == BlockGraph::FeatureDraft ||
                v->type != GGML_TYPE_Q6_K || !valid_mtp_head_dim(v->ne[0]) || v->ne[1] % model.mtp_tile_width ||
                o.mtp_vocab_tiles > v->ne[1] / model.mtp_tile_width)
                throw std::invalid_argument("Unsupported MTP vocabulary tile configuration");
            model.mtp_vocab_tiles = o.mtp_vocab_tiles;
#else
            throw std::invalid_argument("MTP vocabulary tiles require GPU");
#endif
        } else if (o.mtp_vocab_tiles < 0 && devices.gpu && mtp && width >= 1 &&
                   model.architecture.graph != BlockGraph::FeatureDraft) {
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
            auto *v = model.output_weight();
            if (v->type == GGML_TYPE_Q6_K && valid_mtp_head_dim(v->ne[0]) && v->ne[1] >= 49152 &&
                v->ne[1] % model.mtp_tile_width == 0 && v->buffer && !ggml_backend_buffer_is_host(v->buffer)) {
#ifdef SLAVE_HAS_METAL
                constexpr int default_tiles = 288;
#else
                constexpr int default_tiles = 256;
#endif
                model.mtp_vocab_tiles = std::min<int>(default_tiles, int(v->ne[1] / model.mtp_tile_width));
            }
#endif
        }
#ifdef SLAVE_HAS_METAL
        if (devices.gpu && model.resident_backbone && model.architecture.graph == BlockGraph::HyperConnection)
            model.minimum_graph_window = std::min(o.context, 1024);
#endif
#ifdef SLAVE_HAS_CUDA
        if (devices.gpu && mixed && o.resident != 0 && !cb.place &&
            model.architecture.graph == BlockGraph::HyperConnection)
            model.minimum_graph_window = std::min(o.context, 512);
#endif
        if (use_kv_ssd) {
            Shape target_shape(model);
            int qsa_count = 0;
            for (int i = 0; i < target_shape.layers; ++i)
                if (!target_shape.recurrent[i] && !target_shape.ratios.empty() && target_shape.ratios[i] > 0)
                    ++qsa_count;
            if (mtp && draft_weights)
                ++qsa_count;
            kv_ssd = make_qsa_ssd_store(devices, o.kv_ssd_dir, o.context, qsa_count,
                                        model.dimensions.blocks, o.kv_gpu_mb, o.kv_host_mb,
                                        std::max(o.prefill_rows, width + 1));
        }
        const int capacity = grow_q4_context ? std::min(o.context, 512) : o.context;
#ifdef SLAVE_HAS_METAL
        allocated_prefill = o.prefill_rows;
#else
        allocated_prefill = grow_q4_context ? std::min(o.prefill_rows, 128) : o.prefill_rows;
#endif
        target = std::make_unique<Runner>(devices, model, model, capacity, width, o.cpu_kv, cb, taps,
                                          nullptr, split.get(), mtp, allocated_prefill, grow_q4_context, kv_ssd);
        if (draft_weights)
            draft = std::make_unique<Runner>(devices, *draft_weights, model, capacity, 0, o.cpu_kv, cb,
                                             std::span<const int>{}, &target->memory, nullptr, false,
                                             allocated_prefill, grow_q4_context, mtp ? kv_ssd : nullptr);
#ifdef SLAVE_HAS_CUDA
        model.wait_host_ple();
#endif
    }
    void reserve_q4_context(int required, int prefill) {
        const int old = target->memory.capacity;
        const int rows = std::min(o.prefill_rows, ((prefill + 63) / 64) * 64);
        if (required <= old && rows <= allocated_prefill) {
            if (split && rows > expert_workspace_rows) {
                // Captured graphs hold concrete scratch addresses.
                ggml_backend_synchronize(devices.fast());
                target->release_plans();
                if (draft) draft->release_plans();
                split->reserve_rows(rows);
                expert_workspace_rows = rows;
            }
            return;
        }
        const int cap = std::min(o.context, std::max(old, ((required + 255) / 256) * 256));
        const int next_rows = std::max(rows, allocated_prefill);
        const bool has_draft = bool(draft);
        target->release_plans();
        if (draft) draft->release_plans();
        if (history.empty()) {
            draft.reset();
            target.reset();
        }
        auto replacement = std::make_unique<Runner>(devices, model, model, cap, width, false, cb,
                    std::span<const int>{}, nullptr, split.get(), mtp, next_rows, true);
        std::unique_ptr<Runner> proposal;
        if (has_draft)
            proposal = std::make_unique<Runner>(devices, model, model, cap, 0, false, cb,
                    std::span<const int>{}, &replacement->memory, nullptr, false, next_rows, true);
        if (!history.empty()) {
            target->memory.copy_to(replacement->memory, position);
            if (draft) draft->memory.copy_to(proposal->memory, position);
        }
        draft = std::move(proposal);
        target = std::move(replacement);
        if (split) {
            expert_workspace_rows = std::max(trim_experts_above ? rows : next_rows, width + 1);
            split->reserve_rows(expert_workspace_rows);
        }
        allocated_prefill = next_rows;
    }
    ~State() {
        if (target) target->finish_recording();
        if (devices.gpu) ggml_backend_synchronize(devices.fast());
    }
    void inject_committed() {
        if (!draft || !deferred_rows)
            return;
        int start = position - deferred_rows;
        draft->run(mtp ? Pass::MtpSeed : Pass::Inject, start, 0,
                   std::span<const int>(history).subspan(start, deferred_rows));
        deferred_rows = 0;
    }
    void reset() {
        target->finish_recording();
        if (devices.gpu)
            ggml_backend_synchronize(devices.fast());
        if (kv_ssd) {
            kv_ssd->drain();
            kv_ssd->clear();
        }
        target->reset();
        if (draft)
            draft->reset();
        history.clear();
        position = 0;
        rollback = 0;
        deferred_rows = 0;
        started = false;
        faulted = false;
        budget = {};
        budget_window = 0;
    }
    void reset_for_trial(int prefetch, int cpu_cap) {
        target->finish_recording();
        if (devices.gpu)
            ggml_backend_synchronize(devices.fast());
        if (kv_ssd) {
            kv_ssd->drain();
            kv_ssd->clear();
        }
        autotune = {};
        if (target) target->reset();
        if (draft) draft->reset();
        if (split) {
            split->reset_dynamic_cache();
            split->prepare_tuning_round(0, false, false, -1);
            split->set_tuning_policy(prefetch, cpu_cap, /*fixed_policy=*/true, /*tunable_graph=*/true);
        }
        history.clear();
        position = 0;
        rollback = 0;
        deferred_rows = 0;
        started = false;
        faulted = false;
        budget = {};
        budget_window = 0;
    }
    slave_result append(const std::string &text, int limit);
};
Session::Session(const GenerationOptions &o, const slave_callbacks &cb)
    : state(std::make_unique<State>(o, cb)) {}
Session::~Session() = default;
slave_result Session::append(const std::string &text, int max_tokens) {
    return state->append(text, max_tokens);
}
void Session::reset() { state->reset(); }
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
slave_result Session::State::append(const std::string &text, int limit) {
    using Clock = std::chrono::steady_clock;
    if (faulted)
        throw std::runtime_error("Session cannot resume after a failed inference");
    if (text.empty() || limit < 1 || limit > o.context)
        throw std::invalid_argument("Invalid prompt or generation limit");
    bool q4_graph = false, q4_proposal = false;
#ifdef SLAVE_HAS_CUDA
    if (devices.gpu && model.architecture.graph == BlockGraph::HyperConnection) {
        auto *table = model.find("per_layer_token_embd.weight");
        q4_graph = table && table->type == GGML_TYPE_IQ4_NL &&
            table->buffer && ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table);
        q4_proposal = true;
    }
#endif
    bool joined_mtp = false;
#ifdef SLAVE_HAS_CUDA
    joined_mtp = mtp && split && o.resident != 0 && !cb.place &&
                 o.resident < model.dimensions.experts &&
                 (model.architecture.graph == BlockGraph::Hybrid || q4_proposal);
#endif
    const bool joined_round = devices.gpu && draft && width > 0 && width < 8 &&
                              ((!split && resident_round(model)) || joined_mtp) &&
                              !cb.keep && !cb.place && !target->memory.host_buffer &&
                              !draft->memory.host_buffer;
    const bool choose_depth = auto_mtp && joined_round;
    const bool split_proposal = joined_mtp && joined_round && q4_proposal && (!q4_graph || (kv_ssd && o.cpu_kv));
    int mtp_depth = choose_depth ? 2 : width;
    double hits = 3, trials = 4;
    auto tokens = vocab.tokenize(text, o.chat, started, o.thinking);
    if (tokens.empty() || history.size() + tokens.size() > size_t(o.context - limit))
        throw std::runtime_error("Prompt and requested output exceed --ctx");
    faulted = true;
    const auto start = Clock::now();
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
    constexpr int kDualPrefillThreshold = 256;
    const int total_new_rows = int(history.size() + tokens.size()) - position;
#endif
#ifdef SLAVE_HAS_CUDA
    int resume_draft_slots = 0;
    if ((grow_q4_context || kv_ssd) && mtp && split && model.mtp_cache) {
        if (total_new_rows >= kDualPrefillThreshold) {
            // A prompt seeds keys and values for the draft layer but never
            // invokes its routed FFN. Give this storage to the prefill ring/graph.
            ggml_backend_synchronize(devices.fast());
            target->release_plans();
            draft->release_plans();
            resume_draft_slots = model.mtp_cache->capacity();
            model.mtp_cache->resize(0);
        }
    }
#endif
    if (grow_q4_context)
        reserve_q4_context(std::min(o.context, int(history.size() + tokens.size()) + limit + width),
                           int(history.size() + tokens.size()) - position);
    started = true;
    history.insert(history.end(), tokens.begin(), tokens.end());
    const int prompt = int(history.size());
    target->set_prefill_window_hint(prompt);
    if (draft)
        draft->set_prefill_window_hint(prompt);
    if (position < prompt) {
        const int first_len = std::min(o.prefill_rows, prompt - position);
        target->advise_ple(position, std::span<const int>(history).subspan(position, first_len));
    }
    slave_result result{}, before{};
    if (split)
        split->stats(before);
    const auto replays_before = target->replays;
    int plans_before = target->builds, runs_before = target->runs;
    inject_committed();
    if (split) {
        split->live_rows(INT_MAX);
        split->place(cb, 0);
    }
    int next = -1;
    int serial_prefill = grow_q4_context && q4_graph && split && draft ? 512 : 0;
#ifdef SLAVE_HAS_CUDA
    if (!serial_prefill && kv_ssd && q4_graph && split && draft && devices.gpu) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free_b, &total_b);
        if (free_b < (768ull << 20))
            serial_prefill = 512;
    }
#endif
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
    struct DualPrefillGuard {
        Experts *ex = nullptr;
        ggml_backend_t dev = nullptr;
        ~DualPrefillGuard() { finish(); }
        void finish() {
            if (!ex) return;
            auto *e = ex;
            ex = nullptr;
            if (dev) ggml_backend_synchronize(dev);
            e->end_prefill();
        }
    } dual_guard;
    if (split && devices.gpu && total_new_rows >= kDualPrefillThreshold) {
        ggml_backend_synchronize(devices.fast());
        target->release_prefill_plans();
        if (draft) draft->release_prefill_plans();
        split->begin_prefill(total_new_rows);
        dual_guard.ex = split.get();
        dual_guard.dev = devices.fast();
    }
#endif
    while (position < prompt) {
        const int chunk_len = std::min(o.prefill_rows, prompt - position);
        auto chunk = std::span<const int>(history).subspan(position, chunk_len);
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
        if (dual_guard.ex) {
            const int rem_after = prompt - (position + chunk_len);
            const bool seed_decode_cache =
                chunk_len >= kDualPrefillThreshold && rem_after < kDualPrefillThreshold;
            dual_guard.ex->begin_prefill_chunk(chunk_len, seed_decode_cache);
        }
#endif
        const int next_pos = position + chunk_len;
        if (next_pos < prompt) {
            const int next_len = std::min(o.prefill_rows, prompt - next_pos);
            target->queue_ple_prefetch(next_pos, std::span<const int>(history).subspan(next_pos, next_len));
        }
        const bool last_chunk = position + int(chunk.size()) == prompt;
        if (joined_round && !split && !kv_ssd && limit > 2 && last_chunk
#ifdef __APPLE__
            && int(chunk.size()) < 1024
#endif
        )
            target->start_recording(prompt, std::min(mtp_depth + 1, o.context - prompt), *draft);
        const bool discard_stage = (serial_prefill && int(chunk.size()) >= serial_prefill)
#ifdef __APPLE__
                                   || (!split && int(chunk.size()) >= 512)
#endif
            ;
        if (position > 0 && int(chunk.size()) < o.prefill_rows) {
            target->release_prefill_plans();
            if (draft) draft->release_prefill_plans();
        }
        next = target->run(Pass::Prefill, position, rollback, chunk).at(0);
        // The target conditioning states live in Memory. Once the target's
        // first-token result has returned, its activation arena can be reused.
        if (discard_stage) target->release_prefill_plans();
        if (draft) {
            draft->run(mtp ? Pass::MtpSeed : Pass::Inject, position, 0, chunk);
            if (discard_stage) {
                ggml_backend_synchronize(devices.fast());
                draft->release_prefill_plans();
            }
        }
        position += int(chunk.size());
        rollback = 0;
    }
    target->set_prefill_window_hint(0);
    if (draft)
        draft->set_prefill_window_hint(0);
    if (devices.gpu) {
        target->release_prefill_plans();
        if (draft) draft->release_prefill_plans();
    }
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
    dual_guard.finish();
#endif
    if (split && trim_experts_above && expert_workspace_rows > trim_experts_above) {
        ggml_backend_synchronize(devices.fast());
        target->release_plans();
        if (draft) draft->release_plans();
        expert_workspace_rows = std::max(width + 1, std::min(128, trim_experts_above));
        split->reserve_rows(expert_workspace_rows, true);
    } else if (q4_proposal && split && (grow_q4_context || kv_ssd)) {
        target->release_prefill_plans();
        if (draft) draft->release_prefill_plans();
    }
#ifdef SLAVE_HAS_CUDA
    if (resume_draft_slots) {
        ggml_backend_synchronize(devices.fast());
        target->release_prefill_plans();
        draft->release_prefill_plans();
        model.mtp_cache->resize(resume_draft_slots);
    }
#endif
    auto emit = [&](int token) {
        if (vocab.stop(token))
            return false;
        history.push_back(token);
        if (!cb.token)
            return true;
        auto piece = vocab.piece(token);
        return cb.token(cb.user, token, piece.data(), piece.size()) != 0;
    };
    bool active = emit(next);
    autotune.begin_request();
    slave_result after_prefill{};
    if (split) split->stats(after_prefill);
    const auto first = Clock::now();
    int rounds = 0, proposed = 0, accepted = 0, rollbacks = 0;
    std::vector<float> confidence;
    // Draft confidence truncation is intentionally disabled (tau = 0).
    const bool score = false;
    const bool adapt = score && !cb.place;
    const bool fixed = split && score && model.architecture.accepts_feature_draft();
#ifdef SLAVE_HAS_METAL
    const Tensor *mtp_norm = mtp ? (drafter ? *drafter : model).find(
                                       Weights::layer_name(draft->shape.first_layer, "hc_attn_norm.weight"))
                                 : nullptr;
    const bool metal_mtp_chain = mtp && draft->shape.hc > 1 && !draft->memory.host_buffer &&
                                 mtp_norm && mtp_norm->buffer && !ggml_backend_buffer_is_host(mtp_norm->buffer);
#endif
    constexpr float min_confidence = 0.15f;
    while (active && int(history.size()) < prompt + limit) {
        const auto round_start = Clock::now();
        inject_committed();
        if (split)
            split->place(cb, rounds + 1);
        // Verification already returns a next token for its last live row.
        // The final output position never needs a draft or another expert row.
        const int remaining = prompt + limit - int(history.size()) - 1;
        const int ceiling = std::min(width, o.context - position - 1);
        auto continuation = choose_depth && remaining > 0 ? lookup(history, ceiling, 6) : std::vector<int>{};
        const bool reuse = !continuation.empty() && int(continuation.size()) == ceiling;
        const int depth = reuse ? ceiling : mtp_depth;
        const int k = std::min(depth, remaining);
        const int draft_width = joined_round ? std::min(depth, ceiling) : k;
        const int anchor = history.back();
        bool injected = false;
        bool seeded_mtp = false;
        std::vector<int> block{anchor}, picks;
        int live = 0;
        confidence.clear();
        auto mtp_rows = [&](std::span<const int> proposals) {
            int rows = 1;
            for (int token : proposals.first(k)) {
                ++rows;
                if (vocab.stop(token)) break;
            }
            return rows;
        };
        if (reuse) {
            live = mtp_rows(continuation);
            block.insert(block.end(), continuation.begin(), continuation.end());
        } else if (split_proposal && draft_width > 0 && k > 0) {
            block.resize(draft_width + 1, anchor);
            auto guesses = target->run(Pass::MtpPropose, position, rollback, block, nullptr, draft.get());
            live = mtp_rows(guesses);
            std::copy(guesses.begin(), guesses.end(), block.begin() + 1);
            split->live_rows(int(block.size()));
            autotune.prepare_round(rounds, int(block.size()));
            picks = target->run(Pass::VerifyKnown, position, rollback, block, nullptr, draft.get());
            seeded_mtp = true;
        } else if (joined_round && draft_width > 0 && (!mtp || k > 0 || joined_mtp)) {
            block.resize(draft_width + 1, mtp ? anchor : mask);
            if (split) split->live_rows(int(block.size()));
            autotune.prepare_round(rounds, int(block.size()));
            picks = target->run(Pass::Verify, position, rollback, block, nullptr, draft.get());
            if (mtp) {
                seeded_mtp = joined_mtp;
                // The target computed every physical row. Stop tokens and the
                // output budget only shorten the logical proposal prefix.
                live = mtp_rows(picks);
            } else {
                injected = true;
                live = picks.back();
                picks.pop_back();
                if (live < 1 || live > draft_width + 1) throw std::runtime_error("Invalid GPU draft prefix");
                live = std::min(live, k + 1);
            }
            std::copy_n(picks.begin(), draft_width, block.begin() + 1);
            picks.erase(picks.begin(), picks.begin() + draft_width);
#ifdef SLAVE_HAS_METAL
        } else if (metal_mtp_chain && k > 1 && k < 8) {
            // PLE row hashes need the proposed IDs on the host, once per round.
            target->advise_ple(position, std::span<const int>(&anchor, 1));
            block.resize(k, anchor);
            auto proposals = draft->run(Pass::MtpChain, position, 0, block);
            block.resize(1);
            const int count = mtp_rows(proposals) - 1;
            block.insert(block.end(), proposals.begin(), proposals.begin() + count);
#endif
        } else if (mtp) {
            for (int i = 0; i < k; ++i) {
                auto pick = draft->run(i ? Pass::MtpNext : Pass::MtpFirst, position + i, 0,
                                       std::span<const int>(block).last(1));
                block.push_back(pick.at(0));
                if (vocab.stop(block.back()))
                    break;
            }
        } else if (draft && k > 0) {
            block.resize(draft_width + 1, mask);
            auto proposal = draft->run(score ? Pass::ProposeScored : Pass::Propose, position, 0, block,
                                       score ? &confidence : nullptr);
            std::copy(proposal.begin(), proposal.end(), block.begin() + 1);
        } else {
            auto proposal = lookup(history, k);
            block.insert(block.end(), proposal.begin(), proposal.end());
        }
        proposed += (mtp && live ? live : int(block.size())) - 1;
        if (cb.keep) {
            size_t kept = cb.keep(cb.user, position, block.data() + 1, block.size() - 1);
            if (kept >= block.size())
                throw std::runtime_error("Draft policy returned an invalid prefix");
            block.resize(kept + 1);
        } else if (!confidence.empty()) {
            size_t end = 1;
            while (end < block.size() && confidence[end - 1] >= min_confidence)
                ++end;
            if (adapt) {
                const int window = kv_window(o.context, position + k + 1);
                if (window != budget_window) {
                    budget = {};
                    budget_window = window;
                }
                end = 1 + budget.choose(confidence, end - 1);
            }
            block.resize(end);
        }
        if (!live) live = int(block.size());
        result.verified += live - 1;
        // The recurrent rollback distance counts physical rows, including the
        // causal tail skipped by resident kernels and padded CPU expert work.
        if (fixed)
            block.resize(std::min(width + 1, o.context - position), anchor);
        if (split)
            split->live_rows(live);
        const int physical = int(block.size());
        if (picks.empty()) {
            autotune.prepare_round(rounds, physical);
            picks = target->run(Pass::Verify, position, rollback, block);
        }
        auto verify_end = Clock::now();
        block.resize(live);

        ++rounds;
        int keep = 1;
        while (keep < int(block.size()) && block[keep] == picks[keep - 1]) {
            ++accepted;
            if (vocab.stop(block[keep])) {
                active = false;
                break;
            }
            active = emit(block[keep]);
            // On cancellation the last emitted token starts the next prefill,
            // just as it does when the single-token decoder stops at a callback.
            if (!active)
                break;
            ++keep;
        }
        // Only the emitted, materialized prefix survives. A bonus token stays
        // pending until the next verify or the next user turn's prefill.
        rollback = physical - keep;
        const double round_us = std::chrono::duration<double, std::micro>(verify_end - round_start).count();
        autotune.finish_round(rounds - 1, physical, keep, round_us);
        if (choose_depth && !reuse && active && live > 1) {
            // A rejection tests one prediction. Its unvisited suffix supplies
            // no evidence about the next draft. Hysteresis keeps both graphs hot.
            hits = 0.85 * hits + keep - 1;
            trials = 0.85 * trials + std::min(live - 1, keep);
            if (hits > 0.78 * trials) mtp_depth = width;
            else if (hits < 0.67 * trials) mtp_depth = 2;
        }
        if (adapt && !confidence.empty())
            budget.observe(confidence, live - 1, keep - 1,
                           std::chrono::duration<double, std::milli>(verify_end - round_start).count());
        position += keep;
        if (seeded_mtp) target->commit_mtp(*draft, keep);
        deferred_rows = draft && !injected && !seeded_mtp ? keep : 0;
        if (!active || int(history.size()) == prompt + limit)
            break;
        rollbacks += live > keep;
        active = emit(picks.at(keep - 1));
    }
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
    result.mode = mtp ? "mtp" : draft ? "dflash" : width ? "lookup" : "target";
    result.prompt_tokens = prompt;
    result.generated = int(history.size()) - prompt;
    result.rounds = rounds;
    result.proposed = proposed;
    result.accepted = accepted;
    result.rollbacks = rollbacks;
    result.captured_passes += target->replays - replays_before;
    result.target_plans = target->builds - plans_before;
    result.target_runs = target->runs - runs_before;
    result.prefill_ms = std::chrono::duration<double, std::milli>(first - start).count();
    result.decode_ms = std::chrono::duration<double, std::milli>(end - first).count();
    faulted = false;
    return result;
}
slave_result generate(const GenerationOptions &o, const slave_callbacks &cb) {
    return Session(o, cb).append(o.prompt, o.tokens);
}

native::SavedTuneProfile run_hardware_autotune(const AutotuneOptions &opts, std::ostream *log) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    GenerationOptions cal = opts.base;
    if (cal.model.empty())
        throw std::invalid_argument("--model is required for hardware-aware autotuning");
    if (cal.prompt.empty()) {
        // Default representative multi-step reasoning + algorithm design calibration prompt.
        cal.prompt =
            "Please design an in-place O(n log n) merge sort algorithm, prove its asymptotic "
            "time and space bounds step by step, and provide a complete C++20 implementation "
            "with detailed complexity analysis for cache locality on modern multi-core CPUs.";
        cal.chat = true;
    }
    const int needed_tokens = std::max(opts.calibration_tokens, opts.confirm_tokens);
    if (cal.context < needed_tokens + 256)
        cal.context = std::max(2048, needed_tokens + 512);
    cal.offline_calibration_mode = true;
    cal.no_online_tune = false;

    slave_callbacks silent_cb{};
    Session session(cal, silent_cb);
    auto &st = *session.state;

    if (!st.split || !st.split->supports_autotune()) {
        throw std::runtime_error(
            "当前模型或设备未启用 CUDA 动态专家缓存（专家已全量驻留显存或无可用 CUDA GPU），无需运行卸载调优。");
    }

    if (log) {
        const auto &hw = st.hw_plan;
        *log << "========================================================================\n";
        *log << "  Slave 硬件感知调优 (Hardware-Aware MoE Offload Autotuner, tau = 0)\n";
        *log << "========================================================================\n";
        *log << "[1/4] 硬件拓扑与显存容量感知\n";
        *log << "  GPU 设备         : " << hw.gpu_name << " (SM " << hw.cc_major << "." << hw.cc_minor
             << ", " << hw.sm_count << " SMs, 总显存 " << (hw.total_vram_bytes >> 20) << " MiB)\n";
        *log << "  主机 CPU 逻辑核  : " << hw.logical_cpu_cores << " 核 -> 主干线程 --threads "
             << st.o.threads << ", 专家并发线程 --expert-threads " << hw.expert_threads << "\n";
        *log << "  显存预算拆解     : 主干+草稿 " << (hw.backbone_vram_bytes >> 20)
             << " MiB | KV+状态(--ctx " << st.o.context << ") " << (hw.state_vram_bytes >> 20)
             << " MiB | 工作区 " << (hw.workspace_vram_bytes >> 20)
             << " MiB | 图与WDDM安全余量 " << (hw.headroom_vram_bytes >> 20) << " MiB\n";
        *log << "  自动专家缓存布局 : --pin-expert-layers " << st.o.pin_layers << " ("
             << (hw.pinned_expert_bytes >> 20) << " MiB) + --gpu-experts " << hw.gpu_experts << " / "
             << hw.experts_per_layer << " 槽/层 (" << (hw.dynamic_expert_bytes >> 20) << " MiB)\n";
        *log << "  投机解码配置     : 模式=" << (st.mtp ? "单图融合 MTP" : (st.draft ? "DFlash" : "Target"))
             << ", --draft-tokens " << st.width << ", --mtp-vocab-tiles " << st.o.mtp_vocab_tiles
             << ", 草稿截断=关闭 (tau=0)\n\n";
        log->flush();
    }

    // Stage 2: Single calibration pass collecting hardware unit costs C_0 and untruncated route trace D.
    if (log) {
        *log << "[2/4] 采集无截断路由轨迹与硬件微探针耗时 (" << opts.calibration_tokens << " tokens)...\n";
        log->flush();
    }
    const auto t_cal0 = Clock::now();
    const auto cal_res = session.append(cal.prompt, opts.calibration_tokens);
    const double cal_sec = std::chrono::duration<double>(Clock::now() - t_cal0).count();

    auto costs = st.autotune.costs();
    costs.gpu_name = st.hw_plan.gpu_name;
    costs.signature = st.o.model + "|" + st.hw_plan.gpu_name + "|pin=" + std::to_string(st.o.pin_layers) +
                      "|slots=" + std::to_string(st.hw_plan.gpu_experts) +
                      "|ethreads=" + std::to_string(st.hw_plan.expert_threads) +
                      "|width=" + std::to_string(st.width);

    if (log) {
        *log << "  采集完成: prompt=" << cal_res.prompt_tokens << " tokens, 输出=" << cal_res.generated
             << " tokens (" << st.autotune.traced_rounds() << " 连续验证轮, "
             << st.autotune.sampled_rounds() << " 硬件采样轮, 耗时 "
             << std::fixed << std::setprecision(2) << cal_sec << " s)\n";
        const int b = st.width + 1;
        *log << "  非 MoE 验证残差 (B=" << b << "): " << std::fixed << std::setprecision(1)
             << costs.get_residual_us(b) << " us/round\n";
        for (const auto &[skey, sc] : costs.shapes) {
            *log << "  量化组 [" << skey << "]: 按需DMA=" << std::fixed << std::setprecision(1)
                 << sc.get_demand_us() << " us/exp, 后台预取DMA=" << sc.get_prefetch_us()
                 << " us/exp, GPU计算=" << sc.get_gpu_us(b) << " us, CPU(1/4/8)="
                 << sc.get_cpu_us(1, costs.cpu_threads) << "/"
                 << sc.get_cpu_us(4, costs.cpu_threads) << "/"
                 << sc.get_cpu_us(8, costs.cpu_threads) << " us\n";
        }
        *log << "\n";
        log->flush();
    }

    // Stage 3: Stateful 2D (p, c) C++ cache replay search.
    const auto t_rep0 = Clock::now();
    auto ranking = st.autotune.rank_policies();
    const double replay_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_rep0).count();
    if (ranking.empty())
        throw std::runtime_error("Insufficient decode rounds recorded for stateful cache replay; increase --tokens");

    if (log) {
        const int show = opts.top_display > 0 ? std::min<int>(opts.top_display, int(ranking.size()))
                                              : int(ranking.size());
        *log << "[3/4] 有状态 C++ 专家缓存重放完成 (评估 " << ranking.size() << " 组 (p, c) 策略, 耗时 "
             << std::fixed << std::setprecision(2) << replay_ms << " ms)\n";
        *log << "  排名  预取(p)  CPU上限(c)  预测TPOT(ms)  预测吞吐(tok/s)  暴露拷贝(ms/tok)  预取次数  按需未命中  CPU分流\n";
        for (int i = 0; i < show; ++i) {
            const auto &r = ranking[i];
            *log << "  #" << std::setw(2) << (i + 1) << "   "
                 << std::setw(5) << r.policy.prefetch << "    "
                 << std::setw(8) << r.policy.cpu_cap << "    "
                 << std::setw(10) << std::fixed << std::setprecision(3) << r.predicted_tpot_ms << "    "
                 << std::setw(13) << std::fixed << std::setprecision(2) << r.predicted_tok_s << "    "
                 << std::setw(14) << std::fixed << std::setprecision(3) << r.exposed_copy_ms << "    "
                 << std::setw(6) << r.prefetch_copies << "    "
                 << std::setw(8) << r.demand_misses << "    "
                 << std::setw(6) << r.cpu_assignments << "\n";
        }
        *log << "\n";
        log->flush();
    }

    // Stage 4: In-process uninstrumented device confirmation trials on Top-K finalists + (0,0) baseline.
    SavedTuneProfile saved{};
    saved.hardware = st.hw_plan;
    saved.hardware.pin_layers = st.o.pin_layers >= 0 ? st.o.pin_layers : st.hw_plan.pin_layers;
    saved.hardware.mtp_vocab_tiles = st.model.mtp_vocab_tiles;
    saved.hardware.draft_tokens = st.width;
    saved.costs = std::move(costs);
    saved.replay_ranking = ranking;
    saved.selected = ranking.front().policy;

    if (!opts.skip_trials && opts.confirm_tokens >= 16) {
        const PolicyPair init_pol{st.o.prefetch, st.o.cpu_expert_cap < 0 ? 8 : st.o.cpu_expert_cap};
        const auto finalists = st.autotune.pick_trial_finalists(ranking, init_pol, opts.max_finalists);
        if (log) {
            *log << "[4/4] Top-" << opts.max_finalists << " 候选策略 + 基线同进程无插桩实机复验 ("
                 << finalists.size() << " 组 x " << opts.confirm_tokens << " tokens)...\n";
            log->flush();
        }
        for (size_t idx = 0; idx < finalists.size(); ++idx) {
            const auto cand = finalists[idx];
            st.reset_for_trial(cand.prefetch, cand.cpu_cap);
            const auto res = session.append(cal.prompt, opts.confirm_tokens);
            const int decode_toks = std::max(1, res.generated - 1);
            const double tpot_ms = res.decode_ms / double(decode_toks);
            const double tok_s = 1000.0 / std::max(1e-6, tpot_ms);

            PolicyEvaluation ev{};
            ev.policy = cand;
            for (const auto &r : ranking) {
                if (r.policy == cand) {
                    ev = r;
                    break;
                }
            }
            ev.measured = true;
            ev.measured_tpot_ms = tpot_ms;
            ev.measured_tok_s = tok_s;
            ev.cpu_assignments = st.last_decode_cpu_assignments;
            saved.device_trials.push_back(ev);

            if (log) {
                *log << "  试验 " << (idx + 1) << "/" << finalists.size()
                     << " (p=" << std::setw(2) << cand.prefetch << ", c=" << std::setw(2) << cand.cpu_cap << ")"
                     << " -> 实测 Decode: " << std::setw(7) << std::fixed << std::setprecision(2) << tok_s
                     << " tok/s (TPOT " << std::fixed << std::setprecision(3) << tpot_ms << " ms/tok"
                     << ", 预测 " << std::setprecision(2) << ev.predicted_tok_s << " tok/s"
                     << ", Decode CPU分流=" << st.last_decode_cpu_assignments << ")\n";
                log->flush();
            }
        }
        std::stable_sort(saved.device_trials.begin(), saved.device_trials.end(),
                         [](const PolicyEvaluation &a, const PolicyEvaluation &b) {
                             return a.measured_tpot_ms < b.measured_tpot_ms;
                         });
        if (!saved.device_trials.empty())
            saved.selected = saved.device_trials.front().policy;
    }

    if (!opts.output_path.empty()) {
        save_tune_profile_json(opts.output_path, saved);
    }

    if (log) {
        const double total_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
        *log << "\n========================================================================\n";
        *log << "  硬件感知调优完成 (总耗时 " << std::fixed << std::setprecision(2) << total_sec << " s)\n";
        *log << "  最优策略: --pin-expert-layers " << saved.hardware.pin_layers
             << " --gpu-experts " << saved.hardware.gpu_experts
             << " --expert-prefetch " << saved.selected.prefetch
             << " --cpu-expert-cap " << saved.selected.cpu_cap
             << " --threads " << saved.hardware.threads
             << " --expert-threads " << saved.hardware.expert_threads;
        if (saved.hardware.mtp_vocab_tiles > 0)
            *log << " --mtp-vocab-tiles " << saved.hardware.mtp_vocab_tiles;
        *log << "\n";
        if (!opts.output_path.empty()) {
            *log << "  已导出配置文件: " << opts.output_path << "\n";
            *log << "  直接加载运行  : slave-cli generate --model \"" << st.o.model
                 << "\" --tune-profile \"" << opts.output_path << "\" --ctx " << st.o.context
                 << " --prompt \"...\"\n";
        }
        *log << "========================================================================\n";
        log->flush();
    }
    return saved;
}
} // namespace slave
