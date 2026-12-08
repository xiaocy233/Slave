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

namespace slave {
namespace {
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
    return o.resident >= 0 || o.gpu_layers < 0;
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
    State(const GenerationOptions &options, const slave_callbacks &callbacks)
        : o(options), cb(callbacks), devices(o.threads, o.gpu_layers), model(o.model),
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
            int count = model.dimensions.experts;
            int cap = o.resident >= 0 ? o.resident : std::min(count, 16);
            int work_rows = std::min(std::max(o.prefill_rows, width + 1), o.context);
            if (grow_q4_context) work_rows = std::min(work_rows, 128);
            expert_workspace_rows = work_rows;
            if (grow_q4_context || (use_kv_ssd && compact_q4)) trim_experts_above = 256;
            split = make_experts(model,
                                 model.dimensions.target_blocks(),
                                 model.dimensions.used, cap, o.expert_threads ? o.expert_threads : o.threads,
                                 work_rows, cb.place != nullptr, o.prefetch,
                                 o.cpu_expert_cap < 0 ? 8 : o.cpu_expert_cap);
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
    slave_result append(const std::string &text, int limit);
};
Session::Session(const GenerationOptions &o, const slave_callbacks &cb)
    : state(std::make_unique<State>(o, cb)) {}
Session::~Session() = default;
slave_result Session::append(const std::string &text, int max_tokens) {
    return state->append(text, max_tokens);
}
void Session::reset() { state->reset(); }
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
    const auto first = Clock::now();
    int rounds = 0, proposed = 0, accepted = 0, rollbacks = 0;
    std::vector<float> confidence;
    const bool score = devices.gpu && draft && !mtp && !cb.keep;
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
            picks = target->run(Pass::VerifyKnown, position, rollback, block, nullptr, draft.get());
            seeded_mtp = true;
        } else if (joined_round && draft_width > 0 && (!mtp || k > 0)) {
            block.resize(draft_width + 1, mtp ? anchor : mask);
            if (split) split->live_rows(int(block.size()));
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
        if (picks.empty()) picks = target->run(Pass::Verify, position, rollback, block);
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
    if (split) {
        split->stats(result);
        result.cpu_assignments -= before.cpu_assignments;
        result.gpu_assignments -= before.gpu_assignments;
        result.captured_passes -= before.captured_passes;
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
} // namespace slave
