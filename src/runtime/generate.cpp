#include "options.hpp"
#ifdef SLAVE_HAS_METAL
#include "backend/metal/replay.h"
#endif
#include "graph/graph.hpp"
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
    return total && model.mapped_bytes() > free - free / 8;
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
    auto *first = model.find("blk.0.attn_norm.weight");
    if (!devices.gpu || model.architecture.graph != BlockGraph::Hybrid || !first || !first->buffer ||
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
    std::unique_ptr<Runner> target, draft;
    std::vector<int> history;
    int width, mask = -1, position = 0, rollback = 0, deferred_rows = 0;
    bool mtp = false, auto_mtp = false, started = false, faulted = false;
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
#ifdef SLAVE_HAS_METAL
        if (devices.gpu && mixed && model.dimensions.used) {
            split = make_metal_experts(model, devices.fast(), o.resident, o.threads,
                                       std::min(prefill_chunk, o.context), cb.place != nullptr);
        }
#endif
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
#ifdef SLAVE_HAS_CUDA
        if (devices.gpu && mixed && model.dimensions.used) {
            int count = model.dimensions.experts;
            int cap = o.resident >= 0 ? o.resident : std::min(count, 16);
            split = make_experts(model,
                                 model.dimensions.target_blocks(),
                                 model.dimensions.used, cap, o.threads,
                                 std::min(prefill_chunk, o.context));
        }
#endif
        target = std::make_unique<Runner>(devices, model, model, o.context, width, o.cpu_kv, cb, taps,
                                          nullptr, split.get(), mtp);
        if (draft_weights)
            draft = std::make_unique<Runner>(devices, *draft_weights, model, o.context, 0, o.cpu_kv, cb,
                                             std::span<const int>{}, &target->memory);
    }
    ~State() { if (target) target->finish_recording(); }
    void inject_committed() {
        if (!draft || !deferred_rows)
            return;
        int start = position - deferred_rows;
        draft->run(mtp ? Pass::MtpSeed : Pass::Inject, start, 0,
                   std::span<const int>(history).subspan(start, deferred_rows));
        deferred_rows = 0;
    }
    slave_result append(const std::string &text, int limit);
};
Session::Session(const GenerationOptions &o, const slave_callbacks &cb)
    : state(std::make_unique<State>(o, cb)) {}
Session::~Session() = default;
slave_result Session::append(const std::string &text, int max_tokens) {
    return state->append(text, max_tokens);
}
slave_result Session::State::append(const std::string &text, int limit) {
    using Clock = std::chrono::steady_clock;
    if (faulted)
        throw std::runtime_error("Session cannot resume after a failed inference");
    if (text.empty() || limit < 1 || limit > o.context)
        throw std::invalid_argument("Invalid prompt or generation limit");
    const bool joined_round = devices.gpu && draft && width > 0 && width < 8 && !split &&
                              resident_round(model) && !cb.keep && !cb.place && !target->memory.host_buffer &&
                              !draft->memory.host_buffer;
    const bool choose_depth = auto_mtp && joined_round;
    int mtp_depth = choose_depth ? 2 : width;
    double hits = 3, trials = 4;
    auto tokens = vocab.tokenize(text, o.chat, started);
    if (tokens.empty() || history.size() + tokens.size() > size_t(o.context - limit))
        throw std::runtime_error("Prompt and requested output exceed --ctx");
    faulted = true;
    started = true;
    history.insert(history.end(), tokens.begin(), tokens.end());
    const int prompt = int(history.size());
    slave_result result{}, before{};
    if (split)
        split->stats(before);
    const auto replays_before = target->replays;
    int plans_before = target->builds, runs_before = target->runs;
    const auto start = Clock::now();
    inject_committed();
    if (split) {
        split->live_rows(INT_MAX);
        split->place(cb, 0);
    }
    int next = -1;
    while (position < prompt) {
        auto chunk = std::span<const int>(history).subspan(position, std::min(prefill_chunk, prompt - position));
        if (joined_round && limit > 2 && position + int(chunk.size()) == prompt)
            target->start_recording(prompt, std::min(mtp_depth + 1, o.context - prompt), *draft);
        next = target->run(Pass::Prefill, position, rollback, chunk).at(0);
        if (draft)
            draft->run(mtp ? Pass::MtpSeed : Pass::Inject, position, 0, chunk);
        position += int(chunk.size());
        rollback = 0;
    }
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
        } else if (joined_round && draft_width > 0 && (!mtp || k > 0)) {
            block.resize(draft_width + 1, mtp ? anchor : mask);
            picks = target->run(Pass::Verify, position, rollback, block, nullptr, draft.get());
            if (mtp) {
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
        deferred_rows = draft && !injected ? keep : 0;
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
