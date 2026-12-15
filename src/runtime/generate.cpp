#include "performance_policy.hpp"
#include "options.hpp"
#include "sampler.hpp"
#include "ggml-cpu.h"
#include "draft_prefix.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/replay.h"
#include <unistd.h>
#endif
#include "graph/graph.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/moe/gpu_moe.hpp"
#include "backend/cuda/linear/dense.hpp"
#endif
#include "graph/execution_limits.hpp"
#include "graph/dflash_policy.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "graph/cuda_tree.hpp"
#endif
#include "graph/dflash_acceptance.hpp"
#include "graph/dflash_lookup.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <climits>
#include <cstdio>
#include <iomanip>
#include <ostream>

namespace qwenedge {
namespace {
constexpr int kDualPrefillThreshold = 256;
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
    }
    const auto eff = parse_reasoning_effort(o.reasoning_effort);
    if (!o.tools_json.empty())
        (void)native::parse_tools_json(o.tools_json);
    if (!o.reasoning_effort.empty() || !o.tools_json.empty())
        o.chat = true;
    if (o.chat)
        o.thinking = resolve_thinking_enabled(eff, o.thinking);
    return o;
}
#ifdef QWENEDGE_HAS_METAL
constexpr int gpu_dflash_width = 2;
#else
constexpr int gpu_dflash_width = 5;
#endif
bool resident_round(const native::Weights &model) {
#ifdef QWENEDGE_HAS_METAL
    return model.resident_backbone && model.architecture.graph == native::BlockGraph::Hybrid;
#else
    return bool(model.gpu_moe);
#endif
}
native::ExpertBudget initial_expert_budget(const GenerationOptions &o, const native::Weights &model,
                                          const native::Devices &devices) {
    if (o.available_memory && !devices.gpu)
        throw std::invalid_argument("--available-memory-gib requires a visible GPU");
    if (!devices.gpu) return {};
#ifdef QWENEDGE_HAS_CUDA
    // A DFlash drafter needs a budget even when expert capacity is explicit.
    if ((!model.dimensions.used || o.resident >= 0) && o.draft.empty()) return {};
    return native::cuda_expert_budget(o.available_memory);
#else
    if (!model.dimensions.used || o.resident >= 0) return {};
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free, &total);
    return native::ExpertBudget::from_device(free, total, o.available_memory);
#endif
}
#ifdef QWENEDGE_HAS_METAL
size_t estimate_metal_full_residency_bytes(const GenerationOptions &o, const native::Weights &model) {
    using namespace native;
    const size_t weights = model.device_weight_bytes() -
        (o.draft.empty() && o.width != 0 ? 0 : model.embedded_mtp_weight_bytes());
    Shape s(model);
    const int width = o.width < 0 ? 3 : o.width;
    const int slots = std::max(1, width + 1);
    const int ctx = std::max(1, o.context);
    const int rows = std::min(std::max(o.prefill_rows, slots), ctx);

    size_t state = 0;
    for (int i = 0; i < s.layers; ++i) {
        if (s.recurrent[i]) {
            const int conv_ch = s.state_dim * (2 * s.k_groups + s.v_groups);
            state += (size_t(s.state_dim) * s.state_dim * s.v_groups + 3 * size_t(conv_ch)) *
                     sizeof(float) * size_t(slots);
        } else if (!o.cpu_kv) {
            const int ratio = !s.ratios.empty() ? s.ratios[i] : 0;
            state += qsa_kv_row_bytes(s.head_dim, s.kv_heads, ratio > 0 ? o.kv_format : QsaKvFormat::F16) * size_t(ctx);
            if (ratio > 0 && s.index_dim > 0) {
                state += (size_t(ctx / ratio + 64) + 64) * size_t(s.index_dim) * sizeof(uint16_t);
            }
        }
    }
    if (o.draft.empty() && o.width != 0 && model.dimensions.mtp_blocks > 0) {
        if (!o.cpu_kv)
            state += qsa_kv_row_bytes(s.head_dim, s.kv_heads,
                !s.ratios.empty() && s.ratios.back() > 0 ? o.kv_format : QsaKvFormat::F16) * size_t(ctx);
        state += size_t(s.hidden) * std::max(1, s.hc) * size_t(rows) * sizeof(float);
    }
    state = state + state / 16; // +6.25% alignment & PLE/snapshot state margin

    // Full residency uses serial_prefill_rows = 512, but Decode plans + Prefill arena + residency page padding need:
    const size_t graphs_and_margin =
        (size_t{640} << 20) + size_t(rows) * (size_t{256} << 10) + size_t(ctx) * (size_t{12} << 10) +
        (size_t{512} << 20);
    return native::add_bytes(native::add_bytes(weights, state), graphs_and_margin);
}
#endif

bool split_experts(const GenerationOptions &o, const native::Weights &model, const native::Devices &devices,
                   bool place, const native::ExpertBudget &memory) {
#ifdef QWENEDGE_HAS_METAL
    if (!devices.gpu || !model.dimensions.used)
        return false;
    if (o.resident >= 0 || place)
        return true;
    if (o.gpu_layers >= 0)
        return false;
    if (o.available_memory) return true;
    return estimate_metal_full_residency_bytes(o, model) >
           std::min(memory.limit, native::metal_host_reclaimable_bytes(getpagesize()));
#else
    if (o.available_memory && devices.gpu && model.dimensions.used) return true;
    (void)memory;
    (void)model;
    (void)devices;
    (void)place;
    return o.offline_calibration_mode || o.resident >= 0 || o.gpu_layers < 0 || o.pin_layers >= 0;
#endif
}
native::Vocab load_target(native::Devices &devices, native::Weights &model, const GenerationOptions &o,
                          const qwenedge_callbacks &cb, bool mixed) {
    using namespace native;
    if (o.kv_format == QsaKvFormat::Q8) {
#if !defined(QWENEDGE_HAS_METAL) && !defined(QWENEDGE_HAS_CUDA)
        throw std::invalid_argument("--kv-q8 1 requires CUDA or Metal");
#else
        Shape shape(model);
        if (!devices.gpu || o.cpu_kv || cb.host_kv || cb.place || !o.kv_ssd_dir.empty())
            throw std::invalid_argument("--kv-q8 1 requires CUDA or Metal GPU KV without CPU placement or QSA KV SSD");
        if (shape.head_dim != 256 || shape.heads != 8 * shape.kv_heads ||
            std::none_of(shape.ratios.begin(), shape.ratios.end(), [](int r) { return r > 0; }))
            throw std::invalid_argument("--kv-q8 1 requires QSA with head dimension 256 and GQA 8");
#endif
    }
    std::fprintf(stderr, "QSA KV format: %s\n", o.kv_format == QsaKvFormat::Q8 ? "Q8 (INT8 + FP32 scales)" : "FP16");
    // Tokenization tables read immutable GGUF metadata; uploads only bind tensor storage.
    auto policy = devices.gpu ? std::launch::async | std::launch::deferred : std::launch::deferred;
    auto tokenizer = std::async(policy, [&model] { return Vocab(model); });
    bool compact_ple = devices.gpu && !o.kv_ssd_dir.empty();
#ifdef QWENEDGE_HAS_METAL
    compact_ple |= devices.gpu && model.architecture.graph == BlockGraph::HyperConnection &&
                   !o.cpu_kv && !cb.host_kv && !cb.place;
#endif
    model.place_tensors(devices, o.gpu_layers, mixed, false,
                        o.draft.empty() && o.width != 0 ? EmbeddedMtp::Load : EmbeddedMtp::Skip,
                        compact_ple);
    bool warm_hc = false;
#ifdef QWENEDGE_HAS_METAL
    warm_hc = model.architecture.graph == BlockGraph::HyperConnection && model.resident_backbone;
#endif
#ifdef QWENEDGE_HAS_CUDA
    warm_hc = model.architecture.graph == BlockGraph::HyperConnection;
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
        int rows = std::min(o.context, warmup_rows);
#ifdef QWENEDGE_HAS_CUDA
        // Resolve the actual long-prompt kernel shapes before accepting input.
        // Only up to four layers run; routed host experts are skipped and this
        // scratch state is destroyed before allocating the user's context.
        if (warm_hc) rows = std::min({o.context, o.prefill_rows, 2048});
#endif
        const int window = kv_window(o.context, rows);
        Memory scratch(devices, model, shape, window, 0, o.cpu_kv || cb.host_kv != nullptr, {}, false, {}, false,
                       o.prefill_rows, false, nullptr, false, false, o.kv_format);
        Plan prefill(devices, model, model, shape, scratch, nullptr, nullptr, Pass::WarmPrefill, rows, window);
        prefill.run(0, 0, std::vector<int>(rows, 0), nullptr);
    } catch (const std::bad_alloc &) {
        // The real prompt can be smaller than the preparation batch.
    } catch (const std::runtime_error &) {
#ifdef QWENEDGE_HAS_METAL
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
    TargetSampler sampler;
    qwenedge_callbacks cb;
    Devices devices;
    Weights model;
    ExpertBudget expert_budget;
    bool mixed;
    Vocab vocab;
    std::unique_ptr<Weights> drafter;
    std::unique_ptr<Experts> split;
    std::shared_ptr<QsaSsdStore> kv_ssd;
#ifdef QWENEDGE_HAS_CUDA
    Arena sampling_arena;
    Buffer sampling_buffer;
    DeviceSampler device_sampler;
#endif
    std::unique_ptr<Runner> target, draft;
    std::vector<uint8_t> target_host_kv, draft_host_kv;
    std::vector<int> history;
    int width, mask = -1, position = 0, rollback = 0, deferred_rows = 0;
    bool mtp = false, started = false, faulted = false;
    bool last_prefill_small = false;
    bool grow_q4_context = false, compact_q4 = false;
    int allocated_prefill = 0, expert_workspace_rows = 0, trim_experts_above = 0;
    bool tree_dflash = false;
    std::optional<LookupIndex> tree_lookup;
    DFlashAcceptance tree_acceptance;
    LookupAcceptance tree_lookup_acceptance;
    HardwareOffloadPlan hw_plan{};
    AutotuneController autotune{};
    uint64_t last_decode_cpu_assignments = 0;
    ReasoningEffort default_effort = ReasoningEffort::Auto;
    native::ToolRegistry default_tools{};
    ParsedOutput last_parsed{};
    size_t reported_metal_peak = 0;
    void report_memory(const char *phase) {
#ifdef QWENEDGE_HAS_METAL
        if (!o.memory_report || !devices.gpu) return;
        const size_t allocated = sm_backend_allocated_bytes(devices.fast());
        reported_metal_peak = std::max(reported_metal_peak, allocated);
        std::fprintf(stderr, "QWENEDGE_MEMORY phase=%s metal_bytes=%zu metal_peak_bytes=%zu skipped_mtp_bytes=%zu\n",
                     phase, allocated, reported_metal_peak, model.skipped_mtp_bytes);
#else
        (void)phase;
#endif
    }
    State(const GenerationOptions &options, const qwenedge_callbacks &callbacks)
        : o(resolve_initial_options(options, &loaded_profile, &has_loaded_profile)), sampler(o.sampling), cb(callbacks),
          devices(o.threads, o.gpu_layers), model(o.model),
          expert_budget(initial_expert_budget(o, model, devices)),
          mixed(split_experts(o, model, devices, cb.place != nullptr, expert_budget)),
          vocab(load_target(devices, model, o, cb, mixed)), width(o.width < 0 ? 3 : o.width),
          default_effort(parse_reasoning_effort(o.reasoning_effort)),
          default_tools(native::parse_tools_json(o.tools_json)) {
        const bool wide_ssd = o.prefill_rows > 2048 && !o.kv_ssd_dir.empty();
        if ((wide_ssd || o.require_metal_batch) && (o.prefill_rows != 4096 ||
            model.architecture.graph != BlockGraph::HyperConnection || !devices.gpu || o.cpu_kv || cb.place || cb.host_kv))
            throw std::invalid_argument("--ubatch above 2048 requires 4096 with Metal FP16 QSA");
#ifndef QWENEDGE_HAS_METAL
        if (wide_ssd || o.require_metal_batch) throw std::invalid_argument("--ubatch above 2048 requires Metal QSA");
#endif
#ifdef QWENEDGE_HAS_METAL
        if (!o.kv_ssd_dir.empty() && model.architecture.graph == BlockGraph::Hybrid &&
            o.draft.empty() && o.width < 0)
            width = 0;
#endif
        if (!o.threads_explicit && !has_loaded_profile && devices.gpu && !o.cpu_kv) {
            o.threads = 1;
            ggml_backend_cpu_set_n_threads(devices.cpu.get(), o.threads);
        }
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
        report_memory("weights");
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
            } else {
                const bool df2 = draft_weights->architecture.dflash2();
                if (df2) {
                    Shape shape(*draft_weights);
                    const int revision = draft_weights->number("dflash2.converter_revision", 0);
                    if (revision == 2) {
#ifdef QWENEDGE_HAS_CUDA
                        if (!devices.gpu || draft_weights->text("dflash2.projection_dtype") != "af4")
                            throw std::runtime_error("DFlash2 revision 2 requires CUDA AF4G64");
#else
                        throw std::runtime_error("CUDA AF4G64 draft requires a CUDA backend");
#endif
                    }
                    if ((revision != 1 && revision != 2) ||
                        draft_weights->text("dflash2.target_architecture") != model.architecture.name ||
                        draft_weights->text("dflash2.target_capture") != "next_layer_mix" ||
                        model.architecture.graph != BlockGraph::HyperConnection ||
                        draft_weights->number("dflash2.vocab_size") != vocab.size() ||
                        shape.hidden != 2048 || shape.heads != 16 || shape.kv_heads != 2 || shape.head_dim != 128 ||
                        shape.window != native::dflash2_window || !shape.draft_causal ||
                        draft_weights->number("dflash2.selector_rank") != 256 ||
                        draft_weights->number("dflash2.selector_top_k") != 16)
                        throw std::runtime_error("Incompatible Qwen4 DFlash2 checkpoint");
                    for (int tap : shape.taps) if (tap < 0 || tap + 1 >= model.dimensions.target_blocks())
                        throw std::runtime_error("DFlash2 next-layer capture is outside target layers");
                } else if (model.architecture.graph == BlockGraph::HyperConnection)
                    throw std::runtime_error("Qwen4 requires DFlash2 next-layer-mix features");
                if (o.width < 0 && devices.gpu && (mixed || resident_round(model))) {
                    width = df2 ? 7 : gpu_dflash_width;
#ifdef QWENEDGE_HAS_METAL
                    // With streamed experts, seven proposals multiply SSD
                    // misses before their acceptance is known. Four target
                    // rows reuse the deduplicated hit/miss overlap path.
                    // Keep an explicit --draft-tokens choice authoritative.
                    if (df2 && mixed && expert_budget.limit &&
                        estimate_metal_full_residency_bytes(o, model) > expert_budget.limit)
                        width = 3;
#endif
                }
                taps = draft_weights->integers(draft_weights->architecture.key("target_layers"));
                if (df2) {
                    if (o.mtp_vocab_tiles == 0 ||
                        (o.mtp_vocab_tiles > 0 && int64_t(o.mtp_vocab_tiles) * model.mtp_tile_width >= vocab.size()))
                        throw std::invalid_argument("DFlash2 requires a reduced tile count or automatic vocabulary selection");
                }
                bool use_tree = o.dflash_strategy == DFlashStrategy::Tree;
#ifdef QWENEDGE_HAS_METAL
                if (o.dflash_strategy == DFlashStrategy::Default)
                    use_tree = devices.gpu != nullptr && o.kv_ssd_dir.empty();
#endif
                if (df2 && use_tree) {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
                    if (!devices.gpu)
                        throw std::invalid_argument("DFlash tree requires GPU execution; use --dflash-strategy linear on CPU");
                    if (o.cpu_kv || cb.host_kv || cb.place)
                        throw std::invalid_argument("DFlash tree requires GPU KV and internal expert placement; use --dflash-strategy linear");
                    if (width < 1 || width > int(QWENEDGE_DFLASH_PROPOSAL_TOKENS))
                        throw std::invalid_argument("DFlash2 tree requires --draft-tokens in [1, 7]");
                    if (cb.keep)
                        throw std::invalid_argument("DFlash tree does not support a prefix-only draft callback");
#ifdef QWENEDGE_HAS_METAL
                    if (!o.kv_ssd_dir.empty() && (model.architecture.graph != BlockGraph::HyperConnection ||
                                                 o.kv_format != QsaKvFormat::F16))
#else
                    if (!o.kv_ssd_dir.empty())
#endif
                        throw std::invalid_argument("DFlash tree with SSD KV requires Metal QSA FP16");
                    tree_dflash = true;
#else
                    throw std::invalid_argument("DFlash tree requires CUDA or Metal; use --dflash-strategy linear");
#endif
                }
                mask = draft_weights->number("tokenizer.ggml.mask_token_id");
                width = std::min(width, draft_weights->number(draft_weights->architecture.key("block_size")) - 1);
                if (width < 1 || taps.empty() || mask < 0 || mask >= vocab.size())
                    throw std::runtime_error("Invalid DFlash metadata");
            }
        }

        if (!devices.gpu && o.resident > 0)
            throw std::runtime_error("--gpu-experts requires a visible GPU");
        const bool use_kv_ssd = !o.kv_ssd_dir.empty();
        if (use_kv_ssd && model.architecture.graph != BlockGraph::HyperConnection) {
#ifdef QWENEDGE_HAS_METAL
            if (model.architecture.graph != BlockGraph::Hybrid || !devices.gpu || o.cpu_kv ||
                cb.host_kv || cb.place || draft_weights || width != 0)
                throw std::invalid_argument("Hybrid SSD KV requires Metal target-only inference (--draft-tokens 0)");
#else
            throw std::invalid_argument("--kv-ssd-dir requires a QSA model");
#endif
        }
        KvBudget kv_budget{o.kv_gpu_mb, o.kv_host_mb};
        target_host_kv = kv_budget.plan(model, o.context, bool(devices.gpu), o.cpu_kv, cb, false,
                                        tree_dflash, use_kv_ssd, o.kv_format);
        if (draft_weights)
            draft_host_kv = kv_budget.plan(*draft_weights, o.context, bool(devices.gpu), o.cpu_kv, cb, true,
                                           tree_dflash, mtp && use_kv_ssd, mtp ? o.kv_format : QsaKvFormat::F16);
        const int ssd_gpu_mb = KvBudget::remaining(o.kv_gpu_mb, kv_budget.gpu_bytes);
        const int ssd_host_mb = KvBudget::remaining(o.kv_host_mb, kv_budget.host_bytes);
        if (o.debug && !target_host_kv.empty())
            std::fprintf(stderr, "QWENEDGE_DEBUG kv_gpu_layers=%d kv_host_layers=%d kv_gpu_bytes=%zu kv_host_bytes=%zu\n",
                         kv_budget.gpu_layers, kv_budget.host_layers, kv_budget.gpu_bytes, kv_budget.host_bytes);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        compact_q4 = false;
        if (devices.gpu && mixed && model.architecture.graph == BlockGraph::HyperConnection && o.context > 512) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &available, &total);
#ifdef QWENEDGE_HAS_CUDA
            compact_q4 = total > 0 && total <= (size_t(10) << 30);
#else
            compact_q4 = total > 0 && total <= (size_t(20) << 30);
#endif
        }
        grow_q4_context = !use_kv_ssd && compact_q4 && !drafter && !o.cpu_kv && !cb.place && !cb.host_kv && !cb.keep;
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && mixed && model.dimensions.used) {
            hw_plan = plan_hardware_offload(model, drafter.get(), devices, o.context, o.prefill_rows, width,
                                            o.pin_layers, o.resident,
                                            o.threads_explicit ? o.threads : 0,
                                            o.expert_threads,
                                            o.mtp_vocab_tiles, o.cpu_kv, use_kv_ssd, ssd_gpu_mb);
            if (!o.expert_threads_explicit && o.expert_threads == 0)
                o.expert_threads = hw_plan.expert_threads;
            if (o.offline_calibration_mode) {
                if (o.pin_layers < 0) o.pin_layers = hw_plan.pin_layers;
                if (o.resident < 0 && !o.available_memory) o.resident = hw_plan.gpu_experts;
                if (!o.mtp_tiles_explicit && o.mtp_vocab_tiles < 0 && hw_plan.mtp_vocab_tiles > 0)
                    o.mtp_vocab_tiles = hw_plan.mtp_vocab_tiles;
            }
        }
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        CodebookPlacement codebooks;
#ifdef QWENEDGE_HAS_CUDA
        if (drafter && drafter->mapped_dflash_codebooks) {
            codebooks.bytes = drafter->dflash_codebook_device_bytes(devices);
            codebooks.host_read_bytes = selector_codebook_traffic(width,
                drafter->number("dflash2.selector_top_k"),
                ggml_row_size(GGML_TYPE_BF16, drafter->number("dflash2.selector_rank")));
            codebooks.verify_rows = width + 1;
        }
#endif
        auto make_split = [&](const MeasureExpertGraphs &measure) {
            const bool staging = o.context >= kDualPrefillThreshold;
#ifdef QWENEDGE_HAS_METAL
            int work_rows = std::min(std::max(o.prefill_rows, std::max(width + 1, 16)), o.context);
            expert_workspace_rows = work_rows;
            if (grow_q4_context || (use_kv_ssd && compact_q4)) trim_experts_above = 256;
            split = make_metal_experts(model, devices.fast(), o.resident,
                                       o.expert_threads ? o.expert_threads : o.threads, work_rows,
                                       cb.place != nullptr, o.prefetch,
                                       o.cpu_expert_cap < 0 ? 0 : o.cpu_expert_cap,
                                       staging && o.prefill_rows >= metal_min_staged_rows, measure, expert_budget,
                                       model.architecture.graph == BlockGraph::HyperConnection &&
                                           (use_kv_ssd || (!o.cpu_kv && !cb.place && !cb.host_kv)));
#else
            const int eff_expert_threads = o.expert_threads ? o.expert_threads : o.threads;
            const int eff_cpu_cap = o.cpu_expert_cap < 0 ? 8 : o.cpu_expert_cap;
            hw_plan.expert_threads = eff_expert_threads;
            hw_plan.threads = o.threads;
            if (o.pin_layers >= 0) hw_plan.pin_layers = o.pin_layers;
            int req_resident = o.resident;
            if (req_resident < 0 && o.pin_layers >= 0 && !o.available_memory)
                req_resident = hw_plan.gpu_experts;
            int work_rows = std::min(std::max(o.prefill_rows, width + 1), o.context);
            if (grow_q4_context) work_rows = std::min(work_rows, 128);
            expert_workspace_rows = work_rows;
            if (grow_q4_context || (use_kv_ssd && compact_q4) ||
                (compact_q4 && drafter && drafter->architecture.dflash2())) trim_experts_above = 256;
            // A short append can retain any workspace up to the trim threshold.
            const int peak_rows = std::min(o.prefill_rows, o.context);
            const int decode_rows = trim_experts_above ? std::max(width + 1, std::min(peak_rows, trim_experts_above))
                                                       : std::max(work_rows, peak_rows);
            split = make_experts(model,
                                 model.dimensions.target_blocks(),
                                 model.dimensions.used, req_resident, eff_expert_threads,
                                 work_rows, cb.place != nullptr, o.prefetch,
                                 eff_cpu_cap,
                                 peak_rows, decode_rows, staging, measure, expert_budget, o.pin_layers,
                                 codebooks.bytes ? &codebooks : nullptr);
            if (split) hw_plan.gpu_experts = split->resident_slots();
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
#endif
        };
#ifdef QWENEDGE_HAS_CUDA
        const bool auto_slots = devices.gpu && mixed && model.dimensions.used &&
                                o.resident < 0 && (o.pin_layers < 0 || bool(o.available_memory));
#else
        const bool auto_slots = devices.gpu && mixed && model.dimensions.used && o.resident < 0;
#endif
        const bool plan_codebooks = codebooks.bytes != 0;
        if (devices.gpu && mixed && model.dimensions.used && !auto_slots && !plan_codebooks) make_split({});
#else
        constexpr bool auto_slots = false;
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu) model.warm_host_ple();
#endif
#ifdef QWENEDGE_HAS_METAL
        model.mtp_tile_width = 256;
        const auto valid_mtp_head_dim = [](int64_t d) { return d > 0 && d % 1024 == 0; };
#elif defined(QWENEDGE_HAS_CUDA)
        const auto valid_mtp_head_dim = [](int64_t d) { return d == 2048; };
#endif
        model.mtp_full_vocab = (o.mtp_vocab_tiles == 0);
        bool tiled_draft = mtp;
#ifdef QWENEDGE_HAS_CUDA
        tiled_draft = tiled_draft || (draft_weights && draft_weights->architecture.dflash2());
#endif
        if (o.mtp_vocab_tiles > 0) {
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
            auto *v = model.output_weight();
            if (!devices.gpu || !tiled_draft || width < 1 || model.architecture.graph == BlockGraph::FeatureDraft ||
                v->type != GGML_TYPE_Q6_K || !valid_mtp_head_dim(v->ne[0]) || v->ne[1] % model.mtp_tile_width ||
                o.mtp_vocab_tiles > v->ne[1] / model.mtp_tile_width)
                throw std::invalid_argument("Unsupported MTP vocabulary tile configuration");
            model.mtp_vocab_tiles = o.mtp_vocab_tiles;
#else
            throw std::invalid_argument("MTP vocabulary tiles require GPU");
#endif
        } else if (o.mtp_vocab_tiles < 0 && devices.gpu && tiled_draft && width >= 1 &&
                   model.architecture.graph != BlockGraph::FeatureDraft) {
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
            auto *v = model.output_weight();
            if (v->type == GGML_TYPE_Q6_K && valid_mtp_head_dim(v->ne[0]) && v->ne[1] >= 49152 &&
                v->ne[1] % model.mtp_tile_width == 0 && v->buffer && !ggml_backend_buffer_is_host(v->buffer)) {
#ifdef QWENEDGE_HAS_METAL
                constexpr int default_tiles = 288;
#else
                constexpr int default_tiles = 256;
#endif
                model.mtp_vocab_tiles = std::min<int>(default_tiles, int(v->ne[1] / model.mtp_tile_width));
            }
#endif
        }
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && model.resident_backbone && model.architecture.graph == BlockGraph::HyperConnection)
            model.minimum_graph_window = std::min(o.context, 1024);
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && mixed && o.resident != 0 && !cb.place &&
            model.architecture.graph == BlockGraph::HyperConnection)
            model.minimum_graph_window = std::min(o.context, 512);
#endif
        if (use_kv_ssd) {
            Shape target_shape(model);
            int qsa_count = 0;
            for (int i = 0; i < target_shape.layers; ++i)
                if (!target_shape.recurrent[i] && (model.architecture.graph == BlockGraph::Hybrid ||
                                                   (!target_shape.ratios.empty() && target_shape.ratios[i] > 0)))
                    ++qsa_count;
            if (mtp && draft_weights)
                ++qsa_count;
            kv_ssd = make_qsa_ssd_store(devices, o.kv_ssd_dir, o.context, qsa_count,
                                        model.dimensions.blocks, ssd_gpu_mb, ssd_host_mb,
                                        std::max(o.prefill_rows, width + 1));
        }
#ifdef QWENEDGE_HAS_METAL
        const int capacity = grow_q4_context ? std::min(o.context, 4608) : o.context;
        allocated_prefill = o.prefill_rows;
#else
        const int capacity = grow_q4_context ? std::min(o.context, 512) : o.context;
        allocated_prefill = grow_q4_context ? std::min(o.prefill_rows, 128) : o.prefill_rows;
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && o.sampling.needs_logits()) {
            sampling_arena = arena(ggml_tensor_overhead());
            auto &in = device_sampler.input;
            in.vocab = vocab.size();
            in.temperature = o.sampling.greedy ? 1 : o.sampling.temperature;
            in.top_k = o.sampling.greedy ? 1 : o.sampling.top_k;
            in.top_p = o.sampling.top_p;
            in.min_p = o.sampling.min_p;
            in.repeat_penalty = o.sampling.repeat_penalty;
            device_sampler.rejection = !o.sampling.greedy && !tree_dflash && !cb.keep &&
                (mtp || (draft_weights && draft_weights->architecture.dflash2()));
            device_sampler.probabilities = ggml_new_tensor_1d(sampling_arena.get(), GGML_TYPE_I8,
                                                               sample_rows * sizeof(SparseProposal));
            sampling_buffer.reset(ggml_backend_alloc_ctx_tensors(sampling_arena.get(), devices.fast()));
            if (!sampling_buffer) throw std::bad_alloc();
            if (o.debug)
                std::fprintf(stderr, "QWENEDGE_DEBUG sampler=cuda verification=%s\n",
                             device_sampler.rejection ? "rejection" : "target");
        }
#endif
        auto create_runners = [&](int ctx, int rows, bool measure_only = false) {
            const bool capture_decode = draft_weights && draft_weights->architecture.dflash2();
            target = std::make_unique<Runner>(devices, model, model, ctx, width, o.cpu_kv, cb, taps,
                                              nullptr, split.get(), mtp, rows, grow_q4_context, kv_ssd,
                                              measure_only, tree_dflash, o.kv_format, capture_decode, target_host_kv);
            if (draft_weights)
                draft = std::make_unique<Runner>(devices, *draft_weights, model, ctx, 0, o.cpu_kv, cb,
                                                 std::span<const int>{}, &target->memory, nullptr, false,
                                                 rows, grow_q4_context, mtp ? kv_ssd : nullptr, measure_only, false,
                                                 mtp ? o.kv_format : QsaKvFormat::F16, capture_decode, draft_host_kv);
            bind_sampler(*target, draft.get());
        };
        const bool measure_growth = auto_slots && (capacity != o.context || allocated_prefill != o.prefill_rows);
        create_runners(auto_slots ? o.context : capacity, auto_slots ? o.prefill_rows : allocated_prefill, measure_growth);
#ifdef QWENEDGE_HAS_METAL
        const bool resident_qsa = !kv_ssd && model.architecture.graph == BlockGraph::HyperConnection &&
                                  o.kv_format == QsaKvFormat::F16 && o.context > target->shape.index_budget &&
                                  o.prefill_rows <= 4096 &&
                                  std::none_of(target_host_kv.begin(), target_host_kv.end(), [](auto host) { return host; });
        if ((resident_qsa || (kv_ssd && !measure_growth)) && devices.gpu && !target->memory.host_buffer &&
            !mtp && !cb.place && !o.cpu_kv && !cb.host_kv && width < 8 && (!draft || drafter->architecture.dflash2())) {
            const auto &s = target->shape;
            bool supported = s.head_dim == 256 && s.heads == s.kv_heads * 8 && s.index_dim == 128 &&
                             s.index_budget == 2048 && !s.ratios.empty() && s.swa.empty();
            for (int i = 0; supported && i < s.layers; ++i)
                if (!s.recurrent[i] && s.ratios[i + s.first_layer] != 4) supported = false;
            if (model.architecture.graph == BlockGraph::Hybrid) {
                if (s.head_dim != 256 || s.kv_heads % 2 || !s.swa.empty())
                    throw std::invalid_argument(
                        "Hybrid Metal SSD KV requires full attention with 256-wide heads and even KV head count");
                supported = true;
            }
            if (supported) {
                const int step = std::min(o.context, o.prefill_rows);
                int chunks = 1;
                if (step >= kDualPrefillThreshold && step <= 4096 && (!draft || step >= draft->shape.window - 1) &&
                    (kv_ssd || step >= s.index_budget)) {
                    size_t allowance = expert_budget.limit ? expert_budget.limit : o.available_memory.value_or(0);
                    if (!allowance) {
                        size_t physical = 0;
                        ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &allowance, &physical);
                    }
                    // A fixed resident context can already occupy several GB.
                    // Size the group from the remaining allowance. The expert
                    // planner will measure this exact graph before sizing slots.
                    size_t workspace = allowance;
                    if (resident_qsa) {
                        const auto &mem = target->memory;
                        const size_t state = mem.planned_fast_bytes ? mem.planned_fast_bytes :
                                             ggml_backend_buffer_get_size(mem.fast_buffer.get());
                        workspace -= std::min(workspace, state);
                    }
                    chunks = std::min(o.context / step, workspace >= 10'000'000'000ull ? 4
                                                       : workspace >= 6'000'000'000ull ? 2
                                                                                       : 1);
                    if (step > 2048 && allowance < 14'000'000'000ull) chunks = std::min(chunks, 2);
                }
                target->memory.metal_batch = {step, step * chunks};
                if (kv_ssd) kv_ssd->enable_metal(devices, width + 1);
                // Shared hot buffers are already charged to Metal. Reserve
                // writeback, host staging and the grouped graph's CPU metadata.
                if (auto_slots && kv_ssd) {
                    size_t reserve = size_t(256) << 20;
                    // Leave the freed feature pages available to the filesystem.
                    // Do not grow either expert pool at the expense of KV reads.
                    if (wide_ssd && draft_weights && draft_weights->architecture.dflash2()) {
                        const int rows = std::min(o.context, o.prefill_rows);
                        for (int i : taps) {
                            const auto *f = target->memory.layers.at(i).feature;
                            reserve += size_t(feature_row_start(rows, int(f->ne[1]))) * f->nb[1];
                        }
                    }
                    expert_budget.limit -= std::min(expert_budget.limit, reserve);
                }
            }
        }
        if (tree_dflash && kv_ssd && !kv_ssd->metal())
            throw std::invalid_argument("DFlash tree requires the Metal QSA SSD graph");
        if ((wide_ssd || o.require_metal_batch) && !target->memory.metal_batch)
            throw std::invalid_argument("Wide prefill requires the Metal FP16 QSA graph with DFlash2 or no draft");
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        if (auto_slots || (plan_codebooks && mixed && model.dimensions.used)) {
            const size_t available = o.available_memory.value_or(expert_budget.initial_free);
            std::fprintf(stderr, "Expert budget source=%s available=%zu reserve=%zu limit=%zu free_at_start=%zu physical=%zu (bytes)\n",
                         o.available_memory ? "cli" : "device", available, available - expert_budget.limit, expert_budget.limit,
                         expert_budget.initial_free, expert_budget.physical);
            std::map<std::pair<Pass, int>, size_t> draft_sizes;
            make_split([&](Experts &ex) { return measure_expert_graphs(&ex, draft_sizes); });
            if (measure_growth) {
#ifdef QWENEDGE_HAS_METAL
                const auto batch = target->memory.metal_batch;
#endif
                draft.reset();
                target.reset();
                create_runners(capacity, allocated_prefill);
#ifdef QWENEDGE_HAS_METAL
                target->memory.metal_batch = batch;
#endif
            } else {
                target->set_experts(split.get());
            }
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (plan_codebooks) {
            if (!split) {
                std::map<std::pair<Pass, int>, size_t> draft_sizes;
                auto graphs = measure_expert_graphs(nullptr, draft_sizes);
                graphs.committed = std::max(graphs.weights + graphs.state - graphs.unallocated_state,
                    expert_budget.committed(cuda_expert_budget({}).initial_free));
                codebooks.device = expert_peaks(graphs, {codebooks.bytes, 0}).maximum() <= expert_budget.limit;
            }
            // Allocation can still fall back to mapped codebooks if available memory has changed.
            if (codebooks.device && !drafter->place_dflash_codebooks_on_device(devices))
                std::fputs("DFlash device allocation failed, using mapped codebooks.\n", stderr);
        }
        model.wait_host_ple();
#endif
        if (o.debug) {
            std::fprintf(stderr, "QWENEDGE_DEBUG backend=%s ctx=%d ubatch=%d threads=%d expert_threads=%d "
                         "draft=%s proposals=%d tiles=%d kv=%s greedy=%d repeat_penalty=%g\n",
                         ggml_backend_name(devices.fast()), o.context, o.prefill_rows, o.threads,
                         o.expert_threads > 0 ? o.expert_threads : o.threads,
                         !width ? "none" : mtp ? "mtp" : tree_dflash ? "tree" : draft ? "linear" : "lookup",
                         width, model.mtp_vocab_tiles, o.kv_format == QsaKvFormat::Q8 ? "q8" : "fp16",
                         int(o.sampling.greedy), o.sampling.repeat_penalty);
            if (!o.sampling.greedy)
                std::fprintf(stderr, "QWENEDGE_DEBUG seed=%llu temperature=%g top_k=%d top_p=%g min_p=%g\n",
                             static_cast<unsigned long long>(sampler.seed()), o.sampling.temperature,
                             o.sampling.top_k, o.sampling.top_p, o.sampling.min_p);
        }
        report_memory("ready");
    }
    void bind_sampler(Runner &main, Runner *proposal) {
        main.memory.sample_target = o.sampling.needs_logits();
#ifdef QWENEDGE_HAS_CUDA
        if (sampling_buffer) {
            main.memory.sampler = &device_sampler;
            if (proposal && device_sampler.rejection) proposal->memory.sampler = &device_sampler;
        }
#else
        (void)proposal;
#endif
    }
    int sample_row(int row, int pick) {
#ifdef QWENEDGE_HAS_CUDA
        if (sampling_buffer) {
            if (pick < 0 || pick >= vocab.size()) throw std::runtime_error("Invalid CUDA sample");
            sampler.consume();
            return pick;
        }
#else
        (void)pick;
#endif
        const size_t size = size_t(model.output_weight()->ne[1]);
        const auto logits = std::span<const float>(target->memory.logits);
        if (row < 0 || (size_t(row) + 1) * size > logits.size())
            throw std::runtime_error("Missing target logits for verification row");
        return sampler.draw(logits.subspan(size_t(row) * size, std::min(size, size_t(vocab.size()))), history);
    }
    bool use_static_draft_subset() const {
#ifdef QWENEDGE_HAS_CUDA
        // The CUDA head uses target-selected tiles or the full vocabulary.
        if (devices.gpu) return false;
#endif
        return drafter && drafter->architecture.dflash2() &&
               vocab.size() == native::DFlashVocabulary::vocabulary;
    }
    struct RoundModes {
        bool q4_graph, q4_proposal, joined_mtp, joined_round, split_proposal;
    };
    RoundModes round_modes(const Experts *experts) const {
        const bool split_active = experts != nullptr;
        bool q4_graph = false, q4_proposal = false;
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && model.architecture.graph == BlockGraph::HyperConnection) {
            auto *table = model.find("per_layer_token_embd.weight");
            q4_graph = table && table->type == GGML_TYPE_IQ4_NL &&
                table->buffer && ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table);
            q4_proposal = true;
        }
#endif
        bool joined_mtp = false;
#ifdef QWENEDGE_HAS_CUDA
        joined_mtp = mtp && split_active && experts->resident_slots() > 0 && !cb.place &&
                     experts->resident_slots() < model.dimensions.experts &&
                     (model.architecture.graph == BlockGraph::Hybrid || q4_proposal);
#endif
        const bool joined_dflash2 = !tree_dflash && drafter && drafter->architecture.dflash2() && split_active &&
                                   q4_graph && o.draft_min_p == 0;
        const bool joined_round = !o.sampling.needs_logits() && devices.gpu && draft && width > 0 && width < 8 &&
                                  ((!split_active && resident_round(model) && !(drafter && drafter->architecture.dflash2())) ||
                                   joined_mtp || joined_dflash2) &&
                                  !cb.keep && !cb.place && !target->memory.host_buffer &&
                                  !draft->memory.host_buffer;
        const bool split_proposal = joined_mtp && joined_round && q4_proposal && (!q4_graph || (kv_ssd && o.cpu_kv));
        return {q4_graph, q4_proposal, joined_mtp, joined_round, split_proposal};
    }
#ifdef QWENEDGE_HAS_METAL
    bool uses_mtp_chain(int steps) const {
        if (!mtp || steps < 2 || steps >= 8 || draft->shape.hc <= 1 || draft->memory.host_buffer) return false;
        auto *norm = (drafter ? *drafter : model).find(
            Weights::layer_name(draft->shape.first_layer, "hc_attn_norm.weight"));
        return norm && norm->buffer && !ggml_backend_buffer_is_host(norm->buffer);
    }
#endif
    int serial_prefill_rows(bool split_active, bool q4_graph, bool query_free) const {
#ifdef QWENEDGE_HAS_METAL
        if (!split_active || (expert_budget.limit > 0 && expert_budget.limit < (size_t{7} << 30))) return 512;
#elif defined(QWENEDGE_HAS_CUDA)
        if (split_active && q4_graph && draft) {
            if (grow_q4_context || (compact_q4 && drafter && drafter->architecture.dflash2())) return 512;
            if (kv_ssd && query_free) {
                size_t available = 0, total = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &available, &total);
                if (available < (768ull << 20)) return 512;
            }
        }
#endif
        return 0;
    }
#ifdef QWENEDGE_HAS_CUDA
    bool releases_mtp_cache(int new_rows) const {
        return new_rows >= kDualPrefillThreshold && (grow_q4_context || kv_ssd) && mtp && model.mtp_cache;
    }
#endif
    ExpertWorkspace measure_expert_graphs(Experts *ex, std::map<std::pair<Pass, int>, size_t> &draft_sizes) {
        const int rows = std::min(o.prefill_rows, o.context);
        auto draft_bytes = [&](Pass p, int n) {
            const auto key = std::pair{p, n};
            if (auto it = draft_sizes.find(key); it != draft_sizes.end()) return it->second;
            return draft_sizes.emplace(key, draft->measure_graph(p, n)).first->second;
        };
        ExpertWorkspace bytes;
        bytes.weights = model.allocated_device_bytes() + (drafter ? drafter->allocated_device_bytes() : 0);
        const auto modes = round_modes(ex);
        constexpr int kMtpSeedSliceRows = 256;
        auto prefill_graph = [&](int n) {
            const size_t target_bytes = target->measure_graph(Pass::Prefill, n, ex);
            if (!draft) return target_bytes;
            const auto seed = mtp ? Pass::MtpSeed : Pass::Inject;
            const auto seed_bytes = draft_bytes(seed, mtp ? std::min(n, kMtpSeedSliceRows) : n);
            const int serial = serial_prefill_rows(ex != nullptr, modes.q4_graph, false);
            if (serial && n >= serial) {
                // A short final chunk can retain both arenas even when full chunks release each in turn.
                auto tail = target->measure_graph(Pass::Prefill, serial - 1, ex) + draft_bytes(seed, serial - 1);
                return std::max({target_bytes, seed_bytes, tail});
            }
            return add_bytes(target_bytes, seed_bytes);
        };
        bytes.prefill = prefill_graph(rows);
#ifdef QWENEDGE_HAS_METAL
        const auto &batch = target->memory.metal_batch;
        if (batch.group_rows > rows) {
            size_t grouped = target->measure_graph(Pass::Prefill, batch.group_rows, ex);
            if (draft && !serial_prefill_rows(ex != nullptr, modes.q4_graph, false))
                grouped = add_bytes(grouped, draft_bytes(Pass::Inject, rows));
            bytes.prefill = std::max(bytes.prefill, grouped);
        }
#endif
        // Runner caches one plan per pass and physical row count within a KV window.
        const int verify_rows = std::min(width + 1, o.context);
        size_t cached_seed = 0;
        for (int n = 1; n <= verify_rows; ++n) {
            if (tree_dflash) {
                // Short tails use smaller trees. Only the final anchor can
                // reach normal verification without a proposal.
                bytes.decode += target->measure_graph(Pass::VerifyTree, n, ex);
                bytes.decode += target->measure_graph(Pass::CommitTree, n, nullptr, tree_commit_draft());
                // A single final anchor can still be injected on the next turn.
                if (!tree_commit_draft() || n == 1) cached_seed += draft_bytes(Pass::Inject, n);
                if (n == 1) bytes.decode += target->measure_graph(Pass::Verify, 1, ex);
                continue;
            }
            if (modes.split_proposal && n > 1) {
                bytes.decode += target->measure_graph(Pass::MtpPropose, n, ex, draft.get());
                bytes.decode += target->measure_graph(Pass::VerifyKnown, n, ex, draft.get());
            } else {
                auto *joined = modes.joined_round && n > 1 ? draft.get() : nullptr;
                bytes.decode += target->measure_graph(Pass::Verify, n, ex, joined);
            }
            if (draft) cached_seed += draft_bytes(mtp ? Pass::MtpSeed : Pass::Inject, n);
        }
        bytes.decode += cached_seed;
        if (mtp && !modes.joined_round) {
            bytes.decode += draft_bytes(Pass::MtpFirst, 1);
            if (width > 1) bytes.decode += draft_bytes(Pass::MtpNext, 1);
#ifdef QWENEDGE_HAS_METAL
            for (int n = 2; n <= width; ++n)
                if (uses_mtp_chain(n)) bytes.decode += draft_bytes(Pass::MtpChain, n);
#endif
        } else if (draft && !mtp && !modes.joined_round) {
            for (int n = 2; n <= verify_rows; ++n) {
                const Pass proposal_pass = tree_dflash ? Pass::ProposeTree :
                    !cb.keep && o.draft_min_p > 0 ? Pass::ProposeScored : Pass::Propose;
                size_t proposal = draft_bytes(proposal_pass, n);
                if (use_static_draft_subset())
                    proposal = std::max(proposal, draft_bytes(tree_dflash ? Pass::ProposeTreeSubset : Pass::ProposeSubset, n));
                bytes.decode += proposal;
            }
        }
#ifdef QWENEDGE_HAS_CUDA
        if (releases_mtp_cache(o.context)) {
            bytes.mtp_released = model.mtp_cache->releasable_bytes();
            const int short_rows = std::min(rows, kDualPrefillThreshold - 1);
            bytes.short_prefill = add_bytes(short_rows == rows ? bytes.prefill : prefill_graph(short_rows),
                                            bytes.decode);
            // Releasing the draft weights clears old decode plans. Injecting deferred
            // rows and processing a short tail can still leave small seed plans alive.
            bytes.prefill += cached_seed;
        } else
#elif defined(QWENEDGE_HAS_METAL)
        if (o.context >= kDualPrefillThreshold) {
            const int short_rows = std::min(rows, kDualPrefillThreshold - 1);
            bytes.short_prefill = add_bytes(prefill_graph(short_rows), bytes.decode);
        } else
#endif
        {
            bytes.prefill += bytes.decode;
        }
        auto count_state = [&](const Memory &m) {
            bytes.unallocated_state += m.planned_fast_bytes;
            bytes.state += m.planned_fast_bytes ? m.planned_fast_bytes :
                           (m.fast_buffer ? ggml_backend_buffer_get_size(m.fast_buffer.get()) : 0);
        };
        count_state(target->memory);
        if (draft) count_state(draft->memory);
        // Context growth copies the live prefix before retiring the previous runners.
        if (grow_q4_context) bytes.context_growth = bytes.state;
        return bytes;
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
#ifdef QWENEDGE_HAS_METAL
                split->shrink_for_prefill();
#endif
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
        if (split && devices.gpu) {
            ggml_backend_synchronize(devices.fast());
            split->shrink_for_prefill();
        }
#ifdef QWENEDGE_HAS_METAL
        const auto batch = target->memory.metal_batch;
#endif
        if (history.empty()) {
            draft.reset();
            target.reset();
        }
        auto replacement = std::make_unique<Runner>(devices, model, model, cap, width, false, cb,
                    std::span<const int>{}, nullptr, split.get(), mtp, next_rows, true, nullptr, false, false, o.kv_format, false, target_host_kv);
#ifdef QWENEDGE_HAS_METAL
        replacement->memory.metal_batch = batch;
#endif
        std::unique_ptr<Runner> proposal;
        if (has_draft)
            proposal = std::make_unique<Runner>(devices, model, model, cap, 0, false, cb,
                    std::span<const int>{}, &replacement->memory, nullptr, false, next_rows, true, nullptr, false, false, o.kv_format, false, draft_host_kv);
        bind_sampler(*replacement, proposal.get());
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
        if (target) target->wait_ple_prefetch();
        if (devices.gpu) ggml_backend_synchronize(devices.fast());
    }
    Runner *tree_commit_draft() const {
#ifdef QWENEDGE_HAS_CUDA
        return draft.get();
#else
        return nullptr;
#endif
    }
    void inject_committed() {
        if (!draft || !deferred_rows)
            return;
        int start = position - deferred_rows;
        draft->run(mtp ? Pass::MtpSeed : Pass::Inject, start, 0,
                   std::span<const int>(history).subspan(start, deferred_rows));
        deferred_rows = 0;
    }
    bool reuse_small_expert_pool() const {
#ifdef QWENEDGE_HAS_METAL
        return drafter && drafter->architecture.dflash2() &&
               model.architecture.graph == native::BlockGraph::HyperConnection;
#else
        return false;
#endif
    }
    void clear_history() {
        history.clear();
        sampler.reset();
        tree_lookup.reset();
        // Both online estimators influence which DFlash nodes are verified.
        // Start a new conversation with the same priors as a new session.
        tree_acceptance = {};
        tree_lookup_acceptance = {};
        position = 0;
        rollback = 0;
        deferred_rows = 0;
        started = false;
        faulted = false;
    }
    void reset() {
        target->wait_ple_prefetch();
        if (devices.gpu)
            ggml_backend_synchronize(devices.fast());
        if (kv_ssd) {
            kv_ssd->drain();
            kv_ssd->clear();
        }
        target->reset();
        if (draft)
            draft->reset();
        const bool defer = last_prefill_small && reuse_small_expert_pool();
        if (split && !defer && split->shrink_for_prefill()) {
            target->release_plans();
            if (draft) draft->release_plans();
        }
        clear_history();
        last_parsed = {};
    }
    void reset_for_trial(int prefetch, int cpu_cap) {
        target->wait_ple_prefetch();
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
        clear_history();
    }
    qwenedge_result append(const std::string &text, int limit, std::string_view tools_override = {},
                        std::string_view effort_override = {}, std::string_view role = "user");
};
Session::Session(const GenerationOptions &o, const qwenedge_callbacks &cb)
    : state(std::make_unique<State>(o, cb)) {}
Session::~Session() = default;
qwenedge_result Session::append(const std::string &text, int max_tokens) {
    return state->append(text, max_tokens);
}
qwenedge_result Session::append(const std::string &text, int max_tokens, std::string_view tools_json_override,
                             std::string_view reasoning_effort_override, std::string_view role) {
    return state->append(text, max_tokens, tools_json_override, reasoning_effort_override, role);
}
void Session::reset() { state->reset(); }
const ParsedOutput &Session::last_output() const { return state->last_parsed; }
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
qwenedge_result Session::State::append(const std::string &text, int limit, std::string_view tools_override,
                                    std::string_view effort_override, std::string_view role) {
    using Clock = std::chrono::steady_clock;
    if (faulted)
        throw std::runtime_error("Session cannot resume after a failed inference");
    if (text.empty() || limit < 1 || limit > o.context)
        throw std::invalid_argument("Invalid prompt or generation limit");
    const auto [q4_graph, q4_proposal, joined_mtp, joined_round, split_proposal] = round_modes(split.get());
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
    if (split) split->decode_io(false);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    const int total_new_rows = int(history.size() + tokens.size()) - position;
    last_prefill_small = total_new_rows <= 64;
#ifdef QWENEDGE_HAS_METAL
    // A reset need not repack the expert pool until the next prompt needs
    // more than the small-row workspace reserved by the decoder.
    if (split && reuse_small_expert_pool() && total_new_rows > 64) {
        target->release_plans();
        if (draft) draft->release_plans();
        split->shrink_for_prefill();
    }
#endif
#endif
#ifdef QWENEDGE_HAS_CUDA
    int resume_draft_slots = 0;
    if (split && releases_mtp_cache(total_new_rows)) {
        // Prompt processing seeds the draft KV without invoking its routed FFN.
        ggml_backend_synchronize(devices.fast());
        target->release_plans();
        draft->release_plans();
        resume_draft_slots = model.mtp_cache->capacity();
        model.mtp_cache->resize(0);
    }
#endif
    if (grow_q4_context)
        reserve_q4_context(std::min(o.context, int(history.size() + tokens.size()) + limit + width),
                           int(history.size() + tokens.size()) - position);
    else if (split && trim_experts_above) {
        const int rows = std::min(o.prefill_rows, int(history.size() + tokens.size()) - position);
        if (rows > expert_workspace_rows) {
            // A prior append may have released its large prefill workspace.
            // Retire captured pointers before restoring it for the new input.
            ggml_backend_synchronize(devices.fast());
            target->release_plans();
            if (draft) draft->release_plans();
            split->reserve_rows(rows);
            expert_workspace_rows = rows;
        }
    }
    started = true;
    history.insert(history.end(), tokens.begin(), tokens.end());
    const int prompt = int(history.size());
    target->set_prefill_window_hint(prompt);
    if (draft)
        draft->set_prefill_window_hint(prompt);
    qwenedge_result result{}, before{};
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
    const int serial_prefill = serial_prefill_rows(bool(split), q4_graph, true);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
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
#ifdef QWENEDGE_HAS_METAL
        target->release_plans();
        if (draft) draft->release_plans();
        split->shrink_for_prefill();
#else
        target->release_prefill_plans();
        if (draft) draft->release_prefill_plans();
        if (split->shrink_for_prefill()) {
            target->release_plans();
            if (draft) draft->release_plans();
        }
#endif
        split->begin_prefill(total_new_rows);
        dual_guard.ex = split.get();
        dual_guard.dev = devices.fast();
    }
#endif
    bool dense_start = bool(kv_ssd);
#ifdef QWENEDGE_HAS_METAL
    const auto &batch = target->memory.metal_batch;
    dense_start |= bool(batch);
#endif
    auto chunk_rows = [&](int pos) {
        // Keep the original dense 2048-token prefix and draft seed
        // boundaries. Larger batches start after the first group.
        return pos == 0 && dense_start ? std::min(o.prefill_rows, 2048) : o.prefill_rows;
    };
#ifdef QWENEDGE_HAS_METAL
    // Fetch less PLE data before the first GPU submission. A full-width
    // group is more efficient afterwards, but an extra group would have
    // to stage all the cold experts again. Shorten the prefix only when
    // the remaining rows still fit in the same number of later groups.
    const bool short_prefix = position == 0 && batch &&
        target->shape.ple_layer >= 0 && target->shape.index_budget == 2048 &&
        o.prefill_rows == 4096 && batch.group_rows == 4 * o.prefill_rows &&
        prompt > batch.group_rows && prompt % batch.group_rows != 0 &&
        prompt % batch.group_rows <= o.prefill_rows;
#endif
    auto group_size = [&](int pos) {
        const int remaining = prompt - pos;
        const int step = chunk_rows(pos);
#ifdef QWENEDGE_HAS_METAL
        if (batch && remaining > step) {
            // The first group always has at most four 2048-row chunks.
            // Later groups can amortize one SSD/expert load across 4 x 4096.
            const int chunks = pos == 0 && short_prefix ? 2 : 4;
            const int size = std::min({remaining, batch.group_rows, chunks * step});
            const int tail = size % step;
            // A short tail must seed the draft from the previous block too.
            // Keep it separate so all grouped blocks use staged experts.
            const int min_tail = std::max(kDualPrefillThreshold, draft ? draft->shape.window - 1 : 0);
            return tail && tail < min_tail ? size - tail : size;
        }
#endif
        return std::min(step, remaining);
    };
    if (position < prompt) {
        const int first_len = group_size(position);
        target->prefetch_inputs(position, std::span<const int>(history).subspan(position, first_len));
    }
    auto seed_chunk = [&](int pos, std::span<const int> chunk, bool discard_stage) {
        constexpr int slice_rows = 256;
        if (drafter && drafter->architecture.dflash2()) {
            const int off = std::clamp(prompt - (draft->shape.window - 1) - pos, 0, int(chunk.size()));
            if (off < int(chunk.size())) {
                const auto *feature = target->memory.layers.at(draft->shape.taps.at(0)).feature;
                if (!feature) throw std::runtime_error("DFlash2 prompt features missing");
                const int first = feature_row_start(int(chunk.size()), int(feature->ne[1]));
                if (off < first) throw std::runtime_error("DFlash2 prompt features outside captured window");
                draft->run(Pass::Inject, pos + off, 0, chunk.subspan(off), nullptr, nullptr, off - first);
            }
        } else if (mtp && int(chunk.size()) > slice_rows) {
            for (int off = 0; off < int(chunk.size());) {
                const int rem = int(chunk.size()) - off;
                int slen = std::min(slice_rows, rem);
                if (rem > slen && rem - slen <= 8) slen = rem / 2;
                draft->run(Pass::MtpSeed, pos + off, 0, chunk.subspan(off, slen), nullptr, nullptr, off);
                off += slen;
            }
        } else {
            draft->run(mtp ? Pass::MtpSeed : Pass::Inject, pos, 0, chunk);
        }
        report_memory("prefill-seed");
        if (discard_stage) {
            ggml_backend_synchronize(devices.fast());
            draft->release_prefill_plans();
        }
    };
    while (position < prompt) {
        const int chunk_len = group_size(position);
        const int step = chunk_rows(position);
        auto chunk = std::span<const int>(history).subspan(position, chunk_len);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        if (dual_guard.ex) {
            const int rem_after = prompt - (position + chunk_len);
            const bool seed_decode_cache =
                chunk_len >= kDualPrefillThreshold && rem_after < kDualPrefillThreshold;
            if (chunk_len > step)
                dual_guard.ex->begin_prefill_group(step, (chunk_len - 1) / step + 1,
                                                   seed_decode_cache);
            else
                dual_guard.ex->begin_prefill_chunk(chunk_len, seed_decode_cache);
        }
#endif
        const int next_pos = position + chunk_len;
        if (next_pos < prompt) {
            const int next_len = group_size(next_pos);
            target->queue_ple_prefetch(next_pos, std::span<const int>(history).subspan(next_pos, next_len));
        }
        const bool last_chunk = position + int(chunk.size()) == prompt;
        const bool discard_stage = serial_prefill && int(chunk.size()) >= serial_prefill;
        if (position > 0 && int(chunk.size()) < o.prefill_rows) {
            target->recycle_prefill_plans();
        }
#ifdef QWENEDGE_HAS_CUDA
        if (sampling_buffer)
            sampler.prepare_target(device_sampler.input, std::span<const int>(history).first(next_pos), {}, 0);
#endif
        next = target->run(Pass::Prefill, position, rollback, chunk).at(0);
        if (last_chunk && o.sampling.needs_logits()) next = sample_row(0, next);
        report_memory("prefill-target");
        // The target conditioning states live in Memory. Once the target's
        // first-token result has returned, its activation arena can be reused.
        if (discard_stage) target->release_prefill_plans();
        if (draft) {
            const int last_len = chunk_len > step ? (chunk_len - 1) % step + 1 : chunk_len;
            seed_chunk(next_pos - last_len, chunk.last(last_len), discard_stage);
        }
        report_memory("prefill");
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
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    dual_guard.finish();
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && draft && drafter && drafter->architecture.dflash2() &&
        limit > 1 && !kv_ssd) {
        if (split && trim_experts_above && expert_workspace_rows > trim_experts_above) {
            ggml_backend_synchronize(devices.fast());
            target->release_plans();
            draft->release_plans();
            expert_workspace_rows = std::max(width + 1, std::min(128, trim_experts_above));
            split->reserve_rows(expert_workspace_rows, true);
        }
        const int end = std::min(o.context, prompt + limit);
        target->set_decode_window_hint(end);
        draft->set_decode_window_hint(end);
        // Plans are built and cached by Runner::run only when their shape is used.
    }
#endif
    std::string raw_emitted;
    bool stopped_at_eos = false;
    native::AssistantDeltaTracker delta_tracker(
        chat_on && think_on, vocab.think_start_id(), vocab.think_end_id(),
        vocab.tool_call_start_id(), vocab.tool_call_end_id());
    auto emit = [&](int token) {
        if (vocab.stop(token)) {
            stopped_at_eos = true;
            return false;
        }
        history.push_back(token);
        auto piece = vocab.piece(token);
        raw_emitted.append(piece);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        delta_tracker.observe(token, piece, elapsed_ms);
        if (!cb.token)
            return true;
        return cb.token(cb.user, token, piece.data(), piece.size()) != 0;
    };
    bool active = emit(next);
    autotune.begin_request();
    qwenedge_result after_prefill{};
    if (split) split->stats(after_prefill);
    const auto first = Clock::now();

    if (active && int(history.size()) < prompt + limit) {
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
#ifdef QWENEDGE_HAS_METAL
        if (split && devices.gpu) {
            size_t extra_state_bytes = 0;
            if (grow_q4_context && target->memory.capacity > 0 && target->memory.capacity < o.context) {
                const int needed_ctx = std::min(o.context, prompt + limit + width);
                if (needed_ctx > target->memory.capacity) {
                    const size_t cur_state =
                        (target->memory.fast_buffer ? ggml_backend_buffer_get_size(target->memory.fast_buffer.get()) : 0) +
                        (draft && draft->memory.fast_buffer ? ggml_backend_buffer_get_size(draft->memory.fast_buffer.get()) : 0);
                    const int next_cap = std::min(o.context, ((needed_ctx + 255) / 256) * 256);
                    extra_state_bytes = (cur_state * size_t(next_cap - target->memory.capacity)) /
                                        size_t(std::max(1, target->memory.capacity));
                }
            }
            if (kv_ssd && kv_ssd->metal() && expert_budget.limit) {
                const size_t io_headroom = std::min(kv_ssd->decode_io_headroom(), expert_budget.limit / 10);
                extra_state_bytes = native::add_bytes(extra_state_bytes, io_headroom);
            }
            if (split->expand_for_decode(extra_state_bytes)) {
                target->release_plans();
                if (draft) draft->release_plans();
            }
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (resume_draft_slots) {
            ggml_backend_synchronize(devices.fast());
            target->release_prefill_plans();
            draft->release_prefill_plans();
            model.mtp_cache->resize(resume_draft_slots);
        }
#endif
    }
    int rounds = 0, proposed = 0, accepted = 0, rollbacks = 0;
    const bool dflash_suffix = !tree_dflash && draft && !mtp && drafter && drafter->architecture.dflash2() &&
                               !cb.keep;
    std::vector<float> confidence;
    const bool score = draft && !mtp && !tree_dflash && !cb.keep && o.draft_min_p > 0;
    const bool fixed = split && score && model.architecture.accepts_feature_draft() &&
                       !(drafter && drafter->architecture.dflash2());
    const float min_confidence = o.draft_min_p;
    SuffixPolicy suffix_policy;
    if (split) split->decode_io(drafter && drafter->architecture.dflash2());
    // The vocabulary does not change between rounds. Avoid scanning all
    // 248k entries every time the GPU tree selector is prepared.
    std::array<uint32_t, QWENEDGE_DFLASH_STOP_TOKENS> tree_stop_tokens;
    tree_stop_tokens.fill(QWENEDGE_DFLASH_NO_TOKEN);
    if (tree_dflash) {
        size_t stops = 0;
        for (int token = 0; token < vocab.size(); ++token) if (vocab.stop(token)) {
            if (stops == tree_stop_tokens.size()) throw std::runtime_error("Too many tree stop tokens");
            tree_stop_tokens[stops++] = uint32_t(token);
        }
    }
    while (active && int(history.size()) < prompt + limit) {

        const auto round_start = Clock::now();

        inject_committed();

        if (split)
            split->place(cb, rounds + 1);
        // Verification already returns a next token for its last live row.
        // The final output position never needs a draft or another expert row.
        const int remaining = prompt + limit - int(history.size()) - 1;
        const int ceiling = std::min(width, o.context - position - 1);
        auto continuation = (dflash_suffix && suffix_policy.use(rounds)) && remaining > 0 ? consensus_suffix(history, ceiling) : std::vector<int>{};
        const bool reuse = !continuation.empty() && int(continuation.size()) == ceiling;
        const int depth = reuse ? ceiling : width;
        const int k = std::min(depth, remaining);
        const int draft_width = joined_round ? std::min(depth, ceiling) : k;
        const int anchor = history.back();
        // The tree mailbox reads the anchor and its descendants together.
        // Starting another PLE read here would serialize the two requests.
        bool warm_anchor = draft && !mtp && drafter && drafter->architecture.dflash2();
#if defined(QWENEDGE_HAS_CUDA) && defined(_WIN32)
        if (tree_dflash && k > 0 && model.has_windows_ple() && target->shape.ple_layer > 0)
            warm_anchor = false;
#endif
        if (warm_anchor)
            target->advise_ple(position, std::span<const int>(&anchor, 1));
        bool injected = false;
        bool seeded_mtp = false;
        std::vector<int> block{anchor}, picks;
        if (tree_dflash && k > 0) {
            // History includes the pending anchor but never rejected tree rows.
            // A short reply can skip tree verification entirely between updates.
            if (!tree_lookup) tree_lookup.emplace();
            tree_lookup->appendCommitted(history);
            native::DFlashTreeRequest request{};
            const auto &calibration = tree_acceptance.acceptance();
            request.tree.depth = uint32_t(k);
            request.tree.children = QWENEDGE_DFLASH_TREE_CHILDREN;
            request.tree.slope = calibration.slope;
            std::copy(calibration.intercepts.begin(), calibration.intercepts.end(), request.tree.intercept);
            std::copy(tree_stop_tokens.begin(), tree_stop_tokens.end(), request.tree.stop_tokens);
            auto chain = tree_lookup->proposals(request.tree.depth);
            request.tree.chain = uint32_t(chain.size());
            std::copy(chain.begin(), chain.end(), request.chain);
            const uint32_t match_length = tree_lookup->match().length;
            for (unsigned depth = 0; depth < chain.size(); ++depth)
                for (unsigned agreement = 0; agreement < LookupAcceptance::kAgreements; ++agreement)
                    request.chain_rates[depth * LookupAcceptance::kAgreements + agreement] = tree_lookup_acceptance.rate(
                        match_length, depth, LookupAgreement(agreement));
            draft->memory.tree_request = request;
            const bool subset = use_static_draft_subset() && native::DFlashVocabulary::use_subset(history);
            block.resize(k + 1, mask);

            auto packed = draft->run(subset ? Pass::ProposeTreeSubset : Pass::ProposeTree, position, 0, block);

#ifdef QWENEDGE_HAS_CUDA
            request.tree.anchor = uint32_t(anchor);
            const auto tree = native::cuda_select_tree(packed, request);
#else
            native::DFlashTreeResult tree{};
            if (packed.size() * sizeof(int) != sizeof(tree)) throw std::runtime_error("Invalid tree selector output");
            std::memcpy(&tree, packed.data(), sizeof(tree));
#endif
            // Keep all selected nodes, including siblings. The preorder
            // permutation only changes their storage order.
            auto &layout = target->memory.tree_result;
            layout = native::tree_preorder(tree, k);
            const int physical = int(layout.size);
            block.assign(layout.tokens, layout.tokens + physical);
            if (split) split->live_rows(physical);
            autotune.prepare_round(rounds, physical);

#ifdef QWENEDGE_HAS_CUDA
            if (sampling_buffer) sampler.prepare_target(device_sampler.input, history, block, 0, &layout);
#endif
            picks = target->run(Pass::VerifyTree, position, rollback, block);

            proposed += physical - 1;
            result.verified += physical - 1;
            std::vector<int> path{0};
            for (;;) {
                int child = -1, row = path.back();
                if (o.sampling.needs_logits()) picks.at(row) = sample_row(row, picks.at(row));
                for (unsigned j = row + 1; j < layout.size; ++j)
                    if (layout.rows[j].parent == row && block[j] == picks[row]) { child = int(j); break; }
                if (child < 0) break;
                ++accepted;
                if (vocab.stop(block[child])) { stopped_at_eos = true; active = false; break; }
                active = emit(block[child]);
                if (!active) break;
                path.push_back(child);
            }

            target->commit_tree(position, path, tree_commit_draft());
#ifdef QWENEDGE_HAS_METAL
            if (kv_ssd) kv_ssd->commit_verified(position, int(path.size()), path);
#endif

            const auto done = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(done - round_start).count();

            std::vector<uint32_t> selected;
            for (int row : path) selected.push_back(uint32_t(picks.at(row)));
            const auto labels = DFlashAcceptance::treeLabels(
                {tree.tree_tokens, tree.size}, {tree.tree_rows, tree.size},
                {tree.scores, 2 * tree.size}, {tree.caps, tree.size}, selected);
            tree_acceptance.observe(labels);
            if (!chain.empty()) {
                const auto outcome = lookupOutcome(chain, {tree.tree_tokens, tree.size},
                    {tree.tree_rows, tree.size}, tree.size, selected, tree.candidates);
                tree_lookup_acceptance.observe(match_length, outcome.verified, outcome.accepted);
            }
            autotune.finish_round(rounds, physical, int(path.size()), ms * 1000);

            ++rounds;
            if ((rounds & 7) == 1) report_memory("decode-tree");
            position += int(path.size());
            rollback = 0;
            deferred_rows = tree_commit_draft() ? 0 : int(path.size());
            if (!active || int(history.size()) == prompt + limit) break;
            rollbacks += layout.size > path.size();
            active = emit(picks.at(path.back()));
            continue;
        }
        confidence.clear();
#ifdef QWENEDGE_HAS_CUDA
        const bool sampled_draft = device_sampler.rejection && !reuse && k > 0;
        if (sampled_draft) sampler.prepare_draft(device_sampler.input, width, history);
#endif
        int live = 0;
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
#ifdef QWENEDGE_HAS_METAL
        } else if (uses_mtp_chain(k)) {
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
#ifdef QWENEDGE_HAS_CUDA
                if (sampled_draft) device_sampler.input.draft_offset = i;
#endif
                auto pick = draft->run(i ? Pass::MtpNext : Pass::MtpFirst, position + i, 0,
                                       std::span<const int>(block).last(1));
                if (pick.at(0) < 0 || pick[0] >= vocab.size())
                    throw std::runtime_error("MTP returned invalid proposal ID");
                block.push_back(pick[0]);
                if (vocab.stop(block.back()))
                    break;
            }
        } else if (draft && k > 0) {
            int proposal_width = draft_width;
#ifdef QWENEDGE_HAS_CUDA
            // A causal draft cannot see the extra trailing mask positions.
            // Reuse the steady proposal graph for short output tails. Never
            // change the number of candidates offered to the target or callback.
            if (devices.gpu && drafter->architecture.dflash2() && !cb.keep &&
                draft_width < width && ceiling == width &&
                draft->has_plan(score ? Pass::ProposeScored : Pass::Propose, width + 1))
                proposal_width = width;
#endif
            block.resize(proposal_width + 1, mask);
            const bool subset = use_static_draft_subset() && native::DFlashVocabulary::use_subset(history);
            const Pass proposal_pass = subset ? Pass::ProposeSubset : score ? Pass::ProposeScored : Pass::Propose;
            auto proposal = draft->run(proposal_pass, position, 0, block, score ? &confidence : nullptr);
            if (proposal.size() != size_t(proposal_width) ||
                std::any_of(proposal.begin(), proposal.end(), [&](int id) { return id < 0 || id >= vocab.size(); }))
                throw std::runtime_error("DFlash returned invalid proposal IDs");
            block.resize(draft_width + 1);
            std::copy_n(proposal.begin(), draft_width, block.begin() + 1);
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
            if (confidence.size() < block.size() - 1)
                throw std::runtime_error("Incomplete draft confidence vector");
            size_t end = 1 + draft_prefix(std::span<const float>(confidence).first(block.size() - 1),
                                         min_confidence);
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
#ifdef QWENEDGE_HAS_CUDA
            if (sampling_buffer)
                sampler.prepare_target(device_sampler.input, history, block, sampled_draft ? live - 1 : 0);
#endif
            picks = target->run(Pass::Verify, position, rollback, block);
        }
        auto verify_end = Clock::now();
        block.resize(live);

        ++rounds;
        if ((rounds & 7) == 1) report_memory("decode");
        int keep = 1;
        for (;;) {
            if (o.sampling.needs_logits()) picks.at(keep - 1) = sample_row(keep - 1, picks.at(keep - 1));
            if (keep == int(block.size()) || block[keep] != picks[keep - 1]) break;
            ++accepted;
            if (vocab.stop(block[keep])) {
                stopped_at_eos = true;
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
#ifdef QWENEDGE_HAS_METAL
        if (kv_ssd && kv_ssd->metal() && model.architecture.graph == BlockGraph::HyperConnection)
            kv_ssd->commit_verified(position, keep);
#endif
        const double round_us = std::chrono::duration<double, std::micro>(verify_end - round_start).count();
        autotune.finish_round(rounds - 1, physical, keep, round_us);
        if (dflash_suffix) suffix_policy.observe(reuse, keep, round_us, rounds - 1);
        position += keep;
        if (seeded_mtp) target->commit_mtp(*draft, keep);
        deferred_rows = draft && !injected && !seeded_mtp ? keep : 0;
        if (!active || int(history.size()) == prompt + limit)
            break;
        rollbacks += live > keep;
        active = emit(picks.at(keep - 1));
    }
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
    result.mode = mtp ? "mtp" : draft ? (drafter && drafter->architecture.dflash2() ? "dflash2" : "dflash") : width ? "lookup" : "target";
    report_memory("complete");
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
    const bool hit_length_cap = !stopped_at_eos && result.generated >= limit;
    last_parsed = native::parse_assistant_output(raw_emitted, chat_on && think_on, active_tools, hit_length_cap);
    last_parsed.ttft_ms = delta_tracker.ttft_ms() > 0.0 ? delta_tracker.ttft_ms() : result.prefill_ms;
    last_parsed.first_answer_ms = delta_tracker.first_answer_ms();
    last_parsed.first_delta_kind = delta_tracker.first_delta_kind();
    last_parsed.total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    faulted = false;
    return result;
}
qwenedge_result generate(const GenerationOptions &o, const qwenedge_callbacks &cb) {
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
    constexpr int confirm_tokens = 160;
    constexpr int max_finalists = 3;
    const int needed_tokens = std::max(opts.calibration_tokens, confirm_tokens);
    if (cal.context < needed_tokens + 256)
        cal.context = std::max(2048, needed_tokens + 512);
    cal.offline_calibration_mode = true;
    cal.no_online_tune = false;

    qwenedge_callbacks silent_cb{};
    Session session(cal, silent_cb);
    auto &st = *session.state;

    if (!st.split || !st.split->supports_autotune()) {
        throw std::runtime_error(
            "当前模型或设备未启用 CUDA 动态专家缓存（专家已全量驻留显存或无可用 CUDA GPU），无需运行卸载调优。");
    }

    if (log) {
        const auto &hw = st.hw_plan;
        *log << "========================================================================\n";
        *log << "  QwenEdge 硬件感知调优 (Hardware-Aware MoE Offload Autotuner, tau = 0)\n";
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
        const int show = std::min(10, int(ranking.size()));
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

    {
        const PolicyPair init_pol{st.o.prefetch, st.o.cpu_expert_cap < 0 ? 8 : st.o.cpu_expert_cap};
        const auto finalists = st.autotune.pick_trial_finalists(ranking, init_pol, max_finalists);
        if (log) {
            *log << "[4/4] Top-" << max_finalists << " 候选策略 + 基线同进程无插桩实机复验 ("
                 << finalists.size() << " 组 x " << confirm_tokens << " tokens)...\n";
            log->flush();
        }
        for (size_t idx = 0; idx < finalists.size(); ++idx) {
            const auto cand = finalists[idx];
            st.reset_for_trial(cand.prefetch, cand.cpu_cap);
            const auto res = session.append(cal.prompt, confirm_tokens);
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
            *log << "  直接加载运行  : qwenedge-cli generate --model \"" << st.o.model
                 << "\" --tune-profile \"" << opts.output_path << "\" --ctx " << st.o.context
                 << " --prompt \"...\"\n";
        }
        *log << "========================================================================\n";
        log->flush();
    }
    return saved;
}
} // namespace qwenedge
