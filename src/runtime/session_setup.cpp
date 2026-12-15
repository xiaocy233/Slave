#include "session_state.hpp"
#include "ggml-cpu.h"
#include "graph/execution_limits.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/replay.h"
#include <unistd.h>
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/moe/gpu_moe.hpp"
#include "backend/cuda/linear/dense.hpp"
#endif
#include <algorithm>
#include <cstdio>
#include <future>

namespace qwenedge {
using namespace native;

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
        if (o.width < 0 && prof.hardware.draft_tokens > 0) o.width = prof.hardware.draft_tokens;
        if (loaded_out) *loaded_out = std::move(prof);
        if (has_loaded_out) *has_loaded_out = true;
    }
    const auto eff = parse_reasoning_effort(o.reasoning_effort);
    if (!o.tools_json.empty()) (void)native::parse_tools_json(o.tools_json);
    if (!o.reasoning_effort.empty() || !o.tools_json.empty()) o.chat = true;
    if (o.chat) o.thinking = resolve_thinking_enabled(eff, o.thinking);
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
    const size_t weights =
        model.device_weight_bytes() - (o.draft.empty() && o.width != 0 ? 0 : model.embedded_mtp_weight_bytes());
    Shape s(model);
    const int width = o.width < 0 ? 3 : o.width;
    const int slots = std::max(1, width + 1);
    const int ctx = std::max(1, o.context);
    const int rows = std::min(std::max(o.prefill_rows, slots), ctx);

    size_t state = 0;
    for (int i = 0; i < s.layers; ++i) {
        if (s.recurrent[i]) {
            const int conv_ch = s.state_dim * (2 * s.k_groups + s.v_groups);
            state +=
                (size_t(s.state_dim) * s.state_dim * s.v_groups + 3 * size_t(conv_ch)) * sizeof(float) * size_t(slots);
        } else if (!o.cpu_kv) {
            const int ratio = s.qsa_ratio(i);
            state += qsa_kv_row_bytes(s.head_dim, s.kv_heads, ratio > 0 ? o.kv_format : QsaKvFormat::F16) * size_t(ctx);
            if (ratio > 0 && s.index_dim > 0) {
                state += (size_t(ctx / ratio + 64) + 64) * size_t(s.index_dim) * sizeof(uint16_t);
            }
        }
    }
    if (o.draft.empty() && o.width != 0 && model.dimensions.mtp_blocks > 0) {
        if (!o.cpu_kv)
            state += qsa_kv_row_bytes(s.head_dim, s.kv_heads,
                                      !s.ratios.empty() && s.ratios.back() > 0 ? o.kv_format : QsaKvFormat::F16) *
                     size_t(ctx);
        state += size_t(s.hidden) * std::max(1, s.hc) * size_t(rows) * sizeof(float);
    }
    state = state + state / 16; // +6.25% alignment & PLE/snapshot state margin

    // Full residency uses serial_prefill_rows = 512, but Decode plans + Prefill arena + residency page padding need:
    const size_t graphs_and_margin = (size_t{640} << 20) + size_t(rows) * (size_t{256} << 10) +
                                     size_t(ctx) * (size_t{12} << 10) + (size_t{512} << 20);
    return native::add_bytes(native::add_bytes(weights, state), graphs_and_margin);
}
#endif

bool split_experts(const GenerationOptions &o, const native::Weights &model, const native::Devices &devices, bool place,
                   const native::ExpertBudget &memory) {
#ifdef QWENEDGE_HAS_METAL
    if (!devices.gpu || !model.dimensions.used) return false;
    if (o.resident >= 0 || place) return true;
    if (o.gpu_layers >= 0) return false;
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
    compact_ple |=
        devices.gpu && model.architecture.graph == BlockGraph::HyperConnection && !o.cpu_kv && !cb.host_kv && !cb.place;
#endif
    model.place_tensors(devices, o.gpu_layers, mixed, false,
                        o.draft.empty() && o.width != 0 ? EmbeddedMtp::Load : EmbeddedMtp::Skip, compact_ple);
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
        Runner::warmup(devices, model, shape, rows,
                       {.capacity = window, .prefill_rows = o.prefill_rows,
                        .host_kv = o.cpu_kv || cb.host_kv != nullptr, .kv_format = o.kv_format});
    } catch (const std::bad_alloc &) {
        // The real prompt can be smaller than the preparation batch.
    } catch (const std::runtime_error &) {
#ifdef QWENEDGE_HAS_METAL
        if (sm_backend_failed(devices.fast())) throw;
#endif
        // Recoverable warmup workspace failures leave the device available for append.
    }
    return tokenizer.get();
}

} // namespace

void Session::State::configure_target() {
    const bool wide_ssd = o.prefill_rows > 2048 && !o.kv_ssd_dir.empty();
    if ((wide_ssd || o.require_metal_batch) &&
        (o.prefill_rows != 4096 || model.architecture.graph != BlockGraph::HyperConnection || !devices.gpu ||
         o.cpu_kv || cb.place || cb.host_kv))
        throw std::invalid_argument("--ubatch above 2048 requires 4096 with Metal FP16 QSA");
#ifndef QWENEDGE_HAS_METAL
    if (wide_ssd || o.require_metal_batch) throw std::invalid_argument("--ubatch above 2048 requires Metal QSA");
#endif
#ifdef QWENEDGE_HAS_METAL
    if (!o.kv_ssd_dir.empty() && model.architecture.graph == BlockGraph::Hybrid && o.draft.empty() && o.width < 0)
        width = 0;
#endif
    if (!o.threads_explicit && !has_loaded_profile && devices.gpu && !o.cpu_kv) {
        o.threads = 1;
        ggml_backend_cpu_set_n_threads(devices.cpu.get(), o.threads);
    }
    if (model.architecture.feature_draft()) throw std::runtime_error("Expected a Qwen target checkpoint");
}

Weights *Session::State::load_draft(std::vector<int> &taps) {
    // Fix target placement before loading an optional drafter. A change
    // of draft width must not move target experts between numeric backends.
    Weights *draft_weights = nullptr;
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
            if (draft_weights->dimensions.mtp_blocks != 1) throw std::runtime_error("No compatible trained MTP head");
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
                    draft_weights->number("dflash2.vocab_size") != vocab.size() || shape.hidden != 2048 ||
                    shape.heads != 16 || shape.kv_heads != 2 || shape.head_dim != 128 ||
                    shape.window != native::dflash2_window || !shape.draft_causal ||
                    draft_weights->number("dflash2.selector_rank") != 256 ||
                    draft_weights->number("dflash2.selector_top_k") != 16)
                    throw std::runtime_error("Incompatible Qwen4 DFlash2 checkpoint");
                for (int tap : shape.taps)
                    if (tap < 0 || tap + 1 >= model.dimensions.target_blocks())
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
                    throw std::invalid_argument(
                        "DFlash2 requires a reduced tile count or automatic vocabulary selection");
            }
            bool use_tree = o.dflash_strategy == DFlashStrategy::Tree;
#ifdef QWENEDGE_HAS_METAL
            if (o.dflash_strategy == DFlashStrategy::Default) use_tree = devices.gpu != nullptr && o.kv_ssd_dir.empty();
#endif
            if (df2 && use_tree) {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
                if (!devices.gpu)
                    throw std::invalid_argument(
                        "DFlash tree requires GPU execution; use --dflash-strategy linear on CPU");
                if (o.cpu_kv || cb.host_kv || cb.place)
                    throw std::invalid_argument(
                        "DFlash tree requires GPU KV and internal expert placement; use --dflash-strategy linear");
                if (width < 1 || width > int(QWENEDGE_DFLASH_PROPOSAL_TOKENS))
                    throw std::invalid_argument("DFlash2 tree requires --draft-tokens in [1, 7]");
                if (cb.keep) throw std::invalid_argument("DFlash tree does not support a prefix-only draft callback");
#ifdef QWENEDGE_HAS_METAL
                if (!o.kv_ssd_dir.empty() &&
                    (model.architecture.graph != BlockGraph::HyperConnection || o.kv_format != QsaKvFormat::F16))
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

    return draft_weights;
}

KvBudget Session::State::plan_kv(const Weights *draft_weights) {
    if (!devices.gpu && o.resident > 0) throw std::runtime_error("--gpu-experts requires a visible GPU");
    const bool use_kv_ssd = !o.kv_ssd_dir.empty();
    if (use_kv_ssd && model.architecture.graph != BlockGraph::HyperConnection) {
#ifdef QWENEDGE_HAS_METAL
        if (model.architecture.graph != BlockGraph::Hybrid || !devices.gpu || o.cpu_kv || cb.host_kv || cb.place ||
            draft_weights || width != 0)
            throw std::invalid_argument("Hybrid SSD KV requires Metal target-only inference (--draft-tokens 0)");
#else
        throw std::invalid_argument("--kv-ssd-dir requires a QSA model");
#endif
    }
    KvBudget kv_budget{o.kv_gpu_mb, o.kv_host_mb};
    target_host_kv =
        kv_budget.plan(model, o.context, bool(devices.gpu), o.cpu_kv, cb, false, tree_dflash, use_kv_ssd, o.kv_format);
    if (draft_weights)
        draft_host_kv = kv_budget.plan(*draft_weights, o.context, bool(devices.gpu), o.cpu_kv, cb, true, tree_dflash,
                                       mtp && use_kv_ssd, mtp ? o.kv_format : QsaKvFormat::F16);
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
        hw_plan =
            plan_hardware_offload(model, drafter.get(), devices, o.context, o.prefill_rows, width, o.pin_layers,
                                  o.resident, o.threads_explicit ? o.threads : 0, o.expert_threads, o.mtp_vocab_tiles,
                                  o.cpu_kv, use_kv_ssd, KvBudget::remaining(o.kv_gpu_mb, kv_budget.gpu_bytes));
        if (!o.expert_threads_explicit && o.expert_threads == 0) o.expert_threads = hw_plan.expert_threads;
        if (o.offline_calibration_mode) {
            if (o.pin_layers < 0) o.pin_layers = hw_plan.pin_layers;
            if (o.resident < 0 && !o.available_memory) o.resident = hw_plan.gpu_experts;
            if (!o.mtp_tiles_explicit && o.mtp_vocab_tiles < 0 && hw_plan.mtp_vocab_tiles > 0)
                o.mtp_vocab_tiles = hw_plan.mtp_vocab_tiles;
        }
    }
#endif
    return kv_budget;
}

#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
void Session::State::create_experts(const MeasureExpertGraphs &measure, CodebookPlacement &codebooks) {
    const bool use_kv_ssd = !o.kv_ssd_dir.empty();
    const bool staging = o.context >= kDualPrefillThreshold;
#ifdef QWENEDGE_HAS_METAL
    int work_rows = std::min(std::max(o.prefill_rows, std::max(width + 1, 16)), o.context);
    expert_workspace_rows = work_rows;
    if (grow_q4_context || (use_kv_ssd && compact_q4)) trim_experts_above = 256;
    split = make_metal_experts(model, devices.fast(), o.resident, o.expert_threads ? o.expert_threads : o.threads,
                               work_rows, cb.place != nullptr, o.prefetch, o.cpu_expert_cap < 0 ? 0 : o.cpu_expert_cap,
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
    if (req_resident < 0 && o.pin_layers >= 0 && !o.available_memory) req_resident = hw_plan.gpu_experts;
    int work_rows = std::min(std::max(o.prefill_rows, width + 1), o.context);
    if (grow_q4_context) work_rows = std::min(work_rows, 128);
    expert_workspace_rows = work_rows;
    if (grow_q4_context || (use_kv_ssd && compact_q4) || (compact_q4 && drafter && drafter->architecture.dflash2()))
        trim_experts_above = 256;
    // A short append can retain any workspace up to the trim threshold.
    const int peak_rows = std::min(o.prefill_rows, o.context);
    const int decode_rows = trim_experts_above ? std::max(width + 1, std::min(peak_rows, trim_experts_above))
                                               : std::max(work_rows, peak_rows);
    split =
        make_experts(model, model.dimensions.target_blocks(), model.dimensions.used, req_resident, eff_expert_threads,
                     work_rows, cb.place != nullptr, o.prefetch, eff_cpu_cap, peak_rows, decode_rows, staging, measure,
                     expert_budget, o.pin_layers, codebooks.bytes ? &codebooks : nullptr);
    if (split) hw_plan.gpu_experts = split->resident_slots();
    if (split && split->supports_autotune()) {
        const auto *init_costs = has_loaded_profile ? &loaded_profile.costs : nullptr;
        if (o.offline_calibration_mode) {
            autotune.init(AutotuneController::Mode::OfflineCalibration, split.get(), {o.prefetch, eff_cpu_cap},
                          model.dimensions.used, eff_expert_threads, hw_plan.p_max, hw_plan.c_max, init_costs);
        } else if (!o.no_online_tune && !cb.place) {
            autotune.init(AutotuneController::Mode::Online, split.get(), {o.prefetch, eff_cpu_cap},
                          model.dimensions.used, eff_expert_threads, hw_plan.p_max, hw_plan.c_max, init_costs);
        } else {
            split->set_tuning_policy(o.prefetch, eff_cpu_cap,
                                     /*fixed_policy=*/true, /*tunable_graph=*/false);
        }
    }
#endif
}
#endif

void Session::State::configure_vocabulary(const Weights *draft_weights) {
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
    if (devices.gpu && mixed && o.resident != 0 && !cb.place && model.architecture.graph == BlockGraph::HyperConnection)
        model.minimum_graph_window = std::min(o.context, 512);
#endif
}

void Session::State::open_archive(const KvBudget &kv_budget) {
    if (o.kv_ssd_dir.empty()) return;
    const int ssd_gpu_mb = KvBudget::remaining(o.kv_gpu_mb, kv_budget.gpu_bytes);
    const int ssd_host_mb = KvBudget::remaining(o.kv_host_mb, kv_budget.host_bytes);
    Shape target_shape(model);
    int qsa_count = 0;
    for (int i = 0; i < target_shape.layers; ++i)
        if (target_shape.archives_kv(i, model.architecture.graph)) ++qsa_count;
    if (mtp) ++qsa_count;
    kv_ssd = make_qsa_ssd_store(devices, o.kv_ssd_dir, o.context, qsa_count, model.dimensions.blocks, ssd_gpu_mb,
                                ssd_host_mb, std::max(o.prefill_rows, width + 1));
}

#ifdef QWENEDGE_HAS_CUDA
void Session::State::allocate_sampler(const Weights *draft_weights) {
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
        device_sampler.probabilities =
            ggml_new_tensor_1d(sampling_arena.get(), GGML_TYPE_I8, sample_rows * sizeof(SparseProposal));
        sampling_buffer.reset(ggml_backend_alloc_ctx_tensors(sampling_arena.get(), devices.fast()));
        if (!sampling_buffer) throw std::bad_alloc();
        if (o.debug)
            std::fprintf(stderr, "QWENEDGE_DEBUG sampler=cuda verification=%s\n",
                         device_sampler.rejection ? "rejection" : "target");
    }
}
#endif

#ifdef QWENEDGE_HAS_METAL
void Session::State::configure_metal_batch(bool measure_growth, bool auto_slots, std::span<const int> taps) {
    const bool wide_ssd = o.prefill_rows > 2048 && bool(kv_ssd);
    const bool resident_qsa =
        !kv_ssd && model.architecture.graph == BlockGraph::HyperConnection && o.kv_format == QsaKvFormat::F16 &&
        o.context > target->shape.index_budget && o.prefill_rows <= 4096 &&
        std::none_of(target_host_kv.begin(), target_host_kv.end(), [](auto host) { return host; });
    if ((resident_qsa || (kv_ssd && !measure_growth)) && devices.gpu && !target->memory.host_buffer && !mtp &&
        !cb.place && !o.cpu_kv && !cb.host_kv && width < 8 && (!draft || drafter->architecture.dflash2())) {
        const auto &s = target->shape;
        bool supported = s.head_dim == 256 && s.heads == s.kv_heads * 8 && s.index_dim == 128 &&
                         s.index_budget == 2048 && !s.ratios.empty() && s.swa.empty();
        for (int i = 0; supported && i < s.layers; ++i)
            if (!s.recurrent[i] && s.qsa_ratio(i) != 4) supported = false;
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
                    const size_t state = mem.planned_fast_bytes ? mem.planned_fast_bytes
                                                                : ggml_backend_buffer_get_size(mem.fast_buffer.get());
                    workspace -= std::min(workspace, state);
                }
                chunks = std::min(o.context / step, workspace >= 10'000'000'000ull  ? 4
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
                if (wide_ssd && drafter && drafter->architecture.dflash2()) {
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
}
#endif

Session::State::State(const GenerationOptions &options, const qwenedge_callbacks &callbacks)
    : o(resolve_initial_options(options, &loaded_profile, &has_loaded_profile)), sampler(o.sampling), cb(callbacks),
      devices(o.threads, o.gpu_layers), model(o.model), expert_budget(initial_expert_budget(o, model, devices)),
      mixed(split_experts(o, model, devices, cb.place != nullptr, expert_budget)),
      vocab(load_target(devices, model, o, cb, mixed)), width(o.width < 0 ? 3 : o.width),
      default_effort(parse_reasoning_effort(o.reasoning_effort)),
      default_tools(native::parse_tools_json(o.tools_json)) {
    configure_target();
    std::vector<int> taps;
    auto *draft_weights = load_draft(taps);
    const auto kv_budget = plan_kv(draft_weights);
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    CodebookPlacement codebooks;
#ifdef QWENEDGE_HAS_CUDA
    if (drafter && drafter->mapped_dflash_codebooks) {
        codebooks.bytes = drafter->dflash_codebook_device_bytes(devices);
        codebooks.host_read_bytes =
            selector_codebook_traffic(width, drafter->number("dflash2.selector_top_k"),
                                      ggml_row_size(GGML_TYPE_BF16, drafter->number("dflash2.selector_rank")));
        codebooks.verify_rows = width + 1;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    const bool auto_slots = devices.gpu && mixed && model.dimensions.used && o.resident < 0 &&
                            (o.pin_layers < 0 || bool(o.available_memory));
#else
    const bool auto_slots = devices.gpu && mixed && model.dimensions.used && o.resident < 0;
#endif
    const bool plan_codebooks = codebooks.bytes != 0;
    if (devices.gpu && mixed && model.dimensions.used && !auto_slots && !plan_codebooks) create_experts({}, codebooks);
#else
    constexpr bool auto_slots = false;
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu) model.warm_host_ple();
#endif
    configure_vocabulary(draft_weights);
    open_archive(kv_budget);
#ifdef QWENEDGE_HAS_METAL
    const int capacity = grow_q4_context ? std::min(o.context, 4608) : o.context;
    allocated_prefill = o.prefill_rows;
#else
    const int capacity = grow_q4_context ? std::min(o.context, 512) : o.context;
    allocated_prefill = grow_q4_context ? std::min(o.prefill_rows, 128) : o.prefill_rows;
#endif
#ifdef QWENEDGE_HAS_CUDA
    allocate_sampler(draft_weights);
#endif
    auto create_runners = [&](int ctx, int rows, bool measure_only = false) {
        RunnerConfig main{.capacity = ctx,
                          .prefill_rows = rows,
                          .width = width,
                          .growing = grow_q4_context,
                          .measure_only = measure_only,
                          .host_kv = o.cpu_kv,
                          .host_layers = target_host_kv,
                          .kv_ssd = kv_ssd,
                          .kv_format = o.kv_format,
                          .taps = taps,
                          .capture_final = mtp,
                          .capture_decode = draft_weights && draft_weights->architecture.dflash2(),
                          .tree_verification = tree_dflash,
                          .experts = split.get()};
        target = std::make_unique<Runner>(devices, model, model, cb, main);
        if (draft_weights) {
            RunnerConfig proposal{.capacity = ctx,
                                  .prefill_rows = rows,
                                  .growing = grow_q4_context,
                                  .measure_only = measure_only,
                                  .host_kv = o.cpu_kv,
                                  .host_layers = draft_host_kv,
                                  .kv_ssd = mtp ? kv_ssd : nullptr,
                                  .kv_format = mtp ? o.kv_format : QsaKvFormat::F16,
                                  .capture_decode = main.capture_decode,
                                  .source = &target->memory};
            draft = std::make_unique<Runner>(devices, *draft_weights, model, cb, proposal);
        }
        bind_sampler(*target, draft.get());
    };
    const bool measure_growth = auto_slots && (capacity != o.context || allocated_prefill != o.prefill_rows);
    create_runners(auto_slots ? o.context : capacity, auto_slots ? o.prefill_rows : allocated_prefill, measure_growth);
#ifdef QWENEDGE_HAS_METAL
    configure_metal_batch(measure_growth, auto_slots, taps);
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    if (auto_slots || (plan_codebooks && mixed && model.dimensions.used)) {
        const size_t available = o.available_memory.value_or(expert_budget.initial_free);
        std::fprintf(
            stderr,
            "Expert budget source=%s available=%zu reserve=%zu limit=%zu free_at_start=%zu physical=%zu (bytes)\n",
            o.available_memory ? "cli" : "device", available, available - expert_budget.limit, expert_budget.limit,
            expert_budget.initial_free, expert_budget.physical);
        std::map<std::pair<Pass, int>, size_t> draft_sizes;
        create_experts([&](Experts &ex) { return measure_expert_graphs(&ex, draft_sizes); }, codebooks);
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
        std::fprintf(stderr,
                     "QWENEDGE_DEBUG backend=%s ctx=%d ubatch=%d threads=%d expert_threads=%d "
                     "draft=%s proposals=%d tiles=%d kv=%s greedy=%d repeat_penalty=%g\n",
                     ggml_backend_name(devices.fast()), o.context, o.prefill_rows, o.threads,
                     o.expert_threads > 0 ? o.expert_threads : o.threads,
                     !width        ? "none"
                     : mtp         ? "mtp"
                     : tree_dflash ? "tree"
                     : draft       ? "linear"
                                   : "lookup",
                     width, model.mtp_vocab_tiles, o.kv_format == QsaKvFormat::Q8 ? "q8" : "fp16",
                     int(o.sampling.greedy), o.sampling.repeat_penalty);
        if (!o.sampling.greedy)
            std::fprintf(stderr, "QWENEDGE_DEBUG seed=%llu temperature=%g top_k=%d top_p=%g min_p=%g\n",
                         static_cast<unsigned long long>(sampler.seed()), o.sampling.temperature, o.sampling.top_k,
                         o.sampling.top_p, o.sampling.min_p);
    }
    report_memory("ready");
}

void Session::State::bind_sampler(Runner &main, Runner *proposal) {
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

Session::State::RoundModes Session::State::round_modes(const Experts *experts) const {
    const bool split_active = experts != nullptr;
    bool q4_graph = false, q4_proposal = false;
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && model.architecture.graph == BlockGraph::HyperConnection) {
        auto *table = model.find("per_layer_token_embd.weight");
        q4_graph = table && table->type == GGML_TYPE_IQ4_NL && table->buffer &&
                   ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table);
        q4_proposal = true;
    }
#endif
    bool joined_mtp = false;
#ifdef QWENEDGE_HAS_CUDA
    joined_mtp = mtp && split_active && experts->resident_slots() > 0 && !cb.place &&
                 experts->resident_slots() < model.dimensions.experts &&
                 (model.architecture.graph == BlockGraph::Hybrid || q4_proposal);
#endif
    const bool joined_dflash2 =
        !tree_dflash && drafter && drafter->architecture.dflash2() && split_active && q4_graph && o.draft_min_p == 0;
    const bool joined_round =
        !o.sampling.needs_logits() && devices.gpu && draft && width > 0 && width < 8 &&
        ((!split_active && resident_round(model) && !(drafter && drafter->architecture.dflash2())) || joined_mtp ||
         joined_dflash2) &&
        !cb.keep && !cb.place && !target->memory.host_buffer && !draft->memory.host_buffer;
    const bool split_proposal = joined_mtp && joined_round && q4_proposal && (!q4_graph || (kv_ssd && o.cpu_kv));
    return {q4_graph, q4_proposal, joined_mtp, joined_round, split_proposal};
}

} // namespace qwenedge
