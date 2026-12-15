#include "session_state.hpp"
#include "placement.hpp"
#include "ggml-cpu.h"
#include "graph/execution_limits.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/replay.h"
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
bool resident_round(const native::Weights &model) {
#ifdef QWENEDGE_HAS_METAL
    return model.resident_backbone && model.architecture.graph == native::BlockGraph::Hybrid;
#else
    return bool(model.gpu_moe);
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
                       {.capacity = window,
                        .prefill_rows = o.prefill_rows,
                        .host_kv = o.cpu_kv || cb.host_kv != nullptr,
                        .kv_format = o.kv_format});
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
        throw std::invalid_argument("--ubatch above 2048 requires 4096 with Metal QSA");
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
    if (!draft_weights) return nullptr;
    validate_draft(model, *draft_weights, vocab.size(), devices.backend());
    mtp = !draft_weights->architecture.feature_draft();
    if (mtp) return draft_weights;
    const bool df2 = draft_weights->architecture.dflash2();
    if (o.width < 0 && devices.gpu && (mixed || resident_round(model))) {
        width = df2 ? 7 : devices.backend() == Backend::Metal ? 2 : 5;
#ifdef QWENEDGE_HAS_METAL
        // With streamed experts, seven proposals multiply SSD
        // misses before their acceptance is known. Four target
        // rows reuse the deduplicated hit/miss overlap path.
        // Keep an explicit --draft-tokens choice authoritative.
        if (df2 && mixed && expert_budget.limit && estimate_metal_full_residency_bytes(o, model) > expert_budget.limit)
            width = 3;
#endif
    }
    taps = draft_weights->integers(draft_weights->architecture.key("target_layers"));
    if (df2) {
        if (o.mtp_vocab_tiles == 0 ||
            (o.mtp_vocab_tiles > 0 && int64_t(o.mtp_vocab_tiles) * model.mtp_tile_width >= vocab.size()))
            throw std::invalid_argument("DFlash2 requires a reduced tile count or automatic vocabulary selection");
    }
    const auto backend = devices.backend();
    const bool use_tree =
        o.dflash_strategy == DFlashStrategy::Tree ||
        (o.dflash_strategy == DFlashStrategy::Default && backend == Backend::Metal && o.kv_ssd_dir.empty());
    if (df2 && use_tree) {
        if (backend == Backend::Cpu)
            throw std::invalid_argument("DFlash tree requires GPU execution; use --dflash-strategy linear on CPU");
        if (o.cpu_kv || cb.host_kv || cb.place)
            throw std::invalid_argument(
                "DFlash tree requires GPU KV and internal expert placement; use --dflash-strategy linear");
        if (width < 1 || width > int(QWENEDGE_DFLASH_PROPOSAL_TOKENS))
            throw std::invalid_argument("DFlash2 tree requires --draft-tokens in [1, 7]");
        if (cb.keep) throw std::invalid_argument("DFlash tree does not support a prefix-only draft callback");
        if (!o.kv_ssd_dir.empty() &&
            (backend != Backend::Metal || model.architecture.graph != BlockGraph::HyperConnection ||
             o.kv_format != QsaKvFormat::F16))
            throw std::invalid_argument("DFlash tree with SSD KV requires Metal QSA FP16");
        tree_dflash = true;
    }
    mask = draft_weights->number("tokenizer.ggml.mask_token_id");
    width = std::min(width, draft_weights->number(draft_weights->architecture.key("block_size")) - 1);
    if (width < 1 || taps.empty() || mask < 0 || mask >= vocab.size())
        throw std::runtime_error("Invalid DFlash metadata");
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
        const size_t compact_limit_gib = devices.backend() == Backend::Cuda ? 10 : 20;
        compact_q4 = total > 0 && total <= (compact_limit_gib << 30);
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
    const bool resident_q8 = o.kv_format == QsaKvFormat::Q8 && mixed && o.resident < target->shape.experts;
    const bool resident_qsa =
        !kv_ssd && model.architecture.graph == BlockGraph::HyperConnection &&
        (o.kv_format == QsaKvFormat::F16 || resident_q8) &&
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
            // The FP16 graph captures the last block only. Resident Q8 can
            // collect draft features and handle dense attention across blocks.
            const bool fits_last_block = (!draft || step >= draft->shape.window - 1) && (kv_ssd || step >= s.index_budget);
            if (step >= kDualPrefillThreshold && step <= 4096 && (resident_q8 || fits_last_block)) {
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
            if (!resident_q8 || chunks > 1)
                target->memory.metal_batch = {.chunk_rows = step,
                                              .group_rows = step * chunks,
                                              .fp16_kernels = !resident_q8};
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
    if ((wide_ssd || o.require_metal_batch) && !target->memory.metal_batch.active())
        throw std::invalid_argument("Wide prefill requires Metal QSA with DFlash2 or no draft. "
                                    "Resident Q8 also requires expert offload and room for two chunks.");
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
