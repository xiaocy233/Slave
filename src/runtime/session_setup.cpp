#include "session_state.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/prefill_ops.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/gdn_conv.hpp"
#include "backend/cuda/moe/router.hpp"
#endif
#include "placement.hpp"
#include "ggml-cpu.h"
#include "graph/execution_limits.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/replay.h"
#include <unistd.h>
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/moe/gpu_moe.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "offload/cuda_kv_plan.hpp"
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>

namespace qwenedge {
using namespace native;

namespace {
#ifdef QWENEDGE_HAS_METAL
bool supports_metal_qsa_batch(const Shape &s) {
    if (s.head_dim != 256 || s.heads != s.kv_heads * 8 || s.index_dim != 128 || s.index_budget != 2048 ||
        s.ratios.empty() || !s.swa.empty())
        return false;
    for (int i = 0; i < s.layers; ++i)
        if (!s.recurrent[i] && s.qsa_ratio(i) != 4) return false;
    return true;
}

void log_metal_info(const char *line) {
    ggml_log_callback logger;
    void *user;
    ggml_log_get(&logger, &user);
    if (logger) logger(GGML_LOG_LEVEL_INFO, line, user);
}
#endif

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
    if (!o.kv_ssd_dir.empty()) {
        std::error_code ec;
        const std::filesystem::path dir_path(std::u8string(o.kv_ssd_dir.begin(), o.kv_ssd_dir.end()));
        bool ok = false;
        if (std::filesystem::exists(dir_path, ec)) {
            ok = !ec && std::filesystem::is_directory(dir_path, ec) && !ec;
        } else if (!ec) {
            std::filesystem::create_directories(dir_path, ec);
            ok = !ec && std::filesystem::is_directory(dir_path, ec) && !ec;
        }
        if (ok) {
            const auto probe = dir_path / (".qwenedge_kv_probe_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
            std::ofstream test_out(probe, std::ios::binary | std::ios::trunc);
            ok = test_out.good();
            test_out.close();
            std::filesystem::remove(probe, ec);
        }
        if (!ok) {
            std::fprintf(stderr, "Warning: invalid or non-writable --kv-ssd-dir '%s'; disabling SSD KV offload\n",
                         o.kv_ssd_dir.c_str());
            o.kv_ssd_dir.clear();
        }
    }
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
    if (o.kv_format != QsaKvFormat::F16) {
#if !defined(QWENEDGE_HAS_METAL) && !defined(QWENEDGE_HAS_CUDA)
        throw std::invalid_argument("Quantized QSA KV requires CUDA or Metal");
#elif defined(QWENEDGE_HAS_CUDA)
        Shape shape(model);
        if (!devices.gpu || o.cpu_kv || cb.host_kv || cb.place || !o.kv_ssd_dir.empty())
            throw std::invalid_argument("Quantized QSA KV on CUDA requires GPU/pinned-host KV without CPU placement or QSA KV SSD");
        if (shape.head_dim != 256 ||
            (shape.heads != 8 * shape.kv_heads && shape.heads != 12 * shape.kv_heads) ||
            std::none_of(shape.ratios.begin(), shape.ratios.end(), [](int r) { return r > 0; }))
            throw std::invalid_argument("Quantized QSA KV on CUDA requires QSA with head dimension 256 and GQA 8 or 12");
#else
        if (o.kv_format != QsaKvFormat::Q8)
            throw std::invalid_argument("--kv-format k8v4 requires CUDA");
        Shape shape(model);
        const bool metal_qsa_ssd =
#ifdef QWENEDGE_HAS_METAL
            devices.backend() == Backend::Metal && !o.kv_ssd_dir.empty() &&
            model.architecture.graph == BlockGraph::HyperConnection;
#else
            false;
#endif
        if (!devices.gpu || o.cpu_kv || cb.host_kv || cb.place || (!o.kv_ssd_dir.empty() && !metal_qsa_ssd))
            throw std::invalid_argument("--kv-q8 1 requires CUDA or Metal GPU KV without CPU placement (SSD supported on Metal QSA)");
        if (shape.head_dim != 256 || shape.heads != 8 * shape.kv_heads ||
            std::none_of(shape.ratios.begin(), shape.ratios.end(), [](int r) { return r > 0; }))
            throw std::invalid_argument("--kv-q8 1 requires QSA with head dimension 256 and GQA 8");
#endif
    }
    std::fprintf(stderr, "QSA KV format: %s\n",
                 o.kv_format == QsaKvFormat::NVFP4 ? "NVFP4 (FWHT-256 E2M1+E4M3 K/V)"
                 : o.kv_format == QsaKvFormat::K8V4 ? "K8V4 (INT8 K + 4-bit V)"
                 : o.kv_format == QsaKvFormat::Q8 ? "Q8 (INT8 K/V)" : "FP16");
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
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !model.architecture.dflash2()) {
        std::vector<Tensor *> i8_cands;
        for (const auto &kv : model.by_name) {
            if (!model.projections.count(kv.second)) i8_cands.push_back(kv.second);
        }
        for (const auto &kv : model.projections) i8_cands.push_back(kv.second.matrix);
        dense_int8_repack_batch(i8_cands, model.int8_repacked);
        if (auto *out_w = model.output_weight()) q80p_ensure_repacked(out_w);
    }
#endif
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
        const int warm_prefill = o.prefill_rows > 0 ? o.prefill_rows : 2048;
#ifdef QWENEDGE_HAS_CUDA
        // Resolve the actual long-prompt kernel shapes before accepting input.
        // Only up to four layers run; routed host experts are skipped and this
        // scratch state is destroyed before allocating the user's context.
        if (warm_hc) rows = std::min({o.context, warm_prefill, 2048});
#endif
        const int window = kv_window(o.context, rows);
        Runner::warmup(devices, model, shape, rows,
                       {.capacity = window,
                        .prefill_rows = warm_prefill,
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

#ifdef QWENEDGE_HAS_CUDA
uint64_t cuda_total_expert_bytes(const Weights &model) {
    if (model.dimensions.used <= 0 || !model.architecture.routed) return 0;
    const auto &names = *model.architecture.routed;
    uint64_t total_exp_bytes = 0;
    const int n_layers = Shape(model).layers;
    for (int i = 0; i < n_layers; ++i) {
        const auto *g = model.get(model.layer_name(i, names.gate));
        const auto *u = model.get(model.layer_name(i, names.up));
        const auto *d = model.get(model.layer_name(i, names.down));
        total_exp_bytes += (uint64_t(g->nb[2]) + uint64_t(u->nb[2]) + uint64_t(d->nb[2])) * uint64_t(model.dimensions.experts);
    }
    return total_exp_bytes;
}
bool cuda_experts_fit_gpu(const GenerationOptions &o, const Weights &model, const ExpertBudget &budget) {
    if (o.resident >= 0 && o.resident < model.dimensions.experts) return false;
    const uint64_t total_exp_bytes = cuda_total_expert_bytes(model);
    return budget.initial_free > (2ull << 30) && total_exp_bytes + (2ull << 30) <= budget.initial_free;
}
uint64_t cuda_full_kv_bytes(const GenerationOptions &o, const Weights &model) {
    const Shape sh(model);
    int attn_layers = 0;
    for (int i = 0; i < sh.layers; ++i)
        if (!sh.recurrent[i]) ++attn_layers;
    const uint64_t kv_row = uint64_t(qsa_kv_row_bytes(sh.head_dim, sh.kv_heads, o.kv_format));
    return uint64_t(attn_layers) * uint64_t(o.context) * kv_row;
}
#endif

} // namespace

void Session::State::configure_target() {
    const bool wide_ssd = o.prefill_rows > 2048 && !o.kv_ssd_dir.empty();
#ifdef QWENEDGE_HAS_CUDA
    const bool cuda_hc_gpu = model.architecture.graph == BlockGraph::HyperConnection &&
                             devices.gpu && !o.cpu_kv && !cb.place && !cb.host_kv;
    if (!o.prefill_rows_explicit && cuda_hc_gpu && (o.prefill_rows == 0 || o.prefill_rows == 2048)) {
        const bool all_res = cuda_experts_fit_gpu(o, model, expert_budget);
        if (all_res) {
            size_t cur_free = 0, cur_total = 0;
            uint64_t avail_after_backbone = expert_budget.initial_free;
            if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess && cur_free > 0) {
                avail_after_backbone = std::min<uint64_t>(avail_after_backbone, uint64_t(cur_free));
            }
            const uint64_t base_need = cuda_total_expert_bytes(model) + cuda_full_kv_bytes(o, model);
            // Reserve room for draft weights + non-KV state + CUDA reserve + prefill graph.
            const bool likely_mtp = (!o.draft.empty() || model.dimensions.mtp_blocks > 0) &&
                (o.draft.empty() || (o.draft.find("dflash") == std::string::npos && o.draft.find("DFlash") == std::string::npos));
            const uint64_t mtp_extra = likely_mtp ? (2200ull << 20) : 0ull;
            const uint64_t need_16k = base_need + (5200ull << 20) + mtp_extra;
            const uint64_t need_8k  = base_need + (3400ull << 20) + mtp_extra;
            if (o.context >= 16384 && avail_after_backbone >= need_16k)
                o.prefill_rows = 16384;
            else if (o.context >= 16384 && avail_after_backbone >= need_8k)
                o.prefill_rows = 8192;
            else if (o.context >= 4096)
                o.prefill_rows = 4096;
        } else if (o.context >= 16384) {
            o.prefill_rows = 4096;
        }
    }
    const bool cuda_wide_ok = (o.prefill_rows == 4096 || o.prefill_rows == 8192 || o.prefill_rows == 16384) && cuda_hc_gpu;
    if (cuda_wide_ok) o.require_metal_batch = false;
#endif
    if ((wide_ssd || o.require_metal_batch) &&
        (o.prefill_rows != 4096 || model.architecture.graph != BlockGraph::HyperConnection || !devices.gpu ||
         o.cpu_kv || cb.place || cb.host_kv))
        throw std::invalid_argument("--ubatch above 2048 requires 4096 with Metal QSA");
#ifndef QWENEDGE_HAS_METAL
    if (
#ifdef QWENEDGE_HAS_CUDA
        !cuda_wide_ok &&
#endif
        (wide_ssd || o.require_metal_batch))
        throw std::invalid_argument("--ubatch above 2048 requires Metal QSA");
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
    if (mtp) {
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && o.width < 0 && model.architecture.graph == BlockGraph::HyperConnection) {
            width = 3;
        }
        if (devices.gpu && drafter) {
            std::vector<Tensor *> i8_cands;
            for (const auto &kv : drafter->by_name) {
                if (!drafter->projections.count(kv.second)) i8_cands.push_back(kv.second);
            }
            for (const auto &kv : drafter->projections) i8_cands.push_back(kv.second.matrix);
            dense_int8_repack_batch(i8_cands, drafter->int8_repacked);
        }
#endif
        return draft_weights;
    }
    const bool df2 = draft_weights->architecture.dflash2();
    if (o.width < 0 && devices.gpu && (mixed || resident_round(model))) {
        width = df2 ? (devices.backend() == Backend::Metal ? 7 : 6) : devices.backend() == Backend::Metal ? 2 : 5;
#ifdef QWENEDGE_HAS_CUDA
        if (df2 && devices.gpu && o.dflash_strategy != DFlashStrategy::Tree &&
            !cb.keep && o.draft_min_p <= 0.0f && !o.sampling.needs_logits() &&
            cuda_experts_fit_gpu(o, model, expert_budget)) {
            // All experts fit in VRAM: keep draft_min_p=0 to enable single-graph joined_dflash2 at width=7.
            width = 7;
        }
#endif
#ifdef QWENEDGE_HAS_METAL
        // With streamed experts in tree mode, seven fixed rows multiply SSD
        // misses; linear mode uses the adaptive I/O-aware bucketed cutoff (k in {0,1,3,7})
        // so width=7 stays beneficial when --kv-ssd-dir selects linear DFlash2.
        const bool will_use_tree =
            o.dflash_strategy == DFlashStrategy::Tree ||
            (o.dflash_strategy == DFlashStrategy::Default && o.kv_ssd_dir.empty());
        if (df2 && mixed && (will_use_tree || o.draft_min_p > 0.0f || cb.keep) &&
            expert_budget.limit && estimate_metal_full_residency_bytes(o, model) > expert_budget.limit)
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
            (backend != Backend::Metal || model.architecture.graph != BlockGraph::HyperConnection))
            throw std::invalid_argument("DFlash tree with SSD KV requires Metal QSA");
        tree_dflash = true;
    }
    mask = draft_weights->number("tokenizer.ggml.mask_token_id");
    width = std::min(width, draft_weights->number(draft_weights->architecture.key("block_size")) - 1);
    if (width < 1 || taps.empty() || mask < 0 || mask >= vocab.size())
        throw std::runtime_error("Invalid DFlash metadata");
    return draft_weights;
}

#ifdef QWENEDGE_HAS_METAL
MetalAutoPlan Session::State::resolve_metal_auto_plan(const Weights *draft_weights) {
    MetalAutoPlan plan{};
    const bool want_ubatch = o.prefill_rows == 0;
    const bool want_kv_host = o.kv_host_mb < 0;
    if (!want_ubatch && !want_kv_host) {
        plan.ubatch = o.prefill_rows;
        plan.kv_host_mb = o.kv_host_mb;
        return plan;
    }

    const bool use_metal_qsa_ssd =
        !o.kv_ssd_dir.empty() && devices.gpu && model.architecture.graph == BlockGraph::HyperConnection &&
        !o.cpu_kv && !cb.place && !cb.host_kv && o.resident < 0 && expert_budget.limit > 0;
    if (use_metal_qsa_ssd) {
        const Shape s(model);
        const int n_layers = s.layers;
        int qsa_count = 0;
        for (int i = 0; i < n_layers; ++i) {
            if (s.archives_kv(i, model.architecture.graph)) ++qsa_count;
        }
        if (qsa_count > 0) {
            const size_t committed_now = sm_backend_allocated_bytes(devices.fast());
            size_t rem = expert_budget.limit - std::min(expert_budget.limit, committed_now);
            if (!expert_budget.user_specified) {
                size_t free_now = 0, device_total = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free_now, &device_total);
                const size_t host_reclaim = metal_host_reclaimable_bytes(getpagesize());
                const size_t dev_avail = host_reclaim != SIZE_MAX ? std::min(free_now, host_reclaim) : free_now;
                rem = std::min(rem, dev_avail);
            }

            // Estimate non-KV runtime state (GDN compact recurrent + QSA index cache + PLE/draft).
            const int slots = std::max(1, width + 1);
            uint64_t state_est = 0;
            for (int i = 0; i < n_layers; ++i) {
                if (s.recurrent[i]) {
                    auto *kernel = model.find("blk." + std::to_string(i) + ".ssm_conv1d.weight");
                    if (kernel) state_est += uint64_t(kernel->ne[0] - 1) * uint64_t(kernel->ne[1]) * uint64_t(slots) * 4ull;
                    const uint64_t state_sz = uint64_t(s.state_dim) * uint64_t(s.state_dim) * uint64_t(s.v_groups);
                    const uint64_t rec_sz = uint64_t(s.v_groups) * uint64_t(2 * s.state_dim + 4);
                    state_est += (state_sz + 2ull * uint64_t(slots) * rec_sz) * 4ull;
                } else {
                    const int ratio = s.qsa_ratio(i);
                    if (ratio > 0 && s.index_dim > 0) {
                        const uint64_t max_groups = (uint64_t(o.context) + uint64_t(ratio) - 1) / uint64_t(ratio);
#ifdef QWENEDGE_HAS_CUDA
                        const uint64_t idx_eb = (ratio == 4 && s.index_dim == 128 && s.index_heads == 4 && s.head_dim == 256 &&
                                                 !tree_dflash && qsa_cuda_fp8_index_supported()) ? 1ull : 2ull;
                        state_est += uint64_t(s.index_dim) * (max_groups * idx_eb + 4160ull * 2ull);
#else
                        state_est += uint64_t(s.index_dim) * (max_groups + 4160ull) * 2ull;
#endif
                    }
                }
            }
            // Add PLE + draft state / allocator margin (~96 MiB, matching measured Metal state).
            state_est += (uint64_t{96} << 20);
            const bool is_df2 = draft_weights && draft_weights->architecture.dflash2();
            if (is_df2) state_est += (uint64_t{32} << 20);

            uint64_t layer0_exp_bytes = 0;
            uint64_t dyn_exp_sum = 0;
            uint64_t dyn_exp_max = 0;
            int dyn_count = 0;
            if (model.dimensions.used > 0 && model.architecture.routed) {
                const auto &names = *model.architecture.routed;
                for (int i = 0; i < n_layers; ++i) {
                    const auto *g = model.get(model.layer_name(i, names.gate));
                    const auto *u = model.get(model.layer_name(i, names.up));
                    const auto *d = model.get(model.layer_name(i, names.down));
                    const uint64_t eb = uint64_t(g->nb[2]) + uint64_t(u->nb[2]) + uint64_t(d->nb[2]);
                    if (i == 0) {
                        layer0_exp_bytes = eb * uint64_t(model.dimensions.experts);
                    } else {
                        dyn_exp_sum += eb;
                        dyn_exp_max = std::max(dyn_exp_max, eb);
                        ++dyn_count;
                    }
                }
            }

            const int draft_window = is_df2 ? Shape(*draft_weights).window : 0;
            const bool supports_wide =
                !mtp && width < 8 && (!draft_weights || is_df2) &&
                supports_metal_qsa_batch(s);

            MetalAutoPlanInput in{};
            in.budget_limit_bytes = expert_budget.limit;
            in.remaining_budget_bytes = rem;
            in.state_bytes = state_est;
            in.layer0_expert_bytes = layer0_exp_bytes;
            in.avg_dyn_expert_bytes = dyn_count > 0 ? (dyn_exp_sum / uint64_t(dyn_count)) : 0;
            avg_dyn_expert_bytes = in.avg_dyn_expert_bytes;
            in.max_dyn_expert_bytes = dyn_exp_max;
            in.kv_row_bytes = qsa_kv_row_bytes(s.head_dim, s.kv_heads, o.kv_format);
            in.context = o.context;
            in.total_layers = n_layers;
            in.qsa_layers = qsa_count;
            in.experts_per_layer = model.dimensions.used > 0 ? model.dimensions.experts : 0;
            in.top_k = std::max(1, model.dimensions.used);
            in.hidden = s.hidden;
            in.hc = std::max(1, s.hc);
            const bool adaptive_linear_spec = is_df2 && !tree_dflash && !cb.keep && o.draft_min_p <= 0.0f;
            in.verify_rows = adaptive_linear_spec ? std::min(std::max(1, width + 1), 4) : std::max(1, width + 1);
            in.draft_window = draft_window;
            in.draft_dflash2 = is_df2;
            in.supports_wide_4096 = supports_wide;
            in.dynamic_decode_kv = want_kv_host;
            in.user_specified_budget = expert_budget.user_specified;
            in.explicit_ubatch = want_ubatch ? 0 : o.prefill_rows;
            in.explicit_kv_host_mb = want_kv_host ? -1 : o.kv_host_mb;
            if (has_loaded_profile) {
                in.ssd_seq_gbps = loaded_profile.hardware.ssd_seq_gbps;
                in.ssd_rand_gbps = loaded_profile.hardware.ssd_rand_gbps;
                in.gpu_prefill_tps = loaded_profile.hardware.gpu_prefill_tps;
            }

            plan = solve_metal_kv_ubatch(in);
            if (want_ubatch) o.prefill_rows = plan.ubatch;
            if (want_kv_host) {
                o.kv_host_mb = plan.kv_host_mb;
                kv_host_auto = true;
            }
            solved_metal_chunks = plan.est_chunks;
            char line[192];
            std::snprintf(line, sizeof(line),
                          "Metal auto plan: ubatch=%d (%s) kv_host_mb=%d->%d (%s) est_chunks=%d "
                          "est_pin=%d est_slots=%d->%d\n",
                          o.prefill_rows, want_ubatch ? "auto" : "fixed", o.kv_host_mb,
                          plan.est_decode_kv_host_mb, want_kv_host ? "auto" : "fixed", plan.est_chunks,
                          int(plan.est_pin1), plan.est_prefill_slots, plan.est_decode_slots);
            log_metal_info(line);
            return plan;
        }
    }

    if (want_ubatch) o.prefill_rows = 2048;
    plan.ubatch = o.prefill_rows;
    plan.kv_host_mb = o.kv_host_mb;
    return plan;
}
#endif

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
#ifdef QWENEDGE_HAS_CUDA
    std::optional<uint64_t> planned_gpu_kv_bytes;
    bool pinned_host_ring_mode = false;
    if (devices.gpu) {
        const Shape target_shape(model);
        int qsa_layers = 0;
        for (int i = 0; i < target_shape.layers; ++i)
            if (!target_shape.recurrent[i] && target_shape.qsa_ratio(i) > 0) ++qsa_layers;
        if (mtp && draft_weights) {
            const Shape mtp_shape(*draft_weights, true);
            for (int i = 0; i < mtp_shape.layers; ++i)
                if (!mtp_shape.recurrent[i] && mtp_shape.qsa_ratio(i) > 0) ++qsa_layers;
        }
        if (qsa_layers > 0) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free_b, &total_b);
            size_t cuda_free = 0, cuda_total = 0;
            if (cudaMemGetInfo(&cuda_free, &cuda_total) == cudaSuccess && cuda_total > 0) {
                free_b = cuda_free;
                total_b = cuda_total;
            }
            if (expert_budget.user_specified && expert_budget.limit > 0) {
                const size_t weights_committed =
                    model.allocated_device_bytes() + (drafter ? drafter->allocated_device_bytes() : 0);
                const size_t committed = std::max(weights_committed, expert_budget.committed(free_b));
                const size_t budget_rem = expert_budget.limit > committed ? (expert_budget.limit - committed) : 0;
                free_b = std::min(free_b, budget_rem);
            }

            CudaKvExpertPlanInput plan_in{};
            plan_in.total_vram_bytes = uint64_t(total_b);
            plan_in.free_vram_after_backbone_bytes = uint64_t(free_b);
            plan_in.non_kv_state_and_workspace_bytes = estimate_cuda_non_kv_vram(
                model, drafter.get(), devices, o.context, o.prefill_rows, width, o.cpu_kv, use_kv_ssd, mixed);
            plan_in.available_host_ram_bytes = uint64_t(expert_pack_budget()) * 4ull / 3ull;
            const size_t total_w = model.device_weight_bytes();
            const size_t dev_w = model.allocated_device_bytes();
            plan_in.host_model_weight_bytes = total_w > dev_w ? uint64_t(total_w - dev_w) : 0ull;
            plan_in.total_layers = target_shape.layers + (mtp && draft_weights ? draft_weights->dimensions.mtp_blocks : 0);
            plan_in.qsa_layers = qsa_layers;
            plan_in.kv_row_bytes = qsa_kv_row_bytes(target_shape.head_dim, target_shape.kv_heads, o.kv_format);
            plan_in.context = o.context;
            plan_in.index_budget = target_shape.index_budget > 0 ? target_shape.index_budget : 2048;

            if (mixed && model.dimensions.used > 0 && model.dimensions.experts > 0 && model.architecture.routed) {
                plan_in.total_moe_layers = model.dimensions.target_blocks();
                plan_in.experts_per_layer = model.dimensions.experts;
                plan_in.top_k = model.dimensions.used;
                const auto &names = *model.architecture.routed;
                uint64_t slot_bytes = 0;
                for (int i = 0; i < plan_in.total_moe_layers; ++i) {
                    slot_bytes += ggml_nbytes(model.get(model.layer_name(i, names.gate))) /
                                      uint64_t(plan_in.experts_per_layer) +
                                  ggml_nbytes(model.get(model.layer_name(i, names.up))) /
                                      uint64_t(plan_in.experts_per_layer) +
                                  ggml_nbytes(model.get(model.layer_name(i, names.down))) /
                                      uint64_t(plan_in.experts_per_layer);
                }
                plan_in.avg_expert_slot_bytes = slot_bytes;
            }

            plan_in.requested_kv_gpu_mb = o.kv_gpu_mb;
            plan_in.requested_kv_host_mb = o.kv_host_mb;
            plan_in.has_kv_ssd = use_kv_ssd;
            plan_in.cpu_kv = o.cpu_kv;
            plan_in.requested_gpu_experts = o.resident;
            plan_in.supports_mapped_qsa_kv =
                !cb.host_kv && !tree_dflash &&
                !model.architecture.feature_draft() && target_shape.head_dim == 256 &&
                (target_shape.heads == 8 * target_shape.kv_heads || target_shape.heads == 12 * target_shape.kv_heads);

            const CudaKvExpertPlan kv_plan = solve_cuda_kv_expert_plan(plan_in);
            cuda_moe_offload = (plan_in.experts_per_layer > 0 && kv_plan.estimated_gpu_experts < plan_in.experts_per_layer);
            o.kv_gpu_mb = kv_plan.resolved_kv_gpu_mb;
            if (o.kv_host_mb == QWENEDGE_KV_BUDGET_AUTO) {
                int resolved_host = kv_plan.resolved_kv_host_mb;
                if (!use_kv_ssd && draft_weights && !mtp && o.kv_gpu_mb == 0 && resolved_host >= kv_plan.full_kv_mb) {
                    const Shape ds(*draft_weights);
                    uint64_t draft_bytes = 0;
                    const int draft_cap = draft_weights->architecture.dflash2()
                                              ? std::min(o.context, ds.window + 8)
                                              : o.context;
                    for (int i = 0; i < ds.layers; ++i) {
                        if (!ds.recurrent[i])
                            draft_bytes +=
                                qsa_kv_row_bytes(ds.head_dim, ds.kv_heads, QsaKvFormat::F16) * uint64_t(draft_cap);
                    }
                    const int draft_mb = int((draft_bytes + (1ull << 20) - 1ull) >> 20);
                    const uint64_t os_margin = std::max<uint64_t>(4ull << 30, plan_in.available_host_ram_bytes / 10ull);
                    const uint64_t headroom =
                        plan_in.available_host_ram_bytes > (os_margin + plan_in.host_model_weight_bytes)
                            ? (plan_in.available_host_ram_bytes - os_margin - plan_in.host_model_weight_bytes)
                            : 0ull;
                    if ((uint64_t(resolved_host + draft_mb) << 20) <= headroom) resolved_host += draft_mb;
                }
                o.kv_host_mb = resolved_host;
            }
            planned_gpu_kv_bytes = kv_plan.estimated_gpu_kv_bytes;
            pinned_host_ring_mode = (kv_plan.mode == CudaKvPlanMode::GpuHotPlusPinnedHost);
            if (o.debug || kv_plan.mode == CudaKvPlanMode::GpuHotPlusPinnedHost ||
                kv_plan.mode == CudaKvPlanMode::TieredSsd) {
                std::fprintf(stderr,
                             "CUDA KV auto plan: mode=%s kv_gpu_mb=%d kv_host_mb=%d est_slots=%d (%s)\n",
                             cuda_kv_plan_mode_name(kv_plan.mode), kv_plan.resolved_kv_gpu_mb,
                             kv_plan.resolved_kv_host_mb, kv_plan.estimated_gpu_experts,
                             kv_plan.rationale.c_str());
            }
        }
    }
#endif
    KvBudget kv_budget{o.kv_gpu_mb, o.kv_host_mb};
    target_host_kv =
        kv_budget.plan(model, o.context, bool(devices.gpu), o.cpu_kv, cb, false, tree_dflash, use_kv_ssd, o.kv_format);
    if (draft_weights) {
#ifdef QWENEDGE_HAS_CUDA
        if (pinned_host_ring_mode && !use_kv_ssd && !mtp && !o.cpu_kv && o.kv_gpu_mb > 0) {
            KvBudget draft_budget{QWENEDGE_KV_BUDGET_UNLIMITED, o.kv_host_mb};
            draft_host_kv = draft_budget.plan(*draft_weights, o.context, bool(devices.gpu), o.cpu_kv, cb, true,
                                              tree_dflash, false, QsaKvFormat::F16);
        } else
#endif
        {
            draft_host_kv = kv_budget.plan(*draft_weights, o.context, bool(devices.gpu), o.cpu_kv, cb, true,
                                           tree_dflash, mtp && use_kv_ssd, mtp ? o.kv_format : QsaKvFormat::F16);
        }
    }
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
                                  o.cpu_kv, use_kv_ssd, KvBudget::remaining(o.kv_gpu_mb, kv_budget.gpu_bytes),
                                  planned_gpu_kv_bytes);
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
    const auto valid_mtp_head = [](const Tensor *v) {
        return (v->type == GGML_TYPE_Q6_K && v->ne[0] == 2048) ||
               (v->type == GGML_TYPE_Q8_0 && v->ne[0] > 0 && v->ne[0] % 32 == 0) ||
               (v->type == GGML_TYPE_BF16 && v->ne[0] > 0 && v->ne[0] % 8 == 0);
    };
#endif
    model.mtp_full_vocab = (o.mtp_vocab_tiles == 0);
    const bool is_dflash2 = draft_weights && draft_weights->architecture.dflash2();
    bool tiled_draft = mtp;
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    tiled_draft = tiled_draft || is_dflash2;
#endif
    if (o.mtp_vocab_tiles > 0) {
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        auto *v = model.output_weight();
#ifdef QWENEDGE_HAS_CUDA
        const bool head_ok = valid_mtp_head(v);
#else
        const bool head_ok = (v->type == GGML_TYPE_Q6_K || v->type == GGML_TYPE_Q8_0) && valid_mtp_head_dim(v->ne[0]);
#endif
        if (!devices.gpu || !tiled_draft || width < 1 || model.architecture.graph == BlockGraph::FeatureDraft ||
            !head_ok || v->ne[1] % model.mtp_tile_width ||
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
#ifdef QWENEDGE_HAS_CUDA
        const bool head_ok = valid_mtp_head(v);
        const bool head_gpu = v->buffer && !ggml_backend_buffer_is_host(v->buffer);
#else
        const bool head_ok = (v->type == GGML_TYPE_Q6_K || v->type == GGML_TYPE_Q8_0) && valid_mtp_head_dim(v->ne[0]);
        const bool head_gpu = model.dense_plane_weights.contains(v) ||
                              (v->buffer && !ggml_backend_buffer_is_host(v->buffer));
#endif
        if (head_ok && v->ne[1] >= 49152 &&
            v->ne[1] % model.mtp_tile_width == 0 && head_gpu) {
#ifdef QWENEDGE_HAS_METAL
            const int default_tiles = is_dflash2 ? 224 : 288;
            model.mtp_vocab_tiles = std::min<int>(default_tiles, int(v->ne[1] / model.mtp_tile_width));
#else
            // On CUDA greedy Q8_0 heads (K=2048/2560), DFlash2 & Qwen4Exp MTP use the exact 2-pass Q80P
            // full-vocab argmax/top-16 kernel directly, avoiding target tile screening and subset drops.
            const bool fused_q80p_dflash =
                (is_dflash2 || (mtp && model.architecture.graph == BlockGraph::HyperConnection)) &&
                !o.sampling.needs_logits() &&
                v->type == GGML_TYPE_Q8_0 && (v->ne[0] == 2048 || v->ne[0] == 2560) && v->ne[1] >= 49152;
            if (!fused_q80p_dflash) {
                constexpr int default_tiles = 256;
                model.mtp_vocab_tiles = std::min<int>(default_tiles, int(v->ne[1] / model.mtp_tile_width));
            }
#endif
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
                                ssd_host_mb, std::max(o.prefill_rows, width + 1), o.kv_format);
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
void Session::State::configure_metal_batch(bool measure_growth, bool auto_slots) {
    const bool wide_ssd = o.prefill_rows > 2048 && bool(kv_ssd);
    const bool resident_q8 = !kv_ssd && o.kv_format == QsaKvFormat::Q8 && mixed && o.resident < target->shape.experts;
    const bool resident_qsa =
        !kv_ssd && model.architecture.graph == BlockGraph::HyperConnection &&
        (o.kv_format == QsaKvFormat::F16 || resident_q8) &&
        o.context > target->shape.index_budget && o.prefill_rows <= 4096 &&
        std::none_of(target_host_kv.begin(), target_host_kv.end(), [](auto host) { return host; });
    if ((resident_qsa || (kv_ssd && !measure_growth)) && devices.gpu && !target->memory.host_buffer && !mtp &&
        !cb.place && !o.cpu_kv && !cb.host_kv && width < 8 && (!draft || drafter->architecture.dflash2())) {
        const auto &s = target->shape;
        bool supported = supports_metal_qsa_batch(s);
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
                if (solved_metal_chunks > 0 && kv_ssd) {
                    chunks = std::max(1, std::min(o.context / step, solved_metal_chunks));
                } else {
                    chunks = std::min(o.context / step, workspace >= 10'000'000'000ull  ? 4
                                                        : workspace >= 6'000'000'000ull ? 2
                                                                                        : 1);
                    if (step > 2048 && allowance < 14'000'000'000ull) chunks = std::min(chunks, 2);
                }
            }
            if (!resident_q8 || chunks > 1)
                target->memory.metal_batch = {.chunk_rows = step,
                                              .group_rows = step * chunks,
                                              .fp16_kernels = !resident_q8};
            if (kv_ssd && !kv_ssd->metal()) kv_ssd->enable_metal(devices, width + 1);
            // Shared hot buffers are already charged to Metal. When memory is auto-detected
            // on unified RAM, keep a light 128 MiB writeback/staging buffer; explicit
            // --available-memory-gib already carries its single unified reserve in ExpertBudget.
            if (auto_slots && kv_ssd && !expert_budget.user_specified) {
                constexpr size_t reserve = size_t(128) << 20;
                expert_budget.limit -= std::min(expert_budget.limit, reserve);
            }
        }
    }
    if (tree_dflash && kv_ssd && !kv_ssd->metal())
        throw std::invalid_argument("DFlash tree requires the Metal QSA SSD graph");
    if (kv_ssd && kv_ssd->is_q8() && !kv_ssd->metal())
        throw std::invalid_argument("--kv-q8 1 with --kv-ssd-dir requires the Metal QSA SSD graph");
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
#ifdef QWENEDGE_HAS_METAL
    const bool ubatch_auto = o.prefill_rows == 0;
    const auto auto_plan = resolve_metal_auto_plan(draft_weights);
#else
    if (o.prefill_rows == 0) o.prefill_rows = 2048;
#endif
    const auto kv_budget = plan_kv(draft_weights);
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    CodebookPlacement codebooks;
#ifdef QWENEDGE_HAS_CUDA
    if (drafter && drafter->mapped_dflash_codebooks) {
        codebooks.bytes = drafter->dflash_codebook_device_bytes(devices);
        codebooks.host_read_bytes =
            selector_codebook_traffic(width, drafter->number(drafter->architecture.key("selector_top_k")),
                                      ggml_row_size(GGML_TYPE_BF16, drafter->number(drafter->architecture.key("selector_rank"))));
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
                          .kv_gpu_mb = [&]() {
                              if (o.kv_gpu_mb <= 0 || !mtp || !draft_weights) return o.kv_gpu_mb;
                              const Shape ts(model), ds(*draft_weights, true);
                              int tq = 0, dq = 0;
                              for (int i = 0; i < ts.layers; ++i)
                                  if (!ts.recurrent[i] && ts.qsa_ratio(i) > 0) ++tq;
                              for (int i = 0; i < ds.layers; ++i)
                                  if (!ds.recurrent[i] && ds.qsa_ratio(i) > 0) ++dq;
                              return (tq > 0 && dq > 0) ? std::max(1, (o.kv_gpu_mb * tq) / (tq + dq)) : o.kv_gpu_mb;
                          }(),
                          .kv_host_mb = o.kv_host_mb,
                          .taps = taps,
                          .capture_final = mtp,
                          .capture_decode = draft_weights && (draft_weights->architecture.dflash2() || mtp),
                          .capture_hc_mean = draft_weights && draft_weights->architecture.hc_mean_capture,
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
                                  .kv_gpu_mb = o.kv_gpu_mb,
                                  .kv_host_mb = o.kv_host_mb,
                                  .capture_decode = main.capture_decode,
                                  .capture_psi = !o.psi_weights.empty(),
                                  .source = &target->memory};
            draft = std::make_unique<Runner>(devices, *draft_weights, model, cb, proposal);
        }
        bind_sampler(*target, draft.get());
    };
#ifdef QWENEDGE_HAS_METAL
    const size_t budget_before_metal_batch = expert_budget.limit;
#endif
    auto build_and_plan = [&]() {
        const bool measure_growth = auto_slots && (capacity != o.context || allocated_prefill != o.prefill_rows);
        create_runners(auto_slots ? o.context : capacity, auto_slots ? o.prefill_rows : allocated_prefill, measure_growth);
#ifdef QWENEDGE_HAS_METAL
        configure_metal_batch(measure_growth, auto_slots);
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
        if (split && !o.psi_weights.empty()) {
            if (!split->load_psi_bridge(o.psi_weights))
                throw std::runtime_error("Failed to load --psi-weights: " + o.psi_weights);
        }
#endif
    };
    build_and_plan();
#ifdef QWENEDGE_HAS_METAL
    if (ubatch_auto && auto_plan.est_pin1 && o.prefill_rows == 4096 && auto_slots && split &&
        split->pinned_layers() == 0) {
        log_metal_info(
            "Metal auto plan validation: ubatch=4096 dropped Layer-0 pin=1; downgrading to ubatch=2048\n");
        split.reset();
        draft.reset();
        target.reset();
        expert_budget.limit = budget_before_metal_batch;
        o.prefill_rows = 2048;
        allocated_prefill = 2048;
        solved_metal_chunks = 0;
        build_and_plan();
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu) {
        if (draft && drafter && drafter->architecture.dflash2()) {
            const int inj_rows = std::min(draft->memory.capacity, std::max(1, draft->shape.window - 1));
            draft->prewarm_plan(Pass::Inject, inj_rows, false);
        }
        if (split && split->fully_resident()) {
            const int pf_rows = std::min(o.prefill_rows + (o.prefill_rows >= 8192 ? 1024 : 0), target->memory.capacity);
            target->prewarm_plan(Pass::Prefill, pf_rows, true);
        }
    }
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
    if (devices.gpu && (!split || split->fully_resident()) && !o.sampling.needs_logits()) {
        if (auto *head = model.output_weight()) native::q80p_ensure_proxy2(head);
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
                     width, model.mtp_vocab_tiles, qsa_kv_format_name(o.kv_format),
                     int(o.sampling.greedy), o.sampling.repeat_penalty);
        if (!o.sampling.greedy)
            std::fprintf(stderr, "QWENEDGE_DEBUG seed=%llu temperature=%g top_k=%d top_p=%g min_p=%g\n",
                         static_cast<unsigned long long>(sampler.seed()), o.sampling.temperature, o.sampling.top_k,
                         o.sampling.top_p, o.sampling.min_p);
    }
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu) {
        native::cuda_warmup_prefill_ops();
        native::qsa_cuda_warmup_prefill(o.prefill_rows > 0 ? o.prefill_rows : 4096);
        native::cuda_warmup_dense_ops();
        native::cuda_warmup_gdn_ops();
        native::cuda_warmup_router_ops();
    }
#endif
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
        q4_graph = table && (table->type == GGML_TYPE_IQ4_NL || table->type == GGML_TYPE_Q8_0) && table->buffer &&
                   ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table);
        q4_proposal = true;
    }
#endif
    bool joined_mtp = false;
#ifdef QWENEDGE_HAS_CUDA
    joined_mtp = mtp && split_active && experts->resident_slots() > 0 && !cb.place &&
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
