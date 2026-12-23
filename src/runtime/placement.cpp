#include "placement.hpp"
#include "session_state.hpp"
#ifdef QWENEDGE_HAS_METAL
#include <unistd.h>
#endif
#include <algorithm>

namespace qwenedge {
using namespace native;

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
    const int prefill = o.prefill_rows > 0 ? o.prefill_rows : 2048;
    const int rows = std::min(std::max(prefill, slots), ctx);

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
#ifdef QWENEDGE_HAS_CUDA
                const size_t idx_eb = (ratio == 4 && s.index_dim == 128 && s.index_heads == 4 && s.head_dim == 256 &&
                                       o.dflash_strategy != DFlashStrategy::Tree && qsa_cuda_fp8_index_supported())
                    ? sizeof(uint8_t) : sizeof(uint16_t);
                state += size_t(ctx / ratio + 64) * size_t(s.index_dim) * idx_eb + 64 * size_t(s.index_dim) * sizeof(uint16_t);
#else
                state += (size_t(ctx / ratio + 64) + 64) * size_t(s.index_dim) * sizeof(uint16_t);
#endif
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
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
void Session::State::create_experts(const MeasureExpertGraphs &measure, CodebookPlacement &codebooks) {
    const bool use_kv_ssd = !o.kv_ssd_dir.empty();
    ExpertConfig cfg;
    cfg.resident = o.resident;
    cfg.threads = o.expert_threads ? o.expert_threads : o.threads;
    cfg.prefetch = o.prefetch;
    cfg.movable = cb.place != nullptr;
    cfg.staging = o.context >= kDualPrefillThreshold;
    cfg.workspace_rows = std::min(std::max(o.prefill_rows, width + 1), o.context);
    if (grow_q4_context || (use_kv_ssd && compact_q4)) trim_experts_above = 256;
#ifdef QWENEDGE_HAS_METAL
    cfg.workspace_rows = std::max(cfg.workspace_rows, std::min(16, o.context));
    cfg.cpu_cap = o.cpu_expert_cap < 0 ? 0 : o.cpu_expert_cap;
    cfg.staging &= o.prefill_rows >= metal_min_staged_rows;
    cfg.build_miss_grid = model.architecture.graph == BlockGraph::HyperConnection &&
                          (use_kv_ssd || (!o.cpu_kv && !cb.place && !cb.host_kv));
#else
    cfg.cpu_cap = o.cpu_expert_cap < 0 ? 8 : o.cpu_expert_cap;
    cfg.pin_layers = o.pin_layers;
    cfg.codebooks = codebooks.bytes ? &codebooks : nullptr;
    hw_plan.expert_threads = cfg.threads;
    hw_plan.threads = o.threads;
    if (cfg.pin_layers >= 0) hw_plan.pin_layers = cfg.pin_layers;
    if (cfg.resident < 0 && cfg.pin_layers >= 0 && !o.available_memory) cfg.resident = hw_plan.gpu_experts;
    if (grow_q4_context) cfg.workspace_rows = std::min(cfg.workspace_rows, 128);
    if (compact_q4 && drafter && drafter->architecture.dflash2()) trim_experts_above = 256;
    cfg.prefill_rows = std::min(o.prefill_rows, o.context);
    cfg.decode_rows = trim_experts_above ? std::max(width + 1, std::min(cfg.prefill_rows, trim_experts_above))
                                         : std::max(cfg.workspace_rows, cfg.prefill_rows);
#endif
    expert_workspace_rows = cfg.workspace_rows;
    split = make_experts(model, devices.fast(), cfg, measure, expert_budget);
#ifdef QWENEDGE_HAS_CUDA
    if (split) hw_plan.gpu_experts = split->resident_slots();
    if (split && split->supports_autotune()) {
        // Model-agnostic prior when GPU cache holds <50% of experts on high-core hosts:
        // start at p=0 (avoid speculative PCIe pollution until replay proves prefetch gain)
        // and cap auto cpu_cap <= cfg.threads so entry_budget is never accidentally triggered.
        const bool low_cache_ratio =
            model.dimensions.experts > 0 && split->resident_slots() * 2 < model.dimensions.experts;
        const int high_cap = std::min(32, std::max(8, cfg.threads));
        int init_prefetch = cfg.prefetch;
        int init_cpu_cap = cfg.cpu_cap;
        if (low_cache_ratio && cfg.threads >= 16) {
            if (!o.prefetch_explicit && !has_loaded_profile) init_prefetch = 0;
            if (o.cpu_expert_cap < 0) init_cpu_cap = high_cap;
        }
        const auto *init_costs = has_loaded_profile ? &loaded_profile.costs : nullptr;
        const int eff_c_max = (low_cache_ratio && cfg.threads >= 16)
                                  ? std::max(hw_plan.c_max, high_cap)
                                  : hw_plan.c_max;
        if (o.offline_calibration_mode) {
            autotune.init(AutotuneController::Mode::OfflineCalibration, split.get(), {init_prefetch, init_cpu_cap},
                          model.dimensions.used, cfg.threads, hw_plan.p_max, eff_c_max, init_costs);
        } else if (!o.no_online_tune && !cb.place) {
            autotune.init(AutotuneController::Mode::Online, split.get(), {init_prefetch, init_cpu_cap},
                          model.dimensions.used, cfg.threads, hw_plan.p_max, eff_c_max, init_costs);
        } else {
            split->set_tuning_policy(init_prefetch, init_cpu_cap,
                                     /*fixed_policy=*/true, /*tunable_graph=*/false);
            if (low_cache_ratio && cfg.threads >= 32 && init_cpu_cap >= 16) {
                split->set_cold_policy(2, 4);
            }
        }
    }
#endif
}
#endif

} // namespace qwenedge
