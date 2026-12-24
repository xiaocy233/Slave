#include "offload/autotune.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "offload/kv_ssd.hpp"
#endif
#include "graph/execution_limits.hpp"
#include "ggml.h"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cpu/cpu_pool.hpp"
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace qwenedge::native {

double ShapeCostModel::get_demand_us() const {
    if (demand_copy_us.count > 0) return demand_copy_us.value;
    // Soft hardware prior (~12.0 GB/s effective 12-SM PCIe Gen4 H2D burst + 4 us floor).
    return 4.0 + double(expert_bytes) / 12000.0;
}

double ShapeCostModel::get_prefetch_us() const {
    if (prefetch_copy_us.count > 0) return prefetch_copy_us.value;
    if (demand_copy_us.count > 0) return demand_copy_us.value * 1.22; // 4-SM vs 12-SM stream ratio
    return 5.0 + double(expert_bytes) / 9600.0;
}

double ShapeCostModel::get_gpu_us(int rows) const {
    const int b = std::clamp(rows, 1, kTuneMaxRows);
    if (gpu_us[b].count > 0) return gpu_us[b].value;
    // Interpolate or scale gently from nearest observed batch width.
    int lo = b - 1, hi = b + 1;
    while (lo >= 1 && gpu_us[lo].count == 0) --lo;
    while (hi <= kTuneMaxRows && gpu_us[hi].count == 0) ++hi;
    if (lo >= 1 && hi <= kTuneMaxRows) {
        return gpu_us[lo].value +
               (gpu_us[hi].value - gpu_us[lo].value) * double(b - lo) / double(hi - lo);
    }
    if (lo >= 1) return gpu_us[lo].value * (1.0 + 0.08 * double(b - lo));
    if (hi <= kTuneMaxRows) return gpu_us[hi].value / (1.0 + 0.08 * double(hi - b));
    return 52.0 + 5.0 * double(b);
}

double ShapeCostModel::get_cpu_us(int assignments, int cpu_threads) const {
    if (assignments <= 0) return 0.0;
    if (assignments < int(cpu_exact_us.size()) && cpu_exact_us[assignments].count >= 2)
        return cpu_exact_us[assignments].value;

    // Interpolate between adjacent observed counts when available, or use fitted affine model.
    const int max_idx = int(cpu_exact_us.size()) - 1;
    const int clamped = std::min(assignments, max_idx);
    int lo = clamped - 1, hi = clamped + 1;
    while (lo >= 1 && cpu_exact_us[lo].count == 0) --lo;
    while (hi <= max_idx && cpu_exact_us[hi].count == 0) ++hi;
    if (assignments <= max_idx && cpu_exact_us[assignments].count == 1) {
        if (lo >= 1 && hi <= max_idx) {
            const double interp = cpu_exact_us[lo].value +
                (cpu_exact_us[hi].value - cpu_exact_us[lo].value) * double(assignments - lo) / double(hi - lo);
            return 0.5 * (cpu_exact_us[assignments].value + interp);
        }
        return cpu_exact_us[assignments].value;
    }
    if (lo >= 1 && hi <= max_idx && assignments <= max_idx) {
        return cpu_exact_us[lo].value +
               (cpu_exact_us[hi].value - cpu_exact_us[lo].value) * double(assignments - lo) / double(hi - lo);
    }
    if (cpu_slope_us.count > 0) {
        const double base = cpu_base_us.count > 0 ? cpu_base_us.value : 22.0;
        return std::max(10.0, base + cpu_slope_us.value * double(assignments));
    }
    if (lo >= 1) {
        const double per = cpu_exact_us[lo].value / double(lo);
        return cpu_exact_us[lo].value + per * double(assignments - lo);
    }
    if (hi <= max_idx) {
        return cpu_exact_us[hi].value * double(assignments) / double(hi);
    }
    const double eff_bw_mb_s = std::min(38000.0, 5200.0 * double(std::max(1, cpu_threads)));
    return 24.0 + (double(expert_bytes) * double(assignments)) / eff_bw_mb_s;
}

double ShapeCostModel::get_sync_us() const {
    return sync_us.count > 0 ? sync_us.value : 10.0;
}

std::string DeviceCostProfile::make_shape_key(int gate_type, int up_type, int down_type, uint64_t expert_bytes) {
    return std::string(ggml_type_name(static_cast<ggml_type>(gate_type))) + ":" +
           ggml_type_name(static_cast<ggml_type>(up_type)) + ":" +
           ggml_type_name(static_cast<ggml_type>(down_type)) + ":" +
           std::to_string(expert_bytes);
}

double DeviceCostProfile::get_residual_us(int rows) const {
    const int b = std::clamp(rows, 1, kTuneMaxRows);
    if (residual_us[b].count > 0) return residual_us[b].value;
    for (int d = 1; d <= kTuneMaxRows; ++d) {
        if (b - d >= 1 && residual_us[b - d].count > 0)
            return residual_us[b - d].value * (1.0 + 0.06 * d);
        if (b + d <= kTuneMaxRows && residual_us[b + d].count > 0)
            return residual_us[b + d].value / (1.0 + 0.06 * d);
    }
    return 2400.0;
}

ShapeCostModel &DeviceCostProfile::ensure_shape(const std::string &key, uint64_t expert_bytes, int threads) {
    auto &s = shapes[key];
    if (s.key.empty()) {
        s.key = key;
        s.expert_bytes = expert_bytes;
    }
    if (cpu_threads <= 0) cpu_threads = std::max(1, threads);
    return s;
}

const ShapeCostModel *DeviceCostProfile::find_shape(const std::string &key) const {
    auto it = shapes.find(key);
    return it == shapes.end() ? nullptr : &it->second;
}

namespace {

uint64_t estimate_single_memory_vram(const Weights &w, const Shape &s, int cap, int width,
                                     int prefill_rows, bool cpu_kv, bool use_kv_ssd,
                                     bool exclude_qsa_kv_data = false) {
    const int slots = width + 1;
    uint64_t bytes = 0;
    for (int i = 0; i < s.layers; ++i) {
        if (s.recurrent[i]) {
            auto *kernel = w.find("blk." + std::to_string(i) + ".ssm_conv1d.weight");
            if (kernel) bytes += uint64_t(kernel->ne[0] - 1) * uint64_t(kernel->ne[1]) * uint64_t(slots) * 4ull;
            const uint64_t state_size = uint64_t(s.state_dim) * uint64_t(s.state_dim) * uint64_t(s.v_groups);
            const uint64_t record_size = uint64_t(s.v_groups) * uint64_t(2 * s.state_dim + 4);
            const uint64_t compact_bytes = (state_size + 2ull * uint64_t(slots) * record_size) * 4ull;
            const uint64_t full_bytes = state_size * uint64_t(slots) * 4ull;
            bytes += (s.hc == 4 && width > 0 && !cpu_kv) ? compact_bytes : full_bytes;
        } else if (!cpu_kv) {
            const int global_layer = i + s.first_layer;
            const int ratio = !s.ratios.empty() ? s.ratios[global_layer] : 0;
            if (ratio > 0 && (use_kv_ssd || exclude_qsa_kv_data)) {
                const int ring_cap = use_kv_ssd
                                         ? ((std::max(prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64
                                         : std::max(2112, ((std::max(prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64);
                const uint64_t max_groups = (uint64_t(cap) + uint64_t(ratio) - 1) / uint64_t(ratio);
#ifdef QWENEDGE_HAS_CUDA
                const uint64_t idx_eb = (ratio == 4 && s.index_dim == 128 && s.index_heads == 4 && s.head_dim == 256 && qsa_cuda_fp8_index_supported()) ? 1ull : 2ull;
                bytes += uint64_t(s.index_dim) * (uint64_t(ring_cap) * 2ull + max_groups * idx_eb);
#else
                bytes += uint64_t(s.index_dim) * (uint64_t(ring_cap) + max_groups) * 2ull;
#endif
            } else {
                bytes += 2ull * uint64_t(s.kv_heads * s.head_dim) * uint64_t(cap) * 2ull;
                if (ratio > 0) {
                    const int ring_cap = std::max(2112, ((std::max(prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64);
                    const uint64_t max_groups = (uint64_t(cap) + uint64_t(ratio) - 1) / uint64_t(ratio);
#ifdef QWENEDGE_HAS_CUDA
                    const uint64_t idx_eb = (ratio == 4 && s.index_dim == 128 && s.index_heads == 4 && s.head_dim == 256 && qsa_cuda_fp8_index_supported()) ? 1ull : 2ull;
                    bytes += uint64_t(s.index_dim) * (uint64_t(ring_cap) * 2ull + max_groups * idx_eb);
#else
                    bytes += uint64_t(s.index_dim) * (uint64_t(ring_cap) + max_groups) * 2ull;
#endif
                }
            }
        }
        if (i == s.ple_layer) {
            auto *kernel = w.find("blk." + std::to_string(i) + ".ple_conv1d.weight");
            const int k0 = kernel ? int(kernel->ne[0]) : 4;
            bytes += uint64_t(k0 - 1) * uint64_t(s.ngram * s.hc * s.hidden) * uint64_t(slots) * 4ull;
        }
    }
    const int feat_rows = std::min(std::max(prefill_rows, slots), cap);
    bytes += uint64_t(s.hidden * s.hc) * uint64_t(feat_rows) * 4ull;
    if (s.first_layer) bytes += 2ull * uint64_t(s.hidden * s.hc) * 4ull;
    return bytes;
}

struct NonKvVramBreakdown {
    uint64_t state_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t headroom_bytes = 0;
};

NonKvVramBreakdown estimate_non_kv_vram_breakdown(const Weights &target, const Weights *drafter,
                                                  uint64_t total_vram_bytes, int context, int prefill_rows,
                                                  int draft_tokens, bool cpu_kv, bool use_kv_ssd, bool mixed,
                                                  bool exclude_qsa_kv_data) {
    NonKvVramBreakdown out{};
    const bool compact_q4 = total_vram_bytes > 0 && total_vram_bytes <= (uint64_t(10) << 30) &&
                            target.architecture.graph == BlockGraph::HyperConnection;
    const int eff_prefill = compact_q4 ? std::min(prefill_rows, 128) : prefill_rows;
    Shape target_shape(target);
    out.state_bytes = estimate_single_memory_vram(
        target, target_shape, context, draft_tokens, eff_prefill, cpu_kv, use_kv_ssd, exclude_qsa_kv_data);
    if (drafter) {
        const bool draft_mtp = !drafter->architecture.feature_draft();
        Shape draft_shape(*drafter, draft_mtp);
        const int draft_cap = drafter->architecture.dflash2()
                                  ? std::min(context, draft_shape.window + 8)
                                  : context;
        out.state_bytes += estimate_single_memory_vram(
            *drafter, draft_shape, draft_cap, 0, eff_prefill, cpu_kv,
            draft_mtp ? use_kv_ssd : false, draft_mtp ? exclude_qsa_kv_data : false);
    } else if (target.dimensions.mtp_blocks > 0 && draft_tokens > 0) {
        Shape mtp_shape(target, true);
        out.state_bytes += estimate_single_memory_vram(
            target, mtp_shape, context, 0, eff_prefill, cpu_kv, use_kv_ssd, exclude_qsa_kv_data);
    }

    if (mixed && target.dimensions.used > 0 && target.architecture.routed) {
        const auto &names = *target.architecture.routed;
        const auto *g0 = target.get(target.layer_name(0, names.gate));
        const uint64_t width = (g0->type == GGML_TYPE_I8) ? uint64_t(target.dimensions.hidden) : uint64_t(g0->ne[0]), inner = uint64_t(g0->ne[1]);
        const uint64_t work_rows = uint64_t(std::min(std::max(eff_prefill, draft_tokens + 1), context));
        const uint64_t fb_rows = std::min<uint64_t>(work_rows, 255);
        const uint64_t top_k = uint64_t(target.dimensions.used);
        out.workspace_bytes =
            fb_rows * width * 4ull +
            work_rows * (width / 32ull) * 36ull +
            (20ull << 20) +
            fb_rows * top_k * inner * 4ull +
            work_rows * top_k * (inner / 32ull) * 36ull +
            std::min<uint64_t>(fb_rows, 128) * top_k * width * 4ull;
    }

    const uint64_t approx_win = uint64_t(std::min(34816, std::max(context, 2048)));
    const uint64_t mask_arena = uint64_t(std::min(prefill_rows, 512)) * approx_win * 2ull;
    const uint64_t base_headroom = (total_vram_bytes <= (10ull << 30)) ? (960ull << 20)
                                 : (total_vram_bytes <= (18ull << 30)) ? (1152ull << 20)
                                                                       : (1536ull << 20);
    out.headroom_bytes = base_headroom + mask_arena;
    return out;
}

} // namespace

uint64_t estimate_cuda_non_kv_vram(
    const Weights &target,
    const Weights *drafter,
    Devices &devices,
    int context,
    int prefill_rows,
    int draft_width,
    bool cpu_kv,
    bool use_kv_ssd,
    bool mixed) {
    if (!devices.gpu) return 0;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free_b, &total_b);
#ifdef QWENEDGE_HAS_CUDA
    size_t cuda_free = 0, cuda_total = 0;
    if (cudaMemGetInfo(&cuda_free, &cuda_total) == cudaSuccess && cuda_total > 0) {
        free_b = cuda_free;
        total_b = cuda_total;
    }
#endif
    (void)free_b;
    const int draft_tokens = draft_width > 0 ? draft_width : 0;
    const auto b = estimate_non_kv_vram_breakdown(
        target, drafter, uint64_t(total_b), context, prefill_rows, draft_tokens, cpu_kv, use_kv_ssd, mixed, true);
    return b.state_bytes + b.workspace_bytes + b.headroom_bytes;
}

HardwareOffloadPlan plan_hardware_offload(
    const Weights &target,
    const Weights *drafter,
    Devices &devices,
    int context,
    int prefill_rows,
    int draft_width,
    int requested_pin_layers,
    int requested_resident,
    int requested_threads,
    int requested_expert_threads,
    int requested_mtp_tiles,
    bool cpu_kv,
    bool use_kv_ssd,
    int kv_gpu_mb,
    std::optional<uint64_t> planned_gpu_kv_bytes) {
    HardwareOffloadPlan plan{};
    plan.logical_cpu_cores = std::max(1u, std::thread::hardware_concurrency());
    plan.host_ram_available_bytes = uint64_t(expert_pack_budget()) * 4ull / 3ull;
    plan.total_moe_layers = target.dimensions.target_blocks();
    plan.experts_per_layer = target.dimensions.experts;
    plan.top_k = target.dimensions.used;
    plan.draft_tokens = draft_width > 0 ? draft_width : 3;

    // CPU & Expert worker thread recommendations.
    if (requested_threads > 0 && requested_expert_threads > 0) {
        plan.threads = requested_threads;
        plan.expert_threads = requested_expert_threads;
    } else if (requested_expert_threads > 0) {
        plan.expert_threads = requested_expert_threads;
        plan.threads = 1;
    } else {
        // Cap auto expert threads to GPU-local NUMA physical cores on Linux to avoid cross-socket NUMA traffic.
        int phys_cap = std::max(2, plan.logical_cpu_cores / 2);
#if defined(QWENEDGE_HAS_CUDA) && defined(__linux__)
        {
            int gpu_node = -1;
            char pci_id[32]{};
            if (cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), 0) == cudaSuccess) {
                for (char &ch : pci_id) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
                std::ifstream nf(std::string("/sys/bus/pci/devices/") + pci_id + "/numa_node");
                int parsed = -1;
                if (nf >> parsed && parsed >= 0 && parsed < 64) gpu_node = parsed;
            }
            const auto local_phys = discover_numa_physical_cores(gpu_node);
            if (local_phys.size() >= 2) phys_cap = int(local_phys.size());
        }
#endif
        // Leave 2 physical cores free on high-core NUMA sockets (host/CUDA thread + OS/driver)
        // to eliminate spin-wait preemption convoys under host load.
        const int target_workers = phys_cap >= 16 ? std::min(phys_cap - 2, 48) : (phys_cap >= 8 ? phys_cap : phys_cap - 1);
        plan.expert_threads = std::clamp(target_workers, 2, phys_cap);
        plan.threads = 1;
    }

    // MTP pruned vocabulary tile recommendation (lossless on target verification).
    plan.mtp_vocab_tiles = requested_mtp_tiles >= 0 ? requested_mtp_tiles : 0;
    if (requested_mtp_tiles < 0 && !drafter && target.dimensions.mtp_blocks == 1 &&
        target.architecture.graph == BlockGraph::HyperConnection) {
        auto *out_w = target.output_weight();
        if (out_w && out_w->type == GGML_TYPE_Q6_K && out_w->ne[0] == 2048 &&
            out_w->ne[1] % target.mtp_tile_width == 0 && out_w->ne[1] / target.mtp_tile_width >= 256) {
            plan.mtp_vocab_tiles = 256;
        }
    }

    plan.pin_layers = requested_pin_layers >= 0 ? std::min(requested_pin_layers, plan.total_moe_layers) : 1;
    plan.p_max = std::min(10, std::max(8, plan.top_k));
    plan.c_max = std::clamp(plan.expert_threads * 2, 4, 16);

    if (!devices.gpu || plan.experts_per_layer <= 0 || plan.top_k <= 0 || !target.architecture.routed) {
        plan.gpu_experts = std::max(0, requested_resident);
        return plan;
    }

    size_t free_b = 0, total_b = 0;
    auto *dev = ggml_backend_get_device(devices.fast());
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    plan.gpu_name = ggml_backend_dev_description(dev);
#ifdef QWENEDGE_HAS_CUDA
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        plan.gpu_name = prop.name;
        plan.sm_count = prop.multiProcessorCount;
        plan.cc_major = prop.major;
        plan.cc_minor = prop.minor;
    }
    size_t cuda_free = 0, cuda_total = 0;
    if (cudaMemGetInfo(&cuda_free, &cuda_total) == cudaSuccess && cuda_total > 0) {
        free_b = cuda_free;
        total_b = cuda_total;
    }
#endif
    plan.total_vram_bytes = total_b;
    plan.free_vram_after_backbone = free_b;
    plan.backbone_vram_bytes = total_b > free_b ? total_b - free_b : 0;

    // Exact Target + Draft state, split workspace, and headroom VRAM budget.
    const bool use_planned_kv = planned_gpu_kv_bytes.has_value();
    const auto breakdown = estimate_non_kv_vram_breakdown(
        target, drafter, uint64_t(total_b), context, prefill_rows, plan.draft_tokens, cpu_kv, use_kv_ssd,
        true, use_planned_kv);
    plan.state_vram_bytes = breakdown.state_bytes;
    if (use_planned_kv) {
        plan.state_vram_bytes += *planned_gpu_kv_bytes;
    } else if (use_kv_ssd && !cpu_kv) {
        const uint64_t ssd_gpu_cache = kv_gpu_mb > 0 ? (uint64_t(kv_gpu_mb) << 20)
                                     : kv_gpu_mb < 0 ? (192ull << 20) : 0ull;
        plan.state_vram_bytes += ssd_gpu_cache;
    }
    plan.workspace_vram_bytes = breakdown.workspace_bytes;
    plan.headroom_vram_bytes = breakdown.headroom_bytes;

    // Sum per-expert bytes across pinned layers and dynamic layers.
    const auto &names = *target.architecture.routed;
    std::vector<uint64_t> per_expert_layer_bytes(plan.total_moe_layers, 0);
    uint64_t all_experts_bytes = 0;
    for (int i = 0; i < plan.total_moe_layers; ++i) {
        const uint64_t eb = ggml_nbytes(target.get(target.layer_name(i, names.gate))) / plan.experts_per_layer +
                            ggml_nbytes(target.get(target.layer_name(i, names.up))) / plan.experts_per_layer +
                            ggml_nbytes(target.get(target.layer_name(i, names.down))) / plan.experts_per_layer;
        per_expert_layer_bytes[i] = eb;
        all_experts_bytes += eb * uint64_t(plan.experts_per_layer);
    }

    const uint64_t reserved = plan.state_vram_bytes + plan.workspace_vram_bytes + plan.headroom_vram_bytes;
    const uint64_t expert_budget = free_b > reserved ? (free_b - reserved) : 0;

    if (requested_resident >= 0) {
        plan.gpu_experts = std::clamp(requested_resident, 0, plan.experts_per_layer);
    } else if (expert_budget >= all_experts_bytes) {
        plan.gpu_experts = plan.experts_per_layer;
    } else {
        // Reduce pin_layers to 0 only if VRAM is too tight to hold 1 pinned layer + 16 slots/layer.
        while (plan.pin_layers > 0) {
            uint64_t pin_b = 0, dyn_unit_b = 0;
            for (int i = 0; i < plan.total_moe_layers; ++i) {
                if (i < plan.pin_layers) pin_b += per_expert_layer_bytes[i] * uint64_t(plan.experts_per_layer);
                else dyn_unit_b += per_expert_layer_bytes[i];
            }
            if (expert_budget > pin_b + 16ull * dyn_unit_b) break;
            --plan.pin_layers;
        }
        uint64_t pin_b = 0, dyn_unit_b = 0;
        for (int i = 0; i < plan.total_moe_layers; ++i) {
            if (i < plan.pin_layers) pin_b += per_expert_layer_bytes[i] * uint64_t(plan.experts_per_layer);
            else dyn_unit_b += per_expert_layer_bytes[i];
        }
        if (dyn_unit_b == 0) {
            plan.gpu_experts = plan.experts_per_layer;
        } else if (expert_budget <= pin_b) {
            plan.gpu_experts = 16;
        } else {
            const uint64_t raw_slots = (expert_budget - pin_b) / dyn_unit_b;
            plan.gpu_experts = int(std::clamp<uint64_t>(raw_slots, 16, uint64_t(plan.experts_per_layer)));
        }
    }

    plan.pinned_expert_bytes = 0;
    plan.dynamic_expert_bytes = 0;
    for (int i = 0; i < plan.total_moe_layers; ++i) {
        if (i < plan.pin_layers)
            plan.pinned_expert_bytes += per_expert_layer_bytes[i] * uint64_t(plan.experts_per_layer);
        else
            plan.dynamic_expert_bytes += per_expert_layer_bytes[i] * uint64_t(plan.gpu_experts);
    }
    return plan;
}

AutotuneController::SimLayerState AutotuneController::SimLayerState::from_snapshot(
    const LayerCacheSnapshot &s) {
    SimLayerState st;
    st.total = s.total_experts;
    st.cap = s.capacity;
    st.dynamic = s.dynamic;
    st.epoch = s.epoch;
    st.expert_bytes = s.expert_bytes;
    st.shape_key = DeviceCostProfile::make_shape_key(s.gate_type, s.up_type, s.down_type, s.expert_bytes);
    if (st.total <= 256) {
        std::fill(st.slots.begin(), st.slots.end(), -1);
        std::fill(st.owner.begin(), st.owner.end(), -1);
        for (int i = 0; i < st.total && i < int(s.slots.size()); ++i) {
            st.slots[i] = s.slots[i];
            if (s.slots[i] >= 0 && s.slots[i] < 256) st.owner[s.slots[i]] = i;
        }
        for (int i = 0; i < st.total && i < int(s.frequency.size()); ++i) st.freq[i] = s.frequency[i];
        for (int i = 0; i < st.total && i < int(s.last_use.size()); ++i) st.last_use[i] = s.last_use[i];
        for (int i = 0; i < st.total && i < int(s.last_routed.size()); ++i) st.last_routed[i] = s.last_routed[i];
        st.pref_epoch.fill(-1);
    } else {
        st.ext_slots.assign(s.slots.begin(), s.slots.end());
        st.ext_owner.assign(std::max(1, st.cap), -1);
        for (int i = 0; i < int(st.ext_slots.size()); ++i)
            if (st.ext_slots[i] >= 0 && st.ext_slots[i] < st.cap) st.ext_owner[st.ext_slots[i]] = i;
        st.ext_freq.assign(s.frequency.begin(), s.frequency.end());
        st.ext_last_use.assign(s.last_use.begin(), s.last_use.end());
        st.ext_last_routed.assign(s.last_routed.begin(), s.last_routed.end());
        st.ext_pref_epoch.assign(st.ext_slots.size(), -1);
    }
    return st;
}

void AutotuneController::SimLayerState::step(const uint16_t *ids, int n_ids, int rows, int limit,
                                             bool predict, int cpu_cap, int &out_loads,
                                             int &out_cpu_jobs, int max_cold_rows, int demand_cap,
                                             int *out_pref_hits) {
    out_loads = 0;
    out_cpu_jobs = 0;
    if (out_pref_hits) *out_pref_hits = 0;
    if (!dynamic || total <= 0 || n_ids <= 0) return;
    if (predict && limit <= 0) return;

    if (!predict) ++epoch;

    int32_t *sl = total <= 256 ? slots.data() : ext_slots.data();
    int32_t *ow = total <= 256 ? owner.data() : ext_owner.data();
    int32_t *fr = total <= 256 ? freq.data() : ext_freq.data();
    int32_t *lu = total <= 256 ? last_use.data() : ext_last_use.data();
    int32_t *lr = total <= 256 ? last_routed.data() : ext_last_routed.data();
    int32_t *pe = total <= 256 ? pref_epoch.data() : ext_pref_epoch.data();

    const int n_exp = std::min(total, 1024);
    if (!predict && epoch > 1 && ((epoch - 1) & 7) == 0) {
        for (int e = 0; e < n_exp; ++e) fr[e] >>= 1;
    }

    // Sparse vote table: only clear the <= 64 touched entries at exit.
    thread_local int votes_buf[1024]{};
    int first_buf[1024];
    int touched[kTuneMaxRouteIds];
    int n_touched = 0;

    for (int j = 0; j < n_ids; ++j) {
        const int e = ids[j];
        if (e >= 0 && e < n_exp) {
            if (votes_buf[e]++ == 0) {
                first_buf[e] = j;
                touched[n_touched++] = e;
            }
        }
    }
    // Insertion-sort <= 32 touched IDs so rank_cpu matches warp-ascending order identically.
    for (int i = 1; i < n_touched; ++i) {
        const int v = touched[i];
        int j = i - 1;
        while (j >= 0 && touched[j] > v) {
            touched[j + 1] = touched[j];
            --j;
        }
        touched[j + 1] = v;
    }

    struct KeyId {
        uint64_t key;
        int id;
    };
    KeyId misses[kTuneMaxRouteIds];
    KeyId victims[1024];
    int n_misses = 0, n_victims = 0;

    const int eff_epoch = epoch + int(predict);
    const int eff_cpu_cap = rows <= 8 ? cpu_cap : 0;
    const bool protect_previous = predict && epoch > 0;
    int rank_cpu = 0;

    int pref_hits = 0;
    for (int t = 0; t < n_touched; ++t) {
        const int e = touched[t];
        if (sl[e] >= 0) {
            if (!predict && pe[e] == epoch) ++pref_hits;
        } else {
            const int used = votes_buf[e];
            const bool recent = lr[e] > 0 && lr[e] == eff_epoch - 1;
            const bool candidate = eff_cpu_cap > 0 && used > 0 && used <= max_cold_rows && !recent;
            const bool on_cpu = candidate && (rank_cpu < eff_cpu_cap);
            if (candidate) ++rank_cpu;
            if (!predict && on_cpu) {
                ++out_cpu_jobs;
            } else if (!on_cpu) {
                const uint64_t key = (uint64_t(uint32_t(std::max(0, rows - used))) << 32) |
                                     uint32_t(first_buf[e]);
                misses[n_misses++] = {key, e};
            }
        }
    }

    if (n_misses > 0) {
        const int n_slots = std::min(cap, n_exp);
        for (int s_idx = 0; s_idx < n_slots; ++s_idx) {
            const int e = ow[s_idx];
            if (e >= 0 && votes_buf[e] == 0 && !(protect_previous && lu[e] >= epoch)) {
                const uint64_t key = (uint64_t(uint32_t(fr[e])) << 42) |
                                     (uint64_t(uint32_t(lu[e])) << 10) | uint32_t(s_idx);
                victims[n_victims++] = {key, e};
            }
        }
    }

    const int demand_lim = (demand_cap > 0 && eff_cpu_cap > 0) ? std::min(n_misses, demand_cap) : n_misses;
    const int loads = std::min(n_victims, predict ? std::min(n_misses, limit) : demand_lim);
    if (loads > 0) {
        for (int k = 0; k < loads; ++k) {
            int best_m = k;
            for (int j = k + 1; j < n_misses; ++j)
                if (misses[j].key < misses[best_m].key) best_m = j;
            if (best_m != k) std::swap(misses[k], misses[best_m]);

            int best_v = k;
            for (int j = k + 1; j < n_victims; ++j)
                if (victims[j].key < victims[best_v].key) best_v = j;
            if (best_v != k) std::swap(victims[k], victims[best_v]);

            const int src = misses[k].id;
            const int old = victims[k].id;
            const int dst = sl[old];
            sl[old] = -1;
            sl[src] = dst;
            ow[dst] = src;
            lu[src] = epoch;
            if (predict) pe[src] = epoch + 1;
        }
    }
    out_loads = loads;
    if (out_pref_hits) *out_pref_hits = pref_hits;

    for (int t = 0; t < n_touched; ++t) {
        const int e = touched[t];
        if (!predict) {
            if (sl[e] >= 0) {
                fr[e] += votes_buf[e];
                lu[e] = epoch;
            }
            lr[e] = epoch;
        }
        votes_buf[e] = 0;
    }
}

void AutotuneController::init(Mode mode,
                              Experts *experts,
                              PolicyPair initial_policy,
                              int top_k,
                              int expert_threads,
                              int p_max,
                              int c_max,
                              const DeviceCostProfile *initial_costs) {
    mode_ = (experts && experts->supports_autotune()) ? mode : Mode::Disabled;
    experts_ = mode_ == Mode::Disabled ? nullptr : experts;
    top_k_ = std::max(1, top_k);
    expert_threads_ = std::max(1, expert_threads);
    p_max_ = std::clamp(p_max, 0, 16);
    c_max_ = std::clamp(c_max, 0, 32);
    policy_.prefetch = std::clamp(initial_policy.prefetch, 0, p_max_);
    policy_.cpu_cap = std::clamp(initial_policy.cpu_cap, 0, c_max_);

    if (initial_costs) {
        costs_ = *initial_costs;
    } else {
        costs_ = {};
    }
    costs_.cpu_threads = expert_threads_;

    anchor_state_.clear();
    window_.clear();
    events_.clear();
    verify_adaptation_ = false;
    rejected_policies_.clear();
    bool has_warm_costs = false;
    if (initial_costs) {
        for (const auto &[k, sc] : initial_costs->shapes) {
            if (sc.demand_copy_us.count > 0 || sc.cpu_slope_us.count > 0) {
                has_warm_costs = true;
                break;
            }
        }
    }
    has_warm_profile_ = has_warm_costs;
    sampled_rounds_ = (mode_ == Mode::Online && has_warm_costs) ? 4 : 0;
    force_next_sample_ = false;
    burst_trace_rounds_ = (mode_ == Mode::Online && !has_warm_costs) ? 16 : 0;
    committed_since_sample_ = 0;
    cooldown_rounds_ = 0;
    baseline_round_us_ = 0.0;
    recent_round_us_ = 0.0;
    consecutive_slow_rounds_ = 0;
    steady_rounds_ = 0;
    shape_prototypes_.clear();

    if (experts_) {
        std::vector<LayerCacheSnapshot> snaps;
        experts_->capture_cache_snapshot(snaps);
        shape_prototypes_.reserve(snaps.size());
        for (const auto &s : snaps) {
            shape_prototypes_.push_back(SimLayerState::from_snapshot(s));
            const auto key = DeviceCostProfile::make_shape_key(
                s.gate_type, s.up_type, s.down_type, s.expert_bytes);
            costs_.ensure_shape(key, s.expert_bytes, expert_threads_);
        }
        experts_->set_tuning_policy(policy_.prefetch, policy_.cpu_cap,
                                    /*fixed_policy=*/true,
                                    /*tunable_graph=*/(mode_ == Mode::OfflineCalibration || policy_.prefetch > 0));
        update_cold_policy();
    }
}

void AutotuneController::begin_request() {
    if (!active()) return;
    window_.clear();
    anchor_state_.clear();
    force_next_sample_ = false;
    burst_trace_rounds_ = (mode_ == Mode::Online && !has_warm_profile_) ? 16 : 0;
    committed_since_sample_ = 0;
    cooldown_rounds_ = 0;
    consecutive_slow_rounds_ = 0;
    experts_->set_tuning_policy(policy_.prefetch, policy_.cpu_cap,
                                /*fixed_policy=*/true,
                                /*tunable_graph=*/(mode_ == Mode::OfflineCalibration || policy_.prefetch > 0));
}

void AutotuneController::prepare_round(int decode_round, int physical_rows) {
    round_recorded_ = false;
    round_sampled_ = false;
    if (!active() || physical_rows <= 0 || physical_rows > kTuneMaxRows) {
        if (experts_) experts_->prepare_tuning_round(0, false, false, -1);
        return;
    }

    // Round 0 instantiates/captures the CUDA Graph; anchor the stateful trace right at Round 1
    // (or Round 3 in OfflineCalibration after 3 graph-warmup steps).
    const int trace_start_round = (mode_ == Mode::OfflineCalibration) ? 3 : 1;
    if (decode_round < trace_start_round) {
        experts_->set_tuning_policy(policy_.prefetch, policy_.cpu_cap, true, mode_ == Mode::OfflineCalibration || policy_.prefetch > 0);
        experts_->prepare_tuning_round(0, false, false, -1);
        return;
    }

    round_slot_ = decode_round % kTuneRingSlots;
    round_executed_ = policy_;
    int probe_c = -1;

    if (mode_ == Mode::OfflineCalibration) {
        round_recorded_ = true;
        // Structured 16-round hardware cost sweep to calibrate demand DMA, background prefetch DMA,
        // pure GPU MoE + residual, and light/medium/heavy CPU dispatch latencies.
        if (decode_round >= 3 && decode_round <= 6) {
            round_executed_ = {0, 0};
            round_sampled_ = true;
        } else if (decode_round >= 7 && decode_round <= 9) {
            round_executed_ = {std::min(6, p_max_), 0};
            round_sampled_ = true;
        } else if (decode_round >= 10 && decode_round <= 12 && c_max_ >= 1) {
            round_executed_ = {0, std::min(2, c_max_)};
            round_sampled_ = true;
        } else if (decode_round >= 13 && decode_round <= 15 && c_max_ >= 3) {
            round_executed_ = {0, std::min(6, c_max_)};
            round_sampled_ = true;
        } else if (decode_round >= 16 && decode_round <= 18 && c_max_ >= 7) {
            round_executed_ = {0, c_max_};
            round_sampled_ = true;
        } else {
            round_executed_ = policy_;
            round_sampled_ = (decode_round % 8 == 0);
        }
        experts_->set_tuning_policy(round_executed_.prefetch, round_executed_.cpu_cap, true, true);
    } else {
        // Mode::Online: zero-overhead steady state when warm & uncontended; on-demand trace burst
        // during cold-start bootstrap, contention rescue, or c=0 recovery probes.
        round_recorded_ = (burst_trace_rounds_ > 0);
        const bool cold_bootstrap = !has_warm_profile_ && sampled_rounds_ < 4 && decode_round <= 4;
        const bool need_c0_probe = (policy_.cpu_cap == 0 && c_max_ > 0 &&
                                    committed_since_sample_ >= sample_token_interval_);
        if (force_next_sample_ || cold_bootstrap || need_c0_probe) {
            round_sampled_ = true;
            force_next_sample_ = false;
            committed_since_sample_ = 0;
            if (cold_bootstrap) {
                int cold_rows = 1, cold_dcap = 0;
                compute_cold_policy(policy_, cold_rows, cold_dcap);
                const bool keep_async_deferred = (policy_.prefetch == 0 && policy_.cpu_cap >= 16 && cold_dcap > 0);
                if (keep_async_deferred) {
                    // Preserve async_deferred_demand (cpu_cap >= 16, tunable_graph = false) across
                    // early rounds so CUDA graph capture locks onto the single-pass deferred-demand path.
                    if (decode_round == 1) {
                        round_executed_ = policy_;
                    } else if (decode_round == 2) {
                        round_executed_ = {0, std::max(16, policy_.cpu_cap / 2)};
                    } else if (decode_round == 3) {
                        round_executed_ = {0, std::min(c_max_, std::max(16, policy_.cpu_cap))};
                    } else {
                        round_executed_ = policy_;
                    }
                } else if (decode_round == 1) {
                    round_executed_ = {0, 0};
                } else if (decode_round == 2) {
                    round_executed_ = {std::min(4, p_max_), 0};
                } else if (decode_round == 3 && c_max_ > 0) {
                    round_executed_ = {0, std::min(4, c_max_)};
                } else if (decode_round == 4 && c_max_ > 0) {
                    round_executed_ = {0, std::min(12, c_max_)};
                }
                experts_->set_tuning_policy(round_executed_.prefetch, round_executed_.cpu_cap, true,
                                            mode_ == Mode::OfflineCalibration || round_executed_.prefetch > 0);
            } else if (need_c0_probe) {
                probe_c = std::min(2, c_max_);
                round_executed_.cpu_cap = probe_c;
            }
        }
    }

    if (round_recorded_ && anchor_state_.empty()) {
        std::vector<LayerCacheSnapshot> snaps;
        experts_->capture_cache_snapshot(snaps);
        anchor_state_.reserve(snaps.size());
        for (const auto &s : snaps) anchor_state_.push_back(SimLayerState::from_snapshot(s));
    }

    experts_->prepare_tuning_round(round_slot_, round_recorded_, round_sampled_, probe_c);
}

void AutotuneController::learn_from_records(const TuneLayerRecord *records, int n_layers, int rows,
                                            double round_us, PolicyPair executed) {
    const auto &meta = !anchor_state_.empty() ? anchor_state_ : shape_prototypes_;
    if (!records || n_layers <= 0 || int(meta.size()) != n_layers) return;

    double accounted_moe_us = 0.0;
    int valid_span_layers = 0;
    int cpu_active_layers = 0;

    for (int i = 0; i < n_layers; ++i) {
        const auto &st = meta[i];
        auto &shape = costs_.ensure_shape(st.shape_key, st.expert_bytes, expert_threads_);
        if (!st.dynamic) {
            accounted_moe_us += shape.get_gpu_us(rows);
            continue;
        }
        const auto &rec = records[i];

        // 1. On-demand H2D copy latency per expert.
        if (rec.demand_loads > 0 && rec.demand_start_ns != UINT64_MAX &&
            rec.demand_end_ns > rec.demand_start_ns) {
            const double total_us = double(rec.demand_end_ns - rec.demand_start_ns) / 1000.0;
            const double per_exp = total_us / double(rec.demand_loads);
            if (per_exp >= 2.0 && per_exp <= 50000.0) {
                // Multi-expert bursts amortize kernel launch overhead most accurately.
                if (rec.demand_loads >= 2 || shape.demand_copy_us.count == 0)
                    shape.demand_copy_us.add(per_exp, 12);
            }
        }

        // 2. Background 4-SM cross-layer prefetch H2D copy latency per expert.
        if (rec.prefetch_loads > 0 && rec.prefetch_start_ns != UINT64_MAX &&
            rec.prefetch_end_ns > rec.prefetch_start_ns) {
            const double total_us = double(rec.prefetch_end_ns - rec.prefetch_start_ns) / 1000.0;
            const double per_exp = total_us / double(rec.prefetch_loads);
            if (per_exp >= 2.0 && per_exp <= 50000.0) {
                if (rec.prefetch_loads >= 2 || shape.prefetch_copy_us.count == 0)
                    shape.prefetch_copy_us.add(per_exp, 12);
            }
        }

        // 3. Pure GPU MoE compute time at batch width `rows`.
        const int x_jobs = rec.cpu_jobs_executed > 0 ? rec.cpu_jobs_executed : int(rec.cpu_dispatched);
        if (x_jobs == 0 && rec.gpu_end_ns > rec.gpu_start_ns && rec.gpu_start_ns > 0) {
            uint64_t eff_start = rec.gpu_start_ns;
            if (rec.demand_loads > 0 && rec.demand_end_ns != UINT64_MAX &&
                rec.demand_end_ns > eff_start && rec.demand_end_ns < rec.gpu_end_ns) {
                eff_start = rec.demand_end_ns;
            }
            const double gpu_us = double(rec.gpu_end_ns - eff_start) / 1000.0;
            if (gpu_us >= 5.0 && gpu_us <= 20000.0) {
                shape.gpu_us[std::clamp(rows, 1, kTuneMaxRows)].add(gpu_us, 12);
            }
        }

        // 4. Host CPU expert execution latency & GPU-CPU barrier sync overhead.
        if (rec.cpu_jobs_executed > 0 && rec.cpu_exec_ns > 0) {
            ++cpu_active_layers;
            const int x = rec.cpu_jobs_executed;
            const double cpu_us = double(rec.cpu_exec_ns) / 1000.0;
            if (cpu_us >= 5.0 && cpu_us <= 2000000.0) {
                // Responsive window (max_window = 6) so contention onset/recovery adapts in 1-2 probes.
                if (x < int(shape.cpu_exact_us.size()))
                    shape.cpu_exact_us[x].add(cpu_us, 6);

                // Maintain responsive affine fit (base + slope * X).
                if (x <= 2) {
                    const double slope_est = shape.cpu_slope_us.count > 0
                                                 ? shape.cpu_slope_us.value
                                                 : cpu_us / double(x + 1);
                    shape.cpu_base_us.add(std::max(5.0, cpu_us - slope_est * double(x)), 6);
                }
                const double base_est = shape.cpu_base_us.count > 0 ? shape.cpu_base_us.value : 18.0;
                const double slope_obs = std::max(4.0, (cpu_us - base_est) / double(x));
                shape.cpu_slope_us.add(slope_obs, 6);

                if (rec.gpu_end_ns > rec.gpu_start_ns && rec.gpu_start_ns > 0) {
                    uint64_t eff_start = rec.gpu_start_ns;
                    if (rec.demand_loads > 0 && rec.demand_end_ns != UINT64_MAX &&
                        rec.demand_end_ns > eff_start && rec.demand_end_ns < rec.gpu_end_ns) {
                        eff_start = rec.demand_end_ns;
                    }
                    const double joint_us = double(rec.gpu_end_ns - eff_start) / 1000.0;
                    const double sync_obs = std::max(0.0, joint_us - std::max(shape.get_gpu_us(rows), cpu_us));
                    if (sync_obs <= 5000.0) shape.sync_us.add(sync_obs, 8);
                }
            }
        }

        if (rec.layer_end_ns > rec.layer_start_ns && rec.layer_start_ns > 0) {
            const double span_us = double(rec.layer_end_ns - rec.layer_start_ns) / 1000.0;
            if (span_us > 0.0 && span_us < round_us) {
                accounted_moe_us += span_us;
                ++valid_span_layers;
            }
        }
    }

    // 5. Non-MoE verification residual (MTP draft + Attention/GDN + PLE + LM Head).
    if (valid_span_layers >= std::max(1, n_layers / 2) && round_us > accounted_moe_us) {
        const double res_us = std::max(150.0, round_us - accounted_moe_us);
        // Pure-GPU unprefetched rounds provide the cleanest residual baseline; still update gently otherwise.
        if ((executed.prefetch == 0 && cpu_active_layers == 0) ||
            costs_.residual_us[std::clamp(rows, 1, kTuneMaxRows)].count < 3) {
            costs_.residual_us[std::clamp(rows, 1, kTuneMaxRows)].add(res_us, 10);
        }
    }
    ++sampled_rounds_;
    update_cold_policy();
}

void AutotuneController::advance_anchor_one_round(const TracedRound &oldest) {
    if (anchor_state_.size() != oldest.layers.size()) return;
    for (size_t i = 0; i < anchor_state_.size(); ++i) {
        auto &st = anchor_state_[i];
        if (!st.dynamic) continue;
        const auto &lr = oldest.layers[i];
        int dummy_loads = 0, dummy_cpu = 0;
        if (i > 0 && lr.n_predicted > 0) {
            st.step(lr.predicted.data(), lr.n_predicted, oldest.rows,
                    oldest.executed.prefetch, /*predict=*/true, oldest.executed.cpu_cap,
                    dummy_loads, dummy_cpu);
        }
        if (lr.n_actual > 0) {
            st.step(lr.actual.data(), lr.n_actual, oldest.rows,
                    oldest.executed.prefetch, /*predict=*/false, oldest.executed.cpu_cap,
                    dummy_loads, dummy_cpu);
        }
    }
}

void AutotuneController::finish_round(int decode_round, int physical_rows, int committed_tokens,
                                      double round_us) {
    if (!active()) return;
    // Restore nominal policy if a 1-round probe was active in Online mode.
    if (mode_ == Mode::Online && round_executed_ != policy_) {
        experts_->set_tuning_policy(policy_.prefetch, policy_.cpu_cap, true,
                                    mode_ == Mode::OfflineCalibration || policy_.prefetch > 0);
    }

    if (round_recorded_ || round_sampled_) {
        int n_layers = 0;
        const auto *records = experts_->tuning_round_records(round_slot_, n_layers);
        if (records && n_layers > 0) {
            if (round_sampled_) {
                learn_from_records(records, n_layers, physical_rows, round_us, round_executed_);
            }
            if (round_recorded_ && int(anchor_state_.size()) == n_layers) {
                const size_t max_win = (mode_ == Mode::OfflineCalibration) ? 512 : 64;
                if (window_.size() >= max_win) {
                    advance_anchor_one_round(window_.front());
                    window_.pop_front();
                }
                TracedRound tr;
                tr.round_index = decode_round;
                tr.rows = physical_rows;
                tr.committed_tokens = std::max(1, committed_tokens);
                tr.executed = round_executed_;
                tr.round_us = round_us;
                tr.layers.resize(n_layers);
                for (int i = 0; i < n_layers; ++i) {
                    auto &dst = tr.layers[i];
                    const auto &src = records[i];
                    dst.n_predicted = std::clamp<int16_t>(src.n_predicted, 0, kTuneMaxRouteIds);
                    dst.n_actual = std::clamp<int16_t>(src.n_actual, 0, kTuneMaxRouteIds);
                    if (dst.n_predicted > 0)
                        std::copy_n(src.predicted, dst.n_predicted, dst.predicted.begin());
                    if (dst.n_actual > 0)
                        std::copy_n(src.actual, dst.n_actual, dst.actual.begin());
                }
                window_.push_back(std::move(tr));
            }
        }
    }

    if (mode_ != Mode::Online) return;

    committed_since_sample_ += std::max(1, committed_tokens);
    if (cooldown_rounds_ > 0) --cooldown_rounds_;

    const bool was_probe = (round_executed_ != policy_);
    // Closed-loop 2% regression guard: compare pure hardware round_us (free of token acceptance variance).
    if (verify_adaptation_ && !was_probe && round_us > 50.0) {
        post_adapt_us_sum_ += round_us;
        ++post_adapt_rounds_;
        if (post_adapt_rounds_ >= 8) {
            const double post_round_us = post_adapt_us_sum_ / double(post_adapt_rounds_);
            verify_adaptation_ = false;
            if (pre_adapt_tpot_us_ > 0.0 && post_round_us > pre_adapt_tpot_us_ * 1.02) {
                const double reg_pct = 100.0 * (post_round_us / pre_adapt_tpot_us_ - 1.0);
                rejected_policies_.push_back(policy_);
                events_.push_back({decode_round, policy_, pre_adapt_policy_, -reg_pct, "rollback_gt2pct"});
                policy_ = pre_adapt_policy_;
                experts_->set_tuning_policy(policy_.prefetch, policy_.cpu_cap, true,
                                            mode_ == Mode::OfflineCalibration || policy_.prefetch > 0);
                update_cold_policy();
                cooldown_rounds_ = 32;
                steady_rounds_ = 0;
                consecutive_slow_rounds_ = 0;
            }
        }
    }

    if (round_recorded_ && burst_trace_rounds_ > 0) {
        --burst_trace_rounds_;
        if (burst_trace_rounds_ == 0) {
            const bool is_bootstrap = !has_warm_profile_;
            const char *reason = is_bootstrap ? "online_bootstrap"
                               : (policy_.cpu_cap == 0 ? "online_c0_recovery" : "mid_request_contention_rescue");
            const double min_gain = is_bootstrap ? 1.06 : 1.06;
            if (window_.size() >= 6 && sampled_rounds_ >= 1) {
                if (try_adapt(decode_round, window_.size(), min_gain, reason)) {
                    steady_rounds_ = 0;
                    consecutive_slow_rounds_ = 0;
                    cooldown_rounds_ = 8;
                }
            }
            has_warm_profile_ = true;
            window_.clear();
            anchor_state_.clear();
            experts_->prepare_tuning_round(0, false, false, -1);
            return;
        }
    }

    // If a periodic c=0 CPU probe detected healthy CPU execution, open an 8-round trace burst to
    // replay and restore hybrid execution once host contention has cleared.
    if (was_probe && round_sampled_ && policy_.cpu_cap == 0 && burst_trace_rounds_ == 0 && cooldown_rounds_ == 0) {
        bool cpu_healthy = false;
        for (const auto &[_, sh] : costs_.shapes) {
            const double c2 = sh.get_cpu_us(2, expert_threads_);
            if (c2 > 5.0 && c2 < 600.0) {
                cpu_healthy = true;
                break;
            }
        }
        if (cpu_healthy) {
            window_.clear();
            anchor_state_.clear();
            burst_trace_rounds_ = 8;
            return;
        }
    }

    if (!was_probe && round_us > 50.0 && decode_round >= 1 && burst_trace_rounds_ == 0) {
        // Catch pre-existing severe contention immediately on Round 1 using the calibrated residual bound!
        const int r_bin = std::clamp(physical_rows, 1, kTuneMaxRows);
        const double res_mean = costs_.residual_us[r_bin].count > 0 ? costs_.residual_us[r_bin].value : 0.0;
        const double severe_bound_us = res_mean > 1000.0 ? std::max(55000.0, 3.6 * res_mean) : 95000.0;
        if (has_warm_profile_ && cooldown_rounds_ == 0 && policy_.cpu_cap > 0 &&
            decode_round <= 3 && round_us >= severe_bound_us) {
            window_.clear();
            anchor_state_.clear();
            burst_trace_rounds_ = 6;
            force_next_sample_ = true;
            consecutive_slow_rounds_ = 0;
            return;
        }

        if (decode_round >= 2) {
            ++steady_rounds_;
            if (steady_rounds_ == 1) {
                baseline_round_us_ = round_us;
                recent_round_us_ = round_us;
            } else {
                recent_round_us_ += (round_us - recent_round_us_) / 3.0;
                if (round_us <= 1.28 * baseline_round_us_) {
                    baseline_round_us_ += (round_us - baseline_round_us_) / 16.0;
                }
            }

            // Paper Section 3.3: >= 30% throughput drop (round latency >= 1.43x baseline)
            // triggers an immediate 6-round hardware sample + trace replay rescue.
            if (steady_rounds_ >= 4 && cooldown_rounds_ == 0 &&
                round_us >= 1.43 * baseline_round_us_) {
                ++consecutive_slow_rounds_;
                if (consecutive_slow_rounds_ >= 2) {
                    window_.clear();
                    anchor_state_.clear();
                    burst_trace_rounds_ = 6;
                    force_next_sample_ = true;
                    consecutive_slow_rounds_ = 0;
                    return;
                }
            } else {
                consecutive_slow_rounds_ = 0;
            }
        }
    }
}

void AutotuneController::end_request() {
    if (!active() || mode_ != Mode::Online) return;
    if (window_.size() >= 8 && sampled_rounds_ >= 2) {
        try_adapt(int(window_.back().round_index), 64, 1.03, "inter_request");
    }
    experts_->prepare_tuning_round(0, false, false, -1);
}

PolicyEvaluation AutotuneController::evaluate_single_policy(PolicyPair cand, size_t start_idx) const {
    PolicyEvaluation eval{};
    eval.policy = cand;
    if (window_.empty() || start_idx >= window_.size() || anchor_state_.empty()) return eval;

    auto states = anchor_state_;
    // Fast-forward cache state under the actually executed policies up to `start_idx` so
    // recent-window mid-request replay starts from the exact live cache contents!
    for (size_t r = 0; r < start_idx; ++r) {
        const auto &tr = window_[r];
        for (size_t l = 0; l < states.size(); ++l) {
            if (!states[l].dynamic) continue;
            int dl = 0, dc = 0;
            if (l > 0 && tr.layers[l].n_predicted > 0)
                states[l].step(tr.layers[l].predicted.data(), tr.layers[l].n_predicted, tr.rows,
                               tr.executed.prefetch, true, tr.executed.cpu_cap, dl, dc);
            if (tr.layers[l].n_actual > 0)
                states[l].step(tr.layers[l].actual.data(), tr.layers[l].n_actual, tr.rows,
                               tr.executed.prefetch, false, tr.executed.cpu_cap, dl, dc);
        }
    }

    const int n_layers = int(states.size());
    std::vector<const ShapeCostModel *> layer_costs(n_layers, nullptr);
    ShapeCostModel fallback_cost{};
    fallback_cost.expert_bytes = states[0].expert_bytes;
    for (int l = 0; l < n_layers; ++l) {
        const auto *found = costs_.find_shape(states[l].shape_key);
        layer_costs[l] = found ? found : &fallback_cost;
    }

    double total_pred_us = 0.0;
    double total_exposed_us = 0.0;
    uint64_t total_tokens = 0;

    for (size_t r = start_idx; r < window_.size(); ++r) {
        const auto &tr = window_[r];
        const int b = std::clamp(tr.rows, 1, kTuneMaxRows);
        const double t_res = costs_.get_residual_us(b);
        const double gap = t_res / double(std::max(1, n_layers));
        double overlap = gap;
        double round_moe_us = 0.0;

        for (int l = 0; l < n_layers; ++l) {
            auto &st = states[l];
            const auto &sc = *layer_costs[l];
            if (!st.dynamic) {
                const double j_us = sc.get_gpu_us(b);
                round_moe_us += j_us;
                eval.total_assignments += uint64_t(tr.layers[l].n_actual);
                eval.gpu_hits += uint64_t(tr.layers[l].n_actual);
                overlap = j_us + gap;
                continue;
            }

            int p_loads = 0, m_loads = 0, x_jobs = 0, dummy_cpu = 0, p_hits = 0;
            int cand_cold_rows = 1, cand_demand_cap = 0;
            compute_cold_policy(cand, cand_cold_rows, cand_demand_cap);
            if (l > 0 && tr.layers[l].n_predicted > 0) {
                st.step(tr.layers[l].predicted.data(), tr.layers[l].n_predicted, b,
                        cand.prefetch, /*predict=*/true, cand.cpu_cap, p_loads, dummy_cpu,
                        cand_cold_rows, cand_demand_cap);
            }
            if (tr.layers[l].n_actual > 0) {
                st.step(tr.layers[l].actual.data(), tr.layers[l].n_actual, b,
                        cand.prefetch, /*predict=*/false, cand.cpu_cap, m_loads, x_jobs,
                        cand_cold_rows, cand_demand_cap, &p_hits);
            }

            eval.prefetch_copies += uint64_t(p_loads);
            eval.demand_misses += uint64_t(m_loads);
            eval.cpu_assignments += uint64_t(x_jobs);
            eval.total_assignments += uint64_t(tr.layers[l].n_actual);
            if (tr.layers[l].n_actual > x_jobs + m_loads)
                eval.gpu_hits += uint64_t(tr.layers[l].n_actual - x_jobs - m_loads);

            const double t_gpu = sc.get_gpu_us(b);
            const double j_us = (x_jobs == 0)
                                    ? t_gpu
                                    : (std::max(t_gpu, sc.get_cpu_us(x_jobs, costs_.cpu_threads)) + sc.get_sync_us());
            // General replay-driven prefetch cost model (model-agnostic, zero expert-count magic numbers):
            // - Useful prefetch hits (p_hits) may overlap partially with compute when PCIe is not busy
            //   serving synchronous demand copies.
            // - Wasted prefetches (p_loads - p_hits) pollute the cache and consume PCIe/SM bandwidth
            //   with zero return, so they are always accounted as exposed cost.
            const int useful_pref = std::min(p_loads, p_hits);
            const int wasted_pref = std::max(0, p_loads - useful_pref);
            const double useful_pref_us = double(useful_pref) * sc.get_prefetch_us();
            const double wasted_pref_us = double(wasted_pref) * sc.get_prefetch_us();
            const double pcie_busy_us   = double(m_loads) * sc.get_demand_us();
            const double free_overlap   = std::max(0.0, overlap - pcie_busy_us) * 0.65;
            const double exposed_pref   = wasted_pref_us + std::max(0.0, useful_pref_us - free_overlap);
            const double l_us = double(m_loads) * sc.get_demand_us() + exposed_pref;

            round_moe_us += j_us + l_us;
            total_exposed_us += l_us;
            overlap = j_us + gap;
        }

        total_pred_us += t_res + round_moe_us;
        total_tokens += uint64_t(std::max(1, tr.committed_tokens));
    }

    if (total_tokens > 0 && total_pred_us > 0.0) {
        eval.predicted_tpot_ms = (total_pred_us / 1000.0) / double(total_tokens);
        eval.predicted_tok_s = 1000.0 / eval.predicted_tpot_ms;
        eval.exposed_copy_ms = (total_exposed_us / 1000.0) / double(total_tokens);
    }
    return eval;
}

std::vector<PolicyEvaluation> AutotuneController::rank_policies(int max_rounds, bool online_compact) const {
    if (window_.empty() || anchor_state_.empty()) return {};
    const size_t start_idx = (max_rounds > 0 && size_t(max_rounds) < window_.size())
                                 ? (window_.size() - size_t(max_rounds))
                                 : 0;

    std::vector<int> p_grid;
    std::vector<int> c_grid;
    if (online_compact) {
        auto add_p = [&](int p) {
            if (p >= 0 && p <= p_max_ && std::find(p_grid.begin(), p_grid.end(), p) == p_grid.end())
                p_grid.push_back(p);
        };
        for (int p : {0, 2, 4, 6, 8, policy_.prefetch - 1, policy_.prefetch, policy_.prefetch + 1, p_max_})
            add_p(p);
        auto add_c = [&](int c) {
            if (c >= 0 && c <= c_max_ && std::find(c_grid.begin(), c_grid.end(), c) == c_grid.end())
                c_grid.push_back(c);
        };
        for (int c : {0, 2, 4, 8, 12, 16, 24, 32, policy_.cpu_cap - 2, policy_.cpu_cap, policy_.cpu_cap + 2, c_max_})
            add_c(c);
    } else {
        for (int p = 0; p <= p_max_; ++p) p_grid.push_back(p);
        for (int c = 0; c <= c_max_; ++c) {
            if (c <= 10 || (c % 2 == 0) || c == c_max_ || c == policy_.cpu_cap)
                c_grid.push_back(c);
        }
    }

    std::vector<PolicyEvaluation> all;
    all.reserve(p_grid.size() * c_grid.size());
    for (int p : p_grid)
        for (int c : c_grid) {
            const PolicyPair cand{p, c};
            if (std::find(rejected_policies_.begin(), rejected_policies_.end(), cand) != rejected_policies_.end())
                continue;
            all.push_back(evaluate_single_policy(cand, start_idx));
        }

    std::stable_sort(all.begin(), all.end(), [](const PolicyEvaluation &a, const PolicyEvaluation &b) {
        return a.predicted_tpot_ms < b.predicted_tpot_ms;
    });
    return all;
}

bool AutotuneController::try_adapt(int decode_round, size_t recent_window, double min_gain_ratio,
                                   const char *reason) {
    auto ranking = rank_policies(int(recent_window), /*online_compact=*/true);
    if (ranking.empty()) return false;

    const auto &best = ranking.front();
    double incumbent_tpot = std::numeric_limits<double>::infinity();
    for (const auto &r : ranking) {
        if (r.policy == policy_) {
            incumbent_tpot = r.predicted_tpot_ms;
            break;
        }
    }
    if (!std::isfinite(incumbent_tpot)) {
        incumbent_tpot = evaluate_single_policy(policy_,
            recent_window < window_.size() ? window_.size() - recent_window : 0).predicted_tpot_ms;
    }
    if (best.policy == policy_ || best.predicted_tpot_ms <= 0.0) return false;
    if (incumbent_tpot <= best.predicted_tpot_ms * min_gain_ratio) return false;

    // Measure incumbent mean wall-clock round_us over the trace window for the 2% rollback guard.
    double inc_us = 0.0;
    int inc_rds = 0;
    const size_t w_start = recent_window < window_.size() ? (window_.size() - recent_window) : 0;
    for (size_t i = w_start; i < window_.size(); ++i) {
        if (window_[i].executed == policy_ && window_[i].round_us > 50.0) {
            inc_us += window_[i].round_us;
            ++inc_rds;
        }
    }
    pre_adapt_policy_ = policy_;
    pre_adapt_tpot_us_ = inc_rds > 0 ? (inc_us / double(inc_rds)) : 0.0;
    post_adapt_us_sum_ = 0.0;
    post_adapt_tokens_ = 0;
    post_adapt_rounds_ = 0;
    verify_adaptation_ = (pre_adapt_tpot_us_ > 0.0);

    const double gain_pct = 100.0 * (incumbent_tpot / best.predicted_tpot_ms - 1.0);
    events_.push_back({decode_round, policy_, best.policy, gain_pct, reason});
    policy_ = best.policy;
    experts_->set_tuning_policy(policy_.prefetch, policy_.cpu_cap, true,
                                mode_ == Mode::OfflineCalibration || policy_.prefetch > 0);
    update_cold_policy();
    return true;
}

void AutotuneController::compute_cold_policy(PolicyPair pol, int &max_cold_rows, int &demand_cap) const {
    max_cold_rows = 1;
    demand_cap = 0;
    if (pol.cpu_cap < 16) return;
    bool low_cache_ratio = false;
    for (const auto &st : shape_prototypes_) {
        if (st.dynamic && st.total > 0 && st.cap * 2 < st.total) {
            low_cache_ratio = true;
            break;
        }
    }
    bool cpu_beats_pcie = false;
    bool has_measured = false;
    for (const auto &[_, sh] : costs_.shapes) {
        if (sh.cpu_slope_us.count > 0 && sh.demand_copy_us.count > 0) {
            has_measured = true;
            const double cpu_per_exp = sh.get_cpu_us(2, expert_threads_) * 0.5;
            if (cpu_per_exp < sh.get_demand_us()) {
                cpu_beats_pcie = true;
                break;
            }
        }
    }
    if (!has_measured) {
        cpu_beats_pcie = (expert_threads_ >= 32);
    }
    if (cpu_beats_pcie) {
        max_cold_rows = 2;
        demand_cap = low_cache_ratio ? 4 : 0;
    }
}

void AutotuneController::update_cold_policy() {
    if (!experts_) return;
    int max_cold_rows = 1, demand_cap = 0;
    compute_cold_policy(policy_, max_cold_rows, demand_cap);
    experts_->set_cold_policy(max_cold_rows, demand_cap);
}

std::vector<PolicyPair> AutotuneController::pick_trial_finalists(
    const std::vector<PolicyEvaluation> &ranking, PolicyPair baseline, int max_finalists) const {
    std::vector<PolicyPair> out;
    auto add_unique = [&](PolicyPair p) {
        if (std::find(out.begin(), out.end(), p) == out.end())
            out.push_back(p);
    };

    // 1. Overall top predicted candidate.
    if (!ranking.empty()) add_unique(ranking.front().policy);

    // 2. Best GPU-only candidate (c = 0) and best distinct hybrid candidate (c > 0) so device trials
    // always validate both execution regimes directly on hardware.
    for (const auto &r : ranking) {
        if (r.policy.cpu_cap == 0 && std::find(out.begin(), out.end(), r.policy) == out.end()) {
            out.push_back(r.policy);
            break;
        }
    }
    for (const auto &r : ranking) {
        if (r.policy.cpu_cap > 0) {
            bool distinct = true;
            for (const auto &existing : out) {
                if (existing.cpu_cap > 0 &&
                    std::abs(existing.prefetch - r.policy.prefetch) <= 1 &&
                    std::abs(existing.cpu_cap - r.policy.cpu_cap) <= 3) {
                    distinct = false;
                    break;
                }
            }
            if (distinct) {
                add_unique(r.policy);
                break;
            }
        }
    }

    // 3. Fill remaining finalist slots up to `max_finalists` with distinct neighborhoods (|dp| >= 2 or |dc| >= 4).
    for (const auto &r : ranking) {
        if (int(out.size()) >= max_finalists) break;
        bool distinct = true;
        for (const auto &existing : out) {
            if (std::abs(existing.prefetch - r.policy.prefetch) <= 1 &&
                std::abs(existing.cpu_cap - r.policy.cpu_cap) <= 3) {
                distinct = false;
                break;
            }
        }
        if (distinct) add_unique(r.policy);
    }
    for (const auto &r : ranking) {
        if (int(out.size()) >= max_finalists) break;
        add_unique(r.policy);
    }

    // 4. Include reactive on-demand baseline (0, 0) and initial baseline as Paper Section 3.3 specifies.
    add_unique({0, 0});
    add_unique(baseline);
    return out;
}

// ============================================================================
// Lightweight Dependency-Free JSON Serializer & Parser for SavedTuneProfile
// ============================================================================
namespace {

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(char(c));
            }
        }
    }
    return out;
}

struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    double num = 0.0;
    bool boolean = false;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal *find(const std::string &k) const {
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    double number_or(const std::string &k, double def = 0.0) const {
        const auto *v = find(k);
        return (v && v->type == Num) ? v->num : def;
    }
    int int_or(const std::string &k, int def = 0) const {
        const auto *v = find(k);
        return (v && v->type == Num) ? int(std::llround(v->num)) : def;
    }
    uint64_t u64_or(const std::string &k, uint64_t def = 0) const {
        const auto *v = find(k);
        return (v && v->type == Num && v->num >= 0.0) ? uint64_t(std::llround(v->num)) : def;
    }
    std::string str_or(const std::string &k, const std::string &def = "") const {
        const auto *v = find(k);
        return (v && v->type == Str) ? v->str : def;
    }
};

struct JsonParser {
    const std::string &src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    }
    char peek() {
        skip_ws();
        if (pos >= src.size()) throw std::runtime_error("Unexpected end of JSON");
        return src[pos];
    }
    std::string parse_str() {
        skip_ws();
        if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("Expected JSON string");
        ++pos;
        std::string out;
        while (pos < src.size() && src[pos] != '"') {
            char c = src[pos++];
            if (c == '\\') {
                if (pos >= src.size()) throw std::runtime_error("Untruncated JSON escape");
                char esc = src[pos++];
                switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': pos = std::min(src.size(), pos + 4); break;
                default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("Unterminated JSON string");
        ++pos;
        return out;
    }
    JsonVal parse_val() {
        char c = peek();
        if (c == '"') {
            JsonVal v; v.type = JsonVal::Str; v.str = parse_str(); return v;
        }
        if (c == '{') {
            ++pos;
            JsonVal v; v.type = JsonVal::Obj;
            if (peek() == '}') { ++pos; return v; }
            for (;;) {
                std::string k = parse_str();
                if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
                ++pos;
                v.obj[std::move(k)] = parse_val();
                char sep = peek();
                ++pos;
                if (sep == '}') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            return v;
        }
        if (c == '[') {
            ++pos;
            JsonVal v; v.type = JsonVal::Arr;
            if (peek() == ']') { ++pos; return v; }
            for (;;) {
                v.arr.push_back(parse_val());
                char sep = peek();
                ++pos;
                if (sep == ']') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            return v;
        }
        if (src.compare(pos, 4, "true") == 0) {
            pos += 4; JsonVal v; v.type = JsonVal::Bool; v.boolean = true; return v;
        }
        if (src.compare(pos, 5, "false") == 0) {
            pos += 5; JsonVal v; v.type = JsonVal::Bool; v.boolean = false; return v;
        }
        if (src.compare(pos, 4, "null") == 0) {
            pos += 4; return JsonVal{};
        }
        char *end = nullptr;
        const double num = std::strtod(src.c_str() + pos, &end);
        if (end == src.c_str() + pos) throw std::runtime_error("Invalid JSON value");
        pos = size_t(end - src.c_str());
        JsonVal v; v.type = JsonVal::Num; v.num = num; return v;
    }
};

void write_stat(std::ostream &os, const EwmaStat &s) {
    os << "{\"samples\":" << s.count << ",\"us\":" << std::fixed << std::setprecision(4) << s.value << "}";
}

EwmaStat read_stat(const JsonVal *v) {
    if (!v || v->type != JsonVal::Obj) return {};
    EwmaStat s;
    s.count = v->int_or("samples", 0);
    s.value = v->number_or("us", 0.0);
    return s;
}

} // namespace

void save_tune_profile_json(const std::string &path, const SavedTuneProfile &p) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"tool\": \"qwenedge-autotune (硬件感知调优)\",\n";
    os << "  \"version\": 1,\n";
    os << "  \"draft_truncation_enabled\": false,\n";
    os << "  \"selected_policy\": {\n";
    os << "    \"pin_expert_layers\": " << p.hardware.pin_layers << ",\n";
    os << "    \"gpu_experts\": " << p.hardware.gpu_experts << ",\n";
    os << "    \"expert_prefetch\": " << p.selected.prefetch << ",\n";
    os << "    \"cpu_expert_cap\": " << p.selected.cpu_cap << ",\n";
    os << "    \"threads\": " << p.hardware.threads << ",\n";
    os << "    \"expert_threads\": " << p.hardware.expert_threads << ",\n";
    os << "    \"draft_tokens\": " << p.hardware.draft_tokens << ",\n";
    os << "    \"mtp_vocab_tiles\": " << p.hardware.mtp_vocab_tiles << "\n";
    os << "  },\n";
    os << "  \"hardware\": {\n";
    os << "    \"gpu_name\": \"" << json_escape(p.hardware.gpu_name) << "\",\n";
    os << "    \"sm_count\": " << p.hardware.sm_count << ",\n";
    os << "    \"compute_capability\": \"" << p.hardware.cc_major << "." << p.hardware.cc_minor << "\",\n";
    os << "    \"total_vram_mib\": " << (p.hardware.total_vram_bytes >> 20) << ",\n";
    os << "    \"backbone_vram_mib\": " << (p.hardware.backbone_vram_bytes >> 20) << ",\n";
    os << "    \"state_vram_mib\": " << (p.hardware.state_vram_bytes >> 20) << ",\n";
    os << "    \"workspace_vram_mib\": " << (p.hardware.workspace_vram_bytes >> 20) << ",\n";
    os << "    \"headroom_vram_mib\": " << (p.hardware.headroom_vram_bytes >> 20) << ",\n";
    os << "    \"pinned_expert_vram_mib\": " << (p.hardware.pinned_expert_bytes >> 20) << ",\n";
    os << "    \"dynamic_expert_vram_mib\": " << (p.hardware.dynamic_expert_bytes >> 20) << ",\n";
    os << "    \"logical_cpu_cores\": " << p.hardware.logical_cpu_cores << ",\n";
    os << "    \"total_moe_layers\": " << p.hardware.total_moe_layers << ",\n";
    os << "    \"experts_per_layer\": " << p.hardware.experts_per_layer << ",\n";
    os << "    \"top_k\": " << p.hardware.top_k;
    if (p.hardware.ssd_seq_gbps > 0.0)
        os << ",\n    \"ssd_seq_gbps\": " << std::fixed << std::setprecision(3) << p.hardware.ssd_seq_gbps;
    if (p.hardware.ssd_rand_gbps > 0.0)
        os << ",\n    \"ssd_rand_gbps\": " << std::fixed << std::setprecision(3) << p.hardware.ssd_rand_gbps;
    if (p.hardware.gpu_prefill_tps > 0.0)
        os << ",\n    \"gpu_prefill_tps\": " << std::fixed << std::setprecision(2) << p.hardware.gpu_prefill_tps;
    os << "\n";
    os << "  },\n";

    os << "  \"cost_profile\": {\n";
    os << "    \"signature\": \"" << json_escape(p.costs.signature) << "\",\n";
    os << "    \"cpu_threads\": " << p.costs.cpu_threads << ",\n";
    os << "    \"residual_us\": [";
    for (int b = 1; b <= kTuneMaxRows; ++b) {
        if (b > 1) os << ", ";
        write_stat(os, p.costs.residual_us[b]);
    }
    os << "],\n";
    os << "    \"shapes\": {\n";
    size_t s_idx = 0;
    for (const auto &[key, sc] : p.costs.shapes) {
        os << "      \"" << json_escape(key) << "\": {\n";
        os << "        \"expert_bytes\": " << sc.expert_bytes << ",\n";
        os << "        \"demand_copy_us\": "; write_stat(os, sc.demand_copy_us); os << ",\n";
        os << "        \"prefetch_copy_us\": "; write_stat(os, sc.prefetch_copy_us); os << ",\n";
        os << "        \"sync_us\": "; write_stat(os, sc.sync_us); os << ",\n";
        os << "        \"cpu_base_us\": "; write_stat(os, sc.cpu_base_us); os << ",\n";
        os << "        \"cpu_slope_us\": "; write_stat(os, sc.cpu_slope_us); os << ",\n";
        os << "        \"gpu_us\": [";
        for (int b = 1; b <= kTuneMaxRows; ++b) {
            if (b > 1) os << ", ";
            write_stat(os, sc.gpu_us[b]);
        }
        os << "],\n";
        os << "        \"cpu_exact_us\": [";
        bool first_x = true;
        for (size_t x = 1; x < sc.cpu_exact_us.size(); ++x) {
            if (sc.cpu_exact_us[x].count == 0) continue;
            if (!first_x) os << ", ";
            first_x = false;
            os << "{\"assignments\":" << x << ",\"samples\":" << sc.cpu_exact_us[x].count
               << ",\"us\":" << std::fixed << std::setprecision(4) << sc.cpu_exact_us[x].value << "}";
        }
        os << "]\n";
        os << "      }" << (++s_idx < p.costs.shapes.size() ? "," : "") << "\n";
    }
    os << "    }\n";
    os << "  },\n";

    os << "  \"device_trials\": [\n";
    for (size_t i = 0; i < p.device_trials.size(); ++i) {
        const auto &t = p.device_trials[i];
        os << "    {\"prefetch\": " << t.policy.prefetch
           << ", \"cpu_cap\": " << t.policy.cpu_cap
           << ", \"measured_tpot_ms\": " << std::fixed << std::setprecision(4) << t.measured_tpot_ms
           << ", \"measured_tok_s\": " << std::fixed << std::setprecision(2) << t.measured_tok_s
           << ", \"predicted_tpot_ms\": " << std::fixed << std::setprecision(4) << t.predicted_tpot_ms
           << ", \"predicted_tok_s\": " << std::fixed << std::setprecision(2) << t.predicted_tok_s
           << ", \"cpu_assignments\": " << t.cpu_assignments
           << "}" << (i + 1 < p.device_trials.size() ? "," : "") << "\n";
    }
    os << "  ],\n";

    const size_t max_export = std::min<size_t>(p.replay_ranking.size(), 64);
    os << "  \"replay_top_candidates\": [\n";
    for (size_t i = 0; i < max_export; ++i) {
        const auto &r = p.replay_ranking[i];
        os << "    {\"rank\": " << (i + 1)
           << ", \"prefetch\": " << r.policy.prefetch
           << ", \"cpu_cap\": " << r.policy.cpu_cap
           << ", \"predicted_tpot_ms\": " << std::fixed << std::setprecision(4) << r.predicted_tpot_ms
           << ", \"predicted_tok_s\": " << std::fixed << std::setprecision(2) << r.predicted_tok_s
           << ", \"exposed_copy_ms\": " << std::fixed << std::setprecision(4) << r.exposed_copy_ms
           << ", \"prefetch_copies\": " << r.prefetch_copies
           << ", \"demand_misses\": " << r.demand_misses
           << ", \"cpu_assignments\": " << r.cpu_assignments
           << "}" << (i + 1 < max_export ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";

    auto fs_path = std::filesystem::path(std::u8string(path.begin(), path.end()));
    if (fs_path.has_parent_path())
        std::filesystem::create_directories(fs_path.parent_path());
    auto tmp_path = fs_path;
    tmp_path += ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Failed to write autotune profile: " + path);
        const auto text = os.str();
        out.write(text.data(), std::streamsize(text.size()));
        if (!out) throw std::runtime_error("Failed to flush autotune profile: " + path);
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, fs_path, ec);
    if (ec) {
        std::filesystem::remove(fs_path, ec);
        std::filesystem::rename(tmp_path, fs_path);
    }
}

bool load_tune_profile_json(const std::string &path, SavedTuneProfile &out, std::string *error) {
    try {
        auto fs_path = std::filesystem::path(std::u8string(path.begin(), path.end()));
        std::ifstream in(fs_path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open tune profile: " + path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        JsonParser parser{text};
        const auto root = parser.parse_val();
        if (root.type != JsonVal::Obj || root.int_or("version", 0) != 1)
            throw std::runtime_error("Unsupported tune profile format or version");

        out = {};
        if (const auto *sel = root.find("selected_policy"); sel && sel->type == JsonVal::Obj) {
            out.hardware.pin_layers = sel->int_or("pin_expert_layers", 1);
            out.hardware.gpu_experts = sel->int_or("gpu_experts", 16);
            out.selected.prefetch = sel->int_or("expert_prefetch", 6);
            out.selected.cpu_cap = sel->int_or("cpu_expert_cap", 8);
            out.hardware.threads = sel->int_or("threads", 1);
            out.hardware.expert_threads = sel->int_or("expert_threads", 4);
            out.hardware.draft_tokens = sel->int_or("draft_tokens", 3);
            out.hardware.mtp_vocab_tiles = sel->int_or("mtp_vocab_tiles", 0);
        }
        if (const auto *hw = root.find("hardware"); hw && hw->type == JsonVal::Obj) {
            out.hardware.gpu_name = hw->str_or("gpu_name");
            out.hardware.sm_count = hw->int_or("sm_count", 0);
            out.hardware.logical_cpu_cores = hw->int_or("logical_cpu_cores", 1);
            out.hardware.total_moe_layers = hw->int_or("total_moe_layers", 0);
            out.hardware.experts_per_layer = hw->int_or("experts_per_layer", 0);
            out.hardware.top_k = hw->int_or("top_k", 8);
            out.hardware.ssd_seq_gbps = hw->number_or("ssd_seq_gbps", 0.0);
            out.hardware.ssd_rand_gbps = hw->number_or("ssd_rand_gbps", 0.0);
            out.hardware.gpu_prefill_tps = hw->number_or("gpu_prefill_tps", 0.0);
        }
        if (const auto *cp = root.find("cost_profile"); cp && cp->type == JsonVal::Obj) {
            out.costs.signature = cp->str_or("signature");
            out.costs.cpu_threads = cp->int_or("cpu_threads", out.hardware.expert_threads);
            if (const auto *res = cp->find("residual_us"); res && res->type == JsonVal::Arr) {
                for (size_t i = 0; i < res->arr.size() && int(i) < kTuneMaxRows; ++i)
                    out.costs.residual_us[i + 1] = read_stat(&res->arr[i]);
            }
            if (const auto *sh = cp->find("shapes"); sh && sh->type == JsonVal::Obj) {
                for (const auto &[k, sv] : sh->obj) {
                    if (sv.type != JsonVal::Obj) continue;
                    ShapeCostModel m;
                    m.key = k;
                    m.expert_bytes = sv.u64_or("expert_bytes", 0);
                    m.demand_copy_us = read_stat(sv.find("demand_copy_us"));
                    m.prefetch_copy_us = read_stat(sv.find("prefetch_copy_us"));
                    m.sync_us = read_stat(sv.find("sync_us"));
                    m.cpu_base_us = read_stat(sv.find("cpu_base_us"));
                    m.cpu_slope_us = read_stat(sv.find("cpu_slope_us"));
                    if (const auto *gu = sv.find("gpu_us"); gu && gu->type == JsonVal::Arr) {
                        for (size_t i = 0; i < gu->arr.size() && int(i) < kTuneMaxRows; ++i)
                            m.gpu_us[i + 1] = read_stat(&gu->arr[i]);
                    }
                    if (const auto *ce = sv.find("cpu_exact_us"); ce && ce->type == JsonVal::Arr) {
                        for (const auto &item : ce->arr) {
                            const int a = item.int_or("assignments", 0);
                            if (a >= 1 && a < int(m.cpu_exact_us.size())) {
                                m.cpu_exact_us[a].count = item.int_or("samples", 0);
                                m.cpu_exact_us[a].value = item.number_or("us", 0.0);
                            }
                        }
                    }
                    out.costs.shapes[k] = std::move(m);
                }
            }
        }
        return true;
    } catch (const std::exception &e) {
        if (error) *error = e.what();
        return false;
    }
}

} // namespace qwenedge::native
