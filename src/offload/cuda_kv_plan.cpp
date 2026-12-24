#include "offload/cuda_kv_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace qwenedge::native {

const char *cuda_kv_plan_mode_name(CudaKvPlanMode mode) {
    switch (mode) {
    case CudaKvPlanMode::AllGpu:
        return "all_gpu";
    case CudaKvPlanMode::GpuHotPlusPinnedHost:
        return "gpu_hot_pinned_host";
    case CudaKvPlanMode::TieredSsd:
        return "tiered_ssd";
    case CudaKvPlanMode::CpuFallback:
        return "cpu_fallback";
    }
    return "unknown";
}

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

int ceil_mib(uint64_t bytes) {
    if (bytes == 0) return 0;
    const uint64_t mib = (bytes + kMiB - 1ull) >> 20;
    return int(std::min<uint64_t>(mib, uint64_t(std::numeric_limits<int>::max())));
}

int floor_mib(uint64_t bytes) {
    const uint64_t mib = bytes >> 20;
    return int(std::min<uint64_t>(mib, uint64_t(std::numeric_limits<int>::max())));
}

int align_down_64_mib(uint64_t bytes) {
    const int mb = floor_mib(bytes);
    return (mb / 64) * 64;
}

double kv_recency_hit_rate(double hot_cells, double ctx, int index_budget) {
    if (ctx <= 0.0 || hot_cells >= ctx) return 1.0;
    if (hot_cells <= 0.0) return 0.0;
    constexpr double kLocalShare = 0.58;
    constexpr double kColdShare = 1.0 - kLocalShare;
    const double eff_budget = double(std::max(index_budget, 256));
    const double w_rec = std::min(ctx, std::max(eff_budget * 6.0, 12288.0));
    const double r = std::clamp(hot_cells / ctx, 0.0, 1.0);
    const double h_local = 1.0 - std::exp(-hot_cells / w_rec);
    const double h_cold = std::pow(r, 0.75);
    return std::clamp(kLocalShare * h_local + kColdShare * h_cold, 0.0, 1.0);
}

} // namespace

CudaKvExpertPlan solve_cuda_kv_expert_plan(const CudaKvExpertPlanInput &in) {
    CudaKvExpertPlan out{};

    const uint64_t qsa_layers = uint64_t(std::max(0, in.qsa_layers));
    const uint64_t ctx = uint64_t(std::max(0, in.context));
    const uint64_t cell_all_layers_bytes = qsa_layers * uint64_t(in.kv_row_bytes);
    const uint64_t full_kv_bytes = cell_all_layers_bytes * ctx;
    const int full_kv_mb = ceil_mib(full_kv_bytes);
    out.full_kv_mb = full_kv_mb;

    const uint64_t vram_for_kv_and_experts =
        in.free_vram_after_backbone_bytes > in.non_kv_state_and_workspace_bytes
            ? (in.free_vram_after_backbone_bytes - in.non_kv_state_and_workspace_bytes)
            : 0ull;

    auto compute_slots = [&](uint64_t expert_vram_bytes) -> int {
        if (in.experts_per_layer <= 0) return 0;
        if (in.requested_gpu_experts >= 0) return std::min(in.requested_gpu_experts, in.experts_per_layer);
        if (in.avg_expert_slot_bytes == 0) return in.experts_per_layer;
        return int(std::min<uint64_t>(uint64_t(in.experts_per_layer), expert_vram_bytes / in.avg_expert_slot_bytes));
    };

    // -------------------------------------------------------------------------
    // Step 1: Host RAM Safe Ceiling (safe_host_bytes & resolved_kv_host_mb)
    // -------------------------------------------------------------------------
    const uint64_t os_margin = std::min<uint64_t>(
        in.available_host_ram_bytes,
        std::max<uint64_t>(4ull * kGiB, in.available_host_ram_bytes / 10ull));
    const uint64_t avail_after_os =
        in.available_host_ram_bytes > os_margin ? (in.available_host_ram_bytes - os_margin) : 0ull;

    uint64_t safe_host_bytes = 0;
    if (in.requested_kv_host_mb == 0) {
        safe_host_bytes = 0;
        out.resolved_kv_host_mb = 0;
    } else if (in.requested_kv_host_mb > 0) {
        safe_host_bytes = uint64_t(in.requested_kv_host_mb) << 20;
        out.resolved_kv_host_mb = in.requested_kv_host_mb;
    } else if (in.requested_kv_host_mb == QWENEDGE_KV_BUDGET_UNLIMITED) {
        safe_host_bytes = full_kv_bytes;
        out.resolved_kv_host_mb = full_kv_mb;
    } else {
        // QWENEDGE_KV_BUDGET_AUTO (-2): protect host model weights + OS from OOM/swap.
        if (avail_after_os > in.host_model_weight_bytes) {
            const uint64_t headroom = avail_after_os - in.host_model_weight_bytes;
            safe_host_bytes = std::min<uint64_t>(full_kv_bytes, headroom);
            out.resolved_kv_host_mb = (safe_host_bytes >= full_kv_bytes) ? full_kv_mb : floor_mib(safe_host_bytes);
        } else if (in.has_kv_ssd && avail_after_os > 0) {
            // Host weights exceed RAM (mmap streaming active): reserve a small bounded SSD
            // page cache so cold KV does not thrash mmap'd expert pages.
            const uint64_t max_safe_cache = std::min<uint64_t>(1ull * kGiB, avail_after_os / 8ull);
            const uint64_t target_cache = std::max<uint64_t>(256ull * kMiB, avail_after_os / 32ull);
            const uint64_t ssd_cache = std::min<uint64_t>(max_safe_cache, target_cache);
            safe_host_bytes = std::min<uint64_t>(full_kv_bytes, ssd_cache);
            out.resolved_kv_host_mb = (safe_host_bytes >= full_kv_bytes) ? full_kv_mb : floor_mib(safe_host_bytes);
        } else {
            safe_host_bytes = 0;
            out.resolved_kv_host_mb = 0;
        }
    }

    // -------------------------------------------------------------------------
    // Step 2: Resolve GPU KV Budget & Joint Expert-Slot Plan
    // -------------------------------------------------------------------------
    if (in.cpu_kv) {
        out.mode = CudaKvPlanMode::CpuFallback;
        out.resolved_kv_gpu_mb = 0;
        out.estimated_gpu_kv_bytes = 0;
        out.estimated_gpu_experts = compute_slots(vram_for_kv_and_experts);
        out.rationale = "explicit --cpu-kv";
        return out;
    }

    if (full_kv_bytes == 0) {
        out.mode = CudaKvPlanMode::AllGpu;
        out.resolved_kv_gpu_mb =
            in.requested_kv_gpu_mb >= 0 ? in.requested_kv_gpu_mb : QWENEDGE_KV_BUDGET_UNLIMITED;
        out.estimated_gpu_kv_bytes = 0;
        out.estimated_gpu_experts = compute_slots(vram_for_kv_and_experts);
        out.rationale = "no QSA KV layers";
        return out;
    }

    auto spill_mode = [&]() -> CudaKvPlanMode {
        if (in.has_kv_ssd) return CudaKvPlanMode::TieredSsd;
        if (in.supports_mapped_qsa_kv) return CudaKvPlanMode::GpuHotPlusPinnedHost;
        return CudaKvPlanMode::CpuFallback;
    };

    // Explicit user cap: requested_kv_gpu_mb >= 0 (0 = off, >0 = exact MiB cap).
    if (in.requested_kv_gpu_mb >= 0) {
        const uint64_t cap_bytes = uint64_t(in.requested_kv_gpu_mb) << 20;
        if (in.requested_kv_gpu_mb > 0 && full_kv_bytes <= cap_bytes) {
            out.mode = CudaKvPlanMode::AllGpu;
            out.resolved_kv_gpu_mb = in.requested_kv_gpu_mb;
            out.estimated_gpu_kv_bytes = full_kv_bytes;
            const uint64_t rem =
                vram_for_kv_and_experts > full_kv_bytes ? (vram_for_kv_and_experts - full_kv_bytes) : 0ull;
            out.estimated_gpu_experts = compute_slots(rem);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "explicit cap %d MiB covers full KV (%d MiB)",
                          in.requested_kv_gpu_mb, full_kv_mb);
            out.rationale = buf;
            return out;
        }
        out.mode = spill_mode();
        out.resolved_kv_gpu_mb = in.requested_kv_gpu_mb;
        out.estimated_gpu_kv_bytes = std::min(cap_bytes, full_kv_bytes);
        const uint64_t rem = vram_for_kv_and_experts > out.estimated_gpu_kv_bytes
                                 ? (vram_for_kv_and_experts - out.estimated_gpu_kv_bytes)
                                 : 0ull;
        out.estimated_gpu_experts = compute_slots(rem);
        char buf[192];
        if (!in.has_kv_ssd && safe_host_bytes < full_kv_bytes) {
            std::snprintf(buf, sizeof(buf),
                          "explicit cap %d MiB < full KV %d MiB; host cap %d MiB < full KV (no SSD)",
                          in.requested_kv_gpu_mb, full_kv_mb, out.resolved_kv_host_mb);
        } else {
            std::snprintf(buf, sizeof(buf), "explicit cap %d MiB < full KV %d MiB; spilling to %s",
                          in.requested_kv_gpu_mb, full_kv_mb, cuda_kv_plan_mode_name(out.mode));
        }
        out.rationale = buf;
        return out;
    }

    // Unlimited GPU KV: prioritize AllGpu up to physical VRAM (do NOT shrink for extra expert slots).
    if (in.requested_kv_gpu_mb == QWENEDGE_KV_BUDGET_UNLIMITED) {
        uint64_t min_expert_bytes = 0;
        if (in.experts_per_layer > 0 && in.avg_expert_slot_bytes > 0) {
            if (in.requested_gpu_experts == 0) {
                min_expert_bytes = 0;
            } else if (in.requested_gpu_experts > 0) {
                min_expert_bytes =
                    uint64_t(std::min(in.requested_gpu_experts, in.experts_per_layer)) * in.avg_expert_slot_bytes;
            } else {
                min_expert_bytes = uint64_t(std::min(in.experts_per_layer, 16)) * in.avg_expert_slot_bytes;
            }
        }
        const uint64_t vram_usable_for_kv =
            vram_for_kv_and_experts > min_expert_bytes ? (vram_for_kv_and_experts - min_expert_bytes) : 0ull;
        const bool can_spill = in.has_kv_ssd || (in.supports_mapped_qsa_kv && safe_host_bytes >= full_kv_bytes);

        if (full_kv_bytes <= vram_usable_for_kv || !can_spill) {
            out.mode = CudaKvPlanMode::AllGpu;
            out.resolved_kv_gpu_mb = in.has_kv_ssd ? full_kv_mb : QWENEDGE_KV_BUDGET_UNLIMITED;
            out.estimated_gpu_kv_bytes = full_kv_bytes;
            const uint64_t rem =
                vram_for_kv_and_experts > full_kv_bytes ? (vram_for_kv_and_experts - full_kv_bytes) : 0ull;
            out.estimated_gpu_experts = compute_slots(rem);
            char buf[192];
            if (full_kv_bytes <= vram_usable_for_kv) {
                std::snprintf(buf, sizeof(buf), "unlimited GPU KV: full KV %d MiB fits in VRAM", full_kv_mb);
            } else {
                std::snprintf(buf, sizeof(buf),
                              "unlimited GPU KV: full KV %d MiB exceeds usable VRAM %d MiB (spill unavailable)",
                              full_kv_mb, floor_mib(vram_usable_for_kv));
            }
            out.rationale = buf;
            return out;
        }

        const uint64_t slack = std::min<uint64_t>(256ull * kMiB, vram_usable_for_kv / 8ull);
        const uint64_t hot_raw = vram_usable_for_kv > slack ? (vram_usable_for_kv - slack) : 0ull;
        const int hot_mb = std::clamp(align_down_64_mib(hot_raw), 0, std::max(0, full_kv_mb - 1));
        out.mode = spill_mode();
        out.resolved_kv_gpu_mb = hot_mb;
        out.estimated_gpu_kv_bytes = uint64_t(hot_mb) << 20;
        const uint64_t rem = vram_for_kv_and_experts > out.estimated_gpu_kv_bytes
                                 ? (vram_for_kv_and_experts - out.estimated_gpu_kv_bytes)
                                 : 0ull;
        out.estimated_gpu_experts = compute_slots(rem);
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "unlimited GPU KV overflows VRAM (%d > %d MiB); spilling with %d MiB GPU hot KV",
                      full_kv_mb, floor_mib(vram_usable_for_kv), hot_mb);
        out.rationale = buf;
        return out;
    }

    // -------------------------------------------------------------------------
    // Core Joint Optimization: requested_kv_gpu_mb == QWENEDGE_KV_BUDGET_AUTO (-2)
    // -------------------------------------------------------------------------
    const bool experts_fixed =
        (in.experts_per_layer <= 0 || in.avg_expert_slot_bytes == 0 || in.requested_gpu_experts >= 0);
    const int fixed_slots =
        in.experts_per_layer <= 0
            ? 0
            : (in.requested_gpu_experts >= 0 ? std::min(in.requested_gpu_experts, in.experts_per_layer)
                                             : in.experts_per_layer);
    const uint64_t all_experts_bytes = uint64_t(fixed_slots) * in.avg_expert_slot_bytes;
    const uint64_t min_kv_margin = std::min<uint64_t>(full_kv_bytes, 256ull * kMiB);

    const bool can_spill_host = !in.has_kv_ssd && in.supports_mapped_qsa_kv && safe_host_bytes >= full_kv_bytes;
    const bool can_spill_ssd = in.has_kv_ssd;
    const bool can_spill = can_spill_host || can_spill_ssd;

    // Case A: Fully Resident Model (all experts fit in VRAM, or user fixed --gpu-experts)
    if (experts_fixed || vram_for_kv_and_experts >= all_experts_bytes + min_kv_margin) {
        const uint64_t rem =
            vram_for_kv_and_experts > all_experts_bytes ? (vram_for_kv_and_experts - all_experts_bytes) : 0ull;
        if (rem >= full_kv_bytes) {
            out.mode = CudaKvPlanMode::AllGpu;
            out.resolved_kv_gpu_mb = in.has_kv_ssd ? full_kv_mb : QWENEDGE_KV_BUDGET_UNLIMITED;
            out.estimated_gpu_kv_bytes = full_kv_bytes;
            out.estimated_gpu_experts = fixed_slots;
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "resident model: full KV %d MiB fits in %d MiB free VRAM after experts",
                          full_kv_mb, floor_mib(rem));
            out.rationale = buf;
            return out;
        }
        if (can_spill) {
            const uint64_t slack =
                std::min<uint64_t>(512ull * kMiB, std::max<uint64_t>(128ull * kMiB, rem / 8ull));
            const uint64_t hot_raw = rem > slack ? (rem - slack) : 0ull;
            const int hot_mb = std::clamp(align_down_64_mib(hot_raw), 0, std::max(0, full_kv_mb - 1));
            out.mode = spill_mode();
            out.resolved_kv_gpu_mb = hot_mb;
            out.estimated_gpu_kv_bytes = uint64_t(hot_mb) << 20;
            out.estimated_gpu_experts = fixed_slots;
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "resident model: full KV %d MiB > %d MiB rem VRAM; %d MiB GPU hot KV + %d MiB host",
                          full_kv_mb, floor_mib(rem), hot_mb, out.resolved_kv_host_mb);
            out.rationale = buf;
            return out;
        }
        out.mode = CudaKvPlanMode::AllGpu;
        out.resolved_kv_gpu_mb = QWENEDGE_KV_BUDGET_UNLIMITED;
        out.estimated_gpu_kv_bytes = full_kv_bytes;
        const uint64_t rem_after_kv =
            vram_for_kv_and_experts > full_kv_bytes ? (vram_for_kv_and_experts - full_kv_bytes) : 0ull;
        out.estimated_gpu_experts = compute_slots(rem_after_kv);
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "resident model: full KV %d MiB exceeds %d MiB rem VRAM but spill unavailable",
                      full_kv_mb, floor_mib(rem));
        out.rationale = buf;
        return out;
    }

    // Case B: MoE Offload Model (VRAM is shared between GPU Hot KV and resident expert slots)
    if (!can_spill) {
        out.mode = CudaKvPlanMode::AllGpu;
        out.resolved_kv_gpu_mb = QWENEDGE_KV_BUDGET_UNLIMITED;
        out.estimated_gpu_kv_bytes = full_kv_bytes;
        const uint64_t rem_after_kv =
            vram_for_kv_and_experts > full_kv_bytes ? (vram_for_kv_and_experts - full_kv_bytes) : 0ull;
        out.estimated_gpu_experts = compute_slots(rem_after_kv);
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "MoE offload: cannot spill full KV %d MiB (safe host %d MiB, no SSD); keeping AllGpu",
                      full_kv_mb, out.resolved_kv_host_mb);
        out.rationale = buf;
        return out;
    }

    constexpr int kBaseCands[] = {0,    128,  256,  384,  512,  768,  1024,  1536,
                                  2048, 3072, 4096, 6144, 8192, 12288, 16384};
    std::vector<int> cands;
    cands.reserve(sizeof(kBaseCands) / sizeof(kBaseCands[0]) + 1);
    for (int c : kBaseCands) {
        if (c < full_kv_mb) cands.push_back(c);
    }
    cands.push_back(full_kv_mb);

    const int moe_layers = std::max(1, in.total_moe_layers);
    const int top_k = std::max(1, in.top_k);
    const double eb = double(in.avg_expert_slot_bytes) / double(moe_layers);

    constexpr double kPcieExpBps = 18.0 * double(kGiB);
    constexpr double kSsdExpBps = 4.5 * double(kGiB);
    constexpr double kPcieKvBps = 16.0 * double(kGiB);
    constexpr double kSsdKvBps = 4.5 * double(kGiB);
    constexpr double kExposedExpFrac = 0.55;
    constexpr double kZipfAlpha = 1.5;
    constexpr double kOffloadDispatchMs = 0.15;

    double exp_ram_cov = 1.0;
    if (in.host_model_weight_bytes > 0) {
        if (avail_after_os > safe_host_bytes) {
            exp_ram_cov = std::clamp(
                double(avail_after_os - safe_host_bytes) / double(in.host_model_weight_bytes), 0.2, 1.0);
        } else {
            exp_ram_cov = 0.2;
        }
    }
    const double exp_miss_ms =
        (eb * exp_ram_cov / kPcieExpBps + eb * (1.0 - exp_ram_cov) / kSsdExpBps) * 1000.0 * kExposedExpFrac;

    const double k_sel = double(std::min<uint64_t>(ctx, uint64_t(std::max(1, in.index_budget))));
    const double kv_read_bytes = double(cell_all_layers_bytes) * k_sel;
    const double host_cells =
        cell_all_layers_bytes > 0 ? (double(safe_host_bytes) / double(cell_all_layers_bytes)) : 0.0;

    const int max_possible_slots = compute_slots(vram_for_kv_and_experts);
    const int min_feasible_slots = std::min(in.experts_per_layer, std::min(16, max_possible_slots));

    // On MoE offload models, Prefill already saturates PCIe streaming cold experts.
    // Offloading KV to host RAM when full KV comfortably fits in VRAM with a healthy
    // resident expert cache (>=25% of experts, >=96 slots, KV <= 35% of pool) hurts
    // Prefill via PCIe contention and adds Decode staging/dedup overhead.
    if (full_kv_bytes <= vram_for_kv_and_experts) {
        const int slots_all_gpu = compute_slots(vram_for_kv_and_experts - full_kv_bytes);
        const int healthy_slots = std::min(in.experts_per_layer, std::max(96, in.experts_per_layer / 4));
        if (can_spill_host && in.experts_per_layer > 0 && in.avg_expert_slot_bytes > 0 &&
            slots_all_gpu < in.experts_per_layer && full_kv_mb >= 512) {
            constexpr uint64_t kDecodeReclaimBytes = 1024ull * kMiB;
            const uint64_t decode_pool = vram_for_kv_and_experts + kDecodeReclaimBytes;
            const int decode_slots_all_gpu = compute_slots(decode_pool > full_kv_bytes ? (decode_pool - full_kv_bytes) : 0ull);
            if (decode_slots_all_gpu < in.experts_per_layer && decode_pool > all_experts_bytes) {
                const uint64_t hot_avail = decode_pool - all_experts_bytes;
                const uint64_t slack = std::min<uint64_t>(256ull * kMiB, hot_avail / 6ull);
                const uint64_t hot_raw = hot_avail > slack ? (hot_avail - slack) : 0ull;
                const int hot_mb = std::clamp(align_down_64_mib(hot_raw), 0, std::max(0, full_kv_mb - 64));
                if (hot_mb >= 512 && uint64_t(hot_mb) * 2ull >= uint64_t(full_kv_mb)) {
                    out.mode = CudaKvPlanMode::GpuHotPlusPinnedHost;
                    out.resolved_kv_gpu_mb = hot_mb;
                    out.estimated_gpu_kv_bytes = uint64_t(hot_mb) << 20;
                    const uint64_t rem_prefill =
                        vram_for_kv_and_experts > out.estimated_gpu_kv_bytes
                            ? (vram_for_kv_and_experts - out.estimated_gpu_kv_bytes)
                            : 0ull;
                    out.estimated_gpu_experts = compute_slots(rem_prefill);
                    char buf[224];
                    std::snprintf(buf, sizeof(buf),
                                  "near-resident unlock: %d/%d MiB GPU hot KV unlocks %d/%d full decode residency",
                                  hot_mb, full_kv_mb, in.experts_per_layer, in.experts_per_layer);
                    out.rationale = buf;
                    return out;
                }
            }
        }
        if (slots_all_gpu >= healthy_slots && full_kv_bytes * 100ull <= vram_for_kv_and_experts * 35ull) {
            out.mode = CudaKvPlanMode::AllGpu;
            out.resolved_kv_gpu_mb = QWENEDGE_KV_BUDGET_UNLIMITED;
            out.estimated_gpu_kv_bytes = full_kv_bytes;
            out.estimated_gpu_experts = slots_all_gpu;
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "MoE offload: AllGpu %d MiB preserves %d/%d slots without Prefill/Decode PCIe KV contention",
                          full_kv_mb, slots_all_gpu, in.experts_per_layer);
            out.rationale = buf;
            return out;
        }
    }

    bool found = false;
    double best_total_ms = std::numeric_limits<double>::infinity();
    double best_moe_ms = 0.0;
    double best_kv_ms = 0.0;
    int best_g_mb = 0;
    int best_slots = max_possible_slots;

    for (int g_mb : cands) {
        const uint64_t g_bytes = (g_mb >= full_kv_mb) ? full_kv_bytes : (uint64_t(g_mb) << 20);
        if (g_bytes > vram_for_kv_and_experts) continue;

        const uint64_t rem_vram = vram_for_kv_and_experts - g_bytes;
        const int slots = compute_slots(rem_vram);
        if (g_mb > 0 && slots < min_feasible_slots) continue;

        const double f = std::clamp(double(slots) / double(in.experts_per_layer), 0.0, 1.0);
        const double miss_rate = std::pow(1.0 - f, kZipfAlpha);
        const double t_moe = double(moe_layers) * double(top_k) * miss_rate * exp_miss_ms;

        double t_kv = 0.0;
        const double hot_cells =
            cell_all_layers_bytes > 0 ? (double(g_bytes) / double(cell_all_layers_bytes)) : double(ctx);
        if (g_mb < full_kv_mb && hot_cells < double(ctx)) {
            const double h_gpu = kv_recency_hit_rate(hot_cells, double(ctx), in.index_budget);
            const double h_ram =
                safe_host_bytes > 0
                    ? kv_recency_hit_rate(std::min(double(ctx), hot_cells + host_cells), double(ctx), in.index_budget)
                    : h_gpu;
            const double ram_miss_frac = std::max(0.0, h_ram - h_gpu);
            const double ssd_miss_frac = std::max(0.0, 1.0 - h_ram);
            t_kv = (kv_read_bytes * ram_miss_frac / kPcieKvBps + kv_read_bytes * ssd_miss_frac / kSsdKvBps) * 1000.0 +
                   kOffloadDispatchMs;
        }

        const double total_ms = t_moe + t_kv;
        if (!found || total_ms < best_total_ms) {
            found = true;
            best_total_ms = total_ms;
            best_moe_ms = t_moe;
            best_kv_ms = t_kv;
            best_g_mb = g_mb;
            best_slots = slots;
        }
    }

    if (!found) {
        best_g_mb = 0;
        best_slots = max_possible_slots;
    }

    if (best_g_mb >= full_kv_mb) {
        out.mode = CudaKvPlanMode::AllGpu;
        out.resolved_kv_gpu_mb = in.has_kv_ssd ? full_kv_mb : QWENEDGE_KV_BUDGET_UNLIMITED;
        out.estimated_gpu_kv_bytes = full_kv_bytes;
        out.estimated_gpu_experts = best_slots;
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "joint opt: AllGpu %d MiB beats offload (T_moe=%.2fms T_kv=0.00ms, %d/%d slots)",
                      full_kv_mb, best_moe_ms, best_slots, in.experts_per_layer);
        out.rationale = buf;
    } else {
        out.mode = spill_mode();
        out.resolved_kv_gpu_mb = best_g_mb;
        out.estimated_gpu_kv_bytes = uint64_t(best_g_mb) << 20;
        out.estimated_gpu_experts = best_slots;
        char buf[224];
        std::snprintf(buf, sizeof(buf),
                      "joint opt: %d MiB GPU hot / %d MiB full KV (T_moe=%.2fms T_kv=%.2fms, %d/%d slots)",
                      best_g_mb, full_kv_mb, best_moe_ms, best_kv_ms, best_slots, in.experts_per_layer);
        out.rationale = buf;
    }
    return out;
}

} // namespace qwenedge::native
