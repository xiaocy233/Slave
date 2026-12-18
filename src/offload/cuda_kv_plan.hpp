#pragma once

#include "qwenedge/inference.h"
#include <cstddef>
#include <cstdint>
#include <string>

namespace qwenedge::native {

enum class CudaKvPlanMode {
    AllGpu,               // Full KV fits in GPU budget cleanly
    GpuHotPlusPinnedHost, // Cell-level GPU Hot Ring + full Pinned Host RAM (zero SSD)
    TieredSsd,            // GPU Hot KV + Host RAM page cache + SSD Archive (--kv-ssd-dir)
    CpuFallback,          // Explicit --cpu-kv
};

const char *cuda_kv_plan_mode_name(CudaKvPlanMode mode);

struct CudaKvExpertPlanInput {
    uint64_t total_vram_bytes = 0;
    uint64_t free_vram_after_backbone_bytes = 0;
    uint64_t non_kv_state_and_workspace_bytes = 0;

    uint64_t available_host_ram_bytes = 0;
    uint64_t host_model_weight_bytes = 0;

    int total_layers = 0;
    int qsa_layers = 0;
    int total_moe_layers = 0;

    size_t kv_row_bytes = 0; // K+V bytes per cell per QSA layer
    int context = 0;
    int index_budget = 2048;

    int experts_per_layer = 0;
    int top_k = 0;
    uint64_t avg_expert_slot_bytes = 0; // bytes across all MoE layers for +1 expert slot/layer

    int requested_kv_gpu_mb = QWENEDGE_KV_BUDGET_AUTO;
    int requested_kv_host_mb = QWENEDGE_KV_BUDGET_AUTO;

    bool has_kv_ssd = false;
    bool cpu_kv = false;
    int requested_gpu_experts = -1; // -1 = auto, >=0 = explicit cap
    bool supports_mapped_qsa_kv = true;
};

struct CudaKvExpertPlan {
    CudaKvPlanMode mode = CudaKvPlanMode::AllGpu;
    int resolved_kv_gpu_mb = QWENEDGE_KV_BUDGET_UNLIMITED;
    int resolved_kv_host_mb = 0;
    uint64_t estimated_gpu_kv_bytes = 0;
    int estimated_gpu_experts = 0;
    int full_kv_mb = 0;
    std::string rationale;
};

CudaKvExpertPlan solve_cuda_kv_expert_plan(const CudaKvExpertPlanInput &in);

} // namespace qwenedge::native
