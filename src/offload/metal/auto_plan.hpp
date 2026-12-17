#pragma once

#include <cstddef>
#include <cstdint>

namespace qwenedge::native {

struct MetalAutoPlanInput {
    uint64_t budget_limit_bytes = 0;     // expert_budget.limit before KV reserve
    uint64_t remaining_budget_bytes = 0; // effective remaining bytes before state, KV hot, graph, experts
    uint64_t state_bytes = 0;            // estimated GDN + QSA index + draft state bytes
    uint64_t layer0_expert_bytes = 0;    // sum(gate+up+down nb[2]) * experts_per_layer for layer 0
    uint64_t avg_dyn_expert_bytes = 0;   // average per-expert bytes across layers 1..L-1
    uint64_t max_dyn_expert_bytes = 0;   // max per-expert bytes across layers 1..L-1 (for staging banks)
    uint64_t kv_row_bytes = 2048;        // bytes per QSA KV row (e.g., 2 * kv_heads * head_dim * 2)
    int context = 0;
    int total_layers = 0;
    int qsa_layers = 0;
    int experts_per_layer = 0;
    int top_k = 8;
    int hidden = 2048;
    int hc = 4;
    int verify_rows = 1;                 // width + 1
    int draft_window = 0;                // DFlash2 draft window (e.g. 2048), 0 if no DFlash2
    bool draft_dflash2 = false;
    bool supports_wide_4096 = false;     // true for Metal QSA HyperConnection without host KV/place
    bool dynamic_decode_kv = false;      // true when Decode can dynamically expand v.hot after Prefill
    bool user_specified_budget = false;  // true when --available-memory-gib explicitly bounds process memory
    int explicit_ubatch = 0;             // 0 = auto, >0 = locked
    int explicit_kv_host_mb = -1;        // -1 = auto, >=0 = locked
    double ssd_seq_gbps = 0.0;           // 0 = hardware prior
    double ssd_rand_gbps = 0.0;          // 0 = hardware prior
    double gpu_prefill_tps = 0.0;        // 0 = hardware prior
};

struct MetalAutoPlan {
    int ubatch = 2048;
    int kv_host_mb = 256;
    int est_decode_kv_host_mb = 256;
    int est_chunks = 1;
    int est_prefill_slots = 0;
    int est_decode_slots = 0;
    bool est_pin1 = false;
};

struct MetalDecodeKvInput {
    uint64_t total_decode_budget_bytes = 0; // decode_expand_budget(0) + current v.hot bytes
    uint64_t budget_limit_bytes = 0;        // expert_budget.limit
    uint64_t avg_dyn_expert_bytes = 0;      // average per-expert bytes across dynamic layers
    uint64_t kv_row_bytes = 2048;           // bytes per QSA KV row
    int actual_tokens = 0;                  // current live sequence length (pos + width)
    int qsa_layers = 0;
    int total_layers = 0;
    int pinned_layers = 0;
    int experts_per_layer = 0;
    int min_decode_slots = 0;               // current prefill cap (expand_for_decode never shrinks below this)
    int cur_kv_host_mb = 0;                 // current v.hot budget in MiB
    int top_k = 8;
    int verify_rows = 1;
    bool user_specified_budget = false;
    double ssd_seq_gbps = 0.0;
    double ssd_rand_gbps = 0.0;
};

struct MetalDecodeKvPlan {
    int kv_host_mb = 0;
    int est_decode_slots = 0;
    double est_kv_ms = 0.0;
    double est_moe_ms = 0.0;
};

// Shared OS page-cache headroom curve for cold QSA KV reads during Decode.
size_t metal_decode_io_headroom_bytes(size_t cold_bytes, size_t host_budget_bytes);

MetalAutoPlan solve_metal_kv_ubatch(const MetalAutoPlanInput &in);
MetalDecodeKvPlan solve_metal_decode_kv(const MetalDecodeKvInput &in);

} // namespace qwenedge::native
