#pragma once
#include <cstdint>

namespace qwenedge::native {

inline constexpr int kTuneMaxRows = 8;
inline constexpr int kTuneMaxTopK = 10;
inline constexpr int kTuneMaxRouteIds = kTuneMaxRows * kTuneMaxTopK; // 80
inline constexpr int kTuneRingSlots = 128;

// Host-mapped control block read on-device inside captured CUDA Graphs.
// Updating fields between graph replays adjusts (p, c) and sampling with zero graph recapture.
struct alignas(64) TuneControl {
    int32_t prefetch_budget;   // active cross-layer prefetch cap p
    int32_t cpu_cap;           // active CPU cold-miss dispatch cap c
    int32_t probe_cpu_cap;     // >= 0 temporarily overrides cpu_cap for one sampled round
    int32_t fixed_policy;      // 1 = enforce exact (p, c) without legacy 3-arm bandit scaling
    int32_t record_routes;     // 1 = write predicted & actual top-k expert IDs into ring
    int32_t sample_timings;    // 1 = record %%globaltimer copy & compute timestamps into ring
    int32_t round_slot;        // ring index [0 .. kTuneRingSlots - 1]
    int32_t n_layers;          // number of MoE layers per round slot
    int32_t cpu_workers;       // automatic entry budget when dispatch exceeds worker capacity
    int32_t max_cpu_cold_rows; // 1 (default) or 2 when cost model confirms CPU beats PCIe demand copy
    int32_t demand_load_cap;   // 0 = unlimited; >0 caps per-layer PCIe demand loads when CPU absorbs overflow
};

// Per-layer route and hardware timing record stored in host-mapped pinned memory.
struct alignas(64) TuneLayerRecord {
    uint16_t predicted[kTuneMaxRouteIds];
    uint16_t actual[kTuneMaxRouteIds];
    int16_t n_predicted;
    int16_t n_actual;
    int16_t prefetch_loads;
    int16_t demand_loads;
    int16_t cpu_candidates;
    int16_t cpu_dispatched;
    int32_t cpu_jobs_executed;
    uint64_t prefetch_start_ns;
    uint64_t prefetch_end_ns;
    uint64_t demand_start_ns;
    uint64_t demand_end_ns;
    uint64_t gpu_start_ns;
    uint64_t gpu_end_ns;
    uint64_t layer_start_ns;
    uint64_t layer_end_ns;
    uint64_t cpu_exec_ns;
};

} // namespace qwenedge::native
