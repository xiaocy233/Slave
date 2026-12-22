#pragma once
#include "tune_types.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace qwenedge::native {
__device__ __forceinline__ TuneLayerRecord *active_tune_record(const TuneControl *ctrl,
                                                               TuneLayerRecord *ring, int layer) {
    if (!ctrl || !ring || layer < 0 || layer >= ctrl->n_layers) return nullptr;
    if (!ctrl->record_routes && !ctrl->sample_timings) return nullptr;
    return ring + (size_t(ctrl->round_slot) * size_t(ctrl->n_layers) + size_t(layer));
}
struct ExpertTransfer {
    int expert, slot;
};
struct RouteLatency {
    struct Bin { int samples[3], mean_us[3]; } bins[16]{};
};
struct RouteTrial {
    unsigned long long start;
    int bin, choice;
};
__device__ __forceinline__ unsigned long long route_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void learn_route_latency(RouteLatency *model, const RouteTrial *trial) {
    if (!model || trial->bin < 0) return;
    const int us = int(min(5000000ull, route_clock() - trial->start) / 1000);
    auto &bin = model->bins[trial->bin];
    const int arm = trial->choice;
    const int samples = ++bin.samples[arm];
    const int window = min(24, samples);
    bin.mean_us[arm] = (bin.mean_us[arm] * (window - 1) + us + window / 2) / window;
}
struct CacheState {
    int *slots, *frequency, *last_use, *last_routed, *epoch, *count;
    ExpertTransfer *copies;
    int *slow_frequency = nullptr;
    RouteLatency *latency = nullptr;
    RouteTrial *trial = nullptr;
    const TuneControl *ctrl = nullptr;
    TuneLayerRecord *ring = nullptr;
    int layer_index = -1;
};

__device__ __forceinline__ uint64_t cache_warp_min(uint64_t value) {
    for (int offset = 16; offset; offset >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, value, offset);
        value = value < other ? value : other;
    }
    return value;
}

// A cache miss usually needs only one or two request/victim pairs. Select
// those pairs directly instead of sorting all 256 entries in that case.
__device__ void rank_cache_few(uint64_t key, int id, int loads, int n_warps, int *requests, int *victims) {
    __shared__ uint64_t warp_minimum[2][16], minimum[2];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int k = 0; k < loads; ++k) {
        uint64_t request = key < (uint64_t(1) << 63) ? key : UINT64_MAX;
        uint64_t victim = key >= (uint64_t(1) << 63) ? key : UINT64_MAX;
        request = cache_warp_min(request);
        victim = cache_warp_min(victim);
        if (!lane) { warp_minimum[0][warp] = request; warp_minimum[1][warp] = victim; }
        __syncthreads();
        if (!warp) {
            request = cache_warp_min(lane < n_warps ? warp_minimum[0][lane] : UINT64_MAX);
            victim = cache_warp_min(lane < n_warps ? warp_minimum[1][lane] : UINT64_MAX);
            if (!lane) { minimum[0] = request; minimum[1] = victim; }
        }
        __syncthreads();
        if (key == minimum[0]) { requests[k] = id; key = UINT64_MAX; }
        else if (key == minimum[1]) { victims[k] = id; key = UINT64_MAX; }
    }
}

// Keep intra-warp exchanges in registers. Only the cross-warp stages
// of the 256- or 512-element network need a shared-memory round trip.
template <int N>
__device__ void rank_cache_pow2(uint64_t key, int id, int misses, int loads,
                                int *requests, int *victims) {
    __shared__ uint64_t keys[N];
    __shared__ int ids[N];
    const int tid = threadIdx.x;
    for (int span = 2; span <= N; span *= 2) {
        for (int step = span / 2; step; step /= 2) {
            uint64_t peer;
            int peer_id;
            if (step < 32) {
                peer = __shfl_xor_sync(0xffffffffu, key, step);
                peer_id = __shfl_xor_sync(0xffffffffu, id, step);
            } else {
                keys[tid] = key;
                ids[tid] = id;
                __syncthreads();
                peer = keys[tid ^ step];
                peer_id = ids[tid ^ step];
                __syncthreads();
            }
            const bool keep_lower = bool(tid & span) == bool(tid & step);
            if (keep_lower ? peer < key : peer > key) {
                key = peer;
                id = peer_id;
            }
        }
    }
    if (tid < loads) requests[tid] = id;
    if (tid >= misses && tid < misses + loads) victims[tid - misses] = id;
}
__device__ __forceinline__ void rank_cache_256(uint64_t key, int id, int misses, int loads, int *requests, int *victims) { rank_cache_pow2<256>(key, id, misses, loads, requests, victims); }

// One block owns one layer. A resident expert voted for by any live row
// stays pinned for this pass. Misses with the most votes get the GPU slots.
__global__ void plan_expert_copies(CacheState cache, const int *ids, int rows, int top,
                                   int experts, int limit, bool predict, int cpu_cap,
                                   const float *predicted_logits, int predicted_stride = 256,
                                   const int *active_rows = nullptr) {
    extern __shared__ int data[];
    int *votes = data, *requests = data + experts, *victims = data + 2 * experts, *first = data + 3 * experts;
    const int e = threadIdx.x;
    const int live = active_rows ? min(rows, max(1, *active_rows)) : rows;
    __shared__ TuneControl s_ctrl;
    const bool has_ctrl = (cache.ctrl != nullptr && rows <= kTuneMaxRows);
    if (has_ctrl) {
        if (e == 0) s_ctrl = *cache.ctrl;
        __syncthreads();
    }
    TuneLayerRecord *rec = nullptr;
    if (has_ctrl) {
        limit = s_ctrl.prefetch_budget;
        const int active_c = (!predict && s_ctrl.probe_cpu_cap >= 0)
                                 ? s_ctrl.probe_cpu_cap
                                 : s_ctrl.cpu_cap;
        cpu_cap = rows <= 8 ? active_c : 0;
        if (s_ctrl.record_routes || s_ctrl.sample_timings) {
            rec = active_tune_record(&s_ctrl, cache.ring, cache.layer_index);
            if (rec && s_ctrl.sample_timings && !predict && e == 0)
                rec->layer_start_ns = route_clock();
        }
    }
    __shared__ int selected[8 * 16];
    // A zero transfer budget only needs ranked IDs for route recording.
    if (predicted_logits && (limit > 0 || !predict || (rec && s_ctrl.record_routes))) {
        const int warp = e / 32, lane = e % 32;
        const int per_lane = experts / 32;
        if (warp < live) {
            float values[16];
            for (int i = 0; i < per_lane; ++i) values[i] = predicted_logits[warp * predicted_stride + i * 32 + lane];
            for (int k = 0; k < top; ++k) {
                int best = 0;
                for (int i = 1; i < per_lane; ++i) if (values[i] > values[best]) best = i;
                float peak = values[best];
#pragma unroll
                for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
                const unsigned ties = __ballot_sync(0xffffffffu, values[best] == peak);
                const int chosen = ties ? __ffs(ties) - 1 : 0;
                if (lane == chosen) {
                    selected[warp * top + k] = 32 * best + lane;
                    values[best] = -INFINITY;
                }
            }
        }
        __syncthreads();
        ids = selected;
    }
    if (rec && has_ctrl && s_ctrl.record_routes) {
        const int n_ids = min(live * top, kTuneMaxRouteIds);
        if (predict) {
            for (int j = e; j < n_ids; j += experts) rec->predicted[j] = uint16_t(ids[j]);
            if (e == 0) rec->n_predicted = int16_t(n_ids);
        } else {
            for (int j = e; j < n_ids; j += experts) rec->actual[j] = uint16_t(ids[j]);
            if (e == 0) rec->n_actual = int16_t(n_ids);
        }
    }
    if (predict && limit <= 0) {
        if (e == 0) {
            *cache.count = 0;
            if (rec) rec->prefetch_loads = 0;
        }
        return;
    }
    __shared__ unsigned eligible[32];
    if (e == 0 && !predict) ++*cache.epoch;
    votes[e] = 0;
    first[e] = live * top;
    __syncthreads();
    for (int j = e; j < live * top; j += experts) {
        atomicAdd(votes + ids[j], 1);
        atomicMin(first + ids[j], j);
    }
    __syncthreads();
    const int slot = cache.slots[e], used = votes[e];
    const int epoch = *cache.epoch + int(predict);
    const bool recent = cache.last_routed[e] > 0 && cache.last_routed[e] == epoch - 1;
    const bool entry_budget = has_ctrl && s_ctrl.cpu_workers > 0 && cpu_cap > s_ctrl.cpu_workers;
    const int ctrl_cold_rows = (has_ctrl && s_ctrl.max_cpu_cold_rows >= 2 && cpu_cap > 0) ? 2 : 1;
    const int max_uses = entry_budget ? max(1, min(rows, cpu_cap)) : ctrl_cold_rows;
    // Speculative Tail Quarantine: cold experts routed ONLY by speculative tail rows (row >= 2)
    // are steered to CPU first and never allowed to evict hot resident slots or pollute frequency.
    const bool used_core = first[e] < min(rows, 2) * top;
    const bool tail_only_cold = (!predict && rows >= 3 && slot < 0 && used > 0 && !used_core);
    const bool candidate = cpu_cap && slot < 0 && used > 0 &&
                           ((used <= max_uses && (entry_budget || !recent)) || tail_only_cold);
    const int lane = e % 32, warp = e / 32;
    const unsigned mask = __ballot_sync(__activemask(), candidate);
    if (!lane) eligible[warp] = mask;
    __syncthreads();
    int rank_cpu = __popc(mask & ((1u << lane) - 1));
    for (int j = 0; candidate && j < warp; ++j) rank_cpu += __popc(eligible[j]);
    if (entry_budget && candidate) {
        rank_cpu = 0;
        for (int j = 0; j < experts; ++j) {
            const bool eligible_j = (eligible[j / 32] & (1u << (j % 32))) != 0;
            if (eligible_j && (votes[j] < used || (votes[j] == used && first[j] < first[e])))
                rank_cpu += votes[j];
        }
    }
    const bool use_bandit = !has_ctrl || !s_ctrl.fixed_policy;
    if (!predict && use_bandit && cache.latency && rows <= 4) {
        const int cold = __syncthreads_count(slot < 0 && used > 0);
        const int available_cpu = min(cpu_cap, __syncthreads_count(candidate));
        __shared__ int chosen_cap;
        if (!e) {
            auto &trial = *cache.trial;
            trial.bin = -1;
            chosen_cap = available_cpu;
            if (available_cpu >= 2) {
                const int bin = min(3, (available_cpu - 2) / 2) * 4 + min(3, (cold - available_cpu) / 2);
                const auto &history = cache.latency->bins[bin];
                const int seen = history.samples[0] + history.samples[1] + history.samples[2];
                int arm = 0;
                if (seen < 9 || seen % 32 == 0) arm = seen < 9 ? seen % 3 : (seen / 32) % 3;
                else for (int a = 1; a < 3; ++a) if (history.mean_us[a] < history.mean_us[arm]) arm = a;
                chosen_cap = (available_cpu * (3 - arm) + 1) / 3;
                trial = {route_clock(), bin, arm};
            }
        }
        __syncthreads();
        cpu_cap = chosen_cap;
    }
    const bool cpu = candidate && (entry_budget ? rank_cpu + used <= cpu_cap : rank_cpu < cpu_cap);
    const bool protect_previous = predict && *cache.epoch > 0;
    const bool miss = used && slot < 0 && !cpu;
    const bool victim = !used && slot >= 0 && !(protect_previous && cache.last_use[e] >= *cache.epoch);
    __syncthreads(); // Finish reading vote counts before marking CPU assignments.
    if (cpu) votes[e] = -used;
    const int cpu_count = __syncthreads_count(cpu);
    // One block plans the whole layer. Avoid a contended counter per
    // resident victim and skip both ranking barriers for an all-hit layer.
    const int misses = __syncthreads_count(miss);
    if (!predict && *cache.epoch > 1) {
        cache.frequency[e] = (cache.frequency[e] * 230) >> 8;
        if (cache.slow_frequency)
            cache.slow_frequency[e] = (cache.slow_frequency[e] * 1019) >> 10;
    }
    const int available = __syncthreads_count(victim);
    const int demand_limit = (!predict && rows <= 8 && has_ctrl && s_ctrl.demand_load_cap > 0 && cpu_cap > 0)
                                 ? s_ctrl.demand_load_cap : misses;
    const int loads = min(available, predict ? min(misses, limit) : min(misses, demand_limit));
    if (e == 0) {
        *cache.count = loads;
        if (rec) {
            if (predict) {
                rec->prefetch_loads = int16_t(loads);
            } else {
                int total_cand = 0;
                const int n_warps = (experts + 31) / 32;
                for (int w = 0; w < n_warps; ++w) total_cand += __popc(eligible[w]);
                rec->demand_loads = int16_t(loads);
                rec->cpu_candidates = int16_t(total_cand);
                rec->cpu_dispatched = int16_t(cpu_count);
            }
        }
    }
    auto lrfu_score = [&](int idx) -> int {
        const int slow = cache.slow_frequency ? cache.slow_frequency[idx] : 0;
        return min(1 << 20, cache.frequency[idx] + ((slow * 31) >> 8));
    };
    if (loads && (experts == 256 || experts == 512)) {
        uint64_t key = UINT64_MAX;
        const int sc_e = lrfu_score(e);
        if (miss) {
            const uint32_t inv_lrfu = uint32_t(max(0, (1 << 20) - min(1 << 20, sc_e + used * 287)));
            key = (uint64_t(tail_only_cold ? 1 : 0) << 44) | (uint64_t(rows - used) << 36) |
                  (uint64_t(inv_lrfu) << 12) | unsigned(first[e]);
        }
        if (victim)
            key = (uint64_t(1) << 63) | (uint64_t(sc_e) << 42) |
                  (uint64_t(unsigned(cache.last_use[e])) << 10) | unsigned(slot);
        if (loads <= 4) rank_cache_few(key, e, loads, experts / 32, requests, victims);
        else if (experts == 256) rank_cache_pow2<256>(key, e, misses, loads, requests, victims);
        else rank_cache_pow2<512>(key, e, misses, loads, requests, victims);
    } else if (loads && (miss || victim)) {
        int rank = 0;
        const int lf = lrfu_score(e);
        for (int j = 0; j < experts; ++j) {
            if (miss) {
                if (cache.slots[j] < 0 && (votes[j] > used || (votes[j] == used && first[j] < first[e]))) ++rank;
            } else if (!votes[j] && cache.slots[j] >= 0 &&
                       !(protect_previous && cache.last_use[j] >= *cache.epoch)) {
                const int f = lrfu_score(j);
                const int t = cache.last_use[j], lt = cache.last_use[e];
                if (f < lf || (f == lf && (t < lt || (t == lt && cache.slots[j] < slot)))) ++rank;
            }
        }
        if (rank < loads) (miss ? requests : victims)[rank] = e;
    }
    if (loads) {
        const bool guard = !predict && rows <= 8 && has_ctrl && cpu_cap > 0 && s_ctrl.demand_load_cap > 0;
        if (guard && e == 0) *cache.count = 0;
        __syncthreads();
        if (e < loads) {
            const int src = requests[e], old = victims[e];
            const bool admit = !guard || (lrfu_score(src) + votes[src] * 287 >= lrfu_score(old)) || votes[src] >= 3;
            if (admit) {
                const int idx = guard ? atomicAdd(cache.count, 1) : e;
                const int dst = cache.slots[old];
                cache.copies[idx] = {src, dst};
                cache.slots[old] = -1;
                cache.slots[src] = dst;
                cache.last_use[src] = *cache.epoch;
            }
        }
        __syncthreads();
    }
    if (!predict && used) {
        if (used_core || rows <= 2) {
            cache.frequency[e] = min(1 << 18, cache.frequency[e] + (used << 8));
            if (cache.slow_frequency)
                cache.slow_frequency[e] = min(1 << 19, cache.slow_frequency[e] + (used << 8));
            if (cache.slots[e] >= 0) cache.last_use[e] = *cache.epoch;
            cache.last_routed[e] = *cache.epoch;
        }
    }
}

struct CacheMatrix {
    const uint4 *host;
    uint4 *device;
    size_t stride;
};

// Pull original GGUF bytes from page-locked host memory. The copy list is
// device-generated and may change on every replay of the same CUDA Graph.
__device__ __forceinline__ void copy_expert_matrix(CacheMatrix m, ExpertTransfer copy,
                                                   int block, int blocks) {
    const uint4 *src = m.host + size_t(copy.expert) * m.stride;
    uint4 *dst = m.device + size_t(copy.slot) * m.stride;
    const unsigned step = blocks * blockDim.x;
    const size_t count = m.stride;
    size_t k = block * blockDim.x + threadIdx.x;
    for (; k + 3 * step < count; k += 4 * step) {
        const uint4 a = src[k], b = src[k + step], c = src[k + 2 * step], d = src[k + 3 * step];
        dst[k] = a;
        dst[k + step] = b;
        dst[k + 2 * step] = c;
        dst[k + 3 * step] = d;
    }
    for (; k < count; k += step) dst[k] = src[k];
}

// Issue a burst of adjacent PCIe cache lines before consuming the loads. Host
// weights are immutable. The streaming hint leaves L2 space for GPU-resident experts.
template<int Burst>
__global__ void stream_expert_copies(CacheState cache, CacheMatrix gate, CacheMatrix up, CacheMatrix down,
                                     bool predicted = false) {
    const int count = *cache.count;
    if (!count) return;
    __shared__ TuneLayerRecord *s_rec;
    if (threadIdx.x == 0) {
        s_rec = (cache.ctrl && cache.ctrl->sample_timings)
                    ? active_tune_record(cache.ctrl, cache.ring, cache.layer_index)
                    : nullptr;
        if (s_rec) {
            const unsigned long long t0 = route_clock();
            auto *dst = reinterpret_cast<unsigned long long *>(
                predicted ? &s_rec->prefetch_start_ns : &s_rec->demand_start_ns);
            atomicMin(dst, t0);
        }
    }
    __syncthreads();
    TuneLayerRecord *rec = s_rec;
    const int chunk = blockDim.x * Burst;
    const int ng = int((gate.stride + chunk - 1) / chunk);
    const int nu = int((up.stride + chunk - 1) / chunk);
    const int per = ng + nu + int((down.stride + chunk - 1) / chunk);
    for (int task = blockIdx.x; task < count * per; task += gridDim.x) {
        const int job = task % count;
        int tile = task / count;
        const CacheMatrix *matrix = &gate;
        if (tile >= ng) {
            tile -= ng;
            matrix = &up;
            if (tile >= nu) { tile -= nu; matrix = &down; }
        }
        const auto copy = cache.copies[job];
        const size_t offset = size_t(tile) * chunk + threadIdx.x;
        const auto *src = matrix->host + size_t(copy.expert) * matrix->stride;
        auto *dst = matrix->device + size_t(copy.slot) * matrix->stride;
        uint4 values[Burst];
#pragma unroll
        for (int i = 0; i < Burst; ++i) {
            const size_t pos = offset + i * blockDim.x;
            if (pos < matrix->stride) values[i] = __ldcs(src + pos);
        }
#pragma unroll
        for (int i = 0; i < Burst; ++i) {
            const size_t pos = offset + i * blockDim.x;
            if (pos < matrix->stride) __stcg(dst + pos, values[i]);
        }
    }
    if (rec) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned long long t1 = route_clock();
            auto *dst = reinterpret_cast<unsigned long long *>(
                predicted ? &rec->prefetch_end_ns : &rec->demand_end_ns);
            atomicMax(dst, t1);
        }
    }
}

__global__ void load_expert_copies(CacheState cache, CacheMatrix gate, CacheMatrix up, CacheMatrix down,
                                   bool predicted = false) {
    const int copies = *cache.count;
    if (!copies) return;
    __shared__ TuneLayerRecord *s_rec;
    if (threadIdx.x == 0) {
        s_rec = (cache.ctrl && cache.ctrl->sample_timings)
                    ? active_tune_record(cache.ctrl, cache.ring, cache.layer_index)
                    : nullptr;
        if (s_rec) {
            const unsigned long long t0 = route_clock();
            auto *dst = reinterpret_cast<unsigned long long *>(
                predicted ? &s_rec->prefetch_start_ns : &s_rec->demand_start_ns);
            atomicMin(dst, t0);
        }
    }
    __syncthreads();
    TuneLayerRecord *rec = s_rec;
    for (int job = 0; job < copies; ++job) {
        const ExpertTransfer copy = cache.copies[job];
        copy_expert_matrix(gate, copy, blockIdx.x, gridDim.x);
        copy_expert_matrix(up, copy, blockIdx.x, gridDim.x);
        copy_expert_matrix(down, copy, blockIdx.x, gridDim.x);
    }
    if (rec) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned long long t1 = route_clock();
            auto *dst = reinterpret_cast<unsigned long long *>(
                predicted ? &rec->prefetch_end_ns : &rec->demand_end_ns);
            atomicMax(dst, t1);
        }
    }
}
} // namespace qwenedge::native
