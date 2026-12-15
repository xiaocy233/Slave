#pragma once
#include "expert_cache.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace qwenedge::native {
struct CpuSignal {
    alignas(64) uint32_t published;
    int layer, rows, timed_out;
    alignas(64) uint32_t completed;
    alignas(64) int live_rows;
    alignas(64) uint64_t all_resident;
};

__device__ __forceinline__ uint32_t system_read(const uint32_t *p) {
#if __CUDA_ARCH__ >= 700
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
#else
    return *reinterpret_cast<const volatile uint32_t *>(p);
#endif
}

__global__ void publish_cpu_routes(CpuSignal *signal, int layer, int rows, int width, int top,
                                   const float *x, const int *ids, const float *weights, const int *slots,
                                   bool dynamic, float *host_x, int *host_ids, float *host_weights,
                                   int *resident_ids, int *needs_cpu, IqRouteGroups *groups,
                                   float *resident_weights, const TuneControl *tune_ctrl = nullptr,
                                   TuneLayerRecord *tune_ring = nullptr) {
    if (signal->timed_out) return;
    const int tid = threadIdx.x;
    if (!tid && tune_ctrl && tune_ctrl->sample_timings && rows <= kTuneMaxRows) {
        if (auto *rec = active_tune_record(tune_ctrl, tune_ring, layer))
            rec->gpu_start_ns = route_clock();
    }
    bool miss = false;
    for (int j = tid; j < rows * top; j += blockDim.x) {
        const int e = ids[j], slot = slots[e];
        if (resident_ids) resident_ids[j] = slot;
        if (resident_weights) resident_weights[j] = weights[j];
        miss |= slot < 0;
    }
    if (groups && tid < 32) {
        const int slot = tid < rows * top ? slots[ids[tid]] : -1;
#if __CUDA_ARCH__ >= 700
        const unsigned same = __match_any_sync(0xffffffffu, slot);
#else
        unsigned same = 0;
        for (int j = 0; j < 32; ++j)
            if (__shfl_sync(0xffffffffu, slot, j) == slot) same |= 1u << j;
#endif
        const bool leader = slot >= 0 && __ffs(same) - 1 == tid;
        const unsigned leaders = __ballot_sync(0xffffffffu, leader);
        if (!tid) groups->count = __popc(leaders);
        if (leader) {
            const int index = __popc(leaders & ((1u << tid) - 1));
            groups->slot[index] = slot;
            groups->voters[index] = same;
        }
    }
    const int pending = __syncthreads_count(miss);
    if (!tid) *needs_cpu = pending;
    if (!pending) {
        if (!tid) signal->all_resident += min(rows, signal->live_rows) * top;
        return;
    }
    for (int j = tid; j < rows * top; j += blockDim.x) {
        const int e = ids[j];
        host_ids[j] = dynamic && slots[e] >= 0 ? ~e : e;
        host_weights[j] = weights[j];
    }
    for (int j = tid; j < rows * width; j += blockDim.x) host_x[j] = x[j];
    if (!tid) {
        signal->layer = layer;
        signal->rows = rows;
    }
    __threadfence_system();
    __syncthreads();
    if (!tid) {
        const uint32_t next = signal->published + 1;
#if __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&signal->published), "r"(next) : "memory");
#else
        *reinterpret_cast<volatile uint32_t *>(&signal->published) = next;
#endif
    }
}

__global__ void wait_for_cpu(CpuSignal *signal, const int *needs_cpu) {
    if (!*needs_cpu) return;
    const uint32_t seq = signal->published;
    uint64_t start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    while (!signal->timed_out && system_read(&signal->completed) != seq) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start > 500000000ull) {
            signal->timed_out = 1;
            __threadfence_system();
            return;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(256);
#endif
    }
}
} // namespace qwenedge::native
