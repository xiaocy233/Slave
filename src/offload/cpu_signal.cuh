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
                                   TuneLayerRecord *tune_ring = nullptr,
                                   const int *active_rows = nullptr) {
    if (signal->timed_out) return;
    const int tid = threadIdx.x;
    const int live = active_rows ? min(rows, max(1, *active_rows)) : rows;
    if (!tid && tune_ctrl && tune_ctrl->sample_timings && rows <= kTuneMaxRows) {
        if (auto *rec = active_tune_record(tune_ctrl, tune_ring, layer))
            rec->gpu_start_ns = route_clock();
    }
    bool miss = false;
    for (int j = tid; j < rows * top; j += blockDim.x) {
        if (j < live * top) {
            const int e = ids[j], slot = slots[e];
            if (resident_ids) resident_ids[j] = slot;
            if (resident_weights) resident_weights[j] = weights[j];
            miss |= slot < 0;
        } else {
            if (resident_ids) resident_ids[j] = -1;
        }
    }
    if (groups && tid < 32) {
        const int slot = tid < live * top ? slots[ids[tid]] : -1;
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
    if (!tid) {
        *needs_cpu = pending;
        if (active_rows) signal->live_rows = live;
    }
    if (!pending) {
        if (!tid) signal->all_resident += min(live, signal->live_rows) * top;
        return;
    }
    for (int j = tid; j < live * top; j += blockDim.x) {
        const int e = ids[j];
        host_ids[j] = dynamic && slots[e] >= 0 ? ~e : e;
        host_weights[j] = weights[j];
    }
    const int total_f = live * width;
    if ((total_f & 3) == 0 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(host_x)) & 15u) == 0u) {
        const auto *x4 = reinterpret_cast<const float4 *>(x);
        auto *hx4 = reinterpret_cast<float4 *>(host_x);
        const int total_f4 = total_f >> 2;
        for (int j = tid; j < total_f4; j += blockDim.x) hx4[j] = x4[j];
    } else {
        for (int j = tid; j < total_f; j += blockDim.x) host_x[j] = x[j];
    }
    if (!tid) {
        signal->layer = layer;
        signal->rows = live;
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

static constexpr int kL2PrefetchMaxRanges = 16;
struct L2PrefetchList {
    const void *ptr[kL2PrefetchMaxRanges];
    uint64_t bytes[kL2PrefetchMaxRanges];
    int count = 0;
};

__device__ __forceinline__ uint32_t gpu_ld_acquire_u32(const uint32_t *p) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t *>(p);
#endif
}

__device__ __forceinline__ void gpu_st_release_u32(uint32_t *p, uint32_t v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile uint32_t *>(p) = v;
#endif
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

__global__ void __launch_bounds__(32)
wait_for_cpu_prefetch(CpuSignal *signal, const int *needs_cpu, uint32_t *gpu_wait_done, L2PrefetchList pf) {
    if (!*needs_cpu) return;
    const uint32_t seq = signal->published;
    if (blockIdx.x == 0) {
        if (threadIdx.x != 0) return;
        uint64_t start;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        while (!signal->timed_out && system_read(&signal->completed) != seq) {
            uint64_t now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start > 500000000ull) {
                signal->timed_out = 1;
                __threadfence_system();
                gpu_st_release_u32(gpu_wait_done, seq);
                return;
            }
#if __CUDA_ARCH__ >= 700
            __nanosleep(256);
#endif
        }
        gpu_st_release_u32(gpu_wait_done, seq);
        return;
    }
#if __CUDA_ARCH__ >= 900
    if (threadIdx.x != 0 || pf.count <= 0) return;
    uint64_t total_b = 0;
    for (int r = 0; r < pf.count; ++r) total_b += pf.bytes[r];
    if (!total_b) return;
    constexpr uint64_t kStep = 131072ull; // 128 KiB per block per step
    const uint64_t pf_blocks = uint64_t(gridDim.x - 1);
    const uint64_t bid = uint64_t(blockIdx.x - 1);
    uint32_t acc = 0;
    for (uint64_t o0 = bid * kStep; o0 < total_b; o0 += pf_blocks * kStep) {
        if (gpu_ld_acquire_u32(gpu_wait_done) == seq) break;
        const uint64_t o1 = (o0 + kStep) < total_b ? (o0 + kStep) : total_b;
        const char *last = nullptr;
        for (uint64_t o = o0; o < o1;) {
            int r = 0;
            uint64_t ro = o;
            while (r < pf.count - 1 && ro >= pf.bytes[r]) { ro -= pf.bytes[r]; ++r; }
            const uint64_t rem = (o1 - o) < (pf.bytes[r] - ro) ? (o1 - o) : (pf.bytes[r] - ro);
            const uint64_t take = rem < uint64_t(32768) ? rem : uint64_t(32768);
            const char *src = static_cast<const char *>(pf.ptr[r]) + ro;
            const uint64_t aligned = take & ~uint64_t(15);
            if (aligned >= 16) {
                const unsigned nbytes = static_cast<unsigned>(aligned);
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(nbytes) : "memory");
                last = src + aligned - 16;
            }
            o += take;
        }
        if (last) {
            const uint4 w = __ldcg(reinterpret_cast<const uint4 *>(last));
            acc ^= w.x ^ w.y ^ w.z ^ w.w;
        }
    }
    if (acc == 0x9e3779b9u) *gpu_wait_done = seq;
#else
    (void)gpu_wait_done;
    (void)pf;
#endif
}
} // namespace qwenedge::native
