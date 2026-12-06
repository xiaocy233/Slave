#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace slave::native {
struct CpuSignal {
    alignas(64) uint32_t published;
    int layer, rows, timed_out;
    alignas(64) uint32_t completed;
    alignas(64) int live_rows, committed_rows;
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

// Match the CPU Q8_K block format, including the sign of the first maximum
// and its round-to-nearest-even integer conversion.
__device__ void export_q8_blocks(const float *x, block_q8_K *out, int groups) {
    const int lane = threadIdx.x % 32;
    for (int group = threadIdx.x / 32; group < groups; group += blockDim.x / 32) {
        const float *source = x + group * 256;
        float values[8], local = 0.f;
        int first = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            values[j] = source[32*j + lane];
            const float v = fabsf(values[j]);
            if (v > local) { local = v; first = 32*j + lane; }
        }
        float peak = local;
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        int index = local == peak ? first : 256;
        for (int d = 16; d; d >>= 1) index = min(index, __shfl_xor_sync(0xffffffffu, index, d));
        const float inv = peak == 0.f ? 0.f : __fdiv_rn(-127.f, source[index]);
        auto &block = out[group];
        if (!lane) block.d = peak == 0.f ? 0.f : __fdiv_rn(1.f, inv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float rounded = __fadd_rn(__fmul_rn(inv, values[j]), 12582912.f);
            int q = min(127, int(__float_as_uint(rounded) & 0x007fffffu) - 0x00400000);
            block.qs[32*j + lane] = int8_t(q);
            for (int d = 8; d; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
            if (!(lane % 16)) block.bsums[2*j + lane/16] = int16_t(q);
        }
    }
}

__global__ void publish_cpu_routes(CpuSignal *signal, int layer, int rows, int width, int top,
                                  const float *x, const int *ids, const float *weights, const int *slots,
                                  bool dynamic, float *host_x, int *host_ids, float *host_weights,
                                  int *resident_ids, int *needs_cpu, block_q8_K *host_q8, IqRouteGroups *groups,
                                  int direct_limit, int host_slot_base, float *resident_weights) {
    if (signal->timed_out) return;
    const int tid = threadIdx.x;
    __shared__ unsigned direct_jobs;
    if (direct_limit && tid < 32) {
        const int expert = tid < rows * top ? ids[tid] : -1;
        const bool cold = expert >= 0 && slots[expert] < 0;
        const unsigned cold_jobs = __ballot_sync(0xffffffffu, cold);
        unsigned move = 0;
        if (direct_limit > 0) {
            if (__popc(cold_jobs) <= direct_limit) move = cold_jobs;
        } else {
#if __CUDA_ARCH__ >= 700
            const unsigned same = __match_any_sync(0xffffffffu, expert);
#else
            unsigned same = 0;
            for (int k = 0; k < 32; ++k)
                if (__shfl_sync(0xffffffffu, expert, k) == expert) same |= 1u << k;
#endif
            const unsigned leaders = __ballot_sync(0xffffffffu, cold && __ffs(same) == tid + 1);
            const unsigned singletons = __ballot_sync(0xffffffffu, cold && __popc(same) == 1);
            const int overflow = __popc(leaders) + direct_limit;
            const int rank = __popc(singletons & ((1u << tid) - 1u));
            move = __ballot_sync(0xffffffffu, (singletons & (1u << tid)) && rank < overflow);
        }
        if (!tid) direct_jobs = move;
    }
    if (direct_limit) __syncthreads();
    const unsigned direct = direct_limit ? direct_jobs : 0;
    bool miss = false;
    for (int j = tid; j < rows * top; j += blockDim.x) {
        const int e = ids[j], slot = slots[e];
        const bool mapped = j < 32 && (direct & (1u << (j % 32)));
        if (resident_ids) resident_ids[j] = mapped ? host_slot_base + e : slot;
        if (resident_weights) resident_weights[j] = weights[j];
        miss |= !mapped && slot < 0;
    }
    if (groups && tid < 32) {
        int slot = tid < rows * top ? slots[ids[tid]] : -1;
        if (direct & (1u << tid)) slot = host_slot_base + ids[tid];
#if __CUDA_ARCH__ >= 700
        const unsigned same = __match_any_sync(0xffffffffu, slot);
#else
        unsigned same = 0;
        for (int j = 0; j < 32; ++j)
            if (__shfl_sync(0xffffffffu, slot, j) == slot) same |= 1u << j;
#endif
        const bool leader = slot >= 0 && __ffs(same)-1 == tid;
        const unsigned leaders = __ballot_sync(0xffffffffu, leader);
        if (!tid) groups->count = __popc(leaders);
        if (leader) {
            const int index = __popc(leaders & ((1u << tid)-1));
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
        const bool mapped = j < 32 && (direct & (1u << (j % 32)));
        host_ids[j] = dynamic && (slots[e] >= 0 || mapped) ? ~e : e;
        host_weights[j] = weights[j];
    }
    if (host_q8)
        export_q8_blocks(x, host_q8, rows * (width / 256));
    else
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

__global__ void wait_for_cpu(CpuSignal *signal, const int *needs_cpu,
                             int *adaptive, int max_jobs, uint64_t threshold) {
    const int jobs = *needs_cpu;
    if (!jobs) return;
    const uint32_t seq = signal->published;
    uint64_t start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    bool waited = false;
    while (!signal->timed_out && system_read(&signal->completed) != seq) {
        waited = true;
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
    if (adaptive) {
        uint64_t end;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
        const uint64_t elapsed = waited ? end-start : 0;
        const int cap = adaptive[0];
        if (jobs >= cap-1 && elapsed > threshold) adaptive[1] -= 2;
        else if (jobs >= cap && elapsed < threshold/3) ++adaptive[1];
        if (adaptive[1] <= -6) { adaptive[0] = max(max(1,max_jobs/2), cap-1); adaptive[1] = 0; }
        else if (adaptive[1] >= 4) { adaptive[0] = min(max_jobs,cap+1); adaptive[1]=0; }
    }
}
} // namespace slave::native
