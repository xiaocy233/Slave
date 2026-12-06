#include "experts.hpp"
#include "expert_cache.cuh"
#include "registered_weights.hpp"
#include "backend/cuda/moe/iq_moe.h"
#include "backend/cpu/packed_experts.hpp"
#include "backend/cuda/dispatch.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "ggml-cpu.h"
#include "vecdotq.cuh"
#include "cpu_signal.cuh"
#include <algorithm>
#include <atomic>
#include <bit>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <map>

namespace slave::native {
namespace {
void require_cuda(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("Expert CUDA backend: ") + cudaGetErrorString(rc));
}
template <class T, bool Host = false> struct Storage {
    T *ptr = nullptr;
    T *alias = nullptr;
    bool owned = true;
    Storage() = default;
    Storage(const Storage &) = delete;
    void borrow(T *address) {
        ptr = address;
        owned = false;
    }
    void allocate(size_t n) {
        if (!n)
            return;
        if constexpr (Host) {
            require_cuda(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocMapped));
            require_cuda(cudaHostGetDevicePointer(&alias, ptr, 0));
        } else
            require_cuda(cudaMalloc(&ptr, n * sizeof(T)));
    }
    void replace(size_t n) {
        Storage next;
        next.allocate(n);
        std::swap(ptr, next.ptr);
        std::swap(alias, next.alias);
        std::swap(owned, next.owned);
    }
    ~Storage() {
        if (ptr && owned) {
            if constexpr (Host)
                cudaFreeHost(ptr);
            else
                cudaFree(ptr);
        }
    }
};
__global__ void export_routes(const float *x, const int *ids, const float *weights, float *host_x,
                              int *host_ids, float *host_weights, int elements, int count,
                              const int *slots, bool dynamic, int *resident_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        host_x[i] = x[i];
    if (i < count) {
        const int e = ids[i];
        const int slot = slots ? slots[e] : -1;
        if (resident_ids) resident_ids[i] = slot;
        host_ids[i] = dynamic && slot >= 0 ? ~e : e;
        host_weights[i] = weights[i];
    }
}
__global__ void pack_rows(const float *x, block_q8_1 *packed, int width, const int *ids,
                          const int *slots) {
    const int row = blockIdx.y;
    if (ids && (slots ? slots[ids[row]] : ids[row]) < 0)
        return;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width)
        return; // width is a multiple of 256
    float value = x[size_t(row) * width + col];
    float m = fabsf(value), sum = value;
    for (int step = 16; step; step /= 2) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, step));
        sum += __shfl_xor_sync(0xffffffff, sum, step);
    }
    auto &b = packed[(size_t(row) * width + col) / 32];
    float scale = m / 127.f;
    b.qs[col % 32] = m == 0 ? 0 : int8_t(roundf(value / scale));
    if (col % 32 == 0)
        b.ds = make_half2(scale, sum);
}
struct MatrixView {
    const char *bytes;
    ggml_type type;
    int cols, rows;
    size_t row_bytes, expert_bytes;
};
template <int QI, int VDR, auto Dot, int K = 256>
__device__ float dot(const char *row, const block_q8_1 *x, int cols) {
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int b = lane / (QI / VDR); b < cols / K; b += 32 / (QI / VDR))
        sum += Dot(row, x + (K / 32) * b, b, VDR * (lane % (QI / VDR)));
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    return sum;
}
__device__ float row_dot(MatrixView m, int expert, int row, const block_q8_1 *x) {
    const char *w = m.bytes + expert * m.expert_bytes + row * m.row_bytes;
    switch (m.type) {
    case GGML_TYPE_IQ2_S:
        return dot<QI2_S, 2, vec_dot_iq2_s_q8_1>(w, x, m.cols);
    case GGML_TYPE_IQ3_XXS:
        return dot<QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q2_K:
        return dot<QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(w, x, m.cols);
    case GGML_TYPE_IQ3_S:
        return dot<QI3_S, 2, vec_dot_iq3_s_q8_1>(w, x, m.cols);
    case GGML_TYPE_IQ4_XS:
        return dot<QI4_XS, 4, vec_dot_iq4_xs_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q4_K:
        return dot<QI4_K, 2, vec_dot_q4_K_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q5_K:
        return dot<QI5_K, 2, vec_dot_q5_K_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q5_1:
        return dot<QI5_1, 2, vec_dot_q5_1_q8_1, 32>(w, x, m.cols);
    case GGML_TYPE_Q8_0:
        return dot<QI8_0, 2, vec_dot_q8_0_q8_1, 32>(w, x, m.cols);
    case GGML_TYPE_Q6_K:
        return dot<QI6_K, 1, vec_dot_q6_K_q8_1>(w, x, m.cols);
    default:
        return 0;
    }
}
__global__ void gpu_gate_up(MatrixView gate, MatrixView up, const block_q8_1 *input, const int *ids,
                            int top, const int *slots, float *mid) {
    const int job = blockIdx.y, expert = slots[ids[job]], row = blockIdx.x * 4 + threadIdx.x / 32;
    if (expert < 0 || row >= gate.rows)
        return;
    const auto *x = input + size_t(job / top) * gate.cols / 32;
    float g = row_dot(gate, expert, row, x), u = row_dot(up, expert, row, x);
    if (threadIdx.x % 32 == 0)
        mid[size_t(job) * gate.rows + row] = g / (1.f + expf(-g)) * u;
}
__global__ void gpu_down(MatrixView m, const block_q8_1 *input, const int *ids, const float *weights,
                         const int *slots, float *result) {
    const int job = blockIdx.y, expert = slots[ids[job]], row = blockIdx.x * 4 + threadIdx.x / 32;
    if (expert < 0 || row >= m.rows)
        return;
    float v = row_dot(m, expert, row, input + size_t(job) * m.cols / 32);
    if (threadIdx.x % 32 == 0)
        result[size_t(job) * m.rows + row] = weights[job] * v;
}
__global__ void reduce_resident(const float *part, const int *ids, const int *slots, int top, int width,
                                float *y) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (col >= width)
        return;
    float sum = 0;
    for (int j = token * top; j < (token + 1) * top; ++j)
        if (slots[ids[j]] >= 0)
            sum += part[size_t(j) * width + col];
    y[size_t(token) * width + col] = sum;
}
__global__ void down_q4_k_eight(MatrixView m, const block_q8_1 *input, const int *resident_slots,
                                const float *weights, float *output) {
    constexpr int tile = 8;
    const int lane = threadIdx.x % 32, e = threadIdx.x / 32;
    const int token = blockIdx.y, job = token * 8 + e, slot = resident_slots[job];
    const int first = blockIdx.x * tile;
    const int b = lane / 16, iqs = 2 * (lane % 16);
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q8_sub = (iqs / 2) % 4;
    const int q4_off = 16 * bq8_offset + 4 * q8_sub;
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    int u[2 * QR4_K]{};
    float d8[QR4_K]{}, w_job = 0.f;
    if (slot >= 0) {
        w_job = weights[job];
        const auto *x = input + size_t(job) * (m.cols / 32) + b * 8 + bq8_offset;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            d8[i] = __low2float(x[i].ds);
            const int *q8 = reinterpret_cast<const int *>(x[i].qs) + q8_sub;
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
    }
    __shared__ float partial[8][tile];
#pragma unroll
    for (int r = 0; r < tile; ++r) {
        float sum = 0.f;
        if (slot >= 0) {
            const auto *bq4 = reinterpret_cast<const block_q4_K *>(
                m.bytes + size_t(slot) * m.expert_bytes + size_t(first + r) * m.row_bytes) + b;
            const int *q4 = reinterpret_cast<const int *>(bq4->qs + q4_off);
            int v[2] = {q4[0], q4[4]};
            const uint16_t *scales = reinterpret_cast<const uint16_t *>(bq4->scales);
            const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
            uint16_t aux[2];
            aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t *sc = reinterpret_cast<const uint8_t *>(aux);
            sum = vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, sc + 2, bq4->dm, d8);
        }
#pragma unroll
        for (int d = 16; d; d /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) partial[e][r] = __fmul_rn(w_job, sum);
    }
    __syncthreads();
    if (threadIdx.x < tile) {
        const int r = threadIdx.x;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = __fadd_rn(sum, partial[k][r]);
        output[size_t(token) * m.rows + first + r] = sum;
    }
}
template<int QI, int VDR, auto Dot>
__global__ void down_eight(MatrixView m, const block_q8_1 *input, const int *resident_slots,
                           const float *weights, float *output) {
    constexpr int tile = 4;
    const int lane = threadIdx.x % 32, e = threadIdx.x / 32;
    const int token = blockIdx.y, job = token * 8 + e, slot = resident_slots[job];
    const int first = blockIdx.x * tile;
    __shared__ float partial[8][tile];
    for (int r = 0; r < tile; ++r) {
        float weighted = 0.f;
        if (slot >= 0) {
            const char *row = m.bytes + size_t(slot) * m.expert_bytes + (first + r) * m.row_bytes;
            const auto *x = input + size_t(job) * m.cols / 32;
            weighted = __fmul_rn(weights[job], dot<QI, VDR, Dot>(row, x, m.cols));
        }
        if (!lane) partial[e][r] = weighted;
    }
    __syncthreads();
    if (threadIdx.x < tile) {
        const int r = threadIdx.x;
        float sum = 0.f;
        for (int j = 0; j < 8; ++j) sum = __fadd_rn(sum, partial[j][r]);
        output[size_t(token) * m.rows + first + r] = sum;
    }
}
__global__ void join_results(const float *resident, const float *cpu, const float *shared, float *dst,
                             int count, const int *needs_cpu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = ((resident ? resident[i] : 0.f) + ((!needs_cpu || *needs_cpu) ? cpu[i] : 0.f)) + shared[i];
}
__global__ void join_cpu(const float *parts, const float *shared, float *dst, const int *live, int top,
                         int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (col >= width)
        return;
    float sum = 0.f;
    if (token < *live)
        for (int k = 0; k < top; ++k)
            sum += parts[(size_t(token) * top + k) * width + col];
    dst[size_t(token) * width + col] = sum + shared[size_t(token) * width + col];
}
__global__ void join_mapped_parts(const float *resident, const float *parts, const float *shared,
                                  const int *slots, const int *needs_cpu, const CpuSignal *signal,
                                  int width, int top, float *out, const float *gate, int gate_stride,
                                  RouteLatency *latency, const RouteTrial *trial) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width) return;
    if (latency && row == 0 && col == 0) learn_route_latency(latency, trial);
    float sum = 0.f;
    if (*needs_cpu && row < signal->live_rows) {
        for (int k = 0; k < top; ++k) {
            const int job = row * top + k;
            if (slots[job] < 0) sum += parts[size_t(job) * width + col];
        }
    }
    const auto index = size_t(row) * width + col;
    float shared_value = shared[index];
    if (gate) shared_value = __fmul_rn(shared_value, 1.f / (1.f + expf(-gate[row * gate_stride])));
    out[index] = (resident[index] + sum) + shared_value;
}
struct Matrix {
    Tensor *t = nullptr;
    std::unique_ptr<PackedExperts> packed;
    Storage<char> gpu;
    Storage<char, true> host_bank;
    const char *mapped_alias = nullptr;
    const ggml_type_traits_cpu *traits = nullptr;
    ggml_from_float_t quantize = nullptr;
    void init(Tensor *tensor, int cap) {
        t = tensor;
        traits = ggml_get_type_traits_cpu(t->type);
        quantize = expert_quantizer(traits->vec_dot_type);
        if (!traits->vec_dot || !ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float ||
            !ggml_backend_buffer_is_host(t->buffer))
            throw std::runtime_error("Unsupported CPU expert representation");
        if (cap) {
            if (t->type != GGML_TYPE_IQ2_S && t->type != GGML_TYPE_IQ3_S &&
                t->type != GGML_TYPE_IQ4_XS && t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q6_K &&
                t->type != GGML_TYPE_Q5_K && t->type != GGML_TYPE_Q5_1 && t->type != GGML_TYPE_Q8_0 &&
                t->type != GGML_TYPE_IQ3_XXS && t->type != GGML_TYPE_Q2_K)
                throw std::runtime_error("Unsupported CUDA resident expert type: " + std::string(ggml_type_name(t->type)));
            const size_t bytes = cap * t->nb[2];
            gpu.allocate(bytes);
            const auto status = cudaMemcpy(gpu.ptr, t->data, bytes, cudaMemcpyHostToDevice);
            if (status == cudaErrorInvalidValue) {
                // A tensor adjacent to a registered GGUF span can straddle pinned
                // and pageable OS pages. CUDA requires one registration per copy.
                cudaGetLastError();
                const size_t chunk = std::min(bytes, size_t(4) << 20);
                Storage<char, true> staging;
                staging.allocate(chunk);
                for (size_t pos = 0; pos < bytes; pos += chunk) {
                    const size_t count = std::min(chunk, bytes - pos);
                    std::memcpy(staging.ptr, static_cast<const char *>(t->data) + pos, count);
                    require_cuda(cudaMemcpy(gpu.ptr + pos, staging.ptr, count, cudaMemcpyHostToDevice));
                }
            } else {
                require_cuda(status);
            }
        }
    }
    MatrixView view() const {
        return {gpu.ptr, t->type, int(t->ne[0]), int(t->ne[1]), t->nb[1], t->nb[2]};
    }
    void pin(const RegisteredWeights &registered) {
        if (t->nb[2] % sizeof(uint4))
            throw std::runtime_error("CUDA cache requires 16-byte aligned expert strides");
        const auto bytes = ggml_nbytes(t);
        mapped_alias = registered.alias(t->data, bytes);
        if (mapped_alias) return;
        host_bank.allocate(bytes);
        std::memcpy(host_bank.ptr, t->data, bytes);
    }
    CacheMatrix bank() const {
        return {reinterpret_cast<const uint4 *>(mapped_alias ? mapped_alias : host_bank.alias),
                reinterpret_cast<uint4 *>(gpu.ptr), t->nb[2] / sizeof(uint4)};
    }
    const char *host_expert(int expert) const {
        auto *base = host_bank.ptr ? host_bank.ptr : static_cast<const char *>(t->data);
        return base + size_t(expert) * t->nb[2];
    }
    float row(int expert, int r, const void *x) const {
        float result;
        const char *base = host_bank.ptr ? host_bank.ptr : static_cast<const char *>(t->data);
        const char *w = base + expert * t->nb[2] + r * t->nb[1];
        traits->vec_dot(int(t->ne[0]), &result, 0, w, 0, x, 0, 1);
        return result;
    }
    void multiply(int e, int count, const void *const *x, float *const *y, int begin, int end) const {
        if (packed)
            return packed->multiply(e, count, x, y, begin, end);
        for (int r = begin; r < end; ++r)
            for (int j = 0; j < count; ++j)
                y[j][r] = row(e, r, x[j]);
    }
};
struct Layer {
    Matrix gate, up, down;
    RawExpertOps raw;
    std::vector<int> contents, lookup;
    Storage<int> map;
    Storage<int> policy;
    Storage<RouteTrial> trial;
    Storage<ExpertTransfer> copies;
    CacheState cache{};
    cudaEvent_t ready = nullptr;
    ~Layer() { if (ready) cudaEventDestroy(ready); }
    bool dynamic() const { return policy.ptr != nullptr; }
};

class Split;
struct Work {
    Split *owner;
    Layer *layer;
    int rows, index;
    enum Phase { Both, Gate, GateRows, Down } phase = Both;
    int tiles = 1;
};
enum PrefetchDependency { JoinAtConsumer = 1, WaitForProducer = 2 };
struct CpuBranch {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    void init() {
        require_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        require_cuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        require_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    ~CpuBranch() {
        if (done) cudaEventDestroy(done);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
};
struct Split final : Experts {
    const int top, resident, width, inner, total;
    const bool mixed_iq_cache;
    const int prefetch_budget, cpu_cap, cpu_threads;
    int demand_blocks, prefetch_blocks;
    int partial_rows = 128, workspace_rows = 0;
    int pipeline_min_groups = 0, pipeline_gate_tiles = 2;
    bool early_demand = false;
    bool async_gate = false;
    bool fuse_gate_q8 = false, router_four = false;
    CpuPool pool;
    CpuBranch branch, transfer, demand, resident_branch;
    RegisteredWeights registered;
    std::vector<std::unique_ptr<Layer>> layers;
    std::map<std::pair<ggml_type, ggml_type>, Storage<RouteLatency>> latency_by_type;
    std::map<std::pair<int, int>, Work> work;
    Storage<float, true> input, weights, host_sum;
    Storage<float, true> mapped_parts;
    Storage<int, true> live_result;
    Storage<int, true> ids;
    Storage<float> device_sum, mid, partial;
    Storage<block_q8_1> gpu_x, gpu_mid;
    Storage<char> iq_scratch;
    Storage<int> resident_ids;
    Storage<float> resident_weights;
    Storage<CpuSignal, true> signal;
    Storage<int> needs_cpu;
    Storage<IqRouteGroups> route_groups;
    std::thread dispatcher;
    mutable std::mutex dispatch_mutex;
    mutable std::condition_variable dispatch_cv;
    mutable std::atomic<bool> active{false};
    bool stopping = false;
    std::vector<float> cpu_mid, cpu_gate, cpu_partial;
    std::vector<uint8_t> cpu_x, cpu_qmid;
    std::vector<int> jobs;
    struct Batch {
        int jobs[4];
        int count;
    };
    std::vector<Batch> batches;
    std::vector<int> pending;
    size_t x_stride = 0, mid_stride = 0;
    std::atomic<bool> failed{false};
    std::atomic<int> live{INT_MAX};
    uint64_t cpu_jobs = 0, gpu_jobs = 0, captures = 0;

    Split(const Weights &m, int n_layers, int k, int cap, int threads, int rows,
          int pin_layers, int prefetch, int cpu_max)
        : top(k), resident(cap), width(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[0])),
          inner(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[1])),
          total(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[2])),
          mixed_iq_cache(m.architecture.graph == BlockGraph::HyperConnection),
          prefetch_budget(prefetch), cpu_cap(cpu_max), cpu_threads(threads),
          pool(threads, m.architecture.graph == BlockGraph::HyperConnection && threads >= 4 && pin_layers >= 0 ? 2048 : 0) {
        if (width % 32 || inner % 32 || cap < 0 || cap > total)
            throw std::runtime_error("Invalid expert plan");
        require_cuda(cudaSetDevice(0));
        int sm_count, major;
        require_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        require_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
        const bool laptop_profile = major == 12 && sm_count == 26 &&
            m.architecture.graph == BlockGraph::Hybrid && pin_layers >= 0 && width == 2048 && top == 8;
        const bool q4_laptop = major >= 8 && mixed_iq_cache && pin_layers >= 0;
        early_demand = q4_laptop;
        if (q4_laptop && threads >= 4) {
            pipeline_min_groups = 1;
            pipeline_gate_tiles = 8;
        }
        const bool mapped_cpu_parts = laptop_profile || q4_laptop;
        async_gate = laptop_profile || q4_laptop;
        fuse_gate_q8 = laptop_profile;
        router_four = laptop_profile;
        const int copy_blocks = std::max(2, sm_count / 4);
        demand_blocks = (laptop_profile || q4_laptop) ? 12 : copy_blocks;
        prefetch_blocks = (laptop_profile || q4_laptop) ? 4 : copy_blocks;
        branch.init();
        if (pin_layers >= 0 && cap && (laptop_profile || q4_laptop)) {
            resident_branch.init();
            resident_weights.allocate(size_t(std::min(rows, 16)) * top);
        }
        if (pin_layers >= 0 && (!cap || total > 1024 || pin_layers > n_layers))
            throw std::runtime_error("Invalid CUDA dynamic expert cache geometry");
        if (pin_layers >= 0 && prefetch) {
            transfer.init();
            if (early_demand || mixed_iq_cache) demand.init();
        }
        auto pack_budget = expert_pack_budget();
        if (pin_layers >= 0) {
            size_t pinned = 0;
            std::vector<std::pair<const void *, size_t>> tensors;
            const auto &names = *m.architecture.routed;
            if (cap < total)
                for (int i = pin_layers; i < n_layers; ++i)
                    for (auto name : {names.gate, names.up, names.down}) {
                        const auto *t = m.get(m.layer_name(i, name));
                        const auto bytes = ggml_nbytes(t);
                        pinned += bytes;
                        tensors.emplace_back(t->data, bytes);
                    }
            pack_budget = pack_budget > pinned ? pack_budget - pinned : 0;
            if (mixed_iq_cache) registered.pin(tensors);
        }
        for (int i = 0; i < n_layers; ++i) {
            auto l = std::make_unique<Layer>();
            const int slots = i < pin_layers ? total : cap;
            const bool dynamic = pin_layers >= 0 && slots < total;
            const auto &names = *m.architecture.routed;
            auto bind = [&](Matrix &matrix, const char *name, int in, int out) {
                auto *t = m.get(m.layer_name(i, name));
                if (t->ne[0] != in || t->ne[1] != out || t->ne[2] != total)
                    throw std::runtime_error("Inconsistent expert dimensions");
                matrix.init(t, slots);
                if (dynamic) matrix.pin(registered);
                if (slots < total)
                    matrix.packed = pack_experts(*t, pool, pack_budget);
                if ((matrix.packed || dynamic) && !matrix.mapped_alias)
                    discard_mapped_pages(*t);
            };
            bind(l->gate, names.gate, width, inner);
            bind(l->up, names.up, width, inner);
            bind(l->down, names.down, inner, width);
            if (dynamic)
                l->raw = raw_expert_ops(l->gate.t->type, l->up.t->type, l->down.t->type, width, inner);
            l->lookup.assign(total, -1);
            for (int j = 0; j < slots; ++j) {
                l->contents.push_back(j);
                l->lookup[j] = j;
            }
            if (cap) {
                l->map.allocate(total);
                require_cuda(cudaMemcpy(l->map.ptr, l->lookup.data(), total * sizeof(int),
                                        cudaMemcpyHostToDevice));
            }
            if (dynamic) {
                if (prefetch)
                    require_cuda(cudaEventCreateWithFlags(&l->ready, cudaEventDisableTiming));
                l->policy.allocate(3 * total + 2);
                require_cuda(cudaMemset(l->policy.ptr, 0, (3 * total + 2) * sizeof(int)));
                l->copies.allocate(slots);
                l->cache = {l->map.ptr, l->policy.ptr, l->policy.ptr + total, l->policy.ptr + 2 * total,
                            l->policy.ptr + 3 * total, l->policy.ptr + 3 * total + 1, l->copies.ptr};
                if (mixed_iq_cache && mapped_cpu_parts && cpu_cap) {
                    auto &history = latency_by_type[{l->gate.t->type, l->down.t->type}];
                    if (!history.ptr) {
                        history.allocate(1);
                        require_cuda(cudaMemset(history.ptr, 0, sizeof(RouteLatency)));
                    }
                    l->trial.allocate(1);
                    l->cache.latency = history.ptr;
                    l->cache.trial = l->trial.ptr;
                }
            }
            if (l->gate.traits->vec_dot_type != l->up.traits->vec_dot_type)
                throw std::runtime_error("Incompatible expert gate/up activations");
            x_stride = std::max(x_stride, ggml_row_size(l->gate.traits->vec_dot_type, width));
            mid_stride = std::max(mid_stride, ggml_row_size(l->down.traits->vec_dot_type, inner));
            layers.push_back(std::move(l));
        }
        reserve_rows(rows);
        pending.resize(total);
        if (pin_layers >= 0) {
            signal.allocate(1);
            *signal.ptr = {};
            signal.ptr->live_rows = INT_MAX;
            needs_cpu.allocate(1);
            if (mapped_cpu_parts && resident && resident_ids.ptr)
                mapped_parts.allocate(size_t(std::min(rows, 16)) * top * width);
            if (mixed_iq_cache && IqExpertKernel::supports_weights(width, inner, top))
                route_groups.allocate(1);
            dispatcher = std::thread([this] { dispatch(); });
        }
    }
    void reserve_rows(int rows, bool trim = false) override {
        if (rows == workspace_rows || (!trim && rows < workspace_rows)) return;
        size_t max_jobs = size_t(rows) * top;
        input.replace(size_t(rows) * width);
        ids.replace(max_jobs);
        weights.replace(max_jobs);
        if (resident) {
            host_sum.replace(size_t(rows) * width);
            device_sum.replace(size_t(rows) * width);
        } else {
            mapped_parts.replace(max_jobs * width);
            if (!live_result.ptr) live_result.allocate(1);
        }
        if (resident) {
            gpu_x.replace(size_t(rows) * width / 32);
            if (IqExpertKernel::supports_weights(width, inner, top)) {
                iq_scratch.replace(iq_expert_scratch_bytes(std::min(rows, IqExpertKernel::max_rows)));
                resident_ids.replace(max_jobs);
            }
            mid.replace(max_jobs * inner);
            gpu_mid.replace(max_jobs * inner / 32);
            partial_rows = std::min(rows, 128);
            partial.replace(size_t(partial_rows) * top * width);
        }
        cpu_mid.resize(max_jobs * inner);
        cpu_gate.resize(max_jobs * inner);
        if (resident)
            cpu_partial.resize(max_jobs * width);
        cpu_x.resize(rows * x_stride);
        cpu_qmid.resize(max_jobs * mid_stride);
        jobs.reserve(max_jobs);
        batches.reserve(max_jobs);
        workspace_rows = rows;
    }
    ~Split() override {
        if (!dispatcher.joinable()) return;
        {
            std::lock_guard lock(dispatch_mutex);
            stopping = true;
            active.store(false);
        }
        dispatch_cv.notify_one();
        dispatcher.join();
    }
    void prepare() override {
        if (signal.ptr) {
            { std::lock_guard lock(dispatch_mutex); active.store(true); }
            dispatch_cv.notify_one();
        }
    }
    void dispatch() {
        auto &box = *signal.ptr;
        std::atomic_ref<uint32_t> published(box.published), completed(box.completed);
        uint32_t previous = 0;
        std::unique_lock lock(dispatch_mutex);
        for (;;) {
            dispatch_cv.wait(lock, [this] { return active.load() || stopping; });
            if (stopping) return;
            lock.unlock();
            unsigned spins = 0;
            while (active.load(std::memory_order_relaxed)) {
                const auto seq = published.load(std::memory_order_acquire);
                if (seq != previous) {
                    Work task{this, layers[box.layer].get(), box.rows, box.layer};
                    work_cpu(&task);
                    completed.store(seq, std::memory_order_release);
                    previous = seq;
                } else if (++spins % 1024 == 0) {
                    std::this_thread::yield();
                }
            }
            lock.lock();
        }
    }
    bool exports_parts(const Work &w) const {
        return resident && mapped_parts.ptr && w.rows <= 16 && w.layer->dynamic();
    }
    char *quantized_mid(int job) {
        return reinterpret_cast<char *>(cpu_qmid.data()) + size_t(job) * mid_stride;
    }
    static void one(void *context, size_t index) {
        auto &w = *static_cast<Work *>(context);
        auto &self = *w.owner;
        auto &l = *w.layer;
        const auto &batch = self.batches[index / w.tiles];
        const int tile = int(index % w.tiles);
        const int n = batch.count, expert = self.ids.ptr[batch.jobs[0]];
        const void *x[4], *quantized[4];
        float *gate[4], *mid[4], *out[4];
        for (int t = 0; t < n; ++t) {
            const int j = batch.jobs[t];
            x[t] = static_cast<const void *>(self.cpu_x.data() + (j / self.top) * self.x_stride);
            gate[t] = self.cpu_gate.data() + size_t(j) * self.inner;
            mid[t] = self.cpu_mid.data() + size_t(j) * self.inner;
            out[t] = (self.resident && !self.exports_parts(w) ? self.cpu_partial.data() : self.mapped_parts.ptr)
                     + size_t(j) * self.width;
        }
        if (w.phase != Work::Down) {
            const auto qtype = l.down.traits->vec_dot_type;
            const int block = w.phase == Work::GateRows ? 8 : int(ggml_blck_size(qtype));
            const int blocks = self.inner / block;
            const int begin = (blocks * tile / w.tiles) * block;
            const int end = (blocks * (tile + 1) / w.tiles) * block;
            bool fused = l.gate.t->type == l.up.t->type && l.gate.packed && l.up.packed &&
                         l.gate.packed->gate_up(*l.up.packed, expert, n, x, mid, begin, end);
            if (!fused && l.raw.gate) {
                int t = 0;
                for (; l.raw.pair && t + 1 < n; t += 2)
                    l.raw.pair(l.gate.host_expert(expert), l.up.host_expert(expert), x + t, mid + t, begin, end);
                for (; t < n; ++t)
                    l.raw.gate(l.gate.host_expert(expert), l.up.host_expert(expert), x[t], mid[t], begin, end);
                fused = true;
            }
            if (!fused) {
                l.gate.multiply(expert, n, x, gate, begin, end);
                l.up.multiply(expert, n, x, mid, begin, end);
            }
            for (int t = 0; t < n; ++t) {
                if (!fused)
                    for (int r = begin; r < end; ++r)
                        mid[t][r] *= gate[t][r] / (1.f + std::exp(-gate[t][r]));
                if (w.phase != Work::GateRows) {
                    auto *q = self.quantized_mid(batch.jobs[t]);
                    l.down.quantize(mid[t] + begin, q + ggml_row_size(qtype, begin), end - begin);
                }
            }
        }
        if (w.phase == Work::Gate || w.phase == Work::GateRows) return;
        const int begin = self.width * tile / w.tiles, end = self.width * (tile + 1) / w.tiles;
        for (int t = 0; t < n; ++t)
            quantized[t] = self.quantized_mid(batch.jobs[t]);
        if (!l.down.packed && l.raw.down) {
            for (int t = 0; t < n; ++t)
                l.raw.down(l.down.host_expert(expert), quantized[t], out[t], begin, end);
        } else {
            l.down.multiply(expert, n, quantized, out, begin, end);
        }
        for (int t = 0; t < n; ++t) {
            float weight = self.weights.ptr[batch.jobs[t]];
            for (int r = begin; r < end; ++r)
                out[t][r] *= weight;
        }
    }
    struct CpuPipeline {
        Work gate, down;
        int groups;
        struct alignas(64) Counters {
            std::atomic<int> done{0}, next_down{0};
            std::atomic<int> gate_parts[2]{};
        };
        Counters group[32];
        std::atomic<int> next_gate{0}, unfinished;
        std::atomic<uint32_t> ready{0};
        std::atomic<bool> failed{false};

        CpuPipeline(Work source, int count, int gate_tiles, int down_tiles)
            : gate(source), down(source), groups(count), unfinished(count) {
            gate.phase = gate_tiles > 2 ? Work::GateRows : Work::Gate;
            gate.tiles = gate_tiles;
            down.phase = Work::Down;
            down.tiles = down_tiles;
        }
    };
    // Publish a group's intermediate activations as soon as its two gate
    // tiles are quantized. The same worker team can start down projections
    // while other experts are still computing gate/up.
    static void run_pipeline_worker(void *context, size_t) {
        auto &p = *static_cast<CpuPipeline *>(context);
        const int gates = p.groups * p.gate.tiles;
        try {
            while (!p.failed.load(std::memory_order_relaxed)) {
                const auto mask = p.ready.load(std::memory_order_acquire);
                if (mask) {
                    const int g = std::countr_zero(mask);
                    const int tile = p.group[g].next_down.fetch_add(1, std::memory_order_relaxed);
                    if (tile + 1 >= p.down.tiles)
                        p.ready.fetch_and(~(uint32_t(1) << g), std::memory_order_acq_rel);
                    if (tile < p.down.tiles) one(&p.down, g * p.down.tiles + tile);
                    continue;
                }
                if (p.next_gate.load(std::memory_order_relaxed) < gates) {
                    const int tile = p.next_gate.fetch_add(1, std::memory_order_relaxed);
                    if (tile >= gates) continue;
                    one(&p.gate, tile);
                    const int g = tile / p.gate.tiles;
                    if (p.gate.phase == Work::GateRows) {
                        const int per_block = p.gate.tiles / 2;
                        const int part = (tile % p.gate.tiles) / per_block;
                        if (p.group[g].gate_parts[part].fetch_add(1, std::memory_order_acq_rel) + 1 != per_block)
                            continue;
                        auto &owner = *p.gate.owner;
                        const auto &batch = owner.batches[g];
                        const auto &down = p.gate.layer->down;
                        for (int j = 0; j < batch.count; ++j) {
                            const int index = batch.jobs[j];
                            down.quantize(owner.cpu_mid.data() + size_t(index) * owner.inner + part * 256,
                                          owner.quantized_mid(index) + ggml_row_size(down.traits->vec_dot_type, part * 256), 256);
                        }
                    }
                    if (p.group[g].done.fetch_add(1, std::memory_order_acq_rel) + 1 == 2) {
                        p.ready.fetch_or(uint32_t(1) << g, std::memory_order_release);
                        p.unfinished.fetch_sub(1, std::memory_order_release);
                    }
                } else if (!p.unfinished.load(std::memory_order_acquire)) {
                    if (!p.ready.load(std::memory_order_acquire)) return;
                } else {
                    std::this_thread::yield();
                }
            }
        } catch (...) {
            p.failed.store(true);
            throw;
        }
    }
    static void CUDART_CB work_cpu(void *data) noexcept {
        auto &w = *static_cast<Work *>(data);
        auto &s = *w.owner;
        try {
            s.jobs.clear();
            s.batches.clear();
            std::fill(s.pending.begin(), s.pending.end(), -1);
            const int rows = std::min(w.rows, s.live.load(std::memory_order_acquire));
            for (int i = 0; i < rows; ++i) {
                bool pack = false;
                for (int k = 0; k < s.top; ++k) {
                    int j = i * s.top + k, e = s.ids.ptr[j];
                    if (w.layer->dynamic() && e < 0) continue;
                    if (e < 0 || e >= s.total)
                        throw std::runtime_error("Invalid routed expert");
                    if (w.layer->dynamic() || w.layer->lookup[e] < 0) {
                        s.jobs.push_back(j);
                        int &slot = s.pending[e];
                        if (slot < 0) {
                            slot = int(s.batches.size());
                            s.batches.push_back({});
                        }
                        auto &batch = s.batches[slot];
                        batch.jobs[batch.count++] = j;
                        if (batch.count == 4)
                            slot = -1;
                        pack = true;
                    }
                }
                if (pack)
                    w.layer->gate.quantize(s.input.ptr + size_t(i) * s.width, s.cpu_x.data() + i * s.x_stride,
                                           s.width);
            }
            s.cpu_jobs += s.jobs.size();
            s.gpu_jobs += size_t(rows) * s.top - s.jobs.size();
            std::sort(s.batches.begin(), s.batches.end(),
                      [](const Batch &a, const Batch &b) { return a.count > b.count; });
            const int groups = int(s.batches.size());
            if (groups && s.pipeline_min_groups && groups >= s.pipeline_min_groups && groups <= 32 && w.rows <= 8 &&
                s.inner == 512 && ggml_blck_size(w.layer->down.traits->vec_dot_type) == 256) {
                const int tiles = s.pipeline_gate_tiles;
                CpuPipeline pipeline(w, groups, tiles, std::max(4, tiles));
                s.pool.run(std::min(s.cpu_threads, tiles * groups), run_pipeline_worker, &pipeline);
            } else if (groups > 0 && groups <= s.cpu_threads / 2 && w.rows <= 16) {
                Work part = w;
                const int tiles = s.cpu_threads / groups;
                const int blocks = s.inner / int(ggml_blck_size(w.layer->down.traits->vec_dot_type));
                part.phase = Work::Gate;
                part.tiles = std::min(tiles, blocks);
                s.pool.run(groups * part.tiles, one, &part);
                part.phase = Work::Down;
                part.tiles = std::min(tiles, s.width);
                s.pool.run(groups * part.tiles, one, &part);
            } else {
                s.pool.run(groups, one, &w);
            }
            if (!s.resident) {
                *s.live_result.ptr = rows;
                return;
            }
            if (s.exports_parts(w)) return;
            std::fill_n(s.host_sum.ptr, size_t(w.rows) * s.width, 0.f);
            for (int job : s.jobs) {
                float *dst = s.host_sum.ptr + size_t(job / s.top) * s.width;
                const float *src = s.cpu_partial.data() + size_t(job) * s.width;
                for (int j = 0; j < s.width; ++j)
                    dst[j] += src[j];
            }
        } catch (...) {
            s.failed.store(true);
        }
    }
    void plan_cache(Layer &l, const int *routes, int rows, bool prediction, cudaStream_t stream,
                    const float *raw = nullptr, int raw_stride = 256) {
        const int cpu = rows <= 8 ? cpu_cap : 0;
        const size_t shared = 4 * size_t(total) * sizeof(int);
        plan_expert_copies<<<1, total, shared, stream>>>(l.cache, routes, rows, top, total, prefetch_budget,
                                                         prediction, cpu, raw, raw_stride);
    }
    void load_cache(Layer &l, cudaStream_t stream, bool predicted = false) {
        const int copy_blocks = predicted ? prefetch_blocks : demand_blocks;
        if (mixed_iq_cache)
            stream_expert_copies<8><<<copy_blocks, 128, 0, stream>>>(l.cache, l.gate.bank(), l.up.bank(), l.down.bank());
        else
            load_expert_copies<<<copy_blocks, 256, 0, stream>>>(l.cache, l.gate.bank(), l.up.bank(), l.down.bank());
    }
    bool has_iq2(const Work &w) const {
        const auto &l = *w.layer;
        return iq_scratch.ptr && w.rows <= IqExpertKernel::max_rows &&
            l.gate.t->type == GGML_TYPE_IQ2_S && l.up.t->type == GGML_TYPE_IQ2_S &&
            (l.down.t->type == GGML_TYPE_IQ4_XS || l.down.t->type == GGML_TYPE_IQ3_S);
    }
    bool parallel_mixed(const Work &w) const {
        if (!mixed_iq_cache || !resident_branch.stream || !iq_scratch.ptr || w.rows > 4) return false;
        const auto gate = w.layer->gate.t->type, down = w.layer->down.t->type;
        return gate == w.layer->up.t->type &&
            (gate == GGML_TYPE_IQ3_XXS || gate == GGML_TYPE_IQ3_S || gate == GGML_TYPE_IQ4_XS) &&
            (down == GGML_TYPE_IQ3_S || down == GGML_TYPE_IQ4_XS ||
             down == GGML_TYPE_Q6_K || down == GGML_TYPE_Q4_K);
    }
    void publish(Work &w, const float *x, const int *routes, const float *gates, cudaStream_t stream) {
        auto &l = *w.layer;
        publish_cpu_routes<<<1, 256, 0, stream>>>(signal.alias, w.index, w.rows, width, top,
            x, routes, gates, l.map.ptr, l.dynamic(), input.alias, ids.alias, weights.alias,
            resident_ids.ptr, needs_cpu.ptr, w.rows <= 4 ? route_groups.ptr : nullptr,
            resident_weights.ptr);
    }
    static void stage_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &w = *static_cast<Work *>(opaque);
        auto &s = *w.owner;
        auto &l = *w.layer;
        auto *routes = static_cast<const int *>(t->src[1]->data);
        if (t->op_params[7] & WaitForProducer)
            require_cuda(cudaStreamWaitEvent(stream, l.ready, 0));
        s.plan_cache(l, routes, w.rows, false, stream);
        s.publish(w, static_cast<const float *>(t->src[0]->data), routes,
                  static_cast<const float *>(t->src[2]->data), stream);
        require_cuda(cudaEventRecord(s.demand.ready, stream));
        require_cuda(cudaStreamWaitEvent(s.demand.stream, s.demand.ready, 0));
        s.load_cache(l, s.demand.stream);
        require_cuda(cudaEventRecord(s.demand.done, s.demand.stream));
    }
    static void start_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &w = *static_cast<Work *>(opaque);
        auto &s = *w.owner;
        auto &l = *w.layer;
        const int rows = w.rows, count = rows * s.top;
        const auto *x = static_cast<const float *>(t->src[0]->data);
        const auto *ids = static_cast<const int *>(t->src[1]->data);
        const auto *weights = static_cast<const float *>(t->src[2]->data);
        auto *output = static_cast<float *>(t->data);
        if (w.index == 0) {
            cudaStreamCaptureStatus status;
            require_cuda(cudaStreamIsCapturing(stream, &status));
            s.captures += status == cudaStreamCaptureStatusActive;
        }
        if (t->op_params[7] & WaitForProducer)
            require_cuda(cudaStreamWaitEvent(stream, l.ready, 0));
        const bool staged = t->src[4] != nullptr;
        if (!staged && l.dynamic()) s.plan_cache(l, ids, rows, false, stream);
        // Capture both branches in the same graph. The main stream can execute
        // the resident and shared experts while PCIe and the CPU pool are busy.
        auto copy = s.branch.stream;
        // The GGML allocator can reuse the route tensors immediately after this
        // node. Finish reading them on its stream before releasing that storage.
        int elements = rows * s.width;
        if (!staged && s.signal.ptr && rows <= 16) {
            s.publish(w, x, ids, weights, stream);
        } else if (!staged) {
            export_routes<<<(std::max(elements, count) + 255) / 256, 256, 0, stream>>>(
                x, ids, weights, s.input.alias, s.ids.alias, s.weights.alias, elements, count,
                l.map.ptr, l.dynamic(), s.resident_ids.ptr);
            require_cuda(cudaPeekAtLastError());
            require_cuda(cudaEventRecord(s.branch.ready, stream));
            require_cuda(cudaStreamWaitEvent(copy, s.branch.ready, 0));
            require_cuda(cudaLaunchHostFunc(copy, work_cpu, opaque));
            if (s.resident)
                require_cuda(cudaMemcpyAsync(s.device_sum.ptr, s.host_sum.ptr,
                                             size_t(rows) * s.width * sizeof(float), cudaMemcpyHostToDevice,
                                             copy));
            require_cuda(cudaEventRecord(s.branch.done, copy));
        }
        const bool packed_iq2 = s.has_iq2(w);
        const bool branch_demand = s.mixed_iq_cache && s.demand.stream && s.resident_branch.stream &&
                                   (packed_iq2 || s.parallel_mixed(w)) && rows <= 4 && l.dynamic();
        if (!staged && l.dynamic()) {
            if (branch_demand) {
                require_cuda(cudaEventRecord(s.demand.ready, stream));
                require_cuda(cudaStreamWaitEvent(s.demand.stream, s.demand.ready, 0));
                s.load_cache(l, s.demand.stream);
                require_cuda(cudaEventRecord(s.demand.done, s.demand.stream));
            } else {
                s.load_cache(l, stream);
            }
        }
        if (t->src[3]) {
            auto &next = *s.layers[w.index + 1];
            const bool raw = t->src[3]->type == GGML_TYPE_F32;
            const int raw_stride = raw ? int(t->src[3]->nb[1] / sizeof(float)) : 256;
            s.plan_cache(next, raw ? nullptr : static_cast<const int *>(t->src[3]->data), rows, true, stream,
                         raw ? static_cast<const float *>(t->src[3]->data) : nullptr, raw_stride);
            require_cuda(cudaEventRecord(s.transfer.ready, stream));
            require_cuda(cudaStreamWaitEvent(s.transfer.stream, s.transfer.ready, 0));
            s.load_cache(next, s.transfer.stream, true);
            require_cuda(cudaEventRecord(next.ready, s.transfer.stream));
        }
        if (staged && !branch_demand) require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
        if (s.resident) {
            if (packed_iq2) {
                const bool concurrent = s.resident_branch.stream && rows <= 4;
                cudaStream_t expert_stream = stream;
                if (concurrent) {
                    // All GGML inputs can be released when this node returns.
                    // Keep the quantized activation and routing weights alive
                    // until the shared and routed branches join.
                    require_cuda(prepare_iq_input(x, s.gpu_x.ptr, elements, stream));
                    require_cuda(cudaEventRecord(s.resident_branch.ready, stream));
                    expert_stream = s.resident_branch.stream;
                    require_cuda(cudaStreamWaitEvent(expert_stream, s.resident_branch.ready, 0));
                    // Only the routed branch reads the destination cache slots.
                    // The shared FFN remains independent of the demand transfer.
                    if (branch_demand) require_cuda(cudaStreamWaitEvent(expert_stream, s.demand.done, 0));
                }
                IqExpertWeights iq{l.gate.gpu.ptr, l.up.gpu.ptr, l.down.gpu.ptr, l.down.t->type == GGML_TYPE_IQ4_XS};
                IqExpertFill fill{rows <= 4 ? s.route_groups.ptr : nullptr, s.async_gate, s.fuse_gate_q8};
                require_cuda(run_iq_experts(iq, x, s.resident_ids.ptr, concurrent ? s.resident_weights.ptr : weights,
                                            rows, output, s.iq_scratch.ptr, iq_expert_scratch_bytes(rows),
                                            expert_stream, nullptr, concurrent ? s.gpu_x.ptr : nullptr, true, fill));
                if (concurrent) require_cuda(cudaEventRecord(s.resident_branch.done, expert_stream));
                return;
            }
            const auto *ext_q8 = t->src[5] ? static_cast<const block_q8_1 *>(t->src[5]->data) : nullptr;
            if (!ext_q8)
                pack_rows<<<dim3((s.width + 127) / 128, rows), 128, 0, stream>>>(x, s.gpu_x.ptr, s.width,
                                                                                 nullptr, nullptr);
            const block_q8_1 *x_q8 = ext_q8 ? ext_q8 : s.gpu_x.ptr;
            const bool parallel = s.parallel_mixed(w);
            if (parallel) {
                require_cuda(cudaEventRecord(s.resident_branch.ready, stream));
                stream = s.resident_branch.stream;
                require_cuda(cudaStreamWaitEvent(stream, s.resident_branch.ready, 0));
                if (branch_demand) require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
                weights = s.resident_weights.ptr;
            }
            const auto gate_type = l.gate.t->type;
            const bool cached_shape = s.mixed_iq_cache && s.iq_scratch.ptr && rows <= 4;
            IqExpertFill fill{rows <= 4 && s.signal.ptr ? s.route_groups.ptr : nullptr, s.async_gate, false};
            bool packed_mid = false;
            if (cached_shape && gate_type == l.up.t->type &&
                (gate_type == GGML_TYPE_IQ2_S || gate_type == GGML_TYPE_IQ3_S ||
                 gate_type == GGML_TYPE_IQ3_XXS || gate_type == GGML_TYPE_IQ4_XS)) {
                const auto format = gate_type == GGML_TYPE_IQ2_S ? IqGateFormat::iq2_s :
                    gate_type == GGML_TYPE_IQ3_S ? IqGateFormat::iq3_s :
                    gate_type == GGML_TYPE_IQ4_XS ? IqGateFormat::iq4_xs : IqGateFormat::iq3_xxs;
                packed_mid = true;
                for (int first = 0; first < rows; first += 4) {
                    const int job = first * s.top;
                    require_cuda(run_cached_gate(format, l.gate.gpu.ptr, l.up.gpu.ptr, x_q8 + first * (s.width / 32),
                                                 s.resident_ids.ptr + job, std::min(4, rows - first),
                                                 s.mid.ptr + job * s.inner, stream,
                                                 s.gpu_mid.ptr + job * (s.inner / 32), fill));
                }
            } else {
                gpu_gate_up<<<dim3((s.inner + 3) / 4, count), 128, 0, stream>>>(
                    l.gate.view(), l.up.view(), x_q8, ids, s.top, l.map.ptr, s.mid.ptr);
            }
            if (!packed_mid)
                pack_rows<<<dim3((s.inner + 127) / 128, count), 128, 0, stream>>>(
                    s.mid.ptr, s.gpu_mid.ptr, s.inner,
                    parallel ? s.resident_ids.ptr : ids, parallel ? nullptr : l.map.ptr);
            if (branch_demand && !parallel) require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
            const int *down_ids = s.resident_ids.ptr;
            if (cached_shape && (l.down.t->type == GGML_TYPE_IQ3_S || l.down.t->type == GGML_TYPE_IQ4_XS)) {
                require_cuda(run_cached_down(l.down.t->type == GGML_TYPE_IQ4_XS, l.down.gpu.ptr, s.gpu_mid.ptr,
                                             down_ids, weights, rows, output, stream));
                if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                return;
            }
            if (s.mixed_iq_cache && s.resident_ids.ptr && rows <= 8 && s.top == 8 && s.width % 4 == 0) {
                const dim3 grid(s.width / 4, rows);
                if (l.down.t->type == GGML_TYPE_Q6_K) {
                    down_eight<QI6_K, 1, vec_dot_q6_K_q8_1><<<grid, 256, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                    require_cuda(cudaPeekAtLastError());
                    if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                    return;
                }
                if (l.down.t->type == GGML_TYPE_Q4_K) {
                    if (s.inner == 512 && s.width % 8 == 0)
                        down_q4_k_eight<<<dim3(s.width / 8, rows), 256, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                    else
                        down_eight<QI4_K, 2, vec_dot_q4_K_q8_1><<<grid, 256, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                    require_cuda(cudaPeekAtLastError());
                    if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                    return;
                }
            }
            // Routing and expert placement cover the original batch. The
            // weighted sum for each token is independent, so prefill only
            // needs one tile of routed down-projection results at a time.
            for (int first = 0; first < rows; first += s.partial_rows) {
                const int tile = std::min(s.partial_rows, rows - first);
                const size_t job = size_t(first) * s.top;
                gpu_down<<<dim3((s.width + 3) / 4, tile * s.top), 128, 0, stream>>>(
                    l.down.view(), s.gpu_mid.ptr + job * (s.inner / 32),
                    ids + job, weights + job, l.map.ptr, s.partial.ptr);
                reduce_resident<<<dim3((s.width + 127) / 128, tile), 128, 0, stream>>>(
                    s.partial.ptr, ids + job, l.map.ptr, s.top, s.width,
                    output + size_t(first) * s.width);
            }
            require_cuda(cudaPeekAtLastError());
        }
    }
    static void finish_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &s = *static_cast<Split *>(opaque);
        int n = int(ggml_nelements(t));
        const bool signaled = s.signal.ptr && t->ne[1] <= 16;
        if (signaled)
            wait_for_cpu<<<1, 1, 0, stream>>>(s.signal.alias, s.needs_cpu.ptr);
        else
            require_cuda(cudaStreamWaitEvent(stream, s.branch.done, 0));
        if (s.resident_branch.stream && t->ne[1] <= 4) {
            const auto *work = static_cast<const Work *>(slave_cuda_op(t->src[0]).context);
            if (s.has_iq2(*work) || s.parallel_mixed(*work))
                require_cuda(cudaStreamWaitEvent(stream, s.resident_branch.done, 0));
        }
        if (t->src[0]->src[3] && !(t->src[0]->op_params[7] & JoinAtConsumer)) {
            const auto *work = static_cast<const Work *>(slave_cuda_op(t->src[0]).context);
            require_cuda(cudaStreamWaitEvent(stream, s.layers[work->index + 1]->ready, 0));
        }
        if (!s.resident) {
            join_cpu<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                s.mapped_parts.alias, static_cast<const float *>(t->src[1]->data),
                static_cast<float *>(t->data), s.live_result.alias, s.top, s.width);
            require_cuda(cudaPeekAtLastError());
            return;
        }
        if (signaled && s.mapped_parts.ptr && s.resident_ids.ptr) {
            const auto &work = *static_cast<const Work *>(slave_cuda_op(t->src[0]).context);
            join_mapped_parts<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data), s.mapped_parts.alias,
                static_cast<const float *>(t->src[1]->data), s.resident_ids.ptr, s.needs_cpu.ptr,
                s.signal.alias, s.width, s.top, static_cast<float *>(t->data),
                t->src[2] ? static_cast<const float *>(t->src[2]->data) : nullptr,
                t->src[2] ? int(t->src[2]->nb[1] / sizeof(float)) : 0,
                work.rows <= 4 ? work.layer->cache.latency : nullptr, work.layer->cache.trial);
            require_cuda(cudaPeekAtLastError());
            return;
        }
        join_results<<<(n + 255) / 256, 256, 0, stream>>>(
            s.resident ? static_cast<const float *>(t->src[0]->data) : nullptr,
            signaled ? s.host_sum.alias : s.device_sum.ptr,
            static_cast<const float *>(t->src[1]->data), static_cast<float *>(t->data), n,
            signaled ? s.needs_cpu.ptr : nullptr);
        require_cuda(cudaPeekAtLastError());
    }
    static void misplaced(Tensor *, int, int, void *) {
        throw std::runtime_error("Expert node scheduled on wrong device");
    }
    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight) override {
        return begin_predicted(c, i, x, expert, weight, nullptr, nullptr);
    }
    bool predicts(int i) const override {
        return prefetch_budget > 0 && layers.at(i)->dynamic();
    }
    bool ranks_predictions(int rows) const override {
        return mixed_iq_cache && total == 256 && top == 8 && rows <= 8;
    }
    static Tensor *ensure_cont(ggml_context *c, Tensor *t) {
        return !t || ggml_is_contiguous(t) ? t : ggml_cont(c, t);
    }
    static Tensor *ensure_prediction(ggml_context *c, Tensor *t) {
        if (!t) return nullptr;
        if (t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0)
            return t;
        return ensure_cont(c, t);
    }
    void link_prefetches(ggml_cgraph *graph) override {
        // In a single GPU graph the next layer's attention is independent of its
        // expert transfers. Both ends of the stream fork remain in this capture.
        std::vector<Tensor *> producer(layers.size());
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            auto op = slave_cuda_op(node);
            if (op.launch != start_gpu) continue;
            auto *work = static_cast<Work *>(op.context);
            if (auto *previous = producer[work->index]) {
                previous->op_params[7] |= JoinAtConsumer;
                auto *consumer = node->src[4] ? node->src[4] : node;
                consumer->op_params[7] |= WaitForProducer;
                producer[work->index] = nullptr;
            }
            if (node->src[3]) producer.at(work->index + 1) = node;
        }
    }
    Tensor *stage(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight) override {
        const int rows = int(x->ne[1]);
        if (!early_demand || !demand.stream || rows > 8 || !layers.at(i)->dynamic()) return nullptr;
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[]{ensure_cont(c, x), ensure_cont(c, expert), ensure_cont(c, weight)};
        auto *t = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, misplaced, 1, nullptr);
        slave_cuda_attach(t, stage_gpu, &w);
        return t;
    }
    Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight,
                            Tensor *prediction, Tensor *staged, Tensor *packed_x = nullptr) override {
        int rows = int(x->ne[1]);
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[] = {ensure_cont(c, x), ensure_cont(c, expert), ensure_cont(c, weight),
                          ensure_prediction(c, prediction), staged, ensure_cont(c, packed_x)};
        const int nargs = packed_x ? 6 : staged ? 5 : prediction ? 4 : 3;
        auto *t = ggml_custom_4d(c, GGML_TYPE_F32, width, rows, 1, 1, args, nargs,
                                 misplaced, 1, nullptr);
        slave_cuda_attach(t, start_gpu, &w);
        return t;
    }
    bool supports_shared_join(int rows) const override {
        return mixed_iq_cache && resident && mapped_parts.ptr && resident_ids.ptr && signal.ptr &&
               rows >= 1 && rows <= 16;
    }
    Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared, Tensor *gate, Tensor *keep_alive = nullptr) override {
        if (gate && (!supports_shared_join(int(routed->ne[1])) || gate->type != GGML_TYPE_F32 ||
                     gate->ne[0] != 1 || gate->ne[1] != routed->ne[1])) {
            shared = ggml_mul(c, shared, ggml_sigmoid(c, ensure_cont(c, gate)));
            gate = nullptr;
        }
        Tensor *args[] = {routed, ensure_cont(c, shared), gate, keep_alive};
        const int nargs = keep_alive ? 4 : gate ? 3 : 2;
        auto *t = ggml_custom_4d(c, GGML_TYPE_F32, width, routed->ne[1], 1, 1, args, nargs, misplaced, 1, nullptr);
        slave_cuda_attach(t, finish_gpu, this);
        return t;
    }
    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override {
        Tensor *gate = nullptr;
        if (supports_shared_join(int(routed->ne[1])) &&
            shared->op == GGML_OP_MUL && ggml_is_contiguous(shared->src[0]) &&
            shared->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(shared->src[1]) == GGML_UNARY_OP_SIGMOID) {
            auto *scalar = shared->src[1]->src[0];
            if (scalar->type == GGML_TYPE_F32 && scalar->ne[0] == 1 && scalar->ne[1] == routed->ne[1]) {
                gate = scalar;
                shared = shared->src[0];
            }
        }
        return finish_gated(c, routed, shared, gate, nullptr);
    }
    bool four_row_router() const override { return router_four; }
    void check() const override {
        active.store(false);
        if (signal.ptr && signal.ptr->timed_out)
            throw std::runtime_error("CPU expert dispatch timed out");
        if (failed.load())
            throw std::runtime_error("CPU expert task failed");
    }
    void live_rows(int count) override {
        live.store(count, std::memory_order_release);
        if (signal.ptr) signal.ptr->live_rows = count;
    }
    void stats(slave_result &r) const override {
        r.cpu_assignments = cpu_jobs;
        r.gpu_assignments = gpu_jobs + (signal.ptr ? signal.ptr->all_resident : 0);
        r.captured_passes = captures;
    }
    void place(const slave_callbacks &cb, int round) override {
        if (!cb.place || !resident)
            return;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            if (l.dynamic()) {
                require_cuda(cudaMemcpy(l.lookup.data(), l.map.ptr, total * sizeof(int), cudaMemcpyDeviceToHost));
                std::fill(l.contents.begin(), l.contents.end(), -1);
                for (int id = 0; id < total; ++id)
                    if (l.lookup[id] >= 0) l.contents.at(l.lookup[id]) = id;
            }
            const int capacity = int(l.contents.size());
            auto next = l.contents;
            cb.place(cb.user, round, int(i), next.data(), next.size());
            if (next == l.contents)
                continue;
            std::vector<int> map(total, -1);
            for (int slot = 0; slot < capacity; ++slot) {
                int id = next[slot];
                if (id == -1)
                    continue;
                if (id < 0 || id >= total || map[id] >= 0)
                    throw std::runtime_error("Invalid expert slot assignment");
                map[id] = slot;
            }
            for (int slot = 0; slot < capacity; ++slot)
                if (next[slot] >= 0 && next[slot] != l.contents[slot]) {
                    for (auto *m : {&l.gate, &l.up, &l.down}) {
                        size_t stride = m->t->nb[2];
                        require_cuda(cudaMemcpy(m->gpu.ptr + slot * stride, m->host_expert(next[slot]),
                                                stride, cudaMemcpyHostToDevice));
                    }
                }
            require_cuda(cudaMemcpy(l.map.ptr, map.data(), total * sizeof(int), cudaMemcpyHostToDevice));
            l.lookup.swap(map);
            l.contents.swap(next);
        }
    }
};
} // namespace
std::unique_ptr<Experts> make_experts(const Weights &m, int layers, int top, int resident, int threads,
                                      int rows, int pin_layers, int prefetch, int cpu_cap) {
    return std::make_unique<Split>(m, layers, top, resident, threads, rows, pin_layers, prefetch, cpu_cap);
}
} // namespace slave::native
