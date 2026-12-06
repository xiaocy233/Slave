#include "experts.hpp"
#include "runtime/env.hpp"
#include "expert_cache.cuh"
#include "down_cache.cuh"
#include "registered_weights.hpp"
#include "backend/cuda/moe/iq_moe.h"
#include "backend/cpu/packed_experts.hpp"
#include "backend/cuda/dispatch.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "ggml-cpu.h"
#include "vecdotq.cuh"
#include "cpu_signal.cuh"
#include "cold_down.cuh"
#include <atomic>
#include <bit>
#include <climits>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <fstream>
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
        ptr=address;
        owned=false;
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
template<int QI, int VDR, auto Dot>
__global__ void down_eight(MatrixView m, const block_q8_1 *input, const int *resident_slots,
                           const float *weights, float *output) {
    constexpr int tile = 4;
    const int lane = threadIdx.x % 32, e = threadIdx.x / 32;
    const int token = blockIdx.y, job = token*8+e, slot = resident_slots[job];
    const int first = blockIdx.x*tile;
    __shared__ float partial[8][tile];
    for (int r=0; r<tile; ++r) {
        float weighted = 0.f;
        if (slot >= 0) {
            const char *row = m.bytes + size_t(slot)*m.expert_bytes + (first+r)*m.row_bytes;
            const auto *x = input + size_t(job)*m.cols/32;
            weighted = __fmul_rn(weights[job], dot<QI,VDR,Dot>(row,x,m.cols));
        }
        if (!lane) partial[e][r] = weighted;
    }
    __syncthreads();
    if (threadIdx.x < tile) {
        const int r = threadIdx.x;
        float sum = 0.f;
        for (int j=0; j<8; ++j) sum = __fadd_rn(sum, partial[j][r]);
        output[size_t(token)*m.rows + first+r] = sum;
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
    if (latency && row == 0 && col == 0) learn_route_latency(latency,trial);
    float sum = 0.f;
    if (*needs_cpu && row < signal->live_rows) {
        for (int k = 0; k < top; ++k) {
            const int job = row * top + k;
            if (slots[job] < 0) sum += parts[size_t(job) * width + col];
        }
    }
    const auto index = size_t(row) * width + col;
    float shared_value = shared[index];
    if (gate) shared_value = __fmul_rn(shared_value,1.f/(1.f+expf(-gate[row*gate_stride])));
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
    void init(Tensor *tensor, int cap, char *storage = nullptr) {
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
                throw std::runtime_error("Unsupported resident expert quantization");
            const size_t bytes = cap * t->nb[2];
            if(storage) gpu.borrow(storage);
            else gpu.allocate(bytes);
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
        mapped_alias = registered.alias(t->data,bytes);
        if (mapped_alias) return;
        host_bank.allocate(bytes);
        std::memcpy(host_bank.ptr, t->data, bytes);
    }
    CacheMatrix bank() const {
        return {reinterpret_cast<const uint4 *>(mapped_alias ? mapped_alias : host_bank.alias), reinterpret_cast<uint4 *>(gpu.ptr),
                t->nb[2] / sizeof(uint4)};
    }
    const char *host_expert(int expert) const {
        auto *base = host_bank.ptr ? host_bank.ptr : static_cast<const char *>(t->data);
        return base + size_t(expert) * t->nb[2];
    }
    float row(int expert, int row, const void *x) const {
        float result;
        const char *base = host_bank.ptr ? host_bank.ptr : static_cast<const char *>(t->data);
        const char *w = base + expert * t->nb[2] + row * t->nb[1];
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
    Storage<int> policy, vote_history, prefetched, reliability;
    Storage<float> calibration;
    Storage<float> history_values;
    Storage<int> history_counts;
    Storage<int> adaptive;
    RouterHistory history;
    Storage<int> route_frequency;
    Storage<int> probation;
    Storage<int> deferred;
    Storage<ExpertTransfer> completions;
    Storage<RouteLatency> latency;
    Storage<RouteTrial> trial;
    Storage<char> route_pair_bytes;
    RoutePairs *route_pairs = nullptr;
    Storage<DownCache> down_cache;
    Storage<ExpertTransfer> copies;
    CacheState cache{};
    cudaEvent_t ready = nullptr;
    cudaEvent_t gate_ready = nullptr;
    ~Layer() { if (ready) cudaEventDestroy(ready); if (gate_ready) cudaEventDestroy(gate_ready); }
    bool dynamic() const { return policy.ptr != nullptr; }
};

// A calibration can redistribute cached experts among layers of the same
// byte footprint. The command-line slot and memory budgets still bound the
// whole cache, and fully pinned layers retain every original expert.
std::vector<int> cache_capacities(const Weights &model, int layers, int pin, int cap, int total) {
    std::vector<int> result(layers, cap);
    std::fill_n(result.begin(), std::max(0, pin), total);
    const char *path = std::getenv("SLAVE_LAYER_CACHE_PROFILE");
    if (!path || pin < 0) return result;
    std::ifstream input(path);
    const auto &names = *model.architecture.routed;
    std::map<size_t, int64_t> balances;
    for (int i = 0; i < layers; ++i) {
        int slots;
        if (!(input >> slots) || (i < pin ? slots != total : slots < 1 || slots >= total))
            throw std::invalid_argument("Invalid slot count in layer cache profile");
        size_t bytes = 0;
        for (const auto *name : {names.gate, names.up, names.down})
            bytes += model.get(model.layer_name(i, name))->nb[2];
        balances[bytes] += slots - result[i];
        result[i] = slots;
    }
    std::string extra;
    if (input >> extra || std::any_of(balances.begin(), balances.end(),
                                       [](const auto &b) { return b.second != 0; }))
        throw std::invalid_argument("Layer cache profile must preserve every slot-size budget");
    return result;
}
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
        if (done)
            cudaEventDestroy(done);
        if (ready)
            cudaEventDestroy(ready);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
struct Split final : Experts {
    const int top, resident, width, inner, total;
    const bool mixed_iq_cache;
    const int prefetch_budget, cpu_cap, cpu_threads;
    int demand_blocks, prefetch_blocks, direct_limit = 0;
    int blocks_per_expert = 0, predicted_cpu_cap;
    int bulk_stages = 0, bulk_tile = 0, copy_burst = 0, copy_stream = 0;
    int partial_prediction = 0;
    int down_ahead = 0;
    int partial_rows = 128, workspace_rows = 0;
    CachePolicy policy;
    float prediction_gain = 0, regression_rate = 0;
    float pair_gain = 0;
    int pair_ranking = 0;
    int history_capacity = 0;
    const bool history_tokens = std::getenv("SLAVE_ROUTER_TOKEN_HISTORY") != nullptr;
    float history_gain = .5f;
    int lookahead = 1;
    int gate_blocks = 0, gate_rows = 8;
    CpuPool pool;
    CpuBranch branch, transfer, demand, resident_branch;
    RegisteredWeights registered;
    std::vector<std::unique_ptr<Storage<char>>> cache_slabs;
    Storage<char> pair_table;
    std::vector<std::unique_ptr<Layer>> layers;
    std::map<std::pair<ggml_type,ggml_type>, Storage<RouteLatency>> latency_by_type;
    std::map<std::pair<int, int>, Work> work;
    Storage<float, true> input, weights, host_sum;
    Storage<float, true> mapped_parts;
    Storage<char, true> cold_mid;
    Storage<float> cold_parts;
    Storage<int, true> live_result;
    Storage<int, true> ids;
    Storage<float> device_sum, mid, partial;
    Storage<block_q8_1> gpu_x, gpu_mid;
    Storage<block_q8_K, true> mapped_q8;
    Storage<char> iq_scratch;
    Storage<int> resident_ids;
    Storage<int> down_jobs;
    Storage<float> resident_weights;
    Storage<CpuSignal, true> signal;
    Storage<int> needs_cpu;
    Storage<IqRouteGroups> route_groups;
    Storage<unsigned long long> copy_counts;
    int adaptive_us = 0;
    mutable std::vector<unsigned long long> decode_counts;
    mutable std::vector<unsigned long long> previous_down_copies;
    const bool cached_down = std::getenv("SLAVE_DOWN_GROUPS") != nullptr;
    const bool fused_k_down = env_flag("SLAVE_FUSE_K_DOWN", mixed_iq_cache);
    const bool split_gate_rows = std::getenv("SLAVE_CPU_GATE_ROWS") != nullptr;
    const bool split_cpu_tail = std::getenv("SLAVE_CPU_SPLIT_TAIL") != nullptr;
    int pipeline_min_groups = 0, pipeline_gate_tiles = 2;
    const bool fuse_gate_fill = std::getenv("SLAVE_FUSED_FILL") != nullptr;
    const bool overlap_down = std::getenv("SLAVE_OVERLAP_DOWN_FILL") != nullptr;
    bool early_demand = false;
    const bool parallel_demand = env_flag("SLAVE_PARALLEL_DEMAND", mixed_iq_cache);
    const bool split_gate_copies = std::getenv("SLAVE_SPLIT_GATE_COPIES") != nullptr;
    const bool ordered_prefetch = std::getenv("SLAVE_PREFETCH_AFTER_DEMAND") != nullptr;
    bool async_gate = false;
    bool fuse_gate_q8 = false, router_four = false;
    const bool packed_mixed_gate = env_flag("SLAVE_Q4_PACK_GATE", mixed_iq_cache);
    const bool wide_mixed_gate = std::getenv("SLAVE_Q4_WIDE_GATE") != nullptr;
    const bool single_gate = std::getenv("SLAVE_SINGLE_GATE") != nullptr;
    const bool fused_prediction = std::getenv("SLAVE_FUSE_PREDICTION") != nullptr;
    const bool boundary_prediction = std::getenv("SLAVE_PREFETCH_BEFORE_ATTENTION") != nullptr;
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
            mixed_iq_cache(std::getenv("SLAVE_MIXED_IQ_GATE") ? std::atoi(std::getenv("SLAVE_MIXED_IQ_GATE")) != 0 :
                           m.architecture.graph == BlockGraph::HyperConnection),
          prefetch_budget(prefetch), cpu_cap(cpu_max), cpu_threads(threads),
          pool(threads,m.architecture.graph == BlockGraph::HyperConnection && threads >= 4 && pin_layers >= 0 ? 2048 : 0) {
        if (width % 32 || inner % 32 || cap < 0 || cap > total)
            throw std::runtime_error("Invalid expert plan");
        require_cuda(cudaSetDevice(0));
        int sm_count, major;
        require_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        require_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
        const bool laptop_profile = major == 12 && sm_count == 26 &&
            m.architecture.graph == BlockGraph::Hybrid && pin_layers >= 0 && width == 2048 && top == 8;
        auto profile_option = [laptop_profile](const char *name) {
            const char *override_value = std::getenv(name);
            return override_value ? std::atoi(override_value) != 0 : laptop_profile;
        };
        const bool q4_laptop = major == 12 && sm_count == 26 && mixed_iq_cache && pin_layers >= 0;
        early_demand = env_flag("SLAVE_EARLY_EXPERTS",q4_laptop);
        if (q4_laptop && threads >= 4) {
            pipeline_min_groups = 1;
            pipeline_gate_tiles = 8;
        }
        if (const char *ranking = std::getenv("SLAVE_Q4_PAIR_RANK"))
            pair_ranking = std::clamp(std::atoi(ranking),0,5);
        if (const char *stages = std::getenv("SLAVE_Q4_BULK_STAGES"))
            bulk_stages = std::atoi(stages);
        if (const char *tile = std::getenv("SLAVE_Q4_BULK_COPY"); major >= 9 && mixed_iq_cache && tile) {
            const int bytes = std::atoi(tile);
            if (bytes == 4096 || bytes == 8192 || bytes == 16384) bulk_tile = bytes;
        }
        if (const char *burst = std::getenv("SLAVE_Q4_COPY_BURST"); mixed_iq_cache && burst) {
            const int n = std::atoi(burst);
            if (n == 4 || n == 8 || n == 16) copy_burst = n;
            if (const char *mode = std::getenv("SLAVE_Q4_COPY_STREAM")) copy_stream = std::atoi(mode);
        }
        const bool mapped_cpu_parts = env_flag("SLAVE_MAPPED_PARTS", laptop_profile || q4_laptop);
        if(const char *limit=std::getenv("SLAVE_Q4_DOWN_AHEAD"); mixed_iq_cache && limit)
            down_ahead=std::clamp(std::atoi(limit),0,16);
        if (const char *gain=std::getenv("SLAVE_Q4_ROUTE_PAIRS"); mixed_iq_cache && total==256 && top==8 && gain)
            pair_gain=std::clamp(float(std::atof(gain)),0.f,8.f);
        if (const char *order = std::getenv("SLAVE_Q4_PARTIAL_PREFETCH");
            order && mixed_iq_cache && !fuse_gate_fill && !split_gate_copies)
            partial_prediction = std::clamp(std::atoi(order),0,2);
        async_gate = profile_option("SLAVE_ASYNC_GATE");
        fuse_gate_q8 = profile_option("SLAVE_GATE_FUSE_Q8");
        router_four = profile_option("SLAVE_ROUTER_FOUR");
        int copy_blocks = std::max(2, sm_count / 4);
        const char *blocks = std::getenv("SLAVE_COPY_BLOCKS");
        if (blocks)
            copy_blocks = std::clamp(std::atoi(blocks), 1, 512);
        const char *demand_count = std::getenv("SLAVE_DEMAND_BLOCKS");
        const char *prefetch_count = std::getenv("SLAVE_PREFETCH_BLOCKS");
        demand_blocks = demand_count ? std::clamp(std::atoi(demand_count), 1, 512) :
                        ((laptop_profile || q4_laptop) && !blocks ? 12 : copy_blocks);
        prefetch_blocks = prefetch_count ? std::clamp(std::atoi(prefetch_count), 1, 512) :
                          ((laptop_profile || q4_laptop) && !blocks ? 4 : copy_blocks);
        if (const char *groups = std::getenv("SLAVE_COPY_PER_EXPERT"))
            blocks_per_expert = std::clamp(std::atoi(groups), 0, 64);
        predicted_cpu_cap = cpu_cap;
        if (const char *minimum = std::getenv("SLAVE_CPU_PIPELINE_GROUPS"))
            pipeline_min_groups = std::clamp(std::atoi(minimum), 0, 32);
        if (const char *tiles = std::getenv("SLAVE_CPU_PIPELINE_TILES")) {
            pipeline_gate_tiles = std::bit_floor(unsigned(std::clamp(std::atoi(tiles),2,32)));
            if (!pipeline_min_groups) pipeline_min_groups = 1;
        }
        if (const char *reserved = std::getenv("SLAVE_PREFETCH_CPU_RESERVE"))
            predicted_cpu_cap = std::clamp(std::atoi(reserved), 0, cpu_cap);
        if (const char *limit = std::getenv("SLAVE_SMALL_PLAN"))
            policy.small_fills = std::clamp(std::atoi(limit), 0, 8);
        if (const char *min_jobs = std::getenv("SLAVE_CPU_MIN_JOBS"))
            policy.minimum_cpu = std::clamp(std::atoi(min_jobs), 0, cpu_cap);
        if (const char *votes = std::getenv("SLAVE_PREDICTION_VOTES"))
            policy.prediction_votes = std::clamp(std::atoi(votes), 1, 8);
        if (const char *temp = std::getenv("SLAVE_ROUTE_TEMPERATURE"))
            policy.probability_temperature = std::clamp(float(std::atof(temp)),0.f,4.f);
        if (const char *cost = std::getenv("SLAVE_ROUTE_SINGLETON_COST"))
            policy.singleton_cost = std::clamp(float(std::atof(cost)),0.f,1.f);
        if (const char *threshold = std::getenv("SLAVE_ROUTE_PREFETCH_THRESHOLD"))
            policy.prefetch_threshold = std::clamp(float(std::atof(threshold)),0.f,1.f);
        if (const char *overlap = std::getenv("SLAVE_ROUTE_BALANCE_US"); laptop_profile && cpu_threads == 6 && overlap)
            policy.overlap_us = std::clamp(std::atoi(overlap), 0, 1000);
        if (const char *cold = std::getenv("SLAVE_DIRECT_COLD"))
            direct_limit = std::clamp(std::atoi(cold), 0, 32);
        if (const char *wave = std::getenv("SLAVE_CPU_WAVE_GROUPS")) {
            const int groups = std::clamp(std::atoi(wave), 0, 32);
            if (groups) direct_limit = -groups;
        }
        if (const char *span = std::getenv("SLAVE_Q4_ROUTER_REGRESSION"); mixed_iq_cache && span && std::atoi(span)>0)
            regression_rate = 1.f / std::clamp(std::atoi(span),2,1024);
        if (const char *gain = std::getenv("SLAVE_PREDICTION_BIAS"))
            prediction_gain = std::clamp(float(std::atof(gain)), 0.f, 2.f);
        if (const char *rows = std::getenv("SLAVE_ROUTER_HISTORY"))
            history_capacity = std::clamp(std::atoi(rows), 0, history_tokens ? 256 : 64);
        if (const char *gain = std::getenv("SLAVE_ROUTER_HISTORY_GAIN"))
            history_gain = std::clamp(float(std::atof(gain)), 0.f, 2.f);
        if (const char *pairs = std::getenv("SLAVE_CPU_PAIRS"))
            policy.cpu_pairs = std::clamp(std::atoi(pairs), 0, cpu_cap / 2);
        if (const char *threshold = std::getenv("SLAVE_CPU_RECENT_BELOW"))
            policy.recent_threshold = std::clamp(std::atoi(threshold), 0, 32);
        if (const char *layers_ahead = std::getenv("SLAVE_PREFETCH_DISTANCE"))
            lookahead = std::clamp(std::atoi(layers_ahead), 1, 4);
        if (const char *per_sm = std::getenv("SLAVE_GATE_BLOCKS_PER_SM"))
            gate_blocks = sm_count * std::clamp(std::atoi(per_sm), 0, 12);
        if (const char *tile = std::getenv("SLAVE_GATE_TILE_ROWS"))
            gate_rows = std::atoi(tile);
        if (const char *period = std::getenv("SLAVE_CACHE_DECAY")) {
            const int wanted = std::clamp(std::atoi(period), 1, 64);
            int steps = 1;
            while (steps <= wanted/2) steps *= 2;
            policy.decay_mask = steps-1;
        }
        if (const char *age = std::getenv("SLAVE_CACHE_AGE"))
            policy.age_period = std::clamp(std::atoi(age), 0, 64);
        policy.count_all = std::getenv("SLAVE_CACHE_COUNT_ALL") != nullptr;
        branch.init();
        if (const char *us = std::getenv("SLAVE_ADAPTIVE_CPU_US"))
            adaptive_us = std::clamp(std::atoi(us), 0, 2000);
        if (pin_layers >= 0 && cap && env_flag("SLAVE_PARALLEL_EXPERT_GPU", laptop_profile || q4_laptop)) {
            resident_branch.init();
            resident_weights.allocate(size_t(std::min(rows, 16)) * top);
        }
        if (pin_layers >= 0 && (!cap || total > 1024 || pin_layers > n_layers))
            throw std::runtime_error("Invalid CUDA dynamic expert cache geometry");
        if (pin_layers >= 0 && prefetch) {
            transfer.init();
            if (early_demand || overlap_down || parallel_demand || split_gate_copies) demand.init();
        }
        if (pin_layers >= 0 && std::getenv("SLAVE_CACHE_METRICS")) {
            copy_counts.allocate(5 * n_layers);
            require_cuda(cudaMemset(copy_counts.ptr, 0, 5 * n_layers * sizeof(unsigned long long)));
        }
        auto pack_budget = expert_pack_budget();
        const auto capacities = cache_capacities(m, n_layers, pin_layers, cap, total);
        std::vector<std::array<char *,3>> cache_addresses(n_layers);
        const char *group_size=std::getenv("SLAVE_Q4_CACHE_SLAB");
        const int group=group_size && mixed_iq_cache && !std::getenv("SLAVE_Q4_DOWN_CACHE_DELTA")
            ? std::clamp(std::atoi(group_size),0,16) : 0;
        if(group && cap) {
            const auto &names=*m.architecture.routed;
            const char *parts[]{names.gate,names.up,names.down};
            for(int first=0;first<n_layers;first+=group) {
                const int end=std::min(first+group,n_layers);
                std::vector<std::array<size_t,3>> offsets(end-first);
                size_t bytes=0;
                for(int i=first;i<end;++i) for(int j=0;j<3;++j) {
                    bytes=(bytes+255)&~size_t(255);
                    offsets[i-first][j]=bytes;
                    const auto *t=m.get(m.layer_name(i,parts[j]));
                    bytes+=size_t(capacities[i])*t->nb[2];
                }
                auto &slab=cache_slabs.emplace_back(std::make_unique<Storage<char>>());
                slab->allocate(bytes);
                for(int i=first;i<end;++i) for(int j=0;j<3;++j)
                    cache_addresses[i][j]=slab->ptr+offsets[i-first][j];
            }
        }
        int pair_window = 0;
        if (const char *window = std::getenv("SLAVE_Q4_PAIR_WINDOW"))
            if (std::atoi(window) > 0) pair_window = std::clamp(std::atoi(window), 8, 8192);
        const size_t pair_bytes = RoutePairs::bytes(pair_window);
        if(pair_gain && env_flag("SLAVE_Q4_PAIR_POOL") && pin_layers>=0)
            pair_table.allocate(pair_bytes * std::count_if(capacities.begin(),capacities.end(),[&](int value){return value<total;}));
        size_t pair_index=0;
        if (pin_layers >= 0) {
            size_t pinned = 0;
            std::vector<std::pair<const void *,size_t>> tensors;
            const auto &names = *m.architecture.routed;
            if (cap < total)
                for (int i = pin_layers; i < n_layers; ++i)
                    for (auto name : {names.gate, names.up, names.down}) {
                        const auto *t = m.get(m.layer_name(i,name));
                        const auto bytes = ggml_nbytes(t);
                        pinned += bytes;
                        tensors.emplace_back(t->data,bytes);
                    }
            pack_budget = pack_budget > pinned ? pack_budget - pinned : 0;
            if (env_flag("SLAVE_REGISTER_GGUF", mixed_iq_cache)) {
                registered.pin(tensors);
                std::fprintf(stderr,"mapped_expert_registration_bytes=%zu expert_tensor_bytes=%zu\n",
                             registered.bytes(),pinned);
            }
        }
        for (int i = 0; i < n_layers; ++i) {
            auto l = std::make_unique<Layer>();
            const int slots = capacities[i];
            const bool dynamic = pin_layers >= 0 && slots < total;
            const auto &names = *m.architecture.routed;
            int down_slots=slots;
            const char *delta=std::getenv("SLAVE_Q4_DOWN_CACHE_DELTA");
            if (delta && dynamic && mixed_iq_cache && total==256 && !fuse_gate_fill &&
                !direct_limit && !split_gate_copies && !partial_prediction &&
                (m.get(m.layer_name(i,names.gate))->type!=GGML_TYPE_IQ2_S)) {
                // Every GPU job in a single batch must have a down slot before
                // any of its projections start. Larger prefills may use more.
                const int required=int(std::min<int64_t>(slots,int64_t(rows)*top));
                down_slots=std::clamp(slots+std::clamp(std::atoi(delta),-128,128),required,total);
                DownCache initial{};
                for(int e=0;e<total;++e) initial.slots[e]=e<down_slots?e:-1;
                l->down_cache.allocate(1);
                require_cuda(cudaMemcpy(l->down_cache.ptr,&initial,sizeof(initial),cudaMemcpyHostToDevice));
                if (demand.stream && env_flag("SLAVE_Q4_DOWN_OVERLAP"))
                    require_cuda(cudaEventCreateWithFlags(&l->gate_ready,cudaEventDisableTiming));
                if(!down_jobs.ptr) down_jobs.allocate(size_t(rows)*top);
            }
            auto bind = [&](Matrix &matrix, const char *name, int in, int out) {
                auto *t = m.get(m.layer_name(i, name));
                if (t->ne[0] != in || t->ne[1] != out || t->ne[2] != total)
                    throw std::runtime_error("Inconsistent expert dimensions");
                const int index=&matrix==&l->gate?0:(&matrix==&l->up?1:2);
                matrix.init(t, &matrix==&l->down ? down_slots : slots,cache_addresses[i][index]);
                if (dynamic) matrix.pin(registered);
                if (slots < total)
                    matrix.packed = pack_experts(*t, pool, pack_budget);
                if ((matrix.packed || dynamic) && !matrix.mapped_alias)
                    discard_mapped_pages(*t);
            };
            bind(l->gate, names.gate, width, inner);
            bind(l->up, names.up, width, inner);
            bind(l->down, names.down, inner, width);
            if ((dynamic || std::getenv("SLAVE_PAPER_VNNI")) && !std::getenv("SLAVE_DISABLE_EXPERT_VNNI"))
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
                if (prediction_gain > 0) {
                    size_t count = size_t(regression_rate > 0 ? 13 : 9) * total;
                    l->calibration.allocate(count);
                    require_cuda(cudaMemset(l->calibration.ptr, 0, count * sizeof(float)));
                }
                if (total == 256 && history_capacity) {
                    l->history_values.allocate((2*history_capacity+8)*total);
                    l->history_counts.allocate(2 + (history_tokens ? history_capacity + 8 : 0));
                    require_cuda(cudaMemset(l->history_counts.ptr,0,2*sizeof(int)));
                    l->history = {l->history_values.ptr, l->history_values.ptr+history_capacity*total,
                                  l->history_values.ptr+2*history_capacity*total, l->history_counts.ptr, history_capacity};
                    if (history_tokens) {
                        l->history.tokens = l->history_counts.ptr + 2;
                        l->history.pending_tokens = l->history.tokens + history_capacity;
                    }
                }
                const bool track_fills = fuse_gate_fill || split_gate_copies;
                l->policy.allocate(3 * total + 2 + (track_fills ? total : 0));
                require_cuda(cudaMemset(l->policy.ptr, 0, (3 * total + 2) * sizeof(int)));
                l->copies.allocate(slots);
                if (copy_counts.ptr) {
                    l->prefetched.allocate(total);
                    require_cuda(cudaMemset(l->prefetched.ptr, 0, total * sizeof(int)));
                }
                if (std::getenv("SLAVE_COMMITTED_CACHE")) {
                    l->vote_history.allocate(3 * total);
                    require_cuda(cudaMemset(l->vote_history.ptr, 0, total*sizeof(int)));
                }
                l->cache = {l->map.ptr, l->policy.ptr, l->policy.ptr + total, l->policy.ptr + 2 * total,
                            l->policy.ptr + 3 * total, l->policy.ptr + 3 * total + 1,
                            track_fills ? l->policy.ptr + 3 * total + 2 : nullptr, l->copies.ptr,
                            copy_counts.ptr ? copy_counts.ptr + 5 * i : nullptr, l->vote_history.ptr, l->prefetched.ptr};
                if (partial_prediction) {
                    l->deferred.allocate(total+1);
                    l->completions.allocate(total);
                    require_cuda(cudaMemset(l->deferred.ptr,0,(total+1)*sizeof(int)));
                    l->cache.deferred = l->deferred.ptr;
                    l->cache.deferred_count = l->deferred.ptr + total;
                    l->cache.completions = l->completions.ptr;
                    if (auto *keep = std::getenv("SLAVE_Q4_PREFETCH_FULL"))
                        l->cache.full_predictions = std::clamp(std::atoi(keep),0,prefetch_budget);
                }
                if (pair_gain) {
                    if (pair_table.ptr) l->route_pair_bytes.borrow(pair_table.ptr + pair_index++ * pair_bytes);
                    else l->route_pair_bytes.allocate(pair_bytes);
                    l->route_pairs = reinterpret_cast<RoutePairs *>(l->route_pair_bytes.ptr);
                    require_cuda(cudaMemset(l->route_pairs, 0, pair_bytes));
                    if (pair_window)
                        require_cuda(cudaMemcpy(&l->route_pairs->window, &pair_window, sizeof(pair_window), cudaMemcpyHostToDevice));
                    l->cache.pairs = l->route_pairs;
                }
                if (const char *choice=std::getenv("SLAVE_Q4_LEARN_CPU");
                    choice && mixed_iq_cache && mapped_cpu_parts && cpu_cap && std::atoi(choice)>0) {
                    auto &history = std::atoi(choice)==2 ? latency_by_type[{l->gate.t->type,l->down.t->type}] : l->latency;
                    if (!history.ptr) {
                        history.allocate(1);
                        require_cuda(cudaMemset(history.ptr,0,sizeof(RouteLatency)));
                    }
                    l->trial.allocate(1);
                    l->cache.latency=history.ptr;
                    l->cache.trial=l->trial.ptr;
                }
                if (const char *limit = std::getenv("SLAVE_PREFETCH_PROBATION"); total == 256 && limit && std::atoi(limit) > 0) {
                    l->probation.allocate(total);
                    require_cuda(cudaMemset(l->probation.ptr,0,total*sizeof(int)));
                    l->cache.probation = l->probation.ptr;
                    l->cache.probation_limit = std::clamp(std::atoi(limit),1,slots);
                }
                if (const char *weight = std::getenv("SLAVE_CACHE_LONG_FREQ"); mixed_iq_cache && weight) {
                    l->cache.frequency_weight = std::clamp(std::atoi(weight),0,32);
                    if (const char *threshold = std::getenv("SLAVE_CACHE_PROMOTION"))
                        l->cache.promotion_threshold = std::clamp(std::atoi(threshold),0,512);
                    if (l->cache.frequency_weight || l->cache.promotion_threshold) {
                        l->route_frequency.allocate(total);
                        require_cuda(cudaMemset(l->route_frequency.ptr,0,total*sizeof(int)));
                        l->cache.route_frequency = l->route_frequency.ptr;
                    }
                }
                if (total == 256 && env_flag("SLAVE_LEARN_PREFETCH")) {
                    l->reliability.allocate(5*total);
                    require_cuda(cudaMemset(l->reliability.ptr,0,5*total*sizeof(int)));
                    l->cache.reliability = l->reliability.ptr;
                }
                if (cpu_cap && adaptive_us) {
                    const int initial[]{cpu_cap,0};
                    l->adaptive.allocate(2);
                    require_cuda(cudaMemcpy(l->adaptive.ptr,initial,sizeof(initial),cudaMemcpyHostToDevice));
                    l->cache.adaptive = l->adaptive.ptr;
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
            signal.ptr->live_rows = signal.ptr->committed_rows = INT_MAX;
            needs_cpu.allocate(1);
            if (mapped_cpu_parts && resident && resident_ids.ptr)
                mapped_parts.allocate(size_t(std::min(rows,16)) * top * width);
            if (mixed_iq_cache && mapped_parts.ptr && width == 2048 && inner == 512 &&
                env_flag("SLAVE_Q4_COLD_DOWN")) {
                const size_t cold_jobs = size_t(std::min(rows,4)) * top;
                cold_mid.allocate(cold_jobs * mid_stride);
                cold_parts.allocate(cold_jobs * width);
            }
            if ((gate_blocks || direct_limit || cached_down || std::getenv("SLAVE_GATE_GROUPS")) && IqExpertKernel::supports_weights(width, inner, top))
                route_groups.allocate(1);
            if (std::getenv("SLAVE_PACK_MAILBOX") && width % 256 == 0)
                mapped_q8.allocate(size_t(std::min(rows, 16)) * (width / 256));
            dispatcher = std::thread([this] { dispatch(); });
        }
    }
    void reserve_rows(int rows, bool trim = false) override {
        if (rows == workspace_rows || (!trim && rows < workspace_rows)) return;
        if (down_jobs.ptr && workspace_rows) down_jobs.replace(size_t(rows) * top);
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
            partial_rows = 128;
            if (const char *tile = std::getenv("SLAVE_EXPERT_TILE_ROWS"))
                partial_rows = std::max(16, std::atoi(tile));
            partial_rows = std::min(rows, partial_rows);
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
        CpuPool::pin_worker(0);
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
    bool uses_mapped_q8(const Work &w) const {
        return mapped_q8.ptr && w.rows <= 16 && w.layer->gate.traits->vec_dot_type == GGML_TYPE_Q8_K;
    }
    bool exports_parts(const Work &w) const {
        return resident && mapped_parts.ptr && w.rows <= 16 && w.layer->dynamic();
    }
    bool uses_cold_down(const Work &w) const {
        return cold_mid.ptr && w.rows <= 4 && w.layer->dynamic() && w.layer->down.t->type == GGML_TYPE_IQ3_S;
    }
    char *quantized_mid(const Work &w, int job) {
        auto *base = uses_cold_down(w) ? cold_mid.ptr : reinterpret_cast<char *>(cpu_qmid.data());
        return base + size_t(job)*mid_stride;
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
            x[t] = self.uses_mapped_q8(w)
                ? static_cast<const void *>(self.mapped_q8.ptr + (j / self.top) * (self.width / 256))
                : static_cast<const void *>(self.cpu_x.data() + (j / self.top) * self.x_stride);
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
                    auto *q = self.quantized_mid(w, batch.jobs[t]);
                    l.down.quantize(mid[t] + begin, q + ggml_row_size(qtype, begin), end - begin);
                }
            }
        }
        if (w.phase == Work::Gate || w.phase == Work::GateRows) return;
        const int begin = self.width * tile / w.tiles, end = self.width * (tile + 1) / w.tiles;
        for (int t = 0; t < n; ++t)
            quantized[t] = self.quantized_mid(w, batch.jobs[t]);
        if (l.raw.down) {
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
        bool gpu_down;
        struct alignas(64) Counters {
            std::atomic<int> done{0}, next_down{0};
            std::atomic<int> gate_parts[2]{};
        };
        Counters group[32];
        std::atomic<int> next_gate{0}, unfinished;
        std::atomic<uint32_t> ready{0};
        std::atomic<bool> failed{false};

        CpuPipeline(Work source, int count, int gate_tiles, int down_tiles)
            : gate(source), down(source), groups(count), gpu_down(source.owner->uses_cold_down(source)), unfinished(count) {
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
                            down.quantize(owner.cpu_mid.data() + size_t(index)*owner.inner + part*256,
                                owner.quantized_mid(p.gate,index) + ggml_row_size(down.traits->vec_dot_type,part*256),256);
                        }
                    }
                    if (p.group[g].done.fetch_add(1, std::memory_order_acq_rel) + 1 == 2) {
                        if (!p.gpu_down) p.ready.fetch_or(uint32_t(1) << g, std::memory_order_release);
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
                if (pack && !s.uses_mapped_q8(w))
                    w.layer->gate.quantize(s.input.ptr + size_t(i) * s.width, s.cpu_x.data() + i * s.x_stride,
                                           s.width);
            }
            s.cpu_jobs += s.jobs.size();
            s.gpu_jobs += size_t(rows) * s.top - s.jobs.size();
            std::sort(s.batches.begin(), s.batches.end(),
                      [](const Batch &a, const Batch &b) { return a.count > b.count; });
            const int groups = int(s.batches.size());
            const bool tail = s.split_cpu_tail && groups > s.cpu_threads && groups % s.cpu_threads;
            const bool gpu_down = s.uses_cold_down(w);
            if (groups && (gpu_down || (s.pipeline_min_groups && groups >= s.pipeline_min_groups)) && groups <= 32 && w.rows <= 8 &&
                s.inner == 512 && ggml_blck_size(w.layer->down.traits->vec_dot_type) == 256) {
                const int tiles = gpu_down ? 8 : s.pipeline_gate_tiles;
                CpuPipeline pipeline(w, groups, tiles, std::max(4,tiles));
                s.pool.run(std::min(s.cpu_threads, tiles * groups), run_pipeline_worker, &pipeline);
            } else if (groups > 0 && (groups <= s.cpu_threads / 2 || tail) && w.rows <= 16) {
                Work part = w;
                const int tiles = tail ? 2 : s.cpu_threads / groups;
                const int blocks = s.inner / int(ggml_blck_size(w.layer->down.traits->vec_dot_type));
                const bool by_row = s.split_gate_rows && tiles > blocks && s.inner % 8 == 0;
                part.phase = by_row ? Work::GateRows : Work::Gate;
                part.tiles = std::min(tiles, by_row ? s.inner / 8 : blocks);
                s.pool.run(groups * part.tiles, one, &part);
                if (by_row) {
                    for (int j : s.jobs)
                        w.layer->down.quantize(s.cpu_mid.data() + size_t(j) * s.inner,
                                               s.quantized_mid(w,j), s.inner);
                }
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
                    const float *raw = nullptr) {
        const int cpu = rows <= 8 ? (prediction ? predicted_cpu_cap : cpu_cap) : 0;
        const size_t shared = size_t(l.cache.vote_history ? 5 : 4) * total * sizeof(int);
        auto layer_policy = policy;
        if (layer_policy.overlap_us)
            layer_policy.copy_us = int((l.gate.t->nb[2] + l.up.t->nb[2] + l.down.t->nb[2] + 6500) / 13000);
        plan_expert_copies<<<1, total, shared, stream>>>(l.cache, routes, rows, top, total, prefetch_budget,
            prediction, cpu, layer_policy, &signal.alias->committed_rows, raw);
        if (l.down_cache.ptr && (!prediction || down_ahead)) {
            if (routes)
                plan_down_cache<<<1,256,0,stream>>>(l.down_cache.ptr,l.map.ptr,routes,rows*top,down_jobs.ptr,
                                                    prediction ? down_ahead : -1);
            else require_cuda(cudaMemsetAsync(&l.down_cache.ptr->count,0,sizeof(int),stream));
        }
    }
    void load_cache(Layer &l, cudaStream_t stream, bool down_only = false, bool predicted = false) {
        const int copy_blocks = predicted ? prefetch_blocks : demand_blocks;
        if (l.down_cache.ptr) {
            load_gate_cache<<<copy_blocks,256,0,stream>>>(l.cache,l.gate.bank(),l.up.bank());
            if (!predicted && l.gate_ready && stream==demand.stream)
                require_cuda(cudaEventRecord(l.gate_ready,stream));
            if (!predicted || down_ahead)
                load_independent_down<<<copy_blocks,256,0,stream>>>(l.down_cache.ptr,l.down.bank());
        } else if (partial_prediction) {
            load_partial_predictions<<<copy_blocks,256,0,stream>>>(l.cache,l.gate.bank(),l.up.bank(),
                l.down.bank(),predicted,partial_prediction==1);
        } else if (copy_burst) {
            auto issue = [&]<int N>() {
                if (copy_stream & 1)
                    stream_expert_copies<N,true><<<copy_blocks,128,0,stream>>>(l.cache,l.gate.bank(),l.up.bank(),l.down.bank(),down_only,copy_stream&2);
                else
                    stream_expert_copies<N,false><<<copy_blocks,128,0,stream>>>(l.cache,l.gate.bank(),l.up.bank(),l.down.bank(),down_only,copy_stream&2);
            };
            if (copy_burst == 4) issue.template operator()<4>();
            else if (copy_burst == 8) issue.template operator()<8>();
            else issue.template operator()<16>();
        } else if (bulk_tile) {
            auto issue = [&]<int N>() {
                if (bulk_stages == 4 && N <= 8192)
                    pipeline_expert_copies<N <= 8192 ? N : 8192,4><<<copy_blocks,32,0,stream>>>(l.cache,l.gate.bank(),l.up.bank(),l.down.bank(),down_only);
                else if (bulk_stages >= 2)
                    pipeline_expert_copies<N,2><<<copy_blocks,32,0,stream>>>(l.cache,l.gate.bank(),l.up.bank(),l.down.bank(),down_only);
                else
                    load_bulk_experts<N><<<copy_blocks,32,0,stream>>>(l.cache,l.gate.bank(),l.up.bank(),l.down.bank(),down_only);
            };
            if (bulk_tile == 4096) issue.template operator()<4096>();
            else if (bulk_tile == 8192) issue.template operator()<8192>();
            else issue.template operator()<16384>();
        } else if (blocks_per_expert) {
            const int blocks = std::min(blocks_per_expert, copy_blocks);
            const int groups = std::max(1, copy_blocks / blocks);
            load_parallel_experts<<<blocks * groups, 256, 0, stream>>>(
                l.cache, l.gate.bank(), l.up.bank(), l.down.bank(), blocks, down_only);
        } else if (down_only) load_down_copies<<<copy_blocks, 256, 0, stream>>>(l.cache, l.down.bank());
        else load_expert_copies<<<copy_blocks, 256, 0, stream>>>(l.cache, l.gate.bank(), l.up.bank(), l.down.bank());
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
             (fused_k_down && (down == GGML_TYPE_Q6_K || down == GGML_TYPE_Q4_K)));
    }
    bool down_only(const Work &w) const {
        return w.layer->dynamic() && fuse_gate_fill && (w.rows == 3 || w.rows == 4) &&
            (has_iq2(w) || (packed_mixed_gate && parallel_mixed(w)));
    }
    bool supports_direct(const Work &w) const {
        const auto down = w.layer->down.t->type;
        return direct_limit && w.layer->dynamic() && w.rows >= 3 && w.rows <= 4 &&
            (has_iq2(w) || (packed_mixed_gate && parallel_mixed(w) &&
                (down == GGML_TYPE_IQ3_S || down == GGML_TYPE_IQ4_XS)));
    }
    void publish(Work &w, const float *x, const int *routes, const float *gates, cudaStream_t stream) {
        auto &l = *w.layer;
        publish_cpu_routes<<<1, 256, 0, stream>>>(signal.alias, w.index, w.rows, width, top,
            x, routes, gates, l.map.ptr, l.dynamic(), input.alias, ids.alias, weights.alias,
            resident_ids.ptr, needs_cpu.ptr, uses_mapped_q8(w) ? mapped_q8.alias : nullptr,
            w.rows <= 4 ? route_groups.ptr : nullptr, supports_direct(w) ? direct_limit : 0, total,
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
        s.load_cache(l, s.demand.stream, s.down_only(w));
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
        const bool packed_iq2 = s.has_iq2(w), fused_fill = s.down_only(w);
        const bool late_down = s.overlap_down && s.demand.stream && fused_fill;
        const bool branch_demand = (s.parallel_demand || s.split_gate_copies) && s.demand.stream && s.resident_branch.stream &&
                                   (packed_iq2 || s.parallel_mixed(w)) && rows <= 4 && l.dynamic() && !late_down;
        const bool partial_gate = packed_iq2 && branch_demand && s.split_gate_copies && rows >= 3 && !fused_fill && !s.supports_direct(w);
        if (!staged && l.dynamic()) {
            if (late_down || branch_demand) {
                require_cuda(cudaEventRecord(s.demand.ready, stream));
                require_cuda(cudaStreamWaitEvent(s.demand.stream, s.demand.ready, 0));
                s.load_cache(l, s.demand.stream, fused_fill);
                require_cuda(cudaEventRecord(s.demand.done, s.demand.stream));
            } else s.load_cache(l, stream, fused_fill);
        }
        if (t->src[3]) {
            auto &next = *s.layers[w.index + s.lookahead];
            const bool raw = t->src[3]->type == GGML_TYPE_F32;
            s.plan_cache(next, raw ? nullptr : static_cast<const int *>(t->src[3]->data), rows, true, stream,
                         raw ? static_cast<const float *>(t->src[3]->data) : nullptr);
            require_cuda(cudaEventRecord(s.transfer.ready, stream));
            require_cuda(cudaStreamWaitEvent(s.transfer.stream, s.transfer.ready, 0));
            if (branch_demand && s.ordered_prefetch)
                require_cuda(cudaStreamWaitEvent(s.transfer.stream,s.demand.done,0));
            s.load_cache(next, s.transfer.stream, false, true);
            require_cuda(cudaEventRecord(next.ready, s.transfer.stream));
        }
        if (staged && !late_down && !branch_demand) require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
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
                    if (branch_demand && !partial_gate) require_cuda(cudaStreamWaitEvent(expert_stream,s.demand.done,0));
                }
                IqExpertWeights iq{l.gate.gpu.ptr, l.up.gpu.ptr, l.down.gpu.ptr, l.down.t->type == GGML_TYPE_IQ4_XS};
                IqExpertFill fill{};
                if (fused_fill)
                    fill = {l.cache.fill_from, l.gate.bank().host, l.up.bank().host, l.gate.bank().device, l.up.bank().device};
                if (rows <= 4) fill.groups = s.route_groups.ptr;
                if (s.cached_down) fill.down_partial = s.partial.ptr;
                fill.async_stage = s.async_gate;
                fill.fused_output = s.fuse_gate_q8;
                fill.single_voter = s.single_gate;
                fill.persistent_blocks = s.gate_blocks;
                fill.tile_rows = s.gate_rows;
                fill.down_ready = late_down ? s.demand.done : nullptr;
                if (s.supports_direct(w)) {
                    if (s.direct_limit > 0) fill.down_partial = s.partial.ptr;
                    fill.host_slot_base = s.total;
                    fill.gate_source = l.gate.bank().host;
                    fill.up_source = l.up.bank().host;
                    fill.down_source = l.down.bank().host;
                }
                require_cuda(run_iq_experts(iq, x, s.resident_ids.ptr, concurrent ? s.resident_weights.ptr : weights,
                                            rows, output, s.iq_scratch.ptr, iq_expert_scratch_bytes(rows),
                                              expert_stream, nullptr, concurrent ? s.gpu_x.ptr : nullptr, true, fill,
                                              partial_gate ? IqGateWait{l.cache.fill_from,s.demand.done} : IqGateWait{}));
                if (concurrent) require_cuda(cudaEventRecord(s.resident_branch.done, expert_stream));
                return;
            }
            pack_rows<<<dim3((s.width + 127) / 128, rows), 128, 0, stream>>>(x, s.gpu_x.ptr, s.width,
                                                                             nullptr, nullptr);
            const bool parallel = s.parallel_mixed(w);
            if (parallel) {
                require_cuda(cudaEventRecord(s.resident_branch.ready, stream));
                stream = s.resident_branch.stream;
                require_cuda(cudaStreamWaitEvent(stream, s.resident_branch.ready, 0));
                if (branch_demand) require_cuda(cudaStreamWaitEvent(stream, l.gate_ready ? l.gate_ready : s.demand.done, 0));
                weights = s.resident_weights.ptr;
            }
            const auto gate_type = l.gate.t->type;
            const bool cached_shape = s.mixed_iq_cache && s.iq_scratch.ptr && rows <= (s.wide_mixed_gate ? 8 : 4);
            IqExpertFill fill{};
            if (fused_fill)
                fill = {l.cache.fill_from, l.gate.bank().host, l.up.bank().host, l.gate.bank().device, l.up.bank().device};
            if (rows <= 4 && s.signal.ptr) fill.groups = s.route_groups.ptr;
            if (s.supports_direct(w)) {
                fill.host_slot_base = s.total;
                fill.gate_source = l.gate.bank().host;
                fill.up_source = l.up.bank().host;
                fill.down_source = l.down.bank().host;
            }
            bool packed_mid = false;
            if (cached_shape && gate_type == l.up.t->type &&
                (gate_type == GGML_TYPE_IQ2_S || gate_type == GGML_TYPE_IQ3_S || gate_type == GGML_TYPE_IQ3_XXS || gate_type == GGML_TYPE_IQ4_XS)) {
                const auto format = gate_type == GGML_TYPE_IQ2_S ? IqGateFormat::iq2_s :
                    gate_type == GGML_TYPE_IQ3_S ? IqGateFormat::iq3_s :
                    gate_type == GGML_TYPE_IQ4_XS ? IqGateFormat::iq4_xs : IqGateFormat::iq3_xxs;
                packed_mid = s.packed_mixed_gate;
                for (int first = 0; first < rows; first += 4) {
                    const int job = first * s.top;
                    require_cuda(run_cached_gate(format, l.gate.gpu.ptr, l.up.gpu.ptr, s.gpu_x.ptr + first*(s.width/32),
                                                 s.resident_ids.ptr + job, std::min(4,rows-first),
                                                 s.mid.ptr + job*s.inner, stream,
                                                 packed_mid ? s.gpu_mid.ptr + job*(s.inner/32) : nullptr,
                                                  fill));
                }
            } else {
                gpu_gate_up<<<dim3((s.inner + 3) / 4, count), 128, 0, stream>>>(
                    l.gate.view(), l.up.view(), s.gpu_x.ptr, ids, s.top, l.map.ptr, s.mid.ptr);
            }
            if (!packed_mid) pack_rows<<<dim3((s.inner + 127) / 128, count), 128, 0, stream>>>(s.mid.ptr, s.gpu_mid.ptr,
                                                                              s.inner, parallel ? s.resident_ids.ptr : ids, parallel ? nullptr : l.map.ptr);
            if (late_down || (branch_demand && l.gate_ready)) require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
            const int *down_ids=l.down_cache.ptr ? s.down_jobs.ptr : s.resident_ids.ptr;
            if (cached_shape && (l.down.t->type == GGML_TYPE_IQ3_S || l.down.t->type == GGML_TYPE_IQ4_XS)) {
                require_cuda(run_cached_down(l.down.t->type == GGML_TYPE_IQ4_XS, l.down.gpu.ptr, s.gpu_mid.ptr,
                                              down_ids, weights, rows, output, stream, fill));
                if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                return;
            }
            if (s.fused_k_down && s.resident_ids.ptr && rows <= 8 && s.top == 8 && s.width % 4 == 0) {
                const dim3 grid(s.width/4, rows);
                if (l.down.t->type == GGML_TYPE_Q6_K) {
                    down_eight<QI6_K,1,vec_dot_q6_K_q8_1><<<grid,256,0,stream>>>(
                        l.down.view(),s.gpu_mid.ptr,down_ids,weights,output);
                    require_cuda(cudaPeekAtLastError());
                    if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                    return;
                }
                if (l.down.t->type == GGML_TYPE_Q4_K) {
                    down_eight<QI4_K,2,vec_dot_q4_K_q8_1><<<grid,256,0,stream>>>(
                        l.down.view(),s.gpu_mid.ptr,down_ids,weights,output);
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
                    ids + job, weights + job, l.down_cache.ptr ? l.down_cache.ptr->active : l.map.ptr, s.partial.ptr);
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
        if (signaled) {
            const auto *work = static_cast<const Work *>(slave_cuda_op(t->src[0]).context);
            wait_for_cpu<<<1, 1, 0, stream>>>(s.signal.alias, s.needs_cpu.ptr,
                work->layer->adaptive.ptr, s.cpu_cap, 1000ull * s.adaptive_us);
        }
        else
            require_cuda(cudaStreamWaitEvent(stream, s.branch.done, 0));
        if (s.resident_branch.stream && t->ne[1] <= 4) {
            const auto *work = static_cast<const Work *>(slave_cuda_op(t->src[0]).context);
            if (s.has_iq2(*work) || s.parallel_mixed(*work))
                require_cuda(cudaStreamWaitEvent(stream, s.resident_branch.done, 0));
        }
        if (t->src[0]->src[3] && !(t->src[0]->op_params[7] & JoinAtConsumer)) {
            const auto *work = static_cast<const Work *>(slave_cuda_op(t->src[0]).context);
            require_cuda(cudaStreamWaitEvent(stream, s.layers[work->index + s.lookahead]->ready, 0));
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
            const float *parts = s.mapped_parts.alias;
            if (s.uses_cold_down(work)) {
                const auto bank = work.layer->down.bank();
                cold_iq3_down<<<dim3(s.width/8, work.rows*s.top),256,0,stream>>>(
                    reinterpret_cast<const block_iq3_s *>(bank.host), s.cold_mid.alias, s.mid_stride,
                    s.ids.alias, s.weights.alias, s.resident_ids.ptr, s.needs_cpu.ptr, s.signal.alias,
                    s.width, s.top, s.cold_parts.ptr);
                parts = s.cold_parts.ptr;
            }
            join_mapped_parts<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data), parts,
                static_cast<const float *>(t->src[1]->data), s.resident_ids.ptr, s.needs_cpu.ptr,
                s.signal.alias, s.width, s.top, static_cast<float *>(t->data),
                t->src[2] ? static_cast<const float *>(t->src[2]->data) : nullptr,
                t->src[2] ? int(t->src[2]->nb[1]/sizeof(float)) : 0,
                work.rows <= 4 ? work.layer->cache.latency : nullptr,work.layer->cache.trial);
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
    int prediction_distance() const override { return lookahead; }
    bool ranks_predictions(int rows) const override {
        return !down_ahead && (fused_prediction || policy.probability_temperature > 0.f) && total == 256 && top == 8 && rows <= 8;
    }
    bool predicts_before_attention() const override { return boundary_prediction && transfer.stream; }
    static void pre_attention_gpu(Tensor *t, cudaStream_t stream, void *context) {
        auto &w = *static_cast<Work *>(context);
        auto &s = *w.owner;
        const bool raw = t->src[0]->type == GGML_TYPE_F32;
        s.plan_cache(*w.layer, raw ? nullptr : static_cast<const int *>(t->src[0]->data), w.rows, true,
                     stream, raw ? static_cast<const float *>(t->src[0]->data) : nullptr);
        require_cuda(cudaEventRecord(s.transfer.ready, stream));
        require_cuda(cudaStreamWaitEvent(s.transfer.stream, s.transfer.ready, 0));
        s.load_cache(*w.layer, s.transfer.stream, false, true);
        require_cuda(cudaEventRecord(w.layer->ready, s.transfer.stream));
        if (!(t->op_params[7] & JoinAtConsumer))
            require_cuda(cudaStreamWaitEvent(stream, w.layer->ready, 0));
    }
    Tensor *prefetch_before_attention(ggml_context *c, int i, Tensor *routes) override {
        const int rows = int(routes->ne[1]);
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *inputs[]{ggml_cont(c, routes)};
        auto *t = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, inputs, 1, misplaced, 1, nullptr);
        slave_cuda_attach(t, pre_attention_gpu, &w);
        return t;
    }
    Tensor *calibrate(ggml_context *c, int i, Tensor *actual, Tensor *prediction, Tensor *tokens, Tensor *routes) override {
        const int rows = int(prediction->ne[1]);
        if (layers[i+lookahead]->route_pairs && rows<=4) {
            auto &w=work.try_emplace({i,rows},Work{this,layers.at(i).get(),rows,i}).first->second;
            Tensor *args[]{routes,prediction};
            auto *out=ggml_custom_4d(c,GGML_TYPE_F32,256,rows,1,1,args,2,misplaced,1,nullptr);
            slave_cuda_attach(out,[](Tensor *t,cudaStream_t stream,void *opaque) {
                const auto &w=*static_cast<Work *>(opaque);
                auto *stats=w.owner->layers[w.index+w.owner->lookahead]->route_pairs;
                forecast_route_pairs<<<w.rows,256,0,stream>>>(stats,static_cast<const int *>(t->src[0]->data),
                    int(t->src[0]->nb[1]/sizeof(int)),static_cast<const float *>(t->src[1]->data),
                    int(t->src[1]->nb[1]/sizeof(float)),w.rows,w.owner->pair_gain,static_cast<float *>(t->data),w.owner->pair_ranking);
                require_cuda(cudaPeekAtLastError());
            },&w);
            return out;
        }
        if (layers[i+lookahead]->history.capacity && rows <= 8) {
            auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
            Tensor *args[]{actual, prediction, history_tokens ? tokens : nullptr};
            auto *out = ggml_custom_4d(c, GGML_TYPE_F32, total, rows, 1, 1, args, args[2] ? 3 : 2, misplaced, 1, nullptr);
            slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *ctx) {
                auto &w = *static_cast<Work *>(ctx);
                auto &s = *w.owner;
                if (w.layer->history.capacity)
                    observe_router<<<1,256,0,stream>>>(w.layer->history, static_cast<const float *>(t->src[0]->data),
                        int(t->src[0]->nb[1]/sizeof(float)), w.rows);
                auto &next = *s.layers[w.index+s.lookahead];
                predict_router<<<w.rows,256,0,stream>>>(next.history,static_cast<const float *>(t->src[1]->data),
                    int(t->src[1]->nb[1]/sizeof(float)), w.rows, s.history_gain, static_cast<float *>(t->data),
                    t->src[2] ? static_cast<const int *>(t->src[2]->data) : nullptr);
                require_cuda(cudaPeekAtLastError());
            }, &w);
            return out;
        }
        if (!layers[i+lookahead]->calibration.ptr || rows > 8) return prediction;
        auto &w = work.try_emplace({i, rows}, Work{this, layers[i].get(), rows, i}).first->second;
        Tensor *args[]{actual, prediction};
        auto *out = ggml_custom_4d(c, GGML_TYPE_F32, total, rows, 1, 1, args, 2, misplaced, 1, nullptr);
        slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *context) {
            auto &w = *static_cast<Work *>(context);
            auto &s = *w.owner;
            calibrate_next_router<<<(s.total + 127) / 128, 128, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data), static_cast<const float *>(t->src[1]->data),
                static_cast<float *>(t->data), w.index >= s.lookahead ? w.layer->calibration.ptr : nullptr,
                s.layers[w.index+s.lookahead]->calibration.ptr,
                s.total, w.rows, int(t->src[0]->nb[1] / sizeof(float)), int(t->src[1]->nb[1] / sizeof(float)), s.prediction_gain,s.regression_rate);
            require_cuda(cudaPeekAtLastError());
        }, &w);
        return out;
    }
    void link_prefetches(ggml_cgraph *graph) override {
        // In a single GPU graph the next layer's attention is independent of its
        // expert transfers. Both ends of the stream fork remain in this capture.
        std::vector<Tensor *> producer(layers.size());
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            auto op = slave_cuda_op(node);
            if (op.launch == pre_attention_gpu) {
                auto *work = static_cast<Work *>(op.context);
                producer.at(work->index) = node;
                continue;
            }
            if (op.launch != start_gpu) continue;
            auto *work = static_cast<Work *>(op.context);
            if (auto *previous = producer[work->index]) {
                previous->op_params[7] |= JoinAtConsumer;
                auto *consumer = node->src[4] ? node->src[4] : node;
                consumer->op_params[7] |= WaitForProducer;
                producer[work->index] = nullptr;
            }
            if (node->src[3]) producer.at(work->index + lookahead) = node;
        }
    }
    Tensor *stage(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight) override {
        const int rows = int(x->ne[1]);
        if (!early_demand || !demand.stream || rows > 8 || !layers.at(i)->dynamic()) return nullptr;
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[]{ggml_cont(c, x), ggml_cont(c, expert), ggml_cont(c, weight)};
        auto *t = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, misplaced, 1, nullptr);
        slave_cuda_attach(t, stage_gpu, &w);
        return t;
    }
    Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight,
                            Tensor *prediction, Tensor *staged) override {
        int rows = int(x->ne[1]);
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[] = {ggml_cont(c, x), ggml_cont(c, expert), ggml_cont(c, weight),
                          prediction ? ggml_cont(c, prediction) : nullptr, staged};
        auto *t = ggml_custom_4d(c, GGML_TYPE_F32, width, rows, 1, 1, args, staged ? 5 : prediction ? 4 : 3,
                                 misplaced, 1, nullptr);
        slave_cuda_attach(t, start_gpu, &w);
        return t;
    }
    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override {
        Tensor *gate = nullptr;
        if (mixed_iq_cache && resident && mapped_parts.ptr && resident_ids.ptr && signal.ptr && routed->ne[1] <= 16 &&
            env_flag("SLAVE_Q4_SHARED_JOIN") && shared->op == GGML_OP_MUL && ggml_is_contiguous(shared->src[0]) &&
            shared->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(shared->src[1]) == GGML_UNARY_OP_SIGMOID) {
            auto *scalar = shared->src[1]->src[0];
            if (scalar->type == GGML_TYPE_F32 && scalar->ne[0] == 1 && scalar->ne[1] == routed->ne[1]) {
                gate = scalar;
                shared = shared->src[0];
            }
        }
        Tensor *args[] = {routed, shared, gate};
        auto *t =
            ggml_custom_4d(c, GGML_TYPE_F32, width, routed->ne[1], 1, 1, args, gate ? 3 : 2, misplaced, 1, nullptr);
        slave_cuda_attach(t, finish_gpu, this);
        return t;
    }
    bool four_row_router() const override { return router_four; }
    void check() const override {
        active.store(false);
        if (signal.ptr && signal.ptr->timed_out)
            throw std::runtime_error("CPU expert dispatch timed out");
        if (failed.load())
            throw std::runtime_error("CPU expert task failed");
    }
    void commit_rows(int count) override {
        if (signal.ptr) signal.ptr->committed_rows = count;
    }
    void live_rows(int count) override {
        live.store(count, std::memory_order_release);
        if (signal.ptr) signal.ptr->live_rows = count;
    }
    void decode_begin() override {
        if (!copy_counts.ptr) return;
        decode_counts.resize(5 * layers.size());
        previous_down_copies.assign(2*layers.size(),0);
        for(size_t i=0;i<layers.size();++i) if(layers[i]->down_cache.ptr)
            require_cuda(cudaMemcpy(&previous_down_copies[2*i],layers[i]->down_cache.ptr->copies,2*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
        require_cuda(cudaMemcpy(decode_counts.data(), copy_counts.ptr, decode_counts.size() * sizeof(decode_counts[0]),
                                cudaMemcpyDeviceToHost));
    }
    void stats(slave_result &r) const override {
        if (!decode_counts.empty()) {
            std::vector<unsigned long long> counts(decode_counts.size());
            require_cuda(cudaMemcpy(counts.data(), copy_counts.ptr, counts.size() * sizeof(counts[0]),
                                    cudaMemcpyDeviceToHost));
            unsigned long long bytes[2]{}, loads[3]{};
            for (size_t i = 0; i < layers.size(); ++i) {
                const auto &l = *layers[i];
                const auto size = l.gate.t->nb[2] + l.up.t->nb[2] + l.down.t->nb[2];
                for (int j = 0; j < 3; ++j) {
                    auto delta = counts[5*i+j] - decode_counts[5*i+j];
                    loads[j] += delta;
                    if (j < 2) bytes[j] += delta * size;
                }
                if (partial_prediction) {
                    const auto missing = partial_prediction == 1 ? l.down.t->nb[2] : size - l.down.t->nb[2];
                    bytes[1] -= (counts[5*i+3] - decode_counts[5*i+3]) * missing;
                    bytes[0] += (counts[5*i+4] - decode_counts[5*i+4]) * missing;
                }
                if (l.down_cache.ptr) {
                    unsigned long long current[2];
                    require_cuda(cudaMemcpy(current,l.down_cache.ptr->copies,sizeof(current),cudaMemcpyDeviceToHost));
                    const size_t stride=l.down.t->nb[2];
                    bytes[0]-=(counts[5*i]-decode_counts[5*i])*stride;
                    bytes[1]-=(counts[5*i+1]-decode_counts[5*i+1])*stride;
                    for(int j=0;j<2;++j) bytes[j]+=(current[j]-previous_down_copies[2*i+j])*stride;
                }
            }
            std::fprintf(stderr, "decode_cache_demand=%llu prefetch=%llu useful_prefetch=%llu demand_bytes=%llu prefetch_bytes=%llu\n",
                         loads[0], loads[1], loads[2], bytes[0], bytes[1]);
            decode_counts.clear();
        }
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
                require_cuda(cudaMemcpy(l.lookup.data(), l.map.ptr, total*sizeof(int), cudaMemcpyDeviceToHost));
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
                        if(l.down_cache.ptr && m==&l.down) continue;
                        size_t stride = m->t->nb[2];
                        require_cuda(cudaMemcpy(m->gpu.ptr + slot * stride, m->host_expert(next[slot]),
                                                stride, cudaMemcpyHostToDevice));
                    }
                }
            require_cuda(cudaMemcpy(l.map.ptr, map.data(), total * sizeof(int), cudaMemcpyHostToDevice));
            if (l.prefetched.ptr) require_cuda(cudaMemset(l.prefetched.ptr, 0, total*sizeof(int)));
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
