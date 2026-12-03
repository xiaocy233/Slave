#include "experts.hpp"
#include "backend/cpu/packed_experts.hpp"
#include "backend/cuda/dispatch.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "ggml-cpu.h"
#include "vecdotq.cuh"
#include <atomic>
#include <climits>
#include <cmath>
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
    Storage() = default;
    Storage(const Storage &) = delete;
    void allocate(size_t n) {
        if (!n)
            return;
        if constexpr (Host) {
            require_cuda(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocMapped));
            require_cuda(cudaHostGetDevicePointer(&alias, ptr, 0));
        } else
            require_cuda(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~Storage() {
        if (ptr) {
            if constexpr (Host)
                cudaFreeHost(ptr);
            else
                cudaFree(ptr);
        }
    }
};
__global__ void export_routes(const float *x, const int *ids, const float *weights, float *host_x,
                              int *host_ids, float *host_weights, int elements, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        host_x[i] = x[i];
    if (i < count) {
        host_ids[i] = ids[i];
        host_weights[i] = weights[i];
    }
}
__global__ void pack_rows(const float *x, block_q8_1 *packed, int width, const int *ids,
                          const int *slots) {
    const int row = blockIdx.y;
    if (ids && slots[ids[row]] < 0)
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
__global__ void join_results(const float *resident, const float *cpu, const float *shared, float *dst,
                             int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = ((resident ? resident[i] : 0.f) + cpu[i]) + shared[i];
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
struct Matrix {
    Tensor *t = nullptr;
    std::unique_ptr<PackedExperts> packed;
    Storage<char> gpu;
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
                t->type != GGML_TYPE_Q5_K && t->type != GGML_TYPE_Q5_1 && t->type != GGML_TYPE_Q8_0)
                throw std::runtime_error("Unsupported resident expert quantization");
            gpu.allocate(cap * t->nb[2]);
            require_cuda(cudaMemcpy(gpu.ptr, t->data, cap * t->nb[2], cudaMemcpyHostToDevice));
        }
    }
    MatrixView view() const {
        return {gpu.ptr, t->type, int(t->ne[0]), int(t->ne[1]), t->nb[1], t->nb[2]};
    }
    float row(int expert, int row, const void *x) const {
        float result;
        const char *w = static_cast<const char *>(t->data) + expert * t->nb[2] + row * t->nb[1];
        traits->vec_dot(int(t->ne[0]), &result, 0, w, 0, x, 0, 1);
        return result;
    }
    void multiply(int e, int count, const void *const *x, float *const *y) const {
        if (packed)
            return packed->multiply(e, count, x, y);
        for (int r = 0; r < t->ne[1]; ++r)
            for (int j = 0; j < count; ++j)
                y[j][r] = row(e, r, x[j]);
    }
};
struct Layer {
    Matrix gate, up, down;
    std::vector<int> contents, lookup;
    Storage<int> map;
};
class Split;
struct Work {
    Split *owner;
    Layer *layer;
    int rows, index;
};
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
    CpuPool pool;
    CpuBranch branch;
    std::vector<std::unique_ptr<Layer>> layers;
    std::map<std::pair<int, int>, Work> work;
    Storage<float, true> input, weights, host_sum;
    Storage<float, true> mapped_parts;
    Storage<int, true> live_result;
    Storage<int, true> ids;
    Storage<float> device_sum, mid, partial;
    Storage<block_q8_1> gpu_x, gpu_mid;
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
    Split(const Weights &m, int n_layers, int k, int cap, int threads, int rows)
        : top(k), resident(cap), width(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[0])),
          inner(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[1])),
          total(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[2])), pool(threads) {
        if (width % 32 || inner % 32 || cap < 0 || cap > total)
            throw std::runtime_error("Invalid expert plan");
        require_cuda(cudaSetDevice(0));
        branch.init();
        auto pack_budget = expert_pack_budget();
        for (int i = 0; i < n_layers; ++i) {
            auto l = std::make_unique<Layer>();
            const auto &names = *m.architecture.routed;
            auto bind = [&](Matrix &matrix, const char *name, int in, int out) {
                auto *t = m.get(m.layer_name(i, name));
                if (t->ne[0] != in || t->ne[1] != out || t->ne[2] != total)
                    throw std::runtime_error("Inconsistent expert dimensions");
                matrix.init(t, cap);
                if (cap < total)
                    matrix.packed = pack_experts(*t, pool, pack_budget);
                if (matrix.packed)
                    discard_mapped_pages(*t);
            };
            bind(l->gate, names.gate, width, inner);
            bind(l->up, names.up, width, inner);
            bind(l->down, names.down, inner, width);
            l->lookup.assign(total, -1);
            for (int j = 0; j < cap; ++j) {
                l->contents.push_back(j);
                l->lookup[j] = j;
            }
            if (cap) {
                l->map.allocate(total);
                require_cuda(cudaMemcpy(l->map.ptr, l->lookup.data(), total * sizeof(int),
                                        cudaMemcpyHostToDevice));
            }
            if (l->gate.traits->vec_dot_type != l->up.traits->vec_dot_type)
                throw std::runtime_error("Incompatible expert gate/up activations");
            x_stride = std::max(x_stride, ggml_row_size(l->gate.traits->vec_dot_type, width));
            mid_stride = std::max(mid_stride, ggml_row_size(l->down.traits->vec_dot_type, inner));
            layers.push_back(std::move(l));
        }
        size_t max_jobs = size_t(rows) * top;
        input.allocate(size_t(rows) * width);
        ids.allocate(max_jobs);
        weights.allocate(max_jobs);
        if (cap) {
            host_sum.allocate(size_t(rows) * width);
            device_sum.allocate(size_t(rows) * width);
        } else {
            mapped_parts.allocate(max_jobs * width);
            live_result.allocate(1);
        }
        if (cap) {
            gpu_x.allocate(size_t(rows) * width / 32);
            mid.allocate(max_jobs * inner);
            gpu_mid.allocate(max_jobs * inner / 32);
            partial.allocate(max_jobs * width);
        }
        cpu_mid.resize(max_jobs * inner);
        cpu_gate.resize(max_jobs * inner);
        if (cap)
            cpu_partial.resize(max_jobs * width);
        cpu_x.resize(rows * x_stride);
        cpu_qmid.resize(max_jobs * mid_stride);
        jobs.reserve(max_jobs);
        batches.reserve(max_jobs);
        pending.resize(total);
    }
    static void one(void *context, size_t index) {
        auto &w = *static_cast<Work *>(context);
        auto &self = *w.owner;
        auto &l = *w.layer;
        const auto &batch = self.batches[index];
        const int n = batch.count, expert = self.ids.ptr[batch.jobs[0]];
        const void *x[4], *quantized[4];
        float *gate[4], *mid[4], *out[4];
        for (int t = 0; t < n; ++t) {
            const int j = batch.jobs[t];
            x[t] = self.cpu_x.data() + (j / self.top) * self.x_stride;
            gate[t] = self.cpu_gate.data() + size_t(j) * self.inner;
            mid[t] = self.cpu_mid.data() + size_t(j) * self.inner;
            out[t] =
                (self.resident ? self.cpu_partial.data() : self.mapped_parts.ptr) + size_t(j) * self.width;
        }
        bool fused = l.gate.t->type == l.up.t->type && l.gate.packed && l.up.packed &&
                     l.gate.packed->gate_up(*l.up.packed, expert, n, x, mid);
        if (!fused) {
            l.gate.multiply(expert, n, x, gate);
            l.up.multiply(expert, n, x, mid);
        }
        for (int t = 0; t < n; ++t) {
            if (!fused)
                for (int r = 0; r < self.inner; ++r)
                    mid[t][r] *= gate[t][r] / (1.f + std::exp(-gate[t][r]));
            auto *q = self.cpu_qmid.data() + batch.jobs[t] * self.mid_stride;
            l.down.quantize(mid[t], q, self.inner);
            quantized[t] = q;
        }
        l.down.multiply(expert, n, quantized, out);
        for (int t = 0; t < n; ++t) {
            float weight = self.weights.ptr[batch.jobs[t]];
            for (int r = 0; r < self.width; ++r)
                out[t][r] *= weight;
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
                    if (e < 0 || e >= s.total)
                        throw std::runtime_error("Invalid routed expert");
                    if (w.layer->lookup[e] < 0) {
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
            s.pool.run(s.batches.size(), one, data);
            if (!s.resident) {
                *s.live_result.ptr = rows;
                return;
            }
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
        // Capture both branches in the same graph. The main stream can execute
        // the resident and shared experts while PCIe and the CPU pool are busy.
        auto copy = s.branch.stream;
        // The GGML allocator can reuse the route tensors immediately after this
        // node. Finish reading them on its stream before releasing that storage.
        int elements = rows * s.width;
        export_routes<<<(std::max(elements, count) + 255) / 256, 256, 0, stream>>>(
            x, ids, weights, s.input.alias, s.ids.alias, s.weights.alias, elements, count);
        require_cuda(cudaPeekAtLastError());
        require_cuda(cudaEventRecord(s.branch.ready, stream));
        require_cuda(cudaStreamWaitEvent(copy, s.branch.ready, 0));
        require_cuda(cudaLaunchHostFunc(copy, work_cpu, opaque));
        if (s.resident)
            require_cuda(cudaMemcpyAsync(s.device_sum.ptr, s.host_sum.ptr,
                                         size_t(rows) * s.width * sizeof(float), cudaMemcpyHostToDevice,
                                         copy));
        require_cuda(cudaEventRecord(s.branch.done, copy));
        if (s.resident) {
            pack_rows<<<dim3((s.width + 127) / 128, rows), 128, 0, stream>>>(x, s.gpu_x.ptr, s.width,
                                                                             nullptr, nullptr);
            gpu_gate_up<<<dim3((s.inner + 3) / 4, count), 128, 0, stream>>>(
                l.gate.view(), l.up.view(), s.gpu_x.ptr, ids, s.top, l.map.ptr, s.mid.ptr);
            pack_rows<<<dim3((s.inner + 127) / 128, count), 128, 0, stream>>>(s.mid.ptr, s.gpu_mid.ptr,
                                                                              s.inner, ids, l.map.ptr);
            gpu_down<<<dim3((s.width + 3) / 4, count), 128, 0, stream>>>(
                l.down.view(), s.gpu_mid.ptr, ids, weights, l.map.ptr, s.partial.ptr);
            reduce_resident<<<dim3((s.width + 127) / 128, rows), 128, 0, stream>>>(
                s.partial.ptr, ids, l.map.ptr, s.top, s.width, output);
            require_cuda(cudaPeekAtLastError());
        }
    }
    static void finish_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &s = *static_cast<Split *>(opaque);
        int n = int(ggml_nelements(t));
        require_cuda(cudaStreamWaitEvent(stream, s.branch.done, 0));
        if (!s.resident) {
            join_cpu<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                s.mapped_parts.alias, static_cast<const float *>(t->src[1]->data),
                static_cast<float *>(t->data), s.live_result.alias, s.top, s.width);
            require_cuda(cudaPeekAtLastError());
            return;
        }
        join_results<<<(n + 255) / 256, 256, 0, stream>>>(
            s.resident ? static_cast<const float *>(t->src[0]->data) : nullptr, s.device_sum.ptr,
            static_cast<const float *>(t->src[1]->data), static_cast<float *>(t->data), n);
        require_cuda(cudaPeekAtLastError());
    }
    static void misplaced(Tensor *, int, int, void *) {
        throw std::runtime_error("Expert node scheduled on wrong device");
    }
    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight) override {
        int rows = int(x->ne[1]);
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[] = {ggml_cont(c, x), ggml_cont(c, expert), ggml_cont(c, weight)};
        auto *t = ggml_custom_4d(c, GGML_TYPE_F32, width, rows, 1, 1, args, 3, misplaced, 1, nullptr);
        slave_cuda_attach(t, start_gpu, &w);
        return t;
    }
    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override {
        Tensor *args[] = {routed, shared};
        auto *t =
            ggml_custom_4d(c, GGML_TYPE_F32, width, routed->ne[1], 1, 1, args, 2, misplaced, 1, nullptr);
        slave_cuda_attach(t, finish_gpu, this);
        return t;
    }
    void check() const override {
        if (failed.load())
            throw std::runtime_error("CPU expert task failed");
    }
    void live_rows(int count) override { live.store(count, std::memory_order_release); }
    void stats(slave_result &r) const override {
        r.cpu_assignments = cpu_jobs;
        r.gpu_assignments = gpu_jobs;
        r.captured_passes = captures;
    }
    void place(const slave_callbacks &cb, int round) override {
        if (!cb.place || !resident)
            return;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            auto next = l.contents;
            cb.place(cb.user, round, int(i), next.data(), next.size());
            if (next == l.contents)
                continue;
            std::vector<int> map(total, -1);
            for (int slot = 0; slot < resident; ++slot) {
                int id = next[slot];
                if (id == -1)
                    continue;
                if (id < 0 || id >= total || map[id] >= 0)
                    throw std::runtime_error("Invalid expert slot assignment");
                map[id] = slot;
            }
            for (int slot = 0; slot < resident; ++slot)
                if (next[slot] >= 0 && next[slot] != l.contents[slot]) {
                    for (auto *m : {&l.gate, &l.up, &l.down}) {
                        size_t stride = m->t->nb[2];
                        require_cuda(cudaMemcpy(m->gpu.ptr + slot * stride,
                                                static_cast<char *>(m->t->data) + next[slot] * stride,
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
                                      int rows) {
    return std::make_unique<Split>(m, layers, top, resident, threads, rows);
}
} // namespace slave::native
