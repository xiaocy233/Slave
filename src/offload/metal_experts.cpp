#include "experts.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "backend/metal/dispatch.h"
#include "backend/metal/expert_jobs.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <climits>
#include <cstdio>

namespace slave::native {
namespace {
struct Matrix {
    Tensor *weight, *resident;
    Buffer mapped;
    const ggml_type_traits_cpu *traits;
    void bind(Tensor *w, ggml_context *c, int slots) {
        weight = w;
        resident = slots ? ggml_new_tensor_3d(c, w->type, w->ne[0], w->ne[1], slots) : nullptr;
        traits = ggml_get_type_traits_cpu(w->type);
        if (!traits->vec_dot || !ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float)
            throw std::runtime_error("Unsupported CPU expert type " + std::string(ggml_type_name(w->type)));
    }
    void map_prefix(ggml_backend_t gpu) {
        size_t bytes = ggml_nbytes(resident);
        mapped.reset(
            ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(gpu), weight->data, bytes, bytes));
        if (!mapped || ggml_backend_tensor_alloc(mapped.get(), resident, weight->data) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Cannot map resident GGUF expert prefix into Metal");
        ggml_backend_buffer_set_usage(mapped.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    void load(int id, int slot) {
        const size_t stride = weight->nb[2];
        ggml_backend_tensor_set(resident, static_cast<const char *>(weight->data) + id * stride,
                                slot * stride, stride);
    }
    float dot(int expert, int row, const void *input) const {
        const auto *w =
            static_cast<const char *>(weight->data) + expert * weight->nb[2] + row * weight->nb[1];
        float result;
        traits->vec_dot(weight->ne[0], &result, 0, w, 0, input, 0, 1);
        return result;
    }
};
class MetalExperts;
struct Layer {
    MetalExperts *owner;
    Matrix gate, up, down;
    Tensor *mapping;
    std::vector<int> slots, lookup;
    sm_expert_job job{};
    ~Layer() { sm_event_free(job.event); }
};
void require_gpu(Tensor *, int, int, void *) { GGML_ABORT("Expert dispatch requires Metal"); }
Tensor *dispatch(ggml_context *c, Layer &layer, slave_metal_op op, ggml_type type, int width, int rows,
                 Tensor **sources, int count, int hidden, int top) {
    auto *t = ggml_custom_4d(c, type, width, rows, 1, 1, sources, count, require_gpu, 1, nullptr);
    t->op_params[6] = op;
    t->op_params[7] = hidden;
    t->op_params[8] = top;
    auto *job = &layer.job;
    std::memcpy(t->op_params + 10, &job, sizeof(job));
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}

class MetalExperts final : public Experts {
    int hidden, top, cap;
    Arena tensors;
    Buffer resident;
    std::unique_ptr<void, decltype(&sm_storage_free)> storage{nullptr, sm_storage_free};
    CpuPool pool;
    std::vector<std::unique_ptr<Layer>> layers;
    uint64_t cpu_jobs = 0, gpu_jobs = 0;
    std::exception_ptr failure;
    std::vector<char> quantized;
    std::vector<float> partial;
    std::vector<int> jobs;
    struct Batch {
        Layer &layer;
        const int *ids;
        const float *weights;
        size_t stride;
    };

    static void multiply(void *ctx, size_t i) {
        auto &b = *static_cast<Batch *>(ctx);
        auto &l = b.layer;
        auto &self = *l.owner;
        const int j = self.jobs[i], id = b.ids[j], inner = l.gate.weight->ne[1];
        const char *x = self.quantized.data() + (j / self.top) * b.stride;
        thread_local std::vector<float> mid;
        thread_local std::vector<char> qmid;
        mid.resize(inner);
        for (int r = 0; r < inner; ++r) {
            float gate = l.gate.dot(id, r, x);
            mid[r] = (gate / (1.f + std::exp(-gate))) * l.up.dot(id, r, x);
        }
        auto type = l.down.traits->vec_dot_type;
        qmid.resize(ggml_row_size(type, inner));
        ggml_get_type_traits_cpu(type)->from_float(mid.data(), qmid.data(), inner);
        auto *out = self.partial.data() + i * self.hidden;
        for (int r = 0; r < self.hidden; ++r)
            out[r] = l.down.dot(id, r, qmid.data()) * b.weights[j];
    }
    void compute(Layer &l, float *work, int rows, int live) {
        const size_t tokens = size_t(rows) * hidden, assignments = size_t(rows) * top;
        const auto *ids = reinterpret_cast<const int *>(work + tokens);
        const float *weights = work + tokens + assignments;
        float *sum = work + tokens + 2 * assignments;
        const auto type = l.gate.traits->vec_dot_type;
        const size_t stride = ggml_row_size(type, hidden);
        auto quantize = ggml_get_type_traits_cpu(type)->from_float;
        quantized.resize(live * stride);
        jobs.clear();
        for (int r = 0; r < live; ++r) {
            const size_t old = jobs.size();
            for (int k = 0; k < top; ++k) {
                int j = r * top + k, id = ids[j];
                if (id < 0 || size_t(id) >= l.lookup.size())
                    throw std::runtime_error("Invalid Metal expert route");
                if (l.lookup[id] < 0)
                    jobs.push_back(j);
            }
            if (jobs.size() != old)
                quantize(work + r * hidden, quantized.data() + r * stride, hidden);
        }
        partial.resize(jobs.size() * hidden);
        Batch batch{l, ids, weights, stride};
        pool.run(jobs.size(), multiply, &batch);
        std::fill_n(sum, size_t(live) * hidden, 0.f);
        for (size_t i = 0; i < jobs.size(); ++i) {
            auto *dst = sum + (jobs[i] / top) * hidden;
            const auto *src = partial.data() + i * hidden;
            for (int x = 0; x < hidden; ++x)
                dst[x] += src[x];
        }
        cpu_jobs += jobs.size();
        gpu_jobs += size_t(live) * top - jobs.size();
    }

  public:
    MetalExperts(const Weights &m, ggml_backend_t gpu, int slots, int threads, int max_rows, bool movable)
        : hidden(m.dimensions.hidden), top(m.dimensions.used), cap(slots),
          tensors(arena((4 * m.dimensions.target_blocks() + 1) * ggml_tensor_overhead())), pool(threads) {
        const int total = m.dimensions.experts;
        if (cap < 0 || cap > total)
            throw std::invalid_argument("Resident expert count exceeds expert count");
        storage.reset(sm_storage_create(size_t(max_rows) * (2 * hidden + 2 * top) * sizeof(float)));
        if (!storage)
            throw std::bad_alloc();
        for (int i = 0; i < m.dimensions.target_blocks(); ++i) {
            auto &l = *layers.emplace_back(std::make_unique<Layer>());
            l.owner = this;
            const auto &names = *m.architecture.routed;
            l.gate.bind(m.get(m.layer_name(i, names.gate)), tensors.get(), cap);
            l.up.bind(m.get(m.layer_name(i, names.up)), tensors.get(), cap);
            l.down.bind(m.get(m.layer_name(i, names.down)), tensors.get(), cap);
            auto *g = l.gate.weight, *u = l.up.weight, *d = l.down.weight;
            if (g->ne[0] != hidden || d->ne[1] != hidden || g->ne[1] != d->ne[0] ||
                !ggml_are_same_shape(g, u) || g->ne[2] != total || d->ne[2] != total ||
                l.gate.traits->vec_dot_type != l.up.traits->vec_dot_type)
                throw std::runtime_error("Incompatible routed expert dimensions or quantization");
            if (cap && !movable)
                for (auto *w : {&l.gate, &l.up, &l.down})
                    w->map_prefix(gpu);
            l.mapping = ggml_new_tensor_1d(tensors.get(), GGML_TYPE_I32, total);
            l.slots.resize(cap);
            std::iota(l.slots.begin(), l.slots.end(), 0);
            l.lookup.assign(total, -1);
            std::iota(l.lookup.begin(), l.lookup.begin() + cap, 0);
            l.job = {&l,
                     storage.get(),
                     sm_event_create(),
                     0,
                     INT_MAX,
                     [](void *opaque, float *data, int rows, int live) noexcept {
                         auto &layer = *static_cast<Layer *>(opaque);
                         try {
                             layer.owner->compute(layer, data, rows, live);
                         } catch (...) {
                             layer.owner->failure = std::current_exception();
                         }
                     }};
            if (!l.job.event)
                throw std::runtime_error("Cannot create Metal expert event");
        }
        resident.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), gpu));
        if (!resident)
            throw std::runtime_error("Cannot allocate resident Metal expert slots");
        for (auto &l : layers) {
            for (auto *w : {&l->gate, &l->up, &l->down})
                if (cap && !w->mapped)
                    ggml_backend_tensor_set(w->resident, w->weight->data, 0, size_t(cap) * w->weight->nb[2]);
            ggml_backend_tensor_set(l->mapping, l->lookup.data(), 0, total * sizeof(int));
        }
    }
    ~MetalExperts() override { sm_storage_drain(storage.get()); }
    void prepare() override {
        for (auto &l : layers)
            ++l->job.epoch;
    }
    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights) override {
        Tensor *inputs[]{x, ids, weights, layers[i]->mapping};
        return dispatch(c, *layers[i], SM_EXPERT_BEGIN, GGML_TYPE_I32, top, x->ne[1], inputs, 4, hidden, top);
    }
    Tensor *finish(ggml_context *c, Tensor *slots, Tensor *shared) override {
        sm_expert_job *job;
        std::memcpy(&job, slots->op_params + 10, sizeof(job));
        auto &l = *static_cast<Layer *>(job->context);
        int rows = slots->ne[1];
        Tensor *down = nullptr;
        if (cap) {
            auto *x = ggml_reshape_3d(c, slots->src[0], hidden, 1, rows);
            auto *gate = ggml_mul_mat_id(c, l.gate.resident, x, slots);
            auto *up = ggml_mul_mat_id(c, l.up.resident, x, slots);
            down = ggml_mul_mat_id(c, l.down.resident, ggml_swiglu_split(c, gate, up), slots);
        }
        Tensor *inputs[]{slots, shared, down};
        return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs, cap ? 3 : 2, hidden, top);
    }
    void live_rows(int n) override {
        for (auto &l : layers)
            l->job.live = n;
    }
    void check() const override {
        if (failure)
            std::rethrow_exception(failure);
    }
    void stats(slave_result &r) const override {
        r.cpu_assignments = cpu_jobs;
        r.gpu_assignments = gpu_jobs;
    }
    void place(const slave_callbacks &cb, int round) override {
        if (!cb.place || !cap)
            return;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            auto next = l.slots;
            cb.place(cb.user, round, i, next.data(), cap);
            if (next == l.slots)
                continue;
            std::vector<int> lookup(l.lookup.size(), -1);
            for (int slot = 0; slot < cap; ++slot) {
                int id = next[slot];
                if (id == -1)
                    continue;
                if (id < 0 || size_t(id) >= lookup.size() || lookup[id] >= 0)
                    throw std::runtime_error("Invalid expert slot assignment");
                lookup[id] = slot;
            }
            for (int j = 0; j < cap; ++j)
                if (next[j] >= 0 && next[j] != l.slots[j])
                    for (auto *m : {&l.gate, &l.up, &l.down})
                        m->load(next[j], j);
            ggml_backend_tensor_set(l.mapping, lookup.data(), 0, lookup.size() * sizeof(int));
            l.slots.swap(next);
            l.lookup.swap(lookup);
        }
    }
};
} // namespace
std::unique_ptr<Experts> make_metal_experts(const Weights &m, ggml_backend_t gpu, int cap, int threads,
                                            int rows, bool movable) {
    if (cap < 0) {
        cap = std::min(16, m.dimensions.experts);
        if (!movable) {
            size_t per_slot = 0, free, total;
            ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free, &total);
            const auto &names = *m.architecture.routed;
            for (int i = 0; i < m.dimensions.target_blocks(); ++i)
                for (auto *name : {names.gate, names.up, names.down})
                    per_slot += m.get(m.layer_name(i, name))->nb[2];
            // Keep room for state banks, the prefill workspace and cached
            // decode plans. Both CPU and GPU read the same mapped GGUF pages.
            if (per_slot && total)
                cap = std::min<size_t>(m.dimensions.experts,
                                       free > total / 3 ? (free - total / 3) / per_slot : 0);
        }
    }
    ggml_log_callback logger;
    void *user;
    ggml_log_get(&logger, &user);
    if (logger) {
        char line[128];
        std::snprintf(line, sizeof(line), "Metal resident routed experts: %d/%d slots per layer (%s)\n",
                      cap, m.dimensions.experts, movable ? "mutable" : "GGUF mapped");
        logger(GGML_LOG_LEVEL_INFO, line, user);
    }
    return std::make_unique<MetalExperts>(m, gpu, cap, threads, rows, movable);
}
} // namespace slave::native
