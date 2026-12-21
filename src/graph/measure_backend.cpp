// Compile alongside the pinned scheduler internals. Its public reserve_size()
// resets explicit CPU/GPU assignments before splitting, unlike alloc_graph().
#include "measure_backend.hpp"
#include "ggml-backend.cpp"

extern "C" void qwenedge_measure_placed_graph(ggml_backend_sched_t sched, ggml_cgraph *graph, size_t *sizes) {
    ggml_backend_sched_split_graph(sched, graph);
    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

namespace {
struct QwenEdgeSharedBuft {
    ggml_backend_buffer_type buft; // Must stay first (standard-layout) so buft* == QwenEdgeSharedBuft*.
    ggml_backend_buffer_type_t real_buft;
    ggml_backend_buffer_t backing;
    size_t capacity;
};

ggml_backend_buffer_t qwenedge_shared_alloc_buffer(ggml_backend_buffer_type_t b, size_t size) {
    auto *self = reinterpret_cast<QwenEdgeSharedBuft *>(b);
    if (self->backing && size > 0 && size <= self->capacity) {
        ggml_backend_buffer_i alias_iface = self->backing->iface;
        alias_iface.free_buffer = nullptr;
        return ggml_backend_buffer_init(self->real_buft, alias_iface, self->backing->context, size);
    }
    return self->real_buft->iface.alloc_buffer(self->real_buft, size);
}
} // namespace

extern "C" ggml_backend_buffer_type_t qwenedge_shared_buft_create(ggml_backend_buffer_type_t real_buft, size_t capacity) {
    if (!real_buft || capacity == 0) return nullptr;
    ggml_backend_buffer_t backing = ggml_backend_buft_alloc_buffer(real_buft, capacity);
    if (!backing) return nullptr;
    auto *self = new QwenEdgeSharedBuft{};
    self->buft = *real_buft;
    self->buft.iface.alloc_buffer = qwenedge_shared_alloc_buffer;
    self->buft.iface.alloc_buffer_n = nullptr;
    self->real_buft = real_buft;
    self->backing = backing;
    self->capacity = capacity;
    return &self->buft;
}

extern "C" void qwenedge_shared_buft_free(ggml_backend_buffer_type_t shared_buft) {
    if (!shared_buft) return;
    auto *self = reinterpret_cast<QwenEdgeSharedBuft *>(shared_buft);
    if (self->backing) ggml_backend_buffer_free(self->backing);
    delete self;
}
