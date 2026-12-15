// Compile alongside the pinned scheduler internals. Its public reserve_size()
// resets explicit CPU/GPU assignments before splitting, unlike alloc_graph().
#include "measure_backend.hpp"
#include "ggml-backend.cpp"

extern "C" void qwenedge_measure_placed_graph(ggml_backend_sched_t sched, ggml_cgraph *graph, size_t *sizes) {
    ggml_backend_sched_split_graph(sched, graph);
    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}
