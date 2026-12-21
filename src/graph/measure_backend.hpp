#pragma once
#include "ggml-backend.h"

extern "C" {
void qwenedge_measure_placed_graph(ggml_backend_sched_t, ggml_cgraph *, size_t *);
ggml_backend_buffer_type_t qwenedge_shared_buft_create(ggml_backend_buffer_type_t real_buft, size_t capacity);
void qwenedge_shared_buft_free(ggml_backend_buffer_type_t shared_buft);
}
