#pragma once
#include "ggml-backend.h"

extern "C" void slave_measure_placed_graph(ggml_backend_sched_t, ggml_cgraph *, size_t *);
