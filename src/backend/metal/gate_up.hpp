#pragma once
#include "ggml-metal-device.h"
#include "ggml.h"
#include <cstdio>
static void slave_gate_up(ggml_metal_library_t lib, ggml_metal_encoder_t enc, const ggml_tensor *t,
                          const ggml_metal_buffer_id *buffers) {
    const char *type = ggml_type_name(t->src[2]->type);
    char name[64];
    std::snprintf(name, sizeof(name), "sm_gate_%s", type);
    auto pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline)
        pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    for (int i = 0; i < 6; ++i)
        ggml_metal_encoder_set_buffer(enc, buffers[i].metal ? buffers[i] : buffers[0], i);
    uint32_t args[] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->ne[0]), uint32_t(t->ne[1]),
                       uint32_t(t->src[4] != nullptr)};
    ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 6);
    ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, t->ne[1], t->ne[2], 128, 1, 1);
}
