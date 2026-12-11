#pragma once
#include "dispatch.h"
#include "ggml-metal-device.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
static int slave_expert_lanes(bool down) {
    static const int gate = [] {
        const char *value = std::getenv("SLAVE_EXPERT_GATE_LANES");
        const int n = value ? std::atoi(value) : 32;
        return n == 1 || n == 2 || n == 4 || n == 8 || n == 16 ? n : 32;
    }();
    static const int projection = [] {
        const char *value = std::getenv("SLAVE_EXPERT_DOWN_LANES");
        const int n = value ? std::atoi(value) : 32;
        return n == 1 || n == 2 || n == 4 || n == 8 || n == 16 ? n : 32;
    }();
    return down ? projection : gate;
}
static void slave_gate_up(ggml_metal_library_t lib, ggml_metal_encoder_t enc, const ggml_tensor *t,
                          const ggml_metal_buffer_id *buffers) {
    char name[64];
    const int lanes = slave_expert_lanes(t->op_params[6] == SM_DOWN_EXPS);
    const char *suffix = lanes == 1 ? "_l1" : lanes == 2 ? "_l2" : lanes == 4 ? "_l4" :
                         lanes == 8 ? "_l8" : lanes == 16 ? "_l16" : "";
    const int tile = 128 / lanes;
    if (t->op_params[6] == SM_DOWN_EXPS) {
        const char *type = ggml_type_name(t->src[1]->type);
        std::snprintf(name, sizeof(name), "sm_down_%s%s", type, suffix);
        auto pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline)
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        for (int i = 0; i < 4; ++i)
            ggml_metal_encoder_set_buffer(enc, buffers[i].metal ? buffers[i] : buffers[0], i);
        const bool strided = t->op_params[7] == 3 || t->op_params[7] == 5;
        const bool dedup = t->op_params[7] >= 2;
        uint32_t args[] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->ne[0]), uint32_t(t->ne[1]),
                           dedup ? uint32_t(t->op_params[7]) : 0u,
                           dedup ? uint32_t(t->src[2]->ne[1]) : 0u};
        ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 4);
        if (strided)
            ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + tile - 1) / tile, 8, 1, 128, 1, 1);
        else if (dedup)
            ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + tile - 1) / tile, t->src[2]->ne[1], 1, 128, 1, 1);
        else
            ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + tile - 1) / tile, t->ne[1], t->ne[2], 128, 1, 1);
        return;
    }
    const char *type = ggml_type_name(t->src[2]->type);
    std::snprintf(name, sizeof(name), "sm_gate_%s%s", type, suffix);
    auto pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline)
        pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    for (int i = 0; i < 6; ++i)
        ggml_metal_encoder_set_buffer(enc, buffers[i].metal ? buffers[i] : buffers[0], i);
    const bool strided = t->op_params[7] == 3 || t->op_params[7] == 5;
    const bool dedup = t->op_params[7] >= 2;
    uint32_t mode = dedup ? uint32_t(t->op_params[7]) : uint32_t(t->src[4] != nullptr);
    uint32_t args[] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->ne[0]), uint32_t(t->ne[1]), mode,
                       dedup ? uint32_t(t->src[4]->ne[1]) : 0u};
    ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 6);
    if (strided)
        ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + tile - 1) / tile, 8, 1, 128, 1, 1);
    else if (dedup)
        ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + tile - 1) / tile, t->src[4]->ne[1], 1, 128, 1, 1);
    else
        ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + tile - 1) / tile, t->ne[1], t->ne[2], 128, 1, 1);
}
