#pragma once
#include "dispatch.h"
#include "ggml-metal-device.h"
#include "ggml.h"
#include <cstdio>
static void slave_gate_up(ggml_metal_library_t lib, ggml_metal_encoder_t enc, const ggml_tensor *t,
                          const ggml_metal_buffer_id *buffers) {
    char name[64];
    if (t->op_params[6] == SM_DOWN_EXPS) {
        const char *type = ggml_type_name(t->src[1]->type);
        std::snprintf(name, sizeof(name), "sm_down_%s", type);
        auto pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline)
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        for (int i = 0; i < 4; ++i)
            ggml_metal_encoder_set_buffer(enc, buffers[i].metal ? buffers[i] : buffers[0], i);
        const bool strided = t->op_params[7] == 3;
        const bool dedup = t->op_params[7] == 2 || strided;
        uint32_t args[] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->ne[0]), uint32_t(t->ne[1]),
                           strided ? 3u : (dedup ? 2u : 0u)};
        ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 4);
        if (strided)
            ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, 8, 1, 128, 1, 1);
        else if (dedup)
            ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, t->src[2]->ne[1], 1, 128, 1, 1);
        else
            ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, t->ne[1], t->ne[2], 128, 1, 1);
        return;
    }
    const char *type = ggml_type_name(t->src[2]->type);
    std::snprintf(name, sizeof(name), "sm_gate_%s", type);
    auto pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline)
        pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    for (int i = 0; i < 6; ++i)
        ggml_metal_encoder_set_buffer(enc, buffers[i].metal ? buffers[i] : buffers[0], i);
    const bool strided = t->op_params[7] == 3;
    const bool dedup = t->op_params[7] == 2 || strided;
    uint32_t mode = strided ? 3u : (dedup ? 2u : uint32_t(t->src[4] != nullptr));
    uint32_t args[] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->ne[0]), uint32_t(t->ne[1]), mode};
    ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 6);
    if (strided)
        ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, 8, 1, 128, 1, 1);
    else if (dedup)
        ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, t->src[4]->ne[1], 1, 128, 1, 1);
    else
        ggml_metal_encoder_dispatch_threadgroups(enc, (t->ne[0] + 3) / 4, t->ne[1], t->ne[2], 128, 1, 1);
}
