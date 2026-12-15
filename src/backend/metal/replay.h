#pragma once
#include <stdbool.h>
#include <stddef.h>
#ifdef __OBJC__
#import <Metal/Metal.h>
struct ggml_metal_encoder;
#endif
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_backend;
bool sm_backend_failed(struct ggml_backend *);
size_t sm_backend_allocated_bytes(struct ggml_backend *);
void *sm_plan_create(void);
void sm_plan_free(void *);
void sm_plan_bind(void *plan, bool record_only);
bool sm_plan_ready(void *);
#ifdef __OBJC__
id<MTLComputePipelineState> sm_make_pipeline(id<MTLDevice>, id<MTLFunction>, NSError **);
id sm_recording_encoder(void);
bool sm_plan_bound(void);
bool sm_plan_record_only(void);
void sm_plan_start(id<MTLDevice>);
void sm_plan_finish(void);
struct ggml_tensor;
struct ggml_metal_buffer_id;
bool sm_record_expert(const struct ggml_tensor *, const struct ggml_metal_buffer_id *);
bool sm_plan_submit(id<MTLCommandBuffer>);
void qwenedge_metal_event(struct ggml_metal_encoder *, id<MTLSharedEvent>, uint64_t, bool);
void sm_expert_scope_begin(id<MTLCommandQueue>, NSMutableArray *, id<MTLCommandBuffer>);
id<MTLCommandBuffer> sm_expert_scope_end(void);
void sm_expert_scope_submit(id<MTLCommandBuffer>);
void sm_hoststep_submit(id<MTLCommandBuffer>, id<MTLSharedEvent>, uint64_t, id<MTLBuffer>, size_t);
void sm_hoststep_signal(id<MTLSharedEvent>);
void sm_hoststep_wait_submitted(id<MTLCommandBuffer>);
id<MTLComputePipelineState> sm_hoststep_wait_pipeline(id<MTLDevice>);
void sm_expert_event_wait(struct ggml_metal_encoder *, id<MTLSharedEvent>, uint64_t,
                          id<MTLComputePipelineState>, id<MTLBuffer>, size_t, id<MTLSharedEvent> publication);
void *qwenedge_metal_native_encoder(struct ggml_metal_encoder *);
#endif
#ifdef __cplusplus
}
#endif
