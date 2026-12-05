#pragma once
#include <stdbool.h>
#ifdef __OBJC__
#import <Metal/Metal.h>
struct ggml_metal_encoder;
#endif
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_backend;
bool sm_backend_failed(struct ggml_backend *);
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
void slave_metal_event(struct ggml_metal_encoder *, id<MTLSharedEvent>, uint64_t, bool);
void *slave_metal_native_encoder(struct ggml_metal_encoder *);
#endif
#ifdef __cplusplus
}
#endif
