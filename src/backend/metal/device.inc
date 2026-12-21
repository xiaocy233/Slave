void *qwenedge_metal_native_encoder(ggml_metal_encoder_t e) { return e->obj; }

static __thread struct {
    id<MTLCommandQueue> queue;
    NSMutableArray *submitted;
    id<MTLCommandBuffer> last;
    id<MTLSharedEvent> dependency;
    uint64_t value;
    id<MTLBuffer> counter;
    size_t offset;
    int wait_count;
} sm_expert_scope;
void sm_expert_scope_begin(id<MTLCommandQueue> queue, NSMutableArray *submitted, id<MTLCommandBuffer> cb) {
    sm_expert_scope.queue=queue;
    sm_expert_scope.submitted=submitted;
    sm_expert_scope.last=cb;
    sm_expert_scope.dependency=nil;
    sm_expert_scope.counter=nil;
    sm_expert_scope.wait_count=0;
}
void sm_expert_scope_submit(id<MTLCommandBuffer> cb) {
    sm_hoststep_submit(cb,sm_expert_scope.dependency,sm_expert_scope.value,
                      sm_expert_scope.counter,sm_expert_scope.offset);
    sm_expert_scope.dependency=nil;
    sm_expert_scope.counter=nil;
}
id<MTLCommandBuffer> sm_expert_scope_end(void) {
    id<MTLCommandBuffer> last=sm_expert_scope.last;
    sm_expert_scope.queue=nil;
    sm_expert_scope.submitted=nil;
    sm_expert_scope.last=nil;
    return last;
}

void sm_expert_event_wait(ggml_metal_encoder_t e, id<MTLSharedEvent> event, uint64_t value,
                          id<MTLComputePipelineState> host_wait, id<MTLBuffer> counter, size_t offset,
                          id<MTLSharedEvent> publication) {
    if (!sm_expert_scope.queue) { qwenedge_metal_event(e,event,value,false); return; }
    [e->obj endEncoding];
    [e->obj release];
    ++sm_expert_scope.wait_count;
    const bool keep_same_cb = (sm_expert_scope.wait_count % 10) != 0;
    if (host_wait && counter) {
        // An independent keepalive can run ahead of the producer and
        // consume its entire bound before the CPU even sees the request.
        // Only gate the spin. QKV and resident experts can still overlap I/O.
        if (publication) [e->qwenedge_cb encodeWaitForEvent:publication value:value];
        id<MTLComputeCommandEncoder> spin=[e->qwenedge_cb computeCommandEncoder];
        const uint32_t args[]={ (uint32_t)value, keep_same_cb ? (1u<<17) : (1u<<16) };
        [spin setComputePipelineState:host_wait];
        [spin setBuffer:counter offset:offset atIndex:0];
        [spin setBytes:args length:sizeof(args) atIndex:1];
        [spin setBuffer:counter offset:offset+256 atIndex:2];
        [spin dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [spin endEncoding];
    }
    if (keep_same_cb) {
        [e->qwenedge_cb encodeWaitForEvent:event value:value];
        e->obj=[[e->qwenedge_cb computeCommandEncoderWithDispatchType:
            e->qwenedge_concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
        return;
    }
    // Host submission waits for publication even if the bounded spin expires.
    sm_expert_scope_submit(e->qwenedge_cb);
    [sm_expert_scope.submitted addObject:[e->qwenedge_cb retain]];
    e->qwenedge_cb=[sm_expert_scope.queue commandBufferWithUnretainedReferences];
    [e->qwenedge_cb enqueue];
    sm_expert_scope.last=e->qwenedge_cb;
    sm_expert_scope.dependency=event;
    sm_expert_scope.value=value;
    sm_expert_scope.counter=counter;
    sm_expert_scope.offset=offset;
    e->obj=[[e->qwenedge_cb computeCommandEncoderWithDispatchType:
        e->qwenedge_concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
}

// Signaling/waiting is a command-buffer operation. Close just the current
// encoder and keep the command buffer and graph submission alive.
void qwenedge_metal_event(ggml_metal_encoder_t e, id<MTLSharedEvent> event, uint64_t value, bool signal) {
    [e->obj endEncoding];
    [e->obj release];
    if (signal) [e->qwenedge_cb encodeSignalEvent:event value:value];
    else [e->qwenedge_cb encodeWaitForEvent:event value:value];
    e->obj = [[e->qwenedge_cb computeCommandEncoderWithDispatchType:
        e->qwenedge_concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
}
