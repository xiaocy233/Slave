void *slave_metal_native_encoder(ggml_metal_encoder_t e) { return e->obj; }

static __thread struct {
    id<MTLCommandQueue> queue;
    NSMutableArray *submitted;
    id<MTLCommandBuffer> last;
    bool host_step;
    id<MTLSharedEvent> dependency;
    uint64_t value;
    id<MTLBuffer> counter;
    size_t offset;
} sm_expert_scope;
void sm_expert_scope_begin(id<MTLCommandQueue> queue, NSMutableArray *submitted, id<MTLCommandBuffer> cb) {
    const char *split=getenv("SLAVE_EXPERT_SPLIT_CB"), *awake=getenv("SLAVE_EXPERT_AWAKE");
    const char *host=getenv("SLAVE_EXPERT_HOST_STEP");
    sm_expert_scope.host_step=host && atoi(host);
    const bool enabled=sm_expert_scope.host_step || ((split && atoi(split)) || (awake && atoi(awake)));
    sm_expert_scope.queue=enabled ? queue : nil;
    sm_expert_scope.submitted=submitted;
    sm_expert_scope.last=cb;
    sm_expert_scope.dependency=nil;
    sm_expert_scope.counter=nil;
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
                          id<MTLComputePipelineState> awake, id<MTLBuffer> counter, size_t offset) {
    if (!sm_expert_scope.queue) { slave_metal_event(e,event,value,false); return; }
    [e->obj endEncoding];
    [e->obj release];
    if (awake && counter) {
        id<MTLComputeCommandEncoder> spin=[e->slave_cb computeCommandEncoder];
        const uint32_t args[]={ (uint32_t)value, 1u<<16 };
        [spin setComputePipelineState:awake];
        [spin setBuffer:counter offset:offset atIndex:0];
        [spin setBytes:args length:sizeof(args) atIndex:1];
        [spin setBuffer:counter offset:offset+256 atIndex:2];
        [spin dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [spin endEncoding];
    }
    // The real event remains authoritative even if the bounded spin expires.
    // Finish the wait in this buffer so the following buffer starts only
    // after the CPU has published its writes.
    if (!sm_expert_scope.host_step) [e->slave_cb encodeWaitForEvent:event value:value];
    sm_expert_scope_submit(e->slave_cb);
    [sm_expert_scope.submitted addObject:[e->slave_cb retain]];
    e->slave_cb=[sm_expert_scope.queue commandBufferWithUnretainedReferences];
    [e->slave_cb enqueue];
    sm_expert_scope.last=e->slave_cb;
    if (sm_expert_scope.host_step) {
        sm_expert_scope.dependency=event;
        sm_expert_scope.value=value;
        sm_expert_scope.counter=counter;
        sm_expert_scope.offset=offset;
    }
    e->obj=[[e->slave_cb computeCommandEncoderWithDispatchType:
        e->slave_concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
}

// Signaling/waiting is a command-buffer operation. Close just the current
// encoder and keep the command buffer and graph submission alive.
void slave_metal_event(ggml_metal_encoder_t e, id<MTLSharedEvent> event, uint64_t value, bool signal) {
    [e->obj endEncoding];
    [e->obj release];
    if (signal) [e->slave_cb encodeSignalEvent:event value:value];
    else [e->slave_cb encodeWaitForEvent:event value:value];
    e->obj = [[e->slave_cb computeCommandEncoderWithDispatchType:
        e->slave_concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial] retain];
}
