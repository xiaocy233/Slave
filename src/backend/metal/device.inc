void *slave_metal_native_encoder(ggml_metal_encoder_t e) { return e->obj; }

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
