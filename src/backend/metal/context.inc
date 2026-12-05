bool sm_backend_failed(struct ggml_backend *backend) {
    return ((ggml_metal_t)backend->context)->has_error;
}
// Invoked only for an allocated, single-device graph bound to this thread.
static bool slave_metal_plan_graph(ggml_metal_t ctx, struct ggml_cgraph *gf) {
    if (!sm_plan_bound()) return false;
    @autoreleasepool {
        if (sm_plan_record_only()) {
            sm_plan_start(ggml_metal_device_get_obj(ctx->dev));
            ggml_metal_op_t op=ggml_metal_op_init(ctx->dev,nil,gf,ctx->finfo,0,gf->n_nodes,true,false,0);
            for (int i=0;i<ggml_metal_op_n_nodes(op);) {
                int consumed=ggml_metal_op_encode(op,i);
                GGML_ASSERT(consumed>0);
                i+=consumed;
            }
            ggml_metal_op_free(op);
            sm_plan_finish();
            return true;
        }
        id<MTLCommandBuffer> cb=[(id<MTLCommandQueue>)ggml_metal_device_get_queue(ctx->dev) commandBuffer];
        if (!sm_plan_submit(cb)) return false;
        ggml_metal_device_rsets_keep_alive(ctx->dev);
        [ctx->cmd_bufs_ext addObject:[cb retain]];
        ctx->cmd_buf_last=cb;
        [cb commit];
        return true;
    }
}
