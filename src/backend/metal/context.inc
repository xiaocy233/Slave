bool sm_backend_failed(struct ggml_backend *backend) {
    return ((ggml_metal_t)backend->context)->has_error;
}
// Invoked only for an allocated, single-device graph bound to this thread.
static bool qwenedge_metal_plan_graph(ggml_metal_t ctx, struct ggml_cgraph *gf) {
    if (!sm_plan_bound()) {
        if (gf->n_nodes <= 0) return true;
        if (ctx->capture_compute > 0 || ctx->capture_started || ctx->abort_callback != NULL ||
            ggml_metal_fusion_info_stats(ctx->finfo))
            return false;
        if (ctx->capture_compute == 0) ctx->capture_compute = -1;
        ggml_metal_device_rsets_keep_alive(ctx->dev);
        @autoreleasepool {
            id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
            const int n = gf->n_nodes;
            int cuts[12];
            int n_chunks = 0;
            if (n <= 96) {
                cuts[n_chunks++] = n;
            } else if (n <= 320) {
                int c_pos = 56;
                while (c_pos < n && gf->nodes[c_pos]->op != GGML_OP_MUL_MAT &&
                       gf->nodes[c_pos]->op != GGML_OP_MUL_MAT_ID && gf->nodes[c_pos]->op != GGML_OP_CUSTOM)
                    ++c_pos;
                if (c_pos > 0 && c_pos < n - 16)
                    cuts[n_chunks++] = c_pos;
                cuts[n_chunks++] = n;
            } else {
                int step = MAX(280, (n - 36 + 6) / 7);
                int prev = 0;
                for (int target = 36; target < n && n_chunks < 11; target += step) {
                    int c_pos = target;
                    while (c_pos < n && gf->nodes[c_pos]->op != GGML_OP_MUL_MAT &&
                           gf->nodes[c_pos]->op != GGML_OP_MUL_MAT_ID && gf->nodes[c_pos]->op != GGML_OP_CUSTOM)
                        ++c_pos;
                    if (c_pos > prev && c_pos < n) {
                        cuts[n_chunks++] = c_pos;
                        prev = c_pos;
                    }
                }
                cuts[n_chunks++] = n;
            }
            int start = 0;
            for (int c = 0; c < n_chunks; ++c) {
                const int end = cuts[c];
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                [cb enqueue];
                sm_expert_scope_begin(queue,ctx->cmd_bufs_ext,cb);

                ggml_metal_op_t ctx_op = ggml_metal_op_init(
                    ctx->dev, cb, gf, ctx->finfo, start, end, ctx->use_concurrency, false, ctx->debug_graph);
                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) break;
                    idx += res - 1;
                }
                ggml_metal_op_free(ctx_op);
                cb=sm_expert_scope_end();
                sm_expert_scope_submit(cb);
                [ctx->cmd_bufs_ext addObject:[cb retain]];
                ctx->cmd_buf_last = cb;
                start = end;
            }

            return true;
        }
    }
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
