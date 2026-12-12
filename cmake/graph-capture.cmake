# Adapt only this build's copy of the pinned CUDA backend.
function(slave_graph_replace before after)
    string(FIND "${code}" "${before}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "The pinned CUDA Graph implementation has changed")
    endif()
    string(REPLACE "${before}" "${after}" result "${code}")
    set(code "${result}" PARENT_SCOPE)
endfunction()

slave_graph_replace([=[static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {]=]
[=[static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i)
        if (!slave_cuda_capture_supported(cgraph->nodes[i])) return false;]=])

slave_graph_replace("static void ggml_cuda_graph_evaluate_and_capture(" [=[static thread_local bool slave_record_only = false;
extern "C" { GGML_BACKEND_API void slave_cuda_record_only(bool active); }
extern "C" void slave_cuda_record_only(bool active) { slave_record_only = active; }
static void ggml_cuda_graph_evaluate_and_capture(]=])
set(before [=[        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);]=])
set(after [=[        const char * tail = cgraph->n_nodes ? cgraph->nodes[cgraph->n_nodes - 1]->name : "";
        const bool capture_first = std::strcmp(tail, "slave.capture.decode") == 0;
        const bool stable_decode = cgraph->uid && (capture_first || std::strcmp(tail, "slave.uid.decode") == 0);
        if (slave_record_only && !capture_first) return GGML_STATUS_ABORTED;
        if (stable_decode && graph->uid == cgraph->uid && graph->warmup_complete && graph->instance) {
            if (!slave_record_only) CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
            return GGML_STATUS_SUCCESS;
        }
        const bool first_decode = capture_first && stable_decode && graph->uid == 0 && !graph->graph && !graph->instance;
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);]=])
slave_graph_replace("${before}" "${after}")
slave_graph_replace([=[            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);]=]
[=[            bool properties_changed;
            if (stable_decode) {
                // The scheduler publishes a fresh unique UID after it finishes splitting the graph.
                // Our tagged Plan retains all input/output addresses for that UID.
                properties_changed = graph->uid != cgraph->uid;
                graph->uid = cgraph->uid;
                // Require the original backend to rebuild its snapshot if this graph key is reused.
                graph->node_props.clear();
            } else {
                properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            }]=])
slave_graph_replace([=[    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid)]=] [=[    if (!graph->node_props.empty() && cgraph->uid != 0 &&
        cgraph->uid == graph->uid)]=])
slave_graph_replace([=[                if (!properties_changed) {
                    graph->warmup_complete = true;]=] [=[                if (first_decode || !properties_changed) {
                    graph->warmup_complete = true;]=])
slave_graph_replace([=[        }
        if (cuda_graph_update_required) { // Update graph executable]=] [=[        } else if (cuda_graph_update_required) { // Update a previously instantiated graph executable]=])
slave_graph_replace([=[        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));]=]
[=[        // The caller can record a future replay while genuine prompt work is still executing.
        if (!slave_record_only) CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));]=])
slave_graph_replace([=[    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);]=]
[=[    if (slave_record_only && !use_cuda_graph) return GGML_STATUS_ABORTED;
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);]=])
