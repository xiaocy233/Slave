#include "graph/execution_limits.hpp"
// Included at the end of the pinned GGML CUDA backend so preparation and inference
// use the same device, stream, cuBLAS handle and math mode.
extern "C" {
GGML_BACKEND_API void qwenedge_cuda_prepare_prefill_blas(ggml_backend_t backend, int hidden, int heads, int experts);
GGML_BACKEND_API void *qwenedge_cuda_active_cublas_handle(void);
GGML_BACKEND_API void *qwenedge_cuda_pool_alloc(size_t size, size_t *actual_size);
GGML_BACKEND_API void  qwenedge_cuda_pool_free(void *ptr, size_t actual_size);
GGML_BACKEND_API void  qwenedge_cuda_reset_pool(ggml_backend_t backend);
}

extern "C" void *qwenedge_cuda_active_cublas_handle(void) {
    return g_qwenedge_active_cublas;
}
extern "C" void *qwenedge_cuda_pool_alloc(size_t size, size_t *actual_size) {
    if (!g_qwenedge_active_pool) return nullptr;
    return static_cast<ggml_cuda_pool *>(g_qwenedge_active_pool)->alloc(size, actual_size);
}
extern "C" void qwenedge_cuda_pool_free(void *ptr, size_t actual_size) {
    if (g_qwenedge_active_pool && ptr)
        static_cast<ggml_cuda_pool *>(g_qwenedge_active_pool)->free(ptr, actual_size);
}
extern "C" void qwenedge_cuda_reset_pool(ggml_backend_t backend) {
    if (!backend || !backend->context) return;
    auto *ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    cudaDeviceSynchronize();
    for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
        ctx->pools[ctx->device][s].reset();
    }
}

extern "C" void qwenedge_cuda_prepare_prefill_blas(ggml_backend_t backend, int hidden, int heads, int experts) {
    auto *ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    const auto handle = ctx->cublas_handle();
    const auto stream = ctx->stream();
    constexpr int tokens = qwenedge::native::warmup_rows;
    // Only a bounded temporary allocation is useful for optional preparation.
    constexpr size_t max_elements = (32u << 20) / sizeof(float);
    const size_t rows = std::max(heads, experts);
    if (hidden <= 0 || heads <= 0 || experts <= 0 || rows > max_elements / size_t(hidden))
        return;
    const size_t weight_size = size_t(hidden) * rows, input_size = size_t(hidden) * tokens;
    const size_t elements = weight_size + input_size + rows * tokens;
    if (elements > max_elements) return;
    float *scratch = nullptr;
    if (cudaMalloc(&scratch, elements * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    // Recording resolves the vendor's kernels for the recurrent gates and router.
    // No matrix product runs and no model tensor is referenced by this graph.
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        const float one = 1.0f, zero = 0.0f;
        const float *input = scratch + weight_size;
        float *output = scratch + weight_size + input_size;
        for (int rows : {heads, experts}) {
            if (cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, hidden, &one, scratch,
                            hidden, input, hidden, &zero, output, rows) != CUBLAS_STATUS_SUCCESS)
                break;
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph)
            cudaGraphDestroy(graph);
    }
    cudaFree(scratch);
}
