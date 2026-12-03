#include "dense.hpp"
#include "backend/cuda/dispatch.hpp"
#include "q6_compact.cuh"

namespace slave::native {
namespace {
void require_cuda(Tensor *, int, int, void *) { GGML_ABORT("Q6 projection requires CUDA"); }

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void launch_standard(Tensor *out, cudaStream_t stream, void *) {
    auto *q = static_cast<const block_q8_1 *>(out->src[0]->data);
    auto *w = static_cast<const block_q6_K *>(out->src[1]->data);
    auto *y = static_cast<float *>(out->data);
    auto *live = out->src[2] ? static_cast<const int *>(out->src[2]->data) : nullptr;
    const int k = int(out->src[1]->ne[0]), rows = int(out->ne[0]);
    switch (out->ne[1]) {
    case 5:
        raw_q6::standard_width<5>(w, q, y, k, rows, live, stream);
        break;
    case 6:
        raw_q6::standard_width<6>(w, q, y, k, rows, live, stream);
        break;
    case 7:
        raw_q6::standard_width<7>(w, q, y, k, rows, live, stream);
        break;
    case 8:
        raw_q6::standard_width<8>(w, q, y, k, rows, live, stream);
        break;
    default:
        GGML_ABORT("invalid Q6 tile width");
    }
    check(cudaPeekAtLastError());
}

} // namespace

Tensor *dense_standard(ggml_context *c, Tensor *w, Tensor *q, Tensor *live) {
    Tensor *inputs[]{q, w, live};
    auto *result = ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], q->ne[1], 1, 1, inputs, live ? 3 : 2,
                                  require_cuda, 1, nullptr);
    slave_cuda_attach(result, launch_standard, nullptr);
    return result;
}
bool dense_q6_weight(const Tensor *w) {
    return w->type == GGML_TYPE_Q6_K && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           raw_q6::supported_shape(int(w->ne[0]), int(w->ne[1]));
}
bool supports_dense_q6() {
    int device, major;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    return major >= 8;
}
} // namespace slave::native
