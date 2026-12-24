#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <cuda_runtime_api.h>
#include <cstring>
#include <cstdint>

// ABI between a graph node and the CUDA operator backend. The callback is
// owned by the executable. No process-wide registry or exported CUDA symbols.
namespace qwenedge_cuda_tag {
inline constexpr uint64_t q8m = UINT64_C(0x514544474551384d); // QEDGEQ8M
inline constexpr uint64_t moe = UINT64_C(0x51454447454d4f45); // QEDGEMOE
inline constexpr uint64_t noc = UINT64_C(0x51454447454e4f43); // QEDGENOC
}

struct QwenEdgeCudaOp {
    uint64_t tag;
    void (*launch)(ggml_tensor *, cudaStream_t, void *);
    void *context;
};
inline QwenEdgeCudaOp qwenedge_cuda_op(const ggml_tensor *t) {
    QwenEdgeCudaOp op{};
    if (t->op == GGML_OP_CUSTOM)
        std::memcpy(&op, reinterpret_cast<const char *>(t->op_params) + 32, sizeof op);
    return op;
}
inline bool qwenedge_cuda_q8_product(const ggml_tensor *t) {
    return qwenedge_cuda_op(t).tag == qwenedge_cuda_tag::q8m;
}
inline void qwenedge_attach_q8_product(ggml_tensor *t) {
    QwenEdgeCudaOp op{qwenedge_cuda_tag::q8m, nullptr, nullptr};
    std::memcpy(reinterpret_cast<char *>(t->op_params) + 32, &op, sizeof op);
}
inline bool qwenedge_cuda_handles(const ggml_tensor *t) {
    const auto tag = qwenedge_cuda_op(t).tag;
    return tag == qwenedge_cuda_tag::moe || tag == qwenedge_cuda_tag::noc || qwenedge_cuda_q8_product(t);
}
inline bool qwenedge_cuda_capture_supported(const ggml_tensor *t) {
    return qwenedge_cuda_op(t).tag != qwenedge_cuda_tag::noc;
}
extern "C" {
void *qwenedge_cuda_active_cublas_handle(void);
void *qwenedge_cuda_pool_alloc(size_t size, size_t *actual_size);
void  qwenedge_cuda_pool_free(void *ptr, size_t actual_size);
void  qwenedge_cuda_reset_pool(ggml_backend_t backend);
}

inline void qwenedge_cuda_attach(ggml_tensor *t, void (*fn)(ggml_tensor *, cudaStream_t, void *),
                              void *ctx, bool capture_supported = true) {
    static_assert(32 + sizeof(QwenEdgeCudaOp) <= GGML_MAX_OP_PARAMS);
    QwenEdgeCudaOp op{capture_supported ? qwenedge_cuda_tag::moe : qwenedge_cuda_tag::noc, fn, ctx};
    std::memcpy(reinterpret_cast<char *>(t->op_params) + 32, &op, sizeof op);
}
