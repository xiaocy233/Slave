#pragma once
#include "ggml.h"
#include <cuda_runtime_api.h>
#include <cstring>
#include <cstdint>

// ABI between a graph node and the CUDA operator backend. The callback is
// owned by the executable. No process-wide registry or exported CUDA symbols.
struct SlaveCudaOp {
    uint64_t tag;
    void (*launch)(ggml_tensor *, cudaStream_t, void *);
    void *context;
};
inline SlaveCudaOp slave_cuda_op(const ggml_tensor *t) {
    SlaveCudaOp op{};
    if (t->op == GGML_OP_CUSTOM)
        std::memcpy(&op, reinterpret_cast<const char *>(t->op_params) + 32, sizeof op);
    return op;
}
inline bool slave_cuda_q8_product(const ggml_tensor *t) {
    return slave_cuda_op(t).tag == UINT64_C(0x534c41564551384d);
}
inline void slave_attach_q8_product(ggml_tensor *t) {
    SlaveCudaOp op{UINT64_C(0x534c41564551384d), nullptr, nullptr};
    std::memcpy(reinterpret_cast<char *>(t->op_params) + 32, &op, sizeof op);
}
inline bool slave_cuda_handles(const ggml_tensor *t) {
    const auto tag = slave_cuda_op(t).tag;
    return tag == UINT64_C(0x534c4156454d4f45) || tag == UINT64_C(0x534c4156454e4f43) || slave_cuda_q8_product(t);
}
inline bool slave_cuda_capture_supported(const ggml_tensor *t) {
    return slave_cuda_op(t).tag != UINT64_C(0x534c4156454e4f43);
}
inline void slave_cuda_attach(ggml_tensor *t, void (*fn)(ggml_tensor *, cudaStream_t, void *),
                              void *ctx, bool capture_supported = true) {
    static_assert(32 + sizeof(SlaveCudaOp) <= GGML_MAX_OP_PARAMS);
    SlaveCudaOp op{capture_supported ? UINT64_C(0x534c4156454d4f45) : UINT64_C(0x534c4156454e4f43), fn, ctx};
    std::memcpy(reinterpret_cast<char *>(t->op_params) + 32, &op, sizeof op);
}
