#pragma once
#include "ggml.h"
#include <memory>
namespace qwenedge::native {
class MappedDflashCodebooks {
  public:
    void *host = nullptr;
    const uint16_t *predecessor = nullptr, *successor = nullptr;
    ~MappedDflashCodebooks();
};
std::shared_ptr<MappedDflashCodebooks> map_dflash_codebooks(const ggml_tensor *, const ggml_tensor *);
// Attach GPU implementations while retaining the independent CPU callback.
void dflash_cuda_attach(ggml_tensor *, MappedDflashCodebooks * = nullptr);
ggml_tensor *cuda_dflash_attention(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                   ggml_tensor *ring_k, ggml_tensor *ring_v, ggml_tensor *positions,
                                   int sliding, bool causal);
}
