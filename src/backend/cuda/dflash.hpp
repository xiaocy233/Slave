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
}
