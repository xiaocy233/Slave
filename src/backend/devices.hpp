#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <memory>
#include <vector>

namespace qwenedge::native {

enum class Backend { Cpu, Metal, Cuda };

using Tensor = ggml_tensor;
template <class T, auto Free> struct Deleter {
    void operator()(T *p) const { Free(p); }
};
template <class T, auto Free> using Owner = std::unique_ptr<T, Deleter<T, Free>>;
using Arena = Owner<ggml_context, ggml_free>;
using Buffer = Owner<ggml_backend_buffer, ggml_backend_buffer_free>;
using Device = Owner<ggml_backend, ggml_backend_free>;
using Schedule = Owner<ggml_backend_sched, ggml_backend_sched_free>;
Arena arena(size_t bytes);
struct Devices {
    Device cpu, gpu;
    std::vector<ggml_backend_t> order;
    Devices(int threads, int layers);
    Backend backend() const;
    ggml_backend_t fast() const { return order.front(); }
};

} // namespace qwenedge::native
