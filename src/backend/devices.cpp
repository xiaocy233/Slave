#include "devices.hpp"
#include "ggml-cpu.h"
#ifdef QWENEDGE_HAS_METAL
#include "ggml-metal.h"
#elif defined(QWENEDGE_HAS_CUDA)
#include "ggml-cuda.h"
#endif
#include <stdexcept>

namespace qwenedge::native {

Arena arena(size_t bytes) {
    Arena a(ggml_init({bytes, nullptr, true}));
    if (!a) throw std::bad_alloc();
    return a;
}
Devices::Devices(int threads, int layers) {
    cpu.reset(ggml_backend_cpu_init());
    if (!cpu) throw std::runtime_error("Could not initialize CPU backend");
    ggml_backend_cpu_set_n_threads(cpu.get(), threads);
    if (layers != 0) {
#ifdef QWENEDGE_HAS_CUDA
        if (ggml_backend_cuda_get_device_count() > 0) gpu.reset(ggml_backend_cuda_init(0));
#elif defined(QWENEDGE_HAS_METAL)
        gpu.reset(ggml_backend_metal_init());
        if (!gpu || !ggml_backend_metal_supports_family(gpu.get(), 10))
            throw std::runtime_error("Metal inference requires an Apple M5 or newer Apple GPU");
#endif
        if (!gpu && layers > 0) throw std::runtime_error("No visible GPU backend");
        if (gpu) order.push_back(gpu.get());
    }
    order.push_back(cpu.get());
}

Backend Devices::backend() const {
#ifdef QWENEDGE_HAS_METAL
    if (gpu) return Backend::Metal;
#elif defined(QWENEDGE_HAS_CUDA)
    if (gpu) return Backend::Cuda;
#endif
    return Backend::Cpu;
}

} // namespace qwenedge::native
