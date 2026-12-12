#pragma once
#include "kernel_selection.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace slave::native {
struct ProbeMemoryUnavailable {};
inline void probe_check(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); throw ProbeMemoryUnavailable{}; }
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Owns all writable probe state. Model weights, KV and expert cache are never written.
class KernelProbe {
    std::vector<void *> buffers;
    std::vector<cudaGraphExec_t> graphs;
    cudaEvent_t begin = nullptr, end = nullptr;
  public:
    cudaStream_t stream = nullptr;
    KernelProbe() = default;
    KernelProbe(const KernelProbe &) = delete;
    ~KernelProbe() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto graph : graphs) cudaGraphExecDestroy(graph);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
        for (void *buffer : buffers) cudaFree(buffer);
    }
    bool initialize(size_t bytes) {
        size_t free = 0, total = 0;
        probe_check(cudaMemGetInfo(&free, &total));
        // Some virtualized memory managers report zero physical headroom while
        // small CUDA allocations still succeed. Allow at most 1/1024 of VRAM
        // without relying on that estimate; cudaMalloc remains the final check.
        // Larger temporary buffers must fit comfortably in reported free memory.
        if (bytes > total / 1024 && (bytes > free / 4 || free - bytes < (size_t{64} << 20))) return false;
        probe_check(cudaDeviceSynchronize());
        probe_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        probe_check(cudaEventCreate(&begin));
        probe_check(cudaEventCreate(&end));
        return true;
    }
    template<class T> T *allocate(size_t elements) {
        void *p = nullptr;
        probe_check(cudaMalloc(&p, elements * sizeof(T)));
        buffers.push_back(p);
        return static_cast<T *>(p);
    }
    template<class Launch> cudaGraphExec_t capture(Launch launch) {
        cudaGraph_t graph = nullptr;
        probe_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try { launch(); }
        catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        probe_check(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t executable = nullptr;
        auto status = cudaGraphInstantiate(&executable, graph, 0);
        cudaGraphDestroy(graph);
        probe_check(status);
        graphs.push_back(executable);
        return executable;
    }
    double time(cudaGraphExec_t graph) {
        probe_check(cudaEventRecord(begin, stream));
        probe_check(cudaGraphLaunch(graph, stream));
        probe_check(cudaEventRecord(end, stream));
        probe_check(cudaEventSynchronize(end));
        float ms = 0;
        probe_check(cudaEventElapsedTime(&ms, begin, end));
        return ms * 1000.0;
    }
    KernelChoice compare(cudaGraphExec_t reference, cudaGraphExec_t candidate) {
        for (int i = 0; i < 2; ++i) {
            probe_check(cudaGraphLaunch(reference, stream));
            probe_check(cudaGraphLaunch(candidate, stream));
        }
        probe_check(cudaStreamSynchronize(stream));
        std::array<double, 5> a{}, b{};
        for (int i = 0; i < 5; ++i) {
            if (i % 2) { b[i] = time(candidate); a[i] = time(reference); }
            else { a[i] = time(reference); b[i] = time(candidate); }
        }
        return compare_kernel_samples(a, b);
    }
};
} // namespace slave::native
