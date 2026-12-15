#pragma once
#include "kernel_selection.hpp"
#include <array>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace qwenedge::native {
struct ProbeMemoryUnavailable {};
inline void probe_check(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); throw ProbeMemoryUnavailable{}; }
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Owns all writable probe state. Model weights, KV and expert cache are never written.
class KernelProbe {
    std::vector<void *> buffers;
    std::vector<cudaGraphExec_t> graphs;
    std::array<cudaEvent_t, 20> markers{};
  public:
    cudaStream_t stream = nullptr;
    KernelProbe() = default;
    KernelProbe(const KernelProbe &) = delete;
    ~KernelProbe() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto graph : graphs) cudaGraphExecDestroy(graph);
        for (auto event : markers) if (event) cudaEventDestroy(event);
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
        for (auto &event : markers) probe_check(cudaEventCreate(&event));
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
    KernelChoice compare(cudaGraphExec_t reference, cudaGraphExec_t candidate) {
        for (int i = 0; i < 2; ++i) {
            probe_check(cudaGraphLaunch(reference, stream));
            probe_check(cudaGraphLaunch(candidate, stream));
        }
        // Queue the interleaved pairs on one stream. Individual event ranges
        // stay disjoint without a host round trip between each sample.
        // Alternate AB and BA to balance first-launch effects.
        auto is_candidate = [](int i) { return i % 4 == 1 || i % 4 == 2; };
        for (int i = 0; i < 10; ++i) {
            probe_check(cudaEventRecord(markers[i*2], stream));
            probe_check(cudaGraphLaunch(is_candidate(i) ? candidate : reference, stream));
            probe_check(cudaEventRecord(markers[i*2+1], stream));
        }
        probe_check(cudaEventSynchronize(markers.back()));
        std::array<double, 5> a{}, b{};
        for (int i = 0; i < 10; ++i) {
            float ms = 0.f;
            probe_check(cudaEventElapsedTime(&ms, markers[i*2], markers[i*2+1]));
            (is_candidate(i) ? b : a)[i / 2] = ms * 1000.0;
        }
        return compare_kernel_samples(a, b);
    }
};
} // namespace qwenedge::native
