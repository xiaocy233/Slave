#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace qwenedge {
// Discover distinct physical core CPU IDs within a Linux NUMA node (intersected with
// current process CPU affinity). Returns empty on non-Linux or if topology is unavailable.
std::vector<int> discover_numa_physical_cores(int numa_node = -1);

// A single thread submits work. Workers never wait on CUDA or allocate task objects.
class CpuPool {
public:
    using Task = void (*)(void*, std::size_t);
    explicit CpuPool(std::size_t workers, int default_spins = 0, int numa_node = -1);
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;
    void run(std::size_t count, Task task, void* context);
private:
    void worker(std::size_t index);
    std::exception_ptr execute(Task task, void *context, std::size_t count, std::size_t first);
    void stop();
    // Packs (epoch << 16) | participants so worker wake + participation check is atomic and ABA-free.
    alignas(64) std::atomic<uint64_t> dispatch_{0};
    alignas(64) std::atomic<unsigned> sleeping_workers_{0};
    uint64_t epoch_seq_{0};
    std::atomic_flag submitting_{};
    std::mutex error_mutex_;
    std::vector<std::thread> threads_;
    Task task_ = nullptr;
    void* context_ = nullptr;
    std::size_t count_ = 0;
    alignas(64) std::atomic<std::size_t> next_{0};
    alignas(64) std::atomic<std::size_t> remaining_{0};
    alignas(64) std::atomic<bool> done_sleeping_{false};
    const int wait_spins_;
    std::vector<int> pin_cores_;
    std::atomic<bool> stopping_{false};
    std::exception_ptr error_;
};
}  // namespace qwenedge
