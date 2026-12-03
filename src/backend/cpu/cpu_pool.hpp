#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace slave {
// A single thread submits work. Workers never wait on CUDA or allocate task objects.
class CpuPool {
public:
    using Task = void (*)(void*, std::size_t);
    explicit CpuPool(std::size_t workers);
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;
    void run(std::size_t count, Task task, void* context);
private:
    void worker();
    std::mutex mutex_;
    std::condition_variable ready_, finished_;
    std::vector<std::thread> threads_;
    Task task_ = nullptr;
    void* context_ = nullptr;
    std::atomic<std::size_t> next_{0};
    std::size_t count_ = 0, remaining_ = 0, generation_ = 0;
    bool stopping_ = false, running_ = false;
    std::exception_ptr error_;
};
}  // namespace slave
