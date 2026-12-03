#include "cpu_pool.hpp"
#include <stdexcept>

namespace slave {
CpuPool::CpuPool(std::size_t workers) {
    if (workers == 0) throw std::invalid_argument("CPU pool needs at least one worker");
    threads_.reserve(workers);
    try {
        for (std::size_t i = 0; i < workers; ++i) threads_.emplace_back([this] { worker(); });
    } catch (...) {
        { std::lock_guard lock(mutex_); stopping_ = true; }
        ready_.notify_all();
        for (auto& t : threads_) t.join();
        throw;
    }
}
CpuPool::~CpuPool() {
    { std::lock_guard lock(mutex_); stopping_ = true; }
    ready_.notify_all();
    for (auto& thread : threads_) thread.join();
}
void CpuPool::run(std::size_t count, Task task, void* context) {
    std::unique_lock lock(mutex_);
    if (running_) throw std::logic_error("CPU pool already has a task group");
    if (!task && count) throw std::invalid_argument("null CPU task");
    if (!count) return;
    running_ = true; task_ = task; context_ = context;
    count_ = count; next_ = 0; remaining_ = threads_.size(); error_ = {};
    ++generation_;
    ready_.notify_all();
    finished_.wait(lock, [this] { return remaining_ == 0; });
    running_ = false;
    if (error_) std::rethrow_exception(error_);
}
void CpuPool::worker() {
    std::size_t seen = 0;
    std::unique_lock lock(mutex_);
    while (true) {
        ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
        if (stopping_) return;
        seen = generation_;
        const auto task = task_;
        void *const context = context_;
        const auto count = count_;
        lock.unlock();
        std::exception_ptr failure;
        for (auto i = next_.fetch_add(1, std::memory_order_relaxed); i < count;
             i = next_.fetch_add(1, std::memory_order_relaxed)) {
            try {
                task(context, i);
            } catch (...) {
                if (!failure)
                    failure = std::current_exception();
            }
        }
        lock.lock();
        if (failure && !error_)
            error_ = failure;
        if (--remaining_ == 0) finished_.notify_one();
    }
}
}  // namespace slave
