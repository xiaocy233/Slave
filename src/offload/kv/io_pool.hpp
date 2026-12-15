#pragma once
#include "file.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace qwenedge::native::kv {

class IoPool {
    IoPool() = default;
  public:
    // Delegation ensures a partially started pool joins its threads if
    // allocating a later worker fails.
    explicit IoPool(size_t count, bool direct_wake = false) : IoPool() {
        direct_wake_ = direct_wake;
        for (size_t i = 1; i < count; ++i) {
            threads_.emplace_back([this] {
                uint32_t prev = 0;
                for (;;) {
                    uint32_t cur = epoch_.load(std::memory_order_acquire);
                    if (cur == prev && spin_mode_.load(std::memory_order_relaxed)) {
                        for (int s = 0; s < 4096 && cur == prev && !stopping_.load(std::memory_order_relaxed); ++s) {
                            cpu_relax();
                            cur = epoch_.load(std::memory_order_acquire);
                        }
                    }
                    if (direct_wake_) {
                        if (cur == prev) {
                            epoch_.wait(prev, std::memory_order_acquire);
                            cur = epoch_.load(std::memory_order_acquire);
                        }
                        if (stopping_.load(std::memory_order_relaxed)) return;
                    } else if (cur == prev) {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait(lk, [&] {
                            cur = epoch_.load(std::memory_order_acquire);
                            return stopping_.load(std::memory_order_relaxed) || cur != prev;
                        });
                        if (stopping_.load(std::memory_order_relaxed))
                            return;
                    }
                    prev = cur;
                    execute();
                    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        if (direct_wake_) {
                            pending_.notify_one();
                        } else {
                            std::lock_guard<std::mutex> lk(done_mu_);
                            done_.notify_one();
                        }
                    }
                }
            });
        }
    }
    ~IoPool() {
        if (direct_wake_) {
            stopping_.store(true, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
            epoch_.notify_all();
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_.store(true, std::memory_order_release);
            cv_.notify_all();
        }
        for (auto &t : threads_)
            t.join();
    }
    size_t worker_count() const { return threads_.size() + 1; }
    void set_spin_mode(bool on) { spin_mode_.store(on, std::memory_order_relaxed); }

    void run_chunks(size_t n, size_t chunk_size, const std::function<void(size_t, size_t)> &fn) {
        if (n == 0)
            return;
        const size_t step = std::max<size_t>(1, chunk_size);
        if (n <= step || threads_.empty()) {
            fn(0, n);
            return;
        }
        auto publish = [&] {
            chunk_task_ = &fn;
            count_ = n;
            step_ = step;
            next_.store(0, std::memory_order_relaxed);
            error_ = nullptr;
            pending_.store(uint32_t(threads_.size()), std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_release);
        };
        // For wide sparse reads, wake all workers without a shared lock.
        // Every worker acknowledges the batch, including those finding no
        // runs left. Thus no worker can miss an epoch or outlive fn.
        if (direct_wake_) {
            publish();
            epoch_.notify_all();
        } else {
            {
                std::lock_guard<std::mutex> lk(mu_);
                publish();
            }
            cv_.notify_all();
        }
        execute();
        if (spin_mode_.load(std::memory_order_relaxed)) {
            for (int s = 0; s < 4096 && pending_.load(std::memory_order_acquire) != 0; ++s)
                cpu_relax();
        }
        if (direct_wake_) {
            while (const auto nleft = pending_.load(std::memory_order_acquire))
                pending_.wait(nleft, std::memory_order_acquire);
        } else if (pending_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
        }
        chunk_task_ = nullptr;
        if (error_)
            std::rethrow_exception(error_);
    }

    void run(size_t n, const std::function<void(size_t)> &fn) {
        run_chunks(n, 1, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i)
                fn(i);
        });
    }

  private:
    void execute() {
        const size_t step = step_;
        for (;;) {
            const size_t b = next_.fetch_add(step, std::memory_order_relaxed);
            if (b >= count_)
                return;
            const size_t e = std::min(count_, b + step);
            try {
                (*chunk_task_)(b, e);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu_);
                if (!error_)
                    error_ = std::current_exception();
            }
        }
    }
    std::mutex mu_, done_mu_, err_mu_;
    std::condition_variable cv_, done_;
    std::vector<std::thread> threads_;
    const std::function<void(size_t, size_t)> *chunk_task_ = nullptr;
    bool direct_wake_ = false;
    alignas(128) std::atomic<size_t> next_{0};
    alignas(128) std::atomic<uint32_t> pending_{0};
    alignas(128) std::atomic<uint32_t> epoch_{0};
    alignas(128) std::atomic<bool> stopping_{false}, spin_mode_{false};
    size_t count_ = 0, step_ = 1;
    std::exception_ptr error_;
};

} // namespace qwenedge::native::kv
