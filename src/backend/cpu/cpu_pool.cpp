#include "cpu_pool.hpp"
#include <algorithm>
#include <stdexcept>
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace slave {
namespace {
template<class T>
void wait_ticket(const std::atomic<T> &ticket, T seen, int spins) {
    for (int i = 0; i < spins; ++i) {
        if (ticket.load(std::memory_order_acquire) != seen) return;
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#else
        std::atomic_signal_fence(std::memory_order_acq_rel);
#endif
    }
    ticket.wait(seen, std::memory_order_acquire);
}
}
CpuPool::CpuPool(std::size_t workers, int default_spins)
    : wait_spins_(std::clamp(default_spins, 0, 65536)) {
    if (workers == 0) throw std::invalid_argument("CPU pool needs at least one worker");
    signals_ = std::make_unique<Signal[]>(workers - 1);
    threads_.reserve(workers - 1);
    try {
        for (std::size_t i = 1; i < workers; ++i) threads_.emplace_back([this, i] { worker(i); });
    } catch (...) {
        stop();
        throw;
    }
}
CpuPool::~CpuPool() { stop(); }
void CpuPool::stop() {
    stopping_.store(true);
    for (std::size_t i = 0; i < threads_.size(); ++i) {
        signals_[i].ticket.fetch_add(1, std::memory_order_seq_cst);
        signals_[i].ticket.notify_one();
    }
    for (auto& thread : threads_) thread.join();
}
void CpuPool::run(std::size_t count, Task task, void* context) {
    if (submitting_.test_and_set(std::memory_order_acquire))
        throw std::logic_error("CPU pool already has a task group");
    struct Submission {
        std::atomic_flag &flag;
        ~Submission() { flag.clear(std::memory_order_release); }
    } submission{submitting_};
    if (!task && count) throw std::invalid_argument("null CPU task");
    if (!count) return;
    task_ = task; context_ = context;
    count_ = count;
    const auto participants = std::min(count, threads_.size() + 1);
    next_.store(participants, std::memory_order_relaxed);
    remaining_.store(participants - 1, std::memory_order_relaxed);
    error_ = {};
    // A worker receives a new ticket only after it completed the previous
    // one. Unused workers need no notification and never read this group.
    for (std::size_t i = 0; i + 1 < participants; ++i) {
        auto &signal = signals_[i];
        signal.ticket.fetch_add(1, std::memory_order_release);
        signal.ticket.notify_one();
    }
    auto failure = execute(task, context, count, 0);
    while (auto pending = remaining_.load(std::memory_order_acquire))
        wait_ticket(remaining_, pending, wait_spins_);
    if (failure) std::rethrow_exception(failure);
    if (error_) std::rethrow_exception(error_);
}
std::exception_ptr CpuPool::execute(Task task, void *context, std::size_t count, std::size_t first) {
    std::exception_ptr failure;
    for (auto i = first; i < count; i = next_.fetch_add(1, std::memory_order_relaxed)) {
        try {
            task(context, i);
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    return failure;
}
void CpuPool::worker(std::size_t index) {
    auto &ticket = signals_[index - 1].ticket;
    unsigned seen = 0;
    while (true) {
        wait_ticket(ticket, seen, wait_spins_);
        seen = ticket.load(std::memory_order_acquire);
        if (stopping_.load(std::memory_order_relaxed)) return;
        auto failure = execute(task_, context_, count_, index);
        if (failure) {
            std::lock_guard lock(error_mutex_);
            if (!error_) error_ = failure;
        }
        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1)
            remaining_.notify_one();
    }
}
}  // namespace slave
