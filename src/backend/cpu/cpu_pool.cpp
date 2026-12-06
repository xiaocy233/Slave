#include "cpu_pool.hpp"
#include <algorithm>
#include <cstdlib>
#include <bit>
#include <stdexcept>
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace slave {
namespace {
template<class T>
void wait_ticket(const std::atomic<T> &ticket, T seen, int spins, std::atomic<bool> *parked = nullptr) {
    for (int i = 0; i < spins; ++i) {
        if (ticket.load(std::memory_order_acquire) != seen) return;
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#else
        std::atomic_signal_fence(std::memory_order_acq_rel);
#endif
    }
    if (!parked) {
        ticket.wait(seen,std::memory_order_acquire);
        return;
    }
    // Publish intent before rechecking the ticket. The same ordering on
    // the submitter guarantees either a changed ticket or a notification.
    parked->store(true,std::memory_order_seq_cst);
    if (ticket.load(std::memory_order_seq_cst) == seen) ticket.wait(seen,std::memory_order_acquire);
    parked->store(false,std::memory_order_release);
}
}
void CpuPool::pin_worker(std::size_t index) {
#ifdef _WIN32
    const char *setting = std::getenv("SLAVE_CPU_PIN_WORKERS");
    if (!setting || !std::atoi(setting)) return;
    // Pin only private worker threads, and only to physical cores already
    // available to this process. Leave other processor groups untouched.
    GROUP_AFFINITY group{};
    DWORD_PTR allowed, system;
    if (!GetThreadGroupAffinity(GetCurrentThread(),&group) ||
        !GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system)) return;
    DWORD bytes=0;
    GetLogicalProcessorInformationEx(RelationProcessorCore,nullptr,&bytes);
    if (!bytes) return;
    std::vector<unsigned char> info(bytes);
    auto *list=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(info.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore,list,&bytes)) return;
    std::vector<DWORD_PTR> cores;
    for (DWORD pos=0; pos<bytes;) {
        auto &item=*reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(info.data()+pos);
        for (int g=0;g<item.Processor.GroupCount;++g) {
            const auto &cg=item.Processor.GroupMask[g];
            const DWORD_PTR options=allowed & group.Mask & cg.Mask;
            if (cg.Group==group.Group && options) cores.push_back(DWORD_PTR(1)<<std::countr_zero(options));
        }
        pos+=item.Size;
    }
    if (index<cores.size()) SetThreadAffinityMask(GetCurrentThread(),cores[index]);
#else
    (void)index;
#endif
}
CpuPool::CpuPool(std::size_t workers, int default_spins)
    : wait_spins_([default_spins] {
        const char *value = std::getenv("SLAVE_CPU_POOL_SPINS");
        return std::clamp(value ? std::atoi(value) : default_spins,0,65536);
    }()), dispatch_mode_([] {
        const char *setting = std::getenv("SLAVE_CPU_DISPATCH");
        return setting ? std::atoi(setting) & 3 : 0;
    }()) {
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
        if (dispatch_mode_ & 2) {
            signal.ticket.fetch_add(1,std::memory_order_seq_cst);
            if (signal.parked.load(std::memory_order_seq_cst)) signal.ticket.notify_one();
        } else {
            signal.ticket.fetch_add(1,std::memory_order_release);
            signal.ticket.notify_one();
        }
    }
    auto failure = execute(task, context, count, 0);
    while (auto pending = remaining_.load(std::memory_order_acquire))
        wait_ticket(remaining_,pending,wait_spins_);
    if (failure) std::rethrow_exception(failure);
    if (error_) std::rethrow_exception(error_);
}
std::exception_ptr CpuPool::execute(Task task, void *context, std::size_t count, std::size_t first) {
    std::exception_ptr failure;
    const bool one_task = (dispatch_mode_ & 1) && count <= threads_.size() + 1;
    for (auto i = first; i < count; i = one_task ? count : next_.fetch_add(1, std::memory_order_relaxed)) {
        try {
            task(context, i);
        } catch (...) {
            if (!failure) failure = std::current_exception();
        }
    }
    return failure;
}
void CpuPool::worker(std::size_t index) {
    pin_worker(index);
    auto &ticket = signals_[index - 1].ticket;
    unsigned seen = 0;
    while (true) {
        wait_ticket(ticket,seen,wait_spins_,(dispatch_mode_ & 2) ? &signals_[index-1].parked : nullptr);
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
