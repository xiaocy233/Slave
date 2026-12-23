#include "cpu_pool.hpp"
#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef __APPLE__
#include <pthread/qos.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace qwenedge {
namespace {
template<class T>
void wait_ticket(const std::atomic<T> &ticket, T seen, int spins, std::atomic<bool> *sleeping = nullptr) {
    for (int i = 0; i < spins; ++i) {
        if (ticket.load(std::memory_order_acquire) != seen) return;
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
        asm volatile("yield" ::: "memory");
#else
        std::atomic_signal_fence(std::memory_order_acq_rel);
#endif
    }
    if (sleeping) {
        sleeping->store(true, std::memory_order_seq_cst);
        if (ticket.load(std::memory_order_seq_cst) == seen)
            ticket.wait(seen, std::memory_order_acquire);
        sleeping->store(false, std::memory_order_relaxed);
    } else {
        ticket.wait(seen, std::memory_order_acquire);
    }
}
}
std::vector<int> discover_numa_physical_cores(int numa_node) {
#ifdef __linux__
    auto parse_cpulist = [](const std::string &path) -> std::vector<int> {
        std::vector<int> out;
        std::ifstream f(path);
        std::string line;
        if (!std::getline(f, line)) return out;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            const auto dash = item.find('-');
            try {
                if (dash == std::string::npos) {
                    out.push_back(std::stoi(item));
                } else {
                    int lo = std::stoi(item.substr(0, dash));
                    int hi = std::stoi(item.substr(dash + 1));
                    for (int c = lo; c <= hi && out.size() < 4096; ++c) out.push_back(c);
                }
            } catch (...) {}
        }
        return out;
    };
    std::vector<int> candidates;
    if (numa_node >= 0)
        candidates = parse_cpulist("/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist");
    if (candidates.empty())
        candidates = parse_cpulist("/sys/devices/system/cpu/online");
    if (candidates.empty()) return {};

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool has_mask = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);

    std::set<int> seen_core_key;
    std::vector<int> physical;
    for (int cpu : candidates) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) continue;
        if (has_mask && !CPU_ISSET(cpu, &allowed)) continue;
        auto siblings = parse_cpulist("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        int key = cpu;
        if (!siblings.empty()) {
            key = *std::min_element(siblings.begin(), siblings.end());
        }
        if (seen_core_key.insert(key).second) {
            physical.push_back(cpu);
        }
    }
    return physical;
#else
    (void)numa_node;
    return {};
#endif
}

CpuPool::CpuPool(std::size_t workers, int default_spins, int numa_node)
    : wait_spins_(std::clamp(default_spins, 0, 262144)),
      pin_cores_(discover_numa_physical_cores(numa_node)) {
    if (workers == 0) throw std::invalid_argument("CPU pool needs at least one worker");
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
    stopping_.store(true, std::memory_order_seq_cst);
    dispatch_.fetch_add(1ull << 16, std::memory_order_seq_cst);
    dispatch_.notify_all();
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
    done_sleeping_.store(false, std::memory_order_relaxed);
    error_ = {};
    if (participants > 1) {
        const uint64_t next_dispatch = ((++epoch_seq_) << 16) | (uint64_t(participants) & 0xffffull);
        dispatch_.store(next_dispatch, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) != 0)
            dispatch_.notify_all();
    }
    auto failure = execute(task, context, count, 0);
    while (auto pending = remaining_.load(std::memory_order_acquire))
        wait_ticket(remaining_, pending, wait_spins_, &done_sleeping_);
    if (failure) std::rethrow_exception(failure);
    if (error_) std::rethrow_exception(error_);
}
std::exception_ptr CpuPool::execute(Task task, void *context, std::size_t count, std::size_t first) {
    std::exception_ptr failure;
    if (count <= threads_.size() + 1) {
        if (first < count) {
            try {
                task(context, first);
            } catch (...) {
                failure = std::current_exception();
            }
        }
        return failure;
    }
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
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__)
    // Only pin when the GPU-local NUMA node has enough distinct physical cores for all workers.
    if (pin_cores_.size() >= threads_.size() + 1 && index < pin_cores_.size()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(pin_cores_[index], &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif
    uint64_t last_raw = 0;
    while (true) {
        uint64_t cur = last_raw;
        bool woke = false;
        for (int sp = 0; sp < wait_spins_; ++sp) {
            cur = dispatch_.load(std::memory_order_acquire);
            if (cur != last_raw) { woke = true; break; }
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
            _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
            asm volatile("yield" ::: "memory");
#else
            std::atomic_signal_fence(std::memory_order_acq_rel);
#endif
        }
        if (!woke) {
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cur = dispatch_.load(std::memory_order_seq_cst);
            if (cur == last_raw) {
                dispatch_.wait(last_raw, std::memory_order_acquire);
                cur = dispatch_.load(std::memory_order_acquire);
            }
            sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
        }
        last_raw = cur;
        if (stopping_.load(std::memory_order_acquire)) return;
        const std::size_t participants = static_cast<std::size_t>(cur & 0xffffull);
        if (index >= participants) continue;
        auto failure = execute(task_, context_, count_, index);
        if (failure) {
            std::lock_guard lock(error_mutex_);
            if (!error_) error_ = failure;
        }
        if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1 &&
            done_sleeping_.load(std::memory_order_seq_cst))
            remaining_.notify_one();
    }
}
}  // namespace qwenedge
