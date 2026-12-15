#include "kv_ssd.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "ggml-alloc.h"
#include <numeric>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace qwenedge::native {
namespace {

using SteadyClock = std::chrono::steady_clock;

uint64_t elapsed_us(SteadyClock::time_point a, SteadyClock::time_point b = SteadyClock::now()) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
}

constexpr uint32_t kPageCells = 4;
constexpr size_t kSectorAlign = 4096;
constexpr size_t kDefaultGapPages = 1;
constexpr size_t kDefaultOverreadPct = 50;
constexpr size_t kDefaultIoReaders = 8;
constexpr size_t kDefaultWritebackBytes = 32ull << 20;

size_t round_up(size_t n, size_t align) {
    return (n + align - 1) / align * align;
}

inline void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

struct AlignedBytes {
    uint8_t *data = nullptr;
    size_t cap = 0;

    AlignedBytes() = default;
    AlignedBytes(const AlignedBytes &) = delete;
    AlignedBytes &operator=(const AlignedBytes &) = delete;
    AlignedBytes(AlignedBytes &&o) noexcept : data(o.data), cap(o.cap) {
        o.data = nullptr;
        o.cap = 0;
    }
    AlignedBytes &operator=(AlignedBytes &&o) noexcept {
        if (this != &o) {
            reset();
            data = o.data;
            cap = o.cap;
            o.data = nullptr;
            o.cap = 0;
        }
        return *this;
    }
    ~AlignedBytes() { reset(); }

    void reset() {
        if (data) {
#ifdef _WIN32
            _aligned_free(data);
#else
            std::free(data);
#endif
            data = nullptr;
            cap = 0;
        }
    }

    void reserve(size_t bytes) {
        if (bytes <= cap)
            return;
        reset();
        const size_t aligned = round_up(bytes, kSectorAlign);
#ifdef _WIN32
        void *p = _aligned_malloc(aligned, kSectorAlign);
        if (!p)
            throw std::bad_alloc();
#else
        void *p = nullptr;
        if (posix_memalign(&p, kSectorAlign, aligned) != 0)
            throw std::bad_alloc();
#endif
        data = static_cast<uint8_t *>(p);
        cap = aligned;
    }
};

#ifdef _WIN32
struct ThreadOverlappedEvent {
    HANDLE handle = nullptr;
    ThreadOverlappedEvent() {
        handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!handle)
            throw std::runtime_error("CreateEventW failed for QSA SSD I/O");
    }
    ~ThreadOverlappedEvent() {
        if (handle)
            CloseHandle(handle);
    }
};

HANDLE tls_io_event() {
    thread_local ThreadOverlappedEvent ev;
    ResetEvent(ev.handle);
    return ev.handle;
}
#endif

struct PageRun {
    uint32_t begin = 0;
    uint32_t count = 0;
    size_t staging = 0;
};

struct SsdFile {
#ifdef _WIN32
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    bool unbuffered = false;
    std::atomic<uint64_t> phys_read_bytes{0}, phys_read_ops{0};
    std::atomic<uint64_t> phys_write_bytes{0}, phys_write_ops{0};

    ~SsdFile() {
#ifdef _WIN32
        if (handle != INVALID_HANDLE_VALUE)
            CloseHandle(handle);
#else
        if (fd >= 0)
            close(fd);
#endif
    }

    void open(const std::filesystem::path &dir, int il, uint64_t instance_id) {
#ifdef _WIN32
        if (handle != INVALID_HANDLE_VALUE)
            return;
        const auto filename = "qsa-kv-L" + std::to_string(il) + "-" +
                              std::to_string(GetCurrentProcessId()) + "-" +
                              std::to_string(instance_id) + ".bin";
        const auto full = dir / filename;
        const std::wstring wpath = full.wstring();
        const DWORD base_flags = FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE;

        handle = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, CREATE_ALWAYS, base_flags | FILE_FLAG_NO_BUFFERING, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
            unbuffered = true;
            return;
        }
        handle = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, CREATE_ALWAYS, base_flags, nullptr);
        if (handle == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Failed to open QSA SSD archive file: " + full.string());
#else
        if (fd >= 0)
            return;
        (void)instance_id;
        std::string pattern = (dir / ("qsa-kv-L" + std::to_string(il) + "-XXXXXX")).string();
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
#ifdef O_DIRECT
        fd = mkostemp(buf.data(), O_CLOEXEC | O_DIRECT);
        if (fd >= 0)
            unbuffered = true;
#endif
        if (fd < 0)
            fd = mkstemp(buf.data());
        if (fd < 0)
            throw std::runtime_error("Failed to open QSA SSD archive file: " + pattern);
        unlink(buf.data());
#endif
    }

    void transfer(bool writing, uint64_t offset, uint8_t *data, size_t size) {
        if (!size)
            return;
#ifdef _WIN32
        HANDLE ev = tls_io_event();
        while (size > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(size, 64u << 20));
            ResetEvent(ev);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(offset & 0xffffffffull);
            ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
            ov.hEvent = ev;

            DWORD done = 0;
            BOOL ok = writing ? WriteFile(handle, data, chunk, &done, &ov)
                              : ReadFile(handle, data, chunk, &done, &ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING)
                    throw std::runtime_error(std::string(writing ? "QSA SSD WriteFile error " : "QSA SSD ReadFile error ") +
                                             std::to_string(err));
                if (!GetOverlappedResult(handle, &ov, &done, TRUE))
                    throw std::runtime_error(std::string(writing ? "QSA SSD Overlapped Write error " : "QSA SSD Overlapped Read error ") +
                                             std::to_string(GetLastError()));
            }
            if (done == 0 || (unbuffered && (done % kSectorAlign != 0)))
                throw std::runtime_error(writing ? "Short QSA SSD write" : "Short QSA SSD read");
            if (writing) {
                phys_write_bytes.fetch_add(done, std::memory_order_relaxed);
                phys_write_ops.fetch_add(1, std::memory_order_relaxed);
            } else {
                phys_read_bytes.fetch_add(done, std::memory_order_relaxed);
                phys_read_ops.fetch_add(1, std::memory_order_relaxed);
            }
            offset += done;
            data += done;
            size -= done;
        }
#else
        while (size > 0) {
            ssize_t got = writing ? pwrite(fd, data, size, off_t(offset))
                                  : pread(fd, data, size, off_t(offset));
            if (got < 0 && errno == EINTR)
                continue;
            if (got <= 0)
                throw std::runtime_error(writing ? "QSA SSD pwrite failed" : "QSA SSD pread failed");
            if (writing) {
                phys_write_bytes.fetch_add(size_t(got), std::memory_order_relaxed);
                phys_write_ops.fetch_add(1, std::memory_order_relaxed);
            } else {
                phys_read_bytes.fetch_add(size_t(got), std::memory_order_relaxed);
                phys_read_ops.fetch_add(1, std::memory_order_relaxed);
            }
            offset += size_t(got);
            data += got;
            size -= size_t(got);
        }
#endif
    }

    template <class OnCompleteFn>
    void read_runs_batch(const PageRun *runs, size_t begin_idx, size_t end_idx,
                         uint8_t *stage_base, size_t stride, OnCompleteFn &&on_complete) {
        if (begin_idx >= end_idx)
            return;
#ifdef _WIN32
        constexpr size_t kBatch = 16;
        struct ThreadBatchEvents {
            HANDLE ev[kBatch]{};
            ThreadBatchEvents() {
                for (size_t i = 0; i < kBatch; ++i) {
                    ev[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                    if (!ev[i])
                        throw std::runtime_error("CreateEventW failed for QSA SSD batch I/O");
                }
            }
            ~ThreadBatchEvents() {
                for (HANDLE h : ev)
                    if (h)
                        CloseHandle(h);
            }
        };
        thread_local ThreadBatchEvents tls_ev;
        OVERLAPPED ovs[kBatch];
        DWORD done[kBatch]{};
        DWORD expect[kBatch]{};
        bool pending[kBatch]{};

        for (size_t base = begin_idx; base < end_idx; base += kBatch) {
            const size_t cnt = std::min<size_t>(kBatch, end_idx - base);
            uint64_t batch_bytes = 0;
            uint64_t batch_ops = 0;
            DWORD submit_err = ERROR_SUCCESS;
            size_t submitted = 0;

            for (size_t k = 0; k < cnt; ++k) {
                const auto &run = runs[base + k];
                const size_t nbytes = size_t(run.count) * stride;
                if (nbytes > (64u << 20)) {
                    transfer(false, uint64_t(run.begin) * stride, stage_base + run.staging * stride, nbytes);
                    on_complete(base + k);
                    expect[k] = 0;
                    pending[k] = false;
                    ++submitted;
                    continue;
                }
                ResetEvent(tls_ev.ev[k]);
                ovs[k] = {};
                const uint64_t off = uint64_t(run.begin) * stride;
                ovs[k].Offset = static_cast<DWORD>(off & 0xffffffffull);
                ovs[k].OffsetHigh = static_cast<DWORD>(off >> 32);
                ovs[k].hEvent = tls_ev.ev[k];
                expect[k] = static_cast<DWORD>(nbytes);
                done[k] = 0;

                BOOL ok = ReadFile(handle, stage_base + run.staging * stride, expect[k], &done[k], &ovs[k]);
                if (ok) {
                    pending[k] = false;
                } else {
                    const DWORD err = GetLastError();
                    if (err == ERROR_IO_PENDING) {
                        pending[k] = true;
                    } else {
                        submit_err = err;
                        break;
                    }
                }
                ++submitted;
            }

            DWORD wait_err = ERROR_SUCCESS;
            bool short_read = false;
            for (size_t k = 0; k < submitted; ++k) {
                if (expect[k] == 0)
                    continue;
                if (pending[k]) {
                    if (!GetOverlappedResult(handle, &ovs[k], &done[k], TRUE)) {
                        if (!wait_err)
                            wait_err = GetLastError();
                        continue;
                    }
                }
                if (done[k] == 0 || (unbuffered && (done[k] % kSectorAlign != 0))) {
                    short_read = true;
                    continue;
                }
                batch_bytes += done[k];
                ++batch_ops;
                if (!submit_err && !wait_err && !short_read)
                    on_complete(base + k);
            }
            if (batch_ops) {
                phys_read_bytes.fetch_add(batch_bytes, std::memory_order_relaxed);
                phys_read_ops.fetch_add(batch_ops, std::memory_order_relaxed);
            }
            if (submit_err)
                throw std::runtime_error("QSA SSD ReadFile error " + std::to_string(submit_err));
            if (wait_err)
                throw std::runtime_error("QSA SSD Overlapped Read error " + std::to_string(wait_err));
            if (short_read)
                throw std::runtime_error("Short QSA SSD read");
        }
#else
        for (size_t idx = begin_idx; idx < end_idx; ++idx) {
            const auto &run = runs[idx];
            transfer(false, uint64_t(run.begin) * stride, stage_base + run.staging * stride, size_t(run.count) * stride);
            on_complete(idx);
        }
#endif
    }
};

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

class KvWriteback {
    struct Record {
        uint32_t layer = 0, first = 0;
        size_t count = 0, stride = 0;
        AlignedBytes bytes;
        std::function<void(uint8_t *)> persist;
        std::exception_ptr error;
        std::atomic<bool> done{false};
    };
    using Item = std::shared_ptr<Record>;

  public:
    explicit KvWriteback(size_t budget) : limit_(budget), worker_([this] { work(); }) {}
    ~KvWriteback() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable())
            worker_.join();
    }

    size_t capacity() const { return limit_; }
    bool fits(size_t n) const { return n <= limit_; }

    const uint8_t *lookup(uint32_t layer, uint32_t page) const {
        const auto it = latest_.find(make_key(layer, page));
        if (it == latest_.end())
            return nullptr;
        const auto *r = it->second;
        return r->bytes.data + size_t(page - r->first) * r->stride;
    }

    void collect() {
        while (!owned_.empty() && owned_.front()->done.load(std::memory_order_acquire)) {
            const auto &r = owned_.front();
            if (r->error)
                std::rethrow_exception(r->error);
            for (size_t i = 0; i < r->count; ++i) {
                auto it = latest_.find(make_key(r->layer, r->first + uint32_t(i)));
                if (it != latest_.end() && it->second == r.get())
                    latest_.erase(it);
            }
            allocated_ -= r->count * r->stride;
            owned_.pop_front();
        }
    }

    void submit(uint32_t layer, uint32_t first, size_t count, size_t stride, const uint8_t *src,
                std::function<void(uint8_t *)> persist) {
        const size_t n = count * stride;
        collect();
        while (allocated_ + n > limit_) {
            wait_front();
            collect();
        }
        auto r = std::make_shared<Record>();
        r->layer = layer;
        r->first = first;
        r->count = count;
        r->stride = stride;
        r->persist = std::move(persist);
        r->bytes.reserve(n);
        std::memcpy(r->bytes.data, src, n);
        owned_.push_back(r);
        allocated_ += n;
        for (size_t i = 0; i < count; ++i)
            latest_[make_key(layer, first + uint32_t(i))] = r.get();
        {
            std::lock_guard<std::mutex> g(mu_);
            queue_.push_back(r);
        }
        cv_.notify_one();
    }

    void drain() {
        while (!owned_.empty()) {
            wait_front();
            collect();
        }
    }

  private:
    static uint64_t make_key(uint32_t layer, uint32_t page) {
        return (uint64_t(layer) << 32) | page;
    }
    void wait_front() {
        if (owned_.empty())
            return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return owned_.front()->done.load(std::memory_order_acquire); });
    }
    void work() {
        for (;;) {
            Item r;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty() && stop_)
                    return;
                r = std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                r->persist(r->bytes.data);
            } catch (...) {
                r->error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> g(mu_);
                auto *completed = r.get();
                r.reset();
                completed->done.store(true, std::memory_order_release);
            }
            cv_.notify_all();
        }
    }

    size_t limit_ = 0, allocated_ = 0;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::deque<Item> owned_, queue_;
    std::unordered_map<uint64_t, Record *> latest_;
    std::thread worker_;
};

class PrefillWindow {
  public:
    int layer = -1;
    ~PrefillWindow() { reset(); }

    static bool fits(size_t pages, size_t stride, size_t budget) {
        return stride > 0 && stride <= budget && pages > 0 && pages < UINT32_MAX &&
               pages <= budget / (sizeof(uint32_t) + 1);
    }

    template <class EligibleFn, class ReadFn>
    void start(int target_layer, size_t pages, size_t stride, size_t budget,
               EligibleFn eligible, ReadFn read_fn) {
        reset();
        if (!fits(pages, stride, budget))
            return;
        const size_t max_cold = (budget - pages * (sizeof(uint32_t) + 1)) / stride;
        if (!max_cold)
            return;
        std::vector<uint32_t> wanted(pages, UINT32_MAX);
        size_t cold = 0;
        for (size_t p = 0; p < pages; ++p) {
            if (eligible(p)) {
                if (cold == max_cold)
                    break;
                wanted[p] = uint32_t(cold++);
            }
        }
        if (!cold)
            return;
        page_bytes_ = stride;
        selected_.swap(wanted);
        data_.reserve(cold * stride);
        layer = target_layer;
        worker_ = std::thread([this, pages, stride, read_fn]() {
            const size_t max_run = std::max<size_t>(1, (1u << 20) / stride);
            size_t p = 0;
            try {
                while (p < pages && !cancel_.load(std::memory_order_relaxed)) {
                    while (p < pages && !contains(uint32_t(p)))
                        ++p;
                    if (p == pages)
                        break;
                    size_t end = p + 1;
                    while (end < pages && end - p < max_run && contains(uint32_t(end)))
                        ++end;
                    read_fn(p, end - p, data_.data + size_t(selected_[p]) * stride);
                    {
                        std::lock_guard<std::mutex> g(mu_);
                        completed_ = end;
                    }
                    cv_.notify_all();
                    p = end;
                }
            } catch (...) {
            }
            {
                std::lock_guard<std::mutex> g(mu_);
                done_ = true;
            }
            cv_.notify_all();
        });
    }

    bool contains(uint32_t p) const {
        return p < selected_.size() && selected_[p] != UINT32_MAX;
    }

    const uint8_t *get(uint32_t p) {
        if (!contains(p))
            return nullptr;
        std::unique_lock<std::mutex> lk(mu_);
        if (p >= completed_ && !done_)
            cv_.wait(lk, [&] { return p < completed_ || done_; });
        if (p >= completed_)
            return nullptr;
        return data_.data + size_t(selected_[p]) * page_bytes_;
    }

    void invalidate(uint32_t first, uint64_t end) {
        const size_t stop = std::min<uint64_t>(selected_.size(), end);
        if (first < stop) {
            for (size_t p = first; p < stop; ++p) {
                if (selected_[p] != UINT32_MAX) {
                    reset();
                    return;
                }
            }
        }
    }

    void reset() {
        if (worker_.joinable()) {
            cancel_.store(true, std::memory_order_relaxed);
            worker_.join();
        }
        cancel_.store(false, std::memory_order_relaxed);
        completed_ = 0;
        done_ = false;
        layer = -1;
        data_.reset();
        std::vector<uint32_t>().swap(selected_);
    }

  private:
    AlignedBytes data_;
    std::vector<uint32_t> selected_;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> cancel_{false};
    size_t completed_ = 0, page_bytes_ = 0;
    bool done_ = false;
};

Tensor *typed_view_3d(ggml_context *c, Tensor *arena, size_t offset, ggml_type type,
                      int64_t d0, int64_t d1, int64_t d2) {
    const size_t row = ggml_row_size(type, d0);
    const size_t bytes = row * size_t(d1) * size_t(d2);
    auto *v = ggml_view_1d(c, arena, int64_t(bytes), offset);
    v->type = type;
    v->ne[0] = d0;
    v->ne[1] = d1;
    v->ne[2] = d2;
    v->ne[3] = 1;
    v->nb[0] = ggml_type_size(type);
    v->nb[1] = row;
    v->nb[2] = row * size_t(d1);
    v->nb[3] = bytes;
    return v;
}

#ifdef QWENEDGE_HAS_CUDA
struct UploadArena {
    void *h_pinned = nullptr;
    void *d_mapped = nullptr;
    void *d_staging = nullptr;
    void *copy_stream = nullptr;
    size_t capacity = 0;

    ~UploadArena() {
        if (copy_stream)
            qsa_cuda_destroy_stream(copy_stream);
        if (h_pinned)
            qsa_cuda_free_pinned(h_pinned);
        if (d_staging)
            qsa_cuda_free_device(d_staging);
    }

    void init_once(size_t max_bytes) {
        if (capacity >= max_bytes)
            return;
        if (h_pinned)
            qsa_cuda_free_pinned(h_pinned);
        if (d_staging)
            qsa_cuda_free_device(d_staging);
        if (!copy_stream)
            copy_stream = qsa_cuda_create_stream();
        capacity = round_up(max_bytes, 1u << 20);
        qsa_cuda_alloc_mapped(&h_pinned, &d_mapped, capacity);
        qsa_cuda_alloc_device(&d_staging, capacity);
    }

    void upload(size_t bytes) {
        GGML_ASSERT(bytes <= capacity);
        qsa_cuda_upload_sync(d_staging, h_pinned, bytes, copy_stream);
    }
};
#endif

} // namespace

struct QsaSsdStore::Impl {
    struct LayerArchive {
        Impl *owner = nullptr;
        int il = 0;
        int head_dim = 0, kv_heads = 0, index_budget = 0;
        size_t kb = 0, vb = 0, cell_bytes = 0, stride = 0;
        size_t host_slots = 0;
        size_t persisted_pages = 0;
        uint32_t max_written_cell = 0;

        SsdFile file;
        AlignedBytes hot, tail;
        uint8_t *hot_data = nullptr;
        int64_t tail_id = -1;
        bool tail_dirty = false;

        std::vector<uint8_t> valid;
        std::vector<int32_t> tags, location;
        std::vector<uint8_t> referenced;
        size_t clock_hand = 0;

#ifdef QWENEDGE_HAS_CUDA
        void *d_k_cache = nullptr;
        void *d_v_cache = nullptr;
        size_t gpu_slots = 0;
        std::vector<int32_t> gpu_loc, gpu_tag;
        std::vector<uint64_t> gpu_protected;
        std::vector<uint8_t> gpu_freq;
        uint64_t gpu_epoch = 0;
        size_t gpu_hand = 1;
        size_t gpu_scan_budget = 0;
        QsaLayerDeviceCtx dev_ctx{};
#endif
        std::vector<uint8_t> cpu_stage_bytes;

        // Telemetry
        uint64_t gpu_hits = 0, gpu_misses = 0, h2d_bytes = 0;
        uint64_t host_hits = 0, dirty_hits = 0, window_hits = 0, staging_hits = 0, page_misses = 0;
        uint64_t read_ops = 0, read_bytes = 0, read_us = 0;
        uint64_t write_ops = 0, write_bytes = 0, write_us = 0;
        uint64_t ingest_us = 0, gather_us = 0, gathers = 0;

        LayerArchive(Impl *o, int layer_id) : owner(o), il(layer_id) {}
        ~LayerArchive() {
#ifdef QWENEDGE_HAS_CUDA
            if (d_k_cache)
                qsa_cuda_free_device(d_k_cache);
            if (d_v_cache)
                qsa_cuda_free_device(d_v_cache);
#endif
        }

        void init(int d, int h, int budget) {
            if (stride)
                return;
            head_dim = d;
            kv_heads = h;
            index_budget = budget;
            kb = size_t(d) * size_t(h) * sizeof(ggml_fp16_t);
            vb = kb;
            cell_bytes = kb + vb;
            stride = round_up(kPageCells * cell_bytes, kSectorAlign);

            const size_t total_pages = (size_t(owner->max_cells) + kPageCells - 1) / kPageCells;
            valid.assign(total_pages, 0);

            const size_t per_layer_host = owner->host_budget / std::max<size_t>(1, owner->qsa_layers);
            host_slots = std::min(per_layer_host / stride, total_pages);
            if (host_slots > 0) {
                hot.reserve(host_slots * stride);
                hot_data = hot.data;
                tags.assign(host_slots, -1);
                location.assign(total_pages, -1);
                referenced.assign(host_slots, 0);
            }
            tail.reserve(stride);
            file.open(owner->dir_path, il, owner->instance_id);

#ifdef QWENEDGE_HAS_CUDA
            if (owner->has_gpu) {
                const size_t dense_cap = round_up(size_t(std::min(owner->max_cells, std::max(256, budget))), 256);
                const size_t dense_rows = size_t(std::max(64, owner->max_batch_rows));
                const size_t dense_bytes = sizeof(QsaDevicePlanHeader) +
                                           dense_cap * (cell_bytes + 8 + dense_rows * sizeof(ggml_fp16_t)) + 256;

                const size_t sparse_n_sel = size_t(budget) + 3;
                const size_t tile_mult = size_t(owner->prefill_tile_cap);
                const size_t sparse_cap = round_up(
                    std::min<size_t>(size_t(owner->max_cells), std::max<size_t>(tile_mult * sparse_n_sel, 16384)), 256);
                const size_t sparse_bytes = sizeof(QsaDevicePlanHeader) +
                                            sparse_cap * (cell_bytes + 8 + 64 * sizeof(ggml_fp16_t)) + 256;
                owner->upload.init_once(std::max(dense_bytes, sparse_bytes));

                if (owner->gpu_budget > 0) {
                    const size_t per_layer_gpu = owner->gpu_budget / std::max<size_t>(1, owner->qsa_layers);
                    const size_t want_slots = per_layer_gpu / cell_bytes;
                    if (want_slots >= 64) {
                        gpu_slots = std::min<size_t>(size_t(owner->max_cells) + 1, want_slots);
                        qsa_cuda_alloc_device(&d_k_cache, gpu_slots * kb);
                        qsa_cuda_alloc_device(&d_v_cache, gpu_slots * vb);
                        qsa_cuda_memset_device(d_k_cache, 0, kb);
                        qsa_cuda_memset_device(d_v_cache, 0, vb);
                        gpu_loc.assign(owner->max_cells, -1);
                        gpu_tag.assign(gpu_slots, -1);
                        gpu_protected.assign(gpu_slots, 0);
                        gpu_freq.assign(gpu_slots, 0);
                    }
                }
                dev_ctx.d_k_cache = d_k_cache;
                dev_ctx.d_v_cache = d_v_cache;
                dev_ctx.d_staging = owner->upload.d_staging;
                dev_ctx.d_mailbox_staging = owner->upload.d_mapped;
                dev_ctx.d_mailbox = owner->dev_mailbox;
                dev_ctx.row_bytes = int(kb);
            }
#endif
        }

        void gpu_invalidate(uint32_t cell) {
#ifdef QWENEDGE_HAS_CUDA
            if (cell < gpu_loc.size() && gpu_loc[cell] > 0) {
                const int32_t slot = gpu_loc[cell];
                if (size_t(slot) < gpu_tag.size() && gpu_tag[slot] == int32_t(cell)) {
                    gpu_tag[slot] = -1;
                    gpu_freq[slot] = 0;
                }
                gpu_loc[cell] = -1;
            }
#else
            (void)cell;
#endif
        }

#ifdef QWENEDGE_HAS_CUDA
        void next_gpu_epoch() {
            if (++gpu_epoch == 0) {
                std::fill(gpu_protected.begin(), gpu_protected.end(), 0);
                ++gpu_epoch;
            }
            gpu_scan_budget = 0;
        }

        int32_t alloc_gpu_slot(uint32_t cell, uint8_t init_freq = 1) {
            if (gpu_slots <= 1)
                return -1;
            const size_t max_scan = 2 * (gpu_slots - 1);
            while (gpu_scan_budget < max_scan) {
                const size_t cand = gpu_hand;
                if (++gpu_hand == gpu_slots)
                    gpu_hand = 1;
                ++gpu_scan_budget;
                if (gpu_protected[cand] == gpu_epoch)
                    continue;
                if (gpu_tag[cand] >= 0 && gpu_freq[cand] > 0) {
                    --gpu_freq[cand];
                    continue;
                }
                gpu_protected[cand] = gpu_epoch;
                if (gpu_tag[cand] >= 0)
                    gpu_loc[gpu_tag[cand]] = -1;
                gpu_tag[cand] = int32_t(cell);
                gpu_loc[cell] = int32_t(cand);
                gpu_freq[cand] = init_freq;
                return int32_t(cand);
            }
            return -1;
        }
#endif

        const uint8_t *cached(uint32_t page, bool demand = false) {
            if (tail_id == int64_t(page))
                return tail.data;
            if (owner->writeback) {
                if (const auto *dirty = owner->writeback->lookup(uint32_t(il), page))
                    return dirty;
            }
            if (!host_slots || page >= location.size())
                return nullptr;
            const int32_t slot = location[page];
            if (slot < 0)
                return nullptr;
            if (demand)
                referenced[slot] = 1;
            return hot_data + size_t(slot) * stride;
        }

        void keep(uint32_t page, const uint8_t *ptr, bool demand = false) {
            if (!host_slots || page >= location.size())
                return;
            int32_t slot = location[page];
            if (slot < 0) {
                while (referenced[clock_hand]) {
                    referenced[clock_hand] = 0;
                    clock_hand = (clock_hand + 1) % host_slots;
                }
                slot = int32_t(clock_hand);
                clock_hand = (clock_hand + 1) % host_slots;
                if (tags[slot] >= 0)
                    location[tags[slot]] = -1;
                location[page] = slot;
                tags[slot] = int32_t(page);
            }
            if (demand)
                referenced[slot] = 1;
            std::memcpy(hot_data + size_t(slot) * stride, ptr, stride);
        }

        void write_pages(uint32_t first, size_t count, uint8_t *ptr) {
            if (!count)
                return;
            if (auto *w = owner->find_window(il))
                w->invalidate(first, uint64_t(first) + count);
            owner->invalidate_last_ssd(il, first, uint32_t(first + count));
            const auto t0 = SteadyClock::now();
            if (owner->writeback && owner->writeback->fits(stride)) {
                const size_t max_units = std::max<size_t>(1, owner->writeback->capacity() / stride);
                for (size_t i = 0; i < count; i += max_units) {
                    const size_t n = std::min(max_units, count - i);
                    const uint32_t begin = first + uint32_t(i);
                    owner->writeback->submit(uint32_t(il), begin, n, stride, ptr + i * stride,
                                             [this, begin, n](uint8_t *data) {
                                                 file.transfer(true, uint64_t(begin) * stride, data, n * stride);
                                             });
                }
            } else {
                if (owner->writeback)
                    owner->writeback->drain();
                file.transfer(true, uint64_t(first) * stride, ptr, count * stride);
            }
            persisted_pages = std::max(persisted_pages, size_t(first) + count);
            write_us += elapsed_us(t0);
            ++write_ops;
            write_bytes += count * stride;
        }

        void flush_tail() {
            if (tail_dirty && tail_id >= 0) {
                write_pages(uint32_t(tail_id), 1, tail.data);
                keep(uint32_t(tail_id), tail.data);
                tail_dirty = false;
            }
            tail_id = -1;
        }

        void ingest_raw(const uint8_t *keys, const uint8_t *vals, const int32_t *pos, int n,
                        size_t k_row_stride, size_t v_row_stride, bool preserve_gpu_cur) {
            const auto t0 = SteadyClock::now();
            if (owner->writeback)
                owner->writeback->collect();
            if (n <= 0)
                return;
            const uint32_t first_cell = uint32_t(pos[0]);
            const uint32_t end_cell = first_cell + uint32_t(n);
            if (end_cell > uint32_t(owner->max_cells))
                throw std::runtime_error("QSA SSD write exceeds configured context capacity");

            if (end_cell < max_written_cell) {
                for (uint32_t c = end_cell; c < max_written_cell; ++c) {
                    valid[c / kPageCells] &= uint8_t(~(1u << (c % kPageCells)));
                    gpu_invalidate(c);
                }
            }
            max_written_cell = end_cell;

            const uint32_t p0 = first_cell / kPageCells;
            const uint32_t p_last = (end_cell - 1) / kPageCells;
            const size_t pages = size_t(p_last - p0 + 1);

            if (tail_id >= 0 && (tail_id < int64_t(p0) || tail_id > int64_t(p_last)))
                flush_tail();
            if (auto *w = owner->find_window(il))
                w->invalidate(p0, uint64_t(p_last) + 1);
            owner->invalidate_last_ssd(il, p0, p_last + 1);
            if (owner->chunk_ssd_layer == il)
                owner->clear_chunk_ssd();

            auto &stage = owner->staging;
            stage.reserve(pages * stride);

            int tok = 0;
            for (uint32_t page = p0; page <= p_last; ++page) {
                uint8_t *dst = stage.data + size_t(page - p0) * stride;
                int next_tok = tok;
                uint8_t mask = 0;
                while (next_tok < n && uint32_t(pos[next_tok]) / kPageCells == page) {
                    mask |= uint8_t(1u << (uint32_t(pos[next_tok]) % kPageCells));
                    ++next_tok;
                }
                if ((valid[page] & ~mask) != 0) {
                    if (const uint8_t *old = cached(page)) {
                        std::memcpy(dst, old, stride);
                    } else {
                        const auto rt = SteadyClock::now();
                        file.transfer(false, uint64_t(page) * stride, dst, stride);
                        read_us += elapsed_us(rt);
                        ++read_ops;
                        read_bytes += stride;
                    }
                } else {
                    std::memset(dst, 0, stride);
                }
                for (; tok < next_tok; ++tok) {
                    const uint32_t c = uint32_t(pos[tok]);
                    if (!preserve_gpu_cur)
                        gpu_invalidate(c);
                    uint8_t *rec = dst + size_t(c % kPageCells) * cell_bytes;
                    std::memcpy(rec, keys + size_t(tok) * k_row_stride, kb);
                    std::memcpy(rec + kb, vals + size_t(tok) * v_row_stride, vb);
                }
                valid[page] |= mask;
            }

            const bool partial = (end_cell % kPageCells) != 0;
            const size_t disk_pages = pages - size_t(partial);
            if (disk_pages > 0) {
                write_pages(p0, disk_pages, stage.data);
                const size_t keep_start = host_slots > 0 && disk_pages > host_slots ? disk_pages - host_slots : 0;
                for (size_t j = keep_start; j < disk_pages; ++j)
                    keep(p0 + uint32_t(j), stage.data + j * stride);
            }
            if (partial) {
                std::memcpy(tail.data, stage.data + disk_pages * stride, stride);
                tail_id = int64_t(p_last);
                tail_dirty = true;
            } else if (tail_id >= int64_t(p0) && tail_id <= int64_t(p_last)) {
                tail_id = -1;
                tail_dirty = false;
            }
            ingest_us += elapsed_us(t0);
        }

        void ingest(const Tensor *k, const Tensor *v, const Tensor *positions) {
            GGML_ASSERT(k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && positions->type == GGML_TYPE_I32);
            ingest_raw(static_cast<const uint8_t *>(k->data),
                       static_cast<const uint8_t *>(v->data),
                       static_cast<const int32_t *>(positions->data),
                       int(positions->ne[0]), k->nb[2], v->nb[2], false);
        }

        std::vector<PageRun> plan_runs(const std::vector<uint32_t> &missing, const PrefillWindow *rotated,
                                       size_t &physical_pages) const {
            std::vector<PageRun> runs;
            runs.reserve(missing.size());
            const size_t max_extra = missing.size() * owner->overread_pct / 100;
            size_t extra = 0;
            physical_pages = 0;
            for (uint32_t p : missing) {
                size_t gap = 0;
                bool join = false;
                if (!runs.empty()) {
                    const auto &last = runs.back();
                    const uint32_t next = last.begin + last.count;
                    gap = p - next;
                    join = gap <= owner->gap_pages && extra + gap <= max_extra &&
                           size_t(last.count + gap + 1) * stride <= (1u << 20);
                    for (uint32_t h = next; join && h < p; ++h) {
                        if (rotated && rotated->contains(h))
                            join = false;
                    }
                }
                if (join) {
                    runs.back().count += uint32_t(gap + 1);
                    physical_pages += gap + 1;
                    extra += gap;
                } else {
                    runs.push_back({p, 1, physical_pages++});
                }
            }
            return runs;
        }

#ifdef QWENEDGE_HAS_CUDA
        void assign_promotions(const std::vector<uint32_t> &miss_cells, std::vector<int32_t> &promote, bool &any_promoted) {
            const int num_misses = int(miss_cells.size());
            promote.assign(size_t(num_misses), -1);
            any_promoted = false;
            if (gpu_slots <= 1 || num_misses <= 0)
                return;

            // Avoid self-thrashing GPU cache during huge prefill tiles when num_misses exceeds half the cache.
            const int max_budget = (num_misses > int(gpu_slots / 2))
                                       ? std::max(64, int(gpu_slots / 4))
                                       : num_misses;
            int promoted_cnt = 0;

            // Prioritize BOS sink block (0..3) and most recent missed blocks first for optimal causal locality.
            const int sink_end = std::min(num_misses, 4);
            for (int m = 0; m < sink_end && promoted_cnt < max_budget; ++m) {
                const int32_t slot = alloc_gpu_slot(miss_cells[m], 2);
                if (slot <= 0)
                    return;
                promote[m] = slot;
                any_promoted = true;
                ++promoted_cnt;
            }
            for (int m = num_misses - 1; m >= sink_end && promoted_cnt < max_budget; --m) {
                const int32_t slot = alloc_gpu_slot(miss_cells[m], 1);
                if (slot <= 0)
                    break;
                promote[m] = slot;
                any_promoted = true;
                ++promoted_cnt;
            }
        }
#endif

        // Batch-prefetch all cold SSD pages selected across an entire tiled prefill chunk in one QD128 NVMe sweep.
        void prefetch_chunk_ssd(const Tensor *all_sel, const Tensor *all_pos) {
            owner->clear_chunk_ssd();
            if (!all_sel || !all_pos || persisted_pages == 0)
                return;
            const auto t0 = SteadyClock::now();
            if (owner->writeback)
                owner->writeback->collect();

            const int total_rows = int(all_pos->ne[0]);
            const int n_sel = int(all_sel->ne[0]);
            const auto *pos = static_cast<const int32_t *>(all_pos->data);
            auto &members = owner->page_members;
            auto &cold_pages = owner->scratch_pages;
            auto &seen_pages = owner->chunk_used_pages;
            cold_pages.clear();
            seen_pages.clear();

            for (int r = 0; r < total_rows; ++r) {
                const int vis = pos[r] + 1;
                const auto *row_sel = reinterpret_cast<const int32_t *>(
                    static_cast<const uint8_t *>(all_sel->data) + size_t(r) * all_sel->nb[1]);
                for (int i = 0; i < n_sel; ++i) {
                    const int c = row_sel[i];
                    if (c < 0 || c >= vis || c >= owner->max_cells)
                        continue;
                    const uint32_t page = uint32_t(c) / kPageCells;
                    if (!members[page]) {
                        members[page] = 1;
                        seen_pages.push_back(page);
                        if (!cached(page, false))
                            cold_pages.push_back(page);
                    }
                }
            }
            for (uint32_t page : seen_pages)
                members[page] = 0;
            seen_pages.clear();

            if (cold_pages.empty())
                return;

            std::sort(cold_pages.begin(), cold_pages.end());
            size_t phys_pages = 0;
            const auto runs = plan_runs(cold_pages, nullptr, phys_pages);
            if (runs.empty())
                return;

            owner->chunk_ssd_buf.reserve(phys_pages * stride);
            const size_t workers = owner->io_pool.worker_count();
            const size_t chunk_step = std::clamp<size_t>((runs.size() + workers - 1) / workers, 1, 16);
            const auto rt = SteadyClock::now();
            owner->io_pool.run_chunks(runs.size(), chunk_step, [&](size_t b, size_t e) {
                file.read_runs_batch(runs.data(), b, e, owner->chunk_ssd_buf.data, stride, [](size_t) {});
            });
            read_us += elapsed_us(rt);
            read_ops += runs.size();
            read_bytes += phys_pages * stride;
            page_misses += cold_pages.size();

            owner->chunk_ssd_layer = il;
            seen_pages.reserve(cold_pages.size());
            size_t ri = 0;
            const size_t skip = (host_slots > 0 && cold_pages.size() > host_slots)
                                    ? (cold_pages.size() - host_slots)
                                    : 0;
            for (size_t idx = 0; idx < cold_pages.size(); ++idx) {
                const uint32_t p = cold_pages[idx];
                while (ri < runs.size() && runs[ri].begin + runs[ri].count <= p)
                    ++ri;
                GGML_ASSERT(ri < runs.size() && p >= runs[ri].begin);
                const size_t st_slot = runs[ri].staging + size_t(p - runs[ri].begin);
                owner->chunk_page_slot[p] = int32_t(st_slot);
                seen_pages.push_back(p);
                if (host_slots > 0 && idx >= skip)
                    keep(p, owner->chunk_ssd_buf.data + st_slot * stride, true);
            }
            gather_us += elapsed_us(t0);
        }

#ifdef QWENEDGE_HAS_CUDA
        // Zero-split decode mailbox gather: overlaps with GPU attn_qkv + norm + rope!
        void gather_mailbox_host(const QsaMailboxSlot &slot) {
            const auto t0 = SteadyClock::now();
            if (owner->writeback)
                owner->writeback->collect();

            const int rows = slot.rows;
            const int cap = slot.cap;
            const int32_t *pos = slot.pos;
            const uint32_t first_cell = uint32_t(pos[0]);
            const uint32_t end_cell = first_cell + uint32_t(rows);
            if (end_cell > uint32_t(owner->max_cells))
                throw std::runtime_error("QSA SSD decode exceeds configured context capacity");

            // Trim any rejected speculative cells beyond end_cell and clear stale GPU entries for [first_cell, end_cell).
            if (end_cell < max_written_cell) {
                for (uint32_t c = end_cell; c < max_written_cell; ++c) {
                    valid[c / kPageCells] &= uint8_t(~(1u << (c % kPageCells)));
                    gpu_invalidate(c);
                }
                max_written_cell = end_cell;
            }
            for (int tok = 0; tok < rows; ++tok)
                gpu_invalidate(uint32_t(pos[tok]));

            auto &cells = owner->scratch_cells;
            auto &pages = owner->scratch_pages;
            auto &members = owner->page_members;
            auto &rank = owner->cell_rank;
            cells.clear();
            pages.clear();

            if (!slot.has_sel) {
                const int max_vis = std::min(owner->max_cells, std::max(0, pos[rows - 1] + 1));
                cells.resize(size_t(max_vis));
                for (int c = 0; c < max_vis; ++c)
                    cells[c] = uint32_t(c);
            } else {
                const int n_sel = slot.n_sel;
                for (int r = 0; r < rows; ++r) {
                    const int vis = pos[r] + 1;
                    const int32_t *row_sel = slot.sel + size_t(r) * n_sel;
                    for (int i = 0; i < n_sel; ++i) {
                        const int c = row_sel[i];
                        if (c < 0 || c >= vis || c >= owner->max_cells)
                            continue;
                        const uint32_t page = uint32_t(c) / kPageCells;
                        if (!members[page])
                            pages.push_back(page);
                        members[page] |= uint8_t(1u << (uint32_t(c) % kPageCells));
                    }
                }
                std::sort(pages.begin(), pages.end());
                cells.reserve(pages.size() * kPageCells);
                for (uint32_t page : pages) {
                    const uint8_t bits = members[page];
                    for (uint32_t b = 0; b < kPageCells; ++b) {
                        if (bits & (1u << b)) {
                            const uint32_t id = page * kPageCells + b;
                            rank[id] = int32_t(cells.size());
                            cells.push_back(id);
                        }
                    }
                    members[page] = 0;
                }
            }

            const int active = int(cells.size());
            GGML_ASSERT(active <= cap);

            auto &src_ids = owner->scratch_src_ids;
            auto &miss_cells = owner->scratch_misses;
            src_ids.resize(size_t(active));
            miss_cells.clear();
            miss_cells.reserve(size_t(active));

            next_gpu_epoch();
            int cur_direct = 0;
            for (int i = 0; i < active; ++i) {
                const uint32_t c = cells[i];
                if (c >= first_cell && c < end_cell) {
                    src_ids[i] = -(kQsaDirectCurBase + int(c - first_cell));
                    ++cur_direct;
                } else if (gpu_slots > 0) {
                    const int32_t gslot = gpu_loc[c];
                    if (gslot > 0 && gpu_tag[gslot] == int32_t(c)) {
                        gpu_protected[gslot] = gpu_epoch;
                        if (gpu_freq[gslot] < 3)
                            ++gpu_freq[gslot];
                        src_ids[i] = gslot;
                    } else {
                        const int m = int(miss_cells.size());
                        miss_cells.push_back(c);
                        src_ids[i] = -(m + 1);
                    }
                } else {
                    const int m = int(miss_cells.size());
                    miss_cells.push_back(c);
                    src_ids[i] = -(m + 1);
                }
            }

            const int num_misses = int(miss_cells.size());
            gpu_hits += uint64_t(active - num_misses - cur_direct);
            gpu_misses += uint64_t(num_misses);

            // Promote fresh cells directly on GPU first, then promote missed historical cells.
            int32_t cur_prom[kQsaMaxDecodeRows];
            std::fill_n(cur_prom, kQsaMaxDecodeRows, -1);
            if (gpu_slots > 1) {
                for (int tok = 0; tok < rows; ++tok)
                    cur_prom[tok] = alloc_gpu_slot(uint32_t(pos[tok]), 2);
            }

            auto &promote = owner->scratch_promote;
            bool any_promoted = false;
            assign_promotions(miss_cells, promote, any_promoted);

            const int mask_stride = int(round_up(size_t(active), 8));
            const size_t mask_elems = size_t(mask_stride) * size_t(rows);
            const ggml_fp16_t neg_inf = ggml_fp16_t(0xfc00);

            const size_t off_k = sizeof(QsaDevicePlanHeader);
            const size_t off_v = round_up(off_k + size_t(num_misses) * kb, 16);
            const size_t off_ids = round_up(off_v + size_t(num_misses) * vb, 16);
            const size_t off_prom = round_up(off_ids + size_t(active) * sizeof(int32_t), 16);
            const size_t off_mask = round_up(off_prom + (any_promoted ? size_t(num_misses) * sizeof(int32_t) : 0), 16);
            const size_t mask_bytes = mask_elems * sizeof(ggml_fp16_t);
            const size_t total_upload = round_up(off_mask + mask_bytes, 16);

            GGML_ASSERT(total_upload <= owner->upload.capacity);
            auto *h_base = static_cast<uint8_t *>(owner->upload.h_pinned);
            auto *hdr = reinterpret_cast<QsaDevicePlanHeader *>(h_base);
            *hdr = {};
            hdr->off_missed_k = off_k;
            hdr->off_missed_v = off_v;
            hdr->off_src_ids = off_ids;
            hdr->off_promote = off_prom;
            hdr->off_mask = off_mask;
            hdr->active_cells = active;
            hdr->miss_cells = num_misses;
            hdr->has_promotions = int32_t(any_promoted);
            hdr->cur_rows = rows;
            std::memcpy(hdr->cur_promote, cur_prom, sizeof(cur_prom));
            hdr->mask_stride = mask_stride;

            auto *h_k = h_base + off_k;
            auto *h_v = h_base + off_v;
            auto *h_ids = reinterpret_cast<int32_t *>(h_base + off_ids);
            auto *h_prom = reinterpret_cast<int32_t *>(h_base + off_prom);
            auto *h_mask = reinterpret_cast<ggml_fp16_t *>(h_base + off_mask);

            if (active > 0)
                std::memcpy(h_ids, src_ids.data(), size_t(active) * sizeof(int32_t));
            if (any_promoted && num_misses > 0)
                std::memcpy(h_prom, promote.data(), size_t(num_misses) * sizeof(int32_t));

            if (mask_elems > 0) {
                std::fill_n(h_mask, mask_elems, neg_inf);
                if (!slot.has_sel) {
                    for (int r = 0; r < rows; ++r) {
                        const int vis = std::clamp(pos[r] + 1, 0, active);
                        std::fill_n(h_mask + size_t(r) * mask_stride, vis, ggml_fp16_t(0));
                    }
                } else {
                    const int n_sel = slot.n_sel;
                    for (int r = 0; r < rows; ++r) {
                        const int vis = pos[r] + 1;
                        const int32_t *row_sel = slot.sel + size_t(r) * n_sel;
                        auto *mrow = h_mask + size_t(r) * mask_stride;
                        int count_vis = 0;
                        for (int i = 0; i < n_sel; ++i) {
                            const int c = row_sel[i];
                            if (c >= 0 && c < vis && c < owner->max_cells) {
                                mrow[rank[c]] = ggml_fp16_t(0);
                                ++count_vis;
                            }
                        }
                        if (!count_vis && active > 0)
                            mrow[0] = ggml_fp16_t(0);
                    }
                }
            }

            owner->deferred_keep_pages.clear();
            owner->deferred_phys_pages = 0;
            if (num_misses > 0)
                fetch_cells_to_buffers(miss_cells, nullptr, h_k, h_v, true);

            // Mapped zero-copy staging: GPU reads d_mapped directly without WDDM stream-sync deadlocks or API overhead.
            std::atomic_thread_fence(std::memory_order_release);
            h2d_bytes += total_upload;

            gather_us += elapsed_us(t0);
            ++gathers;
        }
#endif

        void gather_host(const Tensor *sel_tile, const Tensor *tile_positions, int cap,
                         int next_prefill_layer, bool last_tile, bool cuda_assemble) {
            const auto t0 = SteadyClock::now();
            if (owner->writeback)
                owner->writeback->collect();
            if (next_prefill_layer >= 0)
                owner->rotate_prefill(il, next_prefill_layer);
            auto *rotated = owner->find_window(il);

            const int rows = int(tile_positions->ne[0]);
            const auto *pos = static_cast<const int32_t *>(tile_positions->data);

            auto &cells = owner->scratch_cells;
            auto &pages = owner->scratch_pages;
            auto &members = owner->page_members;
            auto &rank = owner->cell_rank;
            cells.clear();
            pages.clear();

            const size_t mask_elems = size_t(cap) * size_t(rows);
            const ggml_fp16_t neg_inf = ggml_fp16_t(0xfc00);

            if (!sel_tile) {
                const int max_vis = std::min(owner->max_cells, std::max(0, pos[rows - 1] + 1));
                cells.resize(size_t(max_vis));
                for (int c = 0; c < max_vis; ++c)
                    cells[c] = uint32_t(c);
            } else {
                const int n_sel = int(sel_tile->ne[0]);
                for (int r = 0; r < rows; ++r) {
                    const int vis = pos[r] + 1;
                    const auto *row_sel = reinterpret_cast<const int32_t *>(
                        static_cast<const uint8_t *>(sel_tile->data) + size_t(r) * sel_tile->nb[1]);
                    for (int i = 0; i < n_sel; ++i) {
                        const int c = row_sel[i];
                        if (c < 0 || c >= vis || c >= owner->max_cells)
                            continue;
                        const uint32_t page = uint32_t(c) / kPageCells;
                        if (!members[page])
                            pages.push_back(page);
                        members[page] |= uint8_t(1u << (uint32_t(c) % kPageCells));
                    }
                }
                std::sort(pages.begin(), pages.end());
                cells.reserve(pages.size() * kPageCells);
                for (uint32_t page : pages) {
                    const uint8_t bits = members[page];
                    for (uint32_t b = 0; b < kPageCells; ++b) {
                        if (bits & (1u << b)) {
                            const uint32_t id = page * kPageCells + b;
                            rank[id] = int32_t(cells.size());
                            cells.push_back(id);
                        }
                    }
                    members[page] = 0;
                }
            }

            const int active = int(cells.size());
            GGML_ASSERT(active <= cap);

#ifdef QWENEDGE_HAS_CUDA
            if (cuda_assemble) {
                auto &src_ids = owner->scratch_src_ids;
                auto &miss_cells = owner->scratch_misses;
                src_ids.resize(size_t(active));
                miss_cells.clear();
                miss_cells.reserve(size_t(active));

                next_gpu_epoch();
                if (gpu_slots > 0) {
                    for (int i = 0; i < active; ++i) {
                        const uint32_t c = cells[i];
                        const int32_t slot = gpu_loc[c];
                        if (slot > 0 && gpu_tag[slot] == int32_t(c)) {
                            gpu_protected[slot] = gpu_epoch;
                            if (gpu_freq[slot] < 3)
                                ++gpu_freq[slot];
                            src_ids[i] = slot;
                        } else {
                            const int m = int(miss_cells.size());
                            miss_cells.push_back(c);
                            src_ids[i] = -(m + 1);
                        }
                    }
                } else {
                    for (int i = 0; i < active; ++i) {
                        miss_cells.push_back(cells[i]);
                        src_ids[i] = -(i + 1);
                    }
                }

                const int num_misses = int(miss_cells.size());
                gpu_hits += uint64_t(active - num_misses);
                gpu_misses += uint64_t(num_misses);

                auto &promote = owner->scratch_promote;
                bool any_promoted = false;
                assign_promotions(miss_cells, promote, any_promoted);

                const size_t off_k = sizeof(QsaDevicePlanHeader);
                const size_t off_v = round_up(off_k + size_t(num_misses) * kb, 16);
                const size_t off_ids = round_up(off_v + size_t(num_misses) * vb, 16);
                const size_t off_prom = round_up(off_ids + size_t(active) * sizeof(int32_t), 16);
                const size_t off_mask = round_up(off_prom + (any_promoted ? size_t(num_misses) * sizeof(int32_t) : 0), 16);
                const int mask_stride = int(round_up(size_t(active), 8));
                const size_t compact_mask_elems = size_t(mask_stride) * size_t(rows);
                const size_t mask_bytes = compact_mask_elems * sizeof(ggml_fp16_t);
                const size_t total_upload = round_up(off_mask + mask_bytes, 16);

                GGML_ASSERT(total_upload <= owner->upload.capacity);
                auto *h_base = static_cast<uint8_t *>(owner->upload.h_pinned);
                auto *hdr = reinterpret_cast<QsaDevicePlanHeader *>(h_base);
                *hdr = {};
                hdr->off_missed_k = off_k;
                hdr->off_missed_v = off_v;
                hdr->off_src_ids = off_ids;
                hdr->off_promote = off_prom;
                hdr->off_mask = off_mask;
                hdr->active_cells = active;
                hdr->miss_cells = num_misses;
                hdr->has_promotions = int32_t(any_promoted);
                hdr->cur_rows = 0;
                hdr->mask_stride = mask_stride;

                auto *h_k = h_base + off_k;
                auto *h_v = h_base + off_v;
                auto *h_ids = reinterpret_cast<int32_t *>(h_base + off_ids);
                auto *h_prom = reinterpret_cast<int32_t *>(h_base + off_prom);
                auto *h_mask = reinterpret_cast<ggml_fp16_t *>(h_base + off_mask);

                if (active > 0)
                    std::memcpy(h_ids, src_ids.data(), size_t(active) * sizeof(int32_t));
                if (any_promoted && num_misses > 0)
                    std::memcpy(h_prom, promote.data(), size_t(num_misses) * sizeof(int32_t));

                if (compact_mask_elems > 0) {
                    std::fill_n(h_mask, compact_mask_elems, neg_inf);
                    if (!sel_tile) {
                        for (int r = 0; r < rows; ++r) {
                            const int vis = std::clamp(pos[r] + 1, 0, active);
                            std::fill_n(h_mask + size_t(r) * mask_stride, vis, ggml_fp16_t(0));
                        }
                    } else {
                        const int n_sel = int(sel_tile->ne[0]);
                        for (int r = 0; r < rows; ++r) {
                            const int vis = pos[r] + 1;
                            const auto *row_sel = reinterpret_cast<const int32_t *>(
                                static_cast<const uint8_t *>(sel_tile->data) + size_t(r) * sel_tile->nb[1]);
                            auto *mrow = h_mask + size_t(r) * mask_stride;
                            int count_vis = 0;
                            for (int i = 0; i < n_sel; ++i) {
                                const int c = row_sel[i];
                                if (c >= 0 && c < vis && c < owner->max_cells) {
                                    mrow[rank[c]] = ggml_fp16_t(0);
                                    ++count_vis;
                                }
                            }
                            if (!count_vis && active > 0)
                                mrow[0] = ggml_fp16_t(0);
                        }
                    }
                }

                if (num_misses > 0)
                    fetch_cells_to_buffers(miss_cells, rotated, h_k, h_v, false);
                if (last_tile) {
                    if (rotated)
                        rotated->reset();
                    if (owner->chunk_ssd_layer == il)
                        owner->clear_chunk_ssd();
                }

                owner->upload.upload(total_upload);
                h2d_bytes += total_upload;

                gather_us += elapsed_us(t0);
                ++gathers;
                return;
            }
#endif
            const size_t k_plane = size_t(cap) * kb;
            const size_t v_plane = size_t(cap) * vb;
            const size_t m_plane = mask_elems * sizeof(ggml_fp16_t);
            cpu_stage_bytes.assign(k_plane + v_plane + m_plane, 0);
            auto *out_k = cpu_stage_bytes.data();
            auto *out_v = out_k + k_plane;
            auto *out_m = reinterpret_cast<ggml_fp16_t *>(out_v + v_plane);
            std::fill_n(out_m, mask_elems, neg_inf);
            if (!sel_tile) {
                for (int r = 0; r < rows; ++r) {
                    const int vis = std::clamp(pos[r] + 1, 0, active);
                    std::fill_n(out_m + size_t(r) * cap, vis, ggml_fp16_t(0));
                }
            } else {
                const int n_sel = int(sel_tile->ne[0]);
                for (int r = 0; r < rows; ++r) {
                    const int vis = pos[r] + 1;
                    const auto *row_sel = reinterpret_cast<const int32_t *>(
                        static_cast<const uint8_t *>(sel_tile->data) + size_t(r) * sel_tile->nb[1]);
                    auto *mrow = out_m + size_t(r) * cap;
                    for (int i = 0; i < n_sel; ++i) {
                        const int c = row_sel[i];
                        if (c >= 0 && c < vis && c < owner->max_cells)
                            mrow[rank[c]] = ggml_fp16_t(0);
                    }
                }
            }
            if (!cells.empty())
                fetch_cells_to_buffers(cells, rotated, out_k, out_v, false);
            if (last_tile) {
                if (rotated)
                    rotated->reset();
                if (owner->chunk_ssd_layer == il)
                    owner->clear_chunk_ssd();
            }
            gather_us += elapsed_us(t0);
            ++gathers;
        }

        void commit_deferred_keep() {
            if (owner->deferred_keep_pages.empty())
                return;
            auto &stage = owner->staging;
            if (host_slots > 0) {
                const size_t total_miss = owner->deferred_keep_pages.size();
                const size_t skip = total_miss > host_slots ? (total_miss - host_slots) : 0;
                for (size_t idx = skip; idx < total_miss; ++idx) {
                    const auto [page, st_slot] = owner->deferred_keep_pages[idx];
                    keep(page, stage.data + st_slot * stride, true);
                }
            }
            const size_t phys_pages = owner->deferred_phys_pages;
            if (owner->host_budget > 0 && phys_pages > 0 && phys_pages * stride <= (8ull << 20)) {
                if (owner->last_ssd_layer != il || phys_pages >= owner->last_ssd_pages / 2) {
                    std::swap(owner->last_ssd_buf, stage);
                    owner->last_ssd_layer = il;
                    owner->last_ssd_pages = phys_pages;
                    owner->last_ssd_runs = std::move(owner->deferred_runs);
                }
            }
            owner->deferred_keep_pages.clear();
            owner->deferred_phys_pages = 0;
        }

        void fetch_cells_to_buffers(const std::vector<uint32_t> &req_cells, PrefillWindow *rotated,
                                    uint8_t *dst_k, uint8_t *dst_v, bool defer_host_keep = false) {
            struct Access {
                uint32_t page;
                size_t first, end;
                const uint8_t *src;
                size_t staging;
                bool from_window;
            };
            std::vector<Access> access;
            std::vector<size_t> hit_acc_indices;
            std::vector<size_t> miss_acc_indices;
            std::vector<uint32_t> missing;
            const size_t est_pages = (req_cells.size() + kPageCells - 1) / kPageCells;
            access.reserve(est_pages);
            hit_acc_indices.reserve(est_pages);

            for (size_t i = 0; i < req_cells.size();) {
                const uint32_t page = req_cells[i] / kPageCells;
                size_t end = i + 1;
                while (end < req_cells.size() && req_cells[end] / kPageCells == page)
                    ++end;

                const uint8_t *hit = cached(page, true);
                bool from_win = false;
                bool from_chunk_or_last = false;
                if (!hit) {
                    hit = owner->find_chunk_ssd(il, page, stride);
                    from_chunk_or_last = (hit != nullptr);
                }
                if (!hit && rotated) {
                    hit = rotated->get(page);
                    from_win = (hit != nullptr);
                }
                if (!hit && owner->host_budget > 0) {
                    hit = owner->find_last_ssd(il, page, stride);
                    from_chunk_or_last = (hit != nullptr);
                }
                if (!hit) {
                    missing.push_back(page);
                    miss_acc_indices.push_back(access.size());
                } else {
                    hit_acc_indices.push_back(access.size());
                    if (from_win) {
                        ++window_hits;
                    } else if (from_chunk_or_last) {
                        ++staging_hits;
                    } else if (owner->writeback && owner->writeback->lookup(uint32_t(il), page)) {
                        ++dirty_hits;
                    } else {
                        ++host_hits;
                    }
                }
                access.push_back({page, i, end, hit, 0, from_win});
                i = end;
            }

            auto copy_hit_slice = [&](size_t hb, size_t he) {
                for (size_t hk = hb; hk < he; ++hk) {
                    const auto &a = access[hit_acc_indices[hk]];
                    for (size_t i = a.first; i < a.end; ++i) {
                        const uint32_t cell = req_cells[i];
                        if (!(valid[a.page] & (1u << (cell % kPageCells))))
                            throw std::runtime_error("QSA SSD selected an unwritten KV cell");
                        const uint8_t *rec = a.src + size_t(cell % kPageCells) * cell_bytes;
                        std::memcpy(dst_k + i * kb, rec, kb);
                        std::memcpy(dst_v + i * vb, rec + kb, vb);
                    }
                }
            };

            // Scatter RAM/chunk/window/staging hits in parallel across IoPool when large (eliminates single-core 6 GB prefill bottleneck).
            if (!hit_acc_indices.empty()) {
                const size_t workers = owner->io_pool.worker_count();
                if (req_cells.size() >= 256 && hit_acc_indices.size() >= 32 && workers > 1) {
                    const size_t h_step = std::max<size_t>(16, (hit_acc_indices.size() + workers - 1) / workers);
                    owner->io_pool.run_chunks(hit_acc_indices.size(), h_step, copy_hit_slice);
                } else {
                    copy_hit_slice(0, hit_acc_indices.size());
                }
                for (size_t hk : hit_acc_indices) {
                    const auto &a = access[hk];
                    if (a.from_window)
                        keep(a.page, a.src, true);
                }
            }

            size_t phys_pages = 0;
            auto runs = plan_runs(missing, rotated, phys_pages);
            auto &stage = owner->staging;
            if (!runs.empty()) {
                std::vector<size_t> run_acc_begin(runs.size(), 0);
                std::vector<size_t> run_acc_end(runs.size(), 0);
                size_t mi = 0;
                for (size_t ri = 0; ri < runs.size(); ++ri) {
                    run_acc_begin[ri] = mi;
                    const uint32_t r_end = runs[ri].begin + runs[ri].count;
                    while (mi < miss_acc_indices.size()) {
                        auto &a = access[miss_acc_indices[mi]];
                        if (a.page >= r_end)
                            break;
                        a.staging = runs[ri].staging + size_t(a.page - runs[ri].begin);
                        ++mi;
                    }
                    run_acc_end[ri] = mi;
                }

                stage.reserve(phys_pages * stride);
                const size_t workers = owner->io_pool.worker_count();
                const size_t chunk_step = std::clamp<size_t>((runs.size() + workers - 1) / workers, 1, 16);
                const auto rt = SteadyClock::now();
                owner->io_pool.run_chunks(runs.size(), chunk_step, [&](size_t b, size_t e) {
                    file.read_runs_batch(runs.data(), b, e, stage.data, stride, [&](size_t ri) {
                        for (size_t k = run_acc_begin[ri]; k < run_acc_end[ri]; ++k) {
                            const auto &a = access[miss_acc_indices[k]];
                            const uint8_t *page_ptr = stage.data + a.staging * stride;
                            for (size_t i = a.first; i < a.end; ++i) {
                                const uint32_t cell = req_cells[i];
                                if (!(valid[a.page] & (1u << (cell % kPageCells))))
                                    throw std::runtime_error("QSA SSD selected an unwritten KV cell");
                                const uint8_t *rec = page_ptr + size_t(cell % kPageCells) * cell_bytes;
                                std::memcpy(dst_k + i * kb, rec, kb);
                                std::memcpy(dst_v + i * vb, rec + kb, vb);
                            }
                        }
                    });
                });
                read_us += elapsed_us(rt);
                read_ops += runs.size();
                read_bytes += phys_pages * stride;
                page_misses += missing.size();

                if (defer_host_keep) {
                    owner->deferred_keep_pages.reserve(miss_acc_indices.size());
                    for (size_t idx : miss_acc_indices)
                        owner->deferred_keep_pages.emplace_back(access[idx].page, access[idx].staging);
                    owner->deferred_phys_pages = phys_pages;
                    owner->deferred_runs = std::move(runs);
                    return;
                }

                // Avoid self-thrashing host CLOCK ring when missing.size() > host_slots: keep only the tail-most pages.
                if (host_slots > 0) {
                    const size_t total_miss = miss_acc_indices.size();
                    const size_t skip = total_miss > host_slots ? (total_miss - host_slots) : 0;
                    for (size_t idx = skip; idx < total_miss; ++idx) {
                        const auto &a = access[miss_acc_indices[idx]];
                        keep(a.page, stage.data + a.staging * stride, true);
                    }
                }

                // Preserve last SSD read buffer for back-to-back MTP steps on the same layer (up to 8 MiB).
                if (owner->host_budget > 0 && phys_pages * stride <= (8ull << 20)) {
                    if (owner->last_ssd_layer != il || phys_pages >= owner->last_ssd_pages / 2) {
                        std::swap(owner->last_ssd_buf, stage);
                        owner->last_ssd_layer = il;
                        owner->last_ssd_pages = phys_pages;
                        owner->last_ssd_runs = std::move(runs);
                    }
                }
            }
        }
    };

    static std::atomic<uint64_t> next_instance;
    uint64_t instance_id = ++next_instance;
    std::filesystem::path dir_path;
    int max_cells = 0;
    int max_batch_rows = 128;
    int prefill_tile_cap = 16;
    size_t qsa_layers = 0;
    bool has_gpu = false;
    size_t gpu_budget = 0;
    size_t host_budget = 0;
    size_t rotation_budget = 0;
    size_t gap_pages = 0;
    size_t overread_pct = 50;

    IoPool io_pool;
    std::unique_ptr<KvWriteback> writeback;
    AlignedBytes staging;
    AlignedBytes last_ssd_buf;
    int last_ssd_layer = -1;
    size_t last_ssd_pages = 0;
    std::vector<PageRun> last_ssd_runs;

    AlignedBytes chunk_ssd_buf;
    int chunk_ssd_layer = -1;
    std::vector<int32_t> chunk_page_slot;
    std::vector<uint32_t> chunk_used_pages;

    std::vector<std::pair<uint32_t, size_t>> deferred_keep_pages;
    size_t deferred_phys_pages = 0;
    std::vector<PageRun> deferred_runs;

    std::vector<uint32_t> scratch_cells, scratch_pages, scratch_misses;
    std::vector<int32_t> cell_rank, scratch_src_ids, scratch_promote;
    std::vector<uint8_t> page_members;
    std::vector<std::unique_ptr<LayerArchive>> layers;
    PrefillWindow windows[2];

#ifdef QWENEDGE_HAS_CUDA
    UploadArena upload;
    QsaMailbox *host_mailbox = nullptr;
    QsaMailbox *dev_mailbox = nullptr;
    std::thread mailbox_thread;
    std::mutex mailbox_mtx;
    std::condition_variable mailbox_cv;
    std::atomic<bool> mailbox_active{false};
    bool mailbox_stop = false;
    std::exception_ptr mailbox_error;
#endif

    Impl(Devices &devices, const std::string &dir, int cells, int archived_layers,
         int total_layers, int gpu_mb, int host_mb, int batch_rows)
        : max_cells(cells),
          max_batch_rows(std::max(1, batch_rows)),
          qsa_layers(std::max(1, archived_layers)),
          has_gpu(bool(devices.gpu)),
          gap_pages(kDefaultGapPages),
          overread_pct(kDefaultOverreadPct),
          io_pool(kDefaultIoReaders),
          layers(size_t(std::max(1, total_layers))) {
        if (dir.empty())
            throw std::invalid_argument("Empty --kv-ssd-dir path");
        dir_path = std::filesystem::path(std::u8string(dir.begin(), dir.end()));
        std::error_code ec;
        std::filesystem::create_directories(dir_path, ec);
        if (!std::filesystem::is_directory(dir_path, ec))
            throw std::invalid_argument("Invalid or non-writable --kv-ssd-dir: " + dir);

        if (host_mb < 0)
            host_budget = 256ull << 20;
        else
            host_budget = size_t(host_mb) << 20;

        if (has_gpu) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free_b, &total_b);
            if (gpu_mb < 0) {
                const size_t reserve = 640ull << 20;
                const size_t auto_bytes = free_b > reserve ? std::min<size_t>(128ull << 20, (free_b - reserve) / 2) : 0;
                gpu_budget = auto_bytes;
            } else {
                gpu_budget = size_t(gpu_mb) << 20;
            }
            const size_t after_kv = free_b > gpu_budget ? (free_b - gpu_budget) : 0;
            if (after_kv >= (1400ull << 20))
                prefill_tile_cap = 32;
        }

        writeback = std::make_unique<KvWriteback>(kDefaultWritebackBytes);

        if (host_budget > 0)
            rotation_budget = std::min<size_t>(256ull << 20, std::max<size_t>(64ull << 20, host_budget));

        cell_rank.assign(size_t(max_cells), -1);
        const size_t max_pages = (size_t(max_cells) + kPageCells - 1) / kPageCells;
        page_members.assign(max_pages, 0);
        chunk_page_slot.assign(max_pages, -1);

#ifdef QWENEDGE_HAS_CUDA
        if (has_gpu) {
            void *h_mb = nullptr, *d_mb = nullptr;
            qsa_cuda_alloc_mapped(&h_mb, &d_mb, sizeof(QsaMailbox));
            std::memset(h_mb, 0, sizeof(QsaMailbox));
            host_mailbox = static_cast<QsaMailbox *>(h_mb);
            dev_mailbox = static_cast<QsaMailbox *>(d_mb);
            mailbox_thread = std::thread([this] { mailbox_loop(); });
        }
#endif
    }

    ~Impl() {
#ifdef QWENEDGE_HAS_CUDA
        if (mailbox_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mailbox_mtx);
                mailbox_stop = true;
                mailbox_active.store(false, std::memory_order_relaxed);
            }
            mailbox_cv.notify_one();
            mailbox_thread.join();
        }
        if (host_mailbox) {
            qsa_cuda_free_pinned(host_mailbox);
            host_mailbox = nullptr;
            dev_mailbox = nullptr;
        }
#endif
        for (auto &w : windows)
            w.reset();
        try {
            drain();
        } catch (...) {
        }
    }

#ifdef QWENEDGE_HAS_CUDA
    void prepare_mailbox() {
        if (!host_mailbox)
            return;
        io_pool.set_spin_mode(true);
        {
            std::lock_guard<std::mutex> lk(mailbox_mtx);
            mailbox_active.store(true, std::memory_order_release);
        }
        mailbox_cv.notify_one();
    }

    void finish_mailbox() {
        if (!host_mailbox)
            return;
        std::atomic_ref<uint32_t> g_pub(host_mailbox->gather_published);
        std::atomic_ref<uint32_t> i_done(host_mailbox->ingest_completed);
        const uint32_t target = g_pub.load(std::memory_order_acquire);
        unsigned spins = 0;
        while (!host_mailbox->timed_out && int32_t(i_done.load(std::memory_order_acquire) - target) < 0) {
            if ((++spins & 255u) == 0)
                std::this_thread::yield();
            else
                cpu_relax();
        }
        mailbox_active.store(false, std::memory_order_release);
        io_pool.set_spin_mode(false);
        if (mailbox_error) {
            auto err = std::exchange(mailbox_error, nullptr);
            std::rethrow_exception(err);
        }
        if (host_mailbox->timed_out)
            throw std::runtime_error("QSA SSD mailbox timed out");
    }

    void mailbox_loop() {
        auto &box = *host_mailbox;
        std::atomic_ref<uint32_t> g_pub(box.gather_published);
        std::atomic_ref<uint32_t> kv_pub(box.kv_published);
        std::atomic_ref<uint32_t> g_done(box.gather_completed);
        std::atomic_ref<uint32_t> i_done(box.ingest_completed);
        uint32_t seq = 0;

        std::unique_lock<std::mutex> lock(mailbox_mtx);
        for (;;) {
            mailbox_cv.wait(lock, [this] { return mailbox_active.load(std::memory_order_relaxed) || mailbox_stop; });
            if (mailbox_stop)
                return;
            lock.unlock();

            unsigned idle_spins = 0;
            for (;;) {
                const uint32_t pub = g_pub.load(std::memory_order_acquire);
                if (pub != seq) {
                    idle_spins = 0;
                    const uint32_t cur = seq + 1;
                    try {
                        auto &slot = box.slots[cur & (kQsaMailboxRing - 1)];
                        auto &layer = *layers.at(size_t(slot.layer));
                        if (slot.op == QSA_MAILBOX_GATHER_AND_INGEST) {
                            layer.gather_mailbox_host(slot);
                            g_done.store(cur, std::memory_order_release);
                            layer.commit_deferred_keep();

                            unsigned kv_spins = 0;
                            while (!box.timed_out && int32_t(kv_pub.load(std::memory_order_acquire) - cur) < 0) {
                                if ((++kv_spins & 511u) == 0) {
                                    if (mailbox_stop)
                                        break;
                                    std::this_thread::yield();
                                } else {
                                    cpu_relax();
                                }
                            }
                            if (!box.timed_out && !mailbox_stop) {
                                layer.ingest_raw(slot.k_cur, slot.v_cur, slot.pos, slot.rows,
                                                 layer.kb, layer.vb, true);
                            }
                            i_done.store(cur, std::memory_order_release);
                        } else {
                            while (!box.timed_out && !mailbox_stop &&
                                   int32_t(kv_pub.load(std::memory_order_acquire) - cur) < 0)
                                cpu_relax();
                            if (!box.timed_out && !mailbox_stop) {
                                layer.ingest_raw(slot.k_cur, slot.v_cur, slot.pos, slot.rows,
                                                 layer.kb, layer.vb, false);
                            }
                            g_done.store(cur, std::memory_order_release);
                            i_done.store(cur, std::memory_order_release);
                        }
                    } catch (...) {
                        mailbox_error = std::current_exception();
                        box.timed_out = 1;
                        g_done.store(cur, std::memory_order_release);
                        i_done.store(cur, std::memory_order_release);
                    }
                    seq = cur;
                    continue;
                }
                if (!mailbox_active.load(std::memory_order_acquire)) {
                    if (g_pub.load(std::memory_order_acquire) == seq)
                        break;
                    continue;
                }
                if ((++idle_spins & 255u) == 0)
                    std::this_thread::yield();
                else
                    cpu_relax();
            }
            lock.lock();
        }
    }
#endif

    const uint8_t *find_chunk_ssd(int layer, uint32_t page, size_t stride) const {
        if (chunk_ssd_layer != layer || page >= chunk_page_slot.size())
            return nullptr;
        const int32_t slot = chunk_page_slot[page];
        return slot >= 0 ? (chunk_ssd_buf.data + size_t(slot) * stride) : nullptr;
    }

    void clear_chunk_ssd() {
        for (uint32_t p : chunk_used_pages)
            if (p < chunk_page_slot.size())
                chunk_page_slot[p] = -1;
        chunk_used_pages.clear();
        chunk_ssd_layer = -1;
    }

    const uint8_t *find_last_ssd(int layer, uint32_t page, size_t stride) const {
        if (last_ssd_layer != layer || last_ssd_runs.empty() || !last_ssd_buf.data)
            return nullptr;
        auto it = std::upper_bound(last_ssd_runs.begin(), last_ssd_runs.end(), page,
                                   [](uint32_t p, const PageRun &r) { return p < r.begin; });
        if (it == last_ssd_runs.begin())
            return nullptr;
        --it;
        if (page >= it->begin && page < it->begin + it->count)
            return last_ssd_buf.data + (it->staging + size_t(page - it->begin)) * stride;
        return nullptr;
    }

    void invalidate_last_ssd(int layer, uint32_t first, uint32_t end) {
        if (last_ssd_layer != layer || last_ssd_runs.empty())
            return;
        for (const auto &r : last_ssd_runs) {
            if (first < r.begin + r.count && r.begin < end) {
                last_ssd_layer = -1;
                last_ssd_pages = 0;
                last_ssd_runs.clear();
                return;
            }
        }
    }

    PrefillWindow *find_window(int layer) {
        for (auto &w : windows)
            if (w.layer == layer)
                return &w;
        return nullptr;
    }

    void rotate_prefill(int current_layer, int next_layer) {
        if (!rotation_budget || next_layer < 0 || size_t(next_layer) >= layers.size() || !layers[next_layer])
            return;
        auto &target = *layers[next_layer];
        if (!target.persisted_pages || !target.stride)
            return;
        // Skip blind full-layer sequential reads in sparse QSA regimes where chunk-wide sel-guided batching is active.
        if (target.persisted_pages * kPageCells > size_t(std::max(2048, target.index_budget)) * 2)
            return;
        const size_t bank_budget = rotation_budget / 2;
        if (!PrefillWindow::fits(target.persisted_pages, target.stride, bank_budget))
            return;
        auto &w = (windows[0].layer == current_layer) ? windows[1] : windows[0];
        w.start(next_layer, target.persisted_pages, target.stride, bank_budget,
                [&](size_t p) { return target.valid[p] == 0x0f && target.cached(uint32_t(p)) == nullptr; },
                [&](size_t first, size_t count, uint8_t *out) {
                    target.file.transfer(false, uint64_t(first) * target.stride, out, count * target.stride);
                });
    }

    LayerArchive &at(int global_layer) {
        if (global_layer < 0)
            throw std::out_of_range("Negative QSA layer index");
        if (size_t(global_layer) >= layers.size())
            layers.resize(size_t(global_layer) + 1);
        if (!layers[global_layer])
            layers[global_layer] = std::make_unique<LayerArchive>(this, global_layer);
        return *layers[global_layer];
    }

    void drain() {
#ifdef QWENEDGE_HAS_CUDA
        finish_mailbox();
#endif
        for (auto &l : layers)
            if (l && l->tail_dirty)
                l->flush_tail();
        if (writeback)
            writeback->drain();
    }

    void clear() {
#ifdef QWENEDGE_HAS_CUDA
        finish_mailbox();
#endif
        for (auto &w : windows)
            w.reset();
        clear_chunk_ssd();
        deferred_keep_pages.clear();
        deferred_phys_pages = 0;
        deferred_runs.clear();
        last_ssd_layer = -1;
        last_ssd_pages = 0;
        last_ssd_runs.clear();
        if (writeback)
            writeback->drain();
        for (auto &l : layers) {
            if (!l)
                continue;
            l->tail_id = -1;
            l->tail_dirty = false;
            l->persisted_pages = 0;
            l->max_written_cell = 0;
            std::fill(l->valid.begin(), l->valid.end(), 0);
            std::fill(l->tags.begin(), l->tags.end(), -1);
            std::fill(l->location.begin(), l->location.end(), -1);
            std::fill(l->referenced.begin(), l->referenced.end(), 0);
            l->clock_hand = 0;
#ifdef QWENEDGE_HAS_CUDA
            std::fill(l->gpu_loc.begin(), l->gpu_loc.end(), -1);
            std::fill(l->gpu_tag.begin(), l->gpu_tag.end(), -1);
            std::fill(l->gpu_protected.begin(), l->gpu_protected.end(), 0);
            std::fill(l->gpu_freq.begin(), l->gpu_freq.end(), 0);
            l->gpu_hand = 1;
#endif
        }
    }
};

std::atomic<uint64_t> QsaSsdStore::Impl::next_instance{0};

namespace {

void write_custom_op(Tensor *dst, int ith, int, void *userdata) {
    if (ith != 0)
        return;
    try {
        auto *layer = static_cast<QsaSsdStore::Impl::LayerArchive *>(userdata);
        layer->ingest(dst->src[0], dst->src[1], dst->src[2]);
        if (dst->src[3] != nullptr)
            layer->prefetch_chunk_ssd(dst->src[3], dst->src[2]);
        *static_cast<int32_t *>(dst->data) = 1;
    } catch (const std::exception &e) {
        GGML_ABORT("QSA SSD write failed: %s", e.what());
    }
}

void gather_custom_op(Tensor *dst, int ith, int, void *userdata) {
    if (ith != 0)
        return;
    try {
        auto *layer = static_cast<QsaSsdStore::Impl::LayerArchive *>(userdata);
        const bool fused_write = dst->op_params[6] != 0;
        const int cap = dst->op_params[7];
        const int next_prefill_layer = dst->op_params[8];
        const bool last_tile = dst->op_params[9] != 0;
        const bool has_sel = dst->op_params[10] != 0;
        const bool cuda_assemble = dst->op_params[11] != 0;

        if (fused_write) {
            layer->ingest(dst->src[0], dst->src[1], dst->src[2]);
            const Tensor *tile_pos = dst->src[3];
            const Tensor *sel = has_sel ? dst->src[4] : nullptr;
            layer->gather_host(sel, tile_pos, cap, next_prefill_layer, last_tile, cuda_assemble);
        } else {
            const Tensor *tile_pos = dst->src[1];
            const Tensor *sel = has_sel ? dst->src[2] : nullptr;
            layer->gather_host(sel, tile_pos, cap, next_prefill_layer, last_tile, cuda_assemble);
        }

        if (cuda_assemble) {
            *static_cast<int32_t *>(dst->data) = 1;
        } else {
            std::memcpy(dst->data, layer->cpu_stage_bytes.data(), layer->cpu_stage_bytes.size());
        }
    } catch (const std::exception &e) {
        GGML_ABORT("QSA SSD gather failed: %s", e.what());
    }
}

} // namespace

#ifdef QWENEDGE_HAS_METAL
#include "metal_kv_store.inc"
#endif

QsaSsdStore::QsaSsdStore(Devices &devices, const std::string &dir, int max_cells, int qsa_layers,
                         int total_layers, int gpu_mb, int host_mb, int max_batch_rows)
    : impl_(std::make_unique<Impl>(devices, dir, max_cells, qsa_layers, total_layers, gpu_mb, host_mb, max_batch_rows)) {}

QsaSsdStore::~QsaSsdStore() = default;

void QsaSsdStore::init_layer(int global_layer, int head_dim, int kv_heads, int index_budget) {
    impl_->at(global_layer).init(head_dim, kv_heads, index_budget);
}

void QsaSsdStore::drain() { impl_->drain(); }
void QsaSsdStore::clear() { impl_->clear(); }

void QsaSsdStore::prepare_mailbox() {
#ifdef QWENEDGE_HAS_CUDA
    impl_->prepare_mailbox();
#endif
}

void QsaSsdStore::finish_mailbox() {
#ifdef QWENEDGE_HAS_CUDA
    impl_->finish_mailbox();
#endif
}

bool QsaSsdStore::can_use_mailbox(const Devices &devices, bool cpu_kv, int global_layer,
                                  int rows, int index_budget, int compress_ratio) const {
#ifdef QWENEDGE_HAS_CUDA
    if (!devices.gpu || cpu_kv || !impl_->dev_mailbox || rows < 1 || rows > kQsaMaxDecodeRows)
        return false;
    const auto &l = impl_->at(global_layer);
    if (l.kb == 0 || l.kb > 2048 || (l.kb % 16) != 0)
        return false;
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    return n_sel <= kQsaMaxSelPerRow;
#else
    (void)devices;
    (void)cpu_kv;
    (void)global_layer;
    (void)rows;
    (void)index_budget;
    (void)compress_ratio;
    return false;
#endif
}

int QsaSsdStore::max_prefill_tile_rows(int window) const {
    if (window <= 8192)
        return 64;
    if (window <= 16384)
        return 32;
    return impl_->prefill_tile_cap;
}

Tensor *QsaSsdStore::mailbox_publish_gather(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                            int global_layer, int window, int index_budget, int compress_ratio,
                                            Tensor *positions, Tensor *sel_or_dep, bool has_sel) {
#ifdef QWENEDGE_HAS_CUDA
    const int rows = int(positions->ne[0]);
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    const int cap = has_sel
                        ? int(round_up(size_t(std::min(window, rows * n_sel)), 256))
                        : int(round_up(size_t(window), 256));
    auto *pub = qsa_cuda_mailbox_publish_gather(c, positions, sel_or_dep, impl_->dev_mailbox,
                                                global_layer, cap, has_sel);
    ggml_backend_sched_set_tensor_backend(sched, pub, devices.fast());
    return pub;
#else
    (void)c;
    (void)sched;
    (void)devices;
    (void)global_layer;
    (void)window;
    (void)index_budget;
    (void)compress_ratio;
    (void)positions;
    (void)sel_or_dep;
    (void)has_sel;
    GGML_ABORT("QSA mailbox requires CUDA");
#endif
}

QsaTileKv QsaSsdStore::mailbox_finish_gather(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                             int global_layer, int window, int index_budget, int compress_ratio,
                                             Tensor *pub_dep, Tensor *k_cur, Tensor *v_cur) {
#ifdef QWENEDGE_HAS_CUDA
    auto &l = impl_->at(global_layer);
    l.dev_ctx.d_staging = impl_->upload.d_staging;
    l.dev_ctx.d_mailbox_staging = impl_->upload.d_mapped;
    const int rows = int(k_cur->ne[2]);
    const bool has_sel = window > index_budget;
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    const int cap = has_sel
                        ? int(round_up(size_t(std::min(window, rows * n_sel)), 256))
                        : int(round_up(size_t(window), 256));

    auto *kf = k_cur->type == GGML_TYPE_F16
                   ? (ggml_is_contiguous(k_cur) ? k_cur : ggml_cont(c, k_cur))
                   : ggml_cast(c, k_cur, GGML_TYPE_F16);
    auto *vf = v_cur->type == GGML_TYPE_F16
                   ? (ggml_is_contiguous(v_cur) ? v_cur : ggml_cont(c, v_cur))
                   : ggml_cast(c, v_cur, GGML_TYPE_F16);
    ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
    ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());

    const size_t k_bytes = size_t(cap) * l.kb;
    const size_t v_bytes = size_t(cap) * l.vb;
    const size_t m_bytes = size_t(cap) * size_t(rows) * sizeof(ggml_fp16_t);
    const size_t total_bytes = k_bytes + v_bytes + m_bytes;

    auto *arena_node = qsa_cuda_mailbox_finish_gather(c, pub_dep, kf, vf, total_bytes, &l.dev_ctx, cap, rows);
    ggml_backend_sched_set_tensor_backend(sched, arena_node, devices.fast());

    QsaTileKv out{};
    out.k = typed_view_3d(c, arena_node, 0, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.v = typed_view_3d(c, arena_node, k_bytes, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.mask = typed_view_3d(c, arena_node, k_bytes + v_bytes, GGML_TYPE_F16, cap, rows, 1);
    out.cap = cap;
    return out;
#else
    (void)c;
    (void)sched;
    (void)devices;
    (void)global_layer;
    (void)window;
    (void)index_budget;
    (void)compress_ratio;
    (void)pub_dep;
    (void)k_cur;
    (void)v_cur;
    GGML_ABORT("QSA mailbox requires CUDA");
#endif
}

Tensor *QsaSsdStore::write_only(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                int global_layer, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                bool allow_mailbox) {
#ifdef QWENEDGE_HAS_CUDA
    const int rows = int(positions->ne[0]);
    if (allow_mailbox && devices.gpu && impl_->dev_mailbox && rows >= 1 && rows <= kQsaMaxDecodeRows) {
        auto &l = impl_->at(global_layer);
        if (l.kb > 0 && l.kb <= 2048 && (l.kb % 16) == 0) {
            l.dev_ctx.d_staging = impl_->upload.d_staging;
            l.dev_ctx.d_mailbox_staging = impl_->upload.d_mapped;
            auto *kf = k_cur->type == GGML_TYPE_F16
                           ? (ggml_is_contiguous(k_cur) ? k_cur : ggml_cont(c, k_cur))
                           : ggml_cast(c, k_cur, GGML_TYPE_F16);
            auto *vf = v_cur->type == GGML_TYPE_F16
                           ? (ggml_is_contiguous(v_cur) ? v_cur : ggml_cont(c, v_cur))
                           : ggml_cast(c, v_cur, GGML_TYPE_F16);
            ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());
            auto *node = qsa_cuda_mailbox_write_only(c, kf, vf, positions, &l.dev_ctx, global_layer, rows);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            return node;
        }
    }
#else
    (void)allow_mailbox;
#endif
    return write_batch(c, sched, devices, global_layer, k_cur, v_cur, positions);
}

Tensor *QsaSsdStore::write_batch(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                 int global_layer, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                 Tensor *all_sel) {
    auto &l = impl_->at(global_layer);
    auto *kf = k_cur->type == GGML_TYPE_F16 ? k_cur : ggml_cast(c, k_cur, GGML_TYPE_F16);
    auto *vf = v_cur->type == GGML_TYPE_F16 ? v_cur : ggml_cast(c, v_cur, GGML_TYPE_F16);
    if (devices.gpu) {
        ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());
    }
    Tensor *args[]{kf, vf, positions, all_sel};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, all_sel ? 4 : 3, write_custom_op, 1, &l);
    ggml_backend_sched_set_tensor_backend(sched, node, devices.cpu.get());
    ggml_set_name(node, "qsa_ssd_write");
    return node;
}

QsaTileKv QsaSsdStore::gather_tile(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                   int global_layer, int window, int index_budget, int compress_ratio,
                                   Tensor *k_cur, Tensor *v_cur, Tensor *all_positions, Tensor *written_dep,
                                   Tensor *sel_tile, Tensor *tile_positions, int next_prefill_layer, bool last_tile) {
    auto &l = impl_->at(global_layer);
    const int rows = int(tile_positions->ne[0]);
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    const int cap = sel_tile
                        ? int(round_up(size_t(std::min(window, rows * n_sel)), 256))
                        : int(round_up(size_t(window), 256));

    const size_t k_bytes = size_t(cap) * l.kb;
    const size_t v_bytes = size_t(cap) * l.vb;
    const size_t m_bytes = size_t(cap) * size_t(rows) * sizeof(ggml_fp16_t);
    const size_t total_bytes = k_bytes + v_bytes + m_bytes;

    const bool fused_write = (written_dep == nullptr);
    const bool has_sel = (sel_tile != nullptr);
#ifdef QWENEDGE_HAS_CUDA
    const bool cuda_assemble = bool(devices.gpu);
#else
    const bool cuda_assemble = false;
#endif

    Tensor *args[6]{};
    int n_args = 0;
    if (fused_write) {
        auto *kf = k_cur->type == GGML_TYPE_F16 ? k_cur : ggml_cast(c, k_cur, GGML_TYPE_F16);
        auto *vf = v_cur->type == GGML_TYPE_F16 ? v_cur : ggml_cast(c, v_cur, GGML_TYPE_F16);
        if (devices.gpu) {
            ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());
        }
        args[n_args++] = kf;
        args[n_args++] = vf;
        args[n_args++] = all_positions;
        args[n_args++] = tile_positions;
        if (has_sel)
            args[n_args++] = sel_tile;
    } else {
        args[n_args++] = written_dep;
        args[n_args++] = tile_positions;
        if (has_sel)
            args[n_args++] = sel_tile;
    }

    Tensor *arena_node = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (cuda_assemble) {
        auto *gather_node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, n_args, gather_custom_op, 1, &l);
        gather_node->op_params[6] = int(fused_write);
        gather_node->op_params[7] = cap;
        gather_node->op_params[8] = next_prefill_layer;
        gather_node->op_params[9] = int(last_tile);
        gather_node->op_params[10] = int(has_sel);
        gather_node->op_params[11] = 1;
        ggml_backend_sched_set_tensor_backend(sched, gather_node, devices.cpu.get());
        ggml_set_name(gather_node, "qsa_ssd_gather");

        QsaCudaAssembleArgs cargs{};
        cargs.d_k_cache = l.d_k_cache;
        cargs.d_v_cache = l.d_v_cache;
        cargs.d_staging = impl_->upload.d_staging;
        cargs.row_bytes = int(l.kb);
        cargs.cap = cap;
        cargs.query_rows = rows;
        arena_node = qsa_cuda_assemble_kv(c, gather_node, total_bytes, cargs);
        ggml_backend_sched_set_tensor_backend(sched, arena_node, devices.fast());
    } else
#endif
    {
        arena_node = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(total_bytes), 1, 1, 1, args, n_args, gather_custom_op, 1, &l);
        arena_node->op_params[6] = int(fused_write);
        arena_node->op_params[7] = cap;
        arena_node->op_params[8] = next_prefill_layer;
        arena_node->op_params[9] = int(last_tile);
        arena_node->op_params[10] = int(has_sel);
        arena_node->op_params[11] = 0;
        ggml_backend_sched_set_tensor_backend(sched, arena_node, devices.cpu.get());
        ggml_set_name(arena_node, "qsa_ssd_gather_cpu");
    }

    QsaTileKv out{};
    out.k = typed_view_3d(c, arena_node, 0, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.v = typed_view_3d(c, arena_node, k_bytes, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.mask = typed_view_3d(c, arena_node, k_bytes + v_bytes, GGML_TYPE_F16, cap, rows, 1);
    out.cap = cap;
    return out;
}

std::shared_ptr<QsaSsdStore> make_qsa_ssd_store(Devices &devices, const std::string &dir, int max_cells,
                                                int qsa_layers, int total_layers, int gpu_mb,
                                                int host_mb, int max_batch_rows) {
    return std::make_shared<QsaSsdStore>(devices, dir, max_cells, qsa_layers, total_layers,
                                         gpu_mb, host_mb, max_batch_rows);
}

} // namespace qwenedge::native
