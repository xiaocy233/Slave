#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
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

#include <cstdlib>
#include <cstdint>
#include <limits>

namespace qwenedge::native::kv {

using SteadyClock = std::chrono::steady_clock;

inline uint64_t elapsed_us(SteadyClock::time_point a, SteadyClock::time_point b = SteadyClock::now()) {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
}

constexpr uint32_t kPageCells = 4;
constexpr size_t kSectorAlign = 4096;
constexpr size_t kDefaultGapPages = 1;
constexpr size_t kDefaultOverreadPct = 50;
constexpr size_t kDefaultIoReaders = 8;
constexpr size_t kDefaultWritebackBytes = 32ull << 20;

inline size_t round_up(size_t n, size_t align) {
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

inline HANDLE tls_io_event() {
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

} // namespace qwenedge::native::kv
