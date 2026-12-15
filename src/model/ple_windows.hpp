#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwenedge::native {
// Read only the pages containing requested PLE rows. The bounded cache owns
// row bytes, not mapped pages; OS file-cache eviction cannot invalidate it.
class WindowsPleReader {
    static constexpr size_t page = 4096, depth = 32, cache_rows = 131072;
    HANDLE file_ = INVALID_HANDLE_VALUE;
    std::array<OVERLAPPED, depth> requests_{};
    unsigned char *buffers_ = nullptr;
    uint64_t offset_, rows_;
    size_t stride_;
    std::vector<uint32_t> keys_;
    std::vector<unsigned char> cache_;
    std::mutex mutex_;
    struct Use { uint64_t offset; uint32_t row; size_t output; };
    struct Job { uint64_t offset; DWORD bytes; size_t first, last; };
    static size_t slot(uint32_t row) { return (row * 2654435761u) & (cache_rows - 1); }
    void close() noexcept {
        if (file_ != INVALID_HANDLE_VALUE) {
            CancelIoEx(file_, nullptr);
            for (auto &r : requests_) if (r.hEvent) {
                DWORD bytes = 0; GetOverlappedResult(file_, &r, &bytes, TRUE);
            }
            CloseHandle(file_); file_ = INVALID_HANDLE_VALUE;
        }
        for (auto &r : requests_) if (r.hEvent) { CloseHandle(r.hEvent); r.hEvent = nullptr; }
        if (buffers_) { VirtualFree(buffers_, 0, MEM_RELEASE); buffers_ = nullptr; }
    }
public:
    WindowsPleReader(const std::string &path, uint64_t offset, uint64_t rows, size_t stride)
        : offset_(offset), rows_(rows), stride_(stride), keys_(cache_rows, UINT32_MAX), cache_(cache_rows * stride) {
        if (!stride || stride > page || rows > UINT32_MAX) throw std::runtime_error("Invalid direct PLE layout");
        try {
            const std::filesystem::path name(std::u8string(path.begin(), path.end()));
            file_ = CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open direct PLE file");
            buffers_ = static_cast<unsigned char *>(VirtualAlloc(nullptr, depth * 2 * page, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!buffers_) throw std::bad_alloc();
            for (auto &r : requests_) {
                r.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!r.hEvent) throw std::runtime_error("Cannot create direct PLE event");
                r.Internal = 0; // A never-submitted request is complete for cleanup.
            }
        } catch (...) { close(); throw; }
    }
    WindowsPleReader(const WindowsPleReader &) = delete;
    ~WindowsPleReader() { close(); }
    bool missing(std::span<const int> rows) {
        std::lock_guard lock(mutex_);
        for (int row : rows)
            if (row < 0 || uint64_t(row) >= rows_ || keys_[slot(uint32_t(row))] != uint32_t(row)) return true;
        return false;
    }
    void gather(std::span<const int> rows, void *destination) {
        std::lock_guard lock(mutex_);
        auto *dst = static_cast<unsigned char *>(destination);
        std::vector<Use> pending;
        pending.reserve(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto row = uint32_t(rows[i]);
            if (rows[i] < 0 || row >= rows_) throw std::runtime_error("Direct PLE row out of range");
            const auto at = slot(row);
            if (keys_[at] == row) {
                std::memcpy(dst + i * stride_, cache_.data() + at * stride_, stride_);
            } else {
                pending.push_back({offset_ + uint64_t(row) * stride_, row, i});
            }
        }
        std::sort(pending.begin(), pending.end(), [](const Use &a, const Use &b) { return a.offset < b.offset; });
        std::vector<Job> jobs;
        for (size_t i = 0; i < pending.size();) {
            const auto base = pending[i].offset / page * page;
            size_t last = i + 1;
            uint64_t end = pending[i].offset + stride_;
            while (last < pending.size() && pending[last].offset / page * page == base) {
                end = pending[last++].offset + stride_;
            }
            jobs.push_back({base, DWORD((end - base + page - 1) / page * page), i, last});
            i = last;
        }
        for (size_t first = 0; first < jobs.size(); first += depth) {
            const auto count = std::min(depth, jobs.size() - first);
            for (size_t i = 0; i < count; ++i) {
                const auto &job = jobs[first + i]; auto &r = requests_[i];
                HANDLE event = r.hEvent; r = {}; r.hEvent = event; ResetEvent(event);
                r.Offset = DWORD(job.offset); r.OffsetHigh = DWORD(job.offset >> 32);
                if (!ReadFile(file_, buffers_ + i * 2 * page, job.bytes, nullptr, &r) && GetLastError() != ERROR_IO_PENDING)
                    throw std::runtime_error("Direct PLE read submission failed");
            }
            for (size_t i = 0; i < count; ++i) {
                DWORD bytes = 0;
                if (!GetOverlappedResult(file_, &requests_[i], &bytes, TRUE))
                    throw std::runtime_error("Direct PLE read failed");
                const auto &job = jobs[first + i];
                for (size_t j = job.first; j < job.last; ++j) {
                    const auto &use = pending[j]; const auto in_page = size_t(use.offset - job.offset);
                    if (in_page + stride_ > bytes) throw std::runtime_error("Short direct PLE row");
                    const auto *src = buffers_ + i * 2 * page + in_page;
                    std::memcpy(dst + use.output * stride_, src, stride_);
                    const auto at = slot(use.row);
                    std::memcpy(cache_.data() + at * stride_, src, stride_); keys_[at] = use.row;
                }
            }
        }
    }
};

class WindowsPlePool {
    struct Worker {
        std::unique_ptr<WindowsPleReader> reader;
        std::vector<int> rows;
        std::vector<size_t> positions;
        std::vector<unsigned char> output;
        std::exception_ptr error;
        std::thread thread;
    };
    std::array<Worker, 4> workers_;
    size_t stride_;
    std::mutex call_mutex_, mutex_;
    std::condition_variable start_, finish_;
    unsigned generation_ = 0;
    int pending_ = 0;
    bool stop_ = false;
    void stop() {
        { std::lock_guard lock(mutex_); stop_ = true; }
        start_.notify_all();
        for (auto &w : workers_) if (w.thread.joinable()) w.thread.join();
    }
public:
    WindowsPlePool(const std::string &path, uint64_t offset, uint64_t rows, size_t stride) : stride_(stride) {
        try {
            for (auto &w : workers_) {
                w.reader = std::make_unique<WindowsPleReader>(path, offset, rows, stride);
                w.thread = std::thread([this, &w] {
                    unsigned seen = 0;
                    std::unique_lock lock(mutex_);
                    for (;;) {
                        start_.wait(lock, [&] { return stop_ || generation_ != seen; });
                        if (stop_) return;
                        seen = generation_;
                        lock.unlock();
                        try { w.reader->gather(w.rows, w.output.data()); }
                        catch (...) { w.error = std::current_exception(); }
                        lock.lock();
                        if (--pending_ == 0) finish_.notify_one();
                    }
                });
            }
        } catch (...) { stop(); throw; }
    }
    ~WindowsPlePool() { stop(); }
    bool missing(std::span<const int> rows) {
        std::lock_guard call(call_mutex_);
        for (int row : rows)
            if (workers_[uint32_t(row) % workers_.size()].reader->missing({&row, 1})) return true;
        return false;
    }
    void gather(std::span<const int> rows, void *destination) {
        std::lock_guard call(call_mutex_);
        for (auto &w : workers_) { w.rows.clear(); w.positions.clear(); w.error = nullptr; }
        for (size_t i = 0; i < rows.size(); ++i) {
            auto &w = workers_[uint32_t(rows[i]) % workers_.size()];
            w.rows.push_back(rows[i]); w.positions.push_back(i);
        }
        for (auto &w : workers_) w.output.resize(w.rows.size() * stride_);
        std::unique_lock lock(mutex_);
        pending_ = int(workers_.size()); ++generation_;
        start_.notify_all();
        finish_.wait(lock, [&] { return pending_ == 0; });
        lock.unlock();
        auto *dst = static_cast<unsigned char *>(destination);
        for (auto &w : workers_) {
            if (w.error) std::rethrow_exception(w.error);
            for (size_t j = 0; j < w.rows.size(); ++j)
                std::memcpy(dst + w.positions[j] * stride_, w.output.data() + j * stride_, stride_);
        }
    }
};
}
#endif
