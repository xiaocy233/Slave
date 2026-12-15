#pragma once
#include "file.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace qwenedge::native::kv {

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

} // namespace qwenedge::native::kv
