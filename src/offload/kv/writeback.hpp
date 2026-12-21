#pragma once
#include "file.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <deque>
#include <unordered_map>

namespace qwenedge::native::kv {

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
        if (latest_.empty())
            return nullptr;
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

} // namespace qwenedge::native::kv
