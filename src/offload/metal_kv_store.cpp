#include "kv/archive.hpp"
#include "backend/metal/dispatch.h"
#include "metal/auto_plan.hpp"
#include "ggml-alloc.h"
#include <numeric>

namespace qwenedge::native {

using namespace kv;

// Only the worker changes page metadata during GPU execution.
struct QsaSsdStore::Metal {
    using Layer = kv::Archive::LayerArchive;
    kv::Archive &store;
    std::unique_ptr<sm_kv_events, decltype(&sm_kv_free)> sync{sm_kv_create(), sm_kv_free};
    Arena meta_arena_, hot_arena_;
    Buffer meta_allocation_, hot_allocation_;
    size_t base_host_budget = 0;
    size_t cur_hot_bytes = 0;
    std::vector<MetalLayer> views;
    std::vector<Layer *> order;
    int verify_rows;
    bool verifying = false, grouped = false;
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false, running = false;
    std::atomic<bool> cancel{false};
    std::exception_ptr error;
    std::thread worker;
    int pos = 0, rows = 0, width = 0;
    const Tensor *banks[2]{};
    std::vector<int32_t> indices;
    std::vector<uint32_t> pages, misses;
    std::vector<uint32_t> masks;
    std::vector<int32_t> mapping;
    std::vector<uint8_t> pinned;
    std::vector<PageRun> runs;
    struct MissSlot { uint32_t page, slot; };
    struct CoalescedRun { uint32_t begin, count, first_item, num_items; bool direct; };
    std::vector<MissSlot> miss_slots;
    std::vector<CoalescedRun> cruns;
    std::unique_ptr<IoPool> sparse_readers, large_readers;

    Metal(kv::Archive &s, Devices &dev, int verify)
        : store(s),
          meta_arena_(arena((3 * s.qsa_layers + 8) * ggml_tensor_overhead())),
          hot_arena_(arena((s.qsa_layers + 4) * ggml_tensor_overhead())),
          base_host_budget(s.host_budget),
          views(s.layers.size()),
          verify_rows(verify) {
        if (!sync) throw std::runtime_error("Metal KV shared events unavailable");
        for (auto &p : s.layers)
            if (p) {
                auto &l = *p;
                if (l.stride != 4 * l.cell_bytes || l.index_budget % 4)
                    throw std::runtime_error("Invalid Metal QSA archive geometry");
                const int cols = int(round_up(l.index_budget + 3, 32));
                // Reserve a page for the partial quartet in the host quota.
                const size_t quota = s.host_budget / s.qsa_layers / l.stride;
                if (quota && l.host_slots == quota) --l.host_slots;
                // When the hot quota is small, spill additional selected blocks
                // into transient slots. Only [0,host_slots) survives this round.
                const int needed = std::min<int>(l.valid.size(), verify * (l.index_budget / 4 + 1));
                const int slots = std::max<int>(l.host_slots, needed);
                const int capacity = 4 * slots + int(round_up(verify + 3, 4));
                auto &v = views[l.il];
                v.ordinal = int(order.size());
                v.direct_rows = int(l.host_slots * 4);
                v.hot = ggml_new_tensor_2d(hot_arena_.get(), GGML_TYPE_F16, l.cell_bytes / 2, capacity);
                v.selected = ggml_new_tensor_2d(meta_arena_.get(), GGML_TYPE_I32, cols, verify);
                // Keep GPU-visible addresses bounded even when a read fails and
                // the rest of the already submitted graph has to drain.
                v.mapped = ggml_dup_tensor(meta_arena_.get(), v.selected);
                v.rows = ggml_new_tensor_1d(meta_arena_.get(), GGML_TYPE_I32, verify);
                order.push_back(&l);
                mapping.resize(l.valid.size(), -1);
                pinned.resize(slots);
            }
        if (order.size() != s.qsa_layers) throw std::runtime_error("Incomplete QSA layer table");
        size_t bound = size_t(verify_rows) * (order.front()->index_budget / 4 + 1);
        pages.reserve(bound);
        misses.reserve(bound);
        runs.reserve(bound);
        miss_slots.reserve(bound);
        cruns.reserve(bound);
        meta_allocation_.reset(ggml_backend_alloc_ctx_tensors(meta_arena_.get(), dev.fast()));
        hot_allocation_.reset(ggml_backend_alloc_ctx_tensors(hot_arena_.get(), dev.fast()));
        if (!meta_allocation_ || !hot_allocation_) throw std::bad_alloc();
        cur_hot_bytes = ggml_backend_buffer_get_size(hot_allocation_.get());
        ggml_backend_buffer_clear(meta_allocation_.get(), 0);
        ggml_backend_buffer_clear(hot_allocation_.get(), 0);
        worker = std::thread([this] { loop(); });
        for (auto *l : order) {
            l->hot.reset();
            l->hot_data = static_cast<uint8_t *>(views[l->il].hot->data);
        }
    }

    bool resize_hot(Devices &dev, size_t new_host_budget) {
        std::lock_guard lock(mutex);
        if (running) return false;
        std::vector<size_t> new_hs(order.size(), 0);
        std::vector<int> new_slots(order.size(), 0);
        bool changed = false;
        for (size_t idx = 0; idx < order.size(); ++idx) {
            Layer &l = *order[idx];
            const size_t max_pages = l.valid.size();
            const size_t quota = new_host_budget / std::max<size_t>(1, store.qsa_layers) / l.stride;
            size_t hs = std::min(quota, max_pages);
            if (quota && hs == quota && hs > 0) --hs;
            const int needed = std::min<int>(int(max_pages), verify_rows * (l.index_budget / 4 + 1));
            new_hs[idx] = hs;
            new_slots[idx] = std::max<int>(int(hs), needed);
            if (hs != l.host_slots) changed = true;
        }
        if (!changed) {
            store.host_budget = new_host_budget;
            return false;
        }

        store.writeback->drain();
        ggml_backend_synchronize(dev.fast());

        Arena new_arena = arena((store.qsa_layers + 4) * ggml_tensor_overhead());
        std::vector<Tensor *> new_hots(order.size(), nullptr);
        const int tail_rows = int(round_up(verify_rows + 3, 4));
        for (size_t idx = 0; idx < order.size(); ++idx) {
            Layer &l = *order[idx];
            const int capacity = 4 * new_slots[idx] + tail_rows;
            new_hots[idx] = ggml_new_tensor_2d(new_arena.get(), GGML_TYPE_F16, l.cell_bytes / 2, capacity);
        }
        Buffer new_alloc(ggml_backend_alloc_ctx_tensors(new_arena.get(), dev.fast()));
        if (!new_alloc) return false;

        size_t max_pinned = pinned.size();
        for (size_t idx = 0; idx < order.size(); ++idx) {
            Layer &l = *order[idx];
            auto &v = views[l.il];
            const size_t old_hs = l.host_slots;
            const size_t hs = new_hs[idx];
            const size_t copy_slots = std::min(old_hs, hs);
            auto *dst = static_cast<uint8_t *>(new_hots[idx]->data);
            if (copy_slots > 0 && l.hot_data) {
                std::memcpy(dst, l.hot_data, copy_slots * l.stride);
            }
            // Zero only the transient scratch tail (avoid faulting multi-GiB fresh pages upfront).
            const size_t tail_off = size_t(new_slots[idx]) * l.stride;
            const size_t tail_bytes = size_t(tail_rows) * l.cell_bytes;
            std::memset(dst + tail_off, 0, tail_bytes);
            if (l.tail_id >= 0 && size_t(l.tail_id) >= copy_slots && size_t(l.tail_id) < hs && l.tail.data) {
                std::memcpy(dst + size_t(l.tail_id) * l.stride, l.tail.data, l.stride);
            }

            // Preserve direct-mapping safety: once any eviction has occurred (or prefix exceeded
            // old direct_rows), CLOCK slots are no longer an identity map so direct_rows must be 0.
            const bool identity_ok =
                v.direct_rows > 0 && l.max_written_cell <= uint32_t(v.direct_rows) && old_hs >= l.max_written_cell / 4;
            if (hs < old_hs) {
                for (size_t s = hs; s < old_hs; ++s) {
                    if (s < l.tags.size() && l.tags[s] >= 0) l.location[l.tags[s]] = -1;
                }
                l.tags.resize(hs);
                l.referenced.resize(hs);
                if (l.clock_hand >= hs) l.clock_hand = 0;
            } else if (hs > old_hs) {
                l.tags.resize(hs, -1);
                l.referenced.resize(hs, 0);
                l.clock_hand = old_hs;
            }
            l.host_slots = hs;
            l.hot_data = dst;
            v.hot = new_hots[idx];
            v.direct_rows = identity_ok ? int(hs * 4) : 0;
            max_pinned = std::max(max_pinned, size_t(new_slots[idx]));
        }
        pinned.resize(max_pinned, 0);
        hot_allocation_ = std::move(new_alloc);
        hot_arena_ = std::move(new_arena);
        cur_hot_bytes = ggml_backend_buffer_get_size(hot_allocation_.get());
        store.host_budget = new_host_budget;
        return true;
    }

    ~Metal() {
        cancel.store(true);
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
        // The archive outlives these Metal views and may still flush its tail.
        for (auto *l : order) {
            l->host_slots = 0;
            l->hot_data = nullptr;
        }
    }

    void wait(unsigned i) {
        const auto start = SteadyClock::now();
        while (!sm_kv_published(sync.get(), i)) {
            if (cancel.load() || elapsed_us(start) > 60000000)
                throw std::runtime_error("Metal KV publication cancelled or timed out");
        }
    }

    void read_layer(unsigned i) {
        Layer &l = *order[i];
        const auto *bank = banks[i % 2];
        auto *dst = static_cast<uint8_t *>(bank->data);
        // Full pages are contiguous and in the same interleaved K,V layout
        // as the two Metal tensor views. Leave current rows for SET_ROWS.
        const size_t full = size_t(pos) / 4;
        if (l.max_written_cell != uint32_t(pos) || full > l.persisted_pages)
            throw std::runtime_error("Metal KV prefill prefix mismatch");
        constexpr size_t span = 4u << 20;
        runs.clear();
        for (uint32_t page = 0; page < full;) {
            const int slot = l.host_slots ? l.location[page] : -1;
            const uint32_t begin = page++;
            if (slot >= 0) {
                while (page < full && l.location[page] == slot + int(page - begin))
                    ++page;
                std::memcpy(dst + begin * l.stride, l.hot_data + slot * l.stride, (page - begin) * l.stride);
            } else {
                while (page < full && (page - begin) * l.stride < span && (!l.host_slots || l.location[page] < 0))
                    ++page;
                runs.push_back({begin, page - begin, begin});
            }
        }
        store.io_pool.run(runs.size(), [&](size_t j) {
            const auto &r = runs[j];
            l.file.transfer(false, r.begin * l.stride, dst + r.begin * l.stride, r.count * l.stride);
        });
        if (pos % 4) {
            const size_t off = full * l.stride;
            auto *src = l.cached(uint32_t(full));
            if (src)
                std::memcpy(dst + off, src, l.stride);
            else
                l.file.transfer(false, off, dst + off, l.stride);
        }
        // Sparse attention loads a whole quartet. Even a masked value can
        // propagate NaN through 0 * V when the graph reuses a scratch bank.
        const size_t end = size_t(pos) + rows;
        if (end % 4) {
            const size_t limit = std::min<size_t>(bank->ne[1], round_up(end, 4));
            std::memset(dst + end * l.cell_bytes, 0, (limit - end) * l.cell_bytes);
        }
        sm_kv_ready(sync.get(), i);
    }

    void store_layer(unsigned i) {
        Layer &l = *order[i];
        auto *data = static_cast<uint8_t *>(banks[i % 2]->data);
        const uint32_t first = pos / 4, end = (pos + rows) / 4;
        l.tail_id = -1;
        l.tail_dirty = false;
        if (end > first) {
            std::fill(l.valid.begin() + first, l.valid.begin() + end, 0xf);
            l.write_pages(first, end - first, data + first * l.stride);
            const size_t keep = std::min<size_t>(end - first, l.host_slots);
            for (size_t p = end - keep; p < end; ++p)
                l.keep(p, data + p * l.stride);
        }
        if (const int tail = (pos + rows) % 4) {
            l.tail_id = end;
            l.tail_dirty = true;
            l.valid[end] = uint8_t((1u << tail) - 1);
            std::memcpy(l.tail.data, data + end * l.stride, tail * l.cell_bytes);
            std::memset(l.tail.data + tail * l.cell_bytes, 0, (4 - tail) * l.cell_bytes);
            if (end < l.host_slots) std::memcpy(l.hot_data + end * l.stride, l.tail.data, l.stride);
        }
        l.max_written_cell = pos + rows;
    }

    int scratch_base(const MetalLayer &v) const { return int(v.hot->ne[1]) - int(round_up(verify_rows + 3, 4)); }

    void resolve(Layer &l) {
        auto &view = views[l.il];
        const auto *ids = static_cast<const int32_t *>(view.selected->data);
        auto *mapped = static_cast<int32_t *>(view.mapped->data);
        auto *target = static_cast<int32_t *>(view.rows->data);
        const int first = pos & ~3, base = scratch_base(view);
        if (l.max_written_cell != uint32_t(pos)) throw std::runtime_error("Metal KV verify prefix mismatch");
        store.writeback->collect();
        // Keep the unfinished quartet and tentative rows disjoint from all
        // committed slots. A rejected draft never dirties the file or CLOCK.
        if (pos > first) {
            const auto page = uint32_t(first / 4);
            auto *dst = l.hot_data + size_t(base) * l.cell_bytes;
            if (auto *src = l.cached(page))
                std::memcpy(dst, src, l.stride);
            else
                l.file.transfer(false, page * l.stride, dst, l.stride);
        }
        std::iota(target, target + rows, base + pos - first);
        pages.clear();
        misses.clear();
        miss_slots.clear();
        cruns.clear();
        // A one-off selection should not evict pages used on many
        // consecutive rounds. Earn up to three CLOCK passes on real reuse.
        constexpr uint8_t max_credit = 3;
        std::fill(pinned.begin(), pinned.end(), 0);
        for (int row = 0; row < rows; ++row) {
            const int *src = ids + row * width;
            for (int j = 0; j < width; ++j) {
                const int id = src[j];
                if (id < 0) continue;
                if (id > pos + row) throw std::runtime_error("Noncausal QSA selection");
                if (id >= first) continue;
                // Each full QSA quartet shares one slot. Retain the scalar
                // path for noncontiguous selections and the pending tail.
                if (!(id & 3) && j + 3 < width && src[j + 1] == id + 1 &&
                    src[j + 2] == id + 2 && src[j + 3] == id + 3)
                    j += 3;
                const uint32_t page = uint32_t(id / 4);
                if (mapping[page] != -1) continue;
                pages.push_back(page);
                const int slot = l.host_slots ? l.location[page] : -1;
                if (slot >= 0) {
                    mapping[page] = slot;
                    pinned[slot] = 1;
                    if (l.referenced[slot] < max_credit) ++l.referenced[slot];
                } else {
                    mapping[page] = -2;
                    misses.push_back(page);
                }
            }
        }

        // Protect every hit before choosing victims. Consecutive misses can
        // be read straight into adjacent slots with one pread.
        std::sort(misses.begin(), misses.end());
        size_t spare = l.host_slots;
        for (uint32_t page : misses) {
            size_t slot = l.host_slots;
            for (size_t scan = 0; scan < (max_credit + 1) * l.host_slots && spare == l.host_slots; ++scan) {
                const size_t at = l.clock_hand;
                l.clock_hand = at + 1 == l.host_slots ? 0 : at + 1;
                if (pinned[at]) continue;
                if (l.referenced[at]) {
                    --l.referenced[at];
                    continue;
                }
                slot = at;
                break;
            }
            if (slot < l.host_slots) {
                if (l.tags[slot] >= 0) l.location[l.tags[slot]] = -1;
                l.tags[slot] = int32_t(page);
                l.location[page] = int32_t(slot);
                l.referenced[slot] = 0;
            } else
                slot = spare++;
            if (slot >= size_t(base / 4) || l.valid[page] != 0xf)
                throw std::runtime_error("Invalid Metal KV slot or missing committed page");
            mapping[page] = int32_t(slot);
            pinned[slot] = 1;
            if (auto *pending = store.writeback->lookup(l.il, page)) {
                std::memcpy(l.hot_data + slot * l.stride, pending, l.stride);
                continue;
            }
            miss_slots.push_back({page, uint32_t(slot)});
        }
        // Coalesce adjacent and near-adjacent disk pages even when CLOCK
        // assigns non-contiguous hot slots, reducing small random preads.
        const uint32_t max_gap = std::min<uint32_t>(uint32_t(store.gap_pages), 4u);
        constexpr uint32_t max_span = 32;
        for (size_t k = 0; k < miss_slots.size(); ++k) {
            const auto &ms = miss_slots[k];
            if (!cruns.empty()) {
                auto &r = cruns.back();
                const uint32_t prev_end = r.begin + r.count;
                if (ms.page >= prev_end && ms.page - prev_end <= max_gap && (ms.page - r.begin + 1) <= max_span) {
                    const uint32_t delta = ms.page - r.begin;
                    r.direct = r.direct && (ms.page == prev_end) &&
                               (ms.slot == miss_slots[r.first_item].slot + delta);
                    r.count = delta + 1;
                    ++r.num_items;
                    continue;
                }
            }
            cruns.push_back({ms.page, 1, uint32_t(k), 1, true});
        }
        // Slot assignment is complete. Translating addresses does not touch
        // the KV payload. Give this work to the first idle reader after all
        // file ranges have been claimed, while outstanding reads finish.
        const bool map_in_pool = !grouped && cruns.size() > 1;
        auto translate = [&] {
            for (int j = 0; j < rows * width; ++j) {
                const int id = ids[j];
                mapped[j] = id < 0 ? -1 : id >= first ? base + id - first : 4 * mapping[id / 4] + (id % 4);
            }
            for (auto page : pages) mapping[page] = -1;
        };
        if (!cruns.empty()) {
            // Preserve high NVMe queue depth on large sparse batches even after
            // coalescing reduces cruns.size().
            const bool wide = cruns.size() >= 16 || miss_slots.size() >= 32;
            const bool large = cruns.size() >= 64 || miss_slots.size() >= 128;
            auto &pool = large ? large_readers : sparse_readers;
            if (wide && !pool) pool = std::make_unique<IoPool>(large ? 32 : 16, /*direct_wake=*/large);
            auto &readers = wide ? *pool : store.io_pool;
            readers.run(cruns.size() + size_t(map_in_pool), [&](size_t j) {
                if (j == cruns.size()) return translate();
                const auto &r = cruns[j];
                if (r.direct) {
                    const uint32_t dst_slot = miss_slots[r.first_item].slot;
                    l.file.transfer(false, uint64_t(r.begin) * l.stride,
                                    l.hot_data + size_t(dst_slot) * l.stride,
                                    size_t(r.count) * l.stride);
                } else {
                    thread_local AlignedBytes tls_buf;
                    const size_t bytes = size_t(r.count) * l.stride;
                    tls_buf.reserve(bytes);
                    l.file.transfer(false, uint64_t(r.begin) * l.stride, tls_buf.data, bytes);
                    for (uint32_t idx = 0; idx < r.num_items; ++idx) {
                        const auto &ms = miss_slots[r.first_item + idx];
                        std::memcpy(l.hot_data + size_t(ms.slot) * l.stride,
                                    tls_buf.data + size_t(ms.page - r.begin) * l.stride, l.stride);
                    }
                }
            });
        }
        if (grouped) {
            // Same layout as sm_qsa_decode_lists8. Only the final block
            // addresses are physical. Preserve the original split boundaries.
            masks.assign((pos + rows + 3) / 4, 0);
            for (int row = 0; row < rows; ++row)
                for (int j = 0; j < width; ++j) {
                    const int id = ids[row * width + j];
                    if (id >= 0) masks[id / 4] |= 1u << (4 * row + id % 4);
                }
            auto *list = reinterpret_cast<uint32_t *>(mapped);
            int count = 0;
            for (int b = 0; b < int(masks.size()); ++b) {
                if (!masks[b]) continue;
                if (2 * count + 2 >= width * rows) throw std::runtime_error("Metal KV group overflow");
                list[2 * count + 1] = b < first / 4 ? mapping[b] : base / 4 + b - first / 4;
                list[2 * count + 2] = masks[b];
                ++count;
            }
            list[0] = count;
            for (auto page : pages) mapping[page] = -1;
        } else if (!map_in_pool) {
            translate();
        }
    }

    void loop() {
        std::unique_lock lock(mutex);
        for (;;) {
            cv.wait(lock, [&] { return stop || running; });
            if (stop) return;
            lock.unlock();
            try {
                if (banks[0]) {
                    // A complete group writes each layer once. Wait only for
                    // outstanding writes from the previous group.
                    store.writeback->drain();
                    for (unsigned i = 0; i < std::min<size_t>(order.size(), 2); ++i)
                        read_layer(i);
                    for (unsigned i = 0; i < order.size(); ++i) {
                        wait(i);
                        store_layer(i);
                        if (i + 2 < order.size()) read_layer(i + 2);
                    }
                } else {
                    for (unsigned i = 0; i < order.size(); ++i) {
                        wait(i);
                        resolve(*order[i]);
                        sm_kv_ready(sync.get(), i);
                    }
                }
            } catch (...) {
                error = std::current_exception();
                std::fill(mapping.begin(), mapping.end(), -1);
                // Let the submitted graph drain even if the file fails.
                // Never consume its output on the failed request.
                sm_kv_ready(sync.get(), uint32_t(order.size() - 1));
            }
            lock.lock();
            running = false;
            cv.notify_all();
        }
    }
};

void QsaSsdStore::MetalDeleter::operator()(Metal *m) const { delete m; }

void QsaSsdStore::enable_metal(Devices &d, int verify) {
    metal_.reset(new Metal(*impl_, d, verify));
}

size_t QsaSsdStore::metal_host_budget() const {
    return metal_ ? metal_->store.host_budget : 0;
}

size_t QsaSsdStore::metal_hot_bytes() const {
    return metal_ ? metal_->cur_hot_bytes : 0;
}

bool QsaSsdStore::resize_metal_hot(Devices &d, size_t new_host_budget) {
    return metal_ && metal_->resize_hot(d, new_host_budget);
}

bool QsaSsdStore::shrink_metal_hot_for_prefill(Devices &d) {
    if (!metal_ || metal_->store.host_budget <= metal_->base_host_budget) return false;
    return metal_->resize_hot(d, metal_->base_host_budget);
}

size_t QsaSsdStore::decode_io_headroom() const {
    // Estimate the cold working set only after the last prefill group.
    // Avoid filling the machine with wired expert weights just before
    // random reads start. This is free space, never allocated or pinned KV.
    size_t cold = 0;
    for (const auto *l : metal_->order) {
        const size_t full = l->max_written_cell / 4;
        if (l->index_budget && full > l->host_slots)
            cold += (full - l->host_slots) * l->stride;
    }
    return metal_decode_io_headroom_bytes(cold, metal_->store.host_budget);
}
void *QsaSsdStore::events() const {
    return metal_->sync.get();
}
const QsaSsdStore::MetalLayer &QsaSsdStore::metal_layer(int layer) const {
    return metal_->views.at(layer);
}

void QsaSsdStore::start_metal(int pos, int rows, Tensor *a, Tensor *b, int width, bool verify, bool grouped) {
    auto &m = *metal_;
    std::lock_guard lock(m.mutex);
    if (m.running || pos < 0 || rows < 1 || rows > impl_->max_cells - pos ||
        (grouped && (a || !verify || width <= 0 || rows > 8 || pos + rows > 24576)) ||
        (!a && (rows > m.verify_rows || width < 0 || width > m.views[m.order.front()->il].selected->ne[0])) ||
        (a && (pos + rows > a->ne[1] || (m.order.size() > 1 && (!b || pos + rows > b->ne[1])))))
        throw std::runtime_error("Invalid Metal KV graph bindings");
    m.pos = pos;
#ifdef F_RDAHEAD
    // Prefill scans contiguous ranges. Sparse verification requests small
    // random runs and does not need the OS to read subsequent pages.
    if (m.verifying != verify && (!a || !verify))
        for (auto *l : m.order) (void)fcntl(l->file.fd, F_RDAHEAD, verify ? 0 : 1);
#endif
    m.verifying = verify;
    // Failed reads signal all remaining layers so the submitted graph can
    // retire. Never let a scalar cell ID be interpreted as a list length
    // or a visibility mask as a scalar address during error recovery.
    if (grouped || m.grouped)
        for (auto *l : m.order) {
            auto *t = m.views[l->il].mapped;
            if (grouped) *static_cast<int32_t *>(t->data) = 0;
            else std::memset(t->data, 0xff, ggml_nbytes(t));
        }
    m.grouped = grouped;
    m.rows = rows;
    m.width = width;
    m.banks[0] = a;
    m.banks[1] = b;
    m.error = nullptr;
    if (!a && !width) {
        // Before the first eviction the CLOCK slots form an identity map.
        // Logical positions can go straight to the existing sparse kernel.
        for (auto *l : m.order)
            if (l->max_written_cell != uint32_t(pos) || pos + rows > m.views[l->il].direct_rows)
                throw std::runtime_error("Invalid Metal KV resident prefix");
        return;
    }
    m.cancel.store(false);
    sm_kv_begin(m.sync.get(), uint32_t(m.order.size()), verify && !a);
    m.running = true;
    m.cv.notify_one();
}

void QsaSsdStore::finish_metal(bool cancel) {
    auto &m = *metal_;
    std::unique_lock lock(m.mutex);
    if (cancel) m.cancel.store(true);
    m.cv.wait(lock, [&] { return !m.running; });
    if (m.error && !cancel) std::rethrow_exception(m.error);
}

void QsaSsdStore::commit_verified(int pos, int count, std::span<const int> path) {
    auto &m = *metal_;
    if (pos != m.pos || count <= 0 || count > m.rows || m.banks[0] || m.error)
        throw std::runtime_error("Invalid Metal KV commit");
    if (!path.empty()) {
        if (int(path.size()) != count || path.front() != 0 || path.back() >= m.rows)
            throw std::invalid_argument("Invalid Metal KV path bounds");
        for (size_t i = 1; i < path.size(); ++i)
            if (path[i] <= path[i-1]) throw std::invalid_argument("Invalid Metal KV path order");
    }
    m.indices.resize(count);
    std::iota(m.indices.begin(), m.indices.end(), pos);
    for (auto *l : m.order) {
        const auto &v = m.views[l->il];
        auto *src = l->hot_data + size_t(m.width ? m.scratch_base(v) + pos % 4 : pos) * l->cell_bytes;
        // A connected preorder path is strictly increasing. Moving accepted
        // cells towards the front cannot overwrite an unread candidate.
        for (size_t i = 1; i < path.size(); ++i)
            if (size_t(path[i]) != i)
                std::memcpy(src + i*l->cell_bytes, src + size_t(path[i])*l->cell_bytes, l->cell_bytes);
        l->ingest_raw(src, src + l->kb, m.indices.data(), count, l->cell_bytes, l->cell_bytes, false);
    }
    m.rows = 0;
}

} // namespace qwenedge::native
