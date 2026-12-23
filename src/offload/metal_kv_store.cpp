#include "kv/archive.hpp"
#include "backend/metal/dispatch.h"
#include "metal/auto_plan.hpp"
#include "nvme_fence.hpp"
#include "ggml-alloc.h"
#include <algorithm>
#include <numeric>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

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
    const Tensor *scale_banks[2]{};
    std::vector<int32_t> indices;
    std::vector<uint32_t> pages, misses;
    std::vector<uint32_t> masks;
    std::vector<int32_t> mapping;
    std::vector<uint8_t> pinned;
    std::vector<PageRun> runs;
    struct MissSlot { uint32_t page, slot; };
    struct CoalescedRun { uint32_t begin, count, first_item, num_items; bool direct; float val = 0.0f; };
    std::vector<MissSlot> miss_slots;
    std::vector<CoalescedRun> cruns;
    struct InflightHit { uint32_t slot, ps, run; };
    struct ReadyHit { uint32_t slot, ps; };
    struct AsyncKvPrefetcher {
        std::vector<std::thread> threads;
        std::mutex mtx;
        std::condition_variable cv;
        uint64_t epoch = 0;
        uint64_t demand_epoch = 0;
        bool stop = false;
        std::atomic<bool> abort{false};
        std::atomic<int> active{0};
        alignas(128) std::atomic<size_t> next_run{0};
        alignas(128) std::atomic<uint64_t> demand_state{0}; // bit0=open, bits1..31=users, bits32..63=gen
        alignas(128) std::atomic<size_t> demand_next{0}, demand_done{0};
        size_t demand_total = 0;
        std::function<void(size_t)> demand_fn;
        Layer *layer = nullptr;
        const CoalescedRun *runs = nullptr;
        size_t nruns = 0;
        const uint32_t *pages = nullptr;
        uint8_t *buf = nullptr;
        uint8_t *run_state = nullptr;

        explicit AsyncKvPrefetcher(size_t n_threads) {
            threads.reserve(n_threads);
            for (size_t t = 0; t < n_threads; ++t) {
                threads.emplace_back([this] { worker_loop(); });
            }
        }
        ~AsyncKvPrefetcher() {
            abort.store(true, std::memory_order_release);
            {
                std::lock_guard lk(mtx);
                stop = true;
            }
            cv.notify_all();
            for (auto &th : threads)
                if (th.joinable()) th.join();
        }
        void abort_now() { abort.store(true, std::memory_order_release); }
        void wait_idle() {
            while (active.load(std::memory_order_acquire) > 0) cpu_relax();
        }
        void try_help_demand(uint64_t &seen_dem_gen) {
            uint64_t st = demand_state.load(std::memory_order_acquire);
            while ((st & 1ull) != 0 && (st >> 32) != seen_dem_gen) {
                if (demand_state.compare_exchange_weak(st, st + 2ull,
                                                       std::memory_order_acq_rel, std::memory_order_acquire)) {
                    seen_dem_gen = st >> 32;
                    for (;;) {
                        const size_t j = demand_next.fetch_add(1, std::memory_order_relaxed);
                        if (j >= demand_total) break;
                        demand_fn(j);
                        demand_done.fetch_add(1, std::memory_order_release);
                    }
                    demand_state.fetch_sub(2ull, std::memory_order_release);
                    return;
                }
            }
        }
        template <class Fn>
        void run_demand(size_t total, Fn &&fn) {
            if (total == 0) return;
            demand_total = total;
            demand_fn = std::forward<Fn>(fn);
            demand_next.store(0, std::memory_order_relaxed);
            demand_done.store(0, std::memory_order_relaxed);
            const uint64_t next_gen = ((demand_state.load(std::memory_order_relaxed) >> 32) + 1) << 32;
            // Open demand window BEFORE setting abort so active prefetchers transition straight into
            // try_help_demand() without sleeping or waiting on cv.notify_all().
            demand_state.store(next_gen | 1ull, std::memory_order_release);
            abort.store(true, std::memory_order_release);
            {
                std::lock_guard lk(mtx);
                ++demand_epoch;
            }
            cv.notify_all();
            for (;;) {
                const size_t j = demand_next.fetch_add(1, std::memory_order_relaxed);
                if (j >= total) break;
                demand_fn(j);
                demand_done.fetch_add(1, std::memory_order_release);
            }
            while (demand_done.load(std::memory_order_acquire) < total) cpu_relax();
            demand_state.fetch_and(~1ull, std::memory_order_acq_rel);
            while ((demand_state.load(std::memory_order_acquire) & 0xffffffffull) != 0) cpu_relax();
            demand_fn = nullptr;
        }
        void start(Layer *l, const CoalescedRun *r, size_t nr, const uint32_t *pgs,
                   uint8_t *b, uint8_t *rst) {
            wait_idle();
            layer = l;
            runs = r;
            nruns = nr;
            pages = pgs;
            buf = b;
            run_state = rst;
            next_run.store(0, std::memory_order_relaxed);
            abort.store(false, std::memory_order_release);
            {
                std::lock_guard lk(mtx);
                active.store(int(threads.size()), std::memory_order_release);
                ++epoch;
            }
            cv.notify_all();
        }
        void worker_loop() {
            uint64_t seen_pref = 0, seen_dem = 0, seen_dem_gen = 0;
            thread_local AlignedBytes tls_buf;
            for (;;) {
                bool do_pref = false;
                {
                    std::unique_lock lk(mtx);
                    cv.wait(lk, [&] { return stop || epoch != seen_pref || demand_epoch != seen_dem; });
                    if (stop) return;
                    if (demand_epoch != seen_dem) seen_dem = demand_epoch;
                    if (epoch != seen_pref) {
                        seen_pref = epoch;
                        do_pref = true;
                    }
                }
                try_help_demand(seen_dem_gen);
                if (do_pref) {
                    NvmeUrgentGuard kv_pref_guard;
                    for (;;) {
                        if (abort.load(std::memory_order_acquire)) break;
                        const size_t j = next_run.fetch_add(1, std::memory_order_relaxed);
                        if (j >= nruns) break;
                        uint8_t exp = 0;
                        if (!__atomic_compare_exchange_n(&run_state[j], &exp, uint8_t(1), false,
                                                         __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
                            continue;
                        struct RunStateGuard {
                            uint8_t *slot;
                            ~RunStateGuard() { __atomic_store_n(slot, uint8_t(2), __ATOMIC_RELEASE); }
                        } state_guard{&run_state[j]};
                        const auto &r = runs[j];
                        if (r.direct) {
                            layer->file.transfer(false, uint64_t(r.begin) * layer->stride,
                                                 buf + size_t(r.first_item) * layer->stride,
                                                 size_t(r.count) * layer->stride);
                        } else {
                            const size_t bytes = size_t(r.count) * layer->stride;
                            tls_buf.reserve(bytes);
                            layer->file.transfer(false, uint64_t(r.begin) * layer->stride, tls_buf.data, bytes);
                            for (uint32_t idx = 0; idx < r.num_items; ++idx) {
                                const uint32_t item = r.first_item + idx;
                                std::memcpy(buf + size_t(item) * layer->stride,
                                            tls_buf.data + size_t(pages[item] - r.begin) * layer->stride,
                                            layer->stride);
                            }
                        }
                    }
                    active.fetch_sub(1, std::memory_order_release);
                    try_help_demand(seen_dem_gen);
                }
            }
        }
    };
    size_t kv_pool_threads = 24;
    std::unique_ptr<IoPool> sparse_readers, large_readers;
    std::unique_ptr<AsyncKvPrefetcher> async_pref;
    AlignedBytes pref_buf;
    std::vector<int32_t> pref_slot;
    std::vector<uint8_t> pref_row_mask;
    std::vector<uint32_t> pref_pages, pref_page_run;
    std::vector<uint8_t> pref_run_state;
    std::vector<CoalescedRun> pref_cruns;
    std::vector<InflightHit> inflight_hits;
    std::vector<ReadyHit> ready_hits;
    bool pref_has_data = false;

    Metal(kv::Archive &s, Devices &dev, int verify)
        : store(s),
          meta_arena_(arena((4 * s.qsa_layers + 8) * ggml_tensor_overhead())),
          hot_arena_(arena(((s.kv_format == QsaKvFormat::Q8 ? 2 : 1) * s.qsa_layers + 8) * ggml_tensor_overhead())),
          base_host_budget(s.host_budget),
          views(s.layers.size()),
          verify_rows(verify) {
        if (!sync) throw std::runtime_error("Metal KV shared events unavailable");
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        kv_pool_threads = size_t(std::clamp(4u * hw, 12u, 32u));
        const bool q8 = s.kv_format == QsaKvFormat::Q8;
        for (auto &p : s.layers)
            if (p) {
                auto &l = *p;
                if (l.stride != 4 * l.cell_bytes || l.index_budget % 4)
                    throw std::runtime_error("Invalid Metal QSA archive geometry");
                const int cols = int(round_up(l.index_budget + 3, 32));
                // Reserve a page for the partial quartet in the host quota.
                const size_t slot_bytes = l.stride + l.scale_stride;
                const size_t quota = s.host_budget / s.qsa_layers / slot_bytes;
                if (quota && l.host_slots == quota) --l.host_slots;
                // When the hot quota is small, spill additional selected blocks
                // into transient slots. Only [0,host_slots) survives this round.
                const int needed = std::min<int>(l.valid.size(), verify * (l.index_budget / 4 + 1));
                const int slots = std::max<int>(l.host_slots, needed);
                const int capacity = 4 * slots + int(round_up(verify + 3, 4));
                auto &v = views[l.il];
                v.ordinal = int(order.size());
                v.direct_rows = int(l.host_slots * 4);
                v.hot = q8 ? ggml_new_tensor_2d(hot_arena_.get(), GGML_TYPE_I8, l.cell_bytes, capacity)
                           : ggml_new_tensor_2d(hot_arena_.get(), GGML_TYPE_F16, l.cell_bytes / 2, capacity);
                v.hot_scales = q8 ? ggml_new_tensor_2d(hot_arena_.get(), GGML_TYPE_F32, 2 * l.kv_heads, capacity)
                                  : nullptr;
                v.selected = ggml_new_tensor_2d(meta_arena_.get(), GGML_TYPE_I32, cols, verify);
                // Keep GPU-visible addresses bounded even when a read fails and
                // the rest of the already submitted graph has to drain.
                v.mapped = ggml_dup_tensor(meta_arena_.get(), v.selected);
                v.rows = ggml_new_tensor_1d(meta_arena_.get(), GGML_TYPE_I32, verify);
                v.pref_selected = ggml_dup_tensor(meta_arena_.get(), v.selected);
                order.push_back(&l);
                mapping.resize(l.valid.size(), -1);
                masks.resize(l.valid.size(), 0);
                pref_slot.resize(l.valid.size(), -1);
                pref_row_mask.resize(l.valid.size(), 0);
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
            l->hot_scales_data = views[l->il].hot_scales
                                     ? static_cast<uint8_t *>(views[l->il].hot_scales->data)
                                     : nullptr;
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
            const size_t slot_bytes = l.stride + l.scale_stride;
            const size_t quota = new_host_budget / std::max<size_t>(1, store.qsa_layers) / slot_bytes;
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

        const bool q8 = store.kv_format == QsaKvFormat::Q8;
        Arena new_arena = arena(((q8 ? 2 : 1) * store.qsa_layers + 8) * ggml_tensor_overhead());
        std::vector<Tensor *> new_hots(order.size(), nullptr);
        std::vector<Tensor *> new_hot_scales(order.size(), nullptr);
        const int tail_rows = int(round_up(verify_rows + 3, 4));
        for (size_t idx = 0; idx < order.size(); ++idx) {
            Layer &l = *order[idx];
            const int capacity = 4 * new_slots[idx] + tail_rows;
            new_hots[idx] = q8 ? ggml_new_tensor_2d(new_arena.get(), GGML_TYPE_I8, l.cell_bytes, capacity)
                               : ggml_new_tensor_2d(new_arena.get(), GGML_TYPE_F16, l.cell_bytes / 2, capacity);
            if (q8)
                new_hot_scales[idx] = ggml_new_tensor_2d(new_arena.get(), GGML_TYPE_F32, 2 * l.kv_heads, capacity);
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
            auto *dst_scales = new_hot_scales[idx] ? static_cast<uint8_t *>(new_hot_scales[idx]->data) : nullptr;
            const bool identity_ok =
                v.direct_rows > 0 && l.max_written_cell <= uint32_t(v.direct_rows) && old_hs >= l.max_written_cell / 4;
            if (copy_slots > 0 && l.hot_data) {
                std::memcpy(dst, l.hot_data, copy_slots * l.stride);
                if (dst_scales && l.hot_scales_data)
                    std::memcpy(dst_scales, l.hot_scales_data, copy_slots * l.scale_stride);
            }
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
            // Zero only the transient scratch tail (avoid faulting multi-GiB fresh pages upfront).
            const size_t tail_off = size_t(new_slots[idx]) * l.stride;
            const size_t tail_bytes = size_t(tail_rows) * l.cell_bytes;
            std::memset(dst + tail_off, 0, tail_bytes);
            if (dst_scales) {
                const size_t stail_off = size_t(new_slots[idx]) * l.scale_stride;
                const size_t stail_bytes = size_t(tail_rows) * l.scale_cell_bytes;
                std::memset(dst_scales + stail_off, 0, stail_bytes);
            }
            if (l.tail_id >= 0 && size_t(l.tail_id) >= copy_slots && size_t(l.tail_id) < hs && l.tail.data) {
                std::memcpy(dst + size_t(l.tail_id) * l.stride, l.tail.data, l.stride);
                if (dst_scales && !l.tail_scales.empty())
                    std::memcpy(dst_scales + size_t(l.tail_id) * l.scale_stride, l.tail_scales.data(), l.scale_stride);
            }
            l.host_slots = hs;
            l.hot_data = dst;
            l.hot_scales_data = dst_scales;
            v.hot = new_hots[idx];
            v.hot_scales = new_hot_scales[idx];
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
        if (async_pref) async_pref->abort_now();
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
        async_pref.reset();
        // The archive outlives these Metal views and may still flush its tail.
        for (auto *l : order) {
            l->host_slots = 0;
            l->hot_data = nullptr;
            l->hot_scales_data = nullptr;
        }
    }

    void wait(unsigned i) {
        const auto start = SteadyClock::now();
        while (!sm_kv_published(sync.get(), i)) {
            if (cancel.load() || elapsed_us(start) > 60000000)
                throw std::runtime_error("Metal KV publication cancelled or timed out");
        }
    }

    bool wait_pref_or_pub(unsigned i) {
        const auto start = SteadyClock::now();
        for (;;) {
            if (sm_kv_published_now(sync.get(), i)) return false;
            if (sm_kv_pref_published(sync.get(), i)) return true;
            if (cancel.load() || elapsed_us(start) > 60000000)
                throw std::runtime_error("Metal KV prefetch wait cancelled or timed out");
            cpu_relax();
        }
    }

    void prefetch_layer(Layer &l) {
        auto &view = views[l.il];
        if (!view.pref_selected) return;
        if (async_pref) {
            async_pref->abort_now();
            async_pref->wait_idle();
        }
        const auto *ids = static_cast<const int32_t *>(view.pref_selected->data);
        const int first = pos & ~3;
        pref_pages.clear();
        pref_cruns.clear();
        pref_has_data = false;
        const size_t valid_sz = l.valid.size();
        const uint8_t *valid_ptr = l.valid.data();
        const int32_t *loc_ptr = l.host_slots ? l.location.data() : nullptr;
        int32_t *pslot_ptr = pref_slot.data();
        uint8_t *rmask_ptr = pref_row_mask.data();
        for (int row = 0; row < rows; ++row) {
            const int *src = ids + row * width;
            const uint8_t rbit = row < 8 ? uint8_t(1u << row) : uint8_t(0);
            for (int j = 0; j < width; ++j) {
                const int id = src[j];
                if (id < 0 || id >= first || id > pos + row) continue;
                if (!(id & 3) && j + 3 < width && src[j + 1] == id + 1 &&
                    src[j + 2] == id + 2 && src[j + 3] == id + 3)
                    j += 3;
                const uint32_t page = uint32_t(id >> 2);
                if (page >= valid_sz) continue;
                if (pslot_ptr[page] == -2) {
                    rmask_ptr[page] |= rbit;
                    continue;
                }
                if (valid_ptr[page] != 0xf) continue;
                if (loc_ptr && loc_ptr[page] >= 0) continue;
                if (store.writeback->lookup(l.il, page)) continue;
                rmask_ptr[page] |= rbit;
                if (pslot_ptr[page] != -1) continue;
                pslot_ptr[page] = -2;
                pref_pages.push_back(page);
            }
        }
        if (pref_pages.empty()) return;
        std::sort(pref_pages.begin(), pref_pages.end());
        for (size_t k = 0; k < pref_pages.size(); ++k)
            pslot_ptr[pref_pages[k]] = int32_t(k);
        pref_has_data = true;
        pref_buf.reserve(pref_pages.size() * l.stride);
        const uint32_t pref_gap = (l.stride <= 4096) ? 12u : 2u;
        const uint32_t max_span = (l.stride <= 4096) ? 128u : 32u;
        pref_page_run.resize(pref_pages.size());
        for (size_t k = 0; k < pref_pages.size(); ++k) {
            const uint32_t pg = pref_pages[k];
            const uint8_t rmask = rmask_ptr[pg];
            rmask_ptr[pg] = 0;
            const bool is_multi = (__builtin_popcount(unsigned(rmask)) >= 2);
            const float pg_val = is_multi ? 0.95f
                : ((rmask & 0x01u) ? 0.88f : ((rmask & 0x02u) ? 0.80f : ((rmask & 0x0cu) ? 0.62f : 0.38f)));
            if (!pref_cruns.empty()) {
                auto &r = pref_cruns.back();
                const uint32_t prev_end = r.begin + r.count;
                if (pg >= prev_end && pg - prev_end <= pref_gap && (pg - r.begin + 1) <= max_span) {
                    r.direct = r.direct && (pg == prev_end);
                    r.count = (pg - r.begin) + 1;
                    ++r.num_items;
                    r.val += pg_val;
                    continue;
                }
            }
            pref_cruns.push_back({pg, 1, uint32_t(k), 1, true, pg_val});
        }
        // Fractional knapsack ordering: maximize expected cold hits per IOPS inside the prefetch deadline.
        const float byte_wt = (l.stride <= 4096) ? 0.015f : 0.08f;
        auto run_density = [byte_wt](const CoalescedRun &r) -> float {
            return r.val / (1.0f + byte_wt * float(r.count));
        };
        std::sort(pref_cruns.begin(), pref_cruns.end(),
                  [&](const CoalescedRun &a, const CoalescedRun &b) {
                      const float da = run_density(a), db = run_density(b);
                      return da != db ? (da > db) : (a.begin < b.begin);
                  });
        for (size_t ri = 0; ri < pref_cruns.size(); ++ri) {
            const auto &r = pref_cruns[ri];
            for (uint32_t idx = 0; idx < r.num_items; ++idx)
                pref_page_run[r.first_item + idx] = uint32_t(ri);
        }
        pref_run_state.assign(pref_cruns.size(), 0);
        if (!async_pref) async_pref = std::make_unique<AsyncKvPrefetcher>(kv_pool_threads);
        async_pref->start(&l, pref_cruns.data(), pref_cruns.size(), pref_pages.data(),
                          pref_buf.data, pref_run_state.data());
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
        if (l.scale_stride) {
            const auto *sbank = scale_banks[i % 2];
            auto *sdst = static_cast<uint8_t *>(sbank->data);
            if (pos > 0)
                std::memcpy(sdst, l.logical_scales.data(), size_t(pos) * l.scale_cell_bytes);
            if (end % 4) {
                const size_t limit = std::min<size_t>(sbank->ne[1], round_up(end, 4));
                std::memset(sdst + end * l.scale_cell_bytes, 0, (limit - end) * l.scale_cell_bytes);
            }
        }
        sm_kv_ready(sync.get(), i);
    }

    void store_layer(unsigned i) {
        Layer &l = *order[i];
        auto *data = static_cast<uint8_t *>(banks[i % 2]->data);
        const uint32_t first = pos / 4, end = (pos + rows) / 4;
        if (l.scale_stride) {
            const auto *sdata = static_cast<const uint8_t *>(scale_banks[i % 2]->data);
            std::memcpy(reinterpret_cast<uint8_t *>(l.logical_scales.data()) + size_t(pos) * l.scale_cell_bytes,
                        sdata + size_t(pos) * l.scale_cell_bytes, size_t(rows) * l.scale_cell_bytes);
        }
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
            if (l.scale_stride) {
                auto *ls = reinterpret_cast<uint8_t *>(l.logical_scales.data()) + size_t(end) * l.scale_stride;
                auto *ts = reinterpret_cast<uint8_t *>(l.tail_scales.data());
                std::memcpy(ts, ls, size_t(tail) * l.scale_cell_bytes);
                std::memset(ts + size_t(tail) * l.scale_cell_bytes, 0, size_t(4 - tail) * l.scale_cell_bytes);
                std::memset(ls + size_t(tail) * l.scale_cell_bytes, 0, size_t(4 - tail) * l.scale_cell_bytes);
                if (end < l.host_slots && l.hot_scales_data)
                    std::memcpy(l.hot_scales_data + size_t(end) * l.scale_stride, ts, l.scale_stride);
            }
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
            if (l.scale_stride && l.hot_scales_data) {
                const uint8_t *ssrc = (l.tail_id == int64_t(page))
                                          ? reinterpret_cast<const uint8_t *>(l.tail_scales.data())
                                          : (reinterpret_cast<const uint8_t *>(l.logical_scales.data()) +
                                             size_t(page) * l.scale_stride);
                std::memcpy(l.hot_scales_data + size_t(base) * l.scale_cell_bytes, ssrc, l.scale_stride);
            }
        }
        std::iota(target, target + rows, base + pos - first);
        pages.clear();
        misses.clear();
        miss_slots.clear();
        cruns.clear();
        inflight_hits.clear();
        ready_hits.clear();
        // A one-off selection should not evict pages used on many
        // consecutive rounds. Earn up to 5 CLOCK passes on real reuse.
        constexpr uint8_t max_credit = 5;
        std::fill(pinned.begin(), pinned.end(), 0);
        int32_t *map_ptr = mapping.data();
        const int32_t *loc_ptr = l.host_slots ? l.location.data() : nullptr;
        uint8_t *pin_ptr = pinned.data();
        uint8_t *ref_ptr = l.referenced.data();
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
                const uint32_t page = uint32_t(id >> 2);
                if (map_ptr[page] != -1) continue;
                pages.push_back(page);
                const int slot = loc_ptr ? loc_ptr[page] : -1;
                if (slot >= 0) {
                    map_ptr[page] = slot;
                    pin_ptr[slot] = 1;
                    if (ref_ptr[slot] < max_credit) ++ref_ptr[slot];
                } else {
                    map_ptr[page] = -2;
                    misses.push_back(page);
                }
            }
        }
        // Protect every hit before choosing victims. Consecutive misses can
        // be read straight into adjacent slots with one pread.
        std::sort(misses.begin(), misses.end());
        const size_t hs = l.host_slots;
        const size_t scan_lim = (size_t(max_credit) + 1) * hs;
        size_t hand = l.clock_hand;
        size_t spare = hs;
        int32_t *tags_ptr = l.tags.data();
        int32_t *loc_mut = l.location.data();
        for (uint32_t page : misses) {
            size_t slot = hs;
            if (spare == hs) {
                for (size_t scan = 0; scan < scan_lim; ++scan) {
                    const size_t at = hand;
                    hand = (at + 1 == hs) ? 0 : (at + 1);
                    if (pin_ptr[at]) continue;
                    const uint8_t r = ref_ptr[at];
                    if (r) {
                        ref_ptr[at] = uint8_t(r - 1);
                        continue;
                    }
                    slot = at;
                    break;
                }
            }
            if (slot < hs) {
                const int32_t old = tags_ptr[slot];
                if (old >= 0) loc_mut[old] = -1;
                tags_ptr[slot] = int32_t(page);
                loc_mut[page] = int32_t(slot);
                ref_ptr[slot] = 0;
            } else {
                slot = spare++;
            }
            if (slot >= size_t(base / 4) || l.valid[page] != 0xf)
                throw std::runtime_error("Invalid Metal KV slot or missing committed page");
            map_ptr[page] = int32_t(slot);
            pin_ptr[slot] = 1;
            if (l.scale_stride && l.hot_scales_data) {
                std::memcpy(l.hot_scales_data + slot * l.scale_stride,
                            reinterpret_cast<const uint8_t *>(l.logical_scales.data()) + size_t(page) * l.scale_stride,
                            l.scale_stride);
            }
            if (auto *pending = store.writeback->lookup(l.il, page)) {
                std::memcpy(l.hot_data + slot * l.stride, pending, l.stride);
                continue;
            }
            if (pref_has_data) {
                const int32_t ps = pref_slot[page];
                if (ps >= 0) {
                    const uint32_t run = pref_page_run[size_t(ps)];
                    uint8_t rs = __atomic_load_n(&pref_run_state[run], __ATOMIC_ACQUIRE);
                    if (rs == 0) {
                        uint8_t exp = 0;
                        if (__atomic_compare_exchange_n(&pref_run_state[run], &exp, uint8_t(3), false,
                                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                            rs = 3;
                        } else {
                            rs = exp;
                        }
                    }
                    if (rs == 2) {
                        ready_hits.push_back({uint32_t(slot), uint32_t(ps)});
                        continue;
                    } else if (rs == 1) {
                        inflight_hits.push_back({uint32_t(slot), uint32_t(ps), run});
                        continue;
                    }
                }
            }
            miss_slots.push_back({page, uint32_t(slot)});
        }
        l.clock_hand = hand;
        if (pref_has_data) {
            for (uint32_t p : pref_pages) pref_slot[p] = -1;
            pref_has_data = false;
        }
        // Coalesce disk pages up to 2-page gaps even when CLOCK assigns
        // non-contiguous hot slots, reducing small random NVMe preads with minimal read bloat.
        const uint32_t max_gap = (l.stride <= 4096) ? 12u : 2u;
        const uint32_t max_span = (l.stride <= 4096) ? 128u : 32u;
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
        // Slot assignment is complete. Translating addresses and copying already-prefetched
        // pages run in parallel with demand NVMe preads on the unified worker pool.
        constexpr size_t kReadyChunk = 16;
        const size_t n_cruns = cruns.size();
        const size_t n_rcpy = (ready_hits.size() + kReadyChunk - 1) / kReadyChunk;
        const size_t n_work = n_cruns + n_rcpy;
        const bool map_in_pool = n_work > 1;
        bool group_overflow = false;
        auto translate = [&] {
            for (int j = 0; j < rows * width; ++j) {
                const int id = ids[j];
                mapped[j] = id < 0 ? -1 : id >= first ? base + id - first : 4 * mapping[id / 4] + (id % 4);
            }
            for (auto page : pages) mapping[page] = -1;
        };
        auto build_grouped = [&] {
            uint32_t tail_masks[4]{0, 0, 0, 0};
            const uint32_t first_q = uint32_t(first / 4);
            for (int row = 0; row < rows; ++row) {
                const int *src = ids + row * width;
                const uint32_t shift = uint32_t(4 * row);
                for (int j = 0; j < width; ++j) {
                    const int id = src[j];
                    if (id < 0) continue;
                    const uint32_t q = uint32_t(id) >> 2;
                    if (!(id & 3) && j + 3 < width && src[j + 1] == id + 1 &&
                        src[j + 2] == id + 2 && src[j + 3] == id + 3) {
                        const uint32_t qm = 0xfu << shift;
                        if (q < first_q) masks[q] |= qm;
                        else tail_masks[q - first_q] |= qm;
                        j += 3;
                        continue;
                    }
                    const uint32_t bit = 1u << (shift + (uint32_t(id) & 3u));
                    if (q < first_q) masks[q] |= bit;
                    else tail_masks[q - first_q] |= bit;
                }
            }
            std::sort(pages.begin(), pages.end());
            auto *list = reinterpret_cast<uint32_t *>(mapped);
            int count = 0;
            const int limit = width * rows;
            for (uint32_t pg : pages) {
                const uint32_t m = masks[pg];
                masks[pg] = 0;
                const int32_t slot = mapping[pg];
                mapping[pg] = -1;
                if (!m) continue;
                if (2 * count + 2 >= limit) {
                    group_overflow = true;
                    continue;
                }
                list[2 * count + 1] = uint32_t(slot);
                list[2 * count + 2] = m;
                ++count;
            }
            const uint32_t base_q = uint32_t(base / 4);
            for (uint32_t t = 0; t < 4; ++t) {
                if (!tail_masks[t]) continue;
                if (2 * count + 2 >= limit) {
                    group_overflow = true;
                    break;
                }
                list[2 * count + 1] = base_q + t;
                list[2 * count + 2] = tail_masks[t];
                ++count;
            }
            list[0] = uint32_t(count);
        };
        if (n_work > 0) {
            const bool wide = cruns.size() >= 16 || miss_slots.size() >= 32 || n_rcpy >= 4;
            const bool large = cruns.size() >= 64 || miss_slots.size() >= 128;
            if (async_pref && !wide) async_pref->abort_now();
            auto do_task = [&](size_t j) {
                if (map_in_pool) {
                    if (j == 0) {
                        if (grouped) build_grouped();
                        else translate();
                        return;
                    }
                    --j;
                }
                if (j >= n_cruns) {
                    const size_t start = (j - n_cruns) * kReadyChunk;
                    const size_t end = std::min(start + kReadyChunk, ready_hits.size());
                    for (size_t k = start; k < end; ++k) {
                        const auto &rh = ready_hits[k];
                        std::memcpy(l.hot_data + size_t(rh.slot) * l.stride,
                                    pref_buf.data + size_t(rh.ps) * l.stride, l.stride);
                    }
                    return;
                }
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
            };
            {
                NvmeUrgentGuard kv_dem_guard(!cruns.empty());
                if (async_pref && wide) {
                    async_pref->run_demand(n_work + size_t(map_in_pool), do_task);
                } else {
                    auto &pool = large ? large_readers : sparse_readers;
                    if (wide && !pool) pool = std::make_unique<IoPool>(large ? 32 : 16, /*direct_wake=*/large);
                    auto &readers = wide ? *pool : store.io_pool;
                    readers.run(n_work + size_t(map_in_pool), do_task);
                }
            }
        } else if (async_pref) {
            async_pref->abort_now();
        }
        if (!inflight_hits.empty()) {
            for (const auto &ih : inflight_hits) {
                while (__atomic_load_n(&pref_run_state[ih.run], __ATOMIC_ACQUIRE) != 2) cpu_relax();
                std::memcpy(l.hot_data + size_t(ih.slot) * l.stride,
                            pref_buf.data + size_t(ih.ps) * l.stride, l.stride);
            }
            inflight_hits.clear();
        }
        if (!map_in_pool) {
            if (grouped) build_grouped();
            else translate();
        }
        if (group_overflow) throw std::runtime_error("Metal KV group overflow");
    }

    void loop() {
#ifdef __APPLE__
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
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
                        if (verifying && wait_pref_or_pub(i)) {
                            prefetch_layer(*order[i]);
                        }
                        wait(i);
                        resolve(*order[i]);
                        if (verifying) {
                        }
                        sm_kv_ready(sync.get(), i);
                    }
                    if (async_pref) {
                        async_pref->abort_now();
                        async_pref->wait_idle();
                    }
                }
            } catch (...) {
                error = std::current_exception();
                if (async_pref) {
                    async_pref->abort_now();
                    async_pref->wait_idle();
                }
                std::fill(mapping.begin(), mapping.end(), -1);
                std::fill(masks.begin(), masks.end(), 0);
                if (pref_has_data) {
                    for (uint32_t p : pref_pages) pref_slot[p] = -1;
                    pref_has_data = false;
                }
                inflight_hits.clear();
                ready_hits.clear();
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
bool QsaSsdStore::metal_kv_overflows(int layer) const {
    if (!metal_) return false;
    const auto &v = metal_->views.at(layer);
    const auto *l = metal_->store.layers.at(layer).get();
    return l && (l->max_written_cell + 1024u > uint32_t(v.direct_rows));
}

void QsaSsdStore::start_metal(int pos, int rows, Tensor *a, Tensor *b, int width, bool verify, bool grouped,
                              Tensor *sa, Tensor *sb) {
    auto &m = *metal_;
    std::lock_guard lock(m.mutex);
    const bool q8 = impl_->kv_format == QsaKvFormat::Q8;
    if (m.running || pos < 0 || rows < 1 || rows > impl_->max_cells - pos ||
        (grouped && (a || !verify || width <= 0 || rows > 8 || pos + rows > 24576)) ||
        (!a && (rows > m.verify_rows || width < 0 || width > m.views[m.order.front()->il].selected->ne[0])) ||
        (a && (pos + rows > a->ne[1] || (m.order.size() > 1 && (!b || pos + rows > b->ne[1])))) ||
        (a && q8 && (!sa || pos + rows > sa->ne[1] || (m.order.size() > 1 && (!sb || pos + rows > sb->ne[1])))))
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
    m.scale_banks[0] = sa;
    m.scale_banks[1] = sb;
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
        const size_t row0 = size_t(m.width ? m.scratch_base(v) + pos % 4 : pos);
        auto *src = l->hot_data + row0 * l->cell_bytes;
        // A connected preorder path is strictly increasing. Moving accepted
        // cells towards the front cannot overwrite an unread candidate.
        for (size_t i = 1; i < path.size(); ++i)
            if (size_t(path[i]) != i)
                std::memcpy(src + i*l->cell_bytes, src + size_t(path[i])*l->cell_bytes, l->cell_bytes);
        if (l->scale_stride && l->hot_scales_data) {
            auto *sc_src = l->hot_scales_data + row0 * l->scale_cell_bytes;
            for (size_t i = 1; i < path.size(); ++i)
                if (size_t(path[i]) != i)
                    std::memcpy(sc_src + i * l->scale_cell_bytes,
                                sc_src + size_t(path[i]) * l->scale_cell_bytes, l->scale_cell_bytes);
            std::memcpy(reinterpret_cast<uint8_t *>(l->logical_scales.data()) + size_t(pos) * l->scale_cell_bytes,
                        sc_src, size_t(count) * l->scale_cell_bytes);
        }
        l->ingest_raw(src, src + l->kb, m.indices.data(), count, l->cell_bytes, l->cell_bytes, false);
    }
    m.rows = 0;
}

} // namespace qwenedge::native
