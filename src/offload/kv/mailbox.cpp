#include "archive.hpp"

namespace qwenedge::native::kv {

void Archive::LayerArchive::gather_mailbox_host(const QsaMailboxSlot &slot) {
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

void Archive::prepare_mailbox() {
    if (!host_mailbox)
        return;
    io_pool.set_spin_mode(true);
    {
        std::lock_guard<std::mutex> lk(mailbox_mtx);
        mailbox_active.store(true, std::memory_order_release);
    }
    mailbox_cv.notify_one();
}

void Archive::finish_mailbox() {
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

void Archive::mailbox_loop() {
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

} // namespace qwenedge::native::kv
