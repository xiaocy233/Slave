#include "archive.hpp"
#include "qwenedge/inference.h"
#ifdef QWENEDGE_HAS_CUDA
#include "model/model.hpp"
#endif

namespace qwenedge::native::kv {

std::atomic<uint64_t> Archive::next_instance{0};

Archive::Archive(Devices &devices, const std::string &dir, int cells, int archived_layers,
     int total_layers, int gpu_mb, int host_mb, int batch_rows, QsaKvFormat format)
    : kv_format(format),
      max_cells(cells),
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

    if (host_mb == QWENEDGE_KV_BUDGET_UNLIMITED) {
        // Unlimited host cache tier (per-layer allocation is still bounded by total_pages * stride).
        host_budget = size_t(256) << 30;
    } else if (host_mb < 0) {
#ifdef QWENEDGE_HAS_CUDA
        // Safe automatic host budget: use available host RAM minus safety margin so large-RAM
        // systems keep KV in RAM without spilling to SSD, while small-RAM systems avoid OOM.
        const size_t pack = expert_pack_budget();
        host_budget = pack > (4ull << 30) ? (pack - (4ull << 30)) : (256ull << 20);
#else
        host_budget = 256ull << 20;
#endif
    } else {
        host_budget = size_t(host_mb) << 20;
    }

    if (has_gpu) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &free_b, &total_b);
        if (gpu_mb == QWENEDGE_KV_BUDGET_UNLIMITED) {
            const size_t reserve = 640ull << 20;
            gpu_budget = free_b > reserve ? (free_b - reserve) : 0;
        } else if (gpu_mb < 0) {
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

Archive::~Archive() {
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

void Archive::clear_chunk_ssd() {
    for (uint32_t p : chunk_used_pages)
        if (p < chunk_page_slot.size())
            chunk_page_slot[p] = -1;
    chunk_used_pages.clear();
    chunk_ssd_layer = -1;
}

void Archive::invalidate_last_ssd(int layer, uint32_t first, uint32_t end) {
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

void Archive::rotate_prefill(int current_layer, int next_layer) {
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

void Archive::drain() {
#ifdef QWENEDGE_HAS_CUDA
    finish_mailbox();
#endif
    for (auto &l : layers)
        if (l && l->tail_dirty)
            l->flush_tail();
    if (writeback)
        writeback->drain();
}

void Archive::clear() {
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
        if (!l->logical_scales.empty())
            std::fill(l->logical_scales.begin(), l->logical_scales.end(), 0.0f);
        if (!l->tail_scales.empty())
            std::fill(l->tail_scales.begin(), l->tail_scales.end(), 0.0f);
#ifdef QWENEDGE_HAS_CUDA
        std::fill(l->gpu_loc.begin(), l->gpu_loc.end(), -1);
        std::fill(l->gpu_tag.begin(), l->gpu_tag.end(), -1);
        std::fill(l->gpu_protected.begin(), l->gpu_protected.end(), 0);
        std::fill(l->gpu_freq.begin(), l->gpu_freq.end(), 0);
        l->gpu_hand = 1;
#endif
    }
}

} // namespace qwenedge::native::kv
