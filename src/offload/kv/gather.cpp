#include "archive.hpp"

namespace qwenedge::native::kv {

std::vector<PageRun> Archive::LayerArchive::plan_runs(const std::vector<uint32_t> &missing, const PrefillWindow *rotated,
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
void Archive::LayerArchive::assign_promotions(const std::vector<uint32_t> &miss_cells, std::vector<int32_t> &promote, bool &any_promoted) {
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

void Archive::LayerArchive::prefetch_chunk_ssd(const Tensor *all_sel, const Tensor *all_pos) {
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

void Archive::LayerArchive::gather_host(const Tensor *sel_tile, const Tensor *tile_positions, int cap,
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

void Archive::LayerArchive::commit_deferred_keep() {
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

void Archive::LayerArchive::fetch_cells_to_buffers(const std::vector<uint32_t> &req_cells, PrefillWindow *rotated,
                            uint8_t *dst_k, uint8_t *dst_v, bool defer_host_keep) {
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

} // namespace qwenedge::native::kv
