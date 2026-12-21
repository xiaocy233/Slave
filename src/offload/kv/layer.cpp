#include "archive.hpp"

namespace qwenedge::native::kv {

Archive::LayerArchive::~LayerArchive() {
#ifdef QWENEDGE_HAS_CUDA
    if (d_k_cache)
        qsa_cuda_free_device(d_k_cache);
    if (d_v_cache)
        qsa_cuda_free_device(d_v_cache);
#endif
}

void Archive::LayerArchive::init(int d, int h, int budget) {
    if (stride)
        return;
    head_dim = d;
    kv_heads = h;
    index_budget = budget;
    const size_t total_pages = (size_t(owner->max_cells) + kPageCells - 1) / kPageCells;
    if (owner->kv_format == QsaKvFormat::Q8) {
        kb = size_t(d) * size_t(h) * sizeof(int8_t);
        vb = kb;
        cell_bytes = kb + vb;
        stride = round_up(kPageCells * cell_bytes, kSectorAlign);
        scale_cell_bytes = size_t(h) * 2 * sizeof(float);
        scale_stride = kPageCells * scale_cell_bytes;
        logical_scales.assign(total_pages * kPageCells * size_t(h) * 2, 0.0f);
        tail_scales.assign(kPageCells * size_t(h) * 2, 0.0f);
    } else {
        kb = size_t(d) * size_t(h) * sizeof(ggml_fp16_t);
        vb = kb;
        cell_bytes = kb + vb;
        stride = round_up(kPageCells * cell_bytes, kSectorAlign);
        scale_cell_bytes = 0;
        scale_stride = 0;
    }
    valid.assign(total_pages, 0);

    const size_t per_layer_host = owner->host_budget / std::max<size_t>(1, owner->qsa_layers);
    host_slots = std::min(per_layer_host / (stride + scale_stride), total_pages);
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

void Archive::LayerArchive::gpu_invalidate(uint32_t cell) {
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
void Archive::LayerArchive::next_gpu_epoch() {
    if (++gpu_epoch == 0) {
        std::fill(gpu_protected.begin(), gpu_protected.end(), 0);
        ++gpu_epoch;
    }
    gpu_scan_budget = 0;
}
#endif

#ifdef QWENEDGE_HAS_CUDA
int32_t Archive::LayerArchive::alloc_gpu_slot(uint32_t cell, uint8_t init_freq) {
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

void Archive::LayerArchive::write_pages(uint32_t first, size_t count, uint8_t *ptr) {
    if (!count)
        return;
    if (auto *w = owner->find_window(il))
        w->invalidate(first, uint64_t(first) + count);
    owner->invalidate_last_ssd(il, first, uint32_t(first + count));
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
}

void Archive::LayerArchive::flush_tail() {
    if (tail_dirty && tail_id >= 0) {
        write_pages(uint32_t(tail_id), 1, tail.data);
        keep(uint32_t(tail_id), tail.data);
        tail_dirty = false;
    }
    tail_id = -1;
}

void Archive::LayerArchive::ingest_raw(const uint8_t *keys, const uint8_t *vals, const int32_t *pos, int n,
                size_t k_row_stride, size_t v_row_stride, bool preserve_gpu_cur) {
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
                file.transfer(false, uint64_t(page) * stride, dst, stride);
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
        if (scale_stride) {
            const size_t tail_cells = size_t(end_cell % kPageCells);
            auto *ls = reinterpret_cast<uint8_t *>(logical_scales.data()) + size_t(p_last) * scale_stride;
            auto *ts = reinterpret_cast<uint8_t *>(tail_scales.data());
            std::memcpy(ts, ls, tail_cells * scale_cell_bytes);
            std::memset(ts + tail_cells * scale_cell_bytes, 0, (kPageCells - tail_cells) * scale_cell_bytes);
            std::memset(ls + tail_cells * scale_cell_bytes, 0, (kPageCells - tail_cells) * scale_cell_bytes);
        }
        tail_id = int64_t(p_last);
        tail_dirty = true;
    } else if (tail_id >= int64_t(p0) && tail_id <= int64_t(p_last)) {
        tail_id = -1;
        tail_dirty = false;
    }
}

void Archive::LayerArchive::ingest(const Tensor *k, const Tensor *v, const Tensor *positions) {
    GGML_ASSERT(k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && positions->type == GGML_TYPE_I32);
    ingest_raw(static_cast<const uint8_t *>(k->data),
               static_cast<const uint8_t *>(v->data),
               static_cast<const int32_t *>(positions->data),
               int(positions->ne[0]), k->nb[2], v->nb[2], false);
}

} // namespace qwenedge::native::kv
