#pragma once
#include "../kv_ssd.hpp"
#include "io_pool.hpp"
#include "prefill_window.hpp"
#include "writeback.hpp"

namespace qwenedge::native::kv {

#ifdef QWENEDGE_HAS_CUDA
struct UploadArena {
    void *h_pinned = nullptr;
    void *d_mapped = nullptr;
    void *d_staging = nullptr;
    void *copy_stream = nullptr;
    size_t capacity = 0;

    ~UploadArena() {
        if (copy_stream)
            qsa_cuda_destroy_stream(copy_stream);
        if (h_pinned)
            qsa_cuda_free_pinned(h_pinned);
        if (d_staging)
            qsa_cuda_free_device(d_staging);
    }

    void init_once(size_t max_bytes) {
        if (capacity >= max_bytes)
            return;
        if (h_pinned)
            qsa_cuda_free_pinned(h_pinned);
        if (d_staging)
            qsa_cuda_free_device(d_staging);
        if (!copy_stream)
            copy_stream = qsa_cuda_create_stream();
        capacity = round_up(max_bytes, 1u << 20);
        qsa_cuda_alloc_mapped(&h_pinned, &d_mapped, capacity);
        qsa_cuda_alloc_device(&d_staging, capacity);
    }

    void upload(size_t bytes) {
        GGML_ASSERT(bytes <= capacity);
        qsa_cuda_upload_sync(d_staging, h_pinned, bytes, copy_stream);
    }
};
#endif

struct Archive {
    struct LayerArchive {
        Archive *owner = nullptr;
        int il = 0;
        int head_dim = 0, kv_heads = 0, index_budget = 0;
        size_t kb = 0, vb = 0, cell_bytes = 0, stride = 0;
        size_t scale_cell_bytes = 0, scale_stride = 0;
        size_t host_slots = 0;
        size_t persisted_pages = 0;
        uint32_t max_written_cell = 0;

        SsdFile file;
        AlignedBytes hot, tail;
        uint8_t *hot_data = nullptr;
        uint8_t *hot_scales_data = nullptr;
        std::vector<float> logical_scales, tail_scales;
        int64_t tail_id = -1;
        bool tail_dirty = false;

        std::vector<uint8_t> valid;
        std::vector<int32_t> tags, location;
        std::vector<uint8_t> referenced;
        size_t clock_hand = 0;

#ifdef QWENEDGE_HAS_CUDA
        void *d_k_cache = nullptr;
        void *d_v_cache = nullptr;
        size_t gpu_slots = 0;
        std::vector<int32_t> gpu_loc, gpu_tag;
        std::vector<uint64_t> gpu_protected;
        std::vector<uint8_t> gpu_freq;
        uint64_t gpu_epoch = 0;
        size_t gpu_hand = 1;
        size_t gpu_scan_budget = 0;
        QsaLayerDeviceCtx dev_ctx{};
#endif
        std::vector<uint8_t> cpu_stage_bytes;

        LayerArchive(Archive *o, int layer_id) : owner(o), il(layer_id) {}
        ~LayerArchive();

        void init(int d, int h, int budget);

        void gpu_invalidate(uint32_t cell);

#ifdef QWENEDGE_HAS_CUDA
        void next_gpu_epoch();

        int32_t alloc_gpu_slot(uint32_t cell, uint8_t init_freq = 1);
#endif

        const uint8_t *cached(uint32_t page, bool demand = false) {
            if (tail_id == int64_t(page))
                return tail.data;
            if (owner->writeback) {
                if (const auto *dirty = owner->writeback->lookup(uint32_t(il), page))
                    return dirty;
            }
            if (!host_slots || page >= location.size())
                return nullptr;
            const int32_t slot = location[page];
            if (slot < 0)
                return nullptr;
            if (demand)
                referenced[slot] = 1;
            return hot_data + size_t(slot) * stride;
        }

        void keep(uint32_t page, const uint8_t *ptr, bool demand = false) {
            if (!host_slots || page >= location.size())
                return;
            int32_t slot = location[page];
            if (slot < 0) {
                while (referenced[clock_hand]) {
                    referenced[clock_hand] = 0;
                    clock_hand = (clock_hand + 1) % host_slots;
                }
                slot = int32_t(clock_hand);
                clock_hand = (clock_hand + 1) % host_slots;
                if (tags[slot] >= 0)
                    location[tags[slot]] = -1;
                location[page] = slot;
                tags[slot] = int32_t(page);
            }
            if (demand)
                referenced[slot] = 1;
            std::memcpy(hot_data + size_t(slot) * stride, ptr, stride);
            if (scale_stride && hot_scales_data)
                std::memcpy(hot_scales_data + size_t(slot) * scale_stride,
                            reinterpret_cast<const uint8_t *>(logical_scales.data()) + size_t(page) * scale_stride,
                            scale_stride);
        }

        void write_pages(uint32_t first, size_t count, uint8_t *ptr);

        void flush_tail();

        void ingest_raw(const uint8_t *keys, const uint8_t *vals, const int32_t *pos, int n,
                        size_t k_row_stride, size_t v_row_stride, bool preserve_gpu_cur);

        void ingest(const Tensor *k, const Tensor *v, const Tensor *positions);

        std::vector<PageRun> plan_runs(const std::vector<uint32_t> &missing, const PrefillWindow *rotated,
                                       size_t &physical_pages) const;

#ifdef QWENEDGE_HAS_CUDA
        void assign_promotions(const std::vector<uint32_t> &miss_cells, std::vector<int32_t> &promote, bool &any_promoted);
#endif

        // Batch-prefetch all cold SSD pages selected across an entire tiled prefill chunk in one QD128 NVMe sweep.
        void prefetch_chunk_ssd(const Tensor *all_sel, const Tensor *all_pos);

#ifdef QWENEDGE_HAS_CUDA
        // Zero-split decode mailbox gather: overlaps with GPU attn_qkv + norm + rope!
        void gather_mailbox_host(const QsaMailboxSlot &slot);
#endif

        void gather_host(const Tensor *sel_tile, const Tensor *tile_positions, int cap,
                         int next_prefill_layer, bool last_tile, bool cuda_assemble);

        void commit_deferred_keep();

        void fetch_cells_to_buffers(const std::vector<uint32_t> &req_cells, PrefillWindow *rotated,
                                    uint8_t *dst_k, uint8_t *dst_v, bool defer_host_keep = false);
    };

    static std::atomic<uint64_t> next_instance;
    uint64_t instance_id = ++next_instance;
    std::filesystem::path dir_path;
    QsaKvFormat kv_format = QsaKvFormat::F16;
    int max_cells = 0;
    int max_batch_rows = 128;
    int prefill_tile_cap = 16;
    size_t qsa_layers = 0;
    bool has_gpu = false;
    size_t gpu_budget = 0;
    size_t host_budget = 0;
    size_t rotation_budget = 0;
    size_t gap_pages = 0;
    size_t overread_pct = 50;

    IoPool io_pool;
    std::unique_ptr<KvWriteback> writeback;
    AlignedBytes staging;
    AlignedBytes last_ssd_buf;
    int last_ssd_layer = -1;
    size_t last_ssd_pages = 0;
    std::vector<PageRun> last_ssd_runs;

    AlignedBytes chunk_ssd_buf;
    int chunk_ssd_layer = -1;
    std::vector<int32_t> chunk_page_slot;
    std::vector<uint32_t> chunk_used_pages;

    std::vector<std::pair<uint32_t, size_t>> deferred_keep_pages;
    size_t deferred_phys_pages = 0;
    std::vector<PageRun> deferred_runs;

    std::vector<uint32_t> scratch_cells, scratch_pages, scratch_misses;
    std::vector<int32_t> cell_rank, scratch_src_ids, scratch_promote;
    std::vector<uint8_t> page_members;
    std::vector<std::unique_ptr<LayerArchive>> layers;
    PrefillWindow windows[2];

#ifdef QWENEDGE_HAS_CUDA
    UploadArena upload;
    QsaMailbox *host_mailbox = nullptr;
    QsaMailbox *dev_mailbox = nullptr;
    std::thread mailbox_thread;
    std::mutex mailbox_mtx;
    std::condition_variable mailbox_cv;
    std::atomic<bool> mailbox_active{false};
    bool mailbox_stop = false;
    std::exception_ptr mailbox_error;
#endif

    Archive(Devices &devices, const std::string &dir, int cells, int archived_layers,
         int total_layers, int gpu_mb, int host_mb, int batch_rows,
         QsaKvFormat format = QsaKvFormat::F16);

    ~Archive();

#ifdef QWENEDGE_HAS_CUDA
    void prepare_mailbox();

    void finish_mailbox();

    void mailbox_loop();
#endif

    const uint8_t *find_chunk_ssd(int layer, uint32_t page, size_t stride) const {
        if (chunk_ssd_layer != layer || page >= chunk_page_slot.size())
            return nullptr;
        const int32_t slot = chunk_page_slot[page];
        return slot >= 0 ? (chunk_ssd_buf.data + size_t(slot) * stride) : nullptr;
    }

    void clear_chunk_ssd();

    const uint8_t *find_last_ssd(int layer, uint32_t page, size_t stride) const {
        if (last_ssd_layer != layer || last_ssd_runs.empty() || !last_ssd_buf.data)
            return nullptr;
        auto it = std::upper_bound(last_ssd_runs.begin(), last_ssd_runs.end(), page,
                                   [](uint32_t p, const PageRun &r) { return p < r.begin; });
        if (it == last_ssd_runs.begin())
            return nullptr;
        --it;
        if (page >= it->begin && page < it->begin + it->count)
            return last_ssd_buf.data + (it->staging + size_t(page - it->begin)) * stride;
        return nullptr;
    }

    void invalidate_last_ssd(int layer, uint32_t first, uint32_t end);

    PrefillWindow *find_window(int layer) {
        for (auto &w : windows)
            if (w.layer == layer)
                return &w;
        return nullptr;
    }

    void rotate_prefill(int current_layer, int next_layer);

    LayerArchive &at(int global_layer) {
        if (global_layer < 0)
            throw std::out_of_range("Negative QSA layer index");
        if (size_t(global_layer) >= layers.size())
            layers.resize(size_t(global_layer) + 1);
        if (!layers[global_layer])
            layers[global_layer] = std::make_unique<LayerArchive>(this, global_layer);
        return *layers[global_layer];
    }

    void drain();

    void clear();
};

} // namespace qwenedge::native::kv
