#pragma once
#include "model/kv_format.hpp"
#include "model/model.hpp"
#include "model/kv_format.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace qwenedge::native {

inline constexpr int kQsaMaxDecodeRows = 16;
inline constexpr int kQsaMaxSelPerRow  = 4096;
inline constexpr int kQsaMailboxRing   = 4;
inline constexpr int kQsaDirectCurBase = 1 << 20;

struct QsaTileKv {
    Tensor *k = nullptr;
    Tensor *v = nullptr;
    Tensor *mask = nullptr;
    int cap = 0;
};

namespace kv { struct Archive; }

class QsaSsdStore {
  public:
    QsaSsdStore(Devices &devices, const std::string &dir, int max_cells, int qsa_layers,
                int total_layers, int gpu_mb, int host_mb, int max_batch_rows,
                QsaKvFormat format = QsaKvFormat::F16);
    ~QsaSsdStore();

    QsaSsdStore(const QsaSsdStore &) = delete;
    QsaSsdStore &operator=(const QsaSsdStore &) = delete;

    QsaKvFormat kv_format() const;
    bool is_q8() const { return kv_format() == QsaKvFormat::Q8; }
    void init_layer(int global_layer, int head_dim, int kv_heads, int index_budget);
    void drain();
    void clear();
#ifdef QWENEDGE_HAS_METAL
    struct MetalLayer {
        int ordinal, direct_rows;
        Tensor *hot, *hot_scales, *selected, *mapped, *rows, *pref_selected;
    };
    void enable_metal(Devices &, int verify_rows);
    bool metal() const { return bool(metal_); }
    size_t metal_host_budget() const;
    size_t metal_hot_bytes() const;
    bool resize_metal_hot(Devices &, size_t new_host_budget);
    bool shrink_metal_hot_for_prefill(Devices &);
    size_t decode_io_headroom() const;
    void *events() const;
    const MetalLayer &metal_layer(int layer) const;
    bool metal_kv_overflows(int layer) const;
    void start_metal(int pos, int rows, Tensor *bank0, Tensor *bank1, int selection_width,
                     bool verify = false, bool grouped = false,
                     Tensor *scale_bank0 = nullptr, Tensor *scale_bank1 = nullptr);
    void finish_metal(bool cancel);
    void commit_verified(int pos, int count, std::span<const int> path = {});
#endif

    // Activate / quiesce persistent CPU mailbox worker around non-prefill graph runs.
    void prepare_mailbox();
    void finish_mailbox();

    bool can_use_mailbox(const Devices &devices, bool cpu_kv, int global_layer,
                         int rows, int index_budget, int compress_ratio) const;
    int max_prefill_tile_rows(int window) const;

    // Zero-split GPU mailbox decode path:
    // 1. Early publish (after qsa_select, before attn_qkv projections) to overlap host/SSD work with GPU QKV math.
    Tensor *mailbox_publish_gather(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                   int global_layer, int window, int index_budget, int compress_ratio,
                                   Tensor *positions, Tensor *sel_or_dep, bool has_sel);

    // 2. Export fresh K/V for async SSD archive, wait for gather plan, scatter promotions & assemble compact K/V/mask.
    QsaTileKv mailbox_finish_gather(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                    int global_layer, int window, int index_budget, int compress_ratio,
                                    Tensor *pub_dep, Tensor *k_cur, Tensor *v_cur);

    // Archive K/V rows [pos .. pos + n - 1] without gathering (used by Pass::MtpSeed; uses GPU mailbox when n <= 16).
    Tensor *write_only(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                       int global_layer, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                       bool allow_mailbox = false);

    // Archive K/V rows once when tiling a large prefill chunk across multiple gather tiles.
    Tensor *write_batch(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                        int global_layer, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                        Tensor *all_sel = nullptr);

    // Gather compact K, V, and causal/sparse FP16 mask for a prefill query tile.
    QsaTileKv gather_tile(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                          int global_layer, int window, int index_budget, int compress_ratio,
                          Tensor *k_cur, Tensor *v_cur, Tensor *all_positions, Tensor *written_dep,
                          Tensor *sel_tile, Tensor *tile_positions, int next_prefill_layer, bool last_tile);


  private:
    std::unique_ptr<kv::Archive> impl_;
#ifdef QWENEDGE_HAS_METAL
    struct Metal;
    struct MetalDeleter { void operator()(Metal *) const; };
    std::unique_ptr<Metal, MetalDeleter> metal_;
#endif
};

std::shared_ptr<QsaSsdStore> make_qsa_ssd_store(Devices &devices, const std::string &dir, int max_cells,
                                                int qsa_layers, int total_layers, int gpu_mb,
                                                int host_mb, int max_batch_rows,
                                                QsaKvFormat format = QsaKvFormat::F16);

#ifdef QWENEDGE_HAS_CUDA
enum QsaMailboxOp : int32_t {
    QSA_MAILBOX_GATHER_AND_INGEST = 1,
    QSA_MAILBOX_WRITE_ONLY        = 2,
};

struct alignas(64) QsaMailboxSlot {
    int32_t op;
    int32_t layer;
    int32_t rows;
    int32_t cap;
    int32_t has_sel;
    int32_t n_sel;
    int32_t pad[2];
    alignas(16) int32_t pos[kQsaMaxDecodeRows];
    alignas(16) int32_t sel[kQsaMaxDecodeRows * kQsaMaxSelPerRow];
    alignas(16) uint8_t k_cur[kQsaMaxDecodeRows * 2048];
    alignas(16) uint8_t v_cur[kQsaMaxDecodeRows * 2048];
};

struct QsaMailbox {
    alignas(64) uint32_t gather_published;
    alignas(64) uint32_t kv_published;
    alignas(64) uint32_t gather_completed;
    alignas(64) uint32_t ingest_completed;
    alignas(64) int32_t  timed_out;
    QsaMailboxSlot slots[kQsaMailboxRing];
};

struct alignas(16) QsaDevicePlanHeader {
    uint64_t off_missed_k;
    uint64_t off_missed_v;
    uint64_t off_src_ids;
    uint64_t off_promote;
    uint64_t off_mask;
    int32_t  active_cells;
    int32_t  miss_cells;
    int32_t  has_promotions;
    int32_t  cur_rows;
    int32_t  cur_promote[kQsaMaxDecodeRows];
    int32_t  mask_stride;
    int32_t  pad[1];
};
static_assert(sizeof(QsaDevicePlanHeader) == 128);

struct QsaLayerDeviceCtx {
    void       *d_k_cache = nullptr;
    void       *d_v_cache = nullptr;
    const void *d_staging = nullptr;
    const void *d_mailbox_staging = nullptr;
    QsaMailbox *d_mailbox = nullptr;
    int         row_bytes = 0;
};

struct QsaCudaAssembleArgs {
    void       *d_k_cache = nullptr;
    void       *d_v_cache = nullptr;
    const void *d_staging = nullptr;
    int         row_bytes = 0;
    int         cap = 0;
    int         query_rows = 0;
};

bool qsa_cuda_fp8_index_supported();
void qsa_cuda_alloc_device(void **ptr, size_t bytes);
void qsa_cuda_free_device(void *ptr);
void qsa_cuda_memset_device(void *ptr, int value, size_t bytes);
void qsa_cuda_alloc_pinned(void **ptr, size_t bytes);
void qsa_cuda_alloc_mapped(void **host_ptr, void **dev_ptr, size_t bytes);
void qsa_cuda_free_pinned(void *ptr);
void *qsa_cuda_create_stream();
void qsa_cuda_destroy_stream(void *stream);
void qsa_cuda_upload_sync(void *dst_dev, const void *src_pinned, size_t bytes, void *stream);

Tensor *qsa_cuda_update_index_keys(ggml_context *c, Tensor *k_raw, Tensor *raw_ring,
                                   Tensor *pooled_keys, Tensor *k_norm, Tensor *positions,
                                   int pool, int rot, float eps, float base);

Tensor *qsa_cuda_select_cells(ggml_context *c, Tensor *scores, Tensor *positions,
                              Tensor *dep, int pool, int top);

Tensor *qsa_cuda_select_tiled(ggml_context *c, ggml_backend_t backend, Tensor *pooled_f16, Tensor *q_f32,
                              Tensor *positions, Tensor *index_dep,
                              int heads, int pool, int top);

Tensor *qsa_cuda_assemble_kv(ggml_context *c, Tensor *gather_dep, size_t total_bytes,
                             const QsaCudaAssembleArgs &args);

Tensor *qsa_cuda_mailbox_publish_gather(ggml_context *c, Tensor *positions, Tensor *sel_or_dep,
                                        QsaMailbox *dev_box, int global_layer, int cap, bool has_sel);

Tensor *qsa_cuda_mailbox_finish_gather(ggml_context *c, Tensor *pub_dep, Tensor *kf, Tensor *vf,
                                       size_t total_bytes, const QsaLayerDeviceCtx *dev_ctx,
                                       int cap, int query_rows);

Tensor *qsa_cuda_mailbox_write_only(ggml_context *c, Tensor *kf, Tensor *vf, Tensor *positions,
                                    const QsaLayerDeviceCtx *dev_ctx, int global_layer, int rows);

Tensor *qsa_cuda_write_kv_mapped(ggml_context *c, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                 void *k_dev_ptr, void *v_dev_ptr, int kv_stride_elems,
                                 Tensor *k_gpu_hot = nullptr, Tensor *v_gpu_hot = nullptr,
                                 QsaKvFormat kv_format = QsaKvFormat::F16);

Tensor *qsa_cuda_index_select_hi(ggml_context *c, ggml_backend_t backend,
                                 Tensor *x_f32, Tensor *w_ik_bf16, Tensor *w_ik_norm,
                                 Tensor *w_iq_bf16, Tensor *w_iq_norm,
                                 Tensor *raw_ring, Tensor *pooled_f16, Tensor *positions,
                                 int groups, int heads, int pool, int top,
                                 int rot_dims, float eps, float base,
                                 Tensor *active_rows = nullptr,
                                 Tensor *tree_rows = nullptr,
                                 Tensor *tree_k_dst = nullptr);
bool qsa_cuda_reserve_prefill_layer_stage(size_t k_bytes, size_t v_bytes, size_t min_free_bytes = (1850ull << 20));
void qsa_cuda_release_prefill_layer_stage();
void qsa_cuda_set_prefill_group_pos(int group_pos);
void qsa_cuda_set_prefill_max_pos(int max_pos);
void qsa_cuda_warmup_prefill(int prefill_rows = 4096);
void qsa_cuda_free_lru_for_hot(const void *k_hot_ptr);

Tensor *qsa_cuda_sparse_attn(ggml_context *c, Tensor *q, Tensor *k_src_or_dep, Tensor *v_src_or_null,
                             Tensor *sel_ids_or_null, Tensor *positions,
                             const void *k_dev_override, const void *v_dev_override,
                             int kv_heads, int head_dim, int window, float scale,
                             Tensor *k_gpu_hot = nullptr, Tensor *v_gpu_hot = nullptr,
                             QsaKvFormat kv_format = QsaKvFormat::F16,
                             Tensor *gate_full = nullptr,
                             bool wait_qsa_hi = false,
                             Tensor *active_rows = nullptr);
#endif

} // namespace qwenedge::native
