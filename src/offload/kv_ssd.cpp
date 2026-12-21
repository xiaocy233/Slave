#include "kv/archive.hpp"

namespace qwenedge::native {

using namespace kv;

namespace {
Tensor *typed_view_3d(ggml_context *c, Tensor *arena, size_t offset, ggml_type type,
                      int64_t d0, int64_t d1, int64_t d2) {
    const size_t row = ggml_row_size(type, d0);
    const size_t bytes = row * size_t(d1) * size_t(d2);
    auto *v = ggml_view_1d(c, arena, int64_t(bytes), offset);
    v->type = type;
    v->ne[0] = d0;
    v->ne[1] = d1;
    v->ne[2] = d2;
    v->ne[3] = 1;
    v->nb[0] = ggml_type_size(type);
    v->nb[1] = row;
    v->nb[2] = row * size_t(d1);
    v->nb[3] = bytes;
    return v;
}


void write_custom_op(Tensor *dst, int ith, int, void *userdata) {
    if (ith != 0)
        return;
    try {
        auto *layer = static_cast<kv::Archive::LayerArchive *>(userdata);
        layer->ingest(dst->src[0], dst->src[1], dst->src[2]);
        if (dst->src[3] != nullptr)
            layer->prefetch_chunk_ssd(dst->src[3], dst->src[2]);
        *static_cast<int32_t *>(dst->data) = 1;
    } catch (const std::exception &e) {
        GGML_ABORT("QSA SSD write failed: %s", e.what());
    }
}

void gather_custom_op(Tensor *dst, int ith, int, void *userdata) {
    if (ith != 0)
        return;
    try {
        auto *layer = static_cast<kv::Archive::LayerArchive *>(userdata);
        const bool fused_write = dst->op_params[6] != 0;
        const int cap = dst->op_params[7];
        const int next_prefill_layer = dst->op_params[8];
        const bool last_tile = dst->op_params[9] != 0;
        const bool has_sel = dst->op_params[10] != 0;
        const bool cuda_assemble = dst->op_params[11] != 0;

        if (fused_write) {
            layer->ingest(dst->src[0], dst->src[1], dst->src[2]);
            const Tensor *tile_pos = dst->src[3];
            const Tensor *sel = has_sel ? dst->src[4] : nullptr;
            layer->gather_host(sel, tile_pos, cap, next_prefill_layer, last_tile, cuda_assemble);
        } else {
            const Tensor *tile_pos = dst->src[1];
            const Tensor *sel = has_sel ? dst->src[2] : nullptr;
            layer->gather_host(sel, tile_pos, cap, next_prefill_layer, last_tile, cuda_assemble);
        }

        if (cuda_assemble) {
            *static_cast<int32_t *>(dst->data) = 1;
        } else {
            std::memcpy(dst->data, layer->cpu_stage_bytes.data(), layer->cpu_stage_bytes.size());
        }
    } catch (const std::exception &e) {
        GGML_ABORT("QSA SSD gather failed: %s", e.what());
    }
}

} // namespace

QsaSsdStore::QsaSsdStore(Devices &devices, const std::string &dir, int max_cells, int qsa_layers,
                         int total_layers, int gpu_mb, int host_mb, int max_batch_rows, QsaKvFormat format)
    : impl_(std::make_unique<kv::Archive>(devices, dir, max_cells, qsa_layers, total_layers, gpu_mb, host_mb, max_batch_rows, format)) {}

QsaSsdStore::~QsaSsdStore() = default;

QsaKvFormat QsaSsdStore::kv_format() const {
    return impl_->kv_format;
}

void QsaSsdStore::init_layer(int global_layer, int head_dim, int kv_heads, int index_budget) {
    impl_->at(global_layer).init(head_dim, kv_heads, index_budget);
}

void QsaSsdStore::drain() { impl_->drain(); }
void QsaSsdStore::clear() { impl_->clear(); }

void QsaSsdStore::prepare_mailbox() {
#ifdef QWENEDGE_HAS_CUDA
    impl_->prepare_mailbox();
#endif
}

void QsaSsdStore::finish_mailbox() {
#ifdef QWENEDGE_HAS_CUDA
    impl_->finish_mailbox();
#endif
}

bool QsaSsdStore::can_use_mailbox(const Devices &devices, bool cpu_kv, int global_layer,
                                  int rows, int index_budget, int compress_ratio) const {
#ifdef QWENEDGE_HAS_CUDA
    if (!devices.gpu || cpu_kv || !impl_->dev_mailbox || rows < 1 || rows > kQsaMaxDecodeRows)
        return false;
    const auto &l = impl_->at(global_layer);
    if (l.kb == 0 || l.kb > 2048 || (l.kb % 16) != 0)
        return false;
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    return n_sel <= kQsaMaxSelPerRow;
#else
    (void)devices;
    (void)cpu_kv;
    (void)global_layer;
    (void)rows;
    (void)index_budget;
    (void)compress_ratio;
    return false;
#endif
}

int QsaSsdStore::max_prefill_tile_rows(int window) const {
    if (window <= 8192)
        return 64;
    if (window <= 16384)
        return 32;
    return impl_->prefill_tile_cap;
}

Tensor *QsaSsdStore::mailbox_publish_gather(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                            int global_layer, int window, int index_budget, int compress_ratio,
                                            Tensor *positions, Tensor *sel_or_dep, bool has_sel) {
#ifdef QWENEDGE_HAS_CUDA
    const int rows = int(positions->ne[0]);
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    const int cap = has_sel
                        ? int(round_up(size_t(std::min(window, rows * n_sel)), 256))
                        : int(round_up(size_t(window), 256));
    auto *pub = qsa_cuda_mailbox_publish_gather(c, positions, sel_or_dep, impl_->dev_mailbox,
                                                global_layer, cap, has_sel);
    ggml_backend_sched_set_tensor_backend(sched, pub, devices.fast());
    return pub;
#else
    (void)c;
    (void)sched;
    (void)devices;
    (void)global_layer;
    (void)window;
    (void)index_budget;
    (void)compress_ratio;
    (void)positions;
    (void)sel_or_dep;
    (void)has_sel;
    GGML_ABORT("QSA mailbox requires CUDA");
#endif
}

QsaTileKv QsaSsdStore::mailbox_finish_gather(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                             int global_layer, int window, int index_budget, int compress_ratio,
                                             Tensor *pub_dep, Tensor *k_cur, Tensor *v_cur) {
#ifdef QWENEDGE_HAS_CUDA
    auto &l = impl_->at(global_layer);
    l.dev_ctx.d_staging = impl_->upload.d_staging;
    l.dev_ctx.d_mailbox_staging = impl_->upload.d_mapped;
    const int rows = int(k_cur->ne[2]);
    const bool has_sel = window > index_budget;
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    const int cap = has_sel
                        ? int(round_up(size_t(std::min(window, rows * n_sel)), 256))
                        : int(round_up(size_t(window), 256));

    auto *kf = k_cur->type == GGML_TYPE_F16
                   ? (ggml_is_contiguous(k_cur) ? k_cur : ggml_cont(c, k_cur))
                   : ggml_cast(c, k_cur, GGML_TYPE_F16);
    auto *vf = v_cur->type == GGML_TYPE_F16
                   ? (ggml_is_contiguous(v_cur) ? v_cur : ggml_cont(c, v_cur))
                   : ggml_cast(c, v_cur, GGML_TYPE_F16);
    ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
    ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());

    const size_t k_bytes = size_t(cap) * l.kb;
    const size_t v_bytes = size_t(cap) * l.vb;
    const size_t m_bytes = size_t(cap) * size_t(rows) * sizeof(ggml_fp16_t);
    const size_t total_bytes = k_bytes + v_bytes + m_bytes;

    auto *arena_node = qsa_cuda_mailbox_finish_gather(c, pub_dep, kf, vf, total_bytes, &l.dev_ctx, cap, rows);
    ggml_backend_sched_set_tensor_backend(sched, arena_node, devices.fast());

    QsaTileKv out{};
    out.k = typed_view_3d(c, arena_node, 0, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.v = typed_view_3d(c, arena_node, k_bytes, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.mask = typed_view_3d(c, arena_node, k_bytes + v_bytes, GGML_TYPE_F16, cap, rows, 1);
    out.cap = cap;
    return out;
#else
    (void)c;
    (void)sched;
    (void)devices;
    (void)global_layer;
    (void)window;
    (void)index_budget;
    (void)compress_ratio;
    (void)pub_dep;
    (void)k_cur;
    (void)v_cur;
    GGML_ABORT("QSA mailbox requires CUDA");
#endif
}

Tensor *QsaSsdStore::write_only(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                int global_layer, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                bool allow_mailbox) {
#ifdef QWENEDGE_HAS_CUDA
    const int rows = int(positions->ne[0]);
    if (allow_mailbox && devices.gpu && impl_->dev_mailbox && rows >= 1 && rows <= kQsaMaxDecodeRows) {
        auto &l = impl_->at(global_layer);
        if (l.kb > 0 && l.kb <= 2048 && (l.kb % 16) == 0) {
            l.dev_ctx.d_staging = impl_->upload.d_staging;
            l.dev_ctx.d_mailbox_staging = impl_->upload.d_mapped;
            auto *kf = k_cur->type == GGML_TYPE_F16
                           ? (ggml_is_contiguous(k_cur) ? k_cur : ggml_cont(c, k_cur))
                           : ggml_cast(c, k_cur, GGML_TYPE_F16);
            auto *vf = v_cur->type == GGML_TYPE_F16
                           ? (ggml_is_contiguous(v_cur) ? v_cur : ggml_cont(c, v_cur))
                           : ggml_cast(c, v_cur, GGML_TYPE_F16);
            ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());
            auto *node = qsa_cuda_mailbox_write_only(c, kf, vf, positions, &l.dev_ctx, global_layer, rows);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            return node;
        }
    }
#else
    (void)allow_mailbox;
#endif
    return write_batch(c, sched, devices, global_layer, k_cur, v_cur, positions);
}

Tensor *QsaSsdStore::write_batch(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                 int global_layer, Tensor *k_cur, Tensor *v_cur, Tensor *positions,
                                 Tensor *all_sel) {
    auto &l = impl_->at(global_layer);
    auto *kf = k_cur->type == GGML_TYPE_F16 ? k_cur : ggml_cast(c, k_cur, GGML_TYPE_F16);
    auto *vf = v_cur->type == GGML_TYPE_F16 ? v_cur : ggml_cast(c, v_cur, GGML_TYPE_F16);
    if (devices.gpu) {
        ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());
    }
    Tensor *args[]{kf, vf, positions, all_sel};
    auto *node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, all_sel ? 4 : 3, write_custom_op, 1, &l);
    ggml_backend_sched_set_tensor_backend(sched, node, devices.cpu.get());
    ggml_set_name(node, "qsa_ssd_write");
    return node;
}

QsaTileKv QsaSsdStore::gather_tile(ggml_context *c, ggml_backend_sched_t sched, Devices &devices,
                                   int global_layer, int window, int index_budget, int compress_ratio,
                                   Tensor *k_cur, Tensor *v_cur, Tensor *all_positions, Tensor *written_dep,
                                   Tensor *sel_tile, Tensor *tile_positions, int next_prefill_layer, bool last_tile) {
    auto &l = impl_->at(global_layer);
    const int rows = int(tile_positions->ne[0]);
    const int n_sel = (index_budget / compress_ratio) * compress_ratio + (compress_ratio - 1);
    const int cap = sel_tile
                        ? int(round_up(size_t(std::min(window, rows * n_sel)), 256))
                        : int(round_up(size_t(window), 256));

    const size_t k_bytes = size_t(cap) * l.kb;
    const size_t v_bytes = size_t(cap) * l.vb;
    const size_t m_bytes = size_t(cap) * size_t(rows) * sizeof(ggml_fp16_t);
    const size_t total_bytes = k_bytes + v_bytes + m_bytes;

    const bool fused_write = (written_dep == nullptr);
    const bool has_sel = (sel_tile != nullptr);
#ifdef QWENEDGE_HAS_CUDA
    const bool cuda_assemble = bool(devices.gpu);
#else
    const bool cuda_assemble = false;
#endif

    Tensor *args[6]{};
    int n_args = 0;
    if (fused_write) {
        auto *kf = k_cur->type == GGML_TYPE_F16 ? k_cur : ggml_cast(c, k_cur, GGML_TYPE_F16);
        auto *vf = v_cur->type == GGML_TYPE_F16 ? v_cur : ggml_cast(c, v_cur, GGML_TYPE_F16);
        if (devices.gpu) {
            ggml_backend_sched_set_tensor_backend(sched, kf, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, vf, devices.fast());
        }
        args[n_args++] = kf;
        args[n_args++] = vf;
        args[n_args++] = all_positions;
        args[n_args++] = tile_positions;
        if (has_sel)
            args[n_args++] = sel_tile;
    } else {
        args[n_args++] = written_dep;
        args[n_args++] = tile_positions;
        if (has_sel)
            args[n_args++] = sel_tile;
    }

    Tensor *arena_node = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (cuda_assemble) {
        auto *gather_node = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, n_args, gather_custom_op, 1, &l);
        gather_node->op_params[6] = int(fused_write);
        gather_node->op_params[7] = cap;
        gather_node->op_params[8] = next_prefill_layer;
        gather_node->op_params[9] = int(last_tile);
        gather_node->op_params[10] = int(has_sel);
        gather_node->op_params[11] = 1;
        ggml_backend_sched_set_tensor_backend(sched, gather_node, devices.cpu.get());
        ggml_set_name(gather_node, "qsa_ssd_gather");

        QsaCudaAssembleArgs cargs{};
        cargs.d_k_cache = l.d_k_cache;
        cargs.d_v_cache = l.d_v_cache;
        cargs.d_staging = impl_->upload.d_staging;
        cargs.row_bytes = int(l.kb);
        cargs.cap = cap;
        cargs.query_rows = rows;
        arena_node = qsa_cuda_assemble_kv(c, gather_node, total_bytes, cargs);
        ggml_backend_sched_set_tensor_backend(sched, arena_node, devices.fast());
    } else
#endif
    {
        arena_node = ggml_custom_4d(c, GGML_TYPE_I8, int64_t(total_bytes), 1, 1, 1, args, n_args, gather_custom_op, 1, &l);
        arena_node->op_params[6] = int(fused_write);
        arena_node->op_params[7] = cap;
        arena_node->op_params[8] = next_prefill_layer;
        arena_node->op_params[9] = int(last_tile);
        arena_node->op_params[10] = int(has_sel);
        arena_node->op_params[11] = 0;
        ggml_backend_sched_set_tensor_backend(sched, arena_node, devices.cpu.get());
        ggml_set_name(arena_node, "qsa_ssd_gather_cpu");
    }

    QsaTileKv out{};
    out.k = typed_view_3d(c, arena_node, 0, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.v = typed_view_3d(c, arena_node, k_bytes, GGML_TYPE_F16, l.head_dim, l.kv_heads, cap);
    out.mask = typed_view_3d(c, arena_node, k_bytes + v_bytes, GGML_TYPE_F16, cap, rows, 1);
    out.cap = cap;
    return out;
}

std::shared_ptr<QsaSsdStore> make_qsa_ssd_store(Devices &devices, const std::string &dir, int max_cells,
                                                int qsa_layers, int total_layers, int gpu_mb,
                                                int host_mb, int max_batch_rows, QsaKvFormat format) {
    return std::make_shared<QsaSsdStore>(devices, dir, max_cells, qsa_layers, total_layers,
                                         gpu_mb, host_mb, max_batch_rows, format);
}

} // namespace qwenedge::native
