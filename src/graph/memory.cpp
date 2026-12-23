#include "memory.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

namespace qwenedge::native {

static int kv_capacity(const Weights &w, const Shape &s, int cap, bool gpu) {
    if (!w.architecture.dflash2()) return cap;
    int rows = std::min(cap, s.window);
#ifdef QWENEDGE_HAS_CUDA
    // A fused CUDA round may write rejected rows before rollback.
    rows = std::min(cap, s.window + 8);
#elif defined(QWENEDGE_HAS_METAL)
    // Ring MPP loads a full 128-key tile, including its masked tail.
    if (gpu && s.window == 2048) rows = (rows + 127) / 128 * 128;
#endif
    (void)gpu;
    return rows;
}

std::vector<uint8_t> KvBudget::plan(const Weights &w, int context, bool gpu, bool force_host,
                                    const qwenedge_callbacks &cb, bool draft, bool tree, bool ssd, QsaKvFormat format) {
    if (gpu_mb < 0 && host_mb < 0) return {};
    const Shape s(w, draft && !w.architecture.feature_draft());
    std::vector<uint8_t> host(s.layers);
    for (int i = 0; i < s.layers; ++i) {
        if (s.recurrent[i]) continue;
        const int layer = i + s.first_layer;
        const bool qsa = s.qsa_ratio(i) > 0;
        bool cpu = !gpu || force_host || (cb.host_kv && cb.host_kv(cb.user, layer, draft));
        if (ssd && s.archives_kv(i, w.architecture.graph)) {
            host[i] = cpu;
            continue; // SSD slots and pages use the budget left after resident KV.
        }
        const auto type = qsa ? format : QsaKvFormat::F16;
        const size_t row = qsa_kv_row_bytes(s.head_dim, s.kv_heads, type);
        const size_t bytes = row * kv_capacity(w, s, context, true);
        if (!cpu && (gpu_mb < 0 || gpu_bytes + bytes <= (size_t(gpu_mb) << 20))) {
            gpu_bytes += bytes;
            ++gpu_layers;
            continue;
        }
#ifdef QWENEDGE_HAS_CUDA
        // On CUDA, QSA layers (FP16/Q8/K8V4) overflowing GPU budget without SSD can spill to
        // GPU-accessible zero-sync pinned host RAM instead of falling back to slow CPU attention.
        if (!tree && !ssd && !cpu && qsa && !w.architecture.feature_draft() &&
            s.head_dim == 256 && (s.heads == 8 * s.kv_heads || s.heads == 12 * s.kv_heads)) {
            host_bytes += row * kv_capacity(w, s, context, true);
            ++host_layers;
            if (host_mb >= 0 && host_bytes > (size_t(host_mb) << 20))
                throw std::invalid_argument("Insufficient --kv-gpu-mb / --kv-host-mb for QSA KV at this --ctx");
            continue;
        }
#endif
        if (tree || type != QsaKvFormat::F16)
            throw std::invalid_argument("Insufficient --kv-gpu-mb for GPU-only tree or quantized KV");
#if 0
        if (false) {
            host_bytes += row * kv_capacity(w, s, context, true);
            ++host_layers;
            if (host_mb >= 0 && host_bytes > (size_t(host_mb) << 20))
                throw std::invalid_argument("Insufficient --kv-gpu-mb / --kv-host-mb for QSA KV at this --ctx");
            continue;
        }
#endif
        host[i] = 1;
        host_bytes += row * kv_capacity(w, s, context, false);
        ++host_layers;
        if (host_mb >= 0 && host_bytes > (size_t(host_mb) << 20))
            throw std::invalid_argument("Insufficient --kv-gpu-mb / --kv-host-mb for whole KV layers at this --ctx");
    }
    return host;
}

Memory::Memory(Devices &d, const Weights &w, const Shape &s, const qwenedge_callbacks &cb, const RunnerConfig &cfg)
    : fast_arena(arena((11 * size_t(s.layers) + 8) * ggml_tensor_overhead())),
      host_arena(arena((3 * size_t(s.layers) + 8) * ggml_tensor_overhead())), kv_ssd(cfg.kv_ssd),
      layers(s.layers), capture_hc_mean(cfg.capture_hc_mean),
      capacity(cfg.capacity), slots(cfg.width + 1), tree_tape(cfg.tree_verification) {
    const bool is_draft = cfg.source != nullptr;
    const int cap = cfg.capacity, width = cfg.width;
    const auto host_layers = cfg.host_layers;
    const bool any_host = cfg.host_kv || cb.host_kv || std::find(host_layers.begin(), host_layers.end(), 1) != host_layers.end();
#ifdef QWENEDGE_HAS_CUDA
    // Automatically place FP16 QSA KV in zero-copy pinned host RAM (keeping pooled_index_keys
    // and an optional cell-level GDDR7 hot ring on GPU) when full GPU KV would exceed VRAM,
    // displace routed experts, or exceed an explicit --kv-gpu-mb / planner kv_gpu_hot_mb cap.
    bool use_mapped_qsa_kv = false;
    int mapped_gpu_hot_cells = 0;
    if (d.gpu && !kv_ssd && !any_host && !cfg.tree_verification &&
        !w.architecture.feature_draft() &&
        s.head_dim == 256 && (s.heads == 8 * s.kv_heads || s.heads == 12 * s.kv_heads)) {
        size_t total_qsa_kv_bytes = 0;
        int qsa_layer_count = 0;
        int qsa_rows = 0;
        const size_t qsa_cell_bytes = qsa_kv_row_bytes(s.head_dim, s.kv_heads, cfg.kv_format);
        for (int li = 0; li < s.layers; ++li) {
            if (!s.recurrent[li] && s.qsa_ratio(li) > 0) {
                const int rows = kv_capacity(w, s, cap, true);
                qsa_rows = std::max(qsa_rows, rows);
                total_qsa_kv_bytes += qsa_cell_bytes * size_t(rows);
                ++qsa_layer_count;
            }
        }
        if (total_qsa_kv_bytes > 0 && qsa_layer_count > 0) {
            const bool host_allowed = cfg.kv_host_mb != 0;
            size_t host_limit_bytes = 0;
            if (cfg.kv_host_mb > 0) {
                host_limit_bytes = size_t(cfg.kv_host_mb) << 20;
            } else if (cfg.kv_host_mb == QWENEDGE_KV_BUDGET_UNLIMITED) {
                host_limit_bytes = std::numeric_limits<size_t>::max();
            } else if (cfg.kv_host_mb == QWENEDGE_KV_BUDGET_AUTO) {
                const size_t pack = expert_pack_budget();
                host_limit_bytes = pack > (4ull << 30) ? (pack - (4ull << 30)) : 0;
            }
            const bool fits_host = host_allowed && total_qsa_kv_bytes <= host_limit_bytes;
            size_t source_gpu_kv_bytes = 0;
            if (is_draft && cfg.source) {
                for (const auto &sl : cfg.source->layers) {
                    if (sl.k_gpu_hot) source_gpu_kv_bytes += ggml_nbytes(sl.k_gpu_hot);
                    if (sl.v_gpu_hot) source_gpu_kv_bytes += ggml_nbytes(sl.v_gpu_hot);
                    if (!sl.uses_mapped_kv && sl.k && sl.k->buffer != cfg.source->host_buffer.get())
                        source_gpu_kv_bytes += ggml_nbytes(sl.k) + (sl.v ? ggml_nbytes(sl.v) : 0);
                }
            }
            const int effective_gpu_mb = cfg.kv_gpu_hot_mb >= 0 ? cfg.kv_gpu_hot_mb : cfg.kv_gpu_mb;
            if (effective_gpu_mb == 0) {
                if (!fits_host)
                    throw std::invalid_argument("Insufficient --kv-host-mb for QSA KV with --kv-gpu-mb 0");
                use_mapped_qsa_kv = true;
            } else if (effective_gpu_mb > 0) {
                const size_t raw_cap = size_t(effective_gpu_mb) << 20;
                const size_t gpu_cap = (cfg.kv_gpu_hot_mb < 0 && is_draft)
                    ? (raw_cap > source_gpu_kv_bytes ? (raw_cap - source_gpu_kv_bytes) : 0)
                    : raw_cap;
                if (total_qsa_kv_bytes > gpu_cap) {
                    if (!fits_host)
                        throw std::invalid_argument("Insufficient --kv-gpu-mb / --kv-host-mb for QSA KV");
                    use_mapped_qsa_kv = true;
                }
            } else if (effective_gpu_mb == QWENEDGE_KV_BUDGET_AUTO) {
                size_t dev_free = 0, dev_total = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(d.fast()), &dev_free, &dev_total);
                const bool exceeds_vram = dev_total > 0 && total_qsa_kv_bytes > dev_total / 3;
                const bool oom_guard = dev_total > 0 &&
                    total_qsa_kv_bytes > (dev_total * 3) / 16 &&
                    (w.device_weight_bytes() + total_qsa_kv_bytes > dev_total);
                use_mapped_qsa_kv = (exceeds_vram || oom_guard) && fits_host;
            } // QWENEDGE_KV_BUDGET_UNLIMITED (-1): keep QSA KV on GPU without proactive host spill

            if (use_mapped_qsa_kv) {
                size_t hot_budget_bytes = 0;
                if (cfg.kv_gpu_hot_mb >= 0) {
                    hot_budget_bytes = size_t(cfg.kv_gpu_hot_mb) << 20;
                } else if (cfg.kv_gpu_mb > 0) {
                    const size_t raw_cap = size_t(cfg.kv_gpu_mb) << 20;
                    hot_budget_bytes = is_draft
                        ? (raw_cap > source_gpu_kv_bytes ? (raw_cap - source_gpu_kv_bytes) : 0)
                        : raw_cap;
                } else if (cfg.kv_gpu_mb == QWENEDGE_KV_BUDGET_AUTO) {
                    size_t dev_free = 0, dev_total = 0;
                    ggml_backend_dev_memory(ggml_backend_get_device(d.fast()), &dev_free, &dev_total);
                    const size_t avail = dev_free > 0 ? dev_free : dev_total;
                    const size_t auto_cap = is_draft ? (64ull << 20) : (1024ull << 20);
                    hot_budget_bytes = std::min(auto_cap, avail / 8);
                }
                if (hot_budget_bytes > 0) {
                    const size_t per_layer_hot = hot_budget_bytes / size_t(qsa_layer_count);
                    int cells = int(std::min<size_t>(size_t(qsa_rows), per_layer_hot / qsa_cell_bytes));
                    cells = (cells / 64) * 64;
                    if (cells >= 64) {
                        mapped_gpu_hot_cells = cells;
                    }
                }
            }
            if (use_mapped_qsa_kv && !cfg.measure_only) {
                if (mapped_gpu_hot_cells > 0) {
                    const size_t hot_total_bytes = size_t(qsa_layer_count) * size_t(mapped_gpu_hot_cells) * qsa_cell_bytes;
                    std::fprintf(stderr,
                                 "CUDA QSA KV: using zero-sync pinned host RAM (%.2f GiB) + GPU hot ring (%d cells/layer, %.1f MiB; index keys on GPU)\n",
                                 double(total_qsa_kv_bytes) / double(1ull << 30),
                                 mapped_gpu_hot_cells,
                                 double(hot_total_bytes) / double(1ull << 20));
                } else {
                    std::fprintf(stderr,
                                 "CUDA QSA KV: using zero-sync pinned host RAM (%.2f GiB across QSA layers; index keys stay on GPU)\n",
                                 double(total_qsa_kv_bytes) / double(1ull << 30));
                }
            }
        }
    }
#endif
    for (int i = 0; i < s.layers; ++i) {
        auto &l = layers[i];
        if (s.recurrent[i]) {
            auto *kernel = w.get("blk." + std::to_string(i) + ".ssm_conv1d.weight");
            int conv_slots=slots;
#ifdef QWENEDGE_HAS_METAL
            if (cfg.tree_verification && d.gpu && !is_draft && s.hc > 1 && s.state_dim == 128)
                ++conv_slots;
#endif
            // Tree fusion reads committed history at slot zero while all
            // speculative snapshots are written to disjoint slots 1..8.
            l.conv = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                        (kernel->ne[0] - 1) * kernel->ne[1], conv_slots);
            const int64_t state_size = int64_t(s.state_dim) * s.state_dim * s.v_groups;
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#ifdef QWENEDGE_HAS_CUDA
            const bool compact = s.hc == 4 &&
                kernel->ne[0] == 4 && kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
                s.k_groups > 0 && s.v_groups % s.k_groups == 0;
#else
            const bool compact = (w.resident_backbone || s.hc > 1) && (!s.experts || s.hc > 1) && (cfg.tree_verification || width > 1);
#endif
            if (compact && d.gpu && (cfg.capture_final || (s.hc > 1 && !cfg.taps.empty())) && width > 0 && width < 16 &&
                !any_host && !cb.place && !cb.keep && s.state_dim == 128) {
                auto *bias = w.find(Weights::layer_name(i, "ssm_dt.bias"));
                auto *rate = w.find(Weights::layer_name(i, "ssm_a"));
                if (bias && rate && bias->type == GGML_TYPE_F32 && rate->type == GGML_TYPE_F32 &&
                    ggml_nelements(bias) == s.v_groups && ggml_nelements(rate) == s.v_groups) {
                    if (!update_control)
                        update_control = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_I32, 3);
                    // The anchor is followed by two alternating banks of aligned (key, delta, decay) records.
                    const int64_t record_size = int64_t(s.v_groups) * (2 * s.state_dim + 4);
                    l.updates = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_F32,
                                                  state_size + 2 * slots * record_size);
                    l.recurrent = ggml_view_2d(fast_arena.get(), l.updates, state_size, 1,
                                              state_size * sizeof(float), 0);
                }
            }
#endif
            if (!l.recurrent)
                l.recurrent = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, state_size, slots);
        } else {
            const bool on_cpu = d.gpu && (host_layers.empty()
                ? cfg.host_kv || (cb.host_kv && cb.host_kv(cb.user, i + s.first_layer, is_draft))
                : host_layers[i] != 0);
            auto *a = on_cpu ? host_arena.get() : fast_arena.get();
            const int global_layer = i + s.first_layer;
            const int ratio = s.qsa_ratio(i);
            if (kv_ssd && w.architecture.graph == BlockGraph::Hybrid) {
                kv_ssd->init_layer(global_layer, s.head_dim, s.kv_heads, 0);
            } else if (kv_ssd && ratio > 0) {
                kv_ssd->init_layer(global_layer, s.head_dim, s.kv_heads, s.index_budget);
                const int ring_cap = ((std::max(cfg.prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64;
                const int64_t raw_groups = (int64_t(cap) + ratio - 1) / ratio;
                const int64_t max_groups = (raw_groups + 63) & ~int64_t(63);
                l.index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, ring_cap);
#ifdef QWENEDGE_HAS_CUDA
                const bool cuda_fp8_idx = d.gpu && !any_host && !on_cpu && !cfg.tree_verification &&
                    ratio == 4 && s.index_dim == 128 && s.index_heads == 4 &&
                    s.head_dim == 256 && (s.heads == 8 * s.kv_heads || s.heads == 12 * s.kv_heads) &&
                    qsa_cuda_fp8_index_supported();
                l.pooled_index_keys = ggml_new_tensor_2d(a, cuda_fp8_idx ? GGML_TYPE_I8 : GGML_TYPE_F16, s.index_dim, max_groups);
#else
                l.pooled_index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, max_groups);
#endif
            } else {
                const int rows = kv_capacity(w, s, cap, d.gpu && !on_cpu);
#ifdef QWENEDGE_HAS_CUDA
                const QsaKvFormat layer_fmt = (ratio > 0 && d.gpu && !on_cpu) ? cfg.kv_format : QsaKvFormat::F16;
                const bool cuda_quant = layer_fmt != QsaKvFormat::F16;
                if (cuda_quant && (s.head_dim != 256 || (s.heads != 8 * s.kv_heads && s.heads != 12 * s.kv_heads)))
                    throw std::invalid_argument("Quantized QSA KV on CUDA requires head dimension 256 and GQA 8 or 12");
                l.kv_format = layer_fmt;
                const size_t k_row_b = size_t(s.kv_heads) * qsa_cuda_k_head_bytes(s.head_dim, layer_fmt);
                const size_t v_row_b = size_t(s.kv_heads) * qsa_cuda_v_head_bytes(s.head_dim, layer_fmt);
                if (use_mapped_qsa_kv && !on_cpu && ratio > 0) {
                    l.uses_mapped_kv = true;
                    l.mapped_k_bytes = k_row_b * size_t(rows);
                    l.mapped_v_bytes = v_row_b * size_t(rows);
                    l.mapped_kv_bytes = l.mapped_k_bytes;
                    if (!cfg.measure_only) {
                        qsa_cuda_alloc_mapped(&l.k_mapped_host, &l.k_mapped_dev, l.mapped_k_bytes);
                        qsa_cuda_alloc_mapped(&l.v_mapped_host, &l.v_mapped_dev, l.mapped_v_bytes);
                        std::memset(l.k_mapped_host, 0, l.mapped_k_bytes);
                        std::memset(l.v_mapped_host, 0, l.mapped_v_bytes);
                    } else {
                        l.k_mapped_dev = &l;
                        l.v_mapped_dev = &l;
                    }
                    if (mapped_gpu_hot_cells > 0) {
                        const int hot_cells = std::min(rows, mapped_gpu_hot_cells);
                        if (hot_cells >= 64) {
                            if (cuda_quant) {
                                l.k_gpu_hot = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_I8, int64_t(k_row_b), hot_cells);
                                l.v_gpu_hot = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_I8, int64_t(v_row_b), hot_cells);
                            } else {
                                l.k_gpu_hot = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F16,
                                                                 s.kv_heads * s.head_dim, hot_cells);
                                l.v_gpu_hot = ggml_dup_tensor(fast_arena.get(), l.k_gpu_hot);
                            }
                            l.gpu_hot_cells = hot_cells;
                        }
                    }
                } else if (cuda_quant) {
                    l.k = ggml_new_tensor_2d(a, GGML_TYPE_I8, int64_t(k_row_b), rows);
                    l.v = ggml_new_tensor_2d(a, GGML_TYPE_I8, int64_t(v_row_b), rows);
                } else {
                    l.k = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.kv_heads * s.head_dim, rows);
                    l.v = ggml_dup_tensor(a, l.k);
                }
#else
                const bool q8 = cfg.kv_format == QsaKvFormat::Q8 && ratio > 0;
                if (q8 && (!d.gpu || on_cpu || s.head_dim != 256 || s.heads != 8 * s.kv_heads))
                    throw std::invalid_argument("Q8 QSA KV requires GPU attention with head dimension 256 and GQA 8");
                {
                    l.k = ggml_new_tensor_2d(a, q8 ? GGML_TYPE_I8 : GGML_TYPE_F16,
                                           s.kv_heads * s.head_dim, rows);
                    l.v = ggml_dup_tensor(a, l.k);
                    if (q8)
                        l.qsa_scales = ggml_new_tensor_2d(a, GGML_TYPE_F32, 2 * s.kv_heads, rows);
                }
#endif
                if (!s.ratios.empty() && (cap > s.index_budget || cfg.growing) && ratio > 0) {
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
                    if (d.gpu && !any_host) {
                        const int ring_cap = std::max(2112, ((std::max(cfg.prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64);
                        const int64_t raw_groups = (int64_t(cap) + ratio - 1) / ratio;
                        const int64_t max_groups = (raw_groups + 63) & ~int64_t(63);
                        l.index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, ring_cap);
#ifdef QWENEDGE_HAS_CUDA
                        const bool cuda_fp8_idx = !on_cpu && !cfg.tree_verification &&
                            ratio == 4 && s.index_dim == 128 && s.index_heads == 4 &&
                            s.head_dim == 256 && (s.heads == 8 * s.kv_heads || s.heads == 12 * s.kv_heads) &&
                            qsa_cuda_fp8_index_supported();
                        l.pooled_index_keys = ggml_new_tensor_2d(a, cuda_fp8_idx ? GGML_TYPE_I8 : GGML_TYPE_F16, s.index_dim, max_groups);
#else
                        l.pooled_index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, max_groups);
#endif
                    } else
#endif
                    {
                        l.index_keys =
                            ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, ((int64_t(cap) + ratio - 1) / ratio) * ratio);
                    }
                }
            }
        }
        if (i == s.ple_layer) {
            token_history.resize(cap);
            auto *kernel = w.get("blk." + std::to_string(i) + ".ple_conv1d.weight");
            l.ple = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                       (kernel->ne[0] - 1) * s.ngram * s.hc * s.hidden, slots);
        }
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        if (cfg.tree_verification && l.pooled_index_keys && !is_draft)
            l.tree_index_keys = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.index_dim, slots);
#endif
    }
    int feature_rows = std::min(std::max(cfg.prefill_rows, slots), cap);
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    // DFlash2 consumes at most window - 1 prompt rows and all live verification rows.
    if (d.gpu && !is_draft && !any_host && w.architecture.graph == BlockGraph::HyperConnection)
        feature_rows = std::min(feature_rows, std::max(dflash2_window, slots));
#endif
    const bool separate_features =
        !cfg.measure_only && !cfg.tree_verification && d.gpu && !any_host &&
        !cfg.taps.empty() && feature_rows > std::max(slots, 16);
    if (separate_features) {
        feature_arena = arena((cfg.taps.size() + 4) * ggml_tensor_overhead());
        feature_taps.assign(cfg.taps.begin(), cfg.taps.end());
        feature_hidden = s.hidden;
        prefill_feature_rows = feature_rows;
        cur_feature_rows = feature_rows;
    }
    for (int i : cfg.taps) {
        if (i < 0 || i >= s.layers || layers[i].feature)
            throw std::runtime_error("Invalid DFlash target layer");
        layers[i].feature = ggml_new_tensor_2d(separate_features ? feature_arena.get() : fast_arena.get(),
                                               GGML_TYPE_F32, s.hidden, feature_rows);
    }
    if (cfg.capture_final)
        final_hidden =
            ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc,
                              std::min(std::max(cfg.prefill_rows, slots), cap));
    if (!is_draft && (cfg.capture_final || !cfg.taps.empty()) && w.mtp_vocab_tiles) {
        proposal_tiles = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_I32, w.mtp_vocab_tiles);
#ifdef QWENEDGE_HAS_METAL
        proposal_tile_ema = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_F32, 2048);
#endif
    }
#ifdef QWENEDGE_HAS_CUDA
    if (cfg.tree_verification && proposal_tiles)
        tree_tile_peaks = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                              w.output_weight()->ne[1] / w.mtp_tile_width, slots);
#endif
    if (cfg.capture_psi && is_draft && s.layers == 5) {
        psi_c_anchor = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_F16, s.hidden);
        for (int li = 0; li < 5; ++li)
            psi_z[li] = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden, 8);
    }
    if (s.first_layer) {
        pending = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc);
        chain = ggml_dup_tensor(fast_arena.get(), pending);
    }
    auto allocate = [&](Arena &a, ggml_backend_t backend, Buffer &b) {
        if (!ggml_get_first_tensor(a.get()))
            return;
        if (cfg.measure_only) {
            auto buft = ggml_backend_get_default_buffer_type(backend);
            if (backend == d.fast())
                planned_fast_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(a.get(), buft);
            b.reset(ggml_backend_buft_alloc_buffer(buft, 0));
            if (!b) throw std::bad_alloc();
            // External leaves need placement and a non-null identity for the GGML
            // measuring allocator. This full-context runner is never executed.
            for (auto *t = ggml_get_first_tensor(a.get()); t; t = ggml_get_next_tensor(a.get(), t)) {
                t->buffer = b.get();
                t->data = t;
            }
            return;
        }
        b.reset(ggml_backend_alloc_ctx_tensors(a.get(), backend));
        if (!b)
            throw std::runtime_error("Model state allocation failed");
        ggml_backend_buffer_clear(b.get(), 0);
    };
    allocate(fast_arena, d.fast(), fast_buffer);
    if (separate_features) allocate(feature_arena, d.fast(), feature_buffer);
    allocate(host_arena, d.cpu.get(), host_buffer);
}
Memory::~Memory() {
#ifdef QWENEDGE_HAS_CUDA
    for (auto &l : layers) {
        if (l.k_gpu_hot && l.k_gpu_hot->data) qsa_cuda_free_lru_for_hot(l.k_gpu_hot->data);
        if (l.k_mapped_host) qsa_cuda_free_pinned(l.k_mapped_host);
        if (l.v_mapped_host) qsa_cuda_free_pinned(l.v_mapped_host);
    }
#endif
}
void Memory::copy_to(Memory &dst, int live_positions) const {
    if (live_positions < 0 || live_positions > capacity || capacity > dst.capacity)
        throw std::runtime_error("Invalid live prefix during context growth");
    auto copy = [](Tensor *from, Tensor *to) {
        if (!from) return;
        if (!to || from->type != to->type || ggml_nbytes(to) < ggml_nbytes(from))
            throw std::runtime_error("Incompatible inference state during context growth");
        auto slice = *from;
        slice.view_src = nullptr;
        slice.view_offs = 0;
        slice.buffer = to->buffer;
        slice.data = to->data;
        ggml_backend_tensor_copy(from, &slice);
    };
    auto copy_prefix = [&](Tensor *from, Tensor *to) {
        if (!from || !live_positions) return;
        if (!to || from->ne[0] != to->ne[0] || from->ne[1] < live_positions || !ggml_is_matrix(from))
            throw std::runtime_error("Incompatible KV prefix during context growth");
        Tensor prefix = *from;
        prefix.ne[1] = live_positions;
        prefix.nb[3] = prefix.nb[2] = prefix.nb[1] * live_positions;
        copy(&prefix, to);
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &old = layers[i], &next = dst.layers[i];
#ifdef QWENEDGE_HAS_CUDA
        if (old.uses_mapped_kv || next.uses_mapped_kv) {
            if (live_positions > 0) {
                const size_t k_row_b = old.uses_mapped_kv
                    ? (old.mapped_k_bytes / size_t(std::max(capacity, 1)))
                    : size_t(old.k->nb[1]);
                const size_t v_row_b = old.uses_mapped_kv
                    ? (old.mapped_v_bytes / size_t(std::max(capacity, 1)))
                    : size_t(old.v->nb[1]);
                const size_t k_nbytes = k_row_b * size_t(live_positions);
                const size_t v_nbytes = v_row_b * size_t(live_positions);
                if (old.uses_mapped_kv && next.uses_mapped_kv) {
                    std::memcpy(next.k_mapped_host, old.k_mapped_host, k_nbytes);
                    std::memcpy(next.v_mapped_host, old.v_mapped_host, v_nbytes);
                } else if (old.uses_mapped_kv && next.k) {
                    ggml_backend_tensor_set(next.k, old.k_mapped_host, 0, k_nbytes);
                    ggml_backend_tensor_set(next.v, old.v_mapped_host, 0, v_nbytes);
                } else if (old.k && next.uses_mapped_kv) {
                    ggml_backend_tensor_get(old.k, next.k_mapped_host, 0, k_nbytes);
                    ggml_backend_tensor_get(old.v, next.v_mapped_host, 0, v_nbytes);
                }
                if (next.uses_mapped_kv && next.gpu_hot_cells > 0 && next.k_gpu_hot && next.v_gpu_hot) {
                    const int hot_n = next.gpu_hot_cells;
                    const int start = std::max(0, live_positions - hot_n);
                    const int total = live_positions - start;
                    const int first_slot = start % hot_n;
                    const int cnt1 = std::min(total, hot_n - first_slot);
                    const auto *kh = static_cast<const uint8_t *>(next.k_mapped_host);
                    const auto *vh = static_cast<const uint8_t *>(next.v_mapped_host);
                    ggml_backend_tensor_set(next.k_gpu_hot, kh + size_t(start) * k_row_b,
                                            size_t(first_slot) * k_row_b, size_t(cnt1) * k_row_b);
                    ggml_backend_tensor_set(next.v_gpu_hot, vh + size_t(start) * v_row_b,
                                            size_t(first_slot) * v_row_b, size_t(cnt1) * v_row_b);
                    const int cnt2 = total - cnt1;
                    if (cnt2 > 0) {
                        ggml_backend_tensor_set(next.k_gpu_hot, kh + size_t(start + cnt1) * k_row_b,
                                                0, size_t(cnt2) * k_row_b);
                        ggml_backend_tensor_set(next.v_gpu_hot, vh + size_t(start + cnt1) * v_row_b,
                                                0, size_t(cnt2) * v_row_b);
                    }
                }
            }
        } else
#endif
        {
            copy_prefix(old.k, next.k);
            copy_prefix(old.v, next.v);
        }
        copy_prefix(old.qsa_scales, next.qsa_scales);
        copy(old.conv, next.conv);
        copy(old.ple, next.ple);
        if (old.pooled_index_keys) {
            copy(old.index_keys, next.index_keys);
            const int live_groups = live_positions / 4;
            if (live_groups > 0) {
                Tensor prefix = *old.pooled_index_keys;
                prefix.ne[1] = live_groups;
                prefix.nb[3] = prefix.nb[2] = prefix.nb[1] * live_groups;
                copy(&prefix, next.pooled_index_keys);
            }
        } else {
            copy_prefix(old.index_keys, next.index_keys);
        }
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        if (old.updates) copy(old.updates, next.updates);
        else
#endif
            copy(old.recurrent, next.recurrent);
    }
    copy(final_hidden, dst.final_hidden);
    copy(pending, dst.pending);
    copy(chain, dst.chain);
    copy(proposal_tiles, dst.proposal_tiles);
    if (!token_history.empty())
        std::copy_n(token_history.begin(), live_positions, dst.token_history.begin());
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    copy(update_control, dst.update_control);
    dst.update_rows = update_rows;
    dst.read_half = read_half;
#endif
}
bool Memory::resize_features(Devices &d, int new_rows) {
    if (feature_taps.empty() || !d.gpu || new_rows <= 0 || new_rows == cur_feature_rows)
        return false;
    ggml_backend_synchronize(d.fast());
    for (int i : feature_taps) layers[i].feature = nullptr;
    feature_buffer.reset();
    feature_arena.reset();
    feature_arena = arena((feature_taps.size() + 4) * ggml_tensor_overhead());
    for (int i : feature_taps)
        layers[i].feature = ggml_new_tensor_2d(feature_arena.get(), GGML_TYPE_F32, feature_hidden, new_rows);
    feature_buffer.reset(ggml_backend_alloc_ctx_tensors(feature_arena.get(), d.fast()));
    if (!feature_buffer)
        throw std::runtime_error("Model feature buffer resize failed");
    ggml_backend_buffer_clear(feature_buffer.get(), 0);
    cur_feature_rows = new_rows;
    return true;
}
void Memory::reset() {
    if (fast_buffer)
        ggml_backend_buffer_clear(fast_buffer.get(), 0);
    if (feature_buffer)
        ggml_backend_buffer_clear(feature_buffer.get(), 0);
    if (host_buffer)
        ggml_backend_buffer_clear(host_buffer.get(), 0);
#ifdef QWENEDGE_HAS_CUDA
    for (auto &l : layers) {
        if (l.k_mapped_host && l.mapped_kv_bytes) std::memset(l.k_mapped_host, 0, l.mapped_kv_bytes);
        if (l.v_mapped_host && l.mapped_kv_bytes) std::memset(l.v_mapped_host, 0, l.mapped_kv_bytes);
    }
#endif
    std::fill(token_history.begin(), token_history.end(), 0);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    update_rows = 0;
    read_half = 0;
#endif
}

} // namespace qwenedge::native
