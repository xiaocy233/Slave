#include "graph.hpp"
#include <array>
#include "dflash_ops.hpp"
#include "dflash_policy.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#include "execution_limits.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/moe/gpu_moe.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/gdn_conv.hpp"
#include "backend/cuda/gdn_prefill.hpp"
#include "backend/cuda/moe/router.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "ggml-cuda.h"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>

#include "measure_backend.hpp"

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
        const bool qsa = !s.ratios.empty() && s.ratios[layer] > 0;
        bool cpu = !gpu || force_host || (cb.host_kv && cb.host_kv(cb.user, layer, draft));
        if (ssd && (qsa || w.architecture.graph == BlockGraph::Hybrid)) {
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
        if (tree || type == QsaKvFormat::Q8)
            throw std::invalid_argument("Insufficient --kv-gpu-mb for GPU-only tree or Q8 KV");
        host[i] = 1;
        host_bytes += row * kv_capacity(w, s, context, false);
        ++host_layers;
        if (host_mb >= 0 && host_bytes > (size_t(host_mb) << 20))
            throw std::invalid_argument("Insufficient --kv-gpu-mb / --kv-host-mb for whole KV layers at this --ctx");
    }
    return host;
}

Memory::Memory(Devices &d, const Weights &w, const Shape &s, int cap, int width, bool host_kv,
               std::span<const int> taps, bool capture_final, const qwenedge_callbacks &cb, bool is_draft,
               int prefill_rows, bool growing, std::shared_ptr<QsaSsdStore> ssd, bool measure_only,
               bool tree_verification, QsaKvFormat kv_format, std::span<const uint8_t> host_layers)
    : fast_arena(arena((9 * size_t(s.layers) + 8) * ggml_tensor_overhead())),
      host_arena(arena((3 * size_t(s.layers) + 8) * ggml_tensor_overhead())), kv_ssd(std::move(ssd)),
      layers(s.layers), capacity(cap), slots(width + 1), tree_tape(tree_verification) {
    const bool any_host = host_kv || cb.host_kv || std::find(host_layers.begin(), host_layers.end(), 1) != host_layers.end();
    for (int i = 0; i < s.layers; ++i) {
        auto &l = layers[i];
        if (s.recurrent[i]) {
            auto *kernel = w.get("blk." + std::to_string(i) + ".ssm_conv1d.weight");
            int conv_slots=slots;
#ifdef QWENEDGE_HAS_METAL
            if (tree_verification && d.gpu && !is_draft && s.hc > 1 && s.state_dim == 128)
                ++conv_slots;
#endif
            // Tree fusion reads committed history at slot zero while all
            // speculative snapshots are written to disjoint slots 1..8.
            l.conv = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                        (kernel->ne[0] - 1) * kernel->ne[1], conv_slots);
            const int64_t state_size = int64_t(s.state_dim) * s.state_dim * s.v_groups;
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#ifdef QWENEDGE_HAS_CUDA
            const bool compact = s.hc == 4 && w.canonical_q6 &&
                kernel->ne[0] == 4 && kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
                s.k_groups > 0 && s.v_groups % s.k_groups == 0;
#else
            const bool compact = (w.resident_backbone || s.hc > 1) && (!s.experts || s.hc > 1) && (tree_verification || width > 1);
#endif
            if (compact && d.gpu && (capture_final || (s.hc > 1 && !taps.empty())) && width > 0 && width < 16 &&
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
                ? host_kv || (cb.host_kv && cb.host_kv(cb.user, i + s.first_layer, is_draft))
                : host_layers[i] != 0);
            auto *a = on_cpu ? host_arena.get() : fast_arena.get();
            const int global_layer = i + s.first_layer;
            const int ratio = !s.ratios.empty() ? s.ratios[global_layer] : 0;
            if (kv_ssd && w.architecture.graph == BlockGraph::Hybrid) {
                kv_ssd->init_layer(global_layer, s.head_dim, s.kv_heads, 0);
            } else if (kv_ssd && ratio > 0) {
                kv_ssd->init_layer(global_layer, s.head_dim, s.kv_heads, s.index_budget);
                const int ring_cap = ((std::max(prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64;
                const int max_groups = (cap + ratio - 1) / ratio;
                l.index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, ring_cap);
                l.pooled_index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, max_groups);
            } else {
                const int rows = kv_capacity(w, s, cap, d.gpu && !on_cpu);
                const bool q8 = kv_format == QsaKvFormat::Q8 && ratio > 0;
                if (q8 && (!d.gpu || on_cpu || s.head_dim != 256 || s.heads != 8 * s.kv_heads))
                    throw std::invalid_argument("Q8 QSA KV requires GPU attention with head dimension 256 and GQA 8");
                l.k = ggml_new_tensor_2d(a, q8 ? GGML_TYPE_I8 : GGML_TYPE_F16,
                                       s.kv_heads * s.head_dim, rows);
                l.v = ggml_dup_tensor(a, l.k);
                if (q8)
                    l.qsa_scales = ggml_new_tensor_2d(a, GGML_TYPE_F32, 2 * s.kv_heads, rows);
                if (!s.ratios.empty() && (cap > s.index_budget || growing) && ratio > 0) {
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
                    if (d.gpu && !any_host) {
                        const int ring_cap = std::max(2112, ((std::max(prefill_rows, std::max(slots, 16)) + 32 + 63) / 64) * 64);
                        const int max_groups = (cap + ratio - 1) / ratio;
                        l.index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, ring_cap);
                        l.pooled_index_keys = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, max_groups);
                    } else
#endif
                    {
                        l.index_keys =
                            ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, (cap + ratio - 1) / ratio * ratio);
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
        if (tree_verification && l.pooled_index_keys && !is_draft)
            l.tree_index_keys = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.index_dim, slots);
#endif
    }
    int feature_rows = std::min(std::max(prefill_rows, slots), cap);
#ifdef QWENEDGE_HAS_METAL
    // DFlash2 consumes at most window - 1 prompt rows and all live verification rows.
    if (d.gpu && !is_draft && !any_host && w.architecture.graph == BlockGraph::HyperConnection)
        feature_rows = std::min(feature_rows, std::max(dflash2_window, slots));
#endif
    for (int i : taps) {
        if (i < 0 || i >= s.layers || layers[i].feature)
            throw std::runtime_error("Invalid DFlash target layer");
        layers[i].feature = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden, feature_rows);
    }
    if (capture_final)
        final_hidden =
            ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc,
                              std::min(std::max(prefill_rows, slots), cap));
    if (!is_draft && (capture_final || !taps.empty()) && w.mtp_vocab_tiles)
        proposal_tiles = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_I32, w.mtp_vocab_tiles);
#ifdef QWENEDGE_HAS_CUDA
    if (tree_verification && proposal_tiles)
        tree_tile_peaks = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                              w.output_weight()->ne[1] / w.mtp_tile_width, slots);
#endif
    if (s.first_layer) {
        pending = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc);
        chain = ggml_dup_tensor(fast_arena.get(), pending);
    }
    auto allocate = [&](Arena &a, ggml_backend_t backend, Buffer &b) {
        if (!ggml_get_first_tensor(a.get()))
            return;
        if (measure_only) {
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
    allocate(host_arena, d.cpu.get(), host_buffer);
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
        copy_prefix(old.k, next.k);
        copy_prefix(old.v, next.v);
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
void Memory::reset() {
    if (fast_buffer)
        ggml_backend_buffer_clear(fast_buffer.get(), 0);
    if (host_buffer)
        ggml_backend_buffer_clear(host_buffer.get(), 0);
    std::fill(token_history.begin(), token_history.end(), 0);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    update_rows = 0;
    read_half = 0;
#endif
}
static int graph_capacity(const Shape &shape, const DraftContext *draft, Pass pass, int rows,
                          const Memory &memory, bool gpu) {
    const int draft_steps = draft && draft->shape.first_layer ? rows - 1 : 1;
    const int64_t layers = int64_t(shape.layers) * (pass == Pass::MtpChain ? rows : 1) +
                           (draft ? int64_t(draft->shape.layers) * draft_steps : 0);
    const int prefill_tiles = pass == Pass::Prefill && rows > 16 ? 36 * ((rows + 15) / 16) : 0;
    const int per_layer = (shape.hc > 1 ? 240 : 160) + (pass == Pass::Verify ? 8 * rows : 0) + prefill_tiles;
    int64_t nodes = 512 + layers * per_layer;
#ifdef QWENEDGE_HAS_METAL
    if (memory.metal_batch && pass == Pass::Prefill) {
        const int batch = memory.metal_batch.chunk_rows;
        const int step = rows > 8192 ? batch : std::min(batch, 2048);
        const int chunks = (rows + step - 1) / step;
        const int attention = int(std::count(shape.recurrent.begin(), shape.recurrent.end(), false));
        const int tiles = (std::min(rows, step) + 31) / 32;
        nodes = 512 + chunks * (layers * 256 + int64_t(attention) * 36 * tiles);
    } else if (gpu && !memory.host_buffer && !memory.kv_ssd && shape.hc > 1 && prefill_tiles) {
        // Resident Qwen attention builds ranking tiles of at least 32 rows.
        // Recurrent layers use one fused scan and do not build those tiles.
        // The old bound charged every layer for 16-row SSD attention tiles.
        const int attention = int(std::count(shape.recurrent.begin(), shape.recurrent.end(), false));
        nodes = 512 + layers * (per_layer - prefill_tiles) +
                int64_t(attention) * 36 * ((rows + 31) / 32);
    }
#else
    (void)memory;
    (void)gpu;
#endif
    if (nodes > std::numeric_limits<int>::max())
        throw std::runtime_error("Model graph exceeds the backend node limit");
    return std::max(1024, int(nodes));
}
Plan::Plan(Devices &d, const Weights &m, const Weights &t, const Shape &shape, Memory &state,
           const Memory *src, Experts *ex, Pass p, int rows, int win, const DraftContext *draft,
           size_t *measure_bytes, Schedule reused_sched, bool capture, PrefillShape layout)
    : devices(d), model(m), target(t), s(shape), mem(state), source(src), split(ex), pass(p), prefill_shape(layout), capture_decode(capture), n(rows),
      window(win), max_nodes(graph_capacity(s, draft, p, rows, state, bool(d.gpu))),
      arena_(arena(ggml_graph_overhead_custom(max_nodes, false) + max_nodes * ggml_tensor_overhead())),
      c(arena_.get()), graph(ggml_new_graph_custom(c, max_nodes, false)),
      owned_schedule(reused_sched ? (ggml_backend_sched_reset(reused_sched.get()), std::move(reused_sched))
                                  : Schedule(ggml_backend_sched_new(d.order.data(), nullptr, int(d.order.size()),
                                                                    max_nodes, false, false))),
      sched(owned_schedule.get()) {

    if (p == Pass::ProposeTree || p == Pass::ProposeTreeSubset) {
        tree_proposal = true;
        dflash_subset = p == Pass::ProposeTreeSubset;
        pass = p = Pass::Propose;
    }
    if (p == Pass::VerifyTree) {
        tree_verification = true;
        pass = p = Pass::Verify;
        bool unsupported_store = bool(mem.kv_ssd);
#ifdef QWENEDGE_HAS_METAL
        if (mem.kv_ssd && mem.kv_ssd->metal() && m.architecture.graph == BlockGraph::HyperConnection)
            unsupported_store = false;
#endif
        if (!devices.gpu || mem.host_buffer || unsupported_store || n > 8)
            throw std::invalid_argument("Tree verification requires GPU KV or Metal QSA SSD KV and at most eight rows");
#ifdef QWENEDGE_HAS_CUDA
        if (!mem.update_control || std::any_of(mem.layers.begin(), mem.layers.end(),
                [](const auto &layer) { return layer.recurrent && !layer.updates; }))
            throw std::runtime_error("CUDA tree requires compact Qwen4 GDN state on every recurrent layer");
#else
        tree_rows = input(GGML_TYPE_I32, 2 * n);
        physical_positions = input(GGML_TYPE_I32, n);
#endif
    }
    if (p == Pass::ProposeSubset) {
        if (!m.architecture.dflash2()) throw std::invalid_argument("Subset proposals require DFlash2");
        dflash_subset = true;
        pass = p = Pass::Propose;
    }
    if (!sched)
        throw std::bad_alloc();
    bool metal_control = false;
#ifdef QWENEDGE_HAS_CUDA
    // CUDA tree proposals return a single packed lattice. Positions and
    // token IDs can use the verifier's single asynchronous round transfer.
    const bool cuda_control = devices.gpu && !state.host_buffer && !state.kv_ssd &&
                              (p == Pass::Verify || (tree_proposal && m.architecture.dflash2()));
#else
    constexpr bool cuda_control = false;
#endif
#ifdef QWENEDGE_HAS_METAL
    metal_control = devices.gpu && !state.host_buffer &&
                    (p == Pass::Verify || p == Pass::MtpFirst || p == Pass::MtpNext);
#endif
    if ((draft && p != Pass::CommitTree) || pass == Pass::MtpChain || metal_control || cuda_control) {
        bool pack_records = false;
#ifdef QWENEDGE_HAS_CUDA
        pack_records = devices.gpu && state.update_control && shape.hc > 1 &&
                       (p == Pass::Verify || p == Pass::VerifyKnown);
#endif
        const int base = 2 * n + 1 + (pack_records ? 3 : 0);
        control = input(GGML_TYPE_I32, base + (cuda_control && tree_verification ? 3 * n : 0));
        if (cuda_control && tree_verification) {
            tree_rows = ggml_view_1d(c, control, 2 * n, base * sizeof(int));
            physical_positions = ggml_view_1d(c, control, n, (base + 2 * n) * sizeof(int));
        }
        ggml_backend_sched_set_tensor_backend(sched, control, devices.fast());
        positions = ggml_view_1d(c, control, n, 0);
        ids = ggml_view_1d(c, control, n, n * sizeof(int));
        if (pack_records) record_control = ggml_view_1d(c, control, 3, (2 * n + 1) * sizeof(int));
    } else {
#ifdef QWENEDGE_HAS_CUDA
        if (p == Pass::CommitTree) {
            tree_commit_control = input(GGML_TYPE_I32, 4 + 2 * n);
            ggml_backend_sched_set_tensor_backend(sched, tree_commit_control, devices.fast());
            positions = ggml_view_1d(c, tree_commit_control, n, (4 + n) * sizeof(int));
        } else
#endif
            positions = input(GGML_TYPE_I32, n);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        if (devices.gpu && !state.host_buffer && (!state.kv_ssd
#ifdef QWENEDGE_HAS_METAL
                || state.kv_ssd->metal()
#endif
        ))
            ggml_backend_sched_set_tensor_backend(sched, positions, devices.fast());
#endif
    }
    if (p == Pass::CommitTree) {
        // This graph only compacts KV/state/features; it contains no expert
        // requests. Do not start or join the expert service for a commit.
        split=nullptr;
        commit_tree();
#ifdef QWENEDGE_HAS_CUDA
        if (draft) {
            // Commit writes the accepted feature prefix in path order. Append
            // the KV injection to this graph, sharing the logical positions.
            Plan injection(*this, *draft);
            injection.pass = Pass::Inject;
            injection.inject(true);
        }
#endif
    } else if (p == Pass::MtpPropose && draft && draft->shape.first_layer) {
        draft_ids = mtp_tokens(*draft, n - 1);
        picks = draft_ids;
        ggml_set_output(picks);
        expand(picks);
    } else if (p == Pass::VerifyKnown && draft && draft->shape.first_layer) {
        pass = Pass::Verify;
        if (model.architecture.graph == BlockGraph::HyperConnection) qwen4();
        else build();
        Plan seed(*this, *draft);
        seed.pass = Pass::MtpSeed;
        seed.mtp();
    } else if (draft && draft->shape.first_layer) {
        mtp_verify(*draft);
    } else if (draft) {
        Plan proposal(*this, *draft);
        proposal.pass = Pass::ProposeScored;
        if (draft->model.architecture.dflash2()) proposal.dflash2();
        else proposal.build();
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        if (proposal.confidence) {
            active_rows = round_live(c, proposal.confidence, draft->model.architecture.dflash2() ? 0.f : 0.15f);
            ggml_backend_sched_set_tensor_backend(sched, active_rows, devices.fast());
        }
#endif
        draft_ids = proposal.picks;
        auto *anchor = ggml_view_1d(c, ids, 1, 0);
        ids = ggml_concat(c, anchor, draft_ids, 0);
        captured_features.resize(s.layers);
        if (model.architecture.graph == BlockGraph::HyperConnection) qwen4();
        else build();
        {
            Plan injection(*this, *draft);
            injection.pass = Pass::Inject;
            injection.direct_features = &captured_features;
            injection.inject();
        }
        picks = ggml_concat(c, draft_ids, picks, 0);
        if (active_rows) picks = ggml_concat(c, picks, active_rows, 0);
        ggml_set_output(picks);
        expand(picks);
    } else if (pass == Pass::MtpChain) {
        picks = mtp_tokens({model, s, mem}, n);
        ggml_set_output(picks);
        expand(picks);
    } else if (pass == Pass::Inject)
        inject();
    else if (s.first_layer)
        mtp();
    else if (model.architecture.dflash2())
        dflash2();
    else if (model.architecture.graph == BlockGraph::HyperConnection)
        qwen4();
    else
        build();
#ifdef QWENEDGE_HAS_CUDA
    if (picks && mem.sample_target && mem.sampler) {
        picks = cuda_sample_target(c, picks, sampling_input(), *mem.sampler);
        ggml_backend_sched_set_tensor_backend(sched, picks, devices.fast());
        ggml_set_output(picks);
        expand(picks);
    }
    const bool record_decode = capture_decode &&
        (pass == Pass::Verify || p == Pass::CommitTree || (p == Pass::Inject && rows <= 8));
    // A short final tree and the last anchor typically run only once.
    // Execute their first verification directly. If a shape repeats, the
    // normal stable-UID path captures it on its second use.
    const bool tree_tail = state.tree_tape && pass == Pass::Verify && rows < state.slots;
    const bool repeated = !tree_tail &&
        (record_decode || p == Pass::MtpPropose || (pass == Pass::Verify && rows > 1) ||
         ((p == Pass::Propose || p == Pass::ProposeScored) && src && rows == src->slots));
    const bool decoded = record_decode || p == Pass::MtpPropose || pass == Pass::Verify || p == Pass::Propose || p == Pass::ProposeScored;
    if (decoded && (p == Pass::CommitTree || (target.gpu_moe && !split) || split || model.architecture.dflash2()) &&
        devices.gpu && !mem.host_buffer && (!draft || !draft->memory.host_buffer))
        ggml_set_name(ggml_graph_node(graph, -1), repeated ? "qwenedge.capture.decode" : "qwenedge.uid.decode");
#endif
    if (prefill_scratch)
        ggml_backend_sched_set_tensor_backend(sched, prefill_scratch, devices.fast());
#ifdef QWENEDGE_HAS_METAL
    const bool metal_prefill = pass == Pass::Prefill && mem.metal_batch;
    if (metal_prefill && chunk_count > 1) metal_pack_ssd_gdn_inputs(graph);
    for(int j=0;j<ggml_graph_n_nodes(graph);++j){auto*t=ggml_graph_node(graph,j);
        if(qwenedge_metal_handles(t) && t->op_params[6]==SM_DENSE_PROJECT_PLANES && t->src[3])
            ggml_backend_sched_set_tensor_backend(sched,t->src[3],devices.fast());
        if (metal_prefill && qwenedge_metal_handles(t) &&
            (t->op_params[6] == SM_MOE_GU_PREFILL || t->op_params[6] == SM_MOE_DN_PREFILL) &&
            t->op_params[7] >= 2048 && t->op_params[8] == 8 && t->op_params[9] == 2048)
            t->op_params[12] = 1;
    }
#endif

    if (measure_bytes) {
        std::vector<size_t> sizes(devices.order.size());
        qwenedge_measure_placed_graph(sched, graph, sizes.data());
        *measure_bytes = sizes.front();
#ifdef QWENEDGE_HAS_METAL
        // CPU scheduler buffers also compete for physical memory on the unified device.
        for (size_t i = 1; i < sizes.size(); ++i) *measure_bytes += sizes[i];
        *measure_bytes += ple_values.size() * sizeof(ple_values.front());
        if (embedding_rows) *measure_bytes += ggml_nbytes(embedding_rows);
        if (!control && ((mask && (mask->flags & GGML_TENSOR_FLAG_INPUT)) ||
                         (swa_mask && (swa_mask->flags & GGML_TENSOR_FLAG_INPUT))))
            *measure_bytes += size_t(window) * n * sizeof(ggml_fp16_t);
#endif
        return;
    }
#ifdef QWENEDGE_HAS_CUDA
    // Only real, lazily requested plans calibrate; sizing probes returned above.
    // Preparation is outside capture and touches no model/KV/route state.
    if (devices.gpu) {
        prepare_indexed_vocabulary(graph);
        if (split) split->prepare_kernels(graph);
    }
#endif
    if (!ggml_backend_sched_alloc_graph(sched, graph))
        throw std::runtime_error("Cannot allocate inference graph");
    if (split && ggml_backend_sched_get_n_splits(sched) == 1)
        split->link_prefetches(graph);
#ifdef QWENEDGE_HAS_CUDA
    if ((!mem.sample_target || mem.sampler) && (draft_ids || p == Pass::VerifyKnown || cuda_control) && control &&
        ggml_backend_sched_get_n_splits(sched) == 1 &&
        ggml_backend_sched_get_tensor_backend(sched, picks) == devices.fast()) {
        const size_t bytes = ggml_nbytes(control) + ggml_nbytes(picks);
        transfer_buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), bytes));
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !tree_verification && !mem.host_buffer && !split && !mem.kv_ssd &&
        p == Pass::Verify && ggml_backend_sched_get_n_splits(sched) == 1 &&
        ggml_backend_sched_get_tensor_backend(sched, picks) == devices.fast())
        indirect = {sm_plan_create(), sm_plan_free};
#endif
    position_values.resize(control ? ggml_nelements(control) : n);
    // A fully sparse or GPU-masked plan has its mask generated inside the graph.
    const auto host_mask = [](const Tensor *t) {
        return t && t->buffer && (t->flags & GGML_TENSOR_FLAG_INPUT);
    };
    if (!control && (host_mask(mask) || host_mask(swa_mask)))
        mask_values.resize(size_t(window) * n);
}
Plan::~Plan() = default;
#ifdef QWENEDGE_HAS_CUDA
Tensor *Plan::sampling_input() {
    GGML_ASSERT(mem.sampler && !sampling_control);
    sampling_control = input(GGML_TYPE_I32, sizeof(SampleInput) / sizeof(int));
    ggml_backend_sched_set_tensor_backend(sched, sampling_control, devices.fast());
    return sampling_control;
}
void Plan::select_proposal_tiles(Tensor *scores, int groups_per_tile) {
    if (mem.proposal_tiles && (pass == Pass::Verify || pass == Pass::Prefill)) {
        auto *peaks = groups_per_tile ? vocabulary_partial_peaks(c, scores, groups_per_tile, tree_verification)
                                      : vocabulary_peaks(c, scores, target.mtp_tile_width, tree_verification);
        ggml_backend_sched_set_tensor_backend(sched, peaks, devices.fast());
        if (tree_verification) {
            // Only the accepted path may steer the next draft vocabulary.
            auto *dst = mem.tree_tile_peaks;
            GGML_ASSERT(dst && peaks->ne[0] == dst->ne[0] && peaks->ne[1] == n);
            expand(ggml_cpy(c, peaks, ggml_view_2d(c, dst, dst->ne[0], n, dst->nb[1], 0)));
            return;
        }
        auto *selected = ggml_argsort_top_k(c, peaks, mem.proposal_tiles->ne[0]);
        expand(ggml_cpy(c, selected, mem.proposal_tiles));
    }
}
#endif
Plan::Plan(Plan &owner, const DraftContext &draft)
    : devices(owner.devices), model(draft.model), target(owner.target), s(draft.shape),
      mem(draft.memory), source(owner.source ? owner.source : &owner.mem), split(nullptr), pass(Pass::Propose), capture_decode(owner.capture_decode),
      n(owner.n), window(owner.window), max_nodes(owner.max_nodes), c(owner.c), graph(owner.graph),
      sched(owner.sched), control(owner.control), ids(owner.ids), positions(owner.positions) {}

Tensor *Plan::mtp_tokens(const DraftContext &draft, int steps) {
    // The draft head's KV appends are speculative. MtpSeed overwrites the
    // accepted positions with target conditioning before the following round.
    Tensor *token = ggml_view_1d(c, ids, 1, 0);
    Tensor *hidden = draft.memory.pending;
    Tensor *tokens = nullptr;
    for (int step = 0; step < steps; ++step) {
        Plan proposal(*this, draft);
        proposal.pass = step ? Pass::MtpNext : Pass::MtpFirst;
        proposal.n = 1;
        proposal.ids = token;
        proposal.positions = ggml_view_1d(c, positions, 1, size_t(step) * sizeof(int));
        hidden = proposal.mtp(hidden);
        token = proposal.picks;
        tokens = step ? ggml_concat(c, tokens, token, 0) : token;
    }
    return tokens;
}
void Plan::mtp_verify(const DraftContext &draft) {
    draft_ids = mtp_tokens(draft, n - 1);
    ids = ggml_concat(c, ggml_view_1d(c, ids, 1, 0), draft_ids, 0);
    if (model.architecture.graph == BlockGraph::HyperConnection) qwen4();
    else build();
#ifdef QWENEDGE_HAS_CUDA
    if (split) {
        // Each speculative KV row is causal. A later round overwrites its
        // rejected suffix, while the host selects the accepted conditioning row.
        Plan seed(*this, draft);
        seed.pass = Pass::MtpSeed;
        seed.mtp();
    }
#endif
    picks = ggml_concat(c, draft_ids, picks, 0);
    ggml_set_output(picks);
    expand(picks);
}

Tensor *Plan::make_mask(int sliding) {
#ifdef QWENEDGE_HAS_METAL
    if (tree_verification) {
        auto *node = metal_tree_mask(c, positions, tree_rows, window, sliding);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return node;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (tree_verification) {
        auto *node = cuda_tree_mask(c, positions, tree_rows, window, sliding, nullptr);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return node;
    }
    if (control || (devices.gpu && !mem.host_buffer && !mem.kv_ssd)) {
        auto *node = round_mask(c, positions, window, sliding, pass == Pass::Propose || pass == Pass::ProposeScored);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return node;
    }
#elif defined(QWENEDGE_HAS_METAL)
    if (control) {
        auto *node = round_mask(c, positions, window, sliding, pass == Pass::Propose || pass == Pass::ProposeScored);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return node;
    }
#endif
    return input(GGML_TYPE_F16, window, n);
}
Tensor *Plan::input(ggml_type type, int width, int rows) {
    auto *t = ggml_new_tensor_2d(c, type, width, rows);
    ggml_set_input(t);
    return t;
}
void Plan::expand(Tensor *t) { ggml_build_forward_expand(graph, t); }
Tensor *Plan::weight(int i, const char *name) const {
    return model.get(model.layer_name(i + s.first_layer, name));
}
Tensor *Plan::token_rows(Tensor *w) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && w==target.host_token_embedding) {
        if (embedding_rows || !ggml_is_contiguous(w))
            throw std::runtime_error("Unsupported host embedding graph");
        embedding_source=w;
        embedding_rows=input(w->type,int(w->ne[0]),n);
        embedding_indices=input(GGML_TYPE_I32,n);
        if (pass != Pass::Prefill || !mem.metal_batch)
            embedding_values.resize(size_t(n)*w->nb[1]);
        ggml_backend_sched_set_tensor_backend(sched,embedding_rows,devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,embedding_indices,devices.fast());
        return ggml_get_rows(c,embedding_rows,embedding_indices);
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (target.mapped_embedding) {
        if (auto *rows = mapped_embedding_rows(c, *target.mapped_embedding, w, ids)) {
            ggml_backend_sched_set_tensor_backend(sched, rows, devices.fast());
            return rows;
        }
    }
#endif
    return ggml_get_rows(c, w, ids);
}
Tensor *Plan::mm(Tensor *w, Tensor *x) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !target.dense_plane_weights.empty()) {
        auto *base=w;size_t offset=0;
        while(base->view_src){offset+=base->view_offs;base=base->view_src;}
        if(auto it=target.dense_plane_weights.find(base);it!=target.dense_plane_weights.end()) {
            if(offset%base->nb[1])throw std::runtime_error("Non-row-aligned plane projection view");
            auto *out=metal_dense_project_planes(c,it->second,x,base->type,int(base->ne[1]),
                int(offset/base->nb[1]),int(w->ne[1]),prefill_scratch);
            if(!out)throw std::runtime_error("Unsupported plane projection input");
            if (chunk_count > 1) reuse_layer_planes(out);
            if(out->op_params[6]==SM_DENSE_PROJECT_PLANES)
                ggml_backend_sched_set_tensor_backend(sched,out->src[1],devices.fast());
            ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
            return out;
        }
    }
    if (devices.gpu && model.architecture.dflash2() &&
        (pass == Pass::Propose || pass == Pass::ProposeScored || pass == Pass::Inject)) {
        if (auto it=model.dflash_affine_weights.find(w); it!=model.dflash_affine_weights.end()) {
            if (auto *out=metal_dflash_project_affine(c,it->second,x,w->ne[1])) {
                ggml_backend_sched_set_tensor_backend(sched,out->src[1],devices.fast());
                ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
                return out;
            }
        }
        if (auto *out = metal_dflash_project(c, w, x)) {
            ggml_backend_sched_set_tensor_backend(sched, out->src[1], devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
    if(devices.gpu && pass==Pass::Verify &&
       w->buffer && !ggml_backend_buffer_is_host(w->buffer)) {
        const std::string_view name(w->name);
        // Use the BF16 router for projections wide enough to amortize its setup cost.
        const bool index=name.ends_with(".indexer.q_proj.weight") && x->ne[1]>=3;
        const bool ple=(name.ends_with(".ple_key.weight") || name.ends_with(".ple_value.weight")) && x->ne[1]==8;
        if(index || ple) if(auto*out=metal_router_bf16_f32(c,w,x)) {
            ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());return out;
        }
    }
    if (auto it = model.router_words.find(w); it != model.router_words.end()) {
        w = it->second;
        if(devices.gpu && pass==Pass::Verify && x->ne[1]>=3)
            if(auto *out=metal_router_bf16_f32(c,w,x)) {
                ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
                return out;
            }
    }
    if (devices.gpu && (pass == Pass::Prefill || pass == Pass::WarmPrefill ||
                        (pass == Pass::Inject && model.architecture.dflash2()))) {
        if (auto *out = metal_dense_gemm(c, w, x, prefill_scratch)) {
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (w->type == GGML_TYPE_I8 && model.architecture.dflash2()) {
        if (!devices.gpu || !w->buffer || ggml_backend_buffer_is_host(w->buffer) ||
            !ggml_is_contiguous(w) || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
            x->type != GGML_TYPE_F32 || x->ne[0] % 64 || w->ne[0] != x->ne[0] / 64 * 36 ||
            model.number("dflash2.converter_revision", 0) != 2)
            throw std::runtime_error("Invalid CUDA AF4G64 draft projection or placement");
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c, x);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        }
        auto *out = dense_af4_rows(c, w, packed);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (auto it = model.router_words.find(w); it != model.router_words.end()) {
        // The following layer's router is used once to predict prefetch
        // and again with its own activations. Keep the expanded weights
        // through both reads, preserving the original GEMM reduction.
        const bool reuse = split && pass == Pass::Verify && n > 4 && n <= 8;
        if (reuse && pending_router_words == it->second) {
            auto *out = ggml_mul_mat(c, pending_router_weights, x);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            pending_router_words = pending_router_weights = nullptr;
            return out;
        }
        auto *out = router_word_product(c, it->second, x);
        if (reuse && out->op == GGML_OP_MUL_MAT) {
            pending_router_words = it->second;
            pending_router_weights = out->src[0];
        }
        if (out->op == GGML_OP_MUL_MAT)
            ggml_backend_sched_set_tensor_backend(sched, out->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (split && pass == Pass::Verify && split->four_row_router() && w->type == GGML_TYPE_F32 &&
        w->ne[0] == 2048 && (w->ne[1] == 64 || w->ne[1] == 256 || w->ne[1] == 257) &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
        ggml_is_matrix(x) && x->type == GGML_TYPE_F32 && x->ne[1] == 4 && x->nb[0] == sizeof(float) &&
        x->nb[1] % (2 * sizeof(float)) == 0 && x->view_offs % (2 * sizeof(float)) == 0) {
        auto *out = router_projection_four(c, w, x);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (s.hc > 1 && devices.gpu && w->type == GGML_TYPE_BF16 && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_is_matrix(w) && ggml_is_contiguous(w) && w->ne[0] % 2 == 0 &&
        ggml_is_matrix(x) && x->type == GGML_TYPE_F32 && x->ne[1] >= 2 && x->ne[1] <= 8 &&
        x->nb[0] == sizeof(float) && x->nb[1] % (2 * sizeof(float)) == 0 && x->view_offs % (2 * sizeof(float)) == 0) {
        auto *out = dense_bf16_rows(c, w, x);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    const bool vocabulary = x->ne[1] == 1 && w->ne[1] >= 65536;
    const bool canonical = target.canonical_q6 && (x->ne[1] >= 4 || vocabulary ||
        (pass == Pass::Verify && x->ne[1] >= 2));
    const bool share_q8 = (s.hc > 1 || model.architecture.dflash2()) && w->type == GGML_TYPE_Q8_0 &&
        (pass == Pass::Verify || pass == Pass::MtpFirst || pass == Pass::MtpNext || pass == Pass::MtpSeed ||
         pass == Pass::Propose || pass == Pass::ProposeScored || pass == Pass::Inject) &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) && ggml_is_contiguous(w) && ggml_is_matrix(w);
    if (((canonical && dense_q6_weight(w)) || share_q8) && x->ne[1] <= 8 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->nb[1] % sizeof(float) == 0) {
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c, x);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        }
        const bool small_q8 = share_q8 && x->ne[1] >= 2 && x->ne[1] <= 8 && w->ne[0] <= 4096 && w->ne[1] <= 8192;
        auto *out = small_q8 ? dense_q8_rows(c, w, packed) : share_q8 ? round_q8_product(c, w, packed) :
            dense_standard(c, w, packed, pass == Pass::Verify ? active_rows : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (auto q = ggml_q8.find(x); !canonical && q != ggml_q8.end() && supports_round_q8_product(w)) {
        auto *out = round_q8_product(c, w, q->second);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
    bool batched = w->type == GGML_TYPE_Q6_K && n < 5;
#ifdef QWENEDGE_HAS_CUDA
    if (s.hc > 1 && n <= 8 && w->type == GGML_TYPE_Q8_0)
        batched = true;
#endif
#ifdef QWENEDGE_HAS_METAL
    if (s.hc > 1) batched = true;
    // Four to eight verification rows fit in one SIMD matrix tile. This
    // shares each decoded K-quant weight across the whole candidate prefix.
    if (n >= 4 && n <= 8 && !s.experts &&
        (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K))
        batched = true;
#endif
    if (pass == Pass::Verify && devices.gpu && !batched && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_is_matrix(w) && ggml_is_matrix(x) && x->ne[1] == n) {
        // Broadcast the weights over independent vectors. A token keeps the
        // same dot-product reduction when the proposal prefix changes length.
        auto *vectors = ggml_reshape_3d(c, ggml_is_contiguous(x) ? x : ggml_cont(c, x), x->ne[0], 1, n);
        return ggml_reshape_2d(c, ggml_mul_mat(c, w, vectors), w->ne[1], n);
    }
    return ggml_mul_mat(c, w, x);
}
Tensor *Plan::project(int i, const char *name, Tensor *x, bool contiguous) {
    if (model.architecture.graph == BlockGraph::HyperConnection) {
        const std::string_view part(name);
        const bool qkv = part == "attn_qkv.weight" || part == "attn_gate.weight";
        const bool rates = part == "ssm_beta.weight" || part == "ssm_alpha.weight";
        if (qkv || rates) {
            const char *combined = qkv ? "attn_qkv_gate.weight" : "ssm_beta_alpha.weight";
            if (auto *matrix = model.find(model.layer_name(i + s.first_layer, combined))) {
                const int first = qkv ? s.state_dim * (2 * s.k_groups + s.v_groups) : s.v_groups;
                const int second = qkv ? s.state_dim * s.v_groups : s.v_groups;
                if (!ggml_is_matrix(matrix) || matrix->ne[0] != x->ne[0] || matrix->ne[1] != first + second)
                    throw std::runtime_error(std::string("Invalid merged projection ") + combined);
                auto &output = joint_outputs[{matrix, x}];
                if (!output) output = mm(matrix, x);
                const bool tail = part == "attn_gate.weight" || part == "ssm_alpha.weight";
                auto *view = ggml_view_2d(c, output, tail ? second : first, n, output->nb[1],
                                          tail ? first * sizeof(float) : 0);
                return contiguous && !ggml_is_contiguous(view) ? ggml_cont(c, view) : view;
            }
        }
    }
    auto *w = weight(i, name);
    const bool draft_group = s.hc > 1 &&
                             (pass == Pass::MtpFirst || pass == Pass::MtpNext || pass == Pass::MtpSeed);
    if (pass == Pass::Verify || pass == Pass::Prefill || pass == Pass::WarmPrefill ||
        pass == Pass::Propose || pass == Pass::ProposeScored || pass == Pass::Inject || draft_group) {
        const auto &projections = (pass == Pass::Inject || pass == Pass::MtpSeed) ? model.kv_projections : model.projections;
        auto part = projections.find(w);
        if (part != projections.end() && part->second.matrix->type != GGML_TYPE_I16) {
            auto [group, offset] = part->second;
            auto &output = joint_outputs[{group, x}];
            if (!output) output = mm(group, x);
            auto *rows = n == 1
                ? ggml_view_2d(c, output, w->ne[1], 1, w->ne[1] * sizeof(float), offset * sizeof(float))
                : ggml_view_2d(c, output, w->ne[1], n, output->nb[1], offset * sizeof(float));
            return !contiguous || ggml_is_contiguous(rows) ? rows : ggml_cont(c, rows);
        }
#ifdef QWENEDGE_HAS_CUDA
        if (part != projections.end()) {
            auto [group, offset] = part->second;
            auto &output = joint_outputs[{group, x}];
            if (!output) output = mm(group, x);
            auto *rows = n == 1
                ? ggml_view_2d(c, output, w->ne[1], 1, w->ne[1] * sizeof(float), offset * sizeof(float))
                : ggml_view_2d(c, output, w->ne[1], n, output->nb[1], offset * sizeof(float));
            return !contiguous || ggml_is_contiguous(rows) ? rows : ggml_cont(c, rows);
        }
#endif
    }
    return mm(w, x);
}
Tensor *Plan::norm(Tensor *x, Tensor *w) {
    return ggml_mul(c, ggml_rms_norm(c, x, s.eps), w);
}
Tensor *Plan::rope(Tensor *x) {
    // All three spatial/temporal coordinates coincide for text. IMRoPE then reduces to NeoX.
    return ggml_rope_ext(c, x, positions, nullptr, s.rot, GGML_ROPE_TYPE_NEOX, 0, s.base, 1, 0, 1, 32,
                         1);
}
Tensor *Plan::cache(Tensor *store, Tensor *x) {
    auto *rows = ggml_reshape_2d(c, x, s.head_dim * s.kv_heads, n);
    auto *indices = model.architecture.dflash2() ? dflash_positions(c, positions, int(store->ne[1])) :
                    tree_verification ? physical_positions : positions;
    auto *updated = ggml_set_rows(c, store, rows, indices);
    expand(updated);
    if (model.architecture.dflash2()) return updated;
    return ggml_view_3d(c, updated, s.head_dim, s.kv_heads, window,
                        ggml_row_size(store->type, s.head_dim), store->nb[1], 0);
}
Tensor *Plan::cache_q8(int i, Tensor *k, Tensor *v) {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    auto &l = mem.layers[i];
    auto *rows = tree_verification ? physical_positions : positions;
#ifdef QWENEDGE_HAS_CUDA
    auto *updated = cuda_qsa_cache_q8(c, k, v, rows, l.k, l.v, l.qsa_scales,
                                      pass == Pass::MtpSeed ? 0 : window);
#else
    auto *updated = metal_qsa_cache_q8(c, k, v, rows, l.k, l.v, l.qsa_scales);
#endif
    ggml_backend_sched_set_tensor_backend(sched, updated, devices.fast());
    expand(updated);
    return updated;
#else
    throw std::runtime_error("Q8 QSA KV requires CUDA or Metal");
#endif
}
Tensor *Plan::attention(int i, Tensor *x) {
    bool shared_qsa = bool(mem.kv_ssd);
#ifdef QWENEDGE_HAS_METAL
    shared_qsa |= mem.metal_batch && window > s.index_budget &&
                  (pass == Pass::Prefill || pass == Pass::Verify);
#endif
    if (shared_qsa && mem.layers[i].pooled_index_keys)
        return attention_qsa(i, x);
    const bool gated = model.architecture.gated_query;
    bool packed_gate = false;
#ifdef QWENEDGE_HAS_CUDA
    if (s.hc > 1 && devices.gpu && pass == Pass::Verify && n <= 4)
        packed_gate = gated && weight(i, "attn_output.weight")->type == GGML_TYPE_Q8_0;
#endif
    const bool q_need_cont = !packed_gate
#ifdef QWENEDGE_HAS_METAL
        && !(pass == Pass::Prefill || pass == Pass::WarmPrefill)
#endif
        ;
    auto *full = project(i, "attn_q.weight", x, q_need_cont);
    const size_t stride = s.head_dim * full->nb[0] * (gated ? 2 : 1);
    auto *q = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], 0);
    q = rope(norm(q, weight(i, "attn_q_norm.weight")));
    auto *kp = project(i, "attn_k.weight", x, false);
    auto *k = ggml_view_3d(c, kp, s.head_dim, s.kv_heads, n, s.head_dim * kp->nb[0], kp->nb[1], 0);
    auto *v = ggml_reshape_3d(c, project(i, "attn_v.weight", x), s.head_dim, s.kv_heads, n);
    k = rope(norm(k, weight(i, "attn_k_norm.weight")));
#ifdef QWENEDGE_HAS_METAL
    if (mem.kv_ssd && model.architecture.graph == BlockGraph::Hybrid) {
        auto *a = metal_ssd_attention(i, q, k, v, nullptr);
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (gated) {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
        return project(i, "attn_output.weight", a);
    }
    if (mem.layers[i].qsa_scales) {
        auto &l = mem.layers[i];
        auto *dependency = cache_q8(i, k, v);
        Tensor *index_dep = l.index_keys ? store_index_keys(i, x) : nullptr;
        auto *selected = window > s.index_budget
            ? qsa_select(i, x, index_dep)
            : metal_qsa_dense_cells(c, positions, tree_rows, window);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        auto *keys = ggml_view_3d(c, l.k, s.head_dim, s.kv_heads, window, s.head_dim, l.k->nb[1], 0);
        auto *values = ggml_view_3d(c, l.v, s.head_dim, s.kv_heads, window, s.head_dim, l.v->nb[1], 0);
        auto *a = metal_qsa_sparse_attn(c, q, keys, values, selected,
            1.f / std::sqrt(float(s.head_dim)), prefill_scratch, l.qsa_scales, dependency);
        if (a->op_params[6] == SM_QSA_SPARSE_ATTN_REDUCE)
            ggml_backend_sched_set_tensor_backend(sched, a->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (gated) {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
        return project(i, "attn_output.weight", a);
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (mem.layers[i].qsa_scales) {
        auto *kv = cache_q8(i, k, v);
        k = ggml_view_3d(c, kv, s.head_dim, s.kv_heads, window, kv->nb[1], kv->nb[2], 0);
        v = ggml_view_3d(c, kv, s.head_dim, s.kv_heads, window, kv->nb[1], kv->nb[2], kv->nb[3]);
    } else
#endif
    {
        k = cache(mem.layers[i].k, k);
        v = cache(mem.layers[i].v, v);
    }
    const bool cpu = mem.host_buffer && mem.layers[i].k->buffer == mem.host_buffer.get();
    const int qsa_ratio = !s.ratios.empty() ? s.ratios[i + s.first_layer] : 0;
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !cpu && mem.layers[i].pooled_index_keys && qsa_ratio > 0 &&
        window > s.index_budget && s.head_dim == 256 && s.kv_heads >= 1 &&
        s.heads % s.kv_heads == 0 && (s.heads / s.kv_heads) <= 16) {
        auto *idx_dep = store_index_keys(i, x);
        auto *sel_ids = qsa_select(i, x, idx_dep);
        Tensor *a = nullptr;
        if (n >= 256 && window <= 2048) {
            auto *visible = metal_qsa_selected_mask(c, sel_ids, window);
            ggml_backend_sched_set_tensor_backend(sched, visible, devices.fast());
            a = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3),
                ggml_permute(c, k, 0, 2, 1, 3), ggml_permute(c, v, 0, 2, 1, 3), visible,
                1.f / std::sqrt(float(s.head_dim)), 0, 0);
        } else a = metal_qsa_sparse_attn(c, q, k, v, sel_ids, 1.f / std::sqrt(float(s.head_dim)), prefill_scratch);
        if (a->op == GGML_OP_CUSTOM && a->op_params[6] == SM_QSA_SPARSE_ATTN_REDUCE)
            ggml_backend_sched_set_tensor_backend(sched, a->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
        if (gated) {
            auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
            a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
        }
        return project(i, "attn_output.weight", a);
    }
#endif
    auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    auto *allowed = !s.swa.empty() && s.swa[i] ? swa_mask : mask;
    if (mem.layers[i].index_keys)
        allowed = qsa(i, x);
    const int32_t sparse_kv_max = (qsa_ratio > 0 && window > s.index_budget) ? (s.index_budget + qsa_ratio) : 0;
    auto *keys = perm(k), *values = perm(v);
    auto attend = [&](Tensor *query, Tensor *visible) {
        auto *result = ggml_flash_attn_ext(c, perm(query), keys, values, visible,
                                           1.f / std::sqrt(float(s.head_dim)), 0, 0);
        if (sparse_kv_max > 0)
            result->op_params[4] = sparse_kv_max;
        if (cpu)
            ggml_backend_sched_set_tensor_backend(sched, result, devices.cpu.get());
        return result;
    };
    Tensor *a = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (independent_queries < 0 && pass == Pass::Verify && devices.gpu && model.gpu_moe)
        independent_queries = independent_query_group(window, s.head_dim, s.heads, s.kv_heads);
    const int qsa_batch = (pass == Pass::Verify && devices.gpu && !cpu && mem.layers[i].index_keys &&
                           window % 256 == 0 && s.heads % s.kv_heads == 0 && (s.heads / s.kv_heads) >= 2) ? n : 1;
#else
    const int qsa_batch = 1;
#endif
    // Stream-K partitions a batched query by its physical row. Give each
    // tree branch the same reduction geometry regardless of sibling order.
    const int batch_group = tree_verification ? 1 : (mem.layers[i].index_keys ? qsa_batch : independent_queries);
    if (pass == Pass::Verify && devices.gpu && !cpu && n > 1 &&
        ggml_is_contiguous(allowed) && batch_group > 1) {
        // Schedule independent single-query sequences together. Each sequence
        // reads the same persistent KV addresses and has its own causal mask.
        auto broadcast_cache = [&](Tensor *t, int count) {
            auto *alias = ggml_view_tensor(c, t);
            alias->ne[3] = count;
            alias->nb[3] = 0;
            return alias;
        };
        for (int start = 0; start < n; start += batch_group) {
            const int count = std::min(batch_group, n - start);
            auto *qs = ggml_view_4d(c, q, s.head_dim, 1, s.heads, count,
                                    q->nb[1], q->nb[1], q->nb[2], start * q->nb[2]);
            auto *visible = ggml_view_4d(c, allowed, window, 1, 1, count, allowed->nb[1], allowed->nb[1],
                                         allowed->nb[1], start * allowed->nb[1]);
            auto *part = ggml_flash_attn_ext(c, qs, broadcast_cache(keys, count), broadcast_cache(values, count),
                                             visible, 1.f / std::sqrt(float(s.head_dim)), 0, 0);
            if (sparse_kv_max > 0)
                part->op_params[4] = sparse_kv_max;
            a = a ? ggml_concat(c, a, part, 3) : part;
        }
    } else if (pass == Pass::Verify && devices.gpu && !cpu && n > 1
#ifdef QWENEDGE_HAS_METAL
               && !(s.hc > 1)
#endif
    ) {
        // Each causal row uses the serial query geometry against the same KV cache.
        for (int row = 0; row < n; ++row) {
            auto *query = ggml_view_3d(c, q, q->ne[0], q->ne[1], 1, q->nb[1], q->nb[2], row * q->nb[2]);
            auto *visible = ggml_view_2d(c, allowed, window, 1, allowed->nb[1], row * allowed->nb[1]);
            auto *one = attend(query, visible);
            a = a ? ggml_concat(c, a, one, 2) : one;
        }
    } else
        a = attend(q, allowed);
    a = ggml_reshape_2d(c, a, s.head_dim * s.heads, n);
#ifdef QWENEDGE_HAS_CUDA
    if (packed_gate && ggml_is_contiguous(a) && a->ne[0] % 128 == 0 && full->nb[0] == sizeof(float)) {
        auto *w = weight(i, "attn_output.weight");
        auto *q8 = attention_gate_q8(c, a, full, s.head_dim);
        const bool small_q8 = n >= 2 && n <= 4 && w->ne[0] <= 4096 && w->ne[1] <= 4096;
        auto *out = small_q8 ? dense_q8_rows(c, w, q8) : round_q8_product(c, w, q8);
        ggml_backend_sched_set_tensor_backend(sched, q8, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
    if (gated) {
        auto *g = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], stride / 2);
        a = ggml_mul(c, a, ggml_sigmoid(c, ggml_cont_2d(c, g, s.head_dim * s.heads, n)));
    }
    return project(i, "attn_output.weight", a);
}
Tensor *Plan::snapshot_index() {
    if (!snapshot)
        snapshot = control ? ggml_view_1d(c, control, 1, 2 * n * sizeof(int)) : input(GGML_TYPE_I32, 1);
    return snapshot;
}
Tensor *Plan::linear(int i, Tensor *x) {
    const auto &state = mem.layers[i];
    auto *kernel = weight(i, "ssm_conv1d.weight");
    const int d = s.state_dim, hk = s.k_groups, hv = s.v_groups, history = int(kernel->ne[0] - 1);
    const int channels = int(kernel->ne[1]);
    auto *qkv = project(i, "attn_qkv.weight", x, false);
    const int slots = pass == Pass::Prefill ? 1 : std::min(n, mem.slots);
#ifdef QWENEDGE_HAS_CUDA
    if ((pass == Pass::Prefill || pass == Pass::WarmPrefill) && devices.gpu && !mem.host_buffer &&
        s.hc > 1 && n >= 32 &&
        d == 128 && hk == 16 && (hv == 32 || hv == 48) && history == 3 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32 &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32) {
        auto *prepared = gdn_prefill_prepare(c, qkv, kernel, state.conv, snapshot_index(),
            project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
            weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), s.eps);
        ggml_backend_sched_set_tensor_backend(sched, prepared, devices.fast());
        auto *initial = state.updates
            ? gdn_restore128(c, state.updates, record_control ? record_control : mem.update_control, hv, mem.slots)
            : ggml_get_rows(c, state.recurrent, snapshot_index());
        ggml_backend_sched_set_tensor_backend(sched, initial, devices.fast());
        Tensor *next_state = nullptr, *next_history = nullptr;
        auto *out = gdn_prefill_finish(c, prepared, initial, project(i, "attn_gate.weight", x, false),
            weight(i, "ssm_norm.weight"), s.eps, true, &next_state, &next_history);
        ggml_backend_sched_set_tensor_backend(sched, out->src[0], devices.fast());
        expand(ggml_cpy(c, next_state, ggml_view_1d(c, state.recurrent, d*d*hv, 0)));
        expand(ggml_cpy(c, next_history, ggml_view_1d(c, state.conv, history*channels, 0)));
        return project(i, "ssm_out.weight", out);
    }
#endif
    Tensor *mixed;
    bool conv_normalized = false;
#ifdef QWENEDGE_HAS_METAL
    const bool forward_tree = tree_rows && mem.metal_batch;
    if (devices.gpu && ((pass == Pass::Verify && slots == n) || pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
        history == 3 && kernel->type == GGML_TYPE_F32 &&
        kernel->buffer && !ggml_backend_buffer_is_host(kernel->buffer) && qkv->nb[0] == sizeof(float) &&
        ggml_is_contiguous(state.conv)) {
        const bool linear_verify = pass == Pass::Verify && !tree_rows && mem.metal_batch &&
                                n <= 8 && qkv->nb[1] % 16 == 0 &&
                                qkv->view_offs % 16 == 0 && s.hc > 1 && sm_device_has_ssd_linear();
        conv_normalized = d == 128 && ((slots == 1 && n >= 32) || (tree_rows && !forward_tree) || linear_verify);
        mixed = metal_conv4(c, qkv, kernel, state.conv, snapshot_index(), slots,
                            conv_normalized ? 2 * d * hk : 0, s.eps, tree_rows,
                            tree_rows && state.conv->ne[1] > mem.slots);
        ggml_backend_sched_set_tensor_backend(sched, mixed, devices.fast());
    } else
#endif
#ifdef QWENEDGE_HAS_CUDA
    if ((state.updates || model.gpu_moe || (split && target.canonical_q6)) &&
        pass == Pass::Verify && slots == n && devices.gpu && history == 3 &&
        kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel)) {
        conv_normalized = d == 128;
        mixed = gdn_conv4(c, qkv, kernel, state.conv, snapshot_index(), conv_normalized ? 2 * d * hk : 0, s.eps, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, mixed, devices.fast());
    } else
#endif
    {
        auto *old = ggml_reshape_2d(c, ggml_get_rows(c, state.conv, snapshot_index()), history, channels);
        auto *conv = ggml_concat(c, old, ggml_transpose(c, qkv), 0);
        for (int j = 0; j < slots; ++j) {
            auto *src = ggml_view_2d(c, conv, history, channels, conv->nb[1], (n - j) * conv->nb[0]);
            auto *dst = ggml_view_2d(c, state.conv, history, channels, history * sizeof(float),
                                     j * state.conv->nb[1]);
            expand(ggml_cpy(c, src, dst));
        }
        mixed = ggml_silu(c, ggml_ssm_conv(c, conv, kernel));
    }
    auto view = [&](int h, int off) {
        return ggml_view_3d(c, mixed, d, h, n, d * sizeof(float), channels * sizeof(float),
                            off * sizeof(float));
    };
    auto normalize = [&](Tensor *t) {
        if (conv_normalized) return t;
        return ggml_scale(c, ggml_rms_norm(c, t, s.eps / d), 1.0f / std::sqrt(float(d)));
    };
    Tensor *attn = nullptr;
#ifdef QWENEDGE_HAS_METAL
    const bool chunked = (pass == Pass::Prefill || pass == Pass::WarmPrefill) && slots == 1 && n >= 32;
    if (((pass == Pass::Verify && slots == n) || chunked) && devices.gpu && d == 128 &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && ggml_nelements(weight(i, "ssm_dt.bias")) == hv &&
        weight(i, "ssm_a")->type == GGML_TYPE_F32 && ggml_nelements(weight(i, "ssm_a")) == hv) {
        attn = metal_gdn128(c, normalize(view(hk, 0)), normalize(view(hk, d * hk)), view(hv, 2 * d * hk),
                           project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
                           weight(i, "ssm_dt.bias"), weight(i, "ssm_a"),
                           state.updates ? state.updates : state.recurrent,
                           state.updates ? (continuation && chunk_index ? continuation : mem.update_control) : snapshot_index(),
                           state.updates ? mem.slots : 0, chunked,
                           prefill_scratch, tree_rows, mem.tree_tape);
        if (forward_tree) attn->op_params[10] = 1;
        if (pass == Pass::Verify && mem.metal_batch && !tree_rows &&
            state.updates && hv == 32 && n <= 8 && sm_device_has_ssd_linear())
            attn->op_params[11] = 1;
        if (chunked && pass == Pass::Prefill && mem.metal_batch && hv == 32)
            attn->op_params[11] = 1;
        ggml_backend_sched_set_tensor_backend(sched, attn, devices.fast());
    } else
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (conv_normalized &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32) {
        auto *y = gdn_step128(c, mixed, project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
                              weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), state.updates ? state.updates : state.recurrent,
                              state.updates ? (record_control ? record_control : mem.update_control) : snapshot,
                              active_rows, state.updates ? mem.slots : 0, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, y, devices.fast());
        attn = ggml_view_3d(c, y, d, hv, n, d * sizeof(float), d * hv * sizeof(float), 0);
    } else
#endif
    {
        auto *q = normalize(view(hk, 0));
        auto *k = normalize(view(hk, d * hk));
        auto *v = view(hv, 2 * d * hk);
        auto *beta = ggml_sigmoid(c, project(i, "ssm_beta.weight", x));
        auto *alpha =
            ggml_softplus(c, ggml_add(c, project(i, "ssm_alpha.weight", x), weight(i, "ssm_dt.bias")));
        auto *g = ggml_mul(c, alpha, weight(i, "ssm_a"));
        Tensor *initial;
#ifdef QWENEDGE_HAS_CUDA
        if (state.updates) {
            GGML_ASSERT(slots == 1);
            initial = gdn_restore128(c, state.updates, record_control ? record_control : mem.update_control, hv, mem.slots);
            ggml_backend_sched_set_tensor_backend(sched, initial, devices.fast());
        } else
#endif
#ifdef QWENEDGE_HAS_METAL
        if (state.updates) {
            initial = metal_restore_gdn(c, state.recurrent, state.updates, mem.update_control, mem.slots);
            ggml_backend_sched_set_tensor_backend(sched, initial, devices.fast());
        } else
#endif
            initial = ggml_get_rows(c, state.recurrent, snapshot);
        auto *init = ggml_reshape_4d(c, initial, d, d, hv, 1);
        auto *y = ggml_gated_delta_net(c, q, k, v, ggml_reshape_3d(c, g, 1, hv, n),
                                       ggml_reshape_3d(c, beta, 1, hv, n), init, slots);
        auto *next = ggml_view_2d(c, y, state.recurrent->ne[0], slots, state.recurrent->nb[1],
                                  size_t(d) * hv * n * sizeof(float));
        auto *dest =
            ggml_view_3d(c, state.recurrent, state.recurrent->ne[0], 1, slots, state.recurrent->nb[1],
                         state.recurrent->nb[1], 0);
        expand(ggml_cpy(c, next, dest));
        attn = ggml_view_3d(c, y, d, hv, n, d * sizeof(float), d * hv * sizeof(float), 0);
    }
    bool contiguous_gate = !conv_normalized;
#ifdef QWENEDGE_HAS_METAL
    if (s.hc > 1) contiguous_gate = false;
#endif
    auto *gate_proj = project(i, "attn_gate.weight", x, contiguous_gate);
    auto *z = ggml_view_3d(c, gate_proj, d, hv, n, d * sizeof(float), gate_proj->nb[1], 0);
#ifdef QWENEDGE_HAS_CUDA
    auto *scale = weight(i, "ssm_norm.weight");
    if (conv_normalized && scale->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float)) {
        auto *w = weight(i, "ssm_out.weight");
        const bool pack = s.hc > 1 && w->type == GGML_TYPE_Q8_0 &&
                          w->buffer && !ggml_backend_buffer_is_host(w->buffer) && ggml_is_contiguous(w);
        auto *out = gdn_gate_norm(c, attn, z, scale, s.eps, s.hc > 1, pack);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        if (pack) {
            const bool small_q8 = n >= 2 && n <= 4 && w->ne[0] <= 4096 && w->ne[1] <= 4096;
            auto *projection = small_q8 ? dense_q8_rows(c, w, out) : round_q8_product(c, w, out);
            ggml_backend_sched_set_tensor_backend(sched, projection, devices.fast());
            return projection;
        }
        return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (pass == Pass::Verify || pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float) &&
        ggml_is_contiguous(attn)) {
        if (tree_rows && !forward_tree && attn->op == GGML_OP_CUSTOM && attn->src[9] == tree_rows) {
            auto*fused=metal_gdn_tree_gate(c,mixed,attn->src[3],attn->src[4],attn->src[5],attn->src[6],
                attn->src[7],attn->src[8],mem.slots,tree_rows,z,weight(i,"ssm_norm.weight"),hk,s.eps,s.hc>1);
            if(auto*with_conv=metal_gdn_tree_conv_gate(c,fused))fused=with_conv;
            ggml_backend_sched_set_tensor_backend(sched,fused,devices.fast());
            return project(i,"ssm_out.weight",ggml_reshape_2d(c,fused,d*hv,n));
        }
        auto *ow = weight(i, "ssm_out.weight");
        // The prefill projection accepts the same saturated half input
        // for a planar weight, even though its original GGUF tensor is on CPU.
        const bool planar = pass == Pass::Prefill && mem.metal_batch &&
            target.dense_plane_weights.contains(ow) && !model.projections.contains(ow) &&
            (ow->type == GGML_TYPE_Q6_K || ow->type == GGML_TYPE_Q8_0);
        const bool packed = n >= 256 && sm_device_has_mpp() &&
            (pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
            ggml_is_matrix(ow) && ggml_is_contiguous(ow) &&
            (planar || (ow->type == GGML_TYPE_Q8_0 && ow->buffer && !ggml_backend_buffer_is_host(ow->buffer)));
        auto *out = metal_gate_norm(c, attn, z, weight(i, "ssm_norm.weight"), s.eps, s.hc > 1, packed);
        if (pass == Pass::Verify && mem.metal_batch && s.hc > 1 && !tree_rows &&
            n <= 8 && d == 128 && hv == 32 && target.dense_plane_weights.contains(ow))
            out->op_params[9] = 1; // May fold the following BF16 pack into this gate.
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
    }
#endif
    auto *output_gate = s.hc > 1 ? ggml_sigmoid(c, z) : ggml_silu(c, z);
    auto *out = ggml_mul(c, norm(attn, weight(i, "ssm_norm.weight")), output_gate);
    return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
}
Tensor *Plan::ffn(int i, Tensor *x, Tensor **shared, Tensor **shared_gate) {
    const bool q4_mtp = s.hc > 1 && (pass == Pass::MtpFirst || pass == Pass::MtpNext || pass == Pass::MtpSeed);
    auto pair = [&](const char *gate_name, const char *up_name) -> Tensor * {
        if (pass != Pass::Verify && pass != Pass::Prefill && pass != Pass::WarmPrefill &&
            pass != Pass::Propose && pass != Pass::ProposeScored && !q4_mtp)
            return nullptr;
        auto *gate = weight(i, gate_name), *up = weight(i, up_name);
        const auto g = model.projections.find(gate), u = model.projections.find(up);
        if (g == model.projections.end() || u == model.projections.end() ||
            g->second.matrix != u->second.matrix || g->second.offset != 0 || u->second.offset != gate->ne[1] ||
            up->ne[1] != gate->ne[1] || g->second.matrix->ne[1] != 2 * gate->ne[1]) return nullptr;
        return mm(g->second.matrix, x);
    };
    if (!s.used) {
        if (auto *joined = pair("ffn_gate.weight", "ffn_up.weight"))
            return project(i, "ffn_down.weight", ggml_swiglu(c, joined));
        auto *hidden =
            ggml_swiglu_split(c, project(i, "ffn_gate.weight", x), project(i, "ffn_up.weight", x));
        return project(i, "ffn_down.weight", hidden);
    }
    const auto &routed_names = *model.architecture.routed;
#ifdef QWENEDGE_HAS_METAL
    // Both routers consume the same activation. The model stores each
    // 256-way router and its shared gate as one matrix, in layer order.
    // When adjacent, expose one larger matrix to the unchanged BF16 op.
    if (pass == Pass::Verify && mem.metal_batch &&
        split && devices.gpu && s.hc > 1 && s.experts == 256 && n >= 3 && n <= 8 &&
        i + 1 < s.layers && split->predicts(i + 1) && split->ranks_predictions(n)) {
        auto router = [&](int layer) -> Tensor * {
            auto it = model.projections.find(weight(layer, "ffn_gate_inp.weight"));
            if (it == model.projections.end() || it->second.offset != 0) return nullptr;
            auto *w = it->second.matrix;
            if (!w->buffer || w->buffer != model.router_word_buffer.get() || !w->data ||
                w->type != GGML_TYPE_BF16 || w->ne[0] != x->ne[0] || w->ne[1] != s.experts + 1 ||
                !ggml_is_contiguous(w) || !ggml_is_matrix(w) || joint_outputs.contains({w, x}))
                return nullptr;
            return w;
        };
        auto *a = router(i), *b = router(i + 1);
        if (a && b && static_cast<char *>(a->data) + ggml_nbytes(a) == b->data) {
            auto *both = ggml_new_tensor_2d(c, a->type, a->ne[0], a->ne[1] + b->ne[1]);
            if (ggml_backend_tensor_alloc(a->buffer, both, a->data) == GGML_STATUS_SUCCESS) {
                if (auto *y = metal_router_bf16_f32(c, both, x)) {
                    ggml_backend_sched_set_tensor_backend(sched, y, devices.fast());
                    joint_outputs[{a, x}] = ggml_view_2d(c, y, a->ne[1], n, y->nb[1], 0);
                    joint_outputs[{b, x}] = ggml_view_2d(c, y, b->ne[1], n, y->nb[1], a->ne[1] * sizeof(float));
                }
            }
        }
    }
#endif
    auto *logits = project(i, "ffn_gate_inp.weight", x, false);
    Tensor *expert = nullptr, *weights = nullptr;
    Tensor *expert_jobs = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if ((pass == Pass::Verify || pass == Pass::Prefill || pass == Pass::WarmPrefill || q4_mtp) &&
        devices.gpu && s.experts == 256 && s.used == 8 && !active_rows) {
        if (auto *route = metal_route_top8(c, logits, expert, weights, expert_jobs))
            ggml_backend_sched_set_tensor_backend(sched, route, devices.fast());
    }
    if (!expert)
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (((pass == Pass::Verify && (model.resident_backbone || split)) || q4_mtp) &&
        devices.gpu && supports_fused_route(logits, s.used)) {
        auto *route = route256x8(c, logits, expert, weights);
        ggml_backend_sched_set_tensor_backend(sched, route, devices.fast());
    } else
#endif
    {
        auto *probabilities = ggml_soft_max(c, ggml_is_contiguous(logits) ? logits : ggml_cont(c, logits));
        expert = ggml_argsort_top_k(c, probabilities, s.used);
        weights = ggml_get_rows(c, ggml_reshape_3d(c, probabilities, 1, s.experts, n), expert);
        weights = ggml_reshape_2d(c, weights, s.used, n);
        weights = ggml_div(c, weights, ggml_clamp(c, ggml_sum_rows(c, weights), 6.103515625e-5f, INFINITY));
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && s.hc > 1 && !split) {
            auto *normalized = ggml_reshape_3d(c, weights, 1, s.used, n);
            expand(normalized);
            weights = ggml_reshape_2d(c, normalized, s.used, n);
        }
#endif
    }
    auto shared_expert = [&](bool keep_parts = false) {
        Tensor *down = nullptr;
        auto *joined = pair("ffn_gate_shexp.weight", "ffn_up_shexp.weight");
#ifdef QWENEDGE_HAS_CUDA
        auto *dw = weight(i, "ffn_down_shexp.weight");
        const bool q4_shared = s.hc > 1 && (pass == Pass::Verify || q4_mtp) &&
            dw->type == GGML_TYPE_Q8_0 && dw->buffer && !ggml_backend_buffer_is_host(dw->buffer) &&
            ggml_is_contiguous(dw) && ggml_is_matrix(dw) && dw->ne[0] % 32 == 0;
        if (joined && devices.gpu && n <= 8 && joined->ne[0] == 2 * dw->ne[0] &&
            (q4_shared || (!split && model.gpu_moe && supports_round_q8_product(dw)))) {
            auto *q = round_swiglu_q8(c, joined);
            ggml_backend_sched_set_tensor_backend(sched, q, devices.fast());
            const bool small_q8 = s.hc > 1 && dw->type == GGML_TYPE_Q8_0 && n >= 2 && n <= 4 && dw->ne[1] <= 4096;
            down = small_q8 ? dense_q8_rows(c, dw, q) :
                   target.canonical_q6 && n == 8 && dense_q6_weight(dw)
                       ? dense_standard(c, dw, q, active_rows) : round_q8_product(c, dw, q);
            ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
        }
#endif
        if (!down) {
            auto *mid = joined ? ggml_swiglu(c, joined)
                               : ggml_swiglu_split(c, project(i, "ffn_gate_shexp.weight", x), project(i, "ffn_up_shexp.weight", x));
            down = project(i, "ffn_down_shexp.weight", mid);
        }
        auto *scalar = project(i, "ffn_gate_inp_shexp.weight", x, false);
        if (keep_parts) {
            *shared = down;
            *shared_gate = scalar;
            return static_cast<Tensor *>(nullptr);
        }
        // The gate is a column view of the fused router projection. GPU unary kernels need a
        // contiguous source; a strided one would put SIGMOID on the CPU and split the graph per layer.
        if (devices.gpu && !ggml_is_contiguous(scalar))
            scalar = ggml_cont(c, scalar);
        return ggml_mul(c, down, ggml_sigmoid(c, scalar));
    };
    // During preparation, exercise only the shared GPU expert when the routed
    // weights live on the host. Residency and CPU expert workers belong to the real session.
    if (pass == Pass::WarmPrefill && ggml_backend_buffer_is_host(weight(i, routed_names.gate)->buffer))
        return shared_expert();
    if (split) {
        Tensor *predicted = nullptr, *staged = nullptr;
        const int future = i + 1;
        if (pass == Pass::Verify && future < s.layers && split->predicts(future)) {
            staged = split->stage(c, i, x, expert, weights);
            if (staged) {
                ggml_backend_sched_set_tensor_backend(sched, staged, devices.fast());
                expand(staged);
            }
            auto *prediction = project(future, "ffn_gate_inp.weight", x, !split->ranks_predictions(n));
            predicted = split->ranks_predictions(n) ? prediction : ggml_argsort_top_k(c, prediction, s.used);
        }
        Tensor *shared_x_q8 = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        if (auto it = routed_q8.find(x); it != routed_q8.end()) {
            shared_x_q8 = it->second;
        } else if (s.hc > 1 && pass == Pass::Verify && devices.gpu && n <= 4 && ggml_is_contiguous(x)) {
            auto &q = ggml_q8[x];
            if (!q) {
                q = round_quantize(c, x);
                ggml_backend_sched_set_tensor_backend(sched, q, devices.fast());
            }
            shared_x_q8 = q;
        }
#endif
        auto *routed = split->begin_predicted(c, i, x, expert, weights, predicted, staged, shared_x_q8);
        ggml_backend_sched_set_tensor_backend(sched, routed, devices.fast());
        expand(routed);
        if (shared && shared_gate && split->supports_direct_routed(i, n)) {
            shared_expert(true);
            if (auto *direct = split->direct_routed(c, sched, devices.fast(), graph, routed, weights, *shared, *shared_gate, prefill_scratch))
                return direct;
        }
        Tensor *output = nullptr;
        if (split->supports_shared_join(n)) {
            Tensor *s_down = nullptr, *s_gate = nullptr;
            shared = &s_down;
            shared_gate = &s_gate;
            shared_expert(true);
            output = split->finish_gated(c, routed, s_down, s_gate, shared_x_q8, &prefill_scratch);
        } else {
            output = split->finish_gated(c, routed, shared_expert(), nullptr, shared_x_q8, &prefill_scratch);
        }
#ifdef QWENEDGE_HAS_METAL
        if (output->src[0] && qwenedge_metal_handles(output->src[0]))
            ggml_backend_sched_set_tensor_backend(sched, output->src[0], devices.fast());
#endif
        ggml_backend_sched_set_tensor_backend(sched, output, devices.fast());
        return output;
    }
    if (model.gpu_moe && pass == Pass::Verify) {
        auto q = ggml_q8.find(x);
        if (auto *routed = model.gpu_moe->routed(c, sched, devices.fast(), i, x, expert, weights, active_rows,
                                                 q == ggml_q8.end() ? nullptr : q->second)) {
            if (shared) {
                shared_expert(true);
                return routed;
            }
            return ggml_add(c, routed, shared_expert());
        }
    }
    auto *gate_w = weight(i, routed_names.gate);
    auto *up_w = weight(i, routed_names.up);
    auto *down_w = weight(i, routed_names.down);
#ifdef QWENEDGE_HAS_CUDA
    if (q4_mtp && model.mtp_cache) {
        expert = model.mtp_cache->gather(c, expert, gate_w, up_w, down_w);
        ggml_backend_sched_set_tensor_backend(sched, expert, devices.fast());
    }
#endif
    auto gpu_quant = [](Tensor *w) {
        return ggml_is_quantized(w->type) && w->buffer && !ggml_backend_buffer_is_host(w->buffer);
    };
#ifdef QWENEDGE_HAS_CUDA
    if (q4_mtp && devices.gpu && n == 1 && s.used == 8 &&
        gate_w->type == GGML_TYPE_Q4_K && up_w->type == GGML_TYPE_Q4_K && down_w->type == GGML_TYPE_Q4_K &&
        gate_w->ne[0] == 2048 && gate_w->ne[1] == 512 && ggml_are_same_shape(gate_w, up_w) &&
        down_w->ne[0] == 512 && down_w->ne[1] == 2048 && down_w->ne[2] == gate_w->ne[2] &&
        gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w) && ggml_is_contiguous(gate_w) &&
        ggml_is_contiguous(up_w) && ggml_is_contiguous(down_w)) {
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c, x);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        }
        auto *out = draft_q4_experts(c, gate_w, up_w, down_w, packed, expert, weights, shared_expert());
        for (auto *node : {out->src[0], out}) ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (pass == Pass::Verify || s.hc > 1) && gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w)) {
        if ((pass == Pass::Prefill || pass == Pass::WarmPrefill) && n >= 256 && !active_rows && !(shared && shared_gate)) {
            Tensor *s_down = nullptr, *s_gate = nullptr;
            shared = &s_down;
            shared_gate = &s_gate;
            shared_expert(true);
            if (!ggml_is_contiguous(s_down))
                s_down = ggml_cont(c, s_down);
            if (auto *mpp_moe = metal_moe_prefill(c, prefill_scratch, x, expert, weights,
                                                  gate_w, up_w, down_w, s_down, s_gate)) {
                ggml_backend_sched_set_tensor_backend(sched, mpp_moe->src[0], devices.fast());
                ggml_backend_sched_set_tensor_backend(sched, mpp_moe, devices.fast());
                return mpp_moe;
            }
            shared = nullptr;
            shared_gate = nullptr;
        }
        if (active_rows)
            expert = metal_live_ids(c, expert, active_rows);
        auto *mid = (pass == Pass::Verify || q4_mtp)
                        ? metal_gate_up(c, gate_w, up_w, x, expert, active_rows, expert_jobs)
                        : nullptr;
        if (mid)
            ggml_backend_sched_set_tensor_backend(sched, mid, devices.fast());
        if (!mid) {
            auto *in = ggml_reshape_3d(c, x, s.hidden, 1, n);
            mid = ggml_swiglu_split(c, ggml_mul_mat_id(c, gate_w, in, expert),
                                    ggml_mul_mat_id(c, up_w, in, expert));
        }
        auto *down = !active_rows ? metal_down_exps(c, down_w, mid, expert_jobs ? expert_jobs : expert,
                                                    expert_jobs != nullptr)
                                  : nullptr;
        if (down)
            ggml_backend_sched_set_tensor_backend(sched, down, devices.fast());
        if (!down)
            down = ggml_mul_mat_id(c, down_w, mid, expert);
        if (shared && shared_gate && !active_rows) {
            shared_expert(true);
            return metal_expert_sum(c, down, weights, *shared, nullptr);
        }
        auto *result = metal_expert_sum(c, down, weights, shared_expert(), active_rows);
        ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
        return result;
    }
#endif
    const bool single_column = pass == Pass::Verify && n > 1 && devices.gpu &&
                               gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w);
    auto *in = x;
    if (single_column) {
        // Present one column with n * used expert jobs. Job slot*n + token
        // reads input column job % n and uses the single-token dot reduction.
        expert = ggml_cont_1d(c, ggml_transpose(c, expert), s.used * n);
    } else {
        in = ggml_reshape_3d(c, x, s.hidden, 1, n);
    }
    auto *gate = ggml_mul_mat_id(c, gate_w, in, expert);
    auto *up = ggml_mul_mat_id(c, up_w, in, expert);
    auto *mid = ggml_swiglu_split(c, gate, up);
    auto *down = ggml_mul_mat_id(c, down_w, mid, expert);
    if (single_column) {
        // Restore contiguous [hidden, slot, token] before weighting and summing.
        auto *jobs = ggml_reshape_3d(c, down, s.hidden, n, s.used);
        down = ggml_cont(c, ggml_permute(c, jobs, 0, 2, 1, 3));
    }
    auto *weighted = ggml_mul(c, down, ggml_reshape_3d(c, weights, 1, s.used, n));
    auto slot = [&](int j) {
        return ggml_view_2d(c, weighted, s.hidden, n, weighted->nb[2], j * weighted->nb[1]);
    };
    auto *routed = slot(0);
    for (int j = 1; j < s.used; ++j)
        routed = ggml_add(c, routed, slot(j));
    return ggml_add(c, routed, shared_expert());
}
void Plan::build() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    if (!mem.kv_ssd) mask = make_mask(0);
    if (!s.swa.empty())
        swa_mask = make_mask(s.window);
    auto *x = token_rows(target.get("token_embd.weight"));
    Tensor *next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if (pass == Pass::Prefill && mem.metal_batch && n > mem.metal_batch.chunk_rows)
        x = grouped_prefill(x, nullptr);
    else
#endif
    for (int i = 0; i < s.layers; ++i) {
        if (auto *f = mem.layers[i].feature) {
            if (!captured_features.empty()) captured_features[i] = x;
            else expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
        }
        auto *a = next_norm ? next_norm : norm(x, weight(i, "attn_norm.weight"));
        next_norm = nullptr;
        a = s.recurrent[i] ? linear(i, a) : attention(i, a);
        auto *post = weight(i, model.architecture.ffn_norm);
#ifdef QWENEDGE_HAS_METAL
        if (pass == Pass::Verify && model.resident_backbone && devices.gpu && !mem.host_buffer &&
            ggml_is_contiguous(x) && ggml_is_contiguous(a) && post->type == GGML_TYPE_F32) {
            auto *scale =
                i + 1 == s.layers ? model.get("output_norm.weight") : weight(i + 1, "attn_norm.weight");
            if (scale->type == GGML_TYPE_F32) {
                Tensor *post_norm;
                auto *node = metal_add_norm(c, x, a, post, s.eps, x, post_norm);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                auto *branch = ffn(i, post_norm);
                node = metal_add_norm(c, x, branch, scale, s.eps, x, next_norm);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
                continue;
            }
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        auto *next_scale = i + 1 == s.layers ? model.get("output_norm.weight") : weight(i + 1, "attn_norm.weight");
        if (pass == Pass::Verify &&
            devices.gpu && !mem.host_buffer && !split && model.gpu_moe &&
            supports_round_norm(s.hidden) && post->type == GGML_TYPE_F32 && next_scale->type == GGML_TYPE_F32) {
            Tensor *post_norm, *shared = nullptr, *scalar = nullptr, *packed = nullptr;
            const bool prequant = n <= 8;
            auto *node = round_add_norm(c, x, a, post, nullptr, nullptr, s.eps, x, post_norm, prequant ? &packed : nullptr);
            if (packed) ggml_q8.emplace(post_norm, packed);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            auto *routed = ffn(i, post_norm, &shared, &scalar);
            node = round_add_norm(c, x, routed, next_scale, shared, scalar, s.eps, x, next_norm, prequant ? &packed : nullptr);
            if (packed) ggml_q8.emplace(next_norm, packed);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            continue;
        }
#endif
        x = ggml_add(c, x, a);
        x = ggml_add(c, x, ffn(i, norm(x, post)));
    }
    x = next_norm ? next_norm : norm(x, model.get("output_norm.weight"));
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
    if (pass == Pass::Prefill || pass == Pass::WarmPrefill)
        x = ggml_view_2d(c, x, s.hidden, 1, x->nb[1], (x->ne[1] - 1) * x->nb[1]);
    if (pass == Pass::Propose || pass == Pass::ProposeScored)
        x = ggml_view_2d(c, x, s.hidden, n - 1, x->nb[1], x->nb[1]);
    auto *logits = mm(target.output_weight(), x);
#ifdef QWENEDGE_HAS_CUDA
    select_proposal_tiles(logits);
#endif
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    if (devices.gpu &&
#ifdef QWENEDGE_HAS_CUDA
        !mem.sample_target &&
#endif
        (pass == Pass::Verify || pass == Pass::Propose || pass == Pass::ProposeScored ||
         (pass == Pass::Prefill && mem.proposal_tiles)) &&
        (target.dense_plane_weights.contains(target.output_weight()) ||
         (target.output_weight()->buffer && !ggml_backend_buffer_is_host(target.output_weight()->buffer)))) {
        if (auto *result = draft_top(c, logits, pass == Pass::ProposeScored, picks, confidence)) {
#ifdef QWENEDGE_HAS_METAL
            auto *partial = result->src[0];
#else
            auto *partial = result->src[1];
#endif
            ggml_backend_sched_set_tensor_backend(sched, partial, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
#ifdef QWENEDGE_HAS_METAL
            if (mem.proposal_tiles && (pass == Pass::Verify || pass == Pass::Prefill)) {
                const int num_tiles = int((logits->ne[0] + 255) / 256);
                if (auto *sel = metal_select_tiles(c, partial, num_tiles, int(logits->ne[1]),
                                                   int(mem.proposal_tiles->ne[0]))) {
                    ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
                    expand(ggml_cpy(c, sel, mem.proposal_tiles));
                }
            }
#endif
            ggml_set_output(result);
            expand(result);
            if (mem.sample_target) {
                picks = logits;
                ggml_set_output(picks);
            }
            expand(picks);
            if (confidence) expand(confidence);
            return;
        }
    }
#endif
    picks = mem.sample_target ? logits : ggml_argmax(c, logits);
    ggml_set_output(picks);
    expand(picks);
    if (pass == Pass::ProposeScored) {
        auto *probs = ggml_soft_max(c, logits);
        auto *by_token = ggml_reshape_3d(c, probs, 1, logits->ne[0], n - 1);
        confidence = ggml_get_rows(c, by_token, ggml_reshape_2d(c, picks, 1, n - 1));
        ggml_set_output(confidence);
        expand(confidence);
    }
}
void Plan::inject(bool compacted) {
    if (model.architecture.dflash2() && !direct_features && !compacted) seed_rows = input(GGML_TYPE_I32, n);
    std::vector<Tensor *> views;
    for (int layer : s.taps) {
        if (direct_features) {
            auto *feature = direct_features->at(layer);
            if (!feature) throw std::runtime_error("DFlash target feature missing");
            views.push_back(feature);
        } else {
            auto *f = source->layers.at(layer).feature;
            if (!f) throw std::runtime_error("DFlash target feature missing");
            views.push_back(seed_rows ? ggml_get_rows(c, f, seed_rows) : ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0));
        }
    }
    Tensor *joined = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (target.resident_backbone || model.architecture.dflash2()) &&
        views.size() >= 2 && views.size() <= 8) {
        joined = metal_features(c, views.data(), views.size());
        ggml_backend_sched_set_tensor_backend(sched, joined, devices.fast());
    } else
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && views.size() >= 2 && views.size() <= 8 &&
        target.resident_backbone) {
        joined = join_features(c, views.data(), int(views.size()));
        ggml_backend_sched_set_tensor_backend(sched, joined, devices.fast());
    } else
#endif
        for (auto *row : views) joined = joined ? ggml_concat(c, joined, row, 0) : row;
    if (!joined)
        throw std::runtime_error("Empty DFlash feature list");
    auto *fused = norm(mm(model.get("fc.weight"), joined), model.get("enc.output_norm.weight"));
    for (int i = 0; i < s.layers; ++i) {
        auto project_kv = [&](const char *name) {
            return ggml_reshape_3d(c, project(i, name, fused), s.head_dim, s.kv_heads, n);
        };
        cache(mem.layers[i].k, rope(norm(project_kv("attn_k.weight"), weight(i, "attn_k_norm.weight"))));
        cache(mem.layers[i].v, project_kv("attn_v.weight"));
    }
}
Tensor *Plan::mtp(Tensor *conditioning) {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    auto lookup = [&](const char *name) {
        return model.find("blk." + std::to_string(s.first_layer) + ".nextn." + name);
    };
    auto *emb = lookup("embed_tokens.weight");
    auto *x = token_rows(emb ? emb : target.get("token_embd.weight"));
    auto *h = conditioning ? conditioning : (pass == Pass::MtpNext ? mem.chain : mem.pending);
    const int hidden = s.hidden * s.hc;
    Tensor *seed_src = source ? source->final_hidden : nullptr;
    if (pass == Pass::MtpSeed && n > 8) {
        seed_rows = input(GGML_TYPE_I32, n);
        if (devices.gpu && !mem.host_buffer)
            ggml_backend_sched_set_tensor_backend(sched, seed_rows, devices.fast());
        seed_src = ggml_get_rows(c, source->final_hidden, seed_rows);
    }
    if (pass == Pass::MtpSeed && n > 1) {
        auto *previous = ggml_view_2d(c, seed_src, hidden, n - 1, hidden * sizeof(float), 0);
        h = ggml_concat(c, h, previous, 1);
    }
    x = norm(x, weight(0, "nextn.enorm.weight"));
    h = ggml_reshape_3d(c, h, s.hidden, s.hc, n);
    h = norm(h, ggml_reshape_2d(c, weight(0, "nextn.hnorm.weight"), s.hidden, s.hc));
    x = ggml_repeat_4d(c, ggml_reshape_3d(c, x, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    auto *xh = ggml_concat(c, x, h, 0);
    if (s.hc > 1 && n > 8) {
        auto *flat = project(0, "nextn.eh_proj.weight", ggml_reshape_2d(c, xh, 2 * s.hidden, s.hc * n));
        x = ggml_reshape_3d(c, flat, s.hidden, s.hc, n);
    } else {
        x = project(0, "nextn.eh_proj.weight", xh);
    }
    if (s.hc == 1)
        x = ggml_reshape_2d(c, x, s.hidden, n);
    Tensor *injection = nullptr;
    auto *a = s.hc > 1 ? mix(x, 0, "hc_attn", &injection) : norm(x, weight(0, "attn_norm.weight"));
    if (pass == Pass::MtpSeed) {
        auto *k = rope(norm(ggml_reshape_3d(c, project(0, "attn_k.weight", a), s.head_dim, s.kv_heads, n),
                            weight(0, "attn_k_norm.weight")));
        auto *v = ggml_reshape_3d(c, project(0, "attn_v.weight", a), s.head_dim, s.kv_heads, n);
        if (mem.kv_ssd && mem.layers[0].pooled_index_keys) {
            store_index_keys(0, a);
            const bool allow_mb = !mem.host_buffer && n <= kQsaMaxDecodeRows;
            expand(mem.kv_ssd->write_only(c, sched, devices, s.first_layer, k, v, positions, allow_mb));
        } else {
            if (mem.layers[0].qsa_scales) cache_q8(0, k, v);
            else {
                cache(mem.layers[0].k, k);
                cache(mem.layers[0].v, v);
            }
            if (mem.layers[0].index_keys) store_index_keys(0, a);
        }
        auto *carry = ggml_view_1d(c, seed_src, hidden, size_t(n - 1) * hidden * sizeof(float));
        expand(ggml_cpy(c, carry, mem.pending));
        return nullptr;
    }
    if (!(mem.kv_ssd && mem.layers[0].pooled_index_keys) &&
        !(mem.layers[0].index_keys && window > s.index_budget))
        mask = make_mask(0);
    if (s.hc > 1) {
        x = combine(x, attention(0, a), injection);
        auto *f = mix(x, 0, "hc_ffn", &injection);
        Tensor *next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && !split && !active_rows && n <= 8 &&
            s.hidden == 2048 && s.hc == 4 && s.used == 8 && ggml_is_contiguous(x)) {
            Tensor *s_down = nullptr, *s_gate = nullptr;
            auto *routed = ffn(0, f, &s_down, &s_gate);
            if (routed && s_down && s_gate && routed->op == GGML_OP_CUSTOM &&
                routed->op_params[6] == SM_EXPERT_SUM) {
                auto *next_gamma = ggml_reshape_2d(c, weight(0, "nextn.hc_head_norm.weight"), s.hidden, s.hc);
                auto *node = metal_expert_hc_combine(c, x, routed->src[0], routed->src[1], s_down, s_gate,
                                                     injection, next_gamma, s.eps, x, next_norm);
                ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            } else {
                x = combine(x, ffn(0, f), injection);
            }
        } else
#endif
        {
            x = combine(x, ffn(0, f), injection);
        }
        if (!conditioning) expand(ggml_cpy(c, x, mem.chain));
        auto *head_h = mix(x, 0, "nextn.hc_head", nullptr, next_norm);
        picks = nullptr;
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && n == 1 && !target.mtp_full_vocab) {
            auto *vec = ggml_reshape_1d(c, head_h, s.hidden);
            auto *sub = source ? source->proposal_tiles : nullptr;
            picks = sub ? metal_mtp_subset_pick(c, target.output_weight(), vec, sub)
                        : metal_mtp_pick(c, target.output_weight(), vec);
            if (picks) {
                ggml_backend_sched_set_tensor_backend(sched, picks->src[0], devices.fast());
                ggml_backend_sched_set_tensor_backend(sched, picks, devices.fast());
            }
        }
#endif
        if (!picks) picks = qwen4_pick(head_h);
        ggml_set_output(picks);
        expand(picks);
        return x;
    }
    x = ggml_add(c, x, attention(0, a));
    x = ggml_add(c, x, ffn(0, norm(x, weight(0, "post_attention_norm.weight"))));
    auto *norm_w = lookup("shared_head_norm.weight");
    h = norm(x, norm_w ? norm_w : target.get("output_norm.weight"));
    if (!conditioning) expand(ggml_cpy(c, h, mem.chain));
    auto *head = lookup("shared_head_head.weight");
    if (!head) head = target.output_weight();
    picks = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !target.mtp_full_vocab) {
        auto *sub = (source && n == 1 && head == target.output_weight()) ? source->proposal_tiles : nullptr;
        picks = sub ? metal_mtp_subset_pick(c, head, ggml_reshape_1d(c, h, s.hidden), sub) : nullptr;
        if (!picks)
            picks = metal_mtp_pick(c, head, h);
    }
    if (picks) {
        ggml_backend_sched_set_tensor_backend(sched, picks->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, picks, devices.fast());
    } else
#endif
    {
        Tensor *logits = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        auto *tiles = source ? source->proposal_tiles : nullptr;
        if (tiles && dense_q6_weight(head) && head->ne[0] == 2048 && n == 1) {
            auto *packed = round_quantize(c, h);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
            logits = vocabulary_subset(c, head, packed, tiles, target.mtp_tile_width);
            ggml_backend_sched_set_tensor_backend(sched, logits, devices.fast());
        }
        const bool subset = logits != nullptr;
#endif
        if (!logits) logits = mm(head, h);
#ifdef QWENEDGE_HAS_CUDA
        Tensor *unused = nullptr;
        if (mem.sampler && mem.sampler->rejection) {
            picks = cuda_sample_mtp(c, logits, sampling_input(), mem.sampler->probabilities,
                                    subset ? tiles : nullptr, target.mtp_tile_width);
            ggml_backend_sched_set_tensor_backend(sched, picks, devices.fast());
            ggml_set_output(picks);
            expand(picks);
            return h;
        }
        auto *selected = devices.gpu ? draft_top(c, logits, false, picks, unused) : nullptr;
        if (selected) {
            ggml_backend_sched_set_tensor_backend(sched, selected->src[0], devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        } else
#endif
            picks = ggml_argmax(c, logits);
#ifdef QWENEDGE_HAS_CUDA
        if (subset) {
            picks = vocabulary_token(c, picks, tiles, target.mtp_tile_width);
            ggml_backend_sched_set_tensor_backend(sched, picks, devices.fast());
        }
#endif
    }
    ggml_set_output(picks);
    expand(picks);
    return h;
}
#ifdef QWENEDGE_HAS_METAL
bool Plan::prepare_replay() {
    if (!indirect)
        return false;
    sm_plan_bind(indirect.get(), true);
    struct Unbind {
        ~Unbind() { sm_plan_bind(nullptr, false); }
    } unbind;
    if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS ||
        !sm_plan_ready(indirect.get())) {
        indirect.reset();
        return false;
    }
    return true;
}
#endif
void Plan::fill_round_control(int *dst, int pos, int back, std::span<const int> tokens) const {
    for (int j = 0; j < n; ++j) dst[j] = pos + j;
    std::copy_n(tokens.data(), n, dst + n);
    dst[2 * n] = back;
#ifdef QWENEDGE_HAS_CUDA
    if (record_control) {
        dst[2 * n + 1] = mem.update_rows;
        dst[2 * n + 2] = mem.read_half;
        dst[2 * n + 3] = back;
    }
    if (tree_verification) {
        std::memcpy(dst + 2 * n + 4, mem.tree_result.rows, n * sizeof(DFlashTreeRow));
        for (int j = 0; j < n; ++j) {
            dst[j] = pos + mem.tree_result.rows[j].depth;
            dst[4 * n + 4 + j] = pos + j;
        }
    }
#endif
}
static void gather_embeddings(const Tensor *source, std::span<const int> tokens, std::vector<char> &values,
                              int32_t *indices = nullptr) {
    const size_t stride = source->nb[1];
    values.resize(tokens.size()*stride);
    for (size_t j = 0; j < tokens.size(); ++j) {
        if (tokens[j] < 0 || tokens[j] >= source->ne[1])
            throw std::runtime_error("Host embedding token out of range");
        std::memcpy(values.data()+j*stride, static_cast<const char *>(source->data)+size_t(tokens[j])*stride, stride);
        if (indices) indices[j] = int32_t(j);
    }
}
void Runner::prefetch_inputs(int pos, std::span<const int> tokens) {
    advise_ple(pos, tokens);
#ifdef QWENEDGE_HAS_METAL
    auto *table = target.host_token_embedding;
    if (memory.metal_batch && table && ggml_is_contiguous(table) && tokens.size() >= 256) {
        memory.embedding_tokens.assign(tokens.begin(), tokens.end());
        memory.pending_embeddings = std::async(std::launch::async, [table, batch = memory.embedding_tokens] {
            std::vector<char> values;
            gather_embeddings(table, batch, values);
            return values;
        });
    }
#endif
}
std::vector<int> Plan::run(int pos, int back, std::span<const int> tokens, std::vector<float> *scores,
                           const std::function<void()> &after_hash, int seed_offset) {

    if (split)
        split->prepare();
    struct QsaMailboxGuard {
        QsaSsdStore *ssd = nullptr;
        QsaMailboxGuard(QsaSsdStore *s) : ssd(s) {
            if (ssd) ssd->prepare_mailbox();
        }
        void finish() {
            if (ssd) {
                auto *s = ssd;
                ssd = nullptr;
                s->finish_mailbox();
            }
        }
        ~QsaMailboxGuard() {
            if (ssd) {
                try { ssd->finish_mailbox(); } catch (...) {}
            }
        }
    };
    const bool use_qsa_mb = mem.kv_ssd && !mem.host_buffer &&
                            pass != Pass::Prefill && pass != Pass::WarmPrefill &&
                            n <= kQsaMaxDecodeRows;
    QsaMailboxGuard qsa_mb(use_qsa_mb ? mem.kv_ssd.get() : nullptr);

    if (embedding_rows) {
        if (tokens.size()!=size_t(n)) throw std::runtime_error("Host embedding token count mismatch");
        bool prefetched = false;
#ifdef QWENEDGE_HAS_METAL
        const bool streamed = pass == Pass::Prefill && mem.metal_batch;
        if (streamed && mem.pending_embeddings.valid()) {
            auto values = mem.pending_embeddings.get();
            if (std::equal(tokens.begin(), tokens.end(), mem.embedding_tokens.begin(), mem.embedding_tokens.end()) &&
                values.size() == ggml_nbytes(embedding_rows)) {
                embedding_values = std::move(values);
                std::iota(position_values.begin(), position_values.begin()+n, 0);
                prefetched = true;
            }
            mem.embedding_tokens.clear();
        }
#endif
        if (!prefetched) gather_embeddings(embedding_source, tokens, embedding_values, position_values.data());
        ggml_backend_tensor_set(embedding_rows,embedding_values.data(),0,embedding_values.size());
#ifdef QWENEDGE_HAS_METAL
        // The upload above is synchronous. Free this group before scheduling
        // the next one, even when the prefill plan stays cached.
        if (streamed) std::vector<char>().swap(embedding_values);
#endif
        ggml_backend_tensor_set(embedding_indices,position_values.data(),0,size_t(n)*sizeof(int));
    }
#ifdef QWENEDGE_HAS_CUDA
    if (sampling_control)
        ggml_backend_tensor_set(sampling_control, &mem.sampler->input, 0, sizeof(SampleInput));
#endif
    if (tree_config) {
        auto request = mem.tree_request;
        const int vocabulary = model.number("dflash2.vocab_size");
        auto &p = request.selector;
        p.vocabulary = vocabulary;
#ifdef QWENEDGE_HAS_METAL
        p.shards = sm_dflash_selector_shards();
#else
        p.shards = 32;
#endif
        p.leading = dflash_subset ? DFlashVocabulary::leading : vocabulary;
        p.trailing = dflash_subset ? DFlashVocabulary::trailing : vocabulary;
        p.columns = p.stride = p.leading + vocabulary - p.trailing;
        p.anchor = uint32_t(tokens.front());
        request.tree.anchor = p.anchor;
        request.tree.softcap = model.real("dflash2.logit_softcap", 0);
        ggml_backend_tensor_set(tree_config, &request, 0, sizeof(request));
    }
    if (tree_rows && !tree_rows->view_src) {
        ggml_backend_tensor_set(tree_rows, mem.tree_result.rows, 0, n * sizeof(DFlashTreeRow));
        if (physical_positions->buffer) {
            std::vector<int> physical(n); std::iota(physical.begin(), physical.end(), pos);
            ggml_backend_tensor_set(physical_positions, physical.data(), 0, n * sizeof(int));
        }
    }
    if (tree_commit_control) {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        if (tree_commit_table && !tree_commit_descriptors.empty()) {
            ggml_backend_tensor_set(tree_commit_table, tree_commit_descriptors.data(), 0,
                                    tree_commit_descriptors.size() * sizeof(uint32_t));
#ifdef QWENEDGE_HAS_CUDA
            // Each cached plan owns its input allocation, including the table.
            tree_commit_descriptors.clear();
#endif
        }
        std::array<int, 4 + 2 * 8> values{pos, int(mem.tree_result.size), n, mem.read_half};
        std::copy(tokens.begin(), tokens.end(), values.begin() + 4);
#ifdef QWENEDGE_HAS_CUDA
        // Commit metadata, the path and its logical positions travel together.
        std::iota(values.begin() + 4 + n, values.begin() + 4 + 2 * n, pos);
#endif
        ggml_backend_tensor_set(tree_commit_control, values.data(), 0, ggml_nbytes(tree_commit_control));
#endif
    }
    if (hash_rows || ple_input || (tree_verification && ple_graph_lookup)) hash(pos, tokens, after_hash);
    else if (after_hash) after_hash();
    if (transfer_buffer) {
        const int control_count = int(ggml_nelements(control));
        int *host = static_cast<int *>(ggml_backend_buffer_get_base(transfer_buffer.get()));
        fill_round_control(host, pos, back, tokens);
        auto gpu = devices.fast();
        ggml_backend_tensor_set_async(gpu, control, host, 0, control_count * sizeof(int));
#ifdef QWENEDGE_HAS_CUDA
        std::future<void> ple_async;
        if (ple_graph_lookup && ple_needs_async_service(*ple_graph_lookup))
            ple_async = std::async(std::launch::async, [this] { service_ple_lookup(*ple_graph_lookup); });
#endif
        if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS) {
#ifdef QWENEDGE_HAS_CUDA
            if (ple_async.valid()) ple_async.wait();
#endif
            throw std::runtime_error("Native graph execution failed");
        }
        const size_t count = ggml_nelements(picks);
        int *result = host + control_count;
        ggml_backend_tensor_get_async(gpu, picks, result, 0, count * sizeof(int));
#ifdef QWENEDGE_HAS_CUDA
        if (ple_async.valid()) ple_async.get();
        else if (ple_graph_lookup) service_ple_lookup(*ple_graph_lookup);
#endif
        ggml_backend_synchronize(gpu);
#ifdef QWENEDGE_HAS_CUDA
        if (ple_graph_lookup) check_ple_lookup(*ple_graph_lookup);
#endif
        qsa_mb.finish();
        if (split) split->check();
        return {result, result + count};
    }
    if (control) {
        fill_round_control(position_values.data(), pos, back, tokens);
        if (tree_verification)
            for (int j = 0; j < n; ++j) position_values[j] = pos + mem.tree_result.rows[j].depth;
        ggml_backend_tensor_set(control, position_values.data(), 0, position_values.size() * sizeof(int));
    } else if (positions->buffer && (!tree_commit_control || positions->view_src != tree_commit_control)) {
        for (int j = 0; j < n; ++j) position_values[j] = pos + j;
        ggml_backend_tensor_set(positions, position_values.data(), 0, n * sizeof(int));
    }
    if (ids && ids->buffer && !control)
        ggml_backend_tensor_set(ids, tokens.data(), 0, n * sizeof(int));
    if (seed_rows && seed_rows->buffer) {
        for (int j = 0; j < n; ++j) position_values[j] = seed_offset + j;
        ggml_backend_tensor_set(seed_rows, position_values.data(), 0, n * sizeof(int));
    }
    if (snapshot && !control)
        ggml_backend_tensor_set(snapshot, &back, 0, sizeof(int));
    for (auto *dest : {mask, swa_mask}) {
        if (control || !dest || !dest->buffer || !(dest->flags & GGML_TENSOR_FLAG_INPUT))
            continue;
        for (int j = 0; j < n; ++j) {
            auto *row = mask_values.data() + size_t(j) * window;
            int first = dest == swa_mask && s.window > 0 ? std::max(0, pos + j + 1 - s.window) : 0;
            int last = pass == Pass::Propose || pass == Pass::ProposeScored ? pos + n : pos + j + 1;
            std::fill(row, row + first, ggml_fp16_t(0xfc00));
            std::fill(row + first, row + last, ggml_fp16_t(0));
            std::fill(row + last, row + window, ggml_fp16_t(0xfc00));
        }
        ggml_backend_tensor_set(dest, mask_values.data(), 0,
                                mask_values.size() * sizeof(mask_values[0]));
    }
#ifdef QWENEDGE_HAS_METAL
    if (mem.update_control) {
        const int values[] = {mem.update_rows, mem.read_half, back};
        ggml_backend_tensor_set(mem.update_control, values, 0, sizeof(values));
    }

    if (continuation) {
        const int zero[3]{};
        ggml_backend_tensor_set(continuation, zero, 0, sizeof(zero));
    }
    if (indirect && !sm_plan_ready(indirect.get()))
        prepare_replay();
    replayed = sm_plan_ready(indirect.get());
    sm_plan_bind(indirect.get(), false);
    struct Unbind {
        ~Unbind() { sm_plan_bind(nullptr, false); }
    } unbind;
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (ple_graph_lookup) {
        std::future<void> ple_async;
        if (ple_needs_async_service(*ple_graph_lookup))
            ple_async = std::async(std::launch::async, [this] { service_ple_lookup(*ple_graph_lookup); });
        if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS) {
            if (ple_async.valid()) ple_async.wait();
            throw std::runtime_error("Native graph execution failed");
        }
        if (ple_async.valid()) ple_async.get();
        else service_ple_lookup(*ple_graph_lookup);
        ggml_backend_sched_synchronize(sched);
        check_ple_lookup(*ple_graph_lookup);
    } else
#endif
    {
        // DFlash's committed-context update has the MTP seed's queue ordering:
        // the next proposal consumes its writes on this same backend.
        const bool async_seed = (pass == Pass::MtpSeed || (pass == Pass::Inject && model.architecture.dflash2()) ||
                                 pass == Pass::CommitTree) &&
                                n <= 8 && !picks && !confidence && !split && devices.gpu;
#ifdef QWENEDGE_HAS_METAL
        if (kv_event || kv_direct)
            mem.kv_ssd->start_metal(pos, n, kv_banks[0], kv_banks[1], kv_selection_width, pass == Pass::Verify, kv_grouped);
#endif
        const auto status = async_seed ? ggml_backend_sched_graph_compute_async(sched, graph)
                                       : ggml_backend_sched_graph_compute(sched, graph);
#ifdef QWENEDGE_HAS_METAL
        if (kv_event)
            mem.kv_ssd->finish_metal(status != GGML_STATUS_SUCCESS || sm_backend_failed(devices.fast()));
#endif
        if (status != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Native graph execution failed");
    }
#ifdef QWENEDGE_HAS_METAL

    if (devices.gpu && sm_backend_failed(devices.fast()))
        throw std::runtime_error("Metal command buffer failed; check the device working set and backend log");
    if (mem.update_control) {
        // A prefill materializes its final state. Verification writes records to the inactive half.
        mem.update_rows = pass == Pass::Verify ? n : 0;
        if (mem.update_rows) mem.read_half ^= 1;
    }
#endif
    qsa_mb.finish();
    if (split) split->check();
    std::vector<int> result;
    if (scores && confidence && picks->view_src && picks->view_src == confidence->view_src) {
        const size_t count = ggml_nelements(picks);
        result.resize(2 * count);
        ggml_backend_tensor_get(picks->view_src, result.data(), 0, result.size() * sizeof(int));
        scores->resize(count);
        std::memcpy(scores->data(), result.data() + count, count * sizeof(float));
        result.resize(count);
        return result;
    }
    if (picks && mem.sample_target && picks->type != GGML_TYPE_I32) {
        if (picks->type != GGML_TYPE_F32 || !ggml_is_contiguous(picks) ||
            picks->ne[0] != target.output_weight()->ne[1])
            throw std::runtime_error("Expected contiguous full-vocabulary target logits");
        mem.logits.resize(ggml_nelements(picks));
        ggml_backend_tensor_get(picks, mem.logits.data(), 0, ggml_nbytes(picks));
        return std::vector<int>(picks->ne[1], -1);
    }
    if (picks) {
        result.resize(ggml_nelements(picks));
        ggml_backend_tensor_get(picks, result.data(), 0, result.size() * sizeof(int));
    }
    if (scores && confidence) {
        scores->resize(ggml_nelements(confidence));
        ggml_backend_tensor_get(confidence, scores->data(), 0, scores->size() * sizeof(float));
    }
    return result;
}
Runner::Runner(Devices &d, Weights &m, Weights &t, int cap, int width, bool host_kv,
               const qwenedge_callbacks &cb, std::span<const int> taps, const Memory *src, Experts *ex,
               bool capture_final, int prefill_rows, bool growing, std::shared_ptr<QsaSsdStore> kv_ssd,
               bool measure_only, bool tree_verification, QsaKvFormat kv_format, bool capture,
               std::span<const uint8_t> host_layers)
    : devices(d), model(m), target(t), source(src), split(ex), capture_decode(capture), shape(m, src && !m.architecture.feature_draft()),
      memory(d, m, shape, cap, width, host_kv, taps, capture_final, cb, src != nullptr,
             prefill_rows, growing, std::move(kv_ssd), measure_only, tree_verification, kv_format, host_layers) {}
Runner::~Runner() {
    wait_ple_prefetch();
}
size_t Runner::measure_graph(Pass pass, int rows, Experts *ex, Runner *proposal) {
    std::optional<DraftContext> ctx;
    if (proposal) ctx.emplace(DraftContext{proposal->model, proposal->shape, proposal->memory});
    size_t bytes = 0;
    Plan plan(devices, model, target, shape, memory, source, ex, pass, rows, memory.capacity,
               ctx ? &*ctx : nullptr, &bytes, nullptr, capture_decode);
    return bytes;
}
void Runner::release_plans() {
    wait_ple_prefetch();
#ifdef QWENEDGE_HAS_METAL
    memory.prefetched_ple = {};
    memory.pending_embeddings = {};
    memory.embedding_tokens.clear();
#endif
    plans.clear();
    recycled_prefill_sched.reset();
    recycled_prefill_nodes = 0;
    bucket = 0;
}
void Runner::recycle_prefill_plans() {
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    for (auto it = plans.begin(); it != plans.end();) {
        if (it->first.first == Pass::Prefill && it->second) {
            int nodes = 0;
            Schedule s = it->second->detach_schedule(nodes);
            if (s && nodes > recycled_prefill_nodes) {
                recycled_prefill_sched = std::move(s);
                recycled_prefill_nodes = nodes;
            }
            it = plans.erase(it);
        } else {
            ++it;
        }
    }
}
void Runner::release_prefill_plans() {
    wait_ple_prefetch();
#ifdef QWENEDGE_HAS_METAL
    memory.prefetched_ple = {};
    memory.pending_embeddings = {};
    memory.embedding_tokens.clear();
#endif
    next_ple_tokens.clear();
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    recycled_prefill_sched.reset();
    recycled_prefill_nodes = 0;
    std::erase_if(plans, [&](const auto &entry) {
        const auto pass = entry.first.first;
        const bool draft_prefill = source && (pass == Pass::MtpSeed || pass == Pass::Inject) &&
                                   entry.first.second > source->slots;
        return pass == Pass::Prefill || draft_prefill ||
               pass == Pass::WarmPrefill;
    });
}
void Runner::reset() {
    decode_window_hint = 0;
    wait_ple_prefetch();
    next_ple_tokens.clear();
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    release_prefill_plans();
    if (bucket > std::max(1024, target.minimum_graph_window))
        release_plans();
    memory.reset();
}
void Runner::commit_mtp(Runner &draft, int accepted_rows) {
    auto *states = memory.final_hidden;
    auto *pending = draft.memory.pending;
    if (!states || !pending || accepted_rows < 1 || accepted_rows > states->ne[1])
        throw std::runtime_error("Invalid MTP conditioning row");
    auto row = *pending;
    row.buffer = states->buffer;
    row.data = static_cast<char *>(states->data) + (accepted_rows - 1) * states->nb[1];
    ggml_backend_tensor_copy_async(devices.fast(), devices.fast(), &row, pending);
}
std::vector<int> Runner::run(Pass p, int pos, int rollback, std::span<const int> ids,
                             std::vector<float> *scores, Runner *draft, int seed_offset) {

    if (ids.empty() || pos < 0 || size_t(pos) + ids.size() > size_t(memory.capacity) || rollback < 0 ||
        rollback >= memory.slots)
        throw std::runtime_error("Native block outside context bounds");
    const bool dense_prefix = p == Pass::Prefill &&
                              shape.index_budget > 0 && pos + int(ids.size()) <= shape.index_budget;
    const int hint = (!dense_prefix && (p == Pass::Prefill || (p == Pass::MtpSeed && ids.size() > 8)) && prefill_window_hint > 1024)
                         ? std::max(pos + int(ids.size()), std::min(memory.capacity, prefill_window_hint))
                         : 0;
    const bool decoding = p == Pass::Verify || p == Pass::VerifyTree || p == Pass::ProposeTree ||
                          p == Pass::ProposeTreeSubset || p == Pass::VerifyKnown || p == Pass::Propose ||
                          p == Pass::ProposeScored || p == Pass::Inject;
    const int end = std::max({pos + int(ids.size()), target.minimum_graph_window, hint,
                             decoding ? decode_window_hint : 0});
    int win = kv_window(memory.capacity, end);
#ifdef QWENEDGE_HAS_METAL
    if (p == Pass::Prefill && memory.metal_batch)
        win = kv_window(memory.capacity, pos + int(ids.size()));
#endif
    // A tree's accepted-path commit/injection may have fewer rows than its
    // verification at the same position. Near a KV bucket boundary this
    // must not discard the larger graph only to rebuild it next round.
    // Prefill and reset still reclaim their previous workspaces normally.
    const bool tree_decode = p == Pass::VerifyTree || p == Pass::CommitTree ||
        p == Pass::ProposeTree || p == Pass::ProposeTreeSubset ||
        (p == Pass::Inject && model.architecture.dflash2() && ids.size() <= 8);
    if (tree_decode)
        win = std::max(win, bucket);
    if (win != bucket) {
#ifdef QWENEDGE_HAS_METAL
        if (p == Pass::Prefill && memory.metal_batch &&
            plans.contains({p, int(ids.size())}))
            recycle_prefill_plans(); // also synchronizes before detaching the scheduler
        else
#endif
        if (devices.gpu) ggml_backend_synchronize(devices.fast());
        plans.clear();
        bucket = win;
    }
    if ((target.minimum_graph_window
#ifdef QWENEDGE_HAS_METAL
        || memory.metal_batch
#endif
        ) && !draft &&
        (p == Pass::Prefill || (p == Pass::MtpSeed && ids.size() > 8))) {
        // Prompts have arbitrary lengths. Keep only their current workspace,
        // leaving the fixed-width decoder graph alive for the next request.
        for (auto it = plans.begin(); it != plans.end();) {
            if (it->first.first == p && (p != Pass::MtpSeed || it->first.second > 8) &&
                it->first.second != int(ids.size())) {
                if (p == Pass::Prefill && it->second) {
                    int nodes = 0;
                    Schedule s = it->second->detach_schedule(nodes);
                    if (s && nodes > recycled_prefill_nodes) {
                        recycled_prefill_sched = std::move(s);
                        recycled_prefill_nodes = nodes;
                    }
                }
                it = plans.erase(it);
            } else ++it;
        }
    }
    const bool fused = draft && p == Pass::Verify;
    const Pass key = fused ? Pass::DraftVerify : p;
    // A script change switches head geometry. Keep one vocabulary arena per
    // row count; retaining both would make the decode memory estimate too low.
    if (model.architecture.dflash2() && (p == Pass::Propose || p == Pass::ProposeSubset ||
                                         p == Pass::ProposeTree || p == Pass::ProposeTreeSubset)) {
        const Pass other = p == Pass::Propose ? Pass::ProposeSubset : p == Pass::ProposeSubset ? Pass::Propose :
                           p == Pass::ProposeTree ? Pass::ProposeTreeSubset : Pass::ProposeTree;
        auto old = plans.find({other, int(ids.size())});
        if (old != plans.end()) {
            if (devices.gpu) ggml_backend_synchronize(devices.fast());
            plans.erase(old);
        }
    }
    PrefillShape layout;
#ifdef QWENEDGE_HAS_METAL
    if (p == Pass::Prefill && memory.metal_batch) {
        // Preserve the resident kernel's reduction order without allocating
        // the final prompt window on every earlier chunk.
        layout.dense_first = pos == 0 && shape.index_budget == 2048 && memory.metal_batch.chunk_rows >= 2048;
        layout.long_prompt = prefill_window_hint > 16384;
        // The two banks have to grow to the last bucket anyway. Give the
        // repeated groups a stable arena without widening the selection
        // window or reading any extra rows. The first dense group has a
        // different graph and keeps its own smaller banks.
        if (memory.kv_ssd && pos && layout.long_prompt && shape.index_budget > 0)
            layout.bank_rows = kv_window(memory.capacity, std::min(memory.capacity, prefill_window_hint));
        // A full last group may have exactly the same shape as an earlier
        // group but must retain all expert routes for Decode seeding.
        if (pos && layout.long_prompt && split && shape.layers > 0 &&
            model.architecture.graph == BlockGraph::HyperConnection &&
            int(ids.size()) == memory.metal_batch.group_rows)
            layout.final_layer_kv_only_prefix = split->can_skip_prefix_routes(shape.layers - 1);
        if (auto it = plans.find({key, int(ids.size())});
            it != plans.end() && it->second && !it->second->matches(layout))
            recycle_prefill_plans();
    }
#endif
    auto &plan = plans[{key, int(ids.size())}];
    if (!plan) {
        std::optional<DraftContext> ctx;
        if (draft) ctx.emplace(DraftContext{draft->model, draft->shape, draft->memory});
        Schedule reused;
        if (p == Pass::Prefill && !ctx && recycled_prefill_sched &&
            recycled_prefill_nodes >= graph_capacity(shape, nullptr, p, int(ids.size()), memory, bool(devices.gpu))) {
            reused = std::move(recycled_prefill_sched);
            recycled_prefill_nodes = 0;
        }
        plan = std::make_unique<Plan>(devices, model, target, shape, memory, source, split, p,
                                      int(ids.size()), win, ctx ? &*ctx : nullptr, nullptr, std::move(reused),
                                      capture_decode, layout);
        ++builds;
    }
    ++runs;
#ifdef QWENEDGE_HAS_CUDA
    const bool recorded = memory.update_control && (p == Pass::Verify || p == Pass::VerifyTree ||
                                                    p == Pass::VerifyKnown || p == Pass::Prefill);
    if (recorded && !plan->has_round_record_control()) {
        const int info[]{memory.update_rows, memory.read_half, rollback};
        ggml_backend_tensor_set(memory.update_control, info, 0, sizeof(info));
    }
#endif
    wait_ple_prefetch();
    std::function<void()> launch_next_ple;
    if (p == Pass::Prefill && !next_ple_tokens.empty()) {
        int np = next_ple_pos;
        std::vector<int> nt = std::move(next_ple_tokens);
        next_ple_tokens.clear();
        launch_next_ple = [this, np, nt = std::move(nt)]() {
            prefetch_inputs(np, nt);
        };
    }

    auto result = plan->run(pos, rollback, ids, scores, launch_next_ple, seed_offset);
#ifdef QWENEDGE_HAS_CUDA
    if (recorded) {
        memory.update_rows = p == Pass::Prefill ? 0 : int(ids.size());
        if (memory.update_rows) memory.read_half ^= 1;
    }
#endif
    replays += plan->replayed;
    return result;
}
} // namespace qwenedge::native
