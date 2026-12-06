#include "graph.hpp"
#include "runtime/env.hpp"
#ifdef SLAVE_HAS_METAL
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#include "execution_limits.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/moe/gpu_moe.hpp"
#ifdef SLAVE_HAS_CUDA
#include "backend/cuda/gdn_conv.hpp"
#include "backend/cuda/moe/router.hpp"
#include "backend/cuda/round.hpp"
#include "ggml-cuda.h"
extern "C" { GGML_BACKEND_API void slave_cuda_record_only(bool active); }
#endif
#if defined(SLAVE_HAS_METAL) || defined(SLAVE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

namespace slave::native {
Memory::Memory(Devices &d, const Weights &w, const Shape &s, int cap, int width, bool host_kv,
               std::span<const int> taps, bool capture_final, const slave_callbacks &cb, bool is_draft,
               int prefill_rows, bool growing)
    : fast_arena(arena((5 * size_t(s.layers) + 8) * ggml_tensor_overhead())),
      host_arena(arena((2 * size_t(s.layers) + 8) * ggml_tensor_overhead())), layers(s.layers), capacity(cap),
      slots(width + 1) {
    for (int i = 0; i < s.layers; ++i) {
        auto &l = layers[i];
        if (s.recurrent[i]) {
            auto *kernel = w.get("blk." + std::to_string(i) + ".ssm_conv1d.weight");
            l.conv = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                        (kernel->ne[0] - 1) * kernel->ne[1], slots);
            const int64_t state_size = int64_t(s.state_dim) * s.state_dim * s.v_groups;
#if defined(SLAVE_HAS_METAL) || defined(SLAVE_HAS_CUDA)
#ifdef SLAVE_HAS_CUDA
            const bool compact = s.hc == 4 && env_flag("SLAVE_Q4_GDN_RECORDS") && w.canonical_q6 &&
                kernel->ne[0] == 4 && kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel) &&
                s.k_groups > 0 && s.v_groups % s.k_groups == 0;
#else
            const bool compact = w.resident_backbone && !s.experts && s.hc == 1 && width > 1;
#endif
            if (compact && d.gpu && capture_final && width > 0 && width < 16 &&
                !host_kv && !cb.host_kv && !cb.place && !cb.keep && s.state_dim == 128) {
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
            bool on_cpu =
                d.gpu && (host_kv || (cb.host_kv && cb.host_kv(cb.user, i + s.first_layer, is_draft)));
            auto *a = on_cpu ? host_arena.get() : fast_arena.get();
            l.k = ggml_new_tensor_2d(a, GGML_TYPE_F16, s.kv_heads * s.head_dim, cap);
            l.v = ggml_dup_tensor(a, l.k);
            if (!s.ratios.empty() && (cap > s.index_budget || growing) &&
                s.ratios[i + s.first_layer] > 0) {
                int ratio = s.ratios[i + s.first_layer];
                l.index_keys =
                    ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, (cap + ratio - 1) / ratio * ratio);
#ifdef SLAVE_HAS_CUDA
                const char *pool = std::getenv("SLAVE_Q4_INDEX_POOL");
                if (d.gpu && !on_cpu && pool && std::atoi(pool) >= 2)
                    l.index_pooled = ggml_new_tensor_2d(a,GGML_TYPE_F32,s.index_dim,l.index_keys->ne[1]/ratio);
#endif
            }
        }
        if (i == s.ple_layer) {
            token_history.resize(cap);
            auto *kernel = w.get("blk." + std::to_string(i) + ".ple_conv1d.weight");
            l.ple = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32,
                                       (kernel->ne[0] - 1) * s.ngram * s.hc * s.hidden, slots);
        }
    }
    for (int i : taps) {
        if (i < 0 || i >= s.layers || layers[i].feature)
            throw std::runtime_error("Invalid DFlash target layer");
        layers[i].feature =
            ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden, std::min(std::max(prefill_rows, slots), cap));
    }
    if (capture_final)
        final_hidden =
            ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc, std::min(std::max(prefill_rows, slots), cap));
    if (capture_final && w.mtp_vocab_tiles) {
        proposal_tiles = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_I32, w.mtp_vocab_tiles);
        if (const char *history = std::getenv("SLAVE_MTP_COMMIT_TILES"))
            proposal_history = std::clamp(std::atoi(history), 0, slots);
        if (proposal_history)
            proposal_rows = ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_I32, w.mtp_vocab_tiles, slots);
    }
    if (s.first_layer) {
        pending = ggml_new_tensor_1d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc);
        chain = ggml_dup_tensor(fast_arena.get(), pending);
    }
    auto allocate = [](Arena &a, ggml_backend_t backend, Buffer &b) {
        if (!ggml_get_first_tensor(a.get()))
            return;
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
        copy(&prefix,to);
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &old = layers[i], &next = dst.layers[i];
        copy_prefix(old.k, next.k);
        copy_prefix(old.v, next.v);
        copy(old.conv, next.conv);
        copy(old.ple, next.ple);
        copy_prefix(old.index_keys, next.index_keys);
        copy(old.index_pooled,next.index_pooled);
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
        if (old.updates) copy(old.updates, next.updates);
        else
#endif
            copy(old.recurrent, next.recurrent);
    }
    copy(final_hidden, dst.final_hidden);
    copy(pending, dst.pending);
    copy(chain, dst.chain);
    copy(proposal_tiles, dst.proposal_tiles);
    copy(proposal_rows, dst.proposal_rows);
    if (!token_history.empty())
        std::copy_n(token_history.begin(), live_positions, dst.token_history.begin());
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
    copy(update_control, dst.update_control);
    dst.update_rows = update_rows;
    dst.read_half = read_half;
#endif
}
static int seed_tile_rows(const Shape &s, Pass pass, int rows) {
    const char *value = pass == Pass::MtpSeed && s.first_layer && s.hc > 1
        ? std::getenv("SLAVE_Q4_SEED_TILE") : nullptr;
    return value && std::atoi(value) > 0 ? std::min(rows,std::clamp(std::atoi(value),64,2048)) : rows;
}
static int graph_capacity(const Shape &shape, const DraftContext *draft, Pass pass, int rows) {
    const int draft_steps = draft && draft->shape.first_layer ? rows - 1 : 1;
    const int64_t layers = int64_t(shape.layers) + (draft ? int64_t(draft->shape.layers) * draft_steps : 0);
    const int per_layer = (shape.hc > 1 ? 240 : 160) + (pass == Pass::Verify ? 8 * rows : 0);
    const int tile = seed_tile_rows(shape,pass,rows);
    const int64_t nodes = 512 + layers * per_layer + (tile < rows ? int64_t((rows-1)/tile)*192 : 0);
    if (nodes > std::numeric_limits<int>::max())
        throw std::runtime_error("Model graph exceeds the backend node limit");
    return std::max(1024, int(nodes));
}
Plan::Plan(Devices &d, const Weights &m, const Weights &t, const Shape &shape, Memory &state,
           const Memory *src, Experts *ex, Pass p, int rows, int win, const DraftContext *draft)
    : devices(d), model(m), target(t), s(shape), mem(state), source(src), split(ex), pass(p), n(rows),
      window(win), max_nodes(graph_capacity(s, draft, p, rows)),
      arena_(arena(ggml_graph_overhead_custom(max_nodes, false) + max_nodes * ggml_tensor_overhead())),
      c(arena_.get()), graph(ggml_new_graph_custom(c, max_nodes, false)),
      owned_schedule(ggml_backend_sched_new(d.order.data(), nullptr, int(d.order.size()), max_nodes, false,
                                   false)), sched(owned_schedule.get()) {
    if (!sched)
        throw std::bad_alloc();
    if (draft) {
        bool pack_records = false;
#ifdef SLAVE_HAS_CUDA
        pack_records = devices.gpu && state.update_control && shape.hc > 1 &&
                       (p == Pass::Verify || p == Pass::VerifyKnown) && env_flag("SLAVE_Q4_ROUND_CONTROL");
#endif
        control = input(GGML_TYPE_I32, 2 * n + 1 + (pack_records ? 3 : 0));
        ggml_backend_sched_set_tensor_backend(sched, control, devices.fast());
        positions = ggml_view_1d(c, control, n, 0);
        ids = ggml_view_1d(c, control, n, n * sizeof(int));
        if (pack_records) record_control = ggml_view_1d(c, control, 3, (2 * n + 1) * sizeof(int));
    } else
        positions = input(GGML_TYPE_I32, n);
    if (p == Pass::MtpPropose && draft && draft->shape.first_layer) {
        mtp_propose(*draft);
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
        proposal.build();
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
        if (proposal.confidence) {
            active_rows = round_live(c, proposal.confidence);
            ggml_backend_sched_set_tensor_backend(sched, active_rows, devices.fast());
        }
#endif
        draft_ids = proposal.picks;
        auto *anchor = ggml_view_1d(c, ids, 1, 0);
        ids = ggml_concat(c, anchor, draft_ids, 0);
        captured_features.resize(s.layers);
        build();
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
    } else if (pass == Pass::Inject)
        inject();
    else if (s.first_layer) {
        const int tile = seed_tile_rows(s,pass,n);
        if (tile == n) {
            mtp();
        } else {
            auto *all_ids = input(GGML_TYPE_I32,n);
            auto *all_positions = positions;
            for (int offset=0; offset<rows; offset+=tile) {
                n = std::min(tile,rows-offset);
                ids = ggml_view_1d(c,all_ids,n,size_t(offset)*sizeof(int));
                positions = ggml_view_1d(c,all_positions,n,size_t(offset)*sizeof(int));
                mtp(nullptr,offset,offset+n == rows);
            }
            ids = all_ids;
            positions = all_positions;
            n = rows;
        }
    }
    else if (model.architecture.graph == BlockGraph::HyperConnection)
        qwen4();
    else
        build();
#ifdef SLAVE_HAS_CUDA
    const bool repeated = p == Pass::MtpPropose || (pass == Pass::Verify && rows > 1) ||
                          ((p == Pass::Propose || p == Pass::ProposeScored) && src && rows == src->slots);
    const bool decoded = p == Pass::MtpPropose || pass == Pass::Verify || p == Pass::Propose || p == Pass::ProposeScored;
    if (decoded && ((target.gpu_moe && !split) || (split && draft && draft->shape.first_layer)) &&
        devices.gpu && !mem.host_buffer)
        ggml_set_name(ggml_graph_node(graph, -1), repeated ? "slave.capture.decode" : "slave.uid.decode");
#endif
    if (!ggml_backend_sched_alloc_graph(sched, graph))
        throw std::runtime_error("Cannot allocate inference graph");
    if (split && ggml_backend_sched_get_n_splits(sched) == 1)
        split->link_prefetches(graph);
#ifdef SLAVE_HAS_CUDA
    if ((draft_ids || p == Pass::VerifyKnown) && control && ggml_backend_sched_get_n_splits(sched) == 1 &&
        ggml_backend_sched_get_tensor_backend(sched, picks) == devices.fast()) {
        const size_t bytes = ggml_nbytes(control) + ggml_nbytes(picks);
        transfer_buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), bytes));
    }
#endif
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && p == Pass::Verify && ggml_backend_sched_get_n_splits(sched) == 1 &&
        ggml_backend_sched_get_tensor_backend(sched, picks) == devices.fast())
        indirect = {sm_plan_create(), sm_plan_free};
#endif
    position_values.resize(control ? ggml_nelements(control) : n);
    // A fully sparse plan has its mask generated inside the graph.
    if (!control && ((mask && mask->buffer) || (swa_mask && swa_mask->buffer)))
        mask_values.resize(size_t(window) * n);
}
#ifdef SLAVE_HAS_CUDA
void Plan::select_proposal_tiles(Tensor *scores, int groups_per_tile) {
    if (mem.proposal_tiles && (pass == Pass::Verify || pass == Pass::Prefill)) {
        const bool commit = control && split && pass == Pass::Verify && mem.proposal_rows && n <= mem.slots;
        const int history = commit ? mem.proposal_history : 0;
        auto *dst = commit ? ggml_view_2d(c, mem.proposal_rows, mem.proposal_tiles->ne[0], n, mem.proposal_rows->nb[1], 0)
                           : mem.proposal_tiles;
        if (groups_per_tile > 0 && s.hc > 1 && scores->ne[0] % groups_per_tile == 0 &&
            scores->ne[0]/groups_per_tile <= 2048 && env_flag("SLAVE_Q4_FUSED_TILE_SORT")) {
            auto *sorted = select_partial_tiles(c,scores,dst,groups_per_tile,history);
            ggml_backend_sched_set_tensor_backend(sched,sorted,devices.fast());
            expand(sorted);
            return;
        }
        auto *peaks = groups_per_tile ? vocabulary_partial_peaks(c, scores, groups_per_tile, history)
                                      : vocabulary_peaks(c, scores, target.mtp_tile_width, history);
        ggml_backend_sched_set_tensor_backend(sched, peaks, devices.fast());
        auto *selected = ggml_argsort_top_k(c, peaks, mem.proposal_tiles->ne[0]);
        expand(ggml_cpy(c, selected, dst));
    }
}
#endif
Plan::Plan(Plan &owner, const DraftContext &draft)
    : devices(owner.devices), model(draft.model), target(owner.target), s(draft.shape),
      mem(draft.memory), source(&owner.mem), split(nullptr), pass(Pass::Propose),
      n(owner.n), window(owner.window), max_nodes(owner.max_nodes), c(owner.c), graph(owner.graph),
      sched(owner.sched), control(owner.control), ids(owner.ids), positions(owner.positions) {}

void Plan::mtp_propose(const DraftContext &draft) {
    // The draft head's KV appends are speculative. MtpSeed overwrites the
    // accepted positions with target conditioning before the following round.
    Tensor *token = ggml_view_1d(c, ids, 1, 0);
    Tensor *hidden = draft.memory.pending;
    for (int step = 0; step < n - 1; ++step) {
        Plan proposal(*this, draft);
        proposal.pass = step ? Pass::MtpNext : Pass::MtpFirst;
        proposal.n = 1;
        proposal.ids = token;
        proposal.positions = ggml_view_1d(c, positions, 1, size_t(step) * sizeof(int));
        hidden = proposal.mtp(hidden);
        token = proposal.picks;
        draft_ids = step ? ggml_concat(c, draft_ids, token, 0) : token;
    }
}
void Plan::mtp_verify(const DraftContext &draft) {
    mtp_propose(draft);
    ids = ggml_concat(c, ggml_view_1d(c, ids, 1, 0), draft_ids, 0);
    if (model.architecture.graph == BlockGraph::HyperConnection) qwen4();
    else build();
#ifdef SLAVE_HAS_CUDA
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
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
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
#ifdef SLAVE_HAS_CUDA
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
#ifdef SLAVE_HAS_CUDA
    if (auto it = model.router_words.find(w); it != model.router_words.end()) {
        auto *out = router_word_product(c, it->second, x);
        if (out->op == GGML_OP_MUL_MAT)
            ggml_backend_sched_set_tensor_backend(sched, out->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (model.q8_planes.contains(w)) {
        auto &a=ggml_q8[x];
        if (!a) {
            a=round_quantize(c,x);
            ggml_backend_sched_set_tensor_backend(sched,a,devices.fast());
        }
        auto *out=dense_q8_planes(c,w,a);
        ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
        return out;
    }
    if (model.q6_planes.contains(w) || (&model != &target && target.q6_planes.contains(w))) {
        auto *a=round_quantize(c,x);
        auto *node=dense_q6_planes(c,w,a);
        ggml_backend_sched_set_tensor_backend(sched,a,devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
        return node;
    }
    if (model.q8_panels.contains(w)) {
        auto *a=round_quantize(c,x);
        auto *node=dense_q8_panel(c,w,a);
        ggml_backend_sched_set_tensor_backend(sched,a,devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
        return node;
    }
    if (const char *setting = std::getenv("SLAVE_Q4_LINEAR_TILES"); setting && s.hc > 1 && target.canonical_q6 &&
        pass == Pass::Verify && w->ne[0] == 2048 && w->ne[1] < 65536 && x->ne[1] <= 4 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && dense_q6_weight(w)) {
        const int tiles = std::atoi(setting);
        if (tiles == 1 || tiles == 2 || tiles == 4) {
            auto &q = ggml_q8[x];
            if (!q) {
                q = round_quantize(c,x);
                ggml_backend_sched_set_tensor_backend(sched,q,devices.fast());
            }
            auto *out = dense_q6_streamed(c,w,q,tiles);
            ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
            return out;
        }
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
    const bool vocabulary = x->ne[1] == 1 && w->ne[1] >= 65536;
    const bool q4_small = s.hc > 1 && x->ne[1] >= 2 && std::getenv("SLAVE_Q4_SMALL_Q6");
    const bool canonical = target.canonical_q6 && (x->ne[1] >= 4 || vocabulary || q4_small);
    const bool share_q8 = s.hc > 1 && std::getenv("SLAVE_Q4_SHARE_Q8") && w->type == GGML_TYPE_Q8_0 &&
        (pass == Pass::Verify || pass == Pass::MtpFirst || pass == Pass::MtpNext || pass == Pass::MtpSeed) &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) && ggml_is_contiguous(w) && ggml_is_matrix(w);
    if (((canonical && dense_q6_weight(w)) || share_q8) && x->ne[1] <= 8 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->nb[1] % sizeof(float) == 0) {
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c,x);
            ggml_backend_sched_set_tensor_backend(sched,packed,devices.fast());
        }
        const bool small_q8 = share_q8 && x->ne[1] >= 2 && x->ne[1] <= 4 && w->ne[0] <= 8192 &&
            std::getenv("SLAVE_Q4_Q8_ROWS");
        auto *out = small_q8 ? dense_q8_rows(c, w, packed) : share_q8 ? round_q8_product(c, w, packed) :
            dense_standard(c,w,packed,pass == Pass::Verify ? active_rows : nullptr);
        ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
        return out;
    }
    if (auto q = ggml_q8.find(x); !canonical && q != ggml_q8.end() && supports_round_q8_product(w)) {
        auto *out = round_q8_product(c, w, q->second);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
    bool batched = w->type == GGML_TYPE_Q6_K && n < 5;
#ifdef SLAVE_HAS_CUDA
    if (s.hc > 1 && n <= 8 && w->type == GGML_TYPE_Q8_0 && env_flag("SLAVE_Q4_BATCH_Q8",true))
        batched = true;
#endif
#ifdef SLAVE_HAS_METAL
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
                const int first = qkv ? s.state_dim * (2*s.k_groups + s.v_groups) : s.v_groups;
                const int second = qkv ? s.state_dim*s.v_groups : s.v_groups;
                if (matrix->ne[1] != first + second)
                    throw std::runtime_error(std::string("Invalid merged projection ") + combined);
                auto &output = joint_outputs[{matrix,x}];
                if (!output) output = mm(matrix, x);
                const bool tail = part == "attn_gate.weight" || part == "ssm_alpha.weight";
                auto *view = ggml_view_2d(c, output, tail ? second : first, n, output->nb[1],
                                          tail ? first*sizeof(float) : 0);
                return contiguous && !ggml_is_contiguous(view) ? ggml_cont(c,view) : view;
            }
        }
    }
    auto *w = weight(i, name);
    const bool draft_group = s.hc > 1 && env_flag("SLAVE_Q4_MTP_GROUP") &&
                             (pass == Pass::MtpFirst || pass == Pass::MtpNext || pass == Pass::MtpSeed);
    if (pass == Pass::Verify || pass == Pass::Propose || pass == Pass::ProposeScored || pass == Pass::Inject || draft_group) {
        const auto &projections = (pass == Pass::Inject || pass == Pass::MtpSeed) ? model.kv_projections : model.projections;
        auto part = projections.find(w);
        if (part != projections.end()) {
            auto [group, offset] = part->second;
            auto &output = joint_outputs[{group, x}];
            if (!output) output = mm(group, x);
            auto *rows = ggml_view_2d(c, output, w->ne[1], n, output->nb[1], offset * sizeof(float));
            return !contiguous || ggml_is_contiguous(rows) ? rows : ggml_cont(c, rows);
        }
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
    auto *updated = ggml_set_rows(c, store, rows, positions);
    expand(updated);
    return ggml_view_3d(c, updated, s.head_dim, s.kv_heads, window,
                        ggml_row_size(store->type, s.head_dim), store->nb[1], 0);
}
Tensor *Plan::attention(int i, Tensor *x) {
    const bool gated = model.architecture.gated_query;
    bool packed_gate = false;
    int query_mode = 0;
#ifdef SLAVE_HAS_CUDA
    if (s.hc > 1 && devices.gpu && pass == Pass::Verify && n <= 4) {
        if (const char *mode=std::getenv("SLAVE_Q4_ATTN_QUERIES")) query_mode=std::clamp(std::atoi(mode),0,2);
        packed_gate = gated && env_flag("SLAVE_Q4_ATTN_GATE") && weight(i,"attn_output.weight")->type == GGML_TYPE_Q8_0;
    }
#endif
    auto *full = project(i, "attn_q.weight", x, !packed_gate);
    const size_t stride = s.head_dim * full->nb[0] * (gated ? 2 : 1);
    auto *q = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], 0);
    q = rope(norm(q, weight(i, "attn_q_norm.weight")));
    auto *k = ggml_reshape_3d(c, project(i, "attn_k.weight", x), s.head_dim, s.kv_heads, n);
    auto *v = ggml_reshape_3d(c, project(i, "attn_v.weight", x), s.head_dim, s.kv_heads, n);
    k = cache(mem.layers[i].k, rope(norm(k, weight(i, "attn_k_norm.weight"))));
    v = cache(mem.layers[i].v, v);
    auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    auto *allowed = !s.swa.empty() && s.swa[i] ? swa_mask : mask;
    if (mem.layers[i].index_keys)
        allowed = qsa(i, x);
    const bool cpu = mem.host_buffer && mem.layers[i].k->buffer == mem.host_buffer.get();
    auto *keys = perm(k), *values = perm(v);
    auto attend = [&](Tensor *query, Tensor *visible) {
        auto *result = ggml_flash_attn_ext(c, perm(query), keys, values, visible,
                                           1.f / std::sqrt(float(s.head_dim)), 0, 0);
        if (cpu)
            ggml_backend_sched_set_tensor_backend(sched, result, devices.cpu.get());
        return result;
    };
    Tensor *a = nullptr;
#ifdef SLAVE_HAS_CUDA
    if (independent_queries < 0 && pass == Pass::Verify && devices.gpu && model.gpu_moe)
        independent_queries = independent_query_group(window, s.head_dim, s.heads, s.kv_heads);
    if (query_mode == 2) independent_queries = n;
#endif
    if (pass == Pass::Verify && devices.gpu && !cpu && n > 1 && !mem.layers[i].index_keys &&
        ggml_is_contiguous(allowed) && independent_queries > 1) {
        // Schedule independent single-query sequences together. Each sequence
        // reads the same persistent KV addresses and has its own causal mask.
        auto broadcast_cache = [&](Tensor *t, int count) {
            auto *alias = ggml_view_tensor(c, t);
            alias->ne[3] = count;
            alias->nb[3] = 0;
            return alias;
        };
        for (int start = 0; start < n; start += independent_queries) {
            const int count = std::min(independent_queries, n - start);
            auto *qs = ggml_view_4d(c, q, s.head_dim, 1, s.heads, count,
                                    q->nb[1], q->nb[1], q->nb[2], start * q->nb[2]);
            auto *visible = ggml_view_4d(c, allowed, window, 1, 1, count, allowed->nb[1], allowed->nb[1],
                                         allowed->nb[1], start * allowed->nb[1]);
            auto *part = ggml_flash_attn_ext(c, qs, broadcast_cache(keys,count), broadcast_cache(values,count),
                                             visible, 1.f / std::sqrt(float(s.head_dim)), 0, 0);
            a = a ? ggml_concat(c,a,part,3) : part;
        }
    } else if (pass == Pass::Verify && devices.gpu && !cpu && n > 1 && query_mode != 1) {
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
#ifdef SLAVE_HAS_CUDA
    if (packed_gate && ggml_is_contiguous(a) && a->ne[0]%128==0 && full->nb[0]==sizeof(float)) {
        auto *w=weight(i,"attn_output.weight");
        auto *q8=attention_gate_q8(c,a,full,s.head_dim);
        auto *out=model.q8_planes.contains(w) ? dense_q8_planes(c,w,q8) : round_q8_product(c,w,q8);
        ggml_backend_sched_set_tensor_backend(sched,q8,devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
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
    Tensor *mixed;
    bool conv_normalized = false;
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && pass == Pass::Verify && slots == n && history == 3 && kernel->type == GGML_TYPE_F32 &&
        kernel->buffer && !ggml_backend_buffer_is_host(kernel->buffer) && qkv->nb[0] == sizeof(float)) {
        Tensor *saved;
        mixed = metal_conv4(c, qkv, kernel, state.conv, snapshot_index(), saved);
        ggml_backend_sched_set_tensor_backend(sched, mixed->view_src, devices.fast());
        auto *dest = ggml_view_2d(c, state.conv, 3 * channels, slots, state.conv->nb[1], 0);
        expand(ggml_cpy(c, saved, dest));
    } else
#endif
#ifdef SLAVE_HAS_CUDA
        if ((state.updates || model.gpu_moe || (split && (target.canonical_q6 || (s.hc > 1 && std::getenv("SLAVE_Q4_GDN"))))) &&
            pass == Pass::Verify && slots == n && devices.gpu && history == 3 &&
            kernel->type == GGML_TYPE_F32 && ggml_is_contiguous(kernel)) {
        conv_normalized = d == 128;
        mixed = gdn_conv4(c, qkv, kernel, state.conv, snapshot_index(), conv_normalized ? 2 * d * hk : 0, s.eps);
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
#ifdef SLAVE_HAS_METAL
    if (pass == Pass::Verify && devices.gpu && slots == n && d == 128 && s.hc == 1 &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && ggml_nelements(weight(i, "ssm_dt.bias")) == hv &&
        weight(i, "ssm_a")->type == GGML_TYPE_F32 && ggml_nelements(weight(i, "ssm_a")) == hv) {
        attn = metal_gdn128(c, normalize(view(hk, 0)), normalize(view(hk, d * hk)), view(hv, 2 * d * hk),
                           project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
                           weight(i, "ssm_dt.bias"), weight(i, "ssm_a"),
                           state.updates ? state.updates : state.recurrent,
                           state.updates ? mem.update_control : snapshot_index(), state.updates ? mem.slots : 0);
        ggml_backend_sched_set_tensor_backend(sched, attn, devices.fast());
    } else
#endif
#ifdef SLAVE_HAS_CUDA
    if (conv_normalized &&
        weight(i, "ssm_dt.bias")->type == GGML_TYPE_F32 && weight(i, "ssm_a")->type == GGML_TYPE_F32) {
        auto *y = gdn_step128(c, mixed, project(i, "ssm_alpha.weight", x, false), project(i, "ssm_beta.weight", x, false),
                              weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), state.updates ? state.updates : state.recurrent,
                              state.updates ? (record_control ? record_control : mem.update_control) : snapshot,
                              active_rows, state.updates ? mem.slots : 0);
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
#ifdef SLAVE_HAS_CUDA
    if (state.updates) {
        GGML_ASSERT(slots == 1);
        initial = gdn_restore128(c,state.updates,record_control ? record_control : mem.update_control,hv,mem.slots);
        ggml_backend_sched_set_tensor_backend(sched,initial,devices.fast());
    } else
#endif
#ifdef SLAVE_HAS_METAL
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
    auto *gate_proj = project(i, "attn_gate.weight", x, !conv_normalized);
    auto *z = ggml_view_3d(c, gate_proj, d, hv, n, d * sizeof(float), gate_proj->nb[1], 0);
#ifdef SLAVE_HAS_CUDA
    auto *scale = weight(i, "ssm_norm.weight");
    if (conv_normalized && scale->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float)) {
        auto *w = weight(i,"ssm_out.weight");
        const bool pack = s.hc > 1 && env_flag("SLAVE_Q4_GDN_PACK") && w->type == GGML_TYPE_Q8_0 &&
                          w->buffer && !ggml_backend_buffer_is_host(w->buffer) && ggml_is_contiguous(w) &&
                          !model.q8_panels.contains(w);
        auto *out = gdn_gate_norm(c, attn, z, scale, s.eps, s.hc > 1, pack);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        if (pack) {
            auto *projection = model.q8_planes.contains(w) ? dense_q8_planes(c,w,out) : round_q8_product(c,w,out);
            ggml_backend_sched_set_tensor_backend(sched,projection,devices.fast());
            return projection;
        }
        return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
    }
#endif
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && pass == Pass::Verify && s.hc == 1 &&
        weight(i, "ssm_norm.weight")->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float) &&
        ggml_is_contiguous(attn)) {
        auto *out = metal_gate_norm(c, attn, z, weight(i, "ssm_norm.weight"), s.eps);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
    }
#endif
    auto *output_gate = s.hc > 1 ? ggml_sigmoid(c, z) : ggml_silu(c, z);
    auto *out = ggml_mul(c, norm(attn, weight(i, "ssm_norm.weight")), output_gate);
    return project(i, "ssm_out.weight", ggml_reshape_2d(c, out, d * hv, n));
}
Tensor *Plan::ffn(int i, Tensor *x, Tensor **shared, Tensor **shared_gate, Tensor *residual, Tensor *hc_gate) {
    const bool q4_mtp = s.hc > 1 && (pass == Pass::MtpFirst || pass == Pass::MtpNext);
    auto pair = [&](const char *gate_name, const char *up_name) -> Tensor * {
        if (pass != Pass::Verify && pass != Pass::Propose && pass != Pass::ProposeScored &&
            !(q4_mtp && env_flag("SLAVE_Q4_MTP_GROUP"))) return nullptr;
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
#ifdef SLAVE_HAS_CUDA
    // Both projections consume the same four normalized verification states.
    // The first group drives real routing and the second only proposes prefetches.
    if (split && n == 4 && pass == Pass::Verify && !predict_before_attention && devices.gpu &&
        std::getenv("SLAVE_PAIRED_ROUTER") && !std::getenv("SLAVE_PREDICTION_NORM") &&
        !std::getenv("SLAVE_SHARED_PREDICTION") && i + split->prediction_distance() < s.layers &&
        split->predicts(i + split->prediction_distance()) && x->type == GGML_TYPE_F32 &&
        x->ne[0] == 2048 && ggml_is_matrix(x) && ggml_is_contiguous(x)) {
        auto first = model.projections.find(weight(i, "ffn_gate_inp.weight"));
        auto second = model.projections.find(weight(i + split->prediction_distance(), "ffn_gate_inp.weight"));
        if (first != model.projections.end() && second != model.projections.end()) {
            auto *a = first->second.matrix, *b = second->second.matrix;
            if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && a->ne[1] == 257 && b->ne[1] == 257 &&
                a->buffer && b->buffer && !ggml_backend_buffer_is_host(a->buffer) && !ggml_backend_buffer_is_host(b->buffer)) {
                auto *pair = router_projection_four(c, a, x, b);
                ggml_backend_sched_set_tensor_backend(sched, pair, devices.fast());
                joint_outputs[{a,x}] = ggml_view_2d(c, pair, 257, 4, pair->nb[1], 0);
                joint_outputs[{b,x}] = ggml_view_2d(c, pair, 257, 4, pair->nb[1], 257 * sizeof(float));
            }
        }
    }
#endif
    auto *logits = project(i, "ffn_gate_inp.weight", x, false);
    Tensor *expert, *weights;
#ifdef SLAVE_HAS_CUDA
    if (((pass == Pass::Verify && (model.resident_backbone || split)) ||
         (q4_mtp && env_flag("SLAVE_Q4_MTP_ROUTE"))) && devices.gpu && supports_fused_route(logits, s.used)) {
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
    }
    auto shared_expert = [&](bool keep_parts = false) {
        Tensor *down = nullptr;
        auto *joined = pair("ffn_gate_shexp.weight", "ffn_up_shexp.weight");
#ifdef SLAVE_HAS_CUDA
        auto *dw = weight(i, "ffn_down_shexp.weight");
        const bool fuse_split = split && pass == Pass::Verify && std::getenv("SLAVE_FUSE_SHARED");
        const bool q4_shared = split && s.hc > 1 && pass == Pass::Verify && env_flag("SLAVE_Q4_SHARED_PACK") &&
            dw->type == GGML_TYPE_Q8_0 && dw->buffer && !ggml_backend_buffer_is_host(dw->buffer) &&
            ggml_is_contiguous(dw) && ggml_is_matrix(dw) && dw->ne[0] % 32 == 0;
        const char *shared_kernel = s.hc > 1 && devices.gpu && n <= 4 &&
            (pass == Pass::Verify || q4_mtp) ? std::getenv("SLAVE_Q4_SHARED_KERNEL") : nullptr;
        if (shared_kernel && std::atoi(shared_kernel) > 0 && dw->type == GGML_TYPE_Q8_0 &&
            dw->ne[0] == 512 && dw->buffer && !ggml_backend_buffer_is_host(dw->buffer)) {
            auto *gw = weight(i, "ffn_gate_shexp.weight"), *uw = weight(i, "ffn_up_shexp.weight");
            if (gw->type == GGML_TYPE_Q8_0 && uw->type == gw->type && ggml_are_same_shape(gw,uw) &&
                gw->ne[0] == 2048 && gw->ne[1] == 512 && ggml_is_matrix(gw) &&
                ggml_is_contiguous(gw) && ggml_is_contiguous(uw) && gw->buffer && uw->buffer &&
                !ggml_backend_buffer_is_host(gw->buffer) && !ggml_backend_buffer_is_host(uw->buffer)) {
                auto &input = ggml_q8[x];
                if (!input) {
                    input = round_quantize(c,x);
                    ggml_backend_sched_set_tensor_backend(sched,input,devices.fast());
                }
                auto *mid = shared_q8_hidden(c,gw,uw,input,std::atoi(shared_kernel) == 2);
                ggml_backend_sched_set_tensor_backend(sched,mid,devices.fast());
                if (mid->type == GGML_TYPE_F32) {
                    mid = round_quantize(c,mid);
                    ggml_backend_sched_set_tensor_backend(sched,mid,devices.fast());
                }
                down = model.q8_planes.contains(dw) ? dense_q8_planes(c,dw,mid) : round_q8_product(c,dw,mid);
                ggml_backend_sched_set_tensor_backend(sched,down,devices.fast());
            }
        }
        if (!down && joined && devices.gpu && n <= 8 && joined->ne[0] == 2 * dw->ne[0] &&
            (q4_shared || (((!split && model.gpu_moe) || fuse_split) && supports_round_q8_product(dw)))) {
            auto *q = round_swiglu_q8(c, joined);
            ggml_backend_sched_set_tensor_backend(sched,q,devices.fast());
            down = model.q8_planes.contains(dw) ? dense_q8_planes(c,dw,q) :
                target.canonical_q6 && (n == 8 || (fuse_split && n >= 4)) && dense_q6_weight(dw)
                       ? dense_standard(c,dw,q,active_rows) : round_q8_product(c,dw,q);
            ggml_backend_sched_set_tensor_backend(sched,down,devices.fast());
        }
#endif
        if (!down) {
            auto *mid = joined ? ggml_swiglu(c, joined)
                               : ggml_swiglu_split(c, project(i, "ffn_gate_shexp.weight", x), project(i, "ffn_up_shexp.weight", x));
            down = project(i, "ffn_down_shexp.weight", mid);
        }
        auto *scalar = project(i, "ffn_gate_inp_shexp.weight", x, !keep_parts);
        if (keep_parts) {
            *shared = down;
            *shared_gate = scalar;
            return static_cast<Tensor *>(nullptr);
        }
        return ggml_mul(c, down, ggml_sigmoid(c, scalar));
    };
    // During preparation, exercise only the shared GPU expert when the routed
    // weights live on the host. Residency and CPU expert workers belong to the real session.
    if (pass == Pass::WarmPrefill && ggml_backend_buffer_is_host(weight(i, routed_names.gate)->buffer))
        return shared_expert();
    if (split) {
        Tensor *predicted = nullptr, *staged = nullptr;
        Tensor *early_shared = nullptr;
        const int future = i + split->prediction_distance();
        const char *shared_prediction = std::getenv("SLAVE_SHARED_PREDICTION");
        if (residual && !hc_gate && shared_prediction && !predict_before_attention && pass == Pass::Verify &&
            future < s.layers && split->predicts(future)) {
            // Dispatch the current routed experts before computing the shared branch.
            // That branch can now refine the next layer's prefetch while the CPU and
            // resident expert stream are still computing the exact current result.
            auto *routed = split->begin_predicted(c,i,x,expert,weights,nullptr,nullptr);
            ggml_backend_sched_set_tensor_backend(sched,routed,devices.fast());
            expand(routed);
            auto *shared_result = shared_expert();
            expand(shared_result);
            auto *estimate = std::atoi(shared_prediction) == 2 ? residual : ggml_add(c,residual,shared_result);
            estimate = norm(estimate,weight(future,model.architecture.ffn_norm));
            auto *scores = project(future,"ffn_gate_inp.weight",estimate);
            if (auto *adjusted = split->calibrate(c,i,logits,scores,ids,expert); adjusted != scores) {
                scores = adjusted;
                ggml_backend_sched_set_tensor_backend(sched,scores,devices.fast());
            }
            auto *routes = split->ranks_predictions(n) ? scores : ggml_argsort_top_k(c,scores,s.used);
            auto *copy = split->prefetch_before_attention(c,future,routes);
            ggml_backend_sched_set_tensor_backend(sched,copy,devices.fast());
            expand(copy);
            return split->finish(c,routed,shared_result);
        }
        if (pass == Pass::Verify && !predict_before_attention && future < s.layers && split->predicts(future)) {
            staged = split->stage(c, i, x, expert, weights);
            if (staged) {
                ggml_backend_sched_set_tensor_backend(sched, staged, devices.fast());
                expand(staged);
            }
            Tensor *estimate = x;
            const char *option = hc_gate ? std::getenv("SLAVE_Q4_ROUTE_MIX") : nullptr;
            const int mode = option ? std::atoi(option) : 0;
            if (mode >= 1 && mode <= 4) {
                // Before the current routed FFN completes, all four branches
                // after attention are already known. Project them with the next
                // layer's normalization and mixing weights for prefetch only.
                auto *branches = residual;
                if (mode == 2 || mode == 4) {
                    early_shared = shared_expert();
                    expand(early_shared);
                    branches = combine(branches,early_shared,hc_gate);
                }
                if (mode <= 2) estimate = mix(branches,future,"hc_ffn",nullptr);
                else {
                    auto *gamma = ggml_reshape_2d(c,weight(future,"hc_ffn_norm.weight"),s.hidden,s.hc);
                    auto *normalized = norm(branches,gamma);
                    auto *by_feature = ggml_cont(c,ggml_permute(c,normalized,1,0,2,3));
                    estimate = ggml_reshape_2d(c,ggml_mean(c,by_feature),s.hidden,n);
                }
            } else if (residual && !hc_gate && std::getenv("SLAVE_PREDICTION_NORM"))
                estimate = norm(residual, weight(future, model.architecture.ffn_norm));
            auto *prediction = project(future, "ffn_gate_inp.weight", estimate);
            if (auto *adjusted = split->calibrate(c, i, logits, prediction, ids,expert); adjusted != prediction) {
                prediction = adjusted;
                ggml_backend_sched_set_tensor_backend(sched, prediction, devices.fast());
            }
            predicted = split->ranks_predictions(n) ? prediction : ggml_argsort_top_k(c, prediction, s.used);
            if (!early_shared && staged && std::getenv("SLAVE_EARLY_SHARED")) {
                early_shared = shared_expert();
                expand(early_shared);
            }
        }
        auto *routed = split->begin_predicted(c, i, x, expert, weights, predicted, staged);
        ggml_backend_sched_set_tensor_backend(sched, routed, devices.fast());
        expand(routed);
        auto *output = split->finish(c, routed, early_shared ? early_shared : shared_expert());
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
#ifdef SLAVE_HAS_CUDA
    if (q4_mtp && model.mtp_cache) {
        expert = model.mtp_cache->gather(c, expert, gate_w, up_w, down_w);
        ggml_backend_sched_set_tensor_backend(sched, expert, devices.fast());
    }
#endif
    auto gpu_quant = [](Tensor *w) {
        return ggml_is_quantized(w->type) && w->buffer && !ggml_backend_buffer_is_host(w->buffer);
    };
#ifdef SLAVE_HAS_CUDA
    if (q4_mtp && devices.gpu && n == 1 && s.used == 8 && env_flag("SLAVE_Q4_MTP_EXPERT") &&
        gate_w->type == GGML_TYPE_Q4_K && up_w->type == GGML_TYPE_Q4_K && down_w->type == GGML_TYPE_Q4_K &&
        gate_w->ne[0] == 2048 && gate_w->ne[1] == 512 && ggml_are_same_shape(gate_w, up_w) &&
        down_w->ne[0] == 512 && down_w->ne[1] == 2048 && down_w->ne[2] == gate_w->ne[2] &&
        gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w) && ggml_is_contiguous(gate_w) &&
        ggml_is_contiguous(up_w) && ggml_is_contiguous(down_w)) {
        auto *packed = round_quantize(c, x);
        auto *out = draft_q4_experts(c, gate_w, up_w, down_w, packed, expert, weights, shared_expert());
        for (auto *node : {packed, out->src[0], out}) ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return out;
    }
#endif
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && pass == Pass::Verify && gpu_quant(gate_w) && gpu_quant(up_w) && gpu_quant(down_w)) {
        if (active_rows)
            expert = metal_live_ids(c, expert, active_rows);
        auto *mid = metal_gate_up(c, gate_w, up_w, x, expert, active_rows);
        if (!mid) {
            auto *in = ggml_reshape_3d(c, x, s.hidden, 1, n);
            mid = ggml_swiglu_split(c, ggml_mul_mat_id(c, gate_w, in, expert),
                                    ggml_mul_mat_id(c, up_w, in, expert));
        }
        auto *result = metal_expert_sum(c, ggml_mul_mat_id(c, down_w, mid, expert), weights, shared_expert(),
                                        active_rows);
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
    auto *down_expert = expert;
#ifdef SLAVE_HAS_CUDA
    if (q4_mtp && model.mtp_cache) {
        down_expert = model.mtp_cache->down_ids(c, expert, mid);
        ggml_backend_sched_set_tensor_backend(sched, down_expert, devices.fast());
    }
#endif
    auto *down = ggml_mul_mat_id(c, down_w, mid, down_expert);
    if (single_column) {
        // Restore contiguous [hidden, slot, token] before weighting and summing.
        auto *jobs = ggml_reshape_3d(c, down, s.hidden, n, s.used);
        down = ggml_cont(c, ggml_permute(c, jobs, 0, 2, 1, 3));
    }
#ifdef SLAVE_HAS_CUDA
    if (q4_mtp && devices.gpu && n == 1 && s.used == 8 && env_flag("SLAVE_Q4_MTP_SUM") &&
        ggml_is_contiguous(down) && ggml_is_contiguous(weights) && down->type == GGML_TYPE_F32 &&
        weights->type == GGML_TYPE_F32) {
        auto *out = routed_sum8(c, down, weights, shared_expert());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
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
    mask = make_mask(0);
    if (!s.swa.empty())
        swa_mask = make_mask(s.window);
    auto *x = token_rows(target.get("token_embd.weight"));
    Tensor *next_norm = nullptr;
    predict_before_attention = split && pass == Pass::Verify && split->predicts_before_attention();
    for (int i = 0; i < s.layers; ++i) {
        if (auto *f = mem.layers[i].feature) {
            if (!captured_features.empty()) captured_features[i] = x;
            else expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
        }
        if (predict_before_attention && split->predicts(i)) {
            auto *estimate = norm(x, weight(i, model.architecture.ffn_norm));
            auto *scores = project(i, "ffn_gate_inp.weight", estimate);
            auto *routes = split->ranks_predictions(n) ? scores : ggml_argsort_top_k(c, scores, s.used);
            auto *pending = split->prefetch_before_attention(c, i, routes);
            ggml_backend_sched_set_tensor_backend(sched, pending, devices.fast());
            expand(pending);
        }
        auto *a = next_norm ? next_norm : norm(x, weight(i, "attn_norm.weight"));
        next_norm = nullptr;
        a = s.recurrent[i] ? linear(i, a) : attention(i, a);
        auto *post = weight(i, model.architecture.ffn_norm);
#ifdef SLAVE_HAS_METAL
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
#ifdef SLAVE_HAS_CUDA
        auto *next_scale = i + 1 == s.layers ? model.get("output_norm.weight") : weight(i + 1, "attn_norm.weight");
        const bool fuse_offload = split && std::getenv("SLAVE_OFFLOAD_FUSED_NORM");
        if (pass == Pass::Verify &&
            devices.gpu && !mem.host_buffer && ((!split && model.gpu_moe) || fuse_offload) &&
            supports_round_norm(s.hidden) && post->type == GGML_TYPE_F32 && next_scale->type == GGML_TYPE_F32) {
            Tensor *post_norm, *shared = nullptr, *scalar = nullptr, *packed = nullptr;
            const bool prequant = n <= 8;
            auto *node = round_add_norm(c, x, a, post, nullptr, nullptr, s.eps, x, post_norm, prequant ? &packed : nullptr);
            if (packed) ggml_q8.emplace(post_norm, packed);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            auto *routed = fuse_offload ? ffn(i, post_norm, nullptr, nullptr, x) :
                                         ffn(i, post_norm, &shared, &scalar);
            node = round_add_norm(c, x, routed, next_scale, shared, scalar, s.eps, x, next_norm, prequant ? &packed : nullptr);
            if (packed) ggml_q8.emplace(next_norm, packed);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            continue;
        }
#endif
        x = ggml_add(c, x, a);
        x = ggml_add(c, x, ffn(i, norm(x, post), nullptr, nullptr, x));
    }
    x = next_norm ? next_norm : norm(x, model.get("output_norm.weight"));
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
    if (pass == Pass::Prefill || pass == Pass::WarmPrefill)
        x = ggml_view_2d(c, x, s.hidden, 1, x->nb[1], (n - 1) * x->nb[1]);
    if (pass == Pass::Propose || pass == Pass::ProposeScored)
        x = ggml_view_2d(c, x, s.hidden, n - 1, x->nb[1], x->nb[1]);
    auto *logits = mm(target.output_weight(), x);
#ifdef SLAVE_HAS_CUDA
    select_proposal_tiles(logits);
#endif
#if defined(SLAVE_HAS_CUDA) || defined(SLAVE_HAS_METAL)
    if (devices.gpu && (pass == Pass::Verify || pass == Pass::Propose || pass == Pass::ProposeScored) &&
        target.output_weight()->buffer && !ggml_backend_buffer_is_host(target.output_weight()->buffer)) {
        if (auto *result = draft_top(c, logits, pass == Pass::ProposeScored, picks, confidence)) {
#ifdef SLAVE_HAS_METAL
            auto *partial = result->src[0];
#else
            auto *partial = result->src[1];
#endif
            ggml_backend_sched_set_tensor_backend(sched, partial, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
            ggml_set_output(result);
            expand(result);
            expand(picks);
            if (confidence) expand(confidence);
            return;
        }
    }
#endif
    picks = ggml_argmax(c, logits);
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
void Plan::inject() {
    std::vector<Tensor *> views;
    for (int layer : s.taps) {
        if (direct_features) {
            auto *feature = direct_features->at(layer);
            if (!feature) throw std::runtime_error("DFlash target feature missing");
            views.push_back(feature);
        } else {
            auto *f = source->layers.at(layer).feature;
            if (!f) throw std::runtime_error("DFlash target feature missing");
            views.push_back(ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0));
        }
    }
    Tensor *joined = nullptr;
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && target.resident_backbone && views.size() >= 2 && views.size() <= 8) {
        joined = metal_features(c, views.data(), views.size());
        ggml_backend_sched_set_tensor_backend(sched, joined, devices.fast());
    } else
#endif
#ifdef SLAVE_HAS_CUDA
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
Tensor *Plan::mtp(Tensor *conditioning, int seed_offset, bool carry_last) {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    auto lookup = [&](const char *name) {
        return model.find("blk." + std::to_string(s.first_layer) + ".nextn." + name);
    };
    auto *emb = lookup("embed_tokens.weight");
    auto *x = token_rows(emb ? emb : target.get("token_embd.weight"));
    auto *h = conditioning ? conditioning : (pass == Pass::MtpNext ? mem.chain : mem.pending);
    const int hidden = s.hidden * s.hc;
    if (pass == Pass::MtpSeed && seed_offset > 0) {
        h = ggml_view_2d(c,source->final_hidden,hidden,n,size_t(hidden)*sizeof(float),
                         size_t(seed_offset-1)*hidden*sizeof(float));
    } else if (pass == Pass::MtpSeed && n > 1) {
        auto *previous = ggml_view_2d(c, source->final_hidden, hidden, n - 1, hidden * sizeof(float), 0);
        h = ggml_concat(c, h, previous, 1);
    }
    x = norm(x, weight(0, "nextn.enorm.weight"));
    h = ggml_reshape_3d(c, h, s.hidden, s.hc, n);
    h = norm(h, ggml_reshape_2d(c, weight(0, "nextn.hnorm.weight"), s.hidden, s.hc));
    x = ggml_repeat_4d(c, ggml_reshape_3d(c, x, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    x = project(0, "nextn.eh_proj.weight", ggml_concat(c, x, h, 0));
    if (s.hc == 1)
        x = ggml_reshape_2d(c, x, s.hidden, n);
    Tensor *injection = nullptr;
    auto *a = s.hc > 1 ? mix(x, 0, "hc_attn", &injection) : norm(x, weight(0, "attn_norm.weight"));
    if (pass == Pass::MtpSeed) {
        auto *k = ggml_reshape_3d(c, project(0, "attn_k.weight", a), s.head_dim, s.kv_heads, n);
        cache(mem.layers[0].k, rope(norm(k, weight(0, "attn_k_norm.weight"))));
        cache(mem.layers[0].v, project(0, "attn_v.weight", a));
        if (mem.layers[0].index_keys) store_index_keys(0,a);
        if (carry_last) {
            auto *carry = ggml_view_1d(c,source->final_hidden,hidden,size_t(seed_offset+n-1)*hidden*sizeof(float));
            expand(ggml_cpy(c,carry,mem.pending));
        }
        return nullptr;
    }
    mask = make_mask(0);
    if (s.hc > 1) {
        x = combine(x, attention(0, a), injection);
        auto *f = mix(x, 0, "hc_ffn", &injection);
        x = combine(x, ffn(0, f), injection);
        if (!conditioning) expand(ggml_cpy(c, x, mem.chain));
        picks = qwen4_pick(mix(x, 0, "nextn.hc_head", nullptr));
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
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && (picks = metal_mtp_pick(c, head, h))) {
        ggml_backend_sched_set_tensor_backend(sched, picks->src[0], devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, picks, devices.fast());
    } else
#endif
    {
        Tensor *logits = nullptr;
#ifdef SLAVE_HAS_CUDA
        auto *tiles = source ? source->proposal_tiles : nullptr;
        if (tiles && dense_q6_weight(head) && head->ne[0] == 2048 && n == 1) {
            auto *packed = round_quantize(c, h);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
            logits = vocabulary_subset(c, head, packed, tiles, target.mtp_tile_width, target.q6_planes.contains(head));
            ggml_backend_sched_set_tensor_backend(sched, logits, devices.fast());
        }
        const bool subset = logits != nullptr;
#endif
        if (!logits) logits = mm(head, h);
#ifdef SLAVE_HAS_CUDA
        Tensor *unused = nullptr;
        auto *selected = devices.gpu ? draft_top(c, logits, false, picks, unused) : nullptr;
        if (selected) {
            ggml_backend_sched_set_tensor_backend(sched, selected->src[0], devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        } else
#endif
            picks = ggml_argmax(c, logits);
#ifdef SLAVE_HAS_CUDA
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
bool Plan::prepare_replay() {
#ifdef SLAVE_HAS_CUDA
    if (!draft_ids || !picks || ggml_backend_sched_get_n_splits(sched) != 1 ||
        ggml_backend_sched_get_tensor_backend(sched, picks) != devices.fast()) return false;
    struct Record {
        Record() { slave_cuda_record_only(true); }
        ~Record() { slave_cuda_record_only(false); }
    } recording;
    return ggml_backend_sched_graph_compute_async(sched, graph) == GGML_STATUS_SUCCESS;
#elif defined(SLAVE_HAS_METAL)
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
#else
    return false;
#endif
}
void Plan::fill_round_control(int *dst, int pos, int back, std::span<const int> tokens) const {
    for (int j=0; j<n; ++j) dst[j] = pos + j;
    std::copy_n(tokens.data(), n, dst+n);
    dst[2*n] = back;
#ifdef SLAVE_HAS_CUDA
    if (record_control) {
        dst[2*n+1] = mem.update_rows;
        dst[2*n+2] = mem.read_half;
        dst[2*n+3] = back;
    }
#endif
}
std::vector<int> Plan::run(int pos, int back, std::span<const int> tokens, std::vector<float> *scores) {
    if (split)
        split->prepare();
    if (hash_rows || ple_input) hash(pos, tokens);
    if (transfer_buffer) {
        const int control_count = int(ggml_nelements(control));
        int *host = static_cast<int *>(ggml_backend_buffer_get_base(transfer_buffer.get()));
        fill_round_control(host,pos,back,tokens);
        auto gpu = devices.fast();
        ggml_backend_tensor_set_async(gpu, control, host, 0, control_count * sizeof(int));
        if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Native graph execution failed");
        const size_t count = ggml_nelements(picks);
        int *result = host + control_count;
        ggml_backend_tensor_get_async(gpu, picks, result, 0, count * sizeof(int));
        ggml_backend_synchronize(gpu);
        if (split) split->check();
        return {result, result + count};
    }
    if (control) {
        fill_round_control(position_values.data(),pos,back,tokens);
        ggml_backend_tensor_set(control, position_values.data(), 0, position_values.size() * sizeof(int));
    } else if (positions->buffer) {
        for (int j = 0; j < n; ++j) position_values[j] = pos + j;
        ggml_backend_tensor_set(positions, position_values.data(), 0, n * sizeof(int));
    }
    if (ids && !control)
        ggml_backend_tensor_set(ids, tokens.data(), 0, n * sizeof(int));
    if (snapshot && !control)
        ggml_backend_tensor_set(snapshot, &back, 0, sizeof(int));
    for (auto *dest : {mask, swa_mask}) {
        if (control || !dest || !dest->buffer)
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
#ifdef SLAVE_HAS_METAL
    if (mem.update_control) {
        const int values[] = {mem.update_rows, mem.read_half, back};
        ggml_backend_tensor_set(mem.update_control, values, 0, sizeof(values));
    }
    if (indirect && !sm_plan_ready(indirect.get()))
        prepare_replay();
    replayed = sm_plan_ready(indirect.get());
    sm_plan_bind(indirect.get(), false);
    struct Unbind {
        ~Unbind() { sm_plan_bind(nullptr, false); }
    } unbind;
#endif
    if (ggml_backend_sched_graph_compute(sched, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Native graph execution failed");
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && sm_backend_failed(devices.fast()))
        throw std::runtime_error("Metal command buffer failed; check the device working set and backend log");
    if (mem.update_control) {
        // A prefill materializes its final state. Verification writes records to the inactive half.
        mem.update_rows = pass == Pass::Verify ? n : 0;
        if (mem.update_rows) mem.read_half ^= 1;
    }
#endif
    if (split)
        split->check();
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
               const slave_callbacks &cb, std::span<const int> taps, const Memory *src, Experts *ex,
               bool capture_final, int prefill_rows, bool growing)
    : devices(d), model(m), target(t), source(src), split(ex), shape(m, src && !m.architecture.feature_draft()),
      memory(d, m, shape, cap, width, host_kv, taps, capture_final, cb, src != nullptr, prefill_rows, growing) {
#ifdef SLAVE_HAS_CUDA
    if (d.gpu && ex && width && !host_kv) {
        if (const char *limit = std::getenv("SLAVE_KEEP_GRAPH_WINDOWS"))
            keep_decode_window = std::clamp(std::atoi(limit), 0, cap);
    }
#endif
}
void Runner::finish_recording() {
    if (pending.plan.valid()) pending.plan.wait();
}
void Runner::release_plans() {
    finish_recording();
    pending = {};
    plans.clear();
    decode_windows.clear();
    bucket = 0;
}
void Runner::release_prefill_plans() {
    std::erase_if(plans,[](const auto &entry) {
        const auto pass = entry.first.first;
        return pass == Pass::Prefill || pass == Pass::MtpSeed || pass == Pass::WarmPrefill;
    });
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
    if (memory.proposal_rows) {
        auto tiles = *memory.proposal_tiles;
        tiles.buffer = memory.proposal_rows->buffer;
        tiles.data = static_cast<char *>(memory.proposal_rows->data) + (accepted_rows - 1) * memory.proposal_rows->nb[1];
        ggml_backend_tensor_copy_async(devices.fast(), devices.fast(), &tiles, memory.proposal_tiles);
    }
}
void Runner::start_recording(int pos, int rows, Runner &draft) {
    if (rows < 2 || pos + rows > memory.capacity) return;
    const int win = kv_window(memory.capacity, std::max({pos + rows, target.minimum_graph_window, request_verify_window}));
    if (win == bucket && plans.contains({Pass::DraftVerify,rows})) return;
    if (pending.plan.valid()) {
        if (win == pending.window && rows == pending.rows) return;
        // A callback can end a turn before its first verification. Reclaim that plan
        // before preparing a different capacity bucket or physical row count.
        pending.plan.wait();
        pending.plan = {};
    }
    try {
        if (!recording_devices) recording_devices = std::make_unique<Devices>(1, 1);
        pending.rows = rows;
        pending.window = win;
        pending.plan = std::async(std::launch::async, [this, &draft, rows, win] {
            DraftContext ctx{draft.model, draft.shape, draft.memory};
            auto plan = std::make_unique<Plan>(*recording_devices, model, target, shape, memory,
                                               source, split, Pass::Verify, rows, win, &ctx);
            plan->prepare_replay();
            return plan;
        });
    } catch (const std::exception &) {
        // When the optional stream or worker is unavailable, run() builds on demand.
    }
}
std::vector<int> Runner::run(Pass p, int pos, int rollback, std::span<const int> ids,
                             std::vector<float> *scores, Runner *draft) {
    if (ids.empty() || pos < 0 || size_t(pos) + ids.size() > size_t(memory.capacity) || rollback < 0 ||
        rollback >= memory.slots)
        throw std::runtime_error("Native block outside context bounds");
    const bool uses_verify_window = p == Pass::Verify || p == Pass::VerifyKnown || p == Pass::MtpPropose;
    const int end = std::max({pos + int(ids.size()), target.minimum_graph_window,
                              uses_verify_window ? request_verify_window : 0});
    const int win = kv_window(memory.capacity, end);
    if (win != bucket) {
        plans.clear();
        bucket = win;
    }
    if ((target.minimum_graph_window || keep_decode_window) && !draft && (p == Pass::Prefill || p == Pass::MtpSeed)) {
        // Prompts have arbitrary lengths. Keep only their current workspace,
        // leaving the fixed-width decoder graph alive for the next request.
        for (auto it = plans.begin(); it != plans.end();) {
            if (it->first.first == p && it->first.second != int(ids.size())) it = plans.erase(it);
            else ++it;
        }
    }
    const bool fused = draft && p == Pass::Verify;
    const Pass key = fused ? Pass::DraftVerify : p;
    // The plan owns its scheduler, GPU workspace and CUDA Graph identity.
    // Reuse the fixed-width decoder after a short prompt brings the KV window
    // back to 256. Arbitrary prefill lengths continue to use transient plans.
    const bool retain = draft && win <= keep_decode_window && int(ids.size()) == memory.slots;
    auto &plan = retain ? decode_windows[{key,win}] : plans[{key,int(ids.size())}];
    if (!plan && fused && pending.plan.valid() && pending.window == win && pending.rows == int(ids.size())) {
        try {
            plan = pending.plan.get();
        } catch (const std::exception &) {
            // The foreground scheduler can retry with its existing workspace.
        }
        if (plan) ++builds;
    }
    if (!plan) {
        std::optional<DraftContext> ctx;
        if (draft) ctx.emplace(DraftContext{draft->model, draft->shape, draft->memory});
        plan = std::make_unique<Plan>(devices, model, target, shape, memory, source, split, p,
                                      int(ids.size()), win, ctx ? &*ctx : nullptr);
        ++builds;
    }
    ++runs;
#ifdef SLAVE_HAS_CUDA
    const bool recorded = memory.update_control && (p == Pass::Verify || p == Pass::VerifyKnown || p == Pass::Prefill);
    if (recorded && !plan->has_round_record_control()) {
        const int info[]{memory.update_rows,memory.read_half,rollback};
        ggml_backend_tensor_set(memory.update_control,info,0,sizeof(info));
    }
#endif
    auto result = plan->run(pos, rollback, ids, scores);
#ifdef SLAVE_HAS_CUDA
    if (recorded) {
        memory.update_rows = p == Pass::Prefill ? 0 : int(ids.size());
        if (memory.update_rows) memory.read_half ^= 1;
    }
#endif
    replays += plan->replayed;
    return result;
}
} // namespace slave::native
