#include "graph.hpp"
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
               std::span<const int> taps, bool capture_final, const slave_callbacks &cb, bool is_draft)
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
#ifdef SLAVE_HAS_METAL
            if (d.gpu && capture_final && w.resident_backbone && !s.experts && width > 1 && width < 16 &&
                !host_kv && !cb.host_kv && !cb.place && !cb.keep && s.hc == 1 && s.state_dim == 128) {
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
            if (!s.ratios.empty() && cap > s.index_budget && s.ratios[i + s.first_layer] > 0) {
                int ratio = s.ratios[i + s.first_layer];
                l.index_keys =
                    ggml_new_tensor_2d(a, GGML_TYPE_F16, s.index_dim, (cap + ratio - 1) / ratio * ratio);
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
            ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden, std::min(prefill_chunk, cap));
    }
    if (capture_final)
        final_hidden =
            ggml_new_tensor_2d(fast_arena.get(), GGML_TYPE_F32, s.hidden * s.hc, std::min(prefill_chunk, cap));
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
static int graph_capacity(const Shape &shape, const DraftContext *draft, Pass pass, int rows) {
    const int draft_steps = draft && draft->shape.first_layer ? rows - 1 : 1;
    const int64_t layers = int64_t(shape.layers) + (draft ? int64_t(draft->shape.layers) * draft_steps : 0);
    const int per_layer = (shape.hc > 1 ? 240 : 160) + (pass == Pass::Verify ? 8 * rows : 0);
    const int64_t nodes = 512 + layers * per_layer;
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
        control = input(GGML_TYPE_I32, 2 * n + 1);
        ggml_backend_sched_set_tensor_backend(sched, control, devices.fast());
        positions = ggml_view_1d(c, control, n, 0);
        ids = ggml_view_1d(c, control, n, n * sizeof(int));
    } else
        positions = input(GGML_TYPE_I32, n);
    if (draft && draft->shape.first_layer) {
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
    else if (s.first_layer)
        mtp();
    else if (model.architecture.graph == BlockGraph::HyperConnection)
        qwen4();
    else
        build();
#ifdef SLAVE_HAS_CUDA
    const bool repeated = (p == Pass::Verify && rows > 1) ||
                          ((p == Pass::Propose || p == Pass::ProposeScored) && src && rows == src->slots);
    const bool decoded = p == Pass::Verify || p == Pass::Propose || p == Pass::ProposeScored;
    if (decoded && target.gpu_moe && devices.gpu && !split && !mem.host_buffer)
        ggml_set_name(ggml_graph_node(graph, -1), repeated ? "slave.capture.decode" : "slave.uid.decode");
#endif
    if (!ggml_backend_sched_alloc_graph(sched, graph))
        throw std::runtime_error("Cannot allocate inference graph");
#ifdef SLAVE_HAS_CUDA
    if (draft_ids && control && ggml_backend_sched_get_n_splits(sched) == 1 &&
        ggml_backend_sched_get_tensor_backend(sched, picks) == devices.fast()) {
        const size_t bytes = size_t(2 * n + 1 + ggml_nelements(picks)) * sizeof(int);
        transfer_buffer.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), bytes));
    }
#endif
#ifdef SLAVE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && p == Pass::Verify && ggml_backend_sched_get_n_splits(sched) == 1 &&
        ggml_backend_sched_get_tensor_backend(sched, picks) == devices.fast())
        indirect = {sm_plan_create(), sm_plan_free};
#endif
    position_values.resize(control ? 2 * n + 1 : n);
    // A fully sparse plan has its mask generated inside the graph.
    if (!control && ((mask && mask->buffer) || (swa_mask && swa_mask->buffer)))
        mask_values.resize(size_t(window) * n);
}
Plan::Plan(Plan &owner, const DraftContext &draft)
    : devices(owner.devices), model(draft.model), target(owner.target), s(draft.shape),
      mem(draft.memory), source(&owner.mem), split(nullptr), pass(Pass::Propose),
      n(owner.n), window(owner.window), max_nodes(owner.max_nodes), c(owner.c), graph(owner.graph),
      sched(owner.sched), control(owner.control), ids(owner.ids), positions(owner.positions) {}

void Plan::mtp_verify(const DraftContext &draft) {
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
    ids = ggml_concat(c, ggml_view_1d(c, ids, 1, 0), draft_ids, 0);
    build();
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
Tensor *Plan::mm(Tensor *w, Tensor *x) {
#ifdef SLAVE_HAS_CUDA
    const bool canonical = target.canonical_q6 && x->ne[1] >= 5;
    if (canonical && x->ne[1] <= 8 && dense_q6_weight(w) &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x)) {
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c,x);
            ggml_backend_sched_set_tensor_backend(sched,packed,devices.fast());
        }
        auto *out = dense_standard(c,w,packed,pass == Pass::Verify ? active_rows : nullptr);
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
#ifdef SLAVE_HAS_METAL
    // Four to eight verification rows fit in one SIMD matrix tile. This
    // shares each decoded K-quant weight across the whole candidate prefix.
    if (n >= 4 && n <= 8 && !s.experts &&
        (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K || w->type == GGML_TYPE_Q6_K))
        batched = true;
#endif
    if (pass == Pass::Verify && devices.gpu && (split || !batched) && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_is_matrix(w) && ggml_is_matrix(x) && x->ne[1] == n) {
        // Broadcast the weights over independent vectors. A token keeps the
        // same dot-product reduction when the proposal prefix changes length.
        auto *vectors = ggml_reshape_3d(c, ggml_is_contiguous(x) ? x : ggml_cont(c, x), x->ne[0], 1, n);
        return ggml_reshape_2d(c, ggml_mul_mat(c, w, vectors), w->ne[1], n);
    }
    return ggml_mul_mat(c, w, x);
}
Tensor *Plan::project(int i, const char *name, Tensor *x, bool contiguous) {
    auto *w = weight(i, name);
    if (pass == Pass::Verify || pass == Pass::Propose || pass == Pass::ProposeScored || pass == Pass::Inject) {
        const auto &projections = pass == Pass::Inject ? model.kv_projections : model.projections;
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
    auto *full = project(i, "attn_q.weight", x);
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
    } else if (pass == Pass::Verify && devices.gpu && !cpu && n > 1) {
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
        if (model.gpu_moe && pass == Pass::Verify && slots == n && devices.gpu && history == 3 &&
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
                              weight(i, "ssm_dt.bias"), weight(i, "ssm_a"), state.recurrent, snapshot, active_rows);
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
    if (conv_normalized && s.hc == 1 && scale->type == GGML_TYPE_F32 && z->nb[1] == d * sizeof(float)) {
        auto *out = gdn_gate_norm(c, attn, z, scale, s.eps);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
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
Tensor *Plan::ffn(int i, Tensor *x, Tensor **shared, Tensor **shared_gate) {
    auto pair = [&](const char *gate_name, const char *up_name) -> Tensor * {
        if (pass != Pass::Verify && pass != Pass::Propose && pass != Pass::ProposeScored) return nullptr;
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
    auto *logits = project(i, "ffn_gate_inp.weight", x, false);
    Tensor *expert, *weights;
#ifdef SLAVE_HAS_CUDA
    if (model.resident_backbone && devices.gpu && pass == Pass::Verify && supports_fused_route(logits, s.used)) {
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
        if (joined && devices.gpu && !split && model.gpu_moe && n <= 8 &&
            joined->ne[0] == 2 * dw->ne[0] && supports_round_q8_product(dw)) {
            auto *q = round_swiglu_q8(c, joined);
            ggml_backend_sched_set_tensor_backend(sched,q,devices.fast());
            down = target.canonical_q6 && n == 8 && dense_q6_weight(dw)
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
        auto *routed = split->begin(c, i, x, expert, weights);
        ggml_backend_sched_set_tensor_backend(sched, routed, devices.fast());
        expand(routed);
        auto *output = split->finish(c, routed, shared_expert());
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
    auto gpu_quant = [](Tensor *w) {
        return ggml_is_quantized(w->type) && w->buffer && !ggml_backend_buffer_is_host(w->buffer);
    };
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
    auto *down = ggml_mul_mat_id(c, down_w, ggml_swiglu_split(c, gate, up), expert);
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
    mask = make_mask(0);
    if (!s.swa.empty())
        swa_mask = make_mask(s.window);
    auto *x = ggml_get_rows(c, target.get("token_embd.weight"), ids);
    Tensor *next_norm = nullptr;
    for (int i = 0; i < s.layers; ++i) {
        if (auto *f = mem.layers[i].feature) {
            if (!captured_features.empty()) captured_features[i] = x;
            else expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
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
        if (pass == Pass::Verify &&
            devices.gpu && !split && !mem.host_buffer && model.gpu_moe &&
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
        x = ggml_view_2d(c, x, s.hidden, 1, x->nb[1], (n - 1) * x->nb[1]);
    if (pass == Pass::Propose || pass == Pass::ProposeScored)
        x = ggml_view_2d(c, x, s.hidden, n - 1, x->nb[1], x->nb[1]);
    auto *logits = mm(target.output_weight(), x);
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
Tensor *Plan::mtp(Tensor *conditioning) {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    auto lookup = [&](const char *name) {
        return model.find("blk." + std::to_string(s.first_layer) + ".nextn." + name);
    };
    auto *emb = lookup("embed_tokens.weight");
    auto *x = ggml_get_rows(c, emb ? emb : target.get("token_embd.weight"), ids);
    auto *h = conditioning ? conditioning : (pass == Pass::MtpNext ? mem.chain : mem.pending);
    const int hidden = s.hidden * s.hc;
    if (pass == Pass::MtpSeed && n > 1) {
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
        if (auto *raw = mem.layers[0].index_keys)
            expand(ggml_set_rows(c, raw, project(0, "indexer.k_proj.weight", a), positions));
        auto *carry =
            ggml_view_1d(c, source->final_hidden, hidden, size_t(n - 1) * hidden * sizeof(float));
        expand(ggml_cpy(c, carry, mem.pending));
        return nullptr;
    }
    mask = make_mask(0);
    if (s.hc > 1) {
        x = combine(x, attention(0, a), injection);
        auto *f = mix(x, 0, "hc_ffn", &injection);
        x = combine(x, ffn(0, f), injection);
        expand(ggml_cpy(c, x, mem.chain));
        picks = ggml_argmax(c, mm(target.output_weight(), mix(x, 0, "nextn.hc_head", nullptr)));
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
        picks = ggml_argmax(c, mm(head, h));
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
std::vector<int> Plan::run(int pos, int back, std::span<const int> tokens, std::vector<float> *scores) {
    if (split)
        split->prepare();
    if (transfer_buffer) {
        const int control_count = 2 * n + 1;
        int *host = static_cast<int *>(ggml_backend_buffer_get_base(transfer_buffer.get()));
        for (int j = 0; j < n; ++j) host[j] = pos + j;
        std::copy_n(tokens.data(), n, host + n);
        host[2 * n] = back;
        auto gpu = devices.fast();
        ggml_backend_tensor_set_async(gpu, control, host, 0, control_count * sizeof(int));
        if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Native graph execution failed");
        const size_t count = ggml_nelements(picks);
        int *result = host + control_count;
        ggml_backend_tensor_get_async(gpu, picks, result, 0, count * sizeof(int));
        ggml_backend_synchronize(gpu);
        return {result, result + count};
    }
    for (int j = 0; j < n; ++j)
        position_values[j] = pos + j;
    if (control) {
        std::copy_n(tokens.data(), n, position_values.data() + n);
        position_values[2 * n] = back;
        ggml_backend_tensor_set(control, position_values.data(), 0, position_values.size() * sizeof(int));
    } else if (positions->buffer)
        ggml_backend_tensor_set(positions, position_values.data(), 0, n * sizeof(int));
    if (ids && !control)
        ggml_backend_tensor_set(ids, tokens.data(), 0, n * sizeof(int));
    if (hash_rows)
        hash(pos, tokens);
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
               bool capture_final)
    : devices(d), model(m), target(t), source(src), split(ex), shape(m, src && !m.architecture.feature_draft()),
      memory(d, m, shape, cap, width, host_kv, taps, capture_final, cb, src != nullptr) {}
void Runner::finish_recording() {
    if (pending.plan.valid()) pending.plan.wait();
}
void Runner::start_recording(int pos, int rows, Runner &draft) {
    if (rows < 2 || pos + rows > memory.capacity) return;
    const int win = kv_window(memory.capacity, pos + rows);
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
    const int win = kv_window(memory.capacity, pos + int(ids.size()));
    if (win != bucket) {
        plans.clear();
        bucket = win;
    }
    auto &plan = plans[{draft ? Pass::DraftVerify : p, int(ids.size())}];
    if (!plan && draft && pending.plan.valid() && pending.window == win && pending.rows == int(ids.size())) {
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
    auto result = plan->run(pos, rollback, ids, scores);
    replays += plan->replayed;
    return result;
}
} // namespace slave::native
