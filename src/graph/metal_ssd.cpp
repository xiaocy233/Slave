#include "plan.hpp"
#include "backend/metal/dispatch.h"
#include "backend/metal/operators.hpp"
#include "spec_ops.hpp"
#include <algorithm>
#include <cmath>

namespace qwenedge::native {
namespace {
// Keep the original per-chunk routing, shared expert and storage events.
// Only the routed matrix multiplications use a common row permutation.
struct PrefillExperts {
    static constexpr int blocks = 4, step = 4096, hidden = 2048;
    Tensor *features = nullptr, *shared = nullptr;
    Tensor *ids = nullptr, *weights = nullptr, *slots = nullptr, *gate = nullptr;
    Tensor *parts[blocks]{};

    static bool op(Tensor *t, qwenedge_metal_op kind) {
        return t && qwenedge_metal_handles(t) && t->op_params[6] == kind;
    }

    static bool direct(Tensor *t, int rows) {
        return op(t, SM_DENSE_GEMM) && !t->view_src && !t->data && t->type == GGML_TYPE_F32 &&
               t->ne[0] == hidden && t->ne[1] == rows && ggml_is_matrix(t) && ggml_is_contiguous(t);
    }

    // Check the actual graph, including the producer of the shared expert.
    // A different layout keeps the already built per-chunk nodes.
    Tensor *collect(int b, Tensor *state, int rows) {
        if (!op(state, SM_HC_COMBINE)) return nullptr;
        auto *dn = state->src[1];
        if (!op(dn, SM_MOE_DN_PREFILL) || !direct(dn->src[4], rows) || !dn->src[5]) return nullptr;
        auto *gu = dn->src[0];
        if (!op(gu, SM_MOE_GU_PREFILL) || gu->op_params[11] != 2 || !direct(gu->src[0], rows) ||
            !op(gu->src[8], SM_EXPERT_DONE) || gu->op_params[8] != 8 ||
            gu->op_params[9] != hidden || gu->op_params[10] != 512) return nullptr;
        parts[b] = dn;
        return gu->src[8];
    }

    Tensor *build(ggml_context *c, ggml_cgraph *graph, ggml_backend_sched_t sched,
                  ggml_backend_t gpu, Tensor *&scratch, int total) {
        auto buffer = [&](Tensor *&buf, ggml_type type, int width, int planes = 1) {
            if (!buf) {
                buf = ggml_new_tensor_2d(c, type, width, total * planes);
                ggml_backend_sched_set_tensor_backend(sched, buf, gpu);
            }
        };
        // These graph-local buffers are reused across layers. Copy only the
        // small routing tables. The two large projection outputs write their
        // own disjoint slices directly, before the graph allocator runs.
        buffer(features, GGML_TYPE_F32, hidden);
        buffer(shared, GGML_TYPE_F32, hidden);
        buffer(ids, GGML_TYPE_I32, 8);
        buffer(weights, GGML_TYPE_F32, 8);
        buffer(slots, GGML_TYPE_I32, 8, 2);
        buffer(gate, GGML_TYPE_F32, 1);
        for (int b = 0; b < blocks; ++b) {
            auto *dn = parts[b], *gu = dn->src[0];
            const int start = b * step, rows = int(dn->ne[1]);
            auto place = [&](Tensor *src, Tensor *dst) {
                src->view_src = dst;
                src->view_offs = size_t(start) * dst->nb[1];
            };
            place(gu->src[0], features);
            place(dn->src[4], shared);
            auto copy = [&](Tensor *src, Tensor *dst, int plane = 0) {
                if (dst == slots)
                    src = ggml_view_2d(c, src, 8, rows, src->nb[1], size_t(plane * rows) * src->nb[1]);
                auto *slice = ggml_view_2d(c, dst, dst->ne[0], rows, dst->nb[1],
                                          size_t(plane * total + start) * dst->nb[1]);
                auto *node = ggml_cpy(c, src, slice);
                ggml_backend_sched_set_tensor_backend(sched, node, gpu);
                ggml_build_forward_expand(graph, node);
            };
            copy(gu->src[1], ids);
            copy(gu->src[2], weights);
            copy(gu->src[8], slots);
            copy(gu->src[8], slots, 1);
            copy(dn->src[5], gate);
        }
        auto *dn = parts[0], *gu = dn->src[0];
        auto *out = metal_moe_prefill(c, scratch, features, ids, weights,
            gu->src[4], gu->src[5], dn->src[2], shared, gate, slots,
            gu->src[6], gu->src[7], dn->src[3], 2);
        GGML_ASSERT(out);
        ggml_backend_sched_set_tensor_backend(sched, out->src[0], gpu);
        ggml_backend_sched_set_tensor_backend(sched, out, gpu);
        return out;
    }
};
} // namespace

void Plan::reuse_layer_planes(Tensor *projection) {
    // Only whole immutable planes can be keyed by source tensor alone.
    // Views with a column offset keep the regular per-chunk unpack.
    auto *p = projection->op_params;
    if (chunk_count < 2 || chunk_index >= chunk_count || p[6] != SM_DENSE_GEMM ||
        !p[12] || p[13] != p[8] || p[15]) return;
    auto *&half = layer_planes[projection->src[0]];
    if (!half) {
        half = metal_ssd_unpack_planes(c, projection);
        ggml_backend_sched_set_tensor_backend(sched, half, devices.fast());
    }
    projection->src[0] = half;
}

Tensor *Plan::grouped_prefill(Tensor *x, Tensor *ple_emb) {
    const bool hc = model.architecture.graph == BlockGraph::HyperConnection;
    Tensor *next_norm = nullptr;
    const int total = n, step = prefill_shape.dense_first ? s.index_budget : mem.metal_batch.chunk_rows;
    const int group_window = window;
    const bool q8 = mem.metal_batch.grouped_q8();
    chunk_count = (total + step - 1) / step;
    auto *all_pos = positions;
    auto *first_snapshot = snapshot_index();
    // Only the first chunk consumes a prior round's rollback/tape.
    continuation = input(GGML_TYPE_I32, 3);
    ggml_backend_sched_set_tensor_backend(sched, continuation, devices.fast());
    auto *zero = ggml_view_1d(c, continuation, 1, 0);
    std::vector<Tensor *> states(chunk_count);
    PrefillExperts experts;
    const bool batch_experts = !q8 && hc && split && step == PrefillExperts::step &&
                               chunk_count == PrefillExperts::blocks && total >= 3 * step + 2048;
    for (int i = 0; i < s.layers; ++i) {
        bool batch = batch_experts && split->stable_group_slots(i);
        const bool kv_prefix = i + 1 == s.layers && prefill_shape.final_layer_kv_only_prefix && batch &&
                               total == PrefillExperts::blocks * step && !s.recurrent[i] &&
                               mem.layers[i].pooled_index_keys && !mem.final_hidden && !mem.host_buffer &&
                               i != s.ple_layer && pass == Pass::Prefill;
        if (kv_prefix) batch = false;
        for (chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
            const int first = chunk_index * step;
            n = std::min(step, total - first);
            positions = ggml_view_1d(c, all_pos, n, first * sizeof(int32_t));
            snapshot = chunk_index ? zero : first_snapshot;
            auto *&state = states[chunk_index];
            if (!i) {
                state = hc ? ggml_view_3d(c, x, s.hidden, s.hc, n, x->nb[1], x->nb[2], first * x->nb[2])
                           : ggml_view_2d(c, x, s.hidden, n, x->nb[1], first * x->nb[1]);
            }
            if (!hc) {
                auto *a = norm(state, weight(i, "attn_norm.weight"));
                state = ggml_add(c, state, s.recurrent[i] ? linear(i, a) : attention(i, a));
                state = ggml_add(c, state, ffn(i, norm(state, weight(i, model.architecture.ffn_norm))));
                expand(state);
                continue;
            }
            auto *emb_chunk = i == s.ple_layer && ple_emb
                                  ? ggml_view_2d(c, ple_emb, ple_emb->ne[0], n, ple_emb->nb[1], first * ple_emb->nb[1])
                                  : nullptr;
            // No subsequent block consumes these final-layer outputs. The
            // head and feature taps read the last chunk only. Its queries
            // still need every earlier key, value and index in this bank.
            if (kv_prefix && chunk_index + 1 < chunk_count) {
                Tensor *inject = nullptr;
                auto *a = mix(state, i, "hc_attn", &inject, next_norm);
                next_norm = nullptr;
                store_index_keys(i, a);
                auto [k, v] = project_qsa_kv(i, a);
                if (mem.kv_ssd) {
                    metal_ssd_attention(i + s.first_layer, nullptr, k, v, nullptr);
                } else {
                    cache(mem.layers[i].k, k);
                    cache(mem.layers[i].v, v);
                }
                continue;
            }
            // Match the original Q8 attention window of each physical chunk.
            // A group may cross the dense-to-sparse boundary.
            if (prefill_shape.dense_start >= 0) {
                const int end = prefill_shape.dense_start + first + n;
                window = end <= s.index_budget ? kv_window(mem.capacity, std::max(end, target.minimum_graph_window))
                                               : group_window;
            }
            const FeatureSpan capture = q8 ? FeatureSpan{total, first}
                                           : FeatureSpan{chunk_index + 1 == chunk_count ? n : 0};
            state = qwen4_layer(i, state, emb_chunk, nullptr, next_norm, capture);
            if (batch) {
                if (auto *done = experts.collect(chunk_index, state, n)) {
                    // Consume the event before the next use of this layer's
                    // CPU work ring. The output slot tables remain live.
                    expand(done);
                    if (chunk_index + 1 < chunk_count) continue;
                    auto *out = experts.build(c, graph, sched, devices.fast(), prefill_scratch, total);
                    expand(out);
                    for (int b = 0; b < chunk_count; ++b) {
                        const int offset = b * step;
                        states[b]->src[1] = ggml_view_2d(c, out, s.hidden, std::min(step, total - offset),
                                                        out->nb[1], size_t(offset) * out->nb[1]);
                    }
                    continue;
                }
                for (int b = 0; b < chunk_index; ++b) expand(experts.parts[b]);
                batch = false;
            }
            // Fix the layer-major order before descending into the next
            // branch. State, index rings and expert banks are reused.
            // mix() fuses HC_COMBINE with the following norm. Expanding
            // that dead intermediate leaves a 64 MiB root per layer and
            // chunk in the graph allocator. Anchor the FFN result only.
            expand(qwenedge_metal_handles(state) && state->op_params[6] == SM_HC_COMBINE ? state->src[1] : state);
        }
        layer_planes.clear();
    }
    positions = all_pos;
    window = group_window;
    snapshot = first_snapshot;
    n = total;
    return states.back();
}

void Plan::kv_fence(int layer, bool publish, Tensor *storage, Tensor *dep) {
    auto &ssd = *mem.kv_ssd;
    kv_event = metal_kv_event(c, ssd.events(), ssd.metal_layer(layer).ordinal, publish, storage, dep, kv_event);
    ggml_backend_sched_set_tensor_backend(sched, kv_event, devices.fast());
    expand(kv_event);
}

Tensor *Plan::kv_pref_fence(int layer, Tensor *storage, Tensor *dep, bool do_expand) {
    auto &ssd = *mem.kv_ssd;
    auto *ev = metal_kv_pref_publish(c, ssd.events(), ssd.metal_layer(layer).ordinal, storage, dep, kv_event);
    ggml_backend_sched_set_tensor_backend(sched, ev, devices.fast());
    if (do_expand) expand(ev);
    return ev;
}

Tensor *Plan::dense_ssd_attention(Tensor *q, Tensor *keys, Tensor *values, float scale) {
    auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    const int span = int(keys->ne[2]);
    // The Metal kernel handles strided KV rows. Tile queries, not the KV
    // dimension, so each softmax still covers the complete visible prefix.
    const int step = std::max(1, int((64ull << 20) / (span * sizeof(ggml_fp16_t))));
    std::vector<Tensor *> parts;
    for (int first = 0; first < n; first += step) {
        const int count = std::min(step, n - first);
        auto *query = ggml_view_3d(c, q, s.head_dim, s.heads, count, q->nb[1], q->nb[2], first * q->nb[2]);
        auto *pos = ggml_view_1d(c, positions, count, first * sizeof(int32_t));
        auto *visible = round_mask(c, pos, span, 0, false);
        ggml_backend_sched_set_tensor_backend(sched, visible, devices.fast());
        auto *out = ggml_flash_attn_ext(c, perm(query), perm(keys), perm(values), visible, scale, 0, 0);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        parts.push_back(out);
    }
    while (parts.size() > 1) {
        std::vector<Tensor *> merged;
        for (size_t j = 0; j < parts.size(); j += 2)
            merged.push_back(j + 1 == parts.size() ? parts[j] : ggml_concat(c, parts[j], parts[j + 1], 2));
        parts.swap(merged);
    }
    return parts.front();
}

Tensor *Plan::metal_ssd_attention(int layer, Tensor *q, Tensor *k, Tensor *v, Tensor *sel) {
    const auto &view = mem.kv_ssd->metal_layer(layer);
    const int size = s.head_dim * s.kv_heads;
    const bool hybrid = model.architecture.graph == BlockGraph::Hybrid;
    const bool q8 = mem.kv_ssd->is_q8();
    const bool rotate = pass == Pass::Prefill || hybrid;
    auto *bank = view.hot;
    auto *scale_bank = view.hot_scales;
    // Siblings share a RoPE position but need distinct physical KV cells.
    auto *dest = tree_verification ? physical_positions : positions;
    if (rotate) {
        auto *&slot = kv_banks[view.ordinal % 2];
        if (!slot) {
            const int bank_rows = std::max(window, prefill_shape.bank_rows);
            slot = input(q8 ? GGML_TYPE_I8 : GGML_TYPE_F16, 2 * size, bank_rows);
            // Host I/O can touch both banks until the end of this graph.
            ggml_set_output(slot);
            ggml_backend_sched_set_tensor_backend(sched, slot, devices.fast());
            if (q8) {
                auto *&sslot = kv_scale_banks[view.ordinal % 2];
                sslot = input(GGML_TYPE_F32, 2 * s.kv_heads, bank_rows);
                ggml_set_output(sslot);
                ggml_backend_sched_set_tensor_backend(sched, sslot, devices.fast());
            }
        }
        bank = slot;
        scale_bank = kv_scale_banks[view.ordinal % 2];
    } else if (!kv_direct) {
        dest = ggml_view_1d(c, view.rows, n, 0);
    }
    if (q) expand(q);
    Tensor *packed = nullptr;
    if (q8) {
        expand(k);
        expand(v);
    } else {
        packed = ggml_concat(c, ggml_reshape_2d(c, k, size, n), ggml_reshape_2d(c, v, size, n), 0);
        ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        expand(packed);
    }
    if (!kv_direct && chunk_index == 0) kv_fence(layer, false, bank, sel ? sel : (q8 ? k : packed));
    if (pending_qsa_pre_logits && split && pass == Pass::Verify && chunk_index == 0) {
        // Trigger QSA pre-attention expert prefetch after SM_KV_READY so it does not contend with KV SSD reads.
        // Depend explicitly on kv_event so ggml never reorders SM_EXPERT_PREATTN before SM_KV_READY.
        if (auto *pa = split->preattn_predict(c, layer - s.first_layer, pending_qsa_pre_logits,
                                              /*immediate=*/true, kv_event)) {
            ggml_backend_sched_set_tensor_backend(sched, pa, devices.fast());
            expand(pa);
        }
        pending_qsa_pre_logits = nullptr;
    }
    Tensor *updated = nullptr;
    Tensor *cache_dep = nullptr;
    if (q8) {
        auto *qk = ggml_view_2d(c, bank, size, bank->ne[1], bank->nb[1], 0);
        auto *qv = ggml_view_2d(c, bank, size, bank->ne[1], bank->nb[1], size_t(size));
        updated = metal_qsa_cache_q8(c, k, v, dest, qk, qv, scale_bank);
        ggml_backend_sched_set_tensor_backend(sched, updated, devices.fast());
        expand(updated);
        cache_dep = updated;
    } else {
        updated = ggml_set_rows(c, bank, packed, dest);
        ggml_backend_sched_set_tensor_backend(sched, updated, devices.fast());
        expand(updated);
    }
    if (!q) {
        // The final chunk executes attention and publishes the bank.
        GGML_ASSERT(pass == Pass::Prefill && !sel && chunk_index + 1 < chunk_count);
        return updated;
    }
    const int64_t span = kv_direct || hybrid ? window
                         : sel               ? bank->ne[1]
                                             : std::min<int64_t>(bank->ne[1], s.index_budget);
    Tensor *keys = nullptr, *values = nullptr;
    if (q8) {
        const size_t head = size_t(s.head_dim);
        keys = ggml_view_3d(c, bank, s.head_dim, s.kv_heads, span, head, bank->nb[1], 0);
        values = ggml_view_3d(c, bank, s.head_dim, s.kv_heads, span, head, bank->nb[1], size_t(size));
    } else {
        const size_t head = s.head_dim * sizeof(ggml_fp16_t);
        auto plane = [&](size_t offset) {
            return ggml_view_3d(c, updated, s.head_dim, s.kv_heads, span, head, bank->nb[1], offset);
        };
        keys = plane(0);
        values = plane(size * sizeof(ggml_fp16_t));
    }
    auto *a = metal_qsa_attention(q, keys, values, sel, q8 ? scale_bank : nullptr, cache_dep);
    if (rotate && chunk_index + 1 == chunk_count) kv_fence(layer, true, bank, a);
    return a;
}

// Resident planes and interleaved banks use the same kernels. The view
// strides specify the layout, and only an archive remaps physical cell IDs.
Tensor *Plan::metal_qsa_attention(Tensor *q, Tensor *keys, Tensor *values, Tensor *sel,
                                  Tensor *scales, Tensor *cache_dep) {
    const float scale = 1.f / std::sqrt(float(s.head_dim));
    Tensor *a;
    if (sel || scales) {
        Tensor *active_sel = sel;
        int logical = prefill_shape.long_prompt ? mem.capacity : window;
        if (!active_sel) {
            const int span = std::min(int(keys->ne[2]), s.index_budget);
            active_sel = metal_qsa_dense_cells(c, positions, tree_rows, span);
            ggml_backend_sched_set_tensor_backend(sched, active_sel, devices.fast());
            logical = span;
        }
        a = metal_qsa_sparse_attn(c, q, keys, values, active_sel, scale, prefill_scratch,
                                  scales, cache_dep, logical);
        if (!scales && pass == Pass::Prefill && a->op_params[6] == SM_QSA_SPARSE_ATTN && !a->op_params[8] &&
            n >= 128 && s.head_dim == 256 && s.heads == 8 * s.kv_heads && sm_device_has_ssd_flash())
            a->op_params[11] = 1;
    } else if (model.architecture.graph == BlockGraph::Hybrid) {
        a = dense_ssd_attention(q, keys, values, scale);
    } else {
        // The first dense chunk shares a graph with later sparse chunks.
        // Do not read the remainder of a full-sized resident plane.
        const int span = std::min(int(keys->ne[2]), s.index_budget);
        auto prefix = [&](Tensor *t) {
            if (t->ne[2] == span) return ggml_cont(c, t);
            return ggml_view_3d(c, t, s.head_dim, s.kv_heads, span, t->nb[1], t->nb[2], 0);
        };
        auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
        auto *visible = round_mask(c, positions, span, 0, false);
        ggml_backend_sched_set_tensor_backend(sched, visible, devices.fast());
        a = ggml_flash_attn_ext(c, perm(q), perm(prefix(keys)), perm(prefix(values)), visible, scale, 0, 0);
    }
    if (qwenedge_metal_handles(a) && a->op_params[6] == SM_QSA_SPARSE_ATTN_REDUCE) {
        // The grouped decoder sorts by block number. After CLOCK eviction
        // physical order differs from logical order, affecting softmax.
        // The worker provides the original logical order with mapped IDs.
        if (mem.kv_ssd && pass == Pass::Verify && !kv_direct && a->src[0]->op_params[9]) {
            kv_grouped = true;
            a->src[0]->op_params[12] = 1;
        } else if (pass == Pass::Verify && window > 24576 && !a->src[0]->op_params[13]) {
            metal_ssd_stage_verify(c, a->src[0], prefill_scratch);
        }
        ggml_backend_sched_set_tensor_backend(sched, a->src[0], devices.fast());
    }
    ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
    return a;
}
} // namespace qwenedge::native
