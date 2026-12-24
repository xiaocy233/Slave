#include "plan.hpp"
#include "dflash_ops.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>

namespace qwenedge::native {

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
    build_model();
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


#ifdef QWENEDGE_HAS_CUDA
Tensor *Plan::try_cuda_dflash_inject(const DraftContext &draft, const std::vector<Tensor *> &views, bool async_side) {
    if (!devices.gpu || mem.host_buffer || !draft.model.architecture.dflash2()) return nullptr;
    const auto &ds = draft.shape;
    if (n < 1 || n > 8 || ds.head_dim != 128 || ds.hidden > 4096 || (ds.hidden % 64) != 0) return nullptr;
    if (views.empty() || views.size() > size_t(async_side ? 7 : DFlashInjectSpec::kMaxTaps)) return nullptr;
    if (ds.layers < 1 || ds.layers > DFlashInjectSpec::kMaxLayers) return nullptr;
    for (auto *v : views) {
        if (!v || v->type != GGML_TYPE_F32 || !ggml_is_contiguous(v) || v->ne[0] != ds.hidden || v->ne[1] != n)
            return nullptr;
    }
    auto *fc_w = draft.model.get("fc.weight");
    auto *enc_norm_w = draft.model.get("enc.output_norm.weight");
    if (!fc_w || !enc_norm_w || enc_norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(enc_norm_w)) return nullptr;

    DFlashInjectSpec spec;
    spec.n_taps = int(views.size());
    spec.n_layers = ds.layers;
    spec.n_rows = n;
    spec.hidden = ds.hidden;
    spec.head_dim = ds.head_dim;
    spec.kv_heads = ds.kv_heads;
    spec.rot = ds.rot;
    spec.eps = ds.eps;
    spec.base = ds.base;
    spec.enc_norm_w = static_cast<const float *>(enc_norm_w->data);
    spec.async_side_stream = async_side;

    const int K_fc = spec.n_taps * ds.hidden;
    auto resolve_w = [&](Tensor *w, int expected_k, int &kind, const void *&data, int &out_n) -> bool {
        if (!w || !w->buffer || ggml_backend_buffer_is_host(w->buffer) || !ggml_is_contiguous(w) || !ggml_is_matrix(w))
            return false;
        Tensor *af4 = nullptr;
        if (auto it = draft.model.dflash_affine_weights.find(w); it != draft.model.dflash_affine_weights.end())
            af4 = it->second;
        else if (w->type == GGML_TYPE_I8 && draft.model.number(draft.model.architecture.key("converter_revision"), 0) == 2)
            af4 = w;
        if (af4) {
            if ((expected_k % 64) != 0 || af4->ne[0] != (expected_k / 64) * 36) return false;
            kind = 1; data = af4->data; out_n = int(af4->ne[1]);
            return true;
        }
        if (draft.model.int8_repacked.count(w->data) > 0) {
            if (w->ne[0] != expected_k) return false;
            kind = 0; data = w->data; out_n = int(w->ne[1]);
            return true;
        }
        if (w->type == GGML_TYPE_Q8_0 && w->ne[0] == expected_k) {
            kind = 2; data = w->data; out_n = int(w->ne[1]);
            return true;
        }
        return false;
    };

    if (draft.model.dflash_affine_weights.count(fc_w) == 0 && fc_w->type != GGML_TYPE_I8 &&
        draft.model.int8_repacked.count(fc_w->data) == 0 && dense_int8_eligible(fc_w)) {
        if (dense_int8_repack_inplace(fc_w)) draft.model.int8_repacked.insert(fc_w->data);
    }
    if (!resolve_w(fc_w, K_fc, spec.fc_kind, spec.fc_data, spec.fc_n)) return nullptr;
    if (spec.fc_n != ds.hidden) return nullptr;
    spec.fc_k = K_fc;

    for (int l = 0; l < ds.layers; ++l) {
        auto *kw = draft.model.get(draft.model.layer_name(l + ds.first_layer, "attn_k.weight"));
        auto *vw = draft.model.get(draft.model.layer_name(l + ds.first_layer, "attn_v.weight"));
        auto *knw = draft.model.get(draft.model.layer_name(l + ds.first_layer, "attn_k_norm.weight"));
        auto *rk = draft.memory.layers[l].k;
        auto *rv = draft.memory.layers[l].v;
        if (!kw || !vw || !knw || !rk || !rv) return nullptr;
        if (knw->type != GGML_TYPE_F32 || !ggml_is_contiguous(knw) || rk->type != GGML_TYPE_F16 || rv->type != GGML_TYPE_F16)
            return nullptr;
        if (l == 0) spec.ring_cap = int(rk->ne[1]);
        if (int(rk->ne[1]) != spec.ring_cap || int(rv->ne[1]) != spec.ring_cap) return nullptr;
        auto it_k = draft.model.kv_projections.find(kw);
        auto it_v = draft.model.kv_projections.find(vw);
        if (it_k == draft.model.kv_projections.end() || it_v == draft.model.kv_projections.end() ||
            it_k->second.matrix != it_v->second.matrix) return nullptr;
        Tensor *kv_m = it_k->second.matrix;
        if (!resolve_w(kv_m, ds.hidden, spec.kv_kind[l], spec.kv_data[l], spec.kv_n[l])) return nullptr;
        if (spec.kv_n[l] > 4096) return nullptr;
        spec.k_off[l] = it_k->second.offset;
        spec.v_off[l] = it_v->second.offset;
        spec.k_norm_w[l] = static_cast<const float *>(knw->data);
        spec.ring_k[l] = rk->data;
        spec.ring_v[l] = rv->data;
        spec.ring_k_stride[l] = int(rk->nb[1] / sizeof(ggml_fp16_t));
        spec.ring_v_stride[l] = int(rv->nb[1] / sizeof(ggml_fp16_t));
    }
    auto *tok = cuda_dflash_inject_run(c, positions, views.data(), int(views.size()), spec);
    ggml_backend_sched_set_tensor_backend(sched, tok, devices.fast());
    return tok;
}
#endif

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
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && model.architecture.dflash2() && n <= 8) {
        DraftContext self_draft{model, s, mem};
        if (auto *tok = try_cuda_dflash_inject(self_draft, views, /*async_side=*/false)) {
            expand(tok);
            return;
        }
    }
#endif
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
    if (mem.psi_c_anchor && n >= 1) {
        auto *last_row = ggml_view_1d(c, fused, s.hidden, size_t(n - 1) * fused->nb[1]);
        auto *cp = ggml_cpy(c, last_row, mem.psi_c_anchor);
        ggml_backend_sched_set_tensor_backend(sched, cp, devices.fast());
        expand(cp);
    }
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
    if (s.hc > 1) {
        if (h->ne[0] != hidden) h = ggml_reshape_2d(c, h, hidden, n);
        h = norm(h, weight(0, "nextn.hnorm.weight"));
        h = ggml_reshape_3d(c, h, s.hidden, s.hc, n);
    } else {
        h = ggml_reshape_3d(c, h, s.hidden, s.hc, n);
        h = norm(h, ggml_reshape_2d(c, weight(0, "nextn.hnorm.weight"), s.hidden, s.hc));
    }
    x = ggml_repeat_4d(c, ggml_reshape_3d(c, x, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    auto *xh = ggml_concat(c, x, h, 0);
    if (s.hc > 1) {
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
#ifdef QWENEDGE_HAS_CUDA
            else if (mem.layers[0].uses_mapped_kv) {
                auto *wr = qsa_cuda_write_kv_mapped(c, k, v, positions,
                    mem.layers[0].k_mapped_dev, mem.layers[0].v_mapped_dev, s.kv_heads * s.head_dim,
                    mem.layers[0].k_gpu_hot, mem.layers[0].v_gpu_hot, mem.layers[0].kv_format);
                ggml_backend_sched_set_tensor_backend(sched, wr, devices.fast());
                expand(wr);
            } else if (mem.layers[0].kv_format != QsaKvFormat::F16) {
                auto *wr = qsa_cuda_write_kv_mapped(c, k, v, positions,
                    nullptr, nullptr, s.kv_heads * s.head_dim,
                    mem.layers[0].k, mem.layers[0].v, mem.layers[0].kv_format);
                ggml_backend_sched_set_tensor_backend(sched, wr, devices.fast());
                expand(wr);
            }
#endif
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
    bool mapped_kv0 = false;
#ifdef QWENEDGE_HAS_CUDA
    mapped_kv0 = mem.layers[0].uses_mapped_kv;
#endif
    if (!mapped_kv0 && !(mem.kv_ssd && mem.layers[0].pooled_index_keys) &&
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

} // namespace qwenedge::native
