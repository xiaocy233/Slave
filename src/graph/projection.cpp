#include "plan.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/prefill_ops.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/moe/router.hpp"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>

namespace qwenedge::native {

Tensor *Plan::token_rows(Tensor *w) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && w==target.host_token_embedding) {
        if (embedding_rows || !ggml_is_contiguous(w))
            throw std::runtime_error("Unsupported host embedding graph");
        embedding_source=w;
        embedding_rows=input(w->type,int(w->ne[0]),n);
        embedding_indices=input(GGML_TYPE_I32,n);
        if (pass != Pass::Prefill || !mem.metal_batch.active())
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
    if (devices.gpu && model.architecture.dflash2()) {
        Tensor *af4_w = nullptr;
        if (auto it = model.dflash_affine_weights.find(w); it != model.dflash_affine_weights.end()) {
            af4_w = it->second;
        } else if (w->type == GGML_TYPE_I8) {
            if (!w->buffer || ggml_backend_buffer_is_host(w->buffer) ||
                !ggml_is_contiguous(w) || !ggml_is_matrix(w) ||
                model.number(model.architecture.key("converter_revision"), 0) != 2)
                throw std::runtime_error("Invalid CUDA AF4G64 draft projection or placement");
            af4_w = w;
        }
        if (af4_w) {
            if (!ggml_is_matrix(x) || x->type != GGML_TYPE_F32 || x->ne[0] % 64 ||
                af4_w->ne[0] != x->ne[0] / 64 * 36)
                throw std::runtime_error("Invalid CUDA AF4G64 draft activation shape");
            auto &packed = ggml_q8[x];
            if (!packed) {
                packed = round_quantize(c, x);
                ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
            }
            auto *out = dense_af4_rows(c, af4_w, packed);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
    const bool disjoint_kv = (model.architecture.dflash2() || model.architecture.graph == BlockGraph::HyperConnection) &&
        w->type == GGML_TYPE_Q8_0 && !std::string_view(w->name).ends_with(".joined");
    const bool kv_alias = !disjoint_kv && !model.kv_projections.empty() &&
        (model.architecture.feature_draft() || pass == Pass::Inject || pass == Pass::MtpSeed) &&
        (std::string_view(w->name).ends_with(".kv") ||
         std::string_view(w->name).find("attn_q.weight") != std::string_view::npos ||
         std::string_view(w->name).find("attn_k.weight") != std::string_view::npos ||
         std::string_view(w->name).find("attn_v.weight") != std::string_view::npos);
    if (devices.gpu && model.architecture.dflash2() && pass != Pass::Inject && !kv_alias &&
        std::string_view(w->name) != "fc.weight" && !std::string_view(w->name).ends_with(".kv") &&
        dense_draft_i4_eligible(w) && ggml_is_matrix(x) && x->type == GGML_TYPE_F32 && x->ne[1] <= 8) {
        bool ready = model.draft_i4_repacked.count(w->data) > 0;
        if (!ready && model.int8_repacked.count(w->data) == 0 && dense_draft_i4_repack_inplace(w)) {
            model.draft_i4_repacked.insert(w->data);
            ready = true;
        }
        if (ready) {
            Tensor *xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
            auto *out = dense_draft_i4_product_f32(c, w, xc, false);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
    if (devices.gpu && !kv_alias && model.draft_i4_repacked.count(w->data) == 0 && dense_int8_eligible(w) && ggml_is_matrix(x) && (x->type == GGML_TYPE_F32 || (x->type == GGML_TYPE_F16 && x->ne[1] >= 16))) {
        bool ready = model.int8_repacked.count(w->data) > 0;
        if (!ready && dense_int8_repack_inplace(w)) {
            model.int8_repacked.insert(w->data);
            ready = true;
        }
        if (ready) {
            Tensor *xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
            if (xc->ne[1] <= 8 && w->ne[1] >= 512 && (w->ne[0] & 63) == 0 &&
                size_t(xc->ne[1]) * size_t(w->ne[0]) <= 8192 && int8_x.find(xc) == int8_x.end()) {
                auto *out = dense_int8_product_f32(c, w, xc, false, pass == Pass::Verify ? active_rows : nullptr);
                ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
                return out;
            }
            auto &qx = int8_x[xc];
            if (!qx) {
                qx = dense_int8_quantize(c, xc);
                ggml_backend_sched_set_tensor_backend(sched, qx, devices.fast());
            }
            const bool use_pf = (xc->ne[1] >= 16);
            auto *out = dense_int8_product(c, w, qx, use_pf);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
    if (devices.gpu && !model.architecture.dflash2() && w->type == GGML_TYPE_BF16 &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_is_contiguous(w) && ggml_is_matrix(w) && (w->ne[0] % 8) == 0 && w->ne[1] <= 32768 &&
        ggml_is_matrix(x) && (x->type == GGML_TYPE_F32 || (x->type == GGML_TYPE_F16 && x->ne[1] >= 16))) {
        Tensor *xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
        if (xc->ne[1] >= 16 && (w->ne[0] % 64) == 0 && ((w->ne[1] % 8) != 0 || w->ne[1] < 128)) {
            auto *out = dense_bf16_prefill_mma(c, w, xc);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
        auto &xb = bf16_x[xc];
        if (!xb) {
            xb = dense_bf16_cast(c, xc);
            ggml_backend_sched_set_tensor_backend(sched, xb, devices.fast());
        }
        auto *out = (xc->ne[1] >= 16) ? dense_bf16_prefill_cublas(c, w, xb)
                                      : dense_bf16_decode_v4(c, w, xb);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (auto it = model.router_words.find(w); it != model.router_words.end()) {
        if (devices.gpu && x->ne[1] >= 16 && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
            ggml_is_matrix(x) && (it->second->ne[0] % 8) == 0) {
            Tensor *xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
            if ((it->second->ne[0] % 64) == 0 && ((it->second->ne[1] % 8) != 0 || it->second->ne[1] < 128)) {
                auto *out = dense_bf16_prefill_mma(c, it->second, xc);
                ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
                return out;
            }
            auto &xb = bf16_x[xc];
            if (!xb) {
                xb = dense_bf16_cast(c, xc);
                ggml_backend_sched_set_tensor_backend(sched, xb, devices.fast());
            }
            auto *out = dense_bf16_prefill_cublas(c, it->second, xb);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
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
        ggml_is_matrix(x) && x->type == GGML_TYPE_F32 && x->ne[1] >= 1 && x->ne[1] <= 8 &&
        x->nb[0] == sizeof(float) && x->nb[1] % (2 * sizeof(float)) == 0 && x->view_offs % (2 * sizeof(float)) == 0) {
        auto *out = dense_bf16_rows(c, w, x);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if ((pass == Pass::Prefill || pass == Pass::MtpSeed) && devices.gpu && !mem.host_buffer &&
        w->type == GGML_TYPE_Q8_0 && model.int8_repacked.count(w->data) == 0 &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_is_matrix(w) && ggml_is_contiguous(w) && (w->ne[0] % 32) == 0 && (w->ne[1] % 4) == 0 &&
        w->ne[1] <= 16384 && ggml_is_matrix(x) && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
        ggml_is_contiguous(x) && x->ne[1] >= 256 && supports_fp16_prefill_gemm()) {
        auto *out = dense_q8_prefill_fp16(c, w, x);
        if (out->view_src) ggml_backend_sched_set_tensor_backend(sched, out->view_src, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (pass == Pass::Prefill && devices.gpu && !mem.host_buffer &&
        w->type == GGML_TYPE_Q6_K &&
        w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
        ggml_is_matrix(w) && ggml_is_contiguous(w) && (w->ne[0] % 256) == 0 && (w->ne[1] % 4) == 0 &&
        w->ne[1] <= 16384 && ggml_is_matrix(x) && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        x->ne[1] >= 256 && supports_fp16_prefill_gemm()) {
        auto *out = dense_q6_prefill_fp16(c, w, x);
        if (out->view_src) ggml_backend_sched_set_tensor_backend(sched, out->view_src, devices.fast());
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
    const bool mtp_seed_q8 = share_q8 && pass == Pass::MtpSeed && s.hc > 1 && x->ne[1] <= 32 && w->ne[1] <= 16384;
    if ((((canonical && dense_q6_weight(w)) || share_q8) && x->ne[1] <= 8 || mtp_seed_q8) &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->nb[1] % sizeof(float) == 0) {
        auto &packed = ggml_q8[x];
        if (!packed) {
            packed = round_quantize(c, x);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
        }
        const bool small_q8 = (share_q8 && x->ne[1] >= 2 && x->ne[1] <= 8 &&
            size_t(x->ne[1]) * size_t(w->ne[0] / 32) * 36 <= 49152 && w->ne[1] <= 16384) ||
            (mtp_seed_q8 && x->ne[1] >= 2);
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
    if (devices.gpu && x->type == GGML_TYPE_F16 && ggml_is_contiguous(x) && (x->ne[0] % 4) == 0) {
        x = cuda_cast_vec4(c, x, GGML_TYPE_F32);
        ggml_backend_sched_set_tensor_backend(sched, x, devices.fast());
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

} // namespace qwenedge::native
