#include "runtime/performance_policy.hpp"
#include "graph.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/operators.hpp"
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#ifdef QWENEDGE_HAS_CUDA
#include "ggml-cuda.h"
#include "backend/cuda/dispatch.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "backend/cuda/prefill_ops.hpp"
#include "backend/cuda/linear/dense.hpp"
#include <atomic>
#include <chrono>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <memoryapi.h>
#endif

namespace qwenedge::native {
Tensor *Plan::qwen4_pick(Tensor *x) {
    auto *w = target.output_weight();
#ifdef QWENEDGE_HAS_CUDA
    auto *subset = source && s.first_layer ? source->proposal_tiles : nullptr;
    if (s.first_layer && mem.sampler && mem.sampler->rejection) {
        Tensor *scores = nullptr;
        if (subset) {
            auto *packed = round_quantize(c, x);
            scores = vocabulary_subset(c, w, packed, subset, target.mtp_tile_width);
            ggml_backend_sched_set_tensor_backend(sched, packed, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, scores, devices.fast());
        } else scores = mm(w, x);
        auto *pick = cuda_sample_mtp(c, scores, sampling_input(), mem.sampler->probabilities,
                                    subset, target.mtp_tile_width);
        ggml_backend_sched_set_tensor_backend(sched, pick, devices.fast());
        return pick;
    }
    const bool collect = mem.proposal_tiles && (pass == Pass::Prefill || pass == Pass::Verify);
    const bool compact_peaks = collect && compact_vocab_policy(int(x->ne[1]), int(w->ne[1])) &&
                               target.mtp_tile_width % vocabulary_group_rows == 0 && w->ne[1] % target.mtp_tile_width == 0;
    if (!mem.sample_target && !subset && (!collect || compact_peaks) && devices.gpu && target.canonical_q6 && x->ne[1] <= 8 &&
        x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[0] == 2048 && dense_q6_weight(w)) {
        auto *packed = round_quantize(c, x);
        auto *picked = vocabulary_argmax(c, w, packed);
        for (auto *node : {packed, picked->src[0], picked})
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        if (compact_peaks) select_proposal_tiles(picked->src[0], target.mtp_tile_width / vocabulary_group_rows);
        return picked;
    }
    if (subset) {
        auto *packed = round_quantize(c, x);
        auto *scores = vocabulary_subset(c, w, packed, subset, target.mtp_tile_width);
        auto *local = ggml_argmax(c, scores);
        auto *global = vocabulary_token(c, local, subset, target.mtp_tile_width);
        for (auto *node : {packed, scores, local, global})
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return global;
    }
    if (collect) {
        auto *logits = mm(w, x);
        select_proposal_tiles(logits);
        return mem.sample_target ? logits : ggml_argmax(c, logits);
    }
#endif
    auto *logits = mm(w, x);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && (target.dense_plane_weights.contains(w) ||
        (w->buffer && !ggml_backend_buffer_is_host(w->buffer)))) {
        Tensor *ids = nullptr, *unused = nullptr;
        auto *result = draft_top(c, logits, false, ids, unused);
        auto *partial = result->src[0];
        ggml_backend_sched_set_tensor_backend(sched, partial, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, result, devices.fast());
        if (mem.proposal_tiles && (pass == Pass::Verify || pass == Pass::Prefill)) {
            const int num_tiles = int((logits->ne[0] + 255) / 256);
            if (auto *sel = metal_select_tiles(c, partial, num_tiles, int(logits->ne[1]),
                                               int(mem.proposal_tiles->ne[0]))) {
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
                expand(ggml_cpy(c, sel, mem.proposal_tiles));
            }
        }
        return mem.sample_target ? logits : ids;
    }
#endif
    return mem.sample_target ? logits : ggml_argmax(c, logits);
}

Tensor *Plan::mix(Tensor *&x, int i, std::string name, Tensor **inject, Tensor *pre_normalized) {
    const int rows = int(x->ne[2]);
    auto w = [&](const char *part) {
        auto key = name + "_" + part + ".weight";
        return i < 0 ? model.get(key) : weight(i, key.c_str());
    };
    auto *gamma = ggml_reshape_2d(c, w("norm"), s.hidden, s.hc);
    auto *merged = i >= 0 ? model.find(model.layer_name(i + s.first_layer, (name + "_down_inject.weight").c_str())) : nullptr;
    Tensor *normalized = pre_normalized, *packed = nullptr, *lo = nullptr, *injection = nullptr;
#ifdef QWENEDGE_HAS_METAL
    Tensor *half_normalized = nullptr;
    if (!normalized && devices.gpu && !mem.host_buffer && inject && s.hidden == 2048 && s.hc == 4 &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma) &&
        x->op == GGML_OP_CUSTOM && x->op_params[6] == SM_HC_COMBINE &&
        ggml_is_contiguous(x->src[0]) && x->src[1]->nb[0] == sizeof(float) && x->src[2]->nb[0] == sizeof(float)) {
        auto *up_weight = w("up");
        const bool compact = sm_device_has_mpp() && rows >= 256 &&
            (pass == Pass::Prefill || pass == Pass::WarmPrefill) &&
            up_weight->ne[0] == 256 && up_weight->ne[1] == 8192 && up_weight->type == GGML_TYPE_Q8_0 &&
            ((up_weight->buffer && !ggml_backend_buffer_is_host(up_weight->buffer)) || target.dense_plane_weights.contains(up_weight)) && ggml_is_contiguous(up_weight);
        auto *cn = metal_hc_combine_norm(c, x->src[0], x->src[1], x->src[2], gamma, s.eps, x, normalized,
                                        &half_normalized, compact);
        ggml_backend_sched_set_tensor_backend(sched, cn, devices.fast());
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    Tensor *packed_low = nullptr;
    const bool prefill = rows >= 32 &&
        (pass == Pass::Prefill || pass == Pass::WarmPrefill || pass == Pass::MtpSeed);
    if (!normalized && prefill && devices.gpu && !mem.host_buffer &&
        s.hidden == 2048 && s.hc == 4 && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
        gamma->type == GGML_TYPE_F32 && ggml_is_contiguous(gamma)) {
        const bool post = inject && x->op == GGML_OP_DSV4_HC_POST && !x->src[3] &&
            ggml_is_contiguous(x->src[1]) && x->src[0]->nb[0] == sizeof(float) && x->src[2]->nb[0] == sizeof(float);
        auto *node = hc_prefill_norm(c, x, gamma, s.eps, normalized, post ? &x : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
    }
    if (!normalized && devices.gpu && rows <= 8 && s.hidden == 2048 && merged && merged->type == GGML_TYPE_Q8_0 &&
        merged->buffer && !ggml_backend_buffer_is_host(merged->buffer) && gamma->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        const bool post = inject && x->op == GGML_OP_DSV4_HC_POST &&
                          !x->src[3] && ggml_is_contiguous(x->src[0]) && ggml_is_contiguous(x->src[1]) &&
                          ggml_is_contiguous(x->src[2]);
        auto *node = hc_norm_q8(c, x, gamma, s.eps, normalized, packed, post ? &x : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
    }
#endif
    if (!normalized) normalized = norm(x, gamma);
    auto *flattened = ggml_reshape_2d(c, normalized, s.hidden * s.hc, rows);
#ifdef QWENEDGE_HAS_METAL
    if (half_normalized) flattened = half_normalized;
#endif
    Tensor *low = nullptr;
    if (merged) {
        const int rank = int(w("up")->ne[0]);
        if (!ggml_is_matrix(merged) || merged->ne[0] != flattened->ne[0] || merged->ne[1] != rank + s.hc)
            throw std::runtime_error("Invalid merged hyperconnection projection");
        Tensor *both = nullptr;
#ifdef QWENEDGE_HAS_CUDA
        if (packed) {
            both = (rows <= 8 && merged->ne[0] == 8192) ? hc_q8_down(c, merged, packed)
                                                       : round_q8_product(c, merged, packed);
            ggml_backend_sched_set_tensor_backend(sched, both, devices.fast());
        }
#endif
        if (!both) both = mm(merged, flattened);
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && (rows <= 8 ||
            (prefill &&
             both->type == GGML_TYPE_F32 && ggml_is_contiguous(both)))) {
            const bool pack = rank % 32 == 0 && rows <= 8;
            auto *node = hc_activate(c, both, s.hc, lo, injection, pack ? &packed_low : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            if (inject) *inject = injection;
        } else
#endif
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && both->type == GGML_TYPE_F32 &&
            both->nb[0] == sizeof(float)) {
            auto *node = metal_hc_activate(c, both, rank, s.hc, lo, inject ? &injection : nullptr);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            if (inject) *inject = injection;
        } else
#endif
        {
            both = ggml_scale(c, both, 1.f / s.hc);
            low = ggml_view_2d(c, both, rank, rows, both->nb[1], 0);
#ifndef QWENEDGE_HAS_METAL
            if (rows > 1) low = ggml_cont(c, low);
#endif
            if (inject) {
                injection = ggml_view_2d(c, both, s.hc, rows, both->nb[1], size_t(rank) * sizeof(float));
#ifndef QWENEDGE_HAS_METAL
                if (rows > 1) injection = ggml_cont(c, injection);
#endif
            }
        }
    } else {
        low = ggml_scale(c, mm(w("down"), flattened), 1.f / s.hc);
        if (inject) injection = ggml_scale(c, mm(w("inject"), flattened), 1.f / s.hc);
    }
    if (!lo) {
        lo = ggml_silu(c, low);
#ifdef QWENEDGE_HAS_METAL
        if (inject) *inject = injection; // The Metal residual kernel consumes the pre-activation.
#else
        if (inject) *inject = ggml_scale(c, ggml_sigmoid(c, injection), 2.f);
#endif
    }
    auto *up = w("up");
#ifdef QWENEDGE_HAS_METAL
    auto plane_it=target.dense_plane_weights.find(up);
    auto *up_plane=plane_it==target.dense_plane_weights.end()?nullptr:plane_it->second;
    if(up_plane && rows>=1 && rows<=8 && devices.gpu && !mem.host_buffer &&
       s.hidden==2048 && s.hc==4 && up->ne[0]==256 && up->ne[1]==8192 &&
       up->type==GGML_TYPE_Q8_0 && ggml_is_contiguous(normalized)){
        const bool pack=name=="hc_ffn" && pass==Pass::Verify;
        auto *out=metal_hc_planes_mix(c,up_plane,lo,normalized,pack);
        auto *producer=out->view_src?out->view_src:out;
        ggml_backend_sched_set_tensor_backend(sched,producer->src[1],devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,producer,devices.fast());
        if(out->view_src)ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
        return out;
    }
    if (devices.gpu && !mem.host_buffer && rows >= 1 && rows <= 8 && s.hidden == 2048 && s.hc == 4 &&
        up->ne[0] == 256 && up->ne[1] == 8192 && up->type == GGML_TYPE_Q8_0 &&
        up->buffer && !ggml_backend_buffer_is_host(up->buffer) && ggml_is_contiguous(up) &&
        ggml_is_contiguous(normalized) && lo->type == GGML_TYPE_F32 && lo->nb[0] == sizeof(float)) {
        auto *out = metal_hc_q8_mix(c, up, lo, normalized);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && rows <= 8 && s.hidden == 2048 && s.hc == 4 && up->ne[0] == 256 &&
        up->ne[1] == 8192 && up->type == GGML_TYPE_Q8_0 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up)) {
        auto *a = packed_low ? packed_low : round_quantize(c, lo);
        Tensor *q8 = nullptr;
        const bool pack = name == "hc_ffn" && pass == Pass::Verify && split && split->supports_shared_join(rows);
        Tensor *routed = nullptr;
        auto *out = hc_q8_mix(c, up, a, normalized, pack ? &q8 : nullptr, routed);
        ggml_backend_sched_set_tensor_backend(sched, a, devices.fast());
        ggml_backend_sched_set_tensor_backend(sched, pack ? out->view_src : out, devices.fast());
        if (pack) {
            ggml_q8[out] = q8;
            routed_q8[out] = routed;
        }
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && (pass == Pass::Prefill || pass == Pass::WarmPrefill)) {
        if (auto *out = metal_dense_hc_mix(c, up, lo, normalized, prefill_scratch,up_plane)) {
            if (chunk_count > 1) reuse_layer_planes(out);
            ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
            return out;
        }
    }
#endif
    auto *gate = ggml_reshape_3d(c, mm(up, lo), s.hidden, s.hc, rows);
    return ggml_dsv4_hc_pre_gated(c, normalized, gate, 1.f / s.hc);
}
Tensor *Plan::combine(Tensor *residual, Tensor *output, Tensor *inject) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && s.hc <= 32 && s.hidden % 32 == 0 &&
        ggml_is_contiguous(residual) && output->nb[0] == sizeof(float) && inject->nb[0] == sizeof(float)) {
        auto *out = metal_hc_combine(c, residual, output, inject);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    inject = ggml_scale(c, ggml_sigmoid(c, inject), 2.f);
#endif
    return ggml_dsv4_hc_post(c, output, residual, inject, nullptr);
}
static void hash_ple_rows(const Shape &s, int pos, std::span<const int> tokens,
                          std::vector<int> &history, std::span<int> rows) {
    std::copy(tokens.begin(), tokens.end(), history.begin() + pos);
    for (int t = 0; t < int(tokens.size()); ++t) {
        uint64_t mixed = uint64_t(tokens[t]) * s.multipliers[0];
        bool cut = false;
        for (int j = 1; j < s.ngram; ++j) {
            int back = pos + t - j, prev = back < 0 ? s.eos : history[back];
            cut = cut || prev == s.eos;
            mixed ^= uint64_t(cut ? s.eos : prev) * s.multipliers[j];
            for (int g = 0; g < s.per_gram; ++g) {
                int h = (j - 1) * s.per_gram + g;
                rows[t * s.offsets.size() + h] = int(s.offsets[h] + mixed % s.moduli[h]);
            }
        }
    }
}
static void prefetch_ple_pages(const char *base, size_t stride, std::span<const int> rows) {
#ifdef _WIN32
    if (rows.empty() || stride == 0) return;
    constexpr size_t batch = 256;
    WIN32_MEMORY_RANGE_ENTRY entries[batch];
    for (size_t start = 0; start < rows.size(); start += batch) {
        const size_t n = std::min<size_t>(batch, rows.size() - start);
        for (size_t k = 0; k < n; ++k) {
            entries[k].VirtualAddress = const_cast<char *>(base + size_t(rows[start + k]) * stride);
            entries[k].NumberOfBytes = stride;
        }
        PrefetchVirtualMemory(GetCurrentProcess(), n, entries, 0);
    }
#else
    (void)base;
    (void)stride;
    (void)rows;
#endif
}
static void read_ple_rows(Tensor *table, std::span<const int> rows, float *dst, bool packed = false, bool warm = false) {

    if (!warm) prefetch_ple_pages(static_cast<const char *>(table->data), table->nb[1], rows);
    const auto width = size_t(table->ne[0]);
    auto decode = ggml_get_type_traits(table->type)->to_float;
    for (size_t j = 0; j < rows.size(); ++j) {
        const auto *src = static_cast<const char *>(table->data) + size_t(rows[j]) * table->nb[1];
        if (packed) std::memcpy(reinterpret_cast<char *>(dst) + j * table->nb[1], src, table->nb[1]);
        else decode(src, dst + j * width, width);
    }
}
#ifdef QWENEDGE_HAS_CUDA
static void post_tree_ple(PleGraphLookup &, std::vector<int> &);
#endif
void Plan::hash(int pos, std::span<const int> tokens, const std::function<void()> &after_signal) {
    auto &rows = ple_indices;
    rows.resize(tokens.size() * s.moduli.size());
    if (!tree_verification) hash_ple_rows(s, pos, tokens, mem.token_history, rows);
    else {
        // PLE hashes follow parents, never adjacent physical siblings.
        for (int t = 0; t < int(tokens.size()); ++t) {
            uint64_t mixed = uint64_t(tokens[t]) * s.multipliers[0];
            bool cut = false;
            int ancestor = t, back = pos;
            for (int j = 1; j < s.ngram; ++j) {
                if (ancestor >= 0) {
                    const auto parent = mem.tree_result.rows[ancestor].parent;
                    ancestor = parent == QWENEDGE_DFLASH_TREE_ROOT ? -1 : int(parent);
                }
                const int prev = ancestor >= 0 ? tokens[ancestor] : (--back < 0 ? s.eos : mem.token_history[back]);
                cut = cut || prev == s.eos;
                mixed ^= uint64_t(cut ? s.eos : prev) * s.multipliers[j];
                for (int g = 0; g < s.per_gram; ++g) {
                    int h = (j - 1) * s.per_gram + g;
                    rows[t * s.offsets.size() + h] = int(s.offsets[h] + mixed % s.moduli[h]);
                }
            }
        }
    }
#ifdef QWENEDGE_HAS_CUDA
    if (tree_verification && ple_graph_lookup) {
        post_tree_ple(*ple_graph_lookup, rows);
        if (after_signal) after_signal();
        return;
    }
#endif
    if (!ple_input) {
#ifdef __APPLE__
        model.prefetch_rows(*ple_table, rows);
#endif
        ggml_backend_tensor_set(hash_rows, rows.data(), 0, rows.size() * sizeof(int));
        return;
    }
    const auto bytes = ggml_nbytes(ple_input);
    auto *dst = ple_staging ? static_cast<float *>(ggml_backend_buffer_get_base(ple_staging.get())) : ple_values.data();
    const bool packed = ple_input->type == GGML_TYPE_IQ4_NL;
#ifdef _WIN32
    if (packed && model.gather_windows_ple(*ple_table, rows, dst)) {
        if (ple_staging) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
        else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
        if (after_signal) after_signal();
        return;
    }
#endif
#ifdef __APPLE__
#ifdef QWENEDGE_HAS_METAL
    // Runner joined the lookahead task before running this plan. Compare
    // the actual n-gram rows (including the preceding history), not just
    // the token count. Upload the packed bytes before starting the next job.
    if (pass == Pass::Prefill && mem.prefetched_ple.table) {
        auto &batch = mem.prefetched_ple;
        const bool match = packed && !ple_staging && batch.table == ple_table &&
                           batch.data.size() == bytes && batch.rows == rows;
        batch.table = nullptr;
        if (match) {
            ggml_backend_tensor_set(ple_input, batch.data.data(), 0, bytes);
            if (after_signal) after_signal();
            return;
        }
    }
    if (packed && pass == Pass::Verify && split && s.ple_layer > 0 &&
        split->submit_async_ple(model, *ple_table, rows, ple_input)) {
        if (after_signal) after_signal();
        return;
    }
#endif
    if (packed && model.gather_ple_rows(*ple_table, rows, dst)) {
        if (ple_staging) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
        else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
        if (after_signal) after_signal();
        return;
    }
    model.prefetch_rows(*ple_table, rows);
#endif
    read_ple_rows(ple_table, rows, dst, packed, model.is_ple_warm());
    if (ple_staging) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
    else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
    if (after_signal) after_signal();
}
void Runner::advise_ple(int pos, std::span<const int> tokens) {
#if defined(__APPLE__) || defined(_WIN32)
    if (shape.ple_layer < 0 || shape.ple_layer >= shape.layers || memory.token_history.empty() || tokens.empty())
        return;
    auto *table = model.find("per_layer_token_embd.weight");
#ifdef _WIN32
    if (tokens.size() > 8 ||
        !table || !model.has_windows_ple() || table->type != GGML_TYPE_IQ4_NL)
        return;
#else
    if (!table || !table->buffer || !ggml_backend_buffer_is_host(table->buffer))
        return;
#endif
    const size_t total = tokens.size() * shape.moduli.size();
    int small_rows[128];
    std::vector<int> large_rows;
    int *rows = total <= 128 ? small_rows : (large_rows.resize(total), large_rows.data());
    for (int t = 0; t < int(tokens.size()); ++t) {
        uint64_t mixed = uint64_t(tokens[t]) * shape.multipliers[0];
        bool cut = false;
        for (int j = 1; j < shape.ngram; ++j) {
            int back = pos + t - j;
            int prev = back < 0 ? shape.eos : (back < pos ? memory.token_history[back] : tokens[back - pos]);
            cut = cut || prev == shape.eos;
            mixed ^= uint64_t(cut ? shape.eos : prev) * shape.multipliers[j];
            for (int g = 0; g < shape.per_gram; ++g) {
                int h = (j - 1) * shape.per_gram + g;
                rows[t * shape.offsets.size() + h] = int(shape.offsets[h] + mixed % shape.moduli[h]);
            }
        }
    }
#ifdef QWENEDGE_HAS_METAL
    if (split && total <= 128 && split->submit_async_ple_warm(model, *table, {rows, total}))
        return;
#endif
    wait_ple_prefetch();
#if defined(__APPLE__) && defined(QWENEDGE_HAS_METAL)
    // The direct reader already gathers every requested row while warming
    // the row cache. Keep that result for this runner's next group.
    if (memory.metal_batch && tokens.size() >= 256 &&
        table->type == GGML_TYPE_IQ4_NL && ggml_is_contiguous(table)) {
        auto &batch = memory.prefetched_ple;
        batch.table = nullptr;
        batch.rows.assign(rows, rows + total);
        ple_prefetch_future = std::async(std::launch::async, [m = &model, table, &batch] {
            batch.data.resize(batch.rows.size() * table->nb[1]);
            if (m->gather_ple_rows(*table, batch.rows, batch.data.data()))
                batch.table = table;
            else
                m->advise_ple_uncached(*table, batch.rows);
        });
        return;
    }
#endif
#ifdef _WIN32
    // A cached row has no I/O to overlap; avoid a thread and duplicate gathers.
    if (!model.windows_ple_missing({rows, total})) return;
#endif
    std::vector<int> rows_copy(rows, rows + total);
    ple_prefetch_future = std::async(std::launch::async, [m = &model, table, r = std::move(rows_copy)] {
#ifdef _WIN32
        std::vector<unsigned char> staging(r.size() * table->nb[1]);
        if (!m->gather_windows_ple(*table, r, staging.data()))
            throw std::runtime_error("PLE draft prefetch reader became unavailable");
#else
        m->advise_ple_uncached(*table, r);
#endif
    });
#else
    (void)pos;
    (void)tokens;
#endif
}
void Runner::queue_ple_prefetch(int pos, std::span<const int> tokens) {
    next_ple_pos = pos;
    next_ple_tokens.assign(tokens.begin(), tokens.end());
}
void Runner::wait_ple_prefetch() {
    if (ple_prefetch_future.valid()) {
        ple_prefetch_future.get();
    }
}
#ifdef QWENEDGE_HAS_CUDA
struct PleGraphLookup {
    const Shape &shape;
    const Weights *owner = nullptr;
    Tensor *table;
    std::vector<int> &history;
    int tokens;
    std::vector<int> rows;
    void *host_alloc = nullptr;
    PleMailbox *host_box = nullptr;
    PleMailbox *dev_box = nullptr;
    char *host_rows = nullptr;
    const void *dev_rows = nullptr;
    uint32_t expected_seq = 0;
    bool tree_rows = false;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    PleGraphLookup(const Shape &s, const Weights *w, Tensor *weight, std::vector<int> &past, int count)
        : shape(s), owner(w), table(weight), history(past), tokens(count), rows(count * s.moduli.size()) {
        if (count < 1 || count > 16)
            throw std::invalid_argument("Unsupported PLE mailbox token count");
        const size_t header_bytes = (sizeof(PleMailbox) + 127) & ~size_t(127);
        const size_t payload_bytes = rows.size() * table->nb[1];
        check(cudaHostAlloc(&host_alloc, header_bytes + payload_bytes, cudaHostAllocMapped));
        void *dev_raw = nullptr;
        check(cudaHostGetDevicePointer(&dev_raw, host_alloc, 0));
        auto *dev_base = static_cast<char *>(dev_raw);
        std::memset(host_alloc, 0, header_bytes + payload_bytes);
        host_box = static_cast<PleMailbox *>(host_alloc);
        dev_box = reinterpret_cast<PleMailbox *>(dev_base);
        host_rows = static_cast<char *>(host_alloc) + header_bytes;
        dev_rows = dev_base + header_bytes;
    }
    ~PleGraphLookup() {
        if (host_alloc) cudaFreeHost(host_alloc);
    }
};
// The host already has the physical tree and its ancestor hashes. Publish
// the request before launching verification so disk reads can overlap the
// graph launch and the layers preceding PLE. Each plan owns one mailbox.
static void post_tree_ple(PleGraphLookup &p, std::vector<int> &rows) {
    p.rows.swap(rows);
    p.tree_rows = true;
    std::atomic_ref<uint32_t>(p.host_box->published).store(p.expected_seq + 1, std::memory_order_release);
}
bool ple_needs_async_service(const PleGraphLookup &p) {
    return p.tree_rows || p.expected_seq < 4;
}
void service_ple_lookup(PleGraphLookup &p) {
    if (p.host_box->timed_out)
        throw std::runtime_error("PLE mailbox timed out");
    const uint32_t target = ++p.expected_seq;
    std::atomic_ref<uint32_t> published(p.host_box->published);
    std::atomic_ref<uint32_t> completed(p.host_box->completed);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    unsigned spins = 0;
    while (published.load(std::memory_order_acquire) != target) {
        if ((++spins & 1023u) == 0 && std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("Timed out waiting for GPU PLE token publication");
#if defined(_M_X64) || defined(__x86_64__)
        _mm_pause();
#endif
    }
    if (!p.tree_rows) {
        const int pos = p.host_box->pos;
        const int count = std::clamp(int(p.host_box->count), 1, p.tokens);
        hash_ple_rows(p.shape, pos, {p.host_box->tokens, size_t(count)}, p.history, p.rows);
    }
#ifdef _WIN32
    if (p.owner && p.owner->gather_windows_ple(*p.table, p.rows, p.host_rows)) {
        completed.store(target, std::memory_order_release);
        return;
    }
#endif
    const auto *base = static_cast<const char *>(p.table->data);
    const size_t stride = p.table->nb[1];
    if (!p.owner || !p.owner->is_ple_warm())
        prefetch_ple_pages(base, stride, p.rows);
#if defined(_M_X64) || defined(__x86_64__)
    for (size_t j = 0; j < p.rows.size(); ++j) {
        const char *src = base + size_t(p.rows[j]) * stride;
        _mm_prefetch(src, _MM_HINT_T0);
        _mm_prefetch(src + 64, _MM_HINT_T0);
    }
#endif
    for (size_t j = 0; j < p.rows.size(); ++j)
        std::memcpy(p.host_rows + j * stride, base + size_t(p.rows[j]) * stride, stride);
    completed.store(target, std::memory_order_release);
}
void check_ple_lookup(const PleGraphLookup &p) {
    if (p.host_box->timed_out)
        throw std::runtime_error("GPU timed out waiting for PLE mailbox rows");
}
#endif
Tensor *Plan::ple_embedding(Tensor *dependency, Tensor *published) {
    auto *table = ple_table = model.get("per_layer_token_embd.weight");
    bool direct_host = false;
#ifdef _WIN32
    direct_host = model.has_windows_ple();
#endif
    for (size_t h = 0; h < s.offsets.size(); ++h) {
        if (s.offsets[h] > uint64_t(table->ne[1]) || s.moduli[h] > uint64_t(table->ne[1]) - s.offsets[h] ||
            s.offsets[h] + s.moduli[h] > uint64_t(INT32_MAX))
            throw std::runtime_error("Invalid PLE row range");
    }
    Tensor *selected;
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && table->type == GGML_TYPE_IQ4_NL &&
        (direct_host || (table->buffer && ggml_backend_buffer_is_host(table->buffer))) && ggml_is_contiguous(table)) {
        const bool host_tree = tree_verification && direct_host && s.ple_layer > 0 && dependency;
        if (pass == Pass::Verify && (draft_ids || host_tree) && control && !mem.host_buffer && n <= 16) {
            if (host_tree) {
                ple_graph_lookup = std::make_shared<PleGraphLookup>(s, &model, table, mem.token_history, n);
                published = control;
            } else if (!published) {
                ple_graph_lookup = std::make_shared<PleGraphLookup>(s, &model, table, mem.token_history, n);
                published = ple_mailbox_publish(c, ids, positions, ple_graph_lookup->dev_box);
                ggml_backend_sched_set_tensor_backend(sched, published, devices.fast());
                expand(published);
            }
            selected = ple_mailbox_unpack_iq4(c, published, dependency, ple_graph_lookup->dev_box,
                                              ple_graph_lookup->dev_rows, int(table->ne[0]),
                                              n * int(s.offsets.size()));
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        } else {
            ple_input = input(GGML_TYPE_IQ4_NL, int(table->ne[0]), n * int(s.offsets.size()));
            ggml_backend_sched_set_tensor_backend(sched, ple_input, devices.fast());
            ple_staging.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), ggml_nbytes(ple_input)));
            if (!ple_staging) ple_values.resize(ggml_nelements(ple_input));
            selected = unpack_ple_rows(c, ple_input);
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        }
    } else
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && table->type == GGML_TYPE_IQ4_NL && table->buffer &&
        ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table)) {
        ple_input = input(GGML_TYPE_IQ4_NL, int(table->ne[0]), n * int(s.offsets.size()));
        ggml_backend_sched_set_tensor_backend(sched, ple_input, devices.fast());
        ple_values.resize((ggml_nbytes(ple_input) + sizeof(float) - 1) / sizeof(float));
        selected = metal_ple_iq4(c, ple_input, dependency);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
    } else
#endif
    {
        hash_rows = input(GGML_TYPE_I32, n * int(s.offsets.size()));
        selected = ggml_get_rows(c, table, hash_rows);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    }
    return ggml_reshape_2d(c, selected, table->ne[0] * s.offsets.size(), n);
}
Tensor *Plan::ple(int i, Tensor *x, Tensor *emb) {
    auto gamma = [&](const char *key) { return ggml_reshape_2d(c, weight(i, key), s.hidden, s.hc); };
    auto *key = ggml_reshape_3d(c, project(i, "ple_key.weight", emb), s.hidden, s.hc, n);
    auto *q = norm(x, gamma("ple_norm_query.weight"));
    auto *score =
        ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, norm(key, gamma("ple_norm_key.weight")), q)),
                   1.f / std::sqrt(float(s.hidden)));
    auto *magnitude = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, score), 1e-6f, INFINITY));
    auto *gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, score), magnitude));
    auto *v = ggml_repeat_4d(c, ggml_reshape_3d(c, project(i, "ple_value.weight", emb), s.hidden, 1, n),
                             s.hidden, s.hc, n, 1);
    auto *gated = ggml_mul(c, v, gate);
    int channels = s.hidden * s.hc;
    auto *normed = norm(gated, gamma("ple_norm_conv.weight"));
    auto *kernel = weight(i, "ple_conv1d.weight");
    int h = (int(kernel->ne[0]) - 1) * s.ngram;
    auto *state = mem.layers[i].ple;
    int slots = pass == Pass::Prefill ? 1 : std::min(n, mem.slots);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && h <= 24 &&
        kernel->type == GGML_TYPE_F16 && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(normed) && ggml_is_contiguous(gated) &&
        ggml_is_contiguous(x)) {
        auto *out = metal_ple_conv(c, normed, state, snapshot_index(), kernel, gated, x, s.ngram, slots, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && n <= 8 && h + n <= 24 &&
        kernel->type == GGML_TYPE_F16 && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(normed) && ggml_is_contiguous(gated) &&
        ggml_is_contiguous(x)) {
        auto *out = ple_state_convolution(c, normed, state, snapshot_index(), kernel, gated, x, s.ngram, slots, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (tree_verification) throw std::runtime_error("CUDA tree requires supported PLE convolution geometry");
#endif
    auto *fresh = ggml_transpose(c, ggml_reshape_2d(c, normed, channels, n));
    auto *previous = ggml_reshape_2d(c, ggml_get_rows(c, state, snapshot_index()), h, channels);
    auto *padded = ggml_concat(c, previous, fresh, 0);
    for (int j = 0; j < slots; ++j) {
        auto *src = ggml_view_2d(c, padded, h, channels, padded->nb[1], (n - j) * sizeof(float));
        auto *dst = ggml_view_2d(c, state, h, channels, h * sizeof(float), j * state->nb[1]);
        expand(ggml_cpy(c, src, dst));
    }
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && kernel->type == GGML_TYPE_F16 && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(padded) && ggml_is_contiguous(gated) && ggml_is_contiguous(x)) {
        auto *out = ple_convolution(c, padded, kernel, gated, x);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
    Tensor *conv = nullptr;
    for (int j = 0; j < kernel->ne[0]; ++j) {
        auto *shifted = ggml_view_2d(c, padded, n, channels, padded->nb[1], j * s.ngram * sizeof(float));
        auto *tap = ggml_cont(c, ggml_view_2d(c, kernel, 1, channels, kernel->nb[1], j * kernel->nb[0]));
        tap = ggml_reshape_1d(c, tap, channels);
        if (tap->type != GGML_TYPE_F32)
            tap = ggml_cast(c, tap, GGML_TYPE_F32);
        auto *term = ggml_mul(c, ggml_cont(c, ggml_transpose(c, shifted)), tap);
        conv = conv ? ggml_add(c, conv, term) : term;
    }
    return ggml_add(c, x, ggml_add(c, gated, ggml_reshape_3d(c, ggml_silu(c, conv), s.hidden, s.hc, n)));
}
void Plan::qwen4() {
    if (!ids) ids = input(GGML_TYPE_I32, n);
    bool need_dense_mask = false;
    for (int i = 0; i < s.layers; ++i) {
        if (!s.recurrent[i] && (s.swa.empty() || !s.swa[i]) &&
            !(mem.kv_ssd && mem.layers[i].pooled_index_keys) &&
            !(mem.layers[i].index_keys && window > s.index_budget))
            need_dense_mask = true;
    }
    if (need_dense_mask)
        mask = make_mask(0);
    if (!s.swa.empty()) swa_mask = make_mask(s.window);
    auto *emb = token_rows(target.get("token_embd.weight"));
    auto *x = ggml_repeat_4d(c, ggml_reshape_3d(c, emb, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    Tensor *ple_pending = nullptr, *ple_emb = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && pass == Pass::Verify && draft_ids && control && !mem.host_buffer && n <= 16 &&
        s.ple_layer > 0) {
        auto *table = model.get("per_layer_token_embd.weight");
        if (table->type == GGML_TYPE_IQ4_NL && table->buffer && ggml_backend_buffer_is_host(table->buffer) &&
            ggml_is_contiguous(table)) {
            ple_graph_lookup = std::make_shared<PleGraphLookup>(s, &model, table, mem.token_history, n);
            ple_pending = ple_mailbox_publish(c, ids, positions, ple_graph_lookup->dev_box);
            ggml_backend_sched_set_tensor_backend(sched, ple_pending, devices.fast());
            expand(ple_pending);
        }
    }
#else
    if (s.ple_layer >= 0 && s.ple_layer < s.layers) {
        // Gather file-backed rows before the GPU backbone unless overlapped with Layer 0 on Metal.
        bool defer_ple = false;
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && pass == Pass::Verify && split && s.ple_layer > 0) {
            auto *table = model.get("per_layer_token_embd.weight");
            defer_ple = table->type == GGML_TYPE_IQ4_NL && table->buffer &&
                        ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table);
        }
#endif
        if (!defer_ple) {
            ple_emb = ple_embedding(nullptr, nullptr);
            expand(ple_emb);
        }
    }
#endif
    Tensor *next_norm = nullptr;
#ifdef QWENEDGE_HAS_METAL
    if (pass == Pass::Prefill && mem.metal_batch &&
        n > (prefill_shape.dense_first ? s.index_budget : mem.metal_batch.chunk_rows))
        x = grouped_prefill(x, ple_emb);
    else
#endif
        for (int i = 0; i < s.layers; ++i)
            x = qwen4_layer(i, x, ple_emb, ple_pending, next_norm, true);
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden * s.hc, n, f->nb[1], 0)));
    // Feature taps and MTP history above still see the complete prompt.
    // Only the last prompt position feeds the output head.
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    if (devices.gpu && (pass == Pass::Prefill || pass == Pass::WarmPrefill))
        x = ggml_view_3d(c, x, s.hidden, s.hc, 1, x->nb[1], x->nb[2], (x->ne[2] - 1) * x->nb[2]);
#endif
    auto *output = mix(x, -1, "output_hc", nullptr, next_norm);
    if (output->ne[1] > 1 && (pass == Pass::Prefill || pass == Pass::WarmPrefill))
        output = ggml_view_2d(c, output, s.hidden, 1, output->nb[1], (output->ne[1] - 1) * output->nb[1]);
    picks = qwen4_pick(output);
    ggml_set_output(picks);
    expand(picks);
}

Tensor *Plan::qwen4_layer(int i, Tensor *x, Tensor *ple_emb, Tensor *ple_pending, Tensor *&next_norm, bool capture) {
    if (i == s.ple_layer)
        x = ple(i, x, ple_emb ? ple_emb : ple_embedding(x, ple_pending));
    Tensor *inj = nullptr;
    auto *a = mix(x, i, "hc_attn", &inj, next_norm);
    // Qwen4 DFlash2 was trained on the next layer's normalized HC attention mix.
    if (capture && i > 0 && mem.layers[i - 1].feature) {
        auto *f = mem.layers[i - 1].feature;
        if (!captured_features.empty()) captured_features[i - 1] = a;
        else if (n > f->ne[1]) {
            GGML_ASSERT(pass == Pass::Prefill);
            const int first = feature_row_start(n, int(f->ne[1]));
            auto *tail = ggml_view_2d(c, a, s.hidden, n - first, a->nb[1], size_t(first) * a->nb[1]);
            expand(ggml_cpy(c, tail, f));
        } else expand(ggml_cpy(c, a, ggml_view_2d(c, f, s.hidden, n, f->nb[1], 0)));
    }
    next_norm = nullptr;
    auto *attention_result = s.recurrent[i] ? linear(i, a) : attention(i, a);
    x = combine(x, attention_result, inj);
    auto *f = mix(x, i, "hc_ffn", &inj);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && n <= 8 &&
        (target.resident_backbone || (split && split->supports_direct_routed(i, n))) &&
        !active_rows && s.hidden == 2048 && s.hc == 4 && s.used == 8 && ggml_is_contiguous(x)) {
        Tensor *s_down = nullptr, *s_gate = nullptr;
        auto *routed = ffn(i, f, &s_down, &s_gate);
        if (routed && s_down && s_gate && ggml_is_contiguous(s_down) &&
            routed->op == GGML_OP_CUSTOM && routed->op_params[6] == SM_EXPERT_SUM) {
            Tensor *next_gamma = nullptr;
            if (i + 1 < s.layers && i + 1 != s.ple_layer)
                next_gamma = ggml_reshape_2d(c, weight(i + 1, "hc_attn_norm.weight"), s.hidden, s.hc);
            else if (i + 1 == s.layers && pass != Pass::Prefill && pass != Pass::WarmPrefill)
                next_gamma = ggml_reshape_2d(c, model.get("output_hc_norm.weight"), s.hidden, s.hc);
            auto *node = metal_expert_hc_combine(c, x, routed->src[0], routed->src[1], s_down, s_gate, inj,
                                                 next_gamma, s.eps, x, next_norm);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
            return x;
        }
    }
#endif
    return combine(x, ffn(i, f), inj);
}

namespace {
// Sort only completed causal blocks. The unfinished tail is always visible.
void select_blocks(Tensor *dst, int ith, int nth, void *data) {
    auto *scores = dst->src[0];
    auto *p = static_cast<const int *>(dst->src[1]->data);
    auto *score = static_cast<const float *>(scores->data);
    auto *mask = static_cast<ggml_fp16_t *>(dst->data);
    int pool = int(intptr_t(data) & 0xffff), top = int(uintptr_t(data) >> 16);
    std::vector<int> order(scores->ne[0]);
    for (int row = ith; row < dst->ne[1]; row += nth) {
        int visible = p[row] + 1, complete = visible / pool;
        auto *out = mask + row * dst->ne[0];
        std::fill_n(out, dst->ne[0], ggml_fp16_t(0xfc00));
        if (complete <= top) {
            std::fill_n(out, visible, ggml_fp16_t(0));
            continue;
        }
        const float *probs = score + row * scores->ne[0];
        std::iota(order.begin(), order.begin() + complete, 0);
        std::partial_sort(
            order.begin(), order.begin() + top, order.begin() + complete,
            [&](int a, int b) { return probs[a] == probs[b] ? a < b : probs[a] > probs[b]; });
        for (int j = 0; j < top; ++j)
            std::fill_n(out + order[j] * pool, pool, ggml_fp16_t(0));
        std::fill(out + complete * pool, out + visible, ggml_fp16_t(0));
    }
}
// CPU fallbacks for compact incremental QSA index pooling & cell selection.
void update_index_keys_cpu(Tensor *dst, int ith, int, void *userdata) {
    if (ith != 0) return;
    auto *k_raw = dst->src[0];
    auto *raw_ring = dst->src[1];
    auto *pooled = dst->src[2];
    auto *k_norm = dst->src[3];
    auto *positions = dst->src[4];
    const int d = int(k_raw->ne[0]), n_tokens = int(k_raw->ne[1]);
    const int ring_cap = int(raw_ring->ne[1]), max_groups = int(pooled->ne[1]);
    const int rot_dims = dst->op_params[6];
    float eps = 1e-6f, theta_scale = 1.0f;
    std::memcpy(&eps, dst->op_params + 7, sizeof(float));
    std::memcpy(&theta_scale, dst->op_params + 14, sizeof(float));

    const auto *pos = static_cast<const int32_t *>(positions->data);
    const auto *norm_w = static_cast<const float *>(k_norm->data);
    auto *ring_f16 = static_cast<ggml_fp16_t *>(raw_ring->data);
    auto *pool_f16 = static_cast<ggml_fp16_t *>(pooled->data);

    for (int r = 0; r < n_tokens; ++r) {
        const auto *src = reinterpret_cast<const float *>(static_cast<const char *>(k_raw->data) + size_t(r) * k_raw->nb[1]);
        int slot = pos[r] % ring_cap;
        if (slot < 0) slot += ring_cap;
        auto *ring_row = ring_f16 + size_t(slot) * d;
        for (int j = 0; j < d; ++j) ring_row[j] = ggml_fp32_to_fp16(src[j]);
    }
    const int b_start = pos[0] / 4, b_end = (pos[0] + n_tokens) / 4;
    std::vector<float> buf(static_cast<size_t>(d));
    for (int b = b_start; b < b_end && b < max_groups; ++b) {
        float sq = 0.0f;
        for (int j = 0; j < d; ++j) {
            float sum = 0.0f;
            for (int m = 0; m < 4; ++m)
                sum += ggml_fp16_to_fp32(ring_f16[size_t((4 * b + m) % ring_cap) * d + j]);
            buf[j] = sum * 0.25f;
            sq += buf[j] * buf[j];
        }
        const float inv = 1.0f / std::sqrt(sq / float(d) + eps);
        for (int j = 0; j < d; ++j) buf[j] = buf[j] * inv * norm_w[j];
        auto *out = pool_f16 + size_t(b) * d;
        const int half_rot = rot_dims / 2;
        for (int j = 0; j < half_rot; ++j) {
            const float th = float(4 * b) * std::pow(theta_scale, float(j));
            const float c = std::cos(th), sn = std::sin(th);
            out[j] = ggml_fp32_to_fp16(buf[j] * c - buf[j + half_rot] * sn);
            out[j + half_rot] = ggml_fp32_to_fp16(buf[j] * sn + buf[j + half_rot] * c);
        }
        for (int j = rot_dims; j < d; ++j) out[j] = ggml_fp32_to_fp16(buf[j]);
    }
    *static_cast<int32_t *>(dst->data) = 1;
    (void)userdata;
}

void select_cells_cpu(Tensor *dst, int ith, int nth, void *data) {
    auto *scores = dst->src[0];
    const auto *p = static_cast<const int *>(dst->src[1]->data);
    const int pool = int(intptr_t(data) & 0xffff), top = int(uintptr_t(data) >> 16);
    const int n_sel = int(dst->ne[0]);
    std::vector<int> order(static_cast<size_t>(scores->ne[0]));
    for (int row = ith; row < dst->ne[1]; row += nth) {
        const int visible = p[row] + 1, complete = visible / pool;
        auto *out = reinterpret_cast<int32_t *>(static_cast<char *>(dst->data) + size_t(row) * dst->nb[1]);
        std::fill_n(out, n_sel, -1);
        if (complete <= top) {
            for (int c = 0; c < std::min(visible, n_sel); ++c) out[c] = c;
            continue;
        }
        const auto *probs = reinterpret_cast<const float *>(
            static_cast<const char *>(scores->data) + size_t(row) * scores->nb[1]);
        std::iota(order.begin(), order.begin() + complete, 0);
        std::partial_sort(
            order.begin(), order.begin() + top, order.begin() + complete,
            [&](int a, int b) {
                const float va = std::max(probs[a], 0.0f), vb = std::max(probs[b], 0.0f);
                return va == vb ? a < b : va > vb;
            });
        std::sort(order.begin(), order.begin() + top);
        for (int j = 0; j < top; ++j)
            for (int m = 0; m < pool; ++m)
                out[j * pool + m] = order[j] * pool + m;
        for (int m = 0; m < pool - 1 && complete * pool + m < visible; ++m)
            out[top * pool + m] = complete * pool + m;
    }
}
} // namespace

Tensor *Plan::store_index_keys(int i, Tensor *x) {
    if (mem.layers[i].pooled_index_keys) {
        const int r = s.ratios[i + s.first_layer];
        auto *k_raw = project(i, "indexer.k_proj.weight", x);
        auto *k_norm = weight(i, "indexer.k_norm.weight");
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        if (tree_verification) {
            auto *pending = mem.layers[i].tree_index_keys;
            if (!pending) throw std::runtime_error("Missing tree index scratch");
            auto *saved = ggml_cpy(c, k_raw, ggml_view_2d(c, pending, s.index_dim, n, pending->nb[1], 0));
            expand(saved);
            return saved;
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && !mem.host_buffer && k_norm->type == GGML_TYPE_F32) {
            auto *upd = qsa_cuda_update_index_keys(c, k_raw, mem.layers[i].index_keys,
                                                   mem.layers[i].pooled_index_keys, k_norm,
                                                   positions, r, s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, upd, devices.fast());
            expand(upd);
            return upd;
        }
#endif
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && k_norm->type == GGML_TYPE_F32 && s.index_dim == 128) {
            auto *upd = metal_qsa_update_index_keys(c, k_raw, mem.layers[i].index_keys,
                                                    mem.layers[i].pooled_index_keys, k_norm,
                                                    positions, r, s.rot, s.eps, s.base);
            if (upd->src[4]->op == GGML_OP_CUSTOM)
                ggml_backend_sched_set_tensor_backend(sched, upd->src[4], devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, upd, devices.fast());
            expand(upd);
            return upd;
        }
#endif
        Tensor *args[]{k_raw, mem.layers[i].index_keys, mem.layers[i].pooled_index_keys, k_norm, positions};
        auto *upd = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 5, update_index_keys_cpu, 1, nullptr);
        const float theta_scale = std::pow(s.base, -2.0f / float(s.rot));
        upd->op_params[6] = s.rot;
        std::memcpy(upd->op_params + 7, &s.eps, sizeof(float));
        std::memcpy(upd->op_params + 14, &theta_scale, sizeof(float));
        ggml_backend_sched_set_tensor_backend(sched, upd, devices.cpu.get());
        expand(upd);
        return upd;
    }
    auto *raw =
        ggml_set_rows(c, mem.layers[i].index_keys, project(i, "indexer.k_proj.weight", x), positions);
    expand(raw);
    return raw;
}

Tensor *Plan::qsa_head_scores(Tensor *raw, int groups, int heads, int rows) {
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && raw->type == GGML_TYPE_F32 && raw->nb[0] == sizeof(float)) {
        auto *sum = metal_qsa_relu_sum(c, raw, groups, heads, rows);
        ggml_backend_sched_set_tensor_backend(sched, sum, devices.fast());
        return sum;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && heads > 1 && raw->type == GGML_TYPE_F32 &&
        ggml_is_matrix(raw) && ggml_is_contiguous(raw) && raw->ne[0] == groups &&
        raw->ne[1] == int64_t(heads) * rows) {
        auto *sum = qsa_relu_sum(c, raw, heads);
        ggml_backend_sched_set_tensor_backend(sched, sum, devices.fast());
        return sum;
    }
#endif
    auto *scores = ggml_relu(c, raw);
    Tensor *sum = nullptr;
    for (int j = 0; j < heads; ++j) {
        auto *v = ggml_view_2d(c, scores, groups, rows, heads * scores->nb[1], j * scores->nb[1]);
        sum = sum ? ggml_add(c, sum, v) : ggml_cont(c, v);
    }
    return sum;
}
Tensor *Plan::qsa_select(int i, Tensor *x, Tensor *index_dep) {
    const int r = s.ratios[i + s.first_layer], d = s.index_dim, heads = s.index_heads;
    const int groups = (window + r - 1) / r;
    auto *pooled = ggml_view_2d(c, mem.layers[i].pooled_index_keys, d, groups,
                                mem.layers[i].pooled_index_keys->nb[1], 0);
    auto *q = ggml_reshape_3d(c, project(i, "indexer.q_proj.weight", x), d, heads, n);
    q = rope(norm(q, weight(i, "indexer.q_norm.weight")));
    const int top = s.index_budget / r;
    const int raw_n_sel = top * r + (r - 1);
#ifdef QWENEDGE_HAS_METAL
    const int n_sel = ((!mem.kv_ssd || mem.kv_ssd->metal()) && devices.gpu && !mem.host_buffer)
        ? ((raw_n_sel + 31) & ~31) : raw_n_sel;
#else
    const int n_sel = raw_n_sel;
#endif

    int rank_tile = groups > 16384 ? 32 : 64;
#ifdef QWENEDGE_HAS_METAL
    // Five linear rows have 20 index queries, using the same MM reduction
    // geometry as prefill. Shorter verifies can dispatch MV instead. A tree
    // also needs the per-branch correction below and is not monotonic.
    const bool linear_five = pass == Pass::Verify && !tree_verification && n == 5;
    const bool fast_index = ((pass == Pass::Prefill && n >= 16) || linear_five) &&
                            mem.metal_batch &&
                            d == 128 && heads == 4 && top == 512 && r == 4 &&
                            groups % 64 == 0 && groups <= 65536 && q->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(q) && sm_device_has_mpp() && sm_device_has_ssd_qsa();
    if (fast_index) rank_tile = 256;
#endif
    auto select_tile = [&](Tensor *q_flat, Tensor *pos_tile, int rows) -> Tensor * {
#ifdef QWENEDGE_HAS_METAL
        if (fast_index && (rows >= 16 || linear_five)) {
            auto *scores = metal_ssd_qsa_scores(c, pooled, q_flat, pos_tile, index_dep);
            if (linear_five) ggml_backend_sched_set_tensor_backend(sched, scores->src[1], devices.fast());
            auto *sel = metal_qsa_select_cells(c, scores, pos_tile, n_sel, r, top, nullptr, true);
            ggml_backend_sched_set_tensor_backend(sched, scores, devices.fast());
            ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            return sel;
        }
#endif
        auto *total = qsa_head_scores(mm(pooled, q_flat), groups, heads, rows);
#ifdef QWENEDGE_HAS_METAL
        if (tree_verification) {
            auto *q3 = ggml_reshape_3d(c, q_flat, d, heads, rows);
            total = metal_tree_index_scores(c, total, q3, index_dep, mem.layers[i].index_keys,
                weight(i, "indexer.k_norm.weight"), positions, tree_rows, r, s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, total, devices.fast());
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && !mem.host_buffer && s.index_budget >= r) {
            if (!ggml_is_contiguous(total))
                total = ggml_cont(c, total);
            auto *sel = qsa_cuda_select_cells(c, total, pos_tile, index_dep, r, top);
            ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            return sel;
        }
#endif
#ifdef QWENEDGE_HAS_METAL
        if (devices.gpu && !mem.host_buffer && groups > 0 && s.index_budget >= r) {
            // Keep the small-row score reduction used by verification, but
            // use the parallel cutoff and stable compaction for both layouts.
            const bool parallel_verify = pass == Pass::Verify && mem.metal_batch &&
                                    r == 4 && top == 512 && groups <= 65536 && ggml_is_contiguous(total) &&
                                    sm_device_has_mpp() && sm_device_has_ssd_qsa();
            auto *sel = metal_qsa_select_cells(c, total, pos_tile, n_sel, r, top, index_dep, parallel_verify);
            ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            if (tree_verification) {
                sel = metal_tree_cells(c, sel, positions, tree_rows);
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
            }
            return sel;
        }
#endif
        Tensor *args[]{total, pos_tile, index_dep};
        auto packed = uintptr_t(top) << 16 | unsigned(r);
        auto *sel = ggml_custom_4d(c, GGML_TYPE_I32, n_sel, rows, 1, 1, args, index_dep ? 3 : 2,
                                   select_cells_cpu, GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
        ggml_backend_sched_set_tensor_backend(sched, sel, devices.cpu.get());
        return sel;
    };

    if (groups > 256 && n > rank_tile) {
        auto *q2 = ggml_reshape_2d(c, q, d, heads * n);
#ifdef QWENEDGE_HAS_METAL
        if (fast_index && pass == Pass::Prefill) {
            if (auto *sel = metal_ssd_qsa_tiled(c, pooled, q2, positions, index_dep, prefill_scratch)) {
                ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
                return sel;
            }
        }
#endif
        std::vector<Tensor *> parts;
        parts.reserve((n + rank_tile - 1) / rank_tile);
        for (int first = 0; first < n; first += rank_tile) {
            const int rows = std::min(rank_tile, n - first);
            auto *qt = ggml_view_2d(c, q2, d, heads * rows, q2->nb[1], size_t(first * heads) * q2->nb[1]);
            auto *pt = ggml_view_1d(c, positions, rows, size_t(first) * sizeof(int32_t));
            parts.push_back(select_tile(qt, pt, rows));
        }
        while (parts.size() > 1) {
            std::vector<Tensor *> merged;
            merged.reserve((parts.size() + 1) / 2);
            for (size_t k = 0; k < parts.size(); k += 2) {
                if (k + 1 < parts.size()) {
                    auto *cat = ggml_concat(c, parts[k], parts[k + 1], 1);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
                    if (devices.gpu && !mem.host_buffer && s.index_budget >= r)
                        ggml_backend_sched_set_tensor_backend(sched, cat, devices.fast());
#endif
                    merged.push_back(cat);
                } else {
                    merged.push_back(parts[k]);
                }
            }
            parts.swap(merged);
        }
        return parts[0];
    }
    return select_tile(ggml_reshape_2d(c, q, d, heads * n), positions, n);
}


std::pair<Tensor *, Tensor *> Plan::project_qsa_kv(int i, Tensor *x) {
    auto *k = rope(norm(ggml_reshape_3d(c, project(i, "attn_k.weight", x), s.head_dim, s.kv_heads, n),
                        weight(i, "attn_k_norm.weight")));
    auto *v = ggml_reshape_3d(c, project(i, "attn_v.weight", x), s.head_dim, s.kv_heads, n);
    return {k, v};
}

Tensor *Plan::attention_qsa(int i, Tensor *x) {
    const int global_layer = i + s.first_layer;
    const int r = s.ratios[global_layer];
    const bool gated = model.architecture.gated_query;
    const bool cpu = mem.host_buffer && mem.layers[i].pooled_index_keys->buffer == mem.host_buffer.get();
    bool packed_gate = false;
#ifdef QWENEDGE_HAS_CUDA
    if (s.hc > 1 && devices.gpu && pass == Pass::Verify && n <= 4)
        packed_gate = gated && weight(i, "attn_output.weight")->type == GGML_TYPE_Q8_0;
#endif

    // Compute QSA index update + sparse selection first so decode mailbox overlaps host/SSD I/O with QKV math.
    auto *idx_dep = store_index_keys(i, x);
    bool select = window > s.index_budget;
#ifdef QWENEDGE_HAS_METAL
    if (prefill_shape.dense_first && !chunk_index) select = false;
#endif
    Tensor *sel = select ? qsa_select(i, x, idx_dep) : nullptr;
#ifdef QWENEDGE_HAS_METAL
    const bool metal_qsa = mem.metal_batch && (pass == Pass::Prefill || pass == Pass::Verify);
    if (metal_qsa && mem.kv_ssd && pass == Pass::Verify) {
        if (!sel) sel = metal_qsa_dense_cells(c, positions, tree_rows, window);
        ggml_backend_sched_set_tensor_backend(sched, sel, devices.fast());
        const auto &view = mem.kv_ssd->metal_layer(global_layer);
        kv_direct = window <= view.direct_rows;
        if (!kv_direct) {
            kv_selection_width = int(sel->ne[0]);
            auto *table = ggml_view_2d(c, view.selected, sel->ne[0], n, sel->nb[1], 0);
            auto *published = metal_ssd_publish_selection(c, sel, table);
            ggml_backend_sched_set_tensor_backend(sched, published, devices.fast());
            kv_fence(global_layer, true, view.selected, published);
            sel = ggml_view_2d(c, view.mapped, sel->ne[0], n, sel->nb[1], 0);
        }
    }
#endif

    const bool use_mailbox = mem.kv_ssd && pass != Pass::Prefill && pass != Pass::WarmPrefill &&
                             mem.kv_ssd->can_use_mailbox(devices, cpu, global_layer, n, s.index_budget, r);
    Tensor *pub_node = nullptr;
    if (use_mailbox) {
        pub_node = mem.kv_ssd->mailbox_publish_gather(c, sched, devices, global_layer, window,
                                                      s.index_budget, r, positions,
                                                      sel ? sel : idx_dep, sel != nullptr);
        expand(pub_node);
    }

    auto *full = project(i, "attn_q.weight", x, !packed_gate);
    const size_t stride = s.head_dim * full->nb[0] * (gated ? 2 : 1);
    auto *q = ggml_view_3d(c, full, s.head_dim, s.heads, n, stride, full->nb[1], 0);
    q = rope(norm(q, weight(i, "attn_q_norm.weight")));
    auto [k_cur, v_cur] = project_qsa_kv(i, x);

    auto perm = [&](Tensor *t) { return ggml_permute(c, t, 0, 2, 1, 3); };
    const float scale = 1.f / std::sqrt(float(s.head_dim));
    Tensor *a = nullptr;

#ifdef QWENEDGE_HAS_METAL
    if (metal_qsa) {
        if (mem.kv_ssd) {
            a = metal_ssd_attention(global_layer, q, k_cur, v_cur, sel);
        } else {
            auto *keys = cache(mem.layers[i].k, k_cur);
            auto *values = cache(mem.layers[i].v, v_cur);
            a = metal_qsa_attention(q, keys, values, sel);
        }
    } else
#endif
    if (use_mailbox) {
        auto tile = mem.kv_ssd->mailbox_finish_gather(c, sched, devices, global_layer, window,
                                                      s.index_budget, r, pub_node, k_cur, v_cur);
        auto *keys = perm(tile.k), *values = perm(tile.v);
        auto attend = [&](Tensor *query, Tensor *visible) {
            return ggml_flash_attn_ext(c, perm(query), keys, values, visible, scale, 0, 0);
        };
        if (pass == Pass::Verify && n > 1) {
            for (int row = 0; row < n; ++row) {
                auto *q_one = ggml_view_3d(c, q, q->ne[0], q->ne[1], 1, q->nb[1], q->nb[2], size_t(row) * q->nb[2]);
                auto *m_one = ggml_view_2d(c, tile.mask, tile.cap, 1, tile.mask->nb[1], size_t(row) * tile.mask->nb[1]);
                auto *one = attend(q_one, m_one);
                a = a ? ggml_concat(c, a, one, 2) : one;
            }
        } else {
            a = attend(q, tile.mask);
        }
    } else {
        const int max_tile = mem.kv_ssd->max_prefill_tile_rows(window);
        const int tile_rows = (sel && n > max_tile) ? max_tile : n;
        Tensor *written_dep = nullptr;
        if (tile_rows < n) {
            written_dep = mem.kv_ssd->write_batch(c, sched, devices, global_layer, k_cur, v_cur, positions, sel);
            expand(written_dep);
        }

        int next_prefill_layer = -1;
        if (pass == Pass::Prefill && n >= 128 && window > s.index_budget) {
            for (int j = i + 1; j < s.layers; ++j) {
                if (!s.recurrent[j] && s.ratios[j + s.first_layer] > 0) {
                    next_prefill_layer = j + s.first_layer;
                    break;
                }
            }
        }

        for (int first = 0; first < n; first += tile_rows) {
            const int rows = std::min(tile_rows, n - first);
            auto *q_tile = rows == n
                ? q
                : ggml_view_3d(c, q, q->ne[0], q->ne[1], rows, q->nb[1], q->nb[2], size_t(first) * q->nb[2]);
            auto *pos_tile = rows == n
                ? positions
                : ggml_view_1d(c, positions, rows, size_t(first) * sizeof(int32_t));
            auto *sel_tile = (!sel || rows == n)
                ? sel
                : ggml_view_2d(c, sel, sel->ne[0], rows, sel->nb[1], size_t(first) * sel->nb[1]);

            auto tile = mem.kv_ssd->gather_tile(c, sched, devices, global_layer, window, s.index_budget, r,
                                                k_cur, v_cur, positions, written_dep, sel_tile, pos_tile,
                                                first == 0 ? next_prefill_layer : -1, first + rows == n);
            auto *keys = perm(tile.k), *values = perm(tile.v);
            auto attend = [&](Tensor *query, Tensor *visible) {
                auto *res = ggml_flash_attn_ext(c, perm(query), keys, values, visible, scale, 0, 0);
                if (cpu || !devices.gpu)
                    ggml_backend_sched_set_tensor_backend(sched, res, devices.cpu.get());
                return res;
            };

            Tensor *part = nullptr;
            if (pass == Pass::Verify && devices.gpu && !cpu && rows > 1) {
                for (int row = 0; row < rows; ++row) {
                    auto *q_one = ggml_view_3d(c, q_tile, q_tile->ne[0], q_tile->ne[1], 1,
                                               q_tile->nb[1], q_tile->nb[2], size_t(row) * q_tile->nb[2]);
                    auto *m_one = ggml_view_2d(c, tile.mask, tile.cap, 1,
                                               tile.mask->nb[1], size_t(row) * tile.mask->nb[1]);
                    auto *one = attend(q_one, m_one);
                    part = part ? ggml_concat(c, part, one, 2) : one;
                }
            } else {
                part = attend(q_tile, tile.mask);
            }
            a = a ? ggml_concat(c, a, part, 2) : part;
        }
    }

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
    auto *out = project(i, "attn_output.weight", a);
#ifdef QWENEDGE_HAS_METAL
    if (metal_qsa && gated && ((pass == Pass::Prefill && n >= 256) ||
                              (pass == Pass::Verify && n <= 8 && !tree_verification)))
        metal_fuse_ssd_gate(out);
#endif
    return out;
}
Tensor *Plan::qsa(int i, Tensor *x) {
    int r = s.ratios[i + s.first_layer], d = s.index_dim, heads = s.index_heads,
        groups = (window + r - 1) / r;
    auto *raw = store_index_keys(i, x);
    if (window <= s.index_budget)
        return mask;
#ifdef QWENEDGE_HAS_METAL
    if (tree_verification) {
        auto *selected = qsa_select(i, x, raw);
        auto *visible = metal_qsa_selected_mask(c, selected, window);
        ggml_backend_sched_set_tensor_backend(sched, visible, devices.fast());
        return visible;
    }
#endif
    Tensor *pooled = nullptr;
    Tensor *index_dep = nullptr;
    if (mem.layers[i].pooled_index_keys) {
        pooled = ggml_view_2d(c, mem.layers[i].pooled_index_keys, d, groups,
                              mem.layers[i].pooled_index_keys->nb[1], 0);
        index_dep = raw;
    } else {
        auto *all = ggml_view_2d(c, raw, d, groups * r, raw->nb[1], 0);
        auto *rows = ggml_cast(c, all, GGML_TYPE_F32);
        for (int j = 0; j < r; ++j) {
            auto *part = ggml_view_2d(c, rows, d, groups, r * rows->nb[1], j * rows->nb[1]);
            pooled = pooled ? ggml_add(c, pooled, part) : ggml_cont(c, part);
        }
        pooled = ggml_scale(c, pooled, 1.f / r);
        pooled = norm(pooled, weight(i, "indexer.k_norm.weight"));
        auto *pp = ggml_cast(c, ggml_arange(c, 0, float(groups * r), float(r)), GGML_TYPE_I32);
        pooled = ggml_rope_ext(c, ggml_reshape_3d(c, pooled, d, 1, groups), pp, nullptr, s.rot,
                               GGML_ROPE_TYPE_NEOX, 0, s.base, 1, 0, 1, 32, 1);
        pooled = ggml_reshape_2d(c, ggml_cast(c, pooled, GGML_TYPE_F16), d, groups);
    }
    auto *q = ggml_reshape_3d(c, project(i, "indexer.q_proj.weight", x), d, heads, n);
    q = rope(norm(q, weight(i, "indexer.q_norm.weight")));
    auto *total = qsa_head_scores(mm(pooled, ggml_reshape_2d(c, q, d, heads * n)), groups, heads, n);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && groups > 0 && s.index_budget >= r) {
        auto *node = metal_qsa_mask(c, total, positions, window, r, s.index_budget / r, index_dep);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return node;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && groups > 0 && s.index_budget >= r) {
        if (tree_verification) {
            if (r != 4 || !index_dep) throw std::runtime_error("CUDA tree requires pooled QSA with ratio four");
            total = cuda_tree_index_scores(c, total, q, index_dep, mem.layers[i].index_keys,
                weight(i, "indexer.k_norm.weight"), positions, tree_rows, s.rot, s.eps, s.base);
            ggml_backend_sched_set_tensor_backend(sched, total, devices.fast());
        }
        auto *node = qsa_block_mask(c, total, positions, window, r, s.index_budget / r, index_dep);
        ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        if (tree_verification) {
            node = cuda_tree_mask(c, positions, tree_rows, window, 0, node);
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        }
        return node;
    }
#endif
    Tensor *args[] = {total, positions};
    auto packed = uintptr_t(s.index_budget / r) << 16 | unsigned(r);
    auto *selected = ggml_custom_4d(c, GGML_TYPE_F16, window, n, 1, 1, args, 2, select_blocks,
                                    GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
    ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    return selected;
}
} // namespace qwenedge::native
