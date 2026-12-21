#include "dflash_ops.hpp"
#include "dflash_tree.hpp"
#include "dflash_policy.hpp"
#include "backend/metal/dispatch.h"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/dflash.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace qwenedge::native {
namespace {
constexpr int candidates = 16, selector_rank = 256;
using Pair = std::pair<float, int32_t>;
bool better(Pair a, Pair b) { return a.first > b.first || (a.first == b.first && a.second < b.second); }
float bf16(uint16_t v) { uint32_t bits = uint32_t(v) << 16; float f; std::memcpy(&f, &bits, 4); return f; }

void evaluate(ggml_tensor *out, int ith, int nth, void *) {
    const auto *a = out->src[0];
    const auto *b = out->src[1];
    const int kind = out->op_params[6];
    if (kind == SM_DFLASH_CONV) {
        const int h = int(out->ne[0]), rows = int(out->ne[1]), groups = h / 16;
        const int phase = out->op_params[7];
        const auto *x = static_cast<const float *>(a->data);
        const auto *dy = static_cast<const float *>(b->data);
        const auto *base = static_cast<const float *>(out->src[2]->data);
        const auto *res = static_cast<const float *>(out->src[3]->data);
        auto *dst = static_cast<float *>(out->data);
        for (int row = ith; row < rows; row += nth) for (int c = 0; c < h; ++c) {
            const int slot = 2 * phase, g = c / 16;
            float v = x[row * h + c] * (base[slot * h + c] + dy[row * 4 * groups + slot * groups + g]);
            if (row) v += x[(row - 1) * h + c] *
                (base[(slot + 1) * h + c] + dy[row * 4 * groups + (slot + 1) * groups + g]);
            dst[row * h + c] = phase ? v + res[row * h + c] : v;
        }
    } else if (kind == SM_DFLASH_POSITIONS) {
        const auto *pos = static_cast<const int32_t *>(a->data);
        auto *dst = static_cast<int32_t *>(out->data);
        for (int i = ith; i < ggml_nelements(out); i += nth) dst[i] = pos[i] % out->op_params[7];
    } else if (kind == SM_DFLASH_GATHER_KV) {
        const auto *past = static_cast<const ggml_fp16_t *>(a->data);
        const auto *cur = static_cast<const float *>(b->data);
        const int pos = *static_cast<const int32_t *>(out->src[2]->data);
        const int old = std::min(pos, out->op_params[7] - 1), start = pos - old;
        const int h = int(out->ne[0]), span = int(out->ne[1]), ring = int(a->ne[1]);
        auto *dst = static_cast<ggml_fp16_t *>(out->data);
        for (int row = ith; row < span; row += nth) for (int d = 0; d < h; ++d) {
            dst[row * h + d] = row < old ? past[((start + row) % ring) * h + d]
                : row < old + b->ne[1] ? ggml_fp32_to_fp16(cur[(row - old) * h + d]) : ggml_fp16_t(0);
        }
    } else if (kind == SM_DFLASH_MASK) {
        const int pos = *static_cast<const int32_t *>(a->data);
        const int old = std::min(pos, out->op_params[7] - 1);
        auto *dst = static_cast<ggml_fp16_t *>(out->data);
        for (int row = ith; row < out->ne[1]; row += nth) {
            // Each query advances the sliding window, even though the gathered
            // ring starts at the anchor's oldest visible position.
            const int first = std::max(0, old + row + 1 - out->op_params[7]);
            const int last = old + (out->op_params[15] ? row : int(out->ne[1]) - 1);
            for (int col = 0; col < out->ne[0]; ++col)
                dst[row * out->ne[0] + col] = col <= last && (col >= old || col >= first)
                    ? ggml_fp16_t(0) : ggml_fp16_t(0xfc00);
        }
    } else if (kind == SM_DFLASH_CANDIDATES) {
        const int vocab = out->op_params[7], shards = int(out->ne[0] / (2 * candidates));
        const int width = (vocab + shards - 1) / shards;
        auto *dst = static_cast<float *>(out->data);
        for (int job = ith; job < out->ne[1] * shards; job += nth) {
            const int row = job / shards, shard = job % shards;
            const auto *logits = reinterpret_cast<const float *>(static_cast<const char *>(a->data) + row * a->nb[1]);
            std::vector<Pair> values;
            const auto *token_ids = b ? static_cast<const int32_t *>(b->data) : nullptr;
            const bool tiled_ids = token_ids && out->op_params[13] == 256;
            for (int id = shard * width; id < std::min((shard + 1) * width, vocab); ++id)
                if (std::isfinite(logits[id])) {
                    int token = tiled_ids ? (token_ids[id >> 8] * 256 + (id & 255))
                                          : (token_ids ? token_ids[id] : id);
                    if (out->op_params[15] && id >= DFlashVocabulary::leading)
                        token += DFlashVocabulary::trailing - DFlashVocabulary::leading;
                    values.emplace_back(logits[id], token);
                }
            const int count = std::min(candidates, int(values.size()));
            std::partial_sort(values.begin(), values.begin() + count, values.end(), better);
            float *result = dst + job * 2 * candidates;
            auto *ids = reinterpret_cast<int32_t *>(result + candidates);
            for (int k = 0; k < candidates; ++k) {
                result[k] = k < count ? values[k].first : -INFINITY;
                ids[k] = k < count ? values[k].second : INT32_MAX;
            }
        }
    } else if (kind == SM_DFLASH_SELECT && ith == 0) {
        const int rows = int(b->ne[1]), vocab = out->op_params[7], shards = int(a->ne[0] / (2 * candidates));
        float cap; std::memcpy(&cap, out->op_params + 15, 4);
        const auto *partial = static_cast<const float *>(a->data);
        const auto *hidden = static_cast<const float *>(b->data);
        const auto *pred = static_cast<const uint16_t *>(out->src[2]->data);
        const auto *succ = static_cast<const uint16_t *>(out->src[3]->data);
        int previous = *static_cast<const int32_t *>(out->src[4]->data);
        auto *ids = static_cast<int32_t *>(out->data);
        auto *rates = reinterpret_cast<float *>(ids + rows);
        for (int row = 0; row < rows; ++row) {
            std::vector<Pair> values;
            for (int shard = 0; shard < shards; ++shard) {
                const float *part = partial + (row * shards + shard) * 2 * candidates;
                const auto *pi = reinterpret_cast<const int32_t *>(part + candidates);
                for (int k = 0; k < candidates; ++k) if (pi[k] >= 0 && pi[k] < vocab && std::isfinite(part[k])) values.emplace_back(part[k], pi[k]);
            }
            const int count = std::min(candidates, int(values.size()));
            std::partial_sort(values.begin(), values.begin() + count, values.end(), better);
            if (!count || previous < 0 || previous >= vocab) {
                ids[row] = previous = -1; rates[row] = 0; continue;
            }
            Pair best{-INFINITY, INT32_MAX};
            for (int k = 0; k < count; ++k) {
                float edge = 0;
                for (int d = 0; d < selector_rank; ++d)
                    edge += bf16(pred[previous * selector_rank + d]) * hidden[row * selector_rank + d] *
                            bf16(succ[values[k].second * selector_rank + d]);
                float score = values[k].first + edge;
                values[k].first = cap > 0 ? cap * std::tanh(score / cap) : score;
                if (std::isfinite(values[k].first) && better(values[k], best)) best = values[k];
            }
            float sum = 0;
            for (int k = 0; k < count; ++k) sum += std::exp(values[k].first - best.first);
            previous = ids[row] = best.second < vocab ? best.second : -1;
            rates[row] = std::isfinite(sum) && sum > 0 ? 1.f / sum : 0.f;
        }
    }
}

ggml_tensor *operation(ggml_context *c, qwenedge_metal_op kind, ggml_type type, int64_t cols, int64_t rows,
                        std::initializer_list<ggml_tensor *> sources) {
    ggml_tensor *src[GGML_MAX_SRC]; std::copy(sources.begin(), sources.end(), src);
    auto *t = ggml_custom_4d(c, type, cols, rows, 1, 1, src, sources.size(), evaluate,
                            GGML_N_TASKS_MAX, nullptr);
    t->op_params[6] = kind;
    // Parameters 0..5 contain the CPU callback; 8..13 are the CUDA callback.
    // Keep DFlash metadata in 6, 7 and 15. Metal uses 14 for its dispatch tag.
#ifdef QWENEDGE_HAS_METAL
    t->op_params[14] = QWENEDGE_METAL_TAG;
#endif
#ifdef QWENEDGE_HAS_CUDA
    dflash_cuda_attach(t);
#endif
    return t;
}
} // namespace

ggml_tensor *dflash_tree(ggml_context *c, ggml_tensor *logits, ggml_tensor *hidden,
                        ggml_tensor *pred, ggml_tensor *succ, ggml_tensor *request, ggml_tensor *tiles) {
#ifndef QWENEDGE_HAS_METAL
    throw std::runtime_error("DFlash tree selection currently requires Metal");
#endif
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && logits->ne[1] >= 1 &&
                logits->ne[1] <= QWENEDGE_DFLASH_PROPOSAL_TOKENS && ggml_is_contiguous(logits));
    GGML_ASSERT(hidden->type == GGML_TYPE_F32 && hidden->ne[0] == 256 && hidden->ne[1] == logits->ne[1]);
    GGML_ASSERT(pred->type == GGML_TYPE_BF16 && succ->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(hidden) && ggml_is_contiguous(pred) && ggml_is_contiguous(succ));
    GGML_ASSERT(ggml_nbytes(request) == sizeof(DFlashTreeRequest));
    auto *out = tiles
        ? operation(c, SM_DFLASH_TREE, GGML_TYPE_I32, DFlashTreeWorkspace{}.bytes / 4, 1,
                    {logits, hidden, pred, succ, request, tiles})
        : operation(c, SM_DFLASH_TREE, GGML_TYPE_I32, DFlashTreeWorkspace{}.bytes / 4, 1,
                    {logits, hidden, pred, succ, request});
#ifdef QWENEDGE_HAS_METAL
    out->op_params[7] = int(sm_dflash_selector_shards());
    if (tiles) out->op_params[13] = 256;
#endif
    return out;
}

ggml_tensor *dflash_conv(ggml_context *c, ggml_tensor *x, ggml_tensor *dynamic,
                         ggml_tensor *base, ggml_tensor *residual, bool finish) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dynamic) && ggml_is_contiguous(base));
    GGML_ASSERT(x->ne[0] % 16 == 0 && dynamic->ne[0] == x->ne[0] / 4 && dynamic->ne[1] == x->ne[1]);
    GGML_ASSERT(ggml_nelements(base) == 4 * x->ne[0] && ggml_are_same_shape(x, residual));
    auto *t = operation(c, SM_DFLASH_CONV, GGML_TYPE_F32, x->ne[0], x->ne[1], {x, dynamic, base, residual});
    t->op_params[7] = finish;
    return t;
}
ggml_tensor *dflash_positions(ggml_context *c, ggml_tensor *positions, int capacity) {
    auto *t = operation(c, SM_DFLASH_POSITIONS, GGML_TYPE_I32, ggml_nelements(positions), 1, {positions});
    t->op_params[7] = capacity;
    return t;
}
ggml_tensor *dflash_gather_kv(ggml_context *c, ggml_tensor *ring, ggml_tensor *current,
                              ggml_tensor *positions, int columns, int sliding) {
    GGML_ASSERT(ring->type == GGML_TYPE_F16 && current->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(ring) && ggml_is_contiguous(current));
    auto *t = operation(c, SM_DFLASH_GATHER_KV, GGML_TYPE_F16, ring->ne[0], columns, {ring, current, positions});
    t->op_params[7] = sliding;
    return t;
}
ggml_tensor *dflash_mask(ggml_context *c, ggml_tensor *positions, int columns, int sliding, bool causal) {
    auto *t = operation(c, SM_DFLASH_MASK, GGML_TYPE_F16, columns, ggml_nelements(positions), {positions});
    t->op_params[7] = sliding; t->op_params[15] = causal;
    return t;
}
ggml_tensor *dflash_candidates(ggml_context *c, ggml_tensor *logits, int vocabulary, int shards,
                              ggml_tensor *token_ids, bool subset) {
    GGML_ASSERT(shards > 0 && (!subset || (!token_ids && vocabulary == DFlashVocabulary::columns)));
    GGML_ASSERT(vocabulary >= candidates && vocabulary <= logits->ne[0] && logits->type == GGML_TYPE_F32);
    const bool tiled_ids = token_ids && token_ids->type == GGML_TYPE_I32 &&
                           token_ids->ne[0] * 256 == vocabulary;
    GGML_ASSERT(!token_ids || tiled_ids || (token_ids->type == GGML_TYPE_I32 && token_ids->ne[0] >= vocabulary));
    auto *t = operation(c, SM_DFLASH_CANDIDATES, GGML_TYPE_F32, shards * 2 * candidates, logits->ne[1],
                        token_ids ? std::initializer_list<ggml_tensor *>{logits, token_ids} : std::initializer_list<ggml_tensor *>{logits});
    t->op_params[7] = vocabulary;
    t->op_params[13] = tiled_ids ? 256 : 0;
    t->op_params[15] = subset;
#ifdef QWENEDGE_HAS_METAL
    t->op_params[8] = shards;
    t->op_params[9] = int(logits->nb[1] / sizeof(float));
    t->op_params[10] = subset ? DFlashVocabulary::leading : vocabulary;
    t->op_params[11] = subset ? DFlashVocabulary::trailing : vocabulary;
#endif
    return t;
}
ggml_tensor *dflash_select(ggml_context *c, ggml_tensor *partial, ggml_tensor *hidden,
                           ggml_tensor *pred, ggml_tensor *succ, ggml_tensor *anchor,
                           int vocabulary, float softcap, ggml_tensor *&picks, ggml_tensor *&confidence,
                           MappedDflashCodebooks *mapped) {
    GGML_ASSERT(hidden->type == GGML_TYPE_F32 && hidden->ne[0] == selector_rank && ggml_is_contiguous(hidden));
    GGML_ASSERT(pred->type == GGML_TYPE_BF16 && succ->type == GGML_TYPE_BF16);
    GGML_ASSERT(pred->ne[0] == selector_rank && pred->ne[1] == vocabulary && ggml_are_same_shape(pred, succ));
    const int64_t rows = hidden->ne[1];
    int64_t storage = 2 * rows;
#ifdef QWENEDGE_HAS_CUDA
    // Align the output, then reserve unary scores, candidate IDs and pair scores.
    storage = (storage + 31) / 32 * 32 + rows * 2 * candidates + (1 + (rows - 1) * candidates) * candidates;
#endif
    auto *t = operation(c, SM_DFLASH_SELECT, GGML_TYPE_I32, storage, 1,
                         mapped ? std::initializer_list<ggml_tensor *>{partial, hidden, anchor} :
                                  std::initializer_list<ggml_tensor *>{partial, hidden, pred, succ, anchor});
#ifdef QWENEDGE_HAS_CUDA
    if (mapped) dflash_cuda_attach(t, mapped);
#else
    GGML_ASSERT(!mapped);
#endif
    t->op_params[7] = vocabulary;
#ifdef QWENEDGE_HAS_CUDA
    t->op_params[14] = 0;
#endif
    std::memcpy(t->op_params + 15, &softcap, 4);
    picks = ggml_view_1d(c, t, hidden->ne[1], 0);
    confidence = ggml_view_1d(c, t, hidden->ne[1], hidden->ne[1] * sizeof(int32_t));
    confidence->type = GGML_TYPE_F32;
    return t;
}
} // namespace qwenedge::native
