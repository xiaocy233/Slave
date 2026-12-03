#include "graph.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace slave::native {
Tensor *Plan::mix(Tensor *x, int i, std::string name, Tensor **inject) {
    auto w = [&](const char *part) {
        auto key = name + "_" + part + ".weight";
        return i < 0 ? model.get(key) : weight(i, key.c_str());
    };
    auto *normalized = norm(x, ggml_reshape_2d(c, w("norm"), s.hidden, s.hc));
    auto *flattened = ggml_reshape_2d(c, normalized, s.hidden * s.hc, n);
    auto *lo = ggml_silu(c, ggml_scale(c, mm(w("down"), flattened), 1.f / s.hc));
    auto *gate = ggml_reshape_3d(c, mm(w("up"), lo), s.hidden, s.hc, n);
    if (inject)
        *inject = mm(w("inject"), flattened);
    return ggml_dsv4_hc_pre_gated(c, normalized, gate, 1.f / s.hc);
}
Tensor *Plan::combine(Tensor *residual, Tensor *output, Tensor *inject) {
    auto *w = ggml_scale(c, ggml_sigmoid(c, ggml_scale(c, inject, 1.f / s.hc)), 2.f);
    return ggml_dsv4_hc_post(c, output, residual, w, nullptr);
}
void Plan::hash(int pos, std::span<const int> tokens) {
    auto &history = mem.token_history;
    std::copy(tokens.begin(), tokens.end(), history.begin() + pos);
    std::vector<int> rows(n * s.moduli.size());
    for (int t = 0; t < n; ++t) {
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
    ggml_backend_tensor_set(hash_rows, rows.data(), 0, rows.size() * sizeof(int));
}
Tensor *Plan::ple(int i, Tensor *x) {
    auto *table = model.get("per_layer_token_embd.weight");
    hash_rows = input(GGML_TYPE_I32, n * int(s.offsets.size()));
    auto *selected = ggml_get_rows(c, table, hash_rows);
    ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    auto *emb = ggml_reshape_2d(c, selected, table->ne[0] * s.offsets.size(), n);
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
    auto *fresh =
        ggml_transpose(c, ggml_reshape_2d(c, norm(gated, gamma("ple_norm_conv.weight")), channels, n));
    auto *kernel = weight(i, "ple_conv1d.weight");
    int h = (int(kernel->ne[0]) - 1) * s.ngram;
    auto *state = mem.layers[i].ple;
    auto *previous = ggml_reshape_2d(c, ggml_get_rows(c, state, snapshot_index()), h, channels);
    auto *padded = ggml_concat(c, previous, fresh, 0);
    int slots = pass == Pass::Prefill ? 1 : std::min(n, mem.slots);
    for (int j = 0; j < slots; ++j) {
        auto *src = ggml_view_2d(c, padded, h, channels, padded->nb[1], (n - j) * sizeof(float));
        auto *dst = ggml_view_2d(c, state, h, channels, h * sizeof(float), j * state->nb[1]);
        expand(ggml_cpy(c, src, dst));
    }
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
    ids = input(GGML_TYPE_I32, n);
    mask = input(GGML_TYPE_F16, window, n);
    auto *emb = ggml_get_rows(c, target.get("token_embd.weight"), ids);
    auto *x = ggml_repeat_4d(c, ggml_reshape_3d(c, emb, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    for (int i = 0; i < s.layers; ++i) {
        if (i == s.ple_layer)
            x = ple(i, x);
        Tensor *inj = nullptr;
        auto *a = mix(x, i, "hc_attn", &inj);
        x = combine(x, s.recurrent[i] ? linear(i, a) : attention(i, a), inj);
        auto *f = mix(x, i, "hc_ffn", &inj);
        x = combine(x, ffn(i, f), inj);
    }
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden * s.hc, n, f->nb[1], 0)));
    auto *output = mix(x, -1, "output_hc", nullptr);
    if (pass == Pass::Prefill)
        output = ggml_view_2d(c, output, s.hidden, 1, output->nb[1], (n - 1) * output->nb[1]);
    picks = ggml_argmax(c, mm(target.get("output.weight"), output));
    ggml_set_output(picks);
    expand(picks);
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
} // namespace
Tensor *Plan::qsa(int i, Tensor *x) {
    int r = s.ratios[i + s.first_layer], d = s.index_dim, heads = s.index_heads,
        groups = (window + r - 1) / r;
    auto *raw =
        ggml_set_rows(c, mem.layers[i].index_keys, project(i, "indexer.k_proj.weight", x), positions);
    expand(raw);
    if (window <= s.index_budget)
        return mask;
    auto *all = ggml_view_2d(c, raw, d, groups * r, raw->nb[1], 0);
    auto *rows = ggml_cast(c, all, GGML_TYPE_F32);
    Tensor *pooled = nullptr;
    for (int j = 0; j < r; ++j) {
        auto *part = ggml_view_2d(c, rows, d, groups, r * rows->nb[1], j * rows->nb[1]);
        pooled = pooled ? ggml_add(c, pooled, part) : ggml_cont(c, part);
    }
    pooled = norm(ggml_scale(c, pooled, 1.f / r), weight(i, "indexer.k_norm.weight"));
    auto *pp = ggml_cast(c, ggml_arange(c, 0, float(groups * r), float(r)), GGML_TYPE_I32);
    pooled = ggml_rope_ext(c, ggml_reshape_3d(c, pooled, d, 1, groups), pp, nullptr, s.rot,
                           GGML_ROPE_TYPE_NEOX, 0, s.base, 1, 0, 1, 32, 1);
    pooled = ggml_reshape_2d(c, ggml_cast(c, pooled, GGML_TYPE_F16), d, groups);
    auto *q = ggml_reshape_3d(c, project(i, "indexer.q_proj.weight", x), d, heads, n);
    q = rope(norm(q, weight(i, "indexer.q_norm.weight")));
    auto *scores = ggml_relu(c, mm(pooled, ggml_reshape_2d(c, q, d, heads * n)));
    Tensor *total = nullptr;
    for (int j = 0; j < heads; ++j) {
        auto *v = ggml_view_2d(c, scores, groups, n, heads * scores->nb[1], j * scores->nb[1]);
        total = total ? ggml_add(c, total, v) : ggml_cont(c, v);
    }
    Tensor *args[] = {total, positions};
    auto packed = uintptr_t(s.index_budget / r) << 16 | unsigned(r);
    auto *selected = ggml_custom_4d(c, GGML_TYPE_F16, window, n, 1, 1, args, 2, select_blocks,
                                    GGML_N_TASKS_MAX, reinterpret_cast<void *>(packed));
    ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    return selected;
}
} // namespace slave::native
