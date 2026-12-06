#include "graph.hpp"
#include "runtime/env.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdlib>
#include <cstring>
#ifdef SLAVE_HAS_CUDA
#include "ggml-cuda.h"
#include "backend/cuda/dispatch.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/linear/dense.hpp"
#endif

namespace slave::native {
Tensor *Plan::qwen4_pick(Tensor *x) {
    auto *w = target.output_weight();
#ifdef SLAVE_HAS_CUDA
    const char *option = std::getenv(x->ne[1] == 1 ? "SLAVE_Q4_VOCAB_TILES" : "SLAVE_Q4_VERIFY_TILES");
    auto *subset = source && s.first_layer ? source->proposal_tiles : nullptr;
    const bool collect = mem.proposal_tiles && (pass == Pass::Prefill || pass == Pass::Verify);
    const bool fused_pruning = env_flag("SLAVE_Q4_FUSED_VOCAB");
    if ((!subset && !collect || fused_pruning) && option && devices.gpu && target.canonical_q6 && x->ne[1] <= 4 && x->type == GGML_TYPE_F32 &&
        ggml_is_matrix(x) && x->ne[0] == 2048 && dense_q6_weight(w)) {
        const int tiles = std::atoi(option);
        if ((tiles == 1 || tiles == 2 || tiles == 4 || tiles == 8) &&
            ((!subset && !collect) || target.mtp_tile_width % (tiles * 8) == 0)) {
            auto *packed = round_quantize(c,x);
            auto *picked = vocabulary_argmax(c,w,packed,tiles,subset,target.mtp_tile_width,target.q6_planes.contains(w));
            for (auto *node : {packed,picked->src[0],picked}) ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
            if (collect) select_proposal_tiles(picked->src[0], target.mtp_tile_width / (tiles * 8));
            return picked;
        }
    }
    if (source && source->proposal_tiles && s.first_layer) {
        auto *tiles = source->proposal_tiles;
        auto *packed = round_quantize(c, x);
        auto *scores = vocabulary_subset(c, w, packed, tiles, target.mtp_tile_width, target.q6_planes.contains(w));
        auto *local = ggml_argmax(c, scores);
        auto *global = vocabulary_token(c, local, tiles, target.mtp_tile_width);
        for (auto *node : {packed, scores, local, global})
            ggml_backend_sched_set_tensor_backend(sched, node, devices.fast());
        return global;
    }
    if (mem.proposal_tiles && (pass == Pass::Prefill || pass == Pass::Verify)) {
        auto *logits = mm(w, x);
        select_proposal_tiles(logits);
        return ggml_argmax(c, logits);
    }
#endif
    return ggml_argmax(c,mm(w,x));
}

Tensor *Plan::mix(Tensor *&x, int i, std::string name, Tensor **inject) {
    const int rows = int(x->ne[2]);
    auto w = [&](const char *part) {
        auto key = name + "_" + part + ".weight";
        return i < 0 ? model.get(key) : weight(i, key.c_str());
    };
    auto *gamma = ggml_reshape_2d(c, w("norm"), s.hidden, s.hc);
    auto *merged = i >= 0 ? model.find(model.layer_name(i + s.first_layer, (name + "_down_inject.weight").c_str())) : nullptr;
    Tensor *normalized = nullptr, *packed = nullptr, *lo = nullptr, *injection = nullptr;
#ifdef SLAVE_HAS_CUDA
    Tensor *packed_low = nullptr;
#endif
#ifdef SLAVE_HAS_CUDA
    if (devices.gpu && rows <= 8 && s.hidden == 2048 && merged && merged->type == GGML_TYPE_Q8_0 &&
        merged->buffer && !ggml_backend_buffer_is_host(merged->buffer) && gamma->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && env_flag("SLAVE_Q4_HC_NORM",true)) {
        const bool post = inject && std::getenv("SLAVE_Q4_HC_POST_NORM") && x->op == GGML_OP_DSV4_HC_POST &&
                          !x->src[3] && ggml_is_contiguous(x->src[0]) && ggml_is_contiguous(x->src[1]) &&
                          ggml_is_contiguous(x->src[2]);
        auto *node = hc_norm_q8(c,x,gamma,s.eps,normalized,packed,post ? &x : nullptr);
        ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
    }
#endif
    if (!normalized) normalized = norm(x, gamma);
    auto *flattened = ggml_reshape_2d(c, normalized, s.hidden * s.hc, rows);
    Tensor *low = nullptr;
    if (merged) {
        const int rank = int(w("up")->ne[0]);
        if (merged->ne[0] != flattened->ne[0] || merged->ne[1] != rank + s.hc)
            throw std::runtime_error("Invalid merged hyperconnection projection");
        Tensor *both = nullptr;
#ifdef SLAVE_HAS_CUDA
        if (packed) {
            const char *option = std::getenv("SLAVE_Q4_HC_DOWN_WARPS");
            const int warps = option ? std::atoi(option) : 0;
            if (rows <= 4 && merged->ne[0] == 8192 && (warps == 4 || warps == 8))
                both = hc_q8_down(c,merged,packed,warps,std::getenv("SLAVE_Q4_HC_DOWN_STAGE") != nullptr);
            else both = round_q8_product(c, merged, packed);
            ggml_backend_sched_set_tensor_backend(sched,both,devices.fast());
        }
#endif
        if (!both) both = mm(merged, flattened);
#ifdef SLAVE_HAS_CUDA
        if (devices.gpu && rows <= 8 && env_flag("SLAVE_Q4_HC_ACT",true)) {
            const bool pack = rank % 32 == 0 && rows <= 4 && env_flag("SLAVE_Q4_HC_PACK") && env_flag("SLAVE_Q4_HC_MIX",true);
            auto *node = hc_activate(c, both, s.hc, lo, injection, pack ? &packed_low : nullptr);
            ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
            if (inject) *inject = injection;
        } else
#endif
        {
            both = ggml_scale(c, both, 1.f / s.hc);
            low = ggml_view_2d(c, both, rank, rows, both->nb[1], 0);
            if (rows > 1) low = ggml_cont(c, low);
            if (inject) {
                injection = ggml_view_2d(c, both, s.hc, rows, both->nb[1], size_t(rank)*sizeof(float));
                if (rows > 1) injection = ggml_cont(c, injection);
            }
        }
    } else {
        low = ggml_scale(c, mm(w("down"), flattened), 1.f / s.hc);
        if (inject) injection = ggml_scale(c, mm(w("inject"), flattened), 1.f / s.hc);
    }
    if (!lo) {
        lo = ggml_silu(c, low);
        if (inject) *inject = ggml_scale(c, ggml_sigmoid(c, injection), 2.f);
    }
    auto *up = w("up");
#ifdef SLAVE_HAS_CUDA
    if (devices.gpu && rows <= 4 && s.hidden == 2048 && s.hc == 4 && up->ne[0] == 256 &&
        up->ne[1] == 8192 && up->type == GGML_TYPE_Q8_0 && up->buffer && !ggml_backend_buffer_is_host(up->buffer) &&
        ggml_is_contiguous(normalized) && ggml_is_contiguous(up) && env_flag("SLAVE_Q4_HC_MIX",true)) {
        auto *a = packed_low ? packed_low : round_quantize(c,lo);
        auto *out = hc_q8_mix(c,up,a,normalized);
        ggml_backend_sched_set_tensor_backend(sched,a,devices.fast());
        ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
        return out;
    }
#endif
    auto *gate = ggml_reshape_3d(c, mm(up, lo), s.hidden, s.hc, rows);
    return ggml_dsv4_hc_pre_gated(c, normalized, gate, 1.f / s.hc);
}
Tensor *Plan::combine(Tensor *residual, Tensor *output, Tensor *inject) {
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
static void read_ple_rows(Tensor *table, std::span<const int> rows, float *dst, bool packed = false) {
    const auto width = size_t(table->ne[0]);
    auto decode = ggml_get_type_traits(table->type)->to_float;
    for (size_t j = 0; j < rows.size(); ++j) {
        const auto *src = static_cast<const char *>(table->data) + size_t(rows[j]) * table->nb[1];
        if (packed) std::memcpy(reinterpret_cast<char *>(dst) + j*table->nb[1], src, table->nb[1]);
        else decode(src, dst + j * width, width);
    }
}
void Plan::hash(int pos, std::span<const int> tokens) {
    auto &rows = ple_indices;
    rows.resize(tokens.size() * s.moduli.size());
    hash_ple_rows(s, pos, tokens, mem.token_history, rows);
    if (!ple_input) {
        ggml_backend_tensor_set(hash_rows, rows.data(), 0, rows.size() * sizeof(int));
        return;
    }
    const auto bytes = ggml_nbytes(ple_input);
    auto *dst = ple_staging ? static_cast<float *>(ggml_backend_buffer_get_base(ple_staging.get())) : ple_values.data();
    read_ple_rows(ple_table, rows, dst, ple_input->type == GGML_TYPE_IQ4_NL);
    if (ple_staging) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
    else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
}
#ifdef SLAVE_HAS_CUDA
struct PleGraphLookup {
    const Shape &shape;
    Tensor *table;
    std::vector<int> &history;
    int tokens;
    bool packed;
    std::vector<int> rows;
    Buffer staging;
    int *control;
    float *values;
    cudaStream_t worker = nullptr;
    cudaEvent_t begin = nullptr, done = nullptr;
    PleGraphLookup(const Shape &s, Tensor *weight, std::vector<int> &past, int count)
        : shape(s), table(weight), history(past), tokens(count), packed(env_flag("SLAVE_Q4_PLE_PACKED")),
          rows(count*s.moduli.size()) {
        const size_t row_bytes = packed ? table->nb[1] : table->ne[0]*sizeof(float);
        const size_t bytes = (count+1)*sizeof(int) + rows.size()*row_bytes;
        staging.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), bytes));
        if (!staging) throw std::bad_alloc();
        control = static_cast<int *>(ggml_backend_buffer_get_base(staging.get()));
        values = reinterpret_cast<float *>(control + count + 1);
    }
    ~PleGraphLookup() {
        if (done) cudaEventDestroy(done);
        if (begin) cudaEventDestroy(begin);
        if (worker) cudaStreamDestroy(worker);
    }
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    void enable_overlap() {
        check(cudaStreamCreateWithFlags(&worker,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&begin,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    }
    static void CUDART_CB gather(void *ctx) {
        auto &p = *static_cast<PleGraphLookup *>(ctx);
        hash_ple_rows(p.shape, p.control[0], {p.control+1, size_t(p.tokens)}, p.history, p.rows);
        read_ple_rows(p.table, p.rows, p.values, p.packed);
    }
    static void start(Tensor *out, cudaStream_t stream, void *ctx) {
        auto &p = *static_cast<PleGraphLookup *>(ctx);
        check(cudaMemcpyAsync(p.control, out->src[1]->data, sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(p.control+1, out->src[0]->data, p.tokens*sizeof(int), cudaMemcpyDeviceToHost, stream));
        if (p.worker) {
            check(cudaEventRecord(p.begin,stream));
            check(cudaStreamWaitEvent(p.worker,p.begin,0));
            check(cudaLaunchHostFunc(p.worker,gather,ctx));
            check(cudaEventRecord(p.done,p.worker));
        } else check(cudaLaunchHostFunc(stream,gather,ctx));
    }
    static void finish(Tensor *out, cudaStream_t stream, void *ctx) {
        auto &p = *static_cast<PleGraphLookup *>(ctx);
        if (p.worker) check(cudaStreamWaitEvent(stream,p.done,0));
        check(cudaMemcpyAsync(out->data, p.values, ggml_nbytes(out), cudaMemcpyHostToDevice, stream));
    }
    static void launch(Tensor *out, cudaStream_t stream, void *ctx) {
        start(out,stream,ctx);
        finish(out,stream,ctx);
    }
};
#endif
Tensor *Plan::ple(int i, Tensor *x, Tensor *pending) {
    auto *table = model.get("per_layer_token_embd.weight");
    Tensor *selected;
#ifdef SLAVE_HAS_CUDA
    if (devices.gpu && table->type == GGML_TYPE_IQ4_NL &&
        table->buffer && ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table)) {
        for (size_t h=0; h<s.offsets.size(); ++h) {
            if (s.offsets[h] > uint64_t(table->ne[1]) || s.moduli[h] > uint64_t(table->ne[1])-s.offsets[h] ||
                s.offsets[h]+s.moduli[h] > uint64_t(INT32_MAX))
                throw std::runtime_error("Invalid PLE row range");
        }
        const bool packed = env_flag("SLAVE_Q4_PLE_PACKED");
        const auto transfer_type = packed ? GGML_TYPE_IQ4_NL : GGML_TYPE_F32;
        if (pass == Pass::Verify && draft_ids && env_flag("SLAVE_Q4_SINGLE_GRAPH",true)) {
            if (!pending) ple_graph_lookup = std::make_shared<PleGraphLookup>(s, table, mem.token_history, n);
            Tensor *inputs[]{pending ? pending : ids, pending ? x : positions};
            selected = ggml_custom_4d(c, transfer_type, table->ne[0], n * s.offsets.size(), 1, 1,
                inputs, 2, [](Tensor *, int, int, void *) { GGML_ABORT("PLE lookup requires CUDA"); }, 1, nullptr);
            slave_cuda_attach(selected,pending ? PleGraphLookup::finish : PleGraphLookup::launch,ple_graph_lookup.get());
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        } else {
        ple_table = table;
        ple_input = input(transfer_type, int(table->ne[0]), n * int(s.offsets.size()));
        ggml_backend_sched_set_tensor_backend(sched, ple_input, devices.fast());
        ple_staging.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), ggml_nbytes(ple_input)));
        if (!ple_staging) ple_values.resize(ggml_nelements(ple_input));
        selected = ple_input;
        }
        if (packed) {
            selected = unpack_ple_rows(c, selected);
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        }
    } else
#endif
    {
        hash_rows = input(GGML_TYPE_I32, n * int(s.offsets.size()));
        selected = ggml_get_rows(c, table, hash_rows);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    }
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
#ifdef SLAVE_HAS_CUDA
    const char *conv_mode = std::getenv("SLAVE_Q4_PLE_CONV");
    if (devices.gpu && conv_mode && std::atoi(conv_mode) >= (n <= 8 ? 1 : 2) &&
        kernel->type == GGML_TYPE_F16 && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(padded) && ggml_is_contiguous(gated) && ggml_is_contiguous(x)) {
        auto *out = ple_convolution(c,padded,kernel,gated,x);
        ggml_backend_sched_set_tensor_backend(sched,out,devices.fast());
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
    mask = make_mask(0);
    if (!s.swa.empty()) swa_mask = make_mask(s.window);
    auto *emb = token_rows(target.get("token_embd.weight"));
    auto *x = ggml_repeat_4d(c, ggml_reshape_3d(c, emb, s.hidden, 1, n), s.hidden, s.hc, n, 1);
    Tensor *ple_pending = nullptr;
#ifdef SLAVE_HAS_CUDA
    if (devices.gpu && pass == Pass::Verify && draft_ids && s.ple_layer > 0 &&
        env_flag("SLAVE_Q4_SINGLE_GRAPH",true) && env_flag("SLAVE_Q4_PLE_OVERLAP")) {
        auto *table = model.get("per_layer_token_embd.weight");
        if (table->type == GGML_TYPE_IQ4_NL && table->buffer && ggml_backend_buffer_is_host(table->buffer) &&
            ggml_is_contiguous(table)) {
            ple_graph_lookup = std::make_shared<PleGraphLookup>(s,table,mem.token_history,n);
            ple_graph_lookup->enable_overlap();
            Tensor *inputs[]{ids,positions};
            ple_pending = ggml_custom_4d(c,GGML_TYPE_I32,1,1,1,1,inputs,2,
                [](Tensor *,int,int,void *) { GGML_ABORT("PLE lookup requires CUDA"); },1,nullptr);
            slave_cuda_attach(ple_pending,PleGraphLookup::start,ple_graph_lookup.get());
            ggml_backend_sched_set_tensor_backend(sched,ple_pending,devices.fast());
            expand(ple_pending);
        }
    }
#endif
    predict_before_attention = split && pass == Pass::Verify && split->predicts_before_attention();
    for (int i = 0; i < s.layers; ++i) {
        if (i == s.ple_layer)
            x = ple(i, x, ple_pending);
        Tensor *inj = nullptr;
        auto *a = mix(x, i, "hc_attn", &inj);
        if (predict_before_attention && split->predicts(i)) {
            auto *estimate = std::getenv("SLAVE_Q4_PREDICT_MIX") ? mix(x, i, "hc_ffn", nullptr) : a;
            auto *scores = project(i, "ffn_gate_inp.weight", estimate);
            auto *routes = split->ranks_predictions(n) ? scores : ggml_argsort_top_k(c, scores, s.used);
            auto *pending = split->prefetch_before_attention(c, i, routes);
            ggml_backend_sched_set_tensor_backend(sched, pending, devices.fast());
            expand(pending);
        }
        x = combine(x, s.recurrent[i] ? linear(i, a) : attention(i, a), inj);
        auto *f = mix(x, i, "hc_ffn", &inj);
        x = combine(x, ffn(i, f, nullptr, nullptr, x, inj), inj);
    }
    if (auto *f = mem.final_hidden)
        expand(ggml_cpy(c, x, ggml_view_2d(c, f, s.hidden * s.hc, n, f->nb[1], 0)));
    // The MTP seed consumes every final hidden row. Only the last row
    // contributes to the first sampled token after a prompt.
    const bool last_row = pass == Pass::Prefill && n > 1 && env_flag("SLAVE_Q4_LAST_HEAD_ROW");
    if (last_row)
        x = ggml_view_3d(c, x, s.hidden, s.hc, 1, x->nb[1], x->nb[2], (n - 1) * x->nb[2]);
    auto *output = mix(x, -1, "output_hc", nullptr);
    if (pass == Pass::Prefill && !last_row)
        output = ggml_view_2d(c, output, s.hidden, 1, output->nb[1], (n - 1) * output->nb[1]);
    picks = qwen4_pick(output);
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
Tensor *Plan::store_index_keys(int i, Tensor *x) {
    auto *raw =
        ggml_set_rows(c, mem.layers[i].index_keys, project(i, "indexer.k_proj.weight", x), positions);
#ifdef SLAVE_HAS_CUDA
    if (auto *cache = mem.layers[i].index_pooled) {
        // Speculative rollbacks can overwrite part of the previous group.
        // Refresh every group containing one of this call's physical positions.
        auto *updated = qsa_pool_keys(c,raw,s.ratios[i+s.first_layer],int(cache->ne[1]),cache,positions);
        ggml_backend_sched_set_tensor_backend(sched,updated,devices.fast());
        expand(updated);
        return updated;
    }
#endif
    expand(raw);
    return raw;
}
Tensor *Plan::qsa(int i, Tensor *x) {
    int r = s.ratios[i + s.first_layer], d = s.index_dim, heads = s.index_heads,
        groups = (window + r - 1) / r;
    auto *raw = store_index_keys(i,x);
    if (window <= s.index_budget)
        return mask;
    Tensor *pooled = nullptr;
#ifdef SLAVE_HAS_CUDA
    if (mem.layers[i].index_pooled) {
        pooled = ggml_view_2d(c,raw,d,groups,raw->nb[1],0);
    } else if (devices.gpu && !mem.host_buffer && env_flag("SLAVE_Q4_INDEX_POOL")) {
        pooled = qsa_pool_keys(c,raw,r,groups);
        ggml_backend_sched_set_tensor_backend(sched,pooled,devices.fast());
    }
#endif
    if (!pooled) {
        auto *all = ggml_view_2d(c, raw, d, groups * r, raw->nb[1], 0);
        auto *rows = ggml_cast(c, all, GGML_TYPE_F32);
        for (int j=0; j<r; ++j) {
            auto *part = ggml_view_2d(c,rows,d,groups,r*rows->nb[1],j*rows->nb[1]);
            pooled = pooled ? ggml_add(c,pooled,part) : ggml_cont(c,part);
        }
        pooled = ggml_scale(c,pooled,1.f/r);
    }
    pooled = norm(pooled, weight(i, "indexer.k_norm.weight"));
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
#ifdef SLAVE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && groups <= 1024 && s.index_budget >= r &&
        !std::getenv("SLAVE_Q4_HOST_MASK")) {
        auto *node = qsa_block_mask(c,total,positions,window,r,s.index_budget/r);
        ggml_backend_sched_set_tensor_backend(sched,node,devices.fast());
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
} // namespace slave::native
