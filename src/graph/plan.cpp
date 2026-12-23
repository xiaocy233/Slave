#include "plan.hpp"
#include "dflash_ops.hpp"
#include "dflash_policy.hpp"
#include "measure_backend.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "ggml-cuda.h"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <limits>

namespace qwenedge::native {

int Plan::graph_capacity(const Shape &shape, const DraftContext *draft, Pass pass, int rows,
                          const Memory &memory, bool gpu) {
    const int draft_steps = draft && draft->shape.first_layer ? rows - 1 : 1;
    const int64_t layers = int64_t(shape.layers) * (pass == Pass::MtpChain ? rows : 1) +
                           (draft ? int64_t(draft->shape.layers) * draft_steps : 0);
    const int prefill_tiles = pass == Pass::Prefill && rows > 16 ? 36 * ((rows + 15) / 16) : 0;
    const int per_layer = (shape.hc > 1 ? 240 : 160) + (pass == Pass::Verify ? 8 * rows : 0) + prefill_tiles;
    int64_t nodes = 512 + layers * per_layer;
#ifdef QWENEDGE_HAS_METAL
    if (memory.metal_batch.active() && pass == Pass::Prefill) {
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
#elif defined(QWENEDGE_HAS_CUDA)
    if (gpu && pass == Pass::Prefill && rows > 2048) {
        const int chunks = (rows + 2047) / 2048;
        nodes = 512 + int64_t(chunks) * layers * 280;
    } else if (gpu && pass == Pass::Prefill && shape.hc > 1) {
        nodes = 512 + layers * 280;
    }
    (void)memory;
#else
    (void)memory;
    (void)gpu;
#endif
    if (nodes > std::numeric_limits<int>::max())
        throw std::runtime_error("Model graph exceeds the backend node limit");
    return std::max(1024, int(nodes));
}
static ggml_backend_sched_t make_plan_sched(Devices &d, int max_nodes, ggml_backend_buffer_type_t shared_fast_buft) {
    if (!shared_fast_buft || d.order.empty())
        return ggml_backend_sched_new(d.order.data(), nullptr, int(d.order.size()), max_nodes, false, false);
    std::vector<ggml_backend_buffer_type_t> bufts(d.order.size());
    bufts[0] = shared_fast_buft;
    for (size_t i = 1; i < d.order.size(); ++i)
        bufts[i] = ggml_backend_get_default_buffer_type(d.order[i]);
    return ggml_backend_sched_new(d.order.data(), bufts.data(), int(d.order.size()), max_nodes, false, false);
}
Plan::Plan(Devices &d, const Weights &m, const Weights &t, const Shape &shape, Memory &state,
           const Memory *src, Experts *ex, Pass p, int rows, int win, const DraftContext *draft,
           size_t *measure_bytes, Schedule reused_sched, bool capture, PrefillShape layout,
           ggml_backend_buffer_type_t shared_fast_buft)
    : devices(d), model(m), target(t), s(shape), mem(state), source(src), split(ex), pass(p), prefill_shape(layout), capture_decode(capture), n(rows),
      window(win), max_nodes(graph_capacity(s, draft, p, rows, state, bool(d.gpu))),
      arena_(arena(ggml_graph_overhead_custom(max_nodes, false) + max_nodes * ggml_tensor_overhead())),
      c(arena_.get()), graph(ggml_new_graph_custom(c, max_nodes, false)),
      owned_schedule(reused_sched ? (ggml_backend_sched_reset(reused_sched.get()), std::move(reused_sched))
                                  : Schedule(make_plan_sched(d, max_nodes, shared_fast_buft))),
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
        const bool need_ple_prev = cuda_control && !tree_verification && pass == Pass::Verify &&
                                   shape.ple_layer >= 0 && shape.ngram >= 2 && shape.ngram <= 9;
#ifdef QWENEDGE_HAS_CUDA
        const bool need_live_rule = devices.gpu && draft && p == Pass::Verify && !tree_verification &&
                                    draft->model.architecture.dflash2();
#else
        constexpr bool need_live_rule = false;
#endif
        const int extra = (cuda_control && tree_verification ? 3 * n : 0) + (need_ple_prev ? 8 : 0) +
                          (need_live_rule ? 2 : 0);
        control = input(GGML_TYPE_I32, base + extra);
        int extra_off = base;
        if (cuda_control && tree_verification) {
            tree_rows = ggml_view_1d(c, control, 2 * n, extra_off * sizeof(int));
            physical_positions = ggml_view_1d(c, control, n, (extra_off + 2 * n) * sizeof(int));
            extra_off += 3 * n;
        }
        if (need_ple_prev) {
            ple_prev = ggml_view_1d(c, control, 8, extra_off * sizeof(int));
            extra_off += 8;
        }
#ifdef QWENEDGE_HAS_CUDA
        if (need_live_rule) {
            live_rule_control = ggml_view_1d(c, control, 2, extra_off * sizeof(int));
            extra_off += 2;
        }
#endif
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
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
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
        build_model();
        Plan seed(*this, *draft);
        seed.pass = Pass::MtpSeed;
        seed.mtp();
    } else if (draft && draft->shape.first_layer) {
        mtp_verify(*draft);
    } else if (draft) {
        Plan proposal(*this, *draft);
        proposal.pass = Pass::ProposeScored;
        proposal.build_model();
#ifdef QWENEDGE_HAS_CUDA
        if (proposal.confidence && live_rule_control && devices.gpu) {
            active_rows_ext = round_live_adaptive(c, proposal.confidence, live_rule_control,
                                                  draft->model.architecture.dflash2());
            ggml_backend_sched_set_tensor_backend(sched, active_rows_ext, devices.fast());
            active_rows = ggml_view_1d(c, active_rows_ext, 1, 0);
            ggml_backend_sched_set_tensor_backend(sched, active_rows, devices.fast());
        } else
#endif
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        if (proposal.confidence) {
#ifdef QWENEDGE_HAS_METAL
            active_rows = round_live(c, proposal.confidence, draft->model.architecture.dflash2() ? 0.f : 0.15f);
#else
            active_rows = round_live(c, proposal.confidence, draft->model.architecture.dflash2() ? 0.16f : 0.15f);
#endif
            ggml_backend_sched_set_tensor_backend(sched, active_rows, devices.fast());
        }
#endif
        draft_ids = proposal.picks;
        auto *anchor = ggml_view_1d(c, ids, 1, 0);
        ids = ggml_concat(c, anchor, draft_ids, 0);
        captured_features.resize(s.layers);
#ifdef QWENEDGE_HAS_CUDA
        if (devices.gpu && !mem.host_buffer && draft->model.architecture.dflash2() && n <= 8)
            joined_draft = draft;
#endif
        build_model();
#ifdef QWENEDGE_HAS_CUDA
        if (!joined_inject_done)
#endif
        {
            Plan injection(*this, *draft);
            injection.pass = Pass::Inject;
            injection.direct_features = &captured_features;
            injection.inject();
        }
        picks = ggml_concat(c, draft_ids, picks, 0);
#ifdef QWENEDGE_HAS_CUDA
        if (active_rows_ext) picks = ggml_concat(c, picks, active_rows_ext, 0);
        else
#endif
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
    else
        build_model();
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
    const bool metal_prefill = pass == Pass::Prefill && mem.metal_batch.fp16_kernels;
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

// All normal, joined and speculative passes select the same model body.
// MTP and feature injection are explicit passes with different inputs.
void Plan::build_model() {
    if (model.architecture.dflash2()) dflash2();
    else if (model.architecture.graph == BlockGraph::HyperConnection) qwen4();
    else hybrid();
}

} // namespace qwenedge::native
