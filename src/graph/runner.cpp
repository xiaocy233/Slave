#include "runner.hpp"
#include "plan.hpp"
#include "measure_backend.hpp"
#include <algorithm>
#include <optional>
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/replay.h"
#endif

namespace qwenedge::native {

Runner::Runner(Devices &d, Weights &m, Weights &t, const qwenedge_callbacks &cb, const RunnerConfig &cfg)
    : devices(d), model(m), target(t), source(cfg.source), split(cfg.experts), capture_decode(cfg.capture_decode),
      shape(m, source && !m.architecture.feature_draft()), memory(d, m, shape, cb, cfg) {}

void Runner::warmup(Devices &devices, Weights &model, const Shape &shape, int rows, const RunnerConfig &cfg) {
    Memory scratch(devices, model, shape, {}, cfg);
    Plan prefill(devices, model, model, shape, scratch, nullptr, nullptr, Pass::WarmPrefill, rows, cfg.capacity);
    prefill.run(0, 0, std::vector<int>(rows, 0), nullptr);
}

Runner::~Runner() {
    release_plans();
}
void Runner::prewarm_plan(Pass p, int rows, bool recycle_to_pool) {
    if (rows <= 0 || rows > memory.capacity) return;
    (void)acquire_plan(p, 0, rows, nullptr);
    if (recycle_to_pool && p == Pass::Prefill) {
        recycle_prefill_plans();
    }
}
size_t Runner::measure_graph(Pass pass, int rows, Experts *ex, Runner *proposal) {
    std::optional<DraftContext> ctx;
    if (proposal) ctx.emplace(DraftContext{proposal->model, proposal->shape, proposal->memory});
    size_t bytes = 0;
    Plan plan(devices, model, target, shape, memory, source, ex, pass, rows, memory.capacity,
               ctx ? &*ctx : nullptr, &bytes, nullptr, capture_decode);
    return bytes;
}
void Runner::release_plans() {
    wait_ple_prefetch();
#ifdef QWENEDGE_HAS_CUDA
    memory.cuda_prefetched_ple.table = nullptr;
#endif
#ifdef QWENEDGE_HAS_METAL
    memory.prefetched_ple = {};
    memory.pending_embeddings = {};
    memory.embedding_tokens.clear();
#endif
    if (shared_decode_buft && devices.gpu) ggml_backend_synchronize(devices.fast());
    plans.clear();
    if (shared_decode_buft) {
        qwenedge_shared_buft_free(shared_decode_buft);
        shared_decode_buft = nullptr;
    }
    recycled_prefill_sched.reset();
    recycled_prefill_nodes = 0;
    bucket = 0;
}
void Runner::recycle_prefill_plans() {
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    for (auto it = plans.begin(); it != plans.end();) {
        if (it->first.first == Pass::Prefill && it->second) {
            int nodes = 0;
            Schedule s = it->second->detach_schedule(nodes);
            if (s && nodes > recycled_prefill_nodes) {
                recycled_prefill_sched = std::move(s);
                recycled_prefill_nodes = nodes;
            }
            it = plans.erase(it);
        } else {
            ++it;
        }
    }
}
void Runner::release_prefill_plans() {
    wait_ple_prefetch();
#ifdef QWENEDGE_HAS_CUDA
    memory.cuda_prefetched_ple.table = nullptr;
#endif
#ifdef QWENEDGE_HAS_METAL
    memory.prefetched_ple = {};
    memory.pending_embeddings = {};
    memory.embedding_tokens.clear();
#endif
    next_ple_tokens.clear();
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    recycled_prefill_sched.reset();
    recycled_prefill_nodes = 0;
    std::erase_if(plans, [&](const auto &entry) {
        const auto pass = entry.first.first;
        const bool draft_prefill = source && (pass == Pass::MtpSeed || pass == Pass::Inject) &&
                                   entry.first.second > source->slots;
        return pass == Pass::Prefill || draft_prefill ||
               pass == Pass::WarmPrefill;
    });
}
void Runner::reset() {
    decode_window_hint = 0;
    wait_ple_prefetch();
#ifdef QWENEDGE_HAS_CUDA
    memory.cuda_prefetched_ple.table = nullptr;
#endif
    next_ple_tokens.clear();
    if (devices.gpu) ggml_backend_synchronize(devices.fast());
    release_prefill_plans();
    if (bucket > std::max(1024, target.minimum_graph_window))
        release_plans();
    memory.reset();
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
}
int Runner::graph_window(Pass p, int pos, int rows) const {
    const bool dense_prefix = p == Pass::Prefill &&
                              shape.index_budget > 0 && pos + rows <= shape.index_budget;
    const int hint = (!dense_prefix && (p == Pass::Prefill || (p == Pass::MtpSeed && rows > 8)) && prefill_window_hint > 1024)
                         ? std::max(pos + rows, std::min(memory.capacity, prefill_window_hint))
                         : 0;
    const bool decoding = p == Pass::Verify || p == Pass::VerifyTree || p == Pass::ProposeTree ||
                          p == Pass::ProposeTreeSubset || p == Pass::VerifyKnown || p == Pass::Propose ||
                          p == Pass::ProposeScored || p == Pass::Inject;
    const int end = std::max({pos + rows, target.minimum_graph_window, hint,
                             decoding ? decode_window_hint : 0});
    int win = kv_window(memory.capacity, end);
#ifdef QWENEDGE_HAS_CUDA
    // DFlash2 uses a fixed-size sliding ring (shape.window), independent of prompt length.
    // Keep its KV bucket constant so startup prewarm of Pass::Inject never rebuilds at seed_draft.
    if (devices.gpu && model.architecture.dflash2())
        win = kv_window(memory.capacity, std::min(memory.capacity, std::max(shape.window + 16, 2048)));
#endif
#ifdef QWENEDGE_HAS_METAL
    if (p == Pass::Prefill && memory.metal_batch.fp16_kernels)
        win = kv_window(memory.capacity, pos + rows);
#endif
    // A tree's accepted-path commit/injection may have fewer rows than its
    // verification at the same position. Near a KV bucket boundary this
    // must not discard the larger graph only to rebuild it next round.
    // Prefill and reset still reclaim their previous workspaces normally.
    const bool tree_decode = p == Pass::VerifyTree || p == Pass::CommitTree ||
        p == Pass::ProposeTree || p == Pass::ProposeTreeSubset ||
        (p == Pass::Inject && model.architecture.dflash2() && rows <= 8);
    if (tree_decode)
        win = std::max(win, bucket);
    return win;
}

Plan &Runner::acquire_plan(Pass p, int pos, int rows, Runner *draft) {
    const int win = graph_window(p, pos, rows);
    if (win != bucket) {
#ifdef QWENEDGE_HAS_METAL
        if (p == Pass::Prefill && memory.metal_batch.active() &&
            plans.contains({p, rows}))
            recycle_prefill_plans(); // also synchronizes before detaching the scheduler
        else
#endif
        if (devices.gpu) ggml_backend_synchronize(devices.fast());
        plans.clear();
        if (shared_decode_buft) {
            qwenedge_shared_buft_free(shared_decode_buft);
            shared_decode_buft = nullptr;
        }
        bucket = win;
    }
    if ((target.minimum_graph_window
#ifdef QWENEDGE_HAS_METAL
        || memory.metal_batch.active()
#endif
        ) && !draft &&
        (p == Pass::Prefill || (p == Pass::MtpSeed && rows > 8))) {
        // Prompts have arbitrary lengths. Keep only their current workspace,
        // leaving the fixed-width decoder graph alive for the next request.
        for (auto it = plans.begin(); it != plans.end();) {
            if (it->first.first == p && (p != Pass::MtpSeed || it->first.second > 8) &&
                it->first.second != rows) {
                if (p == Pass::Prefill && it->second) {
                    int nodes = 0;
                    Schedule s = it->second->detach_schedule(nodes);
                    if (s && nodes > recycled_prefill_nodes) {
                        recycled_prefill_sched = std::move(s);
                        recycled_prefill_nodes = nodes;
                    }
                }
                it = plans.erase(it);
            } else ++it;
        }
    }
    const bool fused = draft && p == Pass::Verify;
    const Pass key = fused ? Pass::DraftVerify : p;
    // A script change switches head geometry. Keep one vocabulary arena per
    // row count; retaining both would make the decode memory estimate too low.
    if (model.architecture.dflash2() && (p == Pass::Propose || p == Pass::ProposeSubset ||
                                         p == Pass::ProposeTree || p == Pass::ProposeTreeSubset)) {
        const Pass other = p == Pass::Propose ? Pass::ProposeSubset : p == Pass::ProposeSubset ? Pass::Propose :
                           p == Pass::ProposeTree ? Pass::ProposeTreeSubset : Pass::ProposeTree;
        auto old = plans.find({other, rows});
        if (old != plans.end()) {
            if (devices.gpu) ggml_backend_synchronize(devices.fast());
            plans.erase(old);
        }
    }
    PrefillShape layout;
#ifdef QWENEDGE_HAS_METAL
    if (p == Pass::Prefill && memory.metal_batch.active()) {
        // Preserve the resident kernel's reduction order without allocating
        // the final prompt window on every earlier chunk.
        const auto &batch = memory.metal_batch;
        layout.dense_first = batch.fp16_kernels && pos == 0 && shape.index_budget == 2048 && batch.chunk_rows >= 2048;
        if (batch.grouped_q8() && rows > batch.chunk_rows && pos + batch.chunk_rows <= shape.index_budget)
            layout.dense_start = pos;
        layout.long_prompt = prefill_window_hint > 16384;
        // The two banks have to grow to the last bucket anyway. Give the
        // repeated groups a stable arena without widening the selection
        // window or reading any extra rows. The first dense group has a
        // different graph and keeps its own smaller banks.
        if (memory.kv_ssd && pos && layout.long_prompt && shape.index_budget > 0)
            layout.bank_rows = kv_window(memory.capacity, std::min(memory.capacity, prefill_window_hint));
        // A full last group may have exactly the same shape as an earlier
        // group but must retain all expert routes for Decode seeding.
        if (batch.fp16_kernels && pos && layout.long_prompt && split && shape.layers > 0 &&
            model.architecture.graph == BlockGraph::HyperConnection &&
            rows == memory.metal_batch.group_rows)
            layout.final_layer_kv_only_prefix = split->can_skip_prefix_routes(shape.layers - 1);
        if (auto it = plans.find({key, rows});
            it != plans.end() && it->second && !it->second->matches(layout))
            recycle_prefill_plans();
    }
#endif
    auto &plan = plans[{key, rows}];
    if (!plan) {
        std::optional<DraftContext> ctx;
        if (draft) ctx.emplace(DraftContext{draft->model, draft->shape, draft->memory});
        Schedule reused;
        if (p == Pass::Prefill && !ctx && recycled_prefill_sched) {
            if (recycled_prefill_nodes >= Plan::graph_capacity(shape, nullptr, p, rows, memory, bool(devices.gpu))) {
                reused = std::move(recycled_prefill_sched);
            } else {
                if (devices.gpu) ggml_backend_synchronize(devices.fast());
                recycled_prefill_sched.reset();
            }
            recycled_prefill_nodes = 0;
        }
        ggml_backend_buffer_type_t share_buft = nullptr;
#ifdef QWENEDGE_HAS_METAL
        const bool share_verify =
            devices.gpu && !source && !memory.host_buffer && (split || memory.kv_ssd) &&
            p == Pass::Verify && !draft && rows <= memory.slots && rows <= 8;
        const bool share_inject =
            devices.gpu && source && !memory.host_buffer &&
            p == Pass::Inject && !draft && rows <= source->slots && rows <= 8;
        if (share_verify || share_inject) {
            if (!shared_decode_buft) {
                const int max_r = std::min(8, share_verify ? memory.slots : source->slots);
                const size_t max_bytes = std::max(measure_graph(p, max_r, split), measure_graph(p, rows, split));
                if (max_bytes > 0) {
                    shared_decode_buft = qwenedge_shared_buft_create(
                        ggml_backend_get_default_buffer_type(devices.fast()),
                        max_bytes + (size_t{1} << 20));
                }
            }
            share_buft = shared_decode_buft;
        }
#endif
        plan = std::make_unique<Plan>(devices, model, target, shape, memory, source, split, p,
                                      rows, win, ctx ? &*ctx : nullptr, nullptr, std::move(reused),
                                      capture_decode, layout, share_buft);
        ++builds;
    }
    return *plan;
}

std::vector<int> Runner::run(Pass p, int pos, int rollback, std::span<const int> ids,
                             std::vector<float> *scores, Runner *draft, int seed_offset) {

    if (ids.empty() || pos < 0 || size_t(pos) + ids.size() > size_t(memory.capacity) || rollback < 0 ||
        rollback >= memory.slots)
        throw std::runtime_error("Native block outside context bounds");
    Plan &plan = acquire_plan(p, pos, int(ids.size()), draft);
    ++runs;
#ifdef QWENEDGE_HAS_CUDA
    const bool recorded = memory.update_control && (p == Pass::Verify || p == Pass::VerifyTree ||
                                                    p == Pass::VerifyKnown || p == Pass::Prefill);
    if (recorded && !plan.has_round_record_control()) {
        const int info[]{memory.update_rows, memory.read_half, rollback};
        ggml_backend_tensor_set(memory.update_control, info, 0, sizeof(info));
    }
#endif
    wait_ple_prefetch();
    std::function<void()> launch_next_ple;
    if (p == Pass::Prefill && !next_ple_tokens.empty()) {
        int np = next_ple_pos;
        std::vector<int> nt = std::move(next_ple_tokens);
        next_ple_tokens.clear();
        launch_next_ple = [this, np, nt = std::move(nt)]() {
            prefetch_inputs(np, nt);
        };
    }

    auto result = plan.run(pos, rollback, ids, scores, launch_next_ple, seed_offset);
#ifdef QWENEDGE_HAS_CUDA
    if (recorded) {
        memory.update_rows = p == Pass::Prefill ? 0 : int(ids.size());
        if (memory.update_rows) memory.read_half ^= 1;
    }
#endif
    replays += plan.replayed;
    return result;
}

} // namespace qwenedge::native
