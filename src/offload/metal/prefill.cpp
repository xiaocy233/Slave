#include "experts.hpp"
#include "backend/metal/replay.h"

namespace qwenedge::native::metal {

void MetalExperts::finish_seed(int bank) {
    auto &pending = pending_seed[bank];
    if (!pending.layer) return;
    auto &l = *pending.layer;
    const auto &hits = pending.hits;
    int hot[kSeedExperts], cold[kSeedExperts], nh = 0, nc = 0;
    for (int e = 0; e < kSeedExperts; ++e) {
        if (l.lookup[e] >= 0) hot[nh++] = e;
        else if (hits[e] && l.cold_rank[e] >= 0) cold[nc++] = e;
    }
    auto higher = [&](int a, int b) {
        return hits[a] != hits[b] ? hits[a] > hits[b] : a < b;
    };
    std::sort(hot, hot + nh, [&](int a, int b) { return higher(b, a); });
    std::sort(cold, cold + nc, higher);
    int count = 0;
    while (count < std::min(nc, nh) && hits[cold[count]] > hits[hot[count]]) ++count;
    if (count) {
        // The pool is shared across layers. Replace only this layer's
        // own slots. Leave the lookup unchanged until all three matrices
        // of every selected expert are ready.
        struct Batch {
            Layer &layer;
            const int *hot, *cold;
            Tensor *dst[3], *src[3];
        } batch{l, hot, cold, {l.gate.resident, l.up.resident, l.down.resident},
                {l.staging_gate, l.staging_up, l.staging_down}};
        pool.run(size_t(count) * 3, [](void *raw, size_t task) {
            const auto &b = *static_cast<Batch *>(raw);
            const int dest = b.layer.lookup[b.hot[task / 3]];
            const int source = b.layer.cold_rank[b.cold[task / 3]];
            auto *dst = b.dst[task % 3], *src = b.src[task % 3];
            std::memcpy(static_cast<char *>(dst->data) + dst->nb[2] * dest,
                        static_cast<const char *>(src->data) + src->nb[2] * source, dst->nb[2]);
        }, &batch);
        for (int i = 0; i < count; ++i) {
            const int slot = l.lookup[hot[i]];
            l.lookup[hot[i]] = -1;
            l.lookup[cold[i]] = slot;
            l.pool_ref->owners[slot] = {int16_t(l.index), int16_t(cold[i])};
        }
    }
    for (int e = 0; e < kSeedExperts && e < int(l.prefill_hits.size()); ++e)
        l.prefill_hits[e] += hits[e];
    pending.layer = nullptr;
}

void MetalExperts::load_cold_span_task(void *opaque, size_t task) {
    auto &ctx = *static_cast<ColdSpanLoadCtx *>(opaque);
    auto &self = ctx.self;
    auto &l = ctx.layer;
    const auto &sp = l.cold_spans[task / 3];
    const int part = int(task % 3);
    const Matrix &mat = (part == 0) ? l.gate : (part == 1) ? l.up : l.down;
    Tensor *st = (part == 0) ? l.staging_gate : (part == 1) ? l.staging_up : l.staging_down;
    const size_t stride = mat.weight->nb[2];
    const size_t bytes = size_t(sp.count) * stride;
    char *dst = static_cast<char *>(st->data) + size_t(sp.first_slot) * stride;
    if (!self.shard_files.read(mat.shard, mat.file_offset + size_t(sp.first_expert) * stride, dst, bytes)) {
        if(mat.plane_storage)throw std::runtime_error("Failed reading cold expert plane span");
        std::memcpy(dst, static_cast<const char *>(mat.weight->data) + size_t(sp.first_expert) * stride, bytes);
    }
}

void MetalExperts::enqueue_stage_load(int dyn_ord, uint64_t gen) {
    if (dyn_ord < 0 || dyn_ord >= int(dual_dyn_layers.size()))
        return;
    {
        std::lock_guard lk(stage_mtx);
        stage_queue.push_back({dyn_ord, gen});
    }
    stage_cv.notify_one();
}

void MetalExperts::wait_stage_idle() {
    std::unique_lock lk(stage_mtx);
    stage_done_cv.wait(lk, [this] { return stage_queue.empty() && !stage_busy; });
    lk.unlock();
    // The last banks have no subsequent load. The completed graph has
    // released them by now. Drain before freeing storage or a short tail.
    for (int b = 0; b < kStagingBanks; ++b) finish_seed(b);
}

void MetalExperts::stage_loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    std::unique_lock lk(stage_mtx);
    for (;;) {
        stage_cv.wait(lk, [this] { return !stage_queue.empty() || stage_stopping; });
        if (stage_stopping && stage_queue.empty())
            return;
        StageReq req = stage_queue.front();
        stage_queue.pop_front();
        stage_busy = true;
        lk.unlock();

        try {
            Layer &l = *layers[dual_dyn_layers[req.dyn_ord]];
            finish_seed(req.dyn_ord % kStagingBanks);
            if (!l.cold_spans.empty()) {
                ColdSpanLoadCtx cctx{*this, l};
                pool.run(l.cold_spans.size() * 3, load_cold_span_task, &cctx);
            }
        } catch (...) {
            std::lock_guard el(stage_mtx);
            if (!stage_failure) stage_failure = std::current_exception();
        }

        lk.lock();
        const int bank = req.dyn_ord % kStagingBanks;
        bank_ready_ord[bank] = req.dyn_ord;
        bank_ready_gen[bank] = req.gen;
        stage_busy = false;
        stage_done_cv.notify_all();
    }
}

void MetalExperts::begin_prefill(int total_new_rows) {
    edf_pause_and_drain();
    psi_round_valid = false;
    for(auto&sp:slot_pools){sp->recycling.reset(); sp->slot_prob.fill(0);}
    end_prefill();
    for (auto &l : layers) {
        std::fill(l->prefill_hits.begin(), l->prefill_hits.end(), 0);
        l->lrfu_seeded = false;
        l->lrfu_score.clear();
        l->lrfu_slow.clear();
        l->lrfu_prior.clear();
    }
    if (total_new_rows < kDualMinChunkRows || !saved_gpu || !staging_limit)
        return;
    for (auto &l : layers)
        l->finish_prefetch_gpu_map();

    dual_dyn_layers.clear();
    for (size_t i = 0; i < layers.size(); ++i) {
        auto &l = *layers[i];
        l.dyn_ord = -1;
        l.staging_slots = 0;
        l.staging_gate = l.staging_up = l.staging_down = nullptr;
        l.cold_rank.assign(total, -1);
        l.cold_spans.clear();

        int rank = 0;
        for (int e = 0; e < total; ++e) {
            const int s = l.slots_count ? l.lookup[e] : -1;
            if (s < 0) {
                l.cold_rank[e] = rank;
                if (!l.cold_spans.empty() &&
                    e == l.cold_spans.back().first_expert + l.cold_spans.back().count &&
                    l.cold_spans.back().count < 12) {
                    ++l.cold_spans.back().count;
                } else {
                    l.cold_spans.push_back({e, rank, 1});
                }
                ++rank;
            }
        }
        if (rank > 0) {
            l.dyn_ord = int(dual_dyn_layers.size());
            l.staging_slots = rank;
            dual_dyn_layers.push_back(int(i));
        }
    }
    if (dual_dyn_layers.empty())
        return;

    auto *buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(saved_gpu));
    staging_arena = arena(dual_dyn_layers.size() * 4 * ggml_tensor_overhead());
    size_t bank2_bytes[2]{};
    std::vector<std::array<size_t, 3>> offs;
    for (size_t k = 0; k < dual_dyn_layers.size(); ++k) {
        auto &l = *layers[dual_dyn_layers[k]];
        const ExpertMatrices weights{l.gate.weight, l.up.weight, l.down.weight};
        BankLayout bank(buft, weights, l.staging_slots);
        offs.push_back(bank.offsets);
        auto tensor = [&](Tensor *w) {
            return expert_planes::mark(ggml_new_tensor_3d(staging_arena.get(), w->type, w->ne[0], w->ne[1], bank.slots), plane_layout);
        };
        l.staging_gate = tensor(weights[0]);
        l.staging_up = tensor(weights[1]);
        l.staging_down = tensor(weights[2]);
        bank2_bytes[k % 2] = std::max(bank2_bytes[k % 2], bank.bytes);
    }
    const size_t page = getpagesize();
    const size_t total2 = aligned_bytes(bank2_bytes[0], page) + aligned_bytes(bank2_bytes[1], page);
    // Borrowing between layers can change the cold set on a later append.
    if (total2 > staging_limit) {
        const size_t committed = sm_backend_allocated_bytes(saved_gpu);
        const size_t remaining = saved_budget.limit - std::min(saved_budget.limit, committed);
        const size_t required = add_bytes(add_bytes(total2, prefill_graph_bytes), size_t{128} << 20);
        if(required>remaining) {
            std::fprintf(stderr,"Metal prefill staging disabled: need=%zu initial=%zu remaining=%zu graph=%zu (bytes)\n",
                         total2,staging_limit,remaining,prefill_graph_bytes);
            end_prefill();
            return;
        }
        std::fprintf(stderr,"Metal prefill staging resized within budget: initial=%zu actual=%zu remaining=%zu (bytes)\n",
                     staging_limit,total2,remaining);
    }

    const size_t *chosen_bytes = bank2_bytes;
    for (int b = 0; b < kStagingBanks; ++b) {
        if (!chosen_bytes[b]) continue;
        staging_buf[b].reset(ggml_backend_buft_alloc_buffer(buft, chosen_bytes[b]));
        if (!staging_buf[b]) {
            end_prefill();
            return;
        }
        ggml_backend_buffer_set_usage(staging_buf[b].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    for (size_t k = 0; k < dual_dyn_layers.size(); ++k) {
        auto &l = *layers[dual_dyn_layers[k]];
        const int b = int(k % size_t(kStagingBanks));
        char *base = static_cast<char *>(ggml_backend_buffer_get_base(staging_buf[b].get()));
        if (ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_gate, base + offs[k][0]) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_up,   base + offs[k][1]) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_down, base + offs[k][2]) != GGML_STATUS_SUCCESS) {
            end_prefill();
            return;
        }
    }
    dual_allocated = true;
}

void MetalExperts::begin_prefill_chunk(int chunk_rows, bool seed_decode_cache) {
    // A single staged chunk can swap experts in place too. A direct
    // tail reads the GPU slot table before end_prefill() publishes it.
    const bool publish_seed = seed_decode_chunk && (group_chunks > 1 || direct_rows(chunk_rows));
    last_stage_ord = -1;
    group_chunks = 1;
    seed_decode_chunk = seed_decode_cache;
    wait_stage_idle();
    if (publish_seed) {
        for (auto &l : layers) if (l->dynamic_cache) l->sync_gpu_lookup();
    }
    {
        std::lock_guard slk(stage_mtx);
        stage_failure = {};
        for (int b = 0; b < kStagingBanks; ++b)
            bank_ready_ord[b] = -1;
    }
    if (!dual_allocated || chunk_rows < kDualMinChunkRows) {
        dual_chunk_active = false;
        return;
    }
    dual_chunk_active = true;
    ++dual_chunk_gen;
    for (int b = 0; b < kStagingBanks && b < int(dual_dyn_layers.size()); ++b)
        enqueue_stage_load(b, dual_chunk_gen);
}

void MetalExperts::begin_prefill_group(int rows, int chunks, bool seed) {
    begin_prefill_chunk(rows, seed);
    group_chunks = chunks;
}

bool MetalExperts::can_skip_prefix_routes(int i) const {
    // No other layer will reuse this bank during the group. Keep all
    // routes when the last chunk is responsible for Decode seeding.
    return !seed_decode_chunk && group_chunks > 1 && stable_group_slots(i) &&
           layers.at(i)->dyn_ord + 1 == int(dual_dyn_layers.size());
}

bool MetalExperts::stable_group_slots(int i) const {
    // For this layout the last chunk records a pending seed instead of
    // swapping the weights out from under the earlier chunks.
    const auto &l = *layers.at(i);
    return plane_layout && total == kSeedExperts && top == 8 && !cpu_cap &&
           dual_chunk_active && l.dynamic_cache && l.dyn_ord >= 0 && l.staging_gate;
}

void MetalExperts::end_prefill() {
    seed_decode_chunk = false;
    wait_stage_idle();
    dual_chunk_active = false;
    dual_allocated = false;
    warm_layer_cursor = 0;
    for (auto &l : layers) {
        l->dyn_ord = -1;
        l->staging_slots = 0;
        l->staging_gate = l->staging_up = l->staging_down = nullptr;
        // Transfer observed prompt expert heat to already-resident slots (zero I/O!)
        // so hot document experts are protected from eviction while untouched cold slots
        // (prefill_hits == 0, freq == 0, last_use == 0) remain first-choice victims.
        if (l->dynamic_cache) {
            if (!l->prefill_hits.empty()) {
                const int use_epoch = std::max(1, l->epoch);
                for (int e = 0; e < total; ++e) {
                    if (l->lookup[e] >= 0 && l->prefill_hits[e] > 0) {
                        const int heat = int(std::min<uint32_t>(12, (l->prefill_hits[e] + 3) / 4));
                        l->frequency[e] = std::max(l->frequency[e], heat);
                        l->last_use[e] = std::max(l->last_use[e], use_epoch);
                    }
                }
            }
            l->sync_gpu_lookup();
        }
    }
    pool.run(kStagingBanks, [](void *opaque, size_t b) {
        static_cast<MetalExperts *>(opaque)->staging_buf[b].reset();
    }, this);
    staging_arena.reset();
}

} // namespace qwenedge::native::metal
