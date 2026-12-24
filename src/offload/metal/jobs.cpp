#include "experts.hpp"
#include "../nvme_fence.hpp"
#include <chrono>

namespace qwenedge::native::metal {

void MetalExperts::run_async_ple(void *opaque) {
    const auto &ctx = *static_cast<const AsyncPleCtx *>(opaque);

    std::span<const int> rspan(ctx.rows, ctx.count);
    if (!ctx.model->gather_ple_rows(*ctx.table, rspan, ctx.dst)) {
        const auto *base = static_cast<const char *>(ctx.table->data);
        auto *out = static_cast<char *>(ctx.dst);
        const size_t stride = ctx.table->nb[1];
        for (size_t j = 0; j < ctx.count; ++j)
            std::memcpy(out + j * stride, base + size_t(rspan[j]) * stride, stride);
    }
    sm_storage_signal_ple(ctx.storage, ctx.sequence);
}

void MetalExperts::run_async_ple_warm(void *opaque) {
    const auto &ctx = *static_cast<const AsyncPleWarmCtx *>(opaque);
    ctx.model->advise_ple_uncached(*ctx.table, {ctx.rows, ctx.count});
}

void MetalExperts::wait_async_ple() const {
    const bool p1 = async_ple_pending.exchange(false, std::memory_order_acq_rel);
    const bool p2 = async_warm_pending.exchange(false, std::memory_order_acq_rel);
    if (p1 || p2)
        dispatch_group_wait(ple_group, DISPATCH_TIME_FOREVER);
}

void MetalExperts::load_demand_matrix(void *opaque, size_t task) {
    auto &ctx = *static_cast<DemandLoadCtx *>(opaque);
    auto &l = ctx.layer;
    const auto &tr = l.demand_transfers[task / 3];
    const int part = int(task % 3);
    Matrix *m = (part == 0) ? &l.gate : (part == 1) ? &l.up : &l.down;
    m->load_slot(ctx.files, tr.expert, tr.slot);
}

void MetalExperts::load_demand_expert_v2(void *opaque, size_t task) {
    auto &ctx = *static_cast<DemandLoadCtx *>(opaque);
    const auto &tr = ctx.layer.demand_transfers[task];
    ctx.layer.load_expert_v2(ctx.files, tr.expert, tr.slot);
}
void MetalExperts::load_demand_expert_v2_part3(void *opaque, size_t task) {
    auto &ctx = *static_cast<DemandLoadCtx *>(opaque);
    const auto &tr = ctx.layer.demand_transfers[task / 3];
    ctx.layer.load_expert_v2_part(ctx.files, tr.expert, tr.slot, int(task % 3));
}
void MetalExperts::load_demand_expert_v2_part6(void *opaque, size_t task) {
    auto &ctx = *static_cast<DemandLoadCtx *>(opaque);
    const auto &tr = ctx.layer.demand_transfers[task / 6];
    ctx.layer.load_expert_v2_part6(ctx.files, tr.expert, tr.slot, int(task % 6));
}

void MetalExperts::load_scratch_matrix(void *opaque, size_t task) {
    auto &ctx = *static_cast<ScratchLoadCtx *>(opaque);
    auto &self = ctx.self;
    auto &l = ctx.layer;
    const int local = int(task / 3);
    const int expert = self.groups[ctx.group_offset + local].expert;
    const int part = int(task % 3);
    char *dst = (part == 0) ? self.scratch_gate(local)
              : (part == 1) ? self.scratch_up(local)
                            : self.scratch_down(local);
    Matrix *m = (part == 0) ? &l.gate : (part == 1) ? &l.up : &l.down;
    m->read_expert(self.shard_files, expert, dst, true);
}

void MetalExperts::compute_tile(void *opaque, size_t index) {
    auto &ctx = *static_cast<TileWorkCtx *>(opaque);
    auto &self = ctx.self;
    auto &l = ctx.layer;
    const int local = int(index / ctx.tiles);
    const int tile = int(index % ctx.tiles);
    const auto &grp = self.groups[ctx.group_offset + local];

    if (!ctx.down_phase) {
        const auto qtype = l.down.traits->vec_dot_type;
        const int block = int(ggml_blck_size(qtype));
        const int blocks = self.inner / block;
        const int begin = (blocks * tile / ctx.tiles) * block;
        const int end = (blocks * (tile + 1) / ctx.tiles) * block;
        if (begin >= end) return;
        const char *g_base = self.scratch_gate(local);
        const char *u_base = self.scratch_up(local);
        for (int r = begin; r < end; ++r) {
            for (int t = 0; t < grp.count; ++t) {
                const int job = self.group_jobs[grp.first_idx + t];
                const void *x = self.cpu_x.data() + size_t(job / self.top) * self.x_stride;
                const float gv = l.gate.dot_buf(g_base, r, x);
                const float uv = l.up.dot_buf(u_base, r, x);
                self.cpu_mid[size_t(job) * self.inner + r] = (gv / (1.f + std::exp(-gv))) * uv;
            }
        }
        for (int t = 0; t < grp.count; ++t) {
            const int job = self.group_jobs[grp.first_idx + t];
            char *qdst = self.cpu_qmid.data() + size_t(job) * self.mid_stride + ggml_row_size(qtype, begin);
            l.down.quantize(self.cpu_mid.data() + size_t(job) * self.inner + begin, qdst, end - begin);
        }
        return;
    }

    const int begin = self.hidden * tile / ctx.tiles;
    const int end = self.hidden * (tile + 1) / ctx.tiles;
    if (begin >= end) return;
    const char *d_base = self.scratch_down(local);
    for (int r = begin; r < end; ++r) {
        for (int t = 0; t < grp.count; ++t) {
            const int job = self.group_jobs[grp.first_idx + t];
            const void *qm = self.cpu_qmid.data() + size_t(job) * self.mid_stride;
            const float w = ctx.weights[job];
            self.cpu_partial[size_t(job) * self.hidden + r] = l.down.dot_buf(d_base, r, qm) * w;
        }
    }
}

void MetalExperts::quantize_input_row(void *opaque, size_t idx) {
    auto &ctx = *static_cast<QuantRowsCtx *>(opaque);
    const int r = ctx.row_list[idx];
    ctx.layer.gate.quantize(ctx.x + size_t(r) * ctx.self.hidden,
                            ctx.self.cpu_x.data() + size_t(r) * ctx.self.x_stride,
                            ctx.self.hidden);
}

void MetalExperts::pack_dedup_job(int &num_unique, int *unique_slots, uint32_t *unique_masks,
                           int slot, int r, int k, int rows) {
    // Eight-row jobs retain the four-token register footprint. The key
    // packs an expert slot and a group of four tokens; each expert's
    // weights are read at most once per group, not once per token.
    if (rows > 4) slot = 2 * slot + r / 4;
    r %= 4;
    int idx = -1;
    for (int u = 0; u < num_unique; ++u) {
        if (unique_slots[u] == slot) {
            idx = u;
            break;
        }
    }
    if (idx < 0) {
        idx = num_unique++;
        unique_slots[idx] = slot;
        unique_masks[idx] = 0xffffffffu;
    }
    reinterpret_cast<uint8_t *>(&unique_masks[idx])[r] = uint8_t(k);
}

void MetalExperts::flush_dedup_jobs(int *jobs_out, int cap_jobs, int num_unique, const int *unique_slots,
                             const uint32_t *unique_masks) {
    for (int u = 0; u < num_unique; ++u) {
        jobs_out[2 * u + 0] = unique_slots[u];
        jobs_out[2 * u + 1] = static_cast<int>(unique_masks[u]);
    }
    for (int u = num_unique; u < cap_jobs; ++u) {
        jobs_out[2 * u + 0] = -1;
        jobs_out[2 * u + 1] = -1;
    }
}

void MetalExperts::launch_pending_preattn(int forbid_layer, bool zero_demand) {
    if (!pending_preattn.layer) return;
    Layer &l = *pending_preattn.layer;
    const int live = pending_preattn.live;
    pending_preattn.layer = nullptr;

    // Single-expert pre-attention prefetch keeps NVMe contention low and avoids prefetch-wait stalls:
    // zero-demand layers accept any top-1 cold expert (m1=0.00), non-zero layers use m1=0.03,
    // and QSA targets keep a stricter m1=0.12 margin to protect synchronous KV SSD reads.
    const bool is_qsa_target = (layers.size() % 4 == 0) && ((l.index % 4) == 3);
    const bool kv_ovf = kv_overflow_active.load(std::memory_order_relaxed);
    const int eff_max = (!kv_ovf && zero_demand && !is_qsa_target && prefetcher && prefetcher->is_idle()) ? 2 : 1;
    float eff_m1 = zero_demand ? 0.00f : 0.03f;
    if (l.pa_ema_sent >= 10.0f) {
        const float prec = l.pa_ema_hits / l.pa_ema_sent;
        if (prec < 0.25f) {
            if ((++l.pa_suppressed & 15) != 0) return;
            eff_m1 = std::max(eff_m1, 0.25f);
        } else if (prec < 0.35f) {
            eff_m1 = std::max(eff_m1, 0.20f);
        }
    }
    if (!prefetcher || !prefetcher->can_submit() || l.is_prefetch_busy()) return;
    if (plan_preattn_prefetch(l, pending_preattn.ids, pending_preattn.margins, live,
                              eff_max, eff_m1, forbid_layer)) {
        l.pa_last_cnt = 0;
        for (const auto &tr : l.prefetch_transfers) {
            if (l.pa_last_cnt < 4) l.pa_last_exps[l.pa_last_cnt++] = tr.expert;
        }
        ema_pref_cnt += float(l.prefetch_transfers.size());
        prefetcher->submit(l);
    } else if (psi_bridge && psi_bridge->loaded() && prefetcher->is_idle()) {
        launch_psi_idle_prefetch(l.index);
    }
}

void MetalExperts::handle_job(const sm_dispatched_job &dj) {

    auto &l = *static_cast<Layer *>(dj.layer);
    const int rows = dj.rows;
    const int live = std::clamp(dj.live, 0, rows);
    if ((dj.flags & 1024) != 0) {
        pending_preattn.layer = &l;
        pending_preattn.live = live;
        const int n_copy = std::min(live * top, 64);
        std::memcpy(pending_preattn.ids, dj.work_buf, size_t(n_copy) * sizeof(int));
        std::memcpy(pending_preattn.margins, dj.work_buf + 64, size_t(n_copy) * sizeof(float));
        if ((dj.flags & 4096) != 0) {
            // Post-SM_EXPERT_BEGIN hidden pre-attention launch: demand(l-1) just completed.
            launch_pending_preattn(last_demand_layer, last_demand_zero);
        } else if ((dj.flags & 2048) != 0) {
            // Immediate post-KV-ready / post-FFN pre-attention launch.
            launch_pending_preattn(l.index > 0 ? l.index - 1 : -1, /*zero_demand=*/true);
        }
        return;
    }
    const bool direct_mode = (dj.flags & 1) != 0;
    const bool two_stage = (dj.flags & 4) != 0;
    const bool gpu_stage1 = (dj.flags & 8) != 0;
    const bool need_done = !direct_mode && !(direct_rows(rows) && cpu_cap == 0 && l.slots_count >= rows * top);
    const int active_map_rows = direct_mode ? rows : live;
    const size_t tokens = size_t(rows) * hidden;
    const size_t assignments = size_t(rows) * top;
    const float *x = dj.work_buf;
    const int *ids = reinterpret_cast<const int *>(dj.work_buf + tokens);
    const float *weights = dj.work_buf + tokens + assignments;
    const int *pred_ids = reinterpret_cast<const int *>(dj.work_buf + tokens + 2 * assignments);
    int *cpu_flag = reinterpret_cast<int *>(dj.work_buf + tokens + 3 * assignments);
    float *cpu_sum = dj.work_buf + tokens + 3 * assignments + 4;

    if (two_stage) {
        if (l.index == 1 && prefetcher) prefetcher->abort_batch();
        if (!l.prefetch_transfers.empty() && !l.prefetch_busy_fast.load(std::memory_order_acquire)) l.finish_prefetch_gpu_map();
        const int max_deferred_misses = rows * 8;
        bool stage1_hit[64];
        int raw_stage1_misses = 0;
        const int n_assign = active_map_rows * 8;
        for (int j = 0; j < n_assign; ++j) {
            const int id = ids[j];
            if (id < 0 || id >= total) {
                throw std::runtime_error("Invalid Metal expert route: two_stage layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(rows) + " seq=" + std::to_string(dj.seq));
            }
            stage1_hit[j] = gpu_stage1 ? (dj.routed_out[j] >= 0) : (l.gpu_lookup[id] >= 0);
            if (!stage1_hit[j])
                ++raw_stage1_misses;
        }

        if (raw_stage1_misses > 0 && prefetcher && !l.prefetch_busy_fast.load(std::memory_order_acquire)) prefetcher->abort_batch();
        if (l.pa_last_cnt > 0) {
            int pa_hits = 0;
            for (int p = 0; p < l.pa_last_cnt; ++p) {
                const int pe = l.pa_last_exps[p];
                for (int j = 0; j < n_assign; ++j) {
                    if (ids[j] == pe) { ++pa_hits; break; }
                }
            }
            constexpr float pa_ema_decay = 0.96f;
            l.pa_ema_hits = l.pa_ema_hits * pa_ema_decay + float(pa_hits);
            l.pa_ema_sent = l.pa_ema_sent * pa_ema_decay + float(l.pa_last_cnt);
            l.pa_last_cnt = 0;
        }
        tok_observe_decode(l.index, ids, active_map_rows);
        bool pref_in_flight = false;
        {
            std::lock_guard plock(l.prefetch_mtx);
            pref_in_flight = l.prefetch_busy;
        }
        int in_flight_ids[32];
        int n_in_flight = 0;
        if (pref_in_flight) {
            bool any_aborted = false;
            for (const auto &tr : l.prefetch_transfers) {
                if (tr.aborted) { any_aborted = true; break; }
            }
            if (any_aborted) {
                l.finish_prefetch_gpu_map();
                pref_in_flight = false;
            } else {
                for (const auto &tr : l.prefetch_transfers)
                    if (n_in_flight < 32) in_flight_ids[n_in_flight++] = tr.slot;
            }
        } else if (!l.prefetch_transfers.empty()) {
            l.finish_prefetch_gpu_map();
        }

        const bool psi_on = (psi_bridge && psi_bridge->loaded());
        if (psi_on) {
            cur_verify_layer.store(l.index, std::memory_order_release);
            edf_notify_layer_progress();
            if (l.index >= 1 && l.index < 40 && !psi_cur_routed.empty()) {
                const int l0 = l.index - 1;
                uint8_t *rp = psi_cur_routed.data() + size_t(l0) * 256;
                for (int j = 0; j < n_assign; ++j) rp[ids[j]] = 1;
                const int nr = std::min(live, 8);
                for (int r = 0; r < nr; ++r) {
                    uint8_t *dst = round_top8.data() + (size_t(r) * 39 + size_t(l0)) * 8;
                    for (int k = 0; k < 8; ++k) dst[k] = uint8_t(ids[r * 8 + k]);
                }
            }
        }

        DeferredStats dstats{};
        int miss_slots[64];
        uint32_t miss_masks[64];
        int num_miss = 0;
        bool need_prefetch_wait = false;
        int wait_exps[32], wait_slots[32];
        int n_wait_exps = 0;
        int edf_wait_slots[32], edf_wait_exps[32];
        int n_edf_wait = 0;
        {
            std::unique_lock meta_lk(pool_meta_mtx, std::defer_lock);
            if (false) meta_lk.lock();
            if (l.pool_ref) {
                SlotPool &sp = *l.pool_ref;
                for (int j = 0; j < n_assign; ++j) {
                    const int eid = ids[j];
                    const int sl = l.lookup[eid];
                    if (sl >= 0) {
                        if (sp.slot_prob[sl]) sp.slot_prob[sl] = 0;
                        if (sp.slot_inflight[sl].load(std::memory_order_acquire)) {
                            sp.slot_urgent[sl].store(1, std::memory_order_release);
                            bool dup = false;
                            for (int wi = 0; wi < n_edf_wait; ++wi)
                                if (edf_wait_slots[wi] == sl) { dup = true; break; }
                            if (!dup && n_edf_wait < 32) {
                                edf_wait_slots[n_edf_wait] = sl;
                                edf_wait_exps[n_edf_wait] = eid;
                                ++n_edf_wait;
                            }
                        }
                    }
                }
            }
            plan_layer_cache(l, ids, active_map_rows, live, /*predict=*/false,
                             prefetch_budget, l.demand_transfers,
                             n_in_flight ? in_flight_ids : nullptr, n_in_flight, -1, &dstats);

            if (raw_stage1_misses > 0) {
                for (int r = 0; r < active_map_rows; ++r) {
                    for (int k = 0; k < 8; ++k) {
                        const int j = r * 8 + k;
                        if (stage1_hit[j]) continue;
                        const int eid = ids[j];
                        const int slot = l.lookup[eid];
                        dj.routed_out[j] = slot;
                        if (slot >= 0) {
                            if (n_in_flight > 0 && has_slot(in_flight_ids, n_in_flight, slot)) {
                                need_prefetch_wait = true;
                                bool dup = false;
                                for (int wi = 0; wi < n_wait_exps; ++wi)
                                    if (wait_exps[wi] == eid) { dup = true; break; }
                                if (!dup && n_wait_exps < 32) {
                                    wait_exps[n_wait_exps] = eid;
                                    wait_slots[n_wait_exps] = slot;
                                    ++n_wait_exps;
                                }
                            }
                            pack_dedup_job(num_miss, miss_slots, miss_masks, slot, r, k, rows);
                        }
                    }
                }
            }
        }
        int *out = dj.routed_out + 3 * expert_job_storage_rows(rows) * 8;
        if (dj.flags & MetalMissGrid::flag)
            MetalMissGrid::pack(out, rows, hidden, inner, num_miss, miss_slots, miss_masks);
        else
            flush_dedup_jobs(out, max_deferred_misses, num_miss, miss_slots, miss_masks);
        gpu_jobs += size_t(live) * top;
        if (dstats.count > 0)
            apply_deferred_stats(l, dstats);

        // On 3:1 GDN:QSA hybrid models, skip legacy unaligned prefetch directly before QSA layers
        // so background expert reads do not contend with synchronous QSA KV SSD reads.
        if (l.dynamic_cache) {
            const bool qsa_kv_io = kv_overflow_active.load(std::memory_order_relaxed) &&
                                   (layers.size() % 4 == 0) && ((l.index % 4) == 3);
            const float urgent_obs = (!l.demand_transfers.empty() || qsa_kv_io) ? 1.0f : 0.0f;
            ema_urgent_layer_prob = 0.994f * ema_urgent_layer_prob + 0.006f * urgent_obs;
            constexpr float kIoDecay = 0.992f;
            ema_dem_us *= kIoDecay;
            ema_dem_cnt *= kIoDecay;
            ema_pref_wait_us *= kIoDecay;
            ema_pref_cnt *= kIoDecay;
        }
        const bool next_qsa = (layers.size() % 4 == 0) && (((l.index + 1) % 4) == 3);
        const bool allow_legacy_next = !next_qsa;
        if (!pref_in_flight && n_edf_wait == 0 && l.demand_transfers.empty()) {
            last_demand_layer = l.index;
            last_demand_zero = true;
            if (!l.prefetch_transfers.empty())
                l.finish_prefetch_gpu_map();
            sm_storage_signal_done(storage.get(), dj.seq);
            if (pending_preattn.layer) {
                launch_pending_preattn(l.index, /*zero_demand=*/true);
            } else if (!psi_on && dj.pred_mode && allow_legacy_next && prefetcher && prefetcher->can_submit()) {
                if (Layer *nx = plan_next_prefetch(l, pred_ids, live, 4))
                    prefetcher->submit(*nx);
            }

            if (l.index == int(layers.size()) - 1) {
                warm_free_slots_global(kv_overflow_active.load(std::memory_order_relaxed) ? 8 : 20);
            }
        } else {
            bool had_dem = !l.demand_transfers.empty();
            if (had_dem) {
                const auto t_dem0 = std::chrono::steady_clock::now();
                NvmeUrgentGuard urgent_guard;
                const size_t ntr = l.demand_transfers.size();
                DemandLoadCtx dctx{shard_files, l};
                if (l.v2_shard >= 0) {
                    if (ntr <= 3)
                        pool.run(ntr * 3, load_demand_expert_v2_part3, &dctx);
                    else
                        pool.run(ntr, load_demand_expert_v2, &dctx);
                } else {
                    pool.run(ntr * 3, load_demand_matrix, &dctx);
                }
                if (psi_on) {
                    std::lock_guard mlk(pool_meta_mtx);
                    l.finish_demand_gpu_map();
                } else {
                    l.finish_demand_gpu_map();
                }
                if (l.dynamic_cache) {
                    ema_dem_us += std::chrono::duration<float, std::micro>(
                        std::chrono::steady_clock::now() - t_dem0).count();
                    ema_dem_cnt += float(ntr);
                }
            }
            const bool will_wait_pref = (n_edf_wait > 0 && l.pool_ref) || (pref_in_flight && need_prefetch_wait);
            const auto t_wait0 = will_wait_pref ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
            if (n_edf_wait > 0 && l.pool_ref) {
                SlotPool &sp = *l.pool_ref;
                for (int wi = 0; wi < n_edf_wait; ++wi) {
                    const int sl = edf_wait_slots[wi];
                    while (sp.slot_inflight[sl].load(std::memory_order_acquire)) {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#else
                        std::this_thread::yield();
#endif
                    }
                }
                std::lock_guard mlk(pool_meta_mtx);
                if (l.gpu_lookup) {
                    for (int wi = 0; wi < n_edf_wait; ++wi) {
                        if (l.lookup[edf_wait_exps[wi]] == edf_wait_slots[wi])
                            __atomic_store_n(&l.gpu_lookup[edf_wait_exps[wi]], edf_wait_slots[wi], __ATOMIC_RELEASE);
                    }
                }
            }
            if (pref_in_flight && need_prefetch_wait) {
                if (l.v2_shard >= 0 && l.gpu_lookup) {
                    for (int wi = 0; wi < n_wait_exps; ++wi) {
                        const int we = wait_exps[wi], ws = wait_slots[wi];
                        while (__atomic_load_n(&l.gpu_lookup[we], __ATOMIC_ACQUIRE) != ws &&
                               l.prefetch_busy_fast.load(std::memory_order_acquire)) {
#if defined(__aarch64__)
                            asm volatile("yield" ::: "memory");
#else
                            std::this_thread::yield();
#endif
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (!l.prefetch_busy_fast.load(std::memory_order_acquire) && !l.prefetch_transfers.empty())
                        l.finish_prefetch_gpu_map();
                } else {
                    l.finish_prefetch_gpu_map();
                }
            } else if (!pref_in_flight && !l.prefetch_transfers.empty()) {
                l.finish_prefetch_gpu_map();
            }
            if (will_wait_pref && l.dynamic_cache) {
                ema_pref_wait_us += std::chrono::duration<float, std::micro>(
                    std::chrono::steady_clock::now() - t_wait0).count();
            }
            sm_storage_signal_done(storage.get(), dj.seq);
            if (l.index == int(layers.size()) - 1) {
                warm_free_slots_global(kv_overflow_active.load(std::memory_order_relaxed) ? 8 : 20);
            }
            const bool zero_dem = !had_dem;
            last_demand_layer = l.index;
            last_demand_zero = zero_dem;

            if (pending_preattn.layer) {
                launch_pending_preattn(l.index, /*zero_demand=*/zero_dem);
            } else if (!psi_on && dj.pred_mode && allow_legacy_next && prefetcher && prefetcher->can_submit()) {
                if (!l.is_prefetch_busy() && !l.prefetch_transfers.empty())
                    l.finish_prefetch_gpu_map();
                if (Layer *nx = plan_next_prefetch(l, pred_ids, live, 4))
                    prefetcher->submit(*nx);
            }

        }
        return;
    }

    if (gpu_stage1) {
        gpu_jobs += size_t(live) * top;
        last_demand_layer = l.index;
        last_demand_zero = true;
        if (pending_preattn.layer) {
            launch_pending_preattn(l.index, /*zero_demand=*/true);
        } else if (dj.pred_mode) {
            trigger_next_prefetch(l, pred_ids, live, 2);
        }

        if (need_done)
            sm_storage_signal_done(storage.get(), dj.seq);
        return;
    }

    const bool gpu_cold = (dj.flags & 32) != 0 && l.dyn_ord >= 0 && l.staging_gate != nullptr;
    if (gpu_cold) {
        tok_observe_prefill(l.index, ids, live);
        const int next_ord = l.dyn_ord + kStagingBanks - 1;
        bool first = true, last = true;
        if (group_chunks > 1) {
            first = l.dyn_ord != last_stage_ord;
            last_stage_ord = l.dyn_ord;
            stage_repeat = first ? 1 : stage_repeat + 1;
            last = stage_repeat == group_chunks;
        }
        if (first && l.dyn_ord >= 1 && next_ord < int(dual_dyn_layers.size()))
            enqueue_stage_load(next_ord, dual_chunk_gen);

        const int bank = l.dyn_ord % kStagingBanks;
        auto wait_bank_ready = [&]() {
            std::unique_lock slk(stage_mtx);
            stage_done_cv.wait(slk, [this, bank, ord = l.dyn_ord, gen = dual_chunk_gen] {
                return (bank_ready_ord[bank] == ord && bank_ready_gen[bank] == gen) ||
                       stage_failure != nullptr;
            });
            if (stage_failure)
                std::rethrow_exception(stage_failure);
        };

        const bool seed = seed_decode_chunk && last && l.dynamic_cache && l.pool_ref &&
                          l.slots_count > 0 && rows >= kDualMinChunkRows;
        const bool recent_seed = seed && group_chunks > 1 && total == kSeedExperts &&
                                 top == 8 && cpu_cap == 0 && live >= kSeedRows;
        if (seed && !recent_seed) {
            bool used_in_chunk[4096]{};
            for (int r = 0; r < active_map_rows; ++r) {
                for (int k = 0; k < top; ++k) {
                    const int id = ids[r * top + k];
                    if (id < 0 || id >= total)
                        throw std::runtime_error("Invalid Metal expert route: seed layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " rows=" + std::to_string(rows));
                    used_in_chunk[id] = true;
                    if (r < live)
                        ++l.prefill_hits[id];
                }
            }
            wait_bank_ready();

            SlotPool &sp = *l.pool_ref;
            struct ResCand { int slot; int expert; uint32_t hits; };
            struct ColdCand { int expert; int cold_slot; uint32_t hits; };
            ResCand res_cands[4096];
            ColdCand cold_cands[1024];
            int n_res = 0, n_cold = 0;
            for (int s = 0; s < sp.slots_count && n_res < 4096; ++s) {
                if (sp.owners[s].layer == l.index) {
                    const int e = sp.owners[s].expert;
                    if (e >= 0 && e < total)
                        res_cands[n_res++] = {s, e, l.prefill_hits[e]};
                }
            }
            for (int e = 0; e < total && n_cold < 1024; ++e) {
                if (l.lookup[e] < 0 && l.cold_rank[e] >= 0 && l.prefill_hits[e] > 0)
                    cold_cands[n_cold++] = {e, l.cold_rank[e], l.prefill_hits[e]};
            }
            std::sort(res_cands, res_cands + n_res, [](const ResCand &a, const ResCand &b) {
                if (a.hits != b.hits) return a.hits < b.hits;
                return a.expert > b.expert;
            });
            std::sort(cold_cands, cold_cands + n_cold, [](const ColdCand &a, const ColdCand &b) {
                if (a.hits != b.hits) return a.hits > b.hits;
                return a.expert < b.expert;
            });

            struct SwapPair { int res_slot; int res_exp; int cold_exp; int cold_slot; };
            SwapPair two_way[20];
            SwapPair one_way[48];
            int n_two = 0, n_one = 0;
            const int max_pairs = std::min({n_res, n_cold, 64});
            for (int k = 0; k < max_pairs; ++k) {
                if (cold_cands[k].hits <= res_cands[k].hits + 2)
                    break;
                const int rs = res_cands[k].slot;
                const int re = res_cands[k].expert;
                const int ce = cold_cands[k].expert;
                const int cs = cold_cands[k].cold_slot;
                if (!used_in_chunk[re]) {
                    if (n_one < 48)
                        one_way[n_one++] = {rs, re, ce, cs};
                } else if (n_two < 20 && cold_cands[k].hits > res_cands[k].hits * 2 + 8) {
                    two_way[n_two++] = {rs, re, ce, cs};
                    sp.owners[rs] = {int16_t(l.index), int16_t(ce)};
                    l.lookup[re] = -1;
                    l.lookup[ce] = rs;
                    l.cold_rank[re] = cs;
                    l.cold_rank[ce] = -1;
                }
            }
            if (n_two > 0) {
                const SwapPair *sw_ptr = two_way;
                Layer *lp = &l;
                dispatch_apply(size_t(n_two) * 3,
                               dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t task) {
                    const SwapPair &sw = sw_ptr[task / 3];
                    const int part = int(task % 3);
                    Tensor *rt = (part == 0) ? lp->gate.resident : (part == 1) ? lp->up.resident : lp->down.resident;
                    Tensor *st = (part == 0) ? lp->staging_gate  : (part == 1) ? lp->staging_up  : lp->staging_down;
                    const size_t stride = rt->nb[2];
                    char *rp = static_cast<char *>(rt->data) + size_t(sw.res_slot) * stride;
                    char *sp_data = static_cast<char *>(st->data) + size_t(sw.cold_slot) * stride;
                    alignas(64) char tmp[4096];
                    for (size_t off = 0; off < stride; off += sizeof(tmp)) {
                        const size_t n = std::min(sizeof(tmp), stride - off);
                        std::memcpy(tmp, rp + off, n);
                        std::memcpy(rp + off, sp_data + off, n);
                        std::memcpy(sp_data + off, tmp, n);
                    }
                });
            }

            int *cold_routed_out = dj.routed_out + size_t(rows) * top;
            for (int r = 0; r < rows; ++r) {
                if (r >= active_map_rows) {
                    for (int k = 0; k < top; ++k) {
                        dj.routed_out[r * top + k] = -1;
                        cold_routed_out[r * top + k] = -1;
                    }
                    continue;
                }
                for (int k = 0; k < top; ++k) {
                    const int j = r * top + k;
                    const int id = ids[j];
                    const int slot = l.slots_count ? l.lookup[id] : -1;
                    dj.routed_out[j] = slot;
                    cold_routed_out[j] = (slot >= 0 || r >= live) ? -1 : l.cold_rank[id];
                }
            }
            cpu_flag[0] = 0;
            gpu_jobs += size_t(live) * top;
            sm_storage_signal_ready(storage.get(), dj.seq);

            // Overlap 1-way memcpy of unused resident slots behind GPU resident mul_mat_id execution!
            if (n_one > 0) {
                const SwapPair *ow_ptr = one_way;
                Layer *lp = &l;
                dispatch_apply(size_t(n_one) * 3,
                               dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t task) {
                    const SwapPair &sw = ow_ptr[task / 3];
                    const int part = int(task % 3);
                    Tensor *rt = (part == 0) ? lp->gate.resident : (part == 1) ? lp->up.resident : lp->down.resident;
                    Tensor *st = (part == 0) ? lp->staging_gate  : (part == 1) ? lp->staging_up  : lp->staging_down;
                    const size_t stride = rt->nb[2];
                    char *rp = static_cast<char *>(rt->data) + size_t(sw.res_slot) * stride;
                    const char *sp_data = static_cast<const char *>(st->data) + size_t(sw.cold_slot) * stride;
                    std::memcpy(rp, sp_data, stride);
                });
                for (int k = 0; k < n_one; ++k) {
                    const auto &sw = one_way[k];
                    sp.owners[sw.res_slot] = {int16_t(l.index), int16_t(sw.cold_exp)};
                    l.lookup[sw.res_exp] = -1;
                    l.lookup[sw.cold_exp] = sw.res_slot;
                }
            }

            sm_storage_signal_done(storage.get(), dj.seq);
            return;
        }

        int *cold_routed_out = dj.routed_out + size_t(rows) * top;
        for (int r = 0; r < rows; ++r) {
            if (r >= active_map_rows) {
                for (int k = 0; k < top; ++k) {
                    dj.routed_out[r * top + k] = -1;
                    cold_routed_out[r * top + k] = -1;
                }
                continue;
            }
            for (int k = 0; k < top; ++k) {
                const int j = r * top + k;
                const int id = ids[j];
                if (id < 0 || id >= total)
                    throw std::runtime_error("Invalid Metal expert route: cold layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(rows));
                if (l.dynamic_cache && r < live && rows >= kDualMinChunkRows)
                    ++l.prefill_hits[id];
                const int slot = l.slots_count ? l.lookup[id] : -1;
                dj.routed_out[j] = slot;
                cold_routed_out[j] = (slot >= 0 || r >= live) ? -1 : l.cold_rank[id];
            }
        }
        cpu_flag[0] = 0;
        gpu_jobs += size_t(live) * top;

        if (recent_seed) {
            // The worker has finished the previous seed for this bank.
            // All live IDs were checked above. Consume the work buffer
            // before releasing it back to the GPU.
            wait_bank_ready();
            auto &pending = pending_seed[bank];
            if (pending.layer) throw std::runtime_error("Metal expert seed bank still in use");
            pending.hits.fill(0);
            for (int j = (live - kSeedRows) * top; j < live * top; ++j) ++pending.hits[ids[j]];
            pending.layer = &l;
            sm_storage_signal_ready(storage.get(), dj.seq);
        } else {
            sm_storage_signal_ready(storage.get(), dj.seq);
            wait_bank_ready();
        }
        sm_storage_signal_done(storage.get(), dj.seq);
        return;
    }

    if (!two_stage && !gpu_stage1) tok_observe_prefill(l.index, ids, live);
    l.finish_prefetch_gpu_map();
    if (l.dynamic_cache && active_map_rows > 0) {
        plan_layer_cache(l, ids, active_map_rows, live, /*predict=*/false,
                         prefetch_budget, l.demand_transfers);
        if (!l.demand_transfers.empty()) {
            DemandLoadCtx dctx{shard_files, l};
            pool.run(l.demand_transfers.size() * 3, load_demand_matrix, &dctx);
            l.finish_demand_gpu_map();
        }
    }

    // Populate resident slots and count CPU misses.
    cold_jobs.clear();
    std::vector<int> rows_to_quantize;
    for (int r = 0; r < rows; ++r) {
        if (r >= active_map_rows) {
            for (int k = 0; k < top; ++k)
                dj.routed_out[r * top + k] = -1;
            continue;
        }
        bool row_has_cold = false;
        for (int k = 0; k < top; ++k) {
            const int j = r * top + k;
            const int id = ids[j];
            if (id < 0 || id >= total)
                throw std::runtime_error("Invalid Metal expert route: dispatch layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(rows));
            if (((seed_decode_chunk && l.dynamic_cache && rows >= kDualMinChunkRows) ||
                 (l.index == 0 && !l.prefill_hits.empty())) && r < live)
                ++l.prefill_hits[id];
            const int slot = l.slots_count ? l.lookup[id] : -1;
            dj.routed_out[j] = slot;
            if (slot < 0 && r < live) {
                cold_jobs.push_back(j);
                row_has_cold = true;
            }
        }
        if (row_has_cold)
            rows_to_quantize.push_back(r);
    }

    // Build groups of four tokens when the zero-spill path is active.
    if (l.slots_count > 0 && dedup_rows(rows) && top == 8 && l.supports_zero_spill) {
        int unique_slots[64];
        uint32_t unique_masks[64];
        int num_unique = 0;
        for (int r = 0; r < active_map_rows; ++r) {
            for (int k = 0; k < 8; ++k) {
                const int slot = dj.routed_out[r * 8 + k];
                if (slot >= 0)
                    pack_dedup_job(num_unique, unique_slots, unique_masks, slot, r, k, rows);
            }
        }
        flush_dedup_jobs(dj.routed_out + rows * 8, rows * 8, num_unique, unique_slots, unique_masks);
    }

    cpu_jobs += cold_jobs.size();
    gpu_jobs += size_t(live) * top - cold_jobs.size();

    if (cold_jobs.empty()) {
        cpu_flag[0] = 0;

        sm_storage_signal_ready(storage.get(), dj.seq);
        if (dj.pred_mode)
            trigger_next_prefetch(l, pred_ids, live, 2);
        if (need_done) {

            sm_storage_signal_done(storage.get(), dj.seq);
        }
        return;
    }

    // Let GPU start resident sm_gate_up + sm_down_exps immediately!

    sm_storage_signal_ready(storage.get(), dj.seq);

    // Start async NVMe prefetch for layer i + 1 before running CPU outlier compute!
    if (dj.pred_mode)
        trigger_next_prefetch(l, pred_ids, live);

    // Quantize input rows needed by cold experts.
    if (rows_to_quantize.size() == 1) {
        const int r = rows_to_quantize[0];
        l.gate.quantize(x + size_t(r) * hidden, cpu_x.data() + size_t(r) * x_stride, hidden);
    } else if (!rows_to_quantize.empty()) {
        QuantRowsCtx qctx{*this, l, x, rows_to_quantize.data()};
        pool.run(rows_to_quantize.size(), quantize_input_row, &qctx);
    }

    // Group cold jobs by unique expert ID so each cold expert is read from SSD once!
    std::fill(expert_group_map.begin(), expert_group_map.end(), -1);
    groups.clear();
    for (int job : cold_jobs) {
        const int e = ids[job];
        int &g = expert_group_map[e];
        if (g < 0) {
            g = int(groups.size());
            groups.push_back({e, 0, 0});
        }
        ++groups[g].count;
    }
    group_jobs.resize(cold_jobs.size());
    int cursor = 0;
    for (auto &grp : groups) {
        grp.first_idx = cursor;
        cursor += grp.count;
        grp.count = 0;
    }
    for (int job : cold_jobs) {
        auto &grp = groups[expert_group_map[ids[job]]];
        group_jobs[grp.first_idx + grp.count++] = job;
    }
    std::sort(groups.begin(), groups.end(),
              [](const ColdGroup &a, const ColdGroup &b) { return a.count > b.count; });

    const int total_groups = int(groups.size());
    const int block_sz = int(ggml_blck_size(l.down.traits->vec_dot_type));
    const int max_gate_tiles = std::max(1, inner / block_sz);

    for (int offset = 0; offset < total_groups; offset += max_scratch_experts) {
        const int chunk = std::min(max_scratch_experts, total_groups - offset);
        ScratchLoadCtx lctx{*this, l, offset};
        pool.run(size_t(chunk) * 3, load_scratch_matrix, &lctx);

        const int gate_tiles = chunk <= cpu_threads / 2
                                   ? std::min(max_gate_tiles, std::max(1, cpu_threads / chunk))
                                   : 1;
        TileWorkCtx gctx{*this, l, weights, offset, chunk, gate_tiles, /*down_phase=*/false};
        pool.run(size_t(chunk) * gate_tiles, compute_tile, &gctx);

        const int down_tiles = chunk <= cpu_threads
                                   ? std::min(8, std::max(1, (cpu_threads + chunk - 1) / chunk))
                                   : 1;
        TileWorkCtx dctx{*this, l, weights, offset, chunk, down_tiles, /*down_phase=*/true};
        pool.run(size_t(chunk) * down_tiles, compute_tile, &dctx);
    }

    std::fill_n(cpu_sum, size_t(live) * hidden, 0.f);
    for (int job : cold_jobs) {
        float *dst = cpu_sum + size_t(job / top) * hidden;
        const float *src = cpu_partial.data() + size_t(job) * hidden;
        for (int col = 0; col < hidden; ++col)
            dst[col] += src[col];
    }
    cpu_flag[0] = 1;

    sm_storage_signal_done(storage.get(), dj.seq);
}

void MetalExperts::coord_loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    std::unique_lock lock(coord_mtx);
    for (;;) {
        coord_cv.wait(lock, [this] { return round_active || stopping; });
        if (stopping && !round_active) return;
        lock.unlock();

        sm_dispatched_job dj{};
        while (sm_storage_next_job(storage.get(), &dj, &round_active)) {
            try {
                handle_job(dj);
            } catch (...) {
                if (!failure) failure = std::current_exception();
                if (dj.flags & MetalMissGrid::flag) {
                    // The submitted command still has to drain. No
                    // indirect dispatch may use an uninitialized grid.
                    auto *out = dj.routed_out + 3 * expert_job_storage_rows(dj.rows) * 8;
                    MetalMissGrid::pack(out, dj.rows, hidden, inner, 0, nullptr, nullptr);
                }
                wait_async_ple();
                sm_storage_disarm_ple(storage.get());
                sm_storage_signal_ready(storage.get(), dj.seq);
                sm_storage_signal_done(storage.get(), dj.seq);
            }
        }
        lock.lock();
    }
}

bool MetalExperts::submit_async_ple_warm(const Weights &m, const Tensor &table, std::span<const int> rows) {
    if (!ple_queue || !ple_group || layers.empty() || rows.empty())
        return false;
    wait_async_ple();
    async_warm_rows.assign(rows.begin(), rows.end());
    async_warm_ctx = {&m, &table, async_warm_rows.data(), async_warm_rows.size()};
    async_warm_pending.store(true, std::memory_order_release);
    dispatch_group_async_f(ple_group, ple_queue, &async_warm_ctx, run_async_ple_warm);
    return true;
}

bool MetalExperts::submit_async_ple(const Weights &m, const Tensor &table, std::span<const int> rows,
                      Tensor *ple_in) {
    if (!ple_queue || !ple_group || layers.empty() || !ple_in || !ple_in->data || rows.empty() || !storage)
        return false;
    wait_async_ple();
    async_ple_rows.assign(rows.begin(), rows.end());
    const uint64_t seq = sm_storage_arm_ple(storage.get(), ple_in->data);
    if (!seq) return false;
    async_ple_ctx = {&m, &table, ple_in->data, async_ple_rows.data(), async_ple_rows.size(), storage.get(), seq};
    async_ple_pending.store(true, std::memory_order_release);

    dispatch_group_async_f(ple_group, ple_queue, &async_ple_ctx, run_async_ple);
    return true;
}

void MetalExperts::prepare() {
    failure = {};
    {
        std::lock_guard lock(coord_mtx);
        round_active = true;
    }
    coord_cv.notify_one();
}

} // namespace qwenedge::native::metal
