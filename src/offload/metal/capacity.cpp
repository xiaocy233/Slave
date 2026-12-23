#include "experts.hpp"
#include "backend/metal/replay.h"

namespace qwenedge::native::metal {

void MetalExperts::parallel_copy_bytes(void *dst, const void *src, size_t bytes) {
    if (!bytes) return;
    constexpr size_t min_chunk = size_t{256} << 10;
    const size_t n_tasks = std::min<size_t>(12, (bytes + min_chunk - 1) / min_chunk);
    if (n_tasks <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    struct CopySliceCtx {
        char *d;
        const char *s;
        size_t total;
        size_t parts;
    } cctx{static_cast<char *>(dst), static_cast<const char *>(src), bytes, n_tasks};
    pool.run(n_tasks, [](void *opaque, size_t idx) {
        const auto &c = *static_cast<const CopySliceCtx *>(opaque);
        const size_t page_sz = 16384;
        size_t b = (c.total * idx / c.parts) & ~(page_sz - 1);
        size_t e = (idx + 1 == c.parts) ? c.total : ((c.total * (idx + 1) / c.parts) & ~(page_sz - 1));
        if (idx == 0) b = 0;
        if (e > b) std::memcpy(c.d + b, c.s + b, e - b);
    }, &cctx);
}

void MetalExperts::prepare_pool_remap(PoolMapping *mapping, Tensor *res, const Tensor *w, int new_s) {
    if (mapping && !mapping->data && res && new_s > res->ne[2])
        mapping->adopt(res->data, ggml_nbytes(res), size_t(4096) * w->nb[2]);
}

void MetalExperts::resize_pool_matrix(Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w, int new_s, int copy_s,
                        PoolMapping *mapping) {
    const size_t bytes = size_t(copy_s) * w->nb[2];
    auto next_arena = arena(4 * ggml_tensor_overhead());
    auto *next = expert_planes::mark(ggml_new_tensor_3d(next_arena.get(), w->type, w->ne[0], w->ne[1], new_s), plane_layout);

    prepare_pool_remap(mapping, res, w, new_s);
    if (mapping && mapping->data) {

        buf.reset();

        buf = mapping->view(saved_gpu, next);
        ar = std::move(next_arena);
        res = next;
        return;
    }

    // Allocate the new ~75-110 MiB pool matrix directly while the old buffer is live,
    // and fault/copy pages across 12 CPU threads in parallel.
    Buffer direct_buf(ggml_backend_alloc_ctx_tensors(next_arena.get(), saved_gpu));
    if (direct_buf) {
        ggml_backend_buffer_set_usage(direct_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        parallel_copy_bytes(next->data, res->data, bytes);
        buf = std::move(direct_buf);
        ar = std::move(next_arena);
        res = next;
        return;
    }

    // Tight-memory fallback: stage through anonymous mmap if direct allocation could not coexist.
    auto unmap = [bytes](void *p) { munmap(p, bytes); };
    std::unique_ptr<void, decltype(unmap)> copy(nullptr, unmap);
    if (bytes) {
        void *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (ptr == MAP_FAILED) throw std::bad_alloc();
        copy.reset(ptr);
        std::memcpy(ptr, res->data, bytes);
    }
    buf.reset();
    buf.reset(ggml_backend_alloc_ctx_tensors(next_arena.get(), saved_gpu));
    if (!buf) throw std::runtime_error("Cannot resize Metal expert pool");
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (bytes) std::memcpy(next->data, copy.get(), bytes);
    ar = std::move(next_arena);
    res = next;
}

size_t MetalExperts::decode_expand_budget(size_t extra_state_bytes) const {
    if (manual_slots || !saved_gpu) return 0;
    size_t cur_pool_bytes = 0;
    for (const auto &sp_ptr : slot_pools) {
        const auto &sp = *sp_ptr;
        if (sp.gate_buf) cur_pool_bytes += ggml_backend_buffer_get_size(sp.gate_buf.get());
        if (sp.up_buf)   cur_pool_bytes += ggml_backend_buffer_get_size(sp.up_buf.get());
        if (sp.down_buf) cur_pool_bytes += ggml_backend_buffer_get_size(sp.down_buf.get());
    }
    ggml_backend_synchronize(saved_gpu);
    const size_t page = getpagesize();
    const size_t committed_total = sm_backend_allocated_bytes(saved_gpu);
    const size_t committed_non_pool = committed_total > cur_pool_bytes ? (committed_total - cur_pool_bytes) : 0;
    const size_t limit_rem = saved_budget.limit > committed_non_pool ? (saved_budget.limit - committed_non_pool) : 0;

    size_t avail = limit_rem;
    if (!saved_budget.user_specified) {
        size_t decode_ceiling = saved_budget.limit;
        if (startup_proven_limit) {
            if (saved_budget.physical <= (size_t{18} << 30)) {
                constexpr size_t small_mac_cushion = size_t{384} << 20;
                decode_ceiling = startup_proven_limit > small_mac_cushion
                                     ? (startup_proven_limit - small_mac_cushion)
                                     : startup_proven_limit;
            } else {
                decode_ceiling = std::min(saved_budget.limit, add_bytes(startup_proven_limit, size_t{256} << 20));
            }
        }
        const size_t proven_rem = decode_ceiling > committed_non_pool ? (decode_ceiling - committed_non_pool) : 0;
        avail = std::min(limit_rem, startup_proven_limit
                                        ? proven_rem
                                        : add_bytes(metal_available(saved_gpu, page), cur_pool_bytes));
    }
    const size_t psi_reserve = (psi_bridge && psi_bridge->loaded()) ? (size_t{1} << 20) : 0;
    const size_t reserve_decode = add_bytes(add_bytes(decode_graph_bytes, extra_state_bytes), (size_t{10} << 20) + psi_reserve);
    return avail > reserve_decode ? (avail - reserve_decode) : 0;
}

bool MetalExperts::expand_for_decode(size_t extra_state_bytes) {
    edf_pause_and_drain();
    for(auto&sp:slot_pools){sp->recycling.reset(); sp->slot_prob.fill(0); sp->slot_prob_epoch.fill(0);}
    ensure_psi_metal();

    if (manual_slots || slot_pools.empty() || !saved_gpu || cap <= 0 || cap >= total)
        return false;
    for (auto &l : layers)
        l->finish_prefetch_gpu_map();

    constexpr int l0_dec_slots_cfg = 176;

    size_t per_slot_all_pools = 0;
    size_t max_cap = size_t(total);
    for (const auto &sp_ptr : slot_pools) {
        const auto &sp = *sp_ptr;
        const auto &l0_p = *layers[sp.member_layers.front()];
        const size_t sb = l0_p.gate.weight->nb[2] + l0_p.up.weight->nb[2] + l0_p.down.weight->nb[2];
        per_slot_all_pools += sp.member_layers.size() * sb;
        max_cap = std::min(max_cap, size_t{4096} / sp.member_layers.size());
    }
    const size_t pre_pool_budget = decode_expand_budget(extra_state_bytes);
    const bool need_l0_reclaim = per_slot_all_pools > 0 && pre_pool_budget < max_cap * per_slot_all_pools;

    bool l0_changed = false;
    if (need_l0_reclaim && !l0_reclaimed && l0_dec_slots_cfg >= 64 && l0_dec_slots_cfg < total &&
        pin_layers == 1 && !layers.empty() && !layers[0]->dynamic_cache &&
        layers[0]->slots_count == total && layers[0]->resident_buf &&
        !layers[0]->prefill_hits.empty()) {
        auto &l0 = *layers[0];
        uint64_t pf_sum = 0;
        for (uint32_t h : l0.prefill_hits) pf_sum += h;
        if (pf_sum > 0) {
            ggml_backend_synchronize(saved_gpu);
            const int S = l0_dec_slots_cfg;
            std::vector<int> ranked(static_cast<size_t>(total));
            std::iota(ranked.begin(), ranked.end(), 0);
            std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                return l0.prefill_hits[a] > l0.prefill_hits[b];
            });
            auto sp = std::make_unique<SlotPool>();
            sp->member_layers = {0};
            sp->slots_count = S;
            sp->max_slots = S;
            sp->owners.assign(size_t(S), {-1, -1});
            auto alloc_l0_mat = [&](Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w) {
                ar = arena(4 * ggml_tensor_overhead());
                res = expert_planes::mark(ggml_new_tensor_3d(ar.get(), w->type, w->ne[0], w->ne[1], S), plane_layout);
                buf.reset(ggml_backend_alloc_ctx_tensors(ar.get(), saved_gpu));
                if (!buf) throw std::runtime_error("Cannot allocate Metal L0 decode pool");
                ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            };
            alloc_l0_mat(sp->gate_arena, sp->gate_buf, sp->gate_res, l0.gate.weight);
            alloc_l0_mat(sp->up_arena,   sp->up_buf,   sp->up_res,   l0.up.weight);
            alloc_l0_mat(sp->down_arena, sp->down_buf, sp->down_res, l0.down.weight);

            struct L0CopyCtx {
                const int *ranked;
                const int *old_lookup;
                const char *src_g, *src_u, *src_d;
                char *dst_g, *dst_u, *dst_d;
                size_t sg, su, sd;
            } cctx{
                ranked.data(), l0.lookup.data(),
                static_cast<const char *>(l0.gate.resident->data),
                static_cast<const char *>(l0.up.resident->data),
                static_cast<const char *>(l0.down.resident->data),
                static_cast<char *>(sp->gate_res->data),
                static_cast<char *>(sp->up_res->data),
                static_cast<char *>(sp->down_res->data),
                l0.gate.weight->nb[2], l0.up.weight->nb[2], l0.down.weight->nb[2]
            };
            pool.run(size_t(S), [](void *opaque, size_t s) {
                const auto &c = *static_cast<const L0CopyCtx *>(opaque);
                const int e = c.ranked[s];
                const int old_s = c.old_lookup[e];
                std::memcpy(c.dst_g + s * c.sg, c.src_g + size_t(old_s) * c.sg, c.sg);
                std::memcpy(c.dst_u + s * c.su, c.src_u + size_t(old_s) * c.su, c.su);
                std::memcpy(c.dst_d + s * c.sd, c.src_d + size_t(old_s) * c.sd, c.sd);
            }, &cctx);

            l0.resident_buf.reset();
            l0.arena_ctx.reset();
            l0_decode_pool = std::move(sp);
            l0.pool_ref = l0_decode_pool.get();
            l0.gate.resident = l0_decode_pool->gate_res;
            l0.up.resident   = l0_decode_pool->up_res;
            l0.down.resident = l0_decode_pool->down_res;
            l0.lookup.assign(size_t(total), -1);
            l0.slots.clear();
            for (int s = 0; s < S; ++s) {
                const int e = ranked[s];
                l0_decode_pool->owners[s] = {0, int16_t(e)};
                l0.lookup[e] = s;
            }
            l0.dynamic_cache = true;
            l0.slots_count = S;
            l0.owned_slots = S;
            l0.lrfu_seeded = false;
            l0.frequency.assign(size_t(total), 0);
            l0.last_use.assign(size_t(total), 0);
            l0.last_routed.assign(size_t(total), 0);
            l0.epoch = 0;
            l0.scratch_victims.reserve(size_t(S) + 64);
            l0.sync_gpu_lookup();
            l0_reclaimed = true;
            l0_changed = true;
        }
    }

    if (!per_slot_all_pools) return l0_changed;

    const size_t pool_budget = l0_changed ? decode_expand_budget(extra_state_bytes) : pre_pool_budget;
    if (!pool_budget) return l0_changed;

    std::vector<int> pool_new_s(slot_pools.size(), 0);
    std::vector<size_t> pool_sb(slot_pools.size(), 0);
    size_t used_bytes = 0;
    size_t sb_min = SIZE_MAX;
    size_t total_dyn_layers = 0;
    for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
        const auto &sp = *slot_pools[pi];
        const auto &l0_p = *layers[sp.member_layers.front()];
        const size_t sb = l0_p.gate.weight->nb[2] + l0_p.up.weight->nb[2] + l0_p.down.weight->nb[2];
        pool_sb[pi] = sb;
        sb_min = std::min(sb_min, sb);
        pool_new_s[pi] = sp.slots_count;
        used_bytes += size_t(sp.slots_count) * sb;
        total_dyn_layers += sp.member_layers.size();
    }

    // Build normalized sorted prefill-hit curves per layer for data-driven water-filling.
    std::vector<std::vector<double>> pf_norm(layers.size());
    std::vector<int> layer_r(layers.size(), 0);
    for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
        const auto &sp = *slot_pools[pi];
        const int n_mem = int(sp.member_layers.size());
        const int init_r = sp.slots_count / std::max(1, n_mem);
        for (int li : sp.member_layers) {
            layer_r[li] = std::min(total, init_r);
            auto &curve = pf_norm[li];
            curve.assign(size_t(total), 1.0 / double(std::max(1, total)));
            const auto &hits = layers[li]->prefill_hits;
            if (int(hits.size()) == total) {
                double sum = 0.0;
                for (uint32_t h : hits) sum += double(h);
                if (sum > 0.0) {
                    for (int e = 0; e < total; ++e) curve[e] = double(hits[e]) / sum;
                    std::sort(curve.begin(), curve.end(), std::greater<double>());
                }
            }
        }
    }

    // Latency-bandwidth-weighted prefill-tail water-filling across slot pools:
    // balances fixed NVMe IOPS latency (0.80) and expert byte size (0.20) per RAM byte.
    constexpr size_t rem_guard = size_t{2} << 20;
    constexpr double kFixedIopsFrac = 0.80;
    int added_slots = 0;
    if (pool_budget > used_bytes + rem_guard && sb_min < SIZE_MAX) {
        size_t rem = pool_budget - used_bytes - rem_guard;
        for (;;) {
            int best_pi = -1;
            int best_li = -1;
            double best_val = -1.0;
            for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
                const auto &sp = *slot_pools[pi];
                const int n_mem = int(sp.member_layers.size());
                const int lim = std::min(4096, n_mem * total);
                if (pool_new_s[pi] >= lim || pool_sb[pi] > rem) continue;
                const double mult = kFixedIopsFrac * (double(sb_min) / double(pool_sb[pi])) + (1.0 - kFixedIopsFrac);
                for (int li : sp.member_layers) {
                    const int r = layer_r[li];
                    if (r >= total) continue;
                    const int win = std::min(4, total - r);
                    double w = 0.0;
                    for (int k = 0; k < win; ++k) w += pf_norm[li][r + k];
                    const double val = (w / double(win)) * mult;
                    if (val > best_val) {
                        best_val = val;
                        best_pi = int(pi);
                        best_li = li;
                    }
                }
            }
            if (best_pi < 0) break;
            ++pool_new_s[best_pi];
            ++layer_r[best_li];
            rem -= pool_sb[best_pi];
            ++added_slots;
        }
    }
    int total_pool_slots = 0;
    for (int ns : pool_new_s) total_pool_slots += ns;
    const int eff_cap = total_dyn_layers ? std::max(cap, total_pool_slots / int(total_dyn_layers)) : cap;
    const int rem_extra_slots = added_slots;

    bool any_grow = false;
    for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
        if (pool_new_s[pi] > slot_pools[pi]->slots_count) { any_grow = true; break; }
    }
    if (!any_grow) return l0_changed;

    // A failed partial resize invalidates tensor bindings. Only a fully rebound pool may serve another round.
    pool_resize_failed = true;

    struct PoolResizeJob {
        SlotPool *sp;
        int part;
        const Tensor *w;
        int new_s;
        int old_s;
        bool done;
    };
    std::vector<PoolResizeJob> jobs;
    jobs.reserve(slot_pools.size() * 3);
    for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
        auto &sp = *slot_pools[pi];
        const int old_s = sp.slots_count;
        const int new_s = pool_new_s[pi];
        if (new_s <= old_s) continue;
        const auto &l0 = *layers[sp.member_layers.front()];
        jobs.push_back({&sp, 0, l0.gate.weight, new_s, old_s, false});
        jobs.push_back({&sp, 1, l0.up.weight,   new_s, old_s, false});
        jobs.push_back({&sp, 2, l0.down.weight, new_s, old_s, false});
    }

    // Process 2 pool matrices per wave (<= 550 MiB transient overlap -> zero swap pressure on 16 GiB Macs),
    // while using all 12 CPU threads to fault/copy pages across the pair and release old buffers in parallel.
    for (size_t base = 0; base < jobs.size(); base += 2) {
        const size_t batch = std::min<size_t>(2, jobs.size() - base);
        Arena next_arenas[2];
        Buffer direct_bufs[2];
        Tensor *next_tensors[2]{};
        size_t copy_bytes[2]{};
        const void *src_ptrs[2]{};

        struct AllocPairCtx {
            MetalExperts *self;
            PoolResizeJob *slice;
            Arena *arenas;
            Buffer *bufs;
            Tensor **tensors;
            size_t *bytes;
            const void **srcs;
        } actx{this, jobs.data() + base, next_arenas, direct_bufs, next_tensors, copy_bytes, src_ptrs};

        pool.run(batch, [](void *opaque, size_t idx) {
            auto &ac = *static_cast<AllocPairCtx *>(opaque);
            auto &jb = ac.slice[idx];

            SlotPool &sp = *jb.sp;
            PoolMapping &mapping = jb.part == 0 ? sp.gate_mapping : jb.part == 1 ? sp.up_mapping : sp.down_mapping;
            Tensor *current = jb.part == 0 ? sp.gate_res : jb.part == 1 ? sp.up_res : sp.down_res;
            prepare_pool_remap(&mapping, current, jb.w, jb.new_s);
            if (mapping.data) {
                Arena &ar = jb.part == 0 ? sp.gate_arena : jb.part == 1 ? sp.up_arena : sp.down_arena;
                Buffer &buf = jb.part == 0 ? sp.gate_buf : jb.part == 1 ? sp.up_buf : sp.down_buf;
                Tensor *&res = jb.part == 0 ? sp.gate_res : jb.part == 1 ? sp.up_res : sp.down_res;
                ac.self->resize_pool_matrix(ar, buf, res, jb.w, jb.new_s, jb.old_s, &mapping);
                jb.done = true;
                return;
            }
            Tensor *res = (jb.part == 0) ? sp.gate_res : (jb.part == 1) ? sp.up_res : sp.down_res;
            ac.bytes[idx] = size_t(jb.old_s) * jb.w->nb[2];
            ac.srcs[idx] = res->data;
            ac.arenas[idx] = arena(4 * ggml_tensor_overhead());
            ac.tensors[idx] = expert_planes::mark(ggml_new_tensor_3d(ac.arenas[idx].get(), jb.w->type, jb.w->ne[0], jb.w->ne[1], jb.new_s), ac.self->plane_layout);
            ac.bufs[idx].reset(ggml_backend_alloc_ctx_tensors(ac.arenas[idx].get(), ac.self->saved_gpu));
            if (ac.bufs[idx])
                ggml_backend_buffer_set_usage(ac.bufs[idx].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }, &actx);

        constexpr size_t slices_per_mat = 6;
        struct CopyPairCtx {
            size_t batch;
            Buffer *bufs;
            Tensor **tensors;
            const void **srcs;
            size_t *bytes;
        } cpctx{batch, direct_bufs, next_tensors, src_ptrs, copy_bytes};

        pool.run(batch * slices_per_mat, [](void *opaque, size_t task) {
            const auto &cc = *static_cast<const CopyPairCtx *>(opaque);
            const size_t m = task / slices_per_mat;
            const size_t s = task % slices_per_mat;
            if (!cc.bufs[m] || !cc.bytes[m]) return;
            constexpr size_t page_sz = 16384;
            size_t b = (cc.bytes[m] * s / slices_per_mat) & ~(page_sz - 1);
            size_t e = (s + 1 == slices_per_mat) ? cc.bytes[m]
                                                 : ((cc.bytes[m] * (s + 1) / slices_per_mat) & ~(page_sz - 1));
            if (s == 0) b = 0;
            if (e > b)
                std::memcpy(static_cast<char *>(cc.tensors[m]->data) + b,
                            static_cast<const char *>(cc.srcs[m]) + b, e - b);
        }, &cpctx);

        pool.run(batch, [](void *opaque, size_t idx) {
            auto &ac = *static_cast<AllocPairCtx *>(opaque);
            if (!ac.bufs[idx]) return;
            auto &jb = ac.slice[idx];
            SlotPool &sp = *jb.sp;
            Arena &ar   = (jb.part == 0) ? sp.gate_arena : (jb.part == 1) ? sp.up_arena : sp.down_arena;
            Buffer &buf = (jb.part == 0) ? sp.gate_buf   : (jb.part == 1) ? sp.up_buf   : sp.down_buf;
            Tensor *&res = (jb.part == 0) ? sp.gate_res  : (jb.part == 1) ? sp.up_res   : sp.down_res;
            buf = std::move(ac.bufs[idx]);
            ar = std::move(ac.arenas[idx]);
            res = ac.tensors[idx];
            jb.done = true;
        }, &actx);
    }

    // Serial mmap fallback for any matrix that could not coexist during parallel batch allocation.
    for (auto &jb : jobs) {
        if (jb.done) continue;
        SlotPool &sp = *jb.sp;
        if (jb.part == 0)
            resize_pool_matrix(sp.gate_arena, sp.gate_buf, sp.gate_res, jb.w, jb.new_s, jb.old_s, &sp.gate_mapping);
        else if (jb.part == 1)
            resize_pool_matrix(sp.up_arena,   sp.up_buf,   sp.up_res,   jb.w, jb.new_s, jb.old_s, &sp.up_mapping);
        else
            resize_pool_matrix(sp.down_arena, sp.down_buf, sp.down_res, jb.w, jb.new_s, jb.old_s, &sp.down_mapping);
        jb.done = true;
    }

    for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
        auto &sp = *slot_pools[pi];
        const int n_mem = int(sp.member_layers.size());
        const int old_s = sp.slots_count;
        const int new_s = pool_new_s[pi];
        if (new_s <= old_s) continue;

        sp.slots_count = new_s;
        sp.max_slots = std::max(sp.max_slots, new_s);
        sp.owners.resize(new_s, {-1, -1});

        const int per_layer_quota = new_s / n_mem;
        for (int li : sp.member_layers) {
            auto &ml = *layers[li];
            ml.slots_count = per_layer_quota;
            ml.gate.resident = sp.gate_res;
            ml.up.resident   = sp.up_res;
            ml.down.resident = sp.down_res;
            ml.scratch_victims.reserve(size_t(new_s) + 64);
        }
    }

    for (auto &l : layers)
        if (l->dynamic_cache)
            l->sync_gpu_lookup();

    pool_resize_failed = false;
    ggml_log_callback logger;
    void *user;
    ggml_log_get(&logger, &user);
    if (logger) {
        char line[128];
        std::snprintf(line, sizeof(line), "Metal decode slots=%d (prefill=%d, l0=%d, extra=%d)\n",
                      eff_cap, base_cap, layers.empty() ? 0 : layers[0]->slots_count, rem_extra_slots);
        logger(GGML_LOG_LEVEL_INFO, line, user);
    }
    cap = eff_cap;
    return true;
}

bool MetalExperts::shrink_for_prefill() {
    edf_pause_and_drain();
    release_psi_metal();

    if (pool_resize_failed) throw std::runtime_error("Metal expert pool resize failed; recreate the session");
    const bool has_extra_pool = std::any_of(slot_pools.begin(), slot_pools.end(), [&](const auto &sp) {
        return sp->slots_count > int(sp->member_layers.size()) * base_cap;
    });
    if (manual_slots || base_cap <= 0 || (!has_extra_pool && cap <= base_cap && !l0_reclaimed) || slot_pools.empty())
        return false;
    pool_resize_failed = true;
    bool resized = pause_for_prefill(total) > base_cap;
    if (l0_reclaimed && !layers.empty()) {
        auto &l0 = *layers[0];
        l0.finish_prefetch_gpu_map();
        ggml_backend_synchronize(saved_gpu);
        l0_decode_pool.reset();
        l0.pool_ref = nullptr;
        l0.arena_ctx = arena(8 * ggml_tensor_overhead());
        l0.gate.resident = expert_planes::mark(ggml_new_tensor_3d(l0.arena_ctx.get(), l0.gate.weight->type,
                                                                  l0.gate.weight->ne[0], l0.gate.weight->ne[1], total), plane_layout);
        l0.up.resident   = expert_planes::mark(ggml_new_tensor_3d(l0.arena_ctx.get(), l0.up.weight->type,
                                                                  l0.up.weight->ne[0], l0.up.weight->ne[1], total), plane_layout);
        l0.down.resident = expert_planes::mark(ggml_new_tensor_3d(l0.arena_ctx.get(), l0.down.weight->type,
                                                                  l0.down.weight->ne[0], l0.down.weight->ne[1], total), plane_layout);
        l0.resident_buf.reset(ggml_backend_alloc_ctx_tensors(l0.arena_ctx.get(), saved_gpu));
        if (!l0.resident_buf) throw std::runtime_error("Cannot restore Metal L0 pinned experts for prefill");
        ggml_backend_buffer_set_usage(l0.resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        struct L0RestoreCtx {
            ShardFiles &files;
            Layer &layer;
        } rctx{shard_files, l0};
        pool.run(size_t(total), [](void *opaque, size_t e) {
            auto &rc = *static_cast<L0RestoreCtx *>(opaque);
            if (rc.layer.v2_shard >= 0) {
                rc.layer.load_expert_v2(rc.files, int(e), int(e));
            } else {
                rc.layer.gate.load_slot(rc.files, int(e), int(e));
                rc.layer.up.load_slot(rc.files, int(e), int(e));
                rc.layer.down.load_slot(rc.files, int(e), int(e));
            }
        }, &rctx);
        l0.dynamic_cache = false;
        l0.slots_count = total;
        l0.owned_slots = total;
        l0.slots.resize(size_t(total));
        std::iota(l0.slots.begin(), l0.slots.end(), 0);
        l0.lookup.resize(size_t(total));
        std::iota(l0.lookup.begin(), l0.lookup.end(), 0);
        l0.sync_gpu_lookup();
        l0_reclaimed = false;
        resized = true;
    }
    pool_resize_failed = false;
    return resized;
}

int MetalExperts::pause_for_prefill(int trim_slots) {
    edf_pause_and_drain();
    for(auto&sp:slot_pools){sp->recycling.reset(); sp->slot_prob.fill(0); sp->slot_prob_epoch.fill(0);}
    const int floor = manual_slots ? 32 : base_cap;
    int max_pool_cap = cap;
    for (const auto &sp : slot_pools) {
        const int n_mem = int(sp->member_layers.size());
        max_pool_cap = std::max(max_pool_cap, (sp->slots_count + n_mem - 1) / n_mem);
    }
    if (max_pool_cap <= floor || trim_slots <= 0) return 0;
    const int next_cap = std::max(floor, max_pool_cap - trim_slots);
    if (next_cap >= max_pool_cap) return 0;
    const int saved = std::max(cap, max_pool_cap);
    if (!slot_pools.empty()) {
        ggml_backend_synchronize(saved_gpu);
        const int delta_per_layer = std::max(0, cap - next_cap);
        for (auto &sp_ptr : slot_pools) {
            auto &sp = *sp_ptr;
            for (int li : sp.member_layers)
                layers[li]->finish_prefetch_gpu_map();
            const int min_pool = int(sp.member_layers.size()) * floor;
            const int new_slots = (next_cap <= floor)
                                      ? min_pool
                                      : std::max(min_pool, sp.slots_count - int(sp.member_layers.size()) * delta_per_layer);
            if (new_slots >= sp.slots_count) continue;
            // Preserve each layer's share before keeping additional hot
            // experts. Cutting the physical tail can discard most of one
            // layer after cross-layer borrowing and inflate its cold bank.
            std::vector<int> ranked;
            for (int s = 0; s < sp.slots_count; ++s)
                if (sp.owners[s].layer >= 0) ranked.push_back(s);
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                const auto oa = sp.owners[a], ob = sp.owners[b];
                const auto &la = *layers[oa.layer], &lb = *layers[ob.layer];
                if (la.frequency[oa.expert] != lb.frequency[ob.expert])
                    return la.frequency[oa.expert] > lb.frequency[ob.expert];
                if (la.last_use[oa.expert] != lb.last_use[ob.expert])
                    return la.last_use[oa.expert] > lb.last_use[ob.expert];
                return a < b;
            });
            std::vector<uint8_t> keep(sp.slots_count, 0);
            std::vector<int> per_layer(layers.size(), 0);
            int kept = 0;
            const int share = new_slots / int(sp.member_layers.size());
            for (int s : ranked) {
                const int li = sp.owners[s].layer;
                if (per_layer[li] >= share) continue;
                keep[s] = 1; ++per_layer[li]; ++kept;
            }
            for (int s : ranked) {
                if (kept >= new_slots) break;
                if (!keep[s]) { keep[s] = 1; ++kept; }
            }
            for (int s = 0; s < sp.slots_count; ++s) {
                const auto ow = sp.owners[s];
                if (ow.layer < 0 || keep[s]) continue;
                auto &l = *layers[ow.layer];
                l.lookup[ow.expert] = -1;
                --l.owned_slots;
                sp.owners[s] = {-1, -1};
            }
            int hole = 0;
            for (int s = new_slots; s < sp.slots_count; ++s) {
                if (!keep[s]) continue;
                while (hole < new_slots && sp.owners[hole].layer >= 0) ++hole;
                if (hole == new_slots) throw std::runtime_error("Invalid expert pool compaction");
                const auto ow = sp.owners[s];
                for (auto *matrix : {sp.gate_res, sp.up_res, sp.down_res}) {
                    auto *data = static_cast<char *>(matrix->data);
                    std::memcpy(data + size_t(hole) * matrix->nb[2],
                                data + size_t(s) * matrix->nb[2], matrix->nb[2]);
                }
                sp.owners[hole] = ow;
                sp.owners[s] = {-1, -1};
                layers[ow.layer]->lookup[ow.expert] = hole;
            }
            for (int s = new_slots; s < sp.slots_count; ++s) {
                const SlotOwner ow = sp.owners[s];
                if (ow.layer >= 0) {
                    auto &ol = *layers[ow.layer];
                    ol.lookup[ow.expert] = -1;
                    --ol.owned_slots;
                }
            }
            const auto &l0 = *layers[sp.member_layers[0]];
            resize_pool_matrix(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight, new_slots, new_slots, &sp.gate_mapping);
            resize_pool_matrix(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight, new_slots, new_slots, &sp.up_mapping);
            resize_pool_matrix(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight, new_slots, new_slots, &sp.down_mapping);
            sp.slots_count = new_slots;
            sp.owners.resize(new_slots);
            for (int li : sp.member_layers) {
                auto &ml = *layers[li];
                ml.slots_count = new_slots / int(sp.member_layers.size());
                ml.gate.resident = sp.gate_res;
                ml.up.resident = sp.up_res;
                ml.down.resident = sp.down_res;
                ml.sync_gpu_lookup();
            }
        }
        cap = next_cap;
        return saved;
    }
    for (auto &l : layers) {
        l->finish_prefetch_gpu_map();
        if (!l->dynamic_cache) continue;
        for (int s = next_cap; s < l->slots_count; ++s) {
            int old = l->slots[s];
            if (old >= 0) l->lookup[old] = -1;
        }
        const size_t gb = size_t(next_cap) * l->gate.weight->nb[2];
        const size_t ub = size_t(next_cap) * l->up.weight->nb[2];
        const size_t db = size_t(next_cap) * l->down.weight->nb[2];
        std::vector<char> sg(gb), su(ub), sd(db);
        std::memcpy(sg.data(), l->gate.resident->data, gb);
        std::memcpy(su.data(), l->up.resident->data, ub);
        std::memcpy(sd.data(), l->down.resident->data, db);
        l->resident_buf.reset();
        l->slots_count = next_cap;
        l->slots.resize(next_cap);
        l->arena_ctx = arena(8 * ggml_tensor_overhead());
        l->gate.resident = expert_planes::mark(ggml_new_tensor_3d(l->arena_ctx.get(), l->gate.weight->type,
                                              l->gate.weight->ne[0], l->gate.weight->ne[1], next_cap), plane_layout);
        l->up.resident = expert_planes::mark(ggml_new_tensor_3d(l->arena_ctx.get(), l->up.weight->type,
                                            l->up.weight->ne[0], l->up.weight->ne[1], next_cap), plane_layout);
        l->down.resident = expert_planes::mark(ggml_new_tensor_3d(l->arena_ctx.get(), l->down.weight->type,
                                              l->down.weight->ne[0], l->down.weight->ne[1], next_cap), plane_layout);
        l->resident_buf.reset(ggml_backend_alloc_ctx_tensors(l->arena_ctx.get(), saved_gpu));
        if (!l->resident_buf)
            throw std::runtime_error("Cannot reallocate trimmed Metal expert slots");
        ggml_backend_buffer_set_usage(l->resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::memcpy(l->gate.resident->data, sg.data(), gb);
        std::memcpy(l->up.resident->data, su.data(), ub);
        std::memcpy(l->down.resident->data, sd.data(), db);
        l->sync_gpu_lookup();
    }
    cap = next_cap;
    return saved;
}

void MetalExperts::resume_after_prefill(int saved_slots, ggml_backend_t gpu) {
    for(auto&sp:slot_pools)sp->recycling.reset();
    if (saved_slots <= cap) return;
    if (!slot_pools.empty()) {
        size_t free_ws = 0, total_ws = 0, cur_bytes = 0, max_bytes = 0;
        for (auto &sp_ptr : slot_pools) {
            auto &sp = *sp_ptr;
            for (int li : sp.member_layers)
                layers[li]->finish_prefetch_gpu_map();
            const auto &l0 = *layers[sp.member_layers[0]];
            const size_t sb = l0.gate.weight->nb[2] + l0.up.weight->nb[2] + l0.down.weight->nb[2];
            cur_bytes += size_t(sp.slots_count) * sb;
            max_bytes += size_t(sp.max_slots) * sb;
        }
        ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_ws, &total_ws);
        const size_t avail_for_l1 = free_ws + cur_bytes;
        if (!max_bytes || avail_for_l1 <= (size_t(384) << 20)) return;
        const size_t budget = avail_for_l1 - (size_t(384) << 20);
        const double scale = std::min(1.0, double(budget) / double(max_bytes));
        size_t total_restored_slots = 0, total_dyn_layers = 0;
        for (auto &sp_ptr : slot_pools) {
            auto &sp = *sp_ptr;
            const int keep = sp.slots_count;
            const int target_s = std::clamp(int(std::floor(sp.max_slots * scale)), keep, sp.max_slots);
            total_restored_slots += size_t(target_s);
            total_dyn_layers += sp.member_layers.size();
            if (target_s <= keep) continue;
            const auto &l0 = *layers[sp.member_layers[0]];
            resize_pool_matrix(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight, target_s, keep, &sp.gate_mapping);
            resize_pool_matrix(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight, target_s, keep, &sp.up_mapping);
            resize_pool_matrix(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight, target_s, keep, &sp.down_mapping);
            sp.slots_count = target_s;
            sp.owners.resize(target_s, {-1, -1});
            const int avg_l = std::max(32, target_s / int(sp.member_layers.size()));
            for (int li : sp.member_layers) {
                auto &ml = *layers[li];
                ml.slots_count = avg_l;
                ml.gate.resident = sp.gate_res;
                ml.up.resident = sp.up_res;
                ml.down.resident = sp.down_res;
                ml.sync_gpu_lookup();
            }
        }
        if (total_dyn_layers)
            cap = std::max(cap, int(total_restored_slots / total_dyn_layers));
        return;
    }
    size_t free_ws = 0, total_ws = 0, unpinned_per_slot = 0;
    for (auto &l : layers) {
        l->finish_prefetch_gpu_map();
        if (!l->dynamic_cache) continue;
        unpinned_per_slot += l->gate.weight->nb[2] + l->up.weight->nb[2] + l->down.weight->nb[2];
    }
    ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_ws, &total_ws);
    int target_cap = saved_slots;
    const size_t avail_for_l1 = free_ws + size_t(cap) * unpinned_per_slot;
    if (unpinned_per_slot && avail_for_l1 > (size_t(384) << 20)) {
        int max_fit = int((avail_for_l1 - (size_t(384) << 20)) / unpinned_per_slot);
        target_cap = std::clamp(std::min(saved_slots, max_fit), 32, total);
    }
    if (target_cap <= cap) return;

    std::vector<char> sg, su, sd;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto &l = *layers[i];
        if (!l.dynamic_cache) continue;
        const int keep = std::min(target_cap, l.slots_count);
        const size_t gs = l.gate.weight->nb[2], us = l.up.weight->nb[2], ds = l.down.weight->nb[2];
        sg.resize(size_t(keep) * gs);
        su.resize(size_t(keep) * us);
        sd.resize(size_t(keep) * ds);
        std::memcpy(sg.data(), l.gate.resident->data, sg.size());
        std::memcpy(su.data(), l.up.resident->data, su.size());
        std::memcpy(sd.data(), l.down.resident->data, sd.size());

        auto prev_slots = l.slots;
        l.resident_buf.reset();

        l.slots_count = target_cap;
        l.slots.assign(target_cap, -1);
        l.lookup.assign(total, -1);
        for (int s = 0; s < keep; ++s) {
            int e = prev_slots[s];
            l.slots[s] = e;
            if (e >= 0) l.lookup[e] = s;
        }

        l.arena_ctx = arena(8 * ggml_tensor_overhead());
        l.gate.resident = expert_planes::mark(ggml_new_tensor_3d(l.arena_ctx.get(), l.gate.weight->type,
                                             l.gate.weight->ne[0], l.gate.weight->ne[1], target_cap), plane_layout);
        l.up.resident = expert_planes::mark(ggml_new_tensor_3d(l.arena_ctx.get(), l.up.weight->type,
                                           l.up.weight->ne[0], l.up.weight->ne[1], target_cap), plane_layout);
        l.down.resident = expert_planes::mark(ggml_new_tensor_3d(l.arena_ctx.get(), l.down.weight->type,
                                             l.down.weight->ne[0], l.down.weight->ne[1], target_cap), plane_layout);
        l.resident_buf.reset(ggml_backend_alloc_ctx_tensors(l.arena_ctx.get(), gpu));
        if (!l.resident_buf)
            throw std::runtime_error("Cannot restore Metal expert slots after prefill");
        ggml_backend_buffer_set_usage(l.resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::memcpy(l.gate.resident->data, sg.data(), sg.size());
        std::memcpy(l.up.resident->data, su.data(), su.size());
        std::memcpy(l.down.resident->data, sd.data(), sd.size());

        int fill_e = 0;
        for (int s = keep; s < target_cap; ++s) {
            while (fill_e < total && l.lookup[fill_e] >= 0)
                ++fill_e;
            if (fill_e < total) {
                l.slots[s] = fill_e;
                l.lookup[fill_e] = s;
                l.gate.load_slot(shard_files, fill_e, s);
                l.up.load_slot(shard_files, fill_e, s);
                l.down.load_slot(shard_files, fill_e, s);
                ++fill_e;
            }
        }
        l.sync_gpu_lookup();
    }
    cap = target_cap;
}

} // namespace qwenedge::native::metal
