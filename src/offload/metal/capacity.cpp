#include "experts.hpp"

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
        mapping->adopt(res->data, ggml_nbytes(res), size_t(1024) * w->nb[2]);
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

bool MetalExperts::expand_for_decode(size_t extra_state_bytes) {
    for(auto&sp:slot_pools)sp->recycling.reset();

    if (manual_slots || slot_pools.empty() || !saved_gpu || cap <= 0 || cap >= total)
        return false;
    for (auto &l : layers)
        l->finish_prefetch_gpu_map();

    size_t cur_pool_bytes = 0;
    size_t per_slot_all_pools = 0;
    size_t max_cap = size_t(total);
    for (const auto &sp_ptr : slot_pools) {
        const auto &sp = *sp_ptr;
        if (sp.gate_buf) cur_pool_bytes += ggml_backend_buffer_get_size(sp.gate_buf.get());
        if (sp.up_buf)   cur_pool_bytes += ggml_backend_buffer_get_size(sp.up_buf.get());
        if (sp.down_buf) cur_pool_bytes += ggml_backend_buffer_get_size(sp.down_buf.get());
        const auto &l0 = *layers[sp.member_layers.front()];
        const size_t sb = l0.gate.weight->nb[2] + l0.up.weight->nb[2] + l0.down.weight->nb[2];
        per_slot_all_pools += sp.member_layers.size() * sb;
        max_cap = std::min(max_cap, size_t{1024} / sp.member_layers.size());
    }
    if (!per_slot_all_pools) return false;

    ggml_backend_synchronize(saved_gpu);
    const size_t page = getpagesize();
    size_t free_now = 0, device_total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(saved_gpu), &free_now, &device_total);
    const size_t committed_total = saved_budget.committed(free_now);
    const size_t committed_non_pool = committed_total > cur_pool_bytes ? (committed_total - cur_pool_bytes) : 0;
    const size_t limit_rem = saved_budget.limit > committed_non_pool ? (saved_budget.limit - committed_non_pool) : 0;

    size_t avail = limit_rem;
    if (!saved_budget.user_specified) {
        // XNU reaps freed Prefill/staging IOGPU pages asynchronously, so querying vm.free_count
        // immediately after end_prefill() transiently under-counts the ~1.25 GiB just released.
        // Keep extra host daemon headroom on <=18 GiB unified-memory machines to avoid swap growth.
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

    // Reserve decode plans + future KV growth + 128 MiB allocator alignment cushion
    const size_t reserve_decode = add_bytes(add_bytes(decode_graph_bytes, extra_state_bytes), size_t{128} << 20);
    if (avail <= reserve_decode) return false;
    const size_t pool_budget = avail - reserve_decode;

    const int target_cap = int(std::min(max_cap, pool_budget / per_slot_all_pools));
    // Hysteresis: only reallocate when gaining at least +6 slots/layer.
    if (target_cap < cap + 6) return false;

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
    for (auto &sp_ptr : slot_pools) {
        auto &sp = *sp_ptr;
        const int n_mem = int(sp.member_layers.size());
        const int old_s = sp.slots_count;
        const int new_s = std::min(1024, n_mem * target_cap);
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

    for (auto &sp_ptr : slot_pools) {
        auto &sp = *sp_ptr;
        const int n_mem = int(sp.member_layers.size());
        const int old_s = sp.slots_count;
        const int new_s = std::min(1024, n_mem * target_cap); // 1024 is shader/pool slot index ceiling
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
        char line[96];
        std::snprintf(line, sizeof(line), "Metal decode slots=%d (prefill=%d)\n", target_cap, base_cap);
        logger(GGML_LOG_LEVEL_INFO, line, user);
    }
    cap = target_cap;
    return true;
}

bool MetalExperts::shrink_for_prefill() {

    if (pool_resize_failed) throw std::runtime_error("Metal expert pool resize failed; recreate the session");
    if (manual_slots || base_cap <= 0 || cap <= base_cap || slot_pools.empty()) return false;
    pool_resize_failed = true;
    const bool resized = pause_for_prefill(cap - base_cap) > base_cap;
    pool_resize_failed = false;
    return resized;
}

int MetalExperts::pause_for_prefill(int trim_slots) {
    for(auto&sp:slot_pools)sp->recycling.reset();
    const int floor = manual_slots ? 32 : base_cap;
    if (cap <= floor || trim_slots <= 0) return 0;
    const int next_cap = std::max(floor, cap - trim_slots);
    if (next_cap >= cap) return 0;
    const int saved = cap;
    if (!slot_pools.empty()) {
        ggml_backend_synchronize(saved_gpu);
        const int delta_per_layer = cap - next_cap;
        for (auto &sp_ptr : slot_pools) {
            auto &sp = *sp_ptr;
            for (int li : sp.member_layers)
                layers[li]->finish_prefetch_gpu_map();
            const int min_pool = int(sp.member_layers.size()) * floor;
            const int new_slots = std::max(min_pool, sp.slots_count - int(sp.member_layers.size()) * delta_per_layer);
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
