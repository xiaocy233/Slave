#include "metal/experts.hpp"
#include "backend/metal/replay.h"

namespace qwenedge::native::metal {

size_t MetalExperts::storage_bytes_for(int rows, int hidden, int top) {
    const size_t slot_floats = size_t(rows) * (2 * size_t(hidden) + 3 * size_t(top)) + 16;
    const size_t slot_bytes = (slot_floats * sizeof(float) + 255) & ~size_t(255);
    const size_t num_slots = (slot_bytes * 4 > (size_t(32) << 20)) ? 2 : 4;
    return slot_bytes * num_slots;
}

ExpertWorkspace MetalExperts::measure_layout(const std::vector<ExpertMatrices> &weights, const MetalSlotLayout &layout,
                               bool movable, bool staging, const MeasureExpertGraphs &measure) {
    auto buft = ggml_backend_get_default_buffer_type(saved_gpu);
    Buffer marker(ggml_backend_buft_alloc_buffer(buft, 0));
    if (!marker) throw std::bad_alloc();
    ggml_backend_buffer_set_usage(marker.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto descriptors = arena(weights.size() * 6 * ggml_tensor_overhead());
    // The scheduler inspects placement and strides only. Never execute these tensors.
    auto descriptor = [&](Tensor *weight, int count) -> Tensor * {
        if (!count) return nullptr;
        auto *t = expert_planes::mark(ggml_new_tensor_3d(descriptors.get(), weight->type, weight->ne[0], weight->ne[1], count), plane_layout);
        t->buffer = marker.get();
        t->data = weight->data;
        return t;
    };
    auto pooled = layout.slots;
    for (const auto &group : layout.pools) {
        int size = 0;
        for (int i : group) size += layout.slots[i];
        for (int i : group) pooled[i] = size;
    }
    dual_chunk_active = staging;
    for (size_t i = 0; i < weights.size(); ++i) {
        auto &l = *layers.emplace_back(std::make_unique<Layer>());
        l.index = int(i);
        l.slots_count = layout.slots[i];
        l.dynamic_cache = !movable && l.slots_count > 0 && l.slots_count < total;
        l.supports_zero_spill = weights[i][0]->type == weights[i][1]->type &&
            zero_spill_type(weights[i][0]->type) && zero_spill_type(weights[i][2]->type) &&
            hidden % 256 == 0 && inner % 256 == 0;
        l.job = {&l, storage.get(), l.index, INT_MAX};
        l.gate.resident = descriptor(weights[i][0], pooled[i]);
        l.up.resident = descriptor(weights[i][1], pooled[i]);
        l.down.resident = descriptor(weights[i][2], pooled[i]);
        if (staging && l.slots_count < total) {
            const int cold = BankLayout(buft, weights[i], total - l.slots_count).slots;
            l.dyn_ord = l.index;
            l.staging_gate = descriptor(weights[i][0], cold);
            l.staging_up = descriptor(weights[i][1], cold);
            l.staging_down = descriptor(weights[i][2], cold);
        }
    }
    auto graphs = measure(*this);
    layers.clear();
    dual_chunk_active = false;
    return graphs;
}

MetalExperts::MetalExperts(const Weights &m, ggml_backend_t gpu, int slots, int threads, int max_rows,
             bool movable, int prefetch, int cpu_max, bool staging, const MeasureExpertGraphs &measure,
             const ExpertBudget &budget, bool build_miss_grid)
    : hidden(m.dimensions.hidden),
      inner(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[1])),
      top(m.dimensions.used), total(m.dimensions.experts), cap(slots),
      pin_layers(!movable && slots != 0 ? 0 : -1), prefetch_budget(prefetch), cpu_cap(cpu_max),
      cpu_threads(std::max(1, threads)), saved_gpu(gpu),
      pool(std::max(12, threads), threads >= 4 ? 65536 : 16384) {
    const int n_layers = m.dimensions.target_blocks();
    manual_slots = slots >= 0;
    host_miss_grid = build_miss_grid;
    saved_budget = budget;
    if (cap < -1 || cap > total)
        throw std::invalid_argument("Invalid Metal resident expert configuration");

    const auto &names = *m.architecture.routed;
    std::vector<ExpertMatrices> weights;
    for (int i = 0; i < n_layers; ++i)
        weights.push_back({m.get(m.layer_name(i, names.gate)), m.get(m.layer_name(i, names.up)),
                           m.get(m.layer_name(i, names.down))});
    // Use one consistent layout for all pool and staging tensors. Unsupported
    // formats, shapes or devices retain the native expert path.
    plane_layout = top == 8 && hidden % 256 == 0 && inner % 256 == 0 &&
        sm_device_has_mpp_k4() && std::all_of(weights.begin(), weights.end(), [](const auto &w) {
            return w[0]->type == w[1]->type && expert_planes::supported(w[0]) &&
                   expert_planes::supported(w[1]) && expert_planes::supported(w[2]);
        });
    auto buft = ggml_backend_get_default_buffer_type(gpu);
    const size_t page = getpagesize();
    if (cap < 0) {
        for (const auto &w : weights) {
            x_stride = std::max(x_stride, ggml_row_size(ggml_get_type_traits_cpu(w[0]->type)->vec_dot_type, hidden));
            mid_stride = std::max(mid_stride, ggml_row_size(ggml_get_type_traits_cpu(w[2]->type)->vec_dot_type, inner));
        }
        reserve_rows(max_rows);
        auto select = [&](int n, int pin, bool stage) {
            return slot_layout(weights, n, pin, movable, stage, buft, page);
        };
        const size_t committed = sm_backend_allocated_bytes(gpu);
        const size_t remaining = budget.limit - std::min(budget.limit, committed);
        const size_t available = budget.user_specified ? remaining : std::min(remaining, metal_available(gpu, page));
        startup_proven_limit = budget.user_specified ? budget.limit : std::min(budget.limit, add_bytes(committed, available));
        if (!movable && n_layers > 1) pin_layers = 1;
        auto cost = [&](int n) { return select(n, pin_layers, staging).bytes; };
        cap = largest_expert_capacity(total, available, {}, cost);
        // Start with the weight-only ceiling. Re-measure the graph at the chosen
        // geometry before committing memory (pooled matrix shapes affect GGML scratch).
        for (;;) {
            if (cap <= 0 && pin_layers == 1) {
                pin_layers = 0;
                cap = largest_expert_capacity(total - 1, available, {}, cost);
                continue;
            }
            if (cap < 0) {
                if (!staging) throw std::runtime_error("Insufficient memory for the Metal inference workspace");
                cap = 0;
                staging = false;
            }
            auto candidate = select(cap, pin_layers, staging);
            auto graphs = measure_layout(weights, candidate, movable, staging, measure);
            if (expert_allocation_fits(available, graphs, candidate.bytes)) {
                if (graphs.prefill) prefill_graph_bytes = graphs.prefill;
                if (graphs.decode) decode_graph_bytes = graphs.decode;
                staging_limit = candidate.bytes.staging;
                log_expert_budget("Metal", cap, available, candidate.bytes, graphs);
                break;
            }
            // Only state and context growth are invariant across layouts. A different
            // cold bank or pool shape can change the graph allocator's workspace.
            graphs.short_prefill = graphs.prefill = graphs.decode = 0;
            cap = largest_expert_capacity(cap - 1, available, graphs, cost);
        }
    }
    base_cap = cap;
    if (cap == 0 || cap == total) pin_layers = -1;
    const auto layout = slot_layout(weights, cap, pin_layers, movable, staging, buft, page);
    const bool use_pools = !layout.pools.empty();
    const auto &init_slots = layout.slots;
    ggml_log_callback logger;
    void *user;
    ggml_log_get(&logger, &user);
    if (logger) {
        char line[192];
        std::snprintf(line, sizeof(line), "Metal resident routed experts: %d/%d slots per layer "
                      "(%s, pin=%d, prefetch=%d, cpu_cap=%d)\n", cap, total,
                      use_pools ? "dynamic pooled LFU+prefetch" : (movable ? "mutable" : "GGUF mapped"),
                      std::max(0, pin_layers), prefetch, cpu_cap);
        logger(GGML_LOG_LEVEL_INFO, line, user);
    }

    if (plane_layout) {
        std::vector<std::string> prepared;
        for (const auto &layer : weights) for (const auto *weight : layer) {
            const auto source = m.tensor_source(*weight).path;
            if (std::find(prepared.begin(), prepared.end(), source) != prepared.end()) continue;
            expert_planes::prepare_cache(source);
            prepared.push_back(source);
        }
    }

    for (int i = 0; i < n_layers; ++i) {
        auto &l = *layers.emplace_back(std::make_unique<Layer>());
        l.index = i;
        l.slots_count = init_slots[i];
        l.owned_slots = l.slots_count;
        l.dynamic_cache = (pin_layers >= 0 && l.slots_count > 0 && l.slots_count < total);
        const bool pooled_layer = use_pools && l.dynamic_cache;
        if (!pooled_layer)
            l.arena_ctx = arena(8 * ggml_tensor_overhead());

        ggml_context *bind_ctx = pooled_layer ? nullptr : l.arena_ctx.get();
        l.gate.bind(m, shard_files, m.get(m.layer_name(i, names.gate)), bind_ctx, l.slots_count, plane_layout);
        l.up.bind(m, shard_files, m.get(m.layer_name(i, names.up)), bind_ctx, l.slots_count, plane_layout);
        l.down.bind(m, shard_files, m.get(m.layer_name(i, names.down)), bind_ctx, l.slots_count, plane_layout);

        auto *g = l.gate.weight, *u = l.up.weight, *d = l.down.weight;
        if (g->ne[0] != hidden || d->ne[1] != hidden || g->ne[1] != inner || d->ne[0] != inner ||
            !ggml_are_same_shape(g, u) || g->ne[2] != total || d->ne[2] != total ||
            l.gate.traits->vec_dot_type != l.up.traits->vec_dot_type)
            throw std::runtime_error("Incompatible routed expert dimensions or quantization");

        l.supports_zero_spill = g->type == u->type && zero_spill_type(g->type) && zero_spill_type(d->type) &&
                                hidden % 256 == 0 && inner % 256 == 0;
        if (!pooled_layer) {
            const bool static_prefix = l.slots_count > 0 && !movable && !plane_layout && (pin_layers < 0 || cap == total);
            if (static_prefix) {
                for (auto *w : {&l.gate, &l.up, &l.down})
                    w->map_prefix(gpu);
            } else if (l.slots_count > 0) {
                l.resident_buf.reset(ggml_backend_alloc_ctx_tensors(l.arena_ctx.get(), gpu));
                if (!l.resident_buf)
                    throw std::runtime_error("Cannot allocate resident Metal expert slots");
                ggml_backend_buffer_set_usage(l.resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                for (auto *w : {&l.gate, &l.up, &l.down}) {
                    if(w->plane_storage)for(int slot=0;slot<l.slots_count;++slot)w->load_slot(shard_files,slot,slot);
                    else ggml_backend_tensor_set(w->resident, w->weight->data, 0,
                                            size_t(l.slots_count) * w->weight->nb[2]);
                    discard_mapped_pages(*w->weight);
                }
            } else {
                for (auto *w : {&l.gate, &l.up, &l.down})
                    discard_mapped_pages(*w->weight);
            }

            l.slots.resize(l.slots_count);
            std::iota(l.slots.begin(), l.slots.end(), 0);
            l.lookup.assign(total, -1);
            std::iota(l.lookup.begin(), l.lookup.begin() + l.slots_count, 0);
        }

        if (l.dynamic_cache || (pin_layers == 1 && i == 0)) {
            l.prefill_hits.assign(total, 0);
            l.frequency.assign(total, 0);
            l.last_use.assign(total, 0);
            l.last_routed.assign(total, 0);
        }

        gate_expert_bytes = std::max(gate_expert_bytes, g->nb[2]);
        up_expert_bytes = std::max(up_expert_bytes, u->nb[2]);
        down_expert_bytes = std::max(down_expert_bytes, d->nb[2]);
        x_stride = std::max(x_stride, ggml_row_size(l.gate.traits->vec_dot_type, hidden));
        mid_stride = std::max(mid_stride, ggml_row_size(l.down.traits->vec_dot_type, inner));
    }

    if (plane_layout && !layers.empty() && layers.size() <= 128) {
        std::vector<expert_planes::V2LayerSpec> specs;
        specs.reserve(layers.size());
        for (const auto &lp : layers) {
            expert_planes::V2LayerSpec sp;
            sp.gate_path = shard_files.path_of(lp->gate.shard);
            sp.up_path = shard_files.path_of(lp->up.shard);
            sp.down_path = shard_files.path_of(lp->down.shard);
            sp.gate_offset = lp->gate.file_offset;
            sp.up_offset = lp->up.file_offset;
            sp.down_offset = lp->down.file_offset;
            sp.gate_bytes = uint32_t(lp->gate.weight->nb[2]);
            sp.up_bytes = uint32_t(lp->up.weight->nb[2]);
            sp.down_bytes = uint32_t(lp->down.weight->nb[2]);
            sp.n_experts = uint32_t(total);
            specs.push_back(std::move(sp));
        }
        try {
            const std::string primary = m.tensor_source(*layers.front()->gate.weight).path;
            expert_planes::V2Header v2_hdr{};
            const auto v2_path = expert_planes::prepare_v2_cache(primary, specs, v2_hdr);
            const int v2_shard = shard_files.register_path(v2_path.string());
            if (v2_shard >= 0) {
                for (size_t i = 0; i < layers.size(); ++i) {
                    auto &l = *layers[i];
                    l.v2_shard = v2_shard;
                    l.v2_offset = v2_hdr.layers[i].file_offset;
                    l.v2_stride = v2_hdr.layers[i].expert_stride;
                    l.v2_gate_bytes = v2_hdr.layers[i].gate_bytes;
                    l.v2_up_bytes = v2_hdr.layers[i].up_bytes;
                    l.v2_down_bytes = v2_hdr.layers[i].down_bytes;
                }
            }
        } catch (const std::exception &) {
            // Fall back cleanly to v1 per-matrix plane files if v2 cache cannot be built (e.g. tight disk).
        }
    }

    if (use_pools) {
        for (const auto &members : layout.pools) {
            auto &sp = *slot_pools.emplace_back(std::make_unique<SlotPool>());
            sp.member_layers = members;
            for (int li : members) sp.slots_count += init_slots[li];
            const auto &l0 = *layers[members.front()];
            sp.max_slots = sp.slots_count;
            auto alloc_pool_mat = [&](Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w) {
                ar = arena(4 * ggml_tensor_overhead());
                res = expert_planes::mark(ggml_new_tensor_3d(ar.get(), w->type, w->ne[0], w->ne[1], sp.slots_count), plane_layout);
                buf.reset(ggml_backend_alloc_ctx_tensors(ar.get(), gpu));
                if (!buf)
                    throw std::runtime_error("Cannot allocate pooled Metal expert slots");
                ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            };
            alloc_pool_mat(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight);
            alloc_pool_mat(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight);
            alloc_pool_mat(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight);
            sp.owners.assign(sp.slots_count, {-1, -1});

            int cursor = 0;
            for (int li : sp.member_layers) {
                auto &ml = *layers[li];
                ml.pool_ref = &sp;
                ml.gate.resident = sp.gate_res;
                ml.up.resident = sp.up_res;
                ml.down.resident = sp.down_res;
                ml.scratch_victims.reserve(sp.slots_count + 64);

                for(auto*mat:{&ml.gate,&ml.up,&ml.down}){
                    if(mat->plane_storage)for(int e=0;e<ml.slots_count;++e)mat->load_slot(shard_files,e,cursor+e);
                    else ggml_backend_tensor_set(mat->resident,mat->weight->data,size_t(cursor)*mat->weight->nb[2],size_t(ml.slots_count)*mat->weight->nb[2]);
                }
                discard_mapped_pages(*ml.gate.weight);
                discard_mapped_pages(*ml.up.weight);
                discard_mapped_pages(*ml.down.weight);

                ml.lookup.assign(total, -1);
                for (int e = 0; e < ml.slots_count; ++e) {
                    const int ps = cursor + e;
                    sp.owners[ps] = {int16_t(li), int16_t(e)};
                    ml.lookup[e] = ps;
                }
                cursor += ml.slots_count;
            }
        }
    }

    total_expert_bytes = ((gate_expert_bytes + up_expert_bytes + down_expert_bytes) + 63) & ~size_t(63);
    expert_scratch.resize(size_t(max_scratch_experts) * total_expert_bytes);
    expert_group_map.assign(total, -1);

    dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    ple_queue = dispatch_queue_create("qwenedge.metal.ple", qattr);
    ple_group = dispatch_group_create();

    reserve_rows(max_rows);
    for (auto &l : layers) {
        l->job = {l.get(), storage.get(), l->index, INT_MAX};
        l->gpu_lookup = sm_storage_layer_map(storage.get(), l->index);
        l->sync_gpu_lookup();
    }

    init_psi_calibrator();
    if (pin_layers >= 0 && prefetch_budget > 0)
        prefetcher = std::make_unique<PrefetchWorker>(shard_files);
    stage_thread = std::thread([this] { stage_loop(); });
    coordinator = std::thread([this] { coord_loop(); });
}

MetalExperts::~MetalExperts() {
    psi_shutdown();
    {
        std::lock_guard lock(coord_mtx);
        stopping = true;
        round_active = false;
    }
    coord_cv.notify_one();
    if (coordinator.joinable()) coordinator.join();
    {
        std::lock_guard slk(stage_mtx);
        stage_stopping = true;
    }
    stage_cv.notify_one();
    if (stage_thread.joinable()) stage_thread.join();
    wait_async_ple();
    if (ple_group) dispatch_release(ple_group);
    if (ple_queue) dispatch_release(ple_queue);
    for (auto &l : layers) l->wait_prefetch();
    prefetcher.reset();
}

void MetalExperts::reserve_rows(int rows, bool trim) {
    if (rows <= 0) rows = 16;
    if (storage && (rows == workspace_rows || (!trim && rows < workspace_rows)))
        return;
    const size_t bytes = storage_bytes_for(rows, hidden, top);
    if (!storage) {
        storage.reset(sm_storage_create(bytes));
        if (!storage) throw std::bad_alloc();
        for (auto &l : layers) l->job.storage = storage.get();
    } else {
        if (!sm_storage_resize(storage.get(), bytes))
            throw std::bad_alloc();
    }
    const size_t max_jobs = size_t(rows) * top;
    cpu_x.resize(size_t(rows) * x_stride);
    cpu_mid.resize(max_jobs * inner);
    cpu_qmid.resize(max_jobs * mid_stride);
    cpu_partial.resize(max_jobs * hidden);
    cold_jobs.reserve(max_jobs);
    groups.reserve(total);
    group_jobs.reserve(max_jobs);
    workspace_rows = rows;
}

void MetalExperts::decode_io(bool enabled) {
    shard_files.decode_io(enabled);
    if (!psi_io_prior_seeded && total > 0) {
        int dyn_slots = 0, dyn_cap = 0;
        for (const auto &lp : layers) {
            if (lp && lp->dynamic_cache) {
                dyn_slots += lp->slots_count;
                dyn_cap += total;
            }
        }
        if (dyn_cap > 0) {
            ema_urgent_layer_prob = std::clamp(1.0f - float(dyn_slots) / float(dyn_cap), 0.05f, 0.95f);
        }
        psi_io_prior_seeded = true;
    }
    if(enabled && cpu_cap==0){
        for(auto&l:layers)l->finish_prefetch_gpu_map();
        for(auto&ptr:slot_pools){auto&sp=*ptr;sp.recycle_serial=1;
            sp.recycling=std::make_unique<SlotRecycler>(sp.slots_count);
            for(int slot=0;slot<sp.slots_count;++slot){const auto owner=sp.owners[slot];
                const uint64_t key=owner.layer<0?UINT64_MAX-uint64_t(slot):(uint64_t(owner.layer)<<32)|uint32_t(owner.expert);
                if(sp.recycling->claim(key,1,true)!=uint32_t(slot))throw std::runtime_error("Expert ARC initialization order");
            }
            for(int slot=0;slot<sp.slots_count;++slot)if(sp.owners[slot].layer<0)sp.recycling->free(slot);
        }
    }else for(auto&sp:slot_pools)sp->recycling.reset();
}

void MetalExperts::live_rows(int n) {
    for (auto &l : layers)
        l->job.live = n;
}

void MetalExperts::check() const {
    wait_async_ple();
    {
        std::lock_guard lock(coord_mtx);
        const_cast<MetalExperts *>(this)->round_active = false;
    }
    for (const auto &l : layers)
        if (l->dynamic_cache && !l->prefetch_transfers.empty())
            l->finish_prefetch_gpu_map();
    if (failure)
        std::rethrow_exception(failure);
}

void MetalExperts::stats(qwenedge_result &r) const {
    r.cpu_assignments = cpu_jobs;
    r.gpu_assignments = gpu_jobs;
}

} // namespace qwenedge::native::metal

namespace qwenedge::native {

std::unique_ptr<Experts> make_experts(const Weights &m, ggml_backend_t gpu, const ExpertConfig &cfg,
                                      const MeasureExpertGraphs &measure, const ExpertBudget &budget) {
    return std::make_unique<metal::MetalExperts>(m, gpu, cfg.resident, cfg.threads, cfg.workspace_rows,
                                                 cfg.movable, cfg.prefetch, cfg.cpu_cap, cfg.staging, measure,
                                                 budget, cfg.build_miss_grid);
}

} // namespace qwenedge::native
