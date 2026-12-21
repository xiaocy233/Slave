#include "experts.hpp"

namespace qwenedge::native::metal {

namespace {
void require_gpu(Tensor *, int, int, void *) { GGML_ABORT("Expert dispatch requires Metal"); }

Tensor *dispatch(ggml_context *c, Layer &layer, qwenedge_metal_op op, ggml_type type, int width, int rows,
                 Tensor **sources, int count, int hidden, int top, int flag = 0) {
    auto *t = ggml_custom_4d(c, type, width, rows, 1, 1, sources, count, require_gpu, 1, nullptr);
    t->op_params[6] = op;
    t->op_params[7] = hidden;
    t->op_params[8] = top;
    t->op_params[9] = flag;
    auto *job = &layer.job;
    std::memcpy(t->op_params + 10, &job, sizeof(job));
    t->op_params[14] = QWENEDGE_METAL_TAG;
    return t;
}

} // namespace

bool MetalExperts::predicts(int i) const {
    return prefetch_budget > 0 && i >= 0 && i < int(layers.size()) && layers[i]->dynamic_cache;
}

bool MetalExperts::ranks_predictions(int rows) const {
    return total == 256 && top == 8 && rows <= 8;
}

bool MetalExperts::supports_shared_join(int rows) const {
    return rows >= 1;
}

bool MetalExperts::supports_direct_routed(int i, int rows) const {
    if (i < 0 || i >= int(layers.size())) return false;
    const auto &l = *layers[i];
    return (l.dynamic_cache || l.slots_count == total) && cpu_cap == 0 && direct_rows(rows) &&
           top == 8 && l.supports_zero_spill && l.slots_count >= rows * top;
}

Tensor *MetalExperts::begin(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights) {
    return begin_predicted(c, i, x, ids, weights, nullptr, nullptr, nullptr);
}

Tensor *MetalExperts::preattn_predict(ggml_context *c, int i, Tensor *logits, bool immediate, Tensor *dep) {
    if (i < 0 || i >= int(layers.size()) || !logits || !layers[i]->dynamic_cache) return nullptr;
    auto &l = *layers.at(i);
    if (!(logits->type == GGML_TYPE_F32 && logits->nb[0] == sizeof(float) && logits->nb[1] % sizeof(float) == 0) &&
        !ggml_is_contiguous(logits)) {
        logits = ggml_cont(c, logits);
    }
    Tensor *inputs[]{logits, dep};
    return dispatch(c, l, SM_EXPERT_PREATTN, GGML_TYPE_I32, 1, 1, inputs, dep ? 2 : 1, hidden, top,
                    1024 | (immediate ? 2048 : 0));
}

Tensor *MetalExperts::begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                        Tensor *prediction, Tensor *, Tensor *) {
    auto &l = *layers.at(i);
    const int rows = int(x->ne[1]);
    const bool dedup_gpu = l.slots_count > 0 && dedup_rows(rows) && top == 8 && l.supports_zero_spill;
    const bool direct = supports_direct_routed(i, rows);
    const bool two_stage = direct && dedup_gpu && l.dynamic_cache;
    const bool gpu_stage1 = direct && top == 8 && (two_stage || !l.dynamic_cache);
    const bool pack_dedup = gpu_stage1 && dedup_gpu;
    const bool gpu_cold = dual_chunk_active && rows >= kDualMinChunkRows &&
                          l.dyn_ord >= 0 && l.staging_gate != nullptr;
    // Sizing plans have resident descriptors but no source weights.
    const bool host_grid = host_miss_grid && two_stage && plane_layout &&
                           l.gate.resident && l.down.resident &&
                           l.gate.resident->ne[1] == inner && l.down.resident->ne[1] == hidden;
    const int flags = (direct ? 1 : 0) | (two_stage ? 4 : 0) | (gpu_stage1 ? 8 : 0) |
                      (pack_dedup ? 16 : 0) | (gpu_cold ? 32 : 0) | (host_grid ? MetalMissGrid::flag : 0);
    if (prediction && !(prediction->type == GGML_TYPE_F32 && prediction->nb[0] == sizeof(float) &&
                        prediction->nb[1] % sizeof(float) == 0) &&
        !ggml_is_contiguous(prediction)) {
        prediction = ggml_cont(c, prediction);
    }
    Tensor *inputs[]{x, ids, weights, prediction};
    const int nargs = prediction ? 4 : 3;
    const int out_rows = host_grid ? 3 * expert_job_storage_rows(rows) + (MetalMissGrid::words(rows) + 7) / 8 :
        two_stage ? 5 * expert_job_storage_rows(rows) : (dedup_gpu ? (3 * rows) : (gpu_cold ? (2 * rows) : rows));
    return dispatch(c, l, SM_EXPERT_BEGIN, GGML_TYPE_I32, top, out_rows,
                    inputs, nargs, hidden, top, flags);
}

Tensor *MetalExperts::direct_routed(ggml_context *c, ggml_backend_sched_t sched, ggml_backend_t gpu,
                      ggml_cgraph *graph, Tensor *routed, Tensor *weights,
                      Tensor *shared_down, Tensor *shared_gate, Tensor *&scratch) {
    sm_expert_job *job;
    std::memcpy(&job, routed->op_params + 10, sizeof(job));
    auto &l = *static_cast<Layer *>(job->layer);
    auto *x = routed->src[0];
    const int rows = int(x->ne[1]);
    if (!ggml_is_contiguous(x)) return nullptr;
    if(expert_planes::marked(l.gate.resident)){
        if(auto *mixed=metal_hc_expert_half(c,x)) x=mixed;
        if(x->ne[1]<8)x=ggml_pad(c,x,0,8-x->ne[1],0,0);
        if(x->type!=GGML_TYPE_F16)x=ggml_cast(c,x,GGML_TYPE_F16);
    }

    const bool gpu_stage1 = (routed->op_params[9] & 8) != 0;
    if (!gpu_stage1) {
        Tensor *ready_inputs[]{routed, shared_down, shared_gate};
        auto *ready = dispatch(c, l, SM_EXPERT_READY, GGML_TYPE_I32, 1, 1, ready_inputs,
                               shared_gate ? 3 : 2, hidden, top);
        ggml_backend_sched_set_tensor_backend(sched, ready, gpu);
        ggml_build_forward_expand(graph, ready);
    }

    auto *slots_2d = routed->ne[1] == rows
                         ? routed
                         : ggml_view_2d(c, routed, top, rows, top * sizeof(int), 0);
    if (dedup_rows(rows) && (routed->op_params[9] & 4)) {
        const int jobs = rows * top;
        auto *hit_jobs_2d = ggml_view_2d(c, routed, 2, jobs, 2 * sizeof(int), jobs * sizeof(int));
        const auto offset = 3 * expert_job_storage_rows(rows) * top * sizeof(int);
        auto *miss_jobs_2d = (routed->op_params[9] & MetalMissGrid::flag)
            ? ggml_view_2d(c, routed, 4, jobs + MetalMissGrid::grids, 4 * sizeof(int), offset)
            : ggml_view_2d(c, routed, 2, jobs, 2 * sizeof(int), offset);
        auto *mid1 = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, hit_jobs_2d);
        if (!mid1) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, mid1, gpu);
        auto *down1 = metal_down_exps(c, l.down.resident, mid1, hit_jobs_2d, true, &scratch);
        if (!down1) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, down1, gpu);
        ggml_build_forward_expand(graph, down1);

        Tensor *done_inputs[4]{down1, routed, nullptr, nullptr};
        int n_done = 2;
        if (gpu_stage1) {
            if (shared_down) done_inputs[n_done++] = shared_down;
            if (shared_gate) done_inputs[n_done++] = shared_gate;
        }
        // A GPU-published SSD route and its completion share one sequence.
        // The keepalive may start once the host can see that route.
        const bool ordered = gpu_stage1 && (routed->op_params[9] & MetalMissGrid::flag);
        auto *done_wait = dispatch(c, l, SM_EXPERT_DONE, GGML_TYPE_I32, 1, 1, done_inputs, n_done,
                                   hidden, top, int(ordered));
        ggml_backend_sched_set_tensor_backend(sched, done_wait, gpu);
        ggml_build_forward_expand(graph, done_wait);

        auto *mid2 = metal_gate_up_inplace(c, mid1, l.gate.resident, l.up.resident, x, slots_2d, miss_jobs_2d,
                                           done_wait);
        if (!mid2) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, mid2, gpu);
        auto *down2 = metal_down_exps_inplace(c, down1, l.down.resident, mid2, miss_jobs_2d, &scratch);
        if (!down2) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, down2, gpu);
        return metal_expert_sum(c, down2, weights, shared_down, nullptr);
    }

    Tensor *jobs_2d = (dedup_rows(rows) && routed->ne[1] == 3 * rows)
                          ? ggml_view_2d(c, routed, 2, rows * top, 2 * sizeof(int), rows * top * sizeof(int))
                          : nullptr;
    auto *mid = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, jobs_2d);
    if (!mid) return nullptr;
    ggml_backend_sched_set_tensor_backend(sched, mid, gpu);
    auto *down = metal_down_exps(c, l.down.resident, mid, jobs_2d ? jobs_2d : slots_2d, jobs_2d != nullptr);
    if (!down) return nullptr;
    ggml_backend_sched_set_tensor_backend(sched, down, gpu);
    return metal_expert_sum(c, down, weights, shared_down, nullptr);
}

Tensor *MetalExperts::finish_gated(ggml_context *c, Tensor *routed, Tensor *shared_down, Tensor *shared_gate,
                     Tensor *, Tensor **prefill_scratch) {
    sm_expert_job *job;
    std::memcpy(&job, routed->op_params + 10, sizeof(job));
    auto &l = *static_cast<Layer *>(job->layer);
    auto *x = routed->src[0];
    const int rows = int(x->ne[1]);

    if (shared_gate && (shared_gate->type != GGML_TYPE_F32 || shared_gate->ne[0] != 1 ||
                        shared_gate->ne[1] != rows || shared_gate->nb[0] != sizeof(float))) {
        shared_down = ggml_mul(c, shared_down, ggml_sigmoid(c, ggml_is_contiguous(shared_gate)
                                                                   ? shared_gate
                                                                   : ggml_cont(c, shared_gate)));
        shared_gate = nullptr;
    }
    if (!ggml_is_contiguous(shared_down))
        shared_down = ggml_cont(c, shared_down);

    const bool gpu_cold = (routed->op_params[9] & 32) != 0 && l.staging_gate != nullptr;
    const bool full_pinned = !gpu_cold && l.slots_count == total;
    const bool plane_prefill=expert_planes::marked(l.gate.resident)&&expert_planes::marked(l.down.resident);
    if (prefill_scratch && rows >= (plane_prefill?1:256) && top == 8 && l.supports_zero_spill &&
        (gpu_cold || full_pinned || plane_prefill) && sm_device_has_mpp_k4()) {
        auto *done_routed = ggml_custom_inplace(c, routed, nullptr, 0, require_gpu, 1, nullptr);
        done_routed->src[0] = routed;
        done_routed->src[1] = shared_down;
        done_routed->src[2] = shared_gate;
        done_routed->op_params[6] = plane_prefill&&!gpu_cold&&!full_pinned ? SM_EXPERT_READY : SM_EXPERT_DONE;
        done_routed->op_params[7] = hidden;
        done_routed->op_params[8] = top;
        auto *job_ptr = &l.job;
        std::memcpy(done_routed->op_params + 10, &job_ptr, sizeof(job_ptr));
        done_routed->op_params[14] = QWENEDGE_METAL_TAG;

        if (auto *mpp_out = metal_moe_prefill(
                c, *prefill_scratch, x, routed->src[1], routed->src[2],
                l.slots_count ? l.gate.resident : nullptr,
                l.slots_count ? l.up.resident   : nullptr,
                l.slots_count ? l.down.resident : nullptr,
                shared_down, shared_gate, done_routed,
                gpu_cold ? l.staging_gate : nullptr,
                gpu_cold ? l.staging_up   : nullptr,
                gpu_cold ? l.staging_down : nullptr,
                gpu_cold ? 2 : 1)) {
            if(plane_prefill&&!gpu_cold&&!full_pinned){
                Tensor *inputs[]{routed,mpp_out};
                return dispatch(c,l,SM_EXPERT_END,GGML_TYPE_F32,hidden,rows,inputs,2,hidden,top,2);
            }
            return mpp_out;
        }
    }
    if(plane_prefill)
        throw std::runtime_error("No supported expert plane execution path for this graph");
    auto make_cold_ready = [&](Tensor *dep0, Tensor *dep1) {
        auto *cold_view = ggml_view_2d(c, routed, top, rows, top * sizeof(int),
                                       size_t(rows) * top * sizeof(int));
        auto *cr = ggml_custom_inplace(c, cold_view, nullptr, 0, require_gpu, 1, nullptr);
        cr->src[0] = cold_view;
        cr->src[1] = dep0;
        cr->src[2] = dep1;
        cr->op_params[6] = SM_EXPERT_DONE;
        cr->op_params[7] = hidden;
        cr->op_params[8] = top;
        auto *job_ptr = &l.job;
        std::memcpy(cr->op_params + 10, &job_ptr, sizeof(job_ptr));
        cr->op_params[14] = QWENEDGE_METAL_TAG;
        return cr;
    };

    if (!l.slots_count) {
        if (gpu_cold) {
            auto *in = ggml_reshape_3d(c, x, hidden, 1, rows);
            auto *cold_ready = make_cold_ready(shared_down, nullptr);
            auto *gc = ggml_mul_mat_id(c, l.staging_gate, in, cold_ready);
            auto *uc = ggml_mul_mat_id(c, l.staging_up, in, cold_ready);
            auto *down_cold = ggml_mul_mat_id(c, l.staging_down, ggml_swiglu_split(c, gc, uc), cold_ready);
            if (shared_gate) {
                Tensor *inputs[]{routed, shared_down, shared_gate, down_cold};
                return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs,
                                4, hidden, top, /*flags=*/4);
            }
            Tensor *inputs[]{routed, shared_down, down_cold};
            return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs,
                            3, hidden, top, /*flags=*/4);
        }
        Tensor *inputs[]{routed, shared_down, shared_gate};
        return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs,
                        shared_gate ? 3 : 2, hidden, top, /*flags=*/2);
    }

    Tensor *ready_inputs[]{routed, shared_down, shared_gate};
    auto *ready = dispatch(c, l, SM_EXPERT_READY, GGML_TYPE_I32, 1, 1, ready_inputs,
                           shared_gate ? 3 : 2, hidden, top);

    auto *slots_2d = routed->ne[1] == rows
                         ? routed
                         : ggml_view_2d(c, routed, top, rows, top * sizeof(int), 0);
    Tensor *down = nullptr;
    if (direct_rows(rows) && top == 8 && l.supports_zero_spill && ggml_is_contiguous(x)) {
        Tensor *jobs_2d = (dedup_rows(rows) && routed->ne[1] == 3 * rows)
                              ? ggml_view_2d(c, routed, 2, rows * top, 2 * sizeof(int), rows * top * sizeof(int))
                              : nullptr;
        if (auto *mid = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, jobs_2d))
            down = metal_down_exps(c, l.down.resident, mid, jobs_2d ? jobs_2d : slots_2d, jobs_2d != nullptr);
    }
    if (!down) {
        auto *in = ggml_reshape_3d(c, x, hidden, 1, rows);
        auto *gate_out = ggml_mul_mat_id(c, l.gate.resident, in, slots_2d);
        auto *up_out = ggml_mul_mat_id(c, l.up.resident, in, slots_2d);
        down = ggml_mul_mat_id(c, l.down.resident, ggml_swiglu_split(c, gate_out, up_out), slots_2d);
    }

    if (gpu_cold) {
        auto *in = ggml_reshape_3d(c, x, hidden, 1, rows);
        auto *cold_ready = make_cold_ready(down, ready);
        auto *gc = ggml_mul_mat_id(c, l.staging_gate, in, cold_ready);
        auto *uc = ggml_mul_mat_id(c, l.staging_up, in, cold_ready);
        auto *down_cold = ggml_mul_mat_id(c, l.staging_down, ggml_swiglu_split(c, gc, uc), cold_ready);
        if (shared_gate) {
            Tensor *end_inputs[]{ready, down, routed, shared_down, shared_gate, down_cold};
            return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                            6, hidden, top, 1 | 4);
        }
        Tensor *end_inputs[]{ready, down, routed, shared_down, down_cold};
        return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                        5, hidden, top, 1 | 4);
    }

    const bool need_done = !(direct_rows(rows) && cpu_cap == 0 && l.slots_count >= rows * top);
    Tensor *end_inputs[]{ready, down, routed, shared_down, shared_gate};
    return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                    shared_gate ? 5 : 4, hidden, top, 1 | (need_done ? 2 : 0));
}

Tensor *MetalExperts::finish(ggml_context *c, Tensor *routed, Tensor *shared) {
    return finish_gated(c, routed, shared, nullptr, nullptr, nullptr);
}

} // namespace qwenedge::native::metal
