#include "session_state.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/dispatch.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/moe/gpu_moe.hpp"
#include <cuda_runtime.h>
#endif
#include "graph/execution_limits.hpp"
#include <algorithm>
#include <climits>

namespace qwenedge {
using namespace native;

int Session::State::serial_prefill_rows(bool split_active, bool q4_graph, bool query_free) const {
#ifdef QWENEDGE_HAS_METAL
    if (!split_active || (expert_budget.limit > 0 && expert_budget.limit < (size_t{7} << 30))) return 512;
#elif defined(QWENEDGE_HAS_CUDA)
    if (split_active && q4_graph && draft) {
        if (grow_q4_context || (compact_q4 && drafter && drafter->architecture.dflash2())) return 512;
        if (kv_ssd && query_free) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(devices.fast()), &available, &total);
            if (available < (768ull << 20)) return 512;
        }
    }
#endif
    return 0;
}

#ifdef QWENEDGE_HAS_CUDA
bool Session::State::releases_mtp_cache(int new_rows) const {
    const auto &mc = draft_mtp_cache();
    return new_rows >= kDualPrefillThreshold && mtp && mc &&
           (grow_q4_context || kv_ssd || model.dimensions.experts > 256);
}
#endif

ExpertWorkspace Session::State::measure_expert_graphs(Experts *ex,
                                                      std::map<std::pair<Pass, int>, size_t> &draft_sizes) {
    const int rows = std::min(o.prefill_rows, o.context);
    auto draft_bytes = [&](Pass p, int n) {
        const auto key = std::pair{p, n};
        if (auto it = draft_sizes.find(key); it != draft_sizes.end()) return it->second;
        return draft_sizes.emplace(key, draft->measure_graph(p, n)).first->second;
    };
    ExpertWorkspace bytes;
    bytes.weights = model.allocated_device_bytes() + (drafter ? drafter->allocated_device_bytes() : 0);
    const auto modes = round_modes(ex);
    auto prefill_graph = [&](int n) {
        const size_t target_bytes = target->measure_graph(Pass::Prefill, n, ex);
        if (!draft) return target_bytes;
        const auto seed = mtp ? Pass::MtpSeed : Pass::Inject;
        const int seed_n = mtp ? std::min(n, kMtpSeedSliceRows)
                               : (drafter && drafter->architecture.dflash2()
                                      ? std::min(n, std::max(1, draft->shape.window - 1))
                                      : n);
        const auto seed_bytes = draft_bytes(seed, seed_n);
        const int serial = serial_prefill_rows(ex != nullptr, modes.q4_graph, false);
        if (serial && n >= serial) {
            // A short final chunk can retain both arenas even when full chunks release each in turn.
            auto tail = target->measure_graph(Pass::Prefill, serial - 1, ex) + draft_bytes(seed, serial - 1);
            return std::max({target_bytes, seed_bytes, tail});
        }
        if (drafter && drafter->architecture.dflash2() && devices.gpu)
            return std::max(target_bytes, seed_bytes);
        return add_bytes(target_bytes, seed_bytes);
    };
    bytes.prefill = prefill_graph(rows);
#ifdef QWENEDGE_HAS_CUDA
    bool dynamic_offload = false;
    if (model.architecture.routed && model.dimensions.experts > 0 && target->shape.layers > 0) {
        const auto &rn = *model.architecture.routed;
        const size_t per_layer = ggml_nbytes(model.get(model.layer_name(0, rn.gate))) +
                                 ggml_nbytes(model.get(model.layer_name(0, rn.up))) +
                                 ggml_nbytes(model.get(model.layer_name(0, rn.down)));
        dynamic_offload = per_layer * size_t(target->shape.layers) + bytes.weights > expert_budget.limit;
    }
    if (devices.gpu && ex && o.context >= 65536 && rows >= 4096 &&
        model.architecture.graph == BlockGraph::HyperConnection && dynamic_offload) {
        // Reserve enough prefill arena headroom for G=8 (on >=28 GiB VRAM) or G=6 grouped prefill
        // with mb=2 batched MoE, plus the temporary 1-layer contiguous KV prefill stage when KV is offloaded.
        const size_t want_g = (expert_budget.limit >= (28ull << 30)) ? 8ull : 6ull;
        const size_t per_chunk = size_t(model.dimensions.hidden) * 4 * size_t(rows) * 9 + (16ull << 20);
        const size_t inner_dim = size_t(model.get(model.layer_name(0, model.architecture.routed->gate))->ne[1]);
        const size_t gpu_buf_extra = 2ull * size_t(rows) * (size_t(model.dimensions.hidden) +
                                     size_t(model.dimensions.used) * inner_dim) / 32 * ggml_type_size(GGML_TYPE_Q8_1);
        size_t kv_stage_bytes = 0;
        for (const auto &l : target->memory.layers) {
            if (l.uses_mapped_kv && l.k_mapped_dev && l.v_mapped_dev &&
                o.context > std::max(0, l.gpu_hot_cells - 32)) {
                const size_t stage_cells = size_t(std::max(o.context, target->memory.capacity));
                kv_stage_bytes = stage_cells * size_t(target->shape.kv_heads) *
                    (qsa_cuda_k_head_bytes(target->shape.head_dim, l.kv_format) +
                     qsa_cuda_v_head_bytes(target->shape.head_dim, l.kv_format));
                break;
            }
        }
        const size_t want_grouped = (360ull << 20) + want_g * per_chunk + gpu_buf_extra + kv_stage_bytes + (256ull << 20);
        bytes.prefill = std::max(bytes.prefill, want_grouped);
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    const auto &batch = target->memory.metal_batch;
    if (batch.group_rows > rows) {
        size_t grouped = target->measure_graph(Pass::Prefill, batch.group_rows, ex);
        if (draft && !serial_prefill_rows(ex != nullptr, modes.q4_graph, false)) {
            if (drafter && drafter->architecture.dflash2()) {
                const int seed_n = std::min(rows, std::max(1, draft->shape.window - 1));
                grouped = std::max(grouped, draft_bytes(Pass::Inject, seed_n));
            } else {
                grouped = add_bytes(grouped, draft_bytes(Pass::Inject, rows));
            }
        }
        bytes.prefill = std::max(bytes.prefill, grouped);
    }
#endif
    // Runner caches one plan per pass and physical row count within a KV window.
    const int verify_rows = std::min(width + 1, o.context);
    size_t cached_seed = 0;
    const bool spec_io_bkt =
#ifdef QWENEDGE_HAS_METAL
        devices.gpu && ex && !tree_dflash && draft && !mtp &&
        drafter && drafter->architecture.dflash2() && !cb.keep && o.draft_min_p <= 0.0f;
#else
        false;
#endif
    const bool metal_shared_decode =
#ifdef QWENEDGE_HAS_METAL
        devices.gpu && !tree_dflash && !modes.split_proposal && !modes.joined_round && (ex || kv_ssd) &&
        !target->memory.host_buffer;
#else
        false;
#endif
    size_t verify_shared_max = 0, seed_shared_max = 0;
    for (int n = 1; n <= verify_rows; ++n) {
        if (spec_io_bkt && verify_rows == 8 && n != 1 && n != 2 && n != 4 && n != 8)
            continue;
        if (tree_dflash) {
            // Short tails use smaller trees. Only the final anchor can
            // reach normal verification without a proposal.
            const size_t vt_bytes = target->measure_graph(Pass::VerifyTree, n, ex);
            const size_t ct_bytes = target->measure_graph(Pass::CommitTree, n, nullptr, tree_commit_draft());
            if (metal_shared_decode && n <= 8) {
                verify_shared_max = std::max(verify_shared_max, std::max(vt_bytes, ct_bytes));
            } else {
                bytes.decode += vt_bytes + ct_bytes;
            }
            if (!tree_commit_draft() || n == 1) {
                const size_t s_bytes = draft_bytes(Pass::Inject, n);
                if (metal_shared_decode && n <= 8) seed_shared_max = std::max(seed_shared_max, s_bytes);
                else cached_seed += s_bytes;
            }
            if (n == 1) {
                const size_t v1 = target->measure_graph(Pass::Verify, 1, ex);
                if (metal_shared_decode) verify_shared_max = std::max(verify_shared_max, v1);
                else bytes.decode += v1;
            }
            continue;
        }
        if (modes.split_proposal && n > 1) {
            bytes.decode += target->measure_graph(Pass::MtpPropose, n, ex, draft.get());
            bytes.decode += target->measure_graph(Pass::VerifyKnown, n, ex, draft.get());
        } else {
            auto *joined = modes.joined_round && n > 1 ? draft.get() : nullptr;
            const size_t v_bytes = target->measure_graph(Pass::Verify, n, ex, joined);
            if (metal_shared_decode && n <= 8) verify_shared_max = std::max(verify_shared_max, v_bytes);
            else bytes.decode += v_bytes;
        }
        if (draft) {
            const size_t s_bytes = draft_bytes(mtp ? Pass::MtpSeed : Pass::Inject, n);
            if (metal_shared_decode && !mtp && n <= 8) seed_shared_max = std::max(seed_shared_max, s_bytes);
            else cached_seed += s_bytes;
        }
    }
    if (verify_shared_max) bytes.decode += verify_shared_max + (size_t{1} << 20);
    if (seed_shared_max) cached_seed += seed_shared_max + (size_t{1} << 20);
    bytes.decode += cached_seed;
    if (mtp && !modes.joined_round) {
        bytes.decode += draft_bytes(Pass::MtpFirst, 1);
        if (width > 1) bytes.decode += draft_bytes(Pass::MtpNext, 1);
#ifdef QWENEDGE_HAS_METAL
        for (int n = 2; n <= width; ++n)
            if (uses_mtp_chain(n)) bytes.decode += draft_bytes(Pass::MtpChain, n);
#endif
    } else if (draft && !mtp && !modes.joined_round) {
        for (int n = 2; n <= verify_rows; ++n) {
            if (spec_io_bkt && verify_rows == 8 && n != 8) continue;
            const Pass proposal_pass = tree_dflash                                      ? Pass::ProposeTree
                                       : !cb.keep && (o.draft_min_p > 0 || spec_io_bkt) ? Pass::ProposeScored
                                                                                        : Pass::Propose;
            size_t proposal = draft_bytes(proposal_pass, n);
            if (use_static_draft_subset())
                proposal =
                    std::max(proposal, draft_bytes(tree_dflash ? Pass::ProposeTreeSubset : Pass::ProposeSubset, n));
            bytes.decode += proposal;
        }
    }
#ifdef QWENEDGE_HAS_CUDA
    if (releases_mtp_cache(o.context)) {
        bytes.mtp_released = draft_mtp_cache()->releasable_bytes();
        const int short_rows = std::min(rows, kDualPrefillThreshold - 1);
        bytes.short_prefill = add_bytes(short_rows == rows ? bytes.prefill : prefill_graph(short_rows), bytes.decode);
        // Releasing the draft weights clears old decode plans. Injecting deferred
        // rows and processing a short tail can still leave small seed plans alive.
        bytes.prefill += cached_seed;
    } else
#elif defined(QWENEDGE_HAS_METAL)
    if (o.context >= kDualPrefillThreshold) {
        const int short_rows = std::min(rows, kDualPrefillThreshold - 1);
        bytes.short_prefill = add_bytes(prefill_graph(short_rows), bytes.decode);
    } else
#endif
    {
        bytes.prefill += bytes.decode;
    }
    auto count_state = [&](const Memory &m) {
        bytes.unallocated_state += m.planned_fast_bytes;
        const size_t feat = m.feature_buffer ? ggml_backend_buffer_get_size(m.feature_buffer.get()) : 0;
        bytes.state += m.planned_fast_bytes
                           ? m.planned_fast_bytes
                           : ((m.fast_buffer ? ggml_backend_buffer_get_size(m.fast_buffer.get()) : 0) + feat);
    };
    count_state(target->memory);
    if (draft) count_state(draft->memory);
    // Context growth copies the live prefix before retiring the previous runners.
    if (grow_q4_context) bytes.context_growth = bytes.state;
    return bytes;
}

void Session::State::reserve_q4_context(int required, int prefill) {
    const int old = target->memory.capacity;
    const int rows = std::min(o.prefill_rows, ((prefill + 63) / 64) * 64);
    if (required <= old && rows <= allocated_prefill) {
        if (split && rows > expert_workspace_rows) {
            // Captured graphs hold concrete scratch addresses.
            ggml_backend_synchronize(devices.fast());
            release_plans();
#ifdef QWENEDGE_HAS_METAL
            split->shrink_for_prefill();
#endif
            split->reserve_rows(rows);
            expert_workspace_rows = rows;
        }
        return;
    }
    const int cap = int(std::min<int64_t>(o.context, std::max<int64_t>(old, ((int64_t(required) + 255) / 256) * 256)));
    const int next_rows = std::max(rows, allocated_prefill);
    const bool has_draft = bool(draft);
    release_plans();
    if (split && devices.gpu) {
        ggml_backend_synchronize(devices.fast());
        split->shrink_for_prefill();
    }
#ifdef QWENEDGE_HAS_METAL
    const auto batch = target->memory.metal_batch;
#endif
    if (history.empty()) {
        draft.reset();
        target.reset();
    }
    RunnerConfig main{.capacity = cap,
                      .prefill_rows = next_rows,
                      .width = width,
                      .growing = true,
                      .host_layers = target_host_kv,
                      .kv_format = o.kv_format,
                      .kv_gpu_mb = o.kv_gpu_mb,
                      .kv_host_mb = o.kv_host_mb,
                      .capture_final = mtp,
                      .experts = split.get()};
    auto replacement = std::make_unique<Runner>(devices, model, model, cb, main);
#ifdef QWENEDGE_HAS_METAL
    replacement->memory.metal_batch = batch;
#endif
    std::unique_ptr<Runner> proposal;
    if (has_draft) {
        RunnerConfig config{.capacity = cap,
                            .prefill_rows = next_rows,
                            .growing = true,
                            .host_layers = draft_host_kv,
                            .kv_format = o.kv_format,
                            .kv_gpu_mb = o.kv_gpu_mb,
                            .kv_host_mb = o.kv_host_mb,
                            .source = &replacement->memory};
        proposal = std::make_unique<Runner>(devices, model, model, cb, config);
    }
    bind_sampler(*replacement, proposal.get());
    if (!history.empty()) {
        target->memory.copy_to(replacement->memory, position);
        if (draft) draft->memory.copy_to(proposal->memory, position);
    }
    draft = std::move(proposal);
    target = std::move(replacement);
    if (split) {
        expert_workspace_rows = std::max(trim_experts_above ? rows : next_rows, width + 1);
        split->reserve_rows(expert_workspace_rows);
    }
    allocated_prefill = next_rows;
}

void Session::State::release_plans() {
    target->release_plans();
    if (draft) draft->release_plans();
}

bool Session::State::trim_expert_workspace() {
    if (!split || !trim_experts_above || expert_workspace_rows <= trim_experts_above) return false;
    ggml_backend_synchronize(devices.fast());
    release_plans();
    expert_workspace_rows = std::max(width + 1, std::min(128, trim_experts_above));
    split->reserve_rows(expert_workspace_rows, true);
    return true;
}

int Session::State::prepare_prefill(int prompt, int limit) {
    int resume_draft_slots = 0;
    if (split) split->decode_io(false);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    const int total_new_rows = prompt - position;
    last_prefill_small = total_new_rows <= 64;
#ifdef QWENEDGE_HAS_METAL
    // A reset need not repack the expert pool until the next prompt needs
    // more than the small-row workspace reserved by the decoder.
    const bool need_feat_grow =
        target->memory.cur_feature_rows > 0 &&
        target->memory.cur_feature_rows < target->memory.prefill_feature_rows &&
        total_new_rows > target->memory.cur_feature_rows;
    if (split && reuse_small_expert_pool() && (total_new_rows > 64 || need_feat_grow)) {
        release_plans();
        split->shrink_for_prefill();
        if (kv_ssd && kv_ssd->metal()) kv_ssd->shrink_metal_hot_for_prefill(devices);
    }
    if (need_feat_grow) {
        release_plans();
        target->memory.resize_features(devices, target->memory.prefill_feature_rows);
    }
#endif
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu) {
        const bool need_feat_grow =
            target->memory.cur_feature_rows > 0 &&
            target->memory.cur_feature_rows < target->memory.prefill_feature_rows &&
            total_new_rows > target->memory.cur_feature_rows;
        if (split && (total_new_rows > 64 || need_feat_grow)) {
            release_plans();
            split->shrink_for_prefill();
        }
        if (need_feat_grow) {
            release_plans();
            target->memory.resize_features(devices, target->memory.prefill_feature_rows);
        }
    }
    if (split && releases_mtp_cache(total_new_rows)) {
        // Prompt processing seeds the draft KV without invoking its routed FFN.
        ggml_backend_synchronize(devices.fast());
        release_plans();
        resume_draft_slots = draft_mtp_cache()->capacity();
        draft_mtp_cache()->resize(0);
    }
#endif
    if (grow_q4_context)
        reserve_q4_context(int(std::min<int64_t>(o.context, int64_t(prompt) + limit + width)), prompt - position);
    else if (split && trim_experts_above) {
        const int rows = std::min(o.prefill_rows, prompt - position);
        if (rows > expert_workspace_rows) {
            // A prior append may have released its large prefill workspace.
            // Retire captured pointers before restoring it for the new input.
            ggml_backend_synchronize(devices.fast());
            release_plans();
            split->reserve_rows(rows);
            expert_workspace_rows = rows;
        }
    }
    return resume_draft_slots;
}

void Session::State::prepare_decode(int end, const RoundModes &modes, int resume_draft_slots) {
    if (!trim_expert_workspace() && modes.q4_proposal && split && (grow_q4_context || kv_ssd)) {
        target->release_prefill_plans();
        if (draft) draft->release_prefill_plans();
    }
#ifdef QWENEDGE_HAS_CUDA
    if (split && devices.gpu && !split->fully_resident()) {
        target->release_prefill_plans();
        if (draft) draft->release_prefill_plans();
        const int dec_feat_rows = std::max(width + 1, 16);
        if (deferred_rows == 0 && target->memory.cur_feature_rows > dec_feat_rows) {
            release_plans();
            target->memory.resize_features(devices, dec_feat_rows);
        }
        qwenedge_cuda_reset_pool(devices.fast());
        const bool need_proxy2 = !o.sampling.needs_logits() && model.output_weight() &&
                                 !native::q80p_has_proxy2(model.output_weight());
        const size_t proxy2_reserve = need_proxy2 ? (192ull << 20) : 0;
        const bool was_full = split->fully_resident();
        if (split->expand_for_decode(proxy2_reserve) && !was_full && split->fully_resident()) {
            release_plans();
        }
    }
    if (devices.gpu && !o.sampling.needs_logits()) {
        if (auto *head = model.output_weight(); head && !native::q80p_has_proxy2(head)) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < (512ull << 20)) {
                target->release_prefill_plans();
                qwenedge_cuda_reset_pool(devices.fast());
            }
            native::q80p_ensure_proxy2(head, 128ull << 20);
        }
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (split && devices.gpu) {
        const int dec_feat_rows = std::max(width + 1, 16);
        if (deferred_rows == 0 && target->memory.cur_feature_rows > dec_feat_rows) {
            release_plans();
            target->memory.resize_features(devices, dec_feat_rows);
        }
        size_t extra_state_bytes = 0;
        if (grow_q4_context && target->memory.capacity > 0 && target->memory.capacity < o.context) {
            const int needed_ctx = int(std::min<int64_t>(o.context, int64_t(end) + width));
            if (needed_ctx > target->memory.capacity) {
                const size_t cur_state =
                    (target->memory.fast_buffer ? ggml_backend_buffer_get_size(target->memory.fast_buffer.get()) : 0) +
                    (draft && draft->memory.fast_buffer ? ggml_backend_buffer_get_size(draft->memory.fast_buffer.get())
                                                        : 0);
                const int next_cap = int(std::min<int64_t>(o.context, ((int64_t(needed_ctx) + 255) / 256) * 256));
                extra_state_bytes = (cur_state * size_t(next_cap - target->memory.capacity)) /
                                    size_t(std::max(1, target->memory.capacity));
            }
        }
        bool kv_resized = false;
        if (kv_host_auto && kv_ssd && kv_ssd->metal() && expert_budget.limit) {
            const size_t pool_budget_base = split->decode_expand_budget(extra_state_bytes);
            const size_t cur_hot_bytes = kv_ssd->metal_hot_bytes();
            const size_t cur_host_mb = kv_ssd->metal_host_budget() >> 20;
            if (pool_budget_base > 0) {
                const Shape &s = target->shape;
                int qsa_count = 0;
                for (int i = 0; i < s.layers; ++i)
                    if (s.archives_kv(i, model.architecture.graph)) ++qsa_count;
                MetalDecodeKvInput d_in{};
                d_in.total_decode_budget_bytes = native::add_bytes(pool_budget_base, cur_hot_bytes);
                d_in.budget_limit_bytes = expert_budget.limit;
                d_in.avg_dyn_expert_bytes = avg_dyn_expert_bytes;
                d_in.kv_row_bytes = qsa_kv_row_bytes(s.head_dim, s.kv_heads, o.kv_format);
                d_in.actual_tokens = int(std::min<int64_t>(o.context, int64_t(std::max(position, end))));
                d_in.qsa_layers = qsa_count;
                d_in.total_layers = s.layers;
                d_in.pinned_layers = split->pinned_layers();
                d_in.experts_per_layer = model.dimensions.used > 0 ? model.dimensions.experts : 0;
                d_in.min_decode_slots = split->resident_slots();
                d_in.cur_kv_host_mb = int(cur_host_mb);
                d_in.top_k = std::max(1, model.dimensions.used);
                d_in.verify_rows = std::max(1, width + 1);
                d_in.user_specified_budget = expert_budget.user_specified;
                if (has_loaded_profile) {
                    d_in.ssd_seq_gbps = loaded_profile.hardware.ssd_seq_gbps;
                    d_in.ssd_rand_gbps = loaded_profile.hardware.ssd_rand_gbps;
                }
                const auto d_plan = solve_metal_decode_kv(d_in);
                // Hysteresis: only reallocate v.hot when growing by >= 128 MiB so warm prefill
                // hot KV is preserved without post-prefill shrink churn.
                if (d_plan.kv_host_mb >= int(cur_host_mb) + 128) {
                    release_plans();
                    kv_resized = kv_ssd->resize_metal_hot(devices, size_t(d_plan.kv_host_mb) << 20);
                    if (kv_resized) {
                        ggml_log_callback logger;
                        void *user;
                        ggml_log_get(&logger, &user);
                        if (logger) {
                            char line[128];
                            std::snprintf(line, sizeof(line),
                                          "Metal decode hot KV: %zu -> %d MiB (tokens=%d, est_slots=%d)\n",
                                          cur_host_mb, d_plan.kv_host_mb, d_in.actual_tokens, d_plan.est_decode_slots);
                            logger(GGML_LOG_LEVEL_INFO, line, user);
                        }
                    }
                }
            }
        }
        if (kv_ssd && kv_ssd->metal() && expert_budget.limit && !expert_budget.user_specified) {
            const size_t io_cap = std::min(size_t{384} << 20, expert_budget.limit / 16);
            const size_t io_headroom = std::min(kv_ssd->decode_io_headroom(), io_cap);
            extra_state_bytes = native::add_bytes(extra_state_bytes, io_headroom);
        }
#ifdef QWENEDGE_HAS_CUDA
        if (resume_draft_slots) {
            // Release prefill graph arenas and restore MTP expert cache BEFORE target decode expansion
            // so expand_for_decode sees exact remaining VRAM and MTP cache never hits std::bad_alloc.
            // When target already holds >=50% resident slots (deep in the Zipf tail), full MTP residency
            // eliminates per-step fill_draft_routes PCIe copies (>10x higher ROI than ~5 tail target slots).
            ggml_backend_synchronize(devices.fast());
            target->release_prefill_plans();
            if (draft) draft->release_prefill_plans();
            qwenedge_cuda_reset_pool(devices.fast());
            if (const auto &mc = draft_mtp_cache()) {
                int req = resume_draft_slots;
                size_t free_b = 0, total_b = 0;
                constexpr size_t decode_margin = 96ull << 20;
                if (split->resident_slots() * 2 >= model.dimensions.experts &&
                    mc->max_capacity() > req && mc->expert_bytes() > 0 &&
                    cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                    free_b >= size_t(mc->max_capacity()) * mc->expert_bytes() + decode_margin) {
                    req = mc->max_capacity();
                }
                while (req >= 16) {
                    try {
                        mc->resize(req);
                        break;
                    } catch (const std::bad_alloc &) {
                        req = req > resume_draft_slots ? resume_draft_slots : std::max(16, req / 2);
                    }
                }
            }
        }
#endif
        if (split->expand_for_decode(extra_state_bytes) || kv_resized) {
            release_plans();
        }
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (resume_draft_slots) {
        const auto &mc = draft_mtp_cache();
        ggml_backend_synchronize(devices.fast());
        target->release_prefill_plans();
        draft->release_prefill_plans();
        qwenedge_cuda_reset_pool(devices.fast());
        if (mc && mc->capacity() == 0) {
            int req = resume_draft_slots;
            while (req >= 16) {
                try {
                    mc->resize(req);
                    break;
                } catch (const std::bad_alloc &) {
                    req = std::max(16, req / 2);
                }
            }
        }
        if (mc && mc->max_capacity() > mc->capacity() && mc->expert_bytes() > 0) {
            const int prev_slots = mc->capacity();
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const size_t avail_total = free_b + mc->releasable_bytes();
                constexpr size_t decode_margin = 96ull << 20;
                int want = prev_slots;
                if (avail_total > decode_margin) {
                    const int fit = int((avail_total - decode_margin) / mc->expert_bytes());
                    if (fit > want) want = std::min(fit, mc->max_capacity());
                }
                if (want > prev_slots) {
                    try {
                        mc->resize(want);
                    } catch (const std::bad_alloc &) {
                        mc->resize(prev_slots);
                    }
                }
            }
        }
        if (o.debug && mc) {
            std::fprintf(stderr, "CUDA MTP expert cache: %d/%d slots (%zu MiB)\n",
                         mc->capacity(), mc->max_capacity(), mc->releasable_bytes() >> 20);
        }
    }
#endif
}

} // namespace qwenedge
