#include "session_state.hpp"
#include "prefill_schedule.hpp"
#include <climits>
#ifdef QWENEDGE_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace qwenedge {
using namespace native;

void Session::State::seed_draft(int prompt, int pos, std::span<const int> chunk, bool discard_stage) {
    if (drafter && drafter->architecture.dflash2()) {
        const int off = std::clamp(prompt - (draft->shape.window - 1) - pos, 0, int(chunk.size()));
        if (off < int(chunk.size())) {
            const auto *feature = target->memory.layers.at(draft->shape.taps.at(0)).feature;
            if (!feature) throw std::runtime_error("DFlash2 prompt features missing");
            const int first = feature_row_start(int(chunk.size()), int(feature->ne[1]));
            if (off < first) throw std::runtime_error("DFlash2 prompt features outside captured window");
            draft->run(Pass::Inject, pos + off, 0, chunk.subspan(off), nullptr, nullptr, off - first);
        }
    } else if (mtp && int(chunk.size()) > kMtpSeedSliceRows) {
        for (int off = 0; off < int(chunk.size());) {
            const int rem = int(chunk.size()) - off;
            int slen = std::min(kMtpSeedSliceRows, rem);
            if (rem > slen && rem - slen <= 8) slen = rem / 2;
            draft->run(Pass::MtpSeed, pos + off, 0, chunk.subspan(off, slen), nullptr, nullptr, off);
            off += slen;
        }
    } else {
        draft->run(mtp ? Pass::MtpSeed : Pass::Inject, pos, 0, chunk);
    }
    report_memory("prefill-seed");
    if (discard_stage) {
        ggml_backend_synchronize(devices.fast());
        draft->release_prefill_plans();
    }
}

int Session::State::prefill(int prompt, int limit, const RoundModes &modes) {
    target->set_prefill_window_hint(prompt);
    if (draft) draft->set_prefill_window_hint(prompt);
    inject_committed();
    if (split) {
        split->live_rows(INT_MAX);
        split->place(cb, 0);
    }
    int next = -1;
    int prev_chunk_len = 0;
    const int serial_prefill = serial_prefill_rows(bool(split), modes.q4_graph, true);
    const int total_new_rows = prompt - position;
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    struct DualPrefillGuard {
        Experts *ex = nullptr;
        ggml_backend_t dev = nullptr;
        ~DualPrefillGuard() { finish(); }
        void finish() {
            if (!ex) return;
            auto *e = ex;
            ex = nullptr;
            if (dev) ggml_backend_synchronize(dev);
#ifdef QWENEDGE_HAS_CUDA
            qsa_cuda_release_prefill_layer_stage();
#endif
            e->end_prefill();
        }
    } dual_guard;
    if (split && devices.gpu && total_new_rows >= kDualPrefillThreshold) {
        ggml_backend_synchronize(devices.fast());
#ifdef QWENEDGE_HAS_METAL
        release_plans();
        split->shrink_for_prefill();
        if (kv_ssd && kv_ssd->metal()) kv_ssd->shrink_metal_hot_for_prefill(devices);
#else
        if (!split->fully_resident()) {
            target->release_prefill_plans();
            if (draft) draft->release_prefill_plans();
        }
        if (split->shrink_for_prefill()) {
            release_plans();
        }
#endif
#ifdef QWENEDGE_HAS_CUDA
        for (const auto &l : target->memory.layers) {
            if (l.uses_mapped_kv && l.k_mapped_dev && l.v_mapped_dev &&
                prompt > std::max(0, l.gpu_hot_cells - 32)) {
                const size_t stage_cells = size_t(std::max(prompt, target->memory.capacity));
                const size_t k_b = stage_cells * size_t(target->shape.kv_heads) *
                                   qsa_cuda_k_head_bytes(target->shape.head_dim, l.kv_format);
                const size_t v_b = stage_cells * size_t(target->shape.kv_heads) *
                                   qsa_cuda_v_head_bytes(target->shape.head_dim, l.kv_format);
                const size_t pg = split->prefill_graph_bytes();
                const size_t kv_b = k_b + v_b;
                const size_t graph_only = pg > kv_b ? (pg - kv_b) : pg;
                const size_t min_free = std::max<size_t>(1850ull << 20, graph_only + (256ull << 20));
                qsa_cuda_reserve_prefill_layer_stage(k_b, v_b, min_free);
                break;
            }
        }
#endif
        split->begin_prefill(total_new_rows);
        dual_guard.ex = split.get();
        dual_guard.dev = devices.fast();
    }
#endif
    int group_rows = 0;
    bool grouped_q8 = false;
#ifdef QWENEDGE_HAS_METAL
    const auto &batch = target->memory.metal_batch;
    group_rows = batch.group_rows;
    grouped_q8 = batch.grouped_q8();
    // Fetch less PLE data before the first GPU submission. A full-width
    // group is more efficient afterwards, but an extra group would have
    // to stage all the cold experts again. Shorten the prefix only when
    // the remaining rows still fit in the same number of later groups.
    const bool short_prefix = position == 0 && batch.fp16_kernels && target->shape.ple_layer >= 0 &&
                              target->shape.index_budget == 2048 && o.prefill_rows == 4096 &&
                              batch.group_rows == 4 * o.prefill_rows && prompt > batch.group_rows &&
                              prompt % batch.group_rows != 0 && prompt % batch.group_rows <= o.prefill_rows;
#else
    constexpr bool short_prefix = false;
#ifdef QWENEDGE_HAS_CUDA
    if (dual_guard.ex && devices.gpu && model.architecture.graph == BlockGraph::HyperConnection &&
        !target->memory.final_hidden && (o.prefill_rows == 2048 || o.prefill_rows == 4096) &&
        dual_guard.ex->supports_cuda_grouped_prefill()) {
        group_rows = dual_guard.ex->cuda_grouped_chunks() * o.prefill_rows; // 8,192 or 16,384 tokens/group!
    }
#endif
#endif
    const int suffix = draft ? draft->shape.window - 1 : 0;
    const bool cuda_head_rem =
#ifdef QWENEDGE_HAS_CUDA
        group_rows > 0;
#else
        false;
#endif
    const PrefillSchedule schedule{
        .prompt = prompt,
        .chunk_rows = o.prefill_rows,
        .group_rows = group_rows,
        .minimum_tail = grouped_q8 ? kDualPrefillThreshold : std::max(kDualPrefillThreshold, suffix),
        .dense_prefix =
#ifdef QWENEDGE_HAS_CUDA
            false,
#else
            bool(kv_ssd) || (group_rows != 0 && !grouped_q8),
#endif
        .short_prefix = short_prefix,
        .draft_suffix = grouped_q8 ? suffix : 0,
        .head_remainder = cuda_head_rem};
    if (position < prompt) {
        const int first_len = schedule.at(position).rows;
        target->prefetch_inputs(position, std::span<const int>(history).subspan(position, first_len));
    }
    while (position < prompt) {
        const auto group = schedule.at(position);
        const auto [chunk_len, step] = group;
        auto chunk = std::span<const int>(history).subspan(position, chunk_len);
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
        if (dual_guard.ex) {
            const int rem_after = prompt - (position + chunk_len);
#ifdef QWENEDGE_HAS_METAL
            // The staging layout is fixed for this prompt. Swapping experts
            // before another staged tail would invalidate its file spans.
            constexpr int staged_rows = metal_min_staged_rows;
#else
            constexpr int staged_rows = kDualPrefillThreshold;
#endif
            const bool seed_decode_cache = chunk_len >= staged_rows && rem_after < staged_rows;
            if (chunk_len > step)
                dual_guard.ex->begin_prefill_group(step, group.chunks(), seed_decode_cache);
            else
                dual_guard.ex->begin_prefill_chunk(chunk_len, seed_decode_cache);
        }
#endif
        const int next_pos = position + chunk_len;
        if (next_pos < prompt) {
            const int next_len = schedule.at(next_pos).rows;
            target->queue_ple_prefetch(next_pos, std::span<const int>(history).subspan(next_pos, next_len));
        }
        const bool last_chunk = position + int(chunk.size()) == prompt;
        const bool discard_stage = serial_prefill && int(chunk.size()) >= serial_prefill;
        if (position > 0 && int(chunk.size()) < o.prefill_rows && int(chunk.size()) != prev_chunk_len) {
            target->recycle_prefill_plans();
        }
        prev_chunk_len = int(chunk.size());
#ifdef QWENEDGE_HAS_CUDA
        if (sampling_buffer)
            sampler.prepare_target(device_sampler.input, std::span<const int>(history).first(next_pos), {}, 0);
#endif
        if (split) split->set_prefill_tokens(chunk);
#ifdef QWENEDGE_HAS_CUDA
        qsa_cuda_set_prefill_group_pos(position);
#endif
        next = target->run(Pass::Prefill, position, rollback, chunk).at(0);
        if (last_chunk && o.sampling.needs_logits()) next = sample_row(0, next);
        report_memory("prefill-target");
        // The target conditioning states live in Memory. Once the target's
        // first-token result has returned, its activation arena can be reused.
        const bool will_seed_dflash =
            draft && drafter && drafter->architecture.dflash2() &&
            next_pos > prompt - (draft->shape.window - 1);
        bool need_release_before_seed = discard_stage;
        if (!need_release_before_seed && will_seed_dflash && devices.gpu) {
#ifdef QWENEDGE_HAS_CUDA
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < (512ULL << 20))
                need_release_before_seed = true;
#else
            need_release_before_seed = true;
#endif
        }
        if (need_release_before_seed)
            target->release_prefill_plans();
        if (draft) {
            const int last_len = grouped_q8 ? chunk_len
                               : (cuda_head_rem && chunk_len > step
                                  ? (group.absorb_tiny_tail() ? group.last_chunk() : step)
                                  : group.last_chunk());
            seed_draft(prompt, next_pos - last_len, chunk.last(last_len), discard_stage);
        }
        report_memory("prefill");
        position += int(chunk.size());
        rollback = 0;
    }
    target->set_prefill_window_hint(0);
    if (draft) draft->set_prefill_window_hint(0);
    if (devices.gpu) {
        bool release_end = true;
#ifdef QWENEDGE_HAS_CUDA
        {
            const bool dynamic_expand = split && !split->fully_resident();
            if (!dynamic_expand) {
                size_t free_b = 0, total_b = 0;
                const size_t min_free = split ? (1024ULL << 20) : (512ULL << 20);
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b >= min_free)
                    release_end = false;
            }
        }
#endif
        if (release_end) {
            target->release_prefill_plans();
            if (draft) draft->release_prefill_plans();
        }
    }
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    dual_guard.finish();
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && draft && drafter && drafter->architecture.dflash2() && limit > 1 && !kv_ssd) {
        trim_expert_workspace();
        const int end = std::min(o.context, prompt + limit);
        target->set_decode_window_hint(end);
        draft->set_decode_window_hint(end);
        // Plans are built and cached by Runner::run only when their shape is used.
    }
#endif
    return next;
}

} // namespace qwenedge
