#include "plan.hpp"
#include "runner.hpp"
#include "dflash_ops.hpp"
#include "dflash_policy.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/replay.h"
#include "backend/metal/operators.hpp"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/round.hpp"
#include "offload/kv_ssd.hpp"
#include "backend/cuda/tree.hpp"
#include "ggml-cuda.h"
#endif
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cstring>
#include <numeric>

namespace qwenedge::native {

#ifdef QWENEDGE_HAS_METAL
bool Plan::prepare_replay() {
    if (!indirect)
        return false;
    sm_plan_bind(indirect.get(), true);
    struct Unbind {
        ~Unbind() { sm_plan_bind(nullptr, false); }
    } unbind;
    if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS ||
        !sm_plan_ready(indirect.get())) {
        indirect.reset();
        return false;
    }
    return true;
}
#endif
void Plan::fill_round_control(int *dst, int pos, int back, std::span<const int> tokens) const {
    for (int j = 0; j < n; ++j) dst[j] = pos + j;
    std::copy_n(tokens.data(), n, dst + n);
    dst[2 * n] = back;
#ifdef QWENEDGE_HAS_CUDA
    if (record_control) {
        dst[2 * n + 1] = mem.update_rows;
        dst[2 * n + 2] = mem.read_half;
        dst[2 * n + 3] = back;
    }
    if (tree_verification) {
        std::memcpy(dst + 2 * n + 4, mem.tree_result.rows, n * sizeof(DFlashTreeRow));
        for (int j = 0; j < n; ++j) {
            dst[j] = pos + mem.tree_result.rows[j].depth;
            dst[4 * n + 4 + j] = pos + j;
        }
    }
    if (ple_prev) {
        const int off = int(ple_prev->view_offs / sizeof(int));
        for (int j = 0; j < 8; ++j) {
            const int bp = pos - 1 - j;
            dst[off + j] = (bp >= 0 && bp < int(mem.token_history.size())) ? mem.token_history[bp] : s.eos;
        }
    }
    if (live_rule_control) {
        const int off = int(live_rule_control->view_offs / sizeof(int));
        std::memcpy(dst + off + 0, &mem.live_slope_ratio, sizeof(float));
        std::memcpy(dst + off + 1, &mem.live_acc_scale, sizeof(float));
    }
#endif
}
static void gather_embeddings(const Tensor *source, std::span<const int> tokens, std::vector<char> &values,
                              int32_t *indices = nullptr) {
    const size_t stride = source->nb[1];
    values.resize(tokens.size()*stride);
    for (size_t j = 0; j < tokens.size(); ++j) {
        if (tokens[j] < 0 || tokens[j] >= source->ne[1])
            throw std::runtime_error("Host embedding token out of range");
        std::memcpy(values.data()+j*stride, static_cast<const char *>(source->data)+size_t(tokens[j])*stride, stride);
        if (indices) indices[j] = int32_t(j);
    }
}
void Runner::prefetch_inputs(int pos, std::span<const int> tokens) {
    advise_ple(pos, tokens);
#ifdef QWENEDGE_HAS_METAL
    auto *table = target.host_token_embedding;
    if (memory.metal_batch.active() && table && ggml_is_contiguous(table) && tokens.size() >= 256) {
        memory.embedding_tokens.assign(tokens.begin(), tokens.end());
        memory.pending_embeddings = std::async(std::launch::async, [table, batch = memory.embedding_tokens] {
            std::vector<char> values;
            gather_embeddings(table, batch, values);
            return values;
        });
    }
#endif
}
std::vector<int> Plan::run(int pos, int back, std::span<const int> tokens, std::vector<float> *scores,
                           const std::function<void()> &after_hash, int seed_offset) {

    if (split)
        split->prepare();
    struct QsaMailboxGuard {
        QsaSsdStore *ssd = nullptr;
        QsaMailboxGuard(QsaSsdStore *s) : ssd(s) {
            if (ssd) ssd->prepare_mailbox();
        }
        void finish() {
            if (ssd) {
                auto *s = ssd;
                ssd = nullptr;
                s->finish_mailbox();
            }
        }
        ~QsaMailboxGuard() {
            if (ssd) {
                try { ssd->finish_mailbox(); } catch (...) {}
            }
        }
    };
    const bool use_qsa_mb = mem.kv_ssd && !mem.host_buffer &&
                            pass != Pass::Prefill && pass != Pass::WarmPrefill &&
                            n <= kQsaMaxDecodeRows;
    QsaMailboxGuard qsa_mb(use_qsa_mb ? mem.kv_ssd.get() : nullptr);

    if (embedding_rows) {
        if (tokens.size()!=size_t(n)) throw std::runtime_error("Host embedding token count mismatch");
        bool prefetched = false;
#ifdef QWENEDGE_HAS_METAL
        const bool streamed = pass == Pass::Prefill && mem.metal_batch.active();
        if (streamed && mem.pending_embeddings.valid()) {
            auto values = mem.pending_embeddings.get();
            if (std::equal(tokens.begin(), tokens.end(), mem.embedding_tokens.begin(), mem.embedding_tokens.end()) &&
                values.size() == ggml_nbytes(embedding_rows)) {
                embedding_values = std::move(values);
                std::iota(position_values.begin(), position_values.begin()+n, 0);
                prefetched = true;
            }
            mem.embedding_tokens.clear();
        }
#endif
        if (!prefetched) gather_embeddings(embedding_source, tokens, embedding_values, position_values.data());
        ggml_backend_tensor_set(embedding_rows,embedding_values.data(),0,embedding_values.size());
#ifdef QWENEDGE_HAS_METAL
        // The upload above is synchronous. Free this group before scheduling
        // the next one, even when the prefill plan stays cached.
        if (streamed) std::vector<char>().swap(embedding_values);
#endif
        ggml_backend_tensor_set(embedding_indices,position_values.data(),0,size_t(n)*sizeof(int));
    }
#ifdef QWENEDGE_HAS_CUDA
    if (sampling_control)
        ggml_backend_tensor_set(sampling_control, &mem.sampler->input, 0, sizeof(SampleInput));
#endif
    if (tree_config) {
        auto request = mem.tree_request;
        const int vocabulary = model.dflash_vocab_size();
        auto &p = request.selector;
        p.vocabulary = vocabulary;
#ifdef QWENEDGE_HAS_METAL
        p.shards = sm_dflash_selector_shards();
#else
        p.shards = 32;
#endif
        p.leading = dflash_subset ? DFlashVocabulary::leading : vocabulary;
        p.trailing = dflash_subset ? DFlashVocabulary::trailing : vocabulary;
        p.columns = p.stride = p.leading + vocabulary - p.trailing;
        if (picks && picks->view_src && picks->view_src->src[0] && picks->view_src->src[5]) {
            p.columns = p.stride = uint32_t(picks->view_src->src[0]->ne[0]);
            p.leading = p.columns;
            p.trailing = vocabulary;
        }
        p.anchor = uint32_t(tokens.front());
        request.tree.anchor = p.anchor;
        request.tree.softcap = model.real(model.architecture.key("logit_softcap"), 0);
        ggml_backend_tensor_set(tree_config, &request, 0, sizeof(request));
    }
    if (tree_rows && !tree_rows->view_src) {
        ggml_backend_tensor_set(tree_rows, mem.tree_result.rows, 0, n * sizeof(DFlashTreeRow));
        if (physical_positions->buffer) {
            std::vector<int> physical(n); std::iota(physical.begin(), physical.end(), pos);
            ggml_backend_tensor_set(physical_positions, physical.data(), 0, n * sizeof(int));
        }
    }
    if (tree_commit_control) {
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
        if (tree_commit_table && !tree_commit_descriptors.empty()) {
            ggml_backend_tensor_set(tree_commit_table, tree_commit_descriptors.data(), 0,
                                    tree_commit_descriptors.size() * sizeof(uint32_t));
#ifdef QWENEDGE_HAS_CUDA
            // Each cached plan owns its input allocation, including the table.
            tree_commit_descriptors.clear();
#endif
        }
        std::array<int, 4 + 2 * 8> values{pos, int(mem.tree_result.size), n, mem.read_half};
        std::copy(tokens.begin(), tokens.end(), values.begin() + 4);
#ifdef QWENEDGE_HAS_CUDA
        // Commit metadata, the path and its logical positions travel together.
        std::iota(values.begin() + 4 + n, values.begin() + 4 + 2 * n, pos);
#endif
        ggml_backend_tensor_set(tree_commit_control, values.data(), 0, ggml_nbytes(tree_commit_control));
#endif
    }
#ifdef QWENEDGE_HAS_CUDA
    const bool pre_upload_pos_ids = devices.gpu && pass == Pass::Prefill && !control && !transfer_buffer && !tree_verification;
    if (pre_upload_pos_ids) {
        if (positions->buffer && (!tree_commit_control || positions->view_src != tree_commit_control)) {
            for (int j = 0; j < n; ++j) position_values[j] = pos + j;
            ggml_backend_tensor_set(positions, position_values.data(), 0, n * sizeof(int));
        }
        if (ids && ids->buffer)
            ggml_backend_tensor_set(ids, tokens.data(), 0, n * sizeof(int));
    }
#else
    constexpr bool pre_upload_pos_ids = false;
#endif
    if (hash_rows || ple_input || (tree_verification && ple_graph_lookup)) hash(pos, tokens, after_hash);
    else if (after_hash) after_hash();
    if (transfer_buffer) {
        const int control_count = int(ggml_nelements(control));
        int *host = static_cast<int *>(ggml_backend_buffer_get_base(transfer_buffer.get()));
        fill_round_control(host, pos, back, tokens);
        auto gpu = devices.fast();
        ggml_backend_tensor_set_async(gpu, control, host, 0, control_count * sizeof(int));
#ifdef QWENEDGE_HAS_CUDA
        std::future<void> ple_async;
        if (ple_graph_lookup && ple_needs_async_service(*ple_graph_lookup))
            ple_async = std::async(std::launch::async, [this] { service_ple_lookup(*ple_graph_lookup); });
#endif
        if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS) {
#ifdef QWENEDGE_HAS_CUDA
            if (ple_async.valid()) ple_async.wait();
#endif
            throw std::runtime_error("Native graph execution failed");
        }
        const size_t count = ggml_nelements(picks);
        int *result = host + control_count;
        ggml_backend_tensor_get_async(gpu, picks, result, 0, count * sizeof(int));
#ifdef QWENEDGE_HAS_CUDA
        if (ple_async.valid()) ple_async.get();
        else if (ple_graph_lookup) service_ple_lookup(*ple_graph_lookup);
#endif
        ggml_backend_synchronize(gpu);
#ifdef QWENEDGE_HAS_CUDA
        if (ple_graph_lookup) check_ple_lookup(*ple_graph_lookup);
#endif
        qsa_mb.finish();
        if (split) split->check();
#ifdef QWENEDGE_HAS_CUDA
        if (ple_prev && !ple_graph_lookup && !mem.token_history.empty() && pos >= 0 && pos + n <= int(mem.token_history.size())) {
            mem.token_history[pos] = tokens[0];
            if (draft_ids && int(count) >= n - 1) {
                std::copy_n(result, n - 1, mem.token_history.begin() + pos + 1);
            } else {
                std::copy_n(tokens.data(), n, mem.token_history.begin() + pos);
            }
        }
#endif
        return {result, result + count};
    }
    if (control) {
        fill_round_control(position_values.data(), pos, back, tokens);
        if (tree_verification)
            for (int j = 0; j < n; ++j) position_values[j] = pos + mem.tree_result.rows[j].depth;
        ggml_backend_tensor_set(control, position_values.data(), 0, position_values.size() * sizeof(int));
    } else if (!pre_upload_pos_ids && positions->buffer && (!tree_commit_control || positions->view_src != tree_commit_control)) {
        for (int j = 0; j < n; ++j) position_values[j] = pos + j;
        ggml_backend_tensor_set(positions, position_values.data(), 0, n * sizeof(int));
    }
    if (!pre_upload_pos_ids && ids && ids->buffer && !control)
        ggml_backend_tensor_set(ids, tokens.data(), 0, n * sizeof(int));
    if (seed_rows && seed_rows->buffer) {
        for (int j = 0; j < n; ++j) position_values[j] = seed_offset + j;
        ggml_backend_tensor_set(seed_rows, position_values.data(), 0, n * sizeof(int));
    }
    if (snapshot && !control)
        ggml_backend_tensor_set(snapshot, &back, 0, sizeof(int));
    for (auto *dest : {mask, swa_mask}) {
        if (control || !dest || !dest->buffer || !(dest->flags & GGML_TENSOR_FLAG_INPUT))
            continue;
        for (int j = 0; j < n; ++j) {
            auto *row = mask_values.data() + size_t(j) * window;
            int first = dest == swa_mask && s.window > 0 ? std::max(0, pos + j + 1 - s.window) : 0;
            int last = pass == Pass::Propose || pass == Pass::ProposeScored ? pos + n : pos + j + 1;
            std::fill(row, row + first, ggml_fp16_t(0xfc00));
            std::fill(row + first, row + last, ggml_fp16_t(0));
            std::fill(row + last, row + window, ggml_fp16_t(0xfc00));
        }
        ggml_backend_tensor_set(dest, mask_values.data(), 0,
                                mask_values.size() * sizeof(mask_values[0]));
    }
#ifdef QWENEDGE_HAS_METAL
    if (mem.update_control) {
        const int values[] = {mem.update_rows, mem.read_half, back};
        ggml_backend_tensor_set(mem.update_control, values, 0, sizeof(values));
    }

    if (continuation) {
        const int zero[3]{};
        ggml_backend_tensor_set(continuation, zero, 0, sizeof(zero));
    }
    if (indirect && !sm_plan_ready(indirect.get()))
        prepare_replay();
    replayed = sm_plan_ready(indirect.get());
    sm_plan_bind(indirect.get(), false);
    struct Unbind {
        ~Unbind() { sm_plan_bind(nullptr, false); }
    } unbind;
#endif
#ifdef QWENEDGE_HAS_CUDA
    qsa_cuda_set_prefill_max_pos(pass == Pass::Prefill ? (pos + n - 1) : 0);
    if (continuation) {
        const int zero[3]{};
        ggml_backend_tensor_set(continuation, zero, 0, sizeof(zero));
    }
    if (ple_graph_lookup) {
        std::future<void> ple_async;
        if (ple_needs_async_service(*ple_graph_lookup))
            ple_async = std::async(std::launch::async, [this] { service_ple_lookup(*ple_graph_lookup); });
        if (ggml_backend_sched_graph_compute_async(sched, graph) != GGML_STATUS_SUCCESS) {
            if (ple_async.valid()) ple_async.wait();
            throw std::runtime_error("Native graph execution failed");
        }
        if (ple_async.valid()) ple_async.get();
        else service_ple_lookup(*ple_graph_lookup);
        ggml_backend_sched_synchronize(sched);
        check_ple_lookup(*ple_graph_lookup);
    } else
#endif
    {
        // DFlash's committed-context update has the MTP seed's queue ordering:
        // the next proposal consumes its writes on this same backend.
        const bool async_seed = (pass == Pass::MtpSeed || (pass == Pass::Inject && model.architecture.dflash2()) ||
                                 pass == Pass::CommitTree) &&
                                n <= 8 && !picks && !confidence && !split && devices.gpu;
#ifdef QWENEDGE_HAS_METAL
        if (kv_event || kv_direct)
            mem.kv_ssd->start_metal(pos, n, kv_banks[0], kv_banks[1], kv_selection_width,
                                    pass == Pass::Verify, kv_grouped, kv_scale_banks[0], kv_scale_banks[1]);
#endif
        const bool kick_psi = (pass == Pass::Verify && n <= 8 && split && split->has_psi_bridge() && !async_seed);
        ggml_status status;
        if (kick_psi) {
            status = ggml_backend_sched_graph_compute_async(sched, graph);
            if (kick_psi) split->psi_kick_async();
            if (status == GGML_STATUS_SUCCESS && !async_seed)
                ggml_backend_sched_synchronize(sched);
        } else {
            status = async_seed ? ggml_backend_sched_graph_compute_async(sched, graph)
                                : ggml_backend_sched_graph_compute(sched, graph);
        }
#ifdef QWENEDGE_HAS_METAL
        if (kv_event)
            mem.kv_ssd->finish_metal(status != GGML_STATUS_SUCCESS || sm_backend_failed(devices.fast()));
#endif
        if (status != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Native graph execution failed");
    }
#ifdef QWENEDGE_HAS_METAL

    if (devices.gpu && sm_backend_failed(devices.fast()))
        throw std::runtime_error("Metal command buffer failed; check the device working set and backend log");
    if (mem.update_control) {
        // A prefill materializes its final state. Verification writes records to the inactive half.
        mem.update_rows = pass == Pass::Verify ? n : 0;
        if (mem.update_rows) mem.read_half ^= 1;
    }
#endif
    qsa_mb.finish();
    if (split) split->check();
    std::vector<int> result;
    if (scores && confidence && picks->view_src && picks->view_src == confidence->view_src) {
        const size_t count = ggml_nelements(picks);
        result.resize(2 * count);
        ggml_backend_tensor_get(picks->view_src, result.data(), 0, result.size() * sizeof(int));
        scores->resize(count);
        std::memcpy(scores->data(), result.data() + count, count * sizeof(float));
        result.resize(count);
        return result;
    }
    if (picks && mem.sample_target && picks->type != GGML_TYPE_I32) {
        if (picks->type != GGML_TYPE_F32 || !ggml_is_contiguous(picks) ||
            picks->ne[0] != target.output_weight()->ne[1])
            throw std::runtime_error("Expected contiguous full-vocabulary target logits");
        mem.logits.resize(ggml_nelements(picks));
        ggml_backend_tensor_get(picks, mem.logits.data(), 0, ggml_nbytes(picks));
        return std::vector<int>(picks->ne[1], -1);
    }
    if (picks) {
        result.resize(ggml_nelements(picks));
        ggml_backend_tensor_get(picks, result.data(), 0, result.size() * sizeof(int));
    }
    if (scores && confidence) {
        scores->resize(ggml_nelements(confidence));
        ggml_backend_tensor_get(confidence, scores->data(), 0, scores->size() * sizeof(float));
    }
    return result;
}

} // namespace qwenedge::native
