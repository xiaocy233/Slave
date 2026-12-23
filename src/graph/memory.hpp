#pragma once
#include "model/model.hpp"
#include "model/kv_format.hpp"
#include "qwenedge/inference.h"
#include "offload/experts.hpp"
#include "offload/kv_ssd.hpp"
#include "execution_limits.hpp"
#include "dflash_tree.hpp"
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/sampling.hpp"
#endif
#include <array>
#include <future>
#include <span>

namespace qwenedge::native {

struct LayerState {
    Tensor *k = nullptr, *v = nullptr, *conv = nullptr, *recurrent = nullptr, *feature = nullptr;
    Tensor *ple = nullptr, *index_keys = nullptr, *pooled_index_keys = nullptr;
    Tensor *tree_index_keys = nullptr;
    Tensor *qsa_scales = nullptr;
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    Tensor *updates = nullptr;
#endif
#ifdef QWENEDGE_HAS_CUDA
    QsaKvFormat kv_format = QsaKvFormat::F16;
    bool uses_mapped_kv = false;
    void *k_mapped_host = nullptr, *k_mapped_dev = nullptr;
    void *v_mapped_host = nullptr, *v_mapped_dev = nullptr;
    size_t mapped_kv_bytes = 0;
    size_t mapped_k_bytes = 0, mapped_v_bytes = 0;
    Tensor *k_gpu_hot = nullptr, *v_gpu_hot = nullptr;
    int gpu_hot_cells = 0;
#endif
};

// K/V payload budgets are shared by the target and proposal runners.
// Plan once for the requested context so growth cannot move live cache rows.
struct KvBudget {
    int gpu_mb, host_mb;
    size_t gpu_bytes = 0, host_bytes = 0;
    int gpu_layers = 0, host_layers = 0;
    static int remaining(int limit, size_t used) {
        if (limit < 0) return limit; // preserve QWENEDGE_KV_BUDGET_AUTO (-2) and UNLIMITED (-1)
        const size_t cap = size_t(limit) << 20;
        return cap > used ? int((cap - used) >> 20) : 0;
    }
    std::vector<uint8_t> plan(const Weights &, int context, bool gpu, bool force_host,
                              const qwenedge_callbacks &, bool draft, bool tree, bool ssd, QsaKvFormat);
};

struct Memory;
// Consumed at construction only. Spans borrow session-owned storage and
// the draft's source points at the target memory for its whole lifetime.
struct RunnerConfig {
    int capacity;
    int prefill_rows;
    int width = 0;
    bool growing = false;
    bool measure_only = false;
    bool host_kv = false;
    std::span<const uint8_t> host_layers{};
    std::shared_ptr<QsaSsdStore> kv_ssd{};
    QsaKvFormat kv_format = QsaKvFormat::F16;
    int kv_gpu_mb = QWENEDGE_KV_BUDGET_AUTO;
    int kv_host_mb = QWENEDGE_KV_BUDGET_AUTO;
    int kv_gpu_hot_mb = -1;
    std::span<const int> taps{};
    bool capture_final = false;
    bool capture_decode = false;
    bool capture_psi = false;
    bool capture_hc_mean = false;
    bool tree_verification = false;
    const Memory *source = nullptr;
    Experts *experts = nullptr;
};

struct Memory {
    Arena fast_arena, host_arena, feature_arena;
    Buffer fast_buffer, host_buffer, feature_buffer;
    std::vector<int> feature_taps;
    int feature_hidden = 0, prefill_feature_rows = 0, cur_feature_rows = 0;
    size_t planned_fast_bytes = 0;
    std::shared_ptr<QsaSsdStore> kv_ssd;
    std::vector<LayerState> layers;
    std::vector<int> token_history;
#ifdef QWENEDGE_HAS_METAL
    // Fixed for the lifetime of the target runner. Storage and synchronization
    // live in kv_ssd only when the target actually has an archive.
    struct MetalBatch {
        int chunk_rows = 0, group_rows = 0;
        // Layer-major scheduling is independent of the FP16 graph's kernel
        // selection. In particular, a Q8 group must not change verification.
        bool fp16_kernels = false;
        bool active() const { return chunk_rows > 0; }
        bool grouped_q8() const { return active() && !fp16_kernels; }
    } metal_batch;
    // One host embedding batch for the next Metal prefill group.
    std::vector<int> embedding_tokens;
    std::future<std::vector<char>> pending_embeddings;
    struct PackedPle {
        const Tensor *table = nullptr;
        std::vector<int> rows;
        std::vector<uint8_t> data;
    } prefetched_ple;
#endif
    // Only the target runner exports logits. Draft heads still return proposals.
    bool sample_target = false;
    bool capture_hc_mean = false;
    std::vector<float> logits;
    Tensor *final_hidden = nullptr, *pending = nullptr, *chain = nullptr;
    Tensor *psi_c_anchor = nullptr;
    std::array<Tensor *, 5> psi_z{};
    Tensor *proposal_tiles = nullptr;
    Tensor *proposal_tile_ema = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    Tensor *tree_tile_peaks = nullptr;
    DeviceSampler *sampler = nullptr;
#endif
    int capacity, slots;
    // Tree verification writes raw GDN tapes that must be folded before chunked Prefill.
    bool tree_tape;
    DFlashTreeRequest tree_request{};
    DFlashTreeLayout tree_result{};
#if defined(QWENEDGE_HAS_METAL) || defined(QWENEDGE_HAS_CUDA)
    Tensor *update_control = nullptr;
    int update_rows = 0, read_half = 0;
#endif
#ifdef QWENEDGE_HAS_CUDA
    float live_slope_ratio = 0.050f;
    float live_acc_scale = 1.0f;
    Buffer ple_staging[2];
    size_t ple_staging_bytes[2] = {0, 0};
    int ple_staging_slot = 0;
    struct CudaPrefetchedPle {
        const Tensor *table = nullptr;
        std::vector<int> rows;
        int slot = 0;
        size_t bytes = 0;
    } cuda_prefetched_ple;
#endif
    Memory(Devices &, const Weights &, const Shape &, const qwenedge_callbacks &, const RunnerConfig &);
    ~Memory();
    Memory(const Memory &) = delete;
    Memory &operator=(const Memory &) = delete;
    void copy_to(Memory &, int live_positions) const;
    bool resize_features(Devices &, int new_rows);
    void reset();
};

} // namespace qwenedge::native
