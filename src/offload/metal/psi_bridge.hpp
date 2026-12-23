#pragma once
#include "backend/cpu/cpu_pool.hpp"
#include "backend/metal/psi_metal.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace qwenedge::native::metal {

// Host-RAM-only (0 Metal bytes) GGML Q8_0 PsiBridgeV4.2 inference engine using
// ARM NEON ggml_vec_dot_q8_0_q8_0 across MetalExperts::pool (12 threads).
class PsiBridgeV3 {
  public:
    static constexpr int kLayers = 39;      // L1..L39
    static constexpr int kExperts = 256;
    static constexpr int kOutDim = kLayers * kExperts; // 9984
    static constexpr int kHidden = 2048;
    static constexpr int kMaxRows = 8;
    static constexpr int kHorizons = 4;     // H in {1, 4, 16, 48}

    struct Q8Matrix {
        int rows = 0;
        int cols = 0;
        size_t row_bytes = 0;
        uint8_t *data = nullptr;

        ~Q8Matrix();
        Q8Matrix() = default;
        Q8Matrix(const Q8Matrix &) = delete;
        Q8Matrix &operator=(const Q8Matrix &) = delete;
        Q8Matrix(Q8Matrix &&o) noexcept;
        Q8Matrix &operator=(Q8Matrix &&o) noexcept;
        void alloc(int r, int c);
    };

  private:
    int d_bot_ = 576;
    int d_res_ = 288;
    int r_fut_ = 128;
    int n_horizons_ = 4;
    bool loaded_ = false;
    bool pf_ready_ = false;

    std::vector<float> pos_emb_;                 // [8, d_bot]
    std::vector<float> cal_a_, cal_b_;           // [39]
    std::vector<float> bias_fut_layer_;          // [4, 39]
    std::vector<float> fut_a_cur_, fut_a_ef_, fut_a_es_, fut_a_pf_, fut_a_mres_; // [4, 39]
    std::array<std::vector<float>, 7> in_norms_; // 7 x [2048]
    std::vector<float> ctx_norm_;                // [2048]
    std::vector<float> w_enc_bias_;              // [d_bot]
    std::vector<float> bot_norm_w_, bot_norm_b_; // [d_bot]
    std::vector<float> res1_fc1_b_, res1_norm_w_, res1_norm_b_, res1_fc2_b_;
    std::vector<float> res2_fc1_b_, res2_norm_w_, res2_norm_b_, res2_fc2_b_;
    std::vector<float> b_all_bias_;              // [9984]
    std::vector<float> w_fut_q_b_;               // [4 * r_fut]
    std::vector<float> fut_q_norm_w_, fut_q_norm_b_; // [r_fut]

    Q8Matrix w_enc_;                             // [d_bot, 14336]
    Q8Matrix w_ctx_;                             // [d_bot, 2048]
    Q8Matrix w_hist_down_, w_hist_up_;           // [64, 9984], [d_bot, 64]
    Q8Matrix w_mres_down_, w_mres_up_;           // [64, 9984], [d_bot, 64]
    Q8Matrix w_pf_down_, w_pf_up_;               // [32, 9984], [d_bot, 32]
    Q8Matrix res1_fc1_, res1_fc2_;               // [d_res, d_bot], [d_bot, d_res]
    Q8Matrix res2_fc1_, res2_fc2_;               // [d_res, d_bot], [d_bot, d_res]
    Q8Matrix b_all_;                             // [9984, d_bot]
    Q8Matrix w_fut_q_;                           // [4 * r_fut, d_bot]
    Q8Matrix b_fut_basis_;                       // [9984, r_fut]

    // Precomputed prompt prefill context embedding [d_bot] (computed once after Prefill)
    std::vector<float> pf_ctx_emb_;

    // Reusable per-round scratch buffers (0 heap allocs during decode)
    std::vector<float> x_in_f32_;                // [8, 14336]
    std::vector<uint8_t> x_in_q8_;               // [8, 14336/32 * 34]
    std::vector<float> tmp_2048_;                // [2048]
    std::vector<uint8_t> tmp_q8_9984_;           // [9984/32 * 34]
    std::vector<uint8_t> tmp_q8_bot_;            // [8, d_bot/32 * 34]
    std::vector<uint8_t> tmp_q8_res_;            // [8, d_res/32 * 34]
    std::vector<uint8_t> tmp_q8_fut_;            // [4, r_fut/32 * 34]
    std::vector<float> ctx_emb_;                 // [d_bot]
    std::vector<float> h_buf_;                   // [8, d_bot]
    std::vector<float> g_buf_;                   // [8, d_bot]
    std::vector<float> r_buf_;                   // [8, d_res]
    std::vector<float> s_hat_;                   // [8, 9984]
    std::vector<float> s_ctr_;                   // [8, 9984]
    std::vector<float> s_cal_;                   // [8, 9984]
    std::vector<float> p_row_;                   // [8, 9984]
    int last_n_rows_ = 0;

    static void quantize_row_q8(const float *src, uint8_t *dst, int cols);
    static void linear_q8_mt(CpuPool &pool, const Q8Matrix &w, const uint8_t *xq8, int n_rows,
                             const float *bias, float *out, bool add_to_out = false);
    static void linear_q8_st(const Q8Matrix &w, const uint8_t *xq8, const float *bias, float *out,
                             bool add_to_out = false);

  public:
    bool load(const std::string &path);
    bool loaded() const { return loaded_; }
    const float *s_cal() const { return s_cal_.data(); }
    const float *pf_ctx_emb() const { return pf_ctx_emb_.data(); }
    void export_metal_view(PsiMetalWeightsView &wv) const;
    static void fill_metal_raw_inputs(const ggml_tensor *emb_weight, std::span<const int> block_ids,
                                      int prev_tok, const float *const z_ptrs[5], float *dst_raw_in);

    // Computed once right after Prefill (0.00 ms/rnd during decode).
    void set_prefill_prior(const float *pf_prior_9984);

    // Stage 1: Compute per-position calibrated probs p_row[0..L-1] and exact incremental
    // expected cold misses m_hat_out[0..L-1] (marginal misses added by row j given rows < j).
    void prepare_round(CpuPool &pool, const ggml_tensor *emb_weight,
                       std::span<const int> block_ids, int prev_tok,
                       const float *const z_ptrs[5], const ggml_fp16_t *c_anchor,
                       const float *r_fast_9984, const float *m_res_9984,
                       float *m_hat_out);

    // Stage 2: Given final chosen live_rows (<= last_n_rows_), compute p_union[9984] and
    // 4-horizon Belady probabilities p_fut[4 * 9984] (H in {1, 4, 16, 48}).
    void finalize_round(CpuPool &pool, int live_rows,
                        const float *r_fast_9984, const float *r_slow_9984,
                        const float *pf_prior_9984, const float *m_res_9984,
                        float *p_union_out, float *p_fut_4x9984_out);
};

} // namespace qwenedge::native::metal
