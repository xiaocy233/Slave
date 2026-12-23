#pragma once
#include <cstddef>
#include <cstdint>

struct ggml_backend;

namespace qwenedge::native::metal {

struct PsiMetalWeightsView {
    int d_bot;      // 576
    int d_res;      // 288
    int r_fut;      // 128
    int n_horizons; // 4

    const uint8_t *w_enc;         // [576, 14336]
    const uint8_t *w_ctx;         // [576, 2048]
    const uint8_t *w_hist_down;   // [64, 9984]
    const uint8_t *w_hist_up;     // [576, 64]
    const uint8_t *w_mres_down;   // [64, 9984]
    const uint8_t *w_mres_up;     // [576, 64]
    const uint8_t *res1_fc1;      // [288, 576]
    const uint8_t *res1_fc2;      // [576, 288]
    const uint8_t *res2_fc1;      // [288, 576]
    const uint8_t *res2_fc2;      // [576, 288]
    const uint8_t *b_all;         // [9984, 576]
    const uint8_t *w_fut_q;       // [512, 576]
    const uint8_t *b_fut_basis;   // [9984, 128]

    const float *in_norms[7];     // 7 x [2048]
    const float *ctx_norm;        // [2048]
    const float *pos_emb;         // [8, 576]
    const float *w_enc_bias;      // [576]
    const float *bot_norm_w;      // [576]
    const float *bot_norm_b;      // [576]
    const float *res1_fc1_b;      // [288]
    const float *res1_norm_w;     // [288]
    const float *res1_norm_b;     // [288]
    const float *res1_fc2_b;      // [576]
    const float *res2_fc1_b;      // [288]
    const float *res2_norm_w;     // [288]
    const float *res2_norm_b;     // [288]
    const float *res2_fc2_b;      // [576]
    const float *b_all_bias;      // [9984]
    const float *cal_a;           // [39]
    const float *cal_b;           // [39]
    const float *w_fut_q_b;       // [512]
    const float *fut_q_norm_w;    // [128]
    const float *fut_q_norm_b;    // [128]
    const float *bias_fut_layer;  // [4, 39]
    const float *fut_a_cur;       // [4, 39]
    const float *fut_a_ef;        // [4, 39]
    const float *fut_a_es;        // [4, 39]
    const float *fut_a_pf;        // [4, 39]
    const float *fut_a_mres;      // [4, 39]
};

struct PsiMetalEngineOpaque;

PsiMetalEngineOpaque *sm_psi_metal_create(struct ggml_backend *gpu, const PsiMetalWeightsView &wv);
void sm_psi_metal_free(PsiMetalEngineOpaque *eng);
void sm_psi_metal_set_static_prior(PsiMetalEngineOpaque *eng, const float *pf_ctx_emb_576, const float *pf_prior_9984);

float    *sm_psi_metal_raw_in_ptr(PsiMetalEngineOpaque *eng);
uint16_t *sm_psi_metal_c_anc_ptr(PsiMetalEngineOpaque *eng);
float    *sm_psi_metal_s_cal_ptr(PsiMetalEngineOpaque *eng);
float    *sm_psi_metal_p_fut_ptr(PsiMetalEngineOpaque *eng);

bool sm_psi_metal_submit(PsiMetalEngineOpaque *eng, int n_rows, bool has_c_anc,
                         const float *r_fast_9984, const float *r_slow_9984, const float *m_res_9984);
bool sm_psi_metal_wait(PsiMetalEngineOpaque *eng);
bool sm_psi_metal_has_inflight(PsiMetalEngineOpaque *eng);
bool sm_psi_metal_run(PsiMetalEngineOpaque *eng, int n_rows, bool has_c_anc,
                      const float *r_fast_9984, const float *r_slow_9984, const float *m_res_9984);

} // namespace qwenedge::native::metal
