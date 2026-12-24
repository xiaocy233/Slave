#include "experts.hpp"
#include "../nvme_fence.hpp"
#include <algorithm>
#include <chrono>
#include <arm_neon.h>
#include <cmath>
#include <cstring>
#include <pthread.h>

namespace qwenedge::native::metal {

namespace {
static inline float sigmoid_f(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float32x4_t fast_sigmoid_neon(float32x4_t x) {
    const float32x4_t nx = vmaxq_f32(vdupq_n_f32(-20.0f), vminq_f32(vdupq_n_f32(20.0f), vnegq_f32(x)));
    const float32x4_t log2e = vdupq_n_f32(1.44269504089f);
    const float32x4_t ln2 = vdupq_n_f32(0.69314718056f);
    const float32x4_t t = vmulq_f32(nx, log2e);
    const float32x4_t kf = vrndnq_f32(t);
    const int32x4_t ki = vcvtq_s32_f32(kf);
    const float32x4_t r = vmlsq_f32(nx, kf, ln2);
    float32x4_t p = vmlaq_f32(vdupq_n_f32(0.16666667f), r, vdupq_n_f32(0.04166667f));
    p = vmlaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vmlaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vmlaq_f32(vdupq_n_f32(1.0f), r, p);
    const int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    const float32x4_t exp_nx = vmulq_f32(p, vreinterpretq_f32_s32(pow2_bits));
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), exp_nx));
}
} // namespace


bool MetalExperts::load_psi_bridge(const std::string &path) {
    if (path.empty()) return false;
    auto b = std::make_unique<PsiBridgeV3>();
    if (!b->load(path)) return false;
    psi_bridge = std::move(b);
    psi_r_fast.assign(PsiBridgeV3::kOutDim, 0.0f);
    psi_r_slow.assign(PsiBridgeV3::kOutDim, 0.0f);
    psi_pf_prior.assign(PsiBridgeV3::kOutDim, 0.0f);
    psi_m_res.assign(PsiBridgeV3::kOutDim, 0.0f);
    psi_p_union.assign(PsiBridgeV3::kOutDim, 0.0f);
    psi_p_fut.assign(size_t(PsiBridgeV3::kHorizons) * PsiBridgeV3::kOutDim, 0.0f);
    psi_s_final.assign(size_t(8) * PsiBridgeV3::kOutDim, 0.0f);
    psi_cur_routed.assign(PsiBridgeV3::kOutDim, 0);
    psi_pf_initialized = false;
    psi_round_valid.store(false, std::memory_order_release);
    psi_round_gen.store(1, std::memory_order_release);
    tok_sketch.reset();
    init_psi_calibrator();
    return true;
}

void MetalExperts::rebuild_psi_cal_rates() noexcept {
    struct Block {
        float hit;
        float tot;
        int l;
        int r;
    };
    Block stk[10];
    int top_b = 0;
    for (int b = 0; b < 10; ++b) {
        stk[top_b++] = {psi_cal_hit[b], psi_cal_tot[b], b, b};
        while (top_b >= 2 &&
               stk[top_b - 2].hit * stk[top_b - 1].tot > stk[top_b - 1].hit * stk[top_b - 2].tot) {
            stk[top_b - 2].hit += stk[top_b - 1].hit;
            stk[top_b - 2].tot += stk[top_b - 1].tot;
            stk[top_b - 2].r = stk[top_b - 1].r;
            --top_b;
        }
    }
    for (int k = 0; k < top_b; ++k) {
        const float rate = std::clamp(stk[k].hit / std::max(1e-4f, stk[k].tot), 0.0f, 1.0f);
        for (int b = stk[k].l; b <= stk[k].r; ++b) psi_cal_rate[b] = rate;
    }
    float num = 0.0f, den = 0.0f;
    for (int b = 1; b < 10; ++b) {
        const float c = (float(b) + 0.5f) * 0.1f;
        num += psi_cal_hit[b];
        den += psi_cal_tot[b] * c;
    }
    const float alpha_lin = std::clamp(num / std::max(1e-4f, den), 0.10f, 2.00f);
    for (int b = 0; b < 10; ++b) {
        const float c = (float(b) + 0.5f) * 0.1f;
        const float lin = std::clamp(alpha_lin * c, 0.0f, 1.0f);
        psi_cal_rate[b] = 0.85f * psi_cal_rate[b] + 0.15f * lin;
    }
}

void MetalExperts::init_psi_calibrator() noexcept {
    for (int b = 0; b < 10; ++b) {
        const float center = (float(b) + 0.5f) * 0.1f;
        const float prior_rate = 0.50f * center;
        psi_cal_tot[b] = 6.0f;
        psi_cal_hit[b] = 6.0f * prior_rate;
        psi_cal_rate[b] = prior_rate;
    }
    psi_cal_armed = false;
    psi_io_prior_seeded = false;
    int dyn_slots = 0, dyn_cap = 0;
    for (const auto &lp : layers) {
        if (lp && lp->dynamic_cache && total > 0) {
            dyn_slots += lp->slots_count;
            dyn_cap += total;
        }
    }
    ema_urgent_layer_prob = (dyn_cap > 0)
        ? std::clamp(1.0f - float(dyn_slots) / float(dyn_cap), 0.05f, 0.95f)
        : 0.50f;
    ema_dem_us = 500.0f;
    ema_dem_cnt = 1.0f;
    ema_pref_wait_us = 0.0f;
    ema_pref_cnt = 2.0f;
}

void MetalExperts::edf_notify_layer_progress() {}
void MetalExperts::edf_pause_and_drain() {}
void MetalExperts::edf_worker_loop() {}

void MetalExperts::psi_wait_idle() {
    std::unique_lock lock(psi_mtx);
    psi_cv.wait(lock, [this] { return !psi_pending && !psi_busy; });
}

void MetalExperts::ensure_psi_metal() {
    if (psi_metal_eng || !psi_bridge || !psi_bridge->loaded() || !saved_gpu) return;
    PsiMetalWeightsView wv{};
    psi_bridge->export_metal_view(wv);
    psi_metal_eng = sm_psi_metal_create(saved_gpu, wv);
    if (psi_metal_eng && psi_pf_initialized) {
        sm_psi_metal_set_static_prior(psi_metal_eng, psi_bridge->pf_ctx_emb(), psi_pf_prior.data());
    }
}

void MetalExperts::release_psi_metal() {
    if (psi_metal_eng) {
        sm_psi_metal_free(psi_metal_eng);
        psi_metal_eng = nullptr;
    }
}

void MetalExperts::edf_shutdown() {
    release_psi_metal();
    if (psi_worker.joinable()) {
        {
            std::lock_guard lock(psi_mtx);
            psi_stopping = true;
        }
        psi_cv.notify_all();
        psi_worker.join();
    }
    psi_pool.reset();
}

void MetalExperts::psi_worker_loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        std::unique_lock lock(psi_mtx);
        psi_cv.wait(lock, [this] { return psi_pending || psi_stopping; });
        if (psi_stopping && !psi_pending) return;
        psi_pending = false;
        psi_busy = true;
        const Tensor *emb_w = psi_req_emb;
        std::array<int, 8> blk = psi_req_block;
        const int live = psi_req_live;
        const int prev_tok = psi_req_prev_tok;
        std::array<const float *, 5> zp = psi_req_z;
        const ggml_fp16_t *c_anc = psi_req_c_anc;
        const std::array<int, 4> htail = psi_req_hist_tail;
        lock.unlock();

        psi_bridge->prepare_round(*psi_pool, emb_w, std::span<const int>(blk.data(), size_t(live)),
                                  prev_tok, zp.data(), c_anc,
                                  psi_r_fast.data(), psi_m_res.data(), nullptr);
        psi_bridge->finalize_round(*psi_pool, live,
                                   psi_r_fast.data(), psi_r_slow.data(),
                                   psi_pf_prior.data(), psi_m_res.data(),
                                   psi_p_union.data(), psi_p_fut.data());

        // Fuse All-Layer Token Routing Sketch + Online TTT-Bias into psi_p_union in parallel across psi_pool
        const size_t n_sc = size_t(live) * PsiBridgeV3::kOutDim;
        std::memcpy(psi_s_final.data(), psi_bridge->s_cal(), n_sc * sizeof(float));
        struct FuseCtx {
            MetalExperts *self;
            const int *blk;
            int live;
            int32_t hm1, hm2;
        } fctx{this, blk.data(), live, htail[3], htail[2]};
        psi_pool->run(size_t(PsiBridgeV3::kLayers), [](void *opaque, size_t l) {
            auto &c = *static_cast<FuseCtx *>(opaque);
            c.self->tok_sketch.apply_boost_tail(c.blk, c.live, c.hm1, c.hm2, c.self->psi_s_final.data(), int(l), int(l) + 1);
            c.self->apply_exact_tok_ring_boost(c.blk, c.live, c.self->psi_s_final.data(), int(l), int(l) + 1);
            const size_t base = l * PsiBridgeV3::kExperts;
            float *pu = c.self->psi_p_union.data() + base;
            for (int e = 0; e < PsiBridgeV3::kExperts; ++e) {
                float p_not = 1.0f;
                for (int j = 0; j < c.live; ++j) {
                    p_not *= (1.0f - sigmoid_f(c.self->psi_s_final[size_t(j) * PsiBridgeV3::kOutDim + base + size_t(e)]));
                }
                pu[e] = 1.0f - p_not;
            }
        }, &fctx);

        psi_round_gen.fetch_add(1, std::memory_order_acq_rel);
        psi_round_valid.store(true, std::memory_order_release);

        lock.lock();
        psi_busy = false;
        lock.unlock();
        psi_cv.notify_all();
    }
}

void MetalExperts::psi_eval_token_only_round(std::span<const int> block_tokens, int prev_tok,
                                             int pos, std::span<const int> history) {
    if (!psi_bridge || !psi_bridge->loaded() || block_tokens.empty()) {
        psi_invalidate_round();
        return;
    }
    if (psi_metal_eng && sm_psi_metal_has_inflight(psi_metal_eng)) {
        sm_psi_metal_wait(psi_metal_eng);
    }
    psi_wait_idle();

    if (!psi_pf_initialized) {
        std::fill(psi_pf_prior.begin(), psi_pf_prior.end(), 0.0f);
        for (int li = 0; li < PsiBridgeV3::kLayers && (li + 1) < int(layers.size()); ++li) {
            const auto &hits = layers[li + 1]->prefill_hits;
            if (int(hits.size()) < PsiBridgeV3::kExperts) continue;
            float mx = 1.0f;
            float lp[PsiBridgeV3::kExperts];
            for (int e = 0; e < PsiBridgeV3::kExperts; ++e) {
                lp[e] = std::log1p(float(hits[e]));
                if (lp[e] > mx) mx = lp[e];
            }
            const float inv = 1.0f / mx;
            float *dst = psi_pf_prior.data() + size_t(li) * PsiBridgeV3::kExperts;
            for (int e = 0; e < PsiBridgeV3::kExperts; ++e) dst[e] = lp[e] * inv;
        }
        psi_bridge->set_prefill_prior(psi_pf_prior.data());
        if (psi_metal_eng) {
            sm_psi_metal_set_static_prior(psi_metal_eng, psi_bridge->pf_ctx_emb(), psi_pf_prior.data());
        }
        psi_pf_initialized = true;
    }

    const int n = std::min<int>(int(block_tokens.size()), PsiBridgeV3::kMaxRows);
    for (int i = 0; i < n; ++i) psi_req_block[i] = block_tokens[i];
    psi_req_live = n;
    psi_req_prev_tok = prev_tok;
    psi_req_pos = pos;
    for (int k = 0; k < 4; ++k) {
        const int idx = pos - 4 + k;
        psi_req_hist_tail[k] = (idx >= 0 && idx < int(history.size())) ? history[idx] : -1;
    }

    // Calibrated base prior from TTT-Bias (r_fast, r_slow) + static document frequency prior
    const float32x4_t v_base = vdupq_n_f32(-4.05f);
    const float32x4_t v_wf   = vdupq_n_f32(1.15f);
    const float32x4_t v_ws   = vdupq_n_f32(0.55f);
    const float32x4_t v_wp   = vdupq_n_f32(0.45f);
    for (int i = 0; i < PsiBridgeV3::kOutDim; i += 4) {
        float32x4_t b = v_base;
        b = vfmaq_f32(b, v_wf, vld1q_f32(psi_r_fast.data() + i));
        b = vfmaq_f32(b, v_ws, vld1q_f32(psi_r_slow.data() + i));
        b = vfmaq_f32(b, v_wp, vld1q_f32(psi_pf_prior.data() + i));
        for (int r = 0; r < n; ++r) {
            vst1q_f32(psi_s_final.data() + size_t(r) * PsiBridgeV3::kOutDim + i, b);
        }
    }

    // Exact verbatim continuation tokens: apply N-gram TokSketch + 1.40x Exact 39-Layer TokRing boost!
    tok_sketch.apply_boost_tail(psi_req_block.data(), n, psi_req_hist_tail[3], psi_req_hist_tail[2],
                                psi_s_final.data(), 0, PsiBridgeV3::kLayers);
    apply_exact_tok_ring_boost(psi_req_block.data(), n, psi_s_final.data(), 0, PsiBridgeV3::kLayers, 1.40f);

    const float32x4_t v_one = vdupq_n_f32(1.0f);
    for (int i = 0; i < PsiBridgeV3::kOutDim; i += 4) {
        float32x4_t p_not = v_one;
        for (int r = 0; r < n; ++r) {
            const float32x4_t p = fast_sigmoid_neon(vld1q_f32(psi_s_final.data() + size_t(r) * PsiBridgeV3::kOutDim + i));
            p_not = vmulq_f32(p_not, vsubq_f32(v_one, p));
        }
        vst1q_f32(psi_p_union.data() + i, vsubq_f32(v_one, p_not));
    }
    psi_cal_armed = false;
    std::fill(psi_cur_routed.begin(), psi_cur_routed.end(), 0);
    psi_round_gen.fetch_add(1, std::memory_order_acq_rel);
    psi_round_valid.store(true, std::memory_order_release);
}


void MetalExperts::psi_launch_async(const Tensor *emb_weight, std::span<const int> live_tokens, int prev_tok,
                                    const float *const z_ptrs[5], const ggml_fp16_t *c_anchor,
                                    int pos, std::span<const int> history) {
    if (!psi_bridge || !psi_bridge->loaded() || !emb_weight || live_tokens.empty()) return;

    if (!psi_pf_initialized) {
        std::fill(psi_pf_prior.begin(), psi_pf_prior.end(), 0.0f);
        for (int li = 0; li < PsiBridgeV3::kLayers && (li + 1) < int(layers.size()); ++li) {
            const auto &hits = layers[li + 1]->prefill_hits;
            if (int(hits.size()) < PsiBridgeV3::kExperts) continue;
            float mx = 1.0f;
            float lp[PsiBridgeV3::kExperts];
            for (int e = 0; e < PsiBridgeV3::kExperts; ++e) {
                lp[e] = std::log1p(float(hits[e]));
                if (lp[e] > mx) mx = lp[e];
            }
            const float inv = 1.0f / mx;
            float *dst = psi_pf_prior.data() + size_t(li) * PsiBridgeV3::kExperts;
            for (int e = 0; e < PsiBridgeV3::kExperts; ++e) dst[e] = lp[e] * inv;
        }
        psi_bridge->set_prefill_prior(psi_pf_prior.data());
        if (psi_metal_eng) {
            sm_psi_metal_set_static_prior(psi_metal_eng, psi_bridge->pf_ctx_emb(), psi_pf_prior.data());
        }
        psi_pf_initialized = true;
    }

    for (int li = 0; li < PsiBridgeV3::kLayers && (li + 1) < int(layers.size()); ++li) {
        const auto &ly = *layers[li + 1];
        float *dst = psi_m_res.data() + size_t(li) * PsiBridgeV3::kExperts;
        for (int e = 0; e < PsiBridgeV3::kExperts; ++e)
            dst[e] = (ly.lookup[e] >= 0) ? 1.0f : 0.0f;
    }
    psi_cal_armed = true;

    const int n = std::min<int>(int(live_tokens.size()), PsiBridgeV3::kMaxRows);
    for (int i = 0; i < n; ++i) psi_req_block[i] = live_tokens[i];
    psi_req_live = n;
    psi_req_prev_tok = prev_tok;
    psi_req_pos = pos;
    for (int k = 0; k < 4; ++k) {
        const int idx = pos - 4 + k;
        psi_req_hist_tail[k] = (idx >= 0 && idx < int(history.size())) ? history[idx] : -1;
    }

    // Non-blocking GPU Metal Psi submission right after DFlash2: GPU runs 5 fused kernels in parallel
    // while CPU runs TokRing pre-L0 prefetch + Verify command-buffer encoding (0 critical-path bubble!).
    if (psi_metal_eng) {
        psi_round_valid.store(false, std::memory_order_release);
        float *raw_in = sm_psi_metal_raw_in_ptr(psi_metal_eng);
        PsiBridgeV3::fill_metal_raw_inputs(emb_weight, live_tokens.first(size_t(n)), prev_tok, z_ptrs, raw_in);
        if (c_anchor) {
            std::memcpy(sm_psi_metal_c_anc_ptr(psi_metal_eng), c_anchor, PsiBridgeV3::kHidden * sizeof(uint16_t));
        }
        if (sm_psi_metal_submit(psi_metal_eng, n, c_anchor != nullptr,
                                psi_r_fast.data(), psi_r_slow.data(), psi_m_res.data())) {
            psi_staged = false;
            psi_pending = false;
            return;
        }
    }

    if (!psi_worker.joinable()) {
        psi_pool = std::make_unique<CpuPool>(4, 0);
        psi_worker = std::thread([this] { psi_worker_loop(); });
    }
    psi_wait_idle();
    psi_round_valid.store(false, std::memory_order_release);
    {
        std::lock_guard lock(psi_mtx);
        psi_req_emb = emb_weight;
        for (int zi = 0; zi < 5; ++zi) psi_req_z[zi] = z_ptrs[zi];
        psi_req_c_anc = c_anchor;
        psi_staged = false;
        psi_pending = true;
    }
    psi_cv.notify_one();
}

void MetalExperts::psi_invalidate_round() {
    if (psi_metal_eng && sm_psi_metal_has_inflight(psi_metal_eng)) {
        sm_psi_metal_wait(psi_metal_eng);
    }
    psi_wait_idle();
    psi_round_valid.store(false, std::memory_order_release);
    psi_cal_armed = false;
    psi_req_live = 0;
}

void MetalExperts::psi_kick_async() {
    if (!psi_bridge || !psi_bridge->loaded()) return;
    if (psi_metal_eng && sm_psi_metal_has_inflight(psi_metal_eng)) {
        const bool ok = sm_psi_metal_wait(psi_metal_eng);
        if (ok && psi_req_live > 0) {
            const int n = std::clamp(psi_req_live, 1, int(PsiBridgeV3::kMaxRows));
            std::memcpy(psi_s_final.data(), sm_psi_metal_s_cal_ptr(psi_metal_eng),
                        size_t(n) * PsiBridgeV3::kOutDim * sizeof(float));
            std::memcpy(psi_p_fut.data(), sm_psi_metal_p_fut_ptr(psi_metal_eng),
                        size_t(PsiBridgeV3::kHorizons) * PsiBridgeV3::kOutDim * sizeof(float));
            tok_sketch.apply_boost_tail(psi_req_block.data(), n, psi_req_hist_tail[3], psi_req_hist_tail[2],
                                        psi_s_final.data(), 0, PsiBridgeV3::kLayers);
            apply_exact_tok_ring_boost(psi_req_block.data(), n, psi_s_final.data(), 0, PsiBridgeV3::kLayers, 1.0f);

            const float32x4_t v_one = vdupq_n_f32(1.0f);
    for (int i = 0; i < PsiBridgeV3::kOutDim; i += 4) {
        float32x4_t p_not = v_one;
        for (int r = 0; r < n; ++r) {
            const float32x4_t p = fast_sigmoid_neon(vld1q_f32(psi_s_final.data() + size_t(r) * PsiBridgeV3::kOutDim + i));
            p_not = vmulq_f32(p_not, vsubq_f32(v_one, p));
        }
        vst1q_f32(psi_p_union.data() + i, vsubq_f32(v_one, p_not));
    }
            std::fill(psi_cur_routed.begin(), psi_cur_routed.end(), 0);
            psi_round_gen.fetch_add(1, std::memory_order_acq_rel);
            psi_round_valid.store(true, std::memory_order_release);

        }
        return;
    }
    bool notify = false;
    {
        std::lock_guard lock(psi_mtx);
        if (psi_staged) {
            psi_staged = false;
            psi_pending = true;
            notify = true;
        }
    }
    if (notify) psi_cv.notify_one();
}


void MetalExperts::psi_end_round(int keep, std::span<const int> history) {
    if (!psi_bridge || !psi_bridge->loaded()) return;
    if (psi_metal_eng && sm_psi_metal_has_inflight(psi_metal_eng)) sm_psi_metal_wait(psi_metal_eng);
    psi_wait_idle();
    const bool was_valid = psi_round_valid.exchange(false, std::memory_order_acq_rel);
    const bool do_cal = was_valid && psi_cal_armed && keep > 0 &&
                        psi_m_res.size() == PsiBridgeV3::kOutDim &&
                        psi_p_union.size() == PsiBridgeV3::kOutDim &&
                        psi_cur_routed.size() == PsiBridgeV3::kOutDim;
    psi_cal_armed = false;
    if (do_cal) {
        int cnt[10]{};
        int hits[10]{};
        for (int i = 0; i < PsiBridgeV3::kOutDim; ++i) {
            if (psi_m_res[i] >= 0.5f) continue;
            const float pu = psi_p_union[i];
            if (!(pu >= 0.0f)) continue;
            const int b = std::clamp(int(pu * 10.0f), 0, 9);
            ++cnt[b];
            hits[b] += int(psi_cur_routed[i] != 0);
        }
        constexpr float kCalDecay = 0.95f;
        for (int b = 0; b < 10; ++b) {
            if (cnt[b] <= 0) continue;
            const float w = std::min(float(cnt[b]), 32.0f);
            const float r_obs = float(hits[b]) / float(cnt[b]);
            psi_cal_tot[b] = kCalDecay * psi_cal_tot[b] + w;
            psi_cal_hit[b] = kCalDecay * psi_cal_hit[b] + w * r_obs;
        }
        rebuild_psi_cal_rates();
    }
    (void)history;
    if (keep > 0 && psi_req_live > 0 && !psi_s_final.empty()) {
        tok_sketch.observe_decode_round_tail(psi_req_block.data(), psi_req_live, keep,
                                             psi_req_hist_tail[3], psi_req_hist_tail[2],
                                             psi_s_final.data(), round_top8.data());
    }
    psi_req_live = 0;
    constexpr float g_fast = 0.75f;
    constexpr float g_slow = 0.96f;
    for (int i = 0; i < PsiBridgeV3::kOutDim; ++i) {
        const float y = float(psi_cur_routed[i]);
        psi_r_fast[i] = g_fast * psi_r_fast[i] + (1.0f - g_fast) * y;
        psi_r_slow[i] = g_slow * psi_r_slow[i] + (1.0f - g_slow) * y;
    }
    std::fill(psi_cur_routed.begin(), psi_cur_routed.end(), 0);
}

} // namespace qwenedge::native::metal
