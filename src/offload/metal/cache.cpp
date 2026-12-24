#include "experts.hpp"
#include "../nvme_fence.hpp"
#include "belady_scorer_v4_weights.hpp"
#include <arm_neon.h>
#include <cmath>
#include <cstring>

namespace qwenedge::native::metal {

namespace {
struct BeladyFastTable {
    float inv_std[17];
    float mean[17];
    float ws[17];
    alignas(16) float w1t[17][16];
    alignas(16) float b1[16];
    alignas(16) float w2[16];
    float b2;

    BeladyFastTable() {
        b2 = belady_v4::kB2;
        for (int f = 0; f < 17; ++f) {
            mean[f] = belady_v4::kMean[f];
            inv_std[f] = 1.0f / belady_v4::kStd[f];
            ws[f] = belady_v4::kWS[f];
            for (int h = 0; h < 16; ++h) {
                w1t[f][h] = belady_v4::kW1[h * 17 + f];
            }
        }
        for (int h = 0; h < 16; ++h) {
            b1[h] = belady_v4::kB1[h];
            w2[h] = belady_v4::kW2[h];
        }
    }
};

static inline float fast_log1p_pos(float x) {
    // Accurate (< 1.5e-4) natural log(1 + x) for x >= 0 via IEEE-754 mantissa polynomial.
    const float v = 1.0f + x;
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const int e = int((bits >> 23) & 0xffu) - 127;
    const uint32_t mbits = (bits & 0x007fffffu) | 0x3f800000u;
    float m;
    std::memcpy(&m, &mbits, sizeof(m));
    // log(m) on [1, 2) via u = (m - 1)/(m + 1): log(m) ~= 2*u*(1 + u^2/3 + u^4/5)
    const float u = (m - 1.0f) / (m + 1.0f);
    const float u2 = u * u;
    const float lm = 2.0f * u * (1.0f + u2 * (0.33333333f + u2 * 0.2f));
    return lm + float(e) * 0.69314718056f;
}

static inline float32x4_t fast_silu_v4(float32x4_t x) {
    // Clamp -x to [-20, 20] and evaluate exp(-x) via range reduction 2^(k + f)
    const float32x4_t nx = vmaxq_f32(vdupq_n_f32(-20.0f), vminq_f32(vdupq_n_f32(20.0f), vnegq_f32(x)));
    const float32x4_t log2e = vdupq_n_f32(1.44269504089f);
    const float32x4_t ln2 = vdupq_n_f32(0.69314718056f);
    const float32x4_t t = vmulq_f32(nx, log2e);
    const float32x4_t kf = vrndnq_f32(t);
    const int32x4_t ki = vcvtq_s32_f32(kf);
    const float32x4_t r = vmlsq_f32(nx, kf, ln2); // r in [-ln2/2, ln2/2]
    // exp(r) ~= 1 + r*(1 + r*(0.5 + r*(0.16666667 + r*0.04166667)))
    float32x4_t p = vmlaq_f32(vdupq_n_f32(0.16666667f), r, vdupq_n_f32(0.04166667f));
    p = vmlaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vmlaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vmlaq_f32(vdupq_n_f32(1.0f), r, p);
    const int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    const float32x4_t exp_nx = vmulq_f32(p, vreinterpretq_f32_s32(pow2_bits));
    const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), exp_nx);
    return vdivq_f32(x, denom);
}

static inline void eval_belady_v4_pair(const float x_base[17], float p_union,
                                       float &out_down0, float &out_down1) {
    static const BeladyFastTable T;
    float xn[17];
    float skip_common = T.b2;
    float32x4_t a0 = vld1q_f32(T.b1 + 0);
    float32x4_t a1 = vld1q_f32(T.b1 + 4);
    float32x4_t a2 = vld1q_f32(T.b1 + 8);
    float32x4_t a3 = vld1q_f32(T.b1 + 12);

    // Features 0..8, 10..11, 13..16 are shared between down=0 and down=1
    for (int f = 0; f < 17; ++f) {
        if (f == 9 || f == 12) continue;
        const float v = (x_base[f] - T.mean[f]) * T.inv_std[f];
        xn[f] = v;
        skip_common += v * T.ws[f];
        const float32x4_t vv = vdupq_n_f32(v);
        a0 = vmlaq_f32(a0, vv, vld1q_f32(T.w1t[f] + 0));
        a1 = vmlaq_f32(a1, vv, vld1q_f32(T.w1t[f] + 4));
        a2 = vmlaq_f32(a2, vv, vld1q_f32(T.w1t[f] + 8));
        a3 = vmlaq_f32(a3, vv, vld1q_f32(T.w1t[f] + 12));
    }
    const float32x4_t w2_0 = vld1q_f32(T.w2 + 0);
    const float32x4_t w2_1 = vld1q_f32(T.w2 + 4);
    const float32x4_t w2_2 = vld1q_f32(T.w2 + 8);
    const float32x4_t w2_3 = vld1q_f32(T.w2 + 12);

    // down = 0: x[9] = 0, x[12] = 0
    {
        const float v9 = (0.0f - T.mean[9]) * T.inv_std[9];
        const float v12 = (0.0f - T.mean[12]) * T.inv_std[12];
        const float32x4_t vv9 = vdupq_n_f32(v9), vv12 = vdupq_n_f32(v12);
        const float32x4_t h0 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a0, vv9, vld1q_f32(T.w1t[9] + 0)), vv12, vld1q_f32(T.w1t[12] + 0)));
        const float32x4_t h1 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a1, vv9, vld1q_f32(T.w1t[9] + 4)), vv12, vld1q_f32(T.w1t[12] + 4)));
        const float32x4_t h2 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a2, vv9, vld1q_f32(T.w1t[9] + 8)), vv12, vld1q_f32(T.w1t[12] + 8)));
        const float32x4_t h3 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a3, vv9, vld1q_f32(T.w1t[9] + 12)), vv12, vld1q_f32(T.w1t[12] + 12)));
        const float32x4_t sum4 = vmlaq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(h0, w2_0), h1, w2_1), h2, w2_2), h3, w2_3);
        out_down0 = skip_common + v9 * T.ws[9] + v12 * T.ws[12] + vaddvq_f32(sum4);
    }
    // down = 1: x[9] = 1, x[12] = p_union
    {
        const float v9 = (1.0f - T.mean[9]) * T.inv_std[9];
        const float v12 = (p_union - T.mean[12]) * T.inv_std[12];
        const float32x4_t vv9 = vdupq_n_f32(v9), vv12 = vdupq_n_f32(v12);
        const float32x4_t h0 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a0, vv9, vld1q_f32(T.w1t[9] + 0)), vv12, vld1q_f32(T.w1t[12] + 0)));
        const float32x4_t h1 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a1, vv9, vld1q_f32(T.w1t[9] + 4)), vv12, vld1q_f32(T.w1t[12] + 4)));
        const float32x4_t h2 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a2, vv9, vld1q_f32(T.w1t[9] + 8)), vv12, vld1q_f32(T.w1t[12] + 8)));
        const float32x4_t h3 = fast_silu_v4(vmlaq_f32(vmlaq_f32(a3, vv9, vld1q_f32(T.w1t[9] + 12)), vv12, vld1q_f32(T.w1t[12] + 12)));
        const float32x4_t sum4 = vmlaq_f32(vmlaq_f32(vmlaq_f32(vmulq_f32(h0, w2_0), h1, w2_1), h2, w2_2), h3, w2_3);
        out_down1 = skip_common + v9 * T.ws[9] + v12 * T.ws[12] + vaddvq_f32(sum4);
    }
}
} // namespace

void MetalExperts::apply_deferred_stats(Layer &l, const DeferredStats &ds) {
    for (int i = 0; i < ds.count; ++i) {
        const int e = ds.experts[i];
        if (l.lookup[e] >= 0) {
            l.frequency[e] += ds.credits[i];
            l.last_use[e] = l.epoch;
        }
        l.last_routed[e] = l.epoch;
    }
    if (ds.count > 0) ++l.belady_ver;
}

void MetalExperts::plan_layer_cache(Layer &l, const int *ids, int map_rows, int credit_rows, bool predict,
                      int prefetch_limit, std::vector<Transfer> &transfers,
                      const int *pinned_list, int n_pinned, int forbid_layer,
                      DeferredStats *deferred, const float *margins,
                      float min_margin) {

    if (!l.pool_ref) {
        l.plan_cache(ids, map_rows, credit_rows, top, total, predict, prefetch_limit, cpu_cap,
                     transfers, pinned_list, n_pinned);
        return;
    }
    transfers.clear();
    if (deferred) deferred->count = 0;
    if (!l.dynamic_cache || map_rows <= 0)
        return;
    SlotPool &sp = *l.pool_ref;

    int votes[1024]{};
    int credit[1024]{};
    int first[1024];
    float best_margin[1024];
    int touched[1024];
    int n_touched = 0;
    int raw_misses = 0;
    const int count = map_rows * top;
    const int credit_count = std::min(map_rows, credit_rows) * top;
    for (int j = 0; j < count; ++j) {
        const int e = ids[j];
        if (e < 0 || e >= total)
            throw std::runtime_error("Invalid Metal expert route: pool_plan layer=" + std::to_string(l.index) + " id=" + std::to_string(e) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(map_rows));
        const float mg = margins ? margins[j] : 0.0f;
        if (votes[e] == 0) {
            first[e] = j;
            best_margin[e] = mg;
            touched[n_touched++] = e;
            if (l.lookup[e] < 0)
                ++raw_misses;
        } else {
            if (mg > best_margin[e]) best_margin[e] = mg;
        }
        ++votes[e];
        if (j < credit_count) {
            if (j < top) credit[e] += 2;
            else ++credit[e];
        }
    }
    for (int ti = 0; ti < n_touched; ++ti) {
        const int e = touched[ti];
        if (votes[e] >= 2 && credit[e] == 0 && first[e] < credit_count)
            credit[e] = votes[e];
    }
    std::sort(touched, touched + n_touched);

    if (!predict) {
        ++l.epoch;
        ++l.belady_ver;
        if (l.epoch > 1 && ((l.epoch - 1) & 7) == 0) {
            for (int e = 0; e < total; ++e)
                l.frequency[e] >>= 1;
        }
    }

    auto record_stats = [&]() {
        if (predict) return;
        if (deferred && n_touched <= 64) {
            int out_n = 0;
            for (int ti = 0; ti < n_touched; ++ti) {
                const int e = touched[ti];
                if (!credit[e]) continue;
                deferred->experts[out_n] = e;
                deferred->credits[out_n] = credit[e];
                ++out_n;
            }
            deferred->count = out_n;
            return;
        }
        for (int ti = 0; ti < n_touched; ++ti) {
            const int e = touched[ti];
            if (!credit[e]) continue;
            if (l.lookup[e] >= 0) {
                l.frequency[e] += credit[e];
                l.last_use[e] = l.epoch;
            }
            l.last_routed[e] = l.epoch;
        }
    };

    // Two-timescale LRFU: fast recency EMA (0.90) + bounded slow frequency EMA (0.995, wt 0.12)
    // paired with a concave log1p Prefill persistent shield (0.55) against PreAttn mispredictions.
    constexpr float lrfu_decay = 0.90f;
    constexpr float lrfu_ds = 0.995f;
    constexpr float lrfu_ws = 0.12f;
    constexpr float lrfu_prior_wt = 0.50f;
    constexpr float lrfu_vwt = 0.40f;
    constexpr float lrfu_persist = 0.55f;

    if (map_rows <= 8 && cpu_cap == 0) {
        auto ensure_lrfu = [&](Layer &ly) {
            if (ly.lrfu_seeded && int(ly.lrfu_score.size()) == total) return;
            ly.lrfu_score.assign(size_t(total), 0.0f);
            ly.lrfu_slow.assign(size_t(total), 0.0f);
            ly.lrfu_prior.assign(size_t(total), 0.0f);
            double sum_pf = 0.0;
            for (size_t e = 0; e < ly.prefill_hits.size() && int(e) < total; ++e)
                sum_pf += double(ly.prefill_hits[e]);
            const double mean_pf = sum_pf > 0.0 ? (sum_pf / double(total)) : 0.0;
            const double cred = std::min(1.0, sum_pf / 8192.0);
            for (int e = 0; e < total; ++e) {
                const double pf_ratio = (mean_pf > 0.0 && size_t(e) < ly.prefill_hits.size())
                                            ? (double(ly.prefill_hits[e]) / mean_pf)
                                            : 0.0;
                const float pr = float(double(lrfu_prior_wt) * pf_ratio);
                if (ly.lookup[e] >= 0) ly.lrfu_score[e] = (mean_pf > 0.0 ? 0.5f : 1.0f) + pr;
                else if (pr > 0.0f) ly.lrfu_score[e] = 0.5f * pr;
                if (lrfu_persist > 0.0f && pf_ratio > 0.0)
                    ly.lrfu_prior[e] = float(double(lrfu_persist) * cred * std::log1p(pf_ratio));
            }
            ly.lrfu_seeded = true;
        };
        ensure_lrfu(l);
        if (!predict) {
            for (int e = 0; e < total; ++e) {
                l.lrfu_score[e] *= lrfu_decay;
                l.lrfu_slow[e] *= lrfu_ds;
            }
            for (int ti = 0; ti < n_touched; ++ti) {
                const int e = touched[ti];
                const float inc = 1.0f + lrfu_vwt * float(votes[e] - 1);
                l.lrfu_score[e] += inc;
                l.lrfu_slow[e] += inc;
            }
        }
        uint8_t pinned[4096]{};
        for (int ti = 0; ti < n_touched; ++ti) {
            const int s = l.lookup[touched[ti]];
            if (s >= 0 && s < 4096) pinned[s] = 1;
        }
        for (int p = 0; p < n_pinned; ++p)
            if (pinned_list[p] >= 0 && pinned_list[p] < 4096) pinned[pinned_list[p]] = 1;
        for (int li : sp.member_layers)
            for (const auto &tr : layers[li]->prefetch_transfers)
                if (tr.slot >= 0 && tr.slot < 4096) pinned[tr.slot] = 1;

        const bool psi_boost_filt = predict && margins && l.index >= 1 && l.index < 40 &&
                                    psi_round_valid.load(std::memory_order_acquire);
        const int psi_base_filt = psi_boost_filt ? (l.index - 1) * 256 : 0;
        const float psi_w_filt = kv_overflow_active.load(std::memory_order_relaxed) ? 0.35f : 0.58f;
        std::vector<int> missing;
        for (int ti = 0; ti < n_touched; ++ti) {
            const int e = touched[ti];
            if (l.lookup[e] >= 0) continue;
            const int row = first[e] / top;
            const int rank = first[e] % top;
            bool keep = true;
            if (predict) {
                if (margins) {
                    const float vote_b = 0.035f * float(std::min(2, votes[e] - 1));
                    const float fused_m = best_margin[e] + vote_b +
                                          (psi_boost_filt ? psi_w_filt * psi_p_union[psi_base_filt + e] : 0.0f);
                    const bool ssd_idle = prefetcher && prefetcher->is_idle() &&
                                          nvme_urgent_active().load(std::memory_order_relaxed) == 0;
                    const bool is_qsa = (layers.size() % 4 == 0) && ((l.index % 4) == 3);
                    // cut9 (logit_k - logit_9th >= 0) selective abstention: filter pure Rank-7 coin-flips (< 0.052)
                    // and redirect freed NVMe bandwidth to 85%+-precision cross-layer PsiIdle!
                    const float dyn_floor = (is_qsa && kv_overflow_active.load(std::memory_order_relaxed))
                                                ? 0.18f
                                                : (ssd_idle ? 0.025f : 0.080f);
                    const float eff_floor = std::max(min_margin, dyn_floor);
                    keep = (fused_m >= eff_floor);
                } else {
                    keep = (votes[e] >= 2 || (row == 0 && rank < 6) || (row == 1 && rank < 3));
                }
            }
            if (predict && !keep) continue;
            missing.push_back(e);
        }
        if (predict) {
            const bool psi_boost = margins && l.index >= 1 && l.index < 40 &&
                                   psi_round_valid.load(std::memory_order_acquire);
            const int psi_base = psi_boost ? (l.index - 1) * 256 : 0;
            const float psi_w = kv_overflow_active.load(std::memory_order_relaxed) ? 0.35f : 0.58f;
            auto cand_sc = [&](int c) -> float {
                return best_margin[c] + 0.035f * float(std::min(2, votes[c] - 1)) +
                       (psi_boost ? psi_w * psi_p_union[psi_base + c] : 0.0f);
            };
            std::sort(missing.begin(), missing.end(), [&](int a, int b) {
                if (margins) {
                    const float sa = cand_sc(a), sb = cand_sc(b);
                    if (sa != sb) return sa > sb;
                } else {
                    const bool ra0 = (first[a] < top), rb0 = (first[b] < top);
                    if (ra0 != rb0) return ra0 > rb0;
                }
                if (votes[a] != votes[b]) return votes[a] > votes[b];
                if (first[a] % top != first[b] % top) return first[a] % top < first[b] % top;
                return first[a] < first[b];
            });
            const size_t lim = std::min(missing.size(), size_t(std::max(0, prefetch_limit)));
            size_t kept_lim = lim;
            if (kept_lim >= 2 && margins) {
                if (cand_sc(missing[1]) < 0.42f) kept_lim = 1;
            }
            missing.resize(kept_lim);
        }
        constexpr int pool_floor_lrfu = 24;
        constexpr int max_lend_lrfu = 112;
        for (int li : sp.member_layers) ensure_lrfu(*layers[li]);

        for (int e : missing) {
            int dst = -1;
            for (int s = 0; s < sp.slots_count; ++s) {
                if (!pinned[s] && !sp.slot_inflight[s].load(std::memory_order_acquire) && sp.owners[s].layer < 0) { dst = s; break; }
            }
            if (dst < 0) {
                const bool psi_ok = psi_round_valid.load(std::memory_order_acquire);
                const uint64_t psi_gen_hi = psi_ok ? (uint64_t(psi_round_gen.load(std::memory_order_relaxed)) << 32) : 0ULL;
                float best_sc = 1e30f;
                int best_lu = INT_MAX;
                for (int s = 0; s < sp.slots_count; ++s) {
                    if (pinned[s] || sp.slot_inflight[s].load(std::memory_order_acquire)) continue;
                    const auto ow = sp.owners[s];
                    if (ow.layer < 0) { dst = s; break; }
                    if (ow.layer == forbid_layer) continue;
                    const auto &ol = *layers[ow.layer];
                    if (ow.layer != l.index && ol.owned_slots <= std::max(pool_floor_lrfu, ol.slots_count - max_lend_lrfu))
                        continue;
                    if (predict && ow.layer == l.index && l.epoch > 0 && ol.last_use[ow.expert] >= l.epoch)
                        continue;
                    if (sp.slot_prob[s] && ol.epoch == sp.slot_prob_epoch[s]) {
                        continue; // protect upcoming prefetched probationary slot until target layer runs
                    }
                    const float prob_pen = sp.slot_prob[s] ? 0.08f : 0.0f;
                    float sc;
                    if (psi_ok && ow.layer >= 1 && ow.layer < 40) {
                        const uint64_t tag = psi_gen_hi | uint64_t(ol.belady_ver);
                        if (sp.slot_belady_tag[s] != tag) {
                            const float fast = std::max(0.0f, ol.lrfu_score[ow.expert]);
                            const float slow = std::max(0.0f, 0.12f * ol.lrfu_slow[ow.expert]);
                            const float prior = std::clamp(ol.lrfu_prior[ow.expert], 0.0f, 20.0f);
                            const float tot = fast + slow + prior;
                            const int pi = (ow.layer - 1) * 256 + ow.expert;
                            const float age = float(std::max(0, ol.epoch - ol.last_use[ow.expert]));
                            float x[17];
                            x[0]  = fast_log1p_pos(age);
                            x[1]  = fast_log1p_pos(fast);
                            x[2]  = fast_log1p_pos(slow);
                            x[3]  = fast_log1p_pos(prior);
                            x[4]  = std::clamp(tot, 0.0f, 25.0f);
                            x[5]  = fast_log1p_pos(tot);
                            x[6]  = std::clamp(fast / (slow + 0.1f), 0.0f, 10.0f);
                            x[7]  = float(ol.owned_slots - ol.slots_count) / 48.0f;
                            x[8]  = float(ow.layer) / 39.0f;
                            x[9]  = 0.0f;
                            x[10] = psi_r_fast[pi];
                            x[11] = psi_r_slow[pi];
                            x[12] = 0.0f;
                            x[13] = psi_p_fut[0 * PsiBridgeV3::kOutDim + pi];
                            x[14] = psi_p_fut[1 * PsiBridgeV3::kOutDim + pi];
                            x[15] = psi_p_fut[2 * PsiBridgeV3::kOutDim + pi];
                            x[16] = psi_p_fut[3 * PsiBridgeV3::kOutDim + pi];
                            eval_belady_v4_pair(x, psi_p_union[pi], sp.slot_belady0[s], sp.slot_belady1[s]);
                            sp.slot_belady_tag[s] = tag;
                        }
                        sc = (ow.layer > l.index) ? sp.slot_belady1[s] : sp.slot_belady0[s];
                    } else {
                        const float fast = std::max(0.0f, ol.lrfu_score[ow.expert]);
                        const float slow = std::max(0.0f, 0.12f * ol.lrfu_slow[ow.expert]);
                        const float prior = std::clamp(ol.lrfu_prior[ow.expert], 0.0f, 20.0f);
                        sc = fast + slow + prior;
                    }
                    sc -= prob_pen;
                    const int lu = ol.last_use[ow.expert];
                    if (sc < best_sc || (sc == best_sc && lu < best_lu)) {
                        best_sc = sc;
                        best_lu = lu;
                        dst = s;
                    }
                }
            }
            if (dst < 0) {
                if (predict) break;
                // Fallback if every non-pinned slot was floor-protected (relax floor on demand only)
                float best_sc = 1e30f;
                for (int s = 0; s < sp.slots_count; ++s) {
                    if (pinned[s] || sp.slot_inflight[s].load(std::memory_order_acquire)) continue;
                    const auto ow = sp.owners[s];
                    const float sc = ow.layer < 0 ? -1.0f : (layers[ow.layer]->lrfu_score[ow.expert] + lrfu_ws * layers[ow.layer]->lrfu_slow[ow.expert] + layers[ow.layer]->lrfu_prior[ow.expert]);
                    if (sc < best_sc) { best_sc = sc; dst = s; }
                }
            }
            if (dst < 0) continue;
            const auto old = sp.owners[dst];
            const uint8_t prev_pr = sp.slot_prob[dst];
            const int prev_pe = sp.slot_prob_epoch[dst];
            Layer *prev_lp = (old.layer >= 0) ? layers[old.layer].get() : nullptr;
            if (old.layer >= 0) {
                auto &ol = *layers[old.layer];
                ol.lookup[old.expert] = -1;
                if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                --ol.owned_slots;
                ++ol.belady_ver;
            }
            sp.owners[dst] = {int16_t(l.index), int16_t(e)};
            sp.slot_prob[dst] = predict ? 1 : 0;
            sp.slot_prob_epoch[dst] = predict ? l.epoch : 0;
            sp.slot_belady_tag[dst] = 0;
            l.lookup[e] = dst;
            ++l.owned_slots;
            ++l.belady_ver;
            l.last_use[e] = l.epoch;
            pinned[dst] = 1;
            Transfer tr_item{};
            tr_item.expert = e;
            tr_item.slot = dst;
            tr_item.prev_owner = old;
            tr_item.prev_layer_ptr = prev_lp;
            tr_item.prev_prob = prev_pr;
            tr_item.prev_prob_epoch = prev_pe;
            transfers.push_back(tr_item);
        }
        record_stats();
        return;
    }

    if (sp.recycling && map_rows<=8 && cpu_cap==0) {
        auto &arc=*sp.recycling;
        const uint64_t serial=++sp.recycle_serial;
        // Touch all hits first: no demand in this batch may evict a row
        // that another route of the same GPU dispatch is still reading.
        for(int ti=0;ti<n_touched;++ti){const int e=touched[ti];const int slot=l.lookup[e];
            if(slot>=0){
                const auto tracked=arc.find((uint64_t(l.index)<<32)|uint32_t(e));
                if(!tracked || *tracked!=uint32_t(slot))throw std::runtime_error("Expert ARC mapping mismatch: layer="+
                    std::to_string(l.index)+" expert="+std::to_string(e)+" actual="+std::to_string(slot)+
                    " tracked="+std::to_string(tracked?int(*tracked):-1)+" predict="+std::to_string(predict));
                arc.touch(slot,serial,predict || credit[e]==0);
            }
        }
        for(int p=0;p<n_pinned;++p)if(pinned_list[p]>=0)arc.touch(pinned_list[p],serial,true);
        // Prefetch readers can still be writing slots of another member
        // of this pool. Protect their entire pending transfer lists.
        for(int li:sp.member_layers)for(const auto&tr:layers[li]->prefetch_transfers)
            arc.touch(tr.slot,serial,true);
        std::vector<int> missing;
        for(int ti=0;ti<n_touched;++ti){const int e=touched[ti];if(l.lookup[e]>=0)continue;
            const int rank=first[e]%top;
            if(predict && !(votes[e]>=2 || (first[e]<2*top && rank<2)))continue;
            missing.push_back(e);
        }
        if(predict){
            std::sort(missing.begin(),missing.end(),[&](int a,int b){
                if(votes[a]!=votes[b])return votes[a]>votes[b];
                if(first[a]%top!=first[b]%top)return first[a]%top<first[b]%top;
                return first[a]<first[b];});
            missing.resize(std::min(missing.size(),size_t(std::max(0,prefetch_limit))));
        }
        for(int e:missing){
            // Preserve the cold staging allocation contract on a later
            // Prefill. These pins change no recency/frequency ordering.
            for(int slot=0;slot<sp.slots_count;++slot){const auto owner=sp.owners[slot];if(owner.layer<0)continue;
                const auto&ol=*layers[owner.layer];
                const bool floor=owner.layer!=l.index && ol.owned_slots<=std::max(64,ol.slots_count-48);
                const bool previous=predict && owner.layer==l.index && l.epoch>0 && ol.last_use[owner.expert]>=l.epoch;
                if(floor || owner.layer==forbid_layer || previous)arc.touch(slot,serial,true);
            }
            // A one-layer pool can have every slot protected by its
            // previous routes. Speculative prefetch may simply skip it.
            bool available=false;
            for(int slot=0;slot<sp.slots_count;++slot)
                available|=sp.owners[slot].layer<0 || !arc.pinned(slot,serial);
            if(!available && predict)break;
            const bool transient=predict || credit[e]==0;
            const int dst=int(arc.claim((uint64_t(l.index)<<32)|uint32_t(e),serial,transient));
            const auto old=sp.owners[dst];
            if(old.layer>=0){auto&ol=*layers[old.layer];ol.lookup[old.expert]=-1;
                if(ol.gpu_lookup)ol.gpu_lookup[old.expert]=-1;--ol.owned_slots;}
            sp.owners[dst]={int16_t(l.index),int16_t(e)};l.lookup[e]=dst;++l.owned_slots;
            if(credit[e]>0 || predict)l.last_use[e]=l.epoch;
            transfers.push_back({e,dst});
        }
        record_stats();
        return;
    }

    // Fast path: 100% L1 cache hit! Skip scanning sp.owners completely!
    if (raw_misses == 0) {
        record_stats();
        return;
    }

    const int cur_epoch = l.epoch + (predict ? 1 : 0);
    const bool protect_prev = predict && l.epoch > 0;
    const bool allow_cross = (map_rows <= 8);

    l.scratch_victims.clear();
    int cold_victims = 0;
    int free_claimed = 0;
    for (int s = 0; s < sp.slots_count; ++s) {
        if (has_slot(pinned_list, n_pinned, s))
            continue;
        bool in_member_prefetch = false;
        for (int li : sp.member_layers) {
            for (const auto &tr : layers[li]->prefetch_transfers) {
                if (tr.slot == s) {
                    in_member_prefetch = true;
                    break;
                }
            }
            if (in_member_prefetch) break;
        }
        if (in_member_prefetch)
            continue;
        const SlotOwner ow = sp.owners[s];
        if (ow.layer < 0) {
            if (!allow_cross && l.owned_slots + free_claimed >= l.slots_count)
                continue;
            ++free_claimed;
            l.scratch_victims.push_back(s);
            ++cold_victims;
            continue;
        }
        if (ow.layer == l.index) {
            const int e = ow.expert;
            if (!votes[e] && !(protect_prev && l.last_use[e] >= l.epoch)) {
                l.scratch_victims.push_back(s);
                if (l.frequency[e] == 0 && l.last_use[e] == 0)
                    ++cold_victims;
            }
            continue;
        }
        if (!allow_cross || ow.layer == forbid_layer)
            continue;
        const Layer &other = *layers[ow.layer];
        const int min_floor = std::max(64, other.slots_count - 48);
        if (other.owned_slots <= min_floor)
            continue;
        const int e = ow.expert;
        if (other.frequency[e] >= 2 || (other.last_use[e] > 0 && (other.epoch - other.last_use[e]) < 8))
            continue;
        if (predict && (other.frequency[e] > 0 || other.last_use[e] > 0))
            continue;
        l.scratch_victims.push_back(s);
        if (other.frequency[e] == 0 && other.last_use[e] == 0)
            ++cold_victims;
    }

    const int outlier_cap = map_rows <= 8 ? cpu_cap : 0;
    const int skip_outliers = (cold_victims > 0 && !predict) ? 0 : outlier_cap;
    int seen_outliers = 0;

    int misses[1024];
    int num_misses = 0;
    for (int ti = 0; ti < n_touched; ++ti) {
        const int e = touched[ti];
        const int used = votes[e];
        if (!used || l.lookup[e] >= 0) continue;
        const bool recent = l.last_routed[e] > 0 && l.last_routed[e] == cur_epoch - 1;
        if (predict && cpu_cap == 0) {
            const int rank = first[e] % top;
            if (!(used >= 2 || (first[e] < 2 * top && rank < 2)))
                continue;
        }
        const bool high_rank_pred = predict && (first[e] % top) < 3;
        const bool candidate = skip_outliers > 0 && used == 1 && !recent && !high_rank_pred;
        if (candidate && seen_outliers < skip_outliers) {
            ++seen_outliers;
            continue;
        }
        misses[num_misses++] = e;
    }

    const int num_victims = int(l.scratch_victims.size());
    const int loads = std::min(num_victims, predict ? std::min(num_misses, prefetch_limit) : num_misses);
    if (loads > 0) {
        std::partial_sort(misses, misses + loads, misses + num_misses, [&](int a, int b) {
            if (votes[a] != votes[b]) return votes[a] > votes[b];
            if (predict) {
                const int ra = first[a] % top, rb = first[b] % top;
                if (ra != rb) return ra < rb;
            }
            return first[a] < first[b];
        });
        auto slot_rank = [&](int s, int &freq, int &age) {
            const SlotOwner ow = sp.owners[s];
            if (ow.layer < 0) {
                freq = -1;
                age = INT_MAX;
                return;
            }
            const Layer &ol = *layers[ow.layer];
            freq = ol.frequency[ow.expert];
            age = ol.last_use[ow.expert] == 0 ? (INT_MAX / 2) : (ol.epoch - ol.last_use[ow.expert]);
        };
        std::partial_sort(l.scratch_victims.begin(), l.scratch_victims.begin() + loads,
                          l.scratch_victims.end(), [&](int sa, int sb) {
                              int fa, aa, fb, ab;
                              slot_rank(sa, fa, aa);
                              slot_rank(sb, fb, ab);
                              if (fa != fb) return fa < fb;
                              if (aa != ab) return aa > ab;
                              return sa < sb;
                          });

        transfers.reserve(loads);
        for (int k = 0; k < loads; ++k) {
            const int src = misses[k];
            const int dst = l.scratch_victims[k];
            const SlotOwner old = sp.owners[dst];
            if (old.layer >= 0) {
                auto &ol = *layers[old.layer];
                ol.lookup[old.expert] = -1;
                if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                --ol.owned_slots;
            }
            sp.owners[dst] = {int16_t(l.index), int16_t(src)};
            l.lookup[src] = dst;
            ++l.owned_slots;
            if (credit[src] > 0 || predict)
                l.last_use[src] = l.epoch;
            transfers.push_back({src, dst});
        }
    }

    record_stats();
}

bool MetalExperts::plan_preattn_prefetch(Layer &l, const int *pred_ids, const float *margins, int live,
                                         int max_loads, float min_margin, int forbid_layer) {
    if (!l.dynamic_cache || prefetch_budget <= 0 || max_loads <= 0 || live <= 0) return false;
    l.finish_prefetch_gpu_map();
    plan_layer_cache(l, pred_ids, live, live, /*predict=*/true, max_loads,
                     l.prefetch_transfers, nullptr, 0, forbid_layer, nullptr,
                     margins, min_margin);
    return !l.prefetch_transfers.empty();
}

Layer *MetalExperts::plan_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads) {
    if (!prefetcher || live <= 0 || max_loads <= 0 || l.index + 1 >= int(layers.size())) return nullptr;

    Layer &next = *layers[l.index + 1];
    if (!next.dynamic_cache || prefetch_budget <= 0) return nullptr;
    next.finish_prefetch_gpu_map();
    plan_layer_cache(next, pred_ids, live, live, /*predict=*/true, max_loads,
                     next.prefetch_transfers, nullptr, 0, /*forbid_layer=*/l.index);
    return next.prefetch_transfers.empty() ? nullptr : &next;
}

void MetalExperts::trigger_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads) {
    if (Layer *next = plan_next_prefetch(l, pred_ids, live, max_loads))
        prefetcher->submit(*next);
}

void MetalExperts::warm_hot_layer_async(int max_vic, bool free_only, int min_layer) {
    if (!prefetcher || slot_pools.empty()) return;
    if (!prefetcher->is_idle()) return;
    const int n_layers = int(layers.size());
    const int start_cursor = min_layer > 0 ? min_layer : warm_layer_cursor;
    const int max_steps = min_layer > 0 ? (n_layers - min_layer) : n_layers;
    for (int step = 0; step < max_steps; ++step) {
        const int li = (start_cursor + step) % n_layers;
        auto &l = *layers[li];
        if (!l.dynamic_cache || !l.pool_ref || l.prefill_hits.empty()) continue;
        if (free_only && l.is_prefetch_busy()) continue;
        l.finish_prefetch_gpu_map();
        SlotPool &sp = *l.pool_ref;

        // Collect free {-1, -1} slots first, then (when !free_only) this layer's own dead-cold slots.
        int victims[8];
        int n_vic = 0;
        const int cap_vic = std::min(8, max_vic);
        for (int s = 0; s < sp.slots_count && n_vic < cap_vic; ++s) {
            if (sp.owners[s].layer < 0)
                victims[n_vic++] = s;
        }
        if (!free_only) {
            for (int s = 0; s < sp.slots_count && n_vic < cap_vic; ++s) {
                if (sp.owners[s].layer == li) {
                    const int oe = sp.owners[s].expert;
                    if (oe >= 0 && l.frequency[oe] == 0 && l.last_use[oe] == 0 && l.prefill_hits[oe] == 0)
                        victims[n_vic++] = s;
                }
            }
        }
        if (n_vic == 0) continue;

        // Pick top non-resident prompt-hot experts for layer li.
        int cands[256];
        int n_cand = 0;
        for (int e = 0; e < total && n_cand < 256; ++e) {
            if (l.lookup[e] < 0 && l.prefill_hits[e] >= 2)
                cands[n_cand++] = e;
        }
        if (n_cand == 0) continue;

        const int k_load = std::min(n_vic, n_cand);
        std::partial_sort(cands, cands + k_load, cands + n_cand, [&](int a, int b) {
            if (l.prefill_hits[a] != l.prefill_hits[b]) return l.prefill_hits[a] > l.prefill_hits[b];
            return a < b;
        });

        l.prefetch_transfers.clear();
        const int use_epoch = std::max(1, l.epoch);
        for (int k = 0; k < k_load; ++k) {
            const int dst = victims[k];
            const int src = cands[k];
            const SlotOwner old = sp.owners[dst];
            if (l.lrfu_seeded && src < int(l.lrfu_score.size())) {
                l.lrfu_score[src] = std::max(l.lrfu_score[src], 0.5f);
            }
            if (old.layer >= 0) {
                auto &ol = *layers[old.layer];
                ol.lookup[old.expert] = -1;
                if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                --ol.owned_slots;
            }
            sp.owners[dst] = {int16_t(li), int16_t(src)};
            l.lookup[src] = dst;
            ++l.owned_slots;
            l.frequency[src] = int(std::min<uint32_t>(8, (l.prefill_hits[src] + 3) / 4));
            l.last_use[src] = use_epoch;
            l.prefetch_transfers.push_back({src, dst});
        }
        if (min_layer == 0)
            warm_layer_cursor = (li + 1) % n_layers;
        prefetcher->submit(l);
        return;
    }
}

void MetalExperts::set_prefill_tokens(std::span<const int> tokens) {
    tok_pref.cur_prefill_chunk.assign(tokens.begin(), tokens.end());
    tok_pref.cur_chunk_off.fill(0);
    if (tok_pref.tok_to_idx.empty()) tok_pref.tok_to_idx.assign(262144, -1);
    pf_chunk_len = int(tokens.size());
    if (psi_bridge && psi_bridge->loaded() && pf_chunk_len > 0) {
        const size_t need = size_t(pf_chunk_len) * 39 * 8;
        if (pf_chunk_top8.size() < need) pf_chunk_top8.resize(need);
    }
}

void MetalExperts::tok_observe_prefill(int layer, const int *ids, int live) {
    if (layer < kTokPrefMinLayer || layer > kTokPrefMaxLayer || live <= 0 || top != 8) return;
    const int li = layer - kTokPrefMinLayer;
    const int off = tok_pref.cur_chunk_off[li];
    const int n_chunk = int(tok_pref.cur_prefill_chunk.size());
    const int count = std::min(live, std::max(0, n_chunk - off));
    auto &rings = tok_pref.rings[li];
    for (int r = 0; r < count; ++r) {
        const int tok = tok_pref.cur_prefill_chunk[off + r];
        if (tok < 0 || tok >= int(tok_pref.tok_to_idx.size())) continue;
        int32_t idx = tok_pref.tok_to_idx[tok];
        if (idx < 0) {
            if (tok_pref.rings[0].size() >= kTokPrefMaxTracked) continue;
            idx = int32_t(tok_pref.rings[0].size());
            tok_pref.tok_to_idx[tok] = idx;
            for (int k = 0; k < kTokPrefLayers; ++k) tok_pref.rings[k].emplace_back();
        }
        rings[idx].push(ids + r * 8);
    }
    if (psi_bridge && psi_bridge->loaded() && layer >= 1 && layer <= 39 && count > 0 && !pf_chunk_top8.empty()) {
        const int l0 = layer - 1;
        for (int r = 0; r < count; ++r) {
            uint8_t *dst = pf_chunk_top8.data() + (size_t(off + r) * 39 + size_t(l0)) * 8;
            const int *src = ids + r * 8;
            for (int k = 0; k < 8; ++k) dst[k] = uint8_t(src[k]);
        }
        if (layer == 39 && off + count >= pf_chunk_len) {
            for (int r = 0; r < pf_chunk_len; ++r) {
                const int32_t t0 = tok_pref.cur_prefill_chunk[r];
                const int32_t t1 = (r >= 1) ? tok_pref.cur_prefill_chunk[r - 1] : pf_prev_tok1;
                const int32_t t2 = (r >= 2) ? tok_pref.cur_prefill_chunk[r - 2] : ((r == 1) ? pf_prev_tok1 : pf_prev_tok2);
                tok_sketch.insert(t0, t1, t2, pf_chunk_top8.data() + size_t(r) * 39 * 8);
            }
            if (pf_chunk_len >= 2) {
                pf_prev_tok2 = tok_pref.cur_prefill_chunk[pf_chunk_len - 2];
                pf_prev_tok1 = tok_pref.cur_prefill_chunk[pf_chunk_len - 1];
            } else if (pf_chunk_len == 1) {
                pf_prev_tok2 = pf_prev_tok1;
                pf_prev_tok1 = tok_pref.cur_prefill_chunk[0];
            }
        }
    }
    tok_pref.cur_chunk_off[li] += live;
}

void MetalExperts::tok_observe_decode(int layer, const int *ids, int live) {
    if (layer < kTokPrefMinLayer || layer > kTokPrefMaxLayer || live <= 0 || top != 8) return;
    const int li = layer - kTokPrefMinLayer;
    const int n = std::min(live, 8);
    tok_pref.last_dec_live[li] = n;
    std::memcpy(tok_pref.last_dec_ids[li].data(), ids, size_t(n * 8) * sizeof(int));
}

void MetalExperts::commit_verified_tokens(std::span<const int> accepted_tokens) {
    if (accepted_tokens.empty()) return;
    if (tok_pref.tok_to_idx.empty()) tok_pref.tok_to_idx.assign(262144, -1);
    const int n_acc = int(accepted_tokens.size());
    for (int li = 0; li < kTokPrefLayers; ++li) {
        const int lim = std::min(n_acc, tok_pref.last_dec_live[li]);
        auto &rings = tok_pref.rings[li];
        for (int r = 0; r < lim; ++r) {
            const int tok = accepted_tokens[r];
            if (tok < 0 || tok >= int(tok_pref.tok_to_idx.size())) continue;
            int32_t idx = tok_pref.tok_to_idx[tok];
            if (idx < 0) {
                if (tok_pref.rings[0].size() >= kTokPrefMaxTracked) continue;
                idx = int32_t(tok_pref.rings[0].size());
                tok_pref.tok_to_idx[tok] = idx;
                for (int k = 0; k < kTokPrefLayers; ++k) tok_pref.rings[k].emplace_back();
            }
            rings[idx].push(tok_pref.last_dec_ids[li].data() + r * 8);
        }
        tok_pref.last_dec_live[li] = 0;
    }
}

void MetalExperts::apply_exact_tok_ring_boost(const int *blk, int live, float *s_cal_live, int l0_begin, int l0_end, float gain_scale) const {
    if (!blk || live <= 0 || tok_pref.tok_to_idx.empty()) return;
    const int n_tok_vocab = int(tok_pref.tok_to_idx.size());
    for (int j = 0; j < live; ++j) {
        const int tok = blk[j];
        if (tok < 0 || tok >= n_tok_vocab) continue;
        const int32_t idx = tok_pref.tok_to_idx[tok];
        if (idx < 0) continue;
        for (int l0 = l0_begin; l0 < l0_end; ++l0) {
            const int L = l0 + 1;
            if (L < kTokPrefMinLayer || L > kTokPrefMaxLayer) continue;
            const auto &rings = tok_pref.rings[L - kTokPrefMinLayer];
            if (size_t(idx) >= rings.size()) continue;
            const TokRing &rg = rings[idx];
            if (rg.len == 0) continue;

            float *row = s_cal_live + (size_t(j) * PsiBridgeV3::kLayers + size_t(l0)) * PsiBridgeV3::kExperts;
            // Recency-Only 1..2 occurrences (avoids stale 180K-old prompt averaging pitfall!):
            const int t_last = (int(rg.pos) + 3) & 3;
            const int t_prev = (int(rg.pos) + 2) & 3;
            const float cred = (rg.len >= 2) ? 0.76f : 0.52f;
            const float base_gain = 1.65f * gain_scale * cred;
            float sum_b = 0.0f;
            if (rg.len == 1) {
                for (int k = 0; k < 8; ++k) {
                    const uint8_t e = rg.ring[t_last][k];
                    const float rk_w = (k < 2) ? 1.15f : ((k < 5) ? 1.00f : 0.85f);
                    const float b = base_gain * rk_w;
                    row[e] += b;
                    sum_b += b;
                }
            } else {
                const int slots[2] = {t_last, t_prev};
                const float sw[2]  = {0.70f, 0.30f};
                for (int si = 0; si < 2; ++si) {
                    const int t = slots[si];
                    const float sg = base_gain * sw[si];
                    for (int k = 0; k < 8; ++k) {
                        const uint8_t e = rg.ring[t][k];
                        const float rk_w = (k < 2) ? 1.15f : ((k < 5) ? 1.00f : 0.85f);
                        const float b = sg * rk_w;
                        row[e] += b;
                        sum_b += b;
                    }
                }
            }
            const float mean_b = sum_b * (1.0f / 256.0f);
            for (int e = 0; e < 256; ++e) row[e] -= mean_b;
        }
    }
}

void MetalExperts::prefetch_for_tokens(std::span<const int> tokens, int max_loads) {
    if (!prefetcher || !prefetcher->is_idle() || tokens.empty() || max_loads <= 0 ||
        tok_pref.tok_to_idx.empty())
        return;
    // Anchor-only pre-draft call (tokens.size() == 1): cap to 3 ultra-high-precision loads so NVMe stays free and zero junk is loaded.
    const int eff_max_loads = (tokens.size() == 1) ? std::min(max_loads, 3) : std::min(max_loads, 2);
    const bool psi_ok = psi_round_valid.load(std::memory_order_acquire);

    struct Cand { float score; int layer; int expert; };
    std::vector<Cand> cands;
    cands.reserve(64);

    const int n_layers = int(layers.size());
    const int tok_max_l = std::min(kTokPrefMaxLayer, n_layers - 1);
    for (int L = kTokPrefMinLayer; L <= tok_max_l; ++L) {
        auto &l = *layers[L];
        if (!l.dynamic_cache || !l.pool_ref || l.is_prefetch_busy()) continue;
        l.finish_prefetch_gpu_map();
        const int li = L - kTokPrefMinLayer;
        const auto &rings = tok_pref.rings[li];
        float best_sc[256];
        std::fill_n(best_sc, 256, -1.0f);

        for (size_t row = 0; row < tokens.size(); ++row) {
            const int tok = tokens[row];
            if (tok < 0 || tok >= int(tok_pref.tok_to_idx.size())) continue;
            const int32_t idx = tok_pref.tok_to_idx[tok];
            if (idx < 0 || size_t(idx) >= rings.size()) continue;
            const TokRing &rg = rings[idx];
            if (rg.len < 2) continue;
            // Require presence in the MOST RECENT occurrence (t_last) PLUS >=75% ring repeatability!
            const int t_last = (int(rg.pos) + 3) & 3;
            uint8_t in_last[256]{};
            for (int k = 0; k < 8; ++k) in_last[rg.ring[t_last][k]] = 1;

            uint8_t ec[256]{};
            uint8_t best_rk[256];
            std::fill_n(best_rk, 256, uint8_t(8));
            for (int t = 0; t < rg.len; ++t) {
                for (int k = 0; k < 8; ++k) {
                    const uint8_t e = rg.ring[t][k];
                    ++ec[e];
                    if (uint8_t(k) < best_rk[e]) best_rk[e] = uint8_t(k);
                }
            }
            const float inv_len = 1.0f / float(rg.len);
            const float row_wt = (row == 0) ? 1.00f : ((row <= 2) ? 0.88f : 0.72f);
            for (int k = 0; k < 8; ++k) {
                const int e = rg.ring[t_last][k];
                if (!in_last[e] || ec[e] == 0) continue;
                const int cnt = ec[e];
                ec[e] = 0;
                if (e >= total || l.lookup[e] >= 0) continue;
                const float frac = float(cnt) * inv_len;
                if (frac < 0.75f) continue;
                if (rg.len == 2 && best_rk[e] >= 4) continue;
                float sc = frac * row_wt + 0.04f * float(rg.len) - 0.004f * float(L);
                if (psi_ok && L >= 1 && L <= 39) {
                    const float pu = psi_p_union[(L - 1) * 256 + e];
                    sc = 0.65f * sc + 0.45f * pu;
                    if (pu < 0.25f && frac < 1.0f) continue;
                } else {
                    if (frac < 1.0f && (rg.len < 4 || best_rk[e] >= 3)) continue;
                    if (L >= 12 && rg.len < 3) continue;
                    if (row >= 2 && rg.len < 3) continue;
                }
                if (sc > best_sc[e]) best_sc[e] = sc;
            }
        }
        for (int e = 0; e < total && e < 256; ++e) {
            if (best_sc[e] >= 0.78f) {
                cands.push_back({best_sc[e], L, e});
            }
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.layer < b.layer;
    });
    if (int(cands.size()) > eff_max_loads) cands.resize(size_t(eff_max_loads));
    std::stable_sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return a.layer < b.layer;
    });

    const uint64_t psi_gen_hi = uint64_t(psi_round_gen.load(std::memory_order_relaxed)) << 32;
    std::vector<Layer *> touched_layers;
    for (const auto &cd : cands) {
        auto &l = *layers[cd.layer];
        if (l.lookup[cd.expert] >= 0) continue;
        SlotPool &sp = *l.pool_ref;
        int dst = -1;
        uint8_t pinned[4096]{};
        for (int li_m : sp.member_layers)
            for (const auto &tr : layers[li_m]->prefetch_transfers)
                if (tr.slot >= 0 && tr.slot < 4096) pinned[tr.slot] = 1;
        for (int s = 0; s < sp.slots_count; ++s) {
            if (!pinned[s] && !sp.slot_inflight[s].load(std::memory_order_acquire) && sp.owners[s].layer < 0) { dst = s; break; }
        }
        if (dst < 0) {
            float best_sc = 1e30f;
            int best_lu = INT_MAX;
            for (int s = 0; s < sp.slots_count; ++s) {
                if (pinned[s] || sp.slot_inflight[s].load(std::memory_order_acquire)) continue;
                const auto ow = sp.owners[s];
                if (ow.layer < 0) { dst = s; break; }
                auto &ol = *layers[ow.layer];
                if (ol.is_prefetch_busy()) continue;
                if (ow.layer != l.index && ol.owned_slots <= std::max(24, ol.slots_count - 112)) continue;
                if (ow.layer == l.index && l.epoch > 0 && ol.last_use[ow.expert] >= l.epoch) continue;
                if (sp.slot_prob[s] && ol.epoch == sp.slot_prob_epoch[s]) continue;
                if (!sp.slot_prob[s] && (ol.epoch - ol.last_use[ow.expert] < 18)) continue;
                const float prob_pen = sp.slot_prob[s] ? 0.08f : 0.0f;
                float sc;
                if (ow.layer >= 1 && ow.layer < 40 && sp.slot_belady_tag[s] == (psi_gen_hi | uint64_t(ol.belady_ver))) {
                    sc = (ow.layer > l.index) ? sp.slot_belady1[s] : sp.slot_belady0[s];
                } else {
                    sc = (ol.lrfu_seeded && ow.expert < int(ol.lrfu_score.size()))
                             ? (ol.lrfu_score[ow.expert] + (ol.lrfu_slow.size() == ol.lrfu_score.size() ? 0.12f * ol.lrfu_slow[ow.expert] : 0.0f) + ol.lrfu_prior[ow.expert])
                             : float(ol.frequency[ow.expert]);
                }
                sc -= prob_pen;
                const int lu = ol.last_use[ow.expert];
                if (sc < best_sc || (sc == best_sc && lu < best_lu)) {
                    best_sc = sc; best_lu = lu; dst = s;
                }
            }
        }
        if (dst < 0) continue;
        const auto old = sp.owners[dst];
        const uint8_t prev_pr = sp.slot_prob[dst];
        const int prev_pe = sp.slot_prob_epoch[dst];
        Layer *prev_lp = (old.layer >= 0) ? layers[old.layer].get() : nullptr;
        if (old.layer >= 0) {
            auto &ol = *layers[old.layer];
            ol.lookup[old.expert] = -1;
            if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
            --ol.owned_slots;
            ++ol.belady_ver;
        }
        sp.owners[dst] = {int16_t(l.index), int16_t(cd.expert)};
        sp.slot_prob[dst] = 1;
        sp.slot_prob_epoch[dst] = l.epoch;
        sp.slot_belady_tag[dst] = 0;
        l.last_use[cd.expert] = std::max(l.last_use[cd.expert], std::max(0, l.epoch - 1));
        l.lookup[cd.expert] = dst;
        ++l.owned_slots;
        ++l.belady_ver;
        if (l.prefetch_transfers.empty()) touched_layers.push_back(&l);
        Transfer tr_item{};
        tr_item.expert = cd.expert;
        tr_item.slot = dst;
        tr_item.prev_owner = old;
        tr_item.prev_layer_ptr = prev_lp;
        tr_item.prev_prob = prev_pr;
        tr_item.prev_prob_epoch = prev_pe;
        l.prefetch_transfers.push_back(tr_item);
    }
    if (!touched_layers.empty()) {
        prefetcher->submit_batch(std::move(touched_layers));
    }
}

void MetalExperts::warm_free_slots_global(int max_loads) {
    if (!prefetcher || !prefetcher->is_idle() || max_loads <= 0) return;
    const bool psi_ok = psi_round_valid.load(std::memory_order_acquire);
    struct FreeCand { double score; int layer; int expert; bool free_only; };
    std::vector<FreeCand> cands;
    cands.reserve(96);

    int total_free_slots = 0;
    for (size_t pi = 0; pi < slot_pools.size(); ++pi) {
        auto &sp = *slot_pools[pi];
        int free_cnt = 0;
        for (int s = 0; s < sp.slots_count; ++s)
            if (sp.owners[s].layer < 0) ++free_cnt;
        total_free_slots += free_cnt;
        if (free_cnt <= 0) continue;

        for (int li : sp.member_layers) {
            if (!kv_overflow_active.load(std::memory_order_relaxed) && li < 8 && free_cnt > 0) continue;
            auto &l = *layers[li];
            if (!l.dynamic_cache || l.is_prefetch_busy() || int(l.prefill_hits.size()) != total) continue;
            l.finish_prefetch_gpu_map();
            const bool use_psi_wf = psi_ok && li >= 1 && li < 40;
            double sum = 0.0;
            if (!use_psi_wf) {
                if (free_cnt <= 0) continue;
                for (uint32_t h : l.prefill_hits) sum += double(h);
                if (sum <= 0.0) continue;
            }
            int best_e[6]{-1, -1, -1, -1, -1, -1};
            double best_s[6]{};
            bool best_fo[6]{true, true, true, true, true, true};
            for (int e = 0; e < total; ++e) {
                if (l.lookup[e] >= 0) continue;
                double sc = 0.0;
                bool fo = true;
                if (use_psi_wf) {
                    const int idx_p = (li - 1) * 256 + e;
                    const float p0 = psi_p_fut[0 * PsiBridgeV3::kOutDim + idx_p];
                    const float p1 = psi_p_fut[1 * PsiBridgeV3::kOutDim + idx_p];
                    const float p2 = psi_p_fut[2 * PsiBridgeV3::kOutDim + idx_p];
                    const float p3 = psi_p_fut[3 * PsiBridgeV3::kOutDim + idx_p];
                    // Multi-horizon score (H=1,4,16,48) proven at 85-88% lifecycle precision!
                    sc = 0.85 * double(p0) + double(p1) + double(p2) + 0.50 * double(p3);
                    fo = !(p0 >= 0.48f || (p0 >= 0.35f && p1 >= 0.65f));
                    if (free_cnt <= 0 && fo) continue;
                } else {
                    sc = double(l.prefill_hits[e]) / sum;
                }
                for (int k = 0; k < 6; ++k) {
                    if (sc > best_s[k]) {
                        for (int j = 5; j > k; --j) { best_s[j] = best_s[j - 1]; best_e[j] = best_e[j - 1]; best_fo[j] = best_fo[j - 1]; }
                        best_s[k] = sc; best_e[k] = e; best_fo[k] = fo;
                        break;
                    }
                }
            }
            for (int k = 0; k < 6; ++k) {
                if (best_e[k] >= 0 && best_s[k] > 0.0)
                    cands.push_back({best_s[k], li, best_e[k], best_fo[k]});
            }
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const FreeCand &a, const FreeCand &b) { return a.score > b.score; });

    const int eff_lim = (total_free_slots > 0) ? max_loads : std::min(max_loads, kv_overflow_active.load(std::memory_order_relaxed) ? 3 : 4);
    std::vector<FreeCand> chosen;
    chosen.reserve(size_t(eff_lim));
    for (const auto &cd : cands) {
        if (int(chosen.size()) >= eff_lim) break;
        if (layers[cd.layer]->lookup[cd.expert] >= 0) continue;
        chosen.push_back(cd);
    }
    for (size_t w0 = 0; w0 < chosen.size(); w0 += 4) {
        const size_t w1 = std::min(chosen.size(), w0 + 4);
        std::sort(chosen.begin() + ptrdiff_t(w0), chosen.begin() + ptrdiff_t(w1), [&](const FreeCand &a, const FreeCand &b) {
            const auto &la = *layers[a.layer];
            const auto &lb = *layers[b.layer];
            if (la.v2_shard != lb.v2_shard) return la.v2_shard < lb.v2_shard;
            return (la.v2_offset + uint64_t(a.expert) * la.v2_stride) < (lb.v2_offset + uint64_t(b.expert) * lb.v2_stride);
        });
    }

    const uint64_t psi_gen_hi = psi_ok ? (uint64_t(psi_round_gen.load(std::memory_order_relaxed)) << 32) : 0ULL;
    std::vector<Layer *> touched;
    for (const auto &cd : chosen) {
        auto &l = *layers[cd.layer];
        if (l.lookup[cd.expert] >= 0) continue;
        SlotPool &sp = *l.pool_ref;
        uint8_t pinned[4096]{};
        for (int li_m : sp.member_layers)
            for (const auto &tr : layers[li_m]->prefetch_transfers)
                if (tr.slot >= 0 && tr.slot < 4096) pinned[tr.slot] = 1;

        int dst = -1;
        for (int s = 0; s < sp.slots_count; ++s) {
            if (!pinned[s] && !sp.slot_inflight[s].load(std::memory_order_acquire) && sp.owners[s].layer < 0) {
                dst = s;
                break;
            }
        }
        if (dst < 0 && !cd.free_only && psi_ok) {
            float best_sc = -0.60f;
            for (int s = 0; s < sp.slots_count; ++s) {
                if (pinned[s] || sp.slot_inflight[s].load(std::memory_order_acquire)) continue;
                const auto ow = sp.owners[s];
                if (ow.layer < 1 || ow.layer >= 40) continue;
                auto &ol = *layers[ow.layer];
                if (ol.is_prefetch_busy()) continue;
                if (sp.slot_prob[s] && ol.epoch == sp.slot_prob_epoch[s]) continue;
                if (ow.layer != l.index && ol.owned_slots <= std::max(24, ol.slots_count - 112)) continue;
                if (!sp.slot_prob[s] && (ol.epoch - ol.last_use[ow.expert] < 10)) continue;
                const int vpi = (ow.layer - 1) * 256 + ow.expert;
                if (psi_p_fut[0 * PsiBridgeV3::kOutDim + vpi] >= 0.04f ||
                    psi_p_fut[1 * PsiBridgeV3::kOutDim + vpi] >= 0.12f) continue;
                if (!ol.lrfu_seeded || int(ol.lrfu_score.size()) != total) continue;
                const uint64_t tag = psi_gen_hi | uint64_t(ol.belady_ver);
                if (sp.slot_belady_tag[s] != tag) {
                    const float fast = std::max(0.0f, ol.lrfu_score[ow.expert]);
                    const float slow = std::max(0.0f, 0.12f * ol.lrfu_slow[ow.expert]);
                    const float prior = std::clamp(ol.lrfu_prior[ow.expert], 0.0f, 20.0f);
                    const float tot = fast + slow + prior;
                    const float age = float(std::max(0, ol.epoch - ol.last_use[ow.expert]));
                    float x[17];
                    x[0]  = fast_log1p_pos(age);
                    x[1]  = fast_log1p_pos(fast);
                    x[2]  = fast_log1p_pos(slow);
                    x[3]  = fast_log1p_pos(prior);
                    x[4]  = std::clamp(tot, 0.0f, 25.0f);
                    x[5]  = fast_log1p_pos(tot);
                    x[6]  = std::clamp(fast / (slow + 0.1f), 0.0f, 10.0f);
                    x[7]  = float(ol.owned_slots - ol.slots_count) / 48.0f;
                    x[8]  = float(ow.layer) / 39.0f;
                    x[9]  = 0.0f;
                    x[10] = psi_r_fast[vpi];
                    x[11] = psi_r_slow[vpi];
                    x[12] = 0.0f;
                    x[13] = psi_p_fut[0 * PsiBridgeV3::kOutDim + vpi];
                    x[14] = psi_p_fut[1 * PsiBridgeV3::kOutDim + vpi];
                    x[15] = psi_p_fut[2 * PsiBridgeV3::kOutDim + vpi];
                    x[16] = psi_p_fut[3 * PsiBridgeV3::kOutDim + vpi];
                    eval_belady_v4_pair(x, psi_p_union[vpi], sp.slot_belady0[s], sp.slot_belady1[s]);
                    sp.slot_belady_tag[s] = tag;
                }
                const float sc = sp.slot_belady0[s] - (sp.slot_prob[s] ? 0.18f : 0.0f);
                if (sc < best_sc) {
                    best_sc = sc;
                    dst = s;
                }
            }
        }
        if (dst < 0) continue;

        const auto old = sp.owners[dst];
        const uint8_t prev_pr = sp.slot_prob[dst];
        const int prev_pe = sp.slot_prob_epoch[dst];
        Layer *prev_lp = (old.layer >= 0) ? layers[old.layer].get() : nullptr;
        if (old.layer >= 0) {
            auto &ol = *layers[old.layer];
            ol.lookup[old.expert] = -1;
            if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
            --ol.owned_slots;
            ++ol.belady_ver;
        }
        const bool is_evict = (old.layer >= 0);
        sp.owners[dst] = {int16_t(l.index), int16_t(cd.expert)};
        sp.slot_prob[dst] = is_evict ? 1 : 0;
        sp.slot_prob_epoch[dst] = is_evict ? l.epoch : 0;
        sp.slot_belady_tag[dst] = 0;
        l.lookup[cd.expert] = dst;
        ++l.owned_slots;
        ++l.belady_ver;
        if (l.prefetch_transfers.empty()) touched.push_back(&l);
        Transfer tr_item{};
        tr_item.expert = cd.expert;
        tr_item.slot = dst;
        tr_item.prev_owner = old;
        tr_item.prev_layer_ptr = prev_lp;
        tr_item.prev_prob = prev_pr;
        tr_item.prev_prob_epoch = prev_pe;
        l.prefetch_transfers.push_back(tr_item);
    }
    if (!touched.empty()) prefetcher->submit_batch(std::move(touched));
}

void MetalExperts::place(const qwenedge_callbacks &cb, int round) {
    if (!cb.place) {
        if (round >= 1) warm_hot_layer_async();
        return;
    }
    if (!cap || !slot_pools.empty())
        return;
    for (size_t i = 0; i < layers.size(); ++i) {
        auto &l = *layers[i];
        l.finish_prefetch_gpu_map();
        if (!l.slots_count) continue;
        auto next = l.slots;
        cb.place(cb.user, round, int(i), next.data(), next.size());
        if (next == l.slots)
            continue;
        std::vector<int> lookup(total, -1);
        for (int slot = 0; slot < l.slots_count; ++slot) {
            int id = next[slot];
            if (id == -1) continue;
            if (id < 0 || id >= total || lookup[id] >= 0)
                throw std::runtime_error("Invalid expert slot assignment");
            lookup[id] = slot;
        }
        for (int j = 0; j < l.slots_count; ++j)
            if (next[j] >= 0 && next[j] != l.slots[j])
                for (auto *m : {&l.gate, &l.up, &l.down})
                    m->load_slot(shard_files, next[j], j);
        l.slots.swap(next);
        l.lookup.swap(lookup);
        l.sync_gpu_lookup();
    }
}


bool MetalExperts::launch_psi_idle_prefetch(int cur_layer) {
    if (!prefetcher || !prefetcher->is_idle()) return false;
    if (nvme_urgent_active().load(std::memory_order_acquire) > 0) return false;
    if (!psi_round_valid.load(std::memory_order_acquire)) return false;

    const int start_l = std::max(1, cur_layer + 3);
    const int end_l = std::min(int(layers.size()) - 1, std::min(39, cur_layer + 16));
    if (start_l > end_l) return false;

    const uint64_t psi_gen_hi = uint64_t(psi_round_gen.load(std::memory_order_relaxed)) << 32;

    SlotPool *sp_ptr = layers[start_l]->pool_ref;
    if (!sp_ptr) return false;
    SlotPool &sp = *sp_ptr;

    uint8_t pinned[4096]{};
    for (int li_m : sp.member_layers)
        for (const auto &tr : layers[li_m]->prefetch_transfers)
            if (tr.slot >= 0 && tr.slot < 4096) pinned[tr.slot] = 1;

    int free_slot = -1;
    int evict_slot = -1;
    float best_vic_belady = -0.85f;

    for (int s = 0; s < sp.slots_count; ++s) {
        if (pinned[s] || sp.slot_inflight[s].load(std::memory_order_acquire)) continue;
        const auto ow = sp.owners[s];
        if (ow.layer < 0) {
            free_slot = s;
            break;
        }
        if (ow.layer == cur_layer || ow.layer == cur_layer + 1 || ow.layer < 1 || ow.layer >= 40) continue;
        auto &ol = *layers[ow.layer];
        if (ol.is_prefetch_busy() || !ol.lrfu_seeded || int(ol.lrfu_score.size()) != total) continue;
        if (sp.slot_prob[s] && ol.epoch == sp.slot_prob_epoch[s]) continue;
        if (ol.owned_slots <= std::max(24, ol.slots_count - 112)) continue;
        if (!sp.slot_prob[s] && (ol.epoch - ol.last_use[ow.expert] < 18)) continue;

        const int vpi = (ow.layer - 1) * 256 + ow.expert;
        if (ow.layer > cur_layer && psi_p_union[vpi] >= 0.025f) continue;
        if (psi_p_fut[0 * PsiBridgeV3::kOutDim + vpi] >= 0.04f ||
            psi_p_fut[1 * PsiBridgeV3::kOutDim + vpi] >= 0.12f) continue;

        const uint64_t tag = psi_gen_hi | uint64_t(ol.belady_ver);
        if (sp.slot_belady_tag[s] != tag) {
            const float fast = std::max(0.0f, ol.lrfu_score[ow.expert]);
            const float slow = std::max(0.0f, 0.12f * ol.lrfu_slow[ow.expert]);
            const float prior = std::clamp(ol.lrfu_prior[ow.expert], 0.0f, 20.0f);
            const float tot = fast + slow + prior;
            const float age = float(std::max(0, ol.epoch - ol.last_use[ow.expert]));
            float x[17];
            x[0]  = fast_log1p_pos(age);
            x[1]  = fast_log1p_pos(fast);
            x[2]  = fast_log1p_pos(slow);
            x[3]  = fast_log1p_pos(prior);
            x[4]  = std::clamp(tot, 0.0f, 25.0f);
            x[5]  = fast_log1p_pos(tot);
            x[6]  = std::clamp(fast / (slow + 0.1f), 0.0f, 10.0f);
            x[7]  = float(ol.owned_slots - ol.slots_count) / 48.0f;
            x[8]  = float(ow.layer) / 39.0f;
            x[9]  = 0.0f;
            x[10] = psi_r_fast[vpi];
            x[11] = psi_r_slow[vpi];
            x[12] = 0.0f;
            x[13] = psi_p_fut[0 * PsiBridgeV3::kOutDim + vpi];
            x[14] = psi_p_fut[1 * PsiBridgeV3::kOutDim + vpi];
            x[15] = psi_p_fut[2 * PsiBridgeV3::kOutDim + vpi];
            x[16] = psi_p_fut[3 * PsiBridgeV3::kOutDim + vpi];
            eval_belady_v4_pair(x, psi_p_union[vpi], sp.slot_belady0[s], sp.slot_belady1[s]);
            sp.slot_belady_tag[s] = tag;
        }
        const float vsc = ((ow.layer > cur_layer) ? sp.slot_belady1[s] : sp.slot_belady0[s]) -
                          (sp.slot_prob[s] ? 0.08f : 0.0f);
        if (vsc < best_vic_belady) {
            best_vic_belady = vsc;
            evict_slot = s;
        }
    }

    const int cand_slot = (free_slot >= 0) ? free_slot : evict_slot;
    if (cand_slot < 0) return false;
    const bool best_is_free = (free_slot >= 0);

    // Online cost-benefit admission inequality (normalized to single-demand-read equivalents):
    //   P_hit_cal(c) * (1 + P_fut_4(c)) * deadline_factor(l) > C_io + C_vic(cand_slot)
    constexpr float kSubMatrices = 3.0f; // gate, up, down sub-block preemption granularity
    const float t_dem_us = ema_dem_us / std::max(0.5f, ema_dem_cnt);
    const float t_wait_per_pref = ema_pref_wait_us / std::max(1.0f, ema_pref_cnt);
    const float io_preempt_cost = ema_urgent_layer_prob / (2.0f * kSubMatrices) +
                                  std::clamp(t_wait_per_pref / std::max(1.0f, t_dem_us), 0.0f, 0.50f);

    float victim_cost = 0.0f;
    if (!best_is_free) {
        const auto vow = sp.owners[cand_slot];
        if (vow.layer >= 1 && vow.layer < 40 && vow.expert >= 0 && vow.expert < total) {
            const int vpi = (vow.layer - 1) * 256 + vow.expert;
            const float p_rem = (vow.layer > cur_layer) ? calibrate_psi_union(psi_p_union[vpi]) : 0.0f;
            const float p_near = std::max({psi_p_fut[0 * PsiBridgeV3::kOutDim + vpi],
                                           psi_p_fut[1 * PsiBridgeV3::kOutDim + vpi],
                                           psi_r_fast[vpi]});
            victim_cost = p_rem + (1.0f - p_rem) * p_near;
        }
    }
    const float required_cost = io_preempt_cost + victim_cost;
    const float inv_two_dyn_layers = 1.0f / float(2 * std::max(1, int(layers.size()) - 1));
    // Exact monotone pre-filter: since 1 + pf4 <= 2 and deadline_factor <= 1, any candidate with
    // calibrate_psi_union(pu) <= required_cost * 0.5 cannot satisfy net_benefit > 0.
    const float min_p_hit_lb = 0.5f * required_cost;
    float pu_lb = 0.0f;
    {
        float lo = 0.0f, hi = 1.0f;
        if (calibrate_psi_union(hi) <= min_p_hit_lb) {
            return false;
        }
        for (int it = 0; it < 10; ++it) {
            const float mid = 0.5f * (lo + hi);
            if (calibrate_psi_union(mid) <= min_p_hit_lb) lo = mid;
            else hi = mid;
        }
        pu_lb = lo;
    }

    int best_l = -1, best_e = -1;
    float best_net_benefit = 0.0f;

    for (int li = start_l; li <= end_l; ++li) {
        auto &ly = *layers[li];
        if (!ly.dynamic_cache || ly.pool_ref != &sp || ly.is_prefetch_busy()) continue;
        const float deadline_factor = 1.0f - float(li - start_l) * inv_two_dyn_layers;
        const float layer_p_hit_lb = 0.5f * (required_cost + best_net_benefit) / std::max(1e-3f, deadline_factor);
        const int base = (li - 1) * 256;
        for (int e = 0; e < total; ++e) {
            if (ly.lookup[e] >= 0) continue;
            const float pu = psi_p_union[base + e];
            if (pu <= pu_lb) continue;
            const float p_hit = calibrate_psi_union(pu);
            if (p_hit <= layer_p_hit_lb) continue;
            const float pf4 = psi_p_fut[1 * PsiBridgeV3::kOutDim + base + e];
            const float net_benefit = p_hit * (1.0f + pf4) * deadline_factor - required_cost;
            if (net_benefit > best_net_benefit) {
                best_net_benefit = net_benefit;
                best_l = li;
                best_e = e;
            }
        }
    }

    if (best_l >= 0) {
        auto &ly = *layers[best_l];
        if (ly.is_prefetch_busy()) return false;
        ly.finish_prefetch_gpu_map();
        if (ly.lookup[best_e] >= 0) return false;
        if (sp.slot_inflight[cand_slot].load(std::memory_order_acquire)) return false;

        const auto old = sp.owners[cand_slot];
        if (old.layer >= 0 && layers[old.layer]->is_prefetch_busy()) return false;
        const uint8_t prev_pr = sp.slot_prob[cand_slot];
        const int prev_pe = sp.slot_prob_epoch[cand_slot];
        Layer *prev_lp = (old.layer >= 0) ? layers[old.layer].get() : nullptr;
        if (old.layer >= 0) {
            auto &ol = *layers[old.layer];
            ol.lookup[old.expert] = -1;
            if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
            --ol.owned_slots;
            ++ol.belady_ver;
        }
        sp.owners[cand_slot] = {int16_t(best_l), int16_t(best_e)};
        sp.slot_prob[cand_slot] = best_is_free ? 0 : 1;
        sp.slot_prob_epoch[cand_slot] = best_is_free ? 0 : ly.epoch;
        sp.slot_belady_tag[cand_slot] = 0;
        ly.last_use[best_e] = std::max(ly.last_use[best_e], std::max(0, ly.epoch - 1));
        ly.lookup[best_e] = cand_slot;
        ++ly.owned_slots;
        ++ly.belady_ver;
        ly.prefetch_transfers.clear();
        Transfer tr_item{};
        tr_item.expert = best_e;
        tr_item.slot = cand_slot;
        tr_item.prev_owner = old;
        tr_item.prev_layer_ptr = prev_lp;
        tr_item.prev_prob = prev_pr;
        tr_item.prev_prob_epoch = prev_pe;
        ly.prefetch_transfers.push_back(tr_item);
        if (!prefetcher->submit_batch({&ly})) {
            ly.lookup[best_e] = -1;
            --ly.owned_slots;
            ++ly.belady_ver;
            if (prev_lp && old.layer >= 0 && old.expert >= 0) {
                sp.owners[cand_slot] = old;
                sp.slot_prob[cand_slot] = prev_pr;
                sp.slot_prob_epoch[cand_slot] = prev_pe;
                prev_lp->lookup[old.expert] = cand_slot;
                if (prev_lp->gpu_lookup) prev_lp->gpu_lookup[old.expert] = cand_slot;
                ++prev_lp->owned_slots;
                ++prev_lp->belady_ver;
            } else {
                sp.owners[cand_slot] = {-1, -1};
                sp.slot_prob[cand_slot] = 0;
                sp.slot_prob_epoch[cand_slot] = 0;
            }
            ly.prefetch_transfers.clear();
            return false;
        }
        ema_pref_cnt += 1.0f;
        return true;
    }
    return false;
}

} // namespace qwenedge::native::metal
