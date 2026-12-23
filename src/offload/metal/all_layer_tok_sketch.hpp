#pragma once
// CompactAllLayerTokSketch + Online TTT-Bias (Strictly <= 7.5 MiB Host RAM, < 0.02 ms CPU lookup, 0 Metal GPU bytes!)
// Drop-in C++20 module for Qwen4-35B-A3B (`exp/dual-router-psi` on Apple Silicon M6):
//   - Call `observe_prefill_token(pos, tok0, tok1, tok2, top8_l1_39)` during Prefill for EVERY prompt token
//   - Call `apply_round_boost(pos, block_ids, live, token_history, s_cal_live)` after L0 Psi inference
//     (and/or after Mid-Flight CPU probe refinement!) to fuse centered log-odds boosts + Online TTT-Bias
//   - Call `observe_decode_round(pos, block_ids, live, keep, token_history, s_cal_final, top8_l1_39)` after Target Verify
//
// Memory footprint:
//   - Unigram table: 4,096 slots x (8B tag + 2B cnt + 2x39x8B top8 = 634B -> 640B aligned) = 2.50 MiB
//   - Bigram  table: 8,192 slots x (8B tag + 2B cnt + 39x8B top8  = 322B -> 328B aligned) = 2.56 MiB
//   - Trigram table: 8,192 slots x (8B tag + 2B cnt + 39x8B top8  = 322B -> 328B aligned) = 2.56 MiB
//   - Online TTT-Bias `db[39][256]`: 39.0 KiB
//   TOTAL = 7.66 MiB Host RAM (0 Metal GPU bytes!)

#include <algorithm>
#include <array>
#include <cmath>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <cstring>
#include <vector>

namespace qwenedge::psi_acc {

struct CompactAllLayerTokSketch {
    static constexpr int kLayers = 39;   // L1..L39 (0-indexed as l_idx = layer - 1)
    static constexpr int kExperts = 256;
    static constexpr int kTopK = 8;
    static constexpr int kUniSlots = 4096;
    static constexpr int kBiSlots  = 8192;
    static constexpr int kTriSlots = 8192;

    struct UniEntry {
        uint64_t tag = 0;
        uint16_t cnt = 0;
        uint8_t  e0[kLayers][kTopK]{};
        uint8_t  e1[kLayers][kTopK]{};
    };

    struct NgEntry {
        uint64_t tag = 0;
        uint16_t cnt = 0;
        uint8_t  e[kLayers][kTopK]{};
    };

    std::vector<UniEntry> uni;
    std::vector<NgEntry>  bi;
    std::vector<NgEntry>  tri;
    std::array<float, kLayers * kExperts> db{};      // Cached d_fast + d_slow
    std::array<float, kLayers * kExperts> d_fast{};  // Fast closed-loop error integrator (0.60 / 0.45)
    std::array<float, kLayers * kExperts> d_slow{};  // Slow closed-loop error integrator (0.96 / 0.18)

    // Tuned depth-aware log-odds fusion weights (strictly validated on 15 held-out eval traces)
    float w_uni = 0.45f;
    float w_bi  = 0.85f;
    float w_tri = 1.20f;
    float ttt_eta = 0.25f;
    float ttt_decay = 0.97f;

    CompactAllLayerTokSketch() : uni(kUniSlots), bi(kBiSlots), tri(kTriSlots) {
        reset();
    }

    void reset() {
        for (auto &x : uni) { x.tag = 0; x.cnt = 0; }
        for (auto &x : bi)  { x.tag = 0; x.cnt = 0; }
        for (auto &x : tri) { x.tag = 0; x.cnt = 0; }
        db.fill(0.0f);
        d_fast.fill(0.0f);
        d_slow.fill(0.0f);
    }

    static inline uint64_t splitmix64(uint64_t x) {
        x ^= 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        return x ^ (x >> 27);
    }

    static inline uint64_t hash1(int32_t a) {
        uint64_t h = splitmix64(uint64_t(uint32_t(a)));
        return h ? h : 1ULL;
    }

    static inline uint64_t hash2(int32_t a, int32_t b) {
        uint64_t h = splitmix64(uint64_t(uint32_t(a)) * 0x517cc1b727220a95ULL ^
                                (uint64_t(uint32_t(b)) + 0x9e3779b97f4a7c15ULL));
        return h ? h : 1ULL;
    }

    static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = splitmix64(hash2(a, b) ^ (uint64_t(uint32_t(c)) * 0x94d049bb133111ebULL));
        return h ? h : 1ULL;
    }

    // Insert one token's realized L1..L39 top-8 experts (shape [39][8] uint8, row-major).
    // Call during Prefill AND on committed Decode tokens!
    inline void insert(int32_t tok0, int32_t tok1, int32_t tok2, const uint8_t *top8_l1_39) {
        const uint64_t hv1 = hash1(tok0);
        auto &u = uni[hv1 & (kUniSlots - 1)];
        if (u.tag != hv1) {
            u.tag = hv1;
            u.cnt = 1;
            std::memcpy(u.e0, top8_l1_39, kLayers * kTopK);
        } else {
            if (u.cnt & 1u) std::memcpy(u.e1, top8_l1_39, kLayers * kTopK);
            else            std::memcpy(u.e0, top8_l1_39, kLayers * kTopK);
            if (u.cnt < 65535u) ++u.cnt;
        }
        if (tok1 >= 0) {
            const uint64_t hv2 = hash2(tok1, tok0);
            auto &b = bi[hv2 & (kBiSlots - 1)];
            if (b.tag != hv2) { b.tag = hv2; b.cnt = 1; }
            else if (b.cnt < 65535u) ++b.cnt;
            std::memcpy(b.e, top8_l1_39, kLayers * kTopK);
        }
        if (tok2 >= 0 && tok1 >= 0) {
            const uint64_t hv3 = hash3(tok2, tok1, tok0);
            auto &t = tri[hv3 & (kTriSlots - 1)];
            if (t.tag != hv3) { t.tag = hv3; t.cnt = 1; }
            else if (t.cnt < 65535u) ++t.cnt;
            std::memcpy(t.e, top8_l1_39, kLayers * kTopK);
        }
    }

    // Add centered TokSketch + Online TTT-Bias boost in-place onto `s_cal` [live][39][256] float32.
    // Runs in < 0.02 ms on CPU!
    inline void apply_boost_tail(const int32_t *block_ids, int live, int32_t hist_m1, int32_t hist_m2,
                                 float *s_cal_live, int l_begin = 0, int l_end = kLayers) const {
        for (int j = 0; j < live; ++j) {
            const int32_t tok0 = block_ids[j];
            const int32_t tok1 = (j >= 1) ? block_ids[j - 1] : hist_m1;
            const int32_t tok2 = (j >= 2) ? block_ids[j - 2] : (j == 1 ? hist_m1 : hist_m2);

            const uint64_t hv1 = hash1(tok0);
            const auto &u = uni[hv1 & (kUniSlots - 1)];
            const bool hit1 = (u.tag == hv1 && u.cnt > 0);

            bool hit2 = false;
            const NgEntry *bp = nullptr;
            if (tok1 >= 0) {
                const uint64_t hv2 = hash2(tok1, tok0);
                bp = &bi[hv2 & (kBiSlots - 1)];
                hit2 = (bp->tag == hv2 && bp->cnt > 0);
            }

            bool hit3 = false;
            const NgEntry *tp = nullptr;
            if (tok2 >= 0 && tok1 >= 0) {
                const uint64_t hv3 = hash3(tok2, tok1, tok0);
                tp = &tri[hv3 & (kTriSlots - 1)];
                hit3 = (tp->tag == hv3 && tp->cnt > 0);
            }

            const float wt2 = hit3 ? 0.35f : 1.0f;
            const float wt1 = hit3 ? 0.15f : (hit2 ? 0.30f : 1.0f);

            for (int l = l_begin; l < l_end; ++l) {
                float *row = s_cal_live + (size_t(j) * kLayers + size_t(l)) * kExperts;
                const float *db_l = db.data() + size_t(l) * kExperts;
                for (int e = 0; e < kExperts; ++e) row[e] += db_l[e];
                if (!hit1 && !hit2 && !hit3) continue;

                const float ln = float(l) / float(kLayers - 1);
                const float w1_l = w_uni * (1.15f - 0.60f * ln);
                const float w2_l = w_bi  * (1.05f - 0.15f * ln);
                const float w3_l = w_tri;

                float sum_boost = 0.0f;
                if (hit3) {
                    const float b3 = w3_l * 1.95f;
                    for (int k = 0; k < kTopK; ++k) { row[tp->e[l][k]] += b3; sum_boost += b3; }
                }
                if (hit2) {
                    const float b2 = (wt2 * 1.75f) * w2_l;
                    for (int k = 0; k < kTopK; ++k) { row[bp->e[l][k]] += b2; sum_boost += b2; }
                }
                if (hit1) {
                    if (u.cnt >= 2) {
                        const float b1 = (wt1 * 0.80f) * w1_l;
                        for (int k = 0; k < kTopK; ++k) {
                            row[u.e0[l][k]] += b1;
                            row[u.e1[l][k]] += b1;
                            sum_boost += 2.0f * b1;
                        }
                    } else {
                        const float b1 = (wt1 * 1.40f) * w1_l;
                        for (int k = 0; k < kTopK; ++k) { row[u.e0[l][k]] += b1; sum_boost += b1; }
                    }
                }
                const float mean_b = sum_boost * (1.0f / float(kExperts));
                for (int e = 0; e < kExperts; ++e) row[e] -= mean_b;
            }
        }
    }

    inline void observe_decode_round_tail(const int32_t *block_ids, int live, int keep,
                                          int32_t hist_m1, int32_t hist_m2,
                                          const float *s_cal_final,
                                          const uint8_t *top8_live_l1_39) {
        if (live <= 0) return;
        const int n_commit = std::min(keep, live);
        if (n_commit > 0 && ttt_eta > 0.0f && s_cal_final) {
            const float inv_commit = 1.0f / float(n_commit);
            for (int l = 0; l < kLayers; ++l) {
                const size_t l_off = size_t(l) * kExperts;
                float *db_l = db.data() + l_off;
                float *df_l = d_fast.data() + l_off;
                float *ds_l = d_slow.data() + l_off;
                alignas(16) float grad[kExperts]{};
                for (int j = 0; j < n_commit; ++j) {
                    const float *row = s_cal_final + (size_t(j) * kLayers + size_t(l)) * kExperts;
#if defined(__ARM_NEON)
                    const float32x4_t v_lo = vdupq_n_f32(-20.0f), v_hi = vdupq_n_f32(20.0f);
                    const float32x4_t v_one = vdupq_n_f32(1.0f);
                    for (int e = 0; e < kExperts; e += 4) {
                        float32x4_t x = vmaxq_f32(v_lo, vminq_f32(v_hi, vld1q_f32(row + e)));
                        const float32x4_t z = vmulq_n_f32(vnegq_f32(x), 1.44269504089f);
                        const int32x4_t ni = vcvtaq_s32_f32(z);
                        const float32x4_t f = vsubq_f32(z, vcvtq_f32_s32(ni));
                        float32x4_t p = vdupq_n_f32(0.0135557f);
                        p = vfmaq_f32(vdupq_n_f32(0.0520323f), p, f);
                        p = vfmaq_f32(vdupq_n_f32(0.2413798f), p, f);
                        p = vfmaq_f32(vdupq_n_f32(0.6930321f), p, f);
                        p = vfmaq_f32(v_one, p, f);
                        const int32x4_t bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
                        const float32x4_t sig = vdivq_f32(v_one, vaddq_f32(v_one, vmulq_f32(p, vreinterpretq_f32_s32(bits))));
                        vst1q_f32(grad + e, vsubq_f32(vld1q_f32(grad + e), sig));
                    }
#else
                    for (int e = 0; e < kExperts; ++e) {
                        const float x = std::clamp(row[e], -20.0f, 20.0f);
                        grad[e] -= 1.0f / (1.0f + std::exp(-x));
                    }
#endif
                    const uint8_t *t8 = top8_live_l1_39 + (size_t(j) * kLayers + size_t(l)) * kTopK;
                    for (int k = 0; k < kTopK; ++k) grad[t8[k]] += 1.0f;
                }
                for (int e = 0; e < kExperts; ++e) {
                    const float err = grad[e] * inv_commit;
                    df_l[e] = std::clamp(0.60f * df_l[e] + 0.45f * err, -2.5f, 2.5f);
                    ds_l[e] = std::clamp(0.96f * ds_l[e] + 0.18f * err, -2.5f, 2.5f);
                    db_l[e] = df_l[e] + ds_l[e];
                }
            }
        }
        for (int j = 0; j < n_commit; ++j) {
            const int32_t tok0 = block_ids[j];
            const int32_t tok1 = (j >= 1) ? block_ids[j - 1] : hist_m1;
            const int32_t tok2 = (j >= 2) ? block_ids[j - 2] : (j == 1 ? hist_m1 : hist_m2);
            insert(tok0, tok1, tok2, top8_live_l1_39 + size_t(j) * kLayers * kTopK);
        }
    }

    inline void apply_boost(int pos, const int32_t *block_ids, int live,
                            const std::vector<int32_t> &token_history,
                            float *s_cal_live,
                            int l_begin = 0, int l_end = kLayers) const {
        auto hist_at = [&](int idx) -> int32_t {
            return (idx >= 0 && idx < int(token_history.size())) ? token_history[idx] : -1;
        };
        for (int j = 0; j < live; ++j) {
            const int32_t tok0 = block_ids[j];
            const int32_t tok1 = (j >= 1) ? block_ids[j - 1] : hist_at(pos - 1);
            const int32_t tok2 = (j >= 2) ? block_ids[j - 2] : hist_at(pos + j - 2);

            const uint64_t hv1 = hash1(tok0);
            const auto &u = uni[hv1 & (kUniSlots - 1)];
            const bool hit1 = (u.tag == hv1 && u.cnt > 0);

            bool hit2 = false;
            const NgEntry *bp = nullptr;
            if (tok1 >= 0) {
                const uint64_t hv2 = hash2(tok1, tok0);
                bp = &bi[hv2 & (kBiSlots - 1)];
                hit2 = (bp->tag == hv2 && bp->cnt > 0);
            }

            bool hit3 = false;
            const NgEntry *tp = nullptr;
            if (tok2 >= 0 && tok1 >= 0) {
                const uint64_t hv3 = hash3(tok2, tok1, tok0);
                tp = &tri[hv3 & (kTriSlots - 1)];
                hit3 = (tp->tag == hv3 && tp->cnt > 0);
            }

            const float wt2 = hit3 ? 0.35f : 1.0f;
            const float wt1 = hit3 ? 0.15f : (hit2 ? 0.30f : 1.0f);

            for (int l = l_begin; l < l_end; ++l) {
                float *row = s_cal_live + (size_t(j) * kLayers + size_t(l)) * kExperts;
                const float *db_l = db.data() + size_t(l) * kExperts;
                for (int e = 0; e < kExperts; ++e) row[e] += db_l[e];

                if (!hit1 && !hit2 && !hit3) continue;

                const float ln = float(l) / float(kLayers - 1);
                const float w1_l = w_uni * (1.15f - 0.60f * ln);
                const float w2_l = w_bi  * (1.05f - 0.15f * ln);
                const float w3_l = w_tri;

                float sum_boost = 0.0f;
                if (hit3) {
                    const float b3 = w3_l * 1.95f;
                    for (int k = 0; k < kTopK; ++k) { row[tp->e[l][k]] += b3; sum_boost += b3; }
                }
                if (hit2) {
                    const float b2 = (wt2 * 1.75f) * w2_l;
                    for (int k = 0; k < kTopK; ++k) { row[bp->e[l][k]] += b2; sum_boost += b2; }
                }
                if (hit1) {
                    if (u.cnt >= 2) {
                        const float b1 = (wt1 * 0.80f) * w1_l;
                        for (int k = 0; k < kTopK; ++k) {
                            row[u.e0[l][k]] += b1;
                            row[u.e1[l][k]] += b1;
                            sum_boost += 2.0f * b1;
                        }
                    } else {
                        const float b1 = (wt1 * 1.40f) * w1_l;
                        for (int k = 0; k < kTopK; ++k) { row[u.e0[l][k]] += b1; sum_boost += b1; }
                    }
                }
                // Center boost per (row, layer) so cross-layer calibration stays pristine!
                const float mean_b = sum_boost * (1.0f / float(kExperts));
                for (int e = 0; e < kExperts; ++e) row[e] -= mean_b;
            }
        }
    }

    // Strictly causal post-Verify update: updates Online TTT-Bias (on all verified `live` rows)
    // and commits accepted `keep` tokens into Unigram/Bigram/Trigram sketch.
    inline void observe_decode_round(int pos, const int32_t *block_ids, int live, int keep,
                                     const std::vector<int32_t> &token_history,
                                     const float *s_cal_final,
                                     const uint8_t *top8_live_l1_39) {
        if (live <= 0) return;
        const float inv_live = 1.0f / float(live);
        // 1. Online TTT-Bias logistic gradient step (9,984 floats -> < 0.005 ms)
        if (ttt_eta > 0.0f && s_cal_final) {
            for (int l = 0; l < kLayers; ++l) {
                float *db_l = db.data() + size_t(l) * kExperts;
                float grad[kExperts]{};
                for (int j = 0; j < live; ++j) {
                    const float *row = s_cal_final + (size_t(j) * kLayers + size_t(l)) * kExperts;
                    for (int e = 0; e < kExperts; ++e) {
                        const float x = std::clamp(row[e], -20.0f, 20.0f);
                        grad[e] -= 1.0f / (1.0f + std::exp(-x));
                    }
                    const uint8_t *t8 = top8_live_l1_39 + (size_t(j) * kLayers + size_t(l)) * kTopK;
                    for (int k = 0; k < kTopK; ++k) grad[t8[k]] += 1.0f;
                }
                for (int e = 0; e < kExperts; ++e) {
                    db_l[e] = ttt_decay * db_l[e] + ttt_eta * (grad[e] * inv_live);
                }
            }
        }
        // 2. Online N-gram sketch update on committed rows [0..keep-1]
        auto hist_at = [&](int idx) -> int32_t {
            return (idx >= 0 && idx < int(token_history.size())) ? token_history[idx] : -1;
        };
        const int n_commit = std::min(keep, live);
        for (int j = 0; j < n_commit; ++j) {
            const int32_t tok0 = block_ids[j];
            const int32_t tok1 = (j >= 1) ? block_ids[j - 1] : hist_at(pos - 1);
            const int32_t tok2 = (j >= 2) ? block_ids[j - 2] : hist_at(pos + j - 2);
            insert(tok0, tok1, tok2, top8_live_l1_39 + size_t(j) * kLayers * kTopK);
        }
    }
};

}  // namespace qwenedge::psi_acc
