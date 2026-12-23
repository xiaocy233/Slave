#import <Metal/Metal.h>
#include "psi_metal.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal-device.h"
#include "replay.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace qwenedge::native::metal {

namespace {

constexpr uint32_t kHidden   = 2048;
constexpr uint32_t kLayers   = 39;
constexpr uint32_t kExperts  = 256;
constexpr uint32_t kOutDim   = 9984;
constexpr uint32_t kMaxRows  = 8;
constexpr uint32_t kHorizons = 4;

static inline uint32_t align64(uint32_t x) {
    return (x + 63u) & ~63u;
}

struct SoaMatOff {
    uint32_t qs; // int8_t[rows * cols], 64-byte aligned
    uint32_t d;  // half[rows * (cols/32)], 64-byte aligned
};

struct PsiLayoutOffsets {
    SoaMatOff w_enc, w_ctx, w_hist_down, w_hist_up, w_mres_down, w_mres_up;
    SoaMatOff res1_fc1, res1_fc2, res2_fc1, res2_fc2;
    SoaMatOff b_all, w_fut_q, b_fut_basis;

    uint32_t in_norms, ctx_norm, pos_emb, w_enc_bias, bot_norm_w, bot_norm_b;
    uint32_t res1_fc1_b, res1_norm_w, res1_norm_b, res1_fc2_b;
    uint32_t res2_fc1_b, res2_norm_w, res2_norm_b, res2_fc2_b;
    uint32_t b_all_bias, cal_a, cal_b, w_fut_q_b, fut_q_norm_w, fut_q_norm_b;
    uint32_t bias_fut_layer, fut_a_cur, fut_a_ef, fut_a_es, fut_a_pf, fut_a_mres;

    uint32_t raw_in, c_anc_f16, pf_ctx_emb, pf_prior, r_fast, r_slow, m_res;
    uint32_t x_norm, c_anc_norm, h64, m64;
    uint32_t h_buf, g_buf, q_fut, s_hat;
    uint32_t s_cal_out, p_fut_out;

    uint32_t d_bot, d_res, r_fut;
};

struct PsiRunParams {
    uint32_t n_rows;
    uint32_t has_c_anc;
};

static void unpack_aos_q8_to_soa_q4(const uint8_t *src, uint32_t rows, uint32_t cols,
                                    uint8_t *wb, SoaMatOff off) {
    const uint32_t nb = cols / 32u;
    auto *dst_q2 = reinterpret_cast<uint16_t *>(wb + off.qs);
    auto *dst_d  = reinterpret_cast<uint16_t *>(wb + off.d);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *srow = src + size_t(r) * nb * 34u;
        uint16_t *q2row = dst_q2 + size_t(r) * (cols / 4u);
        uint16_t *drow  = dst_d  + size_t(r) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            _Float16 h_src;
            std::memcpy(&h_src, srow + b * 34u, 2u);
            const auto *sq = reinterpret_cast<const int8_t *>(srow + b * 34u + 2u);
            int max_a = 0;
            for (int i = 0; i < 32; ++i) {
                const int a = sq[i] < 0 ? -int(sq[i]) : int(sq[i]);
                if (a > max_a) max_a = a;
            }
            const float d4 = (float(h_src) * float(max_a)) * (1.0f / 7.0f);
            const _Float16 h4 = static_cast<_Float16>(d4);
            std::memcpy(&drow[b], &h4, 2u);
            const float inv = (max_a > 0) ? (7.0f / float(max_a)) : 0.0f;
            for (uint32_t g = 0; g < 8u; ++g) {
                uint16_t packed = 0;
                for (uint32_t k = 0; k < 4u; ++k) {
                    const int v = int(sq[g * 4u + k]);
                    int q = (max_a > 0) ? int(__builtin_roundf(float(v) * inv)) : 0;
                    if (q < -8) q = -8;
                    if (q >  7) q =  7;
                    packed |= uint16_t(uint32_t(q + 8) & 0xfu) << (k * 4u);
                }
                q2row[b * 8u + g] = packed;
            }
        }
    }
}

static void unpack_aos_q8_to_soa(const uint8_t *src, uint32_t rows, uint32_t cols,
                                 uint8_t *wb, SoaMatOff off) {
    const uint32_t nb = cols / 32u;
    auto *dst_q = reinterpret_cast<int8_t *>(wb + off.qs);
    auto *dst_d = reinterpret_cast<uint16_t *>(wb + off.d);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *srow = src + size_t(r) * nb * 34u;
        int8_t   *qrow = dst_q + size_t(r) * cols;
        uint16_t *drow = dst_d + size_t(r) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            std::memcpy(&drow[b], srow + b * 34u, 2u);
            std::memcpy(qrow + b * 32u, srow + b * 34u + 2u, 32u);
        }
    }
}

static const char *kPsiMetalShaderSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct SoaMatOff {
    uint qs;
    uint d;
};

struct PsiLayoutOffsets {
    SoaMatOff w_enc, w_ctx, w_hist_down, w_hist_up, w_mres_down, w_mres_up;
    SoaMatOff res1_fc1, res1_fc2, res2_fc1, res2_fc2;
    SoaMatOff b_all, w_fut_q, b_fut_basis;

    uint in_norms, ctx_norm, pos_emb, w_enc_bias, bot_norm_w, bot_norm_b;
    uint res1_fc1_b, res1_norm_w, res1_norm_b, res1_fc2_b;
    uint res2_fc1_b, res2_norm_w, res2_norm_b, res2_fc2_b;
    uint b_all_bias, cal_a, cal_b, w_fut_q_b, fut_q_norm_w, fut_q_norm_b;
    uint bias_fut_layer, fut_a_cur, fut_a_ef, fut_a_es, fut_a_pf, fut_a_mres;

    uint raw_in, c_anc_f16, pf_ctx_emb, pf_prior, r_fast, r_slow, m_res;
    uint x_norm, c_anc_norm, h64, m64;
    uint h_buf, g_buf, q_fut, s_hat;
    uint s_cal_out, p_fut_out;

    uint d_bot, d_res, r_fut;
};

struct PsiRunParams {
    uint n_rows;
    uint has_c_anc;
};

inline float psi_silu(float x) {
    return x / (1.0f + exp(-clamp(x, -20.0f, 20.0f)));
}

inline float soa_dot_1row_dev(device const char4 *q_row4, device const half *d_row,
                              device const float4 *x4, uint cols4, uint lane) {
    float acc = 0.0f;
    for (uint i4 = lane; i4 < cols4; i4 += 32u) {
        const char4 q = q_row4[i4];
        const float d = float(d_row[i4 >> 3]);
        acc += d * dot(float4(q), x4[i4]);
    }
    return simd_sum(acc);
}

inline float soa_dot_1row_tg(device const char4 *q_row4, device const half *d_row,
                             threadgroup const float4 *x4, uint cols4, uint lane) {
    float acc = 0.0f;
    for (uint i4 = lane; i4 < cols4; i4 += 32u) {
        const char4 q = q_row4[i4];
        const float d = float(d_row[i4 >> 3]);
        acc += d * dot(float4(q), x4[i4]);
    }
    return simd_sum(acc);
}

inline float4 unpack_u4x4_bias8(ushort p) {
    return float4(float(int(p & 0xfu) - 8),
                  float(int((p >> 4) & 0xfu) - 8),
                  float(int((p >> 8) & 0xfu) - 8),
                  float(int(p >> 12) - 8));
}

inline void soa_q4_dot_nrow_dev(device const ushort *q_row2, device const half *d_row,
                                device const float4 *x_base4, uint cols4, uint n_rows,
                                uint lane, thread float (&acc)[8]) {
    for (uint r = 0; r < 8u; ++r) acc[r] = 0.0f;
    for (uint i4 = lane; i4 < cols4; i4 += 32u) {
        const float4 wv = unpack_u4x4_bias8(q_row2[i4]) * float(d_row[i4 >> 3]);
        acc[0] += dot(wv, x_base4[0u * cols4 + i4]);
        if (n_rows > 1u) acc[1] += dot(wv, x_base4[1u * cols4 + i4]);
        if (n_rows > 2u) acc[2] += dot(wv, x_base4[2u * cols4 + i4]);
        if (n_rows > 3u) acc[3] += dot(wv, x_base4[3u * cols4 + i4]);
        if (n_rows > 4u) acc[4] += dot(wv, x_base4[4u * cols4 + i4]);
        if (n_rows > 5u) acc[5] += dot(wv, x_base4[5u * cols4 + i4]);
        if (n_rows > 6u) acc[6] += dot(wv, x_base4[6u * cols4 + i4]);
        if (n_rows > 7u) acc[7] += dot(wv, x_base4[7u * cols4 + i4]);
    }
    for (uint r = 0; r < n_rows; ++r) acc[r] = simd_sum(acc[r]);
}

inline void soa_dot_nrow_dev(device const char4 *q_row4, device const half *d_row,
                             device const float4 *x_base4, uint cols4, uint n_rows,
                             uint lane, thread float (&acc)[8]) {
    for (uint r = 0; r < 8u; ++r) acc[r] = 0.0f;
    for (uint i4 = lane; i4 < cols4; i4 += 32u) {
        const char4 q = q_row4[i4];
        const float4 wv = float4(q) * float(d_row[i4 >> 3]);
        acc[0] += dot(wv, x_base4[0u * cols4 + i4]);
        if (n_rows > 1u) acc[1] += dot(wv, x_base4[1u * cols4 + i4]);
        if (n_rows > 2u) acc[2] += dot(wv, x_base4[2u * cols4 + i4]);
        if (n_rows > 3u) acc[3] += dot(wv, x_base4[3u * cols4 + i4]);
        if (n_rows > 4u) acc[4] += dot(wv, x_base4[4u * cols4 + i4]);
        if (n_rows > 5u) acc[5] += dot(wv, x_base4[5u * cols4 + i4]);
        if (n_rows > 6u) acc[6] += dot(wv, x_base4[6u * cols4 + i4]);
        if (n_rows > 7u) acc[7] += dot(wv, x_base4[7u * cols4 + i4]);
    }
    for (uint r = 0; r < n_rows; ++r) acc[r] = simd_sum(acc[r]);
}

// Fused Stage 1: RMSNorm all 7*nr inputs + c_anchor, AND compute h64 + m64 in parallel!
// Grid: (7*nr + 1 + 16) TGs of 256 threads (8 simdgroups/TG)
kernel void psi_fused_k1(device const uchar *w_buf  [[buffer(0)]],
                         device uchar       *io_buf [[buffer(1)]],
                         constant PsiLayoutOffsets &L [[buffer(2)]],
                         constant PsiRunParams     &P [[buffer(3)]],
                         uint tg   [[threadgroup_position_in_grid]],
                         uint tid  [[thread_index_in_threadgroup]],
                         uint sg   [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_s[8];
    const uint n_in = 7u * P.n_rows;
    if (tg < n_in) {
        const uint k = tg % 7u;
        device const float *src = (device const float *)(io_buf + L.raw_in) + size_t(tg) * 2048u;
        device const float *nw  = (device const float *)(w_buf  + L.in_norms) + size_t(k) * 2048u;
        device float       *dst = (device float *)(io_buf + L.x_norm) + size_t(tg) * 2048u;
        float sq = 0.0f;
        for (uint i = tid; i < 2048u; i += 256u) { float v = src[i]; sq += v * v; }
        sq = simd_sum(sq);
        if (lane == 0u) tg_s[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((tg_s[0]+tg_s[1]+tg_s[2]+tg_s[3]+tg_s[4]+tg_s[5]+tg_s[6]+tg_s[7]) * (1.0f / 2048.0f) + 1e-6f);
        for (uint i = tid; i < 2048u; i += 256u) dst[i] = src[i] * inv * nw[i];
    } else if (tg == n_in) {
        device float *dst = (device float *)(io_buf + L.c_anc_norm);
        if (P.has_c_anc == 0u) {
            for (uint i = tid; i < 2048u; i += 256u) dst[i] = 0.0f;
            return;
        }
        device const half  *src = (device const half *)(io_buf + L.c_anc_f16);
        device const float *nw  = (device const float *)(w_buf  + L.ctx_norm);
        float sq = 0.0f;
        for (uint i = tid; i < 2048u; i += 256u) { float v = float(src[i]); sq += v * v; }
        sq = simd_sum(sq);
        if (lane == 0u) tg_s[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((tg_s[0]+tg_s[1]+tg_s[2]+tg_s[3]+tg_s[4]+tg_s[5]+tg_s[6]+tg_s[7]) * (1.0f / 2048.0f) + 1e-6f);
        for (uint i = tid; i < 2048u; i += 256u) dst[i] = float(src[i]) * inv * nw[i];
    } else {
        // 16 TGs * 8 simdgroups = 128 rows: 0..63 = h64, 64..127 = m64
        const uint gid = (tg - (n_in + 1u)) * 8u + sg;
        if (gid < 64u) {
            device const char4 *qr = (device const char4 *)(w_buf + L.w_hist_down.qs) + size_t(gid) * (9984u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.w_hist_down.d)  + size_t(gid) * (9984u >> 5);
            const float v = soa_dot_1row_dev(qr, dr, (device const float4 *)(io_buf + L.r_fast), 9984u >> 2, lane);
            if (lane == 0u) ((device float *)(io_buf + L.h64))[gid] = psi_silu(v);
        } else if (gid < 128u) {
            const uint r = gid - 64u;
            device const char4 *qr = (device const char4 *)(w_buf + L.w_mres_down.qs) + size_t(r) * (9984u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.w_mres_down.d)  + size_t(r) * (9984u >> 5);
            const float v = soa_dot_1row_dev(qr, dr, (device const float4 *)(io_buf + L.m_res), 9984u >> 2, lane);
            if (lane == 0u) ((device float *)(io_buf + L.m64))[r] = psi_silu(v);
        }
    }
}

// Fused Stage 2: w_ctx + w_hist_up + w_mres_up + w_enc[576, 14336] + pos_emb -> h_buf[nr, 576]
// Grid: 144 TGs of 128 threads (4 simdgroups/TG = 576 simdgroups)
kernel void psi_fused_k2_enc(device const uchar *w_buf  [[buffer(0)]],
                             device uchar       *io_buf [[buffer(1)]],
                             constant PsiLayoutOffsets &L [[buffer(2)]],
                             constant PsiRunParams     &P [[buffer(3)]],
                             uint tg   [[threadgroup_position_in_grid]],
                             uint sg   [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint d = tg * 4u + sg;
    if (d >= 576u) return;

    float ctx_dot = 0.0f;
    if (P.has_c_anc != 0u) {
        device const char4 *qc = (device const char4 *)(w_buf + L.w_ctx.qs) + size_t(d) * (2048u >> 2);
        device const half  *dc = (device const half  *)(w_buf + L.w_ctx.d)  + size_t(d) * (2048u >> 5);
        ctx_dot = soa_dot_1row_dev(qc, dc, (device const float4 *)(io_buf + L.c_anc_norm), 2048u >> 2, lane);
    }
    // 64 cols = 16 float4s (lanes 0..15 active)
    float up_h = 0.0f, up_m = 0.0f;
    if (lane < 16u) {
        device const char4 *qh = (device const char4 *)(w_buf + L.w_hist_up.qs) + size_t(d) * 16u;
        device const half  *dh = (device const half  *)(w_buf + L.w_hist_up.d)  + size_t(d) * 2u;
        up_h = float(dh[lane >> 3]) * dot(float4(qh[lane]), ((device const float4 *)(io_buf + L.h64))[lane]);

        device const char4 *qm = (device const char4 *)(w_buf + L.w_mres_up.qs) + size_t(d) * 16u;
        device const half  *dm = (device const half  *)(w_buf + L.w_mres_up.d)  + size_t(d) * 2u;
        up_m = float(dm[lane >> 3]) * dot(float4(qm[lane]), ((device const float4 *)(io_buf + L.m64))[lane]);
    }
    up_h = simd_sum(up_h);
    up_m = simd_sum(up_m);

    device const ushort *qe = (device const ushort *)(w_buf + L.w_enc.qs) + size_t(d) * (14336u >> 2);
    device const half   *de = (device const half   *)(w_buf + L.w_enc.d)  + size_t(d) * (14336u >> 5);
    float acc[8];
    soa_q4_dot_nrow_dev(qe, de, (device const float4 *)(io_buf + L.x_norm), 14336u >> 2, P.n_rows, lane, acc);

    if (lane == 0u) {
        const float base_d = ((device const float *)(io_buf + L.pf_ctx_emb))[d]
                           + ((device const float *)(w_buf  + L.w_enc_bias))[d]
                           + ctx_dot + up_h + up_m;
        device const float *pe = (device const float *)(w_buf + L.pos_emb);
        device float *hb = (device float *)(io_buf + L.h_buf);
        for (uint r = 0; r < P.n_rows; ++r) {
            hb[r * 576u + d] = acc[r] + base_d + pe[r * 576u + d];
        }
    }
}

// Fused Stage 3: Entire BotLN+SiLU + ResBlock1 + ResBlock2 in on-chip threadgroup SRAM (0 DRAM barriers!)
// Grid: nr TGs of 256 threads (8 simdgroups/TG, 1 TG per token row r = 0..nr-1)
kernel void psi_fused_k3_resblocks_sram(device const uchar *w_buf  [[buffer(0)]],
                                        device uchar       *io_buf [[buffer(1)]],
                                        constant PsiLayoutOffsets &L [[buffer(2)]],
                                        constant PsiRunParams     &P [[buffer(3)]],
                                        uint r    [[threadgroup_position_in_grid]],
                                        uint tid  [[thread_index_in_threadgroup]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (r >= P.n_rows) return;
    threadgroup float tg_g[576];
    threadgroup float tg_r[288];
    threadgroup float tg_s[8];

    device const float *h_in = (device const float *)(io_buf + L.h_buf) + size_t(r) * 576u;
    for (uint i = tid; i < 576u; i += 256u) tg_g[i] = h_in[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ln_silu_tg = [&](threadgroup float *buf, uint dim, device const float *nw, device const float *nb) {
        float s = 0.0f;
        for (uint i = tid; i < dim; i += 256u) s += buf[i];
        s = simd_sum(s);
        if (lane == 0u) tg_s[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = (tg_s[0]+tg_s[1]+tg_s[2]+tg_s[3]+tg_s[4]+tg_s[5]+tg_s[6]+tg_s[7]) / float(dim);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vsq = 0.0f;
        for (uint i = tid; i < dim; i += 256u) { float d = buf[i] - mean; vsq += d * d; }
        vsq = simd_sum(vsq);
        if (lane == 0u) tg_s[sg] = vsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((tg_s[0]+tg_s[1]+tg_s[2]+tg_s[3]+tg_s[4]+tg_s[5]+tg_s[6]+tg_s[7]) / float(dim) + 1e-5f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < dim; i += 256u) {
            buf[i] = psi_silu((buf[i] - mean) * inv * nw[i] + nb[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    // 1. Bot LN + SiLU on tg_g[576]
    ln_silu_tg(tg_g, 576u, (device const float *)(w_buf + L.bot_norm_w), (device const float *)(w_buf + L.bot_norm_b));

    // 2. ResBlock 1: fc1 (576 -> 288) -> LN+SiLU -> fc2 (288 -> 576) + skip
    {
        device const float *b1 = (device const float *)(w_buf + L.res1_fc1_b);
        for (uint d = sg; d < 288u; d += 8u) {
            device const char4 *qr = (device const char4 *)(w_buf + L.res1_fc1.qs) + size_t(d) * (576u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.res1_fc1.d)  + size_t(d) * (576u >> 5);
            const float v = soa_dot_1row_tg(qr, dr, (threadgroup const float4 *)tg_g, 576u >> 2, lane);
            if (lane == 0u) tg_r[d] = v + b1[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ln_silu_tg(tg_r, 288u, (device const float *)(w_buf + L.res1_norm_w), (device const float *)(w_buf + L.res1_norm_b));

        device const float *b2 = (device const float *)(w_buf + L.res1_fc2_b);
        for (uint d = sg; d < 576u; d += 8u) {
            device const char4 *qr = (device const char4 *)(w_buf + L.res1_fc2.qs) + size_t(d) * (288u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.res1_fc2.d)  + size_t(d) * (288u >> 5);
            const float v = soa_dot_1row_tg(qr, dr, (threadgroup const float4 *)tg_r, 288u >> 2, lane);
            if (lane == 0u) tg_g[d] += v + b2[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. ResBlock 2: fc1 (576 -> 288) -> LN+SiLU -> fc2 (288 -> 576) + skip
    {
        device const float *b1 = (device const float *)(w_buf + L.res2_fc1_b);
        for (uint d = sg; d < 288u; d += 8u) {
            device const char4 *qr = (device const char4 *)(w_buf + L.res2_fc1.qs) + size_t(d) * (576u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.res2_fc1.d)  + size_t(d) * (576u >> 5);
            const float v = soa_dot_1row_tg(qr, dr, (threadgroup const float4 *)tg_g, 576u >> 2, lane);
            if (lane == 0u) tg_r[d] = v + b1[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ln_silu_tg(tg_r, 288u, (device const float *)(w_buf + L.res2_norm_w), (device const float *)(w_buf + L.res2_norm_b));

        device const float *b2 = (device const float *)(w_buf + L.res2_fc2_b);
        device float *g_out = (device float *)(io_buf + L.g_buf) + size_t(r) * 576u;
        for (uint d = sg; d < 576u; d += 8u) {
            device const char4 *qr = (device const char4 *)(w_buf + L.res2_fc2.qs) + size_t(d) * (288u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.res2_fc2.d)  + size_t(d) * (288u >> 5);
            const float v = soa_dot_1row_tg(qr, dr, (threadgroup const float4 *)tg_r, 288u >> 2, lane);
            if (lane == 0u) g_out[d] = tg_g[d] + v + b2[d];
        }
    }
}

// Fused Stage 4: b_all [9984, 576] (TGs 0..2495) + fused g_bar & w_fut_q & fut_LN+SiLU in SRAM (TGs 2496..2499)!
// Grid: 2500 TGs of 128 threads (4 simdgroups/TG)
kernel void psi_fused_k4_heads(device const uchar *w_buf  [[buffer(0)]],
                               device uchar       *io_buf [[buffer(1)]],
                               constant PsiLayoutOffsets &L [[buffer(2)]],
                               constant PsiRunParams     &P [[buffer(3)]],
                               uint tg   [[threadgroup_position_in_grid]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (tg < 2496u) {
        const uint idx = tg * 4u + sg;
        device const char4 *qr = (device const char4 *)(w_buf + L.b_all.qs) + size_t(idx) * (576u >> 2);
        device const half  *dr = (device const half  *)(w_buf + L.b_all.d)  + size_t(idx) * (576u >> 5);
        float acc[8];
        soa_dot_nrow_dev(qr, dr, (device const float4 *)(io_buf + L.g_buf), 576u >> 2, P.n_rows, lane, acc);
        if (lane == 0u) {
            const float b = ((device const float *)(w_buf + L.b_all_bias))[idx];
            device float *sh = (device float *)(io_buf + L.s_hat);
            for (uint r = 0; r < P.n_rows; ++r) sh[r * 9984u + idx] = acc[r] + b;
        }
    } else if (tg < 2500u) {
        // Horizon h = tg - 2496 (0..3): compute g_bar[576] -> w_fut_q[128, 576] -> LN+SiLU -> q_fut[h, 128]
        const uint h = tg - 2496u;
        threadgroup float tg_gbar[576];
        threadgroup float tg_q[128];
        threadgroup float tg_s[4];

        device const float *gb = (device const float *)(io_buf + L.g_buf);
        const float inv_nr = 1.0f / float(P.n_rows);
        for (uint i = tid; i < 576u; i += 128u) {
            float sum = 0.0f;
            for (uint r = 0; r < P.n_rows; ++r) sum += gb[r * 576u + i];
            tg_gbar[i] = sum * inv_nr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float *qb = (device const float *)(w_buf + L.w_fut_q_b) + h * 128u;
        for (uint d = sg; d < 128u; d += 4u) {
            const uint row = h * 128u + d;
            device const char4 *qr = (device const char4 *)(w_buf + L.w_fut_q.qs) + size_t(row) * (576u >> 2);
            device const half  *dr = (device const half  *)(w_buf + L.w_fut_q.d)  + size_t(row) * (576u >> 5);
            const float v = soa_dot_1row_tg(qr, dr, (threadgroup const float4 *)tg_gbar, 576u >> 2, lane);
            if (lane == 0u) tg_q[d] = v + qb[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // LayerNorm(128, eps=1e-5) + SiLU across the 128 threads (tid = 0..127)
        const float qv = tg_q[tid];
        float s = simd_sum(qv);
        if (lane == 0u) tg_s[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = (tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3]) * (1.0f / 128.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float diff = qv - mean;
        float vsq = simd_sum(diff * diff);
        if (lane == 0u) tg_s[sg] = vsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt((tg_s[0] + tg_s[1] + tg_s[2] + tg_s[3]) * (1.0f / 128.0f) + 1e-5f);

        device const float *nw = (device const float *)(w_buf + L.fut_q_norm_w);
        device const float *nb = (device const float *)(w_buf + L.fut_q_norm_b);
        ((device float *)(io_buf + L.q_fut))[h * 128u + tid] = psi_silu(diff * inv * nw[tid] + nb[tid]);
    }
}

// Fused Stage 5: Centering + calibration -> s_cal_out[nr, 9984] AND b_fut_basis[9984, 128] x tg_qfut[4, 128] -> p_fut_out[4, 9984]!
// Grid: 39 TGs of 256 threads (l = 0..38, e = 0..255 -> 9,984 threads total!)
kernel void psi_fused_k5_cal_and_fut(device const uchar *w_buf  [[buffer(0)]],
                                     device uchar       *io_buf [[buffer(1)]],
                                     constant PsiLayoutOffsets &L [[buffer(2)]],
                                     constant PsiRunParams     &P [[buffer(3)]],
                                     uint l    [[threadgroup_position_in_grid]],
                                     uint e    [[thread_index_in_threadgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (l >= 39u || e >= 256u) return;
    threadgroup float4 tg_qfut4[4 * 32]; // 4 horizons x 128 floats = 2 KB SRAM!
    threadgroup float  tg_s[8];

    // Cooperative load of q_fut[512 floats = 128 float4s] into SRAM
    if (e < 128u) {
        tg_qfut4[e] = ((device const float4 *)(io_buf + L.q_fut))[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint idx = l * 256u + e;
    const float ca = ((device const float *)(w_buf + L.cal_a))[l];
    const float cb = ((device const float *)(w_buf + L.cal_b))[l];
    device const float *sh = (device const float *)(io_buf + L.s_hat);
    device float       *sc_out = (device float *)(io_buf + L.s_cal_out);

    float s_pool = -1e30f;
    for (uint r = 0; r < P.n_rows; ++r) {
        const float v = sh[r * 9984u + idx];
        const float s = simd_sum(v);
        if (lane == 0u) tg_s[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = (tg_s[0]+tg_s[1]+tg_s[2]+tg_s[3]+tg_s[4]+tg_s[5]+tg_s[6]+tg_s[7]) * (1.0f / 256.0f);
        const float ctr = v - mean;
        if (ctr > s_pool) s_pool = ctr;
        sc_out[r * 9984u + idx] = ctr * ca + cb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Load b_fut_basis[idx, 0..127] ONCE into registers (32 char4s + 4 half scales) and dot against all 4 horizons in SRAM!
    device const char4 *qb = (device const char4 *)(w_buf + L.b_fut_basis.qs) + size_t(idx) * 32u;
    device const half  *db = (device const half  *)(w_buf + L.b_fut_basis.d)  + size_t(idx) * 4u;
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    for (uint blk = 0; blk < 4u; ++blk) {
        const float sc = float(db[blk]);
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        const uint base4 = blk * 8u;
        for (uint u = 0; u < 8u; ++u) {
            const float4 wv = float4(qb[base4 + u]);
            b0 += dot(wv, tg_qfut4[0u * 32u + base4 + u]);
            b1 += dot(wv, tg_qfut4[1u * 32u + base4 + u]);
            b2 += dot(wv, tg_qfut4[2u * 32u + base4 + u]);
            b3 += dot(wv, tg_qfut4[3u * 32u + base4 + u]);
        }
        dot0 += sc * b0;
        dot1 += sc * b1;
        dot2 += sc * b2;
        dot3 += sc * b3;
    }

    const float dots[4] = {dot0, dot1, dot2, dot3};
    const float rf = ((device const float *)(io_buf + L.r_fast))[idx];
    const float rs = ((device const float *)(io_buf + L.r_slow))[idx];
    const float pf = ((device const float *)(io_buf + L.pf_prior))[idx];
    const float mr = ((device const float *)(io_buf + L.m_res))[idx];
    device const float *b_fl  = (device const float *)(w_buf + L.bias_fut_layer);
    device const float *a_cur = (device const float *)(w_buf + L.fut_a_cur);
    device const float *a_ef  = (device const float *)(w_buf + L.fut_a_ef);
    device const float *a_es  = (device const float *)(w_buf + L.fut_a_es);
    device const float *a_pf  = (device const float *)(w_buf + L.fut_a_pf);
    device const float *a_mr  = (device const float *)(w_buf + L.fut_a_mres);
    device float *pf_out = (device float *)(io_buf + L.p_fut_out);

    for (uint h = 0; h < 4u; ++h) {
        const uint hl = h * 39u + l;
        const float u = dots[h] + b_fl[hl] + a_cur[hl] * s_pool + a_ef[hl] * rf + a_es[hl] * rs + a_pf[hl] * pf + a_mr[hl] * mr;
        pf_out[h * 9984u + idx] = 1.0f / (1.0f + exp(-clamp(u, -20.0f, 20.0f)));
    }
}
)MSL";

} // namespace

struct PsiMetalEngineOpaque {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> weight_buf = nil;
    id<MTLBuffer> io_buf = nil;
    id<MTLComputePipelineState> pso_k1 = nil;
    id<MTLComputePipelineState> pso_k2 = nil;
    id<MTLComputePipelineState> pso_k3 = nil;
    id<MTLComputePipelineState> pso_k4 = nil;
    id<MTLComputePipelineState> pso_k5 = nil;
    id<MTLCommandBuffer> inflight_cb = nil;
    PsiLayoutOffsets L{};
};

PsiMetalEngineOpaque *sm_psi_metal_create(struct ggml_backend *gpu, const PsiMetalWeightsView &wv) {
    if (!gpu || !ggml_backend_is_metal(gpu)) return nullptr;
    if (wv.d_bot != 576 || wv.d_res != 288 || wv.r_fut != 128 || wv.n_horizons != 4) return nullptr;

    @autoreleasepool {
        auto *bdev = ggml_backend_get_device(gpu);
        if (!bdev || !bdev->context) return nullptr;
        auto *mdev = static_cast<ggml_metal_device_t>(bdev->context);
        id<MTLDevice> device = (id<MTLDevice>)ggml_metal_device_get_obj(mdev);
        id<MTLCommandQueue> queue = (id<MTLCommandQueue>)ggml_metal_device_get_queue(mdev);
        if (!device || !queue) return nullptr;

        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(kPsiMetalShaderSrc) options:nil error:&err];
        if (!lib) {
            std::fprintf(stderr, "PsiMetalEngine: shader compile failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        auto make_pso = [&](NSString *name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return nil;
            NSError *perr = nil;
            id<MTLComputePipelineState> pso = sm_make_pipeline(device, fn, &perr);
            [fn release];
            return pso;
        };

        auto *eng = new PsiMetalEngineOpaque();
        eng->device = device;
        eng->queue  = queue;
        eng->pso_k1 = make_pso(@"psi_fused_k1");
        eng->pso_k2 = make_pso(@"psi_fused_k2_enc");
        eng->pso_k3 = make_pso(@"psi_fused_k3_resblocks_sram");
        eng->pso_k4 = make_pso(@"psi_fused_k4_heads");
        eng->pso_k5 = make_pso(@"psi_fused_k5_cal_and_fut");
        [lib release];

        if (!eng->pso_k1 || !eng->pso_k2 || !eng->pso_k3 || !eng->pso_k4 || !eng->pso_k5) {
            sm_psi_metal_free(eng);
            return nullptr;
        }

        const uint32_t d_bot = 576u, d_res = 288u, r_fut = 128u;
        PsiLayoutOffsets &L = eng->L;
        L.d_bot = d_bot; L.d_res = d_res; L.r_fut = r_fut;

        uint32_t wcur = 0;
        auto add_w = [&](uint32_t bytes) -> uint32_t {
            uint32_t off = align64(wcur);
            wcur = off + bytes;
            return off;
        };
        auto add_soa = [&](uint32_t rows, uint32_t cols) -> SoaMatOff {
            SoaMatOff m{};
            m.qs = add_w(rows * cols);
            m.d  = add_w(rows * (cols / 32u) * 2u);
            return m;
        };

        SoaMatOff w_enc_q4{};
        w_enc_q4.qs = add_w(d_bot * ((7u * kHidden) / 2u));
        w_enc_q4.d  = add_w(d_bot * ((7u * kHidden) / 32u) * 2u);
        L.w_enc       = w_enc_q4;
        L.w_ctx       = add_soa(d_bot, kHidden);
        L.w_hist_down = add_soa(64u, kOutDim);
        L.w_hist_up   = add_soa(d_bot, 64u);
        L.w_mres_down = add_soa(64u, kOutDim);
        L.w_mres_up   = add_soa(d_bot, 64u);
        L.res1_fc1    = add_soa(d_res, d_bot);
        L.res1_fc2    = add_soa(d_bot, d_res);
        L.res2_fc1    = add_soa(d_res, d_bot);
        L.res2_fc2    = add_soa(d_bot, d_res);
        L.b_all       = add_soa(kOutDim, d_bot);
        L.w_fut_q     = add_soa(kHorizons * r_fut, d_bot);
        L.b_fut_basis = add_soa(kOutDim, r_fut);

        L.in_norms       = add_w(7u * kHidden * 4u);
        L.ctx_norm       = add_w(kHidden * 4u);
        L.pos_emb        = add_w(kMaxRows * d_bot * 4u);
        L.w_enc_bias     = add_w(d_bot * 4u);
        L.bot_norm_w     = add_w(d_bot * 4u);
        L.bot_norm_b     = add_w(d_bot * 4u);
        L.res1_fc1_b     = add_w(d_res * 4u);
        L.res1_norm_w    = add_w(d_res * 4u);
        L.res1_norm_b    = add_w(d_res * 4u);
        L.res1_fc2_b     = add_w(d_bot * 4u);
        L.res2_fc1_b     = add_w(d_res * 4u);
        L.res2_norm_w    = add_w(d_res * 4u);
        L.res2_norm_b    = add_w(d_res * 4u);
        L.res2_fc2_b     = add_w(d_bot * 4u);
        L.b_all_bias     = add_w(kOutDim * 4u);
        L.cal_a          = add_w(kLayers * 4u);
        L.cal_b          = add_w(kLayers * 4u);
        L.w_fut_q_b      = add_w(kHorizons * r_fut * 4u);
        L.fut_q_norm_w   = add_w(r_fut * 4u);
        L.fut_q_norm_b   = add_w(r_fut * 4u);
        L.bias_fut_layer = add_w(kHorizons * kLayers * 4u);
        L.fut_a_cur      = add_w(kHorizons * kLayers * 4u);
        L.fut_a_ef       = add_w(kHorizons * kLayers * 4u);
        L.fut_a_es       = add_w(kHorizons * kLayers * 4u);
        L.fut_a_pf       = add_w(kHorizons * kLayers * 4u);
        L.fut_a_mres     = add_w(kHorizons * kLayers * 4u);
        const uint32_t w_total = align64(wcur);

        uint32_t icur = 0;
        auto add_io = [&](uint32_t bytes) -> uint32_t {
            uint32_t off = align64(icur);
            icur = off + bytes;
            return off;
        };
        L.raw_in     = add_io(kMaxRows * 7u * kHidden * 4u);
        L.c_anc_f16  = add_io(kHidden * 2u);
        L.pf_ctx_emb = add_io(d_bot * 4u);
        L.pf_prior   = add_io(kOutDim * 4u);
        L.r_fast     = add_io(kOutDim * 4u);
        L.r_slow     = add_io(kOutDim * 4u);
        L.m_res      = add_io(kOutDim * 4u);
        L.x_norm     = L.raw_in;
        L.c_anc_norm = add_io(kHidden * 4u);
        L.h64        = add_io(64u * 4u);
        L.m64        = add_io(64u * 4u);
        L.h_buf      = add_io(kMaxRows * d_bot * 4u);
        L.g_buf      = add_io(kMaxRows * d_bot * 4u);
        L.q_fut      = add_io(kHorizons * r_fut * 4u);
        L.s_hat      = add_io(kMaxRows * kOutDim * 4u);
        L.s_cal_out  = L.s_hat;
        L.p_fut_out  = add_io(kHorizons * kOutDim * 4u);
        const uint32_t io_total = align64(icur);

        eng->weight_buf = [device newBufferWithLength:w_total options:MTLResourceStorageModeShared];
        eng->io_buf     = [device newBufferWithLength:io_total options:MTLResourceStorageModeShared];
        if (!eng->weight_buf || !eng->io_buf) {
            sm_psi_metal_free(eng);
            return nullptr;
        }

        auto *wb = static_cast<uint8_t *>(eng->weight_buf.contents);
        std::memset(wb, 0, w_total);
        std::memset(eng->io_buf.contents, 0, io_total);

        unpack_aos_q8_to_soa_q4(wv.w_enc,       d_bot, 7u * kHidden, wb, L.w_enc);
        unpack_aos_q8_to_soa(wv.w_ctx,       d_bot, kHidden,      wb, L.w_ctx);
        unpack_aos_q8_to_soa(wv.w_hist_down, 64u,   kOutDim,      wb, L.w_hist_down);
        unpack_aos_q8_to_soa(wv.w_hist_up,   d_bot, 64u,          wb, L.w_hist_up);
        unpack_aos_q8_to_soa(wv.w_mres_down, 64u,   kOutDim,      wb, L.w_mres_down);
        unpack_aos_q8_to_soa(wv.w_mres_up,   d_bot, 64u,          wb, L.w_mres_up);
        unpack_aos_q8_to_soa(wv.res1_fc1,    d_res, d_bot,        wb, L.res1_fc1);
        unpack_aos_q8_to_soa(wv.res1_fc2,    d_bot, d_res,        wb, L.res1_fc2);
        unpack_aos_q8_to_soa(wv.res2_fc1,    d_res, d_bot,        wb, L.res2_fc1);
        unpack_aos_q8_to_soa(wv.res2_fc2,    d_bot, d_res,        wb, L.res2_fc2);
        unpack_aos_q8_to_soa(wv.b_all,       kOutDim, d_bot,      wb, L.b_all);
        unpack_aos_q8_to_soa(wv.w_fut_q,     kHorizons * r_fut, d_bot, wb, L.w_fut_q);
        unpack_aos_q8_to_soa(wv.b_fut_basis, kOutDim, r_fut,      wb, L.b_fut_basis);

        for (uint32_t k = 0; k < 7u; ++k)
            std::memcpy(wb + L.in_norms + k * kHidden * 4u, wv.in_norms[k], kHidden * 4u);
        std::memcpy(wb + L.ctx_norm,       wv.ctx_norm,       kHidden * 4u);
        std::memcpy(wb + L.pos_emb,        wv.pos_emb,        kMaxRows * d_bot * 4u);
        std::memcpy(wb + L.w_enc_bias,     wv.w_enc_bias,     d_bot * 4u);
        std::memcpy(wb + L.bot_norm_w,     wv.bot_norm_w,     d_bot * 4u);
        std::memcpy(wb + L.bot_norm_b,     wv.bot_norm_b,     d_bot * 4u);
        std::memcpy(wb + L.res1_fc1_b,     wv.res1_fc1_b,     d_res * 4u);
        std::memcpy(wb + L.res1_norm_w,    wv.res1_norm_w,    d_res * 4u);
        std::memcpy(wb + L.res1_norm_b,    wv.res1_norm_b,    d_res * 4u);
        std::memcpy(wb + L.res1_fc2_b,     wv.res1_fc2_b,     d_bot * 4u);
        std::memcpy(wb + L.res2_fc1_b,     wv.res2_fc1_b,     d_res * 4u);
        std::memcpy(wb + L.res2_norm_w,    wv.res2_norm_w,    d_res * 4u);
        std::memcpy(wb + L.res2_norm_b,    wv.res2_norm_b,    d_res * 4u);
        std::memcpy(wb + L.res2_fc2_b,     wv.res2_fc2_b,     d_bot * 4u);
        std::memcpy(wb + L.b_all_bias,     wv.b_all_bias,     kOutDim * 4u);
        std::memcpy(wb + L.cal_a,          wv.cal_a,          kLayers * 4u);
        std::memcpy(wb + L.cal_b,          wv.cal_b,          kLayers * 4u);
        std::memcpy(wb + L.w_fut_q_b,      wv.w_fut_q_b,      kHorizons * r_fut * 4u);
        std::memcpy(wb + L.fut_q_norm_w,   wv.fut_q_norm_w,   r_fut * 4u);
        std::memcpy(wb + L.fut_q_norm_b,   wv.fut_q_norm_b,   r_fut * 4u);
        std::memcpy(wb + L.bias_fut_layer, wv.bias_fut_layer, kHorizons * kLayers * 4u);
        std::memcpy(wb + L.fut_a_cur,      wv.fut_a_cur,      kHorizons * kLayers * 4u);
        std::memcpy(wb + L.fut_a_ef,       wv.fut_a_ef,       kHorizons * kLayers * 4u);
        std::memcpy(wb + L.fut_a_es,       wv.fut_a_es,       kHorizons * kLayers * 4u);
        std::memcpy(wb + L.fut_a_pf,       wv.fut_a_pf,       kHorizons * kLayers * 4u);
        std::memcpy(wb + L.fut_a_mres,     wv.fut_a_mres,     kHorizons * kLayers * 4u);

        return eng;
    }
}

void sm_psi_metal_free(PsiMetalEngineOpaque *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (eng->inflight_cb) { [eng->inflight_cb waitUntilCompleted]; [eng->inflight_cb release]; eng->inflight_cb = nil; }
        if (eng->pso_k1) [eng->pso_k1 release];
        if (eng->pso_k2) [eng->pso_k2 release];
        if (eng->pso_k3) [eng->pso_k3 release];
        if (eng->pso_k4) [eng->pso_k4 release];
        if (eng->pso_k5) [eng->pso_k5 release];
        if (eng->weight_buf) [eng->weight_buf release];
        if (eng->io_buf)     [eng->io_buf release];
        delete eng;
    }
}

void sm_psi_metal_set_static_prior(PsiMetalEngineOpaque *eng, const float *pf_ctx_emb_576, const float *pf_prior_9984) {
    if (!eng || !eng->io_buf) return;
    auto *io = static_cast<uint8_t *>(eng->io_buf.contents);
    if (pf_ctx_emb_576) std::memcpy(io + eng->L.pf_ctx_emb, pf_ctx_emb_576, eng->L.d_bot * 4u);
    if (pf_prior_9984)  std::memcpy(io + eng->L.pf_prior,   pf_prior_9984,  kOutDim * 4u);
}

float *sm_psi_metal_raw_in_ptr(PsiMetalEngineOpaque *eng) {
    return (eng && eng->io_buf) ? reinterpret_cast<float *>(static_cast<uint8_t *>(eng->io_buf.contents) + eng->L.raw_in) : nullptr;
}
uint16_t *sm_psi_metal_c_anc_ptr(PsiMetalEngineOpaque *eng) {
    return (eng && eng->io_buf) ? reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(eng->io_buf.contents) + eng->L.c_anc_f16) : nullptr;
}
float *sm_psi_metal_s_cal_ptr(PsiMetalEngineOpaque *eng) {
    return (eng && eng->io_buf) ? reinterpret_cast<float *>(static_cast<uint8_t *>(eng->io_buf.contents) + eng->L.s_cal_out) : nullptr;
}
float *sm_psi_metal_p_fut_ptr(PsiMetalEngineOpaque *eng) {
    return (eng && eng->io_buf) ? reinterpret_cast<float *>(static_cast<uint8_t *>(eng->io_buf.contents) + eng->L.p_fut_out) : nullptr;
}

bool sm_psi_metal_submit(PsiMetalEngineOpaque *eng, int n_rows_in, bool has_c_anc,
                         const float *r_fast_9984, const float *r_slow_9984, const float *m_res_9984) {
    if (!eng || !eng->weight_buf || !eng->io_buf || n_rows_in <= 0) return false;
    const uint32_t nr = uint32_t(std::clamp(n_rows_in, 1, int(kMaxRows)));
    const PsiLayoutOffsets &L = eng->L;

    @autoreleasepool {
        if (eng->inflight_cb) {
            [eng->inflight_cb waitUntilCompleted];
            [eng->inflight_cb release];
            eng->inflight_cb = nil;
        }
        auto *io = static_cast<uint8_t *>(eng->io_buf.contents);
        if (r_fast_9984) std::memcpy(io + L.r_fast, r_fast_9984, kOutDim * 4u);
        if (r_slow_9984) std::memcpy(io + L.r_slow, r_slow_9984, kOutDim * 4u);
        if (m_res_9984)  std::memcpy(io + L.m_res,  m_res_9984,  kOutDim * 4u);

        id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
        if (!cb) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;

        PsiRunParams P{}; P.n_rows = nr; P.has_c_anc = has_c_anc ? 1u : 0u;
        [enc setBuffer:eng->weight_buf offset:0 atIndex:0];
        [enc setBuffer:eng->io_buf     offset:0 atIndex:1];
        [enc setBytes:&L length:sizeof(L) atIndex:2];
        [enc setBytes:&P length:sizeof(P) atIndex:3];

        // 1. RMSNorm inputs + h64 + m64
        [enc setComputePipelineState:eng->pso_k1];
        [enc dispatchThreadgroups:MTLSizeMake(7u * nr + 1u + 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. w_ctx + up + w_enc + pos_emb -> h_buf
        [enc setComputePipelineState:eng->pso_k2];
        [enc dispatchThreadgroups:MTLSizeMake(144, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. Fused BotLN+SiLU + ResBlock1 + ResBlock2 in SRAM -> g_buf
        [enc setComputePipelineState:eng->pso_k3];
        [enc dispatchThreadgroups:MTLSizeMake(nr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 4. b_all + fused g_bar & w_fut_q & fut_LN+SiLU in SRAM -> s_hat, q_fut
        [enc setComputePipelineState:eng->pso_k4];
        [enc dispatchThreadgroups:MTLSizeMake(2500, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 5. Centering + calibration + b_fut_basis x 4 horizons in SRAM -> s_cal_out, p_fut_out
        [enc setComputePipelineState:eng->pso_k5];
        [enc dispatchThreadgroups:MTLSizeMake(39, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        eng->inflight_cb = [cb retain];
        [cb commit];
        return true;
    }
}

bool sm_psi_metal_wait(PsiMetalEngineOpaque *eng) {
    if (!eng || !eng->inflight_cb) return false;
    @autoreleasepool {
        [eng->inflight_cb waitUntilCompleted];
        const bool ok = (eng->inflight_cb.status == MTLCommandBufferStatusCompleted);
        [eng->inflight_cb release];
        eng->inflight_cb = nil;
        return ok;
    }
}

bool sm_psi_metal_has_inflight(PsiMetalEngineOpaque *eng) {
    return eng && eng->inflight_cb != nil;
}

bool sm_psi_metal_run(PsiMetalEngineOpaque *eng, int n_rows_in, bool has_c_anc,
                      const float *r_fast_9984, const float *r_slow_9984, const float *m_res_9984) {
    if (!sm_psi_metal_submit(eng, n_rows_in, has_c_anc, r_fast_9984, r_slow_9984, m_res_9984))
        return false;
    return sm_psi_metal_wait(eng);
}

} // namespace qwenedge::native::metal
