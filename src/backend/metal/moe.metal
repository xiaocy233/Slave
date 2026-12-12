// Zero-spill MoE gate+up and down kernels with four-token expert deduplication
// (eight-token blocks use two independently indexed groups of four),
// single-token fast path, bitwise sign unpacking, and factored subblock scales.

inline float4 sm_sign4_lo_unscaled(uchar4 b, uchar s) {
    return select(float4(b), -float4(b), int4(uchar4(s & 1, s & 2, s & 4, s & 8)) != 0);
}
inline float4 sm_sign4_hi_unscaled(uchar4 b, uchar s) {
    return select(float4(b), -float4(b), int4(uchar4(s & 16, s & 32, s & 64, s & 128)) != 0);
}

inline void sm_unpack4_q4_K(device const block_q4_K *xb, short il, thread float &scale,
                            thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    short is = (il / 4) * 2;
    device const uchar *q = xb->qs + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float d = float(xb->d) * (il < 2 ? 1.0f : 1.0f / 16.0f);
    const float dl = d * float(sc.x);
    const float ml = float(xb->dmin) * float(sc.y);
    const uchar mask = il < 2 ? 0x0F : 0xF0;
    scale = 1.0f;
    w0 = fma(dl, float4(*(device const packed_uchar4 *)(q +  0) & mask), float4(-ml));
    w1 = fma(dl, float4(*(device const packed_uchar4 *)(q +  4) & mask), float4(-ml));
    w2 = fma(dl, float4(*(device const packed_uchar4 *)(q +  8) & mask), float4(-ml));
    w3 = fma(dl, float4(*(device const packed_uchar4 *)(q + 12) & mask), float4(-ml));
}

inline void sm_unpack4_q5_K(device const block_q5_K *xb, short il, thread float &scale,
                            thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    short is = (il / 4) * 2;
    device const uchar *q = xb->qs + 32 * (il / 4) + 16 * (il & 1);
    device const uchar *qh = xb->qh + 16 * (il & 1);
    uchar ul = uchar(1 << (il / 2));
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float d = float(xb->d) * (il < 2 ? 1.0f : 1.0f / 16.0f);
    const float dl = d * float(sc.x);
    const float ml = float(xb->dmin) * float(sc.y);
    const uchar mask = il < 2 ? 0x0F : 0xF0;
    const float qh_val = il < 2 ? 16.0f : 256.0f;
    uchar4 l0 = *(device const packed_uchar4 *)(q +  0) & mask, h0 = *(device const packed_uchar4 *)(qh +  0);
    uchar4 l1 = *(device const packed_uchar4 *)(q +  4) & mask, h1 = *(device const packed_uchar4 *)(qh +  4);
    uchar4 l2 = *(device const packed_uchar4 *)(q +  8) & mask, h2 = *(device const packed_uchar4 *)(qh +  8);
    uchar4 l3 = *(device const packed_uchar4 *)(q + 12) & mask, h3 = *(device const packed_uchar4 *)(qh + 12);
    scale = 1.0f;
    w0 = fma(dl, float4(l0) + select(float4(0.f), float4(qh_val), int4(h0 & ul) != 0), float4(-ml));
    w1 = fma(dl, float4(l1) + select(float4(0.f), float4(qh_val), int4(h1 & ul) != 0), float4(-ml));
    w2 = fma(dl, float4(l2) + select(float4(0.f), float4(qh_val), int4(h2 & ul) != 0), float4(-ml));
    w3 = fma(dl, float4(l3) + select(float4(0.f), float4(qh_val), int4(h3 & ul) != 0), float4(-ml));
}

inline void sm_unpack4_q6_K(device const block_q6_K *xb, short il, thread float &scale,
                            thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    const float d_all = float(xb->d);
    device const uchar *ql = xb->ql + 64 * (il / 8) + 32 * ((il / 2) & 1) + 16 * (il & 1);
    device const uchar *qh = xb->qh + 32 * (il / 8) + 16 * (il & 1);
    const float sc = float(xb->scales[(il & 1) + 2 * (il / 2)]);
    const short quad = (il / 2) & 3;
    const ushort lshift = quad >= 2 ? 4 : 0;
    const ushort hshift = ushort(2 * quad);
    scale = d_all * sc;
    uchar4 l0 = (*(device const packed_uchar4 *)(ql +  0) >> lshift) & 0x0F;
    uchar4 l1 = (*(device const packed_uchar4 *)(ql +  4) >> lshift) & 0x0F;
    uchar4 l2 = (*(device const packed_uchar4 *)(ql +  8) >> lshift) & 0x0F;
    uchar4 l3 = (*(device const packed_uchar4 *)(ql + 12) >> lshift) & 0x0F;
    uchar4 h0 = ((*(device const packed_uchar4 *)(qh +  0) >> hshift) & 0x03) << 4;
    uchar4 h1 = ((*(device const packed_uchar4 *)(qh +  4) >> hshift) & 0x03) << 4;
    uchar4 h2 = ((*(device const packed_uchar4 *)(qh +  8) >> hshift) & 0x03) << 4;
    uchar4 h3 = ((*(device const packed_uchar4 *)(qh + 12) >> hshift) & 0x03) << 4;
    w0 = float4(l0 | h0) - 32.f;
    w1 = float4(l1 | h1) - 32.f;
    w2 = float4(l2 | h2) - 32.f;
    w3 = float4(l3 | h3) - 32.f;
}

inline void sm_unpack4_iq3_xxs(device const block_iq3_xxs *xb, short il, thread float &scale,
                               thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    const short ib32 = il / 2;
    const short half16 = il & 1;
    device const uchar *q3 = xb->qs + 8 * ib32 + 4 * half16;
    device const ushort *gas = (device const ushort *)(xb->qs + QK_K / 4) + 2 * ib32;
    const uint aux32 = uint(gas[0]) | (uint(gas[1]) << 16);
    scale = float(xb->d) * (0.5f + float(aux32 >> 28)) * 0.5f;
    const uchar s0 = ksigns_iq2xs[(aux32 >> (14 * half16)) & 127];
    const uchar s1 = ksigns_iq2xs[(aux32 >> (14 * half16 + 7)) & 127];
    w0 = sm_sign4_lo_unscaled(as_type<uchar4>(iq3xxs_grid[q3[0]]), s0);
    w1 = sm_sign4_hi_unscaled(as_type<uchar4>(iq3xxs_grid[q3[1]]), s0);
    w2 = sm_sign4_lo_unscaled(as_type<uchar4>(iq3xxs_grid[q3[2]]), s1);
    w3 = sm_sign4_hi_unscaled(as_type<uchar4>(iq3xxs_grid[q3[3]]), s1);
}

inline void sm_unpack4_iq3_s(device const block_iq3_s *xb, short il, thread float &scale,
                             thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    const short ib32 = il / 2;
    const short half16 = il & 1;
    device const uchar *qs = xb->qs + 8 * ib32 + 4 * half16;
    device const uchar *signs = xb->signs + 4 * ib32 + 2 * half16;
    const uint qh = uint(xb->qh[ib32] >> (4 * half16));
    scale = float(xb->d) * float(1 + 2 * ((xb->scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf));
    const uchar s0 = signs[0], s1 = signs[1];
    w0 = sm_sign4_lo_unscaled(as_type<uchar4>(iq3s_grid[uint(qs[0]) | ((qh << 8) & 256u)]), s0);
    w1 = sm_sign4_hi_unscaled(as_type<uchar4>(iq3s_grid[uint(qs[1]) | ((qh << 7) & 256u)]), s0);
    w2 = sm_sign4_lo_unscaled(as_type<uchar4>(iq3s_grid[uint(qs[2]) | ((qh << 6) & 256u)]), s1);
    w3 = sm_sign4_hi_unscaled(as_type<uchar4>(iq3s_grid[uint(qs[3]) | ((qh << 5) & 256u)]), s1);
}

inline void sm_unpack4_iq2_s(device const block_iq2_s *xb, short il, thread float &scale,
                             thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    const short ib32 = il / 2;
    const short half16 = il & 1;
    device const uchar *qs = xb->qs + 4 * ib32 + 2 * half16;
    device const uchar *signs = qs + QK_K / 8;
    const uint qh = uint(xb->qh[ib32] >> (4 * half16));
    scale = float(xb->d) * (0.5f + float((xb->scales[ib32] >> (4 * half16)) & 0xf)) * 0.25f;
    const uchar s0 = signs[0], s1 = signs[1];
    ulong g0 = iq2s_grid[uint(qs[0]) | ((qh << 8) & 0x300u)];
    ulong g1 = iq2s_grid[uint(qs[1]) | ((qh << 6) & 0x300u)];
    w0 = sm_sign4_lo_unscaled(as_type<uchar4>(uint(g0)), s0);
    w1 = sm_sign4_hi_unscaled(as_type<uchar4>(uint(g0 >> 32)), s0);
    w2 = sm_sign4_lo_unscaled(as_type<uchar4>(uint(g1)), s1);
    w3 = sm_sign4_hi_unscaled(as_type<uchar4>(uint(g1 >> 32)), s1);
}

inline float4 sm_iq4_vec_unscaled(uint u) {
    return float4(float(kvalues_iq4nl[u & 0xf]), float(kvalues_iq4nl[(u >> 8) & 0xf]),
                  float(kvalues_iq4nl[(u >> 16) & 0xf]), float(kvalues_iq4nl[(u >> 24) & 0xf]));
}
inline void sm_unpack4_iq4_xs(device const block_iq4_xs *xb, short il, thread float &scale,
                              thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    const short ib32 = il / 2;
    const ushort shift = ushort(4 * (il & 1));
    const uint4 q4 = (*(device const packed_uint4 *)((device const uint32_t *)xb->qs + 4 * ib32)) >> shift;
    const int ls = ((xb->scales_l[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf) | (((xb->scales_h >> (2 * ib32)) & 3) << 4);
    scale = float(xb->d) * float(ls - 32);
    w0 = sm_iq4_vec_unscaled(q4.x);
    w1 = sm_iq4_vec_unscaled(q4.y);
    w2 = sm_iq4_vec_unscaled(q4.z);
    w3 = sm_iq4_vec_unscaled(q4.w);
}

inline float sm_dot16(device const float *ptr, float4 w0, float4 w1, float4 w2, float4 w3) {
    device const float4 *v = (device const float4 *)ptr;
    return dot(v[0], w0) + dot(v[1], w1) + dot(v[2], w2) + dot(v[3], w3);
}

inline float sm_dot16_reg(float4 v0, float4 v1, float4 v2, float4 v3,
                          float4 w0, float4 w1, float4 w2, float4 w3) {
    return dot(v0, w0) + dot(v1, w1) + dot(v2, w2) + dot(v3, w3);
}

// Several independent output rows share a SIMD group when W < 32.
// Preserve the original reduction exactly for the default 32-lane variant.
template<uint W> inline float sm_expert_sum(float value) {
    if (W == 32) return simd_sum(value);
    for (uint delta = W / 2; delta; delta /= 2)
        value += simd_shuffle_down(value, delta);
    return value;
}

// Explicit job count allows a partial final group of four tokens.
struct SmExpertArgs { uint x, y, z, w, jobs; };

template<typename Block,
         void (*unpack)(device const Block *, short, thread float &, thread float4 &, thread float4 &, thread float4 &, thread float4 &), uint W = 32>
inline void sm_gate_row(device float *mid, device const float *x, device const int *ids,
                        device const Block *gate, device const Block *up, device const int *active,
                        constant SmExpertArgs &a, uint3 g, uint lane, uint sg) {
    uint row = (g.x * 4 + sg) * (32 / W) + lane / W;
    lane %= W;
    if (row >= a.y) return;
    if (a.w >= 2) {
        const bool wide = a.w >= 4;
        const uint jobs = a.jobs;
        const uint step = (a.w == 3 || a.w == 5) ? 8u : jobs;
        for (uint jy = g.y; jy < jobs; jy += step) {
            int2 job = ((device const int2 *)active)[jy];
            if (job.x < 0) break;
            const uint token_base = wide ? (uint(job.x) & 1u) * 4u : 0u;
            const uint expert = wide ? uint(job.x) / 2u : uint(job.x);
            device const float *group_x = x + size_t(token_base) * a.x;
            device float *group_mid = mid + size_t(token_base) * a.z * a.y;
            uchar4 slots = as_type<uchar4>(job.y);
            uint blocks = a.x / 256;
            size_t base = (size_t(expert) * a.y + row) * blocks;
            uint mask = (slots.x < 8 ? 1u : 0u) | (slots.y < 8 ? 2u : 0u) |
                        (slots.z < 8 ? 4u : 0u) | (slots.w < 8 ? 8u : 0u);
            if (mask && (mask & (mask - 1u)) == 0u) {
                uint tok = ctz(mask);
                uint sl = tok == 0 ? slots.x : (tok == 1 ? slots.y : (tok == 2 ? slots.z : slots.w));
                device const float *xt = group_x + size_t(tok) * a.x;
                float gs = 0.f, us = 0.f;
                for (uint j = lane; j < a.x / 16; j += W) {
                    device const float4 *vp = (device const float4 *)(xt + 16 * j);
                    float4 vx0 = vp[0], vx1 = vp[1], vx2 = vp[2], vx3 = vp[3];
                    float sc;
                    float4 w0, w1, w2, w3;
                    unpack(gate + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
                    gs = fma(sc, sm_dot16_reg(vx0, vx1, vx2, vx3, w0, w1, w2, w3), gs);
                    unpack(up + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
                    us = fma(sc, sm_dot16_reg(vx0, vx1, vx2, vx3, w0, w1, w2, w3), us);
                }
                gs = sm_expert_sum<W>(gs);
                us = sm_expert_sum<W>(us);
                if (!lane) group_mid[(size_t(tok) * a.z + sl) * a.y + row] = (gs / (1.f + exp(-gs))) * us;
                continue;
            }
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
            float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
            for (uint j = lane; j < a.x / 16; j += W) {
                float sc;
                float4 w0, w1, w2, w3;
                unpack(gate + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
                if (slots.x < 8) g0 = fma(sc, sm_dot16(group_x + 0 * size_t(a.x) + 16 * j, w0, w1, w2, w3), g0);
                if (slots.y < 8) g1 = fma(sc, sm_dot16(group_x + 1 * size_t(a.x) + 16 * j, w0, w1, w2, w3), g1);
                if (slots.z < 8) g2 = fma(sc, sm_dot16(group_x + 2 * size_t(a.x) + 16 * j, w0, w1, w2, w3), g2);
                if (slots.w < 8) g3 = fma(sc, sm_dot16(group_x + 3 * size_t(a.x) + 16 * j, w0, w1, w2, w3), g3);

                unpack(up + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
                if (slots.x < 8) u0 = fma(sc, sm_dot16(group_x + 0 * size_t(a.x) + 16 * j, w0, w1, w2, w3), u0);
                if (slots.y < 8) u1 = fma(sc, sm_dot16(group_x + 1 * size_t(a.x) + 16 * j, w0, w1, w2, w3), u1);
                if (slots.z < 8) u2 = fma(sc, sm_dot16(group_x + 2 * size_t(a.x) + 16 * j, w0, w1, w2, w3), u2);
                if (slots.w < 8) u3 = fma(sc, sm_dot16(group_x + 3 * size_t(a.x) + 16 * j, w0, w1, w2, w3), u3);
            }
            if (slots.x < 8) { float gs = sm_expert_sum<W>(g0), us = sm_expert_sum<W>(u0); if (!lane) group_mid[(0 * a.z + slots.x) * a.y + row] = (gs / (1.f + exp(-gs))) * us; }
            if (slots.y < 8) { float gs = sm_expert_sum<W>(g1), us = sm_expert_sum<W>(u1); if (!lane) group_mid[(1 * a.z + slots.y) * a.y + row] = (gs / (1.f + exp(-gs))) * us; }
            if (slots.z < 8) { float gs = sm_expert_sum<W>(g2), us = sm_expert_sum<W>(u2); if (!lane) group_mid[(2 * a.z + slots.z) * a.y + row] = (gs / (1.f + exp(-gs))) * us; }
            if (slots.w < 8) { float gs = sm_expert_sum<W>(g3), us = sm_expert_sum<W>(u3); if (!lane) group_mid[(3 * a.z + slots.w) * a.y + row] = (gs / (1.f + exp(-gs))) * us; }
        }
        return;
    }
    uint token = g.z, k = g.y;
    if (a.w == 1 && token >= uint(*active)) return;
    int id = ids[token * a.z + k];
    if (id < 0) return;
    uint blocks = a.x / 256;
    size_t base = (size_t(id) * a.y + row) * blocks;
    device const float *xt = x + size_t(token) * a.x;
    float gate_sum = 0.f, up_sum = 0.f;
    for (uint j = lane; j < a.x / 16; j += W) {
        device const float4 *vp = (device const float4 *)(xt + 16 * j);
        float4 vx0 = vp[0], vx1 = vp[1], vx2 = vp[2], vx3 = vp[3];
        float sc;
        float4 w0, w1, w2, w3;
        unpack(gate + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
        gate_sum = fma(sc, sm_dot16_reg(vx0, vx1, vx2, vx3, w0, w1, w2, w3), gate_sum);
        unpack(up + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
        up_sum = fma(sc, sm_dot16_reg(vx0, vx1, vx2, vx3, w0, w1, w2, w3), up_sum);
    }
    gate_sum = sm_expert_sum<W>(gate_sum);
    up_sum = sm_expert_sum<W>(up_sum);
    if (!lane) mid[(size_t(token) * a.z + k) * a.y + row] = (gate_sum / (1.f + exp(-gate_sum))) * up_sum;
}

template<typename Block,
         void (*unpack)(device const Block *, short, thread float &, thread float4 &, thread float4 &, thread float4 &, thread float4 &), uint W = 32>
inline void sm_down_row(device float *out, device const float *mid, device const Block *down,
                        device const int2 *jobs, constant SmExpertArgs &a, uint3 g, uint lane, uint sg) {
    uint row = (g.x * 4 + sg) * (32 / W) + lane / W;
    lane %= W;
    if (row >= a.y) return;
    uint blocks = a.x / 256;
    if (a.w < 2) {
        uint token = g.z, k = g.y;
        int id = ((device const int *)jobs)[token * a.z + k];
        if (id < 0) return;
        size_t base = (size_t(id) * a.y + row) * blocks;
        device const float *mt = mid + (size_t(token) * a.z + k) * a.x;
        float ds = 0.f;
        for (uint j = lane; j < a.x / 16; j += W) {
            float sc;
            float4 w0, w1, w2, w3;
            unpack(down + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
            ds = fma(sc, sm_dot16(mt + 16 * j, w0, w1, w2, w3), ds);
        }
        ds = sm_expert_sum<W>(ds);
        if (!lane) out[(size_t(token) * a.z + k) * a.y + row] = ds;
        return;
    }
    const bool wide = a.w >= 4;
    const uint jobs_count = a.jobs;
    const uint step = (a.w == 3 || a.w == 5) ? 8u : jobs_count;
    for (uint jy = g.y; jy < jobs_count; jy += step) {
        int2 job = jobs[jy];
        if (job.x < 0) break;
        const uint token_base = wide ? (uint(job.x) & 1u) * 4u : 0u;
        const uint expert = wide ? uint(job.x) / 2u : uint(job.x);
        device const float *group_mid = mid + size_t(token_base) * a.z * a.x;
        device float *group_out = out + size_t(token_base) * a.z * a.y;
        uchar4 slots = as_type<uchar4>(job.y);
        size_t base = (size_t(expert) * a.y + row) * blocks;
        uint mask = (slots.x < 8 ? 1u : 0u) | (slots.y < 8 ? 2u : 0u) |
                    (slots.z < 8 ? 4u : 0u) | (slots.w < 8 ? 8u : 0u);
        if (mask && (mask & (mask - 1u)) == 0u) {
            uint tok = ctz(mask);
            uint sl = tok == 0 ? slots.x : (tok == 1 ? slots.y : (tok == 2 ? slots.z : slots.w));
            device const float *mt = group_mid + (size_t(tok) * a.z + sl) * a.x;
            float ds = 0.f;
            for (uint j = lane; j < a.x / 16; j += W) {
                float sc;
                float4 w0, w1, w2, w3;
                unpack(down + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
                ds = fma(sc, sm_dot16(mt + 16 * j, w0, w1, w2, w3), ds);
            }
            ds = sm_expert_sum<W>(ds);
            if (!lane) group_out[(size_t(tok) * a.z + sl) * a.y + row] = ds;
            continue;
        }
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        for (uint j = lane; j < a.x / 16; j += W) {
            float sc;
            float4 w0, w1, w2, w3;
            unpack(down + base + j / 16, short(j % 16), sc, w0, w1, w2, w3);
            if (slots.x < 8) d0 = fma(sc, sm_dot16(group_mid + (0 * a.z + slots.x) * size_t(a.x) + 16 * j, w0, w1, w2, w3), d0);
            if (slots.y < 8) d1 = fma(sc, sm_dot16(group_mid + (1 * a.z + slots.y) * size_t(a.x) + 16 * j, w0, w1, w2, w3), d1);
            if (slots.z < 8) d2 = fma(sc, sm_dot16(group_mid + (2 * a.z + slots.z) * size_t(a.x) + 16 * j, w0, w1, w2, w3), d2);
            if (slots.w < 8) d3 = fma(sc, sm_dot16(group_mid + (3 * a.z + slots.w) * size_t(a.x) + 16 * j, w0, w1, w2, w3), d3);
        }
        if (slots.x < 8) { float ds = sm_expert_sum<W>(d0); if (!lane) group_out[(0 * a.z + slots.x) * a.y + row] = ds; }
        if (slots.y < 8) { float ds = sm_expert_sum<W>(d1); if (!lane) group_out[(1 * a.z + slots.y) * a.y + row] = ds; }
        if (slots.z < 8) { float ds = sm_expert_sum<W>(d2); if (!lane) group_out[(2 * a.z + slots.z) * a.y + row] = ds; }
        if (slots.w < 8) { float ds = sm_expert_sum<W>(d3); if (!lane) group_out[(3 * a.z + slots.w) * a.y + row] = ds; }
    }
}

#define SM_GATE_ZERO_SPILL_VARIANT(type, fn, width, suffix) \
kernel void sm_gate_##type##suffix(device float *mid,device const float *x,device const int *ids,device const block_##type *gate,device const block_##type *up,device const int *active,constant SmExpertArgs &a,uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) { sm_gate_row<block_##type,fn,width>(mid,x,ids,gate,up,active,a,g,lane,sg); } \
kernel void sm_down_##type##suffix(device float *out,device const float *mid,device const block_##type *down,device const int2 *jobs,constant SmExpertArgs &a,uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) { sm_down_row<block_##type,fn,width>(out,mid,down,jobs,a,g,lane,sg); }

#define SM_GATE_ZERO_SPILL(type, fn) \
    SM_GATE_ZERO_SPILL_VARIANT(type, fn, 32, ) \
    SM_GATE_ZERO_SPILL_VARIANT(type, fn, 16, _l16) \
    SM_GATE_ZERO_SPILL_VARIANT(type, fn, 8, _l8) \
    SM_GATE_ZERO_SPILL_VARIANT(type, fn, 4, _l4) \
    SM_GATE_ZERO_SPILL_VARIANT(type, fn, 2, _l2) \
    SM_GATE_ZERO_SPILL_VARIANT(type, fn, 1, _l1)

SM_GATE_ZERO_SPILL(iq2_s,   sm_unpack4_iq2_s)
SM_GATE_ZERO_SPILL(iq3_xxs, sm_unpack4_iq3_xxs)
SM_GATE_ZERO_SPILL(iq3_s,   sm_unpack4_iq3_s)
SM_GATE_ZERO_SPILL(iq4_xs,  sm_unpack4_iq4_xs)
SM_GATE_ZERO_SPILL(q4_K,    sm_unpack4_q4_K)
SM_GATE_ZERO_SPILL(q5_K,    sm_unpack4_q5_K)
SM_GATE_ZERO_SPILL(q6_K,    sm_unpack4_q6_K)
