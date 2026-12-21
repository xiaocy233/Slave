#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Parallelize across key tiles, heads and output slices. Keep the
// original splits, eight-wide products and 32-lane online recurrence.
inline ushort sm_row(ushort l) {
    return ((l / 4) & 4) + ((l / 2) % 4);
}
inline ushort sm_col(ushort l) {
    return ((l / 4) & 2) * 2 + (l % 2) * 2;
}

kernel void sm_ssd_dots(device float *work, device const float *q, device const half *k, device const half *v,
                        device const int *ids, constant uint *a, uint3 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    uint g = tg.x, row = tg.y, col = tg.z * 32 + sg * 8;
    uint heads = a[9] * 8, h = g * 8, sel = a[1];
    const ushort m = sm_row(lane), n = sm_col(lane);
    int key = ids[row * sel + col + m];
    uint off = uint(max(key, 0)) * a[5] + g * a[4];
    simdgroup_float8x8 dot = make_filled_simdgroup_matrix<float, 8>(0);
    const float scale = as_type<float>(a[8]);
#pragma clang loop unroll(full)
    for (ushort d = 0; d < 256; d += 8) {
        simdgroup_half8x8 x, y;
        half2 kval = *(device const half2 *)(k + off + d + n);
        x.thread_elements()[0] = kval.x;
        x.thread_elements()[1] = kval.y;
        // Query is a strided F32 matrix, so populate the transpose directly.
        device const float *qt = q + row * a[3] + (h + n) * a[2] + m;
        y.thread_elements()[0] = half(qt[d] * scale);
        y.thread_elements()[1] = half(qt[d + a[2]] * scale);
        simdgroup_multiply_accumulate(dot, x, y, dot);
    }
    simdgroup_store(dot, work + (row * heads + h) * sel + col, sel, ulong2(0), true);
}

kernel void sm_ssd_probs(device const float *work, device half *probs, device float *alpha, device float *out,
                         device const int *ids, constant uint *a, uint3 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    uint h = tg.x * 8 + sg, row = tg.y, s = tg.z, heads = a[9] * 8, sel = a[1], splits = a[11];
    uint tiles = sel / 32, step = (tiles + splits - 1) / splits;
    float m = -FLT_MAX * .5f, l = 0.f;
    uint base = (row * heads + h) * sel;
    for (uint tile = s * step; tile < min(tiles, (s + 1) * step); ++tile) {
        uint col = tile * 32;
        if (ids[row * sel + col] < 0)
            break;
        bool valid = ids[row * sel + col + lane] >= 0;
        float sc = valid ? work[base + col + lane] : -INFINITY;
        float mx = max(m, simd_max(sc));
        float f = exp(m - mx);
        float p = valid ? exp(sc - mx) : 0.f;
        float sum = simd_sum(p);
        probs[base + col + lane] = half(p);
        if (lane == 0)
            alpha[(row * heads + h) * tiles + tile] = f;
        m = mx;
        l = l * f + sum;
    }
    if (lane == 0) {
        uint dst = ((row * splits + s) * heads + h) * 258;
        out[dst + 256] = l > 0.f ? m : -INFINITY;
        out[dst + 257] = l;
    }
}

kernel void sm_ssd_values(device const half *probs, device const float *alpha, device const half *v,
                          device float *out, device const int *ids, constant uint *a,
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    uint g = tg.x / 2, row = tg.y, s = tg.z, heads = a[9] * 8, sel = a[1], splits = a[11];
    uint tiles = sel / 32, step = (tiles + splits - 1) / splits;
    ushort m = sm_row(lane), n = sm_col(lane), d0 = ((tg.x % 2) * 4 + sg) * 32;
    uint h = g * 8, base = (row * heads + h) * sel;
    simdgroup_float8x8 sums[4];
    for (ushort j = 0; j < 4; ++j)
        sums[j] = make_filled_simdgroup_matrix<float, 8>(0);
    for (uint tile = s * step; tile < min(tiles, (s + 1) * step); ++tile) {
        uint col = tile * 32;
        if (ids[row * sel + col] < 0)
            break;
        if (tile != s * step) {
            float f = alpha[(row * heads + h + m) * tiles + tile];
            simdgroup_float8x8 diag;
            diag.thread_elements()[0] = m == n ? f : 0.f;
            diag.thread_elements()[1] = m == n + 1 ? f : 0.f;
            for (ushort j = 0; j < 4; ++j)
                simdgroup_multiply(sums[j], diag, sums[j]);
        }
#pragma clang loop unroll(full)
        for (ushort k = 0; k < 32; k += 8) {
            int id = ids[row * sel + col + k + m];
            uint off = uint(max(id, 0)) * a[7] + g * a[6] + d0 + n;
            simdgroup_half8x8 p;
            simdgroup_load(p, probs + base + col + k, sel);
            for (ushort j = 0; j < 4; ++j) {
                half2 val = id >= 0 ? *(device const half2 *)(v + off + j * 8) : half2(0);
                simdgroup_half8x8 b;
                b.thread_elements()[0] = val.x;
                b.thread_elements()[1] = val.y;
                simdgroup_multiply_accumulate(sums[j], p, b, sums[j]);
            }
        }
    }
    for (ushort j = 0; j < 4; ++j)
        simdgroup_store(sums[j], out + ((row * splits + s) * heads + h) * 258 + d0 + j * 8, 258);
}

kernel void sm_ssd_dots_q8(device float *work [[buffer(0)]], device const float *q [[buffer(1)]],
                           device const char *k [[buffer(2)]], device const char *v [[buffer(3)]],
                           device const int *ids [[buffer(4)]], constant uint *a [[buffer(5)]],
                           device const float2 *scales [[buffer(6)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    (void)v;
    uint g = tg.x, row = tg.y, col = tg.z * 32 + sg * 8;
    uint heads = a[9] * 8, h = g * 8, sel = a[1];
    const ushort m = sm_row(lane), n = sm_col(lane);
    int key = ids[row * sel + col + m];
    ulong off = ulong(max(key, 0)) * a[5] + g * a[4];
    simdgroup_float8x8 dot = make_filled_simdgroup_matrix<float, 8>(0);
    const float scale = as_type<float>(a[8]);
#pragma clang loop unroll(full)
    for (ushort d = 0; d < 256; d += 8) {
        simdgroup_half8x8 x, y;
        char2 kval = *(device const char2 *)(k + off + d + n);
        x.thread_elements()[0] = half(kval.x);
        x.thread_elements()[1] = half(kval.y);
        device const float *qt = q + row * a[3] + (h + n) * a[2] + m;
        y.thread_elements()[0] = half(qt[d] * scale);
        y.thread_elements()[1] = half(qt[d + a[2]] * scale);
        simdgroup_multiply_accumulate(dot, x, y, dot);
    }
    float ks = key >= 0 ? scales[ulong(key) * a[9] + g].x : 0.f;
    dot.thread_elements()[0] *= ks;
    dot.thread_elements()[1] *= ks;
    simdgroup_store(dot, work + (row * heads + h) * sel + col, sel, ulong2(0), true);
}

kernel void sm_ssd_values_q8(device const half *probs [[buffer(0)]], device const float *alpha [[buffer(1)]],
                             device const char *v [[buffer(2)]], device float *out [[buffer(3)]],
                             device const int *ids [[buffer(4)]], constant uint *a [[buffer(5)]],
                             device const float2 *scales [[buffer(6)]],
                             uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    uint g = tg.x / 2, row = tg.y, s = tg.z, heads = a[9] * 8, sel = a[1], splits = a[11];
    uint tiles = sel / 32, step = (tiles + splits - 1) / splits;
    ushort m = sm_row(lane), n = sm_col(lane), d0 = ((tg.x % 2) * 4 + sg) * 32;
    uint h = g * 8, base = (row * heads + h) * sel;
    simdgroup_float8x8 sums[4];
    for (ushort j = 0; j < 4; ++j)
        sums[j] = make_filled_simdgroup_matrix<float, 8>(0);
    for (uint tile = s * step; tile < min(tiles, (s + 1) * step); ++tile) {
        uint col = tile * 32;
        if (ids[row * sel + col] < 0)
            break;
        if (tile != s * step) {
            float f = alpha[(row * heads + h + m) * tiles + tile];
            simdgroup_float8x8 diag;
            diag.thread_elements()[0] = m == n ? f : 0.f;
            diag.thread_elements()[1] = m == n + 1 ? f : 0.f;
            for (ushort j = 0; j < 4; ++j)
                simdgroup_multiply(sums[j], diag, sums[j]);
        }
#pragma clang loop unroll(full)
        for (ushort k = 0; k < 32; k += 8) {
            int id = ids[row * sel + col + k + m];
            ulong off = ulong(max(id, 0)) * a[7] + g * a[6] + d0 + n;
            float vs = id >= 0 ? scales[ulong(id) * a[9] + g].y : 0.f;
            simdgroup_half8x8 p;
            simdgroup_load(p, probs + base + col + k, sel);
            for (ushort j = 0; j < 4; ++j) {
                char2 val = id >= 0 ? *(device const char2 *)(v + off + j * 8) : char2(0);
                simdgroup_half8x8 b;
                b.thread_elements()[0] = half(float(val.x) * vs);
                b.thread_elements()[1] = half(float(val.y) * vs);
                simdgroup_multiply_accumulate(sums[j], p, b, sums[j]);
            }
        }
    }
    for (ushort j = 0; j < 4; ++j)
        simdgroup_store(sums[j], out + ((row * splits + s) * heads + h) * 258 + d0 + j * 8, 258);
}
