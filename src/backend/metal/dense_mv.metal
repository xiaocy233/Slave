// Reuse the original per-row dot product and SIMD reduction. Only the number
// of adjacent weight rows sharing a loaded activation vector changes.
#define SM_DENSE_MV_TILE4(type) \
kernel void kernel_mul_mv_##type##_f32_tile4( \
        constant ggml_metal_kargs_mul_mv &args, device const char *w, \
        device const char *x, device char *out, uint3 group [[threadgroup_position_in_grid]], \
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_##type##_f32_impl<4, constant ggml_metal_kargs_mul_mv &>( \
        args, w, x, out, nullptr, group, lane, simd); \
}
SM_DENSE_MV_TILE4(q5_K)
SM_DENSE_MV_TILE4(q6_K)
#undef SM_DENSE_MV_TILE4

// The packed words mix two byte lanes and two nibbles. Form the four
// activation vectors once and share them across four adjacent output rows.
struct Q4KInputs {
    float4 even, odd;
    float sum;
};
inline Q4KInputs sm_q4k_inputs(device const float *x) {
    float4 a = ((device const packed_float4 *)x)[0], b = ((device const packed_float4 *)x)[1];
    return {float4(a.x, a.z, b.x, b.z), float4(a.y, a.w, b.y, b.w),
            a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w};
}
inline float2 sm_q4k_pair(ushort4 w, Q4KInputs low, Q4KInputs high) {
    float low_sum = dot(low.even, float4(w & 0x000f)) + dot(low.odd, float4(w & 0x0f00)) / 256.f;
    float high_sum = dot(high.even, float4(w & 0x00f0)) + dot(high.odd, float4(w & 0xf000)) / 256.f;
    return float2(low_sum, high_sum);
}
kernel void kernel_mul_mv_q4_K_f32_tile4(
        constant ggml_metal_kargs_mul_mv &args, device const char *weights, device const char *input,
        device float *out, uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    uint first = (group.x * FC_mul_mv_nsg + simd) * 4, plane = group.z;
    uint half_block = (lane % 8) / 4, part = lane % 4;
    device const float *x = (device const float *)(input + plane * args.nb12);
    float result[4] = {};
    for (int b = lane / 8; b < args.ne00 / QK_K; b += 4) {
        device const float *v = x + b * QK_K + 64 * half_block + 8 * part;
        Q4KInputs a = sm_q4k_inputs(v), c = sm_q4k_inputs(v + 32);
        Q4KInputs e = sm_q4k_inputs(v + 128), g = sm_q4k_inputs(v + 160);
        for (ushort r = 0; r < 4; ++r) {
            device const block_q4_K &block = ((device const block_q4_K *)(weights + (first + r) * args.nb01))[b];
            device const ushort *sc = (device const ushort *)block.scales + half_block;
            ushort2 scales = ushort2(sc[0], sc[2]);
            ushort4 metadata = ushort4(scales & 0x3f3f, ((sc[4] & 0x0f0f) | ((scales.x & 0xc0c0) >> 2)),
                                       (((sc[4] >> 4) & 0x0f0f) | ((scales.y & 0xc0c0) >> 2)));
            uchar2 s0 = as_type<uchar2>(metadata.x), m0 = as_type<uchar2>(metadata.y);
            uchar2 s1 = as_type<uchar2>(metadata.z), m1 = as_type<uchar2>(metadata.w);
            device const packed_ushort4 *bits = (device const packed_ushort4 *) (block.qs + 32 * half_block + 8 * part);
            float2 lo = sm_q4k_pair(bits[0], a, c), hi = sm_q4k_pair(bits[8], e, g);
            result[r] += block.d * (lo.x * s0.x + lo.y * s0.y / 16.f +
                                    hi.x * s1.x + hi.y * s1.y / 16.f) -
                         block.dmin * (a.sum * m0.x + c.sum * m0.y + e.sum * m1.x + g.sum * m1.y);
        }
    }
    for (ushort r = 0; r < 4; ++r) {
        float y = simd_sum(result[r]);
        if (!lane) out[size_t(plane) * args.ne0 + first + r] = y;
    }
}
