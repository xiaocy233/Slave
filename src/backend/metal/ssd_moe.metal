#include <metal_stdlib>
using namespace metal;

// Use the inverse permutation that sm_moe_place already writes.
// Existing indirect extent covers every routed row including padding.
// a contains the hidden width, source stride, input rows and slot capacity.
kernel void sm_ssd_moe_scatter(device const float *x, device const int *st, device half *xs, constant uint4 &a,
                               device const int *pos, uint i [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    if (i < a.z) {
        auto src = (device const float4 *)(x + ulong(i) * a.y);
        for (uint col = tid; col < a.x / 4; col += 256) {
            half4 v = half4(clamp(src[col], float4(-65504.0f), float4(65504.0f)));
#pragma unroll
            for (ushort k = 0; k < 8; k++) {
                uint dst = uint(pos[i * 8 + k]);
                if (dst < a.w) ((device half4 *)(xs + ulong(dst) * a.x))[col] = v;
            }
        }
    }
    if (st[i] < 0)
        for (uint col = tid; col < a.x / 4; col += 256)
            ((device half4 *)(xs + ulong(i) * a.x))[col] = 0;
}
struct SmSsdCombineArgs {
    uint rows, n_embd, topk, sstride, gstride, has_gate;
};
// Vectorize across features only. Preserve the eight ordered FP32 FMAs
// and the separate sigmoid and add of the shared expert.
kernel void sm_ssd_moe_combine(device const half *ye, device const int *pos, device const float *w,
                               device const float *shared_down, device const float *gate, device float *out,
                               constant SmSsdCombineArgs &a, uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y, col = gid.x * 4;
    float4 sum = 0;
#pragma unroll
    for (ushort j = 0; j < 8; j++) {
        uint r = pos[row * 8 + j];
        float v = w[r];
        float4 value = float4(*(device const half4 *)(ye + ulong(r) * a.n_embd + col));
        sum = select(sum, fma(v, value, sum), bool4(isfinite(v)) & isfinite(value));
    }
    auto down = *(device const packed_float4 *)(shared_down + row * a.sstride + col);
    float4 skip = float4(down);
    if (a.has_gate)
        skip *= 1.0f / (1.0f + exp(-gate[row * a.gstride]));
    *(device float4 *)(out + row * a.n_embd + col) = sum + skip;
}
