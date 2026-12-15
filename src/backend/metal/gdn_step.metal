// The anchor is always committed. Later recurrent states differ by one rank-one
// update per head and token. Reapply only the updates selected by rollback.
inline float4 sm_committed(float4 state, device const float *updates, device const int *control,
                           uint slots, uint heads, uint head, uint row, uint lane) {
    int keep = control[0] - control[2];
    uint base = uint(control[1]) * slots * heads + head;
    for (int t = 1; t < keep; ++t) {
        device const float *u = updates + (base + t * heads) * 260;
        float4 key = ((device const float4 *)u)[lane];
        float delta=u[128+row];
        if(as_type<uint>(u[258])==0x54415045u){
            float memory=0;for(uint j=0;j<4;++j)memory+=state[j]*key[j];
            delta=u[257]*(delta-u[256]*simd_sum(memory));
        }
        state = fma(key, float4(delta), state * u[256]);
    }
    return state;
}
#ifndef SM_SSD_TREE_FORWARD
kernel void sm_gdn_restore(device float4 *out, device const float4 *bank,
                           device const int *control, constant uint *a,
                           uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = group.x * 4 + simd, head = group.y, idx = (head * 128 + row) * 32 + lane;
    out[idx] = sm_committed(bank[idx], (device const float *)(bank + a[0] * 128 * 32), control, a[1], a[0], head, row, lane);
}

#endif

kernel void sm_gdn128(device float *out, device const float4 *q, device const float4 *k,
                      device const float *v, device const float *alpha, device const float *beta,
                      device const float *bias, device const float *rate, device float4 *bank,
                      device const int *control, constant uint *a,
#ifdef SM_SSD_TREE_FORWARD
                      device const uint2 *tree [[buffer(11)]],
#endif
                      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = group.x * 4 + simd, head = group.y, h = head % a[0];
    uint state_row = (head * 128 + row) * 32 + lane, slot_stride = a[1] * 128 * 32;
    device float *updates = (device float *)(bank + slot_stride);
    float4 state;
    uint write_base = 0;
    if (a[8]) {
        state = sm_committed(bank[state_row], updates, control, a[8], a[1], head, row, lane);
        write_base = uint(1 - control[1]) * a[8] * a[1] + head;
    } else {
        state = bank[uint(*control) * slot_stride + state_row];
    }
#ifdef SM_SSD_TREE_FORWARD
    // One float4 per ancestor in this lane. Use the same forward recurrence
    // and delta records as linear verification, including at branch points.
    float4 ancestors[8];
#endif
    for (uint t = 0; t < a[2]; ++t) {
#ifdef SM_SSD_TREE_FORWARD
        if (t) state = ancestors[tree[t].y & 7u];
#endif
        float logit = alpha[t * a[5] + head] + bias[head];
        float decay = exp(select(log(1 + exp(logit)), logit, logit > 20) * rate[head]);
        float update = 1 / (1 + exp(-beta[t * a[6] + head]));
        float4 key = k[t * a[4] + h * 32 + lane];
        float4 query = q[t * a[3] + h * 32 + lane];
        state *= decay;
        float predicted = 0;
        for (uint j = 0; j < 4; ++j) predicted += state[j] * key[j];
        float delta = (v[t * a[7] + head * 128 + row] - simd_sum(predicted)) * update;
        state = fma(key, float4(delta), state);
#ifdef SM_SSD_TREE_FORWARD
        ancestors[t] = state;
#endif
        float result = 0;
        for (uint j = 0; j < 4; ++j) result += state[j] * query[j];
        result = simd_sum(result);
        if (lane == 0) out[(t * a[1] + head) * 128 + row] = result * rsqrt(128.f);
        if (!a[8]) {
            bank[(a[2] - 1 - t) * slot_stride + state_row] = state;
        } else if (t == 0) {
            bank[state_row] = state;
        } else {
            device float *u = updates + (write_base + t * a[1]) * 260;
            if (row == 0) {
                ((device float4 *)u)[lane] = key;
                if (lane == 0) { u[256] = decay;u[258]=0; }
            }
            if (lane == 0) u[128 + row] = delta;
        }
    }
}
