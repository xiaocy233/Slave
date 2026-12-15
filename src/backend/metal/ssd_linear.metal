// Compiled only for SSD verification, after gdn_step.metal.

// Two independent rows share a key, query and decay computation.
// Each lane retains the same products and simd_sum as sm_gdn128.
kernel void sm_gdn128_pair(device float *out, device const float4 *q, device const float4 *k,
                            device const float *v, device const float *alpha, device const float *beta,
                            device const float *bias, device const float *rate, device float4 *bank,
                            device const int *control, constant uint *a,
                            uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x*8 + 2*simd, head = group.y, h = head % a[0];
    const uint first = (head*128+row)*32+lane;
    device float *updates = (device float *)(bank+a[1]*128*32);
    const uint write = uint(1-control[1])*a[8]*a[1]+head;
    float4 state[2];
#pragma unroll
    for (uint r=0;r<2;++r)
        state[r] = sm_committed(bank[first+32*r], updates, control, a[8], a[1], head, row+r, lane);
    for (uint t=0;t<a[2];++t) {
        float logit = alpha[t*a[5]+head]+bias[head];
        float decay = exp(select(log(1+exp(logit)),logit,logit>20)*rate[head]);
        float update = 1/(1+exp(-beta[t*a[6]+head]));
        float4 key = k[t*a[4]+h*32+lane];
        float4 query = q[t*a[3]+h*32+lane];
        float predicted[2]={0,0},delta[2],result[2]={0,0};
#pragma unroll
        for(uint r=0;r<2;++r){
            state[r]*=decay;
            for(uint j=0;j<4;++j)predicted[r]+=state[r][j]*key[j];
            predicted[r]=simd_sum(predicted[r]);
        }
#pragma unroll
        for(uint r=0;r<2;++r) {
            delta[r]=(v[t*a[7]+head*128+row+r]-predicted[r])*update;
            state[r]=fma(key,float4(delta[r]),state[r]);
            for(uint j=0;j<4;++j)result[r]+=state[r][j]*query[j];
            result[r]=simd_sum(result[r]);
            if(!lane)out[(t*a[1]+head)*128+row+r]=result[r]*rsqrt(128.f);
        }
        if(!t) {
            bank[first]=state[0];
            bank[first+32]=state[1];
        } else {
            device float *u=updates+(write+t*a[1])*260;
            if(!row) {
                ((device float4*)u)[lane]=key;
                if(!lane){u[256]=decay;u[258]=0;}
            }
            if(!lane){u[128+row]=delta[0];u[129+row]=delta[1];}
        }
    }
}

// Linear verification keeps the three history rows in registers and
// stores a rollback entry for every row. Match the GGML float4 norm and
// scale, including the order of the two multiplications.
kernel void sm_conv4_norm_verify(device float *out, device const float *qkv,
                                 device const float4 *filter, device float *bank,
                                 device const int *back, constant uint *a,
                                 uint head [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint ch = head * 128 + lane * 4, width = a[0], rows = a[1];
    const ulong start = (ulong(*back) * width + ch) * 3;
    float4 x0, x1, x2, w[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
        x0[j] = bank[start + 3*j];
        x1[j] = bank[start + 3*j + 1];
        x2[j] = bank[start + 3*j + 2];
        w[j] = filter[ch + j];
    }
    for (uint r = 0; r < rows; ++r) {
        const float4 x3 = *(device const float4 *)(qkv + ulong(r) * a[2] + ch);
        const ulong dst = (ulong(rows - 1 - r) * width + ch) * 3;
        float4 y;
#pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            const float v = dot(float4(x0[j], x1[j], x2[j], x3[j]), w[j]);
            y[j] = v / (1.f + exp(-v));
            bank[dst + 3*j] = x1[j];
            bank[dst + 3*j + 1] = x2[j];
            bank[dst + 3*j + 2] = x3[j];
        }
        if (ch < a[4]) {
            const float sum = simd_sum(dot(y, y));
            const float inv = 1.f / sqrt(sum / 128.f + as_type<float>(a[5]) / 128.f);
            y = (y * inv) * 0.08838834764831845f;
        }
        *(device float4 *)(out + ulong(r) * width + ch) = y;
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// Same FP32 gate as sm_gate_norm, writing the complete 16-row input
// fragment of the next BF16 projection, including the required zeroes.
kernel void sm_gate_norm_bf16(device bfloat *out, device const float *input, device const float *gate,
                              device const float *scale, constant uint *a,
                              uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint start = (g.y * a[1] + g.x) * a[0];
    if (g.y >= a[5]) {
        for (uint i = lane; i < a[0]; i += 32) out[start+i] = bfloat(0);
        return;
    }
    const uint gate_start = g.y * a[2] + g.x * a[0];
    float sum = 0;
    for (uint i = lane; i < a[0]; i += 32) {
        const float v = input[start+i];
        sum += v*v;
    }
    const float inv = rsqrt(simd_sum(sum)/a[0] + as_type<float>(a[3]));
    for (uint i = lane; i < a[0]; i += 32) {
        const float z = gate[gate_start+i];
        out[start+i] = bfloat(input[start+i]*inv*scale[i]*((a[4] ? 1.f : z)/(1+exp(-z))));
    }
}
