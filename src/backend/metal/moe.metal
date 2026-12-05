// One SIMD group owns an expert output row for one token. Reuse the input
// vector for both gate and up, then consume both accumulators in registers.
template<typename Block, void (*dequant)(device const Block *,short,thread float4x4 &)>
inline void sm_gate_row(device float *mid,device const float *x,device const int *ids,
                        device const Block *gate,device const Block *up,device const int *active,
                        constant uint4 &a,uint3 g,uint lane,uint sg) {
    uint row=g.x*4+sg, token=g.z, k=g.y;
    if (row>=a.y || (a.w && token>=uint(*active))) return;
    int id=ids[token*a.z+k];
    if (id<0) return;
    uint blocks=a.x/256;
    size_t base=(size_t(id)*a.y+row)*blocks;
    float gate_sum=0,up_sum=0;
    for (uint j=lane; j<a.x/16; j+=32) {
        float4x4 qg,qu;
        dequant(gate+base+j/16,j%16,qg); dequant(up+base+j/16,j%16,qu);
        device const float4 *v=(device const float4 *)(x+size_t(token)*a.x+16*j);
        for (uint i=0;i<4;++i) {
            gate_sum+=dot(v[i],qg[i]); up_sum+=dot(v[i],qu[i]);
        }
    }
    gate_sum=simd_sum(gate_sum); up_sum=simd_sum(up_sum);
    if (lane==0) mid[(size_t(token)*a.z+k)*a.y+row]=(gate_sum/(1+exp(-gate_sum)))*up_sum;
}
#define SM_GATE(type, fn) \
kernel void sm_gate_##type(device float *mid,device const float *x,device const int *ids,device const block_##type *gate,device const block_##type *up,device const int *active,constant uint4 &a,uint3 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]) { sm_gate_row<block_##type,fn<float4x4>>(mid,x,ids,gate,up,active,a,g,lane,sg); }
SM_GATE(iq2_s,dequantize_iq2_s)
SM_GATE(iq3_s,dequantize_iq3_s)
SM_GATE(iq4_xs,dequantize_iq4_xs)
SM_GATE(q4_K,dequantize_q4_K)
SM_GATE(q5_K,dequantize_q5_K)
SM_GATE(q6_K,dequantize_q6_K)
