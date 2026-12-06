// Four lanes share one original 32-weight IQ3 group. Each lane loads one
// sign code and two adjacent grid indices. Reduce the integer dot before
// applying the GGUF group scale, including IQ3_XXS integer rounding.
struct Iq3Pair {
    int first, second, scale;
    float d;
};
template<class Block>
__device__ __forceinline__ Iq3Pair read_iq3_pair(const Block &w, int lane) {
    const int group=lane/4, pair=lane%4;
    const unsigned indices=reinterpret_cast<const unsigned short *>(w.qs)[lane];
    unsigned a=indices&255, b=indices>>8, sign;
    int scale;
    if constexpr (std::is_same_v<Block,block_iq3_xxs>) {
        const unsigned meta=get_int_b2(w.qs,16+group);
        sign=unpack_ksigns(meta>>(7*pair))&255;
        a=iq3xxs_grid[a];
        b=iq3xxs_grid[b];
        scale=meta>>28;
    } else {
        const unsigned hi=w.qh[group]>>(2*pair);
        a=iq3s_grid[a|((hi&1)<<8)];
        b=iq3s_grid[b|((hi&2)<<7)];
        sign=w.signs[lane];
        scale=1+2*((w.scales[group/2]>>(4*(group%2)))&15);
    }
    return {signed_iq2_word(a,sign&15),signed_iq2_word(b,sign>>4),scale,__half2float(w.d)};
}
template<class Block>
__device__ __forceinline__ float sum_iq3_pair(const Iq3Pair &w, const int *q, float d) {
    int v=__dp4a(w.first,q[0],__dp4a(w.second,q[1],0));
    v+=__shfl_xor_sync(0xffffffffu,v,1);
    v+=__shfl_xor_sync(0xffffffffu,v,2);
    if constexpr (std::is_same_v<Block,block_iq3_xxs>) v=(w.scale*v+v/2)/2;
    else v*=w.scale;
    return (w.d*d)*v;
}
template<class Block, int Warps>
__global__ void subwarp_gate_q8(const Block *gate, const Block *up, const block_q8_1 *x,
                               const int *slots, int jobs, block_q8_1 *out) {
    const int job=blockIdx.y, slot=slots[job], lane=threadIdx.x%32, warp=threadIdx.x/32;
    if(slot<0) return;
    __shared__ unsigned members;
    if(!warp) {
        const unsigned same=__ballot_sync(0xffffffffu,lane<jobs && slots[lane]==slot);
        if(!lane) members=same;
    }
    __syncthreads();
    const unsigned voters=members;
    if(job!=__ffs(voters)-1) return;
    __shared__ float values[4][32];
    for(int j=warp;j<32;j+=Warps) {
        const size_t first=(size_t(slot)*512+blockIdx.x*32+j)*8;
        float gd[4]{},ud[4]{};
#pragma unroll
        for(int b=0;b<8;++b) {
            const auto g=read_iq3_pair(gate[first+b],lane);
            const auto u=read_iq3_pair(up[first+b],lane);
            for(unsigned mask=voters;mask;mask&=mask-1) {
                const int row=(__ffs(mask)-1)/8;
                const auto &a=x[row*64+b*8+lane/4];
                const auto *q=reinterpret_cast<const int *>(a.qs)+2*(lane%4);
                const float d=__low2float(a.ds);
                const float g0=sum_iq3_pair<Block>(g,q,d), u0=sum_iq3_pair<Block>(u,q,d);
                const float gp=__shfl_sync(0xffffffffu,g0,4*(lane%8));
                const float upart=__shfl_sync(0xffffffffu,u0,4*(lane%8));
                if(lane/8==b%4) {
                    if(b<4) {gd[row]=gp;ud[row]=upart;}
                    else {gd[row]+=gp;ud[row]+=upart;}
                }
            }
        }
        for(unsigned mask=voters;mask;mask&=mask-1) {
            const int row=(__ffs(mask)-1)/8;
            const float g=warp_reduce_sum<32>(gd[row]),u=warp_reduce_sum<32>(ud[row]);
            if(!lane) values[row][j]=ggml_cuda_op_silu_single(g)*u;
        }
    }
    __syncthreads();
    if(!warp) {
        for(unsigned mask=voters;mask;mask&=mask-1) {
            const int index=__ffs(mask)-1;
            const float v=values[index/8][lane];
            const float maxv=warp_reduce_max<32>(fabsf(v)), sum=warp_reduce_sum<32>(v),d=maxv/127.f;
            auto &a=out[index*16+blockIdx.x];
            a.qs[lane]=maxv==0.f ? 0 : int8_t(roundf(v/d));
            if(!lane) a.ds=make_half2(d,sum);
        }
    }
}
