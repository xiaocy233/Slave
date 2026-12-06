#pragma once

namespace slave::native {
// The four arrays store the GGUF fields byte-for-byte. Fixed-size planes
// let a warp read aligned words even when a native block is 210 bytes long.
struct Q6Planes {
    const unsigned *lo, *hi;
    const signed char *scales;
    const __half *factor;
    __device__ Q6Planes(const unsigned char *bytes, int rows) {
        const size_t count = size_t(rows)*8;
        lo = reinterpret_cast<const unsigned *>(bytes);
        hi = reinterpret_cast<const unsigned *>(bytes+count*128);
        scales = reinterpret_cast<const signed char *>(bytes+count*192);
        factor = reinterpret_cast<const __half *>(bytes+count*208);
    }
    __device__ __forceinline__ raw_q6::Weight get(int i, int lane) const {
        const unsigned l = lo[i*32+lane];
        const unsigned h = hi[i*16+(lane/16)*8+lane%8] >> (2*((lane%16)/8));
        const unsigned c0=(l & 0x0f0f0f0fu)|((h<<4)&0x30303030u);
        const unsigned c1=((l>>4)&0x0f0f0f0fu)|(h&0x30303030u);
        const int s=i*16+8*(lane/16)+(lane%16)/4;
        return {int((c0+0x60606060u)^0x80808080u),int((c1+0x60606060u)^0x80808080u),
                scales[s],scales[s+4],__half2float(factor[i])};
    }
};

template<int Tokens>
__global__ void q6_plane_product(const unsigned char *bytes, const block_q8_1 *act, int rows, int n, float *out,
                                 const int *selected = nullptr, int tile_width = 128, int out_rows = 0) {
    constexpr int blocks = 8;
    const Q6Planes weights(bytes,rows);
    const int local = blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane = threadIdx.x%32;
    const int row = selected ? selected[local/tile_width]*tile_width+local%tile_width : local;
    const int first = blockIdx.y*Tokens;
    float sum[Tokens]{};
#pragma unroll
    for(int k=0;k<blocks;++k) {
        const auto w = weights.get(row*blocks+k,lane);
#pragma unroll
        for(int t=0;t<Tokens;++t)
            sum[t]+=raw_q6::witem(w,raw_q6::standard_act<blocks>(act,min(first+t,n-1),k,lane));
    }
#pragma unroll
    for(int t=0;t<Tokens;++t) {
        float val=sum[t];
        for(int d=16;d;d>>=1) val+=__shfl_down_sync(0xffffffffu,val,d);
        if(!lane && first+t<n) out[size_t(first+t)*(selected ? out_rows : rows)+local]=val;
    }
}
// Return the best original token ID in each contiguous group of up to 64
// vocabulary rows. The same reduction handles arbitrary draft tile order.
template<int Tokens>
__global__ void q6_plane_best(const unsigned char *raw, const block_q8_1 *x, int rows, int tiles,
                              const int *selected, int width, unsigned long long *partial) {
    constexpr int warps=8, blocks=8;
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int base=blockIdx.x*tiles*warps;
    const int first=selected ? selected[base/width]*width+base%width : base;
    const Q6Planes weights(raw,rows);
    raw_q6::WarpAct act[Tokens][blocks];
#pragma unroll
    for(int j=0;j<Tokens;++j)
#pragma unroll
        for(int b=0;b<blocks;++b) act[j][b]=raw_q6::standard_act<blocks>(x,j,b,lane);
    unsigned long long best[Tokens]{};
    for (int t=0; t<tiles; ++t) {
        const int row=first+t*warps+warp;
        if(row>=rows) break;
        float sums[Tokens]{};
#pragma unroll
        for(int b=0;b<blocks;++b){
            const auto w=weights.get(row*blocks+b,lane);
#pragma unroll
            for(int j=0;j<Tokens;++j) sums[j]+=raw_q6::witem(w,act[j][b]);
        }
#pragma unroll
        for(int j=0;j<Tokens;++j){
            float v=sums[j];
            for(int d=16;d;d>>=1)v+=__shfl_down_sync(0xffffffffu,v,d);
            if(!lane)best[j]=max(best[j],raw_q6::logit_key(v,row));
        }
    }
    __shared__ unsigned long long peaks[Tokens][warps];
    if(!lane)for(int j=0;j<Tokens;++j)peaks[j][warp]=best[j];
    __syncthreads();
    if(warp<Tokens){
        auto peak=lane<warps ? peaks[warp][lane] : 0ull;
        for(int d=4;d;d>>=1)peak=max(peak,__shfl_down_sync(0xffffffffu,peak,d));
        if(!lane)partial[warp*gridDim.x+blockIdx.x]=peak;
    }
}

}
