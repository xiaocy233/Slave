#pragma once

// One native Q8_0 block per output row. Scatter the original scale and
// 32 signed bytes into the operand order of m16n8k32, without conversion.
namespace slave::native {
struct alignas(16) Q8Panel {
    uint4 fragment[32];
    uint16_t scale[16];
};
static_assert(sizeof(Q8Panel) == 16*sizeof(block_q8_0));

inline void encode_q8_panel(Q8Panel &panel, const block_q8_0 *first, int stride) {
    for (int r=0; r<16; ++r) std::memcpy(panel.scale+r,&first[r*stride].d,2);
    for (int lane=0; lane<32; ++lane) {
        const int r = lane/4, pos = 4*(lane%4);
        auto &v = panel.fragment[lane];
        std::memcpy(&v.x,first[r*stride].qs+pos,4);
        std::memcpy(&v.y,first[(r+8)*stride].qs+pos,4);
        std::memcpy(&v.z,first[r*stride].qs+pos+16,4);
        std::memcpy(&v.w,first[(r+8)*stride].qs+pos+16,4);
    }
}

template<int Warps, int Stages = 1>
__global__ void q8_panel_product(const Q8Panel *w, const block_q8_1 *x, float *out, int blocks, int rows, int n) {
#if __CUDA_ARCH__ >= 800
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4;
    const int panel=blockIdx.x, first=blockIdx.y*8, token=first+g;
    const int col=2*(lane%4);
    float sum[4]{};
    for (int base=warp; base<blocks; base+=Warps*Stages) {
        uint4 weights[Stages];
        int2 activations[Stages];
        float input_scale[Stages], low_scale[Stages], high_scale[Stages];
#pragma unroll
        for (int step=0; step<Stages; ++step) {
            const int k = base + step*Warps;
            if (k >= blocks) break;
            const Q8Panel &src = w[panel*blocks+k];
            const auto &act = x[min(token,n-1)*blocks+k];
            const auto *words = reinterpret_cast<const int *>(act.qs);
            weights[step] = src.fragment[lane];
            activations[step] = make_int2(words[lane%4], words[4+lane%4]);
            input_scale[step] = __low2float(act.ds);
            low_scale[step] = __half2float(__ushort_as_half(src.scale[g]));
            high_scale[step] = __half2float(__ushort_as_half(src.scale[g+8]));
        }
#pragma unroll
        for (int step=0; step<Stages; ++step) {
            if (base+step*Warps >= blocks) break;
            const auto a = weights[step];
            const auto b = activations[step];
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
                : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
                : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
            const float sx=input_scale[step], s0=low_scale[step], s1=high_scale[step];
            const float x0=__shfl_sync(0xffffffffu,sx,4*col);
            const float x1=__shfl_sync(0xffffffffu,sx,4*(col+1));
            sum[0]=fmaf(float(d[0]),s0*x0,sum[0]);
            sum[1]=fmaf(float(d[1]),s0*x1,sum[1]);
            sum[2]=fmaf(float(d[2]),s1*x0,sum[2]);
            sum[3]=fmaf(float(d[3]),s1*x1,sum[3]);
        }
    }
    __shared__ float parts[Warps][4][32];
    for(int i=0;i<4;++i) parts[warp][i][lane]=sum[i];
    __syncthreads();
    if (warp==0) {
        for(int i=0;i<4;++i) {
            float v=parts[0][i][lane];
#pragma unroll
            for(int j=1;j<Warps;++j) v+=parts[j][i][lane];
            const int t=first+col+(i%2);
            if(t<n) out[t*rows+panel*16+g+8*(i/2)]=v;
        }
    }
#endif
}
}
