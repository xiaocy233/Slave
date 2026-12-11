// DFlash few-row projections. The 16x32x16 matrix fragment and the eight
// interleaved K partitions follow Splash's gguf_matrix_tile.h and
// linear_gguf_matrix.metal (Apache-2.0; see cmake/LICENSE.splash.txt).
// Adaptation: read BF16 GGUF rows directly, without quantization or a persistent
// weight copy. Cooperative-tensor indices describe the device's lane layout.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#pragma clang fp reassociate(off)

// Splash AF4G64: one plane address per lane, four column chunks feeding both
// K16 steps. Scale/bias and each packed word are loaded once per K32 group.
kernel void sm_dflash_project_af4(device bfloat *input [[buffer(0)]],
                                 device const uchar *weight [[buffer(1)]],
                                 device float *output [[buffer(2)]],
                                 constant uint *a [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint K=a[0], N=a[1], rows=a[2], col0=group.x*32, groups=K/32, row0=group.y*16;
    input+=ulong(row0)*K;
    constexpr auto desc=matmul2d_descriptor(16,32,16,false,true,false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mm;
    auto x=tensor(input,extents<int,16,16>(),array<int,2>{1,int(K)});
    auto first=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto second=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto sums=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
    for (ushort e=0;e<sums.get_capacity();++e) sums[e]=0.0f;
    const auto coord=first.get_multidimensional_index(ushort(0));
    const uint chunk=uint(coord[0])/4, plane_row=col0%64+uint(coord[1]);
    device const uchar *c0=weight+(ulong(col0/64)*groups*64+plane_row)*16;
    device const uchar *cm=weight+ulong((N+63)/64*64)*K/2+
                           (ulong(col0/64)*(groups/2)*64+plane_row)*4;
    for (uint g=sg;g<groups;g+=8) {
        device const uchar *g0=c0+ulong(g)*64*16, *gm=cm+ulong(g/2)*64*4;
#pragma unroll
        for (ushort j=0;j<4;++j) {
            const uint word=((device const uint *)(g0+8*j*16))[chunk];
            const uint meta=*((device const uint *)(gm+8*j*4));
            const float scale=as_type<float>((meta&0xffffu)<<16), bias=as_type<float>(meta&0xffff0000u);
            const uint4 pair=(uint4(word)>>uint4(0,4,8,12))&0x000f000fu;
            half2 vals[4];
#pragma unroll
            for (ushort p=0;p<4;++p) {
                const float2 code=float2(as_type<half2>(pair[p]|0x64006400u)-half2(1024));
                vals[p]=half2(fma(code,float2(scale),float2(bias)));
            }
            const half4 lo=half4(vals[0],vals[1]), hi=half4(vals[2],vals[3]);
#pragma unroll
            for (ushort i=0;i<4;++i) { first[4*j+i]=lo[i]; second[4*j+i]=hi[i]; }
        }
        auto lo=tensor(input+g*32,extents<int,16,16>(),array<int,2>{1,int(K)});
        mm.run(lo,first,sums);
        auto hi=tensor(input+g*32+16,extents<int,16,16>(),array<int,2>{1,int(K)});
        mm.run(hi,second,sums);
    }
    threadgroup float parts[8][16*32];
#pragma unroll
    for (ushort e=0;e<sums.get_capacity();++e) {
        const auto ix=sums.get_multidimensional_index(e);
        parts[sg][uint(ix[1])*32+uint(ix[0])]=sums[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index=tid;index<min(16u,rows-row0)*32;index+=256) {
        const uint row=index/32,col=col0+index%32;
        if (col>=N) continue;
        float sum=0.0f; for (ushort s=0;s<8;++s) sum+=parts[s][index];
        output[ulong(row0+row)*N+col]=sum;
    }
}

// Context injection: four independent M16 accumulators share each decoded
// AF4 weight group, following Splash matrix_sums<...,4>. Each row keeps the
// M16 K/reduction order. Guard absent fragments before any input access;
// the input allocation is only rounded to 16, not 64 rows.
kernel void sm_dflash_project_af4_m64(device bfloat *input [[buffer(0)]],
                                 device const uchar *weight [[buffer(1)]],
                                 device float *output [[buffer(2)]],
                                 constant uint *a [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint K=a[0], N=a[1], rows=a[2], col0=group.x*32, groups=K/32, row0=group.y*64;
    input+=ulong(row0)*K;
    constexpr auto desc=matmul2d_descriptor(16,32,16,false,true,false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mm;
    auto x=tensor(input,extents<int,16,16>(),array<int,2>{1,int(K)});
    auto first=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto second=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto sums=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
    auto s1=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
    auto s2=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
    auto s3=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
    const auto each=[&](auto fn) __attribute__((always_inline)) {
        fn(ushort(0),sums);
        if(row0+16<rows) fn(ushort(1),s1);
        if(row0+32<rows) fn(ushort(2),s2);
        if(row0+48<rows) fn(ushort(3),s3);
    };
    each([&](ushort,thread auto &sum) __attribute__((always_inline)) {
        for(ushort e=0;e<sum.get_capacity();++e)sum[e]=0.0f;
    });
    const auto coord=first.get_multidimensional_index(ushort(0));
    const uint chunk=uint(coord[0])/4, plane_row=col0%64+uint(coord[1]);
    device const uchar *c0=weight+(ulong(col0/64)*groups*64+plane_row)*16;
    device const uchar *cm=weight+ulong((N+63)/64*64)*K/2+
                           (ulong(col0/64)*(groups/2)*64+plane_row)*4;
    for (uint g=sg;g<groups;g+=8) {
        device const uchar *g0=c0+ulong(g)*64*16, *gm=cm+ulong(g/2)*64*4;
#pragma unroll
        for (ushort j=0;j<4;++j) {
            const uint word=((device const uint *)(g0+8*j*16))[chunk];
            const uint meta=*((device const uint *)(gm+8*j*4));
            const float scale=as_type<float>((meta&0xffffu)<<16), bias=as_type<float>(meta&0xffff0000u);
            const uint4 pair=(uint4(word)>>uint4(0,4,8,12))&0x000f000fu;
            half2 vals[4];
#pragma unroll
            for (ushort p=0;p<4;++p) {
                const float2 code=float2(as_type<half2>(pair[p]|0x64006400u)-half2(1024));
                vals[p]=half2(fma(code,float2(scale),float2(bias)));
            }
            const half4 lo=half4(vals[0],vals[1]), hi=half4(vals[2],vals[3]);
#pragma unroll
            for (ushort i=0;i<4;++i) { first[4*j+i]=lo[i]; second[4*j+i]=hi[i]; }
        }
        each([&](ushort fi,thread auto &sum) __attribute__((always_inline)) {
            auto lo=tensor(input+ulong(fi)*16*K+g*32,extents<int,16,16>(),array<int,2>{1,int(K)});
            mm.run(lo,first,sum);
            auto hi=tensor(input+ulong(fi)*16*K+g*32+16,extents<int,16,16>(),array<int,2>{1,int(K)});
            mm.run(hi,second,sum);
        });
    }
    threadgroup float parts[8][16*32];
    each([&](ushort fi,thread auto &sum) __attribute__((always_inline)) {
#pragma unroll
        for(ushort e=0;e<sum.get_capacity();++e){
            const auto ix=sum.get_multidimensional_index(e);
            parts[sg][uint(ix[1])*32+uint(ix[0])]=sum[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint firstrow=row0+uint(fi)*16;
        for(uint index=tid;index<min(16u,rows-firstrow)*32;index+=256){
            const uint row=index/32,col=col0+index%32;
            if(col<N){
                float total=0;for(ushort s=0;s<8;++s)total+=parts[s][index];
                output[ulong(firstrow+row)*N+col]=total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    });
}

kernel void sm_dflash_pack_bf16(device const float *input [[buffer(0)]],
                               device bfloat *packed [[buffer(1)]],
                               constant uint *a [[buffer(2)]],
                               uint2 p [[thread_position_in_grid]]) {
    // a: K, live rows, source row stride in floats. Fully initialize all 16
    // rows because MPP reads the complete static fragment, including padding.
    if (p.x < a[0] && p.y < a[3])
        packed[ulong(p.y) * a[0] + p.x] =
            p.y < a[1] ? bfloat(input[ulong(p.y) * a[2] + p.x]) : bfloat(0.0f);
}

kernel void sm_dflash_project_bf16(device bfloat *input [[buffer(0)]],
                                  device const bfloat *weight [[buffer(1)]],
                                  device float *output [[buffer(2)]],
                                  constant uint *a [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    // a: K, N, live rows. One group computes 32 output columns for all rows.
    // Each of its eight SIMD groups reads a disjoint subset of K; no weights
    // are loaded again just because the proposal grew from four to eight rows.
    const uint K = a[0], N = a[1], rows = a[2], col0 = group * 32;
    constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto x = tensor(input, extents<int, 16, 16>(), array<int, 2>{1, int(K)});
    auto right = mm.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto sums = mm.template get_destination_cooperative_tensor<decltype(x), decltype(right), float>();
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;
    for (uint g = sg; g < K / 32; g += 8) {
#pragma unroll
        for (ushort step = 0; step < 2; ++step) {
            const uint k0 = g * 32 + step * 16;
#pragma unroll
            for (ushort e = 0; e < right.get_capacity(); ++e) {
                const auto ix = right.get_multidimensional_index(e);
                const uint col = col0 + uint(ix[1]);
                right[e] = col < N ? weight[ulong(col) * K + k0 + uint(ix[0])] : bfloat(0.0f);
            }
            auto tile = tensor(input + k0, extents<int, 16, 16>(), array<int, 2>{1, int(K)});
            mm.run(tile, right, sums);
        }
    }
    // Fold only after the full K loop, in fixed SIMD-group order.
    threadgroup float parts[8][16 * 32];
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        const auto ix = sums.get_multidimensional_index(e);
        parts[sg][uint(ix[1]) * 32 + uint(ix[0])] = sums[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = tid; index < rows * 32; index += 256) {
        const uint row = index / 32, col = col0 + index % 32;
        if (col >= N) continue;
        float sum = 0.0f;
        for (ushort s = 0; s < 8; ++s) sum += parts[s][index];
        output[ulong(row) * N + col] = sum;
    }
}

// Losslessly repacked Q8_0/Q6_K, using Splash's lane/column placement.
template<bool Q6, uint Splits=1>
kernel void sm_project_planes(device bfloat *input [[buffer(0)]],device const uchar *weight [[buffer(1)]],
                               device float *output [[buffer(2)]],constant uint *a [[buffer(3)]],
                               uint3 group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]]){
    const uint K=a[0],N=a[1],rows=a[2],fullN=a[3],offset=a[4],row0=group.y*16,col0=group.x*32;
    input+=ulong(row0)*K;
    constexpr auto desc=matmul2d_descriptor(16,32,16,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mm;
    auto x=tensor(input,extents<int,16,16>(),array<int,2>{1,int(K)});
    auto first=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto second=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto sums=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
    for(ushort e=0;e<sums.get_capacity();++e)sums[e]=0;
    const auto coord=first.get_multidimensional_index(ushort(0));
    const uint groups=K/32,source0=offset+col0,plane_row=source0%64+uint(coord[1]),chunk=uint(coord[0])/4;
    const ulong padN=ulong((fullN+63)/64*64);
    device const uchar *c0=weight+(ulong(source0/64)*groups*64+plane_row)*(Q6?16:32);
    device const uchar *c1=weight+padN*K/2+(ulong(source0/64)*groups*64+plane_row)*8;
    device const uchar *cm=weight+(Q6?padN*K*3/4:padN*K)+
        (ulong(source0/64)*(Q6?groups/8:groups)*64+plane_row)*(Q6?20:2);
    const uint begin=group.z*groups/Splits,end=(group.z+1)*groups/Splits;
    for(uint g=begin+sg;g<end;g+=8){
        device const uchar *g0=c0+ulong(g)*64*(Q6?16:32);
        device const uchar *g1=c1+ulong(g)*64*8;
        device const uchar *gm=cm+ulong(Q6?g/8:g)*64*(Q6?20:2);
#pragma unroll
        for(ushort j=0;j<4;++j){
            half4 lo,hi;
            if constexpr(Q6){
                const uint word=((device const uint *)(g0+8*j*16))[chunk];
                const uint high=((device const ushort *)(g1+8*j*8))[chunk];
                device const uchar *m=gm+8*j*20;
                const float d=float(*((device const half *)(m+16)));
                const float2 scale=d*float2(((device const char*)m)[2*(g%8)],((device const char*)m)[2*(g%8)+1]);
                const uint4 h0=(uint4(high)>>uint4(0,4,8,12))&3u;
                const uint4 h1=((uint4(high)>>uint4(2,6,10,14))&3u)<<16;
                const uint4 pairs=((uint4(word)>>uint4(0,4,8,12))&0x000f000fu)|((h0|h1)<<4);
                half2 val[4];
#pragma unroll
                for(ushort q=0;q<4;++q)val[q]=half2(float2(as_type<half2>(pairs[q]|0x64006400u)-half2(1056))*scale[q/2]);
                lo=half4(val[0],val[1]);hi=half4(val[2],val[3]);
            }else{
                const uint2 words=((device const uint2 *)(g0+8*j*32))[chunk];
                const float scale=float(*((device const half *)(gm+8*j*2)));
                lo=half4(float4(as_type<char4>(words.x))*scale);hi=half4(float4(as_type<char4>(words.y))*scale);
            }
#pragma unroll
            for(ushort i=0;i<4;++i){first[4*j+i]=lo[i];second[4*j+i]=hi[i];}
        }
        auto lo=tensor(input+g*32,extents<int,16,16>(),array<int,2>{1,int(K)});mm.run(lo,first,sums);
        auto hi=tensor(input+g*32+16,extents<int,16,16>(),array<int,2>{1,int(K)});mm.run(hi,second,sums);
    }
    threadgroup float parts[8][16*32];
#pragma unroll
    for(ushort e=0;e<sums.get_capacity();++e){const auto ix=sums.get_multidimensional_index(e);parts[sg][uint(ix[1])*32+uint(ix[0])]=sums[e];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint live=min(16u,rows-row0);
    for(uint index=tid;index<live*32;index+=256){const uint row=row0+index/32,col=col0+index%32;if(col>=N)continue;
        float sum=0;for(ushort s=0;s<8;++s)sum+=parts[s][index];
        output[(ulong(group.z)*rows+row)*N+col]=sum;
    }
}
// Splash's column traversal for one/two rows: no padded M16 multiply.
// Q8 codes/scales are the same planes as sm_project_planes; BF16 input,
// FP16 reconstructed weights and fixed FP32 accumulation order.
kernel void sm_project_q8_column(device const bfloat *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],device float *out [[buffer(2)]],
    constant uint *a [[buffer(3)]],uint group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]){
    const uint K=a[0],N=a[1],rows=a[2],G=K/32,col=group*32+lane,source=a[4]+col;
    if(col>=N)return;
    const ulong base=(ulong(source/64)*G*64+source%64);
    device const uchar *codes=weight+base*32;
    device const half *scales=(device const half*)(weight+ulong((a[3]+63)/64*64)*K)+base;
    float sum[2]={0,0};
    for(uint g=sg;g<G;g+=8){
        const float scale=float(scales[ulong(g)*64]);
        const device char4 *w=(device const char4*)(codes+ulong(g)*64*32);
        float partial[2]={0,0};
#pragma unroll
        for(ushort q=0;q<8;++q){
            // Plane chunk c interleaves original inputs 4c..4c+3 and
            // 16+4c..19+4c; restore element order for the scalar sum.
            const float4 v=float4(half4(float4(w[2*(q%4)+q/4])*scale));
#pragma unroll
            for(ushort r=0;r<2;++r){if(r>=rows)break;
                const float4 x=float4(((device const bfloat4*)(input+ulong(r)*K+g*32))[q]);
                partial[r]+=v.x*x.x;partial[r]+=v.y*x.y;partial[r]+=v.z*x.z;partial[r]+=v.w*x.w;
            }
        }
        for(uint r=0;r<rows;++r)sum[r]+=partial[r];
    }
    threadgroup float parts[8][64];
    for(uint r=0;r<rows;++r)parts[sg][r*32+lane]=sum[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0)for(uint r=0;r<rows;++r){float v=0;for(uint j=0;j<8;++j)v+=parts[j][r*32+lane];out[ulong(r)*N+col]=v;}
}

template [[host_name("sm_project_q6_planes")]] kernel decltype(sm_project_planes<true>) sm_project_planes<true>;
template [[host_name("sm_project_q8_planes")]] kernel decltype(sm_project_planes<false>) sm_project_planes<false>;


// HC down has only 9 output tiles. Splitting its K=8192 into four
// independent groups follows Splash's grid=8x4 and exposes enough work to
// fill the GPU. Partial storage is owned by this graph node.
template [[host_name("sm_project_q8_planes_k4")]] kernel decltype(sm_project_planes<false,4>) sm_project_planes<false,4>;
kernel void sm_project_planes_reduce4(device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],constant uint *a [[buffer(2)]],uint i [[thread_position_in_grid]]){
    const uint count=a[0];
    if(i>=count)return;
    float v=0;for(uint s=0;s<4;++s)v+=partials[ulong(s)*count+i];
    if(!a[1]){out[i]=v;return;}
    const uint row=i/260,col=i%260,rows=a[2];v*=.25f;
    if(col<256){
        const float value=v/(1+exp(-v));out[row*256+col]=value;
        if(a[4]){device bfloat*packed=(device bfloat*)(out+a[4]);
            packed[row*256+col]=bfloat(value);
            for(uint pad=row+rows;pad<16;pad+=rows)packed[pad*256+col]=bfloat(0);
        }
    }else if(a[3])out[256*rows+row*4+col-256]=v;
}

// Decode one packed eight-value chunk per thread, sharing metadata and
// issuing half4 stores. The scalar path decoded each scale/address eight times.
template<bool Q6>
kernel void sm_unpack_planes(device const uchar *weight [[buffer(0)]],device half *out [[buffer(1)]],
                              constant uint *a [[buffer(2)]],uint2 p [[thread_position_in_grid]]){
    const uint K=a[0],N=a[1];if(p.x>=K/8||p.y>=N)return;
    const uint g=p.x/4,chunk=p.x%4,col=a[3]+p.y;
    const ulong padN=ulong((a[2]+63)/64*64),at=(ulong(col/64)*(K/32)+g)*64+col%64;
    half4 lo,hi;
    if constexpr(Q6){
        const uint word=((device const uint*)(weight+at*16))[chunk];
        const uint high=((device const ushort*)(weight+padN*K/2+at*8))[chunk];
        device const uchar*m=weight+padN*K*3/4+((ulong(col/64)*(K/256)+g/8)*64+col%64)*20;
        const float d=float(*((device const half*)(m+16)));
        const float2 scales=d*float2(((device const char*)m)[2*(g%8)],((device const char*)m)[2*(g%8)+1]);
        const uint4 h0=(uint4(high)>>uint4(0,4,8,12))&3u;
        const uint4 h1=((uint4(high)>>uint4(2,6,10,14))&3u)<<16;
        const uint4 pairs=((uint4(word)>>uint4(0,4,8,12))&0x000f000fu)|((h0|h1)<<4);
        half2 vals[4];
#pragma unroll
        for(ushort q=0;q<4;++q)vals[q]=half2(float2(as_type<half2>(pairs[q]|0x64006400u)-half2(1056))*scales[q/2]);
        lo=half4(vals[0],vals[1]);hi=half4(vals[2],vals[3]);
    }else{
        const uint2 words=((device const uint2*)(weight+at*32))[chunk];
        const float scale=float(*((device const half*)(weight+padN*K+at*2)));
        lo=half4(float4(as_type<char4>(words.x))*scale);hi=half4(float4(as_type<char4>(words.y))*scale);
    }
    device half4*dst=(device half4*)(out+ulong(p.y)*K+g*32+chunk*4);
    dst[0]=lo;dst[4]=hi;
}
template [[host_name("sm_unpack_q6_planes")]] kernel decltype(sm_unpack_planes<true>) sm_unpack_planes<true>;
template [[host_name("sm_unpack_q8_planes")]] kernel decltype(sm_unpack_planes<false>) sm_unpack_planes<false>;

// Q8 HC up-projection and four-stream mixing. The legacy fused kernel
// executes 8x8x8 multiplies for each code block/stream; the MPP fragments
// share a BF16 input across all live rows and decode each plane once.
kernel void sm_hc_planes_mix(device bfloat *input [[buffer(0)]],
    device const uchar *weight [[buffer(1)]],device float *output [[buffer(2)]],
    device const float *normalized [[buffer(3)]],constant uint *args [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint K=256,N=8192,groups=8;
    const uint rows=args[0];
    const uint col0=group*32;
    constexpr auto desc=matmul2d_descriptor(16,32,16,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mm;
    auto x=tensor(input,extents<int,16,16>(),array<int,2>{1,int(K)});
    auto first=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto second=mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    const auto coord=first.get_multidimensional_index(ushort(0));
    const uint chunk=uint(coord[0])/4;
    threadgroup float parts[8][16*32];
    float combined=0;
    for(uint stream=0;stream<4;++stream){
        const uint source0=stream*2048+col0,plane_row=source0%64+uint(coord[1]);
        device const uchar *g0=weight+(ulong(source0/64)*groups*64+sg*64+plane_row)*32;
        device const uchar *gm=weight+N*K+(ulong(source0/64)*groups*64+sg*64+plane_row)*2;
        auto sums=mm.template get_destination_cooperative_tensor<decltype(x),decltype(first),float>();
        for(ushort e=0;e<sums.get_capacity();++e)sums[e]=0;
#pragma unroll
        for(ushort j=0;j<4;++j){
            const uint2 words=((device const uint2 *)(g0+8*j*32))[chunk];
            const float scale=float(*((device const half *)(gm+8*j*2)));
            const half4 lo=half4(float4(as_type<char4>(words.x))*scale),hi=half4(float4(as_type<char4>(words.y))*scale);
#pragma unroll
            for(ushort i=0;i<4;++i){first[4*j+i]=lo[i];second[4*j+i]=hi[i];}
        }
        auto lo=tensor(input+sg*32,extents<int,16,16>(),array<int,2>{1,int(K)});mm.run(lo,first,sums);
        auto hi=tensor(input+sg*32+16,extents<int,16,16>(),array<int,2>{1,int(K)});mm.run(hi,second,sums);
        for(ushort e=0;e<sums.get_capacity();++e){const auto ix=sums.get_multidimensional_index(e);parts[sg][uint(ix[1])*32+uint(ix[0])]=sums[e];}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<rows*32){float sum=0;for(ushort s=0;s<8;++s)sum+=parts[s][tid];
            combined+=normalized[ulong(tid/32)*8192+stream*2048+col0+tid%32]/(1+exp(-sum));}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(tid<rows*32)output[ulong(tid/32)*2048+col0+tid%32]=.25f*combined;
    if(args[1]){
        // The same FP16 conversion and zero padding previously ran as two
        // graph nodes before the expert kernels. Preserve the FP32 branch
        // for routing/shared experts and write their routed input beside it.
        device half *packed=(device half *)(output+ulong(rows)*2048);
        packed[ulong(tid/32)*2048+col0+tid%32]=half(.25f*combined);
    }
    if(args[2]){
        device bfloat *packed=(device bfloat *)(output+args[2]);
        packed[ulong(tid/32)*2048+col0+tid%32]=bfloat(.25f*combined);
        packed[ulong(tid/32+8)*2048+col0+tid%32]=bfloat(0);
    }
}

// Register FP32 8x8 MMA for the target router, adapted from Splash's
// shared/gguf_float.metal and common/sgmatrix.h (Apache-2.0). Unlike the
// draft projection, both stored BF16 weights and FP32 activations widen/read
// exactly: this path does not round activations to BF16. Eight independent
// K partitions reuse each weight for all live rows; the odd 257th column is
// guarded on both loads and stores.
inline thread float2 &sm_router_elements(thread simdgroup_matrix<float,8,8>&m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}
__attribute__((always_inline)) inline void sm_router_mma(thread float2&sum,float2 a,float2 b) {
    simdgroup_matrix<float,8,8>A,B,C,D;
    sm_router_elements(A)=a;sm_router_elements(B)=b;sm_router_elements(C)=sum;
    simdgroup_multiply_accumulate(D,A,B,C);sum=sm_router_elements(D);
}
kernel void sm_router_bf16_f32(device const float*x [[buffer(0)]],device const bfloat*w [[buffer(1)]],
    device float*y [[buffer(2)]],constant uint*a [[buffer(3)]],uint tile [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint K=a[0],N=a[1],rows=a[2],stride=a[3];
    const uint qid=lane>>2,fm=(qid&4)|((lane>>1)&3),fn=((qid&2)<<1)|((lane&1)<<1);
    const uint column=tile*8+fn,steps=K/64,first=sg*steps/8,last=(sg+1)*steps/8;
    float2 even(0),odd(0);
    uint4 next0(0),next1(0);
    auto fetch=[&](uint step,thread uint4&b0,thread uint4&b1){
        const uint k=step*64+fm*8;
        b0=column<N?*(device const uint4*)(w+ulong(column)*K+k):uint4(0);
        b1=column+1<N?*(device const uint4*)(w+ulong(column+1)*K+k):uint4(0);
    };
    if(first<last)fetch(first,next0,next1);
    for(uint step=first;step<last;++step){
        const uint4 b0=next0,b1=next1;
        if(step+1<last)fetch(step+1,next0,next1);
        const uint k=step*64+fn*8;
        float4 x0(0),x1(0),x2(0),x3(0);
        if(fm<rows){device const float4*p=(device const float4*)(x+ulong(fm)*stride+k);x0=p[0];x1=p[1];x2=p[2];x3=p[3];}
#pragma unroll
        for(ushort j=0;j<8;++j){
            const float2 av(j<4?x0[j]:x1[j-4],j<4?x2[j]:x3[j-4]);
            const float2 bv(float(as_type<bfloat2>(b0[j/2])[j%2]),float(as_type<bfloat2>(b1[j/2])[j%2]));
            if(j&1)sm_router_mma(odd,av,bv);else sm_router_mma(even,av,bv);
        }
    }
    threadgroup float2 parts[8][32];parts[sg][lane]=even+odd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0 && fm<rows){float2 sum(0);for(uint s=0;s<8;++s)sum+=parts[s][lane];
        if(column<N)y[ulong(fm)*N+column]=sum.x;
        if(column+1<N)y[ulong(fm)*N+column+1]=sum.y;
    }
}

// Gather accepted target rows, concatenate taps, and round once to BF16.
// Replaces GET_ROWS -> FP32 FEATURES -> PACK_BF16 without materializing the
// two FP32 copies. Padding never dereferences the row index or feature data.
kernel void sm_dflash_feature_pack(device bfloat*out [[buffer(0)]],
    device const float*f0 [[buffer(1)]],device const float*f1 [[buffer(2)]],
    device const float*f2 [[buffer(3)]],device const float*f3 [[buffer(4)]],
    device const float*f4 [[buffer(5)]],device const float*f5 [[buffer(6)]],
    device const float*f6 [[buffer(7)]],device const float*f7 [[buffer(8)]],
    device const int*rows [[buffer(9)]],constant uint*a [[buffer(10)]],uint3 i [[thread_position_in_grid]]){
    device const float*features[]={f0,f1,f2,f3,f4,f5,f6,f7};
    bfloat value=bfloat(0.0f);
    if(i.z<a[2]){
        const uint row=a[3]?uint(rows[i.z]):i.z;
        value=bfloat(features[i.y][ulong(row)*a[4+i.y]+i.x]);
    }
    out[(ulong(i.z)*a[1]+i.y)*a[0]+i.x]=value;
}
