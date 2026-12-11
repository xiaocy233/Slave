#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#ifndef QSA_TILE_N
#define QSA_TILE_N 32
#endif
#ifndef SM_QSA_PREFETCH
#define SM_QSA_PREFETCH 0
#endif

// Experimental sparse attention for eight consecutive queries (GQA=8).
// Union entries retain a bit for every query/token; no selected token is lost.
// a[0..10] match sm_qsa_flash_mpp; a[11]=cache rows, a[12]=list stride in uints.
template<uint QG>
kernel void sm_qsa_group_lists_impl(device const int *selected [[buffer(0)]],device uint *lists [[buffer(1)]],
                             constant uint *a [[buffer(2)]],threadgroup atomic_uint *mask [[threadgroup(0)]],
                             uint group [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint warp[8],running;
    uint blocks=(a[11]+3)/4,first=group*QG;
    for(uint b=tid;b<blocks;b+=256)atomic_store_explicit(mask+b,0,memory_order_relaxed);
    if(tid==0)running=0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<QG*a[1];i+=256){
        uint row=i/a[1],col=i%a[1];
        uint original=first+row;
        int id=original<a[0]?selected[ulong(original)*a[1]+col]:-1;
        if(id>=0&&uint(id)<a[11])atomic_fetch_or_explicit(mask+uint(id)/4,1u<<(row*4+(uint(id)&3)),memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint *out=lists+ulong(group)*a[12];
    for(uint base=0;base<blocks;base+=256){
        uint b=base+tid,value=b<blocks?atomic_load_explicit(mask+b,memory_order_relaxed):0;
        uint valid=uint(value!=0),prefix=simd_prefix_exclusive_sum(valid),sum=simd_sum(valid);
        if(lane==0)warp[sg]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint index=running+prefix,total=0;
        for(uint j=0;j<8;++j){if(j<sg)index+=warp[j];total+=warp[j];}
        if(valid){out[1+index*2]=b;out[2+index*2]=value;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid==0)running+=total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(tid==0)out[0]=running;
}

template<uint QG>
kernel void sm_qsa_group_queries_impl(device const float *q [[buffer(0)]],device half *packed [[buffer(1)]],
                               constant uint *a [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
    uint i=g.x,group=g.y/a[9],kv=g.y%a[9],h=i/64,c=i%64,row=group*QG+h/8;
    float4 v(0);
    if(row<a[0])v=*(device const float4*)(q+ulong(row)*a[3]+ulong(kv*8+h%8)*a[2]+c*4)*as_type<float>(a[8]);
    ((device half4*)packed)[ulong(g.y)*QG*8*64+i]=half4(clamp(v,float4(-65504),float4(65504)));
}

// Optional INT8 working copy. Persistent KV and decode retain FP16.
kernel void sm_qsa_group_quantize(device const half *k,device const half *v,
                                  device char *qk,device char *qv,device float2 *scales,
                                  constant uint *a,uint2 group [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    uint token=group.x,head=group.y;
    ulong base=ulong(token)*a[5]+head*a[4];
    float4 k0=float4(*(device const half4*)(k+base+lane*8));
    float4 k1=float4(*(device const half4*)(k+base+lane*8+4));
    float4 v0=float4(*(device const half4*)(v+base+lane*8));
    float4 v1=float4(*(device const half4*)(v+base+lane*8+4));
    float4 km=max(abs(k0),abs(k1)),vm=max(abs(v0),abs(v1));
    float ks=simd_max(max(max(km.x,km.y),max(km.z,km.w)))/127.f;
    float vs=simd_max(max(max(vm.x,vm.y),max(vm.z,vm.w)))/127.f;
    float ki=ks>0?1.f/ks:0,vi=vs>0?1.f/vs:0;
    *(device char4*)(qk+base+lane*8)=char4(clamp(rint(k0*ki),-127.f,127.f));
    *(device char4*)(qk+base+lane*8+4)=char4(clamp(rint(k1*ki),-127.f,127.f));
    *(device char4*)(qv+base+lane*8)=char4(clamp(rint(v0*vi),-127.f,127.f));
    *(device char4*)(qv+base+lane*8+4)=char4(clamp(rint(v1*vi),-127.f,127.f));
    if(lane==0)scales[ulong(token)*a[9]+head]=float2(ks,vs);
}

template<typename Cache,uint QG,uint TN=QSA_TILE_N,uint SG=QG,bool Split=false,bool Packed=false>
kernel void sm_qsa_group_attention_impl(device float *out [[buffer(0)]],device half *query [[buffer(1)]],
                                 device const Cache *kc [[buffer(2)]],device const Cache *vc [[buffer(3)]],
                                 device const uint *lists [[buffer(4)]],constant uint *a [[buffer(5)]],
                                 device const float2 *scales [[buffer(6)]],
                                 uint3 g [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    constexpr bool quantized=is_same<Cache,int8_t>::value;
    constexpr uint R=QG*8,Threads=SG*32;
    constexpr uint TB=TN/4,LP=TN/8,chunks=quantized?16:32;
    uint group=g.y,kvhead=g.x;
    device const uint *list=lists+ulong(group)*a[12];uint count=list[0];
    threadgroup Cache kv[TN*256];threadgroup half prob[R*TN];
    threadgroup float2 kv_scales[TN];
    threadgroup float score[R*TN],fac[R],sum[R],peak[R];
    threadgroup uint blocks[TB],masks[TB];
    threadgroup atomic_uint rescale;
    if(tid<R){sum[tid]=0;peak[tid]=-INFINITY;}
    tensor<device half,dextents<int32_t,2>,tensor_inline> Q(query+ulong(group*a[9]+kvhead)*R*256,dextents<int32_t,2>(256,R));
    tensor<threadgroup Cache,dextents<int32_t,2>,tensor_inline> KV(kv,dextents<int32_t,2>(256,TN));
    tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> P(prob,dextents<int32_t,2>(TN,R));
    tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> S(score,dextents<int32_t,2>(TN,R));
    constexpr auto ds=matmul2d_descriptor(R,TN,256,false,true,false);
    constexpr auto dv=matmul2d_descriptor(R,256,TN,false,false,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<ds,execution_simdgroups<SG>> qs;
    matmul2d<dv,execution_simdgroups<SG>> pv;
    auto qa=Q.template slice<256,R>(0,0);auto kb=KV.template slice<256,TN>(0,0);
    auto scores=S.template slice<TN,R>(0,0);auto p=P.template slice<TN,R>(0,0);
    auto acc=pv.template get_destination_cooperative_tensor<decltype(p),decltype(kb),float>();
    for(ushort i=0;i<acc.get_capacity();++i)acc[i]=0;
    uint begin=0,end=count;
    if constexpr(Split){
        // Splash sparse_attention_tile.h: balance whole eight-block units,
        // at least 48 blocks per split or 32 splits for a short list.
        uint units=(count+7)/8,used=clamp(max((count+47)/48,min(32u,units)),1u,a[13]);
        uint per=((count+used-1)/used+7)/8*8;
        begin=min(count,g.z*per);end=min(count,begin+per);
    }
    constexpr bool prefetch=quantized && SM_QSA_PREFETCH;
    uint4 incoming[prefetch ? (TN*chunks+Threads-1)/Threads : 1];
    auto load_ahead=[&](uint first,device const Cache *cache,uint stride,uint head_stride) {
        if constexpr(prefetch)for(uint i=tid;i<TN*chunks;i+=Threads) {
            uint token=i/chunks,d=i%chunks,entry=first+token/4;
            uint mask=entry<end?list[2+entry*2]:0;
            uint id=entry<end?list[1+entry*2]*4+token%4:0;
            incoming[i/Threads]=mask&&id<a[11]?*(device const uint4*)(cache+ulong(id)*stride+ulong(kvhead)*head_stride+d*16):uint4(0);
        }
    };
    if constexpr(prefetch)load_ahead(begin,kc,a[5],a[4]);
    for(uint first=begin;first<end;first+=TB){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<TB){bool valid=first+tid<end;blocks[tid]=valid?list[1+(first+tid)*2]:0;masks[tid]=valid?list[2+(first+tid)*2]:0;}
        if(tid==0)atomic_store_explicit(&rescale,0u,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(quantized)if(tid<TN){uint id=blocks[tid/4]*4+tid%4;
            kv_scales[tid]=masks[tid/4]&&id<a[11]?scales[ulong(id)*a[9]+kvhead]:float2(0);}
        for(uint i=tid;i<TN*chunks;i+=Threads){
            uint token=i/chunks,d=i%chunks,id=blocks[token/4]*4+token%4;
            if constexpr(prefetch)((threadgroup uint4*)kv)[i]=incoming[i/Threads];
            else if constexpr(quantized)
            ((threadgroup uint4*)kv)[i]=masks[token/4]&&id<a[11]?*(device const uint4*)(kc+ulong(id)*a[5]+ulong(kvhead)*a[4]+d*16):uint4(0);
            else
            ((threadgroup ulong2*)kv)[i]=masks[token/4]&&id<a[11]?*(device const ulong2*)(kc+ulong(id)*a[5]+ulong(kvhead)*a[4]+d*8):ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(prefetch)load_ahead(first,vc,a[7],a[6]);
        auto step_scores=qs.template get_destination_cooperative_tensor<decltype(qa),decltype(kb),float>();
        qs.run(qa,kb,step_scores);
        step_scores.store(scores);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Issue value reads before the independent softmax work.
        for(uint i=tid;i<TN*chunks;i+=Threads){
            uint token=i/chunks,d=i%chunks,id=blocks[token/4]*4+token%4;
            if constexpr(prefetch)((threadgroup uint4*)kv)[i]=incoming[i/Threads];
            else if constexpr(quantized)
            ((threadgroup uint4*)kv)[i]=masks[token/4]&&id<a[11]?*(device const uint4*)(vc+ulong(id)*a[7]+ulong(kvhead)*a[6]+d*16):uint4(0);
            else
            ((threadgroup ulong2*)kv)[i]=masks[token/4]&&id<a[11]?*(device const ulong2*)(vc+ulong(id)*a[7]+ulong(kvhead)*a[6]+d*8):ulong2(0);
        }
        // Four lanes per fused row, eight adjacent probabilities per lane.
        // This follows Splash's sparse attention decomposition and avoids
        // eight full-SIMD reductions for every staged token tile.
        for(uint sl=tid;sl<R*LP;sl+=Threads){
        uint h=sl/LP,col=(sl%LP)*8;float values[8],local=-INFINITY;
        for(uint j=0;j<8;++j){uint c=col+j;bool valid=(masks[c/4]>>(h/8*4+c%4))&1u;
            values[j]=valid?score[h*TN+c]*(quantized?kv_scales[c].x:1.f):-INFINITY;local=max(local,values[j]);}
        local=max(local,simd_shuffle_xor(local,1));if constexpr(LP>=4)local=max(local,simd_shuffle_xor(local,2));if constexpr(LP>=8)local=max(local,simd_shuffle_xor(local,4));
        float next=max(peak[h],local),add=0;
        for(uint j=0;j<8;++j){float pp=values[j]>-INFINITY?exp(values[j]-next):0;prob[h*TN+col+j]=half(pp*(quantized?kv_scales[col+j].y:1.f));add+=pp;}
        add+=simd_shuffle_xor(add,1);if constexpr(LP>=4)add+=simd_shuffle_xor(add,2);if constexpr(LP>=8)add+=simd_shuffle_xor(add,4);
        if(tid%LP==0){float f=next==peak[h]?1:exp(peak[h]-next);sum[h]=sum[h]*f+add;peak[h]=next;fac[h]=f;
            if(f!=1)atomic_store_explicit(&rescale,1u,memory_order_relaxed);}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(atomic_load_explicit(&rescale,memory_order_relaxed))
            for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i))acc[i]*=fac[acc.get_multidimensional_index(i)[1]];
        if constexpr(prefetch)if(first+TB<end)load_ahead(first+TB,kc,a[5],a[4]);
        pv.run(p,kb,acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr(Packed){
        // A contiguous cooperative store with live-row bounds, as Splash's
        // sparse tile uses, instead of 64 scalar scatter-address calculations
        // per thread into interleaved 258-word records. Statistics are separate.
        const uint slot=(group*a[9]+kvhead)*a[13]+g.z;
        const uint live_rows=min(QG,a[0]-group*QG)*8;
        auto target=tensor(out+ulong(slot)*live_rows*256,dextents<int,2>{256,int(live_rows)},array<int,2>{1,256});
        acc.store(target);
        if(tid<live_rows){const ulong total=ulong(a[0])*8*a[9]*a[13]*256;
            out[total+(ulong(slot)*live_rows+tid)*2]=peak[tid];out[total+(ulong(slot)*live_rows+tid)*2+1]=sum[tid];}
    }else{
    for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)){
        auto ix=acc.get_multidimensional_index(i);uint h=ix[1],row=group*QG+h/8;
        if(row<a[0]){
            if constexpr(Split)out[((ulong(row)*a[13]+g.z)*a[9]*8+kvhead*8+h%8)*258+ix[0]]=acc[i];
            else out[(ulong(row)*a[9]*8+kvhead*8+h%8)*256+ix[0]]=sum[h]>0?acc[i]/sum[h]:0;
        }
    }
    if constexpr(Split)if(tid<R){uint row=group*QG+tid/8;
        if(row<a[0]){device float*p=out+((ulong(row)*a[13]+g.z)*a[9]*8+kvhead*8+tid%8)*258;p[256]=peak[tid];p[257]=sum[tid];}}
    }
}
#define SM_QSA_GROUP(QG,SUFFIX) \
template [[host_name("sm_qsa_group_lists" SUFFIX)]] kernel decltype(sm_qsa_group_lists_impl<QG>) sm_qsa_group_lists_impl<QG>; \
template [[host_name("sm_qsa_group_queries" SUFFIX)]] kernel decltype(sm_qsa_group_queries_impl<QG>) sm_qsa_group_queries_impl<QG>; \
template [[host_name("sm_qsa_group_attention" SUFFIX)]] kernel decltype(sm_qsa_group_attention_impl<half,QG>) sm_qsa_group_attention_impl<half,QG>;
SM_QSA_GROUP(2, "_2")
template [[host_name("sm_qsa_group_attention_int8_2_wide")]] kernel decltype(sm_qsa_group_attention_impl<int8_t,2,64,8>) sm_qsa_group_attention_impl<int8_t,2,64,8>;
#undef SM_QSA_GROUP

// Decode uses the same union mask as prefill, with independent history splits.
template [[host_name("sm_qsa_decode_lists8")]] kernel decltype(sm_qsa_group_lists_impl<8>) sm_qsa_group_lists_impl<8>;
template [[host_name("sm_qsa_decode_queries8")]] kernel decltype(sm_qsa_group_queries_impl<8>) sm_qsa_group_queries_impl<8>;
template [[host_name("sm_qsa_decode_group8")]] kernel decltype(sm_qsa_group_attention_impl<half,8,32,8,true>) sm_qsa_group_attention_impl<half,8,32,8,true>;

template [[host_name("sm_qsa_decode_group8q8")]] kernel decltype(sm_qsa_group_attention_impl<int8_t,8,32,8,true>) sm_qsa_group_attention_impl<int8_t,8,32,8,true>;

template [[host_name("sm_qsa_decode_group8q8_packed")]] kernel decltype(sm_qsa_group_attention_impl<int8_t,8,32,8,true,true>) sm_qsa_group_attention_impl<int8_t,8,32,8,true,true>;
