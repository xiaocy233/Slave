// Splash column/staged expert traversal adapted to Slave's FP16 operands,
// FP32 output, original cache slot table and compact IQ3_S. Apache-2.0.
#pragma clang fp reassociate(off)
template<class F> struct SmExpertPlaneColumn {
    device uchar *p0,*p1,*pm;
    typename F::Payload packed;typename F::Meta meta;
    void begin(device uchar*w,uint K,uint N,uint column,uint first=0) thread {
        const uint G=K/32,U=G/F::MetaGroups,t=column/64,r=column%64;
        p0=w+(ulong(t)*G*64+r)*F::P0;
        p1=w+ulong(N)*G*F::P0+(ulong(t)*G*64+r)*F::P1;
        pm=w+ulong(N)*G*(F::P0+F::P1)+(ulong(t)*U*64+r)*F::MetaBytes;
        packed=F::load(p0+ulong(first)*64*F::P0,p1+ulong(first)*64*F::P1);meta=F::loadMeta(pm+ulong(first/F::MetaGroups)*64*F::MetaBytes);
    }
    void next(uint g) thread {
        packed=F::load(p0+ulong(g+1)*64*F::P0,p1+ulong(g+1)*64*F::P1);
        if((g+1)/F::MetaGroups!=g/F::MetaGroups)meta=F::loadMeta(pm+ulong((g+1)/F::MetaGroups)*64*F::MetaBytes);
    }
};
// args: K,N,physical rows,job capacity,expert bytes. Both hit and miss
// descriptors keep the existing groups-of-four ABI; partial groups are valid.
template<bool Gate>struct SmExpertPlaneOut{typedef float Type;};
template<>struct SmExpertPlaneOut<true>{typedef half Type;};
template<class F,bool Gate,bool Merged=false,int Tile=-1,bool Direct=false,bool Pair=false>
kernel void sm_expert_planes_decode(device typename SmExpertPlaneOut<Gate>::Type*out [[buffer(0)]],device half*x [[buffer(1)]],
                                    device uchar*w0 [[buffer(2)]],device uchar*w1 [[buffer(3)]],
                                    device const int2*jobs [[buffer(4)]],constant uint*a [[buffer(5)]],device half*packed_input [[buffer(6)]],
                                    uint2 tg [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint K=a[0],N=a[1],rows=a[2];
    const bool direct=Direct || a[6];
    if(a[9])tg.y+=uint(((device const int4*)jobs)[a[3]+5].w);
    if(tg.y>=a[3])return;
    const bool dedup=a[5]>=2;
    const int2 job=Merged?int2(((device const int4*)jobs)[tg.y].xy):dedup?jobs[tg.y]:int2(((device const int*)jobs)[tg.y],int(0xffffff00u|(tg.y%8)));
    if(job.x<0)return;
    const uint expert=Merged?uint(job.x):dedup&&rows>4?uint(job.x)/2:uint(job.x);
    const uint base=Merged?0:dedup?(rows>4?(uint(job.x)&1)*4:0):tg.y/8;
    const uchar4 slots=as_type<uchar4>(job.y);uint source[Merged?8:4],dest[Merged?8:4],nr=0;
    for(uint r=0;r<4;++r)if(slots[r]<8){dest[nr]=(base+r)*8+slots[r];source[nr]=Gate?base+r:dest[nr];++nr;}
    if constexpr(Merged){
        const uchar4 high=as_type<uchar4>(((device const int4*)jobs)[tg.y].z);
        for(uint r=0;r<4;++r)if(high[r]<8){dest[nr]=(4+r)*8+high[r];source[nr]=Gate?4+r:dest[nr];++nr;}
    }
    // Separate column tiles from staged MMA tiles: an expert used by only
    // one/two rows needs 1 KiB of reduction storage, not the MMA stage.
    if constexpr(Tile==0) { if(nr>2)return; }
    if constexpr(Tile==1) { if(nr<=2)return; }
    const bool grouped=a[8];
    if constexpr(!Gate)if(grouped)for(uint r=0;r<nr;++r)source[r]=tg.y*8+r;
    const uint partition=sg/2,first=(K/32)*partition/2,last=(K/32)*(partition+1)/2;
    const uint columns=Gate?32:64,column=tg.x*columns+(Gate?0:sg%2)*32+lane;
    if(!nr||column>=N)return;
    SmExpertPlaneColumn<F>w;w.begin((Gate&&(sg&1)?w1:w0)+ulong(expert)*a[4],K,N,column,first);
    threadgroup half2 table[256];quant_pair_table<F>(table,tid,128);
    constexpr uint Simds=4;
    threadgroup half stage[Simds][Tile==0?128:2048];threadgroup half input[Simds][Direct || Tile==0?1:8*32];
    if(Tile==0 || (Tile<0 && nr<=2)){
        float sums[2]={0,0};
        for(uint g=first;g<last;++g){
            half4 v[8];dequant32_chunks<F>(w.packed,w.meta,g%F::MetaGroups,table,[&](ushort c,half4 lo,half4 hi){v[c]=lo;v[c+4]=hi;});
            if(g+1<last)w.next(g);
            if constexpr(Pair) if(nr==2) {
                // Two independent rows keep their original 32-product order,
                // but issue their dependency chains together. No extra weight
                // read, changed reduction, or padded MMA row is introduced.
                device const uint4 *x0=(device const uint4 *)(x+ulong(source[0])*K+32*g);
                device const uint4 *x1=(device const uint4 *)(x+ulong(source[1])*K+32*g);
                float2 pair_sum(0);
#pragma unroll
                for(ushort i=0;i<8;++i){
                    const uint4 p0=x0[i/2],p1=x1[i/2];
                    const float4 a0=float4(as_type<half4>(i%2?p0.zw:p0.xy));
                    const float4 a1=float4(as_type<half4>(i%2?p1.zw:p1.xy));
                    const float4 wv=float4(v[i]);
                    pair_sum+=float2(a0.x,a1.x)*wv.x;
                    pair_sum+=float2(a0.y,a1.y)*wv.y;
                    pair_sum+=float2(a0.z,a1.z)*wv.z;
                    pair_sum+=float2(a0.w,a1.w)*wv.w;
                }
                sums[0]+=pair_sum.x;sums[1]+=pair_sum.y;
                continue;
            }
#pragma unroll
            for(ushort r=0;r<2;++r){
                if(r>=nr)break;
                device const uint4*xr=(device const uint4*)(x+ulong(source[r])*K+32*g);float sum=0;
#pragma unroll
                for(ushort i=0;i<8;++i){
                    const uint4 packed_x=xr[i/2];
                    float4 xv=float4(as_type<half4>(i%2?packed_x.zw:packed_x.xy)),wv=float4(v[i]);
                    sum+=xv.x*wv.x;sum+=xv.y*wv.y;sum+=xv.z*wv.z;sum+=xv.w*wv.w;
                }sums[r]+=sum;
            }
        }
        threadgroup float*own=(threadgroup float*)stage[sg];
        for(uint r=0;r<nr;++r)own[r*32+lane]=sums[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(Gate){
            if(sg==1)for(uint r=0;r<(grouped?8:nr);++r){uint i=r*32+lane;
                half value=0;
                if(r<nr){
                    float gv=((threadgroup float*)stage[0])[i]+((threadgroup float*)stage[2])[i];
                    float uv=((threadgroup float*)stage[1])[i]+((threadgroup float*)stage[3])[i];
                    value=sm_hsat((gv/(1+exp(-gv)))*uv);
                }
                out[ulong(grouped?tg.y*8+r:dest[r])*N+column]=value;
            }
        }else if(partition==0)for(uint r=0;r<nr;++r)out[ulong(dest[r])*N+column]=sums[r]+((threadgroup float*)stage[sg+2])[r*32+lane];
        return;
    }
    if constexpr(Tile!=0) {
    constexpr auto desc=matmul2d_descriptor(8,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup>mm;
    auto at=tensor(input[sg],extents<int,32,8>(),array<int,2>{1,32});
    auto direct_input=tensor(Gate?x:packed_input+ulong(tg.y)*8*K,dextents<int,2>{int(K),8},array<int,2>{1,int(K)});
    auto bt=tensor(stage[sg],extents<int,32,32>(),array<int,2>{1,32});
    auto acc=mm.template get_destination_cooperative_tensor<decltype(at),decltype(bt),float>();
    for(ushort i=0;i<acc.get_capacity();++i)acc[i]=0;
    for(uint g=first;g<last;++g){
        dequant32<F>(w.packed,w.meta,g%F::MetaGroups,table,stage[sg]+(g&1)*1024+lane*32);
        if(!direct)for(uint r=0;r<8;++r)input[sg][r*32+lane]=r<nr?x[ulong(source[r])*K+g*32+lane]:half(0);
        simdgroup_barrier(mem_flags::mem_threadgroup);if(g+1<last)w.next(g);
        auto b=tensor(stage[sg]+(g&1)*1024,extents<int,32,32>(),array<int,2>{1,32});
        if(direct){auto direct=direct_input.template slice<32,8>(g*32,0);mm.run(direct,b,acc);}
        else mm.run(at,b,acc);
        // The direct path reads device activations and alternates weight
        // stages. Only the compact input stage is reused on every step.
        if(!direct)simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float*own=(threadgroup float*)stage[sg];
    for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)){auto ix=acc.get_multidimensional_index(i);own[ix[1]*32+ix[0]]=acc[i];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr(Gate){
        if(sg==1)for(uint row=0;row<(grouped?8:nr);++row){
            half value=0;
            if(row<nr){
                uint at=(direct?source[row]:row)*32+lane;
                float gv=((threadgroup float*)stage[0])[at]+((threadgroup float*)stage[2])[at];
                float uv=((threadgroup float*)stage[1])[at]+((threadgroup float*)stage[3])[at];
                value=sm_hsat((gv/(1+exp(-gv)))*uv);
            }
            out[ulong(grouped?tg.y*8+row:dest[row])*N+tg.x*32+lane]=value;
        }
    }else if(partition==0)for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)){auto ix=acc.get_multidimensional_index(i);uint row=ix[1],at=row*32+ix[0];if(row<nr)out[ulong(dest[row])*N+tg.x*64+sg*32+ix[0]]=acc[i]+((threadgroup float*)stage[sg+2])[at];}
    }
}

kernel void sm_expert_merge_jobs(device const int2*jobs [[buffer(0)]],device int4*out [[buffer(1)]],
    constant uint&a [[buffer(2)]],uint j [[thread_position_in_grid]]){
    if(j>=a)return;int2 job=jobs[j];int4 result(-1);
    if(job.x>=0){
        int partner=-1;
        for(uint i=0;i<a;++i)if(jobs[i].x==(job.x^1)){partner=int(i);break;}
        if(!(job.x&1))result=int4(job.x/2,job.y,partner>=0?jobs[partner].y:-1,0);
        else if(partner<0)result=int4(job.x/2,-1,job.y,0);
    }
    out[j]=result;
}

// Compact the retained expert descriptors and publish three indirect grids.
// A single 64-thread group covers every possible decode route (8 * 8).
// Prefix order preserves descriptor order; the arithmetic kernels are unchanged.
kernel void sm_expert_compact_jobs(device const int2*jobs [[buffer(0)]],device int4*out [[buffer(1)]],
    constant uint*a [[buffer(2)]],ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]){
    const uint count=a[0],rows=a[1];int4 result(-1);
    if(tid<count){const int2 job=jobs[tid];
        if(job.x>=0){
            if(rows<=4)result=int4(job.x,job.y,-1,0);
            else{
                int partner=-1;
                for(uint i=0;i<count;++i)if(jobs[i].x==(job.x^1)){partner=int(i);break;}
                if(!(job.x&1))result=int4(job.x/2,job.y,partner>=0?jobs[partner].y:-1,0);
                else if(partner<0)result=int4(job.x/2,-1,job.y,0);
            }
        }
    }
    const uint live=result.x>=0;
    const uchar4 lo=as_type<uchar4>(result.y),hi=as_type<uchar4>(result.z);
    const uint nr=uint(lo.x<8)+uint(lo.y<8)+uint(lo.z<8)+uint(lo.w<8)+
                  uint(hi.x<8)+uint(hi.y<8)+uint(hi.z<8)+uint(hi.w<8);
    const uint column=live && nr<=2;
    const uint rank=simd_prefix_exclusive_sum(live),sum=simd_sum(live);
    const uint colrank=simd_prefix_exclusive_sum(column),colsum=simd_sum(column);
    threadgroup uint counts[4];
    if((tid&31)==0){counts[sg]=sum;counts[2+sg]=colsum;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total=counts[0]+counts[1],cols=counts[2]+counts[3];
    const uint global_rank=rank+(sg?counts[0]:0),global_col=colrank+(sg?counts[2]:0);
    const uint at=a[5]?(column?global_col:cols+global_rank-global_col):global_rank;
    if(live)out[at]=result;
    if(tid<count && tid>=total)out[tid]=int4(-1);
    if(tid==0){
        out[count]=int4(a[2],total,1,0);
        out[count+1]=int4(a[3],total,1,0);
        out[count+2]=int4(a[4],total,1,0);
        if(a[5]){
            out[count+3]=int4(a[2],cols,1,0);out[count+4]=int4(a[3],cols,1,0);
            out[count+5]=int4(a[2],total-cols,1,cols);out[count+6]=int4(a[3],total-cols,1,cols);
        }
    }
}

// Compact each job's input once for all output-column tiles. The old
// down loop repeated this gather in every column tile at every K step.
kernel void sm_expert_planes_pack_down(device half*x [[buffer(0)]],device const int2*jobs [[buffer(1)]],
    device half*packed [[buffer(2)]],constant uint*a [[buffer(3)]],uint2 tg [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]){
    const uint K=a[0],rows=a[2];if(tg.y>=a[3])return;
    const bool dedup=a[5]>=2,merged=a[7];
    const int2 job=merged?int2(((device const int4*)jobs)[tg.y].xy):dedup?jobs[tg.y]:int2(((device const int*)jobs)[tg.y],int(0xffffff00u|(tg.y%8)));
    if(job.x<0)return;
    const uint base=merged?0:dedup?(rows>4?(uint(job.x)&1)*4:0):tg.y/8;
    uchar4 slots=as_type<uchar4>(job.y);uint source[8],nr=0;
    for(uint r=0;r<4;++r)if(slots[r]<8)source[nr++]=(base+r)*8+slots[r];
    if(merged){const uchar4 high=as_type<uchar4>(((device const int4*)jobs)[tg.y].z);
        for(uint r=0;r<4;++r)if(high[r]<8)source[nr++]=(4+r)*8+high[r];}
    if(nr<=2)return; // Column tile reads its original rows directly.
    const uint k=tg.x*256+tid;if(k>=K)return;
    for(uint r=0;r<8;++r)packed[(ulong(tg.y)*8+r)*K+k]=r<nr?x[ulong(source[r])*K+k]:half(0);
}

template<class F,int R>
inline auto sm_expert_planes_acc(device uchar*w,device half*x,uint K,uint N,uint row0,uint col0,
                                 threadgroup half*stage,threadgroup half2*table,ushort lane){
    constexpr auto desc=matmul2d_descriptor(R,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup>mm;
    auto at=tensor(x+ulong(row0)*K,dextents<int,2>{int(K),R},array<int,2>{1,int(K)});
    auto a=at.template slice<32,R>(0,0);
    auto b=tensor(stage,extents<int,32,32>(),array<int,2>{1,32});
    auto acc=mm.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();++i)acc[i]=0;
    SmExpertPlaneColumn<F>column;column.begin(w,K,N,col0+lane);
    for(uint g=0;g<K/32;++g){
        dequant32<F>(column.packed,column.meta,g%F::MetaGroups,table,stage+(g&1)*1024+lane*32);
        simdgroup_barrier(mem_flags::mem_threadgroup);if(g+1<K/32)column.next(g);
        a=at.template slice<32,R>(g*32,0);auto bs=tensor(stage+(g&1)*1024,extents<int,32,32>(),array<int,2>{1,32});mm.run(a,bs,acc);
    }
    return acc;
}
template<class F,int R>
inline void sm_expert_planes_gu(device uchar*g,device uchar*u,device half*x,device half*y,
    uint K,uint N,uint row0,uint col0,uint rows,threadgroup half*stage,threadgroup half2*table,ushort sg,ushort lane){
    auto acc=sm_expert_planes_acc<F,R>(sg&1?u:g,x,K,N,row0,col0,stage+sg*2048,table,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);threadgroup float*park=(threadgroup float*)(stage+(sg/2)*4096);
    if(!(sg&1))for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)){auto ix=acc.get_multidimensional_index(i);park[ix[1]*32+ix[0]]=acc[i];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg&1)for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)){auto ix=acc.get_multidimensional_index(i);if(ix[1]<rows){float gv=park[ix[1]*32+ix[0]];y[ulong(row0+ix[1])*N+col0+ix[0]]=sm_hsat((gv/(1+exp(-gv)))*acc[i]);}}
}
template<class F>
kernel void sm_moe_gu_planes(device uchar*R0 [[buffer(0)]],device uchar*R1 [[buffer(1)]],device uchar*S0 [[buffer(2)]],device uchar*S1 [[buffer(3)]],device half*X [[buffer(4)]],device half*Y [[buffer(5)]],device const int2*tiles [[buffer(6)]],device const int*locs [[buffer(7)]],constant SmMoeGuArgs&a [[buffer(8)]],uint2 tg [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]],ushort tid [[thread_index_in_threadgroup]]){
    threadgroup half stage[8192];threadgroup half2 table[256];
    int2 tl=tiles[tg.y];int e=tl.x&65535,loc=locs[e];uint rows=((tl.x>>16)&255)*16,col0=tg.x*64+(sg/2)*32;
    if(loc==-1){for(uint i=tid;i<rows*64;i+=128)Y[ulong(tl.y+i/64)*a.n_ff+tg.x*64+i%64]=0;return;}
    quant_pair_table<F>(table,tid,128);
    device uchar*g=loc>=0?R0+ulong(loc)*a.res_g_stride:S0+ulong(-2-loc)*a.stg_g_stride;
    device uchar*u=loc>=0?R1+ulong(loc)*a.res_u_stride:S1+ulong(-2-loc)*a.stg_u_stride;
#define SM_GU_PLANES(R) sm_expert_planes_gu<F,R>(g,u,X,Y,a.n_embd,a.n_ff,tl.y,col0,rows,stage,table,sg,lane)
    if(rows<=16){SM_GU_PLANES(16);}else if(rows<=32){SM_GU_PLANES(32);}else{SM_GU_PLANES(64);}
#undef SM_GU_PLANES
}
template<class F,int R>
inline void sm_expert_planes_dn(device uchar*w,device half*x,device half*y,uint K,uint N,uint row0,uint col0,uint rows,threadgroup half*stage,threadgroup half2*table,ushort lane){
    auto acc=sm_expert_planes_acc<F,R>(w,x,K,N,row0,col0,stage,table,lane);
    for(ushort i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)){auto ix=acc.get_multidimensional_index(i);if(ix[1]<rows)y[ulong(row0+ix[1])*N+col0+ix[0]]=sm_hsat(acc[i]);}
}
template<class F>
kernel void sm_moe_dn_planes(device uchar*R [[buffer(0)]],device uchar*S [[buffer(1)]],device half*X [[buffer(2)]],device half*Y [[buffer(3)]],device const int2*tiles [[buffer(4)]],device const int*locs [[buffer(5)]],constant SmMoeDnArgs&a [[buffer(6)]],uint2 tg [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]],ushort tid [[thread_index_in_threadgroup]]){
    threadgroup half stage[8192];threadgroup half2 table[256];int2 tl=tiles[tg.y];int e=tl.x&65535,loc=locs[e];uint rows=((tl.x>>16)&255)*16,col0=tg.x*128+sg*32;
    if(loc==-1){for(uint r=0;r<rows;++r)Y[ulong(tl.y+r)*a.n_embd+col0+lane]=0;return;}
    quant_pair_table<F>(table,tid,128);device uchar*w=loc>=0?R+ulong(loc)*a.res_d_stride:S+ulong(-2-loc)*a.stg_d_stride;
#define SM_DN_PLANES(R) sm_expert_planes_dn<F,R>(w,X,Y,a.n_ff,a.n_embd,tl.y,col0,rows,stage+sg*2048,table,lane)
    if(rows<=16){SM_DN_PLANES(16);}else if(rows<=32){SM_DN_PLANES(32);}else{SM_DN_PLANES(64);}
#undef SM_DN_PLANES
}
#define SM_EXPERT_PLANES(F,N) \
 template [[host_name("sm_expert_planes_gate_" N)]] kernel decltype(sm_expert_planes_decode<F,true>) sm_expert_planes_decode<F,true>; \
 template [[host_name("sm_expert_planes_down_" N)]] kernel decltype(sm_expert_planes_decode<F,false>) sm_expert_planes_decode<F,false>; \
 template [[host_name("sm_expert_planes_gate_merged_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true>) sm_expert_planes_decode<F,true,true>; \
 template [[host_name("sm_expert_planes_down_merged_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true>) sm_expert_planes_decode<F,false,true>; \
 template [[host_name("sm_expert_planes_gate_column_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true,0>) sm_expert_planes_decode<F,true,true,0>; \
 template [[host_name("sm_expert_planes_down_column_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true,0>) sm_expert_planes_decode<F,false,true,0>; \
 template [[host_name("sm_expert_planes_gate_staged_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true,1>) sm_expert_planes_decode<F,true,true,1>; \
 template [[host_name("sm_expert_planes_down_staged_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true,1>) sm_expert_planes_decode<F,false,true,1>; \
 template [[host_name("sm_expert_planes_gate_direct_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true,-1,true>) sm_expert_planes_decode<F,true,true,-1,true>; \
 template [[host_name("sm_expert_planes_down_direct_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true,-1,true>) sm_expert_planes_decode<F,false,true,-1,true>; \
 template [[host_name("sm_expert_planes_gate_direct_staged_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true,1,true>) sm_expert_planes_decode<F,true,true,1,true>; \
 template [[host_name("sm_expert_planes_down_direct_staged_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true,1,true>) sm_expert_planes_decode<F,false,true,1,true>; \
 template [[host_name("sm_expert_planes_gate_pair_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true,-1,true,true>) sm_expert_planes_decode<F,true,true,-1,true,true>; \
 template [[host_name("sm_expert_planes_gate_column_pair_" N)]] kernel decltype(sm_expert_planes_decode<F,true,true,0,true,true>) sm_expert_planes_decode<F,true,true,0,true,true>; \
 template [[host_name("sm_expert_planes_down_pair_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true,-1,true,true>) sm_expert_planes_decode<F,false,true,-1,true,true>; \
 template [[host_name("sm_expert_planes_down_column_pair_" N)]] kernel decltype(sm_expert_planes_decode<F,false,true,0,true,true>) sm_expert_planes_decode<F,false,true,0,true,true>; \
 template [[host_name("sm_moe_gu_planes_" N)]] kernel decltype(sm_moe_gu_planes<F>) sm_moe_gu_planes<F>; \
 template [[host_name("sm_moe_dn_planes_" N)]] kernel decltype(sm_moe_dn_planes<F>) sm_moe_dn_planes<F>;
SM_EXPERT_PLANES(FmtIQ3XXS,"iq3_xxs")
SM_EXPERT_PLANES(FmtIQ3S,"iq3_s")
SM_EXPERT_PLANES(FmtIQ2S,"iq2_s")
SM_EXPERT_PLANES(FmtIQ4XS,"iq4_xs")
SM_EXPERT_PLANES(FmtQ4K,"q4_K")
SM_EXPERT_PLANES(FmtQ5K,"q5_K")
