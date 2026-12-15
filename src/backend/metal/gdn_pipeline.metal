// Two-stage Metal implementation of QwenEdge's CUDA GDN prefill equations.
// CUDA attribution: Basalt 7240c5f1 (Jesus Gulfo, MIT), Infernix and ninfer
// (Apache-2.0). See cmake/LICENSE.basalt.txt and LICENSE.gdn-dependencies.txt.
// Inputs have already passed convolution and normalization. Parallel packet preparation is followed by the recurrent state update.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;using namespace mpp::tensor_ops;
#ifndef SM_GDN_TB
#define SM_GDN_TB 16
#endif
constant constexpr uint SM_GDN_PIPE_TB=SM_GDN_TB;

struct GdnPacket {
    half kq[2*SM_GDN_PIPE_TB*128];
    half solve[SM_GDN_PIPE_TB*SM_GDN_PIPE_TB],mqk[SM_GDN_PIPE_TB*SM_GDN_PIPE_TB];
    float prefix[SM_GDN_PIPE_TB],suffix[SM_GDN_PIPE_TB];
};

kernel void sm_gdn_pipeline_prepare(device GdnPacket *packets,device const float4 *q,device const float4 *k,
                            device const float *alpha,device const float *beta,device const float *bias,
                            device const float *rate,constant uint *a,uint2 g [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]]) {
    uint start=g.x*SM_GDN_PIPE_TB,head=g.y,h=head%a[0],length=min(SM_GDN_PIPE_TB,a[2]-start);
    device GdnPacket &p=packets[ulong(head)*((a[2]+SM_GDN_PIPE_TB-1)/SM_GDN_PIPE_TB)+g.x];
    threadgroup half kq[2*SM_GDN_PIPE_TB*128];threadgroup float products[2*SM_GDN_PIPE_TB*SM_GDN_PIPE_TB],lower[SM_GDN_PIPE_TB*SM_GDN_PIPE_TB];
    threadgroup float logs[SM_GDN_PIPE_TB],betas[SM_GDN_PIPE_TB];
    for(uint i=tid;i<2*SM_GDN_PIPE_TB*32;i+=128){uint row=i/32,c=i%32,t=row%SM_GDN_PIPE_TB;
        float4 v=t<length?(row<SM_GDN_PIPE_TB?k[ulong(start+t)*a[4]+h*32+c]:q[ulong(start+t)*a[3]+h*32+c]):float4(0);
        ((threadgroup half4*)kq)[i]=half4(v);((device half4*)p.kq)[i]=half4(v);
    }
    if(tid<32){float decay=0;
        if(lane<length){float z=alpha[ulong(start+lane)*a[5]+head]+bias[head];decay=(z>20?z:log(1+exp(z)))*rate[head];}
        float log=simd_prefix_inclusive_sum(decay),last=simd_shuffle(log,SM_GDN_PIPE_TB-1);
        if(lane<SM_GDN_PIPE_TB){logs[lane]=log;p.prefix[lane]=exp(log);p.suffix[lane]=exp(last-log);
            betas[lane]=lane<length?1/(1+exp(-beta[ulong(start+lane)*a[6]+head])):0;}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup half,dextents<int,2>,tensor_inline> A(kq,dextents<int,2>(128,2*SM_GDN_PIPE_TB));
    tensor<threadgroup float,dextents<int,2>,tensor_inline> C(products,dextents<int,2>(SM_GDN_PIPE_TB,2*SM_GDN_PIPE_TB));
    constexpr auto desc=matmul2d_descriptor(2*SM_GDN_PIPE_TB,SM_GDN_PIPE_TB,128,false,true,false);
    matmul2d<desc,execution_simdgroups<4>> mm;
    auto aa=A.template slice<128,2*SM_GDN_PIPE_TB>(0,0);
    auto bb=A.template slice<128,SM_GDN_PIPE_TB>(0,0);
    auto cc=C.template slice<SM_GDN_PIPE_TB,2*SM_GDN_PIPE_TB>(0,0);
    mm.run(aa,bb,cc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<SM_GDN_PIPE_TB*SM_GDN_PIPE_TB;i+=128){uint r=i/SM_GDN_PIPE_TB,c=i%SM_GDN_PIPE_TB;float decay=r>=c?exp(logs[r]-logs[c]):0;
        lower[i]=r>c?betas[r]*decay*products[r*SM_GDN_PIPE_TB+c]:0;
        p.mqk[i]=r>=c?half(decay*products[(SM_GDN_PIPE_TB+r)*SM_GDN_PIPE_TB+c]):half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<SM_GDN_PIPE_TB){float inverse[SM_GDN_PIPE_TB];
        for(uint r=0;r<SM_GDN_PIPE_TB;++r){float v=r==tid?1:0;
            for(uint j=0;j<r;++j)v=fma(-lower[r*SM_GDN_PIPE_TB+j],inverse[j],v);
            inverse[r]=v;p.solve[r*SM_GDN_PIPE_TB+tid]=half(v*betas[tid]);
        }
    }
}

inline float4 gdn_committed(float4 state,device const float *updates,device const int *control,
                             uint slots,uint heads,uint head,uint row,uint lane) {
    int keep=control[0]-control[2];uint base=uint(control[1])*slots*heads+head;
    for(int t=1;t<keep;++t){device const float *u=updates+(base+t*heads)*260;
        state=fma(((device const float4*)u)[lane],float4(u[128+row]),state*u[256]);}
    return state;
}


// State rows are independent. Keep each 16-token packet and its reduction
// dimensions unchanged, with eight rows per SIMD group for both variants.
template<int Rows>
kernel void sm_gdn_pipeline_rows(device float *out,device const float4 *q,device const float4 *k,
                            device const float *v,device const float *alpha,device const float *beta,
                            device const float *bias,device const float *rate,device float4 *bank,
                            device const int *control,constant uint *a,device GdnPacket *packets,
                            uint2 g [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    uint head=g.y,rg=g.x,hv=a[1],chunks=(a[2]+SM_GDN_PIPE_TB-1)/SM_GDN_PIPE_TB;if(rg>=128/Rows||head>=hv)return;
    threadgroup half state_h[Rows*128],residual[Rows*SM_GDN_PIPE_TB],delta[Rows*SM_GDN_PIPE_TB],weighted[Rows*SM_GDN_PIPE_TB];
    threadgroup float products[Rows*2*SM_GDN_PIPE_TB];
    tensor<threadgroup half,dextents<int,2>,tensor_inline> S(state_h,dextents<int,2>(128,Rows));
    tensor<threadgroup half,dextents<int,2>,tensor_inline> P(residual,dextents<int,2>(SM_GDN_PIPE_TB,Rows)),D(delta,dextents<int,2>(SM_GDN_PIPE_TB,Rows)),W(weighted,dextents<int,2>(SM_GDN_PIPE_TB,Rows));
    tensor<threadgroup float,dextents<int,2>,tensor_inline> C(products,dextents<int,2>(2*SM_GDN_PIPE_TB,Rows));
    constexpr auto proj_desc=matmul2d_descriptor(Rows,2*SM_GDN_PIPE_TB,128,false,true,false);
    constexpr auto small_desc=matmul2d_descriptor(Rows,SM_GDN_PIPE_TB,SM_GDN_PIPE_TB,false,true,false);
    constexpr auto update_desc=matmul2d_descriptor(Rows,128,SM_GDN_PIPE_TB,false,false,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<proj_desc,execution_simdgroups<Rows/8>> project;
    matmul2d<small_desc,execution_simdgroups<Rows/8>> small;
    matmul2d<update_desc,execution_simdgroups<Rows/8>> update;
    auto ss=S.template slice<128,Rows>(0,0);
    auto ps=P.template slice<SM_GDN_PIPE_TB,Rows>(0,0),ds=D.template slice<SM_GDN_PIPE_TB,Rows>(0,0),ws=W.template slice<SM_GDN_PIPE_TB,Rows>(0,0);
    auto cc=C.template slice<2*SM_GDN_PIPE_TB,Rows>(0,0);
    tensor<device half,dextents<int,2>,tensor_inline> InitialK(packets[ulong(head)*chunks].kq,dextents<int,2>(128,SM_GDN_PIPE_TB));
    auto ik=InitialK.template slice<128,SM_GDN_PIPE_TB>(0,0);
    auto state=update.template get_destination_cooperative_tensor<decltype(ws),decltype(ik),float>();
    device float *updates=(device float*)(bank+hv*128*32);
    for(ushort i=0;i<state.get_capacity();++i)if(state.is_valid_element(i)){
        auto ix=state.get_multidimensional_index(i);uint row=rg*Rows+ix[1],col=ix[0],off=(head*128+row)*32+col/4;
        float4 s=a[9]?bank[off]:a[8]?gdn_committed(bank[off],updates,control,a[8],hv,head,row,col/4):bank[uint(*control)*hv*128*32+off];
        state[i]=s[col%4];
    }
    for(uint chunk=0;chunk<chunks;++chunk){
        uint start=chunk*SM_GDN_PIPE_TB,length=min(SM_GDN_PIPE_TB,a[2]-start);
        device GdnPacket &packet=packets[ulong(head)*chunks+chunk];
        tensor<device half,dextents<int,2>,tensor_inline> KQ(packet.kq,dextents<int,2>(128,2*SM_GDN_PIPE_TB));
        tensor<device half,dextents<int,2>,tensor_inline> Solve(packet.solve,dextents<int,2>(SM_GDN_PIPE_TB,SM_GDN_PIPE_TB)),MQK(packet.mqk,dextents<int,2>(SM_GDN_PIPE_TB,SM_GDN_PIPE_TB));
        auto kq=KQ.template slice<128,2*SM_GDN_PIPE_TB>(0,0);
        auto kk=KQ.template slice<128,SM_GDN_PIPE_TB>(0,0);
        auto solve=Solve.template slice<SM_GDN_PIPE_TB,SM_GDN_PIPE_TB>(0,0),mqk=MQK.template slice<SM_GDN_PIPE_TB,SM_GDN_PIPE_TB>(0,0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort i=0;i<state.get_capacity();++i)if(state.is_valid_element(i)){auto ix=state.get_multidimensional_index(i);state_h[ix[1]*128+ix[0]]=half(state[i]);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        project.run(ss,kq,cc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<Rows*SM_GDN_PIPE_TB;i+=Rows*4){uint row=i/SM_GDN_PIPE_TB,t=i%SM_GDN_PIPE_TB;
            residual[i]=t<length?half(v[ulong(start+t)*a[7]+head*128+rg*Rows+row]-packet.prefix[t]*products[row*2*SM_GDN_PIPE_TB+t]):half(0);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto change=small.template get_destination_cooperative_tensor<decltype(ps),decltype(solve),float>();
        small.run(ps,solve,change);
        for(ushort i=0;i<change.get_capacity();++i)if(change.is_valid_element(i)){auto ix=change.get_multidimensional_index(i);
            delta[ix[1]*SM_GDN_PIPE_TB+ix[0]]=half(change[i]);weighted[ix[1]*SM_GDN_PIPE_TB+ix[0]]=half(change[i]*packet.suffix[ix[0]]);}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto result=small.template get_destination_cooperative_tensor<decltype(ds),decltype(mqk),float>();
        small.run(ds,mqk,result);
        for(ushort i=0;i<result.get_capacity();++i)if(result.is_valid_element(i)){auto ix=result.get_multidimensional_index(i);uint t=ix[0],row=ix[1];
            if(t<length)out[(ulong(start+t)*hv+head)*128+rg*Rows+row]=fma(packet.prefix[t],products[row*2*SM_GDN_PIPE_TB+SM_GDN_PIPE_TB+t],result[i])*rsqrt(128.f);}
        for(ushort i=0;i<state.get_capacity();++i)if(state.is_valid_element(i))state[i]*=packet.prefix[SM_GDN_PIPE_TB-1];
        update.run(ws,kk,state);
    }
    for(ushort i=0;i<state.get_capacity();++i)if(state.is_valid_element(i)){auto ix=state.get_multidimensional_index(i);((device float*)bank)[(head*128+rg*Rows+ix[1])*128+ix[0]]=state[i];}
}

template [[host_name("sm_gdn_pipeline_recur")]] kernel decltype(sm_gdn_pipeline_rows<32>) sm_gdn_pipeline_rows<32>;
template [[host_name("sm_ssd_gdn_recur")]] kernel decltype(sm_gdn_pipeline_rows<16>) sm_gdn_pipeline_rows<16>;
