#pragma once

namespace slave::native {
// The three GGUF matrices need not share an eviction decision. Keep the
// down projection resident by actual GPU use, independent of gate forecasts.
struct DownCache {
    int slots[256], recent[256], active[256], count, epoch;
    unsigned long long copies[2];
    ExpertTransfer list[256];
};
__global__ void plan_down_cache(DownCache *down, const int *gate_slots, const int *routes,
                                int jobs, int *down_jobs, int forecast_limit = -1) {
    const int e=threadIdx.x;
    const bool predict=forecast_limit>=0;
    __shared__ int uses[256], first[256], requests[256], victims[256];
    uses[e]=0;
    first[e]=jobs;
    if(!e && !predict) ++down->epoch;
    __syncthreads();
    for(int j=e;j<jobs;j+=256) {
        atomicAdd(uses+routes[j],1);
        if(predict) atomicMin(first+routes[j],j);
    }
    __syncthreads();
    const int slot=down->slots[e];
    const bool needed=gate_slots[e]>=0 && uses[e]>0;
    const int missing=__syncthreads_count(needed && slot<0);
    const int loads=predict ? min(missing,forecast_limit) : missing;
    if(loads) {
        uint64_t key=UINT64_MAX;
        if(needed && slot<0) key=predict ? (uint64_t(jobs-uses[e])<<32)|unsigned(first[e]) : unsigned(e);
        if(!needed && slot>=0) key=(1ull<<63)|(uint64_t(unsigned(down->recent[e]))<<16)|unsigned(slot);
        rank_cache_256(key,e,missing,loads,requests,victims);
        __syncthreads();
        if(e<loads) {
            const int old=victims[e], add=requests[e], dest=down->slots[old];
            down->slots[old]=-1;
            down->slots[add]=dest;
            down->list[e]={add,dest};
        }
    }
    __syncthreads();
    if(needed && !predict) down->recent[e]=down->epoch;
    if(!predict) down->active[e]=needed?down->slots[e]:-1;
    if(!e) {down->count=loads;down->copies[predict]+=loads;}
    if(predict) return;
    __syncthreads();
    for(int j=e;j<jobs;j+=256) down_jobs[j]=down->active[routes[j]];
}
__global__ void load_gate_cache(CacheState cache, CacheMatrix gate, CacheMatrix up) {
    for(int j=0;j<*cache.count;++j) {
        copy_expert_matrix(gate,cache.copies[j],blockIdx.x,gridDim.x);
        copy_expert_matrix(up,cache.copies[j],blockIdx.x,gridDim.x);
    }
}
__global__ void load_independent_down(const DownCache *cache, CacheMatrix down) {
    for(int j=0;j<cache->count;++j)
        copy_expert_matrix(down,cache->list[j],blockIdx.x,gridDim.x);
}
} // namespace slave::native
