#pragma once

// Keep several reads from mapped host weights in flight. Each CTA owns
// disjoint output tiles even when a bank ends with a short last tile.
template<int Tile, int Stages>
__global__ void pipeline_expert_copies(CacheState cache, CacheMatrix gate, CacheMatrix up,
                                       CacheMatrix down, bool down_only) {
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if (threadIdx.x) return;
    __shared__ __align__(128) unsigned char tiles[Stages][Tile];
    __shared__ __align__(8) unsigned long long barriers[Stages];
    unsigned state[Stages]{}, size[Stages]{}, smem[Stages], sync[Stages];
    unsigned char *dest[Stages]{};
    const int count = *cache.count;
    if (!count) return;
    const int ng = down_only ? 0 : int((gate.stride * sizeof(uint4) + Tile - 1) / Tile);
    const int nu = down_only ? 0 : int((up.stride * sizeof(uint4) + Tile - 1) / Tile);
    const int per = ng + nu + int((down.stride * sizeof(uint4) + Tile - 1) / Tile);
    const int total = count * per;
    if (blockIdx.x >= total) return;
#pragma unroll
    for (int i=0; i<Stages; ++i) {
        smem[i] = unsigned(__cvta_generic_to_shared(tiles[i]));
        sync[i] = unsigned(__cvta_generic_to_shared(barriers+i));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sync[i]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto issue = [&](int id, int stage) {
        const auto copy = cache.copies[id/per];
        int tile = id % per;
        const auto &m = tile < ng ? gate : tile < ng+nu ? up : down;
        tile -= tile < ng ? 0 : tile < ng+nu ? ng : ng+nu;
        const size_t offset = size_t(tile)*Tile;
        const auto *source = reinterpret_cast<const char *>(m.host + size_t(copy.expert)*m.stride) + offset;
        dest[stage] = reinterpret_cast<unsigned char *>(m.device + size_t(copy.slot)*m.stride) + offset;
        size[stage] = unsigned(min(size_t(Tile), m.stride*sizeof(uint4) - offset));
        unsigned long long token;
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0,[%1],%2;"
                     : "=l"(token) : "r"(sync[stage]),"r"(size[stage]) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                     :: "r"(smem[stage]),"l"(source),"r"(size[stage]),"r"(sync[stage]) : "memory");
    };
#pragma unroll
    for (int i=0; i<Stages; ++i) {
        const int id = int(blockIdx.x) + i * int(gridDim.x);
        if (id < total) issue(id,i);
    }
    int stage = 0;
    for (int id=blockIdx.x; id<total; id+=gridDim.x) {
        unsigned ready;
        do {
            asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P,[%1],%2; "
                         "selp.u32 %0,1,0,P; }" : "=r"(ready) : "r"(sync[stage]),"r"(state[stage]) : "memory");
        } while (!ready);
        state[stage] ^= 1;
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0],[%1],%2;"
                     :: "l"(dest[stage]),"r"(smem[stage]),"r"(size[stage]) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        const int next = id + Stages * gridDim.x;
        if (next < total) {
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            issue(next,stage);
        }
        stage = (stage+1) % Stages;
    }
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#pragma unroll
    for (int i=0; i<Stages; ++i)
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sync[i]) : "memory");
#else
    for (int j=0; j<*cache.count; ++j) {
        const auto copy = cache.copies[j];
        if (!down_only) {
            copy_expert_matrix(gate,copy,blockIdx.x,gridDim.x);
            copy_expert_matrix(up,copy,blockIdx.x,gridDim.x);
        }
        copy_expert_matrix(down,copy,blockIdx.x,gridDim.x);
    }
#endif
}
