// Included after iq_gate_cache.cuh. Reuse each decoded down weight for all
// verification rows routed to that expert, then preserve the ordered top-8 sum.
template<class Block, int Tile = 32>
__global__ void cached_down_parts(const Block *weights, const block_q8_1 *input,
                                   const int *ids, int jobs, float *parts) {
    if (!reuse_down_route(ids, jobs)) return;
    constexpr int width = 2048, groups = 16;
    constexpr int vectors = Tile * 2 * sizeof(Block) / sizeof(uint4);
    const int tid = threadIdx.x, row = tid / groups, sub = tid % groups;
    const int job = blockIdx.y, first = blockIdx.x * Tile, slot = ids[job];
    if (slot < 0) {
        if (tid < Tile) parts[size_t(job) * width + first + tid] = 0.f;
        return;
    }
    __shared__ unsigned matches[2];
    if (tid < 64) {
        const unsigned mask = __ballot_sync(0xffffffffu, tid < jobs && ids[tid] == slot);
        if (!(tid & 31)) matches[tid / 32] = mask;
    }
    __syncthreads();
    unsigned long long voters = matches[0] | (static_cast<unsigned long long>(matches[1]) << 32);
    if (job != __ffsll(voters) - 1) return;
    __shared__ uint4 tile[vectors];
    __shared__ unsigned table[std::is_same_v<Block, block_iq3_s> ? 512 : 1];
    if constexpr (std::is_same_v<Block, block_iq3_s>)
        for (int i = tid; i < 512; i += blockDim.x) table[i] = iq3s_grid[i];
    const auto *source = reinterpret_cast<const uint4 *>(weights + (size_t(slot) * width + first) * 2);
    for (int i = tid; i < vectors; i += blockDim.x) {
#if __CUDA_ARCH__ >= 800
        const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(source + i) : "memory");
#else
        tile[i] = source[i];
#endif
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
    const auto decoded = unpack_cached<Block, std::is_same_v<Block, block_iq3_s>>(
        reinterpret_cast<const Block *>(tile) + row * 2, sub, table);
    while (voters) {
        const int voter = __ffsll(voters) - 1;
        voters &= voters - 1;
        const float value = cached_projection<Block>(decoded, input[voter * groups + sub]);
        const float sum = warp_reduce_sum<groups>(value);
        if (!sub) parts[size_t(voter) * width + first + row] = sum;
    }
}

__global__ void finish_cached_down(const float *parts, const float *weights, float *output, int tokens, const int *ids) {
    if (!reuse_down_route(ids, tokens * 8)) return;
    constexpr int width = 2048, top = 8;
    const int col = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (col >= width || token >= tokens) return;
    const auto *p = parts + size_t(token) * top * width + col;
    const auto *w = weights + token * top;
    float sum = __fmul_rn(p[0], w[0]);
#pragma unroll
    for (int e = 1; e < top; ++e) sum = fmaf(p[e * width], w[e], sum);
    output[token * width + col] = sum;
}
