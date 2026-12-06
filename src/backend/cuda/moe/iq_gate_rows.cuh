// One warp evaluates one gated MLP row for one selected expert (K=2048).
// We read each native 82-byte IQ2_S block with eight cooperating lanes.
__device__ __forceinline__ int signed_iq2_word(unsigned magnitudes, unsigned nibble) {
    const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
    // All IQ2_S magnitudes are positive. Negation cannot carry into another byte.
    return static_cast<int>((magnitudes ^ (bits * 255u)) + bits);
}

__device__ __forceinline__ float single_iq2_dot(const block_iq2_s *blocks, int group,
                                                const block_q8_1 &activation) {
    const block_iq2_s &block = blocks[group / 8];
    const int slot = threadIdx.x % 8; // agrees with group%8 for every dispatch
    const uintptr_t start = reinterpret_cast<uintptr_t>(block.qs);
    const unsigned skew = (start & 2) * 8;
    const auto *base = reinterpret_cast<const unsigned *>(start & ~uintptr_t(3));
    const unsigned q = base[slot], s = base[8 + slot];
    const unsigned meta =
        slot < 4 ? base[16 + slot]
                 : (slot == 4 && skew ? *reinterpret_cast<const unsigned short *>(base + 20) : 0u);
    const unsigned q_next = __shfl_sync(0xffffffffu, slot == 0 ? s : q, (slot + 1) % 8, 8);
    const unsigned s_next = __shfl_sync(0xffffffffu, slot == 0 ? meta : s, (slot + 1) % 8, 8);
    const unsigned indices = __funnelshift_r(q, q_next, skew);
    const unsigned signs = __funnelshift_r(s, s_next, skew);
    const unsigned byte = skew / 8 + slot;
    const unsigned high = __shfl_sync(0xffffffffu, meta, byte / 4, 8) >> (8 * (byte % 4));
    const unsigned scale = (__shfl_sync(0xffffffffu, meta, 2 + byte / 4, 8) >> (8 * (byte % 4))) & 255;
    const int *a = reinterpret_cast<const int *>(activation.qs);
    int lower = 0, upper = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned id = ((indices >> (8 * j)) & 255) | (((high >> (2 * j)) & 3) << 8);
        const unsigned sign = (signs >> (8 * j)) & 255;
        const uint64_t grid = iq2s_grid[id];
        const int v0 = signed_iq2_word(static_cast<unsigned>(grid), sign & 15);
        const int v1 = signed_iq2_word(static_cast<unsigned>(grid >> 32), sign >> 4);
        int &sum = j < 2 ? lower : upper;
        sum = __dp4a(v1, a[2 * j + 1], __dp4a(v0, a[2 * j], sum));
    }
    const int dot = (lower * int(scale & 15) + upper * int(scale >> 4) + (lower + upper) / 2) / 4;
    return (__half2float(block.d) * __low2float(activation.ds)) * dot;
}

__global__ void single_raw_iq2_gate_up(const void *up, const void *gate, const block_q8_1 *__restrict__ x,
                                       const int *__restrict__ ids, float *__restrict__ mid,
                                       const int *active) {
    constexpr int groups = IqExpertKernel::hidden / 32, rows = IqExpertKernel::inner, top = IqExpertKernel::top;
    const int lane = threadIdx.x, job = blockIdx.y, row = blockIdx.x * 4 + threadIdx.y;
    if (ids[job] < 0 || (active && job / top >= *active)) {
        if (!lane)
            mid[job * rows + row] = 0.f;
        return;
    }
    const int first = (ids[job] * rows + row) * groups + lane;
    const auto *up_blocks = reinterpret_cast<const block_iq2_s *>(up);
    const auto *gate_blocks = reinterpret_cast<const block_iq2_s *>(gate);
    const auto *act = x + (job / top) * groups + lane;
    float u = 0, g = 0;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        u += single_iq2_dot(up_blocks, first + j * 32, act[j * 32]);
        g += single_iq2_dot(gate_blocks, first + j * 32, act[j * 32]);
    }
    const float value = warp_reduce_sum<32>(u) * ggml_cuda_op_silu_single(warp_reduce_sum<32>(g));
    if (lane == 0)
        mid[job * rows + row] = value;
}
