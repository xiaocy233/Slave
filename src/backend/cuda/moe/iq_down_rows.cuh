// Included in iq_moe.cu after weight_dot. One half warp handles one expert.
// All lanes reuse the same Q8 group across consecutive down-projection rows.
template <int layout>
__device__ __forceinline__ float weighted_down_group(const void *w, int group, const block_q8_1 &activation) {
    if constexpr (layout != 1) {
        return weight_dot<layout>(w, group, activation);
    } else {
        const int sub = group % 8;
        const auto &block = reinterpret_cast<const block_iq3_s *>(w)[group / 8];
        const unsigned lo0 = get_int_b2(block.qs, sub * 2);
        const unsigned lo1 = get_int_b2(block.qs, sub * 2 + 1);
        const unsigned high = block.qh[sub], signs = get_int_b2(block.signs, sub);
        const int *q = reinterpret_cast<const int *>(activation.qs);
        int product = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const unsigned low = j < 4 ? lo0 : lo1;
            const unsigned index = ((low >> (8 * (j % 4))) & 255u) | (((high >> j) & 1u) << 8);
            const unsigned magnitude = iq3s_grid[index];
            const unsigned nibble = (signs >> (4 * j)) & 15u;
            const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
            // Magnitudes are positive odd bytes. Each negative byte equals
            // ~magnitude+1 and cannot carry into the next byte.
            const unsigned signed_bytes = (magnitude ^ (bits * 255u)) + bits;
            product = __dp4a(static_cast<int>(signed_bytes), q[j], product);
        }
        product *= 1 + 2 * ((block.scales[sub / 2] >> (4 * (sub % 2))) & 15);
        return (__half2float(block.d) * __low2float(activation.ds)) * product;
    }
}

template <int layout, int tile, bool Mapped = false>
__global__ void down_weighted_rows(const void *w, const block_q8_1 *__restrict__ x,
                                   const int *__restrict__ ids, const float *__restrict__ weights, int rows,
                                   float *__restrict__ out, const int *active = nullptr,
                                   const void *mapped = nullptr, int mapped_base = 0) {
    constexpr int top = IqExpertKernel::top, groups = IqExpertKernel::inner / 32;
    const int lane = threadIdx.x % groups, expert = threadIdx.x / groups;
    const int token = blockIdx.y, job = token * top + expert, first = blockIdx.x * tile;
    if (active && token >= *active) {
        if (threadIdx.x < tile)
            out[token * rows + first + threadIdx.x] = 0.f;
        return;
    }
    int slot = ids[job];
    if constexpr (Mapped) {
        if (slot >= mapped_base) {
            w = mapped;
            slot -= mapped_base;
        }
    }
    const int base = (slot * rows + first) * groups + lane;
    const block_q8_1 &activation = x[job * groups + lane];
    __shared__ float part[top][tile];
#pragma unroll
    for (int r = 0; r < tile; r++) {
        const float v = slot < 0 ? 0.f : weighted_down_group<layout>(w, base + r * groups, activation);
        const float sum = warp_reduce_sum<groups>(v);
        if (lane == 0)
            part[expert][r] = sum;
    }
    __syncthreads();
    if (threadIdx.x < tile) {
        const int r = threadIdx.x;
        const float *route = weights + token * top;
        float sum = __fmul_rn(part[0][r], route[0]);
#pragma unroll
        for (int e = 1; e < top; e++)
            sum = fmaf(part[e][r], route[e], sum);
        out[token * rows + first + r] = sum;
    }
}
