// Included in iq_moe.cu after weight_dot. One half warp handles one expert.
// All lanes reuse the same Q8 group across consecutive down-projection rows.
template <int layout>
__device__ __forceinline__ float weighted_down_group(const void *w, int group, const block_q8_1 &activation,
                                                     const unsigned *s_grid, const int *q_reg, float d_act) {
    if constexpr (layout != 1) {
        return weight_dot<layout>(w, group, activation);
    } else {
        const int sub = group % 8;
        const auto &block = reinterpret_cast<const block_iq3_s *>(w)[group / 8];
        const unsigned lo0 = get_int_b2(block.qs, sub * 2);
        const unsigned lo1 = get_int_b2(block.qs, sub * 2 + 1);
        const unsigned high = block.qh[sub], signs = get_int_b2(block.signs, sub);
        int product = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const unsigned low = j < 4 ? lo0 : lo1;
            const unsigned index = ((low >> (8 * (j % 4))) & 255u) | (((high >> j) & 1u) << 8);
            const unsigned magnitude = s_grid[index];
            const unsigned nibble = (signs >> (4 * j)) & 15u;
            const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
            // Magnitudes are positive odd bytes. Each negative byte equals
            // ~magnitude+1 and cannot carry into the next byte.
            const unsigned signed_bytes = (magnitude ^ (bits * 255u)) + bits;
            product = __dp4a(static_cast<int>(signed_bytes), q_reg[j], product);
        }
        product *= 1 + 2 * ((block.scales[sub / 2] >> (4 * (sub % 2))) & 15);
        return (__half2float(block.d) * d_act) * product;
    }
}

template <int layout, int tile>
__global__ void down_weighted_rows(const void *w, const block_q8_1 *__restrict__ x,
                                   const int *__restrict__ ids, const float *__restrict__ weights, int rows,
                                   float *__restrict__ out, const int *active = nullptr, int auto_tokens = 0) {
    if (auto_tokens && reuse_down_route(ids, auto_tokens * 8)) return;
    constexpr int top = IqExpertKernel::top, groups = IqExpertKernel::inner / 32;
    const int lane = threadIdx.x % groups, expert = threadIdx.x / groups;
    const int token = blockIdx.y, job = token * top + expert, first = blockIdx.x * tile;
    if (active && token >= *active) {
        if (threadIdx.x < tile)
            out[token * rows + first + threadIdx.x] = 0.f;
        return;
    }
    __shared__ unsigned s_grid[layout == 1 ? 512 : 1];
    if constexpr (layout == 1) {
        for (int k = threadIdx.x; k < 512; k += blockDim.x)
            s_grid[k] = iq3s_grid[k];
        __syncthreads();
    }
    const int slot = ids[job];
    const int base = (slot * rows + first) * groups + lane;
    const block_q8_1 &activation = x[job * groups + lane];
    int q_reg[8]{};
    float d_act = 0.f;
    if constexpr (layout == 1) {
        if (slot >= 0) {
            const int *qp = reinterpret_cast<const int *>(activation.qs);
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[j] = qp[j];
            d_act = __low2float(activation.ds);
        }
    }
    __shared__ float part[top][tile];
#pragma unroll
    for (int r = 0; r < tile; r++) {
        const float v = slot < 0 ? 0.f : weighted_down_group<layout>(
            w, base + r * groups, activation, s_grid, q_reg, d_act);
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
