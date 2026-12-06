// A CTA owns all 32 SwiGLU outputs that share one Q8_1 scale.
template <int Warps>
__global__ void single_iq2_gate_q8(const void *up, const void *gate, const block_q8_1 *__restrict__ x,
                                   const int *__restrict__ ids, block_q8_1 *__restrict__ mid,
                                   const int *active) {
    constexpr int rows = IqExpertKernel::inner, groups = IqExpertKernel::hidden / 32, serial = 32 / Warps;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int job = blockIdx.y, tile = blockIdx.x;
    block_q8_1 &out = mid[job * 16 + tile];
    if (ids[job] < 0 || (active && job / IqExpertKernel::top >= *active)) {
        if (!warp) {
            out.qs[lane] = 0;
            if (!lane)
                out.ds = make_half2(0.f, 0.f);
        }
        return;
    }
    const int first = (ids[job] * rows + tile * 32 + warp * serial) * groups + lane;
    const auto *wu = (const block_iq2_s *)up, *wg = (const block_iq2_s *)gate;
    const auto *act = x + (job / IqExpertKernel::top) * groups + lane;
    __shared__ float values[32];
#pragma unroll
    for (int r = 0; r < serial; r++) {
        float u = 0.f, g = 0.f;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int i = first + r * groups + j * 32;
            u += single_iq2_dot(wu, i, act[j * 32]);
            g += single_iq2_dot(wg, i, act[j * 32]);
        }
        float v = warp_reduce_sum<32>(u) * ggml_cuda_op_silu_single(warp_reduce_sum<32>(g));
        if (!lane)
            values[warp * serial + r] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float v = values[lane], a = warp_reduce_max<32>(fabsf(v)), sum = 0.f;
        sum = warp_reduce_sum<32>(v);
        float d = a / 127.f;
        out.qs[lane] = a == 0.f ? 0 : static_cast<int8_t>(roundf(v / d));
        if (!lane)
            out.ds = make_half2(d, sum);
    }
}
