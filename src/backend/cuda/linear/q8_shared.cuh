#pragma once

namespace slave::native {
// Compute both shared-expert matrices from one set of Q8_1 activations.
// Keep the GGUF Q8_0 bytes and FP32 dot products in their original formats.
template<int Tokens, bool Pack>
__global__ void shared_q8_gate_up(const block_q8_0 *gate, const block_q8_0 *up,
                                  const block_q8_1 *x, void *output) {
    constexpr int blocks = 2048 / 32, hidden = 512, warps = 8;
    constexpr int tile_rows = Pack ? 32 : warps;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = blockIdx.x * tile_rows;
    __shared__ float intermediate[Pack ? Tokens : 1][Pack ? 32 : 1];
    const int pair = 2 * (lane % 4);
    for (int r = warp; r < tile_rows; r += warps) {
        const size_t base = size_t(first + r) * blocks;
        float g[Tokens]{}, u[Tokens]{};
        for (int k = lane / 4; k < blocks; k += 8) {
            const auto &wg = gate[base+k], &wu = up[base+k];
            const int vg[]{get_int_b2(wg.qs,pair),get_int_b2(wg.qs,pair+1)};
            const int vu[]{get_int_b2(wu.qs,pair),get_int_b2(wu.qs,pair+1)};
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const auto &a = x[t*blocks+k];
                const int vx[]{get_int_b4(a.qs,pair),get_int_b4(a.qs,pair+1)};
                const float d = __low2float(a.ds);
                g[t] += vec_dot_q8_0_q8_1_impl<float,2>(vg,vx,__half2float(wg.d),d);
                u[t] += vec_dot_q8_0_q8_1_impl<float,2>(vu,vx,__half2float(wu.d),d);
            }
        }
#pragma unroll
        for (int t=0; t<Tokens; ++t) {
            const float v = warp_reduce_sum<32>(g[t]), h = warp_reduce_sum<32>(u[t]);
            if (!lane) {
                const float mid = (v / (1.f + expf(-v))) * h;
                if constexpr (Pack) intermediate[t][r] = mid;
                else static_cast<float *>(output)[t*hidden+first+r] = mid;
            }
        }
    }
    if constexpr (Pack) {
        __syncthreads();
        if (warp < Tokens) {
            const float v = intermediate[warp][lane];
            const float d = warp_reduce_max<32>(fabsf(v))/127.f;
            const float sum = warp_reduce_sum<32>(v);
            auto &q = static_cast<block_q8_1 *>(output)[warp*(hidden/32)+blockIdx.x];
            q.qs[lane] = d ? int8_t(roundf(v/d)) : 0;
            if (!lane) q.ds = make_half2(d,sum);
        }
    }
}
} // namespace slave::native
