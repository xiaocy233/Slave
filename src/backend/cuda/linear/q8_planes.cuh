#pragma once

namespace slave::native {

// Each lane reads eight consecutive signed GGUF bytes. Separate the FP16
// scales at upload so every warp fetches an aligned 256-byte weight span.
template<int Tokens, int Splits, bool Stage = false>
__global__ void q8_plane_rows(const int2 *weights, const block_q8_1 *x, int blocks,
                             int rows, int tokens, float *out) {
    constexpr int warps = 8, rows_per_block = warps / Splits;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * rows_per_block + warp / Splits;
    const int split = warp % Splits, first = blockIdx.y * Tokens;
    const auto *scales = reinterpret_cast<const __half *>(weights + size_t(rows)*blocks*4);
    // Strip the Q8_1 header once for the output rows in this CTA. Four lanes
    // then read adjacent eight-byte operands using the same layout as the weights.
    extern __shared__ int2 activation_words[];
    float *activation_scales = reinterpret_cast<float *>(activation_words + size_t(Tokens)*blocks*4);
    if constexpr (Stage) {
        for (int i=threadIdx.x; i<Tokens*blocks*4; i+=blockDim.x) {
            const int column = i/(blocks*4), k = (i/4)%blocks, pair = 2*(i%4);
            const auto &a = x[min(first+column,tokens-1)*blocks+k];
            const int *q = reinterpret_cast<const int *>(a.qs);
            activation_words[i] = make_int2(q[pair],q[pair+1]);
            if (!(i%4)) activation_scales[i/4] = __low2float(a.ds);
        }
        __syncthreads();
    }
    float values[Tokens]{};
    for (int k = split*8 + lane/4; k < blocks; k += 8*Splits) {
        const size_t index = size_t(row)*blocks+k;
        const int2 w = weights[4*index+lane%4];
        const float d = __half2float(scales[index]);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            int2 v;
            float scale;
            if constexpr (Stage) {
                v = activation_words[4*(t*blocks+k)+lane%4];
                scale = activation_scales[t*blocks+k];
            } else {
                const auto &q = x[min(first+t,tokens-1)*blocks+k];
                const int *p = reinterpret_cast<const int *>(q.qs)+2*(lane%4);
                v = make_int2(p[0],p[1]);
                scale = __low2float(q.ds);
            }
            const int dot = __dp4a(w.x,v.x,__dp4a(w.y,v.y,0));
            values[t] = fmaf(float(dot),d*scale,values[t]);
        }
    }
    __shared__ float parts[Tokens][warps];
#pragma unroll
    for (int t=0;t<Tokens;++t) {
        const float v = warp_reduce_sum<32>(values[t]);
        if constexpr (Splits == 1) {
            if (!lane && first+t<tokens) out[size_t(first+t)*rows+row]=v;
        } else if (!lane) parts[t][warp]=v;
    }
    if constexpr (Splits > 1) {
        __syncthreads();
        if (threadIdx.x < rows_per_block*Tokens) {
            const int r = threadIdx.x % rows_per_block, t = threadIdx.x / rows_per_block;
            float sum = parts[t][r*Splits];
#pragma unroll
            for (int s=1;s<Splits;++s) sum += parts[t][r*Splits+s];
            if (first+t<tokens) out[size_t(first+t)*rows+blockIdx.x*rows_per_block+r] = sum;
        }
    }
}

} // namespace slave::native
