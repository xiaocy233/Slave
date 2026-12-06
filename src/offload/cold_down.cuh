#pragma once

namespace slave::native {

// Preserve the CPU Q8_K activation and the eight-lane reduction used by
// ggml's IQ3_S vector dot. A block fetches eight adjacent projection rows.
__global__ void cold_iq3_down(const block_iq3_s *bank, const char *packed, size_t stride,
                             const int *expert_ids, const float *weights, const int *resident,
                             const int *pending, const CpuSignal *signal, int width, int top,
                             float *parts) {
    const int job = blockIdx.y;
    if (!*pending || job / top >= signal->live_rows || resident[job] >= 0) return;
    const int expert = expert_ids[job];
    if (expert < 0) return;
    constexpr int tile = 8;
    __shared__ __align__(16) char tile_data[tile * 2 * sizeof(block_iq3_s)];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * tile;
    const auto *source = reinterpret_cast<const uint4 *>(bank + (size_t(expert)*width + row)*2);
    auto *target = reinterpret_cast<uint4 *>(tile_data);
    for (int i = threadIdx.x; i < sizeof(tile_data)/sizeof(uint4); i += blockDim.x)
        target[i] = source[i];
    __syncthreads();
    const auto *w = reinterpret_cast<const block_iq3_s *>(tile_data) + warp * 2;
    const auto *x = reinterpret_cast<const block_q8_K *>(packed + job * stride);
    float acc = 0.f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        int sum = 0;
#pragma unroll
        for (int g = lane / 8; g < 8; g += 4) {
            const int i = lane % 8;
            const int code = w[b].qs[g*8+i] | (((w[b].qh[g] >> i) & 1) << 8);
            const unsigned nibble = (w[b].signs[g*4+i/2] >> (4*(i%2))) & 15;
            const unsigned bits = (nibble * 0x204081u) & 0x01010101u;
            const int q = reinterpret_cast<const int *>(x[b].qs)[g*8+i];
            const int signed_q = __vadd4(q ^ (bits * 255u), bits);
            const int scale = 1 + 2*((w[b].scales[g/2] >> (4*(g%2))) & 15);
            sum += scale * __dp4a(int(iq3s_grid[code]), signed_q, 0);
        }
        sum += __shfl_down_sync(0xffffffffu, sum, 16);
        sum += __shfl_down_sync(0xffffffffu, sum, 8);
        acc = fmaf(__half2float(w[b].d) * x[b].d, float(sum), acc);
    }
    for (int distance = 4; distance; distance /= 2)
        acc += __shfl_down_sync(0xffffffffu, acc, distance);
    if (!lane) parts[size_t(job)*width + row + warp] = __fmul_rn(acc, weights[job]);
}

} // namespace slave::native
