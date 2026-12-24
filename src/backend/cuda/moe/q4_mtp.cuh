// Single-token GGUF Q4_K MoE in the Qwen4 draft block.
// The activation blocks use the same Q8_1 scales and sums as the native GGML dot.
namespace {
__global__ void draft_q4_gate_up(const block_q4_K *gate, const block_q4_K *up, const block_q8_1 *x,
                                 const int *ids, block_q8_1 *result) {
    constexpr int inner = 512, blocks = 2048 / QK_K;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int expert = ids[blockIdx.y], first = int(blockIdx.x) * 32;
    __shared__ float intermediate[32];
    for (int r = warp; r < 32; r += 8) {
        const int offset = (expert * inner + first + r) * blocks;
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int b = lane / 16; b < blocks; b += 2) {
            g += vec_dot_q4_K_q8_1(gate, x + b * 8, offset + b, 2 * (lane % 16));
            u += vec_dot_q4_K_q8_1(up, x + b * 8, offset + b, 2 * (lane % 16));
        }
        g = warp_reduce_sum<32>(g);
        u = warp_reduce_sum<32>(u);
        if (!lane) intermediate[r] = (g / (1.f + expf(-g))) * u;
    }
    __syncthreads();
    if (!warp) {
        const float v = intermediate[lane];
        const float scale = warp_reduce_max<32>(fabsf(v)) / 127.f;
        const float sum = warp_reduce_sum<32>(v);
        auto &out = result[blockIdx.y * (inner / 32) + blockIdx.x];
        out.qs[lane] = scale ? int8_t(roundf(v / scale)) : 0;
        if (!lane) out.ds = make_half2(scale, sum);
    }
}
__global__ void draft_q4_down(const block_q4_K *down, const block_q8_1 *mid, const int *ids,
                              const float *weights, const float *shared, float *out) {
    constexpr int width = 2048, blocks = 512 / QK_K;
    const int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    float sum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int b = lane / 16;
        const int offset = (ids[e] * width + row) * blocks;
        const float dot = vec_dot_q4_K_q8_1(down, mid + e * 16 + b * 8, offset + b, 2 * (lane % 16));
        const float v = warp_reduce_sum<32>(dot);
        sum = __fadd_rn(sum, __fmul_rn(v, weights[e]));
    }
    if (!lane) out[row] = __fadd_rn(sum, shared[row]);
}
}
cudaError_t run_draft_q4_gate(const void *gate, const void *up, const void *x, const int *ids,
                              void *out, cudaStream_t stream) {
    draft_q4_gate_up<<<dim3(16, 8), 256, 0, stream>>>(static_cast<const block_q4_K *>(gate),
        static_cast<const block_q4_K *>(up), static_cast<const block_q8_1 *>(x), ids, static_cast<block_q8_1 *>(out));
    return cudaPeekAtLastError();
}
cudaError_t run_draft_q4_down(const void *down, const void *mid, const int *ids, const float *weights,
                              const float *shared, float *out, cudaStream_t stream) {
    draft_q4_down<<<256, 256, 0, stream>>>(static_cast<const block_q4_K *>(down), static_cast<const block_q8_1 *>(mid),
                                          ids, weights, shared, out);
    return cudaPeekAtLastError();
}

// Single-token NVFP4 planar MoE in the Qwen4 draft block (supports 256/512 experts, top<=16, DraftExpertCache).
#include "../pdl.cuh"
#include "nvfp4_common.cuh"

namespace {
using qwenedge::native::pdl_wait;
using qwenedge::native::pdl_launch_dependents;
__global__ void __launch_bounds__(256, 4) draft_nvfp4_gate_up_kernel(
        const char *__restrict__ gate_gpu, const char *__restrict__ up_gpu,
        const float *__restrict__ gate_sc2, const float *__restrict__ up_sc2,
        int K, int N, size_t expert_bytes,
        const float *__restrict__ x,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        int top, __half *__restrict__ mid_h) {
    pdl_wait();
    const int tid = int(threadIdx.x);
    const int k_begin = int(blockIdx.y) * 2;
    const int k_end = min(top, k_begin + 2);
    if (k_begin >= k_end) { pdl_launch_dependents(); return; }

    extern __shared__ __half2 s_x[]; // K/2 __half2s
    const float4 *x_src4 = reinterpret_cast<const float4 *>(x);
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = x_src4[i];
        s_x[2 * i + 0] = __floats2half2_rn(v.x, v.y);
        s_x[2 * i + 1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();

    const int sub_warp = tid >> 4; // 0..15
    const int lane16   = tid & 15; // 0..15
    const int row = int(blockIdx.x) * 16 + sub_warp;
    if (row >= N) { pdl_launch_dependents(); return; }

    const int K2  = K >> 1;
    const int K32 = K >> 5;
    const size_t row_nib = size_t(row) * K2;
    const size_t row_sc  = size_t(N) * K2 + size_t(row) * (K >> 4);

    for (int k = k_begin; k < k_end; ++k) {
        const int raw_exp = raw_ids[k];
        const int slot = active_slots ? active_slots[k] : raw_exp;
        const uint8_t *g_base = reinterpret_cast<const uint8_t *>(gate_gpu + size_t(slot) * expert_bytes);
        const uint8_t *u_base = reinterpret_cast<const uint8_t *>(up_gpu   + size_t(slot) * expert_bytes);
        const uint4    *g_nib = reinterpret_cast<const uint4 *>(g_base + row_nib);
        const uint16_t *g_sc  = reinterpret_cast<const uint16_t *>(g_base + row_sc);
        const uint4    *u_nib = reinterpret_cast<const uint4 *>(u_base + row_nib);
        const uint16_t *u_sc  = reinterpret_cast<const uint16_t *>(u_base + row_sc);

        float sum_g = 0.0f, sum_u = 0.0f;
        uint4    gn = __ldg(g_nib + lane16);
        uint16_t gs = __ldg(g_sc  + lane16);
        uint4    un = __ldg(u_nib + lane16);
        uint16_t us = __ldg(u_sc  + lane16);
        for (int p = lane16; p < K32; p += 16) {
            const int pn = p + 16;
            uint4 gn_n{}, un_n{};
            uint16_t gs_n = 0, us_n = 0;
            if (pn < K32) {
                gn_n = __ldg(g_nib + pn);
                gs_n = __ldg(g_sc  + pn);
                un_n = __ldg(u_nib + pn);
                us_n = __ldg(u_sc  + pn);
            }
            const __half2 *x16 = s_x + (p << 4);
            sum_g += qwenedge::native::nvfp4_dot_pair32_f16(gn, gs, x16);
            sum_u += qwenedge::native::nvfp4_dot_pair32_f16(un, us, x16);
            gn = gn_n; gs = gs_n; un = un_n; us = us_n;
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum_g += __shfl_down_sync(0xFFFFFFFFu, sum_g, off, 16);
            sum_u += __shfl_down_sync(0xFFFFFFFFu, sum_u, off, 16);
        }
        if (lane16 == 0) {
            const float gv = sum_g * gate_sc2[raw_exp];
            const float uv = sum_u * up_sc2[raw_exp];
            const float silu = gv / (1.0f + __expf(-gv));
            mid_h[size_t(k) * N + row] = __float2half_rn(silu * uv);
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4) draft_nvfp4_down_kernel(
        const char *__restrict__ down_gpu, const float *__restrict__ down_sc2,
        int K, int N, size_t expert_bytes,
        const __half *__restrict__ mid_h,
        const int *__restrict__ raw_ids, const int *__restrict__ active_slots,
        const float *__restrict__ route_weights, int top,
        const float *__restrict__ shared_add,
        float *__restrict__ output) {
    pdl_wait();
    extern __shared__ __half2 s_mid[]; // top * (K/2) __half2s
    __shared__ int   s_slot[16];
    __shared__ float s_w[16];

    const int tid = int(threadIdx.x);
    if (tid < top) {
        const int raw_exp = raw_ids[tid];
        s_slot[tid] = active_slots ? active_slots[tid] : raw_exp;
        s_w[tid] = down_sc2[raw_exp] * route_weights[tid];
    }
    const int total_u4 = (top * K) >> 3;
    const uint4 *src4 = reinterpret_cast<const uint4 *>(mid_h);
    uint4 *dst4 = reinterpret_cast<uint4 *>(s_mid);
    for (int i = tid; i < total_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();

    const int sub_warp = tid >> 4; // 0..7
    const int lane16   = tid & 15; // 0..15
    const int row0 = int(blockIdx.x) * 16 + sub_warp;
    const int row1 = row0 + 8;
    if (row0 >= N) { pdl_launch_dependents(); return; }

    const int K2  = K >> 1;
    const int K32 = K >> 5;
    const size_t r0_nib = size_t(row0) * K2;
    const size_t r0_sc  = size_t(N) * K2 + size_t(row0) * (K >> 4);
    const size_t r1_nib = size_t(row1) * K2;
    const size_t r1_sc  = size_t(N) * K2 + size_t(row1) * (K >> 4);

    float tot0 = 0.0f, tot1 = 0.0f;
    if (K32 == 20 && row1 < N) {
        const bool has_hi = (lane16 < 4);
        for (int k = 0; k < top; ++k) {
            const uint8_t *base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(s_slot[k]) * expert_bytes);
            const uint4    *p0n = reinterpret_cast<const uint4 *>(base + r0_nib);
            const uint16_t *p0s = reinterpret_cast<const uint16_t *>(base + r0_sc);
            const uint4    *p1n = reinterpret_cast<const uint4 *>(base + r1_nib);
            const uint16_t *p1s = reinterpret_cast<const uint16_t *>(base + r1_sc);
            const uint4    n0 = __ldg(p0n + lane16);
            const uint16_t s0 = __ldg(p0s + lane16);
            const uint4    n1 = __ldg(p1n + lane16);
            const uint16_t s1 = __ldg(p1s + lane16);
            uint4 n0h{}, n1h{};
            uint16_t s0h = 0, s1h = 0;
            if (has_hi) {
                n0h = __ldg(p0n + lane16 + 16);
                s0h = __ldg(p0s + lane16 + 16);
                n1h = __ldg(p1n + lane16 + 16);
                s1h = __ldg(p1s + lane16 + 16);
            }
            const __half2 *mk = s_mid + size_t(k) * 320;
            const __half2 *m0 = mk + (lane16 << 4);
            float a0 = qwenedge::native::nvfp4_dot_pair32_f16(n0, s0, m0);
            float a1 = qwenedge::native::nvfp4_dot_pair32_f16(n1, s1, m0);
            if (has_hi) {
                const __half2 *m1 = mk + ((lane16 + 16) << 4);
                a0 += qwenedge::native::nvfp4_dot_pair32_f16(n0h, s0h, m1);
                a1 += qwenedge::native::nvfp4_dot_pair32_f16(n1h, s1h, m1);
            }
            const float wk = s_w[k];
            tot0 = fmaf(a0, wk, tot0);
            tot1 = fmaf(a1, wk, tot1);
        }
    } else if (K32 == 16 && row1 < N) {
        for (int k = 0; k < top; ++k) {
            const uint8_t *base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(s_slot[k]) * expert_bytes);
            const uint4    n0 = __ldg(reinterpret_cast<const uint4 *>(base + r0_nib) + lane16);
            const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t *>(base + r0_sc) + lane16);
            const uint4    n1 = __ldg(reinterpret_cast<const uint4 *>(base + r1_nib) + lane16);
            const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t *>(base + r1_sc) + lane16);
            const __half2 *m16 = s_mid + size_t(k) * 256 + (lane16 << 4);
            const float wk = s_w[k];
            tot0 = fmaf(qwenedge::native::nvfp4_dot_pair32_f16(n0, s0, m16), wk, tot0);
            tot1 = fmaf(qwenedge::native::nvfp4_dot_pair32_f16(n1, s1, m16), wk, tot1);
        }
    } else {
        for (int k = 0; k < top; ++k) {
            const uint8_t *base = reinterpret_cast<const uint8_t *>(down_gpu + size_t(s_slot[k]) * expert_bytes);
            const __half2 *mk = s_mid + size_t(k) * (K >> 1);
            const float wk = s_w[k];
            float a0 = 0.0f, a1 = 0.0f;
            for (int p = lane16; p < K32; p += 16) {
                const uint4    n0 = __ldg(reinterpret_cast<const uint4 *>(base + r0_nib) + p);
                const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t *>(base + r0_sc) + p);
                const __half2 *m16 = mk + (p << 4);
                a0 += qwenedge::native::nvfp4_dot_pair32_f16(n0, s0, m16);
                if (row1 < N) {
                    const uint4    n1 = __ldg(reinterpret_cast<const uint4 *>(base + r1_nib) + p);
                    const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t *>(base + r1_sc) + p);
                    a1 += qwenedge::native::nvfp4_dot_pair32_f16(n1, s1, m16);
                }
            }
            tot0 = fmaf(a0, wk, tot0);
            tot1 = fmaf(a1, wk, tot1);
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        tot0 += __shfl_down_sync(0xFFFFFFFFu, tot0, off, 16);
        tot1 += __shfl_down_sync(0xFFFFFFFFu, tot1, off, 16);
    }

    pdl_launch_dependents();
    if (lane16 == 0) {
        output[row0] = __fadd_rn(tot0, shared_add[row0]);
        if (row1 < N) output[row1] = __fadd_rn(tot1, shared_add[row1]);
    }
}
} // namespace

cudaError_t run_draft_nvfp4_gate(const void *gate, const void *up, const float *gate_sc2, const float *up_sc2,
                                 int K, int N, std::size_t expert_bytes, const float *x,
                                 const int *raw_ids, const int *slots, int top, void *mid_h, cudaStream_t stream) {
    const int k_chunks = (top + 1) / 2;
    const size_t smem = size_t(K) * sizeof(__half);
    qwenedge::native::launch_pdl(draft_nvfp4_gate_up_kernel, dim3((N + 15) / 16, k_chunks), dim3(256), smem, stream,
        static_cast<const char *>(gate), static_cast<const char *>(up), gate_sc2, up_sc2,
        K, N, expert_bytes, x, raw_ids, slots, top, static_cast<__half *>(mid_h));
    return cudaPeekAtLastError();
}

cudaError_t run_draft_nvfp4_down(const void *down, const float *down_sc2, int K, int N, std::size_t expert_bytes,
                                 const void *mid_h, const int *raw_ids, const int *slots, const float *weights,
                                 int top, const float *shared_add, float *out, cudaStream_t stream) {
    const size_t smem = size_t(top) * size_t(K) * sizeof(__half);
    qwenedge::native::launch_pdl(draft_nvfp4_down_kernel, dim3((N + 15) / 16, 1), dim3(128), smem, stream,
        static_cast<const char *>(down), down_sc2, K, N, expert_bytes,
        static_cast<const __half *>(mid_h), raw_ids, slots, weights, top, shared_add, out);
    return cudaPeekAtLastError();
}
