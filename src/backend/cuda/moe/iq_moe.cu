#include <cstdlib>
#include "iq_moe.h"
#include <type_traits>
#include "ggml-cuda/vecdotq.cuh"
#include "ggml-cuda/unary.cuh"
#include "q4_mtp.cuh"
#include "draft_cache.cuh"

// The table expansion is a model-load operation, outside graph capture.
// Inspired by Strata's CUDA NibLoad. Layout and arithmetic are specific to ggml Q8_1.
namespace {

__global__ void quantize(const float *x, block_q8_1 *y, int n, const int *slots = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int lane = i % 32;
    float v = slots && slots[i / IqExpertKernel::inner] < 0 ? 0.f : x[i];
    float a = warp_reduce_max<32>(fabsf(v));
    float sum = warp_reduce_sum<32>(v);
    float d = a / 127.0f;
    y[i / 32].qs[lane] = a == 0 ? 0 : (int8_t)roundf(v / d);
    if (!lane)
        y[i / 32].ds = make_half2(d, sum);
}

template <int layout>
__device__ __forceinline__ float weight_dot(const void *w, int idx, const block_q8_1 &x) {
    const int sub = idx & 7;
    if constexpr (layout == 2)
        return vec_dot_iq4_xs_q8_1(w, &x - sub, idx / 8, 4 * sub);
    return vec_dot_iq3_s_q8_1(w, &x - sub, idx / 8, 2 * sub);
}

// Each half warp evaluates one expert for a single output element. The final
// ordered multiply/add matches the ggml chain across all eight experts.
template <int layout>
__global__ void down_weighted(const void *w, const block_q8_1 *x, const int *ids, const float *weights,
                              int rows, float *out) {
    constexpr int tile = 4, top = IqExpertKernel::top, groups = IqExpertKernel::inner / 32;
    __shared__ float partial[tile][top];
    int lane = threadIdx.x, expert = threadIdx.y, local_row = threadIdx.z;
    int row = blockIdx.x * tile + local_row, t = blockIdx.y;
    int job = t * top + expert;
    float r = ids[job] < 0 ? 0.f : weight_dot<layout>(w, (ids[job] * rows + row) * groups + lane, x[job * groups + lane]);
    r = warp_reduce_sum<16>(r);
    if (!lane)
        partial[local_row][expert] = r;
    __syncthreads();
    if (expert == 0 && lane == 0) {
        float sum = __fmul_rn(partial[local_row][0], weights[t * top]);
#pragma unroll
        for (int e = 1; e < top; e++)
            sum = fmaf(partial[local_row][e], weights[t * top + e], sum);
        out[t * rows + row] = sum;
    }
}

#include "iq_down_rows.cuh"
#include "iq_gate_rows.cuh"
#include "iq_gate_cache.cuh"
#include "iq_gate_subwarp.cuh"
#include "iq_gate_pack.cuh"
} // namespace

cudaError_t prepare_iq_input(const float *input, void *quantized, int elements, cudaStream_t stream) {
    quantize<<<(elements + 255) / 256, 256, 0, stream>>>(
        input, static_cast<block_q8_1 *>(quantized), elements);
    return cudaGetLastError();
}

std::size_t iq_expert_scratch_bytes(int tokens) {
    constexpr int width = IqExpertKernel::hidden, inner = IqExpertKernel::inner, top = IqExpertKernel::top;
    const size_t activation_bytes = width / 32 * sizeof(block_q8_1);
    const size_t gated_bytes = tokens <= 2 ? 0 : inner * sizeof(float);
    return size_t(tokens) * (activation_bytes + top * (gated_bytes + inner / 32 * sizeof(block_q8_1)));
}

template <int layout>
static void launch_down(const IqExpertWeights &m, const block_q8_1 *q, const int *ids, const float *weights,
                        int tokens, float *out, cudaStream_t stream, const int *active) {
    constexpr int rows = IqExpertKernel::hidden, tile = 4;
    if (tokens == 1)
        down_weighted<layout><<<rows / tile, dim3(IqExpertKernel::inner / 32, IqExpertKernel::top, tile), 0, stream>>>(m.down, q, ids, weights, rows, out);
    else
        down_weighted_rows<layout, tile>
            <<<dim3(rows / tile, tokens), 128, 0, stream>>>(m.down, q, ids, weights, rows, out, active);
}

cudaError_t run_iq_experts(const IqExpertWeights &m, const float *x, const int *ids, const float *weights,
                           int tokens, float *out, void *scratch, std::size_t capacity, cudaStream_t stream,
                           const int *active, const void *prequantized, bool cached, IqExpertFill fill,
                           IqGateWait wait) {
    constexpr int width = IqExpertKernel::hidden, inner = IqExpertKernel::inner, top = IqExpertKernel::top;
    if (tokens < 1 || tokens > IqExpertKernel::max_rows || capacity < iq_expert_scratch_bytes(tokens) || !scratch || !out ||
        !weights || !ids || !x)
        return cudaErrorInvalidValue;
    const int jobs = tokens * top;
    auto *input_space = static_cast<block_q8_1 *>(scratch);
    const auto *qx = static_cast<const block_q8_1 *>(prequantized);
    if (!qx) {
        quantize<<<tokens * width / 256, 256, 0, stream>>>(x, input_space, tokens * width);
        qx = input_space;
    }
    auto *mid = reinterpret_cast<float *>(input_space + tokens * (width / 32));
    auto *qh = reinterpret_cast<block_q8_1 *>(mid + (tokens <= 2 ? 0 : jobs * inner));
    if (tokens == 1)
        single_iq2_gate_q8<32>
            <<<dim3(inner / 32, jobs), dim3(32, 32), 0, stream>>>(m.up, m.gate, qx, ids, qh, active);
    else if (tokens == 2)
        single_iq2_gate_q8<16>
            <<<dim3(inner / 32, jobs), dim3(32, 16), 0, stream>>>(m.up, m.gate, qx, ids, qh, active);
    else if (wait.ready) {
        // The cache planner marks the newly assigned slots. Run the other experts
        // while the transfer stream is still loading those weights.
        auto launch = [&]<int Rows>(bool copied) {
            cached_gate_partition<Rows><<<dim3(inner/Rows,jobs),32*Rows,0,stream>>>(
                m.gate,m.up,qx,ids,jobs,mid,fill,wait.fill_from,copied);
        };
        if (fill.tile_rows == 4) launch.template operator()<4>(false);
        else launch.template operator()<8>(false);
        const auto rc = cudaStreamWaitEvent(stream,wait.ready,0);
        if (rc != cudaSuccess) return rc;
        if (fill.tile_rows == 4) launch.template operator()<4>(true);
        else launch.template operator()<8>(true);
        quantize<<<jobs*inner/256,256,0,stream>>>(mid,qh,jobs*inner,ids);
    }
    else if (cached && tokens <= 4 && !active && fill.fused_output) {
        static const bool stage_input = std::getenv("SLAVE_STAGE_EXPERT_INPUT") != nullptr;
        if (stage_input)
            cached_gate_q8<true><<<dim3(inner/32,jobs),128,0,stream>>>(m.gate,m.up,qx,ids,jobs,qh,fill);
        else
            cached_gate_q8<false><<<dim3(inner/32,jobs),128,0,stream>>>(m.gate,m.up,qx,ids,jobs,qh,fill);
    }
    else {
        if (cached && tokens <= 4 && !active && fill.groups && fill.persistent_blocks)
            persistent_iq2_gate<<<fill.persistent_blocks, 256, 0, stream>>>(m.gate, m.up, qx, ids, jobs, mid, fill);
        else if (cached && tokens <= 4 && !active && fill.tile_rows == 2)
            cached_gate_up<block_iq2_s,2><<<dim3(inner / 2, jobs), 64, 0, stream>>>(m.gate, m.up, qx, ids, jobs, mid, fill);
        else if (cached && tokens <= 4 && !active && fill.tile_rows == 4)
            cached_gate_up<block_iq2_s,4><<<dim3(inner / 4, jobs), 128, 0, stream>>>(m.gate, m.up, qx, ids, jobs, mid, fill);
        else if (cached && tokens <= 4 && !active)
            cached_gate_up<block_iq2_s><<<dim3(inner / 8, jobs), 256, 0, stream>>>(m.gate, m.up, qx, ids, jobs, mid, fill);
        else
            single_raw_iq2_gate_up<<<dim3(inner / 4, jobs), dim3(32, 4), 0, stream>>>(m.up, m.gate, qx, ids, mid,
                                                                                       active);
        quantize<<<jobs * inner / 256, 256, 0, stream>>>(mid, qh, jobs * inner, fill.groups ? ids : nullptr);
    }
    if (fill.down_ready) {
        const auto status = cudaStreamWaitEvent(stream, fill.down_ready, 0);
        if (status != cudaSuccess) return status;
    }
    if (fill.down_partial && fill.groups && tokens >= 3 && tokens <= 4) {
        const dim3 grid(width/16, jobs);
        if (m.iq4_down)
            cached_down<<<grid, 256, 0, stream>>>(static_cast<const block_iq4_xs *>(m.down), qh, fill);
        else
            cached_down<<<grid, 256, 0, stream>>>(static_cast<const block_iq3_s *>(m.down), qh, fill);
        sum_cached_down<<<dim3(width/256,tokens), 256, 0, stream>>>(fill.down_partial, ids, weights, out);
    } else if (fill.host_slot_base && fill.down_source && tokens >= 3 && tokens <= 4) {
        auto launch = [&]<int Layout>() {
            down_weighted_rows<Layout,4,true><<<dim3(width/4,tokens),128,0,stream>>>(
                m.down,qh,ids,weights,width,out,active,fill.down_source,fill.host_slot_base);
        };
        if (m.iq4_down) launch.template operator()<2>();
        else launch.template operator()<1>();
    } else if (m.iq4_down)
        launch_down<2>(m, qh, ids, weights, tokens, out, stream, active);
    else
        launch_down<1>(m, qh, ids, weights, tokens, out, stream, active);
    return cudaGetLastError();
}


cudaError_t run_cached_gate(IqGateFormat format, const void *gate, const void *up, const void *input_q8,
                            const int *slots, int tokens, float *mid, cudaStream_t stream, void *packed_mid,
                            IqExpertFill fill) {
    const int jobs = tokens * IqExpertKernel::top;
    auto launch = [&]<class Block>() {
        if (packed_mid) {
            if constexpr (std::is_same_v<Block,block_iq3_xxs> || std::is_same_v<Block,block_iq3_s>) {
                if (const char *option=std::getenv("SLAVE_Q4_IQ_SUBWARP");
                    option && !fill.logical_by_slot && !fill.host_slot_base) {
                    const int warps=std::atoi(option);
                    auto run=[&]<int W>() {
                        subwarp_gate_q8<Block,W><<<dim3(16,jobs),32*W,0,stream>>>(
                            static_cast<const Block *>(gate),static_cast<const Block *>(up),
                            static_cast<const block_q8_1 *>(input_q8),slots,jobs,static_cast<block_q8_1 *>(packed_mid));
                    };
                    if(warps==4) {run.template operator()<4>();return;}
                    if(warps==8) {run.template operator()<8>();return;}
                    if(warps==16) {run.template operator()<16>();return;}
                }
                if (const char *option = std::getenv("SLAVE_Q4_IQ_GATE_ROWS")) {
                    const int rows = std::atoi(option);
                    const char *lut = std::getenv("SLAVE_Q4_IQ_GATE_TABLE");
                    const int lookup = lut ? std::atoi(lut) : 0;
                    auto tile = [&]<int R,int L>() {
                        cached_gate_q8<false,Block,R,L><<<dim3(IqExpertKernel::inner/32,jobs),32*R,0,stream>>>(
                            gate,up,static_cast<const block_q8_1 *>(input_q8),slots,jobs,
                            static_cast<block_q8_1 *>(packed_mid),fill);
                    };
                    auto run = [&]<int R>() {
                        if (lookup == 1) tile.template operator()<R,1>();
                        else if (lookup == 2) tile.template operator()<R,2>();
                        else tile.template operator()<R,0>();
                    };
                    if (rows == 8) run.template operator()<8>();
                    else run.template operator()<4>();
                    return;
                }
            }
            cached_gate_q8<false,Block><<<dim3(IqExpertKernel::inner / 32, jobs), 128, 0, stream>>>(
                gate, up, static_cast<const block_q8_1 *>(input_q8), slots, jobs, static_cast<block_q8_1 *>(packed_mid), fill);
        } else cached_gate_up<Block><<<dim3(IqExpertKernel::inner / 8, jobs), 256, 0, stream>>>(
            gate, up, static_cast<const block_q8_1 *>(input_q8), slots, jobs, mid, fill);
    };
    switch (format) {
    case IqGateFormat::iq2_s: launch.template operator()<block_iq2_s>(); break;
    case IqGateFormat::iq3_s: launch.template operator()<block_iq3_s>(); break;
    case IqGateFormat::iq3_xxs: launch.template operator()<block_iq3_xxs>(); break;
    case IqGateFormat::iq4_xs: launch.template operator()<block_iq4_xs>(); break;
    }
    return cudaGetLastError();
}
cudaError_t run_cached_down(bool iq4, const void *down, const void *input_q8, const int *slots,
                            const float *weights, int tokens, float *out, cudaStream_t stream, IqExpertFill fill) {
    IqExpertWeights w{nullptr, nullptr, down, iq4};
    auto *q = static_cast<const block_q8_1 *>(input_q8);
    if (fill.host_slot_base) {
        constexpr int width = IqExpertKernel::hidden;
        auto mapped = [&]<int Layout>() {
            down_weighted_rows<Layout,4,true><<<dim3(width/4,tokens),128,0,stream>>>(
                down,q,slots,weights,width,out,nullptr,fill.down_source,fill.host_slot_base);
        };
        if (iq4) mapped.template operator()<2>();
        else mapped.template operator()<1>();
    } else if (iq4) launch_down<2>(w, q, slots, weights, tokens, out, stream, nullptr);
    else launch_down<1>(w, q, slots, weights, tokens, out, stream, nullptr);
    return cudaGetLastError();
}
