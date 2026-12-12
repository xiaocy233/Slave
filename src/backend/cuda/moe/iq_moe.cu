#include "iq_moe.h"
#include "backend/cuda/kernel_probe.cuh"
#include <algorithm>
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

#include "down_policy.cuh"
#include "iq_down_rows.cuh"
#include "iq_gate_rows.cuh"
#include "iq_gate_cache.cuh"
#include "iq_down_cache.cuh"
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
    constexpr int rows = IqExpertKernel::hidden;
    if (tokens == 1)
        down_weighted<layout><<<rows / 4, dim3(IqExpertKernel::inner / 32, IqExpertKernel::top, 4), 0, stream>>>(m.down, q, ids, weights, rows, out);
    else
        down_weighted_rows<layout, 8><<<dim3(rows / 8, tokens), 128, 0, stream>>>(m.down, q, ids, weights, rows, out, active);
}

cudaError_t run_iq_experts(const IqExpertWeights &m, const float *x, const int *ids, const float *weights,
                           int tokens, float *out, void *scratch, std::size_t capacity, cudaStream_t stream,
                           const int *active, const void *prequantized, bool cached, IqExpertFill fill) {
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
    else if (cached && tokens <= 4 && !active && fill.fused_output)
        cached_gate_q8<block_iq2_s, 4><<<dim3(inner / 32, jobs), 128, 0, stream>>>(m.gate, m.up, qx, ids, jobs, qh, fill);
    else {
        if (cached && tokens <= 4 && !active)
            cached_gate_up<block_iq2_s><<<dim3(inner / 8, jobs), 256, 0, stream>>>(m.gate, m.up, qx, ids, jobs, mid, fill);
        else
            single_raw_iq2_gate_up<<<dim3(inner / 4, jobs), dim3(32, 4), 0, stream>>>(m.up, m.gate, qx, ids, mid, active);
        quantize<<<jobs * inner / 256, 256, 0, stream>>>(mid, qh, jobs * inner, fill.groups ? ids : nullptr);
    }
    if (m.iq4_down)
        launch_down<2>(m, qh, ids, weights, tokens, out, stream, active);
    else
        launch_down<1>(m, qh, ids, weights, tokens, out, stream, active);
    return cudaGetLastError();
}

cudaError_t run_cached_gate(IqGateFormat format, const void *gate, const void *up, const void *input_q8,
                            const int *slots, int tokens, float *mid, cudaStream_t stream, void *packed_mid,
                            IqExpertFill fill) {
    const int jobs = tokens * IqExpertKernel::top;
    const auto *qx = static_cast<const block_q8_1 *>(input_q8);
    auto *qh = static_cast<block_q8_1 *>(packed_mid);
    auto launch = [&]<class Block>() {
        if (qh && tokens > 4 && tokens <= 8) {
            if constexpr (std::is_same_v<Block, block_iq3_xxs> || std::is_same_v<Block, block_iq3_s>)
                cached_gate_q8<Block, 8, true, 8><<<dim3(IqExpertKernel::inner / 32, jobs), 256, 0, stream>>>(gate, up, qx, slots, jobs, qh, fill);
            else if constexpr (std::is_same_v<Block, block_iq4_xs>)
                cached_gate_q8<Block, 8, false, 8><<<dim3(IqExpertKernel::inner / 32, jobs), 256, 0, stream>>>(gate, up, qx, slots, jobs, qh, fill);
            else
                cached_gate_q8<Block, 4, false, 8><<<dim3(IqExpertKernel::inner / 32, jobs), 128, 0, stream>>>(gate, up, qx, slots, jobs, qh, fill);
            return;
        }
        if (qh) {
            if constexpr (std::is_same_v<Block, block_iq3_xxs> || std::is_same_v<Block, block_iq3_s>)
                cached_gate_q8<Block, 8, true><<<dim3(IqExpertKernel::inner / 32, jobs), 256, 0, stream>>>(gate, up, qx, slots, jobs, qh, fill);
            else if constexpr (std::is_same_v<Block, block_iq4_xs>)
                cached_gate_q8<Block, 8, false><<<dim3(IqExpertKernel::inner / 32, jobs), 256, 0, stream>>>(gate, up, qx, slots, jobs, qh, fill);
            else
                cached_gate_q8<Block, 4, false><<<dim3(IqExpertKernel::inner / 32, jobs), 128, 0, stream>>>(gate, up, qx, slots, jobs, qh, fill);
        } else {
            cached_gate_up<Block><<<dim3(IqExpertKernel::inner / 8, jobs), 256, 0, stream>>>(gate, up, qx, slots, jobs, mid, fill);
        }
    };
    switch (format) {
    case IqGateFormat::iq2_s: launch.template operator()<block_iq2_s>(); break;
    case IqGateFormat::iq3_s: launch.template operator()<block_iq3_s>(); break;
    case IqGateFormat::iq3_xxs: launch.template operator()<block_iq3_xxs>(); break;
    case IqGateFormat::iq4_xs: launch.template operator()<block_iq4_xs>(); break;
    }
    return cudaGetLastError();
}

namespace {
__global__ void initialize_gate_inputs(block_q8_1 *q, int *slots, int rows, bool shared, int resident) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * 64) {
        int sum = 0;
        for (int j = 0; j < 32; ++j) { int v = (i * 13 + j * 7) % 17 - 8; q[i].qs[j] = v; sum += v; }
        q[i].ds = make_half2(.01f, sum * .01f);
    }
    if (i < rows * 8) slots[i] = (shared ? i % 8 : i) % resident;
}
slave::native::KernelChoice calibrate_gate(IqGateFormat format, int rows, bool async_stage,
                                          const void *gate, const void *up, int resident) {
    using namespace slave::native;
    try {
        KernelProbe probe;
        const int qblocks = rows * 64, outblocks = rows * 8 * 16;
        const size_t bytes = size_t(qblocks + outblocks) * sizeof(block_q8_1) + rows * 8 * sizeof(int);
        if (!probe.initialize(bytes)) return {};
        auto *q = probe.allocate<block_q8_1>(qblocks), *out = probe.allocate<block_q8_1>(outblocks);
        auto *slots = probe.allocate<int>(rows * 8);
        probe_check(cudaStreamSynchronize(probe.stream));
        auto launch = [&](int tile) {
            for (int first = 0; first < rows; first += tile)
                probe_check(run_cached_gate(format, gate, up, q + first * 64, slots + first * 8,
                    std::min(tile, rows - first), nullptr, probe.stream, out + first * 8 * 16,
                    {nullptr, async_stage, false}));
        };
        auto reference = probe.capture([&] { launch(4); });
        auto candidate = probe.capture([&] { launch(8); });
        KernelChoice result;
        bool repeatable = false, no_regression = true;
        for (bool shared : {true, false}) {
            initialize_gate_inputs<<<(qblocks + 255) / 256, 256, 0, probe.stream>>>(q, slots, rows, shared, resident);
            probe_check(cudaStreamSynchronize(probe.stream));
            auto sample = probe.compare(reference, candidate);
            if (!sample.measured) return {};
            result.reference_us += sample.reference_us / 2;
            result.candidate_us += sample.candidate_us / 2;
            result.uncertainty_us += sample.uncertainty_us / 2;
            repeatable |= sample.accelerated;
            no_regression &= sample.candidate_us - sample.reference_us <= sample.uncertainty_us;
        }
        result.measured = true;
        result.accelerated = repeatable && no_regression &&
            result.reference_us - result.candidate_us > result.uncertainty_us;
        return result;
    } catch (const ProbeMemoryUnavailable &) { return {}; }
}
}
int choose_cached_gate_rows(IqGateFormat format, int rows, bool async_stage,
                            const void *gate, const void *up, int slots) {
    using namespace slave::native;
    if (rows < 5 || rows > 8 || slots < 1 || !gate || !up) return 4;
    slots = std::min(slots, rows * IqExpertKernel::top);
    int device = 0; probe_check(cudaGetDevice(&device));
    const KernelShape shape{device, KernelFamily::ExpertGate, rows, IqExpertKernel::inner,
                            int(format), slots * 2 + int(async_stage)};
    const auto choice = select_cuda_kernel(shape, [&] {
        return calibrate_gate(format, rows, async_stage, gate, up, slots);
    });
    return choice.accelerated ? 8 : 4;
}

cudaError_t run_cached_down(bool iq4, const void *down, const void *input_q8, const int *slots,
                            const float *weights, int tokens, float *out, cudaStream_t stream) {
    IqExpertWeights w{nullptr, nullptr, down, iq4};
    auto *q = static_cast<const block_q8_1 *>(input_q8);
    if (iq4) launch_down<2>(w, q, slots, weights, tokens, out, stream, nullptr);
    else launch_down<1>(w, q, slots, weights, tokens, out, stream, nullptr);
    return cudaGetLastError();
}

cudaError_t run_auto_down(bool iq4, const void *down, const void *input_q8, const int *slots,
                          const float *weights, int tokens, float *out, float *parts, cudaStream_t stream) {
    if (tokens < 5 || tokens > 8 || !parts)
        return run_cached_down(iq4, down, input_q8, slots, weights, tokens, out, stream);
    auto *q = static_cast<const block_q8_1 *>(input_q8);
    if (iq4) down_weighted_rows<2, 8><<<dim3(256, tokens), 128, 0, stream>>>(down, q, slots, weights, 2048, out, nullptr, tokens);
    else down_weighted_rows<1, 8><<<dim3(256, tokens), 128, 0, stream>>>(down, q, slots, weights, 2048, out, nullptr, tokens);
    const dim3 grid(64, tokens * 8);
    if (iq4) cached_down_parts<block_iq4_xs><<<grid, 512, 0, stream>>>(static_cast<const block_iq4_xs *>(down), q, slots, tokens * 8, parts);
    else cached_down_parts<block_iq3_s><<<grid, 512, 0, stream>>>(static_cast<const block_iq3_s *>(down), q, slots, tokens * 8, parts);
    finish_cached_down<<<dim3(16, tokens), 128, 0, stream>>>(parts, weights, out, tokens, slots);
    return cudaGetLastError();
}
