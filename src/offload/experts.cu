#include "experts.hpp"
#include "expert_cache.cuh"
#include "dual_prefill.cuh"
#include "registered_weights.hpp"
#include "backend/cuda/moe/iq_moe.h"
#include "backend/cpu/packed_experts.hpp"
#include "backend/cuda/dispatch.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "ggml-cpu.h"
#include "vecdotq.cuh"
#include "cpu_signal.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <fstream>
#include <sys/syscall.h>
#endif
#include <condition_variable>
#include <cstring>
#include <map>

namespace qwenedge::native {
namespace {
class CudaOutOfMemory : public std::runtime_error {
  public:
    CudaOutOfMemory() : std::runtime_error("CUDA expert allocation ran out of memory") {}
};
void require_cuda(cudaError_t rc) {
    if (rc == cudaErrorMemoryAllocation) throw CudaOutOfMemory();
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string("Expert CUDA backend: ") + cudaGetErrorString(rc));
}
template <class T, bool Host = false> struct Storage {
    T *ptr = nullptr;
    T *alias = nullptr;
    bool owned = true;
    Storage() = default;
    Storage(const Storage &) = delete;
    void borrow(T *address) {
        ptr = address;
        owned = false;
    }
    void allocate(size_t n) {
        if (!n)
            return;
        if constexpr (Host) {
            require_cuda(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocMapped));
            require_cuda(cudaHostGetDevicePointer(&alias, ptr, 0));
        } else
            require_cuda(cudaMalloc(&ptr, n * sizeof(T)));
    }
    void replace(size_t n) {
        // All callers discard the old scratch at a synchronized phase boundary.
        // Retiring it first keeps a resize within the larger phase's budget.
        {
            Storage old;
            std::swap(ptr, old.ptr);
            std::swap(alias, old.alias);
            std::swap(owned, old.owned);
        }
        allocate(n);
    }
    ~Storage() {
        if (ptr && owned) {
            if constexpr (Host)
                cudaFreeHost(ptr);
            else
                cudaFree(ptr);
        }
    }
};
__global__ void export_routes(const float *x, const int *ids, const float *weights, float *host_x,
                              int *host_ids, float *host_weights, int elements, int count,
                              const int *slots, bool dynamic, int *resident_ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        host_x[i] = x[i];
    if (i < count) {
        const int e = ids[i];
        const int slot = slots ? slots[e] : -1;
        if (resident_ids) resident_ids[i] = slot;
        host_ids[i] = dynamic && slot >= 0 ? ~e : e;
        host_weights[i] = weights[i];
    }
}
__global__ void pack_rows(const float *x, block_q8_1 *packed, int width, const int *ids,
                          const int *slots) {
    const int row = blockIdx.y;
    if (ids && (slots ? slots[ids[row]] : ids[row]) < 0)
        return;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width)
        return; // width is a multiple of 256
    float value = x[size_t(row) * width + col];
    float m = fabsf(value), sum = value;
    for (int step = 16; step; step /= 2) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, step));
        sum += __shfl_xor_sync(0xffffffff, sum, step);
    }
    auto &b = packed[(size_t(row) * width + col) / 32];
    float scale = m / 127.f;
    b.qs[col % 32] = m == 0 ? 0 : int8_t(roundf(value / scale));
    if (col % 32 == 0)
        b.ds = make_half2(scale, sum);
}
template <int QI, int VDR, auto Dot, int K = 256>
__device__ float dot(const char *row, const block_q8_1 *x, int cols) {
    int lane = threadIdx.x % 32;
    float sum = 0;
    for (int b = lane / (QI / VDR); b < cols / K; b += 32 / (QI / VDR))
        sum += Dot(row, x + (K / 32) * b, b, VDR * (lane % (QI / VDR)));
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    return sum;
}
__device__ float row_dot(MatrixView m, int expert, int row, const block_q8_1 *x) {
    const char *w = m.bytes + expert * m.expert_bytes + row * m.row_bytes;
    switch (m.type) {
    case GGML_TYPE_IQ2_S:
        return dot<QI2_S, 2, vec_dot_iq2_s_q8_1>(w, x, m.cols);
    case GGML_TYPE_IQ3_XXS:
        return dot<QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q2_K:
        return dot<QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(w, x, m.cols);
    case GGML_TYPE_IQ3_S:
        return dot<QI3_S, 2, vec_dot_iq3_s_q8_1>(w, x, m.cols);
    case GGML_TYPE_IQ4_XS:
        return dot<QI4_XS, 4, vec_dot_iq4_xs_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q4_K:
        return dot<QI4_K, 2, vec_dot_q4_K_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q5_K:
        return dot<QI5_K, 2, vec_dot_q5_K_q8_1>(w, x, m.cols);
    case GGML_TYPE_Q5_1:
        return dot<QI5_1, 2, vec_dot_q5_1_q8_1, 32>(w, x, m.cols);
    case GGML_TYPE_Q8_0:
        return dot<QI8_0, 2, vec_dot_q8_0_q8_1, 32>(w, x, m.cols);
    case GGML_TYPE_Q6_K:
        return dot<QI6_K, 1, vec_dot_q6_K_q8_1>(w, x, m.cols);
    default:
        return 0;
    }
}
struct RowDotOp {
    __device__ __forceinline__ float operator()(MatrixView m, int expert, int row, const block_q8_1 *x) const {
        return row_dot(m, expert, row, x);
    }
};
__global__ void gpu_gate_up(MatrixView gate, MatrixView up, const block_q8_1 *input, const int *ids,
                            int top, const int *slots, float *mid) {
    const int job = blockIdx.y, expert = slots ? slots[ids[job]] : ids[job], row = blockIdx.x * 4 + threadIdx.x / 32;
    if (expert < 0 || row >= gate.rows)
        return;
    const auto *x = input + size_t(job / top) * gate.cols / 32;
    float g = row_dot(gate, expert, row, x), u = row_dot(up, expert, row, x);
    if (threadIdx.x % 32 == 0)
        mid[size_t(job) * gate.rows + row] = g / (1.f + expf(-g)) * u;
}
__global__ void gpu_down(MatrixView m, const block_q8_1 *input, const int *ids, const float *weights,
                         const int *slots, float *result) {
    const int job = blockIdx.y, expert = slots[ids[job]], row = blockIdx.x * 4 + threadIdx.x / 32;
    if (expert < 0 || row >= m.rows)
        return;
    float v = row_dot(m, expert, row, input + size_t(job) * m.cols / 32);
    if (threadIdx.x % 32 == 0)
        result[size_t(job) * m.rows + row] = weights[job] * v;
}
__global__ void reduce_resident(const float *part, const int *ids, const int *slots, int top, int width,
                                float *y) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (col >= width)
        return;
    float sum = 0;
    for (int j = token * top; j < (token + 1) * top; ++j)
        if (slots[ids[j]] >= 0)
            sum += part[size_t(j) * width + col];
    y[size_t(token) * width + col] = sum;
}
__global__ void down_q4_k_eight(MatrixView m, const block_q8_1 *input, const int *resident_slots,
                                const float *weights, float *output) {
    constexpr int tile = 8;
    const int lane = threadIdx.x % 32, e = threadIdx.x / 32;
    const int token = blockIdx.y, job = token * 8 + e, slot = resident_slots[job];
    const int first = blockIdx.x * tile;
    const int b = lane / 16, iqs = 2 * (lane % 16);
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q8_sub = (iqs / 2) % 4;
    const int q4_off = 16 * bq8_offset + 4 * q8_sub;
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    int u[2 * QR4_K]{};
    float d8[QR4_K]{}, w_job = 0.f;
    if (slot >= 0) {
        w_job = weights[job];
        const auto *x = input + size_t(job) * (m.cols / 32) + b * 8 + bq8_offset;
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            d8[i] = __low2float(x[i].ds);
            const int *q8 = reinterpret_cast<const int *>(x[i].qs) + q8_sub;
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
    }
    __shared__ float partial[8][tile];
#pragma unroll
    for (int r = 0; r < tile; ++r) {
        float sum = 0.f;
        if (slot >= 0) {
            const auto *bq4 = reinterpret_cast<const block_q4_K *>(
                m.bytes + size_t(slot) * m.expert_bytes + size_t(first + r) * m.row_bytes) + b;
            const int *q4 = reinterpret_cast<const int *>(bq4->qs + q4_off);
            int v[2] = {q4[0], q4[4]};
            const uint16_t *scales = reinterpret_cast<const uint16_t *>(bq4->scales);
            const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
            uint16_t aux[2];
            aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
            aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
            const uint8_t *sc = reinterpret_cast<const uint8_t *>(aux);
            sum = vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, sc + 2, bq4->dm, d8);
        }
#pragma unroll
        for (int d = 16; d; d /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (!lane) partial[e][r] = __fmul_rn(w_job, sum);
    }
    __syncthreads();
    if (threadIdx.x < tile) {
        const int r = threadIdx.x;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = __fadd_rn(sum, partial[k][r]);
        output[size_t(token) * m.rows + first + r] = sum;
    }
}
template<int QI, int VDR, auto Dot>
__global__ void down_eight(MatrixView m, const block_q8_1 *input, const int *resident_slots,
                           const float *weights, float *output) {
    constexpr int tile = 4;
    const int lane = threadIdx.x % 32, e = threadIdx.x / 32;
    const int token = blockIdx.y, job = token * 8 + e, slot = resident_slots[job];
    const int first = blockIdx.x * tile;
    __shared__ float partial[8][tile];
    for (int r = 0; r < tile; ++r) {
        float weighted = 0.f;
        if (slot >= 0) {
            const char *row = m.bytes + size_t(slot) * m.expert_bytes + (first + r) * m.row_bytes;
            const auto *x = input + size_t(job) * m.cols / 32;
            weighted = __fmul_rn(weights[job], dot<QI, VDR, Dot>(row, x, m.cols));
        }
        if (!lane) partial[e][r] = weighted;
    }
    __syncthreads();
    if (threadIdx.x < tile) {
        const int r = threadIdx.x;
        float sum = 0.f;
        for (int j = 0; j < 8; ++j) sum = __fadd_rn(sum, partial[j][r]);
        output[size_t(token) * m.rows + first + r] = sum;
    }
}
__global__ void map_resident_ids(const int *ids, const int *map, int *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = map[ids[i]];
}
__global__ void add_dual_shared_gated(const float *routed, const float *shared, const float *gate,
                                      int gate_stride, float *dst, int width, int rows) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width) return;
    const size_t idx = size_t(row) * width + col;
    float sv = shared[idx];
    if (gate) sv = __fmul_rn(sv, 1.f / (1.f + expf(-gate[row * gate_stride])));
    dst[idx] = routed[idx] + sv;
}

// Multi-token fused Q4_K Gate+Up+SwiGLU+Q8_1 kernel.
// Groups all active jobs (up to 64) sharing the same resident expert slot,
// reads Q4_K gate+up weights once per expert, and writes block_q8_1 directly.
__device__ __forceinline__ bool slot_is_pending(int slot, const ExpertTransfer *pending, int n_pend) {
    for (int i = 0; i < n_pend; ++i) {
        if (pending[i].slot == slot) return true;
    }
    return false;
}

__global__ void cached_q4k_gate_q8(MatrixView gate, MatrixView up,
                                   const block_q8_1 *__restrict__ inputs,
                                   const int *__restrict__ resident_slots,
                                   int count, int top,
                                   block_q8_1 *__restrict__ out_q8,
                                   const ExpertTransfer *pending = nullptr,
                                   const int *pending_count = nullptr,
                                   int phase = 0) {
    const int n_pend = (phase != 0 && pending_count) ? *pending_count : 0;
    if (phase == 2 && n_pend == 0) return;

    constexpr int kMaxVoters = 8;
    const int job = blockIdx.y;
    const int group = blockIdx.x; // 32 output rows per CTA
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7

    const int slot = resident_slots[job];
    if (slot < 0) return;
    if (phase != 0) {
        const bool is_pend = n_pend > 0 && slot_is_pending(slot, pending, n_pend);
        if ((phase == 1 && is_pend) || (phase == 2 && !is_pend)) return;
    }

    __shared__ uint64_t s_voters;
    if (tid < 32) {
        const unsigned lo = __ballot_sync(0xffffffffu, tid < count && resident_slots[tid] == slot);
        const unsigned hi = __ballot_sync(0xffffffffu, tid + 32 < count && resident_slots[tid + 32] == slot);
        if (tid == 0) s_voters = uint64_t(lo) | (uint64_t(hi) << 32);
    }
    __syncthreads();
    const uint64_t voters = s_voters;
    if (job != __ffsll(voters) - 1) return;

    int voter_jobs[kMaxVoters];
    int voter_toks[kMaxVoters];
    int n_voters = 0;
    for (uint64_t m = voters; m && n_voters < kMaxVoters; m &= m - 1) {
        const int j = __ffsll(m) - 1;
        voter_jobs[n_voters] = j;
        voter_toks[n_voters] = j / top;
        ++n_voters;
    }

    const int blocks_x = gate.cols / 256;
    const int q8_stride = gate.cols / 32;
    const int q8_out_stride = gate.rows / 32;
    const int b_init = lane >> 4; // 0 or 1
    const int iqs = 2 * (lane & 15);
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int q8_sub = (iqs / 2) & 3;
    const int q4_off = 16 * bq8_offset + 4 * q8_sub;
    const int jj = bq8_offset >> 1;
    const int jm = jj & 1;
    const uint32_t hi_mask = uint32_t(-int32_t(jj >= 2));

    const char *g_exp = gate.bytes + size_t(slot) * gate.expert_bytes;
    const char *u_exp = up.bytes + size_t(slot) * up.expert_bytes;

    extern __shared__ block_q8_1 s_x_dyn[];
    const bool use_smem_x = (q8_stride <= 80);
    if (use_smem_x) {
        constexpr int blk_words = sizeof(block_q8_1) / sizeof(int);
        const int row_words = q8_stride * blk_words;
        for (int k = 0; k < n_voters; ++k) {
            const int *src_w = reinterpret_cast<const int *>(inputs + size_t(voter_toks[k]) * q8_stride);
            int *dst_w = reinterpret_cast<int *>(s_x_dyn + k * q8_stride);
            for (int w = tid; w < row_words; w += 256) dst_w[w] = src_w[w];
        }
        __syncthreads();
    }

    __shared__ float s_mid[kMaxVoters][32];

    for (int iter = 0; iter < 4; ++iter) {
        const int out_row = group * 32 + iter * 8 + warp;
        const auto *g_row = reinterpret_cast<const block_q4_K *>(g_exp + size_t(out_row) * gate.row_bytes);
        const auto *u_row = reinterpret_cast<const block_q4_K *>(u_exp + size_t(out_row) * up.row_bytes);

        float sg[kMaxVoters];
        float su[kMaxVoters];
#pragma unroll
        for (int k = 0; k < kMaxVoters; ++k) { sg[k] = 0.f; su[k] = 0.f; }

        for (int b = b_init; b < blocks_x; b += 2) {
            const block_q4_K *bg = g_row + b;
            const int *qg = reinterpret_cast<const int *>(bg->qs + q4_off);
            const int vg[2] = {qg[0], qg[4]};
            const uint16_t *scg_p = reinterpret_cast<const uint16_t *>(bg->scales);
            const uint32_t gs0 = scg_p[jm + 0], gs2 = scg_p[jm + 2], gs4 = scg_p[jm + 4];
            uint16_t aux_g[2];
            aux_g[0] = uint16_t(((gs0 & 0x3f3f) & ~hi_mask) | ((((gs4 >> 0) & 0x0f0f) | ((gs0 & 0xc0c0) >> 2)) & hi_mask));
            aux_g[1] = uint16_t(((gs2 & 0x3f3f) & ~hi_mask) | ((((gs4 >> 4) & 0x0f0f) | ((gs2 & 0xc0c0) >> 2)) & hi_mask));
            const uint8_t *sc_g = reinterpret_cast<const uint8_t *>(aux_g);
            const half2 dm_g = bg->dm;

            const block_q4_K *bu = u_row + b;
            const int *qu = reinterpret_cast<const int *>(bu->qs + q4_off);
            const int vu[2] = {qu[0], qu[4]};
            const uint16_t *scu_p = reinterpret_cast<const uint16_t *>(bu->scales);
            const uint32_t us0 = scu_p[jm + 0], us2 = scu_p[jm + 2], us4 = scu_p[jm + 4];
            uint16_t aux_u[2];
            aux_u[0] = uint16_t(((us0 & 0x3f3f) & ~hi_mask) | ((((us4 >> 0) & 0x0f0f) | ((us0 & 0xc0c0) >> 2)) & hi_mask));
            aux_u[1] = uint16_t(((us2 & 0x3f3f) & ~hi_mask) | ((((us4 >> 4) & 0x0f0f) | ((us2 & 0xc0c0) >> 2)) & hi_mask));
            const uint8_t *sc_u = reinterpret_cast<const uint8_t *>(aux_u);
            const half2 dm_u = bu->dm;

            for (int k = 0; k < n_voters; ++k) {
                const block_q8_1 *x = use_smem_x
                    ? (s_x_dyn + k * q8_stride + b * 8 + bq8_offset)
                    : (inputs + size_t(voter_toks[k]) * q8_stride + b * 8 + bq8_offset);
                int ux[2 * QR4_K];
                float d8[QR4_K];
#pragma unroll
                for (int i = 0; i < QR4_K; ++i) {
                    d8[i] = __low2float(x[i].ds);
                    const int *q8 = reinterpret_cast<const int *>(x[i].qs) + q8_sub;
                    ux[2 * i + 0] = q8[0];
                    ux[2 * i + 1] = q8[4];
                }
                sg[k] += vec_dot_q4_K_q8_1_impl_vmmq(vg, ux, sc_g, sc_g + 2, dm_g, d8);
                su[k] += vec_dot_q4_K_q8_1_impl_vmmq(vu, ux, sc_u, sc_u + 2, dm_u, d8);
            }
        }

        for (int k = 0; k < n_voters; ++k) {
            float g = sg[k], u = su[k];
#pragma unroll
            for (int d = 16; d; d >>= 1) {
                g += __shfl_down_sync(0xffffffffu, g, d);
                u += __shfl_down_sync(0xffffffffu, u, d);
            }
            if (lane == 0) s_mid[k][iter * 8 + warp] = (g / (1.f + __expf(-g))) * u;
        }
    }
    __syncthreads();

    if (warp < n_voters) {
        const float v = s_mid[warp][lane];
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
            sum += __shfl_xor_sync(0xffffffffu, sum, d);
        }
        const float scale = amax / 127.f;
        auto &dst = out_q8[size_t(voter_jobs[warp]) * q8_out_stride + group];
        dst.qs[lane] = amax == 0.f ? 0 : int8_t(rintf(v / scale));
        if (lane == 0) dst.ds = make_half2(scale, sum);
    }
}

// Fused register-cached Q5_1 / Q8_0 down projection + top-K weighted reduction.
// Requires m.cols / 32 <= 32 (e.g., inner = 640 -> 20 blocks -> 20 active lanes/warp).
template <int Top, int Tile, bool IsQ8>
__global__ void down_fused_b32(MatrixView m, const block_q8_1 *__restrict__ input,
                               const int *__restrict__ resident_slots,
                               const float *__restrict__ weights,
                               float *__restrict__ output,
                               const ExpertTransfer *pending = nullptr,
                               const int *pending_count = nullptr,
                               int phase = 0) {
    const int n_pend = (phase != 0 && pending_count) ? *pending_count : 0;
    if (phase == 2 && n_pend == 0) return;

    const int lane = threadIdx.x & 31;
    const int e = threadIdx.x >> 5; // 0..Top-1
    const int token = blockIdx.y;
    const int job = token * Top + e;
    int slot = resident_slots[job];
    if (phase != 0 && slot >= 0) {
        const bool is_pend = n_pend > 0 && slot_is_pending(slot, pending, n_pend);
        if ((phase == 1 && is_pend) || (phase == 2 && !is_pend)) slot = -1;
    }
    if (phase == 2) {
        __shared__ int any_active;
        if (threadIdx.x == 0) any_active = 0;
        __syncthreads();
        if (lane == 0 && slot >= 0) atomicOr(&any_active, 1);
        __syncthreads();
        if (!any_active) return;
    }
    const int first = blockIdx.x * Tile;
    const int nblocks = m.cols / 32; // 20 for inner=640

    int u_pair[8]{};
    half2 ds8{};
    float d8 = 0.f;
    float w_job = 0.f;
    const bool active_lane = (slot >= 0) && (lane < nblocks);
    if (slot >= 0) w_job = weights[job];
    if (active_lane) {
        const block_q8_1 &xb = input[size_t(job) * nblocks + lane];
        ds8 = xb.ds;
        d8 = __low2float(ds8);
        const int *qp = reinterpret_cast<const int *>(xb.qs);
        if constexpr (IsQ8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) u_pair[i] = qp[i];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                u_pair[2 * i + 0] = qp[i];
                u_pair[2 * i + 1] = qp[i + 4];
            }
        }
    }

    __shared__ float partial[Top][Tile];
    const char *exp_base = slot >= 0 ? (m.bytes + size_t(slot) * m.expert_bytes + size_t(first) * m.row_bytes) : nullptr;

#pragma unroll
    for (int r = 0; r < Tile; ++r) {
        float val = 0.f;
        if (active_lane) {
            if constexpr (IsQ8) {
                const auto *bq = reinterpret_cast<const block_q8_0 *>(exp_base + size_t(r) * m.row_bytes) + lane;
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int v = get_int_b2(bq->qs, i);
                    sumi = ggml_cuda_dp4a(v, u_pair[i], sumi);
                }
                val = __half2float(bq->d) * d8 * float(sumi);
            } else {
                const auto *u2 = reinterpret_cast<const uint2 *>(exp_base + size_t(r) * m.row_bytes + size_t(lane) * sizeof(block_q5_1));
                const uint2 w0 = __ldg(u2);
                const uint2 w1 = __ldg(u2 + 1);
                const uint2 w2 = __ldg(u2 + 2);
                const half2 dm = *reinterpret_cast<const half2 *>(&w0.x);
                const int qh = int(w0.y);
                int vl[4] = {int(w1.x), int(w1.y), int(w2.x), int(w2.y)};
                int vh[4] = {qh, qh >> 4, qh >> 8, qh >> 12};
                val = vec_dot_q5_1_q8_1_impl<4>(vl, vh, u_pair, dm, ds8);
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            val += __shfl_down_sync(0xffffffffu, val, d);
        if (lane == 0) partial[e][r] = __fmul_rn(w_job, val);
    }
    __syncthreads();

    if (threadIdx.x < Tile) {
        const int r = threadIdx.x;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < Top; ++k) sum = __fadd_rn(sum, partial[k][r]);
        float &dst = output[size_t(token) * m.rows + first + r];
        dst = (phase == 2) ? __fadd_rn(dst, sum) : sum;
    }
}
__global__ void join_results(const float *resident, const float *cpu, const float *shared, float *dst,
                             int count, const int *needs_cpu, const TuneControl *tune_ctrl = nullptr,
                             TuneLayerRecord *tune_ring = nullptr, int layer_idx = -1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = ((resident ? resident[i] : 0.f) + ((!needs_cpu || *needs_cpu) ? cpu[i] : 0.f)) + shared[i];
    if (i == 0 && tune_ctrl && tune_ctrl->sample_timings) {
        if (auto *rec = active_tune_record(tune_ctrl, tune_ring, layer_idx)) {
            const uint64_t t1 = route_clock();
            rec->gpu_end_ns = t1;
            rec->layer_end_ns = t1;
        }
    }
}
__global__ void join_cpu(const float *parts, const float *shared, float *dst, const int *live, int top,
                         int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, token = blockIdx.y;
    if (col >= width)
        return;
    float sum = 0.f;
    if (token < *live)
        for (int k = 0; k < top; ++k)
            sum += parts[(size_t(token) * top + k) * width + col];
    dst[size_t(token) * width + col] = sum + shared[size_t(token) * width + col];
}
__global__ void join_mapped_parts(const float *resident, const float *parts, const float *shared,
                                  const int *slots, const int *needs_cpu, const CpuSignal *signal,
                                  int width, int top, float *out, const float *gate, int gate_stride,
                                  RouteLatency *latency, const RouteTrial *trial,
                                  const TuneControl *tune_ctrl = nullptr,
                                  TuneLayerRecord *tune_ring = nullptr, int layer_idx = -1) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= width) return;
    if (row == 0 && col == 0 && latency && (!tune_ctrl || !tune_ctrl->fixed_policy))
        learn_route_latency(latency, trial);
    float sum = 0.f;
    if (*needs_cpu && row < signal->live_rows) {
        for (int k = 0; k < top; ++k) {
            const int job = row * top + k;
            if (slots[job] < 0) sum += parts[size_t(job) * width + col];
        }
    }
    const auto index = size_t(row) * width + col;
    float shared_value = shared[index];
    if (gate) shared_value = __fmul_rn(shared_value, 1.f / (1.f + expf(-gate[row * gate_stride])));
    out[index] = (resident[index] + sum) + shared_value;
    if (row == 0 && col == 0 && tune_ctrl && tune_ctrl->sample_timings) {
        if (auto *rec = active_tune_record(tune_ctrl, tune_ring, layer_idx)) {
            const uint64_t t1 = route_clock();
            rec->gpu_end_ns = t1;
            rec->layer_end_ns = t1;
        }
    }
}
struct Matrix {
    Tensor *t = nullptr;
    std::unique_ptr<PackedExperts> packed;
    Storage<char> gpu;
    Storage<char, true> host_bank;
    const char *mapped_alias = nullptr;
    const ggml_type_traits_cpu *traits = nullptr;
    ggml_from_float_t quantize = nullptr;
    static bool supports_resident(ggml_type type) {
        return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS ||
               type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K ||
               type == GGML_TYPE_Q5_1 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ3_XXS ||
               type == GGML_TYPE_Q2_K;
    }
    void init(Tensor *tensor, int cap) {
        t = tensor;
        traits = ggml_get_type_traits_cpu(t->type);
        quantize = expert_quantizer(traits->vec_dot_type);
        if (!traits->vec_dot || !ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float ||
            !ggml_backend_buffer_is_host(t->buffer))
            throw std::runtime_error("Unsupported CPU expert representation");
        if (cap) {
            if (!supports_resident(t->type))
                throw std::runtime_error("Unsupported CUDA resident expert type: " + std::string(ggml_type_name(t->type)));
            const size_t bytes = cap * t->nb[2];
            gpu.allocate(bytes);
            const auto status = cudaMemcpy(gpu.ptr, t->data, bytes, cudaMemcpyHostToDevice);
            if (status == cudaErrorInvalidValue) {
                // A tensor adjacent to a registered GGUF span can straddle pinned
                // and pageable OS pages. CUDA requires one registration per copy.
                cudaGetLastError();
                const size_t chunk = std::min(bytes, size_t(4) << 20);
                Storage<char, true> staging;
                staging.allocate(chunk);
                for (size_t pos = 0; pos < bytes; pos += chunk) {
                    const size_t count = std::min(chunk, bytes - pos);
                    std::memcpy(staging.ptr, static_cast<const char *>(t->data) + pos, count);
                    require_cuda(cudaMemcpy(gpu.ptr + pos, staging.ptr, count, cudaMemcpyHostToDevice));
                }
            } else {
                require_cuda(status);
            }
        }
    }
    MatrixView view() const {
        return {gpu.ptr, t->type, int(t->ne[0]), int(t->ne[1]), t->nb[1], t->nb[2]};
    }
    void pin(const RegisteredWeights &registered) {
        if (t->nb[2] % sizeof(uint4))
            throw std::runtime_error("CUDA cache requires 16-byte aligned expert strides");
        const auto bytes = ggml_nbytes(t);
        mapped_alias = registered.alias(t->data, bytes);
        if (mapped_alias) return;
        host_bank.allocate(bytes);
        std::memcpy(host_bank.ptr, t->data, bytes);
    }
    CacheMatrix bank() const {
        return {reinterpret_cast<const uint4 *>(mapped_alias ? mapped_alias : host_bank.alias),
                reinterpret_cast<uint4 *>(gpu.ptr), t->nb[2] / sizeof(uint4)};
    }
    const char *host_expert(int expert) const {
        auto *base = host_bank.ptr ? host_bank.ptr : static_cast<const char *>(t->data);
        return base + size_t(expert) * t->nb[2];
    }
    float row(int expert, int r, const void *x) const {
        float result;
        const char *base = host_bank.ptr ? host_bank.ptr : static_cast<const char *>(t->data);
        const char *w = base + expert * t->nb[2] + r * t->nb[1];
        traits->vec_dot(int(t->ne[0]), &result, 0, w, 0, x, 0, 1);
        return result;
    }
    void multiply(int e, int count, const void *const *x, float *const *y, int begin, int end) const {
        if (packed)
            return packed->multiply(e, count, x, y, begin, end);
        for (int r = begin; r < end; ++r)
            for (int j = 0; j < count; ++j)
                y[j][r] = row(e, r, x[j]);
    }
};
struct Layer {
    Matrix gate, up, down;
    RawExpertOps raw;
    std::vector<int> contents, lookup;
    std::vector<DmaSpan> dma_spans;
    Storage<int> map;
    Storage<int> dual_map;
    Storage<SeedCopy> seed_copies;
    Storage<int> seed_count;
    Storage<int> seed_votes;
    Storage<int> policy;
    Storage<RouteTrial> trial;
    Storage<ExpertTransfer> copies;
    CacheState cache{};
    cudaEvent_t ready = nullptr;
    // Prefill staging: trailing slots lent to the expert ring (their experts stream like
    // uncached ones until the prefill returns them) and this layer's view of the ring.
    int borrowed = 0;
    int ring_cap[2]{0, 0};
    int dyn_ord = -1;
    bool identity_map = false;
    RingSegs ring_segs[2][3]{};
    int dual_cap() const { return int(contents.size()) - borrowed; }
    ~Layer() { if (ready) cudaEventDestroy(ready); }
    bool dynamic() const { return policy.ptr != nullptr; }
};

class Split;
struct Work {
    Split *owner;
    Layer *layer;
    int rows, index;
    enum Phase { Both, Gate, GateRows, Down } phase = Both;
    int tiles = 1;
    bool used_dual = false;
    bool full_resident = false;
    int gate_rows = 4;
};
enum PrefetchDependency { JoinAtConsumer = 1, WaitForProducer = 2 };
struct CpuBranch {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    void init(int priority = 0, bool use_priority = false) {
        if (use_priority)
            require_cuda(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority));
        else
            require_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        require_cuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        require_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    ~CpuBranch() {
        if (done) cudaEventDestroy(done);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
};
__global__ void accumulate_prefill_votes(const int *ids, int count, int *votes, int total) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int e = ids[i];
        if (unsigned(e) < unsigned(total)) atomicAdd(votes + e, 1);
    }
}
struct Split final : Experts {
    const int top, resident, width, inner, total;
    const bool mixed_iq_cache;
    const int prefetch_budget, cpu_cap, cpu_threads;
    int demand_blocks, prefetch_blocks;
    int partial_rows = 128, workspace_rows = 0;
    int pipeline_min_groups = 0, pipeline_gate_tiles = 2;
    bool early_demand = false;
    bool async_gate = false;
    bool fuse_gate_q8 = false, router_four = false;
    CpuPool pool;
    CpuBranch branch, transfer, demand, resident_branch;
    RegisteredWeights registered;
    std::vector<std::unique_ptr<Layer>> layers;
    std::map<std::pair<ggml_type, ggml_type>, Storage<RouteLatency>> latency_by_type;
    std::map<std::pair<int, int>, Work> work;
    Storage<float, true> input, weights, host_sum;
    Storage<float, true> mapped_parts;
    Storage<int, true> live_result;
    Storage<int, true> ids;
    Storage<float> device_sum, mid, partial;
    Storage<block_q8_1> gpu_x, gpu_mid;
    Storage<char> iq_scratch;
    Storage<int> resident_ids;
    Storage<float> resident_weights;
    Storage<CpuSignal, true> signal;
    Storage<int> needs_cpu;
    Storage<IqRouteGroups> route_groups;
    Storage<TuneControl, true> tune_ctrl;
    Storage<TuneLayerRecord, true> tune_ring;
    TuneControl shadow_tune_ctrl{};
    bool shadow_tune_valid = false;
    bool tunable_graph = false;
    std::thread dispatcher;
    mutable std::mutex dispatch_mutex;
    mutable std::condition_variable dispatch_cv;
    mutable std::atomic<bool> active{false};
    bool stopping = false;
    std::vector<float> cpu_mid, cpu_gate, cpu_partial;
    std::vector<uint8_t> cpu_x, cpu_qmid;
    std::vector<int> jobs;
    struct Batch {
        int jobs[4];
        int count;
    };
    std::vector<Batch> batches;
    std::vector<int> pending;
    size_t x_stride = 0, mid_stride = 0;
    std::atomic<bool> failed{false};
    std::atomic<int> live{INT_MAX};
    uint64_t cpu_jobs = 0, gpu_jobs = 0, captures = 0;

    static constexpr int kDualMinPrefillRows = 256;
    static constexpr int kRingBanks = 2;
    cudaStream_t prefill_dma_stream = nullptr;
    cudaEvent_t ring_ready[kRingBanks][3]{}, ring_free[kRingBanks][3]{};
    Storage<char> ring_buf[3];
    Storage<int> dual_cursors, dual_sorted_jobs;
    Storage<DualTile> dual_tiles;
    int dual_max_jobs = 0, dual_max_tiles = 0;
    int ring_expert_cap = 0;
    int ring_banks = 1;
    bool ring_allocated = false;
    bool mapped_zero_ring = false;
    bool dual_chunk_active = false;
    bool dual_seed_chunk = false;
    bool dual_seeded_any = false;
    int prefill_group_chunks = 1;
    int prefill_group_chunk_idx = 0;
    bool ring_has_consumer[kRingBanks][3]{};
    // VRAM regions backing up to 2 disjoint ping-pong ring banks, per matrix (gate, up, down):
    // dedicated ring_buf (bank 0) and trailing slots lent by `donors` while `borrow_active`.
    const char *seg_base[kRingBanks][3][kRingMaxSegs]{};
    size_t seg_bytes[kRingBanks][3][kRingMaxSegs]{};
    int seg_count[kRingBanks]{0, 0};
    std::vector<int> donors;
    bool borrow_active = false;
    bool borrow_reported = false;
    int prefill_total_rows_ = 0;
    size_t measured_prefill_bytes = 0;
    int prefill_row_limit = 0;
    int cuda_group_chunks_ = 4;

    static int detect_gpu_numa_node(int device = 0) {
#ifdef __linux__
        char pci_id[32]{};
        if (cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), device) == cudaSuccess) {
            for (char &ch : pci_id) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            std::ifstream nf(std::string("/sys/bus/pci/devices/") + pci_id + "/numa_node");
            int gpu_node = -1;
            if (nf >> gpu_node && gpu_node >= 0 && gpu_node < 64) return gpu_node;
        }
#else
        (void)device;
#endif
        return -1;
    }

    Split(const Weights &m, int n_layers, int k, int cap, int threads, int rows,
          int pin_layers, int prefetch, int cpu_max, bool sizing = false)
        : top(k), resident(cap), width(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[0])),
          inner(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[1])),
          total(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[2])),
          mixed_iq_cache(m.architecture.graph == BlockGraph::HyperConnection),
          prefetch_budget(prefetch), cpu_cap(cpu_max), cpu_threads(threads),
          pool(threads, m.architecture.graph == BlockGraph::HyperConnection && pin_layers >= 0 ? (threads >= 16 ? 16384 : (threads >= 4 ? 4096 : 0)) : 0,
               detect_gpu_numa_node(0)) {
        if (width % 32 || inner % 32 || cap < 0 || cap > total)
            throw std::runtime_error("Invalid expert plan");
        require_cuda(cudaSetDevice(0));
#if defined(__linux__) && defined(__NR_set_mempolicy)
        {
            const int gpu_node = detect_gpu_numa_node(0);
            if (gpu_node >= 0 && gpu_node < 64) {
                unsigned long nodemask = 1ul << gpu_node;
                // MPOL_PREFERRED (1): prefer GPU-local NUMA node for pinned host allocations,
                // gracefully falling back to other nodes if local node fills up.
                (void)syscall(__NR_set_mempolicy, 1, &nodemask, 64ul);
            }
        }
#endif
        int sm_count, major;
        require_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        require_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
        const bool hybrid_cache_pipeline = major >= 8 &&
            m.architecture.graph == BlockGraph::Hybrid && pin_layers >= 0 && width == 2048 && top == 8;
        const bool iq_cache_pipeline = major >= 8 && mixed_iq_cache && pin_layers >= 0;
        early_demand = iq_cache_pipeline;
        if (iq_cache_pipeline && threads >= 4) {
            pipeline_min_groups = 1;
            pipeline_gate_tiles = 8;
        }
        const bool mapped_cpu_parts = hybrid_cache_pipeline || iq_cache_pipeline;
        async_gate = hybrid_cache_pipeline || iq_cache_pipeline;
        fuse_gate_q8 = hybrid_cache_pipeline;
        router_four = hybrid_cache_pipeline;
        const int copy_blocks = std::max(2, sm_count / 4);
        // Budget demand copies in two quarter-SM groups, leaving the other
        // groups available to concurrent resident computation and prefetch.
        int prio_least = 0, prio_greatest = 0;
        require_cuda(cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest));
        demand_blocks = (hybrid_cache_pipeline || iq_cache_pipeline) ? (total >= 512 ? std::min(48, std::max(16, sm_count / 3)) : 2 * copy_blocks) : copy_blocks;
        prefetch_blocks = (hybrid_cache_pipeline || iq_cache_pipeline) ? std::max(1, sm_count / 6) : copy_blocks;
        branch.init();
        if (pin_layers >= 0 && cap && (hybrid_cache_pipeline || iq_cache_pipeline)) {
            resident_branch.init();
            resident_weights.allocate(size_t(std::min(rows, 16)) * top);
        }
        if (pin_layers >= 0 && (!cap || total > 1024 || pin_layers > n_layers))
            throw std::runtime_error("Invalid CUDA dynamic expert cache geometry");
        if (pin_layers >= 0) {
            transfer.init();
            if (early_demand || mixed_iq_cache) demand.init(prio_greatest, prio_least != prio_greatest);
        }
        auto pack_budget = expert_pack_budget();
        if (pin_layers >= 0) {
            size_t pinned = 0;
            std::vector<std::pair<const void *, size_t>> tensors;
            const auto &names = *m.architecture.routed;
            if (cap < total)
                for (int i = pin_layers; i < n_layers; ++i)
                    for (auto name : {names.gate, names.up, names.down}) {
                        const auto *t = m.get(m.layer_name(i, name));
                        const auto bytes = ggml_nbytes(t);
                        pinned += bytes;
                        tensors.emplace_back(t->data, bytes);
                    }
            pack_budget = pack_budget > pinned ? pack_budget - pinned : 0;
            if (mixed_iq_cache && !sizing) registered.pin(tensors);
        }
        bool has_dynamic = false;
        for (int i = 0; i < n_layers; ++i) {
            auto l = std::make_unique<Layer>();
            const int slots = i < pin_layers ? total : cap;
            const bool dynamic = pin_layers >= 0 && slots < total;
            has_dynamic |= dynamic;
            const auto &names = *m.architecture.routed;
            auto bind = [&](Matrix &matrix, const char *name, int in, int out) {
                auto *t = m.get(m.layer_name(i, name));
                if (t->ne[0] != in || t->ne[1] != out || t->ne[2] != total)
                    throw std::runtime_error("Inconsistent expert dimensions");
                matrix.init(t, sizing ? 0 : slots);
                if (sizing) return;
                if (dynamic) matrix.pin(registered);
                if (slots < total)
                    matrix.packed = pack_experts(*t, pool, pack_budget);
                if ((matrix.packed || dynamic) && !matrix.mapped_alias)
                    discard_mapped_pages(*t);
            };
            bind(l->gate, names.gate, width, inner);
            bind(l->up, names.up, width, inner);
            bind(l->down, names.down, inner, width);
            if (dynamic)
                l->raw = raw_expert_ops(l->gate.t->type, l->up.t->type, l->down.t->type, width, inner);
            l->lookup.assign(total, -1);
            for (int j = 0; j < slots; ++j) {
                l->contents.push_back(j);
                l->lookup[j] = j;
            }
            l->identity_map = (slots == total);
            if (cap) {
                l->map.allocate(total);
                require_cuda(cudaMemcpy(l->map.ptr, l->lookup.data(), total * sizeof(int),
                                        cudaMemcpyHostToDevice));
            }
            if (dynamic) {
                require_cuda(cudaEventCreateWithFlags(&l->ready, cudaEventDisableTiming));
                l->policy.allocate(3 * total + 2);
                require_cuda(cudaMemset(l->policy.ptr, 0, (3 * total + 2) * sizeof(int)));
                if (!sizing) l->copies.allocate(slots);
                l->cache = {l->map.ptr, l->policy.ptr, l->policy.ptr + total, l->policy.ptr + 2 * total,
                            l->policy.ptr + 3 * total, l->policy.ptr + 3 * total + 1, l->copies.ptr};
                if (mixed_iq_cache && mapped_cpu_parts && cpu_cap) {
                    auto &history = latency_by_type[{l->gate.t->type, l->down.t->type}];
                    if (!history.ptr) {
                        history.allocate(1);
                        require_cuda(cudaMemset(history.ptr, 0, sizeof(RouteLatency)));
                    }
                    l->trial.allocate(1);
                    l->cache.latency = history.ptr;
                    l->cache.trial = l->trial.ptr;
                }
            }
            if (l->gate.traits->vec_dot_type != l->up.traits->vec_dot_type)
                throw std::runtime_error("Incompatible expert gate/up activations");
            x_stride = std::max(x_stride, ggml_row_size(l->gate.traits->vec_dot_type, width));
            mid_stride = std::max(mid_stride, ggml_row_size(l->down.traits->vec_dot_type, inner));
            layers.push_back(std::move(l));
        }
        if (pin_layers >= 0 && has_dynamic) {
            tune_ctrl.allocate(1);
            tune_ring.allocate(size_t(kTuneRingSlots) * size_t(n_layers));
            std::memset(tune_ctrl.ptr, 0, sizeof(TuneControl));
            std::memset(tune_ring.ptr, 0, size_t(kTuneRingSlots) * size_t(n_layers) * sizeof(TuneLayerRecord));
            shadow_tune_ctrl = {};
            shadow_tune_ctrl.prefetch_budget = prefetch;
            shadow_tune_ctrl.cpu_cap = cpu_max;
            shadow_tune_ctrl.cpu_workers = std::max(1, threads);
            shadow_tune_ctrl.probe_cpu_cap = -1;
            shadow_tune_ctrl.n_layers = n_layers;
            *tune_ctrl.ptr = shadow_tune_ctrl;
            shadow_tune_valid = true;
            for (int i = 0; i < n_layers; ++i) {
                if (layers[i]->dynamic()) {
                    layers[i]->cache.ctrl = gpu_tune_control();
                    layers[i]->cache.ring = tune_ring.alias;
                    layers[i]->cache.layer_index = i;
                }
            }
        }
        reserve_rows(rows);
        pending.resize(total);
        if (pin_layers >= 0) {
            signal.allocate(1);
            *signal.ptr = {};
            signal.ptr->live_rows = INT_MAX;
            needs_cpu.allocate(1);
            if (mapped_cpu_parts && resident && resident_ids.ptr)
                mapped_parts.allocate(size_t(std::min(rows, 16)) * top * width);
            if (mixed_iq_cache && IqExpertKernel::supports_weights(width, inner, top))
                route_groups.allocate(1);
            if (!sizing) dispatcher = std::thread([this] { dispatch(); });
        }
    }
    bool force_full_fallback = false;
    bool all_layers_dual_mma() const {
        if (force_full_fallback) return false;
        if (!resident || (total != 256 && total != 512) || (width % 256) != 0 || (inner % 32) != 0) return false;
        for (const auto &lp : layers) {
            const auto &l = *lp;
            if (l.gate.t->type != l.up.t->type) return false;
            if (classify_dual_quant(l.gate.t->type) == DualQuantKind::Unsupported) return false;
            if (classify_dual_quant(l.down.t->type) == DualQuantKind::Unsupported) return false;
        }
        return true;
    }
    void ensure_full_fallback_workspace() {
        if (force_full_fallback) return;
        force_full_fallback = true;
        const int target_rows = workspace_rows;
        workspace_rows = 0;
        reserve_rows(target_rows, true);
    }
    void reserve_rows(int rows, bool trim = false) override {
        if (rows == workspace_rows || (!trim && rows < workspace_rows)) return;
        const int fb_rows = all_layers_dual_mma() ? std::min(rows, kDualMinPrefillRows - 1) : rows;
        const size_t max_jobs = size_t(rows) * top;
        const size_t fb_jobs = size_t(fb_rows) * top;
        input.replace(size_t(fb_rows) * width);
        ids.replace(fb_jobs);
        weights.replace(fb_jobs);
        if (resident) {
            host_sum.replace(size_t(fb_rows) * width);
            device_sum.replace(size_t(fb_rows) * width);
        } else {
            mapped_parts.replace(fb_jobs * width);
            if (!live_result.ptr) live_result.allocate(1);
        }
        if (resident) {
            gpu_x.replace(size_t(rows) * width / 32);
            if (IqExpertKernel::supports_weights(width, inner, top))
                iq_scratch.replace(iq_expert_scratch_bytes(std::min(rows, IqExpertKernel::max_rows)));
            if (mixed_iq_cache || IqExpertKernel::supports_weights(width, inner, top))
                resident_ids.replace(fb_jobs);
            mid.replace(fb_jobs * inner);
            gpu_mid.replace(max_jobs * inner / 32);
            partial_rows = all_layers_dual_mma() ? fb_rows : rows;
            partial.replace(size_t(partial_rows) * top * width);
        }
        cpu_mid.resize(fb_jobs * inner);
        cpu_gate.resize(fb_jobs * inner);
        if (resident)
            cpu_partial.resize(fb_jobs * width);
        cpu_x.resize(fb_rows * x_stride);
        cpu_qmid.resize(fb_jobs * mid_stride);
        jobs.reserve(fb_jobs);
        batches.reserve(fb_jobs);
        workspace_rows = rows;
    }
    ~Split() override {
        destroy_prefill_dma();
        if (!dispatcher.joinable()) return;
        {
            std::lock_guard lock(dispatch_mutex);
            stopping = true;
            active.store(false);
        }
        dispatch_cv.notify_one();
        dispatcher.join();
    }
    void destroy_prefill_dma() {
        for (int m = 0; m < 3; ++m) ring_buf[m].replace(0);
        for (int b = 0; b < kRingBanks; ++b) {
            for (int m = 0; m < 3; ++m) {
                if (ring_ready[b][m]) { cudaEventDestroy(ring_ready[b][m]); ring_ready[b][m] = nullptr; }
                if (ring_free[b][m])  { cudaEventDestroy(ring_free[b][m]);  ring_free[b][m]  = nullptr; }
                ring_has_consumer[b][m] = false;
            }
            seg_count[b] = 0;
        }
        if (prefill_dma_stream) {
            cudaStreamDestroy(prefill_dma_stream);
            prefill_dma_stream = nullptr;
        }
        ring_banks = 1;
        ring_allocated = false;
        dual_chunk_active = false;
        dual_seed_chunk = false;
    }
    int next_dynamic_layer(int after) const {
        for (int k = after + 1; k < int(layers.size()); ++k)
            if (layers[k]->dynamic()) return k;
        return -1;
    }
    void sync_host_cache_from_gpu() {
        for (auto &lp : layers) {
            auto &l = *lp;
            if (!l.dynamic()) continue;
            require_cuda(cudaMemcpy(l.lookup.data(), l.map.ptr, total * sizeof(int), cudaMemcpyDeviceToHost));
            std::fill(l.contents.begin(), l.contents.end(), -1);
            for (int e = 0; e < total; ++e)
                if (l.lookup[e] >= 0) l.contents.at(l.lookup[e]) = e;
        }
    }
    void refresh_dual_maps_and_spans(bool direct_host_index = false) {
        std::vector<int> dual_host(total);
        int ord = 0;
        for (auto &lp : layers) {
            auto &l = *lp;
            l.dyn_ord = l.dynamic() ? ord++ : -1;
            l.dma_spans.clear();
            const int cap_l = l.dual_cap();
            int rank = 0;
            for (int e = 0; e < total; ++e) {
                if (l.lookup[e] >= 0 && l.lookup[e] < cap_l) {
                    dual_host[e] = l.lookup[e];
                } else if (direct_host_index) {
                    dual_host[e] = cap_l + e;
                } else {
                    if (!l.dma_spans.empty() &&
                        l.dma_spans.back().first_expert + l.dma_spans.back().count == e) {
                        ++l.dma_spans.back().count;
                    } else {
                        l.dma_spans.push_back({e, rank, 1});
                    }
                    dual_host[e] = cap_l + rank;
                    ++rank;
                }
            }
            if (!l.dual_map.ptr) l.dual_map.allocate(total);
            require_cuda(cudaMemcpy(l.dual_map.ptr, dual_host.data(), total * sizeof(int), cudaMemcpyHostToDevice));
            if (l.dynamic() && !l.seed_copies.ptr) {
                // Deferred seeding can replace slots that were lent to the ring too.
                l.seed_copies.allocate(std::max(size_t(1), l.contents.size()));
                l.seed_count.allocate(1);
                l.seed_votes.allocate(total);
            }
            if (l.dynamic() && l.seed_votes.ptr) {
                require_cuda(cudaMemset(l.seed_votes.ptr, 0, size_t(total) * sizeof(int)));
            }
        }
    }
    struct RingSlice {
        int layer;
        int sub;
        int rank_lo;
        int rank_hi;
    };
    int layer_uncached_count(int layer_idx) const {
        return total - layers[layer_idx]->dual_cap();
    }
    RingSlice make_ring_slice(int layer_idx, int sub_idx, int bank = 0) const {
        if (layer_idx < 0) return {-1, -1, 0, 0};
        const int cap = layers[layer_idx]->ring_cap[bank];
        const int u = layer_uncached_count(layer_idx);
        const int lo = sub_idx * cap;
        if (cap <= 0 || lo >= u) return {-1, -1, 0, 0};
        return {layer_idx, sub_idx, lo, std::min(u, lo + cap)};
    }
    RingSlice next_ring_slice(int layer_idx, int sub_idx, int bank = 0) const {
        const int u = layer_uncached_count(layer_idx);
        if ((sub_idx + 1) * layers[layer_idx]->ring_cap[bank] < u) {
            return make_ring_slice(layer_idx, sub_idx + 1, bank);
        }
        const int nd = next_dynamic_layer(layer_idx);
        return nd >= 0 ? make_ring_slice(nd, 0, bank) : RingSlice{-1, -1, 0, 0};
    }
    void issue_ring_dma_slice(const RingSlice &sl, int m, int bank = 0) {
        if (sl.layer < 0 || sl.rank_lo >= sl.rank_hi) return;
        auto &l = *layers[sl.layer];
        const Matrix &mat = (m == 0) ? l.gate : (m == 1) ? l.up : l.down;
        if (ring_has_consumer[bank][m]) {
            require_cuda(cudaStreamWaitEvent(prefill_dma_stream, ring_free[bank][m], 0));
        }
        const size_t stride = mat.t->nb[2];
        const RingSegs &segs = l.ring_segs[bank][m];
        for (const auto &sp : l.dma_spans) {
            int lo = std::max(sp.first_rank, sl.rank_lo);
            const int hi = std::min(sp.first_rank + sp.count, sl.rank_hi);
            while (lo < hi) {
                // A span may cross from one ring segment into the next: copy each piece into its own region.
                const int rel = lo - sl.rank_lo;
                int s = 0;
                while (s + 1 < segs.count && rel >= segs.start[s + 1]) ++s;
                const int cnt = std::min(hi, sl.rank_lo + segs.start[s + 1]) - lo;
                if (cnt <= 0) throw std::runtime_error("Expert ring slice exceeds its segments");
                const int first_expert = sp.first_expert + (lo - sp.first_rank);
                char *dst = const_cast<char *>(segs.base[s]) + size_t(rel - segs.start[s]) * stride;
                const size_t bytes = size_t(cnt) * stride;
                const auto rc = cudaMemcpyAsync(dst, mat.host_expert(first_expert), bytes,
                                                cudaMemcpyHostToDevice, prefill_dma_stream);
                if (rc != cudaSuccess) {
                    cudaGetLastError();
                    const auto mbank = mat.bank();
                    const size_t vecs = size_t(cnt) * mbank.stride;
                    stream_dma_span_h2d<<<16, 256, 0, prefill_dma_stream>>>(
                        mbank.host + size_t(first_expert) * mbank.stride,
                        reinterpret_cast<uint4 *>(dst), vecs);
                    require_cuda(cudaPeekAtLastError());
                }
                lo += cnt;
            }
        }
        require_cuda(cudaEventRecord(ring_ready[bank][m], prefill_dma_stream));
    }
    bool supports_staged_prefill() const {
        return resident && (total == 256 || total == 512) && width % 256 == 0 && inner % 32 == 0;
    }
    size_t dual_metadata_bytes(int rows) const {
        const int jobs = rows * top;
        const int tiles = (jobs + kDualSuperTokens - 1) / kDualSuperTokens + total;
        return size_t(total + jobs) * sizeof(int) + size_t(tiles) * sizeof(DualTile);
    }
    void begin_prefill(int total_new_rows) override {
        dual_chunk_active = false;
        dual_seed_chunk = false;
        dual_seeded_any = false;
        mapped_zero_ring = false;
        ring_expert_cap = 0;
        prefill_total_rows_ = total_new_rows;
        if (!supports_staged_prefill() || std::min(total_new_rows, prefill_row_limit) < kDualMinPrefillRows) return;

        const int first_dyn = next_dynamic_layer(-1);
        sync_host_cache_from_gpu();

        int max_uncached = 0;
        size_t max_nb2[3]{0, 0, 0};
        bool all_mapped_host = true;
        if (first_dyn >= 0) {
            for (const auto &lp : layers) {
                if (!lp->dynamic()) continue;
                max_uncached = std::max(max_uncached, total - int(lp->contents.size()));
                max_nb2[0] = std::max(max_nb2[0], lp->gate.t->nb[2]);
                max_nb2[1] = std::max(max_nb2[1], lp->up.t->nb[2]);
                max_nb2[2] = std::max(max_nb2[2], lp->down.t->nb[2]);
                all_mapped_host &= (lp->gate.bank().host != nullptr &&
                                    lp->up.bank().host   != nullptr &&
                                    lp->down.bank().host != nullptr);
            }
        }

        const int max_rows = std::max(workspace_rows, std::min(total_new_rows, prefill_row_limit));
        const int max_jobs = max_rows * top;
        const int max_tiles = (max_jobs + kDualSuperTokens - 1) / kDualSuperTokens + total;
        const size_t meta_bytes = dual_metadata_bytes(max_rows);

        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            ensure_full_fallback_workspace();
            return;
        }

        // Dynamically choose grouped prefill width G (up to 16 chunks = 32,768 tokens/pass)
        // from exact available VRAM: 24 GB (RTX 4090) steps down cleanly while 32-48 GB amortizes
        // cold-expert PCIe streaming over 9-16 chunks (eliminating tail passes on 16K and halving
        // PCIe passes on 100K/200K/1M).
        cuda_group_chunks_ = 1;
        ring_banks = 1;
        const bool can_group = first_dyn >= 0 && all_layers_dual_mma() && total_new_rows > prefill_row_limit;
        // Empirical GGML gallocr model for G-chunk grouped prefill:
        // base single-chunk workspace (~280 MiB) + ~92 MiB per chunk (FP16 state + live graph buffers).
        auto calc_grouped_graph = [&](int g) -> size_t {
            if (g <= 1) return measured_prefill_bytes ? (measured_prefill_bytes + (160ull << 20)) : (512ull << 20);
            const size_t per_chunk = size_t(width) * 4 * size_t(prefill_row_limit) * sizeof(uint16_t) * 2 + (12ull << 20);
            const size_t base = (280ull << 20);
            return std::max(measured_prefill_bytes, base + size_t(g) * per_chunk);
        };
        if (can_group) {
            const int need_chunks = (total_new_rows + prefill_row_limit - 1) / prefill_row_limit;
            std::vector<int> candidates;
            if (need_chunks <= 12) {
                candidates = {need_chunks, 8, 4, 2};
            } else {
                candidates = {12, 10, 8, 4, 2};
            }
            for (int g : candidates) {
                if (g < 2) continue;
                const size_t need_graph = calc_grouped_graph(g);
                const size_t slack = g >= 10 ? (192ull << 20) : (160ull << 20);
                if (free_b >= need_graph + slack + meta_bytes) {
                    cuda_group_chunks_ = g;
                    break;
                }
            }
        }
        size_t graph_arena_headroom = calc_grouped_graph(cuda_group_chunks_) + (128ull << 20);
        if (!graph_arena_headroom) { // legacy manual placement, without a measured plan
            const size_t approx_win = size_t(std::min(34816, std::max(total_new_rows + 1280, 2048)));
            graph_arena_headroom = (225ull << 20) + size_t(max_rows) * approx_win * sizeof(uint16_t);
        }
        const bool sub_bank_ok = all_layers_dual_mma();
        int chosen_cap = 0;
        if (max_uncached == 0) {
            if (free_b >= meta_bytes + graph_arena_headroom) chosen_cap = 1;
        } else if (free_b > graph_arena_headroom && free_b - graph_arena_headroom >= meta_bytes) {
            const size_t ring_bytes = free_b - graph_arena_headroom - meta_bytes;
            const size_t stride = max_nb2[0] + max_nb2[1] + max_nb2[2];
            chosen_cap = int(std::min<size_t>(max_uncached, ring_bytes / stride));
            if (!sub_bank_ok && chosen_cap < max_uncached) chosen_cap = 0;
        }

        // True 2-bank ping-pong prefill ring: borrow two disjoint donor sets (Bank 0 and Bank 1)
        // so Layer L computes all G chunks from Bank (L & 1) while prefill_dma_stream overlaps
        // Layer L+1's entire uncached expert transfer into Bank ((L+1) & 1) with zero PCIe stall.
        const int second_dyn = first_dyn >= 0 ? next_dynamic_layer(first_dyn) : -1;
        if (max_uncached > 0 && sub_bank_ok && can_group && cuda_group_chunks_ >= 2 && second_dyn >= 0) {
            // Symmetric 2-bank donor borrow with 0 bytes of extra ring_buf VRAM: leaves 100% of
            // free VRAM available for grouped prefill states and GGML VMM pool scratch.
            std::vector<int> cand;
            for (int i = int(layers.size()) - 1; i >= 0; --i)
                if (layers[i]->dynamic() && !layers[i]->contents.empty()) cand.push_back(i);
            const int max_d = std::min(int(cand.size()) / 2, kRingMaxSegs);
            int best_d = 0, best_k = 0;
            for (int d = 1; d <= max_d; ++d) {
                int cap_min = INT_MAX;
                for (int j = 0; j < 2 * d; ++j)
                    cap_min = std::min(cap_min, int(layers[cand[j]]->contents.size()));
                for (int k = 1; k <= cap_min; ++k) {
                    bool fits = true;
                    for (int bank_id = 0; bank_id < 2 && fits; ++bank_id) {
                        for (int m = 0; m < 3 && fits; ++m) {
                            long long room = 0;
                            for (int j = 0; j < d; ++j) {
                                const auto &l = *layers[cand[bank_id * d + j]];
                                const size_t nb2 = (m == 0 ? l.gate : m == 1 ? l.up : l.down).t->nb[2];
                                room += (long long) (size_t(k) * nb2 / max_nb2[m]);
                            }
                            fits = room >= max_uncached + k;
                        }
                    }
                    if (fits) {
                        if (!best_d || d * k < best_d * best_k) {
                            best_d = d;
                            best_k = k;
                        }
                        break;
                    }
                }
            }
            if (best_d > 0) {
                ensure_prefill_dma();
                seg_count[0] = seg_count[1] = 0;
                for (int m = 0; m < 3; ++m) {
                    ring_buf[m].replace(0);
                    ring_has_consumer[0][m] = false;
                    ring_has_consumer[1][m] = false;
                }
                donors.clear();
                size_t lent_bytes = 0;
                for (int bank_id = 0; bank_id < 2; ++bank_id) {
                    for (int j = 0; j < best_d; ++j) {
                        const int d = cand[bank_id * best_d + j];
                        auto &l = *layers[d];
                        const size_t first = l.contents.size() - size_t(best_k);
                        const size_t g = l.gate.t->nb[2], u = l.up.t->nb[2], dn = l.down.t->nb[2];
                        add_ring_segment(bank_id,
                                         {l.gate.gpu.ptr + first * g, l.up.gpu.ptr + first * u, l.down.gpu.ptr + first * dn},
                                         {size_t(best_k) * g, size_t(best_k) * u, size_t(best_k) * dn});
                        l.borrowed = best_k;
                        donors.push_back(d);
                        lent_bytes += size_t(best_k) * (g + u + dn);
                    }
                }
                ring_banks = 2;
                borrow_active = true;
                ensure_dual_metadata(max_jobs, max_tiles);
                refresh_dual_maps_and_spans(false);
                assign_ring_segments();
                ring_expert_cap = max_uncached;
                ring_allocated = true;
                if (!borrow_reported) {
                    borrow_reported = true;
                    std::fprintf(stderr,
                                 "Prefill expert ring (2-bank ping-pong, G=%d): 0 free + %d slots x %zu donors (%.0f MiB lent)\n",
                                 cuda_group_chunks_, best_k, donors.size(), double(lent_bytes) / (1 << 20));
                }
                return;
            }
        }

        // Single-bank fallback borrow when VRAM or donor layers are too tight for 2 banks.
        int lend = 0;
        std::vector<bool> no_excl(layers.size(), false);
        if (max_uncached > 0 && chosen_cap < max_uncached && sub_bank_ok &&
            plan_slot_borrow_bank(max_uncached, chosen_cap, max_nb2, no_excl, donors, lend)) {
            ensure_prefill_dma();
            seg_count[0] = seg_count[1] = 0;
            for (int m = 0; m < 3; ++m) {
                ring_buf[m].replace(size_t(chosen_cap) * max_nb2[m]);
                ring_has_consumer[0][m] = false;
                ring_has_consumer[1][m] = false;
            }
            if (chosen_cap > 0)
                add_ring_segment(0, {ring_buf[0].ptr, ring_buf[1].ptr, ring_buf[2].ptr},
                                 {size_t(chosen_cap) * max_nb2[0], size_t(chosen_cap) * max_nb2[1],
                                  size_t(chosen_cap) * max_nb2[2]});
            size_t lent_bytes = 0;
            for (int d : donors) {
                auto &l = *layers[d];
                const size_t first = l.contents.size() - size_t(lend);
                const size_t g = l.gate.t->nb[2], u = l.up.t->nb[2], dn = l.down.t->nb[2];
                add_ring_segment(0, {l.gate.gpu.ptr + first * g, l.up.gpu.ptr + first * u, l.down.gpu.ptr + first * dn},
                                 {size_t(lend) * g, size_t(lend) * u, size_t(lend) * dn});
                l.borrowed = lend;
                lent_bytes += size_t(lend) * (g + u + dn);
            }
            ring_banks = 1;
            borrow_active = true;
            ensure_dual_metadata(max_jobs, max_tiles);
            refresh_dual_maps_and_spans(false);
            assign_ring_segments();
            ring_expert_cap = max_uncached;
            ring_allocated = true;
            if (!borrow_reported) {
                borrow_reported = true;
                std::fprintf(stderr, "Prefill expert ring: %d free + %d slots lent by %zu layers (%.0f MiB lent)\n",
                             chosen_cap, lend, donors.size(), double(lent_bytes) / (1 << 20));
            }
            return;
        }

        if (chosen_cap <= 0 && max_uncached > 0) {
            if (sub_bank_ok && all_mapped_host) {
                for (int m = 0; m < 3; ++m) {
                    ring_buf[m].replace(0);
                    ring_has_consumer[0][m] = false;
                    ring_has_consumer[1][m] = false;
                }
                ring_banks = 1;
                ensure_dual_metadata(max_jobs, max_tiles);
                mapped_zero_ring = true;
                ring_expert_cap = total;
                refresh_dual_maps_and_spans(true);
                ring_allocated = true;
                return;
            }
            ensure_full_fallback_workspace();
            return;
        }

        ensure_prefill_dma();
        seg_count[0] = seg_count[1] = 0;
        for (int m = 0; m < 3; ++m) {
            ring_buf[m].replace(max_uncached > 0 ? size_t(chosen_cap) * max_nb2[m] : 0);
            ring_has_consumer[0][m] = false;
            ring_has_consumer[1][m] = false;
        }
        if (max_uncached > 0)
            add_ring_segment(0, {ring_buf[0].ptr, ring_buf[1].ptr, ring_buf[2].ptr},
                             {size_t(chosen_cap) * max_nb2[0], size_t(chosen_cap) * max_nb2[1],
                              size_t(chosen_cap) * max_nb2[2]});
        ring_banks = 1;
        ring_expert_cap = chosen_cap;
        ensure_dual_metadata(max_jobs, max_tiles);
        refresh_dual_maps_and_spans(false);
        assign_ring_segments();
        ring_allocated = true;
    }
    void ensure_prefill_dma() {
        if (prefill_dma_stream) return;
        require_cuda(cudaStreamCreateWithFlags(&prefill_dma_stream, cudaStreamNonBlocking));
        for (int b = 0; b < kRingBanks; ++b) {
            for (int m = 0; m < 3; ++m) {
                require_cuda(cudaEventCreateWithFlags(&ring_ready[b][m], cudaEventDisableTiming));
                require_cuda(cudaEventCreateWithFlags(&ring_free[b][m],  cudaEventDisableTiming));
            }
        }
    }
    void ensure_dual_metadata(int max_jobs, int max_tiles) {
        if (!dual_cursors.ptr) dual_cursors.allocate(total);
        if (max_jobs > dual_max_jobs) {
            dual_sorted_jobs.replace(max_jobs);
            dual_max_jobs = max_jobs;
        }
        if (max_tiles > dual_max_tiles) {
            dual_tiles.replace(max_tiles);
            dual_max_tiles = max_tiles;
        }
    }
    void add_ring_segment(int bank, std::array<const char *, 3> base, std::array<size_t, 3> bytes) {
        if (seg_count[bank] >= kRingMaxSegs) throw std::runtime_error("Too many expert ring segments");
        for (int m = 0; m < 3; ++m) {
            seg_base[bank][m][seg_count[bank]] = base[m];
            seg_bytes[bank][m][seg_count[bank]] = bytes[m];
        }
        ++seg_count[bank];
    }
    // Each layer sees the segments of each bank in its own expert strides (quant types differ per layer).
    void assign_ring_segments() {
        for (auto &lp : layers) {
            auto &l = *lp;
            l.ring_cap[0] = l.ring_cap[1] = 0;
            for (int b = 0; b < kRingBanks; ++b)
                for (auto &s : l.ring_segs[b]) s = {};
            if (!l.dynamic()) continue;
            for (int b = 0; b < ring_banks; ++b) {
                int cap = INT_MAX;
                for (int m = 0; m < 3; ++m) {
                    const size_t stride = (m == 0 ? l.gate : m == 1 ? l.up : l.down).t->nb[2];
                    auto &segs = l.ring_segs[b][m];
                    int acc = 0;
                    for (int s = 0; s < seg_count[b]; ++s) {
                        const int n = int(seg_bytes[b][m][s] / stride);
                        if (n <= 0) continue;
                        segs.base[segs.count] = seg_base[b][m][s];
                        segs.start[segs.count] = acc;
                        acc += n;
                        segs.start[++segs.count] = acc;
                    }
                    cap = std::min(cap, acc);
                }
                l.ring_cap[b] = cap == INT_MAX ? 0 : cap;
            }
        }
    }
    // Pick the fewest lent slots (D layers x K trailing slots each) for one bank so every layer's
    // uncached experts (including lenders' K) fit in one slice, excluding already-used donor layers.
    bool plan_slot_borrow_bank(int need, int ring0_cap, const size_t max_nb2[3],
                               const std::vector<bool> &exclude,
                               std::vector<int> &out_donors, int &out_k) {
        out_donors.clear();
        std::vector<int> cand;
        for (int i = int(layers.size()) - 1; i >= 0; --i)
            if (!exclude[i] && layers[i]->dynamic() && !layers[i]->contents.empty()) cand.push_back(i);
        const int max_donors = std::min(int(cand.size()), kRingMaxSegs - (ring0_cap > 0 ? 1 : 0));
        int best_d = 0, best_k = 0;
        for (int d = 1; d <= max_donors; ++d) {
            int cap_min = INT_MAX;
            for (int j = 0; j < d; ++j) cap_min = std::min(cap_min, int(layers[cand[j]]->contents.size()));
            for (int k = 1; k <= cap_min; ++k) {
                bool fits = true;
                for (int m = 0; m < 3 && fits; ++m) {
                    long long room = ring0_cap;
                    for (int j = 0; j < d; ++j) {
                        const auto &l = *layers[cand[j]];
                        const size_t nb2 = (m == 0 ? l.gate : m == 1 ? l.up : l.down).t->nb[2];
                        room += (long long) (size_t(k) * nb2 / max_nb2[m]);
                    }
                    fits = room >= need + k;
                }
                if (fits) {
                    if (!best_d || d * k < best_d * best_k) {
                        best_d = d;
                        best_k = k;
                    }
                    break;
                }
            }
        }
        if (!best_d) return false;
        out_donors.assign(cand.begin(), cand.begin() + best_d);
        out_k = best_k;
        return true;
    }
    // Copy the lenders' own experts back into the slots the ring used. Every reader of the ring
    // (the dual kernels and its DMA) must have finished.
    // Use real per-layer routing frequencies accumulated during Prefill to warm the GPU
    // decode cache directly (replaces cold dummy restore of borrowed slots + seeds LFU).
    bool seed_hot_slots_from_prefill_votes() {
        if (!prefill_dma_stream) return false;
        std::vector<std::vector<int>> all_votes(layers.size());
        for (size_t li = 0; li < layers.size(); ++li) {
            auto &l = *layers[li];
            if (!l.dynamic() || !l.seed_votes.ptr || l.contents.empty()) continue;
            all_votes[li].resize(total);
            require_cuda(cudaMemcpyAsync(all_votes[li].data(), l.seed_votes.ptr, size_t(total) * sizeof(int),
                                         cudaMemcpyDeviceToHost, prefill_dma_stream));
        }
        require_cuda(cudaStreamSynchronize(prefill_dma_stream));
        std::vector<int> order(total);
        std::vector<int> pol(size_t(3) * total + 2, 0);
        bool any_seeded = false;
        for (size_t li = 0; li < layers.size(); ++li) {
            auto &l = *layers[li];
            if (all_votes[li].empty()) continue;
            const auto &votes = all_votes[li];
            int max_vote = 0;
            for (int v : votes) if (v > max_vote) max_vote = v;
            if (max_vote <= 0) continue;

            const int cap = int(l.contents.size());
            const int valid_slots = cap - l.borrowed;
            for (int e = 0; e < total; ++e) order[e] = e;
            std::partial_sort(order.begin(), order.begin() + cap, order.end(), [&](int a, int b) {
                if (votes[a] != votes[b]) return votes[a] > votes[b];
                const bool a_res = l.lookup[a] >= 0 && l.lookup[a] < valid_slots;
                const bool b_res = l.lookup[b] >= 0 && l.lookup[b] < valid_slots;
                if (a_res != b_res) return a_res > b_res;
                return a < b;
            });

            std::vector<uint8_t> want(total, 0);
            for (int i = 0; i < cap; ++i) want[order[i]] = 1;

            std::vector<int> new_contents(cap, -1);
            std::vector<int> free_slots;
            free_slots.reserve(cap);
            std::vector<uint8_t> kept(total, 0);
            // Keep desired experts in non-borrowed slots; cap extra non-borrowed evictions to 48
            // (borrowed slots are ALWAYS filled with top hot experts at zero extra DMA cost).
            std::vector<std::pair<int, int>> cold_non_borrowed;
            for (int s = 0; s < valid_slots; ++s) {
                const int e = l.contents[s];
                if (e >= 0 && want[e]) {
                    new_contents[s] = e;
                    kept[e] = 1;
                } else if (e >= 0) {
                    cold_non_borrowed.push_back({votes[e], s});
                } else {
                    free_slots.push_back(s);
                }
            }
            std::sort(cold_non_borrowed.begin(), cold_non_borrowed.end());
            const size_t max_extra_swaps = 48;
            for (size_t i = 0; i < cold_non_borrowed.size(); ++i) {
                const int s = cold_non_borrowed[i].second;
                if (i < max_extra_swaps) {
                    free_slots.push_back(s);
                } else {
                    new_contents[s] = l.contents[s];
                    kept[l.contents[s]] = 1;
                }
            }
            for (int s = valid_slots; s < cap; ++s) free_slots.push_back(s);

            std::vector<int> to_load;
            to_load.reserve(free_slots.size());
            for (int i = 0; i < cap; ++i) {
                if (!kept[order[i]]) to_load.push_back(order[i]);
            }
            // Sort by expert ID so adjacent host experts coalesce into fewer larger H2D DMAs.
            std::sort(to_load.begin(), to_load.end());
            const size_t n_move = std::min(free_slots.size(), to_load.size());
            for (size_t i = 0; i < n_move; ++i) {
                new_contents[free_slots[i]] = to_load[i];
            }

            // Issue coalesced H2D DMA for newly loaded slots (only slots whose expert changed or was borrowed).
            std::vector<std::pair<int, int>> moves;
            moves.reserve(n_move);
            for (size_t i = 0; i < n_move; ++i) moves.push_back({free_slots[i], to_load[i]});
            std::sort(moves.begin(), moves.end());
            for (size_t i = 0; i < moves.size();) {
                const int s0 = moves[i].first, e0 = moves[i].second;
                int cnt = 1;
                while (i + size_t(cnt) < moves.size() &&
                       moves[i + cnt].first == s0 + cnt &&
                       moves[i + cnt].second == e0 + cnt) {
                    ++cnt;
                }
                for (Matrix *mat : {&l.gate, &l.up, &l.down}) {
                    const size_t stride = mat->t->nb[2];
                    char *dst = mat->gpu.ptr + size_t(s0) * stride;
                    if (cudaMemcpyAsync(dst, mat->host_expert(e0), size_t(cnt) * stride,
                                        cudaMemcpyHostToDevice, prefill_dma_stream) != cudaSuccess) {
                        cudaGetLastError();
                        const auto bank = mat->bank();
                        stream_dma_span_h2d<<<16, 256, 0, prefill_dma_stream>>>(
                            bank.host + size_t(e0) * bank.stride, reinterpret_cast<uint4 *>(dst), size_t(cnt) * bank.stride);
                        require_cuda(cudaPeekAtLastError());
                    }
                }
                i += size_t(cnt);
            }

            l.contents = std::move(new_contents);
            std::fill(l.lookup.begin(), l.lookup.end(), -1);
            for (int s = 0; s < cap; ++s) {
                if (l.contents[s] >= 0) l.lookup[l.contents[s]] = s;
            }
            require_cuda(cudaMemcpyAsync(l.map.ptr, l.lookup.data(), size_t(total) * sizeof(int),
                                         cudaMemcpyHostToDevice, prefill_dma_stream));

            // Pre-warm LFU frequency & recency so hot Prefill experts are immediately protected.
            std::fill(pol.begin(), pol.end(), 0);
            for (int e = 0; e < total; ++e) {
                if (l.lookup[e] >= 0 && votes[e] > 0) {
                    pol[e] = std::clamp(int((int64_t(votes[e]) * 32 + max_vote - 1) / max_vote), 1, 32);
                    pol[total + e] = 1; // last_use
                }
            }
            pol[size_t(3) * total] = 1; // epoch = 1
            require_cuda(cudaMemcpyAsync(l.policy.ptr, pol.data(), pol.size() * sizeof(int),
                                         cudaMemcpyHostToDevice, prefill_dma_stream));
            l.borrowed = 0;
            any_seeded = true;
        }
        if (any_seeded) {
            require_cuda(cudaStreamSynchronize(prefill_dma_stream));
            donors.clear();
            borrow_active = false;
        }
        return any_seeded;
    }
    void return_borrowed_slots() {
        if (!borrow_active) return;
        require_cuda(cudaDeviceSynchronize());
        for (int d : donors) {
            auto &l = *layers[d];
            const int cap = int(l.contents.size());
            for (int s = cap - l.borrowed; s < cap;) {
                const int e0 = l.contents[s];
                if (e0 < 0) { ++s; continue; }
                int cnt = 1;
                while (s + cnt < cap && l.contents[s + cnt] == e0 + cnt) ++cnt;
                for (Matrix *mat : {&l.gate, &l.up, &l.down}) {
                    const size_t stride = mat->t->nb[2];
                    char *dst = mat->gpu.ptr + size_t(s) * stride;
                    if (cudaMemcpyAsync(dst, mat->host_expert(e0), size_t(cnt) * stride, cudaMemcpyHostToDevice,
                                        prefill_dma_stream) != cudaSuccess) {
                        cudaGetLastError();
                        const auto bank = mat->bank();
                        stream_dma_span_h2d<<<16, 256, 0, prefill_dma_stream>>>(
                            bank.host + size_t(e0) * bank.stride, reinterpret_cast<uint4 *>(dst), size_t(cnt) * bank.stride);
                        require_cuda(cudaPeekAtLastError());
                    }
                }
                s += cnt;
            }
            l.borrowed = 0;
        }
        require_cuda(cudaStreamSynchronize(prefill_dma_stream));
        donors.clear();
        borrow_active = false;
    }
    int cuda_grouped_chunks() const override { return cuda_group_chunks_; }
    bool supports_cuda_grouped_prefill() const override {
        if (cuda_group_chunks_ <= 1 || !ring_allocated || mapped_zero_ring || !all_layers_dual_mma() || next_dynamic_layer(-1) < 0)
            return false;
        for (const auto &lp : layers) {
            if (!lp->dynamic()) continue;
            const int uncached_n = total - lp->dual_cap();
            if (uncached_n > 0 && lp->ring_cap[0] < uncached_n) return false;
        }
        return true;
    }
    void begin_prefill_group(int step_rows, int chunks, bool seed_decode_cache) override {
        prefill_group_chunks = std::max(1, chunks);
        prefill_group_chunk_idx = 0;
        begin_prefill_chunk_impl(step_rows, seed_decode_cache);
    }
    void begin_prefill_chunk(int chunk_rows, bool seed_decode_cache) override {
        prefill_group_chunks = 1;
        prefill_group_chunk_idx = 0;
        begin_prefill_chunk_impl(chunk_rows, seed_decode_cache);
    }
    void begin_prefill_chunk_impl(int chunk_rows, bool seed_decode_cache) {
        if (!ring_allocated || chunk_rows < kDualMinPrefillRows) {
            // A short tail chunk runs on the decode cache path, which reads every slot.
            return_borrowed_slots();
            if (dual_seeded_any) {
                sync_host_cache_from_gpu();
                dual_seeded_any = false;
            }
            dual_chunk_active = false;
            dual_seed_chunk = false;
            prefill_group_chunks = 1;
            prefill_group_chunk_idx = 0;
            return;
        }
        if (dual_seeded_any) {
            sync_host_cache_from_gpu();
            refresh_dual_maps_and_spans(mapped_zero_ring);
            dual_seeded_any = false;
        }
        dual_chunk_active = true;
        // Seeding copies out of a single contiguous ring and writes into cache slots: not while slots are lent.
        dual_seed_chunk = seed_decode_cache && !borrow_active;
        // The first slice is independent of routing. Start it before graph
        // setup and attention; ring_free still protects the previous chunk.
        if (!mapped_zero_ring) {
            const int l0 = next_dynamic_layer(-1);
            const auto first = make_ring_slice(l0, 0, 0);
            for (int m = 0; m < 3; ++m) issue_ring_dma_slice(first, m, 0);
            if (ring_banks == 2 && l0 >= 0) {
                const int l1 = next_dynamic_layer(l0);
                if (l1 >= 0) {
                    const auto second = make_ring_slice(l1, 0, 1);
                    for (int m = 0; m < 3; ++m) issue_ring_dma_slice(second, m, 1);
                }
            }
        }
    }
    void end_prefill() override {
        if (!ring_allocated) {
            dual_chunk_active = false;
            dual_seed_chunk = false;
            return;
        }
        if (prefill_dma_stream && !mapped_zero_ring) {
            cudaStreamSynchronize(prefill_dma_stream);
        }
        if (prefill_total_rows_ >= 2048 && !dual_seeded_any && seed_hot_slots_from_prefill_votes()) {
            // Borrowed slots were filled directly with the hottest Prefill experts.
        } else {
            return_borrowed_slots();
            if (dual_seeded_any) {
                sync_host_cache_from_gpu();
                dual_seeded_any = false;
            }
        }
        prefill_total_rows_ = 0;
        for (int m = 0; m < 3; ++m) ring_buf[m].replace(0);
        for (int b = 0; b < kRingBanks; ++b)
            for (int m = 0; m < 3; ++m)
                ring_has_consumer[b][m] = false;
        ring_banks = 1;
        seg_count[0] = seg_count[1] = 0;
        for (auto &lp : layers) {
            lp->ring_cap[0] = lp->ring_cap[1] = 0;
            for (int b = 0; b < kRingBanks; ++b)
                for (auto &s : lp->ring_segs[b]) s = {};
        }
        mapped_zero_ring = false;
        ring_expert_cap = 0;
        ring_allocated = false;
        dual_chunk_active = false;
        dual_seed_chunk = false;
    }
    void launch_dual_gate_up(Layer &l, const RingSegs &gate_ring, const RingSegs &up_ring,
                             int loc_lo, int loc_hi, int ring_loc_base,
                             const block_q8_1 *x_q8, const int *ids_dev,
                             int rows, int max_tiles, cudaStream_t stream) {
        const int cap_l = l.dual_cap();
        const auto gk = classify_dual_quant(l.gate.t->type);
        if (gk != DualQuantKind::Unsupported && l.gate.t->type == l.up.t->type && (inner % 32) == 0) {
            const dim3 grid((inner + 2 * kDualRowTile - 1) / (2 * kDualRowTile), max_tiles);
            const dim3 block(32, 8);
            auto dispatch_kind = [&]<DualQuantKind Kind>() {
                const size_t smem = sizeof(DualMmaSmem<Kind>);
                dual_gate_up_mma_q8<Kind><<<grid, block, smem, stream>>>(
                    l.gate.gpu.ptr, gate_ring, l.up.gpu.ptr, up_ring,
                    width, inner, l.gate.t->nb[1], l.gate.t->nb[2],
                    cap_l, loc_lo, loc_hi, ring_loc_base,
                    l.dual_map.ptr, x_q8, dual_tiles.ptr, dual_sorted_jobs.ptr,
                    top, gpu_mid.ptr);
            };
            switch (gk) {
            case DualQuantKind::Iq3Xxs: dispatch_kind.template operator()<DualQuantKind::Iq3Xxs>(); break;
            case DualQuantKind::Iq3S:   dispatch_kind.template operator()<DualQuantKind::Iq3S>();   break;
            case DualQuantKind::Iq4Xs:  dispatch_kind.template operator()<DualQuantKind::Iq4Xs>();  break;
            case DualQuantKind::Q4K:    dispatch_kind.template operator()<DualQuantKind::Q4K>();    break;
            case DualQuantKind::Q5K:    dispatch_kind.template operator()<DualQuantKind::Q5K>();    break;
            case DualQuantKind::Q5_1:   dispatch_kind.template operator()<DualQuantKind::Q5_1>();   break;
            case DualQuantKind::Q8_0:   dispatch_kind.template operator()<DualQuantKind::Q8_0>();   break;
            default: break;
            }
        } else {
            const int count = rows * top;
            dual_fallback_gate_up<<<dim3((inner + 3) / 4, count), 128, 0, stream>>>(
                l.gate.view(), gate_ring.count ? gate_ring.base[0] : nullptr,
                l.up.view(), up_ring.count ? up_ring.base[0] : nullptr,
                cap_l, l.dual_map.ptr, x_q8, ids_dev, top, mid.ptr, RowDotOp{});
            pack_rows<<<dim3((inner + 127) / 128, count), 128, 0, stream>>>(
                mid.ptr, gpu_mid.ptr, inner, nullptr, nullptr);
        }
        require_cuda(cudaPeekAtLastError());
    }
    void launch_dual_down(Layer &l, const RingSegs &down_ring,
                          int loc_lo, int loc_hi, int ring_loc_base, bool zero_output,
                          const int *ids_dev, const float *weights_dev, int rows, int max_tiles,
                          float *output, cudaStream_t stream) {
        const int cap_l = l.dual_cap();
        const auto dk = classify_dual_quant(l.down.t->type);
        if (dk != DualQuantKind::Unsupported && (width % 32) == 0) {
            if (zero_output) {
                require_cuda(cudaMemsetAsync(output, 0, size_t(rows) * width * sizeof(float), stream));
            }
            const dim3 grid((width + 4 * kDualRowTile - 1) / (4 * kDualRowTile), max_tiles);
            const dim3 block(32, 8);
            auto dispatch_kind = [&]<DualQuantKind Kind>() {
                const size_t smem = sizeof(DualMmaSmem<Kind>);
                dual_down_mma<Kind><<<grid, block, smem, stream>>>(
                    l.down.gpu.ptr, down_ring,
                    inner, width, l.down.t->nb[1], l.down.t->nb[2],
                    cap_l, loc_lo, loc_hi, ring_loc_base,
                    l.dual_map.ptr, gpu_mid.ptr, dual_tiles.ptr, dual_sorted_jobs.ptr,
                    weights_dev, top, output);
            };
            switch (dk) {
            case DualQuantKind::Iq3Xxs: dispatch_kind.template operator()<DualQuantKind::Iq3Xxs>(); break;
            case DualQuantKind::Iq3S:   dispatch_kind.template operator()<DualQuantKind::Iq3S>();   break;
            case DualQuantKind::Iq4Xs:  dispatch_kind.template operator()<DualQuantKind::Iq4Xs>();  break;
            case DualQuantKind::Q4K:    dispatch_kind.template operator()<DualQuantKind::Q4K>();    break;
            case DualQuantKind::Q5K:    dispatch_kind.template operator()<DualQuantKind::Q5K>();    break;
            case DualQuantKind::Q5_1:   dispatch_kind.template operator()<DualQuantKind::Q5_1>();   break;
            case DualQuantKind::Q8_0:   dispatch_kind.template operator()<DualQuantKind::Q8_0>();   break;
            default: break;
            }
            // dual_down_mma accumulates directly into output via atomicAdd.
        } else {
            for (int first = 0; first < rows; first += partial_rows) {
                const int tile = std::min(partial_rows, rows - first);
                const size_t job = size_t(first) * top;
                dual_fallback_down<<<dim3((width + 3) / 4, tile * top), 128, 0, stream>>>(
                    l.down.view(), down_ring.count ? down_ring.base[0] : nullptr, cap_l, l.dual_map.ptr,
                    gpu_mid.ptr + job * (inner / 32), ids_dev + job, weights_dev + job,
                    partial.ptr, RowDotOp{});
                reduce_all_routed<<<dim3((width + 127) / 128, tile), 128, 0, stream>>>(
                    partial.ptr, top, width, output + size_t(first) * width);
            }
        }
        require_cuda(cudaPeekAtLastError());
    }
    void run_dual_prefill_layer(Work &w, const float *x, const int *ids_dev,
                                const float *weights_dev, float *output,
                                const block_q8_1 *ext_q8, cudaStream_t stream) {
        auto &l = *w.layer;
        const int rows = w.rows;
        const int count = rows * top;
        const int max_tiles = (count + kDualSuperTokens - 1) / kDualSuperTokens + total;
        const int cap_l = l.dual_cap();
        const bool is_dyn = l.dynamic();
        const bool seed_now = is_dyn && dual_seed_chunk;
        if (is_dyn && l.seed_votes.ptr && prefill_total_rows_ >= 2048) {
            accumulate_prefill_votes<<<1, 256, 0, stream>>>(ids_dev, count, l.seed_votes.ptr, total);
        }

        if (!ext_q8) {
            pack_rows<<<dim3((width + 127) / 128, rows), 128, 0, stream>>>(
                x, gpu_x.ptr, width, nullptr, nullptr);
        }
        const block_q8_1 *x_q8 = ext_q8 ? ext_q8 : gpu_x.ptr;

        const bool use_mma =
            (classify_dual_quant(l.gate.t->type) != DualQuantKind::Unsupported && l.gate.t->type == l.up.t->type) ||
            (classify_dual_quant(l.down.t->type) != DualQuantKind::Unsupported);
        if (use_mma) {
            build_dual_buckets<<<1, total, 0, stream>>>(ids_dev, count, max_tiles, total, dual_cursors.ptr, dual_tiles.ptr);
            scatter_dual_jobs<<<(count + 255) / 256, 256, 0, stream>>>(ids_dev, count, total, dual_cursors.ptr, dual_sorted_jobs.ptr);
        }
        if (seed_now) {
            plan_trailing_seed_gpu<<<1, total, 0, stream>>>(
                l.cache, l.dual_map.ptr, cap_l, ids_dev, rows, top, total,
                l.seed_copies.ptr, l.seed_count.ptr, l.seed_votes.ptr);
        }

        if (!is_dyn) {
            launch_dual_gate_up(l, RingSegs{}, RingSegs{}, 0, cap_l, cap_l,
                                x_q8, ids_dev, rows, max_tiles, stream);
            launch_dual_down(l, RingSegs{}, 0, cap_l, cap_l, true,
                             ids_dev, weights_dev, rows, max_tiles, output, stream);
            gpu_jobs += size_t(count);
            return;
        }

        if (mapped_zero_ring) {
            const auto *g_host = l.gate.bank().host;
            const auto *u_host = l.up.bank().host;
            const auto *d_host = l.down.bank().host;
            launch_dual_gate_up(l, single_ring_segment(reinterpret_cast<const char *>(g_host), total),
                                single_ring_segment(reinterpret_cast<const char *>(u_host), total),
                                0, cap_l + total, cap_l,
                                x_q8, ids_dev, rows, max_tiles, stream);
            if (seed_now) {
                copy_seeded_pair_d2d<<<26, 256, 0, stream>>>(
                    l.seed_copies.ptr, l.seed_count.ptr, 0, total,
                    g_host, reinterpret_cast<uint4 *>(l.gate.gpu.ptr), l.gate.t->nb[2] / sizeof(uint4),
                    u_host, reinterpret_cast<uint4 *>(l.up.gpu.ptr),   l.up.t->nb[2] / sizeof(uint4));
            }
            launch_dual_down(l, single_ring_segment(reinterpret_cast<const char *>(d_host), total),
                             0, cap_l + total, cap_l, true,
                             ids_dev, weights_dev, rows, max_tiles, output, stream);
            if (seed_now) {
                copy_seeded_single_d2d<<<26, 256, 0, stream>>>(
                    l.seed_copies.ptr, l.seed_count.ptr, 0, total,
                    d_host, reinterpret_cast<uint4 *>(l.down.gpu.ptr), l.down.t->nb[2] / sizeof(uint4));
                commit_trailing_seed_gpu<<<1, total, 0, stream>>>(
                    l.cache, l.seed_copies.ptr, l.seed_count.ptr, l.seed_votes.ptr);
                dual_seeded_any = true;
            }
            gpu_jobs += size_t(count);
            return;
        }

        const int uncached_n = total - cap_l;
        const bool ping_pong = (ring_banks == 2 && l.dyn_ord >= 0 &&
                                l.ring_cap[0] >= uncached_n && l.ring_cap[1] >= uncached_n);
        const int bank = ping_pong ? (l.dyn_ord & 1) : 0;
        const int bcap = l.ring_cap[bank];
        if (uncached_n > 0 && bcap <= 0) throw std::runtime_error("Expert ring has no room for this layer");
        const int num_subs = uncached_n > 0 ? (uncached_n + bcap - 1) / bcap : 1;
        const bool grouped = (num_subs == 1 && prefill_group_chunks > 1);
        const int g_idx = grouped ? prefill_group_chunk_idx : 0;
        const bool first_in_layer = !grouped || (g_idx == 0);
        const bool last_in_layer  = !grouped || (g_idx + 1 == prefill_group_chunks);
        if (grouped) prefill_group_chunk_idx = last_in_layer ? 0 : (g_idx + 1);

        for (int sub = 0; sub < num_subs; ++sub) {
            const auto cur_sl = make_ring_slice(w.index, sub, bank);
            RingSlice nxt_sl{-1, -1, 0, 0};
            if (ping_pong) {
                const int nd1 = next_dynamic_layer(w.index);
                const int nd2 = nd1 >= 0 ? next_dynamic_layer(nd1) : -1;
                if (nd2 >= 0) nxt_sl = make_ring_slice(nd2, 0, bank);
            } else {
                nxt_sl = next_ring_slice(w.index, sub, 0);
            }
            const int loc_lo = (sub == 0) ? 0 : (cap_l + cur_sl.rank_lo);
            const int loc_hi = cap_l + cur_sl.rank_hi;
            const int ring_loc_base = cap_l + cur_sl.rank_lo;

            if (first_in_layer) {
                require_cuda(cudaStreamWaitEvent(stream, ring_ready[bank][0], 0));
                require_cuda(cudaStreamWaitEvent(stream, ring_ready[bank][1], 0));
            }

            launch_dual_gate_up(l, l.ring_segs[bank][0], l.ring_segs[bank][1],
                                loc_lo, loc_hi, ring_loc_base,
                                x_q8, ids_dev, rows, max_tiles, stream);

            if (seed_now && last_in_layer) {
                copy_seeded_pair_d2d<<<26, 256, 0, stream>>>(
                    l.seed_copies.ptr, l.seed_count.ptr, cur_sl.rank_lo, cur_sl.rank_hi,
                    reinterpret_cast<const uint4 *>(ring_buf[0].ptr),
                    reinterpret_cast<uint4 *>(l.gate.gpu.ptr), l.gate.t->nb[2] / sizeof(uint4),
                    reinterpret_cast<const uint4 *>(ring_buf[1].ptr),
                    reinterpret_cast<uint4 *>(l.up.gpu.ptr),   l.up.t->nb[2] / sizeof(uint4));
            }

            if (last_in_layer) {
                require_cuda(cudaEventRecord(ring_free[bank][0], stream));
                require_cuda(cudaEventRecord(ring_free[bank][1], stream));
                ring_has_consumer[bank][0] = true;
                ring_has_consumer[bank][1] = true;
                if (nxt_sl.layer >= 0) {
                    issue_ring_dma_slice(nxt_sl, 0, bank);
                    issue_ring_dma_slice(nxt_sl, 1, bank);
                }
            }

            if (first_in_layer) {
                require_cuda(cudaStreamWaitEvent(stream, ring_ready[bank][2], 0));
            }

            launch_dual_down(l, l.ring_segs[bank][2],
                             loc_lo, loc_hi, ring_loc_base, sub == 0,
                             ids_dev, weights_dev, rows, max_tiles, output, stream);

            if (seed_now && last_in_layer) {
                copy_seeded_single_d2d<<<26, 256, 0, stream>>>(
                    l.seed_copies.ptr, l.seed_count.ptr, cur_sl.rank_lo, cur_sl.rank_hi,
                    reinterpret_cast<const uint4 *>(ring_buf[2].ptr),
                    reinterpret_cast<uint4 *>(l.down.gpu.ptr), l.down.t->nb[2] / sizeof(uint4));
                if (sub + 1 == num_subs) {
                    commit_trailing_seed_gpu<<<1, total, 0, stream>>>(
                        l.cache, l.seed_copies.ptr, l.seed_count.ptr, l.seed_votes.ptr);
                    dual_seeded_any = true;
                }
            }

            if (last_in_layer) {
                require_cuda(cudaEventRecord(ring_free[bank][2], stream));
                ring_has_consumer[bank][2] = true;
                if (nxt_sl.layer >= 0) {
                    issue_ring_dma_slice(nxt_sl, 2, bank);
                }
            }
        }
        gpu_jobs += size_t(count);
    }
    void prepare() override {
        if (signal.ptr) {
            { std::lock_guard lock(dispatch_mutex); active.store(true); }
            dispatch_cv.notify_one();
        }
    }
    void dispatch() {
#ifdef __linux__
        const long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
        if (nprocs >= 64 && cpu_threads <= int(nprocs / 2)) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(0, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
#endif
        auto &box = *signal.ptr;
        std::atomic_ref<uint32_t> published(box.published), completed(box.completed);
        uint32_t previous = 0;
        std::unique_lock lock(dispatch_mutex);
        for (;;) {
            dispatch_cv.wait(lock, [this] { return active.load() || stopping; });
            if (stopping) return;
            lock.unlock();
            unsigned spins = 0;
            while (active.load(std::memory_order_relaxed)) {
                const auto seq = published.load(std::memory_order_acquire);
                if (seq != previous) {
                    Work task{this, layers[box.layer].get(), box.rows, box.layer};
                    work_cpu(&task);
                    completed.store(seq, std::memory_order_release);
                    previous = seq;
                } else if (++spins % 1024 == 0) {
                    std::this_thread::yield();
                }
            }
            lock.lock();
        }
    }
    bool exports_parts(const Work &w) const {
        return resident && mapped_parts.ptr && w.rows <= 16 && w.layer->dynamic();
    }
    char *quantized_mid(int job) {
        return reinterpret_cast<char *>(cpu_qmid.data()) + size_t(job) * mid_stride;
    }
    static void one(void *context, size_t index) {
        auto &w = *static_cast<Work *>(context);
        auto &self = *w.owner;
        auto &l = *w.layer;
        const auto &batch = self.batches[index / w.tiles];
        const int tile = int(index % w.tiles);
        const int n = batch.count, expert = self.ids.ptr[batch.jobs[0]];
        const void *x[4], *quantized[4];
        float *gate[4], *mid[4], *out[4];
        for (int t = 0; t < n; ++t) {
            const int j = batch.jobs[t];
            x[t] = static_cast<const void *>(self.cpu_x.data() + (j / self.top) * self.x_stride);
            gate[t] = self.cpu_gate.data() + size_t(j) * self.inner;
            mid[t] = self.cpu_mid.data() + size_t(j) * self.inner;
            out[t] = (self.resident && !self.exports_parts(w) ? self.cpu_partial.data() : self.mapped_parts.ptr)
                     + size_t(j) * self.width;
        }
        if (w.phase != Work::Down) {
            const auto qtype = l.down.traits->vec_dot_type;
            const int block = w.phase == Work::GateRows ? 8 : int(ggml_blck_size(qtype));
            const int blocks = self.inner / block;
            const int begin = (blocks * tile / w.tiles) * block;
            const int end = (blocks * (tile + 1) / w.tiles) * block;
            bool fused = l.gate.t->type == l.up.t->type && l.gate.packed && l.up.packed &&
                         l.gate.packed->gate_up(*l.up.packed, expert, n, x, mid, begin, end);
            if (!fused && l.raw.gate_multi) {
                l.raw.gate_multi(l.gate.host_expert(expert), l.up.host_expert(expert), n, x, mid, begin, end);
                fused = true;
            } else if (!fused && l.raw.gate) {
                int t = 0;
                for (; l.raw.pair && t + 1 < n; t += 2)
                    l.raw.pair(l.gate.host_expert(expert), l.up.host_expert(expert), x + t, mid + t, begin, end);
                for (; t < n; ++t)
                    l.raw.gate(l.gate.host_expert(expert), l.up.host_expert(expert), x[t], mid[t], begin, end);
                fused = true;
            }
            if (!fused) {
                l.gate.multiply(expert, n, x, gate, begin, end);
                l.up.multiply(expert, n, x, mid, begin, end);
            }
            for (int t = 0; t < n; ++t) {
                if (!fused)
                    for (int r = begin; r < end; ++r)
                        mid[t][r] *= gate[t][r] / (1.f + std::exp(-gate[t][r]));
                if (w.phase != Work::GateRows) {
                    auto *q = self.quantized_mid(batch.jobs[t]);
                    l.down.quantize(mid[t] + begin, q + ggml_row_size(qtype, begin), end - begin);
                }
            }
        }
        if (w.phase == Work::Gate || w.phase == Work::GateRows) return;
        const int begin = self.width * tile / w.tiles, end = self.width * (tile + 1) / w.tiles;
        for (int t = 0; t < n; ++t)
            quantized[t] = self.quantized_mid(batch.jobs[t]);
        if (!l.down.packed && l.raw.down_multi) {
            l.raw.down_multi(l.down.host_expert(expert), n, quantized, out, begin, end);
        } else if (!l.down.packed && l.raw.down) {
            for (int t = 0; t < n; ++t)
                l.raw.down(l.down.host_expert(expert), quantized[t], out[t], begin, end);
        } else {
            l.down.multiply(expert, n, quantized, out, begin, end);
        }
        for (int t = 0; t < n; ++t) {
            float weight = self.weights.ptr[batch.jobs[t]];
            for (int r = begin; r < end; ++r)
                out[t][r] *= weight;
        }
    }
    struct CpuPipeline {
        Work gate, down;
        int groups, done_target;
        struct alignas(64) Counters {
            std::atomic<int> done{0}, next_down{0};
            std::atomic<int> gate_parts[2]{};
        };
        Counters group[64];
        std::atomic<int> next_gate{0}, unfinished;
        std::atomic<uint64_t> ready{0};
        std::atomic<bool> failed{false};

        CpuPipeline(Work source, int count, int gate_tiles, int down_tiles, bool block32 = false)
            : gate(source), down(source), groups(count),
              done_target(block32 ? gate_tiles : 2), unfinished(count) {
            gate.phase = (!block32 && gate_tiles > 2) ? Work::GateRows : Work::Gate;
            gate.tiles = gate_tiles;
            down.phase = Work::Down;
            down.tiles = down_tiles;
        }
    };
    // Publish a group's intermediate activations as soon as its gate
    // tiles are quantized. The same worker team can start down projections
    // while other experts are still computing gate/up.
    static void run_pipeline_worker(void *context, size_t) {
        auto &p = *static_cast<CpuPipeline *>(context);
        const int gates = p.groups * p.gate.tiles;
        try {
            while (!p.failed.load(std::memory_order_relaxed)) {
                const auto mask = p.ready.load(std::memory_order_acquire);
                if (mask) {
                    const int g = std::countr_zero(mask);
                    const int tile = p.group[g].next_down.fetch_add(1, std::memory_order_relaxed);
                    if (tile + 1 >= p.down.tiles)
                        p.ready.fetch_and(~(uint64_t(1) << g), std::memory_order_acq_rel);
                    if (tile < p.down.tiles) one(&p.down, g * p.down.tiles + tile);
                    continue;
                }
                if (p.next_gate.load(std::memory_order_relaxed) < gates) {
                    const int tile = p.next_gate.fetch_add(1, std::memory_order_relaxed);
                    if (tile >= gates) continue;
                    one(&p.gate, tile);
                    const int g = tile / p.gate.tiles;
                    if (p.gate.phase == Work::GateRows) {
                        const int per_block = p.gate.tiles / 2;
                        const int part = (tile % p.gate.tiles) / per_block;
                        if (p.group[g].gate_parts[part].fetch_add(1, std::memory_order_acq_rel) + 1 != per_block)
                            continue;
                        auto &owner = *p.gate.owner;
                        const auto &batch = owner.batches[g];
                        const auto &down = p.gate.layer->down;
                        for (int j = 0; j < batch.count; ++j) {
                            const int index = batch.jobs[j];
                            down.quantize(owner.cpu_mid.data() + size_t(index) * owner.inner + part * 256,
                                          owner.quantized_mid(index) + ggml_row_size(down.traits->vec_dot_type, part * 256), 256);
                        }
                    }
                    if (p.group[g].done.fetch_add(1, std::memory_order_acq_rel) + 1 == p.done_target) {
                        p.ready.fetch_or(uint64_t(1) << g, std::memory_order_release);
                        p.unfinished.fetch_sub(1, std::memory_order_release);
                    }
                } else if (!p.unfinished.load(std::memory_order_acquire)) {
                    if (!p.ready.load(std::memory_order_acquire)) return;
                } else {
                    std::this_thread::yield();
                }
            }
        } catch (...) {
            p.failed.store(true);
            throw;
        }
    }
    static void CUDART_CB work_cpu(void *data) noexcept {
        auto &w = *static_cast<Work *>(data);
        auto &s = *w.owner;
        try {
            const bool time_cpu = s.tune_ctrl.ptr && s.shadow_tune_ctrl.sample_timings && w.rows <= kTuneMaxRows;
            const auto cpu_t0 = time_cpu ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            s.jobs.clear();
            s.batches.clear();
            std::fill(s.pending.begin(), s.pending.end(), -1);
            const int rows = std::min(w.rows, s.live.load(std::memory_order_acquire));
            for (int i = 0; i < rows; ++i) {
                bool pack = false;
                for (int k = 0; k < s.top; ++k) {
                    int j = i * s.top + k, e = s.ids.ptr[j];
                    if (w.layer->dynamic() && e < 0) continue;
                    if (e < 0 || e >= s.total)
                        throw std::runtime_error("Invalid routed expert");
                    if (w.layer->dynamic() || w.layer->lookup[e] < 0) {
                        s.jobs.push_back(j);
                        int &slot = s.pending[e];
                        if (slot < 0) {
                            slot = int(s.batches.size());
                            s.batches.push_back({});
                        }
                        auto &batch = s.batches[slot];
                        batch.jobs[batch.count++] = j;
                        if (batch.count == 4)
                            slot = -1;
                        pack = true;
                    }
                }
                if (pack)
                    w.layer->gate.quantize(s.input.ptr + size_t(i) * s.width, s.cpu_x.data() + i * s.x_stride,
                                           s.width);
            }
            s.cpu_jobs += s.jobs.size();
            s.gpu_jobs += size_t(rows) * s.top - s.jobs.size();
            std::sort(s.batches.begin(), s.batches.end(),
                      [](const Batch &a, const Batch &b) { return a.count > b.count; });
            const int groups = int(s.batches.size());
            const int qblck = int(ggml_blck_size(w.layer->down.traits->vec_dot_type));
            if (groups && s.pipeline_min_groups && groups >= s.pipeline_min_groups && groups <= 32 && w.rows <= 8 &&
                s.inner == 512 && qblck == 256) {
                const int tiles = s.pipeline_gate_tiles;
                CpuPipeline pipeline(w, groups, tiles, std::max(4, tiles), false);
                s.pool.run(std::min(s.cpu_threads, tiles * groups), run_pipeline_worker, &pipeline);
            } else if (groups && s.pipeline_min_groups && groups >= s.pipeline_min_groups && groups <= 64 && w.rows <= 16 &&
                       qblck == 32 && (s.inner % 32) == 0) {
                const int blocks = s.inner / 32;
                const int gtiles = std::clamp(std::max(2, s.cpu_threads / std::max(1, groups)), 1, blocks);
                const int dtiles = std::clamp(std::max(4, s.cpu_threads / std::max(1, groups)), 1, s.width / 32);
                CpuPipeline pipeline(w, groups, gtiles, dtiles, true);
                s.pool.run(std::min(s.cpu_threads, std::max(gtiles, dtiles) * groups), run_pipeline_worker, &pipeline);
            } else if (groups > 0 && groups <= s.cpu_threads / 2 && w.rows <= 16) {
                Work part = w;
                const int tiles = s.cpu_threads / groups;
                const int blocks = s.inner / int(ggml_blck_size(w.layer->down.traits->vec_dot_type));
                part.phase = Work::Gate;
                part.tiles = std::min(tiles, blocks);
                s.pool.run(groups * part.tiles, one, &part);
                part.phase = Work::Down;
                part.tiles = std::min(tiles, s.width);
                s.pool.run(groups * part.tiles, one, &part);
            } else {
                s.pool.run(groups, one, &w);
            }
            auto record_cpu_time = [&]() {
                if (!time_cpu) return;
                const auto cpu_t1 = std::chrono::steady_clock::now();
                const int slot = s.shadow_tune_ctrl.round_slot;
                const int nl = s.shadow_tune_ctrl.n_layers;
                if (slot >= 0 && slot < kTuneRingSlots && w.index >= 0 && w.index < nl) {
                    auto &rec = s.tune_ring.ptr[size_t(slot) * size_t(nl) + size_t(w.index)];
                    rec.cpu_jobs_executed = int32_t(s.jobs.size());
                    rec.cpu_exec_ns = uint64_t(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(cpu_t1 - cpu_t0).count());
                }
            };
            if (!s.resident) {
                *s.live_result.ptr = rows;
                record_cpu_time();
                return;
            }
            if (s.exports_parts(w)) {
                record_cpu_time();
                return;
            }
            std::fill_n(s.host_sum.ptr, size_t(w.rows) * s.width, 0.f);
            for (int job : s.jobs) {
                float *dst = s.host_sum.ptr + size_t(job / s.top) * s.width;
                const float *src = s.cpu_partial.data() + size_t(job) * s.width;
                for (int j = 0; j < s.width; ++j)
                    dst[j] += src[j];
            }
            record_cpu_time();
        } catch (...) {
            s.failed.store(true);
        }
    }
    void plan_cache(Layer &l, const int *routes, int rows, bool prediction, cudaStream_t stream,
                    const float *raw = nullptr, int raw_stride = 256) {
        const int cpu = rows <= 8 ? cpu_cap : 0;
        const size_t shared = 4 * size_t(total) * sizeof(int);
        plan_expert_copies<<<1, total, shared, stream>>>(l.cache, routes, rows, top, total, prefetch_budget,
                                                         prediction, cpu, raw, raw_stride);
    }
    void load_cache(Layer &l, cudaStream_t stream, bool predicted = false) {
        const int copy_blocks = predicted ? prefetch_blocks : demand_blocks;
        if (mixed_iq_cache)
            stream_expert_copies<4><<<copy_blocks, 256, 0, stream>>>(l.cache, l.gate.bank(), l.up.bank(), l.down.bank(), predicted);
        else
            load_expert_copies<<<copy_blocks, 256, 0, stream>>>(l.cache, l.gate.bank(), l.up.bank(), l.down.bank(), predicted);
    }
    bool has_iq2(const Work &w) const {
        const auto &l = *w.layer;
        return iq_scratch.ptr && w.rows <= IqExpertKernel::max_rows &&
            l.gate.t->type == GGML_TYPE_IQ2_S && l.up.t->type == GGML_TYPE_IQ2_S &&
            (l.down.t->type == GGML_TYPE_IQ4_XS || l.down.t->type == GGML_TYPE_IQ3_S);
    }
    bool parallel_mixed(const Work &w) const {
        if (!mixed_iq_cache || !resident_branch.stream || w.rows > 8) return false;
        const auto gate = w.layer->gate.t->type, down = w.layer->down.t->type;
        if (iq_scratch.ptr && gate == w.layer->up.t->type &&
            (gate == GGML_TYPE_IQ3_XXS || gate == GGML_TYPE_IQ3_S || gate == GGML_TYPE_IQ4_XS) &&
            (down == GGML_TYPE_IQ3_S || down == GGML_TYPE_IQ4_XS ||
             down == GGML_TYPE_Q6_K || down == GGML_TYPE_Q4_K))
            return true;
        if (resident_ids.ptr && top == 10 && inner == 640 && (width % 8) == 0 &&
            gate == w.layer->up.t->type &&
            (gate == GGML_TYPE_Q4_K || gate == GGML_TYPE_Q5_K) &&
            (down == GGML_TYPE_Q5_1 || down == GGML_TYPE_Q8_0))
            return true;
        return false;
    }
    void publish(Work &w, const float *x, const int *routes, const float *gates, cudaStream_t stream) {
        auto &l = *w.layer;
        publish_cpu_routes<<<1, 256, 0, stream>>>(signal.alias, w.index, w.rows, width, top,
            x, routes, gates, l.map.ptr, l.dynamic(), input.alias, ids.alias, weights.alias,
            resident_ids.ptr, needs_cpu.ptr, w.rows <= 4 ? route_groups.ptr : nullptr,
            resident_weights.ptr, l.dynamic() ? gpu_tune_control() : nullptr,
            l.dynamic() ? tune_ring.alias : nullptr);
    }
    static void stage_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &w = *static_cast<Work *>(opaque);
        auto &s = *w.owner;
        auto &l = *w.layer;
        auto *routes = static_cast<const int *>(t->src[1]->data);
        if (t->op_params[7] & WaitForProducer)
            require_cuda(cudaStreamWaitEvent(stream, l.ready, 0));
        s.plan_cache(l, routes, w.rows, false, stream);
        s.publish(w, static_cast<const float *>(t->src[0]->data), routes,
                  static_cast<const float *>(t->src[2]->data), stream);
        require_cuda(cudaEventRecord(s.demand.ready, stream));
        require_cuda(cudaStreamWaitEvent(s.demand.stream, s.demand.ready, 0));
        s.load_cache(l, s.demand.stream);
        require_cuda(cudaEventRecord(s.demand.done, s.demand.stream));
    }
    static void start_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &w = *static_cast<Work *>(opaque);
        auto &s = *w.owner;
        auto &l = *w.layer;
        const int rows = w.rows, count = rows * s.top;
        const auto *x = static_cast<const float *>(t->src[0]->data);
        const auto *ids = static_cast<const int *>(t->src[1]->data);
        const auto *weights = static_cast<const float *>(t->src[2]->data);
        auto *output = static_cast<float *>(t->data);
        if (w.index == 0) {
            cudaStreamCaptureStatus status;
            require_cuda(cudaStreamIsCapturing(stream, &status));
            s.captures += status == cudaStreamCaptureStatusActive;
        }
        if (s.dual_chunk_active && (rows >= kDualMinPrefillRows || s.prefill_group_chunks > 1)) {
            w.used_dual = true;
            const auto *ext_q8 = t->src[5] ? static_cast<const block_q8_1 *>(t->src[5]->data) : nullptr;
            s.run_dual_prefill_layer(w, x, ids, weights, output, ext_q8, stream);
            return;
        }
        w.used_dual = false;
        const bool full_res = !l.dynamic() && int(l.contents.size()) == s.total;
        w.full_resident = full_res;
        if (t->op_params[7] & WaitForProducer)
            require_cuda(cudaStreamWaitEvent(stream, l.ready, 0));
        const bool staged = t->src[4] != nullptr;
        if (!staged && l.dynamic()) s.plan_cache(l, ids, rows, false, stream);
        // Capture both branches in the same graph. The main stream can execute
        // the resident and shared experts while PCIe and the CPU pool are busy.
        auto copy = s.branch.stream;
        // The GGML allocator can reuse the route tensors immediately after this
        // node. Finish reading them on its stream before releasing that storage.
        int elements = rows * s.width;
        if (full_res) {
            if (!l.identity_map && s.resident_ids.ptr) {
                map_resident_ids<<<(count + 255) / 256, 256, 0, stream>>>(ids, l.map.ptr, s.resident_ids.ptr, count);
                require_cuda(cudaPeekAtLastError());
            }
        } else if (!staged && s.signal.ptr && rows <= 16) {
            s.publish(w, x, ids, weights, stream);
        } else if (!staged) {
            export_routes<<<(std::max(elements, count) + 255) / 256, 256, 0, stream>>>(
                x, ids, weights, s.input.alias, s.ids.alias, s.weights.alias, elements, count,
                l.map.ptr, l.dynamic(), s.resident_ids.ptr);
            require_cuda(cudaPeekAtLastError());
            require_cuda(cudaEventRecord(s.branch.ready, stream));
            require_cuda(cudaStreamWaitEvent(copy, s.branch.ready, 0));
            require_cuda(cudaLaunchHostFunc(copy, work_cpu, opaque));
            if (s.resident)
                require_cuda(cudaMemcpyAsync(s.device_sum.ptr, s.host_sum.ptr,
                                             size_t(rows) * s.width * sizeof(float), cudaMemcpyHostToDevice,
                                             copy));
            require_cuda(cudaEventRecord(s.branch.done, copy));
        }
        const int *active_ids = (full_res && l.identity_map) ? ids : s.resident_ids.ptr;
        const bool packed_iq2 = s.has_iq2(w);
        const bool branch_demand = s.mixed_iq_cache && s.demand.stream && s.resident_branch.stream &&
                                   (packed_iq2 || s.parallel_mixed(w)) && rows <= 8 && l.dynamic();
        if (!staged && l.dynamic()) {
            if (branch_demand) {
                require_cuda(cudaEventRecord(s.demand.ready, stream));
                require_cuda(cudaStreamWaitEvent(s.demand.stream, s.demand.ready, 0));
                s.load_cache(l, s.demand.stream);
                require_cuda(cudaEventRecord(s.demand.done, s.demand.stream));
            } else {
                s.load_cache(l, stream);
            }
        }
        if (t->src[3]) {
            auto &next = *s.layers[w.index + 1];
            const bool raw = t->src[3]->type == GGML_TYPE_F32;
            const int raw_stride = raw ? int(t->src[3]->nb[1] / sizeof(float)) : 256;
            s.plan_cache(next, raw ? nullptr : static_cast<const int *>(t->src[3]->data), rows, true, stream,
                         raw ? static_cast<const float *>(t->src[3]->data) : nullptr, raw_stride);
            require_cuda(cudaEventRecord(s.transfer.ready, stream));
            require_cuda(cudaStreamWaitEvent(s.transfer.stream, s.transfer.ready, 0));
            s.load_cache(next, s.transfer.stream, true);
            require_cuda(cudaEventRecord(next.ready, s.transfer.stream));
        }
        if (staged && !branch_demand) require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
        if (s.resident) {
            if (packed_iq2) {
                const bool concurrent = s.resident_branch.stream && rows <= 8;
                cudaStream_t expert_stream = stream;
                if (concurrent) {
                    // All GGML inputs can be released when this node returns.
                    // Keep the quantized activation and routing weights alive
                    // until the shared and routed branches join.
                    require_cuda(prepare_iq_input(x, s.gpu_x.ptr, elements, stream));
                    require_cuda(cudaEventRecord(s.resident_branch.ready, stream));
                    expert_stream = s.resident_branch.stream;
                    require_cuda(cudaStreamWaitEvent(expert_stream, s.resident_branch.ready, 0));
                    // Only the routed branch reads the destination cache slots.
                    // The shared FFN remains independent of the demand transfer.
                    if (branch_demand) require_cuda(cudaStreamWaitEvent(expert_stream, s.demand.done, 0));
                }
                IqExpertWeights iq{l.gate.gpu.ptr, l.up.gpu.ptr, l.down.gpu.ptr, l.down.t->type == GGML_TYPE_IQ4_XS};
                IqExpertFill fill{rows <= 4 ? s.route_groups.ptr : nullptr, s.async_gate, s.fuse_gate_q8};
                require_cuda(run_iq_experts(iq, x, active_ids, concurrent ? s.resident_weights.ptr : weights,
                                            rows, output, s.iq_scratch.ptr, iq_expert_scratch_bytes(rows),
                                            expert_stream, nullptr, concurrent ? s.gpu_x.ptr : nullptr, true, fill));
                if (concurrent) require_cuda(cudaEventRecord(s.resident_branch.done, expert_stream));
                return;
            }
            const auto *ext_q8 = t->src[5] ? static_cast<const block_q8_1 *>(t->src[5]->data) : nullptr;
            if (!ext_q8)
                pack_rows<<<dim3((s.width + 127) / 128, rows), 128, 0, stream>>>(x, s.gpu_x.ptr, s.width,
                                                                                 nullptr, nullptr);
            const block_q8_1 *x_q8 = ext_q8 ? ext_q8 : s.gpu_x.ptr;
            const bool parallel = s.parallel_mixed(w);
            const bool split_hit_miss = parallel && branch_demand && l.dynamic() &&
                active_ids && rows <= 8 && s.top == 10 &&
                l.gate.t->type == GGML_TYPE_Q4_K && l.up.t->type == GGML_TYPE_Q4_K &&
                (s.inner % 32) == 0 && (s.width % 256) == 0 && s.inner <= 1024 && (s.width % 8) == 0 &&
                (l.down.t->type == GGML_TYPE_Q5_1 || l.down.t->type == GGML_TYPE_Q8_0);
            if (parallel) {
                require_cuda(cudaEventRecord(s.resident_branch.ready, stream));
                stream = s.resident_branch.stream;
                require_cuda(cudaStreamWaitEvent(stream, s.resident_branch.ready, 0));
                if (branch_demand && !split_hit_miss) require_cuda(cudaStreamWaitEvent(stream,
                    s.demand.done, 0));
                weights = s.resident_weights.ptr;
            }
            if (split_hit_miss) {
                const int max_r = std::max(1, 64 / s.top);
                const bool use_tile16 = (s.width % 16) == 0;
                const dim3 down_grid(s.width / (use_tile16 ? 16 : 8), rows);
                const bool is_q8_down = (l.down.t->type == GGML_TYPE_Q8_0);
                // Phase 1: compute ALL already-resident cache hits IMMEDIATELY, overlapped
                // 100% with demand.stream PCIe copies, CPU AVX-512 VNNI workers, and Shared FFN.
                for (int first = 0; first < rows; first += max_r) {
                    const int r_cnt = std::min(max_r, rows - first);
                    const int job = first * s.top;
                    const size_t x_smem = (s.width / 32 <= 80) ? size_t(r_cnt) * (s.width / 32) * sizeof(block_q8_1) : 0;
                    cached_q4k_gate_q8<<<dim3(s.inner / 32, r_cnt * s.top), 256, x_smem, stream>>>(
                        l.gate.view(), l.up.view(), x_q8 + size_t(first) * (s.width / 32),
                        active_ids + job, r_cnt * s.top, s.top,
                        s.gpu_mid.ptr + size_t(job) * (s.inner / 32),
                        l.cache.copies, l.cache.count, 1);
                }
                if (use_tile16) {
                    if (is_q8_down)
                        down_fused_b32<10, 16, true><<<down_grid, 10 * 32, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                            l.cache.copies, l.cache.count, 1);
                    else
                        down_fused_b32<10, 16, false><<<down_grid, 10 * 32, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                            l.cache.copies, l.cache.count, 1);
                } else if (is_q8_down)
                    down_fused_b32<10, 8, true><<<down_grid, 10 * 32, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                        l.cache.copies, l.cache.count, 1);
                else
                    down_fused_b32<10, 8, false><<<down_grid, 10 * 32, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                        l.cache.copies, l.cache.count, 1);
                // Wait for demand.stream copies, then compute ONLY the newly-promoted miss experts.
                require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
                for (int first = 0; first < rows; first += max_r) {
                    const int r_cnt = std::min(max_r, rows - first);
                    const int job = first * s.top;
                    const size_t x_smem = (s.width / 32 <= 80) ? size_t(r_cnt) * (s.width / 32) * sizeof(block_q8_1) : 0;
                    cached_q4k_gate_q8<<<dim3(s.inner / 32, r_cnt * s.top), 256, x_smem, stream>>>(
                        l.gate.view(), l.up.view(), x_q8 + size_t(first) * (s.width / 32),
                        active_ids + job, r_cnt * s.top, s.top,
                        s.gpu_mid.ptr + size_t(job) * (s.inner / 32),
                        l.cache.copies, l.cache.count, 2);
                }
                if (use_tile16) {
                    if (is_q8_down)
                        down_fused_b32<10, 16, true><<<down_grid, 10 * 32, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                            l.cache.copies, l.cache.count, 2);
                    else
                        down_fused_b32<10, 16, false><<<down_grid, 10 * 32, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                            l.cache.copies, l.cache.count, 2);
                } else if (is_q8_down)
                    down_fused_b32<10, 8, true><<<down_grid, 10 * 32, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                        l.cache.copies, l.cache.count, 2);
                else
                    down_fused_b32<10, 8, false><<<down_grid, 10 * 32, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, active_ids, weights, output,
                        l.cache.copies, l.cache.count, 2);
                require_cuda(cudaPeekAtLastError());
                require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                return;
            }
            const auto gate_type = l.gate.t->type;
            // The graph preparation step chose four- or eight-row weight reuse.
            // Runtime replay only reads that stable choice.
            const bool cached_shape = s.mixed_iq_cache && s.iq_scratch.ptr && rows <= 8;
            IqExpertFill fill{rows <= 4 && s.signal.ptr ? s.route_groups.ptr : nullptr, s.async_gate, false};
            bool packed_mid = false;
            if (cached_shape && gate_type == l.up.t->type &&
                (gate_type == GGML_TYPE_IQ2_S || gate_type == GGML_TYPE_IQ3_S ||
                 gate_type == GGML_TYPE_IQ3_XXS || gate_type == GGML_TYPE_IQ4_XS)) {
                const auto format = gate_type == GGML_TYPE_IQ2_S ? IqGateFormat::iq2_s :
                    gate_type == GGML_TYPE_IQ3_S ? IqGateFormat::iq3_s :
                    gate_type == GGML_TYPE_IQ4_XS ? IqGateFormat::iq4_xs : IqGateFormat::iq3_xxs;
                packed_mid = true;
                const int gate_rows = w.gate_rows;
                for (int first = 0; first < rows; first += gate_rows) {
                    const int job = first * s.top;
                    require_cuda(run_cached_gate(format, l.gate.gpu.ptr, l.up.gpu.ptr, x_q8 + first * (s.width / 32),
                                                 active_ids + job, std::min(gate_rows, rows - first),
                                                 s.mid.ptr + job * s.inner, stream,
                                                 s.gpu_mid.ptr + job * (s.inner / 32), fill));
                }
            } else if (active_ids && rows <= 8 && gate_type == GGML_TYPE_Q4_K &&
                       l.up.t->type == GGML_TYPE_Q4_K && (s.inner % 32) == 0 && (s.width % 256) == 0) {
                packed_mid = true;
                const int max_r = std::max(1, 64 / s.top);
                for (int first = 0; first < rows; first += max_r) {
                    const int r_cnt = std::min(max_r, rows - first);
                    const int job = first * s.top;
                    const size_t x_smem = (s.width / 32 <= 80) ? size_t(r_cnt) * (s.width / 32) * sizeof(block_q8_1) : 0;
                    cached_q4k_gate_q8<<<dim3(s.inner / 32, r_cnt * s.top), 256, x_smem, stream>>>(
                        l.gate.view(), l.up.view(), x_q8 + size_t(first) * (s.width / 32),
                        active_ids + job, r_cnt * s.top, s.top,
                        s.gpu_mid.ptr + size_t(job) * (s.inner / 32));
                }
            } else {
                gpu_gate_up<<<dim3((s.inner + 3) / 4, count), 128, 0, stream>>>(
                    l.gate.view(), l.up.view(), x_q8,
                    parallel ? active_ids : ids, s.top,
                    parallel ? nullptr : l.map.ptr, s.mid.ptr);
            }
            if (!packed_mid)
                pack_rows<<<dim3((s.inner + 127) / 128, count), 128, 0, stream>>>(
                    s.mid.ptr, s.gpu_mid.ptr, s.inner,
                    parallel ? active_ids : ids, parallel ? nullptr : l.map.ptr);
            if (branch_demand && !parallel)
                require_cuda(cudaStreamWaitEvent(stream, s.demand.done, 0));
            const int *down_ids = active_ids;
            if (cached_shape && (l.down.t->type == GGML_TYPE_IQ3_S || l.down.t->type == GGML_TYPE_IQ4_XS)) {
                // Sparse resident caches seldom amortize the route checks and
                // partial merge. Keep their single-launch reference path.
                if (rows >= 5 && int(l.contents.size()) * 2 >= s.total && s.partial_rows >= rows)
                    require_cuda(run_auto_down(l.down.t->type == GGML_TYPE_IQ4_XS, l.down.gpu.ptr, s.gpu_mid.ptr,
                                                 down_ids, weights, rows, output, s.partial.ptr, stream));
                else require_cuda(run_cached_down(l.down.t->type == GGML_TYPE_IQ4_XS, l.down.gpu.ptr, s.gpu_mid.ptr,
                                                  down_ids, weights, rows, output, stream));
                if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                return;
            }
            if (s.mixed_iq_cache && down_ids && rows <= 8 && s.top == 10 &&
                s.inner <= 1024 && (s.inner % 32) == 0 && (s.width % 8) == 0 &&
                (l.down.t->type == GGML_TYPE_Q5_1 || l.down.t->type == GGML_TYPE_Q8_0)) {
                const dim3 grid(s.width / 8, rows);
                if (l.down.t->type == GGML_TYPE_Q5_1)
                    down_fused_b32<10, 8, false><<<grid, 10 * 32, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                else
                    down_fused_b32<10, 8, true><<<grid, 10 * 32, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                require_cuda(cudaPeekAtLastError());
                if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                return;
            }
            if (s.mixed_iq_cache && down_ids && rows <= 8 && s.top == 8 && s.width % 4 == 0) {
                const dim3 grid(s.width / 4, rows);
                if (l.down.t->type == GGML_TYPE_Q6_K) {
                    down_eight<QI6_K, 1, vec_dot_q6_K_q8_1><<<grid, 256, 0, stream>>>(
                        l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                    require_cuda(cudaPeekAtLastError());
                    if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                    return;
                }
                if (l.down.t->type == GGML_TYPE_Q4_K) {
                    if (s.inner == 512 && s.width % 8 == 0)
                        down_q4_k_eight<<<dim3(s.width / 8, rows), 256, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                    else
                        down_eight<QI4_K, 2, vec_dot_q4_K_q8_1><<<grid, 256, 0, stream>>>(
                            l.down.view(), s.gpu_mid.ptr, down_ids, weights, output);
                    require_cuda(cudaPeekAtLastError());
                    if (parallel) require_cuda(cudaEventRecord(s.resident_branch.done, stream));
                    return;
                }
            }
            // Routing and expert placement cover the original batch. The
            // weighted sum for each token is independent, so prefill only
            // needs one tile of routed down-projection results at a time.
            for (int first = 0; first < rows; first += s.partial_rows) {
                const int tile = std::min(s.partial_rows, rows - first);
                const size_t job = size_t(first) * s.top;
                gpu_down<<<dim3((s.width + 3) / 4, tile * s.top), 128, 0, stream>>>(
                    l.down.view(), s.gpu_mid.ptr + job * (s.inner / 32),
                    ids + job, weights + job, l.map.ptr, s.partial.ptr);
                reduce_resident<<<dim3((s.width + 127) / 128, tile), 128, 0, stream>>>(
                    s.partial.ptr, ids + job, l.map.ptr, s.top, s.width,
                    output + size_t(first) * s.width);
            }
            require_cuda(cudaPeekAtLastError());
        }
    }
    static void finish_gpu(Tensor *t, cudaStream_t stream, void *opaque) {
        auto &s = *static_cast<Split *>(opaque);
        int n = int(ggml_nelements(t));
        const auto *routed_work = static_cast<const Work *>(qwenedge_cuda_op(t->src[0]).context);
        if (routed_work && (routed_work->used_dual || routed_work->full_resident)) {
            if (t->src[2]) {
                add_dual_shared_gated<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                    static_cast<const float *>(t->src[0]->data),
                    static_cast<const float *>(t->src[1]->data),
                    static_cast<const float *>(t->src[2]->data),
                    int(t->src[2]->nb[1] / sizeof(float)),
                    static_cast<float *>(t->data), s.width, int(t->ne[1]));
            } else {
                add_dual_shared<<<(n + 255) / 256, 256, 0, stream>>>(
                    static_cast<const float *>(t->src[0]->data),
                    static_cast<const float *>(t->src[1]->data),
                    static_cast<float *>(t->data), n);
            }
            require_cuda(cudaPeekAtLastError());
            return;
        }
        const bool signaled = s.signal.ptr && t->ne[1] <= 16;
        if (signaled)
            wait_for_cpu<<<1, 1, 0, stream>>>(s.signal.alias, s.needs_cpu.ptr);
        else
            require_cuda(cudaStreamWaitEvent(stream, s.branch.done, 0));
        if (s.resident_branch.stream && t->ne[1] <= 8) {
            const auto *work = static_cast<const Work *>(qwenedge_cuda_op(t->src[0]).context);
            if (s.has_iq2(*work) || s.parallel_mixed(*work))
                require_cuda(cudaStreamWaitEvent(stream, s.resident_branch.done, 0));
        }
        if (t->src[0]->src[3] && !(t->src[0]->op_params[7] & JoinAtConsumer)) {
            const auto *work = static_cast<const Work *>(qwenedge_cuda_op(t->src[0]).context);
            require_cuda(cudaStreamWaitEvent(stream, s.layers[work->index + 1]->ready, 0));
        }
        if (!s.resident) {
            join_cpu<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                s.mapped_parts.alias, static_cast<const float *>(t->src[1]->data),
                static_cast<float *>(t->data), s.live_result.alias, s.top, s.width);
            require_cuda(cudaPeekAtLastError());
            return;
        }
        if (signaled && s.mapped_parts.ptr && s.resident_ids.ptr) {
            const auto &work = *static_cast<const Work *>(qwenedge_cuda_op(t->src[0]).context);
            join_mapped_parts<<<dim3((s.width + 127) / 128, t->ne[1]), 128, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data), s.mapped_parts.alias,
                static_cast<const float *>(t->src[1]->data), s.resident_ids.ptr, s.needs_cpu.ptr,
                s.signal.alias, s.width, s.top, static_cast<float *>(t->data),
                t->src[2] ? static_cast<const float *>(t->src[2]->data) : nullptr,
                t->src[2] ? int(t->src[2]->nb[1] / sizeof(float)) : 0,
                work.rows <= 4 ? work.layer->cache.latency : nullptr, work.layer->cache.trial,
                (work.rows <= kTuneMaxRows && work.layer->dynamic()) ? s.gpu_tune_control() : nullptr,
                (work.rows <= kTuneMaxRows && work.layer->dynamic()) ? s.tune_ring.alias : nullptr,
                work.index);
            require_cuda(cudaPeekAtLastError());
            return;
        }
        const bool track_join = routed_work && routed_work->rows <= kTuneMaxRows && routed_work->layer->dynamic();
        join_results<<<(n + 255) / 256, 256, 0, stream>>>(
            s.resident ? static_cast<const float *>(t->src[0]->data) : nullptr,
            signaled ? s.host_sum.alias : s.device_sum.ptr,
            static_cast<const float *>(t->src[1]->data), static_cast<float *>(t->data), n,
            signaled ? s.needs_cpu.ptr : nullptr,
            track_join ? s.gpu_tune_control() : nullptr,
            track_join ? s.tune_ring.alias : nullptr,
            track_join ? routed_work->index : -1);
        require_cuda(cudaPeekAtLastError());
    }
    static void misplaced(Tensor *, int, int, void *) {
        throw std::runtime_error("Expert node scheduled on wrong device");
    }
    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight) override {
        return begin_predicted(c, i, x, expert, weight, nullptr, nullptr);
    }
    bool predicts(int i) const override {
        return (prefetch_budget > 0 || tunable_graph) && layers.at(i)->dynamic();
    }
    bool ranks_predictions(int rows) const override {
        return mixed_iq_cache && (total == 256 || total == 512) && top <= 16 && rows <= 8;
    }
    static Tensor *ensure_cont(ggml_context *c, Tensor *t) {
        return !t || ggml_is_contiguous(t) ? t : ggml_cont(c, t);
    }
    static Tensor *ensure_prediction(ggml_context *c, Tensor *t) {
        if (!t) return nullptr;
        if (t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0)
            return t;
        return ensure_cont(c, t);
    }
    void prepare_kernels(ggml_cgraph *graph) override {
        if (!mixed_iq_cache || !resident || !iq_scratch.ptr ||
            !IqExpertKernel::supports_weights(width, inner, top)) return;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto op = qwenedge_cuda_op(ggml_graph_node(graph, i));
            if (op.launch != start_gpu) continue;
            auto &w = *static_cast<Work *>(op.context);
            if (w.owner != this || w.rows < 5 || w.rows > 8 || has_iq2(w)) continue;
            const auto type = w.layer->gate.t->type;
            if (type != w.layer->up.t->type) continue;
            IqGateFormat format;
            switch (type) {
            case GGML_TYPE_IQ2_S: format = IqGateFormat::iq2_s; break;
            case GGML_TYPE_IQ3_S: format = IqGateFormat::iq3_s; break;
            case GGML_TYPE_IQ3_XXS: format = IqGateFormat::iq3_xxs; break;
            case GGML_TYPE_IQ4_XS: format = IqGateFormat::iq4_xs; break;
            default: continue;
            }
            w.gate_rows = choose_cached_gate_rows(format, w.rows, async_gate,
                w.layer->gate.gpu.ptr, w.layer->up.gpu.ptr, int(w.layer->contents.size()));
        }
    }
    void link_prefetches(ggml_cgraph *graph) override {
        // In a single GPU graph the next layer's attention is independent of its
        // expert transfers. Both ends of the stream fork remain in this capture.
        std::vector<Tensor *> producer(layers.size());
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto *node = ggml_graph_node(graph, i);
            auto op = qwenedge_cuda_op(node);
            if (op.launch != start_gpu) continue;
            auto *work = static_cast<Work *>(op.context);
            if (auto *previous = producer[work->index]) {
                previous->op_params[7] |= JoinAtConsumer;
                auto *consumer = node->src[4] ? node->src[4] : node;
                consumer->op_params[7] |= WaitForProducer;
                producer[work->index] = nullptr;
            }
            if (node->src[3]) producer.at(work->index + 1) = node;
        }
    }
    Tensor *stage(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight) override {
        const int rows = int(x->ne[1]);
        if (!early_demand || !demand.stream || rows > 8 || !layers.at(i)->dynamic()) return nullptr;
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[]{ensure_cont(c, x), ensure_cont(c, expert), ensure_cont(c, weight)};
        auto *t = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, misplaced, 1, nullptr);
        qwenedge_cuda_attach(t, stage_gpu, &w);
        return t;
    }
    Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *expert, Tensor *weight,
                            Tensor *prediction, Tensor *staged, Tensor *packed_x = nullptr) override {
        int rows = int(x->ne[1]);
        auto &w = work.try_emplace({i, rows}, Work{this, layers.at(i).get(), rows, i}).first->second;
        Tensor *args[] = {ensure_cont(c, x), ensure_cont(c, expert), ensure_cont(c, weight),
                          ensure_prediction(c, prediction), staged, ensure_cont(c, packed_x)};
        const int nargs = packed_x ? 6 : staged ? 5 : prediction ? 4 : 3;
        auto *t = ggml_custom_4d(c, GGML_TYPE_F32, width, rows, 1, 1, args, nargs,
                                 misplaced, 1, nullptr);
        // Prefill stages a rolling expert ring and mutates host-side DMA state.
        // Replaying it as a captured graph bypasses that per-chunk work.
        qwenedge_cuda_attach(t, start_gpu, &w, rows < kDualMinPrefillRows);
        return t;
    }
    bool supports_shared_join(int rows) const override {
        return mixed_iq_cache && resident && rows >= 1 && rows <= 16 &&
               ((mapped_parts.ptr && resident_ids.ptr && signal.ptr) || resident == total);
    }
    Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared, Tensor *gate, Tensor *keep_alive = nullptr,
                         Tensor ** = nullptr) override {
        if (gate && (!supports_shared_join(int(routed->ne[1])) || gate->type != GGML_TYPE_F32 ||
                     gate->ne[0] != 1 || gate->ne[1] != routed->ne[1])) {
            shared = ggml_mul(c, shared, ggml_sigmoid(c, ensure_cont(c, gate)));
            gate = nullptr;
        }
        Tensor *args[] = {routed, ensure_cont(c, shared), gate, keep_alive};
        const int nargs = keep_alive ? 4 : gate ? 3 : 2;
        auto *t = ggml_custom_4d(c, GGML_TYPE_F32, width, routed->ne[1], 1, 1, args, nargs, misplaced, 1, nullptr);
        qwenedge_cuda_attach(t, finish_gpu, this, routed->ne[1] < kDualMinPrefillRows);
        return t;
    }
    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override {
        Tensor *gate = nullptr;
        if (supports_shared_join(int(routed->ne[1])) &&
            shared->op == GGML_OP_MUL && ggml_is_contiguous(shared->src[0]) &&
            shared->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(shared->src[1]) == GGML_UNARY_OP_SIGMOID) {
            auto *scalar = shared->src[1]->src[0];
            if (scalar->type == GGML_TYPE_F32 && scalar->ne[0] == 1 && scalar->ne[1] == routed->ne[1]) {
                gate = scalar;
                shared = shared->src[0];
            }
        }
        return finish_gated(c, routed, shared, gate, nullptr);
    }
    bool four_row_router() const override { return router_four; }
    void check() const override {
        active.store(false);
        if (signal.ptr && signal.ptr->timed_out)
            throw std::runtime_error("CPU expert dispatch timed out");
        if (failed.load())
            throw std::runtime_error("CPU expert task failed");
    }
    int resident_slots() const override { return resident; }
    void live_rows(int count) override {
        live.store(count, std::memory_order_release);
        if (signal.ptr) signal.ptr->live_rows = count;
    }
    void stats(qwenedge_result &r) const override {
        r.cpu_assignments = cpu_jobs;
        r.gpu_assignments = gpu_jobs + (signal.ptr ? signal.ptr->all_resident : 0);
        r.captured_passes = captures;
    }
    const TuneControl *gpu_tune_control() const {
        return tune_ctrl.alias;
    }
    void commit_shadow_ctrl(const TuneControl &next) {
        if (!tune_ctrl.ptr) return;
        if (!shadow_tune_valid || std::memcmp(&next, &shadow_tune_ctrl, sizeof(TuneControl)) != 0) {
            shadow_tune_ctrl = next;
            *tune_ctrl.ptr = next;
            // Policy changes happen between completed verification passes.
            shadow_tune_valid = true;
        }
    }
    bool supports_autotune() const override { return tune_ctrl.ptr != nullptr; }
    void set_tuning_policy(int prefetch, int cpu_max, bool fixed_policy, bool tunable) override {
        tunable_graph = tunable;
        if (!tune_ctrl.ptr) return;
        TuneControl next = shadow_tune_ctrl;
        next.prefetch_budget = std::clamp(prefetch, 0, total);
        next.cpu_cap = std::clamp(cpu_max, 0, total);
        next.fixed_policy = fixed_policy ? 1 : 0;
        next.probe_cpu_cap = -1;
        commit_shadow_ctrl(next);
    }
    void get_tuning_policy(int &prefetch, int &cpu_max) const override {
        if (tune_ctrl.ptr) {
            prefetch = shadow_tune_ctrl.prefetch_budget;
            cpu_max = shadow_tune_ctrl.cpu_cap;
        } else {
            prefetch = prefetch_budget;
            cpu_max = cpu_cap;
        }
    }
    void set_cold_policy(int max_cold_rows, int demand_cap) override {
        if (!tune_ctrl.ptr) return;
        TuneControl next = shadow_tune_ctrl;
        next.max_cpu_cold_rows = std::clamp(max_cold_rows, 1, 2);
        next.demand_load_cap = std::max(0, demand_cap);
        commit_shadow_ctrl(next);
    }
    void prepare_tuning_round(int round_slot, bool record_routes, bool sample_timings,
                              int probe_cpu_cap = -1) override {
        if (!tune_ctrl.ptr || !tune_ring.ptr) return;
        const bool active_telemetry = record_routes || sample_timings;
        const int slot = active_telemetry
                             ? (((round_slot % kTuneRingSlots) + kTuneRingSlots) % kTuneRingSlots)
                             : shadow_tune_ctrl.round_slot;
        if (active_telemetry) {
            const int nl = int(layers.size());
            auto *base = tune_ring.ptr + size_t(slot) * size_t(nl);
            std::memset(base, 0, size_t(nl) * sizeof(TuneLayerRecord));
            if (sample_timings) {
                for (int i = 0; i < nl; ++i) {
                    base[i].prefetch_start_ns = UINT64_MAX;
                    base[i].demand_start_ns = UINT64_MAX;
                }
            }
        }
        TuneControl next = shadow_tune_ctrl;
        next.round_slot = slot;
        next.probe_cpu_cap = probe_cpu_cap;
        next.record_routes = record_routes ? 1 : 0;
        next.sample_timings = sample_timings ? 1 : 0;
        commit_shadow_ctrl(next);
    }
    const TuneLayerRecord *tuning_round_records(int round_slot, int &n_layers) const override {
        if (!tune_ctrl.ptr || !tune_ring.ptr) {
            n_layers = 0;
            return nullptr;
        }
        const int slot = ((round_slot % kTuneRingSlots) + kTuneRingSlots) % kTuneRingSlots;
        n_layers = int(layers.size());
        return tune_ring.ptr + size_t(slot) * size_t(n_layers);
    }
    void capture_cache_snapshot(std::vector<LayerCacheSnapshot> &out) const override {
        out.clear();
        out.resize(layers.size());
        std::vector<int> policy_buf(3 * size_t(total) + 2);
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto &l = *layers[i];
            auto &snap = out[i];
            snap.layer = int(i);
            snap.total_experts = total;
            snap.capacity = int(l.contents.size());
            snap.dynamic = l.dynamic();
            snap.expert_bytes = l.gate.t->nb[2] + l.up.t->nb[2] + l.down.t->nb[2];
            snap.gate_type = int(l.gate.t->type);
            snap.up_type = int(l.up.t->type);
            snap.down_type = int(l.down.t->type);
            snap.slots.assign(total, -1);
            snap.frequency.assign(total, 0);
            snap.last_use.assign(total, 0);
            snap.last_routed.assign(total, 0);
            snap.epoch = 0;
            if (l.map.ptr) {
                require_cuda(cudaMemcpy(snap.slots.data(), l.map.ptr, total * sizeof(int),
                                        cudaMemcpyDeviceToHost));
            } else {
                snap.slots = l.lookup;
            }
            if (l.dynamic() && l.policy.ptr) {
                require_cuda(cudaMemcpy(policy_buf.data(), l.policy.ptr,
                                        policy_buf.size() * sizeof(int), cudaMemcpyDeviceToHost));
                std::copy_n(policy_buf.data(), total, snap.frequency.begin());
                std::copy_n(policy_buf.data() + total, total, snap.last_use.begin());
                std::copy_n(policy_buf.data() + 2 * total, total, snap.last_routed.begin());
                snap.epoch = policy_buf[3 * total];
            }
        }
    }
    void reset_dynamic_cache() override {
        std::vector<int> current_map(total, -1);
        for (auto &lp : layers) {
            auto &l = *lp;
            if (!l.dynamic()) continue;
            const int slots = int(l.contents.size());
            require_cuda(cudaMemcpy(current_map.data(), l.map.ptr, total * sizeof(int),
                                    cudaMemcpyDeviceToHost));
            std::vector<int> current_occupant(slots, -1);
            for (int e = 0; e < total; ++e)
                if (current_map[e] >= 0 && current_map[e] < slots)
                    current_occupant[current_map[e]] = e;
            for (int s_idx = 0; s_idx < slots; ++s_idx) {
                if (current_occupant[s_idx] == s_idx) continue;
                for (auto *m : {&l.gate, &l.up, &l.down}) {
                    const size_t stride = m->t->nb[2];
                    require_cuda(cudaMemcpy(m->gpu.ptr + size_t(s_idx) * stride,
                                            m->host_expert(s_idx), stride, cudaMemcpyHostToDevice));
                }
            }
            l.lookup.assign(total, -1);
            l.contents.resize(slots);
            for (int j = 0; j < slots; ++j) {
                l.contents[j] = j;
                l.lookup[j] = j;
            }
            require_cuda(cudaMemcpy(l.map.ptr, l.lookup.data(), total * sizeof(int),
                                    cudaMemcpyHostToDevice));
            require_cuda(cudaMemset(l.policy.ptr, 0, (3 * total + 2) * sizeof(int)));
        }
        for (auto &[key, hist] : latency_by_type)
            if (hist.ptr) require_cuda(cudaMemset(hist.ptr, 0, sizeof(RouteLatency)));
        cpu_jobs = 0;
        gpu_jobs = 0;
        captures = 0;
        if (signal.ptr) signal.ptr->all_resident = 0;
    }
    void place(const qwenedge_callbacks &cb, int round) override {
        if (!cb.place || !resident)
            return;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            if (l.dynamic()) {
                require_cuda(cudaMemcpy(l.lookup.data(), l.map.ptr, total * sizeof(int), cudaMemcpyDeviceToHost));
                std::fill(l.contents.begin(), l.contents.end(), -1);
                for (int id = 0; id < total; ++id)
                    if (l.lookup[id] >= 0) l.contents.at(l.lookup[id]) = id;
            }
            const int capacity = int(l.contents.size());
            auto next = l.contents;
            cb.place(cb.user, round, int(i), next.data(), next.size());
            if (next == l.contents)
                continue;
            std::vector<int> map(total, -1);
            for (int slot = 0; slot < capacity; ++slot) {
                int id = next[slot];
                if (id == -1)
                    continue;
                if (id < 0 || id >= total || map[id] >= 0)
                    throw std::runtime_error("Invalid expert slot assignment");
                map[id] = slot;
            }
            for (int slot = 0; slot < capacity; ++slot)
                if (next[slot] >= 0 && next[slot] != l.contents[slot]) {
                    for (auto *m : {&l.gate, &l.up, &l.down}) {
                        size_t stride = m->t->nb[2];
                        require_cuda(cudaMemcpy(m->gpu.ptr + slot * stride, m->host_expert(next[slot]),
                                                stride, cudaMemcpyHostToDevice));
                    }
                }
            require_cuda(cudaMemcpy(l.map.ptr, map.data(), total * sizeof(int), cudaMemcpyHostToDevice));
            l.lookup.swap(map);
            l.contents.swap(next);
            l.identity_map = (int(l.contents.size()) == total);
            for (int slot = 0; l.identity_map && slot < total; ++slot)
                if (l.contents[slot] != slot) l.identity_map = false;
        }
    }
};
int choose_cuda_pin_layers(const Weights &m, int n_layers, int cap, bool movable) {
    const auto &names = *m.architecture.routed;
    const int total = int(m.get(m.layer_name(0, names.gate))->ne[2]);
    if (movable || cap <= 0 || cap >= total || total > 1024 || n_layers <= 0)
        return -1;
    if (n_layers < 16)
        return 0;
    require_cuda(cudaSetDevice(0));
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess)
        return 0;
    size_t slot_bytes_total = 0, layer0_extra = 0;
    for (int i = 0; i < n_layers; ++i) {
        size_t sb = 0;
        for (auto *name : {names.gate, names.up, names.down})
            sb += m.get(m.layer_name(i, name))->nb[2];
        slot_bytes_total += size_t(cap) * sb;
        if (i == 0)
            layer0_extra = size_t(total - cap) * sb;
    }
    constexpr size_t kv_and_scratch_reserve = size_t(1280) << 20;
    return free_vram > slot_bytes_total + layer0_extra + kv_and_scratch_reserve ? 1 : 0;
}
} // namespace
ExpertBudget cuda_expert_budget(std::optional<size_t> requested) {
    require_cuda(cudaSetDevice(0));
    size_t free, total;
    require_cuda(cudaMemGetInfo(&free, &total));
    return ExpertBudget::from_device(free, total, requested);
}
std::unique_ptr<Experts> make_experts(const Weights &m, ggml_backend_t, const ExpertConfig &cfg,
                                      const MeasureExpertGraphs &measure, const ExpertBudget &budget) {
    const int layers = m.dimensions.target_blocks(), top = m.dimensions.used;
    const int threads = cfg.threads, rows = cfg.workspace_rows, prefetch = cfg.prefetch, cpu_cap = cfg.cpu_cap;
    const int prefill_rows = cfg.prefill_rows, decode_rows = cfg.decode_rows, requested_pin_layers = cfg.pin_layers;
    const bool movable = cfg.movable, staging = cfg.staging;
    auto *codebooks = cfg.codebooks;
    int resident = cfg.resident;
    int pin_layers = -1;
    ExpertWorkspace graphs;
    const int total = m.dimensions.experts;
    const bool fixed_capacity = resident >= 0;
    if (fixed_capacity) {
        pin_layers = (requested_pin_layers >= 0 && !movable && resident > 0 && resident < total && total <= 1024)
                         ? std::min(requested_pin_layers, layers)
                         : choose_cuda_pin_layers(m, layers, resident, movable);
    }
    if (!fixed_capacity || codebooks) {
        if (!measure) throw std::logic_error("Expert placement requires graph workspace measurements");
        size_t slot_bytes = 0;
        std::vector<size_t> layer_slot_bytes(layers, 0);
        std::array<size_t, 3> max_stride{};
        bool supported = true;
        const auto &names = *m.architecture.routed;
        for (int i = 0; i < layers; ++i) {
            int part = 0;
            for (auto name : {names.gate, names.up, names.down}) {
                const auto *w = m.get(m.layer_name(i, name));
                slot_bytes += w->nb[2];
                layer_slot_bytes[i] += w->nb[2];
                max_stride[part] = std::max(max_stride[part], w->nb[2]);
                supported &= Matrix::supports_resident(w->type);
                ++part;
            }
        }
        const size_t ring_stride = max_stride[0] + max_stride[1] + max_stride[2];
        const int peak_rows = std::max(rows, prefill_rows);
        // Full, mixed and CPU-only splits allocate different workspaces. Probe only
        // the viable modes, without packing, registering or uploading expert weights.
        auto fit = [&](int representative, int ceiling, int pin) {
            size_t pinned_bytes = 0, dyn_slot_bytes = 0;
            const int n_pin = std::clamp(pin, 0, layers);
            for (int i = 0; i < layers; ++i) {
                if (pin >= 0 && i < n_pin) pinned_bytes += size_t(total) * layer_slot_bytes[i];
                else dyn_slot_bytes += layer_slot_bytes[i];
            }
            const int dyn_layers = pin >= 0 ? (layers - n_pin) : layers;
            const size_t before_probe = cuda_expert_budget({}).initial_free;
            Split probe(m, layers, top, representative, threads, peak_rows, pin, prefetch, cpu_cap, true);
            graphs = measure(probe);
            const size_t after_probe = cuda_expert_budget({}).initial_free;
            const size_t loaded = add_bytes(graphs.weights, graphs.state - graphs.unallocated_state);
            const size_t fixed = std::max(loaded, budget.committed(before_probe));
            graphs.committed = add_bytes(fixed, before_probe - std::min(before_probe, after_probe));
            if (decode_rows < peak_rows) {
                probe.reserve_rows(decode_rows, true);
                const size_t after_trim = cuda_expert_budget({}).initial_free;
                graphs.decode_saving = std::min(after_trim - std::min(after_trim, after_probe),
                                                graphs.committed - fixed);
            }
            const bool dual = staging && prefill_rows >= Split::kDualMinPrefillRows && probe.supports_staged_prefill();
            auto cost = [&](int cap) {
                ExpertAllocation bytes{add_bytes(pinned_bytes, size_t(cap) * dyn_slot_bytes), 0};
                if (pin >= 0) bytes.resident += size_t(dyn_layers) * cap * sizeof(ExpertTransfer);
                if (dual) {
                    // Route maps and seed metadata survive end_prefill; only the three DMA rings are released.
                    bytes.resident += probe.dual_metadata_bytes(peak_rows) + size_t(layers) * total * sizeof(int);
                    if (pin >= 0 && dyn_layers > 0) {
                        bytes.resident += size_t(dyn_layers) * ((size_t(total) + 1) * sizeof(int) + size_t(cap) * sizeof(SeedCopy));
                        const size_t ring_experts = (total > 256 && probe.all_layers_dual_mma())
                            ? std::min<size_t>(size_t(total - cap), 64)
                            : size_t(total - cap);
                        bytes.staging = ring_experts * ring_stride;
                    }
                }
                return bytes;
            };
            auto capacity_for = [&](size_t extra) {
                auto candidate_cost = [&](int cap) {
                    auto a = cost(cap);
                    a.resident = add_bytes(a.resident, extra);
                    return a;
                };
                auto graphs_dyn = graphs;
                if (!fixed_capacity && representative < total && m.architecture.graph == BlockGraph::HyperConnection &&
                    cfg.prefill_rows >= 2048 && cfg.staging)
                    graphs_dyn.prefill = add_bytes(graphs_dyn.prefill, 512ull << 20);
                return fixed_capacity || representative == total || representative == 0
                    ? (expert_allocation_fits(budget.limit, graphs, candidate_cost(representative)) ? representative : -1)
                    : largest_expert_capacity(ceiling, budget.limit, graphs_dyn, candidate_cost);
            };
            int chosen = capacity_for(0);
            if (codebooks) {
                // Explicit slots can already rely on prefill borrowing their cache
                // storage. Keep that behavior, but never add device codebooks unless
                // the complete unborrowed peak fits the budget.
                const int host_cap = fixed_capacity ? representative : chosen;
                const int device_cap = capacity_for(codebooks->bytes);
                codebooks->choose(host_cap, device_cap, total, top, dyn_slot_bytes);
                chosen = codebooks->device ? device_cap : host_cap;
            }
            if (chosen < 0 || (!chosen && representative)) return false;
            resident = chosen;
            pin_layers = pin;
            if (!fixed_capacity) {
                auto allocation = cost(chosen);
                if (codebooks && codebooks->device) allocation.resident = add_bytes(allocation.resident, codebooks->bytes);
                log_expert_budget("CUDA", chosen, budget.limit, allocation, graphs);
            }
            return true;
        };
        auto try_fit = [&](int representative, int ceiling, int pin) {
            try {
                return fit(representative, ceiling, pin);
            } catch (const CudaOutOfMemory &) {
                cudaGetLastError();
                return false;
            }
        };
        if (fixed_capacity) {
            if (!try_fit(resident, resident, pin_layers)) {
                // The optional planner must not make an existing explicit-capacity
                // configuration fail just because the sizing probe ran out of memory.
                codebooks->device = false;
            }
            graphs = {}; // Preserve the explicit-capacity prefill borrowing policy.
        } else {
            bool fitted = requested_pin_layers < 0 && supported && slot_bytes <= budget.limit / total &&
                          try_fit(total, total, -1);
            if (!fitted && supported && total > 1) {
                const int dynamic = !movable && total <= 1024
                                        ? (requested_pin_layers >= 0 ? std::min(requested_pin_layers, layers) : 0)
                                        : -1;
                fitted = try_fit(1, total - 1, dynamic);
            }
            if (!fitted && !try_fit(0, 0, -1))
                throw std::runtime_error("Insufficient memory for the CUDA inference workspace");
        }
    }
    auto split = std::make_unique<Split>(m, layers, top, resident, threads, rows, pin_layers, prefetch, cpu_cap);
    split->prefill_row_limit = prefill_rows;
    split->measured_prefill_bytes = graphs.prefill;
    return split;
}
} // namespace qwenedge::native
