#include "pdl.cuh"
#include "dispatch.hpp"
#include "gdn_conv.hpp"
#include "linear/dense.hpp"
#include "gdn_mid_chain.cuh"
#include <cstring>
#include <deque>
#include <mutex>
#include "graph/dflash_tree_abi.h"
#include <cuda_runtime.h>
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/unary.cuh"

namespace qwenedge::native {
namespace {
// One thread owns every rollback slot for a channel. All three source values
// are loaded before a possibly aliased slot is overwritten.
template <bool Normalize>
__global__ void __launch_bounds__(128, 4) history_conv4(const float *__restrict__ qkv, int row_stride,
                              const float *__restrict__ weights, float *__restrict__ bank,
                              int slot_stride, const int32_t *__restrict__ back, float *__restrict__ out,
                              int channels, int rows, int qk_channels, float eps, float inv_head,
                              const DFlashTreeRow *__restrict__ tree, const int *__restrict__ active_rows = nullptr) {
    __shared__ float sums[4];
    __shared__ float s_hist[384];
    pdl_wait();
    const int base_ch = int(blockIdx.x) * 128;
    const int tid = int(threadIdx.x);
    const int ch = base_ch + tid;
    if (ch >= channels) return;
    const int live = (!tree && active_rows) ? min(rows, max(1, *active_rows)) : rows;
    const bool full_blk = (base_ch + 128 <= channels);

    float a, b, c;
    const float *start_blk = bank + size_t(*back) * slot_stride + size_t(base_ch) * 3;
    if (!tree && full_blk) {
        s_hist[tid]       = start_blk[tid];
        s_hist[tid + 128] = start_blk[tid + 128];
        s_hist[tid + 256] = start_blk[tid + 256];
        __syncthreads();
        a = s_hist[3 * tid + 0];
        b = s_hist[3 * tid + 1];
        c = s_hist[3 * tid + 2];
    } else {
        const float *start = bank + size_t(*back) * slot_stride + size_t(ch) * 3;
        a = start[0]; b = start[1]; c = start[2];
    }
    const float4 w = __ldg(reinterpret_cast<const float4 *>(weights) + ch);
    const bool do_norm = Normalize && (base_ch < qk_channels);

    float xs[8];
    if (!tree && live <= 8) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < live) xs[t] = __ldg(qkv + size_t(t) * row_stride + ch);
        }
    }

    for (int t = 0; t < live; ++t) {
        if (tree && t) {
            const float *parent = bank + size_t(rows - 1 - tree[t].parent) * slot_stride + size_t(ch) * 3;
            a = parent[0]; b = parent[1]; c = parent[2];
        }
        const float x = (!tree && live <= 8) ? xs[t] : __ldg(qkv + size_t(t) * row_stride + ch);
        const float h = fmaf(w.w, x, fmaf(w.z, c, fmaf(w.y, b, w.x * a)));
        float value = h * __frcp_rn(1.f + __expf(-h));
        if constexpr (Normalize) {
            if (do_norm) {
                float total = block_reduce<block_reduce_method::SUM, 128>(value * value, sums);
                const float inv = rsqrtf(total * (1.f / 128.f) + eps);
                value = inv_head * (inv * value);
            }
        }
        out[size_t(t) * channels + ch] = value;
        if (t == live - 1) pdl_launch_dependents();
        if (!tree && full_blk) {
            __syncthreads();
            s_hist[3 * tid + 0] = b;
            s_hist[3 * tid + 1] = c;
            s_hist[3 * tid + 2] = x;
            __syncthreads();
            float *dst_blk = bank + size_t(rows - 1 - t) * slot_stride + size_t(base_ch) * 3;
            dst_blk[tid]       = s_hist[tid];
            dst_blk[tid + 128] = s_hist[tid + 128];
            dst_blk[tid + 256] = s_hist[tid + 256];
        } else {
            float *dst = bank + size_t(rows - 1 - t) * slot_stride + size_t(ch) * 3;
            dst[0] = b; dst[1] = c; dst[2] = x;
            if (do_norm) __syncthreads();
        }
        a = b; b = c; c = x;
    }
}

void launch(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *qkv = out->src[0], *weights = out->src[1], *bank = out->src[2];
    const int channels = int(out->ne[0]);
    constexpr int threads = 128;
    const int qk_channels = out->op_params[6];
    float eps;
    std::memcpy(&eps, out->op_params + 7, sizeof eps);
    auto launch = [&]<bool Normalize>() {
        const bool has_act = out->op_params[14] != 0;
        const DFlashTreeRow *tree_ptr = (!has_act && out->src[4]) ? static_cast<const DFlashTreeRow *>(out->src[4]->data) : nullptr;
        const int *act_ptr = (has_act && out->src[4]) ? static_cast<const int *>(out->src[4]->data) : nullptr;
        launch_pdl(history_conv4<Normalize>, dim3((channels + threads - 1) / threads), dim3(threads), 0, stream,
            static_cast<const float *>(qkv->data), int(qkv->nb[1] / sizeof(float)),
            static_cast<const float *>(weights->data), static_cast<float *>(bank->data),
            int(bank->nb[1] / sizeof(float)), static_cast<const int32_t *>(out->src[3]->data),
            static_cast<float *>(out->data), channels, int(out->ne[1]), qk_channels, eps / 128.f,
            1.f / std::sqrt(128.f), tree_ptr, act_ptr);
    };
    if (qk_channels)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

template<bool Pack>
__global__ void gate_norm128(const float *attn, const float *gate, const float *w, void *out, float eps,
                             int heads, int gate_stride, bool sigmoid) {
    __shared__ float sums[4];
    pdl_wait();
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float a = attn[i];
    float total = block_reduce<block_reduce_method::SUM, 128>(a * a, sums);
    const float inv = rsqrtf(total * (1.f / 128.f) + eps);
    const float g = gate[(blockIdx.x / heads) * gate_stride + (blockIdx.x % heads) * 128 + threadIdx.x];
    pdl_launch_dependents();
    const float value = (inv * a * w[threadIdx.x]) * (sigmoid ? 1.f / (1.f + expf(-g)) : ggml_cuda_op_silu_single(g));
    if constexpr (Pack) {
        const float maximum = warp_reduce_max<32>(fabsf(value)), sum = warp_reduce_sum<32>(value);
        const float d = maximum/127.f;
        auto &block = static_cast<block_q8_1 *>(out)[i/32];
        block.qs[i%32] = maximum == 0.f ? 0 : int8_t(roundf(value/d));
        if (!(i%32)) block.ds = make_half2(d,sum);
    } else static_cast<float *>(out)[i] = value;
}
__global__ void __launch_bounds__(1024, 1) gate_norm128_i8_kernel(
        const float *__restrict__ attn, const float *__restrict__ gate, const float *__restrict__ w,
        int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
        float eps, int heads, int gate_stride, bool sigmoid, const int *__restrict__ active_rows = nullptr,
        const float *__restrict__ qkv_raw = nullptr, int qkv_stride = 0,
        float *__restrict__ conv_bank = nullptr, int conv_slot_stride = 0,
        const int32_t *__restrict__ conv_back = nullptr, int qk_channels = 0, int total_rows = 0) {
    pdl_wait();
    const int tok  = int(blockIdx.x);
    if (active_rows && tok >= max(1, *active_rows)) {
        pdl_launch_dependents();
        return;
    }
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K = heads * 128;

    __shared__ float s_max[32];
    __shared__ float s_inv_sc;

    const float4 w4 = __ldg(reinterpret_cast<const float4 *>(w) + lane);
    float4 vals[2];
    float local_max = 0.0f;
    int cnt = 0;
    for (int h = warp; h < heads; h += 32) {
        const float4 a4 = __ldg(reinterpret_cast<const float4 *>(attn + size_t(tok * heads + h) * 128) + lane);
        const float sq = fmaf(a4.x, a4.x, fmaf(a4.y, a4.y, fmaf(a4.z, a4.z, a4.w * a4.w)));
        const float inv = rsqrtf(warp_reduce_sum<32>(sq) * (1.f / 128.f) + eps);
        const float4 g4 = __ldg(reinterpret_cast<const float4 *>(gate + size_t(tok) * gate_stride + size_t(h) * 128) + lane);
        auto act = [&](float g) { return sigmoid ? __frcp_rn(1.f + __expf(-g)) : ggml_cuda_op_silu_single(g); };
        float4 v;
        v.x = (inv * a4.x * w4.x) * act(g4.x);
        v.y = (inv * a4.y * w4.y) * act(g4.y);
        v.z = (inv * a4.z * w4.z) * act(g4.z);
        v.w = (inv * a4.w * w4.w) * act(g4.w);
        vals[cnt++] = v;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    const float wmax = warp_reduce_max<32>(local_max);
    if (lane == 0) s_max[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float rmax = warp_reduce_max<32>(s_max[lane]);
        if (lane == 0) {
            dst_sc[tok] = rmax > 0.0f ? (rmax / 127.0f) : 1.0f;
            s_inv_sc    = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
        }
    }
    __syncthreads();
    pdl_launch_dependents();
    const float inv_sc = s_inv_sc;
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(dst_i8 + size_t(tok) * K);
    cnt = 0;
    for (int h = warp; h < heads; h += 32) {
        const float4 v = vals[cnt++];
        const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.x * inv_sc)))));
        const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.y * inv_sc)))));
        const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.z * inv_sc)))));
        const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v.w * inv_sc)))));
        out_u32[h * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (conv_bank != nullptr && tok == 0) {
        const int live = active_rows ? min(total_rows, max(1, *active_rows)) : total_rows;
        const int back_slot = *conv_back;
        for (int ch = tid; ch < qk_channels; ch += 1024) {
            const float *src = conv_bank + size_t(back_slot) * conv_slot_stride + size_t(ch) * 3;
            float b = src[1], c = src[2];
            float xs[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < live) xs[t] = __ldg(qkv_raw + size_t(t) * qkv_stride + ch);
            }
            for (int t = 0; t < live; ++t) {
                const float x = xs[t];
                float *dst = conv_bank + size_t(total_rows - 1 - t) * conv_slot_stride + size_t(ch) * 3;
                dst[0] = b;
                dst[1] = c;
                dst[2] = x;
                b = c;
                c = x;
            }
        }
    }
}

void launch_gate_i8(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *attn = out->src[0], *gate = out->src[1], *scale = out->src[2];
    const int heads = int(attn->ne[1]), rows = int(attn->ne[2]);
    const int K = heads * 128;
    float eps;
    std::memcpy(&eps, out->op_params + 14, sizeof eps);
    const size_t data_bytes = (size_t(rows) * size_t(K) + 255u) & ~size_t(255u);
    auto *base = static_cast<uint8_t *>(out->data);
    auto *dst_i8 = reinterpret_cast<int8_t *>(base);
    auto *dst_sc = reinterpret_cast<float *>(base + data_bytes);
    const int flags = out->op_params[15];
    const bool has_act  = (flags & 2) != 0;
    const bool has_conv = (flags & 4) != 0;
    int si = 3;
    const int *act_ptr = has_act ? static_cast<const int *>(out->src[si++]->data) : nullptr;
    const float *qkv_ptr = nullptr;
    int qkv_stride = 0;
    float *cb_ptr = nullptr;
    int cb_stride = 0;
    const int32_t *cback_ptr = nullptr;
    int qk_ch = 0;
    if (has_conv) {
        const auto *qkv_t = out->src[si++];
        const auto *cb_t  = out->src[si++];
        const auto *bk_t  = out->src[si++];
        qkv_ptr    = static_cast<const float *>(qkv_t->data);
        qkv_stride = int(qkv_t->nb[1] / sizeof(float));
        cb_ptr     = static_cast<float *>(cb_t->data);
        cb_stride  = int(cb_t->nb[1] / sizeof(float));
        cback_ptr  = static_cast<const int32_t *>(bk_t->data);
        qk_ch      = out->op_params[13];
    }
    launch_pdl(gate_norm128_i8_kernel, dim3(rows), dim3(1024), 0, stream,
        static_cast<const float *>(attn->data), static_cast<const float *>(gate->data),
        static_cast<const float *>(scale->data), dst_i8, dst_sc,
        eps, heads, int(gate->nb[2] / sizeof(float)), (flags & 1) != 0, act_ptr,
        qkv_ptr, qkv_stride, cb_ptr, cb_stride, cback_ptr, qk_ch, rows);
}

void launch_gate(ggml_tensor *out, cudaStream_t stream, void *) {
    float eps;
    std::memcpy(&eps, out->op_params + 6, sizeof eps);
    auto kernel = out->type == GGML_TYPE_I8 ? gate_norm128<true> : gate_norm128<false>;
    launch_pdl(kernel, dim3(ggml_nelements(out->src[0]) / 128), dim3(128), 0, stream,
        static_cast<const float *>(out->src[0]->data), static_cast<const float *>(out->src[1]->data),
        static_cast<const float *>(out->src[2]->data), out->data, eps, int(out->src[0]->ne[1]),
        int(out->src[1]->nb[2] / sizeof(float)), out->op_params[7] != 0);
}

// A warp owns an entire column across all speculative rows. The selected slot
// can alias an output slot because no other warp ever writes this column.
__device__ __forceinline__ float gdn_update(float state,float decay,float key,float delta) {
    return decay*state + key*delta;
}
__device__ __forceinline__ void restore_column(float4 &st, const float *bank, const int *ctrl,
                                              int heads, int slots, int head, int col, int lane) {
    const int base = (head * 128 + col) * 128;
    st = reinterpret_cast<const float4 *>(bank + base)[lane];
    const float *records = bank + heads * 128 * 128;
    const int keep = ctrl[0] - ctrl[2], half = ctrl[1];
    for (int t = 1; t < keep; ++t) {
        const float *rec = records + ((half * slots + t) * heads + head) * 260;
        const float4 rk = reinterpret_cast<const float4 *>(rec)[lane];
        const float d = rec[256], dl = rec[128 + col];
        st.x = gdn_update(st.x, d, rk.x, dl);
        st.y = gdn_update(st.y, d, rk.y, dl);
        st.z = gdn_update(st.z, d, rk.z, dl);
        st.w = gdn_update(st.w, d, rk.w, dl);
    }
}
__global__ void restore128(const float *bank, const int *ctrl, float *out, int heads, int slots) {
    const int head = blockIdx.y, col = blockIdx.x * 4 + threadIdx.y, lane = threadIdx.x;
    float4 st;
    restore_column(st, bank, ctrl, heads, slots, head, col, lane);
    reinterpret_cast<float4 *>(out + (head * 128 + col) * 128)[lane] = st;
}
template<bool Records, bool Tree>
__global__ void __launch_bounds__(128, Tree ? 4 : 8)
step128(const float *mixed, const float *alpha, const float *beta,
        const float *bias, const float *weight, int alpha_stride, int beta_stride,
        float *bank, const int *back, float *attn,
        int channels, int groups, int heads, int rows, int slot_stride, float scale,
        const int *active, int record_slots, const DFlashTreeRow *tree) {
    const int head = blockIdx.y, col = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    const int group = head % groups;
    const int bank_base = (head * 128 + col) * 128;
    pdl_wait();
    __shared__ float2 s_gates[16];
    const int live = active ? *active : rows;
    if (threadIdx.y == 0 && lane < live && lane < 16) {
        const float x = alpha[lane * alpha_stride + head] + bias[head];
        const float soft = x > 20.f ? x : logf(1.f + expf(x));
        s_gates[lane] = make_float2(expf(soft * weight[head]), 1.f / (1.f + expf(-beta[lane * beta_stride + head])));
    }
    __syncthreads();
    float4 st;
    if constexpr (Records) restore_column(st, bank, back, heads, record_slots, head, col, lane);
    else {
        const float *src = bank + *back * slot_stride + bank_base;
        st = reinterpret_cast<const float4 *>(src)[lane];
    }
    float4 parent_state[Tree ? 7 : 1];
    for (int t = 0; t < live; ++t) {
        if constexpr (Tree) if (t && tree[t].parent != t - 1) {
#pragma unroll
            for (int i = 0; i < 7; ++i)
                if (tree[t].parent == i) st = parent_state[i];
        }
        const float *qb = mixed + t * channels + group * 128;
        const float *kb = qb + groups * 128;
        const float v = __ldg(mixed + t * channels + (2 * groups + head) * 128 + col);
        const float2 gate = (t < 16) ? s_gates[t] : [&]() {
            const float x = alpha[t * alpha_stride + head] + bias[head];
            const float soft = x > 20.f ? x : logf(1.f + expf(x));
            return make_float2(expf(soft * weight[head]), 1.f / (1.f + expf(-beta[t * beta_stride + head])));
        }();
        const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kb) + lane);
        const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qb) + lane);
        const float partial_k = fmaf(st.x, k4.x, fmaf(st.y, k4.y, fmaf(st.z, k4.z, st.w * k4.w)));
        const float delta = (v - gate.x * warp_reduce_sum<32>(partial_k)) * gate.y;
        st.x = gdn_update(st.x, gate.x, k4.x, delta);
        st.y = gdn_update(st.y, gate.x, k4.y, delta);
        st.z = gdn_update(st.z, gate.x, k4.z, delta);
        st.w = gdn_update(st.w, gate.x, k4.w, delta);
        if (!Records || t == 0) {
            float *out = bank + (Records ? 0 : rows - 1 - t) * slot_stride + bank_base;
            reinterpret_cast<float4 *>(out)[lane] = st;
        }
        const float partial_q = fmaf(st.x, q4.x, fmaf(st.y, q4.y, fmaf(st.z, q4.z, st.w * q4.w)));
        if constexpr (Tree) {
#pragma unroll
            for (int i = 0; i < 7; ++i)
                if (t == i) parent_state[i] = st;
        }
        if constexpr (Records) if (t > 0) {
            float *rec = bank + heads * 128 * 128 + (((1 - back[1]) * record_slots + t) * heads + head) * 260;
            if (!col) {
                reinterpret_cast<float4 *>(rec)[lane] = k4;
                if (!lane) rec[256] = gate.x;
            }
            if (!lane) rec[128 + col] = delta;
        }
        const float value = warp_reduce_sum<32>(partial_q);
        if (!lane)
            attn[(t * heads + head) * 128 + col] = value * scale;
    }
    pdl_launch_dependents();
    if (!lane)
        for (int t = live; t < rows; ++t)
            attn[(t * heads + head) * 128 + col] = 0.f;
}

// Fused GDN Decode v3: grid=(4 stripes, hv heads) = 128 CTAs (35B, 1 wave!) / 192 CTAs (Flash-Next), 256 threads (8 warps).
// Warps 0..3 compute q conv1d, warps 4..7 compute k conv1d, warp 0 computes 32 v channels -> ONLY 1 __syncthreads() total!
// Each warp owns 4 consecutive value columns (float4 st[4] = 16 regs -> STACK: 0).
template <bool Records>
__global__ void __launch_bounds__(256, 2)
gdn_fused_conv_step128_kernel(
        const float *__restrict__ qkv, int qkv_stride,
        const float *__restrict__ conv_w,
        float *__restrict__ conv_bank, int conv_slot_stride,
        const int32_t *__restrict__ conv_back,
        const float *__restrict__ alpha, int alpha_stride,
        const float *__restrict__ beta, int beta_stride,
        const float *__restrict__ bias, const float *__restrict__ decay,
        float *__restrict__ state_bank, const int *__restrict__ state_back,
        float *__restrict__ attn,
        int groups, int heads, int rows, int state_slot_stride,
        float eps_128, float inv_head, float scale,
        const int *__restrict__ active, int record_slots) {
    const int stripe   = int(blockIdx.x); // 0..3 (32 columns per stripe)
    const int head     = int(blockIdx.y); // 0..heads-1
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;        // 0..7
    const int lane     = tid & 31;        // 0..31
    const int group    = head % groups;
    const int col_base = stripe * 32 + warp * 4;

    // ---- 1. PRE-PDL PRELOAD (zero stack spill, float4 st[4]) ----
    float4 st[4];
    const int base_h = head * 128;
    if constexpr (Records) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            st[c] = reinterpret_cast<const float4 *>(state_bank + size_t(base_h + col_base + c) * 128)[lane];
        }
        const float *records = state_bank + size_t(heads) * 128 * 128;
        const int keep = state_back[0] - state_back[2];
        const int half = state_back[1];
        for (int t = 1; t < keep; ++t) {
            const float *rec = records + ((size_t(half) * record_slots + t) * heads + head) * 260;
            const float4 rk = __ldg(reinterpret_cast<const float4 *>(rec) + lane);
            const float d = __ldg(rec + 256);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float dl = __ldg(rec + 128 + col_base + c);
                st[c].x = gdn_update(st[c].x, d, rk.x, dl);
                st[c].y = gdn_update(st[c].y, d, rk.y, dl);
                st[c].z = gdn_update(st[c].z, d, rk.z, dl);
                st[c].w = gdn_update(st[c].w, d, rk.w, dl);
            }
        }
    } else {
        const float *src_slot = state_bank + size_t(*state_back) * state_slot_stride;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            st[c] = reinterpret_cast<const float4 *>(src_slot + size_t(base_h + col_base + c) * 128)[lane];
        }
    }

    // Warps 0..3 own q (tid 0..127), warps 4..7 own k (tid 128..255), warp 0 also owns 32 v channels.
    const bool is_q = (tid < 128);
    const int qk_local = tid & 127;
    const int ch_qk = (is_q ? group : (groups + group)) * 128 + qk_local;
    const int ch_v  = (2 * groups + head) * 128 + stripe * 32 + tid; // valid for tid < 32

    const float4 wqk = __ldg(reinterpret_cast<const float4 *>(conv_w) + ch_qk);
    const float4 wv  = (tid < 32) ? __ldg(reinterpret_cast<const float4 *>(conv_w) + ch_v) : make_float4(0.f, 0.f, 0.f, 0.f);

    const float *cstart = conv_bank + size_t(*conv_back) * conv_slot_stride;
    float aqk = cstart[size_t(ch_qk) * 3 + 0], bqk = cstart[size_t(ch_qk) * 3 + 1], cqk = cstart[size_t(ch_qk) * 3 + 2];
    float av = 0.f, bv = 0.f, cv = 0.f;
    if (tid < 32) {
        av = cstart[size_t(ch_v) * 3 + 0];
        bv = cstart[size_t(ch_v) * 3 + 1];
        cv = cstart[size_t(ch_v) * 3 + 2];
    }
    const float h_bias  = __ldg(bias + head);
    const float h_decay = __ldg(decay + head);

    __shared__ float  s_q[8][128];
    __shared__ float  s_k[8][128];
    __shared__ float  s_v[8][32];
    __shared__ float2 s_gates[8];
    __shared__ float  s_sum_q[8][4];
    __shared__ float  s_sum_k[8][4];

    // ---- 2. WAIT FOR qkvz_proj & ba_proj ----
    pdl_wait();
    const int live = active ? min(rows, max(1, *active)) : rows;

    if (tid < live) {
        const float x = __ldg(alpha + size_t(tid) * alpha_stride + head) + h_bias;
        const float soft = x > 20.f ? x : logf(1.f + expf(x));
        const float bv_g = __ldg(beta + size_t(tid) * beta_stride + head);
        s_gates[tid] = make_float2(expf(soft * h_decay), 1.f / (1.f + expf(-bv_g)));
    }

    // ---- 3. FUSED CONV1D + SiLU (ZERO barriers inside loop!) ----
    for (int t = 0; t < live; ++t) {
        const float *row_p = qkv + size_t(t) * qkv_stride;
        const float xqk = __ldg(row_p + ch_qk);
        const float hqk = fmaf(wqk.w, xqk, fmaf(wqk.z, cqk, fmaf(wqk.y, bqk, wqk.x * aqk)));
        const float vqk = hqk * __frcp_rn(1.f + __expf(-hqk));
        aqk = bqk; bqk = cqk; cqk = xqk;

        float sqk = vqk * vqk;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sqk += __shfl_xor_sync(0xffffffffu, sqk, off);
        if (is_q) {
            s_q[t][qk_local] = vqk;
            if (lane == 0) s_sum_q[t][warp] = sqk;
        } else {
            s_k[t][qk_local] = vqk;
            if (lane == 0) s_sum_k[t][warp - 4] = sqk;
        }

        if (tid < 32) {
            const float xv = __ldg(row_p + ch_v);
            const float hv = fmaf(wv.w, xv, fmaf(wv.z, cv, fmaf(wv.y, bv, wv.x * av)));
            s_v[t][tid] = hv * __frcp_rn(1.f + __expf(-hv));
            float *dst_v = conv_bank + size_t(rows - 1 - t) * conv_slot_stride + size_t(ch_v) * 3;
            dst_v[0] = bv;
            dst_v[1] = cv;
            dst_v[2] = xv;
            av = bv; bv = cv; cv = xv;
        }
    }
    __syncthreads();

    // ---- 4. FUSED RECURRENCE ON REGISTER-RESIDENT st[0..3] ----
    const int out_half = Records ? (1 - state_back[1]) : 0;
    for (int t = 0; t < live; ++t) {
        const float tot_q = s_sum_q[t][0] + s_sum_q[t][1] + s_sum_q[t][2] + s_sum_q[t][3];
        const float tot_k = s_sum_k[t][0] + s_sum_k[t][1] + s_sum_k[t][2] + s_sum_k[t][3];
        const float q_norm = inv_head * rsqrtf(tot_q * (1.f / 128.f) + eps_128);
        const float k_norm = inv_head * rsqrtf(tot_k * (1.f / 128.f) + eps_128);
        float4 q4 = reinterpret_cast<const float4 *>(s_q[t])[lane];
        float4 k4 = reinterpret_cast<const float4 *>(s_k[t])[lane];
        q4.x *= q_norm; q4.y *= q_norm; q4.z *= q_norm; q4.w *= q_norm;
        k4.x *= k_norm; k4.y *= k_norm; k4.z *= k_norm; k4.w *= k_norm;
        const float g = s_gates[t].x;
        const float b = s_gates[t].y;
        float *rec = Records ? (state_bank + size_t(heads) * 128 * 128 +
                                ((size_t(out_half) * record_slots + t) * heads + head) * 260) : nullptr;
        if constexpr (Records) {
            if (t > 0 && stripe == 0 && warp == 0) {
                reinterpret_cast<float4 *>(rec)[lane] = k4;
                if (lane == 0) rec[256] = g;
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = col_base + c;
            float pk = fmaf(st[c].x, k4.x, fmaf(st[c].y, k4.y, fmaf(st[c].z, k4.z, st[c].w * k4.w)));
            pk = warp_reduce_sum<32>(pk);
            const float delta = (s_v[t][warp * 4 + c] - g * pk) * b;
            st[c].x = gdn_update(st[c].x, g, k4.x, delta);
            st[c].y = gdn_update(st[c].y, g, k4.y, delta);
            st[c].z = gdn_update(st[c].z, g, k4.z, delta);
            st[c].w = gdn_update(st[c].w, g, k4.w, delta);
            if (!Records || t == 0) {
                float *dst_s = state_bank + size_t(Records ? 0 : (rows - 1 - t)) * state_slot_stride +
                               size_t(base_h + col) * 128;
                reinterpret_cast<float4 *>(dst_s)[lane] = st[c];
            }
            if constexpr (Records) {
                if (t > 0 && lane == 0) rec[128 + col] = delta;
            }
            float pq = fmaf(st[c].x, q4.x, fmaf(st[c].y, q4.y, fmaf(st[c].z, q4.z, st[c].w * q4.w)));
            pq = warp_reduce_sum<32>(pq);
            if (lane == 0) attn[(size_t(t) * heads + head) * 128 + col] = pq * scale;
        }
    }
    pdl_launch_dependents();
    if (lane == 0) {
        for (int t = live; t < rows; ++t) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                attn[(size_t(t) * heads + head) * 128 + col_base + c] = 0.f;
            }
        }
    }
}

struct GdnFusedNodeCtx {
    const float *conv_w;
    const float *bias;
    const float *decay;
    int groups;
    int record_slots;
    float eps;
    bool has_active;
};

static GdnFusedNodeCtx *alloc_gdn_fused_ctx(const GdnFusedNodeCtx &v) {
    static std::mutex mu;
    static std::deque<GdnFusedNodeCtx> pool;
    std::lock_guard<std::mutex> lock(mu);
    for (auto &e : pool) {
        if (e.conv_w == v.conv_w && e.bias == v.bias && e.decay == v.decay &&
            e.groups == v.groups && e.record_slots == v.record_slots &&
            e.eps == v.eps && e.has_active == v.has_active)
            return &e;
    }
    pool.push_back(v);
    return &pool.back();
}

void launch_fused_conv_step(ggml_tensor *out, cudaStream_t stream, void *opaque) {
    const auto *ctx = static_cast<const GdnFusedNodeCtx *>(opaque);
    const auto *qkv        = out->src[0];
    const auto *alpha      = out->src[1];
    const auto *beta       = out->src[2];
    const auto *conv_bank  = out->src[3];
    const auto *conv_back  = out->src[4];
    const auto *state_bank = out->src[5];
    const auto *state_back = out->src[6];
    const auto *active     = ctx->has_active ? out->src[7] : nullptr;
    if ((alpha->view_src && std::strcmp(alpha->view_src->name, "dense_int8_product_hi") == 0) ||
        std::strcmp(alpha->name, "dense_int8_product_hi") == 0) {
        if (void *ev = dense_int8_shared_hi_done_event()) {
            const cudaError_t e = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(ev), 0);
            if (e != cudaSuccess) GGML_ABORT("gdn_fused_conv_step wait hi: %s", cudaGetErrorString(e));
        }
    }
    const int heads = int(alpha->ne[0]);
    const int rows  = int(qkv->ne[1]);
    const int qkv_stride = int(qkv->nb[1] / sizeof(float));
    const int alpha_stride = int(alpha->nb[1] / sizeof(float));
    const int beta_stride  = int(beta->nb[1] / sizeof(float));
    const int conv_slot_stride  = int(conv_bank->nb[1] / sizeof(float));
    const int state_slot_stride = int(state_bank->nb[1] / sizeof(float));
    const int *act_ptr = active ? static_cast<const int *>(active->data) : nullptr;
    const float inv_head = 1.f / std::sqrt(128.f);
    auto go = [&]<bool Rec>() {
        launch_pdl(gdn_fused_conv_step128_kernel<Rec>, dim3(4, heads), dim3(256), 0, stream,
            static_cast<const float *>(qkv->data), qkv_stride,
            ctx->conv_w,
            static_cast<float *>(conv_bank->data), conv_slot_stride,
            static_cast<const int32_t *>(conv_back->data),
            static_cast<const float *>(alpha->data), alpha_stride,
            static_cast<const float *>(beta->data), beta_stride,
            ctx->bias, ctx->decay,
            static_cast<float *>(state_bank->data), static_cast<const int *>(state_back->data),
            static_cast<float *>(out->data),
            ctx->groups, heads, rows, state_slot_stride,
            ctx->eps / 128.f, inv_head, inv_head, act_ptr, ctx->record_slots);
    };
    if (ctx->record_slots > 0) go.template operator()<true>();
    else                       go.template operator()<false>();
}

void launch_step(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *mixed = out->src[0], *alpha = out->src[1], *beta = out->src[2];
    if ((alpha->view_src && std::strcmp(alpha->view_src->name, "dense_int8_product_hi") == 0) ||
        std::strcmp(alpha->name, "dense_int8_product_hi") == 0) {
        if (void *ev = dense_int8_shared_hi_done_event()) {
            const cudaError_t e = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(ev), 0);
            if (e != cudaSuccess) GGML_ABORT("gdn_step128 wait hi: %s", cudaGetErrorString(e));
        }
    }
    const auto *bank = out->src[5];
    auto fp = [](const ggml_tensor *v) { return static_cast<const float *>(v->data); };
    const int rows = int(mixed->ne[1]), heads = int(alpha->ne[0]), channels = int(mixed->ne[0]);
    auto *attn = static_cast<float *>(out->data);
    const int alpha_stride = int(alpha->nb[1] / sizeof(float));
    const int beta_stride = int(beta->nb[1] / sizeof(float));
    auto run=[&]<bool Records, bool Tree>() {launch_pdl(step128<Records, Tree>, dim3(32, heads), dim3(32, 4), 0, stream,
        fp(mixed), fp(alpha), fp(beta), fp(out->src[3]), fp(out->src[4]), alpha_stride, beta_stride,
        static_cast<float *>(bank->data), static_cast<const int *>(out->src[6]->data), attn,
        channels, (channels / 128 - heads) / 2, heads, rows, int(bank->nb[1] / sizeof(float)),
        1.f / std::sqrt(128.f), !Tree && out->src[7] ? static_cast<const int *>(out->src[7]->data) : nullptr,
        out->op_params[6], Tree ? static_cast<const DFlashTreeRow *>(out->src[7]->data) : nullptr);};
    if (out->op_params[7]) run.template operator()<true,true>();
    else if (out->op_params[6]) run.template operator()<true,false>();
    else run.template operator()<false,false>();
}
void invalid_backend(ggml_tensor *, int, int, void *) { GGML_ABORT("gdn_conv4 requires CUDA"); }
} // namespace

ggml_tensor *gdn_conv4(ggml_context *ctx, ggml_tensor *qkv, ggml_tensor *weights, ggml_tensor *bank,
                       ggml_tensor *back, int qk_channels, float eps, ggml_tensor *tree,
                       ggml_tensor *active_rows) {
    GGML_ASSERT(qkv->type == GGML_TYPE_F32 && qkv->nb[0] == sizeof(float) && weights->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(weights) && weights->ne[0] == 4 && weights->ne[1] == qkv->ne[0] &&
                bank->type == GGML_TYPE_F32 && bank->nb[0] == sizeof(float) &&
                bank->ne[0] == 3 * qkv->ne[0] && bank->ne[1] >= qkv->ne[1] && back->type == GGML_TYPE_I32 &&
                ggml_nelements(back) == 1);
    ggml_tensor *extra = tree ? tree : active_rows;
    ggml_tensor *inputs[]{qkv, weights, bank, back, extra};
    auto *out = ggml_custom_4d(ctx, GGML_TYPE_F32, qkv->ne[0], qkv->ne[1], 1, 1, inputs, extra ? 5 : 4, invalid_backend,
                               1, nullptr);
    out->op_params[6] = qk_channels;
    std::memcpy(out->op_params + 7, &eps, sizeof eps);
    out->op_params[14] = (!tree && active_rows) ? 1 : 0;
    GGML_ASSERT(qk_channels == 0 || (qk_channels % 128 == 0 && qk_channels <= qkv->ne[0]));
    ggml_set_name(out, "gdn_conv4_history");
    qwenedge_cuda_attach(out, launch, nullptr);
    return out;
}
ggml_tensor *gdn_step128(ggml_context *c, ggml_tensor *mixed, ggml_tensor *alpha, ggml_tensor *beta,
                         ggml_tensor *bias, ggml_tensor *decay, ggml_tensor *bank, ggml_tensor *back,
                         ggml_tensor *active,int record_slots, ggml_tensor *tree) {
    const int heads = int(alpha->ne[0]), rows = int(mixed->ne[1]);
    GGML_ASSERT(alpha->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 &&
                decay->type == GGML_TYPE_F32 && ggml_is_contiguous(mixed) &&
                ggml_are_same_shape(alpha, beta) && alpha->ne[1] == rows && ggml_nelements(bias) == heads &&
                ggml_nelements(decay) == heads && (record_slots ? record_slots >= rows :
                    (bank->ne[0] == 128 * 128 * heads && bank->ne[1] >= rows)));
    GGML_ASSERT(!tree || (!active && record_slots && rows <= 8));
    ggml_tensor *inputs[]{mixed, alpha, beta, bias, decay, bank, back, tree ? tree : active};
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, (128 + 2) * heads * rows, 1, 1, 1, inputs, (active || tree) ? 8 : 7,
                                invalid_backend, 1, nullptr);
    ggml_set_name(node, "gdn_step128");
    node->op_params[6]=record_slots;
    node->op_params[7]=tree != nullptr;
    qwenedge_cuda_attach(node, launch_step, nullptr);
    return node;
}
ggml_tensor *gdn_restore128(ggml_context *c,ggml_tensor *bank,ggml_tensor *ctrl,int heads,int slots) {
    ggml_tensor *args[]{bank,ctrl};
    auto *node=ggml_custom_4d(c,GGML_TYPE_F32,heads*128*128,1,1,1,args,2,invalid_backend,1,nullptr);
    node->op_params[6]=heads;
    node->op_params[7]=slots;
    qwenedge_cuda_attach(node,[](ggml_tensor *t,cudaStream_t stream,void *) {
        const int h=t->op_params[6];
        restore128<<<dim3(32,h),dim3(32,4),0,stream>>>(static_cast<const float *>(t->src[0]->data),
            static_cast<const int *>(t->src[1]->data),static_cast<float *>(t->data),h,t->op_params[7]);
    },nullptr);
    ggml_set_name(node,"gdn_restore");
    return node;
}
ggml_tensor *gdn_gate_norm(ggml_context *c, ggml_tensor *attn, ggml_tensor *gate, ggml_tensor *w, float eps, bool sigmoid, bool pack) {
    GGML_ASSERT(attn->ne[0] == 128 && attn->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
                w->type == GGML_TYPE_F32 && ggml_is_contiguous(attn) && gate->nb[0] == sizeof(float) &&
                gate->nb[1] == 128 * sizeof(float) && ggml_is_contiguous(w) && ggml_nelements(w) == 128);
    ggml_tensor *inputs[]{attn, gate, w};
    auto *out = pack ? ggml_custom_4d(c,GGML_TYPE_I8,attn->ne[0]*attn->ne[1]/32*sizeof(block_q8_1),
                                     attn->ne[2],1,1,inputs,3,invalid_backend,1,nullptr) :
                       ggml_custom_4d(c,GGML_TYPE_F32,attn->ne[0],attn->ne[1],attn->ne[2],1,inputs,3,invalid_backend,1,nullptr);
    std::memcpy(out->op_params + 6, &eps, sizeof eps);
    out->op_params[7] = sigmoid;
    qwenedge_cuda_attach(out, launch_gate, nullptr);
    ggml_set_name(out, "gdn_output_gate");
    return out;
}

ggml_tensor *gdn_fused_conv_step128(ggml_context *c, ggml_tensor *qkv, ggml_tensor *conv_w,
                                    ggml_tensor *conv_bank, ggml_tensor *conv_back,
                                    ggml_tensor *alpha, ggml_tensor *beta,
                                    ggml_tensor *bias, ggml_tensor *decay,
                                    ggml_tensor *state_bank, ggml_tensor *state_back,
                                    ggml_tensor *active, int groups, float epsilon, int record_slots) {
    const int heads = int(alpha->ne[0]);
    const int rows  = int(qkv->ne[1]);
    GGML_ASSERT(rows >= 1 && rows <= 8 && conv_w->type == GGML_TYPE_F32 &&
                bias->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
                qkv->type == GGML_TYPE_F32 && qkv->nb[0] == sizeof(float));
    ggml_tensor *inputs[]{qkv, alpha, beta, conv_bank, conv_back, state_bank, state_back, active};
    auto *node = ggml_custom_4d(c, GGML_TYPE_F32, 128 * heads * rows, 1, 1, 1,
                                inputs, active ? 8 : 7, invalid_backend, 1, nullptr);
    auto *ctx = alloc_gdn_fused_ctx(GdnFusedNodeCtx{
        static_cast<const float *>(conv_w->data),
        static_cast<const float *>(bias->data),
        static_cast<const float *>(decay->data),
        groups, record_slots, epsilon, active != nullptr});
    qwenedge_cuda_attach(node, launch_fused_conv_step, ctx, /*capturable=*/true);
    ggml_set_name(node, "gdn_fused_conv_step128");
    return node;
}

ggml_tensor *gdn_gate_norm_i8(ggml_context *ctx, ggml_tensor *attn, ggml_tensor *gate, ggml_tensor *scale, float epsilon, bool sigmoid, ggml_tensor *active_rows,
                              ggml_tensor *qkv_for_conv_qk, ggml_tensor *conv_bank, ggml_tensor *conv_back, int qk_channels) {
    GGML_ASSERT(attn->ne[0] == 128 && attn->ne[1] <= 64);
    const int K = int(attn->ne[0] * attn->ne[1]);
    const int M = int(attn->ne[2]);
    const size_t data_bytes = (size_t(M) * size_t(K) + 255u) & ~size_t(255u);
    const size_t sc_bytes   = (size_t(M) * sizeof(float) + 255u) & ~size_t(255u);
    ggml_tensor *args[7];
    int na = 0;
    args[na++] = attn;
    args[na++] = gate;
    args[na++] = scale;
    if (active_rows) args[na++] = active_rows;
    const bool has_conv = qkv_for_conv_qk != nullptr && conv_bank != nullptr && conv_back != nullptr && qk_channels > 0;
    if (has_conv) {
        args[na++] = qkv_for_conv_qk;
        args[na++] = conv_bank;
        args[na++] = conv_back;
    }
    auto *out = ggml_custom_4d(ctx, GGML_TYPE_I8, int64_t(data_bytes + sc_bytes), 1, 1, 1, args, na, invalid_backend, 1, nullptr);
    out->op_params[6] = K;
    out->op_params[7] = M;
    out->op_params[13] = has_conv ? qk_channels : 0;
    qwenedge_cuda_attach(out, launch_gate_i8, nullptr, true);
    std::memcpy(out->op_params + 14, &epsilon, sizeof epsilon);
    out->op_params[15] = (sigmoid ? 1 : 0) | (active_rows ? 2 : 0) | (has_conv ? 4 : 0);
    ggml_set_name(out, "gdn_gate_norm_i8");
    return out;
}


namespace {
struct GdnMidNodeCtx {
    int layer_idx;
    const void *w_qkv_data;
    const void *w_z_data;
    const void *w_beta_data;
    const void *w_alpha_data;
    const void *w_out_data;
    const float *conv_w;
    const float *bias;
    const float *decay;
    const float *norm_w;
    int K;
    int hk;
    int hv;
    int record_slots;
    float eps;
    bool ba_f32;
    bool sigmoid_gate;
    bool has_active;
    bool has_tree;
};

static GdnMidNodeCtx *alloc_gdn_mid_ctx(const GdnMidNodeCtx &v) {
    static std::mutex mu;
    static std::deque<GdnMidNodeCtx> pool;
    std::lock_guard<std::mutex> lock(mu);
    for (auto &e : pool) {
        if (e.layer_idx == v.layer_idx && e.w_qkv_data == v.w_qkv_data &&
            e.w_z_data == v.w_z_data && e.w_beta_data == v.w_beta_data &&
            e.w_alpha_data == v.w_alpha_data && e.w_out_data == v.w_out_data &&
            e.conv_w == v.conv_w && e.bias == v.bias && e.decay == v.decay &&
            e.norm_w == v.norm_w && e.K == v.K && e.hk == v.hk && e.hv == v.hv &&
            e.record_slots == v.record_slots && e.eps == v.eps &&
            e.ba_f32 == v.ba_f32 && e.sigmoid_gate == v.sigmoid_gate &&
            e.has_active == v.has_active && e.has_tree == v.has_tree)
            return &e;
    }
    pool.push_back(v);
    return &pool.back();
}

void launch_gdn_mid_chain(ggml_tensor *out, cudaStream_t stream, void *opaque) {
    const auto *ctx = static_cast<const GdnMidNodeCtx *>(opaque);
    const auto *x_f32      = out->src[0];
    const auto *qx_blk64   = out->src[1];
    const auto *conv_bank  = out->src[2];
    const auto *conv_back  = out->src[3];
    const auto *state_bank = out->src[4];
    const auto *state_back = out->src[5];
    const auto *active     = ctx->has_active ? out->src[6] : nullptr;
    const auto *tree_t     = ctx->has_tree ? out->src[ctx->has_active ? 7 : 6] : nullptr;

    const int K = ctx->K;
    const int hk = ctx->hk;
    const int hv = ctx->hv;
    const int rows = int(x_f32->ne[1]);
    const int N_qkv = (2 * hk + hv) * 128;
    const int N_z   = hv * 128;
    const int N_qkvz = N_qkv + N_z;

    auto &ws = gdn_mid::get_workspace(N_qkvz, N_z);
    const int buf_idx = ctx->layer_idx & 1;

    const int8_t *w_qkv_i8 = nullptr; const float *w_qkv_sc = nullptr;
    const int8_t *w_z_i8   = nullptr; const float *w_z_sc   = nullptr;
    if (ctx->w_z_data == nullptr) {
        gdn_mid::gdn_i8_weight_ptrs(ctx->w_qkv_data, N_qkvz, K, w_qkv_i8, w_qkv_sc);
        w_z_i8 = w_qkv_i8 + size_t(N_qkv) * K;
        w_z_sc = w_qkv_sc + N_qkv;
    } else {
        gdn_mid::gdn_i8_weight_ptrs(ctx->w_qkv_data, N_qkv, K, w_qkv_i8, w_qkv_sc);
        gdn_mid::gdn_i8_weight_ptrs(ctx->w_z_data, N_z, K, w_z_i8, w_z_sc);
    }

    const void *w_beta_ptr = ctx->w_beta_data;
    const void *w_alpha_ptr = ctx->w_alpha_data;
    const float *w_beta_sc = nullptr, *w_alpha_sc = nullptr;
    if (ctx->ba_f32) {
        if (w_alpha_ptr == nullptr) w_alpha_ptr = static_cast<const float *>(w_beta_ptr) + size_t(hv) * K;
    } else if (w_alpha_ptr == nullptr) {
        const int8_t *ba_i8 = nullptr;
        gdn_mid::gdn_i8_weight_ptrs(ctx->w_beta_data, 2 * hv, K, ba_i8, w_beta_sc);
        w_beta_ptr  = ba_i8;
        w_alpha_ptr = ba_i8 + size_t(hv) * K;
        w_alpha_sc  = w_beta_sc + hv;
    } else {
        const int8_t *b_i8 = nullptr, *a_i8 = nullptr;
        gdn_mid::gdn_i8_weight_ptrs(ctx->w_beta_data, hv, K, b_i8, w_beta_sc);
        gdn_mid::gdn_i8_weight_ptrs(ctx->w_alpha_data, hv, K, a_i8, w_alpha_sc);
        w_beta_ptr  = b_i8;
        w_alpha_ptr = a_i8;
    }

    const int8_t *w_out_i8 = nullptr; const float *w_out_sc = nullptr;
    gdn_mid::gdn_i8_weight_ptrs(ctx->w_out_data, K, N_z, w_out_i8, w_out_sc);

    int8_t *x_i8 = nullptr; __half *x_blk_sc = nullptr;
    gdn_mid::gdn_i8_blk64_act_ptrs(qx_blk64->data, rows, K, x_i8, x_blk_sc);

    gdn_mid::GdnMidArgs args{};
    args.w_qkv_i8          = w_qkv_i8;
    args.w_qkv_sc          = w_qkv_sc;
    args.w_z_i8            = w_z_i8;
    args.w_z_sc            = w_z_sc;
    args.w_beta            = w_beta_ptr;
    args.w_beta_sc         = w_beta_sc;
    args.w_alpha           = w_alpha_ptr;
    args.w_alpha_sc        = w_alpha_sc;
    args.w_out_i8          = w_out_i8;
    args.w_out_sc          = w_out_sc;
    args.x_f32             = static_cast<const float *>(x_f32->data);
    args.x_i8              = x_i8;
    args.x_blk_sc          = x_blk_sc;
    args.conv_w            = ctx->conv_w;
    args.conv_bank         = static_cast<float *>(conv_bank->data);
    args.conv_back         = static_cast<const int32_t *>(conv_back->data);
    args.bias              = ctx->bias;
    args.decay             = ctx->decay;
    args.norm_w            = ctx->norm_w;
    args.state_bank        = static_cast<float *>(state_bank->data);
    args.state_back        = static_cast<const int *>(state_back->data);
    args.active_rows       = active ? static_cast<const int *>(active->data) : nullptr;
    args.tree_rows         = tree_t ? static_cast<const DFlashTreeRow *>(tree_t->data) : nullptr;
    args.tree_state_buf    = tree_t ? ws.tree_state_buf : nullptr;
    args.qkvz_buf          = ws.qkvz_buf[buf_idx];
    args.y_i8_buf          = ws.y_i8_buf[buf_idx];
    args.y_sc_buf          = ws.y_sc_buf[buf_idx];
    args.out               = static_cast<float *>(out->data);
    args.sync              = &ws.sync[ctx->layer_idx & (gdn_mid::kMaxSyncLayers - 1)];
    args.K                 = K;
    args.hk                = hk;
    args.hv                = hv;
    args.rows              = rows;
    args.conv_slot_stride  = int(conv_bank->nb[1] / sizeof(float));
    args.state_slot_stride = int(state_bank->nb[1] / sizeof(float));
    args.record_slots      = ctx->record_slots;
    args.eps               = ctx->eps;
    args.ba_f32            = ctx->ba_f32;
    args.sigmoid_gate      = ctx->sigmoid_gate;

    const int grid = ws.sm_count;
    if (tree_t) {
        if (ctx->record_slots > 0) {
            launch_pdl(gdn_mid::gdn_mid_chain_kernel<true, true>, dim3(grid), dim3(512), gdn_mid::kDynSmemBytes, stream, args);
        } else {
            launch_pdl(gdn_mid::gdn_mid_chain_kernel<false, true>, dim3(grid), dim3(512), gdn_mid::kDynSmemBytes, stream, args);
        }
    } else if (ctx->record_slots > 0) {
        launch_pdl(gdn_mid::gdn_mid_chain_kernel<true, false>, dim3(grid), dim3(512), gdn_mid::kDynSmemBytes, stream, args);
    } else {
        launch_pdl(gdn_mid::gdn_mid_chain_kernel<false, false>, dim3(grid), dim3(512), gdn_mid::kDynSmemBytes, stream, args);
    }
}
} // anonymous namespace

ggml_tensor *gdn_mid_chain(ggml_context *ctx, int layer_idx,
                           ggml_tensor *w_qkv, ggml_tensor *w_z,
                           ggml_tensor *w_beta, ggml_tensor *w_alpha, bool ba_f32, ggml_tensor *w_out,
                           ggml_tensor *x_f32, ggml_tensor *qx_blk64,
                           ggml_tensor *conv_w, ggml_tensor *conv_bank, ggml_tensor *conv_back,
                           ggml_tensor *bias, ggml_tensor *decay, ggml_tensor *norm_w,
                           ggml_tensor *state_bank, ggml_tensor *state_back,
                           ggml_tensor *active_rows, int hk, int hv,
                           float epsilon, bool sigmoid_gate, int record_slots,
                           ggml_tensor *tree_rows) {
    GGML_ASSERT(w_qkv && w_beta && w_out && x_f32 && qx_blk64);
    if (tree_rows) gdn_mid::ensure_tree_state(hv);
    ggml_tensor *srcs[8]{x_f32, qx_blk64, conv_bank, conv_back, state_bank, state_back, nullptr, nullptr};
    int n_srcs = 6;
    if (active_rows) srcs[n_srcs++] = active_rows;
    if (tree_rows)   srcs[n_srcs++] = tree_rows;
    auto *out = ggml_custom_4d(ctx, GGML_TYPE_F32, x_f32->ne[0], x_f32->ne[1], 1, 1,
                               srcs, n_srcs, invalid_backend, 1, nullptr);
    GdnMidNodeCtx info{
        layer_idx, w_qkv->data, w_z ? w_z->data : nullptr,
        w_beta->data, w_alpha ? w_alpha->data : nullptr, w_out->data,
        static_cast<const float *>(conv_w->data),
        static_cast<const float *>(bias->data),
        static_cast<const float *>(decay->data),
        static_cast<const float *>(norm_w->data),
        int(x_f32->ne[0]), hk, hv, record_slots, epsilon, ba_f32, sigmoid_gate,
        active_rows != nullptr, tree_rows != nullptr
    };
    qwenedge_cuda_attach(out, launch_gdn_mid_chain, alloc_gdn_mid_ctx(info), /*capturable=*/true);
    ggml_set_name(out, "gdn_mid_chain");
    return out;
}
void cuda_warmup_gdn_ops() {
    cudaFuncAttributes attr{};
    cudaFuncGetAttributes(&attr, restore128);
    cudaFuncGetAttributes(&attr, gate_norm128_i8_kernel<false>);
    cudaFuncGetAttributes(&attr, gate_norm128_i8_kernel<true>);
    cudaGetLastError();
}
} // namespace qwenedge::native