#include "dispatch.hpp"
#include "gdn_conv.hpp"
#include "graph/dflash_tree_abi.h"
#include <cuda_runtime.h>
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/unary.cuh"

namespace qwenedge::native {
namespace {
// One thread owns every rollback slot for a channel. All three source values
// are loaded before a possibly aliased slot is overwritten.
template <bool Normalize>
__global__ void history_conv4(const float *qkv, int row_stride, const float *weights, float *bank,
                              int slot_stride, const int32_t *back, float *out, int channels, int rows,
                              int qk_channels, float eps, float inv_head, const DFlashTreeRow *tree) {
    __shared__ float sums[4];
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels)
        return;
    const float *start = bank + (*back) * slot_stride + 3 * ch;
    float a = start[0], b = start[1], c = start[2];
    const float4 w = reinterpret_cast<const float4 *>(weights)[ch];
    for (int t = 0; t < rows; ++t) {
        if (tree && t) {
            // Each thread owns all branch snapshots of its channel.
            const float *parent = bank + (rows - 1 - tree[t].parent) * slot_stride + 3 * ch;
            a = parent[0]; b = parent[1]; c = parent[2];
        }
        const float x = qkv[t * row_stride + ch];
        float h = 0.f;
        h += w.x * a;
        h += w.y * b;
        h += w.z * c;
        h += w.w * x;
        h += 0.f;
        float value = ggml_cuda_op_silu_single(h);
        if constexpr (Normalize) {
            if (blockIdx.x * blockDim.x < qk_channels) {
                float total = block_reduce<block_reduce_method::SUM, 128>(value * value, sums);
                const float inv = rsqrtf(total * (1.f / 128.f) + eps);
                value = inv_head * (inv * value);
                __syncthreads();
            }
        }
        out[t * channels + ch] = value;
        float *dst = bank + (rows - 1 - t) * slot_stride + 3 * ch;
        dst[0] = b;
        dst[1] = c;
        dst[2] = x;
        a = b;
        b = c;
        c = x;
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
        history_conv4<Normalize><<<(channels + threads - 1) / threads, threads, 0, stream>>>(
            static_cast<const float *>(qkv->data), int(qkv->nb[1] / sizeof(float)),
            static_cast<const float *>(weights->data), static_cast<float *>(bank->data),
            int(bank->nb[1] / sizeof(float)), static_cast<const int32_t *>(out->src[3]->data),
            static_cast<float *>(out->data), channels, int(out->ne[1]), qk_channels, eps / 128.f,
            1.f / std::sqrt(128.f), out->src[4] ? static_cast<const DFlashTreeRow *>(out->src[4]->data) : nullptr);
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
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float a = attn[i];
    float total = block_reduce<block_reduce_method::SUM, 128>(a * a, sums);
    const float inv = rsqrtf(total * (1.f / 128.f) + eps);
    const float g = gate[(blockIdx.x / heads) * gate_stride + (blockIdx.x % heads) * 128 + threadIdx.x];
    const float value = (inv * a * w[threadIdx.x]) * (sigmoid ? 1.f / (1.f + expf(-g)) : ggml_cuda_op_silu_single(g));
    if constexpr (Pack) {
        const float maximum = warp_reduce_max<32>(fabsf(value)), sum = warp_reduce_sum<32>(value);
        const float d = maximum/127.f;
        auto &block = static_cast<block_q8_1 *>(out)[i/32];
        block.qs[i%32] = maximum == 0.f ? 0 : int8_t(roundf(value/d));
        if (!(i%32)) block.ds = make_half2(d,sum);
    } else static_cast<float *>(out)[i] = value;
}
void launch_gate(ggml_tensor *out, cudaStream_t stream, void *) {
    float eps;
    std::memcpy(&eps, out->op_params + 6, sizeof eps);
    auto kernel = out->type == GGML_TYPE_I8 ? gate_norm128<true> : gate_norm128<false>;
    kernel<<<ggml_nelements(out->src[0]) / 128, 128, 0, stream>>>(
        static_cast<const float *>(out->src[0]->data), static_cast<const float *>(out->src[1]->data),
        static_cast<const float *>(out->src[2]->data), out->data, eps, int(out->src[0]->ne[1]),
        int(out->src[1]->nb[2] / sizeof(float)), out->op_params[7] != 0);
}

__global__ void prepare_decay(const float *alpha, const float *beta, const float *bias, const float *weight,
                              float2 *gates, int heads, int rows, int alpha_stride, int beta_stride) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= heads * rows)
        return;
    const int row = index / heads, head = index % heads;
    const float x = alpha[row * alpha_stride + head] + bias[head];
    const float soft = x > 20.f ? x : logf(1.f + expf(x));
    gates[index] =
        make_float2(expf(soft * weight[head]), 1.f / (1.f + expf(-beta[row * beta_stride + head])));
}

// A warp owns an entire column across all speculative rows. The selected slot
// can alias an output slot because no other warp ever writes this column.
__device__ __forceinline__ float gdn_update(float state,float decay,float key,float delta) {
    return decay*state + key*delta;
}
__device__ __forceinline__ void restore_column(float (&state)[4],const float *bank,const int *ctrl,
                                              int heads,int slots,int head,int col,int lane) {
    const int index=(head*128+col)*128+lane;
#pragma unroll
    for(int j=0;j<4;++j) state[j]=bank[index+32*j];
    const float *records=bank+heads*128*128;
    const int keep=ctrl[0]-ctrl[2], half=ctrl[1];
    for(int t=1;t<keep;++t) {
        const float *rec=records+((half*slots+t)*heads+head)*260;
#pragma unroll
        for(int j=0;j<4;++j) state[j]=gdn_update(state[j],rec[256],rec[lane+32*j],rec[128+col]);
    }
}
__global__ void restore128(const float *bank,const int *ctrl,float *out,int heads,int slots) {
    const int head=blockIdx.y,col=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
    float state[4];
    restore_column(state,bank,ctrl,heads,slots,head,col,lane);
#pragma unroll
    for(int j=0;j<4;++j) out[(head*128+col)*128+lane+32*j]=state[j];
}
template<bool Records, bool Tree>
__global__ void step128(const float *mixed, const float2 *gates, float *bank, const int *back, float *attn,
                        int channels, int groups, int heads, int rows, int slot_stride, float scale,
                        const int *active,int record_slots,const DFlashTreeRow *tree) {
    const int head = blockIdx.y, col = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    const int group = head % groups;
    const int bank_offset = (head * 128 + col) * 128 + lane;
    float state[4];
    if constexpr (Records) restore_column(state,bank,back,heads,record_slots,head,col,lane);
    else {
        const float *src = bank + *back * slot_stride + bank_offset;
#pragma unroll
        for (int j = 0; j < 4; ++j) state[j] = src[j*32];
    }
    const int live = active ? *active : rows;
    // Registers hold the seven possible parent columns. The persistent
    // state still uses the compact anchor + alternating update tapes.
    float parent_state[7][4];
    for (int t = 0; t < live; ++t) {
        if constexpr (Tree) if (t && tree[t].parent != t-1) {
#pragma unroll
            for (int i=0; i<7; ++i)
                if (tree[t].parent == i)
                    for (int j=0; j<4; ++j) state[j] = parent_state[i][j];
        }
        const float *q = mixed + t * channels + group * 128 + lane;
        const float *k = q + groups * 128;
        const float v = mixed[t * channels + (2 * groups + head) * 128 + col];
        const float2 gate = gates[t * heads + head];
        float key[4], query[4], partial = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            key[j] = k[j * 32];
            query[j] = q[j * 32];
            partial += state[j] * key[j];
        }
        const float delta = (v - gate.x * warp_reduce_sum<32>(partial)) * gate.y;
        partial = 0.f;
        float *out = bank + (Records ? 0 : rows - 1 - t) * slot_stride + bank_offset;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            state[j] = gdn_update(state[j],gate.x,key[j],delta);
            partial += state[j] * query[j];
            if (!Records || t == 0) out[j * 32] = state[j];
        }
        if constexpr (Tree) {
#pragma unroll
            for (int i=0; i<7; ++i)
                if (t == i)
                    for (int j=0; j<4; ++j) parent_state[i][j] = state[j];
        }
        if constexpr (Records) if (t>0) {
            float *rec=bank+heads*128*128+(((1-back[1])*record_slots+t)*heads+head)*260;
            if (!col) {
                for(int j=0;j<4;++j) rec[lane+32*j]=key[j];
                if(!lane) rec[256]=gate.x;
            }
            if(!lane) rec[128+col]=delta;
        }
        const float value = warp_reduce_sum<32>(partial);
        if (!lane)
            attn[(t * heads + head) * 128 + col] = value * scale;
    }
    if (!lane)
        for (int t = live; t < rows; ++t)
            attn[(t * heads + head) * 128 + col] = 0.f;
}

void launch_step(ggml_tensor *out, cudaStream_t stream, void *) {
    const auto *mixed = out->src[0], *alpha = out->src[1], *beta = out->src[2];
    const auto *bank = out->src[5];
    auto fp = [](const ggml_tensor *v) { return static_cast<const float *>(v->data); };
    const int rows = int(mixed->ne[1]), heads = int(alpha->ne[0]), channels = int(mixed->ne[0]);
    auto *attn = static_cast<float *>(out->data);
    auto *gates = reinterpret_cast<float2 *>(attn + 128 * heads * rows);
    prepare_decay<<<(heads * rows + 127) / 128, 128, 0, stream>>>(
        fp(alpha), fp(beta), fp(out->src[3]), fp(out->src[4]), gates, heads, rows,
        int(alpha->nb[1] / sizeof(float)), int(beta->nb[1] / sizeof(float)));
    auto run=[&]<bool Records, bool Tree>() {step128<Records, Tree><<<dim3(32, heads), dim3(32, 4), 0, stream>>>(
        fp(mixed), gates, static_cast<float *>(bank->data), static_cast<const int *>(out->src[6]->data), attn,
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
                       ggml_tensor *back, int qk_channels, float eps, ggml_tensor *tree) {
    GGML_ASSERT(qkv->type == GGML_TYPE_F32 && qkv->nb[0] == sizeof(float) && weights->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(weights) && weights->ne[0] == 4 && weights->ne[1] == qkv->ne[0] &&
                bank->type == GGML_TYPE_F32 && bank->nb[0] == sizeof(float) &&
                bank->ne[0] == 3 * qkv->ne[0] && bank->ne[1] >= qkv->ne[1] && back->type == GGML_TYPE_I32 &&
                ggml_nelements(back) == 1);
    ggml_tensor *inputs[]{qkv, weights, bank, back, tree};
    auto *out = ggml_custom_4d(ctx, GGML_TYPE_F32, qkv->ne[0], qkv->ne[1], 1, 1, inputs, tree ? 5 : 4, invalid_backend,
                               1, nullptr);
    out->op_params[6] = qk_channels;
    std::memcpy(out->op_params + 7, &eps, sizeof eps);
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
} // namespace qwenedge::native
