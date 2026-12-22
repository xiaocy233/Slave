#include "tree.hpp"
#include "dispatch.hpp"
#include "graph/dflash_tree_abi.h"
#include "ggml-cuda/common.cuh"
#include <cmath>
#include <cstring>

namespace qwenedge::native {
namespace {
using Tensor = ggml_tensor;
void require_cuda(Tensor *, int, int, void *) { GGML_ABORT("CUDA tree node scheduled on CPU"); }

template<class T>
__device__ void compact(T *data, const int *control, const uint32_t *d, unsigned col) {
    const size_t width = d[3];
    const int kind = d[2], count = control[2];
    if (col >= width) return;
    if (kind == 2) {
        // Convolutions store snapshots in reverse physical order.
        const int slot = control[1] - 1 - control[4 + count - 1];
        if (slot) data[col] = data[size_t(slot)*width + col];
        return;
    }
    if (kind == 1) data += size_t(control[0]) * width;
    if (kind == 3) data += d[4] + size_t(control[3]) * d[5] * width;
    // The path is strictly increasing and starts at zero. A thread owns one
    // column, so forward compaction never overwrites a future source.
    for (int i = 1; i < count; ++i) {
        const int src = control[4 + i];
        if (src != i) data[i*width + col] = data[src*width + col];
    }
}
__global__ void commit_rows(char *base, const int *control, const uint32_t *table, int *done) {
    const uint32_t *d = table + 8 * blockIdx.x;
    auto *data = base + ((uint64_t(d[1]) << 32) | d[0]);
    const unsigned col = d[7] + threadIdx.x;
    if (d[6] == 2) compact(reinterpret_cast<uint8_t *>(data), control, d, col);
    else if (d[6] == 1) compact(reinterpret_cast<uint16_t *>(data), control, d, col);
    else compact(reinterpret_cast<uint32_t *>(data), control, d, col);
    if (!blockIdx.x && !threadIdx.x) *done = 0;
}
__global__ void path_peaks(const float *peaks, const int *path, float *out, int width, int length) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= width) return;
    float peak = -INFINITY;
    for (int i = 0; i < length; ++i) peak = fmaxf(peak, peaks[path[i] * width + tile]);
    out[tile] = peak;
}
__global__ void mask_rows(const int *pos, const DFlashTreeRow *tree, const uint16_t *selected,
                          uint16_t *out, int window, int sliding) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= window) return;
    const int local = col - pos[0];
    const bool ancestor = local < 0 || (local <= row && (tree[row].ancestors & (1u << local)));
    const int logical = local < 0 || !ancestor ? col : pos[0] + tree[local].depth;
    const bool visible = ancestor && (!sliding || logical + sliding > pos[row]);
    out[row*window+col] = !visible ? 0xfc00 : selected ? selected[row*window+logical] : 0;
}

// Existing pooled keys cover complete groups before this block. Only a
// group completed by a speculative ancestor needs a branch-local score.
__global__ void branch_scores(const float *scores, const float *query, const float *pending,
                              const __half *ring, const float *gamma, const int *pos,
                              const DFlashTreeRow *tree, float *out, int groups, int heads,
                              int ring_size, int rot, float eps, float theta, int q_stride, int q_row) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int first = pos[0] / 4, end = (pos[row] + 1) / 4;
    for (int i = tid; i < groups; i += 128)
        if (i < first || i >= end) out[row*groups+i] = scores[row*groups+i];
    __shared__ float partial[4], normalized[128];
    for (int g = first; g < end; ++g) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = 4*g+j;
            if (p < pos[0]) sum += __half2float(ring[(p % ring_size)*128+tid]);
            else {
                unsigned bits = tree[row].ancestors;
                for (int k = pos[0]; k < p; ++k) bits &= bits-1;
                const int src = __ffs(bits)-1;
                sum += __half2float(__float2half_rn(pending[src*128+tid]));
            }
        }
        const float mean = sum * 0.25f;
        const float square = warp_reduce_sum<32>(mean*mean);
        if (!lane) partial[warp] = square;
        __syncthreads();
        const float scale = rsqrtf((partial[0]+partial[1]+partial[2]+partial[3]) / 128.f + eps);
        normalized[tid] = mean * scale * gamma[tid];
        __syncthreads();
        float value = normalized[tid];
        if (tid < rot) {
            const int j = tid % (rot / 2);
            const float angle = float(g*4) * powf(theta, float(j));
            const float co = cosf(angle), si = sinf(angle);
            value = tid < rot/2 ? value*co - normalized[j+rot/2]*si : normalized[j]*si + value*co;
        }
        value = __half2float(__float2half_rn(value));
        float total = 0.f;
        __syncthreads();
        for (int h = 0; h < heads; ++h) {
            const float dot = warp_reduce_sum<32>(value * query[row*q_row+h*q_stride+tid]);
            if (!lane) partial[warp] = dot;
            __syncthreads();
            if (!tid) total += fmaxf(0.f, partial[0]+partial[1]+partial[2]+partial[3]);
            __syncthreads();
        }
        if (!tid) out[row*groups+g] = total;
    }
}
__global__ void tree_cells_kernel(int *__restrict__ out, const int *__restrict__ selected,
                                  const int *__restrict__ positions, const DFlashTreeRow *__restrict__ tree,
                                  int n_sel, int rows) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= n_sel || y >= rows) return;
    int cell = selected[size_t(y) * n_sel + x];
    const int start = positions[0];
    if (cell >= start) {
        const int depth = cell - start;
        cell = -1;
        uint32_t bits = tree[y].ancestors;
        while (bits) {
            const int row = __ffs(bits) - 1;
            bits &= bits - 1;
            if (int(tree[row].depth) == depth) {
                cell = start + row;
                break;
            }
        }
    }
    out[size_t(y) * n_sel + x] = cell;
}
__global__ void tree_dense_cells_kernel(int *__restrict__ out, const int *__restrict__ positions,
                                        const DFlashTreeRow *__restrict__ tree, int width, int rows) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    if (x >= width || y >= rows) return;
    const int start = positions[0];
    const int row = x - start;
    const bool visible = (row < 0) || (row < rows && ((tree[y].ancestors & (1u << uint32_t(row))) != 0u));
    out[size_t(y) * width + x] = visible ? x : -1;
}
} // namespace

Tensor *cuda_tree_path_peaks(ggml_context *c, Tensor *peaks, Tensor *path) {
    Tensor *args[]{peaks, path};
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, peaks->ne[0], 1, 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(t, [](Tensor *y, cudaStream_t stream, void *) {
        path_peaks<<<(y->ne[0] + 127) / 128, 128, 0, stream>>>(
            static_cast<const float *>(y->src[0]->data), static_cast<const int *>(y->src[1]->data),
            static_cast<float *>(y->data), int(y->ne[0]), int(y->src[1]->ne[0]));
    }, nullptr);
    return t;
}
Tensor *cuda_tree_commit(ggml_context *c, Tensor *storage, Tensor *control, Tensor *table) {
    Tensor *args[]{storage,control,table};
    auto *t = ggml_custom_4d(c,GGML_TYPE_I32,1,1,1,1,args,3,require_cuda,1,nullptr);
    qwenedge_cuda_attach(t, [](Tensor *y, cudaStream_t stream, void *) {
        commit_rows<<<y->src[2]->ne[1],256,0,stream>>>(static_cast<char *>(y->src[0]->data),
            static_cast<const int *>(y->src[1]->data), static_cast<const uint32_t *>(y->src[2]->data),
            static_cast<int *>(y->data));
    },nullptr);
    return t;
}
Tensor *cuda_tree_mask(ggml_context *c, Tensor *pos, Tensor *tree, int window, int sliding, Tensor *selected) {
    Tensor *args[]{pos,tree,selected};
    auto *t = ggml_custom_4d(c,GGML_TYPE_F16,window,ggml_nelements(pos),1,1,args,selected ? 3 : 2,require_cuda,1,nullptr);
    t->op_params[6] = sliding;
    qwenedge_cuda_attach(t, [](Tensor *y, cudaStream_t stream, void *) {
        mask_rows<<<dim3((y->ne[0]+255)/256,y->ne[1]),256,0,stream>>>(
            static_cast<const int *>(y->src[0]->data), static_cast<const DFlashTreeRow *>(y->src[1]->data),
            y->src[2] ? static_cast<const uint16_t *>(y->src[2]->data) : nullptr,
            static_cast<uint16_t *>(y->data), int(y->ne[0]), y->op_params[6]);
    },nullptr);
    return t;
}
Tensor *cuda_tree_index_scores(ggml_context *c, Tensor *scores, Tensor *q, Tensor *pending, Tensor *ring,
                                Tensor *gamma, Tensor *pos, Tensor *tree, int rot, float eps, float base) {
    GGML_ASSERT(q->ne[0] == 128 && ring->ne[0] == 128 && pending->ne[0] == 128 && ggml_is_contiguous(pending) &&
                pending->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32 && rot > 0 && rot <= 128 && !(rot & 1));
    Tensor *args[]{scores,q,pending,ring,gamma,pos,tree};
    auto *t = ggml_custom_4d(c,GGML_TYPE_F32,scores->ne[0],scores->ne[1],1,1,args,7,require_cuda,1,nullptr);
    t->op_params[6] = rot;
    const float theta = std::pow(base,-2.f/float(rot));
    std::memcpy(t->op_params+7,&eps,4);
    std::memcpy(t->op_params+14,&theta,4);
    qwenedge_cuda_attach(t, [](Tensor *y, cudaStream_t stream, void *) {
        auto fp = [&](int i) { return static_cast<const float *>(y->src[i]->data); };
        float eps, theta;
        std::memcpy(&eps,y->op_params+7,4);
        std::memcpy(&theta,y->op_params+14,4);
        auto *q = y->src[1];
        branch_scores<<<y->ne[1],128,0,stream>>>(fp(0),fp(1),fp(2),static_cast<const __half *>(y->src[3]->data),
            fp(4),static_cast<const int *>(y->src[5]->data),static_cast<const DFlashTreeRow *>(y->src[6]->data),
            static_cast<float *>(y->data),int(y->ne[0]),int(q->ne[1]),int(y->src[3]->ne[1]),y->op_params[6],eps,theta,
            int(q->nb[1]/sizeof(float)),int(q->nb[2]/sizeof(float)));
    },nullptr);
    return t;
}
Tensor *cuda_tree_cells(ggml_context *c, Tensor *selected, Tensor *pos, Tensor *tree) {
    Tensor *args[]{selected, pos, tree};
    auto *t = ggml_custom_4d(c, GGML_TYPE_I32, selected->ne[0], selected->ne[1], 1, 1, args, 3, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(t, [](Tensor *y, cudaStream_t stream, void *) {
        const int n_sel = int(y->ne[0]), rows = int(y->ne[1]);
        tree_cells_kernel<<<dim3((n_sel + 255) / 256, rows), 256, 0, stream>>>(
            static_cast<int *>(y->data), static_cast<const int *>(y->src[0]->data),
            static_cast<const int *>(y->src[1]->data), static_cast<const DFlashTreeRow *>(y->src[2]->data),
            n_sel, rows);
    }, nullptr);
    ggml_set_name(t, "cuda_tree_cells");
    return t;
}
Tensor *cuda_tree_dense_cells(ggml_context *c, Tensor *pos, Tensor *tree, int window) {
    Tensor *args[]{pos, tree};
    const int rows = int(ggml_nelements(pos));
    auto *t = ggml_custom_4d(c, GGML_TYPE_I32, window, rows, 1, 1, args, 2, require_cuda, 1, nullptr);
    qwenedge_cuda_attach(t, [](Tensor *y, cudaStream_t stream, void *) {
        const int width = int(y->ne[0]), rows = int(y->ne[1]);
        tree_dense_cells_kernel<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(
            static_cast<int *>(y->data), static_cast<const int *>(y->src[0]->data),
            static_cast<const DFlashTreeRow *>(y->src[1]->data), width, rows);
    }, nullptr);
    ggml_set_name(t, "cuda_tree_dense_cells");
    return t;
}
} // namespace qwenedge::native
