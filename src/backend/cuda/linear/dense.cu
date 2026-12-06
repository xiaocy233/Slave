#include "dense.hpp"
#include "backend/cuda/dispatch.hpp"
#include "q6_compact.cuh"
#include "offload/registered_weights.hpp"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include <cstdlib>
#include <cub/block/block_radix_sort.cuh>
#include "q8_panel.cuh"
#include "q6_planes.cuh"
#include "q8_long.cuh"
#include "q8_shared.cuh"
#include "q8_planes.cuh"

namespace slave::native {
namespace {
void require_cuda(Tensor *, int, int, void *) { GGML_ABORT("Q6 projection requires CUDA"); }

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// One warp owns an output row. Load each eight-weight group once for the
// entire verification prefix. Warps in a block share the packed input rows.
template<int Tokens>
__global__ void q8_small_rows(const block_q8_0 *w, const block_q8_1 *x, float *out, int blocks, int rows) {
    extern __shared__ int input_words[];
    constexpr int words = sizeof(block_q8_1)/sizeof(int);
    for (int i = threadIdx.x; i < blocks*Tokens*words; i += blockDim.x)
        input_words[i] = reinterpret_cast<const int *>(x)[i];
    __syncthreads();
    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int pair = 2*(lane%4);
    const auto *input = reinterpret_cast<const block_q8_1 *>(input_words);
    float sum[Tokens]{};
    for (int i=lane/4; i<blocks; i+=8) {
        const auto &weight = w[size_t(row)*blocks+i];
        int v[2] = {get_int_b2(weight.qs,pair), get_int_b2(weight.qs,pair+1)};
        const float d = __half2float(weight.d);
#pragma unroll
        for (int t=0; t<Tokens; ++t) {
            const auto &q = input[t*blocks+i];
            int u[2] = {get_int_b4(q.qs,pair), get_int_b4(q.qs,pair+1)};
            sum[t] += vec_dot_q8_0_q8_1_impl<float,2>(v,u,d,__low2float(q.ds));
        }
    }
#pragma unroll
    for (int t=0; t<Tokens; ++t) {
        const float value = warp_reduce_sum<32>(sum[t]);
        if (!lane) out[t*rows+row] = value;
    }
}

// The HC low rank is 256. All eight Q8 blocks of one output row
// fit in a subwarp. Consume four branches while the scores are local.
template<int Tokens>
__global__ void mix_hc_rows(const block_q8_0 *w, const block_q8_1 *x, const float *normalized, float *out) {
    constexpr int hidden = 2048, blocks = 8, features = 4, branches = 4;
    constexpr int words = features*blocks*sizeof(block_q8_0)/sizeof(uint4);
    __shared__ uint4 tile[branches][words];
    __shared__ float gate[Tokens][branches][features];
    const int tid = threadIdx.x, first = blockIdx.x*features;
    for (int k = tid; k < branches*words; k += blockDim.x) {
        const auto *base = reinterpret_cast<const uint4 *>(w + (size_t(k/words)*hidden + first)*blocks);
        tile[k/words][k%words] = base[k%words];
    }
    __syncthreads();
    const int b = tid/blocks/features, f = (tid/blocks)%features, lane = tid%blocks;
    const auto &row = reinterpret_cast<const block_q8_0 *>(tile[b])[f*blocks+lane];
    int weights[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) weights[j] = get_int_b2(row.qs,j);
    const float scale = __half2float(row.d);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const auto &a = x[t*blocks+lane];
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = __dp4a(weights[j], get_int_b4(a.qs,j), dot);
        const float score = warp_reduce_sum<blocks>(dot*(scale*__low2float(a.ds)));
        if (!lane) gate[t][b][f] = 1.f / (1.f + expf(-score));
    }
    __syncthreads();
    if (tid < features*Tokens) {
        const int t = tid/features, col = first + tid%features;
        float sum = 0;
#pragma unroll
        for (int j = 0; j < branches; ++j)
            sum = fmaf(normalized[(t*branches+j)*hidden+col],gate[t][j][tid%features],sum);
        out[t*hidden+col] = .25f*sum;
    }
}
void launch_hc_mix(Tensor *out, cudaStream_t stream, void *) {
    auto run = [&]<int T>() {
        mix_hc_rows<T><<<512,128,0,stream>>>(static_cast<const block_q8_0 *>(out->src[0]->data),
            static_cast<const block_q8_1 *>(out->src[1]->data),static_cast<const float *>(out->src[2]->data),
            static_cast<float *>(out->data));
    };
    switch (out->ne[1]) {
    case 1: run.template operator()<1>(); break;
    case 2: run.template operator()<2>(); break;
    case 3: run.template operator()<3>(); break;
    case 4: run.template operator()<4>(); break;
    default: GGML_ABORT("Unsupported HC row count");
    }
}
void launch_q8_rows(Tensor *out, cudaStream_t stream, void *) {
    const auto *weight = out->src[0];
    const int blocks = int(weight->ne[0]/32), rows = int(weight->ne[1]), nt = int(out->ne[1]);
    const size_t shared = size_t(nt)*blocks*sizeof(block_q8_1);
    auto launch = [&]<int N>() {
        q8_small_rows<N><<<(rows+3)/4,128,shared,stream>>>(
            static_cast<const block_q8_0 *>(weight->data), static_cast<const block_q8_1 *>(out->src[1]->data),
            static_cast<float *>(out->data), blocks, rows);
    };
    switch (nt) {
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    default: GGML_ABORT("Unsupported Q8 verification row count");
    }
    check(cudaPeekAtLastError());
}

void launch_standard(Tensor *out, cudaStream_t stream, void *) {
    auto *q = static_cast<const block_q8_1 *>(out->src[0]->data);
    auto *w = static_cast<const block_q6_K *>(out->src[1]->data);
    auto *y = static_cast<float *>(out->data);
    auto *live = out->src[2] ? static_cast<const int *>(out->src[2]->data) : nullptr;
    const int k = int(out->src[1]->ne[0]), rows = int(out->ne[0]);
    switch (out->ne[1]) {
    case 1:
        if (k == 2048) {
            raw_q6::vocabulary_one<8><<<rows / 8, 256, 0, stream>>>(w, q, y);
        } else {
            raw_q6::standard_width<1>(w, q, y, k, rows, live, stream);
        }
        break;
    case 2:
        raw_q6::standard_width<2>(w, q, y, k, rows, live, stream);
        break;
    case 3:
        raw_q6::standard_width<3>(w, q, y, k, rows, live, stream);
        break;
    case 4: {
        static const int minimum_rows = [] {
            const char *value = std::getenv("SLAVE_Q6_WARP_ROWS");
            return value ? std::max(16, std::atoi(value)) : INT_MAX;
        }();
        if (k == 2048 && rows >= minimum_rows)
            raw_q6::four_token_rows<8><<<rows / 8, 256, 0, stream>>>(w, q, y, rows, live);
        else if (k == 4096 && rows >= minimum_rows)
            raw_q6::four_token_rows<16><<<rows / 8, 256, 0, stream>>>(w, q, y, rows, live);
        else
            raw_q6::standard_width<4>(w, q, y, k, rows, live, stream);
        break;
    }
    case 5:
        raw_q6::standard_width<5>(w, q, y, k, rows, live, stream);
        break;
    case 6:
        raw_q6::standard_width<6>(w, q, y, k, rows, live, stream);
        break;
    case 7:
        raw_q6::standard_width<7>(w, q, y, k, rows, live, stream);
        break;
    case 8:
        raw_q6::standard_width<8>(w, q, y, k, rows, live, stream);
        break;
    default:
        GGML_ABORT("invalid Q6 tile width");
    }
    check(cudaPeekAtLastError());
}

} // namespace

class MappedEmbedding {
  public:
    RegisteredWeights storage;
    Tensor *weight = nullptr;
    const void *device = nullptr;
};

std::shared_ptr<MappedEmbedding> map_token_embedding(Tensor *weight, const void *bytes) {
    if (!ggml_is_matrix(weight) || !ggml_is_contiguous(weight) ||
          (weight->type != GGML_TYPE_Q6_K && weight->type != GGML_TYPE_Q8_0 &&
           weight->type != GGML_TYPE_IQ4_NL)) return {};
    auto mapped = std::make_shared<MappedEmbedding>();
    mapped->storage.pin({{bytes, ggml_nbytes(weight)}});
    mapped->device = mapped->storage.alias(bytes, ggml_nbytes(weight));
    if (!mapped->device) return {};
    mapped->weight = weight;
    return mapped;
}

Tensor *mapped_embedding_rows(ggml_context *c, MappedEmbedding &mapped, Tensor *weight, Tensor *ids) {
    if (mapped.weight != weight || !ggml_is_vector(ids)) return nullptr;
    Tensor *args[]{ids};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[0], ids->ne[0], 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *user) {
        const auto &table = *static_cast<const MappedEmbedding *>(user);
        const auto *w = table.weight;
        const auto *ids = t->src[0];
        get_rows_cuda(table.device, w->type, static_cast<const int32_t *>(ids->data), t->data, t->type,
                      w->ne[0], w->nb[1], w->nb[2], w->nb[3], ids->ne[0], 1, 1,
                      ids->nb[0], ids->nb[1], ids->nb[2], t->nb[1], t->nb[2], t->nb[3], stream);
        check(cudaPeekAtLastError());
    }, &mapped);
    return out;
}

// Score template-independent vocabulary groups using the full verifier's
// logits. Only draft computation uses these groups, including after rollback.
__global__ void tile_peaks(const float *logits, int vocab, int rows, float *out, int width, int history) {
    const int tid = threadIdx.x, id = blockIdx.x * 128 + tid;
    float peak = -INFINITY;
    const int last = history ? int(blockIdx.y) + 1 : rows;
    const int first = history ? max(0, last - history) : 0;
    out += blockIdx.y * (vocab / width);
    for (int t = first; t < last; ++t) peak = fmaxf(peak, logits[t * vocab + id]);
    const int lanes = min(32, width);
    for (int step = lanes / 2; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (width <= 32) {
        if (!(tid & (width-1))) out[id / width] = peak;
        return;
    }
    __shared__ float warps[4];
    if (!(tid & 31)) warps[tid/32] = peak;
    __syncthreads();
    if (!(tid & (width-1))) {
        float v = fmaxf(warps[tid/32], warps[tid/32+1]);
        if (width == 128) v = fmaxf(v, fmaxf(warps[2], warps[3]));
        out[id / width] = v;
    }
}
__global__ void absolute_token(const int *local, const int *tiles, int *out, int width) {
    *out = tiles[*local / width] * width + *local % width;
}
// The packed maximum carries the FP32 logit in its high bits and the global token ID below.
__global__ void compact_tile_peaks(const unsigned long long *partial, int groups, int rows,
                                   float *out, int per_tile, int history) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= groups / per_tile) return;
    const int last = history ? int(blockIdx.y) + 1 : rows;
    const int first = history ? max(0, last - history) : 0;
    unsigned long long best = 0;
    for (int row = first; row < last; ++row)
        for (int i = 0; i < per_tile; ++i)
            best = max(best, partial[row * groups + tile * per_tile + i]);
    const unsigned ordered = best >> 32;
    out[blockIdx.y * (groups / per_tile) + tile] =
        best ? __uint_as_float(ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu)) : -INFINITY;
}
// A single CTA owns one destination row. The target has already emitted the
// exact maximum of each vocabulary group while computing its full argmax.
__global__ void select_tile_peaks(const unsigned long long *partial, int groups, int rows, int per_tile,
                                  int history, int keep, int *out) {
    constexpr int threads = 256, items = 8;
    using Sort = cub::BlockRadixSort<unsigned long long,threads,items>;
    __shared__ typename Sort::TempStorage storage;
    unsigned long long keys[items];
    const int tiles = groups/per_tile;
    const int end = history ? int(blockIdx.x)+1 : rows, first = history ? max(0,end-history) : 0;
#pragma unroll
    for (int j=0; j<items; ++j) {
        const int tile = threadIdx.x+j*threads;
        keys[j] = 0;
        if (tile >= tiles) continue;
        unsigned long long best = 0;
        for (int row=first; row<end; ++row)
            for (int g=0; g<per_tile; ++g)
                best = max(best,partial[row*groups+tile*per_tile+g]);
        unsigned score = best ? unsigned(best>>32) : 0x007fffffu; // ordered -infinity
        if (score==0x7fffffffu) score=0x80000000u; // signed zeros compare equally
        keys[j] = (static_cast<unsigned long long>(score)<<32) | ~unsigned(tile);
    }
    Sort(storage).SortDescendingBlockedToStriped(keys);
#pragma unroll
    for (int j=0; j<items; ++j) {
        const int rank = threadIdx.x+j*threads;
        if (rank < keep) out[blockIdx.x*keep+rank] = int(~unsigned(keys[j]));
    }
}
Tensor *select_partial_tiles(ggml_context *c, Tensor *partial, Tensor *dst, int per_tile, int history) {
    const auto tiles = partial->ne[0] / per_tile;
    if (tiles <= 1024 || tiles > 2048) {
        // The backend uses bitonic sorting on small rows, including its
        // ordering of ties. Preserve that order for the next draft graph.
        auto *peaks = vocabulary_partial_peaks(c,partial,per_tile,history);
        return ggml_cpy(c,ggml_argsort_top_k(c,peaks,dst->ne[0]),dst);
    }
    auto *out = ggml_custom_inplace(c,dst,&partial,1,require_cuda,1,nullptr);
    out->op_params[6]=per_tile;
    out->op_params[7]=history;
    slave_cuda_attach(out,[](Tensor *o,cudaStream_t stream,void *) {
        const auto *src=o->src[1];
        select_tile_peaks<<<unsigned(o->ne[1]),256,0,stream>>>(
            static_cast<const unsigned long long *>(src->data),int(src->ne[0]),int(src->ne[1]),
            o->op_params[6],o->op_params[7],int(o->ne[0]),static_cast<int *>(o->data));
        check(cudaPeekAtLastError());
    },nullptr);
    return out;
}
Tensor *vocabulary_partial_peaks(ggml_context *c, Tensor *partial, int per_tile, int history) {
    auto *peaks = ggml_custom_4d(c, GGML_TYPE_F32, partial->ne[0] / per_tile, history ? partial->ne[1] : 1,
                                1, 1, &partial, 1, require_cuda, 1, nullptr);
    peaks->op_params[6] = history;
    slave_cuda_attach(peaks, [](Tensor *t, cudaStream_t stream, void *) {
        auto *src = t->src[0];
        compact_tile_peaks<<<dim3((int(t->ne[0]) + 127) / 128, int(t->ne[1])), 128, 0, stream>>>(
            static_cast<const unsigned long long *>(src->data), int(src->ne[0]), int(src->ne[1]),
            static_cast<float *>(t->data), int(src->ne[0] / t->ne[0]), t->op_params[6]);
        check(cudaPeekAtLastError());
    }, nullptr);
    return peaks;
}
Tensor *vocabulary_peaks(ggml_context *c, Tensor *logits, int width, int history) {
    Tensor *args[]{logits};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, logits->ne[0] / width, history ? logits->ne[1] : 1, 1, 1,
                               args, 1, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        auto *x = t->src[0];
        tile_peaks<<<dim3(int(x->ne[0] / 128), int(t->ne[1])), 128, 0, stream>>>(
            static_cast<const float *>(x->data), int(x->ne[0]), int(x->ne[1]), static_cast<float *>(t->data),
            int(x->ne[0] / t->ne[0]), t->op_params[6]);
        check(cudaPeekAtLastError());
    }, nullptr);
    out->op_params[6] = history;
    return out;
}
Tensor *vocabulary_subset(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *tiles, int width, bool planes) {
    Tensor *args[]{weight, q8, tiles};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, tiles->ne[0] * width, 1, 1, 1, args, 3, require_cuda, 1, nullptr);
    out->op_params[6] = planes;
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        if (t->op_params[6]) {
            q6_plane_product<1><<<int(t->ne[0]/8),256,0,stream>>>(static_cast<const unsigned char *>(t->src[0]->data),
                static_cast<const block_q8_1 *>(t->src[1]->data), int(t->src[0]->ne[1]),1,static_cast<float *>(t->data),
                static_cast<const int *>(t->src[2]->data),int(t->ne[0]/t->src[2]->ne[0]),int(t->ne[0]));
            check(cudaPeekAtLastError());
            return;
        }
        raw_q6::vocabulary_one<8><<<int(t->ne[0] / 8), 256, 0, stream>>>(
            static_cast<const block_q6_K *>(t->src[0]->data), static_cast<const block_q8_1 *>(t->src[1]->data),
            static_cast<float *>(t->data), static_cast<const int *>(t->src[2]->data), int(t->ne[0] / t->src[2]->ne[0]));
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *vocabulary_token(ggml_context *c, Tensor *local, Tensor *tiles, int width) {
    Tensor *args[]{local, tiles};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, require_cuda, 1, nullptr);
    out->op_params[6] = width;
    slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        absolute_token<<<1, 1, 0, stream>>>(static_cast<const int *>(t->src[0]->data),
            static_cast<const int *>(t->src[1]->data), static_cast<int *>(t->data), t->op_params[6]);
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}

Tensor *dense_standard(ggml_context *c, Tensor *w, Tensor *q, Tensor *live) {
    Tensor *inputs[]{q, w, live};
    auto *result = ggml_custom_4d(c, GGML_TYPE_F32, w->ne[1], q->ne[1], 1, 1, inputs, live ? 3 : 2,
                                  require_cuda, 1, nullptr);
    slave_cuda_attach(result, launch_standard, nullptr);
    return result;
}
Tensor *vocabulary_argmax(ggml_context *c, Tensor *weight, Tensor *q8, int tiles, Tensor *selected, int width, bool planes) {
    Tensor *args[]{weight,q8,selected};
    const int64_t rows = selected ? selected->ne[0] * width : weight->ne[1];
    const int groups = int((rows + tiles*8 - 1) / (tiles*8));
    auto *partial = ggml_custom_4d(c,GGML_TYPE_I64,groups,q8->ne[1],1,1,args,selected ? 3 : 2,require_cuda,1,nullptr);
    if (const char *choice = std::getenv(q8->ne[1] == 1 ? "SLAVE_Q4_HEAD_LOAD" : "SLAVE_Q4_VERIFY_LOAD"))
        partial->op_params[5] = std::clamp(std::atoi(choice), 0, 7);
    partial->op_params[7] = planes;
    partial->op_params[6] = width;
    slave_cuda_attach(partial, [](Tensor *p, cudaStream_t stream, void *ctx) {
        const auto *w = static_cast<const block_q6_K *>(p->src[0]->data);
        const auto *x = static_cast<const block_q8_1 *>(p->src[1]->data);
        const auto *ids = p->src[2] ? static_cast<const int *>(p->src[2]->data) : nullptr;
        auto *out = static_cast<unsigned long long *>(p->data);
        const int groups = int(p->ne[0]), rows = int(p->src[0]->ne[1]);
        auto launch = [&]<int N>() {
            if (p->op_params[7]) {
                q6_plane_best<N><<<groups,256,0,stream>>>(reinterpret_cast<const unsigned char *>(w),x,rows,
                    int(reinterpret_cast<intptr_t>(ctx)),ids,p->op_params[6],out);
                return;
            }
            switch (reinterpret_cast<intptr_t>(ctx)) {
            case 1: raw_q6::vocabulary_best<1,N><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
            case 2: raw_q6::vocabulary_best<2,N><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
            case 8:
                switch (p->op_params[5]) {
                case 1: raw_q6::vocabulary_best<8,N,true,1><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                case 2: raw_q6::vocabulary_best<8,N,true,2><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                case 4: raw_q6::vocabulary_best<16,N,true,0,4><<<groups,128,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                case 5: raw_q6::vocabulary_best<32,N,true,0,2><<<groups,64,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                case 6: raw_q6::vocabulary_best<16,N,true,1,4><<<groups,128,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                case 7: raw_q6::vocabulary_best<32,N,true,2,2><<<groups,64,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                case 3: raw_q6::vocabulary_best<8,N,true,3><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]); break;
                default: raw_q6::vocabulary_best<8,N><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]);
                }
                break;
            default: raw_q6::vocabulary_best<4,N><<<groups,256,0,stream>>>(w,x,out,rows,nullptr,ids,p->op_params[6]);
            }
        };
        switch (p->ne[1]) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        default: launch.template operator()<4>();
        }
        check(cudaPeekAtLastError());
    }, reinterpret_cast<void *>(intptr_t(tiles)));
    auto *result = ggml_custom_4d(c,GGML_TYPE_I32,q8->ne[1],1,1,1,&partial,1,require_cuda,1,nullptr);
    slave_cuda_attach(result, [](Tensor *o,cudaStream_t stream,void *) {
        raw_q6::vocabulary_finish<<<int(o->ne[0]),256,0,stream>>>(static_cast<const unsigned long long *>(o->src[0]->data),
                                                      int(o->src[0]->ne[0]),static_cast<int *>(o->data));
        check(cudaPeekAtLastError());
    },nullptr);
    return result;
}
Tensor *dense_q6_streamed(ggml_context *c, Tensor *weight, Tensor *q8, int tiles) {
    Tensor *args[]{weight,q8};
    auto *result = ggml_custom_4d(c,GGML_TYPE_F32,weight->ne[1],q8->ne[1],1,1,args,2,require_cuda,1,nullptr);
    slave_cuda_attach(result, [](Tensor *o,cudaStream_t stream,void *context) {
        const auto *w = static_cast<const block_q6_K *>(o->src[0]->data);
        const auto *x = static_cast<const block_q8_1 *>(o->src[1]->data);
        auto *out = static_cast<float *>(o->data);
        const int rows = int(o->ne[0]), tiles = int(reinterpret_cast<intptr_t>(context));
        const int groups = (rows + 8*tiles - 1)/(8*tiles);
        auto launch = [&]<int N>() {
            if (tiles == 1) raw_q6::vocabulary_best<1,N,false><<<groups,256,0,stream>>>(w,x,nullptr,rows,out);
            else if (tiles == 2) raw_q6::vocabulary_best<2,N,false><<<groups,256,0,stream>>>(w,x,nullptr,rows,out);
            else raw_q6::vocabulary_best<4,N,false><<<groups,256,0,stream>>>(w,x,nullptr,rows,out);
        };
        switch (o->ne[1]) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        default: launch.template operator()<4>();
        }
        check(cudaPeekAtLastError());
    },reinterpret_cast<void *>(intptr_t(tiles)));
    return result;
}
Tensor *shared_q8_hidden(ggml_context *c, Tensor *gate, Tensor *up, Tensor *activation, bool packed) {
    Tensor *inputs[]{gate, up, activation};
    auto *out = ggml_custom_4d(c, packed ? GGML_TYPE_I8 : GGML_TYPE_F32,
        packed ? 16 * sizeof(block_q8_1) : 512, activation->ne[1], 1, 1, inputs, 3, require_cuda, 1, nullptr);
    slave_cuda_attach(out, [](Tensor *dst, cudaStream_t stream, void *) {
        const auto *gate = static_cast<const block_q8_0 *>(dst->src[0]->data);
        const auto *up = static_cast<const block_q8_0 *>(dst->src[1]->data);
        const auto *x = static_cast<const block_q8_1 *>(dst->src[2]->data);
        auto run = [&]<int N>() {
            if (dst->type == GGML_TYPE_I8) shared_q8_gate_up<N,true><<<16,256,0,stream>>>(gate,up,x,dst->data);
            else shared_q8_gate_up<N,false><<<64,256,0,stream>>>(gate,up,x,dst->data);
        };
        switch (dst->ne[1]) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        default: GGML_ABORT("Unsupported shared expert token count");
        }
        check(cudaPeekAtLastError());
    }, nullptr);
    return out;
}
Tensor *dense_q8_rows(ggml_context *c, Tensor *weight, Tensor *q) {
    Tensor *inputs[]{weight, q};
    auto *out = ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], q->ne[1], 1, 1, inputs, 2, require_cuda, 1, nullptr);
    slave_cuda_attach(out, launch_q8_rows, nullptr);
    ggml_set_name(out, "q8_small_rows");
    return out;
}
Tensor *hc_q8_down(ggml_context *c, Tensor *weight, Tensor *q, int warps, bool staged) {
    Tensor *args[]{weight,q};
    auto *out = ggml_custom_4d(c,GGML_TYPE_F32,weight->ne[1],q->ne[1],1,1,args,2,require_cuda,1,nullptr);
    out->op_params[6] = warps;
    out->op_params[7] = staged;
    slave_cuda_attach(out,[](Tensor *t,cudaStream_t stream,void *) {
        const auto *w = static_cast<const block_q8_0 *>(t->src[0]->data);
        const auto *a = static_cast<const block_q8_1 *>(t->src[1]->data);
        const int rows = int(t->ne[0]);
        auto *out = static_cast<float *>(t->data);
        auto run = [&]<int N>() {
            auto kernel = [&]<int W>() {
                if (t->op_params[7]) hc_down_rows<N,W,true><<<rows,32*W,0,stream>>>(w,a,out,rows);
                else hc_down_rows<N,W,false><<<rows,32*W,0,stream>>>(w,a,out,rows);
            };
            if (t->op_params[6] == 8) kernel.template operator()<8>();
            else kernel.template operator()<4>();
        };
        switch (t->ne[1]) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        default: run.template operator()<4>();
        }
        check(cudaPeekAtLastError());
    },nullptr);
    return out;
}
Tensor *hc_q8_mix(ggml_context *c, Tensor *weight, Tensor *q8, Tensor *normalized) {
    Tensor *inputs[]{weight,q8,normalized};
    auto *out = ggml_custom_4d(c,GGML_TYPE_F32,2048,q8->ne[1],1,1,inputs,3,require_cuda,1,nullptr);
    slave_cuda_attach(out,launch_hc_mix,nullptr);
    ggml_set_name(out,"hc_project_mix");
    return out;
}
void upload_q6_planes(Tensor *w, const void *original) {
    const size_t count=ggml_nelements(w)/256;
    const auto *src=static_cast<const block_q6_K *>(original);
    constexpr size_t chunk=8192;
    std::vector<unsigned char> packed(chunk*sizeof(block_q6_K));
    for(size_t start=0;start<count;start+=chunk) {
        const size_t n=std::min(chunk,count-start);
        for(size_t i=0;i<n;++i) {
            const auto &b=src[start+i];
            std::memcpy(packed.data()+128*i,b.ql,128);
            std::memcpy(packed.data()+128*n+64*i,b.qh,64);
            std::memcpy(packed.data()+192*n+16*i,b.scales,16);
            std::memcpy(packed.data()+208*n+2*i,&b.d,2);
        }
        ggml_backend_tensor_set(w,packed.data(),128*start,128*n);
        ggml_backend_tensor_set(w,packed.data()+128*n,128*count+64*start,64*n);
        ggml_backend_tensor_set(w,packed.data()+192*n,192*count+16*start,16*n);
        ggml_backend_tensor_set(w,packed.data()+208*n,208*count+2*start,2*n);
    }
}
Tensor *dense_q6_planes(ggml_context *c, Tensor *w, Tensor *q8) {
    Tensor *args[]{w,q8};
    auto *out=ggml_custom_4d(c,GGML_TYPE_F32,w->ne[1],q8->ne[1],1,1,args,2,require_cuda,1,nullptr);
    slave_cuda_attach(out,[](Tensor *o,cudaStream_t stream,void *) {
        const int rows=int(o->ne[0]), n=int(o->ne[1]);
        auto run=[&]<int T>() {
            q6_plane_product<T><<<dim3(rows/8,(n+T-1)/T),256,0,stream>>>(
                static_cast<const unsigned char *>(o->src[0]->data),static_cast<const block_q8_1 *>(o->src[1]->data),
                rows,n,static_cast<float *>(o->data));
        };
        if(n==1) run.template operator()<1>();
        else if(n==2) run.template operator()<2>();
        else if(n==3) run.template operator()<3>();
        else run.template operator()<4>();
        check(cudaPeekAtLastError());
    },nullptr);
    ggml_set_name(out,"q6_plane_product");
    return out;
}
void upload_q8_planes(Tensor *w, const void *original) {
    const auto *source = static_cast<const block_q8_0 *>(original);
    const size_t count = size_t(w->ne[0]/32)*w->ne[1];
    constexpr size_t chunk = 65536;
    std::vector<int2> values(std::min(count,chunk)*4);
    std::vector<uint16_t> scales(std::min(count,chunk));
    for (size_t k=0; k<count; k+=chunk) {
        const size_t n=std::min(count-k,chunk);
        for (size_t j=0; j<n; ++j) {
            std::memcpy(values.data()+4*j,source[k+j].qs,32);
            std::memcpy(scales.data()+j,&source[k+j].d,2);
        }
        ggml_backend_tensor_set(w,values.data(),32*k,32*n);
        ggml_backend_tensor_set(w,scales.data(),32*count+2*k,2*n);
    }
}
Tensor *dense_q8_planes(ggml_context *c, Tensor *w, Tensor *q8) {
    Tensor *inputs[]{w,q8};
    auto *out=ggml_custom_4d(c,GGML_TYPE_F32,w->ne[1],q8->ne[1],1,1,inputs,2,require_cuda,1,nullptr);
    slave_cuda_attach(out,[](Tensor *o,cudaStream_t stream,void *) {
        const int n=int(o->ne[1]), rows=int(o->ne[0]), blocks=int(o->src[0]->ne[0]/32);
        const char *split=std::getenv("SLAVE_Q4_Q8_SPLITS");
        const int splits=split ? std::atoi(split) : 1;
        const char *choice = std::getenv("SLAVE_Q4_Q8_ACT_STAGE");
        const bool stage = choice && std::atoi(choice) > 0;
        auto launch=[&]<int N,int S>() {
            const auto *w = static_cast<const int2 *>(o->src[0]->data);
            const auto *x = static_cast<const block_q8_1 *>(o->src[1]->data);
            auto *out = static_cast<float *>(o->data);
            const dim3 grid(rows/(8/S),(n+N-1)/N);
            const size_t bytes = size_t(N)*blocks*(4*sizeof(int2)+sizeof(float));
            if (stage && bytes<=48*1024)
                q8_plane_rows<N,S,true><<<grid,256,bytes,stream>>>(w,x,blocks,rows,n,out);
            else q8_plane_rows<N,S><<<grid,256,0,stream>>>(w,x,blocks,rows,n,out);
        };
        auto run=[&]<int N>() {
            if(splits==2) launch.template operator()<N,2>();
            else if(splits==4) launch.template operator()<N,4>();
            else launch.template operator()<N,1>();
        };
        if(n==1) run.template operator()<1>();
        else if(n==2) run.template operator()<2>();
        else if(n==3) run.template operator()<3>();
        else run.template operator()<4>();
        check(cudaPeekAtLastError());
    },nullptr);
    return out;
}
void upload_q8_panels(Tensor *w, const void *original) {
    const int blocks=int(w->ne[0]/32), rows=int(w->ne[1]);
    auto *src=static_cast<const block_q8_0 *>(original);
    // Bound the transient allocation even for large matrices.
    std::vector<Q8Panel> tile(8*blocks);
    for (int r=0; r<rows; r+=128) {
        const int panels=std::min(rows-r,128)/16;
        for (int p=0;p<panels;++p)
            for(int k=0;k<blocks;++k)
                encode_q8_panel(tile[p*blocks+k],src+size_t(r+16*p)*blocks+k,blocks);
        ggml_backend_tensor_set(w,tile.data(),size_t(r/16)*blocks*sizeof(Q8Panel),size_t(panels)*blocks*sizeof(Q8Panel));
    }
}
Tensor *dense_q8_panel(ggml_context *c, Tensor *w, Tensor *q8) {
    Tensor *args[]{w,q8};
    auto *out=ggml_custom_4d(c,GGML_TYPE_F32,w->ne[1],q8->ne[1],1,1,args,2,require_cuda,1,nullptr);
    slave_cuda_attach(out,[](Tensor *o,cudaStream_t stream,void *) {
        const int rows=int(o->ne[0]), n=int(o->ne[1]), blocks=int(o->src[0]->ne[0]/32);
        const auto *panels = static_cast<const Q8Panel *>(o->src[0]->data);
        const auto *activation = static_cast<const block_q8_1 *>(o->src[1]->data);
        auto *dst = static_cast<float *>(o->data);
        const dim3 grid(rows/16,(n+7)/8);
        const char *setting = std::getenv("SLAVE_Q4_PANEL_STAGES");
        const int stages = setting ? std::atoi(setting) : 1;
        if (stages == 2) q8_panel_product<4,2><<<grid,128,0,stream>>>(panels,activation,dst,blocks,rows,n);
        else if (stages == 4) q8_panel_product<4,4><<<grid,128,0,stream>>>(panels,activation,dst,blocks,rows,n);
        else q8_panel_product<4><<<grid,128,0,stream>>>(panels,activation,dst,blocks,rows,n);
        check(cudaPeekAtLastError());
    },nullptr);
    ggml_set_name(out,"q8_panel_mma");
    return out;
}
bool dense_q6_weight(const Tensor *w) {
    return w->type == GGML_TYPE_Q6_K && w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           raw_q6::supported_shape(int(w->ne[0]), int(w->ne[1]));
}
bool supports_dense_q6() {
    int device, major;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    return major >= 8;
}
} // namespace slave::native
