#include "sampling.hpp"
#include "dispatch.hpp"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace qwenedge::native {
namespace {
using Tensor = ggml_tensor;
void gpu_only(Tensor *, int, int, void *) { GGML_ABORT("CUDA sampling requires a GPU"); }

constexpr int threads = 256, items = 8, chunk = threads * items;
constexpr int shortlist = 64;

// Stable radix passes preserve the lower global ID at equal target logits.
// A discarded entry already has at least K better entries in its own chunk.
__global__ void candidates(const float *logits, const int *previous, int *out,
                           int stride, int count, int keep) {
    using Sort = cub::BlockRadixSort<float, threads, items, int>;
    __shared__ typename Sort::TempStorage temp;
    float scores[items];
    int ids[items];
    const int row = blockIdx.y;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int at = blockIdx.x * chunk + threadIdx.x * items + i;
        const int id = at >= count ? -1 : previous ? previous[row * count + at] : at;
        ids[i] = id;
        scores[i] = id < 0 ? -INFINITY : logits[size_t(row) * stride + id];
        if (isnan(scores[i])) scores[i] = INFINITY;
    }
    Sort(temp).SortDescendingBlockedToStriped(scores, ids);
    if (threadIdx.x < keep) out[(row * gridDim.x + blockIdx.x) * keep + threadIdx.x] = ids[0];
}

Tensor *sorted_ids(ggml_context *c, Tensor *logits, int vocab, int k) {
    GGML_ASSERT(vocab > 0 && vocab <= logits->ne[0] && k > 0 && k <= vocab);
    if (k > shortlist) {
        auto *view = vocab == logits->ne[0] ? logits :
            ggml_cont(c, ggml_view_2d(c, logits, vocab, logits->ne[1], logits->nb[1], 0));
        return ggml_argsort(c, view, GGML_SORT_ORDER_DESC);
    }
    Tensor *prev = nullptr;
    int count = vocab;
    do {
        const int blocks = (count + chunk - 1) / chunk;
        Tensor *args[]{logits, prev};
        auto *node = ggml_custom_4d(c, GGML_TYPE_I32, blocks * k, logits->ne[1], 1, 1,
                                    args, prev ? 2 : 1, gpu_only, 1, nullptr);
        node->op_params[6] = count;
        node->op_params[7] = k;
        qwenedge_cuda_attach(node, [](Tensor *t, cudaStream_t stream, void *) {
            const int keep = t->op_params[7];
            const dim3 grid(unsigned(t->ne[0] / keep), unsigned(t->ne[1]));
            candidates<<<grid, threads, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data),
                t->src[1] ? static_cast<const int *>(t->src[1]->data) : nullptr,
                static_cast<int *>(t->data), int(t->src[0]->ne[0]), t->op_params[6], keep);
        }, nullptr);
        count = blocks * k;
        prev = node;
    } while (count > k);
    return prev;
}

__global__ void penalize(float *scores, const SampleInput *input, int stride) {
    const int row = blockIdx.x, i = threadIdx.x;
    const int id = input->row[row].recent[i];
    if (unsigned(id) >= unsigned(input->vocab)) return;
    for (int j = 0; j < i; ++j) if (input->row[row].recent[j] == id) return;
    float &score = scores[size_t(row) * stride + id];
    score = float(score < 0 ? score * input->repeat_penalty : score / input->repeat_penalty);
}

__device__ double probability(const SparseProposal &q, int id) {
    double p = 0;
#pragma unroll
    for (int i = 0; i < proposal_support; ++i)
        if (q.id[i] == id) p += q.prob[i];
    return p;
}

// Without top-k/nucleus truncation the vocabulary needs no sorting.
// Sum contiguous tiles in parallel, then scan just the selected tile.
__global__ void sum_tiles(const float *logits, const int *best, const SampleInput *in, double *sums) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage temp;
    const int row = blockIdx.y, count = in->vocab;
    logits += size_t(row) * count;
    const int span = (count + threads - 1) / threads;
    const int start = int(blockIdx.x) * span, end = min(start + span, count);
    const double peak = logits[best[row]];
    const double cutoff = in->min_p > 0 ? peak + in->temperature * log(in->min_p) : -INFINITY;
    double sum = 0;
    for (int i = start + threadIdx.x; i < end; i += threads)
        if (logits[i] >= cutoff) sum += exp((double(logits[i]) - peak) / in->temperature);
    sum = Reduce(temp).Sum(sum);
    if (!threadIdx.x) sums[row * threads + blockIdx.x] = sum;
}

// Each thread owns a consecutive interval in probability order. The
// prefix sum of its mass locates both the nucleus boundary and the draw.
__global__ void sample(const float *logits, const int *order, const SampleInput *input,
                       const SparseProposal *proposals, int *out, int stride, int pitch, int count,
                       const double *tile_sums = nullptr) {
    using Scan = cub::BlockScan<double, threads>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ int last;
    __shared__ double chosen_p;
    const int row = blockIdx.x, lane = threadIdx.x;
    const auto &r = input->row[row];
    const bool reject = row < input->proposals;
    const auto &q = proposals[row];
    order += row * pitch;
    logits += size_t(row) * stride;
    const int best = order[0];
    auto token = [&](int i) { return tile_sums ? i : order[i]; };
    if (best < 0 || !isfinite(logits[best])) {
        if (!lane) out[row] = -1;
        return;
    }
    if (count == 1) {
        if (!lane) out[row] = best;
        return;
    }
    const int span = (count + threads - 1) / threads;
    const int start = lane * span, end = min(start + span, count);
    const double peak = logits[best];
    const double temperature = input->temperature;
    const double cutoff = input->min_p > 0 ? peak + temperature * log(input->min_p) : -INFINITY;
    auto weight = [&](int i) {
        const int id = token(i);
        return id >= 0 && logits[id] >= cutoff ? exp((double(logits[id]) - peak) / temperature) : 0.;
    };
    double mass = 0, px = 0;
    if (tile_sums) mass = tile_sums[row * threads + lane];
    else for (int i = start; i < end; ++i) mass += weight(i);
    double before, total;
    Scan(storage).ExclusiveSum(mass, before, total);
    if (!lane) {
        last = count;
        chosen_p = 0;
        out[row] = best;
    }
    __syncthreads();
    if (input->top_p < 1) {
        const double limit = total * input->top_p;
        if (before < limit && before + mass >= limit) {
            double prefix = before;
            for (int i = start; i < end; ++i) {
                prefix += weight(i);
                if (prefix >= limit) { atomicMin(&last, i + 1); break; }
            }
        }
        __syncthreads();
    }
    const int stop = min(end, last);
    if (tile_sums && reject) {
        if (!lane) chosen_p = weight(q.choice);
        __syncthreads();
    } else if (input->top_p < 1 || reject) {
        mass = 0;
        for (int i = start; i < stop; ++i) {
            const double w = weight(i);
            mass += w;
            if (reject && order[i] == q.choice) px = w;
        }
        if (px > 0) chosen_p = px;
        Scan(storage).ExclusiveSum(mass, before, total);
        __syncthreads();
    }
    if (reject) {
        const double qx = probability(q, q.choice);
        if (r.accept * qx < chosen_p / total) {
            if (!lane) out[row] = q.choice;
            return;
        }
        // q has zero mass outside its actual (global-token) support.
        // Keep every target-only token in the residual distribution.
        const double z = total;
        if (tile_sums) {
            for (int j = 0; j < proposal_support; ++j) {
                const int id = q.id[j];
                if (id >= start && id < stop) mass -= fmin(weight(id), z * q.prob[j]);
            }
            mass = fmax(mass, 0.);
        } else {
            mass = 0;
            for (int i = start; i < stop; ++i)
                mass += fmax(0., weight(i) - z * probability(q, token(i)));
        }
        Scan(storage).ExclusiveSum(mass, before, total);
        const double u = r.draw * total;
        if (before <= u && u < before + mass) {
            for (int i = start; i < stop; ++i) {
                before += fmax(0., weight(i) - z * probability(q, token(i)));
                if (before > u) { out[row] = token(i); break; }
            }
        }
    } else {
        const double u = r.draw * total;
        if (before <= u && u < before + mass) {
            for (int i = start; i < stop; ++i) {
                before += weight(i);
                if (before > u) { out[row] = token(i); break; }
            }
        }
    }
}

// Save exactly the normalized sparse q used for the draw. The cutoff uses
// max(q) before sampling, so keeping a position does not condition its draw.
__device__ int draw_proposal(SparseProposal *path, int row, const float *scores, const int *ids,
                             const SampleInput &input, float &confidence) {
    auto &q = path[row];
    const double u = input.proposal_draw[row];
    double peak = -INFINITY, mass = 0;
    for (int i = 0; i < proposal_support; ++i) {
        double score = scores[i];
        // At step t, q is conditional on the preceding t sampled drafts.
        if (input.repeat_penalty != 1 && isfinite(score)) {
            bool repeated = false;
            for (int j = 0; j < row; ++j) repeated |= path[j].choice == ids[i];
            for (int j = 0; j < 64 - row; ++j) repeated |= input.row[0].recent[j] == ids[i];
            if (repeated) score = score < 0 ? score * input.repeat_penalty : score / input.repeat_penalty;
        }
        q.prob[i] = score;
        peak = fmax(peak, score);
    }
    if (!isfinite(peak)) return -1;
    for (int i = 0; i < proposal_support; ++i) {
        q.id[i] = ids[i];
        q.prob[i] = exp((q.prob[i] - peak) / input.temperature);
        mass += q.prob[i];
    }
    confidence = float(1. / mass);
    double prefix = 0;
    int selected = -1, tail = -1;
    for (int i = 0; i < proposal_support; ++i) {
        q.prob[i] /= mass;
        prefix += q.prob[i];
        if (q.prob[i] > 0) tail = i;
        if (selected < 0 && prefix > u) selected = i;
    }
    if (selected < 0) selected = tail;
    if (selected >= 0) q.choice = ids[selected];
    return selected;
}

__global__ void dflash_chain(const int *lattice, const SampleInput *input, SparseProposal *q, int *out, int rows) {
    const int *ids = lattice + (2 * rows + 31) / 32 * 32 + rows * proposal_support;
    const auto *pairs = reinterpret_cast<const float *>(ids + rows * proposal_support);
    int edge = 0;
    for (int row = 0; row < rows; ++row) {
        float confidence = 0;
        const int choice = draw_proposal(q, row, pairs + edge * proposal_support, ids + row * proposal_support,
                                         *input, confidence);
        if (choice < 0) { out[row] = -1; return; }
        out[row] = q[row].choice;
        reinterpret_cast<float *>(out + rows)[row] = confidence;
        edge = 1 + row * proposal_support + choice;
    }
}

__global__ void mtp_step(const float *logits, const int *order, const SampleInput *input,
                         SparseProposal *q, const int *tiles, int width, int *out) {
    int ids[proposal_support];
    float scores[proposal_support];
    for (int j = 0; j < proposal_support; ++j) {
        const int local = order[j];
        ids[j] = tiles ? tiles[local / width] * width + local % width : local;
        scores[j] = logits[local];
    }
    const int i = input->draft_offset;
    float confidence;
    const int selected = draw_proposal(q, i, scores, ids, *input, confidence);
    *out = selected < 0 ? -1 : ids[selected];
}
} // namespace

Tensor *cuda_sample_target(ggml_context *c, Tensor *logits, Tensor *config, const DeviceSampler &state) {
    const auto &in = state.input;
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits) &&
                logits->ne[1] <= sample_rows && in.vocab <= logits->ne[0]);
    if (in.repeat_penalty != 1) {
        Tensor *args[]{logits, config};
        logits = ggml_custom_4d(c, GGML_TYPE_F32, logits->ne[0], logits->ne[1], 1, 1,
                                args, 2, gpu_only, 1, nullptr);
        qwenedge_cuda_attach(logits, [](Tensor *t, cudaStream_t stream, void *) {
            cudaMemcpyAsync(t->data, t->src[0]->data, ggml_nbytes(t), cudaMemcpyDeviceToDevice, stream);
            penalize<<<unsigned(t->ne[1]), 64, 0, stream>>>(
                static_cast<float *>(t->data), static_cast<const SampleInput *>(t->src[1]->data), int(t->ne[0]));
        }, nullptr);
    }
    const int k = in.top_k > 0 ? std::min(in.vocab, in.top_k) : in.vocab;
    const bool full = k == in.vocab && k == logits->ne[0] && in.top_p == 1;
    auto *sorted = full ? ggml_argmax(c, logits) : sorted_ids(c, logits, in.vocab, k);
    Tensor *sums = nullptr;
    if (full) {
        Tensor *args[]{logits, sorted, config};
        sums = ggml_custom_4d(c, GGML_TYPE_I32, 2 * threads, logits->ne[1], 1, 1, args, 3, gpu_only, 1, nullptr);
        qwenedge_cuda_attach(sums, [](Tensor *t, cudaStream_t stream, void *) {
            sum_tiles<<<dim3(threads, unsigned(t->ne[1])), threads, 0, stream>>>(
                static_cast<const float *>(t->src[0]->data), static_cast<const int *>(t->src[1]->data),
                static_cast<const SampleInput *>(t->src[2]->data), static_cast<double *>(t->data));
        }, nullptr);
    }
    Tensor *args[]{logits, sorted, config, state.probabilities, sums};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I32, logits->ne[1], 1, 1, 1, args, sums ? 5 : 4, gpu_only, 1, nullptr);
    out->op_params[6] = k;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        sample<<<unsigned(t->ne[0]), threads, 0, stream>>>(
            static_cast<const float *>(t->src[0]->data), static_cast<const int *>(t->src[1]->data),
            static_cast<const SampleInput *>(t->src[2]->data),
            static_cast<const SparseProposal *>(t->src[3]->data), static_cast<int *>(t->data),
            int(t->src[0]->ne[0]), t->src[4] ? 1 : int(t->src[1]->ne[0]), t->op_params[6],
            t->src[4] ? static_cast<const double *>(t->src[4]->data) : nullptr);
    }, nullptr);
    return out;
}

Tensor *cuda_sample_dflash(ggml_context *c, Tensor *lattice, Tensor *config, Tensor *probabilities, int rows) {
    Tensor *args[]{lattice, config, probabilities};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I32, rows * 2, 1, 1, 1, args, 3, gpu_only, 1, nullptr);
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        dflash_chain<<<1, 1, 0, stream>>>(static_cast<const int *>(t->src[0]->data),
            static_cast<const SampleInput *>(t->src[1]->data), static_cast<SparseProposal *>(t->src[2]->data),
            static_cast<int *>(t->data), int(t->ne[0] / 2));
    }, nullptr);
    return out;
}

Tensor *cuda_sample_mtp(ggml_context *c, Tensor *logits, Tensor *config, Tensor *probabilities,
                        Tensor *tiles, int tile_width) {
    auto *sorted = sorted_ids(c, logits, int(logits->ne[0]), proposal_support);
    Tensor *args[]{logits, sorted, config, probabilities, tiles};
    auto *out = ggml_custom_4d(c, GGML_TYPE_I32, 1, 1, 1, 1, args, tiles ? 5 : 4, gpu_only, 1, nullptr);
    out->op_params[6] = tile_width;
    qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *) {
        mtp_step<<<1, 1, 0, stream>>>(static_cast<const float *>(t->src[0]->data),
            static_cast<const int *>(t->src[1]->data), static_cast<const SampleInput *>(t->src[2]->data),
            static_cast<SparseProposal *>(t->src[3]->data),
            t->src[4] ? static_cast<const int *>(t->src[4]->data) : nullptr, t->op_params[6], static_cast<int *>(t->data));
    }, nullptr);
    return out;
}
} // namespace qwenedge::native
