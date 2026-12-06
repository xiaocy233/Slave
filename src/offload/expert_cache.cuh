#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace slave::native {
struct ExpertTransfer {
    int expert, slot;
};
struct RouterHistory {
    float *keys = nullptr, *errors = nullptr, *pending = nullptr;
    int *counts = nullptr;
    int capacity = 0;
    int *tokens = nullptr, *pending_tokens = nullptr;
};
__device__ __forceinline__ float sum_warp_router(float x) {
    for (int k = 16; k; k /= 2) x += __shfl_xor_sync(0xffffffffu, x, k);
    return x;
}
// The predictor learns only after the real router has run. Its output is
// consumed exclusively by the asynchronous expert-copy planner.
__global__ void observe_router(RouterHistory h, const float *actual, int stride, int rows) {
    const int lane = threadIdx.x % 32, row = threadIdx.x / 32;
    __shared__ int base, valid;
    if (!threadIdx.x) { base = h.counts[0]; valid = min(rows, h.counts[1]); }
    __syncthreads();
    if (row < valid) {
        float p[8], sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { p[i] = h.pending[row*256+32*i+lane]; sum += p[i]; }
        const float mean = sum_warp_router(sum) / 256.f;
        float square = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) square = fmaf(p[i]-mean, p[i]-mean, square);
        const float inv = rsqrtf(fmaxf(sum_warp_router(square), 1e-12f));
        const int slot = ((base+row) % h.capacity) * 256;
        if (!lane && h.tokens) h.tokens[slot/256] = h.pending_tokens[row];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = 32*i+lane;
            h.keys[slot+e] = (p[i]-mean)*inv;
            h.errors[slot+e] = actual[row*stride+e]-p[i];
        }
    }
    __syncthreads();
    if (!threadIdx.x) { h.counts[0] = base+valid; h.counts[1] = 0; }
}
__global__ void predict_router(RouterHistory h, const float *scores, int stride, int rows,
                               float gain, float *output, const int *tokens) {
    const int e = threadIdx.x, row = blockIdx.x, lane = e%32, warp = e/32;
    const int count = min(h.counts[0],h.capacity);
    __shared__ float current[256], similarities[256];
    __shared__ int best, same_token;
    const int token = tokens ? tokens[row] : -1;
    const int last = count ? (h.counts[0] - 1) % h.capacity : 0;
    const float value = scores[row*stride+e];
    current[e] = value;
    h.pending[row*256+e] = value;
    if (!e && h.pending_tokens) h.pending_tokens[row] = token;
    __syncthreads();
    for (int k = warp; k < count; k += 8) {
        // Older states only contribute when the same token was observed.
        const int age = last >= k ? last - k : last - k + h.capacity;
        if (h.tokens && age >= 48 && h.tokens[k] != token) {
            if (!lane) similarities[k] = -INFINITY;
            continue;
        }
        float dot = 0.f;
#pragma unroll
        for (int i=0; i<8; ++i)
            dot = fmaf(h.keys[k*256+32*i+lane],current[32*i+lane],dot);
        dot = sum_warp_router(dot);
        if (!lane) similarities[k] = dot;
    }
    __syncthreads();
    if (warp < 2) {
        int pick = -1;
        float score = -INFINITY;
        for (int k=lane; k<count; k+=32) {
            const int age = last >= k ? last - k : last - k + h.capacity;
            const bool eligible = warp ? h.tokens && token >= 0 && h.tokens[k] == token : !h.tokens || age < 48;
            if (eligible && similarities[k] > score) {
                pick = k;
                score = similarities[k];
            }
        }
        for (int offset=16; offset; offset/=2) {
            const int index = __shfl_xor_sync(0xffffffffu, pick, offset);
            const float value = __shfl_xor_sync(0xffffffffu, score, offset);
            if (value > score || (value == score && index >= 0 && (pick < 0 || index < pick))) {
                pick = index;
                score = value;
            }
        }
        if (!lane) {
            if (warp) same_token = pick;
            else best = pick;
        }
    }
    if (!e && !row) h.counts[1]=rows;
    __syncthreads();
    float delta = best >= 0 ? h.errors[best*256+e] : 0.f;
    if (same_token >= 0) delta = .5f * (delta + h.errors[same_token*256+e]);
    output[row*256+e] = fmaf(gain,delta,value);
}
// An observed router can calibrate the next prediction for that same layer.
// Only the transfer ranking consumes the adjusted logits. The original
// router independently selects the experts that contribute to each token.
__global__ void calibrate_next_router(const float *actual, const float *prediction, float *output,
                                     float *current, float *next, int total, int rows,
                                     int current_stride, int next_stride, float gain, float regression_rate = 0.f) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    if (regression_rate > 0.f) {
        // Rows 1..8 store only the predictions made for this batch. The
        // extra four planes contain mean input, variance, covariance and
        // the pending row count. Training never reads an unmatched batch.
        if (current && current[12*total+e] == float(rows)) {
            float mx = current[9*total+e], my = current[e];
            float vx = current[10*total+e], cov = current[11*total+e];
            for (int r=0; r<rows; ++r) {
                const float x = current[(1+r)*total+e];
                const float y = actual[r*current_stride+e] - x;
                const float dx = x-mx, dy = y-my;
                mx = fmaf(regression_rate,dx,mx);
                my = fmaf(regression_rate,dy,my);
                vx = (1.f-regression_rate)*fmaf(regression_rate*dx,dx,vx);
                cov = (1.f-regression_rate)*fmaf(regression_rate*dx,dy,cov);
            }
            current[e] = my; current[9*total+e] = mx;
            current[10*total+e] = vx; current[11*total+e] = cov;
            current[12*total+e] = 0.f;
        }
        const float slope = fminf(1.f,fmaxf(-1.f,next[11*total+e]/(next[10*total+e]+1.f)));
        for (int r=0; r<rows; ++r) {
            const float x = prediction[r*next_stride+e];
            next[(1+r)*total+e] = x;
            const float correction = fmaf(slope,x-next[9*total+e],next[e]);
            output[r*total+e] = fmaf(gain,correction,x);
        }
        next[12*total+e] = float(rows);
        return;
    }
    if (current) {
        float residual = 0.f;
        for (int r = 0; r < rows; ++r)
            residual += actual[r * current_stride + e] - current[(r + 1) * total + e];
        const float bias = current[e];
        current[e] = fmaf(0.25f, residual / rows - bias, bias);
    }
    const float bias = gain * next[e];
    for (int r = 0; r < rows; ++r) {
        const float raw = prediction[r * next_stride + e];
        next[(r + 1) * total + e] = raw;
        output[r * total + e] = raw + bias;
    }
}

struct RoutePairs {
    unsigned origin[256], destination[256], observations;
    int previous[4][8], rows, window, head;
    static size_t bytes(int window) {
        const size_t entry = !window ? 4 : window <= 128 ? 1 : 2;
        return (sizeof(RoutePairs) + 256 * 256 * entry + size_t(window) * 16 + 15) & ~size_t(15);
    }
    __device__ unsigned *counts() { return reinterpret_cast<unsigned *>(this + 1); }
    __device__ int pack() const { return !window ? 0 : window <= 128 ? 2 : 1; }
    __device__ unsigned value(int a, int b) {
        const int p = pack(), index = a * 256 + b;
        const unsigned word = counts()[index >> p];
        if (!p) return word;
        const unsigned bits = 32 >> p;
        return (word >> ((index & ((1 << p) - 1)) * bits)) & ((1u << bits) - 1);
    }
    __device__ void add(int a, int b, bool remove) {
        const int p = pack(), index = a * 256 + b;
        const unsigned unit = 1u << ((index & ((1 << p) - 1)) * (32 >> p));
        atomicAdd(counts() + (index >> p), remove ? -unit : unit);
    }
    __device__ unsigned char *record(int row) {
        return reinterpret_cast<unsigned char *>(counts() + ((256 * 256) >> pack())) +
               16 * ((head + row) % window);
    }
};
// Each row records eight upstream IDs and eight realized downstream IDs. Removing
// the old row before reusing its ring slot keeps every packed count exact.
__device__ void observe_pair_window(RoutePairs *m, const int *ids, int rows, int e) {
    const int row = e / 64, src = e / 8 % 8, dst = e % 8;
    const bool active = e < rows * 64;
    if (active && m->observations + row >= unsigned(m->window)) {
        const auto *old = m->record(row);
        m->add(old[src], old[8 + dst], true);
        if (!dst) atomicSub(m->origin + old[src], 1u);
        if (!src) atomicSub(m->destination + old[8 + dst], 1u);
    }
    __syncthreads();
    if (active) {
        const int a = m->previous[row][src], b = ids[row * 8 + dst];
        m->add(a, b, false);
        auto *item = m->record(row);
        if (!dst) { item[src] = a; atomicAdd(m->origin + a, 1u); }
        if (!src) { item[8 + dst] = b; atomicAdd(m->destination + b, 1u); }
    }
    __syncthreads();
    if (!e) {
        m->observations = min(unsigned(m->window), m->observations + rows);
        m->head = (m->head + rows) % m->window;
    }
}
// Estimate how much a known upstream route raises the likelihood of each
// downstream expert. Only the transfer forecast reads the adjusted scores.
__global__ void forecast_route_pairs(RoutePairs *model, const int *routes, int route_stride,
                                     const float *scores, int score_stride, int rows, float gain, float *out, int ranking = 0) {
    const int row=blockIdx.x, e=threadIdx.x;
    const auto *source=routes+row*route_stride;
    if(e<8) model->previous[row][e]=source[e];
    if(!row && !e) model->rows=rows;
    const float prior=(model->destination[e]+1.f)/(model->observations+32.f);
    float expected = 0.f, total_weight = 0.f;
#pragma unroll
    for (int j=0; j<8; ++j) {
        const int id = source[j];
        const float observations = model->origin[id];
        float weight = 1.f;
        if (ranking == 1) weight = float(8-j);
        if (ranking == 2) weight = j < 4 ? 1.f : 0.f;
        if (ranking == 3) weight = 1.f / float(j+1);
        if (ranking == 4) weight = (observations+1.f) / (observations+24.f);
        if (ranking == 5) weight = float(8-j)*(observations+1.f) / (observations+24.f);
        expected += weight * ((model->value(id,e)+12.f*prior)/(observations+12.f));
        total_weight += weight;
    }
    const float score=scores[row*score_stride+e];
    const int lane=e%32, warp=e/32;
    __shared__ float sums[8], squares[8], deviation;
    const float s=sum_warp_router(score), ss=sum_warp_router(score*score);
    if(!lane) { sums[warp]=s; squares[warp]=ss; }
    __syncthreads();
    if(!warp) {
        const float mean=sum_warp_router(lane<8?sums[lane]:0.f)/256.f;
        const float square=sum_warp_router(lane<8?squares[lane]:0.f)/256.f;
        if(!lane) deviation=sqrtf(fmaxf(square-mean*mean,1e-8f));
    }
    __syncthreads();
    const float correction=fminf(2.f,fmaxf(-2.f,logf((expected/total_weight+.008f)/(prior+.008f))));
    out[row*256+e]=fmaf(gain*deviation,correction,score);
}
struct RouteLatency {
    struct Bin { int samples[3], mean_us[3]; } bins[16]{};
};
struct RouteTrial {
    unsigned long long start;
    int bin, choice;
};
__device__ __forceinline__ unsigned long long route_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void learn_route_latency(RouteLatency *model, const RouteTrial *trial) {
    if (!model || trial->bin < 0) return;
    const int us = int(min(5000000ull,route_clock()-trial->start) / 1000);
    auto &bin = model->bins[trial->bin];
    const int arm = trial->choice;
    const int samples = ++bin.samples[arm];
    const int window = min(24,samples);
    bin.mean_us[arm] = (bin.mean_us[arm]*(window-1) + us + window/2)/window;
}
struct CacheState {
    int *slots, *frequency, *last_use, *last_routed, *epoch, *count, *fill_from;
    ExpertTransfer *copies;
    unsigned long long *transfers;
    int *vote_history = nullptr;
    int *prefetched = nullptr;
    int *adaptive = nullptr;
    int *reliability = nullptr;
    int *route_frequency = nullptr;
    int frequency_weight = 0, promotion_threshold = 0;
    int *probation = nullptr;
    int probation_limit = 0;
    int *deferred = nullptr, *deferred_count = nullptr;
    ExpertTransfer *completions = nullptr;
    int full_predictions = 0;
    RouteLatency *latency = nullptr;
    RouteTrial *trial = nullptr;
    RoutePairs *pairs = nullptr;
};
struct CachePolicy {
    int small_fills = 0, minimum_cpu = 0, prediction_votes = 1, cpu_pairs = 0, recent_threshold = 0;
    int decay_mask = 7, age_period = 0;
    bool count_all = false;
    float probability_temperature = 0.f, singleton_cost = .45f, prefetch_threshold = .5f;
    int overlap_us = 0, copy_us = 0;
};
__device__ __forceinline__ int replacement_frequency(CacheState c, int e, int epoch, int age_period) {
    const int shift = age_period ? min(8, max(0, epoch - c.last_use[e]) / age_period) : 0;
    const int recent = c.frequency[e] >> shift;
    return c.route_frequency ? recent + (c.route_frequency[e] * c.frequency_weight >> 4) : recent;
}

// Keep intra-warp exchanges in registers. Only the six cross-warp stages
// of the 256-element network need a shared-memory round trip.
__device__ void rank_cache_256(uint64_t key, int id, int misses, int loads,
                              int *requests, int *victims) {
    __shared__ uint64_t keys[256];
    __shared__ int ids[256];
    const int tid = threadIdx.x;
    for (int span = 2; span <= 256; span *= 2) {
        for (int step = span / 2; step; step /= 2) {
            uint64_t peer;
            int peer_id;
            if (step < 32) {
                peer = __shfl_xor_sync(0xffffffffu, key, step);
                peer_id = __shfl_xor_sync(0xffffffffu, id, step);
            } else {
                keys[tid] = key;
                ids[tid] = id;
                __syncthreads();
                peer = keys[tid ^ step];
                peer_id = ids[tid ^ step];
                __syncthreads();
            }
            const bool keep_lower = bool(tid & span) == bool(tid & step);
            if (keep_lower ? peer < key : peer > key) {
                key = peer;
                id = peer_id;
            }
        }
    }
    if (tid < loads) requests[tid] = id;
    if (tid >= misses && tid < misses + loads) victims[tid - misses] = id;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint64_t warp_min_key(uint64_t k) {
    const unsigned high = unsigned(k >> 32);
    const unsigned best_high = __reduce_min_sync(0xffffffffu, high);
    const unsigned best_low = __reduce_min_sync(0xffffffffu, high == best_high ? unsigned(k) : UINT_MAX);
    return (uint64_t(best_high) << 32) | best_low;
}

// When fewer than nine slots move, merge the first K entries from each warp.
// No CTA-wide exchanges are needed until all eight private lists are complete.
__device__ void rank_small_fills(uint64_t key, int id, bool miss, bool victim, int loads,
                                 int *requests, int *victims) {
    __shared__ uint64_t keys[2][8][8];
    __shared__ int ids[2][8][8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int group = 0; group < 2; ++group) {
        uint64_t local = (group ? victim : miss) ? key : UINT64_MAX;
        for (int k = 0; k < loads; ++k) {
            const uint64_t best = warp_min_key(local);
            const unsigned matches = __ballot_sync(0xffffffffu, best == local);
            if (__ffs(matches) - 1 == lane) {
                keys[group][warp][k] = best;
                ids[group][warp][k] = id;
                local = UINT64_MAX;
            }
        }
    }
    __syncthreads();
    if (warp < 2) {
        int next = 0;
        uint64_t local = lane < 8 ? keys[warp][lane][0] : UINT64_MAX;
        for (int k = 0; k < loads; ++k) {
            const uint64_t best = warp_min_key(local);
            if (lane < 8 && local == best) {
                (warp ? victims : requests)[k] = ids[warp][lane][next];
                ++next;
                local = next < loads ? keys[warp][lane][next] : UINT64_MAX;
            }
        }
    }
}
#endif

// One block owns one layer. A resident expert voted for by any live row
// stays pinned for this pass. Misses with the most votes get the GPU slots.
__global__ void plan_expert_copies(CacheState cache, const int *ids, int rows, int top,
                                  int experts, int limit, bool predict, int cpu_cap, CachePolicy policy,
                                  const int *committed, const float *predicted_logits) {
    extern __shared__ int data[];
    int *votes = data, *requests = data + experts, *victims = data + 2 * experts, *first = data + 3 * experts;
    const int e = threadIdx.x;
    if (cache.adaptive) cpu_cap = min(cpu_cap, cache.adaptive[0]);
    if (!predict && cache.pairs && rows<=4) {
        auto *model=cache.pairs;
        if (model->rows == rows && model->window) {
            observe_pair_window(model, ids, rows, e);
        } else if (model->rows==rows && e<rows*64) {
            const int row=e/64, src=e/8%8, dst=e%8;
            const int a=model->previous[row][src], b=ids[row*8+dst];
            model->add(a,b,false);
            if(!dst) atomicAdd(&model->origin[a],1u);
            if(!src) atomicAdd(&model->destination[b],1u);
            if(!e) model->observations+=rows;
        }
        __syncthreads();
        if(!e) model->rows=0;
    }
    __shared__ int selected[8 * 8];
    __shared__ float cutoff[8], inverse_width[8];
    const bool soft_votes = predict && predicted_logits && policy.probability_temperature > 0.f;
    if (predicted_logits) {
        const int warp = e / 32, lane = e % 32;
        if (warp < rows) {
            float values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) values[i] = predicted_logits[warp * 256 + i * 32 + lane];
            if (soft_votes) {
                float sum = 0.f, square = 0.f;
                for (float value : values) { sum += value; square = fmaf(value,value,square); }
                const float mean = sum_warp_router(sum)/256.f;
                const float variance = fmaxf(sum_warp_router(square)/256.f-mean*mean,1e-8f);
                if (!lane) inverse_width[warp] = rsqrtf(variance)/policy.probability_temperature;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int best = 0;
#pragma unroll
                for (int i = 1; i < 8; ++i) if (values[i] > values[best]) best = i;
                float peak = values[best];
#pragma unroll
                for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
                const unsigned ties = __ballot_sync(0xffffffffu, values[best] == peak);
                const int chosen = ties ? __ffs(ties) - 1 : 0;
                if (soft_votes && k==7 && !lane) cutoff[warp]=peak;
                if (lane == chosen) {
                    selected[warp * 8 + k] = 32 * best + lane;
                    values[best] = -INFINITY;
                }
            }
        }
        __syncthreads();
        ids = selected;
    }
    __shared__ int misses, available, kept;
    int *row_masks = data + 4 * experts;
    const bool track = cache.vote_history && !predict && rows <= 8;
    __shared__ unsigned eligible[32];
    if (e == 0) {
        misses = available = 0;
        if (!predict && cache.deferred_count) *cache.deferred_count = 0;
        if (cache.vote_history) kept = min(8, *committed);
        if (!predict) ++*cache.epoch;
    }
    if (!predict && cache.fill_from) cache.fill_from[e] = -1;
    votes[e] = 0;
    first[e] = rows * top;
    if (track) row_masks[e] = 0;
    __syncthreads();
    if (cache.vote_history) {
        int *history = cache.vote_history;
        const unsigned previous = unsigned(history[e]);
        if (previous) {
            const unsigned votes_before = previous & 255u;
            const unsigned accepted = votes_before & ((1u << kept)-1);
            if (previous & 256u) {
                cache.frequency[e] -= __popc(votes_before ^ accepted);
                if (!accepted) cache.last_use[e] = history[experts + e];
            }
            if (!accepted) cache.last_routed[e] = history[2*experts + e];
            history[e] = 0;
        }
    }
    for (int j = e; j < rows * top; j += experts) {
        atomicAdd(votes + ids[j], 1);
        atomicMin(first + ids[j], j);
        if (track) atomicOr(row_masks + ids[j], 1 << (j / top));
    }
    __syncthreads();
    const int slot = cache.slots[e], used = votes[e];
    if (!predict && cache.deferred && used && slot >= 0 && cache.deferred[e]) {
        cache.completions[atomicAdd(cache.deferred_count,1)] = {e,slot};
        cache.deferred[e] = 0;
    }
    // One thread owns an expert's statistics in this layer. Train on every
    // observed route, including already-resident predictions, to avoid
    // making the estimate depend on earlier admission decisions.
    float confidence = 0.f;
    if (cache.reliability) {
        int &pending = cache.reliability[e];
        if (predict) {
            pending = min(used,4);
            if (pending) {
                const int stats = cache.reliability[pending * experts + e];
                const int samples = stats >> 16, credit = stats & 0xffff;
                confidence = (credit + min(8,2*pending+1)) / float(2*samples+8);
            }
        } else if (pending) {
            int &stats = cache.reliability[pending * experts + e];
            int samples = stats >> 16, credit = stats & 0xffff;
            if (samples >= 64) { samples >>= 1; credit >>= 1; }
            stats = ((samples+1)<<16) | (credit+min(2,used));
            pending = 0;
        }
    }
    if (!predict && cache.prefetched) {
        const int useful = __syncthreads_count(cache.prefetched[e] && used);
        cache.prefetched[e] = 0;
        if (!e) cache.transfers[2] += useful;
    }
    const int epoch = *cache.epoch + int(predict);
    const bool recent = cache.last_routed[e] > 0 && cache.last_routed[e] == epoch - 1;
    const bool allow_recent = !predict && policy.recent_threshold > 0 && cache.frequency[e] < policy.recent_threshold;
    // Count every actual route, including CPU misses, on a longer time scale.
    // Reuse across requests can then justify bringing a singleton into VRAM.
    int frequency = 0;
    if (cache.route_frequency) {
        frequency = cache.route_frequency[e];
        if (!predict) {
            if (!(epoch & 127)) frequency >>= 1;
            cache.route_frequency[e] = min(65535, frequency + min(used,4));
        }
    }
    const bool promote = cache.promotion_threshold && frequency >= cache.promotion_threshold;
    const bool candidate = cpu_cap && slot < 0 && used == 1 && (!recent || allow_recent) && !promote;
    const int lane = e % 32, warp = e / 32;
    const unsigned mask = __ballot_sync(__activemask(), candidate);
    if (!lane) eligible[warp] = mask;
    __syncthreads();
    __shared__ int eligible_count;
    if (policy.minimum_cpu > 1 && e == 0) {
        int count = 0;
        for (int j = 0; j < (experts+31)/32; ++j) count += __popc(eligible[j]);
        eligible_count = count;
    }
    if (policy.minimum_cpu > 1) __syncthreads();
    int rank_cpu = __popc(mask & ((1u << lane) - 1));
    for (int j = 0; candidate && j < warp; ++j) rank_cpu += __popc(eligible[j]);
    if (!predict && cache.latency && rows <= 4) {
        const int cold = __syncthreads_count(slot < 0 && used > 0);
        const int available_cpu = min(cpu_cap,__syncthreads_count(candidate));
        __shared__ int chosen_cap;
        if (!e) {
            auto &trial = *cache.trial;
            trial.bin = -1;
            chosen_cap = available_cpu;
            if (available_cpu >= 2) {
                const int bin = min(3,(available_cpu-2)/2)*4 + min(3,(cold-available_cpu)/2);
                const auto &history = cache.latency->bins[bin];
                const int seen = history.samples[0]+history.samples[1]+history.samples[2];
                int arm = 0;
                if (seen < 9 || seen % 32 == 0) arm = seen < 9 ? seen%3 : (seen/32)%3;
                else for (int a=1;a<3;++a) if (history.mean_us[a]<history.mean_us[arm]) arm=a;
                chosen_cap = (available_cpu*(3-arm)+1)/3;
                trial = {route_clock(),bin,arm};
            }
        }
        __syncthreads();
        cpu_cap = chosen_cap;
    }
    if (policy.overlap_us && !predict && cpu_cap > 0 && cpu_cap <= 9 && rows <= 4) {
        const int cold = __syncthreads_count(slot < 0 && used > 0);
        const int singles = __syncthreads_count(candidate);
        __shared__ int allocation;
        if (!e) {
            // Measured service time for one to nine cold singletons on the
            // six-worker laptop profile. GPU work overlaps CPU execution.
            constexpr int worker_us[]{0,128,158,189,274,297,317,386,406,440};
            int best = policy.overlap_us + cold * policy.copy_us;
            allocation = 0;
            for (int n = 1; n <= min(singles,cpu_cap); ++n) {
                const int time = max(worker_us[n],policy.overlap_us + (cold-n)*policy.copy_us);
                if (time <= best) { best = time; allocation = n; }
            }
        }
        __syncthreads();
        cpu_cap = allocation;
    }
    bool cpu = candidate && rank_cpu < cpu_cap && (policy.minimum_cpu <= 1 || eligible_count >= policy.minimum_cpu);
    if (policy.cpu_pairs && !predict && cpu_cap) {
        const int singles = __syncthreads_count(cpu);
        const bool pair = slot < 0 && used == 2 && !recent;
        const unsigned pairs = __ballot_sync(__activemask(), pair);
        if (!lane) eligible[warp] = pairs;
        __syncthreads();
        if (pair) {
            int rank = __popc(pairs & ((1u << lane) - 1));
            for (int j = 0; j < warp; ++j) rank += __popc(eligible[j]);
            cpu = rank < policy.cpu_pairs && singles + 2 * (rank + 1) <= cpu_cap;
        }
    }
    const bool protect_previous = predict && *cache.epoch > 0;
    const bool likely = !predict || rows < policy.prediction_votes || used >= policy.prediction_votes || recent;
    bool miss = used && slot < 0 && !cpu && likely;
    float expected = 0.f;
    if (soft_votes) {
        // A repeated miss generally needs a weight transfer. A singleton can
        // often use a CPU worker. Sum both probabilities over the proposal rows.
        float none = 1.f, one = 0.f;
        for (int r=0; r<rows; ++r) {
            const float z = (predicted_logits[256*r+e]-cutoff[r])*inverse_width[r];
            const float p = 1.f/(1.f+expf(-fminf(18.f,fmaxf(-18.f,z))));
            one = one*(1.f-p) + none*p;
            none *= 1.f-p;
        }
        expected=fminf(1.f,fmaxf(0.f,1.f-none-(recent?0.f:1.f-policy.singleton_cost)*one));
        miss = slot<0 && expected>=policy.prefetch_threshold;
    }
    if (predict && cache.reliability) {
        expected = confidence;
        miss = used && slot < 0 && expected >= policy.prefetch_threshold;
    }
    const bool provisional = cache.probation && cache.probation[e];
    const bool victim = !used && slot >= 0 && (provisional || !(protect_previous && cache.last_use[e] >= *cache.epoch));
    if (cpu || !likely) votes[e] = -used;
    if (miss) atomicAdd(&misses, 1);
    if (victim) atomicAdd(&available, 1);
    if (!predict && *cache.epoch > 1 && ((*cache.epoch - 1) & policy.decay_mask) == 0) cache.frequency[e] >>= 1;
    __syncthreads();
    int loads = min(available, predict ? min(misses, limit) : misses);
    if (cache.probation && predict) {
        const int pending = __syncthreads_count(provisional);
        const int expendable = __syncthreads_count(victim && provisional);
        loads = min(loads,max(0,cache.probation_limit-pending)+expendable);
    }
    if (e == 0) {
        *cache.count = loads;
        if (cache.transfers) cache.transfers[int(predict)] += loads;
        if (cache.transfers && cache.deferred)
            cache.transfers[predict ? 3 : 4] += predict ? max(0, loads - cache.full_predictions) : *cache.deferred_count;
    }
    if (loads && experts == 256) {
        uint64_t key = UINT64_MAX;
        if (miss)
            key = (soft_votes || (predict && cache.reliability)) ? (uint64_t(0x3f800000u-__float_as_uint(expected))<<32)|unsigned(e) :
                               (uint64_t(rows - used) << 32) | unsigned(first[e]);
        if (victim) {
            const uint64_t qualified = cache.probation && !provisional ? uint64_t(1)<<62 : 0;
            key = (uint64_t(1) << 63) | qualified | (uint64_t(replacement_frequency(cache,e,epoch,policy.age_period)) << 42) |
                  (uint64_t(unsigned(cache.last_use[e])) << 10) | unsigned(slot);
        }
#if __CUDA_ARCH__ >= 800
        if (loads <= policy.small_fills)
            rank_small_fills(key, e, miss, victim, loads, requests, victims);
        else
#endif
            rank_cache_256(key, e, misses, loads, requests, victims);
    } else if (loads && (miss || victim)) {
        int rank = 0;
        for (int j = 0; j < experts; ++j) {
            if (miss) {
                if (cache.slots[j] < 0 && (votes[j] > used || (votes[j] == used && first[j] < first[e]))) ++rank;
            } else if (!votes[j] && cache.slots[j] >= 0 &&
                       !(protect_previous && cache.last_use[j] >= *cache.epoch)) {
                const int f = replacement_frequency(cache,j,epoch,policy.age_period);
                const int lf = replacement_frequency(cache,e,epoch,policy.age_period);
                const int t = cache.last_use[j], lt = cache.last_use[e];
                if (f < lf || (f == lf && (t < lt || (t == lt && cache.slots[j] < slot)))) ++rank;
            }
        }
        if (rank < loads) (miss ? requests : victims)[rank] = e;
    }
    __syncthreads();
    if (e < loads) {
        const int src = requests[e], old = victims[e], dst = cache.slots[old];
        cache.copies[e] = {src, dst};
        if (cache.deferred) {
            cache.deferred[old] = 0;
            cache.deferred[src] = predict && e >= cache.full_predictions;
        }
        if (predict && cache.prefetched) cache.prefetched[src] = 1;
        if (!predict && cache.fill_from) cache.fill_from[dst] = src;
        cache.slots[old] = -1;
        cache.slots[src] = dst;
        if (cache.probation) {
            cache.probation[old] = 0;
            cache.probation[src] = int(predict);
        }
        cache.last_use[src] = *cache.epoch;
    }
    __syncthreads();
    if (track && used) {
        cache.vote_history[e] = row_masks[e] | (cache.slots[e] >= 0 || policy.count_all ? 256 : 0);
        cache.vote_history[experts + e] = cache.last_use[e];
        cache.vote_history[2*experts + e] = cache.last_routed[e];
    }
    if (!predict && used) {
        if (cache.probation) cache.probation[e] = 0;
        if (cache.slots[e] >= 0 || policy.count_all) cache.frequency[e] += used;
        if (cache.slots[e] >= 0) cache.last_use[e] = *cache.epoch;
    }
    if (!predict && used) cache.last_routed[e] = *cache.epoch;
}

struct CacheMatrix {
    const uint4 *host;
    uint4 *device;
    size_t stride;
};

// Pull original GGUF bytes from page-locked host memory. The copy list is
// device-generated and may change on every replay of the same CUDA Graph.
__device__ __forceinline__ void copy_expert_matrix(CacheMatrix m, ExpertTransfer copy,
                                                  int block, int blocks) {
    const uint4 *src = m.host + size_t(copy.expert) * m.stride;
    uint4 *dst = m.device + size_t(copy.slot) * m.stride;
    const unsigned step = blocks * blockDim.x;
    const size_t count = m.stride;
    size_t k = block * blockDim.x + threadIdx.x;
    for (; k + 3 * step < count; k += 4 * step) {
        const uint4 a = src[k], b = src[k + step], c = src[k + 2 * step], d = src[k + 3 * step];
        dst[k] = a;
        dst[k + step] = b;
        dst[k + 2 * step] = c;
        dst[k + 3 * step] = d;
    }
    for (; k < count; k += step) dst[k] = src[k];
}
// Issue a burst of adjacent PCIe cache lines before consuming the loads. Host
// weights are immutable. The streaming hint leaves L2 space for GPU-resident experts.
template<int Burst, bool Streaming>
__global__ void stream_expert_copies(CacheState cache, CacheMatrix gate, CacheMatrix up, CacheMatrix down,
                                     bool down_only, bool interleave) {
    const int count = *cache.count;
    if (!count) return;
    const int chunk = blockDim.x * Burst;
    const int ng = down_only ? 0 : int((gate.stride + chunk - 1) / chunk);
    const int nu = down_only ? 0 : int((up.stride + chunk - 1) / chunk);
    const int per = ng + nu + int((down.stride + chunk - 1) / chunk);
    for (int task = blockIdx.x; task < count * per; task += gridDim.x) {
        const int job = interleave ? task % count : task / per;
        int tile = interleave ? task / count : task % per;
        const CacheMatrix *matrix = &gate;
        if (tile >= ng) {
            tile -= ng;
            matrix = &up;
            if (tile >= nu) { tile -= nu; matrix = &down; }
        }
        const auto copy = cache.copies[job];
        const size_t offset = size_t(tile) * chunk + threadIdx.x;
        const auto *src = matrix->host + size_t(copy.expert) * matrix->stride;
        auto *dst = matrix->device + size_t(copy.slot) * matrix->stride;
        uint4 values[Burst];
#pragma unroll
        for (int i = 0; i < Burst; ++i) {
            const size_t pos = offset + i * blockDim.x;
            if (pos < matrix->stride) values[i] = Streaming ? __ldcs(src + pos) : src[pos];
        }
#pragma unroll
        for (int i = 0; i < Burst; ++i) {
            const size_t pos = offset + i * blockDim.x;
            if (pos < matrix->stride) __stcg(dst + pos, values[i]);
        }
    }
}
__global__ void load_expert_copies(CacheState cache, CacheMatrix gate, CacheMatrix up, CacheMatrix down) {
    const int copies = *cache.count;
    for (int job = 0; job < copies; ++job) {
        const ExpertTransfer copy = cache.copies[job];
        copy_expert_matrix(gate, copy, blockIdx.x, gridDim.x);
        copy_expert_matrix(up, copy, blockIdx.x, gridDim.x);
        copy_expert_matrix(down, copy, blockIdx.x, gridDim.x);
    }
}
__global__ void load_down_copies(CacheState cache, CacheMatrix down) {
    const int copies = *cache.count;
    for (int i = 0; i < copies; ++i) copy_expert_matrix(down, cache.copies[i], blockIdx.x, gridDim.x);
}

// Forecasts can bring in just the gate/up pair or just the down matrix.
// A real route completes any missing bytes before the expert kernels run.
__global__ void load_partial_predictions(CacheState cache, CacheMatrix gate, CacheMatrix up,
                                         CacheMatrix down, bool prediction, bool gate_first) {
    for (int i = 0; i < *cache.count; ++i) {
        const auto copy = cache.copies[i];
        const bool full = !prediction || i < cache.full_predictions;
        if (full || gate_first) {
            copy_expert_matrix(gate, copy, blockIdx.x, gridDim.x);
            copy_expert_matrix(up, copy, blockIdx.x, gridDim.x);
        }
        if (full || !gate_first) copy_expert_matrix(down, copy, blockIdx.x, gridDim.x);
    }
    if (!prediction) {
        for (int i = 0; i < *cache.deferred_count; ++i) {
            const auto copy = cache.completions[i];
            if (gate_first) copy_expert_matrix(down, copy, blockIdx.x, gridDim.x);
            else {
                copy_expert_matrix(gate, copy, blockIdx.x, gridDim.x);
                copy_expert_matrix(up, copy, blockIdx.x, gridDim.x);
            }
        }
    }
}

// The copy list is generated on the GPU during graph replay. Bulk transfers
// use the hardware copy path between global and shared memory for each tile,
// leaving a single issuing thread per CTA and preserving the raw GGUF bytes.
template<int Tile>
__global__ void load_bulk_experts(CacheState cache, CacheMatrix gate, CacheMatrix up, CacheMatrix down,
                                  bool down_only) {
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    __shared__ __align__(128) unsigned char payload[Tile];
    __shared__ __align__(8) unsigned long long barrier;
    if (threadIdx.x != 0) return;
    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(payload));
    const unsigned sync = static_cast<unsigned>(__cvta_generic_to_shared(&barrier));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sync) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    unsigned phase = 0;
    for (int job = 0; job < *cache.count; ++job) {
        const auto copy = cache.copies[job];
        for (int i = down_only ? 2 : 0; i < 3; ++i) {
            const auto &matrix = i == 0 ? gate : i == 1 ? up : down;
            const auto total = matrix.stride * sizeof(uint4);
            const auto *source = reinterpret_cast<const unsigned char *>(matrix.host + size_t(copy.expert)*matrix.stride);
            auto *dest = reinterpret_cast<unsigned char *>(matrix.device + size_t(copy.slot)*matrix.stride);
            for (size_t offset = size_t(blockIdx.x)*Tile; offset < total; offset += size_t(gridDim.x)*Tile) {
                const unsigned bytes = unsigned(min(size_t(Tile),total-offset));
                unsigned long long state;
                asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %0, [%1], %2;"
                             : "=l"(state) : "r"(sync),"r"(bytes) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem),"l"(source+offset),"r"(bytes),"r"(sync) : "memory");
                unsigned ready;
                do {
                    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%1], %2; "
                                 "selp.u32 %0, 1, 0, P; }" : "=r"(ready) : "r"(sync),"r"(phase) : "memory");
                } while (!ready);
                phase ^= 1;
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                             :: "l"(dest+offset),"r"(smem),"r"(bytes) : "memory");
                asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group 0;" ::: "memory");
            }
        }
    }
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sync) : "memory");
#else
    for (int job = 0; job < *cache.count; ++job) {
        const auto copy = cache.copies[job];
        if (!down_only) {
            copy_expert_matrix(gate,copy,blockIdx.x,gridDim.x);
            copy_expert_matrix(up,copy,blockIdx.x,gridDim.x);
        }
        copy_expert_matrix(down,copy,blockIdx.x,gridDim.x);
    }
#endif
}
#include "pipeline_copy.cuh"
// A small transfer uses just its own block group. Independent fills can
// issue PCIe reads concurrently without making one expert occupy the grid.
__global__ void load_parallel_experts(CacheState cache, CacheMatrix gate, CacheMatrix up,
                                      CacheMatrix down, int blocks_per_expert, bool down_only) {
    const int group = blockIdx.x / blocks_per_expert;
    const int block = blockIdx.x % blocks_per_expert;
    const int groups = gridDim.x / blocks_per_expert;
    const int copies = *cache.count;
    for (int job = group; job < copies; job += groups) {
        const ExpertTransfer copy = cache.copies[job];
        if (!down_only) {
            copy_expert_matrix(gate, copy, block, blocks_per_expert);
            copy_expert_matrix(up, copy, block, blocks_per_expert);
        }
        copy_expert_matrix(down, copy, block, blocks_per_expert);
    }
}
} // namespace slave::native
