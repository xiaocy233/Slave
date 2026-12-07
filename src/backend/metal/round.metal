#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void sm_mask(device half *mask, device const int *position, constant uint4 &a, uint2 p [[thread_position_in_grid]]) {
    int pos = position[p.y], last = a.w ? position[a.y-1] : pos;
    mask[p.y*a.x+p.x] = int(p.x) <= last && (!a.z || int(p.x) > pos-int(a.z)) ? half(0) : -half(INFINITY);
}
kernel void sm_prefix(device int *out, device const float *score, constant uint4 &a) {
    uint n = 0;
    while (n < a.x && score[n] >= 0.15f) ++n;
    *out = min(n+2, a.x+1);
}

// One SIMD group per vocabulary tile. Store a stable max and its normalizer
// so the second reduction never materializes a full probability tensor.
struct Tile { float peak, sum; uint index; };

struct MtpQ6Block {
    uchar low[128], high[64];
    char scales[16];
    half d;
};
static_assert(sizeof(MtpQ6Block) == 210, "Q6_K block layout");

// Each SIMD group owns a vocabulary tile. Score its finalists directly from
// packed GGUF rows so the draft never materializes dequantized vocabulary rows.
kernel void sm_mtp_rerank(device Tile *out, device const float *rough, device const MtpQ6Block *weights,
                          device const float *hidden, constant uint *args, uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint tile = group * 4 + simd;
    uint width = args[0], vocab = args[1], tile_width = args[2];
    uint first = tile * tile_width, end = min(first + tile_width, vocab);
    if (first >= vocab) return;
    uint excluded[4];
    float best = -INFINITY;
    uint best_id = first;
    for (uint pick = 0; pick < 4; ++pick) {
        float local_max = -INFINITY;
        uint local_id = 0xffffffffu;
        for (uint i = first + lane; i < end; i += 32) {
            bool used = false;
            for (uint j = 0; j < pick; ++j) used |= i == excluded[j];
            float value = rough[i];
            if (!used && (value > local_max || (value == local_max && i < local_id))) {
                local_max = value;
                local_id = i;
            }
        }
        float peak = simd_max(local_max);
        uint id = simd_min(local_max == peak ? local_id : 0xffffffffu);
        if (id >= vocab) break;
        excluded[pick] = id;
        uint blocks = width / 256;
        device const MtpQ6Block *row = weights + size_t(id) * blocks;
        uint quadrant = (lane / 4) % 4, offset = 8 * (lane % 4);
        uint lo = 64 * (lane / 16) + 32 * (quadrant % 2) + offset;
        uint hi = 32 * (lane / 16) + offset;
        float sum = 0;
        for (uint b = 0; b < blocks; ++b) {
            float partial = 0;
            for (uint j = 0; j < 8; ++j) {
                uint l = (row[b].low[lo + j] >> (4 * (quadrant / 2))) & 15;
                uint h = (row[b].high[hi + j] >> (2 * quadrant)) & 3;
                partial += hidden[b * 256 + 8 * lane + j] * (int(l | (h << 4)) - 32);
            }
            sum += partial * (float(row[b].d) * row[b].scales[lane / 2]);
        }
        float score = simd_sum(sum);
        if (score > best || (score == best && id < best_id)) { best = score; best_id = id; }
    }
    if (lane == 0) out[tile] = {best, 0, best_id};
}

kernel void sm_top_tiles(device Tile *out, device const float *logits, constant uint4 &a,
                         uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint first = g.x*256, end = min(first+256, a.x);
    float peak = -INFINITY;
    uint index = 0xffffffff;
    for (uint i=first+lane; i<end; i+=32) {
        float v = logits[g.y*a.y+i];
        if (v > peak || (v == peak && i < index)) { peak=v; index=i; }
    }
    float m = simd_max(peak);
    index = simd_min(peak == m ? index : 0xffffffffu);
    float sum = 0;
    if (a.w) for (uint i=first+lane; i<end; i+=32) sum += exp(logits[g.y*a.y+i]-m);
    sum = simd_sum(sum);
    if (lane == 0) out[g.y*a.z+g.x] = {m,sum,index};
}
kernel void sm_top_reduce(device uint *out, device const Tile *tiles, constant uint4 &a,
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    tiles += row * a.x;
    float peak = -INFINITY;
    uint index = 0xffffffffu;
    for (uint i = tid; i < a.x; i += 256) {
        Tile t = tiles[i];
        if (t.peak > peak || (t.peak == peak && t.index < index)) { peak = t.peak; index = t.index; }
    }
    float m = simd_max(peak);
    index = simd_min(peak == m ? index : 0xffffffffu);
    threadgroup float tg_m[8];
    threadgroup uint  tg_i[8];
    if (lane == 0) { tg_m[sg] = m; tg_i[sg] = index; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = 0.f;
    uint gi = 0;
    if (sg == 0) {
        peak = lane < 8 ? tg_m[lane] : -INFINITY;
        index = lane < 8 ? tg_i[lane] : 0xffffffffu;
        gm = simd_max(peak);
        gi = simd_min(peak == gm ? index : 0xffffffffu);
        if (lane == 0) tg_m[0] = gm;
    }
    if (a.w) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float M = tg_m[0];
        float sum = 0.f;
        for (uint i = tid; i < a.x; i += 256) sum += tiles[i].sum * exp(tiles[i].peak - M);
        sum = simd_sum(sum);
        if (lane == 0) tg_m[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tsum = simd_sum(lane < 8 ? tg_m[lane] : 0.f);
            if (lane == 0) { out[row] = gi; out[a.y + row] = as_type<uint>(1.0f / tsum); }
        }
        return;
    }
    if (sg == 0 && lane == 0) out[row] = gi;
}

// Keep inputs in a shared work area until the coordinator completes. Missing GPU
// slots are negative. Neither the vector kernel nor the final sum reads them.
struct ExpertBeginArgs {
    uint width, top, rows, live, xstride, istride, wstride, pstride, pred_mode, skip_x;
    uint gpu_stage1, pack_dedup, map_rows;
};
kernel void sm_expert_begin(device float *work, device const float *x, device const int *ids,
                            device const float *weights, device const float *pred,
                            device int *routed_out, device const int *gpu_map,
                            constant ExpertBeginArgs &a, uint2 g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    size_t tokens = size_t(a.rows) * a.width, jobs = size_t(a.rows) * a.top;
    if (a.gpu_stage1) {
        threadgroup int tg_slots[32];
        if (sg < 4 && lane < 8) {
            int slot = -1;
            if (sg < a.rows) {
                int id = ids[size_t(sg) * a.istride + lane];
                ((device int *)(work + tokens))[size_t(sg) * 8 + lane] = id;
                if (sg < a.map_rows && uint(id) < 1024u)
                    slot = gpu_map[id];
                routed_out[size_t(sg) * 8 + lane] = slot;
            }
            tg_slots[sg * 8 + lane] = slot;
        }
        if (a.pred_mode == 1 && sg < a.live) {
            device const float *prow = pred + size_t(sg) * a.pstride;
            float v[8];
            for (ushort j = 0; j < 8; ++j)
                v[j] = prow[lane * 8 + j];
            uint my_id = 0;
            for (ushort k = 0; k < 8; ++k) {
                float best_p = -INFINITY;
                uint best_i = 0xffffffffu;
                for (ushort j = 0; j < 8; ++j) {
                    uint idx = lane * 8 + j;
                    if (v[j] > best_p || (v[j] == best_p && idx < best_i)) {
                        best_p = v[j];
                        best_i = idx;
                    }
                }
                float peak = simd_max(best_p);
                uint winner = simd_min(best_p == peak ? best_i : 0xffffffffu);
                if (lane == k) my_id = winner;
                for (ushort j = 0; j < 8; ++j)
                    if (lane * 8 + j == winner) v[j] = -INFINITY;
            }
            if (lane < 8)
                ((device int *)(work + tokens + 2 * jobs))[size_t(sg) * 8 + lane] = int(my_id);
        } else if (a.pred_mode == 2 && sg < a.live && lane < 8) {
            ((device int *)(work + tokens + 2 * jobs))[size_t(sg) * 8 + lane] =
                ((device const int *)pred)[size_t(sg) * a.pstride + lane];
        }
        if (a.pack_dedup) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                int slot = tg_slots[lane];
                bool valid = (slot >= 0);
                bool is_first = valid;
                uchar4 mask = uchar4(0xff);
                if (valid) {
                    for (ushort j = 0; j < 32; ++j) {
                        if (tg_slots[j] == slot) {
                            if (j < lane) is_first = false;
                            mask[j >> 3] = uchar(j & 7);
                        }
                    }
                }
                ushort u = simd_prefix_exclusive_sum(ushort(is_first ? 1 : 0));
                ushort total_hit = simd_sum(ushort(is_first ? 1 : 0));
                device int2 *hit_jobs = (device int2 *)(routed_out + 32);
                if (lane >= total_hit)
                    hit_jobs[lane] = int2(-1, -1);
                if (is_first)
                    hit_jobs[u] = int2(slot, as_type<int>(mask));
            }
        }
        return;
    }

    uint r = g.y, col = g.x * 256 + tid;
    if (!a.skip_x && col < a.width && r < a.live)
        work[size_t(r) * a.width + col] = x[size_t(r) * a.xstride + col];
    if (g.x != 0) return;
    if (tid < a.top) {
        size_t j = size_t(r) * a.top + tid;
        ((device int *)(work + tokens))[j] = ids[size_t(r) * a.istride + tid];
        if (!a.skip_x)
            work[tokens + jobs + j] = weights[size_t(r) * a.wstride + tid];
    }
    if (a.pred_mode == 1 && sg == 0 && r < a.live && a.top == 8) {
        device const float *prow = pred + size_t(r) * a.pstride;
        float v[8];
        for (ushort j = 0; j < 8; ++j)
            v[j] = prow[lane * 8 + j];
        uint my_id = 0;
        for (ushort k = 0; k < 8; ++k) {
            float best_p = -INFINITY;
            uint best_i = 0xffffffffu;
            for (ushort j = 0; j < 8; ++j) {
                uint idx = lane * 8 + j;
                if (v[j] > best_p || (v[j] == best_p && idx < best_i)) {
                    best_p = v[j];
                    best_i = idx;
                }
            }
            float peak = simd_max(best_p);
            uint winner = simd_min(best_p == peak ? best_i : 0xffffffffu);
            if (lane == k) my_id = winner;
            for (ushort j = 0; j < 8; ++j)
                if (lane * 8 + j == winner) v[j] = -INFINITY;
        }
        if (lane < 8)
            ((device int *)(work + tokens + 2 * jobs))[size_t(r) * 8 + lane] = int(my_id);
    } else if (a.pred_mode == 2 && tid < a.top && r < a.live) {
        ((device int *)(work + tokens + 2 * jobs))[size_t(r) * a.top + tid] =
            ((device const int *)pred)[size_t(r) * a.pstride + tid];
    }
}
struct ExpertEndArgs {
    uint width, top, rows, live, sstride, gstride, has_res, has_gate;
};
kernel void sm_expert_end(device float *out, device const int *slots, device const float *down,
                          device const float *shared_down, device const float *shared_gate,
                          device const float *work, constant ExpertEndArgs &a,
                          uint2 g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.y, i = g.x * 256 + tid;
    if (i >= a.width || r >= a.rows) return;
    size_t tokens = size_t(a.rows) * a.width, jobs = size_t(a.rows) * a.top;
    float sum = 0.f;
    if (r < a.live) {
        size_t j = size_t(r) * a.top;
        if (a.has_res) {
            device const float *w = work + tokens + jobs + j;
            for (uint k = 0; k < a.top; ++k)
                if (slots[j + k] >= 0)
                    sum = fma(down[(j + k) * a.width + i], w[k], sum);
        }
        if (((device const int *)(work + tokens + 3 * jobs))[0])
            sum += (work + tokens + 3 * jobs + 4)[size_t(r) * a.width + i];
    }
    float sval = shared_down[size_t(r) * a.sstride + i];
    if (a.has_gate)
        sval *= 1.f / (1.f + exp(-shared_gate[size_t(r) * a.gstride]));
    out[size_t(r) * a.width + i] = sum + sval;
}

kernel void sm_live_ids(device int *out,device const int *ids,device const int *live,constant uint4 &a,uint2 p [[thread_position_in_grid]]) {
    out[p.y*a.x+p.x]=int(p.y)<*live ? ids[p.y*a.y+p.x] : -1;
}
kernel void sm_expert_sum(device float *out,device const float *down,device const float *weights,device const float *shared,device const int *live,
                          constant uint4 &a,uint2 p [[thread_position_in_grid]]) {
    float sum=0;
    if (!a.w || int(p.y)<*live) for (uint k=0;k<a.y;++k)
        sum+=down[(size_t(p.y)*a.y+k)*a.x+p.x]*weights[p.y*a.z+k];
    out[p.y*a.x+p.x]=sum+shared[p.y*a.x+p.x];
}
kernel void sm_conv4(device float *out,device const float *qkv,device const float4 *filter,device float *bank,device const int *back,
                     constant uint4 &a,uint ch [[thread_position_in_grid]]) {
    uint channels=a.x,rows=a.y;
    if (ch >= channels) return;
    size_t i=size_t(*back)*3*channels+3*ch;
    float3 v=float3(bank[i],bank[i+1],bank[i+2]); float4 w=filter[ch];
    for (uint r=0;r<rows;++r) {
        float x=qkv[r*a.z+ch], y=dot(float4(v,x),w);
        out[r*channels+ch]=y/(1+exp(-y));
        v=float3(v.y,v.z,x);
        size_t slot=((rows-1-r)*channels+ch)*3;
        bank[slot]=v.x; bank[slot+1]=v.y; bank[slot+2]=v.z;
    }
}

// The anchor is always committed. Later recurrent states differ by one rank-one
// update per head and token. Reapply only the updates selected by rollback.
inline float4 sm_committed(float4 state, device const float *updates, device const int *control,
                           uint slots, uint heads, uint head, uint row, uint lane) {
    int keep = control[0] - control[2];
    uint base = uint(control[1]) * slots * heads + head;
    for (int t = 1; t < keep; ++t) {
        device const float *u = updates + (base + t * heads) * 260;
        float4 key = ((device const float4 *)u)[lane];
        state = fma(key, float4(u[128 + row]), state * u[256]);
    }
    return state;
}
kernel void sm_gdn_restore(device float4 *out, device const float4 *bank,
                           device const int *control, constant uint *a,
                           uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = group.x * 4 + simd, head = group.y, idx = (head * 128 + row) * 32 + lane;
    out[idx] = sm_committed(bank[idx], (device const float *)(bank + a[0] * 128 * 32), control, a[1], a[0], head, row, lane);
}

kernel void sm_gdn128(device float *out, device const float4 *q, device const float4 *k,
                      device const float *v, device const float *alpha, device const float *beta,
                      device const float *bias, device const float *rate, device float4 *bank,
                      device const int *control, constant uint *a,
                      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = group.x * 4 + simd, head = group.y, h = head % a[0];
    uint state_row = (head * 128 + row) * 32 + lane, slot_stride = a[1] * 128 * 32;
    device float *updates = (device float *)(bank + slot_stride);
    float4 state;
    uint write_base = 0;
    if (a[8]) {
        state = sm_committed(bank[state_row], updates, control, a[8], a[1], head, row, lane);
        write_base = uint(1 - control[1]) * a[8] * a[1] + head;
    } else {
        state = bank[uint(*control) * slot_stride + state_row];
    }
    for (uint t = 0; t < a[2]; ++t) {
        float logit = alpha[t * a[5] + head] + bias[head];
        float decay = exp(select(log(1 + exp(logit)), logit, logit > 20) * rate[head]);
        float update = 1 / (1 + exp(-beta[t * a[6] + head]));
        float4 key = k[t * a[4] + h * 32 + lane];
        float4 query = q[t * a[3] + h * 32 + lane];
        state *= decay;
        float predicted = 0;
        for (uint j = 0; j < 4; ++j) predicted += state[j] * key[j];
        float delta = (v[t * a[7] + head * 128 + row] - simd_sum(predicted)) * update;
        state = fma(key, float4(delta), state);
        float result = 0;
        for (uint j = 0; j < 4; ++j) result += state[j] * query[j];
        result = simd_sum(result);
        if (lane == 0) out[(t * a[1] + head) * 128 + row] = result * rsqrt(128.f);
        if (!a[8]) {
            bank[(a[2] - 1 - t) * slot_stride + state_row] = state;
        } else if (t == 0) {
            bank[state_row] = state;
        } else {
            device float *u = updates + (write_base + t * a[1]) * 260;
            if (row == 0) {
                ((device float4 *)u)[lane] = key;
                if (lane == 0) u[256] = decay;
            }
            if (lane == 0) u[128 + row] = delta;
        }
    }
}

kernel void sm_hc_combine(device float *out, device const float *residual, device const float *branch,
                          device const float *inject, constant uint4 &args,
                          uint2 p [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float weight = lane < args.y ? 2.f / (1.f + exp(-inject[p.y * args.z + lane])) : 0.f;
    float value = branch[p.y * args.w + p.x];
    for (uint stream = 0; stream < args.y; ++stream) {
        uint index = (p.y * args.y + stream) * args.x + p.x;
        out[index] = fma(value, simd_shuffle(weight, ushort(stream)), residual[index]);
    }
}

struct PleIq4Block {
    half d;
    uchar qs[16];
};
static_assert(sizeof(PleIq4Block) == 18, "IQ4_NL block layout");
constant short k_ple_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

kernel void sm_ple_iq4_nl(device float *out, device const PleIq4Block *src, constant uint4 &a,
                          uint2 p [[thread_position_in_grid]]) {
    uint blocks = a.x / 32;
    if (p.x >= blocks * 16 || p.y >= a.y) return;
    uint b = p.x / 16, j = p.x % 16;
    device const PleIq4Block &blk = src[size_t(p.y) * blocks + b];
    float d = float(blk.d);
    uchar q = blk.qs[j];
    size_t base = size_t(p.y) * a.x + b * 32 + j;
    out[base] = d * float(k_ple_iq4nl[q & 0x0f]);
    out[base + 16] = d * float(k_ple_iq4nl[q >> 4]);
}

kernel void sm_ple_conv(device float *out, device const float *normed, device float *state,
                        device const int *snapshot, device const packed_half4 *filter,
                        device const float *gated, device const float *x,
                        constant uint *a, uint ch [[thread_position_in_grid]]) {
    uint channels = a[0], rows = a[1], ngram = a[2], slots = a[3], h = 3 * ngram;
    if (ch >= channels) return;
    size_t state_stride = size_t(h) * channels;
    int snap = *snapshot;
    float buf[32];
    for (uint k = 0; k < h; ++k)
        buf[k] = state[size_t(snap) * state_stride + size_t(ch) * h + k];
    for (uint r = 0; r < rows; ++r)
        buf[h + r] = normed[size_t(r) * channels + ch];
    for (uint j = 0; j < slots; ++j)
        for (uint k = 0; k < h; ++k)
            state[size_t(j) * state_stride + size_t(ch) * h + k] = buf[rows - j + k];
    float4 w = float4(filter[ch]);
    for (uint r = 0; r < rows; ++r) {
        float y = buf[r] * w.x + buf[ngram + r] * w.y + buf[2 * ngram + r] * w.z + buf[3 * ngram + r] * w.w;
        size_t idx = size_t(r) * channels + ch;
        out[idx] = x[idx] + gated[idx] + y / (1.f + exp(-y));
    }
}

inline ulong sm_qsa_key(float value, uint group) {
    uint bits = value > 0.0f ? as_type<uint>(value) : 0u;
    return (ulong(bits) << 32) | ulong(0xffffffffu - group);
}

kernel void sm_qsa_mask(device half *out, device const float *scores, device const int *positions,
                        constant uint *a, uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    uint window = a[0], stride = a[2], pool = a[3], top = a[4];
    int visible = positions[row] + 1;
    int complete = visible > 0 ? visible / int(pool) : 0;
    device half *dst = out + size_t(row) * window;
    if (complete <= int(top)) {
        if ((window & 3u) == 0u) {
            device ushort4 *dst4 = (device ushort4 *)dst;
            uint n4 = window >> 2;
            for (uint g = tid; g < n4; g += 256) {
                int col = int(g << 2);
                if (col >= visible) {
                    dst4[g] = ushort4(0xfc00u);
                } else if (col + 4 <= visible) {
                    dst4[g] = ushort4(0u);
                } else {
                    dst4[g] = ushort4(col < visible ? 0u : 0xfc00u,
                                      col + 1 < visible ? 0u : 0xfc00u,
                                      col + 2 < visible ? 0u : 0xfc00u,
                                      col + 3 < visible ? 0u : 0xfc00u);
                }
            }
        } else {
            for (uint i = tid; i < window; i += 256)
                dst[i] = int(i) < visible ? half(0) : -half(INFINITY);
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint s_pos_total;
    threadgroup ulong s_cutoff;
    device const float *probs = scores + size_t(row) * stride;

    if (tid == 0)
        atomic_store_explicit(&s_pos_total, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_pos = 0;
    for (int id = int(tid); id < complete; id += 256)
        local_pos += uint(probs[id] > 0.0f);
    if (local_pos)
        atomic_fetch_add_explicit(&s_pos_total, local_pos, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool positive_only = atomic_load_explicit(&s_pos_total, memory_order_relaxed) >= top;
    ulong prefix_val = 0ul, prefix_mask = 0ul;
    int rank = int(top) - 1;

    for (int b = 7; b >= 0; --b) {
        uint shift = uint(b * 8);
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int id = int(tid); id < complete; id += 256) {
            float sc = probs[id];
            if (positive_only && !(sc > 0.0f))
                continue;
            ulong k = sm_qsa_key(sc, uint(id));
            if ((k & prefix_mask) == prefix_val)
                atomic_fetch_add_explicit(&hist[uint((k >> shift) & 0xfful)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int c = int(atomic_load_explicit(&hist[bin], memory_order_relaxed));
                if (rank < c) {
                    chosen = uint(bin);
                    break;
                }
                rank -= c;
            }
            s_cutoff = prefix_val | (ulong(chosen) << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = s_cutoff;
        prefix_mask |= (0xfful << shift);
    }

    ulong cutoff = s_cutoff;
    if (pool == 4u && (window & 3u) == 0u) {
        device ushort4 *dst4 = (device ushort4 *)dst;
        uint n_groups = window >> 2;
        for (uint g = tid; g < n_groups; g += 256) {
            int col = int(g << 2);
            if (col >= visible) {
                dst4[g] = ushort4(0xfc00u);
            } else if (col + 4 <= visible) {
                bool kept = int(g) >= complete || sm_qsa_key(probs[g], g) >= cutoff;
                dst4[g] = ushort4(kept ? 0u : 0xfc00u);
            } else {
                dst4[g] = ushort4(col < visible ? 0u : 0xfc00u,
                                  col + 1 < visible ? 0u : 0xfc00u,
                                  col + 2 < visible ? 0u : 0xfc00u,
                                  col + 3 < visible ? 0u : 0xfc00u);
            }
        }
        return;
    }

    int tail_start = complete * int(pool);
    for (uint i = tid; i < window; i += 256) {
        uint g = i / pool;
        bool ok = int(i) < tail_start ? (sm_qsa_key(probs[g], g) >= cutoff) : (int(i) < visible);
        dst[i] = ok ? half(0) : -half(INFINITY);
    }
}

kernel void sm_gate_norm(device float *out,device const float *input,device const float *gate,device const float *scale,
                         constant uint *a,uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    uint start=(g.y*a[1]+g.x)*a[0], gate_start=g.y*a[2]+g.x*a[0];
    for (uint i=lane;i<a[0];i+=32) { float v=input[start+i]; sum+=v*v; }
    float inv=rsqrt(simd_sum(sum)/a[0]+as_type<float>(a[3]));
    for (uint i=lane;i<a[0];i+=32) {
        float z=gate[gate_start+i];
        out[start+i]=input[start+i]*inv*scale[i]*((a[4] ? 1.f : z)/(1+exp(-z)));
    }
}

kernel void sm_add_norm(device float *out, device const float *residual, device const float *branch,
                        device const float *scale, constant uint4 &a, uint r [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    uint w=a.x, base=r*w;
    float sum=0;
    for (uint i=lane;i<w;i+=256) {
        float v=residual[base+i]+branch[base+i];
        out[base+i]=v; sum+=v*v;
    }
    sum=simd_sum(sum);
    if ((lane%32)==0) sums[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        float sq=lane<8 ? sums[lane] : 0;
        sq=simd_sum(sq);
        if (lane==0) sums[0]=rsqrt(sq/w+as_type<float>(a.z));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<w;i+=256) out[w*a.y+base+i]=out[base+i]*sums[0]*scale[i];
}
kernel void sm_features(device float *out, device const float *f0, device const float *f1, device const float *f2,
                        device const float *f3,device const float *f4,device const float *f5,device const float *f6,
                        device const float *f7,constant uint *strides,uint3 i [[thread_position_in_grid]]) {
    device const float *features[]={f0,f1,f2,f3,f4,f5,f6,f7};
    out[(i.z*strides[1]+i.y)*strides[0]+i.x]=features[i.y][i.z*strides[2+i.y]+i.x];
}

kernel void sm_select_tiles(device int *out, device const Tile *partial, constant uint4 &a,
                            uint gid [[thread_position_in_grid]], uint ltid [[thread_index_in_threadgroup]]) {
    uint num_tiles = a.x, rows = a.y, top = a.z;
    float v = -INFINITY;
    if (gid < num_tiles) {
        for (uint r = 0; r < rows; ++r)
            v = max(v, partial[r * num_tiles + gid].peak);
    }
    threadgroup float sh[256];
    uint better = 0;
    for (uint base = 0; base < num_tiles; base += 256) {
        for (uint k = ltid; k < 256; k += 64) {
            uint j = base + k;
            float p = -INFINITY;
            if (j < num_tiles) {
                for (uint r = 0; r < rows; ++r)
                    p = max(p, partial[r * num_tiles + j].peak);
            }
            sh[k] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gid < num_tiles) {
            uint lim = min(256u, num_tiles - base);
            for (uint k = 0; k < lim; ++k) {
                float u = sh[k];
                uint j = base + k;
                better += (u > v) || (u == v && j < gid);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid < num_tiles && better < top)
        out[better] = int(gid);
}

kernel void sm_mtp_subset_q6k(device Tile *out, device const MtpQ6Block *weights, device const float *hidden,
                              device const int *tiles, constant uint4 &a,
                              uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint width = a.x, vocab = a.y;
    uint tile_idx = uint(tiles[group >> 4]);
    uint first_row = tile_idx * 256 + (group & 15) * 16 + simd * 4;
    uint blocks = width / 256;

    ushort b_loc = lane >> 3, l8 = lane & 7;
    ushort ip = l8 >> 2, sub4 = l8 & 3;
    ushort l0 = 8 * sub4, is = 8 * ip + (sub4 >> 1);
    ushort ql_off = 64 * ip + l0, qh_off = 32 * ip + l0;

    float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
    for (uint b_base = 0; b_base < blocks; b_base += 4) {
        uint b = b_base + b_loc;
        device const float *hp = hidden + b * 256 + 128 * ip + l0;
        float4 y0a = *(device const float4 *)(hp +   0), y0b = *(device const float4 *)(hp +   4);
        float4 y1a = *(device const float4 *)(hp +  32), y1b = *(device const float4 *)(hp +  36);
        float4 y2a = *(device const float4 *)(hp +  64), y2b = *(device const float4 *)(hp +  68);
        float4 y3a = *(device const float4 *)(hp +  96), y3b = *(device const float4 *)(hp + 100);
        #define SM_SUBSET_ROW(R, ACC) \
            if (first_row + (R) < vocab) { \
                device const MtpQ6Block &blk = weights[size_t(first_row + (R)) * blocks + b]; \
                ushort4 ql1u = *(device const packed_ushort4 *)(blk.low  + ql_off); \
                ushort4 ql2u = *(device const packed_ushort4 *)(blk.low  + ql_off + 32); \
                ushort4 qhu  = *(device const packed_ushort4 *)(blk.high + qh_off); \
                uchar4 ql1a = as_type<uchar4>(ql1u.xy), ql1b = as_type<uchar4>(ql1u.zw); \
                uchar4 ql2a = as_type<uchar4>(ql2u.xy), ql2b = as_type<uchar4>(ql2u.zw); \
                uchar4 qha  = as_type<uchar4>(qhu.xy),  qhb  = as_type<uchar4>(qhu.zw); \
                device const char *sc = blk.scales + is; \
                float d = float(blk.d); \
                float s0 = dot(y0a, float4((ql1a & 0x0f) | ((qha & 0x03) << 4)) - 32.f) \
                         + dot(y0b, float4((ql1b & 0x0f) | ((qhb & 0x03) << 4)) - 32.f); \
                float s1 = dot(y1a, float4((ql2a & 0x0f) | ((qha & 0x0c) << 2)) - 32.f) \
                         + dot(y1b, float4((ql2b & 0x0f) | ((qhb & 0x0c) << 2)) - 32.f); \
                float s2 = dot(y2a, float4((ql1a >>   4) | ((qha & 0x30)     )) - 32.f) \
                         + dot(y2b, float4((ql1b >>   4) | ((qhb & 0x30)     )) - 32.f); \
                float s3 = dot(y3a, float4((ql2a >>   4) | ((qha & 0xc0) >> 2)) - 32.f) \
                         + dot(y3b, float4((ql2b >>   4) | ((qhb & 0xc0) >> 2)) - 32.f); \
                ACC += d * (s0 * float(sc[0]) + s1 * float(sc[2]) + s2 * float(sc[4]) + s3 * float(sc[6])); \
            }
        SM_SUBSET_ROW(0, sum0)
        SM_SUBSET_ROW(1, sum1)
        SM_SUBSET_ROW(2, sum2)
        SM_SUBSET_ROW(3, sum3)
        #undef SM_SUBSET_ROW
    }
    float best = -INFINITY;
    uint best_id = 0xffffffffu;
    #define SM_SUBSET_FIN(R, ACC) { \
        float s = simd_sum(ACC); uint gid = first_row + (R); \
        if (gid < vocab && (s > best || (s == best && gid < best_id))) { best = s; best_id = gid; } \
    }
    SM_SUBSET_FIN(0, sum0) SM_SUBSET_FIN(1, sum1) SM_SUBSET_FIN(2, sum2) SM_SUBSET_FIN(3, sum3)
    #undef SM_SUBSET_FIN

    threadgroup float tg_val[4];
    threadgroup uint tg_id[4];
    if (lane == 0) {
        tg_val[simd] = best;
        tg_id[simd] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float v = lane < 4 ? tg_val[lane] : -INFINITY;
        uint id = lane < 4 ? tg_id[lane] : 0xffffffffu;
        float m = simd_max(v);
        uint wid = simd_min(v == m ? id : 0xffffffffu);
        if (lane == 0)
            out[group] = {m, 0.f, wid};
    }
}

kernel void sm_hc_activate(device float *out, device const float *both, constant uint *a,
                           uint2 p [[thread_position_in_grid]]) {
    uint rank = a[0], hc = a[1], rows = a[2], stride = a[3], has_inj = a[4];
    uint total_cols = rank + (has_inj ? hc : 0);
    if (p.x >= total_cols || p.y >= rows) return;
    float v = both[size_t(p.y) * stride + p.x] * (1.0f / float(hc));
    if (p.x < rank)
        out[size_t(p.y) * rank + p.x] = v / (1.0f + exp(-v));
    else
        out[size_t(rank) * rows + size_t(p.y) * hc + (p.x - rank)] = v;
}

kernel void sm_hc_combine_norm(device float *out, device const float *residual, device const float *branch,
                               device const float *inject, device const float *gamma, constant uint *a,
                               uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint hidden = a[0], hc = a[1], rows = a[2], inj_stride = a[3], br_stride = a[4];
    float eps = as_type<float>(a[5]);
    uint stream = g.x, r = g.y;
    float w = 2.0f / (1.0f + exp(-inject[size_t(r) * inj_stride + stream]));
    size_t base = (size_t(r) * hc + stream) * hidden;
    size_t total = size_t(hidden) * hc * rows;
    device const float *br = branch + size_t(r) * br_stride;
    device const float *res = residual + base;
    device float *comb_out = out + base;

    float v0 = fma(br[tid +    0], w, res[tid +    0]); comb_out[tid +    0] = v0;
    float v1 = fma(br[tid +  256], w, res[tid +  256]); comb_out[tid +  256] = v1;
    float v2 = fma(br[tid +  512], w, res[tid +  512]); comb_out[tid +  512] = v2;
    float v3 = fma(br[tid +  768], w, res[tid +  768]); comb_out[tid +  768] = v3;
    float v4 = fma(br[tid + 1024], w, res[tid + 1024]); comb_out[tid + 1024] = v4;
    float v5 = fma(br[tid + 1280], w, res[tid + 1280]); comb_out[tid + 1280] = v5;
    float v6 = fma(br[tid + 1536], w, res[tid + 1536]); comb_out[tid + 1536] = v6;
    float v7 = fma(br[tid + 1792], w, res[tid + 1792]); comb_out[tid + 1792] = v7;

    float sum_sq = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
    sum_sq = simd_sum(sum_sq);
    threadgroup float sh_sum[8];
    if (lane == 0) sh_sum[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = simd_sum(lane < 8 ? sh_sum[lane] : 0.f);
        if (lane == 0) sh_sum[0] = rsqrt(s * (1.0f / 2048.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sh_sum[0];
    device const float *gm = gamma + size_t(stream) * hidden;
    device float *norm_out = out + total + base;
    norm_out[tid +    0] = (v0 * inv_rms) * gm[tid +    0];
    norm_out[tid +  256] = (v1 * inv_rms) * gm[tid +  256];
    norm_out[tid +  512] = (v2 * inv_rms) * gm[tid +  512];
    norm_out[tid +  768] = (v3 * inv_rms) * gm[tid +  768];
    norm_out[tid + 1024] = (v4 * inv_rms) * gm[tid + 1024];
    norm_out[tid + 1280] = (v5 * inv_rms) * gm[tid + 1280];
    norm_out[tid + 1536] = (v6 * inv_rms) * gm[tid + 1536];
    norm_out[tid + 1792] = (v7 * inv_rms) * gm[tid + 1792];
}

kernel void sm_route_top8(device int *out, device const float *logits, constant uint4 &a,
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint rows = a.x, stride = a.y, dedup = a.z;
    threadgroup int tg_ids[32];
    if (sg < rows) {
        device const float *row = logits + size_t(sg) * stride;
        float v[8];
        float m = -INFINITY;
        for (ushort j = 0; j < 8; ++j) {
            v[j] = row[lane * 8 + j];
            m = max(m, v[j]);
        }
        m = simd_max(m);
        float s = 0.f;
        for (ushort j = 0; j < 8; ++j) {
            v[j] = exp(v[j] - m);
            s += v[j];
        }
        float inv_s = 1.f / simd_sum(s);
        for (ushort j = 0; j < 8; ++j)
            v[j] *= inv_s;

        uint my_id = 0;
        float my_w = 0.f;
        float top_sum = 0.f;
        for (ushort k = 0; k < 8; ++k) {
            float best_p = -1.f;
            uint best_i = 0xffffffffu;
            for (ushort j = 0; j < 8; ++j) {
                uint idx = lane * 8 + j;
                if (v[j] > best_p || (v[j] == best_p && idx < best_i)) {
                    best_p = v[j];
                    best_i = idx;
                }
            }
            float peak = simd_max(best_p);
            uint winner = simd_min(best_p == peak ? best_i : 0xffffffffu);
            top_sum += peak;
            if (lane == k) {
                my_id = winner;
                my_w = peak;
            }
            for (ushort j = 0; j < 8; ++j) {
                if (lane * 8 + j == winner)
                    v[j] = -2.f;
            }
        }
        float norm = 1.f / max(top_sum, 6.103515625e-5f);
        if (lane < 8) {
            out[sg * 8 + lane] = int(my_id);
            ((device float *)(out + 8 * rows))[sg * 8 + lane] = my_w * norm;
            if (dedup)
                tg_ids[sg * 8 + lane] = int(my_id);
        }
    }
    if (!dedup) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        int id = tg_ids[lane];
        bool is_first = true;
        uchar4 slots = uchar4(0xff);
        for (ushort j = 0; j < 32; ++j) {
            if (tg_ids[j] == id) {
                if (j < lane) is_first = false;
                slots[j / 8] = uchar(j % 8);
            }
        }
        ushort u = simd_prefix_exclusive_sum(ushort(is_first ? 1 : 0));
        ushort total = simd_sum(ushort(is_first ? 1 : 0));
        device int2 *jobs = (device int2 *)(out + 16 * rows);
        if (lane >= total)
            jobs[lane] = int2(-1, -1);
        if (is_first)
            jobs[u] = int2(id, as_type<int>(slots));
    }
}

kernel void sm_hc_q8_mix(device float *out, device const char *up, device const float *lo,
                         device const float *normalized, constant uint4 &a,
                         uint tgpig [[threadgroup_position_in_grid]],
                         ushort sgitg [[simdgroup_index_in_threadgroup]],
                         ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint rows = a.x, lo_stride = a.y;
    const short fm = ((tiisg / 4) & 4) + ((tiisg / 2) % 4);
    const short fn = ((tiisg / 4) & 2) * 2 + (tiisg % 2) * 2;
    const int ch = int(tgpig * 4 + sgitg) * 8 + fm;
    const short a_off = 1 + 2 * fn;
    const short b_off = 8 * (fm / 2) + 2 * (fm % 2);

    device const ushort *x[4];
    for (short ih = 0; ih < 4; ++ih) {
        x[ih] = (device const ushort *)(up + size_t(ih * 2048 + ch) * 272) + a_off;
    }
    device const float2 *y[2];
    for (short e = 0; e < 2; ++e) {
        const int r_tok = min(int(fn + e), int(rows) - 1);
        y[e] = (device const float2 *)(lo + size_t(r_tok) * lo_stride + b_off);
    }

    float acc0_0 = 0.f, acc0_1 = 0.f;
    float acc1_0 = 0.f, acc1_1 = 0.f;
    float acc2_0 = 0.f, acc2_1 = 0.f;
    float acc3_0 = 0.f, acc3_1 = 0.f;

    #pragma clang loop unroll(full)
    for (short ib = 0; ib < 8; ++ib) {
        const int off = ib * 17;
        device const ushort *qs0 = x[0] + off, *qs1 = x[1] + off, *qs2 = x[2] + off, *qs3 = x[3] + off;
        const ushort4 q0 = ushort4(qs0[0], qs0[1], qs0[2], qs0[3]) ^ ushort4(0x8080u);
        const ushort4 q1 = ushort4(qs1[0], qs1[1], qs1[2], qs1[3]) ^ ushort4(0x8080u);
        const ushort4 q2 = ushort4(qs2[0], qs2[1], qs2[2], qs2[3]) ^ ushort4(0x8080u);
        const ushort4 q3 = ushort4(qs3[0], qs3[1], qs3[2], qs3[3]) ^ ushort4(0x8080u);
        const float d0 = float(as_type<half>(*(qs0 - a_off)));
        const float d1 = float(as_type<half>(*(qs1 - a_off)));
        const float d2 = float(as_type<half>(*(qs2 - a_off)));
        const float d3 = float(as_type<half>(*(qs3 - a_off)));

        const float2 b0_0 = y[0][ib * 16], b1_0 = y[0][ib * 16 + 2];
        const float2 b0_1 = y[1][ib * 16], b1_1 = y[1][ib * 16 + 2];

        simdgroup_float8x8 mp0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 mp1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 mp2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 mp3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = (s >= 2) ? b1_0 : b0_0;
            const float2 v1 = (s >= 2) ? b1_1 : b0_1;
            mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
            mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;

            #define SM_HC_MMA_STEP(Q, MP) { \
                const ushort2 w = (s < 2) ? (Q).xy : (Q).zw; \
                const ushort2 qq = (s & 1) ? (w >> 8) : w; \
                const half2 h = as_type<half2>((qq & ushort2(0x00FFu)) | ushort2(0x6400u)) - (1024.0h + 128.0h); \
                simdgroup_half8x8 ma; \
                ma.thread_elements()[0] = h.x; \
                ma.thread_elements()[1] = h.y; \
                simdgroup_multiply_accumulate(MP, ma, mb, MP); \
            }
            SM_HC_MMA_STEP(q0, mp0)
            SM_HC_MMA_STEP(q1, mp1)
            SM_HC_MMA_STEP(q2, mp2)
            SM_HC_MMA_STEP(q3, mp3)
            #undef SM_HC_MMA_STEP
        }
        acc0_0 = fma(d0, mp0.thread_elements()[0], acc0_0); acc0_1 = fma(d0, mp0.thread_elements()[1], acc0_1);
        acc1_0 = fma(d1, mp1.thread_elements()[0], acc1_0); acc1_1 = fma(d1, mp1.thread_elements()[1], acc1_1);
        acc2_0 = fma(d2, mp2.thread_elements()[0], acc2_0); acc2_1 = fma(d2, mp2.thread_elements()[1], acc2_1);
        acc3_0 = fma(d3, mp3.thread_elements()[0], acc3_0); acc3_1 = fma(d3, mp3.thread_elements()[1], acc3_1);
    }

    if (uint(fn) < rows) {
        device const float *xb = normalized + (size_t(fn) * 4) * 2048 + ch;
        float res = xb[0 * 2048] / (1.0f + exp(-acc0_0))
                  + xb[1 * 2048] / (1.0f + exp(-acc1_0))
                  + xb[2 * 2048] / (1.0f + exp(-acc2_0))
                  + xb[3 * 2048] / (1.0f + exp(-acc3_0));
        out[size_t(fn) * 2048 + ch] = 0.25f * res;
    }
    if (uint(fn + 1) < rows) {
        device const float *xb = normalized + (size_t(fn + 1) * 4) * 2048 + ch;
        float res = xb[0 * 2048] / (1.0f + exp(-acc0_1))
                  + xb[1 * 2048] / (1.0f + exp(-acc1_1))
                  + xb[2 * 2048] / (1.0f + exp(-acc2_1))
                  + xb[3 * 2048] / (1.0f + exp(-acc3_1));
        out[size_t(fn + 1) * 2048 + ch] = 0.25f * res;
    }
}

kernel void sm_expert_hc_combine(device float *out, device const float *residual, device const float *down,
                                 device const float *weights, device const float *s_down,
                                 device const float *s_gate, device const float *inject,
                                 device const float *gamma, constant uint *a,
                                 uint2 g [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint rows = a[0], w_stride = a[1], sg_stride = a[2], inj_stride = a[3], has_norm = a[4];
    float eps = as_type<float>(a[5]);
    uint stream = g.x, r = g.y;
    float sg_val = 1.0f / (1.0f + exp(-s_gate[size_t(r) * sg_stride]));
    float hc_w   = 2.0f / (1.0f + exp(-inject[size_t(r) * inj_stride + stream]));
    device const float *ew = weights + size_t(r) * w_stride;
    float ew0 = ew[0], ew1 = ew[1], ew2 = ew[2], ew3 = ew[3];
    float ew4 = ew[4], ew5 = ew[5], ew6 = ew[6], ew7 = ew[7];

    size_t base = (size_t(r) * 4 + stream) * 2048;
    device const float *res = residual + base;
    device const float *sd  = s_down + size_t(r) * 2048;
    device const float *dn  = down + size_t(r) * (8 * 2048);
    device float *comb_out  = out + base;

    float v[8];
    float sum_sq = 0.0f;
    for (ushort c = 0; c < 8; ++c) {
        uint ch = tid + uint(c) * 256;
        float rsum = dn[0 * 2048 + ch] * ew0 + dn[1 * 2048 + ch] * ew1
                   + dn[2 * 2048 + ch] * ew2 + dn[3 * 2048 + ch] * ew3
                   + dn[4 * 2048 + ch] * ew4 + dn[5 * 2048 + ch] * ew5
                   + dn[6 * 2048 + ch] * ew6 + dn[7 * 2048 + ch] * ew7;
        float ffn_v = fma(sd[ch], sg_val, rsum);
        float val = fma(ffn_v, hc_w, res[ch]);
        comb_out[ch] = val;
        v[c] = val;
        sum_sq = fma(val, val, sum_sq);
    }
    if (!has_norm) return;

    sum_sq = simd_sum(sum_sq);
    threadgroup float sh_sum[8];
    if (lane == 0) sh_sum[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = simd_sum(lane < 8 ? sh_sum[lane] : 0.f);
        if (lane == 0) sh_sum[0] = rsqrt(s * (1.0f / 2048.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sh_sum[0];
    size_t total = size_t(2048) * 4 * rows;
    device const float *gm = gamma + size_t(stream) * 2048;
    device float *norm_out = out + total + base;
    for (ushort c = 0; c < 8; ++c) {
        uint ch = tid + uint(c) * 256;
        norm_out[ch] = (v[c] * inv_rms) * gm[ch];
    }
}
