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
        threadgroup int tg_slots[64];
        if (sg < (a.rows > 4 ? 8 : 4) && lane < 8) {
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
            if (sg < (a.rows > 4 ? 2 : 1)) {
                const uint group = sg * 32;
                int slot = tg_slots[group + lane];
                bool valid = (slot >= 0);
                bool is_first = valid;
                uchar4 mask = uchar4(0xff);
                if (valid) {
                    for (ushort j = 0; j < 32; ++j) {
                        if (tg_slots[group + j] == slot) {
                            if (j < lane) is_first = false;
                            mask[j >> 3] = uchar(j & 7);
                        }
                    }
                }
                ushort u = simd_prefix_exclusive_sum(ushort(is_first ? 1 : 0));
                ushort total_hit = simd_sum(ushort(is_first ? 1 : 0));
                device int2 *hit_jobs = (device int2 *)(routed_out + a.rows * 8) + group;
                if (lane >= total_hit && group + lane < a.rows * 8)
                    hit_jobs[lane] = int2(-1, -1);
                if (is_first)
                    hit_jobs[u] = int2(a.rows > 4 ? 2 * slot + int(sg) : slot, as_type<int>(mask));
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
        if (a.skip_x != 1)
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
    uint width, top, rows, live, sstride, gstride, has_res, has_gate, has_cold;
};
kernel void sm_expert_end(device float *out, device const int *slots, device const float *down,
                          device const float *shared_down, device const float *shared_gate,
                          device const float *work, device const float *down_cold,
                          constant ExpertEndArgs &a,
                          uint2 g [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint r = g.y, i = g.x * 256 + tid;
    if (i >= a.width || r >= a.rows) return;
    size_t tokens = size_t(a.rows) * a.width, jobs = size_t(a.rows) * a.top;
    float sum = 0.f;
    if (r < a.live) {
        size_t j = size_t(r) * a.top;
        device const float *w = work + tokens + jobs + j;
        if (a.has_res) {
            for (uint k = 0; k < a.top; ++k)
                if (slots[j + k] >= 0)
                    sum = fma(down[(j + k) * a.width + i], w[k], sum);
        }
        if (a.has_cold) {
            device const int *cslots = slots + jobs;
            for (uint k = 0; k < a.top; ++k)
                if (cslots[j + k] >= 0)
                    sum = fma(down_cold[(j + k) * a.width + i], w[k], sum);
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
    uint channels=a.x,rows=a.y,slots=a.w;
    if (ch >= channels) return;
    size_t i=size_t(*back)*3*channels+3*ch;
    float3 v=float3(bank[i],bank[i+1],bank[i+2]); float4 w=filter[ch];
    for (uint r=0;r<rows;++r) {
        float x=qkv[size_t(r)*a.z+ch], y=dot(float4(v,x),w);
        out[size_t(r)*channels+ch]=y/(1+exp(-y));
        v=float3(v.y,v.z,x);
        uint s_idx = rows - 1 - r;
        if (s_idx < slots) {
            size_t slot=(size_t(s_idx)*channels+ch)*3;
            bank[slot]=v.x; bank[slot+1]=v.y; bank[slot+2]=v.z;
        }
    }
}
kernel void sm_conv4_prefill(device float *out, device const float *qkv, device const float4 *filter,
                             device const float *bank, device const int *back,
                             constant uint4 &a, uint2 p [[thread_position_in_grid]]) {
    uint ch = p.x, r = p.y, channels = a.x, rows = a.y, qstride = a.z;
    if (ch >= channels || r >= rows) return;
    size_t bbase = size_t(*back) * 3 * channels + 3 * ch;
    float x0 = (r >= 3) ? qkv[size_t(r - 3) * qstride + ch] : bank[bbase + r];
    float x1 = (r >= 2) ? qkv[size_t(r - 2) * qstride + ch] : bank[bbase + r + 1];
    float x2 = (r >= 1) ? qkv[size_t(r - 1) * qstride + ch] : bank[bbase + r + 2];
    float x3 = qkv[size_t(r) * qstride + ch];
    float y = dot(float4(x0, x1, x2, x3), filter[ch]);
    out[size_t(r) * channels + ch] = y / (1.0f + exp(-y));
}
kernel void sm_conv4_save(device float *bank, device const float *qkv, constant uint4 &a,
                          uint ch [[thread_position_in_grid]]) {
    uint channels = a.x, rows = a.y, qstride = a.z;
    if (ch >= channels || rows < 3) return;
    size_t slot = size_t(ch) * 3;
    bank[slot + 0] = qkv[size_t(rows - 3) * qstride + ch];
    bank[slot + 1] = qkv[size_t(rows - 2) * qstride + ch];
    bank[slot + 2] = qkv[size_t(rows - 1) * qstride + ch];
}

// Keep each head's convolution in registers through Q/K normalization.
// Values use the same convolution and SiLU but do not normalize.
kernel void sm_conv4_norm_prefill(device float *out,device const float *qkv,
                                 device const float4 *filter,device const float *bank,
                                 device const int *back,constant uint *a,
                                 uint2 group [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    uint ch=group.x*128+lane*4,row=group.y,channels=a[0],stride=a[2];
    float4 y;
#pragma unroll
    for(uint j=0;j<4;++j){
        ulong base=ulong(*back)*3*channels+3*(ch+j);
        float x0=row>=3?qkv[ulong(row-3)*stride+ch+j]:bank[base+row];
        float x1=row>=2?qkv[ulong(row-2)*stride+ch+j]:bank[base+row+1];
        float x2=row>=1?qkv[ulong(row-1)*stride+ch+j]:bank[base+row+2];
        float x3=qkv[ulong(row)*stride+ch+j];
        float v=dot(float4(x0,x1,x2,x3),filter[ch+j]);
        y[j]=v/(1.f+exp(-v));
    }
    if(ch<a[4]){
        float sum=simd_sum(dot(y,y));
        float inv=1.f/sqrt(sum/128.f+as_type<float>(a[5])/128.f);
        y=(y*inv)*0.08838834764831845f;
    }
    *(device float4*)(out+ulong(row)*channels+ch)=y;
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
        float delta=u[128+row];
        if(as_type<uint>(u[258])==0x54415045u){
            float memory=0;for(uint j=0;j<4;++j)memory+=state[j]*key[j];
            delta=u[257]*(delta-u[256]*simd_sum(memory));
        }
        state = fma(key, float4(delta), state * u[256]);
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
                if (lane == 0) { u[256] = decay;u[258]=0; }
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
    if (ch >= channels || h > 24) return;
    size_t state_stride = size_t(h) * channels;
    int snap = *snapshot;
    float hist[24];
    for (uint k = 0; k < h; ++k)
        hist[k] = state[size_t(snap) * state_stride + size_t(ch) * h + k];
    float4 w = float4(filter[ch]);
    for (uint r = 0; r < rows; ++r) {
        uint i0 = r, i1 = ngram + r, i2 = 2 * ngram + r, i3 = 3 * ngram + r;
        float t0 = i0 < h ? hist[i0] : normed[size_t(i0 - h) * channels + ch];
        float t1 = i1 < h ? hist[i1] : normed[size_t(i1 - h) * channels + ch];
        float t2 = i2 < h ? hist[i2] : normed[size_t(i2 - h) * channels + ch];
        float t3 = i3 < h ? hist[i3] : normed[size_t(i3 - h) * channels + ch];
        float y = t0 * w.x + t1 * w.y + t2 * w.z + t3 * w.w;
        size_t idx = size_t(r) * channels + ch;
        out[idx] = x[idx] + gated[idx] + y / (1.f + exp(-y));
    }
    for (uint j = 0; j < slots; ++j) {
        for (uint k = 0; k < h; ++k) {
            uint idx = rows - j + k;
            state[size_t(j) * state_stride + size_t(ch) * h + k] =
                idx < h ? hist[idx] : normed[size_t(idx - h) * channels + ch];
        }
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
kernel void sm_gate_norm_half(device half *out,device const float *input,device const float *gate,device const float *scale,
                              constant uint *a,uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    uint start=(g.y*a[1]+g.x)*a[0],gate_start=g.y*a[2]+g.x*a[0];
    for(uint i=lane;i<a[0];i+=32){float v=input[start+i];sum+=v*v;}
    float inv=rsqrt(simd_sum(sum)/a[0]+as_type<float>(a[3]));
    for(uint i=lane;i<a[0];i+=32){
        float z=gate[gate_start+i];
        float v=input[start+i]*inv*scale[i]*((a[4]?1.f:z)/(1+exp(-z)));
        out[start+i]=half(clamp(v,-65504.f,65504.f));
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

kernel void sm_qsa_selected_mask(device half *mask, device const int *selected, constant uint3 &a,
                                 uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    for(uint c=tid;c<a.y;c+=128)mask[ulong(row)*a.y+c]=-INFINITY;
    threadgroup_barrier(mem_flags::mem_device);
    for(uint c=tid;c<a.z;c+=128){int id=selected[ulong(row)*a.z+c];
        if(id>=0&&uint(id)<a.y)mask[ulong(row)*a.y+id]=half(0);}
}

kernel void sm_hc_activate(device float *out, device const float *both, constant uint *a,
                           uint2 p [[thread_position_in_grid]]) {
    uint rank = a[0], hc = a[1], rows = a[2], stride = a[3], has_inj = a[4];
    uint total_cols = rank + (has_inj ? hc : 0);
    if (p.x >= total_cols || p.y >= rows) return;
    float v = both[size_t(p.y) * stride + p.x] * (1.0f / float(hc));
    if (p.x < rank) {
        const float value=v / (1.0f + exp(-v));
        out[size_t(p.y) * rank + p.x] = value;
        if(a[5]){
            device bfloat *packed=(device bfloat *)(out+a[5]);
            packed[size_t(p.y)*rank+p.x]=bfloat(value);
            for(uint pad=p.y+rows;pad<16;pad+=rows)packed[size_t(pad)*rank+p.x]=bfloat(0);
        }
    } else
        out[size_t(rank) * rows + size_t(p.y) * hc + (p.x - rank)] = v;
}

kernel void sm_hc_combine_norm(device float *out, device const float *residual, device const float *branch,
                               device const float *inject, device const float *gamma, constant uint *a,
                               uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint hidden = a[0], hc = a[1], rows = a[2], inj_stride = a[3], br_stride = a[4];
    float eps = as_type<float>(a[5]);
    uint r = g.y;
    size_t total = size_t(hidden) * hc * rows;

    if (rows > 8 && hidden == 2048 && hc == 4) {
        device const packed_float4 *br4 = (device const packed_float4 *)(branch + size_t(r) * br_stride);
        float4 ba = float4(br4[tid]);
        float4 bb = float4(br4[tid + 256]);
        device const float *inj_r = inject + size_t(r) * inj_stride;
        float4 w4 = float4(2.0f / (1.0f + exp(-inj_r[0])),
                           2.0f / (1.0f + exp(-inj_r[1])),
                           2.0f / (1.0f + exp(-inj_r[2])),
                           2.0f / (1.0f + exp(-inj_r[3])));

        device const float4 *res4 = (device const float4 *)(residual + size_t(r) * 4 * 2048);
        device float4 *comb4 = (device float4 *)(out + size_t(r) * 4 * 2048);
        float4 va[4], vb[4];
        float4 sq = 0.0f;
        for (ushort s = 0; s < 4; ++s) {
            uint off = uint(s) * 512;
            va[s] = fma(ba, w4[s], res4[off + tid]);
            vb[s] = fma(bb, w4[s], res4[off + tid + 256]);
            comb4[off + tid] = va[s];
            comb4[off + tid + 256] = vb[s];
            sq[s] = dot(va[s], va[s]) + dot(vb[s], vb[s]);
        }

        sq = simd_sum(sq);
        threadgroup float4 sh_sum4[8];
        if (lane == 0) sh_sum4[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float4 tot = simd_sum(lane < 8 ? sh_sum4[lane] : float4(0.0f));
            if (lane == 0) sh_sum4[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 inv_rms = sh_sum4[0];
        if (a[7] == 2 && tid < 4)
            (out + total + total / 2)[size_t(r) * 4 + tid] = inv_rms[tid];
        device const float4 *gm4 = (device const float4 *)gamma;
        device float4 *norm4 = (device float4 *)(out + total + size_t(r) * 4 * 2048);
        for (ushort s = 0; s < 4; ++s) {
            uint off = uint(s) * 512;
            float4 na = (va[s] * inv_rms[s]) * gm4[off + tid];
            float4 nb = (vb[s] * inv_rms[s]) * gm4[off + tid + 256];
            if (a[7] != 2) {
                norm4[off + tid] = na;
                norm4[off + tid + 256] = nb;
            }
            if (a[7] == 2) {
                device half4 *hp = (device half4 *)(out + total) + size_t(r) * 2048;
                hp[off + tid] = half4(clamp(na, float4(-65504), float4(65504)));
                hp[off + tid + 256] = half4(clamp(nb, float4(-65504), float4(65504)));
            }
        }
        return;
    }

    uint stream = g.x;
    float w = 2.0f / (1.0f + exp(-inject[size_t(r) * inj_stride + stream]));
    size_t base = (size_t(r) * hc + stream) * hidden;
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
    if (a[7] == 2) {
        if (tid == 0) (out + total + total / 2)[size_t(r) * hc + stream] = inv_rms;
        device half *hp = (device half *)(out + total) + base;
        for (uint i = tid; i < hidden; i += 256)
            hp[i] = half(clamp((comb_out[i] * inv_rms) * gm[i], -65504.0f, 65504.0f));
        return;
    }
    norm_out[tid +    0] = (v0 * inv_rms) * gm[tid +    0];
    norm_out[tid +  256] = (v1 * inv_rms) * gm[tid +  256];
    norm_out[tid +  512] = (v2 * inv_rms) * gm[tid +  512];
    norm_out[tid +  768] = (v3 * inv_rms) * gm[tid +  768];
    norm_out[tid + 1024] = (v4 * inv_rms) * gm[tid + 1024];
    norm_out[tid + 1280] = (v5 * inv_rms) * gm[tid + 1280];
    norm_out[tid + 1536] = (v6 * inv_rms) * gm[tid + 1536];
    norm_out[tid + 1792] = (v7 * inv_rms) * gm[tid + 1792];
    if(a[8]){
        device bfloat *packed=(device bfloat *)(out+a[8]);
        for(uint i=tid;i<hidden;i+=256){
            packed[base+i]=bfloat(norm_out[i]);
            for(uint pad=r+rows;pad<16;pad+=rows)packed[(ulong(pad)*hc+stream)*hidden+i]=bfloat(0);
        }
    }
}

kernel void sm_route_top8(device int *out, device const float *logits, constant uint4 &a,
                          uint tgpig [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint rows = a.x, stride = a.y, dedup = a.z;
    uint r = dedup ? sg : (tgpig * a.w + sg);
    threadgroup int tg_ids[32];
    if (r < rows) {
        device const float *row = logits + size_t(r) * stride;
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
            out[r * 8 + lane] = int(my_id);
            ((device float *)(out + 8 * rows))[r * 8 + lane] = my_w * norm;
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
    uint r = g.y;
    float sg_val = 1.0f / (1.0f + exp(-s_gate[size_t(r) * sg_stride]));
    device const float *ew = weights + size_t(r) * w_stride;
    float ew0 = ew[0], ew1 = ew[1], ew2 = ew[2], ew3 = ew[3];
    float ew4 = ew[4], ew5 = ew[5], ew6 = ew[6], ew7 = ew[7];

    if (rows > 8) {
        device const float4 *dn4 = (device const float4 *)(down + size_t(r) * (8 * 2048));
        device const float4 *sd4 = (device const float4 *)(s_down + size_t(r) * 2048);
        float4 ra = dn4[0 * 512 + tid] * ew0 + dn4[1 * 512 + tid] * ew1
                  + dn4[2 * 512 + tid] * ew2 + dn4[3 * 512 + tid] * ew3
                  + dn4[4 * 512 + tid] * ew4 + dn4[5 * 512 + tid] * ew5
                  + dn4[6 * 512 + tid] * ew6 + dn4[7 * 512 + tid] * ew7;
        float4 rb = dn4[0 * 512 + tid + 256] * ew0 + dn4[1 * 512 + tid + 256] * ew1
                  + dn4[2 * 512 + tid + 256] * ew2 + dn4[3 * 512 + tid + 256] * ew3
                  + dn4[4 * 512 + tid + 256] * ew4 + dn4[5 * 512 + tid + 256] * ew5
                  + dn4[6 * 512 + tid + 256] * ew6 + dn4[7 * 512 + tid + 256] * ew7;
        float4 ffn_a = fma(sd4[tid], sg_val, ra);
        float4 ffn_b = fma(sd4[tid + 256], sg_val, rb);

        device const float *inj_r = inject + size_t(r) * inj_stride;
        float4 w4 = float4(2.0f / (1.0f + exp(-inj_r[0])),
                           2.0f / (1.0f + exp(-inj_r[1])),
                           2.0f / (1.0f + exp(-inj_r[2])),
                           2.0f / (1.0f + exp(-inj_r[3])));

        device const float4 *res4 = (device const float4 *)(residual + size_t(r) * 4 * 2048);
        device float4 *comb4 = (device float4 *)(out + size_t(r) * 4 * 2048);
        float4 va[4], vb[4];
        float4 sq = 0.0f;
        for (ushort s = 0; s < 4; ++s) {
            uint off = uint(s) * 512;
            va[s] = fma(ffn_a, w4[s], res4[off + tid]);
            vb[s] = fma(ffn_b, w4[s], res4[off + tid + 256]);
            comb4[off + tid] = va[s];
            comb4[off + tid + 256] = vb[s];
            sq[s] = dot(va[s], va[s]) + dot(vb[s], vb[s]);
        }
        if (!has_norm) return;

        sq = simd_sum(sq);
        threadgroup float4 sh_sum4[8];
        if (lane == 0) sh_sum4[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float4 tot = simd_sum(lane < 8 ? sh_sum4[lane] : float4(0.0f));
            if (lane == 0) sh_sum4[0] = rsqrt(tot * (1.0f / 2048.0f) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 inv_rms = sh_sum4[0];
        size_t total4 = size_t(512) * 4 * rows;
        device const float4 *gm4 = (device const float4 *)gamma;
        device float4 *norm4 = (device float4 *)out + total4 + size_t(r) * 4 * 512;
        for (ushort s = 0; s < 4; ++s) {
            uint off = uint(s) * 512;
            norm4[off + tid] = (va[s] * inv_rms[s]) * gm4[off + tid];
            norm4[off + tid + 256] = (vb[s] * inv_rms[s]) * gm4[off + tid + 256];
        }
        return;
    }

    uint stream = g.x;
    float hc_w   = 2.0f / (1.0f + exp(-inject[size_t(r) * inj_stride + stream]));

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
        const float value=(v[c] * inv_rms) * gm[ch];
        norm_out[ch] = value;
        if(a[6]){
            device bfloat *packed=(device bfloat *)(out+a[6]);
            packed[base+ch]=bfloat(value);
            for(uint pad=r+rows;pad<16;pad+=rows)packed[(ulong(pad)*4+stream)*2048+ch]=bfloat(0);
        }
    }
}

kernel void sm_qsa_write_ring(device int *out, device const float *k_raw, device half *raw_ring,
                              device const int *positions, constant uint4 &a,
                              uint r [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint d = a.x, n_tokens = a.y, ring_cap = a.z, k_stride = a.w;
    if (r == 0 && tid == 0) *out = 1;
    if (r >= n_tokens) return;
    int slot = positions[r] % int(ring_cap);
    if (slot < 0) slot += int(ring_cap);
    device const float *src = k_raw + size_t(r) * k_stride;
    device half *dst = raw_ring + size_t(slot) * d;
    for (uint j = tid; j < d; j += 128)
        dst[j] = half(src[j]);
}

kernel void sm_qsa_pool_keys(device int *out, device const half *raw_ring, device half *pooled,
                             device const float *k_norm, device const int *positions,
                             constant uint *a, uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint d = a[0], n_tokens = a[1], ring_cap = a[2], max_groups = a[3];
    uint ratio = a[4], rot_dims = a[5];
    float eps = as_type<float>(a[6]), theta_scale = as_type<float>(a[7]);
    if (tg == 0 && tid == 0) *out = 1;
    if (d != 128 || tid >= 128) return;

    int p0 = positions[0];
    int b_start = p0 / int(ratio);
    int b_end = (p0 + int(n_tokens)) / int(ratio);
    int b = b_start + int(tg);
    if (b < 0 || b >= b_end || b >= int(max_groups)) return;

    float sum = 0.0f;
    for (uint m = 0; m < ratio; ++m) {
        int rslot = (int(ratio) * b + int(m)) % int(ring_cap);
        if (rslot < 0) rslot += int(ring_cap);
        sum += float(raw_ring[size_t(rslot) * 128 + tid]);
    }
    float val = sum / float(ratio);
    float sq = simd_sum(val * val);
    threadgroup float sh_sq[4];
    if (lane == 0) sh_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = simd_sum(lane < 4 ? sh_sq[lane] : 0.0f);
        if (lane == 0) sh_sq[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    val = val * sh_sq[0] * k_norm[tid];
    threadgroup float sh_buf[128];
    sh_buf[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rot_dims >> 1;
    float out_v = val;
    if (tid < half_rot) {
        float th = float(int(ratio) * b) * pow(theta_scale, float(tid));
        float cs = cos(th), sn = sin(th);
        out_v = val * cs - sh_buf[tid + half_rot] * sn;
    } else if (tid < rot_dims) {
        uint j = tid - half_rot;
        float th = float(int(ratio) * b) * pow(theta_scale, float(j));
        float cs = cos(th), sn = sin(th);
        out_v = sh_buf[j] * sn + val * cs;
    }
    pooled[size_t(b) * 128 + tid] = half(out_v);
}

kernel void sm_qsa_select_cells(device int *out, device const float *scores, device const int *positions,
                                constant uint *a, uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint n_sel = a[0], stride = a[2], pool = a[3], top = a[4];
    int visible = positions[row] + 1;
    int complete = visible > 0 ? visible / int(pool) : 0;
    device int *dst = out + size_t(row) * n_sel;

    if (complete <= int(top)) {
        for (uint c = tid; c < n_sel; c += 256)
            dst[c] = (int(c) < visible) ? int(c) : -1;
        return;
    }

    for (uint c = tid; c < n_sel; c += 256)
        dst[c] = -1;

    threadgroup atomic_uint hist[8][256];
    threadgroup uint warp_off[8];
    threadgroup uint warp_tie[8];
    threadgroup uint s_pos_total;
    threadgroup uint s_cutoff_bits;
    threadgroup uint s_tie_quota;
    threadgroup int s_rank;
    device const float *probs = scores + size_t(row) * stride;

    uint local_pos = 0;
    for (int id = int(tid); id < complete; id += 256)
        local_pos += uint(probs[id] > 0.0f);
    uint w_pos = simd_sum(local_pos);
    if (lane == 0)
        warp_off[sg] = w_pos;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint tot = simd_sum(lane < 8 ? warp_off[lane] : 0u);
        if (lane == 0)
            s_pos_total = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos_total = s_pos_total;
    uint cutoff_bits = 0u;
    uint tie_quota = 0u;

    if (pos_total <= top) {
        cutoff_bits = 0u;
        tie_quota = top - pos_total;
    } else {
        if (tid == 0)
            s_rank = int(top) - 1;
        uint prefix_val = 0u, prefix_mask = 0u;
        for (int b = 3; b >= 0; --b) {
            uint shift = uint(b * 8);
            for (ushort w = 0; w < 8; ++w)
                atomic_store_explicit(&hist[w][tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int id = int(tid); id < complete; id += 256) {
                float sc = probs[id];
                if (!(sc > 0.0f))
                    continue;
                uint k = as_type<uint>(sc);
                if ((k & prefix_mask) == prefix_val)
                    atomic_fetch_add_explicit(&hist[sg][(k >> shift) & 0xffu], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                int rem = s_rank;
                for (int grp = 7; grp >= 0; --grp) {
                    uint bin = uint(grp * 32) + (31u - lane);
                    uint c = atomic_load_explicit(&hist[0][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[1][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[2][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[3][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[4][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[5][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[6][bin], memory_order_relaxed) +
                             atomic_load_explicit(&hist[7][bin], memory_order_relaxed);
                    uint pref = simd_prefix_exclusive_sum(c);
                    uint blk_tot = simd_sum(c);
                    if (rem < int(blk_tot)) {
                        if (int(pref) <= rem && rem < int(pref + c)) {
                            s_cutoff_bits = prefix_val | (bin << shift);
                            int next_rem = rem - int(pref);
                            s_rank = next_rem;
                            if (b == 0)
                                s_tie_quota = uint(next_rem + 1);
                        }
                        break;
                    }
                    rem -= int(blk_tot);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_val = s_cutoff_bits;
            prefix_mask |= (0xffu << shift);
        }
        cutoff_bits = s_cutoff_bits;
        tie_quota = s_tie_quota;
    }

    threadgroup uint running_groups, running_ties;
    if (tid == 0) {
        running_groups = 0;
        running_ties = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0; base < uint(complete); base += 256) {
        uint g = base + tid;
        bool valid = int(g) < complete;
        float sc = valid ? probs[g] : 0.0f;
        uint g_bits = (valid && sc > 0.0f) ? as_type<uint>(sc) : 0u;
        bool strict = valid && (g_bits > cutoff_bits);
        bool keep = strict;

        if (running_ties < tie_quota) {
            bool is_tie = valid && (g_bits == cutoff_bits);
            uint w_tie_pref = simd_prefix_exclusive_sum(uint(is_tie));
            uint w_tie_sum = simd_sum(uint(is_tie));
            if (lane == 0)
                warp_tie[sg] = w_tie_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                uint tv = lane < 8 ? warp_tie[lane] : 0u;
                uint tp = simd_prefix_exclusive_sum(tv);
                uint ttot = simd_sum(tv);
                uint base_t = running_ties;
                if (lane < 8)
                    warp_tie[lane] = base_t + tp;
                if (lane == 0)
                    running_ties = base_t + ttot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (is_tie && (warp_tie[sg] + w_tie_pref < tie_quota))
                keep = true;
        }

        uint w_prefix = simd_prefix_exclusive_sum(uint(keep));
        uint w_sum = simd_sum(uint(keep));
        if (lane == 0)
            warp_off[sg] = w_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base_g = running_groups;
        if (sg == 0) {
            uint v = lane < 8 ? warp_off[lane] : 0u;
            uint p = simd_prefix_exclusive_sum(v);
            uint tot = simd_sum(v);
            if (lane < 8)
                warp_off[lane] = base_g + p;
            if (lane == 0)
                running_groups = base_g + tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (keep) {
            uint out_g = warp_off[sg] + w_prefix;
            if ((out_g + 1) * pool <= n_sel) {
                for (uint m = 0; m < pool; ++m)
                    dst[out_g * pool + m] = int(g * pool + m);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < pool) {
        int tail_idx = complete * int(pool) + int(tid);
        uint out_pos = running_groups * pool + tid;
        if (tail_idx < visible && out_pos < n_sel)
            dst[out_pos] = tail_idx;
    }
}

kernel void sm_qsa_sparse_attn(device float *out, device const float *q,
                               device const half *k_cache, device const half *v_cache,
                               device const int *sel_ids, constant uint *a,
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint g = tg.x, row = tg.y;
    uint n_rows = a[0], n_sel = a[1], q_s1 = a[2], q_s2 = a[3];
    uint k_s1 = a[4], k_s2 = a[5], v_s1 = a[6], v_s2 = a[7];
    float scale = as_type<float>(a[8]);
    uint kv_heads = a[9], gqa = a[10];
    if (g >= kv_heads || row >= n_rows) return;

    threadgroup float so_skv[16 * 256];
    threadgroup half *skv = (threadgroup half *)so_skv;
    threadgroup half sq[16 * 256];
    threadgroup float ss[16 * 32];
    threadgroup half sp[16 * 32];
    threadgroup float s_diag[2][64];
    threadgroup int s_ids[32];
    threadgroup float s_m[16];
    threadgroup float s_l[16];

    for (uint idx4 = tid; idx4 < 16 * 64; idx4 += 128) {
        uint h = idx4 >> 6;
        uint c4 = idx4 & 63u;
        float4 q4 = 0.0f;
        if (h < gqa) {
            device const float *qh = q + size_t(row) * q_s2 + size_t(g * gqa + h) * q_s1;
            q4 = ((device const float4 *)qh)[c4] * scale;
        }
        ((threadgroup half4 *)sq)[idx4] = half4(q4);
    }
    if (tid < 64) {
        s_diag[0][tid] = 0.0f;
        s_diag[1][tid] = 0.0f;
    }
    for (uint idx = tid; idx < 16 * 32; idx += 128)
        sp[idx] = half(0);
    if (tid < 16) {
        s_m[tid] = -FLT_MAX * 0.5f;
        s_l[tid] = 0.0f;
    }

    simdgroup_float8x8 mO[2][8];
    for (ushort hr = 0; hr < 2; ++hr)
        for (ushort dt = 0; dt < 8; ++dt)
            mO[hr][dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c0 = 0; c0 < n_sel; c0 += 32) {
        if (tid < 32) {
            uint idx = c0 + tid;
            s_ids[tid] = idx < n_sel ? sel_ids[size_t(row) * n_sel + idx] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_ids[0] < 0)
            break;

        for (uint idx4 = tid; idx4 < 32 * 64; idx4 += 128) {
            uint r_kv = idx4 >> 6;
            uint c4 = idx4 & 63u;
            int kv_pos = s_ids[r_kv];
            half4 kv4 = half4(0.0h);
            if (kv_pos >= 0) {
                device const half *kp = k_cache + size_t(kv_pos) * k_s2 + size_t(g) * k_s1;
                kv4 = ((device const half4 *)kp)[c4];
            }
            ((threadgroup half4 *)skv)[idx4] = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 mS0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 mS1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            threadgroup const half *kp_base = skv + (sg * 8) * 256;
            for (ushort kt = 0; kt < 32; ++kt) {
                simdgroup_half8x8 mQ0, mQ1, mK;
                simdgroup_load(mQ0, sq + 0 * 256 + kt * 8, 256);
                simdgroup_load(mQ1, sq + 8 * 256 + kt * 8, 256);
                simdgroup_load(mK, kp_base + kt * 8, 256, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(mS0, mQ0, mK, mS0);
                simdgroup_multiply_accumulate(mS1, mQ1, mK, mS1);
            }
            simdgroup_store(mS0, ss + 0 * 32 + sg * 8, 32);
            simdgroup_store(mS1, ss + 8 * 32 + sg * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid = s_ids[lane] >= 0;
        for (uint h = sg; h < gqa; h += 4) {
            float sc = valid ? ss[h * 32 + lane] : -INFINITY;
            float m_prev = s_m[h];
            float m_cur = simd_max(sc);
            float m_new = max(m_prev, m_cur);
            float alpha = exp(m_prev - m_new);
            float p = valid ? exp(sc - m_new) : 0.0f;
            float p_sum = simd_sum(p);
            sp[h * 32 + lane] = half(p);
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + p_sum;
                s_diag[h >> 3][(h & 7u) * 9u] = alpha;
            }
        }
        for (uint idx4 = tid; idx4 < 32 * 64; idx4 += 128) {
            uint r_kv = idx4 >> 6;
            uint c4 = idx4 & 63u;
            int kv_pos = s_ids[r_kv];
            half4 vv4 = half4(0.0h);
            if (kv_pos >= 0) {
                device const half *vp = v_cache + size_t(kv_pos) * v_s2 + size_t(g) * v_s1;
                vv4 = ((device const half4 *)vp)[c4];
            }
            ((threadgroup half4 *)skv)[idx4] = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c0 > 0) {
            simdgroup_float8x8 mD0, mD1;
            simdgroup_load(mD0, s_diag[0], 8);
            simdgroup_load(mD1, s_diag[1], 8);
            for (ushort dt = 0; dt < 8; ++dt) {
                simdgroup_multiply(mO[0][dt], mD0, mO[0][dt]);
                simdgroup_multiply(mO[1][dt], mD1, mO[1][dt]);
            }
        }

        for (ushort ct = 0; ct < 4; ++ct) {
            simdgroup_half8x8 mP0, mP1;
            simdgroup_load(mP0, sp + 0 * 32 + ct * 8, 32);
            simdgroup_load(mP1, sp + 8 * 32 + ct * 8, 32);
            threadgroup const half *vp = skv + (ct * 8) * 256 + sg * 64;
            for (ushort dt = 0; dt < 8; ++dt) {
                simdgroup_half8x8 mV;
                simdgroup_load(mV, vp + dt * 8, 256);
                simdgroup_multiply_accumulate(mO[0][dt], mP0, mV, mO[0][dt]);
                simdgroup_multiply_accumulate(mO[1][dt], mP1, mV, mO[1][dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < gqa) {
        float l = s_l[tid];
        s_diag[tid >> 3][(tid & 7u) * 9u] = l > 0.0f ? (1.0f / l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        simdgroup_float8x8 mD0, mD1;
        simdgroup_load(mD0, s_diag[0], 8);
        simdgroup_load(mD1, s_diag[1], 8);
        for (ushort dt = 0; dt < 8; ++dt) {
            simdgroup_multiply(mO[0][dt], mD0, mO[0][dt]);
            simdgroup_multiply(mO[1][dt], mD1, mO[1][dt]);
            simdgroup_store(mO[0][dt], so_skv + 0 * 256 + sg * 64 + dt * 8, 256);
            simdgroup_store(mO[1][dt], so_skv + 8 * 256 + sg * 64 + dt * 8, 256);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float4 *dst4 = (device float4 *)(out + (size_t(row) * (kv_heads * gqa) + g * gqa) * 256);
    for (uint idx4 = tid; idx4 < gqa * 64; idx4 += 128)
        dst4[idx4] = ((threadgroup const float4 *)so_skv)[idx4];
}

kernel void sm_qsa_update_index(device int *out, device const float *k_raw, device half *raw_ring,
                                device half *pooled, device const float *k_norm,
                                device const int *positions, constant uint *a,
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint d = a[0], n_tokens = a[1], ring_cap = a[2], max_groups = a[3];
    uint ratio = a[4], rot_dims = a[5], k_stride = a[8];
    float eps = as_type<float>(a[6]), theta_scale = as_type<float>(a[7]);
    if (tid == 0) *out = 1;
    if (d != 128 || tid >= 128 || n_tokens == 0) return;

    for (uint r = 0; r < n_tokens; ++r) {
        int slot = positions[r] % int(ring_cap);
        if (slot < 0) slot += int(ring_cap);
        raw_ring[size_t(slot) * 128 + tid] = half(k_raw[size_t(r) * k_stride + tid]);
    }
    threadgroup_barrier(mem_flags::mem_device);

    int p0 = positions[0];
    int b_start = p0 / int(ratio);
    int b_end = (p0 + int(n_tokens)) / int(ratio);
    if (b_start < 0) b_start = 0;

    threadgroup float sh_sq[4];
    threadgroup float sh_buf[128];
    uint half_rot = rot_dims >> 1;

    for (int b = b_start; b < b_end && b < int(max_groups); ++b) {
        float sum = 0.0f;
        for (uint m = 0; m < ratio; ++m) {
            int rslot = (int(ratio) * b + int(m)) % int(ring_cap);
            if (rslot < 0) rslot += int(ring_cap);
            sum += float(raw_ring[size_t(rslot) * 128 + tid]);
        }
        float val = sum / float(ratio);
        float sq = simd_sum(val * val);
        if (lane == 0) sh_sq[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float tot = simd_sum(lane < 4 ? sh_sq[lane] : 0.0f);
            if (lane == 0) sh_sq[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        val = val * sh_sq[0] * k_norm[tid];
        sh_buf[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v = val;
        if (tid < half_rot) {
            float th = float(int(ratio) * b) * pow(theta_scale, float(tid));
            float cs = cos(th), sn = sin(th);
            out_v = val * cs - sh_buf[tid + half_rot] * sn;
        } else if (tid < rot_dims) {
            uint j = tid - half_rot;
            float th = float(int(ratio) * b) * pow(theta_scale, float(j));
            float cs = cos(th), sn = sin(th);
            out_v = sh_buf[j] * sn + val * cs;
        }
        pooled[size_t(b) * 128 + tid] = half(out_v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sm_qsa_relu_sum(device float *out, device const float *raw_scores, constant uint4 &a,
                            uint2 p [[thread_position_in_grid]]) {
    uint groups = a.x, heads = a.y, rows = a.z, stride = a.w;
    uint col = p.x * 4;
    uint row = p.y;
    if (col >= groups || row >= rows) return;
    device const float *base = raw_scores + size_t(row * heads) * stride + col;
    if (col + 4 <= groups && ((groups | stride) & 3u) == 0u) {
        float4 acc = 0.0f;
        for (uint h = 0; h < heads; ++h)
            acc += max(((device const float4 *)(base + size_t(h) * stride))[0], float4(0.0f));
        ((device float4 *)(out + size_t(row) * groups + col))[0] = acc;
    } else {
        for (uint c = 0; c < 4 && col + c < groups; ++c) {
            float acc = 0.0f;
            for (uint h = 0; h < heads; ++h)
                acc += max(base[size_t(h) * stride + c], 0.0f);
            out[size_t(row) * groups + col + c] = acc;
        }
    }
}

template<uint H>
kernel void sm_qsa_sparse_attn_splitk_t(device float *out, device const float *q,
                                      device const half *k_cache, device const half *v_cache,
                                      device const int *sel_ids, constant uint *a,
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint g = tg.x, row = tg.y, split = tg.z;
    uint n_rows = a[0], n_sel = a[1], q_s1 = a[2], q_s2 = a[3];
    uint k_s1 = a[4], k_s2 = a[5], v_s1 = a[6], v_s2 = a[7];
    float scale = as_type<float>(a[8]);
    uint kv_heads = a[9], gqa = a[10], num_splits = a[11];
    uint n_heads = kv_heads * gqa;
    if (g >= kv_heads || row >= n_rows || split >= num_splits) return;

    uint total_tiles = (n_sel + 31u) >> 5;
    uint tiles_per_split = (total_tiles + num_splits - 1u) / num_splits;
    uint c_begin = split * tiles_per_split * 32u;
    uint c_end = min(n_sel, c_begin + tiles_per_split * 32u);

    if (c_begin >= c_end || sel_ids[size_t(row) * n_sel + c_begin] < 0) {
        for (uint h = 0; h < gqa; ++h) {
            device float *p_head = out + ((size_t(row) * num_splits + split) * n_heads + (g * gqa + h)) * 258;
            for (uint c = tid; c < 256; c += 128) p_head[c] = 0.0f;
            if (tid == 0) {
                p_head[256] = -INFINITY;
                p_head[257] = 0.0f;
            }
        }
        return;
    }

    threadgroup float so_skv[16 * 256];
    threadgroup half *skv = (threadgroup half *)so_skv;
    threadgroup half sq[H * 256];
    threadgroup float ss[H * 32];
    threadgroup half sp[H * 32];
    threadgroup float s_diag[2][64];
    threadgroup int s_ids[32];
    threadgroup float s_m[H];
    threadgroup float s_l[H];

    for (uint idx4 = tid; idx4 < H * 64; idx4 += 128) {
        uint h = idx4 >> 6;
        uint c4 = idx4 & 63u;
        float4 q4 = 0.0f;
        if (h < gqa) {
            device const float *qh = q + size_t(row) * q_s2 + size_t(g * gqa + h) * q_s1;
            q4 = ((device const float4 *)qh)[c4] * scale;
        }
        ((threadgroup half4 *)sq)[idx4] = half4(q4);
    }
    if (tid < 64) {
        s_diag[0][tid] = 0.0f;
        s_diag[1][tid] = 0.0f;
    }
    for (uint idx = tid; idx < H * 32; idx += 128)
        sp[idx] = half(0);
    if (tid < H) {
        s_m[tid] = -FLT_MAX * 0.5f;
        s_l[tid] = 0.0f;
    }

    simdgroup_float8x8 mO[H / 8][8];
    for (ushort hr = 0; hr < H / 8; ++hr)
        for (ushort dt = 0; dt < 8; ++dt)
            mO[hr][dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c0 = c_begin; c0 < c_end; c0 += 32) {
        if (tid < 32) {
            uint idx = c0 + tid;
            s_ids[tid] = idx < c_end ? sel_ids[size_t(row) * n_sel + idx] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_ids[0] < 0)
            break;

        for (uint idx4 = tid; idx4 < 32 * 64; idx4 += 128) {
            uint r_kv = idx4 >> 6;
            uint c4 = idx4 & 63u;
            int kv_pos = s_ids[r_kv];
            half4 kv4 = half4(0.0h);
            if (kv_pos >= 0) {
                device const half *kp = k_cache + size_t(kv_pos) * k_s2 + size_t(g) * k_s1;
                kv4 = ((device const half4 *)kp)[c4];
            }
            ((threadgroup half4 *)skv)[idx4] = kv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 mS0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 mS1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            threadgroup const half *kp_base = skv + (sg * 8) * 256;
            for (ushort kt = 0; kt < 32; ++kt) {
                simdgroup_half8x8 mQ0, mQ1, mK;
                simdgroup_load(mQ0, sq + 0 * 256 + kt * 8, 256);
                if constexpr (H > 8) simdgroup_load(mQ1, sq + 8 * 256 + kt * 8, 256);
                simdgroup_load(mK, kp_base + kt * 8, 256, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(mS0, mQ0, mK, mS0);
                if constexpr (H > 8) simdgroup_multiply_accumulate(mS1, mQ1, mK, mS1);
            }
            simdgroup_store(mS0, ss + 0 * 32 + sg * 8, 32);
            if constexpr (H > 8) simdgroup_store(mS1, ss + 8 * 32 + sg * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid = s_ids[lane] >= 0;
        for (uint h = sg; h < gqa; h += 4) {
            float sc = valid ? ss[h * 32 + lane] : -INFINITY;
            float m_prev = s_m[h];
            float m_cur = simd_max(sc);
            float m_new = max(m_prev, m_cur);
            float alpha = exp(m_prev - m_new);
            float p = valid ? exp(sc - m_new) : 0.0f;
            float p_sum = simd_sum(p);
            sp[h * 32 + lane] = half(p);
            if (lane == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + p_sum;
                s_diag[h >> 3][(h & 7u) * 9u] = alpha;
            }
        }
        for (uint idx4 = tid; idx4 < 32 * 64; idx4 += 128) {
            uint r_kv = idx4 >> 6;
            uint c4 = idx4 & 63u;
            int kv_pos = s_ids[r_kv];
            half4 vv4 = half4(0.0h);
            if (kv_pos >= 0) {
                device const half *vp = v_cache + size_t(kv_pos) * v_s2 + size_t(g) * v_s1;
                vv4 = ((device const half4 *)vp)[c4];
            }
            ((threadgroup half4 *)skv)[idx4] = vv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c0 > c_begin) {
            simdgroup_float8x8 mD0, mD1;
            simdgroup_load(mD0, s_diag[0], 8);
            if constexpr (H > 8) simdgroup_load(mD1, s_diag[1], 8);
            for (ushort dt = 0; dt < 8; ++dt) {
                simdgroup_multiply(mO[0][dt], mD0, mO[0][dt]);
                if constexpr (H > 8) simdgroup_multiply(mO[1][dt], mD1, mO[1][dt]);
            }
        }

        for (ushort ct = 0; ct < 4; ++ct) {
            simdgroup_half8x8 mP0, mP1;
            simdgroup_load(mP0, sp + 0 * 32 + ct * 8, 32);
            if constexpr (H > 8) simdgroup_load(mP1, sp + 8 * 32 + ct * 8, 32);
            threadgroup const half *vp = skv + (ct * 8) * 256 + sg * 64;
            for (ushort dt = 0; dt < 8; ++dt) {
                simdgroup_half8x8 mV;
                simdgroup_load(mV, vp + dt * 8, 256);
                simdgroup_multiply_accumulate(mO[0][dt], mP0, mV, mO[0][dt]);
                if constexpr (H > 8) simdgroup_multiply_accumulate(mO[1][dt], mP1, mV, mO[1][dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (ushort dt = 0; dt < 8; ++dt) {
        simdgroup_store(mO[0][dt], so_skv + 0 * 256 + sg * 64 + dt * 8, 256);
        if constexpr (H > 8) simdgroup_store(mO[1][dt], so_skv + 8 * 256 + sg * 64 + dt * 8, 256);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 0; h < gqa; ++h) {
        device float *p_head = out + ((size_t(row) * num_splits + split) * n_heads + (g * gqa + h)) * 258;
        device float2 *dst2 = (device float2 *)p_head;
        threadgroup const float2 *src2 = (threadgroup const float2 *)(so_skv + h * 256);
        dst2[tid] = src2[tid];
        if (tid == 0) {
            p_head[256] = s_l[h] > 0.0f ? s_m[h] : -INFINITY;
            p_head[257] = s_l[h];
        }
    }
}

// Qwen4 has eight query heads per KV head. The 16-head fallback computes
// another all-zero half of every QK and PV tile; omit that half exactly.
template [[host_name("sm_qsa_sparse_attn_splitk")]] kernel decltype(sm_qsa_sparse_attn_splitk_t<16>) sm_qsa_sparse_attn_splitk_t<16>;
template [[host_name("sm_qsa_sparse_attn_splitk8")]] kernel decltype(sm_qsa_sparse_attn_splitk_t<8>) sm_qsa_sparse_attn_splitk_t<8>;

kernel void sm_qsa_sparse_attn_reduce(device float *out, device const float *partial, constant uint4 &a,
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint head = tg.x, row = tg.y;
    uint n_heads = a.x, n_rows = a.y, num_splits = a.z;
    if (head >= n_heads || row >= n_rows || tid >= 128) return;

    threadgroup float sh_w[32];
    threadgroup float sh_inv_l;

    if (sg == 0) {
        float m_s = -INFINITY, l_s = 0.0f;
        if (lane < num_splits) {
            device const float *p_head = partial + ((size_t(row) * num_splits + lane) * n_heads + head) * 258;
            l_s = p_head[257];
            m_s = l_s > 0.0f ? p_head[256] : -INFINITY;
        }
        float m_max = simd_max(m_s);
        float w_s = (lane < num_splits && l_s > 0.0f && m_max > -FLT_MAX) ? exp(m_s - m_max) : 0.0f;
        float l_tot = simd_sum(l_s * w_s);
        sh_w[lane] = w_s;
        if (lane == 0) sh_inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 acc = 0.0f;
    for (uint s = 0; s < num_splits; ++s) {
        float w = sh_w[s];
        if (w > 0.0f) {
            device const float *p_head = partial + ((size_t(row) * num_splits + s) * n_heads + head) * 258;
            acc = fma(((device const float2 *)p_head)[tid], float2(w), acc);
        }
    }
    device float2 *dst2 = (device float2 *)(out + (size_t(row) * n_heads + head) * 256);
    dst2[tid] = acc * sh_inv_l;
}

kernel void sm_qsa_sparse_attn_reduce_packed(device float *out, device const float *partial, constant uint4 &a,
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint head = tg.x, row = tg.y;
    uint n_heads = a.x, n_rows = a.y, num_splits = a.z;
    if (head >= n_heads || row >= n_rows || tid >= 128) return;

    threadgroup float sh_w[32];
    threadgroup float sh_inv_l;

    if (sg == 0) {
        float m_s = -INFINITY, l_s = 0.0f;
        if (lane < num_splits) {
            device const float *p_head = partial + size_t(n_rows)*num_splits*n_heads*256 + ((size_t(head/8)*num_splits+lane)*(n_rows*8)+row*8+head%8)*2;
            l_s = p_head[1];
            m_s = l_s > 0.0f ? p_head[0] : -INFINITY;
        }
        float m_max = simd_max(m_s);
        float w_s = (lane < num_splits && l_s > 0.0f && m_max > -FLT_MAX) ? exp(m_s - m_max) : 0.0f;
        float l_tot = simd_sum(l_s * w_s);
        sh_w[lane] = w_s;
        if (lane == 0) sh_inv_l = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 acc = 0.0f;
    for (uint s = 0; s < num_splits; ++s) {
        float w = sh_w[s];
        if (w > 0.0f) {
            device const float *p_head = partial + ((size_t(head/8)*num_splits+s)*(n_rows*8)+row*8+head%8)*256;
            acc = fma(((device const float2 *)p_head)[tid], float2(w), acc);
        }
    }
    device float2 *dst2 = (device float2 *)(out + (size_t(row) * n_heads + head) * 256);
    dst2[tid] = acc * sh_inv_l;
}

// Pure-register FP32 state GDN prefill scan (4 x hv threadgroups, 8.25 KB threadgroup memory, 1 barrier/token).
// Each lane (0..31) owns one v-row (rg * 32 + lane); each simdgroup (0..3) owns 8 float4 k-columns (sg * 8 .. sg * 8 + 7).

// SIMD-local FP32 GDN scan: four lanes share a state row, eight rows per
// SIMD group. Reductions never cross SIMD groups, so synchronization is only
// needed when staging the next 16 tokens, not in the recurrent token loop.
// The row partition follows the approach used in Splash's prefill GDN scan;
// retain Slave's FP32 inputs, head mapping, rollback state and output scaling.
#ifndef SM_GDN_TB
#define SM_GDN_TB 16
#endif
kernel void sm_gdn_chunk128(device float *out, device const float4 *q, device const float4 *k,
                            device const float *v, device const float *alpha, device const float *beta,
                            device const float *bias, device const float *rate, device float4 *bank,
                            device const int *control, constant uint *a,
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint TB = SM_GDN_TB;
    uint rg = group.x;
    uint head = group.y;
    uint hk = a[0], hv = a[1], total_tokens = a[2];
    if (rg >= 4 || head >= hv) return;
    uint h = head % hk;
    uint local_row = sg * 8 + lane / 4;
    uint row = rg * 32 + local_row;
    uint vec_base = (lane % 4) * 8;
    uint tid = sg * 32 + lane;
    uint slot_stride = hv * 128 * 32;
    device float *updates = (device float *)(bank + slot_stride);

    threadgroup float4 qs[TB][32];
    threadgroup float4 ks[TB][32];
    threadgroup float  vs[TB][32];
    threadgroup float4 gk[TB];

    float b_val = bias[head], r_val = rate[head];
    float4 st[8];
#pragma clang loop unroll(full)
    for (ushort w = 0; w < 8; ++w) {
        uint vec_lane = vec_base + w;
        uint state_row = (head * 128 + row) * 32 + vec_lane;
        st[w] = a[9] ? bank[state_row] : a[8] ? sm_committed(bank[state_row], updates, control, a[8], hv, head, row, vec_lane)
                     : bank[uint(*control) * slot_stride + state_row];
    }

    for (uint t0 = 0; t0 < total_tokens; t0 += TB) {
        uint nb = min(TB, total_tokens - t0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tt = sg; tt < nb; tt += 4) {
            uint t = t0 + tt;
            float4 qv = q[size_t(t) * a[3] + h * 32 + lane];
            float4 kv = k[size_t(t) * a[4] + h * 32 + lane];
            qs[tt][lane] = qv;
            ks[tt][lane] = kv;
            float kq = simd_sum(dot(kv, qv));
            if (lane == 0) {
                float logit = alpha[size_t(t) * a[5] + head] + b_val;
                float sp = logit > 20.0f ? logit : log(1.0f + exp(logit));
                float decay = exp(sp * r_val);
                float bt = 1.0f / (1.0f + exp(-beta[size_t(t) * a[6] + head]));
                gk[tt] = float4(decay, bt, kq, 0.0f);
            }
        }
        for (uint i = tid; i < nb * 32; i += 128)
            vs[i / 32][i % 32] = v[size_t(t0 + i / 32) * a[7] + head * 128 + rg * 32 + i % 32];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tt = 0; tt < nb; ++tt) {
            uint t = t0 + tt;
            float ka = 0.0f, qa = 0.0f;
#pragma clang loop unroll(full)
            for (ushort w = 0; w < 8; ++w) {
                float4 k4 = ks[tt][vec_base + w];
                float4 q4 = qs[tt][vec_base + w];
                float4 s4 = st[w];
                ka = fma(s4.x, k4.x, ka); ka = fma(s4.y, k4.y, ka);
                ka = fma(s4.z, k4.z, ka); ka = fma(s4.w, k4.w, ka);
                qa = fma(s4.x, q4.x, qa); qa = fma(s4.y, q4.y, qa);
                qa = fma(s4.z, q4.z, qa); qa = fma(s4.w, q4.w, qa);
            }
            float2 s_tot(ka, qa);
#pragma clang loop unroll(full)
            for (ushort shift = 1; shift < 4; shift <<= 1)
                s_tot += simd_shuffle_xor(s_tot, shift);
            float4 g_b = gk[tt];
            float decay = g_b.x;
            float delta = (vs[tt][local_row] - decay * s_tot.x) * g_b.y;
            if (lane % 4 == 0) {
                out[(size_t(t) * hv + head) * 128 + row] = fma(decay, s_tot.y, delta * g_b.z) * rsqrt(128.0f);
            }
#pragma clang loop unroll(full)
            for (ushort w = 0; w < 8; ++w) {
                st[w] = fma(float4(decay), st[w], ks[tt][vec_base + w] * delta);
            }
        }
    }

#pragma clang loop unroll(full)
    for (ushort w = 0; w < 8; ++w) {
        bank[(head * 128 + row) * 32 + vec_base + w] = st[w];
    }
}

// Tree recurrence shares the committed anchor and records only rank-one updates.
// The parent path selects updates; siblings never advance one another.
kernel void sm_gdn_tree128(device float *out, device const float4 *q, device const float4 *k,
                      device const float *v, device const float *alpha, device const float *beta,
                      device const float *bias, device const float *rate, device float4 *bank,
                      device const int *control, constant uint *a,
                      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]], device const uint2 *tree [[buffer(11)]]) {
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
    float4 anchor = state;
    float deltas[8], decays[8];
    for (uint t = 0; t < a[2]; ++t) {
        if (t) {
            state = anchor;
            uint path = tree[t].x & ~1u & ~(1u << t);
            while (path) {
                uint prev = ctz(path); path &= path - 1;
                state = fma(k[prev * a[4] + h * 32 + lane], float4(deltas[prev]), state * decays[prev]);
            }
        }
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
        deltas[t] = delta; decays[t] = decay;
        if (t == 0) anchor = state;
        if (!a[8]) {
            bank[(a[2] - 1 - t) * slot_stride + state_row] = state;
        } else if (t == 0) {
            bank[state_row] = state;
        } else {
            device float *u = updates + (write_base + t * a[1]) * 260;
            if (row == 0) {
                ((device float4 *)u)[lane] = key;
                if (lane == 0) { u[256] = decay;u[258]=0; }
            }
            if (lane == 0) u[128 + row] = delta;
        }
    }
}

// Index on a node's own path; -1 is the final committed input, -2 its predecessor.
inline int sm_tree_back(device const uint2 *tree, int row, uint distance) {
    while (distance && row >= 0) {
        uint parent = tree[row].y & 0xffffu;
        row = parent == 0xffffu ? -1 : int(parent);
        --distance;
    }
    return row < 0 ? row - int(distance) : row;
}
kernel void sm_conv4_tree(device float *out, device const float *qkv, device const float4 *filter,
    device float *bank, device const int *back, constant uint4 &a,
    device const uint2 *tree [[buffer(6)]], uint ch [[thread_position_in_grid]]) {
    if (ch >= a.x) return;
    ulong base = ulong(*back) * 3 * a.x + 3 * ch;
    float hist[3] = {bank[base], bank[base+1], bank[base+2]};
    for (uint r = 0; r < a.y; ++r) {
        float4 values;
        for (uint j = 0; j < 4; ++j) {
            int i = sm_tree_back(tree, r, 3-j);
            values[j] = i < 0 ? hist[3+i] : qkv[ulong(i)*a.z+ch];
        }
        float y = dot(values, filter[ch]);
        out[ulong(r)*a.x+ch] = y / (1+exp(-y));
        ulong slot = (ulong(a.y-1-r)*a.x+ch)*3;
        bank[slot] = values.y; bank[slot+1] = values.z; bank[slot+2] = values.w;
    }
}
kernel void sm_ple_tree(device float *out, device const float *normed, device float *state,
    device const int *snapshot, device const packed_half4 *filter,
    device const float *gated, device const float *x, constant uint *a,
    device const uint2 *tree [[buffer(8)]], uint ch [[thread_position_in_grid]]) {
    uint channels=a[0], rows=a[1], ngram=a[2], h=3*ngram;
    if(ch>=channels || h>24) return;
    ulong stride=ulong(h)*channels;
    float hist[24];
    for(uint j=0;j<h;++j) hist[j]=state[ulong(*snapshot)*stride+ulong(ch)*h+j];
    float4 w=float4(filter[ch]);
    for(uint r=0;r<rows;++r) {
        float4 values;
        for(uint j=0;j<4;++j) {
            int i=sm_tree_back(tree,r,(3-j)*ngram);
            values[j]=i<0 ? hist[int(h)+i] : normed[ulong(i)*channels+ch];
        }
        float y=dot(values,w); ulong at=ulong(r)*channels+ch;
        out[at]=x[at]+gated[at]+y/(1+exp(-y));
        for(uint j=0;j<h;++j) {
            int i=sm_tree_back(tree,r,h-1-j);
            state[ulong(rows-1-r)*stride+ulong(ch)*h+j]=i<0 ? hist[int(h)+i] : normed[ulong(i)*channels+ch];
        }
    }
}

// Splash gdn_decode_transform's backward-query identity, adapted to Slave's
// FP32 compact rank-one records. Transform each path once per value head;
// the 128 state rows then share it instead of rebuilding every ancestor state.
// Retained as an alternative implementation; production tree dispatch uses TAPE.
kernel void sm_gdn_tree_transform128(device float *out, device const float4 *q, device const float4 *k,
                      device const float *v, device const float *alpha, device const float *beta,
                      device const float *bias, device const float *rate, device float4 *bank,
                      device const int *control, constant uint *a,
                      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], device const uint2 *tree [[buffer(11)]]) {
    const uint head=group.y,h=head%a[0],rows=a[2],slot_stride=a[1]*128*32;
    device float *updates=(device float*)(bank+slot_stride);
    const uint write_base=uint(1-control[1])*a[8]*a[1]+head;
    threadgroup float4 keys[8][32],queries[8][32],memkeys[8][32];
    threadgroup float values[8][128],decay[8],betas[8],cq[8][8],ck[8][8];
    if(sg<rows){
        keys[sg][lane]=k[sg*a[4]+h*32+lane];
        const float4 vv=((device const float4*)(v+sg*a[7]+head*128))[lane];
        ((threadgroup float4*)values[sg])[lane]=vv;
        if(lane==0){
            const float logit=alpha[sg*a[5]+head]+bias[head];
            decay[sg]=exp(select(log(1+exp(logit)),logit,logit>20)*rate[head]);
            betas[sg]=1/(1+exp(-beta[sg*a[6]+head]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg<rows){
        float4 z=q[sg*a[3]+h*32+lane],zk=keys[sg][lane];
        float qcoef=0,kcoef=0;
        uint path=tree[sg].x&((2u<<sg)-1u);
        while(path){
            const uint p=31-clz(path);path&=~(1u<<p);
            const float4 key=keys[p][lane];
            float product=0;for(uint i=0;i<4;++i)product+=key[i]*z[i];
            const float c=betas[p]*simd_sum(product);
            z=decay[p]*(z-c*key);if(lane==p)qcoef=c;
            if(p!=sg){
                float pk=0;for(uint i=0;i<4;++i)pk+=key[i]*zk[i];
                const float ckey=betas[p]*simd_sum(pk);
                zk=decay[p]*(zk-ckey*key);if(lane==p)kcoef=ckey;
            }
        }
        queries[sg][lane]=z;memkeys[sg][lane]=zk;
        if(lane<8){cq[sg][lane]=qcoef;ck[sg][lane]=kcoef;}
        if(sg){
            device float*u=updates+(write_base+sg*a[1])*260;
            ((device float4*)u)[lane]=keys[sg][lane];if(lane==0){u[256]=decay[sg];u[258]=0;}
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint batch=0;batch<16;batch+=2){
        const uint r0=batch*8+sg,r1=(batch+1)*8+sg;
        const uint ix0=(head*128+r0)*32+lane,ix1=(head*128+r1)*32+lane;
        float4 states[2]={sm_committed(bank[ix0],updates,control,a[8],a[1],head,r0,lane),
                          sm_committed(bank[ix1],updates,control,a[8],a[1],head,r1,lane)};
        for(uint t=0;t<rows;++t){
            const float4 query=queries[t][lane],memkey=memkeys[t][lane];
#pragma unroll
            for(uint r=0;r<2;++r){
                const uint row=(batch+r)*8+sg;
                float ans=lane<rows?cq[t][lane]*values[lane][row]:0;
                float pred=lane<rows?ck[t][lane]*values[lane][row]:0;
                for(uint i=0;i<4;++i){ans+=states[r][i]*query[i];pred+=states[r][i]*memkey[i];}
                ans=simd_sum(ans);pred=simd_sum(pred);
                const float delta=betas[t]*(values[t][row]-decay[t]*pred);
                if(lane==0){
                    out[(t*a[1]+head)*128+row]=ans*rsqrt(128.f);
                    if(t)updates[(write_base+t*a[1])*260+128+row]=delta;
                }
                if(t==0)bank[(head*128+row)*32+lane]=fma(keys[0][lane],float4(delta),states[r]*decay[0]);
            }
        }
    }
}

// Splash-style deferred accepted-path folding, retaining FP32 operands and
// state. Record stride stays260; word258 distinguishes raw tapes from delta
// records, so restoration and ordinary one-token fallback can consume both.
template<bool Gated, bool Pipelined=false, bool Convolution=false>
kernel void sm_gdn_tree_tape(device float *out, device const float4 *q, device const float4 *k,
                      device const float *v, device const float *alpha, device const float *beta,
                      device const float *bias, device const float *rate, device float4 *bank,
                      device const int *control, constant uint *a,
                      uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], device const uint2 *tree [[buffer(11)]],
                      device const float *gate [[buffer(12)]],device const float *scale [[buffer(13)]],
                      device float *conv_bank [[buffer(14)]],device const float4 *conv_filter [[buffer(15)]]) {
    const uint head=group.y,h=head%a[0],rows=a[2],slot_stride=a[1]*128*32;
    device float *updates=(device float*)(bank+slot_stride);
    const uint write_base=uint(1-control[1])*a[8]*a[1]+head;
    threadgroup float4 keys[8][32],queries[8][32];
    threadgroup float values[8][128],decay[8],betas[8],cq[8][8];
    threadgroup float recurrent[Gated?8:1][128];
    if(sg<rows){
        if constexpr(Convolution){
            const uint channels=128*(2*a[0]+a[1]);
            for(uint part=0;part<3;++part){
                const uint ch=(part<2?part*a[0]+h:2*a[0]+head)*128+lane*4;
                float4 taps[4],filters[4];
                for(uint c=0;c<4;++c)filters[c]=conv_filter[ch+c];
                for(uint j=0;j<4;++j){
                    const int ancestor=sm_tree_back(tree,sg,3-j);
                    if(ancestor>=0)taps[j]=*((device const float4*)((device const float*)q+ulong(ancestor)*a[7]+ch));
                    else for(uint c=0;c<4;++c)taps[j][c]=conv_bank[3*(ch+c)+3+ancestor];
                }
                float4 y;
                for(uint c=0;c<4;++c){float x=dot(float4(taps[0][c],taps[1][c],taps[2][c],taps[3][c]),filters[c]);y[c]=x/(1+exp(-x));}
                if(part<2){const float total=simd_sum(dot(y,y));
                    y*=rsqrt(total/128.f+as_type<float>(a[11])/128.f)*(1.f/sqrt(128.f));}
                if(part==0)queries[sg][lane]=y;
                else if(part==1)keys[sg][lane]=y;
                else ((threadgroup float4*)values[sg])[lane]=y;
                // Root history remains immutable until accepted-path commit;
                // duplicate key heads never write the same speculative slot.
                if(part==2 || head<a[0])for(uint j=0;j<3;++j)for(uint c=0;c<4;++c)
                    conv_bank[(ulong(rows-sg)*channels+ch+c)*3+j]=taps[j+1][c];
            }
        }else{
            keys[sg][lane]=k[sg*a[4]+h*32+lane];
            const float4 vv=((device const float4*)(v+sg*a[7]+head*128))[lane];
            ((threadgroup float4*)values[sg])[lane]=vv;
        }
        if(lane==0){
            const float logit=alpha[sg*a[5]+head]+bias[head];
            decay[sg]=exp(select(log(1+exp(logit)),logit,logit>20)*rate[head]);
            betas[sg]=1/(1+exp(-beta[sg*a[6]+head]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg<rows){
        float4 z;
        if constexpr(Convolution)z=queries[sg][lane];
        else z=q[sg*a[3]+h*32+lane];
        float qcoef=0;
        uint path=tree[sg].x&((2u<<sg)-1u);
        while(path){
            const uint p=31-clz(path);path&=~(1u<<p);
            const float4 key=keys[p][lane];
            float product=0;for(uint i=0;i<4;++i)product+=key[i]*z[i];
            const float c=betas[p]*simd_sum(product);
            z=decay[p]*(z-c*key);if(lane==p)qcoef=c;
        }
        queries[sg][lane]=z;
        if(lane<8)cq[sg][lane]=qcoef;
        if(sg){
            device float*u=updates+(write_base+sg*a[1])*260;
            ((device float4*)u)[lane]=keys[sg][lane];
            ((device float4*)(u+128))[lane]=((threadgroup float4*)values[sg])[lane];
            if(lane==0){u[256]=decay[sg];u[257]=betas[sg];u[258]=as_type<float>(0x54415045u);}
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 carried[2];
    if constexpr(Pipelined){
        carried[0]=bank[(head*128+sg)*32+lane];
        carried[1]=bank[(head*128+8+sg)*32+lane];
    }
    for(uint batch=0;batch<16;batch+=2){
        const uint r0=batch*8+sg,r1=(batch+1)*8+sg;
        const uint ix0=(head*128+r0)*32+lane,ix1=(head*128+r1)*32+lane;
        float4 states[2],upcoming[2];
        if constexpr(Pipelined){
            states[0]=carried[0];states[1]=carried[1];
            const int keep=control[0]-control[2];
            const uint base=uint(control[1])*a[8]*a[1]+head;
            // Advance independent value rows together. Each row retains the
            // sm_committed FP32 arithmetic order, while sharing the key read.
            for(int t=1;t<keep;++t){
                device const float*u=updates+(base+t*a[1])*260;
                const float4 key=((device const float4*)u)[lane];
                const float d=u[256],b=u[257];
                float delta[2]={u[128+r0],u[128+r1]};
                if(as_type<uint>(u[258])==0x54415045u){
                    float memory[2]={0,0};
#pragma unroll
                    for(uint r=0;r<2;++r){
                        for(uint j=0;j<4;++j)memory[r]+=states[r][j]*key[j];
                        memory[r]=simd_sum(memory[r]);
                    }
#pragma unroll
                    for(uint r=0;r<2;++r)delta[r]=b*(delta[r]-d*memory[r]);
                }
#pragma unroll
                for(uint r=0;r<2;++r)states[r]=fma(key,float4(delta[r]),states[r]*d);
            }
            // These state rows are disjoint from the current pair's stores.
            // Load them before the current pair's query reductions.
            if(batch+2<16){
                upcoming[0]=bank[(head*128+(batch+2)*8+sg)*32+lane];
                upcoming[1]=bank[(head*128+(batch+3)*8+sg)*32+lane];
            }
        }else{
            states[0]=sm_committed(bank[ix0],updates,control,a[8],a[1],head,r0,lane);
            states[1]=sm_committed(bank[ix1],updates,control,a[8],a[1],head,r1,lane);
        }
        for(uint t=0;t<rows;++t){
            const float4 query=queries[t][lane];
#pragma unroll
            for(uint r=0;r<2;++r){
                const uint row=(batch+r)*8+sg;
                float ans=lane<rows?cq[t][lane]*values[lane][row]:0;
                for(uint i=0;i<4;++i)ans+=states[r][i]*query[i];
                ans=simd_sum(ans);
                if(lane==0){
                    if constexpr(Gated)recurrent[t][row]=ans*rsqrt(128.f);
                    else out[(t*a[1]+head)*128+row]=ans*rsqrt(128.f);
                }
                // The anchor is always retained. Other rows keep raw K/V,
                // decay and beta; sm_committed folds only the accepted path.
                if(t==0){
                    float pred=0;for(uint i=0;i<4;++i)pred+=states[r][i]*keys[0][lane][i];
                    const float delta=betas[0]*(values[0][row]-decay[0]*simd_sum(pred));
                    bank[(head*128+row)*32+lane]=fma(keys[0][lane],float4(delta),states[r]*decay[0]);
                }
            }
        }
        if constexpr(Pipelined){carried[0]=upcoming[0];carried[1]=upcoming[1];}
    }
    if constexpr(Gated){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg<rows){
            float sum=0;
            for(uint i=lane;i<128;i+=32){float v=recurrent[sg][i];sum+=v*v;}
            const float inv=rsqrt(simd_sum(sum)/128.f+as_type<float>(a[11]));
            for(uint i=lane;i<128;i+=32){
                const float z=gate[ulong(sg)*a[10]+head*128+i];
                out[(sg*a[1]+head)*128+i]=recurrent[sg][i]*inv*scale[i]*((a[12]?1.f:z)/(1+exp(-z)));
            }
        }
    }

}

template [[host_name("sm_gdn_tree_tape128")]] kernel decltype(sm_gdn_tree_tape<false>) sm_gdn_tree_tape<false>;
template [[host_name("sm_gdn_tree_tape_gate128")]] kernel decltype(sm_gdn_tree_tape<true>) sm_gdn_tree_tape<true>;

template [[host_name("sm_gdn_tree_tape_gate_pipeline128")]] kernel decltype(sm_gdn_tree_tape<true,true>) sm_gdn_tree_tape<true,true>;
template [[host_name("sm_gdn_tree_conv_gate128")]] kernel decltype(sm_gdn_tree_tape<true,true,true>) sm_gdn_tree_tape<true,true,true>;

// Read each tree convolution value once, then normalize each Q/K head in
// its SIMD group. The previous graph wrote convolution outputs and launched
// two RMS_NORM plus two SCALE operations at every recurrent layer.
kernel void sm_conv4_tree_norm(device float *out, device const float *qkv,
    device const float4 *filter, device float *bank, device const int *back,
    constant uint *a, device const uint2 *tree [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint ch=head*128+lane*4;
    float4 hist[3];
    for(uint j=0;j<3;++j)for(uint c=0;c<4;++c)
        hist[j][c]=bank[ulong(*back)*3*a[0]+3*(ch+c)+j];
    float4 filters[4];for(uint c=0;c<4;++c)filters[c]=filter[ch+c];
    for(uint r=0;r<a[1];++r){
        float4 values[4];
        for(uint j=0;j<4;++j){
            int i=sm_tree_back(tree,r,3-j);
            values[j]=i<0?hist[3+i]:*((device const float4*)(qkv+ulong(i)*a[2]+ch));
        }
        float4 y;
        for(uint c=0;c<4;++c){float v=dot(float4(values[0][c],values[1][c],values[2][c],values[3][c]),filters[c]);y[c]=v/(1+exp(-v));}
        if(ch<a[4]){
            float total=simd_sum(dot(y,y));
            float scale=rsqrt(total/128.f+as_type<float>(a[5])/128.f)*(1.f/sqrt(128.f));
            y*=scale;
        }
        *((device float4*)(out+ulong(r)*a[0]+ch))=y;
        for(uint j=0;j<3;++j)for(uint c=0;c<4;++c)
            bank[(ulong(a[1]-1-r+a[6])*a[0]+ch+c)*3+j]=values[j+1][c];
    }
}

// Direct per-token/head Q8 storage: source rows are this batch, destinations
// are physical cache positions. No FP16 KV is allocated or read.
kernel void sm_qsa_cache_q8(device int*out [[buffer(0)]],device const float*k [[buffer(1)]],
    device const float*v [[buffer(2)]],device const int*positions [[buffer(3)]],
    device char*qk [[buffer(4)]],device char*qv [[buffer(5)]],device float2*scales [[buffer(6)]],
    constant uint*a [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]){
    const uint head=group.y;const int pos=positions[group.x];
    if(pos<0||uint(pos)>=a[1])return;
    const ulong kb=ulong(group.x)*a[3]+head*a[2],vb=ulong(group.x)*a[5]+head*a[4],dst=(ulong(pos)*a[0]+head)*256;
    float4 k0=float4(*(device const float4*)(k+kb+lane*8)),k1=float4(*(device const float4*)(k+kb+lane*8+4));
    float4 v0=float4(*(device const float4*)(v+vb+lane*8)),v1=float4(*(device const float4*)(v+vb+lane*8+4));
    float4 km=max(abs(k0),abs(k1)),vm=max(abs(v0),abs(v1));
    float kmax=simd_max(max(max(km.x,km.y),max(km.z,km.w)));
    float vmax=simd_max(max(max(vm.x,vm.y),max(vm.z,vm.w)));
    float ks=precise::divide(kmax,127.f),vs=precise::divide(vmax,127.f);
    auto code=[](float4 x,float largest){return largest>0?char4(clamp(rint(precise::divide(x*127.f,float4(largest))),-127.f,127.f)):char4(0);};
    *(device char4*)(qk+dst+lane*8)=code(k0,kmax);
    *(device char4*)(qk+dst+lane*8+4)=code(k1,kmax);
    *(device char4*)(qv+dst+lane*8)=code(v0,vmax);
    *(device char4*)(qv+dst+lane*8+4)=code(v1,vmax);
    if(lane==0)scales[ulong(pos)*a[0]+head]=float2(ks,vs);
    if(group.x==0&&head==0&&lane==0)*out=0;
}

// Dense causal visibility uses physical cache rows for tree verification.
kernel void sm_qsa_dense_cells(device int *out [[buffer(0)]], device const int *positions [[buffer(1)]],
    device const uint2 *tree [[buffer(2)]], constant uint4 &a [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= a.x || p.y >= a.y) return;
    bool visible = p.x < a.w && int(p.x) <= positions[p.y];
    if (a.z) {
        const int start = positions[0], row = int(p.x) - start;
        visible = p.x < a.w && (row < 0 || (uint(row) < a.y && (tree[p.y].x & (1u << uint(row)))));
    }
    out[ulong(p.y) * a.x + p.x] = visible ? int(p.x) : -1;
}

// General Q8 reader for geometries beyond the grouped MPP workspace limit.
// One SIMD group per query/head, online softmax, no expanded KV buffer.
kernel void sm_qsa_attn_q8(device float *out [[buffer(0)]], device const float *q [[buffer(1)]],
    device const char *k [[buffer(2)]], device const char *v [[buffer(3)]],
    device const int *selected [[buffer(4)]], device const float2 *scales [[buffer(5)]],
    constant uint *a [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = g.x, row = g.y, kvhead = head / a[10];
    float query[8], acc[8];
    for (uint d=0;d<8;++d) { query[d]=q[ulong(row)*a[3]+head*a[2]+lane*8+d]; acc[d]=0; }
    float peak=-INFINITY, sum=0;
    for (uint i=0;i<a[1];++i) {
        const int token=selected[ulong(row)*a[1]+i];
        if (token<0 || uint(token)>=a[11]) continue;
        const float2 scale=scales[ulong(token)*a[9]+kvhead];
        const ulong kb=ulong(token)*a[5]+kvhead*a[4]+lane*8;
        const ulong vb=ulong(token)*a[7]+kvhead*a[6]+lane*8;
        float dot=0;
        for(uint d=0;d<8;++d) dot+=query[d]*float(k[kb+d]);
        const float score=simd_sum(dot)*scale.x*as_type<float>(a[8]);
        const float next=max(peak,score), factor=exp(peak-next), prob=exp(score-next);
        for(uint d=0;d<8;++d) acc[d]=acc[d]*factor+prob*float(v[vb+d])*scale.y;
        sum=sum*factor+prob; peak=next;
    }
    for(uint d=0;d<8;++d) out[(ulong(row)*a[9]*a[10]+head)*256+lane*8+d]=sum>0?acc[d]/sum:0;
}
