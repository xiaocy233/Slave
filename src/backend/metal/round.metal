#include <metal_stdlib>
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
                          uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    tiles += row*a.x;
    float peak = -INFINITY;
    uint index = 0xffffffff;
    for (uint i=lane; i<a.x; i+=32) {
        Tile t = tiles[i];
        if (t.peak > peak || (t.peak == peak && t.index < index)) { peak=t.peak; index=t.index; }
    }
    float m = simd_max(peak);
    index = simd_min(peak == m ? index : 0xffffffffu);
    float sum = 0;
    if (a.w) for (uint i=lane; i<a.x; i+=32) sum += tiles[i].sum*exp(tiles[i].peak-m);
    sum = simd_sum(sum);
    if (lane==0) {
        out[row]=index;
        if (a.w) out[a.y+row]=as_type<uint>(1.0f/sum);
    }
}

// Keep inputs in a shared work area until the listener completes. Missing GPU
// slots are negative. Neither the vector kernel nor the final sum reads them.
struct ExpertArgs { uint width, top, rows, live, xstride, istride, wstride, resident; };
kernel void sm_expert_begin(device int *slots, device const float *x, device const int *ids,
                            device const float *weights, device const int *map, device float *work,
                            constant ExpertArgs &a, uint2 p [[thread_position_in_grid]]) {
    uint r=p.y, i=p.x, tokens=a.rows*a.width, jobs=a.rows*a.top;
    if (i<a.width && r<a.live) work[r*a.width+i]=x[r*a.xstride+i];
    if (i<a.top) {
        uint j=r*a.top+i;
        int id=ids[r*a.istride+i];
        slots[j]=r<a.live ? map[id] : -1;
        ((device int *)(work+tokens))[j]=id;
        work[tokens+jobs+j]=weights[r*a.wstride+i];
    }
}
kernel void sm_expert_end(device float *out, device const int *slots, device const float *shared,
                          device const float *down, device const float *work, constant ExpertArgs &a,
                          uint2 p [[thread_position_in_grid]]) {
    uint r=p.y, i=p.x, j=r*a.top, tokens=a.rows*a.width, jobs=a.rows*a.top;
    float sum=0;
    if (r<a.live) {
        if (a.resident) for (uint k=0;k<a.top;++k) {
            if (slots[j+k]>=0) sum+=down[(j+k)*a.width+i]*work[tokens+jobs+j+k];
        }
        sum+=work[tokens+2*jobs+r*a.width+i];
    }
    out[r*a.width+i]=sum+shared[r*a.xstride+i];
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
kernel void sm_conv4(device float *out,device const float *qkv,device const float4 *filter,device const float *bank,device const int *back,
                     constant uint4 &a,uint ch [[thread_position_in_grid]]) {
    uint channels=a.x,rows=a.y;
    size_t i=size_t(*back)*3*channels+3*ch;
    float3 v=float3(bank[i],bank[i+1],bank[i+2]); float4 w=filter[ch];
    for (uint r=0;r<rows;++r) {
        float x=qkv[r*a.z+ch], y=dot(float4(v,x),w);
        out[r*channels+ch]=y/(1+exp(-y));
        v=float3(v.y,v.z,x);
        size_t slot=rows*channels+((rows-1-r)*channels+ch)*3;
        out[slot]=v.x; out[slot+1]=v.y; out[slot+2]=v.z;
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
