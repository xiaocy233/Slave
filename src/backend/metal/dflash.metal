// DFlash2: group-16 dynamic convolution and compact causal proposal attention.
kernel void sm_dflash_conv(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *dynamic [[buffer(2)]], device const float *base [[buffer(3)]],
    device const float *residual [[buffer(4)]], constant uint *a [[buffer(5)]], uint2 p [[thread_position_in_grid]]) {
    uint h=a[0], row=p.y, c=p.x, phase=a[2], groups=h/16, slot=phase*2;
    if(c>=h || row>=a[1]) return;
    float y=x[row*h+c]*(base[slot*h+c]+dynamic[row*4*groups+slot*groups+c/16]);
    if(row) y+=x[(row-1)*h+c]*(base[(slot+1)*h+c]+dynamic[row*4*groups+(slot+1)*groups+c/16]);
    out[row*h+c]=y+(phase ? residual[row*h+c] : 0.f);
}
kernel void sm_dflash_positions(device int *out [[buffer(0)]], device const int *pos [[buffer(1)]],
    constant uint *a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if(i<a[0]) out[i]=pos[i]%int(a[1]);
}
kernel void sm_dflash_gather_kv(device half *out [[buffer(0)]], device const half *past [[buffer(1)]],
    device const float *cur [[buffer(2)]], device const int *pos [[buffer(3)]],
    constant uint *a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    uint h=a[0], col=p.x, row=p.y, old=min(uint(pos[0]),a[4]-1), start=uint(pos[0])-old;
    if(col>=h || row>=a[1]) return;
    out[row*h+col]=row<old ? past[((start+row)%a[2])*h+col]
        : row<old+a[3] ? half(cur[(row-old)*h+col]) : half(0);
}
#ifdef SM_SSD_DRAFT
// The encoder checks alignment and a 2048-row ring. The old and
// tentative rows occupy the same positions as in sm_dflash_gather_kv.
kernel void sm_df_gather4(device half4 *out [[buffer(0)]], device const half4 *past [[buffer(1)]],
    device const float4 *cur [[buffer(2)]], device const int *pos [[buffer(3)]],
    constant uint *a [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    const uint width = a[0] / 4, old = min(uint(pos[0]), a[4] - 1), start = uint(pos[0]) - old;
    if (p.x >= width || p.y >= a[1]) return;
    const uint row = (start + p.y) & (a[2] - 1);
    half4 v = 0;
    if (p.y < old) v = past[row * width + p.x];
    else if (p.y - old < a[3]) v = half4(cur[(p.y - old) * width + p.x]);
    out[p.y * width + p.x] = v;
}
#endif
kernel void sm_dflash_mask(device half *out [[buffer(0)]], device const int *pos [[buffer(1)]],
    constant uint *a [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    if(p.x>=a[0] || p.y>=a[1]) return;
    const uint old=min(uint(pos[0]),a[2]-1);
    const uint first=uint(max(int(old+p.y+1)-int(a[2]),0));
    const uint last=old+(a[3]?p.y:a[1]-1);
    const bool visible=p.x<=last && (p.x>=old || p.x>=first);
    out[p.y*a[0]+p.x]=visible ? half(0) : half(-INFINITY);
}
inline bool sm_df_better(float v, int id, float w, int other) { return v>w || (v==w && id<other); }
inline void sm_df_insert(thread float *v, thread int *ids, float score, int id) {
    if(!isfinite(score) || !sm_df_better(score,id,v[15],ids[15])) return;
#ifdef SM_SSD_DRAFT
    // Same stable insertion as the tree selector. Avoid indexing a
    // private array with a different loop bound in every lane.
#pragma clang loop unroll(full)
    for (uint j = 15; j > 0; --j) {
        bool here = sm_df_better(score, id, v[j], ids[j]);
        bool above = sm_df_better(score, id, v[j-1], ids[j-1]);
        v[j] = here ? (above ? v[j-1] : score) : v[j];
        ids[j] = here ? (above ? ids[j-1] : id) : ids[j];
    }
    bool top = sm_df_better(score, id, v[0], ids[0]);
    v[0] = top ? score : v[0];
    ids[0] = top ? id : ids[0];
#else
    int k=15;
    while(k>0 && sm_df_better(score,id,v[k-1],ids[k-1])) { v[k]=v[k-1]; ids[k]=ids[k-1]; --k; }
    v[k]=score; ids[k]=id;
#endif
}
kernel void sm_dflash_candidates(device float *out [[buffer(0)]], device const float *logits [[buffer(1)]],
    constant uint *a [[buffer(2)]], uint2 job [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint width=(a[0]+a[2]-1)/a[2], end=min((job.x+1)*width,a[0]);
    float v[16]; int ids[16];
    for(uint k=0;k<16;++k) { v[k]=-INFINITY; ids[k]=0x7fffffff; }
    for(uint id=job.x*width+lane;id<end;id+=32)
        sm_df_insert(v,ids,logits[job.y*a[3]+id],int(id<a[4]?id:a[5]+id-a[4]));
    uint offset=(job.y*a[2]+job.x)*32;
    for(uint k=0;k<16;++k) {
        float best=simd_max(v[0]); int id=simd_min(v[0]==best?ids[0]:0x7fffffff);
        if(lane==0) {out[offset+k]=best; ((device int *)out)[offset+16+k]=id;}
        if(ids[0]==id) { for(uint j=0;j<15;++j) {v[j]=v[j+1]; ids[j]=ids[j+1];} v[15]=-INFINITY; ids[15]=0x7fffffff; }
    }
}
kernel void sm_dflash_candidates_tiles(device float *out [[buffer(0)]], device const float *logits [[buffer(1)]],
    device const int *tiles [[buffer(2)]], constant uint *a [[buffer(3)]],
    uint2 job [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint width=(a[0]+a[2]-1)/a[2], end=min((job.x+1)*width,a[0]);
    float v[16]; int ids[16];
    for(uint k=0;k<16;++k) { v[k]=-INFINITY; ids[k]=0x7fffffff; }
    for(uint id=job.x*width+lane;id<end;id+=32)
        sm_df_insert(v,ids,logits[job.y*a[3]+id],tiles[id>>8]*256+int(id&255u));
    uint offset=(job.y*a[2]+job.x)*32;
    for(uint k=0;k<16;++k) {
        float best=simd_max(v[0]); int id=simd_min(v[0]==best?ids[0]:0x7fffffff);
        if(lane==0) {out[offset+k]=best; ((device int *)out)[offset+16+k]=id;}
        if(ids[0]==id) { for(uint j=0;j<15;++j) {v[j]=v[j+1]; ids[j]=ids[j+1];} v[15]=-INFINITY; ids[15]=0x7fffffff; }
    }
}
inline float sm_df_bf16(ushort x) { return as_type<float>(uint(x)<<16); }
kernel void sm_dflash_select(device int *out [[buffer(0)]], device const float *parts [[buffer(1)]],
    device const float *hidden [[buffer(2)]], device const ushort *pred [[buffer(3)]],
    device const ushort *succ [[buffer(4)]], device const int *anchor [[buffer(5)]],
#ifdef SM_SSD_DRAFT
    constant uint *a [[buffer(6)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // The per-position top lists are independent. Only edge scoring
    // depends on the previously chosen token.
    threadgroup float values[7][16], scores[16];
    threadgroup int tokens[7][16], previous;
    if (!sg && !lane) previous = anchor[0];
    float cap = as_type<float>(a[3]);
    if (sg < a[0]) {
        uint row = sg;
        threadgroup float *unary = values[row];
        threadgroup int *choices = tokens[row];
#else
    constant uint *a [[buffer(6)]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float unary[16], scores[16]; threadgroup int choices[16], previous;
    constexpr uint sg = 0;
    if(lane==0) previous=anchor[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cap=as_type<float>(a[3]);
    for(uint row=0;row<a[0];++row) {
#endif
        float v[16]; int ids[16];
        for(uint k=0;k<16;++k) {v[k]=-INFINITY;ids[k]=0x7fffffff;}
        for(uint j=lane;j<a[2]*16;j+=32) {
            uint offset=(row*a[2]+j/16)*32;
            int id=((device const int *)parts)[offset+16+j%16];
            if(id<int(a[1])) sm_df_insert(v,ids,parts[offset+j%16],id);
        }
        for(uint k=0;k<16;++k) {
            float best=simd_max(v[0]); int id=simd_min(v[0]==best?ids[0]:0x7fffffff);
            if(lane==0) {unary[k]=best;choices[k]=id;}
            if(ids[0]==id) {for(uint j=0;j<15;++j) {v[j]=v[j+1];ids[j]=ids[j+1];} v[15]=-INFINITY;ids[15]=0x7fffffff;}
        }
#ifdef SM_SSD_DRAFT
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0; row < a[0]; ++row) {
        threadgroup float *unary = values[row];
        threadgroup int *choices = tokens[row];
        // One SIMD group per edge. The eight terms per lane, SIMD sum
        // and ordered confidence calculation are unchanged.
        {
            uint k = sg;
#else
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<16;++k) {
#endif
            float edge=0;
            bool valid=previous>=0 && previous<int(a[1]) && choices[k]>=0 && choices[k]<int(a[1]);
            if(valid) for(uint d=lane;d<256;d+=32) edge+=sm_df_bf16(pred[previous*256+d])*hidden[row*256+d]*sm_df_bf16(succ[choices[k]*256+d]);
            float score=valid ? unary[k]+simd_sum(edge) : -INFINITY;
            if(lane==0) scores[k]=isfinite(score) ? (cap>0 ? cap*tanh(score/cap) : score) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg && lane==0) {
            uint best=0;
            for(uint k=1;k<16;++k) if(sm_df_better(scores[k],choices[k],scores[best],choices[best])) best=k;
            float sum=0;for(uint k=0;k<16;++k) sum+=exp(scores[k]-scores[best]);
            previous=out[row]=isfinite(scores[best]) ? choices[best] : -1;
            ((device float *)out)[a[0]+row]=isfinite(sum) && sum>0 ? 1.f/sum : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
