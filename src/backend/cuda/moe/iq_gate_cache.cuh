// Four-row verification frequently sends several tokens to the same expert.
// Stage eight contiguous rows once and reuse their decoded integers for all voters.
struct Iq2Group {
    int q[8], scale;
    float d;
};

__device__ __forceinline__ Iq2Group unpack_iq2_group(const block_iq2_s *w, int group) {
    const block_iq2_s &b = w[group / 8];
    const int sub = group % 8;
    const unsigned low = get_int_b2(b.qs, sub), signs = get_int_b2(b.qs + 32, sub), high = b.qh[sub];
    Iq2Group decoded;
    decoded.d = __half2float(b.d);
    decoded.scale = b.scales[sub];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int code = ((low >> (8*j)) & 255) | (((high >> (2*j)) & 3) << 8);
        const unsigned sign = (signs >> (8*j)) & 255;
        const uint64_t grid = iq2s_grid[code];
        decoded.q[2*j] = signed_iq2_word(unsigned(grid), sign & 15);
        decoded.q[2*j+1] = signed_iq2_word(unsigned(grid >> 32), sign >> 4);
    }
    return decoded;
}

// Store each Q8 word in a separate contiguous plane so a warp's 32
// independent activation blocks read consecutive shared-memory banks.
struct Iq2InputPlanes {
    int words[4][9][64];
};
__device__ __forceinline__ float staged_group_dot(const Iq2Group &w, const Iq2InputPlanes &x,
                                                   int token, int group) {
    int a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a = __dp4a(w.q[j], x.words[token][j][group], a);
        b = __dp4a(w.q[4 + j], x.words[token][4 + j][group], b);
    }
    const int sum = (a * (w.scale & 15) + b * (w.scale >> 4) + (a + b) / 2) / 4;
    return (w.d * __int_as_float(x.words[token][8][group])) * sum;
}

__device__ __forceinline__ float iq2_group_dot(const Iq2Group &w, const block_q8_1 &x) {
    const auto *q = reinterpret_cast<const int *>(x.qs);
    int a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a = __dp4a(w.q[j], q[j], a);
        b = __dp4a(w.q[4+j], q[4+j], b);
    }
    const int sum = (a * (w.scale & 15) + b * (w.scale >> 4) + (a+b)/2)/4;
    return (w.d * __low2float(x.ds)) * sum;
}

template<class Block, int Lookup = 0>
__device__ __forceinline__ Iq2Group unpack_cached(const Block *w, int group, const unsigned *table = nullptr) {
    if constexpr (std::is_same_v<Block, block_iq2_s>) {
        return unpack_iq2_group(w, group);
    } else if constexpr (std::is_same_v<Block, block_iq4_xs>) {
        const auto &b = w[group/8];
        const int sub = group % 8;
        Iq2Group out;
        out.d = __half2float(b.d);
        out.scale = (((b.scales_l[sub/2] >> (4*(sub%2))) & 15) | (((b.scales_h >> (2*sub)) & 3) << 4)) - 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 pair = get_int_from_table_16(get_int_b4(b.qs, 4*sub+j), kvalues_iq4nl);
            out.q[j] = pair.x;
            out.q[j+4] = pair.y;
        }
        return out;
    } else {
        const auto &b = w[group / 8];
        const int sub = group % 8;
        const unsigned lo[2] = {unsigned(get_int_b2(b.qs, 2*sub)), unsigned(get_int_b2(b.qs, 2*sub+1))};
        unsigned high = 0, signs;
        Iq2Group out;
        out.d = __half2float(b.d);
        if constexpr (std::is_same_v<Block, block_iq3_xxs>) {
            const unsigned meta = get_int_b2(b.qs, 16+sub);
            signs = meta;
            out.scale = meta >> 28;
        } else {
            high = b.qh[sub];
            signs = get_int_b2(b.signs, sub);
            out.scale = 1 + 2 * ((b.scales[sub/2] >> (4*(sub%2))) & 15);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned index = (lo[j/4] >> (8*(j%4))) & 255;
            unsigned magnitude, nibble;
            if constexpr (std::is_same_v<Block, block_iq3_xxs>) {
                const unsigned sign_byte = unpack_ksigns(signs >> (7*(j/2))) & 255;
                nibble = (sign_byte >> (4*(j%2))) & 15;
                if constexpr (Lookup == 2) { out.q[j] = table[16*index+nibble]; continue; }
                else if constexpr (Lookup == 1) magnitude = table[index];
                else magnitude = iq3xxs_grid[index];
            } else {
                const unsigned code = index | (((high >> j) & 1) << 8);
                nibble = (signs >> (4*j)) & 15;
                if constexpr (Lookup == 2) { out.q[j] = table[16*code+nibble]; continue; }
                else if constexpr (Lookup == 1) magnitude = table[code];
                else magnitude = iq3s_grid[code];
            }
            out.q[j] = signed_iq2_word(magnitude, nibble);
        }
        return out;
    }
}

template<class Block>
__device__ __forceinline__ float cached_projection(const Iq2Group &w, const block_q8_1 &a) {
    if constexpr (std::is_same_v<Block, block_iq2_s>) {
        return iq2_group_dot(w, a);
    } else {
        const int *q = reinterpret_cast<const int *>(a.qs);
        int sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum = __dp4a(w.q[j], q[j], sum);
        if constexpr (std::is_same_v<Block, block_iq3_xxs>) sum = (w.scale * sum + sum / 2) / 2;
        else sum *= w.scale;
        return (w.d * __low2float(a.ds)) * sum;
    }
}

template<class Block, int Rows = 8, bool Local = false, bool StagedInput = false, int Lookup = 0>
__device__ __forceinline__ void gate_tile(const void *gate, const void *up, const block_q8_1 *inputs,
                                   const int *ids, int jobs, float *mid, IqExpertFill fill, int job, int tile_id,
                                   int known_slot = 0, unsigned known_voters = 0,
                                   const Iq2InputPlanes *staged = nullptr, const unsigned *table = nullptr) {
    constexpr int rows = Rows, width = 2048, inner = 512, top = 8, groups = width / 32;
    constexpr int tile_bytes = rows * width / 256 * sizeof(Block);
    constexpr int vectors = tile_bytes / sizeof(uint4);
    const int tid = threadIdx.x, lane = tid % 32, row = tid / 32;
    int slot;
    unsigned voters;
    if constexpr (Local) {
        slot = known_slot;
        voters = known_voters;
    } else if (fill.groups) {
        if (job >= fill.groups->count) return;
        slot = fill.groups->slot[job];
        voters = fill.groups->voters[job];
    } else {
        slot = ids[job];
        if (slot < 0) {
            if (tid < rows) mid[job*inner + tile_id*rows + tid] = 0.f;
            return;
        }
        __shared__ unsigned same;
        if (tid < 32) {
            const unsigned mask = __ballot_sync(0xffffffffu, tid < jobs && ids[tid] == slot);
            if (!tid) same = mask;
        }
        __syncthreads();
        voters = same;
        if (job != __ffs(voters) - 1) return;
    }
    __shared__ uint4 tile[2 * vectors];
    const bool direct = fill.host_slot_base && slot >= fill.host_slot_base;
    const size_t start = (size_t(direct ? slot - fill.host_slot_base : slot) * inner / rows + tile_id) * vectors;
    const int logical = !direct && fill.logical_by_slot ? fill.logical_by_slot[slot] : -1;
    if (logical >= 0) {
        const size_t src = (size_t(logical) * inner / rows + tile_id) * vectors;
        for (int i = tid; i < 2 * vectors; i += blockDim.x) {
            const uint4 v = (i < vectors ? fill.gate_source : fill.up_source)[src + i % vectors];
            (i < vectors ? fill.gate_dest : fill.up_dest)[start + i % vectors] = v;
            tile[i] = v;
        }
    } else {
        for (int i = tid; i < 2 * vectors; i += blockDim.x) {
            auto *base = static_cast<const uint4 *>(i < vectors ? gate : up);
            if (direct) base = i < vectors ? fill.gate_source : fill.up_source;
#if __CUDA_ARCH__ >= 800
            if (fill.async_stage) {
                const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile + i));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst),
                             "l"(base + start + i % vectors) : "memory");
            } else
#endif
                tile[i] = base[start + i % vectors];
        }
#if __CUDA_ARCH__ >= 800
        if (fill.async_stage)
            asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
    }
    __syncthreads();
    auto *wg = reinterpret_cast<const Block *>(tile) + row * width / 256;
    auto *wu = reinterpret_cast<const Block *>(tile + vectors) + row * width / 256;
    if constexpr (std::is_same_v<Block, block_iq2_s>) {
        if (fill.single_voter && !(voters & (voters - 1))) {
            const int j = __ffs(voters) - 1;
            const auto *x = inputs + size_t(j / top) * groups + (lane / 8) * 8;
            const int b = lane / 8, sub = 2 * (lane % 8);
            const float g = warp_reduce_sum<32>(vec_dot_iq2_s_q8_1(wg, x, b, sub) +
                                                vec_dot_iq2_s_q8_1(wg, x + 32, b + 4, sub));
            const float u = warp_reduce_sum<32>(vec_dot_iq2_s_q8_1(wu, x, b, sub) +
                                                vec_dot_iq2_s_q8_1(wu, x + 32, b + 4, sub));
            const int dest = Local ? (j/top)*32 + tile_id*rows%32 + row : j*inner + tile_id*rows + row;
            if (!lane) mid[dest] = ggml_cuda_op_silu_single(g) * u;
            return;
        }
    }
    const Iq2Group g0 = unpack_cached<Block,Lookup>(wg,lane,table), g1 = unpack_cached<Block,Lookup>(wg,lane+32,table);
    const Iq2Group u0 = unpack_cached<Block,Lookup>(wu,lane,table), u1 = unpack_cached<Block,Lookup>(wu,lane+32,table);
    for (unsigned mask = voters; mask; mask &= mask-1) {
        const int j = __ffs(mask)-1;
        const auto *x = inputs + size_t(j/top)*groups + lane;
        float g, u;
        if constexpr (StagedInput) {
            const int t = j/top;
            g = warp_reduce_sum<32>(staged_group_dot(g0,*staged,t,lane) + staged_group_dot(g1,*staged,t,lane+32));
            u = warp_reduce_sum<32>(staged_group_dot(u0,*staged,t,lane) + staged_group_dot(u1,*staged,t,lane+32));
        } else {
            g = warp_reduce_sum<32>(cached_projection<Block>(g0,x[0]) + cached_projection<Block>(g1,x[32]));
            u = warp_reduce_sum<32>(cached_projection<Block>(u0,x[0]) + cached_projection<Block>(u1,x[32]));
        }
        const int dest = Local ? (j/top)*32 + tile_id*rows%32 + row : j*inner + tile_id*rows + row;
        if (!lane) mid[dest] = ggml_cuda_op_silu_single(g)*u;
    }
}

// A CTA owns a full Q8 block. Four-row weight tiles are reused by each
// token routed to this expert, and the intermediate stays in shared memory.
template<bool StagedInput, class Block = block_iq2_s, int rows = 4, int Lookup = 0> __global__ void cached_gate_q8(const void *gate, const void *up, const block_q8_1 *inputs,
                               const int *ids, int jobs, block_q8_1 *out, IqExpertFill fill) {
    constexpr int top = IqExpertKernel::top, blocks = IqExpertKernel::inner/32;
    const int job = blockIdx.y, group = blockIdx.x, tid = threadIdx.x;
    int slot;
    unsigned voters;
    if (fill.groups) {
        if (job >= fill.groups->count) return;
        slot = fill.groups->slot[job];
        voters = fill.groups->voters[job];
    } else {
        slot = ids[job];
        if (slot < 0) return;
        __shared__ unsigned same;
        if (tid < 32) {
            const unsigned mask = __ballot_sync(0xffffffffu,tid < jobs && ids[tid] == slot);
            if (!tid) same = mask;
        }
        __syncthreads();
        voters = same;
        if (job != __ffs(voters)-1) return;
    }
    // Each CTA can reuse the original IQ3 codebook throughout its 32 gate
    // rows and across all verification tokens routed to this expert.
    constexpr int magnitudes = std::is_same_v<Block,block_iq3_s> ? 512 : 256;
    constexpr int entries = Lookup == 0 ? 1 : magnitudes*(Lookup == 2 ? 16 : 1);
    __shared__ unsigned table[entries];
    if constexpr (Lookup) {
        for (int k=tid; k<entries; k+=blockDim.x) {
            const int code = Lookup==2 ? k/16 : k;
            const unsigned mag = std::is_same_v<Block,block_iq3_s> ? iq3s_grid[code] : iq3xxs_grid[code];
            table[k] = Lookup==2 ? signed_iq2_word(mag,k%16) : mag;
        }
        __syncthreads();
    }
    __shared__ float mid[4*32];
    __shared__ __align__(16) unsigned char storage[StagedInput ? sizeof(Iq2InputPlanes) : 1];
    auto *staged = reinterpret_cast<Iq2InputPlanes *>(storage);
    if constexpr (StagedInput) {
        for (unsigned mask = voters; mask; mask &= mask-1) {
            const int t = (__ffs(mask)-1)/top;
            for (int k = tid; k < 9*64; k += blockDim.x) {
                const int plane = k/64, group = k%64;
                const auto &x = inputs[t*64 + group];
                staged->words[t][plane][group] = plane < 8
                    ? reinterpret_cast<const int *>(x.qs)[plane] : __float_as_int(__low2float(x.ds));
            }
        }
        __syncthreads();
    }
    for (int i=0; i<32/rows; ++i) {
        gate_tile<Block,rows,true,StagedInput,Lookup>(gate,up,inputs,ids,jobs,mid,fill,job,
                                        group*(32/rows)+i,slot,voters,staged,table);
        __syncthreads();
    }
    if (tid < 32) {
        for (unsigned mask=voters; mask; mask &= mask-1) {
            const int j = __ffs(mask)-1;
            const float v = mid[(j/top)*32 + tid];
            const float a = warp_reduce_max<32>(fabsf(v)), sum = warp_reduce_sum<32>(v);
            const float d = a/127.f;
            auto &b = out[j*blocks+group];
            b.qs[tid] = a == 0 ? 0 : int8_t(roundf(v/d));
            if (!tid) b.ds = make_half2(d,sum);
        }
    }
}


template<class Block, int Rows = 8>
__global__ void cached_gate_up(const void *gate, const void *up, const block_q8_1 *inputs,
                               const int *ids, int jobs, float *mid, IqExpertFill fill) {
    gate_tile<Block,Rows>(gate, up, inputs, ids, jobs, mid, fill, blockIdx.y, blockIdx.x);
}

template<int Rows>
__global__ void cached_gate_partition(const void *gate, const void *up, const block_q8_1 *inputs,
                                      const int *ids, int jobs, float *mid, IqExpertFill fill,
                                      const int *fill_from, bool copied) {
    const int job = blockIdx.y;
    if (fill.groups && job >= fill.groups->count) return;
    const int slot = fill.groups ? fill.groups->slot[job] : ids[job];
    if (slot < 0 || (fill_from[slot] >= 0) != copied) return;
    gate_tile<block_iq2_s,Rows>(gate,up,inputs,ids,jobs,mid,fill,job,blockIdx.x);
}

__global__ void persistent_iq2_gate(const void *gate, const void *up, const block_q8_1 *inputs,
                                    const int *ids, int jobs, float *mid, IqExpertFill fill) {
    constexpr int tiles = IqExpertKernel::inner / 8;
    const int count = fill.groups->count * tiles;
    for (int task = blockIdx.x; task < count; task += gridDim.x) {
        gate_tile<block_iq2_s>(gate, up, inputs, ids, jobs, mid, fill, task / tiles, task % tiles);
        __syncthreads();
    }
}

template<class Block>
__global__ void cached_down(const Block *weights, const block_q8_1 *x, IqExpertFill fill) {
    constexpr int rows = 16, inner = 512, width = 2048;
    const int group = blockIdx.y;
    if (group >= fill.groups->count) return;
    const int tid = threadIdx.x, lane = tid % 16, row = tid / 16;
    int slot = fill.groups->slot[group];
    const int outrow = blockIdx.x*rows + row;
    if (fill.host_slot_base && slot >= fill.host_slot_base) {
        weights = reinterpret_cast<const Block *>(fill.down_source);
        slot -= fill.host_slot_base;
    }
    constexpr int vectors = rows * (inner/256) * sizeof(Block) / sizeof(uint4);
    __shared__ uint4 tile[vectors];
    const auto *src = reinterpret_cast<const uint4 *>(weights) + (size_t(slot)*(width/rows) + blockIdx.x)*vectors;
    for (int i = tid; i < vectors; i += blockDim.x) tile[i] = src[i];
    __syncthreads();
    const auto w = unpack_cached(reinterpret_cast<const Block *>(tile) + row*(inner/256), lane);
    for (unsigned bits = fill.groups->voters[group]; bits; bits &= bits-1) {
        const int j = __ffs(bits)-1;
        const float v = warp_reduce_sum<16>(cached_projection<Block>(w, x[j*(inner/32)+lane]));
        if (!lane) fill.down_partial[j*width + outrow] = v;
    }
}
__global__ void sum_cached_down(const float *parts, const int *slots, const float *gates, float *out) {
    constexpr int width = 2048, top = 8;
    const int col = blockIdx.x * blockDim.x + threadIdx.x, base = blockIdx.y * top;
    float sum = __fmul_rn(slots[base] >= 0 ? parts[base*width + col] : 0.f, gates[base]);
#pragma unroll
    for (int k = 1; k < top; ++k) {
        const int j = base+k;
        sum = fmaf(slots[j] >= 0 ? parts[j*width+col] : 0.f, gates[j], sum);
    }
    out[blockIdx.y*width+col] = sum;
}
