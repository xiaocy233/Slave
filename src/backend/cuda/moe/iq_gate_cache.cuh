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
        const int code = ((low >> (8 * j)) & 255) | (((high >> (2 * j)) & 3) << 8);
        const unsigned sign = (signs >> (8 * j)) & 255;
        const uint64_t grid = iq2s_grid[code];
        decoded.q[2 * j] = signed_iq2_word(unsigned(grid), sign & 15);
        decoded.q[2 * j + 1] = signed_iq2_word(unsigned(grid >> 32), sign >> 4);
    }
    return decoded;
}

__device__ __forceinline__ float iq2_group_dot(const Iq2Group &w, const block_q8_1 &x) {
    const auto *q = reinterpret_cast<const int *>(x.qs);
    int a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a = __dp4a(w.q[j], q[j], a);
        b = __dp4a(w.q[4 + j], q[4 + j], b);
    }
    const int sum = (a * (w.scale & 15) + b * (w.scale >> 4) + (a + b) / 2) / 4;
    return (w.d * __low2float(x.ds)) * sum;
}

template<class Block, bool SharedTable = false>
__device__ __forceinline__ Iq2Group unpack_cached(const Block *w, int group, const unsigned *table = nullptr) {
    if constexpr (std::is_same_v<Block, block_iq2_s>) {
        return unpack_iq2_group(w, group);
    } else if constexpr (std::is_same_v<Block, block_iq4_xs>) {
        const auto &b = w[group / 8];
        const int sub = group % 8;
        Iq2Group out;
        out.d = __half2float(b.d);
        out.scale = (((b.scales_l[sub / 2] >> (4 * (sub % 2))) & 15) | (((b.scales_h >> (2 * sub)) & 3) << 4)) - 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 pair = get_int_from_table_16(get_int_b4(b.qs, 4 * sub + j), kvalues_iq4nl);
            out.q[j] = pair.x;
            out.q[j + 4] = pair.y;
        }
        return out;
    } else {
        const auto &b = w[group / 8];
        const int sub = group % 8;
        const unsigned lo[2] = {unsigned(get_int_b2(b.qs, 2 * sub)), unsigned(get_int_b2(b.qs, 2 * sub + 1))};
        unsigned high = 0, signs;
        Iq2Group out;
        out.d = __half2float(b.d);
        if constexpr (std::is_same_v<Block, block_iq3_xxs>) {
            const unsigned meta = get_int_b2(b.qs, 16 + sub);
            signs = meta;
            out.scale = meta >> 28;
        } else {
            high = b.qh[sub];
            signs = get_int_b2(b.signs, sub);
            out.scale = 1 + 2 * ((b.scales[sub / 2] >> (4 * (sub % 2))) & 15);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned index = (lo[j / 4] >> (8 * (j % 4))) & 255;
            unsigned magnitude, nibble;
            if constexpr (std::is_same_v<Block, block_iq3_xxs>) {
                const unsigned sign_byte = unpack_ksigns(signs >> (7 * (j / 2))) & 255;
                nibble = (sign_byte >> (4 * (j % 2))) & 15;
                magnitude = SharedTable ? table[index] : iq3xxs_grid[index];
            } else {
                const unsigned code = index | (((high >> j) & 1) << 8);
                nibble = (signs >> (4 * j)) & 15;
                magnitude = SharedTable ? table[code] : iq3s_grid[code];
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

template<class Mask>
__device__ __forceinline__ int first_voter(Mask mask) {
    if constexpr (sizeof(Mask) > sizeof(unsigned)) return __ffsll(mask) - 1;
    else return __ffs(mask) - 1;
}

template<class Block, int Rows = 8, bool Local = false, bool SharedTable = false, class Mask = unsigned>
__device__ __forceinline__ void gate_tile(const void *gate, const void *up, const block_q8_1 *inputs,
                                          const int *ids, int jobs, float *mid, IqExpertFill fill, int job, int tile_id,
                                          int known_slot = 0, Mask known_voters = 0,
                                          const unsigned *table = nullptr) {
    constexpr int rows = Rows, width = 2048, inner = 512, top = 8, groups = width / 32;
    constexpr int tile_bytes = rows * width / 256 * sizeof(Block);
    constexpr int vectors = tile_bytes / sizeof(uint4);
    const int tid = threadIdx.x, lane = tid % 32, row = tid / 32;
    int slot;
    Mask voters;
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
            if (tid < rows) mid[job * inner + tile_id * rows + tid] = 0.f;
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
    const size_t start = (size_t(slot) * inner / rows + tile_id) * vectors;
    for (int i = tid; i < 2 * vectors; i += blockDim.x) {
        auto *base = static_cast<const uint4 *>(i < vectors ? gate : up);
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
    __syncthreads();
    auto *wg = reinterpret_cast<const Block *>(tile) + row * width / 256;
    auto *wu = reinterpret_cast<const Block *>(tile + vectors) + row * width / 256;
    const Iq2Group g0 = unpack_cached<Block, SharedTable>(wg, lane, table);
    const Iq2Group g1 = unpack_cached<Block, SharedTable>(wg, lane + 32, table);
    const Iq2Group u0 = unpack_cached<Block, SharedTable>(wu, lane, table);
    const Iq2Group u1 = unpack_cached<Block, SharedTable>(wu, lane + 32, table);
    for (Mask mask = voters; mask; mask &= mask - 1) {
        const int j = first_voter(mask);
        const auto *x = inputs + size_t(j / top) * groups + lane;
        const float g = warp_reduce_sum<32>(cached_projection<Block>(g0, x[0]) + cached_projection<Block>(g1, x[32]));
        const float u = warp_reduce_sum<32>(cached_projection<Block>(u0, x[0]) + cached_projection<Block>(u1, x[32]));
        const int dest = Local ? (j / top) * 32 + tile_id * rows % 32 + row : j * inner + tile_id * rows + row;
        if (!lane) mid[dest] = ggml_cuda_op_silu_single(g) * u;
    }
}

// A CTA owns a full Q8 block. Multi-row weight tiles are reused by each
// token routed to this expert, and the intermediate stays in shared memory.
template<class Block = block_iq2_s, int rows = 4, bool SharedTable = false, int MaxTokens = 4>
__global__ void cached_gate_q8(const void *gate, const void *up, const block_q8_1 *inputs,
                               const int *ids, int jobs, block_q8_1 *out, IqExpertFill fill) {
    constexpr int top = IqExpertKernel::top, blocks = IqExpertKernel::inner / 32;
    using Mask = std::conditional_t<(MaxTokens > 4), unsigned long long, unsigned>;
    const int job = blockIdx.y, group = blockIdx.x, tid = threadIdx.x;
    int slot;
    Mask voters;
    if (fill.groups) {
        if (job >= fill.groups->count) return;
        slot = fill.groups->slot[job];
        voters = fill.groups->voters[job];
    } else {
        slot = ids[job];
        if (slot < 0) return;
        __shared__ Mask same;
        if (tid < 32) {
            const unsigned mask = __ballot_sync(0xffffffffu, tid < jobs && ids[tid] == slot);
            if constexpr (MaxTokens > 4) {
                const unsigned high = __ballot_sync(0xffffffffu, tid + 32 < jobs && ids[tid + 32] == slot);
                if (!tid) same = Mask(mask) | (Mask(high) << 32);
            } else if (!tid) same = mask;
        }
        __syncthreads();
        voters = same;
        if (job != first_voter(voters)) return;
    }
    constexpr int entries = !SharedTable ? 1 : (std::is_same_v<Block, block_iq3_s> ? 512 : 256);
    __shared__ unsigned table[entries];
    if constexpr (SharedTable) {
        for (int k = tid; k < entries; k += blockDim.x)
            table[k] = std::is_same_v<Block, block_iq3_s> ? iq3s_grid[k] : iq3xxs_grid[k];
        __syncthreads();
    }
    constexpr int width = 2048, inner = 512, groups = width / 32;
    constexpr int tile_bytes = rows * width / 256 * sizeof(Block);
    constexpr int vectors = tile_bytes / sizeof(uint4);
    constexpr int num_tiles = 32 / rows;
    const int lane = tid & 31, row = tid >> 5;

    __shared__ uint4 tile[2][2 * vectors];
    __shared__ float mid[MaxTokens * 32];

    auto issue_tile = [&](int buf, int tile_id) {
        const size_t start = (size_t(slot) * (inner / rows) + tile_id) * vectors;
        for (int k = tid; k < 2 * vectors; k += blockDim.x) {
            auto *base = static_cast<const uint4 *>(k < vectors ? gate : up);
#if __CUDA_ARCH__ >= 800
            if (fill.async_stage) {
                const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(tile[buf] + k));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst),
                             "l"(base + start + (k < vectors ? k : k - vectors)) : "memory");
            } else
#endif
                tile[buf][k] = base[start + (k < vectors ? k : k - vectors)];
        }
#if __CUDA_ARCH__ >= 800
        if (fill.async_stage) asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    };

    const int base_tile = group * num_tiles;
    issue_tile(0, base_tile);
    for (int i = 0; i < num_tiles; ++i) {
        const int cur = i & 1;
        if (i + 1 < num_tiles) {
            issue_tile(cur ^ 1, base_tile + i + 1);
#if __CUDA_ARCH__ >= 800
            if (fill.async_stage) asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if __CUDA_ARCH__ >= 800
            if (fill.async_stage) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

        auto *wg = reinterpret_cast<const Block *>(tile[cur]) + row * (width / 256);
        auto *wu = reinterpret_cast<const Block *>(tile[cur] + vectors) + row * (width / 256);
        const Iq2Group g0 = unpack_cached<Block, SharedTable>(wg, lane, table);
        const Iq2Group g1 = unpack_cached<Block, SharedTable>(wg, lane + 32, table);
        const Iq2Group u0 = unpack_cached<Block, SharedTable>(wu, lane, table);
        const Iq2Group u1 = unpack_cached<Block, SharedTable>(wu, lane + 32, table);
        for (Mask mask = voters; mask; mask &= mask - 1) {
            const int j = first_voter(mask);
            const auto *x = inputs + size_t(j / top) * groups + lane;
            const float g = warp_reduce_sum<32>(cached_projection<Block>(g0, x[0]) + cached_projection<Block>(g1, x[32]));
            const float u = warp_reduce_sum<32>(cached_projection<Block>(u0, x[0]) + cached_projection<Block>(u1, x[32]));
            if (!lane) mid[(j / top) * 32 + i * rows + row] = (g / (1.f + __expf(-g))) * u;
        }
        __syncthreads();
    }
    if (tid < 32) {
        for (Mask mask = voters; mask; mask &= mask - 1) {
            const int j = first_voter(mask);
            const float v = mid[(j / top) * 32 + tid];
            const float a = warp_reduce_max<32>(fabsf(v)), sum = warp_reduce_sum<32>(v);
            const float d = a * (1.f / 127.f);
            const float inv_d = a == 0.f ? 0.f : (127.f / a);
            auto &b = out[j * blocks + group];
            b.qs[tid] = int8_t(__float2int_rn(v * inv_d));
            if (!tid) b.ds = make_half2(d, sum);
        }
    }
}

template<class Block, int Rows = 8>
__global__ void cached_gate_up(const void *gate, const void *up, const block_q8_1 *inputs,
                               const int *ids, int jobs, float *mid, IqExpertFill fill) {
    gate_tile<Block, Rows>(gate, up, inputs, ids, jobs, mid, fill, blockIdx.y, blockIdx.x);
}
