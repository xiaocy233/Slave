#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// The gate view starts at the first gate in [Q0, gate0, Q1, gate1, ...].
// Preserve the FP32 sigmoid and multiply before the usual saturating pack.
inline float4 sm_ssd_gate_value(device const float *x, device const float *gate,
                                uint4 a, uint col, uint row) {
    const float4 v = *(device const float4 *)(x + ulong(row) * a.z + col);
    const float4 g = *(device const float4 *)(gate + ulong(row) * a.w + col + (col / 256) * 256);
    const float4 s = 1.0f / (1.0f + exp(-g));
    return v * s;
}
kernel void sm_ssd_gate_act(device const float *x [[buffer(0)]],
                            device half *packed [[buffer(1)]],
                            constant uint4 &a [[buffer(2)]],
                            device const float *gate [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x * 4;
    const uint row = gid.y;
    const float4 y = sm_ssd_gate_value(x, gate, a, col, row);
    *(device half4 *)(packed + ulong(row) * a.x + col) =
        half4(clamp(y, float4(-65504.0f), float4(65504.0f)));
}

// The plane projection consumes a padded BF16 tile. Its input is not
// clamped to FP16 range. Never read the source outside the active rows.
kernel void sm_ssd_gate_bf16(device const float *x [[buffer(0)]],
                             device bfloat4 *packed [[buffer(1)]],
                             constant uint4 &a [[buffer(2)]],
                             device const float *gate [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    bfloat4 value = bfloat4(0);
    if (gid.y < a.y)
        value = bfloat4(sm_ssd_gate_value(x, gate, a, 4 * gid.x, gid.y));
    packed[gid.y * (a.x / 4) + gid.x] = value;
}

// Peak-throughput TM=128 (32 query rows x 4 heads) x TN=64 x TK=128 FP16 MPP
// kernel for Prefill tiles (rows >= 32). Stores dots in 16 KiB threadgroup half
// and reuses each 64-block K tile across 2x32=64 query rows in L1 cache.
kernel void sm_ssd_qsa_scores_128(device half *out [[buffer(0)]],
                                  device half *keys [[buffer(1)]],
                                  device half *queries [[buffer(2)]],
                                  device const int *pos [[buffer(3)]],
                                  constant uint3 &size [[buffer(4)]],
                                  device half *chunk_max [[buffer(5)]],
                                  uint2 tile [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr int rows = 32, sub_tiles = 2, blocks = 64, dim = 128;
    uint group_first = tile.y * (rows * sub_tiles), base = tile.x * blocks;
    uint group_end = min(size.y, group_first + rows * sub_tiles);
    if (base >= (uint(pos[group_end - 1]) + 1) / 4) return;
    threadgroup half dots[4 * rows * blocks];
    auto k = tensor(keys + ulong(base) * dim, dextents<int,2>(dim, blocks));
    auto dst = tensor(dots, dextents<int,2>(blocks, rows * 4));
    constexpr auto desc = matmul2d_descriptor(rows * 4, blocks, dim, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> mm;
    const bool has_cmax = size.z != 0;
    const uint n_chunks = size.x / 64;
    for (uint s = 0; s < sub_tiles; ++s) {
        uint first = group_first + s * rows;
        if (first >= size.y) break;
        uint count = min(size.y - first, uint(rows));
        if (base >= (uint(pos[first + count - 1]) + 1) / 4) continue;
        uint offset = min(first, uint(rows) - count);
        auto q = tensor(queries + ulong(first - offset) * 4 * dim, dextents<int,2>(dim, rows * 4));
        mm.run(q, k, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < count * blocks / 4; j += 128) {
            uint row = j / (blocks / 4), col = (j % (blocks / 4)) * 4;
            float4 sum = 0;
            for (uint h = 0; h < 4; ++h)
                sum += max(float4(*(threadgroup half4 *)(dots + (4 * (row + offset) + h) * blocks + col)), float4(0));
            half4 hs = half4(min(sum, float4(65504.0f)));
            *(device half4 *)(out + ulong(first + row) * size.x + base + col) = hs;
            if (has_cmax) {
                float m = float(max(max(hs.x, hs.y), max(hs.z, hs.w)));
                m = max(m, simd_shuffle_xor(m, 1));
                m = max(m, simd_shuffle_xor(m, 2));
                m = max(m, simd_shuffle_xor(m, 4));
                m = max(m, simd_shuffle_xor(m, 8));
                if ((lane & 15) == 0)
                    chunk_max[ulong(first + row) * n_chunks + tile.x] = half(m);
            }
        }
        if (s + 1 < sub_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Native FP16 x FP16 -> FP32 matmul2d fallback for small row counts (< 32).
// Reuse each 64-block K tile across up to 4x16 query rows in L1 cache and emit
// FP16 block scores + per-64-block row maxima so the exact selector halves
// scores DRAM traffic and skips >90% of scores on Pass 1 / collect.
kernel void sm_ssd_qsa_scores(device half *out [[buffer(0)]],
                              device half *keys [[buffer(1)]],
                              device half *queries [[buffer(2)]],
                              device const int *pos [[buffer(3)]],
                              constant uint3 &size [[buffer(4)]],
                              device half *chunk_max [[buffer(5)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr int rows = 16, sub_tiles = 4, blocks = 64, dim = 128;
    uint group_first = tile.y * (rows * sub_tiles), base = tile.x * blocks;
    uint group_end = min(size.y, group_first + rows * sub_tiles);
    if (base >= (uint(pos[group_end - 1]) + 1) / 4) return;
    threadgroup float dots[4 * rows * blocks];
    auto k = tensor(keys + ulong(base) * dim, dextents<int,2>(dim, blocks));
    auto dst = tensor(dots, dextents<int,2>(blocks, rows * 4));
    constexpr auto desc = matmul2d_descriptor(rows * 4, blocks, dim, false, true, true);
    matmul2d<desc, execution_simdgroups<4>> mm;
    const bool has_cmax = size.z != 0;
    const uint n_chunks = size.x / 64;
    for (uint s = 0; s < sub_tiles; ++s) {
        uint first = group_first + s * rows;
        if (first >= size.y) break;
        uint count = min(size.y - first, uint(rows));
        if (base >= (uint(pos[first + count - 1]) + 1) / 4) continue;
        // Reuse preceding rows for the last partial tile. The tensor load
        // stays in bounds, and only the new scores are written.
        // Verification shorter than one tile has explicitly padded queries.
        uint offset = min(first, uint(rows) - count);
        auto q = tensor(queries + ulong(first - offset) * 4 * dim, dextents<int,2>(dim, rows * 4));
        mm.run(q, k, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < count * blocks / 4; j += 128) {
            uint row = j / (blocks / 4), col = (j % (blocks / 4)) * 4;
            float4 sum = 0;
            for (uint h = 0; h < 4; ++h)
                sum += max(*(threadgroup float4 *)(dots + (4 * (row + offset) + h) * blocks + col), float4(0));
            half4 hs = half4(min(sum, float4(65504.0f)));
            *(device half4 *)(out + ulong(first + row) * size.x + base + col) = hs;
            if (has_cmax) {
                float m = float(max(max(hs.x, hs.y), max(hs.z, hs.w)));
                m = max(m, simd_shuffle_xor(m, 1));
                m = max(m, simd_shuffle_xor(m, 2));
                m = max(m, simd_shuffle_xor(m, 4));
                m = max(m, simd_shuffle_xor(m, 8));
                if ((lane & 15) == 0)
                    chunk_max[ulong(first + row) * n_chunks + tile.x] = half(m);
            }
        }
        if (s + 1 < sub_tiles)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint sm_score_key(float v) { return v > 0.0f ? as_type<uint>(v) : 0u; }
inline uint sm_score_key(half v)  { return v > half(0) ? uint(as_type<ushort>(v)) : 0u; }
inline float sm_key_to_score_f32(uint k) { return as_type<float>(k); }
inline half  sm_key_to_score_f16(uint k) { return as_type<half>(ushort(k)); }

// QSA scores are non-negative. Wide groups process 32 SIMD groups per
// row. Keep at least one histogram bin per thread on every pass.
// Stable compaction keeps the earliest blocks on ties and emits logical
// IDs in ascending order as required by the existing attention kernel.
template<bool Early, uint threads = 256, typename ScoreT = float>
kernel void sm_ssd_qsa_select_impl(device int *out [[buffer(0)]],
                              device const ScoreT *score [[buffer(1)]],
                              device const int *positions [[buffer(2)]],
                              constant uint2 &args [[buffer(3)]],
                              device const ScoreT *chunk_max [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr bool is_f16 = sizeof(ScoreT) == 2;
    constexpr uint top = 512, width = 2080, warps = threads / 32, seg_words = 2048;
    constexpr uint num_passes = is_f16 ? 2 : 3;
    constexpr bool narrow_prefill = Early && threads == 256;
    const uint stride = args.x;
    const bool has_cmax = args.y != 0;
    uint visible = uint(positions[row]) + 1, n = visible / 4;
    device int *ids = out + ulong(row) * width;
    if (n <= top) {
        for (uint i = tid; i < width; i += threads) ids[i] = i < visible ? int(i) : -1;
        return;
    }
    if (tid < 32) ids[4 * top + tid] = tid < visible % 4 ? int(4 * n + tid) : -1;
    device const ScoreT *p = score + ulong(row) * stride;
    device const ScoreT *cmax = has_cmax ? (chunk_max + ulong(row) * ((stride + 63) / 64)) : nullptr;
    threadgroup atomic_uint hist[2048];
    threadgroup uint2 cutoff, warp[warps];
    threadgroup uint selected_count;
    threadgroup atomic_uint gt_cnt, eq_cnt;
    threadgroup uint2 words[seg_words];
    uint prefix = 0, mask = 0, rank = top - 1;
    for (uint pass = 0; pass < num_passes; ++pass) {
        const uint shift = is_f16
            ? (pass == 0 ? 4 : 0)
            : (pass == 0 ? 20 : pass == 1 ? (narrow_prefill ? 9 : 10) : 0);
        const uint bins = is_f16
            ? (pass == 0 ? 2048 : threads)
            : (pass == 0 ? 2048 : narrow_prefill ? (pass == 1 ? 2048 : 512) : 1024);
        const uint bin_mask = (is_f16 && pass == 1) ? 15u : (bins - 1);
        for (uint i = tid; i < bins; i += threads)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (Early && has_cmax && pass > 0 && prefix != 0) {
            const ScoreT min_v = is_f16 ? ScoreT(as_type<half>(ushort(prefix))) : ScoreT(as_type<float>(prefix));
            const uint n_chunks = (n + 63) / 64;
            for (uint c = sg; c < n_chunks; c += warps) {
                if (cmax[c] < min_v) continue;
                for (uint off = 0; off < 64; off += 32) {
                    uint i = c * 64 + off + lane;
                    if (i < n) {
                        ScoreT val = p[i];
                        if (val >= min_v) {
                            uint key = sm_score_key(val);
                            if ((key & mask) == prefix)
                                atomic_fetch_add_explicit(&hist[(key >> shift) & bin_mask], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
        } else if (is_f16 && Early && pass == 0) {
            const uint n4 = n >> 2;
            device const half4 *p4 = (device const half4 *)p;
            for (uint i4 = tid; i4 < n4; i4 += threads) {
                half4 v = p4[i4];
                if (any(v > half4(0))) {
                    ushort4 u = as_type<ushort4>(v);
                    if (v.x > half(0)) atomic_fetch_add_explicit(&hist[u.x >> 4], 1u, memory_order_relaxed);
                    if (v.y > half(0)) atomic_fetch_add_explicit(&hist[u.y >> 4], 1u, memory_order_relaxed);
                    if (v.z > half(0)) atomic_fetch_add_explicit(&hist[u.z >> 4], 1u, memory_order_relaxed);
                    if (v.w > half(0)) atomic_fetch_add_explicit(&hist[u.w >> 4], 1u, memory_order_relaxed);
                }
            }
            for (uint i = (n4 << 2) + tid; i < n; i += threads) {
                uint key = sm_score_key(p[i]);
                if (key != 0)
                    atomic_fetch_add_explicit(&hist[key >> 4], 1u, memory_order_relaxed);
            }
        } else {
            for (uint i = tid; i < n; i += threads) {
                uint key = sm_score_key(p[i]);
                if ((!Early || key != 0) && (key & mask) == prefix)
                    atomic_fetch_add_explicit(&hist[(key >> shift) & bin_mask], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local[2048 / threads], count = 0, step = bins / threads;
        for (uint j = 0; j < step; ++j) {
            local[j] = atomic_load_explicit(&hist[bins - 1 - tid * step - j], memory_order_relaxed);
            count += local[j];
        }
        uint before = simd_prefix_exclusive_sum(count), total = simd_sum(count);
        if (!lane) warp[sg].x = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < sg; ++j) before += warp[j].x;
        // Zero has no histogram bin in the early-exit variant. If fewer than
        // 512 keys are positive, fill the remainder with the earliest zeros.
        if (Early && pass == 0 && tid == threads - 1 && before + count <= rank) {
            cutoff = uint2(0, rank - before - count);
            selected_count = 0;
        } else if (before <= rank && rank < before + count) {
            uint j = 0;
            while (j < step && rank >= before + local[j]) before += local[j++];
            cutoff = uint2(prefix | ((bins - 1 - tid * step - j) << shift), rank - before);
            if constexpr (Early) selected_count = local[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = cutoff.x;
        rank = cutoff.y;
        const uint next_mask = mask | (bin_mask << shift);
        // Fast exact single-scan collect after Pass 0 or Pass 1 whenever the
        // cutoff bin is non-zero and has <= 1024 candidates. Uses chunk_max
        // when available to skip >90% of DRAM score reads cleanly.
        if constexpr (Early) {
            if (pass < 2 && prefix != 0 && selected_count > 0 && selected_count <= 1024) {
                if (tid == 0) {
                    atomic_store_explicit(&gt_cnt, 0u, memory_order_relaxed);
                    atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const ScoreT cutoff_v = is_f16 ? ScoreT(as_type<half>(ushort(prefix))) : ScoreT(as_type<float>(prefix));
                const uint n_chunks = (n + 63) / 64;
                for (uint c = sg; c < n_chunks; c += warps) {
                    if (has_cmax && cmax[c] < cutoff_v) continue;
                    for (uint off = 0; off < 64; off += 32) {
                        uint i = c * 64 + off + lane;
                        if (i < n) {
                            ScoreT val = p[i];
                            if (val >= cutoff_v) {
                                uint key = sm_score_key(val);
                                if ((key & next_mask) > prefix) {
                                    uint idx = atomic_fetch_add_explicit(&gt_cnt, 1u, memory_order_relaxed);
                                    words[1024 + idx].x = i;
                                } else {
                                    uint idx = atomic_fetch_add_explicit(&eq_cnt, 1u, memory_order_relaxed);
                                    words[idx] = uint2(key, i);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint n_gt = atomic_load_explicit(&gt_cnt, memory_order_relaxed);
                const uint n_eq = atomic_load_explicit(&eq_cnt, memory_order_relaxed);
                const uint ties = rank + 1;
                if (ties < n_eq) {
                    for (uint i = n_eq + tid; i < 1024; i += threads)
                        words[i] = uint2(0u, 0xffffffffu);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint k = 2; k <= 1024; k <<= 1) {
                        for (uint j = k >> 1; j > 0; j >>= 1) {
                            for (uint i = tid; i < 1024; i += threads) {
                                uint ixj = i ^ j;
                                if (ixj > i) {
                                    uint2 a = words[i], b = words[ixj];
                                    bool a_better = (a.x > b.x) || (a.x == b.x && a.y < b.y);
                                    bool want_better_first = ((i & k) == 0);
                                    if (want_better_first != a_better) {
                                        words[i] = b;
                                        words[ixj] = a;
                                    }
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
                for (uint i = tid; i < ties; i += threads)
                    words[1024 + n_gt + i].x = words[i].y;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 2; k <= 512; k <<= 1) {
                    for (uint j = k >> 1; j > 0; j >>= 1) {
                        for (uint i = tid; i < 512; i += threads) {
                            uint ixj = i ^ j;
                            if (ixj > i) {
                                uint a = words[1024 + i].x, b = words[1024 + ixj].x;
                                bool asc = ((i & k) == 0);
                                if (asc ? (a > b) : (a < b)) {
                                    words[1024 + i].x = b;
                                    words[1024 + ixj].x = a;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                for (uint i = tid; i < top; i += threads) {
                    uint block = words[1024 + i].x;
                    ((device int4 *)ids)[i] = int4(int(block * 4)) + int4(0, 1, 2, 3);
                }
                return;
            }
            if (!selected_count || (prefix && rank + 1 == selected_count)) break;
        }
        mask = next_mask;
    }
    uint total_words = (n + 31) / 32;
    uint ties = rank + 1;
    uint out_base = 0, ties_used = 0;
    for (uint seg_start = 0; seg_start < total_words; seg_start += seg_words) {
        uint seg_len = min(seg_words, total_words - seg_start);
        for (uint w = sg; w < seg_len; w += warps) {
            uint i = (seg_start + w) * 32 + lane;
            uint key = i < n ? sm_score_key(p[i]) : 0;
            uint2 flags;
            if constexpr (threads == 1024) {
                flags = uint2(uint(static_cast<simd_vote::vote_t>(simd_ballot(key > prefix))),
                              uint(static_cast<simd_vote::vote_t>(simd_ballot(i < n && key == prefix))));
            } else {
                flags = simd_sum(uint2(uint(key > prefix), uint(i < n && key == prefix)) << lane);
            }
            if (!lane) words[w] = flags;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint batch = (seg_len + threads - 1) / threads;
        uint start = tid * batch, end = min(start + batch, seg_len);
        uint2 count = 0;
        for (uint w = start; w < end; ++w) count += popcount(words[w]);
        uint2 before = simd_prefix_exclusive_sum(count), total = simd_sum(count);
        if (!lane) warp[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 seg_total = 0;
        for (uint j = 0; j < warps; ++j) {
            if (j < sg) before += warp[j];
            seg_total += warp[j];
        }
        uint ties_rem = ties > ties_used ? ties - ties_used : 0;
        if (count.x || (count.y && before.y < ties_rem)) {
            uint dest = out_base + before.x + min(before.y, ties_rem);
            for (uint w = start; w < end; ++w) {
                uint2 word = words[w];
                uint kept = word.x;
                while (word.y && before.y < ties_rem) {
                    kept |= word.y & (0u - word.y);
                    word.y &= word.y - 1;
                    ++before.y;
                }
                while (kept) {
                    uint block = (seg_start + w) * 32 + ctz(kept);
                    ((device int4 *)ids)[dest++] = int4(int(block * 4)) + int4(0, 1, 2, 3);
                    kept &= kept - 1;
                }
            }
        }
        uint seg_ties = min(seg_total.y, ties_rem);
        out_base += seg_total.x + seg_ties;
        ties_used += seg_ties;
        if (out_base >= top) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("sm_ssd_qsa_select")]] kernel decltype(sm_ssd_qsa_select_impl<false,256,float>) sm_ssd_qsa_select_impl<false,256,float>;
template [[host_name("sm_ssd_qsa_select_prefill")]] kernel decltype(sm_ssd_qsa_select_impl<true,256,half>) sm_ssd_qsa_select_impl<true,256,half>;
template [[host_name("sm_ssd_qsa_select_wide")]] kernel decltype(sm_ssd_qsa_select_impl<true,1024,float>) sm_ssd_qsa_select_impl<true,1024,float>;
template [[host_name("sm_ssd_qsa_select_wide_f16")]] kernel decltype(sm_ssd_qsa_select_impl<true,1024,half>) sm_ssd_qsa_select_impl<true,1024,half>;
