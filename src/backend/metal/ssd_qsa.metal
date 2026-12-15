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

// Same four 32-wide FP32 accumulations as ggml's Metal tensor mul_mm_f16_f32.
// Reduce four ReLU head scores in threadgroup memory before writing each
// block score. The causal selector never reads past the last complete block.
kernel void sm_ssd_qsa_scores(device float *out [[buffer(0)]],
                              device half *keys [[buffer(1)]],
                              device float *queries [[buffer(2)]],
                              device const int *pos [[buffer(3)]],
                              constant uint2 &size [[buffer(4)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    constexpr int rows = 16, blocks = 64, dim = 128, step = 32;
    uint first = tile.y * rows, base = tile.x * blocks;
    uint count = min(size.y - first, uint(rows));
    if (base >= (uint(pos[first + count - 1]) + 1) / 4) return;
    threadgroup float dots[4 * rows * blocks];
    // Reuse preceding rows for the last partial tile. The tensor load
    // stays in bounds, and only the new scores are written.
    // Verification shorter than one tile has explicitly padded queries.
    uint offset = min(first, uint(rows) - count);
    auto q = tensor(queries + (first - offset) * 4 * dim, dextents<int,2>(dim, rows * 4));
    auto k = tensor(keys + base * dim, dextents<int,2>(dim, blocks));
    auto dst = tensor(dots, dextents<int,2>(blocks, rows * 4));
    constexpr auto desc = matmul2d_descriptor(rows * 4, blocks, step, false, true, true,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto x = q.slice<step, rows * 4>(0, 0);
    auto y = k.slice<step, blocks>(0, 0);
    auto acc = mm.template get_destination_cooperative_tensor<decltype(x),decltype(y),float>();
    for (int off = 0; off < dim; off += step) {
        x = q.slice<step, rows * 4>(off, 0);
        y = k.slice<step, blocks>(off, 0);
        mm.run(x, y, acc);
    }
    acc.store(dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < count * blocks / 4; j += 128) {
        uint row = j / (blocks / 4), col = (j % (blocks / 4)) * 4;
        float4 sum = 0;
        for (uint h = 0; h < 4; ++h)
            sum += max(*(threadgroup float4 *)(dots + (4 * (row + offset) + h) * blocks + col), float4(0));
        *(device float4 *)(out + (first + row) * size.x + base + col) = sum;
    }
}

// QSA scores are non-negative. Wide groups process 32 SIMD groups per
// row. Keep at least one histogram bin per thread on every pass.
// Stable compaction keeps the earliest blocks on ties and emits logical
// IDs in ascending order as required by the existing attention kernel.
template<bool Early, uint threads = 256>
kernel void sm_ssd_qsa_select_impl(device int *out [[buffer(0)]],
                              device const float *score [[buffer(1)]],
                              device const int *positions [[buffer(2)]],
                              constant uint &stride [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint top = 512, width = 2080, warps = threads / 32;
    constexpr bool narrow_prefill = Early && threads == 256;
    uint visible = uint(positions[row]) + 1, n = visible / 4;
    device int *ids = out + row * width;
    if (n <= top) {
        for (uint i = tid; i < width; i += threads) ids[i] = i < visible ? int(i) : -1;
        return;
    }
    if (tid < 32) ids[4 * top + tid] = tid < visible % 4 ? int(4 * n + tid) : -1;
    device const float *p = score + row * stride;
    threadgroup atomic_uint hist[2048];
    threadgroup uint2 cutoff, warp[warps];
    threadgroup uint selected_count;
    threadgroup uint2 words[2048];
    uint prefix = 0, mask = 0, rank = top - 1;
    for (uint pass = 0; pass < 3; ++pass) {
        const uint shift = pass == 0 ? 20 : pass == 1 ? (narrow_prefill ? 9 : 10) : 0;
        const uint bins = pass == 0 ? 2048 : narrow_prefill ? (pass == 1 ? 2048 : 512) : 1024;
        for (uint i = tid; i < bins; i += threads)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += threads) {
            uint key = p[i] > 0 ? as_type<uint>(p[i]) : 0;
            if ((!Early || key != 0) && (key & mask) == prefix)
                atomic_fetch_add_explicit(&hist[(key >> shift) & (bins - 1)], 1u, memory_order_relaxed);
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
        // The entire boundary bin fits. Every key in it is >= prefix
        // and every lower bin is strictly smaller, regardless of low bits.
        if constexpr (Early) {
            if (!selected_count || (prefix && rank + 1 == selected_count)) break;
        }
        mask |= (bins - 1) << shift;
    }
    uint length = (n + 31) / 32;
    for (uint w = sg; w < length; w += warps) {
        uint i = w * 32 + lane;
        uint key = i < n && p[i] > 0 ? as_type<uint>(p[i]) : 0;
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
    uint batch = (length + threads - 1) / threads;
    uint start = tid * batch, end = min(start + batch, length);
    uint2 count = 0;
    for (uint w = start; w < end; ++w) count += popcount(words[w]);
    uint2 before = simd_prefix_exclusive_sum(count), total = simd_sum(count);
    if (!lane) warp[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j) before += warp[j];
    uint ties = rank + 1;
    if (!count.x && (!count.y || before.y >= ties)) return;
    uint dest = before.x + min(before.y, ties);
    for (uint w = start; w < end; ++w) {
        uint2 word = words[w];
        uint kept = word.x;
        while (word.y && before.y < ties) {
            kept |= word.y & (0u - word.y);
            word.y &= word.y - 1;
            ++before.y;
        }
        while (kept) {
            uint block = w * 32 + ctz(kept);
            ((device int4 *)ids)[dest++] = int4(int(block * 4)) + int4(0, 1, 2, 3);
            kept &= kept - 1;
        }
    }
}
template [[host_name("sm_ssd_qsa_select")]] kernel decltype(sm_ssd_qsa_select_impl<false>) sm_ssd_qsa_select_impl<false>;
template [[host_name("sm_ssd_qsa_select_prefill")]] kernel decltype(sm_ssd_qsa_select_impl<true>) sm_ssd_qsa_select_impl<true>;
template [[host_name("sm_ssd_qsa_select_wide")]] kernel decltype(sm_ssd_qsa_select_impl<true,1024>) sm_ssd_qsa_select_impl<true,1024>;
