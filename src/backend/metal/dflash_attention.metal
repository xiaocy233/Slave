// Adapted from Splash runtime/metal/kernels/decode/draft.metal (Apache-2.0).
// See cmake/LICENSE.splash.txt. Changes: token-major FP16 persistent rings,
// runtime capacity/strides, BF16-packed current Q/K/V, FP32 output; one request.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define SPLASH_DRAFT_QUERY_ROWS 8u
#define SPLASH_DRAFT_SLIDING_WINDOW 2048u
#define SPLASH_DRAFT_ATTENTION_ROWS 32u
#define SPLASH_DRAFT_HEAD_DIMENSION 128u

template <bool Causal>
inline void sm_df_ring_split(
    device bfloat *queries, device half *keys, device half *values,
    device bfloat *query_keys, device bfloat *query_values,
    device float *partial, uint kv_stride, uint value_stride, uint capacity, uint cache_length, uint split, uint splits,
    threadgroup float *score_storage, threadgroup float *row_max,
    threadgroup float *row_sum, threadgroup float *previous_scale,
    uint thread_index, uint lane, uint simd_group) {
  constexpr ushort M = SPLASH_DRAFT_ATTENTION_ROWS, N = 128,
                   D = SPLASH_DRAFT_HEAD_DIMENSION, TileK = 64;
  constexpr uint Rows = SPLASH_DRAFT_QUERY_ROWS, Window = SPLASH_DRAFT_SLIDING_WINDOW;
  uint common_start =
      cache_length >= Window - 1 ? cache_length - (Window - 1) : 0;
  uint old_count = cache_length - common_start;
  uint physical_start = common_start % capacity;
  // Live tiles: [0, wrapped) when the window wraps, then [resume, tail_end);
  // a tile the wrap and the tail both touch is visited once.
  uint physical_end = physical_start + old_count;
  uint wrapped =
      physical_end > capacity ? (physical_end - capacity + N - 1) / N : 0;
  uint tail_end = (min(physical_end, capacity) + N - 1) / N;
  uint resume = max(physical_start / N, wrapped);
  uint live_tiles = wrapped + tail_end - resume;
  // A split with no tile that is not the last one has nothing to add: it
  // leaves only row maxima of -inf, which the reduce skips, instead of
  // loading Q and storing a zero accumulator at short contexts.
  if (split >= live_tiles && split + 1 != splits) {
    if (thread_index < M)
      partial[M * D + thread_index] = -INFINITY;
    return;
  }
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, TileK, false, true, false);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  auto q0 = qt.slice<TileK, M>(0, 0);
  auto pt = tensor(score_storage, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto p0 = pt.slice<TileK, M>(0, 0);
  // Slave stores V as [token][kv head][dimension]. Use the non-transposed
  // PV form also used by Splash dense_attention.metal for token-major V;
  // its draft kernel's transposed PV assumes a dimension-major V ring.
  auto first_v = tensor(values, dextents<int, 2>{D, int(capacity)},
                        array<int, 2>{int(value_stride), int(kv_stride)});
  auto first_v0 = first_v.slice<D, TileK>(0, 0);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, TileK, false, false, false);
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(first_v0), float>();
  for (ushort i = 0; i < running.get_capacity(); ++i)
    running[i] = 0.0f;
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint tile = split; tile < live_tiles; tile += splits) {
    uint slot = (tile < wrapped ? tile : resume + tile - wrapped) * N;
    auto kt =
        tensor(keys, dextents<int, 2>{D, int(capacity)}, array<int, 2>{1, int(kv_stride)});
    auto k0 = kt.slice<TileK, N>(0, slot);
    auto scores =
        qk.template get_destination_cooperative_tensor<decltype(q0),
                                                       decltype(k0), float>();
    for (ushort i = 0; i < scores.get_capacity(); ++i)
      scores[i] = 0.0f;
    for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
      auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
      auto ks = kt.slice<TileK, N>(chunk * TileK, slot);
      auto partial_scores = qk.template get_destination_cooperative_tensor<
          decltype(qs), decltype(ks), float>();
      qk.run(qs, ks, partial_scores);
      for (ushort i = 0; i < scores.get_capacity(); ++i) {
        scores[i] += partial_scores[i];
      }
    }
    scores.store(pt.slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort batch = 0; batch < M; batch += 8) {
      ushort matrix_row = batch + simd_group;
      uint proposal_row = matrix_row % Rows;
      uint query_position = cache_length + proposal_row;
      uint row_start =
          query_position >= Window - 1 ? query_position - (Window - 1) : 0;
      uint hidden_prefix = row_start - common_start;
      float local_scores[4];
      float tile_max = -INFINITY;
      for (ushort i = 0; i < 4; ++i) {
        uint column = lane + i * 32;
        uint key = slot + column;
        uint logical_key = key >= physical_start
                               ? key - physical_start
                               : key + capacity - physical_start;
        bool valid = key < capacity && logical_key < old_count && logical_key >= hidden_prefix;
        float score = score_storage[matrix_row * N + column] * 0.08838834765f;
        local_scores[i] = valid ? score : -INFINITY;
        tile_max = max(tile_max, local_scores[i]);
      }
      tile_max = simd_max(tile_max);
      float next_max = max(row_max[matrix_row], tile_max);
      // A row with no visible key so far keeps its running state instead of
      // scaling it by exp(-inf - -inf).
      bool empty = next_max == -INFINITY;
      float scale = empty ? 1.0f : fast::exp(row_max[matrix_row] - next_max);
      float tile_sum = 0.0f;
      for (ushort i = 0; i < 4; ++i) {
        local_scores[i] = empty ? 0.0f : fast::exp(local_scores[i] - next_max);
        tile_sum += local_scores[i];
      }
      tile_sum = simd_sum(tile_sum);
      if (lane == 0) {
        previous_scale[matrix_row] = scale;
        row_sum[matrix_row] = row_sum[matrix_row] * scale + tile_sum;
        row_max[matrix_row] = next_max;
      }
      for (ushort i = 0; i < 4; ++i) {
        uint column = lane + i * 32;
        score_storage[matrix_row * N + column] = local_scores[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto vt = tensor(values, dextents<int, 2>{D, int(capacity)},
                     array<int, 2>{int(value_stride), int(kv_stride)});
    auto v0 = vt.slice<D, TileK>(0, slot);
    auto partial_output =
        pv.template get_destination_cooperative_tensor<decltype(p0),
                                                       decltype(v0), float>();
    for (ushort i = 0; i < partial_output.get_capacity(); ++i) {
      partial_output[i] = 0.0f;
    }
    for (ushort chunk = 0; chunk < N / TileK; ++chunk) {
      auto ps = pt.slice<TileK, M>(chunk * TileK, 0);
      auto vs = vt.slice<D, TileK>(0, slot + chunk * TileK);
      auto partial_values = pv.template get_destination_cooperative_tensor<
          decltype(ps), decltype(vs), float>();
      pv.run(ps, vs, partial_values);
      for (ushort i = 0; i < partial_output.get_capacity(); ++i) {
        partial_output[i] += partial_values[i];
      }
    }
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      auto index = running.get_multidimensional_index(i);
      running[i] = running[i] * previous_scale[index[1]] + partial_output[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (split + 1 == splits) {
    // Persistent query K/V contains exactly eight rows.  The K=16 padding
    // required by the MPP value product exists only in threadgroup memory.
    constexpr ushort CurrentN = Rows;
    constexpr ushort CurrentValueTile = 16;
    threadgroup float *current_raw_scores =
        score_storage + M * CurrentValueTile;
    threadgroup bfloat *current_values =
        reinterpret_cast<threadgroup bfloat *>(
            score_storage + M * CurrentValueTile + M * CurrentN);
    auto current_scores =
        tensor(current_raw_scores, dextents<int, 2>{CurrentN, M},
               array<int, 2>{1, CurrentN});
    constexpr auto current_qk_descriptor =
        matmul2d_descriptor(M, CurrentN, TileK, false, true, false);
    matmul2d<current_qk_descriptor, execution_simdgroups<8>> current_qk;
    auto current_kt = tensor(query_keys, dextents<int, 2>{D, CurrentN},
                             array<int, 2>{1, D});
    auto current_k0 = current_kt.slice<TileK, CurrentN>(0, 0);
    auto current = current_qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(current_k0), float>();
    for (ushort i = 0; i < current.get_capacity(); ++i)
      current[i] = 0.0f;
    for (ushort chunk = 0; chunk < D / TileK; ++chunk) {
      auto qs = qt.slice<TileK, M>(chunk * TileK, 0);
      auto ks = current_kt.slice<TileK, CurrentN>(chunk * TileK, 0);
      auto partial_scores =
          current_qk.template get_destination_cooperative_tensor<
              decltype(qs), decltype(ks), float>();
      current_qk.run(qs, ks, partial_scores);
      for (ushort i = 0; i < current.get_capacity(); ++i) {
        current[i] += partial_scores[i];
      }
    }
    current.store(current_scores.slice<CurrentN, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort batch = 0; batch < M; batch += 8) {
      ushort matrix_row = batch + simd_group;
      const bool visible =
          lane < CurrentN && (!Causal || lane <= matrix_row % Rows);
      float score = visible
                        ? current_raw_scores[matrix_row * CurrentN + lane] *
                              0.08838834765f
                        : -INFINITY;
      float tile_max = simd_max(score);
      float next_max = max(row_max[matrix_row], tile_max);
      float scale = fast::exp(row_max[matrix_row] - next_max);
      float probability = fast::exp(score - next_max);
      float tile_sum = simd_sum(probability);
      if (lane == 0) {
        previous_scale[matrix_row] = scale;
        row_sum[matrix_row] = row_sum[matrix_row] * scale + tile_sum;
        row_max[matrix_row] = next_max;
      }
      if (lane < CurrentValueTile) {
        score_storage[matrix_row * CurrentValueTile + lane] =
            lane < CurrentN ? probability : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto current_probabilities =
        tensor(score_storage, dextents<int, 2>{CurrentValueTile, M},
               array<int, 2>{1, CurrentValueTile});
    auto current_p0 = current_probabilities.slice<CurrentValueTile, M>(0, 0);
    for (uint index = thread_index; index < D * CurrentValueTile;
         index += 256) {
      uint dimension = index / CurrentValueTile;
      uint token = index % CurrentValueTile;
      current_values[index] = token < CurrentN
                                  ? query_values[dimension * CurrentN + token]
                                  : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto current_vt =
        tensor(current_values, dextents<int, 2>{CurrentValueTile, D},
               array<int, 2>{1, int(CurrentValueTile)});
    auto current_v0 = current_vt.slice<CurrentValueTile, D>(0, 0);
    constexpr auto current_pv_descriptor =
        matmul2d_descriptor(M, D, CurrentValueTile, false, true, false);
    matmul2d<current_pv_descriptor, execution_simdgroups<8>> current_pv;
    auto current_output =
        current_pv.template get_destination_cooperative_tensor<
            decltype(current_p0), decltype(current_v0), float>();
    current_pv.run(current_p0, current_v0, current_output);
    for (ushort i = 0; i < running.get_capacity(); ++i) {
      auto index = running.get_multidimensional_index(i);
      running[i] = running[i] * previous_scale[index[1]] + current_output[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto accumulator =
      tensor(partial, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  running.store(accumulator.slice<D, M>(0, 0));
  if (thread_index < M) {
    partial[M * D + thread_index] = row_max[thread_index];
    partial[M * D + M + thread_index] = row_sum[thread_index];
  }
}

template <uint QHeads>
inline void sm_df_ring_reduce(device const float *partials,
                                         device float *output, uint query_group, uint splits,
                                         uint thread_index) {
  constexpr uint M = SPLASH_DRAFT_ATTENTION_ROWS, D = SPLASH_DRAFT_HEAD_DIMENSION,
                 Rows = SPLASH_DRAFT_QUERY_ROWS, Stride = M * D + 2 * M;
  constexpr uint Chunk = D / 8;
  uint row = thread_index / 8;
  uint dim = (thread_index % 8) * Chunk;
  float maximum = -INFINITY;
  for (uint split = 0; split < splits; ++split)
    maximum = max(maximum, partials[split * Stride + M * D + row]);
  float total = 0.0f;
  float accumulated[Chunk];
  for (uint i = 0; i < Chunk; ++i)
    accumulated[i] = 0.0f;
  for (uint split = 0; split < splits; ++split) {
    device const float *partial = partials + split * Stride;
    float split_max = partial[M * D + row];
    // A split with no visible key contributes nothing rather than
    // exp(-inf - max) times an all-zero accumulator.
    if (split_max == -INFINITY)
      continue;
    float scale = fast::exp(split_max - maximum);
    total += scale * partial[M * D + M + row];
    for (uint i = 0; i < Chunk; ++i)
      accumulated[i] += scale * partial[row * D + dim + i];
  }
  uint proposal_row = row % Rows;
  uint query_head = query_group * (M / Rows) + row / Rows;
  device float *destination =
      output + (proposal_row * QHeads + query_head) * D + dim;
  for (uint i = 0; i < Chunk; ++i)
    destination[i] = accumulated[i] / total;
}

// a: ring capacity, token stride, value dimension stride, byte offsets of
// queries/current keys/current values/partials within the output allocation.
kernel void sm_dflash_ring_pack(device float *workspace [[buffer(0)]],
                                device const float *q [[buffer(1)]],
                                device const float *k [[buffer(2)]],
                                device const float *v [[buffer(3)]],
                                constant uint *a [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
    device uchar *bytes = reinterpret_cast<device uchar *>(workspace);
    device bfloat *queries = reinterpret_cast<device bfloat *>(bytes + a[3]);
    device bfloat *keys = reinterpret_cast<device bfloat *>(bytes + a[4]);
    device bfloat *values = reinterpret_cast<device bfloat *>(bytes + a[5]);
    if (i < 8 * 16 * 128) {
        const uint row = i / (16 * 128), head = (i / 128) % 16, dim = i % 128;
        queries[(head * 8 + row) * 128 + dim] = bfloat(q[i]);
    }
    if (i < 8 * 2 * 128) {
        const uint row = i / (2 * 128), head = (i / 128) % 2, dim = i % 128;
        keys[(head * 8 + row) * 128 + dim] = bfloat(k[i]);
        values[(head * 128 + dim) * 8 + row] = bfloat(v[row * a[7] + head * 128 + dim]);
    }
}

kernel void sm_dflash_ring_split(device float *workspace [[buffer(0)]],
                                 device half *keys [[buffer(1)]],
                                 device half *values [[buffer(2)]],
                                 device const int *position [[buffer(3)]],
                                 constant uint *a [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    device uchar *bytes = reinterpret_cast<device uchar *>(workspace);
    device bfloat *q = reinterpret_cast<device bfloat *>(bytes + a[3]);
    device bfloat *k = reinterpret_cast<device bfloat *>(bytes + a[4]);
    device bfloat *v = reinterpret_cast<device bfloat *>(bytes + a[5]);
    device float *partial = reinterpret_cast<device float *>(bytes + a[6]);
    threadgroup float scratch[32 * 128 + 3 * 32];
    const uint kv = group.x / 2;
    sm_df_ring_split<true>(q + group.x * 32 * 128, keys + kv * 128, values + kv * 128,
                          k + kv * 8 * 128, v + kv * 8 * 128,
                          partial + (group.x * 4 + group.y) * (32 * 128 + 2 * 32),
                          a[1], a[2], a[0], uint(position[0]), group.y, 4,
                          scratch, scratch + 32 * 128, scratch + 32 * 128 + 32,
                          scratch + 32 * 128 + 64, tid, lane, sg);
}

kernel void sm_dflash_ring_reduce(device float *workspace [[buffer(0)]],
                                  constant uint *a [[buffer(1)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    device float *partial = reinterpret_cast<device float *>(reinterpret_cast<device uchar *>(workspace) + a[6]);
    sm_df_ring_reduce<16>(partial + group * 4 * (32 * 128 + 2 * 32), workspace, group, 4, tid);
}

#undef SPLASH_DRAFT_QUERY_ROWS
#undef SPLASH_DRAFT_SLIDING_WINDOW
#undef SPLASH_DRAFT_ATTENTION_ROWS
#undef SPLASH_DRAFT_HEAD_DIMENSION
