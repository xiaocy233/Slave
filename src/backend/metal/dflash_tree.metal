inline bool stop_token(constant uint *stop_tokens, uint token) {
  bool stop = false;
  for (uint place = 0; place < QWENEDGE_DFLASH_STOP_TOKENS; ++place)
    stop |= token == stop_tokens[place];
  return stop && token != QWENEDGE_DFLASH_NO_TOKEN;
}

inline bool top_beats(float value, uint token, float other, uint other_token) {
  return value > other || (value == other && token < other_token);
}

inline void top16_insert(thread float (&values)[16], thread uint (&ids)[16],
                         float value, uint token) {
#pragma clang loop unroll(full)
  for (uint slot = 15; slot > 0; --slot) {
    bool here = top_beats(value, token, values[slot], ids[slot]);
    bool above = top_beats(value, token, values[slot - 1], ids[slot - 1]);
    values[slot] = here ? (above ? values[slot - 1] : value) : values[slot];
    ids[slot] = here ? (above ? ids[slot - 1] : token) : ids[slot];
  }
  bool top = top_beats(value, token, values[0], ids[0]);
  values[0] = top ? value : values[0];
  ids[0] = top ? token : ids[0];
}

template <uint Count>
inline void top_pop(thread float (&values)[Count], thread uint (&ids)[Count]) {
#pragma clang loop unroll(full)
  for (uint slot = 0; slot + 1 < Count; ++slot) {
    values[slot] = values[slot + 1];
    ids[slot] = ids[slot + 1];
  }
  values[Count - 1] = -INFINITY;
  ids[Count - 1] = 0xffffffffu;
}

inline void simd_best_head(float value, uint token, thread float &best,
                           thread uint &best_token) {
  best = simd_max(value);
  best_token = simd_min(value == best ? token : 0xffffffffu);
}

kernel void draft_select_top16_sharded(
    device const float *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_values [[buffer(2)]],
    constant DFlashSelectorParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = QWENEDGE_DFLASH_CANDIDATES;
  constexpr uint VectorTokens = 4, ChunkVectors = 16;
  const uint vocabulary = params.columns;
  const uint shards = params.shards;
  uint position = group / shards;
  uint shard = group % shards;
  ulong row_start = ulong(position) * params.stride;
  uint shard_tokens = (vocabulary + shards - 1) / shards;
  uint begin = min(shard * shard_tokens, vocabulary);
  uint end = min(begin + shard_tokens, vocabulary);
  uint head = uint((VectorTokens - (row_start + begin) % VectorTokens) %
                   VectorTokens);
  head = min(head, end - begin);
  uint vectors = (end - begin - head) / VectorTokens;
  uint vector_begin = begin + head;
  uint tail_begin = vector_begin + vectors * VectorTokens;
  device const float *row = logits + row_start;
  device const float4 *vector_row =
      reinterpret_cast<device const float4 *>(row + vector_begin);

  float values[K];
  uint ids[K];
  for (uint i = 0; i < K; ++i) {
    values[i] = -INFINITY;
    ids[i] = 0xffffffffu;
  }
  if (thread_index < head) {
    uint token = begin + thread_index;
    float value = row[token];
    if (top_beats(value, token, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token);
  }
  if (thread_index < end - tail_begin) {
    uint token = tail_begin + thread_index;
    float value = row[token];
    if (top_beats(value, token, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token);
  }

  float threshold = -INFINITY;
  for (uint chunk = 0; chunk < vectors; chunk += 256 * ChunkVectors) {
    float4 loaded[ChunkVectors];
    float best = -INFINITY;
    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      loaded[i] = index < vectors ? vector_row[index] : float4(0.0f);
      if (index < vectors) {
        for (uint j = 0; j < VectorTokens; ++j)
          if (loaded[i][j] > best)
            best = loaded[i][j];
      }
    }
    uint above = 0;
    for (ushort other = 0; other < 32; ++other)
      above += simd_shuffle(best, other) > best ? 1u : 0u;
    threshold = max(threshold, simd_min(above < K ? best : INFINITY));

    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      if (index >= vectors)
        continue;
      uint token = vector_begin + index * VectorTokens;
      for (uint j = 0; j < VectorTokens; ++j) {
        float value = loaded[i][j];
        if (value >= threshold &&
            top_beats(value, token + j, values[K - 1], ids[K - 1]))
          top16_insert(values, ids, value, token + j);
      }
    }
  }

  threadgroup float round_values[2][8];
  threadgroup uint round_ids[2][8];
  for (uint rank = 0; rank < K; ++rank) {
    float head_value = values[0];
    uint head_id = ids[0];
    float simd_value;
    uint simd_id;
    simd_best_head(head_value, head_id, simd_value, simd_id);
    uint slot = rank & 1;
    if (lane == 0) {
      round_values[slot][simd_group] = simd_value;
      round_ids[slot][simd_group] = simd_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = round_values[slot][0];
    uint best_id = round_ids[slot][0];
    for (uint other = 1; other < 8; ++other) {
      float value = round_values[slot][other];
      uint token = round_ids[slot][other];
      if (top_beats(value, token, best, best_id)) {
        best = value;
        best_id = token;
      }
    }
    if (thread_index == rank) {
      partial_ids[group * K + rank] = best_id < params.leading || best_id == 0xffffffffu
                                          ? best_id
                                          : best_id - params.leading + params.trailing;
      partial_values[group * K + rank] = best;
    }
    if (head_value == best && head_id == best_id)
      top_pop<K>(values, ids);
  }
}

kernel void draft_select_top16_sharded_tiles(
    device const float *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_values [[buffer(2)]],
    constant DFlashSelectorParams &params [[buffer(3)]],
    device const int *tiles [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = QWENEDGE_DFLASH_CANDIDATES;
  constexpr uint VectorTokens = 4, ChunkVectors = 16;
  const uint vocabulary = params.columns;
  const uint shards = params.shards;
  uint position = group / shards;
  uint shard = group % shards;
  ulong row_start = ulong(position) * params.stride;
  uint shard_tokens = (vocabulary + shards - 1) / shards;
  uint begin = min(shard * shard_tokens, vocabulary);
  uint end = min(begin + shard_tokens, vocabulary);
  uint head = uint((VectorTokens - (row_start + begin) % VectorTokens) %
                   VectorTokens);
  head = min(head, end - begin);
  uint vectors = (end - begin - head) / VectorTokens;
  uint vector_begin = begin + head;
  uint tail_begin = vector_begin + vectors * VectorTokens;
  device const float *row = logits + row_start;
  device const float4 *vector_row =
      reinterpret_cast<device const float4 *>(row + vector_begin);

  float values[K];
  uint ids[K];
  for (uint i = 0; i < K; ++i) {
    values[i] = -INFINITY;
    ids[i] = 0xffffffffu;
  }
  if (thread_index < head) {
    uint token = begin + thread_index;
    float value = row[token];
    if (top_beats(value, token, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token);
  }
  if (thread_index < end - tail_begin) {
    uint token = tail_begin + thread_index;
    float value = row[token];
    if (top_beats(value, token, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token);
  }

  float threshold = -INFINITY;
  for (uint chunk = 0; chunk < vectors; chunk += 256 * ChunkVectors) {
    float4 loaded[ChunkVectors];
    float best = -INFINITY;
    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      loaded[i] = index < vectors ? vector_row[index] : float4(0.0f);
      if (index < vectors) {
        for (uint j = 0; j < VectorTokens; ++j)
          if (loaded[i][j] > best)
            best = loaded[i][j];
      }
    }
    uint above = 0;
    for (ushort other = 0; other < 32; ++other)
      above += simd_shuffle(best, other) > best ? 1u : 0u;
    threshold = max(threshold, simd_min(above < K ? best : INFINITY));

    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      if (index >= vectors)
        continue;
      uint token = vector_begin + index * VectorTokens;
      for (uint j = 0; j < VectorTokens; ++j) {
        float value = loaded[i][j];
        if (value >= threshold &&
            top_beats(value, token + j, values[K - 1], ids[K - 1]))
          top16_insert(values, ids, value, token + j);
      }
    }
  }

  threadgroup float round_values[2][8];
  threadgroup uint round_ids[2][8];
  for (uint rank = 0; rank < K; ++rank) {
    float head_value = values[0];
    uint head_id = ids[0];
    float simd_value;
    uint simd_id;
    simd_best_head(head_value, head_id, simd_value, simd_id);
    uint slot = rank & 1;
    if (lane == 0) {
      round_values[slot][simd_group] = simd_value;
      round_ids[slot][simd_group] = simd_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = round_values[slot][0];
    uint best_id = round_ids[slot][0];
    for (uint other = 1; other < 8; ++other) {
      float value = round_values[slot][other];
      uint token = round_ids[slot][other];
      if (top_beats(value, token, best, best_id)) {
        best = value;
        best_id = token;
      }
    }
    if (thread_index == rank) {
      uint mapped = best_id;
      if (best_id != 0xffffffffu) {
        mapped = uint(tiles[best_id >> 8]) * 256u + (best_id & 255u);
      }
      partial_ids[group * K + rank] = mapped;
      partial_values[group * K + rank] = best;
    }
    if (head_value == best && head_id == best_id)
      top_pop<K>(values, ids);
  }
}

inline void top16_merge_shards(device const uint *partial_ids,
                               device const float *partial_values,
                               uint row, uint shards, uint lane,
                               thread float &value, thread uint &token) {
  constexpr uint K = QWENEDGE_DFLASH_CANDIDATES;
  constexpr uint MostEntries = QWENEDGE_DFLASH_MAX_SHARDS * K / 32;
  static_assert(K % MostEntries == 0, "a lane's entries are of one shard");
  const uint entries = shards * K / 32;
  const uint origin = row * shards * K + lane * entries;
  float values[MostEntries];
  uint ids[MostEntries];
  for (uint i = 0; i < MostEntries; ++i) {
    values[i] = i < entries ? partial_values[origin + i] : -INFINITY;
    ids[i] = i < entries ? partial_ids[origin + i] : 0xffffffffu;
  }
  value = -INFINITY;
  token = 0xffffffffu;
  for (uint rank = 0; rank < K; ++rank) {
    float best;
    uint best_id;
    simd_best_head(values[0], ids[0], best, best_id);
    if (lane == rank) {
      value = best;
      token = best_id;
    }
    if (values[0] == best && ids[0] == best_id)
      top_pop<MostEntries>(values, ids);
  }
}

kernel void draft_select_edges(
    device const uint *partial_ids [[buffer(0)]],
    device float *partial_values [[buffer(1)]],
    device uint *candidates [[buffer(2)]],
    device float *unary [[buffer(3)]],
    device const float *hidden [[buffer(4)]],
    device const bfloat *predecessor_codebook [[buffer(5)]],
    device const bfloat *successor_codebook [[buffer(6)]],
    constant DFlashSelectorParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Positions = QWENEDGE_DFLASH_PROPOSAL_TOKENS;
  constexpr uint MostShards = QWENEDGE_DFLASH_MAX_SHARDS;
  constexpr uint Candidates = QWENEDGE_DFLASH_CANDIDATES;
  constexpr uint Rank = QWENEDGE_DFLASH_SELECTOR_RANK;
  const uint position = row;
  threadgroup uint successors[Candidates];
  threadgroup uint predecessors[Candidates];
  if (simd_group == 0) {
    float value;
    uint token;
    top16_merge_shards(partial_ids, partial_values, row, params.shards, lane, value, token);
    if (lane < Candidates) {
      candidates[row * Candidates + lane] = token;
      unary[row * Candidates + lane] = value;
      successors[lane] = token;
    }
  } else if (simd_group == 1) {
    uint token = params.anchor;
    if (position > 0) {
      float value;
      top16_merge_shards(partial_ids, partial_values, row - 1, params.shards, lane, value, token);
    }
    if (lane < Candidates)
      predecessors[lane] = token;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint TaskCandidates = 8, Dims = Rank / 32;
  uint tasks = (position > 0 ? Candidates : 1) * (Candidates / TaskCandidates);
  device float *table = partial_values +
                        ulong(Positions) * MostShards * Candidates +
                        ulong(row) * Candidates * Candidates;
  device const float *row_hidden =
      hidden + ulong(position) * Rank;
  for (uint task = simd_group; task < tasks; task += threads / 32) {
    uint predecessor_index = task / (Candidates / TaskCandidates);
    uint first_candidate =
        task % (Candidates / TaskCandidates) * TaskCandidates;
    uint safe_predecessor =
        min(predecessors[predecessor_index], params.vocabulary - 1u);
    float context[Dims];
    float successor[TaskCandidates][Dims];
    for (uint i = 0; i < Dims; ++i) {
      uint dim = lane + i * 32;
      context[i] = float(predecessor_codebook[safe_predecessor * Rank + dim]) *
                   float(row_hidden[dim]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      uint safe_candidate =
          min(successors[first_candidate + j], params.vocabulary - 1u);
      for (uint i = 0; i < Dims; ++i)
        successor[j][i] =
            float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      float score = 0.0f;
      for (uint i = 0; i < Dims; ++i)
        score += context[i] * successor[j][i];
      score = simd_sum(score);
      if (lane == 0)
        table[predecessor_index * Candidates + first_candidate + j] = score;
    }
  }
}

constant constexpr uint kTreeChildren = QWENEDGE_DFLASH_TREE_CHILDREN;
constant constexpr uint kTreeRows = QWENEDGE_DFLASH_TARGET_VERIFY_ROWS;
static_assert(kTreeRows <= 32, "a lane's rows fit its ancestors' masks");
constant constexpr uint kTreeChain = 1u << 31;
constant constexpr uint kTreeEntries = kTreeRows * (kTreeChildren + 1);
constant constexpr uchar kNoCandidate = 0xff;
constant constexpr uint kNoChainToken = 0xffffffffu;

struct TreeLattice {
  uint ids[QWENEDGE_DFLASH_PROPOSAL_TOKENS][QWENEDGE_DFLASH_CANDIDATES];
  float probability[QWENEDGE_DFLASH_PROPOSAL_TOKENS][QWENEDGE_DFLASH_CANDIDATES]
                   [QWENEDGE_DFLASH_CANDIDATES];
  uchar likeliest[QWENEDGE_DFLASH_PROPOSAL_TOKENS][QWENEDGE_DFLASH_CANDIDATES]
                 [kTreeChildren];
};

struct TreeEntries {
  float score[kTreeEntries];
  uint info[kTreeEntries];
  uint size;
  uint open;
};

struct TreeRows {
  uint token[kTreeRows];
  uint ancestors[kTreeRows];
  ushort parent[kTreeRows];
  ushort depth[kTreeRows];
  bool on_chain[kTreeRows];
  float q[kTreeRows];
  float estimate[kTreeRows];
  float cap[kTreeRows];
  uchar draw[kTreeRows][kTreeChildren];
  float left[kTreeRows][kTreeChildren];
  float next[kTreeRows][QWENEDGE_DFLASH_CANDIDATES];
  uint made;
};

inline void tree_row_clear(threadgroup TreeRows &rows, uint row, uint simd_lane) {
  if (simd_lane < kTreeChildren)
    rows.draw[row][simd_lane] = kNoCandidate;
  if (simd_lane < QWENEDGE_DFLASH_CANDIDATES)
    rows.next[row][simd_lane] = 0.0f;
}

inline void tree_push(threadgroup TreeEntries &entries, float score, uint info) {
  const uint at = entries.size++;
  entries.score[at] = score;
  entries.info[at] = info;
  ++entries.open;
}

inline uint tree_next_entry(threadgroup TreeEntries &entries, uint simd_lane) {
  float best = -INFINITY;
  uint at = kTreeEntries;
  for (uint entry = simd_lane; entry < entries.size; entry += 32)
    if (entries.score[entry] > best) {
      best = entries.score[entry];
      at = entry;
    }
  const float top = simd_max(best);
  return simd_min(best == top ? at : kTreeEntries);
}

inline uint tree_info(bool chain, uint parent, uint position, uint index) {
  return (chain ? kTreeChain : 0u) | parent << 16 | position << 8 | index;
}

inline float tree_draft_estimate(constant DFlashTreeParams &params,
                                 float q, uint position) {
  q = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
  const float z = params.slope * log(q / (1.0f - q)) +
                  params.intercept[position];
  return 1.0f / (1.0f + exp(-z));
}

inline uint tree_agreement(threadgroup TreeLattice &lattice, uint token,
                           uint depth) {
  if (depth >= QWENEDGE_DFLASH_PROPOSAL_TOKENS)
    return 3;
  if (token == lattice.ids[depth][0])
    return 0;
  for (uint i = 1; i < QWENEDGE_DFLASH_CANDIDATES; ++i)
    if (token == lattice.ids[depth][i])
      return 1;
  return 2;
}

inline float tree_chain_rate(threadgroup TreeLattice &lattice,
                             device const uint *chain,
                             device const float *rates, uint depth) {
  return rates[depth * QWENEDGE_DFLASH_TREE_AGREEMENTS +
               tree_agreement(lattice, chain[depth], depth)];
}

inline void tree_expand(threadgroup TreeLattice &lattice,
                        threadgroup TreeEntries &entries, threadgroup TreeRows &rows,
                        constant DFlashTreeParams &params,
                        uint children, uint row, uint position,
                        uint predecessor, float score, uint chain_token,
                        float chain_rate, uint simd_lane) {
  constexpr uint Candidates = QWENEDGE_DFLASH_CANDIDATES;
  static_assert(Candidates <= 32, "a candidate a lane");
  threadgroup const float *q = lattice.probability[position][predecessor];
  const bool candidate = simd_lane < Candidates;
  const float own_q = candidate ? q[simd_lane] : 0.0f;
  const float probability = own_q / simd_sum(own_q);
  if (candidate)
    rows.next[row][simd_lane] = probability;
  float bound = score, left = 1.0f - chain_rate, reserved = chain_rate;
  for (uint child = 0; child < children; ++child) {
    const uint drawn = lattice.likeliest[position][predecessor][child];
    if (!(q[drawn] > 0.0f))
      return;
    const bool joins_chain = lattice.ids[position][drawn] == chain_token;
    const float cap = joins_chain ? left + reserved : left;
    const float own = min(tree_draft_estimate(params, simd_shuffle(probability, ushort(drawn)), position), cap);
    left = joins_chain ? cap - max(own, reserved) : left - own;
    reserved = joins_chain ? 0.0f : reserved;
    bound = min(bound, score * own);
    if (simd_lane == 0) {
      rows.draw[row][child] = uchar(drawn);
      rows.left[row][child] = cap;
      tree_push(entries, bound, tree_info(false, row, position, drawn));
    }
  }
}

inline float tree_cap(threadgroup TreeRows &rows, uint parent, uint index) {
  for (uint child = 0; child < kTreeChildren; ++child)
    if (rows.draw[parent][child] == index)
      return rows.left[parent][child];
  return 1.0f;
}

kernel void draft_select_tree(
    device const uint *candidates [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *partial_values [[buffer(2)]],
    device const uint *chain_tokens [[buffer(3)]],
    device const float *chain_rates [[buffer(4)]],
    device uint *tokens [[buffer(5)]],
    device DFlashTreeRow *tree [[buffer(6)]],
    device float2 *scores [[buffer(7)]],
    device uint *sizes [[buffer(8)]],
    device float *caps [[buffer(9)]],
    constant DFlashTreeParams &params [[buffer(10)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Positions = QWENEDGE_DFLASH_PROPOSAL_TOKENS;
  constexpr uint MostShards = QWENEDGE_DFLASH_MAX_SHARDS;
  constexpr uint Candidates = QWENEDGE_DFLASH_CANDIDATES;
  threadgroup TreeLattice lattice;
  threadgroup TreeEntries entries;
  threadgroup TreeRows rows;

  if (thread_index < params.depth * Candidates) {
    const uint position = thread_index / Candidates;
    const uint predecessor = thread_index % Candidates;
    lattice.ids[position][predecessor] = candidates[thread_index];
    if (position > 0 || predecessor == 0) {
      device const float *edges =
          partial_values +
          ulong(Positions) * MostShards * Candidates +
          (ulong(position) * Candidates + predecessor) *
              Candidates;
      const float softcap = params.softcap;
      float score[Candidates];
      for (uint i = 0; i < Candidates; ++i) {
        const float sum = unary[position * Candidates + i] + edges[i];
        score[i] = softcap > 0.0f && sum > -INFINITY ? softcap * precise::tanh(sum / softcap) : sum;
      }
      float best = score[0];
      for (uint i = 1; i < Candidates; ++i)
        best = max(best, score[i]);
      float weight[Candidates];
      float mass = 0.0f;
      for (uint i = 0; i < Candidates; ++i) {
        weight[i] = exp(score[i] - best);
        mass += weight[i];
      }
      for (uint i = 0; i < Candidates; ++i)
        lattice.probability[position][predecessor][i] = weight[i] / mass;
      uint taken = 0;
      for (uint child = 0; child < kTreeChildren; ++child) {
        uint selected = Candidates;
        for (uint i = 0; i < Candidates; ++i)
          if (!(taken & (1u << i)) &&
              (selected == Candidates || score[i] > score[selected]))
            selected = i;
        taken |= 1u << selected;
        lattice.likeliest[position][predecessor][child] = uchar(selected);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint Rows = QWENEDGE_DFLASH_TARGET_VERIFY_ROWS;
  static_assert(Rows <= 32, "a made row a lane");
  if (simd_group == 0) {
    device const uint *chain = chain_tokens;
    device const float *rates = chain_rates;
    const uint children = params.children;
    const uint deepest = params.depth, chained = params.chain;
    if (simd_lane == 0) {
      entries.size = 0;
      entries.open = 0;
      rows.made = 1;
      rows.token[0] = params.anchor;
      rows.ancestors[0] = 1;
      rows.parent[0] = QWENEDGE_DFLASH_TREE_ROOT;
      rows.depth[0] = 0;
      rows.on_chain[0] = true;
      rows.q[0] = 1.0f;
      rows.estimate[0] = 1.0f;
      rows.cap[0] = 1.0f;
    }
    tree_row_clear(rows, 0, simd_lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (deepest > 0) {
      const float rate =
          chained ? tree_chain_rate(lattice, chain, rates, 0) : 0.0f;
      tree_expand(lattice, entries, rows, params, children, 0, 0, 0, 1.0f,
                  chained ? chain[0] : kNoChainToken, rate, simd_lane);
      if (chained && simd_lane == 0)
        tree_push(entries, rate, tree_info(true, 0, 0, 0));
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint most = min(Rows, deepest + 1);
    while (entries.open && rows.made < most) {
      const uint taken = tree_next_entry(entries, simd_lane);
      const float score = entries.score[taken];
      const uint info = entries.info[taken];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_lane == 0) {
        entries.score[taken] = -INFINITY;
        --entries.open;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const bool from_chain = (info & kTreeChain) != 0;
      const uint parent = (info >> 16) & 0x7fffu;
      const uint position = (info >> 8) & 0xffu, index = info & 0xffu;
      const uint token =
          from_chain ? chain[position] : lattice.ids[position][index];
      if (stop_token(params.stop_tokens, token))
        continue;
      const uint made = rows.made, other = simd_lane + 1;
      const uint same = simd_min(other < made && rows.parent[other] == parent && rows.token[other] == token
                                     ? other
                                     : Rows);
      uint row = same < Rows ? same : 0;
      if (!row) {
        row = made;
        if (simd_lane == 0) {
          rows.made = made + 1;
          rows.token[row] = token;
          rows.ancestors[row] = rows.ancestors[parent] | (1u << row);
          rows.parent[row] = ushort(parent);
          rows.depth[row] = ushort(position + 1);
          rows.on_chain[row] = rows.on_chain[parent] && position < chained &&
                               token == chain[position];
          rows.q[row] = from_chain ? -1.0f : rows.next[parent][index];
          rows.estimate[row] = score;
          rows.cap[row] = from_chain ? 1.0f : tree_cap(rows, parent, index);
        }
        tree_row_clear(rows, row, simd_lane);
      } else if (!from_chain && rows.q[row] < 0.0f && simd_lane == 0) {
        rows.q[row] = rows.next[parent][index];
        rows.cap[row] = tree_cap(rows, parent, index);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (position + 1 >= deepest)
        continue;
      const bool chain_child = rows.on_chain[row] && position + 1 < chained;
      if (!from_chain && position + 1 < Positions)
        tree_expand(lattice, entries, rows, params, children, row,
                    position + 1, index, score,
                    chain_child ? chain[position + 1] : kNoChainToken,
                    chain_child ? tree_chain_rate(lattice, chain, rates,
                                                  position + 1)
                                : 0.0f,
                    simd_lane);
      else if (from_chain && position + 1 < chained && simd_lane == 0)
        tree_push(entries,
                  score * tree_chain_rate(lattice, chain, rates, position + 1),
                  tree_info(true, row, position + 1, 0));
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lane == 0)
      sizes[0] = rows.made;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < rows.made) {
    const uint at = thread_index;
    tokens[at] = rows.token[thread_index];
    tree[at] = {rows.ancestors[thread_index], rows.parent[thread_index],
                rows.depth[thread_index]};
    scores[at] = float2(rows.q[thread_index], rows.estimate[thread_index]);
    caps[at] = rows.cap[thread_index];
  }
}

kernel void sm_tree_mask(device half *out, device const int *positions,
    device const DFlashTreeRow *tree, device const half *base,
    constant uint *a, uint2 p [[thread_position_in_grid]]) {
    if (p.x>=a[0] || p.y>=a[1]) return;
    int start=positions[0], logical=int(p.x);
    bool visible=logical<start;
    if (logical>=start) {
        uint row=p.x-uint(start);
        visible=row<a[1] && (tree[p.y].ancestors & (1u<<row));
        if(row<a[1]) logical=start+tree[row].depth;
    }
    visible=visible && (!a[2] || logical>positions[p.y]-int(a[2]));
    half sparse=(a[3] && visible) ? base[ulong(p.y)*a[0]+logical] : half(0);
    out[ulong(p.y)*a[0]+p.x]=visible ? sparse : half(-INFINITY);
}
template<typename T> inline void sm_tree_commit_rows(device T *data, device const int *control,
    thread const uint *a, uint col) {
    uint kind=a[0], width=a[1], physical=control[1], keep=control[2];
    if(col>=width) return;
    if(kind==2 || kind==4) {
        uint last=control[4+keep-1];
        data[col]=data[ulong(physical-1-last+(kind==4))*width+col];
        return;
    }
    ulong start=kind==1 ? ulong(control[0])*width :
                kind==3 ? ulong(a[2])+ulong(control[3])*a[3]*width : 0;
    T values[16];
    uint first=kind==3 ? 1u : 0u;
    for(uint j=first;j<keep;++j) values[j]=data[start+ulong(control[4+j])*width+col];
    for(uint j=first;j<keep;++j) data[start+ulong(j)*width+col]=values[j];
}
kernel void sm_tree_commit(device int *out, device uchar *data, device const int *control,
    constant uint *args, uint col [[thread_position_in_grid]]) {
    const uint a[]={args[0],args[1],args[2],args[3],args[4]};
    if(a[4]==2) sm_tree_commit_rows(data,control,a,col);
    else if(a[4]) sm_tree_commit_rows((device ushort*)data,control,a,col);
    else sm_tree_commit_rows((device uint*)data,control,a,col);
    if(col==0) *out=0;
}
kernel void sm_tree_commit_batch(device int *out,device uchar *storage,device const int *control,
    device const uint *descriptors,uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    device const uint*d=descriptors+ulong(group)*8;
    device uchar*data=storage+(ulong(d[1])<<32|d[0]);
    const uint a[]={d[2],d[3],d[4],d[5],d[6]};
    const uint col=d[7]+tid;
    if(a[4]==2)sm_tree_commit_rows(data,control,a,col);
    else if(a[4])sm_tree_commit_rows((device ushort*)data,control,a,col);
    else sm_tree_commit_rows((device uint*)data,control,a,col);
    if(group==0&&tid==0)*out=0;
}

kernel void sm_tree_index_scores(device float *out, device const float *scores,
    device const float *query, device const float *current, device const half *ring,
    device const float *gamma, device const int *positions, device const DFlashTreeRow *tree,
    constant uint *a, uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint groups=a[0],heads=a[1],capacity=a[2],ratio=a[3],rot=a[4];
    for(uint col=tid;col<groups;col+=128) out[ulong(row)*groups+col]=scores[ulong(row)*groups+col];
    if(!tree[row].ancestors) return;
    int start=positions[0],first=start/int(ratio),end=(positions[row]+1)/int(ratio);
    threadgroup float sums[4],normed[128];
    for(int group=first;group<end && group<int(groups);++group) {
        float sum=0;
        for(uint j=0;j<ratio;++j) {
            int p=group*int(ratio)+int(j);
            if(p<start) sum+=float(ring[ulong(p%int(capacity))*128+tid]);
            else {
                uint bits=tree[row].ancestors;
                while(bits) {
                    uint node=ctz(bits);bits&=bits-1;
                    if(int(tree[node].depth)==p-start) {sum+=float(half(current[ulong(node)*a[9]+tid]));break;}
                }
            }
        }
        float value=sum/float(ratio),sq=simd_sum(value*value);
        if(lane==0) sums[sg]=sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0) {float total=simd_sum(lane<4?sums[lane]:0.f);if(lane==0)sums[0]=rsqrt(total/128.f+as_type<float>(a[5]));}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        value=value*sums[0]*gamma[tid];normed[tid]=value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint halfrot=rot/2;
        if(tid<rot) {
            uint index=tid%halfrot;
            float theta=float(group*int(ratio))*pow(as_type<float>(a[6]),float(index));
            float cs=cos(theta),sn=sin(theta);
            value=tid<halfrot ? value*cs-normed[tid+halfrot]*sn : normed[index]*sn+value*cs;
        }
        value=float(half(value));
        float total=0;
        for(uint h=0;h<heads;++h) {
            float part=simd_sum(value*query[ulong(row)*a[8]+h*a[7]+tid]);
            if(lane==0)sums[sg]=part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(sg==0) {float dot=simd_sum(lane<4?sums[lane]:0.f);if(lane==0)total+=max(dot,0.f);}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if(tid==0)out[ulong(row)*groups+group]=total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
kernel void sm_tree_cells(device int *out, device const int *selected, device const int *positions,
    device const DFlashTreeRow *tree, constant uint *a, uint2 p [[thread_position_in_grid]]) {
    if(p.x>=a[0] || p.y>=a[1])return;
    int cell=selected[ulong(p.y)*a[0]+p.x],start=positions[0];
    if(cell>=start) {
        int depth=cell-start;cell=-1;
        uint bits=tree[p.y].ancestors;
        while(bits) {uint row=ctz(bits);bits&=bits-1;if(int(tree[row].depth)==depth){cell=start+int(row);break;}}
    }
    out[ulong(p.y)*a[0]+p.x]=cell;
}
