// Adapted from Splash (Apache-2.0); see src/graph/splash/ORIGIN.md and LICENSE.
// ABI is prepended by cmake/metal.cmake.
inline bool stop_token(constant uint *stop_tokens, uint token) {
  bool stop = false;
  for (uint place = 0; place < SPLASH_STOP_TOKENS; ++place)
    stop |= token == stop_tokens[place];
  return stop && token != SPLASH_NO_TOKEN;
}

inline bool top_beats(float value, uint token, float other, uint other_token) {
  return value > other || (value == other && token < other_token);
}

// Register-resident sorted top-16 insert for an entry the caller has already
// checked against the last slot; the unrolled shift keeps every index static.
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

// Pops the head of a register-resident sorted list of Count entries.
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

// The simdgroup's best list head: (value desc, id asc), so ties and the
// empty sentinel (-inf, ~0u) resolve the same way everywhere.
inline void simd_best_head(float value, uint token, thread float &best,
                           thread uint &best_token) {
  best = simd_max(value);
  best_token = simd_min(value == best ? token : 0xffffffffu);
}

// One of a proposal row's `shards` shards (SelectorBatchParams). Threads
// stream their share of the shard in 16-byte vectors and keep the chunk in
// registers. Each simdgroup then finds the 16th largest of its threads'
// maxima by rank, 32 shuffles a thread and no barrier: at least sixteen of
// the shard's tokens are that large, so nothing below it, nor below the
// largest such bound of an earlier chunk, can be in the shard's top-16, and
// the exact sorted insert only runs for the few survivors. The group then
// pops its best sixteen in rank order. The (value desc, id asc) order is
// total, so the partial is the same set in the same order whatever the
// thread partition; it ranks the row's columns and writes their tokens
// (SelectorBatchParams), whose order is theirs.
kernel void draft_select_top16_sharded(
    device const float *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_values [[buffer(2)]],
    constant SelectorBatchParams &params [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = SPLASH_DRAFT_QUERY_ROWS;
  constexpr uint Positions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  constexpr uint K = SPLASH_DRAFT_CANDIDATES;
  constexpr uint VectorTokens = 4, ChunkVectors = 16;
  // The row's token columns, the first `columns` of its `stride`: a padded
  // head's columns past them are never read.
  const uint vocabulary = params.columns;
  const uint shards = params.shards;
  uint batch = group / (Positions * shards);
  uint local = group % (Positions * shards);
  uint position = local / shards;
  uint shard = local % shards;
  ulong row_start = (ulong(batch) * Positions + position) * params.stride;
  uint shard_tokens = (vocabulary + shards - 1) / shards;
  uint begin = min(shard * shard_tokens, vocabulary);
  uint end = min(begin + shard_tokens, vocabulary);
  // Vector loads require 16-byte alignment. Handle the shard's unaligned head
  // and tail with scalar inserts; the logits binding must also be aligned.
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
    // The simdgroup's 16th largest thread maximum: the least of the maxima
    // that fewer than sixteen of its others exceed (-infinity, no bound,
    // while fewer than sixteen of its threads hold a token).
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

  // Sixteen rounds pop the group-wide best head; the simdgroup bests
  // alternate between two slots so one barrier per round suffices.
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
      // The empty sentinel stays one.
      partial_ids[group * K + rank] = best_id < params.leading || best_id == 0xffffffffu
                                          ? best_id
                                          : best_id - params.leading + params.trailing;
      partial_values[group * K + rank] = best;
    }
    if (head_value == best && head_id == best_id)
      top_pop<K>(values, ids);
  }
}

// Merges the `shards` shard partials of one row (a power of two, 2 to
// SPLASH_DRAFT_SAMPLING_MOST_SHARDS) into the simdgroup's lanes: each lane
// holds shards / 2 consecutive entries of one shard's sorted list, the rest
// of its registers the empty sentinel, and sixteen rounds pop the
// simdgroup-wide best into rank order, lane `rank` keeping it.
inline void top16_merge_shards(device const uint *partial_ids,
                               device const float *partial_values,
                               uint row, uint shards, uint lane,
                               thread float &value, thread uint &token) {
  constexpr uint K = SPLASH_DRAFT_CANDIDATES;
  constexpr uint MostEntries = SPLASH_DRAFT_SAMPLING_MOST_SHARDS * K / 32;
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

// One group per proposal row. Simdgroup 0 merges its candidates and unary
// scores; simdgroup 1 merges the preceding row (the anchor for row 0). The
// remaining simdgroups score the 16 x 16 predecessor/candidate edge table in
// fixed per-lane reduction order. The table follows room for the most shards'
// partials in partial-values scratch (SelectorBatchParams).
kernel void draft_select_edges(
    device const uint *partial_ids [[buffer(0)]],
    device float *partial_values [[buffer(1)]],
    device uint *candidates [[buffer(2)]],
    device float *unary [[buffer(3)]],
    device const float *hidden [[buffer(4)]],
    device const bfloat *predecessor_codebook [[buffer(5)]],
    device const bfloat *successor_codebook [[buffer(6)]],
    constant SelectorBatchParams &params [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = SPLASH_DRAFT_QUERY_ROWS;
  constexpr uint Positions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  constexpr uint MostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
  constexpr uint Candidates = SPLASH_DRAFT_CANDIDATES;
  constexpr uint Rank = SPLASH_DRAFT_SELECTOR_RANK;
  uint batch = row / Positions;
  uint position = row % Positions;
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
    uint token = params.anchor[batch];
    if (position > 0) {
      float value;
      top16_merge_shards(partial_ids, partial_values, row - 1, params.shards, lane, value, token);
    }
    if (lane < Candidates)
      predecessors[lane] = token;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // One task is one predecessor and eight of the sixteen candidates, so a
  // simdgroup issues all its codebook loads at once instead of one cold row
  // per edge.
  constexpr uint TaskCandidates = 8, Dims = Rank / 32;
  uint tasks = (position > 0 ? Candidates : 1) * (Candidates / TaskCandidates);
  device float *table = partial_values +
                        ulong(params.lanes) * Positions * MostShards * Candidates +
                        ulong(row) * Candidates * Candidates;
  device const float *row_hidden =
      hidden + (ulong(batch) * Positions + position) * Rank;
  for (uint task = simd_group; task < tasks; task += threads / 32) {
    uint predecessor_index = task / (Candidates / TaskCandidates);
    uint first_candidate =
        task % (Candidates / TaskCandidates) * TaskCandidates;
    // Ids are produced by the top-k selection and are always in range; the
    // clamp only keeps a corrupted id inside the codebooks.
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

// The best-first tree of draft_select_tree (DraftTreeParams). An entry is a
// step the tree may take, from its parent row to a token one deeper, which
// grows the tree in the order of its score, the estimate of the path it ends,
// the earlier entry first among equal ones.
constant constexpr uint kTreeChildren = SPLASH_TREE_CHILDREN;
// A lane's rows, a verify block's at most, each a bit of its descendants'
// ancestors masks (SplashTreeRow).
constant constexpr uint kTreeRows = SPLASH_TARGET_VERIFY_ROWS;
static_assert(kTreeRows <= 32, "a lane's rows fit its ancestors' masks");
// An entry's info word: whether its token is a host chain's, its parent row,
// its proposal position (its depth less one) and its candidate's index.
constant constexpr uint kTreeChain = 1u << 31;
// A row, the anchor among them, pushes its draft children once, as a draft
// step makes it or joins it where a chain token made it, and one chain
// entry, so no more entries than these are ever pushed.
constant constexpr uint kTreeEntries = kTreeRows * (kTreeChildren + 1);
constant constexpr uchar kNoCandidate = 0xff;
// The token of a row's host chain child where it has none.
constant constexpr uint kNoChainToken = 0xffffffffu;

// A lane's draft candidates at each proposal position, the probability of
// each after each predecessor candidate (the anchor for position 0) and the
// predecessor's kTreeChildren most likely.
struct TreeLattice {
  uint ids[SPLASH_DRAFT_PROPOSAL_TOKENS][SPLASH_DRAFT_CANDIDATES];
  float probability[SPLASH_DRAFT_PROPOSAL_TOKENS][SPLASH_DRAFT_CANDIDATES]
                   [SPLASH_DRAFT_CANDIDATES];
  uchar likeliest[SPLASH_DRAFT_PROPOSAL_TOKENS][SPLASH_DRAFT_CANDIDATES]
                 [kTreeChildren];
};

// The tree's entries in the order pushed. A taken entry's score is
// -infinity: every open one's, an estimate, is at least 0.
struct TreeEntries {
  float score[kTreeEntries];
  uint info[kTreeEntries];
  uint size;
  uint open;
};

// A lane's tree as it grows: its rows' tokens, ancestors' masks, parents,
// depths, whether each lies on its host chain's path (its tokens from the
// anchor are the chain's first ones), draft probabilities, estimates, caps
// and keys, and of each row the children its draft drew (their candidate
// indices, in order; kNoCandidate past them) with each one's cap, and its
// next position's probabilities (DraftTreeParams).
struct TreeRows {
  uint token[kTreeRows];
  uint ancestors[kTreeRows];
  ushort parent[kTreeRows];
  ushort depth[kTreeRows];
  bool on_chain[kTreeRows];
  float q[kTreeRows];
  float estimate[kTreeRows];
  float cap[kTreeRows];
  ulong key[kTreeRows];
  uchar draw[kTreeRows][kTreeChildren];
  float left[kTreeRows][kTreeChildren];
  float next[kTreeRows][SPLASH_DRAFT_CANDIDATES];
  uint made;
};

// A new row's record of its children: none yet. The growing simdgroup's lane
// i clears its entries (draft_select_tree).
inline void tree_row_clear(threadgroup TreeRows &rows, uint row, uint simd_lane) {
  if (simd_lane < kTreeChildren)
    rows.draw[row][simd_lane] = kNoCandidate;
  if (simd_lane < SPLASH_DRAFT_CANDIDATES)
    rows.next[row][simd_lane] = 0.0f;
}

// Lane 0 of the growing simdgroup appends an entry.
inline void tree_push(threadgroup TreeEntries &entries, float score, uint info) {
  const uint at = entries.size++;
  entries.score[at] = score;
  entries.info[at] = info;
  ++entries.open;
}

// The open entry the tree takes next, every lane of the growing simdgroup
// alike: the largest score, the earliest pushed among equal ones. Lane i
// looks at entries i, i + 32 and i + 64.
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

// The estimate of lane l's draft step of probability q at proposal position
// p (DraftTreeParams), q kept off 0 and 1 for its logit.
inline float tree_draft_estimate(constant DraftTreeParams &params, uint lane,
                                 float q, uint position) {
  q = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
  const float z = params.slope[lane] * log(q / (1.0f - q)) +
                  params.intercept[lane][position];
  return 1.0f / (1.0f + exp(-z));
}

// A host chain token's agreement with the draft at its depth (0-based):
// the draft's most likely candidate there, another of its candidates, none,
// or past its positions.
inline uint tree_agreement(threadgroup TreeLattice &lattice, uint token,
                           uint depth) {
  if (depth >= SPLASH_DRAFT_PROPOSAL_TOKENS)
    return 3;
  if (token == lattice.ids[depth][0])
    return 0;
  for (uint i = 1; i < SPLASH_DRAFT_CANDIDATES; ++i)
    if (token == lattice.ids[depth][i])
      return 1;
  return 2;
}

// The rate of a lane's host chain token at depth `depth` (0-based), by its
// agreement with the draft there.
inline float tree_chain_rate(threadgroup TreeLattice &lattice,
                             device const uint *chain,
                             device const float *rates, uint depth) {
  return rates[depth * SPLASH_TREE_AGREEMENTS +
               tree_agreement(lattice, chain[depth], depth)];
}

// The splitmix64 finalizer.
inline ulong tree_hash(ulong value) {
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
  return value ^ (value >> 31);
}

// A row's key from its parent's and its token (DraftTreeParams).
inline ulong tree_key(ulong parent, uint token) {
  return tree_hash(parent + 0x9e3779b97f4a7c15ul * (ulong(token) + 1));
}

// The standard Gumbel of candidate token `token` under a row of key `key`:
// of a uniform from the top 23 bits k of a hash of the two, (k + 0.5) / 2^23,
// which fp32 holds exactly, inside (0, 1): with 24 bits the largest rounds to
// 1, a Gumbel of infinity.
inline float tree_gumbel(ulong key, uint token) {
  const ulong value = tree_hash(key ^ 0xd1b54a32d192ed03ul * (ulong(token) + 1));
  const float uniform = (float(value >> 41) + 0.5f) * 0x1p-23f;
  return -log(-log(uniform));
}

// A draft row's entries for its children at the next position, and its
// record of them (TreeRows): a greedy lane's most likely candidates, q at
// temperature 1; a sampled lane's draws without replacement from q_T,
// proportional to q^(1/T), its Gumbel-top-k with the row's key. q_T weighs
// each candidate against the most likely, exp((log q - log q_max) / T), so
// that its mass is at least 1 at any temperature, and the draws take its
// stored values, which the target's tests read: a candidate whose weight
// underflows is never drawn. The target selects one token after the row, so
// its children's estimates sum to at most its own: each child's own estimate
// is at most its cap, what the row's host chain child (`chain_token` at
// `chain_rate`; none at a rate of 0) and the children drawn before it left of
// 1 (DraftTreeParams), and the child is estimated at most as the one before
// it, so that the tree takes a row's children in the order drawn and a cycle
// verifies a first few of them. A drawn child of the chain's token is the
// chain's child: its cap is what the others left, and it takes the more of
// its own estimate and the chain's rate. The rate is the host's, from before
// any draw, so no row is admitted by its own draws. Before the chain's child
// counted, on Qwen3.6-35B-A3B's 31K-token code prompts at one and two lanes,
// a chain's first rows of rate 0.9 or more were estimated 0.983 and 0.984 and
// retained 0.954 and 0.985 of the time (108 and 328 rows), and the draft rows
// beside them were estimated 0.202 and 0.193 and retained 0.088 and 0.018 (34
// and 56 rows): the anchor's children summed to 1.14 to 1.16.
// One simdgroup expands the row: lane i takes candidate i, the scalars stay
// uniform across its lanes, and lane 0 alone writes the row's record and its
// entries (draft_select_tree).
inline void tree_expand(threadgroup TreeLattice &lattice,
                        threadgroup TreeEntries &entries, threadgroup TreeRows &rows,
                        constant DraftTreeParams &params, uint lane,
                        uint children, uint row, uint position,
                        uint predecessor, float score, uint chain_token,
                        float chain_rate, uint simd_lane) {
  constexpr uint Candidates = SPLASH_DRAFT_CANDIDATES;
  static_assert(Candidates <= 32, "a candidate a lane");
  threadgroup const float *q = lattice.probability[position][predecessor];
  const float temperature = params.temperature[lane];
  const bool candidate = simd_lane < Candidates;
  const float own_q = candidate ? q[simd_lane] : 0.0f;
  const float top = simd_max(own_q);
  const float weight = !candidate                                 ? 0.0f
                       : temperature == 0.0f || !(own_q > 0.0f) ? own_q
                                                                 : exp((log(own_q) - log(top)) / temperature);
  const float probability = weight / simd_sum(weight);
  if (candidate)
    rows.next[row][simd_lane] = probability;
  const float key = candidate && temperature > 0.0f && probability > 0.0f
                        ? log(probability) + tree_gumbel(rows.key[row], lattice.ids[position][simd_lane])
                        : -INFINITY;
  uint taken = 0;
  float bound = score, left = 1.0f - chain_rate, reserved = chain_rate;
  for (uint child = 0; child < children; ++child) {
    uint drawn = Candidates;
    if (temperature == 0.0f) {
      const uint likeliest = lattice.likeliest[position][predecessor][child];
      drawn = q[likeliest] > 0.0f ? likeliest : drawn;
    } else {
      // The largest key of the candidates not drawn yet, the lowest index
      // among equal ones.
      const float open = taken & (1u << simd_lane) ? -INFINITY : key;
      const float best = simd_max(open);
      drawn = best > -INFINITY ? simd_min(open == best ? simd_lane : Candidates) : Candidates;
    }
    if (drawn == Candidates)
      return;
    taken |= 1u << drawn;
    const bool joins_chain = lattice.ids[position][drawn] == chain_token;
    const float cap = joins_chain ? left + reserved : left;
    const float own = min(tree_draft_estimate(params, lane, simd_shuffle(probability, ushort(drawn)), position), cap);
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

// The cap of the step row `parent` drew to its candidate `index`
// (tree_expand).
inline float tree_cap(threadgroup TreeRows &rows, uint parent, uint index) {
  for (uint child = 0; child < kTreeChildren; ++child)
    if (rows.draw[parent][child] == index)
      return rows.left[parent][child];
  return 1.0f;
}

// One group per lane builds its tree (DraftTreeParams). Its threads first
// take, for every proposal position and predecessor candidate (the anchor
// for position 0), the probabilities of the position's candidates (the
// softmax at temperature 1 of their unary scores plus the edges from the
// predecessor, the table draft_select_edges left in the partial-values
// scratch, each sum softcapped where the draft takes its head's softcap) and
// the predecessor's most likely, the lowest index first among
// equal scores, as the chain walk chose; thread 0 then grows the tree. Rows
// are written in the order the tree takes them, lane l's from row l *
// SPLASH_TARGET_VERIFY_ROWS, so a row's parent comes before it and its
// estimate is at most its parent's; sizes holds each lane's rows. A row's
// draft probability (scores' x) is that of the draft step that made it, or
// joined it where a lookup chain's token made it, its token's among the
// candidates after its parent's; -1 for a chain row no draft step joined;
// its estimate is scores' y, and the cap of that draft step its caps entry
// (1 for a row it has no draft probability of). Of each row it also writes the candidate indices of the
// children it drew, in order (draws, kNoCandidate past them), and its next
// position's probabilities (next), which a sampled verify row's selection
// tests (decode_sample_vocabulary_draw).
kernel void draft_select_tree(
    device const uint *candidates [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *partial_values [[buffer(2)]],
    device const uint *chain_tokens [[buffer(3)]],
    device const float *chain_rates [[buffer(4)]],
    device uint *tokens [[buffer(5)]],
    device SplashTreeRow *tree [[buffer(6)]],
    device float2 *scores [[buffer(7)]],
    device uint *sizes [[buffer(8)]],
    device uchar *draws [[buffer(9)]],
    device float *next [[buffer(10)]],
    device float *caps [[buffer(11)]],
    constant DraftTreeParams &params [[buffer(12)]],
    uint lane [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Positions = SPLASH_DRAFT_PROPOSAL_TOKENS;
  constexpr uint MostShards = SPLASH_DRAFT_SAMPLING_MOST_SHARDS;
  constexpr uint Candidates = SPLASH_DRAFT_CANDIDATES;
  threadgroup TreeLattice lattice;
  threadgroup TreeEntries entries;
  threadgroup TreeRows rows;

  const ulong origin = ulong(lane) * Positions * Candidates;
  if (thread_index < Positions * Candidates) {
    const uint position = thread_index / Candidates;
    const uint predecessor = thread_index % Candidates;
    lattice.ids[position][predecessor] = candidates[origin + thread_index];
    // Position 0 follows the anchor alone.
    if (position > 0 || predecessor == 0) {
      device const float *edges =
          partial_values +
          ulong(params.lanes) * Positions * MostShards * Candidates +
          ((ulong(lane) * Positions + position) * Candidates + predecessor) *
              Candidates;
      // A softcapped head's draft takes the softcap on each sum, its tanh the
      // precise one, as the reference computes it, and a candidate of no
      // logit (-inf) stays none (DraftTreeParams).
      const float softcap = params.softcap;
      float score[Candidates];
      for (uint i = 0; i < Candidates; ++i) {
        const float sum = unary[origin + position * Candidates + i] + edges[i];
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

  constexpr uint Rows = SPLASH_TARGET_VERIFY_ROWS;
  static_assert(Rows <= 32, "a made row a lane");
  // The first simdgroup grows the tree: its lanes find the next entry
  // together (tree_next_entry) and take a candidate or a made row of each
  // step's work, and lane 0 alone writes the entries and a row's scalars,
  // each write seen by the others past the simdgroup barrier after it.
  if (simd_group == 0) {
    device const uint *chain =
        chain_tokens + ulong(lane) * SPLASH_TREE_CHAIN_TOKENS;
    device const float *rates = chain_rates + ulong(lane) *
                                                  SPLASH_TREE_CHAIN_TOKENS *
                                                  SPLASH_TREE_AGREEMENTS;
    const uint children = params.children[lane];
    const uint deepest = params.depth[lane], chained = params.chain[lane];
    if (simd_lane == 0) {
      entries.size = 0;
      entries.open = 0;
      rows.made = 1;
      rows.token[0] = params.anchor[lane];
      rows.ancestors[0] = 1;
      rows.parent[0] = SPLASH_TREE_ROOT;
      rows.depth[0] = 0;
      rows.on_chain[0] = true;
      rows.q[0] = 1.0f;
      rows.estimate[0] = 1.0f;
      rows.cap[0] = 1.0f;
      rows.key[0] = ulong(params.noise[lane][1]) << 32 | params.noise[lane][0];
    }
    tree_row_clear(rows, 0, simd_lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (deepest > 0) {
      const float rate =
          chained ? tree_chain_rate(lattice, chain, rates, 0) : 0.0f;
      tree_expand(lattice, entries, rows, params, lane, children, 0, 0, 0, 1.0f,
                  chained ? chain[0] : kNoChainToken, rate, simd_lane);
      if (chained && simd_lane == 0)
        tree_push(entries, rate, tree_info(true, 0, 0, 0));
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    // No more rows than the tokens a walk of the tree may retain.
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
      // A greedy lane takes no row of a stop token, which would add no token
      // (DraftTreeParams).
      const bool stop = stop_token(params.stop_tokens, token);
      if (stop && params.temperature[lane] == 0.0f)
        continue;
      // A token path the tree holds already gains no row: lane i looks at
      // made row i + 1.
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
          // A row a host chain token made is no draft step: its estimate is
          // the chain's, and it has no draft probability.
          rows.q[row] = from_chain ? -1.0f : rows.next[parent][index];
          rows.estimate[row] = score;
          rows.cap[row] = from_chain ? 1.0f : tree_cap(rows, parent, index);
          rows.key[row] = tree_key(rows.key[parent], token);
        }
        tree_row_clear(rows, row, simd_lane);
      } else if (!from_chain && rows.q[row] < 0.0f && simd_lane == 0) {
        // A draft step that joins a lookup chain's row labels the draft's
        // calibration like any draft row: such rows, which the draft's top
        // candidate often is, the target accepted 97-100% of the time in
        // decode traces (model::LookupAcceptance::kPrior), and the fit
        // without them learns from the draft's other rows alone.
        rows.q[row] = rows.next[parent][index];
        rows.cap[row] = tree_cap(rows, parent, index);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      // The row's children lie a step deeper, and none past a stop.
      if (stop || position + 1 >= deepest)
        continue;
      // A row on the chain's path has the chain's next token for a child.
      const bool chain_child = rows.on_chain[row] && position + 1 < chained;
      if (!from_chain && position + 1 < Positions)
        tree_expand(lattice, entries, rows, params, lane, children, row,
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
      sizes[lane] = rows.made;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < rows.made) {
    const ulong at = ulong(lane) * Rows + thread_index;
    tokens[at] = rows.token[thread_index];
    tree[at] = {rows.ancestors[thread_index], rows.parent[thread_index],
                rows.depth[thread_index]};
    scores[at] = float2(rows.q[thread_index], rows.estimate[thread_index]);
    caps[at] = rows.cap[thread_index];
    for (uint child = 0; child < kTreeChildren; ++child)
      draws[at * kTreeChildren + child] = rows.draw[thread_index][child];
    for (uint i = 0; i < Candidates; ++i)
      next[at * Candidates + i] = rows.next[thread_index][i];
  }
}

// One threadgroup lays out a decode cycle's rows (VerifyRowsParams) from the
// trees the selector grew, lane l's sizes[l] rows from row l *
// SPLASH_TARGET_VERIFY_ROWS of tree_tokens, trees and scores: each lane's
// rows, and its rows' tokens, tree rows and sources (the row of its lane's
// tree each is), packed in lane order, and after them the rows of no lane,
// each lane 0's anchor and no source (SPLASH_NO_TOKEN). A lane's rows are
// numbered in preorder, the earlier-taken (likelier) child first, so that
// the likeliest path of its tree lies on its first rows. Every candidate row
// ranks itself among the others in a thread of its own, the cap and floor
// walk the ranks in one thread, and each lane lays out its rows in one; one
// thread did all of it, 10 us at one lane and 60 at four on an M5 Pro.
kernel void draft_verify_rows(device const uint *tree_tokens [[buffer(0)]],
                              device const SplashTreeRow *trees [[buffer(1)]],
                              device const float2 *scores [[buffer(2)]],
                              device const uint *sizes [[buffer(3)]],
                              device uint *tokens [[buffer(4)]],
                              device SplashTreeRow *tree [[buffer(5)]],
                              device SplashLaneRows *lane_rows [[buffer(6)]],
                              device uint *sources [[buffer(7)]],
                              constant VerifyRowsParams &params [[buffer(8)]],
                              uint index [[thread_position_in_threadgroup]]) {
  constexpr uint Lanes = SPLASH_MAXIMUM_BATCH_WIDTH;
  constexpr uint Rows = SPLASH_TARGET_VERIFY_ROWS;
  constexpr uint Candidates = Lanes * (Rows - 1);
  static_assert(Candidates <= SPLASH_VERIFY_ROWS_THREADS && Lanes * Rows <= SPLASH_VERIFY_ROWS_THREADS,
                "a thread a candidate row and a step row");
  threadgroup uint first_candidate[Lanes + 1];
  threadgroup float estimate_of[Candidates];
  threadgroup float ranked[Candidates];
  threadgroup uint owner_of[Candidates];
  threadgroup uint rows[Lanes], first_row[Lanes + 1];
  // Every lane's rows past its anchor, lane by lane in tree order.
  if (index == 0) {
    first_candidate[0] = 0;
    for (uint lane = 0; lane < params.lanes; ++lane)
      first_candidate[lane + 1] = first_candidate[lane] + sizes[lane] - 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint count = first_candidate[params.lanes];
  uint own_lane = 0;
  if (index < count) {
    while (index >= first_candidate[own_lane + 1])
      ++own_lane;
    estimate_of[index] = scores[own_lane * Rows + 1 + index - first_candidate[own_lane]].y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Their order by estimate, an earlier one first among equal ones.
  if (index < count) {
    const float estimate = estimate_of[index];
    uint rank = 0;
    for (uint other = 0; other < count; ++other)
      rank += estimate_of[other] > estimate || (estimate_of[other] == estimate && other < index);
    ranked[rank] = estimate;
    owner_of[rank] = own_lane;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The best of them that the cycle's rows and the lanes' cap hold, none
  // below the floor: they fall, so the first below it ends them.
  if (index == 0) {
    for (uint lane = 0; lane < params.lanes; ++lane)
      rows[lane] = 1;
    uint taken = params.lanes;
    for (uint i = 0; i < count && taken < params.rows; ++i) {
      if (ranked[i] < params.floor)
        break;
      if (rows[owner_of[i]] == params.lane_cap)
        continue;
      ++rows[owner_of[i]];
      ++taken;
    }
    first_row[0] = 0;
    for (uint lane = 0; lane < params.lanes; ++lane)
      first_row[lane + 1] = first_row[lane] + rows[lane];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Preorder: a row's children follow it, each with its subtree, in the
  // order the tree took them. A thread a lane's row finds its place: the rows
  // before it are its ancestors and, below its deepest common ancestor with
  // another, the other's branch where that one's child of the ancestor was
  // taken first. A row's ancestors' mask holds it and every row on its path,
  // each taken after its parent, so the deepest common ancestor is the masks'
  // highest common row and a branch's child of it the branch's lowest row
  // past it.
  threadgroup uint placed[Lanes][Rows];
  const uint lane = index / Rows, row = index % Rows;
  const bool laid = lane < params.lanes && row < rows[lane];
  device const SplashTreeRow *lane_tree = trees + lane * Rows;
  const uint path = laid ? lane_tree[row].ancestors : 0u;
  if (laid) {
    uint place = 0;
    for (uint other = 0; other < rows[lane]; ++other) {
      const uint other_path = lane_tree[other].ancestors;
      if (other == row || other_path & (1u << row))
        continue;
      if (path & (1u << other)) {
        ++place;
        continue;
      }
      const uint common = 31u - clz(path & other_path);
      const uint below = ~((2u << common) - 1u);
      place += ctz(other_path & below) < ctz(path & below);
    }
    placed[lane][row] = place;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (laid) {
    const uint first = first_row[lane], at = placed[lane][row];
    uint ancestors = 0;
    for (uint bits = path; bits; bits &= bits - 1)
      ancestors |= 1u << placed[lane][ctz(bits)];
    const uint up = row ? placed[lane][lane_tree[row].parent] : uint(SPLASH_TREE_ROOT);
    tokens[first + at] = tree_tokens[lane * Rows + row];
    tree[first + at] = {ancestors, ushort(up), ushort(popcount(path) - 1)};
    sources[first + at] = row;
    if (!row)
      lane_rows[lane] = {first, rows[lane]};
  }
  // The rows of no lane (VerifyRowsParams), which the embedding gathers by
  // their token, on no path and of no parent: none of an earlier cycle's.
  if (index >= first_row[params.lanes] && index < params.rows) {
    tokens[index] = tree_tokens[0];
    tree[index] = {0u, ushort(SPLASH_TREE_ROOT), ushort(0)};
    sources[index] = SPLASH_NO_TOKEN;
  }
}


// Slave's contiguous KV stores use physical row addresses. RoPE positions
// carry logical depth; the optional sparse mask is expressed in that depth.
kernel void sm_tree_mask(device half *out, device const int *positions,
    device const SplashTreeRow *tree, device const half *base,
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
// Each descriptor owns 256 disjoint columns of one state tensor. The
// selected rows are first read into registers before any compacting store.
// Fields occupy disjoint ranges of the shared state buffer; no cross-field
// synchronization or floating-point arithmetic is required.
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

// Historical complete pools are shared. Only pools completed on this node's
// branch are recomputed, with the same half storage/RMSNorm/RoPE as QSA's
// ordinary pool update. No speculative sibling enters persistent index state.
kernel void sm_tree_index_scores(device float *out, device const float *scores,
    device const float *query, device const float *current, device const half *ring,
    device const float *gamma, device const int *positions, device const SplashTreeRow *tree,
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
    device const SplashTreeRow *tree, constant uint *a, uint2 p [[thread_position_in_grid]]) {
    if(p.x>=a[0] || p.y>=a[1])return;
    int cell=selected[ulong(p.y)*a[0]+p.x],start=positions[0];
    if(cell>=start) {
        int depth=cell-start;cell=-1;
        uint bits=tree[p.y].ancestors;
        while(bits) {uint row=ctz(bits);bits&=bits-1;if(int(tree[row].depth)==depth){cell=start+int(row);break;}}
    }
    out[ulong(p.y)*a[0]+p.x]=cell;
}
