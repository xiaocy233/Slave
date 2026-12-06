// Port of the original PokeMoE cpu_quant_blocks kernels. These consume the
// GGUF weight bytes directly, sharing activation loads between the two projections.
SLAVE_WIDE inline float half_to_float(uint16_t bits) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}
SLAVE_WIDE inline float raw_iq4_down(const block_iq4_xs *x, const block_q8_K *y) {
    const __m128i table = _mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    const __m512i lut = _mm512_broadcast_i32x4(table);
    const __m512i zeros = _mm512_setzero_si512();
    __m256 accum = _mm256_setzero_ps();
    for (int b = 0; b < 2; ++b) {
        __m512i isum = zeros;
        uint16_t sh = x[b].scales_h;
        for (int j = 0; j < 4; ++j) {
            const __m256i packed = _mm256_loadu_si256((const __m256i *)(x[b].qs + 32*j));
            const __m512i dup = _mm512_broadcast_i64x4(packed);
            const __m512i lanes = _mm512_shuffle_i64x2(dup,dup,_MM_SHUFFLE(1,1,0,0));
            const __m512i bits = _mm512_mask_blend_epi32(0xf0f0,lanes,_mm512_srli_epi16(lanes,4));
            const __m512i q4 = _mm512_shuffle_epi8(lut,_mm512_and_si512(bits,_mm512_set1_epi8(15)));
            const __m512i q8 = _mm512_loadu_si512(y[b].qs + 64*j);
            const __mmask64 negative = _mm512_movepi8_mask(q4);
            const __m512i sy = _mm512_mask_sub_epi8(q8,negative,zeros,q8);
            const __m512i dot4 = _mm512_dpbusd_epi32(zeros,_mm512_abs_epi8(q4),sy);
            const int low  = ((x[b].scales_l[j] & 15) | ((sh << 4) & 48)) - 32;
            const int high = ((x[b].scales_l[j] >> 4) | ((sh << 2) & 48)) - 32;
            sh >>= 4;
            const __m512i scale = _mm512_mask_set1_epi32(_mm512_set1_epi32(low),0xff00,high);
            isum = _mm512_add_epi32(isum,_mm512_mullo_epi32(dot4,scale));
        }
        const __m256i eight = _mm256_add_epi32(_mm512_castsi512_si256(isum),_mm512_extracti64x4_epi64(isum,1));
        const float scale = half_to_float(x[b].d)*y[b].d;
        accum = _mm256_fmadd_ps(_mm256_set1_ps(scale),_mm256_cvtepi32_ps(eight),accum);
    }
    __m128 total = _mm_add_ps(_mm256_extractf128_ps(accum,1),_mm256_castps256_ps128(accum));
    total = _mm_add_ps(total,_mm_movehl_ps(total,total));
    total = _mm_add_ss(total,_mm_movehdup_ps(total));
    return _mm_cvtss_f32(total);
}

struct Iq2Vector {
    __m512i magnitude, scales;
    __mmask64 signs;
};
SLAVE_WIDE inline Iq2Vector expert_iq2_decode(const block_iq2_s *w, int j) {
    const __m256i shift = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i scshift = _mm512_setr_epi32(0,0,0,0,4,4,4,4,8,8,8,8,12,12,12,12);
    uint16_t high, scale;
    uint64_t signs;
    memcpy(&high,w->qh + 2*j,2);
    memcpy(&scale,w->scales + 2*j,2);
    memcpy(&signs,w->qs + 32 + 8*j,8);
    __m256i hi = _mm256_srlv_epi32(_mm256_set1_epi32(high),shift);
    hi = _mm256_slli_epi32(_mm256_and_si256(hi,_mm256_set1_epi32(3)),8);
    const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(w->qs + 8*j)));
    const __m512i mag = _mm512_i32gather_epi64(_mm256_or_si256(hi,lo),iq2s_grid,8);
    __m512i scales = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(scale),scshift),_mm512_set1_epi32(15));
    scales = _mm512_add_epi32(_mm512_slli_epi32(scales,1),_mm512_set1_epi32(1));
    return {mag, scales, __mmask64(signs)};
}
SLAVE_WIDE inline __m512i expert_iq2_dot(const Iq2Vector &w, __m512i q8) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sy = _mm512_mask_sub_epi8(q8, w.signs, zero, q8);
    return _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w.magnitude, sy), w.scales);
}
SLAVE_WIDE inline __m512i expert_iq2_partial(const block_iq2_s *w, int j, __m512i q8) {
    return expert_iq2_dot(expert_iq2_decode(w, j), q8);
}
SLAVE_WIDE inline __m256 expert_iq2_accumulate(__m512i integer, __m256 prior, float scale) {
    const __m256i lanes = _mm256_add_epi32(_mm512_castsi512_si256(integer),_mm512_extracti64x4_epi64(integer,1));
    return _mm256_fmadd_ps(_mm256_set1_ps(scale),_mm256_cvtepi32_ps(lanes),prior);
}
SLAVE_WIDE inline float expert_iq2_finish(__m256 acc, float scale = 0.125f) {
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(acc,1),_mm256_castps256_ps128(acc));
    sum = _mm_add_ps(sum,_mm_movehl_ps(sum,sum));
    sum = _mm_add_ss(sum,_mm_movehdup_ps(sum));
    return scale * _mm_cvtss_f32(sum);
}
SLAVE_WIDE inline void expert_gate_up_pair(const block_iq2_s *wg, const block_iq2_s *wu, const block_q8_K *y, float *gate, float *up) {
    __m256 ag = _mm256_setzero_ps(), au = _mm256_setzero_ps();
    for (int b=0; b<8; ++b) {
        __m512i sg = _mm512_setzero_si512(), su = _mm512_setzero_si512();
        for (int j=0; j<4; ++j) {
            const __m512i q8 = _mm512_loadu_si512(y[b].qs+64*j);
            sg = _mm512_add_epi32(sg,expert_iq2_partial(wg+b,j,q8));
            su = _mm512_add_epi32(su,expert_iq2_partial(wu+b,j,q8));
        }
        ag = expert_iq2_accumulate(sg,ag,half_to_float(wg[b].d)*y[b].d);
        au = expert_iq2_accumulate(su,au,half_to_float(wu[b].d)*y[b].d);
    }
    *gate = expert_iq2_finish(ag);
    *up = expert_iq2_finish(au);
}

SLAVE_WIDE void raw_gate_up_rows(const void *gate, const void *up, const void *input,
                                 float *out, int begin, int end) {
    const auto *g = static_cast<const block_iq2_s *>(gate);
    const auto *u = static_cast<const block_iq2_s *>(up);
    const auto *x = static_cast<const block_q8_K *>(input);
    for (int row = begin; row < end; ++row) {
        float gv, uv;
        expert_gate_up_pair(g + row * 8, u + row * 8, x, &gv, &uv);
        out[row] = (gv / (1.f + std::exp(-gv))) * uv;
    }
}

SLAVE_WIDE void raw_down_rows(const void *down, const void *input, float *out, int begin, int end) {
    const auto *w = static_cast<const block_iq4_xs *>(down);
    const auto *x = static_cast<const block_q8_K *>(input);
    for (int row = begin; row < end; ++row)
        out[row] = raw_iq4_down(w + 2 * row, x);
}

// Each 32-weight group stores four 7-bit sign codes. The eighth sign bit
// completes even parity, exactly as the GGUF reference sign table does.
inline uint32_t iq3_sign_bits(uint32_t codes) {
    const uint32_t bytes = (codes & 127u) | ((codes >> 7 & 127u) << 8) |
                           ((codes >> 14 & 127u) << 16) | ((codes >> 21 & 127u) << 24);
    uint32_t parity = bytes ^ (bytes >> 4);
    parity ^= parity >> 2;
    parity ^= parity >> 1;
    return bytes | ((parity & 0x01010101u) << 7);
}
SLAVE_WIDE inline Iq2Vector expert_decode(const block_iq3_xxs &w, int group) {
    uint32_t codes[2];
    std::memcpy(codes, w.qs + 64 + 8*group, sizeof codes);
    const uint64_t signs = uint64_t(iq3_sign_bits(codes[0])) | (uint64_t(iq3_sign_bits(codes[1])) << 32);
    const __m512i table_index = _mm512_cvtepu8_epi32(_mm_loadu_si128(
        reinterpret_cast<const __m128i *>(w.qs + 16*group)));
    const __m512i positive = _mm512_i32gather_epi32(table_index, iq3xxs_grid, 4);
    const __m512i scale = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(2*(codes[0]>>28)+1),
                                                           _mm512_set1_epi32(2*(codes[1]>>28)+1));
    return {positive, scale, __mmask64(signs)};
}
SLAVE_WIDE inline Iq2Vector expert_decode(const block_iq3_s &w, int group) {
    uint16_t high;
    uint64_t signs;
    std::memcpy(&high, w.qh + 2 * group, sizeof high);
    std::memcpy(&signs, w.signs + 8 * group, sizeof signs);
    const __m512i low = _mm512_cvtepu8_epi32(_mm_loadu_si128(
        reinterpret_cast<const __m128i *>(w.qs + 16 * group)));
    const __m512i index = _mm512_mask_add_epi32(low, high, low, _mm512_set1_epi32(256));
    const __m512i values = _mm512_i32gather_epi32(index, iq3s_grid, 4);
    const int scale = w.scales[group];
    const __m512i scales = _mm512_mask_set1_epi32(_mm512_set1_epi32(1 + 2 * (scale & 15)),
                                                   0xff00, 1 + 2 * (scale >> 4));
    return {values, scales, __mmask64(signs)};
}

template<class Block>
SLAVE_WIDE inline __m512i iq3_partial(const Block &w, int group, __m512i activation) {
    return expert_iq2_dot(expert_decode(w, group), activation);
}

SLAVE_WIDE void raw_iq3_s_down(const void *weights, const void *input, float *out, int begin, int end) {
    const auto *down = static_cast<const block_iq3_s *>(weights);
    const auto *x = static_cast<const block_q8_K *>(input);
    for (int row = begin; row < end; ++row) {
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < 2; ++b) {
            const auto &w = down[2 * row + b];
            __m512i sum = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j)
                sum = _mm512_add_epi32(sum, iq3_partial(w, j, _mm512_loadu_si512(x[b].qs + 64*j)));
            acc = expert_iq2_accumulate(sum, acc, half_to_float(w.d) * x[b].d);
        }
        out[row] = expert_iq2_finish(acc, 1.f);
    }
}

template<class Block>
SLAVE_WIDE void raw_iq3_gate_up(const void *gate, const void *up, const void *input,
                                float *out, int begin, int end) {
    const auto *g = static_cast<const Block *>(gate), *u = static_cast<const Block *>(up);
    const auto *x = static_cast<const block_q8_K *>(input);
    for (int r=begin; r<end; ++r) {
        __m256 ag = _mm256_setzero_ps(), au = _mm256_setzero_ps();
        for (int b=0; b<8; ++b) {
            const auto &wg = g[r*8+b], &wu = u[r*8+b];
            __m512i sg = _mm512_setzero_si512(), su = _mm512_setzero_si512();
            for (int j=0; j<4; ++j) {
                const __m512i q = _mm512_loadu_si512(x[b].qs+64*j);
                sg = _mm512_add_epi32(sg, iq3_partial(wg,j,q));
                su = _mm512_add_epi32(su, iq3_partial(wu,j,q));
            }
            ag = expert_iq2_accumulate(sg, ag, half_to_float(wg.d)*x[b].d);
            au = expert_iq2_accumulate(su, au, half_to_float(wu.d)*x[b].d);
        }
        constexpr float scale = std::is_same_v<Block, block_iq3_s> ? 1.f : 0.25f;
        const float gv = expert_iq2_finish(ag, scale), uv = expert_iq2_finish(au, scale);
        out[r] = (gv / (1.f + std::exp(-gv))) * uv;
    }
}

SLAVE_WIDE inline Iq2Vector expert_decode(const block_iq2_s &w, int group) {
    return expert_iq2_decode(&w, group);
}

// Decode each weight group once for both tokens that reached this expert.
template<class Block>
SLAVE_WIDE void raw_gate_two_rows(const void *gate, const void *up, const void *const *inputs,
                                  float *const *out, int begin, int end) {
    const auto *g = static_cast<const Block *>(gate);
    const auto *u = static_cast<const Block *>(up);
    const block_q8_K *x[]{static_cast<const block_q8_K *>(inputs[0]), static_cast<const block_q8_K *>(inputs[1])};
    for (int r = begin; r < end; ++r) {
        __m256 ag[2]{}, au[2]{};
        for (int b = 0; b < 8; ++b) {
            const int i = r * 8 + b;
            __m512i sg[2]{}, su[2]{};
            for (int j = 0; j < 4; ++j) {
                const auto wg = expert_decode(g[i], j);
                const auto wu = expert_decode(u[i], j);
                for (int t = 0; t < 2; ++t) {
                    const auto q = _mm512_loadu_si512(x[t][b].qs + 64*j);
                    sg[t] = _mm512_add_epi32(sg[t], expert_iq2_dot(wg, q));
                    su[t] = _mm512_add_epi32(su[t], expert_iq2_dot(wu, q));
                }
            }
            for (int t = 0; t < 2; ++t) {
                ag[t] = expert_iq2_accumulate(sg[t], ag[t], half_to_float(g[i].d) * x[t][b].d);
                au[t] = expert_iq2_accumulate(su[t], au[t], half_to_float(u[i].d) * x[t][b].d);
            }
        }
        for (int t = 0; t < 2; ++t) {
            constexpr float scale = std::is_same_v<Block, block_iq2_s> ? 0.125f : std::is_same_v<Block, block_iq3_s> ? 1.f : 0.25f;
            const float gv = expert_iq2_finish(ag[t], scale);
            out[t][r] = (gv / (1.f + std::exp(-gv))) * expert_iq2_finish(au[t], scale);
        }
    }
}
