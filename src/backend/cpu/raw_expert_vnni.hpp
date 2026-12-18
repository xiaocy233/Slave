// Port of the original PokeMoE cpu_quant_blocks kernels. These consume the
// GGUF weight bytes directly, sharing activation loads between the two projections.
QWENEDGE_WIDE inline float half_to_float(uint16_t bits) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}
template<int Blocks = 2>
QWENEDGE_WIDE inline float raw_iq4_down(const block_iq4_xs *x, const block_q8_K *y) {
    const __m128i table = _mm_setr_epi8(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    const __m512i lut = _mm512_broadcast_i32x4(table);
    const __m512i zeros = _mm512_setzero_si512();
    __m256 accum = _mm256_setzero_ps();
    for (int b = 0; b < Blocks; ++b) {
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
QWENEDGE_WIDE inline Iq2Vector expert_iq2_decode(const block_iq2_s *w, int j) {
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
QWENEDGE_WIDE inline __m512i expert_iq2_dot(const Iq2Vector &w, __m512i q8) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sy = _mm512_mask_sub_epi8(q8, w.signs, zero, q8);
    return _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w.magnitude, sy), w.scales);
}
QWENEDGE_WIDE inline __m512i expert_iq2_partial(const block_iq2_s *w, int j, __m512i q8) {
    return expert_iq2_dot(expert_iq2_decode(w, j), q8);
}
QWENEDGE_WIDE inline __m256 expert_iq2_accumulate(__m512i integer, __m256 prior, float scale) {
    const __m256i lanes = _mm256_add_epi32(_mm512_castsi512_si256(integer),_mm512_extracti64x4_epi64(integer,1));
    return _mm256_fmadd_ps(_mm256_set1_ps(scale),_mm256_cvtepi32_ps(lanes),prior);
}
QWENEDGE_WIDE inline float expert_iq2_finish(__m256 acc, float scale = 0.125f) {
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(acc,1),_mm256_castps256_ps128(acc));
    sum = _mm_add_ps(sum,_mm_movehl_ps(sum,sum));
    sum = _mm_add_ss(sum,_mm_movehdup_ps(sum));
    return scale * _mm_cvtss_f32(sum);
}
QWENEDGE_WIDE inline void expert_gate_up_pair(const block_iq2_s *wg, const block_iq2_s *wu, const block_q8_K *y, float *gate, float *up) {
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

QWENEDGE_WIDE void raw_gate_up_rows(const void *gate, const void *up, const void *input,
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

QWENEDGE_WIDE void raw_down_rows(const void *down, const void *input, float *out, int begin, int end) {
    const auto *w = static_cast<const block_iq4_xs *>(down);
    const auto *x = static_cast<const block_q8_K *>(input);
    for (int row = begin; row < end; ++row)
        out[row] = raw_iq4_down(w + 2 * row, x);
}

QWENEDGE_WIDE void raw_iq4_gate_one(const void *gate, const void *up, const void *input,
                                float *out, int begin, int end) {
    const auto *g = static_cast<const block_iq4_xs *>(gate);
    const auto *u = static_cast<const block_iq4_xs *>(up);
    const auto *x = static_cast<const block_q8_K *>(input);
    for (int row = begin; row < end; ++row) {
        const float gv = raw_iq4_down<8>(g + row * 8, x);
        out[row] = (gv / (1.f + std::exp(-gv))) * raw_iq4_down<8>(u + row * 8, x);
    }
}

// Decode each weight group once for both tokens that reached this expert.
QWENEDGE_WIDE void raw_gate_two_rows(const void *gate, const void *up, const void *const *inputs,
                                  float *const *out, int begin, int end) {
    const auto *g = static_cast<const block_iq2_s *>(gate);
    const auto *u = static_cast<const block_iq2_s *>(up);
    const block_q8_K *x[]{static_cast<const block_q8_K *>(inputs[0]), static_cast<const block_q8_K *>(inputs[1])};
    for (int r = begin; r < end; ++r) {
        __m256 ag[2]{}, au[2]{};
        for (int b = 0; b < 8; ++b) {
            const int i = r * 8 + b;
            __m512i sg[2]{}, su[2]{};
            for (int j = 0; j < 4; ++j) {
                const auto wg = expert_iq2_decode(g + i, j);
                const auto wu = expert_iq2_decode(u + i, j);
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
            const float gv = expert_iq2_finish(ag[t]);
            out[t][r] = (gv / (1.f + std::exp(-gv))) * expert_iq2_finish(au[t]);
        }
    }
}


// ---- AVX-512 VNNI multi-token kernels for Q4_K, Q5_K, Q5_1, Q8_0 ----
QWENEDGE_WIDE inline void half2_to_floats(const void *p, float &a, float &b) {
    uint16_t h[2];
    std::memcpy(h, p, 4);
    a = half_to_float(h[0]);
    b = half_to_float(h[1]);
}
QWENEDGE_WIDE inline float hsum_m128(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_movehdup_ps(v));
    return _mm_cvtss_f32(v);
}
QWENEDGE_WIDE inline float hsum_m256(__m256 v) {
    return hsum_m128(_mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v)));
}
QWENEDGE_WIDE inline float hsum_m512(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    return hsum_m256(_mm256_add_ps(lo, hi));
}

template <int Blocks, int N, bool IsQ5K>
QWENEDGE_WIDE void raw_qk_gate_up_n(const void *gate_v, const void *up_v,
                                    const void *const *inputs, float *const *out,
                                    int begin, int end) {
    using Block = std::conditional_t<IsQ5K, block_q5_K, block_q4_K>;
    const auto *g_base = static_cast<const Block *>(gate_v);
    const auto *u_base = static_cast<const Block *>(up_v);

    struct alignas(64) PrepX {
        int8_t qs[Blocks][256];
        __m128i q8s[Blocks];
        float d[Blocks];
    };
    PrepX px[N];
    for (int t = 0; t < N; ++t) {
        const auto *xb = static_cast<const block_q8_K *>(inputs[t]);
        for (int b = 0; b < Blocks; ++b) {
            px[t].d[b] = xb[b].d;
            std::memcpy(px[t].qs[b], xb[b].qs, 256);
            const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb[b].bsums));
            px[t].q8s[b] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                          _mm256_extracti128_si256(q8sums, 1));
        }
    }

    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;

    for (int r = begin; r < end; ++r) {
        if (r + 2 < end) {
            const char *pg = reinterpret_cast<const char *>(g_base + (r + 2) * Blocks);
            const char *pu = reinterpret_cast<const char *>(u_base + (r + 2) * Blocks);
            for (int off = 0; off < int(Blocks * sizeof(Block)); off += 256) {
                _mm_prefetch(pg + off, _MM_HINT_T0);
                _mm_prefetch(pu + off, _MM_HINT_T0);
            }
        }
        __m256 acc[2][N];
        __m128 acc_m[2][N];
        for (int s = 0; s < 2; ++s) {
            for (int t = 0; t < N; ++t) {
                acc[s][t] = _mm256_setzero_ps();
                acc_m[s][t] = _mm_setzero_ps();
            }
        }

        const Block *sides[2] = {g_base + r * Blocks, u_base + r * Blocks};
        for (int b = 0; b < Blocks; ++b) {
            for (int s = 0; s < 2; ++s) {
                const Block &blk = sides[s][b];
                float dw, dmw_pos;
                half2_to_floats(&blk, dw, dmw_pos);
                const float dmw = -dmw_pos;

                uint32_t utmp[4];
                std::memcpy(utmp, blk.scales, 12);
                utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
                const uint32_t uaux = utmp[1] & kmask1;
                utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
                utmp[2] = uaux;
                utmp[0] &= kmask1;

                uint8_t sc[8];
                std::memcpy(sc, &utmp[0], 4);
                std::memcpy(sc + 4, &utmp[1], 4);
                const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
                for (int t = 0; t < N; ++t) {
                    const __m128i prod = _mm_madd_epi16(mins16, px[t].q8s[b]);
                    acc_m[s][t] = _mm_fmadd_ps(_mm_set1_ps(dmw * px[t].d[b]), _mm_cvtepi32_ps(prod), acc_m[s][t]);
                }

                __m512i h512 = zero;
                if constexpr (IsQ5K) {
                    const __m256i hbits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qh));
                    h512 = _mm512_broadcast_i64x4(hbits);
                }

                __m512i sumi[N];
                for (int t = 0; t < N; ++t) sumi[t] = zero;

                for (int j = 0; j < 4; ++j) {
                    const __m256i q4_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs + 32 * j));
                    const __m256i q4_hi = _mm256_srli_epi16(q4_256, 4);
                    __m512i w64 = _mm512_and_si512(
                        _mm512_inserti64x4(_mm512_castsi256_si512(q4_256), q4_hi, 1), m4);
                    if constexpr (IsQ5K) {
                        const __m512i bmask = _mm512_mask_blend_epi8(
                            0xffffffff00000000ULL,
                            _mm512_set1_epi8(char(1 << (2 * j))),
                            _mm512_set1_epi8(char(1 << (2 * j + 1))));
                        const __mmask64 hm = _mm512_test_epi8_mask(h512, bmask);
                        w64 = _mm512_or_si512(w64, _mm512_maskz_set1_epi8(hm, 0x10));
                    }
                    const __m512i svec = _mm512_mask_blend_epi32(
                        0xff00, _mm512_set1_epi32(int(sc[2 * j])), _mm512_set1_epi32(int(sc[2 * j + 1])));
                    for (int t = 0; t < N; ++t) {
                        const __m512i q8 = _mm512_load_si512(px[t].qs[b] + 64 * j);
                        const __m512i dot4 = _mm512_dpbusd_epi32(zero, w64, q8);
                        sumi[t] = _mm512_add_epi32(sumi[t], _mm512_mullo_epi32(dot4, svec));
                    }
                }
                for (int t = 0; t < N; ++t) {
                    const __m256i lanes = _mm256_add_epi32(
                        _mm512_castsi512_si256(sumi[t]), _mm512_extracti64x4_epi64(sumi[t], 1));
                    acc[s][t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * px[t].d[b]),
                                                _mm256_cvtepi32_ps(lanes), acc[s][t]);
                }
            }
        }
        for (int t = 0; t < N; ++t) {
            const float gv = hsum_m256(acc[0][t]) + hsum_m128(acc_m[0][t]);
            const float uv = hsum_m256(acc[1][t]) + hsum_m128(acc_m[1][t]);
            out[t][r] = (gv / (1.f + std::exp(-gv))) * uv;
        }
    }
}

template <int Width, bool IsQ5K>
QWENEDGE_WIDE void raw_qk_gate_up_multi(const void *gate, const void *up, int count,
                                        const void *const *inputs, float *const *out,
                                        int begin, int end) {
    constexpr int Blocks = Width / 256;
    switch (count) {
    case 1: raw_qk_gate_up_n<Blocks, 1, IsQ5K>(gate, up, inputs, out, begin, end); break;
    case 2: raw_qk_gate_up_n<Blocks, 2, IsQ5K>(gate, up, inputs, out, begin, end); break;
    case 3: raw_qk_gate_up_n<Blocks, 3, IsQ5K>(gate, up, inputs, out, begin, end); break;
    case 4: raw_qk_gate_up_n<Blocks, 4, IsQ5K>(gate, up, inputs, out, begin, end); break;
    default: break;
    }
}

template <int Inner, int N>
QWENEDGE_WIDE void raw_q5_1_down_n(const void *down_v, const void *const *inputs,
                                   float *const *out, int begin, int end) {
    constexpr int Blocks = Inner / 32;
    static_assert(Blocks % 2 == 0);
    const auto *w_base = static_cast<const block_q5_1 *>(down_v);

    struct alignas(64) PrepQ8 {
        int8_t qs[Inner];
        float d[Blocks];
        float s[Blocks];
    };
    PrepQ8 px[N];
    for (int t = 0; t < N; ++t) {
        const auto *xb = static_cast<const block_q8_1 *>(inputs[t]);
        for (int b = 0; b < Blocks; ++b) {
            half2_to_floats(&xb[b], px[t].d[b], px[t].s[b]);
            std::memcpy(px[t].qs + 32 * b, xb[b].qs, 32);
        }
    }

    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i zero = _mm512_setzero_si512();

    for (int r = begin; r < end; ++r) {
        if (r + 4 < end) {
            const char *pw = reinterpret_cast<const char *>(w_base + (r + 4) * Blocks);
            for (int off = 0; off < int(Blocks * sizeof(block_q5_1)); off += 128)
                _mm_prefetch(pw + off, _MM_HINT_T0);
        }
        __m512 acc[N];
        float summs[N];
        for (int t = 0; t < N; ++t) {
            acc[t] = _mm512_setzero_ps();
            summs[t] = 0.f;
        }
        const block_q5_1 *wr = w_base + r * Blocks;
        for (int b = 0; b < Blocks; b += 2) {
            float dw0, mw0, dw1, mw1;
            half2_to_floats(&wr[b], dw0, mw0);
            half2_to_floats(&wr[b + 1], dw1, mw1);

            uint32_t qh0, qh1;
            std::memcpy(&qh0, wr[b].qh, 4);
            std::memcpy(&qh1, wr[b + 1].qh, 4);
            const __mmask64 hm = __mmask64(qh0) | (uint64_t(qh1) << 32);

            const __m128i qs0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wr[b].qs));
            const __m128i qs1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wr[b + 1].qs));
            const __m256i p0 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs0), _mm_srli_epi16(qs0, 4), 1);
            const __m256i p1 = _mm256_inserti128_si256(_mm256_castsi128_si256(qs1), _mm_srli_epi16(qs1, 4), 1);
            const __m512i low4 = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1), m4);
            const __m512i qx = _mm512_or_si512(low4, _mm512_maskz_set1_epi8(hm, 0x10));

            for (int t = 0; t < N; ++t) {
                summs[t] += mw0 * px[t].s[b] + mw1 * px[t].s[b + 1];
                const __m512i qy = _mm512_load_si512(px[t].qs + 32 * b);
                const __m512i dot = _mm512_dpbusd_epi32(zero, qx, qy);
                const __m512 scale = _mm512_mask_blend_ps(
                    0xff00, _mm512_set1_ps(dw0 * px[t].d[b]), _mm512_set1_ps(dw1 * px[t].d[b + 1]));
                acc[t] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dot), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t)
            out[t][r] = hsum_m512(acc[t]) + summs[t];
    }
}

template <int Inner>
QWENEDGE_WIDE void raw_q5_1_down_multi(const void *down, int count, const void *const *inputs,
                                       float *const *out, int begin, int end) {
    switch (count) {
    case 1: raw_q5_1_down_n<Inner, 1>(down, inputs, out, begin, end); break;
    case 2: raw_q5_1_down_n<Inner, 2>(down, inputs, out, begin, end); break;
    case 3: raw_q5_1_down_n<Inner, 3>(down, inputs, out, begin, end); break;
    case 4: raw_q5_1_down_n<Inner, 4>(down, inputs, out, begin, end); break;
    default: break;
    }
}

template <int Inner, int N>
QWENEDGE_WIDE void raw_q8_0_down_n(const void *down_v, const void *const *inputs,
                                   float *const *out, int begin, int end) {
    constexpr int Blocks = Inner / 32;
    static_assert(Blocks % 2 == 0);
    const auto *w_base = static_cast<const block_q8_0 *>(down_v);

    struct alignas(64) PrepQ8 {
        int8_t qs[Inner];
        float d[Blocks];
    };
    PrepQ8 px[N];
    for (int t = 0; t < N; ++t) {
        const auto *xb = static_cast<const block_q8_0 *>(inputs[t]);
        for (int b = 0; b < Blocks; ++b) {
            px[t].d[b] = half_to_float(xb[b].d);
            std::memcpy(px[t].qs + 32 * b, xb[b].qs, 32);
        }
    }

    const __m512i zero = _mm512_setzero_si512();
    for (int r = begin; r < end; ++r) {
        if (r + 4 < end) {
            const char *pw = reinterpret_cast<const char *>(w_base + (r + 4) * Blocks);
            for (int off = 0; off < int(Blocks * sizeof(block_q8_0)); off += 128)
                _mm_prefetch(pw + off, _MM_HINT_T0);
        }
        __m512 acc[N];
        for (int t = 0; t < N; ++t) acc[t] = _mm512_setzero_ps();
        const block_q8_0 *wr = w_base + r * Blocks;
        for (int b = 0; b < Blocks; b += 2) {
            const float dw0 = half_to_float(wr[b].d), dw1 = half_to_float(wr[b + 1].d);
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr[b].qs));
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr[b + 1].qs));
            const __m512i qw = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            const __mmask64 neg = _mm512_movepi8_mask(qw);
            const __m512i aw = _mm512_abs_epi8(qw);
            for (int t = 0; t < N; ++t) {
                const __m512i qy = _mm512_load_si512(px[t].qs + 32 * b);
                const __m512i sy = _mm512_mask_sub_epi8(qy, neg, zero, qy);
                const __m512i dot = _mm512_dpbusd_epi32(zero, aw, sy);
                const __m512 scale = _mm512_mask_blend_ps(
                    0xff00, _mm512_set1_ps(dw0 * px[t].d[b]), _mm512_set1_ps(dw1 * px[t].d[b + 1]));
                acc[t] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dot), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t)
            out[t][r] = hsum_m512(acc[t]);
    }
}

template <int Inner>
QWENEDGE_WIDE void raw_q8_0_down_multi(const void *down, int count, const void *const *inputs,
                                       float *const *out, int begin, int end) {
    switch (count) {
    case 1: raw_q8_0_down_n<Inner, 1>(down, inputs, out, begin, end); break;
    case 2: raw_q8_0_down_n<Inner, 2>(down, inputs, out, begin, end); break;
    case 3: raw_q8_0_down_n<Inner, 3>(down, inputs, out, begin, end); break;
    case 4: raw_q8_0_down_n<Inner, 4>(down, inputs, out, begin, end); break;
    default: break;
    }
}
