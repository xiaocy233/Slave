// Expand all 32 original 10-bit IQ2_S indices at once, without a host-side
// copy of the expert bank. Each eight-byte codebook entry fits one scalar load.
struct Iq2Codes {
    __m256i group[4];
};

SLAVE_VBMI inline Iq2Codes iq2_codes(const block_iq2_s &w) {
    const auto high = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(w.qh)));
    const auto shifts = _mm512_set1_epi64(0x0006000400020000LL);
    auto bits = _mm512_multishift_epi64_epi8(shifts, high);
    bits = _mm512_slli_epi16(_mm512_and_si512(bits, _mm512_set1_epi16(3)), 8);
    const auto low = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.qs));
    const auto all = _mm512_or_si512(bits, _mm512_cvtepu8_epi16(low));
    return {{_mm256_cvtepu16_epi32(_mm512_castsi512_si128(all)),
             _mm256_cvtepu16_epi32(_mm512_extracti32x4_epi32(all, 1)),
             _mm256_cvtepu16_epi32(_mm512_extracti32x4_epi32(all, 2)),
             _mm256_cvtepu16_epi32(_mm512_extracti32x4_epi32(all, 3))}};
}

SLAVE_VBMI inline Iq2Vector iq2_code_values(const block_iq2_s &w, __m256i indices, int group) {
    alignas(32) unsigned ix[8];
    _mm256_store_si256(reinterpret_cast<__m256i *>(ix), indices);
    auto magnitudes = _mm512_setr_epi64(iq2s_grid[ix[0]], iq2s_grid[ix[1]], iq2s_grid[ix[2]], iq2s_grid[ix[3]],
                                        iq2s_grid[ix[4]], iq2s_grid[ix[5]], iq2s_grid[ix[6]], iq2s_grid[ix[7]]);
    uint16_t scales;
    uint64_t signs;
    std::memcpy(&scales, w.scales + 2 * group, sizeof(scales));
    std::memcpy(&signs, w.qs + 32 + 8 * group, sizeof(signs));
    auto shifts = _mm512_setr_epi32(0,0,0,0,4,4,4,4,8,8,8,8,12,12,12,12);
    auto values = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(scales), shifts), _mm512_set1_epi32(15));
    return {magnitudes, _mm512_add_epi32(_mm512_slli_epi32(values, 1), _mm512_set1_epi32(1)), __mmask64(signs)};
}

SLAVE_VBMI void vector_gate_up_rows(const void *gate, const void *up, const void *input,
                                    float *out, int begin, int end) {
    const auto *g = static_cast<const block_iq2_s *>(gate);
    const auto *u = static_cast<const block_iq2_s *>(up);
    const auto *x = static_cast<const block_q8_K *>(input);
    int row = begin;
    for (; row + 1 < end; row += 2) {
        __m256 gates[2]{}, ups[2]{};
        for (int b = 0; b < 8; ++b) {
            __m512i activations[4];
            for (int j = 0; j < 4; ++j)
                activations[j] = _mm512_loadu_si512(x[b].qs + 64 * j);
            for (int r = 0; r < 2; ++r) {
                const auto &wg = g[(row + r) * 8 + b];
                const auto &wu = u[(row + r) * 8 + b];
                const auto gi = iq2_codes(wg), ui = iq2_codes(wu);
                __m512i sg = _mm512_setzero_si512(), su = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    sg = _mm512_add_epi32(sg, expert_iq2_dot(iq2_code_values(wg, gi.group[j], j), activations[j]));
                    su = _mm512_add_epi32(su, expert_iq2_dot(iq2_code_values(wu, ui.group[j], j), activations[j]));
                }
                gates[r] = expert_iq2_accumulate(sg, gates[r], half_to_float(wg.d) * x[b].d);
                ups[r] = expert_iq2_accumulate(su, ups[r], half_to_float(wu.d) * x[b].d);
            }
        }
        for (int r = 0; r < 2; ++r) {
            const float value = expert_iq2_finish(gates[r]);
            out[row + r] = (value / (1.f + std::exp(-value))) * expert_iq2_finish(ups[r]);
        }
    }
    if (row < end) raw_gate_up_rows(gate, up, input, out, row, end);
}
