#pragma once

// AVX2 Q8_K activation packing, informed by Strata iq_avx2.cpp
// at 8db8753d55850a1e36cf61db19faf8f08fa90f30. Its license follows.
/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif

namespace slave::native {
inline void quantize_q8_k_exact(const float *input, void *output, int64_t count) {
    const auto reference = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
#if defined(__AVX2__) || defined(_M_AVX2)
    // ggml's trick of adding a large positive float has different behavior from CVTPS2DQ
    // under directional rounding. Delegate unusual floating environments unchanged.
    if (_MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST || count % QK_K) {
        reference(input, output, count);
        return;
    }
    auto *blocks = static_cast<block_q8_K *>(output);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i zero = _mm256_setzero_si256();
    for (int64_t i = 0; i < count / QK_K; ++i, input += QK_K) {
        auto &b = blocks[i];
        __m256 largest = _mm256_setzero_ps(), unordered = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) {
            const __m256 values = _mm256_loadu_ps(input + j);
            unordered = _mm256_or_ps(unordered, _mm256_cmp_ps(values, values, _CMP_UNORD_Q));
            largest = _mm256_max_ps(_mm256_and_ps(values, abs_mask), largest);
        }
        __m128 maximum = _mm_max_ps(_mm256_castps256_ps128(largest), _mm256_extractf128_ps(largest, 1));
        maximum = _mm_max_ps(maximum, _mm_movehl_ps(maximum, maximum));
        maximum = _mm_max_ss(maximum, _mm_movehdup_ps(maximum));
        const float peak = _mm_cvtss_f32(maximum);
        uint32_t bits;
        std::memcpy(&bits, &peak, sizeof(bits));
        // Protect exponent extremes where the reference's integer bit trick intentionally
        // keeps a low byte of an exceptional result. Ordinary activations stay vectorized.
        if (_mm256_movemask_ps(unordered) || bits >= 0x7f800000u || (bits && bits < 0x04000000u)) {
            reference(input, &b, QK_K);
            continue;
        }
        if (peak == 0) {
            b.d = 0;
            std::memset(b.qs, 0, sizeof(b.qs));
            continue;
        }
        float signed_peak = 0;
        const __m256 target = _mm256_set1_ps(peak);
        for (int j = 0; j < QK_K; j += 8) {
            const __m256 a = _mm256_and_ps(_mm256_loadu_ps(input + j), abs_mask);
            const unsigned matches = _mm256_movemask_ps(_mm256_cmp_ps(a, target, _CMP_EQ_OQ));
            if (matches) {
                unsigned lane = 0;
                while (!(matches & (1u << lane)))
                    ++lane;
                signed_peak = input[j + lane];
                break;
            }
        }
        const float inv = -127.f / signed_peak;
        const __m256 scale = _mm256_set1_ps(inv);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i quant[4];
            for (int t = 0; t < 4; ++t)
                quant[t] = _mm256_cvtps_epi32(_mm256_mul_ps(scale, _mm256_loadu_ps(input + j + 8 * t)));
            const __m256i q16a = _mm256_packs_epi32(quant[0], quant[1]);
            const __m256i q16b = _mm256_packs_epi32(quant[2], quant[3]);
            const __m256i q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q16a, q16b), order);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(b.qs + j), q);
            // SAD returns four sums of eight unsigned bytes. Bias the signed codes,
            // combine adjacent sums, then subtract 16*128 to recover each block sum.
            const auto sums8 = _mm256_sad_epu8(_mm256_xor_si256(q, _mm256_set1_epi8(-128)), zero);
            const auto sums16 = _mm256_add_epi64(sums8, _mm256_srli_si256(sums8, 8));
            b.bsums[j / 16] = int16_t(_mm_cvtsi128_si32(_mm256_castsi256_si128(sums16)) - 2048);
            b.bsums[j / 16 + 1] = int16_t(_mm_cvtsi128_si32(_mm256_extracti128_si256(sums16, 1)) - 2048);
        }
        b.d = 1 / inv;
    }
#else
    reference(input, output, count);
#endif
}
} // namespace slave::native
