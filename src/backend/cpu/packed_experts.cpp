#include "packed_experts.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <type_traits>
#include <vector>

#if (defined(__AVX2__) || defined(_M_AVX2)) && (defined(__FMA__) || defined(_MSC_VER))
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "packed_q8_k.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace slave::native {
namespace {
// Keep the reference kernel's eight integer accumulators, fused operations and
// horizontal sum. Speculative widths then see the same scores even at a tie.
struct CodeTables {
    uint64_t iq2[1024][256];
    uint32_t iq3[512][16];
    CodeTables() {
        for (int index = 0; index < 1024; ++index)
            for (int signs = 0; signs < 256; ++signs) {
                uint64_t codes = 0;
                for (int k = 0; k < 8; ++k) {
                    uint8_t magnitude = uint8_t(iq2s_grid[index] >> (8 * k));
                    int digit = magnitude == 8 ? 0 : magnitude == 25 ? 1 : 2;
                    uint64_t code = signs & (1 << k) ? 2 - digit : 3 + digit;
                    codes |= code << (8 * k);
                }
                iq2[index][signs] = codes;
            }
        for (int index = 0; index < 512; ++index)
            for (int signs = 0; signs < 16; ++signs) {
                uint32_t codes = 0;
                for (int k = 0; k < 4; ++k) {
                    int v = uint8_t(iq3s_grid[index] >> (8 * k));
                    codes |= uint32_t((15 + (signs & (1 << k) ? -v : v)) / 2) << (8 * k);
                }
                iq3[index][signs] = codes;
            }
    }
};
const CodeTables &tables() {
    static const CodeTables value;
    return value;
}
#if defined(_MSC_VER)
#define SLAVE_WIDE
bool has_expert_vnni() {
    int regs[4];
    __cpuid(regs, 1);
    if (!(regs[2] & (1 << 29)) || !(regs[2] & (1 << 27)) || (_xgetbv(0) & 0xe6) != 0xe6) return false;
    __cpuidex(regs, 7, 0);
    constexpr unsigned needed = (1u << 16) | (1u << 17) | (1u << 30);
    return (unsigned(regs[1]) & needed) == needed && (regs[2] & (1 << 11));
}
#elif defined(__GNUC__)
#define SLAVE_WIDE __attribute__((target("f16c,avx512f,avx512bw,avx512dq,avx512vnni")))
bool has_expert_vnni() {
    return __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni");
}
#endif
#ifdef SLAVE_WIDE
#include "raw_expert_vnni.hpp"
#if defined(_MSC_VER) || defined(__GNUC__)
#ifdef _MSC_VER
#define SLAVE_VBMI
bool has_expert_vbmi() {
    int regs[4];
    __cpuidex(regs, 7, 0);
    return (regs[2] & 2) != 0;
}
#else
#define SLAVE_VBMI __attribute__((target("f16c,avx512f,avx512bw,avx512dq,avx512vnni,avx512vbmi")))
bool has_expert_vbmi() { return __builtin_cpu_supports("avx512vbmi"); }
#endif
#include "iq2_codes.hpp"
#endif
#endif

template <bool Iq2> class Packed final : public PackedExperts {
    using Block = std::conditional_t<Iq2, block_iq2_s, block_iq3_s>;
    struct alignas(64) Codes {
        uint8_t bytes[128];
    };
    struct RowBlock {
        uint8_t scales[Iq2 ? 16 : 8];
        float d;
    };
    static_assert(sizeof(Codes) == 128 && sizeof(RowBlock) == (Iq2 ? 20 : 12));
    const ggml_tensor &tensor;
    const int blocks, rows;
    std::unique_ptr<RowBlock[]> data;
    std::unique_ptr<Codes[]> codes;
    static constexpr int ahead = 8;
#ifdef SLAVE_WIDE
    const bool wide = has_expert_vnni();
#endif
#ifdef SLAVE_WIDE
    struct alignas(64) WideInput {
        int8_t q[4][64];
        int16_t correction[4][32];
    };
    template <int N, bool Fused = false>
    SLAVE_WIDE void dot_wide(int expert, const block_q8_K *const *x, float *const *out,
                             int begin, int end, const Packed *up = nullptr) const {
        static thread_local std::vector<WideInput> inputs;
        inputs.resize(N * blocks);
        const auto bias = _mm512_set1_epi8(Iq2 ? 43 : 15);
        for (int t = 0; t < N; ++t)
            for (int b = 0; b < blocks; ++b)
                for (int g = 0; g < 4; ++g) {
                    auto &dest = inputs[t * blocks + b];
                    const int start = (g / 2) * 128 + (g % 2) * 32;
                    auto *src = x[t][b].qs + start;
                    auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src));
                    auto hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + 64));
                    auto q = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    _mm512_store_si512(dest.q[g], q);
                    _mm512_store_si512(dest.correction[g], _mm512_maddubs_epi16(bias, q));
                }
        const auto *base = data.get() + size_t(expert) * rows * blocks;
        const size_t offset = size_t(expert) * rows * blocks;
        const auto *up_base = Fused ? up->data.get() + offset : nullptr;
        const auto *lo_codes = codes.get() + offset;
        const auto *up_codes = Fused ? up->codes.get() + offset : nullptr;
        const auto lut =
            _mm512_broadcast_i32x4(_mm_setr_epi8(0, 18, 35, 51, 68, 86, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        const auto nibble = _mm512_set1_epi8(15);
        alignas(64) int16_t indices[32];
        for (int i = 0; i < 32; ++i)
            indices[i] = (i / 16) * 2 + (Iq2 ? ((i / 8) % 2) * 8 : 0);
        const auto lanes = _mm512_load_si512(indices);
        for (int row = begin; row < end; ++row) {
            __m256 sum[Fused ? 2 : 1][N]{};
            for (int b = 0; b < blocks; ++b) {
                for (int side = 0; side < (Fused ? 2 : 1); ++side) {
                    const auto &v = (side ? up_base : base)[row * blocks + b];
                    const auto *packed = (side ? up_codes : lo_codes)[row * blocks + b].bytes;
                    int next = row * blocks + b + ahead;
                    if (next < rows * blocks) {
                        const auto *future = (side ? up_codes : lo_codes)[next].bytes;
                        _mm_prefetch(reinterpret_cast<const char *>(future), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(future + 64), _MM_HINT_T0);
                    }
                    __m512i total[N]{};
                    auto raw = Iq2 ? _mm_loadu_si128(reinterpret_cast<const __m128i *>(v.scales))
                                   : _mm_loadl_epi64(reinterpret_cast<const __m128i *>(v.scales));
                    auto sc = _mm512_cvtepu8_epi16(_mm256_zextsi128_si256(raw));
                    for (int pair = 0; pair < 2; ++pair) {
                        auto bytes = _mm512_load_si512(packed + 64 * pair);
                        for (int half = 0; half < 2; ++half) {
                            int g = 2 * pair + half;
                            auto w = _mm512_and_si512(half ? _mm512_srli_epi16(bytes, 4) : bytes, nibble);
                            if constexpr (Iq2)
                                w = _mm512_shuffle_epi8(lut, w);
                            auto scale = _mm512_permutexvar_epi16(
                                _mm512_add_epi16(lanes, _mm512_set1_epi16(4 * pair + half)), sc);
                            for (int t = 0; t < N; ++t) {
                                const auto &input = inputs[t * blocks + b];
                                auto p = _mm512_maddubs_epi16(w, _mm512_load_si512(input.q[g]));
                                if constexpr (!Iq2)
                                    p = _mm512_add_epi16(p, p);
                                p = _mm512_sub_epi16(p, _mm512_load_si512(input.correction[g]));
                                total[t] = _mm512_dpwssd_epi32(total[t], p, scale);
                            }
                        }
                    }
                    for (int t = 0; t < N; ++t) {
                        auto acc = _mm256_add_epi32(_mm512_castsi512_si256(total[t]),
                                                    _mm512_extracti64x4_epi64(total[t], 1));
                        sum[side][t] = _mm256_fmadd_ps(_mm256_set1_ps(x[t][b].d * v.d),
                                                       _mm256_cvtepi32_ps(acc), sum[side][t]);
                    }
                }
            }
            for (int t = 0; t < N; ++t) {
                float g = finish(sum[0][t]);
                if constexpr (Fused)
                    out[t][row] = (g / (1.f + std::exp(-g))) * finish(sum[1][t]);
                else
                    out[t][row] = g;
            }
        }
    }
#endif
    static uint64_t expand_eight(const Block &v, int k, const CodeTables &lut) {
        if constexpr (Iq2) {
            int index = v.qs[k] | (((v.qh[k / 4] >> (2 * (k % 4))) & 3) << 8);
            return lut.iq2[index][v.qs[32 + k]];
        } else {
            int high = v.qh[k / 4] >> (2 * (k % 4));
            int a = v.qs[2 * k] | ((high & 1) << 8);
            int b = v.qs[2 * k + 1] | ((high & 2) << 7);
            return lut.iq3[a][v.signs[k] & 15] | (uint64_t(lut.iq3[b][v.signs[k] >> 4]) << 32);
        }
    }
    static void convert_one(void *opaque, size_t expert) {
        auto &self = *static_cast<Packed *>(opaque);
        auto *src = reinterpret_cast<const Block *>(static_cast<const char *>(self.tensor.data) +
                                                    expert * self.tensor.nb[2]);
        auto *dst = self.data.get() + expert * self.rows * self.blocks;
        auto *packed = self.codes.get() + expert * self.rows * self.blocks;
        const auto &lut = tables();
        for (int b = 0; b < self.rows * self.blocks; ++b) {
            const auto &v = src[b];
            auto &t = dst[b];
            t.d = ggml_fp16_to_fp32(v.d);
            for (int j = 0; j < (Iq2 ? 16 : 8); ++j) {
                int to = Iq2 ? j / 2 + 8 * (j % 2) : j;
                t.scales[to] = 1 + 2 * ((v.scales[j / 2] >> (4 * (j % 2))) & 15);
            }
            for (int pair = 0; pair < 4; ++pair)
                for (int j = 0; j < 4; ++j) {
                    const int k = pair * 8 + j;
                    uint64_t value = expand_eight(v, k, lut) | (expand_eight(v, k + 4, lut) << 4);
                    std::memcpy(packed[b].bytes + (pair * 4 + j) * 8, &value, 8);
                }
        }
    }
    static float finish(__m256 v) {
        auto s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s) * (Iq2 ? 0.125f : 1.f);
    }

  public:
    Packed(const ggml_tensor &t, CpuPool &pool)
        : tensor(t), blocks(int(t.ne[0] / 256)), rows(int(t.ne[1])),
          data(new RowBlock[size_t(t.ne[2]) * blocks * rows]),
          codes(new Codes[size_t(t.ne[2]) * blocks * rows]) {
        pool.run(t.ne[2], convert_one, this);
    }
    template <int N> void dot_rows(int expert, const block_q8_K *const *x, float *const *out, int begin, int end) const {
        auto *base = data.get() + size_t(expert) * rows * blocks;
        const auto *packed = codes.get() + size_t(expert) * rows * blocks;
        const auto nibble = _mm256_set1_epi8(15);
        const auto lut = _mm256_broadcastsi128_si256(
            Iq2 ? _mm_setr_epi8(-43, -25, -8, 8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                : _mm_setr_epi8(-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15));
        for (int row = begin; row < end; ++row) {
            __m256 sum[N]{};
            for (int b = 0; b < blocks; ++b) {
                const auto &v = base[row * blocks + b];
                __m256i total[N]{};
                __m256i scales = _mm256_setzero_si256();
                if constexpr (Iq2)
                    scales =
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v.scales)));
                for (int pair = 0; pair < 4; ++pair) {
                    auto bytes = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(packed[row * blocks + b].bytes + pair * 32));
                    auto product = [&](int g, __m256i digits) {
                        auto w = _mm256_shuffle_epi8(lut, _mm256_and_si256(digits, nibble));
                        const auto magnitude = _mm256_abs_epi8(w);
                        __m256i scale;
                        if constexpr (Iq2)
                            scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + 0x0202 * g));
                        else
                            scale = _mm256_set1_epi16(v.scales[g]);
                        for (int t = 0; t < N; ++t) {
                            auto q =
                                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[t][b].qs + g * 32));
                            auto p = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(q, w));
                            total[t] = _mm256_add_epi32(total[t], _mm256_madd_epi16(p, scale));
                        }
                    };
                    product(2 * pair, bytes);
                    product(2 * pair + 1, _mm256_srli_epi16(bytes, 4));
                }
                for (int t = 0; t < N; ++t)
                    sum[t] = _mm256_fmadd_ps(_mm256_set1_ps(x[t][b].d * v.d), _mm256_cvtepi32_ps(total[t]),
                                             sum[t]);
            }
            for (int t = 0; t < N; ++t)
                out[t][row] = finish(sum[t]);
        }
    }
    template <int N> void run(int expert, const block_q8_K *const *x, float *const *out, int begin, int end) const {
#ifdef SLAVE_WIDE
        if (wide)
            return dot_wide<N>(expert, x, out, begin, end);
#endif
        dot_rows<N>(expert, x, out, begin, end);
    }
    void multiply(int expert, int count, const void *const *activations, float *const *out, int begin, int end) const override {
        const block_q8_K *x[4];
        for (int t = 0; t < count; ++t)
            x[t] = static_cast<const block_q8_K *>(activations[t]);
        switch (count) {
        case 1:
            return run<1>(expert, x, out, begin, end);
        case 2:
            return run<2>(expert, x, out, begin, end);
        case 3:
            return run<3>(expert, x, out, begin, end);
        case 4:
            return run<4>(expert, x, out, begin, end);
        }
    }
    bool gate_up(const PackedExperts &other, int expert, int count, const void *const *activations,
                 float *const *out, int begin, int end) const override {
#ifdef SLAVE_WIDE
        if (wide) {
            const auto *up = static_cast<const Packed *>(&other);
            const block_q8_K *x[4];
            for (int t = 0; t < count; ++t)
                x[t] = static_cast<const block_q8_K *>(activations[t]);
            switch (count) {
            case 1:
                dot_wide<1, true>(expert, x, out, begin, end, up);
                break;
            case 2:
                dot_wide<2, true>(expert, x, out, begin, end, up);
                break;
            case 3:
                dot_wide<3, true>(expert, x, out, begin, end, up);
                break;
            case 4:
                dot_wide<4, true>(expert, x, out, begin, end, up);
                break;
            }
            return true;
        }
#endif
        return false;
    }
};
} // namespace
RawExpertOps raw_expert_ops(ggml_type gate, ggml_type up, ggml_type down, int width, int inner) {
    RawExpertOps ops;
#ifdef SLAVE_WIDE
    if (width == 2048 && inner == 512 && has_expert_vnni()) {
        if (gate == GGML_TYPE_IQ2_S && up == GGML_TYPE_IQ2_S) {
            ops.gate = raw_gate_up_rows;
            ops.pair = raw_gate_two_rows<block_iq2_s>;
#ifdef SLAVE_VBMI
            if (std::getenv("SLAVE_CPU_VECTOR_CODES") && has_expert_vbmi())
                ops.gate = vector_gate_up_rows;
#endif
        }
        if (down == GGML_TYPE_IQ4_XS) ops.down = raw_down_rows;
        const char *paired = std::getenv("SLAVE_Q4_CPU_PAIR");
        const bool pair_iq3 = paired && std::atoi(paired) > 0;
        if (gate == GGML_TYPE_IQ3_XXS && up == gate && (std::getenv("SLAVE_Q4_CPU_VNNI") || pair_iq3)) {
            ops.gate = raw_iq3_gate_up<block_iq3_xxs>;
            if (pair_iq3) ops.pair = raw_gate_two_rows<block_iq3_xxs>;
        }
        if (gate == GGML_TYPE_IQ3_S && up == gate && (std::getenv("SLAVE_Q4_IQ3_GATE") || pair_iq3)) {
            ops.gate = raw_iq3_gate_up<block_iq3_s>;
            if (pair_iq3) ops.pair = raw_gate_two_rows<block_iq3_s>;
        }
        if (down == GGML_TYPE_IQ3_S && std::getenv("SLAVE_Q4_IQ3_DOWN"))
            ops.down = raw_iq3_s_down;
    }
#endif
    return ops;
}
std::unique_ptr<PackedExperts> pack_experts(const ggml_tensor &t, CpuPool &pool, size_t &budget) {
    if (t.ne[3] != 1 || t.ne[0] % 256 || t.ne[1] % 8 || !ggml_is_contiguous(&t))
        return {};
    if (t.type != GGML_TYPE_IQ2_S && t.type != GGML_TYPE_IQ3_S)
        return {};
    const uint64_t blocks = uint64_t(ggml_nelements(&t)) / 256;
    const uint64_t stride = t.type == GGML_TYPE_IQ2_S ? 148 : 140;
    if (blocks > budget / stride)
        return {};
    try {
        std::unique_ptr<PackedExperts> result;
        if (t.type == GGML_TYPE_IQ2_S)
            result = std::make_unique<Packed<true>>(t, pool);
        else
            result = std::make_unique<Packed<false>>(t, pool);
        budget -= size_t(blocks * stride);
        return result;
    } catch (const std::bad_alloc &) {
        budget = 0;
        return {};
    }
}
ggml_from_float_t expert_quantizer(ggml_type t) {
    return t == GGML_TYPE_Q8_K ? quantize_q8_k_exact : ggml_get_type_traits_cpu(t)->from_float;
}
} // namespace slave::native
#else
namespace slave::native {
RawExpertOps raw_expert_ops(ggml_type, ggml_type, ggml_type, int, int) { return {}; }
std::unique_ptr<PackedExperts> pack_experts(const ggml_tensor &, CpuPool &, size_t &) { return {}; }
ggml_from_float_t expert_quantizer(ggml_type t) { return ggml_get_type_traits_cpu(t)->from_float; }
} // namespace slave::native
#endif
