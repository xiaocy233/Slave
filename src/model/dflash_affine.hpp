#pragma once
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qwenedge::native::dflash_affine {
inline size_t payload_bytes(size_t k, size_t n) { return ((n + 63) / 64 * 64) * k / 2; }
inline size_t size(size_t k, size_t n) { return payload_bytes(k,n) * 9 / 8; }
inline size_t tile(size_t n, size_t g, size_t groups) { return (n / 64 * groups + g) * 64 + n % 64; }
inline unsigned slot(unsigned e) { return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3); }

inline std::vector<uint8_t> pack(const ggml_bf16_t *src, size_t k, size_t n) {
    if (k % 64) throw std::runtime_error("DFlash AF4 requires K divisible by 64");
    std::vector<uint8_t> out(size(k,n), 0);
    for (size_t row=0; row<n; ++row) for (size_t b=0; b<k/64; ++b) {
        float w[64], minimum=ggml_bf16_to_fp32(src[row*k+b*64]), maximum=minimum;
        for (unsigned i=0; i<64; ++i) {
            w[i]=ggml_bf16_to_fp32(src[row*k+b*64+i]);
            if (!std::isfinite(w[i])) throw std::runtime_error("Nonfinite DFlash projection weight");
            minimum=std::min(minimum,w[i]); maximum=std::max(maximum,w[i]);
        }
        maximum=std::max(0.0f,maximum);
        const bool minimum_edge=std::abs(minimum)>std::abs(maximum);
        float step=std::max((maximum-minimum)/15.0f,1e-7f);
        if (!minimum_edge) step=-step;
        const float edge=minimum_edge?minimum:maximum, q0=std::round(edge/step);
        float offset=0;
        if (q0!=0) { step=edge/q0; offset=edge; }
        const ggml_bf16_t meta[2]{ggml_fp32_to_bf16(step),ggml_fp32_to_bf16(offset)};
        std::memcpy(out.data()+payload_bytes(k,n)+tile(row,b,k/64)*4,meta,4);
        for (unsigned j=0; j<2; ++j) {
            uint8_t slots[32];
            for (unsigned e=0; e<32; ++e)
                slots[slot(e)]=uint8_t(std::clamp(std::round((w[32*j+e]-offset)/step),0.0f,15.0f));
            uint32_t words[4]{};
            for (unsigned c=0; c<4; ++c) for (unsigned i=0; i<8; ++i)
                words[c]|=uint32_t(slots[8*c+i])<<((i&1)*16+4*(i>>1));
            std::memcpy(out.data()+tile(row,2*b+j,k/32)*16,words,16);
        }
    }
    return out;
}

inline size_t cuda_row_bytes(size_t k) { return (k / 64) * 36; }
inline size_t cuda_size(size_t k, size_t n) { return n * cuda_row_bytes(k); }

inline std::vector<uint8_t> pack_cuda(const ggml_bf16_t *src, size_t k, size_t n) {
    if (k % 64) throw std::runtime_error("DFlash CUDA AF4 requires K divisible by 64");
    const size_t groups = k / 64;
    std::vector<uint8_t> out(cuda_size(k, n), 0);
    for (size_t row = 0; row < n; ++row) {
        uint8_t *row_dst = out.data() + row * groups * 36;
        const ggml_bf16_t *row_src = src + row * k;
        for (size_t b = 0; b < groups; ++b) {
            float w[64], minimum = ggml_bf16_to_fp32(row_src[b * 64]), maximum = minimum;
            for (unsigned i = 0; i < 64; ++i) {
                w[i] = ggml_bf16_to_fp32(row_src[b * 64 + i]);
                if (!std::isfinite(w[i])) throw std::runtime_error("Nonfinite DFlash projection weight");
                minimum = std::min(minimum, w[i]);
                maximum = std::max(maximum, w[i]);
            }
            maximum = std::max(0.0f, maximum);
            const bool minimum_edge = std::abs(minimum) > std::abs(maximum);
            float step = std::max((maximum - minimum) / 15.0f, 1e-7f);
            if (!minimum_edge) step = -step;
            const float edge = minimum_edge ? minimum : maximum, q0 = std::round(edge / step);
            float offset = 0.0f;
            if (q0 != 0.0f) { step = edge / q0; offset = edge; }
            uint8_t *dst = row_dst + b * 36;
            for (unsigned sub = 0; sub < 8; ++sub) {
                for (unsigned i = 0; i < 4; ++i) {
                    const uint8_t lo = uint8_t(std::clamp(std::round((w[sub * 8 + i] - offset) / step), 0.0f, 15.0f));
                    const uint8_t hi = uint8_t(std::clamp(std::round((w[sub * 8 + i + 4] - offset) / step), 0.0f, 15.0f));
                    dst[sub * 4 + i] = uint8_t(lo | (hi << 4));
                }
            }
            const ggml_bf16_t meta[2]{ggml_fp32_to_bf16(step), ggml_fp32_to_bf16(offset)};
            std::memcpy(dst + 32, meta, 4);
        }
    }
    return out;
}
} // namespace qwenedge::native::dflash_affine
