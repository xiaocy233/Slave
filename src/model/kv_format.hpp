#pragma once
#include <cstddef>

namespace qwenedge {
enum class QsaKvFormat { F16, Q8, K8V4, NVFP4 };

constexpr size_t qsa_cuda_k_head_bytes(int dimension, QsaKvFormat format) {
    if (format == QsaKvFormat::F16)   return 2 * size_t(dimension);
    if (format == QsaKvFormat::NVFP4) return (size_t(dimension) / 2) + (size_t(dimension) / 16);
    return size_t(dimension) + (size_t(dimension) / 32) * 2;
}

constexpr size_t qsa_cuda_v_head_bytes(int dimension, QsaKvFormat format) {
    if (format == QsaKvFormat::F16)   return 2 * size_t(dimension);
    if (format == QsaKvFormat::Q8)    return size_t(dimension) + (size_t(dimension) / 32) * 2;
    if (format == QsaKvFormat::NVFP4) return (size_t(dimension) / 2) + (size_t(dimension) / 16);
    // K8V4: asymmetric 4-bit V with per-32-element FP16 (scale, min) pair = d/2 + (d/32)*4.
    return (size_t(dimension) / 2) + (size_t(dimension) / 32) * 4;
}

// Per-token KV row bytes across all kv_heads.
// Metal Q8 uses one FP32 scale per head (2*d + 8); CUDA Q8/K8V4/NVFP4 embed 16B-aligned scales.
constexpr size_t qsa_kv_row_bytes(int dimension, int heads, QsaKvFormat format) {
    if (format == QsaKvFormat::K8V4 || format == QsaKvFormat::NVFP4)
        return size_t(heads) * (qsa_cuda_k_head_bytes(dimension, format) + qsa_cuda_v_head_bytes(dimension, format));
    if (format == QsaKvFormat::Q8) {
#ifdef QWENEDGE_HAS_CUDA
        return size_t(heads) * (qsa_cuda_k_head_bytes(dimension, format) + qsa_cuda_v_head_bytes(dimension, format));
#else
        return size_t(heads) * (2 * size_t(dimension) + 8);
#endif
    }
    return size_t(heads) * (4 * size_t(dimension));
}

constexpr const char *qsa_kv_format_name(QsaKvFormat format) {
    switch (format) {
        case QsaKvFormat::Q8:    return "q8";
        case QsaKvFormat::K8V4:  return "k8v4";
        case QsaKvFormat::NVFP4: return "nvfp4";
        default:                 return "fp16";
    }
}
}
