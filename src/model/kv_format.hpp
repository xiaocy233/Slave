#pragma once
#include <cstddef>

namespace qwenedge {
enum class QsaKvFormat { F16, Q8 };

// Q8 uses one FP32 scale for each token/head, separately for K and V.
constexpr size_t qsa_kv_row_bytes(int dimension, int heads, QsaKvFormat format) {
    return size_t(heads) * (format == QsaKvFormat::Q8 ? 2 * size_t(dimension) + 8
                                                    : 4 * size_t(dimension));
}
}
