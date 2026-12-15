#pragma once
#include "../experts.hpp"
#include <algorithm>
#include <array>

namespace qwenedge::native::metal {

using ExpertMatrices = std::array<Tensor *, 3>;

inline size_t aligned_bytes(size_t n, size_t alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

// Use the same tensor and backend alignment rules when pricing and binding a bank.
struct BankLayout {
    int slots;
    std::array<size_t, 3> offsets{};
    size_t bytes = 0;
    BankLayout(ggml_backend_buffer_type_t buft, const ExpertMatrices &weights, int count, bool pad = true) {
        constexpr int slot_alignment = 32; // grouped Metal matmul layout
        slots = pad ? std::min<int>(weights.front()->ne[2], aligned_bytes(count, slot_alignment)) : count;
        auto align = ggml_backend_buft_get_alignment(buft);
        if (pad) align = std::max<size_t>(256, align);
        for (size_t i = 0; i < weights.size(); ++i) {
            offsets[i] = bytes;
            auto t = *weights[i];
            t.ne[2] = slots;
            t.nb[3] = t.nb[2] * slots;
            bytes += aligned_bytes(ggml_backend_buft_get_alloc_size(buft, &t), align);
        }
    }
};

struct MetalSlotLayout {
    std::vector<int> slots;
    std::vector<std::vector<int>> pools;
    ExpertAllocation bytes;
};

MetalSlotLayout slot_layout(const std::vector<ExpertMatrices> &weights, int cap, int pin_layers,
                           bool movable, bool staging, ggml_backend_buffer_type_t buft, size_t page);
size_t metal_available(ggml_backend_t, size_t page);

} // namespace qwenedge::native::metal
