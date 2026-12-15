#pragma once
#include "dflash_tree_abi.h"
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace qwenedge::native {
inline uint32_t dflash_selector_shards(uint32_t cores) {
    if (!cores) return QWENEDGE_DFLASH_MAX_SHARDS;
    const uint64_t resident = uint64_t(6) * cores, rows = 4 * QWENEDGE_DFLASH_PROPOSAL_TOKENS;
    uint32_t shards = 2;
    while (shards < QWENEDGE_DFLASH_MAX_SHARDS && resident * resident >= 2 * uint64_t(shards) * shards * rows * rows)
        shards *= 2;
    return shards;
}
// Single-request host/GPU contract. Tree order is the selector's best-first
// order; verify order is its preorder layout. Never use physical row as depth.
struct DFlashTreeRequest {
    DFlashSelectorParams selector{};
    DFlashTreeParams tree{};
    uint32_t chain[QWENEDGE_DFLASH_PROPOSAL_TOKENS]{};
    float chain_rates[QWENEDGE_DFLASH_PROPOSAL_TOKENS * QWENEDGE_DFLASH_TREE_AGREEMENTS]{};
};
struct DFlashTreeResult {
    uint32_t tree_tokens[QWENEDGE_DFLASH_TARGET_VERIFY_ROWS];
    DFlashTreeRow tree_rows[QWENEDGE_DFLASH_TARGET_VERIFY_ROWS];
    float scores[QWENEDGE_DFLASH_TARGET_VERIFY_ROWS * 2];
    float caps[QWENEDGE_DFLASH_TARGET_VERIFY_ROWS];
    uint32_t size;
    uint32_t candidates[QWENEDGE_DFLASH_PROPOSAL_TOKENS * QWENEDGE_DFLASH_CANDIDATES];
};
// Host verification order is shared by both backends. The selector's
// original order remains available to the candidate acceptance model.
struct DFlashTreeLayout {
    uint32_t tokens[QWENEDGE_DFLASH_QUERY_ROWS]{};
    DFlashTreeRow rows[QWENEDGE_DFLASH_QUERY_ROWS]{};
    uint32_t size = 0;
};

inline DFlashTreeLayout tree_preorder(const DFlashTreeResult &tree, unsigned positions) {
    if (!positions || positions > QWENEDGE_DFLASH_PROPOSAL_TOKENS || !tree.size || tree.size > positions + 1)
        throw std::runtime_error("Invalid DFlash2 tree size");
    DFlashTreeLayout layout;
    auto visit = [&](auto &&self, unsigned src, unsigned parent) -> void {
        const unsigned dst = layout.size++;
        layout.tokens[dst] = tree.tree_tokens[src];
        const unsigned ancestors = dst ? layout.rows[parent].ancestors : 0;
        const unsigned depth = dst ? layout.rows[parent].depth + 1 : 0;
        layout.rows[dst] = {ancestors | (1u << dst), uint16_t(parent), uint16_t(depth)};
        for (unsigned i = src + 1; i < tree.size; ++i)
            if (tree.tree_rows[i].parent == src) self(self, i, dst);
    };
    visit(visit, 0, QWENEDGE_DFLASH_TREE_ROOT);
    if (layout.size != tree.size) throw std::runtime_error("Disconnected DFlash2 tree");
    return layout;
}

struct DFlashTreeWorkspace {
    static constexpr size_t align(size_t n) { return (n + 255) & ~size_t(255); }
    static constexpr size_t positions = QWENEDGE_DFLASH_PROPOSAL_TOKENS;
    static constexpr size_t shards = QWENEDGE_DFLASH_MAX_SHARDS;
    static constexpr size_t top = QWENEDGE_DFLASH_CANDIDATES;
    size_t partial_ids = align(sizeof(DFlashTreeResult));
    size_t partial_values = partial_ids + align(positions * shards * top * sizeof(uint32_t));
    size_t unary = partial_values + align(positions * (shards + top) * top * sizeof(float));
    size_t bytes = unary + align(positions * top * sizeof(float));
};
static_assert(sizeof(DFlashTreeRequest) == 236 && sizeof(DFlashTreeResult) == 836);
} // namespace qwenedge::native
