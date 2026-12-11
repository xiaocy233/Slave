#pragma once
#include "splash/Sampling.h"
#include <cstddef>
#include <cstdint>

namespace slave::native {
// Splash DraftSelector::shards / kApple10Draft: six resident top-16 groups
// per four GPU cores; choose the nearest power of two for seven positions.
inline uint32_t dflash_selector_shards(uint32_t cores) {
    if (!cores) return 32;
    const uint64_t resident = uint64_t(6) * cores, rows = 4 * 7;
    uint32_t shards = 2;
    while (shards < 32 && resident * resident >= 2 * uint64_t(shards) * shards * rows * rows)
        shards *= 2;
    return shards;
}
// Single-request host/GPU contract. Tree order is the selector's best-first
// order; verify order is its preorder layout. Never use physical row as depth.
struct DFlashTreeRequest {
    SelectorBatchParams selector{};
    DraftTreeParams tree{};
    VerifyRowsParams verify{};
    uint32_t chain[SPLASH_TREE_CHAIN_TOKENS]{};
    float chain_rates[SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS]{};
};
struct DFlashTreeResult {
    uint32_t tokens[SPLASH_TARGET_VERIFY_ROWS];
    SplashTreeRow rows[SPLASH_TARGET_VERIFY_ROWS];
    SplashLaneRows live;
    uint32_t sources[SPLASH_TARGET_VERIFY_ROWS];
    uint32_t tree_tokens[SPLASH_TARGET_VERIFY_ROWS];
    SplashTreeRow tree_rows[SPLASH_TARGET_VERIFY_ROWS];
    float scores[SPLASH_TARGET_VERIFY_ROWS * 2];
    float caps[SPLASH_TARGET_VERIFY_ROWS];
    uint32_t size;
    uint32_t candidates[SPLASH_DRAFT_PROPOSAL_TOKENS * SPLASH_DRAFT_CANDIDATES];
};
struct DFlashTreeWorkspace {
    static constexpr size_t align(size_t n) { return (n + 255) & ~size_t(255); }
    size_t partial_ids = align(sizeof(DFlashTreeResult));
    size_t partial_values = partial_ids + align(7 * 32 * 16 * sizeof(uint32_t));
    size_t unary = partial_values + align(7 * (32 + 16) * 16 * sizeof(float));
    size_t draws = unary + align(7 * 16 * sizeof(float));
    size_t next = draws + align(16 * 4);
    size_t bytes = next + align(16 * 16 * sizeof(float));
};
static_assert(sizeof(DFlashTreeRequest) % 4 == 0 && sizeof(DFlashTreeResult) % 4 == 0);
} // namespace slave::native
