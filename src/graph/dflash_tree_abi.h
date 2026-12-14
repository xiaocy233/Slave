#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define SLAVE_DFLASH_QUERY_ROWS 8u
#define SLAVE_DFLASH_PROPOSAL_TOKENS (SLAVE_DFLASH_QUERY_ROWS - 1u)
#define SLAVE_DFLASH_TARGET_VERIFY_ROWS 16u
#define SLAVE_DFLASH_CANDIDATES 16u
#define SLAVE_DFLASH_SELECTOR_RANK 256u
#define SLAVE_DFLASH_MAX_SHARDS 32u
#define SLAVE_DFLASH_TREE_CHILDREN 4u
#define SLAVE_DFLASH_TREE_AGREEMENTS 4u
#define SLAVE_DFLASH_TREE_ROOT 0xffffu
#define SLAVE_DFLASH_STOP_TOKENS 4u
#define SLAVE_DFLASH_NO_TOKEN 0xffffffffu

struct DFlashTreeRow {
    uint32_t ancestors;
    uint16_t parent;
    uint16_t depth;
};

struct DFlashSelectorParams {
    uint32_t anchor;
    uint32_t vocabulary;
    uint32_t columns;
    uint32_t stride;
    uint32_t leading;
    uint32_t trailing;
    uint32_t shards;
};

struct DFlashTreeParams {
    uint32_t anchor;
    uint32_t depth;
    uint32_t chain;
    uint32_t children;
    float softcap;
    uint32_t stop_tokens[SLAVE_DFLASH_STOP_TOKENS];
    float slope;
    float intercept[SLAVE_DFLASH_PROPOSAL_TOKENS];
};

static_assert(sizeof(DFlashTreeRow) == 8, "DFlash row layout changed");
static_assert(sizeof(DFlashSelectorParams) == 28, "DFlash selector layout changed");
static_assert(sizeof(DFlashTreeParams) == 68, "DFlash tree parameter layout changed");
