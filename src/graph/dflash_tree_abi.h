#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define QWENEDGE_DFLASH_QUERY_ROWS 8u
#define QWENEDGE_DFLASH_PROPOSAL_TOKENS (QWENEDGE_DFLASH_QUERY_ROWS - 1u)
#define QWENEDGE_DFLASH_TARGET_VERIFY_ROWS 16u
#define QWENEDGE_DFLASH_CANDIDATES 16u
#define QWENEDGE_DFLASH_SELECTOR_RANK 256u
#define QWENEDGE_DFLASH_MAX_SHARDS 32u
#define QWENEDGE_DFLASH_TREE_CHILDREN 4u
#define QWENEDGE_DFLASH_TREE_AGREEMENTS 4u
#define QWENEDGE_DFLASH_TREE_ROOT 0xffffu
#define QWENEDGE_DFLASH_STOP_TOKENS 4u
#define QWENEDGE_DFLASH_NO_TOKEN 0xffffffffu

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
    uint32_t stop_tokens[QWENEDGE_DFLASH_STOP_TOKENS];
    float slope;
    float intercept[QWENEDGE_DFLASH_PROPOSAL_TOKENS];
};

static_assert(sizeof(DFlashTreeRow) == 8, "DFlash row layout changed");
static_assert(sizeof(DFlashSelectorParams) == 28, "DFlash selector layout changed");
static_assert(sizeof(DFlashTreeParams) == 68, "DFlash tree parameter layout changed");
