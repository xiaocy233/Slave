#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define QWENEDGE_PLANE_CONST constant constexpr
#else
#include <stdint.h>
namespace qwenedge::native::expert_planes {
#define QWENEDGE_PLANE_CONST inline constexpr
#endif

enum : uint32_t { kExpertTileRows = 64, kExpertMetaGroups = 8, kExpertBlockSize = 32 * kExpertMetaGroups };

struct ExpertPlaneLayout {
    uint32_t plane0_bytes;
    uint32_t plane1_bytes;
    uint32_t meta_bytes;
};

QWENEDGE_PLANE_CONST ExpertPlaneLayout kExpertIQ3XXS = {8, 4, 2};
QWENEDGE_PLANE_CONST ExpertPlaneLayout kExpertIQ3S   = {12, 1, 6};
QWENEDGE_PLANE_CONST ExpertPlaneLayout kExpertIQ2S   = {8, 2, 2};
QWENEDGE_PLANE_CONST ExpertPlaneLayout kExpertIQ4XS  = {16, 0, 8};
QWENEDGE_PLANE_CONST ExpertPlaneLayout kExpertQ4K    = {16, 0, 16};
QWENEDGE_PLANE_CONST ExpertPlaneLayout kExpertQ5K    = {16, 4, 16};
#undef QWENEDGE_PLANE_CONST

#ifndef __METAL_VERSION__
inline constexpr uint32_t block_bytes(ExpertPlaneLayout layout) {
    return (layout.plane0_bytes + layout.plane1_bytes) * kExpertMetaGroups + layout.meta_bytes;
}

inline constexpr uint32_t quant_slot(uint32_t e) {
    return 8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3);
}

inline constexpr uint64_t quant_tile_index(uint32_t row, uint32_t block, uint32_t blocks) {
    return (uint64_t(row / kExpertTileRows) * blocks + block) * kExpertTileRows + row % kExpertTileRows;
}
}
#endif
