// Adapted from Splash (Apache-2.0); see src/graph/splash/ORIGIN.md and LICENSE.
#pragma once

#include "ExecutionGeometry.h"
#include "VerifyTree.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace splash::ops {

// A lane's rows among a command's packed rows: `rows` rows from row `first`.
// A decode lane's are its verify block, the anchor's row and its proposals';
// a lane selecting the first token after its prompt has the one row it
// selects from. The batched kernels address a lane's rows by these (their
// parameters' per-lane first_row and rows), so lanes of different row counts
// share a dispatch.
struct LaneRows {
  uint32_t first = 0;
  uint32_t rows = 0;
};

// A row of a decode lane's verify block as a tree (metal/abi/VerifyTree.h),
// one per row of a command's packed rows.
using TreeRow = SplashTreeRow;

// Lane rows as a proposer writes them on the device for the kernels after it
// (SplashLaneRows).
static_assert(sizeof(LaneRows) == sizeof(SplashLaneRows));

// A command's rows as its layout on the device holds them, a SplashLaneRows
// a sequence (its first row and rows among the command's packed rows):
// `sequences` sequences of the command's `rows` rows, each of 1 to `bound`
// of them. A prompt chunk's host writes its sequences' entries, their bound
// its longest sequence's rows. A kernel's grid of a
// sequence's rows spans the bound; a row past its sequence's rows, or a
// sequence whose rows run past the command's, writes nothing.
struct LayoutRows final {
  uint32_t sequences = 0;
  uint32_t rows = 0;
  uint32_t bound = 0;
};

// Throws unless `rows` holds 1 to a batch of sequences of 1 to its bound of
// rows each, a bound of at most `limit`, its rows as many as its sequences
// may hold.
inline void requireLayoutRows(const LayoutRows &rows, uint32_t limit = std::numeric_limits<uint32_t>::max()) {
  if (!rows.sequences || rows.sequences > SPLASH_MAXIMUM_BATCH_WIDTH || !rows.bound || rows.bound > limit ||
      rows.rows < rows.sequences || rows.rows > uint64_t{rows.sequences} * rows.bound)
    throw std::invalid_argument("invalid layout rows");
}

} // namespace splash::ops
