// Private helpers shared by the io_geometry translation units (not part of the public API).
#pragma once

#include <algorithm>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {
namespace geometry_detail {

// ---------------------------------------------------------------------------------- scheduling

// Grain that gives roughly ``per_worker`` chunks per worker but never less than ``min_grain``. The
// parallel loops (ov3d::parallel_for) only do per-item work, so results never depend on the chunking.
inline i64 grain_for(ThreadPool* pool, i64 n, i64 min_grain = 4096, i64 per_worker = 4) {
  return std::max<i64>(min_grain, n / std::max<i64>(1, pool_workers(pool) * per_worker));
}

}  // namespace geometry_detail
}  // namespace ov3d
