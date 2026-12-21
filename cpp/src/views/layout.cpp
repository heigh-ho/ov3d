// leaf_layout_roles: floor / ceiling / wall roles of the leaves of a gravity-aligned (z-up) mesh.
#include <algorithm>
#include <cmath>
#include <limits>

#include "ov3d/layout.hpp"

namespace ov3d {

std::vector<i8> leaf_layout_roles(const f32* vertices, const f32* normals, const Partition& leaves,
                                  const LayoutParams& cfg, const f64 heights[2], const i64 role_class[3],
                                  ThreadPool* pool) {
  constexpr f64 kPi = 3.141592653589793;
  constexpr f64 kInf = std::numeric_limits<f64>::infinity();
  const i64 L = leaves.num_leaves;
  if (!leaves.indexed()) throw ValueError("leaf_layout_roles: the partition must be indexed");
  const f64 floor = heights[0], top = heights[1];
  const f64 rad = cfg.angle_deg * kPi / 180.0;
  const f64 flat = std::cos(rad), upright = std::sin(rad);
  // The rules that apply: those of the roles with a class.
  const bool walls = role_class[kWall] >= 0, ceilings = role_class[kCeiling] >= 0, floors = role_class[kFloor] >= 0;

  std::vector<i8> out(static_cast<size_t>(L), kNoRole);
  // Small chunks of leaves, whose sizes vary by orders of magnitude (a leaf's sums run in vertex order on one thread).
  parallel_for(pool, 0, L, 16, [&](i64 begin, i64 end) {
    for (i64 l = begin; l < end; ++l) {
      f64 nx = 0.0, ny = 0.0, sum_nz = 0.0, sum_z = 0.0, lo = kInf, hi = -kInf;
      const i64 first = leaves.leaf_start[l], last = leaves.leaf_start[l + 1];
      for (i64 j = first; j < last; ++j) {
        const i64 i = leaves.leaf_vertices[j];
        nx += normals[3 * i + 0];
        ny += normals[3 * i + 1];
        sum_nz += normals[3 * i + 2];
        const f64 z = vertices[3 * i + 2];
        sum_z += z;
        lo = std::min(lo, z);
        hi = std::max(hi, z);
      }
      const f64 count = static_cast<f64>(std::max<i64>(last - first, 1));
      const f64 mx = nx / count, my = ny / count, mz = sum_nz / count;
      const f64 norm = std::sqrt((mx * mx + my * my) + mz * mz);  // |m|
      const f64 nz = norm > 1e-9 ? mz / norm : 0.0;
      const f64 zc = sum_z / count;  // mean height
      i8 role = kNoRole;  // later rules win: wall, ceiling, floor
      if (walls && std::fabs(nz) <= upright && hi - lo >= cfg.wall_min_height_m) role = kWall;
      if (ceilings && nz <= -flat && top - zc <= cfg.ceiling_tol_m) role = kCeiling;
      if (floors && nz >= flat && std::fabs(zc - floor) <= cfg.floor_tol_m) role = kFloor;
      out[static_cast<size_t>(l)] = role;
    }
  });
  return out;
}

}  // namespace ov3d
