// Gravity-aligned layout roles of the leaves of a z-up mesh.
#pragma once

#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

enum LayoutRole : i8 { kNoRole = -1, kFloor = 0, kCeiling = 1, kWall = 2 };  // LAYOUT_ROLES order

struct LayoutParams {
  f64 angle_deg = 20.0;
  f64 floor_tol_m = 0.1;
  f64 ceiling_tol_m = 0.4;
  f64 wall_min_height_m = 1.0;
};

// Role of each leaf (kNoRole if none), from its mean normal m (nz = m_z / |m|, 0 if |m| <= 1e-9),
// mean height zc and height range, the scene floor ``heights[0]`` and top ``heights[1]`` (the 2nd and 99.5th
// percentile of all vertex heights), with flat = cos(angle_deg) and upright = sin(angle_deg):
//   wall:    |nz| <= upright and height range >= wall_min_height_m
//   ceiling: nz <= -flat and top - zc <= ceiling_tol_m
//   floor:   nz >= flat and |zc - floor| <= floor_tol_m
// (the rules of the roles with a vocabulary class only, role_class[role] >= 0; a later rule overrides an earlier
// one). ``partition`` must be indexed (index_leaves, ValueError otherwise); ``pool`` only changes the speed.
std::vector<i8> leaf_layout_roles(const f32* vertices, const f32* normals, const Partition& partition,
                                  const LayoutParams& params, const f64 heights[2], const i64 role_class[3],
                                  ThreadPool* pool = nullptr);

}  // namespace ov3d
