// Camera projection of mesh vertices into one RGB-D frame (project_frame).
//
// Results never depend on threads or scheduling: a frame is projected on the calling thread (a scene projects
// its frames concurrently), and vertex_chunks's ``pool`` only changes the speed.
#pragma once

#include <array>
#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

using Mat4 = std::array<f64, 16>;  // row-major 4x4

// The vertices of one frame that its masks can need (project_frame), in ascending order: those within reach of the
// colour image that are visible or pass the depth test of SAI3D, with their float32 colour-image pixel coordinates
// and test results.
struct FrameProjection {
  i64 num_vertices = 0;     // vertices of the projected mesh
  std::vector<i32> vertex;  // [n] ascending
  std::vector<f32> uv;      // [2n] colour-image pixel coordinates
  std::vector<f32> z;       // [n] camera depth (float32 z > 0) of the vertex, or empty (not kept)
  std::vector<u8> flags;    // [n] kProjVisible | kProjDepth
  i64 num_visible = 0;      // vertices with kProjVisible
  i64 size() const { return static_cast<i64>(vertex.size()); }
  i64 bytes() const {  // memory of the arrays
    return static_cast<i64>(4 * (vertex.capacity() + uv.capacity() + z.capacity()) + flags.capacity());
  }
};
constexpr u8 kProjVisible = 1;  // visible
constexpr u8 kProjDepth = 2;    // passes the depth test of SAI3D

struct ProjectionParams {
  f64 depth_tolerance_m = 0.04;              // visibility: |z - depth sample| <= this
  f64 depth_rtol = 0.05;                     // depth test of SAI3D, evaluated in float32
  bool keep_depth = false;                   // keep the vertices' camera depths (FrameProjection::z)
};

// Axis-aligned boxes of the consecutive kVisChunk-vertex chunks of a mesh (frustum culling), slightly
// padded (conservative). A chunk with a non-finite coordinate gets an infinite box (never culled).
struct VertexChunks {
  i64 num_vertices = 0;
  std::vector<f64> box;  // [num_chunks * 6]: min x, y, z, max x, y, z
};
VertexChunks vertex_chunks(const f32* vertices, i64 n, ThreadPool* pool = nullptr);

// Projects ``n`` vertices into the frame with camera-to-world ``pose`` (inverted here; a singular or non-finite pose
// raises ValueError). The transform, projection and incidence cosine are computed in float64 and rounded to float32.
// Vertex v is visible iff z > 0, rint(uv) lies inside the colour image, the rounded depth-camera pixel lies inside the
// depth map, its depth (the sample) is > 0 and within depth_tolerance_m of z, and the incidence cosine (normal .
// direction to the camera centre) is >= 0. It passes the depth test iff z > 0 and |z - d| <= rtol * |d| in float32
// (z == d for non-finite values), d the depth at the rounded depth pixel clamped to the map (0 where there is none),
// wherever its pixel lies. ``depth`` must be ``depth_cam.height x depth_cam.width``.
// Only the vertices whose colour pixel (u, v) lies within one pixel of the colour image (u in [-1, width], v in
// [-1, height]) are kept: masks within the colour image or on a grid mapped onto it only sample those (a visible
// vertex always lies inside). With pinhole colour intrinsics, ``chunks`` (vertex_chunks of the same n vertices) skips
// the whole chunks whose box lies outside the colour frustum.
FrameProjection project_frame(const f32* vertices, const f32* normals, i64 n, const Mat4& pose, const Camera& color_cam,
                              const Camera& depth_cam, const Mat<f32>& depth, const ProjectionParams& params,
                              const VertexChunks& chunks);

}  // namespace ov3d
