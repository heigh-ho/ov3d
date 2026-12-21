// Per-frame evidence: everything the later stages need from one frame's YOLOE masks and its projection
// (views.hpp project_frame), distilled into the compact structures of common.hpp.
//
// For a frame with prediction P (masks, scores, class posteriors) and projection V (the vertices that are visible
// or pass the depth test of SAI3D, within reach of the colour image):
//   1. Layout pseudo-masks (when enabled): for each layout role (floor, ceiling, wall), the pixels of its visible
//      vertices that no YOLOE mask covers form one extra mask (class posterior: layout_confidence at the role's
//      class). P' = P plus these masks, in role order.
//   2. Each vertex of V samples P' at its pixel, rint(uv) (half to even; outside the image -> nothing). The
//      pixel's owner is the covering YOLOE mask with the highest area-adjusted confidence (lower index on ties); a pixel
//      no YOLOE mask covers is owned by the pseudo-mask of the last role holding it.
//   3. Outputs: SAI3D counts (vertices passing the depth test, per (leaf, owner)); correspondences (visible
//      vertices, per (mask of P', leaf) for every mask covering the pixel); statistics (visible vertices,
//      masks of P', covered pixel fraction).
//   Depth gate (FrameParams depth_gate_m > 0): the SAI3D owner of a vertex is the covering YOLOE mask of the highest
//   priority whose depth range holds the vertex's camera depth (none if no range holds it); the correspondences keep
//   every covering mask.
//
// The work is split in two: frame_pre needs only the projection and the prediction (not the superpoints), so a scene
// runs it while the mesh is segmented; frame_post finishes the frame once the partition and layout roles exist.
//
// Scene usage: frames are processed concurrently (one FrameWorkspace per worker).
#pragma once

#include <memory>

#include "ov3d/common.hpp"
#include "ov3d/views.hpp"

namespace ov3d {

struct FrameParams {
  i32 num_classes = 0;
  // frame_pre: keep the needed pixels' slots, which the layout pseudo-masks of frame_post read.
  bool layout = false;
  // Layout pseudo-masks: off when null. leaf_role[l] = layout role of leaf l (0 floor, 1 ceiling, 2 wall, -1 none;
  // [num_leaves]); layout_class[k] = vocabulary index of role k, in [0, num_classes) for every role a leaf has.
  const i8* leaf_role = nullptr;
  i64 layout_class[3] = {-1, -1, -1};
  f32 layout_confidence = 0.5f;
  // Mask grid of the prediction relative to the colour camera: a vertex at colour pixel (u, v) samples mask
  // pixel rint(u * sx + ox), rint(v * sy + oy). Identity (1, 0) when the masks have the colour resolution.
  f32 mask_sx = 1.f, mask_sy = 1.f, mask_ox = 0.f, mask_oy = 0.f;
  f64 owner_area_power = 0.0;  // owner priority = confidence / pixel area ^ power
  // Depth gate (m, finite and >= 0; 0 = off). A mask's depth range is [q05 - depth_gate_m, q95 + depth_gate_m] of the
  // camera depths of the visible vertices on its interior pixels (all 4 cardinal neighbours also in the mask; pixels
  // outside the image count as inside); masks with fewer than 8 such vertices have none. A vertex outside the range
  // of a covering mask cannot be its SAI3D owner. Needs FrameProjection::z.
  f64 depth_gate_m = 0.0;
};

struct FrameEvidence {
  ViewStats stats;
  Sai3dViewCounts sai3d;
  ViewCorr corr;
};

// What frame_pre distils from the projection and the prediction for frame_post (the masks and the projection can
// then go). Needed vertices: the projected vertices whose pixel lies in the mask grid (visible or passing the depth
// test), in vertex order. A class is a distinct row of covering ranks (and near-edge ranks, depth gate) of a needed
// pixel; the needed pixels no mask covers share one class (``uncovered_class``), which frame_post splits by the
// layout roles of their vertices.
struct FramePre {
  i32 height = 0, width = 0, num_masks = 0;
  i64 num_visible = 0;     // projected vertices with kProjVisible
  i64 covered_pixels = 0;  // pixels of the union of the masks
  UninitVector<i32> vertex;  // [n] needed vertices (ascending)
  UninitVector<u32> code;    // [n] class << 2 | output flags (1: visible -> correspondences, 2: SAI3D depth test)
  UninitVector<i32> slot;    // [n] their pixel's slot (FrameParams::layout; empty otherwise)
  UninitVector<f32> z;       // [n] camera depths (depth gate; empty otherwise)
  i64 num_slots = 0;         // distinct needed pixels
  i32 uncovered_class = -1;  // class of the needed pixels no mask covers (-1: none)
  i64 nw = 0, sw = 0;        // rank words per row; words per class row (nw, 2 * nw with the depth gate)
  std::vector<i32> order;    // [num_masks] masks by owner priority rank
  std::vector<u64> class_rows;  // [classes x sw]
  std::vector<u8> class_roles;  // [classes] layout roles (frame_post's classes of uncovered pixels)
  std::vector<i32> class_rank, class_owner;  // [classes] first covering rank / its mask (-1: none)
  bool gated = false;                    // depth ranges below (some mask has enough interior samples)
  std::vector<f32> gate_lo, gate_hi;     // [num_masks]
  Mat<f32> class_scores;                 // the prediction's class posteriors
  i64 bytes() const {  // memory of the arrays
    return static_cast<i64>(4 * (vertex.capacity() + code.capacity() + slot.capacity() + z.capacity() +
                                 order.capacity() + class_rank.capacity() + class_owner.capacity() +
                                 gate_lo.capacity() + gate_hi.capacity() + class_scores.data.capacity()) +
                            8 * class_rows.capacity() + class_roles.capacity());
  }
};

// Scratch memory of frame_pre / frame_post, reused across frames to avoid allocating (and page-faulting)
// per-vertex buffers on every frame; one call uses a workspace at a time. Results never depend on it.
class FrameWorkspace {
 public:
  FrameWorkspace();
  ~FrameWorkspace();
  FrameWorkspace(const FrameWorkspace&) = delete;
  FrameWorkspace& operator=(const FrameWorkspace&) = delete;
  struct Buffers;  // defined in src/frame/frame.cpp
  Buffers& buffers() { return *buffers_; }

 private:
  std::unique_ptr<Buffers> buffers_;
};

// The superpoint-independent part of one frame, into ``out`` (its arrays are reused): ``projection`` is
// project_frame's result for the mesh, and ``prediction`` and ``params`` were validated by the scene
// (Scene::add_prediction, SceneConfig). FrameParams::leaf_role is not read.
void frame_pre(const FrameParams& params, const FramePrediction& prediction, const FrameProjection& projection,
               FrameWorkspace& workspace, FramePre& out);
// The frame's evidence from frame_pre's result (``pre`` is consumed: its codes and classes change) and the mesh's
// partition.
// Throws ValueError if the leaf of a needed vertex lies outside [0, num_leaves).
FrameEvidence frame_post(const Partition& partition, const FrameParams& params, FramePre& pre,
                         FrameWorkspace& workspace);

}  // namespace ov3d
