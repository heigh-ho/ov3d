// Multi-view correspondence algebra (region evidence) and consensus refinement.
//
// The per-view ViewCorr of a scene, in view order, are indexed once (CorrIndex); region arguments are LeafSets.
// Every region is evaluated independently (in parallel) over the leaf-major index of the per-view
// intersections, on the few leaves its result depends on: no dense region x leaf array is built.
//
// Contract:
//   * The inputs are the scene's, canonical by construction and not validated here: LeafSets have leaves
//     ascending, unique and < num_leaves; leaf graphs are symmetric without diagonal, rows sorted and unique
//     (graph.hpp); ViewCorr are as frame_post makes them (non-negative integer counts, leaves ascending
//     within a mask, one leaf_size per leaf, one posterior row per mask). Parameters are validated where
//     noted (ValueError).
//   * Region sizes and intersections are exact integer sums and IoUs single divisions; every
//     accumulation runs in a fixed order (views in order, masks / leaves ascending), so results are
//     deterministic and do not depend on ``pool`` (optional, nullptr = serial) or its size.
//   * Regions are returned distinct, in order of first occurrence.
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

using CorrList = std::vector<const ViewCorr*>;

// The views of a scene with their leaf-major index: for every leaf the views in which it is visible
// (leaf_size_v[l] != 0) and the (view, mask) pairs whose intersection with it is non-zero, both in ascending
// view / mask order. Global mask id g of mask m of view v is mask_offset[v] + m. Built once per scene (in
// parallel on ``pool``; the result does not depend on it) and shared by the functions below; the views must
// outlive it.
struct CorrIndex {
  CorrList corr;
  i32 num_views = 0;
  i32 num_leaves = 0;
  std::vector<i64> mask_offset;  // [V + 1]
  std::vector<i32> mask_view;    // [G]
  std::vector<i64> vis_ptr;      // [L + 1]
  std::vector<i32> vis_view;
  std::vector<f64> vis_size;
  std::vector<i64> hit_ptr;      // [L + 1]
  std::vector<i32> hit_mask;
  std::vector<f64> hit_count;

  CorrIndex(CorrList views, i32 num_leaves, ThreadPool* pool = nullptr);
  i64 num_masks() const { return mask_offset.back(); }
};

// Weight of a region in a view, from its visible vertices there (size = sum_{l in p} leaf_size_v[l]):
//   w = min(1, size / visible_ref)  (0 where the region has no visible vertex).  visible_ref must be finite and > 0.
struct ViewWeight {
  f64 visible_ref = 200.0;
  f64 operator()(f64 size) const { return std::min(1.0, size / visible_ref); }
};

// Class evidence -> (sums [P x C], weights [P]). For each overlapping mask let a_m = w * iou^iou_power
// and b_m = w * iou^iou_mass_power; A = sum(a_m), B = sum(b_m) over all views and overlapping masks.
// For the arithmetic mean, sums[p] = B * sum(a_m * posterior_m) / A. With power_mean enabled,
// sums[p] = B * (sum(a_m * sqrt(posterior_m)) / A)^2. Zero evidence if A == 0.
// weights[p] = sum(w) over visible views, including those without an overlapping mask.
//
// ``view_share_power`` s > 0 with ``leaf_size`` (the leaves' vertex counts): a view's weight w is multiplied by
// (size / region size) ** s, the share of the region's vertices the view shows, so that the views that see more of
// an object weigh more in its class evidence (0: off).
std::pair<Mat<f64>, std::vector<f64>> region_evidence(const CorrIndex& index, const LeafSets& regions,
                                                      i32 num_classes, i32 iou_power, i32 iou_mass_power,
                                                      const ViewWeight& weight,
                                                      ThreadPool* pool, bool power_mean, f64 view_share_power,
                                                      const std::vector<f64>* leaf_size);

// Geometric adjacency -> the "safe" (convex or smooth) connections of the leaf ``adjacency``: a symmetric
// sub-pattern of it. ``partition`` is indexed (graph.hpp index_leaves); ``vertices`` / ``normals`` hold its
// float32 xyz triples; ``leaf_size`` has one entry per leaf.
CsrPattern geometric_adjacency(const CsrPattern& adjacency, const Partition& partition, const f32* vertices,
                               const f32* normals, const std::vector<f64>& leaf_size, f64 smooth_angle_deg,
                               ThreadPool* pool = nullptr);

struct ConsensusParams {
  f64 match_iou = 0.5;
  f64 theta = 0.25;
};

// Consensus refinement of ``membership``: a region is matched in the views where its best mask reaches match_iou,
// with weight ``weight``(size) * best IoU; each matched view's vote on a leaf is weighted by the square root of its
// visible vertex count. Expansion is gated by the safe connections ``geometry`` (geometric_adjacency). Returns the
// distinct refined regions in order of first occurrence (rows of matched regions with a non-empty refinement).
// When ``preserve_expanded`` is true, any matched input row at index >= ``skip_preserve_prefix`` whose leaves all
// survive refinement and which refinement strictly expands (with 3D vertex IoU <= ``preserve_max_iou`` when
// ``preserve_max_iou < 1.0`` and ``leaf_size`` is provided) is also retained after the refined rows (deduplicated).
LeafSets consensus_refine(const CorrIndex& index, const LeafSets& membership, const CsrPattern& geometry,
                          const ViewWeight& weight, const ConsensusParams& params, ThreadPool* pool = nullptr,
                          bool preserve_expanded = false, i64 skip_preserve_prefix = 0,
                          const std::vector<f64>* leaf_size = nullptr, f64 preserve_max_iou = 1.0);

// Consensus IoU of every region -> [P] in [0, 1], over the views matched as in consensus_refine (with the same
// sqrt(visible vertex count) leaf weighting); ``leaf_size`` finite and >= 0. ``matched_weight`` (optional) receives
// per region the total view weight ``weight``(size) of its matched views: how many views the consensus rests on.
std::vector<f64> consensus_iou(const CorrIndex& index, const LeafSets& membership, const ViewWeight& weight,
                               const std::vector<f64>& leaf_size, f64 match_iou, ThreadPool* pool = nullptr,
                               std::vector<f64>* matched_weight = nullptr);

// Boundary crease fraction of every region -> [P]: the share of its outer mesh contacts (graph.hpp leaf_contacts)
// that are geometric creases (not ``safe``); 1 for a region without outer contact.
std::vector<f64> crease_fraction(const LeafSets& membership, const Csr<i64>& contacts,
                                 const CsrPattern& safe, ThreadPool* pool = nullptr);

// Geometric completion of the regions over the leaves no view observed (src/consensus/complete.cpp).
//
// A leaf without a visible vertex in any frame has no mask evidence: the 2D pipeline can neither merge it into a
// region nor reject it. attach_unobserved gives each such leaf a host among the observed leaves, following the mesh:
//   host[l] = l for an observed leaf (observed_leaf[l] != 0);
//   an unobserved leaf takes the host of the neighbour it shares the most mesh edges with among its neighbours that
//   have a host (ties: the lowest leaf index), in rounds until none changes (every round reads the hosts of the
//   previous one), so that a chain of unobserved leaves ends at an observed leaf; -1 without such a neighbour.
// Only neighbours across a ``safe`` connection (geometric_adjacency: convex or smooth) count: a concave crease
// usually separates two objects. ``contacts`` is the leaf contact matrix of the mesh edges (graph.hpp leaf_contacts).
// Sequential and deterministic.
std::vector<i32> attach_unobserved(const Csr<i64>& contacts, const std::vector<u8>& observed_leaf,
                                   const CsrPattern& safe);
// complete_regions -> the regions (same number and order) with the leaves attached to their members:
// region r becomes r | {l : host[l] in r}, so an attached leaf also stays in the regions it already belonged to.
// ``host`` [L] holds leaf indices or -1 (no host).
LeafSets complete_regions(const LeafSets& regions, const std::vector<i32>& host, ThreadPool* pool = nullptr);

// Mask lifts -> distinct per-mask leaf lifts (views in order, masks ascending): a mask lifts to the leaves it
// covers in its view, those of whose ``visible`` vertices at least min_cover * visible lie in the mask.
// ``min_cover`` > 0.
LeafSets lift_masks(const CorrList& corr, i32 num_leaves, f64 min_cover, ThreadPool* pool = nullptr);

}  // namespace ov3d
