// SAI3D multi-stage region merging over the coarse partition's leaves.
//
// Every stage (one per threshold of thres_connect) grows regions of primitives (stage 0: the leaves,
// later: the previous stage's regions) by breadth-first search over their neighbour graph: a neighbour
// joins when its size-weighted mean mask affinity to the region reaches the stage's
// threshold. The last stage's regions are the instances; the regions of the earlier stages are the
// hierarchy seeds.
//
// Results are deterministic and independent of ``pool`` (null runs everything on the calling thread);
// concurrent calls are independent.
#pragma once

#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

struct Sai3dParams {
  std::vector<f64> thres_connect;  // per-stage affinity thresholds (non-empty)
  i32 max_neighbor_distance = 2;   // max(1, n) neighbour layers; layer k spans up to 2^k hops
  // Geometric connected-component decomposition of final instances along safe_geom: when an instance splits
  // into at least two connected components, those sub-components are appended to hierarchy.
  bool geom_cc = false;
};

// Throws ValueError for an empty thres_connect.
void validate(const Sai3dParams& params);

struct Sai3dStage {
  f64 threshold = 0;
  i64 primitives = 0;
  i64 regions = 0;
  bool all_zero_similarity = false;
};

struct Sai3dResult {
  std::vector<i64> leaf_instance;         // [L] 0-based instance id (the last stage's label - 1)
  LeafSets instances;                     // the leaves of every instance (instance ids ascending)
  // The regions of the stages before the last that are neither an instance nor a region of an earlier stage,
  // stage by stage in label order (plus deduplicated geometric connected components when enabled).
  LeafSets hierarchy;
  std::vector<Sai3dStage> stages;         // per-stage diagnostics
  i64 num_views = 0;
  f64 leaves_never_observed = 0;          // fraction of leaves without any count
  f64 direct_pairs_never_coobserved = 0;  // fraction of adjacent leaf pairs never seen together (NaN: no pair)
  std::vector<i32> failed_stages;         // stages whose pair similarities were all zero
};

// The pairs of a stage (its neighbour layers) and, for every entry (r, c) of their pattern, the position of (c, r).
// Stage 0's depend on the leaf adjacency alone: a scene computes them before its frames are distilled.
struct Sai3dPairs {
  CsrPattern pairs;
  std::vector<i64> transpose;
};
Sai3dPairs sai3d_pairs(const CsrPattern& leaf_adjacency, const Sai3dParams& params, ThreadPool* pool = nullptr);

// ``leaf_size``: vertices per leaf (L >= 1 entries, each >= 1). ``leaf_adjacency``: the symmetric L x L leaf
// pattern without diagonal, rows sorted and unique (geometry.hpp VertexKnn::leaf_adjacency). ``views``: per-view mask
// counts in view order (frame.hpp; views without columns only count in num_views). ``params`` must be valid (validate).
// ``stage0``: sai3d_pairs(leaf_adjacency, params) when computed ahead (null: computed here).
Sai3dResult sai3d_merge(const std::vector<f64>& leaf_size, CsrPattern leaf_adjacency,
                        const std::vector<const Sai3dViewCounts*>& views, const Sai3dParams& params,
                        ThreadPool* pool = nullptr, const CsrPattern* safe_geom = nullptr,
                        Sai3dPairs* stage0 = nullptr);

}  // namespace ov3d
