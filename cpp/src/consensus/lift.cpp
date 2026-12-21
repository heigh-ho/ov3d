// Consensus: lift_masks.
#include "internal.hpp"
#include "ov3d/consensus.hpp"

namespace ov3d {
using namespace consensus_internal;

// lift_masks
//   cover = hits >= min_cover * visible;
//   distinct lifts in order of first occurrence (views in order, masks ascending).
// min_cover > 0: a leaf outside a mask's intersection row (inter == 0) is never covered.
LeafSets lift_masks(const CorrList& corr, i32 num_leaves, f64 min_cover, ThreadPool* pool) {
  const i64 V = static_cast<i64>(corr.size());
  std::vector<std::vector<std::vector<i32>>> per_view(static_cast<size_t>(V));
  parallel_for(pool, 0, V, 1, [&](i64 a, i64 b) {
    for (i64 v = a; v < b; ++v) {
      const ViewCorr& c = *corr[v];
      const f64* ls = c.leaf_size.data();
      for (i64 m = 0; m < c.num_masks; ++m) {
        std::vector<i32> lift;
        for (i64 e = c.inter_indptr[m]; e < c.inter_indptr[m + 1]; ++e) {
          const i32 l = c.inter_leaf[e];
          const f64 visible = ls[l];
          if (c.inter_count[e] >= min_cover * visible) lift.push_back(l);
        }
        if (!lift.empty()) per_view[v].push_back(std::move(lift));
      }
    }
  });
  std::vector<std::vector<i32>> rows;
  for (auto& lifts : per_view)
    for (auto& lift : lifts) rows.push_back(std::move(lift));
  return dedupe_rows(num_leaves, rows);
}

}  // namespace ov3d
