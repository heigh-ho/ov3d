#include "ov3d/semantics.hpp"

#include <algorithm>
#include <map>

namespace ov3d {

std::vector<i64> cross_tier_representatives(const LeafSets& masks, i64 n_final, i64 n_hierarchy,
                                            const Mat<f64>& pre_nms_scores) {
  const i64 count = masks.size();
  if (n_final < 0 || n_final > count || n_hierarchy < 0 || n_hierarchy > count - n_final ||
      pre_nms_scores.rows != count || (count > 0 && pre_nms_scores.cols <= 0))
    throw ValueError("cross-tier validation needs tier boundaries and scores for the same pool");

  struct Group {
    i64 first_tier;
    bool cross_tier;
    i64 best;
    f64 best_score;
  };
  // Canonical sorted leaf lists uniquely identify a completed mask on the same partition.
  std::map<std::vector<i32>, Group> groups;
  std::vector<const Group*> membership;
  membership.reserve(count);
  for (i64 r = 0; r < count; ++r) {
    const i64 tier = r < n_final ? 0 : (r < n_final + n_hierarchy ? 1 : 2);
    const auto leaves = masks[r];
    const f64* row = pre_nms_scores.row(r);
    const f64 peak = *std::max_element(row, row + pre_nms_scores.cols);
    const auto pos = groups.try_emplace(std::vector<i32>(leaves.begin(), leaves.end()),
                                        Group{tier, false, r, peak});
    Group& group = pos.first->second;
    group.cross_tier |= tier != group.first_tier;
    if (peak > group.best_score) {
      group.best = r;
      group.best_score = peak;
    }
    membership.push_back(&group);
  }
  std::vector<i64> kept;
  for (i64 r = 0; r < count; ++r) {
    const Group& group = *membership[r];
    if (!group.cross_tier || r == group.best) kept.push_back(r);
  }
  return kept;
}

}  // namespace ov3d
