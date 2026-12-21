// partition_report: leaf statistics of a partition (see geometry.hpp).
#include <algorithm>
#include <utility>
#include <vector>

#include "ov3d/geometry.hpp"
#include "ov3d/util.hpp"

namespace ov3d {

PartitionReport partition_report(const Partition& p, const CsrPattern& adjacency) {
  const i64 L = p.num_leaves;
  if (!p.indexed() || adjacency.rows != L) throw ValueError("partition_report: needs the leaf index and adjacency");
  PartitionReport rep;
  rep.num_vertices = static_cast<i64>(p.point_to_leaf.size());
  rep.num_leaves = L;
  if (L == 0) return rep;
  std::vector<i64> sizes(static_cast<size_t>(L));
  for (i64 l = 0; l < L; ++l) {
    const i64 size = p.leaf_start[l + 1] - p.leaf_start[l];
    sizes[l] = size;
    rep.singleton_leaves += size == 1;
    rep.isolated_vertices += size == 1 && adjacency.indptr[l + 1] == adjacency.indptr[l];
  }
  rep.leaf_size_min = *std::min_element(sizes.begin(), sizes.end());
  rep.leaf_size_max = *std::max_element(sizes.begin(), sizes.end());
  rep.leaf_size_median = median(std::move(sizes));
  return rep;
}

}  // namespace ov3d
