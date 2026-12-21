// Consensus: consensus_refine and consensus_iou.
//
// The consensus support of a region (per leaf: num = sum_v w_v * sqrt(leaf_size_v) * cover_v,
// den = sum_v w_v * sqrt(leaf_size_v) over the views matching the region) is evaluated only on the few leaves
// the result depends on: the region's own leaves, their one-ring and the leaves of its best masks.
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

#include "internal.hpp"
#include "ov3d/consensus.hpp"

namespace ov3d {
using namespace consensus_internal;

namespace {

// Per-thread scratch: a leaf -> slot map (all -1 between uses) plus num/den buffers.
struct LeafSlots {
  std::vector<i32> slot;
  std::vector<i32> leaves;  // the requested leaves; slot[leaves[i]] == i once finalised
  std::vector<f64> num, den;
  explicit LeafSlots(i32 num_leaves) : slot(static_cast<size_t>(num_leaves), -1) {}
  void add(i32 l) {
    if (slot[l] < 0) {
      slot[l] = 0;
      leaves.push_back(l);
    }
  }
  // Sort the collected leaves and number them; size the value buffers.
  void finalise() {
    std::sort(leaves.begin(), leaves.end());
    for (size_t i = 0; i < leaves.size(); ++i) slot[leaves[i]] = static_cast<i32>(i);
    num.resize(leaves.size());
    den.resize(leaves.size());
  }
  void reset() {
    for (const i32 l : leaves) slot[l] = -1;
    leaves.clear();
  }
};

// Everything one region evaluation needs; leased per chunk of regions and left clean after each region.
struct RegionScratch {
  RegionGather g;
  std::vector<ViewMatch> sel;
  LeafSlots s;
  std::vector<u8> member, supported;  // per candidate leaf
  RegionScratch(const CorrIndex& ix, i32 num_leaves) : g(ix), s(num_leaves) {}
};

}  // namespace

// consensus_refine
//   support = num / den (0 where den == 0); seen = den > 0;
//   supported = (support >= theta) & seen
//   new = (old & (supported | ~seen)) | (~old & supported & reachable(old & supported))
// where reachable follows the (symmetric) geometry.
// Rows of matched regions with any leaf are deduplicated keeping the first occurrence.
LeafSets consensus_refine(const CorrIndex& ix, const LeafSets& membership, const CsrPattern& geometry,
                          const ViewWeight& weight, const ConsensusParams& params, ThreadPool* pool,
                          bool preserve_expanded, i64 skip_preserve_prefix, const std::vector<f64>* leaf_size,
                          f64 preserve_max_iou) {
  check_view_weight(weight);
  if (!std::isfinite(preserve_max_iou) || preserve_max_iou < 0.0 || preserve_max_iou > 1.0)
    throw ValueError("preserve_max_iou must be finite and in [0, 1]");
  const i32 L = membership.num_leaves;
  const CorrList& corr = ix.corr;
  const i64 P = membership.size();
  const f64 theta = params.theta;
  std::vector<std::vector<i32>> rows(static_cast<size_t>(P));
  std::vector<std::vector<i32>> extra(preserve_expanded ? static_cast<size_t>(P) : 0);
  ScratchPool<RegionScratch> scratch([&] { return std::make_unique<RegionScratch>(ix, L); });
  parallel_for(pool, 0, P, region_grain(pool, P), [&](i64 a, i64 b) {
    auto lease = scratch.acquire();
    RegionGather& g = lease->g;
    std::vector<ViewMatch>& sel = lease->sel;
    LeafSlots& s = lease->s;
    std::vector<u8>& keep = lease->member;
    std::vector<u8>& supported = lease->supported;
    for (i64 p = a; p < b; ++p) {
      const Span<const i32> old = membership[p];
      g.gather(ix, old);
      select_views(ix, g, weight, params.match_iou, sel);
      g.clear();
      if (sel.empty()) continue;  // not matched in any view
      // Only old leaves and their geometrically reachable neighbours can survive refinement.
      for (const i32 k : old) s.add(k);
      for (const i32 k : old)
        for (i64 e = geometry.indptr[k]; e < geometry.indptr[k + 1]; ++e) s.add(geometry.indices[e]);
      s.finalise();
      const i64 n = static_cast<i64>(s.leaves.size());
      support_at(corr, sel, s.leaves.data(), n, s.slot.data(), s.num.data(), s.den.data());
      supported.resize(static_cast<size_t>(n));
      for (i64 i = 0; i < n; ++i)
        supported[i] = s.den[i] > 0 && s.num[i] / s.den[i] >= theta;
      keep.assign(static_cast<size_t>(n), 0);
      for (const i32 k : old) {
        const i32 slot = s.slot[k];
        keep[slot] = supported[slot] || !(s.den[slot] > 0);
        if (!supported[slot]) continue;
        for (i64 e = geometry.indptr[k]; e < geometry.indptr[k + 1]; ++e) {
          const i32 neighbour = s.slot[geometry.indices[e]];
          if (supported[neighbour]) keep[neighbour] = 1;
        }
      }
      std::vector<i32>& row = rows[p];
      for (i64 i = 0; i < n; ++i)
        if (keep[i]) row.push_back(s.leaves[i]);
      // Non-destructive expansion: if every leaf of the validated seed survived and refinement strictly
      // expanded it into neighbours (within preserve_max_iou when bounded), retain the pre-expansion seed.
      if (preserve_expanded && p >= skip_preserve_prefix && old.size() < static_cast<i64>(row.size())) {
        bool all_kept = true;
        for (const i32 k : old) {
          if (!keep[s.slot[k]]) {
            all_kept = false;
            break;
          }
        }
        if (all_kept && preserve_max_iou < 1.0 && leaf_size != nullptr && static_cast<i64>(leaf_size->size()) == L) {
          f64 old_sz = 0.0, row_sz = 0.0;
          for (const i32 k : old) old_sz += (*leaf_size)[static_cast<size_t>(k)];
          for (const i32 k : row) row_sz += (*leaf_size)[static_cast<size_t>(k)];
          if (!(row_sz > 0.0) || (old_sz / row_sz) > preserve_max_iou) all_kept = false;
        }
        if (all_kept) extra[p].assign(old.begin(), old.end());
      }
      s.reset();
    }
  });
  if (preserve_expanded) {
    rows.reserve(static_cast<size_t>(2 * P));
    for (auto& e : extra)
      if (!e.empty()) rows.push_back(std::move(e));
  }
  return dedupe_rows(L, rows);
}

// consensus_iou: with support = num / den on the leaves where den > 0,
//   inside = sum over member leaves of support * leaf_size
//   union  = sum over leaves with den > 0 of max(support, member) * leaf_size
//   result = inside / union (0 where union <= 0)
// Every other leaf than the member leaves and the seen leaves of the best masks has support 0 and adds
// nothing, so both sums run over those candidate leaves only (ascending).
std::vector<f64> consensus_iou(const CorrIndex& ix, const LeafSets& membership, const ViewWeight& weight,
                               const std::vector<f64>& leaf_size, f64 match_iou, ThreadPool* pool,
                               std::vector<f64>* matched_weight) {
  check_leafsets(membership, "membership");
  check_view_weight(weight);
  const i32 L = membership.num_leaves;
  if (L != ix.num_leaves) throw ValueError("membership and views must share the leaves");
  const CorrList& corr = ix.corr;
  const i64 V = static_cast<i64>(corr.size()), P = membership.size();
  check_leaf_size(leaf_size, L);
  std::vector<f64> out(static_cast<size_t>(P), 0.0);
  if (matched_weight) matched_weight->assign(static_cast<size_t>(P), 0.0);
  if (P == 0 || V == 0) return out;  // nothing matched: inside = union = 0
  ScratchPool<RegionScratch> scratch([&] { return std::make_unique<RegionScratch>(ix, L); });
  parallel_for(pool, 0, P, region_grain(pool, P), [&](i64 a, i64 b) {
    auto lease = scratch.acquire();
    RegionGather& g = lease->g;
    std::vector<ViewMatch>& sel = lease->sel;
    LeafSlots& s = lease->s;
    std::vector<u8>& is_member = lease->member;
    for (i64 p = a; p < b; ++p) {
      const Span<const i32> member = membership[p];
      g.gather(ix, member);
      select_views(ix, g, weight, match_iou, sel);
      if (matched_weight) {  // in view order: independent of the pool
        f64 total = 0.0;
        for (const ViewMatch& m : sel) total += weight(g.view_size[m.view]);
        (*matched_weight)[p] = total;
      }
      g.clear();
      if (sel.empty()) continue;  // den = 0 everywhere -> union = 0 -> 0
      for (const i32 l : member) s.add(l);
      for (const ViewMatch& m : sel) {  // leaves where num can be non-zero
        const ViewCorr& c = *corr[m.view];
        for (i64 e = c.inter_indptr[m.mask]; e < c.inter_indptr[m.mask + 1]; ++e) {
          const i32 l = c.inter_leaf[e];
          if (c.leaf_size[l] > 0) s.add(l);
        }
      }
      s.finalise();
      const i64 n = static_cast<i64>(s.leaves.size());
      support_at(corr, sel, s.leaves.data(), n, s.slot.data(), s.num.data(), s.den.data());
      is_member.assign(static_cast<size_t>(n), 0);
      for (const i32 l : member) is_member[s.slot[l]] = 1;
      f64 inside = 0.0, uni = 0.0;
      for (i64 i = 0; i < n; ++i) {
        if (!(s.den[i] > 0)) continue;
        const f64 support = s.num[i] / s.den[i];
        const f64 size = leaf_size[s.leaves[i]];
        if (is_member[i]) {
          inside += support * size;
          uni += std::max(support, 1.0) * size;
        } else {
          uni += support * size;
        }
      }
      out[p] = uni > 0 ? inside / uni : 0.0;
      s.reset();
    }
  });
  return out;
}

}  // namespace ov3d
