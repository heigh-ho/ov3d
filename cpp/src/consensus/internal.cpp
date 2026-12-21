// Shared machinery of the consensus module: validation, the leaf-major index over the per-view
// correspondences and the per-region consensus support.
#include "internal.hpp"

#include <string_view>
#include <unordered_set>

namespace ov3d {
namespace consensus_internal {

// ------------------------------------------------------------------------------------ validation
void check_leafsets(const LeafSets& s, const char* name) {
  const std::string n(name);
  if (s.num_leaves < 0) throw ValueError(n + ": num_leaves must be non-negative");
  if (s.indptr.empty() || s.indptr.front() != 0 || s.indptr.back() != static_cast<i64>(s.leaves.size()))
    throw ValueError(n + ": invalid indptr");
  // The whole indptr must be non-decreasing before any leaf is read: with front() == 0 and
  // back() == leaves.size() every range [indptr[r], indptr[r+1]) is then in bounds.
  for (i64 r = 0; r < s.size(); ++r)
    if (s.indptr[r + 1] < s.indptr[r]) throw ValueError(n + ": invalid indptr");
  for (i64 r = 0; r < s.size(); ++r) {
    const i64 b = s.indptr[r], e = s.indptr[r + 1];
    for (i64 i = b; i < e; ++i) {
      const i32 l = s.leaves[i];
      if (l < 0 || l >= s.num_leaves) throw ValueError(n + ": leaf index out of range");
      if (i > b && l <= s.leaves[i - 1]) throw ValueError(n + ": leaf sets must be sorted ascending and unique");
    }
  }
}

void check_view_weight(const ViewWeight& weight) {
  if (!(std::isfinite(weight.visible_ref) && weight.visible_ref > 0))
    throw ValueError("visible_ref must be finite and positive");
}

void check_leaf_size(const std::vector<f64>& leaf_size, i64 num_leaves) {
  if (static_cast<i64>(leaf_size.size()) != num_leaves) throw ValueError("leaf_size must have one entry per leaf");
  for (const f64 x : leaf_size)
    if (!(std::isfinite(x) && x >= 0)) throw ValueError("leaf_size must be finite and non-negative");
}

}  // namespace consensus_internal

// --------------------------------------------------------------------------- correspondence index
CorrIndex::CorrIndex(CorrList views, i32 nl, ThreadPool* pool)
    : corr(std::move(views)), num_views(static_cast<i32>(corr.size())), num_leaves(nl) {
  using namespace consensus_internal;
  const i32 V = num_views;
  const i64 L = nl;
  mask_offset.assign(static_cast<size_t>(V) + 1, 0);
  for (i32 v = 0; v < V; ++v) mask_offset[v + 1] = mask_offset[v] + corr[v]->num_masks;
  mask_view.resize(static_cast<size_t>(mask_offset[V]));
  for (i32 v = 0; v < V; ++v)
    std::fill(mask_view.begin() + mask_offset[v], mask_view.begin() + mask_offset[v + 1], v);

  // Visibility lists: views (ascending) in which each leaf has a non-zero kept-vertex count. Every
  // block of leaves is counted and filled by one task, scanning the views in order.
  const i64 nb = num_blocks(pool, L, 512);
  auto lo_of = [L, nb](i64 b) { return L * b / nb; };
  vis_ptr.assign(static_cast<size_t>(L) + 1, 0);
  parallel_for(pool, 0, nb, 1, [&](i64 b0, i64 b1) {
    for (i64 b = b0; b < b1; ++b)
      for (i32 v = 0; v < V; ++v) {
        const f64* ls = corr[v]->leaf_size.data();
        for (i64 l = lo_of(b), hi = lo_of(b + 1); l < hi; ++l) vis_ptr[l + 1] += ls[l] != 0.0;
      }
  });
  for (i64 l = 0; l < L; ++l) vis_ptr[l + 1] += vis_ptr[l];
  vis_view.resize(static_cast<size_t>(vis_ptr[L]));
  vis_size.resize(static_cast<size_t>(vis_ptr[L]));
  parallel_for(pool, 0, nb, 1, [&](i64 b0, i64 b1) {
    for (i64 b = b0; b < b1; ++b) {
      const i64 lo = lo_of(b), hi = lo_of(b + 1);
      std::vector<i64> fill(vis_ptr.begin() + lo, vis_ptr.begin() + hi);
      for (i32 v = 0; v < V; ++v) {
        const f64* ls = corr[v]->leaf_size.data();
        for (i64 l = lo; l < hi; ++l)
          if (ls[l] != 0.0) {
            vis_view[fill[l - lo]] = v;
            vis_size[fill[l - lo]++] = ls[l];
          }
      }
    }
  });

  // Hit lists: (global mask, count) pairs with a non-zero intersection, in (view, mask) order per
  // leaf. offset[v * L + l] = number of entries of leaf l in views before v (then a running cursor).
  std::vector<i32> offset(static_cast<size_t>(V) * static_cast<size_t>(L), 0);
  parallel_for(pool, 0, V, 1, [&](i64 v0, i64 v1) {
    for (i64 v = v0; v < v1; ++v) {
      const ViewCorr& c = *corr[v];
      i32* cnt = offset.data() + v * L;
      for (size_t i = 0; i < c.inter_leaf.size(); ++i) cnt[c.inter_leaf[i]] += c.inter_count[i] != 0.0;
    }
  });
  hit_ptr.assign(static_cast<size_t>(L) + 1, 0);
  parallel_for(pool, 0, nb, 1, [&](i64 b0, i64 b1) {
    for (i64 l = lo_of(b0), hi = lo_of(b1); l < hi; ++l) {
      i64 run = 0;
      for (i32 v = 0; v < V; ++v) {
        const i32 c = offset[static_cast<size_t>(v) * L + l];
        offset[static_cast<size_t>(v) * L + l] = static_cast<i32>(run);
        run += c;
      }
      hit_ptr[l + 1] = run;
    }
  });
  for (i64 l = 0; l < L; ++l) hit_ptr[l + 1] += hit_ptr[l];
  hit_mask.resize(static_cast<size_t>(hit_ptr[L]));
  hit_count.resize(static_cast<size_t>(hit_ptr[L]));
  parallel_for(pool, 0, V, 1, [&](i64 v0, i64 v1) {
    for (i64 v = v0; v < v1; ++v) {
      const ViewCorr& c = *corr[v];
      i32* cursor = offset.data() + v * L;
      for (i64 m = 0; m < c.num_masks; ++m)
        for (i64 i = c.inter_indptr[m]; i < c.inter_indptr[m + 1]; ++i) {
          if (c.inter_count[i] == 0.0) continue;
          const i32 l = c.inter_leaf[i];
          const i64 pos = hit_ptr[l] + cursor[l]++;
          hit_mask[pos] = static_cast<i32>(mask_offset[v] + m);
          hit_count[pos] = c.inter_count[i];
        }
    }
  });
}

namespace consensus_internal {

RegionGather::RegionGather(const CorrIndex& ix)
    : view_size(static_cast<size_t>(ix.num_views), 0.0),
      view_mark(static_cast<size_t>(ix.num_views), 0),
      mask_inter(static_cast<size_t>(ix.num_masks()), 0.0),
      mask_bits(static_cast<size_t>((ix.num_masks() + 63) / 64), 0) {}

// The region's size and mask intersections in every view.
void RegionGather::gather(const CorrIndex& ix, Span<const i32> leaves) {
  for (const i32 l : leaves) {
    for (i64 e = ix.vis_ptr[l]; e < ix.vis_ptr[l + 1]; ++e) {
      const i32 v = ix.vis_view[e];
      if (!view_mark[v]) {
        view_mark[v] = 1;
        views.push_back(v);
      }
      view_size[v] += ix.vis_size[e];
    }
    for (i64 e = ix.hit_ptr[l]; e < ix.hit_ptr[l + 1]; ++e) {
      const i32 g = ix.hit_mask[e];
      mask_bits[static_cast<size_t>(g >> 6)] |= u64{1} << (g & 63);
      mask_inter[g] += ix.hit_count[e];
    }
  }
  // The touched masks in ascending order: a scan of the bits (one per mask of the scene) instead of a sort.
  for (size_t q = 0; q < mask_bits.size(); ++q)
    for (u64 x = mask_bits[q]; x; x &= x - 1) masks.push_back(static_cast<i32>(q * 64 + __builtin_ctzll(x)));
}

void RegionGather::clear() {
  for (const i32 v : views) {
    view_size[v] = 0.0;
    view_mark[v] = 0;
  }
  views.clear();
  for (const i32 g : masks) {
    mask_inter[g] = 0.0;
    mask_bits[static_cast<size_t>(g >> 6)] = 0;
  }
  masks.clear();
}

// Per view: iou = inter / union (union = size + mask_size - inter; 0 where union <= 0), best = first
// maximum over the masks in ascending order. Masks without intersection have IoU 0, so the best mask is
// among the touched ones whenever best_iou > 0 (the only case that can be selected).
void select_views(const CorrIndex& ix, const RegionGather& g, const ViewWeight& weight, f64 match_iou,
                  std::vector<ViewMatch>& out) {
  out.clear();
  const auto& masks = g.masks;
  size_t i = 0;
  while (i < masks.size()) {
    const i32 v = ix.mask_view[masks[i]];
    const ViewCorr& c = *ix.corr[v];
    const f64 size = g.view_size[v];
    f64 best_iou = 0.0;
    i32 best = -1;
    for (; i < masks.size() && ix.mask_view[masks[i]] == v; ++i) {
      const i32 m = static_cast<i32>(masks[i] - ix.mask_offset[v]);
      const f64 inter = g.mask_inter[masks[i]];
      const f64 uni = (size + c.mask_size[m]) - inter;
      const f64 iou = uni > 0 ? inter / uni : 0.0;
      if (iou > best_iou) {
        best_iou = iou;
        best = m;
      }
    }
    if (best < 0 || !(best_iou >= match_iou)) continue;
    const f64 w = weight(size) * best_iou;
    if (w > 0) out.push_back({v, best, w});
  }
}

// Every selected view adds at most one term per leaf, in view order.
void support_at(const CorrList& corr, const std::vector<ViewMatch>& sel, const i32* leaves, i64 n, const i32* slot,
                f64* num, f64* den) {
  std::fill(num, num + n, 0.0);
  std::fill(den, den + n, 0.0);
  for (const ViewMatch& s : sel) {
    const ViewCorr& c = *corr[s.view];
    const f64* ls = c.leaf_size.data();
    const f64 w = s.weight;
    for (i64 i = 0; i < n; ++i) den[i] += w * std::sqrt(ls[leaves[i]]);
    for (i64 j = c.inter_indptr[s.mask]; j < c.inter_indptr[s.mask + 1]; ++j) {
      const i32 l = c.inter_leaf[j];
      const i32 k = slot[l];
      if (k < 0 || ls[l] <= 0) continue;
      num[k] += w * c.inter_count[j] / std::sqrt(ls[l]);
    }
  }
}

LeafSets dedupe_rows(i32 num_leaves, const std::vector<std::vector<i32>>& rows) {
  LeafSets out(num_leaves);
  std::unordered_set<std::string_view> seen;
  seen.reserve(rows.size() * 2);
  for (const auto& r : rows) {
    if (r.empty()) continue;
    const std::string_view key(reinterpret_cast<const char*>(r.data()), r.size() * sizeof(i32));
    if (seen.insert(key).second) out.push_back(r);
  }
  return out;
}

}  // namespace consensus_internal
}  // namespace ov3d
