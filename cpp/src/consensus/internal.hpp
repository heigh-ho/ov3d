// Private helpers of the consensus module: threading helpers, input validation, the per-region gathering
// over the leaf-major index of the correspondences (CorrIndex) and the per-region consensus support.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/consensus.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {
namespace consensus_internal {

// ------------------------------------------------------------------------------------ threading
// Chunk size giving every thread several chunks (dynamic load balancing of uneven regions).
inline i64 region_grain(ThreadPool* pool, i64 n) {
  return std::max<i64>(1, std::min<i64>(64, n / (8 * pool_workers(pool))));
}
// Number of contiguous blocks to split a range over (one task per thread and a few more).
inline i64 num_blocks(ThreadPool* pool, i64 n, i64 min_block) {
  return std::max<i64>(1, std::min<i64>(4 * pool_workers(pool), n / std::max<i64>(1, min_block)));
}

// Scratch objects reused by the chunks of one parallel loop: a chunk leases an object for its
// duration, so at most one object per concurrently running chunk is ever created. Objects must be
// returned in their clean state.
template <class T>
class ScratchPool {
 public:
  explicit ScratchPool(std::function<std::unique_ptr<T>()> make) : make_(std::move(make)) {}
  class Lease {
   public:
    Lease(ScratchPool& pool, std::unique_ptr<T> item) : pool_(pool), item_(std::move(item)) {}
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() { pool_.give_back(std::move(item_)); }
    T& operator*() const { return *item_; }
    T* operator->() const { return item_.get(); }

   private:
    ScratchPool& pool_;
    std::unique_ptr<T> item_;
  };
  Lease acquire() {
    std::unique_ptr<T> item;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!free_.empty()) {
        item = std::move(free_.back());
        free_.pop_back();
      }
    }
    return Lease(*this, item ? std::move(item) : make_());
  }

 private:
  void give_back(std::unique_ptr<T> item) {
    std::lock_guard<std::mutex> lock(mutex_);
    free_.push_back(std::move(item));
  }
  std::function<std::unique_ptr<T>()> make_;
  std::mutex mutex_;
  std::vector<std::unique_ptr<T>> free_;
};

// ----------------------------------------------------------------------------------- validation
// LeafSets must be canonical: leaves strictly ascending inside each set and in [0, num_leaves).
void check_leafsets(const LeafSets& s, const char* name);
// visible_ref finite and > 0.
void check_view_weight(const ViewWeight& weight);
// A scene leaf_size: num_leaves finite, non-negative entries.
void check_leaf_size(const std::vector<f64>& leaf_size, i64 num_leaves);

// ---------------------------------------------------------------------- per-region gathering
// Per-thread scratch holding one region's per-view sizes (sum of leaf_size_v over its leaves) and
// per-mask intersections. All values are exact integer sums.
struct RegionGather {
  std::vector<f64> view_size;   // [V]
  std::vector<u8> view_mark;    // [V]
  std::vector<i32> views;       // touched views (unordered)
  std::vector<f64> mask_inter;  // [G]
  std::vector<u64> mask_bits;   // [ceil(G / 64)] touched masks
  std::vector<i32> masks;       // touched global masks, ascending after gather()

  explicit RegionGather(const CorrIndex& ix);
  void gather(const CorrIndex& ix, Span<const i32> leaves);
  void clear();
};

// One view selected for a region: best mask and weight w > 0.
struct ViewMatch {
  i32 view;
  i32 mask;
  f64 weight;
};

// Per-view selection for one region (views in order): best = first mask of maximal IoU (masks
// ascending), w = weight(size) * best_iou, kept when best_iou >= match_iou and w > 0.
void select_views(const CorrIndex& ix, const RegionGather& g, const ViewWeight& weight, f64 match_iou,
                  std::vector<ViewMatch>& out);

// Consensus support of one region at ``n`` distinct leaves (any order), over its selected views in
// view order: num[i] += w * inter / sqrt(leaf_size_v) where leaf i is in the view's best mask, and
// den[i] += w * sqrt(leaf_size_v), discounting views that only see a sliver of the leaf (leaf_size_v == 0 adds 0).
// ``slot[leaf]`` is the position of the leaf in ``leaves`` or -1 (every leaf of the best masks is looked up).
void support_at(const CorrList& corr, const std::vector<ViewMatch>& sel, const i32* leaves, i64 n, const i32* slot,
                f64* num, f64* den);

// Deduplicate rows (sorted leaf lists) keeping the first occurrence; returns the kept rows as LeafSets.
LeafSets dedupe_rows(i32 num_leaves, const std::vector<std::vector<i32>>& rows);

}  // namespace consensus_internal
}  // namespace ov3d
