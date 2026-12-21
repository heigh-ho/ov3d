// Fusion: per-leaf / per-region labelling, class hypotheses and soft class NMS.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "internal.hpp"
#include "ov3d/consensus.hpp"
#include "ov3d/row_set.hpp"
#include "ov3d/semantics.hpp"
#include "ov3d/timing.hpp"
#include "ov3d/util.hpp"

namespace ov3d {

using semantics_detail::dynamic_for;

namespace {

constexpr i8 kParent = 2, kAbstain = 3;  // types.SourceLevel

// Fast dyadic power for class concentration exponent.
inline f64 conc_power(f64 x, f64 p) {
  if (p == 0.125) return std::sqrt(std::sqrt(std::sqrt(x)));
  if (p == 0.5) return std::sqrt(x);
  return power(x, p);
}

// Soft-NMS decay for overlapping same-class regions (a selected before b), with optional asymmetric containment.
inline f64 soft_nms_decay(f64 sa, f64 sb, f64 inter, f64 sigma, f64 contain_alpha) {
  f64 eff = inter / std::max(1e-9, sa + sb - inter);
  if (contain_alpha > 0.0 && sb > 0.0 && sb < sa) eff = std::max(eff, contain_alpha * (inter / sb));
  return std::exp(-(eff * eff) / sigma);
}

// Per-(region, class) hypothesis score combining rank weighting and Bayes L1 class concentration.
inline f64 score_hypothesis(f64 val, f64 reference, f64 row_sum, const FusionParams& params) {
  f64 s = (params.rank_weight && reference > 0.0) ? val * (val / reference) : val;
  if (params.class_conc_power > 0.0 && row_sum > 0.0) s *= conc_power(val / row_sum, params.class_conc_power);
  return s;
}

// Validity uses raw evidence, including for rows whose normalization weight is zero.
std::vector<u8> positive_evidence(const Mat<f64>& sums) {
  std::vector<u8> valid(static_cast<size_t>(sums.rows), 0);
  for (i64 r = 0; r < sums.rows; ++r)
    for (i64 c = 0; c < sums.cols && !valid[r]; ++c) valid[r] = sums(r, c) > 0;
  return valid;
}

// Label groups of hypotheses: ``order`` holds hypothesis indices grouped by label (labels ascending,
// indices ascending inside a group); group g is order[bounds[g] .. bounds[g + 1]).
void label_groups(const std::vector<i64>& label, std::vector<i64>& order, std::vector<i64>& bounds) {
  const i64 H = static_cast<i64>(label.size());
  // Compact nonnegative IDs can be grouped in linear time while preserving
  // the original order within each label.
  if (H > 0) {
    const auto [lo, hi] = std::minmax_element(label.begin(), label.end());
    if (*lo >= 0 && *hi < H) {
      std::vector<i64> next(static_cast<size_t>(*hi) + 1, 0);
      for (i64 c : label) ++next[c];
      bounds.assign(1, 0);
      for (i64& count : next) {
        const i64 start = bounds.back();
        if (count > 0) bounds.push_back(start + count);
        count = start;
      }
      order.resize(static_cast<size_t>(H));
      for (i64 i = 0; i < H; ++i) order[next[label[i]]++] = i;
      return;
    }
  }
  order = argsort(label.data(), H);
  bounds.assign(1, 0);
  for (i64 k = 1; k < H; ++k)
    if (label[order[k]] != label[order[k - 1]]) bounds.push_back(k);
  bounds.push_back(H);
}

void check_hypotheses(const Hypotheses& h, const RegionOverlap& overlap) {
  if (h.label.size() != h.instance.size() || h.score.size() != h.instance.size())
    throw ValueError("hypotheses must have matching instance, label and score arrays");
  for (i64 x : h.instance)
    if (x < 0 || x >= overlap.num_regions()) throw ValueError("hypothesis instance index out of range");
  for (f32 s : h.score)
    if (std::isnan(s)) throw ValueError("hypothesis scores must not be NaN");
}

// One synchronous vote across leaf boundaries. Long, smooth contacts carry more evidence;
// a confident leaf keeps its class unless adjacent leaves provide stronger support.
// A relabelled leaf gets source PARENT and keeps its score (0 for a leaf that had no label).
void refine_leaf_labels(const Csr<i64>& contacts, const std::vector<f64>& weights, f64 strength,
                        std::vector<i64>& labels, const std::vector<f32>& scores, std::vector<i8>& sources,
                        ThreadPool* pool) {
  const i64 L = static_cast<i64>(labels.size());
  if (contacts.rows != L || contacts.cols != L || static_cast<i64>(contacts.indptr.size()) != L + 1 ||
      contacts.indptr.front() != 0 || contacts.indptr.back() != contacts.nnz())
    throw ValueError("contacts must be an L x L CSR matrix");
  for (i64 l = 0; l < L; ++l)
    if (contacts.indptr[l + 1] < contacts.indptr[l]) throw ValueError("contacts has invalid indptr");
  if (static_cast<i64>(weights.size()) != contacts.nnz())
    throw ValueError("boundary_weights must match contacts.nnz()");
  for (const i32 nb : contacts.indices)
    if (nb < 0 || nb >= L) throw ValueError("contacts column index out of range [0, num_leaves)");
  std::vector<f64> confidence(static_cast<size_t>(L));
  for (i64 l = 0; l < L; ++l) confidence[l] = std::sqrt(std::max(1e-4f, scores[l]));
  std::vector<i64> next = labels;
  parallel_for(pool, 0, L, 64, [&](i64 begin, i64 end) {
    std::vector<std::pair<i64, f64>> support;
    for (i64 l = begin; l < end; ++l) {
      f64 contact = 0.0;
      support.clear();
      for (i64 e = contacts.indptr[l]; e < contacts.indptr[l + 1]; ++e) {
        const f64 w = weights[static_cast<size_t>(e)];
        if (w == 0.0) continue;
        contact += w;
        const i32 nb = contacts.indices[e];
        const i64 c = labels[nb];
        if (c < 0) continue;
        const f64 val = w * confidence[nb];
        auto it = std::find_if(support.begin(), support.end(), [c](const auto& p) { return p.first == c; });
        if (it != support.end()) {
          it->second += val;
        } else {
          support.emplace_back(c, val);
        }
      }
      const f64 scale = strength / std::max(1.0, contact);
      const i64 original = labels[l];
      i64 best = original;
      f64 best_vote = confidence[l];
      for (const auto& [c, value] : support) {
        const f64 total = scale * value + (c == original ? confidence[l] : 0.0);
        if (total > best_vote || (total == best_vote && (best < 0 || c < best))) {
          best_vote = total;
          best = c;
        }
      }
      if (best != original) {
        next[l] = best;
        sources[l] = kParent;
      }
    }
  });
  labels = std::move(next);
}

}  // namespace

// ------------------------------------------------------------------------------------------- helpers

Mat<f64> class_scores(const Mat<f64>& sums, const std::vector<f64>& weights, ThreadPool* pool) {
  if (static_cast<i64>(weights.size()) != sums.rows) throw ValueError("weights must have one entry per row of sums");
  Mat<f64> out(sums.rows, sums.cols, 0.0);
  class_scores_into(sums, weights, out, pool);
  return out;
}

void class_scores_into(const Mat<f64>& sums, const std::vector<f64>& weights, Mat<f64>& out, ThreadPool* pool) {
  if (static_cast<i64>(weights.size()) != sums.rows) throw ValueError("weights must have one entry per row of sums");
  if (out.rows > sums.rows || out.cols != sums.cols) throw ValueError("class scores must have the columns of sums");
  auto run_range = [&](i64 a, i64 b) {
    for (i64 i = a; i < b; ++i) {
      const f64 w = weights[static_cast<size_t>(i)];
      if (!(w > 0)) continue;
      const f64* s = sums.row(i);
      f64* o = out.row(i);
      for (i64 c = 0; c < sums.cols; ++c) o[c] = s[c] / w;
    }
  };
  if (pool && out.rows * out.cols >= 32768) {
    const i64 grain = std::max<i64>(16, 16384 / std::max<i64>(1, out.cols));
    parallel_for(pool, 0, out.rows, grain, run_range);
  } else {
    run_range(0, out.rows);
  }
}

// ------------------------------------------------------------------------------- best_region_labels

void best_region_labels(const LeafSets& regions, const Mat<f64>& sums, const std::vector<f64>& weights,
                        std::vector<i64>& leaf_class, std::vector<f64>& leaf_fit,
                        const std::vector<i64>* decision, const std::vector<f64>* row_scale,
                        const CorrIndex* local_evidence, ThreadPool* pool, const std::vector<f64>* class_scale,
                        i64 max_regions) {
  regions.check_indptr("regions");
  if (max_regions > regions.size()) throw ValueError("max_regions exceeds regions.size()");
  const i64 k = max_regions >= 0 ? max_regions : regions.size();
  const i32 L = regions.num_leaves;
  const i64 C = sums.cols;
  if (sums.rows < k || static_cast<i64>(weights.size()) < k)
    throw ValueError("region evidence must have one row per region");
  if (decision && static_cast<i64>(decision->size()) < k)
    throw ValueError("decisions must have one entry per region");
  if (row_scale && static_cast<i64>(row_scale->size()) < k)
    throw ValueError("row_scale must have one entry per region");
  if (class_scale && !class_scale->empty() && static_cast<i64>(class_scale->size()) != C)
    throw ValueError("class_scale must have one entry per class");
  if (k > 0 && C == 0) throw ValueError("region evidence needs at least one class");
  const bool use_scale = class_scale != nullptr && !class_scale->empty();
  if (decision) {
    for (i64 r = 0; r < k; ++r) {
      const i64 cls = (*decision)[static_cast<size_t>(r)];
      if (cls < -1 || cls >= C) throw ValueError("decision class index out of range");
    }
  }
  std::vector<f64> fit(static_cast<size_t>(k), 0.0);
  std::vector<i64> best_class(static_cast<size_t>(k), -1);
  auto compute_fit = [&](i64 a, i64 b) {
    for (i64 r = a; r < b; ++r) {
      const f64* row = sums.row(r);
      i64 arg = 0;
      f64 best_val = 0.0;
      if (use_scale) {
        best_val = row[0] * (*class_scale)[0];
        for (i64 c = 1; c < C; ++c) {
          const f64 v = row[c] * (*class_scale)[c];
          if (v > best_val) {
            best_val = v;
            arg = c;
          }
        }
      } else {
        arg = argmax(row, C);
        best_val = row[arg];
      }
      i64 cls = decision ? (*decision)[static_cast<size_t>(r)] : arg;
      if (use_scale && cls >= 0 && (*class_scale)[static_cast<size_t>(cls)] == 0.0) cls = best_val > 0.0 ? arg : -1;
      best_class[static_cast<size_t>(r)] = cls;
      if (cls >= 0 && weights[static_cast<size_t>(r)] > 0) {
        const f64 scale = row_scale ? (*row_scale)[static_cast<size_t>(r)] : 1.0;
        fit[static_cast<size_t>(r)] = (best_val * scale) / weights[static_cast<size_t>(r)];
      }
    }
  };
  if (pool && k * C >= 32768) {
    const i64 grain = std::max<i64>(16, 16384 / std::max<i64>(1, C));
    parallel_for(pool, 0, k, grain, compute_fit);
  } else {
    compute_fit(0, k);
  }
  // For every leaf the member region with the largest fit (ties: the lowest region index).
  std::vector<i64> best(static_cast<size_t>(L), -1);
  for (i64 r = 0; r < k; ++r) {
    for (i32 l : regions[r]) {
      if (l < 0 || l >= L) throw ValueError("region leaf index out of range");
      if (best[l] < 0 || fit[r] > fit[best[l]]) best[l] = r;
    }
  }
  // A fitted object can include surface patches of a neighboring object. Compare
  // competing region labels against the masks that actually covered each leaf.
  if (local_evidence) {
    const CorrIndex& obs = *local_evidence;
    if (obs.num_leaves != L) throw ValueError("local class evidence must use the region partition");
    for (const ViewCorr* view : obs.corr)
      if (view->num_masks > 0 && (view->posterior.rows != view->num_masks || view->posterior.cols != C ||
                                 static_cast<i64>(view->posterior.data.size()) != view->posterior.rows * C))
        throw ValueError("local class evidence must have one posterior per mask and class");
    std::vector<i64> runner(static_cast<size_t>(L), -1);
    std::vector<f64> runner_fit(static_cast<size_t>(L), 0.0);
    for (i64 r = 0; r < k; ++r) {
      if (!(fit[r] > 0)) continue;
      for (i32 l : regions[r]) {
        const i64 w = best[l];
        if (best_class[r] == best_class[w]) continue;
        if (fit[r] > runner_fit[l]) {
          runner[l] = r;
          runner_fit[l] = fit[r];
        }
      }
    }
    // Normalize by the projected mask's extent. A room-spanning mask
    // contributes less local evidence per covered vertex than a compact mask.
    std::vector<f64> specificity(static_cast<size_t>(obs.num_masks()));
    for (i64 m = 0; m < obs.num_masks(); ++m) {
      const i32 v = obs.mask_view[m];
      specificity[m] = 1.0 / std::sqrt(std::max(1.0, obs.corr[v]->mask_size[m - obs.mask_offset[v]]));
    }
    parallel_for(pool, 0, L, 128, [&](i64 begin, i64 end) {
      for (i64 l = begin; l < end; ++l) {
        const i64 r = runner[l], w = best[l];
        if (r < 0 || w < 0 || best_class[w] < 0 || best_class[r] < 0) continue;
        f64 local_w = 1.0, local_r = 1.0;
        const f64 sw = use_scale ? (*class_scale)[best_class[w]] : 1.0;
        const f64 sr = use_scale ? (*class_scale)[best_class[r]] : 1.0;
        for (i64 i = obs.hit_ptr[l]; i < obs.hit_ptr[l + 1]; ++i) {
          const i32 mask = obs.hit_mask[i], view = obs.mask_view[mask];
          const ViewCorr& corr = *obs.corr[view];
          const f32* posterior = corr.posterior.row(mask - obs.mask_offset[view]);
          const f64 weight = obs.hit_count[i] * specificity[mask];
          local_w += weight * posterior[best_class[w]] * sw;
          local_r += weight * posterior[best_class[r]] * sr;
        }
        // Keep the region decision when local observations are absent or neutral.
        if (local_r > local_w && runner_fit[l] * local_r > fit[w] * local_w) best[l] = r;
      }
    });
  }
  leaf_class.assign(static_cast<size_t>(L), -1);
  leaf_fit.assign(static_cast<size_t>(L), 0.0);
  for (i32 l = 0; l < L; ++l) {
    const i64 r = best[l];
    if (r < 0 || !(fit[r] > 0)) continue;
    leaf_class[l] = best_class[r];
    leaf_fit[l] = fit[r];
  }
}

// ---------------------------------------------------------------------------------- fuse_semantics

void fuse_semantics(const Partition& partition, const std::vector<i64>& class_ids, const FusionParams& params,
                    const std::vector<i64>& leaf_class, const std::vector<f64>& leaf_fit, SemanticOutput& semantic,
                    ThreadPool* pool, bool output_semantic, StageTimes* times, const Csr<i64>* contacts,
                    const std::vector<f64>* boundary_weights, std::vector<i32>* final_leaf_labels) {
  const auto& p2l = partition.point_to_leaf;
  const i64 N = static_cast<i64>(p2l.size());
  const i32 L = partition.num_leaves;
  const i64 C = static_cast<i64>(class_ids.size());
  if (static_cast<i64>(leaf_class.size()) != L || static_cast<i64>(leaf_fit.size()) != L)
    throw ValueError("region labels must have one entry per leaf");
  if (C == 0) throw ValueError("class_ids must not be empty");
  for (i32 l = 0; l < L; ++l)
    if (leaf_class[l] >= C) throw ValueError("region labels must index the configured classes");

  semantic = SemanticOutput();
  if (!output_semantic && !final_leaf_labels) return;
  ScopedStage s(times, "vertex_fusion");
  std::vector<i64> leaf_cls(static_cast<size_t>(L), -1);
  std::vector<f32> leaf_score(static_cast<size_t>(L), 0.0f);
  std::vector<i8> leaf_source(static_cast<size_t>(L), kAbstain);
  for (i32 l = 0; l < L; ++l) {
    if (leaf_class[l] < 0) continue;
    leaf_cls[l] = leaf_class[l];
    leaf_score[l] = static_cast<f32>(leaf_fit[l]);
    leaf_source[l] = kParent;
  }
  if (contacts && boundary_weights && params.neighbor_strength > 0)
    refine_leaf_labels(*contacts, *boundary_weights, params.neighbor_strength, leaf_cls, leaf_score, leaf_source, pool);
  std::vector<i32> leaf_label(static_cast<size_t>(L), -1);
  for (i32 l = 0; l < L; ++l)
    if (leaf_cls[l] >= 0) leaf_label[l] = static_cast<i32>(class_ids[leaf_cls[l]]);
  if (output_semantic) {
    semantic.labels.resize(static_cast<size_t>(N));
    semantic.scores.resize(static_cast<size_t>(N));
    semantic.source_level.resize(static_cast<size_t>(N));
    parallel_for(pool, 0, N, 1 << 16, [&](i64 a, i64 b) {
      for (i64 v = a; v < b; ++v) {
        const i32 l = p2l[v];
        semantic.labels[v] = leaf_label[l];
        semantic.scores[v] = leaf_score[l];
        semantic.source_level[v] = leaf_source[l];
      }
    });
  }
  if (final_leaf_labels) *final_leaf_labels = std::move(leaf_label);
}

// ------------------------------------------------------------------------------------ RegionOverlap

RegionOverlap::RegionOverlap(const LeafSets& every, const std::vector<f64>& leaf_size, ThreadPool* pool,
                             f64 nms_sigma, f64 nms_contain_alpha) {
  every.check_indptr("regions");
  const i64 P = every.size();
  const i32 L = every.num_leaves;
  if (static_cast<i64>(leaf_size.size()) != L) throw ValueError("leaf_size must have one entry per leaf");
  for (f64 s : leaf_size)
    if (!(s >= 0) || !std::isfinite(s)) throw ValueError("leaf sizes must be finite and non-negative");
  // Inverted index leaf -> regions (regions ascending).
  std::vector<i64> lstart(static_cast<size_t>(L) + 1, 0);
  for (i64 r = 0; r < P; ++r) {
    for (i32 l : every[r]) {
      if (l < 0 || l >= L) throw ValueError("region leaf index out of range");
      ++lstart[static_cast<size_t>(l) + 1];
    }
  }
  for (i32 l = 0; l < L; ++l) lstart[l + 1] += lstart[l];
  std::vector<i32> lregions(static_cast<size_t>(lstart[L]));
  {
    std::vector<i64> pos(lstart.begin(), lstart.end() - 1);
    for (i64 r = 0; r < P; ++r)
      for (i32 l : every[r]) lregions[pos[l]++] = static_cast<i32>(r);
  }
  // Row a: for its leaves in ascending order, add the leaf's size to every region sharing the leaf
  // (a dense accumulator per worker, reset through the list of touched regions).
  struct Scratch {
    std::vector<f64> acc;
    RowSet touched;
  };
  std::vector<std::vector<i32>> rows_idx(static_cast<size_t>(P));
  std::vector<std::vector<f64>> rows_val(static_cast<size_t>(P));
  size_.assign(static_cast<size_t>(P), 0.0);
  auto make = [P] {
    return Scratch{std::vector<f64>(static_cast<size_t>(P), 0.0), RowSet(P)};
  };
  dynamic_for(pool, P, make, [&](Scratch& s, i64 a) {
    f64 sz = 0.0;
    for (i32 l : every[a]) {
      const f64 add = leaf_size[l];
      sz += add;
      for (i64 t = lstart[l]; t < lstart[l + 1]; ++t) {
        const i32 b = lregions[t];
        if (s.acc[b] == 0.0) s.touched.add(b);  // the set also deduplicates zero-size leaves
        s.acc[b] += add;
      }
    }
    auto& idx = rows_idx[a];
    auto& val = rows_val[a];
    s.touched.flush(idx, -1);
    val.reserve(idx.size());
    for (const i32 b : idx) {
      val.push_back(s.acc[b]);
      s.acc[b] = 0.0;
    }
    size_[a] = sz;
  });
  indptr_.assign(static_cast<size_t>(P) + 1, 0);
  for (i64 a = 0; a < P; ++a) indptr_[a + 1] = indptr_[a] + static_cast<i64>(rows_idx[a].size());
  index_.resize(static_cast<size_t>(indptr_[P]));
  value_.resize(static_cast<size_t>(indptr_[P]));
  if (nms_sigma > 0.0 && std::isfinite(nms_sigma) && std::isfinite(nms_contain_alpha) &&
      nms_contain_alpha >= 0.0 && nms_contain_alpha <= 1.0) {
    decay_.resize(static_cast<size_t>(indptr_[P]));
    decay_sigma_ = nms_sigma;
    decay_contain_alpha_ = nms_contain_alpha;
  }
  const bool fill_decay = !decay_.empty();
  parallel_for(pool, 0, P, 64, [&](i64 begin, i64 end) {
    for (i64 a = begin; a < end; ++a) {
      const i64 off = indptr_[a];
      const i64 len = static_cast<i64>(rows_idx[a].size());
      if (len > 0) {
        std::memcpy(index_.data() + off, rows_idx[a].data(), static_cast<size_t>(len) * sizeof(i32));
        std::memcpy(value_.data() + off, rows_val[a].data(), static_cast<size_t>(len) * sizeof(f64));
      }
      if (fill_decay) {
        const f64 sa = size_[static_cast<size_t>(a)];
        for (i64 k = 0; k < len; ++k) {
          decay_[static_cast<size_t>(off + k)] =
              soft_nms_decay(sa, size_[static_cast<size_t>(rows_idx[a][static_cast<size_t>(k)])],
                             rows_val[a][static_cast<size_t>(k)], decay_sigma_, decay_contain_alpha_);
        }
      }
      std::vector<i32>().swap(rows_idx[a]);
      std::vector<f64>().swap(rows_val[a]);
    }
  });
}

// -------------------------------------------------------------------------------------------- NMS

namespace {

// Tournament tree over the alive hypotheses of a group: the winner is the first maximum in group order
// (internal nodes keep the left, earlier, winner on ties).
struct Tournament {
  i64 size = 1;
  std::vector<i32> node;  // winner position of the subtree or -1
  const f64* value = nullptr;

  void build(const f64* v, i64 n) {
    value = v;
    size = 1;
    while (size < n) size <<= 1;
    node.assign(static_cast<size_t>(2 * size), -1);
    for (i64 j = 0; j < n; ++j) node[size + j] = static_cast<i32>(j);
    for (i64 i = size - 1; i >= 1; --i) node[i] = combine(node[2 * i], node[2 * i + 1]);
  }
  i32 combine(i32 a, i32 b) const {  // a precedes b
    if (a < 0) return b;
    if (b < 0) return a;
    return value[b] > value[a] ? b : a;
  }
  void refresh(i64 j, bool alive) {
    i64 i = size + j;
    node[i] = alive ? static_cast<i32>(j) : -1;
    for (i >>= 1; i >= 1; i >>= 1) {
      // If an unchanged sibling still wins, every ancestor sees the same winner and score.
      const i32 winner = combine(node[2 * i], node[2 * i + 1]);
      if (winner != j && winner == node[i]) break;
      node[i] = winner;
    }
  }
  i32 winner() const { return node[1]; }
};

void independent_top1_nms(Hypotheses& top, const std::vector<i64>& primary, const std::vector<i64>& ids,
                          UninitVector<f64>& candidates, const RegionOverlap& overlap,
                          const FusionParams& params, ThreadPool* pool);

// What the top-2 scan of a candidate row gives: over row[pc], then the other classes ascending, ``ns`` and ``nc``
// follow each strictly greater value and ``sb`` keeps the runner-up. That is the row's maximum, its first position in
// that order and the maximum of the other positions; vector passes take them when no value is NaN or zero (then the
// values alone decide).
void dense_top2(const f64* row, i64 C, i64 pc, i64& nc, f64& ns, f64& sb) {
  const f64 neg_inf = -std::numeric_limits<f64>::infinity();
#if defined(__AVX2__)
  // The maximum of row[a, b) and ``init``; ``unordered`` collects NaN lanes.
  auto range_max = [row](i64 a, i64 b, f64 init, __m256d& unordered) {
    __m256d acc = _mm256_set1_pd(init);
    i64 d = a;
    for (; d + 4 <= b; d += 4) {
      const __m256d v = _mm256_loadu_pd(row + d);
      acc = _mm256_max_pd(acc, v);
      unordered = _mm256_or_pd(unordered, _mm256_cmp_pd(v, v, _CMP_UNORD_Q));
    }
    alignas(32) f64 lane[4];
    _mm256_store_pd(lane, acc);
    f64 m = std::max(std::max(lane[0], lane[1]), std::max(lane[2], lane[3]));
    for (; d < b; ++d) {
      if (std::isnan(row[d])) unordered = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
      m = std::max(m, row[d]);
    }
    return m;
  };
  if (C >= 16) {
    __m256d unordered = _mm256_setzero_pd();
    const f64 m = range_max(0, C, neg_inf, unordered);
    if (_mm256_movemask_pd(unordered) == 0 && m != 0.0) {
      i64 at = pc;
      if (row[pc] != m) {
        at = 0;
        while (row[at] != m) ++at;
      }
      const f64 second = range_max(at + 1, C, range_max(0, at, neg_inf, unordered), unordered);
      if (second != 0.0) {
        nc = at;
        ns = row[at];
        sb = second;
        return;
      }
    }
  }
#endif
  nc = pc;
  ns = row[pc];
  sb = neg_inf;
  for (i64 d = 0; d < C; ++d) {
    if (d == pc) continue;
    const f64 v = row[d];
    if (v > ns) {
      sb = ns;
      ns = v;
      nc = d;
    } else if (v > sb) {
      sb = v;
    }
  }
}

// Both alternatives start with the same double-precision (region, class) scores. Joint selection
// lets only the committed class suppress other regions; independent selection decides after suppression.
void multiclass_top1_nms(Hypotheses& top, const std::vector<i64>& top1_class, const Mat<f64>& cs,
                         const std::vector<i64>& ids, const RegionOverlap& overlap, const FusionParams& params,
                         ThreadPool* pool, ExtentValidation* validation) {
  check_hypotheses(top, overlap);
  if (!(params.nms_sigma > 0) || !std::isfinite(params.nms_sigma))
    throw ValueError("soft NMS needs finite sigma > 0");
  if (!std::isfinite(params.nms_contain_alpha) || params.nms_contain_alpha < 0.0 || params.nms_contain_alpha > 1.0)
    throw ValueError("soft NMS containment alpha must be finite and in [0, 1]");
  const i64 n = top.size(), C = cs.cols;
  if (validation) {
    validation->ranking_class_scores = cs;
    validation->pre_nms_scores = Mat<f64>(cs.rows, C);
  }
  if (n == 0) return;
  if (n > std::numeric_limits<i32>::max()) throw ValueError("too many Top-1 NMS candidates");
  std::vector<i64> slot(static_cast<size_t>(overlap.num_regions()), -1);
  for (i64 i = 0; i < n; ++i) slot[top.instance[i]] = i;
  const f64 neg_inf = -std::numeric_limits<f64>::infinity();
  UninitVector<f64> cand(static_cast<size_t>(n) * static_cast<size_t>(C));
  std::vector<i64> best_c(static_cast<size_t>(n), -1);
  std::vector<f64> best_score(static_cast<size_t>(n), neg_inf);
  std::vector<f64> second_best(static_cast<size_t>(n), neg_inf);
  std::vector<i64> act_ptr(static_cast<size_t>(n) + 1, 0);
  std::vector<u8> dense_row(static_cast<size_t>(n), 0);
  const bool use_conc = params.class_conc_power > 0.0;
  parallel_for(pool, 0, n, 16, [&](i64 a, i64 b) {
    for (i64 i = a; i < b; ++i) {
      const i64 row = top.instance[i], pc = top1_class[row];
      const f64* values = cs.row(row);
      const f64 primary = values[pc];
      const f64 base = top.score[i];
      best_c[i] = pc;
      best_score[i] = base;
      f64* out = cand.data() + static_cast<size_t>(i) * static_cast<size_t>(C);
      if (!(base > 0.0) || !(primary > 0.0)) {
        std::fill(out, out + C, neg_inf);
        out[pc] = base;
        continue;
      }
      f64 sb = neg_inf;
      i64 acnt = 0;
      for (i64 c = 0; c < C; ++c) {
        if (c == pc) {
          out[c] = base;
          continue;
        }
        if (!(values[c] > 0.0) || ids[c] < 0) {
          out[c] = neg_inf;
          continue;
        }
        const f64 ratio = std::min(1.0, values[c] / primary);
        f64 factor = params.rank_weight ? (ratio * ratio) : ratio;
        if (use_conc) factor *= conc_power(ratio, params.class_conc_power);
        const f64 sc = base * factor;
        out[c] = sc;
        ++acnt;
        if (sc > sb) sb = sc;
      }
      second_best[i] = sb;
      if (acnt * 3 >= C) {
        dense_row[static_cast<size_t>(i)] = 1;
      } else {
        act_ptr[static_cast<size_t>(i) + 1] = acnt;
      }
    }
  });
  if (params.top1_nms == Top1Nms::Independent) {
    independent_top1_nms(top, top1_class, ids, cand, overlap, params, pool);
    return;
  }
  for (i64 i = 0; i < n; ++i) act_ptr[static_cast<size_t>(i) + 1] += act_ptr[static_cast<size_t>(i)];
  UninitVector<i32> act_cls(static_cast<size_t>(act_ptr[static_cast<size_t>(n)]));
  if (act_ptr[static_cast<size_t>(n)] > 0) {
    parallel_for(pool, 0, n, 32, [&](i64 a, i64 b) {
      for (i64 i = a; i < b; ++i) {
        i64 pos = act_ptr[static_cast<size_t>(i)];
        if (pos == act_ptr[static_cast<size_t>(i) + 1]) continue;
        const i64 pc = top1_class[top.instance[i]];
        const f64* crow = cand.data() + static_cast<size_t>(i) * static_cast<size_t>(C);
        for (i64 c = 0; c < C; ++c)
          if (c != pc && crow[c] > neg_inf) act_cls[static_cast<size_t>(pos++)] = static_cast<i32>(c);
      }
    });
  }
  if (validation) {
    // Copy the exact values passed to greedy selection, in spatial-mask order; absent pairs have score zero.
    for (i64 i = 0; i < n; ++i) {
      const f64* candidates = cand.data() + i * C;
      f64* out = validation->pre_nms_scores.row(top.instance[i]);
      for (i64 c = 0; c < C; ++c) out[c] = std::max(0.0, candidates[c]);
    }
  }
  const bool use_decays = overlap.has_decays(params.nms_sigma, params.nms_contain_alpha);
  // The loop below reads the candidate rows at random, and the workers that made them often sit on other CCDs or the
  // other socket: one sequential pass first brings the rows into this core's caches.
  {
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(cand.data());
    unsigned char acc = 0;
    for (size_t k = 0, e = cand.size() * sizeof(f64); k < e; k += 64) acc ^= bytes[k];
    volatile unsigned char sink = acc;
    (void)sink;
  }
  Tournament tree;
  tree.build(best_score.data(), n);
  for (i64 count = 0; count < n; ++count) {
    const i64 i = tree.winner(), region = top.instance[i], c = best_c[i];
    tree.refresh(i, false);
    top.label[i] = ids[c];
    top.score[i] = static_cast<f32>(best_score[i]);
    slot[region] = -1;
    const f64 sa = overlap.size(region);
    const auto neighbors = overlap.neighbours(region);
    const auto inter = overlap.overlaps(region);
    const auto decs = use_decays ? overlap.decays(region) : Span<const f64>{};
    for (i64 k = 0; k < neighbors.size(); ++k) {
      const i64 other = neighbors[k], j = slot[other];
      if (j < 0) continue;
      f64* crow = cand.data() + static_cast<size_t>(j) * static_cast<size_t>(C);
      if (!(crow[c] > 0.0)) continue;
      const f64 decay = use_decays
                            ? decs[k]
                            : soft_nms_decay(sa, overlap.size(other), inter[k], params.nms_sigma,
                                             params.nms_contain_alpha);
      if (decay == 1.0) continue;
      const f64 updated = crow[c] * decay;
      crow[c] = updated;
      if (best_c[j] == c) {
        if (updated > second_best[j]) {
          best_score[j] = updated;
        } else {
          const i64 pc = top1_class[other];
          i64 nc = pc;
          f64 ns = crow[nc];
          f64 sb = neg_inf;
          if (dense_row[static_cast<size_t>(j)]) {
            dense_top2(crow, C, pc, nc, ns, sb);
          } else {
            const i64 p0 = act_ptr[static_cast<size_t>(j)], p1 = act_ptr[static_cast<size_t>(j) + 1];
            for (i64 ak = p0; ak < p1; ++ak) {
              const i32 d = act_cls[static_cast<size_t>(ak)];
              const f64 v = crow[d];
              if (v > ns) {
                sb = ns;
                ns = v;
                nc = d;
              } else if (v > sb) {
                sb = v;
              }
            }
          }
          best_c[j] = nc;
          best_score[j] = ns;
          second_best[j] = sb;
        }
        tree.refresh(j, true);
      }
    }
  }
}

// Per-worker scratch of soft NMS.
struct SoftNmsScratch {
  std::vector<i64> head;  // instance -> first group position (-1), chained through ``next``
  std::vector<i64> next;
  std::vector<f64> value;
  std::vector<u8> alive;
  Tournament tree;
  explicit SoftNmsScratch(i64 P) : head(static_cast<size_t>(P), -1) {}
};

// Soft NMS of one label group (sigma > 0); ``members`` are hypothesis indices in group order. Repeatedly
// select the alive hypothesis of highest score (the first in group order on ties) and multiply the
// scores of the other alive ones by exp(-eff^2 / sigma), with eff = max(iou, contain_alpha * inter / size(b))
// when contain_alpha > 0 and size(b) < size(a). Pairs without shared leaves have iou = 0 and a decay of
// exactly 1, so only the alive hypotheses whose regions share leaves with the selected one are touched.
void soft_nms_group(const i64* members, i64 n, const std::vector<i64>& instance, std::vector<f64>& score,
                    const RegionOverlap& overlap, f64 sigma, SoftNmsScratch& s, f32 cutoff,
                    f64 contain_alpha = 0.0) {
  s.value.resize(static_cast<size_t>(n));
  s.next.assign(static_cast<size_t>(n), -1);
  s.alive.assign(static_cast<size_t>(n), 1);
  for (i64 j = n - 1; j >= 0; --j) {
    s.value[j] = score[members[j]];
    const i64 b = instance[members[j]];
    s.next[j] = s.head[b];
    s.head[b] = j;
  }
  const bool use_decays = overlap.has_decays(sigma, contain_alpha);
  s.tree.build(s.value.data(), n);
  for (i64 it = 0; it < n; ++it) {
    const i64 best = s.tree.winner();
    // Test the exported score precision. Values rounding to the cutoff can still be submitted.
    if (best < 0 || static_cast<f32>(s.value[best]) < cutoff) break;
    s.alive[best] = 0;
    s.tree.refresh(best, false);
    const i64 a = instance[members[best]];
    const f64 sa = overlap.size(a);
    const auto nb = overlap.neighbours(a);
    const auto inter = overlap.overlaps(a);
    const auto decs = use_decays ? overlap.decays(a) : Span<const f64>{};
    for (i64 k = 0; k < nb.size(); ++k) {
      if (s.head[nb[k]] < 0) continue;
      const f64 d = use_decays ? decs[k] : soft_nms_decay(sa, overlap.size(nb[k]), inter[k], sigma, contain_alpha);
      if (d == 1.0) continue;
      for (i64 j = s.head[nb[k]]; j >= 0; j = s.next[j]) {
        if (!s.alive[j]) continue;
        s.value[j] *= d;
        s.alive[j] = !(static_cast<f32>(s.value[j]) < cutoff);
        s.tree.refresh(j, s.alive[j]);
      }
    }
  }
  for (i64 j = 0; j < n; ++j) {
    score[members[j]] = s.value[j];
    s.head[instance[members[j]]] = -1;
  }
}

void independent_top1_nms(Hypotheses& top, const std::vector<i64>& primary, const std::vector<i64>& ids,
                          UninitVector<f64>& candidates, const RegionOverlap& overlap,
                          const FusionParams& params, ThreadPool* pool) {
  const i64 n = top.size(), C = static_cast<i64>(ids.size());
  dynamic_for(pool, C, [&] { return SoftNmsScratch(overlap.num_regions()); }, [&](SoftNmsScratch& scratch, i64 c) {
    std::vector<i64> members;
    std::vector<f64> scores(static_cast<size_t>(n));
    for (i64 i = 0; i < n; ++i) {
      scores[i] = candidates[i * C + c];
      if (std::isfinite(scores[i])) members.push_back(i);
    }
    if (members.size() < 2) return;
    soft_nms_group(members.data(), static_cast<i64>(members.size()), top.instance, scores, overlap,
                   params.nms_sigma, scratch, -std::numeric_limits<f32>::infinity(), params.nms_contain_alpha);
    for (i64 i : members) candidates[i * C + c] = scores[i];
  });
  for (i64 i = 0; i < n; ++i) {
    const f64* row = candidates.data() + i * C;
    i64 best = primary[top.instance[i]];  // Same ties as joint selection: primary, then vocabulary order.
    for (i64 c = 0; c < C; ++c)
      if (row[c] > row[best]) best = c;
    top.label[i] = ids[best];
    top.score[i] = static_cast<f32>(row[best]);
  }
}

Hypotheses soft_class_nms_at_cutoff(const Hypotheses& h, const RegionOverlap& overlap, f64 sigma, ThreadPool* pool,
                                    f32 threshold, f64 contain_alpha = 0.0) {
  // Decay cannot raise a nonnegative score. A finite positive cutoff also excludes
  // negative scores even if decay moves them towards zero.
  const f32 cutoff = threshold > 0 && std::isfinite(threshold) ? threshold : -std::numeric_limits<f32>::infinity();
  if (!(sigma > 0) || !std::isfinite(sigma)) throw ValueError("soft NMS needs finite sigma > 0");
  if (!std::isfinite(contain_alpha) || contain_alpha < 0.0 || contain_alpha > 1.0)
    throw ValueError("soft NMS containment alpha must be finite and in [0, 1]");
  check_hypotheses(h, overlap);
  const i64 H = h.size();
  std::vector<f64> score(h.score.begin(), h.score.end());
  std::vector<i64> grouped, bounds;
  label_groups(h.label, grouped, bounds);
  const i64 G = static_cast<i64>(bounds.size()) - 1;
  std::vector<i64> active_groups;
  active_groups.reserve(static_cast<size_t>(std::max<i64>(G, 0)));
  for (i64 g = 0; g < G; ++g)
    if (bounds[g + 1] - bounds[g] > 1) active_groups.push_back(g);
  std::stable_sort(active_groups.begin(), active_groups.end(), [&](i64 a, i64 b) {
    return bounds[a + 1] - bounds[a] > bounds[b + 1] - bounds[b];
  });
  const i64 P = overlap.num_regions();
  dynamic_for(pool, static_cast<i64>(active_groups.size()), [P] { return SoftNmsScratch(P); },
              [&](SoftNmsScratch& s, i64 k) {
                const i64 g = active_groups[k];
                soft_nms_group(grouped.data() + bounds[g], bounds[g + 1] - bounds[g], h.instance, score, overlap, sigma,
                               s, cutoff, contain_alpha);
              });
  Hypotheses out;
  out.instance.reserve(H);
  out.label.reserve(H);
  out.score.reserve(H);
  for (i64 t = 0; t < H; ++t) {
    if (static_cast<f32>(score[t]) < cutoff) continue;
    out.instance.push_back(h.instance[t]);
    out.label.push_back(h.label[t]);
    out.score.push_back(static_cast<f32>(score[t]));
  }
  return out;
}

// --------------------------------------------------------------------------------- best_hypotheses

// The all-class submission of score_instances: every positive (region, class) pair of the valid regions in
// region / class order, scored via score_hypothesis [* quality] [* class_support], as float32 at each step;
// ``num_candidates`` counts them. Returned: the params.hypothesis_limit best ones of params.hypothesis_classes
// after ``suppress`` (class NMS), by descending score, then region index, then class id.
//
// Class NMS never raises a score, and a hypothesis is only lowered or removed by hypotheses of its class that
// are selected before it, i.e. that end with at least its score. With tau the M-th highest candidate score,
// suppressing only the candidates scoring >= tau therefore gives every hypothesis that ends >= tau its exact
// score, and none of the others can end >= tau: when ``limit`` of them do, they are the result. M starts at 12x the
// limit (class NMS usually leaves fewer than ``limit`` of the best 6x, which then would be suppressed in vain) and
// doubles until enough candidates survive or the full pool is covered.
template <class Suppress>
Hypotheses best_hypotheses(const Mat<f64>& cs, const std::vector<u8>& valid, const std::vector<f64>* quality,
                           const std::vector<i64>& class_ids, const FusionParams& params, const Suppress& suppress,
                           i64& num_candidates, const Mat<f32>* class_support, ThreadPool* pool) {
  const i64 P = cs.rows, C = cs.cols;
  const std::vector<u8>& allowed = params.hypothesis_classes;
  if (!allowed.empty() && static_cast<i64>(allowed.size()) != C)
    throw ValueError("hypothesis_classes must have one entry per class");
  if (params.hypothesis_limit < 0) throw ValueError("hypothesis_limit must be non-negative");
  if (class_support && (class_support->rows != P || class_support->cols != C))
    throw ValueError("class support must have one row per spatial mask and one column per class");
  std::vector<i64> positive(static_cast<size_t>(P), 0), offset(static_cast<size_t>(P + 1), 0);
  parallel_for(pool, 0, P, 16, [&](i64 a, i64 b) {
    for (i64 r = a; r < b; ++r) {
      if (!valid[r]) continue;
      const f64* row = cs.row(r);
      for (i64 c = 0; c < C; ++c) {
        if (!(row[c] > 0)) continue;
        ++positive[r];
        offset[r + 1] += allowed.empty() || allowed[c];
      }
    }
  });
  num_candidates = 0;
  for (i64 r = 0; r < P; ++r) {
    num_candidates += positive[r];
    offset[r + 1] += offset[r];
  }
  const i64 E = offset[P];
  UninitVector<i64> instance(static_cast<size_t>(E)), label(static_cast<size_t>(E));
  UninitVector<f32> score(static_cast<size_t>(E));
  const bool use_conc = params.class_conc_power > 0.0;
  parallel_for(pool, 0, P, 8, [&](i64 a, i64 b) {
    for (i64 r = a; r < b; ++r) {
      if (!valid[r]) continue;
      const f64* row = cs.row(r);
      const f64 reference = row[argmax(row, C)];
      f64 row_sum = 0.0;
      if (use_conc) {
        for (i64 c = 0; c < C; ++c)
          if (row[c] > 0) row_sum += row[c];
      }
      for (i64 c = 0, t = offset[r]; c < C; ++c) {
        if (!(row[c] > 0) || (!allowed.empty() && !allowed[c])) continue;
        f32 x = static_cast<f32>(score_hypothesis(row[c], reference, row_sum, params));
        if (quality) x = static_cast<f32>(static_cast<f64>(x) * (*quality)[r]);
        if (class_support) x *= (*class_support)(r, c);
        if (std::isnan(x)) throw ValueError("hypothesis scores must not be NaN");
        instance[t] = r;
        label[t] = class_ids[c];
        score[t++] = x;
      }
    }
  });
  const i64 limit = params.hypothesis_limit > 0 ? std::min(params.hypothesis_limit, E) : E;
  Hypotheses kept;
  // Every score >= a pivot: while it holds at least M scores, its M-th highest is the M-th highest score. The pivot
  // is chosen from a sample so that about 3M scores reach it (up to two rounds), or it holds every score.
  // ``above`` holds the positions of those scores (ascending) when they are not every score: the head (scores >= tau,
  // tau >= pivot) is among them.
  std::vector<f32> ranked;
  std::vector<i64> above;
  for (i64 M = params.hypothesis_limit > 0 ? std::min<i64>(E, std::max<i64>(12 * limit, 2048)) : E;; M = std::min(E, 2 * M)) {
    f32 tau = -std::numeric_limits<f32>::infinity();
    if (M < E) {
      if (static_cast<i64>(ranked.size()) < M) {
        constexpr i64 m = 1024;  // sample scores at the positions ((2k + 1) E) / (2m)
        const i64 k = (3 * M * m) / E;
        ranked.clear();
        above.clear();
        if (k < m / 2) {
          std::array<f32, m> sample;
          for (i64 j = 0; j < m; ++j) sample[j] = score[((2 * j + 1) * E) / (2 * m)];
          std::nth_element(sample.begin(), sample.begin() + k, sample.end(), std::greater<f32>());
          const f32 pivot = sample[k];
          // Gathered in fixed spans of positions, concatenated in order.
          const i64 spans = std::min<i64>(64, (E + 16383) / 16384);
          std::vector<std::vector<i64>> part(static_cast<size_t>(spans));
          parallel_for(pool, 0, spans, 1, [&](i64 a, i64 b) {
            for (i64 q = a; q < b; ++q) {
              for (i64 t = E * q / spans, t1 = E * (q + 1) / spans; t < t1; ++t)
                if (score[t] >= pivot) part[q].push_back(t);
            }
          });
          for (const auto& p : part) above.insert(above.end(), p.begin(), p.end());
          ranked.reserve(above.size());
          for (const i64 t : above) ranked.push_back(score[t]);
        }
        if (static_cast<i64>(ranked.size()) < M) {
          ranked.assign(score.begin(), score.end());
          above.clear();
        }
      }
      std::nth_element(ranked.begin(), ranked.begin() + (M - 1), ranked.end(), std::greater<f32>());
      tau = ranked[static_cast<size_t>(M - 1)];
    }
    Hypotheses head;
    head.instance.reserve(M);
    head.label.reserve(M);
    head.score.reserve(M);
    auto take = [&](i64 t) {
      if (!(score[t] >= tau)) return;
      head.instance.push_back(instance[t]);
      head.label.push_back(label[t]);
      head.score.push_back(score[t]);
    };
    if (M < E && !above.empty()) {
      for (const i64 t : above) take(t);
    } else {
      for (i64 t = 0; t < E; ++t) take(t);
    }
    kept = suppress(head, tau);
    i64 settled = 0;
    for (const f32 x : kept.score) settled += x >= tau;
    if (M >= E || settled >= limit) break;
  }
  std::vector<i64> order(static_cast<size_t>(kept.size()));
  std::iota(order.begin(), order.end(), i64{0});
  const auto before = [&](i64 a, i64 b) {
    if (kept.score[a] != kept.score[b]) return kept.score[a] > kept.score[b];
    if (kept.instance[a] != kept.instance[b]) return kept.instance[a] < kept.instance[b];
    return kept.label[a] < kept.label[b];
  };
  const i64 count = std::min<i64>(limit, kept.size());
  std::partial_sort(order.begin(), order.begin() + count, order.end(), before);
  Hypotheses out;
  for (i64 k = 0; k < count; ++k) {
    out.instance.push_back(kept.instance[order[k]]);
    out.label.push_back(kept.label[order[k]]);
    out.score.push_back(kept.score[order[k]]);
  }
  return out;
}

}  // namespace

// ----------------------------------------------------------------------------- verify_class_presence

std::vector<f64> verify_class_presence(const Mat<f64>& sums, const std::vector<f64>& weights,
                                       const std::vector<f64>* quality, const std::vector<i64>& class_ids,
                                       const FusionParams& params, const std::vector<f64>& threshold,
                                       const Mat<f64>* rank_scores, ThreadPool* pool) {
  const i64 P = sums.rows;
  const i64 C = sums.cols;
  if (static_cast<i64>(weights.size()) != P) throw ValueError("weights must have one entry per region");
  if (quality) {
    if (static_cast<i64>(quality->size()) != P) throw ValueError("quality must have one entry per region");
    for (i64 r = 0; r < P; ++r)
      if (!std::isfinite((*quality)[static_cast<size_t>(r)])) throw ValueError("quality must be finite");
  }
  if (static_cast<i64>(class_ids.size()) != C) throw ValueError("class scores must have one column per class");
  if (static_cast<i64>(threshold.size()) != C) throw ValueError("class_presence must have one entry per class");
  for (f64 t : threshold)
    if (!(t >= 0.0 && t < 1.0) || !std::isfinite(t))
      throw ValueError("class_presence entries must be finite and in [0, 1)");
  if (!std::isfinite(params.class_conc_power) || params.class_conc_power < 0.0)
    throw ValueError("class_conc_power must be finite and non-negative");
  if (!std::isfinite(params.presence_conc_power))
    throw ValueError("presence_conc_power must be finite");
  if (P > 0 && C == 0) throw ValueError("class scores need at least one class");
  if (rank_scores && (rank_scores->rows != P || rank_scores->cols != C))
    throw ValueError("rank_scores must match sums dimensions");
  FusionParams pres_params = params;
  if (params.presence_conc_power >= 0.0) pres_params.class_conc_power = params.presence_conc_power;
  Mat<f64> cs_owned;
  if (!rank_scores) {
    cs_owned = Mat<f64>(P, C, 0.0);
    for (i64 r = 0; r < P; ++r) {
      const f64 w = weights[static_cast<size_t>(r)];
      if (!(w > 0.0)) continue;
      const f64* s = sums.row(r);
      f64* o = cs_owned.row(r);
      for (i64 c = 0; c < C; ++c) o[c] = s[c] / w;
    }
  }
  const Mat<f64>& cs = rank_scores ? *rank_scores : cs_owned;
  const i64 nb = std::max<i64>(1, std::min<i64>(pool_workers(pool), P / 256));
  Mat<f64> partial(nb, C, 0.0);
  parallel_for(pool, 0, nb, 1, [&](i64 b0, i64 b1) {
    for (i64 b = b0; b < b1; ++b) {
      f64* lbest = partial.row(b);
      const i64 r0 = P * b / nb, r1 = P * (b + 1) / nb;
      for (i64 r = r0; r < r1; ++r) {
        const f64 q = quality ? (*quality)[static_cast<size_t>(r)] : 1.0;
        if (!(q > 0.0)) continue;
        const f64* row = cs.row(r);
        f64 row_sum = 0.0, reference = 0.0;
        bool contender = false;
        for (i64 c = 0; c < C; ++c) {
          const f64 rc = row[c];
          if (rc > 0.0) {
            row_sum += rc;
            if (rc > reference) reference = rc;
            if (rc * q > lbest[c]) contender = true;
          }
        }
        if (!contender) continue;
        for (i64 c = 0; c < C; ++c) {
          const f64 rc = row[c];
          if (class_ids[c] < 0 || !(sums(r, c) > 0.0) || !(rc > 0.0) || !(rc * q > lbest[c])) continue;
          const f64 v = score_hypothesis(rc, reference, row_sum, pres_params) * q;
          if (v > lbest[c]) lbest[c] = v;
        }
      }
    }
  });
  std::vector<f64> best(static_cast<size_t>(C), 0.0);
  f64 top = 0.0;
  for (i64 b = 0; b < nb; ++b) {
    const f64* lbest = partial.row(b);
    for (i64 c = 0; c < C; ++c) {
      if (lbest[c] > best[static_cast<size_t>(c)]) {
        best[static_cast<size_t>(c)] = lbest[c];
        if (lbest[c] > top) top = lbest[c];
      }
    }
  }
  std::vector<f64> verified(static_cast<size_t>(C), 1.0);
  bool rejected = false;
  for (i64 c = 0; c < C; ++c) {
    if (best[static_cast<size_t>(c)] < threshold[static_cast<size_t>(c)] * top) {
      verified[static_cast<size_t>(c)] = 0.0;
      rejected = true;
    }
  }
  return rejected ? verified : std::vector<f64>();
}

// --------------------------------------------------------------------------------- score_instances

InstanceLabels score_instances(const Mat<f64>& sums, const std::vector<f64>& weights,
                               const std::vector<f64>* quality, const std::vector<i64>& class_ids,
                               const FusionParams& params, const RegionOverlap* overlap, ThreadPool* pool,
                               const std::vector<i64>* top1_class, bool output_top1, bool output_hypotheses,
                               StageTimes* times, const Mat<f32>* class_support, const Mat<f64>* rank_scores,
                               ExtentValidation* extent_validation) {
  ScopedStage hypothesis_timer(times, "semantic_scoring.hypotheses", "semantic_scoring");
  const i64 P = sums.rows, C = sums.cols;
  if (static_cast<i64>(weights.size()) != P)
    throw ValueError("weights must have one entry per region");
  if (overlap && overlap->num_regions() != P)
    throw ValueError("overlap must cover every region");
  if (quality) {
    if (static_cast<i64>(quality->size()) != P) throw ValueError("quality must have one entry per region");
    for (f64 q : *quality)
      if (!std::isfinite(q)) throw ValueError("quality must be finite");
  }
  if (static_cast<i64>(class_ids.size()) != C) throw ValueError("class scores must have one column per class");
  if (P > 0 && C == 0) throw ValueError("class scores need at least one class");
  if (rank_scores && (rank_scores->rows != P || rank_scores->cols != C))
    throw ValueError("rank_scores must match sums dimensions");
  if (class_support && (class_support->rows != P || class_support->cols != C))
    throw ValueError("class support must have one row per spatial mask and one column per class");
  const Mat<f64> cs_owned = rank_scores ? Mat<f64>() : class_scores(sums, weights, pool);
  const Mat<f64>& cs = rank_scores ? *rank_scores : cs_owned;
  const auto valid = positive_evidence(sums);
  Hypotheses top1;
  if (output_top1) {
    if (!top1_class || static_cast<i64>(top1_class->size()) != P)
      throw ValueError("top1_class must have one entry per region");
    for (i64 r = 0; r < P; ++r) {
      const i64 c = (*top1_class)[static_cast<size_t>(r)];
      if (c < -1 || c >= C) throw ValueError("top1_class index out of range");
    }
    const bool use_conc = params.class_conc_power > 0.0;
    std::vector<u8> keep(static_cast<size_t>(P), 0);
    std::vector<f32> vals(static_cast<size_t>(P), 0.0f);
    auto score_range = [&](i64 a, i64 b) {
      for (i64 r = a; r < b; ++r) {
        const i64 c = (*top1_class)[static_cast<size_t>(r)];
        if (!valid[static_cast<size_t>(r)] || c < 0 || class_ids[static_cast<size_t>(c)] < 0) continue;
        // The class score is rounded to float32 before the quality applies.
        f64 raw_val = cs(r, c);
        if (use_conc && raw_val > 0.0) {
          const f64* row = cs.row(r);
          f64 row_sum = 0.0;
          for (i64 j = 0; j < C; ++j)
            if (row[j] > 0.0) row_sum += row[j];
          if (row_sum > 0.0) raw_val *= conc_power(raw_val / row_sum, params.class_conc_power);
        }
        f64 value = static_cast<f32>(raw_val);
        if (quality) value *= (*quality)[static_cast<size_t>(r)];
        keep[static_cast<size_t>(r)] = 1;
        vals[static_cast<size_t>(r)] = static_cast<f32>(value);
      }
    };
    if (pool && use_conc && P * C >= 32768) {
      const i64 grain = std::max<i64>(16, 16384 / std::max<i64>(1, C));
      parallel_for(pool, 0, P, grain, score_range);
    } else {
      score_range(0, P);
    }
    top1.instance.reserve(static_cast<size_t>(P));
    top1.label.reserve(static_cast<size_t>(P));
    top1.score.reserve(static_cast<size_t>(P));
    for (i64 r = 0; r < P; ++r) {
      if (!keep[static_cast<size_t>(r)]) continue;
      top1.instance.push_back(r);
      top1.label.push_back(class_ids[static_cast<size_t>((*top1_class)[static_cast<size_t>(r)])]);
      top1.score.push_back(vals[static_cast<size_t>(r)]);
    }
  }
  hypothesis_timer.stop();
  auto suppress = [&](const Hypotheses& h, f32 cutoff) {
    if (!overlap) return h;
    return soft_class_nms_at_cutoff(h, *overlap, params.nms_sigma, pool, cutoff, params.nms_contain_alpha);
  };
  InstanceLabels out;
  auto run_allclass = [&](const char* aggregate) {
    ScopedStage s(times, "nms.allclass", aggregate);
    out.hypotheses = best_hypotheses(cs, valid, quality, class_ids, params, suppress, out.num_candidates,
                                     class_support, pool);
  };
  auto run_top1 = [&](const char* aggregate) {
    ScopedStage s(overlap ? times : nullptr, "nms.top1", aggregate);
    if (params.top1_nms != Top1Nms::Fixed && overlap) {
      multiclass_top1_nms(top1, *top1_class, cs, class_ids, *overlap, params, pool, extent_validation);
    } else {
      top1 = suppress(top1, -std::numeric_limits<f32>::infinity());
    }
    out.labels.assign(static_cast<size_t>(P), -1);
    out.scores.assign(static_cast<size_t>(P), 0.0f);
    for (i64 t = 0; t < top1.size(); ++t) {
      out.labels[top1.instance[t]] = top1.label[t];
      out.scores[top1.instance[t]] = top1.score[t];
    }
  };
  if (output_hypotheses && output_top1) {
    // The all-class and Top-1 NMS pools read immutable shared inputs and write disjoint outputs: run concurrently.
    ScopedStage nms_total(times, "nms");
    parallel_for(pool, 0, 2, 1, [&](i64 a, i64 b) {
      for (i64 k = a; k < b; ++k) {
        if (k == 0) run_allclass(nullptr);
        else run_top1(nullptr);
      }
    });
  } else if (output_hypotheses) {
    run_allclass("nms");
  } else if (output_top1) {
    run_top1("nms");
  }
  return out;
}

}  // namespace ov3d
