// Score priors (size, room context), per-leaf/per-region labelling, hypotheses and NMS
// (src/semantics/size.cpp, context.cpp, fusion.cpp).
//
// Results are deterministic and do not depend on the number of threads: parallel loops work per item
// (region, row, label group, vertex), reductions run sequentially inside an item, and every argmax, sort
// and selection breaks ties by index. Inputs are expected to be finite; the checks below reject what
// would otherwise be undefined (NaN sort keys, empty ranges, out-of-range indices).
#pragma once

#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

class StageTimes;
struct CorrIndex;

// ---------------------------------------------------------------------------------------------- size
// The ``percentile``-th percentile (linear interpolation) of the vertex heights z. ValueError for no
// vertices, NaN heights or a percentile outside [0, 100].
f64 floor_height(const f32* vertices, i64 num_vertices, f64 percentile = 2.0);
// Pair of height percentiles (q_lo <= q_hi, linear interpolation) in one sampled-tail pass.
void height_percentiles(const f32* vertices, i64 num_vertices, f64 q_lo, f64 q_hi, f64 out[2]);
// The vertices of an indexed partition (graph.hpp index_leaves) in its leaf-major order as float32 columns, with
// every leaf's vertex sums: the points of the regions (region_extents) and the leaf sums (region_centroids), built
// once (in parallel) for all regions.
struct LeafPoints {
  UninitVector<f32> x, y, z;  // [N]: leaf l's vertices (ascending) at [leaf_start[l], leaf_start[l + 1])
  std::vector<u8> finite;     // [L]: every vertex of the leaf is finite
  Mat<f64> sums;              // [L x 4]: x, y, z and vertex count, summed over the leaf's vertices in order
  Mat<f64> bounds;            // [L x 6]: min_x, max_x, min_y, max_y, min_z, max_z per leaf
  Mat<f64> cov;               // [L x 3]: centered within-leaf sum of (dx^2, dx*dy, dy^2)
};
LeafPoints leaf_points(const f32* vertices, i64 num_vertices, const Partition& partition, ThreadPool* pool = nullptr);
// Extent of every region -> [P x 4]: (height, length, width, top above ``floor``) of its points, its leaves'
// vertices (leaves ascending, vertices ascending) from ``points`` (leaf_points of the indexed ``partition``). Ranges
// are robust (1st to 99th percentile for n > 20 points, min to max otherwise): height is the range of z, length /
// width the larger / smaller range along the principal axes of the xy footprint (0 for n <= 2), top the upper end of
// the z range minus ``floor``. ValueError for a region without vertices or non-finite vertices. Parallel over the
// distinct regions (largest first); a region's ranges are selected from the tails of its columns.
Mat<f64> region_extents(const LeafPoints& points, const Partition& partition, const LeafSets& regions, f64 floor,
                        ThreadPool* pool = nullptr);
// Mean vertex position of every region -> [P x 3] from the leaf sums (LeafPoints::sums). Empty regions have no
// centroid.
Mat<f64> region_centroids(const Mat<f64>& leaf_sums, const LeafSets& regions);
// Size-prior factor -> [P x C]. ``ranges`` [C x 8] holds per class the (lo, hi) bounds (90% intervals) of
// height, length, width and top above the floor; classes with a non-finite bound are unknown and get
// exactly 1. Known classes get exp(strength * (ll - max ll of the region)), ll the log-likelihood of the
// region's (log height, log length, log width, top) under independent Student-t distributions with ``dof``
// degrees of freedom fitted to the bounds. ValueError unless dof > 0. Parallel over regions.
Mat<f64> size_factor(const Mat<f64>& extents, const Mat<f64>& ranges, f64 strength, f64 dof,
                     ThreadPool* pool = nullptr);
// In-place equivalent of ``sums *= size_factor(extents, ranges, strength, dof, pool)`` without allocating [P x C].
void apply_size_factor(Mat<f64>& sums, const Mat<f64>& extents, const Mat<f64>& ranges, f64 strength, f64 dof,
                       ThreadPool* pool = nullptr);

// ------------------------------------------------------------------------------------------- context
// Room-context factor -> [C]. ``likelihood`` [C x R] is P(class | room type). Each object's class
// scores (``object_scores`` [I x C]) are normalised to q_i; the room posterior is
// softmax(beta * sum_i w_i / sum(w) * q_i @ log(likelihood)) and the factor (likelihood @ posterior) /
// likelihood.mean(axis=1). Exactly ones for no weights or a weight sum <= 0. The objects' terms are made in parallel
// and summed in object order.
std::vector<f64> context_factor(const Mat<f64>& object_scores, const std::vector<f64>& object_weight,
                                const Mat<f64>& likelihood, f64 beta, ThreadPool* pool = nullptr);

// Object context: a decision prior from the classes of nearby objects. For every region r of ``regions``
//   kappa_r = sum_o w_ro (q_o @ relatedness) / sum_o w_ro,  w_ro = source_weight_o exp(-d_ro^2 / (2 sigma^2)),
// over the source objects o (``sources``: disjoint rows of ``regions``) that share no leaf with r; d_ro is the xy
// distance of the ``centroids`` [P x >= 2], q_o = scores_o ** tau normalised to sum 1 and ``relatedness`` [C x C] the
// class compatibility. ``scores`` [P x C] are non-negative class scores. Returns per region the class index
// argmax_c scores_r(c) exp(beta (kappa_r(c) - max kappa_r)) (ties: the lowest index), the argmax of scores_r when no
// source contributes.
// ValueError for inconsistent shapes, overlapping sources, sigma <= 0 or non-finite parameters.
// Parallel over regions.
// Optional ``score_out`` receives the elementwise geometric mean of the base and rescaled context scores (its
// storage is reused when it is [P x C] already: every entry is written).
// For each row, scale the context scores used for the decision to the maximum base score.
// A zero maximum in either input gives a zero output row.
std::vector<i64> object_context_labels(const Mat<f64>& scores, const LeafSets& regions, const std::vector<i64>& sources,
                                       const std::vector<f64>& source_weight, const Mat<f64>& centroids,
                                       const Mat<f64>& relatedness, f64 beta, f64 sigma, f64 tau,
                                       ThreadPool* pool = nullptr, Mat<f64>* score_out = nullptr,
                                       const Mat<f64>* base_scores = nullptr,
                                       std::vector<i64>* score_argmax = nullptr);

// Same-type evidence pooling (transductive instance consistency). Every region's class scores are averaged with
// the scores of look-alike source objects (disjoint rows of ``regions``) that share no leaf with it:
//   s'_r = (s_r + lambda sum_o k_ro s_o) / (1 + lambda sum_o k_ro),
//   k_ro = exp(-|f_r - f_o|^2 / (2 sigma^2)) max(0, cos(s_r, s_o))^kappa,
// f = (log height, log length, log width, top) from ``extents`` [P x 4] (lengths clamped to 0.02 m). ``scores``
// [P x C] are non-negative. Pairs whose extent kernel is below 1e-6 are skipped. ValueError for inconsistent
// shapes, overlapping sources, sigma <= 0 or negative lambda / kappa. Parallel over regions. The result goes to
// ``out`` (its storage is reused when it is [P x C] already: every entry is written).
void pool_similar_objects(const Mat<f64>& scores, const LeafSets& regions, const std::vector<i64>& sources,
                          const Mat<f64>& extents, f64 lambda, f64 sigma, f64 kappa, ThreadPool* pool, Mat<f64>& out);

// -------------------------------------------------------------------------------------------- fusion
struct Hypotheses {
  std::vector<i64> instance;  // region index (into instances followed by proposals)
  std::vector<i64> label;     // dataset class id
  std::vector<f32> score;
  i64 size() const { return static_cast<i64>(instance.size()); }
};

enum class Top1Nms { Fixed, Joint, Independent };

struct FusionParams {
  bool rank_weight = true;  // multiply candidate score by cs(r, c) / max_j cs(r, j)
  f64 class_conc_power = 0.0;  // Bayes L1 concentration factor (cs(r, c) / sum_c' cs(r, c')) ** power (0 = off)
  // Optional concentration exponent used specifically in verify_class_presence (< 0: use class_conc_power).
  f64 presence_conc_power = -1.0;
  f64 nms_sigma = 0.2;
  // Asymmetric containment suppression factor in [0, 1] (0 = off): when a higher-scoring region a overlaps
  // a smaller same-class region b (size(b) < size(a)), effective overlap is max(iou, alpha * inter / size(b)).
  f64 nms_contain_alpha = 0.0;
  // Minimum multiplier of semantic agreement: factor = floor + (1 - floor) * agree_fraction (in [0, 1]).
  f64 sem_agree_floor = 0.5;
  // The all-class submission: the ``hypothesis_limit`` best hypotheses of the ``hypothesis_classes`` after class NMS
  // (0: all of them; empty: every class).
  i64 hypothesis_limit = 0;
  std::vector<u8> hypothesis_classes;  // [C] nonzero: the class may be submitted
  f64 neighbor_strength = 0.0;  // Boundary-weighted semantic votes from adjacent leaves.
  Top1Nms top1_nms = Top1Nms::Fixed;
};

// sums / weights per row (rows with weight <= 0 are 0) -> [k x C]
Mat<f64> class_scores(const Mat<f64>& sums, const std::vector<f64>& weights, ThreadPool* pool = nullptr);
// The first out.rows rows of class_scores into ``out`` (zero-filled, the columns of ``sums``).
void class_scores_into(const Mat<f64>& sums, const std::vector<f64>& weights, Mat<f64>& out,
                       ThreadPool* pool = nullptr);

// The labelling of every leaf by the best-fitting region containing it: over ``regions`` (labelling
// regions, count k) with their (sums [>= k x C], weights [>= k]), a region's fit is its best class score
// (scaled by row_scale[r] when given, e.g. lift_weight for lifted regions); each leaf takes the class index
// and fit of its member region of largest fit (ties: lowest region index), or (-1, 0) when that fit is not
// positive. Optional ``decision`` [>= k] overrides each region's chosen class index (keeping its best fit).
// Optional ``class_scale`` [C] (e.g. the class presence verification's 0/1 factors) scales both the region
// evidence (falling back to the best remaining class when a decision is excluded) and the optional
// ``local_evidence`` that reconsiders disputed leaves using their projected mask posteriors.
void best_region_labels(const LeafSets& regions, const Mat<f64>& sums, const std::vector<f64>& weights,
                        std::vector<i64>& leaf_class, std::vector<f64>& leaf_fit,
                        const std::vector<i64>* decision = nullptr, const std::vector<f64>* row_scale = nullptr,
                        const CorrIndex* local_evidence = nullptr, ThreadPool* pool = nullptr,
                        const std::vector<f64>* class_scale = nullptr, i64 max_regions = -1);

// Pre-NMS class presence verification using the region/class hypothesis score:
//   score(r, c) = cs(r, c) * (rank_weight ? cs(r, c) / max_j cs(r, j) : 1)
//                 * (cs(r, c) / sum_j cs(r, j)) ** presence_conc_power [* quality[r]]
// Class c is rejected (0.0) when its best score across all regions is below threshold[c] * max_{r, j} score(r, j).
// Returns a [C] 0/1 mask when at least one class is rejected, or an empty vector when all classes are kept.
std::vector<f64> verify_class_presence(const Mat<f64>& sums, const std::vector<f64>& weights,
                                       const std::vector<f64>* quality, const std::vector<i64>& class_ids,
                                       const FusionParams& params, const std::vector<f64>& threshold,
                                       const Mat<f64>* rank_scores = nullptr, ThreadPool* pool = nullptr);

struct SemanticOutput {  // filled in parallel (first touch), so not value-initialised
  UninitVector<i32> labels;       // [N] dataset id or -1
  UninitVector<f32> scores;       // [N]
  UninitVector<i8> source_level;  // [N] SourceLevel (PARENT=2, ABSTAIN=3)
};
struct InstanceLabels {
  std::vector<i64> labels;  // [P] dataset id or -1
  std::vector<f32> scores;  // [P]
  Hypotheses hypotheses;
  i64 num_candidates = 0;   // class hypotheses before class NMS and selection
};
// Optional extent-selection analysis. Rows of both matrices follow the full spatial proposal list.
struct ExtentValidation {
  Mat<f64> pre_nms_scores;       // [P x C] actual joint Top-1 candidates before any suppression
  Mat<f64> ranking_class_scores; // [P x C] class ranking scores before proposal quality and concentration
  std::vector<i64> dedup_indices, dedup_labels;
  std::vector<f32> dedup_scores;
};
// Fuse per-leaf region labels (``leaf_class`` / ``leaf_fit``) into per-vertex semantics and/or final leaf class
// IDs. With ``contacts``, ``boundary_weights`` (graph.hpp leaf_contacts) and params.neighbor_strength > 0, one
// synchronous neighbour vote can relabel a leaf (source PARENT, keeping its previous score).
void fuse_semantics(const Partition& partition, const std::vector<i64>& class_ids, const FusionParams& params,
                    const std::vector<i64>& leaf_class, const std::vector<f64>& leaf_fit, SemanticOutput& semantic,
                    ThreadPool* pool = nullptr, bool output_semantic = true, StageTimes* times = nullptr,
                    const Csr<i64>* contacts = nullptr, const std::vector<f64>* boundary_weights = nullptr,
                    std::vector<i32>* final_leaf_labels = nullptr);

// Pairwise overlap of the regions ``every`` (instances followed by proposals): overlap(a, b) = the total
// ``leaf_size`` of the leaves a and b share, size(a) = overlap(a, a). Only overlapping pairs are stored
// (sparse rows, built in parallel), so P x P is never materialised. ``leaf_size`` must be finite and
// non-negative (vertex counts). The object owns its data.
class RegionOverlap {
 public:
  RegionOverlap(const LeafSets& every, const std::vector<f64>& leaf_size, ThreadPool* pool = nullptr,
                f64 nms_sigma = 0.0, f64 nms_contain_alpha = 0.0);
  i64 num_regions() const { return static_cast<i64>(size_.size()); }
  f64 size(i64 r) const { return size_[static_cast<size_t>(r)]; }
  // Regions sharing at least one leaf with ``a`` (ascending, ``a`` included when non-empty) and the overlaps.
  Span<const i32> neighbours(i64 a) const {
    return {index_.data() + indptr_[static_cast<size_t>(a)], indptr_[static_cast<size_t>(a) + 1] - indptr_[static_cast<size_t>(a)]};
  }
  Span<const f64> overlaps(i64 a) const {
    return {value_.data() + indptr_[static_cast<size_t>(a)], indptr_[static_cast<size_t>(a) + 1] - indptr_[static_cast<size_t>(a)]};
  }
  bool has_decays(f64 sigma, f64 contain_alpha) const {
    return !decay_.empty() && decay_sigma_ == sigma && decay_contain_alpha_ == contain_alpha;
  }
  Span<const f64> decays(i64 a) const {
    return {decay_.data() + indptr_[static_cast<size_t>(a)], indptr_[static_cast<size_t>(a) + 1] - indptr_[static_cast<size_t>(a)]};
  }

 private:
  std::vector<f64> size_;
  std::vector<i64> indptr_;
  UninitVector<i32> index_;  // filled in parallel
  UninitVector<f64> value_;
  UninitVector<f64> decay_;
  f64 decay_sigma_ = 0.0;
  f64 decay_contain_alpha_ = 0.0;
};

// Select one representative of each completed geometry shared across the final, refined hierarchy and
// lifted tiers. Maximise the strongest pre-NMS candidate, breaking ties in original proposal order.
// Duplicates confined to one tier are preserved. Returned indices are in original proposal order.
std::vector<i64> cross_tier_representatives(const LeafSets& masks, i64 n_final, i64 n_hierarchy,
                                            const Mat<f64>& pre_nms_scores);

// Score and suppress all candidate regions ``every`` (P regions) for Top-1 and/or all-class hypotheses.
// Top-1 takes ``top1_class`` (one primary class index per region, -1: no label; required with output_top1).
// Joint Soft-NMS chooses while suppressing, Independent chooses after per-class suppression, and Fixed retains
// the primary class. Optional ``quality`` [P] weights both Top-1 and all-class
// scores; optional ``class_support`` [P x C] scales all-class scores before NMS and global top-k selection.
// NMS runs independently on the two pools: none without ``overlap`` (semantics.class_nms false), otherwise soft
// with nms_sigma.
InstanceLabels score_instances(const Mat<f64>& sums, const std::vector<f64>& weights,
                               const std::vector<f64>* quality, const std::vector<i64>& class_ids,
                               const FusionParams& params, const RegionOverlap* overlap,
                               ThreadPool* pool = nullptr, const std::vector<i64>* top1_class = nullptr,
                               bool output_top1 = true, bool output_hypotheses = true,
                               StageTimes* times = nullptr, const Mat<f32>* class_support = nullptr,
                               const Mat<f64>* rank_scores = nullptr, ExtentValidation* extent_validation = nullptr);

}  // namespace ov3d
