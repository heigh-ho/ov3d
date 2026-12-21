// Streaming scene pipeline: everything after YOLOE for one scene.
//
// Construction starts the geometry stages on a background driver thread (mesh, segmentator, KNN
// graph, layout roles, partition statistics, and the geometry-only inputs of the post-frame stages); the frames
// are projected into the mesh (from their depth maps) while the segmentator's union-find passes run. Python
// streams every candidate frame's YOLOE prediction with ``add_prediction`` (any order, any thread); each is
// distilled into compact per-view evidence by a bounded set of frame workers as soon as the frames' geometry
// (partition, layout roles) is ready, and the full-resolution masks are dropped. ``finish`` waits for all
// frames and runs SAI3D, consensus, score priors and fusion on the views in frame order. All stages use the
// shared ThreadPool (at least one thread).
// Errors of the background stages are rethrown by the next add_prediction / finish. Destroying a
// Scene stops its frame workers after their current frame and waits for the geometry thread (the
// Python binding releases the GIL meanwhile).
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/consensus.hpp"
#include "ov3d/frame.hpp"
#include "ov3d/geometry.hpp"
#include "ov3d/layout.hpp"
#include "ov3d/parallel.hpp"
#include "ov3d/sai3d.hpp"
#include "ov3d/semantics.hpp"
#include "ov3d/views.hpp"

namespace ov3d {

struct SceneConfig {
  std::string scene_id;
  // Select only the requested output branch; all preserves the complete scene result.
  std::string output_task = "all";  // all | semantic | instance-top1 | instance-top300 | instance-top600
  // geometry
  f32 segmentator_kthresh = 0.01f;
  i32 segmentator_min_verts = 20;
  // projection (visibility: depth tolerance; depth test of SAI3D: rtol)
  ProjectionParams projection;
  // frame evidence: per-mask depth gate (m, 0 = off; frame.hpp FrameParams depth_gate_m)
  f64 owner_area_power = 0.0;
  f64 depth_gate_m = 0.0;
  // layout (layout_class[k] >= 0 for enabled roles floor, ceiling, wall)
  bool layout_enabled = false;
  LayoutParams layout;
  i64 layout_class[3] = {-1, -1, -1};
  f32 layout_confidence = 0.5f;
  bool layout_unobserved_fallback = false;  // assign geometric layout role to unobserved abstaining leaves
  // instances
  i32 knn_k = 8;
  Sai3dParams sai3d;
  // consensus
  bool consensus_enabled = true;
  bool consensus_refine = true;  // matching/support filtering and geometric refinement
  bool preserve_expanded_seeds = false;  // retain matched hierarchy seeds strictly expanded by consensus_refine
  f64 preserve_expanded_lifts_max_iou = 0.0;  // retain matched lifts expanded with IoU <= threshold (0 = off)
  bool hierarchy = true;  // include distinct intermediate SAI3D stage regions as additional seeds
  ConsensusParams consensus;
  f64 smooth_angle_deg = 15.0;
  bool lift = true;
  // A mask lifts to the leaves it covers to at least lift_min_cover (finite, > 0). Second-tier proposals (lifted
  // masks): lift_weight scales their labelling fit (with lift_labels) and, unless lift_rank_weight is given, their
  // ranking quality.
  f64 lift_min_cover = 0.5, lift_weight = 0.1;
  // Geometric completion: the output regions also hold the leaves no frame observed that are attached to their
  // members across safe mesh connections (consensus.hpp attach_unobserved).
  // Their sizes, extents (size prior) and overlaps (NMS) are those of the completed regions; mask evidence and the
  // semantic labelling use the observed regions.
  bool complete_unobserved = false;
  // semantics
  FusionParams fusion;
  bool class_nms = true;  // class NMS of the candidate regions (score_instances with the region overlaps; false: none)
  i32 iou_power = 2;       // mask-fit exponent for normalized posterior weights
  i32 iou_mass_power = 2;  // mask-fit exponent for the regional evidence mass
  f64 visible_ref = 200.0;
  // Square-root power mean of the matched masks' class posteriors (consensus.hpp region_evidence; false: arithmetic).
  bool power_mean = false;
  // A view's weight in the class evidence times (visible share of the region) ** view_share_power (0: off).
  f64 view_share_power = 0.0;
  // Mask quality (ranking factor of the regions): consensus IoU * (1 + crease fraction) / 2; false: none.
  bool mask_quality = true;
  // Empirical Bayes shrinkage of mask quality towards half the scene's view-weighted mean quality with weight 1 view.
  bool quality_shrink = false;
  f64 size_strength = 0.15, size_dof = 3.0;
  bool room_context = true;  // dampen room-context factor via sqrt(factor) (false: off)
  f64 context_beta = 5.0;
  // object context (semantics/context.cpp object_context_labels; strength 0 = off)
  f64 object_context = 0.0, object_context_sigma = 1.0, object_context_tau = 2.0;
  // Propagate pooling + object context into ranking/hypotheses via the geometric mean sqrt(raw * ctx).
  bool context_score = false;
  // same-type evidence pooling of the object-context decisions (pool_similar_objects; strength 0 = off)
  f64 pool_strength = 0.0, pool_sigma = 0.3, pool_kappa = 8.0;
  // Region scores are multiplied by min(1, area / top1_size_ref) ** top1_size_power before class NMS.
  // Area is the region's vertex count times the mesh's mean surface area per vertex (m^2).
  f64 top1_size_ref = 2.0, top1_size_power = 0.0;
  // Decision prior per class ([C]; empty = off; semantics.subordinate_prior, computed in Python): multiplies the
  // region evidence after the room-context factor, before pooling, object context, labelling and scoring.
  std::vector<f64> class_prior;
  bool semantic_agreement = false;  // weight instance masks and all-class hypotheses by predicted semantic overlap
  // Ranking weight of the lifted proposals in the Top-1 output and the all-class hypotheses, in place of lift_weight
  // (< 0: lift_weight). The labelling fit of lift_labels keeps lift_weight.
  f64 lift_rank_weight = -1.0;
  // labelling: lifted regions
  bool lift_labels = false;
  bool leaf_evidence = false;  // local projected mask evidence when overlapping regions disagree
  bool complete_unobserved_semantic = false;  // inherit semantic label from attach_unobserved host for abstaining unobserved leaves
  // Class presence verification of the semantic labels ([C], in [0, 1); empty = off; semantics.class_presence times
  // the vocabulary's ambiguity, computed in Python). Class c is labelled in the scene only when one of its regions
  // scores (pre-NMS hypothesis score) at least class_presence[c] times the scene's best region (0, the layout
  // classes: always): the rejected classes are excluded from semantic labelling. Instance predictions do not change,
  // and semantic-only runs skip overlap construction, Top-1 decision selection, and NMS.
  std::vector<f64> class_presence;
  // vocabulary tables (computed in Python)
  std::vector<i64> class_ids;  // [C]
  Mat<f64> size_ranges;        // [C x 8] size_prior_table
  Mat<f64> room_likelihood;    // [C x R]
  Mat<f64> class_relatedness;  // [C x C] text-embedding relatedness (object context; empty = off)
  // frame-worker concurrency (0 = automatic)
  i32 max_frame_workers = 0;
  // Record per-stage wall times (Scene::stage_times; false: none are recorded and the map stays empty).
  bool stage_timing = true;
  // Keep the intermediate region evidence in SceneResult::diagnostics (analysis only; costs memory and time).
  bool diagnostics = false;
  bool extent_validation = false;
};

// Intermediate results of the post-frame stages for offline analysis (SceneConfig::diagnostics). Rows follow the
// "every" region order (instances, first tier, lifted proposals).
struct SceneDiagnostics {
  bool filled = false;
  Mat<f64> evidence;            // [P x C] class evidence sums straight from the views (before every prior)
  Mat<f64> sums;                // [P x C] the sums that decide and score the classes (after size, room and class priors)
  std::vector<f64> weights;     // [P]
  std::vector<i64> decision;    // [P] object-context class index (empty: off)
  std::vector<i64> top1_decision;  // [P] Top-1 class index (-1: none; empty: ``decision``)
  std::vector<f64> quality;     // [P] ranking quality (empty: none)
  Mat<f64> extents;             // [P x 4] region extents (empty: not computed)
  LeafSets observed_regions;    // the regions before geometric completion
  std::vector<i64> leaf_class;  // [L] best_region_labels class index, before neighbour vote (-1: none)
  std::vector<f64> leaf_fit;    // [L]
};

struct SceneFrames {
  std::vector<i64> frame_ids;          // candidate frames (strictly increasing)
  std::vector<Mat4> poses;             // camera-to-world
  Camera color, depth;
  std::vector<std::string> depth_paths;
  f32 depth_shift = 1000.0f;           // depth in metres = PNG value / depth_shift
};

struct SceneResult {
  // context (scene_info.json "context")
  i64 num_vertices = 0, num_faces = 0, num_edges = 0;
  Partition partition;                 // mesh superpoints used throughout the scene
  PartitionReport partition_report;    // scene_info.json "partition_check"
  std::vector<ViewStats> view_stats;   // frame order
  f64 observed_vertex_fraction = 0;           // vertices visible in any candidate frame (= mean(observed))
  f64 semantic_observed_vertex_fraction = 0;  // the same (every frame is a view)
  i64 semantic_views = 0;
  // outputs
  SemanticOutput semantic;             // per vertex
  std::vector<u8> observed;            // [N]
  LeafSets regions;                    // instances followed by proposals ("every" region order)
  i64 num_instances = 0;               // SAI3D instances (first regions)
  // [L] the instance (region < num_instances) owning each leaf exclusively: its SAI3D instance, or for a leaf that
  // geometric completion attached to a host, the host's instance (the leaf then also stays in its own instance).
  std::vector<i64> instance_owner;
  std::vector<i64> labels;             // [P]
  std::vector<f32> scores;             // [P]
  Hypotheses hypotheses;               // the all-class submission (fusion.hypothesis_limit best after class NMS)
  i64 num_class_hypotheses = 0;        // class hypotheses before class NMS and selection
  Sai3dResult sai3d;                   // diagnostics
  i64 num_hierarchy = 0;              // intermediate stage seeds selected before consensus refinement
  i64 num_first_tier = 0, num_lifted = 0;
  i64 num_attached_leaves = 0;         // unobserved leaves attached to an observed one (geometric completion)
  SceneDiagnostics diagnostics;        // SceneConfig::diagnostics
  ExtentValidation extent_validation;  // populated only for extent-selection analysis
};

class Scene {
 public:
  Scene(SceneConfig config, std::string mesh_path, SceneFrames frames, ThreadPool* pool = nullptr);
  ~Scene();
  Scene(const Scene&) = delete;
  Scene& operator=(const Scene&) = delete;

  i64 num_frames() const;
  // Hand over candidate frame ``frame_index``'s prediction (each frame exactly once; its frame_id must
  // be frames.frame_ids[frame_index]). Rethrows a pending background error; an invalid prediction is
  // rejected (ValueError) without changing the scene.
  void add_prediction(i64 frame_index, FramePrediction prediction);
  // Wait for everything and run the post-frame stages. Call once, after all predictions.
  SceneResult finish();
  std::map<std::string, double> stage_times() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Region vertex masks, bit-packed per row like np.packbits(masks, axis=1): row r has bit v set iff
// point_to_leaf[v] is in region r.
std::vector<u8> pack_region_masks(const LeafSets& regions, const Partition& partition, ThreadPool* pool = nullptr);

}  // namespace ov3d
