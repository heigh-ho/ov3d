// Bindings of the streaming scene pipeline (submodule _core.scene).
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#include "bindings.hpp"
#include "numpy_util.hpp"
#include "ov3d/scene.hpp"

namespace ov3d {
using namespace pyutil;

namespace {

// Python objects whose last C++ user (a scene thread) has dropped them. Their references are released by
// release_dropped, with the GIL held: a C++ thread never waits for the GIL. Never destroyed: scene threads may drop
// objects during interpreter shutdown.
struct Dropped {
  std::mutex mutex;
  std::vector<PyObject*> objects;
};
Dropped& dropped() {
  static Dropped* d = new Dropped();
  return *d;
}

void release_later(PyObject* object) noexcept {
  Dropped& d = dropped();
  std::lock_guard<std::mutex> lock(d.mutex);
  try {
    d.objects.push_back(object);
  } catch (...) {  // out of memory: the reference is leaked
  }
}

// Requires the GIL.
void release_dropped() {
  std::vector<PyObject*> objects;
  {
    Dropped& d = dropped();
    std::lock_guard<std::mutex> lock(d.mutex);
    objects.swap(d.objects);
  }
  for (PyObject* object : objects) Py_DECREF(object);
}

// Destroying a Scene joins its geometry thread and waits for its frame workers, which can take seconds
// on large meshes (or block on I/O a Python thread is about to serve): never wait with the GIL held.
struct SceneDeleter {
  void operator()(Scene* scene) const noexcept {
    if (!PyGILState_Check()) {
      delete scene;
      return;
    }
    PyThreadState* state = PyEval_SaveThread();
    delete scene;
    PyEval_RestoreThread(state);
    release_dropped();
  }
};
using SceneHolder = std::unique_ptr<Scene, SceneDeleter>;

template <class T>
T get(const py::dict& d, const char* key) {
  if (!d.contains(key)) throw ValueError(std::string("scene configuration is missing '") + key + "'");
  return py::cast<T>(d[key]);
}

// point_to_leaf as int32: an index array, so floats are rejected and wider integers are range-checked
// instead of wrapping (a forcecast to int32 turned 2**32 + 1 into leaf 1); the core checks [0, num_leaves).
std::vector<i32> leaf_index_vector(const py::object& obj) {
  py::array a = py::array::ensure(obj);
  if (!a || a.ndim() != 1) throw ValueError("point_to_leaf must be a 1-D integer array");
  if (is_kind(a, 'i', 4)) return to_vector(py::cast<carray<i32>>(a));
  const carray<i64> wide = integer_array(a, "point_to_leaf");
  std::vector<i32> out(static_cast<size_t>(wide.size()));
  for (py::ssize_t i = 0; i < wide.size(); ++i) {
    const i64 v = wide.data()[i];
    if (v < std::numeric_limits<i32>::min() || v > std::numeric_limits<i32>::max())
      throw ValueError("point_to_leaf must be in [0, num_leaves)");
    out[static_cast<size_t>(i)] = static_cast<i32>(v);
  }
  return out;
}

SceneConfig parse_config(const py::dict& d) {
  SceneConfig c;
  c.scene_id = get<std::string>(d, "scene_id");
  c.output_task = get<std::string>(d, "output_task");
  if (c.output_task != "all" && c.output_task != "semantic" && c.output_task != "instance-top1" &&
      c.output_task != "instance-top300" && c.output_task != "instance-top600")
    throw ValueError("output_task must be all, semantic, instance-top1, instance-top300 or instance-top600");
  c.segmentator_kthresh = static_cast<f32>(get<f64>(d, "segmentator_kthresh"));
  c.segmentator_min_verts = get<i32>(d, "segmentator_min_verts");
  c.projection.depth_tolerance_m = get<f64>(d, "depth_tolerance_m");
  c.layout_enabled = get<bool>(d, "layout_enabled");
  c.layout.angle_deg = get<f64>(d, "layout_angle_deg");
  c.layout.floor_tol_m = get<f64>(d, "layout_floor_tol_m");
  c.layout.ceiling_tol_m = get<f64>(d, "layout_ceiling_tol_m");
  c.layout.wall_min_height_m = get<f64>(d, "layout_wall_min_height_m");
  // Vocabulary indices of floor / ceiling / wall (-1 = role disabled), validated as an integer array
  // exactly like class_ids.
  if (!d.contains("layout_class")) throw ValueError("scene configuration is missing 'layout_class'");
  const carray<i64> lc = integer_array(d["layout_class"], "layout_class");
  if (lc.ndim() != 1 || lc.size() != 3) throw ValueError("layout_class must have 3 entries (floor, ceiling, wall)");
  for (int k = 0; k < 3; ++k) c.layout_class[k] = lc.data()[k];
  c.layout_confidence = get<f32>(d, "layout_confidence");
  if (d.contains("layout_unobserved_fallback")) c.layout_unobserved_fallback = get<bool>(d, "layout_unobserved_fallback");
  c.knn_k = get<i32>(d, "knn_k");
  c.sai3d.thres_connect = get<std::vector<f64>>(d, "thres_connect");
  c.sai3d.max_neighbor_distance = get<i32>(d, "max_neighbor_distance");
  c.sai3d.geom_cc = get<bool>(d, "geom_cc");
  c.projection.depth_rtol = get<f64>(d, "depth_rtol");
  c.owner_area_power = get<f64>(d, "owner_area_power");
  c.depth_gate_m = get<f64>(d, "depth_gate_m");
  c.consensus_enabled = get<bool>(d, "consensus_enabled");
  c.consensus_refine = get<bool>(d, "consensus_refine");
  if (d.contains("preserve_expanded_seeds")) c.preserve_expanded_seeds = get<bool>(d, "preserve_expanded_seeds");
  if (d.contains("preserve_expanded_lifts_max_iou")) {
    c.preserve_expanded_lifts_max_iou = get<f64>(d, "preserve_expanded_lifts_max_iou");
    if (!std::isfinite(c.preserve_expanded_lifts_max_iou) || c.preserve_expanded_lifts_max_iou < 0.0 ||
        c.preserve_expanded_lifts_max_iou > 1.0)
      throw ValueError("preserve_expanded_lifts_max_iou must be finite and in [0, 1]");
  }
  c.hierarchy = get<bool>(d, "hierarchy");
  c.consensus.match_iou = get<f64>(d, "match_iou");
  c.consensus.theta = get<f64>(d, "theta");
  c.smooth_angle_deg = get<f64>(d, "smooth_angle_deg");
  c.lift = get<bool>(d, "lift");
  c.lift_min_cover = get<f64>(d, "lift_min_cover");
  c.lift_weight = get<f64>(d, "lift_weight");
  c.complete_unobserved = get<bool>(d, "complete_unobserved");
  if (d.contains("top1_joint_nms") && py::isinstance<py::str>(d["top1_joint_nms"])) {
    if (get<std::string>(d, "top1_joint_nms") != "independent")
      throw ValueError("top1_joint_nms must be true, false or independent");
    c.fusion.top1_nms = Top1Nms::Independent;
  } else {
    c.fusion.top1_nms = get<bool>(d, "top1_joint_nms") ? Top1Nms::Joint : Top1Nms::Fixed;
  }
  c.lift_rank_weight = get<f64>(d, "lift_rank_weight");
  if (!std::isfinite(c.lift_rank_weight) || c.lift_rank_weight > 1)
    throw ValueError("lift_rank_weight must be finite and <= 1 (negative: lift_weight)");
  c.fusion.rank_weight = get<bool>(d, "rank_weight");
  c.fusion.class_conc_power = get<f64>(d, "class_conc_power");
  if (!std::isfinite(c.fusion.class_conc_power) || c.fusion.class_conc_power < 0)
    throw ValueError("class_conc_power must be finite and non-negative");
  if (d.contains("presence_conc_power")) {
    c.fusion.presence_conc_power = get<f64>(d, "presence_conc_power");
    if (!std::isfinite(c.fusion.presence_conc_power))
      throw ValueError("presence_conc_power must be finite");
  }
  c.class_nms = get<bool>(d, "class_nms");
  c.fusion.nms_sigma = get<f64>(d, "nms_sigma");
  c.fusion.nms_contain_alpha = get<f64>(d, "nms_contain_alpha");
  if (!std::isfinite(c.fusion.nms_contain_alpha) || c.fusion.nms_contain_alpha < 0 || c.fusion.nms_contain_alpha > 1)
    throw ValueError("nms_contain_alpha must be finite and in [0, 1]");
  c.fusion.sem_agree_floor = get<f64>(d, "sem_agree_floor");
  if (!std::isfinite(c.fusion.sem_agree_floor) || c.fusion.sem_agree_floor < 0 || c.fusion.sem_agree_floor > 1)
    throw ValueError("sem_agree_floor must be finite and in [0, 1]");
  c.iou_power = d.contains("iou_power") ? get<i32>(d, "iou_power") : (get<bool>(d, "iou_weight") ? 2 : 0);
  c.iou_mass_power = d.contains("iou_mass_power") ? get<i32>(d, "iou_mass_power") : c.iou_power;
  c.view_share_power = get<f64>(d, "view_share_power");
  c.quality_shrink = get<bool>(d, "quality_shrink");
  if (!(c.view_share_power >= 0) || !std::isfinite(c.view_share_power))
    throw ValueError("view_share_power must be finite and >= 0");
  c.power_mean = get<bool>(d, "power_mean");
  c.visible_ref = get<f64>(d, "visible_ref");
  c.mask_quality = get<bool>(d, "mask_quality");
  c.size_strength = get<f64>(d, "size_strength");
  c.size_dof = get<f64>(d, "size_dof");
  c.room_context = get<bool>(d, "room_context");
  c.context_beta = get<f64>(d, "context_beta");
  c.object_context = get<f64>(d, "object_context");
  c.object_context_sigma = get<f64>(d, "object_context_sigma");
  c.object_context_tau = get<f64>(d, "object_context_tau");
  c.context_score = get<bool>(d, "context_score");
  // Decision prior per class ([C] or empty = off).
  if (!d.contains("class_prior")) throw ValueError("scene configuration is missing 'class_prior'");
  c.class_prior = to_vector(py::cast<carray<f64>>(d["class_prior"]));
  c.semantic_agreement = get<bool>(d, "semantic_agreement");
  c.lift_labels = get<bool>(d, "lift_labels");
  c.leaf_evidence = get<bool>(d, "leaf_evidence");
  if (d.contains("complete_unobserved_semantic"))
    c.complete_unobserved_semantic = get<bool>(d, "complete_unobserved_semantic");
  c.fusion.neighbor_strength = get<f64>(d, "neighbor_strength");
  if (c.fusion.neighbor_strength < 0 || !std::isfinite(c.fusion.neighbor_strength))
    throw ValueError("neighbor_strength must be finite and non-negative");
  if (!d.contains("class_presence")) throw ValueError("scene configuration is missing 'class_presence'");
  c.class_presence = to_vector(py::cast<carray<f64>>(d["class_presence"]));
  c.class_ids = to_vector(integer_array(d["class_ids"], "class_ids"));  // floats would be truncated
  c.size_ranges = to_mat(py::cast<carray<f64>>(d["size_ranges"]), "size_ranges");
  c.room_likelihood = to_mat(py::cast<carray<f64>>(d["room_likelihood"]), "room_likelihood");
  // The all-class submission: the best hypotheses of the flagged classes ([C]; absent: every class).
  c.fusion.hypothesis_limit = get<i64>(d, "hypothesis_limit");
  if (c.fusion.hypothesis_limit < 0) throw ValueError("hypothesis_limit must be non-negative");
  if (d.contains("hypothesis_classes"))
    for (const i64 v : to_vector(integer_array(d["hypothesis_classes"], "hypothesis_classes")))
      c.fusion.hypothesis_classes.push_back(v != 0);
  if (d.contains("class_relatedness"))
    c.class_relatedness = to_mat(py::cast<carray<f64>>(d["class_relatedness"]), "class_relatedness");
  c.max_frame_workers = get<i32>(d, "max_frame_workers");
  if (d.contains("stage_timing")) c.stage_timing = get<bool>(d, "stage_timing");
  if (d.contains("diagnostics")) c.diagnostics = get<bool>(d, "diagnostics");
  if (d.contains("extent_validation")) c.extent_validation = get<bool>(d, "extent_validation");
  c.pool_strength = get<f64>(d, "pool_strength");
  c.pool_sigma = get<f64>(d, "pool_sigma");
  c.pool_kappa = get<f64>(d, "pool_kappa");
  c.top1_size_ref = get<f64>(d, "top1_size_ref");
  c.top1_size_power = get<f64>(d, "top1_size_power");
  if (!(c.pool_strength >= 0) || !(c.pool_sigma > 0) || !(c.pool_kappa >= 0) || !std::isfinite(c.pool_strength) ||
      !std::isfinite(c.pool_sigma) || !std::isfinite(c.pool_kappa))
    throw ValueError("pool_strength and pool_kappa must be finite and >= 0, pool_sigma finite and > 0");
  if (!(c.top1_size_power >= 0) || !std::isfinite(c.top1_size_power) || !(c.top1_size_ref > 0) ||
      !std::isfinite(c.top1_size_ref))
    throw ValueError("top1_size_power must be finite and >= 0, top1_size_ref finite and > 0");
  if (!c.class_presence.empty() && c.class_presence.size() != c.class_ids.size())
    throw ValueError("class_presence must be empty or have one entry per class");
  for (const f64 v : c.class_presence)
    if (!(v >= 0 && v < 1) || !std::isfinite(v)) throw ValueError("class_presence entries must be finite and in [0, 1)");
  if (!c.class_prior.empty() && c.class_prior.size() != c.class_ids.size())
    throw ValueError("class_prior must be empty or have one entry per class");
  for (const f64 v : c.class_prior)
    if (!(v > 0) || !std::isfinite(v)) throw ValueError("class_prior entries must be finite and > 0");
  return c;
}

SceneFrames parse_frames(const py::dict& d) {
  SceneFrames f;
  f.frame_ids = to_vector(integer_array(d["frame_ids"], "frame_ids"));
  auto poses = py::cast<carray<f64>>(d["poses"]);
  const i64 n = static_cast<i64>(f.frame_ids.size());
  require_shape(poses, {n, 4, 4}, "poses");
  f.poses.resize(static_cast<size_t>(n));
  for (i64 i = 0; i < n; ++i)
    for (int k = 0; k < 16; ++k) f.poses[i][k] = poses.data()[i * 16 + k];
  f.color = to_camera(py::cast<carray<f64>>(d["color_K"]), get<i32>(d, "color_width"), get<i32>(d, "color_height"));
  f.depth = to_camera(py::cast<carray<f64>>(d["depth_K"]), get<i32>(d, "depth_width"), get<i32>(d, "depth_height"));
  f.depth_paths = get<std::vector<std::string>>(d, "depth_paths");
  f.depth_shift = get<f32>(d, "depth_shift");
  return f;
}

// scene_info.json "partition_check". A MeshSegmenter partition covers every vertex with connected, non-empty
// leaves, and an isolated vertex is a leaf of its own.
py::dict partition_check_dict(const PartitionReport& r) {
  py::dict d;
  d["num_vertices"] = r.num_vertices;
  d["num_leaves"] = r.num_leaves;
  d["coverage"] = 1.0;
  d["uncovered_vertices"] = 0;
  d["empty_leaves"] = 0;
  d["leaf_size_min"] = r.leaf_size_min;
  d["leaf_size_median"] = r.leaf_size_median;
  d["leaf_size_max"] = r.leaf_size_max;
  d["singleton_leaves"] = r.singleton_leaves;
  d["disconnected_leaves"] = 0;
  d["isolated_vertices"] = r.isolated_vertices;
  d["isolated_singleton_leaves"] = r.isolated_vertices;
  d["ok"] = true;
  return d;
}

py::dict result_dict(SceneResult&& r) {
  py::dict d;
  d["num_vertices"] = r.num_vertices;
  d["num_faces"] = r.num_faces;
  d["num_edges"] = r.num_edges;
  d["num_leaves"] = r.partition.num_leaves;
  d["point_to_leaf"] = to_numpy(std::move(r.partition.point_to_leaf));
  d["partition_check"] = partition_check_dict(r.partition_report);
  std::vector<i64> visible, masks;
  std::vector<f64> coverage;
  for (const auto& s : r.view_stats) {
    visible.push_back(s.visible_vertices);
    masks.push_back(s.num_masks);
    coverage.push_back(s.mask_pixel_coverage);
  }
  d["visible_vertices_per_view"] = to_numpy(std::move(visible));
  d["masks_per_view"] = to_numpy(std::move(masks));
  d["mask_pixel_coverage"] = to_numpy(std::move(coverage));
  d["observed_vertex_fraction"] = r.observed_vertex_fraction;
  d["semantic_observed_vertex_fraction"] = r.semantic_observed_vertex_fraction;
  d["semantic_views"] = r.semantic_views;
  d["sem_labels"] = to_numpy(std::move(r.semantic.labels));
  d["sem_scores"] = to_numpy(std::move(r.semantic.scores));
  d["sem_source_level"] = to_numpy(std::move(r.semantic.source_level));
  // 0/1 bytes: viewed as a bool array without a copy.
  d["observed"] = to_numpy(std::move(r.observed)).attr("view")(py::dtype::of<bool>());
  d["regions"] = py::cast(std::move(r.regions));
  d["num_instances"] = r.num_instances;
  d["instance_owner"] = to_numpy(std::move(r.instance_owner));
  d["num_hierarchy"] = r.num_hierarchy;
  d["num_first_tier"] = r.num_first_tier;
  d["num_lifted"] = r.num_lifted;
  d["num_attached_leaves"] = r.num_attached_leaves;
  d["labels"] = to_numpy(std::move(r.labels));
  d["scores"] = to_numpy(std::move(r.scores));
  d["hyp_instance"] = to_numpy(std::move(r.hypotheses.instance));
  d["hyp_label"] = to_numpy(std::move(r.hypotheses.label));
  d["hyp_score"] = to_numpy(std::move(r.hypotheses.score));
  d["num_class_hypotheses"] = r.num_class_hypotheses;
  py::list stages;
  for (const auto& s : r.sai3d.stages) {
    py::dict st;
    st["threshold"] = s.threshold;
    st["primitives"] = s.primitives;
    st["regions"] = s.regions;
    st["all_zero_similarity"] = s.all_zero_similarity;
    stages.append(st);
  }
  py::dict sai;
  sai["stage_diagnostics"] = stages;
  sai["leaves_never_observed"] = r.sai3d.leaves_never_observed;
  sai["direct_pairs_never_coobserved"] = r.sai3d.direct_pairs_never_coobserved;
  sai["failed_stages"] = py::cast(r.sai3d.failed_stages);
  sai["num_views"] = r.sai3d.num_views;
  d["sai3d"] = sai;
  auto& extent = r.extent_validation;
  if (extent.pre_nms_scores.cols > 0) {
    d["pre_nms_scores"] = to_numpy(std::move(extent.pre_nms_scores));
    d["ranking_class_scores"] = to_numpy(std::move(extent.ranking_class_scores));
    d["dedup_indices"] = to_numpy(std::move(extent.dedup_indices));
    d["dedup_labels"] = to_numpy(std::move(extent.dedup_labels));
    d["dedup_scores"] = to_numpy(std::move(extent.dedup_scores));
  }
  if (r.diagnostics.filled) {  // SceneConfig::diagnostics
    SceneDiagnostics& g = r.diagnostics;
    py::dict dg;
    dg["evidence"] = to_numpy(std::move(g.evidence));
    dg["sums"] = to_numpy(std::move(g.sums));
    dg["weights"] = to_numpy(std::move(g.weights));
    dg["decision"] = to_numpy(std::move(g.decision));
    dg["top1_decision"] = to_numpy(std::move(g.top1_decision));
    dg["quality"] = to_numpy(std::move(g.quality));
    dg["extents"] = to_numpy(std::move(g.extents));
    dg["observed_regions"] = py::cast(std::move(g.observed_regions));
    dg["leaf_class"] = to_numpy(std::move(g.leaf_class));
    dg["leaf_fit"] = to_numpy(std::move(g.leaf_fit));
    d["diagnostics"] = dg;
  }
  return d;
}

}  // namespace

void bind_scene(py::module_& parent) {
  py::module_ m = parent.def_submodule("scene", "Streaming scene pipeline");

  py::class_<Scene, SceneHolder>(m, "Scene", "Streaming C++ scene pipeline; see cpp/include/ov3d/scene.hpp.")
      .def(py::init([](const py::dict& config, const std::string& mesh_path, const py::dict& frames) {
             SceneConfig c = parse_config(config);
             SceneFrames f = parse_frames(frames);
             py::gil_scoped_release release;
             return SceneHolder(new Scene(std::move(c), mesh_path, std::move(f)));
           }),
           py::arg("config"), py::arg("mesh_path"), py::arg("frames"))
      .def_property_readonly("num_frames", &Scene::num_frames)
      .def("add_prediction",
           [](Scene& s, i64 frame_index, i64 frame_id, i32 height, i32 width, carray<u8> masks_packed,
              carray<f32> scores, carray<f32> class_scores) {
             // One entry per mask (to_vector would flatten (N, 1) arrays and count a 0-d array as one mask).
             if (scores.ndim() != 1) throw ValueError("scores must have shape (N,)");
             FramePrediction p;
             p.frame_id = frame_id;
             p.height = height;
             p.width = width;
             p.num_masks = static_cast<i32>(scores.size());
             if (masks_packed.ndim() != 2 && masks_packed.size() != 0)
               throw ValueError("masks_packed must be (n, ceil(h*w/8))");
             if (class_scores.ndim() != 2) throw ValueError("class_scores must be (n, C)");
             release_dropped();
             p.scores = to_vector(scores);
             // The packed masks (np.packbits) are read in place until the frame is distilled, so the caller must not
             // modify them before finish(): copying them (0.35 MB per ScanNet frame) took 0.08 ms per frame on the
             // thread that streams the predictions, on the critical path after the last batch. The frame worker that
             // drops them must not wait for the GIL: the array is released by a later call (release_dropped).
             if (masks_packed.size() > 0) {
               p.masks_view = masks_packed.data();
               p.masks_view_bytes = static_cast<i64>(masks_packed.size());
               p.masks_owner = std::shared_ptr<const void>(masks_packed.inc_ref().ptr(), [](const void* owner) {
                 release_later(static_cast<PyObject*>(const_cast<void*>(owner)));
               });
             }
             // The class scores are copied without the GIL (this call's arguments keep them alive), so a thread
             // streaming predictions does not hold up the thread that runs YOLOE.
             const f32* score_data = class_scores.data();
             p.class_scores.rows = class_scores.shape(0);
             p.class_scores.cols = class_scores.shape(1);
             py::gil_scoped_release release;
             p.class_scores.data.assign(score_data, score_data + p.class_scores.rows * p.class_scores.cols);
             s.add_prediction(frame_index, std::move(p));
           },
           py::arg("frame_index"), py::arg("frame_id"), py::arg("height"), py::arg("width"), py::arg("masks_packed"),
           py::arg("scores"), py::arg("class_scores"))
      .def("finish",
           [](Scene& s) {
             SceneResult r;
             {
               py::gil_scoped_release release;
               r = s.finish();
             }
             release_dropped();  // every frame is distilled
             return result_dict(std::move(r));
           })
      .def("stage_times", &Scene::stage_times);

  m.def("pack_region_masks",
        [](const py::object& indptr, const py::object& leaves, const py::object& point_to_leaf, i32 num_leaves) {
          const carray<i64> starts = integer_array<i64>(indptr, "indptr");
          const carray<i32> members = integer_array<i32>(leaves, "leaves");
          if (starts.ndim() != 1 || members.ndim() != 1) throw ValueError("indptr and leaves must be 1-D");
          LeafSets regions(num_leaves);
          regions.indptr = to_vector(starts);
          regions.leaves = to_vector(members);
          Partition p;
          p.point_to_leaf = leaf_index_vector(point_to_leaf);
          p.num_leaves = num_leaves;
          std::vector<u8> out;
          {
            py::gil_scoped_release release;
            out = pack_region_masks(regions, p, pool());
          }
          const py::ssize_t rows = regions.size(), cols = (static_cast<py::ssize_t>(p.point_to_leaf.size()) + 7) / 8;
          return to_numpy(std::move(out), {rows, cols});
        },
        py::arg("indptr"), py::arg("leaves"), py::arg("point_to_leaf"), py::arg("num_leaves"),
        "np.packbits(region vertex masks, axis=1) of the regions leaves[indptr[r]:indptr[r + 1]] over the\n"
        "partition's leaves (instances.npz region_indptr / region_leaves).");
}

}  // namespace ov3d
