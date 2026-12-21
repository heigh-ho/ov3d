// Streaming scene pipeline (see scene.hpp): geometry driver, frame workers and the post-frame stages.
#include "ov3d/scene.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "ov3d/graph.hpp"
#include "ov3d/io.hpp"
#include "ov3d/timing.hpp"
#include "ov3d/util.hpp"

namespace ov3d {
namespace {

LeafSets concat(const LeafSets& a, const LeafSets& b) {
  LeafSets out(a.num_leaves);
  out.leaves.reserve(a.leaves.size() + b.leaves.size());
  out.append(a);
  out.append(b);
  return out;
}

// The class index of every class id: its first position in ``ids`` (like std::find).
std::unordered_map<i64, i64> class_positions(const std::vector<i64>& ids) {
  std::unordered_map<i64, i64> out;
  out.reserve(ids.size());
  for (size_t c = 0; c < ids.size(); ++c) out.emplace(ids[c], static_cast<i64>(c));
  return out;
}

// Bounded agreement between each mask and the predicted semantic leaf labels:
// floor + (1 - floor) * (agree / size), matching the Top-1 semantic agreement factor.
// ``labels`` are class ids (``position``: their C class indices).
Mat<f32> semantic_mask_support(const LeafSets& masks, const std::vector<i32>& labels,
                               const std::vector<f64>& leaf_size, const std::unordered_map<i64, i64>& position,
                               i64 C, f64 floor, ThreadPool* pool) {
  std::vector<i32> cls(labels.size(), -1);
  for (size_t l = 0; l < labels.size(); ++l) {
    const auto it = position.find(labels[l]);
    if (it != position.end()) cls[l] = static_cast<i32>(it->second);
  }
  const f32 floor_f = static_cast<f32>(floor);
  const f64 one_minus_floor = 1.0 - floor;
  Mat<f32> support(masks.size(), C);
  parallel_for(pool, 0, masks.size(), 32, [&](i64 a, i64 b) {
    std::vector<f64> hit(static_cast<size_t>(C), 0.0);
    std::vector<i32> touched;
    for (i64 r = a; r < b; ++r) {
      f32* row = support.row(r);
      std::fill(row, row + C, floor_f);
      touched.clear();
      f64 size = 0.0;
      for (i32 l : masks[r]) {
        const f64 ls = leaf_size[l];
        size += ls;
        const i32 c = cls[l];
        if (c >= 0 && ls > 0.0) {
          if (hit[c] == 0.0) touched.push_back(c);
          hit[c] += ls;
        }
      }
      if (size > 0.0) {
        for (i32 c : touched) {
          row[c] = static_cast<f32>(floor + one_minus_floor * (hit[c] / size));
          hit[c] = 0.0;
        }
      } else {
        for (i32 c : touched) hit[c] = 0.0;
      }
    }
  });
  return support;
}

// Total surface area of the mesh triangles (m^2). Fixed chunks summed in order: independent of the pool.
f64 mesh_surface_area(const Mesh& mesh, ThreadPool* pool) {
  const i64 F = mesh.num_faces(), grain = i64{1} << 16;
  const f32* x = mesh.vertices.data();
  const i32* t = mesh.faces.data();
  std::vector<f64> part(static_cast<size_t>((F + grain - 1) / grain), 0.0);
  parallel_for(pool, 0, F, grain, [&](i64 a, i64 b) {
    for (i64 c = a; c < b; c += grain) {
      f64 sum = 0.0;
      for (i64 f = c; f < std::min(c + grain, b); ++f) {
        const f32 *p = x + 3 * static_cast<i64>(t[3 * f]), *q = x + 3 * static_cast<i64>(t[3 * f + 1]),
                  *r = x + 3 * static_cast<i64>(t[3 * f + 2]);
        const f64 u[3] = {f64(q[0]) - p[0], f64(q[1]) - p[1], f64(q[2]) - p[2]};
        const f64 v[3] = {f64(r[0]) - p[0], f64(r[1]) - p[1], f64(r[2]) - p[2]};
        const f64 n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        sum += 0.5 * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
      }
      part[static_cast<size_t>(c / grain)] = sum;
    }
  });
  f64 total = 0.0;
  for (f64 v : part) total += v;
  return total;
}

// The total of ``per_leaf`` over the leaves of every region.
std::vector<f64> region_totals(const LeafSets& regions, const std::vector<f64>& per_leaf) {
  std::vector<f64> out(static_cast<size_t>(regions.size()), 0.0);
  for (i64 r = 0; r < regions.size(); ++r)
    for (i32 l : regions[r]) out[static_cast<size_t>(r)] += per_leaf[static_cast<size_t>(l)];
  return out;
}

f64 row_max_positive(const Mat<f64>& scores, i64 row) {
  f64 best = 0.0;
  const f64* p = scores.row(row);
  for (i64 c = 0; c < scores.cols; ++c) best = std::max(best, p[c]);
  return best;
}

}  // namespace

std::vector<u8> pack_region_masks(const LeafSets& regions, const Partition& partition, ThreadPool* pool) {
  const i64 n = static_cast<i64>(partition.point_to_leaf.size());
  const i64 row_bytes = (n + 7) / 8;
  const i64 P = regions.size();
  const i32 L = partition.num_leaves;
  // Inputs come straight from Python: check every index used below.
  if (L < 0) throw ValueError("num_leaves must be >= 0");
  regions.check_indptr("pack_region_masks");
  for (i32 leaf : regions.leaves)
    if (leaf < 0 || leaf >= L) throw ValueError("region leaf index out of range [0, num_leaves)");
  Partition storage;
  const Partition& idx = indexed(partition, storage, pool);
  std::vector<u8> out(static_cast<size_t>(P * row_bytes), 0);
  parallel_for(pool, 0, P, 16, [&](i64 a, i64 b) {
    for (i64 r = a; r < b; ++r) {
      u8* row = out.data() + r * row_bytes;
      for (i32 leaf : regions[r])
        for (i64 k = idx.leaf_start[leaf]; k < idx.leaf_start[leaf + 1]; ++k) {
          const i64 v = idx.leaf_vertices[static_cast<size_t>(k)];
          row[v >> 3] |= static_cast<u8>(0x80u >> (v & 7));
        }
    }
  });
  return out;
}

struct Scene::Impl {
  SceneConfig cfg;
  std::string mesh_path;
  SceneFrames frames;
  ThreadPool* pool;
  StageTimes times;
  i64 F = 0;
  bool need_leaf_labels = true;
  bool output_semantic = true, output_top1 = true, output_hypotheses = true;
  bool verify_presence = false;
  bool need_region_quality = true;  // mask quality & size ranking: for instance outputs or class presence verification

  // ---- geometry, written by the driver thread before ``geometry_ready`` ----
  Mesh mesh;
  Partition partition;
  std::vector<i8> leaf_role;     // layout role per leaf (frames' pseudo-masks; empty: layout off)
  VertexChunks chunks;  // frustum culling boxes of the projections
  PartitionReport report;  // computed with the mesh adjacency
  std::vector<f64> leaf_size;
  // Geometry-only inputs of the post-frame stages, computed on the pool while frames stream (those the
  // configuration needs).
  struct TailInputs {
    CsrPattern knn_adjacency;
    Sai3dPairs sai3d_pairs;  // SAI3D's first-stage pairs (from knn_adjacency)
    Csr<i64> contacts;  // mesh-edge counts for completion, boundary quality, and neighbour vote
    std::vector<f64> boundary_weights;  // aligned with contacts.indices (neighbour vote)
    std::unique_ptr<CsrPattern> geometry;
    LeafPoints points;  // leaf-ordered coordinates, bounds and xy covariance (size prior / object context)
  } pre;
  f64 heights[2] = {0.0, 0.0};  // scene floor and top: 2nd and 99.5th percentile of the vertex heights
  f64 area_per_vertex = 0.0;  // mesh surface area / vertices (m^2; proposal size factor)

  std::thread driver;
  mutable std::mutex mutex;
  std::condition_variable cv;
  bool geometry_ready = false;
  bool driver_done = false;
  bool finished = false;
  std::exception_ptr error;

  // ---- frames ----
  std::vector<i64> waiting;  // frames received before geometry was ready
  std::deque<i64> queue;
  std::vector<FramePrediction> predictions;  // [F] (emptied once frame_pre has distilled them)
  std::vector<u8> received;
  i64 num_received = 0;
  i64 frames_done = 0;
  int active_workers = 0;
  int busy_workers = 0;  // active workers processing a frame
  int max_workers = 1;
  std::vector<std::unique_ptr<FrameEvidence>> evidence;  // [F] by frame index
  // Scratch of a frame worker (for its lifetime) or of one frame_pre run ahead, reused (avoids page faults).
  struct FrameScratch {
    FrameWorkspace workspace;
    std::vector<std::pair<i64, u64>> visible;  // commit's
    FramePre pre;                              // a worker's frame_pre result
  };
  std::vector<std::unique_ptr<FrameScratch>> scratch;

  // ---- projections and frame_pre ahead of the superpoints ----
  // A frame's projection (project_frame) needs only the mesh and the frame's depth map, and frame_pre only the
  // projection and the prediction: neither needs the superpoints. Projector tasks, queued in frame order when the
  // union-find passes start, project the frames ahead. A frame both projected and predicted before geometry is ready
  // is queued for frame_pre (``pre_queue``), which background runner tasks (at most ``max_pre_runners``, one per
  // thread: they yield to all other tasks between frames, so they only fill the threads the segmentation, the KNN
  // graph and the projectors leave idle) run ahead. What they store for the frames' workers (projections,
  // frame_pre results) is bounded by ``budget_bytes``. A frame is
  //   kPending     until a projector claims it (kProjecting), unless the scene has failed or the store is at its budget;
  //   kProjecting  while the projector projects it, then kPreQueued (the prediction is in, before geometry is ready)
  //                or kProjected; a failed projection is stored as a null result (kReady);
  //   kProjected   until a prediction arriving before geometry is ready queues it (kPreQueued);
  //   kPreQueued   until a runner claims it (kPreRunning);
  //   kPreRunning  while frame_pre runs, then kReady with its result (null if it failed: fail() has its error);
  //   kClaimed     once its worker has claimed it: from kReady (it takes the result) or from kPending, kProjected or
  //                kPreQueued (it does the rest itself); it waits while the frame is kProjecting or kPreRunning.
  // A worker therefore only ever waits for work that another thread is running, never for queued work.
  enum class FrameState : u8 { kPending, kProjecting, kProjected, kPreQueued, kPreRunning, kReady, kClaimed };
  std::mutex proj_mutex;
  std::condition_variable proj_cv;
  std::vector<FrameState> frame_state;                        // [F]
  std::vector<u8> predicted;                                  // [F] the prediction is in
  std::vector<std::unique_ptr<FrameProjection>> projections;  // [F] kProjected, kPreQueued
  std::vector<std::unique_ptr<FramePre>> pres;                // [F] kReady
  i64 stored_bytes = 0;  // bytes() of the stored projections and frame_pre results
  i64 budget_bytes = 0;  // projectors start no frame while stored_bytes >= budget_bytes
  TaskGroup* ahead = nullptr;  // the driver's background group of runners until geometry is ready (under ``mutex``)
  std::deque<i64> pre_queue;   // kPreQueued frames (and ones claimed since, skipped) in queueing order
  int pre_runners = 0;         // runners queued or running
  int max_pre_runners = 1;

  // ---- observed vertices, committed by every frame ----
  std::mutex commit_mutex;
  std::vector<u64> observed_bits;  // vertices visible in any frame
  i64 num_views = 0;               // committed frames

  Impl(SceneConfig c, std::string path, SceneFrames fr, ThreadPool* p)
      : cfg(std::move(c)), mesh_path(std::move(path)), frames(std::move(fr)), pool(p) {
    if (cfg.output_task != "all" && cfg.output_task != "semantic" && cfg.output_task != "instance-top1" &&
        cfg.output_task != "instance-top300" && cfg.output_task != "instance-top600")
      throw ValueError("output_task must be all, semantic, instance-top1, instance-top300 or instance-top600");
    output_semantic = cfg.output_task == "all" || cfg.output_task == "semantic";
    output_top1 = cfg.output_task == "all" || cfg.output_task == "instance-top1";
    if (cfg.extent_validation && !(output_top1 && cfg.class_nms && cfg.fusion.top1_nms == Top1Nms::Joint))
      throw ValueError("extent_validation requires Top-1 output and joint Top-1 NMS");
    output_hypotheses = cfg.output_task == "all" || cfg.output_task == "instance-top300" ||
                        cfg.output_task == "instance-top600";
    verify_presence = output_semantic && !cfg.class_presence.empty();
    need_region_quality = output_top1 || output_hypotheses || verify_presence;
    need_leaf_labels = output_semantic || ((output_top1 || output_hypotheses) && cfg.semantic_agreement);
    F = static_cast<i64>(frames.frame_ids.size());
    if (F == 0) throw ValueError(cfg.scene_id + ": no candidate frames");
    if (static_cast<i64>(frames.poses.size()) != F || static_cast<i64>(frames.depth_paths.size()) != F)
      throw ValueError("frame ids, poses and depth paths must have one entry per frame");
    if (cfg.class_ids.empty()) throw ValueError("class_ids must be a nonempty integer vector");
    const i64 C = static_cast<i64>(cfg.class_ids.size());
    if (cfg.size_ranges.rows != C || cfg.size_ranges.cols != 8) throw ValueError("size_ranges must be (C, 8)");
    if (cfg.room_likelihood.rows != C) throw ValueError("room_likelihood must have one row per class");
    validate(cfg.sai3d);
    if (cfg.consensus_enabled && cfg.lift && !(cfg.lift_min_cover > 0 && std::isfinite(cfg.lift_min_cover)))
      throw ValueError("lift_min_cover must be finite and > 0");
    if (!std::isfinite(cfg.preserve_expanded_lifts_max_iou) || cfg.preserve_expanded_lifts_max_iou < 0.0 ||
        cfg.preserve_expanded_lifts_max_iou > 1.0)
      throw ValueError("preserve_expanded_lifts_max_iou must be finite and in [0, 1]");
    if (!std::isfinite(cfg.fusion.presence_conc_power))
      throw ValueError("presence_conc_power must be finite");
    // The frame evidence's parameters (FrameParams), checked once for all frames.
    if (!(std::isfinite(cfg.owner_area_power) && cfg.owner_area_power >= 0))
      throw ValueError("owner_area_power must be finite and non-negative");
    if (!(std::isfinite(cfg.depth_gate_m) && cfg.depth_gate_m >= 0))
      throw ValueError("depth_gate_m must be finite and non-negative");
    if (!(std::isfinite(cfg.fusion.nms_contain_alpha) && cfg.fusion.nms_contain_alpha >= 0 &&
          cfg.fusion.nms_contain_alpha <= 1))
      throw ValueError("nms_contain_alpha must be finite and in [0, 1]");
    if (!(std::isfinite(cfg.fusion.class_conc_power) && cfg.fusion.class_conc_power >= 0))
      throw ValueError("class_conc_power must be finite and non-negative");
    if (!(std::isfinite(cfg.fusion.sem_agree_floor) && cfg.fusion.sem_agree_floor >= 0 &&
          cfg.fusion.sem_agree_floor <= 1))
      throw ValueError("sem_agree_floor must be finite and in [0, 1]");
    if (cfg.layout_enabled) {
      for (int k = 0; k < 3; ++k)
        if (cfg.layout_class[k] >= C) throw ValueError("layout classes must index the configured vocabulary");
      if (!(std::isfinite(cfg.layout_confidence) && cfg.layout_confidence >= 0.f && cfg.layout_confidence <= 1.f))
        throw ValueError("layout confidence must be finite and in [0, 1]");
    }
    cfg.projection.keep_depth = cfg.depth_gate_m > 0;  // per-mask depth gate reads vertex depths
    // Frame workers are pool tasks launched under ``mutex``; a pool without threads would run them
    // inline there and deadlock.
    if (pool->num_threads() < 1) throw ValueError("a scene needs a thread pool with at least one thread");
    received.assign(static_cast<size_t>(F), 0);
    predictions.resize(static_cast<size_t>(F));
    evidence.resize(static_cast<size_t>(F));
    frame_state.assign(static_cast<size_t>(F), FrameState::kPending);
    predicted.assign(static_cast<size_t>(F), 0);
    projections.resize(static_cast<size_t>(F));
    pres.resize(static_cast<size_t>(F));
    const int threads = pool->num_threads();
    max_workers = cfg.max_frame_workers > 0 ? cfg.max_frame_workers : std::max(1, std::min(threads, 8));
    max_pre_runners = std::max(1, threads);
    // Frame workers and frame_pre runs return their scratch on their way out, where an exception would end the
    // process (pool tasks must not throw): there are never more scratch buffers than of them running at once, at most
    // max_workers and at most F workers (a worker is launched only while more frames are queued than active workers
    // are free to take them) and at most max_pre_runners runs, so that push_back does not allocate. Not max_workers
    // alone: a limit far above the frame count (2**31 - 1) would reserve gigabytes.
    scratch.reserve(static_cast<size_t>(std::min<i64>(max_workers, F) + max_pre_runners));
    times.set_enabled(cfg.stage_timing);  // before the driver thread starts
    for (const char* stage : {"read_mesh", "coarse_superpoints", "mesh_edges", "backend_vertex_graph",
                              "read_candidate_depth", "projection", "frame_evidence", "precompute_tail"})
      times.touch(stage);
    if (cfg.layout_enabled) times.touch("layout");
    driver = std::thread([this] { run_geometry(); });
  }

  ~Impl() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!error) error = std::make_exception_ptr(RuntimeError("scene abandoned"));
      queue.clear();
      waiting.clear();
    }
    if (driver.joinable()) driver.join();
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return active_workers == 0; });
  }

  void fail(std::exception_ptr e) {
    std::lock_guard<std::mutex> lock(mutex);
    fail_locked(e);
  }

  void fail_locked(std::exception_ptr e) {
    if (!error) error = e;
    queue.clear();
    waiting.clear();  // buffered predictions are never used after an error (add_prediction rethrows it)
    ahead = nullptr;  // nor are frames queued for frame_pre
    cv.notify_all();
  }

  // ------------------------------------------------------------------------------------ geometry
  void run_geometry() {
    try {
      // Declared before the groups, whose tasks use them.
      std::unique_ptr<VertexKnn> vertex_knn;
      std::atomic<bool> chunks_taken{false};  // by chunks_group's task, or by this thread if that has not started
      // chunks_group (the culling boxes), edges_group (the mesh edges) and knn_group (the KNN graph's first part) are
      // waited for before the tasks that read them; tail_group (the post-frame inputs) before driver_done, like
      // proj_group (the projector tasks) and pre_group (the frame_pre runners; declared first: destroyed last). The
      // runners run in the background: their frames need not be distilled before geometry is ready (the frames'
      // workers take over then), so they never hold up a wait, and another task by at most one frame.
      TaskGroup pre_group(*pool, /*background=*/true);
      TaskGroup knn_group(*pool), edges_group(*pool), tail_group(*pool), heights_group(*pool), chunks_group(*pool),
          proj_group(*pool);
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (!error) ahead = &pre_group;
      }
      try {
        {
          ScopedStage s(&times, "read_mesh");
          mesh = read_ply_mesh(mesh_path, pool);
        }
        const i64 N = mesh.num_vertices;
        observed_bits.assign(static_cast<size_t>((N + 63) / 64), 0);  // before frame_pre runs (commit)
        // Projections computed ahead are stored up to about one densely projected frame (13 bytes per vertex kept)
        // per frame worker; the frames beyond are projected by their workers, so this memory grows with the
        // workers, not with the frames.
        budget_bytes = std::min<i64>(max_workers, F) * 17 * N;
        // The scene's floor and top heights (layout roles, size prior), while the superpoints are made.
        heights_group.run([this, N] {
          ScopedStage s(&times, "layout");
          height_percentiles(mesh.vertices.data(), N, 2.0, 99.5, heights);
        });
        if (need_region_quality && cfg.top1_size_power > 0) {
          // The scene's mean surface area per vertex (proposal size factor in m^2).
          tail_group.run([this, N] {
            ScopedStage s(&times, "mesh_area");
            area_per_vertex = N > 0 ? mesh_surface_area(mesh, pool) / static_cast<f64>(N) : 0.0;
          });
        }
        chunks_group.run([this, N, &chunks_taken] {
          if (!chunks_taken.exchange(true)) chunks = vertex_chunks(mesh.vertices.data(), N, pool);
        });
        {
          // The frames wait for the superpoints: the segmenter prepares its edges on the whole pool and keeps some of
          // the workers for its passes, while the others build the mesh edges and survey the KNN graph's vertices (both
          // read after the passes), and project the frames (queued behind them, in frame order).
          ScopedStage s(&times, "coarse_superpoints");
          auto segmenter =
              std::make_shared<MeshSegmenter>(mesh, cfg.segmentator_kthresh, cfg.segmentator_min_verts, pool);
          // The segmenter may hold every worker until run() is over: nothing here may wait for a task that has not
          // started, and an exception must let the workers go before the groups' destructors wait for their tasks.
          struct Dismissal {
            std::shared_ptr<MeshSegmenter> of;
            ~Dismissal() {
              if (of) of->dismiss();
            }
          } dismissal{segmenter};
          mesh.normals = segmenter->normals();
          edges_group.run([this, segmenter] {
            ScopedStage s(&times, "mesh_edges");
            mesh.edges = segmenter->edges();
          });
          knn_group.run([this, segmenter, N, &vertex_knn] {
            ScopedStage s(&times, "backend_vertex_graph");
            vertex_knn =
                std::make_unique<VertexKnn>(mesh.vertices.data(), N, segmenter->order().data(), cfg.knn_k, pool);
          });
          if (!chunks_taken.exchange(true)) {  // its task has not started
            chunks = vertex_chunks(mesh.vertices.data(), N, pool);
          } else {
            chunks_group.wait(false);  // not helping: the task picked up could be a frame's projection
          }
          for (i64 f = 0; f < F; ++f) proj_group.run([this, f] { project_ahead(f); });
          partition = segmenter->run();
          dismissal.of.reset();
          tail_group.run([segmenter = std::move(segmenter)]() mutable { segmenter.reset(); });  // a lot to unmap
          // SAI3D's first-stage inputs, queued ahead of the frames' workers: those hold the pool until the last frame.
          tail_group.run([this, &knn_group, &vertex_knn] {
            knn_group.wait();  // helping: on a small pool its task may not have started
            ScopedStage s(&times, "precompute_tail");
            pre.knn_adjacency = vertex_knn->leaf_adjacency(partition.point_to_leaf.data(), partition.num_leaves, pool);
            vertex_knn.reset();
            pre.sai3d_pairs = sai3d_pairs(pre.knn_adjacency, cfg.sai3d, pool);
          });
          index_leaves(partition, pool);
        }
        const i32 L = partition.num_leaves;
        leaf_size.resize(static_cast<size_t>(L));
        for (i32 l = 0; l < L; ++l)
          leaf_size[l] = static_cast<f64>(partition.leaf_start[l + 1] - partition.leaf_start[l]);
        // Start post-frame geometry inputs right away so they overlap layout roles and frame workers.
        if (needs_leaf_points()) {
          tail_group.run([this] {
            ScopedStage s(&times, "precompute_tail");
            pre.points = leaf_points(mesh.vertices.data(), mesh.num_vertices, partition, pool);
          });
        }
        edges_group.wait();
        tail_group.run([this] {
          ScopedStage s(&times, "precompute_tail");
          const bool need_weights = need_leaf_labels && cfg.fusion.neighbor_strength > 0;
          pre.contacts = leaf_contacts(partition.point_to_leaf.data(), mesh.num_vertices, partition.num_leaves,
                                       mesh.edges.data(), mesh.num_edges(), pool,
                                       need_weights ? mesh.normals.data() : nullptr,
                                       need_weights ? &pre.boundary_weights : nullptr);
          CsrPattern mesh_adjacency;
          mesh_adjacency.rows = pre.contacts.rows;
          mesh_adjacency.cols = pre.contacts.cols;
          mesh_adjacency.indptr = pre.contacts.indptr;
          mesh_adjacency.indices = pre.contacts.indices;
          report = partition_report(partition, mesh_adjacency);
          if (needs_geometry()) pre.geometry = make_geometry(mesh_adjacency);
        });
        heights_group.wait();
        if (cfg.layout_enabled) {
          ScopedStage s(&times, "layout");
          leaf_role = leaf_layout_roles(mesh.vertices.data(), mesh.normals.data(), partition, cfg.layout, heights,
                                        cfg.layout_class, pool);
        }
        {
          std::lock_guard<std::mutex> lock(mutex);
          geometry_ready = true;
          ahead = nullptr;  // the frames' workers run frame_pre from now on
          queue.insert(queue.end(), waiting.begin(), waiting.end());
          waiting.clear();
          launch_workers_locked();
        }
        cv.notify_all();
        tail_group.wait();
        proj_group.wait();
        pre_group.wait();
      } catch (...) {
        // Recorded before the groups' destructors wait for their queued tasks: the projector tasks then skip their
        // frames, and this is the error the scene reports.
        fail(std::current_exception());
      }
    } catch (...) {  // the task groups could not be made
      fail(std::current_exception());
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      driver_done = true;
    }
    cv.notify_all();
  }

  // What the post-frame stages of this configuration read (run_configuration).
  bool needs_geometry() const {  // the safe (convex or smooth) leaf connections
    return (cfg.consensus_enabled && cfg.consensus_refine) ||
           (need_region_quality && cfg.mask_quality) ||
           (cfg.consensus_enabled && cfg.complete_unobserved) ||
           (cfg.hierarchy && cfg.sai3d.geom_cc);
  }

  bool needs_leaf_points() const {  // leaf-ordered coordinates, bounds and xy covariance
    const bool need_rank_scores = cfg.context_score && need_region_quality;
    const bool object_context =
        (need_leaf_labels || output_top1 || need_rank_scores) && cfg.object_context != 0 &&
        cfg.class_relatedness.rows > 0;
    return cfg.size_strength != 0 || object_context;
  }

  // Frame f's projection (project_frame) from its depth map.
  std::unique_ptr<FrameProjection> project(i64 f) {
    Mat<f32> depth;
    {
      ScopedStage s(&times, "read_candidate_depth");
      depth = read_depth_png(frames.depth_paths[f], frames.depth_shift);
    }
    ScopedStage s(&times, "projection");
    return std::make_unique<FrameProjection>(project_frame(mesh.vertices.data(), mesh.normals.data(),
                                                           mesh.num_vertices, frames.poses[f], frames.color,
                                                           frames.depth, depth, cfg.projection, chunks));
  }

  bool failed() const {
    std::lock_guard<std::mutex> lock(mutex);
    return static_cast<bool>(error);
  }

  // Geometric adjacency of the leaves on ``adjacency`` (consensus_geometry / mask quality).
  std::unique_ptr<CsrPattern> make_geometry(const CsrPattern& adjacency) const {
    return std::make_unique<CsrPattern>(geometric_adjacency(
        adjacency, partition, mesh.vertices.data(), mesh.normals.data(), leaf_size, cfg.smooth_angle_deg, pool));
  }

  // ---------------------------------------------------------------------- frames ahead of geometry
  // frame_pre's parameters for a prediction (they do not read the superpoints or the layout roles).
  FrameParams pre_params(const FramePrediction& pred) const {
    FrameParams params;
    params.num_classes = static_cast<i32>(cfg.class_ids.size());
    params.layout = cfg.layout_enabled;
    params.owner_area_power = cfg.owner_area_power;
    params.depth_gate_m = cfg.depth_gate_m;
    if (pred.width != frames.color.width || pred.height != frames.color.height) {
      // Masks on another grid than the colour image (YOLOE's native grid): pixel centres map as
      // x' = (x + 0.5) * s - 0.5. The culled projection holds every vertex such masks can need.
      params.mask_sx = static_cast<f32>(static_cast<f64>(pred.width) / frames.color.width);
      params.mask_sy = static_cast<f32>(static_cast<f64>(pred.height) / frames.color.height);
      params.mask_ox = 0.5f * params.mask_sx - 0.5f;
      params.mask_oy = 0.5f * params.mask_sy - 0.5f;
    }
    return params;
  }

  // frame_post's parameters (after geometry is ready: they read the layout roles).
  FrameParams post_params() const {
    FrameParams params;
    params.num_classes = static_cast<i32>(cfg.class_ids.size());
    if (!leaf_role.empty()) {  // layout pseudo-masks
      params.leaf_role = leaf_role.data();
      for (int k = 0; k < 3; ++k) params.layout_class[k] = cfg.layout_class[k];
      params.layout_confidence = cfg.layout_confidence;
    }
    return params;
  }

  // frame_pre of frame f into ``out``, its visible vertices committed; the prediction's masks go.
  void distil(i64 f, const FrameProjection& projection, FrameScratch& fs, FramePre& out) {
    FramePrediction& pred = predictions[f];
    {
      ScopedStage s(&times, "frame_evidence");
      frame_pre(pre_params(pred), pred, projection, fs.workspace, out);
    }
    commit(projection, fs.visible);
    pred = FramePrediction();
  }

  // A scratch from the reused ones, or a new one (may throw: out of memory).
  std::unique_ptr<FrameScratch> take_scratch() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!scratch.empty()) {
        std::unique_ptr<FrameScratch> fs = std::move(scratch.back());
        scratch.pop_back();
        return fs;
      }
    }
    return std::make_unique<FrameScratch>();
  }

  void give_back(std::unique_ptr<FrameScratch> fs) {  // does not allocate (see the reservation)
    std::lock_guard<std::mutex> lock(mutex);
    scratch.push_back(std::move(fs));
  }

  // frame_pre of frame f by a runner (never throws), which has claimed the frame (kPreRunning): stores the result
  // (null if it failed: fail() has its error) and marks the frame kReady.
  void pre_ahead(i64 f, std::unique_ptr<FrameProjection> projection) {
    std::unique_ptr<FramePre> out;
    std::unique_ptr<FrameScratch> fs;
    try {
      fs = take_scratch();
      out = std::make_unique<FramePre>();
      distil(f, *projection, *fs, *out);
    } catch (...) {
      out.reset();
      fail(std::current_exception());
    }
    if (fs) give_back(std::move(fs));
    projection.reset();
    {
      std::lock_guard<std::mutex> lock(proj_mutex);
      if (out) stored_bytes += out->bytes();
      pres[f] = std::move(out);
      frame_state[f] = FrameState::kReady;
    }
    proj_cv.notify_all();
  }

  // Projector task of frame f (a pool task: never throws). The frame is left to its worker when the scene has failed
  // (nothing reads it then), when the worker has claimed it, or when the store is at its budget.
  void project_ahead(i64 f) {
    if (failed()) return;
    {
      std::lock_guard<std::mutex> lock(proj_mutex);
      if (frame_state[f] != FrameState::kPending || stored_bytes >= budget_bytes) return;
      frame_state[f] = FrameState::kProjecting;
    }
    std::unique_ptr<FrameProjection> projection;
    try {
      projection = project(f);
    } catch (...) {
      fail(std::current_exception());
    }
    TaskGroup* group;  // alive: the driver waits for the projectors first
    bool launch = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      group = ahead;
      std::lock_guard<std::mutex> plock(proj_mutex);
      if (projection) stored_bytes += projection->bytes();
      projections[f] = std::move(projection);
      if (!projections[f]) {
        frame_state[f] = FrameState::kReady;  // a null result
      } else {
        frame_state[f] = FrameState::kProjected;
        if (predicted[f] && group) launch = queue_pre_locked(f);
      }
    }
    proj_cv.notify_all();
    if (launch) launch_pre_runner(*group);
  }

  // Queues projected and predicted frame f for frame_pre (under proj_mutex); true: launch a runner.
  bool queue_pre_locked(i64 f) {
    try {
      pre_queue.push_back(f);
    } catch (...) {  // not queued (out of memory): its worker distils it
      return false;
    }
    frame_state[f] = FrameState::kPreQueued;
    if (pre_runners >= max_pre_runners) return false;
    ++pre_runners;
    return true;
  }

  void launch_pre_runner(TaskGroup& group) {
    try {
      group.run([this] { pre_runner(); });
    } catch (...) {  // not queued (out of memory): the frames' workers claim them
      std::lock_guard<std::mutex> lock(proj_mutex);
      --pre_runners;
    }
  }

  // frame_pre runner (a background pool task: never throws): distils the queued frames until none is left. Before
  // each frame it runs the queued (not background) tasks, so a runner holds up other work by at most one frame.
  void pre_runner() {
    for (;;) {
      while (pool->try_run_one()) {
      }
      const bool stop = failed();
      i64 f = -1;
      std::unique_ptr<FrameProjection> projection;
      {
        std::lock_guard<std::mutex> lock(proj_mutex);
        while (!pre_queue.empty() && frame_state[pre_queue.front()] != FrameState::kPreQueued) pre_queue.pop_front();
        if (stop || pre_queue.empty()) {
          --pre_runners;
          return;
        }
        f = pre_queue.front();
        pre_queue.pop_front();
        frame_state[f] = FrameState::kPreRunning;
        projection = std::move(projections[f]);
        stored_bytes -= projection->bytes();
      }
      pre_ahead(f, std::move(projection));
    }
  }

  // -------------------------------------------------------------------------------------- frames
  // Called with ``mutex`` held, so a worker cannot start (and count itself out) before it is counted. A
  // worker that cannot be enqueued (out of memory) fails the scene: the frames queued for it would never
  // be processed, and finish() and ~Impl would wait for them forever. Busy workers take no queued frame: frames
  // streamed in while others are processed each get a worker (up to max_workers) rather than wait for one.
  void launch_workers_locked() {
    while (!error && active_workers < max_workers &&
           static_cast<i64>(queue.size()) > active_workers - busy_workers) {
      try {
        pool->enqueue([this] { frame_worker(); });
      } catch (...) {
        fail_locked(std::current_exception());
        throw;
      }
      ++active_workers;
    }
  }

  void frame_worker() {
    std::unique_ptr<FrameScratch> fs;
    try {
      fs = take_scratch();
    } catch (...) {  // out of memory: fail the scene (an exception would end the process)
      std::lock_guard<std::mutex> lock(mutex);
      fail_locked(std::current_exception());
      --active_workers;
      cv.notify_all();
      return;
    }
    for (;;) {
      i64 f;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (queue.empty() || error) {
          scratch.push_back(std::move(fs));
          --active_workers;
          cv.notify_all();
          return;
        }
        f = queue.front();
        queue.pop_front();
        ++busy_workers;
      }
      try {
        process_frame_item(f, *fs);
      } catch (...) {
        fail(std::current_exception());
      }
      {
        std::lock_guard<std::mutex> lock(mutex);
        ++frames_done;
        --busy_workers;
      }
      cv.notify_all();
    }
  }

  void process_frame_item(i64 f, FrameScratch& fs) {
    // Claim the frame: take frame_pre's result, or do what no other thread has started.
    std::unique_ptr<FramePre> stored;
    std::unique_ptr<FrameProjection> projection;
    FrameState state;
    {
      std::unique_lock<std::mutex> lock(proj_mutex);
      proj_cv.wait(lock, [&] {
        return frame_state[f] != FrameState::kProjecting && frame_state[f] != FrameState::kPreRunning;
      });
      state = frame_state[f];
      frame_state[f] = FrameState::kClaimed;
      if (state == FrameState::kReady) {
        stored = std::move(pres[f]);
        if (stored) stored_bytes -= stored->bytes();
      } else if (state == FrameState::kProjected || state == FrameState::kPreQueued) {
        projection = std::move(projections[f]);
        stored_bytes -= projection->bytes();
      }
    }
    FramePre* distilled = stored.get();
    if (state == FrameState::kReady) {
      if (!stored) throw RuntimeError(cfg.scene_id + ": the projection of a frame failed");  // fail() has its error
    } else {
      if (!projection) projection = project(f);
      distil(f, *projection, fs, fs.pre);
      projection.reset();
      distilled = &fs.pre;
    }
    auto ev = std::make_unique<FrameEvidence>();
    {
      ScopedStage s(&times, "frame_evidence");
      *ev = frame_post(partition, post_params(), *distilled, fs.workspace);
    }
    evidence[f] = std::move(ev);
  }

  // A frame's visible vertices join the observed ones (a bitwise OR: frames finish in any order). The projection's
  // vertices ascend, so the bits of each word it touches are gathered first (``visible``) and ORed in at once.
  void commit(const FrameProjection& projection, std::vector<std::pair<i64, u64>>& visible) {
    visible.clear();
    for (i64 k = 0; k < projection.size(); ++k)
      if (projection.flags[k] & kProjVisible) {
        const i64 v = projection.vertex[k], w = v >> 6;
        const u64 bit = u64{1} << (v & 63);
        if (!visible.empty() && visible.back().first == w) {
          visible.back().second |= bit;
        } else {
          visible.emplace_back(w, bit);
        }
      }
    std::lock_guard<std::mutex> lock(commit_mutex);
    for (const auto& [w, bits] : visible) observed_bits[w] |= bits;
    ++num_views;
  }

  void add_prediction(i64 f, FramePrediction pred) {
    std::lock_guard<std::mutex> lock(mutex);
    if (error) std::rethrow_exception(error);
    if (finished) throw RuntimeError("scene already finished");
    if (f < 0 || f >= F) throw ValueError("frame index out of range");
    if (received[f]) throw ValueError("prediction for frame index " + std::to_string(f) + " was already added");
    if (pred.frame_id != frames.frame_ids[f])
      throw ValueError("prediction for frame index " + std::to_string(f) + " has frame_id " +
                       std::to_string(pred.frame_id) + ", expected " + std::to_string(frames.frame_ids[f]));
    // Image size first: it bounds row_bytes() so the mask buffer size below cannot overflow.
    if (pred.height < 1 || pred.width < 1)
      throw ValueError("masks must have shape (N, H, W) with positive image dimensions");
    if (pred.height > (1 << 24) || pred.width > (1 << 24))
      throw ValueError("image dimensions above 2**24 are not supported");
    if (static_cast<i64>(pred.height) * pred.width > std::numeric_limits<i32>::max())
      throw ValueError("images with more than 2**31 - 1 pixels are not supported");
    const i64 C = static_cast<i64>(cfg.class_ids.size());
    if (pred.num_masks < 0 || static_cast<i64>(pred.scores.size()) != pred.num_masks ||
        pred.class_scores.rows != pred.num_masks || pred.class_scores.cols != C ||
        static_cast<i64>(pred.class_scores.data.size()) != pred.class_scores.size() ||
        pred.masks_bytes() != pred.num_masks * pred.row_bytes())
      throw ValueError("prediction arrays do not match their declared shapes");
    // Finite scores also make the owner priority order a strict total order.
    for (i64 m = 0; m < pred.num_masks; ++m) {
      if (!std::isfinite(pred.scores[m]) || pred.scores[m] < 0 || pred.scores[m] > 1)
        throw ValueError("prediction confidence must be finite and in [0,1]");
    }
    for (const f32 s : pred.class_scores.data)
      if (!(std::isfinite(s) && s >= 0.f && s <= 1.f))
        throw ValueError("class_scores must be finite (N, C) values in [0, 1]");
    // Counted once stored: if storing it fails (out of memory), the frame can be added again and finish()
    // does not wait for a frame that was never queued.
    predictions[f] = std::move(pred);
    if (!geometry_ready) {
      waiting.push_back(f);
    } else {
      queue.push_back(f);
    }
    received[f] = 1;
    ++num_received;
    bool launch = false;
    {
      std::lock_guard<std::mutex> plock(proj_mutex);
      predicted[f] = 1;
      // Before geometry is ready, a projected frame is queued for frame_pre (after, its worker distils it).
      if (!geometry_ready && ahead && frame_state[f] == FrameState::kProjected) launch = queue_pre_locked(f);
    }
    if (launch) launch_pre_runner(*ahead);
    if (geometry_ready) launch_workers_locked();
  }

  // ----------------------------------------------------------------------------------- finish
  SceneResult finish() {
    std::unique_lock<std::mutex> lock(mutex);
    if (finished) throw RuntimeError("finish() called twice");
    finished = true;
    if (!error && num_received != F) {
      throw ValueError(cfg.scene_id + ": predictions missing for " + std::to_string(F - num_received) + " of " +
                       std::to_string(F) + " candidate frames");
    }
    cv.wait(lock, [&] { return driver_done && (error || (frames_done == F && active_workers == 0)); });
    if (error) std::rethrow_exception(error);
    // Start after waiting for geometry and frame evidence, before releasing their temporary buffers.
    ScopedStage post_frame(&times, "post_frame_total");
    // Every frame is distilled: the post-frame stages do not need the frame workers' per-vertex scratch buffers.
    // Unmapping them takes a few hundred microseconds: a pool task releases them while the stages below run.
    {
      auto spare = std::make_shared<decltype(scratch)>(std::move(scratch));
      scratch.clear();
      try {
        pool->enqueue([spare] { spare->clear(); });
      } catch (...) {  // not queued (out of memory): released here
      }
    }
    lock.unlock();
    if (driver.joinable()) driver.join();
    if (num_views != F) throw RuntimeError("internal error: not every frame was committed");
    return run_configuration();
  }

  SceneResult run_configuration() {
    // The phase totals below cover disjoint intervals (proposal_generation is timed as a whole, the others sum their
    // classified stages; semantic_scoring also includes the interval of its concurrent inputs, so nms.overlap_build,
    // which runs there, is outside the nms total), except that the semantic labels' last stages (region_labels,
    // vertex_fusion) run concurrently with the instance labels' (ranking, hypotheses, nms) when both are output;
    // they exclude background precompute_tail.
    for (const char* stage : {
             "proposal_generation", "semantic_scoring", "nms", "vertex_fusion", "output_assembly",
             "proposal_generation.inputs", "proposal_generation.sai3d", "proposal_generation.seeds",
             "proposal_generation.refine_seeds", "proposal_generation.lifting",
             "proposal_generation.refine_lifts", "proposal_generation.assembly",
             "proposal_generation.completion",
             "semantic_scoring.region_evidence", "semantic_scoring.size_prior",
             "semantic_scoring.context_prior", "semantic_scoring.object_context", "semantic_scoring.pooling",
             "semantic_scoring.mask_quality", "semantic_scoring.size_ranking", "semantic_scoring.region_labels",
             "semantic_scoring.hypotheses", "semantic_scoring.ranking", "nms.overlap_build", "nms.allclass",
             "nms.top1"})
      times.touch(stage);
    SceneResult res;
    const i64 N = mesh.num_vertices;
    const i32 L = partition.num_leaves;
    const i32 C = static_cast<i32>(cfg.class_ids.size());
    // Leaves with a vertex some frame observed.
    std::vector<u8> seen(static_cast<size_t>(L), 0);
    parallel_for(pool, 0, L, 256, [&](i64 a, i64 b) {
      for (i64 l = a; l < b; ++l)
        for (i64 j = partition.leaf_start[l]; j < partition.leaf_start[l + 1] && !seen[l]; ++j) {
          const i64 v = partition.leaf_vertices[j];
          seen[l] = (observed_bits[v >> 6] >> (v & 63)) & 1;
        }
    });
    // ------------------------------------------------------------------------------- proposals
    // SAI3D gives the instances, the hierarchy seeds and through them the first tier. The index of the
    // correspondences, the lifted tier and the hosts of the unobserved leaves do not read it: the two chains run
    // concurrently, as the two chunks of one parallel_for (so this thread never runs another stage's or scene's
    // queued tasks while it waits). Their stages overlap, so proposal_generation is timed as a whole.
    ScopedStage proposals(&times, "proposal_generation");
    // The views (every frame, in frame order) and the leaf-major index of their correspondences.
    CorrList corr;
    std::vector<const Sai3dViewCounts*> counts;
    for (i64 f = 0; f < F; ++f) {
      const FrameEvidence& ev = *evidence[f];
      corr.push_back(&ev.corr);
      counts.push_back(&ev.sai3d);
      res.view_stats.push_back(ev.stats);
    }
    std::unique_ptr<CorrIndex> index;
    const ViewWeight view_weight{cfg.visible_ref};
    const std::unique_ptr<CsrPattern> geometry = std::move(pre.geometry);  // null unless needs_geometry()
    const bool lift = cfg.consensus_enabled && cfg.lift;
    const bool complete = cfg.consensus_enabled && cfg.complete_unobserved;
    LeafSets lifts;         // the lifted tier (lift)
    std::vector<i32> host;  // every leaf's host leaf (complete)
    auto independent = [&] {
      {
        ScopedStage s(&times, "proposal_generation.inputs");
        index = std::make_unique<CorrIndex>(corr, L, pool);
      }
      if (lift) {
        {
          ScopedStage s(&times, "proposal_generation.lifting");
          lifts = lift_masks(corr, L, cfg.lift_min_cover, pool);
        }
        if (cfg.consensus_refine) {
          ScopedStage s(&times, "proposal_generation.refine_lifts");
          const bool keep_lifts = cfg.preserve_expanded_lifts_max_iou > 0.0;
          lifts = consensus_refine(*index, lifts, *geometry, view_weight, cfg.consensus, pool,
                                   keep_lifts, 0, &leaf_size,
                                   keep_lifts ? cfg.preserve_expanded_lifts_max_iou : 1.0);
        }
      }
      if (complete) {
        // A leaf no frame observed carries no mask evidence, so no region can claim it: it joins the regions of
        // the observed leaf it is attached to across safe mesh connections.
        ScopedStage s(&times, "proposal_generation.completion");
        host = attach_unobserved(pre.contacts, seen, *geometry);
      }
    };
    pool->parallel_for(0, 2, 1, [&](i64 a, i64 b) {
      for (i64 k = a; k < b; ++k) {
        if (k == 1) {
          independent();
          continue;
        }
        ScopedStage s(&times, "proposal_generation.sai3d");
        res.sai3d = sai3d_merge(leaf_size, std::move(pre.knn_adjacency), counts, cfg.sai3d, pool,
                                cfg.hierarchy ? geometry.get() : nullptr, &pre.sai3d_pairs);
      }
    });
    res.instance_owner = res.sai3d.leaf_instance;
    const LeafSets instances = std::move(res.sai3d.instances);
    // ------------------------------------------------------------------- correspondence evidence
    const i64 n = instances.size();
    LeafSets membership, every;
    LeafSets completed;  // ``every`` after geometric completion (when ``has_completed``)
    bool has_completed = false;
    Mat<f64> sums;
    Mat<f64> rank_scores;            // optional blended pooled/context scores for ranking (empty: raw class_scores)
    std::vector<f64> weights;
    std::vector<f64> quality;
    bool has_quality = false;
    std::vector<i64> leaf_class;
    std::vector<f64> leaf_fit;
    std::vector<i64> decision;       // object-context class of every region (empty: object context off)
    std::vector<i64> top1_decision;  // Top-1 class of every region (empty: ``decision``)
    std::unique_ptr<RegionOverlap> overlap;
    i64 num_first_tier = 0, num_labeling = 0;
    const FusionParams& fusion = cfg.fusion;
    // Labelling regions: instances and first tier, and with lift_labels the lifted regions too, their
    // fit scaled by lift_weight.
    auto label_leaves = [&](const std::vector<f64>* class_scale) {
      ScopedStage s(&times, "semantic_scoring.region_labels", "semantic_scoring");
      const i64 k = cfg.lift_labels ? every.size() : num_labeling;
      std::vector<f64> row_scale;
      if (k > num_labeling) {
        row_scale.assign(static_cast<size_t>(k), 1.0);
        for (i64 r = num_labeling; r < k; ++r) row_scale[static_cast<size_t>(r)] = cfg.lift_weight;
      }
      best_region_labels(every, sums, weights, leaf_class, leaf_fit,
                         decision.empty() ? nullptr : &decision, row_scale.empty() ? nullptr : &row_scale,
                         cfg.leaf_evidence ? index.get() : nullptr, pool,
                         class_scale, k);  // a rejected class has no local evidence either
    };
    {
      const ConsensusParams& cc = cfg.consensus;
      {
        ScopedStage s(&times, "proposal_generation.seeds");
        membership = cfg.hierarchy ? std::move(res.sai3d.hierarchy) : LeafSets(L);
        res.num_hierarchy = membership.size();
      }
      // Assembly prepends the final instances once. Without refinement the remaining
      // tiers are just the raw hierarchy and the optional lifted proposals.
      if (cfg.consensus_enabled && cfg.consensus_refine) {
        LeafSets candidates;
        {
          ScopedStage s(&times, "proposal_generation.seeds");
          candidates = concat(instances, membership);
        }
        ScopedStage s(&times, "proposal_generation.refine_seeds");
        membership = consensus_refine(*index, candidates, *geometry, view_weight, cc, pool,
                                      cfg.preserve_expanded_seeds, n);
      }
      num_first_tier = membership.size();
      num_labeling = n + num_first_tier;
      {
        ScopedStage s(&times, "proposal_generation.assembly");
        if (lift) {
          res.num_lifted = lifts.size();
          membership = concat(membership, lifts);
        }
        every = concat(instances, membership);
      }
      if (complete) {
        ScopedStage s(&times, "proposal_generation.completion");
        for (i32 l = 0; l < L; ++l) {
          if (host[l] < 0 || host[l] == l) continue;
          ++res.num_attached_leaves;
          res.instance_owner[l] = res.sai3d.leaf_instance[host[l]];  // owned by the instance completion extended
        }
        if (res.num_attached_leaves > 0) {
          completed = complete_regions(every, host, pool);
          has_completed = true;
        }
      }
      proposals.stop();
      // The regions as they are output: their extents, sizes and overlaps rank and suppress the proposals.
      const LeafSets& whole = has_completed ? completed : every;
      // Same-type pooling of the object-context decision scores (needs the object context).
      const f64 object_beta = cfg.object_context;
      const bool need_rank_scores = cfg.context_score && need_region_quality;
      const bool object_context =
          (need_leaf_labels || output_top1 || need_rank_scores) && object_beta != 0 && cfg.class_relatedness.rows > 0;
      const bool pooling = object_context && cfg.pool_strength > 0;
      const bool need_extents = cfg.size_strength != 0 || pooling;  // region extents (size prior and pooling)
      has_quality = need_region_quality && cfg.mask_quality;
      Mat<f64> extents;
      Mat<f64> centroids;  // of ``every`` (object context)
      LeafPoints points = std::move(pre.points);  // freed with this scope, not inside the concurrent stages below
      // The instances with evidence are the source objects of pooling and the object context.
      std::vector<i64> sources;
      // The (instance or region, class) score matrices of the room and object context: zero-filled with the
      // concurrent stages below (filling megabytes is serial memory work), filled after them.
      Mat<f64> context_scores, raw_scores, pooled;
      {
        // The class evidence chain (region evidence, source objects) and the inputs that do not
        // depend on it: the leaf points with the output regions' extents and the centroids, the regions' mask
        // quality and the output regions' overlaps. They run concurrently, as the chunks of one parallel_for (so this
        // thread never runs another stage's or scene's queued tasks while it waits); their stages overlap, so the
        // interval is timed as a whole, in semantic_scoring, and the stages inside it (nms.overlap_build too) are
        // recorded alone.
        ScopedStage inputs(&times, "semantic_scoring");
        pool->parallel_for(0, 5, 1, [&](i64 a, i64 b) {
          for (i64 k = a; k < b; ++k) {
            if (k == 0 && (need_extents || object_context)) {
              {
                // The leaf points are timed with the extents, or with the centroids when only these need them.
                ScopedStage st(&times,
                               need_extents ? "semantic_scoring.size_prior" : "semantic_scoring.object_context");
                if (points.finite.empty()) points = leaf_points(mesh.vertices.data(), N, partition, pool);
                if (need_extents) extents = region_extents(points, partition, whole, heights[0], pool);
              }
              if (object_context) {
                ScopedStage st(&times, "semantic_scoring.object_context");
                centroids = region_centroids(points.sums, every);
              }
            } else if (k == 1 && has_quality) {
              ScopedStage st(&times, "semantic_scoring.mask_quality");
              std::vector<f64> matched_weight;  // per region: total view weight of its matched views (shrinkage)
              quality = consensus_iou(*index, every, view_weight, leaf_size, cc.match_iou, pool,
                                      cfg.quality_shrink ? &matched_weight : nullptr);
              const auto crease = crease_fraction(every, pre.contacts, *geometry, pool);
              for (size_t i = 0; i < quality.size(); ++i) quality[i] *= 0.5 * (1.0 + crease[i]);
              if (cfg.quality_shrink) {
                // Empirical Bayes shrinkage: a consensus over few matched views is shrunk toward half the scene's
                // view-weighted mean quality with the weight of one view.
                f64 num = 0.0, den = 0.0;
                for (size_t i = 0; i < quality.size(); ++i) {
                  num += matched_weight[i] * quality[i];
                  den += matched_weight[i];
                }
                const f64 q0 = den > 0.0 ? 0.5 * (num / den) : 0.0;
                for (size_t i = 0; i < quality.size(); ++i)
                  quality[i] = (matched_weight[i] * quality[i] + q0) / (matched_weight[i] + 1.0);
              }
            } else if (k == 2) {
              {
                ScopedStage st(&times, "semantic_scoring.region_evidence");
                auto ev = region_evidence(*index, every, C, cfg.iou_power, cfg.iou_mass_power, view_weight, pool,
                                          cfg.power_mean, cfg.view_share_power, &leaf_size);
                sums = std::move(ev.first);
                weights = std::move(ev.second);
                if (cfg.diagnostics) res.diagnostics.evidence = sums;
              }
              for (i64 i = 0; i < n; ++i)
                if (weights[i] > 0) sources.push_back(i);
            } else if (k == 3 && (output_top1 || output_hypotheses) && cfg.class_nms) {
              ScopedStage st(&times, "nms.overlap_build");
              overlap = std::make_unique<RegionOverlap>(whole, leaf_size, pool, fusion.nms_sigma,
                                                        fusion.nms_contain_alpha);
            } else if (k == 4) {
              const i64 num_rows = every.size();  // of sums (region_evidence)
              if (cfg.room_context) context_scores = Mat<f64>(n, C, 0.0);
              if (object_context) raw_scores = Mat<f64>(num_rows, C, 0.0);
              if (pooling) pooled = Mat<f64>(num_rows, C, 0.0);
              if (object_context && need_rank_scores) rank_scores = Mat<f64>(num_rows, C, 0.0);
            }
          }
        });
      }
      if (cfg.size_strength != 0) {
        ScopedStage s(&times, "semantic_scoring.size_prior", "semantic_scoring");
        apply_size_factor(sums, extents, cfg.size_ranges, cfg.size_strength, cfg.size_dof, pool);
      }
      if (cfg.room_context || !cfg.class_prior.empty()) {
        ScopedStage s(&times, "semantic_scoring.context_prior", "semantic_scoring");
        std::vector<f64> scale(static_cast<size_t>(C), 1.0);
        if (cfg.room_context) {
          // The instances' class scores; every instance weighs its best score (>= 0).
          const Mat<f64>& scores = context_scores;
          class_scores_into(sums, weights, context_scores, pool);
          std::vector<f64> object_weight(static_cast<size_t>(n));
          parallel_for(pool, 0, n, std::max<i64>(16, 16384 / std::max<i32>(1, C)), [&](i64 a, i64 b) {
            for (i64 i = a; i < b; ++i) object_weight[i] = row_max_positive(scores, i);
          });
          const auto factor = context_factor(scores, object_weight, cfg.room_likelihood, cfg.context_beta, pool);
          for (i32 c = 0; c < C; ++c) scale[static_cast<size_t>(c)] = std::sqrt(factor[static_cast<size_t>(c)]);
        }
        if (!cfg.class_prior.empty()) {
          for (i32 c = 0; c < C; ++c) scale[static_cast<size_t>(c)] *= cfg.class_prior[static_cast<size_t>(c)];
        }
        auto scale_rows = [&](i64 a, i64 b) {
          for (i64 r = a; r < b; ++r) {
            f64* row = sums.row(r);
            for (i32 c = 0; c < C; ++c) row[c] *= scale[static_cast<size_t>(c)];
          }
        };
        if (sums.rows * C >= 32768) {
          const i64 grain = std::max<i64>(16, 16384 / std::max<i32>(1, C));
          parallel_for(pool, 0, sums.rows, grain, scale_rows);
        } else {
          scale_rows(0, sums.rows);
        }
      }
      if (object_context) {
        // Object context decides between the classes of a region: the source objects are
        // the instances with evidence, weighted by their best class score like the room context.
        {
          ScopedStage s(&times, "semantic_scoring.object_context", "semantic_scoring");
          class_scores_into(sums, weights, raw_scores, pool);
        }
        if (pooling) {
          ScopedStage s(&times, "semantic_scoring.pooling", "semantic_scoring");
          pool_similar_objects(raw_scores, every, sources, extents, cfg.pool_strength, cfg.pool_sigma, cfg.pool_kappa,
                               pool, pooled);
        }
        const Mat<f64>& scores = pooling ? pooled : raw_scores;
        ScopedStage s(&times, "semantic_scoring.object_context", "semantic_scoring");
        std::vector<f64> source_weight;
        source_weight.reserve(sources.size());
        for (const i64 i : sources) source_weight.push_back(row_max_positive(scores, i));
        decision = object_context_labels(scores, every, sources, source_weight, centroids, cfg.class_relatedness,
                                         object_beta, cfg.object_context_sigma, cfg.object_context_tau, pool,
                                         need_rank_scores ? &rank_scores : nullptr,
                                         need_rank_scores ? &raw_scores : nullptr,
                                         (output_top1 && need_rank_scores) ? &top1_decision : nullptr);
      }
      if (output_top1 && decision.empty()) {
        // Without the object context the Top-1 class is the best-scoring one (-1: none has a positive score).
        ScopedStage s(&times, "semantic_scoring.object_context", "semantic_scoring");
        const Mat<f64> scores = class_scores(sums, weights, pool);
        top1_decision.assign(static_cast<size_t>(scores.rows), -1);
        if (C > 0) {
          for (i64 r = 0; r < scores.rows; ++r) {
            const i64 c = argmax(scores.row(r), C);
            if (scores(r, c) > 0.0) top1_decision[r] = c;
          }
        }
      }
      // The ranking weight of the lifted proposals in the Top-1 and all-class scores (lift_weight when not given).
      const f64 lift_rank = cfg.lift_rank_weight >= 0 ? cfg.lift_rank_weight : cfg.lift_weight;
      if (need_region_quality && every.size() > num_labeling) {
        ScopedStage s(&times, "semantic_scoring.mask_quality", "semantic_scoring");
        // Lifted detections form a second tier: their proposals' scores are scaled by lift_rank (with
        // lift_labels their labelling fit below is scaled by lift_weight).
        if (!has_quality) {
          has_quality = true;
          quality.assign(static_cast<size_t>(every.size()), 1.0);
        }
        for (i64 i = num_labeling; i < every.size(); ++i) quality[static_cast<size_t>(i)] *= lift_rank;
      }
      if (need_region_quality && cfg.top1_size_power > 0) {
        ScopedStage s(&times, "semantic_scoring.size_ranking", "semantic_scoring");
        // Estimate surface area from the scene's mean area per vertex and fold the size factor
        // into proposal quality before suppression.
        const std::vector<f64> region_verts = region_totals(whole, leaf_size);
        if (!has_quality) {
          quality.assign(static_cast<size_t>(every.size()), 1.0);
          has_quality = true;
        }
        for (i64 i = 0; i < every.size(); ++i) {
          const f64 area_ratio =
              std::min(1.0, region_verts[static_cast<size_t>(i)] * area_per_vertex / cfg.top1_size_ref);
          quality[static_cast<size_t>(i)] *= power(area_ratio, cfg.top1_size_power);
        }
      }
      if (cfg.diagnostics) {
        SceneDiagnostics& dg = res.diagnostics;
        dg.filled = true;
        dg.sums = sums;
        dg.weights = weights;
        dg.decision = decision;
        dg.top1_decision = top1_decision;
        dg.quality = quality;
        dg.extents = extents;
        dg.observed_regions = every;
      }
    }
    // -------------------------------------------------------------------------------- fusion
    {
      const LeafSets& masks = has_completed ? completed : every;
      const std::vector<i64>& top1_choice = top1_decision.empty() ? decision : top1_decision;
      std::vector<i32> final_leaf_labels;
      const bool check_agreement = cfg.semantic_agreement && output_top1;
      const bool support_hypotheses = cfg.semantic_agreement && output_hypotheses;
      const bool need_instance_labels = check_agreement || support_hypotheses;
      auto fuse = [&](bool output, std::vector<i32>* leaf_labels) {
        fuse_semantics(partition, cfg.class_ids, fusion, leaf_class, leaf_fit, res.semantic, pool, output, &times,
                       &pre.contacts, pre.boundary_weights.empty() ? nullptr : &pre.boundary_weights, leaf_labels);
      };
      // Semantic agreement of the Top-1 labels with the leaf labels (final_leaf_labels).
      auto apply_agreement = [&](InstanceLabels& prediction) {
        if (!check_agreement) return;
        ScopedStage s(&times, "semantic_scoring.ranking", "semantic_scoring");
        const f64 agree_floor = fusion.sem_agree_floor;
        // Agreement uses the class chosen by NMS, including runner-up labels.
        // A bounded factor preserves hypotheses for objects missed by the semantic pass.
        parallel_for(pool, 0, masks.size(), 64, [&](i64 begin, i64 end) {
          for (i64 r = begin; r < end; ++r) {
            if (prediction.labels[r] < 0) continue;
            f64 agree = 0.0, total = 0.0;
            for (i32 l : masks[r]) {
              total += leaf_size[l];
              if (final_leaf_labels[l] == prediction.labels[r]) agree += leaf_size[l];
            }
            if (total > 0) prediction.scores[r] *= agree_floor + (1.0 - agree_floor) * (agree / total);
          }
        });
      };
      // The Top-1 labels read the final region scores, quality, Top-1 classes and overlaps, not the leaf labels (only
      // their semantic agreement does, applied once both are made): unless the extent validation reranks them, their
      // NMS starts here, concurrently with the class presence, the leaf labels and the all-class hypotheses below.
      const bool early_top1 = output_top1 && !cfg.extent_validation;
      InstanceLabels top1_labels;
      auto top1_output = [&] {
        top1_labels = score_instances(sums, weights, has_quality ? &quality : nullptr, cfg.class_ids, fusion,
                                      overlap.get(), pool, &top1_choice, true, false, &times, nullptr,
                                      rank_scores.rows > 0 ? &rank_scores : nullptr, nullptr);
      };
      auto labels_and_rest = [&] {
        std::vector<f64> presence;
        auto check_presence = [&] {
          if (!verify_presence) return;
          // Class presence verification: a class is taken to be in the scene when one of its regions
          // scores (pre-NMS hypothesis score) at least class_presence (of the class; 0: always) times the scene's best.
          ScopedStage s(&times, "semantic_scoring.region_labels", "semantic_scoring");
          presence = verify_class_presence(sums, weights, has_quality ? &quality : nullptr, cfg.class_ids, fusion,
                                           cfg.class_presence, rank_scores.rows > 0 ? &rank_scores : nullptr, pool);
        };
        if (need_instance_labels && verify_presence) {
          // The leaf labels semantic agreement compares with do not use the class presence: both are made concurrently,
          // as the two chunks of one parallel_for, each keeping its own error (the presence one reported first).
          std::exception_ptr errors[2];
          pool->parallel_for(0, 2, 1, [&](i64 a, i64 b) {
            for (i64 k = a; k < b; ++k) {
              try {
                k == 0 ? check_presence() : label_leaves(nullptr);
              } catch (...) {
                errors[k] = std::current_exception();
              }
            }
          });
          if (errors[0]) std::rethrow_exception(errors[0]);
          if (errors[1]) std::rethrow_exception(errors[1]);
        } else {
          check_presence();
          if (need_instance_labels) label_leaves(nullptr);
        }
        std::vector<i32> sem_leaf_labels;
        const bool need_sem_leaf_labels =
            output_semantic && cfg.complete_unobserved_semantic && complete && !host.empty();
        // semantic_agreement compares with the leaf labels without class presence: a single pass serves both it and
        // the semantic output when no class is rejected.
        const bool shared_pass = output_semantic && need_instance_labels && presence.empty();
        if (need_instance_labels) {
          fuse(shared_pass, &final_leaf_labels);
          if (shared_pass && need_sem_leaf_labels) sem_leaf_labels = final_leaf_labels;
        }
        // The semantic labels (and the diagnostics of their leaf labels) and the instance labels: independent once the
        // leaf labels semantic agreement compares with are made.
        auto semantic_output = [&] {
          if (output_semantic && !shared_pass) {
            label_leaves(presence.empty() ? nullptr : &presence);
            fuse(true, need_sem_leaf_labels ? &sem_leaf_labels : nullptr);
          }
          if (output_semantic &&
              ((cfg.layout_unobserved_fallback && cfg.layout_enabled && !leaf_role.empty()) || need_sem_leaf_labels)) {
            // Fill still-abstaining unobserved leaves: geometric layout roles first (floor/ceiling/wall),
            // then safe-geometry host attachment (attach_unobserved) for remaining unobserved object leaves.
            std::vector<i32> fb_label(static_cast<size_t>(L), -1);
            std::vector<f32> fb_score(static_cast<size_t>(L), 0.0f);
            bool any_fb = false;
            if (cfg.layout_unobserved_fallback && cfg.layout_enabled && !leaf_role.empty()) {
              const f32 lconf = static_cast<f32>(cfg.layout_confidence);
              for (i32 l = 0; l < L; ++l) {
                if (seen[static_cast<size_t>(l)] || leaf_role[static_cast<size_t>(l)] < 0) continue;
                const i64 lc = cfg.layout_class[static_cast<int>(leaf_role[static_cast<size_t>(l)])];
                if (lc >= 0 && lc < C) {
                  fb_label[static_cast<size_t>(l)] = static_cast<i32>(cfg.class_ids[static_cast<size_t>(lc)]);
                  fb_score[static_cast<size_t>(l)] = lconf;
                  any_fb = true;
                }
              }
            }
            if (need_sem_leaf_labels) {
              for (i32 l = 0; l < L; ++l) {
                if (seen[static_cast<size_t>(l)] || sem_leaf_labels[static_cast<size_t>(l)] >= 0 ||
                    fb_label[static_cast<size_t>(l)] >= 0)
                  continue;
                const i32 h = host[static_cast<size_t>(l)];
                if (h >= 0 && sem_leaf_labels[static_cast<size_t>(h)] >= 0) {
                  fb_label[static_cast<size_t>(l)] = sem_leaf_labels[static_cast<size_t>(h)];
                  fb_score[static_cast<size_t>(l)] = static_cast<f32>(leaf_fit[static_cast<size_t>(h)]);
                  any_fb = true;
                }
              }
            }
            if (any_fb) {
              const auto& p2l = partition.point_to_leaf;
              parallel_for(pool, 0, N, i64{1} << 16, [&](i64 a, i64 b) {
                for (i64 v = a; v < b; ++v) {
                  if (res.semantic.source_level[v] != i8{3}) continue;  // SourceLevel::ABSTAIN
                  const i32 l = p2l[v];
                  const i32 fb = fb_label[static_cast<size_t>(l)];
                  if (fb >= 0) {
                    res.semantic.labels[v] = fb;
                    res.semantic.scores[v] = fb_score[static_cast<size_t>(l)];
                    res.semantic.source_level[v] = i8{2};  // SourceLevel::PARENT
                  }
                }
              });
            }
          }
          if (cfg.diagnostics) {
            res.diagnostics.leaf_class = leaf_class;
            res.diagnostics.leaf_fit = leaf_fit;
          }
        };
        // The all-class hypotheses, and the Top-1 labels unless made early.
        auto instance_output = [&] {
          const bool top1_here = output_top1 && !early_top1;
          if (!top1_here && !output_hypotheses) return;
          Mat<f32> support;
          if (support_hypotheses) {
            ScopedStage s(&times, "semantic_scoring.ranking", "semantic_scoring");
            support = semantic_mask_support(masks, final_leaf_labels, leaf_size,
                                            class_positions(cfg.class_ids), C, fusion.sem_agree_floor, pool);
          }
          InstanceLabels inst = score_instances(sums, weights, has_quality ? &quality : nullptr, cfg.class_ids,
                                                fusion, overlap.get(), pool, top1_here ? &top1_choice : nullptr,
                                                top1_here, output_hypotheses, &times,
                                                support_hypotheses ? &support : nullptr,
                                                rank_scores.rows > 0 ? &rank_scores : nullptr,
                                                cfg.extent_validation ? &res.extent_validation : nullptr);
          res.hypotheses = std::move(inst.hypotheses);
          res.num_class_hypotheses = inst.num_candidates;
          if (!top1_here) return;
          apply_agreement(inst);
          if (cfg.extent_validation) {
            auto& experiment = res.extent_validation;
            experiment.dedup_indices = cross_tier_representatives(masks, n, num_first_tier, experiment.pre_nms_scores);
            const InstanceLabels* ranked = &inst;
            InstanceLabels reranked;
            if (static_cast<i64>(experiment.dedup_indices.size()) < masks.size()) {
              // Excluded rows have no primary class and never enter joint NMS. Keep original row
              // indices so overlap, score tables, original tie order and semantic labels stay fixed.
              std::vector<i64> choices(static_cast<size_t>(masks.size()), -1);
              for (i64 row : experiment.dedup_indices) choices[row] = top1_choice[row];
              reranked = score_instances(sums, weights, has_quality ? &quality : nullptr, cfg.class_ids,
                                         fusion, overlap.get(), pool, &choices, true, false, nullptr, nullptr,
                                         &experiment.ranking_class_scores);
              apply_agreement(reranked);
              ranked = &reranked;
            }
            for (i64 row : experiment.dedup_indices) {
              experiment.dedup_labels.push_back(ranked->labels[row]);
              experiment.dedup_scores.push_back(ranked->scores[row]);
            }
          }
          res.labels = std::move(inst.labels);
          res.scores = std::move(inst.scores);
        };
        const bool instances_out = output_top1 || output_hypotheses;
        if (output_semantic && instances_out) {
          // They write disjoint results (the semantic labels, leaf_class and leaf_fit vs the instance labels): they
          // run concurrently, as the two chunks of one parallel_for (their stages overlap).
          // Each keeps its own error, and the semantic one is reported first, as when they run one after the other.
          std::exception_ptr errors[2];
          pool->parallel_for(0, 2, 1, [&](i64 a, i64 b) {
            for (i64 k = a; k < b; ++k) {
              try {
                k == 0 ? instance_output() : semantic_output();
              } catch (...) {
                errors[k] = std::current_exception();
              }
            }
          });
          if (errors[1]) std::rethrow_exception(errors[1]);
          if (errors[0]) std::rethrow_exception(errors[0]);
        } else {
          semantic_output();
          if (instances_out) instance_output();
        }
      };  // labels_and_rest
      if (early_top1) {
        // The two chunks of one parallel_for (their stages overlap), each keeping its own error: the other outputs' one
        // is reported first.
        std::exception_ptr errors[2];
        pool->parallel_for(0, 2, 1, [&](i64 a, i64 b) {
          for (i64 k = a; k < b; ++k) {
            try {
              k == 0 ? top1_output() : labels_and_rest();
            } catch (...) {
              errors[k] = std::current_exception();
            }
          }
        });
        if (errors[1]) std::rethrow_exception(errors[1]);
        if (errors[0]) std::rethrow_exception(errors[0]);
        apply_agreement(top1_labels);
        res.labels = std::move(top1_labels.labels);
        res.scores = std::move(top1_labels.scores);
      } else {
        labels_and_rest();
      }
    }
    // -------------------------------------------------------------------------------- results
    ScopedStage output(&times, "output_assembly");
    res.num_vertices = N;
    res.num_faces = mesh.num_faces();
    res.num_edges = mesh.num_edges();
    res.partition_report = report;
    res.num_instances = n;
    res.num_first_tier = num_first_tier;
    res.regions = has_completed ? std::move(completed) : std::move(every);
    std::vector<u8> observed(static_cast<size_t>(N));
    parallel_for(pool, 0, N, i64{1} << 16, [&](i64 a, i64 b) {
      for (i64 v = a; v < b; ++v) observed[v] = (observed_bits[v >> 6] >> (v & 63)) & 1;
    });
    i64 observed_count = 0;
    for (u64 w : observed_bits) {
#if defined(__GNUC__) || defined(__clang__)
      observed_count += __builtin_popcountll(w);
#else
      while (w) {
        w &= w - 1;
        ++observed_count;
      }
#endif
    }
    res.semantic_observed_vertex_fraction = fraction(observed_count, N);
    res.observed_vertex_fraction = res.semantic_observed_vertex_fraction;
    res.semantic_views = num_views;
    std::vector<i64>().swap(partition.leaf_start);
    std::vector<i32>().swap(partition.leaf_vertices);
    res.partition = std::move(partition);  // moved, not copied: the scene is finished
    res.observed = std::move(observed);
    return res;
  }
};

Scene::Scene(SceneConfig config, std::string mesh_path, SceneFrames frames, ThreadPool* pool)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(mesh_path), std::move(frames),
                                   pool ? pool : &ThreadPool::global())) {}
Scene::~Scene() = default;
i64 Scene::num_frames() const { return impl_->F; }
void Scene::add_prediction(i64 frame_index, FramePrediction prediction) {
  impl_->add_prediction(frame_index, std::move(prediction));
}
SceneResult Scene::finish() { return impl_->finish(); }
std::map<std::string, double> Scene::stage_times() const { return impl_->times.snapshot(); }

}  // namespace ov3d
