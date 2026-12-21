// Mesh geometry: ScanNet Segmentator superpoints, partition statistics, KNN.
//
// The ThreadPool arguments are optional; without one the work runs on the calling thread. Results never
// depend on the pool or its size.
#pragma once

#include <memory>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

// The ScanNet Segmentator (Felzenszwalb graph segmentation on the face sides with float32 normals and
// weights, threshold ``kthresh``, then joining components smaller than ``min_verts``; see
// src/io_geometry/segmentator.cpp) of a mesh from read_ply_mesh (validated), and what its pass over the vertices'
// corners gives on the way: the mesh's vertex normals and edges.
// Edges are processed by ascending weight, NaN weights (zero-area faces) last, ties by edge index. Segments are
// numbered by their first vertex: point_to_leaf[v] in [0, num_leaves). Every leaf is a connected set of vertices
// (through face sides).
class MeshSegmenter {
 public:
  // Prepares the normals and the edges on the whole ``pool`` (the calling thread takes part). Its workers stay with
  // the segmenter until run() is called or the segmenter is destroyed; those run() has no use for (it keeps 11 at
  // most) then go back to the pool. The mesh is not read after the constructor.
  MeshSegmenter(const Mesh& mesh, f32 kthresh, i32 min_verts, ThreadPool* pool = nullptr);
  ~MeshSegmenter();
  MeshSegmenter(const MeshSegmenter&) = delete;
  MeshSegmenter& operator=(const MeshSegmenter&) = delete;

  // Mesh::normals: per vertex the normalised sum of the incident unit face normals (float64, zero where the sum's
  // norm is <= 1e-12) as float32. Once.
  UninitVector<f32> normals();
  // Mesh::edges: the unique vertex pairs a < b sharing a face, sorted. Once; may run while run() does (on the pool).
  UninitVector<i32> edges();
  // The vertices in the spatial order the segmenter works in. Not changed by the other calls.
  const UninitVector<i32>& order() const;
  // The segmentation. Once.
  Partition run();
  // The workers go back to the pool, whether or not run() is called later (it then works alone). Called by the thread
  // that calls run(); done at the end of run(). Until then no thread that run() depends on may wait for a pool task
  // which has not started: the segmenter may hold all the workers.
  void dismiss();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Leaf statistics of an indexed partition (graph.hpp index_leaves) and its leaf adjacency along the mesh edges
// (graph.hpp leaf_contacts). A partition of MeshSegmenter covers every vertex with connected, non-empty leaves.
// Isolated vertices are those without a mesh edge: the singleton leaves without a neighbour.
struct PartitionReport {
  i64 num_vertices = 0, num_leaves = 0;
  i64 leaf_size_min = 0;
  f64 leaf_size_median = 0;
  i64 leaf_size_max = 0;
  i64 singleton_leaves = 0;
  i64 isolated_vertices = 0;
};
PartitionReport partition_report(const Partition& p, const CsrPattern& adjacency);

// The k-nearest-neighbour graph of the vertices, as far as its leaf adjacency needs it (src/io_geometry/knn.cpp).
class VertexKnn {
 public:
  // The part that does not need the leaves. ``order``: the vertices in an order that keeps near ones near each other
  // (MeshSegmenter::order; any order gives the same results). The coordinates must be finite (read_ply_mesh checks
  // them). Neither is read afterwards. k < 2 or k > num_vertices -> ValueError.
  VertexKnn(const f32* vertices, i64 num_vertices, const i32* order, i32 k, ThreadPool* pool = nullptr);
  ~VertexKnn();
  VertexKnn(const VertexKnn&) = delete;
  VertexKnn& operator=(const VertexKnn&) = delete;

  // The neighbours of a vertex are the k - 1 others with the smallest (squared distance, index), squared distances
  // being (dx*dx + dy*dy) + dz*dz in float64 from the float32 coordinates. Two leaves a != b of the partition are
  // adjacent when a vertex of one has a neighbour in the other: symmetric, no diagonal, rows sorted and unique.
  // The leaves must lie in [0, num_leaves).
  CsrPattern leaf_adjacency(const i32* point_to_leaf, i32 num_leaves, ThreadPool* pool = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<const Impl> impl_;
};

}  // namespace ov3d
