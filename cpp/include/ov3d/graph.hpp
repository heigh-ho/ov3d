// Leaf-level helpers shared by the stages: the leaf-major index of a partition and leaf adjacency graphs.
#pragma once

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

// Fills the leaf-major index of ``partition`` (Partition::leaf_start, leaf_vertices): a stable counting sort of
// the vertices by leaf, in parallel on ``pool`` (which only changes the speed). Per-leaf loops over it visit a
// leaf's vertices in ascending order, so their sums equal those of one pass over all vertices.
// ValueError for num_leaves < 0 or a leaf outside [0, num_leaves).
void index_leaves(Partition& partition, ThreadPool* pool = nullptr);
// ``partition`` if it is indexed, else an indexed copy made in ``storage``.
const Partition& indexed(const Partition& partition, Partition& storage, ThreadPool* pool = nullptr);

// The symmetric pattern with the entries (a, b) and (b, a) of every pair a < b in ``pairs`` (a << 32 | b; in lists that
// may repeat pairs), rows sorted and unique. The leaves must lie in [0, num_leaves) (ValueError otherwise).
CsrPattern leaf_pattern(i32 num_leaves, std::vector<std::vector<u64>> pairs, ThreadPool* pool = nullptr);

// Leaf contact graph of a mesh: contacts(a, b) = the number of ``edges`` (``num_edges`` interleaved pairs [a0, b0,
// a1, b1, ...], the Mesh::edges layout) joining the leaves a != b; symmetric, no diagonal, rows sorted and unique
// (its pattern is the leaf adjacency along the edges). Every endpoint must lie in [0, num_vertices) and its leaf in
// [0, num_leaves) (ValueError otherwise, for the first invalid edge). When ``boundary_weights`` is non-null, it
// receives the parallel per-entry sum of clamp(n_a . n_b, 0, 1)^4 over those edges using ``normals`` ([3 * N]).
// ``pool`` only changes the speed.
Csr<i64> leaf_contacts(const i32* point_to_leaf, i64 num_vertices, i32 num_leaves, const i32* edges, i64 num_edges,
                       ThreadPool* pool = nullptr, const f32* normals = nullptr,
                       std::vector<f64>* boundary_weights = nullptr);

}  // namespace ov3d
