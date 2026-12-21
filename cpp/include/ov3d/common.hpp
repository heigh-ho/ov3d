// Core types shared by every module of the ov3d C++ pipeline.
//
// Conventions
// -----------
// * Dense arrays are row-major ``std::vector`` buffers; ``Mat<T>`` adds a 2-D shape.
// * Vertex, leaf, region and class indices are ``i32`` (meshes have < 2^31 vertices); counts and
//   offsets into flattened buffers are ``i64``.
// * Results are deterministic and do not depend on the number of threads: parallel loops write per-item
//   outputs, floating-point reductions run in a fixed order (never in completion order), and ties are
//   broken by index. The build disables FMA contraction (-ffp-contract=off), so vectorised and scalar
//   code paths of the same expression round identically.
// * Errors are reported with the exception types below; the Python bindings translate them to the
//   matching Python exception (ValueError, RuntimeError, OSError, FileNotFoundError).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ov3d {

using i8 = std::int8_t;
using u8 = std::uint8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;
using f32 = float;
using f64 = double;

// ----------------------------------------------------------------------------------------------
// Exceptions (translated to Python exceptions by the bindings)
// ----------------------------------------------------------------------------------------------
struct ValueError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
struct RuntimeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct IOError : std::runtime_error {  // -> OSError
  using std::runtime_error::runtime_error;
};
struct FileNotFound : std::runtime_error {  // -> FileNotFoundError
  using std::runtime_error::runtime_error;
};

#define OV3D_CHECK(cond, msg)                         \
  do {                                                \
    if (!(cond)) throw ::ov3d::ValueError(msg);       \
  } while (0)

// ----------------------------------------------------------------------------------------------
// Non-owning view of a contiguous array.
// ----------------------------------------------------------------------------------------------
template <class T>
struct Span {
  T* ptr = nullptr;
  i64 n = 0;
  Span() = default;
  Span(T* p, i64 count) : ptr(p), n(count) {}
  template <class V, class = decltype(std::declval<V&>().data())>
  Span(V& v) : ptr(v.data()), n(static_cast<i64>(v.size())) {}  // NOLINT(google-explicit-constructor)
  T& operator[](i64 i) const { return ptr[i]; }
  T* begin() const { return ptr; }
  T* end() const { return ptr + n; }
  T* data() const { return ptr; }
  i64 size() const { return n; }
  bool empty() const { return n == 0; }
};

// ----------------------------------------------------------------------------------------------
// std::vector whose sized construction and resize() default-initialise new elements (trivial ones stay
// uninitialised) instead of zeroing them: for large buffers that their producers write completely, so their
// pages are first touched there (in parallel) instead of by a zero fill on the allocating thread.
// ----------------------------------------------------------------------------------------------
template <class T>
struct DefaultInitAllocator : std::allocator<T> {
  template <class U>
  struct rebind {
    using other = DefaultInitAllocator<U>;
  };
  DefaultInitAllocator() = default;
  template <class U>
  DefaultInitAllocator(const DefaultInitAllocator<U>&) noexcept {}  // NOLINT(google-explicit-constructor)
  template <class U, class... Args>
  void construct(U* p, Args&&... args) {
    if constexpr (sizeof...(Args) == 0) {
      ::new (static_cast<void*>(p)) U;
    } else {
      ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
  }
};
template <class T>
using UninitVector = std::vector<T, DefaultInitAllocator<T>>;

// ----------------------------------------------------------------------------------------------
// Row-major dense matrix.
// ----------------------------------------------------------------------------------------------
template <class T>
struct Mat {
  i64 rows = 0, cols = 0;
  std::vector<T> data;

  Mat() = default;
  Mat(i64 r, i64 c, T fill = T()) : rows(r), cols(c), data(static_cast<size_t>(r * c), fill) {}
  T& operator()(i64 r, i64 c) { return data[static_cast<size_t>(r * cols + c)]; }
  const T& operator()(i64 r, i64 c) const { return data[static_cast<size_t>(r * cols + c)]; }
  T* row(i64 r) { return data.data() + r * cols; }
  const T* row(i64 r) const { return data.data() + r * cols; }
  i64 size() const { return rows * cols; }
};

// ----------------------------------------------------------------------------------------------
// Region sets over leaves: region r owns leaves[indptr[r] .. indptr[r+1]), sorted ascending and unique.
// ----------------------------------------------------------------------------------------------
struct LeafSets {
  i32 num_leaves = 0;
  std::vector<i64> indptr{0};
  std::vector<i32> leaves;

  LeafSets() = default;
  explicit LeafSets(i32 nl) : num_leaves(nl) {}
  i64 size() const { return static_cast<i64>(indptr.size()) - 1; }
  i64 count(i64 r) const { return indptr[r + 1] - indptr[r]; }
  Span<const i32> operator[](i64 r) const { return {leaves.data() + indptr[r], indptr[r + 1] - indptr[r]}; }
  // Append a region; ``first[0..n)`` must be sorted ascending and unique.
  void push_back(const i32* first, i64 n) {
    leaves.insert(leaves.end(), first, first + n);
    indptr.push_back(static_cast<i64>(leaves.size()));
  }
  void push_back(const std::vector<i32>& v) { push_back(v.data(), static_cast<i64>(v.size())); }
  void append(const LeafSets& other) {
    for (i64 r = 0; r < other.size(); ++r) push_back(other[r].data(), other.count(r));
  }
  // ValueError("<what>: invalid indptr") unless indptr starts at 0, never decreases and ends at
  // leaves.size(), i.e. every range operator[] returns lies inside ``leaves`` (leaf values are checked by
  // the consumers). For inputs that may come from Python unvalidated.
  void check_indptr(const char* what) const {
    bool ok = !indptr.empty() && indptr.front() == 0 && indptr.back() == static_cast<i64>(leaves.size());
    for (size_t r = 1; ok && r < indptr.size(); ++r) ok = indptr[r] >= indptr[r - 1];
    if (!ok) throw ValueError(std::string(what) + ": invalid indptr");
  }
};

// ----------------------------------------------------------------------------------------------
// Compressed sparse row matrix. ``indices`` are sorted ascending and unique within each row unless
// a function documents otherwise. ``data`` may be empty for pure sparsity patterns (boolean).
// ----------------------------------------------------------------------------------------------
template <class T>
struct Csr {
  i64 rows = 0, cols = 0;
  std::vector<i64> indptr{0};
  std::vector<i32> indices;
  std::vector<T> data;
  i64 nnz() const { return static_cast<i64>(indices.size()); }
};
using CsrPattern = Csr<u8>;  // boolean matrix: data unused (empty)

// ----------------------------------------------------------------------------------------------
// Triangle mesh (read_ply_mesh in io.hpp; vertices in file order).
// ----------------------------------------------------------------------------------------------
struct Mesh {
  i64 num_vertices = 0;
  UninitVector<f32> vertices;  // [N*3] x, y, z
  UninitVector<i32> faces;     // [F*3] triangles (polygons fan-triangulated in source order)
  UninitVector<f32> normals;   // [N*3] unit vertex normals (MeshSegmenter in geometry.hpp)
  UninitVector<i32> edges;     // [E*2] unique vertex pairs sharing a face (a < b, sorted by (a, b); likewise)
  i64 num_faces() const { return static_cast<i64>(faces.size() / 3); }
  i64 num_edges() const { return static_cast<i64>(edges.size() / 2); }
};

// Partition of the vertices into leaves (superpoints).
struct Partition {
  std::vector<i32> point_to_leaf;  // [N] in [0, num_leaves)
  i32 num_leaves = 0;
  // Leaf-major index (optional; graph.hpp index_leaves): leaf l owns the vertices
  // leaf_vertices[leaf_start[l] .. leaf_start[l + 1]), ascending.
  std::vector<i64> leaf_start;     // [num_leaves + 1]
  std::vector<i32> leaf_vertices;  // [N]
  bool indexed() const {
    return leaf_start.size() == static_cast<size_t>(num_leaves) + 1 && leaf_vertices.size() == point_to_leaf.size();
  }
};

// Pinhole camera intrinsics. K is row-major 3x3.
struct Camera {
  f64 K[9] = {0};
  i32 width = 0, height = 0;
};

// ----------------------------------------------------------------------------------------------
// One frame's YOLOE output as handed over by Python.
// Masks are packed like ``np.packbits(masks.reshape(n, h*w), axis=1)``: row m holds
// ``row_bytes = ceil(h*w/8)`` bytes; pixel p = v*w + u is bit (7 - p%8) of byte p/8.
// ----------------------------------------------------------------------------------------------
struct FramePrediction {
  i64 frame_id = 0;
  i32 height = 0, width = 0;
  i32 num_masks = 0;
  std::vector<u8> masks_packed;    // [num_masks * row_bytes()], unless the masks are borrowed (masks_view)
  // Borrowed masks (the bindings: the caller's numpy array, read in place): masks_view_bytes bytes at masks_view,
  // kept alive (and unchanged) by masks_owner until the prediction is dropped.
  const u8* masks_view = nullptr;
  i64 masks_view_bytes = 0;
  std::shared_ptr<const void> masks_owner;
  std::vector<f32> scores;         // [num_masks] detection confidence in [0, 1]
  Mat<f32> class_scores;           // [num_masks x C] class posteriors in [0, 1]
  i64 row_bytes() const { return (static_cast<i64>(height) * width + 7) / 8; }
  const u8* masks() const { return masks_view != nullptr ? masks_view : masks_packed.data(); }
  i64 masks_bytes() const {
    return masks_view != nullptr ? masks_view_bytes : static_cast<i64>(masks_packed.size());
  }
};

// ----------------------------------------------------------------------------------------------
// Compact per-view evidence produced as each frame's prediction arrives (frame.hpp). Everything the
// later stages need from the full-resolution masks and the frame's projection is distilled here, so
// both can be dropped immediately.
// ----------------------------------------------------------------------------------------------

// SAI3D input of one view. A vertex counts when it passes the SAI3D depth test and a mask owns its
// pixel; the columns are the distinct owning masks of counted vertices, in ascending mask order.
//   counts[leaf, col] = number of counted vertices of ``leaf`` owned by the mask of column col
// Stored as CSR over leaves (cols ascending, counts > 0). ``num_cols == 0`` marks a view without any
// counted vertex (SAI3D only counts it in num_views).
struct Sai3dViewCounts {
  i32 num_cols = 0;
  std::vector<i64> indptr;      // [L+1] (empty when num_cols == 0)
  std::vector<i32> cols;        // [nnz]
  std::vector<f64> counts;      // [nnz] integer counts
};

// Correspondences of one view's masks (layout pseudo-masks included) with the leaves. A vertex is kept
// when it is visible and its rounded pixel (rint(u), rint(v)) lies inside the image.
//   inter[m, leaf] = number of kept vertices of ``leaf`` whose pixel lies inside mask m
//   mask_size[m]   = sum over leaves of inter[m, leaf]
//   leaf_size[l]   = number of kept vertices of leaf l
//   posterior      = the masks' class scores
struct ViewCorr {
  i32 num_masks = 0;
  std::vector<f64> mask_size;       // [M]
  std::vector<i64> inter_indptr;    // [M+1] CSR over masks
  std::vector<i32> inter_leaf;      // [nnz] leaves ascending within a mask
  std::vector<f64> inter_count;     // [nnz] exact integer counts
  std::vector<f64> leaf_size;       // [L] dense
  Mat<f32> posterior;               // [M x C]
};

// Vertex chunk size of the projection's frustum culling (views.hpp VertexChunks, project_frame).
constexpr i64 kVisChunk = 256;

// Per-view statistics reported in scene_info.json.
struct ViewStats {
  i64 visible_vertices = 0;     // visible vertices
  i64 num_masks = 0;            // masks, layout pseudo-masks included
  f64 mask_pixel_coverage = 0;  // fraction of the image's pixels covered by a mask (pseudo-masks included)
};

}  // namespace ov3d
