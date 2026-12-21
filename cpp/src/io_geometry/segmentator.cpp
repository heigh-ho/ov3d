// Felzenszwalb & Huttenlocher's graph-based segmentation (https://cs.brown.edu/~pff/segment/)
// on the face sides of a triangle mesh. ScanNet Segmentator attribution: Copyright 2017 Dai et al.,
// MIT license, see LICENSE.ScanNet.
//
// All arithmetic is float32:
//   * face normal = cross(p2 - p1, p3 - p1) / |cross| (NaN for a zero-area face, 0 / 0);
//   * vertex normal = running mean of the incident face normals in face order,
//     n = lerp(n, fn, 1 / (count + 1)); a NaN face normal makes its vertices' normals NaN;
//   * three directed edges per face, (i1, i2), (i1, i3), (i3, i2), with weight w = 1 - dot(n1, n2), squared
//     when dot(n2, (p2 - p1) / |p2 - p1|) > 0;
//   * edges in ascending weight order, NaN last, ties by edge index 3f + j (a strict total order);
//   * merge pass: join the components a != b of an edge if w <= threshold[a] and w <= threshold[b], then
//     threshold = w + c / size (NaN weights never merge; the build must not use -ffast-math);
//   * join pass, in the same order: join components with fewer than min_verts vertices.
//
// Both passes only ever act on a small part of the 3F edges, and the rest is skipped without changing the result:
//   * Of the directed copies of one vertex pair (one per face holding both vertices), only the first in the
//     order can act. In the merge pass, an edge that is refused leaves a component whose threshold is below its
//     weight, and every later edge is at least as heavy, so that component never merges again (it is dead) and the
//     later copy is refused too; an edge that joins (or finds its vertices joined) leaves nothing to do. In the join
//     pass, component sizes only grow, so an edge that did not join cannot join later. One edge per pair is kept.
//   * The join pass can only act on an edge the merge pass refused between two components of which one is still
//     small: every other edge has both vertices in one component already, or lies between two components that are
//     (and stay) large enough. The merge pass keeps those refused edges.
//
// The passes are sequential by definition, and are nevertheless run in parallel with exactly the sequential result:
//   * The vertices are laid out in space (spatial_order) and split into zones, consecutive places each. Edges within
//     one zone and edges to other zones touch the components of the zone in order; every zone goes through its edges,
//     in order, on its own (merge_zone).
//   * An edge to another zone cannot be decided there. Unless it is certain to be refused (its own component's
//     threshold is below its weight, or the other's is below every weight to come: dead), it is deferred, and the
//     component becomes open: what the sequential pass would make of it from here on is unknown, so every later edge
//     that touches it and might join it is deferred as well. A component that is not open has seen exactly the
//     sequential pass's decisions, and an open one is as the sequential pass had it when it was opened.
//   * The deferred edges of all the zones, in order, then go through the sequential pass on the graph whose nodes are
//     the open components (contract, merge_top, settle): all the decisions left.
//   * An open component defers what lies inside its zone too, so the order is cut into epochs by weight, with this
//     exchange at the end of each. Only the components over several zones that can still merge stay open from one
//     epoch to the next.
//   * Of the deferred edges between the same two open components only the first matters, as for the copies above.
//   * The join pass works likewise, in one epoch (join_zone, join_top).
// Nothing in the result depends on the zones, the epochs or the pool: they only decide who takes which decision.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "crew.hpp"
#include "ov3d/geometry.hpp"

namespace ov3d {
namespace geometry_detail {
namespace {

using u16 = std::uint16_t;

// ---------------------------------------------------------------------------------- spatial order

// The vertices by the cell of a grid they lie in, cells in an order that keeps near cells near (place x holds vertex
// vertex[x]; place[v] is the place of vertex v), vertices of one cell in ascending order.
struct SpatialOrder {
  UninitVector<i32> vertex, place;  // [N]
};

constexpr int kCellBits = 15;
constexpr i64 kCells = i64{1} << kCellBits;

SpatialOrder spatial_order(const f32* xyz, i64 n, Crew& crew) {
  const i64 nc = std::max<i64>(1, std::min<i64>(2 * crew.members(), n >> 15));
  const auto chunk = [n, nc](i64 c) { return n * c / nc; };
  std::vector<std::array<f32, 6>> boxes(static_cast<size_t>(nc));
  crew.run(nc, [&](i64 c) {
    const i64 begin = chunk(c), end = chunk(c + 1);
    f32 lo[3], hi[3];
    for (int k = 0; k < 3; ++k) lo[k] = hi[k] = xyz[3 * begin + k];
    for (i64 v = begin; v < end; ++v)
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], xyz[3 * v + k]);
        hi[k] = std::max(hi[k], xyz[3 * v + k]);
      }
    boxes[c] = {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
  });
  f64 lo[3], extent[3];
  for (int k = 0; k < 3; ++k) {
    f32 a = boxes[0][k], b = boxes[0][3 + k];
    for (const auto& box : boxes) {
      a = std::min(a, box[k]);
      b = std::max(b, box[3 + k]);
    }
    lo[k] = a;
    extent[k] = static_cast<f64>(b) - a;
  }
  // The box is halved kCellBits times, each time along the axis on which the cells are longest; the code of a cell
  // has the side it took at the first halving in its top bit (a Morton order of cells close to cubes).
  int bits[3] = {0, 0, 0}, axis[kCellBits];
  f64 size[3] = {extent[0], extent[1], extent[2]};
  for (int b = 0; b < kCellBits; ++b) {
    const int k = size[0] >= size[1] ? (size[0] >= size[2] ? 0 : 2) : (size[1] >= size[2] ? 1 : 2);
    axis[b] = k;
    ++bits[k];
    size[k] *= 0.5;
  }
  std::vector<u16> code[3];  // the bits of a cell's code that its index along each axis decides
  f64 scale[3], top[3];
  for (int k = 0; k < 3; ++k) {
    code[k].assign(size_t{1} << bits[k], 0);
    for (size_t q = 0; q < code[k].size(); ++q) {
      int left = bits[k];
      for (int b = 0; b < kCellBits; ++b)
        if (axis[b] == k && ((q >> --left) & 1)) code[k][q] |= static_cast<u16>(1u << (kCellBits - 1 - b));
    }
    top[k] = static_cast<f64>((i64{1} << bits[k]) - 1);
    scale[k] = extent[k] > 0 ? static_cast<f64>(i64{1} << bits[k]) / extent[k] : 0.0;
    if (!std::isfinite(scale[k])) scale[k] = 0.0;  // a subnormal extent
  }
  // A stable counting sort by cell.
  UninitVector<u16> cell(static_cast<size_t>(n));
  UninitVector<i32> next(static_cast<size_t>(nc * kCells));  // [chunk][cell]
  crew.run(nc, [&](i64 c) {
    i32* count = next.data() + c * kCells;
    std::fill(count, count + kCells, 0);
    for (i64 v = chunk(c), end = chunk(c + 1); v < end; ++v) {
      u32 id = 0;
      for (int k = 0; k < 3; ++k)
        id |= code[k][static_cast<i32>(std::min(top[k], (static_cast<f64>(xyz[3 * v + k]) - lo[k]) * scale[k]))];
      cell[v] = static_cast<u16>(id);
      ++count[id];
    }
  });
  std::vector<i32> start(static_cast<size_t>(kCells), 0);
  constexpr i64 kBlock = 2048;  // cells
  crew.run(kCells / kBlock, [&](i64 block) {
    for (i64 c = 0; c < nc; ++c)
      for (i64 b = block * kBlock; b < (block + 1) * kBlock; ++b) start[b] += next[c * kCells + b];
  });
  i32 sum = 0;
  for (i32& s : start) {
    const i32 count = s;
    s = sum;
    sum += count;
  }
  crew.run(kCells / kBlock, [&](i64 block) {
    for (i64 c = 0; c < nc; ++c)
      for (i64 b = block * kBlock; b < (block + 1) * kBlock; ++b) {
        const i32 count = next[c * kCells + b];
        next[c * kCells + b] = start[b];
        start[b] += count;
      }
  });
  SpatialOrder out;
  out.vertex.resize(static_cast<size_t>(n));
  out.place.resize(static_cast<size_t>(n));
  crew.run(nc, [&](i64 c) {
    i32* at = next.data() + c * kCells;
    for (i64 v = chunk(c), end = chunk(c + 1); v < end; ++v) {
      const i32 x = at[cell[v]]++;
      out.place[v] = x;
      out.vertex[x] = static_cast<i32>(v);
    }
  });
  return out;
}

// x / size for 0 <= x < 2^31.
class Divider {
 public:
  explicit Divider(i64 size) : inverse_(~u64{0} / static_cast<u64>(size) + 1) {}  // ceil(2^64 / size), size >= 2
  i64 operator()(i64 x) const {
    return static_cast<i64>(static_cast<u64>((static_cast<unsigned __int128>(static_cast<u64>(x)) * inverse_) >> 64));
  }

 private:
  u64 inverse_;
};

// ---------------------------------------------------------------------------------- edges

struct Vec3 {
  f32 x, y, z;
};
inline Vec3 sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline f32 dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 lerp(const Vec3& a, const Vec3& b, f32 t) {
  const f32 u = 1.0f - t;
  return {t * b.x + u * a.x, t * b.y + u * a.y, t * b.z + u * a.z};
}

// An edge between two places. An edge between two zones is listed in both, once with the kForeign mark: the zone
// that lists it without the mark defers it for both.
struct Edge {
  u64 key;  // weight_key << 32 | edge index << 1 | kForeign: ascending keys are the order of the passes
  i32 a, b;
};
constexpr u64 kForeign = 1;
constexpr u64 kNoKey = ~u64{0};

// Radix key of a weight: ascending numeric order with -0 == +0, and every NaN (tested on the bits, so
// independent of compiler flags) after every number.
inline u32 weight_key(f32 w) {
  u32 bits;
  std::memcpy(&bits, &w, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
  if (bits == 0x80000000u) bits = 0;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
// The weight of an edge key (a NaN for any key after the numbers').
inline f32 key_weight(u64 key) {
  const u32 k = static_cast<u32>(key >> 32), bits = (k & 0x80000000u) ? k & 0x7fffffffu : ~k;
  f32 w;
  std::memcpy(&w, &bits, sizeof(w));
  return w;
}

// The epochs are ranges of the top 11 bits of the weight keys.
constexpr int kTopShift = 53;
constexpr i64 kTops = i64{1} << (64 - kTopShift);

// a[0, n) ascending, for the few distinct values of one vertex's edges; a[0, 16) must be writable.
inline void sort_few(u64* a, i64 n) {
#if defined(__AVX512F__)
  // Branch-free (the order is unpredictable): every value is put at its rank.
  if (n <= 16) {
    for (i64 i = n; i < 16; ++i) a[i] = kNoKey;
    const __m512i lo = _mm512_loadu_si512(a), hi = _mm512_loadu_si512(a + 8);
    u64 out[16];
    for (i64 i = 0; i < n; ++i) {
      const __m512i x = _mm512_set1_epi64(static_cast<long long>(a[i]));
      int rank = __builtin_popcount(_mm512_cmplt_epu64_mask(lo, x));
      if (n > 8) rank += __builtin_popcount(_mm512_cmplt_epu64_mask(hi, x));
      out[rank] = a[i];
    }
    std::copy(out, out + n, a);
    return;
  }
#endif
  std::sort(a, a + n);
}

// Edges [e, e + n) by key: a radix sort by the bits in which their weights differ, then equal weights by index.
void sort_edges(Edge* e, i64 n, std::vector<Edge>& scratch) {
  if (n < 2) return;
  constexpr int kBits = 11;
  constexpr u32 kMask = (1u << kBits) - 1;
  u32 lo = ~u32{0}, hi = 0;
  for (i64 i = 0; i < n; ++i) {
    const u32 k = static_cast<u32>(e[i].key >> 32);
    lo = std::min(lo, k);
    hi = std::max(hi, k);
  }
  if (hi > lo) {
    const int passes = (32 - __builtin_clz(hi - lo) + kBits - 1) / kBits;
    if (static_cast<i64>(scratch.size()) < n) scratch.resize(static_cast<size_t>(n));
    i32 next[3][1 << kBits] = {};
    for (i64 i = 0; i < n; ++i) {
      const u32 k = static_cast<u32>(e[i].key >> 32) - lo;
      ++next[0][k & kMask];
      ++next[1][(k >> kBits) & kMask];
      ++next[2][k >> (2 * kBits)];
    }
    Edge *from = e, *to = scratch.data();
    for (int p = 0; p < passes; ++p) {
      i32 sum = 0;
      for (i32& c : next[p]) {
        const i32 count = c;
        c = sum;
        sum += count;
      }
      for (i64 i = 0; i < n; ++i)
        to[next[p][((static_cast<u32>(from[i].key >> 32) - lo) >> (p * kBits)) & kMask]++] = from[i];
      std::swap(from, to);
    }
    if (from != e) std::copy(from, from + n, e);
  }
  for (i64 i = 0; i < n;) {
    i64 j = i + 1;
    while (j < n && (e[j].key >> 32) == (e[i].key >> 32)) ++j;
    if (j - i > 1) std::sort(e + i, e + j, [](const Edge& x, const Edge& y) { return x.key < y.key; });
    i = j;
  }
}

// Merges sorted runs into ``out`` (resized to at least n, their total length).
struct Run {
  const Edge *first, *last;
};
Edge* merge_two(const Run& x, const Run& y, Edge* out) {
  const Edge *a = x.first, *b = y.first;
  while (a != x.last && b != y.last) {
    const bool second = b->key < a->key;
    *out++ = *(second ? b : a);
    a += !second;
    b += second;
  }
  return std::copy(b, y.last, std::copy(a, x.last, out));
}
void merge_runs(std::vector<Run>& runs, i64 n, std::vector<Edge>& out, std::vector<Edge>& scratch) {
  if (static_cast<i64>(out.size()) < n) out.resize(static_cast<size_t>(n));
  if (static_cast<i64>(scratch.size()) < n) scratch.resize(static_cast<size_t>(n));
  runs.erase(std::remove_if(runs.begin(), runs.end(), [](const Run& r) { return r.first == r.last; }), runs.end());
  int rounds = 0;
  while ((size_t{1} << rounds) < runs.size()) ++rounds;
  if (rounds == 0) {
    for (const Run& r : runs) std::copy(r.first, r.last, out.data());
    return;
  }
  for (; rounds > 0; --rounds) {  // the last round writes to out
    Edge* at = rounds % 2 ? out.data() : scratch.data();
    size_t m = 0;
    for (size_t i = 0; i < runs.size(); i += 2) {
      Edge* end = i + 1 < runs.size() ? merge_two(runs[i], runs[i + 1], at) : std::copy(runs[i].first, runs[i].last, at);
      runs[m++] = {at, end};
      at = end;
    }
    runs.resize(m);
  }
}

// ---------------------------------------------------------------------------------- components

// Entries of the forest that another zone may read or (path compression) write meanwhile.
template <class T>
inline T get(const T& x) {
  T v;
  __atomic_load(&x, &v, __ATOMIC_RELAXED);
  return v;
}
template <class T>
inline void put(T& x, T v) {
  __atomic_store(&x, &v, __ATOMIC_RELAXED);
}

constexpr f32 kInf = std::numeric_limits<f32>::infinity();
constexpr int kAhead = 48, kAheadRoot = 20;  // prefetch distances in edges

// The components as a forest over the places: a root points to itself. A component whose root lies in a zone is only
// changed by that zone (while the zones run); parent links of any place may be shortened by any thread.
struct Forest {
  enum State : i32 {
    kOpen = 1,   // open in this epoch (in the join pass: of unknown size)
    kGrown = 2,  // reached min_verts during the join pass
    kSpans = 4,  // holds places of several zones
  };
  static constexpr int kIndexShift = 3;
  struct Root {
    i32 size;
    f32 threshold;  // +inf while the component is open
    f32 saved;      // its threshold, then
    i32 state;      // flags | (while open) its index in its zone's ``open`` << kIndexShift
  };
  UninitVector<i32> parent;
  UninitVector<Root> root;

  void resize(i64 n) {
    parent.resize(static_cast<size_t>(n));
    root.resize(static_cast<size_t>(n));
  }
  i32 find(i32 x) {
    i32* up = parent.data();
    i32 p = get(up[x]), r = get(up[p]);
    while (p != r) {  // path halving
      put(up[x], r);
      x = r;
      p = get(up[x]);
      r = get(up[p]);
    }
    return r;
  }
  // find without path compression.
  i32 root_of(i32 x) const {
    const i32* up = parent.data();
    for (i32 p = get(up[x]); p != x; p = get(up[x])) x = p;
    return x;
  }
  // For edge e[i]: the ends' entries, and, once those have arrived, their parents' entries and roots. (Read
  // prefetches: the roots of large components are read by every zone.)
  void prefetch(const Edge* e, i64 i, i64 n) const {
    if (i + kAhead < n) {
      __builtin_prefetch(parent.data() + e[i + kAhead].a);
      __builtin_prefetch(parent.data() + e[i + kAhead].b);
    }
    if (i + kAheadRoot < n) {
      const i32 pa = get(parent[e[i + kAheadRoot].a]), pb = get(parent[e[i + kAheadRoot].b]);
      __builtin_prefetch(parent.data() + pa);
      __builtin_prefetch(parent.data() + pb);
      __builtin_prefetch(root.data() + pa);
      __builtin_prefetch(root.data() + pb);
    }
  }
  // Joins two roots, keeping the larger one (the second for a tie).
  i32 join(i32 a, i32 b) {
    if (root[a].size > root[b].size) std::swap(a, b);
    put(root[b].size, root[a].size + root[b].size);
    put(parent[a], b);
    return b;
  }
};

// The pairs of components among the last edges deferred (or most of them: a small direct-mapped table).
class RecentPairs {
 public:
  bool seen(i32 a, i32 b) {
    if (a > b) std::swap(a, b);
    const u64 pair = static_cast<u64>(static_cast<u32>(a)) << 32 | static_cast<u32>(b);
    u64& slot = slots_[(pair * 0x9E3779B97F4A7C15ull) >> (64 - kBits)];
    if (slot == pair) return true;
    slot = pair;
    return false;
  }
  void clear() { std::fill(slots_.begin(), slots_.end(), ~u64{0}); }

 private:
  static constexpr int kBits = 13;
  std::vector<u64> slots_ = std::vector<u64>(size_t{1} << kBits, ~u64{0});
};

// One thread works on a zone at a time, writing to these all along: no cache line is shared with the next zone's.
struct alignas(128) Zone {
  i64 begin = 0, end = 0;            // places
  Edge* kept = nullptr;              // the refused edges for the join pass, kept in the place of the zone's edges
  i64 num_kept = 0;
  std::vector<Edge> deferred;        // in order
  std::vector<i32> open, stay_open;  // roots of the zone's open components; those open in the next epoch
  std::vector<i32> spanning;         // roots that held places of several zones at some time
  i32 first_node = 0;                // of its open components
  RecentPairs pairs, node_pairs;
  std::vector<Edge> scratch;
};

// An open component while the deferred edges are decided.
struct Node {
  i32 parent;  // a forest over the nodes, like Forest
  i32 size;
  f32 threshold;
  i32 zone;  // -1: several
};
inline i32 find_node(Node* nodes, i32 x) {
  i32 p = nodes[x].parent;
  while (p != x) {
    const i32 r = nodes[p].parent;
    nodes[x].parent = r;
    x = r;
    p = nodes[x].parent;
  }
  return x;
}

}  // namespace
}  // namespace geometry_detail

using namespace geometry_detail;

// ---------------------------------------------------------------------------------- the segmenter

struct MeshSegmenter::Impl {
  const i64 N;
  const f32 c;
  const i32 min_verts;
  ThreadPool* const pool;

  SpatialOrder order;
  // Zones of equal numbers of consecutive places, in parts (the units of the preparation) likewise.
  static constexpr i64 kMaxParts = 256;  // corner_part stores one byte per corner
  i64 num_zones = 1, num_parts = 1, part_size = 1;
  i64 part(i64 p) const { return std::min(N, p * part_size); }  // its first place
  i64 parts_per_zone() const { return num_parts / num_zones; }

  UninitVector<f32> normals;
  std::vector<std::vector<i32>> neighbours;  // [part] the upper neighbours of its vertices, in place order
  UninitVector<i32> num_neighbours;          // [vertex] how many there are

  // Zone z's edges of epoch k: edges[segment[z * K + k] .. segment[z * K + k + 1]), K epochs. Epoch k ends before the
  // keys from epoch_end[k] on.
  UninitVector<Edge> edges;
  std::vector<i64> segment;
  std::vector<u64> epoch_end;
  std::unique_ptr<std::atomic<bool>[]> sorted;  // [z * K + k]
  std::atomic<i64> next_sort{0};                // segments [0, next_sort) by (epoch, zone) are being sorted

  Forest forest;
  std::vector<Zone> zones;
  Partition partition;
  Crew crew;  // last: its members have left before the rest goes

  Impl(const Mesh& mesh, f32 c_, i32 min_verts_, ThreadPool* pool_)
      : N(mesh.num_vertices), c(c_), min_verts(min_verts_), pool(pool_), crew(pool_, pool_ ? pool_->num_threads() : 0) {
    const i64 C = static_cast<i64>(mesh.faces.size());
    if (static_cast<i64>(mesh.vertices.size()) != 3 * N || N < 1)
      throw ValueError("MeshSegmenter: the mesh needs its vertices (read_ply_mesh)");
    if (C > std::numeric_limits<i32>::max()) throw ValueError("too many faces (more than 2^31 corners)");
    const f32* xyz = mesh.vertices.data();
    order = spatial_order(xyz, N, crew);
    // The merge passes keep one worker per zone. Use more zones on large meshes only when there
    // are enough workers left for frame projection. Within zones, smaller parts let the whole
    // crew prepare normals and edges even on a mesh with just 100k vertices.
    constexpr i64 kPartVertices = 2048;
    const bool large = N >= kMaxParts * kPartVertices && crew.members() >= 24;
    num_zones = std::min<i64>({large ? 16 : 12, crew.members(), N / 12288});
    if (num_zones < 3) num_zones = 1;
    const i64 parts = std::min(large ? kMaxParts : kMaxParts / 2, N / kPartVertices);
    num_parts = num_zones * std::max<i64>(1, parts / num_zones);
    part_size = std::max<i64>(2, (N + num_parts - 1) / num_parts);
    prepare_edges(xyz, mesh.faces.data(), C);
  }

  // The corners (c = 3 * face + k) of every part's vertices, ascending: part p's are corners[first[p] .. first[p + 1]).
  void corners_by_part(const i32* faces, i64 C, UninitVector<i32>& corners, std::vector<i64>& first) {
    const i64 P = num_parts, T = std::min<i64>(4 * crew.members(), std::max<i64>(1, C >> 14));
    const auto chunk = [C, T](i64 t) { return C * t / T; };
    const Divider part_of(part_size);
    const i32* place = order.place.data();
    UninitVector<u8> corner_part(static_cast<size_t>(C));
    std::vector<i64> next(static_cast<size_t>(T * P));  // [chunk][part]
    crew.run(T, [&](i64 t) {
      i64 count[kMaxParts] = {};
      for (i64 k = chunk(t), end = chunk(t + 1); k < end; ++k) {
        const i64 p = part_of(place[faces[k]]);
        corner_part[k] = static_cast<u8>(p);
        ++count[p];
      }
      std::copy(count, count + P, next.begin() + t * P);
    });
    first.assign(static_cast<size_t>(P) + 1, 0);
    i64 sum = 0;
    for (i64 p = 0; p < P; ++p) {
      first[p] = sum;
      for (i64 t = 0; t < T; ++t) {
        const i64 count = next[t * P + p];
        next[t * P + p] = sum;
        sum += count;
      }
    }
    first[P] = sum;
    corners.resize(static_cast<size_t>(C));
    crew.run(T, [&](i64 t) {
      i64 at[kMaxParts];
      std::copy(next.begin() + t * P, next.begin() + (t + 1) * P, at);
      for (i64 k = chunk(t), end = chunk(t + 1); k < end; ++k) corners[at[corner_part[k]]++] = static_cast<i32>(k);
    });
  }

  // Everything per place, in parts: the corner lists, both kinds of normals, the edges (and the mesh edges).
  void prepare_edges(const f32* xyz, const i32* faces, i64 C) {
    UninitVector<i32> part_corners;
    std::vector<i64> first;
    corners_by_part(faces, C, part_corners, first);
    const i64 P = num_parts;
    normals.resize(static_cast<size_t>(3 * N));
    UninitVector<Vec3> point(static_cast<size_t>(N)), blended(static_cast<size_t>(N));
    UninitVector<i32> offsets(static_cast<size_t>(N) + 1), corners(static_cast<size_t>(C));
    offsets[N] = static_cast<i32>(C);
    crew.run(P, [&](i64 p) {
      part_normals(xyz, faces, p, part_corners.data(), first[p], first[p + 1], point.data(), blended.data(),
                   offsets.data(), corners.data());
    });
    neighbours.resize(static_cast<size_t>(P));
    num_neighbours.resize(static_cast<size_t>(N));
    forest.resize(N);
    std::vector<std::vector<Edge>> found(static_cast<size_t>(P));
    std::vector<std::vector<i32>> tops(static_cast<size_t>(P));  // [part][top bits of the weight keys]: edges
    crew.run(P + 1, [&](i64 p) {
      if (p == P) {
        partition.point_to_leaf.resize(static_cast<size_t>(N));  // fresh memory, zeroed: not on the passes' way
        return;
      }
      for (i64 x = part(p); x < part(p + 1); ++x) {
        forest.parent[x] = static_cast<i32>(x);
        forest.root[x] = {1, c, 0.0f, 0};
      }
      part_edges(faces, p, point.data(), blended.data(), offsets.data(), corners.data(), found[p], tops[p]);
    });
    place_edges(found, tops);
  }

  // The normals of part p's vertices: the running means in float32 for the edge weights, and the mesh's vertex normals
  // (Mesh::normals): the sum of the unit face normals in float64, zero for a zero-area face, in face order,
  // normalised where its norm exceeds 1e-12 (else zero). Also their corners by place (offsets, corners).
  void part_normals(const f32* xyz, const i32* faces, i64 p, const i32* part_corners, i64 first, i64 last, Vec3* point,
                    Vec3* blended, i32* offsets, i32* corners) {
    const i64 lo = part(p), hi = part(p + 1), n = last - first;
    const i32* mine = part_corners + first;
    for (i64 x = lo; x < hi; ++x) {
      const f32* q = xyz + 3 * static_cast<i64>(order.vertex[x]);
      point[x] = {q[0], q[1], q[2]};
    }
    // The faces with a vertex in the part, each once: their corners follow each other in ``mine``.
    UninitVector<i32> face(static_cast<size_t>(n)), local(static_cast<size_t>(n));  // of each corner
    UninitVector<f32> coordinates(static_cast<size_t>(9 * n));                      // [corner * 3 + axis][face]
    f32* q[9];
    for (int k = 0; k < 9; ++k) q[k] = coordinates.data() + k * n;
    std::vector<i32> at(static_cast<size_t>(hi - lo) + 1, 0);
    i64 m = 0;
    for (i64 i = 0, previous = -1; i < n; ++i) {
      const i64 g = mine[i] / 3;
      if (g != previous) {
        for (int k = 0; k < 3; ++k)
          for (int axis = 0; axis < 3; ++axis) q[3 * k + axis][m] = xyz[3 * static_cast<i64>(faces[3 * g + k]) + axis];
        ++m;
        previous = g;
      }
      face[i] = static_cast<i32>(m - 1);
      local[i] = order.place[faces[mine[i]]] - static_cast<i32>(lo);
      ++at[local[i] + 1];
    }
    UninitVector<f32> unit(static_cast<size_t>(3 * m));
    UninitVector<f64> unit64(static_cast<size_t>(3 * m));
    unit_normals(q, m, unit.data(), [](f32 x, f32) { return x; });  // NaN for a zero-area face
    unit_normals(q, m, unit64.data(), [](f64 x, f64 norm) { return norm > 0 ? x : 0.0; });
    at[0] = static_cast<i32>(first);
    for (i64 x = 0; x < hi - lo; ++x) {
      offsets[lo + x] = at[x];
      at[x + 1] += at[x];
    }
    std::fill(blended + lo, blended + hi, Vec3{0.0f, 0.0f, 0.0f});
    std::vector<std::array<f64, 3>> sums(static_cast<size_t>(hi - lo), std::array<f64, 3>{0.0, 0.0, 0.0});
    for (i64 i = 0; i < n; ++i) {
      const i64 x = local[i], f = face[i];
      const i32 to = at[x]++;
      corners[to] = mine[i];
      blended[lo + x] = lerp(blended[lo + x], Vec3{unit[f], unit[m + f], unit[2 * m + f]},
                             1.0f / (static_cast<f32>(to - offsets[lo + x]) + 1.0f));
      for (int k = 0; k < 3; ++k) sums[x][k] += unit64[k * m + f];
    }
    for (i64 x = lo; x < hi; ++x) {
      const auto& s = sums[x - lo];
      const f64 norm = std::sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
      f32* out = normals.data() + 3 * static_cast<i64>(order.vertex[x]);
      for (int k = 0; k < 3; ++k) out[k] = norm > 1e-12 ? static_cast<f32>(s[k] / norm) : 0.0f;
    }
  }

  // out[k * m + f] = finish(component k of cross(p1 - p0, p2 - p0) / its norm, the norm) in T arithmetic, for the m
  // faces with p_i = (q[3i][f], q[3i + 1][f], q[3i + 2][f]).
  template <class T, class Finish>
  static void unit_normals(f32* const* q, i64 m, T* out, Finish finish) {
    const f32 *__restrict x0 = q[0], *__restrict y0 = q[1], *__restrict z0 = q[2], *__restrict x1 = q[3],
              *__restrict y1 = q[4], *__restrict z1 = q[5], *__restrict x2 = q[6], *__restrict y2 = q[7],
              *__restrict z2 = q[8];
    T *__restrict nx = out, *__restrict ny = out + m, *__restrict nz = out + 2 * m;
    for (i64 f = 0; f < m; ++f) {
      const T ox = x0[f], oy = y0[f], oz = z0[f];
      const T ax = x1[f] - ox, ay = y1[f] - oy, az = z1[f] - oz;
      const T bx = x2[f] - ox, by = y2[f] - oy, bz = z2[f] - oz;
      const T cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
      const T norm = std::sqrt(cx * cx + cy * cy + cz * cz);
      nx[f] = finish(cx / norm, norm);
      ny[f] = finish(cy / norm, norm);
      nz[f] = finish(cz / norm, norm);
    }
  }

  // The edges of part p's places: one per pair of vertices sharing a face, the first of its copies in the order, for
  // the pairs whose smaller vertex is in the part and, marked kForeign, those whose larger one is and whose smaller one
  // is in another zone. Edges from a vertex to itself (degenerate faces) never act and are left out.
  void part_edges(const i32* faces, i64 p, const Vec3* point, const Vec3* blended, const i32* offsets,
                  const i32* corners, std::vector<Edge>& found, std::vector<i32>& tops) {
    // Face g = (i1, i2, i3) holds the copies (i1, i2), (i1, i3), (i3, i2) with edge indices 3g, 3g + 1, 3g + 2. For
    // corner k and the face's other corners m = (k + 1) % 3, (k + 2) % 3: the copy joining them, and whether it runs
    // from corner k.
    static constexpr int kOther[3][2] = {{1, 2}, {2, 0}, {0, 1}}, kCopy[3][2] = {{0, 1}, {2, 0}, {1, 2}};
    static constexpr u64 kFrom[3][2] = {{1, 1}, {0, 0}, {0, 1}};
    const i64 lo = part(p), hi = part(p + 1), z = p / parts_per_zone();
    const i64 zone_lo = part(z * parts_per_zone()), zone_hi = part((z + 1) * parts_per_zone());
    std::vector<Edge> out;
    std::vector<i32> upper, count(static_cast<size_t>(kTops), 0);
    // (About 1 / 2 on a closed mesh.)
    const size_t guess = static_cast<size_t>((offsets[hi] - offsets[lo]) * i64{5} / 8 + 64);
    out.reserve(guess);
    upper.reserve(guess);
    std::vector<u64> around(16);  // other vertex << 32 | copy << 1 | whether it runs from this one
    for (i64 x = lo; x < hi; ++x) {
      const i32 v = order.vertex[x];
      if (static_cast<i64>(around.size()) < 2 * (i64{offsets[x + 1]} - offsets[x]))
        around.resize(static_cast<size_t>(2 * (offsets[x + 1] - offsets[x])));
      // Branch-free appends (the tests are unpredictable): every entry is written, and kept if this part lists it.
      i64 m = 0;
      for (i32 e = offsets[x]; e < offsets[x + 1]; ++e) {
        const i32 corner = corners[e], g = corner / 3, k = corner - 3 * g;
        for (int s = 0; s < 2; ++s) {
          const i32 b = faces[3 * static_cast<i64>(g) + kOther[k][s]];
          const i64 y = order.place[b];
          around[m] = static_cast<u64>(static_cast<u32>(b)) << 32 |
                      static_cast<u64>(3 * static_cast<i64>(g) + kCopy[k][s]) << 1 | kFrom[k][s];
          m += (b > v) | ((b != v) & ((y < zone_lo) | (y >= zone_hi)));
        }
      }
      sort_few(around.data(), m);
      const size_t before = upper.size();
      for (i64 i = 0; i < m;) {
        const i32 b = static_cast<i32>(around[i] >> 32), y = order.place[b];
        // All the copies in one direction weigh the same: the first of each direction.
        u64 copy[2] = {kNoKey, kNoKey};  // from b, from v
        for (; i < m && static_cast<i32>(around[i] >> 32) == b; ++i)
          copy[around[i] & 1] = std::min(copy[around[i] & 1], around[i] & 0xfffffffeu);
        const Vec3 d = sub(point[y], point[x]);
        const f32 len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        const Vec3 u{d.x / len, d.y / len, d.z / len}, back{-u.x, -u.y, -u.z};
        const f32 w = 1.0f - dot(blended[x], blended[y]);
        // Convex regions tolerate larger normal differences. Selected without branches: which it is is unpredictable.
        const u64 flat = static_cast<u64>(weight_key(w)) << 32, convex = static_cast<u64>(weight_key(w * w)) << 32;
        const u64 from_v = u64{0} - (dot(blended[y], u) > 0), from_b = u64{0} - (dot(blended[x], back) > 0);
        const u64 key = std::min(((convex & from_v) | (flat & ~from_v)) | copy[1],  // no such copy: kNoKey
                                 ((convex & from_b) | (flat & ~from_b)) | copy[0]);
        ++count[key >> kTopShift];
        if (b > v) {
          upper.push_back(b);
          out.push_back({key, static_cast<i32>(x), y});
        } else {
          out.push_back({key | kForeign, y, static_cast<i32>(x)});
        }
      }
      num_neighbours[v] = static_cast<i32>(upper.size() - before);
    }
    found = std::move(out);
    tops = std::move(count);
    neighbours[p] = std::move(upper);
  }

  // Cuts the order into epochs and puts every zone's edges together, by epoch.
  void place_edges(std::vector<std::vector<Edge>>& found, const std::vector<std::vector<i32>>& tops) {
    // Most components become large by the light edges: short epochs there (fractions of the edges).
    static constexpr f64 kCuts[] = {0.06, 0.12, 0.18, 0.24, 0.3, 0.36, 0.42, 0.48, 0.54, 0.6, 0.7, 0.8};
    // More zone boundaries open more components. Settle them more often to keep the
    // sequential pass over deferred edges short.
    static constexpr f64 kFineCuts[] = {0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30, 0.33,
                                        0.36, 0.39, 0.42, 0.45, 0.48, 0.51, 0.54, 0.57, 0.60, 0.70, 0.80};
    const f64* cuts = num_zones > 12 ? kFineCuts : kCuts;
    const i64 count = num_zones > 12 ? std::size(kFineCuts) : std::size(kCuts);
    const i64 P = num_parts;
    std::vector<i64> all(static_cast<size_t>(kTops), 0);
    i64 total = 0;
    for (i64 p = 0; p < P; ++p) {
      for (i64 b = 0; b < kTops; ++b) all[b] += tops[p][b];
      total += static_cast<i64>(found[p].size());
    }
    std::vector<u8> epoch(static_cast<size_t>(kTops));
    i64 sum = 0, cut = 0;
    for (i64 b = 0; b < kTops; ++b) {
      epoch[b] = static_cast<u8>(epoch_end.size());
      sum += all[b];
      if (num_zones == 1 || cut == count || sum < cuts[cut] * total) continue;
      while (cut < count && sum >= cuts[cut] * total) ++cut;
      if (b + 1 < kTops) epoch_end.push_back(static_cast<u64>(b + 1) << kTopShift);
    }
    epoch_end.push_back(kNoKey);
    const i64 K = static_cast<i64>(epoch_end.size());
    std::vector<i64> next(static_cast<size_t>(P * K), 0);  // [part][epoch]
    for (i64 p = 0; p < P; ++p)
      for (i64 b = 0; b < kTops; ++b) next[p * K + epoch[b]] += tops[p][b];
    segment.assign(static_cast<size_t>(num_zones * K) + 1, 0);
    sum = 0;
    for (i64 z = 0; z < num_zones; ++z)
      for (i64 k = 0; k < K; ++k) {
        segment[z * K + k] = sum;
        for (i64 p = z * parts_per_zone(); p < (z + 1) * parts_per_zone(); ++p) {
          const i64 count = next[p * K + k];
          next[p * K + k] = sum;
          sum += count;
        }
      }
    segment.back() = sum;
    edges.resize(static_cast<size_t>(sum));
    crew.run(P, [&](i64 p) {
      i64 at[std::size(kFineCuts) + 1];
      std::copy(next.begin() + p * K, next.begin() + (p + 1) * K, at);
      for (const Edge& e : found[p]) edges[at[epoch[e.key >> kTopShift]]++] = e;
      std::vector<Edge>().swap(found[p]);
    });
    sorted.reset(new std::atomic<bool>[static_cast<size_t>(num_zones * K)]);
    for (i64 i = 0; i < num_zones * K; ++i) sorted[i].store(false, std::memory_order_relaxed);
  }

  // Sorts the next segment (the epochs in turn); false if none is left.
  bool sort_one(std::vector<Edge>& scratch) {
    const i64 K = static_cast<i64>(epoch_end.size()), n = num_zones * K;
    if (next_sort.load(std::memory_order_relaxed) >= n) return false;
    const i64 i = next_sort.fetch_add(1, std::memory_order_relaxed);
    if (i >= n) return false;
    const i64 s = i % num_zones * K + i / num_zones;
    sort_edges(edges.data() + segment[s], segment[s + 1] - segment[s], scratch);
    sorted[s].store(true, std::memory_order_release);
    return true;
  }

  // -------------------------------------------------------------------------------- merge pass

  // Zone z's edges of one epoch, e[0, n), weights from ``start`` on.
  void merge_zone(Zone& z, const Edge* e, i64 n, f32 start) {
    Forest& u = forest;
    Edge* keep = z.kept + z.num_kept;  // never past e + i: the kept edges replace edges already done
    z.deferred.clear();
    const i64 begin = z.begin;
    const u64 size = static_cast<u64>(z.end - z.begin);
    const auto inside = [begin, size](i32 x) { return static_cast<u64>(x - begin) < size; };
    const auto open = [&](i32 r) {
      Forest::Root& q = u.root[r];
      if (q.state & Forest::kOpen) return;
      q.saved = q.threshold;
      put(q.threshold, kInf);
      q.state = static_cast<i32>(z.open.size()) << Forest::kIndexShift | Forest::kOpen;
      z.open.push_back(r);
    };
    for (i64 i = 0; i < n; ++i) {
      u.prefetch(e, i, n);
      const Edge x = e[i];
      const f32 w = key_weight(x.key);
      const bool in_a = inside(x.a), in_b = inside(x.b);
      if (__builtin_expect(!(in_a & in_b), 0)) {
        // To another zone: ``far`` is the component it was at some time not long ago, or a part of it.
        const i32 near = u.find(in_a ? x.a : x.b), far = u.root_of(in_a ? x.b : x.a);
        if (near == far) continue;
        const Edge d{x.key, in_a ? near : x.a, in_b ? near : x.b};
        *keep++ = d;
        if (!(w <= u.root[near].threshold) || get(u.root[far].threshold) < start) continue;  // refused
        open(near);
        if (!z.pairs.seen(d.a, d.b) && !(d.key & kForeign)) z.deferred.push_back(d);
        continue;
      }
      const i32 a = u.find(x.a), b = u.find(x.b);
      if (a == b) continue;
      const Forest::Root &ra = u.root[a], &rb = u.root[b];
      if (w <= ra.threshold && w <= rb.threshold) {
        if (__builtin_expect((ra.state | rb.state) & Forest::kOpen, 0)) {
          open(a);
          open(b);
          *keep++ = {x.key, a, b};
          if (!z.pairs.seen(a, b)) z.deferred.push_back({x.key, a, b});
        } else {
          const i32 r = u.join(a, b);
          put(u.root[r].threshold, w + c / static_cast<f32>(u.root[r].size));
        }
      } else {
        *keep = {x.key, a, b};
        keep += (ra.size < min_verts) | (rb.size < min_verts);
      }
    }
    z.num_kept = keep - z.kept;
  }

  // Zone i's part of the graph of open components: its nodes (and their roots, ``root_of_node``), and its deferred
  // edges as edges between nodes.
  void contract(i64 i, Node* nodes, i32* root_of_node) {
    const Forest& u = forest;
    Zone& z = zones[i];
    for (size_t k = 0; k < z.open.size(); ++k) {
      const Forest::Root& q = u.root[z.open[k]];
      const i32 node = z.first_node + static_cast<i32>(k);
      nodes[node] = {node, q.size, q.saved, q.state & Forest::kSpans ? -1 : static_cast<i32>(i)};
      root_of_node[node] = z.open[k];
    }
    const Divider zone_of(part_size * parts_per_zone());
    const auto node_of = [&](i32 x) {
      const i32 r = u.root_of(x), state = u.root[r].state;
      return state & Forest::kOpen ? zones[zone_of(r)].first_node + (state >> Forest::kIndexShift) : -1;
    };
    const i64 n = static_cast<i64>(z.deferred.size());
    Edge *e = z.deferred.data(), *keep = e;
    z.node_pairs.clear();
    for (i64 k = 0; k < n; ++k) {
      u.prefetch(e, k, n);
      const i32 a = node_of(e[k].a), b = node_of(e[k].b);
      // A component that is not open saw every decision of the epoch, this edge's too: it refused it.
      if (a < 0 || b < 0 || a == b || z.node_pairs.seen(a, b)) continue;
      *keep++ = {e[k].key, a, b};
    }
    z.deferred.resize(static_cast<size_t>(keep - e));
  }

  // The merge pass over deferred edges.
  void merge_top(Node* nodes, const Edge* e, i64 n) const {
    for (i64 i = 0; i < n; ++i) {
      const i32 a = find_node(nodes, e[i].a), b = find_node(nodes, e[i].b);
      if (a == b) continue;
      const f32 w = key_weight(e[i].key);
      if (!(w <= nodes[a].threshold && w <= nodes[b].threshold)) continue;
      const bool swap = nodes[a].size > nodes[b].size;
      Node &from = nodes[swap ? b : a], &to = nodes[swap ? a : b];
      from.parent = to.parent;
      to.size += from.size;
      to.threshold = w + c / static_cast<f32>(to.size);
      if (to.zone != from.zone) to.zone = -1;
    }
  }

  // What became of zone z's open components. Those over several zones that can still merge at weights from ``next``
  // on are open in the next epoch too.
  void settle(Zone& z, const Node* nodes, const i32* root_of_node, bool last, f32 next) {
    z.stay_open.clear();
    for (size_t k = 0; k < z.open.size(); ++k) {
      const i32 r = z.open[k], first = z.first_node + static_cast<i32>(k);
      i32 node = first;
      while (nodes[node].parent != node) node = nodes[node].parent;
      Forest::Root& q = forest.root[r];
      if (node != first) {
        forest.parent[r] = root_of_node[node];
        continue;
      }
      const bool known = q.state & Forest::kSpans;
      q.size = nodes[node].size;
      q.threshold = nodes[node].threshold;
      q.state = 0;
      if (nodes[node].zone >= 0) continue;
      if (!known) z.spanning.push_back(r);
      q.state = Forest::kSpans;
      if (last || q.threshold < next) continue;
      q.saved = q.threshold;
      q.threshold = kInf;
      q.state |= static_cast<i32>(z.stay_open.size()) << Forest::kIndexShift | Forest::kOpen;
      z.stay_open.push_back(r);
    }
    z.open.swap(z.stay_open);
  }

  // step(edges, n) over the deferred edges of all the zones in order, on this thread, while the crew merges the
  // zones' lists (cut into chunks of similar lengths) ahead of it.
  template <class StepFn>
  void for_deferred(StepFn&& step) {
    // Even an epoch with only a few thousand edges can overlap merging with the sequential pass.
    constexpr i64 kChunk = 768;
    struct Chunk {
      std::vector<Edge> edges;
      i64 n = 0;
      std::atomic<bool> ready{false};
    };
    i64 n = 0;
    const Zone* longest = &zones[0];
    for (const Zone& z : zones) {
      n += static_cast<i64>(z.deferred.size());
      if (z.deferred.size() > longest->deferred.size()) longest = &z;
    }
    const std::vector<Edge>& lead = longest->deferred;
    const i64 M = std::max<i64>(1, n / kChunk);
    std::vector<Chunk> chunks(static_cast<size_t>(M));
    const auto cut = [&](i64 k, const std::vector<Edge>& list) {
      if (k == 0) return list.data();
      if (k == M) return list.data() + list.size();
      const u64 key = lead[lead.size() * static_cast<size_t>(k) / static_cast<size_t>(M)].key;
      return std::lower_bound(list.data(), list.data() + list.size(), key, [](const Edge& e, u64 v) { return e.key < v; });
    };
    const auto make = [&](i64 k) {
      std::vector<Run> runs;
      std::vector<Edge> scratch;
      for (const Zone& z : zones) {
        runs.push_back({cut(k, z.deferred), cut(k + 1, z.deferred)});
        chunks[k].n += runs.back().last - runs.back().first;
      }
      merge_runs(runs, chunks[k].n, chunks[k].edges, scratch);
      chunks[k].ready.store(true, std::memory_order_release);
    };
    if (M == 1) {
      make(0);
      step(chunks[0].edges.data(), chunks[0].n);
      return;
    }
    crew.start(M, make);
    for (i64 k = 0; k < M && !crew.failed(); ++k) {
      for (Spin spin; !chunks[k].ready.load(std::memory_order_acquire) && !crew.failed();)
        if (!crew.help_once()) spin();
      if (!crew.failed()) step(chunks[k].edges.data(), chunks[k].n);
    }
    crew.finish();
  }

  void merge_pass() {
    const i64 Z = num_zones, K = static_cast<i64>(epoch_end.size());
    UninitVector<Node> nodes;
    UninitVector<i32> root_of_node;
    for (i64 k = 0; k < K; ++k) {
      const f32 start = k == 0 ? -kInf : key_weight(epoch_end[k - 1]);
      crew.run_sticky(Z, [&](i64 i) {
        const i64 s = i * K + k;
        for (Spin spin; !sorted[s].load(std::memory_order_acquire);) {
          if (crew.failed()) return;
          if (!sort_one(zones[i].scratch)) spin();
        }
        merge_zone(zones[i], edges.data() + segment[s], segment[s + 1] - segment[s], start);
      });
      if (Z == 1) continue;
      i64 open = 0;
      for (Zone& z : zones) {
        z.first_node = static_cast<i32>(open);
        open += static_cast<i64>(z.open.size());
      }
      if (open == 0) continue;
      if (static_cast<i64>(nodes.size()) < open) {
        nodes = UninitVector<Node>(static_cast<size_t>(open));
        root_of_node = UninitVector<i32>(static_cast<size_t>(open));
      }
      crew.run_sticky(Z, [&](i64 i) { contract(i, nodes.data(), root_of_node.data()); });
      for_deferred([&](const Edge* e, i64 n) { merge_top(nodes.data(), e, n); });
      crew.run_sticky(Z, [&](i64 i) {
        settle(zones[i], nodes.data(), root_of_node.data(), k + 1 == K, key_weight(epoch_end[k]));
      });
    }
  }

  // -------------------------------------------------------------------------------- join pass

  // Zone z's kept edges. Here, the size of a component over several zones is unknown unless it was large when the pass
  // started, and so is that of the components joined to it; an edge is deferred if what it does depends on that.
  void join_zone(Zone& z) {
    Forest& u = forest;
    z.deferred.clear();
    const i64 begin = z.begin, n = z.num_kept;
    const u64 size = static_cast<u64>(z.end - z.begin);
    const auto inside = [begin, size](i32 x) { return static_cast<u64>(x - begin) < size; };
    for (i64 i = 0; i < n; ++i) {
      u.prefetch(z.kept, i, n);
      const Edge& x = z.kept[i];
      const bool in_a = inside(x.a), in_b = inside(x.b);
      const i32 a = in_a ? u.find(x.a) : u.root_of(x.a), b = in_b ? u.find(x.b) : u.root_of(x.b);
      if (a == b) continue;
      Forest::Root &ra = u.root[a], &rb = u.root[b];
      const i32 sa = __atomic_load_n(&ra.size, __ATOMIC_ACQUIRE), sb = __atomic_load_n(&rb.size, __ATOMIC_ACQUIRE);
      bool large_a = sa >= min_verts, large_b = sb >= min_verts;
      bool unknown_a = !large_a && (get(ra.state) & Forest::kOpen);
      bool unknown_b = !large_b && (get(rb.state) & Forest::kOpen);
      // Another zone's component, which that zone may be joining to others right now: known if it has been large from
      // the start (it is marked before its size says large).
      if (!in_a && !(large_a && !(get(ra.state) & Forest::kGrown))) large_a = false, unknown_a = true;
      if (!in_b && !(large_b && !(get(rb.state) & Forest::kGrown))) large_b = false, unknown_b = true;
      if (large_a & large_b) continue;
      if (__builtin_expect(unknown_a | unknown_b, 0)) {
        if (!unknown_a && !large_a) put(ra.state, ra.state | Forest::kOpen);
        if (!unknown_b && !large_b) put(rb.state, rb.state | Forest::kOpen);
        if (!(x.key & kForeign)) z.deferred.push_back({x.key, in_a ? a : x.a, in_b ? b : x.b});
        continue;
      }
      // A large component's size no longer matters.
      if (large_a) {
        put(u.parent[b], a);
      } else if (large_b) {
        put(u.parent[a], b);
      } else {
        const i32 from = sa > sb ? b : a, to = sa > sb ? a : b;
        if (sa + sb >= min_verts) put(u.root[to].state, u.root[to].state | Forest::kGrown);
        __atomic_store_n(&u.root[to].size, sa + sb, __ATOMIC_RELEASE);
        put(u.parent[from], to);
      }
    }
  }

  void join_top(const Edge* e, i64 n) {
    Forest& u = forest;
    for (i64 i = 0; i < n; ++i) {
      u.prefetch(e, i, n);
      const i32 a = u.find(e[i].a), b = u.find(e[i].b);
      if (a != b && (u.root[a].size < min_verts || u.root[b].size < min_verts)) u.join(a, b);
    }
  }

  // -------------------------------------------------------------------------------- results

  Partition run() {
    const i64 Z = num_zones, K = static_cast<i64>(epoch_end.size());
    // One member per zone (and a few for a mesh in one zone); the others go back to the pool once every edge is sorted.
    crew.release(std::max<i64>(Z, 4), [this] {
      std::vector<Edge> scratch;
      while (sort_one(scratch)) {
      }
    });
    zones = std::vector<Zone>(static_cast<size_t>(Z));
    for (i64 i = 0; i < Z; ++i) {
      zones[i].begin = part(i * parts_per_zone());
      zones[i].end = part((i + 1) * parts_per_zone());
      zones[i].kept = edges.data() + segment[i * K];
    }
    merge_pass();
    crew.rethrow_failure();  // a segment that could not be sorted: the pass over a single zone has just returned
    for (const Zone& z : zones)
      for (const i32 r : z.spanning)
        if (forest.parent[r] == r && forest.root[r].size < min_verts) forest.root[r].state |= Forest::kOpen;
    crew.run_sticky(Z, [&](i64 i) { join_zone(zones[i]); });
    if (Z > 1) for_deferred([&](const Edge* e, i64 n) { join_top(e, n); });
    number_leaves();
    crew.dismiss();
    return std::move(partition);
  }

  // Segments are numbered by the order of their first vertex: every chunk of vertices lists its roots in the order they
  // first appear in it (or more often: an entry per root that a small cache of the chunk's recent roots does not
  // hold); the lists, in chunk order, then number the roots.
  void number_leaves() {
    i32* p2l = partition.point_to_leaf.data();
    UninitVector<i32> leaf(static_cast<size_t>(N));  // per root (-1 until numbered)
    const i64 nc = std::max<i64>(1, std::min<i64>(4 * crew.members(), N >> 12));
    std::vector<std::vector<i32>> appear(static_cast<size_t>(nc));
    crew.run(nc, [&](i64 ch) {
      i32 recent[64];
      std::fill(recent, recent + 64, -1);
      std::vector<i32> list;
      for (i64 v = N * ch / nc, end = N * (ch + 1) / nc; v < end; ++v) {
        const i32 r = forest.root_of(order.place[v]);
        p2l[v] = r;
        leaf[v] = -1;
        if (recent[r & 63] != r) {
          recent[r & 63] = r;
          list.push_back(r);
        }
      }
      appear[ch] = std::move(list);
    });
    for (const std::vector<i32>& list : appear)
      for (const i32 r : list)
        if (leaf[r] < 0) leaf[r] = partition.num_leaves++;
    crew.run(nc, [&](i64 ch) {
      for (i64 v = N * ch / nc, end = N * (ch + 1) / nc; v < end; ++v) p2l[v] = leaf[p2l[v]];
    });
  }

  // On the pool, not the crew: it may run during run().
  UninitVector<i32> mesh_edges() {
    const i64 nc = std::max<i64>(1, std::min<i64>(4 * pool_workers(pool), N >> 14));
    const auto chunk = [this, nc](i64 ch) { return N * ch / nc; };
    std::vector<i64> start(static_cast<size_t>(nc) + 1, 0);
    parallel_for(pool, 0, nc, 1, [&](i64 c0, i64 c1) {
      for (i64 ch = c0; ch < c1; ++ch) {
        i64 sum = 0;
        for (i64 v = chunk(ch); v < chunk(ch + 1); ++v) sum += num_neighbours[v];
        start[ch + 1] = sum;
      }
    });
    for (i64 ch = 0; ch < nc; ++ch) start[ch + 1] += start[ch];
    UninitVector<i32>& first = num_neighbours;  // becomes the index of each vertex's first edge (below 3F: int32)
    parallel_for(pool, 0, nc, 1, [&](i64 c0, i64 c1) {
      for (i64 ch = c0; ch < c1; ++ch) {
        i64 sum = start[ch];
        for (i64 v = chunk(ch); v < chunk(ch + 1); ++v) {
          const i32 count = num_neighbours[v];
          first[v] = static_cast<i32>(sum);
          sum += count;
        }
      }
    });
    UninitVector<i32> out(static_cast<size_t>(2 * start[nc]));
    parallel_for(pool, 0, num_parts, 1, [&](i64 p0, i64 p1) {
      for (i64 p = p0; p < p1; ++p) {
        const i32* b = neighbours[p].data();
        for (i64 x = part(p); x < part(p + 1); ++x) {
          const i32 v = order.vertex[x];
          const i64 end = v + 1 < N ? first[v + 1] : start[nc];
          for (i64 e = first[v]; e < end; ++e) {
            out[2 * e] = v;
            out[2 * e + 1] = *b++;
          }
        }
        std::vector<i32>().swap(neighbours[p]);
      }
    });
    return out;
  }
};

MeshSegmenter::MeshSegmenter(const Mesh& mesh, f32 kthresh, i32 min_verts, ThreadPool* pool)
    : impl_(std::make_unique<Impl>(mesh, kthresh, min_verts, pool)) {}
MeshSegmenter::~MeshSegmenter() = default;
UninitVector<f32> MeshSegmenter::normals() { return std::move(impl_->normals); }
UninitVector<i32> MeshSegmenter::edges() { return impl_->mesh_edges(); }
void MeshSegmenter::dismiss() { impl_->crew.dismiss(); }
const UninitVector<i32>& MeshSegmenter::order() const { return impl_->order.vertex; }
Partition MeshSegmenter::run() { return impl_->run(); }

}  // namespace ov3d
