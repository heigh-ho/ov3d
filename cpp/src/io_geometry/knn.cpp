// The leaf adjacency of the vertices' KNN graph (VertexKnn, see geometry.hpp).
//
// The neighbours of a vertex are the k - 1 others with the smallest (d2, index), where d2 = (dx*dx + dy*dy) + dz*dz in
// float64 from the float32 coordinates. That set is unique, so neither the tree's shape nor the thread count can change
// the result.
//
// Few vertices have a neighbour in another leaf (superpoint) at all, and most of those only confirm a pair of leaves
// that is known already. So the graph itself is never made; the work is split between
//   * a survey before the leaves are known: the points are put in blocks of 16 near ones, and every point gets an upper
//     bound on the distance to its last neighbour, from its own block, and the list of the blocks within it;
//   * leaf_adjacency: the points that have one of another leaf within their bound, with a pair of leaves not found yet
//     by the same task (so the pairs found are the same whatever the others do, up to repetitions), are looked at
//     closely: first whether k - 1 points are nearer than the nearest such point, and if not, by an exact search.
// The survey, and all the tests before the exact search, are made in float32, on the safe side (see kRaise).
//
// Blocks: the points are permuted as records {x, y, z, vertex}. Blocks of 16 consecutive records are the lowest nodes of
// a tree; node i of level l covers the blocks [i * 2^l, (i + 1) * 2^l) and has the bounding box of their points. The
// records start in the given spatial order; inside every part (kPartLevels levels of nodes) they are then split like a
// kd-tree's: a node's records around their median (or rather, where its children meet) on the widest axis of the
// node's box. The parts are built in parallel, and the nodes above them follow the spatial order.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "internal.hpp"
#include "ov3d/geometry.hpp"
#include "ov3d/graph.hpp"

namespace ov3d {
namespace geometry_detail {
namespace {

constexpr i64 kBlock = 16;
constexpr int kPartLevels = 9;   // 2^9 blocks, 8192 points: in a core's cache
constexpr int kGroupLevel = 3;   // the blocks near 2^3 blocks are looked for together
constexpr i64 kUnit = 256;       // blocks surveyed, and later searched, by one task
constexpr i64 kMostNear = 128;   // blocks near a block: the points of one with more are searched at once

struct Box {
  f32 lo[3], hi[3];
};

Box unite(const Box& a, const Box& b) {
  Box box;
  for (int k = 0; k < 3; ++k) {
    box.lo[k] = std::min(a.lo[k], b.lo[k]);
    box.hi[k] = std::max(a.hi[k], b.hi[k]);
  }
  return box;
}

// The squared distance between two boxes (0 if they meet).
inline f64 gap2(const Box& a, const Box& b) {
  f64 g[3];
  for (int i = 0; i < 3; ++i)
    g[i] = std::max({0.0, static_cast<f64>(a.lo[i]) - b.hi[i], static_cast<f64>(b.lo[i]) - a.hi[i]});
  return g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
}
// The squared length of its diagonal.
inline f64 diagonal2(const Box& a) {
  f64 e[3];
  for (int i = 0; i < 3; ++i) e[i] = static_cast<f64>(a.hi[i]) - a.lo[i];
  return e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
}

// ---------------------------------------------------------------------------------- vectors

// Vectors of 16 and 8 lanes (GCC's and Clang's: made of smaller ones where the CPU has none of 64 bytes), passed by
// reference (how they are passed by value depends on the CPU's).
typedef f32 F16 __attribute__((vector_size(64)));
typedef i32 I16 __attribute__((vector_size(64)));
typedef f64 D8 __attribute__((vector_size(64)));
typedef f32 F8 __attribute__((vector_size(32)));

inline void fill(F16& v, f32 x) { v = F16{} + x; }
template <class V, class T>
void load(V& v, const T* from) {
  std::memcpy(&v, from, sizeof(v));
}
// a = the smaller ones, b = the larger ones of a and b, lane by lane.
inline void order(F16& a, F16& b) {
#if defined(__AVX512F__)
  __m512 &x = reinterpret_cast<__m512&>(a), &y = reinterpret_cast<__m512&>(b);
  const __m512 least = _mm512_min_ps(x, y);
  y = _mm512_max_ps(x, y);
  x = least;
#else
  const F16 x = a, y = b;
  a = x < y ? x : y;
  b = x < y ? y : x;
#endif
}
inline void raise_to(F16& a, const F16& b) {  // a = max(a, b)
#if defined(__AVX512F__)
  reinterpret_cast<__m512&>(a) = _mm512_max_ps(reinterpret_cast<__m512&>(a), reinterpret_cast<const __m512&>(b));
#else
  a = a > b ? a : b;
#endif
}
// The lanes with a <= b, and with a == b, as bits.
inline u32 at_most(const F16& a, const F16& b) {
#if defined(__AVX512F__)
  return _mm512_cmp_ps_mask(reinterpret_cast<const __m512&>(a), reinterpret_cast<const __m512&>(b), _CMP_LE_OQ);
#else
  u32 out = 0;
  for (int l = 0; l < 16; ++l) out |= static_cast<u32>(a[l] <= b[l]) << l;
  return out;
#endif
}
inline u32 at_most(const D8& a, f64 b) {
#if defined(__AVX512F__)
  return _mm512_cmp_pd_mask(reinterpret_cast<const __m512d&>(a), _mm512_set1_pd(b), _CMP_LE_OQ);
#else
  u32 out = 0;
  for (int l = 0; l < 8; ++l) out |= static_cast<u32>(a[l] <= b) << l;
  return out;
#endif
}
inline u32 equal(const I16& a, i32 b) {
#if defined(__AVX512F__)
  return _mm512_cmpeq_epi32_mask(reinterpret_cast<const __m512i&>(a), _mm512_set1_epi32(b));
#else
  u32 out = 0;
  for (int l = 0; l < 16; ++l) out |= static_cast<u32>(a[l] == b) << l;
  return out;
#endif
}

// The boxes [lo, hi], lane by lane, with ``gap`` (squared) or less to the boxes [other_lo, other_hi].
inline u32 near(const F16* lo, const F16* hi, const F16* other_lo, const F16* other_hi, const F16& gap) {
  F16 sum = {};
  for (int i = 0; i < 3; ++i) {
    F16 g = other_lo[i] - hi[i];
    raise_to(g, lo[i] - other_hi[i]);
    raise_to(g, F16{});
    sum += g * g;
  }
  return at_most(sum, gap);
}

// ---------------------------------------------------------------------------------- the tree

struct Rec {
  f32 c[3];
  i32 idx;
};

Box bounds(const Rec* recs, i64 n) {
  Box box;
  for (int k = 0; k < 3; ++k) box.lo[k] = box.hi[k] = recs[0].c[k];
  for (i64 i = 1; i < n; ++i)
    for (int k = 0; k < 3; ++k) {
      box.lo[k] = std::min(box.lo[k], recs[i].c[k]);
      box.hi[k] = std::max(box.hi[k], recs[i].c[k]);
    }
  return box;
}

// Orders the n records of a node of ``level`` (its children's records apart, recursively).
void split(Rec* recs, i64 n, int level) {
  const i64 half = kBlock << (level - 1);  // of the left child
  if (n > half) {
    const Box box = bounds(recs, n);
    int d = 0;
    for (int k = 1; k < 3; ++k)
      if (static_cast<f64>(box.hi[k]) - box.lo[k] > static_cast<f64>(box.hi[d]) - box.lo[d]) d = k;
    std::nth_element(recs, recs + half, recs + n, [d](const Rec& x, const Rec& y) { return x.c[d] < y.c[d]; });
  }
  if (level == 1) return;
  split(recs, std::min(n, half), level - 1);
  if (n > half) split(recs + half, n - half, level - 1);
}

struct Tree {
  const i64 n;
  const i64 num_blocks = (n + kBlock - 1) / kBlock;
  UninitVector<f32> points[3];  // [num_blocks * 16] x, y, z in tree order (zeros after the last point)
  UninitVector<i32> index;      // [n] their vertices
  std::vector<std::vector<Box>> boxes;  // [level][node]: level 0 the blocks, the last level one node
  std::vector<f32> lo[3], hi[3];  // the blocks' boxes again; up to a multiple of 8 blocks, of boxes near none

  i32 block_size(i64 block) const { return static_cast<i32>(std::min(kBlock, n - block * kBlock)); }
  u32 lanes(i64 block) const { return (u32{1} << block_size(block)) - 1; }
  int top() const { return static_cast<int>(boxes.size()) - 1; }

  Tree(const f32* vertices, i64 num_vertices, const i32* vertex_order, ThreadPool* pool) : n(num_vertices) {
    const i64 num_parts = (num_blocks + (i64{1} << kPartLevels) - 1) >> kPartLevels;
    for (i64 nodes = num_blocks;; nodes = (nodes + 1) / 2) {
      boxes.emplace_back(static_cast<size_t>(nodes));
      if (nodes == 1) break;
    }
    for (int c = 0; c < 3; ++c) {
      points[c].resize(static_cast<size_t>(num_blocks * kBlock));
      lo[c].assign(static_cast<size_t>((num_blocks + 7) / 8 * 8), std::numeric_limits<f32>::infinity());
      hi[c].assign(lo[c].size(), -std::numeric_limits<f32>::infinity());
    }
    index.resize(static_cast<size_t>(n));
    const int levels = std::min(kPartLevels, top());
    parallel_for(pool, 0, num_parts, 1, [&](i64 p0, i64 p1) {
      UninitVector<Rec> recs(static_cast<size_t>(kBlock << kPartLevels));
      for (i64 p = p0; p < p1; ++p) {
        const i64 begin = p * (kBlock << kPartLevels), end = std::min(n, begin + (kBlock << kPartLevels));
        for (i64 i = begin; i < end; ++i) {
          const i32 v = vertex_order[i];
          const f32* c = vertices + 3 * static_cast<i64>(v);
          recs[i - begin] = {{c[0], c[1], c[2]}, v};
        }
        if (levels > 0) split(recs.data(), end - begin, levels);
        for (i64 i = begin; i < end; ++i) {
          for (int c = 0; c < 3; ++c) points[c][i] = recs[i - begin].c[c];
          index[i] = recs[i - begin].idx;
        }
        for (i64 i = end; i % kBlock != 0; ++i)
          for (auto& c : points) c[i] = 0.0f;
        for (i64 b = begin / kBlock; b * kBlock < end; ++b) {
          boxes[0][b] = bounds(recs.data() + (b * kBlock - begin), block_size(b));
          for (int c = 0; c < 3; ++c) {
            lo[c][b] = boxes[0][b].lo[c];
            hi[c][b] = boxes[0][b].hi[c];
          }
        }
        for (int level = 1; level <= levels; ++level)
          unite_children(level, p << (kPartLevels - level), (p + 1) << (kPartLevels - level));
      }
    });
    for (int level = levels + 1; level <= top(); ++level) unite_children(level, 0, static_cast<i64>(boxes[level].size()));
  }

  void unite_children(int level, i64 first, i64 last) {
    const std::vector<Box>& children = boxes[level - 1];
    const i64 count = static_cast<i64>(children.size());
    for (i64 i = first; i < std::min<i64>(last, static_cast<i64>(boxes[level].size())); ++i)
      boxes[level][i] = 2 * i + 1 < count ? unite(children[2 * i], children[2 * i + 1]) : children[2 * i];
  }
};

// The exact search for one point's neighbours: begin, then scan every other block that may hold one (or ``all``).
struct Search {
  struct Candidate {
    f64 d2;
    i32 at;  // in tree order
  };
  const Tree& tree;
  const i32 k;
  f64 q[3] = {}, bound = 0.0;
  i32 self = 0, count = 0;
  std::vector<Candidate> row;  // itself, then the others found by (squared distance, vertex), all within the bound

  Search(const Tree& t, i32 k_) : tree(t), k(k_), row(static_cast<size_t>(k_)) {}

  // ``most``: no less than the squared distance to the last neighbour.
  void begin(i64 at, f64 most) {
    self = static_cast<i32>(at);
    for (int i = 0; i < 3; ++i) q[i] = tree.points[i][at];
    bound = most;
    count = 1;
    scan(at / kBlock);
  }

  bool before(f64 d2, i32 at, const Candidate& c) const {
    return d2 < c.d2 || (d2 == c.d2 && tree.index[at] < tree.index[c.at]);
  }

  void scan(i64 block) {
    const i32 first = static_cast<i32>(block * kBlock);
    D8 d2s[2];
    u32 m = 0;
    for (int h = 0; h < 2; ++h) {
      D8 d[3];
      for (int i = 0; i < 3; ++i) {
        F8 x;
        load(x, tree.points[i].data() + first + 8 * h);
        d[i] = __builtin_convertvector(x, D8) - q[i];
      }
      d2s[h] = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      m |= at_most(d2s[h], bound) << (8 * h);
    }
    m &= tree.lanes(block);
    if (block == self / kBlock) m &= ~(u32{1} << (self - first));
    for (; m != 0; m &= m - 1) {
      const i32 l = __builtin_ctz(m), at = first + l;
      const f64 d2 = d2s[l >> 3][l & 7];
      if (count == k && !before(d2, at, row[k - 1])) continue;
      i32 to = count < k ? count++ : k - 1;  // the slot to fill (the worst one is dropped when full)
      for (; to > 1 && before(d2, at, row[to - 1]); --to) row[to] = row[to - 1];
      row[to] = {d2, at};
      if (count == k) bound = std::min(bound, row[k - 1].d2);
    }
  }

  // The squared distance to a node's box. It is made of the same float64 operations as those to its points, so it never
  // exceeds any of them; skipping a node only when it exceeds the bound keeps the points that tie with the last one.
  f64 distance2(int level, i64 node) const {
    const Box& box = tree.boxes[level][node];
    f64 g[3];
    for (int i = 0; i < 3; ++i) g[i] = std::max({0.0, box.lo[i] - q[i], q[i] - box.hi[i]});
    return g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
  }

  // Scans all the blocks that may hold a neighbour.
  void all() {
    i64 node = self / kBlock;
    for (int level = 0; level < tree.top(); ++level, node >>= 1)
      if ((node ^ 1) < static_cast<i64>(tree.boxes[level].size())) descend(level, node ^ 1, distance2(level, node ^ 1));
  }
  void descend(int level, i64 node, f64 d2) {
    if (d2 > bound) return;
    if (level == 0) return scan(node);
    const i64 left = 2 * node, right = left + 1;
    const f64 d2_left = distance2(level - 1, left);
    if (right == static_cast<i64>(tree.boxes[level - 1].size())) return descend(level - 1, left, d2_left);
    const f64 d2_right = distance2(level - 1, right);
    const bool swap = d2_right < d2_left;
    descend(level - 1, swap ? right : left, swap ? d2_right : d2_left);
    descend(level - 1, swap ? left : right, swap ? d2_left : d2_right);
  }
};

// ---------------------------------------------------------------------------------- the survey

// The bounds are squared distances in float32, raised so far that every point whose squared distance is no more than the
// exact one passes ``x <= bound`` for x the squared distance to it, or to a box around it, in float32 too: the rounding
// errors of both sides are below 2^-20 of them, or below 1e-37 where squares underflow. Likewise, a point with
// raised x <= y is nearer than the one at y, exactly.
constexpr f32 kRaise = 1.0f + 0x1p-19f, kAbove = 1e-36f;

// What the survey found for kUnit consecutive blocks.
struct Unit {
  // The blocks within the bounds of the i-th block's points: near[first[i] .. first[i + 1]), and which of the points
  // those are.
  std::vector<i32> first, near;
  std::vector<std::uint16_t> reach;
  // Points of blocks that have none (they have too many) with their neighbours: k places in tree order each.
  std::vector<i32> rows;
};

// A sorting network for 16 values (Batcher's odd-even merge sort), of which only the output ``rank`` matters.
std::vector<std::pair<int, int>> selection_network(int rank) {
  std::vector<std::pair<int, int>> steps;
  for (int size = 1; size < 16; size *= 2)
    for (int step = size; step >= 1; step /= 2)
      for (int from = step % size; from + step < 16; from += 2 * step)
        for (int i = from; i < std::min(from + step, 16 - step); ++i)
          if (i / (2 * size) == (i + step) / (2 * size)) steps.emplace_back(i, i + step);
  bool needed[16] = {};
  needed[rank] = true;
  std::vector<std::pair<int, int>> out;
  for (size_t i = steps.size(); i-- > 0;) {
    const auto [a, b] = steps[i];
    if (!needed[a] && !needed[b]) continue;
    needed[a] = needed[b] = true;
    out.push_back(steps[i]);
  }
  std::reverse(out.begin(), out.end());
  return out;
}

struct Surveyor {
  const Tree& tree;
  const i32 k;
  f32* const bound;  // [point] (the Survey's)
  Unit& out;
  const std::vector<std::pair<int, int>>& network;
  Search search;
  std::vector<i32> nodes;  // of level kGroupLevel, near the group

  Surveyor(const Tree& t, i32 k_, f32* bounds, const std::vector<std::pair<int, int>>& steps, Unit& unit)
      : tree(t), k(k_), bound(bounds), out(unit), network(steps), search(t, k_) {}

  // The bounds of a block's points from the block alone: the k-th smallest of the squared distances from a point to all
  // of them (there are k). Returns the largest bound.
  f32 find_bounds(i64 block) {
    const i64 first = block * kBlock;
    F16 q[3], d2[16];
    for (int i = 0; i < 3; ++i) load(q[i], tree.points[i].data() + first);
    const i32 n = tree.block_size(block);
    for (i32 p = 0; p < 16; ++p) {
      if (p >= n) {
        fill(d2[p], std::numeric_limits<f32>::infinity());
        continue;
      }
      const F16 x = q[0] - q[0][p], y = q[1] - q[1][p], z = q[2] - q[2][p];
      d2[p] = x * x + y * y + z * z;
    }
    for (const auto& [a, b] : network) order(d2[a], d2[b]);
    const F16 raised = d2[k - 1] * kRaise + kAbove;
    std::memcpy(bound + first, &raised, sizeof(raised));
    return *std::max_element(bound + first, bound + first + n);
  }

  // Lists the nodes of level ``to`` within ``radius2`` of a box.
  void list(const Box& box, f64 radius2, int to, int level, i64 node) {
    if (gap2(box, tree.boxes[level][node]) > radius2) return;
    if (level == to) {
      nodes.push_back(static_cast<i32>(node));
      return;
    }
    list(box, radius2, to, level - 1, 2 * node);
    if (2 * node + 1 < static_cast<i64>(tree.boxes[level - 1].size())) list(box, radius2, to, level - 1, 2 * node + 1);
  }

  // Lists the blocks of the nodes near a block; false if there are too many.
  bool list_near(i64 block, f32 radius2) {
    static_assert(kGroupLevel == 3, "two nodes' blocks make 16 lanes");
    const size_t before = out.near.size();
    const i64 first = block * kBlock;
    const u32 lanes = tree.lanes(block);
    F16 q[3], bounds, lo[3], hi[3], most;
    load(bounds, bound + first);
    fill(most, radius2);
    for (int i = 0; i < 3; ++i) {
      load(q[i], tree.points[i].data() + first);
      fill(lo[i], tree.lo[i][block]);
      fill(hi[i], tree.hi[i][block]);
    }
    for (size_t i = 0; i < nodes.size(); i += 2) {
      const bool two = i + 1 < nodes.size();
      const i64 from[2] = {8 * static_cast<i64>(nodes[i]), 8 * static_cast<i64>(nodes[two ? i + 1 : i])};
      F16 other_lo[3], other_hi[3];
      for (int c = 0; c < 3; ++c)
        for (int h = 0; h < 2; ++h) {
          std::memcpy(reinterpret_cast<char*>(&other_lo[c]) + 32 * h, tree.lo[c].data() + from[h], 32);
          std::memcpy(reinterpret_cast<char*>(&other_hi[c]) + 32 * h, tree.hi[c].data() + from[h], 32);
        }
      for (u32 m = geometry_detail::near(lo, hi, other_lo, other_hi, most) & (two ? 0xffffu : 0xffu); m != 0; m &= m - 1) {
        const i32 l = __builtin_ctz(m), other = static_cast<i32>(from[l >> 3]) + (l & 7);
        F16 one_lo[3], one_hi[3];
        for (int c = 0; c < 3; ++c) {
          fill(one_lo[c], tree.lo[c][other]);
          fill(one_hi[c], tree.hi[c][other]);
        }
        const u32 reach = geometry_detail::near(q, q, one_lo, one_hi, bounds) & lanes;
        if (reach == 0) continue;
        out.near.push_back(other);
        out.reach.push_back(static_cast<std::uint16_t>(reach));
      }
      if (out.near.size() - before > static_cast<size_t>(kMostNear)) {
        out.near.resize(before);
        out.reach.resize(before);
        return false;
      }
    }
    return true;
  }

  // Finds the neighbours of the block's points.
  void find_rows(i64 block, bool bounded) {
    for (i64 at = block * kBlock, end = at + tree.block_size(block); at < end; ++at) {
      search.begin(at, bounded ? bound[at] : std::numeric_limits<f64>::infinity());
      search.all();
      out.rows.push_back(search.self);
      for (i32 i = 1; i < k; ++i) out.rows.push_back(search.row[i].at);
    }
  }

  // The blocks [begin, end) of the unit.
  void run(i64 begin, i64 end) {
    out.first.push_back(0);
    const i64 count = i64{1} << kGroupLevel;
    for (i64 b = begin; b < end; b += count) group(b, std::min(end, b + count));
  }

  void group(i64 first, i64 last) {
    // A few blocks hold points of several places far apart, what was left over there: they are not looked at together.
    f64 size[i64{1} << kGroupLevel], sizes[i64{1} << kGroupLevel];
    for (i64 b = first; b < last; ++b) size[b - first] = sizes[b - first] = diagonal2(tree.boxes[0][b]);
    std::nth_element(sizes, sizes + (last - first) / 2, sizes + (last - first));
    const f64 most = 16.0 * sizes[(last - first) / 2];
    f32 radius2[i64{1} << kGroupLevel], largest = 0.0f;
    Box box = {};
    bool any = false;
    for (i64 b = first; b < last; ++b) {
      radius2[b - first] = -1.0f;  // to be searched at once
      if (k > tree.block_size(b)) continue;
      const f32 r = find_bounds(b);
      // Nor are blocks whose points lie so far apart that a bound overflows float32: every float32 test would pass.
      if (size[b - first] > most || r == std::numeric_limits<f32>::infinity()) continue;
      radius2[b - first] = r;
      largest = std::max(largest, r);
      box = any ? unite(box, tree.boxes[0][b]) : tree.boxes[0][b];
      any = true;
    }
    nodes.clear();
    if (any) list(box, largest, std::min(kGroupLevel, tree.top()), tree.top(), 0);
    for (i64 b = first; b < last; ++b) {
      const f32 r = radius2[b - first];
      if (r < 0.0f || !list_near(b, r)) find_rows(b, k <= tree.block_size(b));
      out.first.push_back(static_cast<i32>(out.near.size()));
    }
  }
};

// ---------------------------------------------------------------------------------- the pairs of leaves

// The leaves of the points of a block, if they are few.
struct LeafSet {
  static constexpr i32 kMost = 4;
  i32 n = 0;  // 0: more than kMost
  i32 leaf[kMost];
  // Adds a leaf to the set of at least one; false if there are too many.
  bool insert(i32 l) {
    for (i32 i = 0; i < n; ++i)
      if (leaf[i] == l) return true;
    if (n == kMost) return n = 0, false;
    leaf[n++] = l;
    return true;
  }
};

// Finds the pairs of leaves that neighbours make, for one unit.
struct Pairing {
  const Tree& tree;
  const i32 k;
  const f32* const bound;               // [point]
  const i32* const leaf;                // [point] (-1 after the last one)
  const std::vector<LeafSet>& leaves;   // [block]
  std::vector<u64> pairs;               // found: smaller leaf << 32 | larger leaf, may repeat
  Search search;

  static constexpr f32 kNone = std::numeric_limits<f32>::infinity();
  static constexpr int kKnownBits = 10;
  std::vector<u64> known = std::vector<u64>(size_t{1} << kKnownBits, ~u64{0});  // direct-mapped: some pairs found
  std::vector<i32> open;  // the entries of the block's list that may make a new pair

  Pairing(const Tree& t, i32 k_, const f32* bounds, const i32* leaf_of_point, const std::vector<LeafSet>& sets)
      : tree(t), k(k_), bound(bounds), leaf(leaf_of_point), leaves(sets), search(t, k_) {}

  static u64 key(i32 x, i32 y) {
    return static_cast<u64>(static_cast<u32>(std::min(x, y))) << 32 | static_cast<u32>(std::max(x, y));
  }
  u64& slot(u64 pair) { return known[(pair * 0x9E3779B97F4A7C15ull) >> (64 - kKnownBits)]; }
  // Whether points of the two leaves (or of any leaves of the two sets) as neighbours add no pair.
  bool settled(i32 x, i32 y) {
    if (x == y) return true;
    const u64 pair = key(x, y);
    return slot(pair) == pair;
  }
  bool settled(const LeafSet& a, const LeafSet& b) {
    if (a.n == 0 || b.n == 0) return false;
    for (i32 i = 0; i < a.n; ++i)
      for (i32 j = 0; j < b.n; ++j)
        if (!settled(a.leaf[i], b.leaf[j])) return false;
    return true;
  }
  void add(i32 x, i32 y) {
    if (x == y) return;
    const u64 pair = key(x, y);
    if (slot(pair) == pair) return;
    slot(pair) = pair;
    pairs.push_back(pair);
  }

  // The points of a block.
  struct Points {
    F16 x, y, z;
    I16 leaf;
    u32 lanes;
    const LeafSet* leaves;
  };
  void load_points(i64 block, Points& p) const {
    const i64 first = block * kBlock;
    load(p.x, tree.points[0].data() + first);
    load(p.y, tree.points[1].data() + first);
    load(p.z, tree.points[2].data() + first);
    load(p.leaf, leaf + first);
    p.lanes = tree.lanes(block);
    p.leaves = &leaves[block];
  }
  // The squared distances from the point at ``at`` to them.
  void distances(i64 at, const Points& p, F16& d2) const {
    const F16 x = p.x - tree.points[0][at], y = p.y - tree.points[1][at], z = p.z - tree.points[2][at];
    d2 = x * x + y * y + z * z;
  }
  // The distance (squared) from the point at ``at`` to the nearest of those within its bound that would make a new
  // pair, if it is below ``nearest``.
  void look(i64 at, const Points& p, f32& nearest) {
    const i32 x = leaf[at];
    F16 d2, most;
    fill(most, bound[at]);
    distances(at, p, d2);
    u32 m = at_most(d2, most) & ~equal(p.leaf, x) & p.lanes;
    if (m == 0 || settled(LeafSet{1, {x}}, *p.leaves)) return;
    for (; m != 0; m &= m - 1) {
      const i32 l = __builtin_ctz(m);
      if (d2[l] < nearest && !settled(x, p.leaf[l])) nearest = d2[l];
    }
  }

  // The points of a block; its list are the entries [first, last) of the unit's.
  void check(const Unit& unit, i32 first, i32 last, i64 block) {
    const LeafSet& ours = leaves[block];
    open.clear();
    for (i32 e = first; e < last; ++e)
      if (!settled(ours, leaves[unit.near[e]])) open.push_back(e);
    if (open.empty()) return;
    const i64 begin = block * kBlock;
    f32 nearest[16];
    std::fill(nearest, nearest + 16, kNone);
    Points p;
    for (const i32 e : open) {
      load_points(unit.near[e], p);
      for (u32 m = unit.reach[e]; m != 0; m &= m - 1) look(begin + __builtin_ctz(m), p, nearest[__builtin_ctz(m)]);
    }
    const size_t before = pairs.size();
    for (i32 j = 0; j < 16; ++j) {
      if (nearest[j] == kNone) continue;
      if (pairs.size() != before) {  // again: one that would have made a new pair may not any more
        nearest[j] = kNone;
        for (const i32 e : open)
          if (unit.reach[e] >> j & 1) {
            load_points(unit.near[e], p);
            look(begin + j, p, nearest[j]);
          }
        if (nearest[j] == kNone) continue;
      }
      if (!surrounded(unit, first, last, begin + j, nearest[j])) find(unit, first, last, begin + j);
    }
  }

  // Whether k - 1 others are nearer to the point at ``at`` than ``nearest``: the point there is not a neighbour then,
  // and neither is any farther one.
  bool surrounded(const Unit& unit, i32 first, i32 last, i64 at, f32 nearest) const {
    const i64 block = at / kBlock;
    const i32 j = static_cast<i32>(at % kBlock);
    F16 d2, most;
    fill(most, nearest);
    Points p;
    const auto nearer = [&](i64 other) {
      load_points(other, p);
      distances(at, p, d2);
      const F16 raised = d2 * kRaise + kAbove;
      return __builtin_popcount(at_most(raised, most) & p.lanes & ~(other == block ? u32{1} << j : 0u));
    };
    i32 count = nearer(block);
    for (i32 e = first; e < last && count < k - 1; ++e)
      if ((unit.reach[e] >> j & 1) && unit.near[e] != block) count += nearer(unit.near[e]);
    return count >= k - 1;
  }

  // Finds the neighbours of the point at ``at``, and adds their pairs.
  void find(const Unit& unit, i32 first, i32 last, i64 at) {
    search.begin(at, bound[at]);
    for (i32 e = first; e < last; ++e) {
      const i64 other = unit.near[e];
      if ((unit.reach[e] >> (at % kBlock) & 1) && other != at / kBlock && search.distance2(0, other) <= search.bound)
        search.scan(other);
    }
    for (i32 i = 1; i < k; ++i) add(leaf[at], leaf[search.row[i].at]);
  }

  void run(const Unit& unit, i64 first_block) {
    for (size_t i = 0; i + 1 < unit.first.size(); ++i)
      check(unit, unit.first[i], unit.first[i + 1], first_block + static_cast<i64>(i));
    for (size_t r = 0; r < unit.rows.size(); r += static_cast<size_t>(k))
      for (i32 i = 1; i < k; ++i) add(leaf[unit.rows[r]], leaf[unit.rows[r + static_cast<size_t>(i)]]);
  }
};

void check_sizes(i64 n, i32 k) {
  if (n < 1 || n > std::numeric_limits<i32>::max() - kBlock) throw ValueError("VertexKnn: unsupported number of points");
  if (k < 2) throw ValueError("k must be at least 2 (a vertex and its k - 1 nearest neighbours)");
  if (k > n) throw ValueError("k = " + std::to_string(k) + " exceeds the number of points (" + std::to_string(n) + ")");
}

}  // namespace
}  // namespace geometry_detail

using namespace geometry_detail;

struct VertexKnn::Impl {
  const i32 k;
  const Tree tree;
  UninitVector<f32> bound;  // [point] see kRaise; only of those in blocks of k points
  std::vector<Unit> units;

  Impl(const f32* vertices, i64 n, const i32* order, i32 k_, ThreadPool* pool) : k(k_), tree(vertices, n, order, pool) {
    bound.resize(tree.points[0].size());
    const std::vector<std::pair<int, int>> network =
        k <= kBlock ? selection_network(k - 1) : std::vector<std::pair<int, int>>();
    units.resize(static_cast<size_t>((tree.num_blocks + kUnit - 1) / kUnit));
    parallel_for(pool, 0, static_cast<i64>(units.size()), 1, [&](i64 u0, i64 u1) {
      for (i64 u = u0; u < u1; ++u) {
        Unit unit;
        Surveyor(tree, k, bound.data(), network, unit).run(u * kUnit, std::min(tree.num_blocks, (u + 1) * kUnit));
        units[u] = std::move(unit);
      }
    });
  }

  CsrPattern leaf_adjacency(const i32* point_to_leaf, i32 num_leaves, ThreadPool* pool) const {
    UninitVector<i32> leaf(static_cast<size_t>(tree.num_blocks * kBlock));  // [point]
    std::vector<LeafSet> leaves(static_cast<size_t>(tree.num_blocks));
    parallel_for(pool, 0, tree.num_blocks, grain_for(pool, tree.num_blocks, 512), [&](i64 b0, i64 b1) {
      for (i64 b = b0; b < b1; ++b) {
        const i64 begin = b * kBlock, end = begin + tree.block_size(b);
        for (i64 i = begin; i < end; ++i) leaf[i] = point_to_leaf[tree.index[i]];
        std::fill(leaf.begin() + end, leaf.begin() + begin + kBlock, -1);
        LeafSet set{1, {leaf[begin]}};
        for (i64 i = begin + 1; i < end; ++i)
          if (leaf[i] != leaf[i - 1] && !set.insert(leaf[i])) break;
        leaves[b] = set;
      }
    });
    std::vector<std::vector<u64>> pairs(units.size());
    parallel_for(pool, 0, static_cast<i64>(units.size()), 1, [&](i64 u0, i64 u1) {
      for (i64 u = u0; u < u1; ++u) {
        Pairing pairing(tree, k, bound.data(), leaf.data(), leaves);
        pairing.run(units[u], u * kUnit);
        pairs[u] = std::move(pairing.pairs);
      }
    });
    return leaf_pattern(num_leaves, std::move(pairs), pool);
  }
};

VertexKnn::VertexKnn(const f32* vertices, i64 num_vertices, const i32* order, i32 k, ThreadPool* pool) {
  check_sizes(num_vertices, k);
  impl_ = std::make_unique<const Impl>(vertices, num_vertices, order, k, pool);
}
VertexKnn::~VertexKnn() = default;
CsrPattern VertexKnn::leaf_adjacency(const i32* point_to_leaf, i32 num_leaves, ThreadPool* pool) const {
  return impl_->leaf_adjacency(point_to_leaf, num_leaves, pool);
}

}  // namespace ov3d
