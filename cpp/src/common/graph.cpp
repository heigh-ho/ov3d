#include "ov3d/graph.hpp"

#include <algorithm>
#include <type_traits>
#include <utility>

#include "ov3d/parallel.hpp"

namespace ov3d {
namespace {

// Each chunk of the items (edges) collects the undirected pairs of distinct leaves (min << 32 | max) they connect,
// sorted and unique, with how often each occurred, and optionally summed edge weights, so the merged matrix does not
// depend on the pool. Leaf ids outside [0, num_leaves) of such pairs are flagged; ``visit`` stops at the first invalid
// item of its range and returns an error code (0: none).
struct ChunkPairs {
  std::vector<std::vector<u64>> keys;     // [chunk] sorted unique pairs (leaf_pattern: any)
  std::vector<std::vector<i64>> counts;   // [chunk] occurrences of each pair (not for a pattern)
  std::vector<std::vector<f64>> weights;  // [chunk] summed normal-agreement weights (optional)
  std::vector<u8> bad_leaf, error;        // [chunk]
};

template <bool kWeighted, class Visit>
ChunkPairs chunk_pairs(i64 n, i32 num_leaves, ThreadPool* pool, Visit&& visit) {
  constexpr i64 kChunk = i64{1} << 14;
  // Weighted sums use fixed chunk boundaries so floating-point reductions are bitwise independent of pool size.
  const i64 nb = kWeighted
                     ? std::max<i64>(1, (n + kChunk - 1) / kChunk)
                     : std::max<i64>(1, std::min<i64>(4 * pool_workers(pool), n / kChunk));
  ChunkPairs out;
  out.keys.resize(static_cast<size_t>(nb));
  out.counts.resize(static_cast<size_t>(nb));
  if constexpr (kWeighted) out.weights.resize(static_cast<size_t>(nb));
  out.bad_leaf.assign(static_cast<size_t>(nb), 0);
  out.error.assign(static_cast<size_t>(nb), 0);
  parallel_for(pool, 0, nb, 1, [&](i64 c0, i64 c1) {
    for (i64 c = c0; c < c1; ++c) {
      std::vector<u64>& keys = out.keys[c];
      std::vector<std::pair<u64, f64>> wkeys;
      u32 bad = 0;
      auto add = [&](i32 x, i32 y, f64 w = 0.0) {
        if (x == y) return;
        bad |= static_cast<u32>((x < 0) | (x >= num_leaves) | (y < 0) | (y >= num_leaves));
        const u32 lo = static_cast<u32>(std::min(x, y)), hi = static_cast<u32>(std::max(x, y));
        const u64 key = static_cast<u64>(lo) << 32 | hi;
        if constexpr (kWeighted) {
          wkeys.emplace_back(key, w);
        } else {
          keys.push_back(key);
        }
      };
      const i64 lo = kWeighted ? c * kChunk : n * c / nb;
      const i64 hi = kWeighted ? std::min(n, (c + 1) * kChunk) : n * (c + 1) / nb;
      out.error[c] = visit(lo, hi, add);
      out.bad_leaf[c] = bad != 0;
      if constexpr (kWeighted) {
        std::stable_sort(wkeys.begin(), wkeys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<i64>& counts = out.counts[c];
        std::vector<f64>& weights = out.weights[c];
        for (size_t i = 0; i < wkeys.size();) {
          f64 wsum = wkeys[i].second;
          size_t j = i + 1;
          while (j < wkeys.size() && wkeys[j].first == wkeys[i].first) wsum += wkeys[j++].second;
          keys.push_back(wkeys[i].first);
          counts.push_back(static_cast<i64>(j - i));
          weights.push_back(wsum);
          i = j;
        }
      } else {
        std::sort(keys.begin(), keys.end());
        std::vector<i64>& counts = out.counts[c];
        size_t unique = 0;
        for (size_t i = 0; i < keys.size();) {
          size_t j = i + 1;
          while (j < keys.size() && keys[j] == keys[i]) ++j;
          keys[unique++] = keys[i];
          counts.push_back(static_cast<i64>(j - i));
          i = j;
        }
        keys.resize(unique);
      }
    }
  });
  return out;
}

// The symmetric matrix of the chunks' pairs, every row sorted and unique: kCounted, entries (a, b) and (b, a) hold
// the pair's total count (and optionally summed weights into ``weights_out``); else the pattern.
template <bool kCounted>
std::conditional_t<kCounted, Csr<i64>, CsrPattern> merge_pairs(i32 num_leaves, const ChunkPairs& pairs,
                                                               ThreadPool* pool = nullptr,
                                                               std::vector<f64>* weights_out = nullptr) {
  if (num_leaves < 0) throw ValueError("num_leaves must be >= 0");
  for (const u8 b : pairs.bad_leaf)
    if (b) throw ValueError("leaf index out of range [0, num_leaves)");
  const bool weighted = kCounted && weights_out != nullptr && !pairs.weights.empty();
  struct CountEntry {
    i32 col;
    i64 count;
    f64 weight;
  };
  using Entry = std::conditional_t<kCounted, CountEntry, i32>;
  auto column = [](const Entry& e) {
    if constexpr (kCounted) {
      return e.col;
    } else {
      return e;
    }
  };
  std::conditional_t<kCounted, Csr<i64>, CsrPattern> out;
  out.rows = out.cols = num_leaves;
  std::vector<i64> start(static_cast<size_t>(num_leaves) + 1, 0);
  for (const auto& keys : pairs.keys)
    for (const u64 k : keys) {
      ++start[(k >> 32) + 1];
      ++start[(k & 0xffffffffu) + 1];
    }
  for (i32 r = 0; r < num_leaves; ++r) start[r + 1] += start[r];
  std::vector<Entry> cols(static_cast<size_t>(start[num_leaves]));
  std::vector<i64> fill(start.begin(), start.end() - 1);
  for (size_t c = 0; c < pairs.keys.size(); ++c)
    for (size_t i = 0; i < pairs.keys[c].size(); ++i) {
      const u64 k = pairs.keys[c][i];
      const i32 a = static_cast<i32>(k >> 32), b = static_cast<i32>(k & 0xffffffffu);
      if constexpr (kCounted) {
        const f64 w = weighted ? pairs.weights[c][i] : 0.0;
        cols[static_cast<size_t>(fill[a]++)] = {b, pairs.counts[c][i], w};
        cols[static_cast<size_t>(fill[b]++)] = {a, pairs.counts[c][i], w};
      } else {
        cols[static_cast<size_t>(fill[a]++)] = b;
        cols[static_cast<size_t>(fill[b]++)] = a;
      }
    }
  // Rows sorted by column; a pair several chunks found becomes one entry (its counts/weights added in chunk order).
  out.indptr.assign(static_cast<size_t>(num_leaves) + 1, 0);
  const i64 grain = std::max<i64>(128, static_cast<i64>(num_leaves) / std::max<i64>(1, 4 * pool_workers(pool)));
  parallel_for(pool, 0, num_leaves, grain, [&](i64 r0, i64 r1) {
    for (i64 r = r0; r < r1; ++r) {
      const auto first = cols.begin() + start[r], last = cols.begin() + start[r + 1];
      if (weighted) {
        std::stable_sort(first, last, [&](const Entry& x, const Entry& y) { return column(x) < column(y); });
      } else {
        std::sort(first, last, [&](const Entry& x, const Entry& y) { return column(x) < column(y); });
      }
      i64 unique = 0;
      for (auto it = first; it != last; ++it) unique += it == first || column(*it) != column(*(it - 1));
      out.indptr[r + 1] = unique;
    }
  });
  for (i32 r = 0; r < num_leaves; ++r) out.indptr[r + 1] += out.indptr[r];
  out.indices.resize(static_cast<size_t>(out.indptr[num_leaves]));
  if constexpr (kCounted) out.data.assign(static_cast<size_t>(out.indptr[num_leaves]), 0);
  if (weighted) weights_out->assign(static_cast<size_t>(out.indptr[num_leaves]), 0.0);
  parallel_for(pool, 0, num_leaves, grain, [&](i64 r0, i64 r1) {
    for (i64 r = r0; r < r1; ++r) {
      i64 k = out.indptr[r] - 1;
      for (auto first = cols.begin() + start[r], it = first, last = cols.begin() + start[r + 1]; it != last; ++it) {
        if (it == first || column(*it) != column(*(it - 1))) out.indices[static_cast<size_t>(++k)] = column(*it);
        if constexpr (kCounted) {
          out.data[static_cast<size_t>(k)] += it->count;
          if (weighted) (*weights_out)[static_cast<size_t>(k)] += it->weight;
        }
      }
    }
  });
  return out;
}

}  // namespace

void index_leaves(Partition& partition, ThreadPool* pool) {
  const std::vector<i32>& p2l = partition.point_to_leaf;
  const i64 N = static_cast<i64>(p2l.size()), L = partition.num_leaves;
  if (L < 0) throw ValueError("num_leaves must be >= 0");
  // Chunks of vertices count their leaves; a chunk's vertices of leaf l follow those of the chunks before it.
  const i64 nc = std::max<i64>(1, std::min<i64>(4 * pool_workers(pool), N / (i64{1} << 15)));
  auto lo = [N, nc](i64 c) { return N * c / nc; };
  UninitVector<i32> cursor(static_cast<size_t>(nc) * static_cast<size_t>(L));  // [chunk][leaf], zeroed per chunk
  std::vector<u8> bad(static_cast<size_t>(nc), 0);
  parallel_for(pool, 0, nc, 1, [&](i64 c0, i64 c1) {
    for (i64 c = c0; c < c1; ++c) {
      i32* count = cursor.data() + c * L;
      std::fill(count, count + L, 0);
      for (i64 i = lo(c), end = lo(c + 1); i < end; ++i) {
        const i32 l = p2l[i];
        if (l < 0 || l >= L) {
          bad[c] = 1;
          break;
        }
        ++count[l];
      }
    }
  });
  for (const u8 b : bad)
    if (b) throw ValueError("point_to_leaf must be in [0, num_leaves)");
  const i64 nl = std::max<i64>(1, std::min<i64>(4 * pool_workers(pool), L / 256));
  auto llo = [L, nl](i64 b) { return L * b / nl; };
  std::vector<i64>& start = partition.leaf_start;
  start.assign(static_cast<size_t>(L) + 1, 0);
  parallel_for(pool, 0, nl, 1, [&](i64 b0, i64 b1) {
    for (i64 l = llo(b0), end = llo(b1); l < end; ++l) {
      i64 run = 0;
      for (i64 c = 0; c < nc; ++c) {
        const i32 count = cursor[c * L + l];
        cursor[c * L + l] = static_cast<i32>(run);
        run += count;
      }
      start[l + 1] = run;
    }
  });
  for (i64 l = 0; l < L; ++l) start[l + 1] += start[l];
  partition.leaf_vertices.resize(static_cast<size_t>(N));
  i32* order = partition.leaf_vertices.data();
  parallel_for(pool, 0, nc, 1, [&](i64 c0, i64 c1) {
    for (i64 c = c0; c < c1; ++c) {
      i32* next = cursor.data() + c * L;
      for (i64 i = lo(c), end = lo(c + 1); i < end; ++i) order[start[p2l[i]] + next[p2l[i]]++] = static_cast<i32>(i);
    }
  });
}

const Partition& indexed(const Partition& partition, Partition& storage, ThreadPool* pool) {
  if (partition.indexed()) return partition;
  storage.point_to_leaf = partition.point_to_leaf;
  storage.num_leaves = partition.num_leaves;
  index_leaves(storage, pool);
  return storage;
}

CsrPattern leaf_pattern(i32 num_leaves, std::vector<std::vector<u64>> pairs, ThreadPool* pool) {
  ChunkPairs chunks;
  chunks.keys = std::move(pairs);
  for (const std::vector<u64>& keys : chunks.keys) {
    u8 bad = 0;
    for (const u64 k : keys) bad |= std::max(k >> 32, k & 0xffffffffu) >= static_cast<u64>(num_leaves);
    chunks.bad_leaf.push_back(bad);
  }
  return merge_pairs<false>(num_leaves, chunks, pool);
}

Csr<i64> leaf_contacts(const i32* p2l, i64 num_vertices, i32 num_leaves, const i32* edges, i64 num_edges,
                       ThreadPool* pool, const f32* normals, std::vector<f64>* boundary_weights) {
  if (num_leaves < 0 || num_vertices < 0 || num_edges < 0) throw ValueError("leaf_contacts: negative size");
  if ((num_vertices > 0 && !p2l) || (num_edges > 0 && !edges)) throw ValueError("leaf_contacts: null input");
  if (boundary_weights && num_vertices > 0 && !normals) throw ValueError("leaf_contacts: null normals");
  constexpr u8 kBadEndpoint = 1, kBadLeaf = 2;
  auto visit = [&](i64 e0, i64 e1, auto& add) -> u8 {
    for (i64 e = e0; e < e1; ++e) {
      const i32 a = edges[2 * e], b = edges[2 * e + 1];
      if (a < 0 || a >= num_vertices || b < 0 || b >= num_vertices) return kBadEndpoint;
      if (p2l[a] < 0 || p2l[a] >= num_leaves || p2l[b] < 0 || p2l[b] >= num_leaves) return kBadLeaf;
      if (boundary_weights && p2l[a] != p2l[b]) {
        const f32* n = normals + 3LL * a;
        const f32* m = normals + 3LL * b;
        const f32 dot = n[0] * m[0] + n[1] * m[1] + n[2] * m[2];
        const f64 cosine = dot > 0.0f ? (dot < 1.0f ? static_cast<f64>(dot) : 1.0) : 0.0;
        const f64 sq = cosine * cosine;
        add(p2l[a], p2l[b], sq * sq);
      } else {
        add(p2l[a], p2l[b]);
      }
    }
    return 0;
  };
  const ChunkPairs pairs = boundary_weights
                               ? chunk_pairs<true>(num_edges, num_leaves, pool, visit)
                               : chunk_pairs<false>(num_edges, num_leaves, pool, visit);
  for (const u8 e : pairs.error) {  // the chunks in edge order: the first invalid edge tells the error
    if (e == kBadEndpoint) throw ValueError("mesh edge endpoint out of range");
    if (e == kBadLeaf) throw ValueError("point_to_leaf must be in [0, num_leaves)");
  }
  return merge_pairs<true>(num_leaves, pairs, pool, boundary_weights);
}

}  // namespace ov3d
