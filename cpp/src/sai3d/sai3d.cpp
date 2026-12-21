// SAI3D region merging (ov3d/sai3d.hpp).
//
// Stage st works on primitives p (stage 0: the leaves) with sizes size[p] (vertices) and, per view m,
// mask histograms h_m[p] (the view's counts summed over p's leaves):
//   pairs = the last of max(1, max_neighbor_distance) neighbour layers: A_0 = primitive adjacency,
//           A_k = nodiag(A_{k-1}^2 + A_{k-1}) (layer k spans up to 2^k hops)
//   for every pair i < j, over the views in order:
//     seen = sum(h_m[p]) / size[p];  w = seen_i * seen_j
//     cos  = dot(h_m[i], h_m[j]) / max(sqrt(sq_i * sq_j), 1), sq = |h_m[p]|^2
//     num += w * cos;  den += w
//   aff = num / den (0 if den == 0), the same for (j, i)
// then region_grow with the stage's threshold. A view in which i or j is unobserved has w = 0 and is
// skipped: every primitive keeps only its non-zero histogram entries per observed view (Profiles), so a
// pair only visits the views where both primitives are observed.
//
// Threading: graphs, profiles and pair affinities are built in parallel batches of rows (primitives).
// Every row is computed within one batch and batch outputs are concatenated in order (stage-0 profiles: written
// at offsets from a prefix sum of their sizes), so results never depend on the pool. region_grow is sequential.
#include "ov3d/sai3d.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>

#include "ov3d/row_set.hpp"
#include "ov3d/util.hpp"

namespace ov3d {
namespace {

// ------------------------------------------------------------------------------------ scheduling
//
// Parallel regions are sized by an estimate of their work in elementary operations. Each task gets
// at least kWorkPerTask estimated operations; jobs below that threshold run on the calling thread.

constexpr i64 kWorkPerTask = i64{1} << 15;

struct Schedule {
  ThreadPool* pool = nullptr;  // null: run on the calling thread
  i64 tasks = 1;               // participating tasks (the caller included)
  i64 batch = 1;               // items per dynamically claimed batch
  i64 num_batches(i64 n) const { return (n + batch - 1) / batch; }
};

Schedule schedule(ThreadPool* pool, i64 n, i64 work) {
  Schedule s;
  const i64 workers = pool_workers(pool);
  s.tasks = std::clamp<i64>(work / kWorkPerTask, 1, std::max<i64>(1, std::min(workers, n)));
  if (s.tasks > 1) s.pool = pool;
  // Several batches per task balance uneven items; a serial run is a single batch.
  s.batch = s.tasks == 1 ? std::max<i64>(n, 1) : std::max<i64>(1, (n + 8 * s.tasks - 1) / (8 * s.tasks));
  return s;
}

// Run ``body(state, a, b)`` over [0, n) in batches [a, b) claimed from a shared counter (batch starts
// are multiples of ``s.batch``). Every participating task lazily creates its own ``state = make_state()``.
template <class MakeState, class Body>
void parallel_batches(const Schedule& s, i64 n, MakeState&& make_state, Body&& body) {
  if (n <= 0) return;
  if (s.pool == nullptr || s.tasks <= 1) {
    auto state = make_state();
    for (i64 a = 0; a < n; a += s.batch) body(state, a, std::min(a + s.batch, n));
    return;
  }
  using State = decltype(make_state());
  std::atomic<i64> next{0};
  s.pool->parallel_for(0, s.tasks, 1, [&](i64 t0, i64 t1) {
    for (i64 t = t0; t < t1; ++t) {
      std::optional<State> state;
      for (;;) {
        const i64 a = next.fetch_add(s.batch, std::memory_order_relaxed);
        if (a >= n) break;
        if (!state) state.emplace(make_state());
        body(*state, a, std::min(a + s.batch, n));
      }
    }
  });
}

// Build an n_rows x n_cols pattern; ``row(state, r, out)`` appends the (sorted, unique) column indices
// of row r to ``out``. ``work`` estimates the total cost (see schedule).
template <class MakeState, class RowFn>
CsrPattern build_pattern(ThreadPool* pool, i64 n_rows, i64 n_cols, i64 work, MakeState&& make_state, RowFn&& row) {
  CsrPattern out;
  out.rows = n_rows;
  out.cols = n_cols;
  out.indptr.assign(static_cast<size_t>(n_rows) + 1, 0);
  const Schedule s = schedule(pool, n_rows, work);
  std::vector<std::vector<i32>> parts(static_cast<size_t>(s.num_batches(n_rows)));
  parallel_batches(s, n_rows, make_state, [&](auto& state, i64 a, i64 b) {
    auto& part = parts[static_cast<size_t>(a / s.batch)];
    for (i64 r = a; r < b; ++r) {
      const size_t before = part.size();
      row(state, r, part);
      out.indptr[static_cast<size_t>(r) + 1] = static_cast<i64>(part.size() - before);
    }
  });
  for (i64 r = 0; r < n_rows; ++r) out.indptr[r + 1] += out.indptr[r];
  if (parts.size() == 1) {
    out.indices = std::move(parts.front());
  } else {
    out.indices.resize(static_cast<size_t>(out.indptr[n_rows]));
    parallel_for(s.pool, 0, static_cast<i64>(parts.size()), 1, [&](i64 k0, i64 k1) {
      for (i64 k = k0; k < k1; ++k)
        std::copy(parts[k].begin(), parts[k].end(), out.indices.begin() + out.indptr[k * s.batch]);
    });
  }
  return out;
}

// Members of every group (CSR, members ascending) for a map item -> group in [0, num_groups).
struct Groups {
  std::vector<i64> ptr;      // [G+1]
  std::vector<i32> members;  // [n]
  i32 size() const { return static_cast<i32>(ptr.size()) - 1; }
};

Groups group_members(const std::vector<i32>& group_of, i32 num_groups) {
  Groups g;
  g.ptr.assign(static_cast<size_t>(num_groups) + 1, 0);
  for (i32 x : group_of) ++g.ptr[static_cast<size_t>(x) + 1];
  for (i32 q = 0; q < num_groups; ++q) g.ptr[q + 1] += g.ptr[q];
  g.members.resize(group_of.size());
  std::vector<i64> fill(g.ptr.begin(), g.ptr.end() - 1);
  for (size_t i = 0; i < group_of.size(); ++i) g.members[static_cast<size_t>(fill[group_of[i]]++)] = static_cast<i32>(i);
  return g;
}

// The leaves of every region (ascending) for the map leaf -> region in [0, num_regions).
LeafSets region_leaves(const std::vector<i32>& region_of_leaf, i32 num_regions) {
  Groups g = group_members(region_of_leaf, num_regions);
  LeafSets out(static_cast<i32>(region_of_leaf.size()));
  out.indptr = std::move(g.ptr);
  out.leaves = std::move(g.members);
  return out;
}

// ------------------------------------------------------------------------------------------- graphs
//
// All patterns are symmetric and boolean without diagonal, with rows sorted ascending (this fixes
// region_grow's neighbour order).

// nodiag(Q^T A Q) for the map ``group_of`` with members ``g``: groups q != t are adjacent iff a member of
// q is adjacent to a member of t.
CsrPattern coarsen(const CsrPattern& adj, const std::vector<i32>& group_of, const Groups& g, ThreadPool* pool) {
  const i32 num_groups = g.size();
  return build_pattern(
      pool, num_groups, num_groups, adj.nnz() * 4, [num_groups] { return RowSet(num_groups); },
      [&](RowSet& set, i64 q, std::vector<i32>& out) {
        const i32 qq = static_cast<i32>(q);
        set.exclude(qq);  // no diagonal
        for (i64 k = g.ptr[q]; k < g.ptr[q + 1]; ++k) {
          const i32 a = g.members[k];
          for (i64 e = adj.indptr[a]; e < adj.indptr[a + 1]; ++e) set.add(group_of[adj.indices[e]]);
        }
        set.flush(out, qq);
      });
}

// nodiag(prev^2 + prev): the entries within two steps of prev.
CsrPattern square_plus_nodiag(const CsrPattern& prev, ThreadPool* pool) {
  const i64 n = prev.rows;
  // Work: sum of deg(j)^2 entries visited (~4 elementary operations each, the output read back from a bitmap).
  i64 work = 0;
  for (i64 j = 0; j < n; ++j) work += (prev.indptr[j + 1] - prev.indptr[j]) * (prev.indptr[j + 1] - prev.indptr[j]);
  return build_pattern(
      pool, n, n, work * 4, [n] { return RowSet(n); },
      [&](RowSet& set, i64 r, std::vector<i32>& out) {
        const i32 rr = static_cast<i32>(r);
        set.exclude(rr);  // no diagonal
        for (i64 e = prev.indptr[r]; e < prev.indptr[r + 1]; ++e) {
          const i32 j = prev.indices[e];
          set.add(j);
          for (i64 f = prev.indptr[j]; f < prev.indptr[j + 1]; ++f) set.add(prev.indices[f]);
        }
        set.flush(out, rr);
      });
}

// The position of the transpose (c, r) of every entry (r, c) of a symmetric pattern with sorted rows: visiting the
// rows in order, the entries (c, r) with r < c of every row c come in order of r.
std::vector<i64> transpose_positions(const CsrPattern& p) {
  std::vector<i64> out(static_cast<size_t>(p.nnz()));
  std::vector<i64> next(p.indptr.begin(), p.indptr.end() - 1);  // next lower entry of every row
  for (i64 r = 0; r < p.rows; ++r)
    for (i64 e = p.indptr[r]; e < p.indptr[r + 1]; ++e) {
      const i32 c = p.indices[e];
      if (c <= r) continue;
      const i64 t = next[c]++;
      out[e] = t;
      out[t] = e;
    }
  return out;
}

// The pairs of a stage: the last of max(1, max_neighbor_distance) neighbour layers of ``adjacency``, with their
// transpose positions when ``with_transpose`` (else pair_affinity finds them).
Sai3dPairs stage_pairs(const CsrPattern& adjacency, i32 num_layers, ThreadPool* pool, bool with_transpose) {
  Sai3dPairs out;
  if (num_layers > 1) {
    out.pairs = square_plus_nodiag(adjacency, pool);
    for (i32 k = 2; k < num_layers; ++k) out.pairs = square_plus_nodiag(out.pairs, pool);
  } else {
    out.pairs = adjacency;
  }
  if (with_transpose) out.transpose = transpose_positions(out.pairs);
  return out;
}

// ----------------------------------------------------------------------------------------- profiles

// Global column space of all views: column ``col`` of view ``m`` is ``offset[m] + col``.
struct ColumnSpace {
  std::vector<i64> offset;   // [V+1]
  std::vector<i32> view_of;  // [K] view of each global column
  i64 size() const { return offset.back(); }
};

// Per-primitive histograms: for every view in which primitive p is observed (views ascending) one block
// holds the non-zero entries of h_m[p] (global columns ascending) with their sum n and squared norm sq.
struct Profiles {
  std::vector<i64> blk_ptr{0};  // [P+1] blocks of primitive p
  std::vector<i32> blk_view;    // [B]
  std::vector<f64> blk_n;       // [B] sum(h)
  std::vector<f64> blk_sq;      // [B] sum(h * h)
  std::vector<i64> ent_ptr{0};  // [B+1] entries of block b
  std::vector<i32> ent_col;     // [E] global column
  std::vector<f64> ent_val;     // [E] h value (> 0)

  i64 num_prims() const { return static_cast<i64>(blk_ptr.size()) - 1; }
  i64 num_blocks() const { return static_cast<i64>(blk_view.size()); }
  i64 num_entries() const { return static_cast<i64>(ent_col.size()); }
  void add_entry(i32 col, f64 val) {
    ent_col.push_back(col);
    ent_val.push_back(val);
  }
  void close_block(i32 view, f64 n, f64 sq) {
    blk_view.push_back(view);
    blk_n.push_back(n);
    blk_sq.push_back(sq);
    ent_ptr.push_back(static_cast<i64>(ent_col.size()));
  }
  void close_prim() { blk_ptr.push_back(static_cast<i64>(blk_view.size())); }
};

// The global column space of the views.
ColumnSpace column_space(const std::vector<const Sai3dViewCounts*>& views) {
  ColumnSpace cs;
  cs.offset.assign(views.size() + 1, 0);
  for (size_t m = 0; m < views.size(); ++m) cs.offset[m + 1] = cs.offset[m] + views[m]->num_cols;
  cs.view_of.resize(static_cast<size_t>(cs.size()));
  for (size_t m = 0; m < views.size(); ++m)
    std::fill(cs.view_of.begin() + cs.offset[m], cs.view_of.begin() + cs.offset[m + 1], static_cast<i32>(m));
  return cs;
}

// Profiles for primitives [0, n); ``prim(state, p, out)`` appends primitive p (its blocks, then
// close_prim) to the batch-local ``out``. ``work`` estimates the total cost (see schedule).
template <class MakeState, class PrimFn>
Profiles build_profiles(ThreadPool* pool, i64 n, i64 work, MakeState&& make_state, PrimFn&& prim) {
  const Schedule s = schedule(pool, n, work);
  const i64 num_batches = s.num_batches(n);
  std::vector<Profiles> parts(static_cast<size_t>(std::max<i64>(num_batches, 1)));
  parallel_batches(s, n, make_state, [&](auto& state, i64 a, i64 b) {
    Profiles& part = parts[static_cast<size_t>(a / s.batch)];
    for (i64 p = a; p < b; ++p) prim(state, p, part);
  });
  if (parts.size() == 1) return std::move(parts.front());
  // Concatenate the batch-local profiles (block / entry offsets shifted by the preceding batches).
  std::vector<i64> boff(parts.size() + 1, 0), eoff(parts.size() + 1, 0);
  for (size_t k = 0; k < parts.size(); ++k) {
    boff[k + 1] = boff[k] + parts[k].num_blocks();
    eoff[k + 1] = eoff[k] + parts[k].num_entries();
  }
  Profiles out;
  out.blk_ptr.assign(static_cast<size_t>(n) + 1, 0);
  out.blk_view.resize(static_cast<size_t>(boff.back()));
  out.blk_n.resize(out.blk_view.size());
  out.blk_sq.resize(out.blk_view.size());
  out.ent_ptr.assign(out.blk_view.size() + 1, 0);
  out.ent_col.resize(static_cast<size_t>(eoff.back()));
  out.ent_val.resize(out.ent_col.size());
  parallel_for(s.pool, 0, static_cast<i64>(parts.size()), 1, [&](i64 k0, i64 k1) {
    for (i64 k = k0; k < k1; ++k) {
      const Profiles& part = parts[k];
      const i64 p0 = k * s.batch;
      for (i64 i = 1; i <= part.num_prims(); ++i) out.blk_ptr[p0 + i] = boff[k] + part.blk_ptr[i];
      std::copy(part.blk_view.begin(), part.blk_view.end(), out.blk_view.begin() + boff[k]);
      std::copy(part.blk_n.begin(), part.blk_n.end(), out.blk_n.begin() + boff[k]);
      std::copy(part.blk_sq.begin(), part.blk_sq.end(), out.blk_sq.begin() + boff[k]);
      for (i64 i = 1; i <= part.num_blocks(); ++i) out.ent_ptr[boff[k] + i] = eoff[k] + part.ent_ptr[i];
      std::copy(part.ent_col.begin(), part.ent_col.end(), out.ent_col.begin() + eoff[k]);
      std::copy(part.ent_val.begin(), part.ent_val.end(), out.ent_val.begin() + eoff[k]);
    }
  });
  return out;
}

// Stage-0 profiles (primitive == leaf): the transpose of the per-view CSR counts (counts are > 0, which
// merge_profiles relies on). The views were written by the frame workers all over the machine: a leaf-major walk
// interleaves one stream per view, which defeats the prefetchers (every line a remote miss), so chunks of leaves
// read view by view: a counting pass places every leaf's blocks and entries, a filling pass writes them.
Profiles leaf_profiles(const std::vector<const Sai3dViewCounts*>& views, i32 num_leaves, const ColumnSpace& cs,
                       ThreadPool* pool) {
  std::vector<i32> active;  // views with at least one column
  for (size_t m = 0; m < views.size(); ++m)
    if (views[m]->num_cols > 0) active.push_back(static_cast<i32>(m));
  const i64 L = num_leaves;
  constexpr i64 kChunk = 512;  // leaves per task: a few KiB of every view's indptr
  Profiles out;
  out.blk_ptr.assign(static_cast<size_t>(L) + 1, 0);
  std::vector<i64> ent_start(static_cast<size_t>(L) + 1, 0);  // first entry of every leaf
  parallel_for(pool, 0, L, kChunk, [&](i64 a, i64 b) {
    for (const i32 m : active) {
      const i64* ip = views[static_cast<size_t>(m)]->indptr.data();
      for (i64 l = a; l < b; ++l) {
        const i64 d = ip[l + 1] - ip[l];
        out.blk_ptr[l + 1] += d > 0;
        ent_start[l + 1] += d;
      }
    }
  });
  for (i64 l = 0; l < L; ++l) {
    out.blk_ptr[l + 1] += out.blk_ptr[l];
    ent_start[l + 1] += ent_start[l];
  }
  const i64 B = out.blk_ptr[L], E = ent_start[L];
  out.blk_view.resize(static_cast<size_t>(B));
  out.blk_n.resize(static_cast<size_t>(B));
  out.blk_sq.resize(static_cast<size_t>(B));
  out.ent_ptr.assign(static_cast<size_t>(B) + 1, 0);
  out.ent_col.resize(static_cast<size_t>(E));
  out.ent_val.resize(static_cast<size_t>(E));
  parallel_for(pool, 0, L, kChunk, [&](i64 a, i64 b) {
    // Next block and entry of every leaf of the chunk; views ascending, so every leaf's blocks are in view order.
    std::vector<i64> blk(out.blk_ptr.begin() + a, out.blk_ptr.begin() + b);
    std::vector<i64> ent(ent_start.begin() + a, ent_start.begin() + b);
    for (const i32 m : active) {
      const Sai3dViewCounts& v = *views[static_cast<size_t>(m)];
      const i64 col0 = cs.offset[m];
      for (i64 l = a; l < b; ++l) {
        const i64 e0 = v.indptr[l], e1 = v.indptr[l + 1];
        if (e0 == e1) continue;
        f64 n = 0, sq = 0;
        i64 x = ent[l - a];
        for (i64 e = e0; e < e1; ++e, ++x) {
          const f64 c = v.counts[e];
          out.ent_col[x] = static_cast<i32>(col0 + v.cols[e]);
          out.ent_val[x] = c;
          n += c;
          sq += c * c;
        }
        const i64 k = blk[l - a]++;
        out.blk_view[k] = m;
        out.blk_n[k] = n;
        out.blk_sq[k] = sq;
        out.ent_ptr[k + 1] = x;
        ent[l - a] = x;
      }
    }
  });
  return out;
}

// Profiles of coarser primitives: new primitive q aggregates the old primitives g.members of q.
Profiles merge_profiles(const Profiles& prev, const Groups& g, const ColumnSpace& cs, ThreadPool* pool) {
  struct Scratch {
    std::vector<f64> acc;  // per global column (all zero between primitives)
    std::vector<i32> touched;
  };
  return build_profiles(
      pool, g.size(), prev.num_entries() * 8,
      [&] { return Scratch{std::vector<f64>(static_cast<size_t>(cs.size()), 0.0), {}}; },
      [&](Scratch& s, i64 q, Profiles& out) {
        const i64 m0 = g.ptr[q], m1 = g.ptr[q + 1];
        if (m1 - m0 == 1) {  // unchanged primitive: copy its blocks
          const i32 p = g.members[m0];
          for (i64 b = prev.blk_ptr[p]; b < prev.blk_ptr[p + 1]; ++b) {
            for (i64 e = prev.ent_ptr[b]; e < prev.ent_ptr[b + 1]; ++e) out.add_entry(prev.ent_col[e], prev.ent_val[e]);
            out.close_block(prev.blk_view[b], prev.blk_n[b], prev.blk_sq[b]);
          }
          out.close_prim();
          return;
        }
        // h[q] = sum of the members' rows (entries are > 0, so acc == 0 means "not yet touched").
        s.touched.clear();
        for (i64 k = m0; k < m1; ++k) {
          const i32 p = g.members[k];
          for (i64 e = prev.ent_ptr[prev.blk_ptr[p]]; e < prev.ent_ptr[prev.blk_ptr[p + 1]]; ++e) {
            const i32 c = prev.ent_col[e];
            if (s.acc[c] == 0.0) s.touched.push_back(c);
            s.acc[c] += prev.ent_val[e];
          }
        }
        std::sort(s.touched.begin(), s.touched.end());  // global columns ascending == (view, col) ascending
        size_t t = 0;
        while (t < s.touched.size()) {
          const i32 view = cs.view_of[s.touched[t]];
          f64 n = 0, sq = 0;
          for (; t < s.touched.size() && cs.view_of[s.touched[t]] == view; ++t) {
            const i32 c = s.touched[t];
            const f64 x = s.acc[c];
            s.acc[c] = 0.0;
            out.add_entry(c, x);
            n += x;
            sq += x * x;
          }
          out.close_block(view, n, sq);
        }
        out.close_prim();
      });
}

struct PairAffinity {
  std::vector<f64> aff;      // [nnz(pairs)] CSR order
  std::vector<f64> row_max;  // [P] largest affinity of every primitive (0 without pairs)
  i64 direct_never_coobserved = 0;
  bool any_similar = false;
};

// Raise the row maximum ``slot`` (the bits of a non-negative f64) to x > 0. Non-negative doubles order like their
// bits, so the result is the maximum whatever the order of the updates.
inline void raise_max(std::atomic<u64>& slot, f64 x) {
  u64 bits;
  std::memcpy(&bits, &x, sizeof bits);
  u64 cur = slot.load(std::memory_order_relaxed);
  while (cur < bits && !slot.compare_exchange_weak(cur, bits, std::memory_order_relaxed)) {
  }
}

// Pair affinities (see the top of the file) for the symmetric pattern ``pairs`` (``transpose``: its transpose
// positions, or null: each found by a binary search in the transposed row). At stage zero direct_diag is the direct
// adjacency, so its co-observation statistic can be counted as each denominator is computed.
PairAffinity pair_affinity(const Profiles& prof, const std::vector<f64>& size, const CsrPattern& pairs,
                           const std::vector<i64>* transpose, const ColumnSpace& cs, const CsrPattern* direct_diag,
                           ThreadPool* pool) {
  const i64 P = pairs.rows;
  const i64 num_views = static_cast<i64>(cs.offset.size()) - 1;
  std::vector<f64> seen(static_cast<size_t>(prof.num_blocks()));  // per (primitive, view) block
  for (i64 p = 0; p < P; ++p)
    for (i64 b = prof.blk_ptr[p]; b < prof.blk_ptr[p + 1]; ++b) seen[b] = prof.blk_n[b] / size[p];

  PairAffinity out;
  out.aff.resize(static_cast<size_t>(pairs.nnz()));
  // The row maxima (std::max from 0 over every affinity of the row), raised by each pair to its value when > 0 as
  // the pair is computed: there is no pass over the lower triangle once it is filled.
  std::unique_ptr<std::atomic<u64>[]> row_max_bits(new std::atomic<u64>[static_cast<size_t>(P)]);
  for (i64 p = 0; p < P; ++p) row_max_bits[p].store(0, std::memory_order_relaxed);  // +0.0
  std::atomic<i64> never_coobserved{0};
  std::atomic<bool> any_similar{false};
  struct Scratch {
    std::vector<f64> dense;  // h[i] scattered over the global column space
    std::vector<i64> slot;   // block of i per view, -1 if i is unobserved in that view
  };
  const f64* blk_sq = prof.blk_sq.data();
  // Upper-triangle entries, row by row (every task only writes the entries of its own rows); a pair
  // costs about the blocks and entries of j.
  const i64 per_pair = 2 + 2 * (prof.num_blocks() + prof.num_entries()) / std::max<i64>(P, 1);
  parallel_batches(
      schedule(pool, P, (pairs.nnz() / 2) * per_pair), P,
      [&] {
        return Scratch{std::vector<f64>(static_cast<size_t>(cs.size()), 0.0),
                       std::vector<i64>(static_cast<size_t>(num_views), -1)};
      },
      [&](Scratch& s, i64 a, i64 b) {
        bool local_any = false;
        i64 local_never = 0;
        for (i64 i = a; i < b; ++i) {
          if (prof.blk_ptr[i] == prof.blk_ptr[i + 1]) {  // i is unobserved: num = den = 0, so aff stays 0
            if (direct_diag)
              for (i64 d = direct_diag->indptr[i]; d < direct_diag->indptr[i + 1]; ++d)
                local_never += direct_diag->indices[d] > i;
            continue;
          }
          for (i64 bi = prof.blk_ptr[i]; bi < prof.blk_ptr[i + 1]; ++bi) {
            s.slot[prof.blk_view[bi]] = bi;
            for (i64 e = prof.ent_ptr[bi]; e < prof.ent_ptr[bi + 1]; ++e) s.dense[prof.ent_col[e]] = prof.ent_val[e];
          }
          i64 d = direct_diag ? direct_diag->indptr[i] : 0;
          const i64 d1 = direct_diag ? direct_diag->indptr[i + 1] : 0;
          f64 max_i = 0.0;
          for (i64 e = pairs.indptr[i]; e < pairs.indptr[i + 1]; ++e) {
            const i32 j = pairs.indices[e];
            if (j <= i) continue;
            f64 num = 0.0, den = 0.0;
            for (i64 bj = prof.blk_ptr[j]; bj < prof.blk_ptr[j + 1]; ++bj) {
              const i64 bi = s.slot[prof.blk_view[bj]];
              if (bi < 0) continue;  // i unobserved in this view: w == 0
              f64 dot = 0.0;
              for (i64 x = prof.ent_ptr[bj]; x < prof.ent_ptr[bj + 1]; ++x) dot += s.dense[prof.ent_col[x]] * prof.ent_val[x];
              const f64 w = seen[bi] * seen[bj];
              if (dot != 0.0) {  // else cos == 0
                const f64 cos = dot / std::max(std::sqrt(blk_sq[bi] * blk_sq[bj]), 1.0);
                num += w * cos;
              }
              den += w;
            }
            const f64 a = num / (den > 0 ? den : 1.0);
            out.aff[e] = a;
            // Entry (j, i): written by row i's task alone.
            const i64 t = transpose ? (*transpose)[e]
                                    : std::lower_bound(pairs.indices.data() + pairs.indptr[j],
                                                       pairs.indices.data() + pairs.indptr[j + 1], static_cast<i32>(i)) -
                                          pairs.indices.data();
            out.aff[t] = a;
            if (a > 0) {
              max_i = std::max(max_i, a);
              raise_max(row_max_bits[j], a);
            }
            if (direct_diag) {
              while (d < d1 && direct_diag->indices[d] < j) ++d;
              if (d < d1 && direct_diag->indices[d] == j && den == 0.0) ++local_never;
            }
            if (num > 0) local_any = true;
          }
          if (max_i > 0) raise_max(row_max_bits[i], max_i);
          for (i64 bi = prof.blk_ptr[i]; bi < prof.blk_ptr[i + 1]; ++bi) {
            s.slot[prof.blk_view[bi]] = -1;
            for (i64 e = prof.ent_ptr[bi]; e < prof.ent_ptr[bi + 1]; ++e) s.dense[prof.ent_col[e]] = 0.0;
          }
        }
        if (local_never) never_coobserved.fetch_add(local_never, std::memory_order_relaxed);
        if (local_any) any_similar.store(true, std::memory_order_relaxed);
      });
  out.row_max.resize(static_cast<size_t>(P));
  for (i64 p = 0; p < P; ++p) {
    const u64 bits = row_max_bits[p].load(std::memory_order_relaxed);
    std::memcpy(&out.row_max[p], &bits, sizeof bits);
  }
  out.any_similar = any_similar.load();
  out.direct_never_coobserved = never_coobserved.load();
  return out;
}

// ------------------------------------------------------------------------------------------ kernels

// Breadth-first growth from every unlabelled primitive in index order (labels 1, 2, ...): a direct
// neighbour j of a member joins the region when the size-weighted mean affinity to the region's members
// (over all of j's pairs in CSR order) reaches ``thr``. A rejected neighbour can still join later from
// another member.
//
// Two shortcuts leave every decision unchanged:
//   * A primitive whose largest affinity (``row_max``) is below thr is "hopeless". It never joins: the mean is
//     a weighted mean of its affinities (non-negative terms), which rounding raises by less than
//     (deg + 8) * 2^-52 relative (a generous margin). Nor does it grow a region as a seed: a candidate's mean
//     to it alone is aff * size / size, one of its affinities.
//   * With few members, a candidate's evaluation looks them up in its row (binary search) and adds them in
//     row order, the same terms in the same order as the scan of its whole row.
std::vector<i32> region_grow(const CsrPattern& direct, const CsrPattern& pairs, const f64* aff,
                             const f64* row_max, const f64* size, f64 thr) {
  const i64 n = pairs.rows;  // < INT32_MAX, so labels up to n + 1 fit in int32
  const i64* indptr = pairs.indptr.data();
  const i32* indices = pairs.indices.data();
  std::vector<u8> hopeless(static_cast<size_t>(n));
  for (i64 p = 0; p < n; ++p)
    hopeless[p] = row_max[p] * (1.0 + static_cast<f64>(indptr[p + 1] - indptr[p] + 8) * 0x1p-52) < thr;
  std::vector<i32> labels(static_cast<size_t>(n), 0);
  std::vector<i32> queue(static_cast<size_t>(n));
  std::vector<i64> found;  // CSR positions of a candidate's pairs with the members
  i32 assign_id = 1;
  for (i64 i = 0; i < n; ++i) {
    if (labels[i] != 0) continue;
    labels[i] = assign_id;
    queue[0] = static_cast<i32>(i);
    i64 head = 0, tail = hopeless[i] ? 0 : 1;  // a hopeless seed stays alone
    while (head < tail) {
      const i32 v = queue[head++];
      for (i64 e = direct.indptr[v]; e < direct.indptr[v + 1]; ++e) {
        const i32 j = direct.indices[e];
        if (labels[j] != 0 || hopeless[j]) continue;
        f64 adj_sum = 0.0, w_sum = 0.0;
        const i64 f0 = indptr[j], f1 = indptr[j + 1];
        auto add = [&](i64 f) {
          adj_sum += aff[f] * size[indices[f]];
          w_sum += size[indices[f]];
        };
        if (tail * 8 <= f1 - f0) {
          found.clear();
          for (i64 k = 0; k < tail; ++k) {
            const i32* at = std::lower_bound(indices + f0, indices + f1, queue[k]);
            if (at != indices + f1 && *at == queue[k]) found.push_back(at - indices);
          }
          std::sort(found.begin(), found.end());
          for (const i64 f : found) add(f);
        } else {
          for (i64 f = f0; f < f1; ++f)
            if (labels[indices[f]] == assign_id) add(f);
        }
        // w_sum >= size[v] > 0: the pattern is symmetric, so v is a direct pair of j.
        if (adj_sum / w_sum >= thr) {
          labels[j] = assign_id;
          queue[tail++] = j;
        }
      }
    }
    ++assign_id;
  }
  return labels;
}

}  // namespace

// ------------------------------------------------------------------------------------------- driver

void validate(const Sai3dParams& params) {
  if (params.thres_connect.empty()) throw ValueError("thres_connect must contain at least one threshold");
}

// Instances and hierarchy seeds. The regions are nested: a region of stage st is the union of the stage-st
// primitives of its group, i.e. of regions of stage st - 1. A region with a single primitive equals a region of
// the stage before; one with several strictly contains every earlier region it overlaps, so it equals no earlier
// region; every region of stage 0 is new. A new region is a seed unless it lasts to the last stage, i.e. unless it
// has as many leaves as the instance of its first leaf.
Sai3dPairs sai3d_pairs(const CsrPattern& leaf_adjacency, const Sai3dParams& params, ThreadPool* pool) {
  return stage_pairs(leaf_adjacency, std::max(1, params.max_neighbor_distance), pool, true);
}

Sai3dResult sai3d_merge(const std::vector<f64>& leaf_size, CsrPattern leaf_adjacency,
                        const std::vector<const Sai3dViewCounts*>& views, const Sai3dParams& params,
                        ThreadPool* pool, const CsrPattern* safe_geom, Sai3dPairs* stage0) {
  const i32 L = static_cast<i32>(leaf_size.size());  // region labels reach L + 1 in int32
  const ColumnSpace cs = column_space(views);

  Sai3dResult res;
  res.num_views = static_cast<i64>(views.size());
  Profiles prof = leaf_profiles(views, L, cs, pool);
  i64 never_observed = 0;  // leaves without any count
  for (i32 l = 0; l < L; ++l) never_observed += prof.blk_ptr[l + 1] == prof.blk_ptr[l];
  res.leaves_never_observed = fraction(never_observed, L);
  res.direct_pairs_never_coobserved = std::numeric_limits<f64>::quiet_NaN();

  const i32 S = static_cast<i32>(params.thres_connect.size());
  const i32 num_layers = std::max(1, params.max_neighbor_distance);
  CsrPattern adjacency = std::move(leaf_adjacency);
  std::vector<i32> prim_of_leaf(static_cast<size_t>(L));
  std::iota(prim_of_leaf.begin(), prim_of_leaf.end(), 0);
  LeafSets seeds(L);  // the new regions of the stages before the last
  i32 n_prim = L;
  Sai3dPairs expanded;  // the pairs of the stage
  if (stage0) {
    expanded = std::move(*stage0);
  } else {
    expanded = stage_pairs(adjacency, num_layers, pool, false);
  }
  for (i32 st = 0; st < S; ++st) {
    const f64 thr = params.thres_connect[st];
    const bool last = st == S - 1;
    std::vector<f64> size(static_cast<size_t>(n_prim), 0.0);
    for (i32 l = 0; l < L; ++l) size[prim_of_leaf[l]] += leaf_size[l];
    const CsrPattern& direct = adjacency;
    const CsrPattern& pairs = expanded.pairs;
    const PairAffinity pa = pair_affinity(prof, size, pairs, expanded.transpose.empty() ? nullptr : &expanded.transpose,
                                          cs, st == 0 ? &direct : nullptr, pool);
    if (st == 0 && direct.nnz() > 0)
      res.direct_pairs_never_coobserved = fraction(pa.direct_never_coobserved, direct.nnz() / 2);
    if (!pa.any_similar) res.failed_stages.push_back(st);
    const std::vector<i32> labels = region_grow(direct, pairs, pa.aff.data(), pa.row_max.data(),
                                                size.data(), thr);
    const i32 num_grown = *std::max_element(labels.begin(), labels.end());  // labels are 1..num_grown
    // Regions 1..num_grown become the primitives 0..num_grown-1 of the next stage.
    std::vector<i32> new_of_old(static_cast<size_t>(n_prim));
    for (i32 p = 0; p < n_prim; ++p) new_of_old[p] = labels[p] - 1;
    for (i32 l = 0; l < L; ++l) prim_of_leaf[l] = new_of_old[prim_of_leaf[l]];

    Sai3dStage diag;
    diag.threshold = thr;
    diag.primitives = n_prim;
    diag.regions = num_grown;
    diag.all_zero_similarity = !pa.any_similar;
    res.stages.push_back(diag);
    if (last) {
      res.instances = region_leaves(prim_of_leaf, num_grown);
      break;
    }
    const Groups g = group_members(new_of_old, num_grown);
    const LeafSets regions = region_leaves(prim_of_leaf, num_grown);
    for (i32 q = 0; q < num_grown; ++q)
      if (st == 0 || g.ptr[q + 1] - g.ptr[q] > 1) seeds.push_back(regions[q].data(), regions.count(q));
    // The next stage's adjacency is the coarsened layer 0 (and its pairs follow from it), its profiles the merged
    // ones: the two do not depend on each other, so they are computed concurrently, as the two chunks of one
    // parallel_for.
    CsrPattern next_adjacency;
    Sai3dPairs next_pairs;
    Profiles next_prof;
    auto next_graph = [&] {
      next_adjacency = coarsen(direct, new_of_old, g, pool);
      next_pairs = stage_pairs(next_adjacency, num_layers, pool, false);
    };
    auto next_profiles = [&] { next_prof = merge_profiles(prof, g, cs, pool); };
    if (pool) {
      pool->parallel_for(0, 2, 1, [&](i64 a, i64 b) {
        for (i64 k = a; k < b; ++k) k == 0 ? next_graph() : next_profiles();
      });
    } else {
      next_graph();
      next_profiles();
    }
    adjacency = std::move(next_adjacency);
    expanded = std::move(next_pairs);
    prof = std::move(next_prof);
    n_prim = num_grown;
  }
  res.leaf_instance.assign(prim_of_leaf.begin(), prim_of_leaf.end());
  res.hierarchy = LeafSets(L);
  for (i64 r = 0; r < seeds.size(); ++r)
    if (seeds.count(r) != res.instances.count(prim_of_leaf[seeds[r][0]])) res.hierarchy.push_back(seeds[r].data(), seeds.count(r));
  // Decompose over-merged instances along safe geometric connections: when an instance splits into at least
  // two connected components, append any component not already present in hierarchy.
  if (params.geom_cc && safe_geom != nullptr) {
    if (safe_geom->rows != L || static_cast<i64>(safe_geom->indptr.size()) != static_cast<i64>(L) + 1)
      throw ValueError("sai3d_merge: safe_geom dimensions do not match leaf_size");
    // Components across disjoint instances are pairwise distinct strict subsets of instances, so they can only
    // duplicate an existing hierarchy entry, which then starts with the same leaf: the entries by first leaf.
    const LeafSets& hier = res.hierarchy;
    std::vector<i64> first_ptr(static_cast<size_t>(L) + 1, 0), by_first(static_cast<size_t>(hier.size()));
    for (i64 r = 0; r < hier.size(); ++r)
      if (hier.count(r) > 0) ++first_ptr[static_cast<size_t>(hier[r][0]) + 1];
    for (i32 l = 0; l < L; ++l) first_ptr[l + 1] += first_ptr[l];
    {
      std::vector<i64> fill(first_ptr.begin(), first_ptr.end() - 1);
      for (i64 r = 0; r < hier.size(); ++r)
        if (hier.count(r) > 0) by_first[static_cast<size_t>(fill[hier[r][0]]++)] = r;
    }
    auto in_hierarchy = [&](const std::vector<i32>& comp) {
      for (i64 k = first_ptr[comp[0]]; k < first_ptr[comp[0] + 1]; ++k) {
        const i64 r = by_first[static_cast<size_t>(k)];
        if (hier.count(r) == static_cast<i64>(comp.size()) &&
            std::equal(comp.begin(), comp.end(), hier[r].data()))
          return true;
      }
      return false;
    };
    // The new components of every instance (in parallel batches of instances, concatenated in instance order).
    struct Scratch {
      std::vector<u8> member, vis;
      std::vector<i32> comp;
    };
    const i64 I = res.instances.size();
    const Schedule sched = schedule(pool, I, (safe_geom->nnz() + L) * 8);
    std::vector<LeafSets> parts(static_cast<size_t>(std::max<i64>(sched.num_batches(I), 1)), LeafSets(L));
    parallel_batches(
        sched, I,
        [L] { return Scratch{std::vector<u8>(static_cast<size_t>(L), 0), std::vector<u8>(static_cast<size_t>(L), 0), {}}; },
        [&](Scratch& s, i64 a, i64 b) {
          LeafSets& part = parts[static_cast<size_t>(a / sched.batch)];
          for (i64 r = a; r < b; ++r) {
            const Span<const i32> leaves = res.instances[r];
            if (leaves.size() <= 1) continue;
            for (i32 l : leaves) s.member[l] = 1;
            for (i32 start : leaves) {
              if (s.vis[start]) continue;
              s.comp.clear();
              s.vis[start] = 1;
              s.comp.push_back(start);
              for (size_t qi = 0; qi < s.comp.size(); ++qi) {
                const i32 u = s.comp[qi];
                for (i64 e = safe_geom->indptr[u]; e < safe_geom->indptr[u + 1]; ++e) {
                  const i32 v = safe_geom->indices[e];
                  if (s.member[v] && !s.vis[v]) {
                    s.vis[v] = 1;
                    s.comp.push_back(v);
                  }
                }
              }
              if (static_cast<i64>(s.comp.size()) < leaves.size()) {
                std::sort(s.comp.begin(), s.comp.end());
                if (!in_hierarchy(s.comp)) part.push_back(s.comp);
              }
            }
            for (i32 l : leaves) {
              s.member[l] = 0;
              s.vis[l] = 0;
            }
          }
        });
    for (const LeafSets& part : parts) res.hierarchy.append(part);
  }
  return res;
}

}  // namespace ov3d
