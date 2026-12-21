// Consensus: geometric_adjacency and crease_fraction.
#include <algorithm>
#include <cmath>
#include <utility>

#include "internal.hpp"
#include "ov3d/consensus.hpp"

namespace ov3d {
using namespace consensus_internal;

namespace {

inline f64 dot3(const f64* a, const f64* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

}  // namespace

// geometric_adjacency
CsrPattern geometric_adjacency(const CsrPattern& adjacency, const Partition& partition, const f32* vertices,
                               const f32* normals, const std::vector<f64>& leaf_size, f64 smooth_angle_deg,
                               ThreadPool* pool) {
  if (!std::isfinite(smooth_angle_deg) || !(0 <= smooth_angle_deg && smooth_angle_deg <= 180))
    throw ValueError("smooth_angle_deg must be finite and in [0, 180]");
  const i64 L = static_cast<i64>(leaf_size.size());

  // centroid / normal = per-leaf float64 sums of the vertices / normals divided by max(leaf_size, 1), every
  // leaf summed in increasing vertex order (the partition's leaf-major index), independently of the thread count.
  const std::vector<i64>& start = partition.leaf_start;
  const std::vector<i32>& order = partition.leaf_vertices;
  const i64 nl = num_blocks(pool, L, 256);
  auto llo = [L, nl](i64 b) { return L * b / nl; };
  std::vector<f64> sums(static_cast<size_t>(6 * L), 0.0);  // [leaf][channel]: x, y, z, nx, ny, nz
  parallel_for(pool, 0, nl, 1, [&](i64 b0, i64 b1) {
    for (i64 l = llo(b0), e = llo(b1); l < e; ++l) {
      f64 acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (i64 j = start[l]; j < start[l + 1]; ++j) {
        const i64 i = order[j];
        for (int k = 0; k < 3; ++k) {
          acc[k] += static_cast<f64>(vertices[3 * i + k]);
          acc[3 + k] += static_cast<f64>(normals[3 * i + k]);
        }
      }
      std::copy(acc, acc + 6, sums.begin() + 6 * l);
    }
  });
  std::vector<f64> centroid(static_cast<size_t>(3 * L)), normal(static_cast<size_t>(3 * L));
  std::vector<u8> valid(static_cast<size_t>(L));
  for (i64 l = 0; l < L; ++l) {
    const f64 denom = std::max(leaf_size[l], 1.0);
    f64 c[3], n[3];
    for (int k = 0; k < 3; ++k) {
      c[k] = sums[6 * l + k] / denom;
      n[k] = sums[6 * l + 3 + k] / denom;
    }
    const f64 norm = std::sqrt(dot3(n, n));
    const bool ok = leaf_size[l] > 0 && std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]) &&
                    std::isfinite(n[0]) && std::isfinite(n[1]) && std::isfinite(n[2]) && norm > 1e-9;
    valid[l] = ok;
    for (int k = 0; k < 3; ++k) {
      centroid[3 * l + k] = c[k];
      normal[3 * l + k] = ok ? n[k] / norm : 0.0;
    }
  }

  constexpr f64 kPi = 3.141592653589793;
  const f64 cos_limit = std::cos(smooth_angle_deg * (kPi / 180.0));
  // Symmetric in (r, c): negating both differences and swapping the factors of a product are exact.
  auto safe_pair = [&](i64 r, i64 c) {
    if (r == c || !valid[r] || !valid[c]) return false;
    const f64* cr = &centroid[3 * r];
    const f64* cc = &centroid[3 * c];
    const f64 d[3] = {cr[0] - cc[0], cr[1] - cc[1], cr[2] - cc[2]};
    const f64 distance = std::sqrt(dot3(d, d));
    if (!std::isfinite(distance) || !(distance > 1e-9)) return false;  // ``reliable``
    const f64* nr = &normal[3 * r];
    const f64* nc = &normal[3 * c];
    const f64 dn[3] = {nr[0] - nc[0], nr[1] - nc[1], nr[2] - nc[2]};
    const f64 convexity = dot3(dn, d) / distance;
    const f64 cosine = std::clamp(dot3(nr, nc), -1.0, 1.0);
    return convexity >= 0 || cosine >= cos_limit;
  };
  std::vector<u8> keep(adjacency.indices.size(), 0);
  parallel_for(pool, 0, L, std::max<i64>(256, L / 64), [&](i64 a, i64 b) {
    for (i64 r = a; r < b; ++r)
      for (i64 e = adjacency.indptr[r]; e < adjacency.indptr[r + 1]; ++e) keep[e] = safe_pair(r, adjacency.indices[e]);
  });
  CsrPattern out;
  out.rows = out.cols = L;
  out.indptr.assign(static_cast<size_t>(L) + 1, 0);
  for (i64 r = 0; r < L; ++r) {
    for (i64 e = adjacency.indptr[r]; e < adjacency.indptr[r + 1]; ++e)
      if (keep[e]) out.indices.push_back(adjacency.indices[e]);
    out.indptr[r + 1] = static_cast<i64>(out.indices.size());
  }
  return out;
}

// crease_fraction:
//   contact[a, b] = number of mesh edges joining leaves a != b (both orientations)
//   total[p]  = sum over leaves i in p, j not in p of contact[i, j]
//   smooth[p] = same restricted to safe[i, j]
//   result    = (total - smooth) / total, 1 where total == 0
std::vector<f64> crease_fraction(const LeafSets& membership, const Csr<i64>& contacts, const CsrPattern& safe,
                                 ThreadPool* pool) {
  const i32 L = membership.num_leaves;
  const i64 P = membership.size();
  std::vector<f64> out(static_cast<size_t>(P), 1.0);
  if (P == 0) return out;
  const size_t E = contacts.indices.size();
  std::vector<u8> csafe(E, 0);
  parallel_for(pool, 0, L, 64, [&](i64 a, i64 b) {
    for (i64 l = a; l < b; ++l) {
      i64 se = safe.indptr[l];
      const i64 send = safe.indptr[l + 1];
      for (i64 e = contacts.indptr[l]; e < contacts.indptr[l + 1] && se < send; ++e) {
        const i32 nb = contacts.indices[e];
        while (se < send && safe.indices[se] < nb) ++se;
        if (se < send && safe.indices[se] == nb) {
          csafe[e] = 1;
          ++se;
        }
      }
    }
  });
  parallel_for(pool, 0, P, region_grain(pool, P), [&](i64 a, i64 b) {
    std::vector<u8> inside(static_cast<size_t>(L), 0);
    for (i64 p = a; p < b; ++p) {
      const Span<const i32> leaves = membership[p];
      for (const i32 l : leaves) inside[l] = 1;
      i64 total = 0, smooth = 0;
      for (const i32 l : leaves)
        for (i64 e = contacts.indptr[l]; e < contacts.indptr[l + 1]; ++e) {
          if (inside[contacts.indices[e]]) continue;
          total += contacts.data[e];
          if (csafe[e]) smooth += contacts.data[e];
        }
      for (const i32 l : leaves) inside[l] = 0;
      if (total > 0) out[p] = static_cast<f64>(total - smooth) / static_cast<f64>(total);
    }
  });
  return out;
}

}  // namespace ov3d
