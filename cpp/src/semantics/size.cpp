// Size prior: floor height, per-region metric extents and the size-prior score factor.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "internal.hpp"
#include "ov3d/semantics.hpp"
#include "ov3d/util.hpp"

namespace ov3d {

using semantics_detail::dynamic_for;

namespace {

constexpr f64 kMinExtent = 0.02;  // extents (m) are clamped to this before taking logs
constexpr f64 kZ90 = 1.645;       // a size range is a 90% interval: mean +- kZ90 standard deviations
constexpr f64 kInf = std::numeric_limits<f64>::infinity();

// The k-th and (k + 1)-th smallest (0-indexed; k + 1 < n) of v[0, n) as a and b; reorders v. From 512 values on,
// one branchless pass first gathers into ``buf`` the values between two order statistics of an evenly spaced
// sample of 128 that bracket rank k with high probability, counting those below; both ranks then are selected
// among them alone, unless the bracket missed one (then from all of v). Exact either way: order statistics do not
// depend on how they are found.
void select_pair(f64* v, i64 n, i64 k, f64& a, f64& b, UninitVector<f64>& buf) {
  if (n >= 512) {
    constexpr i64 S = 128;
    std::array<f64, S> sample;
    for (i64 i = 0; i < S; ++i) sample[i] = v[((2 * i + 1) * n) / (2 * S)];
    // The bracket: sample ranks c -+ (2.5 standard deviations of the sample rank of k, plus 2).
    const f64 f = (static_cast<f64>(k) + 1.0) / static_cast<f64>(n);
    const i64 margin = 2 + static_cast<i64>(2.5 * std::sqrt(static_cast<f64>(S) * f * (1.0 - f)));
    const i64 c = (k * S) / n, r0 = c - margin, r1 = std::min(c + margin, S);
    f64 lo = -kInf, hi = kInf;
    if (r1 < S) {
      std::nth_element(sample.begin(), sample.begin() + r1, sample.end());
      hi = sample[r1];
    }
    if (r0 >= 0) {
      std::nth_element(sample.begin(), sample.begin() + r0, sample.begin() + r1);
      lo = sample[r0];
    }
    if (static_cast<i64>(buf.size()) < n) buf.resize(static_cast<size_t>(n));
    f64* m = buf.data();
    i64 cm = 0, below = 0;
    for (i64 i = 0; i < n; ++i) {
      const f64 x = v[i];
      m[cm] = x;
      cm += (x >= lo) & (x <= hi);
      below += x < lo;
    }
    if (below <= k && below + cm >= k + 2) {
      std::nth_element(m, m + (k - below), m + cm);
      a = m[k - below];
      b = *std::min_element(m + (k - below) + 1, m + cm);
      return;
    }
  }
  std::nth_element(v, v + k, v + n);
  a = v[k];
  b = *std::min_element(v + k + 1, v + n);
}

// The 1st and 99th percentiles of v[0, n) for n > 20, with the linear interpolation of util.hpp's
// percentile(); reorders v. Each tail needs one selection (select_pair).
void percentiles_1_99(f64* v, i64 n, f64& lo, f64& hi, UninitVector<f64>& buf) {
  const f64 h1 = static_cast<f64>(n - 1) * (1.0 / 100.0), h2 = static_cast<f64>(n - 1) * (99.0 / 100.0);
  const i64 k1 = static_cast<i64>(h1), k2 = static_cast<i64>(h2);  // k1 + 2 <= k2 <= n - 2 for n > 20
  f64 a1, b1, a2, b2;
  select_pair(v, n, k1, a1, b1, buf);
  select_pair(v, n, k2, a2, b2, buf);
  lo = a1 + (b1 - a1) * (h1 - static_cast<f64>(k1));
  hi = a2 + (b2 - a2) * (h2 - static_cast<f64>(k2));
}

// Robust range of v[0, n) (n >= 1): min and max for n <= 20, else the 1st and 99th percentiles. Reorders v.
void column_range(f64* v, i64 n, f64& lo, f64& hi, UninitVector<f64>& buf) {
  if (n > 20) {
    percentiles_1_99(v, n, lo, hi, buf);
  } else {
    const auto mm = std::minmax_element(v, v + n);
    lo = *mm.first;
    hi = *mm.second;
  }
}

constexpr i64 kTailMin = 2048;     // regions of at least this many points select their ranges from the tails
constexpr i64 kDenseMin = 16384;   // regions of at least this many points take kSamples samples, the others 64
constexpr i64 kSamples = 256;      // sample points of a region (they choose the tails' pivots)
constexpr i64 kSpan = 1024;        // points per span of the passes (the tails' capacity is checked per span)

// What the robust range (column_range) of one column of n values needs: values strictly < lo_pivot (``lo``) plus the
// count of values == lo_pivot (``eq_lo``), and values strictly > hi_pivot (``hi``) plus the count == hi_pivot
// (``eq_hi``); with lo_pivot = +inf every value is in ``lo``. Counting ties avoids tail overflow on flat planes
// (floors, ceilings, walls) while keeping exact order statistics. Buffers start compact (~n/16) and grow lazily up to
// ``cap`` to avoid large mmap/munmap churn per scene.
struct RangeTails {
  UninitVector<f64> lo, hi;
  f64 *lo_end = nullptr, *hi_end = nullptr;
  i64 eq_lo = 0, eq_hi = 0;
  f64 lo_pivot = kInf, hi_pivot = kInf;
  i64 cap = 0;
  bool dropped = false;
  void reset(i64 n, f64 lo_p, f64 hi_p) {
    cap = lo_p == kInf ? n : n / 4 + kSpan;  // tails hold about 3-6% of the values
    const i64 init = lo_p == kInf ? n : std::min<i64>(cap, std::max<i64>(n / 16 + kSpan, 1024));
    if (static_cast<i64>(lo.size()) < init) lo.resize(static_cast<size_t>(init));
    if (lo_p != kInf && static_cast<i64>(hi.size()) < init) hi.resize(static_cast<size_t>(init));
    lo_end = lo.data();
    hi_end = hi.data();
    eq_lo = 0;
    eq_hi = 0;
    lo_pivot = lo_p;
    hi_pivot = hi_p;
    dropped = false;
  }
  void room(i64 m) {
    if (dropped) return;
    const i64 nlo = lo_end - lo.data(), nhi = hi_end - hi.data();
    if (nlo + m > cap || nhi + m > cap) {
      dropped = true;
      lo_pivot = -kInf;
      hi_pivot = kInf;
      return;
    }
    if (nlo + m > static_cast<i64>(lo.size())) {
      lo.resize(static_cast<size_t>(std::min<i64>(cap, std::max<i64>(nlo + m, static_cast<i64>(lo.size()) * 2))));
      lo_end = lo.data() + nlo;
    }
    if (nhi + m > static_cast<i64>(hi.size())) {
      hi.resize(static_cast<size_t>(std::min<i64>(cap, std::max<i64>(nhi + m, static_cast<i64>(hi.size()) * 2))));
      hi_end = hi.data() + nhi;
    }
  }
  // The range of the n values (exactly column_range's), or false when the tails were dropped or a tail lacks a rank
  // it needs (then the caller computes it from every value). ``lo`` holds values strictly < lo_pivot and ``eq_lo``
  // counts those == lo_pivot; symmetrically for ``hi`` and ``eq_hi``.
  bool range(i64 n, f64& a, f64& b, UninitVector<f64>& buf) {
    if (dropped) return false;
    const i64 nlt = lo_end - lo.data(), ngt = hi_end - hi.data();
    if (lo_pivot == kInf && nlt == n) {
      column_range(lo.data(), n, a, b, buf);
      return true;
    }
    // n >= kTailMin > 20: the ranks of percentiles_1_99
    const f64 h1 = static_cast<f64>(n - 1) * (1.0 / 100.0), h2 = static_cast<f64>(n - 1) * (99.0 / 100.0);
    const i64 k1 = static_cast<i64>(h1), k2 = static_cast<i64>(h2);
    const i64 nle = nlt + eq_lo, nge = ngt + eq_hi;
    const i64 off_ge = n - nge, off_gt = n - ngt;
    if (nle < k1 + 2 || off_ge > k2) return false;
    f64 a1, b1;
    if (k1 + 1 < nlt) {
      select_pair(lo.data(), nlt, k1, a1, b1, buf);
    } else if (k1 < nlt) {
      f64* l = lo.data();
      a1 = *std::max_element(l, l + nlt);
      b1 = lo_pivot;
    } else {
      a1 = lo_pivot;
      b1 = lo_pivot;
    }
    f64 a2, b2;
    if (k2 >= off_gt) {
      select_pair(hi.data(), ngt, k2 - off_gt, a2, b2, buf);
    } else if (k2 + 1 >= off_gt) {
      f64* h = hi.data();
      a2 = hi_pivot;
      b2 = *std::min_element(h, h + ngt);
    } else {
      a2 = hi_pivot;
      b2 = hi_pivot;
    }
    a = a1 + (b1 - a1) * (h1 - static_cast<f64>(k1));
    b = a2 + (b2 - a2) * (h2 - static_cast<f64>(k2));
    return true;
  }
};

// Pivots of the tails from m sample values of a column (reordered): the 4th smallest and largest of 64 samples, the
// 8th of 256 (near the 5th / 95th and the 3rd / 97th percentiles), so that the tails hold the 1st / 99th
// percentiles' ranks with high probability.
void sample_pivots(f64* sample, i64 m, f64& lo_p, f64& hi_p) {
  const i64 a = m == kSamples ? 7 : 3;
  std::nth_element(sample, sample + a, sample + m);
  lo_p = sample[a];
  std::nth_element(sample + a + 1, sample + (m - 1 - a), sample + m);
  hi_p = sample[m - 1 - a];
}

// Working buffers of one extent computation (reused across regions by a worker).
struct ExtentScratch {
  RangeTails t[3];       // z, u, v
  UninitVector<f64> w;   // one whole column (when its tails do not give its range)
  UninitVector<f64> sel;  // select_pair's buffer
  std::array<f64, kSamples> sx, sy, sz, s;  // sample points (x, y, z) and one column's sample values
};

// The extent (region_extents) of the n >= 1 points of a region with the leaves ``leaves``.
// Mean and 2x2 xy covariance are assembled in O(|leaves|) from LeafPoints::sums and LeafPoints::cov via the
// parallel-axis theorem, so principal axes (cos_t, sin_t) are known before scanning any vertices. A single pass
// then collects the exact z, u, v tails, skipping interior leaves whose 3D bounding boxes lie strictly inside
// all three tail pivot intervals (exact order statistics; whole_range falls back on any tail drop/miss).
std::array<f64, 4> region_extent(const LeafPoints& p, const std::vector<i64>& start, Span<const i32> leaves,
                                 i64 n, f64 floor, ExtentScratch& s) {
  const f32 *X = p.x.data(), *Y = p.y.data(), *Z = p.z.data();
  auto spans = [&](auto&& f) {  // f(j0, j1) over the region's points in order
    for (const i32 l : leaves)
      for (i64 j = start[l], end = start[l + 1]; j < end; j += kSpan) f(j, std::min(j + kSpan, end));
  };
  // The robust range of a column whose tails did not give it, from all of its values.
  auto whole_range = [&](auto&& value, f64& a, f64& b) {
    if (static_cast<i64>(s.w.size()) < n) s.w.resize(static_cast<size_t>(n));
    f64* w = s.w.data();
    spans([&](i64 j0, i64 j1) {
      for (i64 j = j0; j < j1; ++j) *w++ = value(j);
    });
    column_range(s.w.data(), n, a, b, s.sel);
  };

  // Mean and principal axes in O(|leaves|) from precomputed per-leaf sums and centered covariances.
  f64 mx = 0.0, my = 0.0, cos_t = 1.0, sin_t = 0.0;
  if (n > 2) {
    for (const i32 l : leaves) {
      const f64* sl = p.sums.row(l);
      mx += sl[0];
      my += sl[1];
    }
    mx /= static_cast<f64>(n);
    my /= static_cast<f64>(n);
    f64 sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (const i32 l : leaves) {
      const f64* sl = p.sums.row(l);
      const f64 nl = sl[3];
      if (!(nl > 0.0)) continue;
      const f64 dx = sl[0] / nl - mx, dy = sl[1] / nl - my;
      const f64* cl = p.cov.row(l);
      sxx += cl[0] + nl * dx * dx;
      sxy += cl[1] + nl * dx * dy;
      syy += cl[2] + nl * dy * dy;
    }
    const f64 theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
    cos_t = std::cos(theta);
    sin_t = std::sin(theta);
  }

  const bool tails = n >= kTailMin;
  const i64 m = n >= kDenseMin ? kSamples : 64;
  RangeTails &tz = s.t[0], &tu = s.t[1], &tv = s.t[2];
  if (!tails) {
    // Small region (n < 2048): single pass collects all z (and u, v if n > 2) directly without tail pivots.
    tz.reset(n, kInf, kInf);
    if (n <= 2) {
      f64* az = tz.lo_end;
      for (const i32 l : leaves)
        for (i64 j = start[l], end = start[l + 1]; j < end; ++j) *az++ = static_cast<f64>(Z[j]);
      tz.lo_end = az;
      f64 lo, hi;
      column_range(tz.lo.data(), n, lo, hi, s.sel);
      return {hi - lo, 0.0, 0.0, hi - floor};
    }
    tu.reset(n, kInf, kInf);
    tv.reset(n, kInf, kInf);
    f64 *az = tz.lo_end, *au = tu.lo_end, *av = tv.lo_end;
    for (const i32 l : leaves) {
      for (i64 j = start[l], end = start[l + 1]; j < end; ++j) {
        *az++ = static_cast<f64>(Z[j]);
        const f64 x = static_cast<f64>(X[j]) - mx, y = static_cast<f64>(Y[j]) - my;
        *au++ = cos_t * x + sin_t * y;
        *av++ = cos_t * y - sin_t * x;
      }
    }
    tz.lo_end = az;
    tu.lo_end = au;
    tv.lo_end = av;
    f64 lo, hi, u0, u1, v0, v1;
    column_range(tz.lo.data(), n, lo, hi, s.sel);
    column_range(tu.lo.data(), n, u0, u1, s.sel);
    column_range(tv.lo.data(), n, v0, v1, s.sel);
    return {hi - lo, std::max(u1 - u0, v1 - v0), std::min(u1 - u0, v1 - v0), hi - floor};
  }

  // Large region (n >= kTailMin > 2): sample m points and pick tail pivots for z, u, v up front.
  {
    i64 k = 0, first = 0;
    for (const i32 l : leaves) {
      const i64 end = first + (start[l + 1] - start[l]);
      for (; k < m; ++k) {
        const i64 pos = ((2 * k + 1) * n) / (2 * m);
        if (pos >= end) break;
        const i64 j = start[l] + (pos - first);
        s.sx[k] = static_cast<f64>(X[j]);
        s.sy[k] = static_cast<f64>(Y[j]);
        s.sz[k] = static_cast<f64>(Z[j]);
      }
      first = end;
    }
  }
  f64 lo_p, hi_p;
  s.s = s.sz;
  sample_pivots(s.s.data(), m, lo_p, hi_p);
  tz.reset(n, lo_p, hi_p);
  for (i64 k = 0; k < m; ++k) s.s[k] = cos_t * (s.sx[k] - mx) + sin_t * (s.sy[k] - my);
  sample_pivots(s.s.data(), m, lo_p, hi_p);
  tu.reset(n, lo_p, hi_p);
  for (i64 k = 0; k < m; ++k) s.s[k] = cos_t * (s.sy[k] - my) - sin_t * (s.sx[k] - mx);
  sample_pivots(s.s.data(), m, lo_p, hi_p);
  tv.reset(n, lo_p, hi_p);

  // Single AABB-pruned pass over leaves: interior leaves strictly inside all 3 pivot intervals are skipped exactly.
  auto push_scalar = [](f64 val, f64 p0, f64 p1, f64*& lo_out, f64*& hi_out, i64& eq0, i64& eq1) {
    if (val <= p0) {
      if (val < p0) *lo_out++ = val;
      else ++eq0;
    }
    if (val >= p1) {
      if (val > p1) *hi_out++ = val;
      else ++eq1;
    }
  };
#if defined(__AVX512F__)
  auto push_vec512 = [](__m512d v, __m512d vp0, __m512d vp1, f64*& lo_out, f64*& hi_out, i64& eq0, i64& eq1) {
    const __mmask8 mle = _mm512_cmp_pd_mask(v, vp0, _CMP_LE_OQ);
    if (mle) {
      const __mmask8 mlt = _mm512_cmp_pd_mask(v, vp0, _CMP_LT_OQ);
      if (mlt) {
        _mm512_mask_compressstoreu_pd(lo_out, mlt, v);
        lo_out += __builtin_popcount(mlt);
      }
      eq0 += __builtin_popcount(static_cast<unsigned>(mle ^ mlt));
    }
    const __mmask8 mge = _mm512_cmp_pd_mask(v, vp1, _CMP_GE_OQ);
    if (mge) {
      const __mmask8 mgt = _mm512_cmp_pd_mask(v, vp1, _CMP_GT_OQ);
      if (mgt) {
        _mm512_mask_compressstoreu_pd(hi_out, mgt, v);
        hi_out += __builtin_popcount(mgt);
      }
      eq1 += __builtin_popcount(static_cast<unsigned>(mge ^ mgt));
    }
  };
#elif defined(__AVX2__)
  auto push_vec256 = [](__m256d v, __m256d vp0, __m256d vp1, f64 p0, f64 p1,
                        f64*& lo_out, f64*& hi_out, i64& eq0, i64& eq1) {
    const int mle = _mm256_movemask_pd(_mm256_cmp_pd(v, vp0, _CMP_LE_OQ));
    const int mge = _mm256_movemask_pd(_mm256_cmp_pd(v, vp1, _CMP_GE_OQ));
    if (mle | mge) {
      alignas(32) f64 tmp[4];
      _mm256_store_pd(tmp, v);
      for (int lane = 0; lane < 4; ++lane) {
        if (mle & (1 << lane)) {
          if (tmp[lane] < p0) *lo_out++ = tmp[lane];
          else ++eq0;
        }
        if (mge & (1 << lane)) {
          if (tmp[lane] > p1) *hi_out++ = tmp[lane];
          else ++eq1;
        }
      }
    }
  };
#endif
  constexpr f64 kPad = 1e-9;
  for (const i32 l : leaves) {
    const i64 l0 = start[l], l1 = start[l + 1];
    if (l0 == l1) continue;
    const f64* b = p.bounds.row(l);  // min_x, max_x, min_y, max_y, min_z, max_z
    bool need_z = !tz.dropped && (b[4] <= tz.lo_pivot || b[5] >= tz.hi_pivot);
    if (need_z && b[4] == b[5]) {
      if (b[4] == tz.lo_pivot) tz.eq_lo += (l1 - l0);
      if (b[4] == tz.hi_pivot) tz.eq_hi += (l1 - l0);
      if (b[4] >= tz.lo_pivot && b[4] <= tz.hi_pivot) need_z = false;
    }
    bool need_u = false, need_v = false;
    if (!tu.dropped || !tv.dropped) {
      const f64 x0 = b[0] - mx, x1 = b[1] - mx, y0 = b[2] - my, y1 = b[3] - my;
      const f64 cx0 = cos_t >= 0.0 ? cos_t * x0 : cos_t * x1;
      const f64 cx1 = cos_t >= 0.0 ? cos_t * x1 : cos_t * x0;
      const f64 sy0 = sin_t >= 0.0 ? sin_t * y0 : sin_t * y1;
      const f64 sy1 = sin_t >= 0.0 ? sin_t * y1 : sin_t * y0;
      if (!tu.dropped) need_u = (cx0 + sy0 - kPad <= tu.lo_pivot) || (cx1 + sy1 + kPad >= tu.hi_pivot);
      if (!tv.dropped) {
        const f64 cy0 = cos_t >= 0.0 ? cos_t * y0 : cos_t * y1;
        const f64 cy1 = cos_t >= 0.0 ? cos_t * y1 : cos_t * y0;
        const f64 sx0 = sin_t >= 0.0 ? -sin_t * x1 : -sin_t * x0;
        const f64 sx1 = sin_t >= 0.0 ? -sin_t * x0 : -sin_t * x1;
        need_v = (cy0 + sx0 - kPad <= tv.lo_pivot) || (cy1 + sx1 + kPad >= tv.hi_pivot);
      }
    }
    if (!need_z && !need_u && !need_v) continue;
    for (i64 j0 = l0; j0 < l1; j0 += kSpan) {
      const i64 j1 = std::min(j0 + kSpan, l1);
      const i64 len = j1 - j0;
      if (need_z) tz.room(len);
      if (need_u) tu.room(len);
      if (need_v) tv.room(len);
      const bool do_z = need_z && !tz.dropped;
      const bool do_u = need_u && !tu.dropped;
      const bool do_v = need_v && !tv.dropped;
      if (!do_z && !do_u && !do_v) break;
      if (do_z && !do_u && !do_v) {
        f64 *az = tz.lo_end, *bz = tz.hi_end;
        i64 ez0 = tz.eq_lo, ez1 = tz.eq_hi;
        const f64 pz0 = tz.lo_pivot, pz1 = tz.hi_pivot;
        i64 j = j0;
#if defined(__AVX512F__)
        const __m512d vpz0 = _mm512_set1_pd(pz0), vpz1 = _mm512_set1_pd(pz1);
        for (; j + 8 <= j1; j += 8) {
          push_vec512(_mm512_cvtps_pd(_mm256_loadu_ps(Z + j)), vpz0, vpz1, az, bz, ez0, ez1);
        }
#elif defined(__AVX2__)
        const __m256d vpz0 = _mm256_set1_pd(pz0), vpz1 = _mm256_set1_pd(pz1);
        for (; j + 4 <= j1; j += 4) {
          push_vec256(_mm256_cvtps_pd(_mm_loadu_ps(Z + j)), vpz0, vpz1, pz0, pz1, az, bz, ez0, ez1);
        }
#endif
        for (; j < j1; ++j) push_scalar(static_cast<f64>(Z[j]), pz0, pz1, az, bz, ez0, ez1);
        tz.lo_end = az;
        tz.hi_end = bz;
        tz.eq_lo = ez0;
        tz.eq_hi = ez1;
      } else {
        f64 *az = tz.lo_end, *bz = tz.hi_end;
        f64 *au = tu.lo_end, *bu = tu.hi_end;
        f64 *av = tv.lo_end, *bv = tv.hi_end;
        i64 ez0 = tz.eq_lo, ez1 = tz.eq_hi;
        i64 eu0 = tu.eq_lo, eu1 = tu.eq_hi;
        i64 ev0 = tv.eq_lo, ev1 = tv.eq_hi;
        const f64 pz0 = do_z ? tz.lo_pivot : -kInf, pz1 = do_z ? tz.hi_pivot : kInf;
        const f64 pu0 = do_u ? tu.lo_pivot : -kInf, pu1 = do_u ? tu.hi_pivot : kInf;
        const f64 pv0 = do_v ? tv.lo_pivot : -kInf, pv1 = do_v ? tv.hi_pivot : kInf;
        i64 j = j0;
#if defined(__AVX512F__)
        const __m512d vmx = _mm512_set1_pd(mx), vmy = _mm512_set1_pd(my);
        const __m512d vcos = _mm512_set1_pd(cos_t), vsin = _mm512_set1_pd(sin_t);
        const __m512d vpz0 = _mm512_set1_pd(pz0), vpz1 = _mm512_set1_pd(pz1);
        const __m512d vpu0 = _mm512_set1_pd(pu0), vpu1 = _mm512_set1_pd(pu1);
        const __m512d vpv0 = _mm512_set1_pd(pv0), vpv1 = _mm512_set1_pd(pv1);
        for (; j + 8 <= j1; j += 8) {
          if (do_z) push_vec512(_mm512_cvtps_pd(_mm256_loadu_ps(Z + j)), vpz0, vpz1, az, bz, ez0, ez1);
          const __m512d vx = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(X + j)), vmx);
          const __m512d vy = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(Y + j)), vmy);
          if (do_u) {
            const __m512d vu = _mm512_add_pd(_mm512_mul_pd(vcos, vx), _mm512_mul_pd(vsin, vy));
            push_vec512(vu, vpu0, vpu1, au, bu, eu0, eu1);
          }
          if (do_v) {
            const __m512d vv = _mm512_sub_pd(_mm512_mul_pd(vcos, vy), _mm512_mul_pd(vsin, vx));
            push_vec512(vv, vpv0, vpv1, av, bv, ev0, ev1);
          }
        }
#elif defined(__AVX2__)
        const __m256d vmx = _mm256_set1_pd(mx), vmy = _mm256_set1_pd(my);
        const __m256d vcos = _mm256_set1_pd(cos_t), vsin = _mm256_set1_pd(sin_t);
        const __m256d vpz0 = _mm256_set1_pd(pz0), vpz1 = _mm256_set1_pd(pz1);
        const __m256d vpu0 = _mm256_set1_pd(pu0), vpu1 = _mm256_set1_pd(pu1);
        const __m256d vpv0 = _mm256_set1_pd(pv0), vpv1 = _mm256_set1_pd(pv1);
        for (; j + 4 <= j1; j += 4) {
          if (do_z) push_vec256(_mm256_cvtps_pd(_mm_loadu_ps(Z + j)), vpz0, vpz1, pz0, pz1, az, bz, ez0, ez1);
          const __m256d vx = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(X + j)), vmx);
          const __m256d vy = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(Y + j)), vmy);
          if (do_u) {
            const __m256d vu = _mm256_add_pd(_mm256_mul_pd(vcos, vx), _mm256_mul_pd(vsin, vy));
            push_vec256(vu, vpu0, vpu1, pu0, pu1, au, bu, eu0, eu1);
          }
          if (do_v) {
            const __m256d vv = _mm256_sub_pd(_mm256_mul_pd(vcos, vy), _mm256_mul_pd(vsin, vx));
            push_vec256(vv, vpv0, vpv1, pv0, pv1, av, bv, ev0, ev1);
          }
        }
#endif
        for (; j < j1; ++j) {
          if (do_z) push_scalar(static_cast<f64>(Z[j]), pz0, pz1, az, bz, ez0, ez1);
          const f64 x = static_cast<f64>(X[j]) - mx, y = static_cast<f64>(Y[j]) - my;
          if (do_u) push_scalar(cos_t * x + sin_t * y, pu0, pu1, au, bu, eu0, eu1);
          if (do_v) push_scalar(cos_t * y - sin_t * x, pv0, pv1, av, bv, ev0, ev1);
        }
        if (do_z) { tz.lo_end = az; tz.hi_end = bz; tz.eq_lo = ez0; tz.eq_hi = ez1; }
        if (do_u) { tu.lo_end = au; tu.hi_end = bu; tu.eq_lo = eu0; tu.eq_hi = eu1; }
        if (do_v) { tv.lo_end = av; tv.hi_end = bv; tv.eq_lo = ev0; tv.eq_hi = ev1; }
      }
    }
  }

  f64 lo, hi, u0, u1, v0, v1;
  if (!tz.range(n, lo, hi, s.sel)) whole_range([&](i64 j) { return static_cast<f64>(Z[j]); }, lo, hi);
  auto u_at = [&](i64 j) { return cos_t * (static_cast<f64>(X[j]) - mx) + sin_t * (static_cast<f64>(Y[j]) - my); };
  auto v_at = [&](i64 j) { return cos_t * (static_cast<f64>(Y[j]) - my) - sin_t * (static_cast<f64>(X[j]) - mx); };
  if (!tu.range(n, u0, u1, s.sel)) whole_range(u_at, u0, u1);
  if (!tv.range(n, v0, v1, s.sel)) whole_range(v_at, v0, v1);
  return {hi - lo, std::max(u1 - u0, v1 - v0), std::min(u1 - u0, v1 - v0), hi - floor};
}

}  // namespace

f64 floor_height(const f32* vertices, i64 num_vertices, f64 q) {
  std::vector<f64> z(static_cast<size_t>(num_vertices));
  for (i64 i = 0; i < num_vertices; ++i) z[i] = static_cast<f64>(vertices[3 * i + 2]);
  return percentile(z, q);
}

void height_percentiles(const f32* vertices, i64 num_vertices, f64 q_lo, f64 q_hi, f64 out[2]) {
  if (num_vertices <= 0) throw ValueError("percentile of an empty array");
  if (!(q_lo >= 0.0 && q_lo <= 100.0) || !(q_hi >= 0.0 && q_hi <= 100.0))
    throw ValueError("percentile must be in [0, 100]");
  auto fallback = [&] {
    std::vector<f64> z(static_cast<size_t>(num_vertices));
    for (i64 i = 0; i < num_vertices; ++i) z[i] = static_cast<f64>(vertices[3 * i + 2]);
    out[0] = percentile(z, q_lo);
    out[1] = percentile(z, q_hi);
  };
  if (num_vertices < 4096 || q_lo > 20.0 || q_hi < 80.0) {
    fallback();
    return;
  }
  std::array<f64, kSamples> sample;
  for (i64 i = 0; i < kSamples; ++i) {
    const f64 v = static_cast<f64>(vertices[3 * (((2 * i + 1) * num_vertices) / (2 * kSamples)) + 2]);
    if (std::isnan(v)) throw ValueError("percentile of NaN values");
    sample[static_cast<size_t>(i)] = v;
  }
  const i64 idx_lo = std::min<i64>(kSamples - 1, static_cast<i64>((q_lo + 4.0) * kSamples / 100.0));
  const i64 idx_hi = std::max<i64>(0, static_cast<i64>((q_hi - 4.0) * kSamples / 100.0));
  std::nth_element(sample.begin(), sample.begin() + idx_lo, sample.end());
  const f64 lo_p = sample[static_cast<size_t>(idx_lo)];
  std::nth_element(sample.begin() + idx_lo, sample.begin() + idx_hi, sample.end());
  const f64 hi_p = sample[static_cast<size_t>(idx_hi)];
  const i64 cap = num_vertices / 4 + 1024;
  std::vector<f64> lo_tail, hi_tail;
  lo_tail.reserve(static_cast<size_t>(std::min<i64>(cap, num_vertices / 10 + 1024)));
  hi_tail.reserve(static_cast<size_t>(std::min<i64>(cap, num_vertices / 10 + 1024)));
  bool dropped = false;
  for (i64 i = 0; i < num_vertices; ++i) {
    const f64 v = static_cast<f64>(vertices[3 * i + 2]);
    if (std::isnan(v)) throw ValueError("percentile of NaN values");
    if (!dropped) {
      if (v <= lo_p) {
        if (static_cast<i64>(lo_tail.size()) >= cap) {
          dropped = true;
        } else {
          lo_tail.push_back(v);
        }
      }
      if (!dropped && v >= hi_p) {
        if (static_cast<i64>(hi_tail.size()) >= cap) {
          dropped = true;
        } else {
          hi_tail.push_back(v);
        }
      }
    }
  }
  if (dropped) {
    fallback();
    return;
  }
  const f64 h1 = static_cast<f64>(num_vertices - 1) * (q_lo / 100.0);
  const f64 h2 = static_cast<f64>(num_vertices - 1) * (q_hi / 100.0);
  const i64 k1 = static_cast<i64>(h1), k2 = static_cast<i64>(h2);
  const i64 nlo = static_cast<i64>(lo_tail.size()), nhi = static_cast<i64>(hi_tail.size());
  const i64 off = num_vertices - nhi;
  if (nlo < k1 + 2 || off > k2) {
    fallback();
    return;
  }
  std::nth_element(lo_tail.begin(), lo_tail.begin() + k1, lo_tail.end());
  const f64 lo1 = lo_tail[static_cast<size_t>(k1)];
  const f64 hi1 = *std::min_element(lo_tail.begin() + k1 + 1, lo_tail.end());
  out[0] = lo1 + (hi1 - lo1) * (h1 - static_cast<f64>(k1));
  const i64 rk2 = k2 - off;
  std::nth_element(hi_tail.begin(), hi_tail.begin() + rk2, hi_tail.end());
  const f64 lo2 = hi_tail[static_cast<size_t>(rk2)];
  if (rk2 + 1 >= nhi) {
    out[1] = lo2;
  } else {
    const f64 hi2 = *std::min_element(hi_tail.begin() + rk2 + 1, hi_tail.end());
    out[1] = lo2 + (hi2 - lo2) * (h2 - static_cast<f64>(k2));
  }
}

LeafPoints leaf_points(const f32* vertices, i64 num_vertices, const Partition& partition, ThreadPool* pool) {
  const i32 L = partition.num_leaves;
  if (static_cast<i64>(partition.point_to_leaf.size()) != num_vertices)
    throw ValueError("partition and vertex count do not match");
  if (!partition.indexed()) throw ValueError("leaf_points needs an indexed partition");
  const std::vector<i64>& start = partition.leaf_start;
  const std::vector<i32>& order = partition.leaf_vertices;
  LeafPoints pts;
  pts.x.resize(order.size());
  pts.y.resize(order.size());
  pts.z.resize(order.size());
  pts.finite.resize(static_cast<size_t>(L));
  pts.sums = Mat<f64>(L, 4);
  pts.bounds = Mat<f64>(L, 6);
  pts.cov = Mat<f64>(L, 3);
  parallel_for(pool, 0, L, 16, [&](i64 a, i64 b) {
    for (i64 l = a; l < b; ++l) {
      bool finite = true;
      f64 acc[4] = {0.0, 0.0, 0.0, 0.0};  // the leaf's vertices in ascending order
      f64 bnd[6] = {kInf, -kInf, kInf, -kInf, kInf, -kInf};
      const i64 j0 = start[l], j1 = start[l + 1];
      for (i64 j = j0; j < j1; ++j) {
        const f32* q = vertices + 3 * static_cast<i64>(order[j]);
        const f64 qx = static_cast<f64>(q[0]), qy = static_cast<f64>(q[1]), qz = static_cast<f64>(q[2]);
        pts.x[j] = q[0];
        pts.y[j] = q[1];
        pts.z[j] = q[2];
        finite = finite && std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]);
        acc[0] += qx;
        acc[1] += qy;
        acc[2] += qz;
        acc[3] += 1.0;
        if (qx < bnd[0]) bnd[0] = qx;
        if (qx > bnd[1]) bnd[1] = qx;
        if (qy < bnd[2]) bnd[2] = qy;
        if (qy > bnd[3]) bnd[3] = qy;
        if (qz < bnd[4]) bnd[4] = qz;
        if (qz > bnd[5]) bnd[5] = qz;
      }
      pts.finite[l] = finite;
      std::copy_n(acc, 4, pts.sums.row(l));
      std::copy_n(bnd, 6, pts.bounds.row(l));
      f64 cov[3] = {0.0, 0.0, 0.0};
      if (finite && j1 - j0 > 1) {
        const f64 lx = acc[0] / acc[3], ly = acc[1] / acc[3];
        for (i64 j = j0; j < j1; ++j) {
          const f64 dx = static_cast<f64>(pts.x[j]) - lx, dy = static_cast<f64>(pts.y[j]) - ly;
          cov[0] += dx * dx;
          cov[1] += dx * dy;
          cov[2] += dy * dy;
        }
      }
      std::copy_n(cov, 3, pts.cov.row(l));
    }
  });
  return pts;
}

Mat<f64> region_extents(const LeafPoints& points, const Partition& partition, const LeafSets& regions, f64 floor,
                        ThreadPool* pool) {
  regions.check_indptr("regions");
  const i32 L = partition.num_leaves;
  if (!partition.indexed() || points.x.size() != partition.leaf_vertices.size() ||
      static_cast<i64>(points.finite.size()) != L)
    throw ValueError("leaf points and partition do not match");
  if (regions.num_leaves != L) throw ValueError("regions must be defined over the partition's leaves");
  const std::vector<i64>& start = partition.leaf_start;
  const i64 P = regions.size();
  std::vector<i64> count(static_cast<size_t>(P), 0);
  std::vector<i64> by_size;
  by_size.reserve(P);
  std::unordered_map<std::string_view, i64> first_row;
  first_row.reserve(P);
  std::vector<std::pair<i64, i64>> duplicates;
  for (i64 r = 0; r < P; ++r) {
    const auto row = regions[r];
    for (i32 l : row) {
      if (l < 0 || l >= L) throw ValueError("region leaf index out of range");
      count[r] += start[l + 1] - start[l];
    }
    if (count[r] == 0) throw ValueError("region without vertices (extent of an empty point set)");
    // Distinct proposal sources may have identical leaf lists. The key borrows the
    // immutable list, including its order, so each reuse has the same vertex summation order.
    const std::string_view key(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(i32));
    const auto [it, inserted] = first_row.emplace(key, r);
    if (inserted) by_size.push_back(r);
    else duplicates.emplace_back(r, it->second);
  }
  // Largest distinct regions first for load balance.
  std::stable_sort(by_size.begin(), by_size.end(), [&](i64 a, i64 b) { return count[a] > count[b]; });
  Mat<f64> out(P, 4, 0.0);
  dynamic_for(pool, by_size.size(), [] { return ExtentScratch(); }, [&](ExtentScratch& s, i64 k) {
    const i64 r = by_size[k];
    for (i32 l : regions[r])
      if (!points.finite[l]) throw ValueError("vertices must be finite");
    const auto e = region_extent(points, start, regions[r], count[r], floor, s);
    for (int c = 0; c < 4; ++c) out(r, c) = e[c];
  });
  for (const auto& [row, first] : duplicates) std::copy_n(out.row(first), 4, out.row(row));
  return out;
}

Mat<f64> region_centroids(const Mat<f64>& leaf_sum, const LeafSets& regions) {
  regions.check_indptr("regions");
  const i64 L = leaf_sum.rows;
  if (regions.num_leaves != L || leaf_sum.cols != 4)
    throw ValueError("regions and leaf position sums must use the same partition");
  const i64 P = regions.size();
  Mat<f64> out(P, 3, 0.0);
  for (i64 r = 0; r < P; ++r) {
    f64 acc[4] = {0.0, 0.0, 0.0, 0.0};
    for (i32 l : regions[r]) {
      if (l < 0 || l >= L) throw ValueError("region leaf index out of range");
      for (int k = 0; k < 4; ++k) acc[k] += leaf_sum(l, k);
    }
    if (!(acc[3] > 0)) throw ValueError("region without vertices (centroid of an empty point set)");
    for (int k = 0; k < 3; ++k) out(r, k) = acc[k] / acc[3];
  }
  return out;
}

Mat<f64> size_factor(const Mat<f64>& extents, const Mat<f64>& ranges, f64 strength, f64 dof, ThreadPool* pool) {
  if (extents.cols < 4) throw ValueError("extents must be (P, 4)");
  if (ranges.cols < 8) throw ValueError("size ranges must be (C, 8)");
  if (!(dof > 0)) throw ValueError("size dof must be > 0");
  const i64 P = extents.rows, C = ranges.rows;
  Mat<f64> out(P, C, 1.0);
  // Known classes: all range values finite. The others keep a factor of exactly 1.
  std::vector<i64> known;
  for (i64 c = 0; c < C; ++c) {
    bool finite = true;
    for (i64 j = 0; j < ranges.cols; ++j) finite = finite && std::isfinite(ranges(c, j));
    if (finite) known.push_back(c);
  }
  const i64 K = static_cast<i64>(known.size());
  if (K == 0) return out;
  // Per class and feature (log height, log length, log width, top above the floor) the mean and the
  // inverse of dof times the variance of a distribution whose 90% interval is the size range.
  // The log features use lo >= kMinExtent and hi >= 1.2 lo; sd >= 0.15 (logs) and >= 0.1 m (top).
  std::vector<std::array<f64, 4>> mean(static_cast<size_t>(K)), inv(static_cast<size_t>(K));
  for (i64 i = 0; i < K; ++i) {
    const f64* r = ranges.row(known[i]);
    f64 sd[4];
    for (int f = 0; f < 3; ++f) {
      const f64 lo = std::max(r[2 * f], kMinExtent);
      const f64 hi = std::max(r[2 * f + 1], 1.2 * lo);
      mean[i][f] = (std::log(lo) + std::log(hi)) / 2;
      sd[f] = std::max((std::log(hi) - std::log(lo)) / (2 * kZ90), 0.15);
    }
    mean[i][3] = (r[6] + r[7]) / 2;
    sd[3] = std::max((r[7] - r[6]) / (2 * kZ90), 0.1);
    for (int f = 0; f < 4; ++f) inv[i][f] = 1.0 / (sd[f] * sd[f] * dof);
  }
  // Per region, with z = (feature - mean) / sd: ll = -(dof + 1) / 2 * sum log(1 + z^2 / dof) (as one log of the
  // product); factor = exp(strength * (ll - max ll)).
  const f64 coef = -0.5 * (dof + 1);
  parallel_for(pool, 0, P, 32, [&](i64 begin, i64 end) {
    std::vector<f64> ll(static_cast<size_t>(K));
    for (i64 p = begin; p < end; ++p) {
      const f64* e = extents.row(p);
      const f64 feat[4] = {std::log(std::max(e[0], kMinExtent)), std::log(std::max(e[1], kMinExtent)),
                           std::log(std::max(e[2], kMinExtent)), e[3]};
      f64 top = -std::numeric_limits<f64>::infinity();
      for (i64 i = 0; i < K; ++i) {
        f64 d[4];
        for (int f = 0; f < 4; ++f) {
          const f64 t = feat[f] - mean[i][f];
          d[f] = t * t * inv[i][f];
        }
        ll[i] = coef * std::log((1 + d[0]) * (1 + d[1]) * (1 + d[2]) * (1 + d[3]));
        top = std::max(top, ll[i]);
      }
      f64* o = out.row(p);
      for (i64 i = 0; i < K; ++i) o[known[i]] = std::exp(strength * (ll[i] - top));
    }
  });
  return out;
}

void apply_size_factor(Mat<f64>& sums, const Mat<f64>& extents, const Mat<f64>& ranges, f64 strength, f64 dof,
                       ThreadPool* pool) {
  if (extents.cols < 4) throw ValueError("extents must be (P, 4)");
  if (ranges.cols < 8) throw ValueError("size ranges must be (C, 8)");
  if (!(dof > 0)) throw ValueError("size dof must be > 0");
  const i64 P = extents.rows, C = ranges.rows;
  if (sums.rows != P || sums.cols != C) throw ValueError("sums must match (P, C)");
  std::vector<i64> known;
  for (i64 c = 0; c < C; ++c) {
    bool finite = true;
    for (i64 j = 0; j < ranges.cols; ++j) finite = finite && std::isfinite(ranges(c, j));
    if (finite) known.push_back(c);
  }
  const i64 K = static_cast<i64>(known.size());
  if (K == 0) return;
  std::vector<std::array<f64, 4>> mean(static_cast<size_t>(K)), inv(static_cast<size_t>(K));
  for (i64 i = 0; i < K; ++i) {
    const f64* r = ranges.row(known[i]);
    f64 sd[4];
    for (int f = 0; f < 3; ++f) {
      const f64 lo = std::max(r[2 * f], kMinExtent);
      const f64 hi = std::max(r[2 * f + 1], 1.2 * lo);
      mean[i][f] = (std::log(lo) + std::log(hi)) / 2;
      sd[f] = std::max((std::log(hi) - std::log(lo)) / (2 * kZ90), 0.15);
    }
    mean[i][3] = (r[6] + r[7]) / 2;
    sd[3] = std::max((r[7] - r[6]) / (2 * kZ90), 0.1);
    for (int f = 0; f < 4; ++f) inv[i][f] = 1.0 / (sd[f] * sd[f] * dof);
  }
  const f64 coef = -0.5 * (dof + 1);
  parallel_for(pool, 0, P, 32, [&](i64 begin, i64 end) {
    std::vector<f64> ll(static_cast<size_t>(K));
    for (i64 p = begin; p < end; ++p) {
      f64* srow = sums.row(p);
      bool any_nz = false;
      for (i64 i = 0; i < K; ++i) {
        if (srow[known[i]] != 0.0) {
          any_nz = true;
          break;
        }
      }
      if (!any_nz) continue;
      const f64* e = extents.row(p);
      const f64 feat[4] = {std::log(std::max(e[0], kMinExtent)), std::log(std::max(e[1], kMinExtent)),
                           std::log(std::max(e[2], kMinExtent)), e[3]};
      f64 top = -std::numeric_limits<f64>::infinity();
      for (i64 i = 0; i < K; ++i) {
        f64 d[4];
        for (int f = 0; f < 4; ++f) {
          const f64 t = feat[f] - mean[i][f];
          d[f] = t * t * inv[i][f];
        }
        ll[i] = coef * std::log((1 + d[0]) * (1 + d[1]) * (1 + d[2]) * (1 + d[3]));
        top = std::max(top, ll[i]);
      }
      for (i64 i = 0; i < K; ++i) {
        const i64 c = known[i];
        if (srow[c] != 0.0) srow[c] *= std::exp(strength * (ll[i] - top));
      }
    }
  });
}

}  // namespace ov3d
