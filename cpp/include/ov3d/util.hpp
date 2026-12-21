// Small numeric helpers shared by the modules of the C++ core.
//
// Conventions: results must be deterministic and must not depend on the number of threads, so ties
// are always broken by index and float reductions run in a fixed order. Inputs are expected to be
// finite (callers validate them); helpers that sort or select reject NaN instead of producing an
// unspecified order.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <vector>

#include "ov3d/common.hpp"

namespace ov3d {

// count / n (0 / 0 is NaN, like the mean of an empty boolean array).
inline f64 fraction(i64 count, i64 n) { return static_cast<f64>(count) / static_cast<f64>(n); }

// x ** p, with exact fast paths for the exponents the configurations use.
inline f64 power(f64 x, f64 p) {
  if (p == 1.0) return x;
  if (p == 2.0) return x * x;
  if (p == 0.5) return std::sqrt(x);
  if (p == 0.0) return 1.0;
  return std::pow(x, p);
}

// Index of the first maximum of a[0..n) (strict >, so ties go to the lowest index); 0 when n == 0.
template <class T>
inline i64 argmax(const T* a, i64 n) {
  i64 best = 0;
  for (i64 i = 1; i < n; ++i) {
    if (a[i] > a[best]) best = i;
  }
  return best;
}

// Strict weak order for sort keys: NaN after every number (a plain < is not an order with NaN keys).
template <class T>
inline bool total_less(T a, T b) {
  if constexpr (std::is_floating_point<T>::value) {
    if (std::isnan(a)) return false;
    if (std::isnan(b)) return true;
  }
  return a < b;
}

// Indices that sort a[0..n) ascending; equal keys keep their index order.
template <class T>
inline std::vector<i64> argsort(const T* a, i64 n) {
  std::vector<i64> idx(static_cast<size_t>(n));
  std::iota(idx.begin(), idx.end(), i64{0});
  std::stable_sort(idx.begin(), idx.end(), [a](i64 i, i64 j) { return total_less(a[i], a[j]); });
  return idx;
}

// The q-th percentile (0 <= q <= 100) with linear interpolation between the closest ranks (numpy's
// default method). ``values`` is reordered. Empty input, NaN values or q outside [0, 100] raise
// ValueError.
inline f64 percentile(std::vector<f64>& values, f64 q) {
  if (values.empty()) throw ValueError("percentile of an empty array");
  if (!(q >= 0.0 && q <= 100.0)) throw ValueError("percentile must be in [0, 100]");
  for (f64 x : values) {
    if (std::isnan(x)) throw ValueError("percentile of NaN values");
  }
  const f64 h = (static_cast<f64>(values.size()) - 1.0) * (q / 100.0);
  const size_t k = static_cast<size_t>(h);
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(k), values.end());
  const f64 lo = values[k];
  if (k + 1 >= values.size()) return lo;
  const f64 hi = *std::min_element(values.begin() + static_cast<std::ptrdiff_t>(k + 1), values.end());
  return lo + (hi - lo) * (h - static_cast<f64>(k));
}

// Median of integers in float64 (the mean of the two middle values for an even count); NaN if empty.
inline f64 median(std::vector<i64> values) {
  if (values.empty()) return std::nan("");
  const size_t m = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(m), values.end());
  const f64 upper = static_cast<f64>(values[m]);
  if (values.size() % 2 == 1) return upper;
  const f64 lower = static_cast<f64>(*std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(m)));
  return 0.5 * (lower + upper);
}

}  // namespace ov3d
