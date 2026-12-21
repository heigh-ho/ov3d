// Correspondence algebra: region_evidence.
#include <algorithm>
#include <cmath>
#include <utility>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "internal.hpp"
#include "ov3d/consensus.hpp"
#include "ov3d/util.hpp"

namespace ov3d {
using namespace consensus_internal;

static f64 fit_weight(f64 iou, i32 exponent) {
  if (exponent == 2) return iou * iou;
  return exponent == 1 ? iou : 1.0;
}

std::pair<Mat<f64>, std::vector<f64>> region_evidence(const CorrIndex& ix, const LeafSets& regions, i32 num_classes,
                                                      i32 iou_power, i32 iou_mass_power, const ViewWeight& weight,
                                                      ThreadPool* pool,
                                                      bool power_mean, f64 view_share_power,
                                                      const std::vector<f64>* leaf_size) {
  if (iou_power < 0 || iou_power > 2) throw ValueError("iou_power must be 0, 1 or 2");
  if (iou_mass_power < 0 || iou_mass_power > 2) throw ValueError("iou_mass_power must be 0, 1 or 2");
  const bool shared_weights = iou_mass_power == iou_power;
  if (num_classes < 0) throw ValueError("num_classes must be non-negative");
  if (!(view_share_power >= 0) || !std::isfinite(view_share_power))
    throw ValueError("view_share_power must be finite and >= 0");
  const bool share = view_share_power > 0;
  if (share && !leaf_size) throw ValueError("view_share_power needs the leaf sizes");
  check_view_weight(weight);
  const CorrList& corr = ix.corr;
  const i64 V = static_cast<i64>(corr.size()), P = regions.size(), C = num_classes;
  std::pair<Mat<f64>, std::vector<f64>> out{Mat<f64>(P, C, 0.0), std::vector<f64>(static_cast<size_t>(P), 0.0)};
  if (P == 0 || V == 0) return out;
  // The square-root power mean accumulates sqrt(posterior): one transformed copy of every view's posteriors.
  std::vector<Mat<f32>> rooted(power_mean ? static_cast<size_t>(V) : 0);
  if (power_mean) {
    parallel_for(pool, 0, V, 1, [&](i64 a, i64 b) {
      for (i64 v = a; v < b; ++v) {
        rooted[v] = corr[v]->posterior;
        for (f32& x : rooted[v].data) x = std::sqrt(x);
      }
    });
  }
  ScratchPool<RegionGather> scratch([&ix] { return std::make_unique<RegionGather>(ix); });
  parallel_for(pool, 0, P, region_grain(pool, P), [&](i64 a, i64 b) {
    auto lease = scratch.acquire();
    RegionGather& g = *lease;
    for (i64 p = a; p < b; ++p) {
      g.gather(ix, regions[p]);
      f64* __restrict acc = out.first.row(p);
      f64 wsum = 0.0, asum = 0.0, mass = 0.0;
      f64 total = 0.0;  // the region's vertices (view share)
      if (share)
        for (const i32 l : regions[p]) total += (*leaf_size)[static_cast<size_t>(l)];
      size_t t = 0;  // cursor into the touched masks (ascending global id = views ascending)
      for (i64 v = 0; v < V; ++v) {
        const size_t t0 = t;
        while (t < g.masks.size() && ix.mask_view[g.masks[t]] == v) ++t;
        if (!g.view_mark[v]) continue;  // no visible leaf: weight 0
        const f64 size = g.view_size[v];
        f64 w = weight(size);
        if (share && total > 0) w *= power(std::min(1.0, size / total), view_share_power);
        wsum += w;
        const ViewCorr& c = *corr[v];
        for (size_t k = t0; k < t; ++k) {
          const i64 m = g.masks[k] - ix.mask_offset[v];
          const f64 inter = g.mask_inter[g.masks[k]];
          const f64 uni = (size + c.mask_size[m]) - inter;
          const f64 iou = uni > 0 ? inter / uni : 0.0;
          if (!(iou > 0)) continue;
          const f64 a_m = w * fit_weight(iou, iou_power);
          if (!shared_weights) mass += w * fit_weight(iou, iou_mass_power);
          asum += a_m;
          const f32* __restrict post = power_mean ? rooted[v].row(m) : c.posterior.row(m);
          i64 j = 0;
#if defined(__AVX512F__)
          const __m512d va = _mm512_set1_pd(a_m);
          for (; j + 8 <= C; j += 8) {
            const __m512d vp = _mm512_cvtps_pd(_mm256_loadu_ps(post + j));
            const __m512d cur = _mm512_loadu_pd(acc + j);
            _mm512_storeu_pd(acc + j, _mm512_add_pd(cur, _mm512_mul_pd(va, vp)));
          }
#elif defined(__AVX2__)
          const __m256d va = _mm256_set1_pd(a_m);
          for (; j + 4 <= C; j += 4) {
            const __m256d vp = _mm256_cvtps_pd(_mm_loadu_ps(post + j));
            const __m256d cur = _mm256_loadu_pd(acc + j);
            _mm256_storeu_pd(acc + j, _mm256_add_pd(cur, _mm256_mul_pd(va, vp)));
          }
#endif
          for (; j < C; ++j) acc[j] += a_m * static_cast<f64>(post[j]);
        }
      }
      if (shared_weights) mass = asum;
      if (power_mean) {
        for (i64 j = 0; j < C; ++j) {
          const f64 mean = asum > 0 ? acc[j] / asum : 0.0;
          acc[j] = mass * (mean * mean);
        }
      } else if (!shared_weights && asum > 0) {
        const f64 scale = mass / asum;
        for (i64 j = 0; j < C; ++j) acc[j] *= scale;
      }
      out.second[p] = wsum;
      g.clear();
    }
  });
  return out;
}

}  // namespace ov3d
