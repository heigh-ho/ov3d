// Scene context: the room-type context factor (room posterior from the instances' class scores) and the
// object-context decision prior (classes of nearby objects).
#include <algorithm>
#include <cmath>
#include <limits>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "ov3d/semantics.hpp"
#include "ov3d/util.hpp"

namespace ov3d {
namespace {

// Exact element-wise fused-free axpy: dst[c] += a * src[c] (bitwise identical to scalar with -ffp-contract=off).
inline void axpy_f64(f64* __restrict dst, const f64* __restrict src, f64 a, i64 n) {
  i64 c = 0;
#if defined(__AVX512F__)
  const __m512d va = _mm512_set1_pd(a);
  for (; c + 8 <= n; c += 8) {
    const __m512d vd = _mm512_loadu_pd(dst + c);
    const __m512d vs = _mm512_loadu_pd(src + c);
    _mm512_storeu_pd(dst + c, _mm512_add_pd(vd, _mm512_mul_pd(va, vs)));
  }
#elif defined(__AVX2__)
  const __m256d va = _mm256_set1_pd(a);
  for (; c + 4 <= n; c += 4) {
    const __m256d vd = _mm256_loadu_pd(dst + c);
    const __m256d vs = _mm256_loadu_pd(src + c);
    _mm256_storeu_pd(dst + c, _mm256_add_pd(vd, _mm256_mul_pd(va, vs)));
  }
#endif
  for (; c < n; ++c) dst[c] += a * src[c];
}

// Map each leaf to its disjoint source index in ``sources`` (-1 if none), validating source & leaf bounds.
std::vector<i32> build_leaf_source(const LeafSets& regions, const std::vector<i64>& sources, const char* tag) {
  const i64 P = regions.size(), S = static_cast<i64>(sources.size());
  const i32 L = regions.num_leaves;
  std::vector<i32> leaf_source(static_cast<size_t>(L), -1);
  for (i64 s = 0; s < S; ++s) {
    const i64 r = sources[s];
    if (r < 0 || r >= P) throw ValueError(std::string(tag) + ": source index out of range");
    for (i32 l : regions[r]) {
      if (l < 0 || l >= L) throw ValueError("region leaf index out of range");
      if (leaf_source[l] >= 0) throw ValueError(std::string(tag) + ": sources must be disjoint");
      leaf_source[l] = static_cast<i32>(s);
    }
  }
  return leaf_source;
}

}  // namespace

std::vector<f64> context_factor(const Mat<f64>& object_scores, const std::vector<f64>& object_weight,
                                const Mat<f64>& likelihood, f64 beta, ThreadPool* pool) {
  const i64 I = object_scores.rows, C = object_scores.cols, R = likelihood.cols;
  f64 wsum = 0.0;
  for (f64 w : object_weight) wsum += w;
  if (object_weight.empty() || wsum <= 0) return std::vector<f64>(static_cast<size_t>(likelihood.rows), 1.0);
  if (likelihood.rows != C) throw ValueError("object scores and room likelihood must share the class axis");
  if (static_cast<i64>(object_weight.size()) != I) throw ValueError("object weights must have one entry per object");
  if (R == 0) throw ValueError("room likelihood needs at least one room type");
  // Room log-likelihood: beta * sum_i (w_i / sum(w)) * q_i @ log(likelihood), with q_i = scores_i normalised by
  // max(sum(scores_i), 1e-12).
  Mat<f64> log_lik(C, R);
  for (i64 j = 0; j < C * R; ++j) log_lik.data[j] = std::log(likelihood.data[j]);
  // Each object's term t_i = q_i @ log(likelihood) (in parallel), summed in object order.
  Mat<f64> t(I, R, 0.0);
  parallel_for(pool, 0, I, std::max<i64>(16, 4096 / std::max<i64>(1, C)), [&](i64 a, i64 b) {
    for (i64 i = a; i < b; ++i) {
      if (object_weight[i] == 0) continue;  // contributes nothing
      const f64* q = object_scores.row(i);
      f64 qsum = 0.0;
      for (i64 c = 0; c < C; ++c) qsum += q[c];
      qsum = std::max(qsum, 1e-12);
      for (i64 c = 0; c < C; ++c) {
        if (q[c] == 0.0) continue;
        const f64 qc = q[c] / qsum;
        const f64* lr = log_lik.row(c);
        axpy_f64(t.row(i), lr, qc, R);
      }
    }
  });
  std::vector<f64> loglik(static_cast<size_t>(R), 0.0);
  for (i64 i = 0; i < I; ++i) {
    if (object_weight[i] == 0) continue;
    const f64 wi = object_weight[i] / wsum;
    const f64* ti = t.row(i);
    for (i64 r = 0; r < R; ++r) loglik[r] += wi * ti[r];
  }
  // posterior = softmax(beta * loglik); factor = (likelihood @ posterior) / likelihood.mean(axis=1)
  for (f64& v : loglik) v *= beta;
  f64 top = loglik[0];
  for (f64 v : loglik) top = std::max(top, v);
  std::vector<f64> post(static_cast<size_t>(R));
  f64 psum = 0.0;
  for (i64 r = 0; r < R; ++r) {
    post[r] = std::exp(loglik[r] - top);
    psum += post[r];
  }
  for (f64& p : post) p /= psum;
  std::vector<f64> out(static_cast<size_t>(C));
  for (i64 c = 0; c < C; ++c) {
    const f64* lr = likelihood.row(c);
    f64 num = 0.0, sum = 0.0;
    for (i64 r = 0; r < R; ++r) {
      num += lr[r] * post[r];
      sum += lr[r];
    }
    out[c] = num / (sum / static_cast<f64>(R));
  }
  return out;
}

std::vector<i64> object_context_labels(const Mat<f64>& scores, const LeafSets& regions, const std::vector<i64>& sources,
                                       const std::vector<f64>& source_weight, const Mat<f64>& centroids,
                                       const Mat<f64>& relatedness, f64 beta, f64 sigma, f64 tau, ThreadPool* pool,
                                       Mat<f64>* score_out, const Mat<f64>* base_scores,
                                       std::vector<i64>* score_argmax) {
  regions.check_indptr("regions");
  const i64 P = scores.rows, C = scores.cols, S = static_cast<i64>(sources.size());
  if (regions.size() != P) throw ValueError("object context: one row of scores per region");
  if (centroids.rows != P || centroids.cols < 2) throw ValueError("object context: centroids must be (P, >= 2)");
  if (relatedness.rows != C || relatedness.cols != C) throw ValueError("object context: relatedness must be (C, C)");
  if (static_cast<i64>(source_weight.size()) != S) throw ValueError("object context: one weight per source");
  if (!(sigma > 0) || !std::isfinite(sigma) || !std::isfinite(beta) || !(tau >= 0) || !std::isfinite(tau))
    throw ValueError("object context: sigma must be > 0, beta finite and tau >= 0");
  if (base_scores && (base_scores->rows != P || base_scores->cols != C))
    throw ValueError("object context: base_scores must match scores shape");
  const bool emit_scores = score_out != nullptr;
  if (emit_scores && (score_out->rows != P || score_out->cols != C)) *score_out = Mat<f64>(P, C, 0.0);
  if (emit_scores && score_argmax) score_argmax->assign(static_cast<size_t>(P), -1);
  // The source owning each leaf, and each source's context vector q_o @ relatedness (in parallel).
  for (i64 s = 0; s < S; ++s)
    if (!(source_weight[s] >= 0) || !std::isfinite(source_weight[s]))
      throw ValueError("object context: source weights must be finite and non-negative");
  const std::vector<i32> leaf_source = build_leaf_source(regions, sources, "object context");
  Mat<f64> context(S, C, 0.0);
  parallel_for(pool, 0, S, std::max<i64>(1, (i64{1} << 18) / std::max<i64>(1, C * C)), [&](i64 a, i64 b) {
    std::vector<f64> q(static_cast<size_t>(C));
    for (i64 s = a; s < b; ++s) {
      const i64 r = sources[s];
      f64 qsum = 0.0;
      for (i64 c = 0; c < C; ++c) {
        q[c] = power(std::max(scores(r, c), 0.0), tau);
        qsum += q[c];
      }
      if (!(qsum > 0)) continue;
      f64* out = context.row(s);
      for (i64 k = 0; k < C; ++k) {
        if (!(q[k] > 0)) continue;
        const f64 qk = q[k] / qsum;
        axpy_f64(out, relatedness.row(k), qk, C);
      }
    }
  });
  const f64 inv2s2 = 1.0 / (2.0 * sigma * sigma);
  // Pre-pack source coordinates and log weights for fast exact distance screening (exp(-32) ~ 1.3e-14).
  std::vector<f64> sx(static_cast<size_t>(S)), sy(static_cast<size_t>(S)), log_sw(static_cast<size_t>(S));
  for (i64 s = 0; s < S; ++s) {
    sx[s] = centroids(sources[s], 0);
    sy[s] = centroids(sources[s], 1);
    log_sw[s] = source_weight[s] > 0.0 ? std::log(source_weight[s]) : -std::numeric_limits<f64>::infinity();
  }
  std::vector<i64> label(static_cast<size_t>(P));
  // Regions are processed in blocks that share one pass over the sources' context rows (each loaded once per block
  // instead of once per region: the rows of all sources exceed the cache); every region still accumulates its
  // sources in ascending order.
  constexpr i64 kBlock = 8;
  parallel_for(pool, 0, P, 16, [&](i64 a, i64 b) {
    std::vector<f64> kappa_block(static_cast<size_t>(kBlock * C));
    std::vector<i64> stamp(static_cast<size_t>(S), -1);
    std::vector<f64> lw_block(static_cast<size_t>(kBlock * S));
    f64 max_lw[kBlock], cut[kBlock], den[kBlock];
    for (i64 r0 = a; r0 < b; r0 += kBlock) {
      const i64 nb = std::min(kBlock, b - r0);
      for (i64 q = 0; q < nb; ++q) {
        const i64 r = r0 + q;
        for (i32 l : regions[r])  // sources sharing a leaf with r give it no context
          if (leaf_source[l] >= 0) stamp[leaf_source[l]] = r;
        const f64 rx = centroids(r, 0), ry = centroids(r, 1);
        f64* lw = lw_block.data() + q * S;
        f64 top_lw = -std::numeric_limits<f64>::infinity();
        for (i64 s = 0; s < S; ++s) {
          if (stamp[s] == r || !std::isfinite(log_sw[s])) {
            lw[s] = -std::numeric_limits<f64>::infinity();
            continue;
          }
          const f64 dx = rx - sx[s], dy = ry - sy[s];
          const f64 v = log_sw[s] - (dx * dx + dy * dy) * inv2s2;
          lw[s] = v;
          if (v > top_lw) top_lw = v;
        }
        max_lw[q] = top_lw;
        // No source passes an infinite cut (lw is finite or -inf).
        cut[q] = top_lw > -700.0 ? top_lw - 32.0 : std::numeric_limits<f64>::infinity();
        den[q] = 0.0;
      }
      std::fill(kappa_block.begin(), kappa_block.begin() + nb * C, 0.0);
      for (i64 s = 0; s < S; ++s) {
        const f64* ctx = context.row(s);
        for (i64 q = 0; q < nb; ++q) {
          const f64 v = lw_block[static_cast<size_t>(q * S + s)];
          if (!(v >= cut[q])) continue;
          const f64 w = std::exp(v - max_lw[q]);
          den[q] += w;
          axpy_f64(kappa_block.data() + q * C, ctx, w, C);
        }
      }
      for (i64 q = 0; q < nb; ++q) {
        const i64 r = r0 + q;
        f64* kappa = kappa_block.data() + q * C;
        const f64 den_r = den[q];
        const f64* sc = scores.row(r);
        i64 best = argmax(sc, C);
        f64 top = 0.0;
        f64 peak_v = 0.0;
        f64* out = emit_scores ? score_out->row(r) : nullptr;
        if (den_r > 0) {
          top = -std::numeric_limits<f64>::infinity();
          for (i64 c = 0; c < C; ++c) {
            kappa[c] /= den_r;
            top = std::max(top, kappa[c]);
          }
          f64 value = -1.0;
          for (i64 c = 0; c < C; ++c) {
            if (!(sc[c] > 0.0)) {
              if (out) out[c] = 0.0;
              if (0.0 > value) {
                value = 0.0;
                best = c;
              }
              continue;
            }
            const f64 v = sc[c] * std::exp(beta * (kappa[c] - top));
            if (out) out[c] = v;
            if (v > value) {
              value = v;
              best = c;
            }
          }
          peak_v = value > 0.0 ? value : 0.0;
        } else if (out) {
          for (i64 c = 0; c < C; ++c) {
            out[c] = sc[c];
            if (sc[c] > peak_v) peak_v = sc[c];
          }
        }
        label[r] = best;
        if (out) {
          const f64* brow = base_scores ? base_scores->row(r) : sc;
          f64 peak_base = 0.0;
          for (i64 c = 0; c < C; ++c) peak_base = std::max(peak_base, brow[c]);
          if (peak_v > 0.0 && peak_base > 0.0) {
            const f64 scale = peak_base / peak_v;
            // Match the input peaks before taking the geometric mean for each class.
            for (i64 c = 0; c < C; ++c) {
              const f64 rv = brow[c], cv = out[c] * scale;
              out[c] = (rv > 0.0 && cv > 0.0) ? std::sqrt(rv * cv) : 0.0;
            }
            if (score_argmax && C > 0) {
              const i64 best_c = argmax(out, C);
              (*score_argmax)[r] = out[best_c] > 0.0 ? best_c : -1;
            }
          } else {
            for (i64 c = 0; c < C; ++c) out[c] = 0.0;
          }
        }
      }
    }
  });
  return label;
}

void pool_similar_objects(const Mat<f64>& scores, const LeafSets& regions, const std::vector<i64>& sources,
                          const Mat<f64>& extents, f64 lambda, f64 sigma, f64 kappa, ThreadPool* pool, Mat<f64>& out) {
  regions.check_indptr("regions");
  const i64 P = scores.rows, C = scores.cols, S = static_cast<i64>(sources.size());
  if (regions.size() != P || extents.rows != P || extents.cols < 4)
    throw ValueError("pooling: scores, regions and extents must have one row per region");
  if (!(sigma > 0) || !std::isfinite(lambda) || !(lambda >= 0) || !(kappa >= 0))
    throw ValueError("pooling: sigma must be > 0, lambda and kappa >= 0");
  if (out.rows != P || out.cols != C) out = Mat<f64>(P, C, 0.0);
  // Rows without pooled evidence keep their scores (copied in the parallel passes).
  if (S == 0 || lambda == 0) {
    parallel_for(pool, 0, P, 64, [&](i64 a, i64 b) { std::copy(scores.row(a), scores.row(b), out.row(a)); });
    return;
  }
  auto feature = [&](i64 r, f64* f) {
    for (int k = 0; k < 3; ++k) f[k] = std::log(std::max(extents(r, k), 0.02));
    f[3] = extents(r, 3);
  };
  const std::vector<i32> leaf_source = build_leaf_source(regions, sources, "pooling");
  std::vector<f64> sf(static_cast<size_t>(4 * S)), snorm(static_cast<size_t>(S));
  for (i64 s = 0; s < S; ++s) {
    const i64 r = sources[s];
    feature(r, sf.data() + 4 * s);
    f64 n2 = 0.0;
    for (i64 c = 0; c < C; ++c) n2 += scores(r, c) * scores(r, c);
    snorm[s] = std::sqrt(n2);
  }
  const f64 inv2s2 = 1.0 / (2.0 * sigma * sigma);
  const f64 cut = std::log(1e6);  // skip pairs with an extent kernel below 1e-6
  parallel_for(pool, 0, P, 16, [&](i64 a, i64 b) {
    std::vector<i64> stamp(static_cast<size_t>(S), -1);  // sources sharing a leaf with the current region
    std::vector<f64> acc(static_cast<size_t>(C));
    for (i64 r = a; r < b; ++r) {
      for (i32 l : regions[r])
        if (leaf_source[l] >= 0) stamp[leaf_source[l]] = r;
      f64 fr[4];
      feature(r, fr);
      const f64* sr = scores.row(r);
      f64* o = out.row(r);
      f64 nr = 0.0;
      for (i64 c = 0; c < C; ++c) nr += sr[c] * sr[c];
      nr = std::sqrt(nr);
      if (!(nr > 0)) {
        std::copy_n(sr, C, o);
        continue;
      }
      std::fill(acc.begin(), acc.end(), 0.0);
      f64 den = 0.0;
      for (i64 s = 0; s < S; ++s) {
        if (stamp[s] == r || !(snorm[s] > 0)) continue;
        f64 d2 = 0.0;
        for (int k = 0; k < 4; ++k) {
          const f64 t = fr[k] - sf[4 * s + k];
          d2 += t * t;
        }
        const f64 e = d2 * inv2s2;
        if (e > cut) continue;
        const f64* so = scores.row(sources[s]);
        f64 dot = 0.0;
        for (i64 c = 0; c < C; ++c) dot += sr[c] * so[c];
        const f64 cosv = dot / (nr * snorm[s]);
        if (!(cosv > 0)) continue;
        const f64 kw = std::exp(-e) * power(std::min(cosv, 1.0), kappa);
        if (!(kw > 0)) continue;
        den += kw;
        axpy_f64(acc.data(), so, kw, C);
      }
      if (!(den > 0)) {
        std::copy_n(sr, C, o);
        continue;
      }
      const f64 norm = 1.0 / (1.0 + lambda * den);
      for (i64 c = 0; c < C; ++c) o[c] = (sr[c] + lambda * acc[c]) * norm;
    }
  });
}

}  // namespace ov3d
