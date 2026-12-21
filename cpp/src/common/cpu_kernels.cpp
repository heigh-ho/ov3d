#include "ov3d/cpu_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ov3d {

void AlignedFree::operator()(f32* p) const { std::free(p); }

bool cpu_kernels_available() {
#if defined(__AVX512F__)
  return true;
#else
  return false;
#endif
}

namespace {

constexpr i64 kPanel = 32;  // columns of a packed matrix's panel: two vectors
i64 panels(i64 columns) { return (columns + kPanel - 1) / kPanel; }

f32* allocate(i64 floats) {  // page-aligned
  const size_t bytes = (static_cast<size_t>(std::max<i64>(floats, 1)) * sizeof(f32) + 4095) / 4096 * 4096;
  void* p = std::aligned_alloc(4096, bytes);
  if (!p) throw std::bad_alloc();
  return static_cast<f32*>(p);
}

// Winograd F(4, 3) at the points 0, +-a, +-b, infinity (exact in binary, as are the transforms' constants). The input
// transform's rows are the Lagrange polynomials of the points, each multiplied by ``scale`` to save operations; the
// weight transform divides by it.
constexpr f32 kA = 0.75f, kB = 1.5f;
constexpr i64 kPoints = 6;

// Weights [3] -> [6], in float64.
void weight_transform(const f64* g, i64 stride, f64* out, i64 out_stride) {
  const f64 a2 = f64(kA) * kA, b2 = f64(kB) * kB;
  const f64 point[5] = {0, kA, -kA, kB, -kB};
  const f64 scale[5] = {a2 * b2, 2 * a2 * (a2 - b2), 2 * a2 * (a2 - b2), 2 * b2 * (b2 - a2), 2 * b2 * (b2 - a2)};
  for (int p = 0; p < 5; ++p)
    out[p * out_stride] = (g[0] + point[p] * (g[stride] + point[p] * g[2 * stride])) / scale[p];
  out[5 * out_stride] = g[2 * stride];
}

#if defined(__AVX512F__)

using V = __m512;

// Inputs [6] -> [6], of 16 channels.
inline void input_transform(const V* d, i64 s, V* out, i64 t) {
  constexpr f32 a2 = kA * kA, b2 = kB * kB;
  const V va = _mm512_set1_ps(kA), vb = _mm512_set1_ps(kB), va2 = _mm512_set1_ps(a2), vb2 = _mm512_set1_ps(b2);
  const V product = _mm512_set1_ps(a2 * b2), sum = _mm512_set1_ps(a2 + b2);
  const V d0 = d[0], d1 = d[s], d2 = d[2 * s], d3 = d[3 * s], d4 = d[4 * s], d5 = d[5 * s];
  const V even_a = _mm512_fnmadd_ps(vb2, d2, d4), odd_a = _mm512_fnmadd_ps(vb2, d1, d3);
  const V even_b = _mm512_fnmadd_ps(va2, d2, d4), odd_b = _mm512_fnmadd_ps(va2, d1, d3);
  out[0] = _mm512_fmadd_ps(product, d0, _mm512_fnmadd_ps(sum, d2, d4));
  out[t] = _mm512_fmadd_ps(va, odd_a, even_a);
  out[2 * t] = _mm512_fnmadd_ps(va, odd_a, even_a);
  out[3 * t] = _mm512_fmadd_ps(vb, odd_b, even_b);
  out[4 * t] = _mm512_fnmadd_ps(vb, odd_b, even_b);
  out[5 * t] = _mm512_fmadd_ps(product, d1, _mm512_fnmadd_ps(sum, d3, d5));
}

// Products [6] -> outputs [4], of 16 channels.
inline void output_transform(const V* m, i64 s, V* out, i64 t) {
  constexpr f32 a2 = kA * kA, b2 = kB * kB;
  const V sum_a = _mm512_add_ps(m[s], m[2 * s]), diff_a = _mm512_sub_ps(m[s], m[2 * s]);
  const V sum_b = _mm512_add_ps(m[3 * s], m[4 * s]), diff_b = _mm512_sub_ps(m[3 * s], m[4 * s]);
  out[0] = _mm512_add_ps(m[0], _mm512_add_ps(sum_a, sum_b));
  out[t] = _mm512_fmadd_ps(_mm512_set1_ps(kB), diff_b, _mm512_mul_ps(_mm512_set1_ps(kA), diff_a));
  out[2 * t] = _mm512_fmadd_ps(_mm512_set1_ps(b2), sum_b, _mm512_mul_ps(_mm512_set1_ps(a2), sum_a));
  out[3 * t] = _mm512_fmadd_ps(_mm512_set1_ps(b2 * kB), diff_b,
                               _mm512_fmadd_ps(_mm512_set1_ps(a2 * kA), diff_a, m[5 * s]));
}

// 1 + exp(-x), the exponential within 2 float32 ulps (Cephes' expf), -x clamped to [-87, 88].
inline V one_plus_exp_neg(V x) {
  const V one = _mm512_set1_ps(1.f);
  const V y = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), x), _mm512_set1_ps(-87.f)),
                            _mm512_set1_ps(88.f));
  const V k = _mm512_roundscale_ps(_mm512_mul_ps(y, _mm512_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  V r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693359375f), y);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(-2.12194440e-4f), r);
  V p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, _mm512_add_ps(r, one));
  return _mm512_add_ps(_mm512_scalef_ps(p, k), one);
}
inline V silu(V x) { return _mm512_div_ps(x, one_plus_exp_neg(x)); }
inline V sigmoid(V x) { return _mm512_div_ps(_mm512_set1_ps(1.f), one_plus_exp_neg(x)); }

// c[r][0, 32) = sum_k a[r][k] * b[k][0, 32) of R rows, summed in the order of k.
template <int R>
void product(const f32* a, i64 a_stride, const f32* b, i64 depth, f32* c, i64 c_stride) {
  V acc[R][2];
#pragma GCC unroll 14
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  for (i64 k = 0; k < depth; ++k, b += kPanel) {
    const V b0 = _mm512_load_ps(b), b1 = _mm512_load_ps(b + 16);
#pragma GCC unroll 14
    for (int r = 0; r < R; ++r) {
      const V x = _mm512_set1_ps(a[r * a_stride + k]);
      acc[r][0] = _mm512_fmadd_ps(x, b0, acc[r][0]);
      acc[r][1] = _mm512_fmadd_ps(x, b1, acc[r][1]);
    }
  }
#pragma GCC unroll 14
  for (int r = 0; r < R; ++r) {
    _mm512_storeu_ps(c + r * c_stride, acc[r][0]);
    _mm512_storeu_ps(c + r * c_stride + 16, acc[r][1]);
  }
}

constexpr i64 kRows = 14;  // rows of a product: 28 accumulators, 2 registers of b and 1 of a
using Product = void (*)(const f32*, i64, const f32*, i64, f32*, i64);

template <int... R>
Product product_of(i64 rows, std::integer_sequence<int, R...>) {
  static constexpr Product table[] = {product<R + 1>...};
  return table[rows - 1];
}

// The products of ``rows`` rows with one panel.
inline void products(const f32* a, i64 a_stride, i64 rows, const f32* b, i64 depth, f32* c, i64 c_stride) {
  for (i64 r = 0; r < rows; r += kRows)
    product_of(std::min(kRows, rows - r), std::make_integer_sequence<int, kRows>())(
        a + r * a_stride, a_stride, b, depth, c + r * c_stride, c_stride);
}

f32* scratch(i64 floats) {  // of the calling thread, kept for its next calls
  struct Buffer {
    f32* p = nullptr;
    i64 size = 0;
    ~Buffer() { std::free(p); }
  };
  thread_local Buffer buffer;
  if (buffer.size < floats) {
    std::free(buffer.p);
    buffer.p = nullptr, buffer.size = 0;
    buffer.p = allocate(floats);
    buffer.size = floats;
  }
  return buffer.p;
}

// Calls part(begin, end) on the calling thread's OpenMP team, with the items [0, n) split evenly between its threads:
// always on the whole team, also for fewer items than threads. A region of fewer threads would end the team's others,
// and libgomp would make them again on the calling thread's CPU (models/yoloe.py _OpenMPTeam).
template <class F>
void parallel(i64 n, i64 threads, const OpenMPRuntime& runtime, const F& part) {
  struct Region {
    const F& part;
    const OpenMPRuntime& runtime;
    i64 n;
    std::atomic<bool> failed;
    std::exception_ptr error;
    static void body(void* data) {  // no exception may leave it
      Region& r = *static_cast<Region*>(data);
      const i64 i = r.runtime.thread_num(), team = r.runtime.num_threads();
      try {
        const i64 begin = r.n * i / team, end = r.n * (i + 1) / team;
        if (begin < end) r.part(begin, end);
      } catch (...) {
        if (!r.failed.exchange(true)) r.error = std::current_exception();
      }
    }
  } region{part, runtime, n, {false}, nullptr};
  if (n <= 0) return;
  if (threads <= 1) return part(0, n);
  runtime.parallel(&Region::body, &region, static_cast<unsigned>(threads), 0);
  if (region.error) std::rethrow_exception(region.error);
}

// Output tiles [first, last) of 4 x 4 pixels (by image, row and column of the batch's th x tw tiles per image).
void convolve_tiles(const Nhwc<const f32>& x, const Nhwc<f32>& y, const f32* weight, const f32* bias, bool with_silu,
                    i64 first, i64 last) {
  // Tiles transformed at once: their products reuse a point's weights (out x in, up to 256 KB) from the L2 cache. 28 to
  // 56 were equally fast, 112 slower (EPYC 9355, 1 MB of L2 cache per core).
  constexpr i64 kTiles = 42;
  constexpr i64 points = kPoints * kPoints;
  const i64 in = x.c, out = y.c, th = (y.h + 3) / 4, tw = (y.w + 3) / 4;
  const i64 blocks = (last - first + kTiles - 1) / kTiles, tiles = (last - first + blocks - 1) / blocks;
  // Each point's rows start 16 floats further: the 36 streams of a transform do not share their cache sets.
  const i64 a_size = tiles * in + 16, c_size = tiles * out + 16;
  f32* const a = scratch(points * (a_size + c_size) + in + out);
  f32* const c = a + points * a_size;
  f32* const zeros = c + points * c_size;  // an input pixel outside the image
  f32* const sink = zeros + in;            // an output pixel outside it
  std::memset(zeros, 0, static_cast<size_t>(in) * sizeof(f32));
  for (i64 b = 0; b < blocks; ++b) {
    const i64 begin = first + (last - first) * b / blocks, end = first + (last - first) * (b + 1) / blocks;
    for (i64 t = begin; t < end; ++t) {
      const i64 image = t / (th * tw), top = t / tw % th * 4 - 1, left = t % tw * 4 - 1;
      const f32* pixel[points];
      for (i64 i = 0; i < 6; ++i)
        for (i64 j = 0; j < 6; ++j) {
          const i64 v = top + i, u = left + j;
          pixel[6 * i + j] = v >= 0 && v < x.h && u >= 0 && u < x.w ? x.pixel(image, v, u) : zeros;
        }
      f32* const to = a + (t - begin) * in;
      for (i64 k = 0; k < in; k += 16) {
        V d[points], e[points];
#pragma GCC unroll 36
        for (int i = 0; i < points; ++i) d[i] = _mm512_loadu_ps(pixel[i] + k);
#pragma GCC unroll 6
        for (int j = 0; j < 6; ++j) input_transform(d + j, 6, e + j, 6);
#pragma GCC unroll 6
        for (int i = 0; i < 6; ++i) input_transform(e + 6 * i, 1, d + 6 * i, 1);
#pragma GCC unroll 36
        for (int i = 0; i < points; ++i) _mm512_storeu_ps(to + i * a_size + k, d[i]);
      }
    }
    for (i64 p = 0; p < points; ++p)
      for (i64 j = 0; j < out; j += kPanel)
        products(a + p * a_size, in, end - begin, weight + (p * out + j) * in, in, c + p * c_size + j, out);
    for (i64 t = begin; t < end; ++t) {
      const i64 image = t / (th * tw), top = t / tw % th * 4, left = t % tw * 4;
      f32* pixel[16];
      for (i64 i = 0; i < 4; ++i)
        for (i64 j = 0; j < 4; ++j)
          pixel[4 * i + j] = top + i < y.h && left + j < y.w ? y.pixel(image, top + i, left + j) : sink;
      const f32* const from = c + (t - begin) * out;
      for (i64 k = 0; k < out; k += 16) {
        V m[points], e[24], r[16];
#pragma GCC unroll 36
        for (int i = 0; i < points; ++i) m[i] = _mm512_loadu_ps(from + i * c_size + k);
#pragma GCC unroll 6
        for (int j = 0; j < 6; ++j) output_transform(m + j, 6, e + j, 6);
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) output_transform(e + 6 * i, 1, r + 4 * i, 1);
        const V offset = _mm512_loadu_ps(bias + k);
        for (int i = 0; i < 16; ++i) {
          const V value = _mm512_add_ps(r[i], offset);
          _mm512_storeu_ps(pixel[i] + k, with_silu ? silu(value) : value);
        }
      }
    }
  }
}

// The scores of anchors [first, last) (pixels of the batch), by runs of at most kRows pixels of an image row and
// panels of prompts: store(anchor, rows, prompt, columns, scores [rows][32]), prompts in ascending order in a run.
template <class Store>
void score_anchors(const Nhwc<const f32>& x, const f32* prompts, const f32* offsets, i64 count, f32 scale, f32 bias,
                   i64 first, i64 last, const Store& store) {
  const V vs = _mm512_set1_ps(scale), vb = _mm512_set1_ps(bias);
  for (i64 a = first, rows; a < last; a += rows) {
    const i64 u = a % x.w;
    rows = std::min({kRows, last - a, x.w - u});
    const f32* const features = x.pixel(a / (x.h * x.w), a / x.w % x.h, u);
    for (i64 j = 0; j < count; j += kPanel) {
      alignas(64) f32 scores[kRows * kPanel];
      products(features, x.dx, rows, prompts + j * x.c, x.c, scores, kPanel);
      for (i64 i = 0; i < rows * kPanel; i += 16) {
        V value = _mm512_load_ps(scores + i);
        if (offsets) value = _mm512_add_ps(value, _mm512_load_ps(offsets + j + i % kPanel));
        _mm512_store_ps(scores + i, sigmoid(_mm512_fmadd_ps(vs, value, vb)));
      }
      store(a, rows, j, std::min(kPanel, count - j), scores);
    }
  }
}

#endif  // __AVX512F__

}  // namespace

#if defined(__AVX512F__)
struct PixelBranchRun {
  using Layer = PixelBranch::Layer;

  static i64 row_size(i64 channels) { return panels(channels) * kPanel; }

  // a [side x side][row_size(in)] -> b [(side - kernel + 1)^2][row_size(out)]; ``taps``: scratch of a dense 3x3.
  static void layer(const Layer& l, const f32* a, i64 side, f32* b, f32* taps) {
    const i64 a_row = row_size(l.in), b_row = row_size(l.out), reach = l.kernel - 1, to = side - reach;
    if (l.depthwise) {
      for (i64 p = 0; p < to * to; ++p) {
        const f32* const corner = a + (p / to * side + p % to) * a_row;
        for (i64 k = 0; k < l.out; k += 16) {
          V sum = _mm512_loadu_ps(l.bias.get() + k);
          for (i64 t = 0; t < 9; ++t)
            sum = _mm512_fmadd_ps(_mm512_loadu_ps(l.weight.get() + t * l.in + k),
                                  _mm512_loadu_ps(corner + (t / 3 * side + t % 3) * a_row + k), sum);
          _mm512_storeu_ps(b + p * b_row + k, l.silu ? silu(sum) : sum);
        }
      }
      return;
    }
    const f32* rows = a;
    i64 stride = a_row;
    const i64 depth = l.kernel * l.kernel * l.in;
    if (l.kernel == 3) {  // each output's 9 input pixels side by side
      for (i64 p = 0; p < to * to; ++p)
        for (i64 t = 0; t < 9; ++t)
          std::memcpy(taps + (p * 9 + t) * l.in, a + ((p / to + t / 3) * side + p % to + t % 3) * a_row,
                      static_cast<size_t>(l.in) * sizeof(f32));
      rows = taps, stride = depth;
    }
    for (i64 j = 0; j < l.out; j += kPanel) {
      products(rows, stride, to * to, l.weight.get() + j * depth, depth, b + j, b_row);
      for (i64 p = 0; p < to * to; ++p)
        for (i64 k = j; k < j + kPanel; k += 16) {
          const V value = _mm512_add_ps(_mm512_loadu_ps(b + p * b_row + k), _mm512_loadu_ps(l.bias.get() + k));
          _mm512_storeu_ps(b + p * b_row + k, l.silu ? silu(value) : value);
        }
    }
  }

  static void run(const std::vector<Layer>& layers, const Nhwc<const f32>& x, const i64* image, const i64* pixel,
                  f32* out, i64 first, i64 last) {
    i64 radius = 0, widest = row_size(x.c), taps = 0;
    for (const Layer& l : layers) {
      radius += l.kernel / 2;
      widest = std::max(widest, row_size(l.out));
      if (l.kernel == 3 && !l.depthwise) taps = std::max(taps, 9 * l.in);
    }
    const i64 side = 2 * radius + 1, size = side * side * widest, channels = layers.back().out;
    f32* const buffer = scratch(2 * size + side * side * taps);
    for (i64 i = first; i < last; ++i) {
      f32 *a = buffer, *b = buffer + size;
      const i64 y0 = pixel[i] / x.w, x0 = pixel[i] % x.w;
      const auto inside = [&](i64 p, i64 s) {  // pixel p of the s x s around (y0, x0)
        const i64 v = y0 - s / 2 + p / s, u = x0 - s / 2 + p % s;
        return v >= 0 && v < x.h && u >= 0 && u < x.w;
      };
      for (i64 p = 0; p < side * side; ++p)
        if (inside(p, side))
          std::memcpy(a + p * row_size(x.c), x.pixel(image[i], y0 - radius + p / side, x0 - radius + p % side),
                      static_cast<size_t>(x.c) * sizeof(f32));
      i64 s = side, row = row_size(x.c);
      for (const Layer& l : layers) {
        for (i64 p = 0; p < s * s; ++p)  // every convolution pads its input with zeros
          if (!inside(p, s)) std::memset(a + p * row, 0, static_cast<size_t>(row) * sizeof(f32));
        layer(l, a, s, b, buffer + 2 * size);
        std::swap(a, b);
        s -= l.kernel - 1;
        row = row_size(l.out);
      }
      std::copy_n(a, channels, out + i * channels);
    }
  }
};
#endif  // __AVX512F__

bool WinogradConv::supports(i64 in, i64 out) {
  return cpu_kernels_available() && in > 0 && in % 16 == 0 && out > 0 && out % kPanel == 0;
}

WinogradConv::WinogradConv(const f32* weight, const f32* bias, i64 in, i64 out, bool silu)
    : in_(in), out_(out), silu_(silu) {
  OV3D_CHECK(supports(in, out), "this build has no Winograd kernel for the convolution");
  weight_.reset(allocate(kPoints * kPoints * in * out));
  bias_.reset(allocate(out));
  std::copy(bias, bias + out, bias_.get());
  f64 g[9], half[18], full[kPoints * kPoints];
  for (i64 o = 0; o < out; ++o)
    for (i64 i = 0; i < in; ++i) {
      std::copy_n(weight + (o * in + i) * 9, 9, g);
      for (i64 j = 0; j < 3; ++j) weight_transform(g + j, 3, half + j, 3);                         // columns: [6][3]
      for (i64 p = 0; p < kPoints; ++p) weight_transform(half + 3 * p, 1, full + kPoints * p, 1);  // rows: [6][6]
      f32* const to = weight_.get() + o / kPanel * kPanel * in + i * kPanel + o % kPanel;
      for (i64 p = 0; p < kPoints * kPoints; ++p) to[p * out * in] = static_cast<f32>(full[p]);
    }
}

void WinogradConv::run(const Nhwc<const f32>& x, const Nhwc<f32>& y, i64 threads, const OpenMPRuntime& runtime) const {
  OV3D_CHECK(x.c == in_ && y.c == out_ && x.n == y.n && x.h == y.h && x.w == y.w,
             "the arrays do not match the convolution");
#if defined(__AVX512F__)
  parallel(y.n * ((y.h + 3) / 4) * ((y.w + 3) / 4), threads, runtime, [&](i64 begin, i64 end) {
    convolve_tiles(x, y, weight_.get(), bias_.get(), silu_, begin, end);
  });
#endif
}

PromptScores::PromptScores(const f32* prompts, i64 count, i64 dim, const f32* offsets) : count_(count), dim_(dim) {
  OV3D_CHECK(cpu_kernels_available(), "this build has no kernel for the prompt scores");
  OV3D_CHECK(count > 0 && dim > 0, "prompts must not be empty");
  const i64 floats = panels(count) * kPanel * dim;
  if (offsets) {
    offsets_.reset(allocate(panels(count) * kPanel));
    std::copy_n(offsets, count, offsets_.get());
    std::fill(offsets_.get() + count, offsets_.get() + panels(count) * kPanel, 0.f);
  }
  prompts_.reset(allocate(floats));
  std::fill_n(prompts_.get(), floats, 0.f);
  for (i64 p = 0; p < count; ++p)
    for (i64 k = 0; k < dim; ++k)
      prompts_[p / kPanel * kPanel * dim + k * kPanel + p % kPanel] = prompts[p * dim + k];
}

void PromptScores::all(const Nhwc<const f32>& features, f32 scale, f32 bias, f32* scores, i64 threads,
                       const OpenMPRuntime& runtime) const {
  OV3D_CHECK(features.c == dim_, "the features do not match the prompts");
#if defined(__AVX512F__)
  parallel(features.n * features.h * features.w, threads, runtime, [&](i64 begin, i64 end) {
    score_anchors(features, prompts_.get(), offsets_.get(), count_, scale, bias, begin, end,
                  [&](i64 anchor, i64 rows, i64 prompt, i64 columns, const f32* panel) {
                    for (i64 r = 0; r < rows; ++r)
                      std::copy_n(panel + r * kPanel, columns, scores + (anchor + r) * count_ + prompt);
                  });
  });
#endif
}

void PromptScores::best(const Nhwc<const f32>& features, f32 scale, f32 bias, f32* score, i64* prompt, i64 stride,
                        i64 threads, const OpenMPRuntime& runtime) const {
  OV3D_CHECK(features.c == dim_, "the features do not match the prompts");
#if defined(__AVX512F__)
  const i64 anchors = features.h * features.w;
  parallel(features.n * anchors, threads, runtime, [&](i64 begin, i64 end) {
    V top[kRows];  // per lane, over the panels of a run: the highest score and its prompt
    __m512i at[kRows];
    const __m512i lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    score_anchors(
        features, prompts_.get(), offsets_.get(), count_, scale, bias, begin, end,
        [&](i64 anchor, i64 rows, i64 first, i64 columns, const f32* panel) {
          for (i64 r = 0; r < rows; ++r) {
            if (first == 0) top[r] = _mm512_set1_ps(-1.f), at[r] = _mm512_setzero_si512();
            for (i64 v = 0; v < columns; v += 16) {
              const V s = _mm512_load_ps(panel + r * kPanel + v);
              const __mmask16 valid = static_cast<__mmask16>((1u << std::min<i64>(16, columns - v)) - 1);
              const __mmask16 higher = _mm512_mask_cmp_ps_mask(valid, s, top[r], _CMP_GT_OQ);
              top[r] = _mm512_mask_mov_ps(top[r], higher, s);
              at[r] = _mm512_mask_mov_epi32(at[r], higher,
                                            _mm512_add_epi32(lanes, _mm512_set1_epi32(static_cast<i32>(first + v))));
            }
            if (first + columns < count_) continue;
            alignas(64) f32 s[16];
            alignas(64) i32 p[16];
            _mm512_store_ps(s, top[r]);
            _mm512_store_si512(p, at[r]);
            int highest = 0;
            for (int l = 1; l < 16; ++l)
              if (s[l] > s[highest] || (s[l] == s[highest] && p[l] < p[highest])) highest = l;
            const i64 to = (anchor + r) / anchors * stride + (anchor + r) % anchors;
            score[to] = s[highest], prompt[to] = p[highest];
          }
        });
  });
#endif
}

void PixelBranch::add(const f32* weight, const f32* bias, i64 in, i64 out, i64 kernel, bool depthwise, bool silu) {
  OV3D_CHECK(cpu_kernels_available(), "this build has no kernel for single pixels");
  OV3D_CHECK((kernel == 1 || kernel == 3) && in > 0 && in % 16 == 0 && out > 0
                 && (!depthwise || (kernel == 3 && in == out)),
             "unsupported convolution");
  OV3D_CHECK(layers_.empty() || layers_.back().out == in, "the convolution does not follow the branch's last one");
  Layer l{in, out, kernel, depthwise, silu, nullptr, nullptr};
  l.bias.reset(allocate(panels(out) * kPanel));
  std::fill_n(l.bias.get(), panels(out) * kPanel, 0.f);
  std::copy_n(bias, out, l.bias.get());
  const i64 taps = kernel * kernel, floats = depthwise ? taps * in : panels(out) * kPanel * taps * in;
  l.weight.reset(allocate(floats));
  std::fill_n(l.weight.get(), floats, 0.f);
  for (i64 o = 0; o < out; ++o)
    for (i64 i = 0; i < (depthwise ? 1 : in); ++i)
      for (i64 t = 0; t < taps; ++t) {
        const f32 w = weight[(o * (depthwise ? 1 : in) + i) * taps + t];
        if (depthwise)
          l.weight[t * in + o] = w;
        else
          l.weight[o / kPanel * kPanel * taps * in + (t * in + i) * kPanel + o % kPanel] = w;
      }
  layers_.push_back(std::move(l));
}

void PixelBranch::run(const Nhwc<const f32>& x, const i64* image, const i64* pixel, i64 count, f32* out, i64 threads,
                      const OpenMPRuntime& runtime) const {
  OV3D_CHECK(!layers_.empty() && layers_.front().in == x.c, "the features do not match the branch");
  for (i64 i = 0; i < count; ++i)
    OV3D_CHECK(image[i] >= 0 && image[i] < x.n && pixel[i] >= 0 && pixel[i] < x.h * x.w, "pixel out of range");
#if defined(__AVX512F__)
  parallel(count, threads, runtime,
           [&](i64 begin, i64 end) { PixelBranchRun::run(layers_, x, image, pixel, out, begin, end); });
#endif
}

}  // namespace ov3d
