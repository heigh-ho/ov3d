#include "ov3d/masks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ov3d/parallel.hpp"

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "masks.cpp packs the mask bits from little-endian 64-bit words"
#endif

namespace ov3d {
namespace {

// The two input samples of an output index and their weights, as PyTorch's upsample_bilinear2d
// (align_corners=False) computes them in float: src = scale * (o + 0.5) - 0.5 clamped at 0, i0 = floor(src),
// i1 = i0 + 1 but for the last input index, w1 = src - i0, w0 = 1 - w1.
struct Tap {
  i32 i0, i1;
  f32 w0, w1;
};

Tap linear_tap(f32 scale, i64 out_index, i32 in_size) {
  f32 src = scale * (static_cast<f32>(out_index) + 0.5f) - 0.5f;
  if (src < 0.f) src = 0.f;
  const i32 i0 = std::min(static_cast<i32>(src), in_size - 1);
  const i32 i1 = i0 + (i0 < in_size - 1 ? 1 : 0);
  const f32 w1 = std::min(std::max(src - static_cast<f32>(i0), 0.f), 1.f);
  return {i0, i1, 1.f - w1, w1};
}

// The taps of output indices [lo, hi) of a stage, offset by ``shift``: linear (scale > 0) or the identity.
void make_taps(std::vector<Tap>& taps, i32 lo, i32 hi, f32 scale, i32 in_size, i32 shift) {
  taps.resize(static_cast<size_t>(hi - lo));
  for (i32 o = lo; o < hi; ++o) {
    Tap t = scale > 0.f ? linear_tap(scale, o, in_size) : Tap{o, o, 1.f, 0.f};
    t.i0 += shift, t.i1 += shift;
    taps[o - lo] = t;
  }
}

// Taps made relative to the first input index of a buffer.
void rebase(std::vector<Tap>& taps, i32 first) {
  for (Tap& t : taps) t.i0 -= first, t.i1 -= first;
}

// One bilinear stage, w_y0 * (w_x0 * in[y0][x0] + w_x1 * in[y0][x1]) + w_y1 * (w_x0 * in[y1][x0] + w_x1 * in[y1][x1])
// as PyTorch evaluates it, separably: each input row read is interpolated horizontally once (the parentheses),
// then each output row blends two of them. ``in``: the input rows the taps read (row stride ``in_stride``), ``out``:
// rows.size() x cols.size().
void bilinear(const f32* in, i64 in_stride, const std::vector<Tap>& rows, const std::vector<Tap>& cols, f32* out,
              std::vector<f32>& horizontal) {
  const i32 in_rows = rows.back().i1 + 1;
  const i64 nc = static_cast<i64>(cols.size());
  horizontal.resize(static_cast<size_t>(in_rows * nc));
  for (i32 r = 0; r < in_rows; ++r) {
    const f32* src = in + r * in_stride;
    f32* h = horizontal.data() + r * nc;
    for (i64 j = 0; j < nc; ++j) h[j] = cols[j].w0 * src[cols[j].i0] + cols[j].w1 * src[cols[j].i1];
  }
  for (size_t o = 0; o < rows.size(); ++o) {
    const Tap t = rows[o];
    const f32* a = horizontal.data() + t.i0 * nc;
    const f32* b = horizontal.data() + t.i1 * nc;
    f32* dst = out + static_cast<i64>(o) * nc;
    for (i64 j = 0; j < nc; ++j) dst[j] = t.w0 * a[j] + t.w1 * b[j];
  }
}

// The pixels p of [0, size) with bound <= p: from ceil(bound), clamped to [0, size].
i32 first_pixel(f32 bound, i32 size) {
  const f32 c = std::ceil(bound);
  return c <= 0.f ? 0 : c >= static_cast<f32>(size) ? size : static_cast<i32>(c);
}

// A thread's buffers, reused from mask to mask.
struct Scratch {
  std::vector<Tap> rows1, cols1, rows2, cols2;
  std::vector<f32> logits, upsampled, values, horizontal;
  std::vector<u8> flags;
};

void decode_one(const f32* coeff, const f32* proto, i32 mh, i32 mw, i32 k, const f32* box, const MaskGrid& g,
                u8* packed, u8* nonempty, Scratch& s) {
  *nonempty = 0;
  if (std::isnan(box[0]) || std::isnan(box[1]) || std::isnan(box[2]) || std::isnan(box[3])) return;
  const i32 x_lo = first_pixel(box[0], g.grid_w), x_hi = first_pixel(box[2], g.grid_w);
  const i32 y_lo = first_pixel(box[1], g.grid_h), y_hi = first_pixel(box[3], g.grid_h);
  if (x_lo >= x_hi || y_lo >= y_hi) return;
  const bool resize = g.content_h != g.grid_h || g.content_w != g.grid_w;
  // Stage 2, the box's grid pixels from the upsampled prototype grid (the content resized, or cropped only).
  make_taps(s.rows2, y_lo, y_hi, resize ? static_cast<f32>(g.content_h) / static_cast<f32>(g.grid_h) : 0.f,
            g.content_h, g.top);
  make_taps(s.cols2, x_lo, x_hi, resize ? static_cast<f32>(g.content_w) / static_cast<f32>(g.grid_w) : 0.f,
            g.content_w, g.left);
  const i32 u_lo = s.rows2.front().i0, u_hi = s.rows2.back().i1 + 1;
  const i32 v_lo = s.cols2.front().i0, v_hi = s.cols2.back().i1 + 1;
  // Stage 1, those upsampled pixels from the prototype grid (the maps are monotonic: a range reads a range).
  const f32 up = g.factor > 1 ? 1.f / static_cast<f32>(g.factor) : 0.f;
  make_taps(s.rows1, u_lo, u_hi, up, mh, 0);
  make_taps(s.cols1, v_lo, v_hi, up, mw, 0);
  const i32 p_lo = s.rows1.front().i0, p_hi = s.rows1.back().i1 + 1;
  const i32 q_lo = s.cols1.front().i0, q_hi = s.cols1.back().i1 + 1;
  // The mask logits of the prototype pixels read: the coefficients' dot product with each pixel's prototypes,
  // summed in order (8 pixels at a time).
  const i32 pw = q_hi - q_lo;
  s.logits.resize(static_cast<size_t>(p_hi - p_lo) * pw);
  for (i32 p = p_lo; p < p_hi; ++p) {
    const f32* row = proto + (static_cast<i64>(p) * mw + q_lo) * k;
    f32* out = s.logits.data() + static_cast<i64>(p - p_lo) * pw;
    i32 q = 0;
    for (; q + 8 <= pw; q += 8) {
      f32 sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const f32* v = row + static_cast<i64>(q) * k;
      for (i32 c = 0; c < k; ++c) {
        const f32 w = coeff[c];
        for (i32 l = 0; l < 8; ++l) sum[l] += w * v[l * k + c];
      }
      std::memcpy(out + q, sum, sizeof(sum));
    }
    for (; q < pw; ++q) {
      const f32* v = row + static_cast<i64>(q) * k;
      f32 sum = 0.f;
      for (i32 c = 0; c < k; ++c) sum += coeff[c] * v[c];
      out[q] = sum;
    }
  }
  // The upsampled logits read (the prototype logits themselves without upsampling).
  const f32* upsampled = s.logits.data();
  i64 upsampled_stride = pw;
  if (g.factor > 1) {
    rebase(s.rows1, p_lo), rebase(s.cols1, q_lo);
    s.upsampled.resize(static_cast<size_t>(u_hi - u_lo) * (v_hi - v_lo));
    bilinear(s.logits.data(), pw, s.rows1, s.cols1, s.upsampled.data(), s.horizontal);
    upsampled = s.upsampled.data();
    upsampled_stride = v_hi - v_lo;
  }
  // The box's values on the grid.
  const i32 nx = x_hi - x_lo;
  const f32* values = upsampled;
  i64 values_stride = upsampled_stride;
  if (resize) {
    rebase(s.rows2, u_lo), rebase(s.cols2, v_lo);
    s.values.resize(static_cast<size_t>(y_hi - y_lo) * nx);
    bilinear(upsampled, upsampled_stride, s.rows2, s.cols2, s.values.data(), s.horizontal);
    values = s.values.data();
    values_stride = nx;
  }
  // Thresholded and packed row by row: 0/1 flags from the byte boundary before the row's first pixel, each 8
  // read as a little-endian word w whose bits 56..63 of w * 0x8040201008040201 are the flags in order (the
  // partial products below bit 56 occupy distinct bits, so no carry reaches them), OR-ed into the mask's bytes.
  std::uint64_t any = 0;
  for (i32 y = y_lo; y < y_hi; ++y) {
    const f32* v = values + static_cast<i64>(y - y_lo) * values_stride;
    const i64 first_bit = static_cast<i64>(y) * g.grid_w + x_lo;
    const i64 lead = first_bit & 7;
    const i64 bytes = (lead + nx + 7) / 8;
    s.flags.assign(static_cast<size_t>(bytes * 8), 0);
    u8* flags = s.flags.data() + lead;
    for (i32 j = 0; j < nx; ++j) flags[j] = v[j] > g.mask_logit;
    u8* out = packed + (first_bit >> 3);
    for (i64 b = 0; b < bytes; ++b) {
      std::uint64_t w;
      std::memcpy(&w, s.flags.data() + 8 * b, 8);
      any |= w;
      out[b] |= static_cast<u8>((w * 0x8040201008040201ull) >> 56);
    }
  }
  *nonempty = any != 0;
}

}  // namespace

void decode_masks(const f32* coefficients, const f32* protos, const i64* image, const f32* boxes, i64 n, i64 images,
                  i32 mh, i32 mw, i32 k, const MaskGrid& grid, u8* packed, u8* nonempty, ThreadPool* pool) {
  if (grid.grid_h < 1 || grid.grid_w < 1 || grid.factor < 1 || mh < 1 || mw < 1 || k < 0)
    throw ValueError("decode_masks: empty grid or prototypes");
  if (grid.top < 0 || grid.left < 0 || grid.content_h < 1 || grid.content_w < 1 ||
      static_cast<i64>(grid.top) + grid.content_h > static_cast<i64>(grid.factor) * mh ||
      static_cast<i64>(grid.left) + grid.content_w > static_cast<i64>(grid.factor) * mw)
    throw ValueError("decode_masks: the content is not inside the upsampled prototype grid");
  for (i64 i = 0; i < n; ++i)
    if (image[i] < 0 || image[i] >= images) throw ValueError("decode_masks: image index out of range");
  const i64 row_bytes = (static_cast<i64>(grid.grid_h) * grid.grid_w + 7) / 8;
  parallel_for(pool, 0, n, 1, [&](i64 a, i64 b) {
    thread_local Scratch scratch;
    for (i64 i = a; i < b; ++i) {
      u8* row = packed + i * row_bytes;
      std::memset(row, 0, static_cast<size_t>(row_bytes));
      decode_one(coefficients + i * k, protos + image[i] * static_cast<i64>(mh) * mw * k, mh, mw, k, boxes + 4 * i,
                 grid, row, nonempty + i, scratch);
    }
  });
}

}  // namespace ov3d
