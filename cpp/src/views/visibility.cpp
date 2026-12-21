// project_frame: projection of mesh vertices into an RGB-D frame.
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "ov3d/views.hpp"

namespace ov3d {
namespace {

// World-to-camera transform: the inverse of the camera-to-world pose, by Gauss-Jordan elimination with
// partial pivoting in float64 (a general inverse: dataset rotations are only approximately orthonormal).
Mat4 invert_pose(const Mat4& pose) {
  for (const f64 x : pose) {
    if (!std::isfinite(x)) throw ValueError("pose must be finite");
  }
  f64 a[4][8];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      a[r][c] = pose[static_cast<size_t>(4 * r + c)];
      a[r][4 + c] = r == c ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int r = c + 1; r < 4; ++r) {
      if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
    }
    if (a[p][c] == 0.0) throw ValueError("pose is singular");
    if (p != c) std::swap(a[p], a[c]);
    const f64 pivot = a[c][c];
    for (f64& x : a[c]) x /= pivot;
    for (int r = 0; r < 4; ++r) {
      if (r == c) continue;
      const f64 f = a[r][c];
      for (int k = 0; k < 8; ++k) a[r][k] -= f * a[c][k];
    }
  }
  Mat4 inv;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) inv[static_cast<size_t>(4 * r + c)] = a[r][4 + c];
  }
  for (const f64 x : inv) {
    if (!std::isfinite(x)) throw ValueError("pose is singular");
  }
  return inv;
}

// depth must be non-empty, of the depth camera's size.
void check_depth(const Mat<f32>& depth, const Camera& depth_cam) {
  if (depth.rows != depth_cam.height || depth.cols != depth_cam.width) {
    throw ValueError("depth map " + std::to_string(depth.cols) + "x" + std::to_string(depth.rows) +
                     " does not match depth intrinsics " + std::to_string(depth_cam.width) + "x" +
                     std::to_string(depth_cam.height));
  }
  if (depth.rows <= 0 || depth.cols <= 0) throw ValueError("depth map must have nonzero width and height");
}

// Everything the kernel needs besides the per-vertex arrays.
struct KernelConsts {
  f64 t[12] = {0};   // rows 0-2 of the world-to-camera transform
  f64 cam[3] = {0};  // camera centre (pose[:3, 3])
  f64 ck[9] = {0};   // colour K (row-major)
  f64 dk[9] = {0};   // depth K (row-major)
  f64 color_w1 = 0, color_h1 = 0;  // colour width - 1, height - 1
  f32 color_w = 0, color_h = 0;    // colour width, height (the margin of the culled projection)
  f64 depth_w1 = 0, depth_h1 = 0;  // depth width - 1, height - 1
  f64 tol = 0;
  f32 rtol = 0;  // depth test of SAI3D (float32)
  bool shared_intrinsics = false;
  bool keep_depth = false;  // FrameProjection::z
};

KernelConsts make_consts(const Mat4& pose, const Camera& color_cam, const Camera& depth_cam,
                         const ProjectionParams& params) {
  KernelConsts c;
  const Mat4 world_to_cam = invert_pose(pose);
  std::copy(world_to_cam.begin(), world_to_cam.begin() + 12, c.t);
  c.cam[0] = pose[3];
  c.cam[1] = pose[7];
  c.cam[2] = pose[11];
  for (int i = 0; i < 9; ++i) {
    c.ck[i] = color_cam.K[i];
    c.dk[i] = depth_cam.K[i];
  }
  c.shared_intrinsics = std::equal(c.ck, c.ck + 9, c.dk);
  c.color_w1 = static_cast<f64>(color_cam.width) - 1.0;
  c.color_h1 = static_cast<f64>(color_cam.height) - 1.0;
  c.color_w = static_cast<f32>(color_cam.width);
  c.color_h = static_cast<f32>(color_cam.height);
  c.depth_w1 = static_cast<f64>(depth_cam.width - 1);
  c.depth_h1 = static_cast<f64>(depth_cam.height - 1);
  c.tol = params.depth_tolerance_m;
  c.rtol = static_cast<f32>(params.depth_rtol);
  c.keep_depth = params.keep_depth;
  return c;
}

// A frame's kept vertices, staged (room for every vertex of the kept chunks, uninitialised) and then copied into the
// projection's arrays at their final sizes. The kernel writes them in place (its vector versions a whole group at a
// time, past the kept ones).
struct Staging {
  UninitVector<i32> vertex;
  UninitVector<f32> uv, z;
  UninitVector<u8> flags;
};

// The kernel's vector version: 8 vertices per step, 4, or none.
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
#define OV3D_PROJECT_AVX512
#elif defined(__AVX2__)
#define OV3D_PROJECT_AVX2
#endif

#if defined(OV3D_PROJECT_AVX2)
// For a 4-bit lane mask k: lanes[k], the byte shuffle that moves the 32-bit lanes set in k to the front (in order);
// bit_lanes[k], the lanes as 32-bit 1 / 0.
struct CompressTable {
  alignas(16) u8 lanes[16][16];
  alignas(16) i32 bit_lanes[16][4];
  constexpr CompressTable() : lanes{}, bit_lanes{} {
    for (int k = 0; k < 16; ++k) {
      int o = 0;
      for (int lane = 0; lane < 4; ++lane) {
        bit_lanes[k][lane] = (k >> lane) & 1;
        if ((k >> lane) & 1) {
          for (int b = 0; b < 4; ++b) lanes[k][4 * o + b] = static_cast<u8>(4 * lane + b);
          ++o;
        }
      }
      for (int b = 4 * o; b < 16; ++b) lanes[k][b] = 0x80;
    }
  }
};
constexpr CompressTable kCompress;
#endif

// The per-vertex kernel over [begin, end), at most kVisChunk vertices: appends the vertices whose colour pixel lies
// within one pixel of the image (u in [-1, width], v in [-1, height]; visible vertices always do) that are visible or
// pass the depth test to the staging arrays at ``kept`` (advanced), and counts the visible ones.
//
// The decisions use the stored float32 values: rint(f32 u, v) (half to even, as consumers re-derive pixels with
// std::nearbyint), z_f32 > 0 and |f64(z_f32) - sample| <= tol. The depth sample is taken at the rounded depth pixel
// clamped to the map (also for vertices outside it: the depth test reads it), only when z_f32 > 0 and the pixel is
// finite (NaN / inf coordinates, degenerate intrinsics).
template <bool kSharedIntrinsics>
void project_block(const f32* __restrict vertices, const f32* __restrict normals, i64 begin, i64 end,
                   const KernelConsts& kc, const f32* __restrict depth, i64 depth_width, Staging& st, i64& kept,
                   i64& visible) {
  const KernelConsts c = kc;  // local copy: the constants can live in registers
  const i64 len = end - begin;
  i32* __restrict kept_vertex = st.vertex.data() + kept;
  f32* __restrict kept_uv = st.uv.data() + 2 * kept;
  f32* __restrict kept_z = st.z.data() + kept;
  u8* __restrict kept_flags = st.flags.data() + kept;
  i64 m = 0, visible_count = 0;
  // Separate contiguous coordinate arithmetic from the branches and irregular depth reads below;
  // explicit no-FMA SIMD matches the scalar float64 expression order bitwise.
  alignas(64) f32 color_u[kVisChunk], color_v[kVisChunk], z[kVisChunk];
  alignas(64) f32 round_u[kVisChunk], round_v[kVisChunk];
  alignas(64) f64 depth_u[kVisChunk], depth_v[kVisChunk];
  static_assert(kVisChunk <= 32767, "cand_idx requires kVisChunk <= 32767");
  i16 cand_idx[kVisChunk];
  i64 num_cand = 0;
  i64 j = 0;
#if defined(OV3D_PROJECT_AVX512)
  {
    // Eight vertices per step, every test included: the lanes compute what the scalar loops below do for a candidate
    // (the same float32 / float64 operations in the same order), and the kept ones are written out in vertex order.
    const __m512d t0 = _mm512_set1_pd(c.t[0]), t1 = _mm512_set1_pd(c.t[1]), t2 = _mm512_set1_pd(c.t[2]),
                  t3 = _mm512_set1_pd(c.t[3]);
    const __m512d t4 = _mm512_set1_pd(c.t[4]), t5 = _mm512_set1_pd(c.t[5]), t6 = _mm512_set1_pd(c.t[6]),
                  t7 = _mm512_set1_pd(c.t[7]);
    const __m512d t8 = _mm512_set1_pd(c.t[8]), t9 = _mm512_set1_pd(c.t[9]), t10 = _mm512_set1_pd(c.t[10]),
                  t11 = _mm512_set1_pd(c.t[11]);
    const __m256 vzero = _mm256_setzero_ps(), vneg1 = _mm256_set1_ps(-1.0f);
    const __m256 vcw = _mm256_set1_ps(c.color_w), vch = _mm256_set1_ps(c.color_h);
    const __m512d dzero = _mm512_setzero_pd(), dmax = _mm512_set1_pd(DBL_MAX);
    const __m512d cw1 = _mm512_set1_pd(c.color_w1), ch1 = _mm512_set1_pd(c.color_h1);
    const __m512d dw1 = _mm512_set1_pd(c.depth_w1), dh1 = _mm512_set1_pd(c.depth_h1);
    const __m512d tol = _mm512_set1_pd(c.tol), tiny = _mm512_set1_pd(1e-12);
    const __m512d cam0 = _mm512_set1_pd(c.cam[0]), cam1 = _mm512_set1_pd(c.cam[1]), cam2 = _mm512_set1_pd(c.cam[2]);
    const __m256 fabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), flt_max = _mm256_set1_ps(FLT_MAX);
    const __m256 rtol = _mm256_set1_ps(c.rtol);
    const __m512i width = _mm512_set1_epi64(depth_width);
    const __m256i lane_ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i take_x = _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i take_y = _mm512_setr_epi32(1, 4, 7, 10, 13, 16, 19, 22, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i take_z = _mm512_setr_epi32(2, 5, 8, 11, 14, 17, 20, 23, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i interleave = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    // x, y, z of eight consecutive points (24 floats from p) in float64.
    const auto load3 = [&](const f32* p, __m512d& x, __m512d& y, __m512d& z) {
      const __m512 a = _mm512_loadu_ps(p), b = _mm512_castps256_ps512(_mm256_loadu_ps(p + 16));
      x = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_permutex2var_ps(a, take_x, b)));
      y = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_permutex2var_ps(a, take_y, b)));
      z = _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_permutex2var_ps(a, take_z, b)));
    };
    // (x * a + y * b) + z * c
    const auto dot3 = [](__m512d x, __m512d a, __m512d y, __m512d b, __m512d z, __m512d d) {
      return _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(x, a), _mm512_mul_pd(y, b)), _mm512_mul_pd(z, d));
    };
    const auto within = [](__m512d v, __m512d lo, __m512d hi) {  // lo <= v <= hi
      return static_cast<__mmask8>(_mm512_cmp_pd_mask(v, lo, _CMP_GE_OQ) & _mm512_cmp_pd_mask(v, hi, _CMP_LE_OQ));
    };
    for (; j + 8 <= len; j += 8) {
      const i64 i = begin + j;
      __m512d x, y, w;
      load3(vertices + 3 * i, x, y, w);
      const __m512d pz = _mm512_add_pd(dot3(x, t8, y, t9, w, t10), t11);
      const __m256 zf = _mm512_cvtpd_ps(pz);
      const __mmask8 z_ok = _mm256_cmp_ps_mask(zf, vzero, _CMP_GT_OQ);
      if (!z_ok) continue;
      const __m512d px = _mm512_add_pd(dot3(x, t0, y, t1, w, t2), t3);
      const __m512d py = _mm512_add_pd(dot3(x, t4, y, t5, w, t6), t7);
      const auto project = [&](const f64* k, __m512d& u, __m512d& v) {
        const __m512d denom = dot3(px, _mm512_set1_pd(k[6]), py, _mm512_set1_pd(k[7]), pz, _mm512_set1_pd(k[8]));
        u = _mm512_div_pd(dot3(px, _mm512_set1_pd(k[0]), py, _mm512_set1_pd(k[1]), pz, _mm512_set1_pd(k[2])), denom);
        v = _mm512_div_pd(dot3(px, _mm512_set1_pd(k[3]), py, _mm512_set1_pd(k[4]), pz, _mm512_set1_pd(k[5])), denom);
      };
      __m512d du, dv;
      project(c.ck, du, dv);
      const __m256 uf = _mm512_cvtpd_ps(du), vf = _mm512_cvtpd_ps(dv);
      const __mmask8 cand = _mm256_mask_cmp_ps_mask(
          _mm256_mask_cmp_ps_mask(
              _mm256_mask_cmp_ps_mask(_mm256_mask_cmp_ps_mask(z_ok, uf, vneg1, _CMP_GE_OQ), uf, vcw, _CMP_LE_OQ), vf,
              vneg1, _CMP_GE_OQ),
          vf, vch, _CMP_LE_OQ);
      if (!cand) continue;
      if constexpr (!kSharedIntrinsics) project(c.dk, du, dv);
      du = _mm512_roundscale_pd(du, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      dv = _mm512_roundscale_pd(dv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      // The depth sample at the clamped depth pixel, 0 where the pixel is not finite (and for the lanes that are no
      // candidates: never read).
      const __mmask8 finite = static_cast<__mmask8>(_mm512_cmp_pd_mask(_mm512_abs_pd(du), dmax, _CMP_LE_OQ) &
                                                    _mm512_cmp_pd_mask(_mm512_abs_pd(dv), dmax, _CMP_LE_OQ));
      const __m512d col = _mm512_min_pd(_mm512_max_pd(du, dzero), dw1);
      const __m512d row = _mm512_min_pd(_mm512_max_pd(dv, dzero), dh1);
      const __m512i index =
          _mm512_add_epi64(_mm512_mul_epi32(_mm512_cvtepi32_epi64(_mm512_cvttpd_epi32(row)), width),
                           _mm512_cvtepi32_epi64(_mm512_cvttpd_epi32(col)));
      const __m256 sample = _mm512_mask_i64gather_ps(vzero, cand & finite, index, depth, 4);
      // Visibility: inside both images, a positive sample within tol of z, and facing the camera.
      const __m512d ru = _mm512_cvtps_pd(_mm256_round_ps(uf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      const __m512d rv = _mm512_cvtps_pd(_mm256_round_ps(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      const __m512d sd = _mm512_cvtps_pd(sample);
      const __mmask8 geometric = static_cast<__mmask8>(
          cand & within(ru, dzero, cw1) & within(rv, dzero, ch1) & within(du, dzero, dw1) & within(dv, dzero, dh1) &
          _mm512_cmp_pd_mask(sd, dzero, _CMP_GT_OQ) &
          _mm512_cmp_pd_mask(_mm512_abs_pd(_mm512_sub_pd(_mm512_cvtps_pd(zf), sd)), tol, _CMP_LE_OQ));
      // Facing the camera (computed for every lane: whether a lane is geometric is unpredictable).
      __m512d nx, ny, nz;
      load3(normals + 3 * i, nx, ny, nz);
      const __m512d dx = _mm512_sub_pd(cam0, x), dy = _mm512_sub_pd(cam1, y), dz = _mm512_sub_pd(cam2, w);
      const __m512d dot = dot3(nx, dx, ny, dy, nz, dz);
      __mmask8 facing = within(dot, dzero, dmax);
      if (geometric & ~facing) {  // the incidence cosine f32(dot / max(distance, 1e-12)) >= 0 (rare)
        const __m512d dist = _mm512_sqrt_pd(dot3(dx, dx, dy, dy, dz, dz));
        const __m512d least = _mm512_mask_mov_pd(dist, _mm512_cmp_pd_mask(dist, tiny, _CMP_LT_OQ), tiny);
        facing |= _mm256_cmp_ps_mask(_mm512_cvtpd_ps(_mm512_div_pd(dot, least)), vzero, _CMP_GE_OQ);
      }
      const __mmask8 visible_bits = geometric & facing;
      // Relative isclose(z, d) in float32.
      const __m256 za = _mm256_and_ps(zf, fabs_mask), sa = _mm256_and_ps(sample, fabs_mask);
      const __mmask8 finite_zs = static_cast<__mmask8>(_mm256_cmp_ps_mask(za, flt_max, _CMP_LE_OQ) &
                                                       _mm256_cmp_ps_mask(sa, flt_max, _CMP_LE_OQ));
      const __mmask8 close = _mm256_cmp_ps_mask(_mm256_and_ps(_mm256_sub_ps(zf, sample), fabs_mask),
                                                _mm256_mul_ps(rtol, sa), _CMP_LE_OQ);
      const __mmask8 depth_bits = static_cast<__mmask8>(
          cand & ((finite_zs & close) | (~finite_zs & _mm256_cmp_ps_mask(zf, sample, _CMP_EQ_OQ))));
      // The kept lanes, compacted in lane order and stored whole (the stores past the kept ones stay within the
      // staging arrays: the group's own vertices count in their sizes; the next group overwrites them).
      const __mmask8 keep = visible_bits | depth_bits;
      const __m256i ids = _mm256_add_epi32(_mm256_set1_epi32(static_cast<i32>(i)), lane_ids);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(kept_vertex + m), _mm256_maskz_compress_epi32(keep, ids));
      const __m512 uc = _mm512_castps256_ps512(_mm256_maskz_compress_ps(keep, uf));
      const __m512 vc = _mm512_castps256_ps512(_mm256_maskz_compress_ps(keep, vf));
      _mm512_storeu_ps(kept_uv + 2 * m, _mm512_permutex2var_ps(uc, interleave, vc));
      _mm256_storeu_ps(kept_z + m, _mm256_maskz_compress_ps(keep, zf));
      const __m256i tests = _mm256_or_si256(_mm256_maskz_set1_epi32(visible_bits, kProjVisible),
                                            _mm256_maskz_set1_epi32(depth_bits, kProjDepth));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(kept_flags + m),
                       _mm256_cvtepi32_epi8(_mm256_maskz_compress_epi32(keep, tests)));
      m += __builtin_popcount(keep);
      visible_count += __builtin_popcount(visible_bits);
    }
  }
#elif defined(OV3D_PROJECT_AVX2)
  {
    // Four vertices per step, every test included: the lanes compute what the scalar loops below do for a candidate
    // (the same float32 / float64 operations in the same order), and the kept ones are written out in vertex order.
    const __m256d t0 = _mm256_set1_pd(c.t[0]), t1 = _mm256_set1_pd(c.t[1]), t2 = _mm256_set1_pd(c.t[2]),
                  t3 = _mm256_set1_pd(c.t[3]);
    const __m256d t4 = _mm256_set1_pd(c.t[4]), t5 = _mm256_set1_pd(c.t[5]), t6 = _mm256_set1_pd(c.t[6]),
                  t7 = _mm256_set1_pd(c.t[7]);
    const __m256d t8 = _mm256_set1_pd(c.t[8]), t9 = _mm256_set1_pd(c.t[9]), t10 = _mm256_set1_pd(c.t[10]),
                  t11 = _mm256_set1_pd(c.t[11]);
    const __m256d ck0 = _mm256_set1_pd(c.ck[0]), ck1 = _mm256_set1_pd(c.ck[1]), ck2 = _mm256_set1_pd(c.ck[2]);
    const __m256d ck3 = _mm256_set1_pd(c.ck[3]), ck4 = _mm256_set1_pd(c.ck[4]), ck5 = _mm256_set1_pd(c.ck[5]);
    const __m256d ck6 = _mm256_set1_pd(c.ck[6]), ck7 = _mm256_set1_pd(c.ck[7]), ck8 = _mm256_set1_pd(c.ck[8]);
    const __m128 vzero = _mm_setzero_ps(), vneg1 = _mm_set1_ps(-1.0f);
    const __m128 vcw = _mm_set1_ps(c.color_w), vch = _mm_set1_ps(c.color_h);
    const __m256d dzero = _mm256_setzero_pd(), dmax = _mm256_set1_pd(DBL_MAX);
    const __m256d cw1 = _mm256_set1_pd(c.color_w1), ch1 = _mm256_set1_pd(c.color_h1);
    const __m256d dw1 = _mm256_set1_pd(c.depth_w1), dh1 = _mm256_set1_pd(c.depth_h1);
    const __m256d tol = _mm256_set1_pd(c.tol), tiny = _mm256_set1_pd(1e-12);
    const __m256d cam0 = _mm256_set1_pd(c.cam[0]), cam1 = _mm256_set1_pd(c.cam[1]), cam2 = _mm256_set1_pd(c.cam[2]);
    const __m256d dabs = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m128 fabs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff)), flt_max = _mm_set1_ps(FLT_MAX);
    const __m128 rtol = _mm_set1_ps(c.rtol);
    const __m256i width = _mm256_set1_epi64x(depth_width);
    const __m256i lanes_lo32 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);  // 64-bit masks to 32-bit lanes
    const __m128i lane_ids = _mm_setr_epi32(0, 1, 2, 3);
    const __m128i low_bytes = _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    // x, y, z of four consecutive points (12 floats from p) as three vectors.
    const auto load3 = [](const f32* p, __m128& x, __m128& y, __m128& z) {
      const __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p + 4), d = _mm_loadu_ps(p + 8);  // x0y0z0x1 y1z1x2y2 z2x3y3z3
      const __m128 t = _mm_shuffle_ps(b, d, _MM_SHUFFLE(2, 1, 3, 2));                       // x2 y2 x3 y3
      const __m128 u = _mm_shuffle_ps(a, b, _MM_SHUFFLE(1, 0, 3, 0));                       // x0 x1 y1 z1
      const __m128 v = _mm_shuffle_ps(a, b, _MM_SHUFFLE(0, 0, 2, 1));                       // y0 z0 y1 y1
      const __m128 w1 = _mm_shuffle_ps(a, b, _MM_SHUFFLE(1, 1, 2, 2));                      // z0 z0 z1 z1
      const __m128 w2 = _mm_shuffle_ps(d, d, _MM_SHUFFLE(3, 3, 0, 0));                      // z2 z2 z3 z3
      x = _mm_shuffle_ps(u, t, _MM_SHUFFLE(2, 0, 1, 0));
      y = _mm_shuffle_ps(v, t, _MM_SHUFFLE(3, 1, 2, 0));
      z = _mm_shuffle_ps(w1, w2, _MM_SHUFFLE(2, 0, 2, 0));
    };
    const auto to_lanes32 = [&](__m256d mask) {  // a 64-bit lane mask as a 32-bit lane mask
      return _mm_castsi128_ps(
          _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(mask), lanes_lo32)));
    };
    for (; j + 4 <= len; j += 4) {
      const i64 i = begin + j;
      __m128 xf, yf, zf3;
      load3(vertices + 3 * i, xf, yf, zf3);
      const __m256d x = _mm256_cvtps_pd(xf), y = _mm256_cvtps_pd(yf), w = _mm256_cvtps_pd(zf3);
      const __m256d pz = _mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(x, t8), _mm256_mul_pd(y, t9)), _mm256_mul_pd(w, t10)), t11);
      const __m128 zf = _mm256_cvtpd_ps(pz);
      const __m128 z_ok = _mm_cmpgt_ps(zf, vzero);
      if (!_mm_movemask_ps(z_ok)) continue;
      const __m256d px = _mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(x, t0), _mm256_mul_pd(y, t1)), _mm256_mul_pd(w, t2)), t3);
      const __m256d py = _mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(x, t4), _mm256_mul_pd(y, t5)), _mm256_mul_pd(w, t6)), t7);
      const __m256d denom =
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(px, ck6), _mm256_mul_pd(py, ck7)), _mm256_mul_pd(pz, ck8));
      const __m256d nu =
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(px, ck0), _mm256_mul_pd(py, ck1)), _mm256_mul_pd(pz, ck2));
      const __m256d nv =
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(px, ck3), _mm256_mul_pd(py, ck4)), _mm256_mul_pd(pz, ck5));
      const __m256d cu = _mm256_div_pd(nu, denom);
      const __m256d cv = _mm256_div_pd(nv, denom);
      const __m128 uf = _mm256_cvtpd_ps(cu);
      const __m128 vf = _mm256_cvtpd_ps(cv);
      const __m128 in_ok = _mm_and_ps(
          z_ok, _mm_and_ps(_mm_and_ps(_mm_cmpge_ps(uf, vneg1), _mm_cmple_ps(uf, vcw)),
                           _mm_and_ps(_mm_cmpge_ps(vf, vneg1), _mm_cmple_ps(vf, vch))));
      const int cand = _mm_movemask_ps(in_ok);
      if (!cand) continue;
      __m256d du = cu, dv = cv;
      if constexpr (!kSharedIntrinsics) {
        const __m256d dden = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(px, _mm256_set1_pd(c.dk[6])), _mm256_mul_pd(py, _mm256_set1_pd(c.dk[7]))),
            _mm256_mul_pd(pz, _mm256_set1_pd(c.dk[8])));
        du = _mm256_div_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(px, _mm256_set1_pd(c.dk[0])), _mm256_mul_pd(py, _mm256_set1_pd(c.dk[1]))),
                _mm256_mul_pd(pz, _mm256_set1_pd(c.dk[2]))),
            dden);
        dv = _mm256_div_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(px, _mm256_set1_pd(c.dk[3])), _mm256_mul_pd(py, _mm256_set1_pd(c.dk[4]))),
                _mm256_mul_pd(pz, _mm256_set1_pd(c.dk[5]))),
            dden);
      }
      du = _mm256_round_pd(du, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      dv = _mm256_round_pd(dv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      // The depth sample at the clamped depth pixel (std::clamp: v < 0 -> 0, else h1 < v -> h1), 0 where the pixel is
      // not finite (and for the lanes that are no candidates: never read).
      const __m256d finite =
          _mm256_and_pd(_mm256_cmp_pd(_mm256_and_pd(du, dabs), dmax, _CMP_LE_OQ),
                        _mm256_cmp_pd(_mm256_and_pd(dv, dabs), dmax, _CMP_LE_OQ));
      const __m256d col = _mm256_blendv_pd(_mm256_blendv_pd(du, dw1, _mm256_cmp_pd(dw1, du, _CMP_LT_OQ)), dzero,
                                           _mm256_cmp_pd(du, dzero, _CMP_LT_OQ));
      const __m256d row = _mm256_blendv_pd(_mm256_blendv_pd(dv, dh1, _mm256_cmp_pd(dh1, dv, _CMP_LT_OQ)), dzero,
                                           _mm256_cmp_pd(dv, dzero, _CMP_LT_OQ));
      const __m256i index = _mm256_add_epi64(
          _mm256_mul_epi32(_mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(row)), width),
          _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(col)));
      const __m128 sample =
          _mm256_mask_i64gather_ps(vzero, depth, index, _mm_and_ps(in_ok, to_lanes32(finite)), 4);
      // Visibility: inside both images, a positive sample within tol of z, and facing the camera.
      const __m256d ru = _mm256_cvtps_pd(_mm_round_ps(uf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      const __m256d rv = _mm256_cvtps_pd(_mm_round_ps(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      const __m256d zd = _mm256_cvtps_pd(zf), sd = _mm256_cvtps_pd(sample);
      __m256d geometric = _mm256_and_pd(
          _mm256_and_pd(_mm256_cmp_pd(ru, dzero, _CMP_GE_OQ), _mm256_cmp_pd(ru, cw1, _CMP_LE_OQ)),
          _mm256_and_pd(_mm256_cmp_pd(rv, dzero, _CMP_GE_OQ), _mm256_cmp_pd(rv, ch1, _CMP_LE_OQ)));
      geometric = _mm256_and_pd(
          geometric, _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(du, dzero, _CMP_GE_OQ), _mm256_cmp_pd(du, dw1, _CMP_LE_OQ)),
                                   _mm256_and_pd(_mm256_cmp_pd(dv, dzero, _CMP_GE_OQ), _mm256_cmp_pd(dv, dh1, _CMP_LE_OQ))));
      geometric = _mm256_and_pd(
          geometric, _mm256_and_pd(_mm256_cmp_pd(sd, dzero, _CMP_GT_OQ),
                                   _mm256_cmp_pd(_mm256_and_pd(_mm256_sub_pd(zd, sd), dabs), tol, _CMP_LE_OQ)));
      // Facing the camera (computed for every lane: whether a lane is geometric is unpredictable).
      __m128 nxf, nyf, nzf;
      load3(normals + 3 * i, nxf, nyf, nzf);
      const __m256d dx = _mm256_sub_pd(cam0, x), dy = _mm256_sub_pd(cam1, y), dz = _mm256_sub_pd(cam2, w);
      const __m256d dot = _mm256_add_pd(
          _mm256_add_pd(_mm256_mul_pd(_mm256_cvtps_pd(nxf), dx), _mm256_mul_pd(_mm256_cvtps_pd(nyf), dy)),
          _mm256_mul_pd(_mm256_cvtps_pd(nzf), dz));
      const int geometric_bits = _mm256_movemask_pd(geometric) & cand;
      int facing_bits = _mm256_movemask_pd(
          _mm256_and_pd(_mm256_cmp_pd(dot, dzero, _CMP_GE_OQ), _mm256_cmp_pd(dot, dmax, _CMP_LE_OQ)));
      if (geometric_bits & ~facing_bits) {  // the incidence cosine f32(dot / max(distance, 1e-12)) >= 0 (rare)
        const __m256d dist = _mm256_sqrt_pd(
            _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz)));
        const __m256d denom_b = _mm256_blendv_pd(dist, tiny, _mm256_cmp_pd(dist, tiny, _CMP_LT_OQ));
        const __m128 cosine = _mm256_cvtpd_ps(_mm256_div_pd(dot, denom_b));
        facing_bits |= _mm_movemask_ps(_mm_cmpge_ps(cosine, vzero));
      }
      const int visible_bits = geometric_bits & facing_bits;
      // Relative isclose(z, d) in float32.
      const __m128 za = _mm_and_ps(zf, fabs_mask), sa = _mm_and_ps(sample, fabs_mask);
      const __m128 finite_zs = _mm_and_ps(_mm_cmple_ps(za, flt_max), _mm_cmple_ps(sa, flt_max));
      const __m128 close = _mm_cmple_ps(_mm_and_ps(_mm_sub_ps(zf, sample), fabs_mask), _mm_mul_ps(rtol, sa));
      const int depth_bits =
          _mm_movemask_ps(_mm_blendv_ps(_mm_cmpeq_ps(zf, sample), close, finite_zs)) & cand;
      // The kept lanes, compacted in lane order and stored whole (the stores past the kept ones stay within the
      // staging arrays: the group's own vertices count in their sizes; the next group overwrites them).
      const int keep = visible_bits | depth_bits;
      const __m128i shuffle = _mm_load_si128(reinterpret_cast<const __m128i*>(kCompress.lanes[keep]));
      const auto compress = [&](__m128 v) {
        return _mm_castsi128_ps(_mm_shuffle_epi8(_mm_castps_si128(v), shuffle));
      };
      const __m128 uc = compress(uf), vc = compress(vf);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(kept_vertex + m),
                       _mm_shuffle_epi8(_mm_add_epi32(_mm_set1_epi32(static_cast<i32>(i)), lane_ids), shuffle));
      _mm_storeu_ps(kept_uv + 2 * m, _mm_unpacklo_ps(uc, vc));
      _mm_storeu_ps(kept_uv + 2 * m + 4, _mm_unpackhi_ps(uc, vc));
      _mm_storeu_ps(kept_z + m, compress(zf));
      const __m128i flags = _mm_or_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(kCompress.bit_lanes[visible_bits])),
                                         _mm_slli_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(kCompress.bit_lanes[depth_bits])), 1));
      const i32 flag_bytes = _mm_cvtsi128_si32(_mm_shuffle_epi8(_mm_shuffle_epi8(flags, shuffle), low_bytes));
      std::memcpy(kept_flags + m, &flag_bytes, 4);
      m += __builtin_popcount(static_cast<unsigned>(keep));
      visible_count += __builtin_popcount(static_cast<unsigned>(visible_bits));
    }
  }
#endif
  for (; j < len; ++j) {
    const i64 i = begin + j;
    const f64 x = vertices[3 * i + 0], y = vertices[3 * i + 1], w_z = vertices[3 * i + 2];
    const f64 pz = ((x * c.t[8] + y * c.t[9]) + w_z * c.t[10]) + c.t[11];
    const f32 zi = static_cast<f32>(pz);
    if (!(zi > 0.0f)) continue;
    const f64 px = ((x * c.t[0] + y * c.t[1]) + w_z * c.t[2]) + c.t[3];
    const f64 py = ((x * c.t[4] + y * c.t[5]) + w_z * c.t[6]) + c.t[7];
    auto project = [&](const f64* k) -> std::array<f64, 2> {
      const f64 denom = (px * k[6] + py * k[7]) + pz * k[8];
      return {((px * k[0] + py * k[1]) + pz * k[2]) / denom,
              ((px * k[3] + py * k[4]) + pz * k[5]) / denom};
    };
    const auto color_uv = project(c.ck);
    const f32 u = static_cast<f32>(color_uv[0]), v = static_cast<f32>(color_uv[1]);
    if (!(u >= -1.0f && u <= c.color_w && v >= -1.0f && v <= c.color_h)) continue;
    const auto depth_uv = kSharedIntrinsics ? color_uv : project(c.dk);
    color_u[j] = u;
    color_v[j] = v;
    z[j] = zi;
    round_u[j] = std::nearbyint(u);
    round_v[j] = std::nearbyint(v);
    depth_u[j] = std::nearbyint(depth_uv[0]);
    depth_v[j] = std::nearbyint(depth_uv[1]);
    cand_idx[num_cand++] = static_cast<i16>(j);
  }
  for (i64 ci = 0; ci < num_cand; ++ci) {
    const i64 k = cand_idx[ci];
    const f32 u = color_u[k], v = color_v[k], zi = z[k];
    const f64 du = depth_u[k], dv = depth_v[k];
    f32 sample = 0.0f;
    if (std::isfinite(du) && std::isfinite(dv)) {  // finite before the integer conversion
      const i64 row = static_cast<i64>(std::clamp(dv, 0.0, c.depth_h1));
      const i64 col = static_cast<i64>(std::clamp(du, 0.0, c.depth_w1));
      sample = depth[row * depth_width + col];
    }
    const i64 i = begin + k;
    const f32 ru = round_u[k], rv = round_v[k];
    const bool geometric = ru >= 0.0f && ru <= c.color_w1 && rv >= 0.0f && rv <= c.color_h1 &&
                           du >= 0.0 && du <= c.depth_w1 && dv >= 0.0 && dv <= c.depth_h1 && sample > 0.0f &&
                           std::fabs(static_cast<f64>(zi) - static_cast<f64>(sample)) <= c.tol;
    bool visible = false;
    if (geometric) {
      // Back-face test: incidence cosine f32(dot / max(distance, 1e-12)) >= 0. A finite dot >= 0 (-0 included) gives a
      // cosine >= +-0 whatever the distance (never NaN, as dot is not), so the cosine is computed only otherwise.
      const f64 x = vertices[3 * i], y = vertices[3 * i + 1], w_z = vertices[3 * i + 2];
      const f64 dx = c.cam[0] - x, dy = c.cam[1] - y, dz = c.cam[2] - w_z;
      const f64 dot = (static_cast<f64>(normals[3 * i + 0]) * dx + static_cast<f64>(normals[3 * i + 1]) * dy) +
                      static_cast<f64>(normals[3 * i + 2]) * dz;
      visible = (dot >= 0.0 && dot <= DBL_MAX) ||
                static_cast<f32>(dot / std::max(std::sqrt((dx * dx + dy * dy) + dz * dz), 1e-12)) >= 0.0f;
    }
    // Relative isclose(z, d) in float32: |z - d| <= rtol * |d| for finite pairs, z == d otherwise.
    const bool finite = std::fabs(zi) <= FLT_MAX && std::fabs(sample) <= FLT_MAX;
    const bool depth_ok = finite ? std::fabs(zi - sample) <= c.rtol * std::fabs(sample) : zi == sample;
    const u8 tests = static_cast<u8>((visible ? kProjVisible : 0) | (depth_ok ? kProjDepth : 0));
    kept_vertex[m] = static_cast<i32>(i);  // written always, kept (m advances) when a test holds
    kept_uv[2 * m] = u;
    kept_uv[2 * m + 1] = v;
    kept_z[m] = zi;
    kept_flags[m] = tests;
    m += tests != 0;
    visible_count += visible;
  }
  kept += m;
  visible += visible_count;
}

// True when no point of the box (min xyz, max xyz) has camera z > 0 and a colour pixel inside the image
// (u in [-1, width], v in [-1, height]: a superset of the rint test). Pinhole colour intrinsics only (K[6] =
// K[7] = 0, K[8] > 0), where the projection's denominator is a positive multiple of z: every condition is
// then linear in the point, so its maximum over the box is reached at a corner. The boxes are padded
// (vertex_chunks), so rounding in this test or in the per-vertex projection cannot cull a needed vertex.
// Non-finite values: false (never culled).
bool box_outside(const f64* box, const KernelConsts& c) {
  constexpr f64 kNegInf = -std::numeric_limits<f64>::infinity();
  f64 mz = kNegInf, mu0 = kNegInf, mu1 = kNegInf, mv0 = kNegInf, mv1 = kNegInf;
  const f64 W = c.color_w1 + 1.0, H = c.color_h1 + 1.0;
  for (int k = 0; k < 8; ++k) {
    const f64 x = box[(k & 1) ? 3 : 0], y = box[(k & 2) ? 4 : 1], w = box[(k & 4) ? 5 : 2];
    const f64 px = ((x * c.t[0] + y * c.t[1]) + w * c.t[2]) + c.t[3];
    const f64 py = ((x * c.t[4] + y * c.t[5]) + w * c.t[6]) + c.t[7];
    const f64 pz = ((x * c.t[8] + y * c.t[9]) + w * c.t[10]) + c.t[11];
    const f64 den = pz * c.ck[8];
    const f64 nu = (px * c.ck[0] + py * c.ck[1]) + pz * c.ck[2];
    const f64 nv = (px * c.ck[3] + py * c.ck[4]) + pz * c.ck[5];
    mz = std::max(mz, pz);
    mu0 = std::max(mu0, nu + den);
    mu1 = std::max(mu1, W * den - nu);
    mv0 = std::max(mv0, nv + den);
    mv1 = std::max(mv1, H * den - nv);
  }
  if (!(std::isfinite(mz) && std::isfinite(mu0) && std::isfinite(mu1) && std::isfinite(mv0) && std::isfinite(mv1)))
    return false;
  return mz <= 0.0 || mu0 < 0.0 || mu1 < 0.0 || mv0 < 0.0 || mv1 < 0.0;
}

}  // namespace

VertexChunks vertex_chunks(const f32* vertices, i64 n, ThreadPool* pool) {
  if (n < 0) throw ValueError("vertex_chunks: negative vertex count");
  if (n > 0 && !vertices) throw ValueError("vertex_chunks: null vertices");
  VertexChunks out;
  out.num_vertices = n;
  const i64 C = (n + kVisChunk - 1) / kVisChunk;
  out.box.assign(static_cast<size_t>(6 * C), 0.0);
  parallel_for(pool, 0, C, 64, [&](i64 c0, i64 c1) {
    constexpr f64 kInf = std::numeric_limits<f64>::infinity();
    for (i64 c = c0; c < c1; ++c) {
      f64* b = out.box.data() + 6 * c;
      f64 lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
      bool finite = true;
      for (i64 i = c * kVisChunk, e = std::min(n, (c + 1) * kVisChunk); i < e; ++i)
        for (int k = 0; k < 3; ++k) {
          const f64 x = vertices[3 * i + k];
          finite = finite && std::isfinite(x);
          lo[k] = std::min(lo[k], x);
          hi[k] = std::max(hi[k], x);
        }
      for (int k = 0; k < 3; ++k) {
        // Padding of 0.1 mm plus 1e-6 of the coordinate: far above the float64 rounding of the projection,
        // far below the extent of a chunk.
        const f64 pad = 1e-4 + 1e-6 * std::max(std::fabs(lo[k]), std::fabs(hi[k]));
        b[k] = finite ? lo[k] - pad : -kInf;
        b[3 + k] = finite ? hi[k] + pad : kInf;
      }
    }
  });
  return out;
}

FrameProjection project_frame(const f32* vertices, const f32* normals, i64 n, const Mat4& pose, const Camera& color_cam,
                              const Camera& depth_cam, const Mat<f32>& depth, const ProjectionParams& params,
                              const VertexChunks& chunks) {
  if (n < 0) throw ValueError("project_frame: negative vertex count");
  if (n > std::numeric_limits<i32>::max()) throw ValueError("project_frame: more than 2^31 - 1 vertices");
  if (n > 0 && (!vertices || !normals)) throw ValueError("project_frame: null vertices");
  if (chunks.num_vertices != n) throw ValueError("project_frame: the chunks are not of the projected vertices");
  check_depth(depth, depth_cam);
  const KernelConsts c = make_consts(pose, color_cam, depth_cam, params);
  const bool cull = color_cam.K[6] == 0.0 && color_cam.K[7] == 0.0 && color_cam.K[8] > 0.0;  // pinhole: box culling
  // The chunks that can hold a kept vertex (vertex order). The arrays are reserved for all their vertices, so that
  // they never grow, and trimmed to their sizes at the end: a scene stores the projections it computes ahead until
  // their frames are processed.
  const i64 C = (n + kVisChunk - 1) / kVisChunk;
  std::vector<i32> kept;
  i64 upper = 0;
  for (i64 ch = 0; ch < C; ++ch)
    if (!cull || !box_outside(chunks.box.data() + 6 * ch, c)) {
      kept.push_back(static_cast<i32>(ch));
      upper += std::min(n, (ch + 1) * kVisChunk) - ch * kVisChunk;
    }
  Staging st;
  st.vertex.resize(static_cast<size_t>(upper));
  st.uv.resize(static_cast<size_t>(2 * upper));
  st.z.resize(static_cast<size_t>(upper));
  st.flags.resize(static_cast<size_t>(upper));
  i64 m = 0, visible = 0;
  const auto block = c.shared_intrinsics ? project_block<true> : project_block<false>;
  for (const i64 ch : kept)
    block(vertices, normals, ch * kVisChunk, std::min(n, (ch + 1) * kVisChunk), c, depth.data.data(), depth.cols, st,
          m, visible);
  FrameProjection out;
  out.num_vertices = n;
  out.num_visible = visible;
  out.vertex.assign(st.vertex.data(), st.vertex.data() + m);
  out.uv.assign(st.uv.data(), st.uv.data() + 2 * m);
  if (c.keep_depth) out.z.assign(st.z.data(), st.z.data() + m);
  out.flags.assign(st.flags.data(), st.flags.data() + m);
  return out;
}

}  // namespace ov3d
