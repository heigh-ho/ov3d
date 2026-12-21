// frame_pre + frame_post (frame.hpp): one frame's YOLOE prediction + its projection (views.hpp project_frame) ->
// FrameEvidence.
//
// Every output samples the masks at the pixel of a vertex, so the work is organised around the "needed"
// vertices (pixel inside the mask grid, used by at least one output). frame_pre (without the superpoints):
//   1. classify  one branch-free (vectorised) pass over the projected vertices (visible or passing the depth
//                test: the only ones an output uses) computes the pixel and the output flags; needed
//                vertices are compacted in vertex order.
//   2. pixels    one slot per needed pixel (per-word bitmask + prefix popcount).
//   3. sweep     the packed masks in blocks of 64 words: the union of all masks (coverage), the masks
//                present in the block and, for each needed pixel, the masks covering it as a bitset over
//                owner priority ranks (rank 0 wins), so the owner is the mask of the lowest rank: one row per run
//                of a word's needed pixels with equal rows (found word-parallel), interned as a class.
//                Needed pixels outside the union share one class (frame_post: the layout pseudo-masks). With the
//                depth gate, also the covering masks near whose edge each needed pixel lies (word-parallel
//                4-neighbour test).
//   4. codes     each needed vertex's class and output flags (and its slot for the layout pseudo-masks); with the
//                depth gate, the visible vertices on interior mask pixels and
//   4b. gate     per-mask [q05 - margin, q95 + margin] depth ranges over them (grouped by class first) via
//                std::nth_element.
// frame_post:
//   5. leaves    the needed vertices' leaves; the layout roles of the uncovered pixels' visible vertices give
//                those pixels a class per role set.
//   6. buckets   needed vertices sorted by leaf (stable counting sort) with their codes (and depths).
//   7. leaves    SAI3D counts and correspondence counts, leaf by leaf (depth gate: the owner is the covering
//                mask of the lowest rank whose depth range holds the vertex's depth).
// Counts are exact, so results are deterministic.
// Neither per-mask images nor an id_map are materialised.
#include "ov3d/frame.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>
#if defined(__BMI2__) && !defined(__znver1__) && !defined(__znver2__)
#include <immintrin.h>
#endif

#include "ov3d/util.hpp"

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "frame.cpp reads the packed masks as little-endian 64-bit words"
#endif

namespace ov3d {
namespace {

// Grow-only uninitialised array kept by FrameWorkspace across frames: pages are touched only where
// written (std::vector would value-initialise every element whenever it grows).
template <class T>
class Scratch {
 public:
  T* get(i64 n) {
    if (n > capacity_) {
      data_.reset(new T[static_cast<size_t>(n)]);
      capacity_ = n;
    }
    return data_.get();
  }
  T* get_spare(i64 n) { return get(n > capacity_ ? std::max(n + n / 2, 2 * capacity_) : n); }

 private:
  std::unique_ptr<T[]> data_;
  i64 capacity_ = 0;
};

}  // namespace

struct FrameWorkspace::Buffers {
  // frame_pre
  Scratch<i32> pixel;            // 1. needed vertices' pixels (vertex order)
  Scratch<u8> flags;             //    and output flags
  std::vector<u64> pixel_bits;   // 2. needed pixels of each image word
  std::vector<i32> base;         //    slot of the first needed pixel of each word
  std::vector<i32> slot_class;   // 3. class of each slot (see SlotClasses)
  std::vector<u64> row_block;
  std::vector<i32> class_table;
  std::vector<u8> class_inner;
  Scratch<i32> sample_class;     // 4. depth gate: class of each visible vertex with an interior mask
  Scratch<f32> sample_z;         //    camera depth of each such sample
  Scratch<f32> class_samples;    //    their depths grouped by class
  Scratch<f32> rank_samples;     //    depths gathered per mask rank
  std::vector<i64> class_start, rank_offset, rank_fill;
  // frame_post
  Scratch<i32> leaf;             // 5. leaves of the needed vertices
  std::vector<u8> slot_roles;    //    layout roles of the candidates on each uncovered slot
  Scratch<u32> entry;            // 6. payload in leaf order: class << 2 | kCorr / kSai3d flags
  Scratch<f32> entry_z;          //    depth gate: camera depths in leaf order
};

FrameWorkspace::FrameWorkspace() : buffers_(std::make_unique<Buffers>()) {}
FrameWorkspace::~FrameWorkspace() = default;

namespace {

// Output flags of a needed vertex (all imply a pixel inside the image).
constexpr u32 kCorr = 1;       // visible                                    -> correspondences
constexpr u32 kSai3d = 2;      // passes the depth test                      -> SAI3D counts

constexpr i64 kWordsPerBlock = 64;  // sweep block: 64 mask words = 4096 pixels
constexpr i64 kGateSamples = 8;

inline int pixel_bit(i64 pixel) { return static_cast<int>(pixel & 63) ^ 7; }
inline int ctz64(u64 x) { return __builtin_ctzll(x); }
inline int popcount64(u64 x) { return __builtin_popcountll(x); }

// compress: the bits of x at the set bits of m, packed to the low end (PEXT); deposit: the inverse (PDEP). Not the
// instructions on AMD before Zen 3 (microcoded there).
#if defined(__BMI2__) && !defined(__znver1__) && !defined(__znver2__)
inline u64 compress(u64 x, u64 m) { return _pext_u64(x, m); }
inline u64 deposit(u64 x, u64 m) { return _pdep_u64(x, m); }
#else
inline u64 compress(u64 x, u64 m) {
  u64 out = 0;
  for (u64 b = 1; m; m &= m - 1, b <<= 1)
    if (x & m & (~m + 1)) out |= b;
  return out;
}
inline u64 deposit(u64 x, u64 m) {
  u64 out = 0;
  for (u64 b = 1; m; m &= m - 1, b <<= 1)
    if (x & b) out |= m & (~m + 1);
  return out;
}
#endif

inline i64 slot_of(const i32* base, const u64* pixel_bits, i64 w, int bit) {
  return base[w] + popcount64(pixel_bits[w] & ((u64{1} << bit) - 1));
}

class PackedMasks {
 public:
  explicit PackedMasks(const FramePrediction& p)
      : data_(p.masks()), row_bytes_(p.row_bytes()), num_words_((p.row_bytes() + 7) / 8) {
    const i64 last = static_cast<i64>(p.height) * p.width - (num_words_ - 1) * 64;
    for (i64 j = 0; j < last; ++j) tail_mask_ |= u64{1} << (j ^ 7);
  }
  i64 num_words() const { return num_words_; }
  u64 load(i32 m, i64 w) const {
    const u8* src = data_ + static_cast<i64>(m) * row_bytes_ + w * 8;
    u64 x = 0;
    if (w + 1 < num_words_) {
      std::memcpy(&x, src, 8);
      return x;
    }
    std::memcpy(&x, src, static_cast<size_t>(row_bytes_ - w * 8));
    return x & tail_mask_;
  }
  // Word k of mask m in reading order (pixel 64k + j at bit 63 - j); out-of-image bits read as 1.
  u64 swapped(i32 m, i64 k) const {
    if (k < 0 || k >= num_words_) return ~u64{0};
    const u64 x = load(m, k);
    return __builtin_bswap64(k + 1 < num_words_ ? x : x | ~tail_mask_);
  }
  u64 window(i32 m, i64 q) const {
    const i64 k = q >= 0 ? q / 64 : -((63 - q) / 64);
    const int s = static_cast<int>(q - 64 * k);
    const u64 a = swapped(m, k);
    return s == 0 ? a : (a << s) | (swapped(m, k + 1) >> (64 - s));
  }
  // Pixels of ``target`` (pixels of mask m in word w) adjacent (4-connected) to a pixel outside m
  // (pixels outside the image count as inside m).
  u64 near_edge(i32 m, i64 w, u64 target, i64 width, i64 column, const u64 col[2]) const {
    u64 inside;
    if (width % 64 == 0) {
      const i64 wpr = width / 64;
      const u64 c0 = swapped(m, w);
      const u64 p0 = column == 0 ? ~u64{0} : swapped(m, w - 1);
      const u64 n0 = column == wpr - 1 ? ~u64{0} : swapped(m, w + 1);
      inside = ((c0 >> 1) | (p0 << 63)) & ((c0 << 1) | (n0 >> 63)) & swapped(m, w - wpr) & swapped(m, w + wpr);
    } else {
      const i64 q = 64 * w;
      inside = (window(m, q - 1) | col[0]) & (window(m, q + 1) | col[1]) & window(m, q - width) & window(m, q + width);
    }
    return target & ~__builtin_bswap64(inside);
  }
  static void column_masks(i64 w, i64 width, u64 col[2]) {
    col[0] = col[1] = 0;
    const i64 q = 64 * w;
    auto set = [](u64& mask, i64 t) {
      if (t >= 0 && t < 64) mask |= u64{1} << (63 - t);
    };
    for (i64 t = (width - q % width) % width - width; t <= 64; t += width) {
      set(col[0], t);
      set(col[1], t - 1);
    }
  }
  u64 or_words(i32 m, i64 w0, i64 w1, u64* acc) const {
    u64 any = 0;
    const u8* row = data_ + static_cast<i64>(m) * row_bytes_;
    const i64 full_end = std::min(w1, num_words_ - 1);
    for (i64 w = w0; w < full_end; ++w) {
      u64 x;
      std::memcpy(&x, row + w * 8, 8);
      acc[w - w0] |= x;
      any |= x;
    }
    for (i64 w = std::max(w0, full_end); w < w1; ++w) {
      const u64 x = load(m, w);
      acc[w - w0] |= x;
      any |= x;
    }
    return any;
  }

 private:
  const u8* data_;
  i64 row_bytes_;
  i64 num_words_;
  u64 tail_mask_ = 0;
};

// A mask covering some needed pixels of an image word: its rank, those pixels and (depth gate) the ones near its edge.
struct Covering {
  i32 rank;
  u64 cover, edge;
};

inline bool same_words(const u64* a, const u64* b, i64 nw) {
  if (nw == 1) return *a == *b;
  for (i64 q = 0; q < nw; ++q)
    if (a[q] != b[q]) return false;
  return true;
}

// The distinct rows of a frame's slots, numbered in order of appearance: a row is a slot's covering ranks (nw
// words), near-edge ranks (depth gate: nw more words) and, for a slot no mask covers, the layout roles of its
// candidates. A frame has few (tens to hundreds), so the later steps carry a slot's class, not its row.
class SlotClasses {
 public:
  SlotClasses(i64 sw, std::vector<u64>& rows, std::vector<u8>& roles, std::vector<i32>& table)
      : sw_(sw), rows_(rows), roles_(roles), table_(table) {
    rows_.clear();
    roles_.clear();
    table_.assign(64, -1);
  }
  i64 size() const { return static_cast<i64>(roles_.size()); }
  i32 intern(const u64* row, u8 roles) {
    if (last_ >= 0 && roles_[last_] == roles && same_words(rows_.data() + last_ * sw_, row, sw_)) return last_;
    const size_t mask = table_.size() - 1;
    for (size_t i = hash(row, roles) & mask;; i = (i + 1) & mask) {
      const i32 c = table_[i];
      if (c < 0) {
        last_ = static_cast<i32>(size());
        rows_.insert(rows_.end(), row, row + sw_);
        roles_.push_back(roles);
        table_[i] = last_;
        if (2 * size() > static_cast<i64>(table_.size())) grow();
        return last_;
      }
      if (roles_[c] == roles && same_words(rows_.data() + c * sw_, row, sw_)) return last_ = c;
    }
  }
  // The class of a slot no mask covers (a zero row).
  i32 uncovered(u8 roles) {
    if (free_[roles] < 0) {
      zero_.assign(static_cast<size_t>(sw_), 0);
      free_[roles] = intern(zero_.data(), roles);
    }
    return free_[roles];
  }
  i32 uncovered_class(u8 roles) const { return free_[roles]; }  // -1 if no slot has it

 private:
  size_t hash(const u64* row, u8 roles) const {
    u64 h = roles;
    for (i64 q = 0; q < sw_; ++q) h = (h ^ row[q]) * 0x9E3779B97F4A7C15ull;
    // Full avalanche: a multiply only carries differences upward, and the table index takes the low bits.
    h ^= h >> 32;
    h *= 0xD6E8FEB86659FD93ull;
    return static_cast<size_t>(h ^ (h >> 32));
  }
  void grow() {
    table_.assign(2 * table_.size(), -1);
    const size_t mask = table_.size() - 1;
    for (i32 c = 0; c < size(); ++c) {
      size_t i = hash(rows_.data() + c * sw_, roles_[c]) & mask;
      while (table_[i] >= 0) i = (i + 1) & mask;
      table_[i] = c;
    }
  }
  i64 sw_;
  std::vector<u64>& rows_;
  std::vector<u8>& roles_;
  std::vector<i32>& table_;
  std::vector<u64> zero_;
  i32 last_ = -1;
  i32 free_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
};

struct ClassifyInput {
  const FrameProjection* proj;
  f32 umax, vmax;
  f32 sx, sy, ox, oy;
  i32 width;
  const f32* z;
};

struct Needed {
  i32* pixel;
  i32* vertex;
  u8* flags;
  f32* z;
  i64 size;
};

__attribute__((noinline, target("prefer-vector-width=512"))) void classify(const ClassifyInput& in, Needed& out) {
  constexpr i64 kBlock = 1024;
  u8 code_block[kBlock];
  i32 pix_block[kBlock];
  u8* __restrict code = code_block;
  i32* __restrict pix = pix_block;
  const i32* __restrict vertex = in.proj->vertex.data();
  const f32* __restrict uv = in.proj->uv.data();
  const u8* __restrict tests = in.proj->flags.data();
  const i32 width = in.width;
  const f32 umax = in.umax, vmax = in.vmax;
  const f32 sx = in.sx, sy = in.sy, ox = in.ox, oy = in.oy;
  const f32* __restrict z_in = in.z;
  const i64 n = in.proj->size();
  i64 count = 0;
  for (i64 s = 0; s < n; s += kBlock) {
    const i64 len = std::min(kBlock, n - s);
    for (i64 t = 0; t < len; ++t) {
      const i64 k = s + t;
      const f32 u = std::nearbyint(uv[2 * k] * sx + ox), v = std::nearbyint(uv[2 * k + 1] * sy + oy);
      const u32 inb = (u >= 0.f) & (u <= umax) & (v >= 0.f) & (v <= vmax);
      const u32 test = tests[k];
      const u32 vis = test & kProjVisible;
      const u32 sai3d = (test >> 1) & 1u;
      code[t] = static_cast<u8>(inb * (vis * kCorr | sai3d * kSai3d));
      pix[t] = static_cast<i32>(inb ? v : 0.f) * width + static_cast<i32>(inb ? u : 0.f);
    }
    i32* __restrict pixel = out.pixel;
    i32* __restrict ids = out.vertex;
    u8* __restrict flags = out.flags;
    if (z_in) {
      f32* __restrict z = out.z;
      for (i64 t = 0; t < len; ++t) {
        if (!code[t]) continue;
        pixel[count] = pix[t];
        ids[count] = vertex[s + t];
        flags[count] = code[t];
        z[count] = z_in[s + t];
        ++count;
      }
      continue;
    }
    for (i64 t = 0; t < len; ++t) {
      if (!code[t]) continue;
      pixel[count] = pix[t];
      ids[count] = vertex[s + t];
      flags[count] = code[t];
      ++count;
    }
  }
  out.size = count;
}

void count_leaves(const i32* __restrict leaf, i32* __restrict hist, i64 n) {
  for (i64 i = 0; i < n;) {
    const i32 k = leaf[i];
    i64 j = i + 1;
    while (j < n && leaf[j] == k) ++j;
    hist[k] += static_cast<i32>(j - i);
    i = j;
  }
}

// Step 4: the needed vertices' codes (their slot's class and output flags) and, for the layout pseudo-masks, their
// slots; with the depth gate, also the visible vertices lying on interior pixels of at least one mask (in vertex
// order: a depth range is a pair of order statistics, independent of the samples' order). Returns the sample count.
i64 code_vertices(const Needed& need, const i32* __restrict base, const u64* __restrict pixel_bits,
                  const i32* __restrict slot_class, const u8* __restrict class_inner, u32* __restrict code,
                  i32* __restrict slot_out, i32* __restrict sample_class, f32* __restrict sample_z) {
  const i32* __restrict pixel = need.pixel;
  const u8* __restrict flags = need.flags;
  const f32* __restrict depth = need.z;
  const i64 n = need.size;
  i64 num_samples = 0;
  for (i64 i = 0; i < n; ++i) {
    const i64 slot = slot_of(base, pixel_bits, pixel[i] >> 6, pixel_bit(pixel[i]));
    const i32 c = slot_class[slot];
    code[i] = static_cast<u32>(c) << 2 | flags[i];
    if (slot_out) slot_out[i] = static_cast<i32>(slot);
    if (sample_class && (flags[i] & kCorr) && class_inner[c]) {
      sample_class[num_samples] = c;
      sample_z[num_samples] = depth[i];
      ++num_samples;
    }
  }
  return num_samples;
}

// Step 6: bucket the needed vertices by leaf (stable counting sort) with their codes (and depths).
void place_leaves(const i32* __restrict leaf, const u32* __restrict code, const f32* __restrict depth, i64 n,
                  i32* __restrict next, u32* __restrict entry, f32* __restrict entry_z) {
  for (i64 i = 0; i < n;) {
    const i32 k = leaf[i];
    i64 pos = next[k];
    do {
      entry[pos] = code[i];
      if (entry_z) entry_z[pos] = depth[i];
      ++pos;
      ++i;
    } while (i < n && leaf[i] == k);
    next[k] = static_cast<i32>(pos);
  }
}

// Step 4b: [q05 - margin, q95 + margin] of the visible vertices on each mask rank's interior pixels.
// The samples are grouped by class first (a class's interior ranks then get its depths as one run): a range is a
// pair of order statistics, independent of the order of a rank's samples.
bool depth_ranges(const i32* sample_class, const f32* sample_z, i64 count, const u64* class_rows, i64 num_classes,
                  i64 nw, i32 M, f32 margin, FrameWorkspace::Buffers& ws, std::vector<f32>& lo,
                  std::vector<f32>& hi) {
  const i64 sw = 2 * nw;
  std::vector<i64>& start = ws.class_start;
  start.assign(static_cast<size_t>(num_classes) + 1, 0);
  for (i64 i = 0; i < count; ++i) ++start[static_cast<size_t>(sample_class[i]) + 1];
  for (i64 c = 0; c < num_classes; ++c) start[c + 1] += start[c];
  f32* grouped = ws.class_samples.get_spare(count);
  {
    std::vector<i64>& next = ws.rank_fill;
    next.assign(start.begin(), start.end() - 1);
    for (i64 i = 0; i < count; ++i) grouped[next[static_cast<size_t>(sample_class[i])]++] = sample_z[i];
  }
  std::vector<i64>& offset = ws.rank_offset;
  offset.assign(static_cast<size_t>(M) + 1, 0);
  for (i64 c = 0; c < num_classes; ++c) {
    const i64 k = start[c + 1] - start[c];
    if (!k) continue;
    const u64* sc = class_rows + c * sw;
    for (i64 q = 0; q < nw; ++q)
      for (u64 x = sc[q] & ~sc[nw + q]; x; x &= x - 1) offset[static_cast<size_t>(q * 64 + ctz64(x)) + 1] += k;
  }
  for (i32 r = 0; r < M; ++r) offset[r + 1] += offset[r];
  f32* buf = ws.rank_samples.get_spare(offset[M]);
  std::vector<i64>& fill = ws.rank_fill;
  fill.assign(offset.begin(), offset.end() - 1);
  for (i64 c = 0; c < num_classes; ++c) {
    const i64 k = start[c + 1] - start[c];
    if (!k) continue;
    const u64* sc = class_rows + c * sw;
    for (i64 q = 0; q < nw; ++q)
      for (u64 x = sc[q] & ~sc[nw + q]; x; x &= x - 1) {
        i64& at = fill[static_cast<size_t>(q * 64 + ctz64(x))];
        std::copy(grouped + start[c], grouped + start[c + 1], buf + at);
        at += k;
      }
  }
  constexpr f32 kInf = std::numeric_limits<f32>::infinity();
  bool ranged = false;
  for (i32 r = 0; r < M; ++r) {
    const i64 k = offset[r + 1] - offset[r];
    if (k < kGateSamples) continue;
    if (!ranged) {
      lo.assign(static_cast<size_t>(M), -kInf);
      hi.assign(static_cast<size_t>(M), kInf);
      ranged = true;
    }
    f32* b = buf + offset[r];
    const i64 k05 = (k - 1) * 5 / 100;
    const i64 k95 = ((k - 1) * 95 + 99) / 100;
    std::nth_element(b, b + k05, b + k);
    const f32 q05 = b[k05];
    std::nth_element(b + k05 + 1, b + k95, b + k);
    const f32 q95 = b[k95];
    lo[r] = q05 - margin;
    hi[r] = q95 + margin;
  }
  return ranged;
}

struct LeafInput {
  const i32* lstart;
  const u32* entry;
  const u64* class_rows;   // [classes x sw]
  const u8* class_roles;   // [classes]
  const i32* class_owner;  // [classes] owner (SAI3D) of the class's pixels, -1 if none
  const i32* class_rank;   // [classes] first covering rank, -1 if none
  i64 nw, sw;
  const i32* order;
  const i32* pseudo_index;
  i32 num_leaves, num_masks;
  const f32* gate_lo = nullptr;
  const f32* gate_hi = nullptr;
  const f32* entry_z = nullptr;
};

struct CorrTriples {
  std::vector<i32> mask, leaf, count;
};

i32 gated_owner(const u64* cover, i64 nw, i64 r0, f32 z, const f32* lo, const f32* hi, const i32* order) {
  for (i64 q = r0 >> 6; q < nw; ++q) {
    u64 x = cover[q];
    if (q == r0 >> 6) x &= ~((u64{2} << (r0 & 63)) - 1);
    for (; x; x &= x - 1) {
      const i64 r = q * 64 + ctz64(x);
      if (z >= lo[r] && z <= hi[r]) return order[r];
    }
  }
  return -1;
}

template <bool kGate>
i64 leaf_pass(const LeafInput& in, Sai3dViewCounts& sai3d, CorrTriples& corr, std::vector<f64>& leaf_size) {
  const i32* __restrict lstart = in.lstart;
  const u32* __restrict entry = in.entry;
  const u64* __restrict class_rows = in.class_rows;
  const u8* __restrict class_roles = in.class_roles;
  const i32* __restrict class_owner = in.class_owner;
  const i32* __restrict class_rank = in.class_rank;
  const i32* __restrict order = in.order;
  const f32* __restrict gate_lo = in.gate_lo;
  const f32* __restrict gate_hi = in.gate_hi;
  const f32* __restrict entry_z = in.entry_z;
  const i64 nw = in.nw, sw = in.sw;
  const i32 L = in.num_leaves;
  std::vector<i32> sai3d_v(static_cast<size_t>(in.num_masks), 0), corr_v(static_cast<size_t>(in.num_masks), 0);
  i32* __restrict sai3d_count = sai3d_v.data();
  i32* __restrict corr_count = corr_v.data();
  const i32 pseudo_index[3] = {in.pseudo_index[0], in.pseudo_index[1], in.pseudo_index[2]};
  std::vector<i32> sai3d_ids, corr_masks;
  sai3d.indptr.assign(static_cast<size_t>(L) + 1, 0);
  leaf_size.assign(static_cast<size_t>(L), 0.0);
  i64 sai3d_ok = 0;
  auto add_corr = [&](i32 c, i32 count) {  // the masks covering the pixels of class c
    auto add = [&](i32 m) {
      if (corr_count[m] == 0) corr_masks.push_back(m);
      corr_count[m] += count;
    };
    const u64* cv = class_rows + static_cast<i64>(c) * sw;
    for (i64 q = 0; q < nw; ++q)
      for (u64 x = cv[q]; x; x &= x - 1) add(order[q * 64 + ctz64(x)]);
    for (u32 x = class_roles[c]; x; x &= x - 1) add(pseudo_index[__builtin_ctz(x)]);
  };
  for (i32 l = 0; l < L; ++l) {
    const i32 e_begin = lstart[l], e_end = lstart[l + 1];
    if (e_begin == e_end) {
      sai3d.indptr[l + 1] = static_cast<i64>(sai3d.cols.size());
      continue;
    }
    i32 corr_vertices = 0;
    i32 run_class = -1, run_len = 0;  // vertices of one class are covered by the same masks
    i32 cur_id = -1, cur_count = 0;
    for (i32 e = e_begin; e < e_end; ++e) {
      const u32 en = entry[e], f = en & 3u;
      const i32 c = static_cast<i32>(en >> 2);
      const i32 id = class_owner[c];
      if (f & kCorr) {
        ++corr_vertices;
        if (c == run_class) {
          ++run_len;
        } else {
          if (run_len) add_corr(run_class, run_len);
          run_class = c;
          run_len = 1;
        }
      }
      if (id < 0) continue;
      if (f & kSai3d) {
        if constexpr (kGate) {
          const i32 r0 = class_rank[c];
          if (r0 >= 0) {
            const f32 z = entry_z[e];
            if (!(z >= gate_lo[r0] && z <= gate_hi[r0])) {
              const i32 g =
                  gated_owner(class_rows + static_cast<i64>(c) * sw, nw, r0, z, gate_lo, gate_hi, order);
              if (g < 0) continue;
              if (g == cur_id) {
                ++cur_count;
              } else {
                if (sai3d_count[g] == 0) sai3d_ids.push_back(g);
                ++sai3d_count[g];
              }
              ++sai3d_ok;
              continue;
            }
          }
        }
        if (id != cur_id) {
          if (cur_id >= 0) sai3d_count[cur_id] += cur_count;
          if (sai3d_count[id] == 0) sai3d_ids.push_back(id);
          cur_id = id;
          cur_count = 0;
        }
        ++cur_count;
        ++sai3d_ok;
      }
    }
    if (run_len) add_corr(run_class, run_len);
    if (cur_id >= 0) sai3d_count[cur_id] += cur_count;
    leaf_size[l] = static_cast<f64>(corr_vertices);
    if (sai3d_ids.size() > 1) std::sort(sai3d_ids.begin(), sai3d_ids.end());
    for (const i32 id : sai3d_ids) {
      sai3d.cols.push_back(id);
      sai3d.counts.push_back(static_cast<f64>(sai3d_count[id]));
      sai3d_count[id] = 0;
    }
    sai3d_ids.clear();
    sai3d.indptr[l + 1] = static_cast<i64>(sai3d.cols.size());
    for (const i32 m : corr_masks) {
      corr.mask.push_back(m);
      corr.leaf.push_back(l);
      corr.count.push_back(corr_count[m]);
      corr_count[m] = 0;
    }
    corr_masks.clear();
  }
  return sai3d_ok;
}

void assemble_corr(const CorrTriples& triples, i32 Mp, ViewCorr& corr) {
  corr.num_masks = Mp;
  corr.inter_indptr.assign(static_cast<size_t>(Mp) + 1, 0);
  for (const i32 m : triples.mask) ++corr.inter_indptr[m + 1];
  for (i32 m = 0; m < Mp; ++m) corr.inter_indptr[m + 1] += corr.inter_indptr[m];
  corr.inter_leaf.resize(triples.mask.size());
  corr.inter_count.resize(triples.mask.size());
  corr.mask_size.assign(static_cast<size_t>(Mp), 0.0);
  std::vector<i64> fill(corr.inter_indptr.begin(), corr.inter_indptr.end() - 1);
  for (size_t e = 0; e < triples.mask.size(); ++e) {
    const i32 m = triples.mask[e];
    const i64 pos = fill[m]++;
    corr.inter_leaf[pos] = triples.leaf[e];
    corr.inter_count[pos] = static_cast<f64>(triples.count[e]);
    corr.mask_size[m] += static_cast<f64>(triples.count[e]);
  }
}

}  // namespace

void frame_pre(const FrameParams& params, const FramePrediction& pred, const FrameProjection& proj,
               FrameWorkspace& workspace, FramePre& out) {
  const i64 P = proj.size();
  const i32 M = pred.num_masks;
  FrameWorkspace::Buffers& ws = workspace.buffers();
  out.height = pred.height;
  out.width = pred.width;
  out.num_masks = M;
  out.num_visible = proj.num_visible;

  // ------------------------------------------------------------------------------- 1. classify
  ClassifyInput in{};
  in.proj = &proj;
  in.umax = static_cast<f32>(pred.width - 1);
  in.vmax = static_cast<f32>(pred.height - 1);
  in.sx = params.mask_sx;
  in.sy = params.mask_sy;
  in.ox = params.mask_ox;
  in.oy = params.mask_oy;
  in.width = pred.width;
  const bool gate = params.depth_gate_m > 0 && M > 0;
  in.z = gate ? proj.z.data() : nullptr;
  // Cleared first: growing them then copies nothing.
  out.vertex.clear();
  out.vertex.resize(static_cast<size_t>(P));
  out.z.clear();
  if (gate) out.z.resize(static_cast<size_t>(P));
  Needed need{ws.pixel.get(P), out.vertex.data(), ws.flags.get(P), gate ? out.z.data() : nullptr, 0};
  classify(in, need);
  const i64 n = need.size;
  out.vertex.resize(static_cast<size_t>(n));
  if (gate) out.z.resize(static_cast<size_t>(n));

  // --------------------------------------------------------------------------- 2. needed pixels
  const PackedMasks masks(pred);
  const i64 num_words = masks.num_words();
  std::vector<u64>& pixel_bits = ws.pixel_bits;
  pixel_bits.assign(static_cast<size_t>(num_words), 0);
  for (i64 i = 0; i < n; ++i) pixel_bits[need.pixel[i] >> 6] |= u64{1} << pixel_bit(need.pixel[i]);
  std::vector<i32>& base = ws.base;
  base.assign(static_cast<size_t>(num_words) + 1, 0);
  for (i64 w = 0; w < num_words; ++w) base[w + 1] = base[w] + popcount64(pixel_bits[w]);
  const i64 num_slots = base[num_words];
  out.num_slots = num_slots;

  // ------------------------------------------------------------------------------ 3. mask sweep
  std::vector<i32>& order = out.order;
  order.resize(static_cast<size_t>(M));
  std::iota(order.begin(), order.end(), 0);
  const f32* score = pred.scores.data();
  std::vector<f32> priority;
  if (params.owner_area_power > 0 && M > 1) {
    priority.resize(M);
    for (i32 m = 0; m < M; ++m) {
      i64 area = 0;
      for (i64 w = 0; w < num_words; ++w) area += popcount64(masks.load(m, w));
      priority[m] = score[m] * std::pow(static_cast<f32>(std::max<i64>(1, area)),
                                        -static_cast<f32>(params.owner_area_power));
    }
    score = priority.data();
  }
  std::sort(order.begin(), order.end(),
            [score](i32 a, i32 b) { return score[a] > score[b] || (score[a] == score[b] && a < b); });
  const i64 nw = (M + 63) / 64;
  const i64 sw = gate ? 2 * nw : nw;
  out.nw = nw;
  out.sw = sw;
  // A run's row is built in ``block`` and replaced by its class.
  std::vector<i32>& slot_class = ws.slot_class;
  slot_class.resize(static_cast<size_t>(num_slots));
  SlotClasses classes(sw, out.class_rows, out.class_roles, ws.class_table);
  ws.row_block.resize(static_cast<size_t>(sw));
  u64* const block = ws.row_block.data();
  i64 covered_pixels = 0;
  std::vector<i32> active;
  active.reserve(static_cast<size_t>(M));
  std::vector<Covering> covering(static_cast<size_t>(M));
  const i64 words_per_row = gate && pred.width % 64 == 0 ? pred.width / 64 : 0;
  u64 uni[kWordsPerBlock];
  for (i64 w0 = 0; w0 < num_words; w0 += kWordsPerBlock) {
    const i64 w1 = std::min(num_words, w0 + kWordsPerBlock);
    std::fill(uni, uni + (w1 - w0), u64{0});
    active.clear();
    for (i32 r = 0; r < M; ++r)
      if (masks.or_words(order[r], w0, w1, uni)) active.push_back(r);
    for (i64 w = w0; w < w1; ++w) covered_pixels += popcount64(uni[w - w0]);
    if (base[w1] == base[w0]) continue;
    i64 column = words_per_row ? w0 % words_per_row : 0;
    for (i64 w = w0; w < w1; ++w, column = column + 1 == words_per_row ? 0 : column + 1) {
      const u64 bits = pixel_bits[w];
      if (!bits) continue;
      const u64 covered = bits & uni[w - w0];
      // The word's slots (its needed pixels in bit order) fall into runs of equal rows (neighbouring pixels mostly
      // share theirs). On the slots' bits (compress: bit i = slot i), a row changes between slots i and i + 1 where
      // the coverage or a mask's (near-edge) bits do; a run's row is built and interned once.
      const int nb = popcount64(bits);
      const u64 inside = nb == 64 ? ~u64{0} >> 1 : (u64{1} << (nb - 1)) - 1;  // the pairs (i, i + 1) of slots
      const u64 cov_slots = compress(covered, bits);
      u64 change = cov_slots ^ (cov_slots >> 1);
      i64 num_covering = 0;  // masks covering some of the word's slots: rank, coverage, near-edge bits
      if (covered) {
        u64 col[2] = {0, 0};
        if (gate && !words_per_row) PackedMasks::column_masks(w, pred.width, col);
        for (const i32 r : active) {
          const i32 m = order[r];
          const u64 cover = masks.load(m, w) & covered;
          if (!cover) continue;
          const u64 c = compress(cover, bits);
          change |= c ^ (c >> 1);
          u64 edge = 0;
          if (gate) {
            edge = masks.near_edge(m, w, cover, pred.width, column, col);
            const u64 e = compress(edge, bits);
            change |= e ^ (e >> 1);
          }
          covering[num_covering] = {r, cover, edge};
          ++num_covering;
        }
      }
      change &= inside;
      i32* cls = slot_class.data() + base[w];
      for (i64 s = 0;;) {
        const i64 e = change ? ctz64(change) + 1 : nb;  // the run of slots [s, e)
        const int bit = ctz64(deposit(u64{1} << s, bits));
        i32 c;
        if ((covered >> bit) & 1) {
          std::fill_n(block, sw, u64{0});
          for (i64 k = 0; k < num_covering; ++k) {
            const Covering& cv = covering[k];
            const u64 rank_bit = u64{1} << (cv.rank & 63);
            if ((cv.cover >> bit) & 1) block[cv.rank >> 6] |= rank_bit;
            if ((cv.edge >> bit) & 1) block[nw + (cv.rank >> 6)] |= rank_bit;
          }
          c = classes.intern(block, 0);
        } else {  // no mask: frame_post gives the pixel its layout roles
          c = classes.uncovered(0);
        }
        std::fill(cls + s, cls + e, c);
        if (!change) break;
        change &= change - 1;
        s = e;
      }
    }
  }
  out.covered_pixels = covered_pixels;
  out.uncovered_class = classes.uncovered_class(0);
  // Per class: the first covering rank and the owner (the mask of that rank), and whether it lies inside a mask (a
  // covering rank not near its edge: depth gate samples).
  const i64 num_classes = classes.size();
  OV3D_CHECK(num_classes < (i64{1} << 30), "frame_pre: too many distinct mask overlaps in one frame");
  const u64* class_rows = out.class_rows.data();
  out.class_rank.assign(static_cast<size_t>(num_classes), -1);
  out.class_owner.assign(static_cast<size_t>(num_classes), -1);
  std::vector<u8>& class_inner = ws.class_inner;
  class_inner.assign(static_cast<size_t>(num_classes), 0);
  for (i64 c = 0; c < num_classes; ++c) {
    const u64* row = class_rows + c * sw;
    for (i64 q = 0; q < nw; ++q) {
      if (row[q]) {
        out.class_rank[c] = static_cast<i32>(q * 64 + ctz64(row[q]));
        out.class_owner[c] = order[out.class_rank[c]];
        break;
      }
    }
    if (gate)
      for (i64 q = 0; q < nw; ++q) class_inner[c] |= (row[q] & ~row[nw + q]) != 0;
  }

  // ----------------------------------------------------------------------------------- 4. codes
  out.code.clear();
  out.code.resize(static_cast<size_t>(n));
  out.slot.clear();
  if (params.layout) out.slot.resize(static_cast<size_t>(n));
  i32* sample_class = gate ? ws.sample_class.get_spare(n) : nullptr;
  f32* sample_z = gate ? ws.sample_z.get_spare(n) : nullptr;
  const i64 num_samples =
      code_vertices(need, base.data(), pixel_bits.data(), slot_class.data(), class_inner.data(), out.code.data(),
                    params.layout ? out.slot.data() : nullptr, sample_class, sample_z);

  // ---------------------------------------------------------------------------- 4b. depth gate
  out.gate_lo.clear();
  out.gate_hi.clear();
  out.gated = gate && depth_ranges(sample_class, sample_z, num_samples, class_rows, num_classes, nw, M,
                                   static_cast<f32>(params.depth_gate_m), ws, out.gate_lo, out.gate_hi);
  out.class_scores = pred.class_scores;
}

FrameEvidence frame_post(const Partition& partition, const FrameParams& params, FramePre& pre,
                         FrameWorkspace& workspace) {
  const i32 L = partition.num_leaves;
  const i32 M = pre.num_masks, C = params.num_classes;
  const i64 n = static_cast<i64>(pre.vertex.size());
  FrameWorkspace::Buffers& ws = workspace.buffers();
  const i8* role = L > 0 ? params.leaf_role : nullptr;
  OV3D_CHECK(!role || static_cast<i64>(pre.slot.size()) == n,
             "frame_post: layout pseudo-masks need frame_pre's slots (FrameParams::layout)");

  // ---------------------------------------------------------------------------------- 5. leaves
  // The leaves of the needed vertices and, for the layout pseudo-masks, the roles of the visible ones on the pixels
  // no mask covers (a pixel's roles: those of all its candidates).
  i32* __restrict leaf = ws.leaf.get(n);
  const i32* __restrict p2l = partition.point_to_leaf.data();
  const i32* __restrict vertex = pre.vertex.data();
  u32* __restrict code = pre.code.data();
  const i32* __restrict slot = pre.slot.data();
  u32 bad = 0;
  i64 pseudo_pixels = 0;
  u32 roles_present = 0;
  const u32 uncovered = static_cast<u32>(pre.uncovered_class);  // compared with code >> 2 only when >= 0
  if (role && pre.uncovered_class >= 0) {
    std::vector<u8>& slot_roles = ws.slot_roles;
    slot_roles.assign(static_cast<size_t>(pre.num_slots), 0);
    for (i64 i = 0; i < n; ++i) {
      const i32 l = p2l[vertex[i]];
      const bool ok = l >= 0 && l < L;
      bad |= !ok;
      leaf[i] = l;
      const u32 cd = code[i];
      if (!ok || (cd >> 2) != uncovered || !(cd & kCorr)) continue;
      const i32 r = role[l];
      if (r < 0) continue;
      u8& roles = slot_roles[slot[i]];
      pseudo_pixels += roles == 0;
      roles = static_cast<u8>(roles | (1u << r));
      roles_present |= 1u << r;
    }
  } else {
    for (i64 i = 0; i < n; ++i) {
      const i32 l = p2l[vertex[i]];
      bad |= !(l >= 0 && l < L);
      leaf[i] = l;
    }
  }
  OV3D_CHECK(bad == 0, "point_to_leaf must lie in [0, num_leaves)");
  i32 pseudo_index[3] = {-1, -1, -1};
  i32 Mp = M;
  for (int k = 0; k < 3; ++k)
    if ((roles_present >> k) & 1) pseudo_index[k] = Mp++;
  if (pseudo_pixels > 0) {
    // A class per distinct role set of the uncovered pixels (zero rows): the owner is the pseudo-mask of its last
    // role, and the correspondences go to the pseudo-masks of all its roles.
    i32 role_class[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    const u8* slot_roles = ws.slot_roles.data();
    for (i64 i = 0; i < n; ++i) {
      const u32 cd = code[i];
      if ((cd >> 2) != uncovered) continue;
      const u8 roles = slot_roles[slot[i]];
      if (!roles) continue;
      i32& c = role_class[roles];
      if (c < 0) {
        c = static_cast<i32>(pre.class_roles.size());
        pre.class_rows.resize(pre.class_rows.size() + static_cast<size_t>(pre.sw), 0);
        pre.class_roles.push_back(roles);
        pre.class_rank.push_back(-1);
        pre.class_owner.push_back(pseudo_index[31 - __builtin_clz(roles)]);
      }
      code[i] = static_cast<u32>(c) << 2 | (cd & 3u);
    }
    OV3D_CHECK(pre.class_roles.size() < (size_t{1} << 30),
               "frame_post: too many distinct mask overlaps in one frame");
  }

  // ----------------------------------------------------------------------------- 6. leaf buckets
  std::vector<i32> lstart(static_cast<size_t>(L) + 1, 0);
  count_leaves(leaf, lstart.data() + 1, n);
  for (i32 l = 0; l < L; ++l) lstart[l + 1] += lstart[l];
  std::vector<i32> next(lstart.begin(), lstart.end() - 1);
  u32* entry = ws.entry.get(n);
  f32* entry_z = pre.gated ? ws.entry_z.get_spare(n) : nullptr;
  place_leaves(leaf, code, pre.z.data(), n, next.data(), entry, entry_z);

  // --------------------------------------------------------------------------- 7. leaf pass
  FrameEvidence ev;
  LeafInput leaf_in{lstart.data(), entry, pre.class_rows.data(), pre.class_roles.data(), pre.class_owner.data(),
                    pre.class_rank.data(), pre.nw, pre.sw, pre.order.data(), pseudo_index, L, Mp};
  CorrTriples triples;
  ViewCorr& corr = ev.corr;
  Sai3dViewCounts& sai3d = ev.sai3d;
  if (pre.gated) {
    leaf_in.gate_lo = pre.gate_lo.data();
    leaf_in.gate_hi = pre.gate_hi.data();
    leaf_in.entry_z = entry_z;
  }
  const i64 sai3d_ok = pre.gated ? leaf_pass<true>(leaf_in, sai3d, triples, corr.leaf_size)
                                 : leaf_pass<false>(leaf_in, sai3d, triples, corr.leaf_size);

  // ------------------------------------------------------------------------------- 8. assemble
  ev.stats.visible_vertices = pre.num_visible;
  ev.stats.num_masks = Mp;
  ev.stats.mask_pixel_coverage =
      fraction(pre.covered_pixels + pseudo_pixels, static_cast<i64>(pre.height) * pre.width);

  if (sai3d_ok == 0) {
    sai3d.indptr.clear();
  } else {
    std::vector<i32> rank(static_cast<size_t>(Mp), -1);
    for (const i32 id : sai3d.cols) rank[id] = 0;
    for (i32& r : rank)
      if (r == 0) r = sai3d.num_cols++;
    for (i32& c : sai3d.cols) c = rank[c];
  }

  assemble_corr(triples, Mp, corr);
  corr.posterior = Mat<f32>(Mp, C, 0.f);
  std::copy(pre.class_scores.data.begin(), pre.class_scores.data.end(), corr.posterior.data.begin());
  for (int k = 0; k < 3; ++k)
    if (pseudo_index[k] >= 0) corr.posterior(pseudo_index[k], params.layout_class[k]) = params.layout_confidence;
  return ev;
}

}  // namespace ov3d
