// Decompression of a whole zlib stream in memory (RFC 1950 and 1951; see inflate.hpp).
//
// zlib's inflate takes its input and gives its output in pieces. Here both are whole: at least 56 bits of the input are
// at hand for every symbol (up to three literals are decoded from them), a table look-up gives a literal, or a length
// with the number of its extra bits, and matches are copied eight bytes at a time, past their ends. Near the end of the
// input or of the output, where that could run over, the symbols are decoded one by one with every check.
#include "inflate.hpp"

#include <algorithm>
#include <cstring>

namespace ov3d {
namespace geometry_detail {
namespace {

constexpr int kMaxBits = 15;  // of a code
// The bits that index the first table of the literals and lengths, and that of the distances. The longer codes go on in
// a second table per value of their first bits. One with b index bits is full and holds b + 1 codes or more: n codes
// need at most n / (b + 1) * 2^b entries, b = 4 (6) at most.
constexpr int kLiteralBits = 11, kDistanceBits = 9;
constexpr int kLiteralSize = (1 << kLiteralBits) + 288 * 16 / 5 + 16;
constexpr int kDistanceSize = (1 << kDistanceBits) + 32 * 64 / 7 + 64;

// A table entry. Bits 0-7: the bits of the code (in a second table: those after the first table's) plus the extra bits;
// bits 8-11: the extra bits; bits 12-15: the kind (none: a length or a distance); bits 16-31: the literal, or the base
// of the length or the distance. With kMore: bits 8-11 are the bits that index the second table, bits 16-31 its place.
constexpr u32 kLiteral = 1u << 12, kMore = 1u << 13, kEnd = 1u << 14, kBad = 1u << 15;

// The entries of the symbols, less the bits of their codes.
struct Symbols {
  u32 literal[288], distance[32];
  constexpr Symbols() : literal{}, distance{} {
    for (u32 s = 0; s < 256; ++s) literal[s] = kLiteral | s << 16;
    literal[256] = kEnd;
    u32 base = 3;
    for (u32 s = 257; s < 285; ++s) {
      const u32 extra = s < 265 ? 0 : (s - 261) / 4;
      literal[s] = base << 16 | extra << 8 | extra;
      base += 1u << extra;
    }
    literal[285] = 258u << 16;
    literal[286] = literal[287] = kBad;
    base = 1;
    for (u32 s = 0; s < 30; ++s) {
      const u32 extra = s < 4 ? 0 : (s - 2) / 2;
      distance[s] = base << 16 | extra << 8 | extra;
      base += 1u << extra;
    }
    distance[30] = distance[31] = kBad;
  }
};
constexpr Symbols kSymbols;

// The table (of ``size`` entries) of the canonical code with length[s] bits for symbol s (0: none) in [0, n). False
// unless the code is complete, or ``sparse`` is set and it is empty or one code of one bit (the rest is kBad then).
bool make_table(const u8* length, int n, const u32* symbols, int first_bits, bool sparse, u32* table, int size) {
  int count[kMaxBits + 1] = {}, at[kMaxBits + 2] = {};
  for (int s = 0; s < n; ++s) ++count[length[s]];
  const int used = n - count[0];
  count[0] = 0;
  int left = 1;
  for (int bits = 1; bits <= kMaxBits; ++bits) {
    left = 2 * left - count[bits];
    if (left < 0) return false;  // too many codes
    at[bits + 1] = at[bits] + count[bits];
  }
  if (left > 0) {
    if (!sparse || used > 1 || used != count[1]) return false;
    std::fill(table, table + (1 << first_bits), kBad);
  }
  int sorted[288];  // the symbols in the order of their codes
  for (int s = 0; s < n; ++s)
    if (length[s] != 0) sorted[at[length[s]]++] = s;
  const u32 first_mask = (1u << first_bits) - 1;
  u32 code = 0, prefix = ~u32{0};  // the code, its first bit lowest as in the input; the second table's first bits
  int place = 0, index_bits = 0, end = 1 << first_bits;
  for (int i = 0; i < used; ++i) {
    const int s = sorted[i], bits = length[s];
    if (bits <= first_bits) {
      for (u32 e = code; e <= first_mask; e += 1u << bits) table[e] = symbols[s] + static_cast<u32>(bits);
    } else {
      if ((code & first_mask) != prefix) {
        // The codes with these first bits are the next ones: as many index bits as fill the table.
        prefix = code & first_mask;
        index_bits = bits - first_bits;
        for (int room = (1 << index_bits) - count[bits]; room > 0 && first_bits + index_bits < kMaxBits;) {
          ++index_bits;
          room = 2 * room - count[first_bits + index_bits];
        }
        place = end;
        end += 1 << index_bits;
        if (end > size) return false;  // cannot be (see kLiteralSize)
        table[prefix] = kMore | static_cast<u32>(place) << 16 | static_cast<u32>(index_bits) << 8;
      }
      const int rest = bits - first_bits;
      for (u32 e = code >> first_bits; e < (1u << index_bits); e += 1u << rest)
        table[static_cast<u32>(place) + e] = symbols[s] + static_cast<u32>(rest);
    }
    --count[bits];
    // The next code: one more, counted from the last bit.
    u32 bit = 1u << (bits - 1);
    while (code & bit) bit >>= 1;
    code = bit ? (code & (bit - 1)) + bit : 0;
  }
  return true;
}

u32 adler32_of(const u8* p, size_t n) {
  constexpr u32 kMod = 65521;
  constexpr size_t kLanes = 64, kRows = 256;  // (the sums of a lane stay below 2^32)
  u64 a = 1, b = 0;
  while (n >= kLanes) {
    const size_t rows = std::min(n / kLanes, kRows);
    u32 sum[kLanes] = {}, sums[kLanes] = {};  // per lane: of its bytes, and of that sum after every row
    for (size_t r = 0; r < rows; ++r, p += kLanes)
      for (size_t l = 0; l < kLanes; ++l) {
        sum[l] += p[l];
        sums[l] += sum[l];
      }
    u64 total = 0, weighted = 0, late = 0;
    for (size_t l = 0; l < kLanes; ++l) {
      total += sum[l];
      weighted += sums[l];
      late += l * sum[l];
    }
    b = (b + rows * kLanes * a + kLanes * weighted - late) % kMod;
    a = (a + total) % kMod;
    n -= rows * kLanes;
  }
  for (; n > 0; --n) {
    a += *p++;
    b += a;
  }
  return static_cast<u32>(b % kMod) << 16 | static_cast<u32>(a % kMod);
}

inline u64 load64(const u8* p) {
  u64 v;
  std::memcpy(&v, p, 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  v = __builtin_bswap64(v);
#endif
  return v;
}

// The input: its next ``count`` (< 64) bits are the lowest ones of ``bits``; above them may be some of the following
// ones, which fill() puts there again.
struct Bits {
  const u8 *next, *end;
  u64 bits = 0;
  u32 count = 0;

  void fill() {  // to 56 or more; eight bytes must be left
    bits |= load64(next) << count;
    next += (63 - count) >> 3;
    count |= 56;
  }
  void fill_checked() {  // to 56 or more, or to the end of the input
    if (end - next >= 8) {
      fill();
      return;
    }
    if (count < 56) bits &= (u64{1} << count) - 1;
    for (; count < 56 && next < end; count += 8) bits |= static_cast<u64>(*next++) << count;
  }
  u32 peek(u32 n) const { return static_cast<u32>(bits) & ((1u << n) - 1); }  // n < 32
  void skip(u32 n) {
    bits >>= n;
    count -= n;
  }
  // On to whole bytes: ``next`` is then the first byte none of whose bits has been read.
  void align() {
    next -= count >> 3;
    bits = 0;
    count = 0;
  }
};

// The length or distance of entry e, whose code (or the rest of it) is next in b.
inline u32 value(Bits& b, u32 e) {
  const u32 all = e & 0xff, extra = e >> 8 & 15;
  const u32 v = (e >> 16) + (static_cast<u32>(b.bits >> (all - extra)) & ((1u << extra) - 1));
  b.skip(all);
  return v;
}

struct Inflater {
  Bits in;
  u8* const begin;
  u8* out;
  u8* const end;
  u32 literals[kLiteralSize], distances[kDistanceSize];

  Inflater(const u8* from, size_t in_size, u8* to, size_t out_size)
      : in{from, from + in_size}, begin(to), out(to), end(to + out_size) {}

  bool stored() {
    in.align();
    if (in.end - in.next < 4) return false;
    const u32 n = in.next[0] | static_cast<u32>(in.next[1]) << 8;
    const u32 check = in.next[2] | static_cast<u32>(in.next[3]) << 8;
    in.next += 4;
    if (n != (check ^ 0xffff) || in.end - in.next < static_cast<i64>(n) || end - out < static_cast<i64>(n))
      return false;
    if (n > 0) std::memcpy(out, in.next, n);
    in.next += n;
    out += n;
    return true;
  }

  bool fixed_tables() {
    u8 length[288 + 32];
    for (int s = 0; s < 288; ++s) length[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
    std::fill(length + 288, length + 320, u8{5});
    return make_table(length, 288, kSymbols.literal, kLiteralBits, false, literals, kLiteralSize) &&
           make_table(length + 288, 32, kSymbols.distance, kDistanceBits, false, distances, kDistanceSize);
  }

  bool read_tables() {
    static constexpr u8 kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    in.fill_checked();
    if (in.count < 14) return false;
    const int num_literals = static_cast<int>(in.peek(5)) + 257;
    in.skip(5);
    const int num_distances = static_cast<int>(in.peek(5)) + 1;
    in.skip(5);
    const int num_lengths = static_cast<int>(in.peek(4)) + 4;
    in.skip(4);
    if (num_literals > 286 || num_distances > 30) return false;
    u8 length[286 + 30] = {};
    for (int i = 0; i < num_lengths; ++i) {
      in.fill_checked();
      if (in.count < 3) return false;
      length[kOrder[i]] = static_cast<u8>(in.peek(3));
      in.skip(3);
    }
    u32 symbols[19], table[128];
    for (u32 s = 0; s < 19; ++s) symbols[s] = s << 16;
    if (!make_table(length, 19, symbols, 7, false, table, 128)) return false;
    std::fill(length, length + 19, u8{0});
    const int n = num_literals + num_distances;
    for (int i = 0; i < n;) {
      in.fill_checked();
      const u32 e = table[in.peek(7)], bits = e & 0xff, s = e >> 16;
      if (bits + 7 > in.count) return false;  // (the checksum alone is longer than that)
      in.skip(bits);
      if (s < 16) {
        length[i++] = static_cast<u8>(s);
        continue;
      }
      const u32 extra = s == 16 ? 2 : s == 17 ? 3 : 7;
      const int times = static_cast<int>(in.peek(extra)) + (s == 18 ? 11 : 3);
      in.skip(extra);
      if ((s == 16 && i == 0) || times > n - i) return false;
      std::fill(length + i, length + i + times, s == 16 ? length[i - 1] : u8{0});
      i += times;
    }
    return length[256] != 0 &&
           make_table(length, num_literals, kSymbols.literal, kLiteralBits, false, literals, kLiteralSize) &&
           make_table(length + num_literals, num_distances, kSymbols.distance, kDistanceBits, true, distances,
                      kDistanceSize);
  }

  // The symbols up to the end of the block.
  bool symbols() {
    constexpr u32 kFirst = (1u << kLiteralBits) - 1, kFirstDistance = (1u << kDistanceBits) - 1;
    Bits b = in;  // local copies, to stay in registers
    u8* o = out;
    // A turn reads up to 16 bytes ahead, and writes two literals and a match of up to 258 bytes plus 15 more.
    while (b.end - b.next >= 16 && end - o >= 288) {
      b.fill();
      u32 e = literals[b.bits & kFirst];
      if (e & kLiteral) {
        b.skip(e & 0xff);
        *o++ = static_cast<u8>(e >> 16);
        e = literals[b.bits & kFirst];
        if (e & kLiteral) {
          b.skip(e & 0xff);
          *o++ = static_cast<u8>(e >> 16);
          e = literals[b.bits & kFirst];
          if (e & kLiteral) {
            b.skip(e & 0xff);
            *o++ = static_cast<u8>(e >> 16);
            continue;
          }
        }
        b.fill();  // a length and a distance take up to 48 bits
      }
      if (e & kMore) {
        b.skip(kLiteralBits);
        e = literals[(e >> 16) + b.peek(e >> 8 & 15)];
        if (e & kLiteral) {
          b.skip(e & 0xff);
          *o++ = static_cast<u8>(e >> 16);
          continue;
        }
      }
      if (e & (kEnd | kBad)) {
        if (e & kBad) return false;
        b.skip(e & 0xff);
        in = b;
        out = o;
        return true;
      }
      const u32 length = value(b, e);
      u32 d = distances[b.bits & kFirstDistance];
      if (d & kMore) {
        b.skip(kDistanceBits);
        d = distances[(d >> 16) + b.peek(d >> 8 & 15)];
      }
      if (d & kBad) return false;
      const u32 distance = value(b, d);
      if (distance > static_cast<size_t>(o - begin)) return false;
      const u8* from = o - distance;
      u8* to = o;
      o += length;
      if (distance < 8) {
        // The first eight bytes one by one; the rest from a multiple of the distance, eight or more, before.
        for (int i = 0; i < 8; ++i) to[i] = from[i];
        to += 8;
        from = to - (7 + distance) / distance * distance;
      }
      while (to < o) {
        std::memcpy(to, from, 8);
        to += 8;
        from += 8;
      }
    }
    for (;;) {
      b.fill_checked();
      u32 e = literals[b.bits & kFirst];
      if (e & kMore) {
        if (b.count < static_cast<u32>(kLiteralBits)) return false;
        b.skip(kLiteralBits);
        e = literals[(e >> 16) + b.peek(e >> 8 & 15)];
      }
      if ((e & kBad) || (e & 0xff) > b.count) return false;
      if (e & kLiteral) {
        if (o == end) return false;
        b.skip(e & 0xff);
        *o++ = static_cast<u8>(e >> 16);
        continue;
      }
      if (e & kEnd) {
        b.skip(e & 0xff);
        in = b;
        out = o;
        return true;
      }
      const u32 length = value(b, e);
      u32 d = distances[b.bits & kFirstDistance];
      if (d & kMore) {
        if (b.count < static_cast<u32>(kDistanceBits)) return false;
        b.skip(kDistanceBits);
        d = distances[(d >> 16) + b.peek(d >> 8 & 15)];
      }
      if ((d & kBad) || (d & 0xff) > b.count) return false;
      const u32 distance = value(b, d);
      if (distance > static_cast<size_t>(o - begin) || length > static_cast<size_t>(end - o)) return false;
      for (u32 i = 0; i < length; ++i, ++o) *o = *(o - distance);
    }
  }

  bool run() {
    if (in.end - in.next < 6) return false;
    // Deflate with a window of 32K, no preset dictionary.
    if (in.next[0] != 0x78 || (in.next[0] * 256 + in.next[1]) % 31 != 0 || (in.next[1] & 0x20)) return false;
    in.next += 2;
    for (bool last = false; !last;) {
      in.fill_checked();
      if (in.count < 3) return false;
      last = in.peek(1) != 0;
      const u32 type = in.peek(3) >> 1;
      in.skip(3);
      const bool ok = type == 0   ? stored()
                      : type == 1 ? fixed_tables() && symbols()
                      : type == 2 ? read_tables() && symbols()
                                  : false;
      if (!ok) return false;
    }
    in.align();
    if (out != end || in.end - in.next != 4) return false;
    const u32 check = static_cast<u32>(in.next[0]) << 24 | static_cast<u32>(in.next[1]) << 16 |
                      static_cast<u32>(in.next[2]) << 8 | in.next[3];
    return check == adler32_of(begin, static_cast<size_t>(end - begin));
  }
};

}  // namespace

bool inflate_exact(const u8* in, size_t in_size, u8* out, size_t out_size) {
  Inflater inflater(in, in_size, out, out_size);
  return inflater.run();
}

}  // namespace geometry_detail
}  // namespace ov3d
