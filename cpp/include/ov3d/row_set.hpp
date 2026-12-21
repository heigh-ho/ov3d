#pragma once

#include <algorithm>
#include <vector>

#include "ov3d/common.hpp"

namespace ov3d {

// The column set of one pattern row (columns in [0, n)): a bitmap marks the columns as they are added, and the
// row is read back in ascending order from the bitmap words of its span, or by sorting the added columns when
// they are sparse in that span. Either way the result is the sorted set of added columns.
class RowSet {
 public:
  explicit RowSet(i64 n) : bits_(static_cast<size_t>((n + 63) / 64), 0) {}
  // Column c is never added (until the next flush).
  void exclude(i32 c) { bits_[static_cast<size_t>(c >> 6)] |= bit(c); }
  void add(i32 c) {
    u64& w = bits_[static_cast<size_t>(c >> 6)];
    if (!(w & bit(c))) {
      w |= bit(c);
      added_.push_back(c);
    }
  }
  // Append the added columns in ascending order to ``out`` and clear the set (``excluded``: the column passed to
  // exclude, or -1).
  void flush(std::vector<i32>& out, i32 excluded) {
    if (excluded >= 0) bits_[static_cast<size_t>(excluded >> 6)] &= ~bit(excluded);
    if (added_.empty()) return;
    if (out.empty()) out.reserve(added_.size());
    i32 lo = added_[0], hi = added_[0];
    for (const i32 c : added_) {
      lo = std::min(lo, c);
      hi = std::max(hi, c);
    }
    const i64 w0 = lo >> 6, w1 = hi >> 6;
    if (w1 - w0 + 1 <= 2 * static_cast<i64>(added_.size()) + 8) {
      for (i64 w = w0; w <= w1; ++w) {
        u64 x = bits_[static_cast<size_t>(w)];
        bits_[static_cast<size_t>(w)] = 0;
        while (x) {
          out.push_back(static_cast<i32>(w * 64 + __builtin_ctzll(x)));
          x &= x - 1;
        }
      }
    } else {
      std::sort(added_.begin(), added_.end());
      out.insert(out.end(), added_.begin(), added_.end());
      for (const i32 c : added_) bits_[static_cast<size_t>(c >> 6)] = 0;  // their words hold only added columns
    }
    added_.clear();
  }

 private:
  static u64 bit(i32 c) { return u64{1} << (c & 63); }
  std::vector<u64> bits_;
  std::vector<i32> added_;
};

}  // namespace ov3d
