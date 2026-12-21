// Decompression of a whole zlib stream in memory (the depth PNGs, see depth_png.cpp).
#pragma once

#include <cstddef>

#include "ov3d/common.hpp"

namespace ov3d {
namespace geometry_detail {

// The zlib stream in[0, in_size) (32K window, no preset dictionary) decompressed to exactly out[0, out_size). True only
// for a stream that zlib's inflate takes too, ending with it, and to the same bytes: valid codes, distances within the
// output so far, the right size and checksum, nothing after it. False: anything else, and some rare valid streams;
// zlib then decides (``out`` is undefined).
bool inflate_exact(const u8* in, size_t in_size, u8* out, size_t out_size);

}  // namespace geometry_detail
}  // namespace ov3d
