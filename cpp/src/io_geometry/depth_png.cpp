// Depth maps: a 16-bit greyscale PNG decoded into float32 raw / depth_shift.
//
// Fast path: the file is read at once; when it is a plain 16-bit greyscale PNG (IHDR, IDAT chunks, IEND; every CRC
// valid; a non-interlaced image whose zlib stream (32K window) inflates, in one call, to exactly the filtered rows
// with a valid Adler-32 and nothing left over; filter types 0-4), its rows are unfiltered and converted in place of
// libpng's row-by-row decoding (which inflates a row per call and copies it into the zlib window). Those are files
// libpng decodes to the same samples without a warning. Any other file goes to libpng (decode_gray16), which then
// decides as before: the same samples, or the same IOError.
//
// libpng reports errors through longjmp: decode_gray16 keeps only trivially destructible state between
// setjmp and the libpng calls and owns the row-pointer array through a raw pointer released on every path.
#include <fcntl.h>
#include <png.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "inflate.hpp"
#include "ov3d/io.hpp"

namespace ov3d {
namespace {

void png_silent_warning(png_structp, png_const_charp) {}
[[noreturn]] void png_silent_error(png_structp png, png_const_charp) { png_longjmp(png, 1); }

// Sanity limit checked before allocating (libpng itself also refuses more than 1e6 pixels per side).
constexpr std::uint64_t kMaxPixels = std::uint64_t{1} << 30;

struct FileCloser {
  void operator()(std::FILE* f) const {
    if (f) std::fclose(f);
  }
};

// Decodes into ``out`` (resized to h*w); returns false on any libpng error or unsupported format.
bool decode_gray16(std::FILE* fp, std::vector<std::uint16_t>* out, i32* width, i32* height) {
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, png_silent_error, png_silent_warning);
  if (!png) return false;
  png_infop info = png_create_info_struct(png);
  if (!info) {
    png_destroy_read_struct(&png, nullptr, nullptr);
    return false;
  }
  // Modified after setjmp, hence volatile (its value must survive a longjmp).
  png_bytep* volatile rows = nullptr;
  if (setjmp(png_jmpbuf(png))) {
    delete[] rows;
    png_destroy_read_struct(&png, &info, nullptr);
    return false;
  }
  png_init_io(png, fp);
  png_read_info(png, info);
  png_uint_32 w = 0, h = 0;
  int bit_depth = 0, color_type = 0, interlace = 0;
  png_get_IHDR(png, info, &w, &h, &bit_depth, &color_type, &interlace, nullptr, nullptr);
  // Greyscale at 16 bits only (a tRNS chunk is ignored).
  if (color_type != PNG_COLOR_TYPE_GRAY || bit_depth != 16 || w == 0 || h == 0 ||
      static_cast<std::uint64_t>(w) * h > kMaxPixels) {
    png_destroy_read_struct(&png, &info, nullptr);
    return false;
  }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  png_set_swap(png);  // PNG stores big-endian samples
#endif
  if (interlace != PNG_INTERLACE_NONE) png_set_interlace_handling(png);
  png_read_update_info(png, info);
  if (png_get_rowbytes(png, info) != static_cast<size_t>(w) * 2) {
    png_destroy_read_struct(&png, &info, nullptr);
    return false;
  }
  try {  // a genuine out-of-memory propagates (MemoryError) without leaking the libpng structs
    out->resize(static_cast<size_t>(w) * h);
    rows = new png_bytep[h];
  } catch (...) {
    png_destroy_read_struct(&png, &info, nullptr);
    throw;
  }
  for (png_uint_32 y = 0; y < h; ++y) rows[y] = reinterpret_cast<png_bytep>(out->data() + static_cast<size_t>(y) * w);
  png_read_image(png, rows);
  png_read_end(png, nullptr);
  delete[] rows;
  rows = nullptr;
  png_destroy_read_struct(&png, &info, nullptr);
  *width = static_cast<i32>(w);
  *height = static_cast<i32>(h);
  return true;
}

// libpng's decoding of ``path`` (the reference for every file the fast path does not take).
void read_with_libpng(const std::string& path, const std::string& error, f32 depth_shift, Mat<f32>& depth) {
  std::unique_ptr<std::FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
  if (!fp) throw IOError(error);
  unsigned char sig[8];
  if (std::fread(sig, 1, 8, fp.get()) != 8 || png_sig_cmp(sig, 0, 8) != 0) throw IOError(error);
  std::fseek(fp.get(), 0, SEEK_SET);
  std::vector<std::uint16_t> raw;
  i32 w = 0, h = 0;
  if (!decode_gray16(fp.get(), &raw, &w, &h)) throw IOError(error);
  depth.rows = h;
  depth.cols = w;
  depth.data.resize(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) depth.data[i] = static_cast<f32>(raw[i]) / depth_shift;
}

// ---------------------------------------------------------------------------------------------------- fast path
constexpr unsigned char kSignature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
constexpr std::uint32_t kIHDR = 0x49484452u, kIDAT = 0x49444154u, kIEND = 0x49454e44u;
constexpr std::uint32_t kMaxSide = 1000000;           // libpng's default user limits (PNG_USER_*_MAX)
constexpr std::uint64_t kMaxFileBytes = 1ull << 28;   // larger files: libpng (streamed)

inline std::uint32_t be32(const unsigned char* p) {
  return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | p[3];
}

// The whole of regular file ``fd`` (``size`` bytes) into ``buf``; false if it cannot be read so (libpng decides).
bool read_all(int fd, std::uint64_t size, UninitVector<unsigned char>& buf) {
  buf.resize(static_cast<size_t>(size));
  size_t got = 0;
  while (got < size) {
    const ssize_t r = ::read(fd, buf.data() + got, static_cast<size_t>(size) - got);
    if (r <= 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

// The Paeth predictor of a byte from the byte to the left (a), above (b) and above-left (c): a if |b - c| <= |a - c|
// and <= |a + b - 2c|, else b if |a - c| <= |a + b - 2c|, else c.
inline int paeth(int a, int b, int c) {
  const int p = b - c, q = a - c;
  const int pa = std::abs(p), pb = std::abs(q), pc = std::abs(p + q);
  const int bc = pb <= pc ? b : c;
  return ((pa <= pb) & (pa <= pc)) ? a : bc;  // no short circuit: conditional moves, not branches
}

// Unfilters row ``cur`` (``n`` bytes, 2 bytes per pixel) of filter ``type`` against the unfiltered row above
// (``prev``, zeros above the first row), as the PNG specification (and libpng) define it.
void unfilter_row(int type, unsigned char* __restrict cur, const unsigned char* __restrict prev, size_t n) {
  switch (type) {
    case 0:
      break;
    case 1:
      for (size_t x = 2; x < n; ++x) cur[x] = static_cast<unsigned char>(cur[x] + cur[x - 2]);
      break;
    case 2:
      for (size_t x = 0; x < n; ++x) cur[x] = static_cast<unsigned char>(cur[x] + prev[x]);
      break;
    case 3:
      for (size_t x = 0; x < 2 && x < n; ++x) cur[x] = static_cast<unsigned char>(cur[x] + (prev[x] >> 1));
      for (size_t x = 2; x < n; ++x) cur[x] = static_cast<unsigned char>(cur[x] + ((cur[x - 2] + prev[x]) >> 1));
      break;
    case 4: {
      // The predictor of the first pixel is the byte above (a = c = 0). The two bytes of a pixel are independent
      // chains (one iteration).
      for (size_t x = 0; x < 2 && x < n; ++x) cur[x] = static_cast<unsigned char>(cur[x] + prev[x]);
      int a0 = n > 0 ? cur[0] : 0, a1 = n > 1 ? cur[1] : 0;
      for (size_t x = 2; x + 1 < n; x += 2) {
        a0 = static_cast<unsigned char>(cur[x] + paeth(a0, prev[x], prev[x - 2]));
        a1 = static_cast<unsigned char>(cur[x + 1] + paeth(a1, prev[x + 1], prev[x - 1]));
        cur[x] = static_cast<unsigned char>(a0);
        cur[x + 1] = static_cast<unsigned char>(a1);
      }
      break;
    }
  }
}

// Paeth-unfilters four consecutive rows (``n`` bytes each, ``stride`` apart; ``prev`` the unfiltered row above the
// first) as unfilter_row does one after the other. A pixel needs only the row above up to its own position, so row k
// runs k pixels behind the first: the four rows are independent chains (a single row is a chain of dependent bytes).
void paeth_rows4(unsigned char* cur, size_t stride, const unsigned char* prev, size_t n) {
  unsigned char* const row[4] = {cur, cur + stride, cur + 2 * stride, cur + 3 * stride};
  const unsigned char* const above[4] = {prev, row[0], row[1], row[2]};
  int a[4][2];
  const auto first = [&](int k) {  // pixel 0
    for (int b = 0; b < 2; ++b) a[k][b] = row[k][b] = static_cast<unsigned char>(row[k][b] + above[k][b]);
  };
  const auto step = [&](int k, size_t x) {  // byte offset x = 2 * pixel > 0
    const unsigned char* up = above[k] + x;
    a[k][0] = static_cast<unsigned char>(row[k][x] + paeth(a[k][0], up[0], up[-2]));
    a[k][1] = static_cast<unsigned char>(row[k][x + 1] + paeth(a[k][1], up[1], up[-1]));
    row[k][x] = static_cast<unsigned char>(a[k][0]);
    row[k][x + 1] = static_cast<unsigned char>(a[k][1]);
  };
  const size_t P = n / 2;  // >= 4
  first(0);
  step(0, 2), first(1);
  step(0, 4), step(1, 2), first(2);
  step(0, 6), step(1, 4), step(2, 2), first(3);
  for (size_t t = 4; t < P; ++t) {
    step(0, 2 * t);
    step(1, 2 * t - 2);
    step(2, 2 * t - 4);
    step(3, 2 * t - 6);
  }
  step(1, 2 * P - 2), step(2, 2 * P - 4), step(3, 2 * P - 6);
  step(2, 2 * P - 2), step(3, 2 * P - 4);
  step(3, 2 * P - 2);
}

// What inflate_exact (inflate.hpp) does, by zlib: the reference for the streams that one does not take.
bool inflate_with_zlib(unsigned char* in, size_t in_size, unsigned char* out, size_t out_size) {
  z_stream zs;
  std::memset(&zs, 0, sizeof(zs));
  if (inflateInit2(&zs, 15) != Z_OK) return false;
  zs.next_in = in;
  zs.avail_in = static_cast<uInt>(in_size);
  zs.next_out = out;
  zs.avail_out = static_cast<uInt>(out_size);
  const int ret = inflate(&zs, Z_FINISH);
  const bool complete = ret == Z_STREAM_END && zs.avail_in == 0 && zs.avail_out == 0;
  inflateEnd(&zs);
  return complete;
}

// The fast path (see the top of the file) on the file's bytes; false: libpng decides.
bool decode_plain(unsigned char* buf, size_t size, f32 depth_shift, Mat<f32>& depth) {
  // IHDR first, every chunk complete with a valid CRC.
  size_t pos = 8;
  const auto next_chunk = [&](std::uint32_t* type, unsigned char** data, std::uint32_t* len) {
    if (size - pos < 12) return false;
    const std::uint32_t n = be32(buf + pos);
    if (n > 0x7fffffffu || size - pos - 12 < n) return false;
    if (crc32(0, buf + pos + 4, n + 4) != be32(buf + pos + 8 + n)) return false;
    *type = be32(buf + pos + 4);
    *data = buf + pos + 8;
    *len = n;
    pos += 12 + static_cast<size_t>(n);
    return true;
  };
  std::uint32_t type = 0, len = 0;
  unsigned char* data = nullptr;
  if (!next_chunk(&type, &data, &len) || type != kIHDR || len != 13) return false;
  const std::uint32_t w = be32(data), h = be32(data + 4);
  // 16-bit greyscale, deflate, adaptive filtering, not interlaced.
  if (data[8] != 16 || data[9] != 0 || data[10] != 0 || data[11] != 0 || data[12] != 0) return false;
  if (w == 0 || h == 0 || w > kMaxSide || h > kMaxSide || static_cast<std::uint64_t>(w) * h > kMaxPixels) return false;
  const size_t row_bytes = 2 * static_cast<size_t>(w), stride = row_bytes + 1;
  const std::uint64_t filtered = static_cast<std::uint64_t>(stride) * h;
  if (filtered > 0xffffffffull) return false;
  // IDAT chunks (consecutive), then IEND; their data are moved together in place (one inflate call).
  size_t idat_bytes = 0;
  for (;;) {
    if (!next_chunk(&type, &data, &len)) return false;
    if (type == kIEND) break;
    if (type != kIDAT || len > filtered) return false;  // other chunks: libpng
    std::memmove(buf + idat_bytes, data, len);
    idat_bytes += len;
  }
  if (len != 0) return false;
  // A zlib stream with a 32K window: inflated in one call, as by libpng row by row (back-references within it).
  if (idat_bytes < 2 || buf[0] != 0x78) return false;
  UninitVector<unsigned char> rows(static_cast<size_t>(filtered));
  if (!geometry_detail::inflate_exact(buf, idat_bytes, rows.data(), rows.size()) &&
      !inflate_with_zlib(buf, idat_bytes, rows.data(), rows.size()))
    return false;
  for (std::uint32_t y = 0; y < h; ++y)
    if (rows[y * stride] > 4) return false;
  depth.rows = h;
  depth.cols = w;
  depth.data.resize(static_cast<size_t>(w) * h);
  const std::vector<unsigned char> zeros(row_bytes, 0);  // the row above the first
  for (std::uint32_t y = 0; y < h;) {
    unsigned char* cur = rows.data() + y * stride + 1;
    const unsigned char* prev = y > 0 ? cur - stride : zeros.data();
    std::uint32_t done = 1;  // rows unfiltered
    if (y + 4 <= h && w >= 4 && cur[-1] == 4 && cur[stride - 1] == 4 && cur[2 * stride - 1] == 4 &&
        cur[3 * stride - 1] == 4) {
      paeth_rows4(cur, stride, prev, row_bytes);
      done = 4;
    } else {
      unfilter_row(cur[-1], cur, prev, row_bytes);
    }
    for (std::uint32_t r = 0; r < done; ++r, ++y, cur += stride) {
      f32* out = depth.data.data() + static_cast<size_t>(y) * w;
      for (std::uint32_t x = 0; x < w; ++x)
        out[x] = static_cast<f32>(static_cast<std::uint16_t>((cur[2 * x] << 8) | cur[2 * x + 1])) / depth_shift;
    }
  }
  return true;
}

}  // namespace

Mat<f32> read_depth_png(const std::string& path, f32 depth_shift) {
  const std::string error = path + ": expected a single-channel uint16 PNG";
  struct Fd {
    int fd;
    ~Fd() {
      if (fd >= 0) ::close(fd);
    }
  } f{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
  if (f.fd < 0) throw IOError(error);
  Mat<f32> depth;
  UninitVector<unsigned char> file;
  struct stat sb;
  if (::fstat(f.fd, &sb) == 0 && S_ISREG(sb.st_mode) && static_cast<std::uint64_t>(sb.st_size) <= kMaxFileBytes &&
      read_all(f.fd, static_cast<std::uint64_t>(sb.st_size), file)) {
    if (file.size() < 8 || std::memcmp(file.data(), kSignature, 8) != 0) throw IOError(error);
    if (decode_plain(file.data(), file.size(), depth_shift, depth)) return depth;
  }
  read_with_libpng(path, error, depth_shift, depth);
  return depth;
}

}  // namespace ov3d
