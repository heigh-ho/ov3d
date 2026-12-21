// PLY mesh reader (read_ply_mesh, see io.hpp).
//
// The binary little-endian body is memory-mapped and decoded in place, in parallel: the vertex element's
// fixed-size records hold x, y, z as consecutive float32s, and the face element has one list property,
// vertex_indices, whose lists all have the first one's length (every prepared mesh: triangles or quads). Other
// elements, which must have fixed-size records, and other properties are skipped; any other layout is rejected.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "internal.hpp"
#include "ov3d/io.hpp"

namespace ov3d {
namespace {

using geometry_detail::grain_for;

// ------------------------------------------------------------------------------------ file access

class MappedFile {
 public:
  explicit MappedFile(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      const int err = errno;
      if (err == ENOENT) throw FileNotFound(path + ": no such file");
      throw IOError(path + ": cannot open (" + std::strerror(err) + ")");
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
      ::close(fd);
      throw IOError(path + ": not a regular file");
    }
    size_ = static_cast<size_t>(st.st_size);
    if (size_ > 0) {
      void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
      if (p == MAP_FAILED) {
        const int err = errno;
        ::close(fd);
        throw IOError(path + ": cannot map (" + std::strerror(err) + ")");
      }
      map_ = p;
      ::madvise(p, size_, MADV_WILLNEED);
    }
    ::close(fd);  // the mapping keeps the file
  }
  ~MappedFile() {
    if (map_) ::munmap(map_, size_);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  const u8* data() const { return static_cast<const u8*>(map_); }
  size_t size() const { return size_; }

 private:
  void* map_ = nullptr;
  size_t size_ = 0;
};

// Unmaps ``file`` on a pool worker instead of the calling thread (here when that is not possible).
void release(std::unique_ptr<MappedFile> file, ThreadPool* pool) {
  if (!pool || pool->num_threads() == 0) return;
  std::shared_ptr<MappedFile> shared(std::move(file));
  try {
    pool->enqueue([shared]() mutable { shared.reset(); });
  } catch (...) {  // not queued (out of memory)
  }
}

// ------------------------------------------------------------------------------------ types

enum class PType : u8 { I8, U8, I16, U16, I32, U32, F32, F64 };

int type_size(PType t) {
  switch (t) {
    case PType::I8:
    case PType::U8: return 1;
    case PType::I16:
    case PType::U16: return 2;
    case PType::I32:
    case PType::U32:
    case PType::F32: return 4;
    case PType::F64: return 8;
  }
  return 0;
}
bool is_float(PType t) { return t == PType::F32 || t == PType::F64; }

bool lookup_type(const std::string& s, PType* t) {
  static const struct {
    const char* name;
    PType type;
  } table[] = {{"char", PType::I8},    {"int8", PType::I8},     {"uchar", PType::U8},   {"uint8", PType::U8},
               {"short", PType::I16},  {"int16", PType::I16},   {"ushort", PType::U16}, {"uint16", PType::U16},
               {"int", PType::I32},    {"int32", PType::I32},   {"uint", PType::U32},   {"uint32", PType::U32},
               {"float", PType::F32},  {"float32", PType::F32}, {"double", PType::F64}, {"float64", PType::F64}};
  for (const auto& e : table)
    if (s == e.name) {
      *t = e.type;
      return true;
    }
  return false;
}

template <class T>
T load(const u8* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

// Value of an integer-typed scalar.
i64 load_i64(const u8* p, PType t) {
  switch (t) {
    case PType::I8: return load<i8>(p);
    case PType::U8: return load<u8>(p);
    case PType::I16: return load<std::int16_t>(p);
    case PType::U16: return load<std::uint16_t>(p);
    case PType::I32: return load<i32>(p);
    case PType::U32: return load<u32>(p);
    default: return 0;  // float types are rejected by the header checks
  }
}

// ------------------------------------------------------------------------------------ header

struct Property {
  std::string name;
  bool is_list = false;
  PType type = PType::U8;      // value type
  PType len_type = PType::U8;  // list length type
};
struct Element {
  std::string name;
  i64 count = 0;
  std::vector<Property> props;
  int find(const std::string& n) const {
    for (size_t i = 0; i < props.size(); ++i)
      if (props[i].name == n) return static_cast<int>(i);
    return -1;
  }
};
struct Header {
  std::vector<Element> elements;
  size_t body = 0;  // offset of the first data byte
};

std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    size_t j = i;
    while (j < s.size() && s[j] != ' ' && s[j] != '\t') ++j;
    if (j > i) out.emplace_back(s, i, j - i);
    i = j;
  }
  return out;
}

bool parse_int(const std::string& tok, i64* out) {
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tok.c_str(), &end, 10);
  if (errno != 0 || tok.empty() || end != tok.c_str() + tok.size()) return false;
  *out = v;
  return true;
}

// Next line of [pos, n) without its LF (and a CR before it); false at the end of the data.
bool next_line(const u8* d, size_t n, size_t* pos, std::string* line) {
  if (*pos >= n) return false;
  const void* nl = std::memchr(d + *pos, '\n', n - *pos);
  const size_t end = nl ? static_cast<size_t>(static_cast<const u8*>(nl) - d) : n;
  line->assign(reinterpret_cast<const char*>(d + *pos), end - *pos);
  if (!line->empty() && line->back() == '\r') line->pop_back();
  *pos = nl ? end + 1 : n;
  return true;
}

Header parse_header(const u8* d, size_t n, const std::string& path) {
  auto fail = [&path](i64 line_no, const std::string& msg) {
    throw ValueError(path + ": PLY header line " + std::to_string(line_no) + ": " + msg);
  };
  Header h;
  bool have_format = false;
  size_t pos = 0;
  std::string line;
  for (i64 line_no = 1;; ++line_no) {
    if (pos >= n || !std::memchr(d + pos, '\n', n - pos)) fail(line_no, "early end-of-file");
    next_line(d, n, &pos, &line);
    // Header names and tokens end up in error messages: ASCII only.
    for (const char c : line)
      if (static_cast<unsigned char>(c) >= 0x80) fail(line_no, "non-ASCII character in header");
    const auto tok = split_ws(line);
    if (line_no == 1) {
      if (tok.size() != 1 || tok[0] != "ply") fail(line_no, "expected 'ply'");
      continue;
    }
    if (tok.empty() || tok[0] == "comment" || tok[0] == "obj_info") continue;
    if (tok[0] == "format") {
      if (tok.size() != 3) fail(line_no, "expected 'format <format> 1.0'");
      if (tok[1] != "binary_little_endian")
        fail(line_no, "unsupported format '" + tok[1] + "' (only binary_little_endian is read)");
      if (tok[2] != "1.0") fail(line_no, "unsupported version '" + tok[2] + "'");
      have_format = true;
    } else if (tok[0] == "element") {
      Element e;
      if (tok.size() != 3 || !parse_int(tok[2], &e.count) || e.count < 0)
        fail(line_no, "expected 'element <name> <count>'");
      e.name = tok[1];
      h.elements.push_back(std::move(e));
    } else if (tok[0] == "property") {
      if (h.elements.empty()) fail(line_no, "property before any element");
      Property p;
      if (tok.size() == 5 && tok[1] == "list") {
        p.is_list = true;
        if (!lookup_type(tok[2], &p.len_type) || is_float(p.len_type) || !lookup_type(tok[3], &p.type))
          fail(line_no, "unsupported list types '" + tok[2] + " " + tok[3] + "'");
        p.name = tok[4];
      } else if (tok.size() == 3) {
        if (!lookup_type(tok[1], &p.type)) fail(line_no, "unsupported type '" + tok[1] + "'");
        p.name = tok[2];
      } else {
        fail(line_no, "expected 'property <type> <name>' or 'property list <type> <type> <name>'");
      }
      h.elements.back().props.push_back(std::move(p));
    } else if (tok[0] == "end_header") {
      if (!have_format) fail(line_no, "no format line");
      h.body = pos;
      return h;
    } else {
      fail(line_no, "unknown keyword '" + tok[0] + "'");
    }
  }
}

// ------------------------------------------------------------------------------------ body

[[noreturn]] void unsupported(const std::string& path, const std::string& what) {
  throw ValueError(path + ": unsupported PLY layout (" + what +
                   "): read_ply_mesh reads vertices with x, y, z as consecutive float32s and one face list, "
                   "vertex_indices, of one length");
}

// Bytes of an element's scalar properties (one record of an element without lists).
i64 scalar_bytes(const Element& e, size_t first, size_t last) {
  i64 bytes = 0;
  for (size_t i = first; i < last; ++i) bytes += type_size(e.props[i].type);
  return bytes;
}

// Vertex element at ``base`` (``avail`` bytes left) -> vertices [3N], checked finite; returns its size.
size_t read_vertices(const u8* base, size_t avail, const Element& e, i64 x_offset, UninitVector<f32>& vertices,
                     const std::string& path, ThreadPool* pool) {
  const i64 rec = scalar_bytes(e, 0, e.props.size());
  if (static_cast<unsigned __int128>(e.count) * static_cast<u64>(rec) > avail)
    throw ValueError(path + ": element 'vertex': early end-of-file");
  vertices.resize(static_cast<size_t>(3 * e.count));  // every coordinate is written below
  std::atomic<bool> bad{false};
  parallel_for(pool, 0, e.count, grain_for(pool, e.count, i64{1} << 15), [&](i64 lo, i64 hi) {
    bool finite = true;
    for (i64 r = lo; r < hi; ++r) {
      const u8* row = base + r * rec;
      f32* xyz = vertices.data() + 3 * r;
      std::memcpy(xyz, row + x_offset, 3 * sizeof(f32));
      finite &= std::isfinite(xyz[0]) & std::isfinite(xyz[1]) & std::isfinite(xyz[2]);
    }
    if (!finite) bad.store(true, std::memory_order_relaxed);
  });
  if (bad.load()) throw ValueError(path + ": non-finite vertex coordinate");
  return static_cast<size_t>(e.count * rec);
}

// Face element at ``base`` (``avail`` bytes left), whose list property ``fp`` is vertex_indices -> fan triangles
// [v0, vj, vj+1] (j = 1 .. len - 2) in file order, every index checked against [0, N); returns its size.
size_t read_faces(const u8* base, size_t avail, const Element& e, int fp, i64 N, UninitVector<i32>& faces,
                  const std::string& path, ThreadPool* pool) {
  if (e.count == 0) return 0;
  const Property& lp = e.props[static_cast<size_t>(fp)];
  const i64 pre = scalar_bytes(e, 0, static_cast<size_t>(fp));
  const i64 post = scalar_bytes(e, static_cast<size_t>(fp) + 1, e.props.size());
  const i64 lsz = type_size(lp.len_type), vsz = type_size(lp.type);
  if (static_cast<size_t>(pre + lsz) > avail) throw ValueError(path + ": element 'face': early end-of-file");
  const i64 len = load_i64(base + pre, lp.len_type);
  if (len < 3) throw ValueError(path + ": element 'face' row 0: face with fewer than three vertices");
  const i64 rec = pre + lsz + len * vsz + post;
  if (static_cast<unsigned __int128>(e.count) * static_cast<u64>(rec) > avail)
    throw ValueError(path + ": element 'face': early end-of-file (or lists of different lengths, which are not read)");
  const i64 per = len - 2;  // triangles per face
  faces.resize(static_cast<size_t>(e.count * per * 3));  // every corner is written below
  // Every row is read where it would lie if all lists had the first one's length; its own length tells whether it
  // does (by induction, all rows do once every length matches).
  std::atomic<bool> bad_length{false}, bad_index{false};
  parallel_for(pool, 0, e.count, grain_for(pool, e.count, i64{1} << 15), [&](i64 lo, i64 hi) {
    bool same = true, ok = true;
    for (i64 r = lo; r < hi; ++r) {
      const u8* row = base + r * rec + pre;
      same &= load_i64(row, lp.len_type) == len;
      const u8* v = row + lsz;
      i32* tri = faces.data() + r * per * 3;
      if (len == 3 && vsz == 4) {  // int32 or uint32 triangles; indices >= 2^31 fail the test as uint32
        std::memcpy(tri, v, 3 * sizeof(i32));
        for (int k = 0; k < 3; ++k) ok &= static_cast<u32>(tri[k]) < static_cast<u32>(N);
        continue;
      }
      const i64 v0 = load_i64(v, lp.type);
      i64 prev = load_i64(v + vsz, lp.type);
      ok &= v0 >= 0 && v0 < N && prev >= 0 && prev < N;
      for (i64 j = 2; j < len; ++j) {
        const i64 cur = load_i64(v + j * vsz, lp.type);
        ok &= cur >= 0 && cur < N;
        tri[0] = static_cast<i32>(v0);
        tri[1] = static_cast<i32>(prev);
        tri[2] = static_cast<i32>(cur);
        tri += 3;
        prev = cur;
      }
    }
    if (!same) bad_length.store(true, std::memory_order_relaxed);
    if (!ok) bad_index.store(true, std::memory_order_relaxed);
  });
  if (bad_length.load()) unsupported(path, "face lists of different lengths");
  if (bad_index.load()) throw ValueError(path + ": face index out of range [0, " + std::to_string(N) + ")");
  return static_cast<size_t>(e.count * rec);
}

}  // namespace

// --------------------------------------------------------------------------------------- reader

Mesh read_ply_mesh(const std::string& path, ThreadPool* pool) {
  auto file = std::make_unique<MappedFile>(path);
  const u8* d = file->data();
  const size_t n = file->size();
  const Header h = parse_header(d, n, path);
  // A record holds at least its scalar properties and the length fields of its lists: counts that cannot fit in
  // the file are rejected before anything is allocated per row.
  {
    const unsigned __int128 body = n - h.body;
    unsigned __int128 need = 0;
    for (const auto& e : h.elements) {
      u64 min_row = 0;
      for (const auto& p : e.props) min_row += static_cast<u64>(type_size(p.is_list ? p.len_type : p.type));
      need += static_cast<unsigned __int128>(e.count) * min_row;
      if (need > body) throw ValueError(path + ": element '" + e.name + "': early end-of-file");
    }
  }

  const Element* vertex = nullptr;
  const Element* face = nullptr;
  for (const auto& e : h.elements) {
    if (e.name == "vertex" && !vertex) vertex = &e;
    if (e.name == "face" && !face) face = &e;
  }
  if (!vertex) throw ValueError(path + ": no 'vertex' element");
  if (!face) throw ValueError(path + ": no 'face' element");
  // The vertex coordinates: x, y, z as consecutive float32s.
  const int x = vertex->find("x");
  if (x < 0 || vertex->find("y") != x + 1 || vertex->find("z") != x + 2)
    unsupported(path, "vertex properties x, y, z must be consecutive");
  for (int k = 0; k < 3; ++k) {
    const Property& p = vertex->props[static_cast<size_t>(x + k)];
    if (p.is_list || p.type != PType::F32) unsupported(path, "vertex coordinates must be float32");
  }
  const i64 x_offset = scalar_bytes(*vertex, 0, static_cast<size_t>(x));
  // The face indices: the face element's only list.
  const int fp = face->find("vertex_indices");
  if (fp < 0 || !face->props[static_cast<size_t>(fp)].is_list || is_float(face->props[static_cast<size_t>(fp)].type))
    throw ValueError(path + ": face element needs an integer list property 'vertex_indices'");
  for (const auto& e : h.elements)
    for (size_t i = 0; i < e.props.size(); ++i)
      if (e.props[i].is_list && !(&e == face && static_cast<int>(i) == fp))
        unsupported(path, "list property '" + e.props[i].name + "' of element '" + e.name + "'");
  const i64 N = vertex->count;
  if (N == 0) throw ValueError(path + ": mesh has no vertices");
  if (N > std::numeric_limits<i32>::max()) throw ValueError(path + ": too many vertices");

  Mesh mesh;
  mesh.num_vertices = N;
  size_t pos = h.body;
  for (const auto& e : h.elements) {
    if (&e == vertex) {
      pos += read_vertices(d + pos, n - pos, e, x_offset, mesh.vertices, path, pool);
    } else if (&e == face) {
      pos += read_faces(d + pos, n - pos, e, fp, N, mesh.faces, path, pool);
    } else {
      const unsigned __int128 bytes =
          static_cast<unsigned __int128>(e.count) * static_cast<u64>(scalar_bytes(e, 0, e.props.size()));
      if (bytes > n - pos) throw ValueError(path + ": element '" + e.name + "': early end-of-file");
      pos += static_cast<size_t>(bytes);
    }
  }
  release(std::move(file), pool);
  return mesh;
}

}  // namespace ov3d
