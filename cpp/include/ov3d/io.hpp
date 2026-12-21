// File input: meshes and depth maps.
#pragma once

#include <string>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace ov3d {

// Reads a binary_little_endian PLY 1.0 mesh (LF or CRLF header line ends) whose 'vertex' element holds x, y, z as
// consecutive float32 properties and whose 'face' element has one integer list property 'vertex_indices' with
// lists of one length (every prepared mesh: triangles or quads); other elements (fixed-size records only) and
// properties are skipped. Polygons become the fans [v0, v1, v2], [v0, v2, v3], ... in file order. Errors:
// ValueError("<path>: ...") for other layouts, malformed or truncated files (a non-ASCII header byte included),
// counts that cannot fit in the file (checked before allocating), no vertices or more than 2^31 - 1, non-finite
// coordinates, faces with fewer than three corners or an index outside [0, N); FileNotFound / IOError when the
// file cannot be opened.
// Fills the vertices and faces; Mesh::normals and edges come from the MeshSegmenter (geometry.hpp). The file is
// unmapped on ``pool``.
Mesh read_ply_mesh(const std::string& path, ThreadPool* pool = nullptr);

// A 16-bit greyscale PNG as float32 raw / depth_shift. Anything else (another format, bit depth or colour
// type, a missing, corrupt or truncated file, more than 2^30 pixels) -> IOError("<path>: expected a
// single-channel uint16 PNG"), raised before the pixel buffer is allocated.
Mat<f32> read_depth_png(const std::string& path, f32 depth_shift);

}  // namespace ov3d
