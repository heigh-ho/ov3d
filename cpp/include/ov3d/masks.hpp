// YOLOE instance masks on the CPU (models/yoloe.py _InferencePipeline._detect): each mask's prototype logits
// upsampled to the mask grid, thresholded and cropped to its box, evaluated only inside the box, and bit-packed.
#pragma once

#include "ov3d/common.hpp"

namespace ov3d {

class ThreadPool;

// The mask grid of a letterboxed image and how its prototype grid maps to it, as PyTorch's bilinear interpolation
// (align_corners=False) maps them: the prototype logits are upsampled by ``factor`` (1: not at all), the letterbox
// content (content_h x content_w at top, left of the upsampled grid) is cropped and, where its size is not the
// grid's, resized to the grid; a pixel is in a mask where its logit exceeds ``mask_logit``.
struct MaskGrid {
  i32 grid_h = 0, grid_w = 0;
  i32 factor = 1;
  i32 top = 0, left = 0, content_h = 0, content_w = 0;
  f32 mask_logit = 0.f;
};

// Masks of ``n`` detections: coefficients [n, k], prototypes [images, mh, mw, k] (NHWC), each detection's image
// [n] and box [n, 4] (x1, y1, x2, y2 on the mask grid; a pixel (x, y) is in the box where x1 <= x < x2 and
// y1 <= y < y2). Writes the masks bit-packed, most significant bit first over the grid's h * w pixels in row-major
// order, to ``packed`` [n, ceil(grid_h * grid_w / 8)] and whether each has a pixel to ``nonempty`` [n]. The
// detections run concurrently on ``pool`` (nullptr: on the calling thread); a mask does not depend on the others.
void decode_masks(const f32* coefficients, const f32* protos, const i64* image, const f32* boxes, i64 n, i64 images,
                  i32 mh, i32 mw, i32 k, const MaskGrid& grid, u8* packed, u8* nonempty, ThreadPool* pool);

}  // namespace ov3d
