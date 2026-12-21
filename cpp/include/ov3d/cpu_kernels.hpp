// Float32 kernels of YOLOE's forward passes on the CPU (models/yoloe.py _CpuKernels), faster than PyTorch's: the 3x3
// convolutions at stride 1 by the Winograd algorithm (oneDNN's are direct sums: 4 times the multiplications), the
// prompt similarities of the class scores as an AVX-512 matrix product (MKL's runs at about half its speed on AMD
// CPUs), and the head's branches that are read at the detections only, evaluated there only.
#pragma once

#include <vector>

#include "ov3d/common.hpp"

namespace ov3d {

// The entry points of the OpenMP runtime PyTorch runs on (libgomp), found by the caller. The kernels run on the calling
// thread's team: the threads, pinned or not, that PyTorch's own operators called from that thread run on.
struct OpenMPRuntime {
  void (*parallel)(void (*)(void*), void*, unsigned, unsigned) = nullptr;  // GOMP_parallel
  int (*thread_num)() = nullptr;                                           // omp_get_thread_num
  int (*num_threads)() = nullptr;                                          // omp_get_num_threads
};

// A batch of NHWC images, dense in the channels: pixel (y, x) of image i starts at data + i * di + y * dy + x * dx
// (in elements; a channel slice of a wider batch has dx > c).
template <class T>
struct Nhwc {
  T* data = nullptr;
  i64 n = 0, h = 0, w = 0, c = 0;
  i64 di = 0, dy = 0, dx = 0;
  T* pixel(i64 i, i64 y, i64 x) const { return data + i * di + y * dy + x * dx; }
};

// Whether this build has the kernels (they are written for AVX-512; where it is false, making one throws).
bool cpu_kernels_available();

// A packed matrix or set of matrices, 64-byte aligned.
struct AlignedFree {
  void operator()(f32* p) const;
};
using AlignedFloats = std::unique_ptr<f32[], AlignedFree>;

// A 3x3 convolution (stride 1, padding 1) with a bias and optionally its SiLU, by Winograd's minimal filtering
// F(4x4, 3x3) at the points 0, +-3/4, +-3/2 and infinity: 36 multiplications per input and output channel for 4 x 4
// outputs, instead of 144. The float32 rounding error is about twice that of the direct sum (relative RMS 8e-7 against
// 4e-7 over 64 input channels). An output does not depend on the number of threads, on the batch or on its place in it.
// Immutable: any number of threads may run it at once.
class WinogradConv {
 public:
  static bool supports(i64 in, i64 out);  // the channels the kernel covers: multiples of 16 and of 32
  // weight [out, in, 3, 3], bias [out]
  WinogradConv(const f32* weight, const f32* bias, i64 in, i64 out, bool silu);
  void run(const Nhwc<const f32>& x, const Nhwc<f32>& y, i64 threads, const OpenMPRuntime& runtime) const;

 private:
  i64 in_, out_;
  bool silu_;
  AlignedFloats weight_;  // transformed, [36][out / 32][in][32]
  AlignedFloats bias_;    // [out]
};

// The class scores of anchors: sigmoid(scale * (<feature, prompt> + offset) + bias) for each prompt. The optional
// offsets are per prompt. A score does not depend on the thread count, batch or which function makes it. Immutable.
class PromptScores {
 public:
  PromptScores(const f32* prompts, i64 count, i64 dim, const f32* offsets = nullptr);  // [count, dim], [count]
  // All scores of every pixel of ``features`` (of ``dim`` channels): [n * h * w, count].
  void all(const Nhwc<const f32>& features, f32 scale, f32 bias, f32* scores, i64 threads,
           const OpenMPRuntime& runtime) const;
  // The highest score of every pixel and its prompt (the first of equal ones): image i's h * w at i * stride.
  void best(const Nhwc<const f32>& features, f32 scale, f32 bias, f32* score, i64* prompt, i64 stride, i64 threads,
            const OpenMPRuntime& runtime) const;
  i64 count() const { return count_; }

 private:
  i64 count_, dim_;
  AlignedFloats prompts_;  // [ceil(count / 32)][dim][32], zeros after the last prompt
  AlignedFloats offsets_;  // [ceil(count / 32)][32], zeros after the last prompt
};

// A branch of convolutions at stride 1 (3x3 with padding 1, dense or depthwise, or 1x1; each with a bias and optionally
// its SiLU), evaluated at single pixels instead of on the whole map: from the (2 r + 1)^2 pixels around each, r being
// the number of its 3x3 convolutions. The values are those of the whole map up to rounding, and do not depend on the
// other pixels asked for or on the number of threads. Immutable once its convolutions are added.
class PixelBranch {
 public:
  // weight [out, in, kernel, kernel], or [out, 1, 3, 3] with ``depthwise``; bias [out]
  void add(const f32* weight, const f32* bias, i64 in, i64 out, i64 kernel, bool depthwise, bool silu);
  // out [count, out_channels]: the output at pixel index y * w + x = pixel[i] of image image[i]
  void run(const Nhwc<const f32>& x, const i64* image, const i64* pixel, i64 count, f32* out, i64 threads,
           const OpenMPRuntime& runtime) const;
  i64 out_channels() const { return layers_.empty() ? 0 : layers_.back().out; }

 private:
  struct Layer {
    i64 in, out, kernel;
    bool depthwise, silu;
    AlignedFloats weight;  // dense: [ceil(out / 32)][kernel^2 * in][32], depthwise: [9][in]
    AlignedFloats bias;    // [out], zeros up to a multiple of 32
  };
  friend struct PixelBranchRun;
  std::vector<Layer> layers_;
};

}  // namespace ov3d
