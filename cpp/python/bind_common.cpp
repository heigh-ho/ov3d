// Thread control, the region sets of the scene results and YOLOE's CPU kernels and instance masks (module _core).
#include "bindings.hpp"
#include "numpy_util.hpp"
#include "ov3d/cpu_kernels.hpp"
#include "ov3d/masks.hpp"
#include "ov3d/parallel.hpp"

#include <optional>

namespace ov3d {
using namespace pyutil;

namespace {

// A 4-D float32 array [images, height, width, channels], dense in its last axis, as it is (never copied).
template <class T>
Nhwc<T> nhwc_view(const py::array_t<f32>& a, T* data, const char* name) {
  const auto fail = [&](const char* what) { return ValueError(std::string(name) + what); };
  if (a.ndim() != 4) throw fail(" must be 4-D (images, height, width, channels)");
  for (int i = 0; i < 4; ++i)
    if (a.strides(i) < 0 || a.strides(i) % static_cast<py::ssize_t>(sizeof(f32)) != 0)
      throw fail(" has unsupported strides");
  if (a.shape(3) > 1 && a.strides(3) != sizeof(f32)) throw fail(" must be dense in its channels");
  Nhwc<T> v;
  v.data = data;
  v.n = a.shape(0), v.h = a.shape(1), v.w = a.shape(2), v.c = a.shape(3);
  v.di = a.strides(0) / 4, v.dy = a.strides(1) / 4, v.dx = a.strides(2) / 4;
  return v;
}

}  // namespace

void bind_common(py::module_& m) {
  // ------------------------------------------------------------------------------------ threads
  m.def("set_num_threads", &ThreadPool::set_global_threads, py::arg("threads"),
        py::call_guard<py::gil_scoped_release>(),
        "Resize the process-wide C++ thread pool in place (safe while scenes or other calls are running;\n"
        "shrinking waits for the retiring workers' current tasks).");
  m.def("get_num_threads", [] { return ThreadPool::global().num_threads(); });

  // ------------------------------------------------------------------------------------- types
  py::class_<LeafSets>(m, "LeafSets", "Regions as sorted leaf lists: region r owns leaves[indptr[r]:indptr[r + 1]].")
      .def("__len__", &LeafSets::size)
      .def_property_readonly("indptr", [](const LeafSets& s) { return to_numpy(s.indptr); })
      .def_property_readonly("leaves", [](const LeafSets& s) { return to_numpy(s.leaves); });

  // ------------------------------------------------------------------------------------- masks
  m.def("decode_masks",
        [](const carray<f32>& coefficients, const carray<f32>& protos, const py::object& image,
           const carray<f32>& boxes, std::pair<i32, i32> grid_shape, i32 factor, std::pair<i32, i32> top_left,
           std::pair<i32, i32> content_shape, f32 mask_logit, bool parallel) {
          const carray<i64> images = integer_array<i64>(image, "image");
          if (protos.ndim() != 4) throw ValueError("protos must be 4-D (images, height, width, prototypes)");
          const py::ssize_t n = images.size(), k = protos.shape(3);
          require_shape(coefficients, {n, k}, "coefficients");
          require_shape(boxes, {n, 4}, "boxes");
          MaskGrid grid;
          std::tie(grid.grid_h, grid.grid_w) = grid_shape;
          std::tie(grid.top, grid.left) = top_left;
          std::tie(grid.content_h, grid.content_w) = content_shape;
          grid.factor = factor;
          grid.mask_logit = mask_logit;
          const py::ssize_t row_bytes = (static_cast<py::ssize_t>(grid.grid_h) * grid.grid_w + 7) / 8;
          py::array_t<u8> packed({n, row_bytes});
          py::array_t<bool> nonempty(n);
          static_assert(sizeof(bool) == sizeof(u8), "bool is one byte");
          {
            py::gil_scoped_release release;
            decode_masks(coefficients.data(), protos.data(), images.data(), boxes.data(), n, protos.shape(0),
                         static_cast<i32>(protos.shape(1)), static_cast<i32>(protos.shape(2)), static_cast<i32>(k),
                         grid, packed.mutable_data(), reinterpret_cast<u8*>(nonempty.mutable_data()),
                         parallel ? pool() : nullptr);
          }
          return py::make_tuple(packed, nonempty);
        },
        py::arg("coefficients"), py::arg("protos"), py::arg("image"), py::arg("boxes"), py::arg("grid_shape"),
        py::arg("factor"), py::arg("top_left"), py::arg("content_shape"), py::arg("mask_logit"),
        py::arg("parallel") = false,
        "(packed, nonempty) YOLOE instance masks on the mask grid: mask logits (coefficients [n, k] dot the NHWC\n"
        "prototypes [images, h, w, k] of each detection's image) upsampled bilinearly by ``factor``, the letterbox\n"
        "content (content_shape at top_left) resized bilinearly to grid_shape, thresholded at ``mask_logit`` and\n"
        "cropped to the boxes [n, 4] (x1, y1, x2, y2 on the grid), evaluated inside the boxes only; packed\n"
        "[n, ceil(h * w / 8)] as np.packbits of the flattened masks. ``parallel``: on the C++ thread pool.");

  // ------------------------------------------------------------------------------------- YOLOE's CPU kernels
  m.def("cpu_kernels_available", &cpu_kernels_available, "Whether this build has the kernels below.");
  py::class_<OpenMPRuntime>(m, "OpenMPRuntime", "An OpenMP runtime (libgomp) by the addresses of its functions.")
      .def(py::init([](std::uintptr_t parallel, std::uintptr_t thread_num, std::uintptr_t num_threads) {
             if (!parallel || !thread_num || !num_threads) throw ValueError("null function address");
             OpenMPRuntime r;
             r.parallel = reinterpret_cast<decltype(r.parallel)>(parallel);
             r.thread_num = reinterpret_cast<decltype(r.thread_num)>(thread_num);
             r.num_threads = reinterpret_cast<decltype(r.num_threads)>(num_threads);
             return r;
           }),
           py::arg("GOMP_parallel"), py::arg("omp_get_thread_num"), py::arg("omp_get_num_threads"));
  py::class_<WinogradConv>(m, "WinogradConv",
                           "A float32 3x3 convolution (stride 1, padding 1) with a bias [out] and, optionally, SiLU,\n"
                           "by the Winograd algorithm F(4x4, 3x3), of weights [out, in, 3, 3] (cpu_kernels.hpp).")
      .def_static("supports", &WinogradConv::supports, py::arg("in_channels"), py::arg("out_channels"))
      .def(py::init([](const carray<f32>& weight, const carray<f32>& bias, bool silu) {
             if (weight.ndim() != 4) throw ValueError("weight must be 4-D (out, in, 3, 3)");
             const py::ssize_t out = weight.shape(0), in = weight.shape(1);
             require_shape(weight, {out, in, 3, 3}, "weight");
             require_shape(bias, {out}, "bias");
             py::gil_scoped_release release;
             return std::make_unique<WinogradConv>(weight.data(), bias.data(), in, out, silu);
           }),
           py::arg("weight"), py::arg("bias"), py::arg("silu"))
      .def("run",
           [](const WinogradConv& conv, const py::array_t<f32>& x, py::array_t<f32>& y, i64 threads,
              const OpenMPRuntime& runtime) {
             const Nhwc<const f32> in = nhwc_view<const f32>(x, x.data(), "x");
             const Nhwc<f32> out = nhwc_view<f32>(y, y.mutable_data(), "y");
             py::gil_scoped_release release;
             conv.run(in, out, threads, runtime);
           },
           py::arg("x").noconvert(), py::arg("y").noconvert(), py::arg("threads"), py::arg("runtime"),
           "Write the convolution of x [images, height, width, in] to y [images, height, width, out] (strided arrays,\n"
           "dense in their channels), on the calling thread's OpenMP team of ``threads`` threads.");
  py::class_<PromptScores>(m, "PromptScores", "The class scores of anchors for prompt embeddings [count, dim].")
      .def(py::init([](const carray<f32>& prompts, const std::optional<carray<f32>>& offsets) {
             if (prompts.ndim() != 2) throw ValueError("prompts must be 2-D (count, dim)");
             if (offsets) require_shape(*offsets, {prompts.shape(0)}, "offsets");
             return std::make_unique<PromptScores>(prompts.data(), prompts.shape(0), prompts.shape(1),
                                                   offsets ? offsets->data() : nullptr);
           }),
           py::arg("prompts"), py::arg("offsets") = py::none())
      .def("all",
           [](const PromptScores& prompts, const py::array_t<f32>& features, f32 scale, f32 bias, i64 threads,
              const OpenMPRuntime& runtime) {
             const Nhwc<const f32> in = nhwc_view<const f32>(features, features.data(), "features");
             py::array_t<f32> scores({static_cast<py::ssize_t>(in.n * in.h * in.w),
                                      static_cast<py::ssize_t>(prompts.count())});
             f32* out = scores.mutable_data();
             {
               py::gil_scoped_release release;
               prompts.all(in, scale, bias, out, threads, runtime);
             }
             return scores;
           },
           py::arg("features").noconvert(), py::arg("scale"), py::arg("bias"), py::arg("threads"), py::arg("runtime"),
           "sigmoid(scale * (<feature, prompt> + offset) + bias) [pixels, count] for NHWC features, on the\n"
           "calling thread's OpenMP team of ``threads`` threads.")
      .def("best",
           [](const PromptScores& prompts, const py::array_t<f32>& features, f32 scale, f32 bias,
              py::array_t<f32>& score, py::array_t<i64>& prompt, i64 threads, const OpenMPRuntime& runtime) {
             const Nhwc<const f32> in = nhwc_view<const f32>(features, features.data(), "features");
             require_shape(score, {in.n, in.h * in.w}, "score");
             require_shape(prompt, {in.n, in.h * in.w}, "prompt");
             const py::ssize_t stride = score.strides(0) / static_cast<py::ssize_t>(sizeof(f32));
             if (score.strides(1) != sizeof(f32) || prompt.strides(1) != sizeof(i64) || stride < 0
                 || prompt.strides(0) != stride * static_cast<py::ssize_t>(sizeof(i64)))
               throw ValueError("score and prompt must be dense per image and of one layout");
             f32* scores = score.mutable_data();
             i64* prompts_of = prompt.mutable_data();
             py::gil_scoped_release release;
             prompts.best(in, scale, bias, scores, prompts_of, stride, threads, runtime);
           },
           py::arg("features").noconvert(), py::arg("scale"), py::arg("bias"), py::arg("score").noconvert(),
           py::arg("prompt").noconvert(), py::arg("threads"), py::arg("runtime"),
           "Write the highest of each pixel's scores (``all``) and its prompt to score and prompt [images, height *\n"
           "width].");
  py::class_<PixelBranch>(m, "PixelBranch",
                          "A branch of convolutions (stride 1; 3x3 with padding 1, or 1x1) evaluated at single pixels.")
      .def(py::init<>())
      .def("add",
           [](PixelBranch& branch, const carray<f32>& weight, const carray<f32>& bias, bool depthwise, bool silu) {
             if (weight.ndim() != 4) throw ValueError("weight must be 4-D (out, in, kernel, kernel)");
             const py::ssize_t out = weight.shape(0), kernel = weight.shape(2);
             require_shape(weight, {out, depthwise ? 1 : weight.shape(1), kernel, kernel}, "weight");
             require_shape(bias, {out}, "bias");
             branch.add(weight.data(), bias.data(), depthwise ? out : weight.shape(1), out, kernel, depthwise, silu);
           },
           py::arg("weight"), py::arg("bias"), py::arg("depthwise"), py::arg("silu"),
           "Append a convolution of weights [out, in, kernel, kernel] ([out, 1, 3, 3] with ``depthwise``).")
      .def("run",
           [](const PixelBranch& branch, const py::array_t<f32>& x, const py::object& image, const py::object& pixel,
              i64 threads, const OpenMPRuntime& runtime) {
             const Nhwc<const f32> in = nhwc_view<const f32>(x, x.data(), "x");
             const carray<i64> images = integer_array<i64>(image, "image"), pixels = integer_array<i64>(pixel, "pixel");
             const py::ssize_t count = images.size();
             require_shape(images, {count}, "image");
             require_shape(pixels, {count}, "pixel");
             py::array_t<f32> out({count, static_cast<py::ssize_t>(branch.out_channels())});
             f32* to = out.mutable_data();
             {
               py::gil_scoped_release release;
               branch.run(in, images.data(), pixels.data(), count, to, threads, runtime);
             }
             return out;
           },
           py::arg("x").noconvert(), py::arg("image"), py::arg("pixel"), py::arg("threads"), py::arg("runtime"),
           "The branch's output [count, channels] of x [images, height, width, channels] at the pixels\n"
           "y * width + x = pixel[i] of images image[i], on the calling thread's OpenMP team of ``threads`` threads.");
}

}  // namespace ov3d
