// Helpers shared by the bindings: numpy <-> C++ conversion, argument checks and the global thread pool.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "ov3d/common.hpp"
#include "ov3d/parallel.hpp"

namespace py = pybind11;

namespace ov3d {
namespace pyutil {

// Read-only array argument as C-contiguous, aligned T: numpy returns the argument itself when it already
// is one, otherwise a converted copy. ALIGNED matters for C-contiguous buffers at an address that is not
// a multiple of alignof(T) (e.g. np.frombuffer or np.ndarray(buffer=...) at an odd offset): without it
// they reach the C++ code, whose typed loads through such pointers are undefined behaviour.
template <class T>
using carray = py::array_t<T, py::array::c_style | py::array::forcecast | py::detail::npy_api::NPY_ARRAY_ALIGNED_>;

// Move a vector into a numpy array without copying (empty vectors get a fresh allocation).
template <class T, class A>
py::array_t<T> to_numpy(std::vector<T, A>&& v, std::vector<py::ssize_t> shape = {}) {
  if (shape.empty()) shape = {static_cast<py::ssize_t>(v.size())};
  if (v.empty()) return py::array_t<T>(shape);
  auto* holder = new std::vector<T, A>(std::move(v));
  py::capsule owner(holder, [](void* p) { delete static_cast<std::vector<T, A>*>(p); });
  return py::array_t<T>(shape, holder->data(), owner);
}
template <class T>
py::array_t<T> to_numpy(const std::vector<T>& v, std::vector<py::ssize_t> shape = {}) {
  return to_numpy(std::vector<T>(v), std::move(shape));
}
template <class T>
py::array_t<T> to_numpy(Mat<T>&& m) {
  const py::ssize_t r = m.rows, c = m.cols;
  return to_numpy(std::move(m.data), {r, c});
}
template <class T>
py::array_t<T> to_numpy(const Mat<T>& m) {
  return to_numpy(std::vector<T>(m.data), {static_cast<py::ssize_t>(m.rows), static_cast<py::ssize_t>(m.cols)});
}

template <class T>
std::vector<T> to_vector(const carray<T>& a) {
  return std::vector<T>(a.data(), a.data() + a.size());
}

template <class T>
Mat<T> to_mat(const carray<T>& a, const char* name = "array") {
  if (a.ndim() != 2) throw ValueError(std::string(name) + " must be 2-D");
  Mat<T> m;
  m.rows = a.shape(0);
  m.cols = a.shape(1);
  m.data.assign(a.data(), a.data() + a.size());
  return m;
}

// Check dtype kind and size instead of object identity: unpickled arrays, dtypes with metadata and
// byte-swapped dtypes are not numpy's canonical descriptor (forcecast converts byte order exactly).
inline bool is_kind(const py::array& a, char kind, py::ssize_t itemsize) {
  return a.dtype().kind() == kind && a.dtype().itemsize() == itemsize;
}

// Integer index / label / id array argument as C-contiguous, aligned T (int32 or int64; default int64),
// converted exactly. A forcecast (carray<T>) would truncate floats (numpy rejects them as indices),
// convert bools and wrap integers that do not fit T (int64 2**32 + 1 -> int32 1). Here non-integer dtypes
// are rejected for non-empty arrays; empty arrays of any dtype are accepted (``np.array([])`` is float64)
// and keep their shape. Values that do not fit T are rejected, including uint64 values above INT64_MAX,
// which the cast to int64 wraps to negative values (where negative values are valid, e.g. -1 = disabled,
// a range check downstream would not catch them). Lists and other sequences are converted like
// np.asarray. An array that already is C-contiguous, aligned T is returned as it is (no copy, no pass
// over the values); other integer dtypes are converted, with a range check only where values may not fit
// (int64 / uint32 / uint64 -> int32, uint64 -> int64). Call it in the function body on a py::object
// parameter (the message names the argument; a throwing type caster would also stop overload resolution).
template <class T = i64>
carray<T> integer_array(py::handle obj, const char* name) {
  static_assert(std::is_same<T, i32>::value || std::is_same<T, i64>::value, "int32 or int64 index arrays");
  py::array a = py::array::ensure(obj);
  if (!a) throw ValueError(std::string(name) + " must be an integer array");
  const char kind = a.dtype().kind();
  if (kind != 'i' && kind != 'u') {
    if (a.size() > 0) throw ValueError(std::string(name) + " must be an integer array");
    return carray<T>(std::vector<py::ssize_t>(a.shape(), a.shape() + a.ndim()));
  }
  const size_t width = static_cast<size_t>(a.dtype().itemsize());
  if (kind == 'i' ? width <= sizeof(T) : width < sizeof(T)) return py::cast<carray<T>>(a);  // exact cast
  // Narrowing: int64 -> int32 (no copy of a native int64 array), or unsigned values that may exceed T.
  carray<i64> wide = py::cast<carray<i64>>(a);  // uint64 values above INT64_MAX become negative here
  const i64* v = wide.data();
  const i64 lo = kind == 'u' ? 0 : std::numeric_limits<T>::min();
  const auto out_of_range = [name] {
    return ValueError(std::string(name) + (sizeof(T) == 4 ? " values must fit in int32" : " values must fit in int64"));
  };
  if constexpr (std::is_same<T, i64>::value) {  // uint64 input
    for (py::ssize_t i = 0; i < wide.size(); ++i)
      if (v[i] < lo) throw out_of_range();
    return wide;
  } else {
    const i64 hi = std::numeric_limits<T>::max();
    carray<T> out(std::vector<py::ssize_t>(wide.shape(), wide.shape() + wide.ndim()));
    T* o = out.mutable_data();
    for (py::ssize_t i = 0; i < wide.size(); ++i) {
      if (v[i] < lo || v[i] > hi) throw out_of_range();
      o[i] = static_cast<T>(v[i]);
    }
    return out;
  }
}

inline void require_shape(const py::array& a, std::vector<py::ssize_t> shape, const char* name) {
  bool ok = a.ndim() == static_cast<py::ssize_t>(shape.size());
  for (size_t i = 0; ok && i < shape.size(); ++i) ok = shape[i] < 0 || a.shape(static_cast<py::ssize_t>(i)) == shape[i];
  if (!ok) throw ValueError(std::string(name) + " has an unexpected shape");
}

inline Camera to_camera(const carray<f64>& K, i32 width, i32 height) {
  require_shape(K, {3, 3}, "K");
  Camera c;
  for (int i = 0; i < 9; ++i) c.K[i] = K.data()[i];
  c.width = width;
  c.height = height;
  return c;
}

// The global thread pool, looked up per call: a fork()ed child gets a new one.
inline ThreadPool* pool() { return &ThreadPool::global(); }

}  // namespace pyutil
}  // namespace ov3d
