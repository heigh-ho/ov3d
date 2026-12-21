#include <pybind11/pybind11.h>

#include "bindings.hpp"
#include "ov3d/common.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
  m.doc() = "C++ core of the ov3d open-vocabulary 3D segmentation pipeline";
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const ov3d::FileNotFound& e) {
      PyErr_SetString(PyExc_FileNotFoundError, e.what());
    } catch (const ov3d::IOError& e) {
      PyErr_SetString(PyExc_OSError, e.what());
    } catch (const ov3d::ValueError& e) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const ov3d::RuntimeError& e) {
      PyErr_SetString(PyExc_RuntimeError, e.what());
    }
  });
  ov3d::bind_common(m);
  ov3d::bind_scene(m);
}
