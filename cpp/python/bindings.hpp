// Registration functions of the ``ov3d_refine._core`` submodules (one file per module).
#pragma once

#include <pybind11/pybind11.h>

namespace ov3d {
void bind_common(pybind11::module_& m);       // _core (threads, LeafSets)
void bind_scene(pybind11::module_& m);        // _core.scene
}  // namespace ov3d
