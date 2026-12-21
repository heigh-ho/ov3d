"""Build the C++ core (``ov3d_refine._core``) with CMake during ``pip install``.

Project metadata lives in pyproject.toml. Environment variables: ``OV3D_BUILD_TYPE`` (CMake build type,
default Release), ``OV3D_NATIVE=0`` (no ``-march=native``) and ``CMAKE_BUILD_PARALLEL_LEVEL`` (build jobs).
pip builds use their own CMake directory, ``build/pip-<python tag>``; for development builds run CMake
directly, which writes the module into src/ov3d_refine:

    cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build/cpp -j
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: Path):
        # ``depends`` (paths relative to the project root) puts the C++ sources into source distributions.
        files = [source_dir / "CMakeLists.txt"]
        for pattern in ("include/**/*.hpp", "src/**/*.[ch]pp", "python/**/*.[ch]pp"):
            files.extend(sorted(source_dir.glob(pattern)))
        super().__init__(name, sources=[], depends=[path.relative_to(ROOT).as_posix() for path in files])
        self.source_dir = str(source_dir)


class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        output_dir = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        # Not build/cpp: the development build there writes the module into src/ov3d_refine, while this one
        # caches pip's temporary output and pybind11 paths.
        build_dir = ROOT / "build" / f"pip-{sys.implementation.cache_tag}"
        config = os.environ.get("OV3D_BUILD_TYPE", "Release")
        native = "OFF" if os.environ.get("OV3D_NATIVE", "1") == "0" else "ON"  # always passed: the cache persists
        configure = ["cmake", "-S", ext.source_dir, "-B", str(build_dir), f"-DCMAKE_BUILD_TYPE={config}",
                     f"-DPython_EXECUTABLE={sys.executable}", f"-DOV3D_OUTPUT_DIR={output_dir}",
                     f"-DOV3D_NATIVE={native}"]
        import pybind11
        configure.append(f"-Dpybind11_DIR={pybind11.get_cmake_dir()}")
        subprocess.run(configure, check=True)
        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1))
        subprocess.run(["cmake", "--build", str(build_dir), "-j", jobs], check=True)


setup(ext_modules=[CMakeExtension("ov3d_refine._core", ROOT / "cpp")], cmdclass={"build_ext": CMakeBuild})
