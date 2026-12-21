cmake_minimum_required(VERSION 3.18)
project(ov3d_core LANGUAGES CXX)

# C++ core of the ov3d pipeline, built as the Python extension module ``ov3d_refine._core``.
#
#   cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build/cpp -j
#
# The module is written to src/ov3d_refine/ (override with -DOV3D_OUTPUT_DIR=...).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(OV3D_NATIVE "Tune for the build machine (-march=native)" ON)
set(OV3D_SANITIZE OFF CACHE STRING
    "Sanitizers (debugging only): OFF, ON (= address,undefined) or a -fsanitize= list such as thread")
set(OV3D_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/ov3d_refine" CACHE PATH "Where to write the _core module")

if(OV3D_SANITIZE)
  string(TOUPPER "${OV3D_SANITIZE}" _sanitize)
  if(_sanitize MATCHES "^(ON|YES|Y|TRUE|1)$")
    set(OV3D_SANITIZERS address,undefined)
  else()
    set(OV3D_SANITIZERS "${OV3D_SANITIZE}")
  endif()
  # Sanitizer runtimes often ship separately from the compiler (e.g. libasan for a system GCC): check
  # here instead of failing at the final link. The test program links with the module's linker flags.
  include(CheckCXXSourceCompiles)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
  separate_arguments(CMAKE_REQUIRED_LINK_OPTIONS UNIX_COMMAND
                     "${CMAKE_MODULE_LINKER_FLAGS} ${CMAKE_MODULE_LINKER_FLAGS_${_config}}")
  set(CMAKE_REQUIRED_FLAGS "-fsanitize=${OV3D_SANITIZERS}")
  unset(OV3D_SANITIZERS_LINK CACHE)
  check_cxx_source_compiles("int main() { return 0; }" OV3D_SANITIZERS_LINK)
  unset(CMAKE_REQUIRED_FLAGS)
  unset(CMAKE_REQUIRED_LINK_OPTIONS)
  if(NOT OV3D_SANITIZERS_LINK)
    message(FATAL_ERROR "OV3D_SANITIZE: ${CMAKE_CXX_COMPILER} cannot build a program with "
            "-fsanitize=${OV3D_SANITIZERS} (unsupported combination, or the sanitizer runtime libraries are not "
            "installed); install the runtimes or use a compiler that has them in a new build directory "
            "(-DCMAKE_CXX_COMPILER=...)")
  endif()
endif()

if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{CONDA_PREFIX}")
endif()

find_package(Python 3.13 EXACT REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT pybind11_DIR)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

# Prefer static libpng/zlib so the module does not depend on (or clash with) other copies
# loaded into the Python process, e.g. the ones bundled with opencv-python.
find_library(OV3D_PNG_LIB NAMES libpng16.a libpng.a png16 png)
find_library(OV3D_ZLIB_LIB NAMES libz.a z)
find_path(OV3D_PNG_INCLUDE png.h)
# The depth PNG fast path calls zlib itself (png.h does not include zlib.h): its header next to the library first.
get_filename_component(OV3D_ZLIB_PREFIX "${OV3D_ZLIB_LIB}" DIRECTORY)
find_path(OV3D_ZLIB_INCLUDE zlib.h HINTS "${OV3D_ZLIB_PREFIX}/../include")
# EXISTS, not just "found": a path given on the command line or cached by an earlier configure (e.g. in a
# conda environment since removed) is not searched again, and would only fail when the module is linked.
if(NOT EXISTS "${OV3D_PNG_LIB}" OR NOT EXISTS "${OV3D_ZLIB_LIB}" OR NOT EXISTS "${OV3D_PNG_INCLUDE}/png.h"
   OR NOT EXISTS "${OV3D_ZLIB_INCLUDE}/zlib.h")
  message(FATAL_ERROR "libpng and zlib are required (OV3D_PNG_LIB=${OV3D_PNG_LIB}, "
          "OV3D_PNG_INCLUDE=${OV3D_PNG_INCLUDE}, OV3D_ZLIB_LIB=${OV3D_ZLIB_LIB}, "
          "OV3D_ZLIB_INCLUDE=${OV3D_ZLIB_INCLUDE}): conda install -c conda-forge "
          "libpng zlib, install the system's libpng/zlib development packages, or add their prefix to "
          "CMAKE_PREFIX_PATH. Paths that do not exist (given with -D or cached) must be corrected or removed "
          "from the cache (cmake -U 'OV3D_*_LIB' -U 'OV3D_*_INCLUDE').")
endif()
message(STATUS "ov3d: libpng ${OV3D_PNG_LIB}, zlib ${OV3D_ZLIB_LIB}")

# Floating-point policy (deterministic results): GCC's default -ffp-contract=fast fuses a*b+c into an FMA
# wherever the target has one (-march=native) and the optimiser chooses to, so vectorised and scalar code
# paths of one expression, and OV3D_NATIVE=ON/OFF builds, could round differently. -fno-fast-math keeps IEEE
# semantics (no reassociation, NaN comparisons); -fno-math-errno only lets sqrt inline.
set(OV3D_FP_FLAGS -ffp-contract=off -fno-fast-math -fno-math-errno)
set(OV3D_WARN_FLAGS -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare)

# Every source under src/; every binding under python/ (module.cpp registers each submodule).
file(GLOB_RECURSE OV3D_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
file(GLOB OV3D_BINDINGS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/*.cpp")
add_library(ov3d_core STATIC ${OV3D_SOURCES})
target_include_directories(ov3d_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(ov3d_core SYSTEM PRIVATE "${OV3D_PNG_INCLUDE}" "${OV3D_ZLIB_INCLUDE}")
target_compile_options(ov3d_core PRIVATE ${OV3D_FP_FLAGS} ${OV3D_WARN_FLAGS})
target_link_libraries(ov3d_core PUBLIC Threads::Threads ${OV3D_PNG_LIB} ${OV3D_ZLIB_LIB})
if(OV3D_NATIVE)
  target_compile_options(ov3d_core PRIVATE -march=native)
endif()

pybind11_add_module(_core ${OV3D_BINDINGS})
target_link_libraries(_core PRIVATE ov3d_core)
target_compile_options(_core PRIVATE ${OV3D_FP_FLAGS} ${OV3D_WARN_FLAGS})
target_link_options(_core PRIVATE "-Wl,--exclude-libs,ALL")
if(OV3D_NATIVE)
  target_compile_options(_core PRIVATE -march=native)
endif()
if(OV3D_SANITIZE)
  foreach(t ov3d_core _core)
    target_compile_options(${t} PRIVATE -fsanitize=${OV3D_SANITIZERS} -fno-omit-frame-pointer)
    target_link_options(${t} PRIVATE -fsanitize=${OV3D_SANITIZERS})
  endforeach()
endif()
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${OV3D_OUTPUT_DIR}")
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${CFG} "${OV3D_OUTPUT_DIR}")
endforeach()
