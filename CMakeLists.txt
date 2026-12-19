cmake_minimum_required(VERSION 3.26)

project(hgsse LANGUAGES CXX VERSION 0.1.0)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(HGSSE_CUDA "AUTO" CACHE STRING "Build the CUDA backend: AUTO | ON | OFF")
set_property(CACHE HGSSE_CUDA PROPERTY STRINGS AUTO ON OFF)
option(HGSSE_NATIVE "Compile with -march=native" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # core is linked into a shared Python module

# Host-only optimisation flags. Wrapped in COMPILE_LANGUAGE:CXX so they are never
# handed to nvcc directly (nvcc would need -Xcompiler).
set(HGSSE_CXX_FLAGS "$<$<CONFIG:Release,RelWithDebInfo>:-O3>")
if(HGSSE_NATIVE)
  list(APPEND HGSSE_CXX_FLAGS -march=native)
endif()
list(APPEND HGSSE_CXX_FLAGS -Wall -Wextra)

# ---------------------------------------------------------------------------
# CUDA detection
# ---------------------------------------------------------------------------
set(HGSSE_WITH_CUDA OFF)
if(HGSSE_CUDA STREQUAL "ON" OR HGSSE_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4070 (Ada); override on the command line
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(HGSSE_WITH_CUDA ON)
  elseif(HGSSE_CUDA STREQUAL "ON")
    message(FATAL_ERROR "HGSSE_CUDA=ON but no working CUDA compiler was found "
                        "(set CUDACXX=/path/to/nvcc)")
  endif()
elseif(NOT HGSSE_CUDA STREQUAL "OFF")
  message(FATAL_ERROR "HGSSE_CUDA must be AUTO, ON or OFF (got '${HGSSE_CUDA}')")
endif()
message(STATUS "HGSSE: CUDA backend ${HGSSE_WITH_CUDA}")

find_package(OpenMP REQUIRED COMPONENTS CXX)

# ---------------------------------------------------------------------------
# Core CPU library (no Python dependency)
# ---------------------------------------------------------------------------
# Add new core translation units here (topology.cpp, stats.cpp, scan_cpu.cpp, ...).
add_library(hgsse_core STATIC
  src/core/bitmatrix.cpp
  src/core/topology.cpp
  src/core/stats.cpp
  src/core/scan_cpu.cpp
  src/core/strata.cpp
  src/core/complete_case.cpp
  src/core/tarone.cpp
)
target_include_directories(hgsse_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(hgsse_core PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${HGSSE_CXX_FLAGS}>")
target_link_libraries(hgsse_core PUBLIC OpenMP::OpenMP_CXX)

# ---------------------------------------------------------------------------
# CUDA backend (src/cuda/): kernels (.cu, C++17) + host orchestration (.cpp, C++20,
# OpenMP), linked into _core. The runtime is linked statically (no libcudart lookup
# at import time). Device code is not built with fast-math: the screen's error bounds
# and the bit-identical coinfo / parity values rely on IEEE operations.
# ---------------------------------------------------------------------------
if(HGSSE_WITH_CUDA)
  add_library(hgsse_cuda STATIC
    src/cuda/kernels.cu
    src/cuda/kernels_strata.cu
    src/cuda/scan_cuda.cpp
  )
  set_target_properties(hgsse_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(hgsse_cuda PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${HGSSE_CXX_FLAGS}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>")
  target_link_libraries(hgsse_cuda PUBLIC hgsse_core CUDA::cudart_static)
endif()

# ---------------------------------------------------------------------------
# Python extension hgsse._core (nanobind)
# ---------------------------------------------------------------------------
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT
  COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC
  src/bindings/module.cpp
)
target_compile_options(_core PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${HGSSE_CXX_FLAGS}>")
target_link_libraries(_core PRIVATE hgsse_core)
if(HGSSE_WITH_CUDA)
  target_compile_definitions(_core PRIVATE HGSSE_HAS_CUDA=1)
  target_link_libraries(_core PRIVATE hgsse_cuda)
else()
  target_compile_definitions(_core PRIVATE HGSSE_HAS_CUDA=0)
endif()

# Used by scikit-build-core (pip install .); scripts/build.sh copies the module instead.
install(TARGETS _core LIBRARY DESTINATION hgsse)
