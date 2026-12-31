# hsk: CountSketch+SRHT streaming low-rank engine & certified Block Krylov solvers.
#
#   hsk::sdk               header-only C++17 SDK  (native/hybrid_sketch.hpp, needs Eigen >= 3.3)
#   hsk_native             nanobind Python module (native/bindings.cpp)
#   hsk_cuda               optional CUDA extension (split host/CUDA module, -DHSK_BUILD_CUDA=ON)
#   hsk_duckdb_extension   standalone DuckDB 2.0.x LTS extension via Stable C Extension API v1
#                          (native/hsk_duckdb_extension.cpp, -DHSK_BUILD_DUCKDB_EXTENSION=ON)
#
# ---------------------------------------------------------------------------------------
# A) Header-only SDK (default):
#      cmake -S . -B build && cmake --build build
#      target_link_libraries(my_app PRIVATE hsk::sdk)
#
# B) Standalone DuckDB C API v1 extension (no DuckDB source checkout needed):
#      cmake -S . -B build-ext -DCMAKE_BUILD_TYPE=Release -DHSK_BUILD_DUCKDB_EXTENSION=ON
#      cmake --build build-ext --config Release --target duckdb_hsk
#      -> build-ext/hsk.duckdb_extension
#      Load an unsigned local build with:   duckdb -unsigned   then   LOAD '/path/to/hsk.duckdb_extension';
#
# Eigen is taken from -DHSK_EIGEN_INCLUDE_DIR=<dir>, else find_package(Eigen3), else fetched
# (set -DHSK_FETCH_EIGEN=OFF to forbid network access).
cmake_minimum_required(VERSION 3.18)

set(TARGET_NAME hsk)
project(${TARGET_NAME} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(HSK_FETCH_EIGEN "Download Eigen 3.4.0 if it cannot be found" ON)
option(HSK_BUILD_DUCKDB_EXTENSION "Build standalone DuckDB C API v1 extension" OFF)
option(HSK_BUILD_PYTHON "Build the hsk_native Python module" OFF)
option(HSK_BUILD_TESTS "Build C++17 SDK unit tests" OFF)
set(HSK_EIGEN_INCLUDE_DIR "" CACHE PATH "Directory containing Eigen/Dense (skips find_package)")
set(HSK_DUCKDB_PLATFORM "" CACHE STRING "Override DuckDB platform string (e.g. linux_amd64, osx_arm64, windows_amd64)")

# ---------------------------------------------------------------------------------------
# Eigen (header-only)
# ---------------------------------------------------------------------------------------
if(HSK_EIGEN_INCLUDE_DIR)
  set(HSK_EIGEN_INCLUDE_DIRS "${HSK_EIGEN_INCLUDE_DIR}")
else()
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    get_target_property(HSK_EIGEN_INCLUDE_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  elseif(HSK_FETCH_EIGEN)
    include(FetchContent)
    FetchContent_Declare(hsk_eigen
      GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
      GIT_TAG        3.4.0
      GIT_SHALLOW    TRUE
      SOURCE_SUBDIR  hsk-header-only-no-cmake)   # populate only; do not add Eigen's own targets
    FetchContent_MakeAvailable(hsk_eigen)
    set(HSK_EIGEN_INCLUDE_DIRS "${hsk_eigen_SOURCE_DIR}")
  else()
    message(FATAL_ERROR "Eigen >= 3.3 not found. Install it, or pass -DHSK_EIGEN_INCLUDE_DIR=<dir>.")
  endif()
endif()
message(STATUS "hsk: Eigen include dirs: ${HSK_EIGEN_INCLUDE_DIRS}")

set(HSK_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/native")

# Flags shared by every hsk consumer. -fopenmp-simd enables '#pragma omp simd' (vectorized hot
# loops) without linking an OpenMP runtime or creating threads. Never pass -ffast-math or -fopenmp.
set(_HSK_GNU_LIKE "$<OR:$<CXX_COMPILER_ID:GNU,AppleClang>,$<AND:$<CXX_COMPILER_ID:Clang>,$<NOT:$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>>>>")
set(_HSK_CLANG_CL "$<AND:$<CXX_COMPILER_ID:Clang>,$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>>")
set(HSK_DEFINITIONS
  HSK_OMP_SIMD=1
  "$<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>"
  "$<${_HSK_CLANG_CL}:_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH>"
)
set(HSK_SIMD_FLAGS
  "$<${_HSK_GNU_LIKE}:-fopenmp-simd>"
  "$<${_HSK_CLANG_CL}:/clang:-fopenmp-simd>"
)
set(HSK_SAFE_FP_FLAGS
  "$<${_HSK_GNU_LIKE}:-fno-trapping-math>"
  "$<${_HSK_GNU_LIKE}:-fno-math-errno>"
  "$<${_HSK_CLANG_CL}:/clang:-fno-trapping-math>"
  "$<${_HSK_CLANG_CL}:/clang:-fno-math-errno>"
)

# ---------------------------------------------------------------------------------------
# Header-only SDK
# ---------------------------------------------------------------------------------------
add_library(hsk_sdk INTERFACE)
add_library(hsk::sdk ALIAS hsk_sdk)
target_include_directories(hsk_sdk INTERFACE "$<BUILD_INTERFACE:${HSK_NATIVE_DIR}>")
target_include_directories(hsk_sdk SYSTEM INTERFACE ${HSK_EIGEN_INCLUDE_DIRS})
target_compile_features(hsk_sdk INTERFACE cxx_std_17)
target_compile_definitions(hsk_sdk INTERFACE ${HSK_DEFINITIONS})
target_compile_options(hsk_sdk INTERFACE ${HSK_SIMD_FLAGS})

if(NOT HSK_BUILD_PYTHON)
  install(FILES "${HSK_NATIVE_DIR}/hybrid_sketch.hpp" "${HSK_NATIVE_DIR}/nystrom_cpu.hpp"
                "${HSK_NATIVE_DIR}/thread_pool.hpp" "${HSK_NATIVE_DIR}/hsk_result.h"
          DESTINATION include/hsk)
endif()

# ---------------------------------------------------------------------------------------
# Python module (scikit-build-core / cibuildwheel). Driven by pyproject.toml.
# ---------------------------------------------------------------------------------------
if(HSK_BUILD_PYTHON)
  find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(Threads REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _HSK_NB_RC)
  if(NOT _HSK_NB_RC EQUAL 0 OR NOT nanobind_ROOT)
    message(FATAL_ERROR "Failed to locate nanobind CMake directory via '${Python_EXECUTABLE} -m nanobind --cmake_dir'")
  endif()
  find_package(nanobind CONFIG REQUIRED)
  # Guard nanobind-static against MSVC STL version skew when compiling with clang-cl.
  add_compile_definitions("$<${_HSK_CLANG_CL}:_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH>")
  # NOMINSIZE is mandatory so Eigen compiles at full -O3 / /O2 (not -Os).
  nanobind_add_module(hsk_native NB_STATIC NOMINSIZE "${HSK_NATIVE_DIR}/bindings.cpp")
  target_link_libraries(hsk_native PRIVATE hsk::sdk Threads::Threads)
  target_compile_definitions(hsk_native PRIVATE EIGEN_MPL2_ONLY)
  target_compile_options(hsk_native PRIVATE ${HSK_SAFE_FP_FLAGS})
  install(TARGETS hsk_native LIBRARY DESTINATION hsk RUNTIME DESTINATION hsk)
endif()

# ---------------------------------------------------------------------------------------
# Optional CUDA extension `hsk_cuda` (native/cuda_bindings.cpp + native/hsk_cuda_kernels.cu).
# OFF by default: CPU builds, ci.yml and release wheels are unaffected.
#   CMAKE_ARGS="-DHSK_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75" pip install .
# ---------------------------------------------------------------------------------------
option(HSK_BUILD_CUDA "Build optional CUDA extension" OFF)
if(HSK_BUILD_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  if(NOT nanobind_FOUND)
    find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      OUTPUT_VARIABLE nanobind_ROOT)
    find_package(nanobind CONFIG REQUIRED)
  endif()
  nanobind_add_module(hsk_cuda NB_STATIC NOMINSIZE NB_DOMAIN hsk_cuda
    "${HSK_NATIVE_DIR}/cuda_bindings.cpp"
    "${HSK_NATIVE_DIR}/hsk_cuda_kernels.cu")
  target_include_directories(hsk_cuda PRIVATE "${HSK_NATIVE_DIR}")
  target_include_directories(hsk_cuda SYSTEM PRIVATE ${HSK_EIGEN_INCLUDE_DIRS})
  target_compile_definitions(hsk_cuda PRIVATE EIGEN_MPL2_ONLY)
  target_link_libraries(hsk_cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cusolver CUDA::cusparse)
  install(TARGETS hsk_cuda LIBRARY DESTINATION hsk RUNTIME DESTINATION hsk)
endif()

# ---------------------------------------------------------------------------------------
# C++17 SDK unit tests (ctest)
# ---------------------------------------------------------------------------------------
if(HSK_BUILD_TESTS)
  enable_testing()
  add_executable(test_hybrid_sketch "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_hybrid_sketch.cpp")
  target_link_libraries(test_hybrid_sketch PRIVATE hsk::sdk)
  target_compile_definitions(test_hybrid_sketch PRIVATE EIGEN_MPL2_ONLY)
  add_test(NAME test_hybrid_sketch COMMAND test_hybrid_sketch)
  add_executable(test_nystrom_cpu "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_nystrom_cpu.cpp")
  target_link_libraries(test_nystrom_cpu PRIVATE hsk::sdk)
  target_compile_definitions(test_nystrom_cpu PRIVATE EIGEN_MPL2_ONLY)
  add_test(NAME test_nystrom_cpu COMMAND test_nystrom_cpu)
  foreach(_HSK_TEST IN ITEMS test_hybrid_sketch test_nystrom_cpu)
    target_compile_options(${_HSK_TEST} PRIVATE ${HSK_SAFE_FP_FLAGS})
  endforeach()
endif()

# ---------------------------------------------------------------------------------------
# Standalone DuckDB 2.0.x LTS extension via Stable C Extension API v1 (`C_STRUCT`, `v1.2.0`)
# ---------------------------------------------------------------------------------------
if(HSK_BUILD_DUCKDB_EXTENSION)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  if(HSK_DUCKDB_PLATFORM)
    set(_HSK_DDB_PLATFORM "${HSK_DUCKDB_PLATFORM}")
  else()
    set(_HSK_RAW_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
      list(LENGTH CMAKE_OSX_ARCHITECTURES _HSK_OSX_ARCH_COUNT)
      if(_HSK_OSX_ARCH_COUNT EQUAL 1)
        set(_HSK_RAW_ARCH "${CMAKE_OSX_ARCHITECTURES}")
      else()
        message(FATAL_ERROR "DuckDB extensions require a single target architecture; pass -DCMAKE_OSX_ARCHITECTURES=arm64 or x86_64, or set -DHSK_DUCKDB_PLATFORM=<platform>.")
      endif()
    elseif(WIN32 AND CMAKE_GENERATOR_PLATFORM)
      set(_HSK_RAW_ARCH "${CMAKE_GENERATOR_PLATFORM}")
    endif()

    string(TOLOWER "${_HSK_RAW_ARCH}" _HSK_RAW_ARCH_LOWER)
    if(_HSK_RAW_ARCH_LOWER MATCHES "^(arm64|aarch64)$")
      set(_HSK_ARCH "arm64")
    elseif(_HSK_RAW_ARCH_LOWER MATCHES "^(x86_64|amd64|x64)$")
      set(_HSK_ARCH "amd64")
    else()
      message(FATAL_ERROR "Unsupported architecture '${_HSK_RAW_ARCH}' for DuckDB extension; pass -DHSK_DUCKDB_PLATFORM=<platform>.")
    endif()

    if(APPLE)
      set(_HSK_DDB_PLATFORM "osx_${_HSK_ARCH}")
    elseif(WIN32)
      set(_HSK_DDB_PLATFORM "windows_${_HSK_ARCH}")
    elseif(UNIX)
      set(_HSK_DDB_PLATFORM "linux_${_HSK_ARCH}")
    else()
      message(FATAL_ERROR "Unsupported OS '${CMAKE_SYSTEM_NAME}' for DuckDB extension; pass -DHSK_DUCKDB_PLATFORM=<platform>.")
    endif()
  endif()
  message(STATUS "hsk: DuckDB C API v1 extension target platform: ${_HSK_DDB_PLATFORM}")

  add_library(hsk_duckdb_extension SHARED "${HSK_NATIVE_DIR}/hsk_duckdb_extension.cpp")
  target_link_libraries(hsk_duckdb_extension PRIVATE hsk::sdk)
  target_include_directories(hsk_duckdb_extension PRIVATE
    "${HSK_NATIVE_DIR}"
    "${HSK_NATIVE_DIR}/duckdb_c_api")

  # DuckDB owns the worker thread pool: Eigen must not spawn OpenMP threads or link libgomp.
  target_compile_definitions(hsk_duckdb_extension PRIVATE
    DUCKDB_EXTENSION_NAME=hsk
    DUCKDB_API_EXCLUDE_FUNCTIONS
    EIGEN_DONT_PARALLELIZE
    EIGEN_MPL2_ONLY)

  target_compile_options(hsk_duckdb_extension PRIVATE
    ${HSK_SAFE_FP_FLAGS}
    "$<$<AND:$<NOT:$<BOOL:${WIN32}>>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-fvisibility=hidden>"
    "$<$<AND:$<NOT:$<BOOL:${WIN32}>>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-fvisibility-inlines-hidden>")

  set_target_properties(hsk_duckdb_extension PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME "hsk_duckdb_raw")

  set(HSK_DUCKDB_EXTENSION_OUTPUT "${CMAKE_BINARY_DIR}/hsk.duckdb_extension")
  add_custom_command(TARGET hsk_duckdb_extension POST_BUILD
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/append_extension_metadata.py"
            -l "$<TARGET_FILE:hsk_duckdb_extension>"
            -n hsk
            -p "${_HSK_DDB_PLATFORM}"
            -dv v1.2.0
            -ev v0.3.1
            --abi-type C_STRUCT
            -o "${HSK_DUCKDB_EXTENSION_OUTPUT}"
    BYPRODUCTS "${HSK_DUCKDB_EXTENSION_OUTPUT}"
    COMMENT "Appending DuckDB C_STRUCT (v1.2.0) metadata footer -> ${HSK_DUCKDB_EXTENSION_OUTPUT}"
    VERBATIM)

  add_custom_target(duckdb_hsk DEPENDS hsk_duckdb_extension)
endif()
