# ------------------------------------------------------------------------------
# CMake version requirement
# ------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.26)

# ------------------------------------------------------------------------------
# Policies - use the latest of everything
# ------------------------------------------------------------------------------
cmake_policy(VERSION ${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION})

# Disable c++20 module scanning until we have better support for it this seems to cause some
# problems when using gcc@14
if(POLICY CMP0155)
  cmake_policy(SET CMP0155 OLD)
endif()

# ------------------------------------------------------------------------------
# Project declaration and version
# ------------------------------------------------------------------------------
project(IPPL VERSION 3.6.0 LANGUAGES CXX)

# ------------------------------------------------------------------------------
# Hermetic runtime resolution for locally built (FetchContent) libraries
#
# We build and link against libraries fetched into the build tree (Kokkos, Heffte, openPMD, H5hut,
# adios2, hdf5, ...).  With modern default linking those dependencies are recorded as DT_RUNPATH,
# which the dynamic loader searches AFTER LD_LIBRARY_PATH -- so a same-named (typically older)
# library from a uenv/spack view or the system would silently be loaded instead of the one the code
# was compiled against, causing ABI breakage. Old-style DT_RPATH is searched BEFORE LD_LIBRARY_PATH,
# so force it globally and give every installed artifact an $ORIGIN-based RPATH: the libraries we
# build always win, in the build tree and after install.
#
# Apple's ld has no --disable-new-dtags. There, installed artifacts get the equivalent
# @loader_path-based RPATH, which keeps the install relocatable, but DYLD_LIBRARY_PATH still takes
# precedence over it.
# ------------------------------------------------------------------------------
include(GNUInstallDirs)
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@loader_path" "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
else()
  if(NOT CMAKE_EXE_LINKER_FLAGS MATCHES "disable-new-dtags")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--disable-new-dtags")
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " -Wl,--disable-new-dtags")
  endif()
  set(CMAKE_INSTALL_RPATH "$ORIGIN" "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  list(REMOVE_ITEM CMAKE_INSTALL_RPATH "")
endif()

# ------------------------------------------------------------------------------
# Module path, setup before including any cmake modules
# ------------------------------------------------------------------------------
list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake" "${PROJECT_SOURCE_DIR}/CMakeModules")

# ------------------------------------------------------------------------------
# Project setup
# ------------------------------------------------------------------------------
include(ProjectSetup)

# ------------------------------------------------------------------------------
# Primary IPPL options
# ------------------------------------------------------------------------------
set(IPPL_PLATFORMS "SERIAL" CACHE STRING "Platforms to build IPPL for")
option(BUILD_SHARED_LIBS "Build IPPL as a shared library" OFF)
option(IPPL_ENABLE_UNIT_TESTS "Enable unit tests using GoogleTest" OFF)
option(IPPL_ENABLE_KOKKOS_KERNELS "Enable Kokkos Kernels linear algebra support" OFF)
option(IPPL_ENABLE_FFT "Enable FFT support" OFF)
option(IPPL_ENABLE_CUFFTMP "Enable NVIDIA cuFFTMp FFT backend" OFF)
option(IPPL_ENABLE_FINUFFT "Enable FINUFFT NUFFT backend" OFF)
option(IPPL_ENABLE_CUFINUFFT "Enable CUDA cuFINUFFT NUFFT backend" OFF)
option(IPPL_FINUFFT_USE_DUCC0 "Use FINUFFT's bundled DUCC0 FFT backend" ON)
option(IPPL_ENABLE_SOLVERS "Enable IPPL solvers" OFF)
option(IPPL_ENABLE_ALPINE "Enable building the Alpine module" OFF)
option(IPPL_ENABLE_ESPIF "Enable building the Electrostatic PIF module" OFF)
option(IPPL_ENABLE_COLLISIONS "Enable building the Collisions module" OFF)
option(IPPL_ENABLE_COSMOLOGY "Enable building the Cosmology module" OFF)
option(IPPL_ENABLE_FEL "Enable building the FEL module" OFF)
option(IPPL_ENABLE_TESTS "Build integration tests in test/ directory" OFF)
option(IPPL_ENABLE_COVERAGE "Enable code coverage" OFF)
option(IPPL_ENABLE_NSYS_PROFILER "Enable Nvidia Nsys Profiler" OFF)
option(IPPL_ENABLE_SANITIZER "Enable sanitizer(s)" OFF)
option(IPPL_USE_ALTERNATIVE_VARIANT
       "Use modified variant implementation (required for CUDA 12.2 + GCC 12.3.0)" OFF)
option(IPPL_USE_STANDARD_FOLDERS "Put all generated binaries in bin/lib folders" OFF)
option(IPPL_MARK_FAILING_TESTS
       "Prefix names of tests that are known to fail with 'known_fail' for filtering with ctest"
       OFF)
option(IPPL_ENABLE_SCRIPTS "Generate job script templates for some benchmarks/tests" OFF)
option(IPPL_ENABLE_BENCHMARK "Enable Google Benchmark-based benchmarks" OFF)

option(IPPL_ENABLE_CATALYST "Enable ParaView Catalyst" OFF)
option(IPPL_ENABLE_H5HUT "Enable H5hut particle and field I/O" OFF)
option(IPPL_ENABLE_OPENPMD "Enable openPMD particle and field I/O" OFF)
set(IPPL_OPENPMD_BACKENDS "HDF5" CACHE STRING "openPMD backends: HDF5;ADIOS2")
set(Catalyst_DIR
    ""
    CACHE
      PATH
      "Catalyst cmake package directory or install prefix (catalyst_DIR and CATALYST_DIR also accepted)"
)
set(Catalyst_VERSION "" CACHE STRING "Catalyst version or git.<tag/branch/sha> (default 2.1.0)")
# "Build IPPL as a shared library (ON) or static library (OFF)" OFF) if(IPPL_DYL)
# set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE) message(WARNING "IPPL_DYL is deprecated; use
# -DBUILD_SHARED_LIBS=ON instead.") endif()

# ------------------------------------------------------------------------------
# Setup Output directories
# ------------------------------------------------------------------------------
if(IPPL_USE_STANDARD_FOLDERS)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
      CACHE PATH "Single Directory for all Executables.")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/lib
      CACHE PATH "Single Directory for all Libraries")
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/lib
      CACHE PATH "Single Directory for all static libraries.")
else()
  unset(CMAKE_RUNTIME_OUTPUT_DIRECTORY CACHE)
  unset(CMAKE_LIBRARY_OUTPUT_DIRECTORY CACHE)
  unset(CMAKE_ARCHIVE_OUTPUT_DIRECTORY CACHE)
endif()

# ------------------------------------------------------------------------------
# cmake modules
# ------------------------------------------------------------------------------
# cmake supplied modules
include(GNUInstallDirs)
include(FetchContent)
include(CMakePackageConfigHelpers)
include(ExternalProject)
include(CTest)

# custom modules
include(Messages)
include(CompilerOptions)
include(Platforms)
include(Dependencies)
include(AutoTunePresets)
ippl_configure_autotune_presets()
include(FailingTests)

# ------------------------------------------------------------------------------
# Deprecated vars
# ------------------------------------------------------------------------------
if(DEFINED USE_ALTERNATIVE_VARIANT)
  colour_message(
    WARNING ${Red}
    "USE_ALTERNATIVE_VARIANT is deprecated. Please set IPPL_USE_ALTERNATIVE_VARIANT instead.")
  set(IPPL_USE_ALTERNATIVE_VARIANT ${USE_ALTERNATIVE_VARIANT} CACHE BOOL "" FORCE)
endif()

# ------------------------------------------------------------------------------
# Define sources for project
# ------------------------------------------------------------------------------
add_subdirectory(src)

# ------------------------------------------------------------------------------
# Include testing related material (BUILD_TESTING is defined in CTest module)
# ------------------------------------------------------------------------------
if(IPPL_ENABLE_UNIT_TESTS OR IPPL_ENABLE_TESTS)
  set(BUILD_TESTING ON CACHE BOOL "" FORCE)
endif()

if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  if(IPPL_ENABLE_UNIT_TESTS)
    add_subdirectory(unit_tests)
  endif()
  if(IPPL_ENABLE_TESTS)
    add_subdirectory(test)
  endif()
endif()

# ------------------------------------------------------------------------------
# Include optional source directories
# ------------------------------------------------------------------------------

add_subdirectory(demos)

if(IPPL_ENABLE_SCRIPTS)
  add_subdirectory(scripts)
endif()

if(IPPL_ENABLE_BENCHMARK)
  add_subdirectory(benchmarks)
endif()
