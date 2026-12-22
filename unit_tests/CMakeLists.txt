# -----------------------------------------------------------------------------
# unit_test/CMakeLists.txt
#
# Configures and adds unit tests. This file assumes IPPL_ENABLE_UNIT_TESTS is ON.
# -----------------------------------------------------------------------------

include(AddIpplTest)
include(GoogleTest)

if(NOT IPPL_ENABLE_FFT)
  message(
    FATAL_ERROR
      "Unit tests require IPPL_ENABLE_FFT to be ON. Please configure with -DIPPL_ENABLE_FFT=ON.")
endif()

if(NOT TARGET GTest::gtest)
  message(FATAL_ERROR "❌ GoogleTest not found. Check Dependencies.cmake.")
endif()

if(NOT TARGET ippl_test_support)
  add_library(ippl_test_support INTERFACE)
  target_include_directories(ippl_test_support
                             INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
  add_library(ippl::test_support ALIAS ippl_test_support)
endif()

add_subdirectory(BareField)
add_subdirectory(Communicate)
add_subdirectory(FEM)
add_subdirectory(Nodes1D)
add_subdirectory(Interpolation)
add_subdirectory(FFT)
add_subdirectory(Field)
add_subdirectory(Meshes)
add_subdirectory(Particle)
add_subdirectory(PIC)
add_subdirectory(Utility)
if(IPPL_ENABLE_CATALYST OR IPPL_ENABLE_OPENPMD OR IPPL_ENABLE_H5HUT)
  add_subdirectory(Stream)
endif()
if(IPPL_ENABLE_KOKKOS_KERNELS)
  add_subdirectory(KokkosKernels)
endif()
