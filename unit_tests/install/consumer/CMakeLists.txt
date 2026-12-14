# -----------------------------------------------------------------------------
# consumer/CMakeLists.txt
#
# Dummy downstream project used by the install smoke test. It uses find_package(IPPL) exactly the
# way any external consumer would, builds a small app against IPPL::ippl, and dumps the resolved
# package/library locations into the consumer build dir where InstallSmokeTest.cmake verifies them.
# -----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.26)

project(IPPLConsumer LANGUAGES C CXX)

find_package(IPPL REQUIRED CONFIG)

add_executable(consumer_app main.cpp)
target_link_libraries(consumer_app PRIVATE IPPL::ippl)

# ---- verification data consumed by InstallSmokeTest.cmake ---------------------
# Resolved package dirs, recorded at configure time. Heffte_DIR is only set when IPPL used an
# external Heffte package; empty otherwise (source-built Heffte comes through IPPLTargets, not
# through its own package).
file(WRITE "${CMAKE_BINARY_DIR}/consumer_info.cmake"
     "set(IPPL_DIR \"${IPPL_DIR}\")\n" "set(Kokkos_DIR \"${Kokkos_DIR}\")\n"
     "set(Kokkos_VERSION \"${Kokkos_VERSION}\")\n" "set(Heffte_DIR \"${Heffte_DIR}\")\n")

# Actual library files behind the imported targets, recorded at generate time so that generator
# expressions are evaluated.
set(_targets_content
    "set(IPPL_LIB \"$<TARGET_FILE:IPPL::ippl>\")\nset(KOKKOS_INCLUDES \"$<TARGET_PROPERTY:Kokkos::kokkos,INTERFACE_INCLUDE_DIRECTORIES>\")\n"
)
if(TARGET Heffte::Heffte)
  # External Heffte package found via IPPLConfig's find_dependency.
  string(APPEND _targets_content "set(HEFFTE_LIB \"$<TARGET_FILE:Heffte::Heffte>\")\n")
elseif(TARGET IPPL::Heffte)
  # Source-built Heffte, exported as part of the IPPL target set.
  string(APPEND _targets_content "set(HEFFTE_LIB \"$<TARGET_FILE:IPPL::Heffte>\")\n")
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/consumer_targets.cmake" CONTENT "${_targets_content}")
