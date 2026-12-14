# -----------------------------------------------------------------------------
# unit_tests/install/CMakeLists.txt
#
# Downstream-consumer smoke test for the exported IPPL CMake package:
#
# 1. builds the `ippl` target in the current build tree
# 2. installs it into a throwaway staging prefix (cmake --install --prefix)
# 3. configures + builds a dummy consumer project that uses find_package(IPPL) against that install
#    tree
# 4. verifies the consumer resolves the same dependency packages as the parent build (e.g. the Kokkos
#    that IPPL built or used), and never a system-installed or otherwise unrelated copy
# 5. runs the consumer app under mpiexec
#
# The test is self-contained: no network access, no modification of the parent build tree (the
# staging prefix lives in this directory's binary dir).
#
# CSCS CI note: the build stage runs on a uenv-mounted runner while tests may run on a bare-metal
# stage launched via slurm, so tool paths from the build tree's cache can be dead at test time. In
# particular the driver must NOT be invoked through ${CMAKE_COMMAND}: that bakes the configure-time
# absolute cmake path into CTestTestfile, and the test stage then fails with "Could not find
# executable /user-environment/.../bin/cmake" (the failure mode OPALX PR #707 hit). A plain `cmake`
# name is resolved by ctest from PATH at run time: where build and test stages share an environment
# it is the same executable, and where they differ the test stage's own cmake is used.
#
# The driver (InstallSmokeTest.cmake) likewise resolves its tools at test-run time and treats the
# parent build step as opportunistic when artifacts already exist. Only the four path arguments
# below are passed; nothing environment-dependent is baked in here.
#
# Registered as ctest test 'install_consumer_smoke' (label: install).
# -----------------------------------------------------------------------------
set(IPPL_INSTALL_SMOKE_STAGE "${CMAKE_CURRENT_BINARY_DIR}/smoke")

add_test(
  NAME install_consumer_smoke
  COMMAND
    cmake #
    -DIPPL_SOURCE_DIR=${PROJECT_SOURCE_DIR} #
    -DIPPL_BINARY_DIR=${PROJECT_BINARY_DIR} #
    -DIPPL_CONSUMER_SRC=${CMAKE_CURRENT_SOURCE_DIR}/consumer #
    -DIPPL_TEST_STAGE=${IPPL_INSTALL_SMOKE_STAGE} #
    -P ${CMAKE_CURRENT_SOURCE_DIR}/InstallSmokeTest.cmake)

set_tests_properties(
  install_consumer_smoke
  PROPERTIES TIMEOUT
             3600
             RUN_SERIAL
             TRUE
             LABELS
             "unit;install"
             ENVIRONMENT
             "OMP_NUM_THREADS=1")
