# -----------------------------------------------------------------------------
# test/particle/CMakeLists.txt
#
# Integration tests and benchmarks related to the Particle system in IPPL.
# -----------------------------------------------------------------------------

file(RELATIVE_PATH _relPath "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
message(STATUS "🔧 Adding Particle integration tests from: ${_relPath}")

add_ippl_integration_test(TestScatter LABELS integration particle)
add_ippl_integration_test(TestGather LABELS integration particle)
add_ippl_integration_test(TestTruncatedGreenParticleInteraction LABELS integration interaction
                          particle)
add_ippl_integration_test(TestP3MPairKernels LABELS integration interaction particle)
if(IPPL_ENABLE_OPENPMD)
  add_ippl_integration_test(TestScatterOpenPMD LABELS integration io particle openpmd)
endif()

add_ippl_integration_test(
  PICnd
  LABELS
  integration
  particle
  ARGS
  128
  128
  128
  10000
  10
  --info
  10)

add_ippl_integration_test(
  benchmarkParticleUpdate
  LABELS
  integration
  particle
  ARGS
  128
  128
  128
  10000
  10
  --info
  10)

add_ippl_integration_test(
  benchmarkParticleUpdateScaling
  LABELS
  integration
  particle
  ARGS
  128
  128
  128
  10000
  10
  --info
  10)

add_ippl_integration_test(
  benchmarkLargeMessageMigration
  LABELS
  integration
  particle
  ARGS
  --particles-per-rank
  100000
  --repeats
  2)
