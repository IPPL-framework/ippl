cmake_minimum_required(VERSION 3.20)

set(DASHBOARD_PROJECT "IPPL")

if(NOT DEFINED BUILD_TYPE)
  set(BUILD_TYPE Debug)
endif()

if(NOT DEFINED BUILD_DIR)
  message(FATAL_ERROR "BUILD_DIR must be defined")
endif()

if(NOT DEFINED CTEST_BUILD_NAME)
  message(FATAL_ERROR "CTEST_BUILD_NAME must be defined")
endif()

# --- CDash metadata must match build ---
set(CTEST_SITE "${CTEST_SITE}")
set(CTEST_BUILD_CONFIGURATION ${BUILD_TYPE})
set(CTEST_BUILD_NAME "${CTEST_BUILD_NAME}")

set(_ci_project_dir "$ENV{CI_PROJECT_DIR}")
set(CTEST_SOURCE_DIRECTORY "${_ci_project_dir}")
set(CTEST_BINARY_DIRECTORY "${BUILD_DIR}")
set(CTEST_CMAKE_GENERATOR "Ninja")
set(CTEST_GROUP "Experimental")

# --- append to the existing dashboard entry ---
ctest_start(Experimental GROUP "${CTEST_GROUP}" APPEND)

# --- run tests : we use srun and already control parallelism ---
# CSCS CI note: a bare-metal test stage without cmake cannot run the 'install_consumer_smoke' test
# (label 'install'; see unit_tests/install/). OPALX PR #707 excluded that label on such stages. Set
# CTEST_EXCLUDE_LABELS in the pipeline job when the test environment has no cmake; leave unset where
# the uenv (loaded via slurm) provides one.
set(_ctest_test_args PARALLEL_LEVEL 1 RETURN_VALUE test_result)
if(DEFINED CTEST_EXCLUDE_LABELS AND NOT "${CTEST_EXCLUDE_LABELS}" STREQUAL "")
  list(APPEND _ctest_test_args EXCLUDE_LABEL "${CTEST_EXCLUDE_LABELS}")
endif()
ctest_test(${_ctest_test_args})

# --- submit test results ---
ctest_submit()

# --- fail if any test failed ---
if(test_result)
  message(FATAL_ERROR "CTest reported test failures")
endif()

string(ASCII 27 ESC)
set(BLUE "${ESC}[34m")
set(RESET "${ESC}[0m")
message("${BLUE}# ---------------------------------${RESET}")
message("${BLUE}To view ALL configure/build/test results and error logs visit: ${RESET}")
message("${BLUE}https://my.cdash.org/index.php?project=${DASHBOARD_PROJECT}${RESET}")
message("${BLUE}For this PR visit: ${RESET}")
message(
  "${BLUE}https://my.cdash.org/index.php?project=${DASHBOARD_PROJECT}&filtercount=1&showfilters=1&field1=buildname&compare1=63&value1=${CDASH_LABEL}${RESET}"
)
message("${BLUE}# ---------------------------------${RESET}")
