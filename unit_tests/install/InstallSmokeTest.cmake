# -----------------------------------------------------------------------------
# InstallSmokeTest.cmake
#
# Driver for the IPPL install / downstream-consumer smoke test. Invoked from
# unit_tests/install/CMakeLists.txt as
#
# cmake -DIPPL_SOURCE_DIR=<src> -DIPPL_BINARY_DIR=<build> \ -DIPPL_CONSUMER_SRC=<dir>
# -DIPPL_TEST_STAGE=<dir> \ [-DIPPL_CONSUMER_CXX_COMPILER=<path>] \
# [-DIPPL_CONSUMER_CXX_FLAGS=<flags>] \ [-DIPPL_CONSUMER_EXE_LINKER_FLAGS=<flags>] \ -P
# InstallSmokeTest.cmake
#
# Steps: 1. build the `ippl` target in the parent build tree (skippable, see below) 2. install it
# into a throwaway staging prefix 3. configure + build a dummy consumer project using
# find_package(IPPL) 4. assert that the consumer resolved IPPL and Kokkos from the same places as
# the parent build (never a system or unrelated copy) 5. run the consumer app
#
# Why: find_package(IPPL) must give a downstream project exactly the dependency packages the parent
# IPPL build used. If a consumer silently picks up a system Kokkos (or any other copy) with a
# different version or backend configuration, ABI/API breakage follows.
#
# CSCS CI note (uenv build runner vs bare-metal test runner): the parent build tree may have been
# produced on a different runner, so tool paths cached in its CMakeCache (cmake, ninja, compiler)
# may not exist here. Therefore: - tools for the consumer are resolved at TEST RUN time from the
# current environment, never trusted from the parent cache; - step 1 is opportunistic: if the ippl
# artifacts already exist but the build tree cannot be rebuilt on this runner, we continue with the
# existing artifacts (the actual full build already happened on the build runner). If the artifacts
# do not exist, the build is mandatory. - caveat: for CUDA/HIP platform builds, compiling the
# consumer app needs the device toolchain (nvcc / kokkos_launch_compiler) recorded in the parent
# environment to be reachable. On a bare-metal runner without the uenv mounted this cannot work; the
# test will then fail loudly at the consumer build step rather than silently pass.
# -----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.26)

# ---- required arguments ------------------------------------------------------
foreach(_var IN ITEMS IPPL_SOURCE_DIR IPPL_BINARY_DIR IPPL_TEST_STAGE IPPL_CONSUMER_SRC)
  if(NOT ${_var})
    message(FATAL_ERROR "install-smoke: -D${_var}=<...> is required")
  endif()
endforeach()

if(NOT EXISTS "${IPPL_BINARY_DIR}/CMakeCache.txt")
  message(FATAL_ERROR "install-smoke: ${IPPL_BINARY_DIR} is not a configured CMake build tree")
endif()

set(_staging "${IPPL_TEST_STAGE}/install")
set(_consumer_src "${IPPL_TEST_STAGE}/consumer")
set(_consumer_build "${IPPL_TEST_STAGE}/consumer-build")
set(_log_file "${IPPL_TEST_STAGE}/smoke.log")
file(REMOVE_RECURSE "${IPPL_TEST_STAGE}")
file(MAKE_DIRECTORY "${_staging}" "${_consumer_build}")

# Append a line (or a multi-line block) to the smoke log.
function(ippl_smoke_log)
  file(APPEND "${_log_file}" "${ARGN}\n")
endfunction()

# ippl_smoke_run(NAME <label> COMMAND <cmd...> [WORKING_DIRECTORY <dir>] [ALLOW_FAIL])
#
# Runs a command, appends its output to the smoke log, and aborts the test with the output tail if
# the command fails (unless ALLOW_FAIL is given, in which case the failure is logged as a warning).
function(ippl_smoke_run)
  cmake_parse_arguments(RUN "ALLOW_FAIL" "NAME;WORKING_DIRECTORY" "COMMAND" ${ARGN})
  if(RUN_WORKING_DIRECTORY)
    execute_process(
      COMMAND ${RUN_COMMAND}
      WORKING_DIRECTORY "${RUN_WORKING_DIRECTORY}"
      RESULT_VARIABLE _rc
      OUTPUT_VARIABLE _out
      ERROR_VARIABLE _out
      TIMEOUT 2400)
  else()
    execute_process(
      COMMAND ${RUN_COMMAND}
      RESULT_VARIABLE _rc
      OUTPUT_VARIABLE _out
      ERROR_VARIABLE _out
      TIMEOUT 2400)
  endif()
  ippl_smoke_log("=== ${RUN_NAME} (exit code ${_rc}) ===\n${_out}\n")
  if(NOT _rc EQUAL 0 AND NOT RUN_ALLOW_FAIL)
    string(REGEX REPLACE "\n" "\n  " _tail "${_out}")
    message(FATAL_ERROR "install-smoke: step '${RUN_NAME}' failed (exit ${_rc}).\n" "  ${_tail}\n"
                        "Full log: ${_log_file}")
  endif()
  if(NOT _rc EQUAL 0)
    message(WARNING "install-smoke: step '${RUN_NAME}' failed (exit ${_rc}); continuing")
  endif()
endfunction()

# ippl_smoke_cache_value(<out-var> <CMakeCache.txt> <entry>)
#
# Reads a single cache entry from a CMakeCache.txt; empty if not present.
function(ippl_smoke_cache_value VAR CACHE_FILE ENTRY)
  file(STRINGS "${CACHE_FILE}" _lines REGEX "^${ENTRY}:")
  set(_value "")
  if(_lines)
    list(GET _lines -1 _line)
    string(REGEX REPLACE "^${ENTRY}:[^:]*=" "" _value "${_line}")
  endif()
  set(${VAR} "${_value}" PARENT_SCOPE)
endfunction()

# ippl_smoke_expect(<description> <condition-value>)
#
# <condition-value> must be pre-evaluated by the caller (pass "${var}") so that undefined variables
# fail the check instead of evaluating as true.
function(ippl_smoke_expect DESCRIPTION CONDITION)
  if(NOT "${CONDITION}")
    message(FATAL_ERROR "install-smoke: FAILED check: ${DESCRIPTION}\n" "Full log: ${_log_file}")
  endif()
  message(STATUS "install-smoke: OK - ${DESCRIPTION}")
endfunction()

# ---- facts about the parent build ---------------------------------------------
# Only *text* facts are read from the parent cache (Kokkos package dir, build type). Tool *paths*
# from the cache are used only after verifying they exist on this runner: the build tree may come
# from a different CI runner (uenv build stage) with different mount points.
set(_parent_cache "${IPPL_BINARY_DIR}/CMakeCache.txt")
ippl_smoke_cache_value(_parent_build_type "${_parent_cache}" "CMAKE_BUILD_TYPE")
ippl_smoke_cache_value(_parent_kokkos_dir "${_parent_cache}" "Kokkos_DIR")
ippl_smoke_cache_value(_parent_heffte_dir "${_parent_cache}" "Heffte_DIR")
ippl_smoke_cache_value(_parent_fft "${_parent_cache}" "IPPL_ENABLE_FFT")

# Parent used an external Kokkos package iff Kokkos_DIR is set to a real path.
set(_parent_kokkos_fetched TRUE)
if(_parent_kokkos_dir AND NOT _parent_kokkos_dir MATCHES "NOTFOUND")
  set(_parent_kokkos_fetched FALSE)
endif()

# Same rule for Heffte (only relevant when IPPL was built with FFT support).
set(_parent_heffte_fetched TRUE)
if(_parent_heffte_dir AND NOT _parent_heffte_dir MATCHES "NOTFOUND")
  set(_parent_heffte_fetched FALSE)
endif()

# ---- 1. build the ippl target (opportunistic, see header comment) ---------------
file(GLOB_RECURSE _ippl_libs LIST_DIRECTORIES FALSE "${IPPL_BINARY_DIR}/libippl.*"
                                                    "${IPPL_BINARY_DIR}/*/libippl.*")
list(FILTER _ippl_libs EXCLUDE REGEX "/_deps/")

set(_build_cmd "${CMAKE_COMMAND}" --build "${IPPL_BINARY_DIR}" --target ippl)
if(NOT _ippl_libs)
  # No artifacts: the build is mandatory (fresh build tree on this runner).
  ippl_smoke_run(NAME "build ippl target" COMMAND ${_build_cmd})
else()
  # Artifacts exist: rebuild if possible, but a stale/cross-runner build tree (dead
  # cmake/ninja/compiler paths) must not fail the test on the test runner - the artifacts are what
  # the install step needs.
  ippl_smoke_run(NAME "build ippl target" COMMAND ${_build_cmd} ALLOW_FAIL)
endif()

# ---- 2. install into a throwaway staging prefix ---------------------------------
# cmake --install --prefix overrides CMAKE_INSTALL_PREFIX for this invocation only, so the parent
# build tree is never touched. This step only needs the cmake running this script plus the
# artifacts, so it works on any runner.
ippl_smoke_run(
  NAME
  "install ippl"
  COMMAND
  "${CMAKE_COMMAND}"
  --install
  "${IPPL_BINARY_DIR}"
  --prefix
  "${_staging}")

# Locate the generated IPPL package (lib vs lib64 layouts).
file(GLOB_RECURSE _ippl_config LIST_DIRECTORIES FALSE "${_staging}/*/cmake/ippl/IPPLConfig.cmake")
list(LENGTH _ippl_config _nconfigs)
set(_cfg_ok FALSE)
if(_nconfigs EQUAL 1)
  set(_cfg_ok TRUE)
endif()
ippl_smoke_expect("IPPLConfig.cmake installed exactly once (found ${_nconfigs})" "${_cfg_ok}")
cmake_path(GET _ippl_config PARENT_PATH _ippl_package_dir)

# ---- 3. configure + build the consumer project ----------------------------------
file(COPY "${IPPL_CONSUMER_SRC}/" DESTINATION "${_consumer_src}")

# Tools: resolved on THIS runner at test time.
find_program(_smoke_ninja NAMES ninja ninja-build)
find_program(_smoke_mpiexec NAMES mpiexec mpirun)

set(_cxx_compiler "${IPPL_CONSUMER_CXX_COMPILER}")
if(NOT _cxx_compiler)
  # Prefer the parent build's compiler if it exists on this runner (same ABI as the ippl library);
  # otherwise let CMake pick the default from the current environment (env CXX / PATH).
  ippl_smoke_cache_value(_cached_cxx "${_parent_cache}" "CMAKE_CXX_COMPILER")
  if(_cached_cxx AND EXISTS "${_cached_cxx}")
    set(_cxx_compiler "${_cached_cxx}")
  endif()
endif()
if(NOT _cxx_compiler)
  message(STATUS "install-smoke: no usable compiler resolved; consumer will use CMake's default")
endif()

set(_cfg_args
    "${CMAKE_COMMAND}"
    -S
    "${_consumer_src}"
    -B
    "${_consumer_build}"
    -G
    Ninja
    -DCMAKE_BUILD_TYPE=${_parent_build_type})
if(_cxx_compiler)
  list(APPEND _cfg_args -DCMAKE_CXX_COMPILER=${_cxx_compiler})
endif()
if(_smoke_ninja)
  list(APPEND _cfg_args -DCMAKE_MAKE_PROGRAM=${_smoke_ninja})
endif()
if(IPPL_CONSUMER_CXX_FLAGS)
  list(APPEND _cfg_args "-DCMAKE_CXX_FLAGS=${IPPL_CONSUMER_CXX_FLAGS}")
endif()
if(IPPL_CONSUMER_EXE_LINKER_FLAGS)
  list(APPEND _cfg_args "-DCMAKE_EXE_LINKER_FLAGS=${IPPL_CONSUMER_EXE_LINKER_FLAGS}")
endif()
# The staging prefix is the only explicit search path. Note that CMake will still honor
# CMAKE_PREFIX_PATH from the environment (e.g. a spack view), on purpose: the assertions below must
# confirm that IPPL's package hints win over such system-wide locations.
list(APPEND _cfg_args "-DCMAKE_PREFIX_PATH=${_staging}")

ippl_smoke_run(NAME "configure consumer" COMMAND ${_cfg_args})
ippl_smoke_run(NAME "build consumer" COMMAND "${CMAKE_COMMAND}" --build "${_consumer_build}")

# ---- 4. assertions ---------------------------------------------------------------
set(_info_file "${_consumer_build}/consumer_info.cmake")
set(_targets_file "${_consumer_build}/consumer_targets.cmake")
if(NOT EXISTS "${_info_file}" OR NOT EXISTS "${_targets_file}")
  message(FATAL_ERROR "install-smoke: consumer did not produce verification files\n"
                      "Full log: ${_log_file}")
endif()
include("${_info_file}")
include("${_targets_file}")

# (a) the IPPL package and library must come from the staging install tree
cmake_path(IS_PREFIX _staging "${IPPL_DIR}" _ok)
ippl_smoke_expect("find_package(IPPL) resolved IPPL_DIR inside the install tree (${IPPL_DIR})"
                  "${_ok}")
cmake_path(IS_PREFIX _staging "${IPPL_LIB}" _ok)
ippl_smoke_expect("IPPL::ippl library lives inside the install tree (${IPPL_LIB})" "${_ok}")
if(NOT EXISTS "${IPPL_LIB}")
  message(FATAL_ERROR "install-smoke: IPPL::ippl points at missing file ${IPPL_LIB}")
endif()

# (b) Kokkos must be the exact same package the parent build used
if(_parent_kokkos_fetched)
  # IPPL built Kokkos from source; the consumer must use the copy that IPPL installed, never a
  # system/spack Kokkos.
  cmake_path(IS_PREFIX _staging "${Kokkos_DIR}" _dir_ok)
  ippl_smoke_expect(
    "consumer resolved Kokkos_DIR inside the install tree (parent built Kokkos from source)"
    "${_dir_ok}")
  cmake_path(IS_PREFIX _staging "${KOKKOS_INCLUDES}" _inc_ok)
  ippl_smoke_expect("consumer gets Kokkos includes from the install tree (${KOKKOS_INCLUDES})"
                    "${_inc_ok}")
  file(GLOB _staged_kokkos_config "${_staging}/lib*/cmake/Kokkos*/KokkosConfig.cmake")
  list(LENGTH _staged_kokkos_config _nkokkos)
  set(_kok_ok FALSE)
  if(_nkokkos GREATER 0)
    set(_kok_ok TRUE)
  endif()
  ippl_smoke_expect("Kokkos package installed together with IPPL (found ${_nkokkos})" "${_kok_ok}")
else()
  # IPPL used an external Kokkos package; the consumer must resolve the very same package directory.
  set(_same_kokkos FALSE)
  if(Kokkos_DIR STREQUAL _parent_kokkos_dir)
    set(_same_kokkos TRUE)
  endif()
  ippl_smoke_expect(
    "consumer resolved the same external Kokkos package as the parent build\n"
    "  parent Kokkos_DIR: ${_parent_kokkos_dir}\n" "  consumer Kokkos_DIR: ${Kokkos_DIR}"
    "${_same_kokkos}")
endif()

# (b2) Heffte must be the same package the parent build used (only when IPPL was built with FFT
# support)
if(_parent_fft MATCHES "^(ON|TRUE|1|YES)$")
  if(_parent_heffte_fetched)
    # IPPL built Heffte from source and installs it as part of its own export set; the consumer must
    # get that copy, not a system/spack Heffte.
    if(NOT DEFINED HEFFTE_LIB OR "${HEFFTE_LIB}" STREQUAL "")
      message(
        FATAL_ERROR "install-smoke: IPPL was built with FFT but the consumer has no Heffte::Heffte "
                    "target\nFull log: ${_log_file}")
    endif()
    cmake_path(IS_PREFIX _staging "${HEFFTE_LIB}" _ok)
    ippl_smoke_expect("consumer resolves Heffte from the IPPL install tree (${HEFFTE_LIB})"
                      "${_ok}")
    if(NOT EXISTS "${HEFFTE_LIB}")
      message(FATAL_ERROR "install-smoke: Heffte::Heffte points at missing file ${HEFFTE_LIB}")
    endif()
  else()
    # IPPL used an external Heffte package; the consumer must resolve the very same package
    # directory.
    set(_same_heffte FALSE)
    if(Heffte_DIR STREQUAL _parent_heffte_dir)
      set(_same_heffte TRUE)
    endif()
    ippl_smoke_expect(
      "consumer resolved the same external Heffte package as the parent build\n"
      "  parent Heffte_DIR: ${_parent_heffte_dir}\n" "  consumer Heffte_DIR: ${Heffte_DIR}"
      "${_same_heffte}")
  endif()
endif()

# (c) the consumer must not be fed anything from the parent build tree or its FetchContent (_deps)
# directories. Scan whichever compile/link description files the generator produced (Ninja:
# build.ninja; Makefiles: flags.make / link.txt).
set(_leak_files "${_consumer_build}/build.ninja")
file(GLOB_RECURSE _gen_files LIST_DIRECTORIES FALSE "${_consumer_build}/CMakeFiles/*/flags.make"
                                                    "${_consumer_build}/CMakeFiles/*/link.txt")
list(APPEND _leak_files ${_gen_files})
# Escape regex metacharacters in the binary dir path (dots are common).
string(REGEX REPLACE "([.${}()*+?|^\\\\])" "\\\\\\1" _bin_dir_regex "${IPPL_BINARY_DIR}")
foreach(_f IN LISTS _leak_files)
  if(NOT EXISTS "${_f}")
    continue()
  endif()
  file(STRINGS "${_f}" _hits REGEX "/_deps/|${_bin_dir_regex}/")
  if(_hits)
    string(REGEX REPLACE "\n" "\n  " _hits_fmt "${_hits}")
    message(FATAL_ERROR "install-smoke: consumer build inputs reference the parent build tree:\n"
                        "  ${_f}\n" "  ${_hits_fmt}\n" "Full log: ${_log_file}")
  endif()
endforeach()
ippl_smoke_expect("consumer compile/link inputs contain no build-tree or FetchContent paths" "TRUE")

# ---- 5. run the consumer app -------------------------------------------------------
set(_run_cmd)
if(_smoke_mpiexec)
  list(APPEND _run_cmd "${_smoke_mpiexec}" -n 1)
endif()
list(APPEND _run_cmd "${_consumer_build}/consumer_app")
ippl_smoke_run(NAME "run consumer app" COMMAND ${_run_cmd})

ippl_smoke_log("install-smoke PASSED")
message(STATUS "install-smoke: PASSED (staging: ${_staging}, log: ${_log_file})")
