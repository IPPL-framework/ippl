# -----------------------------------------------------------------------------
# SetupCatalyst.cmake
#
# Links Catalyst into the ippl target. Resolution (find vs FetchContent) happens
# in Dependencies.cmake.
# -----------------------------------------------------------------------------

if(NOT TARGET ippl)
  message(FATAL_ERROR "SetupCatalyst.cmake must be included after the ippl target is created.")
endif()

if(NOT TARGET catalyst::catalyst)
  message(
    FATAL_ERROR
      "Catalyst enabled but catalyst::catalyst target is missing. "
      "Set -DCatalyst_DIR=/path/to/catalyst/cmake or allow FetchContent.")
endif()

message(STATUS "Catalyst enabled")

# An executable linked through FetchContent keeps the build interface after
# installation. Give it the path from its installed binary to its own scripts.
file(RELATIVE_PATH _ippl_catalyst_relative_dir "${CMAKE_INSTALL_FULL_BINDIR}"
     "${CMAKE_INSTALL_FULL_DATADIR}/ippl/catalyst_scripts")
target_compile_definitions(
  ippl
  PUBLIC IPPL_ENABLE_CATALYST
         $<BUILD_INTERFACE:IPPL_CATALYST_SCRIPTS_DIR="${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_DATADIR}/ippl/catalyst_scripts">
         $<BUILD_INTERFACE:IPPL_CATALYST_RELATIVE_DIR="${_ippl_catalyst_relative_dir}">)
unset(_ippl_catalyst_relative_dir)

target_link_libraries(ippl PUBLIC catalyst::catalyst)

message(STATUS "Catalyst Summary:")
message(STATUS "  External install: ${catalyst_FOUND}")
if(catalyst_VERSION)
  message(STATUS "  Version: ${catalyst_VERSION}")
elseif(Catalyst_VERSION)
  message(STATUS "  Version: ${Catalyst_VERSION}")
endif()
if(catalyst_DIR)
  message(STATUS "  CMake config dir: ${catalyst_DIR}")
elseif(Catalyst_PACKAGE_DIR)
  message(STATUS "  CMake config dir: ${Catalyst_PACKAGE_DIR}")
endif()

get_target_property(_cat_type catalyst::catalyst TYPE)
message(STATUS "  Target: catalyst::catalyst (${_cat_type})")
unset(_cat_type)
