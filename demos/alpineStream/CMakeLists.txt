if(IPPL_ENABLE_OPENPMD OR IPPL_ENABLE_H5HUT)
  if(NOT IPPL_ENABLE_FFT)
    message(FATAL_ERROR "LandauDampingIO requires IPPL_ENABLE_FFT=ON")
  endif()
  add_executable(LandauDampingIO LandauDampingIO.cpp)
  target_link_libraries(LandauDampingIO PRIVATE IPPL::ippl)
endif()

if(IPPL_ENABLE_CATALYST)
  add_executable(PenningTrapInSitu PenningTrapInSitu.cpp)
  target_link_libraries(PenningTrapInSitu PRIVATE IPPL::ippl)

  # Avoid loading unused ADIOS2 libraries alongside ParaView's own copy.
  # With both loaded, ParaView 6.1.1 can abort during shutdown.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND IPPL_ENABLE_OPENPMD AND
     "ADIOS2" IN_LIST IPPL_OPENPMD_BACKENDS)
    include(CheckLinkerFlag)
    check_linker_flag(CXX "LINKER:--as-needed" IPPL_LINKER_HAS_AS_NEEDED)
    if(IPPL_LINKER_HAS_AS_NEEDED)
      target_link_options(PenningTrapInSitu PRIVATE "LINKER:--as-needed")
    endif()
  endif()
endif()
