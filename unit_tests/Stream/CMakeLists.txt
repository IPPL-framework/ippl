if(IPPL_ENABLE_OPENPMD OR IPPL_ENABLE_H5HUT)
  add_subdirectory(IO)
endif()

if(IPPL_ENABLE_CATALYST)
  add_subdirectory(InSitu)
endif()
