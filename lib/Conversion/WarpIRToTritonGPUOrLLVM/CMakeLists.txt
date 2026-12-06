add_triton_library(WarpIRToTritonGPUOrLLVM
  LoadStoreOpConversion.cpp

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRTransforms
  TritonIR
  TritonGPUIR
  WarpIRIR
)

target_include_directories(WarpIRToTritonGPUOrLLVM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
  ${CMAKE_CURRENT_BINARY_DIR}/../../../include
)
