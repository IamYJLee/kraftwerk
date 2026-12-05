add_llvm_library(KraftwerkWasm
  Module.cpp
  Decoder.cpp
  WAT.cpp

  LINK_COMPONENTS
  Support
  )
