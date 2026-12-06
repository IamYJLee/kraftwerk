add_llvm_library(KraftwerkWasm
  Module.cpp
  Decoder.cpp
  WAT.cpp
  Interpreter.cpp
  Fingerprints.cpp

  LINK_COMPONENTS
  Support
  )
