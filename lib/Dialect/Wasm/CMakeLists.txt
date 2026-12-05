add_mlir_dialect_library(KraftwerkWasmDialect
  WasmDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${KRAFTWERK_SOURCE_DIR}/include/kraftwerk/Dialect/Wasm

  DEPENDS
  MLIRWasmOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  )
