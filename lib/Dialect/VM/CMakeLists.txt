add_mlir_dialect_library(KraftwerkVMDialect
  VMDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${KRAFTWERK_SOURCE_DIR}/include/kraftwerk/Dialect/VM

  DEPENDS
  MLIRVMOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )
