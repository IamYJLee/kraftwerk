add_mlir_library(KraftwerkVM
  Devirtualize.cpp

  ADDITIONAL_HEADER_DIRS
  ${KRAFTWERK_SOURCE_DIR}/include/kraftwerk/VM

  LINK_LIBS PUBLIC
  KraftwerkVMDialect
  KraftwerkMach
  KraftwerkX86
  KraftwerkSupport
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
  )
