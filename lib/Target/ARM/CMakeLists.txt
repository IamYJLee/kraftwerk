# ARMv7 (A32/T32) front end: only with an LLVM that has the ARM target.
set(LLVM_LINK_COMPONENTS
  ARMDesc
  ARMDisassembler
  ARMInfo
  ARMUtils
  MC
  MCDisassembler
  Support
  TargetParser
  )

add_mlir_library(KraftwerkARM
  Decoder.cpp
  Lifter.cpp
  Semantics.cpp
  Neon.cpp

  LINK_LIBS PUBLIC
  KraftwerkMach
  KraftwerkSupport
  KraftwerkTargetCommon
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  )
