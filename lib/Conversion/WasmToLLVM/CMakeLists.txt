add_mlir_library(KraftwerkWasmToLLVM
  WasmToLLVM.cpp

  LINK_LIBS PUBLIC
  KraftwerkWasm
  KraftwerkWasmDialect
  KraftwerkTargetWasm
  KraftwerkVM
  MLIRIR
  MLIRArithToLLVM
  MLIRControlFlowToLLVM
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMathToLLVM
  MLIRVectorToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTransforms
  )

target_link_libraries(KraftwerkWasmToLLVM PUBLIC
  LLVMCore
  LLVMPasses
  LLVMSupport
  )
