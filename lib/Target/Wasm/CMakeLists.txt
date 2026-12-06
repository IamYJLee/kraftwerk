add_mlir_library(KraftwerkTargetWasm
  LiftWasm.cpp
  Deobfuscate.cpp
  VMDevirt.cpp

  LINK_LIBS PUBLIC
  KraftwerkWasm
  KraftwerkWasmDialect
  KraftwerkVM
  MLIRIR
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRVectorDialect
  MLIRPass
  MLIRTransforms
  )

if(KRAFTWERK_HAVE_SIMBA)
  target_link_libraries(KraftwerkTargetWasm PUBLIC KraftwerkMBA)
endif()
