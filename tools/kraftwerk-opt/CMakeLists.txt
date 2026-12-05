add_llvm_executable(kraftwerk-opt kraftwerk-opt.cpp)
llvm_update_compile_flags(kraftwerk-opt)
target_link_libraries(kraftwerk-opt PRIVATE
  KraftwerkMach
  KraftwerkDexDialect
  KraftwerkJIR
  KraftwerkWasmDialect
  KraftwerkMachToLLVM
  KraftwerkX86
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIROptLib
  MLIRTransforms
  )
mlir_check_all_link_libraries(kraftwerk-opt)
if(KRAFTWERK_HAVE_SIMBA)
  target_link_libraries(kraftwerk-opt PRIVATE KraftwerkMBA)
endif()
