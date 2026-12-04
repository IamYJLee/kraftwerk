add_llvm_executable(kraftwerk-lift kraftwerk-lift.cpp)
llvm_update_compile_flags(kraftwerk-lift)
target_link_libraries(kraftwerk-lift PRIVATE
  KraftwerkX86
  KraftwerkAArch64
  KraftwerkEmu
  KraftwerkVM
  KraftwerkMachToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTransforms
  )
if(KRAFTWERK_HAVE_SIMBA)
  target_link_libraries(kraftwerk-lift PRIVATE KraftwerkMBA)
endif()
