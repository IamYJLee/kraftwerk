set(LLVM_LINK_COMPONENTS Core OrcJIT Support nativecodegen native)
set(KRAFTWERK_DIFFTEST_SOURCES kraftwerk-difftest.cpp A64Difftest.cpp)
set(LLVM_OPTIONAL_SOURCES ArmDifftest.cpp ${KRAFTWERK_DIFFTEST_SOURCES})
if(KRAFTWERK_HAVE_ARM)
  list(APPEND KRAFTWERK_DIFFTEST_SOURCES ArmDifftest.cpp)
endif()
add_llvm_executable(kraftwerk-difftest ${KRAFTWERK_DIFFTEST_SOURCES})
llvm_update_compile_flags(kraftwerk-difftest)
target_link_libraries(kraftwerk-difftest PRIVATE
  KraftwerkX86
  KraftwerkVM
  KraftwerkAArch64
  KraftwerkEmu
  KraftwerkMachToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRExecutionEngine
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTransforms
  PkgConfig::UNICORN
  )
if(KRAFTWERK_HAVE_ARM)
  target_link_libraries(kraftwerk-difftest PRIVATE KraftwerkARM)
endif()
if(KRAFTWERK_HAVE_SIMBA)
  target_link_libraries(kraftwerk-difftest PRIVATE KraftwerkMBA)
endif()
