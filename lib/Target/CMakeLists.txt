add_subdirectory(Common)
add_subdirectory(X86)
add_subdirectory(AArch64)
# ARMv7 needs an LLVM built with the ARM target (docs/x86-armv7-plan.md).
if (KRAFTWERK_HAVE_ARM)
  add_subdirectory(ARM)
endif()
add_subdirectory(Dalvik)
add_subdirectory(Wasm)
