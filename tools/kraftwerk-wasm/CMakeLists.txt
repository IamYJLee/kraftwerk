add_llvm_executable(kraftwerk-wasm
  kraftwerk-wasm.cpp
  )
llvm_update_compile_flags(kraftwerk-wasm)

target_link_libraries(kraftwerk-wasm PRIVATE
  KraftwerkWasm
  KraftwerkWasmDialect
  KraftwerkTargetWasm
  KraftwerkWasmToLLVM
  KraftwerkService
  KraftwerkSupport
  LLVMCore
  LLVMSupport
  )
