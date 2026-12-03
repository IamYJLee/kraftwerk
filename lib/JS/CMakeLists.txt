set(LLVM_LINK_COMPONENTS Support)
add_llvm_library(KraftwerkJS PARTIAL_SOURCES_INTENDED
  AST.cpp
  Bundles.cpp
  Parser.cpp
  Scope.cpp
  Printer.cpp
  Semantics.cpp
  Interpreter.cpp
  )
# The parser reports syntax errors with an exception (caught in parse()).
if(MSVC)
  target_compile_options(KraftwerkJS PRIVATE /EHsc)
else()
  target_compile_options(KraftwerkJS PRIVATE -fexceptions)
endif()

# The passes over the js dialect (MLIR); the front end above stays free of it.
set(_js_mba_libs)
if(KRAFTWERK_HAVE_SIMBA)
  set(_js_mba_libs KraftwerkMBA)
endif()
add_llvm_library(KraftwerkJSDeobfuscate PARTIAL_SOURCES_INTENDED
  Deobfuscate.cpp
  SSA.cpp
  VMDevirt.cpp

  DEPENDS
  MLIRJSOpsIncGen

  LINK_LIBS
  KraftwerkJS
  KraftwerkJSDialect
  KraftwerkVMDialect
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRIR
  MLIRFuncDialect
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  ${_js_mba_libs}
  )
