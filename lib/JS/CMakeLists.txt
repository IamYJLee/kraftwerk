set(LLVM_LINK_COMPONENTS Support)
add_llvm_library(KraftwerkJS PARTIAL_SOURCES_INTENDED
  AST.cpp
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
add_llvm_library(KraftwerkJSDeobfuscate PARTIAL_SOURCES_INTENDED
  Deobfuscate.cpp

  DEPENDS
  MLIRJSOpsIncGen

  LINK_LIBS
  KraftwerkJS
  KraftwerkJSDialect
  MLIRIR
  MLIRFuncDialect
  MLIRTransformUtils
  )
