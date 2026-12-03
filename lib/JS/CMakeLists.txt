set(LLVM_LINK_COMPONENTS Support)
add_llvm_library(KraftwerkJS
  AST.cpp
  Parser.cpp
  Scope.cpp
  Printer.cpp
  )
# The parser reports syntax errors with an exception (caught in parse()).
if(MSVC)
  target_compile_options(KraftwerkJS PRIVATE /EHsc)
else()
  target_compile_options(KraftwerkJS PRIVATE -fexceptions)
endif()
