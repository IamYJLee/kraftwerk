add_llvm_executable(kraftwerk-js kraftwerk-js.cpp)
llvm_update_compile_flags(kraftwerk-js)
target_link_libraries(kraftwerk-js PRIVATE KraftwerkJS KraftwerkJSDeobfuscate)
