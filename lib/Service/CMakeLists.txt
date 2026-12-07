set(LLVM_LINK_COMPONENTS Core Support Demangle Passes AsmParser TransformUtils Target Object DebugInfoDWARF
  X86CodeGen X86Desc X86Info X86AsmParser)

set(KRAFTWERK_SERVICE_MBA)
if(KRAFTWERK_HAVE_SIMBA)
  set(KRAFTWERK_SERVICE_MBA KraftwerkMBA SiMBA::Core)
endif()

# The prototype databases are embedded with .incbin; rebuild when they change.
set(KRAFTWERK_PROTOS_DIR ${PROJECT_SOURCE_DIR}/data/protos)
configure_file(PrototypeData.c.in ${CMAKE_CURRENT_BINARY_DIR}/PrototypeData.c @ONLY)
set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/PrototypeData.c PROPERTIES
  OBJECT_DEPENDS "${KRAFTWERK_PROTOS_DIR}/win64.json.gz;${KRAFTWERK_PROTOS_DIR}/linux64.json.gz")
find_package(ZLIB REQUIRED)
# Without Unicorn, lib/Emu/NoUnicorn.cpp provides emulateFunction.
set(KRAFTWERK_FUNCTION_EMULATOR)
set(LLVM_OPTIONAL_SOURCES FunctionEmulator.cpp)
if(KRAFTWERK_HAVE_UNICORN)
  set(KRAFTWERK_FUNCTION_EMULATOR FunctionEmulator.cpp)
endif()

add_mlir_library(KraftwerkService
  Analysis.cpp
  DexSession.cpp
  DexTools.cpp
  JsSession.cpp
  JsTools.cpp
  WasmSession.cpp
  WasmTools.cpp
  Disassembler.cpp
  ${KRAFTWERK_FUNCTION_EMULATOR}
  LiftPipeline.cpp
  LLVMMBA.cpp
  Patcher.cpp
  JNI.cpp
  Prototypes.cpp
  PseudoC.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/PrototypeData.c
  Session.cpp
  CVE.cpp
  DebugTypes.cpp
  SourceLayout.cpp
  VarNames.cpp
  Tools.cpp

  LINK_LIBS PUBLIC
  KraftwerkX86
  KraftwerkVM
  KraftwerkAArch64
  ${KRAFTWERK_ARM_LIB}
  KraftwerkDalvik
  KraftwerkJIRToC
  KraftwerkJS
  KraftwerkJSDeobfuscate
  KraftwerkWasm
  KraftwerkTargetWasm
  KraftwerkWasmToLLVM
  KraftwerkEmu
  KraftwerkMachToLLVM
  KraftwerkSupport
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRLLVMIRTransforms
  MLIRTargetLLVMIRExport
  MLIRTransforms
  ${KRAFTWERK_SERVICE_MBA}
  PkgConfig::SQLITE3
  ZLIB::ZLIB
  )
# Tool handlers report argument errors with exceptions.
if(MSVC)
  target_compile_options(obj.KraftwerkService PRIVATE /EHsc)
else()
  target_compile_options(obj.KraftwerkService PRIVATE -fexceptions)
endif()
