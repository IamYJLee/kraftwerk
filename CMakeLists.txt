cmake_minimum_required(VERSION 3.20.0)
project(kraftwerk VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR} (LLVM ${LLVM_PACKAGE_VERSION})")

set(LLVM_LIT_ARGS "-sv" CACHE STRING "Default options for lit")
set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

set(KRAFTWERK_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(KRAFTWERK_BINARY_DIR ${PROJECT_BINARY_DIR})
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${KRAFTWERK_SOURCE_DIR}/include)
include_directories(${KRAFTWERK_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})
add_compile_definitions(KRAFTWERK_VERSION="${PROJECT_VERSION}")
# Installed binaries find bundled shared libraries in ../lib.
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@executable_path/../lib")
elseif(UNIX)
  set(CMAKE_INSTALL_RPATH "\$ORIGIN/../lib")
endif()

include(cmake/Dependencies.cmake)

# ARMv7 needs an LLVM built with the ARM target.
if ("ARM" IN_LIST LLVM_TARGETS_TO_BUILD)
  set(KRAFTWERK_HAVE_ARM ON)
  set(KRAFTWERK_ARM_LIB KraftwerkARM)
  add_compile_definitions(KRAFTWERK_HAVE_ARM)
else()
  set(KRAFTWERK_HAVE_ARM OFF)
endif()
add_subdirectory(utils/kraftwerk-tblgen)
add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
add_subdirectory(test)

# Release layout (cmake --install): bin/ with the user-facing tools,
# share/kraftwerk/web with the Studio frontend (build it first: npm run build
# in web/). The server finds the frontend there relative to its executable.
install(TARGETS kraftwerk-server kraftwerk-lift kraftwerk-dex kraftwerk-js kraftwerk-wasm
        RUNTIME DESTINATION bin COMPONENT kraftwerk)
install(DIRECTORY ${KRAFTWERK_SOURCE_DIR}/web/dist/
        DESTINATION share/kraftwerk/web COMPONENT kraftwerk OPTIONAL)
# The pre-trained proof cache (scripts/train-proof-cache.sh).
if(EXISTS ${KRAFTWERK_SOURCE_DIR}/data/proofs-v1.tsv)
  install(FILES ${KRAFTWERK_SOURCE_DIR}/data/proofs-v1.tsv
          DESTINATION share/kraftwerk COMPONENT kraftwerk)
endif()
