# Third-party dependencies. System packages win; otherwise pinned sources are
# fetched at configure time.
include(FetchContent)

find_package(zydis 4.1 CONFIG QUIET)
if(NOT zydis_FOUND)
  message(STATUS "Zydis: fetching v4.1.1")
  set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(ZYDIS_BUILD_DOXYGEN OFF CACHE BOOL "" FORCE)
  set(ZYDIS_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
  set(ZYDIS_FEATURE_ENCODER OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(zydis
    GIT_REPOSITORY https://github.com/zyantific/zydis.git
    GIT_TAG a2278f1d254e492f6a6b39f6cb5d1f5d515659dc # v4.1.1
    GIT_SHALLOW FALSE
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(zydis)
  set_target_properties(Zydis Zycore PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_library(Zydis::Zydis ALIAS Zydis)
  # add_mlir_library builds obj.* targets that do not inherit
  # INTERFACE_COMPILE_DEFINITIONS from LINK_LIBS; tell Windows headers Zydis
  # is linked statically so symbols are not marked dllimport.
  add_compile_definitions(ZYDIS_STATIC_BUILD ZYCORE_STATIC_BUILD)
endif()

# Unicorn and SQLite: pkg-config where there is one (Linux); otherwise
# (Windows with vcpkg) a plain header and library search. Either way the
# targets are PkgConfig::UNICORN and PkgConfig::SQLITE3.
find_package(PkgConfig QUIET)
if(PKG_CONFIG_FOUND)
  pkg_check_modules(UNICORN QUIET IMPORTED_TARGET unicorn)
  pkg_check_modules(SQLITE3 QUIET IMPORTED_TARGET sqlite3)
endif()
function(kraftwerk_find_lib target header)
  if(TARGET PkgConfig::${target})
    return()
  endif()
  find_path(${target}_INCLUDE ${header})
  find_library(${target}_LIBRARY NAMES ${ARGN})
  if(NOT ${target}_INCLUDE OR NOT ${target}_LIBRARY)
    message(FATAL_ERROR "${target}: ${header} / ${ARGN} not found (pkg-config or CMAKE_PREFIX_PATH)")
  endif()
  add_library(PkgConfig::${target} INTERFACE IMPORTED GLOBAL)
  set_target_properties(PkgConfig::${target} PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES ${${target}_INCLUDE}
    INTERFACE_LINK_LIBRARIES ${${target}_LIBRARY})
  message(STATUS "${target}: ${${target}_LIBRARY}")
endfunction()
# Unicorn (GPL-2.0-only) runs the emulation features: Studio's and the
# agent's emulate tool, PE loader emulation, the difftest harnesses. Release
# builds turn it off; the emulation entry points then report that.
option(KRAFTWERK_WITH_UNICORN "Build the emulation features (needs Unicorn, GPL-2.0-only)" ON)
set(KRAFTWERK_HAVE_UNICORN OFF)
if(KRAFTWERK_WITH_UNICORN)
  kraftwerk_find_lib(UNICORN unicorn/unicorn.h unicorn)
  set(KRAFTWERK_HAVE_UNICORN ON)
  add_compile_definitions(KRAFTWERK_HAVE_UNICORN)
endif()
kraftwerk_find_lib(SQLITE3 sqlite3.h sqlite3)

# SiMBA (MBA simplifier) as a library: the SiMBACore target of a SiMBA
# checkout with the core-library branch, built as its own CMake project
# against the same LLVM (its build flags differ from LLVM's: exceptions,
# Z3), then imported. Off unless -DKRAFTWERK_SIMBA_DIR=<checkout> is given.
set(KRAFTWERK_SIMBA_DIR "" CACHE PATH "SiMBA checkout providing SiMBACore")
set(KRAFTWERK_HAVE_SIMBA OFF)
if(KRAFTWERK_SIMBA_DIR)
  find_package(Z3 REQUIRED CONFIG)
  include(ExternalProject)
  set(SIMBA_BUILD ${CMAKE_BINARY_DIR}/simba)
  set(SIMBA_LIB
      ${SIMBA_BUILD}/${CMAKE_STATIC_LIBRARY_PREFIX}SiMBACore${CMAKE_STATIC_LIBRARY_SUFFIX})
  ExternalProject_Add(simba_core
    SOURCE_DIR ${KRAFTWERK_SIMBA_DIR}
    BINARY_DIR ${SIMBA_BUILD}
    CMAKE_ARGS -DSIMBA_CORE_ONLY=ON -DLLVM_DIR=${LLVM_DIR} -DZ3_DIR=${Z3_DIR}
               -DCMAKE_INSTALL_PREFIX=${SIMBA_BUILD}/install
               -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
               -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    BUILD_COMMAND ${CMAKE_COMMAND} --build ${SIMBA_BUILD} --target SiMBACore
    BUILD_BYPRODUCTS ${SIMBA_LIB}
    BUILD_ALWAYS ON
    INSTALL_COMMAND "")
  add_library(SiMBA::Core STATIC IMPORTED GLOBAL)
  set_target_properties(SiMBA::Core PROPERTIES
    IMPORTED_LOCATION ${SIMBA_LIB}
    INTERFACE_INCLUDE_DIRECTORIES ${KRAFTWERK_SIMBA_DIR}/include)
  target_link_libraries(SiMBA::Core INTERFACE
    LLVMIRReader LLVMAsmParser LLVMBitReader LLVMCore LLVMSupport z3::libz3)
  add_dependencies(SiMBA::Core simba_core)
  set(KRAFTWERK_HAVE_SIMBA ON)
  add_compile_definitions(KRAFTWERK_HAVE_SIMBA)
  message(STATUS "SiMBA: ${KRAFTWERK_SIMBA_DIR}")
endif()
