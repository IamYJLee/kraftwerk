set(LLVM_OPTIONAL_SOURCES LoaderEmulator.cpp LoaderRun.cpp WinEnvironment.cpp NoUnicorn.cpp)
if(KRAFTWERK_HAVE_UNICORN)
  add_mlir_library(KraftwerkEmu
    LoaderEmulator.cpp
    LoaderRun.cpp
    WinEnvironment.cpp

    LINK_LIBS PUBLIC
    KraftwerkSupport
    PkgConfig::UNICORN
    )
else()
  # The emulation API without an emulator (NoUnicorn.cpp also provides
  # service::emulateFunction, see lib/Service/CMakeLists.txt).
  add_mlir_library(KraftwerkEmu
    LoaderRun.cpp
    NoUnicorn.cpp

    LINK_LIBS PUBLIC
    KraftwerkSupport
    )
endif()
