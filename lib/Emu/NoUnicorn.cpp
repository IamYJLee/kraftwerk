//===- NoUnicorn.cpp - Emulation entry points without Unicorn -------------===//
//
// Builds configured with -DKRAFTWERK_WITH_UNICORN=OFF (the release builds:
// Unicorn is GPL-2.0-only) keep the emulation API and report that it is not
// available.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Service/FunctionEmulator.h"

using namespace kraftwerk;

static llvm::Error noEmulator() {
  return llvm::createStringError(
      "emulation is not available: this build of Kraftwerk has no CPU "
      "emulator (configured without Unicorn, -DKRAFTWERK_WITH_UNICORN=OFF)");
}

llvm::Expected<LoaderRun> kraftwerk::emulateLoader(const BinaryImage &,
                                                   const EmulateOptions &) {
  return noEmulator();
}

llvm::Expected<service::EmulateResult>
service::emulateFunction(const BinaryImage &, const EmulateRequest &) {
  return noEmulator();
}
