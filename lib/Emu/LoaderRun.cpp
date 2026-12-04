//===- LoaderRun.cpp - Apply a loader run to an image ---------------------===//
//
// Built with and without Unicorn: a stored loader run (project database)
// can be applied either way.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Support/BinaryImage.h"

using namespace kraftwerk;

void kraftwerk::applyLoaderRun(BinaryImage &image, const LoaderRun &run) {
  for (const auto &[addr, bytes] : run.memory)
    image.writeBytes(addr, bytes);
  image.addExceptionTableFunctions();
  for (const auto &[slot, name] : run.resolvedSlots)
    image.addImport(slot, name);
  image.addImportThunks(); // thunks through the slots just resolved
  for (const auto &[addr, size] : run.writable)
    image.markWritable(addr, size);
  // What the loader changed is known now; later protection changes by the
  // program itself are not modelled.
  image.setProtectionsMayChange(false);
}
