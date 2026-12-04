//===- LoaderRun.cpp - Apply a loader run to an image ---------------------===//
//
// Built with and without Unicorn: a stored loader run (project database)
// can be applied either way.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Emu/WinEnvironment.h"
#include "kraftwerk/Support/BinaryImage.h"

using namespace kraftwerk;

void kraftwerk::applyLoaderRun(BinaryImage &image, const LoaderRun &run) {
  for (const auto &[addr, bytes] : run.memory)
    image.writeBytes(addr, bytes);
  // Expose loader-allocated heap buffers (e.g. VMProtect's runtime tables
  // allocated via ExAllocatePool/VirtualAlloc) as writable, non-executable
  // segments so devirtualization can read them (under image assumptions).
  for (const auto &[addr, bytes] : run.otherMemory) {
    if (addr >= WinEnvironment::kHeapBase &&
        addr < WinEnvironment::kModuleBase)
      image.addSegment(addr, bytes, ".loader_heap", /*writable=*/true,
                       /*executable=*/false);
  }
  image.addExceptionTableFunctions();
  for (const auto &[slot, name] : run.resolvedSlots)
    image.addImport(slot, name);
  for (const auto &[addr, name] : run.thunks)
    image.addExternalThunk(addr, name);
  for (const auto &[leaf, regs] : run.cpuid)
    image.addCpuid(leaf, regs);
  image.addImportThunks(); // thunks through the slots just resolved
  for (const auto &[addr, size] : run.writable)
    image.markWritable(addr, size);
  // What the loader changed is known now; later protection changes by the
  // program itself are not modelled.
  image.setProtectionsMayChange(false);
}
