//===- WinEnvironment.h - Minimal Windows user mode on Unicorn -*- C++ -*-===//
//
// Enough of Windows for loader stubs and for running protected functions in
// the difftest: a TEB/PEB through the gs base, and API functions as
// one-byte `ret` thunks whose behaviour a code hook supplies (see
// WinEnvironment.cpp for the list). Used by the loader emulator and by
// kraftwerk-difftest --emulate-loader.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_EMU_WINENVIRONMENT_H
#define KRAFTWERK_EMU_WINENVIRONMENT_H

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

struct uc_struct;

namespace kraftwerk {

class WinEnvironment {
public:
  static constexpr uint64_t kPage = 0x1000;
  static constexpr uint64_t kTeb = 0x0000700000200000ull;
  // The TEB is 0x1838 bytes (TLS slots at +0x1480): two pages, then the PEB.
  static constexpr uint64_t kPeb = kTeb + 2 * kPage;
  static constexpr uint64_t kTebRegion = 3 * kPage; // TEB + PEB
  static constexpr uint64_t kThunkBase = 0x0000710000000000ull;
  static constexpr uint64_t kThunkSize = 0x100000;
  /// Return address of the entry point: reaching it means "returned".
  static constexpr uint64_t kExitThunk = kThunkBase + kThunkSize - 16;
  static constexpr uint64_t kHeapBase = 0x0000720000000000ull;
  static constexpr uint64_t kModuleBase = 0x0000730000000000ull;
  static constexpr uint64_t kModuleStride = 0x100000;
  static constexpr uint64_t kModuleThunkOff = 0x40000;

  /// Maps [addr, addr + size) readable, writable and executable in the
  /// engine (the difftest backs it with memory of its own process).
  using MapFn = std::function<bool(uint64_t addr, uint64_t size)>;

  WinEnvironment(uc_struct *uc, uint64_t imageBase, MapFn map);

  /// Maps and fills the TEB/PEB and the thunks and installs the API hook.
  llvm::Error setup();

  /// The thunk for "dll!name" (allocated on first use).
  uint64_t thunkFor(const std::string &name);
  /// Takes over thunk assignments (e.g. from a loader run whose memory
  /// snapshot already contains thunk addresses).
  void adoptThunks(const std::map<uint64_t, std::string> &thunks);
  const std::map<uint64_t, std::string> &thunks() const { return names; }

  /// Called when an API cannot be emulated, the program exits or the entry
  /// point returns; emulation has been stopped.
  std::function<void(const std::string &reason)> onStop;

  /// New heap allocations start above `end` (memory restored from a
  /// snapshot already occupies the heap range below it).
  void reserveHeapUpTo(uint64_t end) {
    heapTop = std::max(heapTop, (end + 2 * kPage) & ~(kPage - 1));
    heapChunkLeft = 0;
  }

  /// What GetCommandLine returns.
  std::string commandLine = "prog.exe";

  std::vector<std::string> apiLog;
  unsigned apiCalls = 0;
  /// Protection set by VirtualProtect, per page.
  std::map<uint64_t, uint32_t> pageProtection;

private:
  void api(uint64_t addr);
  uint64_t moduleHandle(std::string name);
  uint64_t ensureSyntheticModule(const std::string &dllLower);
  uint64_t heapAlloc(uint64_t size);
  /// A NUL-terminated copy of `text` (two NULs at the end) on the heap.
  uint64_t staticString(const std::string &text, bool wide);
  std::string readString(uint64_t a, bool wide);
  uint64_t reg(int r);
  void setReg(int r, uint64_t v);
  void write64(uint64_t a, uint64_t v);
  void stop(const std::string &why);
  static void onThunk(uc_struct *uc, uint64_t addr, uint32_t size, void *self);

  uc_struct *uc;
  uint64_t imageBase;
  MapFn map;
  std::map<uint64_t, std::string> names;   // thunk -> "dll!name"
  std::map<std::string, uint64_t> byName;
  std::map<std::string, uint64_t> modules; // lower-case name -> handle
  std::map<uint64_t, std::string> moduleNames;
  std::map<uint64_t, uint64_t> moduleNextThunk; // module base -> next thunk VA
  uint64_t nextThunk = kThunkBase;
  uint64_t heapTop = kHeapBase;
  uint64_t heapNext = 0, heapChunkLeft = 0;
  std::map<uint64_t, uint64_t> heapSizes;
  std::map<uint64_t, uint64_t> tls;
  uint64_t nextTls = 1;
};

} // namespace kraftwerk

#endif
