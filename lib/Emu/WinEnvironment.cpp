//===- WinEnvironment.cpp - Minimal Windows user mode on Unicorn ----------===//
//
// - TEB at kTeb (gs base): self pointer at +0x30, PEB pointer at +0x60.
//   PEB: BeingDebugged (+0x2) = 0, ImageBaseAddress (+0x10), no loader
//   module list (Ldr = 0).
// - API functions are one-byte `ret` thunks; a code hook runs the API
//   before the `ret`: LoadLibrary*/GetModuleHandle* (fake module handles),
//   GetProcAddress (a thunk per "dll!name"), VirtualProtect (recorded per
//   page), VirtualAlloc/VirtualFree, IsDebuggerPresent,
//   CheckRemoteDebuggerPresent, process/thread ids and handles, tick and
//   performance counters, GetSystemTimeAsFileTime, Get/SetLastError,
//   CloseHandle, Sleep, FlushInstructionCache, a heap (GetProcessHeap,
//   HeapAlloc/ReAlloc/Free/Size; a bump allocator), file search that finds
//   nothing, critical sections (no-ops), TLS/FLS slots, InitializeSListHead,
//   C runtime start-up (startup info, the command line, an empty
//   environment, module file name, standard handles as consoles, code page
//   1252 with Latin-1 conversions), and console/file output (accepted,
//   logged).
//   ExitProcess/TerminateProcess and any other API stop emulation (onStop).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Emu/WinEnvironment.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Object/COFF.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"

#include <unicorn/unicorn.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <set>

using namespace llvm;
using namespace kraftwerk;

WinEnvironment::WinEnvironment(uc_engine *uc, uint64_t imageBase, MapFn map)
    : uc(uc), imageBase(imageBase), map(std::move(map)) {}

uint64_t WinEnvironment::reg(int r) {
  uint64_t v = 0;
  uc_reg_read(uc, r, &v);
  return v;
}
void WinEnvironment::setReg(int r, uint64_t v) { uc_reg_write(uc, r, &v); }
void WinEnvironment::write64(uint64_t a, uint64_t v) {
  uc_mem_write(uc, a, &v, 8);
}

std::string WinEnvironment::readString(uint64_t a, bool wide) {
  std::string s;
  for (unsigned i = 0; i < 512; ++i) {
    uint16_t c = 0;
    if (uc_mem_read(uc, a + i * (wide ? 2 : 1), &c, wide ? 2 : 1) !=
        UC_ERR_OK)
      break;
    if (!c)
      break;
    s.push_back(char(c));
  }
  return s;
}

void WinEnvironment::stop(const std::string &why) {
  if (onStop)
    onStop(why);
  uc_emu_stop(uc);
}

Error WinEnvironment::setup() {
  if (!map(kTeb, kTebRegion))
    return createStringError("cannot map the TEB/PEB");
  std::vector<uint8_t> zeros(kTebRegion, 0);
  uc_mem_write(uc, kTeb, zeros.data(), zeros.size());
  write64(kTeb + 0x30, kTeb);
  write64(kTeb + 0x60, kPeb);
  write64(kPeb + 0x10, imageBase);
  if (!map(kThunkBase, kThunkSize))
    return createStringError("cannot map the API thunks");
  std::vector<uint8_t> rets(kThunkSize, 0xC3);
  uc_mem_write(uc, kThunkBase, rets.data(), rets.size());
  uc_hook h;
  if (uc_hook_add(uc, &h, UC_HOOK_CODE, (void *)&WinEnvironment::onThunk,
                  this, kThunkBase, kThunkBase + kThunkSize - 1) != UC_ERR_OK)
    return createStringError("cannot hook the API thunks");
  return Error::success();
}

namespace {

bool isKernelModule(StringRef dllLower) {
  return dllLower == "ntoskrnl.exe" || dllLower == "hal.dll" ||
         dllLower.ends_with(".sys");
}

std::vector<std::string> loadSystemExportNames(StringRef dllLower) {
  static const char *const kSysDirs[] = {
      "/usr/lib/wine/x86_64-windows",
      "/usr/lib64/wine/x86_64-windows",
      "/usr/local/lib/wine/x86_64-windows",
  };
  SmallVector<std::string, 2> candidates;
  candidates.push_back(dllLower.str());
  if (dllLower == "fwpkclnt.sys")
    candidates.push_back("fwpuclnt.dll");

  std::vector<std::string> out;
  for (const char *dir : kSysDirs) {
    for (const std::string &cand : candidates) {
      std::string path = std::string(dir) + "/" + cand;
      if (!sys::fs::exists(path))
        continue;
      auto buf = MemoryBuffer::getFile(path, /*IsText=*/false,
                                       /*RequiresNullTerminator=*/false);
      if (!buf)
        continue;
      auto obj = object::ObjectFile::createCOFFObjectFile(
          (*buf)->getMemBufferRef());
      if (!obj) {
        consumeError(obj.takeError());
        continue;
      }
      for (const object::ExportDirectoryEntryRef &e :
           (*obj)->export_directories()) {
        StringRef sym;
        if (!errorToBool(e.getSymbolName(sym)) && !sym.empty())
          out.push_back(sym.str());
      }
      if (!out.empty())
        break;
    }
    if (!out.empty())
      break;
  }
  // fwpkclnt.sys (kernel WFP) also exports Fwps* callout/injection APIs that
  // user-mode fwpuclnt.dll does not include.
  if (dllLower == "fwpkclnt.sys") {
    static const char *const kFwpKernelExports[] = {
        "FwpmBfeStateGet0",
        "FwpmBfeStateSubscribeChanges0",
        "FwpmBfeStateUnsubscribeChanges0",
        "FwpsAcquireClassifyContext0",
        "FwpsAcquireWritableLayerDataPointer0",
        "FwpsAleEndpointCreateEnumHandle0",
        "FwpsAleEndpointDestroyEnumHandle0",
        "FwpsAleEndpointEnum0",
        "FwpsAleEndpointGetById0",
        "FwpsAllocateCloneNetBufferList0",
        "FwpsAllocateDeepCloneNetBufferList0",
        "FwpsAllocateNetBufferAndNetBufferList0",
        "FwpsApplyModifiedLayerData0",
        "FwpsCalloutRegister0",
        "FwpsCalloutRegister1",
        "FwpsCalloutRegister2",
        "FwpsCalloutRegister3",
        "FwpsCalloutUnregisterById0",
        "FwpsCalloutUnregisterByKey0",
        "FwpsClassifyOptionSet0",
        "FwpsCompleteClassify0",
        "FwpsCompleteOperation0",
        "FwpsConstructIpHeaderForTransportPacket0",
        "FwpsCopyStreamDataToBuffer0",
        "FwpsDereferenceNetBufferList0",
        "FwpsDiscardClonedStreamData0",
        "FwpsFlowAbort0",
        "FwpsFlowAssociateContext0",
        "FwpsFlowRemoveContext0",
        "FwpsFreeCloneNetBufferList0",
        "FwpsFreeMemory0",
        "FwpsFreeNetBufferList0",
        "FwpsGetPacketListSecurityInformation0",
        "FwpsInjectForwardAsync0",
        "FwpsInjectMacReceiveAsync0",
        "FwpsInjectMacSendAsync0",
        "FwpsInjectNetworkReceiveAsync0",
        "FwpsInjectNetworkSendAsync0",
        "FwpsInjectTransportReceiveAsync0",
        "FwpsInjectTransportSendAsync0",
        "FwpsInjectTransportSendAsync1",
        "FwpsInjectionHandleCreate0",
        "FwpsInjectionHandleDestroy0",
        "FwpsOpenToken0",
        "FwpsPendClassify0",
        "FwpsPendOperation0",
        "FwpsQueryConnectionRedirectState0",
        "FwpsQueryPacketInjectionState0",
        "FwpsRedirectHandleCreate0",
        "FwpsRedirectHandleDestroy0",
        "FwpsReferenceNetBufferList0",
        "FwpsReleaseClassifyContext0",
        "FwpsStreamContinue0",
        "FwpsStreamInjectAsync0",
    };
    for (const char *s : kFwpKernelExports)
      out.push_back(s);
  }
  return out;
}

} // namespace

uint64_t WinEnvironment::ensureSyntheticModule(const std::string &dllLower) {
  uint64_t base = moduleHandle(dllLower);
  if (moduleNextThunk.count(base))
    return base;
  if (!map(base, kModuleStride))
    return 0;
  std::vector<uint8_t> image(kModuleStride, 0);
  std::memset(image.data() + kModuleThunkOff, 0xC3,
              kModuleStride - kModuleThunkOff);

  std::vector<std::string> exports = loadSystemExportNames(dllLower);
  std::sort(exports.begin(), exports.end());
  exports.erase(std::unique(exports.begin(), exports.end()), exports.end());

  // Cap export count so tables + strings fit comfortably inside kModuleThunkOff.
  uint64_t nextT = base + kModuleThunkOff;
  std::vector<std::pair<std::string, uint32_t>> entries;
  entries.reserve(exports.size());
  for (const std::string &sym : exports) {
    if (nextT + 16 > base + kModuleStride)
      break;
    uint64_t t = nextT;
    nextT += 16;
    std::string full = dllLower + "!" + sym;
    names[t] = full;
    byName[full] = t;
    entries.push_back({sym, uint32_t(t - base)});
  }
  moduleNextThunk[base] = nextT;

  auto w16 = [&](size_t off, uint16_t v) { std::memcpy(&image[off], &v, 2); };
  auto w32 = [&](size_t off, uint32_t v) { std::memcpy(&image[off], &v, 4); };
  image[0] = 'M';
  image[1] = 'Z';
  w32(0x3C, 0x80);
  image[0x80] = 'P';
  image[0x81] = 'E';
  w16(0x84, 0x8664); // AMD64
  w16(0x86, 1);      // NumberOfSections
  w16(0x94, 0xF0);   // SizeOfOptionalHeader
  w16(0x96, 0x2022); // Characteristics
  w16(0x98, 0x020B); // PE32+ Magic
  w32(0x98 + 0x38, uint32_t(kModuleStride)); // SizeOfImage
  w32(0x98 + 0x3C, 0x1000);                  // SizeOfHeaders
  w32(0x98 + 0x6C, 16);                      // NumberOfRvaAndSizes

  size_t expOff = 0x200;
  size_t n = entries.size();
  size_t nameOff = expOff + 0x40;
  std::memcpy(&image[nameOff], dllLower.c_str(),
              std::min<size_t>(dllLower.size() + 1, 63));
  size_t funcsOff = (nameOff + 64 + 15) & ~size_t(15);
  size_t namesOff = funcsOff + n * 4;
  size_t ordsOff = namesOff + n * 4;
  size_t strsOff = (ordsOff + n * 2 + 15) & ~size_t(15);

  size_t curStr = strsOff;
  size_t written = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t len = entries[i].first.size() + 1;
    if (curStr + len > kModuleThunkOff)
      break;
    w32(funcsOff + i * 4, entries[i].second);
    w32(namesOff + i * 4, uint32_t(curStr));
    w16(ordsOff + i * 2, uint16_t(i));
    std::memcpy(&image[curStr], entries[i].first.c_str(), len);
    curStr += len;
    ++written;
  }

  w32(0x98 + 0x70, uint32_t(expOff));               // Export Dir RVA
  w32(0x98 + 0x74, uint32_t(curStr - expOff));      // Export Dir Size
  w32(expOff + 0x0C, uint32_t(nameOff));            // Name RVA
  w32(expOff + 0x10, 1);                            // Base
  w32(expOff + 0x14, uint32_t(written));            // NumberOfFunctions
  w32(expOff + 0x18, uint32_t(written));            // NumberOfNames
  w32(expOff + 0x1C, uint32_t(funcsOff));           // AddressOfFunctions
  w32(expOff + 0x20, uint32_t(namesOff));           // AddressOfNames
  w32(expOff + 0x24, uint32_t(ordsOff));            // AddressOfNameOrdinals

  uc_mem_write(uc, base, image.data(), image.size());
  uc_hook mh;
  uc_hook_add(uc, &mh, UC_HOOK_CODE, (void *)&WinEnvironment::onThunk, this,
              base + kModuleThunkOff, base + kModuleStride - 1);
  return base;
}

uint64_t WinEnvironment::thunkFor(const std::string &name) {
  auto [dllRaw, symRaw] = StringRef(name).split('!');
  if (!symRaw.empty()) {
    std::string dllLower = dllRaw.lower();
    std::string key = dllLower + "!" + symRaw.str();
    if (isKernelModule(dllLower))
      ensureSyntheticModule(dllLower);
    if (auto it = byName.find(key); it != byName.end())
      return it->second;
    if (auto it = byName.find(name); it != byName.end())
      return it->second;
    if (isKernelModule(dllLower)) {
      uint64_t base = ensureSyntheticModule(dllLower);
      if (base && moduleNextThunk[base] + 16 <= base + kModuleStride) {
        uint64_t t = moduleNextThunk[base];
        moduleNextThunk[base] += 16;
        byName[key] = t;
        byName[name] = t;
        names[t] = name;
        return t;
      }
    }
  }
  auto it = byName.find(name);
  if (it != byName.end())
    return it->second;
  uint64_t t = nextThunk;
  nextThunk += 16;
  byName[name] = t;
  names[t] = name;
  return t;
}

void WinEnvironment::adoptThunks(const std::map<uint64_t, std::string> &t) {
  std::set<uint64_t> extraModBases;
  for (const auto &[addr, name] : t) {
    names[addr] = name;
    byName[name] = addr;
    if (addr >= kThunkBase && addr < kThunkBase + kThunkSize)
      nextThunk = std::max(nextThunk, addr + 16);
    else if (addr >= kModuleBase && addr < kModuleBase + 0x10000000ull)
      extraModBases.insert(kModuleBase +
                           ((addr - kModuleBase) / kModuleStride) *
                               kModuleStride);
  }
  for (uint64_t base : extraModBases) {
    if (moduleNextThunk.count(base))
      continue;
    if (!map(base, kModuleStride))
      continue;
    std::vector<uint8_t> rets(kModuleStride, 0xC3);
    uc_mem_write(uc, base, rets.data(), rets.size());
    uc_hook mh;
    uc_hook_add(uc, &mh, UC_HOOK_CODE, (void *)&WinEnvironment::onThunk, this,
                base + kModuleThunkOff, base + kModuleStride - 1);
    moduleNextThunk[base] = base + kModuleStride;
  }
}

uint64_t WinEnvironment::heapAlloc(uint64_t size) {
  uint64_t rounded = (std::max<uint64_t>(size, 1) + 15) & ~15ull;
  if (heapChunkLeft < rounded) {
    uint64_t chunk = std::max<uint64_t>(rounded, 0x100000);
    chunk = (chunk + kPage - 1) & ~(kPage - 1);
    if (!map(heapTop, chunk))
      return 0;
    heapNext = heapTop;
    heapChunkLeft = chunk;
    heapTop += chunk + kPage;
  }
  uint64_t at = heapNext;
  heapNext += rounded;
  heapChunkLeft -= rounded;
  heapSizes[at] = size;
  return at;
}

uint64_t WinEnvironment::staticString(const std::string &text, bool wide) {
  uint64_t at = heapAlloc((text.size() + 2) * (wide ? 2 : 1));
  for (size_t i = 0; i <= text.size() + 1; ++i) {
    uint16_t c = i < text.size() ? uint8_t(text[i]) : 0;
    uc_mem_write(uc, at + i * (wide ? 2 : 1), &c, wide ? 2 : 1);
  }
  return at;
}

uint64_t WinEnvironment::moduleHandle(std::string name) {
  name = StringRef(name).lower();
  if (!StringRef(name).contains('.'))
    name += ".dll";
  auto it = modules.find(name);
  if (it != modules.end())
    return it->second;
  uint64_t h = kModuleBase + modules.size() * 0x100000;
  modules[name] = h;
  moduleNames[h] = name;
  return h;
}

void WinEnvironment::onThunk(uc_engine *, uint64_t addr, uint32_t,
                             void *self) {
  static_cast<WinEnvironment *>(self)->api(addr);
}

void WinEnvironment::api(uint64_t addr) {
  if (addr == kExitThunk) {
    stop("the entry point returned");
    return;
  }
  auto it = names.find(addr);
  if (it == names.end()) {
    stop(formatv("call into an unassigned thunk at {0:x}", addr).str());
    return;
  }
  ++apiCalls;
  const std::string full = it->second;
  StringRef fn = StringRef(full).rsplit('!').second;
  if (fn.empty())
    fn = full;
  uint64_t a1 = reg(UC_X86_REG_RCX), a2 = reg(UC_X86_REG_RDX),
           a3 = reg(UC_X86_REG_R8), a4 = reg(UC_X86_REG_R9);
  std::string log = full;
  uint64_t ret = 0;

  // APIs that only return a constant here.
  static const std::map<std::string, uint64_t> constants = {
      {"GetCurrentPackageId", 15700}, // APPMODEL_ERROR_NO_PACKAGE
      {"AreFileApisANSI", 1},
      {"SetConsoleCtrlHandler", 1},
      {"GetConsoleCP", 437},
      {"GetConsoleOutputCP", 437},
      {"SetErrorMode", 0},
      {"GetUserDefaultLCID", 0x409},
      {"IsValidLocale", 1},
      {"EncodePointer", ~0ull}, // replaced by the argument below
      {"DecodePointer", ~0ull},
      {"RtlEncodePointer", ~0ull},
      {"RtlDecodePointer", ~0ull},
      {"FlushFileBuffers", 1},
      {"SetStdHandle", 1},
      {"GetFileSizeEx", 0},
  };
  if (auto c = constants.find(fn.str()); c != constants.end()) {
    ret = c->second == ~0ull ? a1 : c->second;
    apiLog.push_back(log);
    setReg(UC_X86_REG_RAX, ret);
    return;
  }

  if (fn == "LoadLibraryA" || fn == "LoadLibraryW" || fn == "LoadLibraryExA" ||
      fn == "LoadLibraryExW" || fn == "GetModuleHandleA" ||
      fn == "GetModuleHandleW") {
    bool wide = fn.ends_with("W");
    if (!a1) {
      ret = imageBase;
      log += "(NULL)";
    } else {
      std::string name = readString(a1, wide);
      ret = moduleHandle(name);
      log += "(" + name + ")";
    }
  } else if (fn == "GetModuleHandleExA" || fn == "GetModuleHandleExW") {
    // (flags, name, &module); FROM_ADDRESS (4): the image.
    uint64_t h = imageBase;
    if (a2 && !(a1 & 4)) {
      std::string name = readString(a2, fn.ends_with("W"));
      h = moduleHandle(name);
      log += "(" + name + ")";
    }
    if (a3)
      write64(a3, h);
    ret = 1;
  } else if (fn == "GetProcAddress") {
    auto mod = moduleNames.find(a1);
    std::string dll = mod != moduleNames.end() ? mod->second : "?";
    std::string name =
        a2 < 0x10000 ? "#" + std::to_string(a2) : readString(a2, false);
    ret = thunkFor(dll + "!" + name);
    log += "(" + dll + ", " + name + ")";
  } else if (fn == "VirtualProtect") {
    for (uint64_t p = a1 & ~(kPage - 1); p < a1 + a2; p += kPage)
      pageProtection[p] = uint32_t(a3);
    if (a4)
      uc_mem_write(uc, a4, "\x20\0\0\0", 4); // old: PAGE_EXECUTE_READ
    ret = 1;
    log += formatv("({0:x}, {1:x}, {2:x})", a1, a2, a3).str();
  } else if (fn == "VirtualAlloc") {
    uint64_t size = (a2 + kPage - 1) & ~(kPage - 1);
    uint64_t at = a1 ? (a1 & ~(kPage - 1)) : heapTop;
    if (!map(at, size) && !a1) {
      stop("VirtualAlloc failed");
      return;
    }
    if (!a1)
      heapTop += size + kPage;
    ret = at;
    log += formatv("({0:x}, {1:x}) = {2:x}", a1, a2, at).str();
  } else if (fn == "VirtualFree" || fn == "CloseHandle" ||
             fn == "FlushInstructionCache") {
    ret = 1;
  } else if (fn == "IoAllocateMdl") {
    // Kernel MDL remapping idiom used by packed drivers (e.g. VMProtect)
    // to write into read-only sections.
    uint64_t mdl = heapAlloc(64);
    write64(mdl + 0x18, a1); // MappedSystemVa / original VA
    write64(mdl + 0x20, a1 & ~(kPage - 1));
    uint32_t byteOff = uint32_t(a1 & (kPage - 1));
    uint32_t byteCount = uint32_t(a2);
    uc_mem_write(uc, mdl + 0x28, &byteCount, 4);
    uc_mem_write(uc, mdl + 0x2c, &byteOff, 4);
    ret = mdl;
    log += formatv("({0:x}, {1:x}) = {2:x}", a1, a2, mdl).str();
  } else if (fn == "MmMapLockedPagesSpecifyCache") {
    uint64_t va = 0;
    uint32_t byteCount = 0;
    uc_mem_read(uc, a1 + 0x18, &va, 8);
    uc_mem_read(uc, a1 + 0x28, &byteCount, 4);
    for (uint64_t p = va & ~(kPage - 1); p < va + byteCount; p += kPage)
      pageProtection[p] = 0x40; // PAGE_EXECUTE_READWRITE
    ret = va;
    log += formatv("({0:x}) = {1:x}", a1, va).str();
  } else if (fn == "MmUnlockPages" || fn == "IoFreeMdl") {
    // Releasing the temporary MDL mapping restores the image's original
    // section protections (.text/.rdata/.pdata return to read-only).
    uint64_t va = 0;
    uint32_t byteCount = 0;
    if (a1 && uc_mem_read(uc, a1 + 0x18, &va, 8) == UC_ERR_OK &&
        uc_mem_read(uc, a1 + 0x28, &byteCount, 4) == UC_ERR_OK && byteCount) {
      for (uint64_t p = va & ~(kPage - 1); p < va + byteCount; p += kPage)
        pageProtection.erase(p);
    }
    ret = 0;
  } else if (fn == "MmProbeAndLockPages" || fn == "MmUnmapLockedPages" ||
             fn == "ExFreePool" || fn == "ExFreePoolWithTag") {
    ret = 0;
  } else if (fn == "DbgPrint" || fn == "DbgPrintEx") {
    std::string s1 = a1 ? readString(a1, false) : "";
    bool wide2 = StringRef(s1).contains("%S") || StringRef(s1).contains("%ws");
    std::string s2 = a2 ? readString(a2, wide2) : "";
    log += "(\"" + s1 + "\", \"" + s2 + "\")";
    ret = 0;
  } else if (fn == "ExAllocatePool" || fn == "ExAllocatePoolWithTag" ||
             fn == "ExAllocatePool2") {
    ret = heapAlloc(a2);
    log += formatv("({0}, {1:x}) = {2:x}", a1, a2, ret).str();
  } else if (fn == "NtQuerySystemInformation" ||
             fn == "ZwQuerySystemInformation") {
    uint32_t cls = uint32_t(a1);
    if (cls == 11 /* SystemModuleInformation */) {
      struct ModEntry {
        std::string path;
        uint64_t base;
        uint32_t size;
      };
      std::vector<ModEntry> mods;
      for (const auto &[mname, mbase] : modules) {
        std::string p =
            StringRef(mname).ends_with(".sys")
                ? ("\\SystemRoot\\System32\\drivers\\" + mname)
                : ("\\SystemRoot\\system32\\" + mname);
        mods.push_back({std::move(p), mbase, uint32_t(kModuleStride)});
      }
      if (imageBase)
        mods.push_back({"\\SystemRoot\\System32\\drivers\\driver.sys", imageBase,
                        0x200000});
      constexpr uint32_t kEntrySize = 0x128;
      uint32_t count = uint32_t(mods.size());
      uint32_t needed = 8 + count * kEntrySize;
      if (a4)
        uc_mem_write(uc, a4, &needed, 4);
      if (!a2 || uint32_t(a3) < needed) {
        ret = 0xC0000004ull; // STATUS_INFO_LENGTH_MISMATCH
      } else {
        std::vector<uint8_t> buf(needed, 0);
        std::memcpy(buf.data(), &count, 4);
        for (uint32_t i = 0; i < count; ++i) {
          uint8_t *e = buf.data() + 8 + i * kEntrySize;
          StringRef path(mods[i].path);
          size_t slash = path.rfind('\\');
          uint16_t offName = uint16_t(slash == StringRef::npos ? 0 : slash + 1);
          std::memcpy(e + 0x10, &mods[i].base, 8);
          std::memcpy(e + 0x18, &mods[i].size, 4);
          std::memcpy(e + 0x20, &i, 2);
          std::memcpy(e + 0x26, &offName, 2);
          std::memcpy(e + 0x28, path.data(), std::min<size_t>(path.size(), 255));
        }
        uc_mem_write(uc, a2, buf.data(), buf.size());
        ret = 0; // STATUS_SUCCESS
      }
      log += formatv("(11, {0:x}, {1:x}) = {2:x}", a2, a3, ret).str();
    } else {
      log += formatv("({0}, {1:x}, {2:x}, {3:x})", cls, a2, a3, a4).str();
      apiLog.push_back(log);
      stop("unknown API " + full + " class " + std::to_string(cls));
      return;
    }
  } else if (fn == "IsDebuggerPresent" || fn == "GetLastError" ||
             fn == "SetLastError" || fn == "Sleep") {
    ret = 0;
  } else if (fn == "CheckRemoteDebuggerPresent") {
    if (a2)
      uc_mem_write(uc, a2, "\0\0\0\0", 4);
    ret = 1;
  } else if (fn == "GetCurrentProcess") {
    ret = ~0ull;
  } else if (fn == "GetCurrentThread") {
    ret = ~1ull;
  } else if (fn == "GetCurrentProcessId") {
    ret = 0x1000;
  } else if (fn == "GetCurrentThreadId") {
    ret = 0x1004;
  } else if (fn == "GetTickCount" || fn == "GetTickCount64") {
    ret = 0x100000;
  } else if (fn == "QueryPerformanceCounter" ||
             fn == "QueryPerformanceFrequency") {
    if (a1)
      write64(a1, 1000000);
    ret = 1;
  } else if (fn == "GetSystemTimeAsFileTime") {
    if (a1)
      write64(a1, 0);
  } else if (fn == "GetProcessHeap" || fn == "HeapCreate") {
    ret = 0x0000720F00000000ull; // a heap handle; allocations ignore it
  } else if (fn == "HeapAlloc" || fn == "HeapReAlloc") {
    bool re = fn == "HeapReAlloc";
    uint64_t size = re ? a4 : a3;
    uint64_t at = heapAlloc(size);
    if (!at) {
      stop("heap exhausted");
      return;
    }
    if (re && a3) {
      auto old = heapSizes.find(a3);
      uint64_t n = old != heapSizes.end() ? std::min(old->second, size) : 0;
      std::vector<uint8_t> tmp(n);
      uc_mem_read(uc, a3, tmp.data(), n);
      uc_mem_write(uc, at, tmp.data(), n);
    }
    ret = at;
    log += formatv("({0:x}) = {1:x}", size, at).str();
  } else if (fn == "HeapFree" || fn == "HeapDestroy") {
    ret = 1;
  } else if (fn == "HeapSize") {
    auto it2 = heapSizes.find(a3);
    ret = it2 != heapSizes.end() ? it2->second : ~0ull;
  } else if (fn == "FindFirstFileExA" || fn == "FindFirstFileExW" ||
             fn == "FindFirstFileA" || fn == "FindFirstFileW") {
    ret = ~0ull; // INVALID_HANDLE_VALUE: nothing found
  } else if (fn == "FindNextFileA" || fn == "FindNextFileW") {
    ret = 0;
  } else if (fn == "FindClose" || fn == "InitializeCriticalSectionAndSpinCount" ||
             fn == "InitializeCriticalSectionEx" || fn == "TlsFree" ||
             fn == "FlsFree" || fn == "TlsSetValue" || fn == "FlsSetValue") {
    if (fn == "TlsSetValue" || fn == "FlsSetValue")
      tls[a1] = a2;
    ret = 1;
  } else if (fn == "EnterCriticalSection" || fn == "LeaveCriticalSection" ||
             fn == "DeleteCriticalSection" ||
             fn == "InitializeCriticalSection" || fn == "InitializeSListHead") {
    ret = 0;
  } else if (fn == "TlsAlloc" || fn == "FlsAlloc") {
    ret = nextTls++;
  } else if (fn == "TlsGetValue" || fn == "FlsGetValue") {
    ret = tls.count(a1) ? tls[a1] : 0;
  } else if (fn == "GetStartupInfoW" || fn == "GetStartupInfoA") {
    std::vector<uint8_t> z(104, 0);
    z[0] = 104; // cb
    uc_mem_write(uc, a1, z.data(), z.size());
  } else if (fn == "GetCommandLineA" || fn == "GetCommandLineW") {
    ret = staticString(commandLine, fn.ends_with("W"));
  } else if (fn == "GetEnvironmentStringsW" || fn == "GetEnvironmentStrings" ||
             fn == "GetEnvironmentStringsA") {
    ret = staticString("", fn.ends_with("W")); // empty block: two NULs
  } else if (fn == "FreeEnvironmentStringsW" ||
             fn == "FreeEnvironmentStringsA") {
    ret = 1;
  } else if (fn == "GetModuleFileNameA" || fn == "GetModuleFileNameW") {
    bool wide = fn.ends_with("W");
    std::string path = "C:\\prog.exe";
    uint64_t n = std::min<uint64_t>(path.size(), a3 ? a3 - 1 : 0);
    for (uint64_t i = 0; i <= n; ++i) {
      uint16_t c = i < n ? uint8_t(path[i]) : 0;
      uc_mem_write(uc, a2 + i * (wide ? 2 : 1), &c, wide ? 2 : 1);
    }
    ret = n;
  } else if (fn == "GetStdHandle") {
    ret = 0x100 + (a1 & 0xff); // fake console handles
  } else if (fn == "GetFileType") {
    ret = 2; // FILE_TYPE_CHAR
  } else if (fn == "GetConsoleMode") {
    if (a2)
      uc_mem_write(uc, a2, "\x07\0\0\0", 4);
    ret = 1;
  } else if (fn == "SetUnhandledExceptionFilter" ||
             fn == "IsProcessorFeaturePresent" || fn == "GetOEMCP") {
    ret = fn == "GetOEMCP" ? 437 : 0;
  } else if (fn == "GetACP") {
    ret = 1252;
  } else if (fn == "IsValidCodePage") {
    ret = 1;
  } else if (fn == "GetCPInfo") {
    std::vector<uint8_t> z(20, 0);
    z[0] = 1;       // MaxCharSize
    z[4] = '?';     // DefaultChar
    uc_mem_write(uc, a2, z.data(), z.size());
    ret = 1;
  } else if (fn == "MultiByteToWideChar" || fn == "WideCharToMultiByte") {
    // Latin-1 both ways; a4/a3 are the source and its length (-1: to NUL).
    bool toWide = fn == "MultiByteToWideChar";
    uint64_t src = a3;
    int64_t len = int64_t(int32_t(a4));
    uint64_t dst = 0, cap = 0;
    uint64_t sp = reg(UC_X86_REG_RSP);
    uc_mem_read(uc, sp + 0x28, &dst, 8);
    uc_mem_read(uc, sp + 0x30, &cap, 8);
    cap = uint32_t(cap);
    std::vector<uint16_t> chars;
    for (int64_t i = 0; len < 0 || i < len; ++i) {
      uint16_t c = 0;
      uc_mem_read(uc, src + i * (toWide ? 1 : 2), &c, toWide ? 1 : 2);
      chars.push_back(c);
      if (len < 0 && !c)
        break;
      if (chars.size() > 1 << 20)
        break;
    }
    if (dst && cap)
      for (size_t i = 0; i < chars.size() && i < cap; ++i)
        uc_mem_write(uc, dst + i * (toWide ? 2 : 1), &chars[i],
                     toWide ? 2 : 1);
    ret = chars.size();
  } else if (fn == "WriteFile" || fn == "WriteConsoleW" ||
             fn == "WriteConsoleA") {
    // Pretend everything was written (a4: bytes/chars written).
    if (a4)
      uc_mem_write(uc, a4, &a3, 4);
    ret = 1;
    std::string text = fn == "WriteConsoleW" ? readString(a2, true)
                                             : readString(a2, false);
    log += "(\"" + text.substr(0, std::min<size_t>(text.size(), a3)) + "\")";
  } else if (fn == "GetStringTypeW") {
    // (CT_CTYPE1, src, count, types): C1 classes of Latin-1 characters.
    int64_t n = int64_t(int32_t(a3));
    for (int64_t i = 0; n < 0 || i < n; ++i) {
      uint16_t c = 0;
      uc_mem_read(uc, a2 + 2 * i, &c, 2);
      if (n < 0 && !c)
        break;
      uint16_t t = 0;
      if (c < 256) {
        if (isupper(c)) t |= 0x001;
        if (islower(c)) t |= 0x002;
        if (isdigit(c)) t |= 0x004;
        if (isspace(c)) t |= 0x008;
        if (ispunct(c)) t |= 0x010;
        if (iscntrl(c)) t |= 0x020;
        if (c == ' ' || c == '\t') t |= 0x040;
        if (isxdigit(c)) t |= 0x080;
        if (isalpha(c)) t |= 0x100;
      }
      uc_mem_write(uc, a4 + 2 * i, &t, 2);
      if (i > (1 << 20))
        break;
    }
    ret = 1;
  } else if (fn == "LCMapStringW" || fn == "LCMapStringEx") {
    // (locale, flags, src, srcLen, dst, dstLen[, ...]): copy with case
    // mapping (LCMAP_LOWERCASE 0x100, LCMAP_UPPERCASE 0x200).
    uint64_t sp = reg(UC_X86_REG_RSP);
    uint64_t dst = 0, cap = 0;
    uc_mem_read(uc, sp + 0x28, &dst, 8);
    uc_mem_read(uc, sp + 0x30, &cap, 8);
    cap = uint32_t(cap);
    int64_t n = int64_t(int32_t(a4));
    std::vector<uint16_t> out;
    for (int64_t i = 0; n < 0 || i < n; ++i) {
      uint16_t c = 0;
      uc_mem_read(uc, a3 + 2 * i, &c, 2);
      if (c < 256 && (a2 & 0x100)) c = uint16_t(tolower(c));
      if (c < 256 && (a2 & 0x200)) c = uint16_t(toupper(c));
      out.push_back(c);
      if ((n < 0 && !c) || out.size() > (1u << 20))
        break;
    }
    if (dst && cap)
      for (size_t i = 0; i < out.size() && i < cap; ++i)
        uc_mem_write(uc, dst + 2 * i, &out[i], 2);
    ret = out.size();
  } else if (fn == "ExitProcess" || fn == "TerminateProcess") {
    apiLog.push_back(log);
    stop("the program exited (" + fn.str() + ")");
    return;
  } else {
    log += formatv("({0:x}, {1:x}, {2:x}, {3:x})", a1, a2, a3, a4).str();
    apiLog.push_back(log);
    stop("unknown API " + full);
    return;
  }
  apiLog.push_back(log);
  setReg(UC_X86_REG_RAX, ret);
}
