//===- BinaryImage.h - Loaded executable image -----------------*- C++ -*-===//

#ifndef KRAFTWERK_SUPPORT_BINARYIMAGE_H
#define KRAFTWERK_SUPPORT_BINARYIMAGE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <optional>
#include <string>
#include <vector>

namespace llvm::object {
class COFFObjectFile;
class MachOObjectFile;
}

namespace kraftwerk {

/// A flat view of an executable's mapped segments and symbols. Works for
/// ELF, PE/COFF and Mach-O through llvm::object.
class BinaryImage {
public:
  enum class Arch { X86_64, AArch64, Unknown, X86_32, ARM };

  struct Segment {
    uint64_t addr = 0;
    std::vector<uint8_t> bytes; // size == mapped size (zero-filled bss)
    bool executable = false;
    bool writable = false;
    std::string name; // section name (".text"), empty if unknown
  };

  static llvm::Expected<BinaryImage> load(llvm::StringRef path);
  /// A single executable segment of raw x86-64 code (tests, shellcode).
  static BinaryImage fromBytes(uint64_t addr, std::vector<uint8_t> bytes,
                               Arch arch = Arch::X86_64);

  Arch arch() const { return archKind; }
  /// PE/COFF (else ELF or Mach-O).
  bool isPE() const { return peFormat; }
  /// Mach-O (macOS, iOS).
  bool isMachO() const { return machoFormat; }
  /// Which slice of a universal (fat) Mach-O file load() takes: an arch
  /// name as lipo prints it ("arm64", "arm64e", "x86_64"); empty picks
  /// arm64, then arm64e, then x86_64, then the first slice. Process-wide
  /// (set once by the tools' --slice option).
  static void setPreferredSlice(llvm::StringRef arch);
  /// What the loader wants the user to know: the slice it took from a fat
  /// file, encrypted text (App Store binaries), ... One line each.
  const std::vector<std::string> &loadNotes() const { return notes; }
  /// ARM: code at `addr` is Thumb (T32); else A32. From the function
  /// symbols (bit 0 / mapping symbols $t) and code pointers seen.
  bool isThumb(uint64_t addr) const;
  /// ARM: the ELF header says hard-float (EF_ARM_ABI_FLOAT_HARD).
  bool armHardFloat() const { return hardFloat; }
  void markThumb(uint64_t addr) { thumbStarts.insert(addr); }
  /// ARM: the instruction set a direct branch or call implies for its
  /// target (bl keeps it, blx switches), noted while code is decoded; used
  /// by isThumb when no symbol says otherwise (stripped libraries).
  void noteCodeMode(uint64_t addr, bool thumb) const {
    codeModes.try_emplace(addr, thumb);
  }
  /// ARM mapping symbols in address order: 't' (Thumb), 'a' (ARM), 'd'
  /// (data) from each address on.
  const std::map<uint64_t, char> &armMapping() const { return mapping; }
  const std::vector<Segment> &segments() const { return segs; }

  /// Bytes from `addr` to the end of its segment, or empty if unmapped.
  llvm::ArrayRef<uint8_t> bytesAt(uint64_t addr) const;
  bool isExecutable(uint64_t addr) const;
  /// Name of the imported function whose pointer slot is at `addr` (PE
  /// import address table: "dll!name"; ELF GOT/PLT relocations: "name").
  std::optional<std::string> importAt(uint64_t addr) const;
  /// `size` bytes at `addr` if they lie in one segment that is not
  /// writable (constant data the program cannot change) and do not overlap
  /// an import slot (filled at load time), else empty.
  llvm::ArrayRef<uint8_t> readOnlyBytes(uint64_t addr, size_t size) const;

  //===--- Changes from running the program (see Emu/LoaderEmulator.h) ---===//
  /// Overwrites mapped bytes (a memory snapshot); bytes outside the mapped
  /// segments are ignored.
  void writeBytes(uint64_t addr, llvm::ArrayRef<uint8_t> bytes);
  /// Maps an additional non-overlapping segment (e.g. loader-allocated heap).
  void addSegment(uint64_t addr, llvm::ArrayRef<uint8_t> bytes,
                  std::string name, bool writable = true,
                  bool executable = false);
  /// Marks the segments overlapping [addr, addr + size) writable (the
  /// program changes them at run time, e.g. after VirtualProtect).
  void markWritable(uint64_t addr, uint64_t size);
  void addImport(uint64_t slot, std::string name) {
    imports[slot] = std::move(name);
  }
  /// Registers an external API thunk address (outside the image, e.g. from
  /// loader emulation) so devirtualization and C printing can resolve direct
  /// jumps/calls to it without polluting the function list.
  void addExternalThunk(uint64_t addr, std::string imp);
  /// Records the concrete CPUID leaf result (eax, ebx, ecx, edx) observed
  /// during loader emulation so devirtualization stays consistent with the
  /// loader's memory snapshot.
  void addCpuid(uint32_t leaf, std::array<uint32_t, 4> regs) {
    cpuidMap[leaf] = regs;
  }
  std::optional<std::array<uint32_t, 4>> cpuidFor(uint32_t leaf) const {
    auto it = cpuidMap.find(leaf);
    if (it == cpuidMap.end())
      return std::nullopt;
    return it->second;
  }
  const std::map<uint64_t, std::string> &importSlots() const {
    return imports;
  }
  /// Import thunks: code that is only `jmp [slot]` for an
  /// import slot (MinGW and non-dllimport calls go through one), at a known
  /// function start or the target of a direct call/jmp, becomes a function
  /// with the import's name as its symbol ("CreateFileW"; a second thunk
  /// of the same import "CreateFileW_1"). Names, prototypes and typed calls
  /// then follow from the symbol. Done at load and again after a loader run
  /// adds slots; returns the number of new thunks.
  unsigned addImportThunks();
  /// ELF entry stub: the entry point becomes a function (`_start` if it has
  /// no symbol), and the arguments its `__libc_start_main` call passes
  /// become functions: main (rdi), the init (rcx) and fini (r8) routines
  /// of older glibc. The call is recognized by its target's name (symbol or
  /// GOT slot) or, when stripped, by the `hlt` glibc's _start puts after it.
  /// Names are only given to addresses without a symbol. Returns the number
  /// of new function starts.
  unsigned addEntryStubFunctions();
  /// PLT entries that jump through a slot holding a function the image
  /// defines (exported, preemptible symbols): entry -> that function.
  const std::map<uint64_t, uint64_t> &pltAliasMap() const {
    return pltAliases;
  }
  /// Thunk address -> import ("dll!name").
  const std::map<uint64_t, std::string> &importThunks() const {
    return thunks;
  }
  /// What the image exports: PE export table entries (forwarders with
  /// their target and no address), ELF dynamic symbols it defines.
  struct Export {
    std::string name;      // empty: by ordinal only
    uint64_t addr = 0;     // 0 for forwarders
    uint32_t ordinal = 0;  // PE
    std::string forwarder; // PE: "OTHER.dll.Name"
  };
  const std::vector<Export> &exports() const { return exportList; }
  /// True if the program can change page protections (it imports
  /// VirtualProtect & co.), so no section can be taken as constant. A loader
  /// run (applyLoaderRun) clears it: its writable ranges say what changed.
  bool protectionsMayChange() const { return mayProtect; }
  void setProtectionsMayChange(bool v) { mayProtect = v; }

  /// A memory snapshot (a dump of the running program, or an image whose
  /// data the code is known not to change): memory a function does not
  /// write itself keeps the bytes the image has, writable or not. Protected
  /// code keeps its keys and jump bases in such data. An assumption the
  /// user makes (kraftwerk-lift --snapshot or UI snapshot toggle);
  /// FoldImageLoads then folds a load whose memory chain has no store that
  /// may write it.
  bool isSnapshot() const { return snapshotOverride().value_or(snapshot); }
  void setSnapshot(bool v) { snapshot = v; }
  /// Thread-local RAII override for `isSnapshot()`, allowing concurrent lifts
  /// over a shared BinaryImage to toggle snapshot mode independently.
  struct ScopedSnapshot {
    std::optional<bool> prev;
    explicit ScopedSnapshot(std::optional<bool> v) : prev(snapshotOverride()) {
      if (v.has_value())
        snapshotOverride() = v;
    }
    ~ScopedSnapshot() { snapshotOverride() = prev; }
    ScopedSnapshot(const ScopedSnapshot &) = delete;
    ScopedSnapshot &operator=(const ScopedSnapshot &) = delete;
  };
  static std::optional<bool> &snapshotOverride() {
    static thread_local std::optional<bool> ov;
    return ov;
  }
  /// `size` mapped bytes at `addr` in one segment, outside import slots,
  /// whatever the protection (for snapshots).
  llvm::ArrayRef<uint8_t> mappedBytes(uint64_t addr, size_t size) const;

  /// C++ virtual function tables found in the image (MSVC: through the
  /// RTTI complete object locator before each table and ??_7 symbols;
  /// Itanium: _ZTV symbols): slot i -> the functions some table has there
  /// (sorted, unique). Computed on first use.
  const std::vector<std::vector<uint64_t>> &vtableSlots() const;
  /// The number of tables vtableSlots() found.
  unsigned vtableCount() const;
  /// PE: the image base (RVAs are relative to it); else 0.
  uint64_t imageBase() const { return peBase; }
  /// PE: raw header bytes mapped at imageBase() (SizeOfHeaders), else empty.
  llvm::ArrayRef<uint8_t> headerBytes() const { return peHeaders; }

  std::optional<uint64_t> symbolAddress(llvm::StringRef name) const;
  std::optional<std::string> symbolAt(uint64_t addr) const;
  uint64_t entryPoint() const { return entry; }
  /// Known function starts in executable sections, sorted and unique: ELF
  /// static and dynamic function symbols; PE exports, non-chained .pdata
  /// entries and the entry point.
  const std::vector<uint64_t> &functions() const { return funcs; }
  /// Adds a function start (and a name if the address has no symbol);
  /// true if the start is new.
  bool addFunctionStart(uint64_t addr, llvm::StringRef name);
  /// Re-parses the PE x64 exception directory (.pdata) from current memory
  /// (useful after a loader stub unpacks .pdata).
  void addExceptionTableFunctions();

private:
  Arch archKind = Arch::Unknown;
  bool peFormat = false;
  bool machoFormat = false;
  std::vector<std::string> notes;
  std::set<uint64_t> thumbStarts;
  bool hardFloat = false;
  uint64_t peBase = 0;
  std::vector<uint8_t> peHeaders;
  uint32_t peExceptionRVA = 0;
  uint32_t peExceptionSize = 0;
  struct VtableCache {
    std::once_flag once;
    std::vector<std::vector<uint64_t>> slots;
    unsigned tables = 0;
  };
  mutable std::shared_ptr<VtableCache> vtables =
      std::make_shared<VtableCache>();
  mutable std::map<uint64_t, bool> codeModes;
  std::map<uint64_t, char> mapping;
  /// Writable sections the dynamic linker fills once and protects (RELRO:
  /// .got, .data.rel.ro); read-only for folding.
  std::vector<std::pair<uint64_t, uint64_t>> relro;
  std::vector<Segment> segs;
  llvm::StringMap<uint64_t> symbols;
  std::vector<std::pair<uint64_t, std::string>> byAddr;
  std::vector<uint64_t> funcs;
  std::map<uint64_t, std::string> imports; // pointer slot -> name
  std::map<uint64_t, std::string> thunks;  // jmp [slot] -> import name
  std::map<uint64_t, uint64_t> pltAliases; // PLT entry -> local function
  std::map<uint32_t, std::array<uint32_t, 4>> cpuidMap;
  unsigned addImportThunksA64();
  unsigned addImportThunksARM();
  unsigned addEntryStubFunctionsA64();
  /// Names a thunk at `a` after import `imp` and makes it a
  /// function start.
  void nameThunk(uint64_t a, const std::string &imp);
  std::vector<Export> exportList;
  bool mayProtect = false;
  bool snapshot = false;
  uint64_t entry = 0;

  const Segment *segmentFor(uint64_t addr) const;
  static void addPEFunctions(BinaryImage &img,
                             const llvm::object::COFFObjectFile &coff);
  /// Mach-O: function starts, entry point, imports (indirect symbols,
  /// chained fixups, bind opcodes), exports, encryption.
  static void addMachO(BinaryImage &img,
                       const llvm::object::MachOObjectFile &mo);
};

} // namespace kraftwerk

#endif
