//===- Session.h - A loaded binary for the UI and the agent ----*- C++ -*-===//
//
// One binary opened in kraftwerk-server: the image (replaced as a whole when
// the loader emulation runs, so lift jobs keep the snapshot they started
// with), user annotations saved next to the binary, and lazily built
// indexes (function extents, cross references, strings).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_SESSION_H
#define KRAFTWERK_SERVICE_SESSION_H

#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Service/CallSummary.h"
#include "kraftwerk/Service/Disassembler.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/Support/Error.h"

#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

struct sqlite3;

namespace kraftwerk::service {

struct FunctionInfo {
  uint64_t addr = 0;
  uint64_t size = 0;          // extent from the recursive-descent walk
  unsigned instructions = 0;
  std::string name;           // user name, symbol or sub_ADDR
  std::vector<std::string> tags; // detected features (aes, sha256, rc4, vm, ...)
};

struct StringRefInfo {
  uint64_t addr = 0;
  std::string text;
  bool wide = false;
};

enum class XrefKind { Call, Jump, Data };
struct Xref {
  uint64_t from = 0;      // instruction address
  uint64_t function = 0;  // function containing it
  XrefKind kind = XrefKind::Call;
};

class Session {
public:
  static llvm::Expected<std::unique_ptr<Session>> open(const std::string &path);

  const std::string &path() const { return filePath; }
  bool isPE() const { return pe; }
  bool isAArch64() const {
    auto img = image();
    return img && img->arch() == BinaryImage::Arch::AArch64;
  }
  bool isX86_32() const {
    auto img = image();
    return img && img->arch() == BinaryImage::Arch::X86_32;
  }
  /// The binary's calling convention: AAPCS64 for AArch64, cdecl for i386,
  /// Win64 for PE, SysV otherwise; and its name.
  x86::Convention defaultConvention() const {
    auto img = image();
    if (img && img->arch() == BinaryImage::Arch::ARM)
      return img->armHardFloat() ? x86::Convention::AAPCSVFP
                                 : x86::Convention::AAPCS;
    return isAArch64() ? x86::Convention::AAPCS64
           : isX86_32() ? x86::Convention::Cdecl
           : pe         ? x86::Convention::Win64
                        : x86::Convention::SysV;
  }
  const char *defaultAbi() const {
    auto img = image();
    if (img && img->arch() == BinaryImage::Arch::ARM)
      return img->armHardFloat() ? "aapcs-vfp" : "aapcs";
    return isAArch64() ? "aapcs64" : isX86_32() ? "cdecl" : pe ? "win64" : "sysv";
  }
  /// The current image; copies of the pointer stay valid when the loader
  /// emulation replaces it.
  std::shared_ptr<const BinaryImage> image() const;
  std::optional<LoaderRun> loaderRun() const;
  /// The image as loaded from the file (before any loader emulation).
  const BinaryImage &originalImage() const { return original; }
  /// Runs the loader emulation on the original image and switches to the
  /// state it hands over (if it did, or `anyway`).
  llvm::Expected<LoaderRun> runLoader(const EmulateOptions &opts, bool anyway);
  uint64_t imageBase() const;

  const Disassembler &disassembler() const { return disasm; }

  //===--- Project database (PATH.kraftwerk.db, SQLite) -----------------===//
  // Names, comments, function summaries, agent conversations and UI state
  // are saved as they change and loaded when the binary is opened.
  const std::string &databasePath() const { return dbPath; }

  //===--- Function summaries (per convention; see CallSummary.h) -------===//
  std::optional<CallSummary> summary(x86::Convention conv, uint64_t addr) const;
  std::map<uint64_t, CallSummary> summaries(x86::Convention conv) const;
  void setSummaries(x86::Convention conv,
                    const std::vector<std::pair<uint64_t, CallSummary>> &s);
  void clearSummaries();

  //===--- Names and comments -----------------------------------------===//
  std::string nameAt(uint64_t addr) const; // empty if none
  std::string displayName(uint64_t addr) const; // name or sub_ADDR
  std::optional<uint64_t> addressOf(const std::string &nameOrHex) const;
  void setName(uint64_t addr, const std::string &name);
  void setComment(uint64_t addr, const std::string &text);
  /// Names of a function's pseudo C variables, keyed by the printer's name
  /// ("rdi", "local_18", "t3"); see VarNames.h. An empty name removes one.
  std::map<std::string, std::string> varNames(uint64_t func) const;
  void setVarName(uint64_t func, const std::string &var, const std::string &name);
  /// A data item the user defined (d / a / u): 1, 2, 4 or 8 bytes
  /// shown as db/dw/dd/dq at `addr` in non-executable sections, a string
  /// (kStringType: C string, or UTF-16 when the bytes look like it); 0
  /// removes it.
  static constexpr unsigned kStringType = 0x101, kWideStringType = 0x102;
  void setDataType(uint64_t addr, unsigned type);
  /// A function the user defines at `addr` (p): kept in the project
  /// database; its extent comes from walking its code (the end analysis).
  /// Nullopt if `addr` is not code.
  std::optional<FunctionInfo> createFunction(uint64_t addr);

  /// Lift results kept in the project database (table lifts), keyed by the
  /// address and the lift's options. `deps` are the addresses whose names
  /// the result contains: renaming one rewrites the stored text (whole
  /// identifiers), or drops the entry when the old name is not found.
  std::optional<std::string> cachedLift(const std::string &key) const;
  void storeLift(const std::string &key, uint64_t addr,
                 const std::set<uint64_t> &deps, const std::string &json);
  void clearLifts();
  /// 0: the image as loaded, 1: after the loader emulation (kept apart in
  /// summaries and stored lifts); +2 when opened as a memory snapshot.
  int stateOfImage() const {
    std::lock_guard<std::mutex> g(mu);
    return imageState + (snapshotOpen ? 2 : 0);
  }
  /// Sessions opened from now on treat their image as a memory snapshot
  /// (BinaryImage::setSnapshot; kraftwerk-server --snapshot).
  static void setOpenAsSnapshot(bool v);

private:
  bool snapshotOpen = false;
  void renameInLifts(uint64_t addr, const std::string &from,
                     const std::string &to);

public:
  std::optional<unsigned> dataTypeAt(uint64_t addr) const;
  std::map<uint64_t, std::string> names() const;
  std::map<uint64_t, std::string> comments() const;
  /// Agent conversations and UI state, stored as raw JSON text.
  std::string extra(const std::string &key) const;
  void setExtra(const std::string &key, const std::string &json);

  //===--- Indexes ------------------------------------------------------===//
  /// Every known function with its extent (built on first use).
  std::vector<FunctionInfo> functions();
  /// The known function containing `addr` (by extent), if any.
  std::optional<uint64_t> functionContaining(uint64_t addr);
  std::vector<Xref> xrefsTo(uint64_t addr);
  std::vector<StringRefInfo> strings(); // printable runs of >= 5 chars
  /// The string starting at `addr`, if one was detected there.
  std::optional<StringRefInfo> stringAt(uint64_t addr);
  /// True if some instruction references `addr` RIP-relatively.
  bool hasDataRef(uint64_t addr);

  /// Linear listing from `addr`: instructions in executable sections,
  /// data elsewhere (strings as db/du, pointers as dq, runs of zeros
  /// folded, single bytes otherwise). Strings inside code sections are
  /// shown as data where they are referenced or where the listing starts.
  /// Up to `count` items from `addr` on; items do not cross `stop`. The
  /// listing continues at the next segment across unmapped gaps.
  std::vector<Insn> listing(uint64_t addr, unsigned count,
                            uint64_t stop = ~0ull);
  /// Up to `count` items that end exactly at `addr` (scrolling up): the
  /// start is searched so that the items line up with `addr` (variable
  /// length code); at a segment start, the end of the previous segment.
  std::vector<Insn> listingBefore(uint64_t addr, unsigned count);

  ~Session();

private:
  Session() = default;
  void openDatabase();
  void importLegacyJson();
  bool dbExec(const char *sql) const;
  void buildFunctions();
  void buildXrefs();

  std::string filePath;
  bool pe = false;
  BinaryImage original;
  std::shared_ptr<const BinaryImage> current;
  std::optional<LoaderRun> loader;
  Disassembler disasm;

  mutable std::mutex mu;
  std::map<uint64_t, std::string> userNames, userComments;
  std::map<uint64_t, std::map<std::string, std::string>> userVarNames;
  std::map<uint64_t, unsigned> userDataTypes;
  std::set<uint64_t> userFunctions;
  std::map<std::string, std::string> extras;
  /// Summaries by (convention, image state: 0 as loaded, 1 after the loader
  /// emulation) -> address.
  std::map<std::pair<int, int>, std::map<uint64_t, CallSummary>> sums;
  int imageState = 0;

  std::string dbPath;
  ::sqlite3 *db = nullptr;
  mutable std::mutex dbMu;

  std::mutex indexMu;
  bool functionsBuilt = false, xrefsBuilt = false, stringsBuilt = false;
  std::vector<FunctionInfo> funcs;
  std::map<uint64_t, std::vector<Xref>> xrefs;
  std::vector<StringRefInfo> strs;
  std::map<uint64_t, size_t> strIndex; // addr -> index in strs
};

} // namespace kraftwerk::service

#endif
