//===- Prototypes.h - C prototypes and types from system headers -*- C++ -*-===//
//
// A database of function prototypes, records, typedefs and enums generated
// from the platform headers by scripts/gen-protos.py (Windows API and CRT
// for win64, glibc for SysV) and embedded in the binary. C++ names are
// typed from their mangling instead (MSVC and Itanium).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_PROTOTYPES_H
#define KRAFTWERK_SERVICE_PROTOTYPES_H

#include "kraftwerk/Target/X86/Passes.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk::service {

/// A C type as the calling convention sees it.
struct CType {
  enum Class { Int, FP, Record, Void };
  std::string spelling; // as written in the header ("LPCWSTR")
  Class cls = Int;
  unsigned size = 0;    // bytes (0: unknown)
  bool pointer = false; // canonically a pointer (or reference/array)
};

struct Prototype {
  std::string name;
  CType ret;
  std::vector<std::pair<std::string, CType>> params; // name (may be empty), type
  bool variadic = false;
  /// Whether the first parameter is a C++ `this` (from a mangled name).
  bool hasThis = false;
  /// C++: a by-value class return through a hidden pointer argument.
  bool hiddenReturn = false;
  /// The return type is not known (Itanium manglings of non-template
  /// functions do not encode it): `ret` is a placeholder.
  bool retUnknown = false;
  std::string source; // "win64 headers", "msvc mangling", ...
  /// "HANDLE CreateFileW(LPCWSTR, DWORD, ...)".
  std::string text() const;
};

struct RecordField {
  std::string name;
  CType type;
  int64_t bitOffset = -1;
};

struct RecordType {
  std::string name;
  bool isUnion = false;
  unsigned size = 0, align = 0;
  std::vector<RecordField> fields;
  /// Multi-line C definition with offsets as comments.
  std::string text() const;
};

/// The prototype database of one platform (loaded on first use).
class PrototypeDB {
public:
  /// win64 headers for Convention::Win64, glibc for SysV (and None).
  static const PrototypeDB &forConvention(x86::Convention conv);

  /// By plain name; "dll!name" and "__imp_name" are accepted. C++ mangled
  /// names are typed from their mangling.
  std::optional<Prototype> function(llvm::StringRef name) const;
  const RecordType *record(llvm::StringRef name) const;
  /// Follows typedefs to a record ("STARTUPINFOW", "LPSTARTUPINFOW" gives
  /// the pointee for pointer typedefs when `throughPointer`).
  const RecordType *recordForType(llvm::StringRef name,
                                  bool throughPointer = false) const;
  std::optional<CType> typedefOf(llvm::StringRef name) const;
  const std::vector<std::pair<std::string, int64_t>> *
  enumConstants(llvm::StringRef name) const;

  /// Names starting with `prefix` (functions, then types), at most `limit`.
  std::vector<std::string> search(llvm::StringRef prefix,
                                  unsigned limit = 50) const;

  size_t numFunctions() const { return functions.size(); }
  size_t numRecords() const { return records.size(); }
  bool loaded() const { return ok; }
  const std::string &error() const { return loadError; }

private:
  PrototypeDB() = default;
  void load(const unsigned char *begin, const unsigned char *end,
            const std::string &source);

  bool ok = false;
  std::string loadError, sourceName;
  std::map<std::string, Prototype, std::less<>> functions;
  std::map<std::string, RecordType, std::less<>> records;
  std::map<std::string, CType, std::less<>> typedefs;
  std::map<std::string, std::vector<std::pair<std::string, int64_t>>,
           std::less<>>
      enums;
};

/// Types a C++ mangled name (MSVC "?..." or Itanium "_Z...") from the
/// mangling alone; nullopt if it is not a function or cannot be parsed.
std::optional<Prototype> prototypeFromMangledName(llvm::StringRef name);

} // namespace kraftwerk::service

#endif
