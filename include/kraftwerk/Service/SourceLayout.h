//===- SourceLayout.h - Struct layouts computed from C source ----*- C++ -*-===//
//
// Where a field lives when the binary has no debug info: the struct's
// definition is read from the source (the fixed file and the project headers
// it includes, fetched at the fix commit or taken from a local checkout) by a
// tolerant parser, and laid out with the C ABI rules of the binary's target
// (LP64, LLP64, ILP32). `#if` blocks inside the struct give one candidate
// layout per combination. Used by the CVE matcher (lib/Service/CVE.cpp).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_SOURCELAYOUT_H
#define KRAFTWERK_SERVICE_SOURCELAYOUT_H

#include "kraftwerk/Service/DebugTypes.h"

#include "llvm/ADT/StringRef.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk {
class BinaryImage;
}

namespace kraftwerk::service {

/// The C data model of a target: sizes and alignments of the basic types.
struct DataModel {
  std::string name;          // "LP64", "LLP64", "ILP32"
  unsigned pointer = 8, long_ = 8, longDouble = 16, longDoubleAlign = 16, wchar = 4;
  unsigned doubleAlign = 8;  // 4 inside structs on i386 SysV
  unsigned longLongAlign = 8;
  bool charSigned = true;    // false on ARM Linux (AArch64, ARMv7)
};

DataModel dataModelFor(const BinaryImage &image);

/// Reads a source file by its path in the repository ("src/buf.h"), or
/// nullopt if it does not exist there.
using SourceProvider = std::function<std::optional<std::string>(llvm::StringRef path)>;

/// Candidate layouts of `steps` from a parameter of type `paramType`
/// ("struct minilib_buf *", "buf_t *"), looking for the struct in
/// `startFile` and the project headers it includes (at most `maxFiles`).
/// Each candidate's `source` says which file and which #if choices it
/// assumes. Empty with `why` set if it cannot be computed.
std::vector<FieldLayout> sourceFieldLayouts(const SourceProvider &files, llvm::StringRef startFile,
                                            llvm::StringRef paramType,
                                            llvm::ArrayRef<PathStep> steps, const DataModel &model,
                                            std::string &why, unsigned maxFiles = 30);

/// A provider for the repository a fix commit URL belongs to (GitHub,
/// GitLab, git.kernel.org; raw files at that commit), or for a local
/// checkout when `localDir` is set.
SourceProvider sourceProviderFor(llvm::StringRef fixUrl, llvm::StringRef localDir);

} // namespace kraftwerk::service

#endif
