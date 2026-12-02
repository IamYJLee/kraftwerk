//===- Copyright.h - The notice every Kraftwerk tool prints ------*- C++ -*-===//

#ifndef KRAFTWERK_SUPPORT_COPYRIGHT_H
#define KRAFTWERK_SUPPORT_COPYRIGHT_H

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

namespace kraftwerk {

/// "Kraftwerk(TM) (c) 2026 Peter Garba".
inline constexpr const char *kCopyright =
    "Kraftwerk™ © 2026 Peter Garba";

/// A tool's --help overview with the notice under it.
inline std::string withCopyright(const char *overview) {
  return std::string(overview) + (llvm::StringRef(overview).ends_with("\n")
                                      ? ""
                                      : "\n") +
         kCopyright + "\n";
}

/// --version prints the notice.
inline void installCopyrightVersion() {
  llvm::cl::SetVersionPrinter(
      [](llvm::raw_ostream &os) { os << kCopyright << "\n"; });
}

} // namespace kraftwerk

#endif
