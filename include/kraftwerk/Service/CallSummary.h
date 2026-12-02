//===- CallSummary.h - C-level summary of a lifted function ----*- C++ -*-===//
//
// What a caller needs to know about a callee under a calling convention:
// how many argument registers (as a C-style prefix) and stack arguments it
// reads and whether it returns rax. Computed by lifting the callee
// (LiftPipeline.h, summarizeFunction) or taken from a table of imports.
// A summary that is not `complete` must not be used to drop arguments.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_CALLSUMMARY_H
#define KRAFTWERK_SERVICE_CALLSUMMARY_H

#include "kraftwerk/Target/X86/Passes.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

namespace kraftwerk::service {

struct CallSummary {
  unsigned intArgs = 0;   // rcx, rdx, r8, r9 / rdi, rsi, rdx, rcx, r8, r9
  unsigned fpArgs = 0;    // xmm0.. (prefix)
  unsigned stackArgs = 0; // 8-byte stack argument slots read
  bool returnsRax = false;
  /// 32-bit targets: the result is 64 bits in r0:r1 (eax:edx).
  bool returnsPair = false;
  unsigned returnsFP = 0; // float (32) or double (64) in xmm0, if not rax
  bool complete = false;  // trustworthy: lifted without gaps, convention kept
  std::string source;     // "lifted", "import", or why it is unknown
  /// "i64 (rcx, rdx, xmm0, stack+1)" style prototype.
  std::string prototype(x86::Convention conv) const;
};

/// Summary of the function at a call target (nullopt: unknown).
using SummaryLookup = std::function<std::optional<CallSummary>(uint64_t)>;

struct Prototype;

/// The summary of an import by name ("kernel32.dll!Sleep", "Sleep", or a
/// C++ mangled name): from the platform header prototypes (see
/// Prototypes.h), else a small built-in Windows API table.
std::optional<CallSummary> importSummary(llvm::StringRef name,
                                         x86::Convention conv,
                                         bool windows = false);

/// Argument registers, stack slots and rax return of a C prototype under
/// `conv` (Win64 assigns registers by position, SysV per class).
CallSummary summaryFromPrototype(const Prototype &p, x86::Convention conv);
/// Per thread: whether signature analysis types other virtual calls by the
/// union of the functions some vtable of the image has in their slot (on by
/// default; the first, bottom-up analysis pass turns it off so its results
/// do not depend on which slot functions happen to be summarized already).
void setVtableUnion(bool on);

} // namespace kraftwerk::service

#endif
