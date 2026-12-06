//===- LiftPipeline.h - Lift a function into all output views --*- C++ -*-===//
//
// Lifts one function with the options the UI and the agent offer and
// renders it as mach MLIR, LLVM IR, LLVM IR after -O2 and x86-64 assembly.
// Every view comes with the instruction address of each line (0 when the
// line has none), from the ops' NameLocs: in LLVM IR they travel as debug
// line numbers (address - image base + 1) and are removed from the text.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_LIFTPIPELINE_H
#define KRAFTWERK_SERVICE_LIFTPIPELINE_H

#include "kraftwerk/Service/CallSummary.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/X86/Resolve.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace mlir {
class Operation;
}

namespace kraftwerk::service {

struct LiftRequest {
  uint64_t addr = 0;
  std::string name;          // function name in the output (default sub_ADDR)
  std::string abi;           // "", "sysv", "win64"
  bool optimize = true;      // canonicalize, CSE, image constants, vectorize
  bool resolve = false;
  /// Devirtualize: evaluate the function through the interpreter it runs
  /// over constant bytecode (vm dialect, lib/VM/Devirtualize.cpp).
  bool devirtualize = false;
  /// Per-lift override for BinaryImage::isSnapshot() (nullopt = inherit).
  std::optional<bool> snapshot;
  unsigned resolveIterations = 256;
  bool mba = false;
  bool vectorize = true;
  /// C signature: the LLVM views get `i64|void NAME(args...)`, a wrapper
  /// taking the convention's argument registers (plus any other input the
  /// code really reads) and returning rax if some return path sets it.
  /// Needs `abi`.
  bool returnRax = false;
  /// With returnRax: summaries of callees (lifted or imports) that give
  /// calls their real argument count; unknown callees keep all argument
  /// registers.
  SummaryLookup callees;
  /// Names for call targets in the C view (user names); empty: symbols.
  std::function<std::string(uint64_t)> nameOf;
  /// Called with the module holding the final, simplified mach function
  /// (what the mach view prints), before export: for analyses that need
  /// the IR itself (CVE guards). The module dies after runLift.
  std::function<void(mlir::Operation *module)> inspectMach;
  bool wantLLVM = true, wantLLVMOpt = true, wantAsm = true;
  unsigned llvmOptLevel = 2;
  const std::atomic<bool> *cancel = nullptr;
};

struct TextView {
  std::string text;
  std::vector<uint64_t> lineAddrs; // per line, 0 = none
};

struct LiftDiagnostic {
  uint64_t addr = 0;
  std::string kind;    // "stub", "unresolved", "error", "note"
  std::string message;
};

/// What MBA simplification did in one lift.
struct MBAStats {
  bool ran = false;          ///< --mba was on and SiMBA is built in
  unsigned candidates = 0;   ///< MLIR slices handed to SiMBA
  unsigned simplified = 0;   ///< MLIR slices replaced
  unsigned rejected = 0;     ///< not smaller, or not proven
  unsigned llvmSimplified = 0; ///< LLVM-level cones fitted and proven
  unsigned llvmOpaque = 0;     ///< LLVM-level conditions proven constant
  unsigned small = 0;          ///< readability: cones over <= 16 input bits (always on)
};

struct LiftResult {
  bool ok = false;
  std::string error;
  TextView mach, llvm, llvmOpt, assembly;
  /// C of the C view (needs `abi`; empty otherwise).
  TextView pseudoC;
  std::vector<LiftDiagnostic> diagnostics;
  x86::ResolveStats stats;
  MBAStats mba;
  unsigned instructions = 0;   // lifted instructions (distinct addresses)
  unsigned ops = 0;            // ops in the final mach function
  double seconds = 0;
};

/// Call once per process before running lifts from several threads.
void initializeLiftPipeline();

LiftResult runLift(const BinaryImage &image, const LiftRequest &request);

/// Lifts and simplifies the function at `addr` under `conv` (as runLift
/// does for the mach view) and summarizes it for its callers. Nested calls
/// use `callees`.
CallSummary summarizeFunction(const BinaryImage &image, uint64_t addr,
                              x86::Convention conv, const SummaryLookup &callees,
                              bool resolve = true,
                              const std::atomic<bool> *cancel = nullptr);

/// Optimizes LLVM IR text (from the user or the agent) at `optLevel` and
/// compiles it to x86-64 assembly; returns the assembly or an error message
/// in `error`.
std::string compileLLVM(const std::string &ir, unsigned optLevel,
                        std::string &error, std::string *optimizedIR = nullptr);

} // namespace kraftwerk::service

#endif
