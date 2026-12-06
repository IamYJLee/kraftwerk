//===- Resolve.h - Iterative control-flow resolution -----------*- C++ -*-===//
//
// Lifts a function, simplifies it, and feeds what the simplified code proves
// back into the lifter until nothing changes (see Resolve.cpp).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_X86_RESOLVE_H
#define KRAFTWERK_TARGET_X86_RESOLVE_H

#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Target/X86/Passes.h"

#include <atomic>
#include <functional>
#include <vector>
#include <set>
#include <map>
#include <optional>

namespace kraftwerk::x86 {

struct ResolveOptions {
  /// Computed-jump chains reveal one hop per iteration.
  unsigned maxIterations = 256;
  /// Largest jump table (entries) that is enumerated.
  unsigned maxTableEntries = 4096;
  /// Tables whose index has no bound in sight are scanned from index 0
  /// while entries point at code within this distance of the jump, and
  /// not into a known function start (MSVC puts tables in .text, right
  /// before the next function).
  unsigned maxScannedEntries = 512;
  uint64_t scanDistance = 0x10000;
  /// Stack promotion during resolution (computed targets often go through
  /// the stack); with a convention also state pruning.
  PromoteStackOptions stack;
  /// Checked before every iteration; set from another thread to give up
  /// (the lift then fails).
  const std::atomic<bool> *cancel = nullptr;
  /// Opaque predicates: decides whether a branch condition (in a copy of
  /// the function with mach ops expanded into arith) is constant for all
  /// inputs. A proven branch is decided like a folded one, so only its live
  /// side is lifted. Set by callers that have a prover (MBA.h).
  std::function<std::optional<bool>(mlir::Value)> proveCondition;
  /// The condition's value on a path where the facts (i1 values and their
  /// values: branch conditions the path took) hold: 0 or 1, 2 if the facts
  /// contradict each other, -1 if unknown. Used to prove opaque predicates
  /// per incoming path (see EdgeProver in Resolve.cpp).
  std::function<int(mlir::Value, llvm::ArrayRef<std::pair<mlir::Value, bool>>)>
      proveConditionUnder;
  /// MBA simplification before stack promotion in each iteration (an
  /// encoded stack address `(a ^ b) + 2 * (a & b)` is `a + b`, which the
  /// promotion then tracks). Set by callers that have it (MBA.h).
  std::function<std::unique_ptr<mlir::Pass>()> mbaPass;
  /// Proves that an integer value (or its low `lowBits` bits when > 0) equals
  /// a single constant for all inputs (MBA.h: proveConstantValue). Used to
  /// detect and fold constant-returning pure/MBA helper callees.
  std::function<std::optional<uint64_t>(mlir::Value, unsigned lowBits)>
      proveConstantValue;
  /// Detect and fold pure constant-returning (and tiny pure leaf) callees
  /// during resolution so helper-computed dispatcher constants resolve.
  bool foldPureCalls = true;
};

struct PureCallFoldOptions {
  Convention convention = Convention::None;
  std::function<std::unique_ptr<mlir::Pass>()> mbaPass;
  std::function<std::optional<uint64_t>(mlir::Value, unsigned lowBits)>
      proveConstantValue;
  /// Optional map filled with detected constant-returning pure callees:
  /// calleeAddr -> {bitWidth (64/32/8), constantValue}.
  std::map<uint64_t, std::pair<unsigned, uint64_t>> *detectedConstants = nullptr;
  /// When true, only specialize indirect-jump dispatcher thunks (do not fold
  /// or inline ordinary pure helper functions).
  bool onlyThunkDispatchers = false;
};

/// Detects pure constant-returning callees (including MBA functions proven
/// constant by Z3) and tiny pure leaf helpers (e.g. byte S-box lookups), and
/// folds/inlines direct constant-target `mach.call` sites. `image` must
/// outlive the pass.
std::unique_ptr<mlir::Pass>
createFoldPureCallsPass(const BinaryImage &image,
                        const PureCallFoldOptions &options = {});

struct ResolveStats {
  unsigned iterations = 0;
  unsigned tables = 0;          // indirect jumps resolved as jump tables
  unsigned constantTargets = 0; // indirect jumps with one constant target
  unsigned foldedBranches = 0;  // conditional branches proven constant
  unsigned revoked = 0;         // branch decisions taken back
  unsigned provenBranches = 0;  // opaque predicates proven constant
  /// jump_indirect still reachable once the final lift is simplified
  /// (switch defaults over known targets and stubs of decided branches
  /// usually fold away).
  unsigned unresolved = 0;
  /// The decisions of the final lift (for views): targets per indirect
  /// jump, the taken successor per decided conditional branch, and which
  /// of those decisions are proven opaque predicates.
  std::map<uint64_t, std::vector<uint64_t>> indirectTargets;
  std::map<uint64_t, uint64_t> branchTaken;
  std::set<uint64_t> branchProven;
};

/// liftFunction with resolution of indirect jumps (jump tables, constant
/// targets) and constant conditional branches. `options` supplies the base
/// options (its resolution fields are overwritten).
mlir::FailureOr<mlir::func::FuncOp>
liftFunctionResolved(mlir::ModuleOp module, const BinaryImage &image,
                     uint64_t entry, llvm::StringRef name,
                     const LiftOptions &options,
                     const ResolveOptions &resolve = {},
                     ResolveStats *stats = nullptr);

/// Lifts with the front end of the image's architecture (x86, AArch64,
/// ARM).
mlir::FailureOr<mlir::func::FuncOp>
liftForImage(mlir::ModuleOp module, const BinaryImage &image, uint64_t entry,
             llvm::StringRef name, const LiftOptions &opts);

} // namespace kraftwerk::x86

#endif
