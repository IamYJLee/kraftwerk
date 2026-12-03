//===- Lifter.h - Architecture-neutral function lifter ---------*- C++ -*-===//
//
// The lifter driver shared by the front ends: discovery by recursive descent
// over direct branches, one MLIR block per leader taking the full machine
// state (ArchState.h) as arguments, the resolver's hooks (known indirect
// targets, decided branches, stubs). A front end decodes instructions and
// lifts one instruction at a time into the state.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_COMMON_LIFTER_H
#define KRAFTWERK_TARGET_COMMON_LIFTER_H

#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace kraftwerk::common {

struct LiftOptions {
  /// Upper bound on decoded instructions per function.
  unsigned maxInstructions = 100000;
  /// Also emit `<name>.state(ptr)`, which loads the machine state from the
  /// architecture's C state struct, calls the lifted function and stores it
  /// back (x86: kraftwerk_x86_state).
  bool emitStateWrapper = false;
  /// If set, instructions without semantics (or that fail to lift) are
  /// reported here and skipped instead of failing the lift. The resulting
  /// function is not meaningful; this is for coverage surveys.
  std::function<void(uint64_t addr, llvm::StringRef mnemonic,
                     llvm::StringRef text, llvm::StringRef reason)>
      onUnsupported;

  //===--- Control-flow resolution (see Resolve.h) ----------------------===//
  /// Known targets of indirect jumps (jump instruction address -> targets).
  /// The jump becomes a cf.switch over them whose default edge stays a
  /// mach.jump_indirect, so an incomplete set is never wrong.
  std::map<uint64_t, std::vector<uint64_t>> indirectTargets;
  /// Jumps whose target set is proven complete (every value the target can
  /// have, see ValueSets in Resolve.cpp): their switch has no
  /// mach.jump_indirect default.
  std::set<uint64_t> indirectComplete;
  /// Conditional branches whose condition was proven constant (instruction
  /// address -> taken target). The other side is not decoded; it becomes a
  /// stub block continuing at its address through mach.jump_indirect, so
  /// the lift stays exact even if the proof were wrong.
  std::map<uint64_t, uint64_t> branchTaken;
  /// Decisions in branchTaken whose condition was proven constant for all
  /// inputs (opaque predicates): the branch becomes an unconditional branch
  /// to the taken side instead of keeping the stub for the other side.
  std::set<uint64_t> branchProven;
  /// Lift proven branches like folded ones (a cond_br and a stub for the
  /// other side), so the resolver can check the proofs again on later,
  /// more complete lifts; the final lift drops the other side.
  bool keepProvenStubs = false;
  /// Lift what cannot be translated as exact stand-ins instead of failing:
  /// undecodable bytes trap, and code that is unmapped or has no semantics
  /// becomes mach.jump_indirect to its address.
  bool stubUntranslatable = false;
  /// Returns whose popped address is not the caller's (protected code
  /// chains its blocks with `push X; ret` and `xchg [rsp], reg; ret`): a
  /// return with known targets (indirectTargets, keyed on the ret's
  /// address) jumps there; any other value returns. With retProbes (the
  /// resolver's iterations) a return without known targets is lifted as a
  /// mach.jump_indirect marked `kraftwerk.ret`, so the resolver computes
  /// its target set like any other jump's; the caller's return address
  /// never has a constant set, so real returns stay returns.
  bool retProbes = false;
  /// Returns shown not to pop the caller's return address (the resolver:
  /// the popped slot is not the untouched one at the entry stack pointer)
  /// whose targets are not all known: they stay unresolved
  /// mach.jump_indirect instead of becoming returns.
  std::set<uint64_t> retJumps;

  /// Optional outputs for the resolver.
  struct Info {
    std::map<mlir::Block *, uint64_t> blockAddrs; // first instruction
    std::set<uint64_t> condBranches;              // conditional branches
    std::set<uint64_t> indirectJumps;             // indirect jumps
    std::set<uint64_t> stubs;                     // addresses of stub blocks
    std::map<uint64_t, uint64_t> untaken; // decided branch -> untaken address
  };
  Info *info = nullptr;
};

/// How an instruction ends its basic block.
struct Terminator {
  enum Kind { None, Jump, Branch, Return, Trap } kind = None;
  mlir::Value target; // Jump / Branch
  mlir::Value cond;   // Branch
};

/// What the driver needs to know about one decoded instruction.
struct InsnInfo {
  enum class Flow {
    Normal,       // falls through (calls included)
    Jump,         // unconditional branch, direct or not
    CondJump,     // conditional branch (falls through when not taken)
    Return,
    Trap,         // ends execution (ud2, hlt, brk, fast fail)
  };
  uint64_t addr = 0;
  unsigned length = 0;
  Flow flow = Flow::Normal;
  /// Direct target of a Jump/CondJump, or of a direct call.
  std::optional<uint64_t> target;
  bool isCall = false;
  /// The instruction is a block of its own (x86 rep loops branch back to
  /// themselves).
  bool ownBlock = false;
  std::string mnemonic, text;

  uint64_t next() const { return addr + length; }
  bool isTerminator() const { return flow != Flow::Normal; }
  bool isIndirectJump() const { return flow == Flow::Jump && !target; }
  std::optional<uint64_t> directTarget() const {
    return flow == Flow::Jump || flow == Flow::CondJump ? target
                                                       : std::nullopt;
  }
  std::optional<uint64_t> callTarget() const {
    return isCall ? target : std::nullopt;
  }
};

/// What a front end may use while lifting an instruction.
class LiftContext {
public:
  virtual ~LiftContext() = default;
  virtual mlir::OpBuilder &builder() = 0;
  /// The block of a leader, or null.
  virtual mlir::Block *blockFor(uint64_t addr) = 0;
  virtual mlir::Location locFor(uint64_t addr) = 0;
};

/// One architecture's decoder and instruction semantics.
class FrontEnd {
public:
  virtual ~FrontEnd() = default;
  virtual const ArchInfo &arch() const = 0;

  enum class Decoded { Ok, Unmapped, Undecodable };
  /// Decodes the instruction at `addr` into `info`. With `keep`, the front
  /// end keeps what it needs to lift the instruction later.
  virtual Decoded decode(uint64_t addr, InsnInfo &info, bool keep) = 0;

  enum class Status {
    Ok,          // lifted; `state` and `term` updated
    Done,        // lifted, and the front end terminated the block itself
    NoSemantics, // nothing was changed
    Failed,      // could not be lifted (reason in `err`); state unchanged
    Error,       // hard error (`err`), even in survey mode
  };
  /// Lifts the kept instruction `insn` at the builder's insertion point.
  /// `state` is the flattened machine state, read and updated in place.
  virtual Status lift(LiftContext &ctx, const InsnInfo &insn,
                      llvm::SmallVectorImpl<mlir::Value> &state,
                      Terminator &term, std::string &err) = 0;

  /// Emits the `<name>.state` wrapper (LiftOptions::emitStateWrapper).
  virtual void emitStateWrapper(mlir::ModuleOp module, mlir::func::FuncOp fn) {}
};

/// Lifts the function at `entry` into `module` as `func.func @name`. The
/// signature is (state) -> (state) of the front end's architecture; non-x86
/// functions carry `kraftwerk.arch`. Emits a diagnostic and fails on
/// undecodable or unsupported instructions.
mlir::FailureOr<mlir::func::FuncOp>
liftFunction(FrontEnd &fe, mlir::ModuleOp module, const BinaryImage &image,
             uint64_t entry, llvm::StringRef name,
             const LiftOptions &options = {});

} // namespace kraftwerk::common

#endif
