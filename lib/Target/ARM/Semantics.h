//===- Semantics.h - ARMv7 instruction semantics (internal) ---------------===//

#ifndef KRAFTWERK_LIB_TARGET_ARM_SEMANTICS_H
#define KRAFTWERK_LIB_TARGET_ARM_SEMANTICS_H

#include "kraftwerk/Target/ARM/Decoder.h"
#include "kraftwerk/Target/ARM/Lifter.h"
#include "kraftwerk/Target/Common/Lifter.h"
#include "kraftwerk/Target/Common/SemCore.h"

#include <array>

namespace kraftwerk::arm {

struct MachineState {
  std::array<mlir::Value, kNumGPRs> r;
  std::array<mlir::Value, kNumFlags> flags;
  std::array<mlir::Value, kNumD> d;
  mlir::Value tpidr, mem;

  llvm::SmallVector<mlir::Value> flatten() const;
  static MachineState fromRange(mlir::ValueRange values);
};

/// Builds one instruction's semantics on the state (see Semantics.cpp).
class SemBuilder : public common::SemCore {
public:
  SemBuilder(mlir::OpBuilder &b, MachineState &state, Decoder &dec)
      : SemCore(b), state(state), dec(dec) {
    mem = &next.mem;
  }
  /// Lifts `inst` at `pc` (`thumb`: T32). False: no semantics (nothing
  /// was changed).
  bool lift(uint64_t pc, bool thumb, unsigned size, const llvm::MCInst &inst,
            mlir::Location loc);
  mlir::LogicalResult finish();
  /// Advanced SIMD (Neon.cpp); false: not a NEON instruction it knows.
  bool liftNeon(llvm::StringRef name, llvm::StringRef text, unsigned pred);
  /// A d, s or q register (s: half of a d; q: a pair).
  mlir::Value vreg(const RegRef &r);
  void setVreg(const RegRef &r, mlir::Value v);
  const common::Terminator &terminator() const { return term; }
  using SemCore::error;

  MachineState &state;
  MachineState next;
  Decoder &dec;
  const llvm::MCInst *inst = nullptr;
  uint64_t pc = 0;
  bool thumb = false;
  unsigned size = 4;
  common::Terminator term;
  mlir::Value pendingCall;
};

} // namespace kraftwerk::arm

#endif
