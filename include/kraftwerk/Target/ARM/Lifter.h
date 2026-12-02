//===- Lifter.h - ARMv7 (A32/T32) front end --------------------*- C++ -*-===//
//
// Built only with an LLVM that has the ARM target (KRAFTWERK_HAVE_ARM).
// State: Target/Common/ArchState.cpp (Arch::ARM): r0-r12, sp, lr in 64-bit
// containers (zero-extended 32-bit values), n z c v q, d0-d31, tpidruro,
// memory.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_ARM_LIFTER_H
#define KRAFTWERK_TARGET_ARM_LIFTER_H

#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/Common/Lifter.h"

#include <memory>

namespace kraftwerk::arm {

using common::LiftOptions;

constexpr unsigned kNumGPRs = 15, kNumFlags = 14, kNumD = 32;
constexpr unsigned kSp = 13, kLr = 14;
enum class Flag : unsigned {
  N, Z, C, V, Q, GE0, GE1, GE2, GE3,
  FPN, FPZ, FPC, FPV, QC // FPSCR
};

/// The state wrapper's memory layout (`@name.state(ptr)`, difftest):
/// r0-r14 as 8-byte containers, the flags as bytes, d0-d31, tpidruro.
struct StateLayout {
  static constexpr unsigned r(unsigned i) { return 8 * i; }
  static constexpr unsigned flag(unsigned i) { return 120 + i; }
  static constexpr unsigned d(unsigned i) { return 136 + 8 * i; }
  static constexpr unsigned tpidr = 136 + 8 * kNumD;
  static constexpr unsigned size = tpidr + 8;
};


std::unique_ptr<common::FrontEnd> createFrontEnd(const BinaryImage &image);

mlir::FailureOr<mlir::func::FuncOp>
liftFunction(mlir::ModuleOp module, const BinaryImage &image, uint64_t entry,
             llvm::StringRef name, const LiftOptions &options = {});

} // namespace kraftwerk::arm

#endif
