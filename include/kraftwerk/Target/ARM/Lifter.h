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

std::unique_ptr<common::FrontEnd> createFrontEnd(const BinaryImage &image);

mlir::FailureOr<mlir::func::FuncOp>
liftFunction(mlir::ModuleOp module, const BinaryImage &image, uint64_t entry,
             llvm::StringRef name, const LiftOptions &options = {});

} // namespace kraftwerk::arm

#endif
