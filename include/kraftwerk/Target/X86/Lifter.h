//===- Lifter.h - x86-64 function lifter -----------------------*- C++ -*-===//

#ifndef KRAFTWERK_TARGET_X86_LIFTER_H
#define KRAFTWERK_TARGET_X86_LIFTER_H

#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/Common/Lifter.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include <functional>
#include <map>
#include <set>
#include <vector>

namespace kraftwerk::x86 {

using common::LiftOptions;

/// Lifts the function at `entry` into `module` as `func.func @name`.
/// The signature is (MachineState) -> (MachineState); see MachineState.h.
/// Emits a diagnostic and fails on undecodable or unsupported instructions.
mlir::FailureOr<mlir::func::FuncOp>
liftFunction(mlir::ModuleOp module, const BinaryImage &image, uint64_t entry,
             llvm::StringRef name, const LiftOptions &options = {});

/// i386: bytes an imported function pops besides the return address
/// ("kernel32.dll!Sleep" -> 4 for stdcall APIs, 0 for cdecl), from the
/// caller's prototypes; set once by the service (Prototypes.h).
void setImportPopsHook(std::function<unsigned(llvm::StringRef import)> hook);
/// The hook's answer (0 without one).
unsigned importPops(llvm::StringRef import);

} // namespace kraftwerk::x86

#endif
