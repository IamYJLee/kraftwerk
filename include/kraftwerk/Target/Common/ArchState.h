//===- ArchState.h - Machine-state layout descriptors ----------*- C++ -*-===//
//
// A lifted function's signature and every block's arguments are the full
// machine state of its architecture, flattened in a fixed order with the
// memory token last. Arch-neutral passes (state pruning, stack promotion,
// resolution, export helpers) read that layout from an ArchInfo instead of
// hard-coding one architecture's indices.
//
// Functions lifted from AArch64 carry `kraftwerk.arch = "aarch64"`; a
// function without the attribute is x86-64 (so x86 output is unchanged).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_COMMON_ARCHSTATE_H
#define KRAFTWERK_TARGET_COMMON_ARCHSTATE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>
#include <string>

namespace kraftwerk::common {

/// X86_32 (i386) uses the x86-64 layout: 64-bit containers holding the
/// zero-extended 32-bit registers (eax is the low half of rax, as a 32-bit
/// write in 64-bit mode leaves it), r8-r15 unused.
/// ARM (ARMv7-A, A32 and T32) likewise: 32-bit registers in 64-bit
/// containers, d0-d31 as 64-bit values.
enum class Arch { X86_64, AArch64, X86_32, ARM };

/// What a state value is.
enum class StateRole { GPR, StackPointer, Flag, Vector, Special, Memory };

struct ArchInfo {
  Arch arch;
  llvm::StringRef name; // "x86_64", "aarch64"
  unsigned numValues;   // including the memory token
  unsigned memIdx;      // always numValues - 1
  unsigned spIdx;       // stack pointer
  /// The link register, if calls pass the return address in a register
  /// (AArch64 x30); otherwise the call pushes it (x86).
  std::optional<unsigned> linkReg;
  /// Bytes a call pushes on the stack (the x86 return address); 0 with a
  /// link register.
  unsigned callPushBytes;
  /// Integer registers usable as pointers are indices [0, numGPRs) (the
  /// stack pointer may be among them).
  unsigned numGPRs;
  /// Flag i of the architecture is state value flagIdx0 + i.
  unsigned flagIdx0, numFlags;
  /// Bytes of an address (4 on i386: register values and addresses are
  /// 32-bit values in 64-bit containers).
  unsigned pointerBytes = 8;

  bool isX86() const { return arch == Arch::X86_64 || arch == Arch::X86_32; }

  StateRole role(unsigned i) const;
  std::string valueName(unsigned i) const;
  llvm::SmallVector<mlir::Type> types(mlir::MLIRContext *ctx) const;
};

const ArchInfo &archInfo(Arch a);

/// Name of the function attribute that marks the architecture.
constexpr llvm::StringLiteral kArchAttr = "kraftwerk.arch";

/// The architecture of a lifted function: its `kraftwerk.arch` attribute,
/// x86-64 without one. Null if the function's arguments are not a full
/// machine state of that architecture (not a lifted function).
const ArchInfo *archOf(mlir::func::FuncOp fn);

/// The architecture named `name` ("x86_64"/"x86-64", "aarch64"/"arm64",
/// "i386"/"x86", "arm"/"armv7").
std::optional<Arch> parseArch(llvm::StringRef name);

} // namespace kraftwerk::common

#endif
