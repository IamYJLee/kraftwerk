//===- Convention.h - Calling-convention descriptors -----------*- C++ -*-===//
//
// What may be assumed about calls into and out of a lifted function, as
// sets of machine-state indices (see ArchState.h) plus the stack rules the
// stack promotion needs. Passes take a Convention and look its descriptor
// up; each convention belongs to one architecture.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_COMMON_CONVENTION_H
#define KRAFTWERK_TARGET_COMMON_CONVENTION_H

#include "kraftwerk/Target/Common/ArchState.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace kraftwerk::common {

enum class Convention {
  /// Nothing: a call may do anything to registers, memory and the stack
  /// pointer.
  None,
  /// System V AMD64 / Microsoft x64: the callee returns with rsp one slot
  /// above the call's rsp, reads pointers only from its argument registers,
  /// reads the caller's stack only in its argument area and writes it only
  /// in the 32-byte Win64 home space.
  SysV,
  Win64,
  /// Arm AAPCS64 (Linux/Android): arguments in x0-x7/v0-v7, the return
  /// address in x30, no red zone.
  AAPCS64,
  /// i386 cdecl (System V i386 and the Microsoft default): arguments on the
  /// stack, results in eax/edx, ebx/esi/edi/ebp preserved, the caller pops
  /// the arguments.
  Cdecl,
  /// Arm AAPCS (32-bit, soft-float as Android armeabi-v7a): arguments in
  /// r0-r3 (floats too), results in r0/r1, r4-r11 and d8-d15 preserved,
  /// the return address in lr.
  AAPCS,
  /// Arm AAPCS with the VFP variant (hard-float, gnueabihf): like AAPCS,
  /// but floating-point arguments in s0-s15/d0-d7 and results in s0/d0
  /// (variadic functions use the base standard).
  AAPCSVFP,
};

/// Either 32-bit Arm convention.
inline bool isArm32(Convention c) {
  return c == Convention::AAPCS || c == Convention::AAPCSVFP;
}

/// "none", "sysv", "win64", "aapcs64", "cdecl", "aapcs", "aapcs-vfp".
std::optional<Convention> parseConvention(llvm::StringRef s);
llvm::StringRef conventionName(Convention c);

/// Which machine-state values (indices as in the architecture's flattened
/// state) a convention keeps across calls, returns and passes as arguments.
struct ConventionInfo {
  Convention convention = Convention::None;
  const ArchInfo *arch = nullptr;
  llvm::BitVector calleeSaved; // incl. the stack pointer and memory
  llvm::BitVector calleeSavedLow64; // low 64 bits preserved (AAPCS64 v8-v15)
  llvm::BitVector returned;    // return-value registers
  llvm::BitVector arguments;   // argument registers
  /// Integer / vector argument registers in order.
  llvm::SmallVector<unsigned, 8> intArgs, fpArgs;
  /// Integer / vector result registers in order.
  llvm::SmallVector<unsigned, 2> intRets, fpRets;
  /// Callee-owned scratch above the return address (Win64 home space).
  unsigned homeSpace = 0;
  /// Bytes below the stack pointer that signal handlers leave alone (SysV).
  unsigned redZone = 0;

  /// A callee-saved general-purpose register (not the stack pointer).
  bool calleeSavedGPR(unsigned i) const {
    return arch && i < arch->numGPRs && i != arch->spIdx &&
           calleeSaved.test(i);
  }
};

/// The descriptor of `c`; for None, that of `arch` with nothing assumed.
ConventionInfo conventionInfo(Convention c, Arch arch = Arch::X86_64);

/// The architecture a convention belongs to (None: any).
std::optional<Arch> conventionArch(Convention c);

} // namespace kraftwerk::common

#endif
