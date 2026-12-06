//===- Convention.cpp - Calling-convention descriptors --------------------===//

#include "kraftwerk/Target/Common/Convention.h"

using namespace kraftwerk;
using namespace kraftwerk::common;

std::optional<Convention> common::parseConvention(llvm::StringRef s) {
  if (s == "none")
    return Convention::None;
  if (s == "sysv")
    return Convention::SysV;
  if (s == "win64")
    return Convention::Win64;
  if (s == "aapcs64")
    return Convention::AAPCS64;
  if (s == "cdecl")
    return Convention::Cdecl;
  if (s == "aapcs")
    return Convention::AAPCS;
  if (s == "aapcs-vfp" || s == "aapcshf")
    return Convention::AAPCSVFP;
  return std::nullopt;
}

llvm::StringRef common::conventionName(Convention c) {
  switch (c) {
  case Convention::None: return "none";
  case Convention::SysV: return "sysv";
  case Convention::Win64: return "win64";
  case Convention::AAPCS64: return "aapcs64";
  case Convention::Cdecl: return "cdecl";
  case Convention::AAPCS: return "aapcs";
  case Convention::AAPCSVFP: return "aapcs-vfp";
  }
  return "none";
}

std::optional<Arch> common::conventionArch(Convention c) {
  switch (c) {
  case Convention::None: return std::nullopt;
  case Convention::SysV:
  case Convention::Win64: return Arch::X86_64;
  case Convention::AAPCS64: return Arch::AArch64;
  case Convention::Cdecl: return Arch::X86_32;
  case Convention::AAPCS:
  case Convention::AAPCSVFP: return Arch::ARM;
  }
  return std::nullopt;
}

namespace {

// x86-64 state indices (Target/X86/MachineState.h).
namespace x86i {
enum : unsigned {
  RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15
};
constexpr unsigned kXmm0 = 22, kSeg0 = 38, kYmmh0 = 40;
} // namespace x86i

// AArch64 state indices (Target/AArch64/MachineState.h).
namespace a64i {
constexpr unsigned kSp = 31, kV0 = 36, kTpidr = 68;
} // namespace a64i

void initX86(ConventionInfo &info, Convention c) {
  using namespace x86i;
  // Always preserved: rsp (balanced calls), the segment bases, memory.
  for (unsigned i : {unsigned(RSP), kSeg0, kSeg0 + 1, info.arch->memIdx})
    info.calleeSaved.set(i);
  auto xmm = [](unsigned i) { return kXmm0 + i; };
  auto ymmh = [](unsigned i) { return kYmmh0 + i; };
  if (c == Convention::SysV) {
    for (unsigned r : {RBX, RBP, R12, R13, R14, R15})
      info.calleeSaved.set(r);
    for (unsigned r : {RAX, RDX})
      info.returned.set(r);
    info.returned.set(xmm(0));
    info.returned.set(xmm(1));
    info.returned.set(ymmh(0)); // __m256 results
    for (unsigned r : {RDI, RSI, RDX, RCX, R8, R9, RAX})
      info.arguments.set(r);
    for (unsigned i = 0; i < 8; ++i) {
      info.arguments.set(xmm(i));
      info.arguments.set(ymmh(i)); // __m256 arguments
    }
    info.intArgs = {RDI, RSI, RDX, RCX, R8, R9};
    for (unsigned i = 0; i < 8; ++i)
      info.fpArgs.push_back(xmm(i));
    info.intRets = {RAX, RDX};
    info.fpRets = {xmm(0), xmm(1)};
    info.redZone = 128;
  } else if (c == Convention::Win64) {
    for (unsigned r : {RBX, RBP, RDI, RSI, R12, R13, R14, R15})
      info.calleeSaved.set(r);
    // Only the low halves of xmm6-15 are preserved; the upper ymm halves
    // are volatile in both conventions.
    for (unsigned i = 6; i < 16; ++i)
      info.calleeSaved.set(xmm(i));
    info.returned.set(RAX);
    info.returned.set(xmm(0));
    for (unsigned r : {RCX, RDX, R8, R9})
      info.arguments.set(r);
    for (unsigned i = 0; i < 4; ++i)
      info.arguments.set(xmm(i));
    info.intArgs = {RCX, RDX, R8, R9};
    for (unsigned i = 0; i < 4; ++i)
      info.fpArgs.push_back(xmm(i));
    info.intRets = {RAX};
    info.fpRets = {xmm(0)};
    info.homeSpace = 32;
  } else if (c == Convention::Cdecl) {
    // r8 is the x87 control word on i386 (X87.cpp): preserved.
    for (unsigned r : {RBX, RBP, RSI, RDI, R8})
      info.calleeSaved.set(r);
    for (unsigned r : {RAX, RDX})
      info.returned.set(r);
    info.intRets = {RAX, RDX};
    // Float results in st0 (xmm8 on i386). Arguments are on the stack (no
    // argument registers).
    info.returned.set(xmm(8));
    info.fpRets = {xmm(8)};
  }
}

// ARM state indices (Target/Common/ArchState.cpp).
void initArm(ConventionInfo &info, Convention c) {
  constexpr unsigned kSp = 13, kD0 = 29, kTpidr = 61;
  for (unsigned i : {kSp, kTpidr, info.arch->memIdx})
    info.calleeSaved.set(i);
  if (!isArm32(c))
    return;
  for (unsigned r = 4; r <= 11; ++r)
    info.calleeSaved.set(r);
  for (unsigned d = 8; d < 16; ++d) // whole 64-bit d registers
    info.calleeSaved.set(kD0 + d);
  for (unsigned r = 0; r < 4; ++r) {
    info.arguments.set(r);
    info.intArgs.push_back(r);
  }
  for (unsigned r = 0; r < 2; ++r) {
    info.returned.set(r);
    info.intRets.push_back(r);
  }
  if (c == Convention::AAPCSVFP) {
    // s0-s15 are the halves of d0-d7; homogeneous aggregates return in
    // d0-d3.
    for (unsigned d = 0; d < 8; ++d) {
      info.arguments.set(kD0 + d);
      info.fpArgs.push_back(kD0 + d);
    }
    for (unsigned d = 0; d < 4; ++d) {
      info.returned.set(kD0 + d);
      info.fpRets.push_back(kD0 + d);
    }
  }
}

void initA64(ConventionInfo &info, Convention c) {
  using namespace a64i;
  for (unsigned i : {kSp, kTpidr, info.arch->memIdx})
    info.calleeSaved.set(i);
  if (c != Convention::AAPCS64)
    return;
  // x19-x28 and the frame pointer x29. Only the low 64 bits of v8-v15 (d8-d15)
  // are preserved by AAPCS64, tracked separately in calleeSavedLow64.
  for (unsigned r = 19; r <= 29; ++r)
    info.calleeSaved.set(r);
  for (unsigned r = 8; r <= 15; ++r)
    info.calleeSavedLow64.set(kV0 + r);
  for (unsigned r = 0; r < 8; ++r) {
    info.arguments.set(r);
    info.intArgs.push_back(r);
    info.arguments.set(kV0 + r);
    info.fpArgs.push_back(kV0 + r);
  }
  info.arguments.set(8); // indirect result location
  for (unsigned r = 0; r < 2; ++r) {
    info.returned.set(r);
    info.intRets.push_back(r);
  }
  for (unsigned r = 0; r < 4; ++r) { // homogeneous aggregates: v0-v3
    info.returned.set(kV0 + r);
    info.fpRets.push_back(kV0 + r);
  }
}

} // namespace

ConventionInfo common::conventionInfo(Convention c, Arch arch) {
  if (auto ca = conventionArch(c))
    arch = *ca;
  ConventionInfo info;
  info.convention = c;
  info.arch = &archInfo(arch);
  unsigned n = info.arch->numValues;
  info.calleeSaved.resize(n);
  info.calleeSavedLow64.resize(n);
  info.returned.resize(n);
  info.arguments.resize(n);
  if (arch == Arch::X86_64 || arch == Arch::X86_32)
    initX86(info, c);
  else if (arch == Arch::ARM)
    initArm(info, c);
  else
    initA64(info, c);
  return info;
}
