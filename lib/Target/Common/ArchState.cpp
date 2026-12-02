//===- ArchState.cpp - Machine-state layout descriptors -------------------===//
//
// The layouts must match the front ends' MachineState structs
// (Target/X86/MachineState.h, Target/AArch64/MachineState.h); both check it
// with static_asserts.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/Common/ArchState.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::common;

namespace {

// x86-64: 16 GPRs, 6 flags (mach::FlagKind order), 16 xmm, fs/gs bases,
// 16 upper ymm halves, memory.
namespace x86l {
constexpr unsigned kGPRs = 16, kFlags = 6, kXmm = 16, kSegs = 2, kYmmh = 16;
constexpr unsigned kFlag0 = kGPRs, kXmm0 = kFlag0 + kFlags,
                   kSeg0 = kXmm0 + kXmm, kYmmh0 = kSeg0 + kSegs,
                   kMem = kYmmh0 + kYmmh;
const char *const kGprNames[] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                 "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                 "r12", "r13", "r14", "r15"};
// i386 keeps the x87 control word and C0-C3 in r8-r12 (X87.cpp).
const char *const kGprNames32[] = {"eax", "ecx", "edx", "ebx", "esp", "ebp",
                                   "esi", "edi", "fpcw", "c0", "c1", "c2",
                                   "c3", "r13d", "r14d", "r15d"};
const char *const kFlagNames[] = {"cf", "pf", "af", "zf", "sf", "of"};
const char *const kSegNames[] = {"fsbase", "gsbase"};
} // namespace x86l

// AArch64: x0-x30, sp, the flags n z c v, v0-v31 (128 bits), tpidr_el0,
// memory.
namespace a64l {
constexpr unsigned kX = 31, kFlags = 4, kV = 32;
constexpr unsigned kSp = kX, kFlag0 = kSp + 1, kV0 = kFlag0 + kFlags,
                   kTpidr = kV0 + kV, kMem = kTpidr + 1;
const char *const kFlagNames[] = {"n", "z", "c", "v"};
} // namespace a64l

const ArchInfo kX86 = {Arch::X86_64,
                       "x86_64",
                       x86l::kMem + 1,
                       x86l::kMem,
                       /*spIdx=*/4,
                       /*linkReg=*/std::nullopt,
                       /*callPushBytes=*/8,
                       x86l::kGPRs,
                       x86l::kFlag0,
                       x86l::kFlags};

const ArchInfo kX86_32 = {Arch::X86_32,
                          "i386",
                          x86l::kMem + 1,
                          x86l::kMem,
                          /*spIdx=*/4,
                          /*linkReg=*/std::nullopt,
                          /*callPushBytes=*/4,
                          x86l::kGPRs,
                          x86l::kFlag0,
                          x86l::kFlags,
                          /*pointerBytes=*/4};

// ARMv7: r0-r12, sp, lr (pc is not state), the flags n z c v q and
// ge0-ge3 (parallel add/subtract, sel), FPSCR's n z c v (fpn..fpv) and
// qc, d0-d31
// (64 bits; s and q registers are views of them), tpidruro, memory.
namespace arml {
constexpr unsigned kGPRs = 15, kFlags = 14, kD = 32;
constexpr unsigned kSp = 13, kLr = 14, kFlag0 = kGPRs, kD0 = kFlag0 + kFlags,
                   kTpidr = kD0 + kD, kMem = kTpidr + 1;
const char *const kFlagNames[] = {"n", "z", "c", "v", "q",
                                  "ge0", "ge1", "ge2", "ge3", "fpn", "fpz",
                                  "fpc", "fpv", "qc"};
} // namespace arml

const ArchInfo kArm = {Arch::ARM,
                       "arm",
                       arml::kMem + 1,
                       arml::kMem,
                       arml::kSp,
                       /*linkReg=*/arml::kLr,
                       /*callPushBytes=*/0,
                       arml::kGPRs,
                       arml::kFlag0,
                       arml::kFlags,
                       /*pointerBytes=*/4};

const ArchInfo kA64 = {Arch::AArch64,
                       "aarch64",
                       a64l::kMem + 1,
                       a64l::kMem,
                       a64l::kSp,
                       /*linkReg=*/30,
                       /*callPushBytes=*/0,
                       /*numGPRs=*/a64l::kSp + 1,
                       a64l::kFlag0,
                       a64l::kFlags};

} // namespace

const ArchInfo &common::archInfo(Arch a) {
  switch (a) {
  case Arch::AArch64: return kA64;
  case Arch::X86_32: return kX86_32;
  case Arch::ARM: return kArm;
  case Arch::X86_64: break;
  }
  return kX86;
}

StateRole ArchInfo::role(unsigned i) const {
  if (i == memIdx)
    return StateRole::Memory;
  if (i == spIdx)
    return StateRole::StackPointer;
  if (i < numGPRs)
    return StateRole::GPR;
  if (i >= flagIdx0 && i < flagIdx0 + numFlags)
    return StateRole::Flag;
  if (isX86())
    return i >= x86l::kSeg0 && i < x86l::kYmmh0 ? StateRole::Special
                                                : StateRole::Vector;
  if (arch == Arch::ARM)
    return i == arml::kTpidr ? StateRole::Special : StateRole::Vector;
  return i == a64l::kTpidr ? StateRole::Special : StateRole::Vector;
}

std::string ArchInfo::valueName(unsigned i) const {
  if (i == memIdx)
    return "mem";
  if (isX86()) {
    using namespace x86l;
    if (i < kGPRs)
      return arch == Arch::X86_32 ? kGprNames32[i] : kGprNames[i];
    if (i < kXmm0)
      return kFlagNames[i - kFlag0];
    if (i < kSeg0) {
      if (arch == Arch::X86_32 && i - kXmm0 >= 8) // x87 stack (X87.cpp)
        return "st" + std::to_string(i - kXmm0 - 8);
      return "xmm" + std::to_string(i - kXmm0);
    }
    if (i < kYmmh0)
      return kSegNames[i - kSeg0];
    return "ymmh" + std::to_string(i - kYmmh0);
  }
  if (arch == Arch::ARM) {
    using namespace arml;
    if (i < kSp)
      return "r" + std::to_string(i);
    if (i == kSp)
      return "sp";
    if (i == kLr)
      return "lr";
    if (i < kD0)
      return kFlagNames[i - kFlag0];
    if (i < kTpidr)
      return "d" + std::to_string(i - kD0);
    return "tpidruro";
  }
  using namespace a64l;
  if (i < kX)
    return "x" + std::to_string(i);
  if (i == kSp)
    return "sp";
  if (i < kV0)
    return kFlagNames[i - kFlag0];
  if (i < kTpidr)
    return "v" + std::to_string(i - kV0);
  return "tpidr_el0";
}

SmallVector<Type> ArchInfo::types(MLIRContext *ctx) const {
  SmallVector<Type> out;
  for (unsigned i = 0; i < numValues; ++i) {
    switch (role(i)) {
    case StateRole::Memory:
      out.push_back(mach::MemType::get(ctx));
      break;
    case StateRole::Flag:
      out.push_back(IntegerType::get(ctx, 1));
      break;
    case StateRole::Vector:
      out.push_back(IntegerType::get(ctx, arch == Arch::ARM ? 64 : 128));
      break;
    default:
      out.push_back(IntegerType::get(ctx, 64));
    }
  }
  return out;
}

const ArchInfo *common::archOf(func::FuncOp fn) {
  const ArchInfo *a = &kX86;
  if (auto s = fn->getAttrOfType<StringAttr>(kArchAttr)) {
    auto arch = parseArch(s.getValue());
    if (!arch)
      return nullptr;
    a = &archInfo(*arch);
  }
  if (fn.getNumArguments() != a->numValues ||
      !isa<mach::MemType>(fn.getArgument(a->memIdx).getType()))
    return nullptr;
  return a;
}

std::optional<Arch> common::parseArch(StringRef name) {
  if (name == "x86_64" || name == "x86-64")
    return Arch::X86_64;
  if (name == "aarch64" || name == "arm64")
    return Arch::AArch64;
  if (name == "i386" || name == "x86" || name == "i686")
    return Arch::X86_32;
  if (name == "arm" || name == "armv7" || name == "thumb")
    return Arch::ARM;
  return std::nullopt;
}
