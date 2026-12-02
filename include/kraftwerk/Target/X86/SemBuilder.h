//===- SemBuilder.h - Builder API for generated x86 semantics --*- C++ -*-===//
//
// The TableGen-generated semantic functions (X86Semantics.inc) are written
// against this API. One SemBuilder lifts one instruction at a time into
// mach/arith ops, reading and updating a MachineState.
//
// Reads (op, gpr, flag, ...) always see the state at instruction start;
// writes become visible only to the next instruction.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_X86_SEMBUILDER_H
#define KRAFTWERK_TARGET_X86_SEMBUILDER_H

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/Common/Lifter.h"
#include "kraftwerk/Target/Common/SemCore.h"
#include "kraftwerk/Target/X86/MachineState.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"

#include <Zydis/Zydis.h>
#include <optional>

namespace kraftwerk::x86 {

using common::Terminator;

class SemBuilder : public common::SemCore {
public:
  SemBuilder(mlir::OpBuilder &b, MachineState &state)
      : SemCore(b), state(state) {
    mem = &next.mem;
  }

  /// 32-bit mode (i386): return addresses and jump targets are 32 bits,
  /// widened into the 64-bit containers.
  bool mode32 = false;

  /// The constant target of the call this instruction makes, if any.
  std::optional<uint64_t> callTarget() const;
  /// The constant slot an indirect call loads its target from (an import).
  std::optional<uint64_t> callSlot() const;
  /// Bytes the callee pops besides the return address (stdcall `ret N`):
  /// recorded on the call as `kraftwerk.pops`.
  unsigned callPops = 0;

  /// x87 instructions (i386; see X87.cpp for the state they use).
  static bool isX87(ZydisMnemonic m);
  bool x87();

  /// Starts lifting `insn` at `pc`; the initial state is the current one.
  void begin(uint64_t pc, const ZydisDecodedInstruction &insn,
             const ZydisDecodedOperand *ops, mlir::Location loc);
  /// Commits all writes into the state. Returns failure if an operand could
  /// not be lifted (diagnostic in `error()`).
  mlir::LogicalResult finish();
  const Terminator &terminator() const { return term; }

  //===--- Instruction shape -------------------------------------------===//
  //
  // Operand indices are those of the semantic being run. For a VEX
  // instruction lifted with the semantic of its legacy SSE form (see
  // liftInstruction), they are mapped onto the VEX operands: the extra
  // vvvv source is what the legacy form reads from its destination.
  unsigned numOps() const {
    return insn->operand_count_visible - (remap ? 1 : 0);
  }
  /// Operand-kind pattern, e.g. "r,m" (r GPR, x XMM, y YMM, w YMM or
  /// 256-bit memory, m mem, i imm, ? any). Legacy semantics run for a
  /// 256-bit VEX instruction see YMM operands as `x`.
  bool matches(llvm::StringRef pattern) const;
  unsigned opWidth(unsigned i) const;
  unsigned width() const { return insn->operand_width; }
  /// VEX, or EVEX in the forms the lifter accepts (no masking, xmm/ymm
  /// 0-15), which behave like VEX.
  bool isVex() const {
    return insn->encoding == ZYDIS_INSTRUCTION_ENCODING_VEX ||
           insn->encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX;
  }
  /// An operand is encoded in VEX.vvvv (NDS/NDD).
  bool hasVvvvOperand() const;
  /// An operand is a YMM register or 256 bits of memory.
  bool hasWideOperand() const;
  /// Run a legacy SSE semantic for this VEX instruction: `remapVvvv` maps
  /// the legacy operands onto the VEX ones, `half` (0 or 1, or -1 for a
  /// 128-bit instruction or `whole`) selects the 128-bit half of 256-bit
  /// operands; `whole` runs it once on full 256-bit operands.
  void setLegacyMode(bool remapVvvv, int half, bool whole = false) {
    remap = remapVvvv;
    curHalf = half;
    legacyWide = whole || half >= 0;
    opCache.clear();
  }
  uint64_t pc() const { return curPc; }
  uint64_t nextPcValue() const { return curPc + insn->length; }

  //===--- Operands, registers, flags ----------------------------------===//
  Value op(unsigned i);
  void setOp(unsigned i, Value v);
  Value addr(unsigned i);
  Value gpr(Reg r);
  void setGpr(Reg r, Value v);
  /// Low `w` bits of `r`; writes follow x86 rules (32 zero-extends).
  Value reg(Reg r, unsigned w);
  void setReg(Reg r, unsigned w, Value v);
  /// `r` at the width of operand 0.
  Value acc(Reg r) { return reg(r, opWidth(0)); }
  void setAcc(Reg r, Value v) { setReg(r, opWidth(0), v); }
  /// Conditional writes: the destination keeps its full old value (no
  /// 32-bit zero extension) when `c` is false. Used by cmpxchg.
  void setOpIf(unsigned i, Value c, Value v);
  void setAccIf(Reg r, Value c, Value v);
  /// Full XMM register `i` (implicit operands such as blendv's xmm0).
  Value xmm(unsigned i) { return state.xmm[i]; }
  void setXmm(unsigned i, Value v);
  /// vzeroupper / vzeroall.
  void zeroUpper();
  void zeroAll();
  /// fs (0) / gs (1) segment base.
  Value seg(unsigned i) { return state.seg[i]; }
  void setSeg(unsigned i, Value v) { next.seg[i] = v; }
  Value flag(FlagKind f);
  void setFlag(FlagKind f, Value v);
  /// Sets every flag `kind` defines; undefined ones become mach.undef, except
  /// that inc/dec keep CF.
  void flags(FlagOp kind, llvm::ArrayRef<Value> args);
  void flags(FlagOp kind, Value a) { flags(kind, llvm::ArrayRef<Value>{a}); }
  void flags(FlagOp kind, Value a, Value b2) {
    flags(kind, llvm::ArrayRef<Value>{a, b2});
  }
  void flags(FlagOp kind, Value a, Value b2, Value c) {
    flags(kind, llvm::ArrayRef<Value>{a, b2, c});
  }
  /// Flags of a shift/rotate by an already-masked count: unchanged when the
  /// count is 0, OF undefined unless the count is 1.
  void shiftFlags(FlagOp kind, Value a, Value count);
  Value cond(CondCode cc);
  Value nextPc();
  Value bytes(unsigned i); // width of operand i in bytes, as i64
  /// Width of operand i as a constant of that width.
  Value wbits(unsigned i) { return cst(opWidth(i), opWidth(i)); }

  //===--- x86-specific values -----------------------------------------===//
  // (The arch-neutral value operations are in common::SemCore.)
  /// Shift count masked as x86 does (5 bits, 6 for 64-bit operands) and
  /// resized to the width of operand 0.
  Value shcount(Value c);
  Value resize(unsigned opIdx, Value a);  // zext/trunc to operand width
  Value zextto(unsigned opIdx, Value a);
  Value sextto(unsigned opIdx, Value a);
  /// roundss: mode imm[1:0] (nearest even, down, up, toward zero), or the
  /// MXCSR mode (nearest even) if imm[2] is set. `imm` must be a constant.
  Value froundImm(Value imm, Value a);
  /// cmpss predicate `imm & 7` (eq, lt, le, unord, neq, nlt, nle, ord;
  /// VEX: `imm & 31`, the 32 AVX predicates) as an all-ones / zero mask of
  /// the operand width.
  Value fcmpMask(Value imm, Value a, Value b2);
  /// Sets ZF/PF/CF as (u)comiss does and clears OF/SF/AF.
  void fcmpFlags(Value a, Value b2);
  /// Float -> `w`-bit integer, truncating; NaN and out-of-range values give
  /// the integer indefinite value 1 << (w - 1).
  Value fptosi(unsigned w, Value a);
  /// vcvtps2ph: single to half precision with the rounding mode in `imm`;
  /// only round to nearest (mode 0 or MXCSR) is supported.
  Value fpToHalf(Value imm, Value a);
  /// An operation LLVM has an x86 intrinsic for: mach.opaque "x86.KIND"
  /// with a `width`-bit result (see MachToLLVM for the kinds).
  template <typename... Vs>
  Value intrin(const char *kind, unsigned width, Vs... args) {
    return intrinV(kind, width, {Value(args)...});
  }
  Value intrinV(llvm::StringRef kind, unsigned width, llvm::ArrayRef<Value> args);
  /// Environment queries (mach.opaque): cpuid leaf `a`, subleaf `c` as
  /// i128 eax|ebx|ecx|edx (eax lowest); xgetbv XCR `c` and rdtsc as i64
  /// edx:eax.
  Value cpuid(Value a, Value c);
  Value xgetbv(Value c);
  Value rdtsc();
  /// rdrand / rdseed at the width of operand `opIdx`: the value with the
  /// success flag (CF) above it.
  Value rdrand(unsigned opIdx);
  Value rdseed(unsigned opIdx);

  //===--- Memory and control ------------------------------------------===//
  void push(Value v);
  Value pop(unsigned opIdx); // pop at the width of operand opIdx
  void jump(Value target);
  void branch(Value c, Value target);
  void call(Value target);
  void ret(Value extra = {});
  void trap();

private:
  /// VEX operand index for semantic operand `i` read / written.
  unsigned readIdx(unsigned i) const { return remap ? i + 1 : i; }
  unsigned writeIdx(unsigned i) const { return remap && i > 0 ? i + 1 : i; }
  Value addrOf(unsigned vexIdx);
  /// 256-bit memory operand split into halves in legacy mode.
  bool splitsMem(const ZydisDecodedOperand &o) const {
    return curHalf >= 0 && o.size == 256;
  }
  void writeVector(unsigned idx, bool ymmDst, Value v, Value mergeBase);
  Value commitReg(Reg r, unsigned off, unsigned w, Value base, Value v);
  MachineState &state;     // committed state (instruction start until finish)
  MachineState next;       // pending writes
  const ZydisDecodedInstruction *insn = nullptr;
  const ZydisDecodedOperand *ops = nullptr;
  uint64_t curPc = 0;
  llvm::SmallDenseMap<unsigned, Value, 4> opCache;
  Terminator term;
  mlir::Value pendingCall;
  bool remap = false; // legacy semantic, vvvv source (see numOps)
  int curHalf = -1;   // legacy semantic on a 256-bit instruction, per half
  bool legacyWide = false; // legacy semantic on a 256-bit instruction
};

/// Generated from X86Semantics.td. Returns false if no semantic matches.
bool liftSemantics(SemBuilder &sb, ZydisMnemonic mnemonic);

/// liftSemantics, plus VEX instructions without a semantic of their own
/// lifted with the semantic of their legacy SSE form: operands remapped,
/// upper bits zeroed, and 256-bit forms of in-lane operations lifted once
/// per 128-bit half.
bool liftInstruction(SemBuilder &sb, ZydisMnemonic mnemonic);

/// Mnemonics with at least one semantic, null-terminated (generated).
extern const char *const kSupportedMnemonics[];

} // namespace kraftwerk::x86

#endif
