//===- SemBuilder.h - Builder API for generated AArch64 semantics -*- C++ -*-===//
//
// The TableGen-generated semantic functions (AArch64Semantics.inc) are
// written against this API. Operands are those of the MC instruction
// (MCInst), in MC order: registers, and immediates as MC encodes them
// (scaled offsets, shift/extend encodings, bitmask immediates); the helpers
// below decode them.
//
// Reads always see the state at instruction start; writes become visible
// only to the next instruction.
//
// Flags use mach.flag: N = sf, Z = zf, V = of; C = cf for additions and
// !cf for subtractions (Arm's carry is "no borrow").
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_AARCH64_SEMBUILDER_H
#define KRAFTWERK_TARGET_AARCH64_SEMBUILDER_H

#include "kraftwerk/Target/AArch64/Decoder.h"
#include "kraftwerk/Target/AArch64/MachineState.h"
#include "kraftwerk/Target/Common/Lifter.h"
#include "kraftwerk/Target/Common/SemCore.h"

#include "llvm/MC/MCInst.h"

namespace kraftwerk::a64 {

using common::Terminator;

class SemBuilder : public common::SemCore {
public:
  SemBuilder(mlir::OpBuilder &b, MachineState &state, Decoder &dec)
      : SemCore(b), state(state), dec(dec) {
    mem = &next.mem;
  }

  /// Starts lifting `inst` at `pc`; the initial state is the current one.
  void begin(uint64_t pc, const llvm::MCInst &inst, mlir::Location loc);
  /// Commits all writes into the state. Fails if an operand could not be
  /// lifted (diagnostic in `error()`).
  mlir::LogicalResult finish();
  const Terminator &terminator() const { return term; }
  uint64_t pc() const { return curPc; }

  //===--- Operands ----------------------------------------------------===//
  /// Register operand at its width (xzr/wzr read 0; b/h/s/d/q the low bits
  /// of v), or an immediate as an i64 constant.
  Value op(unsigned i);
  /// Writes a register operand: w registers zero-extend into x, xzr/wzr
  /// drop the write, scalar FP/SIMD registers zero the rest of v.
  void setOp(unsigned i, Value v);
  /// Width of operand 0 if it is a register, else 64: the data width of
  /// most instructions (32 for the W forms).
  unsigned width() const;
  /// Width of register operand i.
  unsigned opWidth(unsigned i) const;
  /// Immediate i as a constant of the data width (`width()`).
  Value imm(unsigned i);
  /// Immediate i times `scale` as an i64 constant (scaled offsets; MC gives
  /// signed offsets as negative numbers).
  Value immx(unsigned i, int64_t scale);
  /// Register i shifted as encoded in immediate i+1 (lsl/lsr/asr/ror).
  Value shifted(unsigned i);
  /// Register i extended as encoded in immediate i+1 (uxtb..sxtx, then lsl
  /// by 0-4), at the data width.
  Value extended(unsigned i);
  /// Bitmask immediate i (logical instructions) decoded at the data width.
  Value logimm(unsigned i);
  /// Register offset of a load/store: register i, extended/sign-extended as
  /// immediate i+1 says, shifted by log2(size) if immediate i+2 is set.
  Value roff(unsigned i, unsigned size);
  /// pc-relative immediate i: pc + imm * 4 (branches), pc + imm (adr),
  /// page(pc) + imm * 4096 (adrp).
  Value pcrel(unsigned i);
  Value adr(unsigned i);
  Value adrp(unsigned i);
  /// Bitfield moves on operands i (source), i+1 (immr), i+2 (imms); bfm
  /// also reads the destination's old value from operand i-1.
  Value ubfm(unsigned i);
  Value sbfm(unsigned i);
  Value bfm(unsigned i);
  /// extr: (op i : op i+1) >> imm i+2, at the data width.
  Value extr(unsigned i);
  /// movk: operand i (old value) with imm16 i+1 inserted at shift imm i+2.
  Value movk(unsigned i);
  /// movz / movn value: imm16 i shifted by imm i+1 (movn inverts it).
  Value movz(unsigned i);
  Value movn(unsigned i);
  /// zext/trunc to the width of operand i / to the data width; register
  /// shift counts modulo the data width.
  Value zextto(unsigned i, Value v) { return zext(opWidth(i), v); }
  Value sextto(unsigned i, Value v) { return sext(opWidth(i), v); }
  Value zextw(Value v) { return zext(width(), v); }
  Value id(Value v) { return v; }
  Value shcount(Value v) {
    return and_(zextw(v), cst(width() - 1, width()));
  }
  /// The condition encoded in immediate i, from the current flags.
  Value cond(unsigned i);
  /// Condition `cc` (CondCode) as i1.
  Value condCode(unsigned cc);

  //===--- Registers and flags -----------------------------------------===//
  Value gpr(Reg r);
  void setGpr(Reg r, Value v);
  Value flag(Flag f);
  void setFlag(Flag f, Value v);
  Value tpidr() { return state.tpidr; }
  void setTpidr(Value v) { next.tpidr = v; }
  /// Sets NZCV as `kind` (add, adc, sub, sbb, logic) defines them on `args`
  /// (Arm carry: !cf for sub and sbb).
  void nzcv(FlagOp kind, llvm::ArrayRef<Value> args);
  void nzcv(FlagOp kind, Value a) { nzcv(kind, llvm::ArrayRef<Value>{a}); }
  void nzcv(FlagOp kind, Value a, Value b2) {
    nzcv(kind, llvm::ArrayRef<Value>{a, b2});
  }
  void nzcv(FlagOp kind, Value a, Value b2, Value c) {
    nzcv(kind, llvm::ArrayRef<Value>{a, b2, c});
  }
  /// ccmp/ccmn: NZCV from `kind` on (a, b) if `c`, else the 4-bit
  /// immediate i.
  void ccmp(Value c, FlagOp kind, Value a, Value b2, unsigned i);
  /// Sets NZCV from the low 4 bits of `v` (bit 3 = N), msr nzcv.
  void setNZCV(Value v);
  /// NZCV as bits 31..28 of an i64 (mrs nzcv).
  Value getNZCV();

  //===--- AArch64 arithmetic ------------------------------------------===//
  /// Divisions as AArch64 defines them: x / 0 = 0, INT_MIN / -1 = INT_MIN.
  Value sdivA(Value a, Value b2);
  Value udivA(Value a, Value b2);
  /// Bit reversal, count leading sign bits.
  Value rbit(Value a);
  Value cls(Value a);
  /// Byte reversal within each `lw`-bit lane (rev16, rev32).
  Value revLanes(unsigned lw, Value a);
  /// The value of a system register read (mrs); null if not modelled.
  Value mrs(unsigned i);
  void msr(unsigned i, Value v);

  //===--- Floating point (FPCR = 0: round to nearest even, no flush, ---===//
  //===--- NaNs propagated) ---------------------------------------------===//
  /// fmin/fmax: NaN if either is NaN, -0 < +0.
  Value fminA(Value a, Value b2);
  Value fmaxA(Value a, Value b2);
  /// fminnm/fmaxnm: a quiet NaN operand loses against a number.
  Value fminnm(Value a, Value b2);
  Value fmaxnm(Value a, Value b2);
  /// NZCV of fcmp: less 1000, equal 0110, greater 0010, unordered 0011.
  void fcmpNZCV(Value a, Value b2);
  /// fccmp: fcmp flags if `c`, else the 4-bit immediate i.
  void fccmp(Value c, Value a, Value b2, unsigned i);
  /// Same with the fixed-point fraction bits from immediate i.
  Value fcvtIntFixed(unsigned w, bool isSigned, Value a, unsigned i) {
    return fcvtInt(w, isSigned, 3, a, unsigned(rawImm(i)));
  }
  Value itofpFixed(unsigned fw, bool isSigned, Value a, unsigned i) {
    return itofp(fw, isSigned, a, unsigned(rawImm(i)));
  }
  /// fmov #imm: VFPExpandImm of the 8-bit immediate i at width `w`.
  Value fpimm(unsigned i, unsigned w);

  //===--- Advanced SIMD -----------------------------------------------===//
  /// Width-neutral lane helpers: an i1 as an all-ones/zero mask of `like`'s
  /// width, the low half of a value, saturation to `like`'s width.
  Value mask(Value like, Value c) { return sext(widthOf(like), c); }
  Value halve(Value v) { return trunc(widthOf(v) / 2, v); }
  Value ssatl(Value like, Value v) { return ssat(widthOf(like), v); }
  Value usatl(Value like, Value v) { return usat(widthOf(like), v); }
  /// Unsigned saturating narrow to half the width.
  Value uqhalve(Value v) {
    unsigned h = widthOf(v) / 2;
    Value max = zext(widthOf(v), cst(-1, h));
    return trunc(h, select(ugt(v, max), max, v));
  }
  /// Lane `imm i2` of register operand i, `lw` bits wide.
  Value lane(unsigned i, unsigned lw, unsigned i2);
  /// Modified immediates: each bit of imm i is a byte of 0xff (64 bits);
  /// imm i << imm i+1 at `w` bits; imm i << s | ones(s) with the MSL amount
  /// s in imm i+1 (at `w` bits).
  Value bytemask(unsigned i);
  Value shimm(unsigned i, unsigned w);
  Value mslimm(unsigned i, unsigned w);
  /// Structure loads/stores of `n` registers with `ew`-bit elements: `v`
  /// holds memory (lowest address in the low bits); deint gives the
  /// registers concatenated (the first lowest), inter the inverse.
  Value deint(unsigned n, unsigned ew, Value v);
  Value inter(unsigned n, unsigned ew, Value v);
  /// Post-increment of a structure load/store: register operand i, or
  /// `bytes` if that is xzr (the immediate form).
  Value postoff(unsigned i, unsigned bytes);
  /// ushl/sshl: each lane of `a` shifted by the signed low byte of the same
  /// lane of `cnt` (negative: right, arithmetic for signed).
  Value vshl(unsigned lw, Value a, Value cnt, unsigned isSigned);
  /// tbl/tbx: bytes of `idx` select bytes of `table` (registers
  /// concatenated); out-of-range indices give 0 (tbl) or keep `old` (tbx,
  /// when `old` is given).
  Value tbl(Value table, Value idx, Value old);
  Value tbx(Value table, Value idx, Value old) { return tbl(table, idx, old); }
  Value tbl0(Value table, Value idx) { return tbl(table, idx, Value()); }
  /// Pairwise: lane i of the result combines lanes 2i, 2i+1 of `a` then of
  /// `b` (kinds add, umax, umin, smax, smin, fadd, fmax, fmin, fmaxnm,
  /// fminnm); reductions over all lanes (pairwise tree for FP).
  Value pairwise(llvm::StringRef kind, unsigned lw, Value a, Value b2);
  Value reduce(llvm::StringRef kind, unsigned lw, Value a);
  /// zip1/zip2/uzp1/uzp2/trn1/trn2 of the `lw`-bit lanes of a and b.
  Value perm(llvm::StringRef kind, unsigned lw, Value a, Value b2);
  /// ext: bytes imm i+2 .. of (op i+1 : op i).
  Value ext(unsigned i);
  /// The `lw`-bit lanes reversed within each `cont`-bit container.
  Value revin(unsigned cont, unsigned lw, Value a);
  /// Target-specific operation lowered via mach.opaque (e.g. ARMv8 crypto).
  template <typename... Vs>
  Value opaque(const char *kind, unsigned width, Vs... args) {
    return opaqueV(kind, width, {Value(args)...});
  }
  Value opaqueV(llvm::StringRef kind, unsigned width,
                llvm::ArrayRef<Value> args);

  //===--- Control -----------------------------------------------------===//
  Value nextPc();
  void jump(Value target);
  void branch(Value c, Value target);
  /// bl/blr: x30 = next pc, then the callee runs (mach.call).
  void call(Value target);
  void ret();
  void trap();
  /// svc: the Linux/Android system call ABI (immediate i must be 0):
  /// x0 = syscall(x8; x0-x5), memory may change, other registers kept.
  void svc(unsigned i);
  /// sys (dc/ic): dc zva zeroes its 64-byte block; user-level cache
  /// maintenance is a no-op; anything else is refused. Operands i..i+3 are
  /// op1, CRn, CRm, op2, i+4 the register.
  void sys(unsigned i);

private:
  const llvm::MCOperand &mcop(unsigned i);
  int64_t rawImm(unsigned i);
  Value readReg(const RegRef &r);
  Value bitfield(unsigned i, bool sign, Value base);

  MachineState &state; // committed state (instruction start until finish)
  MachineState next;   // pending writes
  Decoder &dec;
  const llvm::MCInst *inst = nullptr;
  uint64_t curPc = 0;
  Terminator term;
  Value pendingCall;
};

/// Generated from AArch64Semantics.td: lifts `sb`'s instruction with the
/// semantic for MC opcode `opcode`. False if there is none.
bool liftSemantics(SemBuilder &sb, Decoder &dec, unsigned opcode);

/// MC opcode names with a semantic, null-terminated (generated).
extern const char *const kSupportedOpcodes[];

} // namespace kraftwerk::a64

#endif
