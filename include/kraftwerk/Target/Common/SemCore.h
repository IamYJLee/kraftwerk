//===- SemCore.h - Architecture-neutral semantic builder core --*- C++ -*-===//
//
// The value operations generated instruction semantics are written against,
// shared by every front end (x86::SemBuilder, a64::SemBuilder). They build
// arith/math/mach ops at the current location; nothing here knows about
// operands, registers or flags of a particular architecture.
//
// Integers are the only value type: vectors are wide integers with lane 0
// in the low bits, floats are bit patterns.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_COMMON_SEMCORE_H
#define KRAFTWERK_TARGET_COMMON_SEMCORE_H

#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <optional>
#include <string>

namespace kraftwerk::common {

/// Value of `v` if it is computed from constants only (selector immediates
/// derived in a semantic, e.g. `(lshr imm, 2)`).
std::optional<llvm::APInt> evalConst(mlir::Value v, unsigned depth = 0);
std::optional<uint64_t> constValue(mlir::Value v);
/// f16 / f32 / f64 for a bit width of 16 / 32 / 64.
mlir::FloatType floatTypeOf(mlir::MLIRContext *ctx, unsigned w);

class SemCore {
public:
  using Value = mlir::Value;
  using FlagKind = mach::FlagKind;
  using FlagOp = mach::FlagOp;

  const std::string &error() const { return err; }

  //===--- Values ------------------------------------------------------===//
  Value cst(int64_t v, Value like);
  Value cst(int64_t v, unsigned w);
  Value cst(const llvm::APInt &v);
  Value undef(unsigned w);
  Value add(Value a, Value b);
  Value sub(Value a, Value b);
  Value mul(Value a, Value b);
  Value and_(Value a, Value b);
  Value or_(Value a, Value b);
  Value xor_(Value a, Value b);
  Value not_(Value a);
  Value neg(Value a);
  /// Safe shifts: counts >= width give 0 (sign fill for ashr).
  Value shl(Value a, Value c);
  Value lshr(Value a, Value c);
  Value ashr(Value a, Value c);
  /// Rotates by the count modulo the width.
  Value rol(Value a, Value c);
  Value ror(Value a, Value c);
  Value umulhi(Value a, Value b);
  Value smulhi(Value a, Value b);
  /// Divisions with a zero divisor replaced by 1 (x86 traps instead, AArch64
  /// defines the result as 0; LLVM division by zero would be undefined
  /// behaviour). Front ends select the architectural result themselves.
  Value udiv(Value a, Value b);
  Value sdiv(Value a, Value b);
  Value urem(Value a, Value b);
  Value srem(Value a, Value b);
  Value zext(unsigned w, Value a);
  Value sext(unsigned w, Value a);
  Value trunc(unsigned w, Value a);
  Value widen(Value a) { return zext(2 * widthOf(a), a); }
  Value swiden(Value a) { return sext(2 * widthOf(a), a); }
  Value slice(Value a, unsigned off, unsigned w);
  Value concat(Value hi, Value lo);
  /// mach.concat of `parts`, the first in the low bits.
  Value concatParts(llvm::ArrayRef<Value> parts);
  Value insertBits(Value v, Value into, unsigned off);
  Value select(Value c, Value a, Value b);
  Value eq(Value a, Value b);
  Value ne(Value a, Value b);
  Value ult(Value a, Value b);
  Value slt(Value a, Value b);
  Value bswap(Value a);
  Value ugt(Value a, Value b2) { return ult(b2, a); }
  Value sgt(Value a, Value b2) { return slt(b2, a); }
  Value umin(Value a, Value b2) { return select(ult(a, b2), a, b2); }
  Value umax(Value a, Value b2) { return select(ult(a, b2), b2, a); }
  Value smin(Value a, Value b2) { return select(slt(a, b2), a, b2); }
  Value smax(Value a, Value b2) { return select(slt(a, b2), b2, a); }
  /// Leading/trailing zero count (width for 0) and population count.
  Value ctlz(Value a);
  Value cttz(Value a);
  Value ctpop(Value a);
  /// Saturate the signed value `a` to a signed / unsigned `w`-bit value.
  Value ssat(unsigned w, Value a);
  Value usat(unsigned w, Value a);

  /// `lanes` splits its inputs into `laneWidth`-bit lanes, applies `fn` per
  /// lane and concatenates the results (which may have any equal width).
  using LaneFn1 = llvm::function_ref<Value(Value)>;
  using LaneFn2 = llvm::function_ref<Value(Value, Value)>;
  using LaneFn3 = llvm::function_ref<Value(Value, Value, Value)>;
  Value lanes(unsigned laneWidth, Value a, LaneFn1 fn);
  Value lanes(unsigned laneWidth, Value a, Value b2, LaneFn2 fn);
  Value lanes(unsigned laneWidth, Value a, Value b2, Value c, LaneFn3 fn);
  /// `n` copies of `v` (broadcasts), the first in the low bits.
  Value splat(unsigned n, Value v);
  /// Lane i is lane i of `b2` if the top bit of lane i of `mask` is set,
  /// else of `a` (blendvps, pblendvb).
  Value blendv(unsigned laneWidth, Value a, Value b2, Value mask);
  /// Masked load/store: lanes whose mask lane has its top bit set. The load
  /// reads the whole range and zeroes the other lanes; the store writes the
  /// old contents back into the other lanes (fault suppression for
  /// masked-off lanes is not modelled).
  Value maskLoad(unsigned laneWidth, Value addr, Value mask);
  void maskStore(unsigned laneWidth, Value addr, Value mask, Value v);
  /// Sum of the lanes of `a`, at lane width.
  Value hadd(unsigned laneWidth, Value a);
  /// Lane i of the result is lane `field_i(imm)` of `src`, where fields are
  /// log2(#lanes) bits wide, lowest first. `imm` must be a constant.
  Value shuffle(unsigned laneWidth, Value src, Value imm);
  /// `dst` with lane `imm mod #lanes` replaced by `v`.
  Value insertLane(unsigned laneWidth, Value dst, Value v, Value imm);
  /// Lane i is lane i of `b2` if bit i of the constant `imm` is set, else of
  /// `a`.
  Value blend(unsigned laneWidth, Value a, Value b2, Value imm);

  /// Scalar IEEE arithmetic on bit patterns (32 = single, 64 = double),
  /// round to nearest even, no flush to zero.
  enum class FArith { Add, Sub, Mul, Div, Min, Max };
  Value farith(FArith k, Value a, Value b2);
  Value fadd(Value a, Value b2) { return farith(FArith::Add, a, b2); }
  Value fsub(Value a, Value b2) { return farith(FArith::Sub, a, b2); }
  Value fmul(Value a, Value b2) { return farith(FArith::Mul, a, b2); }
  Value fdiv(Value a, Value b2) { return farith(FArith::Div, a, b2); }
  /// x86 minss/maxss: the second operand unless a < b (a > b).
  Value fmin(Value a, Value b2) { return farith(FArith::Min, a, b2); }
  Value fmax(Value a, Value b2) { return farith(FArith::Max, a, b2); }
  Value fsqrt(Value a);
  /// a * b + c with a single rounding (FMA).
  Value fma(Value a, Value b2, Value c);
  /// Flips the sign bit of a float bit pattern (exact negation).
  Value fneg(Value a);
  /// Round to an integral value, ties to even.
  Value fround(Value a);
  /// Integer -> float of width `fw`, rounding to nearest.
  Value sitofp(unsigned fw, Value a);
  /// Clears the sign bit (exact absolute value).
  Value fabs(Value a);
  /// Rounding modes: 0 nearest even (N), 1 toward -inf (M), 2 toward +inf
  /// (P), 3 toward zero (Z), 4 nearest away (A).
  Value frint(unsigned mode, Value a);
  /// Float -> `w`-bit integer: rounded as `mode` says, then saturated; NaN
  /// gives 0. `fbits` (fixed point) multiplies by 2^fbits first.
  Value fcvtInt(unsigned w, bool isSigned, unsigned mode, Value a,
                unsigned fbits = 0);
  /// Integer -> float of width `fw` (round to nearest), divided by 2^fbits.
  Value itofp(unsigned fw, bool isSigned, Value a, unsigned fbits = 0);
  /// FP compare of bit patterns with an arith predicate name (oeq, oge, ogt,
  /// ole, olt, une, uno, ...).
  Value fcmp(llvm::StringRef pred, Value a, Value b2);
  /// Float width conversion (16 = half precision).
  Value fpconv(unsigned fw, Value a);
  /// CRC-32C (Castagnoli, reflected) of `data` continuing from `crc` (i32).
  Value crc32c(Value crc, Value data);
  /// Parallel bit deposit / extract.
  Value pdep(Value src, Value mask);
  Value pext(Value src, Value mask);
  Value bit(Value a, Value index); // i1: bit `index` (taken modulo width)
  Value bitmask(Value like, Value index); // 1 << (index mod width)

  /// One flag of a flag computation, as a value.
  Value flagOf(FlagKind f, FlagOp kind, Value a);
  Value flagOf(FlagKind f, FlagOp kind, Value a, Value b2);

  //===--- Memory ------------------------------------------------------===//
  /// Loads see the pending memory state (earlier stores of the same
  /// instruction); stores replace it.
  Value load(unsigned w, Value addr);
  void store(Value addr, Value v);

protected:
  SemCore(mlir::OpBuilder &b) : b(b), loc(b.getUnknownLoc()) {}
  ~SemCore() = default;

  unsigned widthOf(Value v) const;
  void fail(const llvm::Twine &msg);
  /// The front end's pending memory state; set by the derived builder.
  Value &pendingMem() { return *mem; }

  mlir::OpBuilder &b;
  mlir::Location loc;
  std::string err;
  Value *mem = nullptr;
};

} // namespace kraftwerk::common

#endif
