//===- SemBuilder.cpp - Builder API for generated AArch64 semantics -------===//
//
// Reference: Arm Architecture Reference Manual (A64 pseudocode); the MC
// operand encodings follow LLVM's AArch64AddressingModes.h.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/AArch64/SemBuilder.h"

#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::a64;
using mach::FlagKind;
using mach::FlagOp;

//===----------------------------------------------------------------------===//
// Instruction lifecycle
//===----------------------------------------------------------------------===//

void SemBuilder::begin(uint64_t pc, const llvm::MCInst &i, Location l) {
  curPc = pc;
  inst = &i;
  loc = l;
  next = state;
  term = Terminator();
  err.clear();
  pendingCall = Value();
}

LogicalResult SemBuilder::finish() {
  if (!err.empty())
    return failure();
  state = next;
  if (pendingCall) {
    auto types = common::archInfo(common::Arch::AArch64).types(b.getContext());
    auto call =
        mach::CallOp::create(b, loc, types, pendingCall, state.flatten());
    state = MachineState::fromRange(call.getResults());
  }
  return success();
}

const llvm::MCOperand &SemBuilder::mcop(unsigned i) {
  static const llvm::MCOperand invalid;
  if (i >= inst->getNumOperands()) {
    fail("operand index out of range");
    return invalid;
  }
  return inst->getOperand(i);
}

int64_t SemBuilder::rawImm(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (!o.isImm()) {
    if (o.isValid())
      fail("operand is not an immediate");
    return 0;
  }
  return o.getImm();
}

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

Value SemBuilder::readReg(const RegRef &r) {
  switch (r.kind) {
  case RegRef::X:
    return state.x[r.idx];
  case RegRef::W:
    return slice(state.x[r.idx], 0, 32);
  case RegRef::SP:
    return slice(state.x[kSpIdx], 0, r.width);
  case RegRef::ZR:
    return cst(0, r.width);
  case RegRef::V:
    return slice(state.v[r.idx], 0, r.width);
  case RegRef::VTuple: {
    unsigned w = r.width / r.count;
    SmallVector<Value> parts;
    for (unsigned k = 0; k < r.count; ++k)
      parts.push_back(slice(state.v[(r.idx + k) % 32], 0, w));
    return concatParts(parts);
  }
  case RegRef::XPair:
    return concat(r.zrHigh ? cst(0, 64) : state.x[r.idx + 1], state.x[r.idx]);
  case RegRef::WPair:
    return concat(r.zrHigh ? cst(0, 32) : slice(state.x[r.idx + 1], 0, 32),
                  slice(state.x[r.idx], 0, 32));
  case RegRef::Unsupported:
    break;
  }
  fail("unsupported register");
  return cst(0, 64);
}

Value SemBuilder::op(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (o.isReg()) {
    RegRef r = dec.reg(o.getReg());
    if (r.kind == RegRef::Unsupported) {
      fail(llvm::Twine("unsupported register ") + dec.regName(o.getReg()));
      return cst(0, 64);
    }
    return readReg(r);
  }
  if (o.isImm())
    return cst(o.getImm(), 64);
  fail("unsupported operand kind");
  return cst(0, 64);
}

void SemBuilder::setOp(unsigned i, Value v) {
  const llvm::MCOperand &o = mcop(i);
  if (!o.isReg())
    return fail("operand is not a register");
  RegRef r = dec.reg(o.getReg());
  if (r.kind == RegRef::Unsupported)
    return fail(llvm::Twine("unsupported register ") +
                dec.regName(o.getReg()));
  if (widthOf(v) != r.width)
    return fail("write width does not match register width");
  switch (r.kind) {
  case RegRef::X:
  case RegRef::W:
    next.x[r.idx] = zext(64, v);
    return;
  case RegRef::SP:
    next.x[kSpIdx] = zext(64, v);
    return;
  case RegRef::ZR:
    return;
  case RegRef::V:
    next.v[r.idx] = zext(128, v);
    return;
  case RegRef::VTuple: {
    unsigned w = r.width / r.count;
    for (unsigned k = 0; k < r.count; ++k)
      next.v[(r.idx + k) % 32] = zext(128, slice(v, k * w, w));
    return;
  }
  case RegRef::XPair:
  case RegRef::WPair: {
    unsigned h = r.width / 2;
    next.x[r.idx] = zext(64, slice(v, 0, h));
    if (!r.zrHigh)
      next.x[r.idx + 1] = zext(64, slice(v, h, h));
    return;
  }
  case RegRef::Unsupported:
    return;
  }
}

unsigned SemBuilder::opWidth(unsigned i) const {
  if (i >= inst->getNumOperands() || !inst->getOperand(i).isReg())
    return 64;
  RegRef r = dec.reg(inst->getOperand(i).getReg());
  return r.width ? r.width : 64;
}

unsigned SemBuilder::width() const { return opWidth(0); }

Value SemBuilder::imm(unsigned i) { return cst(rawImm(i), width()); }

Value SemBuilder::immx(unsigned i, int64_t scale) {
  return cst(rawImm(i) * scale, 64);
}

Value SemBuilder::shifted(unsigned i) {
  Value v = op(i);
  unsigned enc = unsigned(rawImm(i + 1));
  unsigned amount = enc & 0x3f;
  unsigned w = widthOf(v);
  if (amount >= w) {
    fail("shift amount out of range");
    return v;
  }
  if (amount == 0)
    return v;
  Value n = cst(amount, w);
  switch ((enc >> 6) & 7) {
  case 0: return arith::ShLIOp::create(b, loc, v, n);
  case 1: return arith::ShRUIOp::create(b, loc, v, n);
  case 2: return arith::ShRSIOp::create(b, loc, v, n);
  case 3: return ror(v, n);
  default:
    fail("unsupported shift type");
    return v;
  }
}

Value SemBuilder::extended(unsigned i) {
  Value v = op(i);
  unsigned enc = unsigned(rawImm(i + 1));
  unsigned amount = enc & 7;
  unsigned type = (enc >> 3) & 7;
  unsigned w = width();
  if (amount > 4) {
    fail("extend shift out of range");
    return v;
  }
  static const unsigned srcBits[] = {8, 16, 32, 64};
  unsigned sw = std::min(srcBits[type & 3], widthOf(v));
  Value part = trunc(sw, v);
  Value e = type >= 4 ? sext(w, part) : zext(w, part);
  if (amount)
    e = arith::ShLIOp::create(b, loc, e, cst(amount, w));
  return e;
}

/// DecodeBitMasks for logical immediates: the replicated element.
static std::optional<uint64_t> decodeLogicalImm(uint64_t val, unsigned regSize) {
  unsigned n = (val >> 12) & 1, immr = (val >> 6) & 0x3f, imms = val & 0x3f;
  unsigned combined = (n << 6) | (~imms & 0x3f);
  if (combined == 0)
    return std::nullopt;
  unsigned len = llvm::Log2_32(combined);
  if (len < 1)
    return std::nullopt;
  unsigned size = 1u << len;
  if (size > regSize)
    return std::nullopt;
  unsigned levels = size - 1;
  unsigned s = imms & levels, r = immr & levels;
  if (s == levels)
    return std::nullopt; // all ones is reserved
  uint64_t elemMask = size == 64 ? ~0ull : (1ull << size) - 1;
  uint64_t pattern = (s + 1 == 64) ? ~0ull : (1ull << (s + 1)) - 1;
  if (r)
    pattern = ((pattern >> r) | (pattern << (size - r))) & elemMask;
  while (size < regSize) {
    pattern |= pattern << size;
    size *= 2;
  }
  if (regSize < 64)
    pattern &= (1ull << regSize) - 1;
  return pattern;
}

Value SemBuilder::logimm(unsigned i) {
  unsigned w = width();
  auto v = decodeLogicalImm(uint64_t(rawImm(i)), w);
  if (!v) {
    fail("reserved logical immediate");
    return cst(0, w);
  }
  return cst(int64_t(*v), w);
}

Value SemBuilder::roff(unsigned i, unsigned size) {
  Value r = op(i);
  bool sign = rawImm(i + 1) != 0;
  bool shift = rawImm(i + 2) != 0;
  Value off = widthOf(r) == 32 ? (sign ? sext(64, r) : zext(64, r)) : r;
  if (shift && size > 1)
    off = arith::ShLIOp::create(b, loc, off, cst(llvm::Log2_32(size), 64));
  return off;
}

Value SemBuilder::pcrel(unsigned i) {
  return cst(int64_t(curPc + uint64_t(rawImm(i) * 4)), 64);
}
Value SemBuilder::adr(unsigned i) {
  return cst(int64_t(curPc + uint64_t(rawImm(i))), 64);
}
Value SemBuilder::adrp(unsigned i) {
  return cst(int64_t((curPc & ~0xfffull) + uint64_t(rawImm(i)) * 4096), 64);
}

/// The bitfield masks of DecodeBitMasks(N, imms, immr, FALSE) at width w.
static void bitfieldMasks(unsigned w, unsigned immr, unsigned imms,
                          llvm::APInt &wmask, llvm::APInt &tmask) {
  unsigned levels = w - 1;
  unsigned s = imms & levels, r = immr & levels;
  unsigned d = (s - r) & levels;
  llvm::APInt welem = llvm::APInt::getLowBitsSet(w, s + 1);
  wmask = welem.rotr(r);
  tmask = llvm::APInt::getLowBitsSet(w, d + 1);
}

Value SemBuilder::bitfield(unsigned i, bool sign, Value base) {
  Value src = op(i);
  unsigned w = width();
  unsigned immr = unsigned(rawImm(i + 1)), imms = unsigned(rawImm(i + 2));
  if (widthOf(src) != w || immr >= w || imms >= w) {
    fail("bad bitfield operands");
    return cst(0, w);
  }
  llvm::APInt wmask, tmask;
  bitfieldMasks(w, immr, imms, wmask, tmask);
  Value rot = immr ? ror(src, cst(immr, w)) : src;
  Value bot = and_(rot, cst(wmask));
  if (base) // bfm: keep the destination outside wmask
    bot = or_(and_(base, cst(~wmask)), bot);
  Value top;
  if (base)
    top = base;
  else if (sign) // replicate bit `imms` of the source
    top = arith::ShRSIOp::create(
        b, loc, arith::ShLIOp::create(b, loc, src, cst(w - 1 - imms, w)),
        cst(w - 1, w));
  else
    top = cst(0, w);
  return or_(and_(top, cst(~tmask)), and_(bot, cst(tmask)));
}

Value SemBuilder::ubfm(unsigned i) { return bitfield(i, false, {}); }
Value SemBuilder::sbfm(unsigned i) { return bitfield(i, true, {}); }
Value SemBuilder::bfm(unsigned i) { return bitfield(i, false, op(i - 1)); }

Value SemBuilder::extr(unsigned i) {
  Value hi = op(i), lo = op(i + 1);
  unsigned w = width();
  unsigned lsb = unsigned(rawImm(i + 2));
  if (lsb >= w) {
    fail("extr lsb out of range");
    return lo;
  }
  if (lsb == 0)
    return lo;
  return or_(arith::ShRUIOp::create(b, loc, lo, cst(lsb, w)),
             arith::ShLIOp::create(b, loc, hi, cst(w - lsb, w)));
}

Value SemBuilder::movk(unsigned i) {
  Value old = op(i);
  unsigned shift = unsigned(rawImm(i + 2));
  if (shift + 16 > widthOf(old)) {
    fail("movk shift out of range");
    return old;
  }
  return insertBits(cst(rawImm(i + 1), 16), old, shift);
}

Value SemBuilder::movz(unsigned i) {
  unsigned w = width();
  uint64_t v = uint64_t(rawImm(i) & 0xffff) << rawImm(i + 1);
  return cst(int64_t(v), w);
}

Value SemBuilder::movn(unsigned i) {
  unsigned w = width();
  uint64_t v = ~(uint64_t(rawImm(i) & 0xffff) << rawImm(i + 1));
  return cst(int64_t(v), w);
}

Value SemBuilder::condCode(unsigned cc) {
  Value n = flag(Flag::N), z = flag(Flag::Z);
  Value c = flag(Flag::C), v = flag(Flag::V);
  auto lnot = [&](Value x) { return xor_(x, cst(1, 1)); };
  // Written so the flag canonicalizations apply: with C = !cf(sub),
  // !C | Z is cf | zf (ule).
  Value base;
  switch (cc >> 1) {
  case 0: base = z; break;                         // EQ
  case 1: base = c; break;                         // HS
  case 2: base = n; break;                         // MI
  case 3: base = v; break;                         // VS
  case 4: base = lnot(or_(lnot(c), z)); break;     // HI
  case 5: base = lnot(xor_(n, v)); break;          // GE
  case 6: base = lnot(or_(z, xor_(n, v))); break;  // GT
  default: return cst(1, 1);                       // AL, NV
  }
  return (cc & 1) ? lnot(base) : base;
}

Value SemBuilder::cond(unsigned i) { return condCode(unsigned(rawImm(i)) & 15); }

//===----------------------------------------------------------------------===//
// Registers and flags
//===----------------------------------------------------------------------===//

Value SemBuilder::gpr(Reg r) { return state.x[unsigned(r)]; }
void SemBuilder::setGpr(Reg r, Value v) {
  if (widthOf(v) != 64)
    return fail("setGpr width mismatch");
  next.x[unsigned(r)] = v;
}
Value SemBuilder::flag(Flag f) { return state.flags[unsigned(f)]; }
void SemBuilder::setFlag(Flag f, Value v) {
  if (widthOf(v) != 1)
    return fail("setFlag width mismatch");
  next.flags[unsigned(f)] = v;
}

void SemBuilder::nzcv(FlagOp kind, ArrayRef<Value> args) {
  auto f = [&](FlagKind k) -> Value {
    return mach::FlagOpOp::create(b, loc, b.getI1Type(), k, kind, args);
  };
  next.flags[unsigned(Flag::N)] = f(FlagKind::sf);
  next.flags[unsigned(Flag::Z)] = f(FlagKind::zf);
  switch (kind) {
  case FlagOp::add:
  case FlagOp::adc:
    next.flags[unsigned(Flag::C)] = f(FlagKind::cf);
    next.flags[unsigned(Flag::V)] = f(FlagKind::of);
    break;
  case FlagOp::sub:
  case FlagOp::sbb:
    next.flags[unsigned(Flag::C)] = xor_(f(FlagKind::cf), cst(1, 1));
    next.flags[unsigned(Flag::V)] = f(FlagKind::of);
    break;
  case FlagOp::logic:
    next.flags[unsigned(Flag::C)] = cst(0, 1);
    next.flags[unsigned(Flag::V)] = cst(0, 1);
    break;
  default:
    fail("flag operation without NZCV semantics");
  }
}

void SemBuilder::ccmp(Value c, FlagOp kind, Value a, Value b2, unsigned i) {
  unsigned imm = unsigned(rawImm(i)) & 15;
  nzcv(kind, a, b2);
  static const Flag order[] = {Flag::V, Flag::C, Flag::Z, Flag::N};
  for (unsigned bit = 0; bit < 4; ++bit) {
    Value &slot = next.flags[unsigned(order[bit])];
    slot = select(c, slot, cst((imm >> bit) & 1, 1));
  }
}

void SemBuilder::setNZCV(Value v) {
  next.flags[unsigned(Flag::N)] = slice(v, 3, 1);
  next.flags[unsigned(Flag::Z)] = slice(v, 2, 1);
  next.flags[unsigned(Flag::C)] = slice(v, 1, 1);
  next.flags[unsigned(Flag::V)] = slice(v, 0, 1);
}

Value SemBuilder::getNZCV() {
  Value r = cst(0, 64);
  static const Flag order[] = {Flag::V, Flag::C, Flag::Z, Flag::N};
  for (unsigned bit = 0; bit < 4; ++bit)
    r = or_(r, arith::ShLIOp::create(b, loc, zext(64, flag(order[bit])),
                                     cst(28 + bit, 64)));
  return r;
}

//===----------------------------------------------------------------------===//
// AArch64 arithmetic
//===----------------------------------------------------------------------===//

Value SemBuilder::sdivA(Value a, Value b2) {
  unsigned w = widthOf(a);
  Value ovf = and_(eq(a, cst(llvm::APInt::getSignedMinValue(w))),
                   eq(b2, cst(-1, w)));
  Value q = sdiv(a, select(ovf, cst(1, w), b2)); // INT_MIN / 1 = INT_MIN
  return select(eq(b2, cst(0, w)), cst(0, w), q);
}

Value SemBuilder::udivA(Value a, Value b2) {
  unsigned w = widthOf(a);
  return select(eq(b2, cst(0, w)), cst(0, w), udiv(a, b2));
}

Value SemBuilder::rbit(Value a) {
  unsigned w = widthOf(a);
  Value r = bswap(a);
  // Swap nibbles, bit pairs and bits within each byte.
  static const uint64_t masks[] = {0x0f0f0f0f0f0f0f0full, 0x3333333333333333ull,
                                   0x5555555555555555ull};
  unsigned shift = 4;
  for (uint64_t m : masks) {
    Value mk = cst(llvm::APInt(w, m, false, /*implicitTrunc=*/true));
    Value s = cst(shift, w);
    r = or_(and_(arith::ShRUIOp::create(b, loc, r, s), mk),
            arith::ShLIOp::create(b, loc, and_(r, mk), s));
    shift /= 2;
  }
  return r;
}

Value SemBuilder::cls(Value a) {
  unsigned w = widthOf(a);
  Value x = xor_(a, arith::ShRSIOp::create(b, loc, a, cst(1, w)));
  return sub(ctlz(x), cst(1, w));
}

Value SemBuilder::revLanes(unsigned lw, Value a) {
  return lanes(lw, a, [&](Value x) { return bswap(x); });
}

Value SemBuilder::opaqueV(llvm::StringRef kind, unsigned width,
                          llvm::ArrayRef<Value> args) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(width), kind, args);
}

/// System register encodings (op0:op1:CRn:CRm:op2) as MC gives them.
static constexpr unsigned sysreg(unsigned op0, unsigned op1, unsigned crn,
                                 unsigned crm, unsigned op2) {
  return (op0 << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2;
}

Value SemBuilder::mrs(unsigned i) {
  unsigned r = unsigned(rawImm(i));
  switch (r) {
  case sysreg(3, 3, 13, 0, 2): // TPIDR_EL0
    return state.tpidr;
  case sysreg(3, 3, 4, 2, 0): // NZCV
    return getNZCV();
  case sysreg(3, 3, 4, 4, 0): // FPCR: the default mode FP semantics assume
    return cst(0, 64);
  case sysreg(3, 3, 14, 0, 1): // CNTPCT_EL0
  case sysreg(3, 3, 14, 0, 2): // CNTVCT_EL0
    return mach::OpaqueOp::create(b, loc, b.getI64Type(), "a64.cntvct",
                                  ValueRange{});
  case sysreg(3, 3, 0, 0, 7): // DCZID_EL0: 64-byte blocks (DC ZVA)
    return cst(4, 64);
  default:
    fail("system register not modelled");
    return cst(0, 64);
  }
}

void SemBuilder::msr(unsigned i, Value v) {
  unsigned r = unsigned(rawImm(i));
  switch (r) {
  case sysreg(3, 3, 13, 0, 2):
    next.tpidr = v;
    return;
  case sysreg(3, 3, 4, 2, 0):
    setNZCV(trunc(4, arith::ShRUIOp::create(b, loc, v, cst(28, 64))));
    return;
  case sysreg(3, 3, 4, 4, 0): // FPCR: dropped (default mode assumed)
    return;
  default:
    fail("system register not modelled");
  }
}

//===----------------------------------------------------------------------===//
// Control
//===----------------------------------------------------------------------===//

Value SemBuilder::nextPc() { return cst(int64_t(curPc + 4), 64); }
void SemBuilder::jump(Value target) {
  term.kind = Terminator::Jump;
  term.target = target;
}
void SemBuilder::branch(Value c, Value target) {
  term.kind = Terminator::Branch;
  term.cond = c;
  term.target = target;
}
void SemBuilder::call(Value target) {
  next.x[30] = nextPc();
  pendingCall = target;
}
void SemBuilder::ret() { term.kind = Terminator::Return; }
void SemBuilder::trap() { term.kind = Terminator::Trap; }

void SemBuilder::svc(unsigned i) {
  if (rawImm(i) != 0)
    return fail("svc with a nonzero immediate is not modelled");
  SmallVector<Value> args(state.x.begin(), state.x.begin() + 6);
  auto sc = mach::SyscallOp::create(b, loc, b.getI64Type(),
                                    next.mem.getType(), state.x[8], args,
                                    next.mem);
  next.x[0] = sc.getResult();
  next.mem = sc.getMemOut();
}

//===----------------------------------------------------------------------===//
// Floating point
//===----------------------------------------------------------------------===//

namespace {
bool isFloatWidth(unsigned w) { return w == 16 || w == 32 || w == 64; }
} // namespace

#define KW_FLOAT_OPERANDS(a, b2)                                               \
  unsigned w = widthOf(a);                                                     \
  if (!isFloatWidth(w) || widthOf(b2) != w) {                                  \
    fail("float operands must be 16, 32 or 64 bits");                          \
    return a;                                                                  \
  }                                                                            \
  Type ft = common::floatTypeOf(b.getContext(), w);                            \
  Value x = arith::BitcastOp::create(b, loc, ft, a);                           \
  Value y = arith::BitcastOp::create(b, loc, ft, b2);

/// Arm returns NaNs quieted (a signalling NaN operand comes back with the
/// quiet bit set); the host's minimum/maximum may pass it through as is,
/// which matters when the result feeds fminnm/fmaxnm (reductions).
static Value quietNaN(SemBuilder &sb, OpBuilder &b, Location loc, Value bits,
                      Value f) {
  unsigned w = cast<IntegerType>(bits.getType()).getWidth();
  unsigned frac = w == 64 ? 52 : w == 32 ? 23 : 10;
  Value nan = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, f, f);
  Value quieted =
      sb.or_(bits, sb.cst(llvm::APInt::getOneBitSet(w, frac - 1)));
  return sb.select(nan, quieted, bits);
}

Value SemBuilder::fminA(Value a, Value b2) {
  KW_FLOAT_OPERANDS(a, b2)
  Value r = arith::MinimumFOp::create(b, loc, x, y);
  return quietNaN(*this, b, loc, arith::BitcastOp::create(b, loc, a.getType(), r),
                  r);
}
Value SemBuilder::fmaxA(Value a, Value b2) {
  KW_FLOAT_OPERANDS(a, b2)
  Value r = arith::MaximumFOp::create(b, loc, x, y);
  return quietNaN(*this, b, loc, arith::BitcastOp::create(b, loc, a.getType(), r),
                  r);
}

/// A quiet NaN: exponent all ones and the top fraction bit set.
static Value isQuietNaN(SemBuilder &sb, Value bits, unsigned w) {
  unsigned frac = w == 64 ? 52 : w == 32 ? 23 : 10;
  llvm::APInt quiet = llvm::APInt::getBitsSet(w, frac - 1, w - 1);
  return sb.eq(sb.and_(bits, sb.cst(quiet)), sb.cst(quiet));
}

Value SemBuilder::fminnm(Value a, Value b2) {
  Value m = fminA(a, b2);
  if (!err.empty())
    return a;
  unsigned w = widthOf(a);
  Value qa = isQuietNaN(*this, a, w), qb = isQuietNaN(*this, b2, w);
  // One quiet NaN and a non-NaN number: the number.
  Type ft = common::floatTypeOf(b.getContext(), w);
  auto nan = [&](Value v) -> Value {
    Value f = arith::BitcastOp::create(b, loc, ft, v);
    return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, f, f);
  };
  Value na = nan(a), nb = nan(b2);
  Value r = select(and_(qa, xor_(nb, cst(1, 1))), b2, m);
  return select(and_(qb, xor_(na, cst(1, 1))), a, r);
}
Value SemBuilder::fmaxnm(Value a, Value b2) {
  Value m = fmaxA(a, b2);
  if (!err.empty())
    return a;
  unsigned w = widthOf(a);
  Value qa = isQuietNaN(*this, a, w), qb = isQuietNaN(*this, b2, w);
  Type ft = common::floatTypeOf(b.getContext(), w);
  auto nan = [&](Value v) -> Value {
    Value f = arith::BitcastOp::create(b, loc, ft, v);
    return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, f, f);
  };
  Value na = nan(a), nb = nan(b2);
  Value r = select(and_(qa, xor_(nb, cst(1, 1))), b2, m);
  return select(and_(qb, xor_(na, cst(1, 1))), a, r);
}

void SemBuilder::fcmpNZCV(Value a, Value b2) {
  unsigned w = widthOf(a);
  if (!isFloatWidth(w) || widthOf(b2) != w)
    return fail("float operands must be 16, 32 or 64 bits");
  Type ft = common::floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  auto cmp = [&](arith::CmpFPredicate p) -> Value {
    return arith::CmpFOp::create(b, loc, p, x, y);
  };
  next.flags[unsigned(Flag::N)] = cmp(arith::CmpFPredicate::OLT);
  next.flags[unsigned(Flag::Z)] = cmp(arith::CmpFPredicate::OEQ);
  next.flags[unsigned(Flag::C)] = cmp(arith::CmpFPredicate::UGE);
  next.flags[unsigned(Flag::V)] = cmp(arith::CmpFPredicate::UNO);
}

void SemBuilder::fccmp(Value c, Value a, Value b2, unsigned i) {
  unsigned imm = unsigned(rawImm(i)) & 15;
  fcmpNZCV(a, b2);
  static const Flag order[] = {Flag::V, Flag::C, Flag::Z, Flag::N};
  for (unsigned bit = 0; bit < 4; ++bit) {
    Value &slot = next.flags[unsigned(order[bit])];
    slot = select(c, slot, cst((imm >> bit) & 1, 1));
  }
}

Value SemBuilder::fpimm(unsigned i, unsigned w) {
  uint64_t imm8 = uint64_t(rawImm(i)) & 0xff;
  unsigned e = w == 64 ? 11 : w == 32 ? 8 : 5;
  unsigned f = w - e - 1;
  uint64_t sign = (imm8 >> 7) & 1;
  uint64_t b6 = (imm8 >> 6) & 1;
  uint64_t exp = ((b6 ^ 1) << (e - 1)) |
                 ((b6 ? ((1ull << (e - 3)) - 1) : 0) << 2) | ((imm8 >> 4) & 3);
  uint64_t frac = (imm8 & 15) << (f - 4);
  uint64_t bits = (sign << (w - 1)) | (exp << f) | frac;
  return cst(llvm::APInt(w, bits));
}

void SemBuilder::sys(unsigned i) {
  unsigned op1 = unsigned(rawImm(i)), crn = unsigned(rawImm(i + 1)),
           crm = unsigned(rawImm(i + 2)), op2 = unsigned(rawImm(i + 3));
  if (op1 == 3 && crn == 7 && crm == 4 && op2 == 1) {
    // dc zva: zero the 64-byte block (dczid_el0 = 4) containing Xt.
    Value base = and_(op(i + 4), cst(~int64_t(63), 64));
    for (unsigned k = 0; k < 8; ++k)
      store(add(base, cst(8 * k, 64)), cst(0, 64));
    return;
  }
  // Cache maintenance to the point of coherency/unification and persistence
  // (dc cvac/cvau/civac/cvap/cvadp, ic ivau): no effect on the data.
  if (op1 == 3 && crn == 7 &&
      (((crm == 10 || crm == 11 || crm == 12 || crm == 13 || crm == 14) &&
        op2 == 1) ||
       (crm == 5 && op2 == 1)))
    return;
  fail("system instruction not modelled");
}

//===----------------------------------------------------------------------===//
// Advanced SIMD
//===----------------------------------------------------------------------===//

Value SemBuilder::lane(unsigned i, unsigned lw, unsigned i2) {
  Value v = op(i);
  unsigned idx = unsigned(rawImm(i2));
  if (lw * (idx + 1) > widthOf(v)) {
    fail("lane index out of range");
    return cst(0, lw);
  }
  return slice(v, lw * idx, lw);
}

Value SemBuilder::bytemask(unsigned i) {
  uint64_t imm = uint64_t(rawImm(i)), r = 0;
  for (unsigned k = 0; k < 8; ++k)
    if ((imm >> k) & 1)
      r |= 0xffull << (8 * k);
  return cst(int64_t(r), 64);
}

Value SemBuilder::shimm(unsigned i, unsigned w) {
  uint64_t v = uint64_t(rawImm(i) & 0xff) << (rawImm(i + 1) & 0x3f);
  return cst(llvm::APInt(w, v, false, /*implicitTrunc=*/true));
}

Value SemBuilder::mslimm(unsigned i, unsigned w) {
  unsigned sh = unsigned(rawImm(i + 1)) & 0x3f;
  uint64_t v = (uint64_t(rawImm(i) & 0xff) << sh) | ((1ull << sh) - 1);
  return cst(llvm::APInt(w, v, false, /*implicitTrunc=*/true));
}

Value SemBuilder::deint(unsigned n, unsigned ew, Value v) {
  unsigned total = widthOf(v), perReg = total / n, count = perReg / ew;
  SmallVector<Value> parts;
  for (unsigned r = 0; r < n; ++r)
    for (unsigned j = 0; j < count; ++j)
      parts.push_back(slice(v, (j * n + r) * ew, ew));
  return concatParts(parts);
}

Value SemBuilder::inter(unsigned n, unsigned ew, Value v) {
  unsigned total = widthOf(v), perReg = total / n, count = perReg / ew;
  SmallVector<Value> parts;
  for (unsigned j = 0; j < count; ++j)
    for (unsigned r = 0; r < n; ++r)
      parts.push_back(slice(v, r * perReg + j * ew, ew));
  return concatParts(parts);
}

Value SemBuilder::postoff(unsigned i, unsigned bytes) {
  const llvm::MCOperand &o = mcop(i);
  if (o.isReg() && dec.reg(o.getReg()).kind == RegRef::ZR)
    return cst(bytes, 64);
  return op(i);
}

Value SemBuilder::vshl(unsigned lw, Value a, Value cnt, unsigned isSigned) {
  return lanes(lw, a, cnt, [&](Value x, Value c) -> Value {
    Value n = sext(lw, trunc(8, c)); // the signed shift amount
    Value isNeg = slt(n, cst(0, lw));
    Value left = shl(x, n); // >= lw gives 0
    Value amt = select(isNeg, neg(n), cst(0, lw));
    Value right = isSigned ? ashr(x, amt) : lshr(x, amt);
    return select(isNeg, right, left);
  });
}

Value SemBuilder::tbl(Value table, Value idx, Value old) {
  unsigned tw = widthOf(table), n = widthOf(idx) / 8;
  Type wide = b.getIntegerType(tw);
  SmallVector<Value> parts;
  for (unsigned k = 0; k < n; ++k) {
    Value ix = slice(idx, 8 * k, 8);
    Value inRange = ult(zext(16, ix), cst(tw / 8, 16));
    Value sh = arith::ShLIOp::create(
        b, loc, arith::ExtUIOp::create(b, loc, wide, ix), cst(3, tw));
    // Out-of-range shift amounts are poison for LLVM: clamp them.
    sh = select(inRange, sh, cst(0, tw));
    Value byte = trunc(8, arith::ShRUIOp::create(b, loc, table, sh));
    Value other = old ? slice(old, 8 * k, 8) : cst(0, 8);
    parts.push_back(select(inRange, byte, other));
  }
  return concatParts(parts);
}

static Value combine(SemBuilder &sb, llvm::StringRef kind, Value x, Value y,
                     std::string &err) {
  if (kind == "add") return sb.add(x, y);
  if (kind == "umax") return sb.umax(x, y);
  if (kind == "umin") return sb.umin(x, y);
  if (kind == "smax") return sb.smax(x, y);
  if (kind == "smin") return sb.smin(x, y);
  if (kind == "fadd") return sb.fadd(x, y);
  if (kind == "fmax") return sb.fmaxA(x, y);
  if (kind == "fmin") return sb.fminA(x, y);
  if (kind == "fmaxnm") return sb.fmaxnm(x, y);
  if (kind == "fminnm") return sb.fminnm(x, y);
  err = ("unknown combining operation " + kind).str();
  return x;
}

Value SemBuilder::pairwise(llvm::StringRef kind, unsigned lw, Value a,
                           Value b2) {
  SmallVector<Value> parts;
  std::string e;
  for (Value src : {a, b2})
    for (unsigned off = 0; off + 2 * lw <= widthOf(src); off += 2 * lw)
      parts.push_back(combine(*this, kind, slice(src, off, lw),
                              slice(src, off + lw, lw), e));
  if (!e.empty())
    fail(e);
  return concatParts(parts);
}

Value SemBuilder::reduce(llvm::StringRef kind, unsigned lw, Value a) {
  std::string e;
  SmallVector<Value> vals;
  for (unsigned off = 0; off < widthOf(a); off += lw)
    vals.push_back(slice(a, off, lw));
  // A pairwise tree (Arm's order for the FP reductions; the same result
  // for the integer ones).
  while (vals.size() > 1) {
    SmallVector<Value> nextVals;
    for (size_t k = 0; k + 1 < vals.size(); k += 2)
      nextVals.push_back(combine(*this, kind, vals[k], vals[k + 1], e));
    vals = std::move(nextVals);
  }
  if (!e.empty())
    fail(e);
  return vals.front();
}

Value SemBuilder::perm(llvm::StringRef kind, unsigned lw, Value a, Value b2) {
  unsigned n = widthOf(a) / lw;
  auto L = [&](Value v, unsigned k) { return slice(v, k * lw, lw); };
  SmallVector<Value> parts;
  for (unsigned k = 0; k < n; ++k) {
    unsigned half = k / 2;
    if (kind == "zip1")
      parts.push_back(L(k % 2 ? b2 : a, half));
    else if (kind == "zip2")
      parts.push_back(L(k % 2 ? b2 : a, n / 2 + half));
    else if (kind == "uzp1")
      parts.push_back(k < n / 2 ? L(a, 2 * k) : L(b2, 2 * (k - n / 2)));
    else if (kind == "uzp2")
      parts.push_back(k < n / 2 ? L(a, 2 * k + 1) : L(b2, 2 * (k - n / 2) + 1));
    else if (kind == "trn1")
      parts.push_back(k % 2 ? L(b2, k - 1) : L(a, k));
    else if (kind == "trn2")
      parts.push_back(k % 2 ? L(b2, k) : L(a, k + 1));
    else {
      fail("unknown permutation");
      return a;
    }
  }
  return concatParts(parts);
}

Value SemBuilder::ext(unsigned i) {
  Value lo = op(i), hi = op(i + 1);
  unsigned w = widthOf(lo), pos = unsigned(rawImm(i + 2));
  if (pos * 8 >= w) {
    fail("ext index out of range");
    return lo;
  }
  if (pos == 0)
    return lo;
  return slice(concat(hi, lo), pos * 8, w);
}

Value SemBuilder::revin(unsigned cont, unsigned lw, Value a) {
  SmallVector<Value> parts;
  for (unsigned c = 0; c < widthOf(a); c += cont)
    for (unsigned k = cont / lw; k-- > 0;)
      parts.push_back(slice(a, c + k * lw, lw));
  return concatParts(parts);
}

