//===- SemCore.cpp - Architecture-neutral semantic builder core ----------===//

#include "kraftwerk/Target/Common/SemCore.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::common;

unsigned SemCore::widthOf(Value v) const {
  return cast<IntegerType>(v.getType()).getWidth();
}

void SemCore::fail(const Twine &msg) {
  if (err.empty())
    err = msg.str();
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

Value SemCore::cst(const APInt &v) {
  Type t = b.getIntegerType(v.getBitWidth());
  return arith::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, v));
}
Value SemCore::cst(int64_t v, unsigned w) {
  Type t = b.getIntegerType(w);
  return arith::ConstantOp::create(
      b, loc, t,
      b.getIntegerAttr(t, APInt(w, uint64_t(v), /*isSigned=*/true,
                                /*implicitTrunc=*/true)));
}
Value SemCore::cst(int64_t v, Value like) { return cst(v, widthOf(like)); }
Value SemCore::undef(unsigned w) {
  return mach::UndefOp::create(b, loc, b.getIntegerType(w));
}

Value SemCore::add(Value x, Value y) {
  return arith::AddIOp::create(b, loc, x, y);
}
Value SemCore::sub(Value x, Value y) {
  return arith::SubIOp::create(b, loc, x, y);
}
Value SemCore::mul(Value x, Value y) {
  return arith::MulIOp::create(b, loc, x, y);
}
Value SemCore::and_(Value x, Value y) {
  return arith::AndIOp::create(b, loc, x, y);
}
Value SemCore::or_(Value x, Value y) {
  return arith::OrIOp::create(b, loc, x, y);
}
Value SemCore::xor_(Value x, Value y) {
  return arith::XOrIOp::create(b, loc, x, y);
}
Value SemCore::not_(Value x) { return xor_(x, cst(-1, x)); }
Value SemCore::neg(Value x) { return sub(cst(0, x), x); }

/// Count `c` as a `w`-bit value plus whether it is >= w (counts may be
/// wider than the operand, e.g. psllq with an xmm count).
static std::pair<Value, Value> shiftCount(SemCore &sb, OpBuilder &b,
                                          Location loc, unsigned w, Value c) {
  unsigned cw = cast<IntegerType>(c.getType()).getWidth();
  Value big;
  if (cw > w) {
    big = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::uge, c,
                                sb.cst(w, cw));
    c = sb.trunc(w, c);
  } else {
    c = sb.zext(w, c);
    big = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::uge, c,
                                sb.cst(w, w));
  }
  return {c, big};
}
Value SemCore::shl(Value a, Value c) {
  auto [n, big] = shiftCount(*this, b, loc, widthOf(a), c);
  Value safe = select(big, cst(0, a), n);
  return select(big, cst(0, a), arith::ShLIOp::create(b, loc, a, safe));
}
Value SemCore::lshr(Value a, Value c) {
  auto [n, big] = shiftCount(*this, b, loc, widthOf(a), c);
  Value safe = select(big, cst(0, a), n);
  return select(big, cst(0, a), arith::ShRUIOp::create(b, loc, a, safe));
}
Value SemCore::ashr(Value a, Value c) {
  unsigned w = widthOf(a);
  auto [n, big] = shiftCount(*this, b, loc, w, c);
  return arith::ShRSIOp::create(b, loc, a, select(big, cst(w - 1, a), n));
}
Value SemCore::rol(Value a, Value c) {
  unsigned w = widthOf(a);
  Value n = arith::RemUIOp::create(b, loc, c, cst(w, c));
  Value inv = arith::RemUIOp::create(b, loc, sub(cst(w, c), n), cst(w, c));
  return or_(arith::ShLIOp::create(b, loc, a, n),
             arith::ShRUIOp::create(b, loc, a, inv));
}
Value SemCore::ror(Value a, Value c) {
  unsigned w = widthOf(a);
  Value n = arith::RemUIOp::create(b, loc, c, cst(w, c));
  Value inv = arith::RemUIOp::create(b, loc, sub(cst(w, c), n), cst(w, c));
  return or_(arith::ShRUIOp::create(b, loc, a, n),
             arith::ShLIOp::create(b, loc, a, inv));
}
Value SemCore::umulhi(Value x, Value y) {
  return arith::MulUIExtendedOp::create(b, loc, x, y).getHigh();
}
Value SemCore::smulhi(Value x, Value y) {
  return arith::MulSIExtendedOp::create(b, loc, x, y).getHigh();
}
static Value safeDivisor(SemCore &sb, Value d) {
  return sb.select(sb.eq(d, sb.cst(0, d)), sb.cst(1, d), d);
}
Value SemCore::udiv(Value x, Value y) {
  return arith::DivUIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemCore::sdiv(Value x, Value y) {
  return arith::DivSIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemCore::urem(Value x, Value y) {
  return arith::RemUIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemCore::srem(Value x, Value y) {
  return arith::RemSIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemCore::zext(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  if (aw == w)
    return a;
  if (aw > w)
    return trunc(w, a);
  return arith::ExtUIOp::create(b, loc, b.getIntegerType(w), a);
}
Value SemCore::sext(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  if (aw == w)
    return a;
  if (aw > w)
    return trunc(w, a);
  return arith::ExtSIOp::create(b, loc, b.getIntegerType(w), a);
}
Value SemCore::trunc(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  if (aw == w)
    return a;
  if (aw < w)
    return zext(w, a);
  return mach::SliceOp::create(b, loc, b.getIntegerType(w), a, 0);
}
Value SemCore::slice(Value a, unsigned off, unsigned w) {
  if (off == 0 && widthOf(a) == w)
    return a;
  return mach::SliceOp::create(b, loc, b.getIntegerType(w), a, off);
}
Value SemCore::concat(Value hi, Value lo) {
  return concatParts({lo, hi});
}
Value SemCore::concatParts(ArrayRef<Value> parts) {
  if (parts.size() == 1)
    return parts[0];
  unsigned w = 0;
  for (Value p : parts)
    w += widthOf(p);
  return mach::ConcatOp::create(b, loc, b.getIntegerType(w), parts);
}
Value SemCore::select(Value c, Value x, Value y) {
  return arith::SelectOp::create(b, loc, c, x, y);
}
Value SemCore::eq(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x, y);
}
Value SemCore::ne(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, x, y);
}
Value SemCore::ult(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, x, y);
}
Value SemCore::slt(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, y);
}
Value SemCore::bswap(Value a) {
  unsigned w = widthOf(a);
  Value r = cst(0, a);
  for (unsigned i = 0; i < w / 8; ++i)
    r = mach::InsertOp::create(b, loc, a.getType(), slice(a, 8 * i, 8), r,
                               w - 8 * (i + 1));
  return r;
}
Value SemCore::lanes(unsigned lw, Value a, LaneFn1 fn) {
  unsigned w = widthOf(a);
  SmallVector<Value> parts;
  for (unsigned off = 0; off < w; off += lw)
    parts.push_back(fn(slice(a, off, lw)));
  return concatParts(parts);
}
Value SemCore::lanes(unsigned lw, Value a, Value b2, LaneFn2 fn) {
  if (widthOf(a) != widthOf(b2)) {
    fail("lanes: operand widths differ");
    return a;
  }
  unsigned w = widthOf(a);
  SmallVector<Value> parts;
  for (unsigned off = 0; off < w; off += lw)
    parts.push_back(fn(slice(a, off, lw), slice(b2, off, lw)));
  return concatParts(parts);
}
Value SemCore::lanes(unsigned lw, Value a, Value b2, Value c,
                        LaneFn3 fn) {
  if (widthOf(a) != widthOf(b2) || widthOf(a) != widthOf(c)) {
    fail("lanes: operand widths differ");
    return a;
  }
  unsigned w = widthOf(a);
  SmallVector<Value> parts;
  for (unsigned off = 0; off < w; off += lw)
    parts.push_back(
        fn(slice(a, off, lw), slice(b2, off, lw), slice(c, off, lw)));
  return concatParts(parts);
}
Value SemCore::splat(unsigned n, Value v) {
  return concatParts(SmallVector<Value>(n, v));
}
Value SemCore::blendv(unsigned lw, Value a, Value b2, Value mask) {
  return lanes(lw, a, b2, mask, [&](Value x, Value y, Value m) {
    return select(trunc(1, lshr(m, cst(lw - 1, lw))), y, x);
  });
}
Value SemCore::maskLoad(unsigned lw, Value a, Value mask) {
  Value v = load(widthOf(mask), a);
  return lanes(lw, v, mask, [&](Value x, Value m) {
    return select(trunc(1, lshr(m, cst(lw - 1, lw))), x, cst(0, lw));
  });
}
void SemCore::maskStore(unsigned lw, Value a, Value mask, Value v) {
  Value old = load(widthOf(mask), a);
  store(a, lanes(lw, v, old, mask, [&](Value x, Value o, Value m) {
          return select(trunc(1, lshr(m, cst(lw - 1, lw))), x, o);
        }));
}
Value SemCore::hadd(unsigned lw, Value a) {
  Value r = slice(a, 0, lw);
  for (unsigned off = lw; off < widthOf(a); off += lw)
    r = add(r, slice(a, off, lw));
  return r;
}
/// Value of `v` if it is computed from constants only (selector
/// immediates derived in a semantic, e.g. `(lshr imm, 2)`).
std::optional<APInt> common::evalConst(Value v, unsigned depth) {
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c)))
    return c;
  Operation *op = v.getDefiningOp();
  if (!op || depth > 16)
    return std::nullopt;
  SmallVector<APInt, 3> a;
  for (Value o : op->getOperands()) {
    auto x = evalConst(o, depth + 1);
    if (!x)
      return std::nullopt;
    a.push_back(*x);
  }
  unsigned w = 0;
  if (auto it = dyn_cast<IntegerType>(v.getType()))
    w = it.getWidth();
  else
    return std::nullopt;
  if (isa<arith::AndIOp>(op)) return a[0] & a[1];
  if (isa<arith::OrIOp>(op)) return a[0] | a[1];
  if (isa<arith::XOrIOp>(op)) return a[0] ^ a[1];
  if (isa<arith::AddIOp>(op)) return a[0] + a[1];
  if (isa<arith::SubIOp>(op)) return a[0] - a[1];
  if (isa<arith::MulIOp>(op)) return a[0] * a[1];
  if (isa<arith::ShLIOp>(op) && a[1].ult(w)) return a[0].shl(a[1]);
  if (isa<arith::ShRUIOp>(op) && a[1].ult(w)) return a[0].lshr(a[1]);
  if (isa<arith::ExtUIOp>(op)) return a[0].zext(w);
  if (isa<arith::ExtSIOp>(op)) return a[0].sext(w);
  if (isa<arith::TruncIOp>(op)) return a[0].trunc(w);
  if (auto s = dyn_cast<mach::SliceOp>(op))
    return a[0].extractBits(w, s.getOffset());
  if (isa<arith::SelectOp>(op)) return a[0].isOne() ? a[1] : a[2];
  if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
    using P = arith::CmpIPredicate;
    bool r;
    switch (cmp.getPredicate()) {
    case P::eq: r = a[0] == a[1]; break;
    case P::ne: r = a[0] != a[1]; break;
    case P::ult: r = a[0].ult(a[1]); break;
    case P::ule: r = a[0].ule(a[1]); break;
    case P::ugt: r = a[0].ugt(a[1]); break;
    case P::uge: r = a[0].uge(a[1]); break;
    case P::slt: r = a[0].slt(a[1]); break;
    case P::sle: r = a[0].sle(a[1]); break;
    case P::sgt: r = a[0].sgt(a[1]); break;
    case P::sge: r = a[0].sge(a[1]); break;
    }
    return APInt(1, r);
  }
  return std::nullopt;
}
std::optional<uint64_t> common::constValue(Value v) {
  auto c = evalConst(v);
  if (!c || c->getActiveBits() > 64)
    return std::nullopt;
  return c->getZExtValue();
}
Value SemCore::shuffle(unsigned lw, Value src, Value imm) {
  auto sel = constValue(imm);
  if (!sel) {
    fail("shuffle needs a constant selector");
    return src;
  }
  unsigned n = widthOf(src) / lw;
  unsigned bits = llvm::Log2_32(n);
  SmallVector<Value> parts;
  for (unsigned i = 0; i < n; ++i)
    parts.push_back(slice(src, lw * ((*sel >> (bits * i)) & (n - 1)), lw));
  return concatParts(parts);
}
Value SemCore::insertLane(unsigned lw, Value dst, Value v, Value imm) {
  auto sel = constValue(imm);
  if (!sel) {
    fail("insertLane needs a constant index");
    return dst;
  }
  unsigned n = widthOf(dst) / lw;
  SmallVector<Value> parts;
  for (unsigned i = 0; i < n; ++i)
    parts.push_back(i == *sel % n ? trunc(lw, v) : slice(dst, lw * i, lw));
  return concatParts(parts);
}
Value SemCore::blend(unsigned lw, Value a, Value b2, Value imm) {
  auto sel = constValue(imm);
  if (!sel) {
    fail("blend needs a constant selector");
    return a;
  }
  SmallVector<Value> parts;
  for (unsigned i = 0; i < widthOf(a) / lw; ++i)
    parts.push_back(slice((*sel >> i) & 1 ? b2 : a, lw * i, lw));
  return concatParts(parts);
}
Value SemCore::ctlz(Value a) {
  return math::CountLeadingZerosOp::create(b, loc, a);
}
Value SemCore::cttz(Value a) {
  return math::CountTrailingZerosOp::create(b, loc, a);
}
Value SemCore::ctpop(Value a) { return math::CtPopOp::create(b, loc, a); }
Value SemCore::ssat(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  Value lo = cst(APInt::getSignedMinValue(w).sext(aw).getSExtValue(), aw);
  Value hi = cst(APInt::getSignedMaxValue(w).sext(aw).getSExtValue(), aw);
  return trunc(w, smin(smax(a, lo), hi));
}
Value SemCore::usat(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  Value hi = cst(APInt::getMaxValue(w).zext(aw)); // also for w = 64
  return trunc(w, smin(smax(a, cst(0, aw)), hi));
}

//===--- Floating point ------------------------------------------------===//

FloatType common::floatTypeOf(MLIRContext *ctx, unsigned w) {
  if (w == 16)
    return Float16Type::get(ctx);
  return w == 32 ? FloatType(Float32Type::get(ctx))
                 : FloatType(Float64Type::get(ctx));
}
Value SemCore::farith(FArith k, Value a, Value b2) {
  unsigned w = widthOf(a);
  if ((w != 32 && w != 64) || widthOf(b2) != w) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Type ft = floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  Value r;
  switch (k) {
  case FArith::Add: r = arith::AddFOp::create(b, loc, x, y); break;
  case FArith::Sub: r = arith::SubFOp::create(b, loc, x, y); break;
  case FArith::Mul: r = arith::MulFOp::create(b, loc, x, y); break;
  case FArith::Div: r = arith::DivFOp::create(b, loc, x, y); break;
  case FArith::Min:
  case FArith::Max: {
    // Select on the original bits: x86 returns the second operand on
    // NaN and on +0/-0, without quieting.
    auto pred = k == FArith::Min ? arith::CmpFPredicate::OLT
                                 : arith::CmpFPredicate::OGT;
    Value c = arith::CmpFOp::create(b, loc, pred, x, y);
    return select(c, a, b2);
  }
  }
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemCore::fsqrt(Value a) {
  unsigned w = widthOf(a);
  if (w != 32 && w != 64) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Value x = arith::BitcastOp::create(b, loc, floatTypeOf(b.getContext(), w), a);
  Value r = math::SqrtOp::create(b, loc, x);
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemCore::fma(Value a, Value b2, Value c) {
  unsigned w = widthOf(a);
  if ((w != 32 && w != 64) || widthOf(b2) != w || widthOf(c) != w) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Type ft = floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  Value z = arith::BitcastOp::create(b, loc, ft, c);
  Value r = math::FmaOp::create(b, loc, x, y, z);
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemCore::fneg(Value a) {
  unsigned w = widthOf(a);
  return xor_(a, cst(APInt::getSignMask(w)));
}
Value SemCore::fround(Value a) {
  unsigned w = widthOf(a);
  if (w != 32 && w != 64) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Value x = arith::BitcastOp::create(b, loc, floatTypeOf(b.getContext(), w), a);
  Value r = math::RoundEvenOp::create(b, loc, x);
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemCore::sitofp(unsigned fw, Value a) {
  Type ft = floatTypeOf(b.getContext(), fw);
  Value f = arith::SIToFPOp::create(b, loc, ft, a);
  return arith::BitcastOp::create(b, loc, b.getIntegerType(fw), f);
}
Value SemCore::fpconv(unsigned fw, Value a) {
  unsigned w = widthOf(a);
  MLIRContext *ctx = b.getContext();
  Value x = arith::BitcastOp::create(b, loc, floatTypeOf(ctx, w), a);
  Value r;
  if (fw > w)
    r = arith::ExtFOp::create(b, loc, floatTypeOf(ctx, fw), x);
  else if (fw < w)
    r = arith::TruncFOp::create(b, loc, floatTypeOf(ctx, fw), x);
  else
    return a;
  return arith::BitcastOp::create(b, loc, b.getIntegerType(fw), r);
}

Value SemCore::crc32c(Value crc, Value data) {
  // One data bit at a time, lowest first.
  Value c = crc;
  Value poly = cst(int64_t(0x82F63B78), 32);
  Value zero = cst(0, 32), one = cst(1, 32);
  for (unsigned i = 0; i < widthOf(data); ++i) {
    c = xor_(c, zext(32, slice(data, i, 1)));
    Value lsb = slice(c, 0, 1);
    c = xor_(arith::ShRUIOp::create(b, loc, c, one),
             select(lsb, poly, zero));
  }
  return c;
}

Value SemCore::insertBits(Value v, Value into, unsigned off) {
  return mach::InsertOp::create(b, loc, into.getType(), v, into, off);
}

// Bit i of the mask is the k-th set bit, k = popcount(mask & (2^i - 1)):
// pdep puts source bit k there, pext puts bit i of the source at k.
Value SemCore::pdep(Value src, Value mask) {
  unsigned w = widthOf(src);
  Value r = cst(0, w);
  for (unsigned i = 0; i < w; ++i) {
    Value k = ctpop(and_(mask, cst(APInt::getLowBitsSet(w, i))));
    Value s = and_(arith::ShRUIOp::create(b, loc, src, k), cst(1, w));
    Value m = and_(arith::ShRUIOp::create(b, loc, mask, cst(i, w)),
                   cst(1, w));
    r = or_(r, arith::ShLIOp::create(b, loc, and_(s, m), cst(i, w)));
  }
  return r;
}
Value SemCore::pext(Value src, Value mask) {
  unsigned w = widthOf(src);
  Value r = cst(0, w);
  for (unsigned i = 0; i < w; ++i) {
    Value k = ctpop(and_(mask, cst(APInt::getLowBitsSet(w, i))));
    Value s = and_(arith::ShRUIOp::create(b, loc, and_(src, mask), cst(i, w)),
                   cst(1, w));
    r = or_(r, arith::ShLIOp::create(b, loc, s, k));
  }
  return r;
}
Value SemCore::bit(Value a, Value index) {
  unsigned w = widthOf(a);
  Value i = and_(zext(w, trunc(std::min(w, widthOf(index)), index)),
                 cst(w - 1, w));
  Value s = arith::ShRUIOp::create(b, loc, a, i);
  return trunc(1, s);
}
Value SemCore::bitmask(Value like, Value index) {
  unsigned w = widthOf(like);
  Value i = and_(zext(w, trunc(std::min(w, widthOf(index)), index)),
                 cst(w - 1, w));
  return arith::ShLIOp::create(b, loc, cst(1, w), i);
}


Value SemCore::flagOf(FlagKind f, FlagOp kind, Value a) {
  return mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind,
                                ValueRange{a});
}
Value SemCore::flagOf(FlagKind f, FlagOp kind, Value a, Value b2) {
  return mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind,
                                ValueRange{a, b2});
}

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

Value SemCore::load(unsigned w, Value a) {
  return mach::LoadOp::create(b, loc, b.getIntegerType(w), pendingMem(), a);
}
void SemCore::store(Value a, Value v) {
  Value &m = pendingMem();
  m = mach::StoreOp::create(b, loc, m.getType(), v, m, a);
}

//===--- Shared FP helpers (moved from the AArch64 builder) -------------===//

namespace {
bool isFloatWidthC(unsigned w) { return w == 16 || w == 32 || w == 64; }
} // namespace

Value SemCore::fabs(Value a) {
  unsigned w = widthOf(a);
  return and_(a, cst(~llvm::APInt::getSignMask(w)));
}


Value SemCore::frint(unsigned mode, Value a) {
  unsigned w = widthOf(a);
  if (!isFloatWidthC(w)) {
    fail("float operands must be 16, 32 or 64 bits");
    return a;
  }
  Type ft = common::floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value r;
  switch (mode) {
  case 0: r = math::RoundEvenOp::create(b, loc, x); break;
  case 1: r = math::FloorOp::create(b, loc, x); break;
  case 2: r = math::CeilOp::create(b, loc, x); break;
  case 3: r = math::TruncOp::create(b, loc, x); break;
  default: r = math::RoundOp::create(b, loc, x); break;
  }
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}


Value SemCore::fcvtInt(unsigned w, bool isSigned, unsigned mode, Value a,
                          unsigned fbits) {
  unsigned fw = widthOf(a);
  if (fw != 32 && fw != 64) {
    fail("float operands must be 32 or 64 bits");
    return cst(0, w);
  }
  auto ft = cast<FloatType>(common::floatTypeOf(b.getContext(), fw));
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  auto fconst = [&](double v) -> Value {
    return arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, v));
  };
  if (fbits) // exact unless it overflows to infinity (then it saturates)
    x = arith::MulFOp::create(b, loc, x, fconst(std::ldexp(1.0, fbits)));
  Value r = arith::BitcastOp::create(
      b, loc, a.getType(),
      x);
  r = frint(mode, r);
  x = arith::BitcastOp::create(b, loc, ft, r);
  // Bounds: powers of two, exact in both float widths.
  double hi = std::ldexp(1.0, isSigned ? int(w) - 1 : int(w));
  Value tooBig =
      arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGE, x, fconst(hi));
  Value tooSmall =
      isSigned ? Value(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT,
                                             x, fconst(-hi)))
               : Value(arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT,
                                             x, fconst(0.0)));
  Value nan = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, x, x);
  Value bad = or_(or_(tooBig, tooSmall), nan);
  Value safe = arith::SelectOp::create(b, loc, bad, fconst(0.0), x);
  Type it = b.getIntegerType(w);
  Value conv = isSigned ? Value(arith::FPToSIOp::create(b, loc, it, safe))
                        : Value(arith::FPToUIOp::create(b, loc, it, safe));
  llvm::APInt maxV = isSigned ? llvm::APInt::getSignedMaxValue(w)
                              : llvm::APInt::getMaxValue(w);
  llvm::APInt minV = isSigned ? llvm::APInt::getSignedMinValue(w)
                              : llvm::APInt::getZero(w);
  conv = select(tooBig, cst(maxV), conv);
  conv = select(tooSmall, cst(minV), conv);
  return select(nan, cst(0, w), conv);
}


Value SemCore::itofp(unsigned fw, bool isSigned, Value a, unsigned fbits) {
  Type ft = common::floatTypeOf(b.getContext(), fw);
  Value f = isSigned ? Value(arith::SIToFPOp::create(b, loc, ft, a))
                     : Value(arith::UIToFPOp::create(b, loc, ft, a));
  if (fbits) // scaling by a power of two commutes with the rounding
    f = arith::DivFOp::create(
        b, loc, f,
        arith::ConstantOp::create(b, loc, ft,
                                  b.getFloatAttr(ft, std::ldexp(1.0, fbits))));
  return arith::BitcastOp::create(b, loc, b.getIntegerType(fw), f);
}


Value SemCore::fcmp(llvm::StringRef pred, Value a, Value b2) {
  unsigned w = widthOf(a);
  if (!isFloatWidthC(w) || widthOf(b2) != w) {
    fail("float operands must be 16, 32 or 64 bits");
    return cst(0, 1);
  }
  auto p = arith::symbolizeCmpFPredicate(pred);
  if (!p) {
    fail(llvm::Twine("unknown FP predicate ") + pred);
    return cst(0, 1);
  }
  Type ft = common::floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  return arith::CmpFOp::create(b, loc, *p, x, y);
}
