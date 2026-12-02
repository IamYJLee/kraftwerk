//===- X87.cpp - x87 floating-point semantics (i386) ----------------------===//
//
// The x87 stack lives in state slots i386 does not use (x86-64 layout):
//   - logical st(0)..st(7) in xmm8..xmm15 (80-bit values, zero-extended),
//   - the control word in r8 (rounding control for integer stores and
//     frndint),
//   - the condition codes C0, C1, C2, C3 in r9..r12 (0 or 1).
// The stack is logical: a push moves st(i) to st(i+1) and the old st(7)
// becomes the new st(0)'s slot... which is exactly the hardware's register
// rotation (TOP - 1), so the data matches the physical registers without
// modelling TOP. Not modelled: TOP itself (fnstsw reports 0), the tag word
// (stack overflow/underflow), exception flags, precision control, and the
// control word's rounding for arithmetic and fst (round to nearest, the
// default).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/SemBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;

namespace {
constexpr unsigned kSt0 = 8;        // xmm8
constexpr unsigned kCw = 8;         // r8
constexpr unsigned kC0 = 9;         // r9..r12: C0, C1, C2, C3
} // namespace

bool SemBuilder::isX87(ZydisMnemonic m) {
  switch (m) {
  case ZYDIS_MNEMONIC_FLD: case ZYDIS_MNEMONIC_FST: case ZYDIS_MNEMONIC_FSTP:
  case ZYDIS_MNEMONIC_FILD: case ZYDIS_MNEMONIC_FIST:
  case ZYDIS_MNEMONIC_FISTP: case ZYDIS_MNEMONIC_FISTTP:
  case ZYDIS_MNEMONIC_FADD: case ZYDIS_MNEMONIC_FADDP:
  case ZYDIS_MNEMONIC_FSUB: case ZYDIS_MNEMONIC_FSUBP:
  case ZYDIS_MNEMONIC_FSUBR: case ZYDIS_MNEMONIC_FSUBRP:
  case ZYDIS_MNEMONIC_FMUL: case ZYDIS_MNEMONIC_FMULP:
  case ZYDIS_MNEMONIC_FDIV: case ZYDIS_MNEMONIC_FDIVP:
  case ZYDIS_MNEMONIC_FDIVR: case ZYDIS_MNEMONIC_FDIVRP:
  case ZYDIS_MNEMONIC_FIADD: case ZYDIS_MNEMONIC_FISUB:
  case ZYDIS_MNEMONIC_FISUBR: case ZYDIS_MNEMONIC_FIMUL:
  case ZYDIS_MNEMONIC_FIDIV: case ZYDIS_MNEMONIC_FIDIVR:
  case ZYDIS_MNEMONIC_FCHS: case ZYDIS_MNEMONIC_FABS:
  case ZYDIS_MNEMONIC_FSQRT: case ZYDIS_MNEMONIC_FRNDINT:
  case ZYDIS_MNEMONIC_FLD1: case ZYDIS_MNEMONIC_FLDZ:
  case ZYDIS_MNEMONIC_FLDPI: case ZYDIS_MNEMONIC_FLDL2E:
  case ZYDIS_MNEMONIC_FLDL2T: case ZYDIS_MNEMONIC_FLDLG2:
  case ZYDIS_MNEMONIC_FLDLN2: case ZYDIS_MNEMONIC_FXCH:
  case ZYDIS_MNEMONIC_FCOM: case ZYDIS_MNEMONIC_FCOMP:
  case ZYDIS_MNEMONIC_FCOMPP: case ZYDIS_MNEMONIC_FUCOM:
  case ZYDIS_MNEMONIC_FUCOMP: case ZYDIS_MNEMONIC_FUCOMPP:
  case ZYDIS_MNEMONIC_FICOM: case ZYDIS_MNEMONIC_FICOMP:
  case ZYDIS_MNEMONIC_FTST: case ZYDIS_MNEMONIC_FCOMI:
  case ZYDIS_MNEMONIC_FCOMIP: case ZYDIS_MNEMONIC_FUCOMI:
  case ZYDIS_MNEMONIC_FUCOMIP: case ZYDIS_MNEMONIC_FNSTSW:
  case ZYDIS_MNEMONIC_FNSTCW: case ZYDIS_MNEMONIC_FLDCW:
  case ZYDIS_MNEMONIC_FNINIT: case ZYDIS_MNEMONIC_FWAIT:
  case ZYDIS_MNEMONIC_FNOP: case ZYDIS_MNEMONIC_FFREE:
  case ZYDIS_MNEMONIC_FFREEP: case ZYDIS_MNEMONIC_FINCSTP:
  case ZYDIS_MNEMONIC_FDECSTP: case ZYDIS_MNEMONIC_FCMOVB:
  case ZYDIS_MNEMONIC_FCMOVBE: case ZYDIS_MNEMONIC_FCMOVE:
  case ZYDIS_MNEMONIC_FCMOVNB: case ZYDIS_MNEMONIC_FCMOVNBE:
  case ZYDIS_MNEMONIC_FCMOVNE: case ZYDIS_MNEMONIC_FCMOVNU:
  case ZYDIS_MNEMONIC_FCMOVU:
    return true;
  default:
    return false;
  }
}

bool SemBuilder::x87() {
  MLIRContext *ctx = b.getContext();
  Type f80 = Float80Type::get(ctx);
  ZydisMnemonic m = insn->mnemonic;
  // Logical st(i) as 80 bits, and as f80.
  auto st = [&](unsigned i) { return slice(next.xmm[kSt0 + i], 0, 80); };
  auto setSt = [&](unsigned i, Value v80) {
    next.xmm[kSt0 + i] = zext(128, v80);
  };
  auto asF = [&](Value v80) -> Value {
    return arith::BitcastOp::create(b, loc, f80, v80);
  };
  auto asBits = [&](Value f) -> Value {
    return arith::BitcastOp::create(b, loc, b.getIntegerType(80), f);
  };
  auto push = [&](Value v80) {
    Value last = next.xmm[kSt0 + 7];
    for (unsigned i = 7; i > 0; --i)
      next.xmm[kSt0 + i] = next.xmm[kSt0 + i - 1];
    (void)last; // the physical register st(7) maps to is overwritten
    setSt(0, v80);
  };
  auto pop = [&] {
    Value first = next.xmm[kSt0];
    for (unsigned i = 0; i < 7; ++i)
      next.xmm[kSt0 + i] = next.xmm[kSt0 + i + 1];
    next.xmm[kSt0 + 7] = first; // the register keeps its contents
  };
  auto stIndex = [&](const ZydisDecodedOperand &o) -> int {
    if (o.type == ZYDIS_OPERAND_TYPE_REGISTER && o.reg.value >= ZYDIS_REGISTER_ST0 &&
        o.reg.value <= ZYDIS_REGISTER_ST7)
      return int(o.reg.value - ZYDIS_REGISTER_ST0);
    return -1;
  };
  // Visible operands (Zydis lists the implicit st0 where the encoding names
  // it; status/control registers are hidden).
  SmallVector<const ZydisDecodedOperand *, 3> vis;
  for (unsigned i = 0; i < insn->operand_count_visible; ++i)
    vis.push_back(&ops[i]);
  auto memAddr = [&](const ZydisDecodedOperand &o) {
    unsigned idx = unsigned(&o - ops);
    return addr(idx);
  };
  // A floating-point memory operand (32, 64 or 80 bits) as 80 bits.
  auto loadFP = [&](const ZydisDecodedOperand &o) -> Value {
    unsigned w = o.size;
    Value a = memAddr(o);
    if (w == 80)
      return load(80, a);
    Value raw = load(w, a);
    Value f = arith::BitcastOp::create(b, loc, common::floatTypeOf(ctx, w), raw);
    return asBits(arith::ExtFOp::create(b, loc, f80, f));
  };
  auto loadInt = [&](const ZydisDecodedOperand &o) -> Value {
    Value raw = load(o.size, memAddr(o));
    return asBits(arith::SIToFPOp::create(b, loc, f80, raw));
  };
  auto storeFP = [&](const ZydisDecodedOperand &o, Value v80) {
    unsigned w = o.size;
    Value a = memAddr(o);
    if (w == 80) {
      store(a, v80);
      return;
    }
    Value f = arith::TruncFOp::create(b, loc, common::floatTypeOf(ctx, w),
                                      asF(v80));
    store(a, arith::BitcastOp::create(b, loc, b.getIntegerType(w), f));
  };
  // Rounding to an integer value under the control word (or truncation).
  auto roundCw = [&](Value f, bool trunc) -> Value {
    if (trunc)
      return math::TruncOp::create(b, loc, f);
    Value rc = slice(lshr(next.gpr[kCw], cst(10, 64)), 0, 2);
    Value rn = math::RoundEvenOp::create(b, loc, f);
    Value dn = math::FloorOp::create(b, loc, f);
    Value up = math::CeilOp::create(b, loc, f);
    Value tz = math::TruncOp::create(b, loc, f);
    auto is = [&](int k) { return eq(rc, cst(k, 2)); };
    return select(is(0), rn, select(is(1), dn, select(is(2), up, tz)));
  };
  // An integer store: out of range and NaN give the integer indefinite.
  auto storeInt = [&](const ZydisDecodedOperand &o, Value v80, bool trunc) {
    unsigned w = o.size;
    Value r = roundCw(asF(v80), trunc);
    llvm::APFloat lo(llvm::APFloat::x87DoubleExtended()),
        hi(llvm::APFloat::x87DoubleExtended());
    bool lost;
    lo = llvm::APFloat(-std::ldexp(1.0, int(w) - 1));
    lo.convert(llvm::APFloat::x87DoubleExtended(),
               llvm::APFloat::rmNearestTiesToEven, &lost);
    hi = llvm::APFloat(std::ldexp(1.0, int(w) - 1));
    hi.convert(llvm::APFloat::x87DoubleExtended(),
               llvm::APFloat::rmNearestTiesToEven, &lost);
    Value loC = arith::ConstantOp::create(b, loc, f80, b.getFloatAttr(f80, lo));
    Value hiC = arith::ConstantOp::create(b, loc, f80, b.getFloatAttr(f80, hi));
    Value inRange = and_(
        arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGE, r, loC),
        arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, r, hiC));
    Value iw = arith::FPToSIOp::create(b, loc, b.getIntegerType(w), r);
    Value indefinite = cst(llvm::APInt::getSignedMinValue(w));
    store(memAddr(o), select(inRange, iw, indefinite));
  };
  auto setCC = [&](Value c0, Value c2, Value c3) {
    auto as64 = [&](Value v) { return zext(64, v); };
    next.gpr[kC0] = as64(c0);
    next.gpr[kC0 + 1] = cst(0, 64);
    next.gpr[kC0 + 2] = as64(c2);
    next.gpr[kC0 + 3] = as64(c3);
  };
  // Compares st0 with `src` (80 bits): C3 = equal, C2 = unordered,
  // C0 = less (all set when unordered).
  auto compare = [&](Value src) -> std::array<Value, 3> {
    Value x = asF(st(0)), y = asF(src);
    Value uno = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, x, y);
    Value lt = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::ULT, x, y);
    Value eqv = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UEQ, x, y);
    return {lt, uno, eqv};
  };
  auto constant80 = [&](const llvm::APFloat &v) -> Value {
    return asBits(arith::ConstantOp::create(b, loc, f80, b.getFloatAttr(f80, v)));
  };
  auto constBits = [&](uint64_t mant, uint16_t se) -> Value {
    llvm::APInt bits(80, 0);
    bits.insertBits(llvm::APInt(64, mant), 0);
    bits.insertBits(llvm::APInt(16, se), 64);
    return cst(bits);
  };

  switch (m) {
  case ZYDIS_MNEMONIC_FWAIT: case ZYDIS_MNEMONIC_FNOP: case ZYDIS_MNEMONIC_FFREE:
    return true;
  case ZYDIS_MNEMONIC_FFREEP: case ZYDIS_MNEMONIC_FINCSTP:
    pop();
    return true;
  case ZYDIS_MNEMONIC_FDECSTP: {
    Value last = st(7);
    push(last);
    return true;
  }
  case ZYDIS_MNEMONIC_FNINIT:
    next.gpr[kCw] = cst(0x37f, 64);
    setCC(cst(0, 1), cst(0, 1), cst(0, 1));
    return true;
  case ZYDIS_MNEMONIC_FNSTCW:
    store(memAddr(*vis[0]), slice(next.gpr[kCw], 0, 16));
    return true;
  case ZYDIS_MNEMONIC_FLDCW:
    next.gpr[kCw] = zext(64, load(16, memAddr(*vis[0])));
    return true;
  case ZYDIS_MNEMONIC_FNSTSW: {
    // C0 bit 8, C1 bit 9, C2 bit 10, C3 bit 14 (TOP reads as 0).
    Value sw = cst(0, 16);
    auto put = [&](unsigned k, unsigned bit) {
      sw = or_(sw, shl(slice(next.gpr[kC0 + k], 0, 16), cst(bit, 16)));
    };
    put(0, 8);
    put(1, 9);
    put(2, 10);
    put(3, 14);
    const ZydisDecodedOperand &o = *vis[0];
    if (o.type == ZYDIS_OPERAND_TYPE_MEMORY)
      store(memAddr(o), sw);
    else
      setGpr(Reg::RAX, insertBits(sw, next.gpr[unsigned(Reg::RAX)], 0));
    return true;
  }
  case ZYDIS_MNEMONIC_FLD: {
    const ZydisDecodedOperand &o = *vis[0];
    Value v = stIndex(o) >= 0 ? st(unsigned(stIndex(o))) : loadFP(o);
    push(v);
    return true;
  }
  case ZYDIS_MNEMONIC_FILD:
    push(loadInt(*vis[0]));
    return true;
  case ZYDIS_MNEMONIC_FLD1:
    push(constBits(0x8000000000000000ull, 0x3fff));
    return true;
  case ZYDIS_MNEMONIC_FLDZ:
    push(constBits(0, 0));
    return true;
  case ZYDIS_MNEMONIC_FLDPI:
    push(constBits(0xc90fdaa22168c235ull, 0x4000));
    return true;
  case ZYDIS_MNEMONIC_FLDL2E:
    push(constBits(0xb8aa3b295c17f0bcull, 0x3fff));
    return true;
  case ZYDIS_MNEMONIC_FLDL2T:
    push(constBits(0xd49a784bcd1b8afeull, 0x4000));
    return true;
  case ZYDIS_MNEMONIC_FLDLG2:
    push(constBits(0x9a209a84fbcff799ull, 0x3ffd));
    return true;
  case ZYDIS_MNEMONIC_FLDLN2:
    push(constBits(0xb17217f7d1cf79acull, 0x3ffe));
    return true;
  case ZYDIS_MNEMONIC_FST:
  case ZYDIS_MNEMONIC_FSTP: {
    const ZydisDecodedOperand &o = *vis[0];
    if (stIndex(o) >= 0)
      setSt(unsigned(stIndex(o)), st(0));
    else
      storeFP(o, st(0));
    if (m == ZYDIS_MNEMONIC_FSTP)
      pop();
    return true;
  }
  case ZYDIS_MNEMONIC_FIST:
  case ZYDIS_MNEMONIC_FISTP:
  case ZYDIS_MNEMONIC_FISTTP:
    storeInt(*vis[0], st(0), m == ZYDIS_MNEMONIC_FISTTP);
    if (m != ZYDIS_MNEMONIC_FIST)
      pop();
    return true;
  case ZYDIS_MNEMONIC_FXCH: {
    unsigned i = vis.size() > 1 ? unsigned(std::max(stIndex(*vis[0]), stIndex(*vis[1])))
                 : vis.size() == 1 ? unsigned(stIndex(*vis[0]))
                                   : 1;
    Value a = st(0), c = st(i);
    setSt(0, c);
    setSt(i, a);
    return true;
  }
  case ZYDIS_MNEMONIC_FCHS:
    setSt(0, xor_(st(0), cst(llvm::APInt::getOneBitSet(80, 79))));
    return true;
  case ZYDIS_MNEMONIC_FABS:
    setSt(0, and_(st(0), cst(llvm::APInt::getLowBitsSet(80, 79))));
    return true;
  case ZYDIS_MNEMONIC_FSQRT:
    setSt(0, asBits(math::SqrtOp::create(b, loc, asF(st(0)))));
    return true;
  case ZYDIS_MNEMONIC_FRNDINT:
    setSt(0, asBits(roundCw(asF(st(0)), false)));
    return true;
  case ZYDIS_MNEMONIC_FCMOVB: case ZYDIS_MNEMONIC_FCMOVNB:
  case ZYDIS_MNEMONIC_FCMOVE: case ZYDIS_MNEMONIC_FCMOVNE:
  case ZYDIS_MNEMONIC_FCMOVBE: case ZYDIS_MNEMONIC_FCMOVNBE:
  case ZYDIS_MNEMONIC_FCMOVU: case ZYDIS_MNEMONIC_FCMOVNU: {
    CondCode cc = m == ZYDIS_MNEMONIC_FCMOVB    ? CondCode::B
                  : m == ZYDIS_MNEMONIC_FCMOVNB  ? CondCode::NB
                  : m == ZYDIS_MNEMONIC_FCMOVE   ? CondCode::Z
                  : m == ZYDIS_MNEMONIC_FCMOVNE  ? CondCode::NZ
                  : m == ZYDIS_MNEMONIC_FCMOVBE  ? CondCode::BE
                  : m == ZYDIS_MNEMONIC_FCMOVNBE ? CondCode::NBE
                  : m == ZYDIS_MNEMONIC_FCMOVU   ? CondCode::P
                                                 : CondCode::NP;
    unsigned i = unsigned(stIndex(*vis[vis.size() - 1]));
    setSt(0, select(cond(cc), st(i), st(0)));
    return true;
  }
  case ZYDIS_MNEMONIC_FCOM: case ZYDIS_MNEMONIC_FCOMP:
  case ZYDIS_MNEMONIC_FCOMPP: case ZYDIS_MNEMONIC_FUCOM:
  case ZYDIS_MNEMONIC_FUCOMP: case ZYDIS_MNEMONIC_FUCOMPP:
  case ZYDIS_MNEMONIC_FICOM: case ZYDIS_MNEMONIC_FICOMP:
  case ZYDIS_MNEMONIC_FTST: {
    Value src;
    if (m == ZYDIS_MNEMONIC_FTST) {
      src = constBits(0, 0);
    } else if (m == ZYDIS_MNEMONIC_FICOM || m == ZYDIS_MNEMONIC_FICOMP) {
      src = loadInt(*vis[0]);
    } else {
      // The operand that is not st0 (st1 when none is named).
      const ZydisDecodedOperand *o = nullptr;
      for (auto *v : vis)
        if (stIndex(*v) != 0)
          o = v;
      src = !o ? st(1) : stIndex(*o) >= 0 ? st(unsigned(stIndex(*o))) : loadFP(*o);
    }
    auto [lt, uno, eqv] = compare(src);
    setCC(lt, uno, eqv);
    if (m == ZYDIS_MNEMONIC_FCOMP || m == ZYDIS_MNEMONIC_FUCOMP ||
        m == ZYDIS_MNEMONIC_FICOMP)
      pop();
    if (m == ZYDIS_MNEMONIC_FCOMPP || m == ZYDIS_MNEMONIC_FUCOMPP) {
      pop();
      pop();
    }
    return true;
  }
  case ZYDIS_MNEMONIC_FCOMI: case ZYDIS_MNEMONIC_FCOMIP:
  case ZYDIS_MNEMONIC_FUCOMI: case ZYDIS_MNEMONIC_FUCOMIP: {
    unsigned i = unsigned(stIndex(*vis[vis.size() - 1]));
    auto [lt, uno, eqv] = compare(st(i));
    setFlag(FlagKind::zf, eqv);
    setFlag(FlagKind::pf, uno);
    setFlag(FlagKind::cf, lt);
    setFlag(FlagKind::of, cst(0, 1));
    setFlag(FlagKind::sf, cst(0, 1));
    setFlag(FlagKind::af, cst(0, 1));
    next.gpr[kC0 + 1] = cst(0, 64);
    if (m == ZYDIS_MNEMONIC_FCOMIP || m == ZYDIS_MNEMONIC_FUCOMIP)
      pop();
    return true;
  }
  default:
    break;
  }

  // Arithmetic: dst = dst op src (reversed forms: src op dst).
  enum Op { Add, Sub, Mul, Div } op;
  bool rev = false, popAfter = false, intSrc = false;
  switch (m) {
  case ZYDIS_MNEMONIC_FADD: op = Add; break;
  case ZYDIS_MNEMONIC_FADDP: op = Add; popAfter = true; break;
  case ZYDIS_MNEMONIC_FSUB: op = Sub; break;
  case ZYDIS_MNEMONIC_FSUBP: op = Sub; popAfter = true; break;
  case ZYDIS_MNEMONIC_FSUBR: op = Sub; rev = true; break;
  case ZYDIS_MNEMONIC_FSUBRP: op = Sub; rev = true; popAfter = true; break;
  case ZYDIS_MNEMONIC_FMUL: op = Mul; break;
  case ZYDIS_MNEMONIC_FMULP: op = Mul; popAfter = true; break;
  case ZYDIS_MNEMONIC_FDIV: op = Div; break;
  case ZYDIS_MNEMONIC_FDIVP: op = Div; popAfter = true; break;
  case ZYDIS_MNEMONIC_FDIVR: op = Div; rev = true; break;
  case ZYDIS_MNEMONIC_FDIVRP: op = Div; rev = true; popAfter = true; break;
  case ZYDIS_MNEMONIC_FIADD: op = Add; intSrc = true; break;
  case ZYDIS_MNEMONIC_FISUB: op = Sub; intSrc = true; break;
  case ZYDIS_MNEMONIC_FISUBR: op = Sub; rev = true; intSrc = true; break;
  case ZYDIS_MNEMONIC_FIMUL: op = Mul; intSrc = true; break;
  case ZYDIS_MNEMONIC_FIDIV: op = Div; intSrc = true; break;
  case ZYDIS_MNEMONIC_FIDIVR: op = Div; rev = true; intSrc = true; break;
  default:
    return false;
  }
  unsigned dst = 0;
  Value src;
  const ZydisDecodedOperand *memOp = nullptr;
  for (auto *v : vis)
    if (v->type == ZYDIS_OPERAND_TYPE_MEMORY)
      memOp = v;
  if (memOp) {
    src = intSrc ? loadInt(*memOp) : loadFP(*memOp);
  } else if (vis.size() >= 2) {
    dst = unsigned(stIndex(*vis[0]));
    src = st(unsigned(stIndex(*vis[1])));
  } else {
    // faddp etc. without operands: st(1) = st(1) op st(0), pop.
    dst = 1;
    src = st(0);
  }
  Value x = asF(st(dst)), y = asF(src);
  if (rev)
    std::swap(x, y);
  Value r;
  switch (op) {
  case Add: r = arith::AddFOp::create(b, loc, x, y); break;
  case Sub: r = arith::SubFOp::create(b, loc, x, y); break;
  case Mul: r = arith::MulFOp::create(b, loc, x, y); break;
  case Div: r = arith::DivFOp::create(b, loc, x, y); break;
  }
  setSt(dst, asBits(r));
  if (popAfter)
    pop();
  (void)constant80;
  return true;
}
