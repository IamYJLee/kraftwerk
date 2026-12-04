#include "kraftwerk/Target/X86/SemBuilder.h"
#include "kraftwerk/Dialect/Mach/FlagSemantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Format.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;
using common::constValue;
using common::floatTypeOf;
using mach::FlagKind;
using mach::FlagOp;

namespace {

struct RegRef {
  enum Kind { GPR, XMM, YMM, Unsupported } kind = Unsupported;
  unsigned idx = 0, off = 0, width = 0;
};

RegRef mapReg(ZydisRegister r) {
  RegRef ref;
  switch (ZydisRegisterGetClass(r)) {
  case ZYDIS_REGCLASS_GPR8:
  case ZYDIS_REGCLASS_GPR16:
  case ZYDIS_REGCLASS_GPR32:
  case ZYDIS_REGCLASS_GPR64: {
    ZydisRegister full =
        ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, r);
    ref.kind = RegRef::GPR;
    ref.idx = ZydisRegisterGetId(full);
    ref.width = ZydisRegisterGetWidth(ZYDIS_MACHINE_MODE_LONG_64, r);
    ref.off = (r == ZYDIS_REGISTER_AH || r == ZYDIS_REGISTER_CH ||
               r == ZYDIS_REGISTER_DH || r == ZYDIS_REGISTER_BH)
                  ? 8
                  : 0;
    return ref;
  }
  case ZYDIS_REGCLASS_XMM:
    ref.kind = RegRef::XMM;
    ref.idx = ZydisRegisterGetId(r);
    ref.width = 128;
    return ref;
  case ZYDIS_REGCLASS_YMM:
    ref.kind = RegRef::YMM;
    ref.idx = ZydisRegisterGetId(r);
    ref.width = 256;
    return ref;
  default:
    return ref;
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Instruction lifecycle
//===----------------------------------------------------------------------===//

void SemBuilder::begin(uint64_t pc, const ZydisDecodedInstruction &i,
                       const ZydisDecodedOperand *o, Location l) {
  curPc = pc;
  insn = &i;
  ops = o;
  loc = l;
  next = state;
  opCache.clear();
  term = Terminator();
  err.clear();
  pendingCall = Value();
  remap = false;
  curHalf = -1;
  legacyWide = false;
}

bool SemBuilder::hasVvvvOperand() const {
  for (unsigned i = 0; i < insn->operand_count_visible; ++i)
    if (ops[i].encoding == ZYDIS_OPERAND_ENCODING_NDSNDD)
      return true;
  return false;
}

bool SemBuilder::hasWideOperand() const {
  for (unsigned i = 0; i < insn->operand_count_visible; ++i)
    if ((ops[i].type == ZYDIS_OPERAND_TYPE_REGISTER &&
         mapReg(ops[i].reg.value).kind == RegRef::YMM) ||
        (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[i].size == 256))
      return true;
  return false;
}

LogicalResult SemBuilder::finish() {
  if (!err.empty())
    return failure();
  state = next;
  if (pendingCall) {
    auto types = MachineState::types(b.getContext());
    auto call = mach::CallOp::create(b, loc, types, pendingCall,
                                     state.flatten());
    if (callPops)
      call->setAttr("kraftwerk.pops", b.getI64IntegerAttr(callPops));
    state = MachineState::fromRange(call.getResults());
  }
  callPops = 0;
  return success();
}

std::optional<uint64_t> SemBuilder::callSlot() const {
  if (!pendingCall)
    return std::nullopt;
  Value t = pendingCall;
  if (auto e = t.getDefiningOp<arith::ExtUIOp>())
    t = e.getIn();
  auto ld = t.getDefiningOp<mach::LoadOp>();
  APInt c;
  if (ld && matchPattern(ld.getAddr(), m_ConstantInt(&c)))
    return c.getZExtValue();
  return std::nullopt;
}

std::optional<uint64_t> SemBuilder::callTarget() const {
  if (!pendingCall)
    return std::nullopt;
  APInt c;
  if (matchPattern(pendingCall, m_ConstantInt(&c)))
    return c.getZExtValue();
  return std::nullopt;
}

unsigned SemBuilder::opWidth(unsigned i) const {
  if (i >= numOps())
    return insn->operand_width;
  const ZydisDecodedOperand &o = ops[i == 0 ? 0 : readIdx(i)];
  if (o.type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
    return o.imm.is_relative ? 64 : insn->operand_width;
  if (curHalf >= 0 && o.size == 256)
    return 128;
  return o.size;
}

bool SemBuilder::matches(StringRef pattern) const {
  // One letter per operand: r GPR, x XMM, y YMM, m memory, i immediate,
  // ? anything. Separated by commas. A legacy semantic run per half sees
  // YMM operands as XMM.
  SmallVector<StringRef> parts;
  pattern.split(parts, ',');
  if (parts.size() != numOps())
    return false;
  for (unsigned i = 0; i < parts.size(); ++i) {
    const ZydisDecodedOperand &o = ops[i == 0 ? 0 : readIdx(i)];
    char want = parts[i].trim().front();
    bool ok = false;
    switch (want) {
    case '?': ok = true; break;
    case 'm': ok = o.type == ZYDIS_OPERAND_TYPE_MEMORY; break;
    case 'w':
      ok = (o.type == ZYDIS_OPERAND_TYPE_MEMORY && o.size == 256) ||
           (o.type == ZYDIS_OPERAND_TYPE_REGISTER &&
            mapReg(o.reg.value).kind == RegRef::YMM);
      break;
    case 'i': ok = o.type == ZYDIS_OPERAND_TYPE_IMMEDIATE; break;
    case 'r':
    case 'x':
    case 'y': {
      if (o.type != ZYDIS_OPERAND_TYPE_REGISTER)
        break;
      RegRef::Kind k = mapReg(o.reg.value).kind;
      ok = want == 'r'   ? k == RegRef::GPR
           : want == 'y' ? k == RegRef::YMM
                         : k == RegRef::XMM || (legacyWide && k == RegRef::YMM);
      break;
    }
    }
    if (!ok)
      return false;
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

Value SemBuilder::addr(unsigned i) { return addrOf(readIdx(i)); }

Value SemBuilder::addrOf(unsigned i) {
  const ZydisDecodedOperand &o = ops[i];
  if (o.type != ZYDIS_OPERAND_TYPE_MEMORY) {
    fail("operand is not a memory reference");
    return cst(0, 64);
  }
  Value a;
  auto addTerm = [&](Value t) { a = a ? add(a, t) : t; };
  if (o.mem.base == ZYDIS_REGISTER_RIP || o.mem.base == ZYDIS_REGISTER_EIP) {
    addTerm(cst(int64_t(nextPcValue()), 64));
  } else if (o.mem.base != ZYDIS_REGISTER_NONE) {
    RegRef r = mapReg(o.mem.base);
    if (r.kind != RegRef::GPR) {
      fail("unsupported base register");
      return cst(0, 64);
    }
    addTerm(zext(64, slice(state.gpr[r.idx], 0, r.width)));
  }
  if (o.mem.index != ZYDIS_REGISTER_NONE) {
    RegRef r = mapReg(o.mem.index);
    if (r.kind != RegRef::GPR) {
      fail("unsupported index register (VSIB?)");
      return cst(0, 64);
    }
    Value idx = zext(64, slice(state.gpr[r.idx], 0, r.width));
    if (o.mem.scale > 1)
      idx = mul(idx, cst(o.mem.scale, 64));
    addTerm(idx);
  }
  if (o.mem.disp.has_displacement && o.mem.disp.value != 0)
    addTerm(cst(o.mem.disp.value, 64));
  if (!a)
    a = cst(0, 64);
  if (insn->address_width == 32)
    a = zext(64, trunc(32, a));
  // fs/gs add their base after the (possibly truncated) offset; the other
  // segment bases are 0 in 64-bit mode.
  if (o.mem.segment == ZYDIS_REGISTER_FS)
    a = add(state.seg[0], a);
  else if (o.mem.segment == ZYDIS_REGISTER_GS)
    a = add(state.seg[1], a);
  return a;
}

Value SemBuilder::op(unsigned i) {
  if (auto it = opCache.find(i); it != opCache.end())
    return it->second;
  Value v;
  if (i >= numOps()) {
    fail("operand index out of range");
    return cst(0, insn->operand_width ? insn->operand_width : 64);
  }
  unsigned j = readIdx(i);
  const ZydisDecodedOperand &o = ops[j];
  switch (o.type) {
  case ZYDIS_OPERAND_TYPE_REGISTER: {
    RegRef r = mapReg(o.reg.value);
    if (r.kind == RegRef::GPR) {
      v = slice(state.gpr[r.idx], r.off, r.width);
    } else if (r.kind == RegRef::XMM) {
      // Always the whole register: Zydis' operand sizes do not say which
      // part an instruction reads (movhlps reports 64 for the high half).
      v = state.xmm[r.idx];
    } else if (r.kind == RegRef::YMM) {
      v = curHalf == 0   ? state.xmm[r.idx]
          : curHalf == 1 ? state.ymmh[r.idx]
                         : concatParts({state.xmm[r.idx], state.ymmh[r.idx]});
    } else if (ZydisRegisterGetClass(o.reg.value) == ZYDIS_REGCLASS_CONTROL ||
               ZydisRegisterGetClass(o.reg.value) == ZYDIS_REGCLASS_DEBUG) {
      unsigned w = o.size ? o.size : 64;
      v = mach::OpaqueOp::create(
              b, loc, b.getIntegerType(w),
              (Twine("x86.read_") + ZydisRegisterGetString(o.reg.value)).str(),
              mlir::ValueRange{})
              .getResult();
    } else {
      fail(Twine("unsupported register ") +
           ZydisRegisterGetString(o.reg.value));
      v = cst(0, o.size ? o.size : 64);
    }
    break;
  }
  case ZYDIS_OPERAND_TYPE_MEMORY:
    if (splitsMem(o))
      v = load(128, add(addrOf(j), cst(16 * curHalf, 64)));
    else
      v = load(o.size, addrOf(j));
    break;
  case ZYDIS_OPERAND_TYPE_IMMEDIATE:
    if (o.imm.is_relative)
      v = cst(int64_t(nextPcValue() + o.imm.value.u), 64);
    else
      v = cst(int64_t(o.imm.value.u), opWidth(i));
    break;
  default:
    fail("unsupported operand kind");
    v = cst(0, 64);
  }
  opCache[i] = v;
  return v;
}

Value SemBuilder::commitReg(Reg r, unsigned off, unsigned w, Value base,
                            Value v) {
  (void)r;
  if (w == 64)
    return v;
  if (w == 32 && off == 0)
    return zext(64, v); // x86-64: 32-bit writes clear the upper half
  return mach::InsertOp::create(b, loc, base.getType(), v, base, off);
}

void SemBuilder::writeVector(unsigned idx, bool ymmDst, Value v,
                             Value mergeBase) {
  unsigned w = widthOf(v);
  if (w > 256 || (w > 128 && (!ymmDst || curHalf >= 0)))
    return fail("vector write wider than the destination");
  auto merged = [&](Value base) -> Value {
    if (w == 128)
      return v;
    return mach::InsertOp::create(b, loc, base.getType(), v, base, 0);
  };
  if (curHalf >= 0) {
    Value &slot = curHalf ? next.ymmh[idx] : next.xmm[idx];
    slot = merged(mergeBase ? mergeBase : slot);
    return;
  }
  if (!isVex()) {
    // Legacy SSE: narrower writes merge, the upper ymm half is kept.
    next.xmm[idx] = merged(next.xmm[idx]);
    return;
  }
  // VEX: bits above the written width up to 255 are zeroed.
  if (w == 256) {
    next.xmm[idx] = slice(v, 0, 128);
    next.ymmh[idx] = slice(v, 128, 128);
    return;
  }
  next.xmm[idx] = merged(mergeBase ? mergeBase : next.xmm[idx]);
  next.ymmh[idx] = cst(0, 128);
}

void SemBuilder::setXmm(unsigned i, Value v) { writeVector(i, false, v, {}); }

void SemBuilder::zeroUpper() {
  for (auto &h : next.ymmh)
    h = cst(0, 128);
}

void SemBuilder::zeroAll() {
  for (unsigned i = 0; i < kNumXMMs; ++i) {
    next.xmm[i] = cst(0, 128);
    next.ymmh[i] = cst(0, 128);
  }
}

void SemBuilder::setOp(unsigned i, Value v) {
  if (i >= numOps())
    return fail("operand index out of range");
  unsigned j = writeIdx(i);
  const ZydisDecodedOperand &o = ops[j];
  switch (o.type) {
  case ZYDIS_OPERAND_TYPE_REGISTER: {
    RegRef r = mapReg(o.reg.value);
    if (r.kind == RegRef::GPR) {
      if (widthOf(v) != r.width)
        return fail("write width does not match register width");
      next.gpr[r.idx] =
          commitReg(Reg(r.idx), r.off, r.width, next.gpr[r.idx], v);
    } else if (r.kind == RegRef::XMM || r.kind == RegRef::YMM) {
      // A remapped legacy semantic merges narrow results into what it
      // reads as its destination: the vvvv source.
      writeVector(r.idx, r.kind == RegRef::YMM, v,
                  remap && widthOf(v) < 128 ? op(0) : Value());
    } else if (ZydisRegisterGetClass(o.reg.value) == ZYDIS_REGCLASS_CONTROL ||
               ZydisRegisterGetClass(o.reg.value) == ZYDIS_REGCLASS_DEBUG) {
      mach::OpaqueOp::create(
          b, loc, b.getIntegerType(widthOf(v)),
          (Twine("x86.write_") + ZydisRegisterGetString(o.reg.value)).str(),
          mlir::ValueRange{v});
    } else {
      fail("unsupported destination register");
    }
    return;
  }
  case ZYDIS_OPERAND_TYPE_MEMORY:
    if (splitsMem(o)) {
      if (widthOf(v) != 128)
        return fail("store width does not match operand width");
      store(add(addrOf(j), cst(16 * curHalf, 64)), v);
      return;
    }
    if (widthOf(v) != o.size)
      return fail("store width does not match operand width");
    store(addrOf(j), v);
    return;
  default:
    fail("operand is not writable");
  }
}

Value SemBuilder::gpr(Reg r) { return state.gpr[unsigned(r)]; }
void SemBuilder::setGpr(Reg r, Value v) { next.gpr[unsigned(r)] = v; }

Value SemBuilder::reg(Reg r, unsigned w) {
  return slice(state.gpr[unsigned(r)], 0, w);
}

void SemBuilder::setReg(Reg r, unsigned w, Value v) {
  if (widthOf(v) != w)
    return fail("setReg width mismatch");
  next.gpr[unsigned(r)] = commitReg(r, 0, w, next.gpr[unsigned(r)], v);
}

void SemBuilder::setOpIf(unsigned i, Value c, Value v) {
  if (i >= numOps())
    return fail("operand index out of range");
  const ZydisDecodedOperand &o = ops[writeIdx(i)];
  if (o.type != ZYDIS_OPERAND_TYPE_REGISTER ||
      mapReg(o.reg.value).kind != RegRef::GPR)
    return fail("conditional write needs a GPR destination");
  RegRef r = mapReg(o.reg.value);
  if (widthOf(v) != r.width)
    return fail("write width does not match register width");
  Value old = next.gpr[r.idx];
  next.gpr[r.idx] =
      select(c, commitReg(Reg(r.idx), r.off, r.width, old, v), old);
}
void SemBuilder::setAccIf(Reg r, Value c, Value v) {
  unsigned w = opWidth(0);
  if (widthOf(v) != w)
    return fail("setAccIf width mismatch");
  Value old = next.gpr[unsigned(r)];
  next.gpr[unsigned(r)] = select(c, commitReg(r, 0, w, old, v), old);
}

Value SemBuilder::flag(FlagKind f) { return state.flags[unsigned(f)]; }
void SemBuilder::setFlag(FlagKind f, Value v) { next.flags[unsigned(f)] = v; }

static constexpr FlagKind kFlags[] = {FlagKind::cf, FlagKind::pf,
                                      FlagKind::af, FlagKind::zf,
                                      FlagKind::sf, FlagKind::of};

void SemBuilder::flags(FlagOp kind, ArrayRef<Value> args) {
  for (FlagKind f : kFlags) {
    Value v;
    if (mach::isFlagDefined(f, kind))
      v = mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind, args);
    else if ((kind == FlagOp::inc || kind == FlagOp::dec) &&
             f == FlagKind::cf)
      continue;
    else
      v = undef(1);
    next.flags[unsigned(f)] = v;
  }
}

void SemBuilder::shiftFlags(FlagOp kind, Value a, Value count) {
  bool rotate = kind == FlagOp::rol || kind == FlagOp::ror;
  Value isZero = eq(count, cst(0, count));
  Value isOne = eq(count, cst(1, count));
  for (FlagKind f : kFlags) {
    Value nv;
    if (mach::isFlagDefined(f, kind)) {
      nv = mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind,
                                  ValueRange{a, count});
      if (f == FlagKind::of)
        nv = select(isOne, nv, undef(1));
    } else if (rotate) {
      continue; // rotates leave SF/ZF/AF/PF alone
    } else {
      nv = undef(1);
    }
    next.flags[unsigned(f)] = select(isZero, flag(f), nv);
  }
}

Value SemBuilder::cond(CondCode cc) {
  Value cf = flag(FlagKind::cf), zf = flag(FlagKind::zf);
  Value sf = flag(FlagKind::sf), of = flag(FlagKind::of);
  Value pf = flag(FlagKind::pf);
  auto lnot = [&](Value v) { return xor_(v, cst(1, v)); };
  switch (cc) {
  case CondCode::O: return of;
  case CondCode::NO: return lnot(of);
  case CondCode::B: return cf;
  case CondCode::NB: return lnot(cf);
  case CondCode::Z: return zf;
  case CondCode::NZ: return lnot(zf);
  case CondCode::BE: return or_(cf, zf);
  case CondCode::NBE: return lnot(or_(cf, zf));
  case CondCode::S: return sf;
  case CondCode::NS: return lnot(sf);
  case CondCode::P: return pf;
  case CondCode::NP: return lnot(pf);
  case CondCode::L: return xor_(sf, of);
  case CondCode::NL: return lnot(xor_(sf, of));
  case CondCode::LE: return or_(zf, xor_(sf, of));
  case CondCode::NLE: return lnot(or_(zf, xor_(sf, of)));
  }
  llvm_unreachable("cc");
}

Value SemBuilder::nextPc() {
  return mode32 ? cst(int64_t(uint32_t(nextPcValue())), 32)
                : cst(int64_t(nextPcValue()), 64);
}
Value SemBuilder::bytes(unsigned i) { return cst(opWidth(i) / 8, 64); }

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

Value SemBuilder::shcount(Value c) {
  unsigned w = opWidth(0);
  Value r = resize(0, c);
  return and_(r, cst(w == 64 ? 63 : 31, w));
}
Value SemBuilder::resize(unsigned i, Value a) { return zext(opWidth(i), a); }
Value SemBuilder::zextto(unsigned i, Value a) { return zext(opWidth(i), a); }
Value SemBuilder::sextto(unsigned i, Value a) { return sext(opWidth(i), a); }
Value SemBuilder::froundImm(Value imm, Value a) {
  auto sel = constValue(imm);
  unsigned w = widthOf(a);
  if (!sel || (w != 32 && w != 64)) {
    fail("froundImm needs a constant mode and a 32/64-bit operand");
    return a;
  }
  unsigned mode = (*sel & 4) ? 0 : *sel & 3;
  Value x = arith::BitcastOp::create(b, loc, floatTypeOf(b.getContext(), w), a);
  Value r;
  switch (mode) {
  case 0: r = math::RoundEvenOp::create(b, loc, x); break;
  case 1: r = math::FloorOp::create(b, loc, x); break;
  case 2: r = math::CeilOp::create(b, loc, x); break;
  default: r = math::TruncOp::create(b, loc, x); break;
  }
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemBuilder::fcmpMask(Value imm, Value a, Value b2) {
  auto sel = constValue(imm);
  unsigned w = widthOf(a);
  if (!sel || (w != 32 && w != 64) || widthOf(b2) != w) {
    fail("fcmpMask needs a constant predicate and 32/64-bit operands");
    return a;
  }
  // The AVX predicates; legacy SSE uses the first eight (imm[2:0]). The
  // upper sixteen differ only in signalling, which is not modelled.
  using P = arith::CmpFPredicate;
  static const P preds[] = {P::OEQ, P::OLT, P::OLE,         P::UNO,
                            P::UNE, P::UGE, P::UGT,         P::ORD,
                            P::UEQ, P::ULT, P::ULE,         P::AlwaysFalse,
                            P::ONE, P::OGE, P::OGT,         P::AlwaysTrue};
  Type ft = floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  unsigned k = *sel & (isVex() ? 31 : 7);
  Value c = arith::CmpFOp::create(b, loc, preds[k & 15], x, y);
  return sext(w, c);
}
void SemBuilder::fcmpFlags(Value a, Value b2) {
  unsigned w = widthOf(a);
  if ((w != 32 && w != 64) || widthOf(b2) != w)
    return fail("float operands must be 32 or 64 bits");
  Type ft = floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  auto cmp = [&](arith::CmpFPredicate p) -> Value {
    return arith::CmpFOp::create(b, loc, p, x, y);
  };
  // unordered: ZF=PF=CF=1; less: CF=1; equal: ZF=1; greater: all 0.
  setFlag(FlagKind::zf, cmp(arith::CmpFPredicate::UEQ));
  setFlag(FlagKind::pf, cmp(arith::CmpFPredicate::UNO));
  setFlag(FlagKind::cf, cmp(arith::CmpFPredicate::ULT));
  setFlag(FlagKind::of, cst(0, 1));
  setFlag(FlagKind::sf, cst(0, 1));
  setFlag(FlagKind::af, cst(0, 1));
}
Value SemBuilder::fptosi(unsigned w, Value a) {
  unsigned fw = widthOf(a);
  if (fw != 32 && fw != 64) {
    fail("float operands must be 32 or 64 bits");
    return cst(0, w);
  }
  FloatType ft = floatTypeOf(b.getContext(), fw);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  // In range iff -2^(w-1) - 1 < x < 2^(w-1). Where -2^(w-1) - 1 is not
  // representable, no float lies strictly between it and -2^(w-1).
  auto fconst = [&](const APInt &v, bool isSigned) {
    APFloat f(ft.getFloatSemantics());
    auto st = f.convertFromAPInt(v, isSigned, APFloat::rmNearestTiesToEven);
    return std::make_pair(f, st == APFloat::opOK);
  };
  APInt minInt = APInt::getSignedMinValue(w).sext(w + 1);
  auto [hi, hiOk] = fconst(APInt::getOneBitSet(w + 1, w - 1), false);
  auto [loM1, exact] = fconst(minInt - 1, true);
  (void)hiOk;
  Value hiC = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, hi));
  Value inRange = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x,
                                        hiC);
  Value lowOk;
  if (exact) {
    Value c = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, loM1));
    lowOk = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, x, c);
  } else {
    auto [lo, loOk] = fconst(minInt, true);
    (void)loOk;
    Value c = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, lo));
    lowOk = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGE, x, c);
  }
  inRange = and_(inRange, lowOk);
  // Keep fptosi's input in range so the conversion itself is defined.
  Value zero = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, 0.0));
  Value safe = arith::SelectOp::create(b, loc, inRange, x, zero);
  Value r = arith::FPToSIOp::create(b, loc, b.getIntegerType(w), safe);
  return select(inRange, r, cst(APInt::getSignedMinValue(w).getSExtValue(), w));
}
Value SemBuilder::fpToHalf(Value imm, Value a) {
  auto sel = constValue(imm);
  if (!sel || widthOf(a) != 32) {
    fail("fpToHalf needs a constant mode and a 32-bit operand");
    return cst(0, 16);
  }
  if (!(*sel & 4) && (*sel & 3) != 0) {
    fail("vcvtps2ph rounding modes other than to nearest are not modelled");
    return cst(0, 16);
  }
  return fpconv(16, a);
}

//===----------------------------------------------------------------------===//
// Memory and control
//===----------------------------------------------------------------------===//

void SemBuilder::push(Value v) {
  Value sp = sub(next.gpr[unsigned(Reg::RSP)], cst(widthOf(v) / 8, 64));
  store(sp, v);
  next.gpr[unsigned(Reg::RSP)] = sp;
}
Value SemBuilder::pop(unsigned opIdx) {
  unsigned w = opWidth(opIdx);
  Value sp = next.gpr[unsigned(Reg::RSP)];
  Value v = load(w, sp);
  next.gpr[unsigned(Reg::RSP)] = add(sp, cst(w / 8, 64));
  return v;
}
void SemBuilder::jump(Value target) {
  term.kind = Terminator::Jump;
  term.target = widthOf(target) < 64 ? zext(64, target) : target;
}
void SemBuilder::branch(Value c, Value target) {
  term.kind = Terminator::Branch;
  term.cond = c;
  term.target = widthOf(target) < 64 ? zext(64, target) : target;
}
void SemBuilder::call(Value target) {
  push(nextPc());
  pendingCall = widthOf(target) < 64 ? zext(64, target) : target;
}
void SemBuilder::ret(Value extra) {
  // The popped address: where control goes (the caller, or the next block
  // of protected code that uses ret as a jump).
  Value popped = load(mode32 ? 32 : 64, next.gpr[unsigned(Reg::RSP)]);
  term.target = mode32 ? zext(64, popped) : popped;
  Value sp = add(next.gpr[unsigned(Reg::RSP)], cst(mode32 ? 4 : 8, 64));
  if (extra)
    sp = add(sp, zext(64, extra));
  next.gpr[unsigned(Reg::RSP)] = sp;
  term.kind = Terminator::Return;
}
void SemBuilder::trap() { term.kind = Terminator::Trap; }

namespace kraftwerk::x86 {
Value SemBuilder::intrinV(llvm::StringRef kind, unsigned width,
                          llvm::ArrayRef<Value> args) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(width),
                                ("x86." + kind).str(), args);
}

Value SemBuilder::cpuid(Value a, Value c) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(128), "cpuid",
                                mlir::ValueRange{a, c});
}
Value SemBuilder::xgetbv(Value c) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(64), "xgetbv",
                                mlir::ValueRange{c});
}
Value SemBuilder::rdtsc() {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(64), "rdtsc",
                                mlir::ValueRange{});
}
Value SemBuilder::rdrand(unsigned opIdx) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(opWidth(opIdx) + 1),
                                "rdrand", mlir::ValueRange{});
}
Value SemBuilder::rdseed(unsigned opIdx) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(opWidth(opIdx) + 1),
                                "rdseed", mlir::ValueRange{});
}
} // namespace kraftwerk::x86

//===----------------------------------------------------------------------===//
// VEX forms through legacy semantics
//===----------------------------------------------------------------------===//

/// How the legacy semantic of a 256-bit VEX instruction is run: once per
/// 128-bit half (the default: lane-wise and in-lane operations), once on
/// the full width (semantics written for any width), or not at all (the
/// 256-bit form is a different operation and has a semantic of its own).
enum class WideMode { Halves, Whole, Refuse };

static WideMode wideMode(StringRef legacy) {
  static const char *const kWhole[] = {"pmovmskb", "movmskps", "movmskpd",
                                       "ptest",    "blendps",  "blendpd"};
  static const char *const kRefuse[] = {
      "cvtdq2pd", "cvtps2pd", "cvtpd2ps", "cvtpd2dq", "cvttpd2dq", "shufpd",
      "pextrb",   "pextrw",   "pextrd",   "pextrq",   "pinsrb",    "pinsrw",
      "pinsrd",   "pinsrq",   "movd",     "movq",     "movss",     "movsd",
      "movlps",   "movlpd",   "movhps",   "movhpd",   "movlhps",   "movhlps"};
  if (llvm::is_contained(kWhole, legacy))
    return WideMode::Whole;
  if (legacy.starts_with("pmovzx") || legacy.starts_with("pmovsx") ||
      llvm::is_contained(kRefuse, legacy))
    return WideMode::Refuse;
  return WideMode::Halves;
}

static std::optional<ZydisMnemonic> mnemonicNamed(StringRef name) {
  static const llvm::StringMap<ZydisMnemonic> byName = [] {
    llvm::StringMap<ZydisMnemonic> m;
    for (unsigned i = 1; i <= ZYDIS_MNEMONIC_MAX_VALUE; ++i)
      m[ZydisMnemonicGetString(ZydisMnemonic(i))] = ZydisMnemonic(i);
    return m;
  }();
  auto it = byName.find(name);
  if (it == byName.end())
    return std::nullopt;
  return it->second;
}

bool kraftwerk::x86::liftInstruction(SemBuilder &sb, ZydisMnemonic m) {
  if (liftSemantics(sb, m))
    return true;
  if (!sb.isVex())
    return false;
  StringRef name = ZydisMnemonicGetString(m);
  if (!name.consume_front("v"))
    return false;
  auto legacy = mnemonicNamed(name);
  if (!legacy)
    return false;
  bool wide = sb.hasWideOperand();
  WideMode mode = wide ? wideMode(name) : WideMode::Halves;
  if (mode == WideMode::Refuse)
    return false;
  bool remap = sb.hasVvvvOperand();
  if (wide && mode == WideMode::Whole) {
    sb.setLegacyMode(remap, -1, /*whole=*/true);
    return liftSemantics(sb, *legacy);
  }
  sb.setLegacyMode(remap, wide ? 0 : -1);
  if (!liftSemantics(sb, *legacy))
    return false;
  if (wide) {
    sb.setLegacyMode(remap, 1);
    if (!liftSemantics(sb, *legacy))
      return false;
  }
  return true;
}
