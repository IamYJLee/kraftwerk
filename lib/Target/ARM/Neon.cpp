//===- Neon.cpp - ARMv7 Advanced SIMD semantics ---------------------------===//
//
// NEON on the d registers (q registers are pairs). The operation comes from
// the printed mnemonic ("vqadd", "vmull", ...), the element type and width
// from its data type (".s16": the opcode names give the source width for
// some forms and the result width for others), D/Q from the operands.
// Element loads and stores (vld1-4, vst1-4) follow the printed register
// list and addressing, which spell out the structure, lanes and writeback.
//
// Floating point follows the ARMv7 Standard FPSCR value NEON always uses:
// round to nearest, denormal inputs and results flushed to zero, NaN results
// the default NaN. Saturation sets FPSCR.QC (the qc flag).
//
//===----------------------------------------------------------------------===//

#include "Semantics.h"

#include "llvm/MC/MCInstrDesc.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::arm;

Value SemBuilder::vreg(const RegRef &r) {
  switch (r.kind) {
  case RegRef::D: return next.d[r.idx];
  case RegRef::S: return slice(next.d[r.idx >> 1], 32 * (r.idx & 1), 32);
  case RegRef::Q: return concat(next.d[2 * r.idx + 1], next.d[2 * r.idx]);
  default:
    fail("not a VFP/NEON register");
    return cst(0, 64);
  }
}

void SemBuilder::setVreg(const RegRef &r, Value v) {
  switch (r.kind) {
  case RegRef::D: next.d[r.idx] = v; return;
  case RegRef::S: {
    Value &d = next.d[r.idx >> 1];
    d = insertBits(v, d, 32 * (r.idx & 1));
    return;
  }
  case RegRef::Q:
    next.d[2 * r.idx] = slice(v, 0, 64);
    next.d[2 * r.idx + 1] = slice(v, 64, 64);
    return;
  default: fail("not a VFP/NEON register");
  }
}

namespace {

/// The mnemonic and data types of printed text: "vqadd.s16 d0, d1, d2" ->
/// ("qadd", 's', 16); "vcvt.s32.f32" also gives ('f', 32) as the second.
struct Mnemonic {
  llvm::StringRef op;
  char t = 'i', t2 = 0;
  unsigned w = 0, w2 = 0;
  llvm::StringRef operands;
};

Mnemonic parseMnemonic(llvm::StringRef text, bool predicated) {
  Mnemonic m;
  text = text.trim();
  size_t sp = text.find_first_of(" \t");
  llvm::StringRef mn = text.substr(0, sp);
  m.operands = sp == llvm::StringRef::npos ? "" : text.substr(sp).trim();
  llvm::SmallVector<llvm::StringRef, 3> parts;
  mn.split(parts, '.');
  llvm::StringRef op = parts[0];
  op.consume_front("v");
  if (predicated && op.size() > 2)
    op = op.drop_back(2); // the condition (IT blocks)
  m.op = op;
  auto dt = [](llvm::StringRef s, char &t, unsigned &w) {
    if (s.empty())
      return;
    if (!isdigit(s[0])) {
      t = s[0];
      s = s.drop_front(1);
    }
    s.getAsInteger(10, w);
  };
  if (parts.size() > 1)
    dt(parts[1], m.t, m.w);
  if (parts.size() > 2)
    dt(parts[2], m.t2, m.w2);
  return m;
}

} // namespace

bool SemBuilder::liftNeon(llvm::StringRef name, llvm::StringRef text,
                          unsigned pred) {
  // Not NEON lane operations: modified immediates (Semantics.cpp) and
  // VFP system registers.
  if (!name.starts_with("V") || name.starts_with("VMOVv") ||
      name.starts_with("VMVNv") || name.starts_with("VMRS") ||
      name.starts_with("VMSR"))
    return false;
  const llvm::MCInst &mi = *inst;
  const llvm::MCInstrDesc &desc = dec.desc(mi.getOpcode());
  unsigned nops = mi.getNumOperands();
  auto op = [&](unsigned i) -> const llvm::MCOperand & {
    static const llvm::MCOperand none;
    return i < nops ? mi.getOperand(i) : none;
  };
  auto imm = [&](unsigned i) -> int64_t {
    return op(i).isImm() ? op(i).getImm() : 0;
  };
  auto regOf = [&](unsigned i) -> RegRef {
    return op(i).isReg() ? dec.reg(op(i).getReg()) : RegRef{};
  };
  // Immediates are the operands before the predicate.
  int predIdx = desc.findFirstPredOperandIdx();
  auto isImmOp = [&](unsigned i) {
    return op(i).isImm() && (predIdx < 0 || int(i) < predIdx);
  };
  auto isVec = [&](unsigned i) {
    RegRef r = regOf(i);
    return r.kind == RegRef::D || r.kind == RegRef::Q;
  };
  auto V = [&](unsigned i) { return vreg(regOf(i)); };
  auto setV = [&](unsigned i, Value v) { setVreg(regOf(i), v); };
  auto gpr = [&](unsigned idx) { return slice(next.r[idx], 0, 32); };
  auto c32 = [&](int64_t v) { return cst(int64_t(uint32_t(v)), 32); };

  Mnemonic m = parseMnemonic(text, pred != 14);
  llvm::StringRef mn = m.op;
  // Aliases: vorr Vd, Vn, Vn prints as vmov.
  if (name == "VORRd" || name == "VORRq")
    mn = "orr";
  unsigned w = m.w;
  bool sgn = m.t == 's';
  bool isF = m.t == 'f';

  // Operand roles: the destination, then the sources after a tied copy of
  // the destination (accumulating forms).
  bool tied = desc.getNumOperands() > 1 &&
              desc.getOperandConstraint(1, llvm::MCOI::TIED_TO) == 0;
  unsigned s0 = tied ? 2 : 1;
  bool byScalar = name.contains("sl");
  unsigned width = regOf(0).kind == RegRef::Q ? 128 : 64;

  Value qc = cst(0, 1);
  auto noteSat = [&](Value s) { qc = or_(qc, s); };
  auto done = [&]() {
    Value &f = next.flags[unsigned(Flag::QC)];
    f = or_(f, qc);
    return true;
  };

  auto laneOf = [&](Value v, unsigned i, unsigned lw) {
    return slice(v, i * lw, lw);
  };
  auto ext = [&](Value l, unsigned to, bool s) {
    return s ? sext(to, l) : zext(to, l);
  };
  // Saturate the (wide, signed) value to w bits: signed or unsigned result.
  auto satw = [&](Value wide, unsigned to, bool signedOut) {
    Value r = signedOut ? ssat(to, wide) : usat(to, wide);
    unsigned ww = widthOf(wide);
    noteSat(ne(signedOut ? sext(ww, r) : zext(ww, r), wide));
    return r;
  };
  auto mapLanes = [&](unsigned lw, unsigned n,
                      llvm::function_ref<Value(unsigned)> fn) {
    SmallVector<Value, 16> parts;
    for (unsigned i = 0; i < n; ++i)
      parts.push_back(fn(i));
    return concatParts(parts);
  };

  // --- f32 lane helpers (Standard FPSCR value) ---------------------------
  auto ftz = [&](Value x) {
    Value e = and_(x, cst(0x7f800000, 32));
    return select(eq(e, cst(0, 32)), and_(x, cst(0x80000000ll, 32)), x);
  };
  auto dnan = [&](Value r) {
    return select(fcmp("uno", r, r), cst(0x7fc00000, 32), ftz(r));
  };
  auto fmaxmin = [&](Value a, Value b2, bool isMax) {
    a = ftz(a);
    b2 = ftz(b2);
    Value gt = fcmp("ogt", a, b2), lt = fcmp("olt", a, b2);
    Value eqv = isMax ? and_(a, b2) : or_(a, b2); // +0 vs -0
    Value r = isMax ? select(gt, a, select(lt, b2, eqv))
                    : select(lt, a, select(gt, b2, eqv));
    Value nan = or_(fcmp("uno", a, a), fcmp("uno", b2, b2));
    return select(nan, cst(0x7fc00000, 32), r);
  };

  // --- Polynomial multiply (8 x 8 -> 16 bits, carry-less) ----------------
  auto pmul = [&](Value a, Value b2, unsigned outW) {
    Value r = cst(0, outW);
    Value aw = widthOf(a) == outW ? a : zext(outW, a);
    for (unsigned k = 0; k < 8; ++k)
      r = xor_(r, select(slice(b2, k, 1), shl(aw, cst(k, outW)), cst(0, outW)));
    return r;
  };

  // --- Shifts by a signed register amount ---------------------------------
  // Lane a (w bits) shifted by the signed low byte of b: left if >= 0.
  auto regShift = [&](Value a, Value b2, bool round, bool sat) -> Value {
    unsigned W = 2 * w;
    Value sh = sext(W, trunc(8, b2));
    Value neg = slt(sh, cst(0, W));
    Value wa = ext(a, W, sgn);
    // Left.
    Value left;
    if (sat) {
      Value big = ult(cst(int64_t(w) - 1, W), sh); // sh >= w
      Value shifted = shl(wa, select(big, cst(0, W), sh));
      Value r = sgn ? ssat(w, shifted) : usat(w, shifted);
      Value over = ne(ext(r, W, sgn), shifted);
      Value nonzero = ne(a, cst(0, w));
      Value bigSat = and_(big, nonzero);
      Value maxv = sgn ? select(slt(a, cst(0, w)),
                                cst(llvm::APInt::getSignedMinValue(w)),
                                cst(llvm::APInt::getSignedMaxValue(w)))
                       : cst(llvm::APInt::getMaxValue(w));
      left = select(bigSat, maxv, select(big, cst(0, w), r));
      noteSat(and_(xor_(neg, cst(1, 1)), or_(bigSat, and_(xor_(big, cst(1, 1)), over))));
    } else {
      left = trunc(w, shl(wa, sh));
    }
    // Right by n = -sh.
    Value n = sub(cst(0, W), sh);
    Value right;
    if (round) {
      Value inRange = ult(n, cst(int64_t(w) + 1, W)); // n <= w
      Value nn = select(inRange, n, cst(1, W));
      Value bias = shl(cst(1, W), sub(nn, cst(1, W)));
      Value r = add(wa, bias);
      r = sgn ? ashr(r, nn) : lshr(r, nn);
      right = select(inRange, trunc(w, r), cst(0, w));
    } else {
      right = trunc(w, sgn ? ashr(wa, n) : lshr(wa, n));
    }
    return select(neg, right, left);
  };

  // =======================================================================
  // Loads and stores of elements and structures (from the printed form).
  if (mn.starts_with("ld") || mn.starts_with("st")) {
    bool isLoad = mn.starts_with("ld");
    unsigned nStruct = 0;
    if (mn.size() != 3 || mn.drop_front(2).getAsInteger(10, nStruct))
      return false;
    llvm::StringRef ops = m.operands;
    size_t lb = ops.find('{'), rb = ops.find('}');
    size_t ob = ops.find('[', rb), cb = ops.find(']', ob);
    if (lb == llvm::StringRef::npos || rb == llvm::StringRef::npos ||
        ob == llvm::StringRef::npos || cb == llvm::StringRef::npos) {
      fail("cannot parse " + text.str());
      return true;
    }
    struct Item {
      unsigned d;
      int lane; // -1: whole register, -2: all lanes
    };
    SmallVector<Item, 4> items;
    SmallVector<llvm::StringRef, 4> regs;
    ops.slice(lb + 1, rb).split(regs, ',');
    for (llvm::StringRef r : regs) {
      r = r.trim();
      Item it{0, -1};
      llvm::StringRef num = r.drop_front(1).take_while(
          [](char c) { return isdigit(c); });
      num.getAsInteger(10, it.d);
      size_t br = r.find('[');
      if (br != llvm::StringRef::npos) {
        llvm::StringRef in = r.slice(br + 1, r.find(']'));
        if (in.empty())
          it.lane = -2;
        else
          in.getAsInteger(10, it.lane);
      }
      // d0-d31, increasing (a list wrapping past d31 is UNPREDICTABLE).
      if (!r.starts_with("d") || it.d > 31 ||
          (!items.empty() && it.d <= items.back().d)) {
        fail("UNPREDICTABLE register list");
        return true;
      }
      items.push_back(it);
    }
    auto gprNamed = [&](llvm::StringRef s) -> int {
      s = s.trim();
      if (s == "sp") return 13;
      if (s == "lr") return 14;
      if (s == "ip") return 12;
      if (s == "fp") return 11;
      if (s == "sb") return 9;
      if (s == "sl") return 10;
      unsigned k;
      if (s.consume_front("r") && !s.getAsInteger(10, k))
        return int(k);
      return -1;
    };
    llvm::StringRef baseText = ops.slice(ob + 1, cb).split(':').first;
    int rn = gprNamed(baseText);
    if (baseText.trim() == "pc") {
      fail("UNPREDICTABLE base register");
      return true;
    }
    llvm::StringRef after = ops.drop_front(cb + 1).trim();
    bool wbFixed = after.starts_with("!");
    int rm = -1;
    if (after.consume_front(","))
      rm = gprNamed(after);
    if (rn < 0 || (after.size() && !wbFixed && rm < 0)) {
      fail("cannot parse " + text.str());
      return true;
    }
    unsigned eb = w / 8;
    Value base = gpr(unsigned(rn));
    unsigned off = 0;
    auto at = [&](unsigned o) { return zext(64, add(base, c32(o))); };
    unsigned L = items.size();
    if (items[0].lane == -1) {
      // Multiple structures: per register of a member, per element, per
      // member.
      unsigned rpm = L / nStruct, ne = 64 / w;
      SmallVector<SmallVector<Value, 8>, 4> vals(L);
      for (unsigned r = 0; r < rpm; ++r)
        for (unsigned e = 0; e < ne; ++e)
          for (unsigned k = 0; k < nStruct; ++k) {
            unsigned idx = k * rpm + r;
            if (isLoad)
              vals[idx].push_back(load(w, at(off)));
            else
              store(at(off), laneOf(next.d[items[idx].d], e, w));
            off += eb;
          }
      if (isLoad)
        for (unsigned i = 0; i < L; ++i)
          next.d[items[i].d] = concatParts(vals[i]);
    } else if (items[0].lane == -2) {
      // One structure to all lanes (vld1 to several registers: the same
      // element in each).
      SmallVector<Value, 4> elems;
      for (unsigned k = 0; k < nStruct; ++k) {
        elems.push_back(load(w, at(off)));
        off += eb;
      }
      for (unsigned i = 0; i < L; ++i)
        next.d[items[i].d] = splat(64 / w, elems[nStruct == 1 ? 0 : i]);
    } else {
      // One lane of each register.
      for (unsigned i = 0; i < L; ++i) {
        unsigned lane = unsigned(items[i].lane);
        if (isLoad)
          next.d[items[i].d] =
              insertBits(load(w, at(off)), next.d[items[i].d], lane * w);
        else
          store(at(off), laneOf(next.d[items[i].d], lane, w));
        off += eb;
      }
    }
    if (wbFixed)
      next.r[rn] = zext(64, add(base, c32(off)));
    else if (rm >= 0)
      next.r[rn] = zext(64, add(base, gpr(unsigned(rm))));
    return true;
  }

  // =======================================================================
  // Table lookups: vtbl/vtbx.8 Dd, {list}, Dm.
  if (mn == "tbl" || mn == "tbx") {
    llvm::StringRef ops = m.operands;
    SmallVector<llvm::StringRef, 4> regs;
    ops.slice(ops.find('{') + 1, ops.find('}')).split(regs, ',');
    SmallVector<Value, 4> tab;
    for (llvm::StringRef r : regs) {
      unsigned d = 0;
      r = r.trim();
      if (!r.starts_with("d") || r.drop_front(1).getAsInteger(10, d) || d > 31) {
        fail("UNPREDICTABLE register list");
        return true;
      }
      tab.push_back(next.d[d]);
    }
    Value table = concatParts(tab);
    unsigned tw = 64 * unsigned(tab.size());
    Value idxv = V(nops - 3); // Dm before the predicate operands
    Value old = V(0);
    Value r = mapLanes(8, 8, [&](unsigned i) {
      Value ix = laneOf(idxv, i, 8);
      Value in = ult(zext(32, ix), c32(int64_t(tab.size()) * 8));
      Value byte = trunc(8, lshr(table, shl(zext(tw, ix), cst(3, tw))));
      Value dflt = mn == "tbx" ? laneOf(old, i, 8) : cst(0, 8);
      return select(in, byte, dflt);
    });
    setV(0, r);
    return true;
  }

  // =======================================================================
  // Two-register permutes: Vd, Vm (results), Vd, Vm (inputs).
  if (mn == "trn" || mn == "zip" || mn == "uzp" || mn == "swp") {
    Value d = V(2), mv = V(3);
    unsigned W = regOf(0).kind == RegRef::Q ? 128 : 64;
    unsigned lw = mn == "swp" ? W : w, nl = W / lw;
    SmallVector<Value, 16> dl, ml, nd, nm;
    for (unsigned i = 0; i < nl; ++i) {
      dl.push_back(laneOf(d, i, lw));
      ml.push_back(laneOf(mv, i, lw));
    }
    if (mn == "swp") {
      setV(0, mv);
      setV(1, d);
      return true;
    }
    if (mn == "trn") {
      nd = dl;
      nm = ml;
      for (unsigned i = 0; i + 1 < nl; i += 2) {
        nd[i + 1] = ml[i];
        nm[i] = dl[i + 1];
      }
    } else if (mn == "zip") {
      SmallVector<Value, 32> z;
      for (unsigned i = 0; i < nl; ++i) {
        z.push_back(dl[i]);
        z.push_back(ml[i]);
      }
      nd.assign(z.begin(), z.begin() + nl);
      nm.assign(z.begin() + nl, z.end());
    } else {
      SmallVector<Value, 32> s(dl.begin(), dl.end());
      s.append(ml.begin(), ml.end());
      for (unsigned i = 0; i < 2 * nl; i += 2) {
        nd.push_back(s[i]);
        nm.push_back(s[i + 1]);
      }
    }
    setV(0, concatParts(nd));
    setV(1, concatParts(nm));
    return true;
  }

  if (mn == "ext") {
    unsigned W = regOf(0).kind == RegRef::Q ? 128 : 64;
    Value cat = concat(V(2), V(1));
    setV(0, trunc(W, lshr(cat, cst(imm(3) * int64_t(w), 2 * W))));
    return true;
  }

  // Bitwise and immediate forms.
  if ((mn == "orr" || mn == "bic") && isImmOp(1)) {
    // Vd, imm (op:cmode << 8 | imm8), Vd: 32- or 16-bit lanes.
    uint64_t e = uint64_t(imm(1));
    unsigned imm8 = e & 0xff, cmode = (e >> 8) & 15;
    uint64_t v32;
    if (cmode < 8)
      v32 = uint64_t(imm8) << (8 * (cmode >> 1));
    else {
      uint64_t h = uint64_t(imm8) << (8 * ((cmode >> 1) & 1));
      v32 = h | (h << 16);
    }
    uint64_t v64 = v32 | (v32 << 32);
    Value c = cst(llvm::APInt(64, v64));
    if (width == 128)
      c = concat(c, c);
    Value d = V(2);
    setV(0, mn == "orr" ? or_(d, c) : and_(d, not_(c)));
    return true;
  }
  if (mn == "and" || mn == "orr" || mn == "eor" || mn == "bic" ||
      mn == "orn") {
    Value a = V(1), b2 = V(2);
    Value r = mn == "and"   ? and_(a, b2)
              : mn == "orr" ? or_(a, b2)
              : mn == "eor" ? xor_(a, b2)
              : mn == "bic" ? and_(a, not_(b2))
                            : or_(a, not_(b2));
    setV(0, r);
    return true;
  }
  if (mn == "bsl" || mn == "bit" || mn == "bif") {
    Value d = V(1), n = V(2), mm = V(3);
    Value r = mn == "bsl"   ? or_(and_(d, n), and_(not_(d), mm))
              : mn == "bit" ? or_(and_(n, mm), and_(d, not_(mm)))
                            : or_(and_(d, mm), and_(n, not_(mm)));
    setV(0, r);
    return true;
  }
  if (mn == "mvn" && isVec(1)) {
    setV(0, not_(V(1)));
    return true;
  }

  if (!w)
    return false;

  // =======================================================================
  // Widening, narrowing and long forms (sources and results of different
  // widths). `w` is the narrow (source) element width except for the
  // narrowing forms, where it is the wide source width.
  bool longForm = mn == "addl" || mn == "subl" || mn == "addw" ||
                  mn == "subw" || mn == "mull" || mn == "mlal" ||
                  mn == "mlsl" || mn == "abdl" || mn == "abal" ||
                  mn == "qdmull" || mn == "qdmlal" || mn == "qdmlsl" ||
                  mn == "movl" || mn == "shll";
  if (longForm) {
    unsigned W = 2 * w, nl = 64 / w;
    Value acc = tied ? V(1) : Value();
    Value a = V(s0);
    Value b2;
    if (byScalar)
      b2 = splat(nl, laneOf(V(s0 + 1), unsigned(imm(s0 + 2)), w));
    else if (isVec(s0 + 1))
      b2 = V(s0 + 1);
    bool wideA = mn == "addw" || mn == "subw";
    Value r = mapLanes(W, nl, [&](unsigned i) -> Value {
      Value x = wideA ? laneOf(a, i, W) : ext(laneOf(a, i, w), W, sgn);
      Value y = b2 ? ext(laneOf(b2, i, w), W, sgn) : Value();
      if (mn == "movl")
        return x;
      if (mn == "shll") {
        int64_t k = imm(s0 + 1);
        return shl(x, cst(k, W));
      }
      if (mn == "addl" || mn == "addw")
        return add(x, y);
      if (mn == "subl" || mn == "subw")
        return sub(x, y);
      if (mn == "abdl" || mn == "abal") {
        Value d = sub(x, y);
        Value ad = select(slt(d, cst(0, W)), sub(cst(0, W), d), d);
        return mn == "abal" ? add(laneOf(acc, i, W), ad) : ad;
      }
      if (mn == "mull" && m.t == 'p')
        return pmul(laneOf(a, i, w), laneOf(b2, i, w), W);
      if (mn == "mull" || mn == "mlal" || mn == "mlsl") {
        Value p = mul(x, y);
        if (mn == "mull")
          return p;
        Value c = laneOf(acc, i, W);
        return mn == "mlal" ? add(c, p) : sub(c, p);
      }
      // qdmull / qdmlal / qdmlsl: saturate(2 * x * y), then the
      // accumulation saturated again.
      Value p2 = shl(sext(2 * W, mul(x, y)), cst(1, 2 * W));
      Value d = satw(p2, W, true);
      if (mn == "qdmull")
        return d;
      Value c = sext(2 * W, laneOf(acc, i, W));
      Value s = mn == "qdmlal" ? add(c, sext(2 * W, d)) : sub(c, sext(2 * W, d));
      return satw(s, W, true);
    });
    setV(0, r);
    return done();
  }
  bool narrowForm = mn == "movn" || mn == "qmovn" || mn == "qmovun" ||
                    mn == "shrn" || mn == "rshrn" || mn == "qshrn" ||
                    mn == "qrshrn" || mn == "qshrun" || mn == "qrshrun" ||
                    mn == "addhn" || mn == "raddhn" || mn == "subhn" ||
                    mn == "rsubhn";
  if (narrowForm) {
    unsigned h = w / 2, nl = 128 / w;
    Value a = V(1);
    Value b2 = isVec(2) ? V(2) : Value();
    int64_t k = isImmOp(2) ? imm(2) : 0;
    Value r = mapLanes(h, nl, [&](unsigned i) -> Value {
      Value x = laneOf(a, i, w);
      if (mn == "movn")
        return trunc(h, x);
      if (mn == "addhn" || mn == "raddhn" || mn == "subhn" ||
          mn == "rsubhn") {
        Value y = laneOf(b2, i, w);
        Value s = mn.contains("add") ? add(x, y) : sub(x, y);
        if (mn.starts_with("r"))
          s = add(s, cst(int64_t(1) << (h - 1), w));
        return trunc(h, lshr(s, cst(h, w)));
      }
      bool inSigned = sgn; // qmovun/qshrun: signed in, unsigned out
      unsigned W = 2 * w;
      Value wx = ext(x, W, inSigned);
      if (k) {
        if (mn.contains("rshr"))
          wx = add(wx, cst(int64_t(1) << (k - 1), W));
        wx = inSigned ? ashr(wx, cst(k, W)) : lshr(wx, cst(k, W));
      }
      if (mn == "shrn" || mn == "rshrn")
        return trunc(h, wx);
      bool outSigned = inSigned && !mn.ends_with("un");
      return satw(wx, h, outSigned);
    });
    setV(0, r);
    return done();
  }
  if (mn == "paddl" || mn == "padal") {
    unsigned W = 2 * w, nl = width / W;
    Value a = V(s0), acc = tied ? V(1) : Value();
    Value r = mapLanes(W, nl, [&](unsigned i) -> Value {
      Value s = add(ext(laneOf(a, 2 * i, w), W, sgn),
                    ext(laneOf(a, 2 * i + 1, w), W, sgn));
      return acc ? add(laneOf(acc, i, W), s) : s;
    });
    setV(0, r);
    return true;
  }
  if (mn == "padd" || mn == "pmax" || mn == "pmin") {
    Value a = V(1), b2 = V(2);
    unsigned nl = 64 / w;
    Value r = mapLanes(w, nl, [&](unsigned i) -> Value {
      Value src = i < nl / 2 ? a : b2;
      unsigned j = (i % (nl / 2)) * 2;
      Value x = laneOf(src, j, w), y = laneOf(src, j + 1, w);
      if (isF) {
        if (mn == "padd")
          return dnan(fadd(ftz(x), ftz(y)));
        return fmaxmin(x, y, mn == "pmax");
      }
      if (mn == "padd")
        return add(x, y);
      if (mn == "pmax")
        return sgn ? smax(x, y) : umax(x, y);
      return sgn ? smin(x, y) : umin(x, y);
    });
    setV(0, r);
    return true;
  }
  if (mn == "cvt") {
    unsigned W = width;
    Value a = V(1);
    if (m.w == 16 || m.w2 == 16) {
      // f32 <-> f16 (vcvt.f32.f16 Qd, Dm; vcvt.f16.f32 Dd, Qm).
      bool toF32 = m.w == 32;
      Value r = mapLanes(toF32 ? 32 : 16, 4, [&](unsigned i) -> Value {
        if (toF32)
          return ftz(fpconv(32, laneOf(a, i, 16)));
        return fpconv(16, ftz(laneOf(a, i, 32)));
      });
      setV(0, r);
      return true;
    }
    unsigned fbits = isImmOp(2) ? unsigned(imm(2)) : 0;
    bool toInt = m.t != 'f';
    bool s = toInt ? m.t == 's' : m.t2 == 's';
    Value r = mapLanes(32, W / 32, [&](unsigned i) -> Value {
      Value x = laneOf(a, i, 32);
      if (toInt)
        return fcvtInt(32, s, 3, ftz(x), fbits);
      return ftz(itofp(32, s, x, fbits));
    });
    setV(0, r);
    return true;
  }
  if (mn == "rev16" || mn == "rev32" || mn == "rev64") {
    unsigned cw = mn == "rev16" ? 16 : mn == "rev32" ? 32 : 64;
    unsigned per = cw / w;
    Value a = V(1);
    Value r = mapLanes(w, width / w, [&](unsigned i) -> Value {
      unsigned c = i / per, k = i % per;
      return laneOf(a, c * per + (per - 1 - k), w);
    });
    setV(0, r);
    return true;
  }

  // =======================================================================
  // Same-width lane operations.
  unsigned nl = width / w;
  Value acc = tied ? V(1) : Value();
  Value a = V(s0);
  Value b2;
  int64_t k = 0;
  bool immForm = false;
  if (byScalar)
    b2 = splat(nl, laneOf(V(s0 + 1), unsigned(imm(s0 + 2)), w));
  else if (isVec(s0 + 1))
    b2 = V(s0 + 1);
  else if (isImmOp(s0 + 1)) {
    k = imm(s0 + 1);
    immForm = true;
  }
  // Compares with #0: "vceq.i8 d0, d1, #0" (no second register).
  bool cmpZero = !b2 && (mn == "ceq" || mn == "cge" || mn == "cgt" ||
                         mn == "cle" || mn == "clt");
  bool unary = !b2 && !immForm;

  auto lane3 = [&](llvm::function_ref<Value(Value, Value, Value)> fn) {
    return mapLanes(w, nl, [&](unsigned i) -> Value {
      return fn(laneOf(a, i, w), b2 ? laneOf(b2, i, w) : Value(),
                acc ? laneOf(acc, i, w) : Value());
    });
  };
  auto mask = [&](Value c) { return sext(w, c); };
  Value r;
  if (cmpZero) {
    r = lane3([&](Value x, Value, Value) -> Value {
      if (isF) {
        x = ftz(x);
        Value z = cst(0, 32);
        llvm::StringRef p = mn == "ceq"   ? "oeq"
                            : mn == "cge" ? "oge"
                            : mn == "cgt" ? "ogt"
                            : mn == "cle" ? "ole"
                                          : "olt";
        return mask(fcmp(p, x, z));
      }
      Value z = cst(0, w);
      Value c = mn == "ceq"   ? eq(x, z)
                : mn == "cge" ? xor_(slt(x, z), cst(1, 1))
                : mn == "cgt" ? slt(z, x)
                : mn == "cle" ? xor_(slt(z, x), cst(1, 1))
                              : slt(x, z);
      return mask(c);
    });
  } else if (unary) {
    if (mn == "recpe" || mn == "rsqrte") {
      bool rs = mn == "rsqrte";
      // RecipEstimate(a), a in 256..511: ((2^19 / (2a + 1)) + 1) / 2.
      auto recipEst = [&](Value a9) {
        Value d = add(shl(a9, c32(1)), c32(1));
        Value q = udiv(c32(1 << 19), d);
        return lshr(add(q, c32(1)), c32(1));
      };
      // RecipSqrtEstimate(a), a in 128..511: the smallest k >= 513 with
      // a' * k^2 >= 2^28 (a' = 2a + 1 below 256, else (a & ~1) * 2 + 2),
      // then k / 2. k from a double square root, corrected exactly.
      auto rsqrtEst = [&](Value a9) {
        Value a1 = select(ult(a9, c32(256)), add(shl(a9, c32(1)), c32(1)),
                          add(shl(and_(a9, c32(~1)), c32(1)), c32(2)));
        Value q = fdiv(sitofp(64, cst(1 << 28, 32)), sitofp(64, a1));
        Value k0 = fcvtInt(32, false, 2, fsqrt(q));
        Value a64 = zext(64, a1);
        auto ge = [&](Value kk) {
          Value k64 = zext(64, kk);
          return xor_(ult(mul(a64, mul(k64, k64)), cst(1 << 28, 64)),
                      cst(1, 1));
        };
        Value km = sub(k0, c32(1));
        Value k = select(ge(km), km, select(ge(k0), k0, add(k0, c32(1))));
        k = umax(k, c32(513));
        return lshr(k, c32(1));
      };
      r = lane3([&](Value x, Value, Value) -> Value {
        if (!isF) {
          if (!rs) {
            Value e = recipEst(lshr(x, c32(23)));
            return select(slt(x, c32(0)), shl(e, c32(23)), c32(-1));
          }
          Value e = rsqrtEst(lshr(x, c32(23)));
          return select(ult(x, c32(0x40000000)), c32(-1), shl(e, c32(23)));
        }
        Value fx = ftz(x);
        Value sign = and_(fx, c32(0x80000000ll));
        Value expo = and_(lshr(fx, c32(23)), c32(0xff));
        Value frac = and_(fx, c32(0x7fffff));
        Value isNaN = fcmp("uno", fx, fx);
        Value isZero = eq(and_(fx, c32(0x7fffffff)), c32(0));
        Value isInf = eq(and_(fx, c32(0x7fffffff)), c32(0x7f800000));
        Value dn = c32(0x7fc00000);
        if (!rs) {
          Value scaled = or_(c32(256), lshr(frac, c32(15)));
          Value est = recipEst(scaled);
          Value rexp = sub(c32(253), expo);
          Value v = or_(sign, or_(shl(rexp, c32(23)),
                                  shl(and_(est, c32(0xff)), c32(15))));
          Value tooBig = ult(c32(252), expo); // |x| >= 2^126: underflow
          v = select(tooBig, sign, v);
          v = select(isZero, or_(sign, c32(0x7f800000)), v);
          v = select(isInf, sign, v);
          return select(isNaN, dn, v);
        }
        Value odd = eq(and_(expo, c32(1)), c32(1));
        Value scaled = select(odd, or_(c32(128), lshr(frac, c32(16))),
                              or_(c32(256), lshr(frac, c32(15))));
        Value est = rsqrtEst(scaled);
        Value rexp = lshr(sub(c32(380), expo), c32(1));
        Value v = or_(shl(rexp, c32(23)), shl(and_(est, c32(0xff)), c32(15)));
        v = select(isZero, or_(sign, c32(0x7f800000)), v);
        v = select(isInf, select(eq(sign, c32(0)), c32(0), dn), v);
        v = select(and_(ne(sign, c32(0)), xor_(isZero, cst(1, 1))), dn, v);
        return select(isNaN, dn, v);
      });
      setV(0, r);
      return true;
    }
    if (!(mn == "abs" || mn == "neg" || mn == "qabs" || mn == "qneg" ||
          mn == "cls" || mn == "clz" || mn == "cnt"))
      return false;
    r = lane3([&](Value x, Value, Value) -> Value {
      Value z = cst(0, w);
      if (isF) {
        if (mn == "abs")
          return fabs(x);
        return fneg(x);
      }
      if (mn == "abs")
        return select(slt(x, z), sub(z, x), x);
      if (mn == "neg")
        return sub(z, x);
      if (mn == "qabs" || mn == "qneg") {
        Value wx = sext(2 * w, x);
        Value v = sub(cst(0, 2 * w), wx);
        if (mn == "qabs")
          v = select(slt(x, z), v, wx);
        return satw(v, w, true);
      }
      if (mn == "cls") {
        Value y = xor_(x, ashr(x, cst(w - 1, w)));
        return sub(ctlz(y), cst(1, w));
      }
      if (mn == "clz")
        return ctlz(x);
      return ctpop(x);
    });
  } else if (immForm) {
    // Shifts by an immediate.
    if (!(mn == "shl" || mn == "shr" || mn == "rshr" || mn == "sra" ||
          mn == "rsra" || mn == "sli" || mn == "sri" || mn == "qshl" ||
          mn == "qshlu"))
      return false;
    r = lane3([&](Value x, Value, Value c) -> Value {
      if (mn == "shl")
        return shl(x, cst(k, w));
      if (mn == "sli") {
        uint64_t keep = k ? ((k >= 64 ? 0 : (1ull << k)) - 1) : 0;
        return or_(shl(x, cst(k, w)), and_(c, cst(llvm::APInt(w, keep))));
      }
      if (mn == "sri") {
        if (k >= int64_t(w))
          return c;
        llvm::APInt ones = llvm::APInt::getAllOnes(w).lshr(unsigned(k));
        return or_(lshr(x, cst(k, w)), and_(c, cst(~ones)));
      }
      if (mn == "qshl" || mn == "qshlu") {
        Value wx = shl(ext(x, 2 * w, sgn), cst(k, 2 * w));
        return satw(wx, w, mn == "qshl" && sgn);
      }
      // shr / rshr / sra / rsra: 1 <= k <= w.
      unsigned W = 2 * w;
      Value wx = ext(x, W, sgn);
      if (mn == "rshr" || mn == "rsra")
        wx = add(wx, cst(llvm::APInt::getOneBitSet(W, unsigned(k) - 1)));
      wx = sgn ? ashr(wx, cst(k, W)) : lshr(wx, cst(k, W));
      Value s = trunc(w, wx);
      return mn.ends_with("sra") ? add(c, s) : s;
    });
  } else {
    // Three registers.
    r = lane3([&](Value x, Value y, Value c) -> Value {
      unsigned W = 2 * w;
      if (isF) {
        Value fx = ftz(x), fy = ftz(y);
        if (mn == "add") return dnan(fadd(fx, fy));
        if (mn == "sub") return dnan(fsub(fx, fy));
        if (mn == "mul") return dnan(fmul(fx, fy));
        if (mn == "mla") return dnan(fadd(ftz(c), dnan(fmul(fx, fy))));
        if (mn == "mls") return dnan(fsub(ftz(c), dnan(fmul(fx, fy))));
        if (mn == "fma") return dnan(fma(fx, fy, ftz(c)));
        if (mn == "fms") return dnan(fma(fneg(fx), fy, ftz(c)));
        if (mn == "abd") return fabs(dnan(fsub(fx, fy)));
        if (mn == "max") return fmaxmin(x, y, true);
        if (mn == "min") return fmaxmin(x, y, false);
        if (mn == "ceq") return mask(fcmp("oeq", fx, fy));
        if (mn == "cge") return mask(fcmp("oge", fx, fy));
        if (mn == "cgt") return mask(fcmp("ogt", fx, fy));
        if (mn == "acge") return mask(fcmp("oge", fabs(fx), fabs(fy)));
        if (mn == "acgt") return mask(fcmp("ogt", fabs(fx), fabs(fy)));
        if (mn == "recps" || mn == "rsqrts") {
          // 2 - x*y (or (3 - x*y) / 2), infinity * 0 giving 2 (1.5).
          bool rs = mn == "rsqrts";
          Value inf0 = or_(
              and_(eq(fabs(fx), cst(0x7f800000, 32)), eq(fabs(fy), cst(0, 32))),
              and_(eq(fabs(fy), cst(0x7f800000, 32)), eq(fabs(fx), cst(0, 32))));
          Value p = dnan(fmul(fx, fy));
          Value v = dnan(fsub(cst(rs ? 0x40400000 : 0x40000000, 32), p));
          if (rs)
            v = dnan(fmul(v, cst(0x3f000000, 32)));
          return select(inf0, cst(rs ? 0x3fc00000 : 0x40000000, 32), v);
        }
        fail("no semantics for vector float " + mn.str());
        return x;
      }
      if (mn == "add") return add(x, y);
      if (mn == "sub") return sub(x, y);
      if (mn == "mul")
        return m.t == 'p' ? pmul(x, y, 8) : mul(x, y);
      if (mn == "mla") return add(c, mul(x, y));
      if (mn == "mls") return sub(c, mul(x, y));
      if (mn == "qadd" || mn == "qsub") {
        Value wx = ext(x, W, sgn), wy = ext(y, W, sgn);
        return satw(mn == "qadd" ? add(wx, wy) : sub(wx, wy), w, sgn);
      }
      if (mn == "hadd" || mn == "hsub" || mn == "rhadd") {
        Value wx = ext(x, W, sgn), wy = ext(y, W, sgn);
        Value s = mn == "hsub" ? sub(wx, wy) : add(wx, wy);
        if (mn == "rhadd")
          s = add(s, cst(1, W));
        return trunc(w, ashr(s, cst(1, W)));
      }
      if (mn == "abd" || mn == "aba") {
        Value d = sub(ext(x, W, sgn), ext(y, W, sgn));
        Value ad = trunc(w, select(slt(d, cst(0, W)), sub(cst(0, W), d), d));
        return mn == "aba" ? add(c, ad) : ad;
      }
      if (mn == "max") return sgn ? smax(x, y) : umax(x, y);
      if (mn == "min") return sgn ? smin(x, y) : umin(x, y);
      if (mn == "ceq") return mask(eq(x, y));
      if (mn == "cge")
        return mask(xor_(sgn ? slt(x, y) : ult(x, y), cst(1, 1)));
      if (mn == "cgt") return mask(sgn ? slt(y, x) : ult(y, x));
      if (mn == "tst") return mask(ne(and_(x, y), cst(0, w)));
      if (mn == "shl") return regShift(x, y, false, false);
      if (mn == "rshl") return regShift(x, y, true, false);
      if (mn == "qshl") return regShift(x, y, false, true);
      if (mn == "qrshl") return regShift(x, y, true, true);
      if (mn == "qdmulh" || mn == "qrdmulh") {
        // (2xy [+ 2^(w-1)]) >> w, saturated (only min * min overflows).
        Value p = mul(sext(W, x), sext(W, y));
        if (mn == "qrdmulh")
          p = add(p, cst(llvm::APInt::getOneBitSet(W, w - 2)));
        return satw(ashr(p, cst(w - 1, W)), w, true);
      }
      fail("no semantics for vector " + mn.str());
      return x;
    });
  }
  setV(0, r);
  return done();
}
