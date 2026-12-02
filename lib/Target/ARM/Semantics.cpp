//===- Semantics.cpp - ARMv7 instruction semantics ------------------------===//
//
// Integer A32/T32 semantics on the MC operands. Operand roles come from the
// MC instruction descriptions (defs, the optional cc_out def that decides
// whether flags are set, the predicate operands), the operation from the
// opcode name. Registers are 32-bit values in 64-bit containers
// (zero-extended); reads of pc give the instruction address + 4 (T32) or
// + 8 (A32). A write to pc is a branch: a return when it is lr or popped
// from the stack, an indirect jump otherwise. Predicated instructions are
// wrapped in a conditional block by the front end (Lifter.cpp); these
// semantics only lift their unconditional effect. Branches handle their
// own condition. VFP/NEON: not yet.
//
//===----------------------------------------------------------------------===//

#include "Semantics.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::arm;
using FlagKind = mach::FlagKind;
using FlagOp = mach::FlagOp;

SmallVector<Value> MachineState::flatten() const {
  SmallVector<Value> out;
  out.append(r.begin(), r.end());
  out.append(flags.begin(), flags.end());
  out.append(d.begin(), d.end());
  out.push_back(tpidr);
  out.push_back(mem);
  return out;
}

MachineState MachineState::fromRange(ValueRange values) {
  MachineState s;
  unsigned i = 0;
  for (auto &v : s.r)
    v = values[i++];
  for (auto &v : s.flags)
    v = values[i++];
  for (auto &v : s.d)
    v = values[i++];
  s.tpidr = values[i++];
  s.mem = values[i];
  return s;
}

LogicalResult SemBuilder::finish() {
  if (!err.empty())
    return failure();
  state = next;
  if (pendingCall) {
    auto types = common::archInfo(common::Arch::ARM).types(b.getContext());
    auto call =
        mach::CallOp::create(b, loc, types, pendingCall, state.flatten());
    state = MachineState::fromRange(call.getResults());
  }
  return success();
}

namespace {

/// The operation an opcode name stands for ("t2ADDri" -> "ADD").
llvm::StringRef baseOp(llvm::StringRef name) {
  llvm::StringRef n = name;
  if (!n.consume_front("t2"))
    n.consume_front("t");
  static const char *const kOps[] = {
      "ADC", "ADD", "AND", "ASR", "BIC", "CMN", "CMP", "EOR", "LSL", "LSR",
      "MOV", "MVN", "ORN", "ORR", "ROR", "RSB", "RSC", "SBC", "SUB", "TEQ",
      "TST", "MUL", "MLA", "MLS", "NEG"};
  for (const char *op : kOps)
    if (n.starts_with(op))
      return op;
  return "";
}

} // namespace

bool SemBuilder::lift(uint64_t at, bool t, unsigned sz, const llvm::MCInst &mi,
                      Location l) {
  pc = at;
  thumb = t;
  size = sz;
  inst = &mi;
  loc = l;
  next = state;
  term = common::Terminator();
  pendingCall = Value();
  err.clear();
  if (getenv("KRAFTWERK_ARM_DUMP")) {
    llvm::errs() << dec.opcodeName(mi.getOpcode()) << " ["
                 << dec.print(mi, at, t) << "]:";
    for (unsigned i = 0; i < mi.getNumOperands(); ++i) {
      const llvm::MCOperand &o = mi.getOperand(i);
      if (o.isReg())
        llvm::errs() << " r:" << dec.regName(o.getReg());
      else if (o.isImm())
        llvm::errs() << " i:" << o.getImm();
      else
        llvm::errs() << " ?";
    }
    llvm::errs() << "\n";
  }

  const llvm::MCInstrDesc &desc = dec.desc(mi.getOpcode());
  llvm::StringRef name = dec.opcodeName(mi.getOpcode());
  unsigned nops = mi.getNumOperands();
  int predIdx = desc.findFirstPredOperandIdx();

  // --- Operand access --------------------------------------------------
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
  Value i32zero;
  auto c32 = [&](int64_t v) { return cst(int64_t(uint32_t(v)), 32); };
  auto pcValue = [&]() { return c32(int64_t(pc + (thumb ? 4 : 8))); };
  // Reads see this instruction's earlier writes (none in practice).
  auto readReg = [&](const RegRef &r) -> Value {
    switch (r.kind) {
    case RegRef::GPR: return slice(next.r[r.idx], 0, 32);
    case RegRef::PC: return pcValue();
    default:
      fail("register operand not supported here");
      return c32(0);
    }
  };
  auto R = [&](unsigned i) { return readReg(regOf(i)); };
  // A write to pc: return (lr, or popped from the stack) or indirect jump.
  auto writePC = [&](Value v, bool isReturn) {
    if (isReturn) {
      term.kind = common::Terminator::Return;
      return;
    }
    term.kind = common::Terminator::Jump;
    term.target = zext(64, and_(v, c32(~1)));
  };
  auto writeReg = [&](const RegRef &r, Value v, bool returnIfPC = false) {
    switch (r.kind) {
    case RegRef::GPR: next.r[r.idx] = zext(64, v); return;
    case RegRef::PC: writePC(v, returnIfPC); return;
    default: fail("register destination not supported");
    }
  };
  auto setR = [&](unsigned i, Value v) { writeReg(regOf(i), v); };

  // --- Flags -------------------------------------------------------------
  auto flag = [&](Flag f) { return next.flags[unsigned(f)]; };
  auto setFlag = [&](Flag f, Value v) { next.flags[unsigned(f)] = v; };
  auto nz = [&](Value v) {
    setFlag(Flag::N, slice(v, 31, 1));
    setFlag(Flag::Z, eq(v, c32(0)));
  };
  auto flagsOf = [&](FlagOp k, ArrayRef<Value> args) {
    auto f = [&](FlagKind fk) -> Value {
      return mach::FlagOpOp::create(b, loc, b.getI1Type(), fk, k, args);
    };
    setFlag(Flag::N, f(FlagKind::sf));
    setFlag(Flag::Z, f(FlagKind::zf));
    if (k == FlagOp::add || k == FlagOp::adc) {
      setFlag(Flag::C, f(FlagKind::cf));
    } else {
      setFlag(Flag::C, xor_(f(FlagKind::cf), cst(1, 1))); // C = !borrow
    }
    setFlag(Flag::V, f(FlagKind::of));
  };
  auto condition = [&](unsigned cc) -> Value {
    Value n = flag(Flag::N), z = flag(Flag::Z), c = flag(Flag::C),
          v = flag(Flag::V);
    Value one = cst(1, 1);
    Value r;
    switch (cc >> 1) {
    case 0: r = z; break;                                 // eq
    case 1: r = c; break;                                 // cs
    case 2: r = n; break;                                 // mi
    case 3: r = v; break;                                 // vs
    case 4: r = and_(c, xor_(z, one)); break;             // hi
    case 5: r = eq(n, v); break;                          // ge
    case 6: r = and_(xor_(z, one), eq(n, v)); break;      // gt
    default: return one;                                  // al
    }
    return (cc & 1) ? xor_(r, one) : r;
  };

  // cc_out: the optional def that is CPSR when the instruction sets flags.
  bool setsFlags = false;
  int ccIdx = -1;
  for (unsigned i = 0; i < desc.getNumOperands() && i < nops; ++i)
    if (desc.operands()[i].isOptionalDef()) {
      ccIdx = int(i);
      setsFlags = regOf(i).kind == RegRef::CPSR;
    }
  // Sources: the operands that are not defs, cc_out or predicate.
  SmallVector<unsigned, 6> src;
  for (unsigned i = desc.getNumDefs(); i < nops; ++i) {
    if (int(i) == ccIdx)
      continue;
    if (predIdx >= 0 && (int(i) == predIdx || int(i) == predIdx + 1))
      continue;
    src.push_back(i);
  }
  // Destination: the first def that is not cc_out.
  int dstIdx = desc.getNumDefs() > 0 ? (ccIdx == 0 ? 1 : 0) : -1;

  // Shifted register (so_reg: type in bits 0-2, amount above) with carry.
  auto shiftImm = [&](Value v, int64_t so, Value &carry) -> Value {
    unsigned type = so & 7, amt = unsigned(so >> 3);
    carry = flag(Flag::C);
    auto lastOut = [&](Value x, unsigned bit) { return slice(x, bit, 1); };
    switch (type) {
    case 0: // no shift
    case 2: // lsl
      if (amt == 0)
        return v;
      carry = lastOut(v, 32 - amt);
      return shl(v, c32(amt));
    case 3: // lsr
      if (amt == 0 || amt == 32) {
        carry = lastOut(v, 31);
        return c32(0);
      }
      carry = lastOut(v, amt - 1);
      return lshr(v, c32(amt));
    case 1: // asr
      if (amt == 0 || amt == 32) {
        carry = lastOut(v, 31);
        return ashr(v, c32(31));
      }
      carry = lastOut(v, amt - 1);
      return ashr(v, c32(amt));
    case 4: // ror
      if (amt == 0)
        return v;
      carry = lastOut(v, amt - 1);
      return ror(v, c32(amt));
    case 5: // rrx
      carry = lastOut(v, 0);
      return or_(lshr(v, c32(1)), shl(zext(32, flag(Flag::C)), c32(31)));
    }
    fail("unknown shift");
    return v;
  };

  // Shift by register: amount = Rs[7:0], type 1 asr, 2 lsl, 3 lsr, 4 ror;
  // a zero amount keeps the carry.
  auto shiftReg = [&](Value v, Value rs, unsigned type, Value &carry) -> Value {
    Value amt = and_(rs, c32(0xff));
    Value zero = eq(amt, c32(0));
    Value a31 = and_(amt, c32(31));
    auto bitAt = [&](Value k) { return trunc(1, lshr(v, and_(k, c32(31)))); };
    Value c0 = flag(Flag::C), r, c;
    switch (type) {
    case 2: {
      Value le32 = ult(amt, c32(33));
      r = select(ult(amt, c32(32)), shl(v, a31), c32(0));
      c = select(le32, bitAt(sub(c32(32), amt)), cst(0, 1));
      break;
    }
    case 3: {
      Value le32 = ult(amt, c32(33));
      r = select(ult(amt, c32(32)), lshr(v, a31), c32(0));
      c = select(le32, bitAt(sub(amt, c32(1))), cst(0, 1));
      break;
    }
    case 1: {
      Value lt32 = ult(amt, c32(32));
      r = ashr(v, select(lt32, amt, c32(31)));
      c = select(lt32, bitAt(sub(amt, c32(1))), slice(v, 31, 1));
      break;
    }
    default:
      r = ror(v, a31);
      c = bitAt(sub(amt, c32(1)));
      break;
    }
    carry = select(zero, c0, c);
    return r;
  };

  // --- Memory ------------------------------------------------------------
  auto addr64 = [&](Value a32) { return zext(64, a32); };
  auto loadW = [&](unsigned w, bool sign, Value a32) -> Value {
    Value v = load(w, addr64(a32));
    if (w == 32)
      return v;
    return sign ? sext(32, v) : zext(32, v);
  };
  auto storeW = [&](unsigned w, Value a32, Value v32) {
    store(addr64(a32), w == 32 ? v32 : trunc(w, v32));
  };

  // --- Instructions ------------------------------------------------------
  llvm::StringRef bop = baseOp(name);
  auto hasName = [&](std::initializer_list<llvm::StringRef> ns) {
    for (llvm::StringRef n : ns)
      if (name == n)
        return true;
    return false;
  };

  // Hints, barriers, IT (the decoder applied its predicates).
  if (hasName({"t2IT", "tHINT", "t2HINT", "HINT", "t2DMB", "DMB", "t2DSB",
               "DSB", "t2ISB", "ISB", "t2CLREX", "CLREX", "tCPS", "t2PLDi12",
               "t2PLDi8", "PLDi12", "t2PLDs", "PLDrs"}))
    return true;

  // Branches.
  if (hasName({"tB", "t2B", "B", "tBcc", "t2Bcc", "Bcc"})) {
    auto tgt = dec.branchTarget(mi, pc, thumb, size);
    if (!tgt) {
      fail("branch without a target");
      return true;
    }
    Value target = cst(int64_t(*tgt), 64);
    unsigned cc = predIdx >= 0 ? unsigned(imm(unsigned(predIdx))) : 14;
    if (name == "tBcc" || name == "t2Bcc" || name == "Bcc") {
      // The condition is the predicate operand (or operand 1 for tBcc).
      cc = name == "tBcc" || name == "t2Bcc" ? unsigned(imm(1)) : cc;
    }
    if (cc == 14) {
      term.kind = common::Terminator::Jump;
      term.target = target;
    } else {
      term.kind = common::Terminator::Branch;
      term.cond = condition(cc);
      term.target = target;
    }
    return true;
  }
  if (hasName({"tCBZ", "tCBNZ"})) {
    auto tgt = dec.branchTarget(mi, pc, thumb, size);
    Value z = eq(R(0), c32(0));
    term.kind = common::Terminator::Branch;
    term.cond = name == "tCBZ" ? z : xor_(z, cst(1, 1));
    term.target = cst(int64_t(tgt.value_or(0)), 64);
    return true;
  }
  if (hasName({"tBL", "BL", "tBLXi", "BLXi", "BL_pred"})) {
    auto tgt = dec.branchTarget(mi, pc, thumb, size);
    next.r[kLr] = zext(64, c32(int64_t((pc + size) | (thumb ? 1 : 0))));
    pendingCall = cst(int64_t(tgt.value_or(0)), 64);
    return true;
  }
  if (hasName({"tBLXr", "BLX", "BLX_pred"})) {
    Value t = R(src.back());
    next.r[kLr] = zext(64, c32(int64_t((pc + size) | (thumb ? 1 : 0))));
    pendingCall = zext(64, and_(t, c32(~1)));
    return true;
  }
  if (hasName({"tBX", "BX", "tBX_RET", "BX_RET", "MOVPCLR", "tBXNS"})) {
    RegRef r = name == "tBX_RET" || name == "BX_RET" || name == "MOVPCLR"
                   ? RegRef{RegRef::GPR, kLr}
                   : regOf(0);
    writePC(readReg(r), r.kind == RegRef::GPR && r.idx == kLr);
    return true;
  }
  if (hasName({"t2TBB", "t2TBH"})) {
    // Offsets (bytes / halfwords) after the instruction, times two.
    Value base = c32(int64_t(pc + 4));
    Value idx = R(1);
    Value off = name == "t2TBB"
                    ? loadW(8, false, add(base, idx))
                    : loadW(16, false, add(base, shl(idx, c32(1))));
    writePC(add(base, shl(off, c32(1))), false);
    return true;
  }

  // Push / pop / load and store multiple.
  auto regList = [&](unsigned from) {
    SmallVector<RegRef, 16> l;
    for (unsigned i = from; i < nops; ++i)
      if (op(i).isReg())
        l.push_back(regOf(i));
    return l;
  };
  auto loadMultiple = [&](Value base, ArrayRef<RegRef> regs, bool fromSP) {
    for (unsigned k = 0; k < regs.size(); ++k) {
      Value v = loadW(32, false, add(base, c32(4 * k)));
      writeReg(regs[k], v, /*returnIfPC=*/fromSP);
    }
  };
  auto storeMultiple = [&](Value base, ArrayRef<RegRef> regs) {
    for (unsigned k = 0; k < regs.size(); ++k)
      storeW(32, add(base, c32(4 * k)), readReg(regs[k]));
  };
  if (name == "tPUSH" || name == "t2STMDB_UPD" || name == "STMDB_UPD") {
    unsigned from = name == "tPUSH" ? unsigned(predIdx + 2) : unsigned(predIdx + 2);
    RegRef baseR = name == "tPUSH" ? RegRef{RegRef::GPR, kSp} : regOf(1);
    auto regs = regList(from);
    Value base = sub(readReg(baseR), c32(4 * regs.size()));
    storeMultiple(base, regs);
    writeReg(baseR, base);
    return true;
  }
  if (name == "tPOP" || name == "t2LDMIA_UPD" || name == "LDMIA_UPD" ||
      name == "t2LDMIA_RET" || name == "LDMIA_RET" || name == "tPOP_RET") {
    bool pop = name.starts_with("tPOP");
    RegRef baseR = pop ? RegRef{RegRef::GPR, kSp} : regOf(1);
    auto regs = regList(unsigned(predIdx + 2));
    Value base = readReg(baseR);
    bool fromSP = baseR.kind == RegRef::GPR && baseR.idx == kSp;
    // The base is written back first: a popped pc returns with sp updated.
    writeReg(baseR, add(base, c32(4 * regs.size())));
    loadMultiple(base, regs, fromSP);
    return true;
  }
  if (hasName({"t2LDMIA", "LDMIA", "tLDMIA", "t2STMIA", "STMIA", "tSTMIA_UPD",
               "t2STMIA_UPD", "STMIA_UPD", "t2LDMDB", "t2STMDB"})) {
    bool isLoad = name.contains("LDM");
    bool wb = name.ends_with("_UPD");
    // tLDMIA writes the base back unless it is in the list.
    if (name == "tLDMIA") {
      RegRef b0 = regOf(0);
      wb = llvm::none_of(regList(unsigned(predIdx + 2)), [&](const RegRef &r) {
        return r.kind == b0.kind && r.idx == b0.idx;
      });
      if (wb) {
        auto regs = regList(unsigned(predIdx + 2));
        Value v0 = readReg(b0);
        writeReg(b0, add(v0, c32(4 * regs.size())));
        loadMultiple(v0, regs, false);
        return true;
      }
    }
    bool db = name.contains("DB");
    RegRef baseR = regOf(wb && name != "tSTMIA_UPD" ? 1 : 0);
    unsigned listFrom = unsigned(predIdx + 2);
    auto regs = regList(listFrom);
    Value b0 = readReg(baseR);
    Value base = db ? sub(b0, c32(4 * regs.size())) : b0;
    if (isLoad)
      loadMultiple(base, regs, false);
    else
      storeMultiple(base, regs);
    if (wb)
      writeReg(baseR, db ? base : add(b0, c32(4 * regs.size())));
    return true;
  }

  // A32 loads and stores (addressing modes 2 and 3 pack the offset).
  if (!thumb) {
    llvm::StringRef n = name;
    bool isLoad = n.starts_with("LDR"), isStore = n.starts_with("STR");
    if ((isLoad || isStore) && !n.contains("EX") && !n.contains("pci") &&
        !n.ends_with("lit")) {
      llvm::StringRef rest = n.drop_front(3);
      unsigned w = 32;
      bool sign = false, dual = false, am3 = false;
      if (rest.consume_front("SB")) { w = 8; sign = true; am3 = true; }
      else if (rest.consume_front("SH")) { w = 16; sign = true; am3 = true; }
      else if (rest.consume_front("H")) { w = 16; am3 = true; }
      else if (rest.consume_front("D")) { dual = true; am3 = true; }
      else if (rest.consume_front("B")) w = 8;
      bool pre = rest.contains("_PRE"), post = rest.contains("_POST");
      bool i12 = rest == "i12";
      // Unprivileged am3 forms (LDRHTi, LDRSBTr, STRHTi, ...): post-indexed,
      // Rt Rn_wb Rn then imm8 | add << 8, or Rm and an add flag.
      if (rest == "Ti" || rest == "Tr") {
        unsigned rt = isStore ? 1 : 0, rn = 2;
        Value base = R(rn), offset;
        if (rest == "Ti") {
          int64_t v = imm(3);
          offset = c32((v >> 8) & 1 ? (v & 0xff) : -(v & 0xff));
        } else {
          offset = imm(4) ? R(3) : sub(c32(0), R(3));
        }
        if (isLoad) {
          Value v = loadW(w, sign, base);
          writeReg(regOf(rn), add(base, offset));
          writeReg(regOf(rt), v);
        } else {
          storeW(w, base, R(rt));
          writeReg(regOf(rn), add(base, offset));
        }
        return true;
      }
      // Operands: Rt [Rt2] [Rn_wb] Rn (imm12 | Rm am2/am3 opc); stores with
      // writeback put Rn_wb first.
      unsigned k = 0, rt, rt2 = 0, rn;
      if (isStore && (pre || post)) {
        k = 1; // Rn_wb
        rt = k++;
        if (dual)
          rt2 = k++;
        rn = k++;
      } else {
        rt = k++;
        if (dual)
          rt2 = k++;
        if (pre || post)
          ++k;
        rn = k++;
      }
      Value base = R(rn);
      Value offset;
      if (i12) {
        offset = c32(imm(k));
      } else if (am3) {
        // Rm (or no register) and opc: imm8 | sub << 8.
        int64_t opc = imm(k + 1);
        bool subtract = (opc >> 8) & 1;
        Value o = regOf(k).kind == RegRef::GPR ? R(k) : c32(opc & 0xff);
        offset = subtract ? sub(c32(0), o) : o;
      } else if (rest.ends_with("_IMM") && !op(k).isReg()) {
        // LDR_PRE_IMM etc.: a signed offset.
        offset = c32(imm(k));
      } else {
        // Rm (or no register) and am2 opc: imm12/shift amount | sub << 12 |
        // shift type << 13.
        int64_t opc = imm(k + 1);
        bool subtract = (opc >> 12) & 1;
        Value o;
        if (regOf(k).kind == RegRef::GPR) {
          unsigned amt = unsigned(opc & 0xfff) & 31;
          unsigned type = unsigned(opc >> 13) & 7;
          Value carry;
          o = shiftImm(R(k), int64_t(type ? type : 2) | (int64_t(amt) << 3),
                       carry);
        } else {
          o = c32(opc & 0xfff);
        }
        offset = subtract ? sub(c32(0), o) : o;
      }
      Value a = post ? base : add(base, offset);
      bool fromSP = regOf(rn).kind == RegRef::GPR && regOf(rn).idx == kSp && post;
      if (isLoad) {
        Value v = loadW(dual ? 32 : w, sign, a);
        Value v2 = dual ? loadW(32, false, add(a, c32(4))) : Value();
        if (pre || post)
          writeReg(regOf(rn), post ? add(base, offset) : a);
        writeReg(regOf(rt), v, fromSP);
        if (dual)
          setR(rt2, v2);
      } else {
        storeW(dual ? 32 : w, a, R(rt));
        if (dual)
          storeW(32, add(a, c32(4)), R(rt2));
        if (pre || post)
          writeReg(regOf(rn), post ? add(base, offset) : a);
      }
      return true;
    }
  }

  // Loads and stores.
  {
    llvm::StringRef n = name;
    bool t2 = n.consume_front("t2");
    if (!t2)
      n.consume_front("t");
    bool isLoad = n.starts_with("LDR"), isStore = n.starts_with("STR");
    if ((isLoad || isStore) && !n.starts_with("LDREX") &&
        !n.starts_with("STREX")) {
      llvm::StringRef rest = n.drop_front(3);
      unsigned w = 32;
      bool sign = false, dual = false;
      if (rest.consume_front("SB")) { w = 8; sign = true; }
      else if (rest.consume_front("SH")) { w = 16; sign = true; }
      else if (rest.consume_front("B")) w = 8;
      else if (rest.consume_front("H")) w = 16;
      else if (rest.consume_front("D")) dual = true;
      llvm::StringRef form = rest;
      bool pre = form.starts_with("_PRE"), post = form.starts_with("_POST");
      // Operands: (Rt[, Rt2]) [Rn_wb] Rn (imm | Rm [shift]).
      unsigned i = 0;
      unsigned rt = 0, rt2 = 0, rn = 0;
      if (isStore && (pre || post)) {
        // t2STR_PRE: Rn_wb, Rt, [Rt2,] Rn, imm.
        rt = 1;
        i = 2;
        if (dual)
          rt2 = i++;
        rn = i++;
      } else {
        rt = 0;
        i = 1;
        if (dual)
          rt2 = i++;
        if (pre || post)
          ++i; // Rn_wb
        rn = i++;
      }
      Value base;
      Value offset = c32(0);
      int64_t scale = 1;
      if (!t2 && (form == "i" || form == "spi"))
        scale = w == 32 ? 4 : w == 16 ? 2 : 1;
      if (form == "pci" || form == "pci_s") {
        // Literal: Align(pc, 4) + imm (t2 forms carry the sign).
        base = c32(int64_t((pc + (thumb ? 4 : 8)) & ~3ull));
        // #-0 is INT32_MIN in MC.
        offset = c32(imm(1) == INT32_MIN ? 0 : imm(1));
      } else if (form == "spi") {
        base = R(rn);
        offset = c32(imm(i) * scale);
      } else if (op(i).isImm() && !op(i + 1).isReg()) {
        base = R(rn);
        offset = c32(imm(i) == INT32_MIN ? 0 : imm(i) * scale);
      } else if (op(i).isReg()) {
        base = R(rn);
        Value m = R(i);
        // t2 register offset: lsl amount follows.
        if (t2 && op(i + 1).isImm())
          m = shl(m, c32(imm(i + 1)));
        offset = m;
      } else {
        base = R(rn);
      }
      if (dual) {
        // ldrd/strd: imm8 * 4 already in bytes in MC (signed).
        offset = c32(imm(i));
      }
      Value a = post ? base : add(base, offset);
      if (isLoad) {
        if (dual) {
          Value lo = loadW(32, false, a), hi = loadW(32, false, add(a, c32(4)));
          if (pre || post)
            writeReg(regOf(rn), post ? add(base, offset) : a);
          setR(rt, lo);
          setR(rt2, hi);
        } else {
          Value v = loadW(w, sign, a);
          bool fromSP = regOf(rn).kind == RegRef::GPR && regOf(rn).idx == kSp &&
                        post;
          if (pre || post)
            writeReg(regOf(rn), post ? add(base, offset) : a);
          writeReg(regOf(rt), v, fromSP);
        }
      } else {
        if (dual) {
          storeW(32, a, R(rt));
          storeW(32, add(a, c32(4)), R(rt2));
        } else {
          storeW(w, a, R(rt));
        }
        if (pre || post)
          writeReg(regOf(rn), post ? add(base, offset) : a);
      }
      return true;
    }
    // Exclusive monitor: single-threaded, the store always succeeds.
    if (n.starts_with("LDREX") || n.starts_with("STREX")) {
      unsigned w = n.ends_with("B") ? 8 : n.ends_with("H") ? 16 : 32;
      bool dual = n.ends_with("D");
      // Only the T32 word forms take an offset (imm8, in words).
      bool word = t2 && (n == "LDREX" || n == "STREX");
      if (n.starts_with("LDREX")) {
        Value a = R(dual ? 2 : 1);
        if (word)
          a = add(a, c32(imm(2) * 4));
        setR(0, loadW(dual ? 32 : w, false, a));
        if (dual)
          setR(1, loadW(32, false, add(a, c32(4))));
      } else {
        Value a = R(dual ? 3 : 2);
        if (word)
          a = add(a, c32(imm(3) * 4));
        storeW(dual ? 32 : w, a, R(1));
        if (dual)
          storeW(32, add(a, c32(4)), R(2));
        setR(0, c32(0));
      }
      return true;
    }
  }

  // pc-relative address.
  if (hasName({"tADR", "t2ADR", "ADR"})) {
    int64_t k = name == "tADR" ? imm(1) * 4 : imm(1);
    setR(0, c32(int64_t(((pc + (thumb ? 4 : 8)) & ~3ull) + uint64_t(k))));
    return true;
  }

  // Extends, bit operations, multiplies, division.
  if (hasName({"tUXTB", "tUXTH", "tSXTB", "tSXTH", "t2UXTB", "t2UXTH",
               "t2SXTB", "t2SXTH", "UXTB", "UXTH", "SXTB", "SXTH"})) {
    Value v = R(1);
    // t2 and A32 forms rotate (in bytes); the T1 forms have no rotation.
    if (!name.starts_with("tUXT") && !name.starts_with("tSXT") && imm(2))
      v = ror(v, c32(imm(2) * 8));
    bool s = name.contains("SXT");
    unsigned w = name.ends_with("B") ? 8 : 16;
    Value t = trunc(w, v);
    setR(0, s ? sext(32, t) : zext(32, t));
    return true;
  }
  if (hasName({"t2UXTAB", "t2UXTAH", "t2SXTAB", "t2SXTAH"})) {
    Value v = R(2);
    if (imm(3))
      v = ror(v, c32(imm(3) * 8));
    unsigned w = name.ends_with("B") ? 8 : 16;
    Value t = trunc(w, v);
    setR(0, add(R(1), name.contains("SXT") ? sext(32, t) : zext(32, t)));
    return true;
  }
  if (hasName({"t2CLZ", "CLZ"})) {
    setR(0, ctlz(R(1)));
    return true;
  }
  if (hasName({"t2REV", "tREV", "REV"})) {
    setR(0, bswap(R(1)));
    return true;
  }
  if (hasName({"t2REV16", "tREV16"})) {
    Value v = R(1);
    setR(0, or_(and_(lshr(v, c32(8)), c32(0x00ff00ff)),
                and_(shl(v, c32(8)), c32(int64_t(0xff00ff00u)))));
    return true;
  }
  if (hasName({"t2UBFX", "t2SBFX", "UBFX", "SBFX"})) {
    unsigned lsb = unsigned(imm(2)), width = unsigned(imm(3)) + 1; // width - 1 in MC
    Value v = R(1);
    Value f = slice(v, lsb, std::min(width, 32 - lsb));
    setR(0, name.contains("SBFX") ? sext(32, f) : zext(32, f));
    return true;
  }
  if (hasName({"t2BFC", "BFC"})) {
    // Operand 2: the mask of the bits kept (inverted field).
    uint32_t keep = uint32_t(imm(2));
    setR(0, and_(R(1), c32(keep)));
    return true;
  }
  if (hasName({"t2BFI", "BFI"})) {
    // Rd, Rd(tied), Rn, mask of the bits kept.
    uint32_t keep = uint32_t(imm(3));
    uint32_t field = ~keep;
    unsigned lsb = field ? unsigned(__builtin_ctz(field)) : 0;
    Value ins = and_(shl(R(2), c32(lsb)), c32(field));
    setR(0, or_(and_(R(1), c32(keep)), ins));
    return true;
  }
  if (hasName({"t2MUL", "MUL", "tMUL"})) {
    Value p = name == "tMUL" ? mul(R(src[0]), R(src[1]))
                             : mul(R(src[0]), R(src[1]));
    if (setsFlags)
      nz(p);
    setR(unsigned(dstIdx), p);
    return true;
  }
  if (hasName({"t2MLA", "MLA", "t2MLS", "MLS"})) {
    Value p = mul(R(1), R(2));
    Value r = name.contains("MLS") ? sub(R(3), p) : add(R(3), p);
    if (setsFlags)
      nz(r);
    setR(0, r);
    return true;
  }
  if (hasName({"t2UMULL", "UMULL", "t2SMULL", "SMULL", "t2UMLAL", "UMLAL",
               "t2SMLAL", "SMLAL"})) {
    bool s = name.contains("SM");
    bool acc = name.contains("LAL");
    // RdLo RdHi Rn Rm [RdLo_in RdHi_in].
    Value a = s ? sext(64, R(2)) : zext(64, R(2));
    Value c = s ? sext(64, R(3)) : zext(64, R(3));
    Value p = mul(a, c);
    if (acc)
      p = add(p, or_(shl(zext(64, R(5)), cst(32, 64)), zext(64, R(4))));
    if (setsFlags) {
      setFlag(Flag::N, slice(p, 63, 1));
      setFlag(Flag::Z, eq(p, cst(0, 64)));
    }
    setR(0, trunc(32, p));
    setR(1, trunc(32, lshr(p, cst(32, 64))));
    return true;
  }
  if (hasName({"t2SDIV", "t2UDIV", "SDIV", "UDIV"})) {
    Value n0 = R(1), d0 = R(2);
    Value isZero = eq(d0, c32(0));
    Value safe = select(isZero, c32(1), d0);
    Value q;
    if (name.contains("SDIV")) {
      // INT_MIN / -1 = INT_MIN; x / 0 = 0.
      Value ovf = and_(eq(n0, c32(int64_t(0x80000000u))), eq(d0, c32(-1)));
      Value safe2 = select(ovf, c32(1), safe);
      q = select(ovf, n0, sdiv(n0, safe2));
    } else {
      q = udiv(n0, safe);
    }
    setR(0, select(isZero, c32(0), q));
    return true;
  }

  // Data processing.
  if (!bop.empty()) {
    // The two inputs: Rn and the second operand (register, shifted
    // register or immediate); unary forms (MOV, MVN) have one.
    bool unary = bop == "MOV" || bop == "MVN" || bop == "NEG";
    bool compare = bop == "CMP" || bop == "CMN" || bop == "TST" || bop == "TEQ";
    bool shiftOp = bop == "LSL" || bop == "LSR" || bop == "ASR" || bop == "ROR";
    // Thumb special forms with sp and scaled immediates.
    if (name == "tADDrSPi") { // add Rd, sp, #imm*4
      setR(0, add(R(1), c32(imm(2) * 4)));
      return true;
    }
    if (name == "tADDspi" || name == "tSUBspi") {
      Value v = R(1);
      Value k = c32(imm(2) * 4);
      setR(0, name == "tADDspi" ? add(v, k) : sub(v, k));
      return true;
    }
    if (name == "t2MOVi16" || name == "MOVi16") {
      setR(0, c32(imm(1) & 0xffff));
      return true;
    }
    if (name == "t2MOVTi16" || name == "MOVTi16") {
      setR(0, or_(and_(R(1), c32(0xffff)), c32((imm(2) & 0xffff) << 16)));
      return true;
    }
    if (name == "tMOVSr") { // movs Rd, Rm (sets N, Z)
      Value v = R(1);
      nz(v);
      setR(0, v);
      return true;
    }
    Value carry = flag(Flag::C); // shifter carry-out
    auto operand2 = [&](unsigned at) -> Value {
      if (at >= src.size())
        return c32(0);
      unsigned k = src[at];
      if (op(k).isImm()) {
        int64_t v = imm(k);
        // A32 modified immediates stay encoded (8 bits rotated right by
        // twice the top 4 bits); the carry is bit 31 when rotated.
        if (!thumb && (name.ends_with("ri") || name == "MOVi" || name == "MVNi")) {
          uint32_t i8 = uint32_t(v) & 0xff, rot = 2 * ((uint32_t(v) >> 8) & 15);
          uint32_t x = rot ? (i8 >> rot) | (i8 << (32 - rot)) : i8;
          if (rot)
            carry = cst(int64_t(x >> 31), 1);
          return c32(x);
        }
        // T32 modified immediates arrive decoded: the carry is bit 31 for
        // the rotated forms (all but 00XY, 00XY00XY, XY00XY00, XYXYXYXY).
        if (name.starts_with("t2") &&
            (name.ends_with("ri") || name == "t2MOVi" || name == "t2MVNi")) {
          uint32_t x = uint32_t(v), b0 = x & 0xff, b1 = (x >> 8) & 0xff;
          bool plain = x == b0 || x == (b0 | b0 << 16) ||
                       x == (b1 << 8 | b1 << 24) || x == b0 * 0x01010101u;
          if (!plain)
            carry = cst(int64_t(x >> 31), 1);
        }
        return c32(v);
      }
      Value v = R(k);
      // Shift by register (A32 "rsr"/"sr"): Rm, Rs, shift type.
      if (at + 2 < src.size() && (name.ends_with("rsr") || name.ends_with("sr")) &&
          op(src[at + 1]).isReg()) {
        unsigned type = unsigned(imm(src[at + 2])) & 7;
        return shiftReg(v, R(src[at + 1]), type, carry);
      }
      if (at + 1 < src.size() && op(src[at + 1]).isImm() &&
          (name.ends_with("rs") || name.ends_with("rsi") ||
           name.ends_with("si") || name == "t2MVNs"))
        v = shiftImm(v, imm(src[at + 1]), carry);
      return v;
    };
    Value a, bv;
    if (unary) {
      a = operand2(0);
    } else if (shiftOp) {
      Value v = R(src[0]);
      if (op(src[1]).isImm()) {
        int64_t amt = imm(src[1]);
        unsigned type = bop == "LSL" ? 2 : bop == "LSR" ? 3 : bop == "ASR" ? 1 : 4;
        a = shiftImm(v, int64_t(type) | (amt << 3), carry);
      } else {
        unsigned type = bop == "LSL" ? 2 : bop == "LSR" ? 3 : bop == "ASR" ? 1 : 4;
        a = shiftReg(v, R(src[1]), type, carry);
      }
      if (setsFlags) {
        nz(a);
        setFlag(Flag::C, carry);
      }
      setR(unsigned(dstIdx), a);
      return true;
    } else {
      a = R(src[0]);
      bv = operand2(1);
    }
    Value cin = flag(Flag::C);
    Value r;
    FlagOp fk = FlagOp::logic;
    bool arith = false;
    if (bop == "ADD" || bop == "CMN") { r = add(a, bv); fk = FlagOp::add; arith = true; }
    else if (bop == "SUB" || bop == "CMP") { r = sub(a, bv); fk = FlagOp::sub; arith = true; }
    else if (bop == "RSB") { std::swap(a, bv); if (!bv) bv = c32(0); r = sub(a, bv); fk = FlagOp::sub; arith = true; }
    else if (bop == "NEG") { bv = a; a = c32(0); r = sub(a, bv); fk = FlagOp::sub; arith = true; }
    else if (bop == "ADC") { r = add(add(a, bv), zext(32, cin)); fk = FlagOp::adc; arith = true; }
    else if (bop == "SBC") { r = sub(sub(a, bv), zext(32, xor_(cin, cst(1, 1)))); fk = FlagOp::sbb; arith = true; }
    else if (bop == "AND" || bop == "TST") r = and_(a, bv);
    else if (bop == "ORR") r = or_(a, bv);
    else if (bop == "EOR" || bop == "TEQ") r = xor_(a, bv);
    else if (bop == "BIC") r = and_(a, not_(bv));
    else if (bop == "ORN") r = or_(a, not_(bv));
    else if (bop == "MOV") r = a;
    else if (bop == "MVN") r = not_(a);
    else {
      fail("no semantics for " + name.str());
      return true;
    }
    if (setsFlags || compare) {
      if (arith) {
        if (fk == FlagOp::adc)
          flagsOf(fk, {a, bv, cin});
        else if (fk == FlagOp::sbb)
          flagsOf(fk, {a, bv, xor_(cin, cst(1, 1))});
        else
          flagsOf(fk, {a, bv});
      } else {
        nz(r);
        setFlag(Flag::C, carry);
      }
    }
    if (!compare && dstIdx >= 0) {
      RegRef d = regOf(unsigned(dstIdx));
      // mov pc, lr returns; other writes to pc jump.
      bool ret = d.kind == RegRef::PC && bop == "MOV" &&
                 regOf(src[0]).kind == RegRef::GPR && regOf(src[0]).idx == kLr;
      writeReg(d, r, ret);
    }
    return true;
  }

  (void)i32zero;
  return false;
}
