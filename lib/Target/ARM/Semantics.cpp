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
               "t2PLDi8", "PLDi12", "t2PLDs", "PLDrs", "t2PLDWi12", "t2PLDWi8",
               "t2PLDWs", "t2PLDpci", "t2PLIi12", "t2PLIi8", "t2PLIpci",
               "t2PLIs", "PLDWi12", "PLDWrs", "PLIi12", "PLIrs"}))
    return true;
  // Traps: the front end ends the block (InsnInfo::Flow::Trap).
  if (hasName({"tBKPT", "BKPT", "UDF", "t2UDF", "tUDF", "tTRAP", "TRAP",
               "t__brkdiv0"}))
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
               "t2STMIA_UPD", "STMIA_UPD", "t2LDMDB", "t2STMDB", "t2LDMDB_UPD",
               "LDMDA", "LDMDA_UPD", "LDMDB", "LDMDB_UPD", "LDMIB", "LDMIB_UPD",
               "STMDA", "STMDA_UPD", "STMDB", "STMIB", "STMIB_UPD"})) {
    // IA/IB/DA/DB: the lowest address is Rn, Rn+4, Rn-4n+4, Rn-4n.
    bool ib = name.contains("IB"), da = name.contains("DA");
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
    unsigned n4 = 4 * unsigned(regs.size());
    Value base = db   ? sub(b0, c32(n4))
                 : da ? sub(b0, c32(int64_t(n4) - 4))
                 : ib ? add(b0, c32(4))
                      : b0;
    Value wbv = (db || da) ? sub(b0, c32(n4)) : add(b0, c32(n4));
    bool fromSP = baseR.kind == RegRef::GPR && baseR.idx == kSp;
    if (isLoad) {
      if (wb)
        writeReg(baseR, wbv);
      loadMultiple(base, regs, fromSP);
    } else {
      storeMultiple(base, regs);
      if (wb)
        writeReg(baseR, wbv);
    }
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
    if (!t2 && (n == "LDREXD" || n == "STREXD")) {
      bool ld = n == "LDREXD";
      unsigned pr = ld ? 0 : 1;
      // GPRPair "R6_R7": its first register and the next.
      unsigned lo = 0;
      llvm::StringRef rn = dec.regName(op(pr).getReg());
      rn.drop_front(1).take_while([](char c) { return isdigit(c); })
          .getAsInteger(10, lo);
      RegRef rlo{RegRef::GPR, lo}, rhi{RegRef::GPR, lo + 1};
      Value a = R(pr + 1);
      if (ld) {
        Value v0 = loadW(32, false, a), v1 = loadW(32, false, add(a, c32(4)));
        writeReg(rlo, v0);
        writeReg(rhi, v1);
      } else {
        storeW(32, a, readReg(rlo));
        storeW(32, add(a, c32(4)), readReg(rhi));
        setR(0, c32(0));
      }
      return true;
    }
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

  // --- VFP ----------------------------------------------------------------
  // s2n and s2n+1 are the low and high halves of dn; qn is d2n+1:d2n.
  auto readV = [&](const RegRef &r) -> Value {
    switch (r.kind) {
    case RegRef::D: return next.d[r.idx];
    case RegRef::S: return slice(next.d[r.idx >> 1], 32 * (r.idx & 1), 32);
    case RegRef::Q: return concat(next.d[2 * r.idx + 1], next.d[2 * r.idx]);
    default:
      fail("not a VFP/NEON register");
      return cst(0, 64);
    }
  };
  auto writeV = [&](const RegRef &r, Value v) {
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
  };
  auto V = [&](unsigned i) { return readV(regOf(i)); };
  auto setV = [&](unsigned i, Value v) { writeV(regOf(i), v); };
  auto isV = [&](unsigned i) {
    RegRef r = regOf(i);
    return r.kind == RegRef::D || r.kind == RegRef::S || r.kind == RegRef::Q;
  };
  // VFPExpandImm of an 8-bit immediate at width w.
  auto vfpImm = [&](uint64_t imm8, unsigned w) {
    unsigned e = w == 64 ? 11 : w == 32 ? 8 : 5, f = w - e - 1;
    uint64_t sign = (imm8 >> 7) & 1, b6 = (imm8 >> 6) & 1;
    uint64_t exp = ((b6 ^ 1) << (e - 1)) |
                   ((b6 ? ((1ull << (e - 3)) - 1) : 0) << 2) | ((imm8 >> 4) & 3);
    uint64_t frac = (imm8 & 15) << (f - 4);
    return cst(llvm::APInt(w, (sign << (w - 1)) | (exp << f) | frac));
  };
  auto setFpFlags = [&](Value a, Value c) { // vcmp: as AArch64 fcmp
    setFlag(Flag::FPN, fcmp("olt", a, c));
    setFlag(Flag::FPZ, fcmp("oeq", a, c));
    setFlag(Flag::FPC, fcmp("uge", a, c));
    setFlag(Flag::FPV, fcmp("uno", a, c));
  };
  {
    llvm::StringRef v = name;
    // Scalar arithmetic: <OP>D / <OP>S on whole registers.
    if (v.size() > 2 && v.starts_with("V") && (v.ends_with("D") || v.ends_with("S")) &&
        nops >= 2 && isV(0)) {
      llvm::StringRef opn = v.drop_front(1).drop_back(1);
      auto fop = [&]() -> int {
        static const char *const ops[] = {"ADD", "SUB", "MUL", "DIV", "NMUL",
                                          "MLA", "MLS", "NMLA", "NMLS", "FMA",
                                          "FMS", "FNMA", "FNMS", "NEG", "ABS",
                                          "SQRT", "MOV"};
        for (unsigned k = 0; k < std::size(ops); ++k)
          if (opn == ops[k])
            return int(k);
        return -1;
      }();
      if (fop >= 0) {
        Value r;
        switch (fop) {
        case 0: r = fadd(V(1), V(2)); break;
        case 1: r = fsub(V(1), V(2)); break;
        case 2: r = fmul(V(1), V(2)); break;
        case 3: r = fdiv(V(1), V(2)); break;
        case 4: r = fneg(fmul(V(1), V(2))); break;
        // Rd, Rd(tied), Rn, Rm: the product is rounded, then added.
        case 5: r = fadd(V(1), fmul(V(2), V(3))); break;
        case 6: r = fadd(V(1), fneg(fmul(V(2), V(3)))); break;
        case 7: r = fadd(fneg(V(1)), fneg(fmul(V(2), V(3)))); break;
        case 8: r = fadd(fneg(V(1)), fmul(V(2), V(3))); break;
        case 9: r = fma(V(2), V(3), V(1)); break;
        case 10: r = fma(fneg(V(2)), V(3), V(1)); break;
        case 11: r = fma(fneg(V(2)), V(3), fneg(V(1))); break;
        case 12: r = fma(V(2), V(3), fneg(V(1))); break;
        case 13: r = fneg(V(1)); break;
        case 14: r = fabs(V(1)); break;
        case 15: r = fsqrt(V(1)); break;
        default: r = V(1); break;
        }
        setV(0, r);
        return true;
      }
    }
    if (hasName({"FCONSTD", "FCONSTS", "FCONSTH"})) {
      setV(0, vfpImm(uint64_t(imm(1)) & 0xff,
                     name == "FCONSTD" ? 64 : name == "FCONSTS" ? 32 : 16));
      return true;
    }
    if (hasName({"VCMPD", "VCMPS", "VCMPED", "VCMPES"})) {
      setFpFlags(V(0), V(1));
      return true;
    }
    if (hasName({"VCMPZD", "VCMPZS", "VCMPEZD", "VCMPEZS"})) {
      setFpFlags(V(0), cst(0, name.ends_with("D") ? 64 : 32));
      return true;
    }
    if (name == "FMSTAT") { // vmrs APSR_nzcv, fpscr
      setFlag(Flag::N, flag(Flag::FPN));
      setFlag(Flag::Z, flag(Flag::FPZ));
      setFlag(Flag::C, flag(Flag::FPC));
      setFlag(Flag::V, flag(Flag::FPV));
      return true;
    }
    if (name == "VMRS") { // Rt = fpscr (round to nearest, no traps)
      Value r = c32(0);
      for (unsigned k = 0; k < 5; ++k)
        r = or_(r, shl(zext(32, flag(Flag(unsigned(Flag::FPN) + k))),
                       c32(31 - k)));
      setR(0, r);
      return true;
    }
    if (name == "VMSR") { // fpscr = Rt: the flags (other fields ignored)
      Value r = R(0);
      for (unsigned k = 0; k < 5; ++k)
        setFlag(Flag(unsigned(Flag::FPN) + k), slice(r, 31 - k, 1));
      return true;
    }
    // Conversions.
    if (name == "VCVTDS") { setV(0, fpconv(64, V(1))); return true; }
    if (name == "VCVTSD") { setV(0, fpconv(32, V(1))); return true; }
    if (hasName({"VCVTBHS", "VCVTTHS", "VCVTBHD", "VCVTTHD"})) {
      Value h = slice(V(1), name.starts_with("VCVTT") ? 16 : 0, 16);
      setV(0, fpconv(name.ends_with("D") ? 64 : 32, h));
      return true;
    }
    if (hasName({"VCVTBSH", "VCVTTSH", "VCVTBDH", "VCVTTDH"})) {
      // Sd, Sd(tied), Sm: one half of Sd.
      Value h = fpconv(16, V(2));
      setV(0, insertBits(h, V(1), name.starts_with("VCVTT") ? 16 : 0));
      return true;
    }
    if (hasName({"VSITOD", "VSITOS", "VUITOD", "VUITOS"})) {
      setV(0, itofp(name.ends_with("D") ? 64 : 32, name.starts_with("VSI"),
                    V(1)));
      return true;
    }
    if (hasName({"VTOSIZD", "VTOSIZS", "VTOUIZD", "VTOUIZS", "VTOSIRD",
                 "VTOSIRS", "VTOUIRD", "VTOUIRS"})) {
      // Z: toward zero; R: the FPSCR mode (round to nearest).
      unsigned mode = name.contains("IZ") ? 3 : 0;
      setV(0, fcvtInt(32, name.starts_with("VTOS"), mode, V(1)));
      return true;
    }
    // Fixed point: V<S|U><H|L>TO<D|S> and VTO<S|U><H|L><D|S>, operands Vd,
    // Vd(tied), size - fbits.
    {
      llvm::StringRef f = name;
      bool toFixed = f.consume_front("VTO");
      bool fromFixed = !toFixed && f.consume_front("V");
      if ((toFixed || fromFixed) && f.size() >= 3 &&
          (f[0] == 'S' || f[0] == 'U') && (f[1] == 'H' || f[1] == 'L')) {
        bool sgnd = f[0] == 'S';
        unsigned size = f[1] == 'H' ? 16 : 32;
        llvm::StringRef tail = f.drop_front(2);
        bool dbl;
        if (fromFixed && (tail == "TOD" || tail == "TOS"))
          dbl = tail == "TOD";
        else if (toFixed && (tail == "D" || tail == "S"))
          dbl = tail == "D";
        else
          goto notFixed;
        {
          unsigned fw = dbl ? 64 : 32;
          unsigned fbits = size - unsigned(imm(2));
          Value cur = V(1);
          if (fromFixed) {
            Value i = slice(cur, 0, size);
            i = sgnd ? sext(32, i) : zext(32, i);
            setV(0, itofp(fw, sgnd, i, fbits));
          } else {
            Value i = fcvtInt(size, sgnd, 3, cur, fbits);
            setV(0, sgnd ? sext(fw, i) : zext(fw, i));
          }
          return true;
        }
      }
    notFixed:;
    }
    // Moves between core and VFP registers.
    if (name == "VMOVRS") { setR(0, V(1)); return true; }
    if (name == "VMOVSR") { setV(0, R(1)); return true; }
    if (name == "VMOVRRD") {
      Value d = V(2);
      setR(0, slice(d, 0, 32));
      setR(1, slice(d, 32, 32));
      return true;
    }
    if (name == "VMOVDRR") { setV(0, concat(R(2), R(1))); return true; }
    if (name == "VMOVRRS") {
      setR(0, V(2));
      setR(1, V(3));
      return true;
    }
    if (name == "VMOVSRR") {
      setV(0, R(2));
      setV(1, R(3));
      return true;
    }
    // Lane moves.
    if (name.starts_with("VGETLN")) { // Rt, Dn, lane
      unsigned w = name.ends_with("32") ? 32 : name.ends_with("16") ? 16 : 8;
      Value l = slice(V(1), unsigned(imm(2)) * w, w);
      setR(0, w == 32 ? l : name.contains("s") && !name.contains("i32") &&
                                    name[6] == 's'
                                ? sext(32, l)
                                : zext(32, l));
      return true;
    }
    if (name.starts_with("VSETLN")) { // Dd, Dd(tied), Rt, lane
      unsigned w = name.ends_with("32") ? 32 : name.ends_with("16") ? 16 : 8;
      setV(0, insertBits(trunc(w, R(2)), V(1), unsigned(imm(3)) * w));
      return true;
    }
    if (name.starts_with("VDUPLN")) { // Vd, Dm, lane
      llvm::StringRef t = name.drop_front(6);
      unsigned w = t.starts_with("32") ? 32 : t.starts_with("16") ? 16 : 8;
      bool q = t.ends_with("q");
      Value l = slice(V(1), unsigned(imm(2)) * w, w);
      setV(0, splat((q ? 128 : 64) / w, l));
      return true;
    }
    if (name.starts_with("VDUP") && (name.ends_with("d") || name.ends_with("q"))) {
      llvm::StringRef t = name.drop_front(4);
      unsigned w = t.starts_with("32") ? 32 : t.starts_with("16") ? 16 : 8;
      bool q = t.ends_with("q");
      setV(0, splat((q ? 128 : 64) / w, trunc(w, R(1))));
      return true;
    }
    // Loads and stores: Vd, Rn, am5 (imm8 | subtract << 8, in words).
    if (hasName({"VLDRD", "VLDRS", "VSTRD", "VSTRS"})) {
      int64_t opc = imm(2);
      int64_t off = (opc & 0xff) * 4;
      if ((opc >> 8) & 1)
        off = -off;
      RegRef rn = regOf(1);
      Value base = rn.kind == RegRef::PC
                       ? c32(int64_t((pc + (thumb ? 4 : 8)) & ~3ull))
                       : R(1);
      Value a = add(base, c32(off));
      unsigned w = name.ends_with("D") ? 64 : 32;
      if (name.starts_with("VLDR"))
        setV(0, load(w, addr64(a)));
      else
        store(addr64(a), V(0));
      return true;
    }
    // Load/store multiple: [Rn_wb] Rn pred pred list. X forms (FLDMX /
    // FSTMX) move one more word.
    {
      llvm::StringRef m = name;
      bool fx = m.starts_with("F");
      if ((m.starts_with("VLDM") || m.starts_with("VSTM") ||
           m.starts_with("FLDMX") || m.starts_with("FSTMX"))) {
        bool isLoad = m.contains("LDM");
        bool wb = m.ends_with("_UPD");
        bool db = m.contains("DB");
        RegRef baseR = regOf(wb ? 1 : 0);
        SmallVector<RegRef, 32> regs;
        for (unsigned i = unsigned(predIdx + 2); i < nops; ++i)
          if (op(i).isReg())
            regs.push_back(regOf(i));
        unsigned bytes = 0;
        for (const RegRef &r : regs)
          bytes += r.kind == RegRef::S ? 4 : 8;
        if (fx)
          bytes += 4;
        Value b0 = readReg(baseR);
        Value start = db ? sub(b0, c32(bytes)) : b0;
        unsigned off = 0;
        for (const RegRef &r : regs) {
          unsigned w = r.kind == RegRef::S ? 32 : 64;
          Value a = addr64(add(start, c32(off)));
          if (isLoad)
            writeV(r, load(w, a));
          else
            store(a, readV(r));
          off += w / 8;
        }
        if (wb)
          writeReg(baseR, db ? start : add(b0, c32(bytes)));
        return true;
      }
    }
    if (liftNeon(name, dec.print(mi, at, t),
                 predIdx >= 0 ? unsigned(imm(unsigned(predIdx))) : 14))
      return true;
    // NEON modified immediates (vmov/vmvn): imm = op:cmode << 8 | imm8.
    if (name.starts_with("VMOVv") || name.starts_with("VMVNv")) {
      uint64_t e = uint64_t(imm(1));
      unsigned imm8 = e & 0xff, cmode = (e >> 8) & 15, opb = (e >> 12) & 1;
      uint64_t v64 = 0;
      auto rep32 = [](uint64_t x) { return x | (x << 32); };
      auto rep16 = [&](uint64_t x) { return rep32(x | (x << 16)); };
      switch (cmode >> 1) {
      case 0: v64 = rep32(imm8); break;
      case 1: v64 = rep32(uint64_t(imm8) << 8); break;
      case 2: v64 = rep32(uint64_t(imm8) << 16); break;
      case 3: v64 = rep32(uint64_t(imm8) << 24); break;
      case 4: v64 = rep16(imm8); break;
      case 5: v64 = rep16(uint64_t(imm8) << 8); break;
      case 6:
        v64 = rep32(cmode & 1 ? (uint64_t(imm8) << 16) | 0xffff
                              : (uint64_t(imm8) << 8) | 0xff);
        break;
      default:
        if (!(cmode & 1) && !opb) {
          v64 = 0;
          for (unsigned k = 0; k < 8; ++k)
            v64 |= uint64_t(imm8) << (8 * k);
        } else if (!(cmode & 1) && opb) {
          for (unsigned k = 0; k < 8; ++k)
            if ((imm8 >> k) & 1)
              v64 |= 0xffull << (8 * k);
        } else if (!opb) { // f32
          uint64_t sign = (imm8 >> 7) & 1, b6 = (imm8 >> 6) & 1;
          uint64_t f = (sign << 31) | ((b6 ^ 1) << 30) |
                       ((b6 ? 0x1full : 0) << 25) | (uint64_t(imm8 & 0x3f) << 19);
          v64 = rep32(f);
        } else {
          fail("reserved NEON immediate");
          return true;
        }
      }
      if (name.starts_with("VMVNv"))
        v64 = ~v64;
      Value c = cst(llvm::APInt(64, v64));
      setV(0, regOf(0).kind == RegRef::Q ? concat(c, c) : c);
      return true;
    }
  }

  // --- DSP, saturation, parallel arithmetic, status register ------------
  auto setQ = [&](Value c) { setFlag(Flag::Q, or_(flag(Flag::Q), c)); };
  auto half = [&](Value v, bool top) {
    return sext(32, slice(v, top ? 16 : 0, 16));
  };
  // a + b (or a - b) with signed 32-bit saturation; `sat` is set if so.
  auto qaddsub = [&](Value a32, Value b32, bool subtract, Value &sat) {
    Value r = subtract ? sub(sext(64, a32), sext(64, b32))
                       : add(sext(64, a32), sext(64, b32));
    Value hi = cst(0x7fffffff, 64), lo = cst(-0x80000000ll, 64);
    Value over = slt(hi, r), under = slt(r, lo);
    sat = or_(over, under);
    return trunc(32, select(over, hi, select(under, lo, r)));
  };
  // Clamp the signed 32-bit `v` to n bits (signed) or [0, 2^n - 1].
  auto satTo = [&](Value v, unsigned bits, bool isSigned, Value &sat) {
    int64_t hi = isSigned ? (int64_t(1) << (bits - 1)) - 1
                          : (int64_t(1) << bits) - 1;
    int64_t lo = isSigned ? -(int64_t(1) << (bits - 1)) : 0;
    Value h = c32(hi), l = c32(lo);
    Value over = slt(h, v), under = slt(v, l);
    sat = or_(over, under);
    return select(over, h, select(under, l, v));
  };
  llvm::StringRef nm = name;
  bool isT2 = nm.consume_front("t2");
  if (!isT2)
    nm.consume_front("t");

  if (nm == "QADD" || nm == "QSUB" || nm == "QDADD" || nm == "QDSUB") {
    Value sat1 = cst(0, 1), sat2;
    Value m = R(1), nn = R(2);
    if (nm == "QDADD" || nm == "QDSUB")
      nn = qaddsub(nn, nn, false, sat1);
    Value r = qaddsub(m, nn, nm.ends_with("SUB"), sat2);
    setQ(or_(sat1, sat2));
    setR(0, r);
    return true;
  }
  if (nm == "SSAT" || nm == "USAT") {
    // Rd, sat (SSAT: bits - 1), Rn, shift (bit 5: asr; amount below).
    unsigned bits = unsigned(imm(1)) + (nm == "SSAT" ? 1 : 0);
    int64_t sh = imm(3);
    unsigned amt = unsigned(sh & 31);
    Value v = R(2);
    if (sh & 32)
      v = ashr(v, c32(amt ? amt : 31));
    else
      v = shl(v, c32(amt));
    Value sat;
    Value r = bits == 0 ? c32(0) : satTo(v, bits, nm == "SSAT", sat);
    if (bits == 0) // usat #0: everything but 0 saturates
      sat = ne(v, c32(0));
    setQ(sat);
    setR(0, r);
    return true;
  }
  if (nm == "SSAT16" || nm == "USAT16") {
    unsigned bits = unsigned(imm(1)) + (nm == "SSAT16" ? 1 : 0);
    Value v = R(2), anySat = cst(0, 1);
    SmallVector<Value, 2> parts;
    for (bool top : {false, true}) {
      Value sat;
      Value r = bits == 0 ? c32(0) : satTo(half(v, top), bits, nm == "SSAT16", sat);
      if (bits == 0)
        sat = ne(half(v, top), c32(0));
      anySat = or_(anySat, sat);
      parts.push_back(trunc(16, r));
    }
    setQ(anySat);
    setR(0, concatParts(parts));
    return true;
  }
  // Parallel add/subtract: [S|U|Q|UQ|SH|UH](ADD16|SUB16|ADD8|SUB8|ASX|SAX).
  {
    llvm::StringRef rest = nm;
    enum { GEs, Sat, Halve } kind = GEs;
    bool sgn = true;
    if (rest.consume_front("UQ")) { kind = Sat; sgn = false; }
    else if (rest.consume_front("UH")) { kind = Halve; sgn = false; }
    else if (rest.consume_front("SH")) { kind = Halve; }
    else if (rest.consume_front("Q")) { kind = Sat; }
    else if (rest.consume_front("U")) { sgn = false; }
    else if (!rest.consume_front("S")) rest = "";
    unsigned w = 0;
    // Per lane: true = add. ASX: lo = a.lo - b.hi, hi = a.hi + b.lo.
    SmallVector<std::pair<bool, bool>, 4> laneOps; // (add, cross)
    if (rest == "ADD16") { w = 16; laneOps = {{true, false}, {true, false}}; }
    else if (rest == "SUB16") { w = 16; laneOps = {{false, false}, {false, false}}; }
    else if (rest == "ADD8") { w = 8; laneOps.assign(4, {true, false}); }
    else if (rest == "SUB8") { w = 8; laneOps.assign(4, {false, false}); }
    else if (rest == "ASX") { w = 16; laneOps = {{false, true}, {true, true}}; }
    else if (rest == "SAX") { w = 16; laneOps = {{true, true}, {false, true}}; }
    if (w && kind == Sat && false) {}
    if (w && (nm != "SSAT16" && nm != "USAT16")) {
      Value a = R(1), bb = R(2);
      unsigned nl = 32 / w;
      SmallVector<Value, 4> parts;
      for (unsigned i = 0; i < nl; ++i) {
        unsigned j = laneOps[i].second ? nl - 1 - i : i;
        auto ext = [&](Value v, unsigned k) {
          Value l = slice(v, k * w, w);
          return sgn ? sext(32, l) : zext(32, l);
        };
        Value x = ext(a, i), y = ext(bb, j);
        bool isAdd = laneOps[i].first;
        Value r = isAdd ? add(x, y) : sub(x, y);
        Value out;
        if (kind == Halve) {
          out = trunc(w, ashr(r, c32(1)));
        } else if (kind == Sat) {
          Value sat;
          out = trunc(w, satTo(r, w, sgn, sat));
        } else {
          out = trunc(w, r);
          // GE: signed result >= 0; unsigned add carries out; unsigned
          // subtract does not borrow.
          Value ge = sgn || !isAdd ? xor_(slt(r, c32(0)), cst(1, 1))
                                   : xor_(ult(r, c32(int64_t(1) << w)), cst(1, 1));
          for (unsigned g = 0; g < 4 / nl; ++g)
            setFlag(Flag(unsigned(Flag::GE0) + i * (4 / nl) + g), ge);
        }
        parts.push_back(out);
      }
      setR(0, concatParts(parts));
      return true;
    }
  }
  if (nm == "SEL") {
    Value a = R(1), bb = R(2);
    SmallVector<Value, 4> parts;
    for (unsigned i = 0; i < 4; ++i)
      parts.push_back(select(flag(Flag(unsigned(Flag::GE0) + i)),
                             slice(a, 8 * i, 8), slice(bb, 8 * i, 8)));
    setR(0, concatParts(parts));
    return true;
  }
  if (nm == "USAD8" || nm == "USADA8") {
    Value a = R(1), bb = R(2);
    Value sum = nm == "USADA8" ? R(3) : c32(0);
    for (unsigned i = 0; i < 4; ++i) {
      Value x = zext(32, slice(a, 8 * i, 8)), y = zext(32, slice(bb, 8 * i, 8));
      sum = add(sum, select(ult(x, y), sub(y, x), sub(x, y)));
    }
    setR(0, sum);
    return true;
  }
  // Halfword multiplies: SMUL<x><y>, SMLA<x><y>, SMULW<y>, SMLAW<y>,
  // SMLAL<x><y>.
  if ((nm.starts_with("SMUL") || nm.starts_with("SMLA")) && nm.size() == 6 &&
      (nm[4] == 'B' || nm[4] == 'T' || nm[4] == 'W') &&
      (nm[5] == 'B' || nm[5] == 'T')) {
    bool acc = nm.starts_with("SMLA");
    Value rn = R(1), rm = R(2);
    if (nm[4] == 'W') {
      Value p = mul(sext(64, rn), sext(64, half(rm, nm[5] == 'T')));
      Value r = trunc(32, ashr(p, cst(16, 64)));
      if (acc) {
        Value sat;
        Value sum = add(sext(64, r), sext(64, R(3)));
        sat = ne(sext(64, trunc(32, sum)), sum);
        setQ(sat);
        r = trunc(32, sum);
      }
      setR(0, r);
      return true;
    }
    Value p = mul(half(rn, nm[4] == 'T'), half(rm, nm[5] == 'T'));
    if (acc) {
      Value sum = add(sext(64, p), sext(64, R(3)));
      setQ(ne(sext(64, trunc(32, sum)), sum));
      p = trunc(32, sum);
    }
    setR(0, p);
    return true;
  }
  if (nm.starts_with("SMLAL") && nm.size() == 7 &&
      (nm[5] == 'B' || nm[5] == 'T') && (nm[6] == 'B' || nm[6] == 'T')) {
    Value p = sext(64, mul(half(R(2), nm[5] == 'T'), half(R(3), nm[6] == 'T')));
    Value accv = or_(shl(zext(64, R(5)), cst(32, 64)), zext(64, R(4)));
    Value r = add(accv, p);
    setR(0, trunc(32, r));
    setR(1, trunc(32, lshr(r, cst(32, 64))));
    return true;
  }
  // Dual multiplies: SMUAD/SMUSD Rd Rn Rm, SMLAD/SMLSD Rd Rn Rm Ra,
  // SMLALD/SMLSLD RdLo RdHi Rn Rm lo hi; X swaps Rm's halves.
  if (nm.starts_with("SMUAD") || nm.starts_with("SMUSD") ||
      nm.starts_with("SMLAD") || nm.starts_with("SMLSD") ||
      nm.starts_with("SMLALD") || nm.starts_with("SMLSLD")) {
    bool x = nm.ends_with("X");
    bool subtract = nm.starts_with("SMUSD") || nm.starts_with("SMLSD") ||
                    nm.starts_with("SMLSLD");
    bool longAcc = nm.starts_with("SMLALD") || nm.starts_with("SMLSLD");
    unsigned rn = longAcc ? 2 : 1, rm = rn + 1;
    Value n0 = R(rn), m0 = R(rm);
    Value p1 = sext(64, mul(half(n0, false), half(m0, x)));
    Value p2 = sext(64, mul(half(n0, true), half(m0, !x)));
    Value sum = subtract ? sub(p1, p2) : add(p1, p2);
    if (longAcc) {
      Value accv = or_(shl(zext(64, R(5)), cst(32, 64)), zext(64, R(4)));
      Value r = add(accv, sum);
      setR(0, trunc(32, r));
      setR(1, trunc(32, lshr(r, cst(32, 64))));
      return true;
    }
    if (nm.starts_with("SMLAD") || nm.starts_with("SMLSD"))
      sum = add(sum, sext(64, R(3)));
    setQ(ne(sext(64, trunc(32, sum)), sum));
    setR(0, trunc(32, sum));
    return true;
  }
  // Most significant word multiplies (R: rounded).
  if (nm.starts_with("SMMUL") || nm.starts_with("SMMLA") ||
      nm.starts_with("SMMLS")) {
    bool round = nm.ends_with("R");
    Value p = mul(sext(64, R(1)), sext(64, R(2)));
    if (nm.starts_with("SMMLA"))
      p = add(shl(zext(64, R(3)), cst(32, 64)), p);
    else if (nm.starts_with("SMMLS"))
      p = sub(shl(zext(64, R(3)), cst(32, 64)), p);
    if (round)
      p = add(p, cst(0x80000000ll, 64));
    setR(0, trunc(32, lshr(p, cst(32, 64))));
    return true;
  }
  if (nm == "UMAAL") {
    Value p = mul(zext(64, R(2)), zext(64, R(3)));
    p = add(add(p, zext(64, R(4))), zext(64, R(5)));
    setR(0, trunc(32, p));
    setR(1, trunc(32, lshr(p, cst(32, 64))));
    return true;
  }
  if (nm == "RBIT") {
    Value v = R(1);
    auto swapBits = [&](Value x, unsigned sh, uint32_t mask) {
      return or_(and_(lshr(x, c32(sh)), c32(mask)),
                 shl(and_(x, c32(mask)), c32(sh)));
    };
    v = swapBits(v, 1, 0x55555555u);
    v = swapBits(v, 2, 0x33333333u);
    v = swapBits(v, 4, 0x0f0f0f0fu);
    setR(0, bswap(v));
    return true;
  }
  if (nm == "REVSH") {
    Value v = R(1);
    Value h = or_(shl(and_(v, c32(0xff)), c32(8)), and_(lshr(v, c32(8)), c32(0xff)));
    setR(0, sext(32, trunc(16, h)));
    return true;
  }
  if (nm == "REV16") {
    Value v = R(1);
    setR(0, or_(and_(lshr(v, c32(8)), c32(0x00ff00ff)),
                and_(shl(v, c32(8)), c32(int64_t(0xff00ff00u)))));
    return true;
  }
  if (nm == "RRX") {
    Value v = R(1);
    Value r = or_(lshr(v, c32(1)), shl(zext(32, flag(Flag::C)), c32(31)));
    if (setsFlags) {
      nz(r);
      setFlag(Flag::C, slice(v, 0, 1));
    }
    setR(0, r);
    return true;
  }
  if (nm == "PKHBT" || nm == "PKHTB") {
    Value n0 = R(1), m0 = R(2);
    unsigned sh = unsigned(imm(3));
    if (nm == "PKHBT")
      setR(0, or_(and_(n0, c32(0xffff)),
                  and_(shl(m0, c32(sh)), c32(int64_t(0xffff0000u)))));
    else
      setR(0, or_(and_(n0, c32(int64_t(0xffff0000u))),
                  and_(ashr(m0, c32(sh ? sh : 31)), c32(0xffff))));
    return true;
  }
  // Extends of two bytes into halfwords (optionally added).
  if (nm == "SXTB16" || nm == "UXTB16" || nm == "SXTAB16" || nm == "UXTAB16") {
    bool acc = nm.contains("TA");
    bool s16 = nm.starts_with("S");
    unsigned m = acc ? 2 : 1;
    Value v = R(m);
    if (imm(m + 1))
      v = ror(v, c32(imm(m + 1) * 8));
    SmallVector<Value, 2> parts;
    for (unsigned i = 0; i < 2; ++i) {
      Value byte = slice(v, 16 * i, 8);
      Value h = s16 ? sext(16, byte) : zext(16, byte);
      if (acc)
        h = add(h, slice(R(1), 16 * i, 16));
      parts.push_back(h);
    }
    setR(0, concatParts(parts));
    return true;
  }
  if (!isT2 && (nm == "SXTAB" || nm == "SXTAH" || nm == "UXTAB" ||
                nm == "UXTAH")) {
    Value v = R(2);
    if (imm(3))
      v = ror(v, c32(imm(3) * 8));
    unsigned w = nm.ends_with("B") ? 8 : 16;
    Value t = trunc(w, v);
    setR(0, add(R(1), nm.starts_with("S") ? sext(32, t) : zext(32, t)));
    return true;
  }
  if (nm == "SWP" || nm == "SWPB") {
    unsigned w = nm == "SWPB" ? 8 : 32;
    Value a = R(2);
    Value old = loadW(w, false, a);
    storeW(w, a, R(1));
    setR(0, old);
    return true;
  }
  // APSR: N Z C V Q in bits 31..27, GE in 19..16.
  auto apsrValue = [&]() {
    Value v = c32(0);
    for (unsigned i = 0; i < 5; ++i)
      v = or_(v, shl(zext(32, flag(Flag(i))), c32(31 - i)));
    for (unsigned i = 0; i < 4; ++i)
      v = or_(v, shl(zext(32, flag(Flag(unsigned(Flag::GE0) + i))), c32(16 + i)));
    return v;
  };
  auto writeApsr = [&](Value v, unsigned mask) {
    if (mask & 8)
      for (unsigned i = 0; i < 5; ++i)
        setFlag(Flag(i), slice(v, 31 - i, 1));
    if (mask & 4)
      for (unsigned i = 0; i < 4; ++i)
        setFlag(Flag(unsigned(Flag::GE0) + i), slice(v, 16 + i, 1));
  };
  if (name == "MRS" || name == "t2MRS_AR") {
    // As in user mode (M = 0x10; A I F clear, execution state reads 0).
    setR(0, or_(apsrValue(), c32(0x10)));
    return true;
  }
  if (name == "MSR" || name == "MSRi" || name == "t2MSR_AR") {
    unsigned mask = unsigned(imm(0));
    if (mask & 0x13) { // control/extension fields or SPSR: privileged
      fail("system register write not modelled");
      return true;
    }
    Value v;
    if (name == "MSRi") {
      uint32_t e = uint32_t(imm(1)), i8 = e & 0xff, rot = 2 * ((e >> 8) & 15);
      v = c32(rot ? (i8 >> rot) | (i8 << (32 - rot)) : i8);
    } else {
      v = R(1);
    }
    writeApsr(v, mask);
    return true;
  }
  // mrc p15, 0, Rt, c13, c0, 3: the user read-only thread register.
  if (nm == "MRC") {
    if (imm(1) == 15 && imm(2) == 0 && imm(3) == 13 && imm(4) == 0 &&
        imm(5) == 3) {
      setR(0, trunc(32, next.tpidr));
      return true;
    }
    fail("coprocessor register not modelled");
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
    else if (bop == "RSC") { std::swap(a, bv); r = sub(sub(a, bv), zext(32, xor_(cin, cst(1, 1)))); fk = FlagOp::sbb; arith = true; }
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
