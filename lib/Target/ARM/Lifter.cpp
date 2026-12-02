//===- Lifter.cpp - ARMv7 (A32/T32) front end -----------------------------===//
//
// LLVM MC decoding (Decoder.cpp) and the semantics (Semantics.cpp) behind
// the arch-neutral lifter driver. The instruction set at an address comes
// from the image (Thumb function symbols, mapping symbols) and from the
// branches seen (blx imm switches it).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/ARM/Lifter.h"
#include "Semantics.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Matchers.h"
#include "llvm/MC/MCInstrDesc.h"

#include <map>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::arm;
using common::Terminator;

namespace {

class ArmFrontEnd : public common::FrontEnd {
public:
  explicit ArmFrontEnd(const BinaryImage &image)
      : img(image), dec(Decoder::get()) {}

  const common::ArchInfo &arch() const override {
    return common::archInfo(common::Arch::ARM);
  }
  Decoded decode(uint64_t addr, common::InsnInfo &info, bool keep) override;
  Status lift(common::LiftContext &ctx, const common::InsnInfo &info,
              SmallVectorImpl<Value> &state, Terminator &term,
              std::string &err) override;
  void emitStateWrapper(ModuleOp module, func::FuncOp fn) override;

private:
  struct Decoded1;
  Status liftPredicated(common::LiftContext &ctx, const common::InsnInfo &info,
                        const Decoded1 &di, SmallVectorImpl<Value> &flat,
                        std::string &err);

  bool thumbAt(uint64_t addr) const {
    auto it = modes.find(addr);
    return it != modes.end() ? it->second : img.isThumb(addr);
  }

  const BinaryImage &img;
  Decoder &dec;
  struct Decoded1 {
    llvm::MCInst inst;
    bool thumb;
    unsigned size;
    unsigned pred; // 14: unconditional (or a conditional branch)
  };
  std::map<uint64_t, Decoded1> insts;
  std::map<uint64_t, bool> modes; // from branches (blx imm switches)
};

/// Whether `inst` writes pc (ldr pc, pop {.., pc}, mov pc, lr, ...).
bool writesPC(const llvm::MCInst &inst, const llvm::MCInstrDesc &d,
              Decoder &dec) {
  for (unsigned i = 0; i < inst.getNumOperands(); ++i) {
    const llvm::MCOperand &o = inst.getOperand(i);
    if (!o.isReg() || dec.reg(o.getReg()).kind != RegRef::PC)
      continue;
    // Defs come first; register lists (ldm/pop) are variadic operands.
    if (i < d.getNumDefs() || (d.isVariadic() && i >= d.getNumOperands() &&
                               d.mayLoad()))
      return true;
  }
  return false;
}

/// The predicate (condition) of `inst`: 14 (always) if it has none.
unsigned predicate(const llvm::MCInst &inst, const llvm::MCInstrDesc &d) {
  int idx = d.findFirstPredOperandIdx();
  if (idx < 0 || unsigned(idx) >= inst.getNumOperands() ||
      !inst.getOperand(idx).isImm())
    return 14;
  return unsigned(inst.getOperand(idx).getImm());
}

common::FrontEnd::Decoded ArmFrontEnd::decode(uint64_t addr,
                                              common::InsnInfo &info,
                                              bool keep) {
  bool thumb = thumbAt(addr);
  llvm::MCInst inst;
  unsigned size = 0;
  if (!dec.decode(img.bytesAt(addr), addr, thumb, inst, size))
    return Decoded::Undecodable;
  using Flow = common::InsnInfo::Flow;
  info.length = size;
  // The fall-through (and a call's return) stays in this instruction set.
  modes.try_emplace(addr + size, thumb);
  const llvm::MCInstrDesc &d = dec.desc(inst.getOpcode());
  llvm::StringRef name = dec.opcodeName(inst.getOpcode());
  unsigned pred = predicate(inst, d);
  bool isBcc = name == "tBcc" || name == "t2Bcc" || name == "Bcc";
  bool cond = isBcc && pred != 14;
  bool toPC = writesPC(inst, d, dec);
  if (name == "tCBZ" || name == "tCBNZ")
    cond = true;
  // Other predicated instructions (IT blocks, A32 conditions) are blocks
  // of their own: the condition skips them (lift() below).
  if (!isBcc && pred != 14) {
    info.ownBlock = true;
    info.length = size;
    if (!keep)
      return Decoded::Ok;
    info.mnemonic = name.str();
    info.text = dec.print(inst, addr, thumb);
    insts.insert_or_assign(addr, Decoded1{inst, thumb, size, pred});
    return Decoded::Ok;
  }
  if (d.isReturn() ||
      name == "BX_RET" || name == "tBX_RET" || name == "MOVPCLR") {
    info.flow = cond ? Flow::CondJump : Flow::Return;
  } else if (d.isCall()) {
    info.isCall = true;
  } else if (d.isBranch() || toPC) {
    info.flow = cond ? Flow::CondJump : Flow::Jump;
  } else if (name == "TRAP" || name == "t__brkdiv0" || name == "tTRAP" || name == "UDF" ||
             name == "tUDF" || name == "t2UDF" || name == "BKPT" ||
             name == "tBKPT") {
    info.flow = Flow::Trap;
  }
  // A conditional return or pc write is lifted as a branch to the
  // fall-through (the semantics decide); a direct target is evaluated.
  if (info.isCall || info.flow == Flow::Jump || info.flow == Flow::CondJump)
    if (!d.isIndirectBranch() && !toPC)
      if (auto t = dec.branchTarget(inst, addr, thumb, size)) {
        info.target = *t;
        bool switches = name == "BLXi" || name == "tBLXi";
        modes.try_emplace(*t, switches ? !thumb : thumb);
        if (info.isCall)
          img.noteCodeMode(*t, switches ? !thumb : thumb);
      }
  if (!keep)
    return Decoded::Ok;
  info.mnemonic = name.str();
  info.text = dec.print(inst, addr, thumb);
  insts.insert_or_assign(addr, Decoded1{inst, thumb, size, 14});
  return Decoded::Ok;
}

common::FrontEnd::Status ArmFrontEnd::lift(common::LiftContext &ctx,
                                           const common::InsnInfo &info,
                                           SmallVectorImpl<Value> &flat,
                                           Terminator &term,
                                           std::string &err) {
  const Decoded1 &di = insts.at(info.addr);
  if (di.pred != 14)
    return liftPredicated(ctx, info, di, flat, err);
  MachineState state = MachineState::fromRange(flat);
  SemBuilder sb(ctx.builder(), state, dec);
  if (!sb.lift(info.addr, di.thumb, di.size, di.inst, ctx.locFor(info.addr)))
    return Status::NoSemantics;
  if (failed(sb.finish())) {
    err = sb.error();
    return Status::Failed;
  }
  term = sb.terminator();
  auto out = state.flatten();
  flat.assign(out.begin(), out.end());
  return Status::Ok;
}

/// A predicated instruction: header: cond ? body : next; body: the
/// instruction, then next (or its own exit when it writes pc).
common::FrontEnd::Status
ArmFrontEnd::liftPredicated(common::LiftContext &ctx,
                            const common::InsnInfo &info, const Decoded1 &di,
                            SmallVectorImpl<Value> &flat, std::string &err) {
  OpBuilder &b = ctx.builder();
  Location loc = ctx.locFor(info.addr);
  Block *next = ctx.blockFor(info.next());
  if (!next) {
    err = "predicated instruction without a following block";
    return Status::Error;
  }
  // The condition from the flags in the state.
  MachineState st0 = MachineState::fromRange(flat);
  auto flagV = [&](Flag f) { return st0.flags[unsigned(f)]; };
  auto i1 = [&](bool v) {
    return arith::ConstantOp::create(b, loc, b.getI1Type(), b.getBoolAttr(v))
        .getResult();
  };
  auto x = [&](Value a, Value c) -> Value {
    return arith::XOrIOp::create(b, loc, a, c);
  };
  auto a_ = [&](Value a, Value c) -> Value {
    return arith::AndIOp::create(b, loc, a, c);
  };
  auto eqv = [&](Value a, Value c) -> Value { return x(x(a, c), i1(true)); };
  Value n = flagV(Flag::N), z = flagV(Flag::Z), c = flagV(Flag::C),
        v = flagV(Flag::V);
  Value cond;
  switch (di.pred >> 1) {
  case 0: cond = z; break;
  case 1: cond = c; break;
  case 2: cond = n; break;
  case 3: cond = v; break;
  case 4: cond = a_(c, x(z, i1(true))); break;
  case 5: cond = eqv(n, v); break;
  case 6: cond = a_(x(z, i1(true)), eqv(n, v)); break;
  default: cond = i1(true); break;
  }
  if (di.pred & 1)
    cond = x(cond, i1(true));
  Block *header = b.getInsertionBlock();
  auto types = common::archInfo(common::Arch::ARM).types(b.getContext());
  Block *body = new Block();
  body->addArguments(types, SmallVector<Location>(types.size(), loc));
  header->getParent()->getBlocks().insertAfter(Region::iterator(header), body);
  SmallVector<Value> args(flat.begin(), flat.end());

  b.setInsertionPointToEnd(body);
  MachineState state = MachineState::fromRange(body->getArguments());
  SemBuilder sb(b, state, dec);
  bool lifted = sb.lift(info.addr, di.thumb, di.size, di.inst, loc);
  if (!lifted || failed(sb.finish())) {
    // Nothing of the instruction stays: the caller reports it (or leaves a
    // gap) as for an unpredicated one.
    body->dropAllReferences();
    body->erase();
    b.setInsertionPointToEnd(header);
    if (!lifted)
      return Status::NoSemantics;
    err = sb.error();
    return Status::Failed;
  }
  {
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToEnd(header);
    cf::CondBranchOp::create(b, loc, cond, body, args, next, args);
  }
  auto out = state.flatten();
  const Terminator &t = sb.terminator();
  switch (t.kind) {
  case Terminator::Return:
    func::ReturnOp::create(b, loc, out);
    break;
  case Terminator::Jump: {
    APInt k;
    Block *dst = nullptr;
    if (matchPattern(t.target, m_ConstantInt(&k)))
      dst = ctx.blockFor(k.getZExtValue());
    if (dst)
      cf::BranchOp::create(b, loc, dst, out);
    else
      mach::JumpIndirectOp::create(b, loc, t.target, out);
    break;
  }
  default:
    cf::BranchOp::create(b, loc, next, out);
    break;
  }
  return Status::Done;
}

/// `@name.state(%p: !llvm.ptr)`: load the state (StateLayout), call, store.
void ArmFrontEnd::emitStateWrapper(ModuleOp module, func::FuncOp fn) {
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);
  b.setInsertionPointAfter(fn);
  Location loc = fn.getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto wrapper = func::FuncOp::create(
      b, loc, (fn.getName() + ".state").str(), b.getFunctionType({ptrTy}, {}));
  Block *blk = wrapper.addEntryBlock();
  b.setInsertionPointToStart(blk);
  Value base = blk->getArgument(0);
  auto at = [&](unsigned off) -> Value {
    return LLVM::GEPOp::create(b, loc, ptrTy, b.getI8Type(), base,
                               ArrayRef<LLVM::GEPArg>{int32_t(off)});
  };
  Type i64 = b.getI64Type();
  SmallVector<Value> args;
  for (unsigned i = 0; i < kNumGPRs; ++i)
    args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::r(i))));
  for (unsigned i = 0; i < kNumFlags; ++i) {
    Value byte =
        LLVM::LoadOp::create(b, loc, b.getI8Type(), at(StateLayout::flag(i)));
    args.push_back(arith::TruncIOp::create(b, loc, b.getI1Type(), byte));
  }
  for (unsigned i = 0; i < kNumD; ++i)
    args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::d(i))));
  args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::tpidr)));
  args.push_back(mach::UndefOp::create(b, loc, mach::MemType::get(ctx)));
  auto call = func::CallOp::create(b, loc, fn, args);
  unsigned r = 0;
  for (unsigned i = 0; i < kNumGPRs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::r(i)));
  for (unsigned i = 0; i < kNumFlags; ++i) {
    Value byte =
        arith::ExtUIOp::create(b, loc, b.getI8Type(), call.getResult(r++));
    LLVM::StoreOp::create(b, loc, byte, at(StateLayout::flag(i)));
  }
  for (unsigned i = 0; i < kNumD; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::d(i)));
  LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::tpidr));
  func::ReturnOp::create(b, loc);
}

} // namespace

std::unique_ptr<common::FrontEnd>
kraftwerk::arm::createFrontEnd(const BinaryImage &image) {
  return std::make_unique<ArmFrontEnd>(image);
}

FailureOr<func::FuncOp> kraftwerk::arm::liftFunction(ModuleOp module,
                                                     const BinaryImage &image,
                                                     uint64_t entry,
                                                     StringRef name,
                                                     const LiftOptions &options) {
  ArmFrontEnd fe(image);
  return common::liftFunction(fe, module, image, entry, name, options);
}
