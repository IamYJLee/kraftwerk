//===- Lifter.cpp - Architecture-neutral function lifter -------------------===//
//
// Two phases:
//  1. Discovery: recursive descent from the entry over direct branches,
//     collecting instructions and block leaders.
//  2. Emission: one MLIR block per leader, every block taking the full
//     machine state as arguments; instructions are lifted by the front end.
//     Redundant block arguments are left for canonicalization to remove.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/Common/Lifter.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::common;

namespace {

using Flow = InsnInfo::Flow;

class FunctionLifter : public LiftContext {
public:
  FunctionLifter(FrontEnd &fe, ModuleOp module, const BinaryImage &image,
                 const LiftOptions &opts)
      : fe(fe), module(module), image(image), opts(opts),
        b(module.getContext()) {}

  FailureOr<func::FuncOp> lift(uint64_t entry, StringRef name);

  OpBuilder &builder() override { return b; }
  Block *blockFor(uint64_t addr) override {
    auto it = blocks.find(addr);
    return it == blocks.end() ? nullptr : it->second;
  }
  /// Instruction address as a location, printed as loc("0x401000").
  Location locFor(uint64_t addr) override {
    return NameLoc::get(
        b.getStringAttr(llvm::formatv("{0:x}", addr).str()));
  }

private:
  LogicalResult discover(uint64_t entry);
  /// False if no return is reachable from `entry` (following direct
  /// branches, and calls that return). Indirect jumps count as returning.
  bool returns(uint64_t entry, unsigned depth = 0);
  FrontEnd::Decoded decodeAt(uint64_t addr, InsnInfo &info, bool keep);
  /// Block for an address that is not lifted: a trap (undecodable bytes) or
  /// a jump_indirect to the address (unmapped, or the untaken side of a
  /// branch proven constant).
  void emitStub(uint64_t addr, Block *block);
  void addLeader(uint64_t addr, SmallVectorImpl<uint64_t> &work) {
    if (leaders.insert(addr).second)
      work.push_back(addr);
  }
  LogicalResult emitBlock(uint64_t leader, Block *block);
  InFlightDiagnostic error(uint64_t addr, const Twine &msg) {
    return emitError(locFor(addr)) << llvm::formatv("{0:x}: ", addr).str()
                                   << msg;
  }

  FrontEnd &fe;
  ModuleOp module;
  const BinaryImage &image;
  const LiftOptions &opts;
  OpBuilder b;
  std::map<uint64_t, InsnInfo> insns;
  std::set<uint64_t> leaders;
  std::map<uint64_t, Block *> blocks;
  std::map<uint64_t, bool> returnsCache;
  std::set<uint64_t> noReturnCalls; // call instructions that end a block
  std::set<uint64_t> trapStubs;     // undecodable addresses
  std::set<uint64_t> skipped;       // not decoded (stub unless decoded later)
};

FrontEnd::Decoded FunctionLifter::decodeAt(uint64_t addr, InsnInfo &info,
                                           bool keep) {
  ArrayRef<uint8_t> bytes = image.bytesAt(addr);
  if (bytes.empty() || !image.isExecutable(addr))
    return FrontEnd::Decoded::Unmapped;
  info = InsnInfo();
  info.addr = addr;
  return fe.decode(addr, info, keep);
}

/// Library functions that never return, by name: a call to an import thunk
/// for one ends its block (on ARM, literal pools follow such calls).
static bool isNoReturnImport(llvm::StringRef name) {
  name = name.rsplit('!').second.empty() ? name : name.rsplit('!').second;
  name = name.split('@').first;
  static const char *const kNames[] = {
      "abort", "exit", "_exit", "_Exit", "quick_exit", "__stack_chk_fail",
      "__stack_chk_fail_local", "__assert_fail", "__assert2",
      "__assert_rtn", "__cxa_throw", "__cxa_rethrow", "_Unwind_Resume",
      "__cxa_end_cleanup", "longjmp", "siglongjmp", "_longjmp",
      "pthread_exit", "__cxa_bad_cast", "__cxa_bad_typeid",
      "__cxa_pure_virtual", "__cxa_deleted_virtual",
      "__cxa_call_unexpected", "_ZSt9terminatev", "__fortify_fail",
      "__fortify_chk_fail", "__android_log_assert", "abort_message",
      "__libc_fatal", "err", "errx", "verr", "verrx", "ExitProcess",
      "TerminateProcess", "RaiseFailFastException", "__chk_fail",
      "_invalid_parameter_noinfo_noreturn", "__std_terminate", "dispatch_main"};
  for (const char *n : kNames)
    if (name == n)
      return true;
  // libc++ / libstdc++ throw helpers (std::__throw_length_error, ...).
  return name.starts_with("_Z") && name.contains("__throw_");
}

bool FunctionLifter::returns(uint64_t entry, unsigned depth) {
  if (auto it = returnsCache.find(entry); it != returnsCache.end())
    return it->second;
  if (auto t = image.importThunks().find(entry);
      t != image.importThunks().end() && isNoReturnImport(t->second))
    return returnsCache[entry] = false;
  if (auto t = image.pltAliasMap().find(entry);
      t != image.pltAliasMap().end() && depth <= 8) {
    if (auto n = image.symbolAt(t->second); n && isNoReturnImport(*n))
      return returnsCache[entry] = false;
    bool r = returns(t->second, depth + 1);
    return returnsCache[entry] = r;
  }
  if (depth > 8)
    return true;
  returnsCache[entry] = true; // recursion: assume it returns
  std::set<uint64_t> seen;
  SmallVector<uint64_t> work{entry};
  bool result = false;
  while (!work.empty() && !result) {
    uint64_t addr = work.pop_back_val();
    while (seen.insert(addr).second && seen.size() < 20000) {
      InsnInfo in;
      if (decodeAt(addr, in, /*keep=*/false) != FrontEnd::Decoded::Ok)
        break;
      if (in.flow == Flow::Return) {
        result = true;
        break;
      }
      if (auto c = in.callTarget(); c && !returns(*c, depth + 1))
        break;
      if (auto t = in.directTarget())
        work.push_back(*t);
      if (in.isTerminator()) {
        if (in.isIndirectJump())
          result = true; // indirect jump: may be a tail call
        if (in.flow == Flow::CondJump)
          work.push_back(in.next());
        break;
      }
      addr = in.next();
    }
  }
  returnsCache[entry] = result;
  return result;
}

LogicalResult FunctionLifter::discover(uint64_t entry) {
  SmallVector<uint64_t> work{entry};
  leaders.insert(entry);
  while (!work.empty()) {
    uint64_t addr = work.pop_back_val();
    while (true) {
      if (insns.count(addr) || trapStubs.count(addr))
        break;
      if (insns.size() >= opts.maxInstructions)
        return error(addr, "instruction limit reached");
      InsnInfo info;
      FrontEnd::Decoded d = decodeAt(addr, info, /*keep=*/true);
      if (d != FrontEnd::Decoded::Ok) {
        if (!opts.stubUntranslatable)
          return error(addr, d == FrontEnd::Decoded::Unmapped
                                 ? "address is not in an executable section"
                                 : "undecodable instruction");
        if (d == FrontEnd::Decoded::Undecodable)
          trapStubs.insert(addr);
        else
          skipped.insert(addr);
        leaders.insert(addr);
        break;
      }
      const InsnInfo &in = insns.emplace(addr, std::move(info)).first->second;
      if (in.ownBlock) {
        leaders.insert(addr);
        leaders.insert(in.next());
      }
      bool isJcc = in.flow == Flow::CondJump;
      // A return may be a jump (LiftOptions::retProbes): its known targets
      // are code of this function.
      bool retJump = in.flow == Flow::Return &&
                     (opts.retProbes || opts.indirectTargets.count(addr));
      bool indirectJmp = in.isIndirectJump() || retJump;
      if (opts.info && isJcc)
        opts.info->condBranches.insert(addr);
      if (opts.info && indirectJmp)
        opts.info->indirectJumps.insert(addr);
      auto taken = isJcc ? opts.branchTaken.find(addr) : opts.branchTaken.end();
      if (taken != opts.branchTaken.end() && in.directTarget()) {
        // Proven constant: follow the taken side only.
        uint64_t other = taken->second == *in.directTarget()
                             ? in.next()
                             : *in.directTarget();
        addLeader(taken->second, work);
        // A proven branch (opaque predicate) has no other side at all; a
        // folded one keeps a stub there in case the decision is revoked.
        if (!opts.branchProven.count(addr) || opts.keepProvenStubs) {
          leaders.insert(other);
          skipped.insert(other);
          if (opts.info)
            opts.info->untaken[addr] = other;
        }
        break;
      }
      if (auto t = in.directTarget())
        addLeader(*t, work);
      if (indirectJmp)
        if (auto it = opts.indirectTargets.find(addr);
            it != opts.indirectTargets.end())
          for (uint64_t t : it->second)
            addLeader(t, work);
      if (in.isTerminator()) {
        if (isJcc)
          addLeader(in.next(), work);
        break;
      }
      if (auto c = in.callTarget(); c && !returns(*c)) {
        noReturnCalls.insert(addr);
        break;
      }
      addr = in.next();
    }
  }
  return success();
}

void FunctionLifter::emitStub(uint64_t addr, Block *block) {
  b.setInsertionPointToEnd(block);
  Location loc = locFor(addr);
  if (trapStubs.count(addr)) {
    mach::TrapOp::create(b, loc);
    return;
  }
  Value target = arith::ConstantOp::create(b, loc, b.getI64Type(),
                                           b.getI64IntegerAttr(int64_t(addr)));
  mach::JumpIndirectOp::create(b, loc, target, block->getArguments());
}

FailureOr<func::FuncOp> FunctionLifter::lift(uint64_t entry, StringRef name) {
  if (failed(discover(entry)))
    return failure();

  MLIRContext *ctx = module.getContext();
  auto stateTypes = fe.arch().types(ctx);
  b.setInsertionPointToEnd(module.getBody());
  auto fn = func::FuncOp::create(b, locFor(entry), name,
                                 b.getFunctionType(stateTypes, stateTypes));
  fn->setAttr("kraftwerk.entry", b.getI64IntegerAttr(int64_t(entry)));
  if (fe.arch().arch != Arch::X86_64)
    fn->setAttr(kArchAttr, b.getStringAttr(fe.arch().name));
  Block *entryBlock = fn.addEntryBlock();

  SmallVector<Location> argLocs(stateTypes.size(), fn.getLoc());
  for (uint64_t l : leaders) {
    Block *blk = new Block();
    blk->addArguments(stateTypes, argLocs);
    fn.getBody().push_back(blk);
    blocks[l] = blk;
  }
  b.setInsertionPointToEnd(entryBlock);
  cf::BranchOp::create(b, fn.getLoc(), blocks.at(entry),
                       entryBlock->getArguments());

  for (auto &[leader, blk] : blocks) {
    if (opts.info)
      opts.info->blockAddrs[blk] = leader;
    if (!insns.count(leader)) {
      if (opts.info)
        opts.info->stubs.insert(leader);
      emitStub(leader, blk);
      continue;
    }
    if (failed(emitBlock(leader, blk)))
      return failure();
  }
  return fn;
}

LogicalResult FunctionLifter::emitBlock(uint64_t leader, Block *block) {
  b.setInsertionPointToEnd(block);
  SmallVector<Value> state(block->getArguments());

  uint64_t addr = leader;
  while (true) {
    const InsnInfo &in = insns.at(addr);
    Location loc = locFor(addr);
    Terminator t;
    std::string err;
    FrontEnd::Status st = fe.lift(*this, in, state, t, err);
    switch (st) {
    case FrontEnd::Status::Error:
      return error(addr, err);
    case FrontEnd::Status::Done:
      return success();
    case FrontEnd::Status::NoSemantics:
      if (opts.stubUntranslatable && !opts.onUnsupported) {
        // Continue at this instruction, outside what is lifted.
        Value c = arith::ConstantOp::create(
            b, loc, b.getI64Type(), b.getI64IntegerAttr(int64_t(addr)));
        mach::JumpIndirectOp::create(b, loc, c, state);
        return success();
      }
      if (!opts.onUnsupported)
        return error(addr, "no semantics for '" + in.text + "'");
      opts.onUnsupported(addr, in.mnemonic, in.text, "no semantics");
      t = Terminator();
      break;
    case FrontEnd::Status::Failed:
      if (opts.stubUntranslatable && !opts.onUnsupported) {
        // As without semantics: continue at this instruction, outside what
        // is lifted (often junk behind an opaque predicate).
        Value c = arith::ConstantOp::create(
            b, loc, b.getI64Type(), b.getI64IntegerAttr(int64_t(addr)));
        mach::JumpIndirectOp::create(b, loc, c, state);
        return success();
      }
      if (!opts.onUnsupported)
        return error(addr, "cannot lift '" + in.text + "': " + err);
      opts.onUnsupported(addr, in.mnemonic, in.text, err);
      t = Terminator();
      break;
    case FrontEnd::Status::Ok:
      break;
    }

    ValueRange args = state;
    auto constTarget = [&](Value v) -> std::optional<uint64_t> {
      APInt c;
      if (matchPattern(v, m_ConstantInt(&c)))
        return c.getZExtValue();
      return std::nullopt;
    };
    // An indirect jump (or a return used as one) over its known targets:
    // a cf.switch whose default is `fallback`, or none when the set is
    // complete.
    auto switchOver = [&](Value target, const std::vector<uint64_t> &targets,
                          llvm::function_ref<void()> fallback) {
      Block *other = new Block();
      block->getParent()->getBlocks().insertAfter(Region::iterator(block),
                                                  other);
      SmallVector<APInt> cases;
      SmallVector<Block *> dests;
      SmallVector<ValueRange> operands;
      for (uint64_t c : targets) {
        Block *dst = blockFor(c);
        if (!dst || llvm::is_contained(dests, dst))
          continue;
        cases.push_back(APInt(64, c));
        dests.push_back(dst);
        operands.push_back(args);
      }
      if (opts.indirectComplete.count(addr) && !dests.empty() &&
          dests.size() == targets.size()) {
        other->erase();
        Block *last = dests.pop_back_val();
        cases.pop_back();
        operands.pop_back();
        cf::SwitchOp::create(b, loc, target, last, args, cases, dests,
                             operands);
        return;
      }
      cf::SwitchOp::create(b, loc, target, other, ValueRange{}, cases, dests,
                           operands);
      b.setInsertionPointToEnd(other);
      fallback();
    };
    switch (t.kind) {
    case Terminator::None:
      break;
    case Terminator::Jump: {
      auto target = constTarget(t.target);
      if (Block *dst = target ? blockFor(*target) : nullptr) {
        cf::BranchOp::create(b, loc, dst, args);
        return success();
      }
      auto known = opts.indirectTargets.find(addr);
      if (known == opts.indirectTargets.end() || known->second.empty()) {
        mach::JumpIndirectOp::create(b, loc, t.target, args);
        return success();
      }
      // switch over the known targets; anything else stays unresolved.
      Block *other = new Block();
      block->getParent()->getBlocks().insertAfter(Region::iterator(block),
                                                  other);
      SmallVector<APInt> cases;
      SmallVector<Block *> dests;
      SmallVector<ValueRange> operands;
      for (uint64_t c : known->second) {
        Block *dst = blockFor(c);
        if (!dst || llvm::is_contained(dests, dst))
          continue;
        cases.push_back(APInt(64, c));
        dests.push_back(dst);
        operands.push_back(args);
      }
      if (opts.indirectComplete.count(addr) && !dests.empty() &&
          dests.size() == known->second.size()) {
        // Complete: the last target is the default.
        other->erase();
        Block *last = dests.pop_back_val();
        cases.pop_back();
        operands.pop_back();
        cf::SwitchOp::create(b, loc, t.target, last, args, cases, dests,
                             operands);
        return success();
      }
      cf::SwitchOp::create(b, loc, t.target, other, ValueRange{}, cases, dests,
                           operands);
      b.setInsertionPointToEnd(other);
      mach::JumpIndirectOp::create(b, loc, t.target, args);
      return success();
    }
    case Terminator::Branch: {
      if (opts.branchProven.count(addr) && !opts.keepProvenStubs) {
        auto taken = opts.branchTaken.find(addr);
        Block *dst = taken != opts.branchTaken.end() ? blockFor(taken->second)
                                                      : nullptr;
        if (!dst)
          return error(addr, "proven branch target not discovered");
        cf::BranchOp::create(b, loc, dst, args);
        return success();
      }
      auto target = constTarget(t.target);
      Block *dst = target ? blockFor(*target) : nullptr;
      Block *fall = blockFor(in.next());
      if (!dst || !fall)
        return error(addr, "conditional branch target not discovered");
      cf::CondBranchOp::create(b, loc, t.cond, dst, args, fall, args);
      return success();
    }
    case Terminator::Return: {
      // A return, or a jump through the popped address (retProbes).
      auto exit = [&] {
        if (opts.retProbes && t.target) {
          auto j = mach::JumpIndirectOp::create(b, loc, t.target, args);
          j->setAttr("kraftwerk.ret", b.getUnitAttr());
        } else if (t.target && opts.retJumps.count(addr)) {
          mach::JumpIndirectOp::create(b, loc, t.target, args);
        } else {
          func::ReturnOp::create(b, loc, args);
          // The popped address is not needed: drop its load (and the
          // zero extension of a 32-bit one).
          for (Value v = t.target; v && v.use_empty();) {
            Operation *d = v.getDefiningOp();
            if (!d || !isa<mach::LoadOp, arith::ExtUIOp>(d))
              break;
            v = isa<arith::ExtUIOp>(d) ? d->getOperand(0) : Value();
            d->erase();
          }
        }
      };
      auto known = opts.indirectTargets.find(addr);
      if (!t.target || known == opts.indirectTargets.end() ||
          known->second.empty()) {
        exit();
        return success();
      }
      if (auto target = constTarget(t.target))
        if (Block *dst = blockFor(*target)) {
          cf::BranchOp::create(b, loc, dst, args);
          return success();
        }
      switchOver(t.target, known->second, exit);
      return success();
    }
    case Terminator::Trap:
      mach::TrapOp::create(b, loc);
      return success();
    }

    // A call that never returns, or (survey mode only) a terminator
    // without semantics.
    if (in.isTerminator() || noReturnCalls.count(addr)) {
      mach::TrapOp::create(b, loc);
      return success();
    }
    addr = in.next();
    if (leaders.count(addr)) {
      cf::BranchOp::create(b, loc, blocks.at(addr), args);
      return success();
    }
    if (!insns.count(addr))
      return error(addr, "fell off the end of discovered code");
  }
}

} // namespace

FailureOr<func::FuncOp> common::liftFunction(FrontEnd &fe, ModuleOp module,
                                             const BinaryImage &image,
                                             uint64_t entry, StringRef name,
                                             const LiftOptions &options) {
  FunctionLifter lifter(fe, module, image, options);
  auto fn = lifter.lift(entry, name);
  if (failed(fn))
    return failure();
  // Calls and jumps through an import slot carry the import's name.
  fn->walk([&](Operation *op) {
    Value target;
    if (auto c = dyn_cast<mach::CallOp>(op))
      target = c.getTarget();
    else if (auto j = dyn_cast<mach::JumpIndirectOp>(op))
      target = j.getTarget();
    else
      return;
    auto ld = target.getDefiningOp<mach::LoadOp>();
    if (!ld)
      return;
    // Slot addresses can be constant arith expressions before canonicalization
    // (e.g. AArch64 adrp + add emits cmpi/select/shli around the immediate).
    std::function<std::optional<APInt>(Value, unsigned)> fold =
        [&](Value v, unsigned depth) -> std::optional<APInt> {
      if (depth > 32)
        return std::nullopt;
      APInt c;
      if (matchPattern(v, m_ConstantInt(&c)))
        return c.getBitWidth() <= 64 ? std::optional<APInt>(c) : std::nullopt;
      Operation *def = v.getDefiningOp();
      if (!def)
        return std::nullopt;
      if (auto sel = dyn_cast<arith::SelectOp>(def)) {
        auto cond = fold(sel.getCondition(), depth + 1);
        if (!cond)
          return std::nullopt;
        return fold(cond->getBoolValue() ? sel.getTrueValue()
                                         : sel.getFalseValue(),
                    depth + 1);
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
        auto a = fold(cmp.getLhs(), depth + 1);
        auto b = fold(cmp.getRhs(), depth + 1);
        if (!a || !b)
          return std::nullopt;
        bool r = false;
        switch (cmp.getPredicate()) {
        case arith::CmpIPredicate::eq:  r = (*a == *b); break;
        case arith::CmpIPredicate::ne:  r = (*a != *b); break;
        case arith::CmpIPredicate::ult: r = a->ult(*b); break;
        case arith::CmpIPredicate::ule: r = a->ule(*b); break;
        case arith::CmpIPredicate::ugt: r = a->ugt(*b); break;
        case arith::CmpIPredicate::uge: r = a->uge(*b); break;
        case arith::CmpIPredicate::slt: r = a->slt(*b); break;
        case arith::CmpIPredicate::sle: r = a->sle(*b); break;
        case arith::CmpIPredicate::sgt: r = a->sgt(*b); break;
        case arith::CmpIPredicate::sge: r = a->sge(*b); break;
        }
        return APInt(1, r);
      }
      if (auto ext = dyn_cast<arith::ExtUIOp>(def)) {
        auto a = fold(ext.getIn(), depth + 1);
        unsigned w = ext.getType().getIntOrFloatBitWidth();
        return a && w <= 64 ? std::optional<APInt>(a->zext(w)) : std::nullopt;
      }
      if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
        auto a = fold(ext.getIn(), depth + 1);
        unsigned w = ext.getType().getIntOrFloatBitWidth();
        return a && w <= 64 ? std::optional<APInt>(a->sext(w)) : std::nullopt;
      }
      if (auto tr = dyn_cast<arith::TruncIOp>(def)) {
        auto a = fold(tr.getIn(), depth + 1);
        unsigned w = tr.getType().getIntOrFloatBitWidth();
        return a && w <= 64 ? std::optional<APInt>(a->trunc(w)) : std::nullopt;
      }
      if (def->getNumOperands() == 2) {
        auto a = fold(def->getOperand(0), depth + 1);
        auto b = fold(def->getOperand(1), depth + 1);
        if (!a || !b)
          return std::nullopt;
        if (isa<arith::AddIOp>(def))
          return *a + *b;
        if (isa<arith::SubIOp>(def))
          return *a - *b;
        if (isa<arith::AndIOp>(def))
          return *a & *b;
        if (isa<arith::OrIOp>(def))
          return *a | *b;
        if (isa<arith::XOrIOp>(def))
          return *a ^ *b;
        if (isa<arith::ShLIOp>(def))
          return b->ult(a->getBitWidth()) ? a->shl(*b)
                                          : APInt(a->getBitWidth(), 0);
        if (isa<arith::ShRUIOp>(def))
          return b->ult(a->getBitWidth()) ? a->lshr(*b)
                                          : APInt(a->getBitWidth(), 0);
        if (isa<arith::ShRSIOp>(def))
          return b->ult(a->getBitWidth()) ? a->ashr(*b)
                                          : APInt(a->getBitWidth(), 0);
      }
      return std::nullopt;
    };
    auto slot = fold(ld.getAddr(), 0);
    if (!slot)
      return;
    if (auto imp = image.importAt(slot->getZExtValue()))
      op->setAttr("kraftwerk.import", StringAttr::get(op->getContext(), *imp));
  });
  if (options.emitStateWrapper)
    fe.emitStateWrapper(module, *fn);
  return fn;
}
