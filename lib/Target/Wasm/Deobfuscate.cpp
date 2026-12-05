//===- Deobfuscate.cpp - WebAssembly MLIR deobfuscation passes ------------===//

#include "kraftwerk/Target/Wasm/Deobfuscate.h"
#include "kraftwerk/Dialect/Wasm/WasmOps.h"
#include "kraftwerk/Target/Wasm/LiftWasm.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstring>

using namespace mlir;
using namespace kraftwerk::wasm;
using namespace kraftwerk::wasmir;

std::string DeobfuscateStats::format() const {
  return llvm::formatv(
             "{0} loads forwarded, {1} stack stores eliminated, {2} data loads folded, "
             "{3} indirect calls resolved, {4} jumps threaded, {5} opaque predicates proved, "
             "{6} MBA simplified ({7} rounds)",
             loadsForwarded, deadStackStores, dataLoadsFolded, indirectResolved,
             jumpsThreaded, opaqueProved, mbaSimplified, rounds)
      .str();
}

namespace {

struct AddrExpr {
  Value base; // null = pure constant address
  int64_t offset = 0;
};

/// Decomposes `addr + opOffset` into `(base SSA value, constant int64 offset)`.
AddrExpr decomposeAddr(Value addr, int64_t opOffset) {
  int64_t off = opOffset;
  Value cur = addr;
  for (unsigned steps = 0; steps < 8; ++steps) {
    APInt c;
    if (matchPattern(cur, m_ConstantInt(&c)))
      return {Value(), off + static_cast<int64_t>(c.getZExtValue())};
    if (auto add = cur.getDefiningOp<arith::AddIOp>()) {
      if (matchPattern(add.getRhs(), m_ConstantInt(&c))) {
        off += c.getSExtValue();
        cur = add.getLhs();
        continue;
      }
      if (matchPattern(add.getLhs(), m_ConstantInt(&c))) {
        off += c.getSExtValue();
        cur = add.getRhs();
        continue;
      }
    }
    if (auto sub = cur.getDefiningOp<arith::SubIOp>()) {
      if (matchPattern(sub.getRhs(), m_ConstantInt(&c))) {
        off -= c.getSExtValue();
        cur = sub.getLhs();
        continue;
      }
    }
    break;
  }
  return {cur, off};
}

bool rangesDisjoint(int64_t aStart, int64_t aSize, int64_t bStart, int64_t bSize) {
  return (aStart + aSize <= bStart) || (bStart + bSize <= aStart);
}

/// Converts a stored SSA value to match a load's result type & extension width.
Value adaptForwardedValue(OpBuilder &b, Location loc, Value stored,
                          int32_t storeW, Type loadTy, int32_t loadW,
                          bool isSigned) {
  if (stored.getType() == loadTy && storeW == loadW)
    return stored;
  auto stInt = dyn_cast<IntegerType>(stored.getType());
  auto ldInt = dyn_cast<IntegerType>(loadTy);
  if (!stInt || !ldInt)
    return Value();
  if (storeW < loadW)
    return Value();
  Value v = stored;
  if (static_cast<int32_t>(stInt.getWidth()) > loadW)
    v = arith::TruncIOp::create(b, loc, b.getIntegerType(loadW), v);
  if (static_cast<int32_t>(ldInt.getWidth()) > loadW) {
    v = isSigned ? Value(arith::ExtSIOp::create(b, loc, ldInt, v))
                 : Value(arith::ExtUIOp::create(b, loc, ldInt, v));
  }
  return v;
}

/// Store-to-load forwarding + global-set-to-global-get forwarding + constant
/// data-segment folding along the explicit `!wasm.mem` token chain.
bool forwardMemoryAndGlobals(func::FuncOp f, const Module &wasmMod,
                             const DeobfuscateOptions &opts,
                             DeobfuscateStats &stats) {
  bool changed = false;

  // 1. GlobalGet forwarding along !wasm.mem chain + immutable global folding.
  SmallVector<GlobalGetOp> ggets;
  f.walk([&](GlobalGetOp gg) { ggets.push_back(gg); });
  for (GlobalGetOp gg : ggets) {
    uint32_t gidx = gg.getGlobalIdx();
    // Immutable defined global folds directly to its constant init value.
    if (!wasmMod.isGlobalMutable(gidx) && gidx >= wasmMod.importedGlobalCount) {
      uint32_t defIdx = gidx - wasmMod.importedGlobalCount;
      if (defIdx < wasmMod.globals.size()) {
        if (auto it = dyn_cast<IntegerType>(gg.getType())) {
          if (auto c = wasmMod.evalConstU64(wasmMod.globals[defIdx].init)) {
            OpBuilder b(gg);
            gg.replaceAllUsesWith(
                arith::ConstantOp::create(b, gg.getLoc(), b.getIntegerAttr(it, static_cast<int64_t>(*c)))
                    .getResult());
            gg.erase();
            changed = true;
            continue;
          }
        }
      }
    }

    Value mem = gg.getMem();
    for (unsigned depth = 0; depth < 64; ++depth) {
      Operation *def = mem.getDefiningOp();
      if (!def)
        break;
      if (auto gs = dyn_cast<GlobalSetOp>(def)) {
        if (gs.getGlobalIdx() == gidx && gs.getValue().getType() == gg.getType()) {
          gg.replaceAllUsesWith(gs.getValue());
          gg.erase();
          changed = true;
          break;
        }
        mem = gs.getMem();
        continue;
      }
      if (auto st = dyn_cast<StoreOp>(def)) {
        mem = st.getMem();
        continue;
      }
      if (auto mc = dyn_cast<MemoryCopyOp>(def)) {
        mem = mc.getMem();
        continue;
      }
      if (auto mf = dyn_cast<MemoryFillOp>(def)) {
        mem = mf.getMem();
        continue;
      }
      break;
    }
  }

  // 2. Load forwarding along !wasm.mem chain + constant data-segment folding.
  SmallVector<LoadOp> loads;
  f.walk([&](LoadOp ld) { loads.push_back(ld); });
  for (LoadOp ld : loads) {
    AddrExpr lAddr = decomposeAddr(ld.getAddr(), ld.getOffset());
    int32_t lBytes = ld.getLoadWidth() / 8;
    Value mem = ld.getMem();
    bool forwarded = false;
    bool hitWriteOrCall = false;

    for (unsigned depth = 0; depth < 128; ++depth) {
      Operation *def = mem.getDefiningOp();
      if (!def)
        break;
      if (auto gs = dyn_cast<GlobalSetOp>(def)) {
        mem = gs.getMem();
        continue;
      }
      if (auto st = dyn_cast<StoreOp>(def)) {
        if (st.getMemIdx() != ld.getMemIdx()) {
          mem = st.getMem();
          continue;
        }
        AddrExpr sAddr = decomposeAddr(st.getAddr(), st.getOffset());
        int32_t sBytes = st.getStoreWidth() / 8;
        if (sAddr.base == lAddr.base) {
          if (sAddr.offset == lAddr.offset) {
            OpBuilder b(ld);
            if (Value adapted = adaptForwardedValue(
                    b, ld.getLoc(), st.getValue(), st.getStoreWidth(),
                    ld.getType(), ld.getLoadWidth(), ld.getIsSigned())) {
              ld.replaceAllUsesWith(adapted);
              ld.erase();
              stats.loadsForwarded++;
              changed = true;
              forwarded = true;
            }
            break;
          }
          if (rangesDisjoint(sAddr.offset, sBytes, lAddr.offset, lBytes)) {
            mem = st.getMem();
            continue;
          }
        }
        hitWriteOrCall = true;
        break;
      }
      hitWriteOrCall = true;
      break;
    }

    if (forwarded)
      continue;

    // Constant data-segment folding: pure constant address with no intervening
    // aliasing write/call along !wasm.mem (or under explicit snapshot mode).
    if (opts.foldData && !lAddr.base && lAddr.offset >= 0 &&
        ld.getMemIdx() == 0 && (!hitWriteOrCall || opts.snapshot)) {
      std::optional<std::vector<uint8_t>> raw;
      if (opts.readSnapshotBytes)
        raw = opts.readSnapshotBytes(static_cast<uint64_t>(lAddr.offset), lBytes);
      else
        raw = wasmMod.readDataBytes(static_cast<uint64_t>(lAddr.offset), lBytes, 0);
      if (raw && raw->size() == static_cast<size_t>(lBytes)) {
        OpBuilder b(ld);
        Value cst;
        if (auto it = dyn_cast<IntegerType>(ld.getType())) {
          uint64_t u = 0;
          for (int i = 0; i < lBytes; ++i)
            u |= static_cast<uint64_t>((*raw)[i]) << (8 * i);
          APInt val(ld.getLoadWidth(), u);
          if (it.getWidth() > static_cast<unsigned>(ld.getLoadWidth()))
            val = ld.getIsSigned() ? val.sext(it.getWidth()) : val.zext(it.getWidth());
          cst = arith::ConstantOp::create(b, ld.getLoc(), b.getIntegerAttr(it, val));
        } else if (ld.getType().isF32() && lBytes == 4) {
          uint32_t bits = 0;
          std::memcpy(&bits, raw->data(), 4);
          cst = arith::ConstantOp::create(
              b, ld.getLoc(),
              b.getFloatAttr(b.getF32Type(),
                             llvm::APFloat(llvm::APFloat::IEEEsingle(), APInt(32, bits))));
        } else if (ld.getType().isF64() && lBytes == 8) {
          uint64_t bits = 0;
          std::memcpy(&bits, raw->data(), 8);
          cst = arith::ConstantOp::create(
              b, ld.getLoc(),
              b.getFloatAttr(b.getF64Type(),
                             llvm::APFloat(llvm::APFloat::IEEEdouble(), APInt(64, bits))));
        }
        if (cst) {
          ld.replaceAllUsesWith(cst);
          ld.erase();
          stats.dataLoadsFolded++;
          changed = true;
        }
      }
    }
  }

  return changed;
}

/// Promotes non-escaping constant-offset shadow-stack slots (`sp = global.get(spGlobal) - K`)
/// across all blocks and loops into SSA block arguments (mem2reg for Wasm linear-memory
/// stack frames), then removes the dead stack-pointer bookkeeping.
bool promoteShadowStackSlots(func::FuncOp f, const Module &wasmMod,
                             DeobfuscateStats &stats) {
  auto spGlobalOpt = wasmMod.findStackPointerGlobal();
  if (!spGlobalOpt)
    return false;
  uint32_t spGlobal = *spGlobalOpt;

  // Bail if function has calls (which might inspect memory or spGlobal).
  bool hasCalls = false;
  f.walk([&](Operation *op) {
    if (isa<kraftwerk::wasmir::CallOp, kraftwerk::wasmir::CallIndirectOp,
            MemoryCopyOp, MemoryFillOp>(op))
      hasCalls = true;
  });
  if (hasCalls)
    return false;

  // Find frame allocation `sp = global.get(spGlobal) - K` in entry block.
  Value entrySp;
  Value frameSp;
  int64_t frameSize = 0;
  for (Operation &op : f.front()) {
    if (auto gg = dyn_cast<GlobalGetOp>(&op); gg && gg.getGlobalIdx() == spGlobal) {
      entrySp = gg.getResult();
      break;
    }
  }
  if (!entrySp)
    return false;

  for (Operation *u : entrySp.getUsers()) {
    APInt c;
    if (auto sub = dyn_cast<arith::SubIOp>(u);
        sub && sub.getLhs() == entrySp && matchPattern(sub.getRhs(), m_ConstantInt(&c)) &&
        c.getSExtValue() > 0) {
      frameSp = sub.getResult();
      frameSize = c.getSExtValue();
      break;
    }
    if (auto add = dyn_cast<arith::AddIOp>(u);
        add && add.getLhs() == entrySp && matchPattern(add.getRhs(), m_ConstantInt(&c)) &&
        c.getSExtValue() < 0) {
      frameSp = add.getResult();
      frameSize = -c.getSExtValue();
      break;
    }
  }
  if (!frameSp || frameSize <= 0)
    return false;

  // Verify frameSp does not escape and collect all constant-offset accesses.
  struct SlotKey {
    int64_t offset;
    int32_t width;
    Type ty;
  };
  std::map<int64_t, SlotKey> slotMap;
  DenseMap<Operation *, int64_t> opSlotOff;
  SmallVector<GlobalSetOp> spSets;

  SmallVector<std::pair<Value, int64_t>> worklist{{frameSp, 0}};
  DenseMap<Value, int64_t> valOffsets;
  valOffsets[frameSp] = 0;

  while (!worklist.empty()) {
    auto [v, baseOff] = worklist.pop_back_val();
    for (OpOperand &use : v.getUses()) {
      Operation *u = use.getOwner();
      if (auto add = dyn_cast<arith::AddIOp>(u)) {
        APInt c;
        if (use.getOperandNumber() == 0 && matchPattern(add.getRhs(), m_ConstantInt(&c))) {
          int64_t noff = baseOff + c.getSExtValue();
          if (valOffsets.try_emplace(add.getResult(), noff).second)
            worklist.push_back({add.getResult(), noff});
          continue;
        }
        if (use.getOperandNumber() == 1 && matchPattern(add.getLhs(), m_ConstantInt(&c))) {
          int64_t noff = baseOff + c.getSExtValue();
          if (valOffsets.try_emplace(add.getResult(), noff).second)
            worklist.push_back({add.getResult(), noff});
          continue;
        }
        return false;
      }
      if (auto sub = dyn_cast<arith::SubIOp>(u)) {
        APInt c;
        if (use.getOperandNumber() == 0 && matchPattern(sub.getRhs(), m_ConstantInt(&c))) {
          int64_t noff = baseOff - c.getSExtValue();
          if (valOffsets.try_emplace(sub.getResult(), noff).second)
            worklist.push_back({sub.getResult(), noff});
          continue;
        }
        return false;
      }
      if (auto st = dyn_cast<StoreOp>(u)) {
        if (use.getOperandNumber() != 1 || st.getMemIdx() != 0)
          return false;
        int64_t off = baseOff + st.getOffset();
        int32_t w = st.getStoreWidth();
        Type ty = st.getValue().getType();
        if (auto it = dyn_cast<IntegerType>(ty); it && static_cast<int32_t>(it.getWidth()) != w)
          return false;
        auto it = slotMap.find(off);
        if (it == slotMap.end())
          slotMap[off] = {off, w, ty};
        else if (it->second.width != w || it->second.ty != ty)
          return false;
        opSlotOff[st] = off;
        continue;
      }
      if (auto ld = dyn_cast<LoadOp>(u)) {
        if (use.getOperandNumber() != 1 || ld.getMemIdx() != 0)
          return false;
        int64_t off = baseOff + ld.getOffset();
        int32_t w = ld.getLoadWidth();
        Type ty = ld.getType();
        if (auto it = dyn_cast<IntegerType>(ty); it && static_cast<int32_t>(it.getWidth()) != w)
          return false;
        auto it = slotMap.find(off);
        if (it == slotMap.end())
          slotMap[off] = {off, w, ty};
        else if (it->second.width != w || it->second.ty != ty)
          return false;
        opSlotOff[ld] = off;
        continue;
      }
      if (auto gs = dyn_cast<GlobalSetOp>(u)) {
        if (gs.getGlobalIdx() == spGlobal) {
          spSets.push_back(gs);
          continue;
        }
        return false;
      }
      return false;
    }
  }

  if (slotMap.empty())
    return false;

  // Verify no two slots overlap and no other memory ops touch unknown addresses
  // that could alias this frame (actually frameSp never escaped, so no other
  // load/store can legally address this private stack frame!).
  SmallVector<SlotKey> slots;
  DenseMap<int64_t, unsigned> offToIdx;
  int64_t prevEnd = INT64_MIN;
  for (const auto &[off, sk] : slotMap) {
    if (off < prevEnd)
      return false; // overlapping slots
    offToIdx[off] = static_cast<unsigned>(slots.size());
    slots.push_back(sk);
    prevEnd = off + (sk.width / 8);
  }

  // Add one SSA block argument per slot to every non-entry block.
  unsigned nSlots = static_cast<unsigned>(slots.size());
  DenseMap<Block *, unsigned> slotArgBase;
  for (Block &blk : llvm::drop_begin(f.getBlocks())) {
    slotArgBase[&blk] = blk.getNumArguments();
    for (const SlotKey &sk : slots)
      blk.addArgument(sk.ty, f.getLoc());
  }

  // Rewrite every block: loads read curSlot[idx], stores update curSlot[idx],
  // and terminators forward curSlot[0..nSlots) to each successor.
  for (Block &blk : f.getBlocks()) {
    SmallVector<Value> curSlots(nSlots);
    if (&blk == &f.front()) {
      OpBuilder eb = OpBuilder::atBlockBegin(&blk);
      for (unsigned k = 0; k < nSlots; ++k) {
        if (auto it = dyn_cast<IntegerType>(slots[k].ty))
          curSlots[k] = arith::ConstantOp::create(eb, f.getLoc(), eb.getIntegerAttr(it, 0));
        else if (auto ft = dyn_cast<FloatType>(slots[k].ty))
          curSlots[k] = arith::ConstantOp::create(eb, f.getLoc(), eb.getFloatAttr(ft, 0.0));
        else
          curSlots[k] = arith::ConstantOp::create(eb, f.getLoc(), eb.getZeroAttr(slots[k].ty));
      }
    } else {
      unsigned base = slotArgBase[&blk];
      for (unsigned k = 0; k < nSlots; ++k)
        curSlots[k] = blk.getArgument(base + k);
    }

    SmallVector<Operation *> toErase;
    for (Operation &op : blk.without_terminator()) {
      auto it = opSlotOff.find(&op);
      if (it == opSlotOff.end())
        continue;
      unsigned idx = offToIdx[it->second];
      if (auto st = dyn_cast<StoreOp>(&op)) {
        curSlots[idx] = st.getValue();
        st.getNewMem().replaceAllUsesWith(st.getMem());
        toErase.push_back(st);
        stats.deadStackStores++;
      } else if (auto ld = dyn_cast<LoadOp>(&op)) {
        ld.replaceAllUsesWith(curSlots[idx]);
        toErase.push_back(ld);
        stats.loadsForwarded++;
      }
    }
    for (Operation *op : toErase)
      op->erase();

    if (auto br = dyn_cast<BranchOpInterface>(blk.getTerminator())) {
      for (unsigned si = 0; si < br->getNumSuccessors(); ++si) {
        if (slotArgBase.count(br->getSuccessor(si)))
          br.getSuccessorOperands(si).append(curSlots);
      }
    }
  }

  // Drop now-dead spGlobal bookkeeping sets.
  for (GlobalSetOp gs : spSets) {
    gs.getNewMem().replaceAllUsesWith(gs.getMem());
    gs.erase();
  }
  return true;
}

/// Resolves `wasm.call_indirect` with constant index on an immutable table to
/// a direct `wasm.call`.
bool resolveCallIndirect(func::FuncOp f, const Module &wasmMod,
                         DeobfuscateStats &stats) {
  bool changed = false;
  SmallVector<CallIndirectOp> work;
  f.walk([&](CallIndirectOp ci) { work.push_back(ci); });
  for (CallIndirectOp ci : work) {
    APInt idx;
    if (!matchPattern(ci.getElemIdx(), m_ConstantInt(&idx)))
      continue;
    uint32_t tblIdx = ci.getTableIdx();
    if (!wasmMod.isTableImmutable(tblIdx))
      continue;
    auto target = wasmMod.tableFuncAt(tblIdx, static_cast<uint32_t>(idx.getZExtValue()));
    if (!target)
      continue;
    const FuncType *ft = wasmMod.funcType(*target);
    uint32_t tidx = ci.getTypeIdx();
    if (!ft || tidx >= wasmMod.types.size() || !(*ft == wasmMod.types[tidx]))
      continue;

    OpBuilder b(ci);
    std::string cname = sanitizeWasmSymbol(wasmMod.funcDisplayName(*target), *target);
    SmallVector<Type> resTys(ci.getResults().getTypes().begin(),
                             ci.getResults().getTypes().end());
    auto direct = kraftwerk::wasmir::CallOp::create(
        b, ci.getLoc(), ci.getNewMem().getType(), resTys, ci.getMem(),
        b.getStringAttr(cname), b.getI32IntegerAttr(*target), ci.getArgs());
    ci.getNewMem().replaceAllUsesWith(direct.getNewMem());
    for (size_t i = 0; i < resTys.size(); ++i)
      ci.getResults()[i].replaceAllUsesWith(direct.getResults()[i]);
    ci.erase();
    stats.indirectResolved++;
    changed = true;
  }
  return changed;
}

/// Evaluates a pure integer op tree inside a dispatcher block given constant
/// bindings for its block arguments.
std::optional<APInt> evalDispatcherValue(Value v, Block *dispBlk,
                                         ArrayRef<Value> incomingArgs) {
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c)))
    return c;
  if (auto ba = dyn_cast<BlockArgument>(v)) {
    if (ba.getOwner() == dispBlk && ba.getArgNumber() < incomingArgs.size()) {
      if (matchPattern(incomingArgs[ba.getArgNumber()], m_ConstantInt(&c)))
        return c;
    }
    return std::nullopt;
  }
  Operation *op = v.getDefiningOp();
  if (!op || op->getBlock() != dispBlk)
    return std::nullopt;
  if (auto add = dyn_cast<arith::AddIOp>(op)) {
    auto a = evalDispatcherValue(add.getLhs(), dispBlk, incomingArgs);
    auto b = evalDispatcherValue(add.getRhs(), dispBlk, incomingArgs);
    if (a && b) return *a + *b;
  } else if (auto sub = dyn_cast<arith::SubIOp>(op)) {
    auto a = evalDispatcherValue(sub.getLhs(), dispBlk, incomingArgs);
    auto b = evalDispatcherValue(sub.getRhs(), dispBlk, incomingArgs);
    if (a && b) return *a - *b;
  } else if (auto xr = dyn_cast<arith::XOrIOp>(op)) {
    auto a = evalDispatcherValue(xr.getLhs(), dispBlk, incomingArgs);
    auto b = evalDispatcherValue(xr.getRhs(), dispBlk, incomingArgs);
    if (a && b) return *a ^ *b;
  } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
    auto a = evalDispatcherValue(cmp.getLhs(), dispBlk, incomingArgs);
    auto b = evalDispatcherValue(cmp.getRhs(), dispBlk, incomingArgs);
    if (a && b) {
      bool res = false;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq: res = (*a == *b); break;
      case arith::CmpIPredicate::ne: res = (*a != *b); break;
      case arith::CmpIPredicate::slt: res = a->slt(*b); break;
      case arith::CmpIPredicate::sle: res = a->sle(*b); break;
      case arith::CmpIPredicate::sgt: res = a->sgt(*b); break;
      case arith::CmpIPredicate::sge: res = a->sge(*b); break;
      case arith::CmpIPredicate::ult: res = a->ult(*b); break;
      case arith::CmpIPredicate::ule: res = a->ule(*b); break;
      case arith::CmpIPredicate::ugt: res = a->ugt(*b); break;
      case arith::CmpIPredicate::uge: res = a->uge(*b); break;
      }
      return APInt(1, res ? 1 : 0);
    }
  } else if (auto ext = dyn_cast<arith::ExtUIOp>(op)) {
    auto a = evalDispatcherValue(ext.getIn(), dispBlk, incomingArgs);
    if (a) return a->zext(cast<IntegerType>(ext.getType()).getWidth());
  }
  return std::nullopt;
}

/// Control-flow unflattening by jump-threading pure dispatcher blocks ending
/// in `cf.switch` (`br_table`) or `cf.cond_br` (`br_if`) when an incoming edge
/// supplies a constant state variable.
bool threadDispatcherJumps(func::FuncOp f, DeobfuscateStats &stats) {
  bool changed = false;
  DominanceInfo dom(f);

  SmallVector<Block *> blocks;
  for (Block &b : llvm::drop_begin(f.getBlocks()))
    blocks.push_back(&b);

  for (Block *disp : blocks) {
    if (disp->hasNoPredecessors() || disp->empty())
      continue;
    Operation *term = disp->getTerminator();
    auto sw = dyn_cast<cf::SwitchOp>(term);
    auto cbr = dyn_cast<cf::CondBranchOp>(term);
    if (!sw && !cbr)
      continue;

    // Only thread pure dispatcher blocks whose body ops have no side effects
    // and whose values are not used outside `disp`.
    bool pureDisp = true;
    for (Operation &op : disp->without_terminator()) {
      if (!isMemoryEffectFree(&op)) {
        pureDisp = false;
        break;
      }
      for (Value res : op.getResults()) {
        for (Operation *u : res.getUsers()) {
          if (u->getBlock() != disp) {
            pureDisp = false;
            break;
          }
        }
        if (!pureDisp) break;
      }
      if (!pureDisp) break;
    }
    if (!pureDisp)
      continue;

    // Ensure no block argument of `disp` is used outside `disp` (otherwise
    // bypassing `disp` would break dominance).
    bool argEscapes = false;
    for (BlockArgument ba : disp->getArguments()) {
      for (Operation *u : ba.getUsers()) {
        if (u->getBlock() != disp) {
          argEscapes = true;
          break;
        }
      }
      if (argEscapes) break;
    }
    if (argEscapes)
      continue;

    // Collect predecessor edges targeting `disp`.
    SmallVector<std::pair<Block *, unsigned>> predEdges;
    SmallPtrSet<Block *, 8> seenPreds;
    for (auto it = disp->pred_begin(); it != disp->pred_end(); ++it) {
      Block *pred = *it;
      if (pred == disp || !seenPreds.insert(pred).second)
        continue;
      auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
      if (!br) continue;
      for (unsigned si = 0; si < br->getNumSuccessors(); ++si)
        if (br->getSuccessor(si) == disp)
          predEdges.push_back({pred, si});
    }

    for (auto [pred, succIdx] : predEdges) {
      auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
      if (!br || br->getSuccessor(succIdx) != disp)
        continue;
      SmallVector<Value> incoming(br.getSuccessorOperands(succIdx).getForwardedOperands());

      Block *targetDest = nullptr;
      ValueRange targetArgs;
      if (sw) {
        auto keyVal = evalDispatcherValue(sw.getFlag(), disp, incoming);
        if (!keyVal) continue;
        targetDest = sw.getDefaultDestination();
        targetArgs = sw.getDefaultOperands();
        if (auto cvals = sw.getCaseValues()) {
          unsigned idx = 0;
          for (const APInt &cv : *cvals) {
            if (cv.getSExtValue() == keyVal->getSExtValue()) {
              targetDest = sw.getCaseDestinations()[idx];
              targetArgs = sw.getCaseOperands(idx);
              break;
            }
            ++idx;
          }
        }
      } else {
        auto condVal = evalDispatcherValue(cbr.getCondition(), disp, incoming);
        if (!condVal) continue;
        if (!condVal->isZero()) {
          targetDest = cbr.getTrueDest();
          targetArgs = cbr.getTrueDestOperands();
        } else {
          targetDest = cbr.getFalseDest();
          targetArgs = cbr.getFalseDestOperands();
        }
      }

      if (!targetDest || targetDest == disp)
        continue;

      // Map `targetArgs` through `incoming` (each arg must either be a block
      // arg of `disp` or already dominate `pred`).
      SmallVector<Value> remapped;
      bool canMap = true;
      for (Value tv : targetArgs) {
        if (auto ba = dyn_cast<BlockArgument>(tv); ba && ba.getOwner() == disp) {
          remapped.push_back(incoming[ba.getArgNumber()]);
        } else if (auto c = evalDispatcherValue(tv, disp, incoming)) {
          OpBuilder pb(pred->getTerminator());
          remapped.push_back(
              arith::ConstantOp::create(pb, pred->getTerminator()->getLoc(),
                                        pb.getIntegerAttr(tv.getType(), *c)));
        } else if (dom.properlyDominates(tv, pred->getTerminator())) {
          remapped.push_back(tv);
        } else {
          canMap = false;
          break;
        }
      }
      if (!canMap)
        continue;

      // Redirect predecessor edge directly to `targetDest`!
      br->setSuccessor(targetDest, succIdx);
      br.getSuccessorOperands(succIdx).getMutableForwardedOperands().assign(remapped);
      stats.jumpsThreaded++;
      changed = true;
    }
  }

  return changed;
}

#ifdef KRAFTWERK_HAVE_SIMBA
/// Uses Z3 (`kraftwerk::mba::proveConstantCondition`) to prove opaque
/// conditional branches and replace them with unconditional `cf.br`.
bool eliminateOpaquePredicates(func::FuncOp f, DeobfuscateStats &stats) {
  bool changed = false;
  SmallVector<cf::CondBranchOp> branches;
  f.walk([&](cf::CondBranchOp cbr) { branches.push_back(cbr); });
  for (cf::CondBranchOp cbr : branches) {
    if (matchPattern(cbr.getCondition(), m_Constant()))
      continue;
    auto proved = kraftwerk::mba::proveConstantCondition(cbr.getCondition());
    if (!proved)
      continue;
    OpBuilder b(cbr);
    if (*proved)
      cf::BranchOp::create(b, cbr.getLoc(), cbr.getTrueDest(), cbr.getTrueDestOperands());
    else
      cf::BranchOp::create(b, cbr.getLoc(), cbr.getFalseDest(), cbr.getFalseDestOperands());
    cbr.erase();
    stats.opaqueProved++;
    changed = true;
  }
  return changed;
}
#endif

} // namespace

DeobfuscateStats kraftwerk::wasm::deobfuscateWasmIR(ModuleOp mlirMod,
                                                    const Module &wasmMod,
                                                    const DeobfuscateOptions &opts) {
  DeobfuscateStats stats;

  for (unsigned round = 0; round < opts.maxRounds; ++round) {
    bool roundChanged = false;
    stats.rounds = round + 1;

    for (auto f : mlirMod.getOps<func::FuncOp>()) {
      if (f.isDeclaration())
        continue;
      if (opts.promoteStack)
        roundChanged |= promoteShadowStackSlots(f, wasmMod, stats);
      if (opts.promoteStack || opts.foldData)
        roundChanged |= forwardMemoryAndGlobals(f, wasmMod, opts, stats);
      if (opts.resolveIndirect)
        roundChanged |= resolveCallIndirect(f, wasmMod, stats);
      if (opts.unflatten)
        roundChanged |= threadDispatcherJumps(f, stats);
    }

#ifdef KRAFTWERK_HAVE_SIMBA
    if (opts.mba) {
      kraftwerk::mba::SimplifyOptions mopts;
      mopts.requireProof = true;
      kraftwerk::mba::SimplifyStats mstats;
      PassManager pm(mlirMod.getContext());
      pm.addNestedPass<func::FuncOp>(kraftwerk::mba::createSimplifyMBAPass(mopts, &mstats));
      (void)pm.run(mlirMod);
      if (mstats.simplified > 0) {
        stats.mbaSimplified += mstats.simplified;
        roundChanged = true;
      }
    }
    if (opts.opaquePredicates) {
      for (auto f : mlirMod.getOps<func::FuncOp>()) {
        if (!f.isDeclaration())
          roundChanged |= eliminateOpaquePredicates(f, stats);
      }
    }
#endif

    simplifyWasmIR(mlirMod);
    if (!roundChanged)
      break;
  }

  return stats;
}
