//===- WasmToLLVM.cpp - Lower lifted Wasm MLIR to LLVM IR -----------------===//

#include "kraftwerk/Conversion/WasmToLLVM.h"
#include "kraftwerk/Dialect/VM/VMDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmOps.h"
#include "kraftwerk/Target/Wasm/LiftWasm.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstring>

using namespace mlir;
using namespace kraftwerk::wasm;
using namespace kraftwerk::wasmir;

namespace {

LLVM::LLVMFuncOp getOrDeclareLLVMFunc(ModuleOp mod, OpBuilder &b, Location loc,
                                      StringRef name,
                                      LLVM::LLVMFunctionType ty) {
  if (auto existing = mod.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return existing;
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(mod.getBody());
  return LLVM::LLVMFuncOp::create(b, loc, name, ty);
}

LLVM::GlobalOp getOrCreateMemGlobal(ModuleOp mod, OpBuilder &b, Location loc,
                                    uint32_t memIdx) {
  std::string name = memIdx == 0 ? "__wasm_memory"
                                 : ("__wasm_memory_" + std::to_string(memIdx));
  if (auto existing = mod.lookupSymbol<LLVM::GlobalOp>(name))
    return existing;
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(mod.getBody());
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  return LLVM::GlobalOp::create(b, loc, ptrTy, /*isConstant=*/false,
                                LLVM::Linkage::External, name, Attribute{});
}

LLVM::GlobalOp getOrCreateWasmGlobal(ModuleOp mod, const Module &wasmMod,
                                     OpBuilder &b, Location loc,
                                     uint32_t globalIdx, Type valTy) {
  std::string name = "__wasm_global_" + std::to_string(globalIdx);
  if (auto existing = mod.lookupSymbol<LLVM::GlobalOp>(name))
    return existing;
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(mod.getBody());
  Attribute initAttr;
  if (globalIdx >= wasmMod.importedGlobalCount) {
    uint32_t defIdx = globalIdx - wasmMod.importedGlobalCount;
    if (defIdx < wasmMod.globals.size()) {
      const Global &wg = wasmMod.globals[defIdx];
      if (auto it = dyn_cast<IntegerType>(valTy)) {
        if (auto c = wasmMod.evalConstU64(wg.init))
          initAttr = b.getIntegerAttr(it, static_cast<int64_t>(*c));
      } else if (auto ft = dyn_cast<FloatType>(valTy)) {
        if (!wg.init.empty() && wg.init[0].opcode == op::F32Const && ft.isF32()) {
          llvm::APFloat af(llvm::APFloat::IEEEsingle(),
                           llvm::APInt(32, static_cast<uint32_t>(wg.init[0].imm)));
          initAttr = b.getFloatAttr(ft, af);
        } else if (!wg.init.empty() && wg.init[0].opcode == op::F64Const && ft.isF64()) {
          llvm::APFloat af(llvm::APFloat::IEEEdouble(),
                           llvm::APInt(64, static_cast<uint64_t>(wg.init[0].imm)));
          initAttr = b.getFloatAttr(ft, af);
        }
      }
    }
  }
  LLVM::Linkage link = initAttr ? LLVM::Linkage::LinkonceODR : LLVM::Linkage::External;
  return LLVM::GlobalOp::create(b, loc, valTy, /*isConstant=*/false, link, name,
                                initAttr);
}

Value computeLinearPtr(ModuleOp mod, OpBuilder &b, Location loc, Value addr,
                       uint32_t memIdx, int64_t offset) {
  auto ptrTy = LLVM::LLVMPointerType::get(b.getContext());
  auto i64Ty = b.getI64Type();
  auto g = getOrCreateMemGlobal(mod, b, loc, memIdx);
  Value gAddr = LLVM::AddressOfOp::create(b, loc, g);
  Value base = LLVM::LoadOp::create(b, loc, ptrTy, gAddr);
  Value off64 = addr.getType().isInteger(64)
                    ? addr
                    : Value(LLVM::ZExtOp::create(b, loc, i64Ty, addr));
  if (offset != 0) {
    Value c = LLVM::ConstantOp::create(b, loc, i64Ty, b.getI64IntegerAttr(offset));
    off64 = LLVM::AddOp::create(b, loc, off64, c);
  }
  return LLVM::GEPOp::create(b, loc, ptrTy, b.getI8Type(), base, ValueRange{off64});
}

LLVM::LLVMFuncOp getTrapDecl(ModuleOp mod, OpBuilder &b, Location loc) {
  auto voidTy = LLVM::LLVMVoidType::get(b.getContext());
  return getOrDeclareLLVMFunc(mod, b, loc, "__wasm_trap",
                              LLVM::LLVMFunctionType::get(voidTy, {}));
}

/// Strips `!wasm.mem` from every function signature, block arguments, branch
/// operands, and returns so lowered LLVM functions have clean C signatures.
void stripMemTokens(ModuleOp mod) {
  MLIRContext *ctx = mod.getContext();
  auto isMem = [](Type t) { return isa<MemType>(t); };
  auto dummy = [&](OpBuilder &b, Location loc) -> Value {
    return UnrealizedConversionCastOp::create(b, loc, MemType::get(ctx), ValueRange{})
        .getResult(0);
  };

  for (auto f : mod.getOps<func::FuncOp>()) {
    if (f.isDeclaration())
      continue;
    FunctionType ft = f.getFunctionType();
    SmallVector<Type> newIns, newOuts;
    for (Type t : ft.getInputs())
      if (!isMem(t)) newIns.push_back(t);
    for (Type t : ft.getResults())
      if (!isMem(t)) newOuts.push_back(t);
    f.setType(FunctionType::get(ctx, newIns, newOuts));

    // Strip mem arguments from all blocks (starting from entry).
    Block &entry = f.front();
    OpBuilder eb = OpBuilder::atBlockBegin(&entry);
    Value fakeMem = dummy(eb, f.getLoc());
    for (int i = static_cast<int>(entry.getNumArguments()) - 1; i >= 0; --i) {
      if (isMem(entry.getArgument(i).getType())) {
        entry.getArgument(i).replaceAllUsesWith(fakeMem);
        entry.eraseArgument(i);
      }
    }
    for (Block &blk : llvm::drop_begin(f.getBlocks())) {
      for (int i = static_cast<int>(blk.getNumArguments()) - 1; i >= 0; --i) {
        if (isMem(blk.getArgument(i).getType())) {
          blk.getArgument(i).replaceAllUsesWith(fakeMem);
          SmallPtrSet<Block *, 8> seenPreds;
          for (auto it = blk.pred_begin(); it != blk.pred_end(); ++it) {
            if (!seenPreds.insert(*it).second)
              continue;
            if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator())) {
              for (unsigned si = 0; si < br->getNumSuccessors(); ++si)
                if (br->getSuccessor(si) == &blk)
                  br.getSuccessorOperands(si).erase(i);
            }
          }
          blk.eraseArgument(i);
        }
      }
    }
    // Strip mem from return ops.
    f.walk([&](func::ReturnOp ret) {
      SmallVector<Value> kept;
      for (Value v : ret.getOperands())
        if (!isMem(v.getType())) kept.push_back(v);
      ret->setOperands(kept);
    });
  }
}

/// Lowers `wasm.*` ops to LLVM dialect ops directly (before standard MLIR
/// Arith/Math/Vector/CF/Func -> LLVM dialect conversion).
void lowerWasmOps(ModuleOp mod, const Module &wasmMod) {
  MLIRContext *ctx = mod.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto voidTy = LLVM::LLVMVoidType::get(ctx);

  // Erase VM annotation markers cleanly before LLVM translation.
  SmallVector<Operation *> vmOps;
  mod.walk([&](Operation *op) {
    if (isa<kraftwerk::vm::EnterOp, kraftwerk::vm::InsnOp, kraftwerk::vm::ExitOp>(op))
      vmOps.push_back(op);
  });
  for (Operation *op : vmOps)
    op->erase();

  // Collect all wasm ops first so block splitting (for div traps / call_indirect)
  // doesn't invalidate iteration.
  SmallVector<Operation *> work;
  mod.walk([&](Operation *op) {
    if (op->getDialect() && op->getDialect()->getNamespace() == "wasm")
      work.push_back(op);
  });

  auto dummyMem = [&](OpBuilder &b, Location loc) -> Value {
    return UnrealizedConversionCastOp::create(b, loc, MemType::get(ctx), ValueRange{})
        .getResult(0);
  };

  for (Operation *op : work) {
    if (!op->getBlock())
      continue;
    OpBuilder b(op);
    Location loc = op->getLoc();

    if (auto ld = dyn_cast<LoadOp>(op)) {
      Value ptr = computeLinearPtr(mod, b, loc, ld.getAddr(), ld.getMemIdx(), ld.getOffset());
      Type resTy = ld.getType();
      int32_t w = ld.getLoadWidth();
      Value loaded;
      if (auto it = dyn_cast<IntegerType>(resTy); it && static_cast<int32_t>(it.getWidth()) > w) {
        Type narrow = b.getIntegerType(w);
        Value raw = LLVM::LoadOp::create(b, loc, narrow, ptr);
        loaded = ld.getIsSigned()
                     ? Value(arith::ExtSIOp::create(b, loc, resTy, raw))
                     : Value(arith::ExtUIOp::create(b, loc, resTy, raw));
      } else {
        loaded = LLVM::LoadOp::create(b, loc, resTy, ptr);
      }
      ld.replaceAllUsesWith(loaded);
      ld.erase();
    } else if (auto st = dyn_cast<StoreOp>(op)) {
      Value ptr = computeLinearPtr(mod, b, loc, st.getAddr(), st.getMemIdx(), st.getOffset());
      Value val = st.getValue();
      int32_t w = st.getStoreWidth();
      if (auto it = dyn_cast<IntegerType>(val.getType());
          it && static_cast<int32_t>(it.getWidth()) > w) {
        val = arith::TruncIOp::create(b, loc, b.getIntegerType(w), val);
      }
      LLVM::StoreOp::create(b, loc, val, ptr);
      st.replaceAllUsesWith(dummyMem(b, loc));
      st.erase();
    } else if (auto ms = dyn_cast<MemorySizeOp>(op)) {
      auto g = getOrCreateWasmGlobal(mod, wasmMod, b, loc, 0xFFFF0000u + ms.getMemIdx(), b.getI32Type());
      Value addr = LLVM::AddressOfOp::create(b, loc, g);
      ms.replaceAllUsesWith(LLVM::LoadOp::create(b, loc, b.getI32Type(), addr).getResult());
      ms.erase();
    } else if (auto mg = dyn_cast<MemoryGrowOp>(op)) {
      auto fn = getOrDeclareLLVMFunc(
          mod, b, loc, "__wasm_memory_grow",
          LLVM::LLVMFunctionType::get(b.getI32Type(), {b.getI32Type(), b.getI32Type()}));
      Value mid = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(mg.getMemIdx()));
      auto call = LLVM::CallOp::create(b, loc, fn, ValueRange{mid, mg.getDelta()});
      mg.getOldPages().replaceAllUsesWith(call.getResult());
      mg.getNewMem().replaceAllUsesWith(dummyMem(b, loc));
      mg.erase();
    } else if (auto mc = dyn_cast<MemoryCopyOp>(op)) {
      Value dst = computeLinearPtr(mod, b, loc, mc.getDst(), mc.getDstMem(), 0);
      Value src = computeLinearPtr(mod, b, loc, mc.getSrc(), mc.getSrcMem(), 0);
      Value len = LLVM::ZExtOp::create(b, loc, b.getI64Type(), mc.getLen());
      LLVM::MemmoveOp::create(b, loc, dst, src, len, /*isVolatile=*/false);
      mc.replaceAllUsesWith(dummyMem(b, loc));
      mc.erase();
    } else if (auto mf = dyn_cast<MemoryFillOp>(op)) {
      Value dst = computeLinearPtr(mod, b, loc, mf.getDst(), mf.getMemIdx(), 0);
      Value byte = arith::TruncIOp::create(b, loc, b.getI8Type(), mf.getVal());
      Value len = LLVM::ZExtOp::create(b, loc, b.getI64Type(), mf.getLen());
      LLVM::MemsetOp::create(b, loc, dst, byte, len, /*isVolatile=*/false);
      mf.replaceAllUsesWith(dummyMem(b, loc));
      mf.erase();
    } else if (auto gg = dyn_cast<GlobalGetOp>(op)) {
      Type ty = gg.getType();
      if (isa<FuncRefType, ExternRefType>(ty)) ty = ptrTy;
      auto g = getOrCreateWasmGlobal(mod, wasmMod, b, loc, gg.getGlobalIdx(), ty);
      Value addr = LLVM::AddressOfOp::create(b, loc, g);
      Value loaded = LLVM::LoadOp::create(b, loc, ty, addr);
      if (loaded.getType() != gg.getType())
        loaded = UnrealizedConversionCastOp::create(b, loc, gg.getType(), loaded).getResult(0);
      gg.replaceAllUsesWith(loaded);
      gg.erase();
    } else if (auto gs = dyn_cast<GlobalSetOp>(op)) {
      Value val = gs.getValue();
      Type ty = val.getType();
      if (isa<FuncRefType, ExternRefType>(ty)) {
        ty = ptrTy;
        val = UnrealizedConversionCastOp::create(b, loc, ptrTy, val).getResult(0);
      }
      auto g = getOrCreateWasmGlobal(mod, wasmMod, b, loc, gs.getGlobalIdx(), ty);
      Value addr = LLVM::AddressOfOp::create(b, loc, g);
      LLVM::StoreOp::create(b, loc, val, addr);
      gs.replaceAllUsesWith(dummyMem(b, loc));
      gs.erase();
    } else if (auto c = dyn_cast<kraftwerk::wasmir::CallOp>(op)) {
      SmallVector<Type> argTys, resTys;
      for (Value a : c.getArgs()) argTys.push_back(a.getType());
      for (Type t : c.getResults().getTypes()) resTys.push_back(t);
      auto calleeSym = c.getCallee();
      if (!mod.lookupSymbol<func::FuncOp>(calleeSym)) {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(mod.getBody());
        auto decl = func::FuncOp::create(b, loc, calleeSym,
                                         b.getFunctionType(argTys, resTys));
        decl.setPrivate();
      }
      auto fcall = func::CallOp::create(b, loc, calleeSym, resTys, c.getArgs());
      c.getNewMem().replaceAllUsesWith(dummyMem(b, loc));
      for (size_t i = 0; i < resTys.size(); ++i)
        c.getResults()[i].replaceAllUsesWith(fcall.getResult(i));
      c.erase();
    } else if (auto ci = dyn_cast<kraftwerk::wasmir::CallIndirectOp>(op)) {
      uint32_t tidx = ci.getTypeIdx();
      uint32_t tblIdx = ci.getTableIdx();
      SmallVector<Type> argTys, resTys;
      for (Value a : ci.getArgs()) argTys.push_back(a.getType());
      for (Type t : ci.getResults().getTypes()) resTys.push_back(t);

      // Collect matching table entries from active element segments.
      std::map<int32_t, uint32_t> entries;
      for (const ElemSegment &el : wasmMod.elements) {
        if (el.mode != ElemSegment::Mode::Active || el.tableIdx != tblIdx)
          continue;
        auto base = wasmMod.evalConstU64(el.offset);
        if (!base) continue;
        for (size_t i = 0; i < el.funcIndices.size(); ++i) {
          if (!el.funcIndices[i]) continue;
          uint32_t fi = *el.funcIndices[i];
          const FuncType *ft = wasmMod.funcType(fi);
          if (ft && tidx < wasmMod.types.size() && *ft == wasmMod.types[tidx])
            entries[static_cast<int32_t>(*base + i)] = fi;
        }
      }

      if (!entries.empty() && entries.size() <= 64) {
        // Inline a typed switch dispatch directly over matching table entries!
        Block *curBlk = ci->getBlock();
        Block *afterBlk = curBlk->splitBlock(ci);
        for (Type rt : resTys)
          afterBlk->addArgument(rt, loc);

        Block *trapBlk = new Block();
        curBlk->getParent()->push_back(trapBlk);
        b.setInsertionPointToStart(trapBlk);
        LLVM::CallOp::create(b, loc, getTrapDecl(mod, b, loc), ValueRange{});
        LLVM::UnreachableOp::create(b, loc);

        SmallVector<int32_t> caseVals;
        SmallVector<Block *> caseBlks;
        SmallVector<ValueRange> caseOps;
        for (const auto &[slot, fi] : entries) {
          Block *cb = new Block();
          curBlk->getParent()->push_back(cb);
          b.setInsertionPointToStart(cb);
          std::string cname = sanitizeWasmSymbol(wasmMod.funcDisplayName(fi), fi);
          if (!mod.lookupSymbol<func::FuncOp>(cname)) {
            OpBuilder::InsertionGuard g(b);
            b.setInsertionPointToStart(mod.getBody());
            auto decl = func::FuncOp::create(b, loc, cname,
                                             b.getFunctionType(argTys, resTys));
            decl.setPrivate();
          }
          auto fcall = func::CallOp::create(b, loc, cname, resTys, ci.getArgs());
          cf::BranchOp::create(b, loc, afterBlk, fcall.getResults());
          caseVals.push_back(slot);
          caseBlks.push_back(cb);
          caseOps.push_back(ValueRange{});
        }
        b.setInsertionPointToEnd(curBlk);
        cf::SwitchOp::create(b, loc, ci.getElemIdx(), trapBlk, ValueRange{},
                             caseVals, caseBlks, caseOps);

        b.setInsertionPointToStart(afterBlk);
        ci.getNewMem().replaceAllUsesWith(dummyMem(b, loc));
        for (size_t i = 0; i < resTys.size(); ++i)
          ci.getResults()[i].replaceAllUsesWith(afterBlk->getArgument(i));
        ci.erase();
      } else {
        // Fallback opaque runtime helper call for huge/dynamic tables.
        std::string hname = llvm::formatv("__wasm_call_indirect_t{0}", tidx).str();
        SmallVector<Type> hArgs{b.getI32Type()};
        hArgs.append(argTys.begin(), argTys.end());
        if (!mod.lookupSymbol<func::FuncOp>(hname)) {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPointToStart(mod.getBody());
          auto decl = func::FuncOp::create(b, loc, hname,
                                           b.getFunctionType(hArgs, resTys));
          decl.setPrivate();
        }
        SmallVector<Value> hVals{ci.getElemIdx()};
        hVals.append(ci.getArgs().begin(), ci.getArgs().end());
        auto fcall = func::CallOp::create(b, loc, hname, resTys, hVals);
        ci.getNewMem().replaceAllUsesWith(dummyMem(b, loc));
        for (size_t i = 0; i < resTys.size(); ++i)
          ci.getResults()[i].replaceAllUsesWith(fcall.getResult(i));
        ci.erase();
      }
    } else if (auto ds = dyn_cast<DivSOp>(op)) {
      Type ty = ds.getType();
      APInt c;
      if (matchPattern(ds.getRhs(), m_ConstantInt(&c)) && !c.isZero() && !c.isAllOnes()) {
        ds.replaceAllUsesWith(arith::DivSIOp::create(b, loc, ds.getLhs(), ds.getRhs()).getResult());
      } else {
        Value z = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 0));
        Value m1 = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, -1));
        Value minv = arith::ConstantOp::create(
            b, loc, b.getIntegerAttr(ty, APInt::getSignedMinValue(cast<IntegerType>(ty).getWidth())));
        Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ds.getRhs(), z);
        Value isMin = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ds.getLhs(), minv);
        Value isM1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ds.getRhs(), m1);
        Value traps = arith::OrIOp::create(b, loc, isZero, arith::AndIOp::create(b, loc, isMin, isM1));
        Block *cur = ds->getBlock();
        Block *cont = cur->splitBlock(ds);
        Block *trapBlk = new Block();
        cur->getParent()->push_back(trapBlk);
        b.setInsertionPointToEnd(cur);
        cf::CondBranchOp::create(b, loc, traps, trapBlk, cont);
        b.setInsertionPointToStart(trapBlk);
        LLVM::CallOp::create(b, loc, getTrapDecl(mod, b, loc), ValueRange{});
        LLVM::UnreachableOp::create(b, loc);
        b.setInsertionPoint(ds);
        ds.replaceAllUsesWith(arith::DivSIOp::create(b, loc, ds.getLhs(), ds.getRhs()).getResult());
      }
      ds.erase();
    } else if (auto du = dyn_cast<DivUOp>(op)) {
      Type ty = du.getType();
      APInt c;
      if (matchPattern(du.getRhs(), m_ConstantInt(&c)) && !c.isZero()) {
        du.replaceAllUsesWith(arith::DivUIOp::create(b, loc, du.getLhs(), du.getRhs()).getResult());
      } else {
        Value z = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 0));
        Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, du.getRhs(), z);
        Block *cur = du->getBlock();
        Block *cont = cur->splitBlock(du);
        Block *trapBlk = new Block();
        cur->getParent()->push_back(trapBlk);
        b.setInsertionPointToEnd(cur);
        cf::CondBranchOp::create(b, loc, isZero, trapBlk, cont);
        b.setInsertionPointToStart(trapBlk);
        LLVM::CallOp::create(b, loc, getTrapDecl(mod, b, loc), ValueRange{});
        LLVM::UnreachableOp::create(b, loc);
        b.setInsertionPoint(du);
        du.replaceAllUsesWith(arith::DivUIOp::create(b, loc, du.getLhs(), du.getRhs()).getResult());
      }
      du.erase();
    } else if (auto rs = dyn_cast<RemSOp>(op)) {
      Type ty = rs.getType();
      APInt c;
      if (matchPattern(rs.getRhs(), m_ConstantInt(&c)) && !c.isZero() && !c.isAllOnes()) {
        rs.replaceAllUsesWith(arith::RemSIOp::create(b, loc, rs.getLhs(), rs.getRhs()).getResult());
      } else {
        // Wasm rem_s: traps on 0; returns 0 on INT_MIN % -1.
        Value z = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 0));
        Value m1 = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, -1));
        Value one = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 1));
        Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rs.getRhs(), z);
        Block *cur = rs->getBlock();
        Block *cont = cur->splitBlock(rs);
        Block *trapBlk = new Block();
        cur->getParent()->push_back(trapBlk);
        b.setInsertionPointToEnd(cur);
        cf::CondBranchOp::create(b, loc, isZero, trapBlk, cont);
        b.setInsertionPointToStart(trapBlk);
        LLVM::CallOp::create(b, loc, getTrapDecl(mod, b, loc), ValueRange{});
        LLVM::UnreachableOp::create(b, loc);
        b.setInsertionPoint(rs);
        Value isM1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rs.getRhs(), m1);
        Value safeRhs = arith::SelectOp::create(b, loc, isM1, one, rs.getRhs());
        Value rawRem = arith::RemSIOp::create(b, loc, rs.getLhs(), safeRhs);
        rs.replaceAllUsesWith(arith::SelectOp::create(b, loc, isM1, z, rawRem).getResult());
      }
      rs.erase();
    } else if (auto ru = dyn_cast<RemUOp>(op)) {
      Type ty = ru.getType();
      APInt c;
      if (matchPattern(ru.getRhs(), m_ConstantInt(&c)) && !c.isZero()) {
        ru.replaceAllUsesWith(arith::RemUIOp::create(b, loc, ru.getLhs(), ru.getRhs()).getResult());
      } else {
        Value z = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 0));
        Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ru.getRhs(), z);
        Block *cur = ru->getBlock();
        Block *cont = cur->splitBlock(ru);
        Block *trapBlk = new Block();
        cur->getParent()->push_back(trapBlk);
        b.setInsertionPointToEnd(cur);
        cf::CondBranchOp::create(b, loc, isZero, trapBlk, cont);
        b.setInsertionPointToStart(trapBlk);
        LLVM::CallOp::create(b, loc, getTrapDecl(mod, b, loc), ValueRange{});
        LLVM::UnreachableOp::create(b, loc);
        b.setInsertionPoint(ru);
        ru.replaceAllUsesWith(arith::RemUIOp::create(b, loc, ru.getLhs(), ru.getRhs()).getResult());
      }
      ru.erase();
    } else if (auto rl = dyn_cast<RotlOp>(op)) {
      rl.replaceAllUsesWith(
          LLVM::FshlOp::create(b, loc, rl.getType(), rl.getLhs(), rl.getLhs(), rl.getRhs())
              .getResult());
      rl.erase();
    } else if (auto rr = dyn_cast<RotrOp>(op)) {
      rr.replaceAllUsesWith(
          LLVM::FshrOp::create(b, loc, rr.getType(), rr.getLhs(), rr.getLhs(), rr.getRhs())
              .getResult());
      rr.erase();
    } else if (auto tr = dyn_cast<TruncOp>(op)) {
      Type dstTy = tr.getType();
      Type srcTy = tr.getInput().getType();
      unsigned w = cast<IntegerType>(dstTy).getWidth();
      bool isS = tr.getIsSigned();
      Value x = tr.getInput();
      if (tr.getSaturating()) {
        // Exact IEEE-754 saturating conversion: NaN -> 0, out-of-range -> min/max.
        double lo = isS ? (w == 32 ? -2147483648.0 : -9223372036854775808.0) : 0.0;
        double hi = isS ? (w == 32 ? 2147483648.0 : 9223372036854775808.0)
                        : (w == 32 ? 4294967296.0 : 18446744073709551616.0);
        Value fLo = arith::ConstantOp::create(b, loc, b.getFloatAttr(srcTy, lo));
        Value fHi = arith::ConstantOp::create(b, loc, b.getFloatAttr(srcTy, hi));
        Value isNaN = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, x, x);
        Value tooLo = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLE, x, fLo);
        Value tooHi = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGE, x, fHi);
        Value fZero = arith::ConstantOp::create(b, loc, b.getFloatAttr(srcTy, 0.0));
        Value safe = arith::SelectOp::create(
            b, loc, arith::OrIOp::create(b, loc, isNaN, arith::OrIOp::create(b, loc, tooLo, tooHi)),
            fZero, x);
        Value conv = isS ? Value(arith::FPToSIOp::create(b, loc, dstTy, safe))
                         : Value(arith::FPToUIOp::create(b, loc, dstTy, safe));
        APInt minI = isS ? APInt::getSignedMinValue(w) : APInt::getZero(w);
        APInt maxI = isS ? APInt::getSignedMaxValue(w) : APInt::getMaxValue(w);
        Value iZero = arith::ConstantOp::create(b, loc, b.getIntegerAttr(dstTy, 0));
        Value iMin = arith::ConstantOp::create(b, loc, b.getIntegerAttr(dstTy, minI));
        Value iMax = arith::ConstantOp::create(b, loc, b.getIntegerAttr(dstTy, maxI));
        Value r = arith::SelectOp::create(b, loc, tooHi, iMax, conv);
        r = arith::SelectOp::create(b, loc, tooLo, iMin, r);
        r = arith::SelectOp::create(b, loc, isNaN, iZero, r);
        tr.replaceAllUsesWith(r);
      } else {
        Value conv = isS ? Value(arith::FPToSIOp::create(b, loc, dstTy, x))
                         : Value(arith::FPToUIOp::create(b, loc, dstTy, x));
        tr.replaceAllUsesWith(conv);
      }
      tr.erase();
    } else if (auto mn = dyn_cast<FMinOp>(op)) {
      mn.replaceAllUsesWith(arith::MinimumFOp::create(b, loc, mn.getLhs(), mn.getRhs()).getResult());
      mn.erase();
    } else if (auto mx = dyn_cast<FMaxOp>(op)) {
      mx.replaceAllUsesWith(arith::MaximumFOp::create(b, loc, mx.getLhs(), mx.getRhs()).getResult());
      mx.erase();
    } else if (auto tp = dyn_cast<TrapOp>(op)) {
      LLVM::CallOp::create(b, loc, getTrapDecl(mod, b, loc), ValueRange{});
      LLVM::UnreachableOp::create(b, loc);
      tp.erase();
    } else if (auto rn = dyn_cast<RefNullOp>(op)) {
      Value np = LLVM::ZeroOp::create(b, loc, ptrTy);
      rn.replaceAllUsesWith(UnrealizedConversionCastOp::create(b, loc, rn.getType(), np).getResult(0));
      rn.erase();
    } else if (auto rf = dyn_cast<RefFuncOp>(op)) {
      Value idxVal = arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(rf.getFuncIdx() + 1));
      Value v = LLVM::IntToPtrOp::create(b, loc, ptrTy, ValueRange{idxVal});
      rf.replaceAllUsesWith(UnrealizedConversionCastOp::create(b, loc, rf.getType(), v).getResult(0));
      rf.erase();
    } else if (auto rin = dyn_cast<RefIsNullOp>(op)) {
      Value p = UnrealizedConversionCastOp::create(b, loc, ptrTy, rin.getRef()).getResult(0);
      Value np = LLVM::ZeroOp::create(b, loc, ptrTy);
      Value eq = LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::eq, p, np);
      rin.replaceAllUsesWith(arith::ExtUIOp::create(b, loc, b.getI32Type(), eq).getResult());
      rin.erase();
    } else if (auto tg = dyn_cast<TableGetOp>(op)) {
      Value np = LLVM::ZeroOp::create(b, loc, ptrTy);
      tg.replaceAllUsesWith(UnrealizedConversionCastOp::create(b, loc, tg.getType(), np).getResult(0));
      tg.erase();
    } else if (auto ts = dyn_cast<TableSetOp>(op)) {
      ts.replaceAllUsesWith(dummyMem(b, loc));
      ts.erase();
    } else if (auto tsz = dyn_cast<TableSizeOp>(op)) {
      tsz.replaceAllUsesWith(arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0)).getResult());
      tsz.erase();
    } else if (isa<kraftwerk::vm::EnterOp, kraftwerk::vm::InsnOp, kraftwerk::vm::ExitOp>(op)) {
      op->erase();
    }
  }
  // Erase dead unrealized_conversion_cast ops left over from !wasm.mem stripping.
  SmallVector<Operation *> deadCasts;
  mod.walk([&](UnrealizedConversionCastOp castOp) {
    if (castOp.use_empty())
      deadCasts.push_back(castOp);
  });
  for (Operation *c : deadCasts)
    c->erase();
  (void)voidTy;
}

/// Emits `@__wasm_init_memory(ptr %mem)` in LLVM IR to copy all active data
/// segments into `%mem` and bind `@__wasm_memory` for host difftests.
void emitDataInitHelper(llvm::Module &m, const Module &wasmMod) {
  auto &ctx = m.getContext();
  auto *ptrTy = llvm::PointerType::getUnqual(ctx);
  auto *voidTy = llvm::Type::getVoidTy(ctx);
  auto *i8Ty = llvm::Type::getInt8Ty(ctx);
  auto *i64Ty = llvm::Type::getInt64Ty(ctx);

  // Ensure @__wasm_memory exists with LinkOnceODR definition.
  llvm::GlobalVariable *memGV = m.getGlobalVariable("__wasm_memory");
  if (!memGV) {
    memGV = new llvm::GlobalVariable(
        m, ptrTy, false, llvm::GlobalValue::LinkOnceODRLinkage,
        llvm::ConstantPointerNull::get(ptrTy), "__wasm_memory");
  } else if (memGV->isDeclaration()) {
    memGV->setInitializer(llvm::ConstantPointerNull::get(ptrTy));
    memGV->setLinkage(llvm::GlobalValue::LinkOnceODRLinkage);
  }

  // Ensure any external __wasm_global_N has a definition if it was declared.
  for (llvm::GlobalVariable &gv : m.globals()) {
    if (gv.getName().starts_with("__wasm_global_") && gv.isDeclaration()) {
      gv.setInitializer(llvm::Constant::getNullValue(gv.getValueType()));
      gv.setLinkage(llvm::GlobalValue::LinkOnceODRLinkage);
    }
  }

  auto *fnTy = llvm::FunctionType::get(voidTy, {ptrTy}, false);
  auto *fn = llvm::Function::Create(fnTy, llvm::GlobalValue::ExternalLinkage,
                                    "__wasm_init_memory", m);
  auto *bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  llvm::IRBuilder<> irb(bb);
  llvm::Value *memArg = fn->getArg(0);
  irb.CreateStore(memArg, memGV);

  for (size_t i = 0; i < wasmMod.dataSegments.size(); ++i) {
    const DataSegment &seg = wasmMod.dataSegments[i];
    if (seg.passive || seg.memIdx != 0 || seg.bytes.empty())
      continue;
    auto base = wasmMod.evalConstU64(seg.offset);
    if (!base) continue;
    auto *dataConst = llvm::ConstantDataArray::get(ctx, seg.bytes);
    auto *dataGV = new llvm::GlobalVariable(
        m, dataConst->getType(), true, llvm::GlobalValue::PrivateLinkage,
        dataConst, "__wasm_data_" + std::to_string(i));
    llvm::Value *dst = irb.CreateGEP(i8Ty, memArg, llvm::ConstantInt::get(i64Ty, *base));
    irb.CreateMemCpy(dst, llvm::MaybeAlign(1), dataGV, llvm::MaybeAlign(1),
                     seg.bytes.size());
  }
  irb.CreateRetVoid();
}

} // namespace

void kraftwerk::wasm::optimizeLLVMModule(llvm::Module &m) {
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2);
  MPM.run(m, MAM);
}

llvm::Expected<std::unique_ptr<llvm::Module>>
kraftwerk::wasm::translateWasmToLLVM(ModuleOp srcMod, const Module &wasmMod,
                                     llvm::LLVMContext &llvmCtx,
                                     const WasmToLLVMOptions &opts) {
  MLIRContext *ctx = srcMod.getContext();
  registerBuiltinDialectTranslation(*ctx);
  registerLLVMDialectTranslation(*ctx);

  OwningOpRef<ModuleOp> cloned = cast<ModuleOp>(srcMod->clone());
  stripMemTokens(*cloned);
  lowerWasmOps(*cloned, wasmMod);

  LLVMTypeConverter tc(ctx);
  tc.addConversion([&](MemType) { return LLVM::LLVMPointerType::get(ctx); });
  tc.addConversion([&](FuncRefType) { return LLVM::LLVMPointerType::get(ctx); });
  tc.addConversion([&](ExternRefType) { return LLVM::LLVMPointerType::get(ctx); });

  RewritePatternSet patterns(ctx);
  arith::populateArithToLLVMConversionPatterns(tc, patterns);
  populateMathToLLVMConversionPatterns(tc, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(tc, patterns);
  populateFuncToLLVMConversionPatterns(tc, patterns);
  populateVectorToLLVMConversionPatterns(tc, patterns);

  LLVMConversionTarget target(*ctx);
  target.addLegalOp<ModuleOp>();
  target.addLegalDialect<LLVM::LLVMDialect>();
  if (failed(applyFullConversion(*cloned, target, std::move(patterns))))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "failed to convert Wasm MLIR to LLVM dialect");

  auto llvmMod = translateModuleToLLVMIR(*cloned, llvmCtx);
  if (!llvmMod)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "failed to translate MLIR LLVM dialect to LLVM IR");

  if (opts.emitDataInit)
    emitDataInitHelper(*llvmMod, wasmMod);

  if (llvm::verifyModule(*llvmMod, &llvm::errs()))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "translated Wasm LLVM module failed verification");

  if (opts.optimize)
    optimizeLLVMModule(*llvmMod);

  return llvmMod;
}
