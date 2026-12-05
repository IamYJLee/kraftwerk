//===- LiftWasm.cpp - WebAssembly stack-to-SSA MLIR lifter ----------------===//

#include "kraftwerk/Target/Wasm/LiftWasm.h"
#include "kraftwerk/Dialect/VM/VMDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"

#include <cctype>
#include <cstring>

using namespace mlir;
using namespace kraftwerk::wasm;
using namespace kraftwerk::wasmir;

void kraftwerk::wasm::registerWasmDialects(MLIRContext &ctx) {
  ctx.getOrLoadDialect<WasmDialect>();
  ctx.getOrLoadDialect<kraftwerk::vm::VMDialect>();
  ctx.getOrLoadDialect<func::FuncDialect>();
  ctx.getOrLoadDialect<arith::ArithDialect>();
  ctx.getOrLoadDialect<math::MathDialect>();
  ctx.getOrLoadDialect<vector::VectorDialect>();
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  ctx.getOrLoadDialect<LLVM::LLVMDialect>();
}

std::string kraftwerk::wasm::sanitizeWasmSymbol(llvm::StringRef name,
                                                uint32_t funcIdx) {
  if (name.empty())
    return "func_" + std::to_string(funcIdx);
  std::string out;
  out.reserve(name.size() + 4);
  if (std::isdigit(static_cast<unsigned char>(name[0])))
    out += "f_";
  for (char c : name) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_')
      out += c;
    else
      out += '_';
  }
  return out;
}

namespace {

Type toMLIRType(OpBuilder &b, ValType vt) {
  switch (vt) {
  case ValType::I32:
    return b.getI32Type();
  case ValType::I64:
    return b.getI64Type();
  case ValType::F32:
    return b.getF32Type();
  case ValType::F64:
    return b.getF64Type();
  case ValType::V128:
    return VectorType::get({16}, b.getI8Type());
  case ValType::FuncRef:
    return FuncRefType::get(b.getContext());
  case ValType::ExternRef:
    return ExternRefType::get(b.getContext());
  case ValType::Empty:
    return Type();
  }
  return Type();
}

Value zeroValue(OpBuilder &b, Location loc, Type ty) {
  if (auto it = dyn_cast<IntegerType>(ty))
    return arith::ConstantOp::create(b, loc, b.getIntegerAttr(it, 0));
  if (auto ft = dyn_cast<FloatType>(ty))
    return arith::ConstantOp::create(b, loc, b.getFloatAttr(ft, 0.0));
  if (auto vt = dyn_cast<VectorType>(ty))
    return arith::ConstantOp::create(b, loc, b.getZeroAttr(vt));
  return RefNullOp::create(b, loc, ty);
}

Value maskShiftCount(OpBuilder &b, Location loc, Value amt, Type ty) {
  unsigned bits = cast<IntegerType>(ty).getWidth();
  Value mask = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, bits - 1));
  return arith::AndIOp::create(b, loc, amt, mask);
}

enum class FrameKind { Func, Block, Loop, If };

struct ControlFrame {
  FrameKind kind = FrameKind::Block;
  SmallVector<Type> paramTypes;
  SmallVector<Type> resultTypes;
  size_t stackHeight = 0;
  Block *branchBlock = nullptr; // Loop: header; Block/If/Func: exit
  Block *exitBlock = nullptr;   // Continuation after `end`
  Block *elseBlock = nullptr;   // If only
  bool hasElse = false;
  bool unreachable = false;     // Current branch is unreachable (polymorphic stack)
  bool branchReachable = false; // At least one live edge targets exitBlock
  SmallVector<Value> savedLocals; // Entry locals for If's Else arm
  Value savedMem;                 // Entry mem for If's Else arm
  SmallVector<Value> savedParams; // Block params for If's Else arm
};

struct FuncLifter {
  const Module &mod;
  uint32_t funcIdx;
  const FuncBody &fn;
  const FuncType &ft;
  OpBuilder &b;
  func::FuncOp funcOp;
  Type memTy;

  SmallVector<Type> localTypes;
  SmallVector<Value> locals;
  Value curMem;
  SmallVector<Value> stack;
  std::vector<ControlFrame> frames;

  FuncLifter(const Module &m, uint32_t fidx, const FuncBody &body,
             const FuncType &type, OpBuilder &builder, func::FuncOp fop)
      : mod(m), funcIdx(fidx), fn(body), ft(type), b(builder), funcOp(fop),
        memTy(MemType::get(builder.getContext())) {}

  Location locOf(const Insn &ins) {
    return NameLoc::get(b.getStringAttr(llvm::formatv("0x{0:x-}", ins.offset).str()));
  }

  /// Appends (all locals, !wasm.mem, extraTypes...) as arguments of `blk`.
  void populateStateBlockArgs(Block *blk, ArrayRef<Type> extraTypes, Location loc) {
    for (Type lt : localTypes)
      blk->addArgument(lt, loc);
    blk->addArgument(memTy, loc);
    for (Type et : extraTypes)
      blk->addArgument(et, loc);
  }

  /// Packs (current locals, curMem, extraVals...) to branch to a state block.
  SmallVector<Value> packStateArgs(ArrayRef<Value> extraVals) {
    SmallVector<Value> out;
    out.reserve(locals.size() + 1 + extraVals.size());
    out.append(locals.begin(), locals.end());
    out.push_back(curMem);
    out.append(extraVals.begin(), extraVals.end());
    return out;
  }

  /// Unpacks (locals, curMem, extraVals...) from a state block's arguments.
  SmallVector<Value> unpackStateArgs(Block *blk) {
    size_t nLoc = localTypes.size();
    locals.clear();
    for (size_t i = 0; i < nLoc; ++i)
      locals.push_back(blk->getArgument(i));
    curMem = blk->getArgument(nLoc);
    SmallVector<Value> extra;
    for (size_t i = nLoc + 1; i < blk->getNumArguments(); ++i)
      extra.push_back(blk->getArgument(i));
    return extra;
  }

  Value popVal(Type expected, Location loc) {
    size_t floor = frames.empty() ? 0 : frames.back().stackHeight;
    if (!stack.empty() && stack.size() > floor) {
      Value v = stack.back();
      stack.pop_back();
      return v;
    }
    return zeroValue(b, loc, expected ? expected : b.getI32Type());
  }

  Value popAny(Location loc) { return popVal(b.getI32Type(), loc); }

  void pushVal(Value v) { stack.push_back(v); }

  SmallVector<Value> popN(ArrayRef<Type> types, Location loc) {
    SmallVector<Value> vals(types.size());
    for (int i = static_cast<int>(types.size()) - 1; i >= 0; --i)
      vals[i] = popVal(types[i], loc);
    return vals;
  }

  SmallVector<Value> peekN(ArrayRef<Type> types, Location loc) {
    SmallVector<Value> vals(types.size());
    size_t n = types.size();
    size_t base = frames.back().stackHeight;
    size_t avail = stack.size() > base ? stack.size() - base : 0;
    for (size_t i = 0; i < n; ++i) {
      if (i < avail)
        vals[i] = stack[stack.size() - n + i];
      else
        vals[i] = zeroValue(b, loc, types[i]);
    }
    return vals;
  }

  void decodeBlockType(int64_t bt, SmallVector<Type> &params,
                       SmallVector<Type> &results) {
    if (bt == -64)
      return;
    if (bt < 0) {
      results.push_back(toMLIRType(b, static_cast<ValType>(bt & 0x7F)));
      return;
    }
    uint32_t tidx = static_cast<uint32_t>(bt);
    if (tidx < mod.types.size()) {
      for (ValType p : mod.types[tidx].params)
        params.push_back(toMLIRType(b, p));
      for (ValType r : mod.types[tidx].results)
        results.push_back(toMLIRType(b, r));
    }
  }

  ControlFrame &targetFrame(uint32_t depth) {
    if (depth >= frames.size())
      return frames.front();
    return frames[frames.size() - 1 - depth];
  }

  ArrayRef<Type> branchArity(const ControlFrame &f) {
    return f.kind == FrameKind::Loop ? ArrayRef<Type>(f.paramTypes)
                                     : ArrayRef<Type>(f.resultTypes);
  }

  Value castVec(Value v, VectorType target, Location loc) {
    if (v.getType() == target)
      return v;
    return vector::BitCastOp::create(b, loc, target, v);
  }

  llvm::Error lift() {
    Location fLoc = NameLoc::get(b.getStringAttr(llvm::formatv("0x{0:x}", fn.fileOffset).str()));
    Block *entry = funcOp.addEntryBlock();
    b.setInsertionPointToStart(entry);

    curMem = entry->getArgument(0);
    for (size_t i = 0; i < ft.params.size(); ++i) {
      Type ty = toMLIRType(b, ft.params[i]);
      localTypes.push_back(ty);
      locals.push_back(entry->getArgument(i + 1));
    }
    for (ValType lt : fn.locals) {
      Type ty = toMLIRType(b, lt);
      localTypes.push_back(ty);
      locals.push_back(zeroValue(b, fLoc, ty));
    }

    // Root function frame
    ControlFrame root;
    root.kind = FrameKind::Func;
    for (ValType r : ft.results)
      root.resultTypes.push_back(toMLIRType(b, r));
    root.stackHeight = 0;
    root.exitBlock = new Block();
    populateStateBlockArgs(root.exitBlock, root.resultTypes, fLoc);
    root.branchBlock = root.exitBlock;
    frames.push_back(std::move(root));

    for (const Insn &ins : fn.insns) {
      Location loc = locOf(ins);
      bool unreach = frames.back().unreachable;

      // Control structure opcodes must always be processed to keep frame balance.
      if (ins.opcode == op::Block || ins.opcode == op::Loop || ins.opcode == op::If) {
        SmallVector<Type> pTys, rTys;
        decodeBlockType(ins.imm, pTys, rTys);

        ControlFrame cf;
        cf.kind = ins.opcode == op::Block ? FrameKind::Block
                  : ins.opcode == op::Loop ? FrameKind::Loop
                                           : FrameKind::If;
        cf.paramTypes = pTys;
        cf.resultTypes = rTys;

        Value cond;
        if (ins.opcode == op::If && !unreach)
          cond = popVal(b.getI32Type(), loc);
        SmallVector<Value> params;
        if (!unreach)
          params = popN(pTys, loc);

        cf.stackHeight = stack.size();
        cf.exitBlock = new Block();
        populateStateBlockArgs(cf.exitBlock, rTys, loc);

        if (unreach) {
          cf.unreachable = true;
          cf.branchBlock = cf.exitBlock;
          frames.push_back(std::move(cf));
          continue;
        }

        if (ins.opcode == op::Block) {
          cf.branchBlock = cf.exitBlock;
          for (Value v : params) pushVal(v);
        } else if (ins.opcode == op::Loop) {
          Block *header = new Block();
          funcOp.getBody().push_back(header);
          populateStateBlockArgs(header, pTys, loc);
          auto args = packStateArgs(params);
          cf::BranchOp::create(b, loc, header, args);
          b.setInsertionPointToStart(header);
          auto unpacked = unpackStateArgs(header);
          for (Value v : unpacked) pushVal(v);
          cf.branchBlock = header;
        } else { // If
          cf.branchBlock = cf.exitBlock;
          Block *thenBlk = new Block();
          Block *elseBlk = new Block();
          funcOp.getBody().push_back(thenBlk);
          funcOp.getBody().push_back(elseBlk);
          populateStateBlockArgs(thenBlk, pTys, loc);
          populateStateBlockArgs(elseBlk, pTys, loc);
          Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
          Value isTrue = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, cond, zero);
          auto args = packStateArgs(params);
          cf::CondBranchOp::create(b, loc, isTrue, thenBlk, args, elseBlk, args);
          b.setInsertionPointToStart(thenBlk);
          auto unpacked = unpackStateArgs(thenBlk);
          for (Value v : unpacked) pushVal(v);
          cf.elseBlock = elseBlk;
        }
        frames.push_back(std::move(cf));
        continue;
      }

      if (ins.opcode == op::Else) {
        if (frames.size() <= 1 || frames.back().kind != FrameKind::If)
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "unmatched else");
        ControlFrame &cf = frames.back();
        if (!cf.unreachable) {
          auto res = popN(cf.resultTypes, loc);
          cf::BranchOp::create(b, loc, cf.exitBlock, packStateArgs(res));
          cf.branchReachable = true;
        }
        stack.truncate(cf.stackHeight);
        cf.hasElse = true;
        if (cf.elseBlock) {
          b.setInsertionPointToStart(cf.elseBlock);
          auto unpacked = unpackStateArgs(cf.elseBlock);
          for (Value v : unpacked) pushVal(v);
          cf.unreachable = false;
        } else {
          cf.unreachable = true;
        }
        continue;
      }

      if (ins.opcode == op::End) {
        if (frames.empty())
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "unmatched end");
        SmallVector<Value> fallthroughRes;
        if (!frames.back().unreachable)
          fallthroughRes = popN(frames.back().resultTypes, loc);
        ControlFrame cf = std::move(frames.back());
        frames.pop_back();

        if (!cf.unreachable) {
          cf::BranchOp::create(b, loc, cf.exitBlock, packStateArgs(fallthroughRes));
          cf.branchReachable = true;
        }
        if (cf.kind == FrameKind::If && !cf.hasElse && cf.elseBlock) {
          // Implicit empty else passes params straight to exitBlock
          b.setInsertionPointToStart(cf.elseBlock);
          auto unpacked = unpackStateArgs(cf.elseBlock);
          cf::BranchOp::create(b, loc, cf.exitBlock, packStateArgs(unpacked));
          cf.branchReachable = true;
        }

        stack.truncate(cf.stackHeight);

        if (frames.empty()) {
          // End of function
          if (cf.branchReachable) {
            funcOp.getBody().push_back(cf.exitBlock);
            b.setInsertionPointToStart(cf.exitBlock);
            auto res = unpackStateArgs(cf.exitBlock);
            SmallVector<Value> retVals;
            retVals.push_back(curMem);
            retVals.append(res.begin(), res.end());
            func::ReturnOp::create(b, loc, retVals);
          } else {
            delete cf.exitBlock;
          }
          break;
        }

        if (cf.branchReachable) {
          funcOp.getBody().push_back(cf.exitBlock);
          b.setInsertionPointToStart(cf.exitBlock);
          auto unpacked = unpackStateArgs(cf.exitBlock);
          for (Value v : unpacked) pushVal(v);
          frames.back().unreachable = false;
        } else {
          delete cf.exitBlock;
          frames.back().unreachable = true;
        }
        continue;
      }

      if (unreach)
        continue;

      // Live instruction lifting
      switch (ins.opcode) {
      case op::Nop:
        break;
      case op::Unreachable:
        TrapOp::create(b, loc);
        frames.back().unreachable = true;
        break;
      case op::Br: {
        ControlFrame &tf = targetFrame(static_cast<uint32_t>(ins.imm));
        auto vals = popN(branchArity(tf), loc);
        cf::BranchOp::create(b, loc, tf.branchBlock, packStateArgs(vals));
        if (tf.kind != FrameKind::Loop)
          tf.branchReachable = true;
        frames.back().unreachable = true;
        break;
      }
      case op::BrIf: {
        Value cond = popVal(b.getI32Type(), loc);
        ControlFrame &tf = targetFrame(static_cast<uint32_t>(ins.imm));
        auto vals = peekN(branchArity(tf), loc);
        Block *cont = new Block();
        funcOp.getBody().push_back(cont);
        Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        Value isTrue = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, cond, zero);
        cf::CondBranchOp::create(b, loc, isTrue, tf.branchBlock, packStateArgs(vals),
                                 cont, ValueRange{});
        if (tf.kind != FrameKind::Loop)
          tf.branchReachable = true;
        b.setInsertionPointToStart(cont);
        break;
      }
      case op::BrTable: {
        Value idx = popVal(b.getI32Type(), loc);
        const auto &tbl = fn.brTables[static_cast<size_t>(ins.imm)];
        ControlFrame &defFrame = targetFrame(tbl.defaultTarget);
        auto arity = branchArity(defFrame);
        auto vals = popN(arity, loc);
        auto stateArgs = packStateArgs(vals);

        SmallVector<int32_t> caseVals;
        SmallVector<Block *> caseDests;
        SmallVector<ValueRange> caseOperands;
        for (size_t i = 0; i < tbl.targets.size(); ++i) {
          ControlFrame &tf = targetFrame(tbl.targets[i]);
          if (tf.kind != FrameKind::Loop)
            tf.branchReachable = true;
          caseVals.push_back(static_cast<int32_t>(i));
          caseDests.push_back(tf.branchBlock);
          caseOperands.push_back(stateArgs);
        }
        if (defFrame.kind != FrameKind::Loop)
          defFrame.branchReachable = true;
        cf::SwitchOp::create(b, loc, idx, defFrame.branchBlock, stateArgs,
                             caseVals, caseDests, caseOperands);
        frames.back().unreachable = true;
        break;
      }
      case op::Return: {
        ControlFrame &rf = frames.front();
        auto vals = popN(rf.resultTypes, loc);
        cf::BranchOp::create(b, loc, rf.exitBlock, packStateArgs(vals));
        rf.branchReachable = true;
        frames.back().unreachable = true;
        break;
      }
      case op::Call:
      case op::ReturnCall: {
        uint32_t calleeIdx = static_cast<uint32_t>(ins.imm);
        const FuncType *cft = mod.funcType(calleeIdx);
        if (!cft)
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "invalid call target");
        SmallVector<Type> pTys, rTys;
        for (ValType p : cft->params) pTys.push_back(toMLIRType(b, p));
        for (ValType r : cft->results) rTys.push_back(toMLIRType(b, r));
        auto args = popN(pTys, loc);
        std::string cname = sanitizeWasmSymbol(mod.funcDisplayName(calleeIdx), calleeIdx);
        auto call = kraftwerk::wasmir::CallOp::create(
            b, loc, memTy, rTys, curMem, b.getStringAttr(cname),
            b.getI32IntegerAttr(calleeIdx), args);
        curMem = call.getNewMem();
        if (ins.opcode == op::ReturnCall) {
          ControlFrame &rf = frames.front();
          SmallVector<Value> rvals(call.getResults().begin(), call.getResults().end());
          cf::BranchOp::create(b, loc, rf.exitBlock, packStateArgs(rvals));
          rf.branchReachable = true;
          frames.back().unreachable = true;
        } else {
          for (Value r : call.getResults()) pushVal(r);
        }
        break;
      }
      case op::CallIndirect:
      case op::ReturnCallIndirect: {
        uint32_t tidx = static_cast<uint32_t>(ins.imm);
        uint32_t tblIdx = static_cast<uint32_t>(ins.imm2);
        if (tidx >= mod.types.size())
          return llvm::createStringError(llvm::inconvertibleErrorCode(), "invalid call_indirect type");
        const FuncType &cft = mod.types[tidx];
        Value elemIdx = popVal(b.getI32Type(), loc);
        SmallVector<Type> pTys, rTys;
        for (ValType p : cft.params) pTys.push_back(toMLIRType(b, p));
        for (ValType r : cft.results) rTys.push_back(toMLIRType(b, r));
        auto args = popN(pTys, loc);
        auto call = kraftwerk::wasmir::CallIndirectOp::create(
            b, loc, memTy, rTys, curMem, elemIdx,
            b.getI32IntegerAttr(tidx), b.getI32IntegerAttr(tblIdx), args);
        curMem = call.getNewMem();
        if (ins.opcode == op::ReturnCallIndirect) {
          ControlFrame &rf = frames.front();
          SmallVector<Value> rvals(call.getResults().begin(), call.getResults().end());
          cf::BranchOp::create(b, loc, rf.exitBlock, packStateArgs(rvals));
          rf.branchReachable = true;
          frames.back().unreachable = true;
        } else {
          for (Value r : call.getResults()) pushVal(r);
        }
        break;
      }
      case op::Drop:
        (void)popAny(loc);
        break;
      case op::Select:
      case op::SelectT: {
        Value cond = popVal(b.getI32Type(), loc);
        Value v2 = popAny(loc);
        Value v1 = popVal(v2.getType(), loc);
        Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
        Value isTrue = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, cond, zero);
        pushVal(arith::SelectOp::create(b, loc, isTrue, v1, v2));
        break;
      }
      case op::LocalGet: {
        uint32_t idx = static_cast<uint32_t>(ins.imm);
        pushVal(idx < locals.size() ? locals[idx] : zeroValue(b, loc, b.getI32Type()));
        break;
      }
      case op::LocalSet: {
        uint32_t idx = static_cast<uint32_t>(ins.imm);
        Type ty = idx < localTypes.size() ? localTypes[idx] : b.getI32Type();
        Value v = popVal(ty, loc);
        if (idx < locals.size())
          locals[idx] = v;
        break;
      }
      case op::LocalTee: {
        uint32_t idx = static_cast<uint32_t>(ins.imm);
        Type ty = idx < localTypes.size() ? localTypes[idx] : b.getI32Type();
        Value v = popVal(ty, loc);
        if (idx < locals.size())
          locals[idx] = v;
        pushVal(v);
        break;
      }
      case op::GlobalGet: {
        uint32_t gidx = static_cast<uint32_t>(ins.imm);
        ValType vt = mod.globalValType(gidx).value_or(ValType::I32);
        pushVal(GlobalGetOp::create(b, loc, toMLIRType(b, vt), curMem,
                                    b.getI32IntegerAttr(gidx)));
        break;
      }
      case op::GlobalSet: {
        uint32_t gidx = static_cast<uint32_t>(ins.imm);
        ValType vt = mod.globalValType(gidx).value_or(ValType::I32);
        Value v = popVal(toMLIRType(b, vt), loc);
        curMem = GlobalSetOp::create(b, loc, memTy, curMem,
                                     b.getI32IntegerAttr(gidx), v);
        break;
      }
      case op::TableGet: {
        Value idx = popVal(b.getI32Type(), loc);
        pushVal(TableGetOp::create(b, loc, FuncRefType::get(b.getContext()),
                                   curMem, idx, b.getI32IntegerAttr(ins.imm)));
        break;
      }
      case op::TableSet: {
        Value v = popAny(loc);
        Value idx = popVal(b.getI32Type(), loc);
        curMem = TableSetOp::create(b, loc, memTy, curMem, idx, v,
                                    b.getI32IntegerAttr(ins.imm));
        break;
      }
      case op::RefNull:
        pushVal(RefNullOp::create(b, loc, toMLIRType(b, static_cast<ValType>(ins.imm))));
        break;
      case op::RefFunc:
        pushVal(RefFuncOp::create(b, loc, FuncRefType::get(b.getContext()),
                                  b.getI32IntegerAttr(ins.imm)));
        break;
      case op::RefIsNull: {
        Value v = popAny(loc);
        pushVal(RefIsNullOp::create(b, loc, b.getI32Type(), v));
        break;
      }

      // Loads
      case op::I32Load: case op::I64Load: case op::F32Load: case op::F64Load:
      case op::I32Load8S: case op::I32Load8U: case op::I32Load16S: case op::I32Load16U:
      case op::I64Load8S: case op::I64Load8U: case op::I64Load16S: case op::I64Load16U:
      case op::I64Load32S: case op::I64Load32U: {
        Value addr = popVal(b.getI32Type(), loc);
        Type resTy = b.getI32Type();
        int32_t width = 32;
        bool isSigned = false;
        switch (ins.opcode) {
        case op::I32Load: resTy = b.getI32Type(); width = 32; break;
        case op::I64Load: resTy = b.getI64Type(); width = 64; break;
        case op::F32Load: resTy = b.getF32Type(); width = 32; break;
        case op::F64Load: resTy = b.getF64Type(); width = 64; break;
        case op::I32Load8S: resTy = b.getI32Type(); width = 8; isSigned = true; break;
        case op::I32Load8U: resTy = b.getI32Type(); width = 8; isSigned = false; break;
        case op::I32Load16S: resTy = b.getI32Type(); width = 16; isSigned = true; break;
        case op::I32Load16U: resTy = b.getI32Type(); width = 16; isSigned = false; break;
        case op::I64Load8S: resTy = b.getI64Type(); width = 8; isSigned = true; break;
        case op::I64Load8U: resTy = b.getI64Type(); width = 8; isSigned = false; break;
        case op::I64Load16S: resTy = b.getI64Type(); width = 16; isSigned = true; break;
        case op::I64Load16U: resTy = b.getI64Type(); width = 16; isSigned = false; break;
        case op::I64Load32S: resTy = b.getI64Type(); width = 32; isSigned = true; break;
        case op::I64Load32U: resTy = b.getI64Type(); width = 32; isSigned = false; break;
        }
        pushVal(LoadOp::create(b, loc, resTy, curMem, addr,
                               b.getI32IntegerAttr(ins.memIdx()),
                               b.getI64IntegerAttr(ins.imm),
                               b.getI32IntegerAttr(width),
                               b.getBoolAttr(isSigned)));
        break;
      }

      // Stores
      case op::I32Store: case op::I64Store: case op::F32Store: case op::F64Store:
      case op::I32Store8: case op::I32Store16:
      case op::I64Store8: case op::I64Store16: case op::I64Store32: {
        Type valTy = b.getI32Type();
        int32_t width = 32;
        switch (ins.opcode) {
        case op::I32Store: valTy = b.getI32Type(); width = 32; break;
        case op::I64Store: valTy = b.getI64Type(); width = 64; break;
        case op::F32Store: valTy = b.getF32Type(); width = 32; break;
        case op::F64Store: valTy = b.getF64Type(); width = 64; break;
        case op::I32Store8: valTy = b.getI32Type(); width = 8; break;
        case op::I32Store16: valTy = b.getI32Type(); width = 16; break;
        case op::I64Store8: valTy = b.getI64Type(); width = 8; break;
        case op::I64Store16: valTy = b.getI64Type(); width = 16; break;
        case op::I64Store32: valTy = b.getI64Type(); width = 32; break;
        }
        Value val = popVal(valTy, loc);
        Value addr = popVal(b.getI32Type(), loc);
        curMem = StoreOp::create(b, loc, memTy, curMem, addr, val,
                                 b.getI32IntegerAttr(ins.memIdx()),
                                 b.getI64IntegerAttr(ins.imm),
                                 b.getI32IntegerAttr(width));
        break;
      }

      case op::MemorySize:
        pushVal(MemorySizeOp::create(b, loc, b.getI32Type(), curMem,
                                     b.getI32IntegerAttr(ins.imm)));
        break;
      case op::MemoryGrow: {
        Value delta = popVal(b.getI32Type(), loc);
        auto mg = MemoryGrowOp::create(b, loc, b.getI32Type(), memTy, curMem,
                                       delta, b.getI32IntegerAttr(ins.imm));
        curMem = mg.getNewMem();
        pushVal(mg.getOldPages());
        break;
      }
      case op::MemoryCopy: {
        Value len = popVal(b.getI32Type(), loc);
        Value src = popVal(b.getI32Type(), loc);
        Value dst = popVal(b.getI32Type(), loc);
        curMem = MemoryCopyOp::create(b, loc, memTy, curMem, dst, src, len,
                                      b.getI32IntegerAttr(ins.imm),
                                      b.getI32IntegerAttr(ins.imm2));
        break;
      }
      case op::MemoryFill: {
        Value len = popVal(b.getI32Type(), loc);
        Value val = popVal(b.getI32Type(), loc);
        Value dst = popVal(b.getI32Type(), loc);
        curMem = MemoryFillOp::create(b, loc, memTy, curMem, dst, val, len,
                                      b.getI32IntegerAttr(ins.imm));
        break;
      }

      // Constants
      case op::I32Const:
        pushVal(arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(static_cast<int32_t>(ins.imm))));
        break;
      case op::I64Const:
        pushVal(arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(ins.imm)));
        break;
      case op::F32Const: {
        llvm::APFloat af(llvm::APFloat::IEEEsingle(), llvm::APInt(32, static_cast<uint32_t>(ins.imm)));
        pushVal(arith::ConstantOp::create(b, loc, b.getFloatAttr(b.getF32Type(), af)));
        break;
      }
      case op::F64Const: {
        llvm::APFloat af(llvm::APFloat::IEEEdouble(), llvm::APInt(64, static_cast<uint64_t>(ins.imm)));
        pushVal(arith::ConstantOp::create(b, loc, b.getFloatAttr(b.getF64Type(), af)));
        break;
      }

      // Integer comparisons (result is i32 0/1)
      case op::I32Eqz: case op::I64Eqz: {
        Type ty = ins.opcode == op::I32Eqz ? b.getI32Type() : b.getI64Type();
        Value a = popVal(ty, loc);
        Value z = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 0));
        Value c = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, a, z);
        pushVal(arith::ExtUIOp::create(b, loc, b.getI32Type(), c));
        break;
      }
      case op::I32Eq: case op::I32Ne: case op::I32LtS: case op::I32LtU:
      case op::I32GtS: case op::I32GtU: case op::I32LeS: case op::I32LeU:
      case op::I32GeS: case op::I32GeU:
      case op::I64Eq: case op::I64Ne: case op::I64LtS: case op::I64LtU:
      case op::I64GtS: case op::I64GtU: case op::I64LeS: case op::I64LeU:
      case op::I64GeS: case op::I64GeU: {
        bool is64 = ins.opcode >= op::I64Eq;
        Type ty = is64 ? b.getI64Type() : b.getI32Type();
        uint16_t rel = ins.opcode - (is64 ? op::I64Eq : op::I32Eq);
        static const arith::CmpIPredicate preds[] = {
            arith::CmpIPredicate::eq,  arith::CmpIPredicate::ne,
            arith::CmpIPredicate::slt, arith::CmpIPredicate::ult,
            arith::CmpIPredicate::sgt, arith::CmpIPredicate::ugt,
            arith::CmpIPredicate::sle, arith::CmpIPredicate::ule,
            arith::CmpIPredicate::sge, arith::CmpIPredicate::uge,
        };
        Value rhs = popVal(ty, loc), lhs = popVal(ty, loc);
        Value c = arith::CmpIOp::create(b, loc, preds[rel], lhs, rhs);
        pushVal(arith::ExtUIOp::create(b, loc, b.getI32Type(), c));
        break;
      }

      // Float comparisons (ordered, except ne which is unordered-or-ne)
      case op::F32Eq: case op::F32Ne: case op::F32Lt: case op::F32Gt: case op::F32Le: case op::F32Ge:
      case op::F64Eq: case op::F64Ne: case op::F64Lt: case op::F64Gt: case op::F64Le: case op::F64Ge: {
        bool is64 = ins.opcode >= op::F64Eq;
        Type ty = is64 ? b.getF64Type() : b.getF32Type();
        uint16_t rel = ins.opcode - (is64 ? op::F64Eq : op::F32Eq);
        static const arith::CmpFPredicate preds[] = {
            arith::CmpFPredicate::OEQ, arith::CmpFPredicate::UNE,
            arith::CmpFPredicate::OLT, arith::CmpFPredicate::OGT,
            arith::CmpFPredicate::OLE, arith::CmpFPredicate::OGE,
        };
        Value rhs = popVal(ty, loc), lhs = popVal(ty, loc);
        Value c = arith::CmpFOp::create(b, loc, preds[rel], lhs, rhs);
        pushVal(arith::ExtUIOp::create(b, loc, b.getI32Type(), c));
        break;
      }

      // Integer unary & binary ops
      case op::I32Clz: case op::I64Clz: {
        Type ty = ins.opcode == op::I32Clz ? b.getI32Type() : b.getI64Type();
        pushVal(math::CountLeadingZerosOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::I32Ctz: case op::I64Ctz: {
        Type ty = ins.opcode == op::I32Ctz ? b.getI32Type() : b.getI64Type();
        pushVal(math::CountTrailingZerosOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::I32Popcnt: case op::I64Popcnt: {
        Type ty = ins.opcode == op::I32Popcnt ? b.getI32Type() : b.getI64Type();
        pushVal(math::CtPopOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::I32Add: case op::I64Add: {
        Type ty = ins.opcode == op::I32Add ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::AddIOp::create(b, loc, l, r));
        break;
      }
      case op::I32Sub: case op::I64Sub: {
        Type ty = ins.opcode == op::I32Sub ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::SubIOp::create(b, loc, l, r));
        break;
      }
      case op::I32Mul: case op::I64Mul: {
        Type ty = ins.opcode == op::I32Mul ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::MulIOp::create(b, loc, l, r));
        break;
      }
      case op::I32DivS: case op::I64DivS: {
        Type ty = ins.opcode == op::I32DivS ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(DivSOp::create(b, loc, ty, l, r));
        break;
      }
      case op::I32DivU: case op::I64DivU: {
        Type ty = ins.opcode == op::I32DivU ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(DivUOp::create(b, loc, ty, l, r));
        break;
      }
      case op::I32RemS: case op::I64RemS: {
        Type ty = ins.opcode == op::I32RemS ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(RemSOp::create(b, loc, ty, l, r));
        break;
      }
      case op::I32RemU: case op::I64RemU: {
        Type ty = ins.opcode == op::I32RemU ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(RemUOp::create(b, loc, ty, l, r));
        break;
      }
      case op::I32And: case op::I64And: {
        Type ty = ins.opcode == op::I32And ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::AndIOp::create(b, loc, l, r));
        break;
      }
      case op::I32Or: case op::I64Or: {
        Type ty = ins.opcode == op::I32Or ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::OrIOp::create(b, loc, l, r));
        break;
      }
      case op::I32Xor: case op::I64Xor: {
        Type ty = ins.opcode == op::I32Xor ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::XOrIOp::create(b, loc, l, r));
        break;
      }
      case op::I32Shl: case op::I64Shl: {
        Type ty = ins.opcode == op::I32Shl ? b.getI32Type() : b.getI64Type();
        Value r = maskShiftCount(b, loc, popVal(ty, loc), ty);
        Value l = popVal(ty, loc);
        pushVal(arith::ShLIOp::create(b, loc, l, r));
        break;
      }
      case op::I32ShrS: case op::I64ShrS: {
        Type ty = ins.opcode == op::I32ShrS ? b.getI32Type() : b.getI64Type();
        Value r = maskShiftCount(b, loc, popVal(ty, loc), ty);
        Value l = popVal(ty, loc);
        pushVal(arith::ShRSIOp::create(b, loc, l, r));
        break;
      }
      case op::I32ShrU: case op::I64ShrU: {
        Type ty = ins.opcode == op::I32ShrU ? b.getI32Type() : b.getI64Type();
        Value r = maskShiftCount(b, loc, popVal(ty, loc), ty);
        Value l = popVal(ty, loc);
        pushVal(arith::ShRUIOp::create(b, loc, l, r));
        break;
      }
      case op::I32Rotl: case op::I64Rotl: {
        Type ty = ins.opcode == op::I32Rotl ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(RotlOp::create(b, loc, ty, l, r));
        break;
      }
      case op::I32Rotr: case op::I64Rotr: {
        Type ty = ins.opcode == op::I32Rotr ? b.getI32Type() : b.getI64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(RotrOp::create(b, loc, ty, l, r));
        break;
      }

      // Float unary & binary ops
      case op::F32Abs: case op::F64Abs: {
        Type ty = ins.opcode == op::F32Abs ? b.getF32Type() : b.getF64Type();
        pushVal(math::AbsFOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Neg: case op::F64Neg: {
        Type ty = ins.opcode == op::F32Neg ? b.getF32Type() : b.getF64Type();
        pushVal(arith::NegFOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Ceil: case op::F64Ceil: {
        Type ty = ins.opcode == op::F32Ceil ? b.getF32Type() : b.getF64Type();
        pushVal(math::CeilOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Floor: case op::F64Floor: {
        Type ty = ins.opcode == op::F32Floor ? b.getF32Type() : b.getF64Type();
        pushVal(math::FloorOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Trunc: case op::F64Trunc: {
        Type ty = ins.opcode == op::F32Trunc ? b.getF32Type() : b.getF64Type();
        pushVal(math::TruncOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Nearest: case op::F64Nearest: {
        Type ty = ins.opcode == op::F32Nearest ? b.getF32Type() : b.getF64Type();
        pushVal(math::RoundEvenOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Sqrt: case op::F64Sqrt: {
        Type ty = ins.opcode == op::F32Sqrt ? b.getF32Type() : b.getF64Type();
        pushVal(math::SqrtOp::create(b, loc, popVal(ty, loc)));
        break;
      }
      case op::F32Add: case op::F64Add: {
        Type ty = ins.opcode == op::F32Add ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::AddFOp::create(b, loc, l, r));
        break;
      }
      case op::F32Sub: case op::F64Sub: {
        Type ty = ins.opcode == op::F32Sub ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::SubFOp::create(b, loc, l, r));
        break;
      }
      case op::F32Mul: case op::F64Mul: {
        Type ty = ins.opcode == op::F32Mul ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::MulFOp::create(b, loc, l, r));
        break;
      }
      case op::F32Div: case op::F64Div: {
        Type ty = ins.opcode == op::F32Div ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(arith::DivFOp::create(b, loc, l, r));
        break;
      }
      case op::F32Min: case op::F64Min: {
        Type ty = ins.opcode == op::F32Min ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(FMinOp::create(b, loc, ty, l, r));
        break;
      }
      case op::F32Max: case op::F64Max: {
        Type ty = ins.opcode == op::F32Max ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(FMaxOp::create(b, loc, ty, l, r));
        break;
      }
      case op::F32Copysign: case op::F64Copysign: {
        Type ty = ins.opcode == op::F32Copysign ? b.getF32Type() : b.getF64Type();
        Value r = popVal(ty, loc), l = popVal(ty, loc);
        pushVal(math::CopySignOp::create(b, loc, l, r));
        break;
      }

      // Conversions & sign extensions
      case op::I32WrapI64:
        pushVal(arith::TruncIOp::create(b, loc, b.getI32Type(), popVal(b.getI64Type(), loc)));
        break;
      case op::I64ExtendI32S:
        pushVal(arith::ExtSIOp::create(b, loc, b.getI64Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::I64ExtendI32U:
        pushVal(arith::ExtUIOp::create(b, loc, b.getI64Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::I32Extend8S: {
        Value t = arith::TruncIOp::create(b, loc, b.getI8Type(), popVal(b.getI32Type(), loc));
        pushVal(arith::ExtSIOp::create(b, loc, b.getI32Type(), t));
        break;
      }
      case op::I32Extend16S: {
        Value t = arith::TruncIOp::create(b, loc, b.getI16Type(), popVal(b.getI32Type(), loc));
        pushVal(arith::ExtSIOp::create(b, loc, b.getI32Type(), t));
        break;
      }
      case op::I64Extend8S: {
        Value t = arith::TruncIOp::create(b, loc, b.getI8Type(), popVal(b.getI64Type(), loc));
        pushVal(arith::ExtSIOp::create(b, loc, b.getI64Type(), t));
        break;
      }
      case op::I64Extend16S: {
        Value t = arith::TruncIOp::create(b, loc, b.getI16Type(), popVal(b.getI64Type(), loc));
        pushVal(arith::ExtSIOp::create(b, loc, b.getI64Type(), t));
        break;
      }
      case op::I64Extend32S: {
        Value t = arith::TruncIOp::create(b, loc, b.getI32Type(), popVal(b.getI64Type(), loc));
        pushVal(arith::ExtSIOp::create(b, loc, b.getI64Type(), t));
        break;
      }
      case op::I32TruncF32S: case op::I32TruncF32U:
      case op::I32TruncF64S: case op::I32TruncF64U:
      case op::I64TruncF32S: case op::I64TruncF32U:
      case op::I64TruncF64S: case op::I64TruncF64U:
      case op::I32TruncSatF32S: case op::I32TruncSatF32U:
      case op::I32TruncSatF64S: case op::I32TruncSatF64U:
      case op::I64TruncSatF32S: case op::I64TruncSatF32U:
      case op::I64TruncSatF64S: case op::I64TruncSatF64U: {
        bool sat = (ins.opcode & 0xFF00) == op::PrefixFC;
        uint16_t k = sat ? (ins.opcode & 0xFF) : (ins.opcode - op::I32TruncF32S);
        // Core order: I32F32S(0), I32F32U(1), I32F64S(2), I32F64U(3),
        //             [skip I64ExtendI32S(4), I64ExtendI32U(5)],
        //             I64F32S(6), I64F32U(7), I64F64S(8), I64F64U(9)
        if (!sat && k >= 6) k -= 2;
        bool dst64 = k >= 4;
        bool src64 = (k % 4) >= 2;
        bool isSigned = (k % 2) == 0;
        Type srcTy = src64 ? b.getF64Type() : b.getF32Type();
        Type dstTy = dst64 ? b.getI64Type() : b.getI32Type();
        pushVal(TruncOp::create(b, loc, dstTy, popVal(srcTy, loc),
                                b.getBoolAttr(isSigned), b.getBoolAttr(sat)));
        break;
      }
      case op::F32ConvertI32S:
        pushVal(arith::SIToFPOp::create(b, loc, b.getF32Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::F32ConvertI32U:
        pushVal(arith::UIToFPOp::create(b, loc, b.getF32Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::F32ConvertI64S:
        pushVal(arith::SIToFPOp::create(b, loc, b.getF32Type(), popVal(b.getI64Type(), loc)));
        break;
      case op::F32ConvertI64U:
        pushVal(arith::UIToFPOp::create(b, loc, b.getF32Type(), popVal(b.getI64Type(), loc)));
        break;
      case op::F32DemoteF64:
        pushVal(arith::TruncFOp::create(b, loc, b.getF32Type(), popVal(b.getF64Type(), loc)));
        break;
      case op::F64ConvertI32S:
        pushVal(arith::SIToFPOp::create(b, loc, b.getF64Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::F64ConvertI32U:
        pushVal(arith::UIToFPOp::create(b, loc, b.getF64Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::F64ConvertI64S:
        pushVal(arith::SIToFPOp::create(b, loc, b.getF64Type(), popVal(b.getI64Type(), loc)));
        break;
      case op::F64ConvertI64U:
        pushVal(arith::UIToFPOp::create(b, loc, b.getF64Type(), popVal(b.getI64Type(), loc)));
        break;
      case op::F64PromoteF32:
        pushVal(arith::ExtFOp::create(b, loc, b.getF64Type(), popVal(b.getF32Type(), loc)));
        break;
      case op::I32ReinterpretF32:
        pushVal(arith::BitcastOp::create(b, loc, b.getI32Type(), popVal(b.getF32Type(), loc)));
        break;
      case op::I64ReinterpretF64:
        pushVal(arith::BitcastOp::create(b, loc, b.getI64Type(), popVal(b.getF64Type(), loc)));
        break;
      case op::F32ReinterpretI32:
        pushVal(arith::BitcastOp::create(b, loc, b.getF32Type(), popVal(b.getI32Type(), loc)));
        break;
      case op::F64ReinterpretI64:
        pushVal(arith::BitcastOp::create(b, loc, b.getF64Type(), popVal(b.getI64Type(), loc)));
        break;

      // Common SIMD ops
      case op::V128Load: {
        Value addr = popVal(b.getI32Type(), loc);
        Type vty = VectorType::get({16}, b.getI8Type());
        pushVal(LoadOp::create(b, loc, vty, curMem, addr,
                               b.getI32IntegerAttr(ins.memIdx()),
                               b.getI64IntegerAttr(ins.imm),
                               b.getI32IntegerAttr(128), b.getBoolAttr(false)));
        break;
      }
      case op::V128Store: {
        Type vty = VectorType::get({16}, b.getI8Type());
        Value v = popVal(vty, loc);
        Value addr = popVal(b.getI32Type(), loc);
        curMem = StoreOp::create(b, loc, memTy, curMem, addr, v,
                                 b.getI32IntegerAttr(ins.memIdx()),
                                 b.getI64IntegerAttr(ins.imm),
                                 b.getI32IntegerAttr(128));
        break;
      }
      case op::V128Const: {
        auto vty = VectorType::get({16}, b.getI8Type());
        SmallVector<int8_t, 16> bytes;
        if (static_cast<size_t>(ins.imm) < fn.v128Imms.size()) {
          for (uint8_t x : fn.v128Imms[ins.imm])
            bytes.push_back(static_cast<int8_t>(x));
        } else {
          bytes.assign(16, 0);
        }
        pushVal(arith::ConstantOp::create(
            b, loc, DenseElementsAttr::get(vty, ArrayRef<int8_t>(bytes))));
        break;
      }
      case op::I32x4Splat: {
        Value s = popVal(b.getI32Type(), loc);
        auto v4 = VectorType::get({4}, b.getI32Type());
        Value sp = vector::BroadcastOp::create(b, loc, v4, s);
        pushVal(castVec(sp, VectorType::get({16}, b.getI8Type()), loc));
        break;
      }
      case op::I32x4Add: case op::I32x4Sub: case op::I32x4Mul: {
        auto vb = VectorType::get({16}, b.getI8Type());
        auto v4 = VectorType::get({4}, b.getI32Type());
        Value r = castVec(popVal(vb, loc), v4, loc);
        Value l = castVec(popVal(vb, loc), v4, loc);
        Value res = ins.opcode == op::I32x4Add ? Value(arith::AddIOp::create(b, loc, l, r))
                    : ins.opcode == op::I32x4Sub ? Value(arith::SubIOp::create(b, loc, l, r))
                                                 : Value(arith::MulIOp::create(b, loc, l, r));
        pushVal(castVec(res, vb, loc));
        break;
      }
      case op::V128And: case op::V128Or: case op::V128Xor: {
        auto vb = VectorType::get({16}, b.getI8Type());
        Value r = popVal(vb, loc), l = popVal(vb, loc);
        Value res = ins.opcode == op::V128And ? Value(arith::AndIOp::create(b, loc, l, r))
                    : ins.opcode == op::V128Or ? Value(arith::OrIOp::create(b, loc, l, r))
                                               : Value(arith::XOrIOp::create(b, loc, l, r));
        pushVal(res);
        break;
      }
      case 0xFD1B: { // i32x4.extract_lane
        auto vb = VectorType::get({16}, b.getI8Type());
        auto v4 = VectorType::get({4}, b.getI32Type());
        Value v = castVec(popVal(vb, loc), v4, loc);
        pushVal(vector::ExtractOp::create(b, loc, v, ArrayRef<int64_t>{ins.imm & 3}));
        break;
      }
      case 0xFD1C: { // i32x4.replace_lane
        auto vb = VectorType::get({16}, b.getI8Type());
        auto v4 = VectorType::get({4}, b.getI32Type());
        Value s = popVal(b.getI32Type(), loc);
        Value v = castVec(popVal(vb, loc), v4, loc);
        Value r = vector::InsertOp::create(b, loc, s, v, ArrayRef<int64_t>{ins.imm & 3});
        pushVal(castVec(r, vb, loc));
        break;
      }
      default:
        return llvm::createStringError(
            llvm::inconvertibleErrorCode(),
            llvm::formatv("unsupported opcode 0x{0:x} during lifting at 0x{1:x}",
                          ins.opcode, ins.offset)
                .str());
      }
    }
    return llvm::Error::success();
  }
};

/// Removes dead/redundant block arguments and folds trivial single-predecessor
/// arguments across a lifted function.
void pruneBlockArgs(func::FuncOp f) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (Block &blk : llvm::drop_begin(f.getBlocks())) {
      // Remove arguments that have no uses (or only feed themselves back on a
      // loop backedge).
      for (int i = static_cast<int>(blk.getNumArguments()) - 1; i >= 0; --i) {
        BlockArgument arg = blk.getArgument(i);
        bool dead = arg.use_empty();
        // Also check if all incoming operands on every predecessor are identical
        // (ignoring self-loops).
        Value sameVal;
        bool allSame = !blk.hasNoPredecessors();
        if (!dead && allSame) {
          for (auto it = blk.pred_begin(); it != blk.pred_end(); ++it) {
            auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
            if (!br) { allSame = false; break; }
            for (unsigned si = 0; si < br->getNumSuccessors(); ++si) {
              if (br->getSuccessor(si) != &blk) continue;
              auto ops = br.getSuccessorOperands(si);
              Value v = ops[i];
              if (v == arg) continue;
              if (!sameVal) sameVal = v;
              else if (sameVal != v) { allSame = false; break; }
            }
            if (!allSame) break;
          }
        }
        if (!dead && allSame && sameVal) {
          arg.replaceAllUsesWith(sameVal);
          dead = true;
        }
        if (dead) {
          SmallPtrSet<Block *, 8> seenPreds;
          for (auto it = blk.pred_begin(); it != blk.pred_end(); ++it) {
            if (!seenPreds.insert(*it).second)
              continue;
            if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator())) {
              for (unsigned si = 0; si < br->getNumSuccessors(); ++si) {
                if (br->getSuccessor(si) == &blk)
                  br.getSuccessorOperands(si).erase(i);
              }
            }
          }
          blk.eraseArgument(i);
          changed = true;
        }
      }
    }
  }
}

llvm::Error liftOneInto(ModuleOp mlirMod, const Module &mod, uint32_t funcIdx) {
  const FuncBody *fn = mod.funcBody(funcIdx);
  const FuncType *ft = mod.funcType(funcIdx);
  if (!fn || !ft)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cannot lift imported or invalid function");
  OpBuilder b = OpBuilder::atBlockEnd(mlirMod.getBody());
  Type memTy = MemType::get(mlirMod.getContext());
  SmallVector<Type> inputs{memTy}, results{memTy};
  for (ValType p : ft->params) inputs.push_back(toMLIRType(b, p));
  for (ValType r : ft->results) results.push_back(toMLIRType(b, r));

  std::string sym = sanitizeWasmSymbol(mod.funcDisplayName(funcIdx), funcIdx);
  auto fop = func::FuncOp::create(
      b, NameLoc::get(b.getStringAttr(llvm::formatv("0x{0:x}", fn->fileOffset).str())),
      sym, b.getFunctionType(inputs, results));
  fop->setAttr("wasm.func_idx", b.getI32IntegerAttr(funcIdx));

  FuncLifter lifter(mod, funcIdx, *fn, *ft, b, fop);
  if (auto err = lifter.lift())
    return err;
  return llvm::Error::success();
}

} // namespace

void kraftwerk::wasm::simplifyWasmIR(ModuleOp mlirMod) {
  for (auto f : mlirMod.getOps<func::FuncOp>())
    if (!f.isDeclaration())
      pruneBlockArgs(f);
  PassManager pm(mlirMod.getContext());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  (void)pm.run(mlirMod);
  for (auto f : mlirMod.getOps<func::FuncOp>())
    if (!f.isDeclaration())
      pruneBlockArgs(f);
  PassManager pm2(mlirMod.getContext());
  pm2.addPass(createCanonicalizerPass());
  pm2.addPass(createCSEPass());
  (void)pm2.run(mlirMod);
}

llvm::Expected<OwningOpRef<ModuleOp>>
kraftwerk::wasm::liftFunction(MLIRContext &ctx, const Module &mod,
                              uint32_t funcIdx, const LiftOptions &opts) {
  registerWasmDialects(ctx);
  OwningOpRef<ModuleOp> mlirMod = ModuleOp::create(UnknownLoc::get(&ctx));
  if (auto err = liftOneInto(*mlirMod, mod, funcIdx))
    return std::move(err);
  if (failed(verify(*mlirMod)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "lifted Wasm MLIR failed verification");
  if (opts.cleanup)
    simplifyWasmIR(*mlirMod);
  return mlirMod;
}

llvm::Expected<OwningOpRef<ModuleOp>>
kraftwerk::wasm::liftModule(MLIRContext &ctx, const Module &mod,
                            const LiftOptions &opts) {
  registerWasmDialects(ctx);
  OwningOpRef<ModuleOp> mlirMod = ModuleOp::create(UnknownLoc::get(&ctx));
  for (const FuncBody &fn : mod.functions) {
    if (auto err = liftOneInto(*mlirMod, mod, fn.funcIdx))
      return std::move(err);
  }
  if (failed(verify(*mlirMod)))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "lifted Wasm module MLIR failed verification");
  if (opts.cleanup)
    simplifyWasmIR(*mlirMod);
  return mlirMod;
}
