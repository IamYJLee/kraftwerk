#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/raw_ostream.h"

namespace kraftwerk {
#define GEN_PASS_DEF_CONVERTMACHTOLLVM
#include "kraftwerk/Conversion/Passes.h.inc"
} // namespace kraftwerk

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::mach;

namespace {

/// Finds or declares `name` with `type` at the start of the enclosing module.
LLVM::LLVMFuncOp getOrDeclare(ConversionPatternRewriter &rewriter,
                              Operation *from, StringRef name,
                              LLVM::LLVMFunctionType type) {
  auto module = from->getParentOfType<ModuleOp>();
  if (auto fn = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return fn;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  return LLVM::LLVMFuncOp::create(rewriter, module.getLoc(), name, type);
}

Value toPointer(ConversionPatternRewriter &rewriter, Location loc,
                Value addr) {
  auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
  return LLVM::IntToPtrOp::create(rewriter, loc, ptrTy, addr);
}

struct LoadLowering : ConvertOpToLLVMPattern<LoadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value ptr = toPointer(rewriter, op.getLoc(), adaptor.getAddr());
    // Machine code makes no alignment promises.
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, op.getType(), ptr,
                                              /*alignment=*/1);
    return success();
  }
};

struct StoreLowering : ConvertOpToLLVMPattern<StoreOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value ptr = toPointer(rewriter, op.getLoc(), adaptor.getAddr());
    LLVM::StoreOp::create(rewriter, op.getLoc(), adaptor.getValue(), ptr,
                          /*alignment=*/1);
    // The token carries no data once memory is real.
    rewriter.replaceOp(op, adaptor.getMem());
    return success();
  }
};

struct UndefLowering : ConvertOpToLLVMPattern<UndefOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(UndefOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type ty = getTypeConverter()->convertType(op.getType());
    if (!ty)
      return failure();
    Value p = LLVM::PoisonOp::create(rewriter, op.getLoc(), ty);
    rewriter.replaceOpWithNewOp<LLVM::FreezeOp>(op, p);
    return success();
  }
};

struct JumpIndirectLowering : ConvertOpToLLVMPattern<JumpIndirectOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(JumpIndirectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    auto fnTy = LLVM::LLVMFunctionType::get(
        LLVM::LLVMVoidType::get(ctx), {IntegerType::get(ctx, 64)},
        /*isVarArg=*/true);
    auto fn = getOrDeclare(rewriter, op, "__kraftwerk_jump_indirect", fnTy);
    SmallVector<Value> args{adaptor.getTarget()};
    llvm::append_range(args, adaptor.getState());
    LLVM::CallOp::create(rewriter, op.getLoc(), fn, args);
    rewriter.replaceOpWithNewOp<LLVM::UnreachableOp>(op);
    return success();
  }
};

struct TrapLowering : ConvertOpToLLVMPattern<TrapOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(TrapOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    LLVM::Trap::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<LLVM::UnreachableOp>(op);
    return success();
  }
};

struct BitcastLowering : ConvertOpToLLVMPattern<BitcastOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type t = getTypeConverter()->convertType(op.getType());
    rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, t, adaptor.getInput());
    return success();
  }
};

/// x86 operations LLVM has intrinsics for (mach.opaque "x86.KIND"): the
/// intrinsic and its argument kinds: 'q' <2 x i64>, 'b' <16 x i8>, 'i' i32,
/// '8' an i8 immediate; the result kind is the first character.
struct X86Intrinsic {
  const char *kind, *name, *sig;
};
const X86Intrinsic kX86Intrinsics[] = {
    {"aesenc", "llvm.x86.aesni.aesenc", "q:qq"},
    {"aesenclast", "llvm.x86.aesni.aesenclast", "q:qq"},
    {"aesdec", "llvm.x86.aesni.aesdec", "q:qq"},
    {"aesdeclast", "llvm.x86.aesni.aesdeclast", "q:qq"},
    {"aesimc", "llvm.x86.aesni.aesimc", "q:q"},
    {"aeskeygenassist", "llvm.x86.aesni.aeskeygenassist", "q:q8"},
    {"pcmpistri", "llvm.x86.sse42.pcmpistri128", "i:bb8"},
    {"pcmpistric", "llvm.x86.sse42.pcmpistric128", "i:bb8"},
    {"pcmpistriz", "llvm.x86.sse42.pcmpistriz128", "i:bb8"},
    {"pcmpistris", "llvm.x86.sse42.pcmpistris128", "i:bb8"},
    {"pcmpistrio", "llvm.x86.sse42.pcmpistrio128", "i:bb8"},
    {"pcmpistrm", "llvm.x86.sse42.pcmpistrm128", "b:bb8"},
    {"pcmpestri", "llvm.x86.sse42.pcmpestri128", "i:bibi8"},
    {"pcmpestric", "llvm.x86.sse42.pcmpestric128", "i:bibi8"},
    {"pcmpestriz", "llvm.x86.sse42.pcmpestriz128", "i:bibi8"},
    {"pcmpestris", "llvm.x86.sse42.pcmpestris128", "i:bibi8"},
    {"pcmpestrio", "llvm.x86.sse42.pcmpestrio128", "i:bibi8"},
    {"pcmpestrm", "llvm.x86.sse42.pcmpestrm128", "b:bibi8"},
};

/// mach.syscall: `__kraftwerk_syscall(number, args...)`; memory is the one
/// real memory, so the new state is the old one.
struct SyscallLowering : ConvertOpToLLVMPattern<SyscallOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(SyscallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> args{adaptor.getNumber()};
    args.append(adaptor.getArgs().begin(), adaptor.getArgs().end());
    SmallVector<Type> argTys(ValueRange(args).getTypes());
    auto i64 = rewriter.getI64Type();
    auto fn = getOrDeclare(rewriter, op, "__kraftwerk_syscall",
                           LLVM::LLVMFunctionType::get(i64, argTys));
    auto call = LLVM::CallOp::create(rewriter, op.getLoc(), fn, args);
    rewriter.replaceOp(op, ValueRange{call.getResult(), adaptor.getMem()});
    return success();
  }
};

struct OpaqueLowering : ConvertOpToLLVMPattern<OpaqueOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(OpaqueOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getKind().starts_with("x86."))
      return lowerIntrinsic(op, adaptor, rewriter);
    SmallVector<Type> argTys(adaptor.getArgs().getTypes());
    auto fnTy = LLVM::LLVMFunctionType::get(op.getType(), argTys);
    auto fn = getOrDeclare(rewriter, op, ("__kraftwerk_" + op.getKind()).str(),
                           fnTy);
    rewriter.replaceOpWithNewOp<LLVM::CallOp>(op, fn, adaptor.getArgs());
    return success();
  }

  LogicalResult lowerIntrinsic(OpaqueOp op, OpAdaptor adaptor,
                               ConversionPatternRewriter &rewriter) const {
    StringRef kind = op.getKind().drop_front(4);
    const X86Intrinsic *in = nullptr;
    for (const X86Intrinsic &x : kX86Intrinsics)
      if (kind == x.kind)
        in = &x;
    if (!in)
      return rewriter.notifyMatchFailure(op, "unknown x86 intrinsic");
    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    auto typeOf = [&](char c) -> Type {
      switch (c) {
      case 'q': return VectorType::get({2}, IntegerType::get(ctx, 64));
      case 'b': return VectorType::get({16}, IntegerType::get(ctx, 8));
      case 'i': return IntegerType::get(ctx, 32);
      default: return IntegerType::get(ctx, 8);
      }
    };
    // A value of the mach type as the intrinsic's argument type.
    auto convert = [&](Value v, Type to) -> Value {
      Type from = v.getType();
      if (from == to)
        return v;
      if (isa<VectorType>(to))
        return LLVM::BitcastOp::create(rewriter, loc, to, v);
      unsigned fw = cast<IntegerType>(from).getWidth();
      unsigned tw = cast<IntegerType>(to).getWidth();
      if (fw > tw)
        return LLVM::TruncOp::create(rewriter, loc, to, v);
      return LLVM::ZExtOp::create(rewriter, loc, to, v);
    };
    StringRef sig(in->sig);
    StringRef args = sig.substr(2);
    if (args.size() != adaptor.getArgs().size())
      return rewriter.notifyMatchFailure(op, "x86 intrinsic arity");
    SmallVector<Value> vals;
    for (auto [c, v] : llvm::zip(args, adaptor.getArgs()))
      vals.push_back(convert(v, typeOf(c)));
    Type resTy = typeOf(sig[0]);
    auto call = LLVM::CallIntrinsicOp::create(
        rewriter, loc, resTy, rewriter.getStringAttr(in->name), vals);
    Value r = call.getResult(0);
    Type want = getTypeConverter()->convertType(op.getType());
    if (isa<VectorType>(resTy))
      r = LLVM::BitcastOp::create(rewriter, loc, want, r);
    else
      r = convert(r, want);
    rewriter.replaceOp(op, r);
    return success();
  }
};

/// Mangles a type list into a symbol-safe suffix.
std::string mangle(TypeRange types) {
  std::string s;
  llvm::raw_string_ostream os(s);
  for (Type t : types) {
    os << '.';
    t.print(os);
  }
  for (char &c : s)
    if (!llvm::isAlnum(c) && c != '.')
      c = '_';
  return s;
}

struct CallLowering : ConvertOpToLLVMPattern<CallOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    SmallVector<Type> resTys;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTys)))
      return failure();
    SmallVector<Value> args{adaptor.getTarget()};
    llvm::append_range(args, adaptor.getArgs());
    SmallVector<Type> argTys = llvm::to_vector(ValueRange(args).getTypes());

    Type retTy = resTys.empty()    ? LLVM::LLVMVoidType::get(ctx)
                 : resTys.size() == 1 ? resTys.front()
                                      : LLVM::LLVMStructType::getLiteral(
                                            ctx, resTys);
    auto fnTy = LLVM::LLVMFunctionType::get(retTy, argTys);
    std::string name = "__kraftwerk_call" + mangle(resTys) + ".from" +
                       mangle(argTys);
    auto fn = getOrDeclare(rewriter, op, name, fnTy);
    auto call = LLVM::CallOp::create(rewriter, op.getLoc(), fn, args);

    SmallVector<Value> results;
    if (resTys.size() == 1) {
      results.push_back(call.getResult());
    } else {
      for (unsigned i = 0; i < resTys.size(); ++i)
        results.push_back(LLVM::ExtractValueOp::create(
            rewriter, op.getLoc(), call.getResult(), i));
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

/// Calls through a state buffer, for embedders that run callees themselves
/// (the difftest's call bridge): operand i is stored in 16-byte slot i
/// (i1 as a byte), `__kraftwerk_call_state(target, buffer)` is called, and
/// result j is loaded from slot j.
struct CallBridgeLowering : ConvertOpToLLVMPattern<CallOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult
  matchAndRewrite(CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MLIRContext *ctx = op.getContext();
    Location loc = op.getLoc();
    SmallVector<Type> resTys;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(), resTys)))
      return failure();
    unsigned slots = std::max<unsigned>(adaptor.getArgs().size(),
                                        resTys.size());
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    auto i8 = IntegerType::get(ctx, 8);
    auto i64 = IntegerType::get(ctx, 64);
    // The buffer lives in the entry block so loops do not grow the stack.
    Value buf;
    {
      OpBuilder::InsertionGuard g(rewriter);
      Block &entry = op->getParentRegion()->front();
      rewriter.setInsertionPointToStart(&entry);
      Value n = LLVM::ConstantOp::create(rewriter, loc, i64,
                                         rewriter.getI64IntegerAttr(16 * slots));
      buf = LLVM::AllocaOp::create(rewriter, loc, ptrTy, i8, n, 16);
    }
    auto slot = [&](unsigned i) -> Value {
      return LLVM::GEPOp::create(rewriter, loc, ptrTy, i8, buf,
                                 ArrayRef<LLVM::GEPArg>{int32_t(16 * i)});
    };
    for (auto [i, v] : llvm::enumerate(adaptor.getArgs())) {
      Value x = v;
      if (x.getType().isInteger(1))
        x = LLVM::ZExtOp::create(rewriter, loc, i8, x);
      LLVM::StoreOp::create(rewriter, loc, x, slot(i), 1);
    }
    auto fnTy = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx),
                                            {i64, ptrTy});
    auto fn = getOrDeclare(rewriter, op, "__kraftwerk_call_state", fnTy);
    LLVM::CallOp::create(rewriter, loc, fn,
                         ValueRange{adaptor.getTarget(), buf});
    SmallVector<Value> results;
    for (auto [j, t] : llvm::enumerate(resTys)) {
      if (t.isInteger(1)) {
        Value b = LLVM::LoadOp::create(rewriter, loc, i8, slot(j), 1);
        results.push_back(LLVM::TruncOp::create(rewriter, loc, t, b));
      } else {
        results.push_back(LLVM::LoadOp::create(rewriter, loc, t, slot(j), 1));
      }
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

/// Memory becomes real loads and stores emitted in block order, which is only
/// correct if that order agrees with the token chain: a state consumed by a
/// store must not be read or consumed by anything that runs after the store.
/// True if `after` can execute after `store` while `token` (the state the
/// store consumed) is still the same value: `after` follows the store in its
/// block, or is reachable from the store's block without passing through
/// the block that defines `token` (which would make a new instance of it).
bool mayFollow(StoreOp store, Operation *after, Value token) {
  Block *sb = store->getBlock(), *ub = after->getBlock();
  if (sb == ub && store->isBeforeInBlock(after))
    return true;
  Block *defBlock = token.getParentBlock();
  SmallVector<Block *> work(sb->getSuccessors().begin(),
                            sb->getSuccessors().end());
  llvm::SmallPtrSet<Block *, 16> seen;
  while (!work.empty()) {
    Block *b = work.pop_back_val();
    if (!seen.insert(b).second)
      continue;
    // Entering the defining block makes a new instance of the state, also
    // for a use in that block (it follows the definition).
    if (b == defBlock)
      continue;
    if (b == ub)
      return true;
    work.append(b->getSuccessors().begin(), b->getSuccessors().end());
  }
  return false;
}

/// Checks that no use of a memory state can execute after a store replaced
/// it, since export puts all states into one memory in block order. Uses on
/// paths that exclude each other (e.g. a store in one branch and a return
/// in the other) are fine.
LogicalResult verifyTokenOrder(Operation *root) {
  WalkResult r = root->walk([](StoreOp store) -> WalkResult {
    Value token = store.getMem();
    for (OpOperand &use : token.getUses()) {
      Operation *user = use.getOwner();
      if (user == store.getOperation() || !mayFollow(store, user, token))
        continue;
      if (isa<StoreOp>(user)) {
        store.emitOpError("memory state is consumed by two stores; it "
                          "cannot be exported as one memory");
        return WalkResult::interrupt();
      }
      if (!isa<LoadOp>(user)) {
        // Calls, branches and returns would see memory the store changed.
        InFlightDiagnostic d = user->emitOpError(
            "passes on a memory state that a store has replaced");
        d.attachNote(store.getLoc()) << "replacing store";
        return WalkResult::interrupt();
      }
      InFlightDiagnostic d = user->emitOpError(
          "reads a memory state after a store has replaced it");
      d.attachNote(store.getLoc()) << "replacing store";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(r.wasInterrupted());
}

struct ConvertMachToLLVMPass
    : kraftwerk::impl::ConvertMachToLLVMBase<ConvertMachToLLVMPass> {
  using ConvertMachToLLVMBase::ConvertMachToLLVMBase;
  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    if (failed(verifyTokenOrder(module)))
      return signalPassFailure();

    {
      RewritePatternSet expand(ctx);
      populateMachExpandPatterns(expand);
      GreedyRewriteConfig config;
      config.enableFolding(false);
      if (failed(applyPatternsGreedily(module, std::move(expand), config)))
        return signalPassFailure();
    }

    LLVMTypeConverter converter(ctx);
    converter.addConversion(
        [ctx](MemType) -> Type { return IntegerType::get(ctx, 1); });

    RewritePatternSet patterns(ctx);
    arith::populateArithToLLVMConversionPatterns(converter, patterns);
    cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
    populateMathToLLVMConversionPatterns(converter, patterns);
    populateVectorToLLVMConversionPatterns(converter, patterns);
    ub::populateUBToLLVMConversionPatterns(converter, patterns);
    populateFuncToLLVMConversionPatterns(converter, patterns);
    patterns.add<LoadLowering, StoreLowering, UndefLowering,
                 JumpIndirectLowering, TrapLowering, OpaqueLowering,
                 SyscallLowering,
                 BitcastLowering>(converter);
    if (callBridge)
      patterns.add<CallBridgeLowering>(converter);
    else
      patterns.add<CallLowering>(converter);

    LLVMConversionTarget target(*ctx);
    target.addLegalOp<ModuleOp>();
    if (failed(applyFullConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    module.walk([](LLVM::LLVMFuncOp f) { distinctSuccessors(f); });
  }

  /// LLVM IR needs a terminator's successors distinct when they pass block
  /// arguments (a switch reaching one block from several cases). MLIR's
  /// export legalization splits them iterating a map keyed by block
  /// pointers, so the new blocks' order (and the printed IR) changed from
  /// run to run; this splits them first, in successor order.
  static void distinctSuccessors(LLVM::LLVMFuncOp f) {
    SmallVector<Block *> blocks;
    for (Block &b : f.getBody())
      blocks.push_back(&b);
    for (Block *bb : blocks) {
      Operation *term = bb->getTerminator();
      auto br = dyn_cast<BranchOpInterface>(term);
      if (!br || term->getNumSuccessors() < 2)
        continue;
      llvm::SmallPtrSet<Block *, 8> seen;
      for (unsigned i = 0; i < term->getNumSuccessors(); ++i) {
        Block *succ = term->getSuccessor(i);
        if (seen.insert(succ).second)
          continue;
        // A block forwarding this edge's operands to the successor.
        OpBuilder b(f.getContext());
        Block *fwd = b.createBlock(succ);
        SmallVector<Location> locs(succ->getNumArguments(), term->getLoc());
        fwd->addArguments(succ->getArgumentTypes(), locs);
        LLVM::BrOp::create(b, term->getLoc(), fwd->getArguments(), succ);
        term->setSuccessor(fwd, i);
      }
    }
  }
};

} // namespace
