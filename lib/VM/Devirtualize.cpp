//===- Devirtualize.cpp - VM devirtualization by partial evaluation -------===//
//
// A protected function that runs an interpreter over constant bytecode is
// evaluated symbolically from its entry:
//
// - its inputs (argument registers, callee-saved registers, ...) are
//   symbolic: every operation on them is emitted, as itself, into the new
//   body (and folded where an operand is constant);
// - the stack pointer is "entry sp + offset" (Stack), so addresses into the
//   frames of the function and of the interpreter it calls are known
//   exactly; memory there is tracked byte by byte (each byte remembers the
//   emitted value and byte it came from), which is where a VM keeps its
//   context, virtual stack and the arguments it was given;
// - loads from read-only memory at constant addresses are constants: the
//   bytecode, the handler table;
// - direct calls are evaluated inline through their lifted (resolved) IR;
// - branches and switches must be decided by constants: the interpreter's
//   loop runs as many times as the bytecode says, its dispatch goes to the
//   handler the opcode selects.
//
// What remains is the computation on the real inputs. Each dispatch through
// a table indexed by a fetched byte becomes a `vm.insn` (vip, opcode,
// handler, dispatcher), bracketed by `vm.enter` / `vm.exit` per interpreter
// run, so the recovered bytecode program is part of the IR.
//
// Exactness: values that are not tracked stop the evaluation (and leave the
// function as it was) instead of being guessed: a branch on input data, a
// stack address used as data or stored elsewhere, a read of stack bytes no
// store wrote, an indirect jump or call, system calls, the budget.
//
// Writable globals: stores to constant addresses outside the stack are
// emitted (the side effect stays) and remembered byte by byte, so a later
// load of those bytes is the stored value (bytecode a run-once initializer
// decrypted into a global). A load of writable bytes no store wrote reads
// the memory token, unless the evaluation runs with assumptions: then such
// bytes hold their initial value from the image, and each one is recorded
// (`DevirtualizeStats::assumptions`) and stated with the result. Assumptions
// are only tried when the exact evaluation fails, and stop as soon as a
// store through an unknown address could have changed a global.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/VM/Devirtualize.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Dialect/VM/VMDialect.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/FormatVariadic.h"

#include <map>
#include <vector>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::vm;

namespace {

std::optional<uint64_t> addrOf(Location loc) {
  auto nl = dyn_cast<NameLoc>(loc);
  if (!nl)
    return std::nullopt;
  StringRef n = nl.getName().getValue();
  n.consume_front("0x");
  uint64_t a;
  if (n.getAsInteger(16, a))
    return std::nullopt;
  return a;
}

/// Memory as the evaluation sees it: the bytes of the stack (entry sp +
/// offset) that stores wrote, and the emitted memory token for the rest.
/// A stack byte: byte `idx` of an emitted value, of a stack address
/// (entry sp + stackOff), or untracked (neither).
struct Byte {
  Value v;
  std::optional<int64_t> stackOff;
  unsigned idx = 0;
};
struct Memory {
  std::map<int64_t, Byte> bytes;    // the stack: entry sp + offset
  std::map<uint64_t, Byte> globals; // stored at constant addresses
  bool unknownStore = false;        // a store through an unknown address
  Value token;
};
using MemoryPtr = std::shared_ptr<const Memory>;

/// What an IR value is during the evaluation.
struct LV {
  enum Kind { None, Val, Stack, Mem } kind = None;
  Value v;        // Val: the emitted value (an arith.constant if known)
  int64_t off = 0; // Stack: entry sp + off
  MemoryPtr mem;  // Mem

  static LV val(Value v) { LV l; l.kind = Val; l.v = v; return l; }
  static LV stack(int64_t o) { LV l; l.kind = Stack; l.off = o; return l; }
  static LV memory(MemoryPtr m) { LV l; l.kind = Mem; l.mem = std::move(m); return l; }
};

struct Failure {
  std::string why;
};

class Evaluator {
public:
  Evaluator(const BinaryImage &image, const DevirtualizeOptions &opts,
            DevirtualizeStats &stats, OpBuilder &b, bool assume)
      : image(image), opts(opts), stats(stats), b(b), assume(assume),
        callees(ModuleOp::create(b.getUnknownLoc())) {}

  /// Evaluates `f` from its entry with `args`; the returned state.
  std::optional<SmallVector<LV>> run(func::FuncOp f, ArrayRef<LV> args,
                                     unsigned depth, uint64_t entry) {
    DenseMap<Value, LV> env;
    Block *blk = &f.front();
    for (auto [arg, lv] : llvm::zip(blk->getArguments(), args))
      env[arg] = lv;
    Frame frame{entry, false, 0};
    while (true) {
      for (Operation &op : blk->without_terminator())
        if (!evalOp(op, env, frame, depth))
          return std::nullopt;
      Operation *term = blk->getTerminator();
      if (auto ret = dyn_cast<func::ReturnOp>(term)) {
        SmallVector<LV> out;
        for (Value v : ret.getOperands())
          out.push_back(env.lookup(v));
        if (frame.entered) {
          VM_ExitOp_create(term->getLoc(), frame.insns);
        }
        return out;
      }
      Block *next = nullptr;
      SmallVector<Value> operands;
      if (auto br = dyn_cast<cf::BranchOp>(term)) {
        next = br.getDest();
        operands.assign(br.getDestOperands().begin(), br.getDestOperands().end());
      } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
        auto c = constOf(env.lookup(cbr.getCondition()));
        if (!c)
          return fail("a branch on input data", term);
        bool taken = !c->isZero();
        next = taken ? cbr.getTrueDest() : cbr.getFalseDest();
        auto ops = taken ? cbr.getTrueDestOperands() : cbr.getFalseDestOperands();
        operands.assign(ops.begin(), ops.end());
      } else if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
        auto c = constOf(env.lookup(sw.getFlag()));
        if (!c)
          return fail("a switch on input data", term);
        next = sw.getDefaultDestination();
        auto ops = sw.getDefaultOperands();
        operands.assign(ops.begin(), ops.end());
        if (auto cases = sw.getCaseValues()) {
          unsigned i = 0;
          for (const APInt &k : cases->getValues<APInt>()) {
            if (k == c->zextOrTrunc(k.getBitWidth())) {
              next = sw.getCaseDestinations()[i];
              auto co = sw.getCaseOperands(i);
              operands.assign(co.begin(), co.end());
              break;
            }
            ++i;
          }
        }
        if (isDispatch(sw.getFlag()))
          noteDispatch(term, *c, frame);
      } else if (isa<mach::JumpIndirectOp>(term)) {
        return fail("an unresolved indirect jump", term);
      } else {
        return fail(("a terminator it does not evaluate: " +
                     term->getName().getStringRef())
                        .str(),
                    term);
      }
      SmallVector<LV> vals;
      for (Value v : operands)
        vals.push_back(env.lookup(v));
      for (auto [arg, lv] : llvm::zip(next->getArguments(), vals))
        env[arg] = lv;
      blk = next;
    }
  }

  std::string failure;

private:
  struct Frame {
    uint64_t entry;
    bool entered;
    unsigned insns;
  };

  const BinaryImage &image;
  const DevirtualizeOptions &opts;
  DevirtualizeStats &stats;
  OpBuilder &b;
  bool assume; // writable bytes not yet written hold their image value
  OwningOpRef<ModuleOp> callees;
  std::map<uint64_t, func::FuncOp> lifted;
  // The last byte fetched from read-only memory (the opcode before a
  // dispatch): address and value.
  std::optional<std::pair<uint64_t, uint64_t>> lastFetch;

  std::nullopt_t fail(const std::string &why, Operation *at = nullptr) {
    if (failure.empty()) {
      failure = why;
      if (at)
        if (auto a = addrOf(at->getLoc()))
          failure += llvm::formatv(" at {0:x}", *a).str();
    }
    return std::nullopt;
  }

  void VM_ExitOp_create(Location loc, unsigned insns) {
    ExitOp::create(b, loc, b.getI64IntegerAttr(insns));
  }

  static std::optional<APInt> constOf(const LV &lv) {
    APInt k;
    if (lv.kind == LV::Val && lv.v && matchPattern(lv.v, m_ConstantInt(&k)))
      return k;
    return std::nullopt;
  }

  Value constant(const APInt &v, Location loc) {
    return arith::ConstantOp::create(b, loc, b.getIntegerType(v.getBitWidth()),
                                     b.getIntegerAttr(b.getIntegerType(v.getBitWidth()), v));
  }

  /// A dispatch: the switch decides on a value loaded from memory (the
  /// handler table), possibly extended.
public:
  static bool isDispatch(Value flag) {
    for (unsigned i = 0; i < 4 && flag; ++i) {
      Operation *d = flag.getDefiningOp();
      if (!d)
        return false;
      if (isa<mach::LoadOp>(d))
        return true;
      if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp>(d))
        flag = d->getOperand(0);
      else if (isa<arith::AddIOp, arith::SubIOp, arith::XOrIOp>(d))
        flag = d->getOperand(0).getDefiningOp<mach::LoadOp>() ? d->getOperand(0)
                                                             : d->getOperand(1);
      else
        return false;
    }
    return false;
  }

private:
  void noteDispatch(Operation *sw, const APInt &target, Frame &frame) {
    if (!lastFetch)
      return;
    Location loc = sw->getLoc();
    if (!frame.entered) {
      frame.entered = true;
      ++stats.interpreters;
      EnterOp::create(b, loc, b.getI64IntegerAttr(int64_t(frame.entry)),
                      b.getI64IntegerAttr(int64_t(lastFetch->first)));
    }
    InsnOp::create(b, loc, b.getI64IntegerAttr(int64_t(lastFetch->first)),
                   b.getI64IntegerAttr(int64_t(lastFetch->second)),
                   b.getI64IntegerAttr(int64_t(target.getZExtValue())),
                   b.getI64IntegerAttr(int64_t(addrOf(loc).value_or(0))));
    ++frame.insns;
    ++stats.insns;
  }

  bool evalOp(Operation &op, DenseMap<Value, LV> &env, Frame &frame,
              unsigned depth) {
    if (++stats.evaluated > opts.maxEvaluated)
      return fail("the evaluation budget ran out"), false;
    Location loc = op.getLoc();
    auto get = [&](Value v) { return env.lookup(v); };

    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      LV mem = get(ld.getMem()), addr = get(ld.getAddr());
      if (mem.kind != LV::Mem)
        return fail("a load from an untracked memory state", &op), false;
      unsigned w = ld.getType().getIntOrFloatBitWidth();
      if (w % 8)
        return fail("a load that is not whole bytes", &op), false;
      if (addr.kind == LV::Stack) {
        auto v = readStack(*mem.mem, addr.off, w / 8, ld.getType(), loc, &op);
        if (!v)
          return false;
        env[ld.getResult()] = *v;
        return true;
      }
      if (addr.kind != LV::Val)
        return fail("a load through an untracked address", &op), false;
      if (auto a = constOf(addr)) {
        uint64_t at = a->getZExtValue();
        if (auto v = readGlobal(*mem.mem, at, w / 8, ld.getType(), loc)) {
          APInt k;
          if (w == 8 && matchPattern(v->v, m_ConstantInt(&k)))
            lastFetch = {at, k.getZExtValue()};
          env[ld.getResult()] = *v;
          return true;
        }
      }
      env[ld.getResult()] = LV::val(
          mach::LoadOp::create(b, loc, ld.getType(), mem.mem->token, addr.v));
      return true;
    }
    if (auto st = dyn_cast<mach::StoreOp>(op)) {
      LV mem = get(st.getMem()), addr = get(st.getAddr()), val = get(st.getValue());
      if (mem.kind != LV::Mem)
        return fail("a store to an untracked memory state", &op), false;
      if (addr.kind != LV::Stack && val.kind == LV::Stack)
        return fail("a stack address escapes into memory", &op), false;
      if (addr.kind != LV::Stack && val.kind != LV::Val)
        return fail("a store of an untracked value", &op), false;
      if (val.kind == LV::Mem)
        return fail("a store of a memory state", &op), false;
      unsigned w = st.getValue().getType().getIntOrFloatBitWidth();
      if (w % 8)
        return fail("a store that is not whole bytes", &op), false;
      auto next = std::make_shared<Memory>(*mem.mem);
      if (addr.kind == LV::Stack) {
        for (unsigned i = 0; i < w / 8; ++i)
          next->bytes[addr.off + i] =
              val.kind == LV::Val     ? Byte{val.v, std::nullopt, i}
              : val.kind == LV::Stack ? Byte{Value(), val.off, i}
                                      : Byte{};
      } else if (addr.kind == LV::Val) {
        next->token = mach::StoreOp::create(b, loc, next->token.getType(), val.v, next->token, addr.v);
        if (auto a = constOf(addr)) {
          for (unsigned i = 0; i < w / 8; ++i)
            next->globals[a->getZExtValue() + i] = Byte{val.v, std::nullopt, i};
        } else {
          // It may have written any global: what was stored is no longer
          // known, and initial values can no longer be assumed.
          next->globals.clear();
          next->unknownStore = true;
        }
      } else {
        return fail("a store through an untracked address", &op), false;
      }
      env[st.getResult()] = LV::memory(next);
      return true;
    }
    if (auto call = dyn_cast<mach::CallOp>(op)) {
      auto t = constOf(get(call.getTarget()));
      if (!t)
        return fail("an indirect call", &op), false;
      if (depth + 1 > opts.maxDepth)
        return fail("calls nested too deep", &op), false;
      auto callee = liftCallee(t->getZExtValue());
      if (!callee)
        return fail(llvm::formatv("a call to {0:x} that cannot be lifted",
                                  t->getZExtValue())
                        .str(),
                    &op),
               false;
      SmallVector<LV> args;
      for (Value a : call.getArgs())
        args.push_back(get(a));
      auto res = run(*callee, args, depth + 1, t->getZExtValue());
      if (!res)
        return false;
      if (res->size() != call.getNumResults())
        return fail("a callee with another state shape", &op), false;
      for (auto [r, lv] : llvm::zip(call.getResults(), *res))
        env[r] = lv;
      return true;
    }
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return fail(("an operation it does not evaluate: " +
                   op.getName().getStringRef())
                      .str(),
                  &op),
             false;

    // Stack addresses: offsets, differences and comparisons stay exact;
    // anything else would make the frame's real address part of the result.
    bool anyStack = llvm::any_of(op.getOperands(), [&](Value v) {
      return get(v).kind == LV::Stack;
    });
    if (anyStack) {
      auto lhs = get(op.getOperand(0));
      auto rhs = op.getNumOperands() > 1 ? get(op.getOperand(1)) : LV();
      if (isa<arith::AddIOp>(op)) {
        if (lhs.kind == LV::Stack && constOf(rhs))
          return env[op.getResult(0)] = LV::stack(lhs.off + constOf(rhs)->getSExtValue()), true;
        if (rhs.kind == LV::Stack && constOf(lhs))
          return env[op.getResult(0)] = LV::stack(rhs.off + constOf(lhs)->getSExtValue()), true;
      }
      if (isa<arith::SubIOp>(op)) {
        if (lhs.kind == LV::Stack && constOf(rhs))
          return env[op.getResult(0)] = LV::stack(lhs.off - constOf(rhs)->getSExtValue()), true;
        if (lhs.kind == LV::Stack && rhs.kind == LV::Stack)
          return env[op.getResult(0)] =
                     LV::val(constant(APInt(64, uint64_t(lhs.off - rhs.off)), loc)),
                 true;
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(op);
          cmp && lhs.kind == LV::Stack && rhs.kind == LV::Stack) {
        int64_t x = lhs.off, y = rhs.off;
        bool r = false;
        switch (cmp.getPredicate()) {
        case arith::CmpIPredicate::eq: r = x == y; break;
        case arith::CmpIPredicate::ne: r = x != y; break;
        case arith::CmpIPredicate::slt: case arith::CmpIPredicate::ult: r = x < y; break;
        case arith::CmpIPredicate::sle: case arith::CmpIPredicate::ule: r = x <= y; break;
        case arith::CmpIPredicate::sgt: case arith::CmpIPredicate::ugt: r = x > y; break;
        case arith::CmpIPredicate::sge: case arith::CmpIPredicate::uge: r = x >= y; break;
        }
        return env[op.getResult(0)] = LV::val(constant(APInt(1, r), loc)), true;
      }
      // Untracked: fine while nothing uses it (the flags of stack pointer
      // arithmetic); a use that matters stops the evaluation.
      for (Value r : op.getResults())
        env[r] = LV();
      return true;
    }

    // Everything else: the operation on the emitted operands, folded.
    IRMapping map;
    for (Value v : op.getOperands()) {
      LV lv = get(v);
      if (lv.kind == LV::None) { // untracked in, untracked out
        for (Value r : op.getResults())
          env[r] = LV();
        return true;
      }
      if (lv.kind != LV::Val)
        return fail("an operand that is not a value", &op), false;
      map.map(v, lv.v);
    }
    Operation *c = b.clone(op, map);
    SmallVector<OpFoldResult> folded;
    if (succeeded(c->fold(folded)) && folded.size() == c->getNumResults()) {
      SmallVector<Value> vals;
      bool ok = true;
      for (auto [fr, r] : llvm::zip(folded, c->getResults())) {
        if (auto v = dyn_cast<Value>(fr)) {
          vals.push_back(v);
          continue;
        }
        auto attr = dyn_cast<IntegerAttr>(cast<Attribute>(fr));
        if (!attr || !isa<IntegerType>(r.getType())) {
          ok = false;
          break;
        }
        vals.push_back(arith::ConstantOp::create(
            b, loc, r.getType(),
            b.getIntegerAttr(r.getType(), attr.getValue().zextOrTrunc(
                                              r.getType().getIntOrFloatBitWidth()))));
      }
      if (ok) {
        for (auto [orig, v] : llvm::zip(op.getResults(), vals))
          env[orig] = LV::val(v);
        c->erase();
        return true;
      }
    }
    for (auto [orig, r] : llvm::zip(op.getResults(), c->getResults()))
      env[orig] = LV::val(r);
    return true;
  }

  /// `n` bytes of the stack at entry sp + `off`, rebuilt from the values
  /// the stores left there (slices of them, concatenated low bytes first).
  std::optional<LV> readStack(const Memory &m, int64_t off, unsigned n,
                              Type type, Location loc, Operation *at) {
    SmallVector<Byte> raw;
    for (unsigned i = 0; i < n; ++i) {
      auto it = m.bytes.find(off + int64_t(i));
      if (it == m.bytes.end())
        return fail(llvm::formatv("a read of stack bytes never written (sp{0:+d})",
                                  off + int64_t(i))
                        .str(),
                    at);
      raw.push_back(it->second);
    }
    return compose(raw, type, loc);
  }

  /// `n` bytes at the constant address `at` outside the stack, if known:
  /// read-only image bytes, bytes a store left there, or (with assumptions)
  /// writable image bytes no store wrote yet. Else nullopt: the caller
  /// emits a load from the memory token, which every store went to.
  std::optional<LV> readGlobal(const Memory &m, uint64_t at, unsigned n,
                               Type type, Location loc) {
    bool stored = false;
    for (unsigned i = 0; i < n && !stored; ++i)
      stored = m.globals.count(at + i);
    if (!stored) {
      ArrayRef<uint8_t> ro = image.readOnlyBytes(at, n);
      if (ro.size() == n) {
        APInt v(n * 8, 0);
        for (unsigned i = 0; i < n; ++i)
          v.insertBits(APInt(8, ro[i]), 8 * i);
        return LV::val(constant(v, loc));
      }
    }
    SmallVector<Byte> raw;
    SmallVector<std::pair<uint64_t, uint8_t>> assumed;
    for (unsigned i = 0; i < n; ++i) {
      if (auto it = m.globals.find(at + i); it != m.globals.end()) {
        raw.push_back(it->second);
        continue;
      }
      ArrayRef<uint8_t> init = image.readOnlyBytes(at + i, 1);
      if (init.empty()) {
        if (!assume || m.unknownStore)
          return std::nullopt;
        init = image.mappedBytes(at + i, 1);
        if (init.size() != 1)
          return std::nullopt;
        assumed.push_back({at + i, init[0]});
      }
      raw.push_back(Byte{constant(APInt(8, init[0]), loc), std::nullopt, 0});
    }
    for (auto [a, v] : assumed)
      stats.assumptions.try_emplace(a, v);
    return compose(raw, type, loc);
  }

  /// A value of `type` from bytes (low byte first): slices of the values
  /// they came from, concatenated; untracked if any byte is not a value
  /// (a stack address read back whole is that address).
  std::optional<LV> compose(ArrayRef<Byte> raw, Type type, Location loc) {
    unsigned n = raw.size();
    SmallVector<std::pair<Value, unsigned>> bytes;
    for (const Byte &x : raw)
      bytes.push_back({x.v, x.idx});
    // A stack address read back whole; anything else mixed with stack
    // address or untracked bytes is untracked.
    if (llvm::any_of(raw, [](const Byte &x) { return !x.v; })) {
      if (n == 8 && raw[0].stackOff &&
          llvm::all_of(llvm::enumerate(raw), [&](auto e) {
            return e.value().stackOff == raw[0].stackOff &&
                   e.value().idx == e.index();
          }))
        return LV::stack(*raw[0].stackOff);
      return LV();
    }
    SmallVector<Value> parts;
    for (unsigned i = 0; i < n;) {
      Value v = bytes[i].first;
      unsigned first = bytes[i].second, len = 1;
      while (i + len < n && bytes[i + len].first == v &&
             bytes[i + len].second == first + len)
        ++len;
      unsigned vw = v.getType().getIntOrFloatBitWidth();
      Value piece = v;
      if (first != 0 || len * 8 != vw) {
        APInt k;
        if (matchPattern(v, m_ConstantInt(&k)))
          piece = constant(k.extractBits(len * 8, first * 8), loc);
        else
          piece = mach::SliceOp::create(b, loc, b.getIntegerType(len * 8), v,
                                        first * 8);
      }
      parts.push_back(piece);
      i += len;
    }
    if (parts.size() == 1)
      return LV::val(parts[0]);
    // All constant: one constant.
    APInt all(n * 8, 0);
    unsigned pos = 0;
    bool allConst = true;
    for (Value p : parts) {
      APInt k;
      if (!matchPattern(p, m_ConstantInt(&k))) {
        allConst = false;
        break;
      }
      all.insertBits(k, pos);
      pos += k.getBitWidth();
    }
    if (allConst)
      return LV::val(constant(all, loc));
    return LV::val(mach::ConcatOp::create(b, loc, type, parts).getResult());
  }

  std::optional<func::FuncOp> liftCallee(uint64_t addr) {
    if (auto it = lifted.find(addr); it != lifted.end())
      return it->second;
    x86::LiftOptions lo;
    lo.stubUntranslatable = true;
    auto f = x86::liftFunctionResolved(
        *callees, image, addr, llvm::formatv("callee_{0:x}", addr).str(), lo,
        opts.resolve);
    if (failed(f))
      return std::nullopt;
    PassManager pm(b.getContext(), func::FuncOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    (void)pm.run(*f);
    ++stats.callees;
    lifted[addr] = *f;
    return *f;
  }
};

struct StripVMPass : PassWrapper<StripVMPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StripVMPass)
  StringRef getArgument() const override { return "vm-strip"; }
  StringRef getDescription() const override {
    return "Erase the vm dialect's records of recovered virtual machines";
  }
  void runOnOperation() override {
    SmallVector<Operation *> dead;
    getOperation()->walk([&](Operation *op) {
      if (isa<EnterOp, InsnOp, ExitOp>(op))
        dead.push_back(op);
    });
    for (Operation *op : dead)
      op->erase();
  }
};

} // namespace

namespace {

LogicalResult attempt(func::FuncOp fn, const BinaryImage &image,
                      const DevirtualizeOptions &options,
                      DevirtualizeStats &stats, const common::ArchInfo *arch,
                      uint64_t entryAddr, bool assume) {
  OpBuilder mb(fn);
  auto out = func::FuncOp::create(mb, fn.getLoc(), (fn.getName() + ".devirt").str(),
                                  fn.getFunctionType());
  Block *entry = out.addEntryBlock();
  OpBuilder b = OpBuilder::atBlockEnd(entry);
  SmallVector<LV> args;
  for (BlockArgument a : entry->getArguments()) {
    unsigned i = a.getArgNumber();
    if (i == arch->spIdx) {
      args.push_back(LV::stack(0));
    } else if (i == arch->memIdx) {
      auto m = std::make_shared<Memory>();
      m->token = a;
      args.push_back(LV::memory(m));
    } else {
      args.push_back(LV::val(a));
    }
  }
  Evaluator ev(image, options, stats, b, assume);
  auto res = ev.run(fn, args, 0, entryAddr);
  auto giveUp = [&](const std::string &why) {
    stats.failure = why;
    out.erase();
    return failure();
  };
  if (!res) {
    bool dispatches = false;
    fn.walk([&](cf::SwitchOp sw) {
      dispatches |= Evaluator::isDispatch(sw.getFlag());
    });
    if (!stats.interpreters && dispatches)
      return giveUp("this function is the interpreter itself (" + ev.failure +
                    "): it dispatches on bytecode it is given, so there is "
                    "no fixed program to recover; devirtualize a function "
                    "that calls it with constant bytecode (see its xrefs)");
    return giveUp(ev.failure);
  }
  if (!stats.interpreters)
    return giveUp("no interpreter run (no dispatch over fetched bytecode)");
  SmallVector<Value> rets;
  for (auto [i, lv] : llvm::enumerate(*res)) {
    switch (lv.kind) {
    case LV::Val:
      rets.push_back(lv.v);
      break;
    case LV::Mem:
      rets.push_back(lv.mem->token);
      break;
    case LV::Stack:
      // Exact: entry sp + offset (sp itself; a scratch register left
      // pointing into a frame).
      rets.push_back(arith::AddIOp::create(
          b, fn.getLoc(), entry->getArgument(arch->spIdx),
          arith::ConstantOp::create(b, fn.getLoc(), b.getI64Type(),
                                    b.getI64IntegerAttr(lv.off))));
      break;
    case LV::None:
      // Flags are dead across a return (every convention); anything else
      // the caller might read.
      if (i < arch->flagIdx0 || i >= arch->flagIdx0 + arch->numFlags)
        return giveUp(llvm::formatv("an untracked value is returned ({0})",
                                    arch->valueName(i))
                          .str());
      rets.push_back(arith::ConstantOp::create(
          b, fn.getLoc(), entry->getArgument(i).getType(),
          b.getIntegerAttr(entry->getArgument(i).getType(), 0)));
      break;
    }
  }
  func::ReturnOp::create(b, fn.getLoc(), rets);
  fn.getBody().dropAllReferences();
  fn.getBody().getBlocks().clear();
  fn.getBody().takeBody(out.getBody());
  out.erase();
  return success();
}

} // namespace

LogicalResult vm::devirtualize(func::FuncOp fn, const BinaryImage &image,
                               const DevirtualizeOptions &options,
                               DevirtualizeStats &stats) {
  MLIRContext *ctx = fn.getContext();
  ctx->loadDialect<VMDialect>();
  const common::ArchInfo *arch = common::archOf(fn);
  if (!arch || fn.getBody().empty()) {
    stats.failure = "not a lifted function";
    return failure();
  }
  uint64_t entryAddr = 0;
  if (auto e = fn->getAttrOfType<IntegerAttr>("kraftwerk.entry"))
    entryAddr = e.getValue().getZExtValue();

  // Exact first; then, if allowed, with writable memory read before it is
  // written holding its initial value (stated in stats.assumptions).
  stats = DevirtualizeStats();
  LogicalResult exactResult =
      attempt(fn, image, options, stats, arch, entryAddr, false);
  if (succeeded(exactResult) || !options.assumeInitialGlobals)
    return exactResult;
  DevirtualizeStats exact = stats;
  stats = DevirtualizeStats();
  if (succeeded(attempt(fn, image, options, stats, arch, entryAddr, true))) {
    if (!stats.assumptions.empty()) {
      // Recorded on the function too, for anyone reading the IR.
      SmallVector<Attribute> as;
      for (const auto &r : assumedRanges(stats))
        as.push_back(StringAttr::get(ctx, r));
      fn->setAttr("kraftwerk.vm.assumes", ArrayAttr::get(ctx, as));
    }
    return success();
  }
  // Both failed: the reason of whichever got further.
  if (stats.assumptions.empty())
    stats = exact;
  else
    stats.failure += " (assuming the initial values of writable memory)";
  return failure();
}

std::vector<std::string> vm::assumedRanges(const DevirtualizeStats &stats) {
  std::vector<std::string> out;
  auto &m = stats.assumptions;
  for (auto it = m.begin(); it != m.end();) {
    uint64_t lo = it->first;
    std::string hex;
    uint64_t next = lo;
    while (it != m.end() && it->first == next) {
      hex.insert(0, llvm::formatv("{0:x-2}", it->second).str()); // low byte last
      ++next;
      ++it;
    }
    out.push_back(llvm::formatv("[{0:x}, {1} byte{2}] = 0x{3}", lo, next - lo,
                                next - lo == 1 ? "" : "s", hex)
                      .str());
  }
  return out;
}

std::unique_ptr<Pass> vm::createStripVMPass() {
  return std::make_unique<StripVMPass>();
}

void vm::registerVMPasses() { PassRegistration<StripVMPass>(); }
