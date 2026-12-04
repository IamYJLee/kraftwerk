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
// - direct calls are evaluated inline through their lifted (resolved) IR,
//   and threaded-code indirect jumps (`mach.jump_indirect`) to constant code
//   addresses lift and evaluate handler fragments on demand;
// - branches and switches are decided by constants, or reconvergent diamond
//   branches (junk obfuscation diamonds or straight-line select diamonds)
//   are evaluated on both arms and merged at their common join point;
// - calls (or VM-exit returns) to external imports (IAT/GOT slots or import
//   thunks) are emitted as `mach.call` using the target ABI, with their
//   return values remaining symbolic.
//
// What remains is the computation on the real inputs. Each dispatch through
// a table indexed by a fetched byte becomes a `vm.insn` (vip, opcode,
// handler, dispatcher), bracketed by `vm.enter` / `vm.exit` per interpreter
// run, so the recovered bytecode program is part of the IR.
//
// Exactness: values that are not tracked stop the evaluation (and leave the
// function as it was) instead of being guessed: an unmergeable branch on
// input data, a stack address used as data or stored elsewhere, a read of
// stack bytes no store wrote, an unresolved indirect jump or call, system
// calls, the budget.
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
#include "kraftwerk/Target/Common/Convention.h"
#include "kraftwerk/Target/X86/Lifter.h"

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
/// (entry sp + stackOff), of the caller's return address (retAddr), or
/// untracked (none of those).
struct Byte {
  Value v;
  std::optional<int64_t> stackOff;
  int64_t stackOff2 = 0; // when stackScale == 2 (StackSelect): false offset
  int8_t stackScale = 0; // +1: +sp+off, -1: -sp+off, 2: StackSelect(v ? off : off2)
  unsigned idx = 0;
  bool retAddr = false;

  bool operator==(const Byte &o) const {
    return v == o.v && stackOff == o.stackOff && stackOff2 == o.stackOff2 &&
           stackScale == o.stackScale && idx == o.idx && retAddr == o.retAddr;
  }
  bool operator!=(const Byte &o) const { return !(*this == o); }
};
struct PendingStore {
  Value addr;
  Value val;
  Location loc;
};
struct Memory {
  std::map<int64_t, Byte> bytes;    // the stack: entry sp + offset
  std::map<uint64_t, Byte> globals; // stored at constant addresses
  std::vector<PendingStore> pendingStores; // deferred stores inside evalDiamond
  bool unknownStore = false;        // a store through an unknown address
  bool externalCall = false;        // an external API call ran
  bool stackEscaped = false;        // a stack pointer escaped to an external call
  int64_t escapedFloor = INT64_MAX; // lowest sp-relative offset visible via token
  Value token;
};
using MemoryPtr = std::shared_ptr<const Memory>;

/// What an IR value is during the evaluation.
struct LV {
  enum Kind { None, Val, Stack, StackSelect, Mem, RetAddr } kind = None;
  Value v;           // Val: emitted value; StackSelect: i1 condition
  int64_t off = 0;   // Stack: scale * entry_sp + off; StackSelect: true offset
  int64_t off2 = 0;  // StackSelect: false offset
  int8_t scale = 1;  // Stack: +1 or -1 (closed under ~x and -x)
  MemoryPtr mem;     // Mem

  static LV val(Value v) { LV l; l.kind = Val; l.v = v; return l; }
  static LV stack(int64_t o, int8_t s = 1) {
    LV l; l.kind = Stack; l.off = o; l.scale = s; return l;
  }
  static LV stackSelect(Value cond, int64_t trueOff, int64_t falseOff) {
    if (trueOff == falseOff)
      return stack(trueOff, 1);
    LV l;
    l.kind = StackSelect;
    l.v = cond;
    l.off = trueOff;
    l.off2 = falseOff;
    return l;
  }
  static LV memory(MemoryPtr m) { LV l; l.kind = Mem; l.mem = std::move(m); return l; }
  static LV retAddr() { LV l; l.kind = RetAddr; return l; }
};

struct ImportTarget {
  Value targetVal; // SSA value passed to mach.call
  std::string name;
  uint64_t key = 0; // IAT slot or thunk address (for diamond matching)
};

class Evaluator {
public:
  Evaluator(const BinaryImage &image, const common::ArchInfo *arch,
            const DevirtualizeOptions &opts, DevirtualizeStats &stats,
            OpBuilder &b, Value entrySp, Value entryMem, bool assume)
      : image(image), arch(arch), opts(opts), stats(stats), b(b),
        entrySp(entrySp), entryMem(entryMem), assume(assume),
        callees(ModuleOp::create(b.getUnknownLoc())) {
    for (const auto &seg : image.segments())
      if (seg.name == ".loader_heap")
        loaderHeapRanges.push_back({seg.addr, seg.addr + seg.bytes.size()});
  }

  /// Evaluates the top-level function `f` into `out`, emitting multi-block CFG
  /// (`cf.cond_br` + `func.return`) whenever control flow splits on input data
  /// (either native branches or virtual conditional branches).
  bool runTop(func::FuncOp f, func::FuncOp out, ArrayRef<LV> args,
              uint64_t entry) {
    rootEntry = entry;
    struct Task {
      Block *outBlk;
      Block *blk;
      unsigned startOpIdx;
      DenseMap<Value, LV> env;
      Frame frame;
      std::optional<std::pair<uint64_t, uint64_t>> fetch;
    };

    DenseMap<Value, LV> initEnv;
    Block *entrySrc = &f.front();
    for (auto [arg, lv] : llvm::zip(entrySrc->getArguments(), args))
      initEnv[arg] = lv;

    SmallVector<Task> worklist;
    worklist.push_back(Task{&out.front(), entrySrc, 0, std::move(initEnv),
                            Frame{entry, false, 0}, std::nullopt});

    constexpr unsigned kMaxSplits = 64;
    unsigned splits = 0;

    auto forkOnCond = [&](Location loc, Value cond, Task &cur,
                          unsigned resumeOpIdx, Block *trueSrc,
                          const SmallVector<LV> *trueArgs, Block *falseSrc,
                          const SmallVector<LV> *falseArgs) -> bool {
      if (++splits > kMaxSplits) {
        failAt("too many virtual branches", loc);
        return false;
      }
      Block *trueBB = out.addBlock();
      Block *falseBB = out.addBlock();
      cf::CondBranchOp::create(b, loc, cond, trueBB, falseBB);

      auto makeTask = [&](Block *dstOut, Block *srcBlk,
                          const SmallVector<LV> *srcArgs, bool val) {
        b.setInsertionPointToEnd(dstOut);
        CondSubst sub(*this, cond, val, loc);
        DenseMap<Value, LV> nextEnv;
        if (srcArgs) {
          for (auto [a, lv] : llvm::zip(srcBlk->getArguments(), *srcArgs))
            nextEnv[a] = sub.substLV(lv);
        } else {
          for (auto &[k, lv] : cur.env)
            nextEnv[k] = sub.substLV(lv);
        }
        return Task{dstOut, srcBlk, srcArgs ? 0u : resumeOpIdx,
                    std::move(nextEnv), cur.frame, cur.fetch};
      };

      Task fTask = makeTask(falseBB, falseSrc, falseArgs, false);
      Task tTask = makeTask(trueBB, trueSrc, trueArgs, true);
      worklist.push_back(std::move(fTask));
      worklist.push_back(std::move(tTask));
      return true;
    };

    allowSplit = true;
    while (!worklist.empty()) {
      Task task = std::move(worklist.back());
      worklist.pop_back();
      b.setInsertionPointToEnd(task.outBlk);
      lastFetch = task.fetch;

      while (true) {
        bool splitTriggered = false;
        unsigned opIdx = 0;
        for (Operation &op : task.blk->without_terminator()) {
          if (opIdx < task.startOpIdx) {
            ++opIdx;
            continue;
          }
          pendingSplit = Value();
          if (!evalOp(op, task.env, task.frame, /*depth=*/0)) {
            if (pendingSplit) {
              task.fetch = lastFetch;
              if (!forkOnCond(op.getLoc(), pendingSplit, task, opIdx, task.blk,
                              nullptr, task.blk, nullptr)) {
                allowSplit = false;
                return false;
              }
              splitTriggered = true;
              break;
            }
            allowSplit = false;
            return false;
          }
          ++opIdx;
        }
        if (splitTriggered)
          break;

        task.fetch = lastFetch;
        Operation *term = task.blk->getTerminator();
        if (auto ret = dyn_cast<func::ReturnOp>(term)) {
          SmallVector<LV> outVals;
          for (Value v : ret.getOperands())
            outVals.push_back(task.env.lookup(v));
          if (task.frame.entered)
            emitVMExit(term->getLoc(), task.frame);
          if (!emitReturn(term->getLoc(), outVals)) {
            allowSplit = false;
            return false;
          }
          break;
        }

        Block *next = nullptr;
        SmallVector<LV> nextVals;
        if (auto br = dyn_cast<cf::BranchOp>(term)) {
          next = br.getDest();
          for (Value v : br.getDestOperands())
            nextVals.push_back(task.env.lookup(v));
        } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
          LV condLV = task.env.lookup(cbr.getCondition());
          auto c = constOf(condLV);
          if (!c && condLV.kind == LV::Val && !containsUntracked(condLV.v) &&
              opts.resolve.proveCondition) {
            if (auto proven = opts.resolve.proveCondition(condLV.v))
              c = APInt(1, *proven ? 1 : 0);
          }
          if (c) {
            bool taken = !c->isZero();
            next = taken ? cbr.getTrueDest() : cbr.getFalseDest();
            auto ops =
                taken ? cbr.getTrueDestOperands() : cbr.getFalseDestOperands();
            for (Value v : ops)
              nextVals.push_back(task.env.lookup(v));
          } else {
            Value condVal =
                (condLV.kind == LV::Val && !containsUntracked(condLV.v))
                    ? condLV.v
                    : Value();
            auto merged = evalDiamond(cbr, condVal, task.env, task.frame, 0);
            if (merged) {
              if (merged->kind == DiamondMerge::Block) {
                next = merged->blk;
                nextVals = std::move(merged->vals);
              } else if (merged->kind == DiamondMerge::Return) {
                if (task.frame.entered)
                  emitVMExit(merged->loc, task.frame);
                if (!emitReturn(merged->loc, merged->vals)) {
                  allowSplit = false;
                  return false;
                }
                break;
              } else {
                if (merged->target.kind == LV::Val && !constOf(merged->target) &&
                    !containsUntracked(merged->target.v) &&
                    !matchImportTarget(merged->target)) {
                  if (auto tv = matchTwoValued(merged->target.v, merged->loc);
                      tv && tv->cond && !containsUntracked(tv->cond) &&
                      tv->cTrue != tv->cFalse) {
                    if (++splits > kMaxSplits) {
                      failAt("too many virtual branches", merged->loc);
                      allowSplit = false;
                      return false;
                    }
                    Block *trueBB = out.addBlock();
                    Block *falseBB = out.addBlock();
                    cf::CondBranchOp::create(b, merged->loc, tv->cond, trueBB,
                                             falseBB);
                    auto pushArm = [&](Block *dstOut, bool val,
                                       const APInt &dstPc) -> bool {
                      b.setInsertionPointToEnd(dstOut);
                      CondSubst sub(*this, tv->cond, val, merged->loc);
                      SmallVector<LV> armVals;
                      armVals.reserve(merged->vals.size());
                      for (const LV &lv : merged->vals)
                        armVals.push_back(sub.substLV(lv));
                      Frame armFrame = task.frame;
                      DenseMap<Value, LV> armEnv;
                      Block *armBlk = nullptr;
                      LV armTgt = LV::val(constant(dstPc, merged->loc));
                      lastFetch = task.fetch;
                      auto jumped = handleIndirectJump(
                          merged->loc, merged->isRet, armTgt, armVals, armFrame,
                          armEnv, armBlk);
                      if (jumped == JumpOutcome::Failed)
                        return false;
                      if (jumped == JumpOutcome::Returned)
                        return emitReturn(merged->loc, armVals);
                      worklist.push_back(Task{dstOut, armBlk, 0,
                                              std::move(armEnv), armFrame,
                                              lastFetch});
                      return true;
                    };
                    if (!pushArm(falseBB, false, tv->cFalse) ||
                        !pushArm(trueBB, true, tv->cTrue)) {
                      allowSplit = false;
                      return false;
                    }
                    break;
                  }
                }
                auto jumped = handleIndirectJump(
                    merged->loc, merged->isRet, merged->target, merged->vals,
                    task.frame, task.env, task.blk);
                if (jumped == JumpOutcome::Failed) {
                  allowSplit = false;
                  return false;
                }
                if (jumped == JumpOutcome::Returned) {
                  if (!emitReturn(merged->loc, merged->vals)) {
                    allowSplit = false;
                    return false;
                  }
                  break;
                }
                task.startOpIdx = 0;
                continue;
              }
            } else if (condVal) {
              SmallVector<LV> tOps, fOps;
              for (Value v : cbr.getTrueDestOperands())
                tOps.push_back(task.env.lookup(v));
              for (Value v : cbr.getFalseDestOperands())
                fOps.push_back(task.env.lookup(v));
              if (!forkOnCond(cbr.getLoc(), condVal, task, 0,
                              cbr.getTrueDest(), &tOps, cbr.getFalseDest(),
                              &fOps)) {
                allowSplit = false;
                return false;
              }
              break;
            } else {
              fail("a branch on untracked data", term);
              allowSplit = false;
              return false;
            }
          }
        } else if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
          auto c = constOf(task.env.lookup(sw.getFlag()));
          if (!c) {
            LV flv = task.env.lookup(sw.getFlag());
            if (flv.kind == LV::Val && !containsUntracked(flv.v)) {
              if (auto tv = matchTwoValued(flv.v, sw.getLoc());
                  tv && tv->cond && !containsUntracked(tv->cond)) {
                if (!forkOnCond(sw.getLoc(), tv->cond, task, opIdx, task.blk,
                                nullptr, task.blk, nullptr)) {
                  allowSplit = false;
                  return false;
                }
                break;
              }
            }
            fail("a switch on input data", term);
            allowSplit = false;
            return false;
          }
          next = sw.getDefaultDestination();
          auto ops = sw.getDefaultOperands();
          if (auto cases = sw.getCaseValues()) {
            unsigned i = 0;
            for (const APInt &k : cases->getValues<APInt>()) {
              if (k == c->zextOrTrunc(k.getBitWidth())) {
                next = sw.getCaseDestinations()[i];
                ops = sw.getCaseOperands(i);
                break;
              }
              ++i;
            }
          }
          for (Value v : ops)
            nextVals.push_back(task.env.lookup(v));
          if (isDispatch(sw.getFlag()))
            noteDispatch(term, *c, task.frame);
        } else if (auto jmp = dyn_cast<mach::JumpIndirectOp>(term)) {
          LV tgt = task.env.lookup(jmp.getTarget());
          if (tgt.kind == LV::Val && !constOf(tgt) && !containsUntracked(tgt.v) &&
              !matchImportTarget(tgt)) {
            if (auto tv = matchTwoValued(tgt.v, jmp.getLoc());
                tv && tv->cond && !containsUntracked(tv->cond) &&
                tv->cTrue != tv->cFalse) {
              if (!forkOnCond(jmp.getLoc(), tv->cond, task, opIdx, task.blk,
                              nullptr, task.blk, nullptr)) {
                allowSplit = false;
                return false;
              }
              break;
            }
          }
          SmallVector<LV> stateVals;
          for (Value v : jmp.getState())
            stateVals.push_back(task.env.lookup(v));
          bool isRet = jmp->hasAttr("kraftwerk.ret");
          auto jumped = handleIndirectJump(jmp.getLoc(), isRet, tgt, stateVals,
                                           task.frame, task.env, task.blk);
          if (jumped == JumpOutcome::Failed) {
            allowSplit = false;
            return false;
          }
          if (jumped == JumpOutcome::Returned) {
            if (!emitReturn(jmp.getLoc(), stateVals)) {
              allowSplit = false;
              return false;
            }
            break;
          }
          task.startOpIdx = 0;
          continue;
        } else {
          fail(("a terminator it does not evaluate: " +
                term->getName().getStringRef())
                   .str(),
               term);
          allowSplit = false;
          return false;
        }

        for (auto [arg, lv] : llvm::zip(next->getArguments(), nextVals))
          task.env[arg] = lv;
        task.blk = next;
        task.startOpIdx = 0;
      }
    }
    allowSplit = false;
    return true;
  }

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
        if (frame.entered)
          emitVMExit(term->getLoc(), frame);
        return out;
      }
      Block *next = nullptr;
      SmallVector<LV> nextVals;
      if (auto br = dyn_cast<cf::BranchOp>(term)) {
        next = br.getDest();
        for (Value v : br.getDestOperands())
          nextVals.push_back(env.lookup(v));
      } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
        LV condLV = env.lookup(cbr.getCondition());
        auto c = constOf(condLV);
        if (!c && condLV.kind == LV::Val && !containsUntracked(condLV.v) &&
            opts.resolve.proveCondition) {
          if (auto proven = opts.resolve.proveCondition(condLV.v))
            c = APInt(1, *proven ? 1 : 0);
        }
        if (c) {
          bool taken = !c->isZero();
          next = taken ? cbr.getTrueDest() : cbr.getFalseDest();
          auto ops =
              taken ? cbr.getTrueDestOperands() : cbr.getFalseDestOperands();
          for (Value v : ops)
            nextVals.push_back(env.lookup(v));
        } else {
          Value condVal =
              (condLV.kind == LV::Val && !containsUntracked(condLV.v))
                  ? condLV.v
                  : Value();
          auto merged = evalDiamond(cbr, condVal, env, frame, depth);
          if (!merged)
            return fail(condVal ? "a branch on input data"
                                : "a branch on untracked data",
                        term);
          if (merged->kind == DiamondMerge::Block) {
            next = merged->blk;
            nextVals = std::move(merged->vals);
          } else if (merged->kind == DiamondMerge::Return) {
            if (frame.entered)
              emitVMExit(merged->loc, frame);
            return merged->vals;
          } else {
            // Merged at a common JumpIndirect target.
            auto jumped = handleIndirectJump(merged->loc, merged->isRet,
                                             merged->target, merged->vals,
                                             frame, env, blk);
            if (jumped == JumpOutcome::Failed)
              return std::nullopt;
            if (jumped == JumpOutcome::Returned)
              return merged->vals;
            continue;
          }
        }
      } else if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
        auto c = constOf(env.lookup(sw.getFlag()));
        if (!c)
          return fail("a switch on input data", term);
        next = sw.getDefaultDestination();
        auto ops = sw.getDefaultOperands();
        if (auto cases = sw.getCaseValues()) {
          unsigned i = 0;
          for (const APInt &k : cases->getValues<APInt>()) {
            if (k == c->zextOrTrunc(k.getBitWidth())) {
              next = sw.getCaseDestinations()[i];
              ops = sw.getCaseOperands(i);
              break;
            }
            ++i;
          }
        }
        for (Value v : ops)
          nextVals.push_back(env.lookup(v));
        if (isDispatch(sw.getFlag()))
          noteDispatch(term, *c, frame);
      } else if (auto jmp = dyn_cast<mach::JumpIndirectOp>(term)) {
        LV tgt = env.lookup(jmp.getTarget());
        SmallVector<LV> stateVals;
        for (Value v : jmp.getState())
          stateVals.push_back(env.lookup(v));
        bool isRet = jmp->hasAttr("kraftwerk.ret");
        auto jumped = handleIndirectJump(jmp.getLoc(), isRet, tgt, stateVals,
                                         frame, env, blk);
        if (jumped == JumpOutcome::Failed)
          return std::nullopt;
        if (jumped == JumpOutcome::Returned)
          return stateVals;
        continue;
      } else {
        return fail(("a terminator it does not evaluate: " +
                     term->getName().getStringRef())
                        .str(),
                    term);
      }
      for (auto [arg, lv] : llvm::zip(next->getArguments(), nextVals))
        env[arg] = lv;
      blk = next;
    }
  }

  std::string failure;

  void recordEnvAssumptions() const {
    if (assumedRdtsc)
      stats.envAssumptions.push_back(
          llvm::formatv("rdtsc = 0 ({0} {1})", assumedRdtsc,
                        assumedRdtsc == 1 ? "query" : "queries")
              .str());
    for (uint32_t leaf : assumedCpuid)
      stats.envAssumptions.push_back(
          llvm::formatv("cpuid({0:x}) from loader CPU", leaf).str());
    for (const std::string &name : assumedNoBreakpoints)
      stats.envAssumptions.push_back("no 0xCC breakpoint on " + name);
  }

private:
  struct Frame {
    uint64_t entry;
    bool entered;
    unsigned insns;
  };

  enum class JumpOutcome { Continue, Returned, Failed };

  struct DiamondMerge {
    enum Kind { Block, Return, IndirectJump } kind = Block;
    mlir::Block *blk = nullptr;
    Location loc;
    bool isRet = false;
    LV target;
    SmallVector<LV> vals;
    DiamondMerge(Location l) : loc(l) {}
  };

  const BinaryImage &image;
  const common::ArchInfo *arch;
  const DevirtualizeOptions &opts;
  DevirtualizeStats &stats;
  OpBuilder &b;
  uint64_t rootEntry = 0;
  Value entrySp;
  Value entryMem;
  Value retAddrSym; // lazy load of [entry_sp] if the VM inspects *retAddr
  bool assume; // writable bytes not yet written hold their image value
  unsigned assumedRdtsc = 0;
  std::set<uint32_t> assumedCpuid;
  std::set<std::string> assumedNoBreakpoints;
  std::set<uint64_t> interpreterCallees;
  SmallVector<std::pair<uint64_t, uint64_t>, 2> loaderHeapRanges;
  int64_t minMaterializedStackOff = INT64_MAX;

  bool isLoaderHeap(uint64_t a) const {
    for (auto [lo, hi] : loaderHeapRanges)
      if (a >= lo && a < hi)
        return true;
    return false;
  }

  bool exprUsesValue(Value root, Value needle) const {
    if (!root || !needle)
      return false;
    SmallVector<Value> work{root};
    DenseSet<Value> seen;
    while (!work.empty() && seen.size() < 64) {
      Value cur = work.pop_back_val();
      if (cur == needle)
        return true;
      if (!cur || !seen.insert(cur).second)
        continue;
      if (Operation *d = cur.getDefiningOp())
        for (Value o : d->getOperands())
          work.push_back(o);
    }
    return false;
  }
  unsigned diamondDepth = 0;
  bool allowSplit = false;
  Value pendingSplit;
  OwningOpRef<ModuleOp> callees;

  /// Substitutes a known boolean condition `cond == val` into emitted SSA
  /// values and `LV` states, folding `arith.select`, `StackSelect`, and pure
  /// ops that depend on `cond`.
  struct CondSubst {
    Evaluator &ev;
    Value cond;
    bool condVal;
    Location loc;
    DenseMap<Value, Value> memo;

    CondSubst(Evaluator &ev, Value cond, bool condVal, Location loc)
        : ev(ev), cond(cond), condVal(condVal), loc(loc) {
      Value c = ev.constant(APInt(1, condVal ? 1 : 0), loc);
      memo[cond] = c;
      // If cond is `!base`, also bind `base = !condVal`.
      if (auto xo = cond.getDefiningOp<arith::XOrIOp>()) {
        APInt k;
        if (matchPattern(xo.getRhs(), m_ConstantInt(&k)) && k.isAllOnes())
          memo[xo.getLhs()] = ev.constant(APInt(1, condVal ? 0 : 1), loc);
        else if (matchPattern(xo.getLhs(), m_ConstantInt(&k)) && k.isAllOnes())
          memo[xo.getRhs()] = ev.constant(APInt(1, condVal ? 0 : 1), loc);
      }
    }

    Value substVal(Value v, unsigned depth = 0) {
      if (!v)
        return v;
      if (auto it = memo.find(v); it != memo.end())
        return it->second;
      if (depth > 24)
        return v;
      Operation *def = v.getDefiningOp();
      if (!def || def->getNumResults() != 1 || !isMemoryEffectFree(def))
        return memo[v] = v;

      if (auto sel = dyn_cast<arith::SelectOp>(def)) {
        Value sc = substVal(sel.getCondition(), depth + 1);
        APInt ck;
        if (matchPattern(sc, m_ConstantInt(&ck))) {
          Value chosen =
              substVal(ck.isZero() ? sel.getFalseValue() : sel.getTrueValue(),
                       depth + 1);
          return memo[v] = chosen;
        }
        Value st = substVal(sel.getTrueValue(), depth + 1);
        Value sf = substVal(sel.getFalseValue(), depth + 1);
        if (sc == sel.getCondition() && st == sel.getTrueValue() &&
            sf == sel.getFalseValue())
          return memo[v] = v;
        return memo[v] = arith::SelectOp::create(ev.b, loc, sc, st, sf);
      }

      IRMapping map;
      bool changed = false;
      for (Value o : def->getOperands()) {
        Value no = substVal(o, depth + 1);
        if (no != o)
          changed = true;
        map.map(o, no);
      }
      if (!changed)
        return memo[v] = v;

      Operation *c = ev.b.clone(*def, map);
      SmallVector<OpFoldResult> folded;
      if (succeeded(c->fold(folded)) && folded.size() == 1) {
        Value res;
        if (auto fv = dyn_cast<Value>(folded[0]))
          res = fv;
        else if (auto attr = dyn_cast<Attribute>(folded[0]))
          res = arith::ConstantOp::create(ev.b, loc, v.getType(),
                                          cast<TypedAttr>(attr));
        if (res) {
          c->erase();
          return memo[v] = res;
        }
      }
      return memo[v] = c->getResult(0);
    }

    Byte substByte(const Byte &byte) {
      Byte out = byte;
      if (out.stackScale == 2 && out.v) {
        Value sc = substVal(out.v);
        APInt ck;
        if (matchPattern(sc, m_ConstantInt(&ck))) {
          out.v = Value();
          out.stackOff = ck.isZero() ? out.stackOff2 : *out.stackOff;
          out.stackOff2 = 0;
          out.stackScale = 1;
        } else {
          out.v = sc;
        }
      } else if (out.v) {
        out.v = substVal(out.v);
      }
      return out;
    }

    LV substLV(const LV &lv) {
      switch (lv.kind) {
      case LV::None:
      case LV::Stack:
      case LV::RetAddr:
        return lv;
      case LV::StackSelect: {
        Value sc = substVal(lv.v);
        APInt ck;
        if (matchPattern(sc, m_ConstantInt(&ck)))
          return LV::stack(ck.isZero() ? lv.off2 : lv.off, 1);
        return LV::stackSelect(sc, lv.off, lv.off2);
      }
      case LV::Val:
        return LV::val(substVal(lv.v));
      case LV::Mem: {
        auto m = std::make_shared<Memory>(*lv.mem);
        for (auto &[off, byte] : m->bytes)
          byte = substByte(byte);
        for (auto &[addr, byte] : m->globals)
          byte = substByte(byte);
        return LV::memory(m);
      }
      }
      return lv;
    }
  };

  bool emitReturn(Location loc, ArrayRef<LV> outVals) {
    Block *entry = entrySp.getParentBlock();
    SmallVector<Value> rets;
    for (auto [i, lv] : llvm::enumerate(outVals)) {
      switch (lv.kind) {
      case LV::Val:
        if (containsUntracked(lv.v)) {
          if (i < arch->flagIdx0 || i >= arch->flagIdx0 + arch->numFlags) {
            failAt(llvm::formatv("an untracked value is returned ({0})",
                                 arch->valueName(i))
                       .str(),
                   loc);
            return false;
          }
          rets.push_back(arith::ConstantOp::create(
              b, loc, entry->getArgument(i).getType(),
              b.getIntegerAttr(entry->getArgument(i).getType(), 0)));
        } else {
          rets.push_back(lv.v);
        }
        break;
      case LV::Mem:
        rets.push_back(lv.mem->token);
        break;
      case LV::Stack: {
        Value offC = arith::ConstantOp::create(b, loc, b.getI64Type(),
                                               b.getI64IntegerAttr(lv.off));
        rets.push_back(lv.scale == 1
                           ? Value(arith::AddIOp::create(b, loc, entrySp, offC))
                           : Value(arith::SubIOp::create(b, loc, offC, entrySp)));
        break;
      }
      case LV::StackSelect: {
        Value tOff = arith::ConstantOp::create(b, loc, b.getI64Type(),
                                               b.getI64IntegerAttr(lv.off));
        Value fOff = arith::ConstantOp::create(b, loc, b.getI64Type(),
                                               b.getI64IntegerAttr(lv.off2));
        Value selOff = arith::SelectOp::create(b, loc, lv.v, tOff, fOff);
        rets.push_back(arith::AddIOp::create(b, loc, entrySp, selOff));
        break;
      }
      case LV::None:
      case LV::RetAddr:
        if (i < arch->flagIdx0 || i >= arch->flagIdx0 + arch->numFlags) {
          failAt(llvm::formatv("an untracked value is returned ({0})",
                               arch->valueName(i))
                     .str(),
                 loc);
          return false;
        }
        rets.push_back(arith::ConstantOp::create(
            b, loc, entry->getArgument(i).getType(),
            b.getIntegerAttr(entry->getArgument(i).getType(), 0)));
        break;
      }
    }
    func::ReturnOp::create(b, loc, rets);
    return true;
  }
  std::map<uint64_t, func::FuncOp> lifted;
  std::map<uint64_t, func::FuncOp> fragments;
  DenseSet<Value> untrackedUndefs;
  // The last byte fetched from memory (the opcode before a dispatch):
  // address and value.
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

  std::nullopt_t failAt(const std::string &why, Location loc) {
    if (failure.empty()) {
      failure = why;
      if (auto a = addrOf(loc))
        failure += llvm::formatv(" at {0:x}", *a).str();
    }
    return std::nullopt;
  }

  void emitVMExit(Location loc, Frame &frame) {
    ExitOp::create(b, loc, b.getI64IntegerAttr(frame.insns));
    frame.entered = false;
    frame.insns = 0;
  }

  static std::optional<APInt> constOf(const LV &lv) {
    APInt k;
    if (lv.kind == LV::Val && lv.v && matchPattern(lv.v, m_ConstantInt(&k)))
      return k;
    return std::nullopt;
  }

  Value constant(const APInt &v, Location loc) {
    return arith::ConstantOp::create(
        b, loc, b.getIntegerType(v.getBitWidth()),
        b.getIntegerAttr(b.getIntegerType(v.getBitWidth()), v));
  }

  Value makeUntrackedUndef(Type ty, Location loc) {
    Value u = mach::UndefOp::create(b, loc, ty);
    untrackedUndefs.insert(u);
    return u;
  }

  bool containsUntracked(Value v, unsigned depth = 0) const {
    if (!v || depth > 16)
      return false;
    if (untrackedUndefs.contains(v))
      return true;
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (isa<arith::ConstantOp, mach::LoadOp, mach::CallOp, mach::OpaqueOp>(def))
      return false;
    for (Value op : def->getOperands())
      if (containsUntracked(op, depth + 1))
        return true;
    return false;
  }

  /// Extract a single byte from `v` when storing to stack, returning an
  /// untracked Byte{} if that byte comes solely from an untracked undef.
  Byte stackByteOf(Value v, unsigned byteIdx) const {
    if (!untrackedUndefs.empty()) {
      // Peel mach::InsertOp chains to see whether byte `byteIdx` is clean.
      unsigned bitOff = byteIdx * 8;
      Value cur = v;
      while (cur) {
        if (untrackedUndefs.contains(cur))
          return Byte{};
        if (auto ins = cur.getDefiningOp<mach::InsertOp>()) {
          unsigned io = ins.getOffset();
          unsigned iw = ins.getValue().getType().getIntOrFloatBitWidth();
          if (bitOff >= io && bitOff + 8 <= io + iw) {
            cur = ins.getValue();
            bitOff -= io;
            continue;
          }
          if (bitOff + 8 <= io || bitOff >= io + iw) {
            cur = ins.getDest();
            continue;
          }
        }
        break;
      }
      if (cur != v && bitOff % 8 == 0 && !containsUntracked(cur))
        return Byte{cur, std::nullopt, 0, 0, bitOff / 8, false};
      if (containsUntracked(cur))
        return Byte{};
    }
    return Byte{v, std::nullopt, 0, 0, byteIdx, false};
  }

  /// A dispatch: the switch decides on a value loaded from memory (the
  /// handler table), possibly extended.
public:
  static bool isDispatch(Value flag) {
    for (unsigned i = 0; i < 6 && flag; ++i) {
      Operation *d = flag.getDefiningOp();
      if (!d)
        return false;
      if (isa<mach::LoadOp>(d))
        return true;
      if (isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp, arith::ShLIOp,
              arith::ShRUIOp>(d))
        flag = d->getOperand(0);
      else if (isa<arith::AddIOp, arith::SubIOp, arith::XOrIOp, arith::OrIOp>(d))
        flag = d->getOperand(0).getDefiningOp<mach::LoadOp>() ? d->getOperand(0)
               : d->getOperand(1).getDefiningOp<mach::LoadOp>()
                   ? d->getOperand(1)
                   : d->getOperand(0);
      else
        return false;
    }
    return false;
  }

private:
  void noteDispatch(Location loc, const APInt &target, Frame &frame) {
    if (!lastFetch)
      return;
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
    lastFetch.reset();
  }

  void noteDispatch(Operation *op, const APInt &target, Frame &frame) {
    noteDispatch(op->getLoc(), target, frame);
  }

  x86::Convention effectiveConvention() const {
    x86::Convention conv = opts.resolve.stack.convention;
    if (conv != x86::Convention::None)
      return conv;
    if (arch->arch == common::Arch::X86_64)
      return image.isPE() ? x86::Convention::Win64 : x86::Convention::SysV;
    if (arch->arch == common::Arch::X86_32)
      return x86::Convention::Cdecl;
    return x86::Convention::SysV;
  }

  Value getRetAddrSym(Location loc) {
    if (!retAddrSym) {
      OpBuilder::InsertionGuard g(b);
      Block *blk = entrySp.getParentBlock();
      if (blk->empty())
        b.setInsertionPointToStart(blk);
      else
        b.setInsertionPoint(&blk->front());
      retAddrSym = mach::LoadOp::create(
          b, loc, b.getIntegerType(arch->pointerBytes * 8), entryMem, entrySp);
    }
    return retAddrSym;
  }

  bool exprReadsAddr(Value root, Value addr) const {
    SmallVector<Value> work{root};
    DenseSet<Value> seen;
    while (!work.empty() && seen.size() < 64) {
      Value cur = work.pop_back_val();
      if (!cur || !seen.insert(cur).second)
        continue;
      if (auto ld = cur.getDefiningOp<mach::LoadOp>()) {
        if (sameValue(ld.getAddr(), addr))
          return true;
        continue;
      }
      if (Operation *d = cur.getDefiningOp())
        for (Value o : d->getOperands())
          work.push_back(o);
    }
    return false;
  }

  bool exprReadsConstAddr(Value root, uint64_t addr) const {
    SmallVector<Value> work{root};
    DenseSet<Value> seen;
    while (!work.empty() && seen.size() < 64) {
      Value cur = work.pop_back_val();
      if (!cur || !seen.insert(cur).second)
        continue;
      if (auto ld = cur.getDefiningOp<mach::LoadOp>()) {
        APInt c;
        if (matchPattern(ld.getAddr(), m_ConstantInt(&c)) &&
            c.getZExtValue() == addr)
          return true;
        continue;
      }
      if (Operation *d = cur.getDefiningOp())
        for (Value o : d->getOperands())
          work.push_back(o);
    }
    return false;
  }

  std::optional<ImportTarget> matchImportTarget(const LV &tgt) {
    if (tgt.kind != LV::Val || !tgt.v)
      return std::nullopt;
    // Constant address of an import thunk (PLT / jmp [iat]).
    if (auto c = constOf(tgt)) {
      uint64_t a = c->getZExtValue();
      auto it = image.importThunks().find(a);
      if (it != image.importThunks().end())
        return ImportTarget{tgt.v, it->second, a};
      return std::nullopt;
    }
    // Load from an import pointer slot (IAT / GOT).
    auto matchDirectSlot = [&](Value v) -> std::optional<ImportTarget> {
      Value cur = v;
      if (auto ext = cur.getDefiningOp<arith::ExtUIOp>())
        cur = ext.getIn();
      if (auto ld = cur.getDefiningOp<mach::LoadOp>()) {
        APInt c;
        if (matchPattern(ld.getAddr(), m_ConstantInt(&c))) {
          uint64_t slot = c.getZExtValue();
          if (auto imp = image.importAt(slot))
            return ImportTarget{v, *imp, slot};
        }
      }
      return std::nullopt;
    };
    if (auto imp = matchDirectSlot(tgt.v))
      return imp;

    // Under assumptions: import pointer + anti-breakpoint offset
    // (VMProtect checks `*(uint8_t*)import == 0xCC` and adds a small offset
    // to skip/corrupt the call if a software breakpoint is set on the API).
    if (assume) {
      if (auto add = tgt.v.getDefiningOp<arith::AddIOp>()) {
        Value base = add.getLhs(), off = add.getRhs();
        auto imp = matchDirectSlot(base);
        if (!imp) {
          std::swap(base, off);
          imp = matchDirectSlot(base);
        }
        if (imp) {
          if (auto tv = matchTwoValued(off, tgt.v.getLoc())) {
            if (tv->cTrue.isZero() || tv->cFalse.isZero()) {
              if (!tv->cond || exprReadsAddr(tv->cond, base)) {
                assumedNoBreakpoints.insert(imp->name);
                return imp;
              }
            }
          }
        }
      }
      // External thunk constant + anti-breakpoint offset folded into a
      // two-valued expression (e.g. `(*(uint8_t*)thunk == 0xCC) ? thunk+2 : thunk`).
      if (auto tv = matchTwoValued(tgt.v, tgt.v.getLoc());
          tv && tv->cTrue != tv->cFalse) {
        auto tryThunk = [&](const APInt &cand) -> std::optional<ImportTarget> {
          uint64_t a = cand.getZExtValue();
          auto it = image.importThunks().find(a);
          if (it == image.importThunks().end())
            return std::nullopt;
          if (!tv->cond || exprReadsConstAddr(tv->cond, a)) {
            assumedNoBreakpoints.insert(it->second);
            return ImportTarget{constant(cand, tgt.v.getLoc()), it->second, a};
          }
          return std::nullopt;
        };
        if (auto imp = tryThunk(tv->cTrue))
          return imp;
        if (auto imp = tryThunk(tv->cFalse))
          return imp;
      }
    }
    return std::nullopt;
  }

  Value materializeStackAddr(int64_t off, int8_t scale, Location loc) {
    unsigned pw = arch->pointerBytes * 8;
    Value offC = constant(APInt(pw, uint64_t(off)), loc);
    if (scale == -1)
      return arith::SubIOp::create(b, loc, offC, entrySp);
    return off == 0 ? entrySp
                    : Value(arith::AddIOp::create(b, loc, entrySp, offC));
  }

  /// Flushes tracked non-RetAddr stack bytes at `off >= floor` into `token`
  /// via `mach.store` so an external call observes stack arguments and any
  /// local buffers whose address escaped. Sets `sawStackPtr` if a flushed
  /// stack slot holds a stack pointer.
  Value flushStackToMem(const Memory &m, int64_t floor, Value token,
                        Location loc, bool &sawStackPtr) {
    auto it = m.bytes.lower_bound(floor);
    while (it != m.bytes.end()) {
      int64_t off = it->first;
      const Byte &first = it->second;
      if (first.retAddr || (!first.v && !first.stackOff)) {
        ++it;
        continue;
      }
      // Contiguous whole stack pointer (Stack or StackSelect).
      if (first.stackOff && first.idx == 0) {
        unsigned pw = arch->pointerBytes;
        bool whole = true;
        auto probe = it;
        for (unsigned k = 0; k < pw; ++k) {
          if (probe == m.bytes.end() || probe->first != off + int64_t(k) ||
              probe->second.stackOff != first.stackOff ||
              probe->second.stackOff2 != first.stackOff2 ||
              probe->second.stackScale != first.stackScale ||
              probe->second.v != first.v || probe->second.idx != k) {
            whole = false;
            break;
          }
          ++probe;
        }
        if (whole) {
          sawStackPtr = true;
          Value ptrVal;
          if (first.stackScale == 2 && first.v && !containsUntracked(first.v)) {
            Value tAddr = materializeStackAddr(*first.stackOff, 1, loc);
            Value fAddr = materializeStackAddr(first.stackOff2, 1, loc);
            ptrVal = arith::SelectOp::create(b, loc, first.v, tAddr, fAddr);
          } else {
            ptrVal = materializeStackAddr(*first.stackOff, first.stackScale, loc);
          }
          Value addr = materializeStackAddr(off, 1, loc);
          token = mach::StoreOp::create(b, loc, token.getType(), ptrVal, token,
                                        addr);
          it = probe;
          continue;
        }
      }
      // Contiguous whole SSA value.
      if (first.v && !first.stackOff && !containsUntracked(first.v) &&
          first.idx == 0) {
        unsigned bw = first.v.getType().getIntOrFloatBitWidth();
        if (bw % 8 == 0) {
          unsigned nb = bw / 8;
          bool whole = true;
          auto probe = it;
          for (unsigned k = 0; k < nb; ++k) {
            if (probe == m.bytes.end() || probe->first != off + int64_t(k) ||
                probe->second.stackOff || probe->second.retAddr ||
                probe->second.v != first.v || probe->second.idx != k) {
              whole = false;
              break;
            }
            ++probe;
          }
          if (whole) {
            Value addr = materializeStackAddr(off, 1, loc);
            token = mach::StoreOp::create(b, loc, token.getType(), first.v,
                                          token, addr);
            it = probe;
            continue;
          }
        }
      }
      // Single byte fallback (skip partial stack pointers or untracked values).
      if (first.v && !first.stackOff && !containsUntracked(first.v)) {
        Value bv = extractByteVal(first, loc);
        Value addr = materializeStackAddr(off, 1, loc);
        token = mach::StoreOp::create(b, loc, token.getType(), bv, token, addr);
      }
      ++it;
    }
    return token;
  }

  /// Emit an external import call and compute the post-call machine state
  /// under the active calling convention.
  std::optional<SmallVector<LV>>
  emitExternalCall(Location loc, const ImportTarget &imp,
                   ArrayRef<LV> stateVals, TypeRange resultTypes) {
    if (diamondDepth > 0)
      return std::nullopt;
    if (stateVals.size() != arch->numValues)
      return failAt("an external call with unexpected state shape", loc);
    LV spLV = stateVals[arch->spIdx];
    LV memLV = stateVals[arch->memIdx];
    if (spLV.kind != LV::Stack)
      return failAt("an external call with untracked stack pointer", loc);
    if (memLV.kind != LV::Mem)
      return failAt("an external call with untracked memory state", loc);

    unsigned pops = 0;
    if (arch->arch == common::Arch::X86_32)
      pops = x86::importPops(imp.name);
    int64_t afterSp = spLV.off + int64_t(arch->callPushBytes) + int64_t(pops);

    auto ci = common::conventionInfo(effectiveConvention());
    bool stackEscapesNow = memLV.mem->stackEscaped;
    for (unsigned i = 0; i < stateVals.size(); ++i) {
      if (ci.arguments[i] &&
          (stateVals[i].kind == LV::Stack ||
           stateVals[i].kind == LV::StackSelect))
        stackEscapesNow = true;
    }

    // Flush caller's frame bytes at `off >= afterSp` (stack arguments and any
    // local buffers passed by pointer) to memory before the call.
    bool sawStackPtrOnStack = false;
    Value memToken = flushStackToMem(*memLV.mem, afterSp, memLV.mem->token, loc,
                                     sawStackPtrOnStack);
    if (sawStackPtrOnStack)
      stackEscapesNow = true;

    SmallVector<Value> callArgs;
    callArgs.reserve(stateVals.size());
    for (unsigned i = 0; i < stateVals.size(); ++i) {
      const LV &lv = stateVals[i];
      if (i == arch->spIdx) {
        callArgs.push_back(materializeStackAddr(lv.off, lv.scale, loc));
      } else if (i == arch->memIdx) {
        callArgs.push_back(memToken);
      } else if (lv.kind == LV::Val && !containsUntracked(lv.v)) {
        callArgs.push_back(lv.v);
      } else if (lv.kind == LV::Stack && lv.scale == 1) {
        if (ci.arguments[i])
          callArgs.push_back(materializeStackAddr(lv.off, lv.scale, loc));
        else
          callArgs.push_back(mach::UndefOp::create(b, loc, resultTypes[i]));
      } else if (lv.kind == LV::StackSelect && lv.v &&
                 !containsUntracked(lv.v)) {
        if (ci.arguments[i]) {
          Value tAddr = materializeStackAddr(lv.off, 1, loc);
          Value fAddr = materializeStackAddr(lv.off2, 1, loc);
          callArgs.push_back(
              arith::SelectOp::create(b, loc, lv.v, tAddr, fAddr));
        } else {
          callArgs.push_back(mach::UndefOp::create(b, loc, resultTypes[i]));
        }
      } else {
        // Untracked or RetAddr in a non-argument register (or dead flags).
        if (ci.arguments[i])
          return failAt(
              llvm::formatv(
                  "an untracked argument ({0}) passed to external call {1}",
                  arch->valueName(i), imp.name)
                  .str(),
              loc);
        callArgs.push_back(mach::UndefOp::create(b, loc, resultTypes[i]));
      }
    }

    auto call = mach::CallOp::create(b, loc, resultTypes, imp.targetVal,
                                     callArgs);
    if (pops)
      call->setAttr("kraftwerk.pops", b.getI64IntegerAttr(pops));

    auto nextMem = std::make_shared<Memory>(*memLV.mem);
    nextMem->token = call.getResult(arch->memIdx);
    nextMem->globals.clear();
    nextMem->externalCall = true;
    if (stackEscapesNow) {
      nextMem->stackEscaped = true;
      nextMem->escapedFloor = std::min(nextMem->escapedFloor, afterSp);
    }
    // Drop stack bytes below the returned stack pointer (callee's frame and
    // the popped return address). If a stack pointer escaped into the call,
    // also invalidate all non-RetAddr stack bytes at or above `afterSp` so
    // subsequent reads load the post-call values from `nextMem->token`.
    for (auto it = nextMem->bytes.begin(); it != nextMem->bytes.end();) {
      if (it->first < afterSp || (stackEscapesNow && !it->second.retAddr))
        it = nextMem->bytes.erase(it);
      else
        ++it;
    }

    SmallVector<LV> out(stateVals.size());
    for (unsigned i = 0; i < stateVals.size(); ++i) {
      if (i == arch->spIdx) {
        out[i] = LV::stack(afterSp);
      } else if (i == arch->memIdx) {
        out[i] = LV::memory(nextMem);
      } else if (ci.calleeSaved[i]) {
        out[i] = stateVals[i];
      } else {
        out[i] = LV::val(call.getResult(i));
      }
    }
    return out;
  }

  /// Handles `mach.jump_indirect` (including `ret` lifted with retProbes).
  /// Updates `env` and `blk` on Continue, or `stateVals` on Returned.
  JumpOutcome handleIndirectJump(Location loc, bool isRet, const LV &tgt,
                                 SmallVector<LV> &stateVals, Frame &frame,
                                 DenseMap<Value, LV> &env, Block *&blk) {
    // 1. Caller's original return address -> real function return.
    if (tgt.kind == LV::RetAddr) {
      if (frame.entered)
        emitVMExit(loc, frame);
      return JumpOutcome::Returned;
    }

    // 2. Jump / VM-exit-ret into an external import (IAT slot or thunk) or a
    // known local function start (e.g. a non-virtualized .pdata helper called
    // via VMExit).
    auto callTarget = matchImportTarget(tgt);
    if (!callTarget && isRet && (frame.entered || stats.interpreters > 0)) {
      if (auto c = constOf(tgt)) {
        uint64_t dst = c->getZExtValue();
        const auto &funcs = image.functions();
        if (dst != rootEntry && image.isExecutable(dst) &&
            std::binary_search(funcs.begin(), funcs.end(), dst)) {
          std::string name =
              image.symbolAt(dst).value_or(
                  llvm::formatv("sub_{0:x}", dst).str());
          callTarget = ImportTarget{tgt.v, std::move(name), dst};
        }
      }
    }
    if (callTarget) {
      if (frame.entered)
        emitVMExit(loc, frame);
      LV spLV = stateVals[arch->spIdx];
      LV memLV = stateVals[arch->memIdx];
      if (spLV.kind != LV::Stack || memLV.kind != LV::Mem) {
        failAt("an external call via indirect jump with untracked stack", loc);
        return JumpOutcome::Failed;
      }
      // Read the continuation return address sitting at [rsp] (pushed before
      // entering the callee, just as x86 `call` pushes its return address).
      auto contAddr = readStack(
          *memLV.mem, spLV.off, arch->pointerBytes,
          b.getIntegerType(arch->pointerBytes * 8), loc, nullptr);
      if (!contAddr)
        return JumpOutcome::Failed;

      SmallVector<Type> stateTypes = arch->types(b.getContext());
      auto after = emitExternalCall(loc, *callTarget, stateVals, stateTypes);
      if (!after)
        return JumpOutcome::Failed;
      stateVals = std::move(*after);

      // Tail-call to import: continuation is caller's return address.
      if (contAddr->kind == LV::RetAddr)
        return JumpOutcome::Returned;

      auto contPc = constOf(*contAddr);
      if (!contPc || !image.isExecutable(contPc->getZExtValue())) {
        failAt("an external call returned to an unknown address", loc);
        return JumpOutcome::Failed;
      }
      uint64_t nextPc = contPc->getZExtValue();
      auto frag = liftFragment(nextPc);
      if (!frag) {
        failAt(llvm::formatv("cannot lift continuation at {0:x}", nextPc).str(),
               loc);
        return JumpOutcome::Failed;
      }
      // Reset frame entry for any subsequent VM entry after the API call.
      frame.entry = nextPc;
      env.clear();
      blk = &frag->front();
      for (auto [arg, lv] : llvm::zip(blk->getArguments(), stateVals))
        env[arg] = lv;
      return JumpOutcome::Continue;
    }

    // 3. Constant executable address -> threaded handler dispatch or push/ret.
    if (auto c = constOf(tgt)) {
      uint64_t dst = c->getZExtValue();
      if (!isRet && addrOf(loc) && *addrOf(loc) == dst) {
        failAt(llvm::formatv("an unsupported instruction at {0:x}", dst).str(),
               loc);
        return JumpOutcome::Failed;
      }
      if (!image.isExecutable(dst)) {
        failAt(llvm::formatv("an indirect jump to non-executable {0:x}", dst)
                   .str(),
               loc);
        return JumpOutcome::Failed;
      }
      if (!isRet && lastFetch)
        noteDispatch(loc, *c, frame);
      else if (isRet && frame.entered)
        emitVMExit(loc, frame);
      auto frag = liftFragment(dst);
      if (!frag) {
        failAt(llvm::formatv("cannot lift indirect target {0:x}", dst).str(),
               loc);
        return JumpOutcome::Failed;
      }
      env.clear();
      blk = &frag->front();
      for (auto [arg, lv] : llvm::zip(blk->getArguments(), stateVals))
        env[arg] = lv;
      return JumpOutcome::Continue;
    }

    failAt("an unresolved indirect jump", loc);
    return JumpOutcome::Failed;
  }

  static bool sameValue(Value a, Value b, unsigned depth = 0) {
    if (a == b)
      return true;
    if (!a || !b || a.getType() != b.getType())
      return false;
    APInt ka, kb;
    if (matchPattern(a, m_ConstantInt(&ka)) &&
        matchPattern(b, m_ConstantInt(&kb)))
      return ka == kb;
    if (depth >= 16)
      return false;
    auto ra = dyn_cast<OpResult>(a), rb = dyn_cast<OpResult>(b);
    if (!ra || !rb || ra.getResultNumber() != rb.getResultNumber())
      return false;
    Operation *oa = ra.getOwner(), *ob = rb.getOwner();
    if (oa->getName() != ob->getName() ||
        oa->getNumOperands() != ob->getNumOperands() ||
        oa->getAttrDictionary() != ob->getAttrDictionary() ||
        (!isMemoryEffectFree(oa) && !isa<mach::LoadOp>(oa)))
      return false;
    for (unsigned i = 0; i < oa->getNumOperands(); ++i)
      if (!sameValue(oa->getOperand(i), ob->getOperand(i), depth + 1))
        return false;
    return true;
  }

  static bool equalByte(const Byte &a, const Byte &b) {
    if (a.retAddr != b.retAddr || a.stackOff != b.stackOff ||
        a.stackOff2 != b.stackOff2 || a.stackScale != b.stackScale)
      return false;
    if (a.stackScale == 2)
      return a.idx == b.idx && sameValue(a.v, b.v);
    if (a.retAddr || a.stackOff)
      return a.idx == b.idx;
    if (!a.v && !b.v)
      return true;
    if (!a.v || !b.v)
      return false;
    if (a.idx == b.idx && sameValue(a.v, b.v))
      return true;
    APInt ka, kb;
    if (matchPattern(a.v, m_ConstantInt(&ka)) &&
        matchPattern(b.v, m_ConstantInt(&kb)))
      return ka.extractBits(8, a.idx * 8) == kb.extractBits(8, b.idx * 8);
    return false;
  }

  static bool equalPendingStores(ArrayRef<PendingStore> a,
                                 ArrayRef<PendingStore> b) {
    if (a.size() != b.size())
      return false;
    for (size_t i = 0; i < a.size(); ++i)
      if (!sameValue(a[i].addr, b[i].addr) || !sameValue(a[i].val, b[i].val))
        return false;
    return true;
  }

  static bool equalLV(const LV &a, const LV &b) {
    if (a.kind != b.kind)
      return false;
    switch (a.kind) {
    case LV::None:
    case LV::RetAddr:
      return true;
    case LV::Stack:
      return a.off == b.off && a.scale == b.scale;
    case LV::StackSelect:
      return a.off == b.off && a.off2 == b.off2 && sameValue(a.v, b.v);
    case LV::Val:
      return sameValue(a.v, b.v);
    case LV::Mem: {
      if (a.mem == b.mem)
        return true;
      if (a.mem->token != b.mem->token ||
          a.mem->unknownStore != b.mem->unknownStore ||
          a.mem->externalCall != b.mem->externalCall ||
          a.mem->bytes.size() != b.mem->bytes.size() ||
          a.mem->globals.size() != b.mem->globals.size() ||
          !equalPendingStores(a.mem->pendingStores, b.mem->pendingStores))
        return false;
      for (auto itA = a.mem->bytes.begin(), itB = b.mem->bytes.begin();
           itA != a.mem->bytes.end(); ++itA, ++itB)
        if (itA->first != itB->first || !equalByte(itA->second, itB->second))
          return false;
      for (auto itA = a.mem->globals.begin(), itB = b.mem->globals.begin();
           itA != a.mem->globals.end(); ++itA, ++itB)
        if (itA->first != itB->first || !equalByte(itA->second, itB->second))
          return false;
      return true;
    }
    }
    return false;
  }

  Value extractByteVal(const Byte &byte, Location loc) {
    unsigned vw = byte.v.getType().getIntOrFloatBitWidth();
    if (byte.idx == 0 && vw == 8)
      return byte.v;
    APInt k;
    if (matchPattern(byte.v, m_ConstantInt(&k)))
      return constant(k.extractBits(8, byte.idx * 8), loc);
    return mach::SliceOp::create(b, loc, b.getI8Type(), byte.v, byte.idx * 8);
  }

  std::optional<LV> mergeLV(Value cond, const LV &t, const LV &f,
                            Location loc) {
    if (equalLV(t, f))
      return t;
    if (t.kind == LV::None || f.kind == LV::None)
      return LV();
    if (t.kind == LV::Val && f.kind == LV::Val &&
        t.v.getType() == f.v.getType()) {
      if (!cond || containsUntracked(t.v) || containsUntracked(f.v))
        return LV();
      Value sel = arith::SelectOp::create(b, loc, cond, t.v, f.v);
      return LV::val(sel);
    }
    if (t.kind == LV::Mem && f.kind == LV::Mem) {
      if (t.mem->token != f.mem->token ||
          t.mem->unknownStore != f.mem->unknownStore ||
          t.mem->externalCall != f.mem->externalCall ||
          t.mem->stackEscaped != f.mem->stackEscaped ||
          t.mem->escapedFloor != f.mem->escapedFloor ||
          t.mem->globals != f.mem->globals ||
          !equalPendingStores(t.mem->pendingStores, f.mem->pendingStores))
        return std::nullopt;
      auto merged = std::make_shared<Memory>();
      merged->token = t.mem->token;
      merged->globals = t.mem->globals;
      merged->pendingStores = t.mem->pendingStores;
      merged->unknownStore = t.mem->unknownStore;
      merged->externalCall = t.mem->externalCall;
      merged->stackEscaped = t.mem->stackEscaped;
      merged->escapedFloor = t.mem->escapedFloor;
      // Merge stack bytes present in either arm.
      auto itT = t.mem->bytes.begin(), endT = t.mem->bytes.end();
      auto itF = f.mem->bytes.begin(), endF = f.mem->bytes.end();
      while (itT != endT && itF != endF) {
        if (itT->first < itF->first) {
          // Written only on true arm -> untracked if later read.
          ++itT;
        } else if (itF->first < itT->first) {
          // Written only on false arm -> untracked if later read.
          ++itF;
        } else {
          int64_t off = itT->first;
          if (equalByte(itT->second, itF->second)) {
            merged->bytes[off] = itT->second;
          } else if (cond && itT->second.v && itF->second.v &&
                     !containsUntracked(itT->second.v) &&
                     !containsUntracked(itF->second.v)) {
            Value bt = extractByteVal(itT->second, loc);
            Value bf = extractByteVal(itF->second, loc);
            Value sel = arith::SelectOp::create(b, loc, cond, bt, bf);
            merged->bytes[off] = Byte{sel, std::nullopt, 0, 0, 0, false};
          } else if (cond && itT->second.stackOff && itF->second.stackOff &&
                     itT->second.stackScale == 1 &&
                     itF->second.stackScale == 1 &&
                     itT->second.idx == itF->second.idx) {
            merged->bytes[off] =
                Byte{cond, *itT->second.stackOff, *itF->second.stackOff, 2,
                     itT->second.idx, false};
          } else {
            // Written on both arms with unmergeable/untracked values: mark as
            // written-but-untracked rather than dropping the slot.
            merged->bytes[off] = Byte{};
          }
          ++itT;
          ++itF;
        }
      }
      return LV::memory(merged);
    }
    return std::nullopt;
  }

  /// Bounded speculative evaluation of a diamond `cf.cond_br` whose condition
  /// is symbolic: if both arms reconverge to the same block (or to the same
  /// `return` / `mach.jump_indirect` target) without side effects, merges
  /// their states with `arith.select` and continues evaluation.
  std::optional<DiamondMerge>
  evalDiamond(cf::CondBranchOp cbr, Value cond, const DenseMap<Value, LV> &env,
              const Frame &frame, unsigned depth) {
    if (diamondDepth >= 4)
      return std::nullopt;

    Block *outBlk = b.getInsertionBlock();
    Operation *mark = outBlk->empty() ? nullptr : &outBlk->back();
    unsigned savedEval = stats.evaluated;
    auto savedFetch = lastFetch;
    std::string savedFailure = failure;
    auto savedAssumptions = stats.assumptions;
    unsigned savedDepth = diamondDepth;

    auto rollback = [&]() -> std::nullopt_t {
      while (!outBlk->empty() && &outBlk->back() != mark) {
        Operation *tail = &outBlk->back();
        for (Value r : tail->getResults())
          untrackedUndefs.erase(r);
        tail->dropAllUses();
        tail->erase();
      }
      b.setInsertionPointToEnd(outBlk);
      stats.evaluated = savedEval;
      lastFetch = savedFetch;
      failure = savedFailure;
      stats.assumptions = savedAssumptions;
      diamondDepth = savedDepth;
      return std::nullopt;
    };

    struct SideState {
      enum Kind { Running, Stopped, Return, IndirectJump } status = Running;
      Block *cur = nullptr;
      SmallVector<LV> vals;
      DenseMap<Value, LV> senv;
      Frame sframe;
      Location termLoc;
      bool isRet = false;
      LV target;
      std::map<Block *, SmallVector<LV>> visited;
      std::optional<std::pair<uint64_t, uint64_t>> fetch;
      SideState(Location l, const Frame &f) : sframe(f), termLoc(l) {}
    };

    auto stepOneBlock = [&](SideState &st) {
      if (st.status != SideState::Running)
        return;
      lastFetch = st.fetch;
      st.visited.try_emplace(st.cur, st.vals);
      for (auto [arg, lv] : llvm::zip(st.cur->getArguments(), st.vals))
        st.senv[arg] = lv;
      for (Operation &op : st.cur->without_terminator()) {
        if (!evalOp(op, st.senv, st.sframe, depth)) {
          st.status = SideState::Stopped;
          return;
        }
      }
      st.fetch = lastFetch;
      Operation *term = st.cur->getTerminator();
      if (auto ret = dyn_cast<func::ReturnOp>(term)) {
        st.status = SideState::Return;
        st.termLoc = ret.getLoc();
        st.vals.clear();
        for (Value v : ret.getOperands())
          st.vals.push_back(st.senv.lookup(v));
        return;
      }
      if (auto jmp = dyn_cast<mach::JumpIndirectOp>(term)) {
        st.status = SideState::IndirectJump;
        st.termLoc = jmp.getLoc();
        st.isRet = jmp->hasAttr("kraftwerk.ret");
        st.target = st.senv.lookup(jmp.getTarget());
        st.vals.clear();
        for (Value v : jmp.getState())
          st.vals.push_back(st.senv.lookup(v));
        return;
      }
      if (auto br = dyn_cast<cf::BranchOp>(term)) {
        st.vals.clear();
        for (Value v : br.getDestOperands())
          st.vals.push_back(st.senv.lookup(v));
        st.cur = br.getDest();
        return;
      }
      if (auto icbr = dyn_cast<cf::CondBranchOp>(term)) {
        LV clv = st.senv.lookup(icbr.getCondition());
        auto c = constOf(clv);
        if (!c && clv.kind == LV::Val && !containsUntracked(clv.v) &&
            opts.resolve.proveCondition) {
          if (auto proven = opts.resolve.proveCondition(clv.v))
            c = APInt(1, *proven ? 1 : 0);
        }
        if (c) {
          bool taken = !c->isZero();
          st.vals.clear();
          auto ops = taken ? icbr.getTrueDestOperands()
                           : icbr.getFalseDestOperands();
          for (Value v : ops)
            st.vals.push_back(st.senv.lookup(v));
          st.cur = taken ? icbr.getTrueDest() : icbr.getFalseDest();
          return;
        }
        Value nestedCond =
            (clv.kind == LV::Val && !containsUntracked(clv.v)) ? clv.v : Value();
        if (auto nested =
                evalDiamond(icbr, nestedCond, st.senv, st.sframe, depth)) {
            st.fetch = lastFetch;
            if (nested->kind == DiamondMerge::Block) {
              st.cur = nested->blk;
              st.vals = std::move(nested->vals);
              return;
            }
            if (nested->kind == DiamondMerge::Return) {
              st.status = SideState::Return;
              st.termLoc = nested->loc;
              st.vals = std::move(nested->vals);
              return;
            }
            st.status = SideState::IndirectJump;
            st.termLoc = nested->loc;
            st.isRet = nested->isRet;
            st.target = nested->target;
            st.vals = std::move(nested->vals);
            return;
          }
        st.status = SideState::Stopped;
        return;
      }
      st.status = SideState::Stopped;
    };

    SideState sideT(cbr.getLoc(), frame);
    sideT.cur = cbr.getTrueDest();
    sideT.senv = env;
    sideT.fetch = savedFetch;
    for (Value v : cbr.getTrueDestOperands())
      sideT.vals.push_back(env.lookup(v));

    SideState sideF(cbr.getLoc(), frame);
    sideF.cur = cbr.getFalseDest();
    sideF.senv = env;
    sideF.fetch = savedFetch;
    for (Value v : cbr.getFalseDestOperands())
      sideF.vals.push_back(env.lookup(v));

    ++diamondDepth;
    Block *mergeBlk = nullptr;
    SmallVector<LV> trueMergeVals, falseMergeVals;
    constexpr unsigned kMaxSteps = 128;
    for (unsigned step = 0; step < kMaxSteps; ++step) {
      if (sideT.status == SideState::Running &&
          sideF.status == SideState::Running && sideT.cur == sideF.cur) {
        mergeBlk = sideT.cur;
        trueMergeVals = sideT.vals;
        falseMergeVals = sideF.vals;
        break;
      }
      if (sideT.status == SideState::Running) {
        if (auto it = sideF.visited.find(sideT.cur); it != sideF.visited.end()) {
          mergeBlk = sideT.cur;
          trueMergeVals = sideT.vals;
          falseMergeVals = it->second;
          break;
        }
        stepOneBlock(sideT);
      }
      if (sideF.status == SideState::Running) {
        if (auto it = sideT.visited.find(sideF.cur); it != sideT.visited.end()) {
          mergeBlk = sideF.cur;
          trueMergeVals = it->second;
          falseMergeVals = sideF.vals;
          break;
        }
        stepOneBlock(sideF);
      }
      if (sideT.status != SideState::Running &&
          sideF.status != SideState::Running)
        break;
    }
    diamondDepth = savedDepth;

    // Preserve lastFetch if both arms agreed on it.
    lastFetch = (sideT.fetch == sideF.fetch) ? sideT.fetch : savedFetch;

    auto mergeList = [&](ArrayRef<LV> ts, ArrayRef<LV> fs,
                         Location loc) -> std::optional<SmallVector<LV>> {
      if (ts.size() != fs.size())
        return std::nullopt;
      SmallVector<LV> out;
      out.reserve(ts.size());
      for (auto [tv, fv] : llvm::zip(ts, fs)) {
        auto m = mergeLV(cond, tv, fv, loc);
        if (!m)
          return std::nullopt;
        if (diamondDepth == 0 && m->kind == LV::Mem &&
            !m->mem->pendingStores.empty()) {
          auto flushed = std::make_shared<Memory>(*m->mem);
          for (const PendingStore &ps : flushed->pendingStores)
            flushed->token = mach::StoreOp::create(
                b, ps.loc, flushed->token.getType(), ps.val, flushed->token,
                ps.addr);
          flushed->pendingStores.clear();
          m = LV::memory(flushed);
        }
        out.push_back(std::move(*m));
      }
      return out;
    };

    // Case 1: Both arms reconverged at a common block.
    if (mergeBlk) {
      auto merged = mergeList(trueMergeVals, falseMergeVals, cbr.getLoc());
      if (!merged)
        return rollback();
      DiamondMerge dm(cbr.getLoc());
      dm.kind = DiamondMerge::Block;
      dm.blk = mergeBlk;
      dm.vals = std::move(*merged);
      return dm;
    }

    // Case 2: Both arms reached `func.return`.
    if (sideT.status == SideState::Return &&
        sideF.status == SideState::Return) {
      auto merged = mergeList(sideT.vals, sideF.vals, sideT.termLoc);
      if (!merged)
        return rollback();
      DiamondMerge dm(sideT.termLoc);
      dm.kind = DiamondMerge::Return;
      dm.vals = std::move(*merged);
      return dm;
    }

    // Case 3: Both arms reached `mach.jump_indirect` with the same target.
    if (sideT.status == SideState::IndirectJump &&
        sideF.status == SideState::IndirectJump &&
        sideT.isRet == sideF.isRet) {
      bool sameTarget = false;
      LV mergedTarget = sideT.target;
      if (sideT.target.kind == LV::RetAddr &&
          sideF.target.kind == LV::RetAddr) {
        sameTarget = true;
      } else if (auto ct = constOf(sideT.target),
                 cf = constOf(sideF.target);
                 ct && cf && *ct == *cf) {
        sameTarget = true;
      } else if (auto it = matchImportTarget(sideT.target),
                 if_ = matchImportTarget(sideF.target);
                 it && if_ && it->key == if_->key) {
        sameTarget = true;
      } else if (sideT.target.kind == LV::Val && sideF.target.kind == LV::Val &&
                 equalLV(sideT.target, sideF.target)) {
        sameTarget = true;
      }
      if (sameTarget) {
        auto merged = mergeList(sideT.vals, sideF.vals, sideT.termLoc);
        if (!merged)
          return rollback();
        DiamondMerge dm(sideT.termLoc);
        dm.kind = DiamondMerge::IndirectJump;
        dm.isRet = sideT.isRet;
        dm.target = mergedTarget;
        dm.vals = std::move(*merged);
        return dm;
      }
    }

    return rollback();
  }

  /// Extracts bit `bit` of integer SSA value `v`, returning either a known
  /// constant bit (`known`), a symbolic i1 `sym`, or neither if unknown.
  struct BitInfo {
    std::optional<bool> known;
    Value sym;
    bool inverted = false; // if sym is set: value is (inverted ? !sym : sym)
  };

  /// Conservative upper bound on bits of `v` that may be 1 (any 0 bit is
  /// provably always 0).
  APInt possibleOnes(Value v, unsigned depth = 0) const {
    auto it = dyn_cast<IntegerType>(v.getType());
    if (!it)
      return APInt(1, 1);
    unsigned w = it.getWidth();
    if (!v || depth > 16)
      return APInt::getAllOnes(w);
    APInt k;
    if (matchPattern(v, m_ConstantInt(&k)))
      return k;
    Operation *def = v.getDefiningOp();
    if (!def)
      return APInt::getAllOnes(w);
    if (auto andOp = dyn_cast<arith::AndIOp>(def))
      return possibleOnes(andOp.getLhs(), depth + 1) &
             possibleOnes(andOp.getRhs(), depth + 1);
    if (auto orOp = dyn_cast<arith::OrIOp>(def))
      return possibleOnes(orOp.getLhs(), depth + 1) |
             possibleOnes(orOp.getRhs(), depth + 1);
    if (auto xorOp = dyn_cast<arith::XOrIOp>(def))
      return possibleOnes(xorOp.getLhs(), depth + 1) |
             possibleOnes(xorOp.getRhs(), depth + 1);
    if (auto ext = dyn_cast<arith::ExtUIOp>(def))
      return possibleOnes(ext.getIn(), depth + 1).zext(w);
    if (auto tr = dyn_cast<arith::TruncIOp>(def))
      return possibleOnes(tr.getIn(), depth + 1).trunc(w);
    if (auto shl = dyn_cast<arith::ShLIOp>(def))
      if (matchPattern(shl.getRhs(), m_ConstantInt(&k))) {
        uint64_t sh = k.getZExtValue();
        return sh >= w ? APInt(w, 0)
                       : possibleOnes(shl.getLhs(), depth + 1).shl(sh);
      }
    if (auto shr = dyn_cast<arith::ShRUIOp>(def))
      if (matchPattern(shr.getRhs(), m_ConstantInt(&k))) {
        uint64_t sh = k.getZExtValue();
        return sh >= w ? APInt(w, 0)
                       : possibleOnes(shr.getLhs(), depth + 1).lshr(sh);
      }
    if (auto sl = dyn_cast<mach::SliceOp>(def))
      return possibleOnes(sl.getInput(), depth + 1)
          .extractBits(w, sl.getOffset());
    if (auto ins = dyn_cast<mach::InsertOp>(def)) {
      APInt d = possibleOnes(ins.getDest(), depth + 1);
      APInt s = possibleOnes(ins.getValue(), depth + 1);
      unsigned iw = s.getBitWidth();
      unsigned io = ins.getOffset();
      d.clearBits(io, io + iw);
      d.insertBits(s, io);
      return d;
    }
    if (auto cat = dyn_cast<mach::ConcatOp>(def)) {
      APInt res(w, 0);
      unsigned pos = 0;
      for (Value part : cat.getParts()) {
        APInt p = possibleOnes(part, depth + 1);
        res.insertBits(p, pos);
        pos += p.getBitWidth();
      }
      return res;
    }
    return APInt::getAllOnes(w);
  }

  Value materializeBit(const BitInfo &bi, Location loc) {
    if (bi.known)
      return constant(APInt(1, *bi.known ? 1 : 0), loc);
    if (!bi.inverted)
      return bi.sym;
    return arith::XOrIOp::create(b, loc, bi.sym, constant(APInt(1, 1), loc));
  }

  BitInfo extractBit(Value v, unsigned bit, unsigned depth = 0) {
    if (!v || depth > 24)
      return {};
    auto it = dyn_cast<IntegerType>(v.getType());
    if (!it)
      return {};
    unsigned w = it.getWidth();
    if (bit >= w)
      return {false, Value(), false};
    APInt k;
    if (matchPattern(v, m_ConstantInt(&k)))
      return {k[bit], Value(), false};
    if (w == 1 && bit == 0)
      return containsUntracked(v) ? BitInfo{} : BitInfo{std::nullopt, v, false};
    Operation *def = v.getDefiningOp();
    if (!def)
      return {};
    Location loc = def->getLoc();
    if (auto ext = dyn_cast<arith::ExtUIOp>(def)) {
      unsigned sw = ext.getIn().getType().getIntOrFloatBitWidth();
      if (bit >= sw)
        return {false, Value(), false};
      return extractBit(ext.getIn(), bit, depth + 1);
    }
    if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
      unsigned sw = ext.getIn().getType().getIntOrFloatBitWidth();
      return extractBit(ext.getIn(), bit >= sw ? sw - 1 : bit, depth + 1);
    }
    if (auto tr = dyn_cast<arith::TruncIOp>(def))
      return extractBit(tr.getIn(), bit, depth + 1);
    if (auto sl = dyn_cast<mach::SliceOp>(def))
      return extractBit(sl.getInput(), bit + sl.getOffset(), depth + 1);
    if (auto ins = dyn_cast<mach::InsertOp>(def)) {
      unsigned io = ins.getOffset();
      unsigned iw = ins.getValue().getType().getIntOrFloatBitWidth();
      if (bit >= io && bit < io + iw)
        return extractBit(ins.getValue(), bit - io, depth + 1);
      return extractBit(ins.getDest(), bit, depth + 1);
    }
    if (auto shl = dyn_cast<arith::ShLIOp>(def)) {
      if (matchPattern(shl.getRhs(), m_ConstantInt(&k))) {
        uint64_t sh = k.getZExtValue();
        if (sh >= w || bit < sh)
          return {false, Value(), false};
        return extractBit(shl.getLhs(), bit - unsigned(sh), depth + 1);
      }
      return {};
    }
    if (auto shr = dyn_cast<arith::ShRUIOp>(def)) {
      if (matchPattern(shr.getRhs(), m_ConstantInt(&k))) {
        uint64_t sh = k.getZExtValue();
        if (sh >= w || bit + sh >= w)
          return {false, Value(), false};
        return extractBit(shr.getLhs(), bit + unsigned(sh), depth + 1);
      }
      return {};
    }
    if (auto cat = dyn_cast<mach::ConcatOp>(def)) {
      unsigned pos = 0;
      for (Value part : cat.getParts()) {
        unsigned pw = part.getType().getIntOrFloatBitWidth();
        if (bit >= pos && bit < pos + pw)
          return extractBit(part, bit - pos, depth + 1);
        pos += pw;
      }
      return {};
    }
    if (auto addOp = dyn_cast<arith::AddIOp>(def)) {
      // Disjoint bits up through `bit` => zero carry into `bit`, so
      // `(a + b)[bit] == (a | b)[bit]`.
      APInt overlap = possibleOnes(addOp.getLhs()) & possibleOnes(addOp.getRhs());
      APInt lowMask = APInt::getLowBitsSet(w, bit + 1);
      if ((overlap & lowMask).isZero()) {
        BitInfo a = extractBit(addOp.getLhs(), bit, depth + 1);
        if (a.known && *a.known)
          return {true, Value(), false};
        BitInfo b2 = extractBit(addOp.getRhs(), bit, depth + 1);
        if (b2.known && *b2.known)
          return {true, Value(), false};
        if (a.known && !*a.known)
          return b2;
        if (b2.known && !*b2.known)
          return a;
      }
      return {};
    }
    if (auto orOp = dyn_cast<arith::OrIOp>(def)) {
      BitInfo a = extractBit(orOp.getLhs(), bit, depth + 1);
      if (a.known && *a.known)
        return {true, Value(), false};
      BitInfo b2 = extractBit(orOp.getRhs(), bit, depth + 1);
      if (b2.known && *b2.known)
        return {true, Value(), false};
      if (a.known && !*a.known)
        return b2;
      if (b2.known && !*b2.known)
        return a;
      if (a.sym && b2.sym) {
        if (sameValue(a.sym, b2.sym))
          return a.inverted == b2.inverted ? a : BitInfo{true, Value(), false};
        Value va = materializeBit(a, loc), vb = materializeBit(b2, loc);
        return {std::nullopt, arith::OrIOp::create(b, loc, va, vb), false};
      }
      return {};
    }
    if (auto andOp = dyn_cast<arith::AndIOp>(def)) {
      BitInfo a = extractBit(andOp.getLhs(), bit, depth + 1);
      if (a.known && !*a.known)
        return {false, Value(), false};
      BitInfo b2 = extractBit(andOp.getRhs(), bit, depth + 1);
      if (b2.known && !*b2.known)
        return {false, Value(), false};
      if (a.known && *a.known)
        return b2;
      if (b2.known && *b2.known)
        return a;
      if (a.sym && b2.sym) {
        if (sameValue(a.sym, b2.sym))
          return a.inverted == b2.inverted ? a : BitInfo{false, Value(), false};
        Value va = materializeBit(a, loc), vb = materializeBit(b2, loc);
        return {std::nullopt, arith::AndIOp::create(b, loc, va, vb), false};
      }
      return {};
    }
    if (auto xorOp = dyn_cast<arith::XOrIOp>(def)) {
      BitInfo a = extractBit(xorOp.getLhs(), bit, depth + 1);
      BitInfo b2 = extractBit(xorOp.getRhs(), bit, depth + 1);
      if (a.known && b2.known)
        return {*a.known ^ *b2.known, Value(), false};
      if (a.known) {
        if (*a.known && b2.sym)
          b2.inverted = !b2.inverted;
        return b2;
      }
      if (b2.known) {
        if (*b2.known && a.sym)
          a.inverted = !a.inverted;
        return a;
      }
      if (a.sym && b2.sym) {
        if (sameValue(a.sym, b2.sym))
          return {a.inverted != b2.inverted, Value(), false};
        return {std::nullopt, arith::XOrIOp::create(b, loc, a.sym, b2.sym),
                a.inverted != b2.inverted};
      }
      return {};
    }
    return {};
  }

  /// Matches an integer SSA value that can take at most two constant values:
  /// either a single constant (`!cond`), or `cond ? cTrue : cFalse`.
  struct TwoValued {
    Value cond; // null => single constant cFalse
    APInt cTrue;
    APInt cFalse;
  };

  std::optional<TwoValued> matchTwoValued(Value v, Location loc,
                                          unsigned depth = 0) {
    if (!v || depth > 16)
      return std::nullopt;
    auto it = dyn_cast<IntegerType>(v.getType());
    if (!it)
      return std::nullopt;
    unsigned w = it.getWidth();
    APInt k;
    if (matchPattern(v, m_ConstantInt(&k)))
      return TwoValued{Value(), k, k};
    if (w == 1)
      return TwoValued{v, APInt(1, 1), APInt(1, 0)};
    Operation *def = v.getDefiningOp();
    if (!def)
      return std::nullopt;

    auto collapse = [](TwoValued tv) -> TwoValued {
      if (tv.cond && tv.cTrue == tv.cFalse)
        tv.cond = Value();
      return tv;
    };

    auto combine = [&](Value x, Value y, auto fn) -> std::optional<TwoValued> {
      auto a = matchTwoValued(x, loc, depth + 1);
      if (!a)
        return std::nullopt;
      auto b2 = matchTwoValued(y, loc, depth + 1);
      if (!b2)
        return std::nullopt;
      if (!a->cond)
        return collapse(
            TwoValued{b2->cond, fn(a->cTrue, b2->cTrue), fn(a->cFalse, b2->cFalse)});
      if (!b2->cond)
        return collapse(
            TwoValued{a->cond, fn(a->cTrue, b2->cTrue), fn(a->cFalse, b2->cFalse)});
      if (sameValue(a->cond, b2->cond))
        return collapse(
            TwoValued{a->cond, fn(a->cTrue, b2->cTrue), fn(a->cFalse, b2->cFalse)});
      // Check if one condition is `!other`.
      auto isNot = [&](Value c1, Value c2) -> bool {
        if (auto xo = c1.getDefiningOp<arith::XOrIOp>()) {
          APInt ck;
          if (matchPattern(xo.getRhs(), m_ConstantInt(&ck)) && ck.isAllOnes() &&
              sameValue(xo.getLhs(), c2))
            return true;
          if (matchPattern(xo.getLhs(), m_ConstantInt(&ck)) && ck.isAllOnes() &&
              sameValue(xo.getRhs(), c2))
            return true;
        }
        return false;
      };
      if (isNot(a->cond, b2->cond) || isNot(b2->cond, a->cond))
        return collapse(
            TwoValued{a->cond, fn(a->cTrue, b2->cFalse), fn(a->cFalse, b2->cTrue)});
      return std::nullopt;
    };

    if (auto sel = dyn_cast<arith::SelectOp>(def)) {
      APInt kt, kf;
      if (matchPattern(sel.getTrueValue(), m_ConstantInt(&kt)) &&
          matchPattern(sel.getFalseValue(), m_ConstantInt(&kf)))
        return collapse(TwoValued{sel.getCondition(), kt, kf});
      return std::nullopt;
    }
    if (auto ext = dyn_cast<arith::ExtUIOp>(def)) {
      if (auto sub = matchTwoValued(ext.getIn(), loc, depth + 1))
        return collapse(TwoValued{sub->cond, sub->cTrue.zext(w),
                                  sub->cFalse.zext(w)});
      return std::nullopt;
    }
    if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
      if (auto sub = matchTwoValued(ext.getIn(), loc, depth + 1))
        return collapse(TwoValued{sub->cond, sub->cTrue.sext(w),
                                  sub->cFalse.sext(w)});
      return std::nullopt;
    }
    if (auto tr = dyn_cast<arith::TruncIOp>(def)) {
      if (auto sub = matchTwoValued(tr.getIn(), loc, depth + 1))
        return collapse(TwoValued{sub->cond, sub->cTrue.trunc(w),
                                  sub->cFalse.trunc(w)});
      return std::nullopt;
    }
    if (auto sl = dyn_cast<mach::SliceOp>(def)) {
      unsigned off = sl.getOffset();
      if (auto cat = sl.getInput().getDefiningOp<mach::ConcatOp>()) {
        unsigned pos = 0;
        for (Value part : cat.getParts()) {
          unsigned pw = part.getType().getIntOrFloatBitWidth();
          if (off >= pos && off + w <= pos + pw) {
            if (auto sub = matchTwoValued(part, loc, depth + 1))
              return collapse(TwoValued{
                  sub->cond, sub->cTrue.extractBits(w, off - pos),
                  sub->cFalse.extractBits(w, off - pos)});
            return std::nullopt;
          }
          pos += pw;
        }
      }
      if (auto sub = matchTwoValued(sl.getInput(), loc, depth + 1)) {
        return collapse(TwoValued{sub->cond, sub->cTrue.extractBits(w, off),
                                  sub->cFalse.extractBits(w, off)});
      }
      return std::nullopt;
    }
    if (auto ins = dyn_cast<mach::InsertOp>(def)) {
      unsigned off = ins.getOffset();
      return combine(ins.getDest(), ins.getValue(),
                     [off](const APInt &d, const APInt &s) {
                       APInt r = d;
                       r.insertBits(s, off);
                       return r;
                     });
    }
    if (auto cat = dyn_cast<mach::ConcatOp>(def)) {
      APInt tAll(w, 0), fAll(w, 0);
      Value commonCond;
      unsigned pos = 0;
      for (Value part : cat.getParts()) {
        auto sub = matchTwoValued(part, loc, depth + 1);
        if (!sub)
          return std::nullopt;
        unsigned pw = part.getType().getIntOrFloatBitWidth();
        APInt pt = sub->cTrue, pf = sub->cFalse;
        if (sub->cond) {
          if (!commonCond) {
            commonCond = sub->cond;
          } else if (!sameValue(commonCond, sub->cond)) {
            // Check inverted condition.
            auto xo = sub->cond.getDefiningOp<arith::XOrIOp>();
            APInt ck;
            bool inv = false;
            if (xo && ((matchPattern(xo.getRhs(), m_ConstantInt(&ck)) &&
                        ck.isAllOnes() && sameValue(xo.getLhs(), commonCond)) ||
                       (matchPattern(xo.getLhs(), m_ConstantInt(&ck)) &&
                        ck.isAllOnes() && sameValue(xo.getRhs(), commonCond))))
              inv = true;
            if (!inv)
              return std::nullopt;
            std::swap(pt, pf);
          }
        }
        tAll.insertBits(pt, pos);
        fAll.insertBits(pf, pos);
        pos += pw;
      }
      return collapse(TwoValued{commonCond, tAll, fAll});
    }
    if (auto andOp = dyn_cast<arith::AndIOp>(def)) {
      Value x = andOp.getLhs(), y = andOp.getRhs();
      APInt mask;
      bool hasConst = matchPattern(y, m_ConstantInt(&mask));
      if (!hasConst && matchPattern(x, m_ConstantInt(&mask))) {
        std::swap(x, y);
        hasConst = true;
      }
      if (hasConst && mask.isPowerOf2()) {
        unsigned bit = mask.logBase2();
        BitInfo bi = extractBit(x, bit);
        if (bi.known) {
          APInt val = *bi.known ? mask : APInt(w, 0);
          return TwoValued{Value(), val, val};
        }
        if (bi.sym) {
          Value cond = bi.sym;
          if (bi.inverted)
            return TwoValued{cond, APInt(w, 0), mask};
          return TwoValued{cond, mask, APInt(w, 0)};
        }
      }
      return combine(andOp.getLhs(), andOp.getRhs(),
                     [](const APInt &a, const APInt &b2) { return a & b2; });
    }
    if (auto sh = dyn_cast<arith::ShRUIOp>(def)) {
      return combine(sh.getLhs(), sh.getRhs(), [w](const APInt &a, const APInt &b2) {
        uint64_t n = b2.getZExtValue();
        return n >= w ? APInt(w, 0) : a.lshr(n);
      });
    }
    if (auto sh = dyn_cast<arith::ShLIOp>(def)) {
      return combine(sh.getLhs(), sh.getRhs(), [w](const APInt &a, const APInt &b2) {
        uint64_t n = b2.getZExtValue();
        return n >= w ? APInt(w, 0) : a.shl(n);
      });
    }
    if (auto addOp = dyn_cast<arith::AddIOp>(def))
      return combine(addOp.getLhs(), addOp.getRhs(),
                     [](const APInt &a, const APInt &b2) { return a + b2; });
    if (auto subOp = dyn_cast<arith::SubIOp>(def))
      return combine(subOp.getLhs(), subOp.getRhs(),
                     [](const APInt &a, const APInt &b2) { return a - b2; });
    if (auto mulOp = dyn_cast<arith::MulIOp>(def))
      return combine(mulOp.getLhs(), mulOp.getRhs(),
                     [](const APInt &a, const APInt &b2) { return a * b2; });
    if (auto xorOp = dyn_cast<arith::XOrIOp>(def))
      return combine(xorOp.getLhs(), xorOp.getRhs(),
                     [](const APInt &a, const APInt &b2) { return a ^ b2; });
    if (auto orOp = dyn_cast<arith::OrIOp>(def)) {
      Value x = orOp.getLhs(), y = orOp.getRhs();
      if (matchPattern(x, m_ConstantInt(&k)))
        std::swap(x, y);
      if (matchPattern(y, m_ConstantInt(&k))) {
        APInt neg = ~k;
        if (neg.isPowerOf2()) {
          BitInfo bi = extractBit(x, neg.logBase2());
          APInt all1 = APInt::getAllOnes(w);
          if (bi.known) {
            APInt val = *bi.known ? all1 : k;
            return TwoValued{Value(), val, val};
          }
          if (bi.sym)
            return bi.inverted ? TwoValued{bi.sym, k, all1}
                               : TwoValued{bi.sym, all1, k};
        }
      }
      return combine(orOp.getLhs(), orOp.getRhs(),
                     [](const APInt &a, const APInt &b2) { return a | b2; });
    }
    return std::nullopt;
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
      if (addr.kind == LV::Stack && addr.scale == 1) {
        auto v = readStack(*mem.mem, addr.off, w / 8, ld.getType(), loc, &op);
        if (!v)
          return false;
        env[ld.getResult()] = *v;
        return true;
      }
      if (addr.kind == LV::StackSelect) {
        auto vt = readStack(*mem.mem, addr.off, w / 8, ld.getType(), loc, &op);
        if (!vt)
          return false;
        auto vf = readStack(*mem.mem, addr.off2, w / 8, ld.getType(), loc, &op);
        if (!vf)
          return false;
        auto merged = mergeLV(addr.v, *vt, *vf, loc);
        if (!merged)
          return fail("a conditional stack load with unmergeable values", &op),
                 false;
        env[ld.getResult()] = *merged;
        return true;
      }
      if (addr.kind == LV::RetAddr && assume) {
        // VMProtect inspects *(uint8_t*)ret_addr for software breakpoints
        // (0xCC). Represent [entry_sp] lazily so the anti-breakpoint check
        // on ret_addr + offset can recognize it.
        Value ra = getRetAddrSym(loc);
        env[ld.getResult()] = LV::val(
            mach::LoadOp::create(b, loc, ld.getType(), mem.mem->token, ra));
        return true;
      }
      if (addr.kind != LV::Val || containsUntracked(addr.v))
        return fail("a load through an untracked address", &op), false;
      if (auto a = constOf(addr)) {
        uint64_t at = a->getZExtValue();
        if (auto v = readGlobal(*mem.mem, at, w / 8, ld.getType(), loc)) {
          APInt k;
          if (w == 8 && v->kind == LV::Val &&
              matchPattern(v->v, m_ConstantInt(&k)))
            lastFetch = {at, k.getZExtValue()};
          env[ld.getResult()] = *v;
          return true;
        }
      } else if (auto tv = matchTwoValued(addr.v, loc);
                 tv && tv->cond && !containsUntracked(tv->cond) &&
                 tv->cTrue != tv->cFalse) {
        uint64_t atT = tv->cTrue.getZExtValue();
        uint64_t atF = tv->cFalse.getZExtValue();
        if (!image.mappedBytes(atT, w / 8).empty() &&
            !image.mappedBytes(atF, w / 8).empty()) {
          if (allowSplit && diamondDepth == 0 && depth == 0 && frame.entered) {
            pendingSplit = tv->cond;
            return false;
          }
          auto vt = readGlobal(*mem.mem, atT, w / 8, ld.getType(), loc);
          auto vf = readGlobal(*mem.mem, atF, w / 8, ld.getType(), loc);
          if (vt && vf) {
            if (auto merged = mergeLV(tv->cond, *vt, *vf, loc)) {
              env[ld.getResult()] = *merged;
              return true;
            }
          }
        }
      }
      if (diamondDepth > 0 && !mem.mem->pendingStores.empty())
        return false;
      Value loadTok = mem.mem->token;
      if (minMaterializedStackOff != INT64_MAX &&
          exprUsesValue(addr.v, entrySp)) {
        bool dummy = false;
        loadTok = flushStackToMem(*mem.mem, minMaterializedStackOff, loadTok,
                                  loc, dummy);
      }
      env[ld.getResult()] =
          LV::val(mach::LoadOp::create(b, loc, ld.getType(), loadTok, addr.v));
      return true;
    }
    if (auto st = dyn_cast<mach::StoreOp>(op)) {
      LV mem = get(st.getMem()), addr = get(st.getAddr()),
         val = get(st.getValue());
      if (mem.kind != LV::Mem)
        return fail("a store to an untracked memory state", &op), false;
      if (addr.kind != LV::Stack && val.kind == LV::Stack)
        return fail("a stack address escapes into memory", &op), false;
      if (addr.kind != LV::Stack &&
          (val.kind != LV::Val || containsUntracked(val.v)))
        return fail("a store of an untracked value", &op), false;
      if (val.kind == LV::Mem)
        return fail("a store of a memory state", &op), false;
      unsigned w = st.getValue().getType().getIntOrFloatBitWidth();
      if (w % 8)
        return fail("a store that is not whole bytes", &op), false;
      auto next = std::make_shared<Memory>(*mem.mem);
      if (addr.kind == LV::Stack && addr.scale == 1) {
        for (unsigned i = 0; i < w / 8; ++i)
          next->bytes[addr.off + i] =
              val.kind == LV::Val       ? stackByteOf(val.v, i)
              : val.kind == LV::Stack   ? Byte{Value(), val.off, 0, val.scale, i, false}
              : val.kind == LV::StackSelect
                  ? Byte{val.v, val.off, val.off2, 2, i, false}
              : val.kind == LV::RetAddr ? Byte{Value(), std::nullopt, 0, 0, i, true}
                                        : Byte{};
      } else if (addr.kind == LV::Val && !containsUntracked(addr.v)) {
        bool writesStack = (minMaterializedStackOff != INT64_MAX &&
                            exprUsesValue(addr.v, entrySp));
        if (diamondDepth > 0) {
          if (writesStack)
            return false;
          next->pendingStores.push_back(PendingStore{addr.v, val.v, loc});
        } else {
          if (writesStack) {
            bool dummy = false;
            next->token = flushStackToMem(*next, minMaterializedStackOff,
                                          next->token, loc, dummy);
            next->stackEscaped = true;
            next->escapedFloor =
                std::min(next->escapedFloor, minMaterializedStackOff);
            for (auto it = next->bytes.lower_bound(minMaterializedStackOff);
                 it != next->bytes.end();) {
              if (!it->second.retAddr)
                it = next->bytes.erase(it);
              else
                ++it;
            }
          }
          next->token = mach::StoreOp::create(b, loc, next->token.getType(),
                                              val.v, next->token, addr.v);
        }
        if (auto a = constOf(addr)) {
          for (unsigned i = 0; i < w / 8; ++i)
            next->globals[a->getZExtValue() + i] =
                Byte{val.v, std::nullopt, 0, 0, i, false};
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
      if (diamondDepth > 0)
        return false;
      LV tgtLV = get(call.getTarget());
      // External import call (IAT load or import thunk).
      if (auto imp = matchImportTarget(tgtLV)) {
        SmallVector<LV> args;
        for (Value a : call.getArgs())
          args.push_back(get(a));
        auto res = emitExternalCall(loc, *imp, args, call.getResultTypes());
        if (!res)
          return false;
        for (auto [r, lv] : llvm::zip(call.getResults(), *res))
          env[r] = lv;
        return true;
      }
      auto t = constOf(tgtLV);
      if (!t)
        return fail("an indirect call", &op), false;
      uint64_t calleeAddr = t->getZExtValue();
      // A direct call outside the VM to another known function in the binary
      // (after we already devirtualized a VM run, and not a previously-seen
      // interpreter callee) is a real function call — emit `mach.call` rather
      // than trying to symbolically inline the callee's entire body.
      if (!frame.entered && calleeAddr != rootEntry && stats.interpreters > 0 &&
          !interpreterCallees.count(calleeAddr)) {
        const auto &funcs = image.functions();
        if (std::binary_search(funcs.begin(), funcs.end(), calleeAddr)) {
          std::string name =
              image.symbolAt(calleeAddr)
                  .value_or(llvm::formatv("sub_{0:x}", calleeAddr).str());
          ImportTarget localImp{tgtLV.v, std::move(name), calleeAddr};
          SmallVector<LV> args;
          for (Value a : call.getArgs())
            args.push_back(get(a));
          auto res =
              emitExternalCall(loc, localImp, args, call.getResultTypes());
          if (!res)
            return false;
          for (auto [r, lv] : llvm::zip(call.getResults(), *res))
            env[r] = lv;
          return true;
        }
      }
      if (depth + 1 > opts.maxDepth)
        return fail("calls nested too deep", &op), false;
      auto callee = liftCallee(calleeAddr);
      if (!callee)
        return fail(llvm::formatv("a call to {0:x} that cannot be lifted",
                                  calleeAddr)
                        .str(),
                    &op),
               false;
      SmallVector<LV> args;
      for (Value a : call.getArgs())
        args.push_back(get(a));
      unsigned beforeInterps = stats.interpreters;
      auto res = run(*callee, args, depth + 1, calleeAddr);
      if (!res)
        return false;
      if (stats.interpreters > beforeInterps)
        interpreterCallees.insert(calleeAddr);
      if (res->size() != call.getNumResults())
        return fail("a callee with another state shape", &op), false;
      for (auto [r, lv] : llvm::zip(call.getResults(), *res))
        env[r] = lv;
      return true;
    }
    if (auto opq = dyn_cast<mach::OpaqueOp>(op)) {
      if (diamondDepth > 0)
        return false;
      // Under assumptions, environment queries like `rdtsc` (used by VMProtect
      // to select a random CRC integrity-check table entry) can be fixed to a
      // concrete sample value (recorded in stats.envAssumptions).
      if (assume && opq.getKind() == "rdtsc" && opq.getNumOperands() == 0) {
        env[opq.getResult()] = LV::val(constant(APInt(64, 0), loc));
        ++assumedRdtsc;
        return true;
      }
      if (assume && opq.getKind() == "cpuid" && opq.getNumOperands() >= 1 &&
          opq.getType().isInteger(128)) {
        if (auto leaf = constOf(get(opq.getOperand(0)))) {
          uint32_t l = uint32_t(leaf->getZExtValue());
          if (auto regs = image.cpuidFor(l)) {
            APInt v(128, 0);
            for (unsigned i = 0; i < 4; ++i)
              v.insertBits(APInt(32, (*regs)[i]), i * 32);
            env[opq.getResult()] = LV::val(constant(v, loc));
            assumedCpuid.insert(l);
            return true;
          }
        }
      }
      SmallVector<Value> operands;
      for (Value v : opq.getOperands()) {
        LV lv = get(v);
        if (lv.kind != LV::Val || containsUntracked(lv.v))
          return fail("an opaque operation with untracked operand", &op), false;
        operands.push_back(lv.v);
      }
      auto c = mach::OpaqueOp::create(b, loc, opq.getType(), opq.getKind(),
                                      operands);
      env[opq.getResult()] = LV::val(c.getResult());
      return true;
    }
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return fail(("an operation it does not evaluate: " +
                   op.getName().getStringRef())
                      .str(),
                  &op),
             false;

    // arith.select: constant condition picks the arm even for Stack/Mem/None.
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      LV c = get(sel.getCondition());
      LV tv = get(sel.getTrueValue());
      LV fv = get(sel.getFalseValue());
      if (auto ck = constOf(c)) {
        env[sel.getResult()] = ck->isZero() ? fv : tv;
        return true;
      }
      if (equalLV(tv, fv)) {
        env[sel.getResult()] = tv;
        return true;
      }
      if (c.kind != LV::Val || containsUntracked(c.v)) {
        env[sel.getResult()] = LV();
        return true;
      }
      if (tv.kind == LV::Val && fv.kind == LV::Val &&
          !containsUntracked(tv.v) && !containsUntracked(fv.v)) {
        env[sel.getResult()] =
            LV::val(arith::SelectOp::create(b, loc, c.v, tv.v, fv.v));
        return true;
      }
      env[sel.getResult()] = LV();
      return true;
    }

    // mach.insert: preserve known bits even when the untouched base (or
    // inserted part) is untracked (e.g. junk `movw %sp, %ax; movb (%rsi), %al`).
    if (auto ins = dyn_cast<mach::InsertOp>(op)) {
      LV val = get(ins.getValue());
      LV dst = get(ins.getDest());
      if ((val.kind == LV::Val && dst.kind != LV::Val) ||
          (val.kind != LV::Val && dst.kind == LV::Val)) {
        Value vv = val.kind == LV::Val
                       ? val.v
                       : makeUntrackedUndef(ins.getValue().getType(), loc);
        Value dv = dst.kind == LV::Val
                       ? dst.v
                       : makeUntrackedUndef(ins.getDest().getType(), loc);
        Operation *c =
            mach::InsertOp::create(b, loc, ins.getType(), vv, dv, ins.getOffset());
        env[ins.getResult()] = LV::val(c->getResult(0));
        return true;
      }
    }

    // RetAddr + anti-breakpoint offset: `ret_addr + (*ret_addr == 0xCC ? 2 : 0)`
    // stays `LV::RetAddr` under assumptions (no software breakpoint on caller).
    if (isa<arith::AddIOp>(op) && assume) {
      LV lhs = get(op.getOperand(0)), rhs = get(op.getOperand(1));
      if (rhs.kind == LV::RetAddr)
        std::swap(lhs, rhs);
      if (lhs.kind == LV::RetAddr && rhs.kind == LV::Val &&
          !containsUntracked(rhs.v)) {
        if (auto c = constOf(rhs); c && c->isZero())
          return env[op.getResult(0)] = LV::retAddr(), true;
        if (auto tv = matchTwoValued(rhs.v, loc)) {
          if ((tv->cTrue.isZero() || tv->cFalse.isZero()) &&
              (!tv->cond || (retAddrSym && exprReadsAddr(tv->cond, retAddrSym)))) {
            assumedNoBreakpoints.insert("return address");
            return env[op.getResult(0)] = LV::retAddr(), true;
          }
        }
      }
    }

    // Stack addresses (scale * entry_sp + off, scale in {+1, -1}): closed
    // under +c, -c, c-x, ~x, x&x, x|x, x^x, x-y (same scale), x+y (opposite
    // scale), and alignment masks. This lets VMProtect's NOR-based subtraction
    // (~((~sp) + c) == sp - c) stay exact.
    bool anyStack = llvm::any_of(op.getOperands(), [&](Value v) {
      return get(v).kind == LV::Stack;
    });
    if (anyStack) {
      auto lhs = get(op.getOperand(0));
      auto rhs = op.getNumOperands() > 1 ? get(op.getOperand(1)) : LV();
      if (isa<arith::AddIOp>(op)) {
        if (lhs.kind == LV::Stack && constOf(rhs))
          return env[op.getResult(0)] = LV::stack(
                     int64_t(uint64_t(lhs.off) +
                             uint64_t(constOf(rhs)->getSExtValue())),
                     lhs.scale),
                 true;
        if (rhs.kind == LV::Stack && constOf(lhs))
          return env[op.getResult(0)] = LV::stack(
                     int64_t(uint64_t(rhs.off) +
                             uint64_t(constOf(lhs)->getSExtValue())),
                     rhs.scale),
                 true;
        if (lhs.kind == LV::Stack && rhs.kind == LV::Stack &&
            lhs.scale == -rhs.scale)
          return env[op.getResult(0)] = LV::val(constant(
                     APInt(op.getResult(0).getType().getIntOrFloatBitWidth(),
                           uint64_t(lhs.off) + uint64_t(rhs.off)),
                     loc)),
                 true;
        // Stack + two-valued offset (e.g. VMProtect vSelect / vJmp:
        // (sp + base) + ((rflags & bit) >> shift)).
        auto addTwoVal = [&](const LV &s, const LV &valLV) -> bool {
          if (s.scale != 1 || valLV.kind != LV::Val ||
              containsUntracked(valLV.v))
            return false;
          auto tv = matchTwoValued(valLV.v, loc);
          if (!tv)
            return false;
          int64_t tOff = int64_t(uint64_t(s.off) + uint64_t(tv->cTrue.getSExtValue()));
          int64_t fOff = int64_t(uint64_t(s.off) + uint64_t(tv->cFalse.getSExtValue()));
          if (!tv->cond || tOff == fOff)
            env[op.getResult(0)] = LV::stack(fOff, 1);
          else
            env[op.getResult(0)] = LV::stackSelect(tv->cond, tOff, fOff);
          return true;
        };
        if (lhs.kind == LV::Stack && addTwoVal(lhs, rhs))
          return true;
        if (rhs.kind == LV::Stack && addTwoVal(rhs, lhs))
          return true;
        // Stack + dynamic value (e.g. indexing a local stack buffer `&buf[i]`):
        // materialize `(entry_sp + off) + idx` as an SSA value and record the
        // floor so loads/stores through it flush tracked stack slots soundly.
        auto addDynamic = [&](const LV &s, const LV &valLV) -> bool {
          if (s.scale != 1 || valLV.kind != LV::Val ||
              containsUntracked(valLV.v) ||
              op.getResult(0).getType().getIntOrFloatBitWidth() !=
                  arch->pointerBytes * 8)
            return false;
          minMaterializedStackOff = std::min(minMaterializedStackOff, s.off);
          Value base = materializeStackAddr(s.off, 1, loc);
          env[op.getResult(0)] =
              LV::val(arith::AddIOp::create(b, loc, base, valLV.v));
          return true;
        };
        if (lhs.kind == LV::Stack && addDynamic(lhs, rhs))
          return true;
        if (rhs.kind == LV::Stack && addDynamic(rhs, lhs))
          return true;
      }
      if (isa<arith::SubIOp>(op)) {
        if (lhs.kind == LV::Stack && constOf(rhs))
          return env[op.getResult(0)] = LV::stack(
                     int64_t(uint64_t(lhs.off) - constOf(rhs)->getZExtValue()),
                     lhs.scale),
                 true;
        if (constOf(lhs) && rhs.kind == LV::Stack)
          return env[op.getResult(0)] = LV::stack(
                     int64_t(constOf(lhs)->getZExtValue() - uint64_t(rhs.off)),
                     int8_t(-rhs.scale)),
                 true;
        if (lhs.kind == LV::Stack && rhs.kind == LV::Stack &&
            lhs.scale == rhs.scale)
          return env[op.getResult(0)] = LV::val(constant(
                     APInt(op.getResult(0).getType().getIntOrFloatBitWidth(),
                           uint64_t(lhs.off) - uint64_t(rhs.off)),
                     loc)),
                 true;
        if (lhs.kind == LV::Stack && lhs.scale == 1 && rhs.kind == LV::Val &&
            !containsUntracked(rhs.v) &&
            op.getResult(0).getType().getIntOrFloatBitWidth() ==
                arch->pointerBytes * 8) {
          minMaterializedStackOff = std::min(minMaterializedStackOff, lhs.off);
          Value base = materializeStackAddr(lhs.off, 1, loc);
          env[op.getResult(0)] =
              LV::val(arith::SubIOp::create(b, loc, base, rhs.v));
          return true;
        }
      }
      if (isa<arith::XOrIOp>(op)) {
        auto applyXor = [&](const LV &s, const APInt &k) -> bool {
          if (k.isZero()) {
            env[op.getResult(0)] = s;
            return true;
          }
          if (k.isAllOnes()) {
            // ~(scale * sp + off) = -scale * sp + (-off - 1)
            env[op.getResult(0)] =
                LV::stack(int64_t(~uint64_t(s.off)), int8_t(-s.scale));
            return true;
          }
          return false;
        };
        if (lhs.kind == LV::Stack && constOf(rhs) && applyXor(lhs, *constOf(rhs)))
          return true;
        if (rhs.kind == LV::Stack && constOf(lhs) && applyXor(rhs, *constOf(lhs)))
          return true;
        if (lhs.kind == LV::Stack && rhs.kind == LV::Stack &&
            lhs.scale == rhs.scale && lhs.off == rhs.off)
          return env[op.getResult(0)] = LV::val(constant(
                     APInt(op.getResult(0).getType().getIntOrFloatBitWidth(), 0),
                     loc)),
                 true;
      }
      if (isa<arith::AndIOp>(op)) {
        if (lhs.kind == LV::Stack && rhs.kind == LV::Stack &&
            lhs.scale == rhs.scale && lhs.off == rhs.off)
          return env[op.getResult(0)] = lhs, true;
        // Stack alignment: (entry_sp + off) & -align under ABI entry alignment.
        unsigned align = opts.resolve.stack.entryAlign;
        int64_t bias = opts.resolve.stack.entryBias;
        if (!align && arch->arch == common::Arch::X86_64) {
          align = 16;
          bias = 8;
        }
        auto applyMask = [&](const LV &s, const APInt &mask) -> bool {
          if (mask.isZero()) {
            env[op.getResult(0)] = LV::val(constant(mask, loc));
            return true;
          }
          if (mask.isAllOnes()) {
            env[op.getResult(0)] = s;
            return true;
          }
          if (s.scale != 1)
            return false;
          int64_t k = mask.getSExtValue();
          if (align && k < 0 && uint64_t(-k) <= align &&
              (uint64_t(-k) & (uint64_t(-k) - 1)) == 0) {
            env[op.getResult(0)] = LV::stack(((bias + s.off) & k) - bias);
            return true;
          }
          return false;
        };
        if (lhs.kind == LV::Stack && constOf(rhs) &&
            applyMask(lhs, *constOf(rhs)))
          return true;
        if (rhs.kind == LV::Stack && constOf(lhs) &&
            applyMask(rhs, *constOf(lhs)))
          return true;
      }
      if (isa<arith::OrIOp>(op)) {
        if (lhs.kind == LV::Stack && rhs.kind == LV::Stack &&
            lhs.scale == rhs.scale && lhs.off == rhs.off)
          return env[op.getResult(0)] = lhs, true;
        auto applyOr = [&](const LV &s, const APInt &k) -> bool {
          if (k.isZero()) {
            env[op.getResult(0)] = s;
            return true;
          }
          if (k.isAllOnes()) {
            env[op.getResult(0)] = LV::val(constant(k, loc));
            return true;
          }
          return false;
        };
        if (lhs.kind == LV::Stack && constOf(rhs) && applyOr(lhs, *constOf(rhs)))
          return true;
        if (rhs.kind == LV::Stack && constOf(lhs) && applyOr(rhs, *constOf(lhs)))
          return true;
      }
      if (isa<arith::ShLIOp, arith::ShRUIOp, arith::ShRSIOp>(op)) {
        if (lhs.kind == LV::Stack && constOf(rhs) && constOf(rhs)->isZero())
          return env[op.getResult(0)] = lhs, true;
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(op);
          cmp && lhs.kind == LV::Stack && rhs.kind == LV::Stack &&
          lhs.scale == 1 && rhs.scale == 1) {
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
      // Flags of stack pointer arithmetic: represent as untracked i1 undefs so
      // bit-exact operations on RFLAGS (e.g. pushfq + checking TF/bit 8 = 0)
      // preserve the known constant bits while keeping the unknown flag bits
      // untracked.
      if ((op.getName().getStringRef() == "mach.flag" ||
           isa<arith::CmpIOp>(op)) &&
          op.getNumResults() == 1 && op.getResult(0).getType().isInteger(1)) {
        env[op.getResult(0)] =
            LV::val(makeUntrackedUndef(op.getResult(0).getType(), loc));
        return true;
      }
      // Untracked: fine while nothing uses it; a use that matters stops the
      // evaluation.
      for (Value r : op.getResults())
        env[r] = LV();
      return true;
    }

    // Everything else: the operation on the emitted operands, folded.
    IRMapping map;
    for (Value v : op.getOperands()) {
      LV lv = get(v);
      if (lv.kind == LV::None || lv.kind == LV::RetAddr) {
        for (Value r : op.getResults())
          env[r] = LV();
        return true;
      }
      if (lv.kind != LV::Val)
        return fail("an operand that is not a value", &op), false;
      map.map(v, lv.v);
    }

    // Algebraic & known-bits folds that MLIR's single-op fold() misses
    // (crucial for VMProtect's NOR-based NOT (~x & ~x -> ~x), double-NOT
    // (~(~x) -> x), self-complement (~x & x -> 0), packed-32-bit NOR slices
    // through concat, and single-bit RFLAGS extraction avoiding undef AF).
    auto isBitwiseNotOf = [&](Value a, Value b2) -> bool {
      auto check = [&](Value x, Value y) -> bool {
        auto xo = x.getDefiningOp<arith::XOrIOp>();
        if (!xo)
          return false;
        APInt k;
        if (matchPattern(xo.getRhs(), m_ConstantInt(&k)) && k.isAllOnes() &&
            sameValue(xo.getLhs(), y))
          return true;
        if (matchPattern(xo.getLhs(), m_ConstantInt(&k)) && k.isAllOnes() &&
            sameValue(xo.getRhs(), y))
          return true;
        return false;
      };
      return check(a, b2) || check(b2, a);
    };

    // Shifts of 0 always produce 0 (x86 semantics guard shift amounts < width).
    if (isa<arith::ShLIOp, arith::ShRUIOp, arith::ShRSIOp>(op)) {
      Value a = map.lookup(op.getOperand(0));
      APInt ka;
      if (matchPattern(a, m_ConstantInt(&ka)) && ka.isZero())
        return env[op.getResult(0)] = LV::val(a), true;
    }

    if (auto sl = dyn_cast<mach::SliceOp>(op)) {
      Value in = map.lookup(sl.getInput());
      unsigned off = sl.getOffset();
      unsigned w = sl.getType().getIntOrFloatBitWidth();
      if (auto cat = in.getDefiningOp<mach::ConcatOp>()) {
        unsigned pos = 0;
        for (Value part : cat.getParts()) {
          unsigned pw = part.getType().getIntOrFloatBitWidth();
          if (off == pos && w == pw)
            return env[sl.getResult()] = LV::val(part), true;
          if (off >= pos && off + w <= pos + pw) {
            APInt pk;
            if (matchPattern(part, m_ConstantInt(&pk)))
              return env[sl.getResult()] =
                         LV::val(constant(pk.extractBits(w, off - pos), loc)),
                     true;
            return env[sl.getResult()] = LV::val(mach::SliceOp::create(
                       b, loc, sl.getType(), part, off - pos)),
                   true;
          }
          pos += pw;
        }
      }
    }

    if (auto tr = dyn_cast<arith::TruncIOp>(op)) {
      Value in = map.lookup(tr.getIn());
      unsigned dstW = tr.getType().getIntOrFloatBitWidth();
      // Peel optional `shrui(x, constBitOff)` + `xor(x, -1)` over `mach.concat`.
      unsigned bitOff = 0;
      bool inv = false;
      Value cur = in;
      if (auto sh = cur.getDefiningOp<arith::ShRUIOp>()) {
        APInt k;
        if (matchPattern(sh.getRhs(), m_ConstantInt(&k)) &&
            k.getZExtValue() < 128) {
          bitOff = unsigned(k.getZExtValue());
          cur = sh.getLhs();
        }
      }
      if (auto xo = cur.getDefiningOp<arith::XOrIOp>()) {
        APInt k;
        if (matchPattern(xo.getRhs(), m_ConstantInt(&k)) && k.isAllOnes()) {
          inv = true;
          cur = xo.getLhs();
        } else if (matchPattern(xo.getLhs(), m_ConstantInt(&k)) &&
                   k.isAllOnes()) {
          inv = true;
          cur = xo.getRhs();
        }
      }
      if (auto cat = cur.getDefiningOp<mach::ConcatOp>()) {
        unsigned po = 0;
        for (Value part : cat.getParts()) {
          unsigned pw = part.getType().getIntOrFloatBitWidth();
          if (bitOff == po && dstW == pw) {
            Value res = part;
            if (inv) {
              APInt rk;
              if (matchPattern(res, m_ConstantInt(&rk)))
                res = constant(~rk, loc);
              else
                res = arith::XOrIOp::create(
                    b, loc, res, constant(APInt::getAllOnes(dstW), loc));
            }
            return env[tr.getResult()] = LV::val(res), true;
          }
          po += pw;
        }
      }
    }

    if (isa<arith::AndIOp>(op)) {
      Value a = map.lookup(op.getOperand(0)), b2 = map.lookup(op.getOperand(1));
      if (sameValue(a, b2))
        return env[op.getResult(0)] = LV::val(a), true;
      if (isBitwiseNotOf(a, b2)) {
        unsigned w = op.getResult(0).getType().getIntOrFloatBitWidth();
        return env[op.getResult(0)] = LV::val(constant(APInt(w, 0), loc)), true;
      }
      APInt mask;
      Value x = a;
      bool hasMask = matchPattern(b2, m_ConstantInt(&mask));
      if (!hasMask && matchPattern(a, m_ConstantInt(&mask))) {
        x = b2;
        hasMask = true;
      }
      if (hasMask && mask.isPowerOf2()) {
        unsigned bit = mask.logBase2();
        BitInfo bi = extractBit(x, bit);
        if (bi.known) {
          APInt val = *bi.known ? mask : APInt(mask.getBitWidth(), 0);
          return env[op.getResult(0)] = LV::val(constant(val, loc)), true;
        }
        if (bi.sym) {
          Value bitVal = bi.sym;
          if (bi.inverted)
            bitVal = arith::XOrIOp::create(b, loc, bitVal,
                                           constant(APInt(1, 1), loc));
          Value ext = arith::ExtUIOp::create(
              b, loc, op.getResult(0).getType(), bitVal);
          if (bit > 0)
            ext = arith::ShLIOp::create(
                b, loc, ext, constant(APInt(mask.getBitWidth(), bit), loc));
          return env[op.getResult(0)] = LV::val(ext), true;
        }
      }
      if (hasMask && mask.popcount() <= 16) {
        APInt res(mask.getBitWidth(), 0);
        bool allKnown = true;
        APInt rem = mask;
        while (!rem.isZero()) {
          unsigned bit = rem.countr_zero();
          rem.clearBit(bit);
          BitInfo bi = extractBit(x, bit);
          if (!bi.known) {
            allKnown = false;
            break;
          }
          if (*bi.known)
            res.setBit(bit);
        }
        if (allKnown)
          return env[op.getResult(0)] = LV::val(constant(res, loc)), true;
      }
    } else if (isa<arith::OrIOp>(op)) {
      Value a = map.lookup(op.getOperand(0)), b2 = map.lookup(op.getOperand(1));
      if (sameValue(a, b2))
        return env[op.getResult(0)] = LV::val(a), true;
      if (isBitwiseNotOf(a, b2)) {
        unsigned w = op.getResult(0).getType().getIntOrFloatBitWidth();
        return env[op.getResult(0)] =
                   LV::val(constant(APInt::getAllOnes(w), loc)),
               true;
      }
      APInt mask;
      Value x = a;
      bool hasMask = matchPattern(b2, m_ConstantInt(&mask));
      if (!hasMask && matchPattern(a, m_ConstantInt(&mask))) {
        x = b2;
        hasMask = true;
      }
      if (hasMask) {
        APInt zeros = ~mask;
        if (zeros.isPowerOf2()) {
          unsigned bit = zeros.logBase2();
          BitInfo bi = extractBit(x, bit);
          if (bi.known) {
            APInt val = *bi.known ? APInt::getAllOnes(mask.getBitWidth()) : mask;
            return env[op.getResult(0)] = LV::val(constant(val, loc)), true;
          }
          if (bi.sym) {
            Value bitVal = bi.sym;
            if (bi.inverted)
              bitVal = arith::XOrIOp::create(b, loc, bitVal,
                                             constant(APInt(1, 1), loc));
            Value ext = arith::ExtUIOp::create(
                b, loc, op.getResult(0).getType(), bitVal);
            if (bit > 0)
              ext = arith::ShLIOp::create(
                  b, loc, ext, constant(APInt(mask.getBitWidth(), bit), loc));
            return env[op.getResult(0)] =
                       LV::val(arith::OrIOp::create(b, loc, ext,
                                                    constant(mask, loc))),
                   true;
          }
        }
        if (zeros.popcount() <= 16) {
          APInt res = mask;
          bool allKnown = true;
          APInt rem = zeros;
          while (!rem.isZero()) {
            unsigned bit = rem.countr_zero();
            rem.clearBit(bit);
            BitInfo bi = extractBit(x, bit);
            if (!bi.known) {
              allKnown = false;
              break;
            }
            if (*bi.known)
              res.setBit(bit);
          }
          if (allKnown)
            return env[op.getResult(0)] = LV::val(constant(res, loc)), true;
        }
      }
    } else if (isa<arith::XOrIOp>(op)) {
      Value a = map.lookup(op.getOperand(0)), b2 = map.lookup(op.getOperand(1));
      if (sameValue(a, b2)) {
        unsigned w = op.getResult(0).getType().getIntOrFloatBitWidth();
        return env[op.getResult(0)] = LV::val(constant(APInt(w, 0), loc)), true;
      }
      APInt k1, k2;
      auto peelXor = [&](Value x, const APInt &k) -> std::optional<Value> {
        auto inner = x.getDefiningOp<arith::XOrIOp>();
        if (!inner)
          return std::nullopt;
        Value ix = inner.getLhs(), iy = inner.getRhs();
        if (matchPattern(ix, m_ConstantInt(&k1)))
          std::swap(ix, iy);
        if (!matchPattern(iy, m_ConstantInt(&k1)))
          return std::nullopt;
        APInt comb = k1 ^ k;
        if (comb.isZero())
          return ix;
        APInt ixk;
        if (matchPattern(ix, m_ConstantInt(&ixk)))
          return constant(ixk ^ comb, loc);
        return Value(arith::XOrIOp::create(b, loc, ix, constant(comb, loc)));
      };
      if (matchPattern(b2, m_ConstantInt(&k2))) {
        if (auto r = peelXor(a, k2))
          return env[op.getResult(0)] = LV::val(*r), true;
      } else if (matchPattern(a, m_ConstantInt(&k2))) {
        if (auto r = peelXor(b2, k2))
          return env[op.getResult(0)] = LV::val(*r), true;
      }
    }

    Operation *c = b.clone(op, map);
    for (unsigned round = 0; round < 8; ++round) {
      SmallVector<OpFoldResult> folded;
      if (failed(c->fold(folded)) || folded.size() != c->getNumResults())
        break;
      bool inPlace = false;
      for (auto [fr, r] : llvm::zip(folded, c->getResults()))
        if (auto v = dyn_cast<Value>(fr); v == r)
          inPlace = true;
      if (inPlace)
        continue; // folded in-place: keep `c` alive and try folding again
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
          env[orig] = untrackedUndefs.contains(v) ? LV() : LV::val(v);
        c->erase();
        return true;
      }
      break;
    }
    for (auto [orig, r] : llvm::zip(op.getResults(), c->getResults()))
      env[orig] = LV::val(r);
    return true;
  }

  /// `n` bytes of the stack at entry sp + `off`, rebuilt from the values
  /// the stores left there (slices of them, concatenated low bytes first).
  /// For bytes in the caller's frame (`off >= pointerBytes`) or bytes that
  /// escaped into an external call (`m.stackEscaped && off >= m.escapedFloor`),
  /// missing bytes are loaded directly from `m.token`.
  std::optional<LV> readStack(const Memory &m, int64_t off, unsigned n,
                              Type type, Location loc, Operation *at) {
    auto canLoadFromToken = [&](int64_t o) {
      return o >= int64_t(arch->pointerBytes) ||
             (m.stackEscaped && o >= m.escapedFloor);
    };
    bool anyPresent = false;
    bool allCanLoad = true;
    for (unsigned i = 0; i < n; ++i) {
      int64_t o = off + int64_t(i);
      if (m.bytes.count(o))
        anyPresent = true;
      else if (!canLoadFromToken(o))
        allCanLoad = false;
    }
    if (!anyPresent && allCanLoad) {
      if (diamondDepth > 0 && !m.pendingStores.empty())
        return std::nullopt;
      Value addr = materializeStackAddr(off, 1, loc);
      return LV::val(mach::LoadOp::create(b, loc, type, m.token, addr));
    }
    SmallVector<Byte> raw;
    for (unsigned i = 0; i < n; ++i) {
      int64_t o = off + int64_t(i);
      auto it = m.bytes.find(o);
      if (it == m.bytes.end()) {
        if (canLoadFromToken(o)) {
          if (diamondDepth > 0 && !m.pendingStores.empty())
            return std::nullopt;
          Value addr = materializeStackAddr(o, 1, loc);
          Value bv = mach::LoadOp::create(b, loc, b.getI8Type(), m.token, addr);
          raw.push_back(Byte{bv, std::nullopt, 0, 0, 0, false});
          continue;
        }
        // Unwritten padding/scratch byte in the current frame (e.g. copied by
        // VMProtect's VCheckESP `rep movsb`): keep it untracked so dead copies
        // succeed while any observable use still fails soundly.
        raw.push_back(Byte{});
        continue;
      }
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
        bool allowMapped =
            assume &&
            (image.isExecutable(at + i) || isLoaderHeap(at + i) ||
             (!m.unknownStore && (!m.externalCall || image.isSnapshot())));
        if (!allowMapped)
          return std::nullopt;
        init = image.mappedBytes(at + i, 1);
        if (init.size() != 1)
          return std::nullopt;
        assumed.push_back({at + i, init[0]});
      }
      raw.push_back(
          Byte{constant(APInt(8, init[0]), loc), std::nullopt, 0, 0, 0, false});
    }
    for (auto [a, v] : assumed)
      stats.assumptions.try_emplace(a, v);
    return compose(raw, type, loc);
  }

  /// A value of `type` from bytes (low byte first): slices of the values
  /// they came from, concatenated; untracked if any byte is not a value
  /// (a stack address or caller return address read back whole is preserved).
  std::optional<LV> compose(ArrayRef<Byte> raw, Type type, Location loc) {
    unsigned n = raw.size();
    // A stack address or return address read back whole; anything else mixed
    // with stack/return/untracked bytes is untracked.
    if (llvm::any_of(raw, [](const Byte &x) { return !x.v || x.stackOff; })) {
      if (n == arch->pointerBytes && raw[0].retAddr &&
          llvm::all_of(llvm::enumerate(raw), [&](auto e) {
            return e.value().retAddr && e.value().idx == e.index();
          }))
        return LV::retAddr();
      if (n == arch->pointerBytes && raw[0].stackOff && raw[0].stackScale == 2 &&
          llvm::all_of(llvm::enumerate(raw), [&](auto e) {
            return e.value().stackScale == 2 &&
                   e.value().stackOff == raw[0].stackOff &&
                   e.value().stackOff2 == raw[0].stackOff2 &&
                   e.value().v == raw[0].v && e.value().idx == e.index();
          }))
        return LV::stackSelect(raw[0].v, *raw[0].stackOff, raw[0].stackOff2);
      if (n == arch->pointerBytes && raw[0].stackOff &&
          raw[0].stackScale != 2 &&
          llvm::all_of(llvm::enumerate(raw), [&](auto e) {
            return e.value().stackOff == raw[0].stackOff &&
                   e.value().stackScale == raw[0].stackScale &&
                   e.value().idx == e.index();
          }))
        return LV::stack(*raw[0].stackOff, raw[0].stackScale);
      return LV();
    }
    SmallVector<std::pair<Value, unsigned>> bytes;
    for (const Byte &x : raw)
      bytes.push_back({x.v, x.idx});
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
    pm.addPass(createCanonicalizerPass());
    (void)pm.run(*f);
    ++stats.callees;
    lifted[addr] = *f;
    return *f;
  }

  /// Lifts a threaded-dispatch handler/fragment on demand, keeping `ret` as
  /// `mach.jump_indirect {kraftwerk.ret}` so VM exit returns can dispatch to
  /// imports, continuations, or the caller's return address.
  std::optional<func::FuncOp> liftFragment(uint64_t addr) {
    if (auto it = fragments.find(addr); it != fragments.end())
      return it->second;
    x86::LiftOptions lo;
    lo.stubUntranslatable = true;
    lo.retProbes = true;
    auto f = x86::liftFunction(
        *callees, image, addr, llvm::formatv("frag_{0:x}", addr).str(), lo);
    if (failed(f))
      return std::nullopt;
    PassManager pm(b.getContext(), func::FuncOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    (void)pm.run(*f);
    fragments[addr] = *f;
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
  auto out = func::FuncOp::create(mb, fn.getLoc(),
                                  (fn.getName() + ".devirt").str(),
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
      // The caller's return address sits at [entry_sp + 0 .. pointerBytes - 1].
      if (arch->callPushBytes == arch->pointerBytes) {
        for (unsigned j = 0; j < arch->pointerBytes; ++j)
          m->bytes[int64_t(j)] = Byte{Value(), std::nullopt, 0, 0, j, true};
      }
      args.push_back(LV::memory(m));
    } else {
      args.push_back(LV::val(a));
    }
  }
  Evaluator ev(image, arch, options, stats, b,
               entry->getArgument(arch->spIdx),
               entry->getArgument(arch->memIdx), assume);
  bool ok = ev.runTop(fn, out, args, entryAddr);
  auto giveUp = [&](const std::string &why) {
    stats.failure = why;
    out.erase();
    return failure();
  };
  if (!ok) {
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
  ev.recordEnvAssumptions();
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

  // Canonicalize a private clone of `fn` so dead junk and identical diamond
  // arms collapse before evaluation without modifying `fn` on failure.
  OwningOpRef<ModuleOp> tmpMod = ModuleOp::create(fn.getLoc());
  func::FuncOp workFn = cast<func::FuncOp>(
      OpBuilder::atBlockEnd(tmpMod->getBody()).clone(*fn.getOperation()));
  {
    PassManager pm(ctx, func::FuncOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    (void)pm.run(workFn);
  }

  // Exact first; then, if allowed, with writable memory read before it is
  // written holding its initial value (stated in stats.assumptions).
  stats = DevirtualizeStats();
  LogicalResult exactResult =
      attempt(workFn, image, options, stats, arch, entryAddr, false);
  if (succeeded(exactResult)) {
    fn.getBody().dropAllReferences();
    fn.getBody().getBlocks().clear();
    fn.getBody().takeBody(workFn.getBody());
    return success();
  }
  if (!options.assumeInitialGlobals)
    return exactResult;
  DevirtualizeStats exact = stats;
  stats = DevirtualizeStats();
  if (succeeded(attempt(workFn, image, options, stats, arch, entryAddr, true))) {
    fn.getBody().dropAllReferences();
    fn.getBody().getBlocks().clear();
    fn.getBody().takeBody(workFn.getBody());
    if (!stats.assumptions.empty() || !stats.envAssumptions.empty()) {
      // Recorded on the function too, for anyone reading the IR.
      SmallVector<Attribute> as;
      for (const auto &r : assumedRanges(stats))
        as.push_back(StringAttr::get(ctx, r));
      for (const auto &e : stats.envAssumptions)
        as.push_back(StringAttr::get(ctx, e));
      fn->setAttr("kraftwerk.vm.assumes", ArrayAttr::get(ctx, as));
    }
    return success();
  }
  // Both failed: the reason of whichever got further.
  if (stats.assumptions.empty() && stats.envAssumptions.empty() &&
      stats.evaluated <= exact.evaluated)
    stats = exact;
  else
    stats.failure += " (assuming initial memory / environment)";
  if (stats.insns || stats.interpreters)
    stats.failure += llvm::formatv(" [after {0} insns in {1} run(s), {2} ops]",
                                   stats.insns, stats.interpreters,
                                   stats.evaluated)
                         .str();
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
      if (next - lo < 16)
        hex.insert(0, llvm::formatv("{0:x-2}", it->second).str()); // low byte last
      ++next;
      ++it;
    }
    uint64_t len = next - lo;
    if (len <= 16)
      out.push_back(llvm::formatv("[{0:x}, {1} byte{2}] = 0x{3}", lo, len,
                                  len == 1 ? "" : "s", hex)
                        .str());
    else
      out.push_back(llvm::formatv("[{0:x}, {1} bytes]", lo, len).str());
  }
  return out;
}

std::unique_ptr<Pass> vm::createStripVMPass() {
  return std::make_unique<StripVMPass>();
}

void vm::registerVMPasses() { PassRegistration<StripVMPass>(); }
