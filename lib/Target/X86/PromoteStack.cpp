//===- PromoteStack.cpp - Private stack slots to SSA values ---------------===//
//
// x86-promote-stack turns the private stack frame of a lifted function into
// SSA values, so locals, spills and push/pop pairs stop being memory.
//
// 1. Stack-pointer analysis: every i64 value is classified as "entry rsp +
//    constant" (SP), unrelated to rsp (NotSP), or derived from rsp in a way
//    the analysis does not follow (Top). Block arguments meet over their
//    incoming values, so frame pointers and rsp after push/pop are tracked
//    across blocks.
// 2. The frame below the entry rsp is private: nothing outside the function
//    can name it unless its address escapes. If rsp+c is stored to memory or
//    (with a calling convention) passed in an argument register, slots from
//    c up stay in memory: other code can reach that object, and reaching a
//    lower one through it would be out-of-bounds pointer arithmetic. The
//    pass gives up on the whole function if a Top value is stored, passed or
//    used as an address. Values computed from rsp that are only i1 (flags,
//    comparisons) do not count.
// 3. Accesses at known offsets are grouped into slots (offset, size). A slot
//    is promoted if it lies entirely below the entry rsp and overlaps no
//    other slot of a different shape. Promoted slots are carried like
//    registers: a block argument per slot and block, the value read at entry
//    loaded from the entry memory.
// 4. Stores to promoted slots stay in place only if code outside the
//    function body can read them before the slot is written again:
//    - call (with a convention): the callee reads its return address and
//      stack argument area (`stack-arg-bytes`). It may write the return
//      address slot and the Win64 home space, which are reloaded after the
//      call; other argument slots are assumed unchanged (compiled callers
//      never read their outgoing arguments back). Slots below the call's
//      rsp are overwritten by the callee's frame and become mach.undef. Without a convention,
//      functions with calls are left alone.
//    - return: slots not below the returned rsp (memory below the final
//      rsp is dead after a return);
//    - jump_indirect: all slots without a convention; with one, slots at or
//      above rsp, plus the SysV red zone unless the jump is a tail call
//      through a fixed address.
//    Every other store to a promoted slot is removed, so the pass never adds
//    memory operations apart from reloads after calls. A load of other
//    memory that repeats an earlier load across stores to promoted slots
//    reuses it (the stack protector's second canary load).
//
// Obfuscated code hides stack addresses: parked in stack slots (pointer-
// sized loads of a slot take the value of the stores that reach it, along
// the memory tokens), encoded as rsp + key in MBA (proven exactly with the
// optional proveStackOffset hook, under the ABI's stack alignment), and
// mixed into checksums. Two assumptions beyond the ABI: a stack address
// multiplied or divided by a value not known at lift time, or subtracted
// from one (key - &local), is a hash, not an address (addressing adds
// offsets to an address; no encoding inverts a runtime multiplier).
//
// With a convention, the rsp a call returns is also replaced by the call's
// rsp + 8 (the callee pops its return address and nothing else).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/Passes.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <set>
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <map>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;

namespace {

/// Stack-pointer lattice:
///   Bottom (not yet known) < NotSP, SP(off), SPSet(2..kMaxOffsets) < Top.
/// `SPSet` tracks merged stack pointers (`cond ? &localA : &localB` or their
/// encoded `sp + key` forms) without collapsing the whole frame to Top.
struct Lat {
  enum Kind { Bottom, NotSP, SP, SPSet, Top } kind = Bottom;
  static constexpr unsigned kMaxOffsets = 8;
  int64_t off = 0;                    // valid when kind == SP
  llvm::SmallVector<int64_t, 4> offs; // sorted, unique when kind == SPSet
  bool mayNotSP = false;              // valid when kind == SPSet

  Lat() = default;
  Lat(Kind k, int64_t o = 0) : kind(k), off(o) {}
  Lat(Kind k, int64_t o, llvm::SmallVector<int64_t, 4> v, bool notSP = false)
      : kind(k), off(o), offs(std::move(v)), mayNotSP(notSP) {}

  static Lat sp(int64_t o) { return Lat(SP, o); }
  static Lat fromOffsets(llvm::SmallVector<int64_t, 4> v, bool notSP = false) {
    llvm::sort(v);
    v.erase(std::unique(v.begin(), v.end()), v.end());
    if (v.empty())
      return notSP ? Lat(NotSP) : Lat(Bottom);
    if (v.size() == 1 && !notSP)
      return sp(v[0]);
    if (v.size() > kMaxOffsets)
      return Lat(Top);
    return Lat(SPSet, 0, std::move(v), notSP);
  }
  bool isSP() const { return kind == SP || kind == SPSet; }
  bool operator==(const Lat &o) const {
    if (kind != o.kind)
      return false;
    if (kind == SP)
      return off == o.off;
    if (kind == SPSet)
      return mayNotSP == o.mayNotSP && offs == o.offs;
    return true;
  }
};

Lat meet(Lat a, Lat b) {
  if (a.kind == Lat::Bottom)
    return b;
  if (b.kind == Lat::Bottom)
    return a;
  if (a == b)
    return a;
  if (a.kind == Lat::Top || b.kind == Lat::Top)
    return Lat(Lat::Top);
  llvm::SmallVector<int64_t, 4> u;
  bool notSP = false;
  auto add = [&](const Lat &x) {
    if (x.kind == Lat::NotSP)
      notSP = true;
    else if (x.kind == Lat::SP)
      u.push_back(x.off);
    else if (x.kind == Lat::SPSet) {
      u.append(x.offs.begin(), x.offs.end());
      notSP |= x.mayNotSP;
    }
  };
  add(a);
  add(b);
  return Lat::fromOffsets(std::move(u), notSP);
}

/// A stack slot at [off, off + size) relative to the entry rsp.
struct Slot {
  int64_t off;
  unsigned size;
  bool promote = true;
  bool saveOnly = true;      // every store writes a callee-saved entry value
  bool nonSaveStore = false; // some store writes anything else
  Slot *parent = nullptr;    // the widest access of its region, if nested
  unsigned index = 0;        // among promoted slots
  int64_t end() const { return off + int64_t(size); }
};

/// i386 runs in 64-bit containers holding zero-extended 32-bit values, and
/// the lifter wraps every 32-bit address and esp/ebp computation into
/// zext(trunc32(x)). For containers (registers, block arguments, 32-bit
/// values widened) and x +/- constant the wrap is the identity as long as
/// no address computation crosses 4 GiB, which is assumed: removing it
/// keeps stack addresses plain (rsp + c) and lets the C wrapper pass a host
/// pointer as esp.
void unwrapI386Addresses(func::FuncOp fn) {
  std::function<bool(Value, unsigned)> wide = [&](Value x, unsigned depth) {
    if (depth > 8)
      return false;
    if (isa<BlockArgument>(x))
      return true;
    Operation *d = x.getDefiningOp();
    if (auto e = dyn_cast_or_null<arith::ExtUIOp>(d))
      return e.getIn().getType().getIntOrFloatBitWidth() <= 32;
    if (auto an = dyn_cast_or_null<arith::AndIOp>(d)) {
      APInt c; // realignment: x & -2^k
      if (matchPattern(an.getRhs(), m_ConstantInt(&c)) && c.isNegative())
        return wide(an.getLhs(), depth + 1);
    }
    if (isa_and_nonnull<arith::AddIOp, arith::SubIOp>(d)) {
      APInt c;
      if (matchPattern(d->getOperand(1), m_ConstantInt(&c)))
        return wide(d->getOperand(0), depth + 1);
      if (isa<arith::AddIOp>(d) &&
          matchPattern(d->getOperand(0), m_ConstantInt(&c)))
        return wide(d->getOperand(1), depth + 1);
    }
    return false;
  };
  // A 32-bit value built from slice32(wide x), +/- constants and & -2^k,
  // rebuilt in 64 bits before `at` (null if it is anything else).
  std::function<Value(Value, Operation *, unsigned)> widen32 =
      [&](Value v, Operation *at, unsigned depth) -> Value {
    if (depth > 8 || !v.getType().isInteger(32))
      return {};
    Operation *d = v.getDefiningOp();
    if (auto sl = dyn_cast_or_null<mach::SliceOp>(d)) {
      if (sl.getOffset() == 0 && sl.getInput().getType().isInteger(64) &&
          wide(sl.getInput(), 0))
        return sl.getInput();
      return {};
    }
    if (auto t = dyn_cast_or_null<arith::TruncIOp>(d)) {
      if (t.getIn().getType().isInteger(64) && wide(t.getIn(), 0))
        return t.getIn();
      return {};
    }
    if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::AndIOp>(d))
      return {};
    APInt c;
    if (!matchPattern(d->getOperand(1), m_ConstantInt(&c)))
      return {};
    if (isa<arith::AndIOp>(d) &&
        !(c.isNegative() && (-c.sext(64)).isPowerOf2()))
      return {};
    Value x = widen32(d->getOperand(0), at, depth + 1);
    if (!x)
      return {};
    OpBuilder b(at);
    Value k = arith::ConstantOp::create(
        b, at->getLoc(), b.getI64Type(),
        b.getI64IntegerAttr(c.sext(64).getSExtValue()));
    if (isa<arith::AddIOp>(d))
      return arith::AddIOp::create(b, at->getLoc(), x, k);
    if (isa<arith::SubIOp>(d))
      return arith::SubIOp::create(b, at->getLoc(), x, k);
    return arith::AndIOp::create(b, at->getLoc(), x, k);
  };
  SmallVector<std::pair<Value, Value>> repl;
  fn.walk([&](Operation *op) {
    if (auto e = dyn_cast<arith::ExtUIOp>(op)) {
      if (!e.getType().isInteger(64))
        return;
      Value in;
      if (auto sl = e.getIn().getDefiningOp<mach::SliceOp>();
          sl && sl.getOffset() == 0 && sl.getType().isInteger(32))
        in = sl.getInput();
      else if (auto t = e.getIn().getDefiningOp<arith::TruncIOp>();
               t && t.getType().isInteger(32))
        in = t.getIn();
      if (in && in.getType().isInteger(64) && wide(in, 0))
        repl.push_back({e.getResult(), in});
      // zext of a 32-bit stack computation (slices of containers, +/- c,
      // & -2^k realignment): the same in 64 bits.
      if (!in)
        if (Value w = widen32(e.getIn(), op, 0))
          repl.push_back({e.getResult(), w});
    } else if (auto a = dyn_cast<arith::AndIOp>(op)) {
      APInt m;
      if (a.getType().isInteger(64) &&
          matchPattern(a.getRhs(), m_ConstantInt(&m)) && m == 0xffffffffull &&
          wide(a.getLhs(), 0))
        repl.push_back({a.getResult(), a.getLhs()});
      // x & 0xfffffff0 (zext of a 32-bit realignment, folded): x & -16.
      else if (a.getType().isInteger(64) &&
               matchPattern(a.getRhs(), m_ConstantInt(&m)) &&
               m.getHiBits(32).isZero() && m.trunc(32).isNegative() &&
               (-m.trunc(32).sext(64)).isPowerOf2() && wide(a.getLhs(), 0)) {
        OpBuilder b(op);
        Value k = arith::ConstantOp::create(
            b, op->getLoc(), b.getI64Type(),
            b.getI64IntegerAttr(m.trunc(32).sext(64).getSExtValue()));
        repl.push_back({a.getResult(), arith::AndIOp::create(
                                           b, op->getLoc(), a.getLhs(), k)});
      }
    }
  });
  for (auto [from, to] : repl)
    from.replaceAllUsesWith(to);
}

/// Removes block arguments whose incoming values are all one value V or the
/// argument itself (a register a loop passes along unchanged), replacing
/// them by V. The canonicalizer does not handle the self-referencing case.
void removeTrivialBlockArgs(func::FuncOp fn) {
  DominanceInfo dom(fn);
  bool changed = true;
  while (changed) {
    changed = false;
    for (Block &block : fn.getBody()) {
      if (block.isEntryBlock() || block.hasNoPredecessors())
        continue;
      // Incoming operand lists, one per predecessor edge.
      SmallVector<std::pair<BranchOpInterface, unsigned>> edges;
      SmallVector<SmallVector<Value>> incoming;
      bool simple = true;
      for (auto pit = block.pred_begin(); pit != block.pred_end(); ++pit) {
        auto br = dyn_cast<BranchOpInterface>((*pit)->getTerminator());
        if (!br) {
          simple = false;
          break;
        }
        SuccessorOperands so = br.getSuccessorOperands(pit.getSuccessorIndex());
        if (so.getProducedOperandCount() != 0) {
          simple = false;
          break;
        }
        edges.push_back({br, pit.getSuccessorIndex()});
        incoming.emplace_back(so.getForwardedOperands().begin(),
                              so.getForwardedOperands().end());
      }
      if (!simple)
        continue;
      llvm::BitVector drop(block.getNumArguments());
      for (unsigned i = 0, e = block.getNumArguments(); i < e; ++i) {
        BlockArgument arg = block.getArgument(i);
        Value common;
        bool trivial = true;
        for (auto &in : incoming) {
          Value v = in[i];
          if (v == arg)
            continue;
          if (common && v != common) {
            trivial = false;
            break;
          }
          common = v;
        }
        if (!trivial || !common || !dom.dominates(common, &block.front()))
          continue;
        arg.replaceAllUsesWith(common);
        drop.set(i);
      }
      if (drop.none())
        continue;
      // Rebuild each edge's operands once (cond_br re-creates its segment
      // sizes attribute on every edit).
      // Re-read the operands: replacing an argument may have changed them.
      for (auto &edge : edges) {
        SuccessorOperands so = edge.first.getSuccessorOperands(edge.second);
        SmallVector<Value> keep;
        OperandRange cur = so.getForwardedOperands();
        for (unsigned i = 0; i < cur.size(); ++i)
          if (!drop[i])
            keep.push_back(cur[i]);
        so.getMutableForwardedOperands().assign(keep);
      }
      block.eraseArguments(drop);
      changed = true;
    }
  }
}

class Promoter {
public:
  Promoter(func::FuncOp fn, const PromoteStackOptions &opts)
      : fn(fn), opts(opts) {}

  /// Returns the number of promoted slots (0 if nothing was done).
  unsigned run() {
    arch = common::archOf(fn);
    if (fn.isExternal() || !arch)
      return 0;
    auto convArch = common::conventionArch(opts.convention);
    if (convArch && *convArch != arch->arch)
      return 0;
    ci = common::conventionInfo(opts.convention, arch->arch);
    sp = arch->spIdx;
    unsigned n = runImpl();
    if (getenv("KRAFTWERK_PROMOTE_DEBUG"))
      llvm::errs() << "promote " << fn.getSymName() << ": "
                   << (n ? "promoted" : reason) << " (" << n << " slots)\n";
    if (opts.onResult)
      opts.onResult(fn.getSymName(), n ? "promoted" : reason, n);
    return n;
  }

private:
  const char *reason = "no promotable slot";
  const char *escaped = nullptr;
  int64_t escapeFloor = INT64_MAX;

  unsigned runImpl() {
    if (arch->pointerBytes == 4) // i386, ARM
      unwrapI386Addresses(fn);
    removeTrivialBlockArgs(fn);
    bool hasCall = false;
    fn.walk([&](mach::CallOp) { hasCall = true; });
    if (hasCall && opts.convention == Convention::None) {
      reason = "call without a convention";
      return 0;
    }
    if (opts.convention != Convention::None)
      balanceCalls();
    analyze();
    // Obfuscated code parks values, stack addresses included, in stack
    // slots (push/pop, xchg with [rsp]). Forward them exactly first: a
    // reloaded stack address is then a tracked stack address again.
    for (unsigned round = 0; round < 8 && forwardStackLoads(); ++round) {
      lat.clear();
      analyze();
    }
    if (getenv("KRAFTWERK_PROMOTE_DEBUG"))
      reportStackMerges();
    // Two analyses: the plain one, and one that also tracks stack
    // addresses parked in stack slots and hidden in MBA (obfuscated code;
    // in compiled code its extra precision can turn an escape the plain
    // one handles into a failure). The one that promotes more wins.
    int plain = attempt(false, /*reuseLat=*/true);
    auto plainLat = std::move(lat);
    auto plainSlots = std::move(slots);
    int tracking = attempt(true);
    if (tracking <= plain) {
      lat = std::move(plainLat);
      slots = std::move(plainSlots);
    }
    if (std::max(plain, tracking) <= 0)
      return 0;
    promoted.clear();
    for (auto &[key, s] : slots)
      if (s.promote) {
        s.index = promoted.size();
        promoted.push_back(&s);
      }
    rewrite();
    return promoted.size();
  }

  bool trackParked = false;

  /// Analyzes with or without the parked/hidden stack address tracking and
  /// collects the slots: the number of promotable slots, -1 on failure.
  int attempt(bool track, bool reuseLat = false) {
    trackParked = track;
    if (!reuseLat)
      lat.clear();
    slots.clear();
    parkedMemo.clear();
    parked.clear();
    escapeFloor = INT64_MAX;
    escaped = nullptr;
    if (!track)
      proven.clear(), tried.clear();
    if (!reuseLat)
      analyze();
    if (track)
      for (unsigned round = 0; round < 6 && proveHiddenOffsets(); ++round) {
        lat.clear();
        analyze();
      }
    if (!collectSlots())
      return -1;
    int n = 0;
    for (auto &[key, s] : slots)
      n += s.promote;
    if (!n && escaped)
      reason = escaped;
    return n;
  }

  func::FuncOp fn;
  const PromoteStackOptions &opts;
  const common::ArchInfo *arch = nullptr;
  ConventionInfo ci;
  unsigned sp = 0; // stack pointer index
  DenseMap<Value, Lat> lat;
  std::map<std::pair<int64_t, unsigned>, Slot> slots;
  SmallVector<Slot *> promoted;

  Value entryRsp() { return fn.getArgument(sp); }

  static Value memOperand(Operation *op) {
    for (Value v : op->getOperands())
      if (isa<mach::MemType>(v.getType()))
        return v;
    return {};
  }
  static unsigned memOperandIndex(Operation *op) {
    for (OpOperand &o : op->getOpOperands())
      if (isa<mach::MemType>(o.get().getType()))
        return o.getOperandNumber();
    llvm_unreachable("no memory operand");
  }

  /// Debugging: block arguments where stack addresses at different offsets
  /// meet (code entered at different stack depths).
  void reportStackMerges() {
    unsigned shown = 0;
    for (Block &block : fn.getBody()) {
      if (block.isEntryBlock())
        continue;
      for (BlockArgument arg : block.getArguments()) {
        if (get(arg).kind != Lat::Top)
          continue;
        std::set<int64_t> offs;
        bool allSP = true;
        for (auto pit = block.pred_begin(); pit != block.pred_end(); ++pit) {
          auto br = dyn_cast<BranchOpInterface>((*pit)->getTerminator());
          if (!br) { allSP = false; break; }
          SuccessorOperands so = br.getSuccessorOperands(pit.getSuccessorIndex());
          Value in = so[arg.getArgNumber()];
          Lat l = in ? get(in) : Lat{Lat::Top};
          if (l.kind == Lat::SP) offs.insert(l.off);
          else if (l.kind != Lat::Top) { allSP = false; break; }
        }
        if (!allSP || offs.size() < 2 || shown++ > 12)
          continue;
        std::string at;
        llvm::raw_string_ostream os(at);
        block.front().getLoc().print(os);
        llvm::errs() << "promote-merge arg" << arg.getArgNumber() << " at " << at
                     << ": offsets";
        for (int64_t o : offs) llvm::errs() << " " << o;
        llvm::errs() << "\n";
      }
    }
  }

  /// With a convention, a call returns with rsp = rsp at the call + the
  /// bytes the call pushed (x86: the return address; AArch64: nothing).
  void balanceCalls() {
    fn.walk([&](mach::CallOp call) {
      Value res = call.getResult(sp);
      if (res.use_empty())
        return;
      OpBuilder b(call->getContext());
      b.setInsertionPointAfter(call);
      // stdcall callees pop their arguments too (kraftwerk.pops).
      int64_t pops = 0;
      if (auto p = call->getAttrOfType<IntegerAttr>("kraftwerk.pops"))
        pops = p.getInt();
      else if (opts.callPops)
        pops = opts.callPops(call.getTarget());
      Value pushed = arith::ConstantIntOp::create(
          b, call.getLoc(), arch->callPushBytes + pops, 64);
      Value after = arith::AddIOp::create(b, call.getLoc(),
                                          call.getArgs()[sp], pushed);
      res.replaceAllUsesWith(after);
    });
  }

  Lat get(Value v) {
    auto it = lat.find(v);
    if (it != lat.end())
      return it->second;
    if (auto arg = dyn_cast<BlockArgument>(v))
      if (arg.getOwner()->isEntryBlock())
        return arg.getArgNumber() == sp ? Lat::sp(0) : Lat{Lat::NotSP};
    return {};
  }

  Lat transfer(Operation *op, Value result) {
    auto constOf = [](Value v) -> std::optional<int64_t> {
      APInt c;
      if (matchPattern(v, m_ConstantInt(&c)) && c.getBitWidth() <= 64)
        return c.getSExtValue();
      return std::nullopt;
    };
    bool isI1 = result.getType().isInteger(1);
    if (auto it = proven.find(result); it != proven.end())
      return Lat::sp(it->second);
    // i386: registers and addresses are the low 32 bits in 64-bit
    // containers, so every 32-bit operation on esp and every address goes
    // through truncation and zero extension. The stack does not wrap at
    // 4 GiB: those keep a stack address one.
    if (arch->pointerBytes == 4) {
      Value in;
      if (auto t = dyn_cast<arith::TruncIOp>(op);
          t && t.getType().isInteger(32))
        in = t.getIn();
      else if (auto e = dyn_cast<arith::ExtUIOp>(op);
               e && e.getIn().getType().isInteger(32))
        in = e.getIn();
      else if (auto sl = dyn_cast<mach::SliceOp>(op);
               sl && sl.getOffset() == 0 && result.getType().isInteger(32))
        in = sl.getInput();
      else if (auto a = dyn_cast<arith::AndIOp>(op))
        if (auto k = constOf(a.getRhs()); k && *k == 0xffffffff)
          in = a.getLhs();
      if (in) {
        Lat l = get(in);
        if (l.isSP() || l.kind == Lat::Bottom)
          return l.kind == Lat::Bottom ? Lat{} : l;
      }
    }
    // Stack realignment (and esp, -16) under a known entry alignment.
    if (auto a = dyn_cast<arith::AndIOp>(op); a && opts.entryAlign) {
      auto k = constOf(a.getRhs());
      Lat l = get(a.getLhs());
      if (k && *k < 0 && uint64_t(-*k) <= opts.entryAlign &&
          llvm::isPowerOf2_64(uint64_t(-*k))) {
        if (l.kind == Lat::Bottom)
          return {};
        if (l.kind == Lat::SP)
          return Lat::sp(((opts.entryBias + l.off) & *k) - opts.entryBias);
        if (l.kind == Lat::SPSet) {
          llvm::SmallVector<int64_t, 4> out;
          for (int64_t o : l.offs)
            out.push_back(((opts.entryBias + o) & *k) - opts.entryBias);
          return Lat::fromOffsets(std::move(out), l.mayNotSP);
        }
      }
    }
    // Alignment-based offset addition (orr x0, sp + 16k, #4) when the low
    // bits of (entryBias + off) are disjoint from the small constant mask k.
    if (auto o = dyn_cast<arith::OrIOp>(op); o && opts.entryAlign) {
      auto k = constOf(o.getRhs());
      Lat l = get(o.getLhs());
      if (!k) {
        k = constOf(o.getLhs());
        l = get(o.getRhs());
      }
      if (k && *k >= 0 && uint64_t(*k) < opts.entryAlign) {
        if (l.kind == Lat::Bottom)
          return {};
        if (l.kind == Lat::SP && (((opts.entryBias + l.off) & *k) == 0))
          return Lat::sp(int64_t(uint64_t(l.off) + uint64_t(*k)));
        if (l.kind == Lat::SPSet) {
          bool ok = true;
          llvm::SmallVector<int64_t, 4> out;
          for (int64_t off : l.offs) {
            if (((opts.entryBias + off) & *k) != 0) {
              ok = false;
              break;
            }
            out.push_back(int64_t(uint64_t(off) + uint64_t(*k)));
          }
          if (ok)
            return Lat::fromOffsets(std::move(out), l.mayNotSP);
        }
      }
    }
    // A stack address times (or divided by) a value not known at lift time
    // is a hash, not an address: no pointer encoding inverts a runtime
    // multiplier (obfuscators mix the frame address into checksums).
    if (trackParked && isa<arith::MulIOp, arith::DivUIOp, arith::DivSIOp,
                           arith::RemUIOp, arith::RemSIOp>(op)) {
      Value l = op->getOperand(0), r = op->getOperand(1);
      if (!constOf(l) && !constOf(r) &&
          (get(l).kind == Lat::NotSP || get(r).kind == Lat::NotSP))
        return {Lat::NotSP};
    }
    // A runtime value minus a stack address (key - &local) is a hash too:
    // addressing adds offsets to the address, it never negates it.
    if (auto sub = dyn_cast<arith::SubIOp>(op); sub && trackParked)
      if (!constOf(sub.getLhs()) && get(sub.getLhs()).kind == Lat::NotSP &&
          get(sub.getRhs()).isSP())
        return {Lat::NotSP};
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      Lat t = get(sel.getTrueValue()), f = get(sel.getFalseValue());
      if (t.kind == Lat::Bottom || f.kind == Lat::Bottom)
        return {};
      return meet(t, f);
    }
    if (isa<arith::AddIOp, arith::SubIOp>(op)) {
      Lat a = get(op->getOperand(0)), b = get(op->getOperand(1));
      if (a.kind == Lat::Bottom || b.kind == Lat::Bottom)
        return {};
      bool sub = isa<arith::SubIOp>(op);
      auto shiftSP = [](const Lat &l, int64_t delta) -> Lat {
        if (l.kind == Lat::SP)
          return Lat::sp(int64_t(uint64_t(l.off) + uint64_t(delta)));
        llvm::SmallVector<int64_t, 4> out;
        for (int64_t o : l.offs)
          out.push_back(int64_t(uint64_t(o) + uint64_t(delta)));
        return Lat::fromOffsets(std::move(out), l.mayNotSP);
      };
      if (a.isSP())
        if (auto k = constOf(op->getOperand(1)))
          return shiftSP(a, sub ? -*k : *k);
      if (!sub && b.isSP())
        if (auto k = constOf(op->getOperand(0)))
          return shiftSP(b, *k);
    }
    // A pointer-sized load from a stack slot: what the stores that reach
    // it wrote (a stack address parked in the frame, often encoded as
    // rsp + key and decoded after the reload, stays tracked).
    if (auto ld = dyn_cast<mach::LoadOp>(op); ld && trackParked)
      if (result.getType().isInteger(8 * arch->pointerBytes))
        if (Lat a = get(ld.getAddr()); a.kind == Lat::SP)
          return slotValue(ld.getMem(), a.off, arch->pointerBytes);
    // Other loads read memory no tracked stack address was stored to (a
    // stored one is an escape, see collectSlots).
    if (isa<mach::LoadOp, mach::CallOp, mach::OpaqueOp, mach::SyscallOp>(op))
      return {Lat::NotSP};
    bool tainted = false, pending = false;
    for (Value o : op->getOperands()) {
      Lat l = get(o);
      tainted |= l.isSP() || l.kind == Lat::Top;
      pending |= l.kind == Lat::Bottom;
    }
    if (tainted)
      return isI1 ? Lat{Lat::NotSP} : Lat{Lat::Top};
    if (pending)
      return {};
    return {Lat::NotSP};
  }

  /// Values proven to be entry sp + constant (proveStackOffset), and the
  /// ones tried.
  DenseMap<Value, int64_t> proven;
  DenseSet<Value> tried;

  /// Tries the prover on untracked stack-derived values where they leave
  /// arithmetic (stored, passed, used as an address, merged); true if one
  /// was proven.
  bool proveHiddenOffsets() {
    if (!opts.proveStackOffset || opts.convention == Convention::None ||
        arch->pointerBytes == 4) // Win32: 4-byte, AAPCS: 8-byte alignment
      return false;
    int64_t bias = arch->arch == common::Arch::AArch64 ? 0 : -8;
    auto leafKind = [&](Value leaf, int64_t &off) {
      Lat l = get(leaf);
      if (l.kind == Lat::SP) {
        off = l.off;
        return 1;
      }
      return l.kind == Lat::NotSP ? 0 : 2;
    };
    auto arithmetic = [](Operation *u) {
      return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
                 arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
                 arith::ShRSIOp, arith::ExtUIOp, arith::ExtSIOp,
                 arith::TruncIOp, arith::SelectOp, arith::CmpIOp>(u);
    };
    bool any = false;
    unsigned budget = 4000;
    fn.walk([&](Operation *op) {
      if (!budget)
        return;
      for (Value r : op->getResults()) {
        if (!r.getType().isInteger(64) || get(r).kind != Lat::Top ||
            !arithmetic(op) || !tried.insert(r).second)
          continue;
        bool leaves = llvm::any_of(r.getUsers(), [&](Operation *u) {
          return !arithmetic(u);
        });
        if (!leaves)
          continue;
        --budget;
        if (auto off = opts.proveStackOffset(r, leafKind, bias)) {
          proven[r] = *off;
          any = true;
        }
      }
    });
    return any;
  }

  /// Slots [off, off + size) some store may have written a stack address
  /// to (its value is SP, Top or not known yet), from the current lattice.
  std::vector<std::pair<int64_t, int64_t>> spStores;
  DenseMap<std::pair<Value, int64_t>, Lat> slotMemo;

  void collectSPStores() {
    spStores.clear();
    fn.walk([&](mach::StoreOp st) {
      Lat v = get(st.getValue());
      if (v.kind == Lat::NotSP)
        return;
      Lat a = get(st.getAddr());
      if (a.kind != Lat::SP)
        return; // stored elsewhere: an escape, collectSlots decides
      spStores.push_back(
          {a.off, a.off + st.getValue().getType().getIntOrFloatBitWidth() / 8});
    });
  }

  /// The lattice value of the `size` bytes at rsp+off in memory state
  /// `tok`: the meet over the stores that can reach it (walking back past
  /// disjoint stores, stores through non-stack addresses, calls that cannot
  /// write the slot, and merges). The entry memory holds no stack address
  /// of this frame.
  Lat slotValue(Value tok0, int64_t off, unsigned size) {
    int64_t lo = off, hi = off + size;
    bool maySP = false;
    for (auto &[a, b] : spStores)
      if (a < hi && lo < b)
        maySP = true;
    if (!maySP)
      return {Lat::NotSP};
    if (auto it = slotMemo.find({tok0, off}); it != slotMemo.end())
      return it->second.kind == Lat::Top ? Lat{Lat::NotSP} : it->second;
    Lat result;
    SmallVector<Value> work{tok0};
    DenseSet<Value> seen;
    while (!work.empty()) {
      Value tok = work.pop_back_val();
      if (!seen.insert(tok).second)
        continue;
      if (tok != tok0) {
        if (auto it = slotMemo.find({tok, off}); it != slotMemo.end()) {
          result = meet(result, it->second);
          if (result.kind == Lat::Top)
            break;
          continue;
        }
      }
      if (seen.size() > 20000) {
        result = {Lat::Top};
        break;
      }
      if (auto arg = dyn_cast<BlockArgument>(tok)) {
        Block *blk = arg.getOwner();
        if (blk->isEntryBlock()) {
          result = meet(result, {Lat::NotSP});
          continue;
        }
        for (auto pit = blk->pred_begin(); pit != blk->pred_end(); ++pit) {
          auto br = dyn_cast<BranchOpInterface>((*pit)->getTerminator());
          Value in = br ? br.getSuccessorOperands(pit.getSuccessorIndex())
                              [arg.getArgNumber()]
                        : Value();
          if (!in) {
            result = {Lat::Top};
            break;
          }
          work.push_back(in);
        }
        continue;
      }
      Operation *d = tok.getDefiningOp();
      if (auto st = dyn_cast<mach::StoreOp>(d)) {
        Lat sa = get(st.getAddr());
        int64_t sw = st.getValue().getType().getIntOrFloatBitWidth() / 8;
        if (sa.kind == Lat::SP) {
          int64_t slo = sa.off, shi = sa.off + sw;
          if (hi <= slo || shi <= lo) {
            work.push_back(st.getMem());
            continue;
          }
          if (slo == lo && shi == hi) {
            result = meet(result, get(st.getValue()));
            continue;
          }
          result = {Lat::Top}; // partial overlap
          break;
        }
        if (sa.kind == Lat::SPSet) {
          bool overlaps = false;
          for (int64_t o : sa.offs)
            if (o < hi && lo < o + sw) {
              overlaps = true;
              break;
            }
          if (!overlaps) {
            work.push_back(st.getMem());
            continue;
          }
          result = {Lat::Top};
          break;
        }
        if (sa.kind == Lat::NotSP) {
          work.push_back(st.getMem()); // cannot reach the private frame
          continue;
        }
        if (sa.kind == Lat::Bottom)
          continue; // not known yet: a later round sees it
        result = {Lat::Top};
        break;
      }
      if (auto call = dyn_cast<mach::CallOp>(d)) {
        // The callee's frame lies below its rsp; it may write its return-addr
        // / home-space area, while outgoing stack arguments above that are
        // read-only (matching `seenBy`).
        Lat at = get(call.getArgs()[sp]);
        int64_t writable = int64_t(arch->callPushBytes) + ci.homeSpace;
        if (at.kind == Lat::SP && lo >= at.off + writable) {
          work.push_back(memOperand(call));
          continue;
        }
        if (at.kind == Lat::Bottom)
          continue;
        result = meet(result, {Lat::NotSP}); // clobbered or rewritten
        if (at.kind != Lat::SP)
          result = {Lat::Top};
        continue;
      }
      result = {Lat::Top}; // syscalls, opaque operations
      break;
    }
    // Not one tracked address (a pointer variable that may point into the
    // frame or elsewhere): read as before, as memory; the stores of stack
    // addresses there are escapes then (parkedPointerTracked).
    slotMemo[{tok0, off}] = result;
    if (result.kind == Lat::Top)
      return {Lat::NotSP};
    return result;
  }

  void analyze() {
    // Reverse post-order over reachable blocks so forward dataflow converges
    // in a few passes even on large CFGs.
    SmallVector<Block *> rpo;
    {
      DenseSet<Block *> vis;
      SmallVector<std::pair<Block *, Block::succ_iterator>> stk;
      auto dfs = [&](Block *start) {
        if (!vis.insert(start).second)
          return;
        stk.push_back({start, start->succ_begin()});
        while (!stk.empty()) {
          auto &[b, it] = stk.back();
          if (it != b->succ_end()) {
            Block *s = *it++;
            if (vis.insert(s).second)
              stk.push_back({s, s->succ_begin()});
          } else {
            rpo.push_back(b);
            stk.pop_back();
          }
        }
      };
      dfs(&fn.front());
      for (Block &b : fn.getBody())
        dfs(&b);
      std::reverse(rpo.begin(), rpo.end());
    }
    bool changed = true;
    for (unsigned iter = 0; changed && iter < 1000; ++iter) {
      changed = false;
      if (trackParked) {
        collectSPStores();
        slotMemo.clear();
      }
      auto update = [&](Value v, Lat l) {
        auto [it, inserted] = lat.try_emplace(v, l);
        if (inserted) {
          if (l.kind != Lat::Bottom)
            changed = true;
          return;
        }
        Lat next = meet(it->second, l);
        if (next == it->second)
          return;
        it->second = std::move(next);
        changed = true;
      };
      for (Block *blockPtr : rpo) {
        Block &block = *blockPtr;
        if (!block.isEntryBlock()) {
          SmallVector<OperandRange> incoming;
          bool unknown = false;
          for (auto pit = block.pred_begin(); pit != block.pred_end(); ++pit) {
            auto br = dyn_cast<BranchOpInterface>((*pit)->getTerminator());
            if (!br) {
              unknown = true;
              break;
            }
            SuccessorOperands so =
                br.getSuccessorOperands(pit.getSuccessorIndex());
            if (so.getProducedOperandCount() != 0) {
              unknown = true;
              break;
            }
            incoming.push_back(so.getForwardedOperands());
          }
          for (BlockArgument arg : block.getArguments()) {
            Lat l;
            if (unknown)
              l = {Lat::Top};
            else
              for (OperandRange &in : incoming)
                l = meet(l, get(in[arg.getArgNumber()]));
            update(arg, l);
          }
        }
        for (Operation &op : block)
          for (Value r : op.getResults())
            update(r, transfer(&op, r));
      }
    }
  }

  /// Replaces loads from stack slots by the value last stored there, along
  /// the memory token chain: past stores to disjoint stack slots, up to a
  /// store covering the loaded bytes. Anything else (a store through an
  /// unknown address, a call, a merge of memory states) stops the walk.
  bool forwardStackLoads() {
    std::vector<mach::LoadOp> loads;
    fn.walk([&](mach::LoadOp ld) { loads.push_back(ld); });
    bool changed = false;
    for (mach::LoadOp ld : loads) {
      Lat a = get(ld.getAddr());
      if (a.kind != Lat::SP)
        continue;
      unsigned lsize = ld.getType().getIntOrFloatBitWidth() / 8;
      Value tok = ld.getMem();
      for (unsigned steps = 0; steps < 4096; ++steps) {
        auto st = tok.getDefiningOp<mach::StoreOp>();
        if (!st)
          break;
        Lat sa = get(st.getAddr());
        if (sa.kind != Lat::SP)
          break;
        unsigned ssize = st.getValue().getType().getIntOrFloatBitWidth() / 8;
        int64_t lo = a.off, hi = a.off + lsize;
        int64_t slo = sa.off, shi = sa.off + ssize;
        if (hi <= slo || shi <= lo) { // disjoint
          tok = st.getMem();
          continue;
        }
        if (lo >= slo && hi <= shi) { // covered: value bytes [lo-slo, ...)
          OpBuilder b(ld);
          Value v = st.getValue();
          if (lo > slo) {
            Value sh = arith::ConstantIntOp::create(
                b, ld.getLoc(), v.getType(), 8 * (lo - slo));
            v = arith::ShRUIOp::create(b, ld.getLoc(), v, sh);
          }
          if (lsize < ssize)
            v = arith::TruncIOp::create(b, ld.getLoc(), ld.getType(), v);
          if (v.getType() == ld.getType()) {
            ld.getResult().replaceAllUsesWith(v);
            ld.erase();
            changed = true;
          }
        }
        break; // partial overlap: stop
      }
    }
    return changed;
  }

  /// Whether anything can read the bytes [lo, hi) (relative to the entry
  /// rsp) that `st` writes before they are overwritten: walks forward along
  /// the memory tokens. Loads of those bytes, calls and exits to unknown
  /// code observe them; a covering store ends a path; returns do not (slots
  /// below the entry rsp are dead then).
  bool storedValueObserved(mach::StoreOp st, int64_t lo, int64_t hi) {
    SmallVector<Value> work{st.getResult()};
    DenseSet<Value> seen;
    while (!work.empty()) {
      Value tok = work.pop_back_val();
      if (!seen.insert(tok).second)
        continue;
      if (seen.size() > 4096)
        return true;
      for (OpOperand &use : tok.getUses()) {
        Operation *u = use.getOwner();
        if (auto ld = dyn_cast<mach::LoadOp>(u)) {
          Lat l = get(ld.getAddr());
          if (!l.isSP() && l.kind != Lat::NotSP)
            return true;
          int64_t lw = ld.getType().getIntOrFloatBitWidth() / 8;
          if (l.kind == Lat::SP && l.off < hi && lo < l.off + lw)
            return true;
          if (l.kind == Lat::SPSet)
            for (int64_t o : l.offs)
              if (o < hi && lo < o + lw)
                return true;
          continue;
        }
        if (auto s2 = dyn_cast<mach::StoreOp>(u)) {
          Lat l = get(s2.getAddr());
          int64_t slo = l.off,
                  shi = l.off +
                        s2.getValue().getType().getIntOrFloatBitWidth() / 8;
          if (l.kind == Lat::SP && slo <= lo && hi <= shi)
            continue; // overwritten
          if (!l.isSP() && l.kind != Lat::NotSP)
            return true;
          work.push_back(s2.getResult());
          continue;
        }
        if (auto call = dyn_cast<mach::CallOp>(u)) {
          if (opts.convention != Convention::None && hi <= 0) {
            Lat at = get(call.getArgs()[sp]);
            if (at.kind == Lat::SP && lo >= at.off + argArea()) {
              work.push_back(call.getResult(arch->memIdx));
              continue;
            }
          }
          return true;
        }
        if (isa<func::ReturnOp>(u)) {
          if (hi > 0)
            return true;
          continue;
        }
        if (auto br = dyn_cast<BranchOpInterface>(u)) {
          for (unsigned i = 0; i < u->getNumSuccessors(); ++i) {
            SuccessorOperands so = br.getSuccessorOperands(i);
            OperandRange fwd = so.getForwardedOperands();
            if (fwd.empty())
              continue;
            unsigned n = use.getOperandNumber();
            if (n >= fwd.getBeginOperandIndex() &&
                n < fwd.getBeginOperandIndex() + fwd.size())
              work.push_back(u->getSuccessor(i)->getArgument(
                  so.getProducedOperandCount() + n -
                  fwd.getBeginOperandIndex()));
          }
          continue;
        }
        return true; // calls, exits, anything else
      }
    }
    return false;
  }

  /// Whether a stack address stored to the 8-byte slot at rsp+lo stays
  /// tracked: every load of those bytes reads exactly the slot and gets a
  /// tracked stack address (slotValue), and no callee's argument area
  /// covers it. For encoded stack addresses (`|valOff| > 1<<24`, i.e.
  /// obfuscation `sp + key` spills), a callee cannot decode the key from the
  /// read-only stack-argument window above `call.sp + callPush + homeSpace`.
  bool parkedPointerTracked(int64_t lo, bool encoded = false) {
    auto key = std::make_pair(lo, encoded);
    if (!parkedMemo.count(key)) {
      bool ok = true;
      int64_t callBase = int64_t(arch->callPushBytes) + ci.homeSpace;
      fn.walk([&](Operation *op) {
        if (!ok)
          return;
        if (auto ld = dyn_cast<mach::LoadOp>(op)) {
          Lat a = get(ld.getAddr());
          int64_t n = ld.getType().getIntOrFloatBitWidth() / 8;
          int64_t pb = arch->pointerBytes;
          if (a.kind == Lat::SP && a.off < lo + pb && lo < a.off + n &&
              (a.off != lo || n != pb || !get(ld.getResult()).isSP())) {
            ok = false;
          }
          if (a.kind == Lat::SPSet)
            for (int64_t o : a.offs)
              if (o < lo + pb && lo < o + n)
                ok = false;
        } else if (auto call = dyn_cast<mach::CallOp>(op)) {
          Lat at = get(call.getArgs()[sp]);
          int64_t minLo = encoded ? at.off + callBase : at.off + argArea();
          if (at.kind != Lat::SP || lo < minLo)
            ok = false;
        } else if (isa<mach::SyscallOp>(op)) {
          ok = false;
        }
      });
      parkedMemo[key] = ok;
    }
    return parkedMemo[key];
  }
  std::map<std::pair<int64_t, bool>, bool> parkedMemo;
  std::vector<std::pair<int64_t, int64_t>> parked; // slot, stored offset

  /// Collects the slots and checks that the frame does not escape.
  bool collectSlots() {
    bool ok = true;
    auto fail = [&](const char *why) {
      if (ok)
        reason = why;
      ok = false;
    };
    const auto &argRegs = ci.intArgs;
    // An escaped address rsp+c lets other code reach the object at c and
    // above (reaching a lower object through it would be out-of-bounds
    // pointer arithmetic), so slots from c up are left in memory.
    auto escapeOff = [&](int64_t o, const char *why) {
      // Far outside any frame: an encoded address (rsp + key) that can be
      // decoded to any slot.
      int64_t off = o < -(int64_t(1) << 24) || o > (int64_t(1) << 24)
                        ? INT64_MIN
                        : o;
      escapeFloor = std::min(escapeFloor, off);
      escaped = why;
    };
    auto escape = [&](Lat l, const char *why) {
      if (l.kind == Lat::SP) {
        escapeOff(l.off, why);
      } else if (l.kind == Lat::SPSet) {
        for (int64_t o : l.offs)
          escapeOff(o, why);
      } else if (l.kind != Lat::NotSP) {
        fail(why);
      }
    };
    std::vector<std::pair<int64_t, unsigned>> spSetRanges;
    std::vector<std::pair<int64_t, int64_t>> deadTopSlots;
    auto access = [&](Operation *op, Value addr, Type t) {
      Lat l = get(addr);
      if (l.kind == Lat::Top || l.kind == Lat::Bottom) {
        static const bool debug = getenv("KRAFTWERK_PROMOTE_DEBUG") != nullptr;
        if (debug) {
          std::string at;
          llvm::raw_string_ostream os(at);
          op->getLoc().print(os);
          llvm::errs() << "promote: untracked stack access at " << at << " ("
                       << (l.kind == Lat::Top ? "Top" : "Bottom") << ")\n";
        }
        fail("access through an untracked stack address");
        return;
      }
      unsigned size = t.getIntOrFloatBitWidth() / 8;
      if (l.kind == Lat::SPSet) {
        // An access through a merged stack pointer stays in memory: keep
        // every possibly-addressed offset (and slots above the lowest one)
        // in memory so promotion never aliases it.
        escape(l, "access through merged stack address");
        for (int64_t o : l.offs)
          spSetRanges.push_back({o, size});
        return;
      }
      if (l.kind != Lat::SP)
        return;
      slots.try_emplace({l.off, size}, Slot{l.off, size});
    };
    fn.walk([&](Operation *op) {
      if (auto ld = dyn_cast<mach::LoadOp>(op)) {
        access(op, ld.getAddr(), ld.getType());
      } else if (auto st = dyn_cast<mach::StoreOp>(op)) {
        // A stack address parked in a stack slot that no remaining load
        // reads (forwarded above) does not escape.
        Lat dest = get(st.getAddr());
        Lat val = get(st.getValue());
        if (dest.kind == Lat::SP && (val.isSP() || val.kind == Lat::Top)) {
          int64_t lo = dest.off,
                  hi = dest.off +
                       st.getValue().getType().getIntOrFloatBitWidth() / 8;
          if (hi <= 0 && !storedValueObserved(st, lo, hi)) {
            if (val.kind == Lat::Top)
              deadTopSlots.push_back({lo, hi});
            else if (val.kind == Lat::SP)
              parked.push_back({lo, val.off});
            else
              for (int64_t o : val.offs)
                parked.push_back({lo, o});
            access(op, st.getAddr(), st.getValue().getType());
            return;
          }
          if (val.isSP()) {
            auto allEncoded = [&]() {
              auto isEnc = [](int64_t o) {
                return o < -(int64_t(1) << 24) || o > (int64_t(1) << 24);
              };
              if (val.kind == Lat::SP)
                return isEnc(val.off);
              for (int64_t o : val.offs)
                if (!isEnc(o))
                  return false;
              return true;
            };
            if (trackParked && hi - lo == arch->pointerBytes &&
                parkedPointerTracked(lo, allEncoded())) {
              // Private unless outside code can reach the slot (checked
              // against the final escape floor below).
              if (val.kind == Lat::SP)
                parked.push_back({lo, val.off});
              else
                for (int64_t o : val.offs)
                  parked.push_back({lo, o});
              access(op, st.getAddr(), st.getValue().getType());
              return;
            }
          }
        }
        static const bool debug = getenv("KRAFTWERK_PROMOTE_DEBUG") != nullptr;
        if (debug && get(st.getValue()).kind == Lat::Top) {
          std::string at;
          llvm::raw_string_ostream os(at);
          op->getLoc().print(os);
          llvm::errs() << "promote: untracked stack-derived value stored at "
                       << at << "\n";
        }
        if (debug && get(st.getValue()).kind == Lat::SP) {
          std::string at;
          llvm::raw_string_ostream os(at);
          op->getLoc().print(os);
          Lat d = get(st.getAddr());
          llvm::errs() << "promote: stack address rsp" << get(st.getValue()).off
                       << " stored at " << at << " to "
                       << (d.kind == Lat::SP ? "rsp" + std::to_string(d.off)
                                             : std::string("non-stack"))
                       << "\n";
        }
        escape(get(st.getValue()), "stack address stored to memory");
        access(op, st.getAddr(), st.getValue().getType());
      } else if (auto sc = dyn_cast<mach::SyscallOp>(op)) {
        // The kernel may read and write through pointer arguments.
        for (Value arg : sc.getArgs())
          escape(get(arg), "stack address passed to a system call");
      } else if (auto call = dyn_cast<mach::CallOp>(op)) {
        if (get(call.getArgs()[sp]).kind != Lat::SP)
          fail("rsp unknown at a call");
        for (unsigned r : argRegs)
          escape(get(call.getArgs()[r]), "stack address passed to a call");
      }
    });
    if (!ok)
      return false;
    // A parked stack address in a slot that escaped memory covers (a
    // callee reaches the object holding it) escapes itself.
    for (bool changed = true; changed;) {
      changed = false;
      for (auto [slot, value] : parked)
        if (slot + int64_t(arch->pointerBytes) > escapeFloor &&
            value < escapeFloor) {
          escapeFloor = value < -(int64_t(1) << 24) || value > (int64_t(1) << 24)
                            ? INT64_MIN
                            : value;
          escaped = "stack address stored to memory";
          changed = true;
        }
    }
    for (auto [lo, hi] : deadTopSlots)
      if (hi > escapeFloor) {
        fail("stack address stored to memory");
        return false;
      }
    markSaveSlots();
    static const bool debug = getenv("KRAFTWERK_PROMOTE_DEBUG") != nullptr;
    // Overlapping accesses form regions. A region whose widest access
    // covers all the others (an 8-byte half of a 16-byte slot, a field of
    // a qword) is promoted as one value of that width: narrower loads
    // extract from it and narrower stores insert into it. Other overlaps
    // (two misaligned qwords) stay in memory.
    for (auto it = slots.begin(); it != slots.end();) {
      int64_t lo = it->second.off, hi = it->second.end();
      auto last = std::next(it);
      while (last != slots.end() && last->second.off < hi) {
        hi = std::max(hi, last->second.end());
        ++last;
      }
      if (std::next(it) != last) {
        Slot *container = nullptr;
        for (auto jt = it; jt != last; ++jt)
          if (jt->second.off == lo && jt->second.end() == hi)
            container = &jt->second;
        if (!container || container->size > 16) {
          if (debug)
            llvm::errs() << "promote-slot " << fn.getSymName() << " rsp" << lo
                         << "+" << (hi - lo)
                         << ": overlapping accesses without a widest one\n";
          for (auto jt = it; jt != last; ++jt)
            jt->second.promote = false;
        } else {
          for (auto jt = it; jt != last; ++jt) {
            Slot &m = jt->second;
            if (&m == container)
              continue;
            m.parent = container;
            m.promote = false; // reached through the container
            if (m.nonSaveStore)
              container->saveOnly = false;
          }
        }
      }
      it = last;
    }
    // Slots must lie below the entry rsp (or in the Win64 home space), and
    // must not overlap any merged-SP access (even for save slots).
    for (auto &[key, a] : slots) {
      if (a.parent || !a.promote)
        continue;
      bool hitsMerged = false;
      for (auto [mo, ms] : spSetRanges)
        if (a.off < mo + int64_t(ms) && mo < a.end()) {
          hitsMerged = true;
          break;
        }
      if (hitsMerged || (a.end() > 0 && !homeSlot(a)) ||
          (a.end() > escapeFloor && !saveSlot(a))) {
        if (debug)
          llvm::errs() << "promote-slot " << fn.getSymName() << " rsp"
                       << a.off << "+" << a.size << ": "
                       << (a.end() > 0 ? "above the entry rsp"
                                       : "above an escaped address")
                       << "\n";
        a.promote = false;
      }
    }
    return true;
  }

  /// The promoted slot an access goes to: the access's own slot, or the
  /// widest access of its region (then `byteOff` is the offset into it).
  Slot *promotedSlot(Value addr, Type t, unsigned *byteOff = nullptr) {
    Lat l = get(addr);
    if (l.kind != Lat::SP)
      return nullptr;
    auto it = slots.find({l.off, t.getIntOrFloatBitWidth() / 8});
    if (it == slots.end())
      return nullptr;
    Slot *s = it->second.parent ? it->second.parent : &it->second;
    if (!s->promote)
      return nullptr;
    if (byteOff)
      *byteOff = unsigned(l.off - s->off);
    return s;
  }

  /// Bytes [off, off + width) of the slot value v.
  Value extract(OpBuilder &b, Location loc, Value v, unsigned off,
                Type t) {
    auto vt = cast<IntegerType>(v.getType());
    if (t == vt)
      return v;
    if (off)
      v = arith::ShRUIOp::create(
          b, loc, v,
          arith::ConstantOp::create(
              b, loc, IntegerAttr::get(vt, APInt(vt.getWidth(), off * 8))));
    return arith::TruncIOp::create(b, loc, t, v);
  }

  /// The slot value v with bytes [off, off + width(x)) replaced by x.
  Value insert(OpBuilder &b, Location loc, Value v, unsigned off, Value x) {
    auto vt = cast<IntegerType>(v.getType());
    unsigned w = cast<IntegerType>(x.getType()).getWidth();
    if (w == vt.getWidth())
      return x;
    Value wide = arith::ExtUIOp::create(b, loc, vt, x);
    if (off)
      wide = arith::ShLIOp::create(
          b, loc, wide,
          arith::ConstantOp::create(
              b, loc, IntegerAttr::get(vt, APInt(vt.getWidth(), off * 8))));
    APInt mask = ~(APInt::getLowBitsSet(vt.getWidth(), w) << (off * 8));
    Value kept = arith::AndIOp::create(
        b, loc, v, arith::ConstantOp::create(b, loc, IntegerAttr::get(vt, mask)));
    return arith::OrIOp::create(b, loc, kept, wide);
  }

  Value slotAddr(OpBuilder &b, Location loc, const Slot &s) {
    Value c = arith::ConstantIntOp::create(b, loc, s.off, 64);
    return arith::AddIOp::create(b, loc, entryRsp(), c);
  }
  Type slotType(const Slot &s) {
    return IntegerType::get(fn.getContext(), s.size * 8);
  }

  /// Callee-saved GPRs of the convention (none without one).
  bool calleeSaved(unsigned r) const { return ci.calleeSavedGPR(r); }

  /// A register save slot (push rbx, mov [rsp+8], rsi, stp x29, x30, ...):
  /// 8 bytes, and every store to it writes the entry value of a
  /// callee-saved register or of the link register (the return address).
  /// Compiled code keeps such saves outside every object, and a callee
  /// that wrote them through an escaped pointer would break the convention
  /// itself, so they are not reachable through escaped addresses.
  bool saveSlot(const Slot &s) const { return s.size == 8 && s.saveOnly; }

  void markSaveSlots() {
    DenseSet<std::pair<int64_t, unsigned>> stored;
    fn.walk([&](mach::StoreOp st) {
      Lat l = get(st.getAddr());
      if (l.kind != Lat::SP)
        return;
      unsigned size = st.getValue().getType().getIntOrFloatBitWidth() / 8;
      auto it = slots.find({l.off, size});
      if (it == slots.end())
        return;
      stored.insert({l.off, size});
      auto arg = dyn_cast<BlockArgument>(st.getValue());
      bool save = arg && arg.getOwner() == &fn.getBody().front() &&
                  arg.getArgNumber() < arch->numGPRs &&
                  (calleeSaved(arg.getArgNumber()) ||
                   (opts.convention != Convention::None &&
                    arch->linkReg == arg.getArgNumber()));
      if (!save) {
        if (auto sl = st.getValue().getDefiningOp<mach::SliceOp>();
            sl && sl.getOffset() == 0 && size == 8) {
          auto sarg = dyn_cast<BlockArgument>(sl.getOperand());
          if (sarg && sarg.getOwner() == &fn.getBody().front() &&
              sarg.getArgNumber() < ci.calleeSavedLow64.size() &&
              ci.calleeSavedLow64.test(sarg.getArgNumber()))
            save = true;
        }
      }
      if (!save) {
        it->second.saveOnly = false;
        it->second.nonSaveStore = true;
      }
    });
    for (auto &[key, slot] : slots)
      if (!stored.contains(key))
        slot.saveOnly = false; // only read: not a save
  }

  /// Win64: the 32 bytes above the return address are the callee's home
  /// space, scratch it owns (argument spills). They start out holding
  /// whatever the caller left there and are dead once the function returns.
  bool homeSlot(const Slot &s) const {
    int64_t ret = arch->callPushBytes;
    return ci.homeSpace && s.off >= ret &&
           s.end() <= ret + int64_t(ci.homeSpace);
  }

  int64_t argArea() const {
    return int64_t(arch->callPushBytes) + ci.homeSpace +
           int64_t(opts.stackArgBytes);
  }

  /// How an op that hands control to other code sees promoted slots.
  enum class Seen { No, Reads, ReadsWrites, Clobbers };
  Seen seenBy(Operation &op, const Slot &s) {
    if (auto call = dyn_cast<mach::CallOp>(op)) {
      // The callee reads its return address and stack arguments; it may
      // write the return address slot and the Win64 home space (compiled
      // callers never read their outgoing argument area after a call). Its
      // own frame overwrites everything below.
      int64_t at = get(call.getArgs()[sp]).off;
      if (s.end() <= at)
        return Seen::Clobbers;
      if (s.off < at + int64_t(arch->callPushBytes + ci.homeSpace))
        return Seen::ReadsWrites;
      // A register save slot is never an outgoing stack argument.
      return s.off < at + argArea() && !saveSlot(s) ? Seen::Reads : Seen::No;
    }
    if (auto jmp = dyn_cast<mach::JumpIndirectOp>(op)) {
      // Without a convention the target may read anything. With one it is
      // a tail call or code of this function, which sees the live stack
      // (and on SysV the 128-byte red zone below it). A jump to a constant
      // address or through a pointer at a fixed address (PLT/GOT, import
      // thunks) is a tail call, so the red zone is dead; jump tables have
      // an index.
      Lat l = get(jmp.getState()[sp]);
      if (opts.convention == Convention::None || l.kind != Lat::SP)
        return Seen::Reads;
      Value t = jmp.getTarget();
      auto ld = t.getDefiningOp<mach::LoadOp>();
      bool tailCall = matchPattern(t, m_Constant()) ||
                      (ld && matchPattern(ld.getAddr(), m_Constant()));
      int64_t redZone = tailCall ? 0 : int64_t(ci.redZone);
      return s.end() > l.off - redZone ? Seen::Reads : Seen::No;
    }
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      // Memory below the returned rsp is dead, and so is the home space
      // after a normal return (the caller does not read it back).
      Lat l = get(ret.getOperand(sp));
      if (l.kind == Lat::SP && l.off == int64_t(arch->callPushBytes) &&
          homeSlot(s))
        return Seen::No;
      return l.kind != Lat::SP || s.end() > l.off ? Seen::Reads : Seen::No;
    }
    return Seen::No;
  }

  /// Backward dataflow: a store to a promoted slot is kept only if some op
  /// that hands control elsewhere can read it before the slot is stored
  /// again (or overwritten by a callee's frame).
  DenseSet<Operation *> neededStores() {
    unsigned n = promoted.size();
    DenseMap<Block *, llvm::BitVector> in;
    for (Block &b : fn.getBody())
      in[&b] = llvm::BitVector(n);
    DenseSet<Operation *> needed;
    bool changed = true;
    while (changed) {
      changed = false;
      for (Block &b : llvm::reverse(fn.getBody())) {
        llvm::BitVector live(n);
        for (Block *succ : b.getSuccessors())
          live |= in[succ];
        for (Operation &op : llvm::reverse(b)) {
          if (auto st = dyn_cast<mach::StoreOp>(op)) {
            if (Slot *s = promotedSlot(st.getAddr(), st.getValue().getType())) {
              if (live[s->index])
                needed.insert(&op);
              // Only a store of the whole slot ends its liveness.
              if (st.getValue().getType() == slotType(*s))
                live.reset(s->index);
            }
            continue;
          }
          if (!isa<mach::CallOp, mach::JumpIndirectOp, func::ReturnOp>(op))
            continue;
          for (Slot *s : promoted)
            switch (seenBy(op, *s)) {
            case Seen::No:
              break;
            case Seen::Clobbers:
              live.reset(s->index);
              break;
            case Seen::Reads:
            case Seen::ReadsWrites:
              live.set(s->index);
              break;
            }
        }
        if (live != in[&b]) {
          in[&b] = live;
          changed = true;
        }
      }
    }
    return needed;
  }

  /// The memory state `mem` is equal to, ignoring stores to promoted slots:
  /// follows such stores and block arguments whose incoming states all
  /// reduce to the same state.
  Value peelMem(Value mem, DenseMap<Value, Value> &memo) {
    auto it = memo.find(mem);
    if (it != memo.end())
      return it->second ? it->second : mem; // null: in progress (a cycle)
    memo[mem] = Value();
    Value result = mem;
    if (auto st = mem.getDefiningOp<mach::StoreOp>()) {
      if (promotedSlot(st.getAddr(), st.getValue().getType()))
        result = peelMem(st.getMem(), memo);
    } else if (auto arg = dyn_cast<BlockArgument>(mem)) {
      Block *block = arg.getOwner();
      Value common;
      bool ok = !block->isEntryBlock() && !block->hasNoPredecessors();
      for (auto pit = block->pred_begin(); ok && pit != block->pred_end();
           ++pit) {
        auto br = dyn_cast<BranchOpInterface>((*pit)->getTerminator());
        Value in = br ? br.getSuccessorOperands(pit.getSuccessorIndex())
                            [arg.getArgNumber()]
                      : Value();
        if (!in) {
          ok = false;
          break;
        }
        Value p = peelMem(in, memo);
        if (p == mem) // the block's own back edge
          continue;
        if (common && p != common)
          ok = false;
        common = p;
      }
      if (ok && common)
        result = common;
    }
    memo[mem] = result;
    return result;
  }

  /// A load not from a promoted slot cannot see stores to promoted slots
  /// (they are private and do not overlap other accesses). If an identical
  /// load reads a memory state that is equal up to such stores and
  /// dominates it, reuse that load.
  void forwardLoadsPastSlotStores() {
    DominanceInfo dom(fn);
    DenseMap<Value, Value> memo;
    SmallVector<mach::LoadOp> loads;
    fn.walk([&](mach::LoadOp ld) { loads.push_back(ld); });
    for (mach::LoadOp ld : loads) {
      if (promotedSlot(ld.getAddr(), ld.getType()))
        continue;
      Value mem = peelMem(ld.getMem(), memo);
      for (Operation *user : ld.getAddr().getUsers()) {
        auto other = dyn_cast<mach::LoadOp>(user);
        if (other && other != ld && other.getAddr() == ld.getAddr() &&
            other.getType() == ld.getType() &&
            dom.properlyDominates(other.getOperation(), ld) &&
            peelMem(other.getMem(), memo) == mem) {
          ld.getResult().replaceAllUsesWith(other.getResult());
          ld.erase();
          break;
        }
      }
    }
  }

  void rewrite() {
    forwardLoadsPastSlotStores();
    DenseSet<Operation *> keep = neededStores();
    // Block arguments for the slots in every non-entry block.
    for (Block &block : fn.getBody())
      if (!block.isEntryBlock())
        for (Slot *s : promoted)
          block.addArgument(slotType(*s), fn.getLoc());

    for (Block &block : fn.getBody()) {
      SmallVector<Value> cur(promoted.size());
      if (block.isEntryBlock()) {
        OpBuilder b = OpBuilder::atBlockBegin(&block);
        for (Slot *s : promoted)
          cur[s->index] = mach::LoadOp::create(
              b, fn.getLoc(), slotType(*s), fn.getArgument(arch->memIdx),
              slotAddr(b, fn.getLoc(), *s));
      } else {
        unsigned base = block.getNumArguments() - promoted.size();
        for (Slot *s : promoted)
          cur[s->index] = block.getArgument(base + s->index);
      }

      for (Operation &op : llvm::make_early_inc_range(block)) {
        if (auto ld = dyn_cast<mach::LoadOp>(op)) {
          unsigned off = 0;
          if (Slot *s = promotedSlot(ld.getAddr(), ld.getType(), &off)) {
            OpBuilder b(ld);
            ld.getResult().replaceAllUsesWith(
                extract(b, ld.getLoc(), cur[s->index], off, ld.getType()));
            ld.erase();
          }
        } else if (auto st = dyn_cast<mach::StoreOp>(op)) {
          unsigned off = 0;
          if (Slot *s = promotedSlot(st.getAddr(), st.getValue().getType(),
                                     &off)) {
            OpBuilder b(st);
            cur[s->index] =
                insert(b, st.getLoc(), cur[s->index], off, st.getValue());
            if (!keep.contains(&op)) {
              st.getResult().replaceAllUsesWith(st.getMem());
              st.erase();
            }
          }
        } else if (auto call = dyn_cast<mach::CallOp>(op)) {
          OpBuilder b(fn.getContext());
          b.setInsertionPointAfter(call);
          Value mem = call.getResults().back();
          for (Slot *s : promoted)
            switch (seenBy(op, *s)) {
            case Seen::ReadsWrites:
              cur[s->index] = mach::LoadOp::create(
                  b, call.getLoc(), slotType(*s), mem,
                  slotAddr(b, call.getLoc(), *s));
              break;
            case Seen::Clobbers:
              cur[s->index] =
                  mach::UndefOp::create(b, call.getLoc(), slotType(*s));
              break;
            default:
              break;
            }
        } else if (auto br = dyn_cast<BranchOpInterface>(op)) {
          for (unsigned i = 0, e = op.getNumSuccessors(); i < e; ++i)
            br.getSuccessorOperands(i).append(cur);
        }
      }
    }
  }
};

struct PromoteStackPass
    : PassWrapper<PromoteStackPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PromoteStackPass)

  PromoteStackPass() = default;
  PromoteStackPass(const PromoteStackPass &other)
      : PassWrapper(other), onResult(other.onResult),
        proveStackOffset(other.proveStackOffset),
        entryAlign(other.entryAlign), entryBias(other.entryBias),
        callPops(other.callPops) {}
  explicit PromoteStackPass(const PromoteStackOptions &o) {
    convention = common::conventionName(o.convention).str();
    stackArgBytes = o.stackArgBytes;
    onResult = o.onResult;
    proveStackOffset = o.proveStackOffset;
    entryAlign = o.entryAlign;
    entryBias = o.entryBias;
    callPops = o.callPops;
  }

  std::function<void(StringRef, StringRef, unsigned)> onResult;
  decltype(PromoteStackOptions::proveStackOffset) proveStackOffset;
  unsigned entryAlign = 0;
  int64_t entryBias = 0;
  std::function<unsigned(mlir::Value)> callPops;

  StringRef getArgument() const override { return "x86-promote-stack"; }
  StringRef getDescription() const override {
    return "Promote the private stack frame of lifted x86 functions to SSA";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect, mach::MachDialect>();
  }

  Option<std::string> convention{
      *this, "convention",
      llvm::cl::desc("assumption about calls: none, sysv, win64 or aapcs64"),
      llvm::cl::init("none")};
  Option<unsigned> stackArgBytes{
      *this, "stack-arg-bytes",
      llvm::cl::desc("stack argument bytes a callee may access"),
      llvm::cl::init(64)};

  void runOnOperation() override {
    auto conv = common::parseConvention(convention);
    if (!conv) {
      getOperation().emitError("unknown convention '") << convention << "'";
      return signalPassFailure();
    }
    unsigned align = entryAlign;
    int64_t bias = entryBias;
    if (!align && *conv == Convention::AAPCS64) {
      align = 16;
      bias = 0;
    }
    PromoteStackOptions o{*conv, stackArgBytes, onResult,
                          align, bias,          callPops,
                          proveStackOffset};
    Promoter(getOperation(), o).run();
  }
};

} // namespace

std::unique_ptr<Pass>
kraftwerk::x86::createPromoteStackPass(const PromoteStackOptions &options) {
  return std::make_unique<PromoteStackPass>(options);
}

void kraftwerk::x86::addPromoteStackPipeline(OpPassManager &pm,
                                         const PromoteStackOptions &options) {
  for (int round = 0; round < 2; ++round) {
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addNestedPass<func::FuncOp>(createPromoteStackPass(options));
  }
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
}

void kraftwerk::x86::addAbiPipeline(OpPassManager &pm,
                                const PromoteStackOptions &options) {
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  pm.addNestedPass<func::FuncOp>(createPruneStatePass(options.convention));
  addPromoteStackPipeline(pm, options);
  // Tail calls through function tables show once the stack is promoted
  // (Arm reloads lr from the frame); the new calls get the convention too.
  pm.addNestedPass<func::FuncOp>(createTailCallsPass());
  pm.addNestedPass<func::FuncOp>(createPruneStatePass(options.convention));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
}

void kraftwerk::x86::registerX86Passes() {
  PassRegistration<PromoteStackPass>();
  registerPruneStatePass();
}
