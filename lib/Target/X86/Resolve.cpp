//===- Resolve.cpp - Iterative control-flow resolution --------------------===//
//
// liftFunctionResolved repeats: lift (with what is known so far), simplify
// a copy (canonicalize/CSE without region simplification, so blocks keep
// their identity and address; read-only image loads; stack promotion), then
// look at the reachable code:
//
// - a conditional branch the simplifier turned into an unconditional one
//   has a constant condition: the next lift decodes only the taken side
//   (the other becomes a stub that continues at its address, so the lift
//   stays exact; a decision whose stub is reachable again is revoked);
// - a mach.jump_indirect whose target is constant gets that target;
// - a jump table: target = K + ext(load(C + idx * s)) or load(C + idx * s),
//   with the index range bounded by dominating comparisons (ConstantRange
//   over arith, refined on the branch edges) and the table in a read-only
//   segment, gets every executable entry.
//
// The lifter turns known targets into cf.switch with a mach.jump_indirect
// default, so incomplete or over-approximated target sets are never wrong.
// Iteration stops when nothing new is learnt.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/Resolve.h"
#include "kraftwerk/Target/X86/ImageMemory.h"
#include "kraftwerk/Target/AArch64/Lifter.h"
#ifdef KRAFTWERK_HAVE_ARM
#include "kraftwerk/Target/ARM/Lifter.h"
#endif
#include "kraftwerk/Conversion/Passes.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/SetVector.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"

#include <chrono>
#include <set>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;
using llvm::ConstantRange;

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

/// The offsets from the entry stack pointer that `v` can be (adds and
/// subtractions of constants, merges through block arguments); nullopt if
/// it is not such an address.
std::optional<std::set<int64_t>> stackOffsets(Value v, unsigned spIdx,
                                              llvm::DenseSet<Value> &seen) {
  int64_t off = 0;
  for (unsigned depth = 0; depth < 64; ++depth) {
    APInt k;
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      if (matchPattern(add.getRhs(), m_ConstantInt(&k)))
        v = add.getLhs();
      else if (matchPattern(add.getLhs(), m_ConstantInt(&k)))
        v = add.getRhs();
      else
        return std::nullopt;
      off += k.getSExtValue();
      continue;
    }
    if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
      if (!matchPattern(sub.getRhs(), m_ConstantInt(&k)))
        return std::nullopt;
      off -= k.getSExtValue();
      v = sub.getLhs();
      continue;
    }
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg)
      return std::nullopt;
    Block *blk = arg.getOwner();
    if (blk->isEntryBlock()) {
      if (arg.getArgNumber() != spIdx)
        return std::nullopt;
      return std::set<int64_t>{off};
    }
    if (!seen.insert(v).second)
      return std::set<int64_t>{}; // a cycle adds no other offset
    if (blk->hasNoPredecessors())
      return std::nullopt;
    std::set<int64_t> out;
    for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
      auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
      if (!br)
        return std::nullopt;
      Value in = br.getSuccessorOperands(it.getSuccessorIndex())[arg.getArgNumber()];
      if (!in)
        return std::nullopt;
      auto sub = stackOffsets(in, spIdx, seen);
      if (!sub)
        return std::nullopt;
      for (int64_t o : *sub)
        out.insert(o + off);
    }
    return out;
  }
  return std::nullopt;
}

/// Does `v` depend on what a call (or a system call) produced?
bool dependsOnCall(Value v) {
  llvm::DenseSet<Value> seen;
  SmallVector<Value> work{v};
  while (!work.empty()) {
    Value x = work.pop_back_val();
    if (!seen.insert(x).second || seen.size() > 2000)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(x)) {
      Block *blk = arg.getOwner();
      if (blk->isEntryBlock())
        continue;
      for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it)
        if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator()))
          if (Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                             [arg.getArgNumber()])
            work.push_back(in);
      continue;
    }
    Operation *d = x.getDefiningOp();
    if (!d)
      continue;
    if (isa<mach::CallOp, mach::SyscallOp>(d))
      return true;
    for (Value o : d->getOperands())
      work.push_back(o);
  }
  return false;
}

/// A return (not a jump through `ret`): it pops the caller's return address
/// from the untouched slot at the entry stack pointer, or, where the stack
/// pointer is not known (after a call in an exact lift), may do so. A
/// computed target, a slot at another stack offset or a table entry is a
/// jump.
bool popsCallerSlot(Value target, unsigned spIdx) {
  if (auto ext = target.getDefiningOp<arith::ExtUIOp>()) // 32-bit
    target = ext.getIn();
  auto ld = target.getDefiningOp<mach::LoadOp>();
  if (!ld)
    return false;
  llvm::DenseSet<Value> seen;
  if (auto offs = stackOffsets(ld.getAddr(), spIdx, seen))
    return *offs == std::set<int64_t>{0};
  return dependsOnCall(ld.getAddr());
}

std::optional<int64_t> constOf(Value v) {
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c)) && c.getBitWidth() <= 64)
    return c.getSExtValue();
  return std::nullopt;
}

llvm::CmpInst::Predicate toLLVM(arith::CmpIPredicate p) {
  using P = arith::CmpIPredicate;
  using L = llvm::CmpInst;
  switch (p) {
  case P::eq: return L::ICMP_EQ;
  case P::ne: return L::ICMP_NE;
  case P::slt: return L::ICMP_SLT;
  case P::sle: return L::ICMP_SLE;
  case P::sgt: return L::ICMP_SGT;
  case P::sge: return L::ICMP_SGE;
  case P::ult: return L::ICMP_ULT;
  case P::ule: return L::ICMP_ULE;
  case P::ugt: return L::ICMP_UGT;
  case P::uge: return L::ICMP_UGE;
  }
  llvm_unreachable("predicate");
}

/// The single constant `v` has on every path: a constant, or block
/// arguments/selects through which only that constant flows (a register
/// holding the image base across loops).
std::optional<int64_t> uniqueConstant(Value v) {
  if (auto k = constOf(v))
    return k;
  std::optional<int64_t> found;
  llvm::DenseSet<Value> seen;
  SmallVector<Value> work{v};
  while (!work.empty()) {
    Value x = work.pop_back_val();
    if (auto k = constOf(x)) {
      if (found && *found != *k)
        return std::nullopt;
      found = k;
      continue;
    }
    if (!seen.insert(x).second)
      continue;
    if (seen.size() > 20000)
      return std::nullopt;
    if (auto sel = x.getDefiningOp<arith::SelectOp>()) {
      work.push_back(sel.getTrueValue());
      work.push_back(sel.getFalseValue());
      continue;
    }
    auto arg = dyn_cast<BlockArgument>(x);
    if (!arg || arg.getOwner()->isEntryBlock())
      return std::nullopt;
    Block *blk = arg.getOwner();
    for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
      auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
      if (!br)
        return std::nullopt;
      Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                     [arg.getArgNumber()];
      if (!in)
        return std::nullopt;
      work.push_back(in);
    }
  }
  return found;
}

/// addr = C + sum(scale * value) for the affine parts of an address.
struct Affine {
  int64_t c = 0;
  SmallVector<std::pair<Value, int64_t>> terms;
};
bool decompose(Value v, int64_t scale, Affine &out, unsigned depth = 0);

/// Unsigned ranges of integer values, refined by the conditions of the
/// branch edges that lead to the point of use.
class RangeAnalysis {
public:
  RangeAnalysis(func::FuncOp fn, const BinaryImage &image)
      : dom(fn), image(image) {}

  ConstantRange rangeAt(Value v, Block *at, unsigned depth = 0) {
    unsigned w = v.getType().getIntOrFloatBitWidth();
    if (depth > 24)
      return ConstantRange::getFull(w);
    // Memoized: without it, merges of merges (and table loads feeding
    // tables) are re-evaluated once per path, exponentially. Every result
    // is an over-approximation (also those cut short by the depth limit or
    // a cycle), so reusing one is sound.
    auto key = std::make_pair(v, at);
    auto it = memo.find(key);
    if (it != memo.end())
      return it->second;
    ConstantRange r = refine(structural(v, at, depth), v, at);
    memo.try_emplace(key, r);
    return r;
  }

private:
  DominanceInfo dom;
  const BinaryImage &image;
  llvm::DenseSet<Value> active; // block arguments being evaluated
  llvm::DenseMap<std::pair<Value, Block *>, ConstantRange> memo;
  llvm::DenseMap<Value, ChainWrites> writesMemo;

  /// Conditions on the single-predecessor edges from `at` up the chain.
  ConstantRange refine(ConstantRange r, Value v, Block *at) {
    Block *blk = at;
    for (unsigned steps = 0; blk && steps < 32; ++steps) {
      Block *pred = blk->getSinglePredecessor();
      if (!pred)
        break;
      if (auto br = dyn_cast<cf::CondBranchOp>(pred->getTerminator()))
        if (br.getTrueDest() != br.getFalseDest())
          r = r.intersectWith(
              edgeRegion(br.getCondition(), v, br.getTrueDest() == blk, r));
      blk = pred;
    }
    return r;
  }

  /// Values of `v` allowed on the edge where `cond` is `taken`, given that
  /// `v` is already known to lie in `cur`.
  ConstantRange edgeRegion(Value cond, Value v, bool taken,
                           const ConstantRange &cur) {
    unsigned w = cur.getBitWidth();
    auto full = ConstantRange::getFull(w);
    // not(c) is xori(c, true).
    if (auto x = cond.getDefiningOp<arith::XOrIOp>())
      if (auto k = constOf(x.getRhs()); k && (*k & 1))
        return edgeRegion(x.getLhs(), v, !taken, cur);
    auto cmp = cond.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return full;
    auto pred = toLLVM(cmp.getPredicate());
    Value side = cmp.getLhs(), other = cmp.getRhs();
    if (!constOf(other)) {
      std::swap(side, other);
      pred = llvm::CmpInst::getSwappedPredicate(pred);
    }
    auto k = constOf(other);
    if (!k)
      return full;
    // The compared value is v, or its low bits (cmp ebp, 6 bounds rbp when
    // its upper bits are known to be zero).
    unsigned sw = side.getType().getIntOrFloatBitWidth();
    bool lowBits = false;
    if (side != v) {
      Value in;
      if (auto sl = side.getDefiningOp<mach::SliceOp>(); sl && sl.getOffset() == 0)
        in = sl.getInput();
      else if (auto tr = side.getDefiningOp<arith::TruncIOp>())
        in = tr.getIn();
      if (in != v || cur.getUnsignedMax().getActiveBits() > sw)
        return full;
      lowBits = true;
    }
    if (!taken)
      pred = llvm::CmpInst::getInversePredicate(pred);
    ConstantRange r = ConstantRange::makeAllowedICmpRegion(
        pred, ConstantRange(APInt(sw, uint64_t(*k), /*isSigned=*/true)));
    return lowBits ? r.zeroExtend(w) : r;
  }

  ConstantRange structural(Value v, Block *at, unsigned depth) {
    unsigned w = v.getType().getIntOrFloatBitWidth();
    auto full = ConstantRange::getFull(w);
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return ConstantRange(c);
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Block *blk = arg.getOwner();
      if (blk->isEntryBlock() || !active.insert(v).second)
        return full;
      ConstantRange u = ConstantRange::getEmpty(w);
      for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
        auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
        Value in = br ? br.getSuccessorOperands(it.getSuccessorIndex())
                            [arg.getArgNumber()]
                      : Value();
        if (!in) {
          u = full;
          break;
        }
        ConstantRange r = rangeAt(in, *it, depth + 1);
        if (auto cbr = dyn_cast<cf::CondBranchOp>((*it)->getTerminator()))
          if (cbr.getTrueDest() != cbr.getFalseDest())
            r = r.intersectWith(edgeRegion(cbr.getCondition(), in,
                                           cbr.getTrueDest() == blk, r));
        u = u.unionWith(r);
      }
      active.erase(v);
      return u;
    }
    Operation *op = v.getDefiningOp();
    auto sub = [&](Value x) { return rangeAt(x, at, depth + 1); };
    if (auto e = dyn_cast<arith::ExtUIOp>(op))
      return sub(e.getIn()).zeroExtend(w);
    if (auto e = dyn_cast<arith::ExtSIOp>(op))
      return sub(e.getIn()).signExtend(w);
    if (auto t = dyn_cast<arith::TruncIOp>(op))
      return sub(t.getIn()).truncate(w);
    // A load from a read-only table at a bounded index: the values there
    // (two-level jump tables index a byte table first).
    if (auto ld = dyn_cast<mach::LoadOp>(op))
      return tableLoadRange(ld, at, depth, w);
    // A value inserted into zero (xor edx, edx; seta dl).
    if (auto ins = dyn_cast<mach::InsertOp>(op)) {
      APInt d;
      if (matchPattern(ins.getDest(), m_ConstantInt(&d)) && d.isZero())
        return sub(ins.getValue())
            .zeroExtend(w)
            .shl(ConstantRange(APInt(w, ins.getOffset())));
      return full;
    }
    if (auto s = dyn_cast<mach::SliceOp>(op)) {
      ConstantRange in = sub(s.getInput());
      if (s.getOffset() == 0)
        return in.truncate(w);
      return full;
    }
    if (auto a = dyn_cast<arith::AddIOp>(op))
      return sub(a.getLhs()).add(sub(a.getRhs()));
    if (auto a = dyn_cast<arith::SubIOp>(op))
      return sub(a.getLhs()).sub(sub(a.getRhs()));
    if (auto a = dyn_cast<arith::MulIOp>(op))
      return sub(a.getLhs()).multiply(sub(a.getRhs()));
    if (auto a = dyn_cast<arith::AndIOp>(op))
      return sub(a.getLhs()).binaryAnd(sub(a.getRhs()));
    if (auto a = dyn_cast<arith::ShLIOp>(op))
      return sub(a.getLhs()).shl(sub(a.getRhs()));
    if (auto a = dyn_cast<arith::ShRUIOp>(op))
      return sub(a.getLhs()).lshr(sub(a.getRhs()));
    if (auto a = dyn_cast<arith::SelectOp>(op))
      return sub(a.getTrueValue()).unionWith(sub(a.getFalseValue()));
    if (auto a = dyn_cast<arith::MinUIOp>(op))
      return sub(a.getLhs()).umin(sub(a.getRhs()));
    return full;
  }

  ConstantRange tableLoadRange(mach::LoadOp ld, Block *at, unsigned depth,
                               unsigned w) {
    auto full = ConstantRange::getFull(w);
    Affine a;
    if (!decompose(ld.getAddr(), 1, a) || a.terms.size() != 1 ||
        a.terms[0].second <= 0)
      return full;
    ConstantRange r = rangeAt(a.terms[0].first, at, depth + 1);
    if (r.isFullSet() || r.isWrappedSet() || r.isEmptySet() ||
        (r.getUnsignedMax() - r.getUnsignedMin()).ugt(4096))
      return full;
    ConstantRange out = ConstantRange::getEmpty(w);
    const ChainWrites *writes = nullptr;
    for (uint64_t i = r.getUnsignedMin().getZExtValue();
         i <= r.getUnsignedMax().getZExtValue(); ++i) {
      uint64_t addr = uint64_t(a.c) + i * uint64_t(a.terms[0].second);
      ArrayRef<uint8_t> bytes = image.readOnlyBytes(addr, w / 8);
      if (bytes.empty() && image.isSnapshot()) {
        if (!writes) {
          auto [it, ins] = writesMemo.try_emplace(ld.getMem());
          if (ins)
            it->second = writesOn(ld.getMem());
          writes = &it->second;
        }
        bytes = imageBytes(image, writes, addr, w / 8);
      }
      if (bytes.empty())
        return full;
      APInt v(w, 0);
      for (unsigned b = 0; b < w / 8; ++b)
        v.insertBits(APInt(8, bytes[b]), 8 * b);
      out = out.unionWith(ConstantRange(v));
    }
    return out;
  }
};

bool decompose(Value v, int64_t scale, Affine &out, unsigned depth) {
  if (depth > 16)
    return false;
  if (auto k = uniqueConstant(v)) {
    out.c += scale * *k;
    return true;
  }
  if (auto a = v.getDefiningOp<arith::AddIOp>())
    return decompose(a.getLhs(), scale, out, depth + 1) &&
           decompose(a.getRhs(), scale, out, depth + 1);
  if (auto a = v.getDefiningOp<arith::SubIOp>())
    return decompose(a.getLhs(), scale, out, depth + 1) &&
           decompose(a.getRhs(), -scale, out, depth + 1);
  if (auto m = v.getDefiningOp<arith::MulIOp>()) {
    if (auto k = constOf(m.getRhs()))
      return decompose(m.getLhs(), scale * *k, out, depth + 1);
    if (auto k = constOf(m.getLhs()))
      return decompose(m.getRhs(), scale * *k, out, depth + 1);
  }
  if (auto s = v.getDefiningOp<arith::ShLIOp>())
    if (auto k = constOf(s.getRhs()); k && *k >= 0 && *k < 32)
      return decompose(s.getLhs(), scale << *k, out, depth + 1);
  out.terms.push_back({v, scale});
  return true;
}


/// The exact set of values a value can have, when it is computed from
/// constants and read-only memory only: block arguments are the union of
/// what their predecessors pass (iterated to a fixed point, so a
/// flattened dispatcher's state loop is fine as long as the states are
/// finitely many), arithmetic is evaluated per combination, and loads read
/// the image at each possible address. Anything else (an entry value, a
/// call result, writable memory, too many values) gives no set, so a set is
/// always complete: a jump whose targets come out of it needs no fallback.
class ValueSets {
public:
  ValueSets(const BinaryImage &image, unsigned maxValues = 256,
            bool partial = false)
      : image(image), maxValues(maxValues), partial(partial) {}
  /// Partial mode: values that cannot be followed (entry values, call
  /// results, writable memory) contribute nothing instead of failing, so
  /// the set holds what the computable paths give (not complete).

  /// The stack pointer's state index: loads from entry sp + c then take the
  /// values stored there (stackSources).
  void setStackPointer(unsigned idx) { spIdx = int(idx); }
  /// The set of `v` relied on forwarding a stack load past stores through
  /// pointers not derived from sp (assumed not to hit the slot): good for
  /// targets, not for a complete set.
  bool isApprox(Value v) const { return approxKnown.count(v); }

  std::optional<std::vector<APInt>> of(Value v) {
    if (failedOnce.count(v))
      return std::nullopt;
    if (auto it = known.find(v); it != known.end())
      return it->second;
    // The slice: every value the result depends on (values with a known
    // set from an earlier query are leaves).
    llvm::SetVector<Value> slice;
    SmallVector<Value> work{v};
    parent.clear();
    auto push = [&](Value y, Value from) {
      parent.try_emplace(y, from);
      work.push_back(y);
    };
    current = v;
    while (!work.empty()) {
      Value x = work.pop_back_val();
      if (!slice.insert(x))
        continue;
      at = x;
      if (slice.size() > 200000 || failedOnce.count(x))
        return fail(v);
      if (known.count(x))
        continue;
      if (auto arg = dyn_cast<BlockArgument>(x)) {
        Block *blk = arg.getOwner();
        if (blk->isEntryBlock()) {
          if (x.getType().isInteger(1)) {
            boolLeaf.insert(x);
            continue;
          }
          if (partial) {
            unknownLeaf.insert(x);
            continue;
          }
          failedOnce.insert(x);
          return fail(v, "entry value");
        }
        for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
          auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
          if (!br)
            return fail(v, "non-branch predecessor");
          Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                         [arg.getArgNumber()];
          if (!in)
            return fail(v);
          push(in, x);
        }
        continue;
      }
      Operation *op = x.getDefiningOp();
      if (!supported(op)) {
        if (x.getType().isInteger(1)) {
          boolLeaf.insert(x);
          continue;
        }
        if (partial) {
          unknownLeaf.insert(x);
          continue;
        }
        failedOnce.insert(x);
        std::string why = op ? op->getName().getStringRef().str() : "?";
        if (auto call = dyn_cast_or_null<mach::CallOp>(op)) {
          std::string callee = "?";
          if (auto k = constOf(call.getTarget()))
            callee = "0x" + llvm::utohexstr(uint64_t(*k));
          else if (auto ld = call.getTarget().getDefiningOp<mach::LoadOp>())
            callee = "load";
          why += " result " +
                 std::to_string(cast<OpResult>(x).getResultNumber()) +
                 " callee " + callee;
        }
        return fail(v, why);
      }
      if (auto ld = dyn_cast<mach::LoadOp>(op)) {
        // A stack slot: the values stored there.
        bool assumed = false;
        if (auto srcs = stackSources(ld, assumed)) {
          stackSrc[x] = *srcs;
          if (assumed)
            approxLoads.insert(x);
          for (Value src : *srcs)
            push(src, x);
          continue;
        }
        push(ld.getAddr(), x); // not the memory token
        continue;
      }
      // A select is the union of its two values whatever the condition
      // (`cinc w8, w8, eq` on an argument picks one of two table entries).
      if (auto sel = dyn_cast<arith::SelectOp>(op)) {
        push(sel.getTrueValue(), x);
        push(sel.getFalseValue(), x);
        continue;
      }
      // An i1 comparison over runtime values (e.g. AArch64 `cset` feeding a
      // branchless 2-entry table index) has the exact domain {0, 1}. Keep
      // exact operand evaluation when its operands are statically computable.
      if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
        if (!operandsComputable(cmp.getLhs()) ||
            !operandsComputable(cmp.getRhs())) {
          boolLeaf.insert(x);
          continue;
        }
      }
      // Single- or two-bit constant masks (`x & K` with popcount(K) <= 2, e.g.
      // `& 1`, `& 0x80`, `& 3`) and sign-bit extractions (`x >>> (w-1)`,
      // `x >>s (w-1)`) over runtime values have exact small finite domains
      // (used for branchless 2-way / 4-way table dispatches).
      if (auto an = dyn_cast<arith::AndIOp>(op)) {
        APInt mask;
        Value other;
        if (matchPattern(an.getRhs(), m_ConstantInt(&mask)))
          other = an.getLhs();
        else if (matchPattern(an.getLhs(), m_ConstantInt(&mask)))
          other = an.getRhs();
        if (other && mask.popcount() <= 2 && !operandsComputable(other)) {
          maskLeaf[x] = mask;
          continue;
        }
      }
      if (auto sh = dyn_cast<arith::ShRUIOp>(op)) {
        APInt amt;
        unsigned w = x.getType().getIntOrFloatBitWidth();
        if (matchPattern(sh.getRhs(), m_ConstantInt(&amt)) &&
            amt == w - 1 && !operandsComputable(sh.getLhs())) {
          maskLeaf[x] = APInt(w, 1);
          continue;
        }
      }
      if (auto sh = dyn_cast<arith::ShRSIOp>(op)) {
        APInt amt;
        unsigned w = x.getType().getIntOrFloatBitWidth();
        if (matchPattern(sh.getRhs(), m_ConstantInt(&amt)) &&
            amt == w - 1 && !operandsComputable(sh.getLhs())) {
          signMaskLeaf.insert(x);
          continue;
        }
      }
      for (Value o : op->getOperands())
        push(o, x);
    }
    // Finite-domain leaves (bool/mask/sign-mask) inside the slice: only leaves
    // that reach >= 2 distinct operands of some binary/n-ary op can produce
    // spurious cross-terms (such as strength-reduced `b | (b << 3)` for
    // `b * 9`). Detect those reconvergent leaves with a bitmask propagation so
    // non-reconvergent leaves stay cached in `known` for all subsequent jumps.
    struct LeafDomain {
      Value val;
      std::vector<APInt> domain;
    };
    SmallVector<LeafDomain, 4> candLeaves;
    llvm::DenseMap<Value, uint64_t> leafBit;
    for (Value x : slice) {
      if (known.count(x))
        continue;
      std::vector<APInt> dom;
      if (boolLeaf.count(x)) {
        dom.push_back(APInt(1, 0));
        dom.push_back(APInt(1, 1));
      } else if (auto it = maskLeaf.find(x); it != maskLeaf.end()) {
        const APInt &mask = it->second;
        APInt sub = mask;
        for (;;) {
          dom.push_back(sub);
          if (sub.isZero())
            break;
          sub = (sub - 1) & mask;
        }
      } else if (signMaskLeaf.count(x)) {
        unsigned w = x.getType().getIntOrFloatBitWidth();
        dom.push_back(APInt(w, 0));
        dom.push_back(APInt::getAllOnes(w));
      } else {
        continue;
      }
      if (candLeaves.size() < 64 && dom.size() <= maxValues) {
        leafBit[x] = uint64_t(1) << candLeaves.size();
        candLeaves.push_back({x, std::move(dom)});
      }
    }
    SmallVector<LeafDomain, 4> activeLeaves;
    uint64_t jointCount = 1;
    if (!candLeaves.empty()) {
      llvm::DenseMap<Value, uint64_t> maskOf;
      for (auto &[val, bit] : leafBit)
        maskOf[val] = bit;
      uint64_t reconvergent = 0;
      for (bool mChanged = true; mChanged;) {
        mChanged = false;
        for (Value x : llvm::reverse(slice)) {
          if (known.count(x) || leafBit.count(x))
            continue;
          uint64_t m = 0;
          if (auto arg = dyn_cast<BlockArgument>(x)) {
            Block *blk = arg.getOwner();
            if (!blk->isEntryBlock()) {
              for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
                auto br = cast<BranchOpInterface>((*it)->getTerminator());
                Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                               [arg.getArgNumber()];
                m |= maskOf.lookup(in);
              }
            }
          } else if (Operation *op = x.getDefiningOp()) {
            if (auto ld = dyn_cast<mach::LoadOp>(op)) {
              if (auto it = stackSrc.find(x); it != stackSrc.end()) {
                for (Value s : it->second)
                  m |= maskOf.lookup(s);
              } else {
                m = maskOf.lookup(ld.getAddr());
              }
            } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
              m = maskOf.lookup(sel.getTrueValue()) |
                  maskOf.lookup(sel.getFalseValue());
            } else if (!unknownLeaf.count(x)) {
              for (Value o : op->getOperands()) {
                uint64_t om = maskOf.lookup(o);
                reconvergent |= (m & om);
                m |= om;
              }
            }
          }
          uint64_t &cur = maskOf[x];
          if (cur != m) {
            cur = m;
            mChanged = true;
          }
        }
      }
      // Collapse closed local reconvergent sub-expressions (e.g. strength-
      // reduced `b | (b << 3)` or `(b << 6) - (b << 1)`) directly into `known`
      // so their leaves never leak into downstream slices.
      auto evalClosedLocal = [&]() -> bool {
        bool anyCollapsed = false;
        for (Value x : llvm::reverse(slice)) {
          if (known.count(x) || leafBit.count(x))
            continue;
          Operation *op = x.getDefiningOp();
          if (!op || isa<mach::LoadOp, arith::SelectOp>(op) ||
              unknownLeaf.count(x))
            continue;
          uint64_t seenM = 0, shared = 0;
          for (Value o : op->getOperands()) {
            uint64_t om = maskOf.lookup(o);
            shared |= (seenM & om);
            seenM |= om;
          }
          if (!shared || llvm::popcount(shared) > 3)
            continue;
          // Only collapse when x depends exclusively on `shared` leaves.
          if ((seenM & ~shared) != 0)
            continue;
          // Collect the backward sub-cone from x of nodes tagged with `shared`.
          llvm::SetVector<Value> sub;
          SmallVector<Value> sw{x};
          bool canClose = true;
          while (!sw.empty() && canClose) {
            Value y = sw.pop_back_val();
            if (!sub.insert(y))
              continue;
            if (leafBit.count(y))
              continue;
            if (isa<BlockArgument>(y)) {
              canClose = false;
              break;
            }
            Operation *yo = y.getDefiningOp();
            if (!yo || isa<mach::LoadOp>(yo)) {
              canClose = false;
              break;
            }
            for (Value o : yo->getOperands()) {
              if (maskOf.lookup(o) & shared) {
                sw.push_back(o);
              } else {
                APInt ck;
                if (!matchPattern(o, m_ConstantInt(&ck)) && !known.count(o)) {
                  canClose = false;
                  break;
                }
              }
            }
          }
          if (!canClose)
            continue;
          // Closed check: no non-exit node inside `sub` escapes to another op
          // (dead indirect-jump / return operands cannot feed any SSA value).
          for (Value y : sub) {
            if (y == x)
              continue;
            for (Operation *u : y.getUsers()) {
              if (isa<mach::JumpIndirectOp, func::ReturnOp>(u))
                continue;
              bool inSub = false;
              for (Value ur : u->getResults())
                if (sub.count(ur)) {
                  inSub = true;
                  break;
                }
              if (!inSub) {
                canClose = false;
                break;
              }
            }
            if (!canClose)
              break;
          }
          if (!canClose)
            continue;
          // Evaluate `sub` over the <= 8 assignments of `shared` leaves.
          SmallVector<const LeafDomain *, 3> localLeaves;
          uint64_t localCombos = 1;
          for (unsigned i = 0; i < candLeaves.size(); ++i) {
            if (!(shared & (uint64_t(1) << i)))
              continue;
            size_t sz = candLeaves[i].domain.size();
            if (localCombos > 16 / sz) {
              localCombos = 17;
              break;
            }
            localCombos *= sz;
            localLeaves.push_back(&candLeaves[i]);
          }
          if (localLeaves.empty() || localCombos > 16)
            continue;
          SmallVector<Value> subOrder(sub.rbegin(), sub.rend());
          std::vector<APInt> localOut;
          bool ok = true;
          for (uint64_t combo = 0; combo < localCombos && ok; ++combo) {
            llvm::DenseMap<Value, APInt> pinned;
            uint64_t rem = combo;
            for (const LeafDomain *ld : localLeaves) {
              size_t idx = size_t(rem % ld->domain.size());
              rem /= ld->domain.size();
              pinned[ld->val] = ld->domain[idx];
            }
            llvm::DenseMap<Value, std::vector<APInt>> lsets;
            for (Value sy : subOrder) {
              if (auto it = pinned.find(sy); it != pinned.end()) {
                lsets[sy] = {it->second};
                continue;
              }
              std::vector<APInt> next;
              if (!eval(sy, lsets, next)) {
                ok = false;
                break;
              }
              lsets[sy] = std::move(next);
            }
            if (ok)
              for (const APInt &k : lsets[x])
                add(localOut, k);
          }
          if (ok && localOut.size() <= maxValues) {
            known.try_emplace(x, std::move(localOut));
            anyCollapsed = true;
          }
        }
        return anyCollapsed;
      };
      if (evalClosedLocal()) {
        // Recompute maskOf / reconvergent now that closed local roots are known.
        maskOf.clear();
        for (auto &[val, bit] : leafBit)
          if (!known.count(val))
            maskOf[val] = bit;
        reconvergent = 0;
        for (bool mChanged = true; mChanged;) {
          mChanged = false;
          for (Value x : llvm::reverse(slice)) {
            if (known.count(x) || leafBit.count(x))
              continue;
            uint64_t m = 0;
            if (auto arg = dyn_cast<BlockArgument>(x)) {
              Block *blk = arg.getOwner();
              if (!blk->isEntryBlock()) {
                for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
                  auto br = cast<BranchOpInterface>((*it)->getTerminator());
                  Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                                 [arg.getArgNumber()];
                  m |= maskOf.lookup(in);
                }
              }
            } else if (Operation *op = x.getDefiningOp()) {
              if (auto ld = dyn_cast<mach::LoadOp>(op)) {
                if (auto it = stackSrc.find(x); it != stackSrc.end()) {
                  for (Value s : it->second)
                    m |= maskOf.lookup(s);
                } else {
                  m = maskOf.lookup(ld.getAddr());
                }
              } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
                m = maskOf.lookup(sel.getTrueValue()) |
                    maskOf.lookup(sel.getFalseValue());
              } else if (!unknownLeaf.count(x)) {
                for (Value o : op->getOperands()) {
                  uint64_t om = maskOf.lookup(o);
                  reconvergent |= (m & om);
                  m |= om;
                }
              }
            }
            uint64_t &cur = maskOf[x];
            if (cur != m) {
              cur = m;
              mChanged = true;
            }
          }
        }
      }
      constexpr uint64_t kMaxCorrelatedCombos = 16;
      for (unsigned i = 0; i < candLeaves.size(); ++i) {
        if (!(reconvergent & (uint64_t(1) << i)))
          continue;
        size_t sz = candLeaves[i].domain.size();
        if (jointCount > kMaxCorrelatedCombos / sz) {
          jointCount = kMaxCorrelatedCombos + 1;
          break;
        }
        jointCount *= sz;
        activeLeaves.push_back(std::move(candLeaves[i]));
      }
    }

    auto runFixpoint =
        [&](ArrayRef<Value> order, const llvm::DenseMap<Value, APInt> *pinned,
            llvm::DenseMap<Value, std::vector<APInt>> &sets) -> bool {
      for (unsigned round = 0;; ++round) {
        if (round > 64) {
          fail(v, "no fixpoint");
          return false;
        }
        bool changed = false;
        for (Value x : order) {
          if (pinned) {
            if (auto it = pinned->find(x); it != pinned->end()) {
              auto &cur = sets[x];
              if (cur.empty()) {
                cur.push_back(it->second);
                changed = true;
              }
              continue;
            }
          }
          if (auto it = known.find(x); it != known.end()) {
            auto &cur = sets[x];
            if (cur.size() != it->second.size()) {
              cur = it->second;
              changed = true;
            }
            continue;
          }
          std::vector<APInt> next;
          if (!eval(x, sets, next)) {
            fail(v, x.getDefiningOp() && isa<mach::LoadOp>(x.getDefiningOp())
                        ? "load not read-only"
                        : "too many values");
            return false;
          }
          auto &cur = sets[x];
          if (next.size() != cur.size()) {
            cur = std::move(next);
            changed = true;
          }
        }
        if (!changed)
          break;
      }
      return true;
    };

    if (!activeLeaves.empty() && jointCount <= 16) {
      // Partition slice into leaf-independent backbone (evaluated once and
      // cached in `known` for all subsequent queries) and the small subgraph
      // dependent on `activeLeaves` (evaluated once per concrete leaf combo).
      llvm::DenseSet<Value> leafDep;
      for (const LeafDomain &ld : activeLeaves)
        leafDep.insert(ld.val);
      for (bool depChanged = true; depChanged;) {
        depChanged = false;
        for (Value x : llvm::reverse(slice)) {
          if (leafDep.count(x) || known.count(x))
            continue;
          bool dep = false;
          if (auto arg = dyn_cast<BlockArgument>(x)) {
            Block *blk = arg.getOwner();
            if (!blk->isEntryBlock()) {
              for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
                auto br = cast<BranchOpInterface>((*it)->getTerminator());
                Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                               [arg.getArgNumber()];
                if (leafDep.count(in)) {
                  dep = true;
                  break;
                }
              }
            }
          } else if (Operation *op = x.getDefiningOp()) {
            if (auto ld = dyn_cast<mach::LoadOp>(op)) {
              if (auto it = stackSrc.find(x); it != stackSrc.end()) {
                for (Value s : it->second)
                  dep |= leafDep.count(s);
              } else {
                dep = leafDep.count(ld.getAddr());
              }
            } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
              dep = leafDep.count(sel.getTrueValue()) ||
                    leafDep.count(sel.getFalseValue());
            } else if (!boolLeaf.count(x) && !maskLeaf.count(x) &&
                       !signMaskLeaf.count(x) && !unknownLeaf.count(x)) {
              for (Value o : op->getOperands())
                dep |= leafDep.count(o);
            }
          }
          if (dep) {
            leafDep.insert(x);
            depChanged = true;
          }
        }
      }
      SmallVector<Value> baseOrder, depOrder;
      baseOrder.reserve(slice.size());
      for (Value x : llvm::reverse(slice)) {
        if (leafDep.count(x))
          depOrder.push_back(x);
        else
          baseOrder.push_back(x);
      }
      if (!baseOrder.empty()) {
        llvm::DenseMap<Value, std::vector<APInt>> baseSets;
        if (!runFixpoint(baseOrder, nullptr, baseSets))
          return std::nullopt;
        bool baseApprox = false;
        for (Value x : baseOrder)
          baseApprox |= approxLoads.count(x) || approxKnown.count(x);
        for (Value x : baseOrder) {
          known.try_emplace(x, std::move(baseSets[x]));
          if (baseApprox)
            approxKnown.insert(x);
        }
      }
      if (!leafDep.count(v))
        return known[v];
      std::vector<APInt> totalOut;
      for (uint64_t combo = 0; combo < jointCount; ++combo) {
        llvm::DenseMap<Value, APInt> pinned;
        uint64_t rem = combo;
        for (const LeafDomain &ld : activeLeaves) {
          size_t idx = size_t(rem % ld.domain.size());
          rem /= ld.domain.size();
          pinned[ld.val] = ld.domain[idx];
        }
        llvm::DenseMap<Value, std::vector<APInt>> sets;
        if (!runFixpoint(depOrder, &pinned, sets))
          return std::nullopt;
        for (const APInt &k : sets[v])
          add(totalOut, k);
        if (totalOut.size() > maxValues)
          return fail(v, "too many values");
      }
      bool approx = false;
      for (Value x : slice)
        approx |= approxLoads.count(x) || approxKnown.count(x);
      known.try_emplace(v, totalOut);
      if (approx)
        approxKnown.insert(v);
      return totalOut;
    }

    // Chaotic iteration from empty sets; every step only adds values.
    SmallVector<Value> fullOrder(slice.rbegin(), slice.rend());
    llvm::DenseMap<Value, std::vector<APInt>> sets;
    if (!runFixpoint(fullOrder, nullptr, sets))
      return std::nullopt;
    bool approx = false;
    for (Value x : slice)
      approx |= approxLoads.count(x) || approxKnown.count(x);
    for (Value x : slice) {
      known.try_emplace(x, sets[x]);
      if (approx)
        approxKnown.insert(x);
    }
    return sets[v];
  }

private:
  const BinaryImage &image;
  unsigned maxValues;
  bool partial;
  int spIdx = -1;
  llvm::DenseMap<Value, SmallVector<Value, 4>> stackSrc;
  llvm::DenseSet<Value> approxLoads, approxKnown;
  llvm::DenseMap<Value, std::optional<int64_t>> spOffsetMemo;
  llvm::DenseMap<Value, std::pair<bool, std::optional<SmallVector<Value, 4>>>>
      stackSourcesMemo;
  llvm::DenseMap<std::pair<Value, std::pair<int64_t, unsigned>>,
                 std::pair<bool, std::optional<SmallVector<Value, 4>>>>
      slotMemMemo;
  llvm::DenseMap<Value, ChainWrites> writesMemo;
  llvm::DenseMap<Value, bool> compMemo;

  const ChainWrites &writesFor(Value mem) {
    auto [it, ins] = writesMemo.try_emplace(mem);
    if (ins)
      it->second = writesOn(mem);
    return it->second;
  }

  /// Entry sp + offset, through additions of constants and merges that
  /// agree (back edges that bring the merged value around do not count).
  std::optional<int64_t> spOffset(Value a) {
    if (!trace) {
      if (auto it = spOffsetMemo.find(a); it != spOffsetMemo.end())
        return it->second;
    }
    llvm::DenseSet<Value> visiting;
    bool cycle = false;
    auto res = spOffsetRec(a, visiting, cycle);
    if (!trace)
      spOffsetMemo[a] = res;
    return res;
  }
  std::optional<int64_t> spOffsetRec(Value a, llvm::DenseSet<Value> &visiting,
                                     bool &cycle) {
    if (spIdx < 0 || visiting.size() > 256)
      return std::nullopt;
    if (auto arg = dyn_cast<BlockArgument>(a)) {
      Block *blk = arg.getOwner();
      if (blk->isEntryBlock())
        return arg.getArgNumber() == unsigned(spIdx)
                   ? std::optional<int64_t>(0)
                   : std::nullopt;
      if (!visiting.insert(a).second) {
        cycle = true; // agrees with whatever the other edges say
        return std::nullopt;
      }
      std::optional<int64_t> off;
      for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
        auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
        if (!br)
          return std::nullopt;
        Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                       [arg.getArgNumber()];
        if (!in)
          return std::nullopt;
        bool c = false;
        auto o = spOffsetRec(in, visiting, c);
        if (!o) {
          if (c)
            continue; // a back edge
          if (trace) {
            llvm::errs() << "    sp: incoming not sp-based: ";
            if (Operation *d = in.getDefiningOp())
              llvm::errs() << d->getName().getStringRef();
            else
              llvm::errs() << "block arg";
            llvm::errs() << "\n";
          }
          return std::nullopt;
        }
        if (off && *off != *o) {
          if (trace)
            llvm::errs() << "    sp: merge of offsets " << *off << " and " << *o << "\n";
          return std::nullopt;
        }
        off = o;
      }
      if (!off)
        cycle = true; // only back edges here: the outer merge decides
      return off;
    }
    Operation *d = a.getDefiningOp();
    APInt k;
    if (auto add = dyn_cast_or_null<arith::AddIOp>(d))
      if (matchPattern(add.getRhs(), m_ConstantInt(&k))) {
        auto o = spOffsetRec(add.getLhs(), visiting, cycle);
        return o ? std::optional<int64_t>(*o + k.getSExtValue()) : std::nullopt;
      }
    if (auto sub = dyn_cast_or_null<arith::SubIOp>(d))
      if (matchPattern(sub.getRhs(), m_ConstantInt(&k))) {
        auto o = spOffsetRec(sub.getLhs(), visiting, cycle);
        return o ? std::optional<int64_t>(*o - k.getSExtValue()) : std::nullopt;
      }
    return std::nullopt;
  }

  /// The stores to the stack slot a load reads, along its memory token:
  /// through merges, past stores to other slots; a call, an overlapping
  /// store or the entry state ends it (no set). Stores through pointers not
  /// derived from sp are passed (`assumed`).
  std::optional<SmallVector<Value, 4>> stackSources(mach::LoadOp ld,
                                                    bool &assumed) {
    if (!trace) {
      if (auto it = stackSourcesMemo.find(ld.getResult());
          it != stackSourcesMemo.end()) {
        if (it->second.first)
          assumed = true;
        return it->second.second;
      }
    }
    bool localAssumed = false;
    auto cacheAndReturn =
        [&](std::optional<SmallVector<Value, 4>> r)
        -> std::optional<SmallVector<Value, 4>> {
      if (localAssumed)
        assumed = true;
      if (!trace)
        stackSourcesMemo[ld.getResult()] = {localAssumed, r};
      return r;
    };
    auto why = [&](const char *r, Operation *at = nullptr) {
      if (trace) {
        llvm::errs() << "    stack slot: " << r;
        if (at)
          if (auto a = addrOf(at->getLoc()))
            llvm::errs() << " at 0x" << llvm::utohexstr(*a);
        if (at)
          llvm::errs() << " (" << at->getName().getStringRef() << ")";
        llvm::errs() << "\n";
      }
      return cacheAndReturn(std::nullopt);
    };
    auto c = spOffset(ld.getAddr());
    if (!c)
      return why("address not sp + constant", ld);
    unsigned w = ld.getType().getIntOrFloatBitWidth() / 8;
    auto slotKey = [&](Value m) {
      return std::make_pair(m, std::make_pair(*c, w));
    };
    if (!trace) {
      if (auto it = slotMemMemo.find(slotKey(ld.getMem()));
          it != slotMemMemo.end()) {
        if (it->second.first)
          localAssumed = true;
        return cacheAndReturn(it->second.second);
      }
    }
    auto cacheSlotAndReturn =
        [&](std::optional<SmallVector<Value, 4>> r)
        -> std::optional<SmallVector<Value, 4>> {
      if (!trace)
        slotMemMemo[slotKey(ld.getMem())] = {localAssumed, r};
      return cacheAndReturn(std::move(r));
    };
    SmallVector<Value, 4> out;
    SmallVector<Value> work{ld.getMem()};
    llvm::DenseSet<Value> seen;
    while (!work.empty()) {
      Value m = work.pop_back_val();
      if (!seen.insert(m).second)
        continue;
      if (!trace && m != ld.getMem()) {
        if (auto it = slotMemMemo.find(slotKey(m)); it != slotMemMemo.end()) {
          if (!it->second.second)
            return cacheSlotAndReturn(std::nullopt);
          localAssumed |= it->second.first;
          for (Value sv : *it->second.second)
            if (!llvm::is_contained(out, sv))
              out.push_back(sv);
          continue;
        }
      }
      if (seen.size() > 4096)
        return cacheSlotAndReturn(why("too many memory states"));
      if (auto arg = dyn_cast<BlockArgument>(m)) {
        Block *blk = arg.getOwner();
        if (blk->isEntryBlock())
          return cacheSlotAndReturn(why("reaches the entry state"));
        for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
          auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
          if (!br)
            return cacheSlotAndReturn(std::nullopt);
          Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                         [arg.getArgNumber()];
          if (!in)
            return cacheSlotAndReturn(std::nullopt);
          work.push_back(in);
        }
        continue;
      }
      if (auto call = m.getDefiningOp<mach::CallOp>()) {
        // A callee's own frame lies below its sp; slots above sp + 64 are
        // outside its stack-argument area unless their address escaped.
        // Mark `assumed` (like an unknown-address store below) so any
        // resolved switch keeps its default fallback.
        if (spIdx >= 0 && unsigned(spIdx) < call.getArgs().size()) {
          if (auto callSp = spOffset(call.getArgs()[spIdx]);
              callSp && *c >= *callSp + 64) {
            bool pushed = false;
            for (Value v : call.getArgs())
              if (isa<mach::MemType>(v.getType())) {
                localAssumed = true;
                work.push_back(v);
                pushed = true;
                break;
              }
            if (pushed)
              continue;
          }
        }
        return cacheSlotAndReturn(why("memory from", call));
      }
      auto st = m.getDefiningOp<mach::StoreOp>();
      if (!st)
        return cacheSlotAndReturn(why("memory from", m.getDefiningOp())); // a syscall, ...
      unsigned sw = st.getValue().getType().getIntOrFloatBitWidth() / 8;
      if (auto o = spOffset(st.getAddr())) {
        if (*o == *c && sw == w) {
          if (!llvm::is_contained(out, st.getValue()))
            out.push_back(st.getValue());
          continue;
        }
        if (*o + int64_t(sw) <= *c || *c + int64_t(w) <= *o) {
          work.push_back(st.getMem());
          continue;
        }
        return cacheSlotAndReturn(why("partly overlapping store", st));
      }
      localAssumed = true;
      work.push_back(st.getMem());
    }
    if (out.empty())
      return cacheSlotAndReturn(std::nullopt);
    return cacheSlotAndReturn(std::move(out));
  }
  llvm::DenseSet<Value> unknownLeaf; // partial mode: contributes nothing
  llvm::DenseSet<Value> boolLeaf;    // i1 leaf: exact domain {0, 1}
  llvm::DenseMap<Value, APInt> maskLeaf; // exact submasks of K
  llvm::DenseSet<Value> signMaskLeaf;    // exact {0, -1} (ashr by w-1)
  llvm::DenseSet<Value> failedOnce;
  llvm::DenseMap<Value, std::vector<APInt>> known;

  /// Quick bounded check whether `root` can be sliced without hitting an entry
  /// value, a loop cycle, an unsupported op, or an unknown load. Used for
  /// `arith.cmpi` and small bitmasks so statically computable non-loop
  /// expressions stay exact while runtime or loop-carried values (like a
  /// PRNG/counter loop exit condition) fall back to their exact small finite
  /// domain ({0, 1} or submasks of K) instead of overflowing `maxValues`.
  bool operandsComputable(Value root) {
    if (auto it = compMemo.find(root); it != compMemo.end())
      return it->second;
    llvm::DenseSet<Value> visited, failedLocal;
    llvm::DenseMap<Value, unsigned> inStack;
    unsigned arithDepth = 0, steps = 0;
    bool hitCycle = false;
    std::function<bool(Value)> dfs = [&](Value x) -> bool {
      if (auto it = compMemo.find(x); it != compMemo.end())
        return it->second;
      if (auto it = inStack.find(x); it != inStack.end()) {
        // Pure phi/copy/spill cycle (loop-invariant register): computable.
        // Mutating loop cycle (e.g. counter/PRNG): fall back to finite domain.
        hitCycle = true;
        return arithDepth == it->second;
      }
      if (visited.count(x))
        return true;
      if (failedLocal.count(x) || failedOnce.count(x) || ++steps > 1024)
        return false;
      if (known.count(x) || boolLeaf.count(x) || maskLeaf.count(x) ||
          signMaskLeaf.count(x))
        return true;
      inStack[x] = arithDepth;
      bool ok = true;
      if (auto arg = dyn_cast<BlockArgument>(x)) {
        Block *blk = arg.getOwner();
        if (blk->isEntryBlock()) {
          ok = false;
        } else {
          ok = !partial;
          for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
            auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
            Value in = br ? br.getSuccessorOperands(it.getSuccessorIndex())
                                [arg.getArgNumber()]
                          : Value();
            bool predOk = in && dfs(in);
            if (partial) {
              if (predOk) {
                ok = true;
                break;
              }
            } else if (!predOk) {
              ok = false;
              break;
            }
          }
        }
      } else {
        Operation *op = x.getDefiningOp();
        if (!supported(op)) {
          ok = false;
        } else if (auto ld = dyn_cast<mach::LoadOp>(op)) {
          bool assumed = false;
          if (auto srcs = stackSources(ld, assumed)) {
            ok = !partial && !srcs->empty();
            for (Value s : *srcs) {
              bool srcOk = dfs(s);
              if (partial) {
                if (srcOk) {
                  ok = true;
                  break;
                }
              } else if (!srcOk) {
                ok = false;
                break;
              }
            }
          } else {
            APInt c;
            unsigned bytes = ld.getType().getIntOrFloatBitWidth() / 8;
            if (!image.isSnapshot() &&
                matchPattern(ld.getAddr(), m_ConstantInt(&c)) &&
                image.readOnlyBytes(c.getZExtValue(), bytes).size() != bytes)
              ok = false;
            else {
              ++arithDepth;
              ok = dfs(ld.getAddr());
              --arithDepth;
            }
          }
        } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
          ok = partial ? (dfs(sel.getTrueValue()) || dfs(sel.getFalseValue()))
                       : (dfs(sel.getTrueValue()) && dfs(sel.getFalseValue()));
        } else {
          bool pureCopy = isa<arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
                              mach::SliceOp>(op);
          if (!pureCopy)
            ++arithDepth;
          for (Value o : op->getOperands())
            if (!dfs(o)) {
              ok = false;
              break;
            }
          if (!pureCopy)
            --arithDepth;
        }
      }
      inStack.erase(x);
      if (ok)
        visited.insert(x);
      else
        failedLocal.insert(x);
      if (!hitCycle && steps <= 1024)
        compMemo[x] = ok;
      return ok;
    };
    return dfs(root);
  }

  std::nullopt_t fail(Value v, const std::string &why = "") {
    failedOnce.insert(v);
    if (!why.empty())
      lastFailure = why;
    if (trace && !why.empty()) {
      // The dependency chain from the failing value up to the query.
      llvm::errs() << "  vsa failure (" << why << "), chain:\n";
      unsigned n = 0;
      for (Value x = at; x && n < 400; ++n) {
        std::string loc;
        llvm::raw_string_ostream os(loc);
        if (auto arg = dyn_cast<BlockArgument>(x)) {
          os << "arg #" << arg.getArgNumber() << " of block at ";
          Block *b = arg.getOwner();
          if (!b->empty())
            if (auto a = addrOf(b->front().getLoc()))
              os << "0x" << llvm::utohexstr(*a);
          os << " (" << std::distance(b->pred_begin(), b->pred_end()) << " preds)";
        } else {
          Operation *op = x.getDefiningOp();
          os << op->getName().getStringRef();
          if (auto a = addrOf(op->getLoc()))
            os << " at 0x" << llvm::utohexstr(*a);
        }
        llvm::errs() << "    " << loc << "\n";
        auto it = parent.find(x);
        if (it == parent.end())
          break;
        x = it->second;
      }
    }
    return std::nullopt;
  }

public:
  std::string lastFailure;
  bool trace = false;

private:
  llvm::DenseMap<Value, Value> parent;
  Value at, current;

public:

  static bool supported(Operation *op) {
    return op &&
           isa<arith::ConstantOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
               arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
               arith::ShRUIOp, arith::ShRSIOp, arith::ExtUIOp, arith::ExtSIOp,
               arith::TruncIOp, arith::SelectOp, arith::CmpIOp, mach::SliceOp,
               mach::InsertOp, mach::LoadOp, mach::ConcatOp>(op);
  }

  static void add(std::vector<APInt> &out, const APInt &x) {
    for (const APInt &y : out)
      if (y == x)
        return;
    out.push_back(x);
  }

  /// One evaluation of `x` from the current sets of its operands (a
  /// union, so the sets only grow); false when it cannot be a set.
  bool eval(Value x, llvm::DenseMap<Value, std::vector<APInt>> &sets,
            std::vector<APInt> &out) {
    static const std::vector<APInt> emptyVec;
    auto get = [&](Value o) -> const std::vector<APInt> & {
      if (auto it = sets.find(o); it != sets.end())
        return it->second;
      if (auto it = known.find(o); it != known.end())
        return it->second;
      return emptyVec;
    };
    if (boolLeaf.count(x)) {
      out.push_back(APInt(1, 0));
      out.push_back(APInt(1, 1));
      return true;
    }
    if (auto it = maskLeaf.find(x); it != maskLeaf.end()) {
      const APInt &mask = it->second;
      APInt sub = mask;
      for (;;) {
        out.push_back(sub);
        if (sub.isZero())
          break;
        sub = (sub - 1) & mask;
      }
      return out.size() <= maxValues;
    }
    if (signMaskLeaf.count(x)) {
      unsigned w = x.getType().getIntOrFloatBitWidth();
      out.push_back(APInt(w, 0));
      out.push_back(APInt::getAllOnes(w));
      return true;
    }
    if (unknownLeaf.count(x))
      return true; // partial mode: no values
    if (auto arg = dyn_cast<BlockArgument>(x)) {
      Block *blk = arg.getOwner();
      for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
        auto br = cast<BranchOpInterface>((*it)->getTerminator());
        Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                       [arg.getArgNumber()];
        for (const APInt &k : get(in))
          add(out, k);
      }
      return out.size() <= maxValues;
    }
    Operation *op = x.getDefiningOp();
    unsigned w = x.getType().getIntOrFloatBitWidth();
    APInt c;
    if (matchPattern(x, m_ConstantInt(&c))) {
      out.push_back(c);
      return true;
    }
    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      for (const APInt &k : get(sel.getTrueValue()))
        add(out, k);
      for (const APInt &k : get(sel.getFalseValue()))
        add(out, k);
      return out.size() <= maxValues;
    }
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      if (auto it = stackSrc.find(x); it != stackSrc.end()) {
        for (Value src : it->second)
          for (const APInt &k : get(src))
            add(out, k);
        return out.size() <= maxValues;
      }
      const ChainWrites *writes = nullptr;
      for (const APInt &a : get(ld.getAddr())) {
        uint64_t addr = a.getZExtValue();
        ArrayRef<uint8_t> bytes = image.readOnlyBytes(addr, w / 8);
        if (bytes.empty() && image.isSnapshot()) {
          if (!writes)
            writes = &writesFor(ld.getMem());
          bytes = imageBytes(image, writes, addr, w / 8);
        }
        if ((bytes.size() != w / 8 || w % 8) && partial)
          continue;
        if (bytes.size() != w / 8 || w % 8)
          return false;
        APInt v(w, 0);
        for (unsigned i = 0; i < w / 8; ++i)
          v.insertBits(APInt(8, bytes[i]), 8 * i);
        add(out, v);
      }
      return out.size() <= maxValues;
    }
    auto unary = [&](Value in, auto f) {
      for (const APInt &k : get(in))
        add(out, f(k));
      return out.size() <= maxValues;
    };
    if (auto e = dyn_cast<arith::ExtUIOp>(op))
      return unary(e.getIn(), [&](const APInt &k) { return k.zext(w); });
    if (auto e = dyn_cast<arith::ExtSIOp>(op))
      return unary(e.getIn(), [&](const APInt &k) { return k.sext(w); });
    if (auto t = dyn_cast<arith::TruncIOp>(op))
      return unary(t.getIn(), [&](const APInt &k) { return k.trunc(w); });
    if (auto sl = dyn_cast<mach::SliceOp>(op)) {
      unsigned off = sl.getOffset();
      return unary(sl.getInput(),
                   [&](const APInt &k) { return k.extractBits(w, off); });
    }
    auto binary = [&](Value l, Value r, auto f) {
      const auto &a = get(l), &b = get(r);
      if (a.size() * b.size() > 16 * maxValues)
        return false;
      for (const APInt &x : a)
        for (const APInt &y : b)
          add(out, f(x, y));
      return out.size() <= maxValues;
    };
    if (auto cat = dyn_cast<mach::ConcatOp>(op)) {
      // Every combination of the parts (the first in the low bits).
      std::vector<APInt> acc{APInt(w, 0)};
      unsigned off = 0;
      for (Value part : cat.getParts()) {
        const auto &ps = get(part);
        if (acc.size() * ps.size() > 16 * maxValues)
          return false;
        std::vector<APInt> next;
        for (const APInt &a : acc)
          for (const APInt &p : ps) {
            APInt r = a;
            r.insertBits(p, off);
            add(next, r);
          }
        acc = std::move(next);
        off += part.getType().getIntOrFloatBitWidth();
      }
      for (const APInt &k : acc)
        add(out, k);
      return out.size() <= maxValues;
    }
    if (auto ins = dyn_cast<mach::InsertOp>(op)) {
      unsigned off = ins.getOffset();
      return binary(ins.getValue(), ins.getDest(),
                    [&](const APInt &val, const APInt &dst) {
                      APInt r = dst;
                      r.insertBits(val, off);
                      return r;
                    });
    }
    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      auto pred = toLLVM(cmp.getPredicate());
      return binary(cmp.getLhs(), cmp.getRhs(),
                    [&](const APInt &a, const APInt &b) {
                      return APInt(1, llvm::ICmpInst::compare(a, b, pred));
                    });
    }
    auto shiftOk = [&](const APInt &b) { return b.ult(w); };
#define KW_BIN(OP, EXPR)                                                       \
  if (auto o = dyn_cast<OP>(op))                                               \
    return binary(o.getLhs(), o.getRhs(),                                      \
                  [&](const APInt &a, const APInt &b) { return EXPR; });
    KW_BIN(arith::AddIOp, a + b)
    KW_BIN(arith::SubIOp, a - b)
    KW_BIN(arith::MulIOp, a * b)
    KW_BIN(arith::AndIOp, a & b)
    KW_BIN(arith::OrIOp, a | b)
    KW_BIN(arith::XOrIOp, a ^ b)
    KW_BIN(arith::ShLIOp, shiftOk(b) ? a.shl(b) : APInt(w, 0))
    KW_BIN(arith::ShRUIOp, shiftOk(b) ? a.lshr(b) : APInt(w, 0))
    KW_BIN(arith::ShRSIOp, shiftOk(b) ? a.ashr(b) : APInt(w, 0))
#undef KW_BIN
    return false;
  }
};

class Resolver {
public:
  Resolver(const BinaryImage &image, const ResolveOptions &opts)
      : image(image), opts(opts) {}

  /// Targets of `target` (the operand of a jump_indirect), or empty.
  std::vector<uint64_t> targetsOf(Value target, Block *at, RangeAnalysis &ra,
                                  bool &isTable, uint64_t jumpAddr = 0,
                                  ValueSets *vs = nullptr,
                                  bool *complete = nullptr) {
    isTable = false;
    if (complete)
      *complete = false;
    if (auto k = constOf(target)) {
      if (image.isExecutable(uint64_t(*k)))
        return {uint64_t(*k)};
      return {};
    }
    // The exact set (a dispatcher over constant states and read-only
    // tables): complete when every value is code.
    if (vs && getenv("KRAFTWERK_VSA_DEBUG")) {
      static const char *tr = getenv("KRAFTWERK_VSA_TRACE");
      vs->trace = tr && std::strtoull(tr, nullptr, 16) == jumpAddr;
      vs->lastFailure = "dependent on an earlier failure";
      if (!vs->of(target))
        llvm::errs() << "vsa 0x" << llvm::utohexstr(jumpAddr) << ": "
                     << vs->lastFailure << "\n";
    }
    if (vs)
      if (auto set = vs->of(target); set && !set->empty()) {
        std::vector<uint64_t> out;
        bool allCode = true;
        for (const APInt &k : *set) {
          uint64_t t = k.getZExtValue();
          if (!image.isExecutable(t))
            allCode = false;
          else if (!llvm::is_contained(out, t))
            out.push_back(t);
        }
        if (!out.empty()) {
          if (complete)
            *complete = allCode && !vs->isApprox(target);
          isTable = set->size() > 1;
          return out;
        }
      }

    // A merge of constants (block arguments, selects): code shared between
    // places that pass their continuation in a register.
    {
      std::vector<uint64_t> set;
      llvm::DenseSet<Value> seen;
      if (constantsOf(target, set, seen, 0) && !set.empty()) {
        std::vector<uint64_t> out;
        for (uint64_t t : set)
          if (image.isExecutable(t) && !llvm::is_contained(out, t))
            out.push_back(t);
        if (!out.empty())
          return out;
      }
    }
    // target = K + f(entry) or f(entry), entry = load(C + idx * s), where f
    // is a chain of extensions, truncations and shifts/multiplications by
    // constants (x86: base + sext(load32); AArch64: base + (zext(load8) <<
    // 2), with sxtb/sxth for signed entries). Each table entry goes through
    // the same chain, evaluated exactly.
    int64_t base = 0;
    Value entry = target;
    if (auto add = target.getDefiningOp<arith::AddIOp>()) {
      if (auto k = uniqueConstant(add.getRhs())) {
        base = *k;
        entry = add.getLhs();
      } else if (auto k2 = uniqueConstant(add.getLhs())) {
        base = *k2;
        entry = add.getRhs();
      }
    }
    SmallVector<Operation *, 4> chain; // from the target down to the load
    mach::LoadOp ld;
    for (Value v = entry; !ld && chain.size() < 8;) {
      Operation *d = v.getDefiningOp();
      if (!d)
        return {};
      if ((ld = dyn_cast<mach::LoadOp>(d)))
        break;
      if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(d)) {
        chain.push_back(d);
        v = d->getOperand(0);
      } else if (auto sl = dyn_cast<mach::SliceOp>(d); sl && sl.getOffset() == 0) {
        chain.push_back(d);
        v = sl.getInput();
      } else if (isa<arith::ShLIOp, arith::MulIOp>(d) &&
                 constOf(d->getOperand(1))) {
        chain.push_back(d);
        v = d->getOperand(0);
      } else {
        return {};
      }
    }
    if (!ld)
      return {};
    unsigned ew = ld.getType().getIntOrFloatBitWidth();
    if (ew != 8 && ew != 16 && ew != 32 && ew != 64)
      return {};
    // The entry through the chain, as a 64-bit target offset.
    auto through = [&](APInt e) -> std::optional<uint64_t> {
      for (Operation *op : llvm::reverse(chain)) {
        unsigned w = op->getResult(0).getType().getIntOrFloatBitWidth();
        if (isa<arith::ExtSIOp>(op))
          e = e.sext(w);
        else if (isa<arith::ExtUIOp>(op))
          e = e.zext(w);
        else if (isa<arith::TruncIOp, mach::SliceOp>(op))
          e = e.trunc(w);
        else if (isa<arith::ShLIOp>(op))
          e = e.shl(uint64_t(*constOf(op->getOperand(1))) % w);
        else
          e = e * APInt(w, uint64_t(*constOf(op->getOperand(1))), false,
                        /*implicitTrunc=*/true);
      }
      if (e.getBitWidth() != 64)
        return std::nullopt;
      return e.getZExtValue();
    };
    Affine a;
    if (!decompose(ld.getAddr(), 1, a) || a.terms.size() != 1)
      return {};
    Value idx = a.terms[0].first;
    int64_t scale = a.terms[0].second;
    if (scale <= 0)
      return {};
    std::optional<ChainWrites> writes;
    auto tableEntry = [&](uint64_t i) -> std::optional<uint64_t> {
      uint64_t addr = uint64_t(a.c) + i * uint64_t(scale);
      ArrayRef<uint8_t> bytes = image.readOnlyBytes(addr, ew / 8);
      if (bytes.empty() && image.isSnapshot()) {
        if (!writes)
          writes = writesOn(ld.getMem());
        bytes = imageBytes(image, &*writes, addr, ew / 8);
      }
      if (bytes.empty())
        return std::nullopt;
      uint64_t e = 0;
      for (unsigned j = 0; j < ew / 8; ++j)
        e |= uint64_t(bytes[j]) << (8 * j);
      auto off = through(APInt(ew, e));
      if (!off)
        return std::nullopt;
      return uint64_t(base) + *off;
    };
    ConstantRange r = ra.rangeAt(idx, at);
    std::vector<uint64_t> out;
    // A table is contiguous and does not reach into the next known
    // function (MSVC puts tables in .text, right before it). An index range
    // wider than the table (a proven but loose bound) ends at the first
    // entry that is not a code address. Cases only say "if the target is
    // X, continue at X", so dropping some keeps the lift exact.
    const std::vector<uint64_t> &starts = image.functions();
    auto nextStart = std::upper_bound(starts.begin(), starts.end(),
                                      uint64_t(a.c));
    uint64_t limit = nextStart == starts.end() ? ~0ull : *nextStart;
    auto inTable = [&](uint64_t i) {
      return uint64_t(a.c) + i * uint64_t(scale) + ew / 8 <= limit;
    };
    bool bounded = !r.isFullSet() && !r.isWrappedSet() && !r.isEmptySet() &&
                   !(r.getUnsignedMax() - r.getUnsignedMin())
                        .ugt(opts.maxTableEntries);
    if (bounded) {
      uint64_t lo = r.getUnsignedMin().getZExtValue();
      uint64_t hi = r.getUnsignedMax().getZExtValue();
      for (uint64_t i = lo; i <= hi && inTable(i); ++i) {
        auto t = tableEntry(i);
        if (!t && i == lo)
          return {}; // not a constant table
        if (!t || !image.isExecutable(*t))
          break;
        if (!llvm::is_contained(out, *t))
          out.push_back(*t);
      }
      if (out.empty())
        return {};
    } else {
      // No bound in sight (often checked by the caller). Cases are only
      // "if target == X go to X", so any set is correct: take entries from
      // index 0 while they point at code near the jump.
      uint64_t jmp = jumpAddr;
      static bool noScan = getenv("KRAFTWERK_NO_TABLE_SCAN");
      for (uint64_t i = 0; !noScan && i < opts.maxScannedEntries && inTable(i); ++i) {
        auto t = tableEntry(i);
        if (!t || !image.isExecutable(*t) ||
            (*t > jmp ? *t - jmp : jmp - *t) > opts.scanDistance)
          break;
        if (!llvm::is_contained(out, *t))
          out.push_back(*t);
      }
      if (out.empty())
        return {};
    }
    isTable = true;
    return out;
  }

  /// Collects the values `v` can have if all of them are constants that
  /// flow through block arguments and selects; false otherwise. A worklist,
  /// since every block passes the whole state on (long chains).
  bool constantsOf(Value v, std::vector<uint64_t> &out,
                   llvm::DenseSet<Value> &seen, unsigned) {
    SmallVector<Value> work{v};
    while (!work.empty()) {
      Value x = work.pop_back_val();
      if (seen.size() > 50000 || out.size() > opts.maxTableEntries)
        return false;
      if (auto k = constOf(x)) {
        if (!llvm::is_contained(out, uint64_t(*k)))
          out.push_back(uint64_t(*k));
        continue;
      }
      if (!seen.insert(x).second)
        continue;
      if (auto sel = x.getDefiningOp<arith::SelectOp>()) {
        work.push_back(sel.getTrueValue());
        work.push_back(sel.getFalseValue());
        continue;
      }
      auto arg = dyn_cast<BlockArgument>(x);
      if (!arg || arg.getOwner()->isEntryBlock())
        return false;
      Block *blk = arg.getOwner();
      if (blk->hasNoPredecessors())
        continue; // unreachable: contributes nothing
      for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
        auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
        if (!br)
          return false;
        SuccessorOperands so = br.getSuccessorOperands(it.getSuccessorIndex());
        Value in = so[arg.getArgNumber()];
        if (!in)
          return false;
        work.push_back(in);
      }
    }
    return true;
  }

  const BinaryImage &image;
  const ResolveOptions &opts;
};

/// The successor a terminator takes for sure, if its condition is constant.
Block *constantSuccessor(Operation *term) {
  if (auto br = dyn_cast<cf::CondBranchOp>(term)) {
    APInt c;
    if (matchPattern(br.getCondition(), m_ConstantInt(&c)))
      return c.isZero() ? br.getFalseDest() : br.getTrueDest();
  }
  if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
    APInt c;
    if (!matchPattern(sw.getFlag(), m_ConstantInt(&c)))
      return nullptr;
    if (auto cases = sw.getCaseValues())
      for (auto [i, v] : llvm::enumerate(cases->getValues<APInt>()))
        if (v == c)
          return sw.getCaseDestinations()[i];
    return sw.getDefaultDestination();
  }
  return nullptr;
}

/// Blocks reachable from the entry, not following edges that a constant
/// condition rules out.
llvm::DenseSet<Block *>
reachable(func::FuncOp fn, const llvm::DenseMap<Operation *, Block *> &forced) {
  llvm::DenseSet<Block *> seen;
  SmallVector<Block *> work{&fn.getBody().front()};
  while (!work.empty()) {
    Block *b = work.pop_back_val();
    if (!seen.insert(b).second)
      continue;
    if (Block *only = forced.lookup(b->getTerminator())) {
      work.push_back(only); // a proven branch's decision
      continue;
    }
    if (Block *only = constantSuccessor(b->getTerminator())) {
      work.push_back(only);
      continue;
    }
    for (Block *s : b->getSuccessors())
      work.push_back(s);
  }
  return seen;
}

/// Canonicalization with every pattern except control flow's, so blocks
/// (and the lifter's block addresses) stay as they are and a constant
/// condition stays visible on its branch.
struct CanonicalizeKeepCFGPass
    : PassWrapper<CanonicalizeKeepCFGPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CanonicalizeKeepCFGPass)
  StringRef getArgument() const override { return "kraftwerk-canonicalize-keep-cfg"; }
  LogicalResult initialize(MLIRContext *ctx) override {
    RewritePatternSet pats(ctx);
    for (Dialect *d : ctx->getLoadedDialects())
      if (d->getNamespace() != cf::ControlFlowDialect::getDialectNamespace())
        d->getCanonicalizationPatterns(pats);
    for (RegisteredOperationName op : ctx->getRegisteredOperations())
      if (op.getDialectNamespace() !=
          cf::ControlFlowDialect::getDialectNamespace())
        op.getCanonicalizationPatterns(pats, ctx);
    patterns = std::make_shared<FrozenRewritePatternSet>(std::move(pats));
    return success();
  }
  void runOnOperation() override {
    GreedyRewriteConfig cfg;
    cfg.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    (void)applyPatternsGreedily(getOperation(), *patterns, cfg);
  }
  std::shared_ptr<FrozenRewritePatternSet> patterns;
};

struct PureCalleeInfo {
  enum Kind { Impure, FullConst, LowBitsConst, InlineSmall, ThunkDispatcher };
  Kind kind = Impure;
  unsigned bits = 0;
  uint64_t constVal = 0;
  int64_t spDelta = 0;
  unsigned thunkArgIdx = 0;
  uint64_t thunkJmpAddr = 0;
  llvm::BitVector preservedArgs;
  OwningOpRef<ModuleOp> inlineMod;
  func::FuncOp inlineFn;
};

using PureCalleeCache = std::map<uint64_t, PureCalleeInfo>;

static std::pair<Value, int64_t> decomposeBaseOffset(Value v,
                                                     unsigned depth = 0) {
  if (!v || depth >= 6)
    return {v, 0};
  APInt k;
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    if (matchPattern(add.getRhs(), m_ConstantInt(&k)) &&
        k.getBitWidth() <= 64) {
      auto [b, o] = decomposeBaseOffset(add.getLhs(), depth + 1);
      return {b, o + k.getSExtValue()};
    }
    if (matchPattern(add.getLhs(), m_ConstantInt(&k)) &&
        k.getBitWidth() <= 64) {
      auto [b, o] = decomposeBaseOffset(add.getRhs(), depth + 1);
      return {b, o + k.getSExtValue()};
    }
  }
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    if (matchPattern(sub.getRhs(), m_ConstantInt(&k)) &&
        k.getBitWidth() <= 64) {
      auto [b, o] = decomposeBaseOffset(sub.getLhs(), depth + 1);
      return {b, o - k.getSExtValue()};
    }
  }
  return {v, 0};
}

/// Fold simple additive/XOR cancellations (`(a - b) + b -> a`, `(a ^ b) ^ b -> a`)
/// that expose constant jump targets after substituting caller struct fields.
static void foldSimpleCancellations(func::FuncOp fn) {
  for (int round = 0; round < 3; ++round) {
    bool changed = false;
    SmallVector<Operation *, 32> ops;
    fn.walk([&](Operation *op) {
      if (isa<arith::AddIOp, arith::SubIOp, arith::XOrIOp>(op))
        ops.push_back(op);
    });
    for (Operation *op : ops) {
      Value repl;
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (auto sub = add.getLhs().getDefiningOp<arith::SubIOp>();
            sub && sub.getRhs() == add.getRhs())
          repl = sub.getLhs();
        else if (auto sub = add.getRhs().getDefiningOp<arith::SubIOp>();
                 sub && sub.getRhs() == add.getLhs())
          repl = sub.getLhs();
      } else if (auto sub = dyn_cast<arith::SubIOp>(op)) {
        if (auto add = sub.getLhs().getDefiningOp<arith::AddIOp>()) {
          if (add.getRhs() == sub.getRhs())
            repl = add.getLhs();
          else if (add.getLhs() == sub.getRhs())
            repl = add.getRhs();
        }
      } else if (auto xo = dyn_cast<arith::XOrIOp>(op)) {
        if (auto x2 = xo.getLhs().getDefiningOp<arith::XOrIOp>()) {
          if (x2.getRhs() == xo.getRhs())
            repl = x2.getLhs();
          else if (x2.getLhs() == xo.getRhs())
            repl = x2.getRhs();
        } else if (auto x2 = xo.getRhs().getDefiningOp<arith::XOrIOp>()) {
          if (x2.getRhs() == xo.getLhs())
            repl = x2.getLhs();
          else if (x2.getLhs() == xo.getLhs())
            repl = x2.getRhs();
        }
      }
      if (repl && repl != op->getResult(0)) {
        op->getResult(0).replaceAllUsesWith(repl);
        changed = true;
      }
    }
    if (!changed)
      break;
  }
}

/// Detect whether `target` in a single-block indirect-jump callee depends on a
/// load through an integer argument register `r` (direct `[arg_r + off]` or
/// one-level nested `[load(arg_r + off1) + off2]`).
static std::optional<unsigned>
findThunkArgIdx(func::FuncOp calleeFn, Value target,
                const common::ArchInfo &arch,
                const common::ConventionInfo &dci) {
  llvm::SmallDenseSet<unsigned, 8> intArgs;
  for (unsigned r : dci.intArgs)
    if (r < arch.numValues && r != arch.spIdx)
      intArgs.insert(r);
  if (intArgs.empty())
    return std::nullopt;

  auto argIdxOf = [&](Value v) -> std::optional<unsigned> {
    auto ba = dyn_cast<BlockArgument>(v);
    if (!ba || ba.getOwner() != &calleeFn.getBody().front())
      return std::nullopt;
    unsigned idx = ba.getArgNumber();
    return intArgs.contains(idx) ? std::optional<unsigned>(idx) : std::nullopt;
  };

  llvm::DenseSet<Value> seen;
  SmallVector<Value, 32> work{target};
  unsigned budget = 64;
  while (!work.empty() && budget--) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      auto [base, off] = decomposeBaseOffset(ld.getAddr());
      (void)off;
      if (auto r = argIdxOf(base))
        return r;
      // One-level nested struct pointer: `[load(arg_r + off1) + off2]`.
      if (auto innerLd = base.getDefiningOp<mach::LoadOp>()) {
        auto [ibase, ioff] = decomposeBaseOffset(innerLd.getAddr());
        (void)ioff;
        if (auto r = argIdxOf(ibase))
          return r;
      }
      continue;
    }
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
            arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
            arith::ShRSIOp, arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
            arith::CmpIOp, arith::SelectOp, mach::SliceOp, mach::InsertOp,
            mach::ConcatOp>(op)) {
      for (Value o : op->getOperands())
        if (isa<IntegerType>(o.getType()))
          work.push_back(o);
    }
  }
  return std::nullopt;
}

static common::Convention defaultConvForArch(common::Arch a) {
  switch (a) {
  case common::Arch::X86_64: return common::Convention::SysV;
  case common::Arch::X86_32: return common::Convention::Cdecl;
  case common::Arch::AArch64: return common::Convention::AAPCS64;
  case common::Arch::ARM: return common::Convention::AAPCS;
  }
  return common::Convention::SysV;
}

static std::optional<int64_t> constantSpDelta(Value v, Value entrySp) {
  if (v == entrySp)
    return 0;
  APInt k;
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    if (add.getLhs() == entrySp && matchPattern(add.getRhs(), m_ConstantInt(&k)))
      return k.getSExtValue();
    if (add.getRhs() == entrySp && matchPattern(add.getLhs(), m_ConstantInt(&k)))
      return k.getSExtValue();
  }
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    if (sub.getLhs() == entrySp && matchPattern(sub.getRhs(), m_ConstantInt(&k)))
      return -k.getSExtValue();
  }
  return std::nullopt;
}

static PureCalleeInfo analyzePureCallee(uint64_t calleeAddr, MLIRContext *ctx,
                                        const BinaryImage &image,
                                        const PureCallFoldOptions &opts,
                                        const common::ArchInfo &callerArch) {
  PureCalleeInfo out;
  if (!image.isExecutable(calleeAddr) || image.importAt(calleeAddr))
    return out;
  ScopedDiagnosticHandler silence(ctx, [](Diagnostic &) { return success(); });
  OwningOpRef<ModuleOp> mod = ModuleOp::create(UnknownLoc::get(ctx));
  LiftOptions lopts;
  lopts.maxInstructions = 512;
  lopts.stubUntranslatable = true;
  ResolveOptions ro;
  ro.maxIterations = 6;
  ro.foldPureCalls = false;
  ro.stack.convention = opts.convention;
  ro.mbaPass = opts.mbaPass;
  auto fn = liftFunctionResolved(*mod, image, calleeAddr, "pure_callee", lopts,
                                 ro);
  if (failed(fn))
    return out;
  func::FuncOp calleeFn = *fn;
  const common::ArchInfo *arch = common::archOf(calleeFn);
  if (!arch || arch->arch != callerArch.arch || calleeFn.isExternal() ||
      calleeFn.getNumArguments() != callerArch.numValues)
    return out;

  PassManager pm(ctx);
  auto canon = [&] {
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  };
  canon();
  pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
  PromoteStackOptions po;
  po.convention = opts.convention;
  if (opts.convention != Convention::None)
    pm.addNestedPass<func::FuncOp>(createPruneStatePass(opts.convention));
  pm.addNestedPass<func::FuncOp>(createPromoteStackPass(po));
  canon();
  pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
  canon();
  if (opts.mbaPass) {
    pm.addNestedPass<func::FuncOp>(opts.mbaPass());
    canon();
    pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
    canon();
  }
  if (failed(pm.run(*mod)))
    return out;

  common::ConventionInfo dci =
      common::conventionInfo(defaultConvForArch(arch->arch), arch->arch);

  // Detect a single-block indirect-jump dispatcher thunk whose target depends
  // on fields loaded through an integer argument pointer (e.g. an encrypted
  // stack parameter struct). Call sites can specialize it with the caller's
  // stored struct fields.
  if (calleeFn.getBody().hasOneBlock()) {
    Block &blk = calleeFn.getBody().front();
    if (auto ji = dyn_cast<mach::JumpIndirectOp>(blk.getTerminator());
        ji && !ji->hasAttr("kraftwerk.import") &&
        !matchPattern(ji.getTarget(), m_Constant()) &&
        blk.getOperations().size() <= 160) {
      if (auto jmpAddr = addrOf(ji->getLoc())) {
        if (auto argIdx = findThunkArgIdx(calleeFn, ji.getTarget(), *arch, dci)) {
          out.kind = PureCalleeInfo::ThunkDispatcher;
          out.thunkArgIdx = *argIdx;
          out.thunkJmpAddr = *jmpAddr;
          out.inlineMod = std::move(mod);
          out.inlineFn = calleeFn;
          return out;
        }
      }
    }
  }

  if (opts.onlyThunkDispatchers)
    return out;

  bool hasLoad = false, hasImpure = false;
  unsigned opCount = 0;
  SmallVector<func::ReturnOp, 4> returns;
  calleeFn.walk([&](Operation *op) {
    if (op == calleeFn.getOperation())
      return;
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      returns.push_back(ret);
      return;
    }
    if (isa<mach::LoadOp>(op)) {
      hasLoad = true;
      ++opCount;
      return;
    }
    if (op->getDialect() && op->getDialect()->getNamespace() == "arith") {
      ++opCount;
      return;
    }
    if (isa<cf::BranchOp, cf::CondBranchOp, cf::SwitchOp, mach::SliceOp,
            mach::InsertOp, mach::ConcatOp, mach::FlagOpOp, mach::UndefOp>(op)) {
      ++opCount;
      return;
    }
    hasImpure = true;
  });
  if (hasImpure || returns.empty())
    return out;

  Value entryMem = calleeFn.getArgument(arch->memIdx);
  Value entrySp = calleeFn.getArgument(arch->spIdx);
  std::optional<int64_t> spDelta;
  out.preservedArgs.resize(arch->numValues, true);
  for (func::ReturnOp ret : returns) {
    if (ret.getNumOperands() != arch->numValues)
      return out;
    if (ret.getOperand(arch->memIdx) != entryMem)
      return out;
    auto d = constantSpDelta(ret.getOperand(arch->spIdx), entrySp);
    if (!d || (spDelta && *spDelta != *d))
      return out;
    spDelta = d;
    for (unsigned i = 0; i < arch->numValues; ++i)
      if (ret.getOperand(i) != calleeFn.getArgument(i))
        out.preservedArgs.reset(i);
  }
  out.spDelta = *spDelta;

  if (dci.intRets.empty())
    return out;
  unsigned retIdx = dci.intRets[0];
  unsigned retWidth =
      calleeFn.getArgument(retIdx).getType().getIntOrFloatBitWidth();

  // 1. Direct constant return across every path.
  if (!hasLoad) {
    std::optional<uint64_t> allConst;
    bool ok = true;
    for (func::ReturnOp ret : returns) {
      APInt k;
      if (!matchPattern(ret.getOperand(retIdx), m_ConstantInt(&k)) ||
          k.getBitWidth() > 64) {
        ok = false;
        break;
      }
      uint64_t v = k.getZExtValue();
      if (allConst && *allConst != v) {
        ok = false;
        break;
      }
      allConst = v;
    }
    if (ok && allConst) {
      out.kind = PureCalleeInfo::FullConst;
      out.bits = retWidth;
      out.constVal = *allConst;
      return out;
    }
  }

  // 2. Z3-proven constant (full width, 32-bit, or 8-bit) on a pure MBA.
  unsigned provenLowBits = 0;
  uint64_t provenLowVal = 0;
  if (!hasLoad && returns.size() == 1 && opts.proveConstantValue) {
    OwningOpRef<ModuleOp> copy = ModuleOp::create(UnknownLoc::get(ctx));
    auto clone = cast<func::FuncOp>(calleeFn->clone());
    copy->push_back(clone);
    RewritePatternSet pats(ctx);
    populateMachExpandPatterns(pats);
    GreedyRewriteConfig cfg;
    cfg.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    (void)applyPatternsGreedily(clone, std::move(pats), cfg);
    func::ReturnOp cloneRet;
    clone.walk([&](func::ReturnOp r) { cloneRet = r; });
    if (cloneRet) {
      Value rv = cloneRet.getOperand(retIdx);
      if (auto c = opts.proveConstantValue(rv, 0)) {
        out.kind = PureCalleeInfo::FullConst;
        out.bits = retWidth;
        out.constVal = *c;
        return out;
      }
      if (retWidth > 32) {
        if (auto c = opts.proveConstantValue(rv, 32)) {
          provenLowBits = 32;
          provenLowVal = *c;
        }
      }
      if (!provenLowBits && retWidth > 8) {
        if (auto c = opts.proveConstantValue(rv, 8)) {
          provenLowBits = 8;
          provenLowVal = *c;
        }
      }
    }
  }

  // 3. Tiny single-block pure leaf (e.g. S-box helper or byte-const wrapper):
  // inline its exact ops so constant args from the caller fold through.
  if (calleeFn.getBody().hasOneBlock() && returns.size() == 1 &&
      opCount <= 40) {
    out.kind = PureCalleeInfo::InlineSmall;
    out.bits = provenLowBits;
    out.constVal = provenLowVal;
    out.inlineMod = std::move(mod);
    out.inlineFn = calleeFn;
    return out;
  }

  // 4. Larger pure MBA whose low 32 or 8 bits are proven constant.
  if (provenLowBits) {
    out.kind = PureCalleeInfo::LowBitsConst;
    out.bits = provenLowBits;
    out.constVal = provenLowVal;
    return out;
  }

  return out;
}

static bool memChainDisjointFromCallerSlot(Value mem, Value entryMem,
                                           Value entrySp,
                                           bool slotAboveEntrySp) {
  for (unsigned steps = 0; steps < 64 && mem != entryMem; ++steps) {
    auto st = mem.getDefiningOp<mach::StoreOp>();
    if (!st)
      return false;
    if (!slotAboveEntrySp)
      return false;
    auto ty = dyn_cast<IntegerType>(st.getValue().getType());
    if (!ty || ty.getWidth() % 8 != 0)
      return false;
    int64_t bytes = ty.getWidth() / 8;
    auto [stBase, stOff] = decomposeBaseOffset(st.getAddr());
    if (stBase != entrySp || stOff + bytes > 0)
      return false;
    mem = st.getMem();
  }
  return mem == entryMem;
}

static bool trySpecializeThunkCall(mach::CallOp call, func::FuncOp callerFn,
                                   uint64_t calleeAddr,
                                   const PureCalleeInfo &info,
                                   const BinaryImage &image,
                                   const PureCallFoldOptions &opts,
                                   const common::ArchInfo &arch) {
  if (!info.inlineFn || info.thunkArgIdx >= arch.numValues)
    return false;

  Value callerPtr = call.getArgs()[info.thunkArgIdx];
  auto ptrDecomp = decomposeBaseOffset(callerPtr);
  Value ptrBase = ptrDecomp.first;
  int64_t ptrOff = ptrDecomp.second;
  auto spDecomp = decomposeBaseOffset(call.getArgs()[arch.spIdx]);
  Value spBase = spDecomp.first;
  int64_t callSpOff = spDecomp.second;
  bool ptrIsCallerStack =
      (ptrBase == callerFn.getArgument(arch.spIdx) && spBase == ptrBase &&
       ptrOff >= callSpOff);

  struct CallerField {
    int64_t relOff;
    unsigned bytes;
    Value val;
  };
  SmallVector<CallerField, 16> fields;
  SmallVector<std::pair<int64_t, int64_t>, 16> covered;
  Value curMem = call.getArgs()[arch.memIdx];
  for (unsigned steps = 0; steps < 64; ++steps) {
    auto st = curMem.getDefiningOp<mach::StoreOp>();
    if (!st)
      break;
    curMem = st.getMem();
    auto stTy = dyn_cast<IntegerType>(st.getValue().getType());
    if (!stTy || stTy.getWidth() % 8 != 0)
      break;
    unsigned stBytes = stTy.getWidth() / 8;
    auto [stBase, stOff] = decomposeBaseOffset(st.getAddr());
    if (stBase == ptrBase) {
      int64_t rel = stOff - ptrOff;
      int64_t lo = rel, hi = rel + int64_t(stBytes);
      bool overlaps = false;
      for (auto [clo, chi] : covered)
        if (lo < chi && clo < hi) {
          overlaps = true;
          break;
        }
      if (!overlaps && rel >= -512 && rel <= 512)
        fields.push_back({rel, stBytes, st.getValue()});
      covered.push_back({lo, hi});
    } else if (ptrIsCallerStack && matchPattern(st.getAddr(), m_Constant())) {
      continue;
    } else {
      break;
    }
  }
  if (fields.empty())
    return false;

  MLIRContext *ctx = callerFn.getContext();
  auto substituteEntryLoads = [&](func::FuncOp targetFn,
                                  SmallVectorImpl<Value> &extraCallerVals) {
    Block &entry = targetFn.getBody().front();
    Value calleePtr = entry.getArgument(info.thunkArgIdx);
    Value calleeSp = entry.getArgument(arch.spIdx);
    Value calleeMem = entry.getArgument(arch.memIdx);
    OpBuilder sb(ctx);
    sb.setInsertionPoint(&entry.front());
    IRMapping valMap;

    std::function<Value(Value, unsigned &)> cloneExpr = [&](Value v,
                                                            unsigned &budget) -> Value {
      auto [vb, vo] = decomposeBaseOffset(v);
      if (vb == ptrBase && v.getType() == calleePtr.getType()) {
        if (vo == ptrOff) {
          valMap.map(v, calleePtr);
          return calleePtr;
        }
        auto it = valMap.lookupOrNull(v);
        if (it)
          return it;
        auto ty = cast<IntegerType>(calleePtr.getType());
        Value dc = arith::ConstantOp::create(
            sb, calleePtr.getLoc(), sb.getIntegerAttr(ty, vo - ptrOff));
        Value res = arith::AddIOp::create(sb, calleePtr.getLoc(), calleePtr, dc);
        valMap.map(v, res);
        return res;
      }
      if (Value existing = valMap.lookupOrNull(v))
        return existing;
      APInt k;
      if (matchPattern(v, m_ConstantInt(&k))) {
        Value c = arith::ConstantOp::create(
            sb, calleePtr.getLoc(), sb.getIntegerAttr(v.getType(), k));
        valMap.map(v, c);
        return c;
      }
      if (Operation *op = v.getDefiningOp();
          op && op->getNumResults() == 1 && budget > 0 &&
          isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
              arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
              arith::ShRSIOp, arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
              arith::CmpIOp, arith::SelectOp, mach::SliceOp, mach::InsertOp,
              mach::ConcatOp>(op)) {
        bool allInt = true;
        for (Value o : op->getOperands()) {
          auto ity = dyn_cast<IntegerType>(o.getType());
          if (!ity || ity.getWidth() > 64) {
            allInt = false;
            break;
          }
        }
        if (allInt) {
          --budget;
          for (Value o : op->getOperands())
            (void)cloneExpr(o, budget);
          Operation *cloned = sb.clone(*op, valMap);
          valMap.map(v, cloned->getResult(0));
          return cloned->getResult(0);
        }
      }
      BlockArgument extra =
          entry.addArgument(v.getType(), calleePtr.getLoc());
      extraCallerVals.push_back(v);
      valMap.map(v, extra);
      return extra;
    };

    bool anySubst = false;
    for (int round = 0; round < 2; ++round) {
      bool roundChanged = false;
      SmallVector<mach::LoadOp, 16> loads;
      for (Operation &op : entry)
        if (auto ld = dyn_cast<mach::LoadOp>(op))
          loads.push_back(ld);
      for (mach::LoadOp ld : loads) {
        auto ldTy = dyn_cast<IntegerType>(ld.getType());
        if (!ldTy || ldTy.getWidth() % 8 != 0)
          continue;
        unsigned ldBytes = ldTy.getWidth() / 8;
        auto [ldBase, ldOff] = decomposeBaseOffset(ld.getAddr());
        if (ldBase != calleePtr)
          continue;
        const CallerField *match = nullptr;
        for (const CallerField &f : fields)
          if (f.relOff == ldOff && f.bytes == ldBytes) {
            match = &f;
            break;
          }
        if (!match)
          continue;
        bool aboveEntrySp = ptrIsCallerStack && (ptrOff + ldOff >= callSpOff);
        if (!memChainDisjointFromCallerSlot(ld.getMem(), calleeMem, calleeSp,
                                            aboveEntrySp))
          continue;
        unsigned budget = 64;
        Value repl = cloneExpr(match->val, budget);
        if (repl.getType() != ld.getType())
          continue;
        ld.getResult().replaceAllUsesWith(repl);
        ld.erase();
        roundChanged = true;
        anySubst = true;
      }
      if (!roundChanged)
        break;
    }
    if (!extraCallerVals.empty()) {
      targetFn.setFunctionType(FunctionType::get(
          ctx, entry.getArgumentTypes(), targetFn.getResultTypes()));
    }
    return anySubst;
  };

  ScopedDiagnosticHandler silence(ctx, [](Diagnostic &) { return success(); });

  // 1. Probe the cached entry block to resolve the indirect jump target.
  std::optional<uint64_t> resolvedDst;
  {
    OwningOpRef<ModuleOp> probeMod = ModuleOp::create(UnknownLoc::get(ctx));
    auto probeFn = cast<func::FuncOp>(info.inlineFn->clone());
    probeMod->push_back(probeFn);
    SmallVector<Value, 4> probeExtra;
    if (!substituteEntryLoads(probeFn, probeExtra))
      return false;
    foldSimpleCancellations(probeFn);
    PassManager pm(ctx);
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (failed(pm.run(*probeMod)))
      return false;
    foldSimpleCancellations(probeFn);
    PassManager pm2(ctx);
    pm2.addPass(createCanonicalizerPass());
    pm2.addPass(createCSEPass());
    if (failed(pm2.run(*probeMod)))
      return false;
    if (!probeFn.getBody().hasOneBlock())
      return false;
    auto ji = dyn_cast<mach::JumpIndirectOp>(
        probeFn.getBody().front().getTerminator());
    if (!ji)
      return false;
    APInt dstInt;
    if (matchPattern(ji.getTarget(), m_ConstantInt(&dstInt)) &&
        dstInt.getBitWidth() <= 64) {
      resolvedDst = dstInt.getZExtValue();
    } else if (opts.proveConstantValue) {
      resolvedDst = opts.proveConstantValue(ji.getTarget(), 0);
    }
  }
  if (!resolvedDst || !image.isExecutable(*resolvedDst)) {
    if (getenv("KRAFTWERK_THUNK_DEBUG"))
      llvm::errs() << "thunk 0x" << llvm::utohexstr(calleeAddr)
                   << ": probe did not resolve target\n";
    return false;
  }
  if (getenv("KRAFTWERK_THUNK_DEBUG"))
    llvm::errs() << "thunk 0x" << llvm::utohexstr(calleeAddr)
                 << ": probe resolved -> 0x" << llvm::utohexstr(*resolvedDst)
                 << "\n";

  // 2. Lift the thunk with the resolved jump target, apply the same entry-load
  // substitutions, and simplify it.
  OwningOpRef<ModuleOp> specMod = ModuleOp::create(UnknownLoc::get(ctx));
  LiftOptions lopts;
  lopts.maxInstructions = 512;
  lopts.stubUntranslatable = true;
  lopts.indirectTargets[info.thunkJmpAddr] = {*resolvedDst};
  auto specOrErr =
      liftForImage(*specMod, image, calleeAddr, "thunk_spec", lopts);
  if (failed(specOrErr))
    return false;
  func::FuncOp specFn = *specOrErr;
  if (specFn.isExternal() || specFn.getNumArguments() != arch.numValues)
    return false;

  {
    PassManager prePm(ctx);
    prePm.addPass(createCanonicalizerPass());
    prePm.addPass(createCSEPass());
    if (failed(prePm.run(*specMod)))
      return false;
  }

  SmallVector<Value, 4> specExtra;
  if (!substituteEntryLoads(specFn, specExtra)) {
    if (getenv("KRAFTWERK_THUNK_DEBUG"))
      llvm::errs() << "thunk 0x" << llvm::utohexstr(calleeAddr)
                   << ": spec substituteEntryLoads failed\n";
    return false;
  }
  foldSimpleCancellations(specFn);

  {
    PassManager pm(ctx);
    auto canon = [&] {
      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
    };
    canon();
    pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
    canon();
    if (opts.convention != Convention::None)
      pm.addNestedPass<func::FuncOp>(createPruneStatePass(opts.convention));
    PromoteStackOptions po;
    po.convention = opts.convention;
    for (int r = 0; r < 2; ++r) {
      pm.addNestedPass<func::FuncOp>(createPromoteStackPass(po));
      canon();
      pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
      canon();
    }
    if (opts.mbaPass) {
      pm.addNestedPass<func::FuncOp>(opts.mbaPass());
      canon();
      pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
      pm.addNestedPass<func::FuncOp>(createPromoteStackPass(po));
      canon();
    }
    if (failed(pm.run(*specMod)))
      return false;
    foldSimpleCancellations(specFn);
    PassManager pm2(ctx);
    pm2.addPass(createCanonicalizerPass());
    pm2.addPass(createCSEPass());
    pm2.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
    pm2.addNestedPass<func::FuncOp>(createPromoteStackPass(po));
    pm2.addPass(createCanonicalizerPass());
    pm2.addPass(createCSEPass());
    if (failed(pm2.run(*specMod)))
      return false;
  }

  if (!specFn.getBody().hasOneBlock()) {
    if (getenv("KRAFTWERK_THUNK_DEBUG")) {
      llvm::errs() << "thunk 0x" << llvm::utohexstr(calleeAddr)
                   << ": spec has " << specFn.getBody().getBlocks().size()
                   << " blocks\n";
      specFn.print(llvm::errs());
      llvm::errs() << "\n";
    }
    return false;
  }
  Block &specBlk = specFn.getBody().front();
  Value specEntrySp = specBlk.getArgument(arch.spIdx);
  Value specEntryMem = specBlk.getArgument(arch.memIdx);

  unsigned opCount = 0;
  for (Operation &op : specBlk.without_terminator()) {
    ++opCount;
    if (opCount > 64)
      return false;
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      if (ld.getMem() != specEntryMem)
        return false;
      continue;
    }
    if (op.getDialect() && op.getDialect()->getNamespace() == "arith")
      continue;
    if (isa<mach::SliceOp, mach::InsertOp, mach::ConcatOp, mach::FlagOpOp,
            mach::UndefOp>(op))
      continue;
    return false;
  }

  auto buildMapping = [&]() {
    IRMapping map;
    for (unsigned i = 0; i < arch.numValues; ++i)
      map.map(specBlk.getArgument(i), call.getArgs()[i]);
    for (unsigned k = 0; k < specExtra.size(); ++k)
      map.map(specBlk.getArgument(arch.numValues + k), specExtra[k]);
    return map;
  };

  OpBuilder b(call);
  Location loc = call.getLoc();
  if (auto ji = dyn_cast<mach::JumpIndirectOp>(specBlk.getTerminator())) {
    if (ji.getState().size() != arch.numValues ||
        ji.getState()[arch.spIdx] != specEntrySp ||
        ji.getState()[arch.memIdx] != specEntryMem) {
      if (getenv("KRAFTWERK_THUNK_DEBUG")) {
        llvm::errs() << "thunk 0x" << llvm::utohexstr(calleeAddr)
                     << ": tail-call sp/mem mismatch\n";
        specFn.print(llvm::errs());
        llvm::errs() << "\n";
      }
      return false;
    }
    IRMapping map = buildMapping();
    for (Operation &op : specBlk.without_terminator())
      b.clone(op, map);
    Value newTarget = map.lookupOrDefault(ji.getTarget());
    SmallVector<Value, 72> newArgs;
    newArgs.reserve(arch.numValues);
    for (Value a : ji.getState())
      newArgs.push_back(map.lookupOrDefault(a));
    auto newCall = mach::CallOp::create(b, loc, call.getResultTypes(),
                                        newTarget, newArgs);
    if (auto imp = ji->getAttrOfType<StringAttr>("kraftwerk.import"))
      newCall->setAttr("kraftwerk.import", imp);
    else if (auto ld = newTarget.getDefiningOp<mach::LoadOp>()) {
      APInt slot;
      if (matchPattern(ld.getAddr(), m_ConstantInt(&slot)) &&
          slot.getBitWidth() <= 64)
        if (auto imp = image.importAt(slot.getZExtValue()))
          newCall->setAttr("kraftwerk.import", StringAttr::get(ctx, *imp));
    }
    for (unsigned i = 0; i < arch.numValues; ++i)
      call.getResult(i).replaceAllUsesWith(newCall.getResult(i));
    call.erase();
    return true;
  }

  if (auto ret = dyn_cast<func::ReturnOp>(specBlk.getTerminator())) {
    if (ret.getNumOperands() != arch.numValues)
      return false;
    if (ret.getOperand(arch.memIdx) != specEntryMem)
      return false;
    if (!constantSpDelta(ret.getOperand(arch.spIdx), specEntrySp))
      return false;
    IRMapping map = buildMapping();
    for (Operation &op : specBlk.without_terminator())
      b.clone(op, map);
    for (unsigned i = 0; i < arch.numValues; ++i)
      call.getResult(i).replaceAllUsesWith(
          map.lookupOrDefault(ret.getOperand(i)));
    call.erase();
    return true;
  }

  return false;
}

struct FoldPureCallsPass
    : PassWrapper<FoldPureCallsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldPureCallsPass)

  FoldPureCallsPass(const BinaryImage &image, const PureCallFoldOptions &opts,
                    std::shared_ptr<PureCalleeCache> cache)
      : image(image), opts(opts), cache(std::move(cache)) {}

  StringRef getArgument() const override { return "kraftwerk-fold-pure-calls"; }
  StringRef getDescription() const override {
    return "Fold pure constant-returning callees and inline tiny pure leaves";
  }

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    const common::ArchInfo *arch = common::archOf(fn);
    if (fn.isExternal() || !arch)
      return;
    uint64_t selfEntry = 0;
    if (auto ea = fn->getAttrOfType<IntegerAttr>("kraftwerk.entry"))
      selfEntry = ea.getValue().getZExtValue();

    common::ConventionInfo ci =
        opts.convention != Convention::None
            ? common::conventionInfo(opts.convention, arch->arch)
            : common::conventionInfo(Convention::None, arch->arch);
    common::ConventionInfo dci =
        common::conventionInfo(defaultConvForArch(arch->arch), arch->arch);
    if (dci.intRets.empty())
      return;
    unsigned retIdx = dci.intRets[0];

    SmallVector<mach::CallOp, 8> calls;
    fn.walk([&](mach::CallOp call) {
      if (call.getArgs().size() != arch->numValues ||
          call.getResults().size() != arch->numValues)
        return;
      if (call->hasAttr("kraftwerk.import"))
        return;
      APInt target;
      if (!matchPattern(call.getTarget(), m_ConstantInt(&target)) ||
          target.getBitWidth() > 64)
        return;
      uint64_t addr = target.getZExtValue();
      if (addr == selfEntry)
        return;
      calls.push_back(call);
    });

    if (calls.empty())
      return;

    MLIRContext *ctx = fn.getContext();
    OpBuilder b(ctx);
    for (mach::CallOp call : calls) {
      APInt target;
      if (!matchPattern(call.getTarget(), m_ConstantInt(&target)))
        continue;
      uint64_t addr = target.getZExtValue();
      auto it = cache->find(addr);
      if (it == cache->end()) {
        it = cache
                 ->emplace(addr,
                           analyzePureCallee(addr, ctx, image, opts, *arch))
                 .first;
      }
      PureCalleeInfo &info = it->second;
      if (info.kind == PureCalleeInfo::Impure)
        continue;
      if (info.kind == PureCalleeInfo::ThunkDispatcher) {
        (void)trySpecializeThunkCall(call, fn, addr, info, image, opts, *arch);
        continue;
      }
      if (opts.onlyThunkDispatchers)
        continue;
      if (info.bits && opts.detectedConstants)
        (*opts.detectedConstants)[addr] = {info.bits, info.constVal};

      b.setInsertionPoint(call);
      Location loc = call.getLoc();
      if (info.kind == PureCalleeInfo::InlineSmall) {
        IRMapping map;
        Block &calleeBlk = info.inlineFn.getBody().front();
        for (unsigned i = 0; i < arch->numValues; ++i)
          map.map(calleeBlk.getArgument(i), call.getArgs()[i]);
        auto ret = cast<func::ReturnOp>(calleeBlk.getTerminator());
        for (Operation &op : calleeBlk.without_terminator())
          b.clone(op, map);
        for (unsigned i = 0; i < arch->numValues; ++i)
          call.getResult(i).replaceAllUsesWith(
              map.lookupOrDefault(ret.getOperand(i)));
        call.erase();
        continue;
      }

      // Forward memory, SP (+ delta), every register the callee leaves
      // untouched, and callee-saved regs (under ABI).
      call.getResult(arch->memIdx).replaceAllUsesWith(call.getArgs()[arch->memIdx]);
      Value spOut = call.getArgs()[arch->spIdx];
      if (info.spDelta != 0) {
        auto spTy = cast<IntegerType>(spOut.getType());
        Value dc = arith::ConstantOp::create(
            b, loc, b.getIntegerAttr(spTy, info.spDelta));
        spOut = arith::AddIOp::create(b, loc, spOut, dc);
      }
      call.getResult(arch->spIdx).replaceAllUsesWith(spOut);
      for (unsigned i = 0; i < arch->numValues; ++i) {
        if (i == arch->memIdx || i == arch->spIdx || i == retIdx)
          continue;
        bool preserved =
            i < info.preservedArgs.size() && info.preservedArgs.test(i);
        bool saved = opts.convention != Convention::None &&
                     ci.calleeSaved.test(i);
        if (preserved || saved) {
          call.getResult(i).replaceAllUsesWith(call.getArgs()[i]);
        } else if (info.kind == PureCalleeInfo::FullConst &&
                   opts.convention != Convention::None &&
                   !call.getResult(i).use_empty()) {
          Value u = mach::UndefOp::create(b, loc, call.getResult(i).getType());
          call.getResult(i).replaceAllUsesWith(u);
        }
      }

      if (info.kind == PureCalleeInfo::FullConst) {
        auto retTy = cast<IntegerType>(call.getResult(retIdx).getType());
        Value kc = arith::ConstantOp::create(
            b, loc, b.getIntegerAttr(retTy, info.constVal));
        call.getResult(retIdx).replaceAllUsesWith(kc);
      } else if (info.kind == PureCalleeInfo::LowBitsConst) {
        uint64_t lowMask =
            info.bits >= 64 ? ~0ull : ((1ull << info.bits) - 1);
        SmallVector<Operation *, 8> users(
            call.getResult(retIdx).getUsers().begin(),
            call.getResult(retIdx).getUsers().end());
        for (Operation *u : users) {
          if (auto sl = dyn_cast<mach::SliceOp>(u);
              sl && sl.getOffset() == 0 &&
              sl.getType().getIntOrFloatBitWidth() <= info.bits) {
            auto ty = cast<IntegerType>(sl.getType());
            b.setInsertionPoint(sl);
            uint64_t m = ty.getWidth() >= 64 ? ~0ull
                                             : ((1ull << ty.getWidth()) - 1);
            Value kc = arith::ConstantOp::create(
                b, sl.getLoc(), b.getIntegerAttr(ty, info.constVal & m));
            sl.replaceAllUsesWith(kc);
            sl.erase();
          } else if (auto tr = dyn_cast<arith::TruncIOp>(u);
                     tr && tr.getType().getIntOrFloatBitWidth() <= info.bits) {
            auto ty = cast<IntegerType>(tr.getType());
            b.setInsertionPoint(tr);
            uint64_t m = ty.getWidth() >= 64 ? ~0ull
                                             : ((1ull << ty.getWidth()) - 1);
            Value kc = arith::ConstantOp::create(
                b, tr.getLoc(), b.getIntegerAttr(ty, info.constVal & m));
            tr.replaceAllUsesWith(kc);
            tr.erase();
          } else if (auto an = dyn_cast<arith::AndIOp>(u)) {
            APInt mk;
            if ((an.getLhs() == call.getResult(retIdx) &&
                 matchPattern(an.getRhs(), m_ConstantInt(&mk))) ||
                (an.getRhs() == call.getResult(retIdx) &&
                 matchPattern(an.getLhs(), m_ConstantInt(&mk)))) {
              if (mk.getBitWidth() <= 64 && (mk.getZExtValue() & ~lowMask) == 0) {
                auto ty = cast<IntegerType>(an.getType());
                b.setInsertionPoint(an);
                Value kc = arith::ConstantOp::create(
                    b, an.getLoc(),
                    b.getIntegerAttr(ty, info.constVal & mk.getZExtValue()));
                an.replaceAllUsesWith(kc);
                an.erase();
              }
            }
          }
        }
      }
      if (call.use_empty())
        call.erase();
    }
  }

  const BinaryImage &image;
  PureCallFoldOptions opts;
  std::shared_ptr<PureCalleeCache> cache;
};

void addSimplify(OpPassManager &pm, const BinaryImage &image,
                 const PromoteStackOptions &stack,
                 const std::function<std::unique_ptr<Pass>()> &mbaPass = {},
                 const PureCallFoldOptions *pureCalls = nullptr,
                 std::shared_ptr<PureCalleeCache> pureCache = nullptr) {
  auto canon = [&] {
    pm.addNestedPass<func::FuncOp>(std::make_unique<CanonicalizeKeepCFGPass>());
    pm.addPass(createCSEPass());
  };
  canon();
  if (mbaPass) {
    pm.addNestedPass<func::FuncOp>(mbaPass());
    canon();
  }
  pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
  // With a calling convention, callee-saved registers survive calls (a
  // table index kept in rbx/rbp across a call stays bounded).
  if (stack.convention != Convention::None)
    pm.addNestedPass<func::FuncOp>(createPruneStatePass(stack.convention));
  for (int round = 0; round < 2; ++round) {
    pm.addNestedPass<func::FuncOp>(createPromoteStackPass(stack));
    canon();
    // Addresses that became constant through promotion (a table index
    // spilled to the stack and reloaded) can be read from the image now.
    pm.addNestedPass<func::FuncOp>(createFoldImageLoadsPass(image));
    if (pureCalls && pureCache)
      pm.addNestedPass<func::FuncOp>(
          std::make_unique<FoldPureCallsPass>(image, *pureCalls, pureCache));
    canon();
  }
}

/// Opaque predicates that hold per incoming edge: a condition built from
/// values merged at its block (two contexts entering shared code) has no
/// single value there, but may be the same constant on every edge. The
/// part of the condition computed in `blk` is copied into each live
/// predecessor with the block's arguments replaced by that edge's incoming
/// values, simplified there (folding, store-to-load forwarding) and proven;
/// if it is still open, the same one level further up. Only if every live
/// edge gives the same value is that the condition's value. Works on the
/// prover's throwaway copy: the copies stay there unused.
class EdgeProver {
public:
  using ProveUnder =
      std::function<int(Value, ArrayRef<std::pair<Value, bool>>)>;
  EdgeProver(func::FuncOp fn,
             const std::function<std::optional<bool>(Value)> &prove,
             const ProveUnder &proveUnder, const llvm::DenseSet<Block *> &live)
      : prove(prove), proveUnder(proveUnder), live(live),
        dom(std::make_unique<DominanceInfo>(fn)) {
    MLIRContext *ctx = fn.getContext();
    RewritePatternSet pats(ctx);
    for (Dialect *d : ctx->getLoadedDialects())
      if (d->getNamespace() != cf::ControlFlowDialect::getDialectNamespace())
        d->getCanonicalizationPatterns(pats);
    for (RegisteredOperationName op : ctx->getRegisteredOperations())
      if (op.getDialectNamespace() !=
          cf::ControlFlowDialect::getDialectNamespace())
        op.getCanonicalizationPatterns(pats, ctx);
    patterns = FrozenRewritePatternSet(std::move(pats));
    // Reverse postorder of the blocks.
    SmallVector<Block *> post;
    llvm::DenseSet<Block *> visited;
    SmallVector<std::pair<Block *, unsigned>> stack{{&fn.front(), 0}};
    visited.insert(&fn.front());
    while (!stack.empty()) {
      auto &[blk, i] = stack.back();
      if (i < blk->getNumSuccessors()) {
        Block *s = blk->getSuccessor(i++);
        if (visited.insert(s).second)
          stack.push_back({s, 0});
        continue;
      }
      post.push_back(blk);
      stack.pop_back();
    }
    for (unsigned i = 0; i < post.size(); ++i)
      rpo[post[i]] = post.size() - i;
  }

  /// The value of `cond`, the condition of a branch in `at` to `t`/`f`.
  /// Besides plain path proofs, by induction: if `t` is entered only from
  /// this branch and the condition is false on every path into the merges
  /// that does not come from code only `t` reaches, the branch can never
  /// go to `t` first, so never (the loop back edge through `t` that brings
  /// unknown values in is never taken). Likewise for `f`.
  std::optional<bool> decide(Value cond, unsigned depth, Block *at, Block *t,
                             Block *f, unsigned fullBudget = 64,
                             bool trace = false) {
    tracing = trace;
    maxDepth = depth;
    excluded = nullptr;
    budget = fullBudget;
    if (auto v = known(onEdges(cond, {}, depth)))
      return v;
    for (auto [side, claim] : {std::pair{t, false}, std::pair{f, true}}) {
      if (!side || side == at || side->getSinglePredecessor() != at || t == f)
        continue;
      excluded = side;
      budget = fullBudget;
      if (tracing)
        llvm::errs() << "  by induction, never to " << where(side) << "\n";
      auto v = known(onEdges(cond, {}, depth));
      excluded = nullptr;
      if (v && *v == claim)
        return v;
    }
    // Induction over the branch's own executions: a path back from this
    // execution that reaches code the branch's block dominates passed an
    // earlier execution, whose condition had the claimed value (induction
    // hypothesis). The condition's SSA value there is that execution's, so
    // it becomes a fact. Paths without an earlier execution are the base
    // case. Only a proof of the claim itself counts.
    for (bool c : {false, true}) {
      claimBlock = at;
      claimCond = cond;
      claim = c;
      budget = fullBudget;
      if (tracing)
        llvm::errs() << "  by induction over executions, always " << c << "\n";
      auto v = known(onEdges(cond, {}, depth));
      claim.reset();
      if (v && *v == c)
        return v;
    }
    return std::nullopt;
  }

private:
  /// What a condition is on a set of paths.
  enum class R { Open, False, True, Infeasible };
  using Facts = SmallVector<std::pair<Value, bool>>;

  static std::optional<bool> known(R r) {
    if (r == R::False)
      return false;
    if (r == R::True)
      return true;
    return std::nullopt;
  }
  static std::string where(Block *b) {
    std::string s;
    llvm::raw_string_ostream os(s);
    if (!b->empty())
      b->front().getLoc().print(os);
    return s;
  }
  static std::optional<bool> constant(Value v) {
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return !c.isZero();
    return std::nullopt;
  }

  /// Backwards over the paths into the condition: the latest block (in
  /// reverse postorder) whose arguments the condition or the facts depend
  /// on is substituted per incoming edge (atMerge). Every other block whose
  /// arguments they use comes earlier, so it strictly dominates that block
  /// (its values exist in the predecessors), which is what makes the copy
  /// valid.
  R onEdges(Value cond, const Facts &facts, unsigned depth) {
    llvm::DenseSet<Value> seen;
    SmallVector<Value> work{cond};
    for (auto &f : facts)
      work.push_back(f.first);
    Block *latest = nullptr;
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (!seen.insert(v).second || seen.size() > 20000)
        continue;
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        Block *o = arg.getOwner();
        if (o->isEntryBlock() || !rpo.count(o))
          continue;
        if (!latest || rpo.lookup(o) > rpo.lookup(latest))
          latest = o;
        continue;
      }
      for (Value x : v.getDefiningOp()->getOperands())
        work.push_back(x);
    }
    if (!latest)
      return R::Open;
    return atMerge(cond, facts, latest, depth);
  }

  /// The condition on every live path into `m`, each with the fact its
  /// edge adds (the predecessor's branch went this way).
  R atMerge(Value cond, const Facts &facts, Block *m, unsigned depth) {
    auto stop = [&](const char *why) {
      if (tracing && (depth + 3 >= maxDepth || getenv("KRAFTWERK_EDGE_TRACE_ALL")))
        llvm::errs() << std::string(2 * (maxDepth - depth), ' ') << "merge "
                     << where(m) << ": stop, " << why << "\n";
      return R::Open;
    };
    // Everything the condition and the facts compute from `m` on: ops in
    // `m` or in blocks `m` dominates. Values of strict dominators are
    // leaves.
    llvm::SetVector<Operation *> slice;
    SmallVector<Value> work{cond};
    for (auto &f : facts)
      work.push_back(f.first);
    while (!work.empty()) {
      Value v = work.pop_back_val();
      Operation *d = v.getDefiningOp();
      if (!d) {
        Block *owner = cast<BlockArgument>(v).getOwner();
        if (owner != m && !dom->properlyDominates(owner, m))
          return stop("another merge in between");
        continue;
      }
      Block *db = d->getBlock();
      if (db != m && dom->properlyDominates(db, m))
        continue;
      if (slice.contains(d))
        continue;
      if (db != m && !dom->dominates(m, db))
        return stop("value from beside the merge");
      if (d->getNumRegions() || !isPure(d) || slice.size() > 4000)
        return stop(slice.size() > 4000 ? "slice too big" : "impure op");
      slice.insert(d);
      for (Value o : d->getOperands())
        work.push_back(o);
    }
    // Definitions before uses: by dominance, then by position in a block.
    SmallVector<Operation *> ordered(slice.begin(), slice.end());
    llvm::sort(ordered, [&](Operation *x, Operation *y) {
      if (x->getBlock() == y->getBlock())
        return x->isBeforeInBlock(y);
      return dom->properlyDominates(x->getBlock(), y->getBlock());
    });
    std::optional<bool> agreed;
    unsigned edges = 0;
    for (auto it = m->pred_begin(); it != m->pred_end(); ++it) {
      Block *pred = *it;
      Operation *term = pred->getTerminator();
      if (!live.contains(pred))
        continue; // never executed
      if (Block *only = constantSuccessor(term); only && only != m)
        continue; // this edge is never taken
      if (excluded && dom->dominates(excluded, pred))
        continue; // only after the excluded side ran (see decide)
      if (++edges > 4 || budget == 0)
        return stop(budget == 0 ? "budget" : "more than 4 edges");
      --budget;
      auto br = dyn_cast<BranchOpInterface>(term);
      if (!br)
        return R::Open;
      SuccessorOperands so = br.getSuccessorOperands(it.getSuccessorIndex());
      IRMapping map;
      for (BlockArgument arg : m->getArguments()) {
        Value in = so[arg.getArgNumber()];
        if (!in)
          return R::Open;
        map.map(arg, in);
      }
      OpBuilder b(term);
      SmallVector<Operation *> cloned;
      for (Operation *op : ordered)
        cloned.push_back(b.clone(*op, map));
      // The fact this edge adds: which way the predecessor's branch went.
      Facts next;
      for (auto &[v, val] : facts)
        next.push_back({map.lookupOrDefault(v), val});
      if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
        if (cbr.getTrueDest() != cbr.getFalseDest())
          next.push_back({cbr.getCondition(), cbr.getTrueDest() == m});
      } else if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
        if (auto cases = sw.getCaseValues())
          for (auto [i, v] : llvm::enumerate(cases->getValues<APInt>()))
            if (sw.getCaseDestinations()[i] == m &&
                sw.getDefaultDestination() != m) {
              Value k = arith::ConstantOp::create(
                  b, term->getLoc(), sw.getFlag().getType(),
                  b.getIntegerAttr(sw.getFlag().getType(), v));
              auto eq = arith::CmpIOp::create(b, term->getLoc(),
                                              arith::CmpIPredicate::eq,
                                              sw.getFlag(), k);
              cloned.push_back(eq);
              next.push_back({eq, true});
              break;
            }
      }
      if (claim && dom->dominates(claimBlock, pred)) {
        next.push_back({claimCond, *claim}); // an earlier execution
        if (tracing)
          llvm::errs() << std::string(2 * (maxDepth - depth), ' ')
                       << "  hypothesis added at edge " << where(pred) << " -> "
                       << where(m) << "\n";
      }
      Value c = map.lookupOrDefault(cond);
      // A user that is never removed, so the copies are not dead code.
      SmallVector<Value> held{c};
      for (auto &f : next)
        held.push_back(f.first);
      auto keep = mach::OpaqueOp::create(b, term->getLoc(), b.getI1Type(),
                                         "kraftwerk.keep", held);
      GreedyRewriteConfig cfg;
      cfg.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
      (void)applyOpPatternsGreedily(cloned, patterns, cfg);
      c = keep->getOperand(0);
      // Facts that folded: a false one makes the path impossible.
      Facts live2;
      bool impossible = false;
      for (auto [i, f] : llvm::enumerate(next)) {
        Value v = keep->getOperand(i + 1);
        if (auto k = constant(v)) {
          if (*k != f.second)
            impossible = true;
          continue;
        }
        live2.push_back({v, f.second});
      }
      R r = R::Open;
      if (impossible) {
        r = R::Infeasible;
      } else if (auto k = constant(c)) {
        r = *k ? R::True : R::False;
      } else if (live2.empty() || !proveUnder) {
        if (auto k = prove(c))
          r = *k ? R::True : R::False;
      } else {
        switch (proveUnder(c, live2)) {
        case 0: r = R::False; break;
        case 1: r = R::True; break;
        case 2: r = R::Infeasible; break;
        default: break;
        }
      }
      if (tracing && depth + 2 >= maxDepth)
        llvm::errs() << std::string(2 * (maxDepth - depth), ' ') << "merge "
                     << where(m) << " edge from " << where(pred) << ", "
                     << live2.size() << " facts: "
                     << (r == R::Open ? "open" : r == R::Infeasible ? "infeasible"
                         : r == R::True ? "1" : "0")
                     << " (slice " << ordered.size() << ", budget " << budget
                     << ")\n";
      if (r == R::Open && depth > 0)
        r = onEdges(c, live2, depth - 1);
      if (r == R::Infeasible)
        continue;
      if (r == R::Open)
        return stop("an edge stays open");
      bool v = r == R::True;
      if (agreed && *agreed != v)
        return stop("edges disagree");
      agreed = v;
    }
    if (!agreed)
      return edges ? R::Infeasible : R::Open;
    return *agreed ? R::True : R::False;
  }

  const std::function<std::optional<bool>(Value)> &prove;
  const ProveUnder &proveUnder;
  const llvm::DenseSet<Block *> &live;
  std::unique_ptr<DominanceInfo> dom;
  FrozenRewritePatternSet patterns;
  unsigned budget = 0;
  unsigned maxDepth = 0;
  llvm::DenseMap<Block *, unsigned> rpo;
  Block *excluded = nullptr;
  // Induction over executions (see decide).
  Block *claimBlock = nullptr;
  Value claimCond;
  std::optional<bool> claim;
  bool tracing = false;
};

} // namespace

/// The lifter of the image's architecture.
FailureOr<func::FuncOp> kraftwerk::x86::liftForImage(ModuleOp module,
                                                     const BinaryImage &image,
                                                     uint64_t entry,
                                                     StringRef name,
                                                     const LiftOptions &opts) {
  if (image.arch() == BinaryImage::Arch::AArch64)
    return a64::liftFunction(module, image, entry, name, opts);
#ifdef KRAFTWERK_HAVE_ARM
  if (image.arch() == BinaryImage::Arch::ARM)
    return arm::liftFunction(module, image, entry, name, opts);
#endif
  return liftFunction(module, image, entry, name, opts);
}
static FailureOr<func::FuncOp> liftForArch(ModuleOp module,
                                           const BinaryImage &image,
                                           uint64_t entry, StringRef name,
                                           const LiftOptions &opts) {
  return kraftwerk::x86::liftForImage(module, image, entry, name, opts);
}

std::unique_ptr<Pass>
kraftwerk::x86::createFoldPureCallsPass(const BinaryImage &image,
                                        const PureCallFoldOptions &options) {
  return std::make_unique<FoldPureCallsPass>(
      image, options, std::make_shared<PureCalleeCache>());
}

FailureOr<func::FuncOp> kraftwerk::x86::liftFunctionResolved(
    ModuleOp module, const BinaryImage &image, uint64_t entry, StringRef name,
    const LiftOptions &options, const ResolveOptions &resolve,
    ResolveStats *stats) {
  MLIRContext *ctx = module.getContext();
  LiftOptions opts = options;
  opts.stubUntranslatable = true;
  opts.emitStateWrapper = false;
  ResolveStats local;
  ResolveStats &st = stats ? *stats : local;
  Resolver resolver(image, resolve);
  std::set<uint64_t> revokedBranches;
  unsigned leftReachable = 0;
  bool converged = false;
  // Jumps whose target set was exact in the last iteration (ValueSets).
  std::set<uint64_t> complete;
  auto pureCache = std::make_shared<PureCalleeCache>();
  PureCallFoldOptions pureOpts;
  pureOpts.convention = resolve.stack.convention;
  pureOpts.mbaPass = resolve.mbaPass;
  pureOpts.proveConstantValue = resolve.proveConstantValue;

  for (unsigned iter = 0; iter < resolve.maxIterations; ++iter) {
    if (resolve.cancel && resolve.cancel->load())
      return emitError(UnknownLoc::get(ctx), "resolution cancelled");
    st.iterations = iter + 1;
    auto tLift = std::chrono::steady_clock::now();
    OwningOpRef<ModuleOp> scratch = ModuleOp::create(UnknownLoc::get(ctx));
    LiftOptions::Info info;
    opts.info = &info;
    opts.keepProvenStubs = true;
    opts.retProbes = true; // returns as jumps until shown otherwise
    auto fn = liftForArch(*scratch, image, entry, name, opts);
    opts.keepProvenStubs = false;
    opts.retProbes = false;
    opts.info = nullptr;
    if (failed(fn))
      return failure();
    auto tSimplify = std::chrono::steady_clock::now();
    PassManager pm(ctx);
    // Intermediate resolution passes run on a throwaway scratch module; skip
    // per-pass verifier dominance walks here (the final lifted module is
    // still verified).
    pm.enableVerifier(false);
    if (getenv("KRAFTWERK_RESOLVE_TIMING"))
      pm.enableTiming();
    addSimplify(pm, image, resolve.stack, resolve.mbaPass,
                resolve.foldPureCalls ? &pureOpts : nullptr,
                resolve.foldPureCalls ? pureCache : nullptr);
    if (failed(pm.run(*scratch)))
      return failure();
    auto tAnalyze = std::chrono::steady_clock::now();

    bool changed = false;
    // Proven branches are lifted with their other side as a stub (see
    // LiftOptions::keepProvenStubs); liveness follows their decision.
    llvm::DenseMap<Operation *, Block *> forced;
    {
      std::map<uint64_t, Block *> blockAt;
      for (auto &[blk, a] : info.blockAddrs)
        blockAt[a] = blk;
      for (Block &blk : fn->getBody())
        if (auto br = dyn_cast<cf::CondBranchOp>(blk.getTerminator()))
          if (auto a = addrOf(br->getLoc()); a && opts.branchProven.count(*a))
            if (Block *t = blockAt[opts.branchTaken[*a]];
                t && (t == br.getTrueDest() || t == br.getFalseDest()))
              forced[br] = t;
    }
    llvm::DenseSet<Block *> live = reachable(*fn, forced);
    SmallVector<Block *> liveOrder;
    for (Block &b : fn->getBody())
      if (live.count(&b))
        liveOrder.push_back(&b);
    leftReachable = 0;
    // (A return probe left unresolved is a return in the final lift.)
    auto isRetProbe = [](Operation *op) {
      return op->hasAttr("kraftwerk.ret");
    };
    for (Block *blk : liveOrder)
      if (isa<mach::JumpIndirectOp>(blk->getTerminator()) &&
          !isRetProbe(blk->getTerminator()) &&
          !blk->getTerminator()->hasAttr("kraftwerk.import"))
        ++leftReachable;
    RangeAnalysis ra(*fn, image);
    ValueSets vs(image);
    ValueSets partialVs(image, 256, /*partial=*/true);
    if (const common::ArchInfo *ai = common::archOf(*fn)) {
      vs.setStackPointer(ai->spIdx);
      partialVs.setStackPointer(ai->spIdx);
    }
    static const bool usePartial = !getenv("KRAFTWERK_NO_PARTIAL_VSA");
    std::set<uint64_t> completeNow;
    // Returns that are jumps on this lift (decided per lift like complete
    // target sets: an early lift may not know a call's stack effect yet).
    std::set<uint64_t> retJumpsNow;
    for (Block *blk : liveOrder) {
      Operation *term = blk->getTerminator();
      auto at = addrOf(term->getLoc());
      if (!at)
        continue;
      // A jcc whose condition is constant.
      if (auto br = dyn_cast<cf::CondBranchOp>(term)) {
        Block *only = constantSuccessor(br);
        if (!only || !info.condBranches.count(*at) ||
            opts.branchTaken.count(*at) || revokedBranches.count(*at))
          continue;
        auto dst = info.blockAddrs.find(only);
        if (dst == info.blockAddrs.end())
          continue;
        opts.branchTaken[*at] = dst->second;
        ++st.foldedBranches;
        changed = true;
        continue;
      }
      auto jmp = dyn_cast<mach::JumpIndirectOp>(term);
      if (!jmp)
        continue;
      // A reachable stub of a branch decision: the proof no longer holds.
      if (info.stubs.count(*at)) {
        for (auto &[jcc, untaken] : info.untaken)
          if (untaken == *at && !opts.branchProven.count(jcc) &&
              opts.branchTaken.erase(jcc)) {
            // Never decided again: a revoked decision could otherwise come
            // back while the code that broke it is not lifted, and cycle.
            revokedBranches.insert(jcc);
            ++st.revoked;
            changed = true;
          }
        continue;
      }
      if (!info.indirectJumps.count(*at))
        continue;
      bool isTable = false, isComplete = false;
      std::vector<uint64_t> targets = resolver.targetsOf(
          jmp.getTarget(), blk, ra, isTable, *at, &vs, &isComplete);
      // Nothing else: what the computable paths give (the jump keeps its
      // fallback, so a partial set is never wrong).
      if (targets.empty() && usePartial)
        if (auto set = partialVs.of(jmp.getTarget()); set) {
          for (const APInt &k : *set)
            if (uint64_t t = k.getZExtValue();
                image.isExecutable(t) && !llvm::is_contained(targets, t))
              targets.push_back(t);
          isTable = !targets.empty();
        }
      // A return probe without a complete target set: a real return pops
      // the untouched slot at the entry stack pointer (stack promotion
      // forwards any store to it); anything else is a jump whose other
      // targets are unknown, and stays one.
      if (isRetProbe(jmp) && !isComplete) {
        bool callerReturn = false;
        if (const common::ArchInfo *ai = common::archOf(*fn))
          callerReturn = popsCallerSlot(jmp.getTarget(), ai->spIdx);
        if (getenv("KRAFTWERK_RESOLVE_TARGETS"))
          llvm::errs() << "ret 0x" << llvm::utohexstr(*at)
                       << (callerReturn ? ": returns to the caller\n"
                                        : ": a jump\n");
        if (!callerReturn) {
          retJumpsNow.insert(*at);
          ++leftReachable;
        }
      }
      if (targets.empty()) {
        if (getenv("KRAFTWERK_RESOLVE_TARGETS")) {
          llvm::errs() << "unresolved " << (isRetProbe(jmp) ? "ret" : "jump")
                       << " 0x" << llvm::utohexstr(*at) << ": ";
          jmp.getTarget().print(llvm::errs());
          llvm::errs() << "\n";
        }
        continue;
      }
      if (getenv("KRAFTWERK_RESOLVE_TARGETS")) {
        llvm::errs() << "targets 0x" << llvm::utohexstr(*at)
                     << (isComplete ? " complete" : isTable ? " table" : "")
                     << ":";
        for (uint64_t t : targets)
          llvm::errs() << " " << llvm::utohexstr(t);
        llvm::errs() << "\n";
      }
      if (isComplete) {
        completeNow.insert(*at);
        if (!isRetProbe(jmp))
          --leftReachable; // its default goes away in the final lift
      }
      auto &known = opts.indirectTargets[*at];
      bool added = false;
      for (uint64_t t : targets)
        if (!llvm::is_contained(known, t)) {
          known.push_back(t);
          added = true;
        }
      if (added) {
        changed = true;
        if (isTable)
          ++st.tables;
        else
          ++st.constantTargets;
      }
    }
    if (getenv("KRAFTWERK_VSA_DEBUG"))
      llvm::errs() << "iteration " << iter << ": " << completeNow.size()
                   << " exact target sets\n";
    if (getenv("KRAFTWERK_RESOLVE_PROGRESS")) {
      static auto t0 = std::chrono::steady_clock::now();
      double sec = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
      auto d = [](auto a, auto b) {
        return std::chrono::duration<double>(b - a).count();
      };
      llvm::errs() << llvm::formatv(
          "resolve iteration {0}: {1} blocks, {2} jumps left, {3} targets "
          "known, {4:f1}s (lift {5:f1}s, simplify {6:f1}s, analyses "
          "{7:f1}s)\n",
          iter, info.blockAddrs.size(), leftReachable,
          opts.indirectTargets.size(), sec, d(tLift, tSimplify),
          d(tSimplify, tAnalyze),
          d(tAnalyze, std::chrono::steady_clock::now()));
    }
    complete = std::move(completeNow);
    opts.retJumps = std::move(retJumpsNow); // only the final lift uses it
    // Opaque predicates: conditions that do not fold but are constant for
    // all inputs. The prover sees a copy with mach ops expanded into arith;
    // the copy keeps the block structure (no region simplification), so its
    // blocks map to the original ones by position.
    if (resolve.proveCondition) {
      std::vector<std::pair<uint64_t, cf::CondBranchOp>> cands;
      for (Block *blk : liveOrder)
        if (auto br = dyn_cast<cf::CondBranchOp>(blk->getTerminator()))
          if (auto at = addrOf(br->getLoc());
              at && info.condBranches.count(*at) &&
              (!opts.branchTaken.count(*at) || opts.branchProven.count(*at)) &&
              !revokedBranches.count(*at) && !constantSuccessor(br) &&
              br.getTrueDest() != br.getFalseDest())
            cands.push_back({*at, br}); // new, or a proof to check again
      if (!cands.empty()) {
        OwningOpRef<ModuleOp> copy = ModuleOp::create(UnknownLoc::get(ctx));
        auto clone = cast<func::FuncOp>(fn->getOperation()->clone());
        copy->push_back(clone);
        RewritePatternSet pats(ctx);
        populateMachExpandPatterns(pats);
        GreedyRewriteConfig cfg;
        cfg.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
        (void)applyPatternsGreedily(clone, std::move(pats), cfg);
        llvm::DenseMap<Block *, Block *> toClone;
        for (auto [a, b] : llvm::zip(fn->getBody(), clone.getBody()))
          toClone[&a] = &b;
        llvm::DenseSet<Block *> liveClone;
        for (Block *blk : live)
          if (Block *cb = toClone.lookup(blk))
            liveClone.insert(cb);
        std::optional<EdgeProver> edgeProver;
        for (auto &[at, br] : cands) {
          Block *cb = toClone.lookup(br->getBlock());
          auto cbr = cb ? dyn_cast<cf::CondBranchOp>(cb->getTerminator())
                        : cf::CondBranchOp();
          if (!cbr)
            continue;
          std::optional<bool> v = resolve.proveCondition(cbr.getCondition());
          if (const char *d = getenv("KRAFTWERK_PROVE_DUMP_AT");
              d && v && std::strtoull(d, nullptr, 16) == at) {
            // The condition's cone, operands first.
            llvm::errs() << "proven 0x" << llvm::utohexstr(at) << " -> " << *v
                         << ", iteration " << iter << ":\n";
            llvm::SetVector<Operation *> cone;
            std::function<void(Value)> visit = [&](Value x) {
              Operation *op = x.getDefiningOp();
              if (!op || cone.contains(op) || cone.size() > 400)
                return;
              if (!isa<mach::LoadOp>(op))
                for (Value o : op->getOperands())
                  visit(o);
              cone.insert(op);
            };
            visit(cbr.getCondition());
            OpPrintingFlags fl;
            fl.useLocalScope().enableDebugInfo(true, false);
            for (Operation *op : cone) {
              op->print(llvm::errs(), fl);
              llvm::errs() << "\n";
            }
          }
          if (!v) {
            if (!edgeProver)
              edgeProver.emplace(clone, resolve.proveCondition,
                                 resolve.proveConditionUnder, liveClone);
            static const char *traceAt = getenv("KRAFTWERK_EDGE_TRACE");
            bool trace = traceAt && std::strtoull(traceAt, nullptr, 16) == at;
            static unsigned edgeDepth =
                getenv("KRAFTWERK_EDGE_DEPTH")
                    ? unsigned(atoi(getenv("KRAFTWERK_EDGE_DEPTH")))
                    : 3;
            static unsigned edgeBudget =
                getenv("KRAFTWERK_EDGE_BUDGET")
                    ? unsigned(atoi(getenv("KRAFTWERK_EDGE_BUDGET")))
                    : 64;
            v = edgeProver->decide(cbr.getCondition(), edgeDepth, cb,
                                   cbr.getTrueDest(), cbr.getFalseDest(),
                                   edgeBudget, trace);
            if (trace)
              llvm::errs() << "edge proof of 0x" << llvm::utohexstr(at) << ": "
                           << (v ? (*v ? "1" : "0") : "open") << "\n";
            if (v && getenv("KRAFTWERK_RESOLVE_DEBUG"))
              llvm::errs() << "proven on every edge: 0x"
                           << llvm::utohexstr(at) << " -> " << *v << "\n";
          }
          auto dst = v ? info.blockAddrs.find(*v ? br.getTrueDest()
                                                 : br.getFalseDest())
                       : info.blockAddrs.end();
          if (opts.branchProven.count(at)) {
            // A proof from an earlier, less complete lift (code found
            // since may enter the paths it relied on): it must still hold.
            if (dst != info.blockAddrs.end() &&
                opts.branchTaken[at] == dst->second)
              continue;
            if (getenv("KRAFTWERK_RESOLVE_DEBUG"))
              llvm::errs() << "proof no longer holds: 0x"
                           << llvm::utohexstr(at) << "\n";
            opts.branchTaken.erase(at);
            opts.branchProven.erase(at);
            revokedBranches.insert(at);
            ++st.revoked;
            changed = true;
            continue;
          }
          if (dst == info.blockAddrs.end())
            continue;
          opts.branchTaken[at] = dst->second;
          opts.branchProven.insert(at);
          ++st.provenBranches;
          ++st.foldedBranches;
          changed = true;
        }
      }
    }
    if (changed && iter + 1 == resolve.maxIterations)
      if (const char *dump = getenv("KRAFTWERK_RESOLVE_DUMP")) {
        std::error_code ec;
        llvm::raw_fd_ostream os(dump, ec);
        if (!ec)
          fn->print(os, OpPrintingFlags().enableDebugInfo(true, false));
      }
    if (!changed) {
      // KRAFTWERK_RESOLVE_DEBUG=1: what is left reachable after the last
      // simplification (switch defaults over known targets included).
      if (const char *dump = getenv("KRAFTWERK_RESOLVE_DUMP")) {
        std::error_code ec;
        llvm::raw_fd_ostream os(dump, ec);
        if (!ec)
          fn->print(os, OpPrintingFlags().enableDebugInfo(true, false));
      }
      if (getenv("KRAFTWERK_RESOLVE_DEBUG")) {
        unsigned n = 0;
        for (Block *blk : liveOrder) {
          auto jmp = dyn_cast<mach::JumpIndirectOp>(blk->getTerminator());
          auto at = addrOf(blk->getTerminator()->getLoc());
          if (!jmp || !at)
            continue;
          ++n;
          llvm::errs() << "left 0x" << llvm::utohexstr(*at) << ": ";
          if (info.stubs.count(*at))
            llvm::errs() << "stub";
          else if (info.indirectJumps.count(*at))
            llvm::errs() << "indirect, " << opts.indirectTargets[*at].size()
                         << " known targets";
          else
            llvm::errs() << "other";
          Value t = jmp.getTarget();
          if (Operation *d = t.getDefiningOp()) {
            llvm::errs() << ", target " << d->getName() << "(";
            for (Value o : d->getOperands()) {
              if (Operation *od = o.getDefiningOp())
                llvm::errs() << " " << od->getName();
              else
                llvm::errs() << " arg";
            }
            llvm::errs() << " )";
          }
          else
            llvm::errs() << ", target block argument #"
                         << cast<BlockArgument>(t).getArgNumber();
          llvm::errs() << "\n";
          // Leaves of the merges and selects the target flows through.
          llvm::DenseSet<Value> seen;
          SmallVector<Value> work{t};
          std::set<uint64_t> consts;
          while (!work.empty() && seen.size() < 50000) {
            Value x = work.pop_back_val();
            if (auto k = constOf(x)) {
              consts.insert(uint64_t(*k));
              continue;
            }
            if (!seen.insert(x).second)
              continue;
            if (auto sel = x.getDefiningOp<arith::SelectOp>()) {
              work.push_back(sel.getTrueValue());
              work.push_back(sel.getFalseValue());
              continue;
            }
            auto arg = dyn_cast<BlockArgument>(x);
            if (arg && !arg.getOwner()->isEntryBlock() &&
                !arg.getOwner()->hasNoPredecessors()) {
              Block *b = arg.getOwner();
              for (auto it = b->pred_begin(); it != b->pred_end(); ++it) {
                auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
                Value in = br ? br.getSuccessorOperands(it.getSuccessorIndex())
                                    [arg.getArgNumber()]
                              : Value();
                if (in)
                  work.push_back(in);
                else
                  llvm::errs() << "    leaf: produced operand at "
                               << (*it)->getTerminator()->getName() << "\n";
              }
              continue;
            }
            llvm::errs() << "    leaf: ";
            if (Operation *d = x.getDefiningOp()) {
              auto la = addrOf(d->getLoc());
              llvm::errs() << d->getName() << " at 0x"
                           << llvm::utohexstr(la.value_or(0));
              if (auto ld = dyn_cast<mach::LoadOp>(d)) {
                Affine a;
                if (decompose(ld.getAddr(), 1, a)) {
                  llvm::errs() << " addr " << a.c;
                  for (auto &[v, sc] : a.terms) {
                    llvm::errs() << " + " << sc << "*";
                    if (auto ba = dyn_cast<BlockArgument>(v))
                      llvm::errs() << "arg" << ba.getArgNumber()
                                   << (ba.getOwner()->isEntryBlock() ? "(entry)" : "");
                    else
                      llvm::errs() << v.getDefiningOp()->getName();
                  }
                }
              }
            } else {
              llvm::errs() << "entry argument #"
                           << cast<BlockArgument>(x).getArgNumber();
            }
            llvm::errs() << "\n";
          }
          llvm::errs() << "    constants:";
          for (uint64_t k : consts)
            llvm::errs() << " 0x" << llvm::utohexstr(k);
          llvm::errs() << "\n";
        }
        llvm::errs() << n << " reachable jump_indirect after simplification\n";
      }
      converged = true;
      break;
    }
  }

  // Final lift with everything learnt. Exact target sets were proven on
  // the last iteration's lift, which is the final one only at a fixpoint.
  opts.emitStateWrapper = options.emitStateWrapper;
  if (converged)
    opts.indirectComplete = complete;
  auto fn = liftForArch(module, image, entry, name, opts);
  if (succeeded(fn)) {
    // Counted on the simplified copy of the last iteration, which is the
    // same lift: the raw lift keeps a jump_indirect as the default of every
    // switch and in every stub of a decided branch.
    // (Without a fixpoint the last analysis predates the final options:
    // count the raw jumps.)
    st.unresolved = leftReachable;
    if (!converged) {
      st.unresolved = 0;
      fn->walk([&](mach::JumpIndirectOp j) {
        if (!j->hasAttr("kraftwerk.import"))
          ++st.unresolved;
      });
    }
  }
  st.indirectTargets = opts.indirectTargets;
  st.branchTaken = opts.branchTaken;
  st.branchProven = opts.branchProven;
  return fn;
}
