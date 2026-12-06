//===- FoldImageLoads.cpp - Constant data from the binary -----------------===//
//
// kraftwerk-fold-image-loads replaces:
//   1. A mach.load whose address is a constant in a read-only segment (or an
//      unwritten address in a memory snapshot) by the bytes stored there.
//   2. A mach.load whose backward slice depends only on a single 8-bit leaf
//      value `x` (0..255) and read-only image tables (e.g. double S-box opaque
//      constants `T2[T1[x] ^ c] == x ^ k` or constant table compositions):
//      evaluated exhaustively across all 256 inputs; if the result is constant,
//      `x ^ k`, `x + k`, `k - x`, or affine `a * x + b` (mod 256), the load is
//      replaced by that exact closed form.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/Passes.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/Common/ArchState.h"
#include "kraftwerk/Target/X86/ImageMemory.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"

#include <array>
#include <optional>

using namespace mlir;
using namespace kraftwerk;

namespace {

static uint64_t maskBits(uint64_t v, unsigned w) {
  return w >= 64 ? v : (v & ((uint64_t(1) << w) - 1));
}

static int64_t signExtend(uint64_t v, unsigned w) {
  if (w >= 64)
    return static_cast<int64_t>(v);
  unsigned shift = 64 - w;
  return static_cast<int64_t>(v << shift) >> shift;
}

/// True if `ty` is an integer type fitting in uint64_t (1..64 bits).
static bool isInt64OrLess(Type ty) {
  auto it = dyn_cast<IntegerType>(ty);
  return it && it.getWidth() <= 64;
}

/// True if `v` is an 8-bit domain value (`i8` or `andi(_, 0xff)` on <=64-bit int).
static bool hasByteDomain(Value v) {
  if (!isInt64OrLess(v.getType()))
    return false;
  if (v.getType().isInteger(8))
    return true;
  if (auto a = v.getDefiningOp<arith::AndIOp>()) {
    APInt k;
    if (matchPattern(a.getRhs(), m_ConstantInt(&k)) && k.getActiveBits() <= 8)
      return true;
    if (matchPattern(a.getLhs(), m_ConstantInt(&k)) && k.getActiveBits() <= 8)
      return true;
  }
  return false;
}

/// True if the defining op of `v` can be evaluated symbolically by the byte-table
/// evaluator (excluding constants, which are handled directly).
static bool isSupportedTableOp(Operation *op) {
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
             arith::ShRSIOp, arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
             arith::CmpIOp, arith::SelectOp, mach::SliceOp, mach::InsertOp,
             mach::LoadOp>(op);
}

/// True if `v`'s backward slice (bounded) contains an 8-bit `mach.load` (an
/// inner S-box lookup like `T1[x]`, as opposed to a 32/64-bit global/pointer
/// load that feeds the byte index).
static bool dependsOnByteLoad(Value root, unsigned budget = 24) {
  SmallVector<Value> work{root};
  DenseSet<Value> seen;
  while (!work.empty() && budget--) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    Operation *op = v.getDefiningOp();
    if (!op)
      continue;
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      if (ld.getType().isInteger(8))
        return true;
      continue;
    }
    if (!isSupportedTableOp(op))
      continue;
    for (Value o : op->getOperands())
      if (isa<IntegerType>(o.getType()))
        work.push_back(o);
  }
  return false;
}

/// Collect a topological slice of ops computing `root` from a single 8-bit
/// `leaf` value (plus constants and read-only `mach.load`s).
static bool collectByteTableSlice(mach::LoadOp root, Value &leaf,
                                  SmallVectorImpl<Operation *> &order) {
  constexpr unsigned kMaxOps = 48;
  DenseSet<Value> visited;
  DenseSet<Value> inStack;
  leaf = Value();

  std::function<bool(Value)> dfs = [&](Value v) -> bool {
    if (!isInt64OrLess(v.getType()))
      return false;
    APInt cst;
    if (matchPattern(v, m_ConstantInt(&cst)))
      return true;
    if (visited.count(v))
      return true;
    if (inStack.count(v))
      return false; // cycle
    if (order.size() >= kMaxOps)
      return false;

    Operation *op = v.getDefiningOp();
    // Stop at any non-load-dependent 8-bit-domain value so we bind the exact
    // byte index leaf (e.g. `mach.slice %x[0] : i64 -> i8` or `andi %x, 0xff`).
    bool canTreatAsLeaf = hasByteDomain(v) && (!op || !isa<mach::LoadOp>(op)) &&
                          !dependsOnByteLoad(v);
    if (canTreatAsLeaf) {
      if (!leaf)
        leaf = v;
      else if (leaf != v)
        return false;
      visited.insert(v);
      return true;
    }

    if (!op || !isSupportedTableOp(op)) {
      return false;
    }

    inStack.insert(v);
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      unsigned w = ld.getType().getIntOrFloatBitWidth();
      if (w != 8 && w != 16 && w != 32 && w != 64)
        return false;
      if (!dfs(ld.getAddr()))
        return false;
    } else {
      for (Value operand : op->getOperands()) {
        if (!dfs(operand))
          return false;
      }
    }
    inStack.erase(v);
    visited.insert(v);
    order.push_back(op);
    return true;
  };

  if (!dfs(root.getResult()))
    return false;
  return static_cast<bool>(leaf);
}

/// Evaluate `order` for a given concrete `leafVal` (0..255), reading all
/// `mach.load`s strictly from read-only image bytes (or unwritten snapshot bytes).
static std::optional<uint64_t>
evalByteTableSlice(const BinaryImage &image, const SmallVectorImpl<Operation *> &order,
                   Value leaf, uint64_t leafVal,
                   DenseMap<Operation *, x86::ChainWrites> &writeCache) {
  DenseMap<Value, uint64_t> env;
  env[leaf] = leafVal;

  auto getVal = [&](Value v) -> std::optional<uint64_t> {
    if (auto it = env.find(v); it != env.end())
      return it->second;
    APInt cst;
    if (matchPattern(v, m_ConstantInt(&cst)) && cst.getActiveBits() <= 64)
      return cst.getZExtValue();
    return std::nullopt;
  };

  for (Operation *op : order) {
    unsigned rw = op->getResult(0).getType().getIntOrFloatBitWidth();
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      auto a = getVal(ld.getAddr());
      if (!a)
        return std::nullopt;
      unsigned nbytes = rw / 8;
      ArrayRef<uint8_t> bytes = image.readOnlyBytes(*a, nbytes);
      if (bytes.empty() && image.isSnapshot()) {
        auto it = writeCache.find(op);
        if (it == writeCache.end())
          it = writeCache.try_emplace(op, x86::writesOn(ld.getMem())).first;
        bytes = x86::imageBytes(image, &it->second, *a, nbytes);
      }
      if (bytes.empty())
        return std::nullopt;
      uint64_t val = 0;
      for (unsigned i = 0; i < nbytes; ++i)
        val |= static_cast<uint64_t>(bytes[i]) << (8 * i);
      env[ld.getResult()] = maskBits(val, rw);
      continue;
    }

    if (auto sl = dyn_cast<mach::SliceOp>(op)) {
      auto src = getVal(sl.getInput());
      if (!src)
        return std::nullopt;
      unsigned lo = sl.getOffset();
      uint64_t shifted = lo >= 64 ? 0 : (*src >> lo);
      env[sl.getResult()] = maskBits(shifted, rw);
      continue;
    }

    if (auto ins = dyn_cast<mach::InsertOp>(op)) {
      auto val = getVal(ins.getValue());
      auto dst = getVal(ins.getDest());
      if (!val || !dst)
        return std::nullopt;
      unsigned vw = ins.getValue().getType().getIntOrFloatBitWidth();
      unsigned lo = ins.getOffset();
      uint64_t fieldMask = maskBits(~uint64_t(0), vw);
      uint64_t cleared = lo >= 64 ? *dst : (*dst & ~(fieldMask << lo));
      uint64_t inserted = lo >= 64 ? 0 : ((maskBits(*val, vw)) << lo);
      env[ins.getResult()] = maskBits(cleared | inserted, rw);
      continue;
    }

    if (auto ext = dyn_cast<arith::ExtUIOp>(op)) {
      auto src = getVal(ext.getIn());
      if (!src)
        return std::nullopt;
      unsigned sw = ext.getIn().getType().getIntOrFloatBitWidth();
      env[ext.getResult()] = maskBits(*src, sw);
      continue;
    }

    if (auto ext = dyn_cast<arith::ExtSIOp>(op)) {
      auto src = getVal(ext.getIn());
      if (!src)
        return std::nullopt;
      unsigned sw = ext.getIn().getType().getIntOrFloatBitWidth();
      env[ext.getResult()] = maskBits(static_cast<uint64_t>(signExtend(*src, sw)), rw);
      continue;
    }

    if (auto tr = dyn_cast<arith::TruncIOp>(op)) {
      auto src = getVal(tr.getIn());
      if (!src)
        return std::nullopt;
      env[tr.getResult()] = maskBits(*src, rw);
      continue;
    }

    if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      auto a = getVal(cmp.getLhs()), b = getVal(cmp.getRhs());
      if (!a || !b)
        return std::nullopt;
      unsigned sw = cmp.getLhs().getType().getIntOrFloatBitWidth();
      uint64_t au = maskBits(*a, sw), bu = maskBits(*b, sw);
      int64_t as = signExtend(*a, sw), bs = signExtend(*b, sw);
      bool r = false;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq:  r = (au == bu); break;
      case arith::CmpIPredicate::ne:  r = (au != bu); break;
      case arith::CmpIPredicate::slt: r = (as < bs); break;
      case arith::CmpIPredicate::sle: r = (as <= bs); break;
      case arith::CmpIPredicate::sgt: r = (as > bs); break;
      case arith::CmpIPredicate::sge: r = (as >= bs); break;
      case arith::CmpIPredicate::ult: r = (au < bu); break;
      case arith::CmpIPredicate::ule: r = (au <= bu); break;
      case arith::CmpIPredicate::ugt: r = (au > bu); break;
      case arith::CmpIPredicate::uge: r = (au >= bu); break;
      }
      env[cmp.getResult()] = r ? 1 : 0;
      continue;
    }

    if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      auto c = getVal(sel.getCondition()), t = getVal(sel.getTrueValue()),
           f = getVal(sel.getFalseValue());
      if (!c || !t || !f)
        return std::nullopt;
      env[sel.getResult()] = maskBits((*c & 1) ? *t : *f, rw);
      continue;
    }

    // Binary arith ops
    auto a = getVal(op->getOperand(0)), b = getVal(op->getOperand(1));
    if (!a || !b)
      return std::nullopt;
    uint64_t x = maskBits(*a, rw), y = maskBits(*b, rw), r = 0;
    if (isa<arith::AddIOp>(op)) r = x + y;
    else if (isa<arith::SubIOp>(op)) r = x - y;
    else if (isa<arith::MulIOp>(op)) r = x * y;
    else if (isa<arith::AndIOp>(op)) r = x & y;
    else if (isa<arith::OrIOp>(op))  r = x | y;
    else if (isa<arith::XOrIOp>(op)) r = x ^ y;
    else if (isa<arith::ShLIOp>(op)) r = y >= rw ? 0 : (x << y);
    else if (isa<arith::ShRUIOp>(op)) r = y >= rw ? 0 : (x >> y);
    else if (isa<arith::ShRSIOp>(op)) r = y >= rw ? 0 : static_cast<uint64_t>(signExtend(x, rw) >> y);
    else return std::nullopt;
    env[op->getResult(0)] = maskBits(r, rw);
  }

  return getVal(order.back()->getResult(0));
}

/// Cast/convert an 8-bit-domain `leaf` value to integer type `targetTy`.
static Value coerceLeaf(OpBuilder &b, Location loc, Value leaf, Type targetTy) {
  if (leaf.getType() == targetTy)
    return leaf;
  unsigned sw = leaf.getType().getIntOrFloatBitWidth();
  unsigned dw = targetTy.getIntOrFloatBitWidth();
  if (dw > sw)
    return arith::ExtUIOp::create(b, loc, targetTy, leaf);
  return arith::TruncIOp::create(b, loc, targetTy, leaf);
}

static bool tryFoldByteTableLoad(const BinaryImage &image, mach::LoadOp ld,
                                 DenseMap<Operation *, x86::ChainWrites> &writeCache) {
  Type resTy = ld.getType();
  if (!isa<IntegerType>(resTy))
    return false;
  unsigned w = resTy.getIntOrFloatBitWidth();
  if (w != 8 && w != 16 && w != 32 && w != 64)
    return false;

  Value leaf;
  SmallVector<Operation *> order;
  if (!collectByteTableSlice(ld, leaf, order))
    return false;

  // Determine the exact domain of `leaf` (normally 0..255; smaller if masked
  // by a constant mask < 0xff).
  uint64_t domainMask = 0xff;
  if (auto a = leaf.getDefiningOp<arith::AndIOp>()) {
    APInt k;
    if (matchPattern(a.getRhs(), m_ConstantInt(&k)) && k.getActiveBits() <= 8)
      domainMask = k.getZExtValue();
    else if (matchPattern(a.getLhs(), m_ConstantInt(&k)) && k.getActiveBits() <= 8)
      domainMask = k.getZExtValue();
  }

  std::array<uint64_t, 256> out{};
  for (uint64_t x = 0; x < 256; ++x) {
    if ((x & ~domainMask) != 0)
      continue;
    auto v = evalByteTableSlice(image, order, leaf, x, writeCache);
    if (!v)
      return false;
    out[x] = *v;
  }

  // 1. Constant across the entire byte domain?
  bool isConst = true;
  uint64_t c0 = out[0];
  for (uint64_t x = 1; x < 256; ++x) {
    if ((x & ~domainMask) != 0) continue;
    if (out[x] != c0) { isConst = false; break; }
  }
  OpBuilder b(ld);
  Location loc = ld.getLoc();
  if (isConst) {
    Value c = arith::ConstantOp::create(b, loc, resTy, b.getIntegerAttr(resTy, APInt(w, c0)));
    ld.getResult().replaceAllUsesWith(c);
    ld.erase();
    return true;
  }

  // Only fold non-constant closed forms for byte-width loads (e.g. S-box pairs
  // `T2[T1[x] ^ c] == x ^ k` or `a * x + b`), where the replacement is tiny
  // and immediately cancels with surrounding arithmetic/XOR.
  if (w != 8 || domainMask != 0xff)
    return false;

  // 2. XOR with constant: out[x] == x ^ k
  uint64_t xorK = out[0];
  bool isXor = true;
  for (uint64_t x = 0; x < 256; ++x) {
    if (out[x] != ((x ^ xorK) & 0xff)) { isXor = false; break; }
  }
  if (isXor) {
    Value lv = coerceLeaf(b, loc, leaf, resTy);
    Value rep = xorK == 0
                    ? lv
                    : Value(arith::XOrIOp::create(
                          b, loc, lv,
                          arith::ConstantOp::create(b, loc, resTy, b.getIntegerAttr(resTy, APInt(8, xorK)))));
    ld.getResult().replaceAllUsesWith(rep);
    ld.erase();
    return true;
  }

  // 3. Affine mod 256: out[x] == (a * x + b) & 0xff (covers x + k, k - x, etc.)
  uint64_t b0 = out[0] & 0xff;
  uint64_t a0 = (out[1] - out[0]) & 0xff;
  bool isAffine = true;
  for (uint64_t x = 0; x < 256; ++x) {
    if (out[x] != ((a0 * x + b0) & 0xff)) { isAffine = false; break; }
  }
  if (isAffine) {
    Value lv = coerceLeaf(b, loc, leaf, resTy);
    Value term = lv;
    if (a0 != 1) {
      Value ca = arith::ConstantOp::create(b, loc, resTy, b.getIntegerAttr(resTy, APInt(8, a0)));
      term = arith::MulIOp::create(b, loc, lv, ca);
    }
    Value rep = term;
    if (b0 != 0) {
      Value cb = arith::ConstantOp::create(b, loc, resTy, b.getIntegerAttr(resTy, APInt(8, b0)));
      rep = arith::AddIOp::create(b, loc, term, cb);
    }
    ld.getResult().replaceAllUsesWith(rep);
    ld.erase();
    return true;
  }

  return false;
}

/// True if `op` is strictly low-bit-preserving: bits [0..k) of its result depend
/// only on bits [0..k) of its operands (for k <= 8).
static bool isLowBitPreserving(Operation *op) {
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
          arith::OrIOp, arith::XOrIOp, arith::ExtUIOp, arith::TruncIOp>(op))
    return true;
  if (auto sl = dyn_cast<mach::SliceOp>(op))
    return sl.getOffset() == 0;
  return false;
}

/// Fold an 8-bit narrowing op (`mach.slice _[0] -> i8` or `arith.trunci _ -> i8`)
/// that cancels an obfuscated S-box / XOR pair down to a constant (e.g.
/// `slice((x ^ (trunci(andi(extui(x), 255)) ^ k)), 0) == k`).
/// Soundness: every op on any path from the single integer `leaf` to `root`
/// is low-bit-preserving (and any `mach.load` in the slice only sees 8-bit
/// masked values), so `root` depends strictly on `leaf & 0xff` for all 2^64
/// values of `leaf`.
static bool tryFoldByteOpaqueConst(const BinaryImage &image, Operation *rootOp,
                                   DenseMap<Operation *, x86::ChainWrites> &writeCache) {
  if (rootOp->getNumResults() != 1 || !hasByteDomain(rootOp->getResult(0)))
    return false;
  if (!isa<mach::SliceOp, arith::TruncIOp, arith::XOrIOp, arith::AndIOp>(rootOp))
    return false;
  if (auto sl = dyn_cast<mach::SliceOp>(rootOp))
    if (sl.getOffset() != 0)
      return false;

  // Quick filter: must involve at least one XOrIOp or LoadOp in its immediate
  // neighborhood so we don't waste time on plain `trunci(x)`.
  bool hasXor = isa<arith::XOrIOp>(rootOp);
  for (Value o : rootOp->getOperands())
    if (o.getDefiningOp<arith::XOrIOp>() || o.getDefiningOp<mach::LoadOp>())
      hasXor = true;
  if (!hasXor)
    return false;

  // Collect backward slice up to a single shared integer `leaf`.
  // Wait: if we see a value `v` that has >=2 uses inside our candidate DAG (a
  // diamond reconvergence like `%31` feeding both `%37` and `%38`!), stopping
  // at `%31` immediately captures the exact cancellation variable!
  constexpr unsigned kMaxOps = 32;
  // First pass: count in-DAG reachable values from rootOp (bounded) to spot
  // reconvergent values (values reached along 2+ distinct paths from rootOp).
  DenseMap<Value, unsigned> reachCount;
  SmallVector<Value> reachOrder;
  {
    SmallVector<Value> stack{rootOp->getResult(0)};
    DenseSet<Operation *> expanded;
    unsigned steps = 0;
    while (!stack.empty() && steps++ < 48) {
      Value v = stack.pop_back_val();
      APInt c;
      if (matchPattern(v, m_ConstantInt(&c)))
        continue;
      if (reachCount[v]++ == 0)
        reachOrder.push_back(v);
      Operation *op = v.getDefiningOp();
      if (!op || !expanded.insert(op).second)
        continue;
      if (isLowBitPreserving(op)) {
        for (Value o : op->getOperands())
          if (isa<IntegerType>(o.getType()))
            stack.push_back(o);
      } else if (auto ld = dyn_cast<mach::LoadOp>(op)) {
        if (ld.getType().isInteger(8))
          stack.push_back(ld.getAddr());
      }
    }
  }

  // Pick a candidate reconvergent `leaf` (reached >= 2 times, integer type 8..64 bits).
  Value leaf;
  for (Value v : reachOrder) {
    unsigned cnt = reachCount[v];
    if (cnt >= 2 && v != rootOp->getResult(0) && isInt64OrLess(v.getType()) &&
        v.getType().getIntOrFloatBitWidth() >= 8) {
      // Prefer the shallowest (closest to rootOp) reconvergent value; break ties
      // deterministically by picking any non-byte-narrowed parent if available.
      if (!leaf || v.getType().getIntOrFloatBitWidth() > leaf.getType().getIntOrFloatBitWidth())
        leaf = v;
    }
  }
  if (!leaf)
    return false;

  // Second pass: verify every path from `rootOp` terminates at constants or
  // `leaf` using ONLY low-bit-preserving ops (or read-only i8 loads whose
  // address only depends on low-byte-masked values).
  SmallVector<Operation *> order;
  DenseSet<Value> visited, inStack;
  std::function<bool(Value, bool)> dfs = [&](Value v, bool mustBeByteBounded) -> bool {
    if (!isInt64OrLess(v.getType()))
      return false;
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return true;
    if (v == leaf)
      return !mustBeByteBounded || v.getType().isInteger(8);
    if (visited.count(v))
      return true;
    if (inStack.count(v) || order.size() >= kMaxOps)
      return false;

    Operation *op = v.getDefiningOp();
    if (!op)
      return false;

    // Once we pass through an `i8` value or `andi(_, 0xff)`, the operand below
    // only contributes its low 8 bits, so `mustBeByteBounded` is satisfied!
    bool nextBounded = mustBeByteBounded;
    if (hasByteDomain(v))
      nextBounded = false;

    inStack.insert(v);
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      if (!ld.getType().isInteger(8))
        return false;
      // The load's address must ONLY depend on `leaf` through a byte mask!
      if (!dfs(ld.getAddr(), /*mustBeByteBounded=*/true))
        return false;
    } else if (isLowBitPreserving(op)) {
      for (Value o : op->getOperands()) {
        if (!dfs(o, nextBounded))
          return false;
      }
    } else {
      return false;
    }
    inStack.erase(v);
    visited.insert(v);
    order.push_back(op);
    return true;
  };

  if (!dfs(rootOp->getResult(0), /*mustBeByteBounded=*/false))
    return false;

  // Evaluate exhaustively for leaf = 0..255!
  std::optional<uint64_t> first;
  for (uint64_t x = 0; x < 256; ++x) {
    auto v = evalByteTableSlice(image, order, leaf, x, writeCache);
    if (!v)
      return false;
    if (!first)
      first = *v;
    else if (*v != *first)
      return false;
  }
  if (!first)
    return false;

  OpBuilder b(rootOp);
  Type ty = rootOp->getResult(0).getType();
  unsigned rw = ty.getIntOrFloatBitWidth();
  Value c = arith::ConstantOp::create(b, rootOp->getLoc(), ty,
                                      b.getIntegerAttr(ty, APInt(rw, *first)));
  rootOp->getResult(0).replaceAllUsesWith(c);
  rootOp->erase();
  return true;
}

/// If `v` has an exact 2-value domain `{v0, v1}` (an `i1`, a 1-bit mask
/// `x & (1 << k)`, or a sign-bit shift `x >>> (w-1)` / `x >>s (w-1)`), return
/// `{v0, v1}` with `v0 == 0` and `v1 != 0`.
static std::optional<std::pair<uint64_t, uint64_t>> binaryLeafDomain(Value v) {
  if (!isInt64OrLess(v.getType()))
    return std::nullopt;
  unsigned w = v.getType().getIntOrFloatBitWidth();
  if (w == 1)
    return std::make_pair(uint64_t(0), uint64_t(1));
  if (auto an = v.getDefiningOp<arith::AndIOp>()) {
    APInt k;
    if ((matchPattern(an.getRhs(), m_ConstantInt(&k)) ||
         matchPattern(an.getLhs(), m_ConstantInt(&k))) &&
        k.getActiveBits() <= 64 && k.popcount() == 1)
      return std::make_pair(uint64_t(0), k.getZExtValue());
  }
  if (auto sh = v.getDefiningOp<arith::ShRUIOp>()) {
    APInt amt;
    if (matchPattern(sh.getRhs(), m_ConstantInt(&amt)) && amt == w - 1)
      return std::make_pair(uint64_t(0), uint64_t(1));
  }
  if (auto sh = v.getDefiningOp<arith::ShRSIOp>()) {
    APInt amt;
    if (matchPattern(sh.getRhs(), m_ConstantInt(&amt)) && amt == w - 1)
      return std::make_pair(uint64_t(0), maskBits(~uint64_t(0), w));
  }
  return std::nullopt;
}

/// Fold a read-only `mach.load` whose address depends on a single 2-valued
/// expression `b` (`i1`, `select`, `x & (1 << k)`, or sign-bit shift):
///   `load(addr(b))` -> `val0 == val1 ? const(val0) : select(b != 0, val1, val0)`
/// This collapses 2-way read-only pointer-table dispatches into plain `select`
/// / `if` branches in both MLIR and Pseudo C.
static bool tryFoldBinarySelectLoad(
    const BinaryImage &image, mach::LoadOp root,
    DenseMap<Operation *, x86::ChainWrites> &writeCache) {
  Type resTy = root.getType();
  if (!isa<IntegerType>(resTy))
    return false;
  unsigned rw = resTy.getIntOrFloatBitWidth();
  if (rw != 8 && rw != 16 && rw != 32 && rw != 64)
    return false;

  constexpr unsigned kMaxOps = 64;
  Value leaf;
  uint64_t leafV0 = 0, leafV1 = 0;
  SmallVector<Operation *> order;
  DenseSet<Value> visited, inStack;

  std::function<bool(Value)> dfs = [&](Value v) -> bool {
    if (!isInt64OrLess(v.getType()))
      return false;
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return c.getActiveBits() <= 64;
    if (v == leaf)
      return true;
    if (visited.count(v))
      return true;
    if (inStack.count(v) || order.size() >= kMaxOps)
      return false;

    if (v != root.getResult()) {
      if (auto dom = binaryLeafDomain(v)) {
        if (!leaf) {
          leaf = v;
          leafV0 = dom->first;
          leafV1 = dom->second;
          return true;
        }
        return false; // more than one binary leaf
      }
    }

    Operation *op = v.getDefiningOp();
    if (!op)
      return false;

    inStack.insert(v);
    if (auto ld = dyn_cast<mach::LoadOp>(op)) {
      unsigned lw = ld.getType().getIntOrFloatBitWidth();
      if (lw != 8 && lw != 16 && lw != 32 && lw != 64)
        return false;
      if (!dfs(ld.getAddr()))
        return false;
    } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      if (!dfs(sel.getCondition()) || !dfs(sel.getTrueValue()) ||
          !dfs(sel.getFalseValue()))
        return false;
    } else if (isa<mach::SliceOp, mach::InsertOp, arith::ExtUIOp, arith::ExtSIOp,
                   arith::TruncIOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
                   arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShLIOp,
                   arith::ShRUIOp, arith::ShRSIOp>(op)) {
      for (Value o : op->getOperands())
        if (!dfs(o))
          return false;
    } else {
      return false;
    }
    inStack.erase(v);
    visited.insert(v);
    order.push_back(op);
    return true;
  };

  if (!dfs(root.getResult()) || !leaf)
    return false;

  auto val0 = evalByteTableSlice(image, order, leaf, leafV0, writeCache);
  auto val1 = evalByteTableSlice(image, order, leaf, leafV1, writeCache);
  if (!val0 || !val1)
    return false;

  OpBuilder b(root);
  Location loc = root.getLoc();
  if (*val0 == *val1) {
    Value c = arith::ConstantOp::create(b, loc, resTy,
                                        b.getIntegerAttr(resTy, APInt(rw, *val0)));
    root.getResult().replaceAllUsesWith(c);
    root.erase();
    return true;
  }

  Value cond = leaf;
  if (!cond.getType().isInteger(1)) {
    Value zero = arith::ConstantOp::create(
        b, loc, cond.getType(), b.getIntegerAttr(cond.getType(), 0));
    cond = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, cond, zero);
  }
  Value c0 = arith::ConstantOp::create(b, loc, resTy,
                                       b.getIntegerAttr(resTy, APInt(rw, *val0)));
  Value c1 = arith::ConstantOp::create(b, loc, resTy,
                                       b.getIntegerAttr(resTy, APInt(rw, *val1)));
  Value sel = arith::SelectOp::create(b, loc, cond, c1, c0);
  root.getResult().replaceAllUsesWith(sel);
  root.erase();
  return true;
}

struct UniqueBiasedHit {
  bool unique = false;
  uint64_t slotAddr = 0;
  uint64_t rawVal = 0;
  uint64_t biasedPtr = 0;
};

struct BiasScanKey {
  uint64_t segAddr;
  uint64_t align8;
  uint64_t bias;
  bool operator<(const BiasScanKey &o) const {
    return std::tie(segAddr, align8, bias) <
           std::tie(o.segAddr, o.align8, o.bias);
  }
};

/// Scan a read-only segment `seg` at 8-byte alignment `align8` for slots whose
/// 64-bit value + `bias` points into a mapped read-only region of `image`.
/// Returns `{unique = true, ...}` only if strictly ONE slot in the entire
/// segment produces a valid read-only pointer.
static UniqueBiasedHit scanUniqueBiasedSlot(
    const BinaryImage &image, const BinaryImage::Segment &seg, uint64_t align8,
    uint64_t bias, std::map<BiasScanKey, UniqueBiasedHit> &cache) {
  BiasScanKey key{seg.addr, align8 & 7, bias};
  if (auto it = cache.find(key); it != cache.end())
    return it->second;

  UniqueBiasedHit hit;
  unsigned count = 0;
  uint64_t start = seg.addr + (((align8 & 7) - (seg.addr & 7)) & 7);
  uint64_t end = seg.addr + seg.bytes.size();
  for (uint64_t slot = start; slot + 8 <= end; slot += 8) {
    ArrayRef<uint8_t> bytes = image.readOnlyBytes(slot, 8);
    if (bytes.size() != 8)
      continue;
    uint64_t raw = 0;
    for (unsigned i = 0; i < 8; ++i)
      raw |= uint64_t(bytes[i]) << (8 * i);
    uint64_t ptr = raw + bias;
    if (!image.readOnlyBytes(ptr, 8).empty()) {
      ++count;
      if (count > 1) {
        hit.unique = false;
        break;
      }
      hit.unique = true;
      hit.slotAddr = slot;
      hit.rawVal = raw;
      hit.biasedPtr = ptr;
    }
  }
  cache.emplace(key, hit);
  return hit;
}

/// Check if `v` (a biased pointer `load(...) + bias`) is dereferenced as the
/// address of a `mach.load` (either directly or after adding an offset).
static bool isDereferencedAsPointer(Value v, unsigned depth = 0) {
  if (depth > 3)
    return false;
  for (OpOperand &use : v.getUses()) {
    Operation *u = use.getOwner();
    if (auto ld = dyn_cast<mach::LoadOp>(u)) {
      if (use.getOperandNumber() == 1) // addr operand
        return true;
    } else if (isa<arith::AddIOp, arith::SubIOp>(u)) {
      if (isDereferencedAsPointer(u->getResult(0), depth + 1))
        return true;
    }
  }
  return false;
}

/// Fold a 2-level biased read-only outer pointer-table load:
///   outer = load(baseConst + (ext(f(x)) << 3))
///   innerBase = outer + biasConst   (biasConst != 0, dereferenced by a load)
/// When strictly ONE 8-byte slot in `baseConst`'s read-only segment produces a
/// valid mapped read-only pointer `*(slot) + biasConst`, any other value of `x`
/// would immediately trap on the inner dereference. We fold `outer` to that
/// unique slot's value and propagate the uniquely solved `x` within blocks
/// dominated by `outer`.
static bool tryFoldUniqueBiasedOuterTable(
    const BinaryImage &image, mach::LoadOp ld,
    std::map<BiasScanKey, UniqueBiasedHit> &biasCache, DominanceInfo &dom) {
  if (!ld.getType().isInteger(64))
    return false;

  // Find a non-zero constant bias added to `ld` whose result is dereferenced.
  std::optional<uint64_t> bias;
  for (Operation *u : ld.getResult().getUsers()) {
    APInt k;
    if (auto add = dyn_cast<arith::AddIOp>(u)) {
      if ((add.getLhs() == ld.getResult() &&
           matchPattern(add.getRhs(), m_ConstantInt(&k))) ||
          (add.getRhs() == ld.getResult() &&
           matchPattern(add.getLhs(), m_ConstantInt(&k)))) {
        if (k.getBitWidth() <= 64 && !k.isZero() &&
            isDereferencedAsPointer(add.getResult())) {
          bias = k.getZExtValue();
          break;
        }
      }
    } else if (auto sub = dyn_cast<arith::SubIOp>(u)) {
      if (sub.getLhs() == ld.getResult() &&
          matchPattern(sub.getRhs(), m_ConstantInt(&k)) &&
          k.getBitWidth() <= 64 && !k.isZero() &&
          isDereferencedAsPointer(sub.getResult())) {
        bias = uint64_t(0) - k.getZExtValue();
        break;
      }
    }
  }
  if (!bias)
    return false;

  // Decompose addr = baseConst + (ext(idxExpr) << 3).
  auto addrAdd = ld.getAddr().getDefiningOp<arith::AddIOp>();
  if (!addrAdd)
    return false;
  APInt baseAP;
  Value scaled;
  if (matchPattern(addrAdd.getLhs(), m_ConstantInt(&baseAP)))
    scaled = addrAdd.getRhs();
  else if (matchPattern(addrAdd.getRhs(), m_ConstantInt(&baseAP)))
    scaled = addrAdd.getLhs();
  else
    return false;
  if (baseAP.getActiveBits() > 64)
    return false;
  uint64_t baseConst = baseAP.getZExtValue();

  auto shl = scaled.getDefiningOp<arith::ShLIOp>();
  APInt shiftAmt;
  if (!shl || !matchPattern(shl.getRhs(), m_ConstantInt(&shiftAmt)) ||
      shiftAmt != 3)
    return false;

  Value extVal = shl.getLhs();
  Value idxExpr = extVal;
  bool isSignedExt = false;
  if (auto e = extVal.getDefiningOp<arith::ExtSIOp>()) {
    idxExpr = e.getIn();
    isSignedExt = true;
  } else if (auto e = extVal.getDefiningOp<arith::ExtUIOp>()) {
    idxExpr = e.getIn();
    isSignedExt = false;
  }
  if (!isInt64OrLess(idxExpr.getType()))
    return false;
  unsigned idxW = idxExpr.getType().getIntOrFloatBitWidth();

  // Locate the read-only segment containing `baseConst`.
  const BinaryImage::Segment *seg = nullptr;
  for (const BinaryImage::Segment &s : image.segments()) {
    if (baseConst >= s.addr && baseConst < s.addr + s.bytes.size()) {
      seg = &s;
      break;
    }
  }
  if (!seg || image.readOnlyBytes(baseConst, 8).empty())
    return false;

  UniqueBiasedHit hit =
      scanUniqueBiasedSlot(image, *seg, baseConst & 7, *bias, biasCache);
  if (!hit.unique)
    return false;

  int64_t diffBytes = int64_t(hit.slotAddr - baseConst);
  if ((diffBytes & 7) != 0)
    return false;
  int64_t delta = diffBytes / 8;
  if (idxW < 64) {
    if (isSignedExt) {
      int64_t lo = -(int64_t(1) << (idxW - 1));
      int64_t hi = (int64_t(1) << (idxW - 1)) - 1;
      if (delta < lo || delta > hi)
        return false;
    } else {
      if (delta < 0 || uint64_t(delta) >= (uint64_t(1) << idxW))
        return false;
    }
  }

  // Invert up to 2 bijective ops on `idxExpr` (`x + c`, `x - c`, `x ^ c`) to
  // recover the underlying runtime key `x` and its unique value `solvedVal`.
  Value key = idxExpr;
  uint64_t solvedVal = maskBits(uint64_t(delta), idxW);
  for (int step = 0; step < 2; ++step) {
    APInt k;
    if (auto add = key.getDefiningOp<arith::AddIOp>()) {
      if (matchPattern(add.getRhs(), m_ConstantInt(&k)) && k.getBitWidth() <= 64) {
        solvedVal = maskBits(solvedVal - k.getZExtValue(), idxW);
        key = add.getLhs();
        continue;
      }
      if (matchPattern(add.getLhs(), m_ConstantInt(&k)) && k.getBitWidth() <= 64) {
        solvedVal = maskBits(solvedVal - k.getZExtValue(), idxW);
        key = add.getRhs();
        continue;
      }
    } else if (auto sub = key.getDefiningOp<arith::SubIOp>()) {
      if (matchPattern(sub.getRhs(), m_ConstantInt(&k)) && k.getBitWidth() <= 64) {
        solvedVal = maskBits(solvedVal + k.getZExtValue(), idxW);
        key = sub.getLhs();
        continue;
      }
      if (matchPattern(sub.getLhs(), m_ConstantInt(&k)) && k.getBitWidth() <= 64) {
        solvedVal = maskBits(k.getZExtValue() - solvedVal, idxW);
        key = sub.getRhs();
        continue;
      }
    } else if (auto xr = key.getDefiningOp<arith::XOrIOp>()) {
      if (matchPattern(xr.getRhs(), m_ConstantInt(&k)) && k.getBitWidth() <= 64) {
        solvedVal = maskBits(solvedVal ^ k.getZExtValue(), idxW);
        key = xr.getLhs();
        continue;
      }
      if (matchPattern(xr.getLhs(), m_ConstantInt(&k)) && k.getBitWidth() <= 64) {
        solvedVal = maskBits(solvedVal ^ k.getZExtValue(), idxW);
        key = xr.getRhs();
        continue;
      }
    }
    break;
  }

  Block *ldBlock = ld->getBlock();
  OpBuilder b(ld);
  Location loc = ld.getLoc();
  Value rawC = arith::ConstantOp::create(
      b, loc, ld.getType(), b.getIntegerAttr(ld.getType(), hit.rawVal));
  ld.getResult().replaceAllUsesWith(rawC);
  ld.erase();

  // Propagate `key == solvedVal` to every use in `ldBlock` (where `ld`
  // unconditionally executed) and blocks dominated by `ldBlock`.
  if (!matchPattern(key, m_Constant())) {
    Type keyTy = key.getType();
    unsigned kw = keyTy.getIntOrFloatBitWidth();
    OpBuilder kb(ldBlock, ldBlock->begin());
    Value keyC = arith::ConstantOp::create(
        kb, loc, keyTy, kb.getIntegerAttr(keyTy, APInt(kw, solvedVal)));
    SmallVector<OpOperand *, 8> toReplace;
    for (OpOperand &use : key.getUses()) {
      Block *ub = use.getOwner()->getBlock();
      if (ub == ldBlock || dom.dominates(ldBlock, ub))
        toReplace.push_back(&use);
    }
    for (OpOperand *u : toReplace)
      u->set(keyC);
  }
  return true;
}

static std::optional<APInt> evalConstAddr(Value v, unsigned depth = 0) {
  if (!v || depth > 8)
    return std::nullopt;
  APInt k;
  if (matchPattern(v, m_ConstantInt(&k)))
    return k.getBitWidth() <= 64 ? std::optional<APInt>(k) : std::nullopt;
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (auto ex = dyn_cast<arith::ExtUIOp>(def)) {
    auto a = evalConstAddr(ex.getIn(), depth + 1);
    unsigned w = ex.getType().getIntOrFloatBitWidth();
    return a && w <= 64 ? std::optional<APInt>(a->zext(w)) : std::nullopt;
  }
  if (auto ex = dyn_cast<arith::ExtSIOp>(def)) {
    auto a = evalConstAddr(ex.getIn(), depth + 1);
    unsigned w = ex.getType().getIntOrFloatBitWidth();
    return a && w <= 64 ? std::optional<APInt>(a->sext(w)) : std::nullopt;
  }
  if (auto tr = dyn_cast<arith::TruncIOp>(def)) {
    auto a = evalConstAddr(tr.getIn(), depth + 1);
    unsigned w = tr.getType().getIntOrFloatBitWidth();
    return a && w <= 64 ? std::optional<APInt>(a->trunc(w)) : std::nullopt;
  }
  if (auto sl = dyn_cast<mach::SliceOp>(def)) {
    auto a = evalConstAddr(sl.getOperand(), depth + 1);
    unsigned w = sl.getType().getIntOrFloatBitWidth();
    unsigned off = sl.getOffset();
    return a && w <= 64 && off + w <= a->getBitWidth()
               ? std::optional<APInt>(a->lshr(off).trunc(w))
               : std::nullopt;
  }
  if (def->getNumOperands() == 2) {
    auto a = evalConstAddr(def->getOperand(0), depth + 1);
    auto b = evalConstAddr(def->getOperand(1), depth + 1);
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
}

struct FoldImageLoadsPass
    : PassWrapper<FoldImageLoadsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldImageLoadsPass)

  explicit FoldImageLoadsPass(const BinaryImage &image) : image(image) {}

  StringRef getArgument() const override { return "kraftwerk-fold-image-loads"; }
  StringRef getDescription() const override {
    return "Fold loads from read-only segments (and 8-bit table compositions) of the lifted binary";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    DenseMap<Operation *, x86::ChainWrites> writeCache;
    DenseMap<Value, x86::ChainWrites> memWriteCache;
    std::map<BiasScanKey, UniqueBiasedHit> biasCache;
    // Apple AArch64 stack-probe helper (`___chkstk_darwin`): probes stack pages
    // and preserves every register and live memory by ABI.
    SmallVector<mach::CallOp> probes;
    getOperation().walk([&](mach::CallOp call) {
      auto imp = call->getAttrOfType<StringAttr>("kraftwerk.import");
      if (!imp)
        return;
      if (imp.getValue().ends_with("__chkstk_darwin") &&
          call.getArgs().size() == call.getResults().size())
        probes.push_back(call);
    });
    for (mach::CallOp call : probes) {
      for (unsigned i = 0; i < call.getNumResults(); ++i)
        call.getResult(i).replaceAllUsesWith(call.getArgs()[i]);
      call.erase();
    }
    DominanceInfo dom(getOperation());
    // Iterate briefly because folding a constant pointer-base load exposes
    // chained pointer addresses and table bases for subsequent folds.
    for (int round = 0; round < 4; ++round) {
      bool changed = false;
      SmallVector<mach::LoadOp> loads;
      getOperation().walk([&](mach::LoadOp ld) { loads.push_back(ld); });
      for (mach::LoadOp ld : loads) {
        if (auto addr = evalConstAddr(ld.getAddr())) {
          unsigned w = ld.getType().getIntOrFloatBitWidth();
          uint64_t a = addr->getZExtValue();
          ArrayRef<uint8_t> bytes = image.readOnlyBytes(a, w / 8);
          if (bytes.empty() && image.isSnapshot()) {
            auto [it, ins] = memWriteCache.try_emplace(ld.getMem());
            if (ins)
              it->second = x86::writesOn(ld.getMem());
            bytes = x86::imageBytes(image, &it->second, a, w / 8);
          }
          if (bytes.empty())
            continue;
          APInt v(w, 0);
          for (unsigned i = 0; i < w / 8; ++i)
            v.insertBits(APInt(8, bytes[i]), 8 * i);
          OpBuilder b(ld);
          Value c = arith::ConstantOp::create(b, ld.getLoc(), ld.getType(),
                                              b.getIntegerAttr(ld.getType(), v));
          ld.getResult().replaceAllUsesWith(c);
          ld.erase();
          changed = true;
          continue;
        }
        if (tryFoldBinarySelectLoad(image, ld, writeCache) ||
            tryFoldUniqueBiasedOuterTable(image, ld, biasCache, dom) ||
            tryFoldByteTableLoad(image, ld, writeCache))
          changed = true;
      }
      // Also fold 8-bit reconvergent XOR/table cancellations (`(x ^ (x ^ k)) & 0xff -> k`)
      // so pointer-table addresses become constant before LLVM lowering.
      SmallVector<Operation *> byteOps;
      getOperation().walk([&](Operation *op) {
        if (op->getNumResults() == 1 && hasByteDomain(op->getResult(0)) &&
            isa<mach::SliceOp, arith::TruncIOp, arith::XOrIOp, arith::AndIOp>(op))
          byteOps.push_back(op);
      });
      for (Operation *op : byteOps) {
        if (tryFoldByteOpaqueConst(image, op, writeCache))
          changed = true;
      }
      if (!changed)
        break;
    }
    // Tag indirect calls and tail jumps whose target load address became a
    // constant import slot after folding (e.g. indexed pointer tables).
    getOperation().walk([&](Operation *op) {
      if (op->hasAttr("kraftwerk.import"))
        return;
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
      if (auto slot = evalConstAddr(ld.getAddr()))
        if (auto imp = image.importAt(slot->getZExtValue()))
          op->setAttr("kraftwerk.import",
                      StringAttr::get(op->getContext(), *imp));
    });
  }

  const BinaryImage &image;
};

} // namespace

std::unique_ptr<Pass>
kraftwerk::x86::createFoldImageLoadsPass(const BinaryImage &image) {
  return std::make_unique<FoldImageLoadsPass>(image);
}
