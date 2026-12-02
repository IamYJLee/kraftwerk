//===- ProveCondition.cpp - Opaque predicates in arith code ---------------===//
//
// proveConstantCondition decides whether an i1 value computed by arith ops
// is the same for every input: its cone (up to 300 ops, eight inputs that
// the cone does not compute itself) is evaluated on sample inputs, and if
// every sample agrees, Z3 must prove the value constant. Used by control
// flow resolution for opaque predicates (Resolve.h, proveCondition); the
// caller expands mach.flag/slice/insert into arith first.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/MBA/MBA.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"

#include <z3++.h>

#include <cstdlib>
#include <random>
#include <set>

using namespace mlir;
using llvm::APInt;

namespace {

unsigned widthOf(Value v) {
  auto t = dyn_cast<IntegerType>(v.getType());
  return t ? t.getWidth() : 0;
}

bool supported(Operation *op) {
  if (!op || op->getNumResults() != 1 || !widthOf(op->getResult(0)))
    return false;
  // Division by a constant other than 0 and -1 (no undefined behaviour).
  if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
    APInt k;
    return matchPattern(op->getOperand(1), m_ConstantInt(&k)) && !k.isZero() && !k.isAllOnes();
  }
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRUIOp,
             arith::ShRSIOp, arith::ExtUIOp, arith::ExtSIOp, arith::TruncIOp,
             arith::CmpIOp, arith::SelectOp, arith::MaxUIOp, arith::MinUIOp,
             arith::MaxSIOp, arith::MinSIOp>(op);
}

struct Cone {
  std::vector<Operation *> ops; // operands first
  std::vector<Value> leaves;
};

bool build(Value root, Cone &c, unsigned maxOps, unsigned maxLeaves,
           std::set<void *> *shared = nullptr) {
  std::set<void *> own;
  std::set<void *> &seen = shared ? *shared : own;
  std::function<bool(Value)> visit = [&](Value v) -> bool {
    if (!seen.insert(v.getAsOpaquePointer()).second)
      return true;
    if (matchPattern(v, m_Constant()))
      return true;
    Operation *op = v.getDefiningOp();
    if (!supported(op)) {
      if (!widthOf(v))
        return false;
      c.leaves.push_back(v);
      return c.leaves.size() <= maxLeaves;
    }
    if (c.ops.size() >= maxOps)
      return false;
    for (Value o : op->getOperands())
      if (!visit(o))
        return false;
    c.ops.push_back(op);
    return true;
  };
  return visit(root);
}

std::optional<APInt> constOf(Value v) {
  APInt k;
  if (matchPattern(v, m_ConstantInt(&k)))
    return k;
  return std::nullopt;
}

std::optional<APInt> evaluate(const Cone &c, Value root,
                              const std::vector<APInt> &in) {
  llvm::DenseMap<Value, APInt> val;
  for (unsigned k = 0; k < c.leaves.size(); ++k)
    val[c.leaves[k]] = in[k];
  auto get = [&](Value v) -> std::optional<APInt> {
    if (auto k = constOf(v))
      return k;
    auto it = val.find(v);
    if (it == val.end())
      return std::nullopt;
    return it->second;
  };
  for (Operation *op : c.ops) {
    unsigned w = widthOf(op->getResult(0));
    auto a = get(op->getOperand(0));
    if (!a)
      return std::nullopt;
    std::optional<APInt> b;
    if (op->getNumOperands() > 1) {
      b = get(op->getOperand(1));
      if (!b)
        return std::nullopt;
    }
    APInt r(w, 0);
    if (isa<arith::AddIOp>(op)) r = *a + *b;
    else if (isa<arith::SubIOp>(op)) r = *a - *b;
    else if (isa<arith::MulIOp>(op)) r = *a * *b;
    else if (isa<arith::DivSIOp>(op)) r = a->sdiv(*b);
    else if (isa<arith::RemSIOp>(op)) r = a->srem(*b);
    else if (isa<arith::AndIOp>(op)) r = *a & *b;
    else if (isa<arith::OrIOp>(op)) r = *a | *b;
    else if (isa<arith::XOrIOp>(op)) r = *a ^ *b;
    else if (isa<arith::ShLIOp, arith::ShRUIOp, arith::ShRSIOp>(op)) {
      if (b->uge(w))
        return std::nullopt; // poison
      r = isa<arith::ShLIOp>(op)    ? a->shl(*b)
          : isa<arith::ShRUIOp>(op) ? a->lshr(*b)
                                    : a->ashr(*b);
    } else if (isa<arith::ExtUIOp>(op)) r = a->zext(w);
    else if (isa<arith::ExtSIOp>(op)) r = a->sext(w);
    else if (isa<arith::TruncIOp>(op)) r = a->trunc(w);
    else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      bool v = false;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq: v = *a == *b; break;
      case arith::CmpIPredicate::ne: v = *a != *b; break;
      case arith::CmpIPredicate::ult: v = a->ult(*b); break;
      case arith::CmpIPredicate::ule: v = a->ule(*b); break;
      case arith::CmpIPredicate::ugt: v = a->ugt(*b); break;
      case arith::CmpIPredicate::uge: v = a->uge(*b); break;
      case arith::CmpIPredicate::slt: v = a->slt(*b); break;
      case arith::CmpIPredicate::sle: v = a->sle(*b); break;
      case arith::CmpIPredicate::sgt: v = a->sgt(*b); break;
      case arith::CmpIPredicate::sge: v = a->sge(*b); break;
      }
      r = APInt(1, v);
    } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      auto f = get(sel.getFalseValue());
      if (!f)
        return std::nullopt;
      r = a->isZero() ? *f : *b;
    } else if (isa<arith::MaxUIOp>(op)) r = llvm::APIntOps::umax(*a, *b);
    else if (isa<arith::MinUIOp>(op)) r = llvm::APIntOps::umin(*a, *b);
    else if (isa<arith::MaxSIOp>(op)) r = llvm::APIntOps::smax(*a, *b);
    else if (isa<arith::MinSIOp>(op)) r = llvm::APIntOps::smin(*a, *b);
    else
      return std::nullopt;
    val[op->getResult(0)] = r;
  }
  return val[root];
}

std::optional<std::vector<z3::expr>>
encodeRoots(z3::context &z, const Cone &c, llvm::ArrayRef<Value> roots,
            const std::vector<z3::expr> &vars);

std::optional<z3::expr> encode(z3::context &z, const Cone &c, Value root,
                               const std::vector<z3::expr> &vars) {
  auto r = encodeRoots(z, c, {root}, vars);
  if (!r)
    return std::nullopt;
  return (*r)[0];
}

std::optional<std::vector<z3::expr>>
encodeRoots(z3::context &z, const Cone &c, llvm::ArrayRef<Value> roots,
            const std::vector<z3::expr> &vars) {
  llvm::DenseMap<Value, unsigned> idx;
  std::vector<z3::expr> terms;
  for (unsigned k = 0; k < c.leaves.size(); ++k) {
    idx[c.leaves[k]] = terms.size();
    terms.push_back(vars[k]);
  }
  auto get = [&](Value v) -> std::optional<z3::expr> {
    if (auto k = constOf(v)) {
      llvm::SmallString<64> s;
      k->toStringUnsigned(s, 10);
      return z.bv_val(s.c_str(), k->getBitWidth());
    }
    auto it = idx.find(v);
    if (it == idx.end())
      return std::nullopt;
    return terms[it->second];
  };
  for (Operation *op : c.ops) {
    unsigned w = widthOf(op->getResult(0));
    auto a = get(op->getOperand(0));
    if (!a)
      return std::nullopt;
    std::optional<z3::expr> b;
    if (op->getNumOperands() > 1) {
      b = get(op->getOperand(1));
      if (!b)
        return std::nullopt;
    }
    std::optional<z3::expr> r;
    if (isa<arith::AddIOp>(op)) r = *a + *b;
    else if (isa<arith::SubIOp>(op)) r = *a - *b;
    else if (isa<arith::MulIOp>(op)) r = *a * *b;
    else if (isa<arith::DivSIOp>(op)) r = *a / *b;
    else if (isa<arith::RemSIOp>(op)) r = z3::srem(*a, *b);
    else if (isa<arith::AndIOp>(op)) r = *a & *b;
    else if (isa<arith::OrIOp>(op)) r = *a | *b;
    else if (isa<arith::XOrIOp>(op)) r = *a ^ *b;
    else if (isa<arith::ShLIOp>(op)) r = z3::shl(*a, *b);
    else if (isa<arith::ShRUIOp>(op)) r = z3::lshr(*a, *b);
    else if (isa<arith::ShRSIOp>(op)) r = z3::ashr(*a, *b);
    else if (isa<arith::ExtUIOp>(op)) r = z3::zext(*a, w - a->get_sort().bv_size());
    else if (isa<arith::ExtSIOp>(op)) r = z3::sext(*a, w - a->get_sort().bv_size());
    else if (isa<arith::TruncIOp>(op)) r = a->extract(w - 1, 0);
    else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      z3::expr cond = z.bool_val(false);
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::eq: cond = *a == *b; break;
      case arith::CmpIPredicate::ne: cond = *a != *b; break;
      case arith::CmpIPredicate::ult: cond = z3::ult(*a, *b); break;
      case arith::CmpIPredicate::ule: cond = z3::ule(*a, *b); break;
      case arith::CmpIPredicate::ugt: cond = z3::ugt(*a, *b); break;
      case arith::CmpIPredicate::uge: cond = z3::uge(*a, *b); break;
      case arith::CmpIPredicate::slt: cond = *a < *b; break;
      case arith::CmpIPredicate::sle: cond = *a <= *b; break;
      case arith::CmpIPredicate::sgt: cond = *a > *b; break;
      case arith::CmpIPredicate::sge: cond = *a >= *b; break;
      }
      r = z3::ite(cond, z.bv_val(1, 1), z.bv_val(0, 1));
    } else if (auto sel = dyn_cast<arith::SelectOp>(op)) {
      auto f = get(sel.getFalseValue());
      if (!f)
        return std::nullopt;
      r = z3::ite(*a == z.bv_val(1, 1), *b, *f);
    } else if (isa<arith::MaxUIOp>(op)) r = z3::ite(z3::ugt(*a, *b), *a, *b);
    else if (isa<arith::MinUIOp>(op)) r = z3::ite(z3::ult(*a, *b), *a, *b);
    else if (isa<arith::MaxSIOp>(op)) r = z3::ite(*a > *b, *a, *b);
    else if (isa<arith::MinSIOp>(op)) r = z3::ite(*a < *b, *a, *b);
    else
      return std::nullopt;
    idx[op->getResult(0)] = terms.size();
    terms.push_back(*r);
  }
  std::vector<z3::expr> out;
  for (Value root : roots) {
    auto e = get(root);
    if (!e)
      return std::nullopt;
    out.push_back(*e);
  }
  return out;
}

std::vector<std::vector<APInt>> samples(const std::vector<unsigned> &widths) {
  std::mt19937_64 rng(0x726573);
  std::vector<std::vector<APInt>> out;
  auto special = [](unsigned w, unsigned k) {
    switch (k % 7) {
    case 0: return APInt(w, 0);
    case 1: return APInt(w, 1, false, true);
    case 2: return APInt::getAllOnes(w);
    case 3: return APInt::getSignedMinValue(w);
    case 4: return APInt::getSignedMaxValue(w);
    case 5: return w > 1 ? APInt(w, 2, false, true) : APInt(w, 0);
    default: return APInt::getAllOnes(w) - 1;
    }
  };
  for (unsigned k = 0; k < 160; ++k) {
    std::vector<APInt> in;
    for (unsigned j = 0; j < widths.size(); ++j) {
      unsigned w = widths[j];
      if (k < 21) {
        in.push_back(special(w, k / (j % 3 + 1) + j));
      } else {
        APInt v(w, 0);
        for (unsigned q = 0; q < (w + 63) / 64; ++q)
          v |= APInt(64, rng()).zextOrTrunc(w).shl(64 * q);
        in.push_back(v);
      }
    }
    out.push_back(std::move(in));
  }
  return out;
}

} // namespace

std::optional<int64_t> kraftwerk::mba::proveStackOffset(
    Value v, const std::function<int(Value, int64_t &)> &leafKind,
    int64_t spBias) {
  static const bool debug = getenv("KRAFTWERK_PROVE_SP_DEBUG") != nullptr;
  auto why = [&](const char *w) -> std::optional<int64_t> {
    if (debug) {
      std::string at;
      llvm::raw_string_ostream os(at);
      v.getLoc().print(os);
      llvm::errs() << "prove-sp " << at << ": " << w << "\n";
    }
    return std::nullopt;
  };
  if (widthOf(v) != 64)
    return why("width");
  Cone c;
  if (!build(v, c, 400, 8) || c.ops.empty())
    return why("cone");
  // Leaves: stack addresses (sp + off) or any value.
  std::vector<int> kind;
  std::vector<int64_t> offs;
  bool anySP = false;
  for (Value l : c.leaves) {
    int64_t off = 0;
    int k = widthOf(l) == 64 ? leafKind(l, off) : 0;
    if (k == 2)
      return why("unknown leaf");
    anySP |= k == 1;
    kind.push_back(k);
    offs.push_back(off);
  }
  if (!anySP)
    return why("no stack leaf");
  // Samples: aligned sp values and arbitrary other leaves; f - sp must be
  // one constant.
  std::mt19937_64 rng(0x737461);
  std::optional<APInt> diff;
  for (unsigned k = 0; k < 96; ++k) {
    uint64_t s = k < 4 ? uint64_t(k) * 0x1111111111111111ull : rng();
    APInt sp(64, (s << 4) + uint64_t(spBias));
    std::vector<APInt> in;
    for (unsigned j = 0; j < c.leaves.size(); ++j) {
      unsigned w = widthOf(c.leaves[j]);
      if (kind[j] == 1)
        in.push_back(sp + APInt(64, uint64_t(offs[j])));
      else
        in.push_back(APInt(64, rng()).zextOrTrunc(w));
    }
    auto r = evaluate(c, v, in);
    if (!r)
      return why("evaluation");
    APInt d = *r - sp;
    if (diff && *diff != d)
      return why("differs on samples");
    diff = d;
  }
  z3::context z;
  z3::expr s = z.bv_const("s", 60);
  z3::expr sp = z3::concat(s, z.bv_val(0, 4)) + z.bv_val(uint64_t(spBias), 64);
  std::vector<z3::expr> vars;
  for (unsigned j = 0; j < c.leaves.size(); ++j) {
    if (kind[j] == 1)
      vars.push_back(sp + z.bv_val(uint64_t(offs[j]), 64));
    else
      vars.push_back(z.bv_const(("l" + std::to_string(j)).c_str(),
                                widthOf(c.leaves[j])));
  }
  auto e = encode(z, c, v, vars);
  if (!e)
    return std::nullopt;
  z3::solver solver(z);
  z3::params p(z);
  p.set("timeout", 2000u);
  solver.set(p);
  solver.add(*e - sp != z.bv_val(diff->getZExtValue(), 64));
  if (solver.check() != z3::unsat)
    return why("not proven");
  why("proven");
  return int64_t(diff->getZExtValue());
}

std::optional<bool> kraftwerk::mba::proveConstantCondition(Value cond) {
  if (widthOf(cond) != 1 || matchPattern(cond, m_Constant()))
    return std::nullopt;
  Cone c;
  static unsigned maxOps = getenv("KRAFTWERK_PROVE_OPS")
                               ? unsigned(atoi(getenv("KRAFTWERK_PROVE_OPS")))
                               : 300;
  static unsigned maxLeaves = getenv("KRAFTWERK_PROVE_LEAVES")
                                  ? unsigned(atoi(getenv("KRAFTWERK_PROVE_LEAVES")))
                                  : 8;
  if (!build(cond, c, maxOps, maxLeaves) || c.ops.size() < 2 || c.leaves.empty())
    return std::nullopt;
  std::vector<unsigned> widths;
  for (Value l : c.leaves)
    widths.push_back(widthOf(l));
  static const bool debug = getenv("KRAFTWERK_PROVE_DEBUG") != nullptr;
  auto report = [&](const char *what) {
    if (!debug || c.ops.size() < 200)
      return;
    std::string at;
    llvm::raw_string_ostream os(at);
    cond.getLoc().print(os);
    llvm::errs() << "prove " << at << ": " << c.ops.size() << " ops, "
                 << c.leaves.size() << " leaves: " << what << "\n";
    if (std::string(what) == "differs")
      for (Value l : c.leaves) {
        llvm::errs() << "    leaf ";
        if (Operation *d = l.getDefiningOp()) {
          d->getLoc().print(llvm::errs());
          llvm::errs() << " " << d->getName();
        } else {
          llvm::errs() << "block argument #" << cast<BlockArgument>(l).getArgNumber();
        }
        llvm::errs() << " : " << l.getType() << "\n";
      }
  };
  std::optional<bool> value;
  for (auto &in : samples(widths)) {
    auto v = evaluate(c, cond, in);
    if (!v)
      return report("evaluation failed"), std::nullopt;
    if (value && *value != v->getBoolValue())
      return report("differs"), std::nullopt;
    value = v->getBoolValue();
  }
  report("same on all samples");
  z3::context z;
  std::vector<z3::expr> vars;
  for (unsigned k = 0; k < widths.size(); ++k)
    vars.push_back(z.bv_const(("c" + std::to_string(k)).c_str(), widths[k]));
  auto e = encode(z, c, cond, vars);
  if (!e)
    return std::nullopt;
  z3::solver s(z);
  z3::params p(z);
  p.set("timeout", 2000u);
  s.set(p);
  s.add(*e != z.bv_val(*value ? 1 : 0, 1));
  if (s.check() != z3::unsat)
    return std::nullopt;
  return value;
}

kraftwerk::mba::PathValue kraftwerk::mba::proveConditionUnder(
    Value cond, llvm::ArrayRef<std::pair<Value, bool>> facts) {
  if (widthOf(cond) != 1)
    return PathValue::Unknown;
  if (auto k = constOf(cond))
    return k->isZero() ? PathValue::False : PathValue::True;
  Cone c;
  std::set<void *> seen;
  SmallVector<Value> roots{cond};
  for (auto &[v, b] : facts) {
    if (widthOf(v) != 1)
      return PathValue::Unknown;
    roots.push_back(v);
  }
  static const bool debug = getenv("KRAFTWERK_PROVE_DEBUG") != nullptr;
  auto report = [&](const char *what) {
    if (!debug)
      return;
    std::string at;
    llvm::raw_string_ostream os(at);
    cond.getLoc().print(os);
    llvm::errs() << "prove-under " << at << ", " << facts.size() << " facts: "
                 << c.ops.size() << " ops, " << c.leaves.size()
                 << " leaves: " << what << "\n";
    if (getenv("KRAFTWERK_PROVE_LEAVES_AT") &&
        at.find(getenv("KRAFTWERK_PROVE_LEAVES_AT")) != std::string::npos)
      for (Value l : c.leaves) {
        llvm::errs() << "    leaf ";
        if (Operation *d = l.getDefiningOp()) {
          d->getLoc().print(llvm::errs());
          llvm::errs() << " " << d->getName();
          if (d->getNumOperands() > 1)
            if (Operation *a = d->getOperand(1).getDefiningOp())
              llvm::errs() << " addr from " << a->getName();
        } else {
          auto ba = cast<BlockArgument>(l);
          llvm::errs() << "block argument #" << ba.getArgNumber() << " of block at ";
          if (!ba.getOwner()->empty())
            ba.getOwner()->front().getLoc().print(llvm::errs());
        }
        llvm::errs() << " : " << l.getType() << "\n";
      }
  };
  for (Value r : roots)
    if (!build(r, c, 3000, 96, &seen))
      return report("cone too big"), PathValue::Unknown;
  std::vector<unsigned> widths;
  for (Value l : c.leaves)
    widths.push_back(widthOf(l));
  z3::context z;
  std::vector<z3::expr> vars;
  for (unsigned k = 0; k < widths.size(); ++k)
    vars.push_back(z.bv_const(("c" + std::to_string(k)).c_str(), widths[k]));
  auto es = encodeRoots(z, c, roots, vars);
  z3::solver s(z);
  z3::params p(z);
  p.set("timeout", 1500u);
  s.set(p);
  if (!es)
    return report("not encodable"), PathValue::Unknown;
  for (unsigned k = 0; k < facts.size(); ++k)
    s.add((*es)[k + 1] == z.bv_val(facts[k].second ? 1 : 0, 1));
  auto check = [&](unsigned v) {
    s.push();
    s.add((*es)[0] == z.bv_val(v, 1));
    z3::check_result r = s.check();
    s.pop();
    return r;
  };
  if (!es)
    return report("not encodable"), PathValue::Unknown;
  z3::check_result one = check(1);
  if (one == z3::unknown)
    return report("timeout (1)"), PathValue::Unknown;
  z3::check_result zero = check(0);
  report(one == z3::sat && zero == z3::sat ? "both possible"
         : zero == z3::unknown             ? "timeout (0)"
                                           : "decided");
  if (one == z3::unsat && zero == z3::unsat)
    return PathValue::Infeasible;
  if (one == z3::unsat && zero == z3::sat)
    return PathValue::False;
  if (zero == z3::unsat && one == z3::sat)
    return PathValue::True;
  return PathValue::Unknown;
}
