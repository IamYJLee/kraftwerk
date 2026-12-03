//===- LLVMMBA.cpp - Simplify MBAs in LLVM IR by fitting and proving ------===//
//
// Obfuscators hide simple operations behind carries and wide intermediate
// values (rcr/adc chains become i65 arithmetic, rotates, selects of carry
// bits), which the mach-level SiMBA pass cannot take apart. Here every
// integer expression cone with one or two variable inputs is evaluated on
// sample inputs; when a simple form fits all samples (x ^ c, x + c,
// a*x + c, x & c, x | c, or a*x + b*y + c*(x & y) + d), Z3 must prove it
// equal to the cone for all inputs before it replaces the cone.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/LLVMMBA.h"

#ifdef KRAFTWERK_HAVE_SIMBA

#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Transforms/Utils/Local.h"

#include <z3++.h>

#include "simba/Core.h"

#include <mutex>

#include <map>
#include <random>
#include <set>

using namespace kraftwerk;
using namespace kraftwerk::service;
using llvm::APInt;

namespace {

/// Integers and vectors of integers (element-wise ops are simplified per
/// lane: the lane width is what counts).
bool intLike(llvm::Type *t) { return t->isIntOrIntVectorTy(); }
unsigned laneWidth(llvm::Type *t) { return t->getScalarSizeInBits(); }

/// A constant integer, or a splat vector of one.
const llvm::ConstantInt *constInt(llvm::Value *v) {
  if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(v))
    return ci;
  if (auto *c = llvm::dyn_cast<llvm::Constant>(v))
    if (c->getType()->isVectorTy())
      return llvm::dyn_cast_or_null<llvm::ConstantInt>(c->getSplatValue());
  return nullptr;
}

bool supported(const llvm::Instruction *i) {
  if (!intLike(i->getType()) || laneWidth(i->getType()) > 128)
    return false;
  if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(i)) {
    switch (bo->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::Mul:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::Shl:
    case llvm::Instruction::LShr:
    case llvm::Instruction::AShr:
      return true;
    default:
      return false;
    }
  }
  if (llvm::isa<llvm::ZExtInst, llvm::SExtInst, llvm::TruncInst,
                llvm::ICmpInst, llvm::SelectInst, llvm::FreezeInst>(i))
    return true;
  if (auto *ii = llvm::dyn_cast<llvm::IntrinsicInst>(i)) {
    switch (ii->getIntrinsicID()) {
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr:
    case llvm::Intrinsic::bswap:
    case llvm::Intrinsic::umin:
    case llvm::Intrinsic::umax:
    case llvm::Intrinsic::smin:
    case llvm::Intrinsic::smax:
      return true;
    default:
      return false;
    }
  }
  return false;
}

struct Cone {
  std::vector<llvm::Instruction *> ops; // operands before users
  std::vector<llvm::Value *> leaves;
  bool arith = false, bitwise = false, wide = false;
};

bool buildCone(llvm::Instruction *root, Cone &c, unsigned maxOps) {
  std::set<llvm::Value *> seen;
  std::function<bool(llvm::Value *)> visit = [&](llvm::Value *v) -> bool {
    if (!seen.insert(v).second)
      return true;
    if (llvm::isa<llvm::Constant>(v)) {
      if (constInt(v))
        return true;
      return false; // non-splat vector constants, poison, ...
    }
    auto *i = llvm::dyn_cast<llvm::Instruction>(v);
    // An extension of an outside value is an input itself (the extended
    // value), so narrow inputs can join full-width forms.
    if (i && i != root && llvm::isa<llvm::ZExtInst, llvm::SExtInst, llvm::TruncInst>(i)) {
      auto *src = llvm::dyn_cast<llvm::Instruction>(i->getOperand(0));
      if (!src || !supported(src)) {
        c.leaves.push_back(v);
        return true;
      }
    }
    if (!i || !supported(i) || i->getFunction() != root->getFunction()) {
      if (!intLike(v->getType()))
        return false;
      c.leaves.push_back(v);
      return true;
    }
    if (c.ops.size() >= maxOps)
      return false;
    for (llvm::Value *o : i->operands())
      if (!llvm::isa<llvm::Function>(o) && !visit(o))
        return false;
    c.ops.push_back(i);
    unsigned op = i->getOpcode();
    if (op == llvm::Instruction::Add || op == llvm::Instruction::Sub ||
        op == llvm::Instruction::Mul)
      c.arith = true;
    if (op == llvm::Instruction::And || op == llvm::Instruction::Or ||
        op == llvm::Instruction::Xor || op == llvm::Instruction::LShr ||
        op == llvm::Instruction::AShr || llvm::isa<llvm::SelectInst>(i) ||
        llvm::isa<llvm::IntrinsicInst>(i))
      c.bitwise = true;
    if (laneWidth(i->getType()) > laneWidth(root->getType()))
      c.wide = true;
    return true;
  };
  return visit(root);
}

/// Evaluates the cone with the leaves set to `in`.
std::optional<APInt> evaluate(const Cone &c, llvm::Instruction *root,
                              const std::vector<APInt> &in) {
  llvm::DenseMap<llvm::Value *, APInt> val;
  for (unsigned k = 0; k < c.leaves.size(); ++k)
    val[c.leaves[k]] = in[k];
  auto get = [&](llvm::Value *v) -> std::optional<APInt> {
    if (auto *ci = constInt(v))
      return ci->getValue();
    auto it = val.find(v);
    if (it == val.end())
      return std::nullopt; // poison/undef constants and the like
    return it->second;
  };
  for (llvm::Instruction *i : c.ops) {
    unsigned w = laneWidth(i->getType());
    auto a = get(i->getOperand(0));
    if (!a)
      return std::nullopt;
    APInt r(w, 0);
    if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(i)) {
      auto b = get(bo->getOperand(1));
      if (!b)
        return std::nullopt;
      switch (bo->getOpcode()) {
      case llvm::Instruction::Add: r = *a + *b; break;
      case llvm::Instruction::Sub: r = *a - *b; break;
      case llvm::Instruction::Mul: r = *a * *b; break;
      case llvm::Instruction::And: r = *a & *b; break;
      case llvm::Instruction::Or: r = *a | *b; break;
      case llvm::Instruction::Xor: r = *a ^ *b; break;
      case llvm::Instruction::Shl:
        if (b->uge(w)) return std::nullopt;
        r = a->shl(*b);
        break;
      case llvm::Instruction::LShr:
        if (b->uge(w)) return std::nullopt;
        r = a->lshr(*b);
        break;
      case llvm::Instruction::AShr:
        if (b->uge(w)) return std::nullopt;
        r = a->ashr(*b);
        break;
      default: return std::nullopt;
      }
    } else if (llvm::isa<llvm::ZExtInst>(i)) {
      r = a->zext(w);
    } else if (llvm::isa<llvm::SExtInst>(i)) {
      r = a->sext(w);
    } else if (llvm::isa<llvm::TruncInst>(i)) {
      r = a->trunc(w);
    } else if (llvm::isa<llvm::FreezeInst>(i)) {
      r = *a;
    } else if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(i)) {
      auto b = get(cmp->getOperand(1));
      if (!b)
        return std::nullopt;
      r = APInt(1, llvm::ICmpInst::compare(*a, *b, cmp->getPredicate()));
    } else if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(i)) {
      auto t = get(sel->getTrueValue()), f = get(sel->getFalseValue());
      if (!t || !f)
        return std::nullopt;
      r = a->isZero() ? *f : *t;
    } else if (auto *ii = llvm::dyn_cast<llvm::IntrinsicInst>(i)) {
      switch (ii->getIntrinsicID()) {
      case llvm::Intrinsic::bswap: r = a->byteSwap(); break;
      case llvm::Intrinsic::fshl:
      case llvm::Intrinsic::fshr: {
        auto b = get(ii->getOperand(1)), s = get(ii->getOperand(2));
        if (!b || !s)
          return std::nullopt;
        unsigned sh = unsigned(s->urem(w));
        APInt hi = a->zext(2 * w).shl(w) | b->zext(2 * w);
        r = ii->getIntrinsicID() == llvm::Intrinsic::fshl
                ? hi.shl(sh).lshr(w).trunc(w)
                : hi.lshr(sh).trunc(w);
        break;
      }
      case llvm::Intrinsic::umin:
      case llvm::Intrinsic::umax:
      case llvm::Intrinsic::smin:
      case llvm::Intrinsic::smax: {
        auto b = get(ii->getOperand(1));
        if (!b)
          return std::nullopt;
        auto id = ii->getIntrinsicID();
        r = id == llvm::Intrinsic::umin   ? llvm::APIntOps::umin(*a, *b)
            : id == llvm::Intrinsic::umax ? llvm::APIntOps::umax(*a, *b)
            : id == llvm::Intrinsic::smin ? llvm::APIntOps::smin(*a, *b)
                                          : llvm::APIntOps::smax(*a, *b);
        break;
      }
      default: return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
    val[i] = r;
  }
  return val[root];
}

/// The cone as a Z3 bit-vector term over the leaves `vars`.
std::optional<z3::expr>
encode(z3::context &z, const Cone &c, llvm::Instruction *root,
       const std::vector<z3::expr> &vars,
       const std::map<llvm::Value *, z3::expr> *overrides = nullptr) {
  llvm::DenseMap<llvm::Value *, unsigned> idx;
  std::vector<z3::expr> terms;
  for (unsigned k = 0; k < c.leaves.size(); ++k) {
    idx[c.leaves[k]] = terms.size();
    terms.push_back(vars[k]);
  }
  auto get = [&](llvm::Value *v) -> std::optional<z3::expr> {
    if (auto *ci = constInt(v)) {
      llvm::SmallString<64> s;
      ci->getValue().toStringUnsigned(s, 10);
      return z.bv_val(s.c_str(), ci->getBitWidth());
    }
    auto it = idx.find(v);
    if (it == idx.end())
      return std::nullopt;
    return terms[it->second];
  };
  for (llvm::Instruction *i : c.ops) {
    unsigned w = laneWidth(i->getType());
    if (overrides)
      if (auto it = overrides->find(i); it != overrides->end()) {
        idx[i] = terms.size();
        terms.push_back(it->second);
        continue;
      }
    auto a = get(i->getOperand(0));
    if (!a)
      return std::nullopt;
    std::optional<z3::expr> r;
    if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(i)) {
      auto b = get(bo->getOperand(1));
      if (!b)
        return std::nullopt;
      switch (bo->getOpcode()) {
      case llvm::Instruction::Add: r = *a + *b; break;
      case llvm::Instruction::Sub: r = *a - *b; break;
      case llvm::Instruction::Mul: r = *a * *b; break;
      case llvm::Instruction::And: r = *a & *b; break;
      case llvm::Instruction::Or: r = *a | *b; break;
      case llvm::Instruction::Xor: r = *a ^ *b; break;
      case llvm::Instruction::Shl: r = z3::shl(*a, *b); break;
      case llvm::Instruction::LShr: r = z3::lshr(*a, *b); break;
      case llvm::Instruction::AShr: r = z3::ashr(*a, *b); break;
      default: return std::nullopt;
      }
    } else if (llvm::isa<llvm::ZExtInst>(i)) {
      r = z3::zext(*a, w - a->get_sort().bv_size());
    } else if (llvm::isa<llvm::SExtInst>(i)) {
      r = z3::sext(*a, w - a->get_sort().bv_size());
    } else if (llvm::isa<llvm::TruncInst>(i)) {
      r = a->extract(w - 1, 0);
    } else if (llvm::isa<llvm::FreezeInst>(i)) {
      r = *a;
    } else if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(i)) {
      auto b = get(cmp->getOperand(1));
      if (!b)
        return std::nullopt;
      z3::expr cond = z.bool_val(false);
      switch (cmp->getPredicate()) {
      case llvm::CmpInst::ICMP_EQ: cond = *a == *b; break;
      case llvm::CmpInst::ICMP_NE: cond = *a != *b; break;
      case llvm::CmpInst::ICMP_ULT: cond = z3::ult(*a, *b); break;
      case llvm::CmpInst::ICMP_ULE: cond = z3::ule(*a, *b); break;
      case llvm::CmpInst::ICMP_UGT: cond = z3::ugt(*a, *b); break;
      case llvm::CmpInst::ICMP_UGE: cond = z3::uge(*a, *b); break;
      case llvm::CmpInst::ICMP_SLT: cond = *a < *b; break;
      case llvm::CmpInst::ICMP_SLE: cond = *a <= *b; break;
      case llvm::CmpInst::ICMP_SGT: cond = *a > *b; break;
      case llvm::CmpInst::ICMP_SGE: cond = *a >= *b; break;
      default: return std::nullopt;
      }
      r = z3::ite(cond, z.bv_val(1, 1), z.bv_val(0, 1));
    } else if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(i)) {
      auto t = get(sel->getTrueValue()), f = get(sel->getFalseValue());
      if (!t || !f)
        return std::nullopt;
      r = z3::ite(*a == z.bv_val(1, 1), *t, *f);
    } else if (auto *ii = llvm::dyn_cast<llvm::IntrinsicInst>(i)) {
      switch (ii->getIntrinsicID()) {
      case llvm::Intrinsic::bswap: {
        z3::expr acc = a->extract(7, 0);
        for (unsigned k = 1; k < w / 8; ++k)
          acc = z3::concat(acc, a->extract(8 * k + 7, 8 * k));
        r = acc;
        break;
      }
      case llvm::Intrinsic::fshl:
      case llvm::Intrinsic::fshr: {
        auto b = get(ii->getOperand(1)), s = get(ii->getOperand(2));
        if (!b || !s)
          return std::nullopt;
        z3::expr cat = z3::concat(*a, *b);
        z3::expr sh = z3::zext(z3::urem(*s, z.bv_val(w, w)), w);
        r = ii->getIntrinsicID() == llvm::Intrinsic::fshl
                ? z3::shl(cat, sh).extract(2 * w - 1, w)
                : z3::lshr(cat, sh).extract(w - 1, 0);
        break;
      }
      case llvm::Intrinsic::umin:
      case llvm::Intrinsic::umax:
      case llvm::Intrinsic::smin:
      case llvm::Intrinsic::smax: {
        auto b = get(ii->getOperand(1));
        if (!b)
          return std::nullopt;
        auto id = ii->getIntrinsicID();
        z3::expr lt = id == llvm::Intrinsic::umin || id == llvm::Intrinsic::umax
                          ? z3::ult(*a, *b)
                          : *a < *b;
        bool takeA = id == llvm::Intrinsic::umin || id == llvm::Intrinsic::smin;
        r = takeA ? z3::ite(lt, *a, *b) : z3::ite(lt, *b, *a);
        break;
      }
      default: return std::nullopt;
      }
    } else {
      return std::nullopt;
    }
    idx[i] = terms.size();
    terms.push_back(*r);
  }
  return terms[idx[root]];
}

/// Affine parts of a one-input cone: values a*x + b of the input x
/// (through add, sub, mul and shl by constants, and not). Bit-vector
/// solvers struggle with multiplications such as ~x * 1234 next to
/// x * -1234 + 46048; if every affine value an operation that is not affine
/// uses has the same slope a, they are y + b for one fresh y (= a*x), and a
/// proof for all y covers all x. Returns the cone over y with those values
/// replaced (`overrides`) and the slope, or nothing.
std::optional<APInt> affineFrontier(z3::context &z, const Cone &c,
                                    llvm::Instruction *root, z3::expr y,
                                    std::map<llvm::Value *, z3::expr> &overrides) {
  if (c.leaves.size() != 1 || !root->getType()->isIntegerTy())
    return std::nullopt;
  unsigned w = root->getType()->getIntegerBitWidth();
  llvm::Value *x = c.leaves[0];
  if (x->getType() != root->getType())
    return std::nullopt;
  std::map<llvm::Value *, std::pair<APInt, APInt>> aff; // v = a*x + b
  aff.emplace(x, std::make_pair(APInt(w, 1), APInt(w, 0)));
  auto affOf = [&](llvm::Value *v) -> std::optional<std::pair<APInt, APInt>> {
    if (auto *ci = constInt(v); ci && ci->getBitWidth() == w)
      return std::make_pair(APInt(w, 0), ci->getValue());
    auto it = aff.find(v);
    if (it == aff.end())
      return std::nullopt;
    return it->second;
  };
  for (llvm::Instruction *i : c.ops) {
    auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(i);
    if (!bo || laneWidth(i->getType()) != w || !i->getType()->isIntegerTy())
      continue;
    auto l = affOf(bo->getOperand(0)), r = affOf(bo->getOperand(1));
    if (!l || !r)
      continue;
    switch (bo->getOpcode()) {
    case llvm::Instruction::Add:
      aff.emplace(i, std::make_pair(l->first + r->first, l->second + r->second));
      break;
    case llvm::Instruction::Sub:
      aff.emplace(i, std::make_pair(l->first - r->first, l->second - r->second));
      break;
    case llvm::Instruction::Mul:
      if (l->first.isZero())
        aff.emplace(i, std::make_pair(r->first * l->second, r->second * l->second));
      else if (r->first.isZero())
        aff.emplace(i, std::make_pair(l->first * r->second, l->second * r->second));
      break;
    case llvm::Instruction::Shl:
      if (r->first.isZero() && r->second.ult(w)) {
        unsigned k = r->second.getZExtValue();
        aff.emplace(i, std::make_pair(l->first.shl(k), l->second.shl(k)));
      }
      break;
    case llvm::Instruction::Xor:
      if (r->first.isZero() && r->second.isAllOnes()) // not: -v - 1
        aff.emplace(i, std::make_pair(-l->first, -l->second - 1));
      break;
    default:
      break;
    }
  }
  if (aff.count(root))
    return std::nullopt; // affine anyway: nothing to abstract
  // The affine values that operations which are not affine use.
  std::optional<APInt> slope;
  for (llvm::Instruction *i : c.ops) {
    if (aff.count(i))
      continue;
    for (llvm::Value *o : i->operands()) {
      auto it = aff.find(o);
      if (it == aff.end() || it->second.first.isZero())
        continue;
      if (slope && *slope != it->second.first)
        return std::nullopt;
      slope = it->second.first;
    }
  }
  if (!slope)
    return std::nullopt;
  auto K = [&](const APInt &v) {
    llvm::SmallString<64> s;
    v.toStringUnsigned(s, 10);
    return z.bv_val(s.c_str(), w);
  };
  for (llvm::Instruction *i : c.ops) {
    if (aff.count(i))
      continue;
    for (llvm::Value *o : i->operands()) {
      auto it = aff.find(o);
      if (it == aff.end() || it->second.first.isZero() || o == x)
        continue;
      overrides.emplace(o, y + K(it->second.second));
    }
  }
  return slope;
}

/// A simple replacement: kind and constants.
struct Form {
  enum Kind { XorC, AddC, Affine, AndC, OrC, Linear2, LinearN } kind;
  APInt a, b, c, d; // meaning depends on kind
  std::string text;
  std::vector<APInt> coef = {}; // LinearN: one per leaf, constant in d
};

std::string hexs(const APInt &v) {
  llvm::SmallString<40> s;
  v.toStringUnsigned(s, 16);
  return "0x" + std::string(s);
}

std::vector<std::vector<APInt>> samples(unsigned n, unsigned w) {
  std::mt19937_64 rng(0x4d4241);
  std::vector<APInt> special = {APInt(w, 0),
                                APInt(w, 1),
                                APInt(w, 2),
                                APInt::getAllOnes(w),
                                APInt::getAllOnes(w) - 1,
                                APInt::getSignedMinValue(w),
                                APInt::getSignedMaxValue(w),
                                APInt::getSplat(w, APInt(8, 0x55)),
                                APInt::getSplat(w, APInt(8, 0xaa))};
  std::vector<std::vector<APInt>> out;
  auto rnd = [&] {
    APInt v(w, 0);
    for (unsigned k = 0; k < (w + 63) / 64; ++k)
      v |= APInt(64, rng()).zextOrTrunc(w).shl(64 * k);
    return v;
  };
  for (unsigned k = 0; k < 96; ++k) {
    std::vector<APInt> in;
    for (unsigned j = 0; j < n; ++j)
      in.push_back(k < special.size() * special.size()
                       ? special[(j ? k / special.size() : k) % special.size()]
                       : rnd());
    out.push_back(std::move(in));
  }
  return out;
}

/// Sample inputs with one width per input: special values first (zero,
/// one, all ones, sign bits, alternating patterns), then random ones.
std::vector<std::vector<APInt>> samplesFor(const std::vector<unsigned> &widths,
                                           unsigned count) {
  std::mt19937_64 rng(0x6f7061);
  auto special = [&](unsigned w, unsigned k) {
    switch (k % 9) {
    case 0: return APInt(w, 0);
    case 1: return APInt(w, 1, false, true);
    case 2: return APInt::getAllOnes(w);
    case 3: return w > 1 ? APInt(w, 2, false, true) : APInt(w, 0);
    case 4: return APInt::getSignedMinValue(w);
    case 5: return APInt::getSignedMaxValue(w);
    case 6: return w >= 8 ? APInt::getSplat(w, APInt(8, 0x55)) : APInt(w, 1, false, true);
    case 7: return w >= 8 ? APInt::getSplat(w, APInt(8, 0xaa)) : APInt(w, 0);
    default: return APInt::getAllOnes(w) - 1;
    }
  };
  auto rnd = [&](unsigned w) {
    APInt v(w, 0);
    for (unsigned k = 0; k < (w + 63) / 64; ++k)
      v |= APInt(64, rng()).zextOrTrunc(w).shl(64 * k);
    return v;
  };
  std::vector<std::vector<APInt>> out;
  for (unsigned k = 0; k < count; ++k) {
    std::vector<APInt> in;
    for (unsigned j = 0; j < widths.size(); ++j)
      in.push_back(k < 27 ? special(widths[j], (k / (j % 3 + 1)) + j) : rnd(widths[j]));
    out.push_back(std::move(in));
  }
  return out;
}

std::optional<Form> fit(const Cone &c, llvm::Instruction *root) {
  unsigned w = laneWidth(root->getType());
  unsigned n = c.leaves.size();
  for (llvm::Value *l : c.leaves)
    if (l->getType() != root->getType())
      return std::nullopt;
  auto f = [&](std::vector<APInt> in) { return evaluate(c, root, in); };
  auto S = samples(n, w);
  auto matches = [&](auto &&g) {
    for (auto &in : S) {
      auto v = f(in);
      if (!v || *v != g(in))
        return false;
    }
    return true;
  };
  APInt zero(w, 0), one(w, 1), ones = APInt::getAllOnes(w);
  if (n == 1) {
    auto f0 = f({zero}), f1 = f({one}), fm = f({ones});
    if (!f0 || !f1 || !fm)
      return std::nullopt;
    APInt c0 = *f0;
    if (matches([&](auto &in) { return in[0] ^ c0; }))
      return Form{Form::XorC, c0, APInt(), APInt(), APInt(), "x ^ " + hexs(c0)};
    if (matches([&](auto &in) { return in[0] + c0; }))
      return Form{Form::AddC, c0, APInt(), APInt(), APInt(), "x + " + hexs(c0)};
    APInt a = *f1 - c0;
    if (matches([&](auto &in) { return a * in[0] + c0; }))
      return Form{Form::Affine, a, c0, APInt(), APInt(),
                  hexs(a) + " * x + " + hexs(c0)};
    if (matches([&](auto &in) { return in[0] & *fm; }))
      return Form{Form::AndC, *fm, APInt(), APInt(), APInt(), "x & " + hexs(*fm)};
    if (matches([&](auto &in) { return in[0] | c0; }))
      return Form{Form::OrC, c0, APInt(), APInt(), APInt(), "x | " + hexs(c0)};
    return std::nullopt;
  }
  if (n == 2) {
    auto f00 = f({zero, zero}), f10 = f({one, zero}), f01 = f({zero, one}),
         f11 = f({one, one});
    if (!f00 || !f10 || !f01 || !f11)
      return std::nullopt;
    APInt d = *f00, a = *f10 - d, b = *f01 - d, cc = *f11 - a - b - d;
    if (matches([&](auto &in) {
          return a * in[0] + b * in[1] + cc * (in[0] & in[1]) + d;
        }))
      return Form{Form::Linear2, a, b, cc, d,
                  hexs(a) + "*x + " + hexs(b) + "*y + " + hexs(cc) +
                      "*(x&y) + " + hexs(d)};
    return std::nullopt;
  }
  if (n >= 3 && n <= 4) {
    // Purely linear: sum of coef_i * x_i + d (terms that cancel).
    std::vector<APInt> z(n, zero);
    auto fz = f(z);
    if (!fz)
      return std::nullopt;
    Form form{Form::LinearN, APInt(), APInt(), APInt(), *fz, ""};
    std::string text;
    for (unsigned k = 0; k < n; ++k) {
      std::vector<APInt> e = z;
      e[k] = one;
      auto fe = f(e);
      if (!fe)
        return std::nullopt;
      form.coef.push_back(*fe - *fz);
      text += hexs(form.coef.back()) + "*x" + std::to_string(k) + " + ";
    }
    if (!matches([&](auto &in) {
          APInt r = form.d;
          for (unsigned k = 0; k < n; ++k)
            r += form.coef[k] * in[k];
          return r;
        }))
      return std::nullopt;
    form.text = text + hexs(form.d);
    return form;
  }
  return std::nullopt;
}

llvm::Value *build(llvm::IRBuilder<> &b, const Form &f,
                   const std::vector<llvm::Value *> &leaves,
                   unsigned &opsOut) {
  llvm::Type *t = leaves[0]->getType();
  auto k = [&](const APInt &v) { return llvm::ConstantInt::get(t, v); };
  unsigned before = 0;
  (void)before;
  llvm::Value *x = leaves[0];
  switch (f.kind) {
  case Form::XorC: opsOut = 1; return b.CreateXor(x, k(f.a));
  case Form::AddC: opsOut = 1; return b.CreateAdd(x, k(f.a));
  case Form::Affine:
    opsOut = 2;
    return b.CreateAdd(b.CreateMul(x, k(f.a)), k(f.b));
  case Form::AndC: opsOut = 1; return b.CreateAnd(x, k(f.a));
  case Form::OrC: opsOut = 1; return b.CreateOr(x, k(f.a));
  case Form::LinearN: {
    llvm::Value *r = nullptr;
    opsOut = 0;
    APInt one(f.d.getBitWidth(), 1);
    for (unsigned j = 0; j < f.coef.size(); ++j) {
      const APInt &cf = f.coef[j];
      if (cf.isZero())
        continue;
      llvm::Value *term = leaves[j];
      if (cf.isAllOnes() && r) {
        r = b.CreateSub(r, term);
        ++opsOut;
        continue;
      }
      if (cf != one) {
        term = b.CreateMul(term, k(cf));
        ++opsOut;
      }
      if (r) {
        r = b.CreateAdd(r, term);
        ++opsOut;
      } else {
        r = term;
      }
    }
    if (!f.d.isZero() || !r) {
      r = r ? b.CreateAdd(r, k(f.d)) : k(f.d);
      ++opsOut;
    }
    return r;
  }
  case Form::Linear2: {
    llvm::Value *y = leaves[1];
    const APInt &a = f.a, &bb = f.b, &c = f.c, &d = f.d;
    unsigned w = a.getBitWidth();
    APInt one(w, 1), m1 = APInt::getAllOnes(w), m2 = APInt::getAllOnes(w) - 1;
    llvm::Value *r = nullptr;
    opsOut = 1;
    // Recognized shapes first.
    if (a == one && bb == one && c == m2) r = b.CreateXor(x, y);
    else if (a == one && bb == one && c == m1) r = b.CreateOr(x, y);
    else if (a.isZero() && bb.isZero() && c == one) r = b.CreateAnd(x, y);
    else if (a == one && bb == one && c.isZero()) r = b.CreateAdd(x, y);
    else if (a == one && bb == m1 && c.isZero()) r = b.CreateSub(x, y);
    else if (a == m1 && bb == one && c.isZero()) r = b.CreateSub(y, x);
    if (r) {
      if (!d.isZero()) {
        r = b.CreateAdd(r, k(d));
        ++opsOut;
      }
      return r;
    }
    // General: a*x + b*y + c*(x & y) + d, skipping zero terms.
    opsOut = 0;
    auto term = [&](const APInt &coef, llvm::Value *v) -> llvm::Value * {
      if (coef.isZero())
        return nullptr;
      ++opsOut;
      if (coef == one)
        return v;
      ++opsOut;
      return b.CreateMul(v, k(coef));
    };
    for (llvm::Value *tv :
         {term(a, x), term(bb, y),
          c.isZero() ? nullptr : term(c, b.CreateAnd(x, y))})
      if (tv)
        r = r ? b.CreateAdd(r, tv) : tv;
    if (!d.isZero() || !r)
      r = r ? b.CreateAdd(r, k(d)) : k(d);
    return r;
  }
  }
  return nullptr;
}

//===--- SiMBA on LLVM cones ------------------------------------------------===//

/// The cone as a SiMBA expression, if it only uses ops SiMBA models
/// exactly at the root's (lane) width: add, sub, mul, and, or, xor (xor -1
/// is not), shl and lshr by in-range constants. Leaves become variables.
struct SimbaCone {
  std::vector<llvm::Value *> leaves;
  unsigned nodes = 0;
  bool arith = false, bitwise = false;
};

std::optional<simba::Expr> toSimba(simba::ExprBuilder &b, llvm::Value *v,
                                   llvm::Type *ty, SimbaCone &sc,
                                   llvm::DenseMap<llvm::Value *, unsigned> &vars,
                                   bool isRoot) {
  if (++sc.nodes > 400)
    return std::nullopt;
  if (auto *ci = constInt(v))
    return b.constant(ci->getValue().zextOrTrunc(b.bitWidth()));
  auto *i = llvm::dyn_cast<llvm::Instruction>(v);
  auto *bo = llvm::dyn_cast_or_null<llvm::BinaryOperator>(i);
  bool inner = bo && bo->getType() == ty &&
               (isRoot || bo->hasOneUse()); // shared values stay leaves
  if (inner) {
    unsigned op = bo->getOpcode();
    auto sub = [&](unsigned k) {
      return toSimba(b, bo->getOperand(k), ty, sc, vars, false);
    };
    auto shiftAmount = [&]() -> std::optional<unsigned> {
      auto *k = constInt(bo->getOperand(1));
      if (!k || k->getValue().uge(b.bitWidth()))
        return std::nullopt;
      return unsigned(k->getZExtValue());
    };
    switch (op) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::Mul:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor: {
      if (op == llvm::Instruction::Xor)
        if (auto *k = constInt(bo->getOperand(1)); k && k->isMinusOne()) {
          auto x = sub(0);
          if (!x)
            return std::nullopt;
          sc.bitwise = true;
          return b.bitNot(*x);
        }
      auto x = sub(0), y = x ? sub(1) : std::nullopt;
      if (!x || !y)
        return std::nullopt;
      switch (op) {
      case llvm::Instruction::Add: sc.arith = true; return b.add(*x, *y);
      case llvm::Instruction::Sub: sc.arith = true; return b.sub(*x, *y);
      case llvm::Instruction::Mul: sc.arith = true; return b.mul(*x, *y);
      case llvm::Instruction::And: sc.bitwise = true; return b.bitAnd(*x, *y);
      case llvm::Instruction::Or: sc.bitwise = true; return b.bitOr(*x, *y);
      default: sc.bitwise = true; return b.bitXor(*x, *y);
      }
    }
    // x << k is x * 2^k modulo 2^w. Shift nodes are not passed on: SiMBA
    // rewrites them into bit-index notation that its own Z3 parser rejects
    // (a fatal error that ends the process), so a right shift stays an input.
    case llvm::Instruction::Shl:
      if (auto k = shiftAmount(); k && *k < 64) {
        auto x = sub(0);
        if (!x)
          return std::nullopt;
        sc.arith = true;
        return b.mul(*x, b.constant(uint64_t(1) << *k));
      }
      break;
    default:
      break;
    }
  }
  if (v->getType() != ty)
    return std::nullopt;
  auto [it, fresh] = vars.try_emplace(v, sc.leaves.size());
  if (fresh)
    sc.leaves.push_back(v);
  return b.variable(it->second);
}

unsigned countSimbaNodes(const simba::Expr &e) {
  unsigned n = 1;
  for (unsigned k = 0; k < e.numOperands(); ++k)
    n += countSimbaNodes(e.operand(k));
  return n;
}

/// LLVM IR for a SiMBA expression; `ops` counts the instructions created.
llvm::Value *fromSimba(llvm::IRBuilder<> &b, const simba::Expr &e,
                       llvm::Type *ty, const std::vector<llvm::Value *> &leaves,
                       unsigned &ops) {
  unsigned w = laneWidth(ty);
  auto k = [&](const APInt &v) { return llvm::ConstantInt::get(ty, v.zextOrTrunc(w)); };
  auto fold = [&](auto make) -> llvm::Value * {
    llvm::Value *acc = nullptr;
    for (unsigned j = 0; j < e.numOperands(); ++j) {
      llvm::Value *x = fromSimba(b, e.operand(j), ty, leaves, ops);
      if (!x)
        return nullptr;
      if (acc) {
        acc = make(acc, x);
        ++ops;
      } else {
        acc = x;
      }
    }
    return acc;
  };
  switch (e.kind()) {
  case simba::Kind::Constant:
    return k(e.constant());
  case simba::Kind::Variable:
    return e.variable() < leaves.size() ? leaves[e.variable()] : nullptr;
  case simba::Kind::Add: {
    // Negative coefficients become subtractions.
    llvm::Value *acc = nullptr;
    std::vector<llvm::Value *> negs;
    for (unsigned j = 0; j < e.numOperands(); ++j) {
      simba::Expr t = e.operand(j);
      llvm::Value *x = nullptr;
      bool neg = false;
      if (t.kind() == simba::Kind::Constant && t.constant().zextOrTrunc(w).isNegative()) {
        neg = true;
        x = k(-t.constant().zextOrTrunc(w));
      } else if (t.kind() == simba::Kind::Mul && t.numOperands() == 2 &&
                 t.operand(0).kind() == simba::Kind::Constant &&
                 t.operand(0).constant().zextOrTrunc(w).isNegative()) {
        neg = true;
        APInt c = -t.operand(0).constant().zextOrTrunc(w);
        llvm::Value *y = fromSimba(b, t.operand(1), ty, leaves, ops);
        if (!y)
          return nullptr;
        x = c.isOne() ? y : b.CreateMul(y, k(c));
        if (!c.isOne())
          ++ops;
      } else {
        x = fromSimba(b, t, ty, leaves, ops);
      }
      if (!x)
        return nullptr;
      if (neg) {
        negs.push_back(x);
      } else if (acc) {
        acc = b.CreateAdd(acc, x);
        ++ops;
      } else {
        acc = x;
      }
    }
    if (!acc)
      acc = k(APInt(w, 0));
    for (llvm::Value *n : negs) {
      acc = b.CreateSub(acc, n);
      ++ops;
    }
    return acc;
  }
  case simba::Kind::Mul:
    return fold([&](llvm::Value *a, llvm::Value *c) { return b.CreateMul(a, c); });
  case simba::Kind::And:
    return fold([&](llvm::Value *a, llvm::Value *c) { return b.CreateAnd(a, c); });
  case simba::Kind::Or:
    return fold([&](llvm::Value *a, llvm::Value *c) { return b.CreateOr(a, c); });
  case simba::Kind::Xor:
    return fold([&](llvm::Value *a, llvm::Value *c) { return b.CreateXor(a, c); });
  case simba::Kind::Not: {
    llvm::Value *x = fromSimba(b, e.operand(0), ty, leaves, ops);
    if (!x)
      return nullptr;
    ++ops;
    return b.CreateNot(x);
  }
  case simba::Kind::LShr: {
    llvm::Value *x = fromSimba(b, e.operand(0), ty, leaves, ops);
    llvm::Value *y = x ? fromSimba(b, e.operand(1), ty, leaves, ops) : nullptr;
    auto *ky = y ? constInt(y) : nullptr;
    if (!ky || ky->getValue().uge(w))
      return nullptr; // only in-range constant shifts are safe in LLVM
    ++ops;
    return b.CreateLShr(x, y);
  }
  case simba::Kind::Pow: {
    llvm::Value *x = fromSimba(b, e.operand(0), ty, leaves, ops);
    if (!x || e.operand(1).kind() != simba::Kind::Constant)
      return nullptr;
    uint64_t n = e.operand(1).constant().getLimitedValue(8);
    if (n == 0 || n > 4)
      return nullptr;
    llvm::Value *acc = x;
    for (uint64_t j = 1; j < n; ++j) {
      acc = b.CreateMul(acc, x);
      ++ops;
    }
    return acc;
  }
  default:
    return nullptr;
  }
}


/// Simplifies the cone at `root` with SiMBA (exact results only: linear
/// MBAs by construction, everything else proven by Z3; wide slices via a
/// 16-bit candidate proven at full width). Returns the replacement and its
/// instruction count, or nullptr.
llvm::Value *simbaReplace(llvm::Instruction *root, unsigned &ops,
                          std::string &text) {
  llvm::Type *ty = root->getType();
  unsigned w = laneWidth(ty);
  if (w < 2 || w > 64)
    return nullptr;
  simba::ExprBuilder b(w);
  SimbaCone sc;
  llvm::DenseMap<llvm::Value *, unsigned> vars;
  auto e = toSimba(b, root, ty, sc, vars, true);
  if (!e || !sc.arith || !sc.bitwise || sc.leaves.empty() ||
      countSimbaNodes(*e) < 6)
    return nullptr;
  simba::Result r = simba::simplify(*e);
  if (r.status == simba::Status::Simplified &&
      r.guarantee == simba::Guarantee::Sampled) {
    simba::Options prove;
    prove.prove = true;
    r = simba::simplify(*e, prove);
  }
  if (r.status != simba::Status::Simplified && w > 16) {
    simba::ExprBuilder narrow(16);
    simba::Result r16 = simba::simplify(narrow.import(*e));
    if (r16.status == simba::Status::Simplified) {
      simba::Expr wide = b.import(r16.expr);
      if (simba::proveEquivalent(*e, wide)) {
        r.status = simba::Status::Simplified;
        r.guarantee = simba::Guarantee::Proven;
        r.expr = wide;
      }
    }
  }
  bool exact = r.guarantee == simba::Guarantee::Construction ||
               r.guarantee == simba::Guarantee::Proven;
  if (r.status != simba::Status::Simplified || !exact)
    return nullptr;
  llvm::IRBuilder<> ib(root);
  ops = 0;
  llvm::Value *v = fromSimba(ib, r.expr, ty, sc.leaves, ops);
  if (v)
    text = e->str().substr(0, 120) + " -> " + r.expr.str().substr(0, 120);
  return v;
}

/// Bitwise ops do not care about lanes: bitcast(x op y) becomes
/// bitcast(x) op bitcast(y), so SSE code the lifter models as i128 bitwise
/// ops followed by lane-wise arithmetic forms one lane-wise cone.
unsigned pushBitcastsThroughBitwise(llvm::Function &fn) {
  unsigned n = 0;
  for (bool changed = true; changed && n < 1000;) {
    changed = false;
    for (llvm::Instruction &i : llvm::instructions(fn)) {
      auto *bc = llvm::dyn_cast<llvm::BitCastInst>(&i);
      if (!bc || !bc->getDestTy()->isIntOrIntVectorTy() ||
          !bc->getSrcTy()->isIntOrIntVectorTy())
        continue;
      auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(bc->getOperand(0));
      if (!bo || !bo->hasOneUse() ||
          (bo->getOpcode() != llvm::Instruction::And &&
           bo->getOpcode() != llvm::Instruction::Or &&
           bo->getOpcode() != llvm::Instruction::Xor))
        continue;
      llvm::IRBuilder<> b(bc);
      llvm::Value *x = b.CreateBitCast(bo->getOperand(0), bc->getDestTy());
      llvm::Value *y = b.CreateBitCast(bo->getOperand(1), bc->getDestTy());
      llvm::Value *r = b.CreateBinOp(bo->getOpcode(), x, y);
      bc->replaceAllUsesWith(r);
      bc->eraseFromParent();
      bo->eraseFromParent();
      ++n;
      changed = true;
      break; // the instruction list changed
    }
  }
  // One bitcast per value and type (where it dominates the others), so
  // both sides of an expression see the same input.
  if (n) {
    llvm::DominatorTree dt(fn);
    std::map<std::pair<llvm::Value *, llvm::Type *>,
             std::vector<llvm::BitCastInst *>>
        groups;
    for (llvm::Instruction &i : llvm::instructions(fn))
      if (auto *bc = llvm::dyn_cast<llvm::BitCastInst>(&i))
        groups[{bc->getOperand(0), bc->getDestTy()}].push_back(bc);
    for (auto &[key, list] : groups)
      for (unsigned a = 0; a < list.size(); ++a)
        for (unsigned b = 0; b < list.size(); ++b)
          if (a != b && list[a] && list[b] && dt.dominates(list[a], list[b])) {
            list[b]->replaceAllUsesWith(list[a]);
            list[b]->eraseFromParent();
            list[b] = nullptr;
          }
  }
  return n;
}

} // namespace

/// The cone below v as text (KRAFTWERK_MBA_DEBUG): leaves are x0, x1, ...
std::string coneText(llvm::Value *v, const Cone &c, unsigned depth = 0) {
  if (auto *k = constInt(v)) {
    llvm::SmallString<32> s;
    k->getValue().toStringSigned(s, 10);
    return std::string(s);
  }
  for (unsigned i = 0; i < c.leaves.size(); ++i)
    if (c.leaves[i] == v)
      return "x" + std::to_string(i);
  auto *i = llvm::dyn_cast<llvm::Instruction>(v);
  if (!i || depth > 40)
    return "?";
  auto sub = [&](unsigned k) { return coneText(i->getOperand(k), c, depth + 1); };
  const char *op = nullptr;
  switch (i->getOpcode()) {
  case llvm::Instruction::Add: op = "+"; break;
  case llvm::Instruction::Sub: op = "-"; break;
  case llvm::Instruction::Mul: op = "*"; break;
  case llvm::Instruction::And: op = "&"; break;
  case llvm::Instruction::Or: op = "|"; break;
  case llvm::Instruction::Xor: op = "^"; break;
  case llvm::Instruction::Shl: op = "<<"; break;
  case llvm::Instruction::LShr: op = ">>"; break;
  case llvm::Instruction::AShr: op = ">>s"; break;
  default: break;
  }
  if (op && i->getNumOperands() == 2)
    return "(" + sub(0) + op + sub(1) + ")";
  std::string r = std::string(i->getOpcodeName()) + "(";
  for (unsigned k = 0; k < i->getNumOperands(); ++k)
    r += (k ? "," : "") + sub(k);
  return r + ")";
}

/// The value of a fitted form for the leaf values `in`.
APInt evalForm(const Form &f, const std::vector<APInt> &in) {
  switch (f.kind) {
  case Form::XorC: return in[0] ^ f.a;
  case Form::AddC: return in[0] + f.a;
  case Form::Affine: return in[0] * f.a + f.b;
  case Form::AndC: return in[0] & f.a;
  case Form::OrC: return in[0] | f.a;
  case Form::Linear2:
    return in[0] * f.a + in[1] * f.b + (in[0] & in[1]) * f.c + f.d;
  case Form::LinearN: {
    APInt r = f.d;
    for (unsigned j = 0; j < f.coef.size(); ++j)
      r += in[j] * f.coef[j];
    return r;
  }
  }
  return f.d;
}

/// Calls `fn` with every combination of leaf values (widths summing to at
/// most 16 bits); stops when it returns false. Returns whether all passed.
bool forAllInputs(const std::vector<unsigned> &widths,
                  const std::function<bool(const std::vector<APInt> &)> &fn) {
  unsigned total = 0;
  for (unsigned w : widths)
    total += w;
  if (total > 16)
    return false;
  std::vector<APInt> in;
  for (uint64_t v = 0; v < (uint64_t(1) << total); ++v) {
    in.clear();
    uint64_t rest = v;
    for (unsigned w : widths) {
      in.push_back(APInt(w, rest & ((uint64_t(1) << w) - 1)));
      rest >>= w;
    }
    if (!fn(in))
      return false;
  }
  return true;
}

unsigned service::simplifyLLVMMBA(llvm::Module &m,
                                  std::vector<std::string> *examples,
                                  bool smallOnly) {
  static const bool debug = getenv("KRAFTWERK_MBA_DEBUG") != nullptr;
  auto reject = [&](llvm::Instruction *root, const Cone &c, const char *why) {
    if (!debug)
      return;
    for (llvm::User *u : root->users())
      if (auto *ui = llvm::dyn_cast<llvm::Instruction>(u); ui && supported(ui))
        return; // part of a bigger cone
    llvm::errs() << "mba-reject " << root->getFunction()->getName() << " w"
                 << laneWidth(root->getType()) << " leaves="
                 << c.leaves.size() << " ops=" << c.ops.size() << " " << why
                 << ": " << coneText(root, c) << "\n";
  };
  unsigned done = 0;
  z3::context z;
  for (llvm::Function &fn : m) {
    if (fn.isDeclaration())
      continue;
    pushBitcastsThroughBitwise(fn);
    std::vector<llvm::Instruction *> roots;
    for (llvm::Instruction &i : llvm::instructions(fn))
      if (supported(&i) && laneWidth(i.getType()) >= 8 &&
          laneWidth(i.getType()) <= 64)
        roots.push_back(&i);
    for (llvm::Instruction *root : roots) {
      if (root->use_empty())
        continue;
      Cone c;
      if (!buildCone(root, c, 200) || c.ops.size() < 3 || c.leaves.empty() ||
          c.leaves.size() > 8)
        continue;
      bool mixed = (c.arith && c.bitwise) || c.wide;
      // Fits take up to two inputs (four for pure arithmetic); SiMBA takes
      // mixed cones with more.
      if (c.leaves.size() <= 2 ? !mixed || c.ops.size() < 4
          : c.leaves.size() <= 4 ? !c.arith
                                 : !mixed) {
        if (mixed || c.leaves.size() > 2)
          reject(root, c, "filtered");
        continue;
      }
      unsigned inputBits = 0;
      for (llvm::Value *l : c.leaves)
        inputBits += laneWidth(l->getType());
      // Small domains (at most 16 input bits) are proven by evaluating every
      // input; the readability pass (smallOnly) takes nothing else (checked
      // after the extension fit, whose inputs collapse to one value).
      // One narrow input extended into a wider value: ext(x) * a + b with
      // ext a sign or zero extension, solved from x = 0, 1 and checked on
      // every value of x. Inputs that are extensions or truncations of the
      // same x count as x.
      if (root->getType()->isIntegerTy() && !c.leaves.empty()) {
        auto baseOf = [](llvm::Value *l) -> llvm::Value * {
          if (llvm::isa<llvm::ZExtInst, llvm::SExtInst, llvm::TruncInst>(l))
            return llvm::cast<llvm::Instruction>(l)->getOperand(0);
          return l;
        };
        llvm::Value *x = baseOf(c.leaves[0]);
        bool one = x->getType()->isIntegerTy();
        for (llvm::Value *l : c.leaves)
          one &= baseOf(l) == x;
        unsigned xw = one ? x->getType()->getIntegerBitWidth() : 0;
        unsigned rw = root->getType()->getIntegerBitWidth();
        if (one && xw <= 16 && xw < rw) {
          // the leaves' values for an x
          auto leavesFor = [&](const APInt &xv) {
            std::vector<APInt> in;
            for (llvm::Value *l : c.leaves) {
              unsigned lw = l->getType()->getIntegerBitWidth();
              if (llvm::isa<llvm::SExtInst>(l))
                in.push_back(xv.sext(lw));
              else if (llvm::isa<llvm::ZExtInst>(l))
                in.push_back(xv.zext(lw));
              else if (llvm::isa<llvm::TruncInst>(l))
                in.push_back(xv.trunc(lw));
              else
                in.push_back(xv);
            }
            return in;
          };
          bool replaced = false;
          for (int sx = 1; sx >= 0 && !replaced; --sx) {
            auto f0 = evaluate(c, root, leavesFor(APInt(xw, 0)));
            auto f1 = evaluate(c, root, leavesFor(APInt(xw, 1)));
            if (!f0 || !f1)
              break;
            APInt b = *f0, a = *f1 - *f0;
            if (a.isZero())
              break;
            bool exact = forAllInputs({xw}, [&](const std::vector<APInt> &in) {
              auto v = evaluate(c, root, leavesFor(in[0]));
              APInt e = sx ? in[0].sext(rw) : in[0].zext(rw);
              return v && *v == e * a + b;
            });
            if (!exact)
              continue;
            unsigned newOps = 1 + !a.isOne() + !b.isZero();
            if (newOps >= c.ops.size())
              break;
            llvm::IRBuilder<> bld(root);
            llvm::Value *v = sx ? bld.CreateSExt(x, root->getType()) : bld.CreateZExt(x, root->getType());
            if (!a.isOne())
              v = bld.CreateMul(v, llvm::ConstantInt::get(root->getType(), a));
            if (!b.isZero())
              v = bld.CreateAdd(v, llvm::ConstantInt::get(root->getType(), b));
            root->replaceAllUsesWith(v);
            ++done;
            replaced = true;
          }
          if (replaced)
            continue;
        }
      }
      if (smallOnly && inputBits > 16)
        continue;
      auto form = fit(c, root);
      if (form && inputBits <= 16) {
        std::vector<unsigned> widths;
        for (llvm::Value *l : c.leaves)
          widths.push_back(laneWidth(l->getType()));
        bool exact = forAllInputs(widths, [&](const std::vector<APInt> &in) {
          auto v = evaluate(c, root, in);
          return v && *v == evalForm(*form, in);
        });
        if (!exact)
          continue;
        std::set<llvm::Instruction *> dead{root};
        for (auto it = c.ops.rbegin(); it != c.ops.rend(); ++it) {
          llvm::Instruction *op = *it;
          if (op == root || op->use_empty())
            continue;
          bool allDead = true;
          for (llvm::User *u : op->users())
            allDead &= dead.count(llvm::dyn_cast<llvm::Instruction>(u)) > 0;
          if (allDead)
            dead.insert(op);
        }
        llvm::IRBuilder<> b(root);
        unsigned newOps = 0;
        llvm::Value *v = build(b, *form, c.leaves, newOps);
        if (!v || newOps >= dead.size()) {
          if (v)
            llvm::RecursivelyDeleteTriviallyDeadInstructions(v);
          continue;
        }
        if (examples && examples->size() < 20)
          examples->push_back(llvm::formatv("{0} ops -> {1} (all {2}-bit inputs evaluated)",
                                            c.ops.size(), form->text, inputBits)
                                  .str());
        root->replaceAllUsesWith(v);
        ++done;
        continue;
      }
      if (smallOnly)
        continue;
      if (!form) {
        // Not one of the fitted shapes: SiMBA (more inputs, nonlinear).
        unsigned newOps = 0;
        std::string text;
        llvm::Value *v = simbaReplace(root, newOps, text);
        if (!v) {
          reject(root, c, "no form");
          continue;
        }
        std::set<llvm::Instruction *> dead{root};
        for (auto it = c.ops.rbegin(); it != c.ops.rend(); ++it) {
          llvm::Instruction *op = *it;
          if (op == root || op->use_empty())
            continue;
          bool allDead = true;
          for (llvm::User *u : op->users())
            allDead &= dead.count(llvm::dyn_cast<llvm::Instruction>(u)) > 0;
          if (allDead)
            dead.insert(op);
        }
        if (newOps >= dead.size()) {
          llvm::RecursivelyDeleteTriviallyDeadInstructions(v);
          continue;
        }
        if (examples && examples->size() < 20)
          examples->push_back(llvm::formatv("SiMBA: {0} ops -> {1} ({2})",
                                            dead.size(), newOps, text)
                                  .str());
        root->replaceAllUsesWith(v);
        ++done;
        continue;
      }
      // Proof for all inputs.
      std::vector<z3::expr> vars;
      for (unsigned k = 0; k < c.leaves.size(); ++k)
        vars.push_back(z.bv_const(("v" + std::to_string(k)).c_str(),
                                  laneWidth(c.leaves[k]->getType())));
      auto lhs = encode(z, c, root, vars);
      if (!lhs)
        continue;
      unsigned w = laneWidth(root->getType());
      auto K = [&](const APInt &v) {
        llvm::SmallString<64> s;
        v.toStringUnsigned(s, 10);
        return z.bv_val(s.c_str(), w);
      };
      z3::expr rhs = z.bv_val(0, w);
      switch (form->kind) {
      case Form::XorC: rhs = vars[0] ^ K(form->a); break;
      case Form::AddC: rhs = vars[0] + K(form->a); break;
      case Form::Affine: rhs = vars[0] * K(form->a) + K(form->b); break;
      case Form::AndC: rhs = vars[0] & K(form->a); break;
      case Form::OrC: rhs = vars[0] | K(form->a); break;
      case Form::Linear2:
        rhs = vars[0] * K(form->a) + vars[1] * K(form->b) +
              (vars[0] & vars[1]) * K(form->c) + K(form->d);
        break;
      case Form::LinearN:
        rhs = K(form->d);
        for (unsigned j = 0; j < form->coef.size(); ++j)
          rhs = rhs + vars[j] * K(form->coef[j]);
        break;
      }
      z3::solver s(z);
      z3::params p(z);
      p.set("timeout", 3000u);
      s.set(p);
      s.add(*lhs != rhs);
      if (s.check() != z3::unsat) {
        // Again over y = a*x where the affine parts share the slope a.
        bool proven = false;
        z3::expr y = z.bv_const("y_affine", w);
        std::map<llvm::Value *, z3::expr> overrides;
        if (auto slope = affineFrontier(z, c, root, y, overrides)) {
          std::optional<z3::expr> rhsY;
          if (form->kind == Form::Affine && form->a == *slope)
            rhsY = y + K(form->b);
          else if (form->kind == Form::AddC && slope->isOne())
            rhsY = y + K(form->a);
          // The input itself stays an input of its own (proving for all of
          // it as well is only stronger).
          if (rhsY)
            if (auto lhsY = encode(z, c, root, vars, &overrides)) {
              z3::solver s2(z);
              s2.set(p);
              s2.add(*lhsY != *rhsY);
              proven = s2.check() == z3::unsat;
            }
        }
        if (!proven) {
          reject(root, c, "not proven");
          continue;
        }
      }
      // Only operations used by nothing outside the cone disappear.
      std::set<llvm::Instruction *> dead{root};
      for (auto it = c.ops.rbegin(); it != c.ops.rend(); ++it) {
        llvm::Instruction *op = *it;
        if (op == root || op->use_empty())
          continue;
        bool allDead = true;
        for (llvm::User *u : op->users())
          allDead &= dead.count(llvm::dyn_cast<llvm::Instruction>(u)) > 0;
        if (allDead)
          dead.insert(op);
      }
      llvm::IRBuilder<> b(root);
      unsigned newOps = 0;
      llvm::Value *v = build(b, *form, c.leaves, newOps);
      if (!v || newOps >= dead.size()) {
        // Remove everything build() created (the whole unused chain).
        if (v)
          llvm::RecursivelyDeleteTriviallyDeadInstructions(v);
        continue;
      }
      if (examples && examples->size() < 20)
        examples->push_back(llvm::formatv("{0}: {1} ops -> {2}",
                                          root->getName().empty()
                                              ? std::string("value")
                                              : root->getName().str(),
                                          c.ops.size(), form->text)
                                .str());
      root->replaceAllUsesWith(v);
      ++done;
    }
  }
  return done;
}

unsigned service::proveConstantConditions(llvm::Module &m,
                                          std::vector<std::string> *examples,
                                          uint64_t base) {
  unsigned done = 0, proofs = 0;
  z3::context z;
  for (llvm::Function &fn : m) {
    if (fn.isDeclaration())
      continue;
    std::vector<llvm::Instruction *> roots;
    for (llvm::Instruction &i : llvm::instructions(fn))
      if (i.getType()->isIntegerTy(1) && supported(&i) &&
          llvm::any_of(i.users(), [](llvm::User *u) {
            return llvm::isa<llvm::BranchInst, llvm::SelectInst>(u);
          }))
        roots.push_back(&i);
    for (llvm::Instruction *root : roots) {
      if (root->use_empty() || proofs >= 400)
        continue;
      Cone c;
      if (!buildCone(root, c, 300) || c.ops.size() < 2 || c.leaves.empty() ||
          c.leaves.size() > 8)
        continue;
      std::vector<unsigned> widths;
      for (llvm::Value *l : c.leaves)
        widths.push_back(laneWidth(l->getType()));
      // All samples must agree before a proof is tried.
      std::optional<bool> value;
      bool agree = true;
      for (auto &in : samplesFor(widths, 160)) {
        auto v = evaluate(c, root, in);
        if (!v) {
          agree = false;
          break;
        }
        bool b = v->getBoolValue();
        if (value && *value != b) {
          agree = false;
          break;
        }
        value = b;
      }
      if (!agree || !value)
        continue;
      std::vector<z3::expr> vars;
      for (unsigned k = 0; k < c.leaves.size(); ++k)
        vars.push_back(z.bv_const(("p" + std::to_string(k)).c_str(), widths[k]));
      auto lhs = encode(z, c, root, vars);
      if (!lhs)
        continue;
      ++proofs;
      z3::solver s(z);
      z3::params p(z);
      p.set("timeout", 2000u);
      s.set(p);
      s.add(*lhs != z.bv_val(*value ? 1 : 0, 1));
      if (s.check() != z3::unsat)
        continue;
      if (examples && examples->size() < 20) {
        std::string where = "value";
        if (const llvm::DebugLoc &dl = root->getDebugLoc(); dl && dl.getLine())
          where = llvm::formatv("{0:x}", base + dl.getLine() - 1).str();
        examples->push_back(llvm::formatv("opaque predicate at {0}: always "
                                          "{1} ({2} ops, {3} inputs)",
                                          where, *value ? "true" : "false",
                                          c.ops.size(), c.leaves.size())
                                .str());
      }
      root->replaceAllUsesWith(llvm::ConstantInt::getBool(m.getContext(), *value));
      llvm::RecursivelyDeleteTriviallyDeadInstructions(root);
      ++done;
    }
  }
  return done;
}

unsigned service::readableCleanups(llvm::Module &m) {
  unsigned n = 0;
  for (llvm::Function &fn : m) {
    if (fn.isDeclaration())
      continue;
    for (bool changed = true; changed && n < 10000;) {
      changed = false;
      for (llvm::Instruction &i : llvm::instructions(fn)) {
        // trunc(x op y) -> trunc(x) op trunc(y): the low bits of +, -, *,
        // &, |, ^ and shifts left by a constant depend only on low bits.
        if (auto *t = llvm::dyn_cast<llvm::TruncInst>(&i)) {
          // (a narrow copy for the trunc; other users keep the wide value)
          auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(t->getOperand(0));
          if (!bo || !t->getType()->isIntegerTy())
            continue;
          unsigned op = bo->getOpcode();
          bool ok = op == llvm::Instruction::Add || op == llvm::Instruction::Sub ||
                    op == llvm::Instruction::Mul || op == llvm::Instruction::And ||
                    op == llvm::Instruction::Or || op == llvm::Instruction::Xor;
          if (op == llvm::Instruction::Shl)
            if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)))
              ok = k->getZExtValue() < t->getType()->getIntegerBitWidth();
          if (!ok)
            continue;
          llvm::IRBuilder<> b(t);
          llvm::Value *x = b.CreateTrunc(bo->getOperand(0), t->getType());
          llvm::Value *y = op == llvm::Instruction::Shl
                               ? b.CreateTrunc(bo->getOperand(1), t->getType())
                               : b.CreateTrunc(bo->getOperand(1), t->getType());
          llvm::Value *r = b.CreateBinOp(llvm::Instruction::BinaryOps(op), x, y);
          t->replaceAllUsesWith(r);
          t->eraseFromParent();
          if (bo->use_empty())
            bo->eraseFromParent();
          ++n;
          changed = true;
          break;
        }
        // select(x <s 0, -2^w, 0) over a w-bit x, at a wider type, is
        // sext(x) - zext(x): `zext(x) + that` (how a split sign extension
        // looks) then folds into sext(x).
        if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(&i)) {
          auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(sel->getCondition());
          auto *tv = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto *fv = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (!cmp || !tv || !fv || !sel->getType()->isIntegerTy())
            continue;
          llvm::Value *x = cmp->getOperand(0);
          auto *zero = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1));
          auto *xt = llvm::dyn_cast<llvm::IntegerType>(x->getType());
          unsigned W = sel->getType()->getIntegerBitWidth();
          if (!zero || !xt || xt->getBitWidth() >= W)
            continue;
          APInt hi = APInt::getHighBitsSet(W, W - xt->getBitWidth());
          bool neg = cmp->getPredicate() == llvm::ICmpInst::ICMP_SLT && zero->isZero();
          bool nonneg = cmp->getPredicate() == llvm::ICmpInst::ICMP_SGT && zero->isMinusOne();
          const llvm::ConstantInt *ifNeg = neg ? tv : nonneg ? fv : nullptr;
          const llvm::ConstantInt *ifPos = neg ? fv : nonneg ? tv : nullptr;
          if (!ifNeg || ifNeg->getValue() != hi || !ifPos->isZero())
            continue;
          llvm::IRBuilder<> b(sel);
          llvm::Value *r = b.CreateSub(b.CreateSExt(x, sel->getType()),
                                       b.CreateZExt(x, sel->getType()));
          sel->replaceAllUsesWith(r);
          sel->eraseFromParent();
          llvm::RecursivelyDeleteTriviallyDeadInstructions(cmp);
          ++n;
          changed = true;
          break;
        }
      }
    }
  }
  return n;
}

unsigned service::simplifySmallConditions(llvm::Module &m) {
  unsigned done = 0;
  for (llvm::Function &fn : m) {
    if (fn.isDeclaration())
      continue;
    std::vector<llvm::Instruction *> roots;
    for (llvm::Instruction &i : llvm::instructions(fn))
      if (i.getType()->isIntegerTy(1) && supported(&i) &&
          llvm::any_of(i.users(), [](llvm::User *u) {
            return llvm::isa<llvm::BranchInst, llvm::SelectInst>(u);
          }))
        roots.push_back(&i);
    for (llvm::Instruction *root : roots) {
      if (root->use_empty())
        continue;
      Cone c;
      if (!buildCone(root, c, 300) || c.ops.size() < 2 || c.leaves.size() != 1)
        continue;
      // The one input, narrowed past extensions: its values are enumerated.
      llvm::Value *leaf = c.leaves[0];
      llvm::Value *src = leaf;
      bool sx = false;
      if (auto *e = llvm::dyn_cast<llvm::ZExtInst>(leaf))
        src = e->getOperand(0);
      else if (auto *e = llvm::dyn_cast<llvm::SExtInst>(leaf)) {
        src = e->getOperand(0);
        sx = true;
      }
      if (!src->getType()->isIntegerTy())
        continue;
      unsigned sw = src->getType()->getIntegerBitWidth();
      unsigned lw = laneWidth(leaf->getType());
      if (sw > 16 || !leaf->getType()->isIntegerTy())
        continue;
      if (c.ops.size() == 1 && llvm::isa<llvm::ICmpInst>(root))
        continue;  // already a single comparison
      std::vector<bool> table(size_t(1) << sw);
      bool ok = forAllInputs({sw}, [&](const std::vector<APInt> &in) {
        APInt lv = src == leaf ? in[0] : sx ? in[0].sext(lw) : in[0].zext(lw);
        auto v = evaluate(c, root, {lv});
        if (!v)
          return false;
        table[in[0].getZExtValue()] = v->getBoolValue();
        return true;
      });
      if (!ok)
        continue;
      size_t ones = std::count(table.begin(), table.end(), true);
      size_t N = table.size();
      llvm::IRBuilder<> b(root);
      llvm::Value *r = nullptr;
      auto k = [&](uint64_t v) { return llvm::ConstantInt::get(src->getType(), v); };
      if (ones == 0 || ones == N)
        continue;  // constant: the opaque-predicate pass's job
      if (ones == 1)
        r = b.CreateICmpEQ(src, k(std::find(table.begin(), table.end(), true) - table.begin()));
      else if (ones == N - 1)
        r = b.CreateICmpNE(src, k(std::find(table.begin(), table.end(), false) - table.begin()));
      else {
        // x <s 0 / x >=s 0: the upper half of the unsigned values
        bool lowFalse = true, lowTrue = true;
        for (size_t v = 0; v < N; ++v) {
          bool upper = v >= N / 2;
          lowFalse &= table[v] == upper;
          lowTrue &= table[v] == !upper;
        }
        if (lowFalse)
          r = b.CreateICmpSLT(src, k(0));
        else if (lowTrue)
          r = b.CreateICmpSGE(src, k(0));
      }
      if (!r)
        continue;
      root->replaceAllUsesWith(r);
      llvm::RecursivelyDeleteTriviallyDeadInstructions(root);
      ++done;
    }
  }
  return done;
}

#else

unsigned kraftwerk::service::simplifyLLVMMBA(llvm::Module &,
                                             std::vector<std::string> *, bool) {
  return 0;
}
unsigned kraftwerk::service::readableCleanups(llvm::Module &) { return 0; }
unsigned kraftwerk::service::simplifySmallConditions(llvm::Module &) { return 0; }
unsigned kraftwerk::service::proveConstantConditions(llvm::Module &,
                                                     std::vector<std::string> *,
                                                     uint64_t) {
  return 0;
}

#endif

//===----------------------------------------------------------------------===//
// Stack provenance
//===----------------------------------------------------------------------===//

namespace {
struct StackAddr {
  llvm::AllocaInst *alloca = nullptr;
  llvm::APInt off{64, 0};
  llvm::Value *var = nullptr; // at most one non-constant term
};

std::optional<StackAddr> stackAddr(llvm::Value *v, unsigned depth = 0) {
  if (depth > 16)
    return std::nullopt;
  if (auto *p = llvm::dyn_cast<llvm::PtrToIntInst>(v))
    if (auto *a = llvm::dyn_cast<llvm::AllocaInst>(p->getPointerOperand()))
      if (p->getType()->isIntegerTy(64))
        return StackAddr{a, llvm::APInt(64, 0), nullptr};
  auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
  if (!bo || !bo->getType()->isIntegerTy(64))
    return std::nullopt;
  if (bo->getOpcode() == llvm::Instruction::Add) {
    for (unsigned i = 0; i < 2; ++i)
      if (auto s = stackAddr(bo->getOperand(i), depth + 1)) {
        llvm::Value *other = bo->getOperand(1 - i);
        if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(other)) {
          s->off += k->getValue();
          return s;
        }
        if (s->var)
          return std::nullopt;
        s->var = other;
        return s;
      }
  }
  if (bo->getOpcode() == llvm::Instruction::Sub)
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1)))
      if (auto s = stackAddr(bo->getOperand(0), depth + 1)) {
        s->off -= k->getValue();
        return s;
      }
  return std::nullopt;
}
} // namespace

unsigned kraftwerk::service::fixStackProvenance(llvm::Module &m) {
  unsigned n = 0;
  for (llvm::Function &fn : m) {
    std::vector<llvm::IntToPtrInst *> casts;
    for (llvm::Instruction &i : llvm::instructions(fn))
      if (auto *c = llvm::dyn_cast<llvm::IntToPtrInst>(&i))
        casts.push_back(c);
    for (llvm::IntToPtrInst *c : casts) {
      auto s = stackAddr(c->getOperand(0));
      if (!s)
        continue;
      llvm::IRBuilder<> b(c);
      llvm::Value *off = b.getInt64(s->off.getZExtValue());
      if (s->var)
        off = s->off.isZero() ? s->var : b.CreateAdd(s->var, off);
      llvm::Value *p = b.CreateGEP(b.getInt8Ty(), s->alloca, off);
      c->replaceAllUsesWith(p);
      c->eraseFromParent();
      ++n;
    }
  }
  return n;
}
