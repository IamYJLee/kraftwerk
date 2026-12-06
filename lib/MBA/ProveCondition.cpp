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

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"

#include <chrono>
#include <functional>
#include <unordered_map>
#include <cstdlib>
#include "llvm/Support/raw_ostream.h"

#include <fstream>
#include <mutex>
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

/// KRAFTWERK_PROVE_LOG=FILE: one line per proof request, for measuring how
/// often the same condition shapes recur (a proof cache keyed on shape):
///   kind  shape-hash  template-hash  ops  leaves  verdict  usec  location
/// The shape is the cone in evaluation order: each op with its predicate,
/// result width and operands (earlier ops, leaves by first use, constants);
/// the template hash blanks out the constant values.
struct ProofLog {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  static std::ofstream *file() {
    static std::ofstream *f = [] () -> std::ofstream * {
      const char *path = getenv("KRAFTWERK_PROVE_LOG");
      return path ? new std::ofstream(path, std::ios::app) : nullptr;
    }();
    return f;
  }
  static std::string shape(const Cone &c, llvm::ArrayRef<Value> roots,
                           bool constants) {
    llvm::DenseMap<Value, unsigned> opIdx, leafIdx;
    for (unsigned i = 0; i < c.leaves.size(); ++i)
      leafIdx[c.leaves[i]] = i;
    std::string out;
    llvm::raw_string_ostream os(out);
    auto ref = [&](Value v) {
      APInt k;
      if (matchPattern(v, m_ConstantInt(&k))) {
        os << "#";
        if (constants)
          os << k.getZExtValue();
        os << ":" << k.getBitWidth();
      } else if (auto it = opIdx.find(v); it != opIdx.end()) {
        os << "o" << it->second;
      } else if (auto it = leafIdx.find(v); it != leafIdx.end()) {
        os << "l" << it->second << ":" << widthOf(v);
      } else {
        os << "?";
      }
    };
    for (Operation *op : c.ops) {
      os << op->getName().stripDialect();
      if (auto cmp = dyn_cast<arith::CmpIOp>(op))
        os << "." << arith::stringifyCmpIPredicate(cmp.getPredicate());
      os << ":" << widthOf(op->getResult(0)) << "(";
      for (Value o : op->getOperands()) {
        ref(o);
        os << ",";
      }
      os << ");";
      opIdx[op->getResult(0)] = opIdx.size();
    }
    os << "->";
    for (Value r : roots) {
      ref(r);
      os << ",";
    }
    return out;
  }
  void write(const char *kind, const Cone &c, llvm::ArrayRef<Value> roots,
             llvm::StringRef extra, const char *verdict) {
    std::ofstream *f = file();
    if (!f || roots.empty())
      return;
    auto usec = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    std::string at;
    llvm::raw_string_ostream os(at);
    roots[0].getLoc().print(os);
    size_t h1 = std::hash<std::string>()(shape(c, roots, true) + extra.str());
    size_t h2 = std::hash<std::string>()(shape(c, roots, false) + extra.str());
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    *f << kind << "\t" << std::hex << h1 << "\t" << h2 << std::dec << "\t"
       << c.ops.size() << "\t" << c.leaves.size() << "\t" << verdict << "\t"
       << usec << "\t" << at << "\n";
    f->flush();
  }
};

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

/// Constants are encoded as their values, or by `constHook` when it returns
/// a term (the proof cache's generalization treats them as variables).
using ConstHook = std::function<std::optional<z3::expr>(Value)>;

std::optional<std::vector<z3::expr>>
encodeRoots(z3::context &z, const Cone &c, llvm::ArrayRef<Value> roots,
            const std::vector<z3::expr> &vars,
            const ConstHook &constHook = nullptr);

std::optional<z3::expr> encode(z3::context &z, const Cone &c, Value root,
                               const std::vector<z3::expr> &vars) {
  auto r = encodeRoots(z, c, {root}, vars);
  if (!r)
    return std::nullopt;
  return (*r)[0];
}

std::optional<std::vector<z3::expr>>
encodeRoots(z3::context &z, const Cone &c, llvm::ArrayRef<Value> roots,
            const std::vector<z3::expr> &vars, const ConstHook &constHook) {
  llvm::DenseMap<Value, unsigned> idx;
  std::vector<z3::expr> terms;
  for (unsigned k = 0; k < c.leaves.size(); ++k) {
    idx[c.leaves[k]] = terms.size();
    terms.push_back(vars[k]);
  }
  auto get = [&](Value v) -> std::optional<z3::expr> {
    if (constHook)
      if (auto t = constHook(v))
        return t;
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

//===----------------------------------------------------------------------===//
// Proof cache
//
// Obfuscators instantiate a small set of predicate templates thousands of
// times, and the same obfuscator protects many programs: most proof requests
// repeat (measured on protected binaries: 91-99% of the requests in a lift
// have a shape seen before in it). Requests are keyed on their canonical
// form: the cone's operations in evaluation order with predicates, widths,
// leaves numbered by first use, and the constants. Two layers:
//
// - Exact entries (E): the same formula (same constants), any verdict. Sound
//   by construction.
// - General entries (G), for opaque predicates proven constant: the
//   template (constants as placeholders) plus, per constant, the known bits
//   (mask, value) the proof needs; an entry answers any request whose
//   constants it covers. Made in training (KRAFTWERK_PROOF_TRAIN=1): Z3
//   relaxes each constant as far as the proof still holds for every value
//   it covers (all values, only some low bits, or the exact value). Divisors
//   and shift amounts stay exact. This is the "best local transformer as a
//   lookup table" construction of Kennedy et al., "A Fistful of Abstract
//   Values" (POPL 2027), for known bits of constants.
//
// Files (lines "E kind key verdict" / "G kind template n masks verdict"):
// - share/kraftwerk/proofs-v1.tsv next to the executable (or data/ in the
//   source tree): the pre-trained cache shipped with a release, read-only;
// - the user cache, KRAFTWERK_PROOF_CACHE or <cache dir>/kraftwerk/
//   proofs-v1.tsv, read and appended; KRAFTWERK_PROOF_CACHE=off disables
//   both files (the in-process cache stays).
//===----------------------------------------------------------------------===//

namespace {

constexpr const char *kCacheVersion = "kraftwerk-proofs-v1";

/// A request in canonical form.
struct ProofKey {
  std::string tmpl;            // constants as placeholders #k:w
  std::vector<Value> consts;   // the constant Values, by placeholder
  std::vector<APInt> values;   // their values
  std::vector<bool> exactOnly; // divisor or shift amount: never generalized
  std::string exactHash, tmplHash;
};

std::string hash128(llvm::StringRef s) {
  llvm::SHA256 h;
  h.update(kCacheVersion);
  h.update(s);
  auto d = h.final();
  return llvm::toHex(llvm::ArrayRef<uint8_t>(d.data(), 16), true);
}

ProofKey canonicalKey(const Cone &c, llvm::ArrayRef<Value> roots,
                      llvm::StringRef kind, llvm::StringRef extra) {
  ProofKey k;
  llvm::DenseMap<Value, unsigned> opIdx, leafIdx, constIdx;
  for (unsigned i = 0; i < c.leaves.size(); ++i)
    leafIdx[c.leaves[i]] = i;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << kind << "|" << extra << "|";
  auto ref = [&](Value v, bool exactUse) {
    APInt x;
    if (matchPattern(v, m_ConstantInt(&x))) {
      auto [it, fresh] = constIdx.try_emplace(v, k.consts.size());
      if (fresh) {
        k.consts.push_back(v);
        k.values.push_back(x);
        k.exactOnly.push_back(false);
      }
      if (exactUse)
        k.exactOnly[it->second] = true;
      os << "#" << it->second << ":" << x.getBitWidth();
    } else if (auto it = opIdx.find(v); it != opIdx.end()) {
      os << "o" << it->second;
    } else if (auto it = leafIdx.find(v); it != leafIdx.end()) {
      os << "l" << it->second << ":" << widthOf(v);
    } else {
      os << "?";
    }
  };
  for (Operation *op : c.ops) {
    os << op->getName().stripDialect();
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      os << "." << arith::stringifyCmpIPredicate(cmp.getPredicate());
    os << ":" << widthOf(op->getResult(0)) << "(";
    bool exactSecond = isa<arith::DivSIOp, arith::RemSIOp, arith::ShLIOp,
                           arith::ShRUIOp, arith::ShRSIOp>(op);
    for (auto [i, o] : llvm::enumerate(op->getOperands())) {
      ref(o, exactSecond && i == 1);
      os << ",";
    }
    os << ");";
    opIdx[op->getResult(0)] = opIdx.size();
  }
  os << "->";
  for (Value r : roots) {
    ref(r, false);
    os << ",";
  }
  k.tmpl = out;
  std::string exact = out + "|=";
  for (const APInt &v : k.values)
    exact += llvm::toString(v, 16, false) + ",";
  k.exactHash = hash128(exact);
  k.tmplHash = hash128(out);
  return k;
}

struct General {
  std::vector<APInt> mask, value; // per constant: known bits
  char verdict;
};

class ProofCache {
public:
  static ProofCache &get() {
    static ProofCache c;
    return c;
  }

  std::optional<char> lookup(llvm::StringRef kind, const ProofKey &k) {
    std::lock_guard<std::mutex> g(mu);
    if (auto it = exact.find(key(kind, k.exactHash)); it != exact.end())
      return it->second;
    auto it = general.find(key(kind, k.tmplHash));
    if (it == general.end())
      return std::nullopt;
    for (const General &e : it->second) {
      if (e.mask.size() != k.values.size())
        continue;
      bool covers = true;
      for (unsigned i = 0; i < k.values.size() && covers; ++i)
        covers = e.mask[i].getBitWidth() == k.values[i].getBitWidth() &&
                 (k.values[i] & e.mask[i]) == e.value[i];
      if (covers)
        return e.verdict;
    }
    return std::nullopt;
  }

  void storeExact(llvm::StringRef kind, const ProofKey &k, char verdict) {
    std::lock_guard<std::mutex> g(mu);
    if (!exact.try_emplace(key(kind, k.exactHash), verdict).second)
      return;
    append(llvm::formatv("E\t{0}\t{1}\t{2}\n", kind, k.exactHash, verdict).str());
  }

  void storeGeneral(llvm::StringRef kind, const ProofKey &k, General e) {
    std::string masks;
    for (unsigned i = 0; i < e.mask.size(); ++i)
      masks += llvm::formatv("{0}{1}/{2}:{3}", i ? "," : "",
                             e.mask[i].getBitWidth(),
                             llvm::toString(e.mask[i], 16, false),
                             llvm::toString(e.value[i], 16, false))
                   .str();
    std::lock_guard<std::mutex> g(mu);
    auto &list = general[key(kind, k.tmplHash)];
    for (const General &o : list)
      if (o.mask == e.mask && o.value == e.value)
        return;
    list.push_back(e);
    append(llvm::formatv("G\t{0}\t{1}\t{2}\t{3}\t{4}\n", kind, k.tmplHash,
                         e.mask.size(), masks, e.verdict)
               .str());
  }

  bool training() const { return train; }

private:
  std::mutex mu;
  std::unordered_map<std::string, char> exact;
  std::unordered_map<std::string, std::vector<General>> general;
  std::string userPath;
  bool train = false;

  static std::string key(llvm::StringRef kind, llvm::StringRef h) {
    return (kind + ":" + h).str();
  }

  ProofCache() {
    train = getenv("KRAFTWERK_PROOF_TRAIN") != nullptr;
    const char *env = getenv("KRAFTWERK_PROOF_CACHE");
    if (env && llvm::StringRef(env) == "off")
      return;
    // The pre-trained cache: share/kraftwerk next to the executable, else
    // the source tree's data/ (a development build).
    std::string exe = llvm::sys::fs::getMainExecutable(
        nullptr, reinterpret_cast<void *>(&kraftwerk::mba::proveConstantCondition));
    llvm::SmallString<256> shipped(llvm::sys::path::parent_path(exe));
    llvm::sys::path::append(shipped, "..", "share", "kraftwerk", "proofs-v1.tsv");
    if (llvm::sys::fs::exists(shipped))
      load(shipped);
#ifdef KRAFTWERK_DATA_DIR
    else
      load(KRAFTWERK_DATA_DIR "/proofs-v1.tsv");
#endif
    if (env) {
      userPath = env;
    } else {
      llvm::SmallString<256> dir;
      if (llvm::sys::path::cache_directory(dir)) {
        llvm::sys::path::append(dir, "kraftwerk", "proofs-v1.tsv");
        userPath = std::string(dir);
      }
    }
    if (!userPath.empty())
      load(userPath);
  }

  void load(llvm::StringRef path) {
    // Volatile: other lifts may append while this one reads (parallel
    // training), so read it instead of mapping it, and need no terminator.
    auto buf = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                           /*RequiresNullTerminator=*/false,
                                           /*IsVolatile=*/true);
    if (!buf)
      return;
    llvm::SmallVector<llvm::StringRef> lines, f, parts, mv;
    (*buf)->getBuffer().split(lines, '\n', -1, false);
    for (llvm::StringRef line : lines) {
      f.clear();
      line.split(f, '\t');
      if (f.size() == 4 && f[0] == "E" && f[3].size() == 1) {
        exact.try_emplace(key(f[1], f[2]), f[3][0]);
      } else if (f.size() == 6 && f[0] == "G" && f[5].size() == 1) {
        General e;
        e.verdict = f[5][0];
        unsigned n = 0;
        if (f[3].getAsInteger(10, n))
          continue;
        parts.clear();
        if (n)
          f[4].split(parts, ',');
        if (parts.size() != n)
          continue;
        bool ok = true;
        for (llvm::StringRef p : parts) {
          auto [w, rest] = p.split('/');
          auto [m, v] = rest.split(':');
          unsigned width;
          if (w.getAsInteger(10, width) || !width) {
            ok = false;
            break;
          }
          e.mask.push_back(APInt(width, m, 16));
          e.value.push_back(APInt(width, v, 16));
        }
        if (ok)
          general[key(f[1], f[2])].push_back(std::move(e));
      }
    }
  }

  void append(const std::string &line) {
    if (userPath.empty())
      return;
    static bool dirMade = false;
    if (!dirMade) {
      llvm::sys::fs::create_directories(llvm::sys::path::parent_path(userPath));
      dirMade = true;
    }
    // One unbuffered write per line on an append-mode file: lines from
    // lifts running in parallel do not interleave.
    int fd;
    if (llvm::sys::fs::openFileForWrite(userPath, fd,
                                        llvm::sys::fs::CD_OpenAlways,
                                        llvm::sys::fs::OF_Append))
      return;
    llvm::raw_fd_ostream out(fd, /*shouldClose=*/true, /*unbuffered=*/true);
    out << line;
  }
};

/// Training: the most general known bits of the constants under which
/// `cond` is still `value` for every input (Z3, a few queries per entry).
std::optional<General> generalize(const Cone &c, Value cond, bool value,
                                  const ProofKey &k) {
  unsigned n = k.consts.size();
  z3::context z;
  std::vector<z3::expr> leaves, cvars;
  for (unsigned i = 0; i < c.leaves.size(); ++i)
    leaves.push_back(z.bv_const(("l" + std::to_string(i)).c_str(), widthOf(c.leaves[i])));
  llvm::DenseMap<Value, unsigned> idx;
  for (unsigned i = 0; i < n; ++i) {
    idx[k.consts[i]] = i;
    cvars.push_back(z.bv_const(("k" + std::to_string(i)).c_str(), k.values[i].getBitWidth()));
  }
  ConstHook hook = [&](Value v) -> std::optional<z3::expr> {
    if (auto it = idx.find(v); it != idx.end())
      return cvars[it->second];
    return std::nullopt;
  };
  auto e = encodeRoots(z, c, {cond}, leaves, hook);
  if (!e)
    return std::nullopt;
  auto bv = [&](const APInt &x) {
    llvm::SmallString<64> s;
    x.toStringUnsigned(s, 10);
    return z.bv_val(s.c_str(), x.getBitWidth());
  };
  // Does the proof hold for every constant value the masks cover?
  auto holds = [&](const std::vector<APInt> &mask) {
    z3::solver s(z);
    z3::params p(z);
    p.set("timeout", 1000u);
    s.set(p);
    for (unsigned i = 0; i < n; ++i)
      if (!mask[i].isZero())
        s.add((cvars[i] & bv(mask[i])) == bv(k.values[i] & mask[i]));
    s.add((*e)[0] != z.bv_val(value ? 1 : 0, 1));
    return s.check() == z3::unsat;
  };
  std::vector<APInt> mask;
  for (unsigned i = 0; i < n; ++i)
    mask.push_back(APInt::getAllOnes(k.values[i].getBitWidth()));
  // Everything that may be generalized at once, then constant by constant:
  // unknown, else the fewest known low bits (monotone: more known bits only
  // shrink the set), else exact.
  std::vector<APInt> all = mask;
  for (unsigned i = 0; i < n; ++i)
    if (!k.exactOnly[i])
      all[i] = APInt(mask[i].getBitWidth(), 0);
  if (holds(all)) {
    mask = all;
  } else {
    for (unsigned i = 0; i < n; ++i) {
      if (k.exactOnly[i])
        continue;
      unsigned w = mask[i].getBitWidth();
      unsigned lo = 0, hi = w; // holds with hi low bits known (exact)
      while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        std::vector<APInt> m = mask;
        m[i] = APInt::getLowBitsSet(w, mid);
        if (holds(m))
          hi = mid;
        else
          lo = mid + 1;
      }
      mask[i] = APInt::getLowBitsSet(w, hi);
    }
  }
  General g;
  g.mask = mask;
  for (unsigned i = 0; i < n; ++i)
    g.value.push_back(k.values[i] & mask[i]);
  g.verdict = value ? 'T' : 'F';
  return g;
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
  ProofLog plog;
  if (!build(cond, c, maxOps, maxLeaves)) {
    plog.write("const", c, {cond}, "", "too-big");
    return std::nullopt;
  }
  if (c.ops.size() < 2 || c.leaves.empty())
    return std::nullopt;
  ProofCache &cache = ProofCache::get();
  ProofKey key = canonicalKey(c, {cond}, "const", "");
  if (auto hit = cache.lookup("const", key)) {
    plog.write("const", c, {cond}, "", "cache-hit");
    if (*hit == 'T' || *hit == 'F')
      return *hit == 'T';
    return std::nullopt;
  }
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
      return plog.write("const", c, {cond}, "", "eval-failed"),
             report("evaluation failed"), std::nullopt;
    if (value && *value != v->getBoolValue())
      return cache.storeExact("const", key, 'N'),
             plog.write("const", c, {cond}, "", "differs"),
             report("differs"), std::nullopt;
    value = v->getBoolValue();
  }
  report("same on all samples");
  z3::context z;
  std::vector<z3::expr> vars;
  for (unsigned k = 0; k < widths.size(); ++k)
    vars.push_back(z.bv_const(("c" + std::to_string(k)).c_str(), widths[k]));
  auto e = encode(z, c, cond, vars);
  if (!e)
    return plog.write("const", c, {cond}, "", "not-encodable"), std::nullopt;
  z3::solver s(z);
  z3::params p(z);
  p.set("timeout", 2000u);
  s.set(p);
  s.add(*e != z.bv_val(*value ? 1 : 0, 1));
  z3::check_result r = s.check();
  if (r != z3::unsat) {
    if (r == z3::sat)
      cache.storeExact("const", key, 'N');
    plog.write("const", c, {cond}, "",
               r == z3::unknown ? "z3-timeout" : "z3-not-constant");
    return std::nullopt;
  }
  plog.write("const", c, {cond}, "", *value ? "proven-true" : "proven-false");
  cache.storeExact("const", key, *value ? 'T' : 'F');
  if (cache.training())
    if (auto g = generalize(c, cond, *value, key))
      cache.storeGeneral("const", key, std::move(*g));
  return value;
}

std::optional<uint64_t> kraftwerk::mba::proveConstantValue(Value val,
                                                           unsigned lowBits) {
  unsigned w = widthOf(val);
  if (!w || w > 64)
    return std::nullopt;
  unsigned checkBits = (lowBits && lowBits < w) ? lowBits : w;
  if (auto k = constOf(val))
    return k->trunc(checkBits).getZExtValue();
  Cone c;
  static unsigned maxOps = getenv("KRAFTWERK_PROVE_CONST_OPS")
                               ? unsigned(atoi(getenv("KRAFTWERK_PROVE_CONST_OPS")))
                               : 2000;
  static unsigned maxLeaves =
      getenv("KRAFTWERK_PROVE_CONST_LEAVES")
          ? unsigned(atoi(getenv("KRAFTWERK_PROVE_CONST_LEAVES")))
          : 12;
  if (!build(val, c, maxOps, maxLeaves))
    return std::nullopt;
  if (c.ops.empty())
    return std::nullopt;
  std::vector<unsigned> widths;
  for (Value l : c.leaves)
    widths.push_back(widthOf(l));
  std::optional<uint64_t> candidate;
  for (auto &in : samples(widths)) {
    auto v = evaluate(c, val, in);
    if (!v)
      return std::nullopt;
    uint64_t cur = v->trunc(checkBits).getZExtValue();
    if (candidate && *candidate != cur)
      return std::nullopt;
    candidate = cur;
  }
  if (!candidate)
    return std::nullopt;
  z3::context z;
  std::vector<z3::expr> vars;
  for (unsigned k = 0; k < widths.size(); ++k)
    vars.push_back(z.bv_const(("v" + std::to_string(k)).c_str(), widths[k]));
  auto e = encode(z, c, val, vars);
  if (!e)
    return std::nullopt;
  z3::expr target = (checkBits < w) ? e->extract(checkBits - 1, 0) : *e;
  z3::solver s(z);
  z3::params p(z);
  p.set("timeout", 2000u);
  s.set(p);
  s.add(target != z.bv_val(*candidate, checkBits));
  if (s.check() != z3::unsat)
    return std::nullopt;
  return candidate;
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
  ProofLog plog;
  std::string factBits = "|";
  for (auto &[v, b] : facts)
    factBits += b ? "1" : "0";
  for (Value r : roots)
    if (!build(r, c, 3000, 96, &seen))
      return plog.write("under", c, roots, factBits, "too-big"),
             report("cone too big"), PathValue::Unknown;
  ProofCache &cache = ProofCache::get();
  ProofKey key = canonicalKey(c, roots, "under", factBits);
  if (auto hit = cache.lookup("under", key)) {
    plog.write("under", c, roots, factBits, "cache-hit");
    switch (*hit) {
    case 'T': return PathValue::True;
    case 'F': return PathValue::False;
    case 'I': return PathValue::Infeasible;
    default: return PathValue::Unknown;
    }
  }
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
    return plog.write("under", c, roots, factBits, "z3-timeout"),
           report("timeout (1)"), PathValue::Unknown;
  z3::check_result zero = check(0);
  report(one == z3::sat && zero == z3::sat ? "both possible"
         : zero == z3::unknown             ? "timeout (0)"
                                           : "decided");
  PathValue result = PathValue::Unknown;
  if (one == z3::unsat && zero == z3::unsat)
    result = PathValue::Infeasible;
  else if (one == z3::unsat && zero == z3::sat)
    result = PathValue::False;
  else if (zero == z3::unsat && one == z3::sat)
    result = PathValue::True;
  if (zero != z3::unknown)
    cache.storeExact("under", key,
                     result == PathValue::Infeasible ? 'I'
                     : result == PathValue::False    ? 'F'
                     : result == PathValue::True     ? 'T'
                                                     : 'B');
  plog.write("under", c, roots, factBits,
             result == PathValue::Infeasible ? "infeasible"
             : result == PathValue::False    ? "proven-false"
             : result == PathValue::True     ? "proven-true"
             : zero == z3::unknown           ? "z3-timeout"
                                             : "both-possible");
  return result;
}

kraftwerk::mba::PathValue kraftwerk::mba::conditionUnderInputPredicate(
    Value cond, unsigned xWidth, const std::function<unsigned(Value)> &lowBitsOfX,
    const InputPredicate &pred) {
  if (widthOf(cond) != 1 || pred.width == 0 || pred.width > xWidth)
    return PathValue::Unknown;
  if (auto k = constOf(cond))
    return k->isZero() ? PathValue::False : PathValue::True;
  Cone c;
  if (!build(cond, c, 3000, 16))
    return PathValue::Unknown;
  z3::context z;
  z3::expr x = z.bv_const("x", xWidth);
  std::vector<z3::expr> vars;
  for (Value l : c.leaves) {
    unsigned b = lowBitsOfX(l);
    if (!b || b > xWidth || b != widthOf(l))
      return PathValue::Unknown; // the condition reads something else
    vars.push_back(b == xWidth ? x : x.extract(b - 1, 0));
  }
  auto es = encodeRoots(z, c, {cond}, vars);
  if (!es)
    return PathValue::Unknown;
  z3::expr xv = pred.width == xWidth ? x : x.extract(pred.width - 1, 0);
  llvm::SmallString<64> bs;
  pred.bound.zextOrTrunc(pred.width).toStringUnsigned(bs, 10);
  z3::expr k = z.bv_val(bs.c_str(), pred.width);
  z3::expr p = xv == k;
  switch (pred.kind) {
  case InputPredicate::UGT: p = z3::ugt(xv, k); break;
  case InputPredicate::UGE: p = z3::uge(xv, k); break;
  case InputPredicate::ULT: p = z3::ult(xv, k); break;
  case InputPredicate::ULE: p = z3::ule(xv, k); break;
  case InputPredicate::SGT: p = xv > k; break;
  case InputPredicate::SGE: p = xv >= k; break;
  case InputPredicate::SLT: p = xv < k; break;
  case InputPredicate::SLE: p = xv <= k; break;
  case InputPredicate::EQ: p = xv == k; break;
  case InputPredicate::NE: p = xv != k; break;
  }
  z3::solver s(z);
  z3::params prm(z);
  prm.set("timeout", 2000u);
  s.set(prm);
  s.add(p);
  if (s.check() == z3::unsat)
    return PathValue::Infeasible;
  auto possible = [&](unsigned v) {
    s.push();
    s.add((*es)[0] == z.bv_val(v, 1));
    z3::check_result r = s.check();
    s.pop();
    return r;
  };
  z3::check_result canTrue = possible(1), canFalse = possible(0);
  if (canFalse == z3::unsat && canTrue == z3::sat)
    return PathValue::True;
  if (canTrue == z3::unsat && canFalse == z3::sat)
    return PathValue::False;
  return PathValue::Unknown;
}

kraftwerk::mba::PathValue kraftwerk::mba::conditionUnderRelation(
    Value cond, llvm::ArrayRef<GuardInput> inputs,
    const std::function<std::vector<LeafPart>(Value)> &classify,
    const GuardRelation &rel) {
  if (widthOf(cond) != 1 || inputs.empty() || rel.width == 0 || rel.width > 128)
    return PathValue::Unknown;
  if (auto k = constOf(cond))
    return k->isZero() ? PathValue::False : PathValue::True;
  Cone c;
  if (!build(cond, c, 3000, 16))
    return PathValue::Unknown;
  z3::context z;
  std::vector<z3::expr> in;
  for (unsigned i = 0; i < inputs.size(); ++i)
    in.push_back(z.bv_const(("in" + std::to_string(i)).c_str(), inputs[i].varWidth));
  std::vector<z3::expr> vars;
  unsigned fresh = 0;
  for (Value l : c.leaves) {
    std::vector<LeafPart> parts = classify(l);
    unsigned w = widthOf(l);
    if (parts.empty() || !w)
      return PathValue::Unknown; // the condition reads something else
    std::sort(parts.begin(), parts.end(),
              [](const LeafPart &a, const LeafPart &b) { return a.leafBit < b.leafBit; });
    // Low to high: the parts, unconstrained bits in the gaps.
    std::optional<z3::expr> acc;
    unsigned at = 0;
    auto put = [&](z3::expr e) { acc = acc ? z3::concat(e, *acc) : e; };
    for (const LeafPart &pt : parts) {
      if (pt.input < 0 || unsigned(pt.input) >= inputs.size() || !pt.bits ||
          pt.bits > inputs[pt.input].varWidth || pt.leafBit < at || pt.leafBit + pt.bits > w)
        return PathValue::Unknown;
      if (pt.leafBit > at)
        put(z.bv_const(("gap" + std::to_string(fresh++)).c_str(), pt.leafBit - at));
      const z3::expr &v = in[pt.input];
      put(pt.bits == inputs[pt.input].varWidth ? v : v.extract(pt.bits - 1, 0));
      at = pt.leafBit + pt.bits;
    }
    if (at < w)
      put(z.bv_const(("gap" + std::to_string(fresh++)).c_str(), w - at));
    vars.push_back(*acc);
  }
  auto es = encodeRoots(z, c, {cond}, vars);
  if (!es)
    return PathValue::Unknown;
  auto fit = [&](z3::expr v, unsigned from, unsigned to, bool sgn) {
    if (from < to)
      return sgn ? z3::sext(v, to - from) : z3::zext(v, to - from);
    if (from > to)
      return v.extract(to - 1, 0);
    return v;
  };
  auto side = [&](const GuardSide &sd) -> std::optional<z3::expr> {
    unsigned w = sd.width;
    if (!w || w > 128)
      return std::nullopt;
    z3::expr acc = z.bv_val(int64_t(sd.constant), w);
    for (const GuardTerm &t : sd.terms) {
      if (t.input < 0 || unsigned(t.input) >= inputs.size())
        return std::nullopt;
      const GuardInput &g = inputs[t.input];
      unsigned cw = std::min(g.cWidth, g.varWidth);
      z3::expr v = cw == g.varWidth ? in[t.input] : in[t.input].extract(cw - 1, 0);
      v = fit(v, cw, w, g.isSigned);
      if (t.coeff != 1)
        v = v * z.bv_val(int64_t(t.coeff), w);
      acc = acc + v;
    }
    return fit(acc, w, rel.width, sd.isSigned);
  };
  auto sa = side(rel.lhs), sb = side(rel.rhs);
  if (!sa || !sb)
    return PathValue::Unknown;
  z3::expr a = *sa, b = *sb;
  z3::expr p = a == b;
  switch (rel.kind) {
  case InputPredicate::UGT: p = z3::ugt(a, b); break;
  case InputPredicate::UGE: p = z3::uge(a, b); break;
  case InputPredicate::ULT: p = z3::ult(a, b); break;
  case InputPredicate::ULE: p = z3::ule(a, b); break;
  case InputPredicate::SGT: p = a > b; break;
  case InputPredicate::SGE: p = a >= b; break;
  case InputPredicate::SLT: p = a < b; break;
  case InputPredicate::SLE: p = a <= b; break;
  case InputPredicate::EQ: p = a == b; break;
  case InputPredicate::NE: p = a != b; break;
  }
  z3::solver s(z);
  z3::params prm(z);
  prm.set("timeout", 2000u);
  s.set(prm);
  s.add(p);
  if (s.check() == z3::unsat)
    return PathValue::Infeasible;
  auto possible = [&](unsigned v) {
    s.push();
    s.add((*es)[0] == z.bv_val(v, 1));
    z3::check_result r = s.check();
    s.pop();
    return r;
  };
  z3::check_result canTrue = possible(1), canFalse = possible(0);
  if (canFalse == z3::unsat && canTrue == z3::sat)
    return PathValue::True;
  if (canTrue == z3::unsat && canFalse == z3::sat)
    return PathValue::False;
  return PathValue::Unknown;
}
