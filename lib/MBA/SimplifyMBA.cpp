//===- SimplifyMBA.cpp - MBA slices through SiMBA -------------------------===//
//
// mba-simplify cuts maximal expression trees out of scalar integer arith
// code (add, sub, mul, and, or, xor, shifts by constants) and hands those
// that mix arithmetic and bitwise operations to SiMBA. A result replaces the
// tree when it is smaller and exact: by construction (linear MBA, the
// truth-table method) or proven equivalent by Z3. Leaves are the values the
// tree does not compute itself (they become SiMBA variables) and constants.
//
//===----------------------------------------------------------------------===//

#include <chrono>
#include <mutex>
#include <unordered_map>
#include "kraftwerk/MBA/MBA.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/FormatVariadic.h"

#include "simba/Core.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::mba;

namespace {

bool isTreeOp(Operation *op) {
  if (!op || op->getNumResults() != 1)
    return false;
  auto t = dyn_cast<IntegerType>(op->getResult(0).getType());
  if (!t || t.getWidth() > 64 || t.getWidth() < 2)
    return false;
  if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
          arith::OrIOp, arith::XOrIOp>(op))
    return true;
  // Shifts only by an in-range constant (LLVM shifts by >= width are
  // poison, SiMBA's are not).
  if (isa<arith::ShLIOp, arith::ShRUIOp>(op)) {
    APInt c;
    return matchPattern(op->getOperand(1), m_ConstantInt(&c)) &&
           c.ult(t.getWidth());
  }
  return false;
}

class Converter {
public:
  Converter(unsigned width, unsigned maxNodes)
      : b(width), maxNodes(maxNodes) {}

  /// The expression computed by `v`, or a null Expr if it is too large.
  /// Arithmetic under a bitwise operator is a leaf (abstraction): each
  /// slice is then a linear MBA over its leaves, and inner slices have
  /// already been simplified when the outer one is converted.
  simba::Expr convert(Value v, bool underBitwise = false) {
    if (++nodes > maxNodes)
      return {};
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return b.constant(c);
    Operation *op = v.getDefiningOp();
    if (!isTreeOp(op))
      return leaf(v);
    bool bitwiseOp =
        isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::ShRUIOp>(op);
    if (underBitwise && !bitwiseOp)
      return leaf(v);
    ops.insert(op);
    auto sub = [&](unsigned i) {
      return convert(op->getOperand(i), bitwiseOp);
    };
    // x ^ -1 is bitwise not (SiMBA's linear form has no other constants
    // inside bitwise operations).
    if (auto x = dyn_cast<arith::XOrIOp>(op)) {
      APInt k;
      for (unsigned i = 0; i < 2; ++i)
        if (matchPattern(op->getOperand(1 - i), m_ConstantInt(&k)) &&
            k.isAllOnes()) {
          simba::Expr inner = sub(i);
          if (!inner)
            return {};
          bitwise = true;
          return b.bitNot(inner);
        }
    }
    simba::Expr x = sub(0);
    if (!x)
      return {};
    if (auto sh = dyn_cast<arith::ShLIOp>(op)) {
      APInt k;
      (void)matchPattern(sh.getRhs(), m_ConstantInt(&k));
      arith_ = true;
      return b.shl(x, unsigned(k.getZExtValue()));
    }
    simba::Expr y = sub(1);
    if (!y)
      return {};
    if (isa<arith::AddIOp>(op)) { arith_ = true; return b.add(x, y); }
    if (isa<arith::SubIOp>(op)) { arith_ = true; return b.sub(x, y); }
    if (isa<arith::MulIOp>(op)) { arith_ = true; return b.mul(x, y); }
    if (isa<arith::AndIOp>(op)) { bitwise = true; return b.bitAnd(x, y); }
    if (isa<arith::OrIOp>(op)) { bitwise = true; return b.bitOr(x, y); }
    if (isa<arith::XOrIOp>(op)) { bitwise = true; return b.bitXor(x, y); }
    if (isa<arith::ShRUIOp>(op)) { bitwise = true; return b.lshr(x, y); }
    return leaf(v);
  }

  simba::Expr leaf(Value v) {
    auto [it, inserted] = vars.try_emplace(v, leaves.size());
    if (inserted)
      leaves.push_back(v);
    return b.variable(it->second);
  }

  simba::ExprBuilder b;
  unsigned maxNodes;
  unsigned nodes = 0;
  bool arith_ = false, bitwise = false;
  llvm::SmallPtrSet<Operation *, 16> ops; // distinct ops of the slice
  llvm::DenseMap<Value, unsigned> vars;
  SmallVector<Value> leaves;
};

unsigned countNodes(const simba::Expr &e) {
  unsigned n = 1;
  for (unsigned i = 0; i < e.numOperands(); ++i)
    n += countNodes(e.operand(i));
  return n;
}

/// Rebuilds `e` as arith ops, or returns null if it uses something that
/// has no exact arith form here.
Value rebuild(OpBuilder &b, Location loc, IntegerType t, const simba::Expr &e,
              ArrayRef<Value> leaves) {
  auto fold = [&](auto make) -> Value {
    Value acc;
    for (unsigned i = 0; i < e.numOperands(); ++i) {
      Value x = rebuild(b, loc, t, e.operand(i), leaves);
      if (!x)
        return {};
      acc = acc ? make(acc, x) : x;
    }
    return acc;
  };
  switch (e.kind()) {
  case simba::Kind::Constant:
    return arith::ConstantOp::create(
        b, loc, t, b.getIntegerAttr(t, e.constant().zextOrTrunc(t.getWidth())));
  case simba::Kind::Variable:
    return e.variable() < leaves.size() ? leaves[e.variable()] : Value();
  case simba::Kind::Add: {
    // Terms c * t with c < 0 (and negative constants) are subtracted.
    Value acc;
    SmallVector<Value> negs;
    for (unsigned i = 0; i < e.numOperands(); ++i) {
      simba::Expr term = e.operand(i);
      bool negated = false;
      Value x;
      if (term.kind() == simba::Kind::Constant &&
          term.constant().isNegative()) {
        negated = true;
        x = arith::ConstantOp::create(
            b, loc, t, b.getIntegerAttr(t, -term.constant()));
      } else if (term.kind() == simba::Kind::Mul && term.numOperands() == 2 &&
                 term.operand(0).kind() == simba::Kind::Constant &&
                 term.operand(0).constant().isNegative()) {
        negated = true;
        APInt c = -term.operand(0).constant();
        Value y = rebuild(b, loc, t, term.operand(1), leaves);
        if (!y)
          return {};
        x = c.isOne() ? y
                      : arith::MulIOp::create(
                            b, loc,
                            arith::ConstantOp::create(b, loc, t,
                                                      b.getIntegerAttr(t, c)),
                            y)
                            .getResult();
      } else {
        x = rebuild(b, loc, t, term, leaves);
      }
      if (!x)
        return {};
      if (negated)
        negs.push_back(x);
      else
        acc = acc ? arith::AddIOp::create(b, loc, acc, x).getResult() : x;
    }
    if (!acc)
      acc = arith::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, 0));
    for (Value n : negs)
      acc = arith::SubIOp::create(b, loc, acc, n);
    return acc;
  }
  case simba::Kind::Mul:
    return fold([&](Value a, Value c) { return arith::MulIOp::create(b, loc, a, c).getResult(); });
  case simba::Kind::And:
    return fold([&](Value a, Value c) { return arith::AndIOp::create(b, loc, a, c).getResult(); });
  case simba::Kind::Or:
    return fold([&](Value a, Value c) { return arith::OrIOp::create(b, loc, a, c).getResult(); });
  case simba::Kind::Xor:
    return fold([&](Value a, Value c) { return arith::XOrIOp::create(b, loc, a, c).getResult(); });
  case simba::Kind::Not: {
    Value x = rebuild(b, loc, t, e.operand(0), leaves);
    if (!x)
      return {};
    Value ones = arith::ConstantOp::create(
        b, loc, t, b.getIntegerAttr(t, APInt::getAllOnes(t.getWidth())));
    return arith::XOrIOp::create(b, loc, x, ones);
  }
  case simba::Kind::Pow: {
    if (e.operand(1).kind() != simba::Kind::Constant)
      return {};
    uint64_t k = e.operand(1).constant().getZExtValue();
    if (k == 0 || k > 8)
      return {};
    Value x = rebuild(b, loc, t, e.operand(0), leaves);
    if (!x)
      return {};
    Value acc = x;
    for (uint64_t i = 1; i < k; ++i)
      acc = arith::MulIOp::create(b, loc, acc, x);
    return acc;
  }
  case simba::Kind::LShr: {
    // Only a constant, in-range shift amount has the same meaning in arith.
    if (e.operand(1).kind() != simba::Kind::Constant ||
        e.operand(1).constant().uge(t.getWidth()))
      return {};
    Value x = rebuild(b, loc, t, e.operand(0), leaves);
    Value s = rebuild(b, loc, t, e.operand(1), leaves);
    if (!x || !s)
      return {};
    return arith::ShRUIOp::create(b, loc, x, s);
  }
  case simba::Kind::UDiv:
  case simba::Kind::URem:
    return {};
  }
  return {};
}

/// Process-wide cache of simplification results (see runOnOperation).
std::mutex &cacheMutex() {
  static std::mutex m;
  return m;
}
std::unordered_map<std::string, simba::Result> &resultCache() {
  static std::unordered_map<std::string, simba::Result> c;
  return c;
}
bool cachedResult(const std::string &key, simba::Result &r) {
  std::lock_guard<std::mutex> g(cacheMutex());
  auto it = resultCache().find(key);
  if (it == resultCache().end())
    return false;
  r = it->second;
  return true;
}
void storeResult(const std::string &key, const simba::Result &r) {
  std::lock_guard<std::mutex> g(cacheMutex());
  if (resultCache().size() > 200000)
    resultCache().clear();
  resultCache()[key] = r;
}

struct SimplifyMBAPass
    : PassWrapper<SimplifyMBAPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SimplifyMBAPass)

  SimplifyMBAPass() = default;
  SimplifyMBAPass(const SimplifyMBAPass &o)
      : PassWrapper(o), opts(o.opts), stats(o.stats) {}
  SimplifyMBAPass(const SimplifyOptions &o, SimplifyStats *s)
      : opts(o), stats(s) {
    requireProof = o.requireProof;
  }

  StringRef getArgument() const override { return "mba-simplify"; }
  StringRef getDescription() const override {
    return "Simplify mixed boolean-arithmetic expressions with SiMBA";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect>();
  }

  Option<bool> requireProof{*this, "require-proof",
                            llvm::cl::desc("accept only exact results"),
                            llvm::cl::init(true)};

  void runOnOperation() override {
    opts.requireProof = requireProof;
    // Counted per run and merged at the end: the pass may run on several
    // functions in parallel, all reporting into the caller's stats.
    SimplifyStats st;
    if (stats) {
      std::lock_guard<std::mutex> g(statsMutex());
      st.maxExamples = stats->maxExamples;
    }
    // Every tree op is a candidate, in program order, so inner slices are
    // simplified before the slices that contain them.
    SmallVector<Operation *> roots;
    getOperation().walk([&](Operation *op) {
      if (isTreeOp(op))
        roots.push_back(op);
    });
    for (Operation *op : roots) {
      if (op->use_empty())
        continue;
      auto t = cast<IntegerType>(op->getResult(0).getType());
      Converter conv(t.getWidth(), opts.maxNodes);
      simba::Expr e = conv.convert(op->getResult(0));
      if (!e || !conv.arith_ || !conv.bitwise)
        continue;
      unsigned before = countNodes(e);
      if (before < opts.minNodes)
        continue;
      ++st.candidates;
      // The same expressions come back on every lift of the same code (the
      // resolver lifts a function once per iteration): results are cached
      // by the canonical text (variables numbered in visiting order, so the
      // result's variables mean the same leaves).
      std::string key = std::to_string(t.getWidth()) +
                        (opts.requireProof ? "p:" : "s:") + e.str();
      simba::Result r;
      if (!cachedResult(key, r)) {
        // KRAFTWERK_MBA_SLOW=MS: report expressions that take longer than
        // MS milliseconds, with the time of each step.
        static const long slowMs = [] {
          const char *v = getenv("KRAFTWERK_MBA_SLOW");
          return v ? std::atol(v) : -1L;
        }();
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        auto ms = [](Clock::time_point a, Clock::time_point b) {
          return std::chrono::duration<double, std::milli>(b - a).count();
        };
        // Linear MBAs come back exact by construction; anything else is
        // proven with Z3 before it is used.
        r = simba::simplify(e);
        auto t1 = Clock::now(), t2 = t1, t3 = t1;
        if (r.status == simba::Status::Simplified &&
            r.guarantee == simba::Guarantee::Sampled && opts.requireProof) {
          // Linear MBAs with constants inside the bitwise parts are decided
          // exactly without a solver (simba::decideLinearEquivalence); the
          // rest is proven by simplifying again with Z3.
          if (auto same = simba::decideLinearEquivalence(e, r.expr)) {
            if (*same) {
              r.guarantee = simba::Guarantee::Proven;
            } else {
              r.status = simba::Status::Invalid;
              r.guarantee = simba::Guarantee::None;
            }
          } else {
            simba::Options prove;
            prove.prove = true;
            r = simba::simplify(e, prove);
          }
          t2 = Clock::now();
        }
        // SiMBA's general route works up to 16 bits. For wider slices,
        // simplify at 16 bits and keep the candidate only if it is proven
        // equal at the full width.
        if (r.status != simba::Status::Simplified && t.getWidth() > 16) {
          simba::ExprBuilder narrow(16);
          simba::Result r16 = simba::simplify(narrow.import(e));
          if (r16.status == simba::Status::Simplified) {
            simba::Expr wide = conv.b.import(r16.expr);
            if (simba::proveEquivalent(e, wide)) {
              r.status = simba::Status::Simplified;
              r.guarantee = simba::Guarantee::Proven;
              r.expr = wide;
            }
          }
          t3 = Clock::now();
        }
        if (slowMs >= 0 && ms(t0, Clock::now()) >= double(slowMs)) {
          std::string at;
          llvm::raw_string_ostream os(at);
          op->getLoc().print(os);
          llvm::errs() << llvm::formatv(
              "mba slow {0:f1} ms (simplify {1:f1}, prove {2:f1}, 16-bit "
              "route {3:f1}) {4} i{5} {6} nodes, {7}: {8}\n",
              ms(t0, Clock::now()), ms(t0, t1),
              t2 > t1 ? ms(t1, t2) : 0.0, t3 > t1 ? ms(std::max(t1, t2), t3) : 0.0,
              at, t.getWidth(), before,
              r.status == simba::Status::Simplified ? "simplified" : "not simplified",
              e.str().substr(0, 300));
        }
        storeResult(key, r);
      }
      bool exact = r.guarantee == simba::Guarantee::Construction ||
                   r.guarantee == simba::Guarantee::Proven;
      static const bool debug = getenv("KRAFTWERK_MBA_DEBUG") != nullptr;
      auto reject = [&](const char *why) {
        ++st.rejected;
        if (debug) {
          std::string at;
          llvm::raw_string_ostream os(at);
          op->getLoc().print(os);
          llvm::errs() << "mba rejected (" << why << ") " << at << " i"
                       << t.getWidth() << " " << countNodes(e)
                       << " nodes: " << e.str().substr(0, 400);
          if (r.status == simba::Status::Simplified)
            llvm::errs() << "  ->  " << r.expr.str().substr(0, 200);
          llvm::errs() << "\n";
        }
      };
      if (r.status != simba::Status::Simplified) {
        reject(r.status == simba::Status::Skipped       ? "skipped"
               : r.status == simba::Status::Unsupported ? "unsupported"
               : r.status == simba::Status::Invalid     ? "invalid"
                                                        : "not simplified");
        continue;
      }
      if (opts.requireProof && !exact) {
        reject("not proven");
        continue;
      }
      // Rebuild, and keep it only if it needs fewer (non-constant) ops than
      // the slice it replaces.
      struct Counter : OpBuilder::Listener {
        void notifyOperationInserted(Operation *op,
                                     OpBuilder::InsertPoint) override {
          created.push_back(op);
        }
        SmallVector<Operation *> created;
      } counter;
      OpBuilder b(op, &counter);
      Value v = rebuild(b, op->getLoc(), t, r.expr, conv.leaves);
      unsigned newOps = llvm::count_if(counter.created, [](Operation *o) {
        return !isa<arith::ConstantOp>(o);
      });
      if (!v || newOps >= conv.ops.size()) {
        for (Operation *o : llvm::reverse(counter.created))
          if (o->use_empty())
            o->erase();
        reject(!v ? "rebuild failed" : "not smaller");
        continue;
      }
      op->getResult(0).replaceAllUsesWith(v);
      ++st.simplified;
      if (st.examples.size() < st.maxExamples) {
        std::string at;
        llvm::raw_string_ostream os(at);
        op->getLoc().print(os);
        st.examples.push_back(at + ": " + e.str() + " -> " + r.expr.str());
      }
    }
    if (stats) {
      std::lock_guard<std::mutex> g(statsMutex());
      stats->candidates += st.candidates;
      stats->simplified += st.simplified;
      stats->rejected += st.rejected;
      for (std::string &x : st.examples)
        if (stats->examples.size() < stats->maxExamples)
          stats->examples.push_back(std::move(x));
    }
  }

  static std::mutex &statsMutex() {
    static std::mutex m;
    return m;
  }

  SimplifyOptions opts;
  SimplifyStats *stats = nullptr;
};

/// Tests decideLinearEquivalence: for each function returning two integers
/// of one type, a remark "linear: equal", "linear: different" or "linear:
/// undecided" on its return.
struct TestLinearMBAPass
    : PassWrapper<TestLinearMBAPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestLinearMBAPass)
  StringRef getArgument() const override { return "test-linear-mba"; }
  StringRef getDescription() const override {
    return "Decide whether a function's two results are equal linear MBAs";
  }
  void runOnOperation() override {
    getOperation().walk([](func::ReturnOp ret) {
      if (ret.getNumOperands() != 2 ||
          ret.getOperand(0).getType() != ret.getOperand(1).getType())
        return;
      auto t = dyn_cast<IntegerType>(ret.getOperand(0).getType());
      if (!t)
        return;
      Converter conv(t.getWidth(), 1000);
      simba::Expr a = conv.convert(ret.getOperand(0));
      simba::Expr b = conv.convert(ret.getOperand(1));
      auto v = simba::decideLinearEquivalence(a, b);
      ret.emitRemark() << "linear: "
                       << (!v ? "undecided" : *v ? "equal" : "different");
    });
  }
};

} // namespace

std::unique_ptr<Pass>
kraftwerk::mba::createSimplifyMBAPass(const SimplifyOptions &options,
                                  SimplifyStats *stats) {
  return std::make_unique<SimplifyMBAPass>(options, stats);
}

void kraftwerk::mba::registerMBAPasses() {
  PassRegistration<SimplifyMBAPass>();
  PassRegistration<TestLinearMBAPass>();
}
