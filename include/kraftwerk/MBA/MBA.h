//===- MBA.h - Mixed boolean-arithmetic simplification ---------*- C++ -*-===//
//
// Expression slices of arith ops are simplified with SiMBA (SiMBACore); see
// lib/MBA/SimplifyMBA.cpp. Only built with -DKRAFTWERK_SIMBA_DIR.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_MBA_MBA_H
#define KRAFTWERK_MBA_MBA_H

#include "mlir/Pass/Pass.h"
#include <functional>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk::mba {

struct SimplifyOptions {
  /// Accept only exact results: by construction (linear MBA) or proven by
  /// Z3. With false, results that agree on random inputs are taken too.
  bool requireProof = true;
  /// Smallest expression (nodes) worth simplifying.
  unsigned minNodes = 5;
  /// Largest expression handed to SiMBA.
  unsigned maxNodes = 400;
};

struct SimplifyStats {
  unsigned candidates = 0, simplified = 0, rejected = 0;
  /// The first simplifications as "location: before -> after".
  std::vector<std::string> examples;
  unsigned maxExamples = 0;
};

std::unique_ptr<mlir::Pass>
createSimplifyMBAPass(const SimplifyOptions &options = {},
                      SimplifyStats *stats = nullptr);

void registerMBAPasses();

/// Whether `v` equals entry sp + c for every sp = 16 * s + spBias and all
/// values of its other leaves (leafKind: 0 any value, 1 sp + off, 2 give
/// up): evaluated on samples, then proven by Z3. Returns c.
std::optional<int64_t>
proveStackOffset(mlir::Value v,
                 const std::function<int(mlir::Value, int64_t &)> &leafKind,
                 int64_t spBias);

/// Whether the i1 value `cond`, computed by arith ops (expand mach ops
/// first), is the same for all inputs: evaluated on samples, then proven
/// by Z3. Returns that value, or nullopt if not proven.
std::optional<bool> proveConstantCondition(mlir::Value cond);

/// Whether the integer value `val` (or its low `lowBits` bits when
/// `lowBits > 0`), computed by arith ops (expand mach ops first), equals
/// the same constant for all inputs: evaluated on samples, then proven by
/// Z3. Returns that constant (zero-extended), or nullopt if not proven.
std::optional<uint64_t> proveConstantValue(mlir::Value val,
                                           unsigned lowBits = 0);

/// The value of the i1 `cond` on a path where every fact (an i1 value and
/// the value it has there: the conditions of the branches the path took)
/// holds, proven by Z3. Infeasible: the facts contradict each other.
enum class PathValue { Unknown, False, True, Infeasible };
PathValue proveConditionUnder(
    mlir::Value cond, llvm::ArrayRef<std::pair<mlir::Value, bool>> facts);
/// A predicate on the low `width` bits of an input x: x OP bound
/// (signed or unsigned comparisons, equality).
struct InputPredicate {
  enum Kind { UGT, UGE, ULT, ULE, SGT, SGE, SLT, SLE, EQ, NE } kind = EQ;
  unsigned width = 64;
  llvm::APInt bound;
};

/// The value of the i1 `cond` (arith ops) for every value of the one input
/// x (`xWidth` bits) that satisfies `pred`: True if every such x makes cond
/// true, False if every such x makes it false, Unknown if it depends (or
/// the cone reads anything else), Infeasible if no x satisfies pred.
/// `lowBitsOfX(leaf)` says which cone leaves are x: the number of low bits
/// of x the leaf is (its width), 0 if it is not x. Proven by Z3.
PathValue conditionUnderInputPredicate(
    mlir::Value cond, unsigned xWidth,
    const std::function<unsigned(mlir::Value)> &lowBitsOfX,
    const InputPredicate &pred);

/// A guard's operands as inputs: each input is a variable of `varWidth`
/// bits whose low `cWidth` bits are the C value, extended to the
/// comparison's width by its signedness.
struct GuardInput {
  unsigned varWidth = 64, cWidth = 64;
  bool isSigned = false;
};
/// One side of a guard: constant + sum of coeff * input, computed at the
/// side's C type (`width`, `isSigned`: the sum wraps there, as in C), then
/// converted to the comparison's width.
struct GuardTerm {
  int input = -1;
  int64_t coeff = 1;
};
struct GuardSide {
  std::vector<GuardTerm> terms;
  int64_t constant = 0;
  unsigned width = 32;
  bool isSigned = true;
};
/// lhs OP rhs at `width` bits.
struct GuardRelation {
  InputPredicate::Kind kind = InputPredicate::EQ;
  unsigned width = 64;
  GuardSide lhs, rhs;
};

/// Part of a cone leaf that is (low bits of) an input: leaf bits
/// [leafBit, leafBit + bits) are input bits [0, bits). A leaf can be made of
/// several parts (one wide load of two adjacent fields); bits no part
/// covers are unconstrained.
struct LeafPart {
  int input = -1;
  unsigned leafBit = 0, bits = 0;
};

/// The value of the i1 `cond` for all input values satisfying `rel`: as
/// conditionUnderInputPredicate, with several inputs. `classify(leaf)`
/// gives the parts of a cone leaf that are inputs (empty: not an input ->
/// Unknown).
PathValue conditionUnderRelation(
    mlir::Value cond, llvm::ArrayRef<GuardInput> inputs,
    const std::function<std::vector<LeafPart>(mlir::Value)> &classify,
    const GuardRelation &rel);

/// proveConditionUnder as ResolveOptions::proveConditionUnder wants it.
inline int proveConditionUnderCode(
    mlir::Value cond, llvm::ArrayRef<std::pair<mlir::Value, bool>> facts) {
  switch (proveConditionUnder(cond, facts)) {
  case PathValue::False: return 0;
  case PathValue::True: return 1;
  case PathValue::Infeasible: return 2;
  case PathValue::Unknown: break;
  }
  return -1;
}

} // namespace kraftwerk::mba

#endif
