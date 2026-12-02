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

/// The value of the i1 `cond` on a path where every fact (an i1 value and
/// the value it has there: the conditions of the branches the path took)
/// holds, proven by Z3. Infeasible: the facts contradict each other.
enum class PathValue { Unknown, False, True, Infeasible };
PathValue proveConditionUnder(
    mlir::Value cond, llvm::ArrayRef<std::pair<mlir::Value, bool>> facts);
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
