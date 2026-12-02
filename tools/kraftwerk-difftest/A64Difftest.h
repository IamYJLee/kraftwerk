//===- A64Difftest.h - AArch64 differential tests --------------*- C++ -*-===//

#ifndef KRAFTWERK_TOOLS_A64DIFFTEST_H
#define KRAFTWERK_TOOLS_A64DIFFTEST_H

#include "kraftwerk/Support/BinaryImage.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/ArrayRef.h"

#include <string>

namespace kraftwerk {

struct A64Options {
  unsigned trials = 100;
  unsigned seed = 1;
  unsigned variants = 3;
  unsigned samples = 4'000'000; // random words decoded for --forms
  std::string filter;           // opcode-name regex for --forms
  std::string abi, promoteStack;
  bool noVectorize = false;
  bool verbose = false;
  bool resolve = false; // lift with control-flow resolution
  bool mba = false;     // with resolution: MBA/opaque-predicate provers
};

/// --func=... on an AArch64 binary; returns the process exit code.
int runA64Functions(mlir::MLIRContext &ctx, const BinaryImage &image,
                    llvm::ArrayRef<std::string> funcs, const A64Options &o);
/// ARMv7 forms: random A32 and/or T32 encodings, one instruction each.
int runArmForms(mlir::MLIRContext &ctx, const A64Options &o, bool thumbOnly,
                bool armOnly);
/// --forms --arch=aarch64.
int runA64Forms(mlir::MLIRContext &ctx, const A64Options &o);
/// ARMv7 functions (ArmDifftest.cpp; with an LLVM that has the ARM target).
int runArmFunctions(mlir::MLIRContext &ctx, const BinaryImage &image,
                    llvm::ArrayRef<std::string> funcs, const A64Options &o);
/// ARMv7 forms: random A32 and/or T32 encodings, one instruction each.
int runArmForms(mlir::MLIRContext &ctx, const A64Options &o, bool thumbOnly,
                bool armOnly);

} // namespace kraftwerk

#endif
