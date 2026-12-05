//===- LiftWasm.h - WebAssembly stack-to-SSA MLIR lifter ---------*- C++ -*-===//
//
// Lifts WebAssembly functions from a decoded `wasm::Module` into MLIR
// (`wasm` + `arith` + `math` + `vector` + `cf` + `func`) with explicit
// `!wasm.mem` token chains and exact trapping/float semantics.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_WASM_LIFTWASM_H
#define KRAFTWERK_TARGET_WASM_LIFTWASM_H

#include "kraftwerk/Wasm/Module.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <string>

namespace kraftwerk::wasm {

struct LiftOptions {
  bool cleanup = true;        // run canonicalize + CSE + dead block-arg cleanup
  bool wholeModule = false;   // lift all defined functions into one mlir::ModuleOp
};

/// Registers all MLIR dialects needed by Wasm lifting (`wasm`, `vm`, `func`,
/// `arith`, `math`, `vector`, `cf`, `llvm`).
void registerWasmDialects(mlir::MLIRContext &ctx);

/// Lifts a single defined function `funcIdx` into a new `mlir::ModuleOp`.
llvm::Expected<mlir::OwningOpRef<mlir::ModuleOp>>
liftFunction(mlir::MLIRContext &ctx, const Module &mod, uint32_t funcIdx,
             const LiftOptions &opts = {});

/// Lifts all defined functions in `mod` into one `mlir::ModuleOp` (useful for
/// whole-module LLVM compilation, difftests, and interprocedural passes).
llvm::Expected<mlir::OwningOpRef<mlir::ModuleOp>>
liftModule(mlir::MLIRContext &ctx, const Module &mod,
           const LiftOptions &opts = {});

/// Runs standard MLIR cleanup (canonicalize, CSE, unused block-arg pruning)
/// on a lifted Wasm MLIR module.
void simplifyWasmIR(mlir::ModuleOp mlirMod);

/// Sanitizes a Wasm symbol name into a valid C/MLIR identifier.
std::string sanitizeWasmSymbol(llvm::StringRef name, uint32_t funcIdx);

} // namespace kraftwerk::wasm

#endif
