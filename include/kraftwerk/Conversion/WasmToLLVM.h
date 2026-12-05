//===- WasmToLLVM.h - Lower lifted Wasm MLIR to LLVM IR ----------*- C++ -*-===//

#ifndef KRAFTWERK_CONVERSION_WASMTOLLVM_H
#define KRAFTWERK_CONVERSION_WASMTOLLVM_H

#include "kraftwerk/Wasm/Module.h"

#include "mlir/IR/BuiltinOps.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"

#include <memory>

namespace kraftwerk::wasm {

struct WasmToLLVMOptions {
  bool optimize = false;        // run LLVM -O2
  bool emitDataInit = false;    // emit helper @__wasm_init_memory(ptr) for difftests
};

/// Translates a lifted Wasm `mlir::ModuleOp` (clone-safe: clones internally so
/// caller's MLIR stays intact) into an `llvm::Module`.
llvm::Expected<std::unique_ptr<llvm::Module>>
translateWasmToLLVM(mlir::ModuleOp mlirMod, const Module &wasmMod,
                    llvm::LLVMContext &llvmCtx,
                    const WasmToLLVMOptions &opts = {});

/// Runs LLVM's standard -O2 pass pipeline on `m`.
void optimizeLLVMModule(llvm::Module &m);

} // namespace kraftwerk::wasm

#endif
