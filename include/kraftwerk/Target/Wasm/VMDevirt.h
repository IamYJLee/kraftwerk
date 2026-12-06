//===- VMDevirt.h - WebAssembly VM devirtualization -------------*- C++ -*-===//
//
// Symbolic partial evaluation of WebAssembly bytecode interpreters over
// constant data segments, recovering the virtualized program as `vm.enter` /
// `vm.insn` / `vm.exit` annotations alongside direct MLIR `arith`/`cf` ops.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_WASM_VMDEVIRT_H
#define KRAFTWERK_TARGET_WASM_VMDEVIRT_H

#include "kraftwerk/Wasm/Module.h"
#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kraftwerk::wasm {

struct VMDevirtOptions {
  uint64_t maxSteps = 200000;
  unsigned maxForks = 16;
  unsigned maxCallDepth = 32;
  unsigned minVmInsns = 2;
  /// Optional post-start memory snapshot (pageIndex -> 64 KiB page).
  const std::map<uint32_t, std::vector<uint8_t>> *memorySnapshot = nullptr;
};

struct VMDevirtResult {
  bool devirtualized = false;
  uint64_t vmInsns = 0;
  uint32_t interpreterFunc = 0;
  uint64_t bytecodeAddr = 0;
  unsigned branches = 0;
  std::string note;
};

/// Attempt to devirtualize `funcIdx` inside `mlirMod`. When successful (the
/// function runs a bytecode interpreter over constant data and all symbolic
/// paths terminate cleanly within budget), replaces the body of the lifted
/// `func.func` with the recovered `vm.enter` / `vm.insn` / `vm.exit` +
/// straight-line/branching MLIR operations.
VMDevirtResult devirtualizeWasmFunction(const Module &mod,
                                        uint32_t funcIdx,
                                        mlir::ModuleOp mlirMod,
                                        const VMDevirtOptions &opts = {});

} // namespace kraftwerk::wasm

#endif
