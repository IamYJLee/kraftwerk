//===- Deobfuscate.h - WebAssembly MLIR deobfuscation passes -----*- C++ -*-===//
//
// Sound MLIR passes over lifted Wasm IR:
//   - Store-to-load forwarding on !wasm.mem & shadow-stack promotion
//   - Constant data-segment folding (and optional post-init memory snapshots)
//   - Immutable-table call_indirect resolution
//   - State-machine jump threading (br_table / br_if control-flow unflattening)
//   - SiMBA++ MBA simplification & Z3 opaque-predicate elimination
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_WASM_DEOBFUSCATE_H
#define KRAFTWERK_TARGET_WASM_DEOBFUSCATE_H

#include "kraftwerk/Wasm/Module.h"

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace kraftwerk::wasm {

struct DeobfuscateOptions {
  bool promoteStack = true;
  bool foldData = true;
  bool snapshot = false;         // treat linear memory as read-only when no store precedes
  bool resolveIndirect = true;
  bool unflatten = true;
  bool mba = true;
  bool opaquePredicates = true;
  unsigned maxRounds = 12;

  /// Optional custom memory reader (e.g. post-start snapshot from the sandboxed
  /// interpreter in W4) overriding `Module::readDataBytes`.
  std::function<std::optional<std::vector<uint8_t>>(uint64_t addr, size_t len)>
      readSnapshotBytes;
};

struct DeobfuscateStats {
  unsigned loadsForwarded = 0;
  unsigned deadStackStores = 0;
  unsigned dataLoadsFolded = 0;
  unsigned indirectResolved = 0;
  unsigned jumpsThreaded = 0;
  unsigned opaqueProved = 0;
  unsigned mbaSimplified = 0;
  unsigned rounds = 0;

  std::string format() const;
};

/// Runs the Wasm deobfuscation pipeline to a fixpoint on `mlirMod`.
DeobfuscateStats deobfuscateWasmIR(mlir::ModuleOp mlirMod,
                                   const Module &wasmMod,
                                   const DeobfuscateOptions &opts = {});

} // namespace kraftwerk::wasm

#endif
