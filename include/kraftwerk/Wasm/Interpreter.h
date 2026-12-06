//===- Interpreter.h - Sandboxed WebAssembly interpreter ---------*- C++ -*-===//
//
// Deterministic, bounded C++ interpreter over `wasm::Module` with sparse
// 64 KiB paged linear memory. Never executes host code; refuses unmodelled
// imports cleanly. Used for init/`start` decryption, constant-argument helper
// evaluation, Studio's `emulate` tool, and W5 VM devirtualization.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_WASM_INTERPRETER_H
#define KRAFTWERK_WASM_INTERPRETER_H

#include "kraftwerk/Wasm/Module.h"

#include "llvm/ADT/ArrayRef.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk::wasm {

struct WasmVal {
  ValType type = ValType::I32;
  uint64_t raw = 0; // bit pattern for i32/i64/f32/f64/ref

  static WasmVal i32(int32_t v) { return {ValType::I32, static_cast<uint32_t>(v)}; }
  static WasmVal i64(int64_t v) { return {ValType::I64, static_cast<uint64_t>(v)}; }
  static WasmVal f32(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return {ValType::F32, b};
  }
  static WasmVal f64(double v) {
    uint64_t b = 0;
    std::memcpy(&b, &v, 8);
    return {ValType::F64, b};
  }
  static WasmVal zero(ValType t) { return {t, 0}; }

  int32_t asI32() const { return static_cast<int32_t>(raw); }
  uint32_t asU32() const { return static_cast<uint32_t>(raw); }
  int64_t asI64() const { return static_cast<int64_t>(raw); }
  uint64_t asU64() const { return raw; }
  float asF32() const {
    uint32_t b = static_cast<uint32_t>(raw);
    float f = 0;
    std::memcpy(&f, &b, 4);
    return f;
  }
  double asF64() const {
    double d = 0;
    std::memcpy(&d, &raw, 8);
    return d;
  }
  std::string format() const;
};

struct InterpLimits {
  uint64_t maxSteps = 5000000;
  uint32_t maxCallDepth = 256;
  uint32_t maxPages = 1024; // 64 MiB cap
};

struct ExecResult {
  bool ok = false;
  std::vector<WasmVal> results;
  std::string error;
  uint64_t steps = 0;
};

class Interpreter {
public:
  explicit Interpreter(const Module &mod, InterpLimits lim = {});

  /// Resets linear memory, globals, and tables to the module's initial state.
  void reset();

  /// Executes `funcIdx` with `args`.
  ExecResult call(uint32_t funcIdx, llvm::ArrayRef<WasmVal> args = {});

  /// Runs the module's `start` function (or `__wasm_call_ctors` if present and
  /// `tryCtors` is true).
  ExecResult runInit(bool tryCtors = true);

  /// Linear memory accessors on memory 0 (sparse 64 KiB pages).
  bool readBytes(uint64_t addr, uint8_t *dst, size_t len) const;
  std::optional<std::vector<uint8_t>> readSlice(uint64_t addr, size_t len) const;
  bool writeBytes(uint64_t addr, llvm::ArrayRef<uint8_t> src);
  uint32_t memoryPages() const { return memPages; }

  /// Extracts printable ASCII strings from current linear memory (including
  /// strings decrypted by `runInit` or `call`).
  std::vector<DataString> extractMemoryStrings(unsigned minLen = 4) const;

  const std::vector<WasmVal> &globals() const { return globalVals; }

private:
  const Module &mod;
  InterpLimits limits;
  uint32_t memPages = 1;
  uint32_t memMaxPages = 1024;
  std::map<uint32_t, std::array<uint8_t, 65536>> pages;
  std::vector<WasmVal> globalVals;
  std::vector<std::vector<std::optional<uint32_t>>> tables;
  uint64_t steps = 0;
  uint32_t depth = 0;

  /// Precomputed structured branch targets per function body (`block`/`loop`/`if`/`else`/`end`).
  struct JumpMap {
    std::vector<uint32_t> matchEnd;  // index of matching `end` for block/loop/if/else
    std::vector<uint32_t> matchElse; // index of matching `else` for if (UINT32_MAX if none)
  };
  mutable std::map<uint32_t, JumpMap> jumpMaps;
  const JumpMap &getJumpMap(const FuncBody &fn) const;

  ExecResult execFunc(uint32_t funcIdx, llvm::ArrayRef<WasmVal> args);
};

} // namespace kraftwerk::wasm

#endif
