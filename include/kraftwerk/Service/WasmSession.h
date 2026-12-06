//===- WasmSession.h - An open WebAssembly module in Studio ------*- C++ -*-===//
//
// Studio session for .wasm modules: decoded Module, WAT view, MLIR/LLVM/Pseudo C
// lifting & deobfuscation, sandboxed interpreter emulation, fingerprinting,
// cross-references, and SQLite project database (PATH.kraftwerk.db).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_WASMSESSION_H
#define KRAFTWERK_SERVICE_WASMSESSION_H

#include "kraftwerk/Wasm/Fingerprints.h"
#include "kraftwerk/Wasm/Interpreter.h"
#include "kraftwerk/Wasm/Module.h"
#include "kraftwerk/Wasm/WAT.h"

#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct sqlite3;

namespace kraftwerk::service {

struct WasmLiftOutput {
  bool ok = false;
  std::string pseudoC;
  std::string ir;
  std::string llvm;
  std::string llvmOpt;
  std::string stats;
  std::string error;
};

struct WasmXref {
  uint32_t funcIdx = 0;
  std::string funcName;
  uint32_t offset = 0;
  std::string kind; // "call", "ref"
};

class WasmSession {
public:
  static bool looksLikeWasm(llvm::StringRef path);
  static llvm::Expected<std::unique_ptr<WasmSession>> open(const std::string &path);
  ~WasmSession();

  const std::string &path() const { return filePath; }
  std::string name() const;
  const wasm::Module &module() const { return *mod; }

  struct FunctionRow {
    uint32_t index = 0;
    std::string name;
    std::string signature;
    bool imported = false;
    bool exported = false;
    uint32_t byteSize = 0;
    uint32_t insns = 0;
  };
  std::vector<FunctionRow> functions() const;

  wasm::WATOutput wat(uint32_t funcIdx, bool showOffsets = true) const;
  WasmLiftOutput lift(uint32_t funcIdx, bool deobfuscate = true,
                      bool mba = true, bool runStart = false,
                      bool devirtualize = false) const;
  std::vector<wasm::DataString> strings(bool runStart = false) const;
  std::vector<WasmXref> xrefsTo(uint32_t funcIdx) const;
  std::vector<wasm::FingerprintMatch> libraries() const;
  wasm::ExecResult emulate(uint32_t funcIdx, llvm::ArrayRef<wasm::WasmVal> args,
                           bool runStart = false) const;
  std::optional<std::vector<uint8_t>> readMemory(uint64_t addr, size_t len,
                                                 bool runStart = false) const;

  std::string displayName(uint32_t funcIdx) const;
  void renameFunc(uint32_t funcIdx, const std::string &newName);
  void setComment(uint32_t offset, const std::string &comment);
  std::map<uint32_t, std::string> funcNames() const;
  std::map<uint32_t, std::string> comments() const;

  std::string extra(const std::string &key) const;
  void setExtra(const std::string &key, const std::string &json);

private:
  std::string filePath;
  std::unique_ptr<wasm::Module> mod;
  mutable std::mutex mu;
  sqlite3 *db = nullptr;
  std::map<uint32_t, std::string> userFuncNames;
  std::map<uint32_t, std::string> userComments;

  void openDatabase();
};

} // namespace kraftwerk::service

#endif
