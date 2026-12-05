//===- WAT.h - WebAssembly Text (WAT) printer --------------------*- C++ -*-===//
//
// Canonical WAT disassembly with per-line byte offsets for Studio sync.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_WASM_WAT_H
#define KRAFTWERK_WASM_WAT_H

#include "kraftwerk/Wasm/Module.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kraftwerk::wasm {

struct WATPrintOptions {
  bool showOffsets = false;
  const std::map<uint32_t, std::string> *funcNames = nullptr;
  const std::map<uint32_t, std::string> *globalNames = nullptr;
  const std::map<uint32_t, std::string> *comments = nullptr; // keyed by byte offset
};

struct WATOutput {
  std::string text;
  std::vector<uint32_t> lineOffsets; // per line: byte offset in .wasm (0: none)
};

/// Canonical WAT mnemonic for a decoded opcode (core, 0xFC, or 0xFD SIMD).
llvm::StringRef opcodeName(uint16_t opcode);

/// Prints one defined function as formatted WAT, tracking byte offsets per line.
WATOutput printFunctionWAT(const Module &mod, uint32_t funcIdx,
                           const WATPrintOptions &opts = {});

/// Prints the full module as WAT (types, imports, tables, memories, globals,
/// exports, start, elements, functions, data).
std::string printModuleWAT(const Module &mod, const WATPrintOptions &opts = {});

/// Prints a compact summary of sections, imports, exports, and custom sections.
std::string printSectionsSummary(const Module &mod);

} // namespace kraftwerk::wasm

#endif
