//===- Decoder.h - Hardened WebAssembly binary decoder -----------*- C++ -*-===//
//
// Bounds-checked C++ decoder for WebAssembly binary modules. See
// docs/wasm-design.md.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_WASM_DECODER_H
#define KRAFTWERK_WASM_DECODER_H

#include "kraftwerk/Wasm/Module.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <memory>

namespace kraftwerk::wasm {

struct DecodeOptions {
  uint32_t maxTypes = 200000;
  uint32_t maxFunctions = 200000;
  uint32_t maxLocalsPerFunc = 50000;
  uint32_t maxInsnsPerFunc = 2000000;
  uint32_t maxTotalInsns = 20000000;
  uint32_t maxNesting = 1024;
  uint32_t maxVectorLen = 1000000;
  uint32_t maxDataBytes = 256u * 1024u * 1024u;
};

/// Decodes a WebAssembly binary buffer into a `Module`.
llvm::Expected<std::unique_ptr<Module>>
decodeModule(llvm::ArrayRef<uint8_t> bytes, const DecodeOptions &opts = {});

/// Returns true if `bytes` starts with the WebAssembly binary magic header
/// (`\0asm\x01\x00\x00\x00`).
inline bool isWasmBinary(llvm::ArrayRef<uint8_t> bytes) {
  return bytes.size() >= 8 && bytes[0] == 0x00 && bytes[1] == 0x61 &&
         bytes[2] == 0x73 && bytes[3] == 0x6D && bytes[4] == 0x01 &&
         bytes[5] == 0x00 && bytes[6] == 0x00 && bytes[7] == 0x00;
}

} // namespace kraftwerk::wasm

#endif
