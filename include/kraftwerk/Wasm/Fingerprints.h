//===- Fingerprints.h - WebAssembly runtime & crypto recognition -*- C++ -*-===//

#ifndef KRAFTWERK_WASM_FINGERPRINTS_H
#define KRAFTWERK_WASM_FINGERPRINTS_H

#include "kraftwerk/Wasm/Module.h"

#include <string>
#include <vector>

namespace kraftwerk::wasm {

struct FingerprintMatch {
  std::string kind;   // "runtime", "toolchain", "crypto"
  std::string name;
  std::string detail;
};

/// Identifies Wasm toolchains/runtimes (Emscripten, WASI, Rust/wasm-bindgen,
/// Go/TinyGo, AssemblyScript) and cryptographic/hash constants (SHA-256, MD5,
/// AES S-box, CRC32, FNV-1a, ChaCha20, Base64).
std::vector<FingerprintMatch> identifyWasmLibraries(const Module &mod);

} // namespace kraftwerk::wasm

#endif
