//===- Bundles.h - JavaScript bundle & library fingerprinting ----*- C++ -*-===//
//
// Identifies bundler wrappers (webpack, browserify, UMD, Parcel), compiler
// helpers (Babel/TypeScript/regenerator), cryptographic/hash primitives
// (SHA-256, SHA-1, MD5, AES, CRC32, FNV-1a, ChaCha20, RC4, Base64), and
// well-known libraries in a parsed (or deobfuscated) JavaScript AST (J4 of
// docs/js-design.md).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_BUNDLES_H
#define KRAFTWERK_JS_BUNDLES_H

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Scope.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kraftwerk::js {

struct LibraryMatch {
  std::string kind;    // "bundle", "helper", "crypto", "library", "wasm"
  std::string name;    // e.g. "webpack", "SHA-256", "FNV-1a", "Babel _classCallCheck"
  uint32_t offset = 0; // byte offset in ast.source
  std::string detail;  // extra context (module count, matched signature)
};

struct EmbeddedWasm {
  std::string encoding; // "base64", "hex", "bytes"
  uint32_t offset = 0;  // byte offset in ast.source
  std::vector<uint8_t> bytes;
};

std::vector<LibraryMatch> identifyLibraries(const AST &ast, const ScopeInfo &scopes);
std::vector<EmbeddedWasm> extractEmbeddedWasm(const AST &ast);

} // namespace kraftwerk::js

#endif
