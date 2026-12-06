//===- Fingerprints.cpp - WebAssembly runtime & crypto recognition --------===//

#include "kraftwerk/Wasm/Fingerprints.h"

#include <cstring>
#include <set>

using namespace kraftwerk::wasm;

namespace {

bool containsBytes(llvm::ArrayRef<uint8_t> hay, llvm::ArrayRef<uint8_t> needle) {
  if (needle.empty() || hay.size() < needle.size())
    return false;
  for (size_t i = 0; i + needle.size() <= hay.size(); ++i)
    if (std::memcmp(hay.data() + i, needle.data(), needle.size()) == 0)
      return true;
  return false;
}

bool containsStr(llvm::ArrayRef<uint8_t> hay, llvm::StringRef s) {
  return containsBytes(hay, llvm::ArrayRef<uint8_t>(
                                reinterpret_cast<const uint8_t *>(s.data()), s.size()));
}

} // namespace

std::vector<FingerprintMatch>
kraftwerk::wasm::identifyWasmLibraries(const Module &mod) {
  std::vector<FingerprintMatch> out;
  std::set<std::string> seen;
  auto add = [&](std::string kind, std::string name, std::string detail) {
    if (seen.insert(kind + ":" + name).second)
      out.push_back({std::move(kind), std::move(name), std::move(detail)});
  };

  // 1. Imports: WASI / Emscripten / wasm-bindgen / Go
  for (const Import &imp : mod.imports) {
    if (imp.module == "wasi_snapshot_preview1" || imp.module == "wasi_unstable")
      add("runtime", "WASI", "imports from " + imp.module);
    if (imp.module == "wbg" || imp.name.find("__wbindgen") != std::string::npos)
      add("runtime", "wasm-bindgen (Rust)", "import " + imp.module + "." + imp.name);
    if (imp.module == "go" || imp.module == "gojs")
      add("runtime", "Go / TinyGo", "imports from " + imp.module);
    if (imp.name.find("emscripten_") != std::string::npos ||
        imp.name == "_emscripten_memcpy_big")
      add("runtime", "Emscripten", "import " + imp.module + "." + imp.name);
  }

  // 2. Exports & Custom sections
  for (const Export &ex : mod.exports) {
    if (ex.name == "_start" && seen.count("runtime:WASI"))
      add("toolchain", "WASI command", "exports _start");
    if (ex.name == "__wasm_call_ctors")
      add("toolchain", "Clang / LLD (wasm32)", "exports __wasm_call_ctors");
    if (ex.name.find("__wbindgen") != std::string::npos)
      add("runtime", "wasm-bindgen (Rust)", "export " + ex.name);
  }
  for (const CustomSection &cs : mod.customSections) {
    if (cs.name == "producers") {
      std::string txt(reinterpret_cast<const char *>(cs.bytes.data()), cs.bytes.size());
      if (txt.find("clang") != std::string::npos)
        add("toolchain", "Clang / LLVM", "producers custom section");
      if (txt.find("rustc") != std::string::npos)
        add("toolchain", "Rust (rustc)", "producers custom section");
      if (txt.find("Emscripten") != std::string::npos)
        add("toolchain", "Emscripten", "producers custom section");
      if (txt.find("AssemblyScript") != std::string::npos)
        add("toolchain", "AssemblyScript", "producers custom section");
    }
    if (cs.name.rfind(".debug_", 0) == 0)
      add("toolchain", "DWARF debug info", cs.name);
  }

  // 3. Crypto & hash constants in data segments
  static const uint8_t kAesSbox[] = {0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5};
  static const uint8_t kSha256K0[] = {0x98, 0x2f, 0x8a, 0x42, 0x91, 0x44, 0x37, 0x71}; // LE 0x428a2f98, 0x71374491
  for (const DataSegment &ds : mod.dataSegments) {
    if (containsBytes(ds.bytes, kAesSbox))
      add("crypto", "AES", "AES S-box found in data segment");
    if (containsBytes(ds.bytes, kSha256K0))
      add("crypto", "SHA-256", "SHA-256 round constants in data segment");
    if (containsStr(ds.bytes, "expand 32-byte k"))
      add("crypto", "ChaCha20 / Salsa20", "sigma constant in data segment");
    if (containsStr(ds.bytes, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"))
      add("crypto", "Base64", "Base64 alphabet in data segment");
  }

  // 4. Crypto & hash immediates in instructions
  bool hasFnvBasis = false, hasFnvPrime = false, hasCrc32Poly = false,
       hasSha256Iv = false, hasMd5Iv = false;
  for (const FuncBody &fn : mod.functions) {
    for (const Insn &ins : fn.insns) {
      if (ins.opcode != op::I32Const)
        continue;
      uint32_t u = static_cast<uint32_t>(ins.imm);
      if (u == 0x811c9dc5u) hasFnvBasis = true;
      if (u == 0x01000193u) hasFnvPrime = true;
      if (u == 0xedb88320u) hasCrc32Poly = true;
      if (u == 0x6a09e667u || u == 0x428a2f98u) hasSha256Iv = true;
      if (u == 0x67452301u || u == 0xd76aa478u) hasMd5Iv = true;
    }
  }
  if (hasFnvBasis && hasFnvPrime)
    add("crypto", "FNV-1a (32-bit)", "offset basis 0x811c9dc5 and prime 0x01000193");
  if (hasCrc32Poly)
    add("crypto", "CRC32", "reversed polynomial 0xedb88320");
  if (hasSha256Iv)
    add("crypto", "SHA-256", "SHA-256 initial/round constant in code");
  if (hasMd5Iv)
    add("crypto", "MD5 / SHA-1", "initial hash constant in code");

  return out;
}
