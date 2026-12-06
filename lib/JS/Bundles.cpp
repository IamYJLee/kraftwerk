//===- Bundles.cpp - JavaScript bundle & library fingerprinting -----------===//

#include "kraftwerk/JS/Bundles.h"
#include "kraftwerk/JS/Parser.h"
#include "kraftwerk/JS/Semantics.h"

#include <cmath>
#include <functional>
#include <map>
#include <set>

using namespace kraftwerk::js;
using namespace llvm;

std::vector<LibraryMatch> kraftwerk::js::identifyLibraries(const AST &ast, const ScopeInfo &scopes) {
  std::vector<LibraryMatch> out;
  std::set<std::pair<std::string, std::string>> seen;
  auto add = [&](const char *kind, std::string name, uint32_t off, std::string detail) {
    if (seen.insert({kind, name}).second)
      out.push_back({kind, std::move(name), off, std::move(detail)});
  };

  // Collect integer constants (normalized to uint32), strings, and identifiers
  std::map<uint32_t, uint32_t> u32First; // value -> first offset
  std::map<std::string, uint32_t> strFirst;
  std::map<std::string, uint32_t> idFirst;

  bool hasAmdCheck = false, hasExportsCheck = false, hasModuleCheck = false;
  uint32_t umdOff = 0;
  bool hasWebpack = false;
  uint32_t webpackOff = 0;
  size_t webpackModules = 0;
  bool hasBrowserify = false;
  uint32_t browserifyOff = 0;
  size_t browserifyModules = 0;

  std::function<void(const Node *)> walk = [&](const Node *n) {
    if (!n)
      return;
    if (n->is(NodeType::Literal)) {
      if (n->literalKind() == LiteralKind::Number && std::isfinite(n->num) && n->num == std::floor(n->num)) {
        if (n->num >= -2147483648.0 && n->num <= 4294967295.0) {
          uint32_t u = toUint32(n->num);
          u32First.emplace(u, n->start);
        }
      } else if (n->literalKind() == LiteralKind::String) {
        std::string s = toUTF8(n->ustr);
        if (s.size() <= 256)
          strFirst.emplace(s, n->start);
        if (s == "Cannot call a class as a function")
          add("helper", "Babel _classCallCheck", n->start, "class constructor guard");
        else if (s == "expand 32-byte k")
          add("crypto", "ChaCha20/Salsa20", n->start, "constant \"expand 32-byte k\"");
        else if (s.find("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") != std::string::npos)
          add("crypto", "Base64", n->start, "standard Base64 alphabet");
        else if (s.find("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/") != std::string::npos)
          add("crypto", "Base64 (swapped)", n->start, "obfuscator.io swapped Base64 alphabet");
        else if (s == "Super expression must either be null or a function")
          add("helper", "Babel _inherits", n->start, "class inheritance helper");
        else if (s == "Invalid attempt to destructure non-iterable instance")
          add("helper", "Babel _slicedToArray", n->start, "destructuring helper");
        else if (s == "generator is already executing.")
          add("helper", "TypeScript __generator", n->start, "async/generator state machine");
      }
    } else if (n->is(NodeType::Identifier)) {
      idFirst.emplace(n->str, n->start);
      if (n->str == "__webpack_require__" || n->str == "__webpack_modules__" ||
          StringRef(n->str).starts_with("webpackChunk") || StringRef(n->str).starts_with("webpackJsonp")) {
        if (!hasWebpack) {
          hasWebpack = true;
          webpackOff = n->start;
        }
      } else if (n->str == "parcelRequire") {
        add("bundle", "Parcel", n->start, "parcelRequire runtime");
      } else if (n->str == "regeneratorRuntime") {
        add("helper", "regeneratorRuntime", n->start, "Babel/regenerator async/generator runtime");
      } else if (n->str == "_interopRequireDefault" || n->str == "__importDefault") {
        add("helper", n->str, n->start, "ES module default interop helper");
      } else if (n->str == "__awaiter") {
        add("helper", "TypeScript __awaiter", n->start, "async/await helper");
      } else if (n->str == "__decorate") {
        add("helper", "TypeScript __decorate", n->start, "decorator helper");
      }
    } else if (n->is(NodeType::UnaryExpression) && n->str == "-" && n->a->is(NodeType::Literal) &&
               n->a->literalKind() == LiteralKind::Number && std::isfinite(n->a->num) &&
               n->a->num == std::floor(n->a->num)) {
      double v = -n->a->num;
      if (v >= -2147483648.0 && v <= 4294967295.0)
        u32First.emplace(toUint32(v), n->start);
    } else if (n->is(NodeType::MemberExpression) && !n->has(kComputed) && n->a->is(NodeType::Identifier) &&
               n->a->str == "define" && n->b->is(NodeType::Identifier) && n->b->str == "amd") {
      hasAmdCheck = true;
      if (!umdOff)
        umdOff = n->start;
    } else if (n->is(NodeType::UnaryExpression) && n->str == "typeof" && n->a->is(NodeType::Identifier)) {
      if (n->a->str == "exports") {
        hasExportsCheck = true;
        if (!umdOff)
          umdOff = n->start;
      } else if (n->a->str == "module") {
        hasModuleCheck = true;
      }
    } else if (n->is(NodeType::ArrayExpression) && n->list.size() >= 8) {
      // AES S-box check: first 8 bytes [0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5]
      static const double aesSbox[8] = {0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5};
      bool isAes = true;
      for (size_t i = 0; i < 8; ++i)
        if (!n->list[i] || !n->list[i]->is(NodeType::Literal) ||
            n->list[i]->literalKind() != LiteralKind::Number || n->list[i]->num != aesSbox[i])
          isAes = false;
      if (isAes)
        add("crypto", "AES S-box", n->start, "256-byte Rijndael S-box table");
    } else if (n->is(NodeType::CallExpression) && n->a->is(NodeType::FunctionExpression)) {
      // Webpack bootstrap IIFE: (function(modules) { ... })([fn0, fn1, ...]) or ({id: fn, ...})
      if (n->list.size() == 1 && (n->list[0]->is(NodeType::ArrayExpression) || n->list[0]->is(NodeType::ObjectExpression))) {
        size_t fnEntries = 0;
        if (n->list[0]->is(NodeType::ArrayExpression)) {
          for (const Node *e : n->list[0]->list)
            if (e && (e->is(NodeType::FunctionExpression) || e->is(NodeType::ArrowFunctionExpression)))
              ++fnEntries;
        } else {
          for (const Node *p : n->list[0]->list)
            if (p && p->is(NodeType::Property) && p->b &&
                (p->b->is(NodeType::FunctionExpression) || p->b->is(NodeType::ArrowFunctionExpression)))
              ++fnEntries;
        }
        if (fnEntries >= 2 && (hasWebpack || n->a->list.size() == 1)) {
          // Verify bootstrap body mentions `exports` (module loader)
          bool mentionsExports = false;
          std::function<void(const Node *)> findExp = [&](const Node *x) {
            if (mentionsExports || !x)
              return;
            if (x->is(NodeType::Identifier) && x->str == "exports")
              mentionsExports = true;
            forEachChild(x, [&](Node *c) { findExp(c); });
          };
          findExp(n->a->d);
          if (mentionsExports) {
            hasWebpack = true;
            if (!webpackOff)
              webpackOff = n->start;
            webpackModules = std::max(webpackModules, fnEntries);
          }
        }
      }
      // Browserify bootstrap IIFE: (function(){...})({1:[function(require,module,exports){...},{}]}, {}, [1])
      if (n->list.size() == 3 && n->list[0]->is(NodeType::ObjectExpression) &&
          n->list[1]->is(NodeType::ObjectExpression) && n->list[2]->is(NodeType::ArrayExpression)) {
        size_t mods = 0;
        for (const Node *p : n->list[0]->list)
          if (p && p->is(NodeType::Property) && p->b && p->b->is(NodeType::ArrayExpression) &&
              p->b->list.size() == 2 && p->b->list[0] &&
              (p->b->list[0]->is(NodeType::FunctionExpression) || p->b->list[0]->is(NodeType::ArrowFunctionExpression)) &&
              p->b->list[1] && p->b->list[1]->is(NodeType::ObjectExpression))
            ++mods;
        if (mods >= 1) {
          hasBrowserify = true;
          browserifyOff = n->start;
          browserifyModules = mods;
        }
      }
    }
    forEachChild(n, [&](Node *c) { walk(c); });
  };
  runWithLargeStack([&] { walk(ast.root); });

  if (hasWebpack)
    add("bundle", "webpack", webpackOff,
        webpackModules ? (std::to_string(webpackModules) + " bundled modules") : "webpack module runtime");
  if (hasBrowserify)
    add("bundle", "Browserify", browserifyOff, std::to_string(browserifyModules) + " bundled modules");
  if (hasAmdCheck && hasExportsCheck && hasModuleCheck)
    add("bundle", "UMD", umdOff, "Universal Module Definition wrapper (CommonJS + AMD)");

  // Cryptographic / hash constants
  auto hasU32 = [&](uint32_t v) { return u32First.count(v) > 0; };
  if ((hasU32(0x6a09e667u) && hasU32(0xbb67ae85u)) || (hasU32(0x428a2f98u) && hasU32(0x71374491u)))
    add("crypto", "SHA-256", hasU32(0x6a09e667u) ? u32First[0x6a09e667u] : u32First[0x428a2f98u],
        "SHA-256 IV / round constants");
  if (hasU32(0x67452301u) && hasU32(0xefcdab89u) && hasU32(0x98badcfeu) && hasU32(0x10325476u)) {
    if (hasU32(0xc3d2e1f0u))
      add("crypto", "SHA-1", u32First[0x67452301u], "SHA-1 IV constants (H0..H4)");
    else if (hasU32(0xd76aa478u))
      add("crypto", "MD5", u32First[0x67452301u], "MD5 IV & sine-table constants");
  }
  if (hasU32(0xedb88320u))
    add("crypto", "CRC32", u32First[0xedb88320u], "IEEE 802.3 polynomial 0xedb88320");
  if (hasU32(2166136261u) && hasU32(16777619u))
    add("crypto", "FNV-1a (32-bit)", u32First[2166136261u], "offset basis 2166136261, prime 16777619");

  // Well-known libraries by global/marker names
  if (idFirst.count("CryptoJS"))
    add("library", "CryptoJS", idFirst["CryptoJS"], "CryptoJS reference");
  if (strFirst.count("jQuery") || idFirst.count("jQuery"))
    add("library", "jQuery", idFirst.count("jQuery") ? idFirst["jQuery"] : strFirst["jQuery"], "jQuery");
  if (strFirst.count("__lodash_hash_undefined__") || strFirst.count("[object Lodash]"))
    add("library", "Lodash",
        strFirst.count("__lodash_hash_undefined__") ? strFirst["__lodash_hash_undefined__"] : strFirst["[object Lodash]"],
        "Lodash utility library");

  auto embedded = extractEmbeddedWasm(ast);
  for (size_t i = 0; i < embedded.size(); ++i) {
    add("wasm", "Embedded WebAssembly #" + std::to_string(i), embedded[i].offset,
        embedded[i].encoding + ", " + std::to_string(embedded[i].bytes.size()) + " bytes");
  }

  (void)scopes;
  return out;
}

namespace {

bool hasWasmHeader(const std::vector<uint8_t> &b) {
  return b.size() >= 8 && b[0] == 0x00 && b[1] == 0x61 && b[2] == 0x73 && b[3] == 0x6D &&
         b[4] == 0x01 && b[5] == 0x00 && b[6] == 0x00 && b[7] == 0x00;
}

std::optional<std::vector<uint8_t>> decodeBase64(llvm::StringRef s) {
  static const int8_t T[128] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
  };
  std::vector<uint8_t> out;
  out.reserve((s.size() * 3) / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : s) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t')
      continue;
    if (c >= 128)
      return std::nullopt;
    int8_t v = T[c];
    if (v == -2) break; // '=' padding
    if (v < 0) return std::nullopt;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
    }
  }
  return out;
}

std::optional<std::vector<uint8_t>> decodeHex(llvm::StringRef s) {
  if (s.size() < 16 || (s.size() % 2) != 0)
    return std::nullopt;
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  std::vector<uint8_t> out;
  out.reserve(s.size() / 2);
  for (size_t i = 0; i < s.size(); i += 2) {
    int hi = nib(s[i]), lo = nib(s[i + 1]);
    if (hi < 0 || lo < 0) return std::nullopt;
    out.push_back(static_cast<uint8_t>((hi << 4) | lo));
  }
  return out;
}

} // namespace

std::vector<EmbeddedWasm> kraftwerk::js::extractEmbeddedWasm(const AST &ast) {
  std::vector<EmbeddedWasm> out;
  std::function<void(const Node *)> walk = [&](const Node *n) {
    if (!n) return;
    if (n->is(NodeType::Literal) && n->literalKind() == LiteralKind::String) {
      std::string utf8 = toUTF8(n->ustr);
      if (utf8.size() >= 11) {
        llvm::StringRef s(utf8);
        // Strip optional data URI prefix (`data:application/wasm;base64,...`)
        size_t b64Pos = s.find("base64,");
        if (b64Pos != llvm::StringRef::npos)
          s = s.drop_front(b64Pos + 7);
        if (s.starts_with("AGFzbQE")) {
          if (auto dec = decodeBase64(s); dec && hasWasmHeader(*dec))
            out.push_back({"base64", n->start, std::move(*dec)});
        } else if (s.starts_with_insensitive("0061736d01000000")) {
          if (auto dec = decodeHex(s); dec && hasWasmHeader(*dec))
            out.push_back({"hex", n->start, std::move(*dec)});
        }
      }
    } else if (n->is(NodeType::ArrayExpression) && n->list.size() >= 8) {
      // Check for `[0, 97, 115, 109, 1, 0, 0, 0, ...]` byte arrays
      bool ok = true;
      std::vector<uint8_t> bytes;
      bytes.reserve(n->list.size());
      for (const Node *el : n->list) {
        if (!el || !el->is(NodeType::Literal) || el->literalKind() != LiteralKind::Number ||
            el->num < 0 || el->num > 255 ||
            el->num != static_cast<double>(static_cast<int>(el->num))) {
          ok = false;
          break;
        }
        bytes.push_back(static_cast<uint8_t>(static_cast<int>(el->num)));
        if (bytes.size() == 8 && !hasWasmHeader(bytes)) {
          ok = false;
          break;
        }
      }
      if (ok && hasWasmHeader(bytes))
        out.push_back({"bytes", n->start, std::move(bytes)});
    }
    for (const Node *c : {n->a, n->b, n->c, n->d})
      walk(c);
    for (const Node *c : n->list)
      walk(c);
    for (const Node *c : n->list2)
      walk(c);
  };
  runWithLargeStack([&] { walk(ast.root); });
  return out;
}
