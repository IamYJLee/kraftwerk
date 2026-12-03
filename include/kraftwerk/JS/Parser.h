//===- Parser.h - JavaScript parser ------------------------------*- C++ -*-===//
//
// A recursive-descent parser for ECMAScript 2024 scripts and modules into
// the ESTree-shaped tree of AST.h. It reads hostile input: nesting depth,
// input size and every scan are bounded, and errors are reported, never
// asserted. TypeScript, JSX, decorators and HTML-like comments are not
// supported. Tests compare its trees with Babel's (utils/js-oracle.mjs).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_PARSER_H
#define KRAFTWERK_JS_PARSER_H

#include "kraftwerk/JS/AST.h"

#include "llvm/Support/Error.h"

#include <memory>

namespace kraftwerk::js {

struct ParseOptions {
  /// Parse as an ES module (import/export, strict mode, top-level await).
  bool module = false;
  /// Nesting limit (expressions, statements, functions): deeper input is an
  /// error rather than a stack overflow.
  unsigned maxDepth = 1500;
  /// Depth limit of the finished tree. Chains the parser builds in a loop
  /// (a + b + c ..., a.b.c ...) are deep without deep parsing; consumers
  /// recurse over the tree, so they run with a large stack
  /// (`runWithLargeStack`) and this bounds what they need.
  unsigned maxTreeDepth = 20000;
};

/// Runs `fn` on a thread with a stack big enough for trees of
/// ParseOptions::maxTreeDepth (recursive printers and analyses).
void runWithLargeStack(llvm::function_ref<void()> fn);

/// Parses `source` (UTF-8). The error says line:column and what was
/// expected.
llvm::Expected<std::unique_ptr<AST>> parse(llvm::StringRef source, const ParseOptions &opts = {});

/// A module when the source has top-level import/export statements (a
/// quick scan; the parse decides).
bool looksLikeModule(llvm::StringRef source);

/// Extracts inline JavaScript `<script>` blocks from an HTML document
/// (skipping external `src=` tags and non-JavaScript `type=` attributes).
std::string extractHTMLScripts(llvm::StringRef html);

} // namespace kraftwerk::js

#endif
