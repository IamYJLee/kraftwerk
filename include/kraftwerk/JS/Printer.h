//===- Printer.h - JavaScript from the syntax tree ---------------*- C++ -*-===//
//
// Prints a tree as formatted JavaScript: one statement per line, indented
// blocks, parentheses exactly where precedence and JavaScript's statement
// rules need them, literals as written (their raw text), and the names of a
// ScopeInfo (renamed bindings; shorthand properties, imports and exports are
// expanded where a rename separates the property name from the variable).
// Parsing the output gives the same tree (tests: test/JS, the corpus check
// in utils/js-oracle-corpus.mjs), except where a block is added to keep a
// dangling `else` with its `if`.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_PRINTER_H
#define KRAFTWERK_JS_PRINTER_H

#include "kraftwerk/JS/AST.h"

#include <map>
#include <string>
#include <vector>

namespace kraftwerk::js {

class ScopeInfo;

struct PrintOptions {
  unsigned indent = 2;
  const ScopeInfo *names = nullptr; // renamed bindings
  /// Comments for functions (the function node): printed as // lines
  /// above the statement or class member the function is in.
  const std::map<const Node *, std::string> *comments = nullptr;
};

struct PrintResult {
  std::string text;
  /// Per output line: the source offset of the statement or member the
  /// line belongs to (UINT32_MAX: none).
  std::vector<uint32_t> lineSource;
  /// Every printed binding identifier and reference: byte offset in `text`
  /// and length (so a position in the output finds its variable).
  struct Name {
    uint32_t offset, length;
    const Node *ident;
  };
  std::vector<Name> names;
  /// Every function (declaration, expression, arrow, method; the node) and
  /// the 1-based output line it starts on.
  std::vector<std::pair<const Node *, unsigned>> functions;
};

PrintResult printJS(const Node *program, const PrintOptions &opts = {});

/// A JavaScript string literal for `s` (quotes chosen to need fewer
/// escapes).
std::string quoteJSString(const std::u16string &s);

} // namespace kraftwerk::js

#endif
