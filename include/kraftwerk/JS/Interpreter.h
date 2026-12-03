//===- Interpreter.h - A sandboxed JavaScript evaluator ----------*- C++ -*-===//
//
// Runs selected parts of a parsed program (J3 of docs/js-design.md): the
// string-array machinery of an obfuscator, a decoder call with constant
// arguments. A tree-walking evaluator over the AST with closures, objects,
// arrays, functions with properties, exceptions and loops, and the built-ins
// decoders use (parseInt, String.fromCharCode, decodeURIComponent, atob,
// string / array / number methods, Math). It never touches the host (no
// node, files, network, timers), runs within step and allocation budgets,
// (200M steps per entry and 2G in all, about a second and ten seconds; 2M
// allocations, 16M-character strings, 10000 nested calls; run it on
// runWithLargeStack's thread) and fails
// (Error, nothing done) on anything it does not model, so callers
// never act on a guess. Built-ins are its own, so code cannot have patched
// them.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_INTERPRETER_H
#define KRAFTWERK_JS_INTERPRETER_H

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Scope.h"
#include "kraftwerk/JS/Semantics.h"

#include "llvm/Support/Error.h"

#include <memory>
#include <vector>

namespace kraftwerk::js {

struct InterpreterBudget {
  uint64_t steps = 200'000'000;      // statements and expressions per entry (run, call, ...)
  uint64_t totalSteps = 2'000'000'000; // over the interpreter's life
  uint64_t allocations = 2'000'000; // objects and arrays created
  size_t maxString = 16u << 20;     // characters in one string
};

class Interpreter {
public:
  Interpreter(const AST &ast, const ScopeInfo &scopes, InterpreterBudget budget = {});
  ~Interpreter();

  /// Runs a top-level statement (a declaration defines its bindings).
  llvm::Error run(const Node *statement);
  /// Defines one declarator (`f = function () {...}` of a `var`
  /// statement) without running the rest of its statement.
  llvm::Error defineDeclarator(const Node *declarator);
  /// Calls the function a binding holds with primitive arguments; the
  /// result if it is a primitive.
  llvm::Expected<JsValue> call(const Binding *fn, const std::vector<JsValue> &args);
  /// Evaluates an expression that uses only literals, operators and the
  /// bindings defined so far; the result if it is a primitive.
  llvm::Expected<JsValue> evaluate(const Node *expression);
  /// Whether `name` is a global the interpreter provides.
  static bool isBuiltinGlobal(llvm::StringRef name);

  struct Impl;

private:
  std::unique_ptr<Impl> impl;
};

} // namespace kraftwerk::js

#endif
