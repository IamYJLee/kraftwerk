//===- Scope.h - JavaScript scope analysis and renaming ----------*- C++ -*-===//
//
// Which declaration each identifier refers to: scopes (global or module,
// functions, blocks, catch clauses, classes, a function expression's own
// name), bindings with JavaScript's hoisting rules (`var` and sloppy-mode
// block functions to the function, `let`/`const`/`class` per block), and
// for every identifier its binding or none (a global). Bindings that code
// can reach by name at run time are marked: those visible to a direct
// `eval`, and those referenced inside `with`. Renaming checks a new name by
// resolving every affected identifier again: a rename never changes what any
// identifier refers to.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_SCOPE_H
#define KRAFTWERK_JS_SCOPE_H

#include "kraftwerk/JS/AST.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Error.h"

#include <deque>
#include <map>
#include <string>
#include <vector>

namespace kraftwerk::js {

struct Scope;

struct Binding {
  enum Kind { Var, Let, Const, Class, Function, Param, CatchParam, Import, FunctionName, Arguments };
  std::string name;
  Kind kind = Var;
  Scope *scope = nullptr;            // where it is declared
  std::vector<const Node *> decls;   // the declaring identifiers
  std::vector<const Node *> refs;    // the referencing identifiers
  bool global = false;   // a script's top-level binding (a property of the global object)
  bool exported = false; // declared by `export var/function/class`: its name is the export's
  bool dynamic = false;  // reachable by name at run time (direct eval, with)
  unsigned id = 0;
};

const char *bindingKindName(Binding::Kind k);

struct Scope {
  enum Kind { Global, Module, Function, Block, Catch, Class, FunctionName, StaticBlock, With };
  Kind kind;
  Scope *parent = nullptr;
  const Node *node = nullptr;
  bool strict = false;
  bool hasDirectEval = false;
  std::map<std::string, Binding *> bindings;
  std::vector<Scope *> children;
  bool isVarScope() const {
    return kind == Global || kind == Module || kind == Function || kind == StaticBlock;
  }
};

class ScopeInfo {
public:
  /// The binding an identifier (declaration or reference) belongs to;
  /// nullptr for globals, property names and labels.
  Binding *bindingOf(const Node *ident) const {
    auto it = identBinding.find(ident);
    return it == identBinding.end() ? nullptr : it->second;
  }
  /// The scope an identifier occurrence is resolved from.
  Scope *scopeOf(const Node *ident) const {
    auto it = identScope.find(ident);
    return it == identScope.end() ? nullptr : it->second;
  }
  /// Identifiers referring to no binding (globals), in source order.
  const std::vector<const Node *> &globals() const { return unresolved; }
  const std::deque<Binding> &allBindings() const { return bindings; }
  Scope *root() const { return scopes.empty() ? nullptr : const_cast<Scope *>(&scopes.front()); }

  /// The name a binding is printed with (a rename, else its own).
  const std::string &nameOf(const Binding *b) const {
    auto it = renamed.find(b);
    return it == renamed.end() ? b->name : it->second;
  }
  /// The name an identifier occurrence is printed with.
  std::string nameOf(const Node *ident) const {
    if (const Binding *b = bindingOf(ident))
      return nameOf(b);
    return ident->str;
  }

  /// Renames a binding (empty: back to its own name). Fails, changing
  /// nothing, when the name is not an identifier, the binding cannot be
  /// renamed (`arguments`, visible to eval or with, exported by its
  /// declaration), or the rename would change what some identifier refers
  /// to (a clash in the same scope, shadowing, capturing a global).
  llvm::Error rename(const Binding *b, const std::string &newName);

  /// The binding declared or referenced at byte offset `offset` (an
  /// identifier spanning it), if any.
  Binding *bindingAt(uint32_t offset) const;

  // Built by analyzeScopes.
  std::deque<Scope> scopes;
  std::deque<Binding> bindings;
  llvm::DenseMap<const Node *, Binding *> identBinding;
  llvm::DenseMap<const Node *, Scope *> identScope;
  std::vector<const Node *> unresolved;
  std::vector<const Node *> identifiers; // every binding identifier and reference, in source order
  std::map<const Binding *, std::string> renamed;
  const AST *ast = nullptr; // for line:column in messages

private:
  const Binding *resolve(const Scope *s, const std::string &name) const;
};

/// Analyses the scopes of a parsed program.
std::unique_ptr<ScopeInfo> analyzeScopes(const AST &ast);

bool isValidIdentifierName(llvm::StringRef name, bool strict);

} // namespace kraftwerk::js

#endif
