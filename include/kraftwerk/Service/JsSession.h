//===- JsSession.h - An open JavaScript file in Studio -----------*- C++ -*-===//
//
// A JavaScript file opened in Kraftwerk Studio: the parsed program, its
// scopes, the formatted view with the user's names, the functions in it,
// and the project database (PATH.kraftwerk.db: variable names, the agent
// conversation). Names are keyed by the declaration's source offset and its
// original name, so they never land on another variable when the file
// changes (a name whose key no longer matches is dropped).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_JSSESSION_H
#define KRAFTWERK_SERVICE_JSSESSION_H

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Printer.h"
#include "kraftwerk/JS/Scope.h"

#include "llvm/Support/Error.h"

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct sqlite3;

namespace kraftwerk::service {

class JsSession {
public:
  /// .js / .mjs / .cjs files.
  static bool looksLikeJs(llvm::StringRef path);
  static llvm::Expected<std::unique_ptr<JsSession>> open(const std::string &path);
  ~JsSession();

  const std::string &path() const { return filePath; }
  std::string name() const;
  bool isModule() const { return module; }
  const js::AST &ast() const { return *tree; }

  /// The formatted program with the current names.
  std::shared_ptr<const js::PrintResult> view();

  struct Function {
    std::string label; // "parse", "Shape.area", "anonymous (line 12)"
    unsigned line;     // 1-based line in the view
    unsigned params;
    const js::Node *node;
  };
  std::vector<Function> functions();

  /// The variable at a 1-based line and byte column of the view.
  const js::Binding *bindingAtView(unsigned line, unsigned byteColumn);
  /// The variable written as `name` on view line `line` (the first).
  const js::Binding *bindingOnLine(unsigned line, llvm::StringRef name);

  /// Renames a variable (empty: its own name again); saved.
  llvm::Error rename(const js::Binding *b, const std::string &newName);
  std::string nameOf(const js::Binding *b);
  const js::ScopeInfo &scopes() const { return *scopeInfo; }

  /// A function's comment (shown as // lines above it); empty removes it.
  void setComment(const js::Node *fn, const std::string &text);
  std::string comment(const js::Node *fn);

  /// The variable a function is known by (its own name, or the variable it
  /// is assigned to); nullptr for methods, properties and anonymous ones.
  const js::Binding *functionBinding(const js::Node *fn);
  /// The parameters and locals of a function (its scope and the blocks in
  /// it, not nested functions).
  std::vector<const js::Binding *> functionVariables(const js::Node *fn);
  /// How deeply a function is nested in other functions (0: top level).
  unsigned functionDepth(const js::Node *fn);

  /// Free-form project data (the Studio's agent conversation, UI state).
  std::string extra(const std::string &key);
  void setExtra(const std::string &key, const std::string &json);

  std::mutex mu; // guards names, the view cache and the database

private:
  JsSession() = default;
  void openDatabase();

  std::string filePath;
  bool module = false;
  std::unique_ptr<js::AST> tree;
  std::unique_ptr<js::ScopeInfo> scopeInfo;
  std::shared_ptr<const js::PrintResult> cachedView;
  std::vector<Function> cachedFunctions;
  const js::PrintResult *functionsFor = nullptr; // the view cachedFunctions belong to
  std::map<std::string, std::string> extras;
  std::map<const js::Node *, std::string> comments; // by function node
  std::map<const js::Node *, const js::Node *> parentFunction; // built on demand
  std::map<const js::Node *, const js::Binding *> assignedTo;  // built on demand
  void buildParents();
  std::string dbPath;
  ::sqlite3 *db = nullptr;
};

} // namespace kraftwerk::service

#endif
