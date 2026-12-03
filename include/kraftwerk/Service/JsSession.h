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
#include "kraftwerk/JS/Bundles.h"
#include "kraftwerk/JS/Deobfuscate.h"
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
  const js::AST &ast() const { return *activeConst().tree; }

  /// Switch between the original (beautified) AST and the deobfuscated AST.
  bool isDeobfuscated() const { return deobfMode; }
  void setDeobfuscated(bool on);
  const js::DeobfuscateStats &deobfStats();
  std::string deobfSummary();
  /// The `js` dialect IR of operator trees collected before folding.
  std::string jsIR();

  /// The formatted program with the current names (uses current mode).
  std::shared_ptr<const js::PrintResult> view();

  struct Function {
    std::string label; // "parse", "Shape.area", "anonymous (line 12)"
    unsigned line;     // 1-based line in the view
    unsigned params;
    const js::Node *node;
  };
  std::vector<Function> functions();

  struct StringLit {
    std::string value;
    unsigned line;
  };
  std::vector<StringLit> strings();

  struct Xref {
    unsigned line;
    std::string kind; // "decl", "ref", "prop"
    std::string snippet;
  };
  std::vector<Xref> xrefs(llvm::StringRef name);

  /// Recognized bundlers, compiler helpers, cryptographic constants, and libraries.
  std::vector<js::LibraryMatch> libraries();

  /// Evaluates a self-contained JavaScript expression in the sandboxed
  /// interpreter (no host access, tight budgets).
  llvm::Expected<std::string> evaluateExpression(llvm::StringRef exprSource);

  /// The variable at a 1-based line and byte column of the view.
  const js::Binding *bindingAtView(unsigned line, unsigned byteColumn);
  /// The variable written as `name` on view line `line` (the first).
  const js::Binding *bindingOnLine(unsigned line, llvm::StringRef name);

  /// Renames a variable (empty: its own name again); saved.
  llvm::Error rename(const js::Binding *b, const std::string &newName);
  std::string nameOf(const js::Binding *b);
  const js::ScopeInfo &scopes() const { return *activeConst().scopeInfo; }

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
  struct ViewState {
    std::unique_ptr<js::AST> tree;
    std::unique_ptr<js::ScopeInfo> scopeInfo;
    std::shared_ptr<const js::PrintResult> cachedView;
    std::vector<Function> cachedFunctions;
    const js::PrintResult *functionsFor = nullptr;
    std::map<const js::Node *, std::string> comments;
    std::map<const js::Node *, const js::Node *> parentFunction;
    std::map<const js::Node *, const js::Binding *> assignedTo;
  };

  JsSession() = default;
  void openDatabase();
  void applyDatabaseTo(ViewState &vs); // under mu
  void ensureDeobfuscated();           // under mu
  ViewState &active() { return deobfMode && deobf.tree ? deobf : orig; }
  const ViewState &activeConst() const { return deobfMode && deobf.tree ? deobf : orig; }
  void buildParents(ViewState &vs);

  std::string filePath;
  bool module = false;
  bool deobfMode = false;
  bool deobfBuilt = false;
  ViewState orig;
  ViewState deobf;
  js::DeobfuscateStats stats;
  std::string irText;
  std::map<std::string, std::string> extras;
  std::string dbPath;
  ::sqlite3 *db = nullptr;
};

} // namespace kraftwerk::service

#endif
