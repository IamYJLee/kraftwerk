//===- Scope.cpp - JavaScript scope analysis and renaming -----------------===//
//
// Two phases. The walk creates the scopes, declares bindings (hoisting `var`
// and function declarations when a function's scope is entered, lexical
// declarations when a block is entered) and records every identifier
// occurrence with the scope it appears in. Resolution then looks each
// occurrence up through the scope chain, so a reference before its `var`
// finds the hoisted binding.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/JS/Scope.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FormatVariadic.h"

using namespace kraftwerk::js;
using namespace llvm;

const char *kraftwerk::js::bindingKindName(Binding::Kind k) {
  switch (k) {
  case Binding::Var: return "var";
  case Binding::Let: return "let";
  case Binding::Const: return "const";
  case Binding::Class: return "class";
  case Binding::Function: return "function";
  case Binding::Param: return "parameter";
  case Binding::CatchParam: return "catch parameter";
  case Binding::Import: return "import";
  case Binding::FunctionName: return "function name";
  case Binding::Arguments: return "arguments";
  }
  return "?";
}

bool kraftwerk::js::isValidIdentifierName(StringRef name, bool strict) {
  if (name.empty())
    return false;
  auto start = [](unsigned char c) { return std::isalpha(c) || c == '$' || c == '_' || c >= 0x80; };
  auto part = [&](unsigned char c) { return start(c) || std::isdigit(c); };
  if (!start(name[0]))
    return false;
  for (char c : name)
    if (!part(c))
      return false;
  bool reserved = StringSwitch<bool>(name)
                      .Cases({"break", "case", "catch", "class", "const", "continue", "debugger"}, true)
                      .Cases({"default", "delete", "do", "else", "export", "extends", "false"}, true)
                      .Cases({"finally", "for", "function", "if", "import", "in", "instanceof"}, true)
                      .Cases({"new", "null", "return", "super", "switch", "this", "throw"}, true)
                      .Cases({"true", "try", "typeof", "var", "void", "while", "with"}, true)
                      .Cases({"enum", "await", "yield", "let", "static", "implements"}, true)
                      .Cases({"interface", "package", "private", "protected", "public"}, true)
                      .Default(false);
  if (reserved)
    return false;
  if (strict && (name == "arguments" || name == "eval"))
    return false;
  return true;
}

namespace {

class Analyzer {
public:
  Analyzer(const AST &ast, ScopeInfo &si) : ast(ast), si(si) {}

  void run() {
    const Node *p = ast.root;
    bool module = p->str == "module";
    Scope *root = newScope(module ? Scope::Module : Scope::Global, nullptr, p);
    root->strict = module || hasUseStrict(p->list);
    hoistVars(p->list, root);
    declareLexical(p->list, root);
    for (const Node *s : p->list)
      visit(s, root);
    resolveAll();
  }

private:
  const AST &ast;
  ScopeInfo &si;
  struct Occurrence {
    const Node *id;
    Scope *scope;
    bool decl;
  };
  std::vector<Occurrence> occurrences;
  std::vector<Scope *> evalScopes;

  Scope *newScope(Scope::Kind k, Scope *parent, const Node *n) {
    si.scopes.emplace_back();
    Scope *s = &si.scopes.back();
    s->kind = k;
    s->parent = parent;
    s->node = n;
    s->strict = parent ? parent->strict : false;
    if (parent)
      parent->children.push_back(s);
    return s;
  }

  static bool hasUseStrict(const std::vector<Node *> &body) {
    for (const Node *s : body) {
      if (!s->is(NodeType::ExpressionStatement) || !s->has(kDirective))
        return false;
      if (s->str == "use strict")
        return true;
    }
    return false;
  }

  static Scope *varScopeOf(Scope *s) {
    while (s && !s->isVarScope())
      s = s->parent;
    return s;
  }

  Binding *declare(Scope *s, const std::string &name, Binding::Kind k) {
    auto it = s->bindings.find(name);
    if (it != s->bindings.end())
      return it->second; // var redeclared, function over var, ...
    si.bindings.emplace_back();
    Binding *b = &si.bindings.back();
    b->name = name;
    b->kind = k;
    b->scope = s;
    b->id = unsigned(si.bindings.size() - 1);
    b->global = s->kind == Scope::Global;
    s->bindings[name] = b;
    return b;
  }

  /// The identifiers a binding pattern declares.
  static void patternNames(const Node *p, std::vector<const Node *> &out) {
    if (!p)
      return;
    switch (p->type) {
    case NodeType::Identifier:
      out.push_back(p);
      break;
    case NodeType::ArrayPattern:
      for (const Node *e : p->list)
        patternNames(e, out);
      break;
    case NodeType::ObjectPattern:
      for (const Node *prop : p->list)
        patternNames(prop->is(NodeType::RestElement) ? prop->a : prop->b, out);
      break;
    case NodeType::RestElement:
      patternNames(p->a, out);
      break;
    case NodeType::AssignmentPattern:
      patternNames(p->a, out);
      break;
    default:
      break;
    }
  }

  /// `var` declarations anywhere in a function body (not in nested
  /// functions or classes) belong to its scope.
  void hoistVars(const std::vector<Node *> &body, Scope *vs) {
    for (const Node *s : body)
      hoistVarsIn(s, vs, false);
  }
  void hoistVarsIn(const Node *n, Scope *vs, bool exported) {
    if (!n)
      return;
    switch (n->type) {
    case NodeType::FunctionDeclaration:
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression:
    case NodeType::ClassDeclaration:
    case NodeType::ClassExpression:
      return;
    case NodeType::VariableDeclaration:
      if (n->str == "var") {
        std::vector<const Node *> ids;
        for (const Node *d : n->list)
          patternNames(d->a, ids);
        for (const Node *id : ids)
          declare(vs, id->str, Binding::Var)->exported |= exported;
      }
      return;
    case NodeType::ExportNamedDeclaration:
      hoistVarsIn(n->a, vs, true);
      return;
    // statements that can contain var declarations
    case NodeType::BlockStatement:
    case NodeType::Program:
      for (const Node *s : n->list)
        hoistVarsIn(s, vs, false);
      return;
    case NodeType::IfStatement:
      hoistVarsIn(n->b, vs, false);
      hoistVarsIn(n->c, vs, false);
      return;
    case NodeType::ForStatement:
      hoistVarsIn(n->a, vs, false);
      hoistVarsIn(n->d, vs, false);
      return;
    case NodeType::ForInStatement:
    case NodeType::ForOfStatement:
      hoistVarsIn(n->a, vs, false);
      hoistVarsIn(n->d, vs, false);
      return;
    case NodeType::WhileStatement:
    case NodeType::DoWhileStatement:
    case NodeType::LabeledStatement:
    case NodeType::WithStatement:
      hoistVarsIn(n->d, vs, false);
      return;
    case NodeType::SwitchStatement:
      for (const Node *c : n->list)
        for (const Node *s : c->list)
          hoistVarsIn(s, vs, false);
      return;
    case NodeType::TryStatement:
      hoistVarsIn(n->a, vs, false);
      if (n->b)
        hoistVarsIn(n->b->d, vs, false);
      hoistVarsIn(n->c, vs, false);
      return;
    default:
      return;
    }
  }

  /// let / const / class / function declarations directly in a statement
  /// list belong to `s`; imports to the module.
  void declareLexical(const std::vector<Node *> &list, Scope *s) {
    for (const Node *st : list)
      declareLexicalOne(st, s, false);
  }
  void declareLexicalOne(const Node *st, Scope *s, bool exported) {
    switch (st->type) {
    case NodeType::VariableDeclaration:
      if (st->str != "var") {
        std::vector<const Node *> ids;
        for (const Node *d : st->list)
          patternNames(d->a, ids);
        for (const Node *id : ids)
          declare(s, id->str, st->str == "const" ? Binding::Const : Binding::Let)->exported |= exported;
      }
      break;
    case NodeType::ClassDeclaration:
      if (st->a)
        declare(s, st->a->str, Binding::Class)->exported |= exported;
      break;
    case NodeType::FunctionDeclaration:
      if (st->a)
        declareFunction(st, s)->exported |= exported;
      break;
    case NodeType::ImportDeclaration:
      for (const Node *spec : st->list)
        declare(s, spec->b->str, Binding::Import);
      break;
    case NodeType::ExportNamedDeclaration:
      if (st->a)
        declareLexicalOne(st->a, s, true);
      break;
    case NodeType::ExportDefaultDeclaration:
      if (st->a && (st->a->is(NodeType::FunctionDeclaration) || st->a->is(NodeType::ClassDeclaration)))
        declareLexicalOne(st->a, s, false); // exported as "default": the name is free
      break;
    default:
      break;
    }
  }

  /// A function declaration: var-like at a function's top level; in a block
  /// block-scoped, and in sloppy mode also the function-level var (Annex
  /// B): one binding registered in both scopes, so a rename covers both.
  Binding *declareFunction(const Node *fn, Scope *s) {
    const std::string &name = fn->a->str;
    if (s->isVarScope())
      return declare(s, name, Binding::Function);
    auto here = s->bindings.find(name);
    if (here != s->bindings.end())
      return here->second;
    Scope *vs = nullptr;
    if (!s->strict) {
      vs = varScopeOf(s);
      // no let/const of that name between the block and the function scope
      for (Scope *t = s->parent; vs && t && t != vs; t = t->parent)
        if (t->bindings.count(name))
          vs = nullptr;
      if (vs) {
        auto it = vs->bindings.find(name);
        if (it != vs->bindings.end()) {
          Binding::Kind k = it->second->kind;
          if (k == Binding::Let || k == Binding::Const || k == Binding::Class || k == Binding::Import)
            vs = nullptr; // a lexical binding of that name: block-scoped only
          else {
            s->bindings[name] = it->second; // the var exists: the block function is it
            return it->second;
          }
        }
      }
    }
    Binding *b = declare(s, name, Binding::Function);
    if (vs)
      vs->bindings[name] = b;
    return b;
  }

  void occurrence(const Node *id, Scope *s, bool decl) {
    occurrences.push_back({id, s, decl});
    si.identScope[id] = s;
  }

  /// A binding pattern: its identifiers are declarations (resolved from
  /// `s`), defaults and computed keys are expressions.
  void bindingPattern(const Node *p, Scope *s) {
    if (!p)
      return;
    switch (p->type) {
    case NodeType::Identifier:
      occurrence(p, s, true);
      break;
    case NodeType::ArrayPattern:
      for (const Node *e : p->list)
        bindingPattern(e, s);
      break;
    case NodeType::ObjectPattern:
      for (const Node *prop : p->list) {
        if (prop->is(NodeType::RestElement)) {
          bindingPattern(prop->a, s);
          continue;
        }
        if (prop->has(kComputed))
          visit(prop->a, s);
        bindingPattern(prop->b, s);
      }
      break;
    case NodeType::RestElement:
      bindingPattern(p->a, s);
      break;
    case NodeType::AssignmentPattern:
      bindingPattern(p->a, s);
      visit(p->b, s);
      break;
    default:
      visit(p, s); // a member expression target
      break;
    }
  }

  void function(const Node *fn, Scope *s) {
    Scope *outer = s;
    if (fn->is(NodeType::FunctionExpression) && fn->a) {
      outer = newScope(Scope::FunctionName, s, fn);
      declare(outer, fn->a->str, Binding::FunctionName);
      occurrence(fn->a, outer, true);
    } else if (fn->is(NodeType::FunctionDeclaration) && fn->a) {
      occurrence(fn->a, s, true);
    }
    Scope *f = newScope(Scope::Function, outer, fn);
    const Node *body = fn->d;
    if (body && body->is(NodeType::BlockStatement) && hasUseStrict(body->list))
      f->strict = true;
    if (!fn->is(NodeType::ArrowFunctionExpression))
      declare(f, "arguments", Binding::Arguments);
    std::vector<const Node *> ids;
    for (const Node *p : fn->list)
      patternNames(p, ids);
    for (const Node *id : ids)
      declare(f, id->str, Binding::Param);
    for (const Node *p : fn->list)
      bindingPattern(p, f);
    if (body && body->is(NodeType::BlockStatement)) {
      hoistVars(body->list, f);
      declareLexical(body->list, f);
      for (const Node *st : body->list)
        visit(st, f);
    } else if (body) {
      visit(body, f);
    }
  }

  void classNode(const Node *c, Scope *s) {
    if (c->is(NodeType::ClassDeclaration) && c->a)
      occurrence(c->a, s, true);
    Scope *cs = newScope(Scope::Class, s, c);
    cs->strict = true;
    if (c->is(NodeType::ClassExpression) && c->a) {
      declare(cs, c->a->str, Binding::Class);
      occurrence(c->a, cs, true);
    }
    if (c->b)
      visit(c->b, cs);
    for (const Node *el : c->d->list) {
      switch (el->type) {
      case NodeType::MethodDefinition:
        if (el->has(kComputed))
          visit(el->a, cs);
        function(el->b, cs);
        break;
      case NodeType::PropertyDefinition:
        if (el->has(kComputed))
          visit(el->a, cs);
        if (el->b) { // an initializer runs like a method body
          Scope *f = newScope(Scope::Function, cs, el);
          visit(el->b, f);
        }
        break;
      case NodeType::StaticBlock: {
        Scope *b = newScope(Scope::StaticBlock, cs, el);
        hoistVars(el->list, b);
        declareLexical(el->list, b);
        for (const Node *st : el->list)
          visit(st, b);
        break;
      }
      default:
        break;
      }
    }
  }

  void block(const std::vector<Node *> &list, const Node *n, Scope *s) {
    Scope *b = newScope(Scope::Block, s, n);
    declareLexical(list, b);
    for (const Node *st : list)
      visit(st, b);
  }

  void visit(const Node *n, Scope *s) {
    if (!n)
      return;
    switch (n->type) {
    case NodeType::Identifier:
      occurrence(n, s, false);
      return;
    case NodeType::Literal:
    case NodeType::TemplateElement:
    case NodeType::PrivateIdentifier:
    case NodeType::ThisExpression:
    case NodeType::Super:
    case NodeType::MetaProperty:
    case NodeType::EmptyStatement:
    case NodeType::DebuggerStatement:
    case NodeType::BreakStatement:
    case NodeType::ContinueStatement:
    case NodeType::ExportAllDeclaration:
      return;
    case NodeType::VariableDeclaration:
      for (const Node *d : n->list) {
        bindingPattern(d->a, s);
        visit(d->b, s);
      }
      return;
    case NodeType::FunctionDeclaration:
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression:
      function(n, s);
      return;
    case NodeType::ClassDeclaration:
    case NodeType::ClassExpression:
      classNode(n, s);
      return;
    case NodeType::BlockStatement:
      block(n->list, n, s);
      return;
    case NodeType::ForStatement:
    case NodeType::ForInStatement:
    case NodeType::ForOfStatement: {
      Scope *ls = s;
      if (n->a && n->a->is(NodeType::VariableDeclaration) && n->a->str != "var") {
        ls = newScope(Scope::Block, s, n);
        declareLexicalOne(n->a, ls, false);
      }
      if (n->is(NodeType::ForStatement)) {
        visit(n->a, ls);
        visit(n->b, ls);
        visit(n->c, ls);
      } else {
        if (n->a->is(NodeType::VariableDeclaration))
          visit(n->a, ls);
        else
          bindingPatternAsTarget(n->a, ls);
        visit(n->b, ls);
      }
      visit(n->d, ls);
      return;
    }
    case NodeType::SwitchStatement: {
      visit(n->a, s);
      Scope *b = newScope(Scope::Block, s, n);
      for (const Node *c : n->list)
        declareLexical(c->list, b);
      for (const Node *c : n->list) {
        visit(c->a, b);
        for (const Node *st : c->list)
          visit(st, b);
      }
      return;
    }
    case NodeType::CatchClause: {
      Scope *c = newScope(Scope::Catch, s, n);
      std::vector<const Node *> ids;
      patternNames(n->a, ids);
      for (const Node *id : ids)
        declare(c, id->str, Binding::CatchParam);
      bindingPattern(n->a, c);
      block(n->d->list, n->d, c);
      return;
    }
    case NodeType::WithStatement: {
      visit(n->a, s);
      Scope *w = newScope(Scope::With, s, n);
      visit(n->d, w);
      return;
    }
    case NodeType::LabeledStatement:
      visit(n->d, s);
      return;
    case NodeType::MemberExpression:
      visit(n->a, s);
      if (n->has(kComputed))
        visit(n->b, s);
      return;
    case NodeType::Property:
      if (n->has(kComputed))
        visit(n->a, s);
      if (n->has(kMethod) || n->str == "get" || n->str == "set")
        function(n->b, s);
      else
        visit(n->b, s);
      return;
    case NodeType::AssignmentExpression:
      bindingPatternAsTarget(n->a, s);
      visit(n->b, s);
      return;
    case NodeType::CallExpression:
      if (n->a->is(NodeType::Identifier) && n->a->str == "eval")
        evalScopes.push_back(s);
      visit(n->a, s);
      for (const Node *a : n->list)
        visit(a, s);
      return;
    case NodeType::ImportDeclaration:
      for (const Node *spec : n->list)
        occurrence(spec->b, s, true);
      return;
    case NodeType::ExportNamedDeclaration:
      if (n->a) {
        visit(n->a, s);
        return;
      }
      if (!n->b) // export {a as b}: a is a reference
        for (const Node *spec : n->list)
          if (spec->a->is(NodeType::Identifier))
            occurrence(spec->a, s, false);
      return;
    case NodeType::ExportDefaultDeclaration:
      visit(n->a, s);
      return;
    default:
      forEachChild(n, [&](Node *c) { visit(c, s); });
      return;
    }
  }

  /// The target of an assignment or for-in/of without a declaration: its
  /// identifiers are references (writes).
  void bindingPatternAsTarget(const Node *p, Scope *s) {
    if (!p)
      return;
    switch (p->type) {
    case NodeType::Identifier:
      occurrence(p, s, false);
      break;
    case NodeType::ArrayPattern:
      for (const Node *e : p->list)
        bindingPatternAsTarget(e, s);
      break;
    case NodeType::ObjectPattern:
      for (const Node *prop : p->list) {
        if (prop->is(NodeType::RestElement)) {
          bindingPatternAsTarget(prop->a, s);
          continue;
        }
        if (prop->has(kComputed))
          visit(prop->a, s);
        bindingPatternAsTarget(prop->b, s);
      }
      break;
    case NodeType::RestElement:
      bindingPatternAsTarget(p->a, s);
      break;
    case NodeType::AssignmentPattern:
      bindingPatternAsTarget(p->a, s);
      visit(p->b, s);
      break;
    default:
      visit(p, s);
      break;
    }
  }

  void resolveAll() {
    for (const Occurrence &o : occurrences) {
      bool throughWith = false;
      Binding *found = nullptr;
      for (Scope *t = o.scope; t; t = t->parent) {
        auto it = t->bindings.find(o.id->str);
        if (it != t->bindings.end()) {
          found = it->second;
          break;
        }
        if (t->kind == Scope::With)
          throughWith = true;
      }
      si.identifiers.push_back(o.id);
      if (!found) {
        si.unresolved.push_back(o.id);
        continue;
      }
      si.identBinding[o.id] = found;
      (o.decl ? found->decls : found->refs).push_back(o.id);
      if (throughWith)
        found->dynamic = true; // with's object may have a property of that name
    }
    // A direct eval sees every binding of the scopes around it.
    for (Scope *s : evalScopes) {
      bool direct = true;
      for (Scope *t = s; t; t = t->parent)
        if (t->bindings.count("eval"))
          direct = false; // a local named eval: not the direct eval
      if (!direct)
        continue;
      for (Scope *t = s; t; t = t->parent) {
        t->hasDirectEval = true;
        for (auto &[name, b] : t->bindings)
          b->dynamic = true;
      }
    }
    llvm::sort(si.identifiers, [](const Node *a, const Node *b) { return a->start < b->start; });
    llvm::sort(si.unresolved, [](const Node *a, const Node *b) { return a->start < b->start; });
  }
};

} // namespace

std::unique_ptr<ScopeInfo> kraftwerk::js::analyzeScopes(const AST &ast) {
  auto si = std::make_unique<ScopeInfo>();
  si->ast = &ast;
  Analyzer(ast, *si).run();
  return si;
}

const Binding *ScopeInfo::resolve(const Scope *s, const std::string &name) const {
  for (; s; s = s->parent)
    for (const auto &[n, b] : s->bindings)
      if (nameOf(b) == name)
        return b;
  return nullptr;
}

Binding *ScopeInfo::bindingAt(uint32_t offset) const {
  auto it = llvm::upper_bound(identifiers, offset, [](uint32_t off, const Node *n) { return off < n->start; });
  if (it == identifiers.begin())
    return nullptr;
  const Node *n = *std::prev(it);
  if (offset >= n->end && !(offset == n->end && n->end > n->start))
    return nullptr;
  return bindingOf(n);
}

Error ScopeInfo::rename(const Binding *b, const std::string &newNameIn) {
  std::string newName = newNameIn.empty() ? b->name : newNameIn;
  if (b->kind == Binding::Arguments)
    return createStringError("'arguments' cannot be renamed");
  if (b->dynamic)
    return createStringError("'" + nameOf(b) + "' is visible to eval or with: code can reach it by name");
  if (b->exported)
    return createStringError("'" + nameOf(b) + "' is exported under this name");
  if (!isValidIdentifierName(newName, b->scope->strict))
    return createStringError("'" + newName + "' is not a usable identifier");
  if (newName == nameOf(b))
    return Error::success();
  // Another binding of the same scope (Annex B functions sit in two).
  for (const Scope &s : scopes) {
    bool here = false;
    for (const auto &[n, x] : s.bindings)
      here |= x == b;
    if (!here)
      continue;
    for (const auto &[n, x] : s.bindings)
      if (x != b && nameOf(x) == newName)
        return createStringError("'" + newName + "' is already declared in that scope");
  }
  auto save = renamed;
  renamed[b] = newName;
  // Every occurrence that could resolve differently: b's own and those
  // spelled like the new name.
  for (const Node *o : identifiers) {
    const Binding *expected = bindingOf(o);
    if (expected != b && nameOf(o) != newName)
      continue;
    const Binding *got = resolve(scopeOf(o), nameOf(o));
    if (got != expected) {
      renamed = save;
      auto [line, col] = ast ? ast->lineColumn(o->start) : std::make_pair(0u, o->start);
      return createStringError(formatv("renaming to '{0}' would change what '{1}' at {2}:{3} refers to", newName,
                                       o->str, line, col)
                                   .str());
    }
  }
  if (newNameIn.empty() || newName == b->name)
    renamed.erase(b);
  return Error::success();
}
