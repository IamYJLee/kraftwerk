//===- Deobfuscate.cpp - JavaScript deobfuscation passes ------------------===//
//
// Folding: an operator tree becomes a func.func of `js` ops (leaves for the
// rest), the greedy rewrite driver folds it, and if anything changed the
// result is raised back into syntax (leaves are the original nodes, so
// everything inside them stays as it was). See Deobfuscate.h.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/JS/Deobfuscate.h"
#include "kraftwerk/Dialect/JS/JSDialect.h"
#include "kraftwerk/Dialect/JS/JSOps.h"
#include "kraftwerk/JS/Interpreter.h"
#include "kraftwerk/JS/Parser.h"
#include "kraftwerk/JS/Printer.h"
#include "kraftwerk/JS/Scope.h"
#include "kraftwerk/JS/Semantics.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <map>
#include <set>

using namespace kraftwerk;
using namespace kraftwerk::js;
using namespace mlir;

namespace {

bool isOperator(const Node *n) {
  switch (n->type) {
  case NodeType::UnaryExpression:
    return n->str != "delete"; // delete acts on a reference
  case NodeType::BinaryExpression:
    return n->str != "in" && n->str != "instanceof";
  case NodeType::LogicalExpression:
  case NodeType::ConditionalExpression:
    return true;
  default:
    return false;
  }
}

/// A literal or template the dialect knows the value of.
std::optional<JsValue> literalValue(const Node *n, const ScopeInfo &scopes) {
  if (n->is(NodeType::Literal)) {
    switch (n->literalKind()) {
    case LiteralKind::String: return JsValue::fromString(n->ustr);
    case LiteralKind::Number: return JsValue::fromNumber(n->num);
    case LiteralKind::Boolean: return JsValue::fromBool(n->num != 0);
    case LiteralKind::Null: return JsValue::null();
    default: return std::nullopt; // regex (an object), BigInt
    }
  }
  if (n->is(NodeType::TemplateLiteral) && n->list2.empty() && n->list.size() == 1 &&
      !n->list[0]->has(kCookedInvalid))
    return JsValue::fromString(n->list[0]->ustr);
  // the global undefined (a non-writable property), not a local of that name
  if (n->is(NodeType::Identifier) && n->str == "undefined" && !scopes.bindingOf(n))
    return JsValue::undefined();
  return std::nullopt;
}

/// An array or object literal whose creation has no side effects (only
/// literals, functions and such literals inside, no spreads, no computed
/// keys), or a function expression.
StringRef leafKindOf(const Node *n, const ScopeInfo &scopes) {
  std::function<bool(const Node *)> pure = [&](const Node *x) -> bool {
    if (!x)
      return true; // an array hole
    if (literalValue(x, scopes) || x->is(NodeType::FunctionExpression) || x->is(NodeType::ArrowFunctionExpression))
      return true;
    if (x->is(NodeType::Literal))
      return x->literalKind() != LiteralKind::BigInt; // a regex literal creates an object, purely
    if (x->is(NodeType::ArrayExpression)) {
      for (const Node *e : x->list)
        if (e && e->is(NodeType::SpreadElement))
          return false;
      return llvm::all_of(x->list, pure);
    }
    if (x->is(NodeType::ObjectExpression)) {
      for (const Node *p : x->list) {
        if (!p->is(NodeType::Property) || p->has(kComputed))
          return false;
        if (!(p->has(kMethod) || p->str != "init") && !pure(p->b))
          return false;
      }
      return true;
    }
    return false;
  };
  if (n->is(NodeType::FunctionExpression) || n->is(NodeType::ArrowFunctionExpression))
    return "function";
  if ((n->is(NodeType::ArrayExpression) || n->is(NodeType::ObjectExpression)) && pure(n))
    return "object";
  return "";
}

class Folder {
public:
  Folder(AST &ast, const ScopeInfo &scopes, const DeobfuscateOptions &opts, DeobfuscateStats &stats,
         std::string *irDump)
      : ast(ast), scopes(scopes), opts(opts), stats(stats), irDump(irDump) {
    ctx.loadDialect<jsir::JSDialect, func::FuncDialect>();
    module = ModuleOp::create(UnknownLoc::get(&ctx));
  }
  ~Folder() { module->erase(); }

  /// Names a statement declares with `var` (and sloppy-mode block
  /// functions), not inside nested functions: they exist even when the
  /// statement never runs.
  static void hoistedNames(const Node *n, std::vector<const Node *> &out) {
    if (!n)
      return;
    switch (n->type) {
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression:
    case NodeType::ClassDeclaration:
    case NodeType::ClassExpression:
      return;
    case NodeType::FunctionDeclaration:
      if (n->a)
        out.push_back(n->a);
      return;
    case NodeType::VariableDeclaration:
      if (n->str == "var") {
        std::function<void(const Node *)> names = [&](const Node *p) {
          if (!p)
            return;
          if (p->is(NodeType::Identifier))
            out.push_back(p);
          else if (p->is(NodeType::ArrayPattern))
            for (const Node *e : p->list)
              names(e);
          else if (p->is(NodeType::ObjectPattern))
            for (const Node *q : p->list)
              names(q->is(NodeType::RestElement) ? q->a : q->b);
          else if (p->is(NodeType::RestElement) || p->is(NodeType::AssignmentPattern))
            names(p->a);
        };
        for (const Node *d : n->list)
          names(d->a);
      }
      return;
    default:
      forEachChild(n, [&](Node *c) { hoistedNames(c, out); });
    }
  }

  /// Whether a block's own statements declare block-scoped names.
  static bool declaresLexically(const Node *block) {
    for (const Node *s : block->list)
      if ((s->is(NodeType::VariableDeclaration) && s->str != "var") || s->is(NodeType::ClassDeclaration) ||
          s->is(NodeType::FunctionDeclaration))
        return true;
    return false;
  }

  /// if (constant): the branch taken, with `var x;` for what the other
  /// declared.
  Node *deadBranch(Node *n) {
    auto v = literalValue(n->a, scopes);
    if (!v)
      return n;
    bool taken = toBoolean(*v);
    Node *keep = taken ? n->b : n->c;
    Node *drop = taken ? n->c : n->b;
    std::vector<const Node *> names;
    hoistedNames(drop, names);
    ++stats.deadBranches;
    Node *block = ast.make(NodeType::BlockStatement, n->start);
    block->end = n->end;
    block->flags |= kSynthetic;
    if (!names.empty()) {
      Node *decl = ast.make(NodeType::VariableDeclaration, n->start);
      decl->str = "var";
      std::set<std::string> seen;
      for (const Node *id : names) {
        if (!seen.insert(id->str).second)
          continue;
        Node *d = ast.make(NodeType::VariableDeclarator, id->start);
        Node *copy = ast.make(NodeType::Identifier, id->start);
        copy->str = id->str;
        copy->end = id->end;
        d->a = copy;
        decl->list.push_back(d);
      }
      block->list.push_back(decl);
    }
    if (keep) {
      if (keep->is(NodeType::BlockStatement) && !declaresLexically(keep))
        block->list.insert(block->list.end(), keep->list.begin(), keep->list.end());
      else
        block->list.push_back(keep);
    }
    return block;
  }

  /// Blocks this pass made are spliced into the statement list they are in.
  static void spliceSynthetic(std::vector<Node *> &list) {
    for (size_t i = 0; i < list.size(); ++i)
      if (list[i] && list[i]->is(NodeType::BlockStatement) && list[i]->has(kSynthetic) &&
          !declaresLexically(list[i])) {
        std::vector<Node *> inner = list[i]->list;
        list.erase(list.begin() + long(i));
        list.insert(list.begin() + long(i), inner.begin(), inner.end());
        i += inner.size();
        --i;
      }
  }

  /// Rewrites the subtrees of `n` (its slots and lists).
  void visitChildren(Node *n) {
    auto slot = [&](Node *&c) {
      if (c)
        c = visit(c);
    };
    if (n->is(NodeType::ExpressionStatement) && n->has(kDirective))
      return; // a directive's text is what it means
    slot(n->a);
    slot(n->b);
    slot(n->c);
    slot(n->d);
    for (Node *&c : n->list)
      slot(c);
    for (Node *&c : n->list2)
      slot(c);
    if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
        n->is(NodeType::StaticBlock))
      spliceSynthetic(n->list);
  }

  /// `n` or its replacement.
  Node *visit(Node *n) {
    switch (n->type) {
    // names and module specifiers are not expressions: leave them be
    case NodeType::ImportDeclaration:
    case NodeType::ExportAllDeclaration:
      return n;
    case NodeType::ExportNamedDeclaration:
      if (n->a)
        n->a = visit(n->a);
      return n;
    case NodeType::Literal:
      normalize(n);
      return n;
    default:
      break;
    }
    if (opts.fold && isOperator(n))
      return foldTree(n);
    visitChildren(n);
    if (opts.normalizeLiterals)
      plainKeys(n);
    if (opts.fold && n->is(NodeType::IfStatement))
      return deadBranch(n);
    return n;
  }

  /// A string that can be written as a property name: obj['from'] ->
  /// obj.from, {'aBcDe': 1} -> {aBcDe: 1}. Only for non-computed keys
  /// (where a string and a name mean the same) and member accesses.
  static bool isPlainName(const std::u16string &s) {
    if (s.empty())
      return false;
    for (size_t i = 0; i < s.size(); ++i) {
      char16_t c = s[i];
      bool ok = (c >= u'a' && c <= u'z') || (c >= u'A' && c <= u'Z') || c == u'_' || c == u'$' ||
                (i > 0 && c >= u'0' && c <= u'9');
      if (!ok)
        return false;
    }
    return true;
  }
  void plainKeys(Node *n) {
    auto stringKey = [](const Node *k) {
      return k && k->is(NodeType::Literal) && k->literalKind() == LiteralKind::String && isPlainName(k->ustr);
    };
    auto toName = [&](Node *&k) {
      Node *id = ast.make(NodeType::Identifier, k->start);
      id->str = toUTF8(k->ustr);
      id->end = k->end;
      k = id;
    };
    switch (n->type) {
    case NodeType::MemberExpression:
      if (n->has(kComputed) && stringKey(n->b)) {
        toName(n->b);
        n->flags &= ~kComputed;
      }
      break;
    case NodeType::Property:
    case NodeType::MethodDefinition:
    case NodeType::PropertyDefinition:
      if (!n->has(kComputed) && stringKey(n->a)) {
        toName(n->a);
      } else if (n->has(kComputed) && stringKey(n->a)) {
        // ['inc']() -> inc(), except names that mean more when written
        // plainly: a class's constructor, an object's __proto__, prototype
        std::string k = toUTF8(n->a->ustr);
        if (k != "constructor" && k != "__proto__" && k != "prototype") {
          toName(n->a);
          n->flags &= ~kComputed;
        }
      }
      break;
    default:
      break;
    }
  }

private:
  AST &ast;
  const ScopeInfo &scopes;
  const DeobfuscateOptions &opts;
  DeobfuscateStats &stats;
  std::string *irDump;
  MLIRContext ctx;
  ModuleOp module;

public:
  /// Most number literals of the file are written in hex (an obfuscator's
  /// habit): print them in decimal. In other files hex is deliberate.
  bool hexNumbers = false;

private:

  /// A literal written with escapes or in another radix: printed plainly.
  void normalize(Node *n) {
    if (!opts.normalizeLiterals || n->str.empty())
      return;
    if (n->literalKind() == LiteralKind::String) {
      std::string plain = quoteJSString(n->ustr);
      // \x and \u escapes (an obfuscator's): print the value plainly;
      // \n, \t and quotes are how people write strings
      bool escaped = false;
      for (size_t i = 1; i + 1 < n->str.size(); ++i) {
        if (n->str[i] != '\\')
          continue;
        if (n->str[i + 1] == 'x' || n->str[i + 1] == 'u')
          escaped = true;
        ++i; // skip the escaped character
      }
      if (escaped && plain != n->str) {
        n->str.clear();
        ++stats.literals;
      }
    } else if (n->literalKind() == LiteralKind::Number && hexNumbers) {
      // 0x1a3 -> 419 (not exponent forms: 1e9 is written that way on purpose)
      StringRef raw = n->str;
      bool radix = raw.size() > 1 && raw[0] == '0' && std::isalpha((unsigned char)raw[1]);
      if (radix && n->str != numberToString(n->num) && std::isfinite(n->num)) {
        n->str.clear();
        ++stats.literals;
      }
    }
  }

  // --- lowering ---

  /// The leaves of the tree being lowered. Lowering a leaf rewrites the
  /// trees inside it first (a call's arguments): each tree has its own list.
  std::vector<Node *> *leaves = nullptr;

  Value lower(OpBuilder &b, Node *n) {
    Location loc = b.getUnknownLoc();
    Type t = jsir::ValueType::get(&ctx);
    if (auto v = literalValue(n, scopes))
      return jsir::ConstantOp::create(b, loc, t, jsir::valueAttr(&ctx, *v));
    if (isOperator(n)) {
      switch (n->type) {
      case NodeType::UnaryExpression:
        return jsir::UnaryOp::create(b, loc, t, n->str, lower(b, n->a));
      case NodeType::BinaryExpression:
        return jsir::BinaryOp::create(b, loc, t, n->str, lower(b, n->a), lower(b, n->b));
      case NodeType::LogicalExpression: {
        Value l = lower(b, n->a);
        Value r = lower(b, n->b);
        return jsir::LogicalOp::create(b, loc, t, n->str, l, r);
      }
      case NodeType::ConditionalExpression: {
        Value c = lower(b, n->a);
        Value x = lower(b, n->b);
        Value y = lower(b, n->c);
        return jsir::ConditionalOp::create(b, loc, t, c, x, y);
      }
      default:
        break;
      }
    }
    // A leaf: its insides are rewritten on their own.
    StringRef kind = leafKindOf(n, scopes);
    Node *rewritten = n;
    if (n->is(NodeType::Literal)) {
      normalize(n);
    } else {
      visitChildren(n);
      if (opts.normalizeLiterals)
        plainKeys(n);
    }
    leaves->push_back(rewritten);
    return jsir::LeafOp::create(b, loc, t, int64_t(leaves->size() - 1), kind);
  }

  // --- raising ---

  Node *literalNode(const JsValue &v, uint32_t pos) {
    auto num = [&](double d) {
      Node *l = ast.make(NodeType::Literal, pos);
      l->op = uint8_t(LiteralKind::Number);
      l->num = d;
      return l;
    };
    auto unary = [&](StringRef op, Node *a) {
      Node *u = ast.make(NodeType::UnaryExpression, pos);
      u->str = op.str();
      u->flags |= kPrefix;
      u->a = a;
      return u;
    };
    auto binary = [&](StringRef op, Node *a, Node *b) {
      Node *x = ast.make(NodeType::BinaryExpression, pos);
      x->str = op.str();
      x->a = a;
      x->b = b;
      return x;
    };
    switch (v.kind) {
    case JsValue::Number:
      // NaN and the infinities as expressions no local can shadow
      if (std::isnan(v.number))
        return binary("/", num(0), num(0));
      if (std::isinf(v.number))
        return v.number > 0 ? binary("/", num(1), num(0)) : binary("/", unary("-", num(1)), num(0));
      if (v.number < 0 || (v.number == 0 && std::signbit(v.number)))
        return unary("-", num(-v.number));
      return num(v.number);
    case JsValue::String: {
      Node *l = ast.make(NodeType::Literal, pos);
      l->op = uint8_t(LiteralKind::String);
      l->ustr = v.string;
      return l;
    }
    case JsValue::Boolean: {
      Node *l = ast.make(NodeType::Literal, pos);
      l->op = uint8_t(LiteralKind::Boolean);
      l->num = v.boolean ? 1 : 0;
      l->str = v.boolean ? "true" : "false";
      return l;
    }
    case JsValue::Null: {
      Node *l = ast.make(NodeType::Literal, pos);
      l->op = uint8_t(LiteralKind::Null);
      l->str = "null";
      return l;
    }
    case JsValue::Undefined:
      return unary("void", num(0));
    }
    return nullptr;
  }

  Node *raise(Value v, uint32_t pos) {
    Operation *op = v.getDefiningOp();
    if (auto c = dyn_cast<jsir::ConstantOp>(op))
      return literalNode(*jsir::valueOf(c.getValue()), pos);
    if (auto l = dyn_cast<jsir::LeafOp>(op))
      return (*leaves)[size_t(l.getIndex())];
    Node *n = nullptr;
    if (auto u = dyn_cast<jsir::UnaryOp>(op)) {
      n = ast.make(NodeType::UnaryExpression, pos);
      n->str = u.getOp().str();
      n->flags |= kPrefix;
      n->a = raise(u.getOperand(), pos);
    } else if (auto b = dyn_cast<jsir::BinaryOp>(op)) {
      n = ast.make(NodeType::BinaryExpression, pos);
      n->str = b.getOp().str();
      n->a = raise(b.getLhs(), pos);
      n->b = raise(b.getRhs(), pos);
    } else if (auto l = dyn_cast<jsir::LogicalOp>(op)) {
      n = ast.make(NodeType::LogicalExpression, pos);
      n->str = l.getOp().str();
      n->a = raise(l.getLhs(), pos);
      n->b = raise(l.getRhs(), pos);
    } else if (auto c = dyn_cast<jsir::ConditionalOp>(op)) {
      n = ast.make(NodeType::ConditionalExpression, pos);
      n->a = raise(c.getTest(), pos);
      n->b = raise(c.getConsequent(), pos);
      n->c = raise(c.getAlternate(), pos);
    }
    n->end = pos;
    return n;
  }

  Node *foldTree(Node *root) {
    ++stats.expressions;
    std::vector<Node *> myLeaves;
    std::vector<Node *> *outerLeaves = leaves;
    leaves = &myLeaves;
    OpBuilder b(&ctx);
    b.setInsertionPointToEnd(module.getBody());
    Type t = jsir::ValueType::get(&ctx);
    auto fn = func::FuncOp::create(b, b.getUnknownLoc(), "expr", b.getFunctionType({}, {t}));
    Block *entry = fn.addEntryBlock();
    b.setInsertionPointToEnd(entry);
    Value result = lower(b, root);
    func::ReturnOp::create(b, b.getUnknownLoc(), result);
    if (irDump) {
      llvm::raw_string_ostream os(*irDump);
      fn.print(os);
      os << "\n";
    }
    // A fold removes an operator; deduplicated constants alone are no change.
    auto operators = [&] {
      unsigned n = 0;
      fn.walk([&](Operation *op) {
        n += isa<jsir::UnaryOp, jsir::BinaryOp, jsir::LogicalOp, jsir::ConditionalOp>(op) && !op->use_empty();
      });
      return n;
    };
    unsigned before = operators();
    (void)applyPatternsGreedily(fn, FrozenRewritePatternSet(), GreedyRewriteConfig());
    // ops left without uses (a dropped short-circuit operand) are not part
    // of the result
    Node *out = root;
    if (operators() < before) {
      Value ret = cast<func::ReturnOp>(entry->getTerminator()).getOperand(0);
      out = raise(ret, root->start);
      out->start = root->start;
      out->end = root->end;
      ++stats.folded;
    }
    fn->erase();
    leaves = outerLeaves;
    if (out == root)
      normalizeTree(root);
    return out;
  }

  /// The literals of an operator tree that was not folded (leaves were
  /// visited while lowering).
  void normalizeTree(Node *n) {
    if (n->is(NodeType::Literal)) {
      normalize(n);
      return;
    }
    if (!isOperator(n))
      return;
    for (Node *c : {n->a, n->b, n->c})
      if (c)
        normalizeTree(c);
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// String arrays (J3)
//===----------------------------------------------------------------------===//
//
// The machinery: a function holding an array of string literals; the
// functions that use only it, each other and built-ins the interpreter has
// (decoders, wrappers that shift the index); variables that are only copies
// of those (`const d = decoder`, never assigned again); and the rotation
// statement (an IIFE given the array function, using only the machinery).
// It is run in the interpreter; then every call of a decoder with constant
// arguments becomes the string it returns, and the machinery goes when
// nothing refers to it any more.

namespace {

struct Machinery {
  std::set<const Binding *> functions; // array function, decoders, wrappers
  std::map<const Binding *, const Binding *> aliases; // alias -> function
  std::map<const Binding *, const Node *> fnNode;      // the function node
  std::map<const Binding *, const Node *> statement;   // its top-level statement
  std::map<const Binding *, const Node *> declarator;  // for `var f = function`
  const Node *rotation = nullptr;
};

/// The scope `s` or one of its ancestors is `ancestor`.
bool within(const Scope *s, const Scope *ancestor) {
  for (; s; s = s->parent)
    if (s == ancestor)
      return true;
  return false;
}

/// Identifiers that are references or declarations inside [start, end).
template <typename F> void identifiersIn(const ScopeInfo &scopes, const Node *n, F fn) {
  auto &ids = scopes.identifiers;
  auto it = std::lower_bound(ids.begin(), ids.end(), n->start, [](const Node *x, uint32_t o) { return x->start < o; });
  for (; it != ids.end() && (*it)->start < n->end; ++it)
    fn(*it);
}

/// A constant expression: literals and operators over them (no names but
/// the global undefined).
bool isConstantExpression(const Node *n, const ScopeInfo &scopes) {
  switch (n->type) {
  case NodeType::Literal:
    return n->literalKind() != LiteralKind::RegExp && n->literalKind() != LiteralKind::BigInt;
  case NodeType::Identifier:
    return n->str == "undefined" && !scopes.bindingOf(n);
  case NodeType::UnaryExpression:
    return n->str != "delete" && isConstantExpression(n->a, scopes);
  case NodeType::BinaryExpression:
  case NodeType::LogicalExpression:
    return n->str != "in" && n->str != "instanceof" && isConstantExpression(n->a, scopes) &&
           isConstantExpression(n->b, scopes);
  case NodeType::ConditionalExpression:
    return isConstantExpression(n->a, scopes) && isConstantExpression(n->b, scopes) &&
           isConstantExpression(n->c, scopes);
  case NodeType::TemplateLiteral:
    return n->list2.empty();
  default:
    return false;
  }
}

class StringArrayDecoder {
public:
  StringArrayDecoder(AST &ast, DeobfuscateStats &stats) : ast(ast), stats(stats) {}

  void run() {
    auto scopes = analyzeScopes(ast);
    Machinery m;
    if (!find(*scopes, m))
      return;
    Interpreter interp(ast, *scopes);
    // define the functions in source order, then rotate
    std::vector<std::pair<uint32_t, const Binding *>> order;
    for (const Binding *b : m.functions)
      order.push_back({m.fnNode[b]->start, b});
    std::sort(order.begin(), order.end());
    for (auto &[pos, b] : order) {
      llvm::Error e = m.declarator.count(b) ? interp.defineDeclarator(m.declarator[b]) : interp.run(m.fnNode[b]);
      if (e) {
        stats.decodeNote = "defining " + b->name + ": " + llvm::toString(std::move(e));
        return;
      }
    }
    if (m.rotation)
      if (llvm::Error e = interp.run(m.rotation)) {
        stats.decodeNote = "running the rotation: " + llvm::toString(std::move(e));
        return;
      }
    // Replace the calls (outside the machinery itself).
    std::vector<const Node *> skip;
    for (const Binding *b : m.functions)
      skip.push_back(m.fnNode[b]);
    if (m.rotation)
      skip.push_back(m.rotation);
    auto inMachinery = [&](const Node *n) {
      for (const Node *x : skip)
        if (n->start >= x->start && n->end <= x->end)
          return true;
      return false;
    };
    std::function<void(Node *&)> visit = [&](Node *&n) {
      if (!n || inMachinery(n))
        return;
      forEachChildSlot(n, visit);
      if (!n->is(NodeType::CallExpression) || !n->a->is(NodeType::Identifier))
        return;
      const Binding *b = scopes->bindingOf(n->a);
      if (!b)
        return;
      if (auto it = m.aliases.find(b); it != m.aliases.end())
        b = it->second;
      if (!m.functions.count(b))
        return;
      std::vector<JsValue> args;
      for (const Node *a : n->list) {
        if (!isConstantExpression(a, *scopes))
          return;
        auto v = interp.evaluate(a);
        if (!v) {
          llvm::consumeError(v.takeError());
          return;
        }
        args.push_back(*v);
      }
      auto r = interp.call(b, args);
      if (!r) {
        std::string why = llvm::toString(r.takeError());
        if (getenv("KRAFTWERK_JS_DEBUG"))
          llvm::errs() << "decode " << b->name << " at " << ast.lineColumn(n->start).first << ": " << why << "\n";
        return;
      }
      if (r->kind != JsValue::String && r->kind != JsValue::Number)
        return;
      Node *lit = ast.make(NodeType::Literal, n->start);
      lit->end = n->end;
      if (r->kind == JsValue::String) {
        lit->op = uint8_t(LiteralKind::String);
        lit->ustr = r->string;
      } else {
        if (!(r->number >= 0) || std::isinf(r->number))
          return;
        lit->op = uint8_t(LiteralKind::Number);
        lit->num = r->number;
      }
      n = lit;
      ++stats.decoded;
    };
    runWithLargeStack([&] {
      for (Node *&s : ast.root->list)
        visit(s);
    });
    removeMachinery(m);
  }

private:
  AST &ast;
  DeobfuscateStats &stats;

  static void forEachChildSlot(Node *n, const std::function<void(Node *&)> &fn) {
    for (Node **c : {&n->a, &n->b, &n->c, &n->d})
      if (*c)
        fn(*c);
    for (Node *&c : n->list)
      if (c)
        fn(c);
    for (Node *&c : n->list2)
      if (c)
        fn(c);
  }

  bool find(const ScopeInfo &scopes, Machinery &m) {
    // functions anywhere: declarations, and variables initialised with a
    // function and never assigned again
    // where each binding is assigned (a function may redefine itself in
    // its own body: the string-array function does)
    std::map<const Binding *, std::vector<const Node *>> writes;
    std::function<void(const Node *)> findWrites = [&](const Node *n) {
      if (!n)
        return;
      if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
        if (const Binding *b = scopes.bindingOf(n->a))
          writes[b].push_back(n);
      forEachChild(n, [&](Node *c) { findWrites(c); });
    };
    runWithLargeStack([&] { findWrites(ast.root); });
    auto writtenOutside = [&](const Binding *b, const Node *fn) {
      auto it = writes.find(b);
      if (it == writes.end())
        return false;
      return llvm::any_of(it->second, [&](const Node *w) { return w->start < fn->start || w->end > fn->end; });
    };
    std::map<const Binding *, const Node *> candidates;
    std::function<void(const Node *, const Node *)> findFns = [&](const Node *n, const Node *stmt) {
      if (!n)
        return;
      if (n->is(NodeType::FunctionDeclaration) && n->a) {
        if (const Binding *b = scopes.bindingOf(n->a); b && !writtenOutside(b, n) && b->decls.size() == 1) {
          candidates[b] = n;
          m.fnNode[b] = n;
          m.statement[b] = n;
        }
      } else if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b &&
                 (n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression))) {
        if (const Binding *b = scopes.bindingOf(n->a); b && !writtenOutside(b, n->b) && b->decls.size() == 1) {
          candidates[b] = n->b;
          m.fnNode[b] = n->b;
          m.statement[b] = stmt;
          m.declarator[b] = n;
        }
      }
      forEachChild(n, [&](Node *c) {
        findFns(c, c->is(NodeType::VariableDeclaration) ? c : stmt);
      });
    };
    runWithLargeStack([&] { findFns(ast.root, nullptr); });
    // the function's scope (to tell its own names from free ones)
    std::map<const Node *, const Scope *> fnScope;
    for (const Scope &sc : scopes.scopes)
      if (sc.kind == Scope::Function && sc.node)
        fnScope[sc.node] = &sc;
    auto freeRefs = [&](const Node *fn, std::set<const Binding *> &bindings, std::set<std::string> &globals) {
      const Scope *own = fnScope.count(fn) ? fnScope[fn] : nullptr;
      identifiersIn(scopes, fn, [&](const Node *id) {
        const Binding *b = scopes.bindingOf(id);
        if (!b) {
          globals.insert(id->str);
          return;
        }
        if (own && within(b->scope, own))
          return;
        if (b->kind == Binding::FunctionName && b->scope->node == fn)
          return;
        bindings.insert(b);
      });
    };
    auto builtinsOnly = [](const std::set<std::string> &gs) {
      return llvm::all_of(gs, [](const std::string &g) { return Interpreter::isBuiltinGlobal(g); });
    };
    // the array function: an array literal of five or more strings
    auto hasStringArray = [&](const Node *fn) {
      bool found = false;
      std::function<void(const Node *)> walk = [&](const Node *n) {
        if (found || !n)
          return;
        if (n->is(NodeType::ArrayExpression) && n->list.size() >= 5 &&
            llvm::all_of(n->list, [](const Node *e) {
              return e && e->is(NodeType::Literal) && e->literalKind() == LiteralKind::String;
            })) {
          found = true;
          return;
        }
        forEachChild(n, [&](Node *c) { walk(c); });
      };
      walk(fn);
      return found;
    };
    std::set<const Binding *> arrays;
    for (auto &[b, fn] : candidates)
      if (hasStringArray(fn)) {
        std::set<const Binding *> bs;
        std::set<std::string> gs;
        freeRefs(fn, bs, gs);
        bs.erase(b);
        if (bs.empty() && builtinsOnly(gs))
          arrays.insert(b);
      }
    if (arrays.empty()) {
      stats.decodeNote = "no string array found";
      return false;
    }
    m.functions = arrays;
    // decoders: use an array function directly, and only the machinery and
    // built-ins
    for (auto &[b, fn] : candidates) {
      if (m.functions.count(b))
        continue;
      std::set<const Binding *> bs;
      std::set<std::string> gs;
      freeRefs(fn, bs, gs);
      bs.erase(b);
      bool usesArray = llvm::any_of(bs, [&](const Binding *x) { return arrays.count(x) > 0; });
      bool only = llvm::all_of(bs, [&](const Binding *x) { return arrays.count(x) > 0; }) && builtinsOnly(gs);
      if (usesArray && only)
        m.functions.insert(b);
    }
    // wrappers: `return D(...)` with arguments made of the parameters and
    // constants only
    std::function<bool(const Node *, const std::set<const Binding *> &)> paramExpr =
        [&](const Node *e, const std::set<const Binding *> &params) -> bool {
      if (e->is(NodeType::Identifier)) {
        const Binding *b = scopes.bindingOf(e);
        return b ? params.count(b) > 0 : e->str == "undefined";
      }
      if (e->is(NodeType::Literal))
        return e->literalKind() != LiteralKind::RegExp;
      if (e->is(NodeType::UnaryExpression) && e->str != "delete")
        return paramExpr(e->a, params);
      if (e->is(NodeType::BinaryExpression) && e->str != "in" && e->str != "instanceof")
        return paramExpr(e->a, params) && paramExpr(e->b, params);
      return false;
    };
    for (bool grew = true; grew;) {
      grew = false;
      for (auto &[b, fn] : candidates) {
        if (m.functions.count(b))
          continue;
        const Node *body = fn->d;
        const Node *ret = nullptr;
        if (fn->has(kExpression))
          ret = body;
        else if (body->list.size() == 1 && body->list[0]->is(NodeType::ReturnStatement))
          ret = body->list[0]->a;
        if (!ret || !ret->is(NodeType::CallExpression) || !ret->a->is(NodeType::Identifier))
          continue;
        const Binding *callee = scopes.bindingOf(ret->a);
        if (!callee || !m.functions.count(callee))
          continue;
        std::set<const Binding *> params;
        for (const Node *p : fn->list) {
          if (!p->is(NodeType::Identifier)) {
            params.clear();
            break;
          }
          params.insert(scopes.bindingOf(p));
        }
        if (params.size() != fn->list.size())
          continue;
        if (llvm::all_of(ret->list, [&](const Node *a) { return paramExpr(a, params); })) {
          m.functions.insert(b);
          grew = true;
        }
      }
    }
    // only what is needed: drop candidate entries that are not machinery
    for (auto it = m.fnNode.begin(); it != m.fnNode.end();)
      it = m.functions.count(it->first) ? std::next(it) : m.fnNode.erase(it);
    stats.decoders = unsigned(m.functions.size());
    // aliases: `const d = decoder` never written again
    std::map<const Binding *, const Node *> declInit;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b &&
          n->b->is(NodeType::Identifier))
        if (const Binding *b = scopes.bindingOf(n->a))
          declInit[b] = n;
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    runWithLargeStack([&] { walk(ast.root); });
    for (bool grew = true; grew;) {
      grew = false;
      for (auto &[b, d] : declInit) {
        if (m.aliases.count(b) || writes.count(b) || b->decls.size() != 1)
          continue;
        const Binding *target = scopes.bindingOf(d->b);
        if (!target)
          continue;
        if (auto it = m.aliases.find(target); it != m.aliases.end())
          target = it->second;
        if (m.functions.count(target)) {
          m.aliases[b] = target;
          grew = true;
        }
      }
    }
    // the rotation: an IIFE given the array function
    for (const Node *s : ast.root->list) {
      if (!s->is(NodeType::ExpressionStatement) || !s->a->is(NodeType::CallExpression))
        continue;
      const Node *call = s->a;
      if (!call->a->is(NodeType::FunctionExpression) && !call->a->is(NodeType::ArrowFunctionExpression))
        continue;
      bool givenArray = false;
      for (const Node *a : call->list)
        if (a->is(NodeType::Identifier))
          if (const Binding *b = scopes.bindingOf(a); b && m.functions.count(b) && hasStringArray(m.fnNode[b]))
            givenArray = true;
      if (!givenArray)
        continue;
      std::set<const Binding *> bs;
      std::set<std::string> gs;
      freeRefs(call->a, bs, gs);
      bool only = llvm::all_of(bs, [&](const Binding *x) { return m.functions.count(x) > 0; }) &&
                  llvm::all_of(gs, [](const std::string &g) { return Interpreter::isBuiltinGlobal(g); });
      for (const Node *a : call->list)
        only &= isConstantExpression(a, scopes) ||
                (a->is(NodeType::Identifier) && scopes.bindingOf(a) && m.functions.count(scopes.bindingOf(a)));
      if (only) {
        m.rotation = s;
        break;
      }
    }
    return true;
  }

  /// When nothing outside the machinery refers to it any more: the
  /// functions, the rotation and the aliases go.
  void removeMachinery(const Machinery &m) {
    auto scopes = analyzeScopes(ast);
    // the same bindings in the new analysis, by declaration position
    std::set<uint32_t> fnDecls, aliasDecls;
    for (const Binding *b : m.functions)
      if (!b->decls.empty())
        fnDecls.insert(b->decls.front()->start);
    for (auto &[a, t] : m.aliases)
      if (!a->decls.empty())
        aliasDecls.insert(a->decls.front()->start);
    std::vector<std::pair<uint32_t, uint32_t>> machineryRanges;
    for (const Binding *b : m.functions)
      machineryRanges.push_back({m.fnNode.at(b)->start, m.fnNode.at(b)->end});
    if (m.rotation)
      machineryRanges.push_back({m.rotation->start, m.rotation->end});
    auto insideMachinery = [&](const Node *id) {
      for (auto [s, e] : machineryRanges)
        if (id->start >= s && id->end <= e)
          return true;
      return false;
    };
    bool allUnused = true;
    std::set<const Binding *> deadAliases;
    std::map<const Binding *, std::pair<size_t, size_t>> aliasUses; // outside, all
    // First the aliases: uses outside the machinery. The declarations of
    // aliases nobody outside uses are not uses of what they copy.
    std::vector<const Binding *> fns;
    for (const Binding &b : scopes->allBindings()) {
      if (b.decls.empty())
        continue;
      uint32_t d = b.decls.front()->start;
      if (fnDecls.count(d))
        fns.push_back(&b);
      if (!aliasDecls.count(d))
        continue;
      size_t outside = 0;
      for (const Node *r : b.refs)
        outside += !insideMachinery(r);
      aliasUses[&b] = {outside, b.refs.size()};
    }
    // alias declarators by binding
    std::map<const Binding *, std::pair<uint32_t, uint32_t>> aliasDeclRange;
    std::function<void(const Node *)> findDecls = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier))
        if (const Binding *b = scopes->bindingOf(n->a); b && aliasUses.count(b))
          aliasDeclRange[b] = {n->start, n->end};
      forEachChild(n, [&](Node *c) { findDecls(c); });
    };
    runWithLargeStack([&] { findDecls(ast.root); });
    // Idle aliases, to a fixpoint: every use outside the machinery is in
    // the declaration of another idle alias (an alias of an alias).
    std::set<const Binding *> idle;
    std::vector<std::pair<uint32_t, uint32_t>> idleAliasDecls;
    auto inIdleDecl = [&](const Node *r) {
      return llvm::any_of(idleAliasDecls, [&](auto range) { return r->start >= range.first && r->end <= range.second; });
    };
    for (bool grew = true; grew;) {
      grew = false;
      for (auto &[a, uses] : aliasUses) {
        if (idle.count(a))
          continue;
        bool allIdle = llvm::all_of(a->refs, [&](const Node *r) { return insideMachinery(r) || inIdleDecl(r); });
        if (allIdle) {
          idle.insert(a);
          if (aliasDeclRange.count(a))
            idleAliasDecls.push_back(aliasDeclRange[a]);
          grew = true;
        }
      }
    }
    for (const Binding *b : fns) {
      size_t outside = 0;
      for (const Node *r : b->refs) {
        bool idle = llvm::any_of(idleAliasDecls, [&](auto range) { return r->start >= range.first && r->end <= range.second; });
        if (!insideMachinery(r) && !idle) {
          ++outside;
          if (getenv("KRAFTWERK_JS_DEBUG"))
            llvm::errs() << "machinery kept: " << b->name << " used at line " << ast.lineColumn(r->start).first << "\n";
        }
      }
      if (outside)
        allUnused = false;
    }
    // An alias goes when nothing refers to it, or nothing outside the
    // machinery does and the machinery goes too.
    for (auto &[a, uses] : aliasUses)
      if (uses.second == 0 || (allUnused && idle.count(a)))
        deadAliases.insert(a);
    // aliases whose only uses were other dead aliases go too (outside > 0
    // counted alias declarations' inits: recount without them)
    std::set<const Node *> removeDecls, removeStmts;
    for (const Binding *a : deadAliases)
      for (const Node *d : a->decls)
        removeDecls.insert(d);
    if (allUnused) {
      for (const Binding *b : m.functions) {
        if (m.declarator.count(b))
          removeDecls.insert(m.declarator.at(b)->a);
        else
          removeStmts.insert(m.statement.at(b));
      }
      if (m.rotation)
        removeStmts.insert(m.rotation);
      stats.machineryRemoved = true;
    }
    // Remove: declarators whose id is in removeDecls; statements in
    // removeStmts; declarations left empty (in statement lists).
    std::function<void(Node *)> prune = [&](Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::VariableDeclaration))
        llvm::erase_if(n->list, [&](Node *d) { return removeDecls.count(d->a) > 0; });
      auto pruneList = [&](std::vector<Node *> &list) {
        llvm::erase_if(list, [&](Node *s) {
          return s && (removeStmts.count(s) || (s->is(NodeType::VariableDeclaration) && s->list.empty() &&
                                                 !s->str.empty()));
        });
      };
      forEachChild(n, [&](Node *c) { prune(c); });
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock))
        pruneList(n->list);
    };
    runWithLargeStack([&] { prune(ast.root); });
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Proxy objects and flattening (J3)
//===----------------------------------------------------------------------===//

namespace {

void forEachSlot(Node *n, const std::function<void(Node *&)> &fn) {
  for (Node **c : {&n->a, &n->b, &n->c, &n->d})
    if (*c)
      fn(*c);
  for (Node *&c : n->list)
    if (c)
      fn(c);
  for (Node *&c : n->list2)
    if (c)
      fn(c);
}

/// A string key of a non-computed property or a computed string literal.
std::optional<std::string> propertyName(const Node *key, bool computed) {
  if (!computed && key->is(NodeType::Identifier))
    return key->str;
  if (key->is(NodeType::Literal) && key->literalKind() == LiteralKind::String)
    return toUTF8(key->ustr);
  return std::nullopt;
}

/// An expression whose evaluation has no side effects and cannot throw.
bool harmless(const Node *n, const ScopeInfo &scopes) {
  if (n->is(NodeType::Literal))
    return true;
  if (n->is(NodeType::Identifier))
    return scopes.bindingOf(n) != nullptr || n->str == "undefined"; // a global could throw
  if (n->is(NodeType::ThisExpression))
    return true;
  return false;
}

/// Inlines proxy objects: `const P = {k: 'str', f: function (a, b) { return
/// a + b; }, g: function (a, b) { return a(b); }}` used only as P.k and
/// P.f(x, y) (never written, never passed on). P.k becomes the literal,
/// P.f(x, y) becomes x + y; P.g(x, y) becomes x(y) ((0, o.m)(y) when the
/// callee is a member access, so `this` stays undefined). A logical
/// operator is inlined only when its second operand is harmless (the call
/// evaluated it unconditionally).
class ProxyInliner {
public:
  ProxyInliner(AST &ast, DeobfuscateStats &stats) : ast(ast), stats(stats) {}

  bool run() {
    auto scopes = analyzeScopes(ast);
    // the candidates: declarators `P = {...}` of a binding never written
    std::map<const Binding *, Node *> objects; // binding -> ObjectExpression
    std::map<const Binding *, Node *> declarators;
    std::set<const Binding *> written;
    std::function<void(Node *)> collect = [&](Node *n) {
      if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
        if (const Binding *b = scopes->bindingOf(n->a))
          written.insert(b);
      if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b &&
          n->b->is(NodeType::ObjectExpression))
        if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1) {
          objects[b] = n->b;
          declarators[b] = n;
        }
      forEachChild(n, [&](Node *c) { collect(c); });
    };
    runWithLargeStack([&] { collect(ast.root); });
    // each property: a literal or a proxy function
    std::map<const Binding *, std::map<std::string, Prop>> proxies;
    for (auto &[b, obj] : objects) {
      if (written.count(b))
        continue;
      std::map<std::string, Prop> props;
      bool ok = !obj->list.empty();
      for (const Node *p : obj->list) {
        if (!p->is(NodeType::Property) || p->str != "init" || p->has(kMethod) || p->has(kShorthand)) {
          ok = false;
          break;
        }
        auto name = propertyName(p->a, p->has(kComputed));
        if (!name || props.count(*name)) {
          ok = false;
          break;
        }
        auto prop = classify(p->b, *scopes);
        if (!prop) {
          ok = false;
          break;
        }
        props[*name] = *prop;
      }
      // An obfuscator's proxy object: a proxy function in it, or keys that
      // are random five-letter names (lIYSe). A plain object of constants
      // (const Prec = {lowest: 4}) is the program's own: it stays.
      bool hasFunction = llvm::any_of(props, [](auto &kv) { return kv.second.kind != Prop::Literal; });
      bool randomKeys = llvm::all_of(props, [](auto &kv) {
        const std::string &k = kv.first;
        bool upper = false, lower = false;
        for (char c : k) {
          upper |= std::isupper((unsigned char)c) != 0;
          lower |= std::islower((unsigned char)c) != 0;
        }
        return k.size() == 5 && upper && lower &&
               llvm::all_of(k, [](char c) { return std::isalpha((unsigned char)c) != 0; });
      });
      if (ok && (hasFunction || randomKeys))
        proxies[b] = std::move(props);
    }
    if (proxies.empty())
      return false;
    // every use must be P.k (or P.k(...)) read: else P stays as it is
    std::map<const Binding *, unsigned> uses, rewritable;
    std::set<const Node *> memberUses; // the P.k member expressions
    std::function<void(Node *, Node *)> scan = [&](Node *n, Node *parent) {
      if (n->is(NodeType::Identifier))
        if (const Binding *b = scopes->bindingOf(n); b && proxies.count(b) && !b->decls.empty() &&
                                                     b->decls.front() != n) {
          ++uses[b];
          bool member = parent && parent->is(NodeType::MemberExpression) && parent->a == n &&
                        propertyName(parent->b, parent->has(kComputed));
          if (member)
            memberUses.insert(parent);
          else
            rewritable[b] += 1000000; // used otherwise: never inline
        }
      forEachChild(n, [&](Node *c) { scan(c, n); });
    };
    runWithLargeStack([&] { scan(ast.root, nullptr); });
    // assignments to P.k or P.k++ make P not a proxy
    std::function<void(Node *)> targets = [&](Node *n) {
      auto mark = [&](const Node *t) {
        if (t && t->is(NodeType::MemberExpression) && memberUses.count(t))
          if (const Binding *b = scopes->bindingOf(t->a))
            rewritable[b] += 1000000;
      };
      if (n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression))
        mark(n->a);
      if (n->is(NodeType::UnaryExpression) && n->str == "delete")
        mark(n->a);
      forEachChild(n, [&](Node *c) { targets(c); });
    };
    runWithLargeStack([&] { targets(ast.root); });
    bool changed = false;
    std::map<const Binding *, unsigned> inlined;
    std::function<void(Node *&)> rewrite = [&](Node *&n) {
      forEachSlot(n, rewrite);
      // P.k(args)
      if (n->is(NodeType::CallExpression) && n->a->is(NodeType::MemberExpression) && memberUses.count(n->a)) {
        const Binding *b = scopes->bindingOf(n->a->a);
        if (!b || rewritable[b] >= 1000000)
          return;
        const Prop *p = lookup(proxies[b], n->a);
        if (!p || p->kind == Prop::Literal || n->list.size() != p->params ||
            llvm::any_of(n->list, [](const Node *a) { return a->is(NodeType::SpreadElement); }))
          return;
        Node *r = nullptr;
        if (p->kind == Prop::Binary || p->kind == Prop::Logical) {
          if (p->kind == Prop::Logical && !harmless(n->list[1], *scopes))
            return;
          r = ast.make(p->kind == Prop::Binary ? NodeType::BinaryExpression : NodeType::LogicalExpression, n->start);
          r->str = p->op;
          r->a = n->list[0];
          r->b = n->list[1];
        } else {
          r = ast.make(NodeType::CallExpression, n->start);
          Node *callee = n->list[0];
          if (callee->is(NodeType::MemberExpression) || callee->is(NodeType::ChainExpression)) {
            Node *seq = ast.make(NodeType::SequenceExpression, callee->start);
            Node *zero = ast.make(NodeType::Literal, callee->start);
            zero->op = uint8_t(LiteralKind::Number);
            zero->num = 0;
            seq->list = {zero, callee};
            callee = seq;
          }
          r->a = callee;
          r->list.assign(n->list.begin() + 1, n->list.end());
        }
        r->end = n->end;
        n = r;
        ++inlined[b];
        ++stats.proxyUses;
        changed = true;
        return;
      }
      // P.k with a literal value
      if (n->is(NodeType::MemberExpression) && memberUses.count(n)) {
        const Binding *b = scopes->bindingOf(n->a);
        if (!b || rewritable[b] >= 1000000)
          return;
        const Prop *p = lookup(proxies[b], n);
        if (!p || p->kind != Prop::Literal)
          return;
        Node *lit = ast.make(NodeType::Literal, n->start);
        *lit = *p->value;
        lit->start = n->start;
        lit->end = n->end;
        n = lit;
        ++inlined[b];
        ++stats.proxyUses;
        changed = true;
      }
    };
    runWithLargeStack([&] {
      for (Node *&s : ast.root->list)
        rewrite(s);
    });
    // objects with every use inlined go
    std::set<const Node *> dead;
    for (auto &[b, n] : inlined)
      if (n == uses[b] && rewritable[b] < 1000000)
        dead.insert(declarators[b]);
    if (!dead.empty()) {
      stats.proxyObjects += unsigned(dead.size());
      removeDeclarators(dead);
    }
    return changed;
  }

private:
  AST &ast;
  DeobfuscateStats &stats;

  struct Prop {
    const Node *value;
    enum Kind { Literal, Binary, Logical, Call } kind;
    std::string op;
    size_t params = 0;
  };

  template <typename Map> static const typename Map::mapped_type *lookup(const Map &props, const Node *member) {
    auto name = propertyName(member->b, member->has(kComputed));
    if (!name)
      return nullptr;
    auto it = props.find(*name);
    return it == props.end() ? nullptr : &it->second;
  }

  /// A literal, or function (a, b) { return a OP b; } / { return a(b, ...); }
  /// using only its parameters, each once and in order.
  std::optional<Prop> classify(const Node *v, const ScopeInfo &scopes) {
    if (v->is(NodeType::Literal) && v->literalKind() != LiteralKind::RegExp)
      return Prop{v, Prop::Literal, "", 0};
    if (!v->is(NodeType::FunctionExpression) && !v->is(NodeType::ArrowFunctionExpression))
      return std::nullopt;
    if (v->has(kAsync) || v->has(kGenerator))
      return std::nullopt;
    std::vector<const Binding *> params;
    for (const Node *p : v->list) {
      if (!p->is(NodeType::Identifier))
        return std::nullopt;
      params.push_back(scopes.bindingOf(p));
    }
    const Node *e = nullptr;
    if (v->has(kExpression))
      e = v->d;
    else if (v->d->list.size() == 1 && v->d->list[0]->is(NodeType::ReturnStatement))
      e = v->d->list[0]->a;
    if (!e)
      return std::nullopt;
    auto isParam = [&](const Node *x, size_t i) {
      return x->is(NodeType::Identifier) && i < params.size() && scopes.bindingOf(x) == params[i];
    };
    if ((e->is(NodeType::BinaryExpression) || e->is(NodeType::LogicalExpression)) && params.size() == 2 &&
        isParam(e->a, 0) && isParam(e->b, 1))
      return Prop{v, e->is(NodeType::BinaryExpression) ? Prop::Binary : Prop::Logical, e->str, 2};
    if (e->is(NodeType::CallExpression) && !e->has(kOptional) && !params.empty() && isParam(e->a, 0) &&
        e->list.size() == params.size() - 1) {
      for (size_t i = 0; i < e->list.size(); ++i)
        if (!isParam(e->list[i], i + 1))
          return std::nullopt;
      return Prop{v, Prop::Call, "", params.size()};
    }
    return std::nullopt;
  }

  void removeDeclarators(const std::set<const Node *> &dead) {
    std::function<void(Node *)> prune = [&](Node *n) {
      if (n->is(NodeType::VariableDeclaration))
        llvm::erase_if(n->list, [&](Node *d) { return dead.count(d) > 0; });
      forEachChild(n, [&](Node *c) { prune(c); });
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock))
        llvm::erase_if(n->list, [](Node *s) { return s && s->is(NodeType::VariableDeclaration) && s->list.empty(); });
    };
    runWithLargeStack([&] { prune(ast.root); });
  }
};

} // namespace

namespace {

/// Undoes switch-dispatch flattening:
///   const ORDER = '2|0|1'.split('|'); let IDX = 0;
///   while (true) { switch (ORDER[IDX++]) { case '0': A; continue; ... } break; }
/// becomes the case bodies in the order the string gives (up to the first
/// return or throw), when ORDER and IDX are used only there, every case
/// ends in continue / return / throw, nothing else breaks out of a case,
/// and the declarations moved out of the switch clash with nothing.
class Unflattener {
public:
  Unflattener(AST &ast, DeobfuscateStats &stats) : ast(ast), stats(stats) {}

  bool run() {
    scopes = analyzeScopes(ast);
    changed = false;
    runWithLargeStack([&] { visit(ast.root); });
    if (!deadDecls.empty())
      prune();
    return changed;
  }

private:
  AST &ast;
  DeobfuscateStats &stats;
  std::unique_ptr<ScopeInfo> scopes;
  bool changed = false;
  std::set<const Node *> deadDecls;

  void visit(Node *n) {
    forEachChild(n, [&](Node *c) { visit(c); });
    if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
        n->is(NodeType::StaticBlock))
      for (size_t i = 0; i < n->list.size(); ++i)
        if (auto seq = unflatten(n, n->list[i])) {
          n->list.erase(n->list.begin() + long(i));
          n->list.insert(n->list.begin() + long(i), seq->begin(), seq->end());
          i += seq->size() - 1;
          ++stats.unflattened;
          changed = true;
        }
  }

  /// The declarator of a binding (its only declaration).
  const Node *declaratorOf(const Binding *b) {
    if (b->decls.size() != 1)
      return nullptr;
    const Node *id = b->decls.front();
    const Node *found = nullptr;
    std::function<void(const Node *)> walk = [&](const Node *x) {
      if (found)
        return;
      if (x->is(NodeType::VariableDeclarator) && x->a == id) {
        found = x;
        return;
      }
      forEachChild(x, [&](Node *c) { walk(c); });
    };
    walk(ast.root);
    return found;
  }

  /// break/continue in a case body that leave the case (not inside a
  /// nested loop, switch or function), other than the trailing continue.
  static bool escapes(const Node *n, bool inLoop, bool inSwitch, std::set<std::string> &labels) {
    switch (n->type) {
    case NodeType::FunctionDeclaration:
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression:
    case NodeType::ClassDeclaration:
    case NodeType::ClassExpression:
      return false;
    case NodeType::BreakStatement:
      if (n->a)
        return !labels.count(n->a->str);
      return !inLoop && !inSwitch;
    case NodeType::ContinueStatement:
      if (n->a)
        return !labels.count(n->a->str);
      return !inLoop;
    case NodeType::LabeledStatement: {
      labels.insert(n->a->str);
      bool r = escapes(n->d, inLoop, inSwitch, labels);
      labels.erase(n->a->str);
      return r;
    }
    case NodeType::ForStatement:
    case NodeType::ForInStatement:
    case NodeType::ForOfStatement:
    case NodeType::WhileStatement:
    case NodeType::DoWhileStatement: {
      bool r = false;
      forEachChild(n, [&](Node *c) { r |= escapes(c, true, inSwitch, labels); });
      return r;
    }
    case NodeType::SwitchStatement: {
      bool r = false;
      forEachChild(n, [&](Node *c) { r |= escapes(c, inLoop, true, labels); });
      return r;
    }
    default: {
      bool r = false;
      forEachChild(n, [&](Node *c) { r |= escapes(c, inLoop, inSwitch, labels); });
      return r;
    }
    }
  }

  std::optional<std::vector<Node *>> unflatten(Node *block, Node *loop) {
    // while (true) / for (;;) { switch (ORDER[IDX++]) {...} break; }
    const Node *body = nullptr;
    if (loop->is(NodeType::WhileStatement) && loop->a->is(NodeType::Literal) &&
        loop->a->literalKind() == LiteralKind::Boolean && loop->a->num != 0)
      body = loop->d;
    else if (loop->is(NodeType::ForStatement) && !loop->a && !loop->b && !loop->c)
      body = loop->d;
    if (!body || !body->is(NodeType::BlockStatement) || body->list.size() != 2 ||
        !body->list[0]->is(NodeType::SwitchStatement) || !body->list[1]->is(NodeType::BreakStatement) ||
        body->list[1]->a)
      return std::nullopt;
    const Node *sw = body->list[0];
    const Node *disc = sw->a;
    if (!disc->is(NodeType::MemberExpression) || !disc->has(kComputed) || !disc->a->is(NodeType::Identifier) ||
        !disc->b->is(NodeType::UpdateExpression) || disc->b->str != "++" || disc->b->has(kPrefix) ||
        !disc->b->a->is(NodeType::Identifier))
      return std::nullopt;
    const Binding *order = scopes->bindingOf(disc->a), *idx = scopes->bindingOf(disc->b->a);
    if (!order || !idx || order->refs.size() != 1 || idx->refs.size() != 1)
      return std::nullopt;
    const Node *od = declaratorOf(order), *id = declaratorOf(idx);
    if (!od || !id || !od->b || !id->b)
      return std::nullopt;
    // IDX = 0; ORDER = 'a|b'.split('|')
    if (!id->b->is(NodeType::Literal) || id->b->literalKind() != LiteralKind::Number || id->b->num != 0)
      return std::nullopt;
    const Node *split = od->b;
    if (!split->is(NodeType::CallExpression) || !split->a->is(NodeType::MemberExpression) ||
        split->list.size() != 1 || !split->list[0]->is(NodeType::Literal) ||
        split->list[0]->literalKind() != LiteralKind::String || split->list[0]->ustr.empty())
      return std::nullopt;
    const Node *callee = split->a;
    auto method = propertyName(callee->b, callee->has(kComputed));
    if (!method || *method != "split" || !callee->a->is(NodeType::Literal) ||
        callee->a->literalKind() != LiteralKind::String)
      return std::nullopt;
    std::u16string orderStr = callee->a->ustr, sep = split->list[0]->ustr;
    std::vector<std::u16string> keys;
    for (size_t pos = 0;;) {
      size_t p = orderStr.find(sep, pos);
      keys.push_back(orderStr.substr(pos, p == std::u16string::npos ? std::u16string::npos : p - pos));
      if (p == std::u16string::npos)
        break;
      pos = p + sep.size();
    }
    // the cases: unique string tests, each ending in continue/return/throw
    std::map<std::u16string, const Node *> cases;
    for (const Node *c : sw->list) {
      if (!c->a || !c->a->is(NodeType::Literal) || c->a->literalKind() != LiteralKind::String ||
          cases.count(c->a->ustr) || c->list.empty())
        return std::nullopt;
      const Node *last = c->list.back();
      bool cont = last->is(NodeType::ContinueStatement) && !last->a;
      if (!cont && !last->is(NodeType::ReturnStatement) && !last->is(NodeType::ThrowStatement))
        return std::nullopt;
      std::set<std::string> labels;
      for (size_t k = 0; k + (cont ? 1 : 0) < c->list.size(); ++k) {
        const Node *st = c->list[k];
        if (escapes(st, false, false, labels) || st->is(NodeType::FunctionDeclaration) ||
            st->is(NodeType::ClassDeclaration))
          return std::nullopt;
      }
      cases[c->a->ustr] = c;
    }
    // declarations moved out of the switch must not meet a name of the
    // enclosing block
    const Scope *swScope = nullptr, *blockScope = nullptr;
    for (const Scope &sc : scopes->scopes) {
      if (sc.node == sw && sc.kind == Scope::Block)
        swScope = &sc;
      if (sc.node == block)
        blockScope = &sc;
    }
    if (!blockScope)
      for (const Scope &sc : scopes->scopes)
        if (sc.node && sc.node->is(NodeType::FunctionExpression) == false && sc.kind == Scope::Function &&
            sc.node->d == block)
          blockScope = &sc;
    if (swScope && !swScope->bindings.empty()) {
      if (!blockScope)
        return std::nullopt;
      for (const auto &[name, b] : swScope->bindings)
        if (blockScope->bindings.count(name))
          return std::nullopt;
    }
    // the sequence
    std::vector<Node *> out;
    std::set<std::u16string> seen;
    for (const std::u16string &k : keys) {
      auto it = cases.find(k);
      if (it == cases.end() || seen.count(k))
        return std::nullopt; // an unknown key, or a key twice (a real loop)
      seen.insert(k);
      const Node *c = it->second;
      bool cont = c->list.back()->is(NodeType::ContinueStatement);
      out.insert(out.end(), c->list.begin(), c->list.end() - (cont ? 1 : 0));
      if (!cont)
        break; // return / throw: the rest never runs
    }
    deadDecls.insert(od);
    deadDecls.insert(id);
    return out;
  }

  void prune() {
    std::function<void(Node *)> walk = [&](Node *n) {
      if (n->is(NodeType::VariableDeclaration))
        llvm::erase_if(n->list, [&](Node *d) { return deadDecls.count(d) > 0; });
      forEachChild(n, [&](Node *c) { walk(c); });
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock))
        llvm::erase_if(n->list, [](Node *s) { return s && s->is(NodeType::VariableDeclaration) && s->list.empty(); });
    };
    runWithLargeStack([&] { walk(ast.root); });
    deadDecls.clear();
  }
};

} // namespace

DeobfuscateStats kraftwerk::js::deobfuscate(AST &ast, const DeobfuscateOptions &opts, std::string *irDump) {
  DeobfuscateStats stats;
  if (opts.strings) // the interpreter recurses: on the large stack
    runWithLargeStack([&] { StringArrayDecoder(ast, stats).run(); });
  // Proxies feed the unflattener (the order string is a proxy property);
  // repeat while something changes.
  for (int round = 0; round < 8; ++round) {
    bool changed = false;
    if (opts.proxies)
      changed |= ProxyInliner(ast, stats).run();
    if (opts.unflatten) {
      // the loop test (!![]) and the order string need folding first
      if (opts.fold) {
        DeobfuscateStats scratch;
        DeobfuscateOptions foldOnly;
        foldOnly.normalizeLiterals = false;
        auto sc = analyzeScopes(ast);
        Folder f(ast, *sc, foldOnly, scratch, nullptr);
        runWithLargeStack([&] {
          for (Node *&s : ast.root->list)
            s = f.visit(s);
          Folder::spliceSynthetic(ast.root->list);
        });
        stats.deadBranches += scratch.deadBranches;
      }
      changed |= Unflattener(ast, stats).run();
    }
    if (!changed)
      break;
  }
  auto scopes = analyzeScopes(ast);
  Folder f(ast, *scopes, opts, stats, irDump);
  {
    size_t numbers = 0, hex = 0;
    std::function<void(const Node *)> count = [&](const Node *n) {
      if (n->is(NodeType::Literal) && n->literalKind() == LiteralKind::Number && !n->str.empty()) {
        ++numbers;
        hex += n->str.size() > 1 && n->str[0] == '0' && (n->str[1] | 0x20) == 'x';
      }
      forEachChild(n, [&](Node *c) { count(c); });
    };
    runWithLargeStack([&] { count(ast.root); });
    f.hexNumbers = numbers >= 10 && hex * 2 >= numbers;
  }
  runWithLargeStack([&] {
    for (Node *&s : ast.root->list)
      s = f.visit(s);
    Folder::spliceSynthetic(ast.root->list);
  });
  return stats;
}
