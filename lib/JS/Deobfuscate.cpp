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
#include "kraftwerk/JS/SSA.h"
#include "kraftwerk/JS/Scope.h"
#include "kraftwerk/JS/Semantics.h"
#include "kraftwerk/JS/VMDevirt.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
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

  /// Whether `n` is already the canonical syntax that `literalNode` emits for
  /// a non-literal primitive (-num, void 0, 0 / 0, 1 / 0, -1 / 0).
  static bool isCanonicalConstantForm(const Node *n) {
    auto isNum = [](const Node *x, double v) {
      return x && x->is(NodeType::Literal) && x->literalKind() == LiteralKind::Number && x->num == v;
    };
    if (n->is(NodeType::UnaryExpression)) {
      if (n->str == "-" && n->a && n->a->is(NodeType::Literal) && n->a->literalKind() == LiteralKind::Number &&
          n->a->num >= 0)
        return true;
      if (n->str == "void" && isNum(n->a, 0))
        return true;
    }
    if (n->is(NodeType::BinaryExpression) && n->str == "/" && isNum(n->b, 0)) {
      if (isNum(n->a, 0) || isNum(n->a, 1))
        return true;
      if (n->a && n->a->is(NodeType::UnaryExpression) && n->a->str == "-" && isNum(n->a->a, 1))
        return true;
    }
    return false;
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
      if (!(isa<jsir::ConstantOp>(ret.getDefiningOp()) && isCanonicalConstantForm(root))) {
        out = raise(ret, root->start);
        out->start = root->start;
        out->end = root->end;
        ++stats.folded;
      }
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
    // the candidates: declarators `P = {...}` of a binding never written,
    // plus `P = {}; P.k1 = ...; P.k2 = ...;` and aliases `const Q = P;`.
    std::map<const Binding *, Node *> objects; // binding -> ObjectExpression
    std::map<const Binding *, Node *> declarators;
    std::set<const Binding *> written;
    std::map<const Binding *, std::vector<std::pair<std::string, const Node *>>> assignedProps;
    std::map<const Binding *, std::set<const Node *>> initAssignNodes;
    std::map<const Binding *, std::set<const Node *>> initStmts;
    std::map<const Binding *, const Node *> aliasDecls; // alias -> VariableDeclarator
    std::map<const Binding *, const Binding *> aliasTarget;

    auto collectAssignExpr = [&](const Binding *b, Node *expr, std::vector<std::pair<std::string, const Node *>> &props,
                                 std::vector<const Node *> &assigns) -> bool {
      auto one = [&](Node *e) -> bool {
        if (!e->is(NodeType::AssignmentExpression) || e->str != "=" || !e->a->is(NodeType::MemberExpression))
          return false;
        const Node *m = e->a;
        if (!m->a->is(NodeType::Identifier) || scopes->bindingOf(m->a) != b)
          return false;
        auto name = propertyName(m->b, m->has(kComputed));
        if (!name)
          return false;
        // RHS must not reference b itself
        bool selfRef = false;
        identifiersIn(*scopes, e->b, [&](const Node *id) {
          if (scopes->bindingOf(id) == b)
            selfRef = true;
        });
        if (selfRef)
          return false;
        props.push_back({*name, e->b});
        assigns.push_back(e);
        return true;
      };
      if (expr->is(NodeType::SequenceExpression)) {
        for (Node *e : expr->list)
          if (!one(e))
            return false;
        return !expr->list.empty();
      }
      return one(expr);
    };

    std::function<void(Node *)> collect = [&](Node *n) {
      if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
        if (const Binding *b = scopes->bindingOf(n->a))
          written.insert(b);
      if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b) {
        if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1) {
          if (n->b->is(NodeType::ObjectExpression)) {
            objects[b] = n->b;
            declarators[b] = n;
          } else if (n->b->is(NodeType::Identifier)) {
            if (const Binding *t = scopes->bindingOf(n->b)) {
              aliasDecls[b] = n;
              aliasTarget[b] = t;
            }
          }
        }
      }
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock)) {
        for (size_t i = 0; i < n->list.size(); ++i) {
          Node *s = n->list[i];
          if (!s || !s->is(NodeType::VariableDeclaration) || s->list.size() != 1)
            continue;
          Node *d = s->list[0];
          if (!d->a->is(NodeType::Identifier) || !d->b || !d->b->is(NodeType::ObjectExpression) || !d->b->list.empty())
            continue;
          const Binding *b = scopes->bindingOf(d->a);
          if (!b || b->decls.size() != 1)
            continue;
          for (size_t j = i + 1; j < n->list.size(); ++j) {
            Node *st = n->list[j];
            if (!st || !st->is(NodeType::ExpressionStatement))
              break;
            std::vector<std::pair<std::string, const Node *>> ps;
            std::vector<const Node *> as;
            if (!collectAssignExpr(b, st->a, ps, as))
              break;
            for (auto &kv : ps)
              assignedProps[b].push_back(kv);
            for (const Node *a : as)
              initAssignNodes[b].insert(a);
            initStmts[b].insert(st);
          }
        }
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
      bool ok = true;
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
      if (ok && obj->list.empty()) {
        auto it = assignedProps.find(b);
        if (it == assignedProps.end() || it->second.empty()) {
          ok = false;
        } else {
          for (const auto &[name, val] : it->second) {
            if (props.count(name)) {
              ok = false;
              break;
            }
            auto prop = classify(val, *scopes);
            if (!prop) {
              ok = false;
              break;
            }
            props[name] = *prop;
          }
        }
      }
      if (props.empty())
        ok = false;
      // An obfuscator's proxy object: a proxy function in it, or keys that
      // are random five-letter names (lIYSe). A plain object of constants
      // (const Prec = {lowest: 4}) is the program's own: it stays.
      bool hasFunction = llvm::any_of(props, [](auto &kv) { return kv.second.kind != Prop::Literal; });
      bool randomKeys = !props.empty() && llvm::all_of(props, [](auto &kv) {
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

    // Resolve proxy aliases (const Q = P, never written)
    std::map<const Binding *, const Binding *> aliasOf; // Q -> P
    std::set<const Node *> aliasInitIds;                // the `P` node in `const Q = P`
    for (bool grew = true; grew;) {
      grew = false;
      for (auto &[q, t] : aliasTarget) {
        if (aliasOf.count(q) || written.count(q))
          continue;
        const Binding *root = aliasOf.count(t) ? aliasOf[t] : t;
        if (proxies.count(root)) {
          aliasOf[q] = root;
          aliasInitIds.insert(aliasDecls[q]->b);
          grew = true;
        }
      }
    }
    auto proxyOf = [&](const Binding *b) -> const Binding * {
      if (!b)
        return nullptr;
      if (proxies.count(b))
        return b;
      auto it = aliasOf.find(b);
      return it == aliasOf.end() ? nullptr : it->second;
    };

    // Init assignment LHS member expressions (P.k = ...) are part of P's setup, not reads/mutations.
    std::set<const Node *> initMembers;
    for (auto &[b, assigns] : initAssignNodes)
      if (proxies.count(b))
        for (const Node *a : assigns)
          initMembers.insert(a->a);

    // every use must be P.k (or P.k(...)) read (or alias init, or setup P.k = ...): else P stays as it is
    std::map<const Binding *, unsigned> uses, rewritable;
    std::set<const Node *> memberUses; // the P.k / Q.k member expressions
    std::function<void(Node *, Node *)> scan = [&](Node *n, Node *parent) {
      if (n->is(NodeType::Identifier))
        if (const Binding *orig = scopes->bindingOf(n))
          if (const Binding *p = proxyOf(orig); p && !orig->decls.empty() && orig->decls.front() != n) {
            if (aliasInitIds.count(n))
              return; // `const Q = P`
            if (parent && initMembers.count(parent) && parent->a == n)
              return; // setup `P.k = ...`
            ++uses[p];
            bool member = parent && parent->is(NodeType::MemberExpression) && parent->a == n &&
                          propertyName(parent->b, parent->has(kComputed));
            if (member)
              memberUses.insert(parent);
            else
              rewritable[p] += 1000000; // used otherwise: never inline
          }
      forEachChild(n, [&](Node *c) { scan(c, n); });
    };
    runWithLargeStack([&] { scan(ast.root, nullptr); });
    // assignments to P.k or P.k++ (other than setup) make P not a proxy
    std::function<void(Node *)> targets = [&](Node *n) {
      auto mark = [&](const Node *t) {
        if (t && t->is(NodeType::MemberExpression) && memberUses.count(t))
          if (const Binding *p = proxyOf(scopes->bindingOf(t->a)))
            rewritable[p] += 1000000;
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
        const Binding *b = proxyOf(scopes->bindingOf(n->a->a));
        if (!b || rewritable[b] >= 1000000)
          return;
        const Prop *p = lookup(proxies[b], n->a);
        if (!p || p->kind == Prop::Literal || n->list.size() != p->params ||
            llvm::any_of(n->list, [](const Node *a) { return a->is(NodeType::SpreadElement); }))
          return;
        Node *r = nullptr;
        if (p->kind == Prop::Unary) {
          r = ast.make(NodeType::UnaryExpression, n->start);
          r->str = p->op;
          r->flags |= kPrefix;
          r->a = n->list[0];
        } else if (p->kind == Prop::Binary || p->kind == Prop::Logical) {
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
        const Binding *b = proxyOf(scopes->bindingOf(n->a));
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
    // objects with every use inlined (or zero uses, e.g. after dead-branch removal) go
    std::set<const Node *> deadDecls, deadStmts;
    std::set<const Binding *> deadProxies;
    for (auto &[b, props] : proxies)
      if (inlined[b] == uses[b] && rewritable[b] < 1000000) {
        deadProxies.insert(b);
        deadDecls.insert(declarators[b]);
        if (initStmts.count(b))
          deadStmts.insert(initStmts[b].begin(), initStmts[b].end());
      }
    for (auto &[q, p] : aliasOf)
      if (deadProxies.count(p))
        deadDecls.insert(aliasDecls[q]);
    if (!deadDecls.empty() || !deadStmts.empty()) {
      stats.proxyObjects += unsigned(deadProxies.size());
      removeDead(deadDecls, deadStmts);
      changed = true;
    }
    return changed;
  }

private:
  AST &ast;
  DeobfuscateStats &stats;

  struct Prop {
    const Node *value;
    enum Kind { Literal, Unary, Binary, Logical, Call } kind;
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
    if (e->is(NodeType::UnaryExpression) && e->str != "delete" && params.size() == 1 && isParam(e->a, 0))
      return Prop{v, Prop::Unary, e->str, 1};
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

  void removeDead(const std::set<const Node *> &deadDecls, const std::set<const Node *> &deadStmts) {
    std::function<void(Node *)> prune = [&](Node *n) {
      if (n->is(NodeType::VariableDeclaration))
        llvm::erase_if(n->list, [&](Node *d) { return deadDecls.count(d) > 0; });
      forEachChild(n, [&](Node *c) { prune(c); });
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock))
        llvm::erase_if(n->list, [&](Node *s) {
          return s && (deadStmts.count(s) || (s->is(NodeType::VariableDeclaration) && s->list.empty()));
        });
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

  /// break/continue in a case body that leave the case (not inside a
  /// nested loop, switch or function), other than the trailing continue.
  static bool escapes(const Node *n, bool inLoop, bool inSwitch, std::set<std::string> &labels);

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
  static bool escapesImpl(const Node *n, bool inLoop, bool inSwitch, std::set<std::string> &labels) {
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

bool Unflattener::escapes(const Node *n, bool inLoop, bool inSwitch, std::set<std::string> &labels) {
  return escapesImpl(n, inLoop, inSwitch, labels);
}

/// Undoes state-variable switch-dispatch flattening:
///   let s = 0;
///   while (s !== 99) { // or while (true) / for (;;)
///     switch (s) {
///       case 0: A(); s = cond ? 1 : 2; break;
///       case 1: B(); s = 3; break;
///       case 2: C(); s = 3; break;
///       case 3: D(); s = 99; break;
///     }
///   }
/// Reconstructs straight-line sequences, if/else diamonds, and while loops.
class StateUnflattener {
public:
  StateUnflattener(AST &ast, DeobfuscateStats &stats) : ast(ast), stats(stats) {}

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

  struct StateKey {
    bool isStr = false;
    double num = 0;
    std::u16string str;
    bool operator==(const StateKey &o) const {
      return isStr == o.isStr && (isStr ? str == o.str : num == o.num);
    }
    bool operator!=(const StateKey &o) const { return !(*this == o); }
    bool operator<(const StateKey &o) const {
      if (isStr != o.isStr)
        return isStr < o.isStr;
      return isStr ? str < o.str : num < o.num;
    }
  };

  static std::optional<StateKey> keyOf(const Node *n) {
    if (!n)
      return std::nullopt;
    if (n->is(NodeType::Literal)) {
      if (n->literalKind() == LiteralKind::Number && std::isfinite(n->num))
        return StateKey{false, n->num, {}};
      if (n->literalKind() == LiteralKind::String)
        return StateKey{true, 0, n->ustr};
    }
    if (n->is(NodeType::UnaryExpression) && n->str == "-" && n->a->is(NodeType::Literal) &&
        n->a->literalKind() == LiteralKind::Number && std::isfinite(n->a->num))
      return StateKey{false, -n->a->num, {}};
    return std::nullopt;
  }

  struct CaseInfo {
    std::vector<Node *> body;
    enum Trans { Exit, Goto, Branch } trans = Exit;
    StateKey tTarget, fTarget;
    Node *cond = nullptr;
    std::vector<Node *> tStmts, fStmts;
  };

  void visit(Node *n) {
    forEachChild(n, [&](Node *c) { visit(c); });
    if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
        n->is(NodeType::StaticBlock)) {
      for (size_t i = 0; i < n->list.size(); ++i) {
        if (auto seq = tryUnflatten(n, i)) {
          n->list.erase(n->list.begin() + long(i));
          n->list.insert(n->list.begin() + long(i), seq->begin(), seq->end());
          i += seq->size() - 1;
          ++stats.unflattened;
          changed = true;
        }
      }
    }
  }

  bool refsState(const Node *n, const Binding *stateVar) const {
    bool found = false;
    std::function<void(const Node *)> walk = [&](const Node *x) {
      if (found || !x)
        return;
      if (x->is(NodeType::Identifier) && scopes->bindingOf(x) == stateVar) {
        found = true;
        return;
      }
      forEachChild(x, [&](Node *c) { walk(c); });
    };
    walk(n);
    return found;
  }

  /// Parses `S = <key>;` from an ExpressionStatement.
  std::optional<StateKey> parseStateAssign(const Node *stmt, const Binding *stateVar, unsigned &countedRefs) const {
    if (!stmt || !stmt->is(NodeType::ExpressionStatement))
      return std::nullopt;
    const Node *e = stmt->a;
    if (!e->is(NodeType::AssignmentExpression) || e->str != "=" || !e->a->is(NodeType::Identifier) ||
        scopes->bindingOf(e->a) != stateVar)
      return std::nullopt;
    auto k = keyOf(e->b);
    if (!k)
      return std::nullopt;
    ++countedRefs;
    return k;
  }

  /// Parses a case arm into CaseInfo.
  bool parseCase(const Node *c, const Binding *stateVar, const std::optional<StateKey> &endKey, CaseInfo &ci,
                 unsigned &countedRefs) const {
    if (c->list.empty())
      return false;
    std::vector<Node *> stmts = c->list;
    bool endsWithBreak = false;
    if (stmts.back()->is(NodeType::BreakStatement) && !stmts.back()->a) {
      endsWithBreak = true;
      stmts.pop_back();
    } else if (stmts.back()->is(NodeType::ContinueStatement) && !stmts.back()->a) {
      endsWithBreak = true;
      stmts.pop_back();
    }
    if (stmts.empty())
      return false;

    // Check for escaping control flow or illegal decls in every statement
    std::set<std::string> labels;
    for (const Node *s : stmts) {
      if (s->is(NodeType::FunctionDeclaration) || s->is(NodeType::ClassDeclaration))
        return false;
      if (Unflattener::escapes(s, false, false, labels))
        return false;
    }

    // 1. Ends in return or throw -> Exit
    Node *last = stmts.back();
    if (!endsWithBreak && (last->is(NodeType::ReturnStatement) || last->is(NodeType::ThrowStatement))) {
      for (const Node *s : stmts)
        if (refsState(s, stateVar))
          return false;
      ci.body = std::move(stmts);
      ci.trans = CaseInfo::Exit;
      return true;
    }
    if (!endsWithBreak)
      return false;

    // 2. Ends in `S = NEXT;`
    if (auto next = parseStateAssign(last, stateVar, countedRefs)) {
      stmts.pop_back();
      for (const Node *s : stmts)
        if (refsState(s, stateVar))
          return false;
      ci.body = std::move(stmts);
      if (endKey && *next == *endKey) {
        ci.trans = CaseInfo::Exit;
      } else {
        ci.trans = CaseInfo::Goto;
        ci.tTarget = *next;
      }
      return true;
    }

    // 3. Ends in `S = cond ? T : F;`
    if (last->is(NodeType::ExpressionStatement) && last->a->is(NodeType::AssignmentExpression) && last->a->str == "=" &&
        last->a->a->is(NodeType::Identifier) && scopes->bindingOf(last->a->a) == stateVar &&
        last->a->b->is(NodeType::ConditionalExpression)) {
      const Node *cond = last->a->b;
      auto tk = keyOf(cond->b), fk = keyOf(cond->c);
      if (!tk || !fk || refsState(cond->a, stateVar))
        return false;
      ++countedRefs;
      stmts.pop_back();
      for (const Node *s : stmts)
        if (refsState(s, stateVar))
          return false;
      ci.body = std::move(stmts);
      ci.trans = CaseInfo::Branch;
      ci.cond = cond->a;
      ci.tTarget = *tk;
      ci.fTarget = *fk;
      return true;
    }

    // 4. Ends in `if (cond) { ...; S = T; } else { ...; S = F; }`
    if (last->is(NodeType::IfStatement) && last->b && last->c && !refsState(last->a, stateVar)) {
      auto parseArm = [&](Node *arm, std::vector<Node *> &armStmts, StateKey &target) -> bool {
        std::vector<Node *> list;
        if (arm->is(NodeType::BlockStatement))
          list = arm->list;
        else
          list.push_back(arm);
        if (list.empty())
          return false;
        auto k = parseStateAssign(list.back(), stateVar, countedRefs);
        if (!k)
          return false;
        list.pop_back();
        for (const Node *s : list)
          if (refsState(s, stateVar))
            return false;
        armStmts = std::move(list);
        target = *k;
        return true;
      };
      std::vector<Node *> ts, fs;
      StateKey tk, fk;
      unsigned savedRefs = countedRefs;
      if (parseArm(last->b, ts, tk) && parseArm(last->c, fs, fk)) {
        stmts.pop_back();
        for (const Node *s : stmts)
          if (refsState(s, stateVar))
            return false;
        ci.body = std::move(stmts);
        ci.trans = CaseInfo::Branch;
        ci.cond = last->a;
        ci.tTarget = tk;
        ci.fTarget = fk;
        ci.tStmts = std::move(ts);
        ci.fStmts = std::move(fs);
        return true;
      }
      countedRefs = savedRefs;
    }
    return false;
  }

  std::optional<std::vector<Node *>> tryUnflatten(Node *block, size_t loopIdx) {
    Node *loop = block->list[loopIdx];
    const Node *sw = nullptr;
    const Binding *stateVar = nullptr;
    std::optional<StateKey> endKey;
    unsigned expectedRefs = 0;

    auto extractSwitch = [](const Node *body) -> const Node * {
      if (!body)
        return nullptr;
      if (body->is(NodeType::SwitchStatement))
        return body;
      if (body->is(NodeType::BlockStatement) && body->list.size() == 1 && body->list[0]->is(NodeType::SwitchStatement))
        return body->list[0];
      return nullptr;
    };

    if (loop->is(NodeType::WhileStatement)) {
      if (loop->a->is(NodeType::Literal) && loop->a->literalKind() == LiteralKind::Boolean && loop->a->num != 0) {
        sw = extractSwitch(loop->d);
      } else if (loop->a->is(NodeType::BinaryExpression) && (loop->a->str == "!==" || loop->a->str == "!=")) {
        if (loop->a->a->is(NodeType::Identifier)) {
          stateVar = scopes->bindingOf(loop->a->a);
          endKey = keyOf(loop->a->b);
        } else if (loop->a->b->is(NodeType::Identifier)) {
          stateVar = scopes->bindingOf(loop->a->b);
          endKey = keyOf(loop->a->a);
        }
        if (stateVar && endKey) {
          sw = extractSwitch(loop->d);
          expectedRefs = 1; // loop condition ref
        }
      }
    } else if (loop->is(NodeType::ForStatement) && !loop->a && !loop->b && !loop->c) {
      sw = extractSwitch(loop->d);
    }
    if (!sw || !sw->a->is(NodeType::Identifier))
      return std::nullopt;
    const Binding *disc = scopes->bindingOf(sw->a);
    if (!disc || (stateVar && stateVar != disc))
      return std::nullopt;
    stateVar = disc;
    expectedRefs += 1; // switch discriminant ref
    if (stateVar->decls.size() != 1 || stateVar->dynamic || stateVar->global)
      return std::nullopt;

    // Find the state variable declarator in this block before the loop (`let s = INIT;`)
    const Node *stateDecl = nullptr;
    std::optional<StateKey> initKey;
    for (size_t i = 0; i < loopIdx; ++i) {
      const Node *s = block->list[i];
      if (!s || !s->is(NodeType::VariableDeclaration))
        continue;
      for (const Node *d : s->list)
        if (d->a == stateVar->decls.front() && d->b) {
          stateDecl = d;
          initKey = keyOf(d->b);
        }
    }
    if (!stateDecl || !initKey)
      return std::nullopt;

    // Check switch scope declarations do not clash with enclosing block
    const Scope *swScope = nullptr, *blockScope = nullptr;
    for (const Scope &sc : scopes->scopes) {
      if (sc.node == sw && sc.kind == Scope::Block)
        swScope = &sc;
      if (sc.node == block)
        blockScope = &sc;
    }
    if (!blockScope)
      for (const Scope &sc : scopes->scopes)
        if (sc.node && sc.kind == Scope::Function && sc.node->d == block)
          blockScope = &sc;
    if (swScope && !swScope->bindings.empty()) {
      if (!blockScope)
        return std::nullopt;
      for (const auto &[name, b] : swScope->bindings)
        if (blockScope->bindings.count(name))
          return std::nullopt;
    }

    // Parse all cases
    std::map<StateKey, CaseInfo> cases;
    for (const Node *c : sw->list) {
      if (!c->a)
        return std::nullopt; // default case: refuse
      auto k = keyOf(c->a);
      if (!k || cases.count(*k))
        return std::nullopt;
      CaseInfo ci;
      if (!parseCase(c, stateVar, endKey, ci, expectedRefs))
        return std::nullopt;
      cases[*k] = std::move(ci);
    }
    if (cases.size() < 2 || !cases.count(*initKey))
      return std::nullopt;
    // Every single reference to `stateVar` in the program must be accounted for!
    if (stateVar->refs.size() != expectedRefs)
      return std::nullopt;

    // Graph helpers: reachability and earliest common merge point
    auto isEnd = [&](const StateKey &k) { return (endKey && k == *endKey) || !cases.count(k); };
    auto canReach = [&](const StateKey &from, const StateKey &target, const std::optional<StateKey> &stop) -> bool {
      std::set<StateKey> vis;
      std::vector<StateKey> wl;
      if (!isEnd(from))
        wl.push_back(from);
      while (!wl.empty()) {
        StateKey k = wl.back();
        wl.pop_back();
        if (k == target)
          return true;
        if ((stop && k == *stop) || isEnd(k) || !vis.insert(k).second)
          continue;
        const CaseInfo &ci = cases[k];
        if (ci.trans == CaseInfo::Goto)
          wl.push_back(ci.tTarget);
        else if (ci.trans == CaseInfo::Branch) {
          wl.push_back(ci.tTarget);
          wl.push_back(ci.fTarget);
        }
      }
      return false;
    };
    // BFS distance from `from` (for picking earliest common post-dominator merge)
    auto bfsDist = [&](const StateKey &from, const std::optional<StateKey> &stop) -> std::map<StateKey, unsigned> {
      std::map<StateKey, unsigned> dist;
      std::vector<StateKey> q;
      if (!isEnd(from) && (!stop || from != *stop)) {
        dist[from] = 0;
        q.push_back(from);
      }
      for (size_t qi = 0; qi < q.size(); ++qi) {
        StateKey k = q[qi];
        unsigned d = dist[k];
        const CaseInfo &ci = cases[k];
        auto push = [&](const StateKey &nxt) {
          if (!isEnd(nxt) && (!stop || nxt != *stop) && !dist.count(nxt)) {
            dist[nxt] = d + 1;
            q.push_back(nxt);
          }
        };
        if (ci.trans == CaseInfo::Goto)
          push(ci.tTarget);
        else if (ci.trans == CaseInfo::Branch) {
          push(ci.tTarget);
          push(ci.fTarget);
        }
      }
      return dist;
    };

    auto makeBlock = [&](std::vector<Node *> stmts, uint32_t pos) {
      Node *blk = ast.make(NodeType::BlockStatement, pos);
      blk->list = std::move(stmts);
      blk->end = pos;
      return blk;
    };
    auto negateCond = [&](Node *cond) {
      Node *u = ast.make(NodeType::UnaryExpression, cond->start);
      u->str = "!";
      u->flags |= kPrefix;
      u->a = cond;
      u->end = cond->end;
      return u;
    };

    bool ok = true;
    unsigned budget = 256;
    std::function<std::vector<Node *>(StateKey, std::optional<StateKey>, std::set<StateKey> &, unsigned)> build =
        [&](StateKey cur, std::optional<StateKey> stop, std::set<StateKey> &active, unsigned depth) -> std::vector<Node *> {
      std::vector<Node *> out;
      while (ok && !isEnd(cur) && (!stop || cur != *stop)) {
        if (--budget == 0 || depth > 32) {
          ok = false;
          return {};
        }
        if (active.count(cur)) {
          ok = false;
          return {};
        }
        const CaseInfo &ci = cases[cur];
        // Detect natural while-loop header at `cur` (Branch where one arm loops back to `cur` and the other exits)
        if (ci.trans == CaseInfo::Branch && ci.body.empty() && ci.tStmts.empty() && ci.fStmts.empty()) {
          bool tLoops = canReach(ci.tTarget, cur, stop);
          bool fLoops = canReach(ci.fTarget, cur, stop);
          if (tLoops != fLoops) {
            StateKey bodyStart = tLoops ? ci.tTarget : ci.fTarget;
            StateKey exitStart = tLoops ? ci.fTarget : ci.tTarget;
            Node *loopCond = tLoops ? ci.cond : negateCond(ci.cond);
            active.insert(cur);
            std::vector<Node *> bodyStmts = build(bodyStart, cur, active, depth + 1);
            active.erase(cur);
            if (!ok)
              return {};
            Node *wh = ast.make(NodeType::WhileStatement, loop->start);
            wh->a = loopCond;
            wh->d = makeBlock(std::move(bodyStmts), loop->start);
            wh->end = loop->end;
            out.push_back(wh);
            cur = exitStart;
            continue;
          }
        }
        out.insert(out.end(), ci.body.begin(), ci.body.end());
        if (ci.trans == CaseInfo::Exit)
          break;
        if (ci.trans == CaseInfo::Goto) {
          active.insert(cur);
          cur = ci.tTarget;
          continue;
        }
        // Branch (if / else)
        auto dT = bfsDist(ci.tTarget, stop);
        auto dF = bfsDist(ci.fTarget, stop);
        std::optional<StateKey> merge;
        unsigned best = ~0u;
        for (auto &[k, dt] : dT) {
          if (auto it = dF.find(k); it != dF.end() && dt + it->second < best) {
            best = dt + it->second;
            merge = k;
          }
        }
        std::optional<StateKey> armStop = merge ? merge : stop;
        active.insert(cur);
        std::set<StateKey> actT = active, actF = active;
        std::vector<Node *> thenStmts = ci.tStmts;
        auto tTail = build(ci.tTarget, armStop, actT, depth + 1);
        thenStmts.insert(thenStmts.end(), tTail.begin(), tTail.end());
        std::vector<Node *> elseStmts = ci.fStmts;
        auto fTail = build(ci.fTarget, armStop, actF, depth + 1);
        elseStmts.insert(elseStmts.end(), fTail.begin(), fTail.end());
        if (!ok)
          return {};
        Node *iff = ast.make(NodeType::IfStatement, ci.cond->start);
        iff->a = ci.cond;
        iff->b = makeBlock(std::move(thenStmts), ci.cond->start);
        if (!elseStmts.empty())
          iff->c = makeBlock(std::move(elseStmts), ci.cond->start);
        iff->end = loop->end;
        out.push_back(iff);
        if (!merge)
          break;
        cur = *merge;
      }
      return out;
    };

    std::set<StateKey> active;
    std::vector<Node *> rebuilt = build(*initKey, std::nullopt, active, 0);
    if (!ok || rebuilt.empty())
      return std::nullopt;
    deadDecls.insert(stateDecl);
    return rebuilt;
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

//===----------------------------------------------------------------------===//
// Protection recognisers: self-defending and debug protection (J3)
//===----------------------------------------------------------------------===//

namespace {

class ProtectionRemover {
public:
  ProtectionRemover(AST &ast, const DeobfuscateOptions &opts, DeobfuscateStats &stats)
      : ast(ast), opts(opts), stats(stats) {}

  bool run() {
    bool any = false;
    // Two passes: first disarm self-defending, debug-protection, domain-lock
    // (and opt-in console-disable) wrappers, then remove unused helpers.
    for (int iter = 0; iter < 4; ++iter) {
      if (!step())
        break;
      any = true;
    }
    return any;
  }

private:
  AST &ast;
  const DeobfuscateOptions &opts;
  DeobfuscateStats &stats;

  static const Scope *scopeOfFn(const ScopeInfo &scopes, const Node *fn) {
    for (const Scope &s : scopes.scopes)
      if (s.node == fn && s.kind == Scope::Function)
        return &s;
    return nullptr;
  }

  static void freeRefsOf(const ScopeInfo &scopes, const Node *node, const Scope *own,
                         std::set<const Binding *> &bindings, std::set<std::string> &globals) {
    identifiersIn(scopes, node, [&](const Node *id) {
      const Binding *b = scopes.bindingOf(id);
      if (!b) {
        globals.insert(id->str);
        return;
      }
      if (own && within(b->scope, own))
        return;
      if (b->kind == Binding::FunctionName && b->scope->node == node)
        return;
      bindings.insert(b);
    });
  }

  static bool hasString(const Node *root, StringRef needle) {
    bool found = false;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (found || !n)
        return;
      if (n->is(NodeType::Literal) && n->literalKind() == LiteralKind::String && toUTF8(n->ustr) == needle) {
        found = true;
        return;
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(root);
    return found;
  }

  /// SingleCallControllerTemplate:
  ///   (function() { let first = true; return function(ctx, fn) { ... fn.apply(ctx, arguments) ... }; }())
  static bool isSingleCallController(const Node *init, const ScopeInfo &scopes) {
    if (!init || !init->is(NodeType::CallExpression) || !init->list.empty())
      return false;
    const Node *fn = init->a;
    if (!fn->is(NodeType::FunctionExpression) || !fn->list.empty() || fn->has(kAsync) || fn->has(kGenerator))
      return false;
    const Scope *own = scopeOfFn(scopes, fn);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, fn, own, bs, gs);
    if (!bs.empty() || !gs.empty())
      return false;
    bool hasTrue = false, hasApplyArgs = false, hasCond = false;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::VariableDeclarator) && n->b && n->b->is(NodeType::Literal) &&
          n->b->literalKind() == LiteralKind::Boolean && n->b->num != 0)
        hasTrue = true;
      if (n->is(NodeType::ConditionalExpression))
        hasCond = true;
      if (n->is(NodeType::CallExpression) && n->a->is(NodeType::MemberExpression) && n->list.size() == 2) {
        auto m = propertyName(n->a->b, n->a->has(kComputed));
        if (m && *m == "apply" && n->list[1]->is(NodeType::Identifier) && n->list[1]->str == "arguments")
          hasApplyArgs = true;
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(fn->d);
    return hasTrue && hasCond && hasApplyArgs;
  }

  /// Self-defending callback: only checks fn.toString().search('(((.+)+)+)+$')
  /// (and optionally fn.bind().toString().indexOf('\n')), with no side effects.
  static bool isSelfDefendingCallback(const Node *cb, const Binding *fnBinding, const ScopeInfo &scopes) {
    if (!cb || (!cb->is(NodeType::FunctionExpression) && !cb->is(NodeType::ArrowFunctionExpression)))
      return false;
    if (!cb->list.empty() || cb->has(kAsync) || cb->has(kGenerator))
      return false;
    if (!hasString(cb, "(((.+)+)+)+$"))
      return false;
    const Scope *own = scopeOfFn(scopes, cb);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, cb, own, bs, gs);
    bs.erase(fnBinding);
    if (!bs.empty() || !gs.empty())
      return false;
    bool pure = true;
    std::function<void(const Node *)> check = [&](const Node *n) {
      if (!pure || !n)
        return;
      switch (n->type) {
      case NodeType::AssignmentExpression:
      case NodeType::UpdateExpression:
      case NodeType::ThrowStatement:
      case NodeType::NewExpression:
      case NodeType::YieldExpression:
      case NodeType::AwaitExpression:
        pure = false;
        return;
      case NodeType::CallExpression: {
        if (!n->a->is(NodeType::MemberExpression)) {
          pure = false;
          return;
        }
        auto m = propertyName(n->a->b, n->a->has(kComputed));
        if (!m || (*m != "bind" && *m != "toString" && *m != "indexOf" && *m != "search" && *m != "constructor")) {
          pure = false;
          return;
        }
        break;
      }
      default:
        break;
      }
      forEachChild(n, [&](Node *c) { check(c); });
    };
    check(cb->d);
    return pure;
  }

  /// DomainLockTemplate: `const fn = ctrl(this, function() { ... isName(d, 8, [7, 116, 5, 101, 3, 117, 0, 100]) ... }); fn();`
  static bool isDomainLockCallback(const Node *cb, const Binding *fnBinding, const ScopeInfo &scopes) {
    if (!cb || (!cb->is(NodeType::FunctionExpression) && !cb->is(NodeType::ArrowFunctionExpression)))
      return false;
    if (!cb->list.empty() || cb->has(kAsync) || cb->has(kGenerator))
      return false;
    const Scope *own = scopeOfFn(scopes, cb);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, cb, own, bs, gs);
    bs.erase(fnBinding);
    if (!bs.empty())
      return false;
    for (const std::string &g : gs)
      if (!Interpreter::isBuiltinGlobal(g) && g != "Function" && g != "window" && g != "global" && g != "process" &&
          g != "require")
        return false;
    // Fingerprint: `[7, 116, 5, 101, 3, 117, 0, 100]` ("document" char-code pairs) + for..in + new RegExp
    bool hasDocSig = false, hasForIn = false, hasRegExp = false;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::ForInStatement))
        hasForIn = true;
      if (n->is(NodeType::NewExpression) && n->a->is(NodeType::Identifier) && n->a->str == "RegExp")
        hasRegExp = true;
      if (n->is(NodeType::ArrayExpression) && n->list.size() == 8) {
        static const double expected[8] = {7, 116, 5, 101, 3, 117, 0, 100};
        bool match = true;
        for (size_t i = 0; i < 8; ++i)
          if (!n->list[i] || !n->list[i]->is(NodeType::Literal) ||
              n->list[i]->literalKind() != LiteralKind::Number || n->list[i]->num != expected[i])
            match = false;
        if (match)
          hasDocSig = true;
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(cb->d);
    return hasDocSig && hasForIn && hasRegExp;
  }

  /// ConsoleOutputDisableTemplate (opt-in): overwrites console.{log,warn,info,error,exception,table,trace}
  static bool isConsoleDisableCallback(const Node *cb, const Binding *ctrlBinding, const ScopeInfo &scopes) {
    if (!cb || (!cb->is(NodeType::FunctionExpression) && !cb->is(NodeType::ArrowFunctionExpression)))
      return false;
    if (!cb->list.empty() || cb->has(kAsync) || cb->has(kGenerator))
      return false;
    const Scope *own = scopeOfFn(scopes, cb);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, cb, own, bs, gs);
    bs.erase(ctrlBinding);
    if (!bs.empty())
      return false;
    for (const std::string &g : gs)
      if (!Interpreter::isBuiltinGlobal(g) && g != "Function" && g != "window" && g != "global" && g != "process" &&
          g != "require")
        return false;
    bool hasMethods = false;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n || hasMethods)
        return;
      if (n->is(NodeType::ArrayExpression) && n->list.size() == 7) {
        static const char *names[7] = {"log", "warn", "info", "error", "exception", "table", "trace"};
        bool match = true;
        for (size_t i = 0; i < 7; ++i)
          if (!n->list[i] || !n->list[i]->is(NodeType::Literal) ||
              n->list[i]->literalKind() != LiteralKind::String || toUTF8(n->list[i]->ustr) != names[i])
            match = false;
        if (match)
          hasMethods = true;
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(cb->d);
    return hasMethods && hasString(cb->d, "return (function() {}.constructor(\"return this\")( ));");
  }

  /// DebugProtectionFunctionTemplate:
  ///   function D(ret) {
  ///     function inner(counter) {
  ///       if (typeof counter === 'string') { ... while (true) {} ... }
  ///       else { ... debugger ... }
  ///       inner(++counter);
  ///     }
  ///     try { if (ret) return inner; else inner(0); } catch (y) {}
  ///   }
  static bool isDebugProtectionFn(const Node *fn, const Binding *selfBinding, const ScopeInfo &scopes) {
    if (!fn || (!fn->is(NodeType::FunctionDeclaration) && !fn->is(NodeType::FunctionExpression)))
      return false;
    if (fn->list.size() != 1 || !fn->list[0]->is(NodeType::Identifier) || fn->has(kAsync) || fn->has(kGenerator))
      return false;
    const Scope *own = scopeOfFn(scopes, fn);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, fn, own, bs, gs);
    bs.erase(selfBinding);
    if (!bs.empty())
      return false;
    for (const std::string &g : gs)
      if (!Interpreter::isBuiltinGlobal(g) && g != "Function")
        return false;
    bool hasWhileTrue = hasString(fn->d, "while (true) {}");
    bool hasDebugger = hasString(fn->d, "debugger");
    bool hasTypeofString = false, hasEmptyCatch = false, hasInnerCounter = false;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::DebuggerStatement))
        hasDebugger = true;
      if (n->is(NodeType::WhileStatement) && n->a->is(NodeType::Literal) &&
          n->a->literalKind() == LiteralKind::Boolean && n->a->num != 0)
        hasWhileTrue = true;
      if (n->is(NodeType::BinaryExpression) && (n->str == "===" || n->str == "==") &&
          ((n->a->is(NodeType::UnaryExpression) && n->a->str == "typeof" && n->b->is(NodeType::Literal) &&
            n->b->literalKind() == LiteralKind::String && n->b->ustr == u"string") ||
           (n->b->is(NodeType::UnaryExpression) && n->b->str == "typeof" && n->a->is(NodeType::Literal) &&
            n->a->literalKind() == LiteralKind::String && n->a->ustr == u"string")))
        hasTypeofString = true;
      if (n->is(NodeType::TryStatement) && n->b && n->b->d && n->b->d->list.empty())
        hasEmptyCatch = true;
      if (n->is(NodeType::CallExpression) && n->list.size() == 1 && n->list[0]->is(NodeType::UpdateExpression) &&
          n->list[0]->str == "++" && n->list[0]->has(kPrefix))
        hasInnerCounter = true;
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(fn->d);
    return hasWhileTrue && hasDebugger && hasTypeofString && hasEmptyCatch && hasInnerCounter;
  }

  /// DebugProtectionFunctionCallTemplate:
  ///   (function() { ctrl(this, function() { new RegExp('function *\\( *\\)'); ... D('init') ... D() })(); }())
  static bool isDebugProtectionCallExpr(const Node *call, const std::set<const Binding *> &controllers,
                                        const std::set<const Binding *> &dbgFns, const ScopeInfo &scopes) {
    if (!call || !call->is(NodeType::CallExpression) || !call->list.empty())
      return false;
    // Unwrap outer IIFE `(function() { ... }())` if present
    const Node *innerCall = call;
    if (call->a->is(NodeType::FunctionExpression) && call->a->list.empty() && call->a->d->list.size() == 1 &&
        call->a->d->list[0]->is(NodeType::ExpressionStatement) &&
        call->a->d->list[0]->a->is(NodeType::CallExpression) && call->a->d->list[0]->a->list.empty())
      innerCall = call->a->d->list[0]->a;
    // Expect `ctrl(this, cb)()`
    if (!innerCall->a->is(NodeType::CallExpression) || innerCall->a->list.size() != 2)
      return false;
    const Node *ctrlCall = innerCall->a;
    if (!ctrlCall->a->is(NodeType::Identifier) || !controllers.count(scopes.bindingOf(ctrlCall->a)))
      return false;
    const Node *cb = ctrlCall->list[1];
    if (!cb->is(NodeType::FunctionExpression) && !cb->is(NodeType::ArrowFunctionExpression))
      return false;
    if (!hasString(cb, "function *\\( *\\)") || !hasString(cb, "init"))
      return false;
    const Scope *own = scopeOfFn(scopes, cb);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, cb, own, bs, gs);
    bool usesDbg = false;
    for (const Binding *b : bs) {
      if (dbgFns.count(b))
        usesDbg = true;
      else
        return false;
    }
    if (!usesDbg)
      return false;
    for (const std::string &g : gs)
      if (g != "RegExp")
        return false;
    return true;
  }

  /// DebugProtectionFunctionIntervalTemplate:
  ///   (function() { ... that.setInterval(D, N); }())
  static bool isDebugProtectionIntervalExpr(const Node *call, const std::set<const Binding *> &dbgFns,
                                            const ScopeInfo &scopes) {
    if (!call || !call->is(NodeType::CallExpression) || !call->list.empty() ||
        !call->a->is(NodeType::FunctionExpression) || !call->a->list.empty())
      return false;
    const Node *fn = call->a;
    const Scope *own = scopeOfFn(scopes, fn);
    std::set<const Binding *> bs;
    std::set<std::string> gs;
    freeRefsOf(scopes, fn, own, bs, gs);
    if (bs.size() != 1 || !dbgFns.count(*bs.begin()))
      return false;
    const Binding *dbg = *bs.begin();
    for (const std::string &g : gs)
      if (g != "Function" && g != "window" && g != "global" && g != "process" && g != "require" && g != "setInterval")
        return false;
    // Must contain a setInterval(D, <number>) call and no other side-effecting calls
    bool hasInterval = false, bad = false;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (bad || !n)
        return;
      if (n->is(NodeType::CallExpression)) {
        bool ok = false;
        // setInterval(D, N) or that.setInterval(D, N)
        if (n->list.size() == 2 && n->list[0]->is(NodeType::Identifier) && scopes.bindingOf(n->list[0]) == dbg &&
            n->list[1]->is(NodeType::Literal) && n->list[1]->literalKind() == LiteralKind::Number) {
          if (n->a->is(NodeType::Identifier) && n->a->str == "setInterval")
            ok = hasInterval = true;
          else if (n->a->is(NodeType::MemberExpression)) {
            auto m = propertyName(n->a->b, n->a->has(kComputed));
            if (m && *m == "setInterval")
              ok = hasInterval = true;
          }
        }
        // Global-object getter: Function('return (function() {}.constructor("return this")( ));') and its call
        if (!ok && n->a->is(NodeType::Identifier) && n->a->str == "Function" && n->list.size() == 1 &&
            hasString(n->list[0], "return (function() {}.constructor(\"return this\")( ));"))
          ok = true;
        if (!ok && n->list.empty() && n->a->is(NodeType::Identifier) && scopes.bindingOf(n->a) &&
            within(scopes.bindingOf(n->a)->scope, own))
          ok = true;
        if (!ok && n->list.empty() && n->a->is(NodeType::CallExpression) && n->a->a->is(NodeType::Identifier) &&
            n->a->a->str == "Function")
          ok = true;
        if (!ok)
          bad = true;
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(fn->d);
    return hasInterval && !bad;
  }

  bool step() {
    auto scopes = analyzeScopes(ast);
    std::set<const Binding *> written;
    std::map<const Binding *, const Node *> declNode, stmtNode, fnNode;
    std::set<const Binding *> controllers, dbgFns;
    std::vector<const Node *> allStmts;

    std::function<void(const Node *)> collect = [&](const Node *n) {
      if (!n)
        return;
      if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
        if (const Binding *b = scopes->bindingOf(n->a))
          written.insert(b);
      if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b) {
        if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1) {
          declNode[b] = n;
          if (isSingleCallController(n->b, *scopes))
            controllers.insert(b);
          if ((n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression)) &&
              isDebugProtectionFn(n->b, b, *scopes)) {
            dbgFns.insert(b);
            fnNode[b] = n->b;
          }
        }
      } else if (n->is(NodeType::FunctionDeclaration) && n->a) {
        if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1) {
          if (isDebugProtectionFn(n, b, *scopes)) {
            dbgFns.insert(b);
            stmtNode[b] = n;
            fnNode[b] = n;
          }
        }
      }
      if (n->is(NodeType::ExpressionStatement))
        allStmts.push_back(n);
      forEachChild(n, [&](Node *c) { collect(c); });
    };
    runWithLargeStack([&] { collect(ast.root); });

    // Remove written controllers/dbgFns (outside their own body)
    for (auto it = controllers.begin(); it != controllers.end();)
      it = written.count(*it) ? controllers.erase(it) : std::next(it);
    for (auto it = dbgFns.begin(); it != dbgFns.end();) {
      const Binding *b = *it;
      if (written.count(b))
        it = dbgFns.erase(it);
      else
        ++it;
    }

    std::set<const Node *> deadDecls, deadStmts, deadCalls;

    // 1. Self-defending wrappers: `const fn = ctrl(this, cb); fn();`
    std::map<const Node *, const Node *> parentOf;
    std::function<void(const Node *, const Node *)> buildParents = [&](const Node *n, const Node *p) {
      parentOf[n] = p;
      forEachChild(n, [&](Node *c) { buildParents(c, n); });
    };
    runWithLargeStack([&] { buildParents(ast.root, nullptr); });

    for (auto &[b, d] : declNode) {
      if (written.count(b) || !d->b || !d->b->is(NodeType::CallExpression) || d->b->list.size() != 2)
        continue;
      const Node *call = d->b;
      const Binding *ctrl = scopes->bindingOf(call->a);
      if (!call->a->is(NodeType::Identifier) || !controllers.count(ctrl))
        continue;
      const Node *cb = call->list[1];
      bool matched = isSelfDefendingCallback(cb, b, *scopes) || isDomainLockCallback(cb, b, *scopes) ||
                     (opts.removeConsoleDisable && isConsoleDisableCallback(cb, ctrl, *scopes));
      if (!matched)
        continue;
      // Check every reference to `b` outside `cb`: must be discarded `b()`
      bool ok = true;
      std::vector<const Node *> calls;
      for (const Node *r : b->refs) {
        if (r->start >= cb->start && r->end <= cb->end)
          continue;
        const Node *p = parentOf[r];
        if (!p || !p->is(NodeType::CallExpression) || p->a != r || !p->list.empty()) {
          ok = false;
          break;
        }
        const Node *gp = parentOf[p];
        if (!gp) {
          ok = false;
          break;
        }
        if (gp->is(NodeType::ExpressionStatement)) {
          calls.push_back(gp);
        } else if (gp->is(NodeType::SequenceExpression) && parentOf[gp] &&
                   parentOf[gp]->is(NodeType::ExpressionStatement)) {
          calls.push_back(p);
        } else {
          ok = false;
          break;
        }
      }
      if (!ok)
        continue;
      deadDecls.insert(d);
      for (const Node *c : calls) {
        if (c->is(NodeType::ExpressionStatement))
          deadStmts.insert(c);
        else
          deadCalls.insert(c);
      }
      ++stats.protections;
    }

    // 2. Debug-protection call sites & interval wrappers (standalone or in a SequenceExpression)
    if (!dbgFns.empty()) {
      for (const Node *s : allStmts) {
        if (isDebugProtectionCallExpr(s->a, controllers, dbgFns, *scopes) ||
            isDebugProtectionIntervalExpr(s->a, dbgFns, *scopes)) {
          deadStmts.insert(s);
          ++stats.protections;
        } else if (s->a->is(NodeType::SequenceExpression)) {
          for (const Node *e : s->a->list)
            if (isDebugProtectionCallExpr(e, controllers, dbgFns, *scopes) ||
                isDebugProtectionIntervalExpr(e, dbgFns, *scopes)) {
              deadCalls.insert(e);
              ++stats.protections;
            }
        }
      }
      // 3. Unused debug-protection functions (0 references outside themselves)
      for (const Binding *b : dbgFns) {
        const Node *fn = fnNode[b];
        bool used = false;
        for (const Node *r : b->refs)
          if (r->start < fn->start || r->end > fn->end)
            used = true;
        if (!used) {
          if (stmtNode.count(b))
            deadStmts.insert(stmtNode[b]);
          else if (declNode.count(b))
            deadDecls.insert(declNode[b]);
          ++stats.protections;
        }
      }
    }

    // 4. Unused single-call controllers
    for (const Binding *c : controllers) {
      if (c->refs.empty() && declNode.count(c))
        deadDecls.insert(declNode[c]);
    }

    if (deadDecls.empty() && deadStmts.empty() && deadCalls.empty())
      return false;

    std::function<void(Node *)> prune = [&](Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::VariableDeclaration))
        llvm::erase_if(n->list, [&](Node *d) { return deadDecls.count(d) > 0; });
      if (n->is(NodeType::SequenceExpression))
        llvm::erase_if(n->list, [&](Node *e) { return deadCalls.count(e) > 0; });
      forEachChild(n, [&](Node *c) { prune(c); });
      if (n->is(NodeType::ExpressionStatement) && n->a->is(NodeType::SequenceExpression)) {
        if (n->a->list.size() == 1)
          n->a = n->a->list[0];
        else if (n->a->list.empty())
          deadStmts.insert(n);
      }
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock))
        llvm::erase_if(n->list, [&](Node *s) {
          return s && (deadStmts.count(s) || (s->is(NodeType::VariableDeclaration) && s->list.empty()));
        });
    };
    runWithLargeStack([&] { prune(ast.root); });
    return true;
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// int32 bridge to arith: SiMBA MBA & Z3 opaque predicates (J4)
//===----------------------------------------------------------------------===//

#ifdef KRAFTWERK_HAVE_SIMBA
namespace {

class Int32Bridge {
public:
  Int32Bridge(AST &ast, DeobfuscateStats &stats) : ast(ast), stats(stats) {
    ctx.loadDialect<arith::ArithDialect, func::FuncDialect>();
  }

  bool run() {
    scopes = analyzeScopes(ast);
    changed = false;
    runWithLargeStack([&] {
      for (Node *&s : ast.root->list)
        visit(s);
    });
    return changed;
  }

private:
  AST &ast;
  DeobfuscateStats &stats;
  MLIRContext ctx;
  std::unique_ptr<ScopeInfo> scopes;
  bool changed = false;

  static constexpr double kMaxExactInt = 9007199254740992.0; // 2^53

  struct I32Val {
    Value val;
    double maxMag = 2147483648.0;
    bool isInt32 = false;  // JS value is guaranteed in [-2^31, 2^31-1]
    bool isUint32 = false; // JS value is guaranteed in [0, 2^32-1]
  };

  struct BuilderState {
    OpBuilder &b;
    Block *entry;
    const ScopeInfo &scopes;
    Type i32;
    std::map<const Binding *, Value> argOf;
    std::vector<std::string> argNames;
    unsigned ops = 0;
    bool hasArith = false, hasBitwise = false;

    BuilderState(OpBuilder &b, Block *entry, const ScopeInfo &scopes, Type i32)
        : b(b), entry(entry), scopes(scopes), i32(i32) {}

    Value argFor(const Binding *binding) {
      auto it = argOf.find(binding);
      if (it != argOf.end())
        return it->second;
      Value v = entry->addArgument(i32, b.getUnknownLoc());
      argOf[binding] = v;
      argNames.push_back(binding->name);
      return v;
    }

    Value c32(int32_t k) {
      return arith::ConstantIntOp::create(b, b.getUnknownLoc(), k, 32);
    }

    /// Lowers `n` to an exact i32 value. When `coerced` is true, the caller
    /// applies ToInt32 (so a pure local identifier `x` lowers to ToInt32(x)).
    /// When `coerced` is false, `n` must already evaluate to an exact integer
    /// (with |val| < 2^53) without string concatenation or coercion.
    std::optional<I32Val> lower(const Node *n, bool coerced) {
      if (!n || ops > 300)
        return std::nullopt;
      Location loc = b.getUnknownLoc();
      if (n->is(NodeType::Literal) && n->literalKind() == LiteralKind::Number) {
        double d = n->num;
        if (!std::isfinite(d) || d != std::floor(d))
          return std::nullopt;
        if (coerced) {
          int32_t k = toInt32(d);
          return I32Val{c32(k), std::fabs(double(k)), true, k >= 0};
        }
        if (d >= -2147483648.0 && d <= 4294967295.0) {
          int32_t k = toInt32(d);
          return I32Val{c32(k), std::fabs(d), d >= -2147483648.0 && d <= 2147483647.0, d >= 0 && d <= 4294967295.0};
        }
        return std::nullopt;
      }
      if (n->is(NodeType::Identifier)) {
        if (!coerced)
          return std::nullopt; // could be a string or non-int32 double unless coerced
        const Binding *bind = scopes.bindingOf(n);
        if (!bind || bind->global || bind->dynamic)
          return std::nullopt;
        return I32Val{argFor(bind), 2147483648.0, true, false};
      }
      if (n->is(NodeType::UnaryExpression)) {
        if (n->str == "~") {
          auto x = lower(n->a, /*coerced=*/true);
          if (!x)
            return std::nullopt;
          ++ops;
          hasBitwise = true;
          return I32Val{arith::XOrIOp::create(b, loc, x->val, c32(-1)), 2147483648.0, true, false};
        }
        if (n->str == "-") {
          auto x = lower(n->a, /*coerced=*/false);
          if (!x || x->maxMag >= kMaxExactInt)
            return std::nullopt;
          ++ops;
          hasArith = true;
          bool i32ok = x->maxMag <= 2147483647.0;
          return I32Val{arith::SubIOp::create(b, loc, c32(0), x->val), x->maxMag, i32ok, false};
        }
        if (n->str == "+")
          return lower(n->a, /*coerced=*/false);
        return std::nullopt;
      }
      // Math.imul(a, b) -> exact i32 muli
      if (n->is(NodeType::CallExpression) && !n->has(kOptional) && n->list.size() == 2 &&
          n->a->is(NodeType::MemberExpression) && n->a->a->is(NodeType::Identifier) && n->a->a->str == "Math" &&
          !scopes.bindingOf(n->a->a)) {
        auto m = propertyName(n->a->b, n->a->has(kComputed));
        if (m && *m == "imul") {
          auto l = lower(n->list[0], /*coerced=*/true);
          auto r = lower(n->list[1], /*coerced=*/true);
          if (!l || !r)
            return std::nullopt;
          ++ops;
          hasArith = true;
          return I32Val{arith::MulIOp::create(b, loc, l->val, r->val), 2147483648.0, true, false};
        }
      }
      if (n->is(NodeType::BinaryExpression)) {
        StringRef op = n->str;
        if (op == "&" || op == "|" || op == "^") {
          auto l = lower(n->a, /*coerced=*/true);
          auto r = lower(n->b, /*coerced=*/true);
          if (!l || !r)
            return std::nullopt;
          ++ops;
          hasBitwise = true;
          // `x | 0`, `x ^ 0`, `x & -1` are pure ToInt32 coercions: keep the
          // underlying arith value directly so SiMBA sees one arithmetic slice.
          auto isConst = [](Value v, int32_t k) {
            APInt c;
            return matchPattern(v, m_ConstantInt(&c)) && c.getSExtValue() == k;
          };
          if ((op == "|" || op == "^") && isConst(r->val, 0))
            return I32Val{l->val, 2147483648.0, true, false};
          if ((op == "|" || op == "^") && isConst(l->val, 0))
            return I32Val{r->val, 2147483648.0, true, false};
          if (op == "&" && isConst(r->val, -1))
            return I32Val{l->val, 2147483648.0, true, false};
          if (op == "&" && isConst(l->val, -1))
            return I32Val{r->val, 2147483648.0, true, false};
          Value v = op == "&"   ? Value(arith::AndIOp::create(b, loc, l->val, r->val))
                    : op == "|" ? Value(arith::OrIOp::create(b, loc, l->val, r->val))
                                : Value(arith::XOrIOp::create(b, loc, l->val, r->val));
          double mag = 2147483648.0;
          bool u32 = false;
          if (op == "&") {
            APInt c;
            if (matchPattern(l->val, m_ConstantInt(&c)) && c.isNonNegative()) {
              mag = double(c.getZExtValue());
              u32 = true;
            } else if (matchPattern(r->val, m_ConstantInt(&c)) && c.isNonNegative()) {
              mag = double(c.getZExtValue());
              u32 = true;
            }
          }
          return I32Val{v, mag, true, u32};
        }
        if (op == "<<" || op == ">>" || op == ">>>") {
          if (!n->b->is(NodeType::Literal) || n->b->literalKind() != LiteralKind::Number)
            return std::nullopt;
          auto l = lower(n->a, /*coerced=*/true);
          if (!l)
            return std::nullopt;
          uint32_t sh = toUint32(n->b->num) & 31u;
          ++ops;
          hasBitwise = true;
          if (sh == 0) {
            if (op == ">>>")
              return I32Val{l->val, 4294967295.0, false, true};
            return I32Val{l->val, l->maxMag <= 2147483648.0 ? l->maxMag : 2147483648.0, true, l->isUint32 && l->isInt32};
          }
          Value sc = c32(int32_t(sh));
          if (op == "<<")
            return I32Val{arith::ShLIOp::create(b, loc, l->val, sc), 2147483648.0, true, false};
          if (op == ">>")
            return I32Val{arith::ShRSIOp::create(b, loc, l->val, sc), 2147483648.0, true, false};
          double mag = double(0xFFFFFFFFu >> sh);
          return I32Val{arith::ShRUIOp::create(b, loc, l->val, sc), mag, true, true};
        }
        if (op == "+" || op == "-" || op == "*") {
          auto l = lower(n->a, /*coerced=*/false);
          auto r = lower(n->b, /*coerced=*/false);
          if (!l || !r)
            return std::nullopt;
          double mag = op == "*" ? l->maxMag * r->maxMag : l->maxMag + r->maxMag;
          if (mag >= kMaxExactInt)
            return std::nullopt; // could lose low bits in IEEE-754 double
          ++ops;
          hasArith = true;
          Value v = op == "+"   ? Value(arith::AddIOp::create(b, loc, l->val, r->val))
                    : op == "-" ? Value(arith::SubIOp::create(b, loc, l->val, r->val))
                                : Value(arith::MulIOp::create(b, loc, l->val, r->val));
          bool i32ok = mag <= 2147483647.0;
          return I32Val{v, mag, i32ok, false};
        }
      }
      return std::nullopt;
    }
  };

  Node *makeNum(double d, uint32_t pos) {
    if (d < 0) {
      Node *u = ast.make(NodeType::UnaryExpression, pos);
      u->str = "-";
      u->flags |= kPrefix;
      u->a = makeNum(-d, pos);
      u->end = pos;
      return u;
    }
    Node *l = ast.make(NodeType::Literal, pos);
    l->op = uint8_t(LiteralKind::Number);
    l->num = d;
    l->end = pos;
    return l;
  }

  Node *makeIdent(const std::string &name, uint32_t pos) {
    Node *id = ast.make(NodeType::Identifier, pos);
    id->str = name;
    id->end = pos;
    return id;
  }

  Node *makeBin(StringRef op, Node *a, Node *b, uint32_t pos) {
    Node *n = ast.make(NodeType::BinaryExpression, pos);
    n->str = op.str();
    n->a = a;
    n->b = b;
    n->end = pos;
    return n;
  }

  Node *makeImul(Node *a, Node *b, uint32_t pos) {
    Node *m = ast.make(NodeType::MemberExpression, pos);
    m->a = makeIdent("Math", pos);
    m->b = makeIdent("imul", pos);
    m->end = pos;
    Node *c = ast.make(NodeType::CallExpression, pos);
    c->a = m;
    c->list = {a, b};
    c->end = pos;
    return c;
  }

  /// Raises a simplified MLIR arith i32 value back to an exact JS AST expression.
  /// Returns {node, alreadyInt32, maxMag}.
  std::tuple<Node *, bool, double> raiseArith(Value v, const std::vector<std::string> &argNames, bool coercedContext,
                                              uint32_t pos) {
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c))) {
      int32_t k = int32_t(c.getSExtValue());
      return {makeNum(double(k), pos), true, std::fabs(double(k))};
    }
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Node *id = makeIdent(argNames[arg.getArgNumber()], pos);
      if (coercedContext)
        return {id, true, 2147483648.0};
      return {makeBin("|", id, makeNum(0, pos), pos), true, 2147483648.0};
    }
    Operation *op = v.getDefiningOp();
    if (auto x = dyn_cast<arith::XOrIOp>(op)) {
      APInt k;
      if (matchPattern(x.getRhs(), m_ConstantInt(&k)) && k.isAllOnes()) {
        auto [a, _, __] = raiseArith(x.getLhs(), argNames, true, pos);
        Node *u = ast.make(NodeType::UnaryExpression, pos);
        u->str = "~";
        u->flags |= kPrefix;
        u->a = a;
        u->end = pos;
        return {u, true, 2147483648.0};
      }
      if (matchPattern(x.getLhs(), m_ConstantInt(&k)) && k.isAllOnes()) {
        auto [a, _, __] = raiseArith(x.getRhs(), argNames, true, pos);
        Node *u = ast.make(NodeType::UnaryExpression, pos);
        u->str = "~";
        u->flags |= kPrefix;
        u->a = a;
        u->end = pos;
        return {u, true, 2147483648.0};
      }
      auto [a, _1, _2] = raiseArith(x.getLhs(), argNames, true, pos);
      auto [b, _3, _4] = raiseArith(x.getRhs(), argNames, true, pos);
      return {makeBin("^", a, b, pos), true, 2147483648.0};
    }
    if (isa<arith::AndIOp, arith::OrIOp, arith::ShLIOp, arith::ShRSIOp, arith::ShRUIOp>(op)) {
      StringRef sym = isa<arith::AndIOp>(op)     ? "&"
                      : isa<arith::OrIOp>(op)    ? "|"
                      : isa<arith::ShLIOp>(op)   ? "<<"
                      : isa<arith::ShRSIOp>(op)  ? ">>"
                                                 : ">>>";
      auto [a, _1, _2] = raiseArith(op->getOperand(0), argNames, true, pos);
      auto [b, _3, _4] = raiseArith(op->getOperand(1), argNames, true, pos);
      bool isI32 = !isa<arith::ShRUIOp>(op);
      return {makeBin(sym, a, b, pos), isI32, isI32 ? 2147483648.0 : 4294967295.0};
    }
    if (isa<arith::AddIOp, arith::SubIOp>(op)) {
      APInt k;
      if (isa<arith::SubIOp>(op) && matchPattern(op->getOperand(0), m_ConstantInt(&k)) && k.isZero()) {
        auto [b, _1, bm] = raiseArith(op->getOperand(1), argNames, false, pos);
        Node *u = ast.make(NodeType::UnaryExpression, pos);
        u->str = "-";
        u->flags |= kPrefix;
        u->a = b;
        u->end = pos;
        return {u, false, bm};
      }
      auto [a, _1, am] = raiseArith(op->getOperand(0), argNames, false, pos);
      auto [b, _2, bm] = raiseArith(op->getOperand(1), argNames, false, pos);
      if (am + bm >= kMaxExactInt) {
        a = makeBin("|", a, makeNum(0, pos), pos);
        b = makeBin("|", b, makeNum(0, pos), pos);
        am = bm = 2147483648.0;
      }
      return {makeBin(isa<arith::AddIOp>(op) ? "+" : "-", a, b, pos), false, am + bm};
    }
    if (auto m = dyn_cast<arith::MulIOp>(op)) {
      APInt k;
      if (matchPattern(m.getLhs(), m_ConstantInt(&k)) && std::abs(k.getSExtValue()) <= 1024) {
        auto [b, _1, bm] = raiseArith(m.getRhs(), argNames, false, pos);
        double mag = std::fabs(double(k.getSExtValue())) * bm;
        if (mag < kMaxExactInt)
          return {makeBin("*", makeNum(double(k.getSExtValue()), pos), b, pos), false, mag};
      }
      if (matchPattern(m.getRhs(), m_ConstantInt(&k)) && std::abs(k.getSExtValue()) <= 1024) {
        auto [a, _1, am] = raiseArith(m.getLhs(), argNames, false, pos);
        double mag = std::fabs(double(k.getSExtValue())) * am;
        if (mag < kMaxExactInt)
          return {makeBin("*", a, makeNum(double(k.getSExtValue()), pos), pos), false, mag};
      }
      auto [a, _1, _2] = raiseArith(m.getLhs(), argNames, true, pos);
      auto [b, _3, _4] = raiseArith(m.getRhs(), argNames, true, pos);
      return {makeImul(a, b, pos), true, 2147483648.0};
    }
    return {nullptr, false, 0};
  }

  /// Tries to simplify an int32-coerced root expression with SiMBA.
  Node *trySimplifyMBA(Node *n) {
    bool isBitwiseRoot = (n->is(NodeType::BinaryExpression) &&
                          (n->str == "|" || n->str == "&" || n->str == "^" || n->str == "<<" || n->str == ">>")) ||
                         (n->is(NodeType::UnaryExpression) && n->str == "~");
    if (!isBitwiseRoot)
      return nullptr;
    ModuleOp mod = ModuleOp::create(UnknownLoc::get(&ctx));
    OpBuilder b(&ctx);
    b.setInsertionPointToEnd(mod.getBody());
    Type i32 = b.getI32Type();
    auto fn = func::FuncOp::create(b, b.getUnknownLoc(), "mba", b.getFunctionType({}, {i32}));
    Block *entry = fn.addEntryBlock();
    b.setInsertionPointToEnd(entry);
    BuilderState st{b, entry, *scopes, i32};
    auto res = st.lower(n, /*coerced=*/true);
    if (!res || !res->isInt32 || st.argNames.empty() || !st.hasArith || !st.hasBitwise || st.ops < 4) {
      mod->erase();
      return nullptr;
    }
    func::ReturnOp::create(b, b.getUnknownLoc(), res->val);
    SmallVector<Type> argTypes(entry->getNumArguments(), i32);
    fn.setFunctionType(b.getFunctionType(argTypes, {i32}));

    mba::SimplifyOptions mo;
    mo.requireProof = true;
    mo.minNodes = 5;
    mba::SimplifyStats ms;
    PassManager pm(&ctx);
    pm.addNestedPass<func::FuncOp>(mba::createSimplifyMBAPass(mo, &ms));
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    Node *out = nullptr;
    if (succeeded(pm.run(mod)) && ms.simplified > 0) {
      Value ret = cast<func::ReturnOp>(entry->getTerminator()).getOperand(0);
      auto [raised, alreadyI32, _] = raiseArith(ret, st.argNames, false, n->start);
      if (raised) {
        if (!alreadyI32)
          raised = makeBin("|", raised, makeNum(0, n->start), n->start);
        raised->start = n->start;
        raised->end = n->end;
        out = raised;
        ++stats.mbaSimplified;
      }
    }
    mod->erase();
    return out;
  }

  /// Tries to prove a comparison over int32/uint32 expressions constant via Z3.
  Node *tryProveOpaque(Node *n) {
    if (!n->is(NodeType::BinaryExpression))
      return nullptr;
    StringRef op = n->str;
    if (op != "===" && op != "!==" && op != "==" && op != "!=" && op != "<" && op != "<=" && op != ">" && op != ">=")
      return nullptr;
    ModuleOp mod = ModuleOp::create(UnknownLoc::get(&ctx));
    OpBuilder b(&ctx);
    b.setInsertionPointToEnd(mod.getBody());
    Type i32 = b.getI32Type();
    auto fn = func::FuncOp::create(b, b.getUnknownLoc(), "opaque", b.getFunctionType({}, {b.getI1Type()}));
    Block *entry = fn.addEntryBlock();
    b.setInsertionPointToEnd(entry);
    BuilderState st{b, entry, *scopes, i32};
    auto l = st.lower(n->a, /*coerced=*/false);
    auto r = st.lower(n->b, /*coerced=*/false);
    if (!l || !r || st.argNames.empty()) {
      mod->erase();
      return nullptr;
    }
    bool signedCmp = l->isInt32 && r->isInt32;
    bool unsignedCmp = l->isUint32 && r->isUint32;
    if (!signedCmp && !unsignedCmp) {
      mod->erase();
      return nullptr;
    }
    arith::CmpIPredicate pred;
    if (op == "===" || op == "==")
      pred = arith::CmpIPredicate::eq;
    else if (op == "!==" || op == "!=")
      pred = arith::CmpIPredicate::ne;
    else if (op == "<")
      pred = signedCmp ? arith::CmpIPredicate::slt : arith::CmpIPredicate::ult;
    else if (op == "<=")
      pred = signedCmp ? arith::CmpIPredicate::sle : arith::CmpIPredicate::ule;
    else if (op == ">")
      pred = signedCmp ? arith::CmpIPredicate::sgt : arith::CmpIPredicate::ugt;
    else
      pred = signedCmp ? arith::CmpIPredicate::sge : arith::CmpIPredicate::uge;
    Value cmp = arith::CmpIOp::create(b, b.getUnknownLoc(), pred, l->val, r->val);
    func::ReturnOp::create(b, b.getUnknownLoc(), cmp);
    SmallVector<Type> argTypes(entry->getNumArguments(), i32);
    fn.setFunctionType(b.getFunctionType(argTypes, {b.getI1Type()}));

    Node *out = nullptr;
    if (auto proved = mba::proveConstantCondition(cmp)) {
      Node *lit = ast.make(NodeType::Literal, n->start);
      lit->op = uint8_t(LiteralKind::Boolean);
      lit->num = *proved ? 1 : 0;
      lit->str = *proved ? "true" : "false";
      lit->end = n->end;
      out = lit;
      ++stats.opaqueProved;
    }
    mod->erase();
    return out;
  }

  void visit(Node *&n) {
    if (!n)
      return;
    if (n->is(NodeType::IfStatement) && n->a && !n->a->is(NodeType::Literal)) {
      if (Node *p = tryProveOpaque(n->a)) {
        n->a = p;
        changed = true;
      } else {
        // Also prove pure int32 truthiness tests like `if (x & ~x)`
        ModuleOp mod = ModuleOp::create(UnknownLoc::get(&ctx));
        OpBuilder b(&ctx);
        b.setInsertionPointToEnd(mod.getBody());
        Type i32 = b.getI32Type();
        auto fn = func::FuncOp::create(b, b.getUnknownLoc(), "opaque_if", b.getFunctionType({}, {b.getI1Type()}));
        Block *entry = fn.addEntryBlock();
        b.setInsertionPointToEnd(entry);
        BuilderState st{b, entry, *scopes, i32};
        auto v = st.lower(n->a, /*coerced=*/false);
        if (v && (v->isInt32 || v->isUint32) && !st.argNames.empty()) {
          Value cmp = arith::CmpIOp::create(b, b.getUnknownLoc(), arith::CmpIPredicate::ne, v->val, st.c32(0));
          func::ReturnOp::create(b, b.getUnknownLoc(), cmp);
          SmallVector<Type> argTypes(entry->getNumArguments(), i32);
          fn.setFunctionType(b.getFunctionType(argTypes, {b.getI1Type()}));
          if (auto proved = mba::proveConstantCondition(cmp)) {
            Node *lit = ast.make(NodeType::Literal, n->a->start);
            lit->op = uint8_t(LiteralKind::Boolean);
            lit->num = *proved ? 1 : 0;
            lit->str = *proved ? "true" : "false";
            lit->end = n->a->end;
            n->a = lit;
            ++stats.opaqueProved;
            changed = true;
          }
        }
        mod->erase();
      }
    }
    if (Node *p = tryProveOpaque(n)) {
      n = p;
      changed = true;
      return;
    }
    if (Node *m = trySimplifyMBA(n)) {
      n = m;
      changed = true;
      return;
    }
    forEachSlot(n, [&](Node *&c) { visit(c); });
  }
};

} // namespace
#endif

//===----------------------------------------------------------------------===//
// Unpacking: eval, new Function, setTimeout (J3)
//===----------------------------------------------------------------------===//

namespace {

/// Imports `n` from `sub` into `dst`, shifting all source offsets by `base`
/// (after appending `sub.source` to `dst.source`).
Node *importTree(AST &dst, const Node *n, uint32_t base) {
  if (!n)
    return nullptr;
  Node *copy = dst.make(n->type, n->start + base);
  copy->op = n->op;
  copy->flags = n->flags;
  copy->end = n->end + base;
  copy->str = n->str;
  copy->ustr = n->ustr;
  copy->num = n->num;
  copy->a = importTree(dst, n->a, base);
  copy->b = importTree(dst, n->b, base);
  copy->c = importTree(dst, n->c, base);
  copy->d = importTree(dst, n->d, base);
  copy->list.reserve(n->list.size());
  for (const Node *c : n->list)
    copy->list.push_back(importTree(dst, c, base));
  copy->list2.reserve(n->list2.size());
  for (const Node *c : n->list2)
    copy->list2.push_back(importTree(dst, c, base));
  return copy;
}

class Unpacker {
public:
  Unpacker(AST &ast, DeobfuscateStats &stats) : ast(ast), stats(stats) {}

  bool run() {
    scopes = analyzeScopes(ast);
    changed = false;
    runWithLargeStack([&] {
      for (Node *&s : ast.root->list)
        s = visitStmt(s, /*enclosingScope=*/&scopes->scopes.front(), /*inStrict=*/false);
      Folder::spliceSynthetic(ast.root->list);
    });
    return changed;
  }

private:
  AST &ast;
  DeobfuscateStats &stats;
  std::unique_ptr<ScopeInfo> scopes;
  bool changed = false;

  /// Whether `expr` uses only its own local bindings and built-in globals.
  bool isSelfContained(const Node *expr) const {
    bool ok = true;
    std::function<void(const Node *)> check = [&](const Node *n) {
      if (!ok || !n)
        return;
      if (n->is(NodeType::ThisExpression) || n->is(NodeType::Super) || n->is(NodeType::YieldExpression) ||
          n->is(NodeType::AwaitExpression) || n->is(NodeType::ImportExpression) || n->is(NodeType::MetaProperty)) {
        ok = false;
        return;
      }
      forEachChild(n, [&](Node *c) { check(c); });
    };
    check(expr);
    if (!ok)
      return false;
    identifiersIn(*scopes, expr, [&](const Node *id) {
      if (!ok)
        return;
      const Binding *b = scopes->bindingOf(id);
      if (!b) {
        if (!Interpreter::isBuiltinGlobal(id->str))
          ok = false;
        return;
      }
      // Binding must be declared inside `expr`
      if (b->decls.empty() || b->decls.front()->start < expr->start || b->decls.front()->end > expr->end)
        ok = false;
    });
    return ok;
  }

  /// Evaluates a self-contained expression to a string in the sandboxed interpreter.
  std::optional<std::string> evalToString(const Node *expr) {
    if (!expr || !isSelfContained(expr))
      return std::nullopt;
    if (expr->is(NodeType::Literal) && expr->literalKind() == LiteralKind::String)
      return toUTF8(expr->ustr);
    Interpreter interp(ast, *scopes);
    auto v = interp.evaluate(expr);
    if (!v) {
      llvm::consumeError(v.takeError());
      return std::nullopt;
    }
    if (v->kind != JsValue::String)
      return std::nullopt;
    return toUTF8(v->string);
  }

  /// Whether any global referenced by `sub` is shadowed by a local binding in `scope`.
  static bool shadowedIn(const ScopeInfo &subScopes, const Scope *scope) {
    for (const Node *g : subScopes.globals()) {
      for (const Scope *s = scope; s && s->kind != Scope::Global; s = s->parent)
        if (s->bindings.count(g->str))
          return true;
    }
    return false;
  }

  static bool hasTopLevelThis(const Node *n) {
    if (!n)
      return false;
    if (n->is(NodeType::ThisExpression))
      return true;
    if (n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
        n->is(NodeType::ClassDeclaration) || n->is(NodeType::ClassExpression))
      return false;
    bool found = false;
    forEachChild(n, [&](Node *c) { found |= hasTopLevelThis(c); });
    return found;
  }

  static bool isStrictBody(const std::vector<Node *> &stmts) {
    for (const Node *s : stmts) {
      if (s->is(NodeType::ExpressionStatement) && s->has(kDirective)) {
        if (s->str == "use strict")
          return true;
      } else {
        break;
      }
    }
    return false;
  }

  const Scope *scopeForNode(const Node *n, const Scope *fallback) const {
    for (const Scope &s : scopes->scopes)
      if (s.node == n)
        return &s;
    return fallback;
  }

  Node *appendAndImport(const AST &sub, const Node *root) {
    if (ast.source.empty() || ast.source.back() != '\n')
      ast.source.push_back('\n');
    uint32_t base = uint32_t(ast.source.size());
    ast.source += sub.source;
    return importTree(ast, root, base);
  }

  /// Whether `callee` is a Function constructor expression:
  ///   - global `Function`
  ///   - `(function(){}).constructor` / `(()=>{}).constructor`
  ///   - `[]["filter"]["constructor"]` / `[]["flat"]["constructor"]` / etc. (JSFuck)
  ///   - `""["constructor"]["constructor"]` / `[]['constructor']['constructor']` / etc.
  bool isFunctionConstructor(const Node *callee) {
    if (!callee)
      return false;
    if (callee->is(NodeType::Identifier) && callee->str == "Function" && !scopes->bindingOf(callee))
      return true;
    if (!callee->is(NodeType::MemberExpression) || callee->has(kOptional))
      return false;
    auto keyIs = [&](const Node *m, StringRef want) -> bool {
      if (!m->has(kComputed))
        return m->b->is(NodeType::Identifier) && m->b->str == want;
      if (auto s = evalToString(m->b))
        return *s == want;
      return false;
    };
    if (!keyIs(callee, "constructor"))
      return false;
    const Node *obj = callee->a;
    if (obj->is(NodeType::FunctionExpression) || obj->is(NodeType::ArrowFunctionExpression))
      return true;
    if (obj->is(NodeType::MemberExpression) && !obj->has(kOptional)) {
      if (keyIs(obj, "constructor")) {
        // e.g. ""["constructor"]["constructor"], []["constructor"]["constructor"], (0)["constructor"]["constructor"]
        const Node *base = obj->a;
        return base->is(NodeType::Literal) || base->is(NodeType::ArrayExpression) ||
               base->is(NodeType::ObjectExpression) || isSelfContained(base);
      }
      // e.g. []["filter"]["constructor"], []["flat"]["constructor"], ""["trim"]["constructor"]
      std::optional<std::string> meth = !obj->has(kComputed) && obj->b->is(NodeType::Identifier)
                                            ? std::optional<std::string>(obj->b->str)
                                            : evalToString(obj->b);
      if (meth && !meth->empty()) {
        const Node *base = obj->a;
        if (base->is(NodeType::ArrayExpression) || base->is(NodeType::ObjectExpression) ||
            (base->is(NodeType::Literal) && base->literalKind() != LiteralKind::Null)) {
          // Verify the property is a known prototype method name
          static const std::set<std::string> knownMethods = {
              "filter", "flat", "fill", "find", "map", "sort", "slice", "splice", "join", "concat", "push", "pop",
              "shift", "unshift", "entries", "indexOf", "includes", "forEach", "reverse", "toString", "valueOf",
              "trim", "split", "replace", "charAt", "charCodeAt", "substr", "substring", "italics", "fontcolor",
              "bold", "link", "sub", "sup", "big", "small", "strike", "fixed", "blink"};
          if (knownMethods.count(*meth))
            return true;
        }
      }
    }
    return false;
  }

  /// Whether `callee` is `(function() { return eval; })()` (JSFuck indirect eval).
  bool isEvalReturnIIFE(const Node *n) const {
    if (!n || !n->is(NodeType::CallExpression) || !n->list.empty())
      return false;
    const Node *fn = n->a;
    if (!fn->is(NodeType::FunctionExpression) && !fn->is(NodeType::ArrowFunctionExpression))
      return false;
    if (!fn->list.empty())
      return false;
    const Node *ret = nullptr;
    if (fn->has(kExpression))
      ret = fn->d;
    else if (fn->d->list.size() == 1 && fn->d->list[0]->is(NodeType::ReturnStatement))
      ret = fn->d->list[0]->a;
    return ret && ret->is(NodeType::Identifier) && ret->str == "eval" && !scopes->bindingOf(ret);
  }

  Node *visitStmt(Node *n, const Scope *scope, bool strict) {
    if (!n)
      return nullptr;
    if (n->is(NodeType::ExpressionStatement) && !n->has(kDirective)) {
      // Direct `eval(expr);` or `(function(){ return eval; })()(expr);` in statement position
      bool isDirectEval = n->a->is(NodeType::CallExpression) && !n->a->has(kOptional) && n->a->list.size() == 1 &&
                          !n->a->list[0]->is(NodeType::SpreadElement) &&
                          ((n->a->a->is(NodeType::Identifier) && n->a->a->str == "eval" && !scopes->bindingOf(n->a->a)) ||
                           isEvalReturnIIFE(n->a->a));
      if (isDirectEval) {
        if (auto code = evalToString(n->a->list[0])) {
          if (code->size() <= (4u << 20)) {
            ParseOptions po;
            po.module = false;
            auto parsed = parse(*code, po);
            if (parsed) {
              Node *prog = appendAndImport(**parsed, (*parsed)->root);
              Node *block = ast.make(NodeType::BlockStatement, prog->start);
              block->end = prog->end;
              block->list = std::move(prog->list);
              if (!Folder::declaresLexically(block) && !isStrictBody(block->list))
                block->flags |= kSynthetic;
              ++stats.unpacked;
              changed = true;
              return block;
            }
            llvm::consumeError(parsed.takeError());
          }
        }
      }
      // JSFuck IIFE: `[]["filter"]["constructor"](code)()` directly in statement position
      if (n->a->is(NodeType::CallExpression) && !n->a->has(kOptional) && n->a->list.empty() &&
          n->a->a->is(NodeType::CallExpression) && !n->a->a->has(kOptional) &&
          isFunctionConstructor(n->a->a->a) && n->a->a->list.size() == 1 &&
          !n->a->a->list[0]->is(NodeType::SpreadElement)) {
        if (auto code = evalToString(n->a->a->list[0])) {
          if (code->find("return this") == std::string::npos && code->size() <= (4u << 20)) {
            ParseOptions po;
            po.module = false;
            auto parsed = parse(*code, po);
            if (parsed) {
              auto subScopes = analyzeScopes(**parsed);
              // Only splice directly if there is no top-level `return` statement
              bool hasTopReturn = false;
              std::function<void(const Node *)> findRet = [&](const Node *x) {
                if (!x || hasTopReturn || x->is(NodeType::FunctionDeclaration) ||
                    x->is(NodeType::FunctionExpression) || x->is(NodeType::ArrowFunctionExpression))
                  return;
                if (x->is(NodeType::ReturnStatement)) {
                  hasTopReturn = true;
                  return;
                }
                forEachChild(x, [&](Node *c) { findRet(c); });
              };
              findRet((*parsed)->root);
              if (!hasTopReturn && !shadowedIn(*subScopes, scope) && !(strict && hasTopLevelThis((*parsed)->root))) {
                Node *prog = appendAndImport(**parsed, (*parsed)->root);
                Node *block = ast.make(NodeType::BlockStatement, prog->start);
                block->end = prog->end;
                block->list = std::move(prog->list);
                if (!Folder::declaresLexically(block) && !isStrictBody(block->list))
                  block->flags |= kSynthetic;
                ++stats.unpacked;
                changed = true;
                return block;
              }
            } else {
              llvm::consumeError(parsed.takeError());
            }
          }
        }
      }
    }
    return visitNode(n, scope, strict);
  }

  Node *visitNode(Node *n, const Scope *scope, bool strict) {
    if (!n)
      return nullptr;
    const Scope *childScope = scopeForNode(n, scope);
    bool childStrict = strict;
    if (n->is(NodeType::ClassDeclaration) || n->is(NodeType::ClassExpression))
      childStrict = true;
    else if ((n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
              n->is(NodeType::ArrowFunctionExpression)) &&
             !n->has(kExpression) && n->d && isStrictBody(n->d->list))
      childStrict = true;
    else if (n->is(NodeType::Program) && (ast.root->str == "module" || isStrictBody(n->list)))
      childStrict = true;

    // Recurse into children first (bottom-up)
    auto visitSlot = [&](Node *&c, bool stmtList) {
      if (c)
        c = stmtList ? visitStmt(c, childScope, childStrict) : visitNode(c, childScope, childStrict);
    };
    bool isStmtList = n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
                      n->is(NodeType::StaticBlock);
    visitSlot(n->a, false);
    visitSlot(n->b, n->is(NodeType::IfStatement));
    visitSlot(n->c, n->is(NodeType::IfStatement));
    visitSlot(n->d, n->is(NodeType::WhileStatement) || n->is(NodeType::DoWhileStatement) ||
                        n->is(NodeType::ForStatement) || n->is(NodeType::ForInStatement) ||
                        n->is(NodeType::ForOfStatement) || n->is(NodeType::LabeledStatement) ||
                        n->is(NodeType::WithStatement));
    for (Node *&c : n->list)
      visitSlot(c, isStmtList);
    for (Node *&c : n->list2)
      visitSlot(c, false);
    if (isStmtList)
      Folder::spliceSynthetic(n->list);

    // 1. Expression-position `eval(expr)` -> single expression
    if (n->is(NodeType::CallExpression) && !n->has(kOptional) && n->a->is(NodeType::Identifier) &&
        n->a->str == "eval" && !scopes->bindingOf(n->a) && n->list.size() == 1 &&
        !n->list[0]->is(NodeType::SpreadElement)) {
      if (auto code = evalToString(n->list[0])) {
        if (code->size() <= (1u << 20)) {
          ParseOptions po;
          po.module = false;
          auto parsed = parse(*code, po);
          if (parsed) {
            Node *r = (*parsed)->root;
            if (r->list.size() == 1 && r->list[0]->is(NodeType::ExpressionStatement) && !r->list[0]->has(kDirective)) {
              Node *expr = appendAndImport(**parsed, r->list[0]->a);
              ++stats.unpacked;
              changed = true;
              return expr;
            }
          } else {
            llvm::consumeError(parsed.takeError());
          }
        }
      }
    }

    // 2. `new Function(p1, ..., body)` / `Function(...)` / JSFuck `[]["filter"]["constructor"](...)`
    if ((n->is(NodeType::NewExpression) || (n->is(NodeType::CallExpression) && !n->has(kOptional))) &&
        isFunctionConstructor(n->a) && !n->list.empty() &&
        llvm::none_of(n->list, [](const Node *a) { return a->is(NodeType::SpreadElement); })) {
      std::vector<std::string> parts;
      bool allStr = true;
      for (const Node *a : n->list) {
        if (auto s = evalToString(a))
          parts.push_back(std::move(*s));
        else {
          allStr = false;
          break;
        }
      }
      if (allStr) {
        std::string body = parts.back();
        // Leave global-this probes (`{}.constructor("return this")`) intact.
        if (body.find("return this") == std::string::npos && body.size() <= (4u << 20)) {
          std::string params;
          for (size_t i = 0; i + 1 < parts.size(); ++i) {
            if (i)
              params += ", ";
            params += parts[i];
          }
          std::string src = "(function(" + params + ") {\n" + body + "\n})";
          ParseOptions po;
          po.module = false;
          auto parsed = parse(src, po);
          if (parsed) {
            Node *r = (*parsed)->root;
            if (r->list.size() == 1 && r->list[0]->is(NodeType::ExpressionStatement) &&
                r->list[0]->a->is(NodeType::FunctionExpression)) {
              auto subScopes = analyzeScopes(**parsed);
              Node *fnExpr = r->list[0]->a;
              if (!shadowedIn(*subScopes, childScope) && !(childStrict && hasTopLevelThis(fnExpr->d))) {
                Node *imported = appendAndImport(**parsed, fnExpr);
                ++stats.unpacked;
                changed = true;
                return imported;
              }
            }
          } else {
            llvm::consumeError(parsed.takeError());
          }
        }
      }
    }

    // 3. `setTimeout(codeStr, ...)` / `setInterval(codeStr, ...)` -> `setTimeout(function() { code }, ...)`
    if (n->is(NodeType::CallExpression) && !n->has(kOptional) && n->a->is(NodeType::Identifier) &&
        (n->a->str == "setTimeout" || n->a->str == "setInterval") && !scopes->bindingOf(n->a) && !n->list.empty() &&
        !n->list[0]->is(NodeType::SpreadElement)) {
      if (auto code = evalToString(n->list[0])) {
        if (code->size() <= (1u << 20)) {
          std::string src = "(function() {\n" + *code + "\n})";
          ParseOptions po;
          po.module = false;
          auto parsed = parse(src, po);
          if (parsed) {
            Node *r = (*parsed)->root;
            if (r->list.size() == 1 && r->list[0]->is(NodeType::ExpressionStatement) &&
                r->list[0]->a->is(NodeType::FunctionExpression)) {
              auto subScopes = analyzeScopes(**parsed);
              Node *fnExpr = r->list[0]->a;
              if (!shadowedIn(*subScopes, childScope) && !(childStrict && hasTopLevelThis(fnExpr->d))) {
                n->list[0] = appendAndImport(**parsed, fnExpr);
                ++stats.unpacked;
                changed = true;
              }
            }
          } else {
            llvm::consumeError(parsed.takeError());
          }
        }
      }
    }

    return n;
  }
};

} // namespace

DeobfuscateStats kraftwerk::js::deobfuscate(AST &ast, const DeobfuscateOptions &opts, std::string *irDump,
                                            std::string *vmIRDump) {
  DeobfuscateStats stats;
  bool dumpedIR = false;
  for (int unpackRound = 0; unpackRound < 6; ++unpackRound) {
    if (opts.strings) { // the interpreter recurses: on the large stack
      DeobfuscateStats strScratch;
      runWithLargeStack([&] { StringArrayDecoder(ast, strScratch).run(); });
      stats.decoded += strScratch.decoded;
      stats.decoders += strScratch.decoders;
      stats.machineryRemoved |= strScratch.machineryRemoved;
      if (unpackRound == 0 && stats.decodeNote.empty())
        stats.decodeNote = strScratch.decodeNote;
    }
    // Folding feeds proxies (split strings inside proxy objects), proxies feed
    // folding (dead-code injection), unflattening, and protection recognisers;
    // repeat while something changes.
    for (int round = 0; round < 16; ++round) {
      bool changed = false;
      if (opts.fold) {
        DeobfuscateStats scratch;
        DeobfuscateOptions foldOnly;
        foldOnly.normalizeLiterals = false;
        auto sc = analyzeScopes(ast);
        std::string *dump = (!dumpedIR && irDump) ? irDump : nullptr;
        dumpedIR |= (dump != nullptr);
        Folder f(ast, *sc, foldOnly, scratch, dump);
        runWithLargeStack([&] {
          for (Node *&s : ast.root->list)
            s = f.visit(s);
          Folder::spliceSynthetic(ast.root->list);
        });
        stats.deadBranches += scratch.deadBranches;
        stats.folded += scratch.folded;
        if (scratch.folded || scratch.deadBranches)
          changed = true;
      }
      if (opts.proxies)
        changed |= ProxyInliner(ast, stats).run();
      if (opts.fold)
        changed |= propagateSSAConstants(ast, stats);
      if (opts.unflatten) {
        changed |= Unflattener(ast, stats).run();
        changed |= StateUnflattener(ast, stats).run();
      }
      if (opts.protections)
        changed |= ProtectionRemover(ast, opts, stats).run();
      if (opts.devirtualize)
        changed |= devirtualizeJSVMs(ast, stats, vmIRDump);
#ifdef KRAFTWERK_HAVE_SIMBA
      if (opts.mba)
        changed |= Int32Bridge(ast, stats).run();
#endif
      if (!changed)
        break;
    }
    if (!opts.unpack || !Unpacker(ast, stats).run())
      break;
  }
  auto scopes = analyzeScopes(ast);
  Folder f(ast, *scopes, opts, stats, dumpedIR ? nullptr : irDump);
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
