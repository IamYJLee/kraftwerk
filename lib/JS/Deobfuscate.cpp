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
#include "kraftwerk/JS/Printer.h"
#include "kraftwerk/JS/Scope.h"
#include "kraftwerk/JS/Semantics.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>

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
      if (!n->has(kComputed) && stringKey(n->a))
        toName(n->a);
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

  /// A literal written with escapes or in another radix: printed plainly.
  void normalize(Node *n) {
    if (!opts.normalizeLiterals || n->str.empty())
      return;
    if (n->literalKind() == LiteralKind::String) {
      std::string plain = quoteJSString(n->ustr);
      // escapes other than quotes and backslashes: print the value plainly
      bool escaped = false;
      for (size_t i = 1; i + 1 < n->str.size(); ++i)
        if (n->str[i] == '\\' && i + 1 < n->str.size() - 1 && n->str[i + 1] != '\\' && n->str[i + 1] != '\'' &&
            n->str[i + 1] != '"')
          escaped = true;
      if (escaped && plain != n->str) {
        n->str.clear();
        ++stats.literals;
      }
    } else if (n->literalKind() == LiteralKind::Number) {
      if (n->str != numberToString(n->num) && std::isfinite(n->num)) {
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
    if (n->is(NodeType::Literal))
      normalize(n);
    else
      visitChildren(n);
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

DeobfuscateStats kraftwerk::js::deobfuscate(AST &ast, const ScopeInfo &scopes, const DeobfuscateOptions &opts,
                                            std::string *irDump) {
  DeobfuscateStats stats;
  Folder f(ast, scopes, opts, stats, irDump);
  for (Node *&s : ast.root->list)
    s = f.visit(s);
  return stats;
}
