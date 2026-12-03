//===- SSA.cpp - Function-level js dialect SSA lowering & cleanup ---------===//

#include "kraftwerk/JS/SSA.h"
#include "kraftwerk/Dialect/JS/JSDialect.h"
#include "kraftwerk/Dialect/JS/JSOps.h"
#include "kraftwerk/JS/Parser.h"
#include "kraftwerk/JS/Semantics.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <functional>
#include <map>
#include <set>

using namespace kraftwerk;
using namespace kraftwerk::js;
using namespace mlir;

namespace {

/// Whether scope `s` or an ancestor is `ancestor`.
bool withinScope(const Scope *s, const Scope *ancestor) {
  for (; s; s = s->parent)
    if (s == ancestor)
      return true;
  return false;
}

/// Bindings that are captured by a nested function (referenced from an inner
/// function scope) or reachable by name (eval/with).
std::set<const Binding *> findCapturedBindings(const ScopeInfo &scopes) {
  std::set<const Binding *> captured;
  auto fnScopeOf = [](const Scope *s) -> const Scope * {
    while (s && s->kind != Scope::Function && s->kind != Scope::Global && s->kind != Scope::Module)
      s = s->parent;
    return s;
  };
  for (const Binding &b : scopes.allBindings()) {
    if (b.dynamic || b.global || b.exported) {
      captured.insert(&b);
      continue;
    }
    const Scope *declFn = fnScopeOf(b.scope);
    for (const Node *r : b.refs) {
      // Find the innermost scope enclosing r
      const Scope *refScope = nullptr;
      for (const Scope &sc : scopes.scopes)
        if (sc.node && r->start >= sc.node->start && r->end <= sc.node->end)
          if (!refScope || (sc.node->start >= refScope->node->start && sc.node->end <= refScope->node->end))
            refScope = &sc;
      if (refScope && fnScopeOf(refScope) != declFn) {
        captured.insert(&b);
        break;
      }
    }
  }
  return captured;
}

class FunctionLowerer {
public:
  FunctionLowerer(MLIRContext &ctx, ModuleOp mod, const ScopeInfo &scopes,
                  const std::set<const Binding *> &captured)
      : ctx(ctx), mod(mod), scopes(scopes), captured(captured), b(&ctx),
        valTy(jsir::ValueType::get(&ctx)) {}

  void lowerFunction(const Node *fn, const std::string &name) {
    if (!fn || fn->has(kAsync) || fn->has(kGenerator))
      return;
    // Collect simple parameter bindings
    std::vector<const Binding *> params;
    for (const Node *p : fn->list) {
      if (!p->is(NodeType::Identifier))
        return;
      const Binding *pb = scopes.bindingOf(p);
      if (!pb)
        return;
      params.push_back(pb);
    }
    b.setInsertionPointToEnd(mod.getBody());
    Location loc = b.getUnknownLoc();
    SmallVector<Type> argTypes(params.size(), valTy);
    auto funcOp = func::FuncOp::create(b, loc, name, b.getFunctionType(argTypes, {valTy}));
    Block *entry = funcOp.addEntryBlock();
    b.setInsertionPointToEnd(entry);
    env.clear();
    loopStack.clear();
    ok = true;
    for (size_t i = 0; i < params.size(); ++i) {
      Value arg = entry->getArgument(unsigned(i));
      if (captured.count(params[i]))
        jsir::EnvSetOp::create(b, loc, params[i]->name, arg);
      else
        env[params[i]] = arg;
    }
    if (fn->has(kExpression)) {
      Value r = lowerExpr(fn->d);
      if (ok)
        func::ReturnOp::create(b, loc, r);
    } else if (fn->d && fn->d->is(NodeType::BlockStatement)) {
      lowerStmtList(fn->d->list);
      if (ok && !terminated())
        func::ReturnOp::create(b, loc, undef());
    } else {
      ok = false;
    }
    if (!ok) {
      funcOp->erase();
      return;
    }
    // Ensure every block has a terminator
    for (Block &blk : funcOp.getBody()) {
      if (blk.empty() || !blk.back().hasTrait<OpTrait::IsTerminator>()) {
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToEnd(&blk);
        func::ReturnOp::create(b, loc, undef());
      }
    }
  }

private:
  MLIRContext &ctx;
  ModuleOp mod;
  const ScopeInfo &scopes;
  const std::set<const Binding *> &captured;
  OpBuilder b;
  Type valTy;
  std::map<const Binding *, Value> env; // current SSA value per uncaptured local
  struct LoopTargets {
    Block *condBlock;
    Block *exitBlock;
    std::vector<const Binding *> phiVars;
  };
  std::vector<LoopTargets> loopStack;
  bool ok = true;
  int64_t leafCounter = 0;

  bool terminated() const {
    Block *cur = b.getInsertionBlock();
    return cur && !cur->empty() && cur->back().hasTrait<OpTrait::IsTerminator>();
  }

  Value undef() {
    return jsir::ConstantOp::create(b, b.getUnknownLoc(), valTy, jsir::valueAttr(&ctx, JsValue::undefined()));
  }

  Value strConst(StringRef s) {
    return jsir::ConstantOp::create(b, b.getUnknownLoc(), valTy, jsir::valueAttr(&ctx, JsValue::fromString(toU16(s))));
  }

  Value readBinding(const Binding *bind, StringRef fallbackName) {
    Location loc = b.getUnknownLoc();
    if (!bind || captured.count(bind))
      return jsir::EnvGetOp::create(b, loc, valTy, bind ? bind->name : fallbackName);
    auto it = env.find(bind);
    if (it != env.end())
      return it->second;
    return undef();
  }

  void writeBinding(const Binding *bind, StringRef fallbackName, Value v) {
    Location loc = b.getUnknownLoc();
    if (!bind || captured.count(bind)) {
      jsir::EnvSetOp::create(b, loc, bind ? bind->name : fallbackName, v);
      return;
    }
    env[bind] = v;
  }

  /// Collects uncaptured locals written anywhere inside `n`.
  void collectWrittenLocals(const Node *n, std::set<const Binding *> &out) {
    if (!n)
      return;
    if (n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
        n->is(NodeType::ArrowFunctionExpression))
      return;
    if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
      if (const Binding *bind = scopes.bindingOf(n->a); bind && !captured.count(bind))
        out.insert(bind);
    if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier))
      if (const Binding *bind = scopes.bindingOf(n->a); bind && !captured.count(bind))
        out.insert(bind);
    forEachChild(n, [&](Node *c) { collectWrittenLocals(c, out); });
  }

  Value lowerExpr(const Node *n) {
    if (!ok || !n)
      return undef();
    Location loc = b.getUnknownLoc();
    switch (n->type) {
    case NodeType::Literal:
      switch (n->literalKind()) {
      case LiteralKind::String:
        return jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::fromString(n->ustr)));
      case LiteralKind::Number:
        return jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::fromNumber(n->num)));
      case LiteralKind::Boolean:
        return jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::fromBool(n->num != 0)));
      case LiteralKind::Null:
        return jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::null()));
      default:
        return jsir::LeafOp::create(b, loc, valTy, leafCounter++, "object");
      }
    case NodeType::Identifier:
      if (n->str == "undefined" && !scopes.bindingOf(n))
        return undef();
      return readBinding(scopes.bindingOf(n), n->str);
    case NodeType::ThisExpression:
      return jsir::EnvGetOp::create(b, loc, valTy, "this");
    case NodeType::UnaryExpression:
      if (n->str == "delete") {
        if (n->a->is(NodeType::MemberExpression)) {
          Value obj = lowerExpr(n->a->a);
          Value key = n->a->has(kComputed) ? lowerExpr(n->a->b) : strConst(n->a->b->str);
          return jsir::DeletePropOp::create(b, loc, valTy, obj, key);
        }
        return jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::fromBool(true)));
      }
      return jsir::UnaryOp::create(b, loc, valTy, n->str, lowerExpr(n->a));
    case NodeType::BinaryExpression:
      if (n->str == "in" || n->str == "instanceof") {
        (void)lowerExpr(n->a);
        (void)lowerExpr(n->b);
        return jsir::LeafOp::create(b, loc, valTy, leafCounter++, "");
      }
      return jsir::BinaryOp::create(b, loc, valTy, n->str, lowerExpr(n->a), lowerExpr(n->b));
    case NodeType::LogicalExpression: {
      Value l = lowerExpr(n->a);
      Value r = lowerExpr(n->b);
      return jsir::LogicalOp::create(b, loc, valTy, n->str, l, r);
    }
    case NodeType::ConditionalExpression: {
      Value c = lowerExpr(n->a);
      Value t = lowerExpr(n->b);
      Value f = lowerExpr(n->c);
      return jsir::ConditionalOp::create(b, loc, valTy, c, t, f);
    }
    case NodeType::SequenceExpression: {
      Value v = undef();
      for (const Node *e : n->list)
        v = lowerExpr(e);
      return v;
    }
    case NodeType::MemberExpression: {
      if (n->has(kOptional) || n->b->is(NodeType::PrivateIdentifier))
        return jsir::LeafOp::create(b, loc, valTy, leafCounter++, "");
      Value obj = lowerExpr(n->a);
      Value key = n->has(kComputed) ? lowerExpr(n->b) : strConst(n->b->str);
      return jsir::GetPropOp::create(b, loc, valTy, obj, key);
    }
    case NodeType::AssignmentExpression: {
      StringRef op = n->str;
      if (n->a->is(NodeType::Identifier)) {
        const Binding *bind = scopes.bindingOf(n->a);
        Value rhs = lowerExpr(n->b);
        if (op != "=" && op != "&&=" && op != "||=" && op != "?\?=")
          rhs = jsir::BinaryOp::create(b, loc, valTy, op.drop_back(), readBinding(bind, n->a->str), rhs);
        writeBinding(bind, n->a->str, rhs);
        return rhs;
      }
      if (n->a->is(NodeType::MemberExpression) && !n->a->has(kOptional)) {
        Value obj = lowerExpr(n->a->a);
        Value key = n->a->has(kComputed) ? lowerExpr(n->a->b) : strConst(n->a->b->str);
        Value rhs = lowerExpr(n->b);
        if (op != "=" && op != "&&=" && op != "||=" && op != "?\?=")
          rhs = jsir::BinaryOp::create(b, loc, valTy, op.drop_back(),
                                       jsir::GetPropOp::create(b, loc, valTy, obj, key), rhs);
        jsir::SetPropOp::create(b, loc, obj, key, rhs);
        return rhs;
      }
      ok = false;
      return undef();
    }
    case NodeType::UpdateExpression: {
      Value one = jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::fromNumber(1)));
      StringRef binOp = n->str == "++" ? "+" : "-";
      if (n->a->is(NodeType::Identifier)) {
        const Binding *bind = scopes.bindingOf(n->a);
        Value oldV = readBinding(bind, n->a->str);
        Value newV = jsir::BinaryOp::create(b, loc, valTy, binOp, oldV, one);
        writeBinding(bind, n->a->str, newV);
        return n->has(kPrefix) ? newV : oldV;
      }
      if (n->a->is(NodeType::MemberExpression)) {
        Value obj = lowerExpr(n->a->a);
        Value key = n->a->has(kComputed) ? lowerExpr(n->a->b) : strConst(n->a->b->str);
        Value oldV = jsir::GetPropOp::create(b, loc, valTy, obj, key);
        Value newV = jsir::BinaryOp::create(b, loc, valTy, binOp, oldV, one);
        jsir::SetPropOp::create(b, loc, obj, key, newV);
        return n->has(kPrefix) ? newV : oldV;
      }
      ok = false;
      return undef();
    }
    case NodeType::ArrayExpression: {
      SmallVector<Value> elems;
      for (const Node *e : n->list) {
        if (e && e->is(NodeType::SpreadElement)) {
          ok = false;
          return undef();
        }
        elems.push_back(e ? lowerExpr(e) : undef());
      }
      return jsir::ArrayOp::create(b, loc, valTy, elems);
    }
    case NodeType::ObjectExpression: {
      SmallVector<Value> kv;
      for (const Node *p : n->list) {
        if (!p->is(NodeType::Property) || p->str != "init") {
          ok = false;
          return undef();
        }
        Value k = p->has(kComputed)                       ? lowerExpr(p->a)
                  : p->a->is(NodeType::Identifier)        ? strConst(p->a->str)
                  : p->a->is(NodeType::Literal) && p->a->literalKind() == LiteralKind::String
                      ? jsir::ConstantOp::create(b, loc, valTy, jsir::valueAttr(&ctx, JsValue::fromString(p->a->ustr)))
                      : lowerExpr(p->a);
        kv.push_back(k);
        kv.push_back(lowerExpr(p->b));
      }
      return jsir::ObjectOp::create(b, loc, valTy, kv);
    }
    case NodeType::CallExpression: {
      if (n->has(kOptional)) {
        ok = false;
        return undef();
      }
      Value callee, thisVal;
      if (n->a->is(NodeType::MemberExpression) && !n->a->has(kOptional)) {
        thisVal = lowerExpr(n->a->a);
        Value key = n->a->has(kComputed) ? lowerExpr(n->a->b) : strConst(n->a->b->str);
        callee = jsir::GetPropOp::create(b, loc, valTy, thisVal, key);
      } else {
        thisVal = undef();
        callee = lowerExpr(n->a);
      }
      SmallVector<Value> args;
      for (const Node *a : n->list) {
        if (a->is(NodeType::SpreadElement)) {
          ok = false;
          return undef();
        }
        args.push_back(lowerExpr(a));
      }
      return jsir::CallOp::create(b, loc, valTy, callee, thisVal, args);
    }
    case NodeType::NewExpression: {
      Value callee = lowerExpr(n->a);
      SmallVector<Value> args;
      for (const Node *a : n->list) {
        if (a->is(NodeType::SpreadElement)) {
          ok = false;
          return undef();
        }
        args.push_back(lowerExpr(a));
      }
      return jsir::NewOp::create(b, loc, valTy, callee, args);
    }
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression: {
      std::string cname = n->a ? n->a->str : ("closure_" + std::to_string(n->start));
      return jsir::ClosureOp::create(b, loc, valTy, cname);
    }
    default:
      ok = false;
      return undef();
    }
  }

  void lowerStmtList(const std::vector<Node *> &stmts) {
    for (const Node *s : stmts) {
      if (!ok || terminated())
        return;
      lowerStmt(s);
    }
  }

  void lowerStmt(const Node *n) {
    if (!ok || !n || terminated())
      return;
    Location loc = b.getUnknownLoc();
    Region *region = b.getInsertionBlock()->getParent();
    switch (n->type) {
    case NodeType::EmptyStatement:
    case NodeType::DebuggerStatement:
    case NodeType::FunctionDeclaration:
      return;
    case NodeType::ExpressionStatement:
      (void)lowerExpr(n->a);
      return;
    case NodeType::VariableDeclaration:
      for (const Node *d : n->list) {
        if (!d->a->is(NodeType::Identifier)) {
          ok = false;
          return;
        }
        const Binding *bind = scopes.bindingOf(d->a);
        Value init = d->b ? lowerExpr(d->b) : undef();
        writeBinding(bind, d->a->str, init);
      }
      return;
    case NodeType::BlockStatement:
      lowerStmtList(n->list);
      return;
    case NodeType::ReturnStatement: {
      Value r = n->a ? lowerExpr(n->a) : undef();
      func::ReturnOp::create(b, loc, r);
      return;
    }
    case NodeType::ThrowStatement:
      jsir::ThrowOp::create(b, loc, lowerExpr(n->a));
      return;
    case NodeType::IfStatement: {
      Value condVal = lowerExpr(n->a);
      Value cond = jsir::ToBoolOp::create(b, loc, b.getI1Type(), condVal);
      auto savedEnv = env;
      std::set<const Binding *> modified;
      collectWrittenLocals(n->b, modified);
      collectWrittenLocals(n->c, modified);
      std::vector<const Binding *> phiVars(modified.begin(), modified.end());

      Block *thenBlk = new Block();
      Block *elseBlk = new Block();
      Block *mergeBlk = new Block();
      region->push_back(thenBlk);
      region->push_back(elseBlk);
      region->push_back(mergeBlk);
      for (size_t i = 0; i < phiVars.size(); ++i)
        mergeBlk->addArgument(valTy, loc);

      cf::CondBranchOp::create(b, loc, cond, thenBlk, ValueRange{}, elseBlk, ValueRange{});

      // Then
      b.setInsertionPointToEnd(thenBlk);
      env = savedEnv;
      lowerStmt(n->b);
      bool thenLive = !terminated();
      if (thenLive) {
        SmallVector<Value> args;
        for (const Binding *v : phiVars)
          args.push_back(env.count(v) ? env[v] : undef());
        cf::BranchOp::create(b, loc, mergeBlk, args);
      }

      // Else
      b.setInsertionPointToEnd(elseBlk);
      env = savedEnv;
      if (n->c)
        lowerStmt(n->c);
      bool elseLive = !terminated();
      if (elseLive) {
        SmallVector<Value> args;
        for (const Binding *v : phiVars)
          args.push_back(env.count(v) ? env[v] : undef());
        cf::BranchOp::create(b, loc, mergeBlk, args);
      }

      if (!thenLive && !elseLive) {
        mergeBlk->erase();
        return;
      }
      b.setInsertionPointToEnd(mergeBlk);
      env = savedEnv;
      for (size_t i = 0; i < phiVars.size(); ++i)
        env[phiVars[i]] = mergeBlk->getArgument(unsigned(i));
      return;
    }
    case NodeType::WhileStatement:
    case NodeType::ForStatement: {
      if (n->is(NodeType::ForStatement) && n->a) {
        if (n->a->is(NodeType::VariableDeclaration))
          lowerStmt(n->a);
        else
          (void)lowerExpr(n->a);
      }
      std::set<const Binding *> modified;
      collectWrittenLocals(n->d, modified);
      if (n->is(NodeType::ForStatement)) {
        collectWrittenLocals(n->b, modified);
        collectWrittenLocals(n->c, modified);
      } else {
        collectWrittenLocals(n->a, modified);
      }
      std::vector<const Binding *> phiVars(modified.begin(), modified.end());

      Block *condBlk = new Block();
      Block *bodyBlk = new Block();
      Block *exitBlk = new Block();
      region->push_back(condBlk);
      region->push_back(bodyBlk);
      region->push_back(exitBlk);
      for (size_t i = 0; i < phiVars.size(); ++i) {
        condBlk->addArgument(valTy, loc);
        exitBlk->addArgument(valTy, loc);
      }

      SmallVector<Value> entryArgs;
      for (const Binding *v : phiVars)
        entryArgs.push_back(env.count(v) ? env[v] : undef());
      cf::BranchOp::create(b, loc, condBlk, entryArgs);

      b.setInsertionPointToEnd(condBlk);
      for (size_t i = 0; i < phiVars.size(); ++i)
        env[phiVars[i]] = condBlk->getArgument(unsigned(i));
      const Node *testNode = n->is(NodeType::ForStatement) ? n->b : n->a;
      if (testNode) {
        Value cv = lowerExpr(testNode);
        Value c = jsir::ToBoolOp::create(b, loc, b.getI1Type(), cv);
        SmallVector<Value> exitArgs;
        for (const Binding *v : phiVars)
          exitArgs.push_back(env[v]);
        cf::CondBranchOp::create(b, loc, c, bodyBlk, ValueRange{}, exitBlk, exitArgs);
      } else {
        cf::BranchOp::create(b, loc, bodyBlk);
      }

      b.setInsertionPointToEnd(bodyBlk);
      loopStack.push_back({condBlk, exitBlk, phiVars});
      lowerStmt(n->d);
      if (ok && !terminated()) {
        if (n->is(NodeType::ForStatement) && n->c)
          (void)lowerExpr(n->c);
        SmallVector<Value> backArgs;
        for (const Binding *v : phiVars)
          backArgs.push_back(env.count(v) ? env[v] : undef());
        cf::BranchOp::create(b, loc, condBlk, backArgs);
      }
      loopStack.pop_back();

      b.setInsertionPointToEnd(exitBlk);
      for (size_t i = 0; i < phiVars.size(); ++i)
        env[phiVars[i]] = exitBlk->getArgument(unsigned(i));
      return;
    }
    case NodeType::BreakStatement:
    case NodeType::ContinueStatement: {
      if (n->a || loopStack.empty()) {
        ok = false;
        return;
      }
      const LoopTargets &lt = loopStack.back();
      Block *target = n->is(NodeType::BreakStatement) ? lt.exitBlock : lt.condBlock;
      SmallVector<Value> args;
      for (const Binding *v : lt.phiVars)
        args.push_back(env.count(v) ? env[v] : undef());
      cf::BranchOp::create(b, loc, target, args);
      return;
    }
    default:
      ok = false;
      return;
    }
  }
};

} // namespace

std::string kraftwerk::js::emitFunctionJSIR(const AST &ast, const ScopeInfo &scopes, bool optimize) {
  MLIRContext ctx;
  ctx.loadDialect<jsir::JSDialect, func::FuncDialect, cf::ControlFlowDialect>();
  ModuleOp mod = ModuleOp::create(UnknownLoc::get(&ctx));
  auto captured = findCapturedBindings(scopes);
  FunctionLowerer lowerer(ctx, mod, scopes, captured);
  unsigned anonIdx = 0;
  std::set<std::string> usedNames;
  auto uniqueName = [&](std::string base) {
    if (base.empty())
      base = "fn_" + std::to_string(++anonIdx);
    std::string nm = base;
    for (unsigned k = 2; !usedNames.insert(nm).second; ++k)
      nm = base + "_" + std::to_string(k);
    return nm;
  };
  std::function<void(const Node *)> walk = [&](const Node *n) {
    if (!n)
      return;
    if (n->is(NodeType::FunctionDeclaration) && n->a)
      lowerer.lowerFunction(n, uniqueName(n->a->str));
    else if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b &&
             (n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression)))
      lowerer.lowerFunction(n->b, uniqueName(n->a->str));
    forEachChild(n, [&](Node *c) { walk(c); });
  };
  runWithLargeStack([&] { walk(ast.root); });
  if (optimize) {
    PassManager pm(&ctx);
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    (void)pm.run(mod);
  }
  std::string out;
  llvm::raw_string_ostream os(out);
  mod.print(os);
  mod->erase();
  return out;
}

//===----------------------------------------------------------------------===//
// Sound SSA constant & copy propagation for uncaptured single-assignment locals
//===----------------------------------------------------------------------===//

namespace {

Node *makePrimLiteral(AST &ast, const JsValue &v, uint32_t pos) {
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

std::optional<JsValue> constantPrimitive(const Node *n, const ScopeInfo &scopes) {
  if (!n)
    return std::nullopt;
  if (n->is(NodeType::Literal)) {
    switch (n->literalKind()) {
    case LiteralKind::String: return JsValue::fromString(n->ustr);
    case LiteralKind::Number: return JsValue::fromNumber(n->num);
    case LiteralKind::Boolean: return JsValue::fromBool(n->num != 0);
    case LiteralKind::Null: return JsValue::null();
    default: return std::nullopt;
    }
  }
  if (n->is(NodeType::UnaryExpression) && n->str == "-" && n->a->is(NodeType::Literal) &&
      n->a->literalKind() == LiteralKind::Number)
    return JsValue::fromNumber(-n->a->num);
  if (n->is(NodeType::Identifier) && n->str == "undefined" && !scopes.bindingOf(n))
    return JsValue::undefined();
  return std::nullopt;
}

} // namespace

bool kraftwerk::js::propagateSSAConstants(AST &ast, DeobfuscateStats &stats) {
  auto scopes = analyzeScopes(ast);
  auto captured = findCapturedBindings(*scopes);

  // Collect writes and candidate single-assignment local declarations.
  std::set<const Binding *> written;
  std::map<const Binding *, const Node *> declNode;
  std::map<const Binding *, const Node *> declStmt;
  std::map<const Binding *, JsValue> constVal;
  std::map<const Binding *, const Binding *> copyOf;

  // Only propagate declarations whose variable is in a function/block (not
  // top-level Program globals/exports, where external code may read them, and
  // not human-written named constants: only obfuscated hex names or copies
  // inside functions that are dead after propagation).
  // Actually: inside functions, uncaptured single-assignment primitives used
  // ONLY inside the function can always be propagated if the name is an
  // obfuscator identifier (_0x...) OR if propagating folds into an operator/test!
  // Wait: to avoid touching clean human-written `const TAX_RATE = 0.2;` while
  // still propagating obfuscator temps (`_0x...` or single-use copies):
  auto isObfuscatedName = [](StringRef s) {
    return s.starts_with("_0x") || (s.size() >= 6 && s.contains("_0x"));
  };

  std::function<void(const Node *, const Node *)> scan = [&](const Node *n, const Node *parent) {
    if (!n)
      return;
    if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
      if (const Binding *b = scopes->bindingOf(n->a))
        written.insert(b);
    if ((n->is(NodeType::ForInStatement) || n->is(NodeType::ForOfStatement)) && n->a) {
      const Node *lhs = n->a->is(NodeType::VariableDeclaration) && !n->a->list.empty() ? n->a->list[0]->a : n->a;
      if (lhs && lhs->is(NodeType::Identifier))
        if (const Binding *b = scopes->bindingOf(lhs))
          written.insert(b);
    }
    if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b && parent &&
        parent->is(NodeType::VariableDeclaration)) {
      if (const Binding *b = scopes->bindingOf(n->a);
          b && b->decls.size() == 1 && !captured.count(b) && b->scope->kind != Scope::Global &&
          b->scope->kind != Scope::Module && isObfuscatedName(b->name)) {
        declNode[b] = n;
        declStmt[b] = parent;
        if (auto v = constantPrimitive(n->b, *scopes)) {
          constVal[b] = *v;
        } else if (n->b->is(NodeType::Identifier)) {
          if (const Binding *rhs = scopes->bindingOf(n->b);
              rhs && rhs != b && !captured.count(rhs) && rhs->decls.size() == 1 &&
              withinScope(b->scope, rhs->scope))
            copyOf[b] = rhs;
        }
      }
    }
    forEachChild(n, [&](Node *c) { scan(c, n); });
  };
  runWithLargeStack([&] { scan(ast.root, nullptr); });

  // Drop written bindings (and copies of written bindings)
  for (auto it = constVal.begin(); it != constVal.end();)
    it = written.count(it->first) ? constVal.erase(it) : std::next(it);
  for (auto it = copyOf.begin(); it != copyOf.end();)
    it = (written.count(it->first) || written.count(it->second)) ? copyOf.erase(it) : std::next(it);
  // Resolve chains of copies (A -> B -> C)
  for (auto &[b, rhs] : copyOf) {
    const Binding *cur = rhs;
    for (int hop = 0; hop < 8; ++hop) {
      if (auto it = copyOf.find(cur); it != copyOf.end())
        cur = it->second;
      else
        break;
    }
    rhs = cur;
  }
  // Only propagate bindings where EVERY reference strictly follows the declarator
  // in source order (guarantees no read before initialization via var hoisting).
  auto allRefsAfterDecl = [&](const Binding *b) {
    uint32_t declEnd = declNode[b]->end;
    for (const Node *r : b->refs)
      if (r->start < declEnd)
        return false;
    return true;
  };
  for (auto it = constVal.begin(); it != constVal.end();)
    it = allRefsAfterDecl(it->first) ? std::next(it) : constVal.erase(it);
  // Also ensure `copyOf` target name is never shadowed at any reference site.
  auto notShadowedAtRefs = [&](const Binding *b, const Binding *rhs) {
    for (const Node *r : b->refs) {
      const Scope *refScope = nullptr;
      for (const Scope &sc : scopes->scopes)
        if (sc.node && r->start >= sc.node->start && r->end <= sc.node->end)
          if (!refScope || (sc.node->start >= refScope->node->start && sc.node->end <= refScope->node->end))
            refScope = &sc;
      for (const Scope *s = refScope; s && s != rhs->scope; s = s->parent)
        if (s->bindings.count(rhs->name))
          return false;
    }
    return true;
  };
  for (auto it = copyOf.begin(); it != copyOf.end();)
    it = (allRefsAfterDecl(it->first) && notShadowedAtRefs(it->first, it->second)) ? std::next(it) : copyOf.erase(it);

  if (constVal.empty() && copyOf.empty())
    return false;

  bool changed = false;
  std::set<const Node *> deadDecls;
  std::function<void(Node *&)> rewrite = [&](Node *&n) {
    if (!n)
      return;
    // Skip declaration target identifiers themselves
    if (n->is(NodeType::VariableDeclarator)) {
      if (n->b)
        rewrite(n->b);
      return;
    }
    if (n->is(NodeType::Identifier)) {
      if (const Binding *b = scopes->bindingOf(n)) {
        if (auto it = constVal.find(b); it != constVal.end()) {
          Node *lit = makePrimLiteral(ast, it->second, n->start);
          lit->end = n->end;
          n = lit;
          ++stats.folded;
          changed = true;
          return;
        }
        if (auto it = copyOf.find(b); it != copyOf.end()) {
          Node *id = ast.make(NodeType::Identifier, n->start);
          id->str = it->second->name;
          id->end = n->end;
          n = id;
          ++stats.folded;
          changed = true;
          return;
        }
      }
      return;
    }
    for (Node **c : {&n->a, &n->b, &n->c, &n->d})
      if (*c)
        rewrite(*c);
    for (Node *&c : n->list)
      if (c)
        rewrite(c);
    for (Node *&c : n->list2)
      if (c)
        rewrite(c);
  };
  runWithLargeStack([&] {
    for (Node *&s : ast.root->list)
      rewrite(s);
  });

  // Remove declarators whose every reference was replaced
  for (auto &[b, _] : constVal)
    deadDecls.insert(declNode[b]);
  for (auto &[b, _] : copyOf)
    deadDecls.insert(declNode[b]);
  if (!deadDecls.empty()) {
    std::function<void(Node *)> prune = [&](Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::VariableDeclaration))
        llvm::erase_if(n->list, [&](Node *d) { return deadDecls.count(d) > 0; });
      forEachChild(n, [&](Node *c) { prune(c); });
      if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
          n->is(NodeType::StaticBlock))
        llvm::erase_if(n->list, [](Node *s) { return s && s->is(NodeType::VariableDeclaration) && s->list.empty(); });
    };
    runWithLargeStack([&] { prune(ast.root); });
    changed = true;
  }
  return changed;
}
