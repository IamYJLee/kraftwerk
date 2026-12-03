//===- VMDevirt.cpp - JavaScript VM devirtualisation via `vm` dialect -----===//

#include "kraftwerk/JS/VMDevirt.h"
#include "kraftwerk/Dialect/JS/JSDialect.h"
#include "kraftwerk/Dialect/JS/JSOps.h"
#include "kraftwerk/Dialect/VM/VMDialect.h"
#include "kraftwerk/JS/Interpreter.h"
#include "kraftwerk/JS/Parser.h"
#include "kraftwerk/JS/Scope.h"
#include "kraftwerk/JS/Semantics.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <vector>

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

/// Identifiers inside [n->start, n->end).
template <typename F> void idsIn(const ScopeInfo &scopes, const Node *n, F fn) {
  auto &ids = scopes.identifiers;
  auto it = std::lower_bound(ids.begin(), ids.end(), n->start, [](const Node *x, uint32_t o) { return x->start < o; });
  for (; it != ids.end() && (*it)->start < n->end; ++it)
    fn(*it);
}

/// Checks if an AST node is a pure primitive array literal (bytecode) of >= 3 elements.
bool isBytecodeArray(const Node *n) {
  if (!n || !n->is(NodeType::ArrayExpression) || n->list.size() < 3)
    return false;
  for (const Node *e : n->list) {
    if (!e)
      return false;
    if (e->is(NodeType::Literal) &&
        (e->literalKind() == LiteralKind::Number || e->literalKind() == LiteralKind::String))
      continue;
    if (e->is(NodeType::UnaryExpression) && e->str == "-" && e->a->is(NodeType::Literal) &&
        e->a->literalKind() == LiteralKind::Number)
      continue;
    return false;
  }
  return true;
}

/// Checks if a function looks like a VM interpreter: contains a loop with a
/// switch or computed call dispatch, and references no mutable outer state.
bool looksLikeInterpreter(const Node *fn, const ScopeInfo &scopes, const Binding *selfBinding,
                          const std::set<const Binding *> &constTables) {
  if (!fn || (!fn->is(NodeType::FunctionDeclaration) && !fn->is(NodeType::FunctionExpression) &&
              !fn->is(NodeType::ArrowFunctionExpression)))
    return false;
  if (fn->has(kAsync) || fn->has(kGenerator) || fn->has(kExpression) || fn->list.empty())
    return false;
  for (const Node *p : fn->list)
    if (!p->is(NodeType::Identifier))
      return false;
  const Scope *own = nullptr;
  for (const Scope &s : scopes.scopes)
    if (s.node == fn && s.kind == Scope::Function)
      own = &s;
  if (!own)
    return false;

  // Must not reference free variables other than self, constant tables, or builtin globals.
  bool freeOk = true;
  idsIn(scopes, fn, [&](const Node *id) {
    if (!freeOk)
      return;
    const Binding *b = scopes.bindingOf(id);
    if (!b) {
      if (!Interpreter::isBuiltinGlobal(id->str))
        freeOk = false;
      return;
    }
    if (withinScope(b->scope, own) || b == selfBinding || constTables.count(b))
      return;
    freeOk = false;
  });
  if (!freeOk)
    return false;

  // Must contain a loop with a switch or computed handler call inside it.
  bool hasDispatchLoop = false;
  std::function<void(const Node *, bool)> walk = [&](const Node *n, bool inLoop) {
    if (hasDispatchLoop || !n)
      return;
    if (n->is(NodeType::WhileStatement) || n->is(NodeType::ForStatement) || n->is(NodeType::DoWhileStatement)) {
      forEachChild(n, [&](Node *c) { walk(c, true); });
      return;
    }
    if (inLoop && n->is(NodeType::SwitchStatement) && n->list.size() >= 2) {
      hasDispatchLoop = true;
      return;
    }
    if (inLoop && n->is(NodeType::CallExpression) && n->a->is(NodeType::MemberExpression) && n->a->has(kComputed)) {
      hasDispatchLoop = true;
      return;
    }
    forEachChild(n, [&](Node *c) { walk(c, inLoop); });
  };
  walk(fn->d, false);
  return hasDispatchLoop;
}

//===----------------------------------------------------------------------===//
// Symbolic partial evaluator emitting `vm` + `js` dialect IR
//===----------------------------------------------------------------------===//

struct SymAbort {};

struct SymObj;

struct SymVal {
  enum Kind { Concrete, Symbolic, Obj } kind = Concrete;
  JsValue c;
  Value s;
  SymObj *o = nullptr;
  // Provenance when fetched from the bytecode array (for vm.insn emission)
  int64_t fetchedVip = -1;
  int64_t fetchedOp = -1;

  static SymVal undef() { return SymVal(); }
  static SymVal prim(JsValue v) {
    SymVal x;
    x.kind = Concrete;
    x.c = std::move(v);
    return x;
  }
  static SymVal num(double d) { return prim(JsValue::fromNumber(d)); }
  static SymVal str(std::u16string st) { return prim(JsValue::fromString(std::move(st))); }
  static SymVal boolean(bool b) { return prim(JsValue::fromBool(b)); }
  static SymVal sym(Value v) {
    SymVal x;
    x.kind = Symbolic;
    x.s = v;
    return x;
  }
  static SymVal obj(SymObj *ob) {
    SymVal x;
    x.kind = Obj;
    x.o = ob;
    return x;
  }
};

struct SymObj {
  enum Kind { Plain, Array, Function } kind = Plain;
  std::vector<SymVal> elems;
  std::map<std::u16string, SymVal> props;
  const Node *fn = nullptr;
  bool isBytecode = false;
  int64_t id = 0; // unique object ID (for state cloning across symbolic branches)
};

struct SymCompletion {
  enum Type { Normal, Return, Break, Continue } type = Normal;
  SymVal value;
  std::string label;
};

class JSSymbolicVM {
public:
  JSSymbolicVM(MLIRContext &ctx, OpBuilder &b, const ScopeInfo &scopes,
               const std::map<const Binding *, const Node *> &constTables)
      : ctx(ctx), b(b), scopes(scopes), constTables(constTables), valTy(jsir::ValueType::get(&ctx)) {}

  /// Runs `interpFn` with `argVals` (where user inputs are `SymVal::sym(...)`
  /// and bytecode is a concrete `SymObj` array with `isBytecode = true`).
  /// Returns the resulting `SymVal` and sets `insnsExecuted`.
  std::optional<SymVal> run(const Node *interpFn, uint32_t bytecodeOffset, const std::vector<SymVal> &argVals,
                            unsigned &insnsExecuted) {
    Location loc = b.getUnknownLoc();
    vm::EnterOp::create(b, loc, int64_t(interpFn->start), int64_t(bytecodeOffset));
    steps = 0;
    insns = 0;
    forkDepth = 0;
    aborted = false;
    frames.clear();
    // Global frame with constant helper tables (e.g. handler tables or bytecode globals)
    Frame glob;
    for (auto &[tb, init] : constTables) {
      if (auto v = buildConstValue(init))
        glob.vars[tb] = *v;
    }
    frames.push_back(std::move(glob));

    SymVal res = callFunction(interpFn, argVals);
    if (aborted || insns < 2)
      return std::nullopt;
    vm::ExitOp::create(b, loc, int64_t(insns));
    insnsExecuted = insns;
    return res;
  }

  /// Creates a concrete bytecode SymObj from an ArrayExpression literal.
  SymVal makeBytecodeArray(const Node *arrNode) {
    SymObj *o = allocObj(SymObj::Array);
    o->isBytecode = true;
    for (const Node *e : arrNode->list) {
      if (e->is(NodeType::Literal)) {
        if (e->literalKind() == LiteralKind::Number)
          o->elems.push_back(SymVal::num(e->num));
        else if (e->literalKind() == LiteralKind::String)
          o->elems.push_back(SymVal::str(e->ustr));
        else
          return SymVal::undef();
      } else if (e->is(NodeType::UnaryExpression) && e->str == "-" && e->a->is(NodeType::Literal) &&
                 e->a->literalKind() == LiteralKind::Number) {
        o->elems.push_back(SymVal::num(-e->a->num));
      } else {
        return SymVal::undef();
      }
    }
    return SymVal::obj(o);
  }

  SymVal makeArgArray(const std::vector<SymVal> &elems) {
    SymObj *o = allocObj(SymObj::Array);
    o->elems = elems;
    return SymVal::obj(o);
  }

private:
  struct Frame {
    std::map<const Binding *, SymVal> vars;
  };

  MLIRContext &ctx;
  OpBuilder &b;
  const ScopeInfo &scopes;
  const std::map<const Binding *, const Node *> &constTables;
  Type valTy;
  std::deque<SymObj> arena;
  std::vector<Frame> frames;
  unsigned steps = 0;
  unsigned insns = 0;
  unsigned forkDepth = 0;
  bool aborted = false;
  int64_t nextObjId = 1;
  int64_t lastVip = -1;
  int64_t lastOp = -1;

  static constexpr unsigned kMaxSteps = 60000;
  static constexpr unsigned kMaxInsns = 2000;
  static constexpr unsigned kMaxForkDepth = 6;

  void step() {
    if (++steps > kMaxSteps) {
      aborted = true;
    }
  }

  SymObj *allocObj(SymObj::Kind k) {
    if (arena.size() > 20000) {
      aborted = true;
      return nullptr;
    }
    arena.emplace_back();
    SymObj *o = &arena.back();
    o->kind = k;
    o->id = nextObjId++;
    return o;
  }

  /// Snapshot of all mutable objects & frames for symbolic branch forking.
  struct Snapshot {
    std::vector<Frame> frames;
    std::map<SymObj *, std::pair<std::vector<SymVal>, std::map<std::u16string, SymVal>>> objState;
    int64_t lastVip = -1, lastOp = -1;
  };

  Snapshot takeSnapshot() const {
    Snapshot snap;
    snap.frames = frames;
    snap.lastVip = lastVip;
    snap.lastOp = lastOp;
    for (const SymObj &o : arena)
      snap.objState[const_cast<SymObj *>(&o)] = {o.elems, o.props};
    return snap;
  }

  void restoreSnapshot(const Snapshot &snap) {
    frames = snap.frames;
    lastVip = snap.lastVip;
    lastOp = snap.lastOp;
    for (const auto &[ptr, st] : snap.objState) {
      ptr->elems = st.first;
      ptr->props = st.second;
    }
  }

  Value toMLIR(const SymVal &v) {
    if (v.kind == SymVal::Symbolic)
      return v.s;
    if (v.kind == SymVal::Concrete)
      return jsir::ConstantOp::create(b, b.getUnknownLoc(), valTy, jsir::valueAttr(&ctx, v.c));
    aborted = true;
    return jsir::ConstantOp::create(b, b.getUnknownLoc(), valTy, jsir::valueAttr(&ctx, JsValue::undefined()));
  }

  std::optional<SymVal> buildConstValue(const Node *n) {
    if (!n)
      return std::nullopt;
    if (n->is(NodeType::Literal)) {
      switch (n->literalKind()) {
      case LiteralKind::Number: return SymVal::num(n->num);
      case LiteralKind::String: return SymVal::str(n->ustr);
      case LiteralKind::Boolean: return SymVal::boolean(n->num != 0);
      case LiteralKind::Null: return SymVal::prim(JsValue::null());
      default: return std::nullopt;
      }
    }
    if (n->is(NodeType::FunctionExpression) || n->is(NodeType::ArrowFunctionExpression)) {
      SymObj *f = allocObj(SymObj::Function);
      if (!f)
        return std::nullopt;
      f->fn = n;
      return SymVal::obj(f);
    }
    if (n->is(NodeType::ArrayExpression)) {
      SymObj *a = allocObj(SymObj::Array);
      if (!a)
        return std::nullopt;
      a->isBytecode = isBytecodeArray(n);
      for (const Node *e : n->list) {
        auto v = buildConstValue(e);
        if (!v)
          return std::nullopt;
        a->elems.push_back(*v);
      }
      return SymVal::obj(a);
    }
    if (n->is(NodeType::ObjectExpression)) {
      SymObj *o = allocObj(SymObj::Plain);
      if (!o)
        return std::nullopt;
      for (const Node *p : n->list) {
        if (!p->is(NodeType::Property) || p->str != "init" || p->has(kComputed))
          return std::nullopt;
        std::u16string k;
        if (p->a->is(NodeType::Identifier))
          k = toU16(p->a->str);
        else if (p->a->is(NodeType::Literal) && p->a->literalKind() == LiteralKind::String)
          k = p->a->ustr;
        else if (p->a->is(NodeType::Literal) && p->a->literalKind() == LiteralKind::Number)
          k = toU16(numberToString(p->a->num));
        else
          return std::nullopt;
        auto v = buildConstValue(p->b);
        if (!v)
          return std::nullopt;
        o->props[k] = *v;
      }
      return SymVal::obj(o);
    }
    return std::nullopt;
  }

  SymVal *lookupSlot(const Binding *bind) {
    for (auto it = frames.rbegin(); it != frames.rend(); ++it) {
      auto f = it->vars.find(bind);
      if (f != it->vars.end())
        return &f->second;
    }
    return nullptr;
  }

  SymVal callFunction(const Node *fn, const std::vector<SymVal> &args) {
    if (aborted || frames.size() > 32) {
      aborted = true;
      return SymVal::undef();
    }
    Frame f;
    for (size_t i = 0; i < fn->list.size(); ++i) {
      if (!fn->list[i]->is(NodeType::Identifier)) {
        aborted = true;
        return SymVal::undef();
      }
      const Binding *pb = scopes.bindingOf(fn->list[i]);
      f.vars[pb] = i < args.size() ? args[i] : SymVal::undef();
    }
    frames.push_back(std::move(f));
    SymVal result = SymVal::undef();
    if (fn->has(kExpression)) {
      result = evalExpr(fn->d);
    } else if (fn->d && fn->d->is(NodeType::BlockStatement)) {
      // Hoist nested function declarations
      for (const Node *s : fn->d->list)
        if (s->is(NodeType::FunctionDeclaration) && s->a) {
          SymObj *fo = allocObj(SymObj::Function);
          if (fo) {
            fo->fn = s;
            frames.back().vars[scopes.bindingOf(s->a)] = SymVal::obj(fo);
          }
        }
      SymCompletion c = execBlock(fn->d->list, 0, {});
      if (c.type == SymCompletion::Return)
        result = c.value;
      else if (c.type != SymCompletion::Normal)
        aborted = true;
    } else {
      aborted = true;
    }
    frames.pop_back();
    return result;
  }

  SymVal evalBinaryOp(StringRef op, const SymVal &a, const SymVal &bVal) {
    if (aborted)
      return SymVal::undef();
    if (op == "in" || op == "instanceof") {
      aborted = true;
      return SymVal::undef();
    }
    if (a.kind == SymVal::Concrete && bVal.kind == SymVal::Concrete) {
      if (auto r = evalBinary(op, a.c, bVal.c)) {
        SymVal out = SymVal::prim(*r);
        // Propagate bytecode fetch provenance through decoding ops (e.g. `code[pc++] ^ key`)
        if (a.fetchedVip >= 0 && bVal.fetchedVip < 0) {
          out.fetchedVip = a.fetchedVip;
          out.fetchedOp = a.fetchedOp;
        } else if (bVal.fetchedVip >= 0 && a.fetchedVip < 0) {
          out.fetchedVip = bVal.fetchedVip;
          out.fetchedOp = bVal.fetchedOp;
        }
        return out;
      }
      aborted = true;
      return SymVal::undef();
    }
    if (a.kind == SymVal::Obj || bVal.kind == SymVal::Obj) {
      aborted = true;
      return SymVal::undef();
    }
    Value ml = toMLIR(a), mr = toMLIR(bVal);
    return SymVal::sym(jsir::BinaryOp::create(b, b.getUnknownLoc(), valTy, op, ml, mr));
  }

  SymVal evalUnaryOp(StringRef op, const SymVal &a) {
    if (aborted)
      return SymVal::undef();
    if (op == "delete") {
      aborted = true;
      return SymVal::undef();
    }
    if (a.kind == SymVal::Concrete) {
      if (auto r = evalUnary(op, a.c))
        return SymVal::prim(*r);
      aborted = true;
      return SymVal::undef();
    }
    if (a.kind == SymVal::Obj) {
      if (op == "!")
        return SymVal::boolean(false);
      if (op == "typeof")
        return SymVal::str(a.o->kind == SymObj::Function ? u"function" : u"object");
      aborted = true;
      return SymVal::undef();
    }
    return SymVal::sym(jsir::UnaryOp::create(b, b.getUnknownLoc(), valTy, op, toMLIR(a)));
  }

  SymVal getProp(const SymVal &obj, const SymVal &key) {
    if (aborted)
      return SymVal::undef();
    if (key.kind != SymVal::Concrete) {
      aborted = true;
      return SymVal::undef();
    }
    std::u16string ks = toJsString(key.c);
    if (obj.kind == SymVal::Concrete && obj.c.kind == JsValue::String) {
      if (ks == u"length")
        return SymVal::num(double(obj.c.string.size()));
      if (key.c.kind == JsValue::Number && key.c.number >= 0 && key.c.number < double(obj.c.string.size()) &&
          key.c.number == std::floor(key.c.number))
        return SymVal::str(std::u16string(1, obj.c.string[size_t(key.c.number)]));
      aborted = true;
      return SymVal::undef();
    }
    if (obj.kind != SymVal::Obj || !obj.o) {
      aborted = true;
      return SymVal::undef();
    }
    SymObj *o = obj.o;
    if (o->kind == SymObj::Array) {
      if (ks == u"length")
        return SymVal::num(double(o->elems.size()));
      double idx = toNumber(key.c);
      if (idx >= 0 && idx < double(o->elems.size()) && idx == std::floor(idx)) {
        SymVal v = o->elems[size_t(idx)];
        if (o->isBytecode && v.kind == SymVal::Concrete && v.c.kind == JsValue::Number) {
          v.fetchedVip = int64_t(idx);
          v.fetchedOp = int64_t(v.c.number);
          lastVip = v.fetchedVip;
          lastOp = v.fetchedOp;
        }
        return v;
      }
      if (idx >= 0 && idx == std::floor(idx))
        return SymVal::undef();
    }
    auto it = o->props.find(ks);
    return it != o->props.end() ? it->second : SymVal::undef();
  }

  void setProp(const SymVal &obj, const SymVal &key, const SymVal &val) {
    if (aborted)
      return;
    if (obj.kind != SymVal::Obj || !obj.o || key.kind != SymVal::Concrete) {
      aborted = true;
      return;
    }
    SymObj *o = obj.o;
    if (o->kind == SymObj::Array) {
      std::u16string ks = toJsString(key.c);
      if (ks == u"length") {
        if (val.kind != SymVal::Concrete) {
          aborted = true;
          return;
        }
        double n = toNumber(val.c);
        if (n < 0 || n > 100000 || n != std::floor(n)) {
          aborted = true;
          return;
        }
        o->elems.resize(size_t(n), SymVal::undef());
        return;
      }
      double idx = toNumber(key.c);
      if (idx >= 0 && idx < 100000 && idx == std::floor(idx)) {
        if (size_t(idx) >= o->elems.size())
          o->elems.resize(size_t(idx) + 1, SymVal::undef());
        o->elems[size_t(idx)] = val;
        return;
      }
    }
    o->props[toJsString(key.c)] = val;
  }

  SymVal evalExpr(const Node *n) {
    step();
    if (aborted || !n)
      return SymVal::undef();
    switch (n->type) {
    case NodeType::Literal:
      switch (n->literalKind()) {
      case LiteralKind::Number: return SymVal::num(n->num);
      case LiteralKind::String: return SymVal::str(n->ustr);
      case LiteralKind::Boolean: return SymVal::boolean(n->num != 0);
      case LiteralKind::Null: return SymVal::prim(JsValue::null());
      default: aborted = true; return SymVal::undef();
      }
    case NodeType::Identifier: {
      if (const Binding *bind = scopes.bindingOf(n)) {
        if (SymVal *slot = lookupSlot(bind))
          return *slot;
        aborted = true;
        return SymVal::undef();
      }
      if (n->str == "undefined")
        return SymVal::undef();
      if (n->str == "NaN")
        return SymVal::num(NAN);
      if (n->str == "Infinity")
        return SymVal::num(INFINITY);
      aborted = true;
      return SymVal::undef();
    }
    case NodeType::ArrayExpression: {
      SymObj *a = allocObj(SymObj::Array);
      if (!a)
        return SymVal::undef();
      for (const Node *e : n->list) {
        if (e && e->is(NodeType::SpreadElement)) {
          aborted = true;
          return SymVal::undef();
        }
        a->elems.push_back(e ? evalExpr(e) : SymVal::undef());
      }
      return SymVal::obj(a);
    }
    case NodeType::ObjectExpression: {
      SymObj *o = allocObj(SymObj::Plain);
      if (!o)
        return SymVal::undef();
      for (const Node *p : n->list) {
        if (!p->is(NodeType::Property) || p->str != "init") {
          aborted = true;
          return SymVal::undef();
        }
        SymVal k = p->has(kComputed)                ? evalExpr(p->a)
                   : p->a->is(NodeType::Identifier) ? SymVal::str(toU16(p->a->str))
                                                    : evalExpr(p->a);
        if (k.kind != SymVal::Concrete) {
          aborted = true;
          return SymVal::undef();
        }
        o->props[toJsString(k.c)] = evalExpr(p->b);
      }
      return SymVal::obj(o);
    }
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression: {
      SymObj *f = allocObj(SymObj::Function);
      if (!f)
        return SymVal::undef();
      f->fn = n;
      return SymVal::obj(f);
    }
    case NodeType::SequenceExpression: {
      SymVal v = SymVal::undef();
      for (const Node *e : n->list)
        v = evalExpr(e);
      return v;
    }
    case NodeType::UnaryExpression:
      return evalUnaryOp(n->str, evalExpr(n->a));
    case NodeType::BinaryExpression: {
      SymVal l = evalExpr(n->a);
      SymVal r = evalExpr(n->b);
      return evalBinaryOp(n->str, l, r);
    }
    case NodeType::LogicalExpression: {
      SymVal l = evalExpr(n->a);
      if (l.kind == SymVal::Concrete) {
        bool t = toBoolean(l.c);
        bool nullish = l.c.kind == JsValue::Null || l.c.kind == JsValue::Undefined;
        if (n->str == "&&")
          return t ? evalExpr(n->b) : l;
        if (n->str == "||")
          return t ? l : evalExpr(n->b);
        return nullish ? evalExpr(n->b) : l;
      }
      if (l.kind == SymVal::Symbolic) {
        SymVal r = evalExpr(n->b);
        if (aborted)
          return SymVal::undef();
        return SymVal::sym(jsir::LogicalOp::create(b, b.getUnknownLoc(), valTy, n->str, toMLIR(l), toMLIR(r)));
      }
      aborted = true;
      return SymVal::undef();
    }
    case NodeType::ConditionalExpression: {
      SymVal c = evalExpr(n->a);
      if (c.kind == SymVal::Concrete)
        return toBoolean(c.c) ? evalExpr(n->b) : evalExpr(n->c);
      if (c.kind == SymVal::Symbolic) {
        SymVal t = evalExpr(n->b);
        SymVal f = evalExpr(n->c);
        if (aborted)
          return SymVal::undef();
        return SymVal::sym(
            jsir::ConditionalOp::create(b, b.getUnknownLoc(), valTy, toMLIR(c), toMLIR(t), toMLIR(f)));
      }
      aborted = true;
      return SymVal::undef();
    }
    case NodeType::MemberExpression: {
      if (n->has(kOptional)) {
        aborted = true;
        return SymVal::undef();
      }
      SymVal o = evalExpr(n->a);
      SymVal k = n->has(kComputed) ? evalExpr(n->b) : SymVal::str(toU16(n->b->str));
      return getProp(o, k);
    }
    case NodeType::UpdateExpression: {
      bool inc = n->str == "++";
      SymVal one = SymVal::num(1);
      if (n->a->is(NodeType::Identifier)) {
        const Binding *bind = scopes.bindingOf(n->a);
        SymVal *slot = bind ? lookupSlot(bind) : nullptr;
        if (!slot) {
          aborted = true;
          return SymVal::undef();
        }
        SymVal oldV = *slot;
        SymVal newV = evalBinaryOp(inc ? "+" : "-", oldV, one);
        *slot = newV;
        return n->has(kPrefix) ? newV : oldV;
      }
      if (n->a->is(NodeType::MemberExpression)) {
        SymVal o = evalExpr(n->a->a);
        SymVal k = n->a->has(kComputed) ? evalExpr(n->a->b) : SymVal::str(toU16(n->a->b->str));
        SymVal oldV = getProp(o, k);
        SymVal newV = evalBinaryOp(inc ? "+" : "-", oldV, one);
        setProp(o, k, newV);
        return n->has(kPrefix) ? newV : oldV;
      }
      aborted = true;
      return SymVal::undef();
    }
    case NodeType::AssignmentExpression: {
      StringRef op = n->str;
      if (n->a->is(NodeType::Identifier)) {
        const Binding *bind = scopes.bindingOf(n->a);
        SymVal *slot = bind ? lookupSlot(bind) : nullptr;
        if (!slot) {
          aborted = true;
          return SymVal::undef();
        }
        SymVal rhs = evalExpr(n->b);
        if (op != "=")
          rhs = evalBinaryOp(op.drop_back(), *slot, rhs);
        *slot = rhs;
        return rhs;
      }
      if (n->a->is(NodeType::MemberExpression)) {
        SymVal o = evalExpr(n->a->a);
        SymVal k = n->a->has(kComputed) ? evalExpr(n->a->b) : SymVal::str(toU16(n->a->b->str));
        SymVal rhs = evalExpr(n->b);
        if (op != "=")
          rhs = evalBinaryOp(op.drop_back(), getProp(o, k), rhs);
        setProp(o, k, rhs);
        return rhs;
      }
      aborted = true;
      return SymVal::undef();
    }
    case NodeType::CallExpression: {
      if (n->has(kOptional)) {
        aborted = true;
        return SymVal::undef();
      }
      // Method calls on concrete arrays (push, pop, shift, unshift) or Math.imul / String.fromCharCode
      if (n->a->is(NodeType::MemberExpression) && !n->a->has(kOptional)) {
        // Builtin static methods: Math.imul, String.fromCharCode
        if (n->a->a->is(NodeType::Identifier) && !scopes.bindingOf(n->a->a)) {
          StringRef g = n->a->a->str;
          std::string m = !n->a->has(kComputed) && n->a->b->is(NodeType::Identifier) ? n->a->b->str : "";
          if (g == "Math" && m == "imul" && n->list.size() == 2) {
            SymVal a0 = evalExpr(n->list[0]), a1 = evalExpr(n->list[1]);
            if (a0.kind == SymVal::Concrete && a1.kind == SymVal::Concrete) {
              int32_t r = int32_t(uint32_t(toInt32(toNumber(a0.c))) * uint32_t(toInt32(toNumber(a1.c))));
              return SymVal::num(double(r));
            }
          }
          if (g == "String" && m == "fromCharCode") {
            std::u16string s;
            for (const Node *a : n->list) {
              SymVal av = evalExpr(a);
              if (av.kind != SymVal::Concrete) {
                aborted = true;
                return SymVal::undef();
              }
              s += char16_t(toUint32(toNumber(av.c)) & 0xFFFF);
            }
            return SymVal::str(s);
          }
        }
        SymVal obj = evalExpr(n->a->a);
        SymVal key = n->a->has(kComputed) ? evalExpr(n->a->b) : SymVal::str(toU16(n->a->b->str));
        if (aborted)
          return SymVal::undef();
        if (obj.kind == SymVal::Obj && obj.o && obj.o->kind == SymObj::Array && key.kind == SymVal::Concrete) {
          std::u16string m = toJsString(key.c);
          if (m == u"push") {
            for (const Node *a : n->list)
              obj.o->elems.push_back(evalExpr(a));
            return SymVal::num(double(obj.o->elems.size()));
          }
          if (m == u"pop") {
            if (obj.o->elems.empty())
              return SymVal::undef();
            SymVal v = obj.o->elems.back();
            obj.o->elems.pop_back();
            return v;
          }
          if (m == u"shift") {
            if (obj.o->elems.empty())
              return SymVal::undef();
            SymVal v = obj.o->elems.front();
            obj.o->elems.erase(obj.o->elems.begin());
            return v;
          }
          if (m == u"unshift") {
            std::vector<SymVal> vs;
            for (const Node *a : n->list)
              vs.push_back(evalExpr(a));
            obj.o->elems.insert(obj.o->elems.begin(), vs.begin(), vs.end());
            return SymVal::num(double(obj.o->elems.size()));
          }
        }
        // Handler table call: `handlers[op](...)`
        SymVal callee = getProp(obj, key);
        if (callee.kind == SymVal::Obj && callee.o && callee.o->kind == SymObj::Function && callee.o->fn) {
          if (key.fetchedVip >= 0 || lastVip >= 0) {
            int64_t vip = key.fetchedVip >= 0 ? key.fetchedVip : lastVip;
            int64_t op = key.fetchedVip >= 0 ? key.fetchedOp : lastOp;
            if (++insns > kMaxInsns) {
              aborted = true;
              return SymVal::undef();
            }
            vm::InsnOp::create(b, b.getUnknownLoc(), vip, op, int64_t(callee.o->fn->start), int64_t(n->start));
          }
          std::vector<SymVal> args;
          for (const Node *a : n->list)
            args.push_back(evalExpr(a));
          return callFunction(callee.o->fn, args);
        }
        aborted = true;
        return SymVal::undef();
      }
      // Direct call to a local/closure function
      SymVal callee = evalExpr(n->a);
      if (callee.kind == SymVal::Obj && callee.o && callee.o->kind == SymObj::Function && callee.o->fn) {
        std::vector<SymVal> args;
        for (const Node *a : n->list)
          args.push_back(evalExpr(a));
        return callFunction(callee.o->fn, args);
      }
      aborted = true;
      return SymVal::undef();
    }
    default:
      aborted = true;
      return SymVal::undef();
    }
  }

  /// Executes a list of statements starting at `startIdx`, supporting symbolic
  /// `if (symCond)` forking by running the remainder of the enclosing loop/function
  /// on both branches and combining their return values with `js.conditional`!
  SymCompletion execBlock(const std::vector<Node *> &stmts, size_t startIdx, const std::vector<std::string> &labels) {
    for (size_t i = startIdx; i < stmts.size() && !aborted; ++i) {
      SymCompletion c = execStmt(stmts[i], labels);
      if (c.type != SymCompletion::Normal)
        return c;
    }
    return {};
  }

  SymCompletion execStmt(const Node *n, const std::vector<std::string> &labels) {
    step();
    if (aborted || !n)
      return {};
    switch (n->type) {
    case NodeType::EmptyStatement:
    case NodeType::DebuggerStatement:
    case NodeType::FunctionDeclaration:
      return {};
    case NodeType::ExpressionStatement:
      (void)evalExpr(n->a);
      return {};
    case NodeType::VariableDeclaration:
      for (const Node *d : n->list) {
        if (!d->a->is(NodeType::Identifier)) {
          aborted = true;
          return {};
        }
        const Binding *bind = scopes.bindingOf(d->a);
        frames.back().vars[bind] = d->b ? evalExpr(d->b) : SymVal::undef();
      }
      return {};
    case NodeType::BlockStatement:
      return execBlock(n->list, 0, labels);
    case NodeType::ReturnStatement: {
      SymCompletion c;
      c.type = SymCompletion::Return;
      c.value = n->a ? evalExpr(n->a) : SymVal::undef();
      return c;
    }
    case NodeType::BreakStatement:
    case NodeType::ContinueStatement: {
      SymCompletion c;
      c.type = n->is(NodeType::BreakStatement) ? SymCompletion::Break : SymCompletion::Continue;
      if (n->a)
        c.label = n->a->str;
      return c;
    }
    case NodeType::IfStatement: {
      SymVal cond = evalExpr(n->a);
      if (aborted)
        return {};
      if (cond.kind == SymVal::Concrete)
        return toBoolean(cond.c) ? execStmt(n->b, labels) : (n->c ? execStmt(n->c, labels) : SymCompletion{});
      // Symbolic branch: fork if we have an active enclosing loop/dispatcher!
      if (cond.kind == SymVal::Symbolic && forkDepth < kMaxForkDepth && activeLoopNode) {
        ++forkDepth;
        Snapshot snap = takeSnapshot();
        unsigned savedInsns = insns;
        // Run THEN branch to loop exit / return
        SymCompletion cThen = execStmt(n->b, labels);
        if (!aborted && cThen.type != SymCompletion::Return)
          cThen = continueActiveLoop(cThen);
        bool thenOk = !aborted && cThen.type == SymCompletion::Return;
        Value vThen = thenOk ? toMLIR(cThen.value) : Value();
        unsigned thenInsns = insns;

        // Restore snapshot and run ELSE branch to loop exit / return
        restoreSnapshot(snap);
        aborted = false;
        SymCompletion cElse;
        if (n->c)
          cElse = execStmt(n->c, labels);
        if (!aborted && cElse.type != SymCompletion::Return)
          cElse = continueActiveLoop(cElse);
        bool elseOk = !aborted && cElse.type == SymCompletion::Return;
        Value vElse = elseOk ? toMLIR(cElse.value) : Value();
        insns = std::max(thenInsns, insns);
        --forkDepth;

        if (!thenOk || !elseOk || !vThen || !vElse) {
          aborted = true;
          return {};
        }
        SymCompletion merged;
        merged.type = SymCompletion::Return;
        merged.value = SymVal::sym(
            jsir::ConditionalOp::create(b, b.getUnknownLoc(), valTy, toMLIR(cond), vThen, vElse));
        (void)savedInsns;
        return merged;
      }
      aborted = true;
      return {};
    }
    case NodeType::WhileStatement:
    case NodeType::ForStatement: {
      const Node *prevLoop = activeLoopNode;
      activeLoopNode = n;
      if (n->is(NodeType::ForStatement) && n->a) {
        if (n->a->is(NodeType::VariableDeclaration))
          execStmt(n->a, {});
        else
          (void)evalExpr(n->a);
      }
      SymCompletion out = continueActiveLoop({});
      activeLoopNode = prevLoop;
      return out;
    }
    case NodeType::SwitchStatement: {
      SymVal disc = evalExpr(n->a);
      if (aborted || disc.kind != SymVal::Concrete) {
        aborted = true;
        return {};
      }
      int start = -1, def = -1;
      for (size_t i = 0; i < n->list.size() && start < 0; ++i) {
        const Node *c = n->list[i];
        if (!c->a) {
          def = int(i);
          continue;
        }
        SymVal t = evalExpr(c->a);
        if (aborted || t.kind != SymVal::Concrete) {
          aborted = true;
          return {};
        }
        if (strictEquals(disc.c, t.c))
          start = int(i);
      }
      if (start < 0)
        start = def;
      if (start < 0)
        return {};
      // Emit vm.insn when dispatching on a bytecode-fetched value!
      if (disc.fetchedVip >= 0 || (activeLoopNode && lastVip >= 0)) {
        int64_t vip = disc.fetchedVip >= 0 ? disc.fetchedVip : lastVip;
        int64_t op = disc.fetchedVip >= 0 ? disc.fetchedOp : lastOp;
        if (++insns > kMaxInsns) {
          aborted = true;
          return {};
        }
        vm::InsnOp::create(b, b.getUnknownLoc(), vip, op, int64_t(n->list[size_t(start)]->start), int64_t(n->start));
      }
      for (size_t i = size_t(start); i < n->list.size() && !aborted; ++i) {
        SymCompletion c = execBlock(n->list[i]->list, 0, labels);
        if (c.type == SymCompletion::Break && c.label.empty())
          return {};
        if (c.type != SymCompletion::Normal)
          return c;
      }
      return {};
    }
    default:
      aborted = true;
      return {};
    }
  }

  const Node *activeLoopNode = nullptr;

  SymCompletion continueActiveLoop(SymCompletion afterBody) {
    const Node *loop = activeLoopNode;
    if (!loop)
      return afterBody;
    if (afterBody.type == SymCompletion::Return)
      return afterBody;
    if (afterBody.type == SymCompletion::Break)
      return {};
    while (!aborted) {
      const Node *testNode = loop->is(NodeType::ForStatement) ? loop->b : loop->a;
      if (testNode) {
        SymVal tv = evalExpr(testNode);
        if (aborted || tv.kind != SymVal::Concrete) {
          aborted = true;
          return {};
        }
        if (!toBoolean(tv.c))
          return {};
      }
      SymCompletion c = execStmt(loop->d, {});
      if (c.type == SymCompletion::Return)
        return c;
      if (c.type == SymCompletion::Break)
        return {};
      if (loop->is(NodeType::ForStatement) && loop->c)
        (void)evalExpr(loop->c);
    }
    return {};
  }
};

//===----------------------------------------------------------------------===//
// Raising recovered `js` IR back to JS AST
//===----------------------------------------------------------------------===//

Node *cloneNode(AST &ast, const Node *n, uint32_t pos) {
  if (!n)
    return nullptr;
  Node *c = ast.make(n->type, pos);
  c->op = n->op;
  c->flags = n->flags;
  c->end = pos;
  c->str = n->str;
  c->ustr = n->ustr;
  c->num = n->num;
  c->a = cloneNode(ast, n->a, pos);
  c->b = cloneNode(ast, n->b, pos);
  c->c = cloneNode(ast, n->c, pos);
  c->d = cloneNode(ast, n->d, pos);
  for (const Node *x : n->list)
    c->list.push_back(cloneNode(ast, x, pos));
  for (const Node *x : n->list2)
    c->list2.push_back(cloneNode(ast, x, pos));
  return c;
}

Node *literalNodeFromValue(AST &ast, const JsValue &v, uint32_t pos) {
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

Node *raiseJSValue(AST &ast, Value v, const std::vector<const Node *> &inputExprs, const ScopeInfo &scopes,
                   std::map<unsigned, unsigned> &argUses, uint32_t pos, unsigned depth = 0) {
  if (depth > 128)
    return nullptr;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    unsigned idx = arg.getArgNumber();
    if (idx >= inputExprs.size())
      return nullptr;
    const Node *expr = inputExprs[idx];
    ++argUses[idx];
    // Never duplicate a side-effectful argument expression
    bool pureArg = expr->is(NodeType::Literal) ||
                   (expr->is(NodeType::Identifier) && (scopes.bindingOf(expr) != nullptr || expr->str == "undefined"));
    if (argUses[idx] > 1 && !pureArg)
      return nullptr;
    return cloneNode(ast, expr, pos);
  }
  Operation *op = v.getDefiningOp();
  if (!op)
    return nullptr;
  if (auto c = dyn_cast<jsir::ConstantOp>(op))
    if (auto val = jsir::valueOf(c.getValue()))
      return literalNodeFromValue(ast, *val, pos);
  if (auto u = dyn_cast<jsir::UnaryOp>(op)) {
    Node *a = raiseJSValue(ast, u.getOperand(), inputExprs, scopes, argUses, pos, depth + 1);
    if (!a)
      return nullptr;
    Node *n = ast.make(NodeType::UnaryExpression, pos);
    n->str = u.getOp().str();
    n->flags |= kPrefix;
    n->a = a;
    n->end = pos;
    return n;
  }
  if (auto bi = dyn_cast<jsir::BinaryOp>(op)) {
    Node *l = raiseJSValue(ast, bi.getLhs(), inputExprs, scopes, argUses, pos, depth + 1);
    Node *r = raiseJSValue(ast, bi.getRhs(), inputExprs, scopes, argUses, pos, depth + 1);
    if (!l || !r)
      return nullptr;
    Node *n = ast.make(NodeType::BinaryExpression, pos);
    n->str = bi.getOp().str();
    n->a = l;
    n->b = r;
    n->end = pos;
    return n;
  }
  if (auto lo = dyn_cast<jsir::LogicalOp>(op)) {
    Node *l = raiseJSValue(ast, lo.getLhs(), inputExprs, scopes, argUses, pos, depth + 1);
    Node *r = raiseJSValue(ast, lo.getRhs(), inputExprs, scopes, argUses, pos, depth + 1);
    if (!l || !r)
      return nullptr;
    Node *n = ast.make(NodeType::LogicalExpression, pos);
    n->str = lo.getOp().str();
    n->a = l;
    n->b = r;
    n->end = pos;
    return n;
  }
  if (auto co = dyn_cast<jsir::ConditionalOp>(op)) {
    Node *t = raiseJSValue(ast, co.getTest(), inputExprs, scopes, argUses, pos, depth + 1);
    Node *x = raiseJSValue(ast, co.getConsequent(), inputExprs, scopes, argUses, pos, depth + 1);
    Node *y = raiseJSValue(ast, co.getAlternate(), inputExprs, scopes, argUses, pos, depth + 1);
    if (!t || !x || !y)
      return nullptr;
    Node *n = ast.make(NodeType::ConditionalExpression, pos);
    n->a = t;
    n->b = x;
    n->c = y;
    n->end = pos;
    return n;
  }
  return nullptr;
}

} // namespace

bool kraftwerk::js::devirtualizeJSVMs(AST &ast, DeobfuscateStats &stats, std::string *vmIRDump) {
  auto scopes = analyzeScopes(ast);

  // 1. Collect writes so we only use immutable constant bytecode arrays, handler tables, and interpreter functions.
  std::set<const Binding *> written;
  std::map<const Binding *, const Node *> constBytecodes;
  std::map<const Binding *, const Node *> constTables;
  std::map<const Binding *, const Node *> interpFns;
  std::map<const Binding *, const Node *> declNode, stmtNode;

  std::function<void(const Node *)> scan = [&](const Node *n) {
    if (!n)
      return;
    if ((n->is(NodeType::AssignmentExpression) || n->is(NodeType::UpdateExpression)) && n->a->is(NodeType::Identifier))
      if (const Binding *b = scopes->bindingOf(n->a))
        written.insert(b);
    if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b) {
      if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1) {
        declNode[b] = n;
        if (isBytecodeArray(n->b)) {
          constBytecodes[b] = n->b;
          constTables[b] = n->b;
        } else if (n->b->is(NodeType::ArrayExpression) || n->b->is(NodeType::ObjectExpression)) {
          constTables[b] = n->b;
        }
      }
    }
    forEachChild(n, [&](Node *c) { scan(c); });
  };
  runWithLargeStack([&] { scan(ast.root); });

  for (auto it = constBytecodes.begin(); it != constBytecodes.end();)
    it = written.count(it->first) ? constBytecodes.erase(it) : std::next(it);
  for (auto it = constTables.begin(); it != constTables.end();)
    it = written.count(it->first) ? constTables.erase(it) : std::next(it);

  std::set<const Binding *> constTableSet;
  for (auto &[b, _] : constTables)
    constTableSet.insert(b);

  // 2. Find candidate VM interpreter functions
  std::function<void(const Node *)> findInterps = [&](const Node *n) {
    if (!n)
      return;
    if (n->is(NodeType::FunctionDeclaration) && n->a) {
      if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1 && !written.count(b))
        if (looksLikeInterpreter(n, *scopes, b, constTableSet)) {
          interpFns[b] = n;
          stmtNode[b] = n;
        }
    } else if (n->is(NodeType::VariableDeclarator) && n->a->is(NodeType::Identifier) && n->b &&
               (n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression))) {
      if (const Binding *b = scopes->bindingOf(n->a); b && b->decls.size() == 1 && !written.count(b))
        if (looksLikeInterpreter(n->b, *scopes, b, constTableSet)) {
          interpFns[b] = n->b;
          declNode[b] = n;
        }
    }
    forEachChild(n, [&](Node *c) { findInterps(c); });
  };
  runWithLargeStack([&] { findInterps(ast.root); });

  if (interpFns.empty())
    return false;

  // 3. Devirtualise each call `interp(bytecode, ...args)`
  MLIRContext ctx;
  ctx.loadDialect<jsir::JSDialect, vm::VMDialect, func::FuncDialect>();
  Type valTy = jsir::ValueType::get(&ctx);

  bool changed = false;
  std::set<const Binding *> touchedInterps, touchedBytecodes;

  std::function<void(Node *&)> visit = [&](Node *&n) {
    if (!n)
      return;
    for (Node **c : {&n->a, &n->b, &n->c, &n->d})
      if (*c)
        visit(*c);
    for (Node *&c : n->list)
      if (c)
        visit(c);
    for (Node *&c : n->list2)
      if (c)
        visit(c);

    if (!n->is(NodeType::CallExpression) || n->has(kOptional) || !n->a->is(NodeType::Identifier))
      return;
    const Binding *callee = scopes->bindingOf(n->a);
    if (!callee || !interpFns.count(callee))
      return;
    const Node *interpFn = interpFns[callee];
    if (llvm::any_of(n->list, [](const Node *a) { return a->is(NodeType::SpreadElement); }))
      return;

    // Identify bytecode argument (either inline array literal or const bytecode binding)
    int bcArgIdx = -1;
    const Node *bcArr = nullptr;
    const Binding *bcBind = nullptr;
    for (size_t i = 0; i < n->list.size(); ++i) {
      const Node *a = n->list[i];
      if (isBytecodeArray(a)) {
        bcArgIdx = int(i);
        bcArr = a;
        break;
      }
      if (a->is(NodeType::Identifier)) {
        if (const Binding *b = scopes->bindingOf(a); b && constBytecodes.count(b)) {
          bcArgIdx = int(i);
          bcArr = constBytecodes[b];
          bcBind = b;
          break;
        }
      }
    }
    if (bcArgIdx < 0)
      return;

    // Build MLIR function for this devirtualised call
    ModuleOp mod = ModuleOp::create(UnknownLoc::get(&ctx));
    OpBuilder builder(&ctx);
    builder.setInsertionPointToEnd(mod.getBody());
    auto funcOp =
        func::FuncOp::create(builder, builder.getUnknownLoc(), "vm_devirt", builder.getFunctionType({}, {valTy}));
    Block *entry = funcOp.addEntryBlock();
    builder.setInsertionPointToEnd(entry);

    JSSymbolicVM vmEval(ctx, builder, *scopes, constTables);
    std::vector<const Node *> inputExprs;
    std::vector<SymVal> callArgs;
    auto addSymbolic = [&](const Node *expr) -> SymVal {
      // Constant primitive arguments stay concrete (e.g. initial rolling key `0x5a`)!
      if (expr->is(NodeType::Literal) && expr->literalKind() == LiteralKind::Number)
        return SymVal::num(expr->num);
      if (expr->is(NodeType::Literal) && expr->literalKind() == LiteralKind::String)
        return SymVal::str(expr->ustr);
      if (expr->is(NodeType::Literal) && expr->literalKind() == LiteralKind::Boolean)
        return SymVal::boolean(expr->num != 0);
      if (expr->is(NodeType::UnaryExpression) && expr->str == "-" && expr->a->is(NodeType::Literal) &&
          expr->a->literalKind() == LiteralKind::Number)
        return SymVal::num(-expr->a->num);
      Value arg = entry->addArgument(valTy, builder.getUnknownLoc());
      inputExprs.push_back(expr);
      return SymVal::sym(arg);
    };

    for (size_t i = 0; i < n->list.size(); ++i) {
      if (int(i) == bcArgIdx) {
        callArgs.push_back(vmEval.makeBytecodeArray(bcArr));
      } else if (n->list[i]->is(NodeType::ArrayExpression)) {
        // Common VM pattern: `vmRun(bytecode, [x, y])` -> concrete array of symbolic inputs!
        std::vector<SymVal> elems;
        bool ok = true;
        for (const Node *e : n->list[i]->list) {
          if (!e || e->is(NodeType::SpreadElement)) {
            ok = false;
            break;
          }
          elems.push_back(addSymbolic(e));
        }
        if (!ok) {
          mod->erase();
          return;
        }
        callArgs.push_back(vmEval.makeArgArray(elems));
      } else {
        callArgs.push_back(addSymbolic(n->list[i]));
      }
    }

    SmallVector<Type> argTypes(entry->getNumArguments(), valTy);
    funcOp.setFunctionType(builder.getFunctionType(argTypes, {valTy}));

    unsigned insns = 0;
    auto res = vmEval.run(interpFn, bcArr->start, callArgs, insns);
    if (!res || res->kind == SymVal::Obj) {
      mod->erase();
      return;
    }
    Value retVal = res->kind == SymVal::Symbolic
                       ? res->s
                       : Value(jsir::ConstantOp::create(builder, builder.getUnknownLoc(), valTy,
                                                        jsir::valueAttr(&ctx, res->c)));
    func::ReturnOp::create(builder, builder.getUnknownLoc(), retVal);

    // Run MLIR canonicalization + CSE over `vm` + `js` IR
    PassManager pm(&ctx);
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    (void)pm.run(mod);

    if (vmIRDump) {
      llvm::raw_string_ostream os(*vmIRDump);
      funcOp.print(os);
      os << "\n";
    }

    Value finalRet = cast<func::ReturnOp>(entry->getTerminator()).getOperand(0);
    std::map<unsigned, unsigned> argUses;
    Node *raised = raiseJSValue(ast, finalRet, inputExprs, *scopes, argUses, n->start);
    mod->erase();
    if (!raised)
      return;
    raised->start = n->start;
    raised->end = n->end;
    n = raised;
    ++stats.vmDevirtualized;
    stats.vmInsns += insns;
    touchedInterps.insert(callee);
    if (bcBind)
      touchedBytecodes.insert(bcBind);
    changed = true;
  };
  runWithLargeStack([&] {
    for (Node *&s : ast.root->list)
      visit(s);
  });

  // 4. Clean up dead VM interpreter functions and dead bytecode arrays (0 remaining uses)
  if (changed) {
    auto afterScopes = analyzeScopes(ast);
    std::set<uint32_t> deadFnStarts, deadDeclStarts;
    for (const Binding *b : touchedInterps)
      if (!b->decls.empty())
        deadFnStarts.insert(b->decls.front()->start);
    for (const Binding *b : touchedBytecodes)
      if (!b->decls.empty())
        deadDeclStarts.insert(b->decls.front()->start);

    std::set<const Node *> rmStmts, rmDecls;
    for (const Binding &b : afterScopes->allBindings()) {
      if (b.decls.empty() || b.exported)
        continue;
      uint32_t d = b.decls.front()->start;
      if (!deadFnStarts.count(d) && !deadDeclStarts.count(d))
        continue;
      // Check if every remaining reference (if any) is inside its own definition
      const Node *ownFn = nullptr;
      for (auto &[ob, fn] : interpFns)
        if (!ob->decls.empty() && ob->decls.front()->start == d)
          ownFn = fn;
      bool usedOutside = false;
      for (const Node *r : b.refs)
        if (!ownFn || r->start < ownFn->start || r->end > ownFn->end)
          usedOutside = true;
      if (usedOutside)
        continue;
      rmDecls.insert(b.decls.front());
      if (ownFn && ownFn->is(NodeType::FunctionDeclaration))
        rmStmts.insert(ownFn);
    }
    if (!rmStmts.empty() || !rmDecls.empty()) {
      std::function<void(Node *)> prune = [&](Node *n) {
        if (!n)
          return;
        if (n->is(NodeType::VariableDeclaration))
          llvm::erase_if(n->list, [&](Node *d) { return rmDecls.count(d->a) > 0; });
        forEachChild(n, [&](Node *c) { prune(c); });
        if (n->is(NodeType::Program) || n->is(NodeType::BlockStatement) || n->is(NodeType::SwitchCase) ||
            n->is(NodeType::StaticBlock))
          llvm::erase_if(n->list, [&](Node *s) {
            return s && (rmStmts.count(s) || (s->is(NodeType::VariableDeclaration) && s->list.empty()));
          });
      };
      runWithLargeStack([&] { prune(ast.root); });
    }
  }
  return changed;
}
