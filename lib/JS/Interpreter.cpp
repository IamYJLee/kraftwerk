//===- Interpreter.cpp - A sandboxed JavaScript evaluator -----------------===//
//
// See Interpreter.h. Values are primitives (JsValue) or objects in an arena
// (freed with the interpreter). JavaScript exceptions are C++ exceptions
// (Thrown) that try/catch catches; anything outside the model is an
// Unsupported exception no JavaScript code can catch, and ends the
// evaluation with an Error.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/JS/Interpreter.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

#include <cmath>
#include <deque>
#include <functional>
#include <map>
#include <regex>
#include <unordered_map>

using namespace kraftwerk::js;
using namespace llvm;

namespace {

struct Object;
struct Frame;

struct Value {
  JsValue p;
  Object *o = nullptr;
  static Value prim(JsValue v) {
    Value x;
    x.p = std::move(v);
    return x;
  }
  static Value obj(Object *ob) {
    Value x;
    x.o = ob;
    return x;
  }
  static Value undef() { return Value(); }
  static Value num(double d) { return prim(JsValue::fromNumber(d)); }
  static Value str(std::u16string s) { return prim(JsValue::fromString(std::move(s))); }
  static Value boolean(bool b) { return prim(JsValue::fromBool(b)); }
  bool isObj() const { return o != nullptr; }
  bool isUndefined() const { return !o && p.kind == JsValue::Undefined; }
  bool isNullish() const { return !o && (p.kind == JsValue::Undefined || p.kind == JsValue::Null); }
};

struct Unsupported {
  std::string message;
};
struct Thrown {
  Value value;
};
struct ShortCircuit {}; // an optional chain met null or undefined

using Native = std::function<Value(const Value &self, std::vector<Value> &args)>;

struct Object {
  enum Kind { Plain, Array, Function, NativeFn, RegExp } kind = Plain;
  Object *proto = nullptr;
  std::map<std::u16string, Value> props;
  std::vector<Value> elems; // Array
  const Node *fn = nullptr; // Function
  Frame *closure = nullptr;
  Value lexicalThis;        // arrow functions
  Native native;            // NativeFn
  std::string name;
  bool isError = false;
  // RegExp
  std::string rePattern, reFlags;
  bool reGlobal = false, reIgnoreCase = false, reMultiline = false;
  std::regex compiled;
};

struct Frame {
  Frame *parent = nullptr;
  std::unordered_map<const Binding *, Value> vars;
  Value thisValue;
};

struct Completion {
  enum Type { Normal, Return, Break, Continue } type = Normal;
  Value value;
  std::string label;
};

std::u16string u(StringRef s) { return toU16(s); }

} // namespace

struct Interpreter::Impl {
  const AST &ast;
  const ScopeInfo &scopes;
  InterpreterBudget budget;
  uint64_t steps = 0, totalSteps = 0, allocs = 0;
  unsigned depth = 0; // active JavaScript calls (each takes C++ stack)
  std::deque<Object> objects;
  std::deque<Frame> frames;
  Frame *global = nullptr;
  std::map<std::u16string, Value> globals; // builtins and sloppy globals
  std::map<std::string, Value> methodCache; // "string.charAt", ...
  DenseMap<const Node *, std::vector<const Binding *>> fnBindings;
  DenseMap<const Node *, const Binding *> fnSelfName;

  Impl(const AST &ast, const ScopeInfo &scopes, InterpreterBudget b) : ast(ast), scopes(scopes), budget(b) {
    frames.emplace_back();
    global = &frames.back();
    installGlobals();
  }

  // --- basics ---

  void step() {
    if (++steps > budget.steps || ++totalSteps > budget.totalSteps)
      throw Unsupported{"step budget exhausted"};
  }
  Object *alloc(Object::Kind k) {
    if (++allocs > budget.allocations)
      throw Unsupported{"allocation budget exhausted"};
    objects.emplace_back();
    objects.back().kind = k;
    return &objects.back();
  }
  Value nativeFn(std::string name, Native fn) {
    Object *o = alloc(Object::NativeFn);
    o->name = std::move(name);
    o->native = std::move(fn);
    return Value::obj(o);
  }
  [[noreturn]] void throwError(StringRef type, StringRef message) {
    Object *e = alloc(Object::Plain);
    e->isError = true;
    e->props[u"name"] = Value::str(u(type));
    e->props[u"message"] = Value::str(u(message));
    throw Thrown{Value::obj(e)};
  }
  std::u16string checkLength(std::u16string s) {
    if (s.size() > budget.maxString)
      throw Unsupported{"string too long"};
    return s;
  }

  // --- conversions ---

  std::u16string sourceOf(const Node *fn) {
    return u(StringRef(ast.source).substr(fn->start, fn->end - fn->start));
  }
  /// ToPrimitive with the built-ins' behaviour (the interpreter's own
  /// built-ins: code cannot have replaced them).
  JsValue toPrimitive(const Value &v) {
    if (!v.isObj())
      return v.p;
    Object *o = v.o;
    switch (o->kind) {
    case Object::Array: {
      std::u16string s;
      for (size_t i = 0; i < o->elems.size(); ++i) {
        if (i)
          s += u',';
        if (!o->elems[i].isNullish())
          s += toStr(o->elems[i]);
        step();
      }
      return JsValue::fromString(checkLength(std::move(s)));
    }
    case Object::Function:
      return JsValue::fromString(sourceOf(o->fn));
    case Object::NativeFn:
      return JsValue::fromString(u("function " + o->name + "() { [native code] }"));
    case Object::RegExp:
      return JsValue::fromString(u("/" + (o->rePattern.empty() ? "(?:)" : o->rePattern) + "/" + o->reFlags));
    case Object::Plain:
      if (o->isError) {
        auto n = o->props.find(u"name"), m = o->props.find(u"message");
        std::u16string s = n != o->props.end() ? toStr(n->second) : u"Error";
        if (m != o->props.end() && !toStr(m->second).empty())
          s += u": " + toStr(m->second);
        return JsValue::fromString(s);
      }
      if (o->props.count(u"toString") || o->props.count(u"valueOf"))
        throw Unsupported{"object with its own toString/valueOf"};
      return JsValue::fromString(u"[object Object]");
    }
    return JsValue::undefined();
  }
  std::u16string toStr(const Value &v) { return toJsString(toPrimitive(v)); }
  double toNum(const Value &v) { return toNumber(toPrimitive(v)); }
  bool truthy(const Value &v) { return v.isObj() || toBoolean(v.p); }
  std::u16string key(const Value &v) {
    if (!v.isObj() && v.p.kind == JsValue::Number)
      return u(numberToString(v.p.number));
    return toStr(v);
  }
  /// A canonical array index ("0", "17"), or -1.
  static int64_t arrayIndex(const std::u16string &k) {
    if (k.empty() || k.size() > 10 || (k.size() > 1 && k[0] == u'0'))
      return -1;
    int64_t v = 0;
    for (char16_t c : k) {
      if (c < u'0' || c > u'9')
        return -1;
      v = v * 10 + (c - u'0');
    }
    return v < 4294967295LL ? v : -1;
  }

  // --- scopes ---

  const std::vector<const Binding *> &bindingsOf(const Node *fn) {
    auto it = fnBindings.find(fn);
    if (it != fnBindings.end())
      return it->second;
    std::vector<const Binding *> out;
    const Scope *fs = nullptr;
    for (const Scope &s : scopes.scopes) {
      if (s.node == fn && s.kind == Scope::Function)
        fs = &s;
      if (s.node == fn && s.kind == Scope::FunctionName)
        for (const auto &[n, b] : s.bindings)
          fnSelfName[fn] = b;
    }
    std::function<void(const Scope *)> collect = [&](const Scope *s) {
      for (const auto &[name, b] : s->bindings)
        if (b->scope == s)
          out.push_back(b);
      for (const Scope *c : s->children)
        if (c->kind == Scope::Block || c->kind == Scope::Catch)
          collect(c);
    };
    if (fs)
      collect(fs);
    return fnBindings[fn] = std::move(out);
  }

  Value *slot(const Binding *b, Frame *f) {
    for (Frame *x = f; x; x = x->parent) {
      auto it = x->vars.find(b);
      if (it != x->vars.end())
        return &it->second;
    }
    return nullptr;
  }

  Value lookup(const Node *id, Frame *f) {
    step();
    if (const Binding *b = scopes.bindingOf(id)) {
      if (Value *v = slot(b, f))
        return *v;
      // a top-level binding the code we ran has not set: its value depends
      // on code we did not run
      throw Unsupported{"'" + id->str + "' is not known here"};
    }
    auto it = globals.find(u(id->str));
    if (it != globals.end())
      return it->second;
    throwError("ReferenceError", id->str + " is not defined");
  }

  void assign(const Node *id, const Value &v, Frame *f) {
    if (const Binding *b = scopes.bindingOf(id)) {
      if (Value *s = slot(b, f)) {
        *s = v;
        return;
      }
      if (b->scope->kind == Scope::Global || b->scope->kind == Scope::Module) {
        global->vars[b] = v; // a top-level declaration being run
        return;
      }
      throw Unsupported{"assignment to '" + id->str + "' outside the code run"};
    }
    globals[u(id->str)] = v; // sloppy-mode global
  }

  /// Defines a binding in `f` (declarations).
  void define(const Node *id, const Value &v, Frame *f) {
    if (const Binding *b = scopes.bindingOf(id))
      f->vars[b] = v;
    else
      globals[u(id->str)] = v;
  }

  // --- functions ---

  Value makeFunction(const Node *fn, Frame *closure) {
    if (fn->has(kGenerator) || fn->has(kAsync))
      throw Unsupported{"generator or async function"};
    Object *o = alloc(Object::Function);
    o->fn = fn;
    o->closure = closure;
    if (fn->is(NodeType::ArrowFunctionExpression))
      o->lexicalThis = thisOf(closure);
    return Value::obj(o);
  }

  Value thisOf(Frame *f) { return f ? f->thisValue : Value(); }

  void hoistFunctions(const std::vector<Node *> &body, Frame *f) {
    for (const Node *s : body)
      if (s->is(NodeType::FunctionDeclaration) && s->a)
        define(s->a, makeFunction(s, f), f);
  }

  Value callValue(const Value &callee, const Value &thisValue, std::vector<Value> &args) {
    step();
    if (!callee.isObj() || (callee.o->kind != Object::Function && callee.o->kind != Object::NativeFn))
      throwError("TypeError", "not a function");
    Object *fo = callee.o;
    struct DepthGuard {
      unsigned &d;
      explicit DepthGuard(unsigned &d) : d(d) {
        if (++d > 10000)
          throw Unsupported{"call depth"};
      }
      ~DepthGuard() { --d; }
    } guard(depth);
    if (fo->kind == Object::NativeFn)
      return fo->native(thisValue, args);
    const Node *fn = fo->fn;
    if (++allocs > budget.allocations)
      throw Unsupported{"allocation budget exhausted"};
    frames.emplace_back();
    Frame *f = &frames.back();
    f->parent = fo->closure;
    f->thisValue = fn->is(NodeType::ArrowFunctionExpression) ? fo->lexicalThis : thisValue;
    for (const Binding *b : bindingsOf(fn)) {
      if (b->kind == Binding::Arguments) {
        Object *a = alloc(Object::Array);
        a->elems = args;
        f->vars[b] = Value::obj(a);
      } else {
        f->vars[b] = Value();
      }
    }
    if (auto it = fnSelfName.find(fn); it != fnSelfName.end()) {
      frames.emplace_back();
      Frame *named = &frames.back();
      named->parent = fo->closure;
      named->vars[it->second] = callee;
      f->parent = named;
    }
    for (size_t i = 0; i < fn->list.size(); ++i) {
      const Node *p = fn->list[i];
      Value a = i < args.size() ? args[i] : Value();
      if (p->is(NodeType::Identifier)) {
        define(p, a, f);
      } else if (p->is(NodeType::AssignmentPattern) && p->a->is(NodeType::Identifier)) {
        define(p->a, a.isUndefined() ? eval(p->b, f) : a, f);
      } else if (p->is(NodeType::RestElement) && p->a->is(NodeType::Identifier)) {
        Object *r = alloc(Object::Array);
        for (size_t k = i; k < args.size(); ++k)
          r->elems.push_back(args[k]);
        define(p->a, Value::obj(r), f);
      } else {
        throw Unsupported{"destructuring parameter"};
      }
    }
    if (fn->has(kExpression))
      return eval(fn->d, f);
    hoistFunctions(fn->d->list, f);
    for (const Node *s : fn->d->list) {
      Completion c = exec(s, f);
      if (c.type == Completion::Return)
        return c.value;
      if (c.type != Completion::Normal)
        throw Unsupported{"break or continue outside a loop"};
    }
    return Value();
  }

  // --- properties ---

  Value method(const std::string &id, Native fn) {
    auto it = methodCache.find(id);
    if (it != methodCache.end())
      return it->second;
    Value v = nativeFn(id.substr(id.find('.') + 1), std::move(fn));
    methodCache[id] = v;
    return v;
  }

  Value get(const Value &obj, const std::u16string &k) {
    step();
    if (obj.isNullish())
      throwError("TypeError", "Cannot read properties of " + std::string(obj.p.kind == JsValue::Null ? "null" : "undefined"));
    if (!obj.isObj()) {
      if (k == u"constructor") {
        if (obj.p.kind == JsValue::String)
          return globals[u"String"];
        if (obj.p.kind == JsValue::Number)
          return globals[u"Number"];
        if (obj.p.kind == JsValue::Boolean)
          return globals[u"Boolean"];
      }
      if (obj.p.kind == JsValue::String) {
        const std::u16string &s = obj.p.string;
        if (k == u"length")
          return Value::num(double(s.size()));
        if (int64_t i = arrayIndex(k); i >= 0)
          return i < int64_t(s.size()) ? Value::str(std::u16string(1, s[size_t(i)])) : Value();
        return stringMethod(k);
      }
      if (obj.p.kind == JsValue::Number)
        return numberMethod(k);
      if (obj.p.kind == JsValue::Boolean && (k == u"toString" || k == u"valueOf"))
        return method("boolean.toString", [this](const Value &self, std::vector<Value> &) {
          return Value::str(toStr(self));
        });
      return Value();
    }
    Object *o = obj.o;
    if (o->kind == Object::Array) {
      if (k == u"length")
        return Value::num(double(o->elems.size()));
      if (int64_t i = arrayIndex(k); i >= 0)
        return i < int64_t(o->elems.size()) ? o->elems[size_t(i)] : Value();
    }
    auto it = o->props.find(k);
    if (it != o->props.end())
      return it->second;
    if (o->kind == Object::Function && k == u"prototype" && !o->fn->is(NodeType::ArrowFunctionExpression)) {
      Value proto = Value::obj(alloc(Object::Plain));
      o->props[u"prototype"] = proto;
      return proto;
    }
    for (Object *p = o->proto, *seen = nullptr; p; p = p->proto) {
      if (p == seen || p == o)
        break;
      auto pit = p->props.find(k);
      if (pit != p->props.end())
        return pit->second;
      if (!seen)
        seen = p;
    }
    if (o->kind == Object::Array) {
      if (k == u"constructor")
        return globals[u"Array"];
      return arrayMethod(k);
    }
    if (o->kind == Object::Function || o->kind == Object::NativeFn)
      return functionMethod(k);
    if (o->kind == Object::RegExp)
      return regexpProperty(o, k);
    if (k == u"constructor" && o->kind == Object::Plain)
      return globals[u"Object"];
    if (k == u"hasOwnProperty")
      return method("object.hasOwnProperty", [this](const Value &self, std::vector<Value> &a) {
        if (!self.isObj())
          return Value::boolean(false);
        std::u16string kk = a.empty() ? u"undefined" : key(a[0]);
        if (self.o->kind == Object::Array)
          if (int64_t i = arrayIndex(kk); i >= 0)
            return Value::boolean(i < int64_t(self.o->elems.size()));
        return Value::boolean(self.o->props.count(kk) > 0);
      });
    if (k == u"toString")
      return method("object.toString", [this](const Value &self, std::vector<Value> &) {
        return Value::str(toStr(self));
      });
    return Value();
  }

  void put(const Value &obj, const std::u16string &k, const Value &v) {
    step();
    if (obj.isNullish())
      throwError("TypeError", "Cannot set properties of null or undefined");
    if (!obj.isObj())
      return; // properties of primitives are dropped (sloppy mode)
    Object *o = obj.o;
    if (o->kind == Object::Array) {
      if (k == u"length") {
        double n = toNum(v);
        if (n < 0 || n > 1e7 || n != std::floor(n))
          throw Unsupported{"array length"};
        o->elems.resize(size_t(n));
        return;
      }
      if (int64_t i = arrayIndex(k); i >= 0) {
        if (i > 10'000'000)
          throw Unsupported{"sparse array"};
        if (size_t(i) >= o->elems.size())
          o->elems.resize(size_t(i) + 1);
        o->elems[size_t(i)] = v;
        return;
      }
    }
    o->props[k] = v;
  }

  // --- built-ins ---

  static double argNum(Impl &I, std::vector<Value> &a, size_t i, double def) {
    return i < a.size() && !a[i].isUndefined() ? I.toNum(a[i]) : def;
  }
  /// ToIntegerOrInfinity
  static double integer(double d) {
    if (std::isnan(d))
      return 0;
    if (std::isinf(d))
      return d;
    return std::trunc(d);
  }
  static size_t clampIndex(double rel, size_t len) {
    double r = integer(rel);
    if (r < 0)
      r = std::max(0.0, double(len) + r);
    return size_t(std::min(r, double(len)));
  }

  Value stringMethod(const std::u16string &k) {
    std::string name = toUTF8(k);
    auto self = [this](const Value &s) { return toStr(s); };
    using V = std::vector<Value>;
    if (name == "charAt")
      return method("string.charAt", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        double i = integer(argNum(*this, a, 0, 0));
        return Value::str(i >= 0 && i < double(str.size()) ? std::u16string(1, str[size_t(i)]) : u"");
      });
    if (name == "charCodeAt")
      return method("string.charCodeAt", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        double i = integer(argNum(*this, a, 0, 0));
        return Value::num(i >= 0 && i < double(str.size()) ? double(str[size_t(i)]) : NAN);
      });
    if (name == "indexOf" || name == "lastIndexOf" || name == "includes" || name == "startsWith" ||
        name == "endsWith")
      return method("string." + name, [=](const Value &s, V &a) {
        std::u16string str = self(s), sub = a.empty() ? u"undefined" : toStr(a[0]);
        if (name == "indexOf" || name == "includes") {
          size_t from = clampIndex(argNum(*this, a, 1, 0), str.size());
          size_t p = str.find(sub, from);
          return name == "includes" ? Value::boolean(p != std::u16string::npos)
                                    : Value::num(p == std::u16string::npos ? -1 : double(p));
        }
        if (name == "lastIndexOf") {
          size_t p = str.rfind(sub);
          return Value::num(p == std::u16string::npos ? -1 : double(p));
        }
        if (name == "startsWith")
          return Value::boolean(str.compare(0, sub.size(), sub) == 0);
        return Value::boolean(str.size() >= sub.size() && str.compare(str.size() - sub.size(), sub.size(), sub) == 0);
      });
    if (name == "slice" || name == "substring" || name == "substr")
      return method("string." + name, [=](const Value &s, V &a) {
        std::u16string str = self(s);
        size_t len = str.size();
        if (name == "slice") {
          size_t b = clampIndex(argNum(*this, a, 0, 0), len);
          size_t e = clampIndex(argNum(*this, a, 1, double(len)), len);
          return Value::str(b < e ? str.substr(b, e - b) : u"");
        }
        if (name == "substring") {
          double b = std::clamp(integer(argNum(*this, a, 0, 0)), 0.0, double(len));
          double e = std::clamp(integer(argNum(*this, a, 1, double(len))), 0.0, double(len));
          if (b > e)
            std::swap(b, e);
          return Value::str(str.substr(size_t(b), size_t(e - b)));
        }
        size_t b = clampIndex(argNum(*this, a, 0, 0), len);
        double n = std::clamp(integer(argNum(*this, a, 1, double(len))), 0.0, double(len - b));
        return Value::str(str.substr(b, size_t(n)));
      });
    if (name == "split")
      return method("string.split", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        Object *r = alloc(Object::Array);
        if (a.empty() || a[0].isUndefined()) {
          r->elems.push_back(Value::str(str));
          return Value::obj(r);
        }
        if (a[0].isObj() && a[0].o->kind == Object::RegExp) {
          Object *re = a[0].o;
          std::string utf8 = regexInput(str, re);
          size_t pos = 0;
          std::smatch m;
          while (pos <= utf8.size()) {
            step();
            std::string sub = utf8.substr(pos);
            if (!std::regex_search(sub, m, re->compiled)) {
              r->elems.push_back(Value::str(toU16(sub)));
              break;
            }
            size_t mpos = size_t(m.position()), mlen = size_t(m.length());
            r->elems.push_back(Value::str(toU16(sub.substr(0, mpos))));
            for (size_t g = 1; g < m.size(); ++g)
              r->elems.push_back(m[g].matched ? Value::str(toU16(m[g].str())) : Value());
            if (mlen == 0) {
              if (pos + mpos >= utf8.size())
                break;
              pos += mpos + 1;
            } else {
              pos += mpos + mlen;
            }
          }
          return Value::obj(r);
        }
        if (a[0].isObj())
          throw Unsupported{"split by an object"};
        std::u16string sep = toStr(a[0]);
        if (sep.empty()) {
          for (char16_t c : str)
            r->elems.push_back(Value::str(std::u16string(1, c)));
          return Value::obj(r);
        }
        size_t pos = 0;
        while (true) {
          step();
          size_t p = str.find(sep, pos);
          if (p == std::u16string::npos) {
            r->elems.push_back(Value::str(str.substr(pos)));
            break;
          }
          r->elems.push_back(Value::str(str.substr(pos, p - pos)));
          pos = p + sep.size();
        }
        return Value::obj(r);
      });
    if (name == "replace")
      return method("string.replace", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        if (a.size() < 2)
          throw Unsupported{"replace with fewer than 2 arguments"};
        bool fnRepl = a[1].isObj() && (a[1].o->kind == Object::Function || a[1].o->kind == Object::NativeFn);
        if (a[1].isObj() && !fnRepl)
          throw Unsupported{"replace with an object"};
        if (a[0].isObj() && a[0].o->kind == Object::RegExp) {
          Object *re = a[0].o;
          std::string utf8 = regexInput(str, re);
          std::u16string repStr = fnRepl ? u"" : toStr(a[1]);
          std::string out;
          size_t pos = 0;
          std::smatch m;
          auto applyRepl = [&](const std::smatch &mm, size_t absPos) -> std::string {
            if (fnRepl) {
              std::vector<Value> cargs;
              cargs.push_back(Value::str(toU16(mm[0].str())));
              for (size_t g = 1; g < mm.size(); ++g)
                cargs.push_back(mm[g].matched ? Value::str(toU16(mm[g].str())) : Value());
              cargs.push_back(Value::num(double(absPos)));
              cargs.push_back(Value::str(str));
              return toUTF8(toStr(callValue(a[1], Value(), cargs)));
            }
            std::string repUtf8 = toUTF8(repStr);
            if (repUtf8.find('$') == std::string::npos)
              return repUtf8;
            std::string r;
            for (size_t i = 0; i < repUtf8.size(); ++i) {
              if (repUtf8[i] != '$' || i + 1 >= repUtf8.size()) {
                r += repUtf8[i];
                continue;
              }
              char nxt = repUtf8[++i];
              if (nxt == '$')
                r += '$';
              else if (nxt == '&')
                r += mm[0].str();
              else if (nxt == '`')
                r += utf8.substr(0, absPos);
              else if (nxt == '\'')
                r += utf8.substr(absPos + size_t(mm.length()));
              else if (nxt >= '1' && nxt <= '9' && size_t(nxt - '0') < mm.size())
                r += mm[size_t(nxt - '0')].str();
              else
                throw Unsupported{"replace with $ pattern"};
            }
            return r;
          };
          while (pos <= utf8.size()) {
            step();
            auto flags = pos > 0 ? std::regex_constants::match_prev_avail : std::regex_constants::match_default;
            if (!std::regex_search(utf8.cbegin() + long(pos), utf8.cend(), m, re->compiled, flags)) {
              out.append(utf8, pos, std::string::npos);
              break;
            }
            size_t mpos = pos + size_t(m.position()), mlen = size_t(m.length());
            out.append(utf8, pos, mpos - pos);
            out += applyRepl(m, mpos);
            if (out.size() > budget.maxString)
              throw Unsupported{"string too long"};
            pos = mpos + mlen;
            if (!re->reGlobal) {
              out.append(utf8, pos, std::string::npos);
              break;
            }
            if (mlen == 0) {
              if (pos >= utf8.size())
                break;
              out += utf8[pos++];
            }
          }
          return Value::str(checkLength(toU16(out)));
        }
        if (a[0].isObj())
          throw Unsupported{"replace with an object"};
        std::u16string pat = toStr(a[0]);
        size_t p = str.find(pat);
        if (p != std::u16string::npos) {
          std::u16string rep;
          if (fnRepl) {
            std::vector<Value> cargs{Value::str(pat), Value::num(double(p)), Value::str(str)};
            rep = toStr(callValue(a[1], Value(), cargs));
          } else {
            rep = toStr(a[1]);
            if (rep.find(u'$') != std::u16string::npos)
              throw Unsupported{"replace with $ patterns"};
          }
          str.replace(p, pat.size(), rep);
        }
        return Value::str(checkLength(str));
      });
    if (name == "match")
      return method("string.match", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        Object *re = (!a.empty() && a[0].isObj() && a[0].o->kind == Object::RegExp)
                         ? a[0].o
                         : makeRegExp(a.empty() || a[0].isUndefined() ? "" : toUTF8(toStr(a[0])), "").o;
        std::string utf8 = regexInput(str, re);
        std::smatch m;
        if (!re->reGlobal) {
          if (!std::regex_search(utf8, m, re->compiled))
            return Value::prim(JsValue::null());
          Object *r = alloc(Object::Array);
          for (size_t g = 0; g < m.size(); ++g)
            r->elems.push_back(m[g].matched ? Value::str(toU16(m[g].str())) : Value());
          r->props[u"index"] = Value::num(double(m.position()));
          r->props[u"input"] = Value::str(str);
          return Value::obj(r);
        }
        Object *r = alloc(Object::Array);
        size_t pos = 0;
        while (pos <= utf8.size()) {
          step();
          auto flags = pos > 0 ? std::regex_constants::match_prev_avail : std::regex_constants::match_default;
          if (!std::regex_search(utf8.cbegin() + long(pos), utf8.cend(), m, re->compiled, flags))
            break;
          r->elems.push_back(Value::str(toU16(m[0].str())));
          pos += size_t(m.position()) + std::max<size_t>(size_t(m.length()), 1);
        }
        return r->elems.empty() ? Value::prim(JsValue::null()) : Value::obj(r);
      });
    if (name == "search")
      return method("string.search", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        Object *re = (!a.empty() && a[0].isObj() && a[0].o->kind == Object::RegExp)
                         ? a[0].o
                         : makeRegExp(a.empty() || a[0].isUndefined() ? "" : toUTF8(toStr(a[0])), "").o;
        std::string utf8 = regexInput(str, re);
        std::smatch m;
        if (!std::regex_search(utf8, m, re->compiled))
          return Value::num(-1);
        return Value::num(double(m.position()));
      });
    if (name == "toUpperCase" || name == "toLowerCase")
      return method("string." + name, [=](const Value &s, V &) {
        std::u16string str = self(s);
        for (char16_t &c : str) {
          if (c > 0x7F)
            throw Unsupported{"case mapping beyond ASCII"};
          c = name == "toUpperCase" ? char16_t(std::toupper(c)) : char16_t(std::tolower(c));
        }
        return Value::str(str);
      });
    if (name == "trim")
      return method("string.trim", [=](const Value &s, V &) {
        std::u16string str = self(s);
        auto sp = [](char16_t c) { return c == u' ' || c == u'\t' || c == u'\n' || c == u'\r' || c == u'\v' || c == u'\f' || c == 0xA0 || c == 0xFEFF; };
        size_t b = 0, e = str.size();
        while (b < e && sp(str[b]))
          ++b;
        while (e > b && sp(str[e - 1]))
          --e;
        return Value::str(str.substr(b, e - b));
      });
    if (name == "concat")
      return method("string.concat", [=](const Value &s, V &a) {
        std::u16string str = self(s);
        for (Value &x : a)
          str += toStr(x);
        return Value::str(checkLength(str));
      });
    if (name == "repeat")
      return method("string.repeat", [=](const Value &s, V &a) {
        std::u16string str = self(s), out;
        double n = integer(argNum(*this, a, 0, 0));
        if (n < 0 || std::isinf(n))
          throwError("RangeError", "Invalid count value");
        if (n * double(str.size()) > double(budget.maxString))
          throw Unsupported{"string too long"};
        for (double i = 0; i < n; ++i)
          out += str;
        return Value::str(out);
      });
    if (name == "toString" || name == "valueOf")
      return method("string.toString", [=](const Value &s, V &) { return Value::str(self(s)); });
    return Value();
  }

  Value numberMethod(const std::u16string &k) {
    if (k == u"toString")
      return method("number.toString", [this](const Value &self, std::vector<Value> &a) {
        double d = toNum(self);
        double radix = argNum(*this, a, 0, 10);
        if (radix == 10)
          return Value::str(u(numberToString(d)));
        if (radix < 2 || radix > 36 || radix != std::floor(radix))
          throwError("RangeError", "toString() radix must be between 2 and 36");
        if (d != std::floor(d) || std::fabs(d) > 9007199254740992.0)
          throw Unsupported{"Number.prototype.toString with a radix for a non-integer"};
        bool neg = d < 0;
        uint64_t v = uint64_t(std::fabs(d));
        std::string s;
        do {
          unsigned dg = unsigned(v % uint64_t(radix));
          s.insert(s.begin(), char(dg < 10 ? '0' + dg : 'a' + dg - 10));
          v /= uint64_t(radix);
        } while (v);
        return Value::str(u((neg ? "-" : "") + s));
      });
    if (k == u"valueOf")
      return method("number.valueOf", [this](const Value &self, std::vector<Value> &) { return Value::num(toNum(self)); });
    return Value();
  }

  Value arrayMethod(const std::u16string &k) {
    std::string name = toUTF8(k);
    using V = std::vector<Value>;
    auto arr = [](const Value &s) -> Object * {
      if (!s.isObj() || s.o->kind != Object::Array)
        throw Unsupported{"array method on a non-array"};
      return s.o;
    };
    if (name == "push")
      return method("array.push", [=](const Value &s, V &a) {
        Object *o = arr(s);
        for (Value &x : a)
          o->elems.push_back(x);
        return Value::num(double(o->elems.size()));
      });
    if (name == "pop")
      return method("array.pop", [=](const Value &s, V &) {
        Object *o = arr(s);
        if (o->elems.empty())
          return Value();
        Value v = o->elems.back();
        o->elems.pop_back();
        return v;
      });
    if (name == "shift")
      return method("array.shift", [=](const Value &s, V &) {
        Object *o = arr(s);
        if (o->elems.empty())
          return Value();
        step();
        Value v = o->elems.front();
        o->elems.erase(o->elems.begin());
        return v;
      });
    if (name == "unshift")
      return method("array.unshift", [=](const Value &s, V &a) {
        Object *o = arr(s);
        o->elems.insert(o->elems.begin(), a.begin(), a.end());
        return Value::num(double(o->elems.size()));
      });
    if (name == "slice")
      return method("array.slice", [=](const Value &s, V &a) {
        Object *o = arr(s);
        size_t len = o->elems.size();
        size_t b = clampIndex(argNum(*this, a, 0, 0), len), e = clampIndex(argNum(*this, a, 1, double(len)), len);
        Object *r = alloc(Object::Array);
        if (b < e)
          r->elems.assign(o->elems.begin() + long(b), o->elems.begin() + long(e));
        return Value::obj(r);
      });
    if (name == "splice")
      return method("array.splice", [=](const Value &s, V &a) {
        Object *o = arr(s);
        size_t len = o->elems.size();
        size_t b = clampIndex(argNum(*this, a, 0, 0), len);
        size_t n = a.size() < 2 ? len - b : size_t(std::clamp(integer(toNum(a[1])), 0.0, double(len - b)));
        Object *r = alloc(Object::Array);
        r->elems.assign(o->elems.begin() + long(b), o->elems.begin() + long(b + n));
        o->elems.erase(o->elems.begin() + long(b), o->elems.begin() + long(b + n));
        if (a.size() > 2)
          o->elems.insert(o->elems.begin() + long(b), a.begin() + 2, a.end());
        return Value::obj(r);
      });
    if (name == "indexOf" || name == "includes")
      return method("array." + name, [=](const Value &s, V &a) {
        Object *o = arr(s);
        Value x = a.empty() ? Value() : a[0];
        for (size_t i = 0; i < o->elems.size(); ++i) {
          const Value &e = o->elems[i];
          bool same = e.isObj() || x.isObj() ? e.o == x.o : strictEquals(e.p, x.p);
          if (same)
            return name == "includes" ? Value::boolean(true) : Value::num(double(i));
        }
        return name == "includes" ? Value::boolean(false) : Value::num(-1);
      });
    if (name == "join")
      return method("array.join", [=](const Value &s, V &a) {
        Object *o = arr(s);
        std::u16string sep = a.empty() || a[0].isUndefined() ? u"," : toStr(a[0]), out;
        for (size_t i = 0; i < o->elems.size(); ++i) {
          if (i)
            out += sep;
          if (!o->elems[i].isNullish())
            out += toStr(o->elems[i]);
          step();
        }
        return Value::str(checkLength(out));
      });
    if (name == "concat")
      return method("array.concat", [=](const Value &s, V &a) {
        Object *o = arr(s);
        Object *r = alloc(Object::Array);
        r->elems = o->elems;
        for (Value &x : a) {
          if (x.isObj() && x.o->kind == Object::Array)
            r->elems.insert(r->elems.end(), x.o->elems.begin(), x.o->elems.end());
          else
            r->elems.push_back(x);
        }
        return Value::obj(r);
      });
    if (name == "reverse")
      return method("array.reverse", [=](const Value &s, V &) {
        Object *o = arr(s);
        std::reverse(o->elems.begin(), o->elems.end());
        return s;
      });
    if (name == "map" || name == "forEach" || name == "filter")
      return method("array." + name, [=](const Value &s, V &a) {
        Object *o = arr(s);
        if (a.empty())
          throwError("TypeError", "undefined is not a function");
        Object *r = alloc(Object::Array);
        for (size_t i = 0; i < o->elems.size(); ++i) {
          std::vector<Value> args{o->elems[i], Value::num(double(i)), s};
          Value v = callValue(a[0], a.size() > 1 ? a[1] : Value(), args);
          if (name == "map")
            r->elems.push_back(v);
          else if (name == "filter" && truthy(v))
            r->elems.push_back(o->elems[i]);
        }
        return name == "forEach" ? Value() : Value::obj(r);
      });
    if (name == "flat" || name == "fill" || name == "find" || name == "entries" || name == "sort")
      return method("array." + name, [=](const Value &, V &) -> Value {
        throw Unsupported{"Array.prototype." + name};
      });
    return Value();
  }

  Value functionMethod(const std::u16string &k) {
    if (k == u"toString")
      return method("function.toString", [this](const Value &self, std::vector<Value> &) {
        return Value::str(toStr(self));
      });
    if (k == u"call")
      return method("function.call", [this](const Value &self, std::vector<Value> &a) {
        Value t = a.empty() ? Value() : a[0];
        std::vector<Value> rest(a.size() > 1 ? a.begin() + 1 : a.end(), a.end());
        return callValue(self, t, rest);
      });
    if (k == u"apply")
      return method("function.apply", [this](const Value &self, std::vector<Value> &a) {
        Value t = a.empty() ? Value() : a[0];
        std::vector<Value> args;
        if (a.size() > 1 && a[1].isObj() && a[1].o->kind == Object::Array)
          args = a[1].o->elems;
        else if (a.size() > 1 && !a[1].isNullish())
          throw Unsupported{"apply with an array-like"};
        return callValue(self, t, args);
      });
    if (k == u"bind")
      return method("function.bind", [this](const Value &self, std::vector<Value> &a) {
        Value boundThis = a.empty() ? Value() : a[0];
        std::vector<Value> boundArgs(a.size() > 1 ? a.begin() + 1 : a.end(), a.end());
        return nativeFn("", [this, self, boundThis, boundArgs](const Value &, std::vector<Value> &callArgs) {
          std::vector<Value> full = boundArgs;
          full.insert(full.end(), callArgs.begin(), callArgs.end());
          return callValue(self, boundThis, full);
        });
      });
    return Value();
  }

  /// Validates and compiles a safe ASCII ECMAScript regular expression.
  /// Rejects nested quantifiers (ReDoS), lookbehinds, and unsupported flags.
  Value makeRegExp(const std::string &pattern, const std::string &flags) {
    if (pattern.size() > 2048)
      throw Unsupported{"RegExp too long"};
    for (unsigned char c : pattern)
      if (c >= 0x80)
        throw Unsupported{"non-ASCII RegExp"};
    bool flG = false, flI = false, flM = false;
    for (char c : flags) {
      if (c == 'g') {
        if (flG) throwError("SyntaxError", "Invalid flags");
        flG = true;
      } else if (c == 'i') {
        if (flI) throwError("SyntaxError", "Invalid flags");
        flI = true;
      } else if (c == 'm') {
        if (flM) throwError("SyntaxError", "Invalid flags");
        flM = true;
      } else {
        throw Unsupported{std::string("RegExp flag ") + c};
      }
    }
    // Check for nested quantifiers / lookbehinds, and escape lone { / } so
    // libstdc++ std::regex accepts JS patterns like `{\w+`.
    std::string out;
    out.reserve(pattern.size() + 16);
    bool inClass = false;
    std::vector<bool> groupQuant;
    auto isQuantAt = [&](size_t j, size_t &end) -> bool {
      if (j >= pattern.size())
        return false;
      if (pattern[j] == '*' || pattern[j] == '+') {
        end = j + 1;
        return true;
      }
      if (pattern[j] == '{') {
        size_t k = j + 1;
        if (k < pattern.size() && std::isdigit((unsigned char)pattern[k])) {
          while (k < pattern.size() && std::isdigit((unsigned char)pattern[k]))
            ++k;
          if (k < pattern.size() && pattern[k] == ',') {
            ++k;
            while (k < pattern.size() && std::isdigit((unsigned char)pattern[k]))
              ++k;
          }
          if (k < pattern.size() && pattern[k] == '}') {
            end = k + 1;
            return true;
          }
        }
      }
      return false;
    };
    for (size_t i = 0; i < pattern.size(); ++i) {
      char c = pattern[i];
      if (c == '\\') {
        if (i + 1 >= pattern.size())
          throwError("SyntaxError", "Invalid regular expression");
        out += c;
        out += pattern[++i];
        continue;
      }
      if (inClass) {
        if (c == ']')
          inClass = false;
        out += c;
        continue;
      }
      if (c == '[') {
        inClass = true;
        out += c;
        continue;
      }
      if (c == '(') {
        if (i + 2 < pattern.size() && pattern[i + 1] == '?' && pattern[i + 2] == '<')
          throw Unsupported{"lookbehind in RegExp"};
        if (groupQuant.size() >= 32)
          throw Unsupported{"deeply nested RegExp"};
        groupQuant.push_back(false);
        out += c;
        continue;
      }
      if (c == ')') {
        if (groupQuant.empty())
          throwError("SyntaxError", "Unmatched ')'");
        bool hadQ = groupQuant.back();
        groupQuant.pop_back();
        out += c;
        size_t qend = 0;
        if (isQuantAt(i + 1, qend)) {
          if (hadQ)
            throw Unsupported{"nested quantifier in RegExp"};
          if (!groupQuant.empty())
            groupQuant.back() = true;
        } else if (hadQ && !groupQuant.empty()) {
          groupQuant.back() = true;
        }
        continue;
      }
      if (c == '*' || c == '+') {
        if (!groupQuant.empty())
          groupQuant.back() = true;
        out += c;
        continue;
      }
      if (c == '{') {
        size_t qend = 0;
        if (isQuantAt(i, qend)) {
          if (!groupQuant.empty())
            groupQuant.back() = true;
          out.append(pattern, i, qend - i);
          i = qend - 1;
        } else {
          out += "\\{";
        }
        continue;
      }
      if (c == '}') {
        out += "\\}";
        continue;
      }
      out += c;
    }
    Object *re = alloc(Object::RegExp);
    re->rePattern = pattern;
    re->reFlags = flags;
    re->reGlobal = flG;
    re->reIgnoreCase = flI;
    re->reMultiline = flM;
    re->props[u"lastIndex"] = Value::num(0);
    auto rflags = std::regex_constants::ECMAScript;
    if (flI)
      rflags |= std::regex_constants::icase;
    if (flM) {
#if defined(_MSC_VER)
      throw Unsupported{"RegExp /m flag unsupported on MSVC STL"};
#else
      rflags |= std::regex_constants::multiline;
#endif
    }
    try {
      re->compiled = std::regex(out, rflags);
    } catch (const std::regex_error &) {
      throw Unsupported{"unsupported RegExp syntax"};
    }
    return Value::obj(re);
  }

  /// Prepares a string for std::regex matching against an ASCII RegExp.
  std::string regexInput(const std::u16string &s, const Object *re) {
    bool nonAscii = false;
    for (char16_t c : s)
      if (c >= 0x80) {
        nonAscii = true;
        break;
      }
    if (nonAscii && (re->rePattern.find('.') != std::string::npos || re->rePattern.find("[^") != std::string::npos))
      throw Unsupported{"RegExp on non-ASCII string"};
    return toUTF8(s);
  }

  Value regexpProperty(Object *re, const std::u16string &k) {
    if (k == u"source")
      return Value::str(u(re->rePattern.empty() ? "(?:)" : re->rePattern));
    if (k == u"flags")
      return Value::str(u(re->reFlags));
    if (k == u"global")
      return Value::boolean(re->reGlobal);
    if (k == u"ignoreCase")
      return Value::boolean(re->reIgnoreCase);
    if (k == u"multiline")
      return Value::boolean(re->reMultiline);
    if (k == u"test")
      return method("regexp.test", [this](const Value &self, std::vector<Value> &a) {
        if (!self.isObj() || self.o->kind != Object::RegExp)
          throwError("TypeError", "RegExp.prototype.test called on incompatible receiver");
        Object *r = self.o;
        std::u16string str = a.empty() ? u"undefined" : toStr(a[0]);
        std::string utf8 = regexInput(str, r);
        size_t pos = 0;
        if (r->reGlobal) {
          double li = integer(toNum(r->props[u"lastIndex"]));
          if (li < 0 || li > double(utf8.size())) {
            r->props[u"lastIndex"] = Value::num(0);
            return Value::boolean(false);
          }
          pos = size_t(li);
        }
        std::smatch m;
        auto flags = pos > 0 ? std::regex_constants::match_prev_avail : std::regex_constants::match_default;
        bool ok = std::regex_search(utf8.cbegin() + long(pos), utf8.cend(), m, r->compiled, flags);
        if (r->reGlobal)
          r->props[u"lastIndex"] = Value::num(ok ? double(pos + size_t(m.position()) + size_t(m.length())) : 0);
        return Value::boolean(ok);
      });
    if (k == u"exec")
      return method("regexp.exec", [this](const Value &self, std::vector<Value> &a) {
        if (!self.isObj() || self.o->kind != Object::RegExp)
          throwError("TypeError", "RegExp.prototype.exec called on incompatible receiver");
        Object *r = self.o;
        std::u16string str = a.empty() ? u"undefined" : toStr(a[0]);
        std::string utf8 = regexInput(str, r);
        size_t pos = 0;
        if (r->reGlobal) {
          double li = integer(toNum(r->props[u"lastIndex"]));
          if (li < 0 || li > double(utf8.size())) {
            r->props[u"lastIndex"] = Value::num(0);
            return Value::prim(JsValue::null());
          }
          pos = size_t(li);
        }
        std::smatch m;
        auto flags = pos > 0 ? std::regex_constants::match_prev_avail : std::regex_constants::match_default;
        if (!std::regex_search(utf8.cbegin() + long(pos), utf8.cend(), m, r->compiled, flags)) {
          if (r->reGlobal)
            r->props[u"lastIndex"] = Value::num(0);
          return Value::prim(JsValue::null());
        }
        size_t mpos = pos + size_t(m.position());
        if (r->reGlobal)
          r->props[u"lastIndex"] = Value::num(double(mpos + size_t(m.length())));
        Object *arr = alloc(Object::Array);
        for (size_t g = 0; g < m.size(); ++g)
          arr->elems.push_back(m[g].matched ? Value::str(toU16(m[g].str())) : Value());
        arr->props[u"index"] = Value::num(double(mpos));
        arr->props[u"input"] = Value::str(str);
        return Value::obj(arr);
      });
    if (k == u"toString")
      return method("regexp.toString", [this](const Value &self, std::vector<Value> &) {
        return Value::str(toStr(self));
      });
    return Value();
  }

  static int fromHex(char16_t c) {
    if (c >= u'0' && c <= u'9')
      return c - u'0';
    if (c >= u'a' && c <= u'f')
      return c - u'a' + 10;
    if (c >= u'A' && c <= u'F')
      return c - u'A' + 10;
    return -1;
  }

  std::u16string decodeURIComponentImpl(const std::u16string &s) {
    std::u16string out;
    for (size_t i = 0; i < s.size();) {
      if (s[i] != u'%') {
        out += s[i++];
        continue;
      }
      // the byte written as %XY at j, or -1
      auto byteAt = [&](size_t j) -> int {
        if (j + 2 >= s.size() || s[j] != u'%' || fromHex(s[j + 1]) < 0 || fromHex(s[j + 2]) < 0)
          return -1;
        return fromHex(s[j + 1]) * 16 + fromHex(s[j + 2]);
      };
      int b0 = byteAt(i);
      if (b0 < 0)
        throwError("URIError", "URI malformed");
      int n = b0 < 0x80 ? 1 : (b0 >> 5) == 6 ? 2 : (b0 >> 4) == 14 ? 3 : (b0 >> 3) == 30 ? 4 : 0;
      if (!n)
        throwError("URIError", "URI malformed");
      uint32_t cp = n == 1 ? uint32_t(b0) : uint32_t(b0 & (0xFF >> (n + 1)));
      for (int k = 1; k < n; ++k) {
        int b = byteAt(i + 3 * size_t(k));
        if (b < 0 || (b & 0xC0) != 0x80)
          throwError("URIError", "URI malformed");
        cp = (cp << 6) | uint32_t(b & 0x3F);
      }
      if ((n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) || (n == 4 && (cp < 0x10000 || cp > 0x10FFFF)) ||
          (cp >= 0xD800 && cp <= 0xDFFF))
        throwError("URIError", "URI malformed");
      if (cp >= 0x10000) {
        cp -= 0x10000;
        out += char16_t(0xD800 + (cp >> 10));
        out += char16_t(0xDC00 + (cp & 0x3FF));
      } else {
        out += char16_t(cp);
      }
      i += 3 * size_t(n);
    }
    return out;
  }

  std::u16string atobImpl(const std::u16string &in) {
    static const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::u16string s;
    for (char16_t c : in)
      if (!(c == u' ' || c == u'\t' || c == u'\n' || c == u'\f' || c == u'\r'))
        s += c;
    if (s.size() % 4 == 0 && !s.empty() && s.back() == u'=') {
      s.pop_back();
      if (!s.empty() && s.back() == u'=')
        s.pop_back();
    }
    if (s.size() % 4 == 1)
      throwError("InvalidCharacterError", "invalid base64");
    std::u16string out;
    uint32_t acc = 0;
    int bits = 0;
    for (char16_t c : s) {
      size_t v = c < 0x80 ? alphabet.find(char(c)) : std::string::npos;
      if (v == std::string::npos)
        throwError("InvalidCharacterError", "invalid base64");
      acc = (acc << 6) | uint32_t(v);
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        out += char16_t((acc >> bits) & 0xFF);
      }
    }
    return out;
  }

  static double parseIntImpl(const std::u16string &in, double radixArg) {
    size_t i = 0;
    while (i < in.size() && (in[i] == u' ' || in[i] == u'\t' || in[i] == u'\n' || in[i] == u'\r' || in[i] == u'\v' ||
                             in[i] == u'\f' || in[i] == 0xA0 || in[i] == 0xFEFF || in[i] == 0x2028 || in[i] == 0x2029))
      ++i;
    int sign = 1;
    if (i < in.size() && (in[i] == u'+' || in[i] == u'-')) {
      sign = in[i] == u'-' ? -1 : 1;
      ++i;
    }
    int radix = int(toInt32(radixArg));
    bool stripPrefix = true;
    if (radix != 0) {
      if (radix < 2 || radix > 36)
        return NAN;
      if (radix != 16)
        stripPrefix = false;
    } else {
      radix = 10;
    }
    if (stripPrefix && i + 1 < in.size() && in[i] == u'0' && (in[i + 1] == u'x' || in[i + 1] == u'X')) {
      i += 2;
      radix = 16;
    }
    std::string digits;
    for (; i < in.size(); ++i) {
      int d = fromHex(in[i]);
      if (d < 0 && in[i] < 0x80 && std::isalpha(char(in[i])))
        d = std::tolower(char(in[i])) - 'a' + 10;
      if (d < 0 || d >= radix)
        break;
      digits += char(in[i]);
    }
    if (digits.empty())
      return NAN;
    double v;
    if (radix == 10) {
      APFloat f(APFloat::IEEEdouble());
      auto st = f.convertFromString(digits, APFloat::rmNearestTiesToEven);
      if (!st)
        consumeError(st.takeError());
      v = f.convertToDouble();
    } else {
      v = 0;
      for (char c : digits) {
        int d = fromHex(char16_t(c));
        if (d < 0)
          d = std::tolower(c) - 'a' + 10;
        v = v * radix + d;
      }
    }
    return sign * v;
  }

  void installGlobals() {
    using V = std::vector<Value>;
    globals[u"undefined"] = Value();
    globals[u"NaN"] = Value::num(NAN);
    globals[u"Infinity"] = Value::num(INFINITY);
    globals[u"parseInt"] = nativeFn("parseInt", [this](const Value &, V &a) {
      std::u16string s = a.empty() ? u"undefined" : toStr(a[0]);
      return Value::num(parseIntImpl(s, a.size() > 1 && !a[1].isUndefined() ? toNum(a[1]) : 0));
    });
    globals[u"parseFloat"] = nativeFn("parseFloat", [this](const Value &, V &a) {
      std::u16string s = a.empty() ? u"undefined" : toStr(a[0]);
      // the longest prefix that is a decimal literal
      size_t i = 0;
      while (i < s.size() && (s[i] == u' ' || s[i] == u'\t' || s[i] == u'\n' || s[i] == u'\r'))
        ++i;
      for (size_t e = s.size(); e > i; --e) {
        double d = stringToNumber(s.substr(i, e - i));
        std::u16string part = s.substr(i, e - i);
        if (!std::isnan(d) && part.find(u'x') == std::u16string::npos && part.find(u'X') == std::u16string::npos &&
            part.find(u'o') == std::u16string::npos && part.find(u'b') == std::u16string::npos)
          return Value::num(d);
      }
      return Value::num(NAN);
    });
    globals[u"isNaN"] = nativeFn("isNaN", [this](const Value &, V &a) {
      return Value::boolean(std::isnan(a.empty() ? NAN : toNum(a[0])));
    });
    globals[u"isFinite"] = nativeFn("isFinite", [this](const Value &, V &a) {
      return Value::boolean(std::isfinite(a.empty() ? NAN : toNum(a[0])));
    });
    Value stringFn = nativeFn("String", [this](const Value &, V &a) {
      return Value::str(a.empty() ? u"" : toStr(a[0]));
    });
    stringFn.o->props[u"fromCharCode"] = nativeFn("fromCharCode", [this](const Value &, V &a) {
      std::u16string s;
      for (Value &x : a)
        s += char16_t(toUint32(toNum(x)) & 0xFFFF);
      return Value::str(s);
    });
    stringFn.o->props[u"fromCodePoint"] = nativeFn("fromCodePoint", [this](const Value &, V &a) {
      std::u16string s;
      for (Value &x : a) {
        double cp = toNum(x);
        if (cp < 0 || cp > 0x10FFFF || cp != std::floor(cp))
          throwError("RangeError", "Invalid code point");
        uint32_t u = uint32_t(cp);
        if (u <= 0xFFFF) {
          s += char16_t(u);
        } else {
          u -= 0x10000;
          s += char16_t(0xD800 + (u >> 10));
          s += char16_t(0xDC00 + (u & 0x3FF));
        }
      }
      return Value::str(s);
    });
    globals[u"String"] = stringFn;
    Value numFn = nativeFn("Number", [this](const Value &, V &a) {
      return Value::num(a.empty() ? 0 : toNum(a[0]));
    });
    numFn.o->props[u"isNaN"] = nativeFn("isNaN", [](const Value &, V &a) {
      return Value::boolean(!a.empty() && !a[0].isObj() && a[0].p.kind == JsValue::Number && std::isnan(a[0].p.number));
    });
    numFn.o->props[u"isFinite"] = nativeFn("isFinite", [](const Value &, V &a) {
      return Value::boolean(!a.empty() && !a[0].isObj() && a[0].p.kind == JsValue::Number && std::isfinite(a[0].p.number));
    });
    numFn.o->props[u"isInteger"] = nativeFn("isInteger", [](const Value &, V &a) {
      return Value::boolean(!a.empty() && !a[0].isObj() && a[0].p.kind == JsValue::Number &&
                            std::isfinite(a[0].p.number) && a[0].p.number == std::floor(a[0].p.number));
    });
    numFn.o->props[u"parseInt"] = globals[u"parseInt"];
    numFn.o->props[u"parseFloat"] = globals[u"parseFloat"];
    globals[u"Number"] = numFn;
    globals[u"Boolean"] = nativeFn("Boolean", [this](const Value &, V &a) {
      return Value::boolean(!a.empty() && truthy(a[0]));
    });
    Value arrFn = nativeFn("Array", [this](const Value &, V &a) {
      Object *r = alloc(Object::Array);
      if (a.size() == 1 && !a[0].isObj() && a[0].p.kind == JsValue::Number) {
        double n = a[0].p.number;
        if (n < 0 || n > 1e7 || n != std::floor(n))
          throw Unsupported{"Array(n)"};
        r->elems.resize(size_t(n));
      } else {
        r->elems = a;
      }
      return Value::obj(r);
    });
    arrFn.o->props[u"isArray"] = nativeFn("isArray", [](const Value &, V &a) {
      return Value::boolean(!a.empty() && a[0].isObj() && a[0].o->kind == Object::Array);
    });
    globals[u"Array"] = arrFn;
    globals[u"RegExp"] = nativeFn("RegExp", [this](const Value &, V &a) {
      std::string pat = a.empty() || a[0].isUndefined() ? ""
                        : (a[0].isObj() && a[0].o->kind == Object::RegExp) ? a[0].o->rePattern
                                                                           : toUTF8(toStr(a[0]));
      std::string fl = a.size() > 1 && !a[1].isUndefined() ? toUTF8(toStr(a[1]))
                       : (!a.empty() && a[0].isObj() && a[0].o->kind == Object::RegExp) ? a[0].o->reFlags : "";
      return makeRegExp(pat, fl);
    });
    Value objFn = nativeFn("Object", [this](const Value &, V &a) {
      if (!a.empty() && a[0].isObj())
        return a[0];
      return Value::obj(alloc(Object::Plain));
    });
    objFn.o->props[u"keys"] = nativeFn("keys", [this](const Value &, V &a) {
      Object *r = alloc(Object::Array);
      if (!a.empty() && a[0].isObj()) {
        if (a[0].o->kind == Object::Array)
          for (size_t i = 0; i < a[0].o->elems.size(); ++i)
            r->elems.push_back(Value::str(u(std::to_string(i))));
        for (auto &[k, v] : a[0].o->props)
          r->elems.push_back(Value::str(k));
      }
      return Value::obj(r);
    });
    objFn.o->props[u"values"] = nativeFn("values", [this](const Value &, V &a) {
      Object *r = alloc(Object::Array);
      if (!a.empty() && a[0].isObj()) {
        if (a[0].o->kind == Object::Array)
          for (const Value &e : a[0].o->elems)
            r->elems.push_back(e);
        for (auto &[k, v] : a[0].o->props)
          r->elems.push_back(v);
      }
      return Value::obj(r);
    });
    objFn.o->props[u"entries"] = nativeFn("entries", [this](const Value &, V &a) {
      Object *r = alloc(Object::Array);
      if (!a.empty() && a[0].isObj()) {
        if (a[0].o->kind == Object::Array)
          for (size_t i = 0; i < a[0].o->elems.size(); ++i) {
            Object *p = alloc(Object::Array);
            p->elems = {Value::str(u(std::to_string(i))), a[0].o->elems[i]};
            r->elems.push_back(Value::obj(p));
          }
        for (auto &[k, v] : a[0].o->props) {
          Object *p = alloc(Object::Array);
          p->elems = {Value::str(k), v};
          r->elems.push_back(Value::obj(p));
        }
      }
      return Value::obj(r);
    });
    globals[u"Object"] = objFn;
    globals[u"decodeURIComponent"] = nativeFn("decodeURIComponent", [this](const Value &, V &a) {
      return Value::str(decodeURIComponentImpl(a.empty() ? u"undefined" : toStr(a[0])));
    });
    globals[u"encodeURIComponent"] = nativeFn("encodeURIComponent", [this](const Value &, V &a) {
      std::u16string s = a.empty() ? u"undefined" : toStr(a[0]);
      std::string utf8 = toUTF8(s);
      static const char hex[] = "0123456789ABCDEF";
      std::u16string out;
      for (unsigned char c : utf8) {
        bool safe = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '-' || c == '_' || c == '.' || c == '!' || c == '~' || c == '*' || c == '\'' ||
                    c == '(' || c == ')';
        if (safe) {
          out += char16_t(c);
        } else {
          out += u'%';
          out += char16_t(hex[c >> 4]);
          out += char16_t(hex[c & 0xF]);
        }
      }
      return Value::str(checkLength(out));
    });
    globals[u"escape"] = nativeFn("escape", [this](const Value &, V &a) {
      std::u16string s = a.empty() ? u"undefined" : toStr(a[0]);
      static const char hex[] = "0123456789ABCDEF";
      std::u16string out;
      for (char16_t c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
            c == '@' || c == '*' || c == '_' || c == '+' || c == '-' || c == '.' || c == '/') {
          out += c;
        } else if (c < 256) {
          out += u'%';
          out += char16_t(hex[(c >> 4) & 0xF]);
          out += char16_t(hex[c & 0xF]);
        } else {
          out += u"%u";
          out += char16_t(hex[(c >> 12) & 0xF]);
          out += char16_t(hex[(c >> 8) & 0xF]);
          out += char16_t(hex[(c >> 4) & 0xF]);
          out += char16_t(hex[c & 0xF]);
        }
      }
      return Value::str(checkLength(out));
    });
    globals[u"unescape"] = nativeFn("unescape", [this](const Value &, V &a) {
      std::u16string s = a.empty() ? u"undefined" : toStr(a[0]);
      std::u16string out;
      for (size_t i = 0; i < s.size();) {
        if (s[i] == u'%' && i + 5 < s.size() && s[i + 1] == u'u') {
          int h0 = fromHex(s[i + 2]), h1 = fromHex(s[i + 3]), h2 = fromHex(s[i + 4]), h3 = fromHex(s[i + 5]);
          if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
            out += char16_t((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
            i += 6;
            continue;
          }
        } else if (s[i] == u'%' && i + 2 < s.size()) {
          int h0 = fromHex(s[i + 1]), h1 = fromHex(s[i + 2]);
          if (h0 >= 0 && h1 >= 0) {
            out += char16_t((h0 << 4) | h1);
            i += 3;
            continue;
          }
        }
        out += s[i++];
      }
      return Value::str(checkLength(out));
    });
    globals[u"atob"] = nativeFn("atob", [this](const Value &, V &a) {
      return Value::str(atobImpl(a.empty() ? u"undefined" : toStr(a[0])));
    });
    globals[u"btoa"] = nativeFn("btoa", [this](const Value &, V &a) {
      std::u16string in = a.empty() ? u"undefined" : toStr(a[0]);
      static const char alpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
      std::u16string out;
      for (size_t i = 0; i < in.size(); i += 3) {
        for (size_t k = i; k < std::min(in.size(), i + 3); ++k)
          if (in[k] > 0xFF)
            throwError("InvalidCharacterError", "character outside Latin1");
        uint32_t b0 = in[i];
        uint32_t b1 = i + 1 < in.size() ? in[i + 1] : 0;
        uint32_t b2 = i + 2 < in.size() ? in[i + 2] : 0;
        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out += char16_t(alpha[(triple >> 18) & 63]);
        out += char16_t(alpha[(triple >> 12) & 63]);
        out += i + 1 < in.size() ? char16_t(alpha[(triple >> 6) & 63]) : u'=';
        out += i + 2 < in.size() ? char16_t(alpha[triple & 63]) : u'=';
      }
      return Value::str(checkLength(out));
    });
    Value jsonObj = Value::obj(alloc(Object::Plain));
    jsonObj.o->props[u"parse"] = nativeFn("parse", [this](const Value &, V &a) {
      std::string text = toUTF8(a.empty() ? u"undefined" : toStr(a[0]));
      auto parsed = json::parse(text);
      if (!parsed) {
        consumeError(parsed.takeError());
        throwError("SyntaxError", "Invalid JSON");
      }
      std::function<Value(const json::Value &)> conv = [&](const json::Value &jv) -> Value {
        step();
        if (jv.kind() == json::Value::Null)
          return Value::prim(JsValue::null());
        if (auto b = jv.getAsBoolean())
          return Value::boolean(*b);
        if (auto n = jv.getAsNumber())
          return Value::num(*n);
        if (auto s = jv.getAsString())
          return Value::str(toU16(*s));
        if (auto *arr = jv.getAsArray()) {
          Object *o = alloc(Object::Array);
          for (const json::Value &e : *arr)
            o->elems.push_back(conv(e));
          return Value::obj(o);
        }
        if (auto *obj = jv.getAsObject()) {
          Object *o = alloc(Object::Plain);
          for (const auto &kv : *obj)
            o->props[toU16(kv.first)] = conv(kv.second);
          return Value::obj(o);
        }
        return Value();
      };
      return conv(*parsed);
    });
    globals[u"JSON"] = jsonObj;
    Value math = Value::obj(alloc(Object::Plain));
    auto mathFn = [&](const char *name, double (*f)(double)) {
      math.o->props[u(name)] = nativeFn(name, [this, f](const Value &, V &a) {
        return Value::num(f(a.empty() ? NAN : toNum(a[0])));
      });
    };
    mathFn("floor", [](double d) { return std::floor(d); });
    mathFn("ceil", [](double d) { return std::ceil(d); });
    mathFn("abs", [](double d) { return std::fabs(d); });
    mathFn("trunc", [](double d) { return std::trunc(d); });
    mathFn("sqrt", [](double d) { return std::sqrt(d); });
    mathFn("round", [](double d) { return std::isfinite(d) ? std::floor(d + 0.5) : d; });
    math.o->props[u"max"] = nativeFn("max", [this](const Value &, V &a) {
      double r = -INFINITY;
      for (Value &x : a) {
        double d = toNum(x);
        if (std::isnan(d))
          return Value::num(NAN);
        r = std::max(r, d);
      }
      return Value::num(r);
    });
    math.o->props[u"min"] = nativeFn("min", [this](const Value &, V &a) {
      double r = INFINITY;
      for (Value &x : a) {
        double d = toNum(x);
        if (std::isnan(d))
          return Value::num(NAN);
        r = std::min(r, d);
      }
      return Value::num(r);
    });
    math.o->props[u"pow"] = nativeFn("pow", [this](const Value &, V &a) {
      auto r = evalBinary("**", JsValue::fromNumber(argNum(*this, a, 0, NAN)), JsValue::fromNumber(argNum(*this, a, 1, NAN)));
      return Value::num(r->number);
    });
    globals[u"Math"] = math;
  }

  // --- expressions ---

  Value eval(const Node *n, Frame *f) {
    step();
    switch (n->type) {
    case NodeType::Literal:
      switch (n->literalKind()) {
      case LiteralKind::String: return Value::str(n->ustr);
      case LiteralKind::Number: return Value::num(n->num);
      case LiteralKind::Boolean: return Value::boolean(n->num != 0);
      case LiteralKind::Null: return Value::prim(JsValue::null());
      case LiteralKind::RegExp: {
        StringRef raw = n->str;
        size_t slash = raw.rfind('/');
        if (slash == StringRef::npos || slash == 0)
          throw Unsupported{"malformed RegExp literal"};
        return makeRegExp(raw.slice(1, slash).str(), raw.drop_front(slash + 1).str());
      }
      default: throw Unsupported{"BigInt literal"};
      }
    case NodeType::TemplateLiteral: {
      std::u16string s;
      for (size_t i = 0; i < n->list.size(); ++i) {
        if (n->list[i]->has(kCookedInvalid))
          throw Unsupported{"template with an invalid escape"};
        s += n->list[i]->ustr;
        if (i < n->list2.size())
          s += toStr(eval(n->list2[i], f));
      }
      return Value::str(checkLength(s));
    }
    case NodeType::Identifier:
      return lookup(n, f);
    case NodeType::ThisExpression:
      return thisOf(f);
    case NodeType::ArrayExpression: {
      Object *a = alloc(Object::Array);
      for (const Node *e : n->list) {
        if (!e) {
          a->elems.push_back(Value());
        } else if (e->is(NodeType::SpreadElement)) {
          Value v = eval(e->a, f);
          if (!v.isObj() || v.o->kind != Object::Array)
            throw Unsupported{"spread of a non-array"};
          a->elems.insert(a->elems.end(), v.o->elems.begin(), v.o->elems.end());
        } else {
          a->elems.push_back(eval(e, f));
        }
      }
      return Value::obj(a);
    }
    case NodeType::ObjectExpression: {
      Object *o = alloc(Object::Plain);
      for (const Node *p : n->list) {
        if (!p->is(NodeType::Property) || (p->str != "init"))
          throw Unsupported{"object spread or accessor"};
        std::u16string k;
        if (p->has(kComputed))
          k = key(eval(p->a, f));
        else if (p->a->is(NodeType::Identifier))
          k = u(p->a->str);
        else
          k = key(eval(p->a, f));
        o->props[k] = p->has(kMethod) ? makeFunction(p->b, f) : eval(p->b, f);
      }
      return Value::obj(o);
    }
    case NodeType::FunctionExpression:
    case NodeType::ArrowFunctionExpression:
      return makeFunction(n, f);
    case NodeType::SequenceExpression: {
      Value v;
      for (const Node *e : n->list)
        v = eval(e, f);
      return v;
    }
    case NodeType::UnaryExpression:
      return unary(n, f);
    case NodeType::UpdateExpression: {
      Value old = getTarget(n->a, f);
      double o = toNum(old);
      Value nv = Value::num(n->str == "++" ? o + 1 : o - 1);
      setTarget(n->a, nv, f);
      return n->has(kPrefix) ? nv : Value::num(o);
    }
    case NodeType::BinaryExpression:
      return binary(n->str, eval(n->a, f), eval(n->b, f));
    case NodeType::LogicalExpression: {
      Value l = eval(n->a, f);
      if (n->str == "&&")
        return truthy(l) ? eval(n->b, f) : l;
      if (n->str == "||")
        return truthy(l) ? l : eval(n->b, f);
      return l.isNullish() ? eval(n->b, f) : l;
    }
    case NodeType::ConditionalExpression:
      return truthy(eval(n->a, f)) ? eval(n->b, f) : eval(n->c, f);
    case NodeType::AssignmentExpression:
      return assignment(n, f);
    case NodeType::MemberExpression: {
      Value o = eval(n->a, f);
      if (n->has(kOptional) && o.isNullish())
        throw ShortCircuit{};
      if (n->b->is(NodeType::PrivateIdentifier))
        throw Unsupported{"private field"};
      return get(o, n->has(kComputed) ? key(eval(n->b, f)) : u(n->b->str));
    }
    case NodeType::ChainExpression:
      try {
        return eval(n->a, f);
      } catch (const ShortCircuit &) {
        return Value();
      }
    case NodeType::CallExpression: {
      Value thisValue, callee;
      if (n->a->is(NodeType::MemberExpression)) {
        const Node *m = n->a;
        thisValue = eval(m->a, f);
        if (m->has(kOptional) && thisValue.isNullish())
          throw ShortCircuit{};
        callee = get(thisValue, m->has(kComputed) ? key(eval(m->b, f)) : u(m->b->str));
      } else if (n->a->is(NodeType::Super)) {
        throw Unsupported{"super"};
      } else {
        callee = eval(n->a, f);
      }
      if (n->has(kOptional) && callee.isNullish())
        throw ShortCircuit{};
      std::vector<Value> args = arguments(n->list, f);
      return callValue(callee, thisValue, args);
    }
    case NodeType::NewExpression: {
      Value callee = eval(n->a, f);
      std::vector<Value> args = arguments(n->list, f);
      if (callee.isObj() && callee.o->kind == Object::NativeFn &&
          (callee.o->name == "Array" || callee.o->name == "RegExp" || callee.o->name == "Object"))
        return callValue(callee, Value(), args);
      if (callee.isObj() && callee.o->kind == Object::Function && !callee.o->fn->is(NodeType::ArrowFunctionExpression)) {
        Object *self = alloc(Object::Plain);
        Value proto = get(callee, u"prototype");
        if (proto.isObj())
          self->proto = proto.o;
        Value r = callValue(callee, Value::obj(self), args);
        return r.isObj() ? r : Value::obj(self);
      }
      throw Unsupported{"new of this constructor"};
    }
    default:
      throw Unsupported{std::string("expression ") + nodeTypeName(n->type)};
    }
  }

  std::vector<Value> arguments(const std::vector<Node *> &list, Frame *f) {
    std::vector<Value> args;
    for (const Node *a : list) {
      if (a->is(NodeType::SpreadElement)) {
        Value v = eval(a->a, f);
        if (!v.isObj() || v.o->kind != Object::Array)
          throw Unsupported{"spread of a non-array"};
        args.insert(args.end(), v.o->elems.begin(), v.o->elems.end());
      } else {
        args.push_back(eval(a, f));
      }
    }
    return args;
  }

  Value unary(const Node *n, Frame *f) {
    StringRef op = n->str;
    if (op == "typeof" && n->a->is(NodeType::Identifier) && !scopes.bindingOf(n->a) &&
        !globals.count(u(n->a->str)))
      return Value::str(u"undefined"); // an undeclared global
    if (op == "delete") {
      if (!n->a->is(NodeType::MemberExpression))
        throw Unsupported{"delete of a non-member"};
      Value o = eval(n->a->a, f);
      std::u16string k = n->a->has(kComputed) ? key(eval(n->a->b, f)) : u(n->a->b->str);
      if (o.isObj())
        o.o->props.erase(k);
      return Value::boolean(true);
    }
    Value v = eval(n->a, f);
    if (v.isObj()) {
      if (op == "!")
        return Value::boolean(false);
      if (op == "typeof")
        return Value::str(v.o->kind == Object::Function || v.o->kind == Object::NativeFn ? u"function" : u"object");
      if (op == "void")
        return Value();
    }
    return Value::prim(*evalUnary(op, toPrimitive(v)));
  }

  Value binary(StringRef op, const Value &a, const Value &b) {
    if (op == "in" || op == "instanceof")
      throw Unsupported{"in / instanceof"};
    if (a.isObj() || b.isObj()) {
      if (op == "===" || op == "!==")
        return Value::boolean(((a.isObj() && b.isObj() && a.o == b.o)) == (op == "==="));
      if ((op == "==" || op == "!=") && a.isObj() && b.isObj())
        return Value::boolean((a.o == b.o) == (op == "=="));
      if ((op == "==" || op == "!=") && (a.isNullish() || b.isNullish()))
        return Value::boolean(op == "!=");
    }
    auto r = evalBinary(op, toPrimitive(a), toPrimitive(b));
    if (!r)
      throw Unsupported{"operator " + op.str()};
    if (r->kind == JsValue::String)
      checkLength(r->string);
    return Value::prim(*r);
  }

  Value getTarget(const Node *t, Frame *f) {
    if (t->is(NodeType::Identifier))
      return lookup(t, f);
    if (t->is(NodeType::MemberExpression)) {
      Value o = eval(t->a, f);
      return get(o, t->has(kComputed) ? key(eval(t->b, f)) : u(t->b->str));
    }
    throw Unsupported{"assignment target"};
  }
  void setTarget(const Node *t, const Value &v, Frame *f) {
    if (t->is(NodeType::Identifier)) {
      assign(t, v, f);
      return;
    }
    if (t->is(NodeType::MemberExpression)) {
      Value o = eval(t->a, f);
      put(o, t->has(kComputed) ? key(eval(t->b, f)) : u(t->b->str), v);
      return;
    }
    throw Unsupported{"assignment target"};
  }

  Value assignment(const Node *n, Frame *f) {
    const Node *t = n->a;
    if (!t->is(NodeType::Identifier) && !t->is(NodeType::MemberExpression))
      throw Unsupported{"destructuring assignment"};
    // a member target's object and key are evaluated once, first
    Value obj;
    std::u16string k;
    if (t->is(NodeType::MemberExpression)) {
      obj = eval(t->a, f);
      k = t->has(kComputed) ? key(eval(t->b, f)) : u(t->b->str);
    }
    auto current = [&] { return t->is(NodeType::Identifier) ? lookup(t, f) : get(obj, k); };
    auto store = [&](const Value &v) {
      if (t->is(NodeType::Identifier))
        assign(t, v, f);
      else
        put(obj, k, v);
      return v;
    };
    StringRef op = n->str;
    if (op == "=")
      return store(eval(n->b, f));
    if (op == "&&=" || op == "||=" || op == "?\?=") {
      Value c = current();
      bool assignIt = op == "&&=" ? truthy(c) : op == "||=" ? !truthy(c) : c.isNullish();
      return assignIt ? store(eval(n->b, f)) : c;
    }
    Value c = current();
    return store(binary(op.drop_back(), c, eval(n->b, f)));
  }

  // --- statements ---

  bool labelMatches(const Completion &c, const std::vector<std::string> &labels) {
    return c.label.empty() || std::find(labels.begin(), labels.end(), c.label) != labels.end();
  }

  /// Runs a loop body; true if the loop ends (break, return), with `out`.
  bool loopBody(const Node *body, Frame *f, const std::vector<std::string> &labels, Completion &out) {
    Completion c = exec(body, f);
    if (c.type == Completion::Break) {
      if (labelMatches(c, labels)) {
        out = Completion();
        return true;
      }
      out = c;
      return true;
    }
    if (c.type == Completion::Continue && !labelMatches(c, labels)) {
      out = c;
      return true;
    }
    if (c.type == Completion::Return) {
      out = c;
      return true;
    }
    return false;
  }

  Completion exec(const Node *n, Frame *f, std::vector<std::string> labels = {}) {
    step();
    switch (n->type) {
    case NodeType::EmptyStatement:
    case NodeType::DebuggerStatement:
    case NodeType::FunctionDeclaration: // hoisted
      return {};
    case NodeType::ExpressionStatement:
      eval(n->a, f);
      return {};
    case NodeType::VariableDeclaration:
      for (const Node *d : n->list) {
        if (!d->a->is(NodeType::Identifier))
          throw Unsupported{"destructuring declaration"};
        // (block bindings live in the function's frame: no per-block frames)
        if (d->b)
          define(d->a, eval(d->b, f), f);
        else if (n->str != "var" || (f == global && !global->vars.count(scopes.bindingOf(d->a))))
          define(d->a, Value(), f); // `var x;` keeps an earlier value
      }
      return {};
    case NodeType::BlockStatement: {
      hoistFunctions(n->list, f);
      for (const Node *s : n->list) {
        Completion c = exec(s, f);
        if (c.type != Completion::Normal)
          return c;
      }
      return {};
    }
    case NodeType::IfStatement:
      if (truthy(eval(n->a, f)))
        return exec(n->b, f);
      return n->c ? exec(n->c, f) : Completion();
    case NodeType::ReturnStatement: {
      Completion c;
      c.type = Completion::Return;
      if (n->a)
        c.value = eval(n->a, f);
      return c;
    }
    case NodeType::BreakStatement:
    case NodeType::ContinueStatement: {
      Completion c;
      c.type = n->is(NodeType::BreakStatement) ? Completion::Break : Completion::Continue;
      if (n->a)
        c.label = n->a->str;
      return c;
    }
    case NodeType::ThrowStatement:
      throw Thrown{eval(n->a, f)};
    case NodeType::LabeledStatement: {
      labels.push_back(n->a->str);
      const Node *body = n->d;
      bool loop = body->is(NodeType::ForStatement) || body->is(NodeType::WhileStatement) ||
                  body->is(NodeType::DoWhileStatement) || body->is(NodeType::ForInStatement) ||
                  body->is(NodeType::ForOfStatement) || body->is(NodeType::LabeledStatement);
      Completion c = exec(body, f, loop ? labels : std::vector<std::string>{});
      if (c.type == Completion::Break && c.label == n->a->str)
        return {};
      return c;
    }
    case NodeType::WhileStatement:
      while (truthy(eval(n->a, f))) {
        Completion out;
        if (loopBody(n->d, f, labels, out))
          return out;
      }
      return {};
    case NodeType::DoWhileStatement:
      do {
        Completion out;
        if (loopBody(n->d, f, labels, out))
          return out;
      } while (truthy(eval(n->a, f)));
      return {};
    case NodeType::ForStatement:
      if (n->a) {
        if (n->a->is(NodeType::VariableDeclaration))
          exec(n->a, f);
        else
          eval(n->a, f);
      }
      while (!n->b || truthy(eval(n->b, f))) {
        Completion out;
        if (loopBody(n->d, f, labels, out))
          return out;
        if (n->c)
          eval(n->c, f);
      }
      return {};
    case NodeType::ForInStatement:
    case NodeType::ForOfStatement: {
      Value coll = eval(n->b, f);
      std::vector<Value> items;
      if (n->is(NodeType::ForOfStatement)) {
        if (coll.isObj() && coll.o->kind == Object::Array)
          items = coll.o->elems;
        else if (!coll.isObj() && coll.p.kind == JsValue::String)
          for (char16_t c : coll.p.string)
            items.push_back(Value::str(std::u16string(1, c)));
        else
          throw Unsupported{"for-of over this value"};
      } else if (coll.isObj()) {
        if (coll.o->kind == Object::Array)
          for (size_t i = 0; i < coll.o->elems.size(); ++i)
            items.push_back(Value::str(u(std::to_string(i))));
        for (auto &[k, v] : coll.o->props)
          items.push_back(Value::str(k));
      }
      const Node *target = n->a->is(NodeType::VariableDeclaration) ? n->a->list[0]->a : n->a;
      for (Value &item : items) {
        if (target->is(NodeType::Identifier) && n->a->is(NodeType::VariableDeclaration))
          define(target, item, f);
        else
          setTarget(target, item, f);
        Completion out;
        if (loopBody(n->d, f, labels, out))
          return out;
      }
      return {};
    }
    case NodeType::SwitchStatement: {
      Value d = eval(n->a, f);
      int start = -1, def = -1;
      for (size_t i = 0; i < n->list.size() && start < 0; ++i) {
        const Node *c = n->list[i];
        if (!c->a) {
          def = int(i);
          continue;
        }
        Value t = eval(c->a, f);
        bool same = d.isObj() || t.isObj() ? d.o == t.o : strictEquals(d.p, t.p);
        if (same)
          start = int(i);
      }
      if (start < 0)
        start = def;
      if (start < 0)
        return {};
      for (size_t i = size_t(start); i < n->list.size(); ++i) {
        hoistFunctions(n->list[i]->list, f);
        for (const Node *s : n->list[i]->list) {
          Completion c = exec(s, f);
          if (c.type == Completion::Break && c.label.empty())
            return {};
          if (c.type != Completion::Normal)
            return c;
        }
      }
      return {};
    }
    case NodeType::TryStatement: {
      Completion result;
      bool rethrow = false;
      Thrown pending;
      try {
        result = exec(n->a, f);
      } catch (const Thrown &t) {
        if (n->b) {
          if (n->b->a) {
            if (!n->b->a->is(NodeType::Identifier))
              throw Unsupported{"destructuring catch parameter"};
            define(n->b->a, t.value, f);
          }
          try {
            result = exec(n->b->d, f);
          } catch (const Thrown &t2) {
            if (!n->c)
              throw;
            rethrow = true;
            pending = t2;
          }
        } else {
          rethrow = true;
          pending = t;
        }
      }
      if (n->c) {
        Completion fin = exec(n->c, f);
        if (fin.type != Completion::Normal)
          return fin;
      }
      if (rethrow)
        throw pending;
      return result;
    }
    default:
      throw Unsupported{std::string("statement ") + nodeTypeName(n->type)};
    }
  }

  // --- entry points ---

  template <typename F> Expected<JsValue> guarded(F &&fn) {
    steps = 0; // each entry has its own budget (and all share the total)
    depth = 0;
    try {
      Value v = fn();
      if (v.isObj())
        return createStringError("the result is an object");
      return v.p;
    } catch (const Unsupported &e) {
      return createStringError(e.message);
    } catch (const Thrown &t) {
      std::string msg;
      try {
        msg = toUTF8(toStr(t.value));
      } catch (...) {
        msg = "?";
      }
      return createStringError("uncaught exception: " + msg);
    } catch (const ShortCircuit &) {
      return createStringError("optional chain outside a chain expression");
    }
  }
};

Interpreter::Interpreter(const AST &ast, const ScopeInfo &scopes, InterpreterBudget budget)
    : impl(std::make_unique<Impl>(ast, scopes, budget)) {}
Interpreter::~Interpreter() = default;

Error Interpreter::run(const Node *statement) {
  Impl &I = *impl;
  auto r = I.guarded([&] {
    if (statement->is(NodeType::FunctionDeclaration))
      I.define(statement->a, I.makeFunction(statement, I.global), I.global);
    else
      I.exec(statement, I.global);
    return Value();
  });
  return r ? Error::success() : r.takeError();
}

Error Interpreter::defineDeclarator(const Node *d) {
  Impl &I = *impl;
  auto r = I.guarded([&] {
    if (!d->a->is(NodeType::Identifier))
      throw Unsupported{"destructuring declarator"};
    I.define(d->a, d->b ? I.eval(d->b, I.global) : Value(), I.global);
    return Value();
  });
  return r ? Error::success() : r.takeError();
}

Expected<JsValue> Interpreter::call(const Binding *fn, const std::vector<JsValue> &args) {
  Impl &I = *impl;
  return I.guarded([&] {
    Value *f = I.slot(fn, I.global);
    if (!f)
      throw Unsupported{"'" + fn->name + "' is not defined"};
    std::vector<Value> a;
    for (const JsValue &v : args)
      a.push_back(Value::prim(v));
    return I.callValue(*f, Value(), a);
  });
}

Expected<JsValue> Interpreter::evaluate(const Node *expression) {
  Impl &I = *impl;
  return I.guarded([&] { return I.eval(expression, I.global); });
}

bool Interpreter::isBuiltinGlobal(StringRef name) {
  return StringSwitch<bool>(name)
      .Cases({"undefined", "NaN", "Infinity", "parseInt", "parseFloat", "isNaN", "isFinite"}, true)
      .Cases({"String", "Number", "Boolean", "Array", "Object", "RegExp", "JSON", "Math"}, true)
      .Cases({"decodeURIComponent", "encodeURIComponent", "escape", "unescape", "atob", "btoa"}, true)
      .Default(false);
}
