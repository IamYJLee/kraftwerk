//===- Printer.cpp - JavaScript from the syntax tree ----------------------===//

#include "kraftwerk/JS/Printer.h"
#include "kraftwerk/JS/Scope.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <climits>

using namespace kraftwerk::js;
using namespace llvm;

std::string kraftwerk::js::quoteJSString(const std::u16string &s) {
  size_t singles = 0, doubles = 0;
  for (char16_t c : s) {
    singles += c == u'\'';
    doubles += c == u'"';
  }
  char q = doubles < singles ? '"' : '\'';
  std::string out(1, q);
  for (size_t i = 0; i < s.size(); ++i) {
    char16_t c = s[i];
    bool nextDigit = i + 1 < s.size() && s[i + 1] >= u'0' && s[i + 1] <= u'9';
    switch (c) {
    case u'\\': out += "\\\\"; continue;
    case u'\n': out += "\\n"; continue;
    case u'\r': out += "\\r"; continue;
    case u'\t': out += "\\t"; continue;
    case u'\b': out += "\\b"; continue;
    case u'\f': out += "\\f"; continue;
    case u'\v': out += "\\v"; continue;
    case 0: out += nextDigit ? "\\x00" : "\\0"; continue;
    default: break;
    }
    if (c == char16_t(q)) {
      out += '\\';
      out += q;
      continue;
    }
    bool lone = (c >= 0xD800 && c <= 0xDBFF && !(i + 1 < s.size() && s[i + 1] >= 0xDC00 && s[i + 1] <= 0xDFFF)) ||
                (c >= 0xDC00 && c <= 0xDFFF && !(i > 0 && s[i - 1] >= 0xD800 && s[i - 1] <= 0xDBFF));
    if (c < 0x20 || c == 0x7F) {
      out += formatv("\\x{0:x-2}", unsigned(c)).str();
    } else if (c == 0x2028 || c == 0x2029 || lone || c == 0xFEFF) {
      out += formatv("\\u{0:x-4}", unsigned(c)).str();
    } else if (c >= 0xD800 && c <= 0xDBFF) {
      out += toUTF8(std::u16string{c, s[i + 1]});
      ++i;
    } else {
      out += toUTF8(std::u16string(1, c));
    }
  }
  out += q;
  return out;
}

namespace {

enum Prec : int {
  PSeq = 1,
  PAssign = 2,
  PCond = 3,
  PLogicalOr = 4,
  PLogicalAnd = 5,
  PBitOr = 6,
  PBitXor = 7,
  PBitAnd = 8,
  PEquality = 9,
  PRelational = 10,
  PShift = 11,
  PAdditive = 12,
  PMultiplicative = 13,
  PExponent = 14,
  PUnary = 15,
  PPostfix = 16,
  PCall = 18,
  PPrimary = 19,
};

int binaryPrec(StringRef op) {
  return StringSwitch<int>(op)
      .Cases({"??", "||"}, PLogicalOr)
      .Case("&&", PLogicalAnd)
      .Case("|", PBitOr)
      .Case("^", PBitXor)
      .Case("&", PBitAnd)
      .Cases({"==", "!=", "===", "!=="}, PEquality)
      .Cases({"<", ">", "<=", ">=", "in", "instanceof"}, PRelational)
      .Cases({"<<", ">>", ">>>"}, PShift)
      .Cases({"+", "-"}, PAdditive)
      .Cases({"*", "/", "%"}, PMultiplicative)
      .Case("**", PExponent)
      .Default(PPrimary);
}

int precOf(const Node *n) {
  switch (n->type) {
  case NodeType::SequenceExpression:
    return PSeq;
  case NodeType::AssignmentExpression:
  case NodeType::ArrowFunctionExpression:
  case NodeType::YieldExpression:
    return PAssign;
  case NodeType::ConditionalExpression:
    return PCond;
  case NodeType::BinaryExpression:
  case NodeType::LogicalExpression:
    return binaryPrec(n->str);
  case NodeType::UnaryExpression:
  case NodeType::AwaitExpression:
    return PUnary;
  case NodeType::UpdateExpression:
    return n->has(kPrefix) ? PUnary : PPostfix;
  case NodeType::NewExpression:
  case NodeType::CallExpression:
  case NodeType::MemberExpression:
  case NodeType::TaggedTemplateExpression:
  case NodeType::ChainExpression:
  case NodeType::ImportExpression:
    return PCall;
  default:
    return PPrimary;
  }
}

class Printer {
public:
  Printer(const PrintOptions &opts) : opts(opts) {}

  PrintResult run(const Node *program) {
    for (const Node *s : program->list)
      statement(s);
    if (!out.empty() && out.back() != '\n')
      out += '\n';
    PrintResult r;
    r.text = std::move(out);
    r.lineSource = std::move(lineSource);
    r.names = std::move(names);
    r.functions = std::move(functions);
    return r;
  }

private:
  const PrintOptions &opts;
  std::string out;
  std::vector<uint32_t> lineSource;
  unsigned level = 0;
  uint32_t curSource = UINT32_MAX;
  bool atLineStart = true;
  std::vector<PrintResult::Name> names;
  std::vector<std::pair<const Node *, unsigned>> functions;

  /// An identifier that may belong to a binding: written and recorded.
  void writeName(const Node *id) {
    write("");
    std::string n = nameOf(id);
    names.push_back({uint32_t(out.size()), uint32_t(n.size()), id});
    write(n);
  }
  /// The function `fn` starts at the current output position.
  void markFunction(const Node *fn) {
    write("");
    functions.push_back({fn, unsigned(lineSource.size())});
  }

  // --- output ---

  void write(StringRef s) {
    if (atLineStart) {
      lineSource.push_back(curSource);
      out.append(level * opts.indent, ' ');
      atLineStart = false;
    }
    out += s.str();
  }
  void newline() {
    if (atLineStart)
      return;
    out += '\n';
    atLineStart = true;
  }

  std::string nameOf(const Node *id) const {
    return opts.names ? opts.names->nameOf(id) : id->str;
  }

  // --- statements ---

  /// The function a statement or member defines, if it has a comment:
  /// the statement itself, a declarator's or assignment's function, an
  /// IIFE's callee, a method's or property's function.
  const std::string *commentOf(const Node *n) const {
    if (!opts.comments || !n)
      return nullptr;
    auto find = [&](const Node *x) -> const std::string * {
      if (!x)
        return nullptr;
      auto it = opts.comments->find(x);
      return it == opts.comments->end() ? nullptr : &it->second;
    };
    if (auto *c = find(n))
      return c;
    switch (n->type) {
    case NodeType::VariableDeclaration:
      for (const Node *d : n->list)
        if (auto *c = find(d->b))
          return c;
      return nullptr;
    case NodeType::ExpressionStatement: {
      const Node *e = n->a;
      if (e->is(NodeType::AssignmentExpression))
        return find(e->b);
      if (e->is(NodeType::CallExpression))
        return find(e->a);
      return find(e);
    }
    case NodeType::MethodDefinition:
    case NodeType::Property:
      return find(n->b);
    case NodeType::ExportNamedDeclaration:
    case NodeType::ExportDefaultDeclaration:
      return commentOf(n->a);
    default:
      return nullptr;
    }
  }
  void comment(const Node *n) {
    const std::string *c = commentOf(n);
    if (!c)
      return;
    SmallVector<StringRef> lines;
    StringRef(*c).split(lines, '\n');
    for (StringRef l : lines) {
      write("// " + l.rtrim().str());
      newline();
    }
  }

  void statement(const Node *n) {
    uint32_t saveSource = curSource;
    curSource = n->start;
    newline();
    comment(n);
    statementInline(n);
    newline();
    curSource = saveSource;
  }

  /// A nested statement (if/loop body): a block on the same line, anything
  /// else indented on its own line.
  void body(const Node *n) {
    if (n->is(NodeType::BlockStatement)) {
      write(" ");
      blockInline(n->list);
    } else {
      ++level;
      statement(n);
      --level;
    }
  }

  void blockInline(const std::vector<Node *> &list) {
    if (list.empty()) {
      write("{}");
      return;
    }
    write("{");
    newline();
    ++level;
    for (const Node *s : list)
      statement(s);
    --level;
    write("}");
  }

  /// Does `n` (a statement) end with an `if` without `else` (so an `else`
  /// after it would attach to that inner `if`)?
  static bool endsWithOpenIf(const Node *n) {
    while (n) {
      switch (n->type) {
      case NodeType::IfStatement:
        if (!n->c)
          return true;
        n = n->c;
        break;
      case NodeType::ForStatement:
      case NodeType::ForInStatement:
      case NodeType::ForOfStatement:
      case NodeType::WhileStatement:
      case NodeType::WithStatement:
      case NodeType::LabeledStatement:
        n = n->d;
        break;
      default:
        return false;
      }
    }
    return false;
  }

  void statementInline(const Node *n) {
    switch (n->type) {
    case NodeType::ExpressionStatement:
      if (n->has(kDirective)) {
        write(n->a->str);
      } else {
        expressionAtStart(n->a, 0, SBrace | SFunction | SClass | SLetBracket | SAsyncFunction);
      }
      write(";");
      break;
    case NodeType::VariableDeclaration:
      variableDeclaration(n, false);
      write(";");
      break;
    case NodeType::FunctionDeclaration:
      function(n);
      break;
    case NodeType::ClassDeclaration:
      classNode(n);
      break;
    case NodeType::BlockStatement:
      blockInline(n->list);
      break;
    case NodeType::EmptyStatement:
      write(";");
      break;
    case NodeType::DebuggerStatement:
      write("debugger;");
      break;
    case NodeType::ReturnStatement:
      write("return");
      if (n->a) {
        write(" ");
        expr(n->a, 0);
      }
      write(";");
      break;
    case NodeType::ThrowStatement:
      write("throw ");
      expr(n->a, 0);
      write(";");
      break;
    case NodeType::BreakStatement:
    case NodeType::ContinueStatement:
      write(n->is(NodeType::BreakStatement) ? "break" : "continue");
      if (n->a)
        write(" " + n->a->str);
      write(";");
      break;
    case NodeType::LabeledStatement:
      write(n->a->str + ":");
      if (n->d->is(NodeType::BlockStatement)) {
        write(" ");
        blockInline(n->d->list);
      } else {
        write(" ");
        statementInline(n->d);
      }
      break;
    case NodeType::IfStatement: {
      write("if (");
      expr(n->a, 0);
      write(")");
      bool wrap = n->c && !n->b->is(NodeType::BlockStatement) && endsWithOpenIf(n->b);
      if (wrap) {
        write(" ");
        blockInline({const_cast<Node *>(n->b)});
      } else {
        body(n->b);
      }
      if (n->c) {
        // after a block on the same line; after another statement on a new line
        write(n->b->is(NodeType::BlockStatement) || wrap ? " else" : "else");
        if (n->c->is(NodeType::IfStatement)) {
          write(" ");
          statementInline(n->c);
        } else {
          body(n->c);
        }
      }
      break;
    }
    case NodeType::ForStatement:
      write("for (");
      if (n->a) {
        if (n->a->is(NodeType::VariableDeclaration))
          variableDeclaration(n->a, true);
        else
          expressionAtStart(n->a, 0, SLetBracket, true);
      }
      write(";");
      if (n->b) {
        write(" ");
        expr(n->b, 0);
      }
      write(";");
      if (n->c) {
        write(" ");
        expr(n->c, 0);
      }
      write(")");
      body(n->d);
      break;
    case NodeType::ForInStatement:
    case NodeType::ForOfStatement: {
      bool of = n->is(NodeType::ForOfStatement);
      write(of && n->has(kAwait) ? "for await (" : "for (");
      if (n->a->is(NodeType::VariableDeclaration))
        variableDeclaration(n->a, true);
      else
      {
        // for (let of x) and for (async of x) read differently: parenthesize
        bool asyncIdent = of && n->a->is(NodeType::Identifier) && nameOf(n->a) == "async";
        if (asyncIdent) {
          write("(");
          pattern(n->a);
          write(")");
        } else {
          expressionAtStart(n->a, PCall, of ? (SLet | SLetBracket) : SLetBracket, true);
        }
      }
      write(of ? " of " : " in ");
      expr(n->b, of ? PAssign : 0);
      write(")");
      body(n->d);
      break;
    }
    case NodeType::WhileStatement:
      write("while (");
      expr(n->a, 0);
      write(")");
      body(n->d);
      break;
    case NodeType::DoWhileStatement:
      write("do");
      body(n->d);
      if (n->d->is(NodeType::BlockStatement))
        write(" ");
      write("while (");
      expr(n->a, 0);
      write(");");
      break;
    case NodeType::WithStatement:
      write("with (");
      expr(n->a, 0);
      write(")");
      body(n->d);
      break;
    case NodeType::SwitchStatement:
      write("switch (");
      expr(n->a, 0);
      write(") {");
      newline();
      ++level;
      for (const Node *c : n->list) {
        uint32_t save = curSource;
        curSource = c->start;
        if (c->a) {
          write("case ");
          expr(c->a, 0);
          write(":");
        } else {
          write("default:");
        }
        newline();
        curSource = save;
        ++level;
        for (const Node *s : c->list)
          statement(s);
        --level;
      }
      --level;
      write("}");
      break;
    case NodeType::TryStatement:
      write("try ");
      blockInline(n->a->list);
      if (n->b) {
        write(" catch ");
        if (n->b->a) {
          write("(");
          pattern(n->b->a);
          write(") ");
        }
        blockInline(n->b->d->list);
      }
      if (n->c) {
        write(" finally ");
        blockInline(n->c->list);
      }
      break;
    case NodeType::ImportDeclaration:
      importDeclaration(n);
      break;
    case NodeType::ExportNamedDeclaration:
      exportNamed(n);
      break;
    case NodeType::ExportDefaultDeclaration:
      write("export default ");
      if (n->a->is(NodeType::FunctionDeclaration) || n->a->is(NodeType::ClassDeclaration)) {
        statementInline(n->a);
      } else {
        expressionAtStart(n->a, PAssign, SFunction | SClass | SAsyncFunction);
        write(";");
      }
      break;
    case NodeType::ExportAllDeclaration:
      write("export *");
      if (n->a) {
        write(" as ");
        moduleName(n->a);
      }
      write(" from ");
      write(n->b->str);
      attributes(n->list2);
      write(";");
      break;
    default:
      expr(n, 0);
      write(";");
      break;
    }
  }

  void variableDeclaration(const Node *n, bool noIn) {
    write(n->str + " ");
    for (size_t i = 0; i < n->list.size(); ++i) {
      if (i)
        write(", ");
      const Node *d = n->list[i];
      pattern(d->a);
      if (d->b) {
        write(" = ");
        expr(d->b, PAssign, noIn);
      }
    }
  }

  // --- modules ---

  /// An export or import name: identifier name or string (raw).
  void moduleName(const Node *n) { write(n->str); }
  void attributes(const std::vector<Node *> &attrs) {
    if (attrs.empty())
      return;
    write(" with { ");
    for (size_t i = 0; i < attrs.size(); ++i) {
      if (i)
        write(", ");
      moduleName(attrs[i]->a);
      write(": ");
      write(attrs[i]->b->str);
    }
    write(" }");
  }

  void importDeclaration(const Node *n) {
    write("import ");
    std::vector<const Node *> named;
    bool first = true;
    for (const Node *s : n->list) {
      if (s->is(NodeType::ImportDefaultSpecifier)) {
        writeName(s->b);
        first = false;
      } else if (s->is(NodeType::ImportNamespaceSpecifier)) {
        if (!first)
          write(", ");
        write("* as ");
        writeName(s->b);
        first = false;
      } else {
        named.push_back(s);
      }
    }
    if (!named.empty()) {
      if (!first)
        write(", ");
      write("{ ");
      for (size_t i = 0; i < named.size(); ++i) {
        if (i)
          write(", ");
        const Node *s = named[i];
        std::string local = nameOf(s->b);
        if (!(s->a->is(NodeType::Identifier) && s->a->str == local)) {
          moduleName(s->a);
          write(" as ");
        }
        writeName(s->b);
      }
      write(" }");
    }
    if (!n->list.empty())
      write(" from ");
    write(n->a->str);
    attributes(n->list2);
    write(";");
  }

  void exportNamed(const Node *n) {
    write("export ");
    if (n->a) {
      statementInline(n->a);
      return;
    }
    write("{");
    for (size_t i = 0; i < n->list.size(); ++i) {
      write(i ? ", " : " ");
      const Node *s = n->list[i];
      std::string local = s->a->is(NodeType::Identifier) && !n->b ? nameOf(s->a) : s->a->str;
      if (s->a->is(NodeType::Identifier) && !n->b)
        writeName(s->a);
      else
        write(local);
      bool same = s->b->is(NodeType::Identifier) && s->a->is(NodeType::Identifier) && s->b->str == local;
      if (!same) {
        write(" as ");
        moduleName(s->b);
      }
    }
    write(n->list.empty() ? "}" : " }");
    if (n->b) {
      write(" from ");
      write(n->b->str);
      attributes(n->list2);
    }
    write(";");
  }

  // --- functions and classes ---

  void params(const std::vector<Node *> &ps) {
    write("(");
    for (size_t i = 0; i < ps.size(); ++i) {
      if (i)
        write(", ");
      pattern(ps[i]);
    }
    write(")");
  }

  void function(const Node *n) {
    markFunction(n);
    if (n->has(kAsync))
      write("async ");
    write("function");
    if (n->has(kGenerator))
      write("*");
    if (n->a) {
      write(" ");
      writeName(n->a);
    }
    params(n->list);
    write(" ");
    blockInline(n->d->list);
  }

  void arrow(const Node *n) {
    markFunction(n);
    if (n->has(kAsync))
      write("async ");
    params(n->list);
    write(" => ");
    if (n->has(kExpression))
      expressionAtStart(n->d, PAssign, SBrace);
    else
      blockInline(n->d->list);
  }

  void propertyKey(const Node *key, bool computed) {
    if (computed) {
      write("[");
      expr(key, PAssign);
      write("]");
    } else if (key->is(NodeType::PrivateIdentifier)) {
      write("#" + key->str);
    } else if (key->is(NodeType::Literal)) {
      literal(key);
    } else {
      write(key->str); // a property name, never renamed
    }
  }

  /// A method's head and body: [static ][async ][*][get |set ]key(params) {}
  void method(const Node *key, const Node *fn, StringRef kind, bool computed, bool isStatic) {
    markFunction(fn);
    if (isStatic)
      write("static ");
    if (kind == "get" || kind == "set")
      write(kind.str() + " ");
    if (fn->has(kAsync))
      write("async ");
    if (fn->has(kGenerator))
      write("*");
    propertyKey(key, computed);
    params(fn->list);
    write(" ");
    blockInline(fn->d->list);
  }

  void classNode(const Node *n) {
    write("class");
    if (n->a) {
      write(" ");
      writeName(n->a);
    }
    if (n->b) {
      write(" extends ");
      expr(n->b, PCall);
    }
    write(" ");
    const std::vector<Node *> &members = n->d->list;
    if (members.empty()) {
      write("{}");
      return;
    }
    write("{");
    newline();
    ++level;
    for (const Node *m : members) {
      uint32_t save = curSource;
      curSource = m->start;
      newline();
      comment(m);
      switch (m->type) {
      case NodeType::MethodDefinition:
        method(m->a, m->b, m->str, m->has(kComputed), m->has(kStatic));
        break;
      case NodeType::PropertyDefinition:
        if (m->has(kStatic))
          write("static ");
        propertyKey(m->a, m->has(kComputed));
        if (m->b) {
          write(" = ");
          expr(m->b, PAssign);
        }
        write(";");
        break;
      case NodeType::StaticBlock:
        write("static ");
        blockInline(m->list);
        break;
      default:
        break;
      }
      newline();
      curSource = save;
    }
    --level;
    write("}");
  }

  // --- patterns ---

  void pattern(const Node *p) {
    switch (p->type) {
    case NodeType::Identifier:
      writeName(p);
      break;
    case NodeType::ArrayPattern:
      write("[");
      for (size_t i = 0; i < p->list.size(); ++i) {
        if (i)
          write(", ");
        if (p->list[i])
          pattern(p->list[i]);
      }
      if (!p->list.empty() && !p->list.back())
        write(",");
      write("]");
      break;
    case NodeType::ObjectPattern:
      if (p->list.empty()) {
        write("{}");
        break;
      }
      write("{ ");
      for (size_t i = 0; i < p->list.size(); ++i) {
        if (i)
          write(", ");
        const Node *prop = p->list[i];
        if (prop->is(NodeType::RestElement)) {
          write("...");
          pattern(prop->a);
          continue;
        }
        // shorthand stays shorthand only while the names agree
        const Node *target = prop->b->is(NodeType::AssignmentPattern) ? prop->b->a : prop->b;
        if (prop->has(kShorthand) && target->is(NodeType::Identifier) && prop->a->is(NodeType::Identifier) &&
            nameOf(target) == prop->a->str) {
          pattern(prop->b);
        } else {
          propertyKey(prop->a, prop->has(kComputed));
          write(": ");
          pattern(prop->b);
        }
      }
      write(" }");
      break;
    case NodeType::AssignmentPattern:
      pattern(p->a);
      write(" = ");
      expr(p->b, PAssign);
      break;
    case NodeType::RestElement:
      write("...");
      pattern(p->a);
      break;
    default:
      expr(p, PCall); // a member expression target
      break;
    }
  }

  // --- expressions ---

  /// How an expression's printed text begins, for the statement rules.
  enum Start : unsigned {
    SOther = 0,
    SBrace = 1,         // {
    SFunction = 2,      // function
    SClass = 4,         // class
    SLetBracket = 8,    // let[
    SAsyncFunction = 16, // async function
    SLet = 32,          // the identifier let
  };
  /// Mirrors expr()'s parenthesization: a parenthesized operand starts
  /// with "(".
  unsigned startOf(const Node *n, int minPrec, bool noIn = false) const {
    if (precOf(n) < minPrec || (noIn && n->is(NodeType::BinaryExpression) && n->str == "in"))
      return SOther;
    switch (n->type) {
    case NodeType::ObjectExpression:
    case NodeType::ObjectPattern:
      return SBrace;
    case NodeType::FunctionExpression:
      return n->has(kAsync) ? SAsyncFunction : SFunction;
    case NodeType::ClassExpression:
      return SClass;
    case NodeType::Identifier:
      return nameOf(n) == "let" ? SLet : SOther;
    case NodeType::BinaryExpression:
    case NodeType::LogicalExpression: {
      int p = binaryPrec(n->str);
      bool right = n->str == "**";
      const Node *l = n->a;
      if (mixesCoalesce(n->str, l) ||
          (right && (l->is(NodeType::UnaryExpression) || l->is(NodeType::AwaitExpression) ||
                     (l->is(NodeType::UpdateExpression) && l->has(kPrefix)))))
        return SOther;
      return startOf(l, right ? p + 1 : p, noIn);
    }
    case NodeType::AssignmentExpression:
      return startOf(n->a, PCall);
    case NodeType::ConditionalExpression:
      return startOf(n->a, PLogicalOr, noIn);
    case NodeType::SequenceExpression:
      return startOf(n->list[0], PAssign, noIn);
    case NodeType::UpdateExpression:
      return n->has(kPrefix) ? SOther : startOf(n->a, PCall);
    case NodeType::CallExpression:
    case NodeType::TaggedTemplateExpression:
      return n->a->is(NodeType::ChainExpression) ? SOther : startOf(n->a, PCall);
    case NodeType::MemberExpression: {
      const Node *o = n->a;
      if (o->is(NodeType::ChainExpression) || (!n->has(kComputed) && isIntegerRaw(o)))
        return SOther;
      unsigned st = startOf(o, PCall);
      if (st == SLet && n->has(kComputed) && o->is(NodeType::Identifier))
        return SLetBracket;
      return st;
    }
    case NodeType::ChainExpression:
      return startOf(n->a, minPrec, noIn);
    default:
      return SOther;
    }
  }

  /// An expression in a position where some beginnings are not allowed
  /// (statement start, arrow body, for-in/of head): parenthesized if it
  /// would begin with one of `forbidden`.
  void expressionAtStart(const Node *n, int prec, unsigned forbidden, bool noIn = false) {
    if (startOf(n, prec, noIn) & forbidden) {
      write("(");
      expr(n, 0);
      write(")");
    } else {
      expr(n, prec, noIn);
    }
  }

  void literal(const Node *n) {
    if (!n->str.empty()) {
      write(n->str);
      return;
    }
    switch (n->literalKind()) {
    case LiteralKind::String:
      write(quoteJSString(n->ustr));
      break;
    case LiteralKind::Number:
      write(numberToString(n->num));
      break;
    case LiteralKind::Boolean:
      write(n->num != 0 ? "true" : "false");
      break;
    case LiteralKind::Null:
      write("null");
      break;
    default:
      write(n->str);
      break;
    }
  }

  static bool isIntegerRaw(const Node *n) {
    if (!n->is(NodeType::Literal) || n->literalKind() != LiteralKind::Number)
      return false;
    StringRef raw = n->str.empty() ? StringRef() : StringRef(n->str);
    if (raw.empty())
      return false;
    for (char c : raw)
      if (!std::isdigit((unsigned char)c) && c != '_')
        return false;
    return true;
  }

  static bool containsCall(const Node *n) {
    while (n) {
      switch (n->type) {
      case NodeType::CallExpression:
      case NodeType::ChainExpression:
        return true;
      case NodeType::MemberExpression:
        n = n->a;
        break;
      case NodeType::TaggedTemplateExpression:
        n = n->a;
        break;
      default:
        return false;
      }
    }
    return false;
  }

  void args(const std::vector<Node *> &as) {
    write("(");
    for (size_t i = 0; i < as.size(); ++i) {
      if (i)
        write(", ");
      expr(as[i], PAssign);
    }
    write(")");
  }

  void templateLiteral(const Node *n) {
    write("`");
    for (size_t i = 0; i < n->list.size(); ++i) {
      write(n->list[i]->str);
      if (i < n->list2.size()) {
        write("${");
        expr(n->list2[i], 0);
        write("}");
      }
    }
    write("`");
  }

  void objectLiteral(const Node *n) {
    if (n->list.empty()) {
      write("{}");
      return;
    }
    bool simple = n->list.size() <= 4;
    for (const Node *p : n->list)
      if (p->is(NodeType::Property) && (p->has(kMethod) || p->str != "init" ||
                                        p->b->is(NodeType::FunctionExpression) ||
                                        p->b->is(NodeType::ArrowFunctionExpression) ||
                                        p->b->is(NodeType::ObjectExpression) || p->b->is(NodeType::ClassExpression)))
        simple = false;
    write(simple ? "{ " : "{");
    if (!simple) {
      newline();
      ++level;
    }
    for (size_t i = 0; i < n->list.size(); ++i) {
      const Node *p = n->list[i];
      if (!simple) {
        uint32_t save = curSource;
        curSource = p->start;
        newline();
        comment(p);
        property(p);
        write(i + 1 < n->list.size() ? "," : "");
        newline();
        curSource = save;
      } else {
        if (i)
          write(", ");
        property(p);
      }
    }
    if (!simple)
      --level;
    write(simple ? " }" : "}");
  }

  void property(const Node *p) {
    if (p->is(NodeType::SpreadElement)) {
      write("...");
      expr(p->a, PAssign);
      return;
    }
    if (p->has(kMethod) || p->str == "get" || p->str == "set") {
      method(p->a, p->b, p->str, p->has(kComputed), false);
      return;
    }
    if (p->has(kShorthand) && p->b->is(NodeType::Identifier) && p->a->is(NodeType::Identifier) &&
        nameOf(p->b) == p->a->str) {
      writeName(p->b);
      return;
    }
    if (p->has(kShorthand) && p->b->is(NodeType::AssignmentExpression)) { // {a = 1} in a pattern
      const Node *target = p->b->a;
      if (target->is(NodeType::Identifier) && nameOf(target) == p->a->str) {
        writeName(target);
        write(" = ");
        expr(p->b->b, PAssign);
        return;
      }
    }
    propertyKey(p->a, p->has(kComputed));
    write(": ");
    expr(p->b, PAssign);
  }

  /// Parentheses for mixing ?? with || / && (a syntax error without them).
  static bool mixesCoalesce(StringRef parentOp, const Node *child) {
    if (!child->is(NodeType::LogicalExpression))
      return false;
    bool parentNullish = parentOp == "??", childNullish = child->str == "??";
    return parentNullish != childNullish && (parentNullish || parentOp == "||" || parentOp == "&&");
  }

  void expr(const Node *n, int minPrec, bool noIn = false) {
    int p = precOf(n);
    bool paren = p < minPrec || (noIn && n->is(NodeType::BinaryExpression) && n->str == "in");
    if (paren) {
      write("(");
      exprInner(n, false);
      write(")");
      return;
    }
    exprInner(n, noIn);
  }

  void exprWithParens(const Node *n, int minPrec, bool force, bool noIn = false) {
    if (force) {
      write("(");
      expr(n, 0);
      write(")");
    } else {
      expr(n, minPrec, noIn);
    }
  }

  void exprInner(const Node *n, bool noIn) {
    switch (n->type) {
    case NodeType::Identifier:
      writeName(n);
      break;
    case NodeType::PrivateIdentifier:
      write("#" + n->str);
      break;
    case NodeType::Literal:
      literal(n);
      break;
    case NodeType::TemplateLiteral:
      templateLiteral(n);
      break;
    case NodeType::TaggedTemplateExpression:
      exprWithParens(n->a, PCall, n->a->is(NodeType::ChainExpression));
      templateLiteral(n->b);
      break;
    case NodeType::ThisExpression:
      write("this");
      break;
    case NodeType::Super:
      write("super");
      break;
    case NodeType::ArrayExpression:
      write("[");
      for (size_t i = 0; i < n->list.size(); ++i) {
        if (i)
          write(", ");
        if (n->list[i])
          expr(n->list[i], PAssign);
      }
      if (!n->list.empty() && !n->list.back())
        write(",");
      write("]");
      break;
    case NodeType::ObjectExpression:
      objectLiteral(n);
      break;
    case NodeType::FunctionExpression:
      function(n);
      break;
    case NodeType::ArrowFunctionExpression:
      arrow(n);
      break;
    case NodeType::ClassExpression:
      classNode(n);
      break;
    case NodeType::SequenceExpression:
      for (size_t i = 0; i < n->list.size(); ++i) {
        if (i)
          write(", ");
        expr(n->list[i], PAssign, noIn);
      }
      break;
    case NodeType::UnaryExpression: {
      write(n->str);
      bool word = std::isalpha((unsigned char)n->str[0]);
      // "- -x", "+ +x", "- --x": keep the operators apart
      const Node *a = n->a;
      bool clash = !word && (a->is(NodeType::UnaryExpression) || (a->is(NodeType::UpdateExpression) &&
                                                                   a->has(kPrefix))) &&
                   !a->str.empty() && a->str[0] == n->str[0] && (n->str == "+" || n->str == "-");
      if (word || clash)
        write(" ");
      expr(a, PUnary);
      break;
    }
    case NodeType::UpdateExpression:
      if (n->has(kPrefix)) {
        write(n->str);
        expr(n->a, PUnary);
      } else {
        expr(n->a, PCall);
        write(n->str);
      }
      break;
    case NodeType::AwaitExpression:
      write("await ");
      expr(n->a, PUnary);
      break;
    case NodeType::YieldExpression:
      write(n->has(kDelegate) ? "yield*" : "yield");
      if (n->a) {
        write(" ");
        expr(n->a, PAssign, noIn);
      }
      break;
    case NodeType::BinaryExpression:
    case NodeType::LogicalExpression: {
      int p = binaryPrec(n->str);
      bool right = n->str == "**";
      const Node *l = n->a, *r = n->b;
      // the left operand of ** cannot be a unary expression
      bool lForce = mixesCoalesce(n->str, l) ||
                    (right && (l->is(NodeType::UnaryExpression) || l->is(NodeType::AwaitExpression) ||
                               (l->is(NodeType::UpdateExpression) && l->has(kPrefix))));
      exprWithParens(l, right ? p + 1 : p, lForce, noIn);
      write(" " + n->str + " ");
      exprWithParens(r, right ? p : p + 1, mixesCoalesce(n->str, r), noIn);
      break;
    }
    case NodeType::AssignmentExpression:
      pattern(n->a);
      write(" " + n->str + " ");
      expr(n->b, PAssign, noIn);
      break;
    case NodeType::ConditionalExpression:
      expr(n->a, PLogicalOr, noIn);
      write(" ? ");
      expr(n->b, PAssign);
      write(" : ");
      expr(n->c, PAssign, noIn);
      break;
    case NodeType::CallExpression:
      exprWithParens(n->a, PCall, n->a->is(NodeType::ChainExpression));
      if (n->has(kOptional))
        write("?.");
      args(n->list);
      break;
    case NodeType::NewExpression:
      write("new ");
      exprWithParens(n->a, PCall, containsCall(n->a));
      args(n->list);
      break;
    case NodeType::MemberExpression: {
      const Node *o = n->a;
      bool force = o->is(NodeType::ChainExpression) || (!n->has(kComputed) && isIntegerRaw(o));
      exprWithParens(o, PCall, force);
      if (n->has(kComputed)) {
        write(n->has(kOptional) ? "?.[" : "[");
        expr(n->b, 0);
        write("]");
      } else {
        write(n->has(kOptional) ? "?." : ".");
        write(n->b->is(NodeType::PrivateIdentifier) ? "#" + n->b->str : n->b->str);
      }
      break;
    }
    case NodeType::ChainExpression:
      exprInner(n->a, noIn);
      break;
    case NodeType::SpreadElement:
      write("...");
      expr(n->a, PAssign);
      break;
    case NodeType::MetaProperty:
      write(n->a->str + "." + n->b->str);
      break;
    case NodeType::ImportExpression:
      write("import(");
      expr(n->a, PAssign);
      if (n->b) {
        write(", ");
        expr(n->b, PAssign);
      }
      write(")");
      break;
    case NodeType::ArrayPattern:
    case NodeType::ObjectPattern:
    case NodeType::AssignmentPattern:
    case NodeType::RestElement:
      pattern(n);
      break;
    default:
      write("/* unsupported: " + std::string(nodeTypeName(n->type)) + " */");
      break;
    }
  }
};

} // namespace

PrintResult kraftwerk::js::printJS(const Node *program, const PrintOptions &opts) {
  Printer p(opts);
  return p.run(program);
}
