//===- AST.cpp - ESTree mapping, canonical form, number formatting -------===//

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Parser.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"

#include <algorithm>
#include <charconv>
#include <cmath>

using namespace kraftwerk::js;
using namespace llvm;

const char *kraftwerk::js::nodeTypeName(NodeType t) {
  static const char *names[] = {
#define JS_NODE(N) #N,
#include "kraftwerk/JS/Nodes.def"
  };
  return names[unsigned(t)];
}

std::pair<unsigned, unsigned> AST::lineColumn(uint32_t offset) const {
  if (lineStarts.empty()) {
    lineStarts.push_back(0);
    for (uint32_t i = 0; i < source.size(); ++i)
      if (source[i] == '\n')
        lineStarts.push_back(i + 1);
  }
  auto it = std::upper_bound(lineStarts.begin(), lineStarts.end(), offset);
  unsigned line = unsigned(it - lineStarts.begin());
  return {line, offset - lineStarts[line - 1] + 1};
}

std::string kraftwerk::js::toUTF8(const std::u16string &s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    uint32_t c = s[i];
    if (c >= 0xD800 && c <= 0xDBFF && i + 1 < s.size() && s[i + 1] >= 0xDC00 && s[i + 1] <= 0xDFFF) {
      c = 0x10000 + ((c - 0xD800) << 10) + (s[i + 1] - 0xDC00);
      ++i;
    }
    if (c < 0x80) {
      out += char(c);
    } else if (c < 0x800) {
      out += char(0xC0 | (c >> 6));
      out += char(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += char(0xE0 | (c >> 12));
      out += char(0x80 | ((c >> 6) & 0x3F));
      out += char(0x80 | (c & 0x3F));
    } else {
      out += char(0xF0 | (c >> 18));
      out += char(0x80 | ((c >> 12) & 0x3F));
      out += char(0x80 | ((c >> 6) & 0x3F));
      out += char(0x80 | (c & 0x3F));
    }
  }
  return out;
}

std::string kraftwerk::js::numberToString(double d) {
  if (std::isnan(d))
    return "NaN";
  if (d == 0)
    return "0"; // also -0
  if (std::isinf(d))
    return d < 0 ? "-Infinity" : "Infinity";
  std::string sign = d < 0 ? "-" : "";
  d = std::fabs(d);
  // Shortest round-trip digits: "d.ddde±x".
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
  std::string sci(buf, r.ptr);
  size_t e = sci.find('e');
  std::string digits;
  for (char c : sci.substr(0, e))
    if (c != '.')
      digits += c;
  int exp10 = std::stoi(sci.substr(e + 1));
  // ECMA-262 Number::toString: k digits, n = exponent + 1.
  int k = int(digits.size()), n = exp10 + 1;
  std::string out;
  if (k <= n && n <= 21) {
    out = digits + std::string(n - k, '0');
  } else if (0 < n && n <= 21) {
    out = digits.substr(0, n) + "." + digits.substr(n);
  } else if (-6 < n && n <= 0) {
    out = "0." + std::string(-n, '0') + digits;
  } else {
    int x = n - 1;
    out = digits.substr(0, 1);
    if (k > 1)
      out += "." + digits.substr(1);
    out += std::string("e") + (x < 0 ? "-" : "+") + std::to_string(std::abs(x));
  }
  return sign + out;
}

namespace {

/// One ESTree field of a node.
struct Field {
  enum Kind { NodeK, ListK, Str, U16, Num, Bool, Null, Object } kind;
  const char *name;
  Field(Kind k, const char *n) : kind(k), name(n) {}
  const Node *node = nullptr;
  const std::vector<Node *> *list = nullptr;
  std::string str;
  std::u16string u16;
  double num = 0;
  bool b = false;
  std::vector<Field> object;
};

Field fNode(const char *n, const Node *v) {
  Field f{v ? Field::NodeK : Field::Null, n};
  f.node = v;
  return f;
}
Field fList(const char *n, const std::vector<Node *> &v) {
  Field f{Field::ListK, n};
  f.list = &v;
  return f;
}
Field fStr(const char *n, std::string v) {
  Field f{Field::Str, n};
  f.str = std::move(v);
  return f;
}
Field fU16(const char *n, std::u16string v) {
  Field f{Field::U16, n};
  f.u16 = std::move(v);
  return f;
}
Field fNum(const char *n, double v) {
  Field f{Field::Num, n};
  f.num = v;
  return f;
}
Field fBool(const char *n, bool v) {
  Field f{Field::Bool, n};
  f.b = v;
  return f;
}
Field fNull(const char *n) { return Field{Field::Null, n}; }

/// The ESTree fields of `n` (the mapping of AST.h's table).
std::vector<Field> fieldsOf(const Node *n) {
  std::vector<Field> f;
  auto flag = [&](const char *name, uint16_t bit) { f.push_back(fBool(name, n->has(bit))); };
  switch (n->type) {
  case NodeType::Program:
    f = {fStr("sourceType", n->str), fList("body", n->list)};
    break;
  case NodeType::Identifier:
  case NodeType::PrivateIdentifier:
    f = {fStr("name", n->str)};
    break;
  case NodeType::Literal:
    switch (n->literalKind()) {
    case LiteralKind::String:
      f.push_back(fU16("value", n->ustr));
      break;
    case LiteralKind::Number:
      f.push_back(fNum("value", n->num));
      break;
    case LiteralKind::Boolean:
      f.push_back(fBool("value", n->num != 0));
      break;
    case LiteralKind::Null:
      f.push_back(fNull("value"));
      break;
    case LiteralKind::RegExp: {
      f.push_back(fNull("value"));
      StringRef raw = n->str;
      size_t slash = raw.rfind('/');
      Field re{Field::Object, "regex"};
      re.object = {fStr("pattern", raw.slice(1, slash).str()), fStr("flags", raw.drop_front(slash + 1).str())};
      f.push_back(std::move(re));
      break;
    }
    case LiteralKind::BigInt:
      f.push_back(fNull("value"));
      f.push_back(fStr("bigint", n->ustr.empty() ? "" : toUTF8(n->ustr)));
      break;
    }
    f.push_back(fStr("raw", n->str));
    break;
  case NodeType::TemplateLiteral:
    f = {fList("quasis", n->list), fList("expressions", n->list2)};
    break;
  case NodeType::TemplateElement: {
    Field v{Field::Object, "value"};
    v.object = {fStr("raw", n->str), n->has(kCookedInvalid) ? fNull("cooked") : fU16("cooked", n->ustr)};
    f.push_back(std::move(v));
    flag("tail", kTail);
    break;
  }
  case NodeType::TaggedTemplateExpression:
    f = {fNode("tag", n->a), fNode("quasi", n->b)};
    break;
  case NodeType::ExpressionStatement:
    f = {fNode("expression", n->a)};
    if (n->has(kDirective))
      f.push_back(fStr("directive", n->str));
    break;
  case NodeType::BlockStatement:
  case NodeType::StaticBlock:
  case NodeType::ClassBody:
    f = {fList("body", n->list)};
    break;
  case NodeType::EmptyStatement:
  case NodeType::DebuggerStatement:
  case NodeType::ThisExpression:
  case NodeType::Super:
    break;
  case NodeType::WithStatement:
    f = {fNode("object", n->a), fNode("body", n->d)};
    break;
  case NodeType::ReturnStatement:
  case NodeType::ThrowStatement:
  case NodeType::SpreadElement:
  case NodeType::RestElement:
    f = {fNode("argument", n->a)};
    break;
  case NodeType::LabeledStatement:
    f = {fNode("label", n->a), fNode("body", n->d)};
    break;
  case NodeType::BreakStatement:
  case NodeType::ContinueStatement:
    f = {fNode("label", n->a)};
    break;
  case NodeType::IfStatement:
  case NodeType::ConditionalExpression:
    f = {fNode("test", n->a), fNode("consequent", n->b), fNode("alternate", n->c)};
    break;
  case NodeType::SwitchStatement:
    f = {fNode("discriminant", n->a), fList("cases", n->list)};
    break;
  case NodeType::SwitchCase:
    f = {fNode("test", n->a), fList("consequent", n->list)};
    break;
  case NodeType::TryStatement:
    f = {fNode("block", n->a), fNode("handler", n->b), fNode("finalizer", n->c)};
    break;
  case NodeType::CatchClause:
    f = {fNode("param", n->a), fNode("body", n->d)};
    break;
  case NodeType::WhileStatement:
  case NodeType::DoWhileStatement:
    f = {fNode("test", n->a), fNode("body", n->d)};
    break;
  case NodeType::ForStatement:
    f = {fNode("init", n->a), fNode("test", n->b), fNode("update", n->c), fNode("body", n->d)};
    break;
  case NodeType::ForInStatement:
  case NodeType::ForOfStatement:
    f = {fNode("left", n->a), fNode("right", n->b), fNode("body", n->d)};
    if (n->is(NodeType::ForOfStatement))
      flag("await", kAwait);
    break;
  case NodeType::FunctionDeclaration:
  case NodeType::FunctionExpression:
  case NodeType::ArrowFunctionExpression:
    f = {fNode("id", n->a), fList("params", n->list), fNode("body", n->d)};
    flag("generator", kGenerator);
    flag("async", kAsync);
    flag("expression", kExpression);
    break;
  case NodeType::VariableDeclaration:
    f = {fList("declarations", n->list), fStr("kind", n->str)};
    break;
  case NodeType::VariableDeclarator:
    f = {fNode("id", n->a), fNode("init", n->b)};
    break;
  case NodeType::ClassDeclaration:
  case NodeType::ClassExpression:
    f = {fNode("id", n->a), fNode("superClass", n->b), fNode("body", n->d)};
    break;
  case NodeType::MethodDefinition:
    f = {fNode("key", n->a), fNode("value", n->b), fStr("kind", n->str)};
    flag("static", kStatic);
    flag("computed", kComputed);
    break;
  case NodeType::PropertyDefinition:
    f = {fNode("key", n->a), fNode("value", n->b)};
    flag("static", kStatic);
    flag("computed", kComputed);
    break;
  case NodeType::ArrayExpression:
  case NodeType::ArrayPattern:
    f = {fList("elements", n->list)};
    break;
  case NodeType::ObjectExpression:
  case NodeType::ObjectPattern:
    f = {fList("properties", n->list)};
    break;
  case NodeType::Property:
    f = {fNode("key", n->a), fNode("value", n->b), fStr("kind", n->str)};
    flag("method", kMethod);
    flag("shorthand", kShorthand);
    flag("computed", kComputed);
    break;
  case NodeType::UnaryExpression:
  case NodeType::UpdateExpression:
    f = {fStr("operator", n->str), fNode("argument", n->a)};
    flag("prefix", kPrefix);
    break;
  case NodeType::BinaryExpression:
  case NodeType::LogicalExpression:
  case NodeType::AssignmentExpression:
    f = {fStr("operator", n->str), fNode("left", n->a), fNode("right", n->b)};
    break;
  case NodeType::CallExpression:
    f = {fNode("callee", n->a), fList("arguments", n->list)};
    flag("optional", kOptional);
    break;
  case NodeType::NewExpression:
    f = {fNode("callee", n->a), fList("arguments", n->list)};
    break;
  case NodeType::MemberExpression:
    f = {fNode("object", n->a), fNode("property", n->b)};
    flag("computed", kComputed);
    flag("optional", kOptional);
    break;
  case NodeType::ChainExpression:
    f = {fNode("expression", n->a)};
    break;
  case NodeType::SequenceExpression:
    f = {fList("expressions", n->list)};
    break;
  case NodeType::YieldExpression:
    f = {fNode("argument", n->a)};
    flag("delegate", kDelegate);
    break;
  case NodeType::AwaitExpression:
    f = {fNode("argument", n->a)};
    break;
  case NodeType::AssignmentPattern:
    f = {fNode("left", n->a), fNode("right", n->b)};
    break;
  case NodeType::MetaProperty:
    f = {fNode("meta", n->a), fNode("property", n->b)};
    break;
  case NodeType::ImportExpression:
    f = {fNode("source", n->a), fNode("options", n->b)};
    break;
  case NodeType::ImportDeclaration:
    f = {fList("specifiers", n->list), fNode("source", n->a), fList("attributes", n->list2)};
    break;
  case NodeType::ImportAttribute:
    f = {fNode("key", n->a), fNode("value", n->b)};
    break;
  case NodeType::ImportSpecifier:
    f = {fNode("imported", n->a), fNode("local", n->b)};
    break;
  case NodeType::ImportDefaultSpecifier:
  case NodeType::ImportNamespaceSpecifier:
    f = {fNode("local", n->b)};
    break;
  case NodeType::ExportNamedDeclaration:
    f = {fNode("declaration", n->a), fList("specifiers", n->list), fNode("source", n->b),
         fList("attributes", n->list2)};
    break;
  case NodeType::ExportSpecifier:
    f = {fNode("local", n->a), fNode("exported", n->b)};
    break;
  case NodeType::ExportDefaultDeclaration:
    f = {fNode("declaration", n->a)};
    break;
  case NodeType::ExportAllDeclaration:
    f = {fNode("exported", n->a), fNode("source", n->b), fList("attributes", n->list2)};
    break;
  }
  return f;
}

void writeJsonField(json::OStream &j, const Field &f, bool positions);

void writeJsonNode(json::OStream &j, const Node *n, bool positions) {
  if (!n) {
    j.value(nullptr);
    return;
  }
  j.object([&] {
    j.attribute("type", nodeTypeName(n->type));
    if (positions) {
      j.attribute("start", int64_t(n->start));
      j.attribute("end", int64_t(n->end));
    }
    for (const Field &f : fieldsOf(n))
      writeJsonField(j, f, positions);
  });
}

void writeJsonValue(json::OStream &j, const Field &f, bool positions) {
  switch (f.kind) {
  case Field::NodeK:
    writeJsonNode(j, f.node, positions);
    break;
  case Field::ListK:
    j.array([&] {
      for (const Node *e : *f.list)
        writeJsonNode(j, e, positions);
    });
    break;
  case Field::Str:
    j.value(json::fixUTF8(f.str));
    break;
  case Field::U16:
    j.value(json::fixUTF8(toUTF8(f.u16)));
    break;
  case Field::Num:
    if (std::isfinite(f.num))
      j.value(f.num);
    else
      j.value(nullptr);
    break;
  case Field::Bool:
    j.value(f.b);
    break;
  case Field::Null:
    j.value(nullptr);
    break;
  case Field::Object:
    j.object([&] {
      for (const Field &g : f.object)
        writeJsonField(j, g, positions);
    });
    break;
  }
}

void writeJsonField(json::OStream &j, const Field &f, bool positions) {
  j.attributeBegin(f.name);
  writeJsonValue(j, f, positions);
  j.attributeEnd();
}

// --- canonical form (mirrored by utils/js-oracle.mjs) ---

void escapeUnits(raw_ostream &os, const std::u16string &s) {
  os << '"';
  for (char16_t u : s) {
    if (u >= 0x20 && u < 0x7F && u != '"' && u != '\\')
      os << char(u);
    else
      os << format("\\u%04x", unsigned(u));
  }
  os << '"';
}

std::u16string fromUTF8(StringRef s) {
  std::u16string out;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = s[i];
    uint32_t cp;
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (len == 1 || i + len > s.size()) {
      cp = c;
      len = 1;
    } else {
      cp = c & (0xFF >> (len + 1));
      for (int k = 1; k < len; ++k)
        cp = (cp << 6) | (s[i + k] & 0x3F);
    }
    if (cp >= 0x10000) {
      cp -= 0x10000;
      out += char16_t(0xD800 + (cp >> 10));
      out += char16_t(0xDC00 + (cp & 0x3FF));
    } else {
      out += char16_t(cp);
    }
    i += len;
  }
  return out;
}

bool dropped(const Field &f) {
  return f.kind == Field::Null || (f.kind == Field::Bool && !f.b) ||
         (f.kind == Field::ListK && f.list->empty());
}

void indent(raw_ostream &os, unsigned depth) {
  os << '\n';
  for (unsigned i = 0; i < depth; ++i)
    os << "  ";
}

void canonNode(raw_ostream &os, const Node *n, unsigned depth);

void canonValue(raw_ostream &os, const Field &f, unsigned depth) {
  switch (f.kind) {
  case Field::NodeK:
    canonNode(os, f.node, depth);
    break;
  case Field::ListK:
    os << '[';
    for (const Node *e : *f.list) {
      indent(os, depth + 1);
      if (e)
        canonNode(os, e, depth + 1);
      else
        os << "null";
    }
    os << ']';
    break;
  case Field::Str:
    escapeUnits(os, fromUTF8(f.str));
    break;
  case Field::U16:
    escapeUnits(os, f.u16);
    break;
  case Field::Num:
    os << numberToString(f.num);
    break;
  case Field::Bool:
    os << (f.b ? "true" : "false");
    break;
  case Field::Null:
    os << "null";
    break;
  case Field::Object: {
    std::vector<const Field *> fs;
    for (const Field &g : f.object)
      if (!dropped(g))
        fs.push_back(&g);
    llvm::sort(fs, [](const Field *x, const Field *y) { return StringRef(x->name) < StringRef(y->name); });
    os << '{';
    for (const Field *g : fs) {
      indent(os, depth + 1);
      os << g->name << '=';
      canonValue(os, *g, depth + 1);
    }
    os << '}';
    break;
  }
  }
}

void canonNode(raw_ostream &os, const Node *n, unsigned depth) {
  std::vector<Field> fs = fieldsOf(n);
  // A regex or BigInt literal's value is not comparable (Babel gives a
  // RegExp object / a BigInt): its regex / bigint field is.
  if (n->is(NodeType::Literal) &&
      (n->literalKind() == LiteralKind::RegExp || n->literalKind() == LiteralKind::BigInt))
    llvm::erase_if(fs, [](const Field &f) { return StringRef(f.name) == "value"; });
  llvm::erase_if(fs, dropped);
  llvm::stable_sort(fs, [](const Field &x, const Field &y) { return StringRef(x.name) < StringRef(y.name); });
  os << '(' << nodeTypeName(n->type);
  for (const Field &f : fs) {
    indent(os, depth + 1);
    os << f.name << '=';
    canonValue(os, f, depth + 1);
  }
  os << ')';
}

} // namespace

void kraftwerk::js::writeESTree(raw_ostream &os, const Node *n, bool positions) {
  json::OStream j(os);
  writeJsonNode(j, n, positions);
}

void kraftwerk::js::writeCanonical(raw_ostream &os, const Node *n) {
  canonNode(os, n, 0);
  os << '\n';
}

std::string kraftwerk::js::extractHTMLScripts(StringRef html) {
  std::string out;
  std::string lower = html.lower();
  size_t pos = 0;
  while (pos < html.size()) {
    size_t open = lower.find("<script", pos);
    if (open == std::string::npos)
      break;
    if (open + 7 < lower.size()) {
      char nxt = lower[open + 7];
      if (nxt != '>' && nxt != '/' && !std::isspace((unsigned char)nxt)) {
        pos = open + 7;
        continue;
      }
    }
    size_t gt = lower.find('>', open + 7);
    if (gt == std::string::npos)
      break;
    StringRef attrs = StringRef(lower).slice(open + 7, gt);
    size_t close = lower.find("</script", gt + 1);
    if (close == std::string::npos)
      break;
    size_t closeEnd = lower.find('>', close + 8);
    pos = closeEnd == std::string::npos ? html.size() : closeEnd + 1;

    auto getAttr = [&](StringRef name) -> std::optional<StringRef> {
      size_t p = 0;
      while ((p = attrs.find(name, p)) != StringRef::npos) {
        if (p > 0 && (std::isalnum((unsigned char)attrs[p - 1]) || attrs[p - 1] == '-' || attrs[p - 1] == '_')) {
          p += name.size();
          continue;
        }
        size_t q = p + name.size();
        while (q < attrs.size() && std::isspace((unsigned char)attrs[q]))
          ++q;
        if (q >= attrs.size() || attrs[q] != '=') {
          p += name.size();
          continue;
        }
        ++q;
        while (q < attrs.size() && std::isspace((unsigned char)attrs[q]))
          ++q;
        if (q < attrs.size() && (attrs[q] == '"' || attrs[q] == '\'')) {
          char quote = attrs[q++];
          size_t e = attrs.find(quote, q);
          return e == StringRef::npos ? attrs.drop_front(q) : attrs.slice(q, e);
        }
        size_t e = q;
        while (e < attrs.size() && !std::isspace((unsigned char)attrs[e]))
          ++e;
        return attrs.slice(q, e);
      }
      return std::nullopt;
    };
    if (getAttr("src"))
      continue;
    if (auto ty = getAttr("type")) {
      StringRef t = ty->trim();
      if (!t.empty() && t != "text/javascript" && t != "application/javascript" && t != "module" &&
          t != "text/ecmascript" && t != "application/ecmascript")
        continue;
    }
    StringRef body = html.slice(gt + 1, close).trim();
    if (!body.empty()) {
      if (!out.empty())
        out += "\n";
      out += body.str();
      out += "\n";
    }
  }
  return out;
}

void kraftwerk::js::forEachChild(const Node *n, function_ref<void(Node *)> fn) {
  auto each = [&](const std::vector<Node *> &l) {
    for (Node *e : l)
      if (e)
        fn(e);
  };
  if (n->is(NodeType::ImportDeclaration)) { // specifiers, source, attributes
    each(n->list);
    if (n->a)
      fn(n->a);
    each(n->list2);
    return;
  }
  if (n->is(NodeType::TemplateLiteral)) { // quasi, expression, quasi, ...
    for (size_t i = 0; i < n->list.size(); ++i) {
      fn(n->list[i]);
      if (i < n->list2.size())
        fn(n->list2[i]);
    }
    return;
  }
  // Source order for every other type: a, list, b, c, list2, d.
  if (n->a)
    fn(n->a);
  each(n->list);
  if (n->b)
    fn(n->b);
  if (n->c)
    fn(n->c);
  each(n->list2);
  if (n->d)
    fn(n->d);
}
