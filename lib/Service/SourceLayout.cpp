//===- SourceLayout.cpp - Struct layouts computed from C source -----------===//
//
// 1. Files: the start file (the one the fix changes) and the project headers
//    it includes, breadth first ("x.h" next to the file, at the root, in
//    include/, src/, lib/; <proj/x.h> in include/), at most a few dozen.
// 2. Definitions from all of them (comments removed): integer object-like
//    macros (for array sizes), typedefs, struct and union bodies (also
//    `typedef struct {...} name;` and packed ones).
// 3. A record's body becomes one text per combination of the #if blocks in
//    it (#ifdef X / not, each #elif / #else branch; at most 16), and each
//    is laid out with the target's C ABI rules: natural alignment from the
//    data model, packed and aligned(N) attributes, SysV bitfields (a field
//    does not straddle a unit of its type), anonymous members flattened,
//    unions at offset 0.
// 4. The path (b->hdr.len, ctx->out->len) is walked through the layouts:
//    `->` through a pointer member starts a new load, `.` adds offsets.
//
// Not a compiler: types it does not know (an unknown typedef) stop a layout
// at that member (fields before it still resolve), and every candidate
// says what it assumed.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/SourceLayout.h"

#include "kraftwerk/Service/CVE.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

#include <deque>
#include <map>
#include <mutex>
#include <set>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;

DataModel service::dataModelFor(const BinaryImage &image) {
  DataModel m;
  switch (image.arch()) {
  case BinaryImage::Arch::X86_64:
    if (image.isPE()) {
      m.name = "LLP64";
      m.long_ = 4, m.longDouble = 8, m.longDoubleAlign = 8, m.wchar = 2;
    } else {
      m.name = "LP64";
    }
    break;
  case BinaryImage::Arch::AArch64:
    if (image.isPE()) {
      m.name = "LLP64";
      m.long_ = 4, m.longDouble = 8, m.longDoubleAlign = 8, m.wchar = 2;
    } else if (image.isMachO()) {
      m.name = "LP64 (Apple)";
      m.longDouble = 8, m.longDoubleAlign = 8;
    } else {
      m.name = "LP64";
      m.charSigned = false;
    }
    break;
  case BinaryImage::Arch::X86_32:
    m.name = "ILP32";
    m.pointer = 4, m.long_ = 4;
    if (image.isPE()) {
      m.longDouble = 8, m.longDoubleAlign = 8, m.wchar = 2;
    } else {
      m.doubleAlign = 4, m.longLongAlign = 4, m.longDouble = 12, m.longDoubleAlign = 4;
    }
    break;
  case BinaryImage::Arch::ARM:
    m.name = "ILP32 (AAPCS)";
    m.pointer = 4, m.long_ = 4, m.longDouble = 8, m.longDoubleAlign = 8;
    m.charSigned = false;
    break;
  default:
    m.name = "LP64";
    break;
  }
  return m;
}

namespace {

/// Comments removed, line continuations joined (strings kept as they are).
std::string clean(StringRef s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '\\' && i + 1 < s.size() && s[i + 1] == '\n') {
      ++i;
      continue;
    }
    if (c == '"' || c == '\'') {
      size_t j = i + 1;
      while (j < s.size() && s[j] != c && s[j] != '\n')
        j += s[j] == '\\' ? 2 : 1;
      out.append(s.data() + i, std::min(j + 1, s.size()) - i);
      i = j;
      continue;
    }
    if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') {
      while (i < s.size() && s[i] != '\n')
        ++i;
      out += '\n';
      continue;
    }
    if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
      size_t e = s.find("*/", i + 2);
      for (size_t k = i; k < (e == StringRef::npos ? s.size() : e); ++k)
        if (s[k] == '\n')
          out += '\n';
      out += ' ';
      i = e == StringRef::npos ? s.size() : e + 1;
      continue;
    }
    out += c;
  }
  return out;
}

struct Defs {
  std::map<std::string, std::string> macroText;
  std::map<std::string, std::string> typedefs; // name -> type text
  std::map<std::string, std::string> bodies;   // "struct X" -> body
  std::set<std::string> packed;
  std::map<std::string, std::string> fileOf;   // "struct X" -> file
  unsigned anon = 0;
};

/// The matching closing brace of the one at `open`, or npos.
size_t matchBrace(StringRef s, size_t open) {
  int d = 0;
  for (size_t i = open; i < s.size(); ++i) {
    d += s[i] == '{' ? 1 : s[i] == '}' ? -1 : 0;
    if (!d)
      return i;
  }
  return StringRef::npos;
}

bool isIdent(char c) { return isAlnum(c) || c == '_'; }

StringRef wordBefore(StringRef s, size_t end) {
  while (end > 0 && isSpace(s[end - 1]))
    --end;
  size_t b = end;
  while (b > 0 && isIdent(s[b - 1]))
    --b;
  return s.slice(b, end);
}

void collectDefs(StringRef path, StringRef text, Defs &d) {
  // Macros.
  SmallVector<StringRef> lines;
  text.split(lines, '\n');
  for (StringRef l : lines) {
    StringRef t = l.ltrim();
    if (!t.consume_front("#"))
      continue;
    t = t.ltrim();
    if (!t.consume_front("define"))
      continue;
    t = t.ltrim();
    size_t n = 0;
    while (n < t.size() && isIdent(t[n]))
      ++n;
    if (!n || (n < t.size() && t[n] == '('))
      continue; // function-like
    d.macroText.try_emplace(t.take_front(n).str(), t.drop_front(n).trim().str());
  }
  // Records and typedefs.
  for (size_t i = 0; i < text.size(); ++i) {
    if (!isIdent(text[i]) || (i && isIdent(text[i - 1])))
      continue;
    StringRef rest = text.drop_front(i);
    bool isStruct = rest.starts_with("struct") && !isIdent(rest.size() > 6 ? rest[6] : ' ');
    bool isUnion = rest.starts_with("union") && !isIdent(rest.size() > 5 ? rest[5] : ' ');
    if (isStruct || isUnion) {
      size_t p = i + (isStruct ? 6 : 5);
      // struct [attributes] [tag] {
      size_t q = p;
      while (q < text.size() && isSpace(text[q]))
        ++q;
      bool packedHere = false;
      if (text.drop_front(q).starts_with("__attribute__")) {
        size_t e = text.find("))", q);
        packedHere = text.slice(q, e).contains("packed");
        q = e == StringRef::npos ? text.size() : e + 2;
        while (q < text.size() && isSpace(text[q]))
          ++q;
      }
      size_t tagStart = q;
      while (q < text.size() && isIdent(text[q]))
        ++q;
      std::string tag = text.slice(tagStart, q).str();
      while (q < text.size() && isSpace(text[q]))
        ++q;
      if (q >= text.size() || text[q] != '{')
        continue;
      size_t close = matchBrace(text, q);
      if (close == StringRef::npos)
        break;
      std::string key = std::string(isStruct ? "struct " : "union ") +
                        (tag.empty() ? "__anon" + std::to_string(d.anon++) : tag);
      d.bodies.try_emplace(key, text.slice(q + 1, close).str());
      d.fileOf.try_emplace(key, path.str());
      StringRef after = text.drop_front(close + 1);
      size_t semi = after.find(';');
      StringRef tail = semi == StringRef::npos ? after : after.take_front(semi);
      if (packedHere || tail.contains("packed"))
        d.packed.insert(key);
      // typedef struct ... { } name;
      StringRef before = text.take_front(i).rtrim();
      if (before.ends_with("typedef")) {
        std::string name = tail.str();
        if (size_t a = name.find("__attribute__"); a != std::string::npos) {
          size_t e = name.find("))", a);
          name = name.substr(0, a) + " " + (e == std::string::npos ? "" : name.substr(e + 2));
        }
        SmallVector<StringRef> names;
        StringRef(name).split(names, ',');
        for (StringRef nm : names) {
          nm = nm.trim();
          unsigned stars = 0;
          while (nm.consume_front("*"))
            ++stars, nm = nm.ltrim();
          if (!nm.empty() && llvm::all_of(nm, isIdent))
            d.typedefs.try_emplace(nm.str(), key + std::string(stars, '*'));
        }
      }
      i = close;
      continue;
    }
    if (rest.starts_with("typedef") && !isIdent(rest.size() > 7 ? rest[7] : ' ')) {
      size_t semi = text.find(';', i);
      if (semi == StringRef::npos)
        break;
      StringRef decl = text.slice(i + 7, semi).trim();
      if (decl.contains('{'))
        continue; // a record typedef (handled above)
      if (decl.contains('(')) {
        // typedef int (*fn)(...): a pointer type
        size_t s = decl.find("(*");
        if (s != StringRef::npos) {
          size_t e = s + 2;
          while (e < decl.size() && isIdent(decl[e]))
            ++e;
          d.typedefs.try_emplace(decl.slice(s + 2, e).str(), "void*");
        }
        i = semi;
        continue;
      }
      // typedef TYPE [*]name[[N]];
      StringRef nm = wordBefore(decl, decl.find('[') == StringRef::npos ? decl.size() : decl.find('['));
      if (!nm.empty()) {
        StringRef type = decl.take_front(nm.data() - decl.data()).rtrim();
        std::string arr = decl.drop_front(nm.data() - decl.data() + nm.size()).trim().str();
        d.typedefs.try_emplace(nm.str(), (type + arr).str());
      }
      i = semi;
    }
  }
}

/// An integer constant expression of macros, numbers, + - * / << >> ( ).
std::optional<int64_t> evalExpr(StringRef s, const Defs &d, unsigned depth = 0) {
  if (depth > 16)
    return std::nullopt;
  size_t pos = 0;
  std::function<std::optional<int64_t>()> expr, term, unary;
  auto skip = [&]() {
    while (pos < s.size() && isSpace(s[pos]))
      ++pos;
  };
  unary = [&]() -> std::optional<int64_t> {
    skip();
    if (pos >= s.size())
      return std::nullopt;
    if (s[pos] == '(') {
      ++pos;
      auto v = expr();
      skip();
      if (pos < s.size() && s[pos] == ')')
        ++pos;
      return v;
    }
    if (s[pos] == '-') {
      ++pos;
      auto v = unary();
      return v ? std::optional<int64_t>(-*v) : std::nullopt;
    }
    size_t b = pos;
    while (pos < s.size() && isIdent(s[pos]))
      ++pos;
    StringRef tok = s.slice(b, pos);
    if (tok.empty())
      return std::nullopt;
    if (isDigit(tok[0])) {
      StringRef num = tok.rtrim("uUlL");
      uint64_t v;
      if (num.getAsInteger(0, v))
        return std::nullopt;
      return int64_t(v);
    }
    auto it = d.macroText.find(tok.str());
    if (it == d.macroText.end())
      return std::nullopt;
    return evalExpr(it->second, d, depth + 1);
  };
  term = [&]() -> std::optional<int64_t> {
    auto v = unary();
    while (v) {
      skip();
      if (pos < s.size() && (s[pos] == '*' || s[pos] == '/')) {
        char op = s[pos++];
        auto r = unary();
        if (!r || (op == '/' && !*r))
          return std::nullopt;
        v = op == '*' ? *v * *r : *v / *r;
      } else {
        break;
      }
    }
    return v;
  };
  expr = [&]() -> std::optional<int64_t> {
    auto v = term();
    while (v) {
      skip();
      if (pos + 1 < s.size() && (s.drop_front(pos).starts_with("<<") || s.drop_front(pos).starts_with(">>"))) {
        bool left = s[pos] == '<';
        pos += 2;
        auto r = term();
        if (!r || *r < 0 || *r > 62)
          return std::nullopt;
        v = left ? *v << *r : *v >> *r;
      } else if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) {
        char op = s[pos++];
        auto r = term();
        if (!r)
          return std::nullopt;
        v = op == '+' ? *v + *r : *v - *r;
      } else {
        break;
      }
    }
    return v;
  };
  auto v = expr();
  skip();
  if (pos != s.size())
    return std::nullopt;
  return v;
}

struct TypeInfo {
  bool ok = false;
  unsigned size = 0, align = 1;
  bool isSigned = false;
  bool pointer = false;
  std::string pointee; // pointer: the pointed-to type text
  std::string record;  // "struct X" (by value)
  std::string name;
  std::string why;
};

struct Member {
  std::string name;
  uint64_t offset = 0;
  unsigned bitSize = 0;  // bitfield
  unsigned bitStart = 0; // bitfield: first bit within the byte at offset
  uint64_t bytes = 0;    // sizeof the member (arrays: all elements)
  TypeInfo type;
};

struct RecordLayout {
  std::vector<Member> members;
  unsigned size = 0, align = 1;
  bool complete = true; // false: stopped at a member of unknown type
  std::string stoppedAt;
  std::string assumed;  // the #if choices
};

class Layouter {
public:
  Layouter(const Defs &d, const DataModel &m) : d(d), m(m) {}

  TypeInfo typeOf(StringRef text, unsigned depth = 0);
  /// The record a (pointed-to) type names, through typedefs, without laying
  /// it out ("struct X"; empty if it is not a record). A pointee's size is
  /// never needed, so a struct with #if-dependent size is fine here.
  std::string recordKey(StringRef text, unsigned depth = 0) {
    if (depth > 24)
      return {};
    std::string t = text.trim().str();
    for (const char *q : {"const ", "volatile "})
      for (size_t p; (p = t.find(q)) != std::string::npos;)
        t.erase(p, strlen(q));
    StringRef tr = StringRef(t).trim();
    if (tr.contains('*'))
      return {};
    SmallVector<StringRef> w;
    tr.split(w, ' ', -1, false);
    if (w.size() == 2 && (w[0] == "struct" || w[0] == "union"))
      return (w[0] + " " + w[1]).str();
    if (w.size() == 1)
      if (auto it = d.typedefs.find(w[0].str()); it != d.typedefs.end())
        return recordKey(it->second, depth + 1);
    return {};
  }
  /// One layout per combination of the record's #if blocks.
  std::vector<RecordLayout> layouts(const std::string &key, unsigned depth = 0);
  std::vector<RecordLayout> layoutBody(StringRef body, bool isUnion, bool packed, unsigned depth);

private:
  const Defs &d;
  const DataModel &m;
  std::map<std::string, std::vector<RecordLayout>> cache;

  TypeInfo scalar(unsigned size, bool sgn, StringRef name, unsigned align = 0) {
    TypeInfo t;
    t.ok = true, t.size = size, t.align = align ? align : size, t.isSigned = sgn;
    t.name = name.str();
    return t;
  }
  RecordLayout layoutOne(StringRef text, bool isUnion, bool packed, unsigned depth);
};

TypeInfo Layouter::typeOf(StringRef text, unsigned depth) {
  TypeInfo bad;
  bad.why = "unknown type '" + text.trim().str() + "'";
  if (depth > 24)
    return bad;
  std::string s = text.str();
  for (const char *q : {"const", "volatile", "register", "static", "extern", "inline", "__restrict",
                        "restrict", "__extension__", "__packed"}) {
    for (size_t p = 0; (p = s.find(q, p)) != std::string::npos;) {
      bool l = p == 0 || !isIdent(s[p - 1]);
      bool r = p + strlen(q) >= s.size() || !isIdent(s[p + strlen(q)]);
      if (l && r)
        s.replace(p, strlen(q), " ");
      else
        p += strlen(q);
    }
  }
  StringRef t = StringRef(s).trim();
  if (t.contains('*')) {
    TypeInfo p = scalar(m.pointer, false, "pointer");
    p.pointer = true;
    size_t last = t.rfind('*');
    p.pointee = t.take_front(last).trim().str();
    return p;
  }
  // Words of the type ("unsigned long long", "struct foo").
  SmallVector<StringRef> w;
  t.split(w, ' ', -1, false);
  if (w.empty())
    return bad;
  if (w[0] == "struct" || w[0] == "union") {
    if (w.size() < 2)
      return bad;
    std::string key = (w[0] + " " + w[1]).str();
    auto ls = layouts(key, depth + 1);
    if (ls.empty() || !ls[0].complete) {
      bad.why = "no complete definition of " + key;
      return bad;
    }
    for (const auto &l : ls)
      if (l.size != ls[0].size || l.align != ls[0].align) {
        bad.why = key + " has a size that depends on #if";
        return bad;
      }
    TypeInfo r;
    r.ok = true, r.size = ls[0].size, r.align = ls[0].align, r.record = key, r.name = key;
    return r;
  }
  if (w[0] == "enum")
    return scalar(4, true, t);
  std::string joined;
  for (StringRef x : w)
    if (x != "signed" || w.size() == 1)
      joined += (joined.empty() ? "" : " ") + x.str();
  StringRef j = joined;
  unsigned pl = m.pointer, lg = m.long_;
  struct P { const char *n; unsigned size; bool sgn; };
  const P prims[] = {
      {"char", 1, m.charSigned}, {"signed char", 1, true}, {"unsigned char", 1, false},
      {"short", 2, true}, {"short int", 2, true}, {"unsigned short", 2, false}, {"unsigned short int", 2, false},
      {"int", 4, true}, {"signed", 4, true}, {"unsigned", 4, false}, {"unsigned int", 4, false},
      {"long", lg, true}, {"long int", lg, true}, {"unsigned long", lg, false}, {"unsigned long int", lg, false},
      {"long long", 8, true}, {"long long int", 8, true}, {"unsigned long long", 8, false},
      {"unsigned long long int", 8, false}, {"_Bool", 1, false}, {"bool", 1, false},
      {"size_t", pl, false}, {"ssize_t", pl, true}, {"ptrdiff_t", pl, true}, {"intptr_t", pl, true},
      {"uintptr_t", pl, false}, {"off_t", 8, true}, {"time_t", 8, true}, {"wchar_t", m.wchar, m.wchar == 4},
      {"int8_t", 1, true}, {"uint8_t", 1, false}, {"int16_t", 2, true}, {"uint16_t", 2, false},
      {"int32_t", 4, true}, {"uint32_t", 4, false}, {"int64_t", 8, true}, {"uint64_t", 8, false},
      {"u8", 1, false}, {"u16", 2, false}, {"u32", 4, false}, {"u64", 8, false},
      {"s8", 1, true}, {"s16", 2, true}, {"s32", 4, true}, {"s64", 8, true},
      {"__u8", 1, false}, {"__u16", 2, false}, {"__u32", 4, false}, {"__u64", 8, false},
      {"__s8", 1, true}, {"__s16", 2, true}, {"__s32", 4, true}, {"__s64", 8, true},
      {"__le16", 2, false}, {"__le32", 4, false}, {"__le64", 8, false},
      {"__be16", 2, false}, {"__be32", 4, false}, {"__be64", 8, false},
      {"uint", 4, false}, {"ulong", lg, false}, {"ushort", 2, false}, {"uchar", 1, false},
      {"BYTE", 1, false}, {"WORD", 2, false}, {"DWORD", 4, false}, {"QWORD", 8, false},
      {"BOOL", 4, true}, {"UINT", 4, false}, {"INT", 4, true}, {"ULONG", 4, false}, {"LONG", 4, true},
      {"float", 4, true}, {"double", 8, true}};
  for (const P &p : prims)
    if (j == p.n) {
      unsigned align = p.size;
      if (p.size == 8 && j == "double")
        align = m.doubleAlign;
      else if (p.size == 8 && j.contains("long long"))
        align = m.longLongAlign;
      else if (p.size == 8 && (j == "int64_t" || j == "uint64_t" || j == "off_t" || j == "time_t" ||
                               j == "u64" || j == "s64" || j == "__u64" || j == "__s64"))
        align = m.longLongAlign;
      return scalar(p.size, p.sgn, j, align);
    }
  if (j == "long double")
    return scalar(m.longDouble, true, j, m.longDoubleAlign);
  if (j == "void")
    return bad;
  // A typedef.
  if (w.size() == 1) {
    auto it = d.typedefs.find(w[0].str());
    if (it != d.typedefs.end()) {
      StringRef def = it->second;
      // typedef T name[N]: an array type
      if (size_t lb = def.find('['); lb != StringRef::npos) {
        TypeInfo el = typeOf(def.take_front(lb), depth + 1);
        size_t rb = def.find(']', lb);
        auto n = evalExpr(def.slice(lb + 1, rb), d);
        if (!el.ok || !n)
          return bad;
        el.size *= unsigned(*n);
        el.name = w[0].str();
        return el;
      }
      TypeInfo r = typeOf(def, depth + 1);
      if (r.ok && !r.pointer && r.record.empty())
        r.name = w[0].str();
      return r;
    }
  }
  return bad;
}

std::vector<RecordLayout> Layouter::layouts(const std::string &key, unsigned depth) {
  if (auto it = cache.find(key); it != cache.end())
    return it->second;
  auto b = d.bodies.find(key);
  if (b == d.bodies.end() || depth > 16)
    return {};
  cache[key] = {}; // breaks recursion through pointers-by-value cycles
  auto ls = layoutBody(b->second, StringRef(key).starts_with("union"), d.packed.count(key), depth);
  cache[key] = ls;
  return ls;
}

std::vector<RecordLayout> Layouter::layoutBody(StringRef body, bool isUnion, bool packed, unsigned depth) {
  // #if blocks (at any nesting) -> one text per combination.
  struct Node;
  struct Branch {
    std::string label;
    std::vector<Node> items;
  };
  struct Node {
    std::string text;              // a plain line
    std::vector<Branch> branches;  // a conditional block
    bool cond = false;
  };
  std::vector<Node> root;
  std::vector<std::vector<Node> *> stack{&root};
  std::vector<Node *> conds;
  SmallVector<StringRef> lines;
  body.split(lines, '\n');
  for (StringRef l : lines) {
    StringRef t = l.trim();
    if (t.starts_with("#")) {
      StringRef dir = t.drop_front().ltrim();
      if (dir.starts_with("if")) {
        Node n;
        n.cond = true;
        n.branches.push_back({t.str(), {}});
        stack.back()->push_back(std::move(n));
        conds.push_back(&stack.back()->back());
        stack.push_back(&conds.back()->branches.back().items);
      } else if ((dir.starts_with("elif") || dir.starts_with("else")) && !conds.empty()) {
        stack.pop_back();
        conds.back()->branches.push_back({t.str(), {}});
        stack.push_back(&conds.back()->branches.back().items);
      } else if (dir.starts_with("endif") && !conds.empty()) {
        Node *c = conds.back();
        if (!StringRef(c->branches.back().label).contains("else"))
          c->branches.push_back({"not " + c->branches.front().label, {}});
        stack.pop_back();
        conds.pop_back();
      }
      continue;
    }
    Node n;
    n.text = l.str();
    stack.back()->push_back(std::move(n));
  }
  // Enumerate.
  std::vector<std::pair<std::string, std::string>> texts{{"", ""}};
  std::function<bool(const std::vector<Node> &)> expand = [&](const std::vector<Node> &items) {
    for (const Node &n : items) {
      if (!n.cond) {
        for (auto &[t, a] : texts)
          t += n.text + "\n";
        continue;
      }
      std::vector<std::pair<std::string, std::string>> next;
      auto saved = texts;
      for (const Branch &b : n.branches) {
        texts = saved;
        for (auto &[t, a] : texts)
          a += (a.empty() ? "" : ", ") + b.label;
        if (!expand(b.items))
          return false;
        next.insert(next.end(), texts.begin(), texts.end());
        if (next.size() > 16)
          return false;
      }
      texts = std::move(next);
    }
    return true;
  };
  if (!expand(root)) {
    RecordLayout r;
    r.complete = false;
    r.stoppedAt = "too many #if combinations";
    return {r};
  }
  std::vector<RecordLayout> out;
  for (auto &[t, a] : texts) {
    RecordLayout r = layoutOne(t, isUnion, packed, depth);
    r.assumed = a;
    out.push_back(std::move(r));
  }
  return out;
}

RecordLayout Layouter::layoutOne(StringRef text, bool isUnion, bool packed, unsigned depth) {
  RecordLayout r;
  uint64_t bit = 0;
  unsigned maxAlign = 1;
  // Declarations at brace depth 0.
  std::vector<std::string> decls;
  {
    int dpt = 0;
    std::string cur;
    for (char c : text) {
      dpt += c == '{' ? 1 : c == '}' ? -1 : 0;
      if (c == ';' && dpt == 0) {
        decls.push_back(cur);
        cur.clear();
      } else {
        cur += c;
      }
    }
  }
  auto place = [&](Member mem, unsigned align, unsigned size) {
    if (packed)
      align = 1;
    maxAlign = std::max(maxAlign, align);
    mem.bytes = size;
    if (isUnion) {
      mem.offset = 0;
      bit = std::max<uint64_t>(bit, uint64_t(size) * 8);
    } else {
      uint64_t off = alignTo((bit + 7) / 8, align);
      mem.offset = off;
      bit = (off + size) * 8;
    }
    r.members.push_back(std::move(mem));
  };
  for (std::string &raw : decls) {
    // Attributes: aligned(N) kept, the rest dropped.
    unsigned alignedAttr = 0;
    for (size_t a; (a = raw.find("__attribute__")) != std::string::npos;) {
      size_t e = raw.find("))", a);
      std::string attr = raw.substr(a, e == std::string::npos ? std::string::npos : e + 2 - a);
      if (size_t al = attr.find("aligned("); al != std::string::npos)
        if (auto v = evalExpr(StringRef(attr).drop_front(al + 8).take_until([](char c) { return c == ')'; }), d))
          alignedAttr = unsigned(*v);
      raw.erase(a, attr.size());
    }
    StringRef dcl = StringRef(raw).trim();
    if (dcl.empty())
      continue;
    // A nested record.
    if (size_t ob = dcl.find('{'); ob != StringRef::npos) {
      StringRef head = dcl.take_front(ob).trim();
      bool nu = head.starts_with("union");
      size_t cb = matchBrace(dcl, ob);
      if (cb == StringRef::npos)
        break;
      auto inner = layoutBody(dcl.slice(ob + 1, cb), nu, packed, depth + 1);
      if (inner.empty() || !inner[0].complete || inner.size() > 1) {
        r.complete = false;
        r.stoppedAt = "a nested record";
        break;
      }
      const RecordLayout &il = inner[0];
      StringRef names = dcl.drop_front(cb + 1).trim();
      Member mem;
      mem.type.ok = true, mem.type.size = il.size, mem.type.align = il.align;
      mem.type.record = "<nested>";
      if (names.empty()) {
        // Anonymous: its members belong to this record.
        size_t at = r.members.size();
        place(mem, alignedAttr ? alignedAttr : il.align, il.size);
        uint64_t base = r.members[at].offset;
        r.members.pop_back();
        for (Member x : il.members) {
          x.offset += base;
          r.members.push_back(std::move(x));
        }
        continue;
      }
      // Named nested members: only plain names (a struct value member).
      mem.name = names.str();
      if (!llvm::all_of(names, isIdent)) {
        r.complete = false;
        r.stoppedAt = names.str();
        break;
      }
      // Keep the inner layout reachable by name: flatten with a prefix.
      size_t at = r.members.size();
      place(mem, alignedAttr ? alignedAttr : il.align, il.size);
      uint64_t base = r.members[at].offset;
      for (Member x : il.members) {
        x.name = mem.name + "." + x.name;
        x.offset += base;
        r.members.push_back(std::move(x));
      }
      continue;
    }
    // A function pointer member: type (*name)(args)
    if (size_t fp = dcl.find("(*"); fp != StringRef::npos) {
      size_t e = fp + 2;
      while (e < dcl.size() && isSpace(dcl[e]))
        ++e;
      size_t b = e;
      while (e < dcl.size() && isIdent(dcl[e]))
        ++e;
      Member mem;
      mem.name = dcl.slice(b, e).str();
      mem.type = scalar(m.pointer, false, "function pointer");
      mem.type.pointer = true;
      place(mem, alignedAttr ? std::max(alignedAttr, m.pointer) : m.pointer, m.pointer);
      continue;
    }
    // TYPE declarator [, declarator]...
    SmallVector<StringRef> parts;
    {
      int dp = 0;
      size_t from = 0;
      for (size_t i = 0; i < dcl.size(); ++i) {
        dp += (dcl[i] == '[' || dcl[i] == '(') ? 1 : (dcl[i] == ']' || dcl[i] == ')') ? -1 : 0;
        if (dcl[i] == ',' && !dp) {
          parts.push_back(dcl.slice(from, i));
          from = i + 1;
        }
      }
      parts.push_back(dcl.drop_front(from));
    }
    // The first part: the type, then the first declarator.
    StringRef first = parts[0].trim();
    StringRef bits0;
    if (size_t c = first.find(':'); c != StringRef::npos)
      bits0 = first.drop_front(c + 1), first = first.take_front(c).rtrim();
    size_t lb = first.find('[');
    StringRef nm = wordBefore(first, lb == StringRef::npos ? first.size() : lb);
    if (nm.empty()) {
      r.complete = false;
      r.stoppedAt = first.str();
      break;
    }
    std::string baseType = first.take_front(nm.data() - first.data()).str();
    // Pointer stars belong to the declarator.
    StringRef bt = StringRef(baseType).rtrim();
    unsigned firstStars = 0;
    while (bt.ends_with("*"))
      ++firstStars, bt = bt.drop_back().rtrim();
    bool failed = false;
    for (size_t pi = 0; pi < parts.size() && !failed; ++pi) {
      StringRef decl = pi == 0 ? first.drop_front(nm.data() - first.data()) : parts[pi].trim();
      StringRef bits = pi == 0 ? bits0 : StringRef();
      if (pi > 0)
        if (size_t c = decl.find(':'); c != StringRef::npos)
          bits = decl.drop_front(c + 1), decl = decl.take_front(c).rtrim();
      unsigned stars = pi == 0 ? firstStars : 0;
      while (decl.consume_front("*"))
        ++stars, decl = decl.ltrim();
      size_t b2 = decl.find('[');
      StringRef name = decl.take_front(b2).trim();
      uint64_t count = 1;
      bool flexible = false;
      for (size_t at = b2; at != StringRef::npos; at = decl.find('[', at + 1)) {
        size_t e = decl.find(']', at);
        StringRef dim = decl.slice(at + 1, e).trim();
        if (dim.empty()) {
          flexible = true;
          count = 0;
          continue;
        }
        auto v = evalExpr(dim, d);
        if (!v || *v < 0) {
          failed = true;
          r.stoppedAt = name.str() + " (array size '" + dim.str() + "')";
          break;
        }
        count *= uint64_t(*v);
      }
      if (failed)
        break;
      TypeInfo ty = typeOf((bt + std::string(stars, '*')).str(), depth + 1);
      if (!ty.ok) {
        failed = true;
        r.stoppedAt = name.str() + " (" + ty.why + ")";
        break;
      }
      Member mem;
      mem.name = name.str();
      mem.type = ty;
      unsigned align = alignedAttr ? std::max(alignedAttr, ty.align) : ty.align;
      if (!bits.empty()) {
        auto n = evalExpr(bits, d);
        if (!n || *n < 0) {
          failed = true;
          r.stoppedAt = name.str() + " (bitfield width)";
          break;
        }
        unsigned unit = ty.size * 8;
        if (*n == 0) {
          bit = alignTo(bit, uint64_t(align) * 8);
          continue;
        }
        if (!packed && unit && (bit % unit) + uint64_t(*n) > unit)
          bit = alignTo(bit, unit);
        mem.bitSize = unsigned(*n);
        mem.offset = bit / 8;
        mem.bitStart = unsigned(bit % 8);
        if (!packed)
          maxAlign = std::max(maxAlign, align);
        bit += uint64_t(*n);
        r.members.push_back(std::move(mem));
        continue;
      }
      uint64_t size = ty.size * count;
      (void)flexible;
      place(mem, align, unsigned(size));
    }
    if (failed) {
      r.complete = false;
      break;
    }
  }
  r.align = maxAlign;
  r.size = unsigned(alignTo((bit + 7) / 8, maxAlign));
  return r;
}

/// Files reachable from `start` by #include, read through `files`.
std::vector<std::pair<std::string, std::string>> collectFiles(const SourceProvider &files, StringRef start,
                                                              unsigned maxFiles) {
  static const std::set<std::string> kSystem = {
      "stdio.h", "stdlib.h", "string.h", "stdint.h", "stddef.h", "stdbool.h", "errno.h", "limits.h",
      "assert.h", "ctype.h", "math.h", "time.h", "unistd.h", "fcntl.h", "signal.h", "stdarg.h",
      "setjmp.h", "locale.h", "wchar.h", "inttypes.h", "float.h", "pthread.h", "windows.h",
      "winsock2.h", "malloc.h", "strings.h", "alloca.h", "dlfcn.h", "netdb.h", "poll.h"};
  std::vector<std::pair<std::string, std::string>> out;
  std::deque<std::string> work{start.str()};
  std::set<std::string> tried;
  unsigned attempts = 0;
  while (!work.empty() && out.size() < maxFiles && attempts < maxFiles * 3) {
    std::string p = work.front();
    work.pop_front();
    if (!tried.insert(p).second)
      continue;
    ++attempts;
    auto text = files(p);
    if (!text)
      continue;
    std::string c = clean(*text);
    out.push_back({p, c});
    SmallVector<StringRef> lines;
    StringRef(c).split(lines, '\n');
    StringRef dir = sys::path::parent_path(p, sys::path::Style::posix);
    for (StringRef l : lines) {
      StringRef t = l.ltrim();
      if (!t.consume_front("#"))
        continue;
      t = t.ltrim();
      if (!t.consume_front("include"))
        continue;
      t = t.trim();
      if (t.size() < 3)
        continue;
      bool angle = t[0] == '<';
      char close = angle ? '>' : '"';
      size_t e = t.find(close, 1);
      if (e == StringRef::npos)
        continue;
      std::string inc = t.slice(1, e).str();
      if (StringRef(inc).contains("..") && angle)
        continue;
      // <x.h> without a directory and <sys/...> are system headers; a
      // project's own headers come as "x.h" or <project/x.h>.
      if (angle && (kSystem.count(inc) || StringRef(inc).starts_with("sys/") || !StringRef(inc).contains('/')))
        continue;
      std::vector<std::string> cands;
      if (!angle && !dir.empty())
        cands.push_back((dir + "/" + inc).str());
      cands.push_back(inc);
      cands.push_back("include/" + inc);
      if (!angle) {
        cands.push_back("src/" + inc);
        cands.push_back("lib/" + inc);
      }
      for (std::string &cnd : cands) {
        // normalize a/./b and a/x/../b
        SmallVector<StringRef> segs, keep;
        StringRef(cnd).split(segs, '/');
        for (StringRef s : segs) {
          if (s == "." || s.empty())
            continue;
          if (s == "..") {
            if (!keep.empty())
              keep.pop_back();
            continue;
          }
          keep.push_back(s);
        }
        work.push_back(join(keep, "/"));
      }
    }
  }
  return out;
}
} // namespace

std::vector<FieldLayout> service::sourceFieldLayouts(const SourceProvider &files, StringRef startFile,
                                                     StringRef paramType, ArrayRef<PathStep> steps,
                                                     const DataModel &model, std::string &why,
                                                     unsigned maxFiles) {
  auto texts = collectFiles(files, startFile, maxFiles);
  if (texts.empty()) {
    why = "cannot read " + startFile.str() + " from the source";
    return {};
  }
  Defs d;
  for (auto &[p, t] : texts)
    collectDefs(p, t, d);
  Layouter L(d, model);
  // The parameter's pointee: "struct foo *" or "foo_t *".
  TypeInfo pt = L.typeOf(paramType);
  if (!pt.ok || !pt.pointer) {
    why = "the parameter's type '" + paramType.str() + "' is not a known pointer type";
    return {};
  }
  struct Cand {
    std::vector<uint64_t> offsets;
    uint64_t off = 0;        // offset of the current record's start (this level)
    std::string recordKey;   // the record the next step looks in
    std::string prefix;      // inside an inline nested record: its member name
    TypeInfo type;           // the type reached so far
    std::string assumed, file;
    unsigned bitSize = 0, bitStart = 0;
    uint64_t bytes = 0;
  };
  std::vector<Cand> cands;
  {
    std::string key = L.recordKey(pt.pointee);
    if (key.empty()) {
      why = "the parameter does not point to a struct the source defines";
      return {};
    }
    Cand c;
    c.recordKey = key;
    cands.push_back(c);
  }
  for (size_t si = 0; si < steps.size(); ++si) {
    const PathStep &st = steps[si];
    std::vector<Cand> next;
    for (Cand c : cands) {
      if (si > 0) {
        if (st.arrow) {
          // Through the pointer the previous member holds: a new load.
          if (!c.type.pointer) {
            why = "'->" + st.name + "' after a member that is not a pointer";
            return {};
          }
          std::string key = L.recordKey(c.type.pointee);
          if (key.empty()) {
            why = "'->" + st.name + "' through a pointer to '" + c.type.pointee + "', not a struct";
            return {};
          }
          c.offsets.push_back(c.off);
          c.off = 0;
          c.recordKey = key;
          c.prefix.clear();
        } else if (c.type.record == "<nested>") {
          // into an inline nested record: its members are flattened into
          // the outer one ("hdr.len", offsets from the outer start)
        } else if (!c.type.record.empty() && !c.type.pointer) {
          // into a struct member by value: its own layout, from its start
          c.recordKey = c.type.record;
          c.prefix.clear();
        } else {
          why = "'." + st.name + "' after a member that is not a struct";
          return {};
        }
      }
      std::string want = c.prefix.empty() ? st.name : c.prefix + "." + st.name;
      auto ls = L.layouts(c.recordKey);
      if (ls.empty()) {
        why = "no definition of " + c.recordKey + " in the source";
        return {};
      }
      for (const RecordLayout &l : ls) {
        const Member *found = nullptr;
        for (const Member &mm : l.members)
          if (mm.name == want)
            found = &mm;
        if (!found) {
          why = l.complete ? "no member '" + st.name + "' in " + c.recordKey
                           : "the layout of " + c.recordKey + " stops at " + l.stoppedAt + " before '" +
                                 st.name + "'";
          continue;
        }
        if (found->bitSize && si + 1 != steps.size()) {
          why = "'" + st.name + "' is a bitfield";
          continue;
        }
        Cand n = c;
        n.bitSize = found->bitSize;
        n.bitStart = found->bitStart;
        n.bytes = found->bytes;
        n.type = found->type;
        if (found->type.record == "<nested>") {
          // flattened children carry offsets from the outer start
          n.prefix = want;
        } else {
          n.off += found->offset;
          n.prefix.clear();
        }
        if (!l.assumed.empty())
          n.assumed += (n.assumed.empty() ? "" : "; ") + l.assumed;
        auto fo = d.fileOf.find(c.recordKey);
        n.file = fo == d.fileOf.end() ? n.file : fo->second;
        next.push_back(std::move(n));
      }
    }
    if (next.empty())
      return {};
    cands = std::move(next);
  }
  std::vector<FieldLayout> out;
  for (Cand &c : cands) {
    bool scalar = c.type.ok && c.type.size && c.type.size <= 8 && c.type.record.empty() && c.bytes <= 8;
    if (!scalar && !c.bytes) {
      why = "the field is not a number or a pointer";
      continue;
    }
    FieldLayout f;
    f.offsets = c.offsets;
    f.offsets.push_back(c.off);
    f.bytes = scalar ? c.type.size : 0; // 0: an aggregate (only sizeof is usable)
    f.bits = c.bitSize;
    f.bitOffset = c.bitStart;
    f.totalBytes = c.bytes;
    f.isSigned = c.type.isSigned;
    f.type = c.type.name.empty() ? (c.type.pointer ? "pointer" : "?") : c.type.name;
    f.source = "computed from " + (c.file.empty() ? startFile.str() : c.file) + ", " + model.name;
    f.assumed = c.assumed;
    if (!c.assumed.empty())
      f.source += ", assuming " + c.assumed;
    // Identical candidates (the #if did not move this field) once.
    bool dup = llvm::any_of(out, [&](const FieldLayout &o) {
      return o.offsets == f.offsets && o.bytes == f.bytes && o.isSigned == f.isSigned;
    });
    if (!dup)
      out.push_back(std::move(f));
  }
  if (out.size() > 1)
    for (FieldLayout &f : out)
      f.source += " (one of " + std::to_string(out.size()) + " layouts)";
  return out;
}

SourceProvider service::sourceProviderFor(StringRef fixUrl, StringRef localDir) {
  if (!localDir.empty()) {
    std::string root = localDir.str();
    return [root](StringRef path) -> std::optional<std::string> {
      if (path.contains("..") || path.starts_with("/"))
        return std::nullopt;
      auto buf = MemoryBuffer::getFile(root + "/" + path.str(), /*IsText=*/true);
      if (!buf || (*buf)->getBufferSize() > (2u << 20))
        return std::nullopt;
      return (*buf)->getBuffer().str();
    };
  }
  // Raw files at the fix commit.
  std::string base, suffix;
  StringRef u = fixUrl.take_until([](char c) { return c == '#'; });
  if (u.starts_with("https://github.com/") && u.contains("/commit/")) {
    auto [repo, sha] = u.split("/commit/");
    base = (repo + "/raw/" + sha.take_until([](char c) { return c == '/' || c == '?'; }) + "/").str();
  } else if (u.starts_with("https://gitlab.com/") && u.contains("/-/commit/")) {
    auto [repo, sha] = u.split("/-/commit/");
    base = (repo + "/-/raw/" + sha.take_until([](char c) { return c == '/' || c == '?'; }) + "/").str();
  } else if (u.starts_with("https://git.kernel.org/") && u.contains("/commit/") && u.contains("id=")) {
    auto [repo, rest] = u.split("/commit/");
    base = (repo + "/plain/").str();
    suffix = "?id=" + rest.split("id=").second.take_until([](char c) { return c == '&'; }).str();
  } else {
    return [](StringRef) -> std::optional<std::string> { return std::nullopt; };
  }
  auto cache = std::make_shared<std::map<std::string, std::optional<std::string>>>();
  auto mu = std::make_shared<std::mutex>();
  return [base, suffix, cache, mu](StringRef path) -> std::optional<std::string> {
    if (path.contains("..") || path.starts_with("/"))
      return std::nullopt;
    std::string url = base + path.str() + suffix;
    {
      std::lock_guard<std::mutex> g(*mu);
      if (auto it = cache->find(url); it != cache->end())
        return it->second;
    }
    std::optional<std::string> text;
    if (auto t = fetchUrl(url, 2u << 20))
      text = std::move(*t);
    else
      consumeError(t.takeError());
    std::lock_guard<std::mutex> g(*mu);
    (*cache)[url] = text;
    return text;
  };
}
