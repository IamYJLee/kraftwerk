//===- Parser.cpp - JavaScript lexer and parser ---------------------------===//
//
// See Parser.h. The lexer scans one token at a time and the parser asks it to
// rescan where the grammar decides the token (a `/` that starts a regular
// expression, a `}` that continues a template). Arrow functions and
// destructuring assignments are parsed as expressions first and converted to
// patterns when the `=>` or `=` shows what they were (the cover grammar).
// Errors are thrown as ParseFailure and become an llvm::Error in parse().
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/JS/Parser.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/thread.h"

#include <cmath>

using namespace kraftwerk::js;
using namespace llvm;

namespace {

struct ParseFailure {
  uint32_t pos;
  std::string message;
};

[[noreturn]] void fail(uint32_t pos, std::string msg) { throw ParseFailure{pos, std::move(msg)}; }

//===----------------------------------------------------------------------===//
// Characters
//===----------------------------------------------------------------------===//

bool isLineTerminator(uint32_t c) { return c == '\n' || c == '\r' || c == 0x2028 || c == 0x2029; }

bool isWhitespace(uint32_t c) {
  return c == '\t' || c == 0xB || c == 0xC || c == ' ' || c == 0xA0 || c == 0xFEFF || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Non-ASCII letters count as identifier characters except whitespace and
// line terminators (a superset of ID_Start/ID_Continue; obfuscated code uses
// only letters there).
bool isIdStart(uint32_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '$' || c == '_' ||
         (c >= 0x80 && !isWhitespace(c) && !isLineTerminator(c));
}
bool isIdPart(uint32_t c) { return isIdStart(c) || (c >= '0' && c <= '9') || c == 0x200C || c == 0x200D; }

int hexVal(uint32_t c) {
  if (c >= '0' && c <= '9')
    return int(c - '0');
  if (c >= 'a' && c <= 'f')
    return int(c - 'a' + 10);
  if (c >= 'A' && c <= 'F')
    return int(c - 'A' + 10);
  return -1;
}

void appendCodePoint(std::u16string &s, uint32_t cp) {
  if (cp >= 0x10000) {
    cp -= 0x10000;
    s += char16_t(0xD800 + (cp >> 10));
    s += char16_t(0xDC00 + (cp & 0x3FF));
  } else {
    s += char16_t(cp);
  }
}

void appendUTF8(std::string &s, uint32_t cp) {
  std::u16string u;
  appendCodePoint(u, cp);
  s += toUTF8(u);
}

//===----------------------------------------------------------------------===//
// Lexer
//===----------------------------------------------------------------------===//

enum class Tok : uint8_t { End, Name, PrivateName, Num, BigInt, String, Template, Regex, Punct };

struct Token {
  Tok type = Tok::End;
  uint32_t start = 0, end = 0;
  bool nlBefore = false;
  bool escaped = false;       // a name written with \u escapes (never a keyword)
  bool legacyOctal = false;   // 017 or "\17"
  bool templateTail = false;  // a template part that ends with `
  bool cookedInvalid = false; // a template part with a bad escape
  std::string text;           // Name / PrivateName (decoded), Punct, Template raw
  std::u16string str;         // String value, Template cooked, BigInt decimal digits
  double num = 0;
};

class Lexer {
public:
  explicit Lexer(StringRef src) : src(src) {
    if (src.starts_with("#!")) // hashbang
      while (pos < src.size() && !isLineTerminator(cpAt(pos)))
        advanceCp();
  }

  Token next() {
    Token t;
    t.nlBefore = skipSpace();
    t.start = uint32_t(pos);
    if (pos >= src.size()) {
      t.type = Tok::End;
      t.end = t.start;
      return t;
    }
    uint32_t c = cpAt(pos);
    if (isIdStart(c) || c == '\\') {
      t.type = Tok::Name;
      t.text = identifier(t.escaped);
    } else if (c == '#') {
      ++pos;
      if (pos >= src.size() || !(isIdStart(cpAt(pos)) || cpAt(pos) == '\\'))
        fail(t.start, "'#' must start a private name");
      t.type = Tok::PrivateName;
      t.text = identifier(t.escaped);
    } else if ((c >= '0' && c <= '9') || (c == '.' && pos + 1 < src.size() && isDigit(src[pos + 1]))) {
      number(t);
    } else if (c == '"' || c == '\'') {
      string(t, char(c));
    } else if (c == '`') {
      ++pos;
      templatePart(t);
    } else {
      punct(t);
    }
    t.end = uint32_t(pos);
    return t;
  }

  /// The `/` or `/=` at `start` begins a regular expression literal.
  Token rescanRegex(const Token &slash) {
    Token t;
    t.nlBefore = slash.nlBefore;
    t.start = slash.start;
    pos = slash.start + 1;
    bool inClass = false;
    while (true) {
      if (pos >= src.size() || isLineTerminator(cpAt(pos)))
        fail(t.start, "unterminated regular expression");
      char c = src[pos];
      if (c == '\\') {
        advanceCp();
        if (pos >= src.size() || isLineTerminator(cpAt(pos)))
          fail(t.start, "unterminated regular expression");
        advanceCp();
        continue;
      }
      if (c == '[')
        inClass = true;
      else if (c == ']')
        inClass = false;
      else if (c == '/' && !inClass)
        break;
      advanceCp();
    }
    ++pos; // the closing /
    while (pos < src.size() && isIdPart(cpAt(pos)))
      advanceCp();
    t.type = Tok::Regex;
    t.end = uint32_t(pos);
    t.text = src.slice(t.start, t.end).str();
    return t;
  }

  /// The `}` at `start` closes a template substitution: scan the next part.
  Token rescanTemplate(const Token &brace) {
    Token t;
    t.start = brace.start;
    pos = brace.start + 1;
    templatePart(t);
    t.end = uint32_t(pos);
    return t;
  }

  size_t pos = 0;

private:
  StringRef src;

  static bool isDigit(char c) { return c >= '0' && c <= '9'; }

  /// The code point at byte `i` (bad UTF-8: the byte itself).
  uint32_t cpAt(size_t i, int *lenOut = nullptr) const {
    unsigned char c = src[i];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    uint32_t cp = c;
    if (len > 1) {
      if (i + len > src.size()) {
        len = 1;
      } else {
        cp = c & (0xFF >> (len + 1));
        for (int k = 1; k < len; ++k) {
          unsigned char cc = src[i + k];
          if ((cc & 0xC0) != 0x80) {
            len = 1;
            cp = c;
            break;
          }
          cp = (cp << 6) | (cc & 0x3F);
        }
      }
    }
    if (lenOut)
      *lenOut = len;
    return cp;
  }
  void advanceCp() {
    int len;
    cpAt(pos, &len);
    pos += len;
  }

  /// Skips whitespace and comments; true if a line terminator was crossed.
  bool skipSpace() {
    bool nl = false;
    while (pos < src.size()) {
      int len;
      uint32_t c = cpAt(pos, &len);
      if (isWhitespace(c)) {
        pos += len;
      } else if (isLineTerminator(c)) {
        nl = true;
        pos += len;
      } else if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '/') {
        while (pos < src.size() && !isLineTerminator(cpAt(pos)))
          advanceCp();
      } else if (c == '/' && pos + 1 < src.size() && src[pos + 1] == '*') {
        size_t start = pos;
        size_t e = src.find("*/", pos + 2);
        if (e == StringRef::npos)
          fail(uint32_t(start), "unterminated comment");
        for (size_t i = pos + 2; i < e;) {
          int l;
          if (isLineTerminator(cpAt(i, &l)))
            nl = true;
          i += l;
        }
        pos = e + 2;
      } else {
        break;
      }
    }
    return nl;
  }

  uint32_t unicodeEscape(size_t at) {
    // after "\u": XXXX or {X...}
    if (pos < src.size() && src[pos] == '{') {
      ++pos;
      uint32_t v = 0;
      size_t digits = 0;
      while (pos < src.size() && src[pos] != '}') {
        int h = hexVal(uint8_t(src[pos]));
        if (h < 0)
          fail(uint32_t(at), "bad \\u{...} escape");
        v = v * 16 + uint32_t(h);
        if (v > 0x10FFFF)
          fail(uint32_t(at), "\\u{...} escape above 0x10FFFF");
        ++pos;
        ++digits;
      }
      if (pos >= src.size() || !digits)
        fail(uint32_t(at), "bad \\u{...} escape");
      ++pos;
      return v;
    }
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      if (pos >= src.size() || hexVal(uint8_t(src[pos])) < 0)
        fail(uint32_t(at), "bad \\u escape");
      v = v * 16 + uint32_t(hexVal(uint8_t(src[pos++])));
    }
    return v;
  }

  std::string identifier(bool &escaped) {
    std::string out;
    bool first = true;
    while (pos < src.size()) {
      int len;
      uint32_t c = cpAt(pos, &len);
      if (c == '\\') {
        size_t at = pos;
        if (pos + 1 >= src.size() || src[pos + 1] != 'u')
          fail(uint32_t(at), "bad escape in an identifier");
        pos += 2;
        uint32_t v = unicodeEscape(at);
        if (first ? !isIdStart(v) : !isIdPart(v))
          fail(uint32_t(at), "escape is not an identifier character");
        appendUTF8(out, v);
        escaped = true;
      } else if (first ? isIdStart(c) : isIdPart(c)) {
        out.append(src.data() + pos, len);
        pos += len;
      } else {
        break;
      }
      first = false;
    }
    return out;
  }

  void number(Token &t) {
    size_t start = pos;
    auto digitsWith = [&](auto ok) {
      std::string d;
      bool lastSep = true;
      while (pos < src.size() && (ok(src[pos]) || src[pos] == '_')) {
        if (src[pos] == '_') {
          if (lastSep)
            fail(uint32_t(pos), "misplaced numeric separator");
          lastSep = true;
        } else {
          d += src[pos];
          lastSep = false;
        }
        ++pos;
      }
      if (!d.empty() && lastSep)
        fail(uint32_t(pos - 1), "misplaced numeric separator");
      return d;
    };
    auto finishNoIdent = [&] {
      if (pos < src.size() && (isIdStart(cpAt(pos)) || isDigit(src[pos])))
        fail(uint32_t(pos), "identifier right after a number");
    };
    auto radixValue = [&](const std::string &d, unsigned radix) {
      if (d.empty())
        fail(uint32_t(start), "missing digits");
      APInt v(unsigned(d.size() * 4 + 2), d, uint8_t(radix));
      return v;
    };
    char c0 = src[pos];
    char c1 = pos + 1 < src.size() ? char(src[pos + 1] | 0x20) : 0;
    if (c0 == '0' && (c1 == 'x' || c1 == 'o' || c1 == 'b')) {
      pos += 2;
      unsigned radix = c1 == 'x' ? 16 : c1 == 'o' ? 8 : 2;
      std::string d = digitsWith([&](char c) {
        return radix == 16 ? hexVal(uint8_t(c)) >= 0 : radix == 8 ? (c >= '0' && c <= '7') : (c == '0' || c == '1');
      });
      APInt v = radixValue(d, radix);
      if (pos < src.size() && src[pos] == 'n') {
        ++pos;
        t.type = Tok::BigInt;
        SmallString<64> dec;
        v.toString(dec, 10, false);
        for (char c : dec)
          t.str += char16_t(c);
      } else {
        t.type = Tok::Num;
        APFloat f(APFloat::IEEEdouble());
        (void)f.convertFromAPInt(v, false, APFloat::rmNearestTiesToEven);
        t.num = f.convertToDouble();
      }
      finishNoIdent();
      return;
    }
    // Legacy octal (017) or a decimal with a leading zero (089).
    if (c0 == '0' && pos + 1 < src.size() && isDigit(src[pos + 1])) {
      size_t e = pos + 1;
      bool octal = true;
      while (e < src.size() && isDigit(src[e])) {
        if (src[e] > '7')
          octal = false;
        ++e;
      }
      if (octal) {
        std::string d = src.slice(pos + 1, e).str();
        pos = e;
        t.type = Tok::Num;
        t.legacyOctal = true;
        t.num = radixValue(d, 8).roundToDouble(false);
        finishNoIdent();
        return;
      }
    }
    std::string text = digitsWith([](char c) { return isDigit(c); });
    bool isInt = true;
    if (pos < src.size() && src[pos] == 'n' && !text.empty()) {
      ++pos;
      t.type = Tok::BigInt;
      APInt v = radixValue(text, 10);
      SmallString<64> dec;
      v.toString(dec, 10, false);
      for (char c : dec)
        t.str += char16_t(c);
      finishNoIdent();
      return;
    }
    if (pos < src.size() && src[pos] == '.') {
      isInt = false;
      ++pos;
      text += '.';
      text += digitsWith([](char c) { return isDigit(c); });
    }
    if (pos < src.size() && (src[pos] | 0x20) == 'e') {
      size_t save = pos;
      ++pos;
      std::string e = "e";
      if (pos < src.size() && (src[pos] == '+' || src[pos] == '-'))
        e += src[pos++];
      std::string d = digitsWith([](char c) { return isDigit(c); });
      if (d.empty()) {
        pos = save;
        fail(uint32_t(save), "missing exponent digits");
      }
      text += e + d;
      isInt = false;
    }
    (void)isInt;
    t.type = Tok::Num;
    if (text.empty() || text == ".")
      fail(uint32_t(start), "bad number");
    APFloat f(APFloat::IEEEdouble());
    auto st = f.convertFromString(text[0] == '.' ? "0" + text : text, APFloat::rmNearestTiesToEven);
    if (!st)
      consumeError(st.takeError());
    t.num = f.convertToDouble();
    finishNoIdent();
  }

  /// One escape after the backslash at `at`, appended to `out`. In strings
  /// legacy octal escapes are allowed; in templates a bad escape sets
  /// `invalid` instead of failing.
  void escape(size_t at, std::u16string &out, bool inTemplate, bool &invalid, bool &octal) {
    if (pos >= src.size())
      fail(uint32_t(at), "unterminated string");
    int len;
    uint32_t c = cpAt(pos, &len);
    pos += len;
    switch (c) {
    case 'n': out += u'\n'; return;
    case 't': out += u'\t'; return;
    case 'r': out += u'\r'; return;
    case 'b': out += u'\b'; return;
    case 'f': out += u'\f'; return;
    case 'v': out += u'\v'; return;
    case '\r':
      if (pos < src.size() && src[pos] == '\n')
        ++pos;
      return; // line continuation
    case '\n':
    case 0x2028:
    case 0x2029:
      return;
    case 'x': {
      int h1 = pos < src.size() ? hexVal(uint8_t(src[pos])) : -1;
      int h2 = pos + 1 < src.size() ? hexVal(uint8_t(src[pos + 1])) : -1;
      if (h1 < 0 || h2 < 0) {
        if (inTemplate) {
          invalid = true;
          return;
        }
        fail(uint32_t(at), "bad \\x escape");
      }
      pos += 2;
      out += char16_t(h1 * 16 + h2);
      return;
    }
    case 'u': {
      if (inTemplate) {
        size_t save = pos;
        bool ok = true;
        if (pos < src.size() && src[pos] == '{') {
          size_t e = src.find('}', pos);
          ok = e != StringRef::npos && e > pos + 1;
          for (size_t i = pos + 1; ok && i < e; ++i)
            ok = hexVal(uint8_t(src[i])) >= 0;
          if (ok) {
            uint32_t v = 0;
            for (size_t i = pos + 1; i < e && ok; ++i) {
              v = v * 16 + uint32_t(hexVal(uint8_t(src[i])));
              ok = v <= 0x10FFFF;
            }
          }
        } else {
          for (int k = 0; k < 4 && ok; ++k)
            ok = pos + size_t(k) < src.size() && hexVal(uint8_t(src[pos + k])) >= 0;
        }
        if (!ok) {
          invalid = true;
          return;
        }
        pos = save;
      }
      appendCodePoint(out, unicodeEscape(at));
      return;
    }
    default:
      break;
    }
    if (c >= '0' && c <= '7') {
      if (c == '0' && !(pos < src.size() && isDigit(src[pos]))) {
        out += u'\0';
        return;
      }
      if (inTemplate) {
        invalid = true;
        return;
      }
      octal = true;
      // up to three octal digits, value <= 0377
      uint32_t v = c - '0';
      for (int k = 0; k < 2 && pos < src.size() && src[pos] >= '0' && src[pos] <= '7'; ++k) {
        uint32_t nv = v * 8 + uint32_t(src[pos] - '0');
        if (nv > 0377)
          break;
        v = nv;
        ++pos;
      }
      out += char16_t(v);
      return;
    }
    if ((c == '8' || c == '9') && inTemplate) {
      invalid = true;
      return;
    }
    appendCodePoint(out, c); // \8, \9 and identity escapes
  }

  void string(Token &t, char quote) {
    size_t start = pos++;
    t.type = Tok::String;
    while (true) {
      if (pos >= src.size())
        fail(uint32_t(start), "unterminated string");
      int len;
      uint32_t c = cpAt(pos, &len);
      if (c == uint32_t(quote)) {
        ++pos;
        return;
      }
      if (c == '\n' || c == '\r')
        fail(uint32_t(start), "unterminated string");
      if (c == '\\') {
        size_t at = pos++;
        bool invalid = false, octal = false;
        escape(at, t.str, false, invalid, octal);
        t.legacyOctal |= octal;
        continue;
      }
      appendCodePoint(t.str, c);
      pos += len;
    }
  }

  /// From after ` or }: up to ` (tail) or ${ (head / middle).
  void templatePart(Token &t) {
    t.type = Tok::Template;
    size_t start = pos;
    std::string raw;
    while (true) {
      if (pos >= src.size())
        fail(uint32_t(start), "unterminated template");
      int len;
      uint32_t c = cpAt(pos, &len);
      if (c == '`') {
        raw += src.slice(start, pos).str();
        ++pos;
        t.templateTail = true;
        break;
      }
      if (c == '$' && pos + 1 < src.size() && src[pos + 1] == '{') {
        raw += src.slice(start, pos).str();
        pos += 2;
        break;
      }
      if (c == '\\') {
        size_t at = pos++;
        bool invalid = false, octal = false;
        escape(at, t.str, true, invalid, octal);
        if (invalid)
          t.cookedInvalid = true;
        continue;
      }
      if (c == '\r') { // CR and CRLF are LF in the cooked value
        t.str += u'\n';
        pos += (pos + 1 < src.size() && src[pos + 1] == '\n') ? 2 : 1;
        continue;
      }
      appendCodePoint(t.str, c);
      pos += len;
    }
    // The raw text: CRLF and CR normalized to LF.
    std::string norm;
    for (size_t i = 0; i < raw.size(); ++i) {
      if (raw[i] == '\r') {
        norm += '\n';
        if (i + 1 < raw.size() && raw[i + 1] == '\n')
          ++i;
      } else {
        norm += raw[i];
      }
    }
    t.text = std::move(norm);
    if (t.cookedInvalid)
      t.str.clear();
  }

  void punct(Token &t) {
    static const char *const ops[] = {
        ">>>=", "...", "===", "!==", "**=", "<<=", ">>=", ">>>", "&&=", "||=", "?\?=", "=>", "==", "!=",
        "<=",   ">=",  "&&",  "||",  "??",  "?.",  "++",  "--",  "+=",  "-=",  "*=",  "/=", "%=", "&=",
        "|=",   "^=",  "<<",  ">>",  "**",  "{",   "}",   "(",   ")",   "[",   "]",   ";",  ",",  "<",
        ">",    "+",   "-",   "*",   "/",   "%",   "&",   "|",   "^",   "!",   "~",   "?",  ":",  "=",
        ".",    "@"};
    StringRef rest = src.drop_front(pos);
    for (const char *op : ops) {
      if (!rest.starts_with(op))
        continue;
      // a?.5:b is a conditional, not optional chaining
      if (StringRef(op) == "?." && rest.size() > 2 && isDigit(rest[2]))
        continue;
      t.type = Tok::Punct;
      t.text = op;
      pos += strlen(op);
      return;
    }
    fail(uint32_t(pos), formatv("unexpected character U+{0:X-4}", cpAt(pos)).str());
  }
};

//===----------------------------------------------------------------------===//
// Parser
//===----------------------------------------------------------------------===//

bool isReservedAlways(StringRef n) {
  return StringSwitch<bool>(n)
      .Cases({"break", "case", "catch", "class", "const", "continue"}, true)
      .Cases({"debugger", "default", "delete", "do", "else", "export"}, true)
      .Cases({"extends", "false", "finally", "for", "function", "if"}, true)
      .Cases({"import", "in", "instanceof", "new", "null", "return"}, true)
      .Cases({"super", "switch", "this", "throw", "true", "try"}, true)
      .Cases({"typeof", "var", "void", "while", "with", "enum"}, true)
      .Default(false);
}

bool isReservedStrict(StringRef n) {
  return StringSwitch<bool>(n)
      .Cases({"implements", "interface", "let", "package", "private", "protected"}, true)
      .Cases({"public", "static", "yield"}, true)
      .Default(false);
}

class Parser {
public:
  Parser(StringRef src, const ParseOptions &opts, AST &ast) : lex(src), opts(opts), ast(ast) {
    strict = opts.module;
    module = opts.module;
    next();
  }

  Node *program() {
    Node *p = ast.make(NodeType::Program, 0);
    p->str = module ? "module" : "script";
    topLevel = true;
    directives(p->list);
    while (tok.type != Tok::End)
      p->list.push_back(statementListItem());
    p->start = 0;
    p->end = uint32_t(ast.source.size());
    return p;
  }

private:
  Lexer lex;
  const ParseOptions &opts;
  AST &ast;
  Token tok;
  uint32_t prevEnd = 0;
  unsigned depth = 0;
  // context
  bool strict = false, module = false, inFunction = false, inGenerator = false, inAsync = false;
  bool allowIn = true, topLevel = false, inClassFieldInit = false;

  struct DepthGuard {
    Parser &p;
    explicit DepthGuard(Parser &p) : p(p) {
      if (++p.depth > p.opts.maxDepth)
        fail(p.tok.start, "nested too deeply");
    }
    ~DepthGuard() { --p.depth; }
  };

  // --- tokens ---

  void next() {
    prevEnd = tok.end;
    tok = lex.next();
  }
  Token peekToken() {
    Lexer save = lex;
    Token t = lex.next();
    lex = save;
    return t;
  }
  bool isP(StringRef p) const { return tok.type == Tok::Punct && tok.text == p; }
  static bool isP(const Token &t, StringRef p) { return t.type == Tok::Punct && t.text == p; }
  bool isName(StringRef n) const { return tok.type == Tok::Name && !tok.escaped && tok.text == n; }
  static bool isName(const Token &t, StringRef n) { return t.type == Tok::Name && !t.escaped && t.text == n; }
  bool eatP(StringRef p) {
    if (!isP(p))
      return false;
    next();
    return true;
  }
  bool eatName(StringRef n) {
    if (!isName(n))
      return false;
    next();
    return true;
  }
  std::string describe(const Token &t) const {
    switch (t.type) {
    case Tok::End: return "end of input";
    case Tok::Name: return "'" + t.text + "'";
    case Tok::PrivateName: return "'#" + t.text + "'";
    case Tok::Num: case Tok::BigInt: return "a number";
    case Tok::String: return "a string";
    case Tok::Template: return "a template";
    case Tok::Regex: return "a regular expression";
    case Tok::Punct: return "'" + t.text + "'";
    }
    return "?";
  }
  [[noreturn]] void unexpected(StringRef expected = "") {
    fail(tok.start, "unexpected " + describe(tok) + (expected.empty() ? "" : ", expected " + expected.str()));
  }
  void expectP(StringRef p) {
    if (!eatP(p))
      unexpected("'" + p.str() + "'");
  }
  void semicolon() {
    if (eatP(";"))
      return;
    if (isP("}") || tok.type == Tok::End || tok.nlBefore)
      return; // automatic semicolon insertion
    unexpected("';'");
  }

  Node *make(NodeType t, uint32_t start) { return ast.make(t, start); }
  Node *finish(Node *n) {
    n->end = prevEnd;
    return n;
  }

  bool isReserved(StringRef n) const {
    if (isReservedAlways(n))
      return true;
    if (strict && isReservedStrict(n))
      return true;
    if (n == "yield" && inGenerator)
      return true;
    if (n == "await" && (inAsync || module))
      return true;
    return false;
  }
  /// A name usable as an identifier reference or binding here.
  bool isIdentifierToken(const Token &t) const {
    if (t.type != Tok::Name)
      return false;
    return t.escaped ? !isReservedAlways(t.text) : !isReserved(t.text);
  }

  Node *identifier() {
    if (!isIdentifierToken(tok))
      unexpected("an identifier");
    Node *id = make(NodeType::Identifier, tok.start);
    id->str = tok.text;
    next();
    return finish(id);
  }
  /// Any name (property names, after `.`).
  Node *identifierName() {
    if (tok.type != Tok::Name)
      unexpected("a name");
    Node *id = make(NodeType::Identifier, tok.start);
    id->str = tok.text;
    next();
    return finish(id);
  }

  // --- statements ---

  /// The directive prologue of a program or function body.
  void directives(std::vector<Node *> &body) {
    while (tok.type == Tok::String) {
      Token str = tok;
      Node *s = statementListItem();
      body.push_back(s);
      if (!s->is(NodeType::ExpressionStatement) || !s->a->is(NodeType::Literal) || s->a->has(kParenthesized) ||
          s->a->start != str.start || s->a->end != str.end)
        return;
      s->flags |= kDirective;
      s->str = ast.source.substr(str.start + 1, str.end - str.start - 2);
      if (s->str == "use strict")
        strict = true;
    }
  }

  bool letStartsDeclaration() {
    if (!isName("let"))
      return false;
    Token n = peekToken();
    if (isP(n, "[") || isP(n, "{"))
      return true;
    return n.type == Tok::Name && !(n.text == "in" || n.text == "instanceof") &&
           !(n.text == "of" && false);
  }

  Node *statementListItem() {
    DepthGuard g(*this);
    if (isName("function"))
      return functionDeclaration(tok.start, false, false);
    if (isName("async")) {
      Token n = peekToken();
      if (isName(n, "function") && !n.nlBefore) {
        uint32_t start = tok.start;
        next();
        return functionDeclaration(start, true, false);
      }
    }
    if (isName("class"))
      return classNode(true, false);
    if (isName("const") || letStartsDeclaration()) {
      Node *d = variableDeclaration(true);
      semicolon();
      return finish(d);
    }
    if (isName("import") && module) {
      Token n = peekToken();
      if (!isP(n, "(") && !isP(n, "."))
        return importDeclaration();
    }
    if (isName("export") && module)
      return exportDeclaration();
    return statement();
  }

  Node *statement() {
    DepthGuard g(*this);
    uint32_t start = tok.start;
    if (isP("{"))
      return block();
    if (isP(";")) {
      next();
      return finish(make(NodeType::EmptyStatement, start));
    }
    if (tok.type == Tok::Name && !tok.escaped) {
      StringRef k = tok.text;
      if (k == "var") {
        Node *d = variableDeclaration(true);
        semicolon();
        return finish(d);
      }
      if (k == "if") {
        next();
        Node *n = make(NodeType::IfStatement, start);
        expectP("(");
        n->a = expression();
        expectP(")");
        n->b = statement();
        if (eatName("else"))
          n->c = statement();
        return finish(n);
      }
      if (k == "for")
        return forStatement();
      if (k == "while") {
        next();
        Node *n = make(NodeType::WhileStatement, start);
        expectP("(");
        n->a = expression();
        expectP(")");
        n->d = statement();
        return finish(n);
      }
      if (k == "do") {
        next();
        Node *n = make(NodeType::DoWhileStatement, start);
        n->d = statement();
        if (!eatName("while"))
          unexpected("'while'");
        expectP("(");
        n->a = expression();
        expectP(")");
        eatP(";"); // optional even on the same line
        return finish(n);
      }
      if (k == "continue" || k == "break") {
        bool isBreak = k == "break";
        next();
        Node *n = make(isBreak ? NodeType::BreakStatement : NodeType::ContinueStatement, start);
        if (tok.type == Tok::Name && !tok.nlBefore && !isP(";"))
          n->a = identifier();
        semicolon();
        return finish(n);
      }
      if (k == "return") {
        next();
        Node *n = make(NodeType::ReturnStatement, start);
        if (!isP(";") && !isP("}") && tok.type != Tok::End && !tok.nlBefore)
          n->a = expression();
        semicolon();
        return finish(n);
      }
      if (k == "with") {
        next();
        Node *n = make(NodeType::WithStatement, start);
        expectP("(");
        n->a = expression();
        expectP(")");
        n->d = statement();
        return finish(n);
      }
      if (k == "switch")
        return switchStatement();
      if (k == "throw") {
        next();
        if (tok.nlBefore)
          fail(tok.start, "no line break allowed after 'throw'");
        Node *n = make(NodeType::ThrowStatement, start);
        n->a = expression();
        semicolon();
        return finish(n);
      }
      if (k == "try")
        return tryStatement();
      if (k == "debugger") {
        next();
        semicolon();
        return finish(make(NodeType::DebuggerStatement, start));
      }
      if (k == "function") // sloppy-mode function in statement position
        return functionDeclaration(start, false, false);
      if (k == "class")
        return classNode(true, false);
      // label: statement
      if (isIdentifierToken(tok)) {
        Token n = peekToken();
        if (isP(n, ":")) {
          Node *l = make(NodeType::LabeledStatement, start);
          l->a = identifier();
          expectP(":");
          l->d = isName("function") ? functionDeclaration(tok.start, false, false) : statement();
          return finish(l);
        }
      }
    }
    Node *n = make(NodeType::ExpressionStatement, start);
    n->a = expression();
    semicolon();
    return finish(n);
  }

  Node *block() {
    Node *b = make(NodeType::BlockStatement, tok.start);
    expectP("{");
    while (!isP("}")) {
      if (tok.type == Tok::End)
        unexpected("'}'");
      b->list.push_back(statementListItem());
    }
    next();
    return finish(b);
  }

  /// var / let / const with its declarators (no semicolon).
  Node *variableDeclaration(bool needInit) {
    Node *d = make(NodeType::VariableDeclaration, tok.start);
    d->str = tok.text;
    next();
    do {
      Node *v = make(NodeType::VariableDeclarator, tok.start);
      v->a = bindingTarget();
      if (eatP("="))
        v->b = assignment();
      (void)needInit;
      d->list.push_back(finish(v));
    } while (eatP(","));
    return d;
  }

  Node *forStatement() {
    uint32_t start = tok.start;
    next();
    bool isAwait = false;
    if (isName("await")) {
      isAwait = true;
      next();
    }
    expectP("(");
    Node *init = nullptr;
    bool saveIn = allowIn;
    allowIn = false;
    if (isP(";")) {
      // no init
    } else if (isName("var") || isName("const") || letStartsDeclaration()) {
      init = finish(variableDeclaration(false));
    } else {
      bool startsWithLet = isName("let");
      bool startsWithAsync = isName("async") && !tok.escaped;
      init = expression();
      (void)startsWithLet;
      (void)startsWithAsync;
    }
    allowIn = saveIn;
    if (init && (isName("of") || isName("in"))) {
      bool of = isName("of");
      next();
      Node *n = make(of ? NodeType::ForOfStatement : NodeType::ForInStatement, start);
      if (isAwait)
        n->flags |= kAwait;
      n->a = init->is(NodeType::VariableDeclaration) ? init : toAssignTarget(init);
      n->b = of ? assignment() : expression();
      expectP(")");
      n->d = statement();
      return finish(n);
    }
    Node *n = make(NodeType::ForStatement, start);
    n->a = init;
    expectP(";");
    if (!isP(";"))
      n->b = expression();
    expectP(";");
    if (!isP(")"))
      n->c = expression();
    expectP(")");
    n->d = statement();
    return finish(n);
  }

  Node *switchStatement() {
    Node *s = make(NodeType::SwitchStatement, tok.start);
    next();
    expectP("(");
    s->a = expression();
    expectP(")");
    expectP("{");
    while (!eatP("}")) {
      Node *c = make(NodeType::SwitchCase, tok.start);
      if (eatName("case")) {
        c->a = expression();
      } else if (!eatName("default")) {
        unexpected("'case', 'default' or '}'");
      }
      expectP(":");
      while (!isP("}") && !isName("case") && !isName("default")) {
        if (tok.type == Tok::End)
          unexpected("'}'");
        c->list.push_back(statementListItem());
      }
      s->list.push_back(finish(c));
    }
    return finish(s);
  }

  Node *tryStatement() {
    Node *t = make(NodeType::TryStatement, tok.start);
    next();
    t->a = block();
    if (isName("catch")) {
      Node *c = make(NodeType::CatchClause, tok.start);
      next();
      if (eatP("(")) {
        c->a = bindingTarget();
        expectP(")");
      }
      c->d = block();
      t->b = finish(c);
    }
    if (eatName("finally"))
      t->c = block();
    if (!t->b && !t->c)
      unexpected("'catch' or 'finally'");
    return finish(t);
  }

  // --- functions ---

  struct SavedContext {
    bool inFunction, inGenerator, inAsync, strict, allowIn, topLevel, inClassFieldInit;
  };
  SavedContext saveContext() const {
    return {inFunction, inGenerator, inAsync, strict, allowIn, topLevel, inClassFieldInit};
  }
  void restoreContext(const SavedContext &c) {
    inFunction = c.inFunction;
    inGenerator = c.inGenerator;
    inAsync = c.inAsync;
    strict = c.strict;
    allowIn = c.allowIn;
    topLevel = c.topLevel;
    inClassFieldInit = c.inClassFieldInit;
  }

  Node *functionDeclaration(uint32_t start, bool isAsync, bool isExpression, bool idOptional = false) {
    if (!eatName("function"))
      unexpected("'function'");
    Node *f = make(isExpression ? NodeType::FunctionExpression : NodeType::FunctionDeclaration, start);
    if (isAsync)
      f->flags |= kAsync;
    if (eatP("*"))
      f->flags |= kGenerator;
    if (tok.type == Tok::Name && !isP("(")) {
      // a function expression's name follows its own generator/async-ness
      SavedContext s = saveContext();
      if (isExpression) {
        inGenerator = f->has(kGenerator);
        inAsync = isAsync;
      }
      f->a = identifier();
      restoreContext(s);
    } else if (!isExpression && !idOptional) {
      unexpected("a function name");
    }
    functionRest(f);
    return finish(f);
  }

  /// Parameters and body of `f` (its flags set).
  void functionRest(Node *f) {
    SavedContext s = saveContext();
    inFunction = true;
    inGenerator = f->has(kGenerator);
    inAsync = f->has(kAsync);
    allowIn = true;
    topLevel = false;
    inClassFieldInit = false;
    expectP("(");
    while (!isP(")")) {
      if (isP("...")) {
        Node *r = make(NodeType::RestElement, tok.start);
        next();
        r->a = bindingTarget();
        f->list.push_back(finish(r));
        eatP(",");
        break;
      }
      f->list.push_back(bindingElement());
      if (!isP(")"))
        expectP(",");
    }
    expectP(")");
    f->d = functionBody();
    restoreContext(s);
  }

  Node *functionBody() {
    Node *b = make(NodeType::BlockStatement, tok.start);
    expectP("{");
    bool saveStrict = strict;
    directives(b->list);
    while (!isP("}")) {
      if (tok.type == Tok::End)
        unexpected("'}'");
      b->list.push_back(statementListItem());
    }
    next();
    strict = saveStrict;
    return finish(b);
  }

  // --- patterns ---

  /// A binding target with an optional default.
  Node *bindingElement() {
    uint32_t start = tok.start;
    Node *t = bindingTarget();
    if (isP("=")) {
      next();
      Node *a = make(NodeType::AssignmentPattern, start);
      a->a = t;
      a->b = assignment();
      return finish(a);
    }
    return t;
  }

  Node *bindingTarget() {
    DepthGuard g(*this);
    uint32_t start = tok.start;
    if (isP("[")) {
      next();
      Node *p = make(NodeType::ArrayPattern, start);
      while (!isP("]")) {
        if (isP(",")) {
          next();
          p->list.push_back(nullptr);
          continue;
        }
        if (isP("...")) {
          Node *r = make(NodeType::RestElement, tok.start);
          next();
          r->a = bindingTarget();
          p->list.push_back(finish(r));
        } else {
          p->list.push_back(bindingElement());
        }
        if (!isP("]"))
          expectP(",");
      }
      next();
      return finish(p);
    }
    if (isP("{")) {
      next();
      Node *p = make(NodeType::ObjectPattern, start);
      while (!isP("}")) {
        if (isP("...")) {
          Node *r = make(NodeType::RestElement, tok.start);
          next();
          r->a = identifier();
          p->list.push_back(finish(r));
        } else {
          Node *prop = make(NodeType::Property, tok.start);
          prop->str = "init";
          bool computed = false;
          Token keyTok = tok;
          prop->a = propertyKey(computed, false);
          if (computed)
            prop->flags |= kComputed;
          if (eatP(":")) {
            prop->b = bindingElement();
          } else {
            if (computed || keyTok.type != Tok::Name || !isIdentifierToken(keyTok))
              fail(keyTok.start, "expected ':' after a property name in a pattern");
            prop->flags |= kShorthand;
            Node *id = make(NodeType::Identifier, keyTok.start);
            id->str = keyTok.text;
            id->end = keyTok.end;
            if (isP("=")) {
              next();
              Node *a = make(NodeType::AssignmentPattern, keyTok.start);
              a->a = id;
              a->b = assignment();
              prop->b = finish(a);
            } else {
              prop->b = id;
            }
          }
          p->list.push_back(finish(prop));
        }
        if (!isP("}"))
          expectP(",");
      }
      next();
      return finish(p);
    }
    return identifier();
  }

  /// An expression read under the cover grammar, as an assignment target
  /// or pattern (destructuring assignment, arrow parameters, for-in/of).
  Node *toAssignTarget(Node *e, bool binding = false) {
    switch (e->type) {
    case NodeType::Identifier:
      return e;
    case NodeType::MemberExpression:
      if (binding)
        fail(e->start, "a member expression is not a parameter");
      return e;
    case NodeType::ArrayExpression: {
      e->type = NodeType::ArrayPattern;
      for (size_t i = 0; i < e->list.size(); ++i) {
        Node *el = e->list[i];
        if (!el)
          continue;
        if (el->is(NodeType::SpreadElement)) {
          el->type = NodeType::RestElement;
          el->a = toAssignTarget(el->a, binding);
        } else {
          e->list[i] = toAssignTarget(el, binding);
        }
      }
      return e;
    }
    case NodeType::ObjectExpression: {
      e->type = NodeType::ObjectPattern;
      for (Node *p : e->list) {
        if (p->is(NodeType::SpreadElement)) {
          p->type = NodeType::RestElement;
          p->a = toAssignTarget(p->a, binding);
          continue;
        }
        if (p->has(kMethod) || p->str != "init")
          fail(p->start, "a method is not an assignment target");
        p->b = toAssignTarget(p->b, binding);
      }
      return e;
    }
    case NodeType::AssignmentExpression:
      if (e->str != "=")
        fail(e->start, "invalid assignment target");
      e->type = NodeType::AssignmentPattern;
      e->str.clear();
      e->a = toAssignTarget(e->a, binding);
      return e;
    case NodeType::AssignmentPattern:
      e->a = toAssignTarget(e->a, binding);
      return e;
    case NodeType::ArrayPattern:
    case NodeType::ObjectPattern:
    case NodeType::RestElement:
      return e;
    default:
      fail(e->start, "invalid assignment target");
    }
  }

  // --- expressions ---

  Node *expression() {
    uint32_t start = tok.start;
    Node *e = assignment();
    if (!isP(","))
      return e;
    Node *s = make(NodeType::SequenceExpression, start);
    s->list.push_back(e);
    while (eatP(","))
      s->list.push_back(assignment());
    return finish(s);
  }

  bool startsExpression(const Token &t) const {
    if (t.type == Tok::End)
      return false;
    if (t.type == Tok::Punct)
      return !(t.text == ")" || t.text == "]" || t.text == "}" || t.text == "," || t.text == ";" ||
               t.text == ":" || t.text == "=>" || t.text == "?" || t.text == "=" ||
               (t.text.size() >= 2 && t.text.back() == '=' && t.text != "==" && t.text != "===" &&
                t.text != "!=" && t.text != "!==" && t.text != "<=" && t.text != ">="));
    if (isName(t, "in") || isName(t, "of") || isName(t, "instanceof"))
      return false;
    return true;
  }

  static bool isAssignOp(StringRef p) {
    return StringSwitch<bool>(p)
        .Cases({"=", "+=", "-=", "*=", "/=", "%=", "**="}, true)
        .Cases({"<<=", ">>=", ">>>=", "&=", "|=", "^="}, true)
        .Cases({"&&=", "||=", "?\?="}, true)
        .Default(false);
  }

  Node *assignment() {
    DepthGuard g(*this);
    uint32_t start = tok.start;
    // yield
    if (isName("yield") && inGenerator) {
      next();
      Node *y = make(NodeType::YieldExpression, start);
      if (!tok.nlBefore) {
        if (eatP("*")) {
          y->flags |= kDelegate;
          y->a = assignment();
        } else if (startsExpression(tok)) {
          y->a = assignment();
        }
      }
      return finish(y);
    }
    // async x => ..., x => ...
    if (isName("async")) {
      Token n = peekToken();
      if (n.type == Tok::Name && !n.nlBefore && !isName(n, "function")) {
        Lexer save = lex;
        Token saveTok = tok;
        uint32_t savePrev = prevEnd;
        next();
        if (isIdentifierToken(tok)) {
          Token after = peekToken();
          if (isP(after, "=>") && !after.nlBefore) {
            Node *param = identifier();
            return arrowFunction(start, {param}, true);
          }
        }
        lex = save;
        tok = saveTok;
        prevEnd = savePrev;
      }
    }
    if (isIdentifierToken(tok)) {
      Token n = peekToken();
      if (isP(n, "=>") && !n.nlBefore) {
        Node *param = identifier();
        return arrowFunction(start, {param}, false);
      }
    }
    Node *left = conditional();
    if (left->is(NodeType::ArrowFunctionExpression) && !left->has(kParenthesized))
      return left;
    if (tok.type == Tok::Punct && isAssignOp(tok.text)) {
      std::string op = tok.text;
      if (op == "=")
        left = toAssignTarget(left);
      else if (!left->is(NodeType::Identifier) && !left->is(NodeType::MemberExpression))
        fail(left->start, "invalid assignment target");
      next();
      Node *a = make(NodeType::AssignmentExpression, start);
      a->str = op;
      a->a = left;
      a->b = assignment();
      return finish(a);
    }
    return left;
  }

  Node *conditional() {
    uint32_t start = tok.start;
    Node *test = binary(0);
    if (test->is(NodeType::ArrowFunctionExpression) && !test->has(kParenthesized))
      return test;
    if (!isP("?"))
      return test;
    next();
    Node *c = make(NodeType::ConditionalExpression, start);
    c->a = test;
    bool saveIn = allowIn;
    allowIn = true;
    c->b = assignment();
    allowIn = saveIn;
    expectP(":");
    c->c = assignment();
    return finish(c);
  }

  int binaryPrecedence(const Token &t) const {
    if (t.type == Tok::Name && !t.escaped) {
      if (t.text == "instanceof")
        return 7;
      if (t.text == "in")
        return allowIn ? 7 : -1;
      return -1;
    }
    if (t.type != Tok::Punct)
      return -1;
    return StringSwitch<int>(t.text)
        .Case("??", 1)
        .Case("||", 1)
        .Case("&&", 2)
        .Case("|", 3)
        .Case("^", 4)
        .Case("&", 5)
        .Cases({"==", "!=", "===", "!=="}, 6)
        .Cases({"<", ">", "<=", ">="}, 7)
        .Cases({"<<", ">>", ">>>"}, 8)
        .Cases({"+", "-"}, 9)
        .Cases({"*", "/", "%"}, 10)
        .Case("**", 11)
        .Default(-1);
  }

  Node *binary(int minPrec) {
    uint32_t start = tok.start;
    Node *left;
    // #x in obj
    if (tok.type == Tok::PrivateName && isName(peekToken(), "in")) {
      left = make(NodeType::PrivateIdentifier, tok.start);
      left->str = tok.text;
      next();
      finish(left);
    } else {
      left = unary();
    }
    if (left->is(NodeType::ArrowFunctionExpression) && !left->has(kParenthesized))
      return left;
    while (true) {
      int prec = binaryPrecedence(tok);
      if (prec < 0 || prec <= minPrec)
        break;
      std::string op = tok.text;
      next();
      Node *right = op == "**" ? binary(prec - 1) : binary(prec);
      bool logical = op == "||" || op == "&&" || op == "??";
      Node *b = make(logical ? NodeType::LogicalExpression : NodeType::BinaryExpression, start);
      b->str = op;
      b->a = left;
      b->b = right;
      left = finish(b);
    }
    return left;
  }

  Node *unary() {
    DepthGuard g(*this);
    uint32_t start = tok.start;
    if (tok.type == Tok::Punct &&
        (tok.text == "!" || tok.text == "~" || tok.text == "+" || tok.text == "-")) {
      Node *u = make(NodeType::UnaryExpression, start);
      u->str = tok.text;
      u->flags |= kPrefix;
      next();
      u->a = unary();
      return finish(u);
    }
    if (tok.type == Tok::Name && !tok.escaped &&
        (tok.text == "typeof" || tok.text == "void" || tok.text == "delete")) {
      Node *u = make(NodeType::UnaryExpression, start);
      u->str = tok.text;
      u->flags |= kPrefix;
      next();
      u->a = unary();
      return finish(u);
    }
    if (isName("await") && (inAsync || (module && !inFunction))) {
      next();
      Node *a = make(NodeType::AwaitExpression, start);
      a->a = unary();
      return finish(a);
    }
    if (isP("++") || isP("--")) {
      Node *u = make(NodeType::UpdateExpression, start);
      u->str = tok.text;
      u->flags |= kPrefix;
      next();
      u->a = unary();
      if (!u->a->is(NodeType::Identifier) && !u->a->is(NodeType::MemberExpression))
        fail(u->a->start, "invalid update target");
      return finish(u);
    }
    Node *e = leftHandSide();
    if ((isP("++") || isP("--")) && !tok.nlBefore) {
      if (!e->is(NodeType::Identifier) && !e->is(NodeType::MemberExpression))
        fail(e->start, "invalid update target");
      Node *u = make(NodeType::UpdateExpression, start);
      u->str = tok.text;
      u->a = e;
      next();
      return finish(u);
    }
    return e;
  }

  Node *leftHandSide() {
    uint32_t start = tok.start;
    Node *base;
    if (isName("new")) {
      base = newExpression();
    } else if (isName("super")) {
      base = make(NodeType::Super, start);
      next();
      finish(base);
    } else if (isName("import")) {
      next();
      if (eatP(".")) {
        Node *m = make(NodeType::MetaProperty, start);
        Node *meta = make(NodeType::Identifier, start);
        meta->str = "import";
        meta->end = start + 6;
        m->a = meta;
        m->b = identifierName();
        base = finish(m);
      } else {
        Node *i = make(NodeType::ImportExpression, start);
        expectP("(");
        bool saveIn = allowIn;
        allowIn = true;
        i->a = assignment();
        if (eatP(",") && !isP(")")) {
          i->b = assignment();
          eatP(",");
        }
        allowIn = saveIn;
        expectP(")");
        base = finish(i);
      }
    } else {
      base = primary();
      if (base->is(NodeType::ArrowFunctionExpression) && !base->has(kParenthesized))
        return base;
    }
    return subscripts(base, start, true);
  }

  Node *newExpression() {
    uint32_t start = tok.start;
    next(); // new
    if (eatP(".")) {
      Node *m = make(NodeType::MetaProperty, start);
      Node *meta = make(NodeType::Identifier, start);
      meta->str = "new";
      meta->end = start + 3;
      m->a = meta;
      m->b = identifierName();
      return finish(m);
    }
    uint32_t calleeStart = tok.start;
    Node *callee;
    if (isName("new"))
      callee = newExpression();
    else if (isName("super")) {
      callee = make(NodeType::Super, calleeStart);
      next();
      finish(callee);
    } else if (isName("import"))
      unexpected("a constructor (new import(...) is not allowed)");
    else
      callee = primary();
    callee = subscripts(callee, calleeStart, false);
    Node *n = make(NodeType::NewExpression, start);
    n->a = callee;
    if (isP("("))
      arguments(n->list);
    return finish(n);
  }

  void arguments(std::vector<Node *> &out) {
    expectP("(");
    bool saveIn = allowIn;
    allowIn = true;
    while (!isP(")")) {
      if (isP("...")) {
        Node *s = make(NodeType::SpreadElement, tok.start);
        next();
        s->a = assignment();
        out.push_back(finish(s));
      } else {
        out.push_back(assignment());
      }
      if (!isP(")"))
        expectP(",");
    }
    allowIn = saveIn;
    next();
  }

  Node *subscripts(Node *base, uint32_t start, bool allowCall) {
    bool chain = false;
    bool asyncArrowCandidate = base->is(NodeType::Identifier) && base->str == "async" &&
                               !base->has(kParenthesized) && base->end - base->start == 5;
    while (true) {
      if (isP(".")) {
        next();
        Node *m = make(NodeType::MemberExpression, start);
        m->a = base;
        if (tok.type == Tok::PrivateName) {
          m->b = make(NodeType::PrivateIdentifier, tok.start);
          m->b->str = tok.text;
          next();
          finish(m->b);
        } else {
          m->b = identifierName();
        }
        base = finish(m);
      } else if (isP("?.")) {
        if (!allowCall)
          unexpected("no optional chain in 'new'");
        next();
        chain = true;
        if (isP("(")) {
          Node *c = make(NodeType::CallExpression, start);
          c->a = base;
          c->flags |= kOptional;
          arguments(c->list);
          base = finish(c);
        } else if (eatP("[")) {
          Node *m = make(NodeType::MemberExpression, start);
          m->a = base;
          m->flags |= kComputed | kOptional;
          bool saveIn = allowIn;
          allowIn = true;
          m->b = expression();
          allowIn = saveIn;
          expectP("]");
          base = finish(m);
        } else {
          Node *m = make(NodeType::MemberExpression, start);
          m->a = base;
          m->flags |= kOptional;
          if (tok.type == Tok::PrivateName) {
            m->b = make(NodeType::PrivateIdentifier, tok.start);
            m->b->str = tok.text;
            next();
            finish(m->b);
          } else {
            m->b = identifierName();
          }
          base = finish(m);
        }
      } else if (isP("[")) {
        next();
        Node *m = make(NodeType::MemberExpression, start);
        m->a = base;
        m->flags |= kComputed;
        bool saveIn = allowIn;
        allowIn = true;
        m->b = expression();
        allowIn = saveIn;
        expectP("]");
        base = finish(m);
      } else if (isP("(") && allowCall) {
        bool async = asyncArrowCandidate && !tok.nlBefore;
        Node *c = make(NodeType::CallExpression, start);
        c->a = base;
        arguments(c->list);
        if (async && isP("=>") && !tok.nlBefore) {
          std::vector<Node *> params;
          for (Node *a : c->list)
            params.push_back(a->is(NodeType::SpreadElement) ? spreadToRest(a) : toAssignTarget(a, true));
          return arrowFunction(start, params, true);
        }
        base = finish(c);
      } else if (tok.type == Tok::Template) {
        if (chain)
          fail(tok.start, "a tagged template cannot follow an optional chain");
        Node *t = make(NodeType::TaggedTemplateExpression, start);
        t->a = base;
        t->b = templateLiteral(true);
        base = finish(t);
      } else {
        break;
      }
      asyncArrowCandidate = false;
    }
    if (chain) {
      Node *c = make(NodeType::ChainExpression, start);
      c->a = base;
      c->end = base->end;
      return c;
    }
    return base;
  }

  Node *spreadToRest(Node *s) {
    s->type = NodeType::RestElement;
    s->a = toAssignTarget(s->a, true);
    return s;
  }

  Node *templateLiteral(bool tagged) {
    Node *t = make(NodeType::TemplateLiteral, tok.start);
    while (true) {
      if (tok.type != Tok::Template)
        unexpected("a template");
      if (tok.cookedInvalid && !tagged)
        fail(tok.start, "bad escape in a template");
      Node *q = make(NodeType::TemplateElement, tok.start + 1);
      q->str = tok.text;
      q->ustr = tok.str;
      if (tok.cookedInvalid)
        q->flags |= kCookedInvalid;
      bool tail = tok.templateTail;
      q->end = tok.end - (tail ? 1 : 2);
      if (tail)
        q->flags |= kTail;
      t->list.push_back(q);
      if (tail) {
        next();
        break;
      }
      next();
      bool saveIn = allowIn;
      allowIn = true;
      t->list2.push_back(expression());
      allowIn = saveIn;
      if (!isP("}"))
        unexpected("'}' closing a template substitution");
      tok = lex.rescanTemplate(tok);
    }
    return finish(t);
  }

  Node *primary() {
    DepthGuard g(*this);
    uint32_t start = tok.start;
    switch (tok.type) {
    case Tok::Num:
    case Tok::BigInt:
    case Tok::String: {
      if (tok.legacyOctal && strict)
        fail(tok.start, "legacy octal literal in strict mode");
      Node *l = make(NodeType::Literal, start);
      l->op = uint8_t(tok.type == Tok::String ? LiteralKind::String
                      : tok.type == Tok::Num ? LiteralKind::Number
                                             : LiteralKind::BigInt);
      l->num = tok.num;
      l->ustr = tok.str;
      l->str = ast.source.substr(tok.start, tok.end - tok.start);
      next();
      return finish(l);
    }
    case Tok::Template:
      return templateLiteral(false);
    case Tok::Punct:
      if (isP("/") || isP("/=")) {
        tok = lex.rescanRegex(tok);
        Node *l = make(NodeType::Literal, start);
        l->op = uint8_t(LiteralKind::RegExp);
        l->str = tok.text;
        next();
        return finish(l);
      }
      if (isP("("))
        return parenthesized();
      if (isP("["))
        return arrayLiteral();
      if (isP("{"))
        return objectLiteral();
      break;
    case Tok::Name: {
      if (!tok.escaped) {
        StringRef k = tok.text;
        if (k == "this") {
          next();
          return finish(make(NodeType::ThisExpression, start));
        }
        if (k == "null" || k == "true" || k == "false") {
          Node *l = make(NodeType::Literal, start);
          l->op = uint8_t(k == "null" ? LiteralKind::Null : LiteralKind::Boolean);
          l->num = k == "true" ? 1 : 0;
          l->str = k.str();
          next();
          return finish(l);
        }
        if (k == "function")
          return functionDeclaration(start, false, true);
        if (k == "class")
          return classNode(false, false);
        if (k == "async") {
          Token n = peekToken();
          if (isName(n, "function") && !n.nlBefore) {
            next();
            return functionDeclaration(start, true, true);
          }
        }
        if (k == "new")
          return newExpression();
      }
      if (isIdentifierToken(tok))
        return identifier();
      break;
    }
    default:
      break;
    }
    unexpected("an expression");
  }

  /// ( ... ): a parenthesized expression or arrow parameters.
  Node *parenthesized() {
    uint32_t start = tok.start;
    next();
    bool saveIn = allowIn;
    allowIn = true;
    std::vector<Node *> items;
    Node *rest = nullptr;
    bool trailingComma = false;
    uint32_t seqStart = tok.start;
    while (!isP(")")) {
      if (isP("...")) {
        Node *r = make(NodeType::RestElement, tok.start);
        next();
        r->a = bindingTarget();
        rest = finish(r);
        if (!isP(")"))
          unexpected("')' after a rest parameter");
        break;
      }
      items.push_back(assignment());
      if (isP(",")) {
        next();
        trailingComma = isP(")");
      } else if (!isP(")")) {
        unexpected("',' or ')'");
      }
    }
    uint32_t seqEnd = prevEnd;
    next(); // )
    allowIn = saveIn;
    if (isP("=>") && !tok.nlBefore) {
      std::vector<Node *> params;
      for (Node *e : items)
        params.push_back(toAssignTarget(e, true));
      if (rest)
        params.push_back(rest);
      return arrowFunction(start, params, false);
    }
    if (items.empty() || rest || trailingComma)
      unexpected("'=>'");
    if (items.size() == 1) {
      items[0]->flags |= kParenthesized;
      return items[0];
    }
    Node *s = make(NodeType::SequenceExpression, seqStart);
    s->list = items;
    s->end = seqEnd;
    s->flags |= kParenthesized;
    return s;
  }

  Node *arrowFunction(uint32_t start, std::vector<Node *> params, bool isAsync) {
    expectP("=>");
    Node *f = make(NodeType::ArrowFunctionExpression, start);
    f->list = std::move(params);
    if (isAsync)
      f->flags |= kAsync;
    SavedContext s = saveContext();
    inFunction = true;
    inGenerator = false;
    inAsync = isAsync;
    topLevel = false;
    if (isP("{")) {
      allowIn = true;
      f->d = functionBody();
    } else {
      f->flags |= kExpression;
      f->d = assignment();
    }
    restoreContext(s);
    return finish(f);
  }

  Node *arrayLiteral() {
    Node *a = make(NodeType::ArrayExpression, tok.start);
    next();
    bool saveIn = allowIn;
    allowIn = true;
    while (!isP("]")) {
      if (isP(",")) {
        next();
        a->list.push_back(nullptr);
        continue;
      }
      if (isP("...")) {
        Node *s = make(NodeType::SpreadElement, tok.start);
        next();
        s->a = assignment();
        a->list.push_back(finish(s));
      } else {
        a->list.push_back(assignment());
      }
      if (!isP("]"))
        expectP(",");
    }
    allowIn = saveIn;
    next();
    return finish(a);
  }

  /// A property name: identifier name, string, number, [computed], or a
  /// private name (classes).
  Node *propertyKey(bool &computed, bool allowPrivate) {
    computed = false;
    uint32_t start = tok.start;
    switch (tok.type) {
    case Tok::Name:
      return identifierName();
    case Tok::String:
    case Tok::Num:
    case Tok::BigInt: {
      if (tok.legacyOctal && strict)
        fail(tok.start, "legacy octal literal in strict mode");
      Node *l = make(NodeType::Literal, start);
      l->op = uint8_t(tok.type == Tok::String ? LiteralKind::String
                      : tok.type == Tok::Num ? LiteralKind::Number
                                             : LiteralKind::BigInt);
      l->num = tok.num;
      l->ustr = tok.str;
      l->str = ast.source.substr(tok.start, tok.end - tok.start);
      next();
      return finish(l);
    }
    case Tok::PrivateName: {
      if (!allowPrivate)
        unexpected("a property name");
      Node *p = make(NodeType::PrivateIdentifier, start);
      p->str = tok.text;
      next();
      return finish(p);
    }
    case Tok::Punct:
      if (isP("[")) {
        next();
        computed = true;
        bool saveIn = allowIn;
        allowIn = true;
        Node *k = assignment();
        allowIn = saveIn;
        expectP("]");
        return k;
      }
      break;
    default:
      break;
    }
    unexpected("a property name");
  }

  /// After `get`, `set`, `async` or `static`: is it a modifier (a property
  /// name follows) or the name itself?
  bool modifierFollows() {
    Token n = peekToken();
    if (n.type == Tok::End)
      return false;
    if (n.type == Tok::Punct)
      return n.text == "[" || n.text == "*" || n.text == "{";
    return true; // a name, string, number or private name
  }

  Node *methodFunction(uint32_t start, bool isAsync, bool isGenerator) {
    Node *f = make(NodeType::FunctionExpression, start);
    if (isAsync)
      f->flags |= kAsync;
    if (isGenerator)
      f->flags |= kGenerator;
    functionRest(f);
    return finish(f);
  }

  Node *objectLiteral() {
    Node *o = make(NodeType::ObjectExpression, tok.start);
    next();
    bool saveIn = allowIn;
    allowIn = true;
    while (!isP("}")) {
      if (isP("...")) {
        Node *s = make(NodeType::SpreadElement, tok.start);
        next();
        s->a = assignment();
        o->list.push_back(finish(s));
      } else {
        o->list.push_back(objectProperty());
      }
      if (!isP("}"))
        expectP(",");
    }
    allowIn = saveIn;
    next();
    return finish(o);
  }

  Node *objectProperty() {
    uint32_t start = tok.start;
    Node *p = make(NodeType::Property, start);
    p->str = "init";
    bool isAsync = false, isGenerator = false;
    std::string accessor;
    if (isName("async") && modifierFollows() && !peekToken().nlBefore) {
      isAsync = true;
      next();
    }
    if (isP("*")) {
      isGenerator = true;
      next();
    }
    if (!isAsync && !isGenerator && (isName("get") || isName("set")) && modifierFollows()) {
      accessor = tok.text;
      next();
    }
    Token keyTok = tok;
    bool computed;
    p->a = propertyKey(computed, false);
    if (computed)
      p->flags |= kComputed;
    if (isP("(")) {
      uint32_t fstart = tok.start;
      p->b = methodFunction(fstart, isAsync, isGenerator);
      if (!accessor.empty())
        p->str = accessor;
      else
        p->flags |= kMethod;
      return finish(p);
    }
    if (isAsync || isGenerator || !accessor.empty())
      unexpected("'(' of a method");
    if (eatP(":")) {
      p->b = assignment();
      return finish(p);
    }
    // shorthand (with a default only in a pattern: {a = 1} = o)
    if (computed || keyTok.type != Tok::Name || !isIdentifierToken(keyTok))
      unexpected("':' after a property name");
    p->flags |= kShorthand;
    Node *id = make(NodeType::Identifier, keyTok.start);
    id->str = keyTok.text;
    id->end = keyTok.end;
    if (isP("=")) {
      next();
      Node *a = make(NodeType::AssignmentExpression, keyTok.start);
      a->str = "=";
      a->a = id;
      a->b = assignment();
      p->b = finish(a);
    } else {
      p->b = id;
    }
    return finish(p);
  }

  // --- classes ---

  Node *classNode(bool declaration, bool idOptional) {
    uint32_t start = tok.start;
    next(); // class
    Node *c = make(declaration ? NodeType::ClassDeclaration : NodeType::ClassExpression, start);
    bool saveStrict = strict;
    strict = true; // class bodies and heritage are strict
    if (isIdentifierToken(tok))
      c->a = identifier();
    else if (declaration && !idOptional)
      unexpected("a class name");
    if (eatName("extends"))
      c->b = leftHandSide();
    Node *body = make(NodeType::ClassBody, tok.start);
    expectP("{");
    while (!isP("}")) {
      if (eatP(";"))
        continue;
      if (tok.type == Tok::End)
        unexpected("'}'");
      body->list.push_back(classElement());
    }
    next();
    c->d = finish(body);
    strict = saveStrict;
    return finish(c);
  }

  Node *classElement() {
    uint32_t start = tok.start;
    bool isStatic = false;
    if (isName("static")) {
      Token n = peekToken();
      if (isP(n, "{")) {
        next();
        Node *b = make(NodeType::StaticBlock, start);
        next(); // {
        SavedContext s = saveContext();
        inFunction = true;
        inGenerator = false;
        inAsync = false;
        while (!isP("}")) {
          if (tok.type == Tok::End)
            unexpected("'}'");
          b->list.push_back(statementListItem());
        }
        restoreContext(s);
        next();
        return finish(b);
      }
      if (!(isP(n, "(") || isP(n, "=") || isP(n, ";") || isP(n, "}") || (n.nlBefore && n.type != Tok::Name &&
                                                                           n.type != Tok::PrivateName))) {
        isStatic = true;
        next();
      }
    }
    bool isAsync = false, isGenerator = false;
    std::string accessor;
    auto modifier = [&] {
      Token n = peekToken();
      return !(isP(n, "(") || isP(n, "=") || isP(n, ";") || isP(n, "}") || n.type == Tok::End);
    };
    if (isName("async") && modifier() && !peekToken().nlBefore) {
      isAsync = true;
      next();
    }
    if (isP("*")) {
      isGenerator = true;
      next();
    }
    if (!isAsync && !isGenerator && (isName("get") || isName("set")) && modifier()) {
      accessor = tok.text;
      next();
    }
    Token keyTok = tok;
    bool computed;
    Node *key = propertyKey(computed, true);
    if (isP("(")) {
      Node *m = make(NodeType::MethodDefinition, start);
      m->a = key;
      if (computed)
        m->flags |= kComputed;
      if (isStatic)
        m->flags |= kStatic;
      bool isCtor = !isStatic && !computed && accessor.empty() && !isAsync && !isGenerator &&
                    ((key->is(NodeType::Identifier) && key->str == "constructor") ||
                     (key->is(NodeType::Literal) && key->literalKind() == LiteralKind::String &&
                      key->ustr == u"constructor"));
      m->str = isCtor ? "constructor" : !accessor.empty() ? accessor : "method";
      m->b = methodFunction(tok.start, isAsync, isGenerator);
      return finish(m);
    }
    if (isAsync || isGenerator || !accessor.empty())
      unexpected("'(' of a method");
    (void)keyTok;
    Node *f = make(NodeType::PropertyDefinition, start);
    f->a = key;
    if (computed)
      f->flags |= kComputed;
    if (isStatic)
      f->flags |= kStatic;
    if (eatP("=")) {
      SavedContext s = saveContext();
      inFunction = true;
      inGenerator = false;
      inAsync = false;
      inClassFieldInit = true;
      allowIn = true;
      f->b = assignment();
      restoreContext(s);
    }
    semicolon();
    return finish(f);
  }

  // --- modules ---

  Node *moduleString() {
    if (tok.type != Tok::String)
      unexpected("a module specifier string");
    Node *l = make(NodeType::Literal, tok.start);
    l->op = uint8_t(LiteralKind::String);
    l->ustr = tok.str;
    l->str = ast.source.substr(tok.start, tok.end - tok.start);
    next();
    return finish(l);
  }
  /// An export / import name: identifier name or string.
  Node *moduleExportName() {
    if (tok.type == Tok::String)
      return moduleString();
    return identifierName();
  }
  /// with { type: "json" } (also the older `assert`).
  void importAttributes(std::vector<Node *> &out) {
    if (!((isName("with") || (isName("assert") && !tok.nlBefore)) && isP(peekToken(), "{")))
      return;
    next();
    next();
    while (!eatP("}")) {
      Node *a = make(NodeType::ImportAttribute, tok.start);
      a->a = tok.type == Tok::String ? moduleString() : identifierName();
      expectP(":");
      a->b = moduleString();
      out.push_back(finish(a));
      if (!isP("}"))
        expectP(",");
    }
  }

  Node *importDeclaration() {
    Node *d = make(NodeType::ImportDeclaration, tok.start);
    next(); // import
    if (tok.type == Tok::String) {
      d->a = moduleString();
      importAttributes(d->list2);
      semicolon();
      return finish(d);
    }
    if (isIdentifierToken(tok)) {
      Node *s = make(NodeType::ImportDefaultSpecifier, tok.start);
      s->b = identifier();
      d->list.push_back(finish(s));
      if (!eatP(","))
        goto from;
    }
    if (isP("*")) {
      Node *s = make(NodeType::ImportNamespaceSpecifier, tok.start);
      next();
      if (!eatName("as"))
        unexpected("'as'");
      s->b = identifier();
      d->list.push_back(finish(s));
    } else if (eatP("{")) {
      while (!eatP("}")) {
        Node *s = make(NodeType::ImportSpecifier, tok.start);
        Token nameTok = tok;
        s->a = moduleExportName();
        if (eatName("as")) {
          s->b = identifier();
        } else {
          if (nameTok.type != Tok::Name || !isIdentifierToken(nameTok))
            fail(nameTok.start, "expected 'as' after an import name");
          Node *id = make(NodeType::Identifier, nameTok.start);
          id->str = nameTok.text;
          id->end = nameTok.end;
          s->b = id;
        }
        d->list.push_back(finish(s));
        if (!isP("}"))
          expectP(",");
      }
    }
  from:
    if (!eatName("from"))
      unexpected("'from'");
    d->a = moduleString();
    importAttributes(d->list2);
    semicolon();
    return finish(d);
  }

  Node *exportDeclaration() {
    uint32_t start = tok.start;
    next(); // export
    if (isP("*")) {
      next();
      Node *d = make(NodeType::ExportAllDeclaration, start);
      if (eatName("as"))
        d->a = moduleExportName();
      if (!eatName("from"))
        unexpected("'from'");
      d->b = moduleString();
      importAttributes(d->list2);
      semicolon();
      return finish(d);
    }
    if (eatName("default")) {
      Node *d = make(NodeType::ExportDefaultDeclaration, start);
      if (isName("function")) {
        d->a = functionDeclaration(tok.start, false, false, true);
      } else if (isName("async") && isName(peekToken(), "function") && !peekToken().nlBefore) {
        uint32_t s = tok.start;
        next();
        d->a = functionDeclaration(s, true, false, true);
      } else if (isName("class")) {
        d->a = classNode(true, true);
      } else {
        d->a = assignment();
        semicolon();
      }
      return finish(d);
    }
    Node *d = make(NodeType::ExportNamedDeclaration, start);
    if (eatP("{")) {
      while (!eatP("}")) {
        Node *s = make(NodeType::ExportSpecifier, tok.start);
        Token localTok = tok;
        s->a = moduleExportName();
        if (eatName("as")) {
          s->b = moduleExportName();
        } else {
          Node *copy = make(localTok.type == Tok::String ? NodeType::Literal : NodeType::Identifier, localTok.start);
          copy->str = s->a->str;
          copy->ustr = s->a->ustr;
          copy->op = s->a->op;
          copy->end = s->a->end;
          s->b = copy;
        }
        d->list.push_back(finish(s));
        if (!isP("}"))
          expectP(",");
      }
      if (eatName("from")) {
        d->b = moduleString();
        importAttributes(d->list2);
      }
      semicolon();
      return finish(d);
    }
    if (isName("var") || isName("let") || isName("const")) {
      d->a = finish(variableDeclaration(true));
      semicolon();
    } else if (isName("function")) {
      d->a = functionDeclaration(tok.start, false, false);
    } else if (isName("async")) {
      uint32_t s = tok.start;
      next();
      d->a = functionDeclaration(s, true, false);
    } else if (isName("class")) {
      d->a = classNode(true, false);
    } else {
      unexpected("a declaration or '{' after 'export'");
    }
    return finish(d);
  }
};

} // namespace

Expected<std::unique_ptr<AST>> kraftwerk::js::parse(StringRef source, const ParseOptions &opts) {
  auto ast = std::make_unique<AST>();
  if (source.size() > (256u << 20))
    return createStringError("input over 256 MB");
  // A byte-order mark is not part of the program.
  if (source.starts_with("\xEF\xBB\xBF"))
    source = source.drop_front(3);
  ast->source = source.str();
  try {
    Parser p(ast->source, opts, *ast);
    ast->root = p.program();
    // The tree's depth, without recursion.
    std::vector<std::pair<const Node *, unsigned>> stack{{ast->root, 1}};
    while (!stack.empty()) {
      auto [n, d] = stack.back();
      stack.pop_back();
      if (d > opts.maxTreeDepth)
        fail(n->start, formatv("expression nested deeper than {0} levels", opts.maxTreeDepth).str());
      forEachChild(n, [&, d = d](Node *c) { stack.push_back({c, d + 1}); });
    }
  } catch (const ParseFailure &f) {
    auto [line, col] = ast->lineColumn(f.pos);
    return createStringError(formatv("{0}:{1}: {2}", line, col, f.message).str());
  }
  return std::move(ast);
}

void kraftwerk::js::runWithLargeStack(function_ref<void()> fn) {
  // 20000 levels of a few recursive frames fit comfortably; macOS caps
  // pthread_attr_setstacksize well below 1 GB, so use 64 MB there.
#ifdef __APPLE__
  constexpr unsigned kStackSize = 64u << 20;
#else
  constexpr unsigned kStackSize = 1u << 30;
#endif
  llvm::thread t(std::optional<unsigned>(kStackSize), [&] { fn(); });
  t.join();
}

bool kraftwerk::js::looksLikeModule(StringRef source) {
  // import/export at the start of a line, not import( or import.meta.
  size_t pos = 0;
  while (pos < source.size()) {
    size_t eol = source.find('\n', pos);
    StringRef line = source.slice(pos, eol == StringRef::npos ? source.size() : eol).ltrim();
    if ((line.starts_with("import ") || line.starts_with("import{") || line.starts_with("import*") ||
         line.starts_with("import\"") || line.starts_with("import'")) ||
        (line.starts_with("export ") || line.starts_with("export{") || line.starts_with("export*")))
      return true;
    if (eol == StringRef::npos)
      break;
    pos = eol + 1;
  }
  return false;
}
