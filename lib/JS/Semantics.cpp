//===- Semantics.cpp - JavaScript operators on primitive values -----------===//

#include "kraftwerk/JS/Semantics.h"
#include "kraftwerk/JS/AST.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/Support/Error.h"

#include <cmath>

using namespace kraftwerk::js;
using namespace llvm;

std::u16string kraftwerk::js::toU16(StringRef s) {
  std::u16string out;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = s[i];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    uint32_t cp = c;
    if (len > 1 && i + len <= s.size()) {
      cp = c & (0xFF >> (len + 1));
      for (int k = 1; k < len; ++k)
        cp = (cp << 6) | (s[i + k] & 0x3F);
    } else {
      len = 1;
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

static bool isJsSpace(char16_t c) {
  return c == u'\t' || c == u'\n' || c == u'\v' || c == u'\f' || c == u'\r' || c == u' ' || c == 0xA0 ||
         c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000 || c == 0xFEFF;
}

double kraftwerk::js::stringToNumber(const std::u16string &in) {
  size_t b = 0, e = in.size();
  while (b < e && isJsSpace(in[b]))
    ++b;
  while (e > b && isJsSpace(in[e - 1]))
    --e;
  if (b == e)
    return 0;
  std::string s;
  for (size_t i = b; i < e; ++i) {
    if (in[i] > 0x7F)
      return NAN;
    s += char(in[i]);
  }
  if (s == "Infinity" || s == "+Infinity")
    return INFINITY;
  if (s == "-Infinity")
    return -INFINITY;
  // 0x / 0o / 0b (no sign allowed)
  char prefix = s.size() > 2 && s[0] == '0' ? char(s[1] | 0x20) : 0;
  if (prefix == 'x' || prefix == 'o' || prefix == 'b') {
    unsigned radix = (s[1] | 0x20) == 'x' ? 16 : (s[1] | 0x20) == 'o' ? 8 : 2;
    StringRef digits = StringRef(s).drop_front(2);
    for (char c : digits) {
      unsigned v = std::isdigit((unsigned char)c) ? unsigned(c - '0')
                   : std::isalpha((unsigned char)c) ? unsigned((c | 0x20) - 'a' + 10)
                                                     : 99;
      if (v >= radix)
        return NAN;
    }
    APInt v(unsigned(digits.size() * 4 + 2), digits, uint8_t(radix));
    APFloat f(APFloat::IEEEdouble());
    (void)f.convertFromAPInt(v, false, APFloat::rmNearestTiesToEven);
    return f.convertToDouble();
  }
  // StrDecimalLiteral: [+-] (digits [. digits] | . digits) [e [+-] digits]
  size_t i = 0;
  if (s[i] == '+' || s[i] == '-')
    ++i;
  size_t intDigits = 0, fracDigits = 0;
  while (i < s.size() && std::isdigit((unsigned char)s[i]))
    ++i, ++intDigits;
  if (i < s.size() && s[i] == '.') {
    ++i;
    while (i < s.size() && std::isdigit((unsigned char)s[i]))
      ++i, ++fracDigits;
  }
  if (!intDigits && !fracDigits)
    return NAN;
  if (i < s.size() && (s[i] | 0x20) == 'e') {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-'))
      ++i;
    size_t expDigits = 0;
    while (i < s.size() && std::isdigit((unsigned char)s[i]))
      ++i, ++expDigits;
    if (!expDigits)
      return NAN;
  }
  if (i != s.size())
    return NAN;
  std::string t = s;
  // APFloat wants a digit before the point and after it
  size_t dot = t.find('.');
  if (dot != std::string::npos) {
    if (dot == 0 || !std::isdigit((unsigned char)t[dot - 1]))
      t.insert(dot, "0"), ++dot;
    if (dot + 1 >= t.size() || !std::isdigit((unsigned char)t[dot + 1]))
      t.insert(dot + 1, "0");
  }
  APFloat f(APFloat::IEEEdouble());
  auto st = f.convertFromString(t, APFloat::rmNearestTiesToEven);
  if (!st) {
    consumeError(st.takeError());
    return NAN;
  }
  return f.convertToDouble();
}

double kraftwerk::js::toNumber(const JsValue &v) {
  switch (v.kind) {
  case JsValue::Undefined: return NAN;
  case JsValue::Null: return 0;
  case JsValue::Boolean: return v.boolean ? 1 : 0;
  case JsValue::Number: return v.number;
  case JsValue::String: return stringToNumber(v.string);
  }
  return NAN;
}

std::u16string kraftwerk::js::toJsString(const JsValue &v) {
  switch (v.kind) {
  case JsValue::Undefined: return u"undefined";
  case JsValue::Null: return u"null";
  case JsValue::Boolean: return v.boolean ? u"true" : u"false";
  case JsValue::Number: return toU16(numberToString(v.number));
  case JsValue::String: return v.string;
  }
  return u"";
}

bool kraftwerk::js::toBoolean(const JsValue &v) {
  switch (v.kind) {
  case JsValue::Undefined:
  case JsValue::Null: return false;
  case JsValue::Boolean: return v.boolean;
  case JsValue::Number: return !(v.number == 0 || std::isnan(v.number));
  case JsValue::String: return !v.string.empty();
  }
  return false;
}

uint32_t kraftwerk::js::toUint32(double d) {
  if (!std::isfinite(d))
    return 0;
  double t = std::trunc(d);
  double m = std::fmod(t, 4294967296.0);
  if (m < 0)
    m += 4294967296.0;
  return uint32_t(m);
}

int32_t kraftwerk::js::toInt32(double d) { return int32_t(toUint32(d)); }

const char *kraftwerk::js::typeofValue(const JsValue &v) {
  switch (v.kind) {
  case JsValue::Undefined: return "undefined";
  case JsValue::Null: return "object";
  case JsValue::Boolean: return "boolean";
  case JsValue::Number: return "number";
  case JsValue::String: return "string";
  }
  return "undefined";
}

bool kraftwerk::js::strictEquals(const JsValue &a, const JsValue &b) {
  if (a.kind != b.kind)
    return false;
  switch (a.kind) {
  case JsValue::Undefined:
  case JsValue::Null: return true;
  case JsValue::Boolean: return a.boolean == b.boolean;
  case JsValue::Number: return a.number == b.number; // NaN != NaN, +0 == -0
  case JsValue::String: return a.string == b.string;
  }
  return false;
}

/// Abstract (loose) equality of primitives.
static bool looseEquals(const JsValue &a, const JsValue &b) {
  if (a.kind == b.kind)
    return strictEquals(a, b);
  bool aNullish = a.kind == JsValue::Undefined || a.kind == JsValue::Null;
  bool bNullish = b.kind == JsValue::Undefined || b.kind == JsValue::Null;
  if (aNullish || bNullish)
    return aNullish && bNullish;
  // numbers, strings and booleans meet as numbers
  return toNumber(a) == toNumber(b);
}

std::optional<JsValue> kraftwerk::js::evalUnary(StringRef op, const JsValue &a) {
  if (op == "-")
    return JsValue::fromNumber(-toNumber(a));
  if (op == "+")
    return JsValue::fromNumber(toNumber(a));
  if (op == "!")
    return JsValue::fromBool(!toBoolean(a));
  if (op == "~")
    return JsValue::fromNumber(double(~toInt32(toNumber(a))));
  if (op == "typeof")
    return JsValue::fromString(toU16(typeofValue(a)));
  if (op == "void")
    return JsValue::undefined();
  return std::nullopt;
}

std::optional<JsValue> kraftwerk::js::evalBinary(StringRef op, const JsValue &a, const JsValue &b) {
  if (op == "+") {
    if (a.kind == JsValue::String || b.kind == JsValue::String)
      return JsValue::fromString(toJsString(a) + toJsString(b));
    return JsValue::fromNumber(toNumber(a) + toNumber(b));
  }
  if (op == "===" || op == "!==")
    return JsValue::fromBool(strictEquals(a, b) == (op == "==="));
  if (op == "==" || op == "!=")
    return JsValue::fromBool(looseEquals(a, b) == (op == "=="));
  if (op == "<" || op == ">" || op == "<=" || op == ">=") {
    // strings compare by UTF-16 code units; everything else as numbers
    if (a.kind == JsValue::String && b.kind == JsValue::String) {
      int c = a.string.compare(b.string);
      bool r = op == "<" ? c < 0 : op == ">" ? c > 0 : op == "<=" ? c <= 0 : c >= 0;
      return JsValue::fromBool(r);
    }
    double x = toNumber(a), y = toNumber(b);
    if (std::isnan(x) || std::isnan(y))
      return JsValue::fromBool(false);
    bool r = op == "<" ? x < y : op == ">" ? x > y : op == "<=" ? x <= y : x >= y;
    return JsValue::fromBool(r);
  }
  double x = toNumber(a), y = toNumber(b);
  if (op == "-")
    return JsValue::fromNumber(x - y);
  if (op == "*")
    return JsValue::fromNumber(x * y);
  if (op == "/")
    return JsValue::fromNumber(x / y);
  if (op == "%")
    return JsValue::fromNumber(std::fmod(x, y)); // C's fmod is JavaScript's %
  if (op == "**") {
    // differences from C's pow: NaN exponent, and |1| to an infinite power
    if (std::isnan(y) || (std::fabs(x) == 1 && std::isinf(y)))
      return JsValue::fromNumber(NAN);
    return JsValue::fromNumber(std::pow(x, y));
  }
  int32_t ix = toInt32(x);
  uint32_t shift = toUint32(y) & 31;
  if (op == "&")
    return JsValue::fromNumber(double(ix & toInt32(y)));
  if (op == "|")
    return JsValue::fromNumber(double(ix | toInt32(y)));
  if (op == "^")
    return JsValue::fromNumber(double(ix ^ toInt32(y)));
  if (op == "<<")
    return JsValue::fromNumber(double(int32_t(uint32_t(ix) << shift)));
  if (op == ">>")
    return JsValue::fromNumber(double(ix >> shift));
  if (op == ">>>")
    return JsValue::fromNumber(double(toUint32(x) >> shift));
  return std::nullopt;
}
