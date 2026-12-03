//===- Semantics.h - JavaScript operators on primitive values ----*- C++ -*-===//
//
// ECMAScript's rules for primitive values (undefined, null, booleans,
// numbers, strings): the abstract conversions (ToNumber including
// StringToNumber, ToString, ToBoolean, ToInt32, ToUint32) and the unary and
// binary operators. Exact to the spec for primitives; anything that would
// need an object's valueOf / toString (or BigInt) is not decided (nullopt),
// so callers never guess. Used by the `js` dialect's folders and the
// evaluator.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_SEMANTICS_H
#define KRAFTWERK_JS_SEMANTICS_H

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>
#include <string>

namespace kraftwerk::js {

struct JsValue {
  enum Kind { Undefined, Null, Boolean, Number, String } kind = Undefined;
  bool boolean = false;
  double number = 0;
  std::u16string string;

  static JsValue undefined() { return {}; }
  static JsValue null() { JsValue v; v.kind = Null; return v; }
  static JsValue fromBool(bool b) { JsValue v; v.kind = Boolean; v.boolean = b; return v; }
  static JsValue fromNumber(double d) { JsValue v; v.kind = Number; v.number = d; return v; }
  static JsValue fromString(std::u16string s) { JsValue v; v.kind = String; v.string = std::move(s); return v; }
};

/// StringToNumber: whitespace-trimmed decimal, 0x / 0o / 0b integers,
/// Infinity; NaN otherwise.
double stringToNumber(const std::u16string &s);
double toNumber(const JsValue &v);
std::u16string toJsString(const JsValue &v);
bool toBoolean(const JsValue &v);
int32_t toInt32(double d);
uint32_t toUint32(double d);
/// typeof of a primitive.
const char *typeofValue(const JsValue &v);

/// A unary operator (- + ! ~ typeof void) on a primitive.
std::optional<JsValue> evalUnary(llvm::StringRef op, const JsValue &a);
/// A binary operator on primitives (all but `in` and `instanceof`).
std::optional<JsValue> evalBinary(llvm::StringRef op, const JsValue &a, const JsValue &b);
/// Strict equality (===) of primitives.
bool strictEquals(const JsValue &a, const JsValue &b);

std::u16string toU16(llvm::StringRef utf8);

} // namespace kraftwerk::js

#endif
