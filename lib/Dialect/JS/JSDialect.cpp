//===- JSDialect.cpp - JavaScript expressions -----------------------------===//

#include "kraftwerk/Dialect/JS/JSDialect.h"
#include "kraftwerk/Dialect/JS/JSOps.h"
#include "kraftwerk/JS/AST.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::jsir;

#include "kraftwerk/Dialect/JS/JSOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/JS/JSOpsTypes.cpp.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/JS/JSOps.cpp.inc"

void JSDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "kraftwerk/Dialect/JS/JSOps.cpp.inc"
      >();
  registerTypes();
}

void JSDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "kraftwerk/Dialect/JS/JSOpsTypes.cpp.inc"
      >();
}

Attribute kraftwerk::jsir::valueAttr(MLIRContext *ctx, const js::JsValue &v) {
  Builder b(ctx);
  switch (v.kind) {
  case js::JsValue::Number: return b.getF64FloatAttr(v.number);
  case js::JsValue::String: return b.getStringAttr(js::toUTF8(v.string));
  case js::JsValue::Boolean: return b.getBoolAttr(v.boolean);
  case js::JsValue::Null: return b.getUnitAttr();
  case js::JsValue::Undefined: return b.getIntegerAttr(b.getIntegerType(8), 0);
  }
  return {};
}

std::optional<js::JsValue> kraftwerk::jsir::valueOf(Attribute a) {
  if (!a)
    return std::nullopt;
  if (auto f = dyn_cast<FloatAttr>(a))
    return js::JsValue::fromNumber(f.getValueAsDouble());
  if (auto s = dyn_cast<StringAttr>(a))
    return js::JsValue::fromString(js::toU16(s.getValue()));
  if (auto b = dyn_cast<BoolAttr>(a))
    return js::JsValue::fromBool(b.getValue());
  if (isa<UnitAttr>(a))
    return js::JsValue::null();
  if (auto i = dyn_cast<IntegerAttr>(a); i && i.getType().isInteger(8) && i.getInt() == 0)
    return js::JsValue::undefined();
  return std::nullopt;
}

Operation *JSDialect::materializeConstant(OpBuilder &builder, Attribute value, Type type, Location loc) {
  if (!isa<ValueType>(type) || !valueOf(value))
    return nullptr;
  return ConstantOp::create(builder, loc, type, value);
}

/// What is known about an operand without a constant: "object", "function",
/// else "".
static StringRef leafKind(Value v) {
  if (auto leaf = v.getDefiningOp<LeafOp>())
    return leaf.getKind();
  if (v.getDefiningOp<ObjectOp>() || v.getDefiningOp<ArrayOp>())
    return "object";
  if (v.getDefiningOp<ClosureOp>())
    return "function";
  return "";
}

OpFoldResult ConstantOp::fold(FoldAdaptor) { return getValue(); }

OpFoldResult UnaryOp::fold(FoldAdaptor adaptor) {
  if (auto a = valueOf(adaptor.getOperand()))
    if (auto r = js::evalUnary(getOp(), *a))
      return valueAttr(getContext(), *r);
  // a fresh object or function: truthy, and its typeof is known
  StringRef k = leafKind(getOperand());
  if (k == "object" || k == "function") {
    if (getOp() == "!")
      return valueAttr(getContext(), js::JsValue::fromBool(false));
    if (getOp() == "typeof")
      return valueAttr(getContext(), js::JsValue::fromString(js::toU16(k)));
  }
  return {};
}

OpFoldResult BinaryOp::fold(FoldAdaptor adaptor) {
  auto a = valueOf(adaptor.getLhs()), b = valueOf(adaptor.getRhs());
  if (a && b)
    if (auto r = js::evalBinary(getOp(), *a, *b))
      return valueAttr(getContext(), *r);
  return {};
}

OpFoldResult LogicalOp::fold(FoldAdaptor adaptor) {
  // The lhs decides when its truthiness (and nullishness) is known.
  std::optional<bool> truthy, nullish;
  Attribute lhsAttr = adaptor.getLhs();
  if (auto a = valueOf(lhsAttr)) {
    truthy = js::toBoolean(*a);
    nullish = a->kind == js::JsValue::Undefined || a->kind == js::JsValue::Null;
  } else if (StringRef k = leafKind(getLhs()); k == "object" || k == "function") {
    truthy = true;
    nullish = false;
  }
  if (!truthy)
    return {};
  OpFoldResult lhs = lhsAttr ? OpFoldResult(lhsAttr) : OpFoldResult(getLhs());
  if (getOp() == "&&")
    return *truthy ? OpFoldResult(getRhs()) : lhs;
  if (getOp() == "||")
    return *truthy ? lhs : OpFoldResult(getRhs());
  if (getOp() == "??")
    return *nullish ? OpFoldResult(getRhs()) : lhs;
  return {};
}

OpFoldResult ConditionalOp::fold(FoldAdaptor adaptor) {
  if (auto t = valueOf(adaptor.getTest()))
    return js::toBoolean(*t) ? getConsequent() : getAlternate();
  if (StringRef k = leafKind(getTest()); k == "object" || k == "function")
    return getConsequent();
  return {};
}

OpFoldResult ToBoolOp::fold(FoldAdaptor adaptor) {
  if (auto a = valueOf(adaptor.getValue()))
    return BoolAttr::get(getContext(), js::toBoolean(*a));
  if (StringRef k = leafKind(getValue()); k == "object" || k == "function")
    return BoolAttr::get(getContext(), true);
  return {};
}
