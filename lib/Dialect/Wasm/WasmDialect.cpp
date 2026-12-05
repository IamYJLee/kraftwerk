//===- WasmDialect.cpp - WebAssembly MLIR dialect -------------------------===//

#include "kraftwerk/Dialect/Wasm/WasmDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace kraftwerk::wasmir;

#include "kraftwerk/Dialect/Wasm/WasmOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/Wasm/WasmOpsTypes.cpp.inc"

void WasmDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "kraftwerk/Dialect/Wasm/WasmOpsTypes.cpp.inc"
      >();
}

void WasmDialect::initialize() {
  registerTypes();
  addOperations<
#define GET_OP_LIST
#include "kraftwerk/Dialect/Wasm/WasmOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// Folders
//===----------------------------------------------------------------------===//

OpFoldResult DivSOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!lhs || !rhs)
    return {};
  APInt a = lhs.getValue(), b = rhs.getValue();
  if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes()))
    return {}; // traps in Wasm
  return IntegerAttr::get(getType(), a.sdiv(b));
}

OpFoldResult DivUOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!lhs || !rhs)
    return {};
  APInt a = lhs.getValue(), b = rhs.getValue();
  if (b.isZero())
    return {};
  return IntegerAttr::get(getType(), a.udiv(b));
}

OpFoldResult RemSOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!lhs || !rhs)
    return {};
  APInt a = lhs.getValue(), b = rhs.getValue();
  if (b.isZero())
    return {};
  if (a.isMinSignedValue() && b.isAllOnes())
    return IntegerAttr::get(getType(), APInt::getZero(a.getBitWidth()));
  return IntegerAttr::get(getType(), a.srem(b));
}

OpFoldResult RemUOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!lhs || !rhs)
    return {};
  APInt a = lhs.getValue(), b = rhs.getValue();
  if (b.isZero())
    return {};
  return IntegerAttr::get(getType(), a.urem(b));
}

OpFoldResult RotlOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!lhs || !rhs)
    return {};
  APInt a = lhs.getValue(), b = rhs.getValue();
  return IntegerAttr::get(getType(), a.rotl(b.urem(a.getBitWidth())));
}

OpFoldResult RotrOp::fold(FoldAdaptor adaptor) {
  auto lhs = dyn_cast_or_null<IntegerAttr>(adaptor.getLhs());
  auto rhs = dyn_cast_or_null<IntegerAttr>(adaptor.getRhs());
  if (!lhs || !rhs)
    return {};
  APInt a = lhs.getValue(), b = rhs.getValue();
  return IntegerAttr::get(getType(), a.rotr(b.urem(a.getBitWidth())));
}

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/Wasm/WasmOps.cpp.inc"
