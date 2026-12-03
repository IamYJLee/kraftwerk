#ifndef KRAFTWERK_DIALECT_JS_JSOPS_H
#define KRAFTWERK_DIALECT_JS_JSOPS_H

#include "kraftwerk/Dialect/JS/JSDialect.h"
#include "kraftwerk/JS/Semantics.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <optional>

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/JS/JSOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/JS/JSOps.h.inc"

namespace kraftwerk::jsir {
/// The attribute of a primitive value (see JSOps.td) and back.
mlir::Attribute valueAttr(mlir::MLIRContext *ctx, const js::JsValue &v);
std::optional<js::JsValue> valueOf(mlir::Attribute a);
} // namespace kraftwerk::jsir

#endif
