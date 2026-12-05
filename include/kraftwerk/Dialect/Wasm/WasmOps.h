#ifndef KRAFTWERK_DIALECT_WASM_WASMOPS_H
#define KRAFTWERK_DIALECT_WASM_WASMOPS_H

#include "kraftwerk/Dialect/Wasm/WasmDialect.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/Wasm/WasmOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/Wasm/WasmOps.h.inc"

#endif
