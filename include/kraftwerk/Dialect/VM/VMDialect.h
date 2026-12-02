//===- VMDialect.h - The vm dialect -----------------------------*- C++ -*-===//

#ifndef KRAFTWERK_DIALECT_VM_VMDIALECT_H
#define KRAFTWERK_DIALECT_VM_VMDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "kraftwerk/Dialect/VM/VMOpsDialect.h.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/VM/VMOps.h.inc"

#endif
