//===- VMDialect.cpp - The vm dialect -------------------------------------===//

#include "kraftwerk/Dialect/VM/VMDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace kraftwerk::vm;

#include "kraftwerk/Dialect/VM/VMOpsDialect.cpp.inc"

void VMDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "kraftwerk/Dialect/VM/VMOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/VM/VMOps.cpp.inc"
