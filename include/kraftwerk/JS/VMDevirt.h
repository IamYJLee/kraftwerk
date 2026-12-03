//===- VMDevirt.h - JavaScript VM devirtualisation via `vm` IR ---*- C++ -*-===//
//
// Recognises JavaScript bytecode interpreters (stack VMs, register VMs,
// rolling-key encrypted bytecode VMs, switch- or handler-table-dispatched),
// partially evaluates each VM entry call with concrete bytecode/pc/key/stack
// and symbolic user inputs into `vm` (`vm.enter`, `vm.insn`, `vm.exit`) + `js`
// dialect IR, folds/canonicalizes the IR, and raises the recovered expression
// back into JavaScript (J5 of docs/js-design.md).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_VMDEVIRT_H
#define KRAFTWERK_JS_VMDEVIRT_H

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Deobfuscate.h"

#include <string>

namespace kraftwerk::js {

/// Devirtualises constant-bytecode JS VM calls in `ast`. If `vmIRDump` is
/// non-null, appends the recovered MLIR `vm` + `js` IR for each devirtualised
/// call before raising back to JavaScript. Returns true if anything changed.
bool devirtualizeJSVMs(AST &ast, DeobfuscateStats &stats, std::string *vmIRDump = nullptr);

} // namespace kraftwerk::js

#endif
