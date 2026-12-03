//===- SSA.h - Function-level js dialect SSA lowering & cleanup --*- C++ -*-===//
//
// Lowers JavaScript functions into MLIR `func.func` using the `js` and `cf`
// dialects (J2 of docs/js-design.md): uncaptured, non-dynamic locals become
// SSA values (with block-argument phis at joins), while captured and global
// variables use `js.env_get` / `js.env_set`. Also provides sound SSA
// constant/copy propagation over uncaptured single-assignment locals.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_SSA_H
#define KRAFTWERK_JS_SSA_H

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Deobfuscate.h"
#include "kraftwerk/JS/Scope.h"

#include <string>

namespace kraftwerk::js {

/// Lowers supported functions (and top-level code) of `ast` into the `js` +
/// `cf` MLIR dialects and returns the printed module. With `optimize`, runs
/// MLIR canonicalization and CSE (constant propagation through SSA values,
/// folding constant `cf.cond_br`, eliminating unreachable blocks).
std::string emitFunctionJSIR(const AST &ast, const ScopeInfo &scopes, bool optimize = true);

/// Sound SSA constant and copy propagation for single-assignment, uncaptured,
/// non-dynamic local variables (replaces dominated reads and removes dead
/// declarators). Returns true if the AST changed.
bool propagateSSAConstants(AST &ast, DeobfuscateStats &stats);

} // namespace kraftwerk::js

#endif
