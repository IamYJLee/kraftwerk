//===- Deobfuscate.h - JavaScript deobfuscation passes -----------*- C++ -*-===//
//
// Rewrites a parsed program so it reads like the code before obfuscation,
// never changing what it does:
// - folding: every maximal operator tree (unary, binary, logical,
//   conditional over literals) goes through the `js` dialect, whose folders
//   follow ECMAScript exactly (kraftwerk/JS/Semantics.h); subexpressions it
//   does not model are leaves that are never evaluated or dropped (except
//   where JavaScript itself would not evaluate them). Split constants
//   (-0x1*0x2a9+0x5d3), !![] and 'ab'+'cd' become literals.
// - literals: strings and numbers written with escapes or in hex are
//   printed plainly ('\x48\x69' -> 'Hi', 0x1a3 -> 419).
// J3 adds the evaluator (string arrays, proxies, unflattening).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_DEOBFUSCATE_H
#define KRAFTWERK_JS_DEOBFUSCATE_H

#include "kraftwerk/JS/AST.h"

#include <string>

namespace kraftwerk::js {

class ScopeInfo;

struct DeobfuscateOptions {
  bool strings = true;             // decode string arrays (J3: runs the decoders in the interpreter)
  bool proxies = true;             // inline proxy objects ({k: function (a, b) { return a + b; }})
  bool unflatten = true;           // undo switch-dispatch flattening ('3|0|1'.split('|') and state vars)
  bool protections = true;         // disarm self-defending, debug-protection, and domain-lock wrappers
  bool removeConsoleDisable = false; // opt-in: remove disableConsoleOutput (changes console.log output)
  bool unpack = true;              // unpack constant eval / new Function / setTimeout / JSFuck strings
  bool mba = true;                 // int32 bridge to arith: SiMBA MBA & Z3 opaque predicates (J4)
  bool devirtualize = true;        // J5: devirtualise JavaScript bytecode VM interpreters via `vm` dialect
  bool fold = true;
  bool normalizeLiterals = true;
};

struct DeobfuscateStats {
  unsigned decoded = 0;        // decoder calls replaced by their string
  unsigned decoders = 0;       // string-array functions, decoders, wrappers found
  bool machineryRemoved = false;
  std::string decodeNote;      // why decoding was not done (when it was not)
  unsigned proxyUses = 0;      // proxy-object uses inlined
  unsigned proxyObjects = 0;   // proxy objects removed
  unsigned unflattened = 0;    // dispatch loops undone
  unsigned protections = 0;    // self-defending / debug-protection / domain-lock wrappers disarmed
  unsigned unpacked = 0;       // eval / Function / setTimeout / JSFuck payloads unpacked
  unsigned mbaSimplified = 0;  // int32 MBA expressions simplified by SiMBA
  unsigned opaqueProved = 0;   // int32 opaque predicates proved by Z3
  unsigned vmDevirtualized = 0; // J5: VM calls devirtualised
  unsigned vmInsns = 0;        // J5: total virtual instructions traced
  unsigned expressions = 0;    // operator trees looked at
  unsigned folded = 0;         // trees that changed
  unsigned literals = 0;       // literals printed plainly
  unsigned deadBranches = 0;   // if branches never taken, removed
};

/// Rewrites `ast` in place (scopes are analysed as needed; analyse again
/// afterwards). With `irDump`, the folded expressions' IR is written there
/// (before folding); with `vmIRDump`, the `vm` + `js` dialect IR of
/// devirtualised JavaScript VMs is written there.
DeobfuscateStats deobfuscate(AST &ast, const DeobfuscateOptions &opts = {}, std::string *irDump = nullptr,
                             std::string *vmIRDump = nullptr);

} // namespace kraftwerk::js

#endif
