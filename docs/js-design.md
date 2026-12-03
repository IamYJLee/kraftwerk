# Kraftwerk for JavaScript: deobfuscation on MLIR (plan)

Status (2026-12-03): All milestones J1–J5 complete. J1: parser, scopes,
printer, Studio session, agent tools, naming job. J2: exact value semantics,
the full `js` dialect (expressions, properties, objects, arrays, calls,
environments, `to_bool` + `cf` control flow, `--emit=jsir` and
`--emit=jsir-ssa`), SSA constant/copy propagation. J3: sandboxed interpreter
(prototypes, safe RegExp, built-ins), string-array decoding (including
self-defending base64/RC4), proxy objects (literals, empty-object property
assignments, aliases), switch-dispatch and state-variable unflattening
(diamonds and `while` loops), dead branches, self-defending / debug-protection
/ domain-lock / opt-in console-disable recognisers, `eval` / `new Function` /
`setTimeout` / JSFuck unpacking, HTML `<script>` extraction, and Studio's
deobfuscated view, `js IR` tab, Strings pane and agent tools. J4: int32 bridge
to `arith` (SiMBA MBA & Z3 opaque predicates) and bundle/library/crypto
fingerprinting (`--emit=libraries`, `libraries` tool). J5: JavaScript VM
devirtualisation via the `vm` dialect (`--emit=vmir`, stack/encrypted/
handler-table/branching-register VMs). See "Implementation status" at the end.
Read with `docs/design.md`, `docs/dex-design.md` (the closest precedent: a
second front end with its own dialect, passes and Studio session) and
`docs/webui.md`.

## Goal

Open a JavaScript file (a script, an ES module, a bundle, the inline scripts
of an HTML page) and show readable, deobfuscated JavaScript in Kraftwerk
Studio, with the agent's tools. The result must be **equivalent** to the
input: every rewrite comes from exact evaluation or a proof, never a guess.
What cannot be decided stays as it was.

Outputs:

1. **Deobfuscated JavaScript** that still runs (the main output).
2. **A beautified view** with scope-aware renaming (works from day one, even
   before deobfuscation).
3. The `js` IR for inspection and for the agent.

Non-goals for v1: TypeScript and JSX input (compiled JavaScript only),
WebAssembly (could later go through the native lifter), running code in a
browser engine, minified-name recovery beyond the agent's suggestions.

## Is it possible?

Yes. JavaScript obfuscation is a source-to-source problem, and the work done
for native code and DEX carries over. A survey of what obfuscators do, and
how each one comes apart:

| Obfuscation (javascript-obfuscator / obfuscator.io and commercial tools) | Undone by |
| --- | --- |
| String array: all literals moved to one array, rotated at start-up, read through a decoder (`_0x3a1f(0x1b2)`), optionally base64 or RC4 encoded | The partial evaluator: run the array set-up and the rotation loop, then each decoder call with constant arguments; results become string literals |
| Hex identifiers (`_0x12ab`) | Scope-aware renaming (by the user, by the agent, by the naming job) |
| Numeric constants split (`-0x1*0x2a9+0x5d3*0x1+...`) | Constant folding with JS number semantics |
| Proxy objects and functions (`_0x4f2c['bXk'](a, b)` where `bXk: function(x, y) { return x + y; }`) | Object-literal tracking plus inlining of small pure functions |
| Control-flow flattening (`'3|1|0|2'.split('|')` and `switch` in `while (true)`) | Unflattening by state propagation: the same resolution idea as native computed jumps and the DEX plan |
| Dead code and opaque predicates (`if ('abc' === 'abd')`) | Folding, and Z3 proofs for int32 arithmetic (the existing prover) |
| MBA on integer expressions (`(a ^ b) + 2 * (a & b)`) | SiMBA once the expression is proven int32 (`\| 0`, bitwise ops) |
| `eval` / `Function` / packers (`eval(function(p,a,c,k,e,d){...})`, `eval(atob(...))`) | Evaluate the argument string, parse it, splice it in |
| Self-defending code, debug protection, domain locks | Recognisers for the known shapes, removal only when the guarded code is proven not to affect the result |
| JSFuck and similar encodings | The evaluator (they are constant expressions) |
| Virtual machines (bytecode plus an interpreter written in JavaScript) | Later: the `vm` dialect work (docs/vm-dialect.md) |

The hard part is not the transformations but JavaScript's semantics: `+` on
strings, ToNumber and ToInt32, getters and setters, prototypes, `this`,
closures, hoisting, `with`, direct `eval`. The rule that keeps it sound: the
evaluator and the passes handle a defined subset exactly and **refuse**
everything else (the code stays as it was, with a note), as the native
resolver does.

## Pipeline

```
.js / .mjs / .html -> tokenizer + parser (C++, ESTree-shaped AST, source positions)
                   -> scope analysis (bindings, hoisting, captures, direct eval)
                   -> js dialect (SSA for locals not captured; environments for the rest)
                   -> js passes (folding, evaluator, inlining, unflattening, MBA, unpacking)
                   -> JavaScript printer (structured back from the CFG) + beautifier
```

### Parser

A hand-written recursive-descent parser in C++ for ES2024 scripts and
modules, producing an ESTree-shaped AST with exact source ranges (Studio maps
every printed line back to the input, as the native views map lines to
addresses).

Why not the alternatives:
- **Babel through node** (available here: node 26, `@babel/parser` in
  `web/node_modules`): a runtime dependency on node, and Babel is not
  hardened against hostile input. It serves as the **test oracle** instead:
  the test corpus is parsed by both, and the ASTs are compared as JSON.
- **tree-sitter**: the library is installed, but not its JavaScript grammar
  (downloads are blocked), and tree-sitter trees are concrete syntax, not
  ESTree.

The parser reads hostile input: bounded recursion (deeply nested
expressions are an obfuscation technique), every limit checked, and fuzzed
like the Mach-O loader (docs/security.md).

### Scope analysis

Bindings per scope (`var` hoisted to the function, `let`/`const`/`class` per
block with the temporal dead zone, function declarations, parameters,
`arguments`, catch parameters), and for each identifier its binding or
"global". Captured variables (used by an inner function) and functions with
a direct `eval` or `with` are marked: their variables stay in environments,
never become SSA values. This is the analysis renaming needs, so it comes
first.

### The `js` dialect

The counterpart of `jir`: one value type `!js.value` (any JavaScript value),
with refinements once known (`!js.number`, `!js.string`, `!js.int32`,
`!js.bool`). Ops:

- **Values and arithmetic:**
  - constants: `js.const` (number, string, boolean, null, undefined);
  - `js.binary`: JavaScript operator semantics, with ToPrimitive, string
    concatenation and ToNumber;
  - `js.unary`, `js.typeof`, `js.compare` (strict and loose equality).
- **Objects and calls:**
  - properties: `js.get_prop`, `js.set_prop`, `js.delete_prop`;
  - literals: `js.object`, `js.array`;
  - functions and calls: `js.closure`, `js.call`, `js.new`.
- **Environments:** `js.env_get`, `js.env_set` for captured and global
  variables.
- **Control flow:** `cf` for branches and loops, plus try/catch/finally,
  `throw`, generators and `async` (refused at first).
- **Bridge to `arith`:** where both operands are proven int32 (bitwise
  operators, `| 0`, `>>> 0` for uint32), operations lower to `arith` on i32.
  That is where SiMBA, the Z3 path prover and opaque-predicate proofs apply
  unchanged.

### The evaluator

A partial evaluator over `js`, the JavaScript counterpart of the DEX plan's
`jir` interpreter and the native FunctionEmulator. Rules:

- **No host execution.** Hostile JavaScript is never run in node or any
  engine. Node's `vm` module is not a security boundary.
- **Budgets:** steps, allocations, string length, recursion.
- **Models for the built-ins decoders use:** `String.fromCharCode`,
  `charCodeAt`, `charAt`, `split`, `join`, `slice`, `substr`, `indexOf`,
  `replace` (string patterns), `parseInt`, `parseFloat`, `Number`,
  `toString(radix)`, `atob`, `btoa`, `decodeURIComponent`,
  `encodeURIComponent`, `escape`, `unescape`, `Array` push, shift, unshift
  and splice, `Math`, `JSON.parse`, `RegExp` (a small subset, else refuse).
- **Anything unmodelled refuses** (environment reads, `Date`, `Math.random`,
  DOM): the call stays.
- **Self-defending code** tests `Function.prototype.toString` and regex
  shapes. The evaluator answers with the original source text, so such
  checks pass the way they do in a browser.

### Passes

1. Cleanup: constant folding (exact IEEE double and ToInt32 rules), copy
   propagation, dead code, CSE where pure.
2. String arrays: find the array, its rotation and the decoder (by shape and
   by data flow); evaluate them; replace calls with constant arguments by
   literals; remove the machinery when nothing else uses it.
3. Proxy inlining: object literals whose properties are never written,
   holding small pure functions or constants, are inlined at their uses.
4. Unflattening: dispatch loops over a constant order string or a state
   variable, decided by folding or proofs, as in the native resolver.
5. Opaque predicates and MBA: through `arith` and the existing stack.
6. Unpacking: `eval`, `new Function`, and `setTimeout` with a string whose
   argument evaluates to a constant are parsed and spliced in, then the
   pipeline runs again (to a fixpoint, with a depth limit).
7. Recognisers: debug protection (`debugger` loops on timers), domain locks
   and self-defending wrappers, removed only when proven not to affect the
   rest.

### Printer

The IR is structured back into `if`/`while`/`for`/`switch`/`try` (the same
structuring the DEX pseudo-C uses) and printed as JavaScript, with the
user's and the agent's names. Original formatting is not kept; source ranges
are.

## Studio and the agent

- **A new session kind `js`:** open a `.js`, `.mjs` or `.html` file. Panes:
  - a function list: named functions, methods and anonymous closures,
    labelled by their position;
  - views: Original (beautified), Deobfuscated, `js` IR;
  - a Strings pane listing the decoded string array.
- **Project database, as for binaries and DEX:** names for bindings
  (scope-aware: renaming `_0x12ab` renames exactly its binding) and
  comments.
- **Agent tools:** `view_function`, `rename` (bindings, the same rules as
  `rename_variables`), `comment`, `strings`, `evaluate` (the evaluator on an
  expression, with budgets), `xrefs` (uses of a binding or property name).
  The naming job ("Name functions…") names functions and variables from the
  deobfuscated code.
- **CLI:** `kraftwerk-js` (like `kraftwerk-dex`), for scripts and tests.

## Validation

- **Parser:** the Babel AST as the oracle on a corpus (node is local);
  fuzzing.
- **Equivalence (difftest):** run the original and the deobfuscated script on
  the same inputs in node. This is only for the test corpus, which we write
  or trust: it executes code, like `kraftwerk-difftest` for native code.
- **Corpus:** obfuscated fixtures with known plain sources. The obfuscator
  javascript-obfuscator is not installed and downloads are blocked here. So
  either the user provides samples or allows installing it, or the first
  fixtures are hand-written in its styles.

## Milestones

| | Content | Useful on its own |
| --- | --- | --- |
| J1 | Parser, scope analysis, beautifier, Studio `js` session with scope-aware rename and comments, agent tools (view, rename), Babel-oracle tests, fuzzing | Yes: reading minified code with names |
| J2 | `js` dialect, lowering to SSA, folding with JavaScript semantics, the printer from IR, node difftest | Constant splitting and dead code gone |
| J3 | Evaluator; string arrays, proxy inlining, unflattening, unpacking, recognisers | Typical obfuscator.io output readable |
| J4 | int32 bridge to `arith`: MBA, opaque predicates with Z3; the naming job for JavaScript; library recognition (known bundle modules by fingerprint) | Commercial-grade arithmetic obfuscation |
| J5 | JavaScript VMs (interpreter loops) through the `vm` dialect | Virtualised scripts |

J1 is a contained piece: a parser, a scope pass and a printer, plus Studio
wiring modelled on DEX. J3 is where most of the value and most of the
semantic care is.

## Risks

- **JavaScript semantics are large.** Mitigation: exact subset, refuse the
  rest; difftest on every pass.
- **Big bundles** (webpack, several MB): the parser and scope pass must be
  linear; the passes run per function on demand, as lifts do.
- **Dynamic code** (`eval` with runtime strings, `Function` from network
  data): stays unresolved, marked.
- **Obfuscators change their output.** Shape recognisers are fragile.
  Data-flow recognition (an array read only through one decoder) is more
  robust and comes first.

## Questions for the user

1. Samples: which obfuscators matter (obfuscator.io, Jscrambler, a VM-based
   protector, packers)? Can you provide samples, or allow installing
   javascript-obfuscator to generate fixtures?
2. Must the deobfuscated output stay runnable JavaScript, or is readable
   pseudo-JavaScript enough? (The plan assumes runnable.)
3. Is node acceptable as a test-only dependency (parser oracle, difftest)?
4. Should HTML pages (inline scripts, event handlers) be in v1?

## Implementation status

**J1 core (2026-12-03):** `lib/JS` (`include/kraftwerk/JS`), tool
`kraftwerk-js`, tests `test/JS`.

- **Parser** (`Parser.cpp`): ES2024 scripts and modules into an ESTree-shaped
  tree (`AST.h`: one node struct, slots per type, ESTree JSON and a canonical
  form). Hostile input: a nesting limit while parsing (1500), a depth limit
  on the finished tree (20000; chains like `a+b+c...` are built in a loop),
  and tree consumers run on a thread with a 1 GB stack
  (`runWithLargeStack`).
  - Checked against Babel 7.29 (ESTree mode, `utils/js-oracle.mjs`): all
    3,047 JavaScript files of `web/node_modules` and node's own packages
    give the same tree (`utils/js-oracle-corpus.mjs`; Babel rejects 2).
  - Fuzzed: 1,500 mutated files, no crash or hang.
  - The 9 MB TypeScript compiler parses in 0.38 s.
  - Not supported: TypeScript, JSX, decorators, HTML-like comments.
  - More permissive than Babel on some early errors (`"use strict"` with
    non-simple parameters, `new.target` outside functions), which doesn't
    matter for a deobfuscator (its input runs in real engines).
- **Scope analysis** (`Scope.cpp`):
  - Hoisting: `var` and functions to the function scope; `let`, `const` and
    `class` per block; Annex B block functions as one binding registered in
    both scopes.
  - Scopes for parameters, catch clauses, classes (with the inner name of a
    class expression) and a function expression's own name.
  - Bindings reachable by name (direct `eval`, references inside `with`)
    are marked and never renamed.
  - Renaming checks the new name by resolving every affected identifier
    again: clashes, shadowing and captured globals are refused with the
    line:column where meaning would change.
- **Printer** (`Printer.cpp`):
  - Formatted JavaScript with the renames. Parentheses come from precedence
    and the statement-start rules.
  - Shorthand properties, imports and exports are expanded when a rename
    separates a property name from its variable.
  - Checks: printing and parsing again gives the same tree for all corpus
    files; V8 (`node --check`) accepts the printed code (429 sampled files).
- **`kraftwerk-js`:** `--emit=js|scopes|canonical|estree|roundtrip` and
  `--rename=LINE:COL=NAME`.

**J1 Studio (2026-12-03):** `JsSession`/`JsTools` in `lib/Service`, the
`js` session kind in kraftwerk-server (`/api/js/view|binding|rename`, the
JavaScript agent), `web/src/components/JsPanes.tsx` (code with a
JavaScript highlighter, functions, agent; `n` renames), renames in the
project database keyed by declaration offset and original name. Test:
`test/JS/session.test`.

**Naming job (2026-12-03):** "Name functions…" for JavaScript
(`runJsNaming`, docs/webui.md), comments above functions in the view.
Test: `test/JS/naming.test`.

**Samples:** `/home/adam/javascript-obfuscator` (javascript-obfuscator
5.11.0, source checkout) cannot run without its dependencies (`yarn
install && yarn build` needs the network). Its 600 test fixtures parse to
the same trees as Babel's. Its string-array and decoder templates
(`src/custom-code-helpers`) are the reference for J3's recognisers.

**Samples generated (2026-12-03):** the obfuscator is built at
`/home/adam/github/javascript-obfuscator`. `test/Inputs/js/obfuscated`
holds `programs/features.js` under six option sets (see its README).
Checked on those and on the obfuscator's sha256 and astring fixtures (10
option sets each):
- parse and round trip on all of them;
- in node, the formatted code behaves like the obfuscated code for every
  set without self-defending;
- with self-defending (the low/medium/high presets and the mangled set),
  the formatted code hangs on purpose: it checks its own formatting with a
  regex. Disarming it is a J3 recogniser.

**J2 step 1 (2026-12-03):** expression level.
- **Semantics** (`lib/JS/Semantics.cpp`): ECMAScript's rules for
  primitives.
  - Conversions: StringToNumber (whitespace, 0x/0o/0b, Infinity), ToString
    (Number::toString), ToBoolean, ToInt32/ToUint32.
  - Operators: all unary ones, and all binary ones except `in` and
    `instanceof`.
  - Edge cases: loose equality, string comparison by UTF-16 units, `**`'s
    NaN and |1|^±∞ cases, `%` as fmod.
  - Anything needing an object's valueOf/toString or BigInt is not decided.
- **The `js` dialect** (`include/kraftwerk/Dialect/JS`):
  - `js.constant`, `js.unary`, `js.binary`, `js.logical`, `js.conditional`
    with folders on the semantics.
  - `js.leaf` for unmodelled subexpressions (kind "object" for fresh
    side-effect-free array/object literals, "function" for function
    expressions: truthy, typeof known).
  - Short circuits and `?:` drop an operand only where JavaScript would
    not evaluate it.
- **`lib/JS/Deobfuscate.cpp`** (`kraftwerk-js --deobfuscate`,
  `--emit=jsir`):
  - every maximal operator tree is lowered to a func.func, folded by the
    greedy driver and raised back when an operator went away (leaves are
    the original nodes);
  - results that have no literal form are written as expressions no local
    can shadow: NaN `0 / 0`, ±∞ `±1 / 0`, −0 `-0`, undefined `void 0`;
  - literals with escapes or in hex print plainly;
  - string member keys and non-computed property keys that are names
    print as names (`obj['from']` → `obj.from`).
- **Checks:**
  - `test/JS/fold.test`;
  - `fold-semantics.test`: 4000 random constant expressions over tricky
    values, the same type and exact value in node before and after
    folding;
  - `deobfuscate.test`: the six samples behave as their obfuscated
    originals in node, via `utils/js-run.js`.

**Next:** J3. The evaluator is first: string arrays (the `aN_0x...(idx)`
calls left in the samples), rotation, base64/RC4 decoders, proxy objects,
unflattening, and disarming self-defending code. A statement-level SSA
form in the `js` dialect comes with it, where the evaluator needs one.

**J3 step 1 (2026-12-03): string arrays.**
- **Interpreter** (`lib/JS/Interpreter.cpp`): a tree-walking evaluator over
  the AST, sandboxed.
  - What it covers: closures; objects, arrays and functions with
    properties; try/catch/finally with JavaScript exceptions; all loops,
    switch and labels; and the built-ins decoders use (parseInt,
    String.fromCharCode, decodeURIComponent, atob, string, array and number
    methods, Math, call/apply).
  - Function toString gives the original source text, so self-checks see
    what the obfuscator wrote.
  - Limits: 200M steps per entry and 2G in all, 2M allocations,
    16M-character strings, 10000 nested calls.
  - Failure mode: anything unmodelled (classes, generators, regex, `in`,
    `instanceof`, destructuring) is an exception no JavaScript code can
    catch, and the call is left as it was.
- **The pass** (`StringArrayDecoder` in `lib/JS/Deobfuscate.cpp`), run
  before folding:
  1. Find the array function: an array of five or more string literals,
     using nothing outside itself.
  2. Find the decoders: they use the array function directly and only the
     machinery and built-ins.
  3. Find the wrappers: `return D(...)` with arguments made of their own
     parameters and constants, nested ones included.
  4. Find the aliases: copies of those, never assigned.
  5. Find the rotation: an IIFE given the array function, using only the
     machinery.
  6. Run the machinery, then replace every call with constant arguments by
     its string.
  7. Remove the machinery once nothing outside refers to it. Aliases of
     aliases are counted to a fixpoint.
  The program's own functions are never evaluated, even pure ones.
- **Results:** on the 18 non-self-defending samples (features, sha256 and
  astring; base64 and RC4 included), the strings are decoded and the
  machinery removed in all of them, and each behaves as its obfuscated
  original in node. astring with RC4 decodes 758 calls in 0.9 s.
- **Tests:** `test/JS/strings.test` (the RC4 sample, misbehaving decoders,
  a decoder depending on outside state) and `deobfuscate.test`.
- `KRAFTWERK_JS_DEBUG=1` prints why a call was not decoded and what keeps
  the machinery.

**Next (J3):**
- proxy objects (`_0x4b3525.EXAZK(a, b)` -> `a < b`; the cff samples);
- control-flow unflattening (`'3|0|2|1'.split('|')` dispatch loops);
- dead code from `if (false)` (folded tests);
- self-defending and debug-protection recognisers;
- `eval`/`Function` unpacking;
- the deobfuscated view in Studio.

**J3 step 2 (2026-12-03): proxies, unflattening, dead branches.** In
`lib/JS/Deobfuscate.cpp`, run after string decoding and repeated while
anything changes. The loop test and the order string are folded before
unflattening.
- **Proxy objects** (`ProxyInliner`): `const P = {k: 'lit', f: function (a,
  b) { return a OP b; }, g: function (a, b) { return a(b); }}`.
  - What qualifies: P is never written and only read as P.k / P.k(...); it
    has a proxy function or random five-letter keys (a plain constants
    object like `{lowest: 4}` is the program's own).
  - Rewrites: P.k becomes the literal, P.f(x, y) becomes x OP y; P.g(x,
    y) becomes x(y), or (0, o.m)(y) when the callee is a member, so `this`
    stays undefined.
  - A logical operator is inlined only when its second operand is
    harmless, since the call evaluated it unconditionally.
  - Arity must match.
  - Objects with every use inlined are removed.
- **Unflattening** (`Unflattener`): `const ORDER = 'a|b'.split('|'); let
  IDX = 0; while (true) { switch (ORDER[IDX++]) {...} break; }` becomes the
  case bodies in order, up to the first return or throw. Conditions:
  - ORDER and IDX are used only there;
  - no key appears twice (that would be a real loop);
  - every case ends in continue, return or throw;
  - nothing else breaks out of a case;
  - no function declarations in cases;
  - case-level declarations clash with nothing in the enclosing block.
- **Dead branches:** `if` with a constant test keeps the taken branch.
  What the other branch declared with `var` or as a block function stays
  declared (`var x;`), since it is hoisted either way. A taken block is
  unwrapped when it declares nothing block-scoped.
- **Clean code is left alone where it should be.**
  - Numbers print in decimal only when most of a file's numbers are hex
    (the obfuscator's habit), never for exponent forms.
  - Strings are rewritten only when they have \x or \u escapes.
- **Results:**
  - astring with control-flow flattening: 240 proxy uses inlined, 56
    objects removed, 4 dispatch loops undone;
  - every one of the 18 samples behaves as its obfuscated original;
  - the 3,047-file real-world corpus deobfuscates without error, every
    output re-parses and V8 accepts the 333 checked, and no proxy inlining
    fires on it.
- **Tests:** `test/JS/proxies.test`, `test/JS/unflatten.test`.

**J3 step 3 (2026-12-03): protections, unpacking, presets, and Studio.**
- **Interpreter extensions** (`lib/JS/Interpreter.cpp`):
  - Prototype chains on `new` and `Function.prototype`; `Function.prototype.bind`.
  - Safe `RegExp` subset (literals, `new RegExp`, `test`, `exec`, and
    `String.prototype.replace`/`match`/`search`/`split` with string or
    function replacers), rejecting nested quantifiers (ReDoS), lookbehinds,
    and unsupported flags.
  - Built-ins: `btoa`, `encodeURIComponent`, `escape`, `unescape`,
    `JSON.parse`, `Object.keys`/`values`/`entries`, `Array.isArray`,
    `Number.isNaN`/`isFinite`/`isInteger`, `String.fromCodePoint`.
  - Unlocks string-array decoding on the `medium` (124 calls) and `high`
    (610 calls) presets, whose self-defending base64/RC4 decoders use
    `new StatesClass(...)` and `new RegExp(...)`.
- **Proxy inliner** (`ProxyInliner` in `lib/JS/Deobfuscate.cpp`):
  - Also handles empty-object population (`const P = {}; P.k = ...;`,
    including comma-separated sequence assignments), proxy aliases
    (`const Q = P;`), and unary proxies.
  - Folding runs before proxy inlining in each fixpoint round so split
    strings inside proxy objects fold first and nested proxy chains unwind.
- **Protection recognisers** (`ProtectionRemover` in `lib/JS/Deobfuscate.cpp`):
  - Self-defending wrappers (`(((.+)+)+)+$` ReDoS check under a
    single-call controller), removed only when the callback is proven pure
    and every call discards its result.
  - Debug-protection functions (`while (true) {}` + `debugger`), call
    wrappers, and `setInterval` IIFEs (standalone or inside sequence
    expressions), plus unused single-call controllers.
  - Samples added in `test/Inputs/js/obfuscated`: `features.debug.js`,
    `features.low.js`, `features.medium.js`, `features.high.js`; all 10
    samples difftest identically against their obfuscated originals in node.
  - Test: `test/JS/protections.test`, `test/JS/deobfuscate.test`.
- **Unpacking** (`Unpacker` in `lib/JS/Deobfuscate.cpp`):
  - Self-contained `eval(...)` (including Dean Edwards `p,a,c,k,e,d`
    packers, `eval(atob(...))`, and nested `eval`), `new Function(...)` /
    `Function(...)`, and `setTimeout`/`setInterval` string payloads are
    evaluated in the sandboxed interpreter, parsed, imported with valid
    source offsets, spliced in, and re-deobfuscated to a fixpoint (up to 6
    rounds).
  - Refuses `new Function` / `setTimeout` when any global referenced by the
    payload is shadowed by an enclosing local binding or would mismatch
    strict-mode `this`.
  - Test: `test/JS/unpack.test`.
- **Studio deobfuscation view and agent tools** (`JsSession`, `JsTools`,
  `kraftwerk-server`, `web/src/components/JsPanes.tsx`):
  - `deobfuscate` checkbox in the JavaScript Code pane (like DEX's,
    persisted in `localStorage` and `?deobf=1|0`), `JavaScript` and `js IR`
    tabs, deobfuscation stats footer, filterable `Strings` pane, and `;`
    shortcut for function comments.
  - `JsSession` keeps original and lazily-deobfuscated ASTs in sync for
    renames and comments persisted in SQLite.
  - New agent tools: `deobfuscate`, `comment`, `strings`, `xrefs`, and
    `evaluate` (sandboxed expression evaluation).
  - Test: `test/JS/studio-deobf.test`.

**J2 step 2 & J3 step 4 (2026-12-03): full `js` SSA IR, state-variable unflattening, JSFuck, domain-lock, HTML.**
- **Full `js` dialect & function-level SSA** (`include/kraftwerk/Dialect/JS/JSOps.td`,
  `lib/JS/SSA.cpp`):
  - Added `js.to_bool` (with folder for constants and fresh objects/closures),
    `js.env_get`/`js.env_set`, `js.get_prop`/`js.set_prop`/`js.delete_prop`,
    `js.object`, `js.array`, `js.closure`, `js.call`, `js.new`, `js.throw`.
  - `emitFunctionJSIR` (`kraftwerk-js --emit=jsir-ssa`) lowers functions to
    `func.func` with SSA block-argument phis for uncaptured locals, `cf`
    branches/loops, and `js.env_get`/`env_set` for captured/global variables,
    and optimizes with MLIR canonicalization and CSE.
  - `propagateSSAConstants` propagates single-assignment uncaptured obfuscator
    locals with shadowing checks.
  - Test: `test/JS/jsir-ssa.test`.
- **State-variable unflattening** (`StateUnflattener` in `lib/JS/Deobfuscate.cpp`):
  - Reconstructs numeric and string state-variable `while`/`switch` dispatch
    loops into straight-line code, `if`/`else` diamonds (earliest common
    merge), and `while` loops.
  - Test: `test/JS/state-unflatten.test`.
- **JSFuck, domain-lock, console-disable, HTML**:
  - `Unpacker` handles constructor-chain calls (`[]["flat"]["constructor"](...)()`
    and raw JSFuck expressions evaluated via the sandboxed interpreter).
  - `ProtectionRemover` disarms `DomainLockTemplate` and (opt-in via
    `--remove-console-disable`) `ConsoleOutputDisableTemplate`.
  - `extractHTMLScripts` lets `kraftwerk-js` and `JsSession` open `.html`/`.htm`
    files directly (extracting inline JS `<script>` tags, skipping external
    `src=` and non-JS `type=`).
  - `kraftwerk-js` added to `install(TARGETS ...)` in `CMakeLists.txt`.
  - Test: `test/JS/jsfuck-domain.test`.

**J4 (2026-12-03): int32 bridge to `arith` (SiMBA & Z3) and bundle/library recognition.**
- `Int32Bridge` in `lib/JS/Deobfuscate.cpp` (built when `KRAFTWERK_HAVE_SIMBA`
  is enabled):
  - Lowers exact int32/uint32 JavaScript subexpressions (bitwise operators,
    `Math.imul`, and `+`/`-`/`*` proven to stay strictly below $2^{53}$ so
    IEEE-754 double arithmetic is bit-exact) to MLIR `arith` on `i32`.
  - Runs `SimplifyMBAPass` (SiMBA with Z3 proof) + CSE + canonicalization
    and raises simplified trees back preserving exact JS `ToInt32` semantics
    even for non-numeric inputs.
  - Runs `mba::proveConstantCondition` (Z3) on int32/uint32 comparisons and
    `if` tests to fold opaque predicates and eliminate dead branches.
  - Test: `test/JS/mba.test` (difftested in node over strings, floats,
    `NaN`, `undefined`, and `INT32` boundaries).
- **Bundle & library recognition** (`lib/JS/Bundles.cpp`):
  - Identifies webpack (v4/v5, module counts), Browserify, UMD, Parcel,
    Babel/TypeScript/regenerator helpers, cryptographic/hash constants
    (SHA-256, SHA-1, MD5, AES S-box, CRC32, FNV-1a, ChaCha20, Base64), and
    well-known libraries.
  - Exposed via `kraftwerk-js --emit=libraries`, `JsSession::libraries()`,
    `/api/js/libraries`, and the `libraries` agent tool.
  - Test: `test/JS/bundles.test`.

**J5 (2026-12-03): JavaScript VM devirtualisation via the `vm` dialect.**
- `lib/JS/VMDevirt.cpp` (`include/kraftwerk/JS/VMDevirt.h`):
  - Recognises JavaScript bytecode interpreters (stack VMs, rolling-key
    encrypted bytecode VMs, handler-table VMs, and branching register VMs)
    invoked with constant bytecode arrays and symbolic user inputs.
  - Symbolically partially-evaluates the interpreter with concrete
    bytecode/pc/key/stack/registers and symbolic `!js.value` inputs, emitting
    `vm.enter`, `vm.insn` (per fetched virtual instruction), `js.*` ops, and
    `vm.exit`, forking acyclic symbolic branches into `js.conditional`.
  - Runs MLIR canonicalization + CSE, optionally prints the `vm` + `js` IR
    (`kraftwerk-js --emit=vmir`), raises the recovered expression back into
    JavaScript (never duplicating side-effectful call arguments), and prunes
    unused interpreter functions and bytecode arrays.
  - Test: `test/JS/vm-devirt.test` (all 4 VM styles verified via `--emit=vmir`
    and node difftest).
