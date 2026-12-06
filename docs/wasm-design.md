# Kraftwerk for WebAssembly: lifting and deobfuscation on MLIR (plan)

Status: planned (not started). Read with `docs/design.md` (the native lifter),
`docs/dex-design.md`, `docs/js-design.md` (the two existing non-native front
ends, each with its own dialect, passes, CLI tool and Studio session),
`docs/vm-dialect.md`, and `docs/webui.md`.

## Goal

Open a WebAssembly module (a standalone `.wasm` file, or a module embedded
inside a JavaScript bundle / HTML page), lift it into MLIR, simplify and
deobfuscate it there, and emit:

1. **Pseudo-C** (via the existing `PseudoC` printer): readable C per function
   with recovered names, promoted shadow-stack locals, structured
   `if`/`while`/`switch`, resolved `call_indirect` targets, and readable
   linear-memory accesses.
2. **WAT** (WebAssembly Text format): canonical disassembly synced to module
   byte offsets, for browsing and cross-referencing in Kraftwerk Studio.
3. **LLVM IR** (plain and `-O2`, plus recompiled host assembly if wanted):
   reusing the existing LLVM-level passes (MBA, `PseudoC`, `cve_match`).
4. **Optional (W5):** re-emitted `.wasm` (deobfuscated or patched), the
   counterpart of `dex-design.md`'s optional D5 APK rewriting.

The same soundness rule applies as in the native, DEX and JavaScript front
ends: every rewrite comes from exact evaluation or a proof, never a guess.
What cannot be decided (an open `call_indirect`, an undecided `br_table`, an
import with unknown side effects) stays explicit in the IR with a note.

Non-goals for v1: Component Model WIT generation (core modules embedded inside
a component can be extracted, though), WasmGC (`struct`/`array`/`i31` heap
types — parse and refuse cleanly until needed), executing untrusted `.wasm` in
V8/Node or Wasmtime outside the test suite.

## Why MLIR fits

- **Already typed and structured.** Validated WebAssembly has statically typed
  values (`i32`, `i64`, `f32`, `f64`, `v128`, `funcref`, `externref`), no CPU
  flags, no overlapping partial registers, and structured blocks
  (`block`/`loop`/`if`/`br`/`br_table`). Stack-to-SSA lifting is a single
  linear abstract-interpretation pass per function.
- **Exact match to `arith`, `math`, `vector` and `cf`.** Wasm `i32`/`i64`
  two's-complement arithmetic, masked shift counts (mod 32/64), rotates,
  `clz`/`ctz`/`popcnt`, IEEE-754 floats, and `v128` SIMD map directly onto
  standard MLIR dialects. That means the entire existing deobfuscation stack —
  SiMBA++ MBA simplification, `mba::proveConstantCondition` (Z3), edge and
  path opaque-predicate proofs, and `PseudoC` — applies without re-implementing
  any of it.
- **Shadow-stack promotion mirrors native stack promotion.** C, C++ and Rust
  compiled to Wasm keep their stack frame in linear memory off a mutable `i32`
  global (`__stack_pointer`, typically `global 0`). Promoting constant-offset
  loads and stores off `__stack_pointer` into SSA values is the exact analogue
  of `PromoteStackSlots` in `lib/Target/X86/`.
- **Linear memory as an explicit token chain.** Threading an explicit
  `!wasm.mem` token through loads, stores, `memory.copy`/`fill`/`grow`, and
  calls gives sound store-to-load forwarding and constant `data`-segment
  folding (`FoldImageLoads`'s counterpart) without unsound alias assumptions.
- **Explicit traps, never UB.** Division by zero, `INT_MIN / -1`, trapping
  float-to-int overflow, out-of-bounds memory/table access, `unreachable`, and
  `call_indirect` signature mismatch stay explicit (`wasm.div_s`,
  `wasm.trunc_s`, `wasm.trap`) until proven safe — never silently lowered to
  LLVM UB.

## Obfuscation survey

What real-world Wasm obfuscators (OLLVM/Tigress/Binaryen passes, Emscripten
protectors, web anti-bot / DRM / anti-cheat modules) do, and how each one
comes apart on this pipeline:

| Obfuscation | Undone by |
| --- | --- |
| Control-flow flattening (`loop` + `block` + `br_table` on a state `local`; Wasm has no arbitrary `goto`, so *all* CFF and irreducible CFGs lower to this shape) | State propagation and jump threading (`cf.switch` / `cf.cond_br`), with Z3 proofs and re-proving to a fixpoint |
| Indirect call obfuscation (`call_indirect` through `funcref` tables with computed/obfuscated indices) | Constant/range propagation, `elem`-segment folding, and exact type-signature filtering (Wasm narrows targets by function signature) |
| Mixed boolean-arithmetic (MBA) on `i32`/`i64` | SiMBA++ (`SimplifyMBA`) directly on `arith` |
| Opaque predicates (`br_if` guarded by algebraically constant expressions) | `mba::proveConstantCondition` and path-sensitive `EdgeProver` (Z3) |
| Encrypted strings and tables (decrypted in `start` / `__wasm_call_ctors` or by per-call helper functions) | Bounded sandboxed evaluator running `start` or pure decryptor calls over linear memory; results folded as constants |
| Shadow-stack obfuscation and spilled temporaries | Store-to-load forwarding on `!wasm.mem` + `__stack_pointer` slot promotion |
| Embedded bytecode VMs (C/Rust interpreter compiled to `.wasm` executing constant bytecode from a `data` segment) | Existing `vm` dialect (`vm.enter`/`vm.insn`/`vm.exit`), partially evaluating the Wasm interpreter over constant bytecode |
| Stripped `name` section and Emscripten/WASI/Rust/Go runtime bloat | Runtime/stdlib/crypto fingerprinting + Studio's bottom-up LLM naming job ("Name functions…") |
| `.wasm` hidden inside obfuscated JS/HTML (base64, byte arrays, `WebAssembly.instantiate`) | `JsSession` / `kraftwerk-js` detects decoded `\0asm` payloads and extracts them into a Wasm session |

## Pipeline

```
.wasm (or extracted from .js / .html)
     │  own C++ binary decoder (LEB128, sections 0–12, custom `name` & DWARF)
     ▼
WasmModule / WAT    decoded module & instructions (prints as WAT with byte offsets)
     │  stack-to-SSA lifter (typed operand stack, locals, explicit !wasm.mem & traps)
     ▼
wasm + arith / math / vector / cf
     │  shadow-stack promotion (__stack_pointer), data-segment folding,
     │  call_indirect resolution, br_table unflattening,
     │  MBA (SiMBA++), Z3 opaque predicates, start/decryptor evaluation,
     │  VM devirtualization (vm)
     ▼
LLVM IR  ──►  Pseudo C · WAT · LLVM IR (-O2) · (optional) deobfuscated .wasm
```

## Front end

### Binary decoder

A hand-written C++ decoder (`lib/Wasm/Module.cpp`, `lib/Wasm/Decoder.cpp`),
with no dependency on `wabt` or `binaryen`:

- **Format coverage (Wasm Core 2.0 + common extensions):**
  - Magic `\0asm` + version `1`, sections 0–12 (Custom, Type, Import,
    Function, Table, Memory, Global, Export, Start, Element, Code, Data,
    DataCount).
  - Core MVP + Sign-extension, Non-trapping float-to-int conversions, Bulk
    memory (`memory.copy`/`fill`/`init`, `data.drop`), Multi-value, Reference
    types (`funcref`/`externref`, multi-table), Fixed-width SIMD (`v128`, `0xfd`
    prefix), Tail calls (`return_call`, `return_call_indirect`), and Exception
    handling (`try_table`/`throw` — parsed cleanly; lowered or left explicit).
  - Custom sections: `name` (module, function, local, label, type, table,
    memory, global, elem, data subsections), `producers`, `sourceMappingURL`,
    and DWARF `.debug_*` sections (wired into `lib/Service/DebugTypes.cpp` so
    struct layouts and `cve_match` work on Wasm binaries with debug info).
- **TableGen opcode spec (`include/kraftwerk/Dialect/Wasm/WasmOpcodes.td`):**
  - One table drives decoding, immediate parsing, stack-effect metadata, and
    WAT printing (`kraftwerk-tblgen -gen-wasm-opcodes`), matching the DEX
    front end (`DexOps.td`).
- **Hostile-input hardening (cf. `docs/security.md`):**
  - Every LEB128 decoder checks canonical bit width and remaining bytes;
    every section size, vector count, memory/table page limit, block nesting
    depth, and total instruction count is bounded up front so a 200-byte
    crafted `.wasm` cannot trigger a multi-GB allocation or stack overflow.
  - Tolerates obfuscator quirks (unknown custom sections, duplicate/corrupt
    `name` entries, trailing bytes) with diagnostics instead of crashing.
  - Fuzzed like the Mach-O loader and JS parser.

### WAT printer

Prints canonical WAT directly from `WasmModule` with exact module byte offsets
attached to every instruction and function header, so Studio can sync cursor
movement between WAT, Graph, Hex (linear memory), and Pseudo C.

## Dialects and SSA lifting

Rather than duplicating 200+ arithmetic and SIMD ops that already exist in
MLIR, we keep decoded instructions in the lightweight C++ `WasmModule` (for
fast WAT printing, xrefs, and decoding) and lift functions into **one `wasm`
MLIR dialect** (`include/kraftwerk/Dialect/Wasm/`) combined with standard
`func`, `arith`, `math`, `vector`, and `cf`:

- **Types:**
  - `i32`, `i64`, `f32`, `f64`, `vector<16xi8>` / `<4xi32>` / `<2xi64>` /
    `<4xf32>` / `<2xf64>` (for `v128` via `vector.bitcast`),
  - `!wasm.funcref`, `!wasm.externref`,
  - `!wasm.mem` (linear-memory state token, counterpart of `!mach.mem`).
- **Ops in `wasm`:**
  - **Linear memory:** `wasm.load` / `wasm.store` (with memory index,
    alignment, offset, and sign/zero-extending width `i8`/`i16`/`i32`),
    `wasm.memory_size`, `wasm.memory_grow`, `wasm.memory_copy`,
    `wasm.memory_fill`, `wasm.memory_init`, `wasm.data_drop`.
  - **Globals & tables:** `wasm.global_get`, `wasm.global_set`,
    `wasm.table_get`, `wasm.table_set`, `wasm.table_size`, `wasm.table_grow`,
    `wasm.ref_func`, `wasm.ref_null`, `wasm.ref_is_null`.
  - **Calls:** `wasm.call` (direct, carrying `!wasm.mem`), `wasm.call_indirect`
    (table index, expected type index, index value, args, `!wasm.mem`),
    `wasm.return_call`, `wasm.return_call_indirect`.
  - **Trapping arithmetic & conversions:** `wasm.div_s`, `wasm.div_u`,
    `wasm.rem_s`, `wasm.rem_u`, `wasm.trunc_s`, `wasm.trunc_u` (trapping
    variants), `wasm.trunc_sat_s`, `wasm.trunc_sat_u` (saturating),
    `wasm.trap` (`unreachable`).
  - **Float exactness:** `wasm.min`/`wasm.max` (Wasm NaN propagation differs
    from LLVM `minnum`/`maxnum`), `wasm.nearest` (ties-to-even).
- **Stack-to-SSA lifting (`lib/Target/Wasm/LiftWasm.cpp`):**
  - Walks the structured Wasm control stack (`block`, `loop`, `if`/`else`),
    maintaining a symbolic operand stack and per-local SSA map.
  - Structured targets become `cf.br` / `cf.cond_br` / `cf.switch` (`br_table`)
    with block arguments for live locals, loop-carried values, block results,
    and `!wasm.mem` — then standard MLIR canonicalize + CSE prunes dead block
    arguments.
  - Polymorphic dead code after `br`/`return`/`unreachable` is skipped
    cleanly per the Wasm validation spec (with a diagnostic if a function
    contains unreachable junk).
  - Byte offsets are attached as `NameLoc`s so every line in `wasm` IR,
    LLVM IR, `-O2`, and Pseudo C maps back to its WAT instruction offset.

## Passes

Iterated to a fixpoint (bounded, with stats):

1. **Cleanup:** canonicalize, CSE, SCCP, dead-block elimination, trivial
   `local.tee` / copy folding, `wasm.div_s` / `wasm.rem_s` -> `arith.divsi` /
   `arith.remsi` when divisor is a non-zero constant (and not `-1` for signed).
2. **Shadow-stack promotion (`PromoteWasmStack`):**
   - Identifies the stack-pointer global (`__stack_pointer` by name or by the
     standard prologue/epilogue pattern `sp = global.get g - K; global.set g sp;
     ...; global.set g (sp + K)`).
   - Promotes non-escaping constant-offset `wasm.load`/`wasm.store` off `sp`
     to SSA values and removes the prologue/epilogue bookkeeping when nothing
     else observes `sp`.
   - Store-to-load forwarding on `!wasm.mem` (same-base + constant offset,
     matching `mach.load` forwarding) cleans up remaining local spills even
     when a frame escapes partially.
3. **Constant data-segment folding (`FoldWasmData`):**
   - Loads from known-constant addresses in active `data` segments (when no
     aliasing store/call sits on the `!wasm.mem` chain, or under `--snapshot` /
     post-`start` read-only assumptions) fold to constants.
   - Enables constant jump tables, string literals, and crypto S-boxes in
     linear memory to surface immediately.
4. **`call_indirect` resolution:**
   - When the table index is constant (or bounded to a small range by range
     analysis) and the table's `elem` entries are immutable (no `table.set` /
     `table.init` writes, or post-init snapshot), resolves `wasm.call_indirect`
     to a direct `wasm.call` (or a small typed dispatch over the exact
     signature-matching candidates).
5. **Control-flow unflattening:**
   - Rewrites `loop` + `br_table` (`cf.switch`) and `br_if` state-machine
     dispatchers by state propagation and jump threading (the exact mechanism
     in `lib/Target/Dalvik/Deobfuscate.cpp` and `lib/Target/X86/Resolve.cpp`),
     using `mba::proveConstantCondition` and path-sensitive `EdgeProver` (Z3)
     for opaque state transitions.
6. **MBA and opaque predicates:**
   - Runs `SimplifyMBA` (SiMBA++) on `arith` ops and Z3 condition proofs on
     `cf.cond_br`, re-proving across iterations with stubs until the fixpoint.
7. **Sandboxed partial evaluation (`lib/Wasm/Interpreter.cpp`):**
   - Bounded, deterministic C++ interpreter over `WasmModule` / lifted IR
     (sparse copy-on-write 64 KiB pages, step/memory/call-depth budgets, zero
     host execution; any unmodelled import refuses cleanly).
   - Evaluates the `start` function / `__wasm_call_ctors` (opt-in `--run-start`
     or stated-assumption mode) to capture decrypted `data` segments, and
     evaluates pure decryptor helpers called with constant arguments.
8. **VM devirtualization (`lib/Wasm/VMDevirt.cpp`):**
   - Reuses the `vm` dialect (`vm.enter`, `vm.insn`, `vm.exit`): when a Wasm
     function calls or runs an interpreter loop fetching from a constant
     bytecode slice in linear memory, partially evaluates the interpreter with
     concrete `vip`/bytecode/stack and symbolic arguments, emitting the
     recovered `arith`/`cf`/`wasm` operations cleanly.
9. **LLVM IR and Pseudo C (`lib/Conversion/WasmToLLVM/`):**
   - Lowers `wasm` + `arith` + `math` + `vector` + `cf` to LLVM IR: linear
     memory passed as an explicit base pointer (`uint8_t *mem`, or module-global
     symbol for clean `PseudoC` display), imports as external C declarations
     named `mod__field`, globals as typed globals, trapping ops guarded or
     annotated.
   - Feeds directly into the existing `PseudoC` printer (`lib/Service/PseudoC.cpp`)
     and LLVM `-O2` pipeline — no separate C decompiler to maintain.

## Studio and the agent

A new session kind `wasm` (`lib/Service/WasmSession.cpp`, `lib/Service/WasmTools.cpp`,
`web/src/components/WasmPanes.tsx`), following the same pattern as `DexSession`
and `JsSession`:

| Native | DEX | WebAssembly |
| --- | --- | --- |
| Functions | Classes → Methods | Functions (defined, imported, exported; signatures & sizes) |
| Disassembly View | Smali | WAT view (byte offsets, clickable calls/branches/data, `n` rename, `;` comment) |
| Graph | — | CFG Graph view (reusing `GraphPane`, with `br_table` & dead-branch badges) |
| Hex View | — | Linear memory (`data` segments in `HexPane`, synced to `wasm.load`/`store` offsets) |
| Strings / Imports / Exports | Strings / Native libs | Strings (from `data` + decrypted), Imports, Exports, Globals & Tables |
| Lifted: Pseudo C / `mach` / LLVM / Asm | Java / smali / `jir` / JNI C / LLVM | Pseudo C / `wasm` IR / LLVM IR / LLVM IR -O2 / Diagnostics |
| Emulate (Unicorn) | — | Emulate (built-in sandboxed Wasm interpreter — works in release builds too) |

- **Project database (`FILE.wasm.kraftwerk.db`):** user names for functions,
  globals, locals, and Pseudo C variables; comments by byte offset; cached
  lifts; agent conversation history.
- **Agent tools:** `list_functions`, `view_wat`, `lift` (`view`: `c`, `wasm`,
  `llvm`, `llvm_opt`, `diagnostics`, with `deobfuscate`/`mba`/`devirtualize`/
  `run_start`), `xrefs` (callers, callees, global/table/data references),
  `strings`, `globals`, `tables`, `read_memory`, `emulate` (sandboxed, with
  budgets), `libraries` (Emscripten/WASI/Rust/Go/crypto fingerprinting),
  `rename`, `rename_variables`, `comment`, and `cve_match` (reusing
  `lib/Service/CVE.cpp` on Wasm LLVM/Pseudo C lifts!).
- **Naming job:** "Name functions…" bottom-up over the Wasm call graph,
  skipping imports and already-named `name`-section functions by default.
- **JS/HTML bridge:** when `JsSession` or `kraftwerk-js` sees a decoded
  `\0asm\x01\x00\x00\x00` payload (base64 or byte array), Studio lists it in an
  "Embedded Wasm" panel and extracts it next to the file to open a `wasm`
  session (just like APK "Native libs" opens `.so` files).
- **CLI (`tools/kraftwerk-wasm/`):**
  - `kraftwerk-wasm app.wasm --list-functions`
  - `kraftwerk-wasm app.wasm --emit=wat|ir|llvm|llvm-opt|c|vmir|sections`
  - `kraftwerk-wasm app.wasm --func=check --deobfuscate --mba --devirtualize --emit=c`

## Validation

Both `clang --target=wasm32` (`wasm-ld`) and `node` (v26.13.1, with V8's full
WebAssembly engine) are installed locally, so every milestone has an automated
oracle in `lit`:

- **Decoder & WAT:** compile C/C++ fixtures with `clang --target=wasm32 -O2
  -nostdlib -Wl,--no-entry -Wl,--export-all` and check decoding, WAT output,
  and section parsing; fuzz the decoder with mutated `.wasm` binaries (no
  crash, OOM, or hang).
- **Differential testing (`utils/kraftwerk-wasm-difftest`):**
  - For every pure/linear-memory test function (core integer/float ops,
    trapping edge cases like `INT_MIN / -1` and `NaN` min/max, `v128` SIMD,
    `br_table`, `call_indirect`, shadow stack, bulk memory):
    1. Run the original `.wasm` in `node` (`WebAssembly.instantiate`) on
       random and boundary inputs to collect reference return values, traps,
       and memory hashes.
    2. Compare against our sandboxed C++ interpreter (`lib/Wasm/Interpreter.cpp`).
    3. Compile our lifted LLVM IR to a host shared library with `clang` and
       run the same inputs, verifying identical results and memory states.
- **Obfuscated corpus (`test/Inputs/wasm/`):**
  - C fixtures compiled to `.wasm` with plain and obfuscated builds: MBA
    identities, opaque predicates, `br_table` control-flow flattening,
    `call_indirect` dispatch tables, encrypted `data`-segment strings (both
    `start`-decrypted and helper-decrypted), and a small Wasm bytecode VM
    (counterpart of `test/Inputs/vm/vm.c` and `test/JS/vm-devirt.test.js`).
  - Each obfuscated `.wasm` must lift cleanly and difftest identically
    against its original in `node`.

## Code layout

```
include/kraftwerk/Wasm/          Module, Decoder, WAT printer, Interpreter, Fingerprints
include/kraftwerk/Dialect/Wasm/  WasmOpcodes.td, WasmDialect.td, WasmOps.td
lib/Wasm/                        Module.cpp, Decoder.cpp, WAT.cpp, Interpreter.cpp,
                                 Fingerprints.cpp, VMDevirt.cpp
lib/Dialect/Wasm/                WasmDialect.cpp, WasmOps.cpp (folders & canonicalizers)
lib/Target/Wasm/                 LiftWasm.cpp, PromoteStack.cpp, Deobfuscate.cpp
lib/Conversion/WasmToLLVM/       WasmToLLVM.cpp
lib/Service/                     WasmSession.cpp, WasmTools.cpp
tools/kraftwerk-wasm/            kraftwerk-wasm CLI driver
web/src/components/              WasmPanes.tsx
utils/                           kraftwerk-wasm-difftest
test/Wasm/                       lit tests (decode, wat, lift, difftest, deobf, mba, vm, studio)
test/Inputs/wasm/                C/Wasm fixtures (built with clang --target=wasm32)
```

## Milestones

| | Content | Done when |
| --- | --- | --- |
| W1 | Own C++ Wasm binary decoder (Core 2.0 + SIMD + bulk-memory + `name`/DWARF), TableGen opcode spec, WAT printer, decoder fuzzing, `kraftwerk-wasm --emit=wat\|sections`, Studio `wasm` session (functions, WAT, hex/data, strings, imports/exports, rename/comment, basic agent tools) | `clang --target=wasm32` corpus and real `.wasm` modules decode and render cleanly in CLI and Studio; fuzzer finds 0 crashes |
| W2 | `wasm` MLIR dialect + stack-to-SSA lifter (`arith`/`math`/`vector`/`cf`, explicit `!wasm.mem` & traps), `WasmToLLVM`, `PseudoC` output, `utils/kraftwerk-wasm-difftest` against Node/V8 | All opcode families (int, float, NaN/trap edge cases, SIMD, memory, `br_table`, `call_indirect`) lift, verify, and pass V8 difftest |
| W3 | Shadow-stack promotion (`__stack_pointer`), `data`-segment folding, `call_indirect` resolution, `br_table` state-machine unflattening, SiMBA++ MBA & Z3 opaque predicates, Studio Graph & Lifted tabs, naming job | Flattened/MBA/opaque-predicate Wasm fixtures lift to clean Pseudo C matching unobfuscated source and pass V8 difftest |
| W4 | Sandboxed Wasm interpreter (`start` / init & string-decryptor evaluation, Studio `emulate` tool), runtime/crypto fingerprinting, JS/HTML embedded-Wasm extraction, `cve_match` integration | Encrypted-string and JS-embedded Wasm samples unpack and decrypt cleanly without host execution |
| W5 | Wasm VM devirtualization via `vm` dialect (stack/register/encrypted-bytecode interpreters compiled to `.wasm`), plus optional deobfuscated `.wasm` re-emission | Wasm VM fixtures devirtualize to plain expressions with `vm` IR trace and pass V8 difftest |

## Risks

- **Large linear memories and sparse data segments.** A module can declare a
  4 GiB memory or place a small `data` segment at a high offset. Mitigation:
  sparse copy-on-write 64 KiB page map in both `WasmModule` and the
  interpreter, with strict byte/page budgets.
- **Shadow-stack aliasing.** C/C++ functions pass stack-slot addresses
  (`sp + off`) into callees (`&local`). Mitigation: escape analysis on `sp`
  before promotion — any slot whose address escapes stays in `!wasm.mem` and
  relies only on exact store-to-load forwarding.
- **Dynamic `call_indirect` tables.** Tables mutated at runtime (`table.set`
  or imported mutable tables) cannot be folded statically. Mitigation: fold
  only immutable table ranges (or under an explicit post-init assumption),
  leaving dynamic calls explicit with their narrowed signature candidates.
- **Traps vs. LLVM optimization.** Lowering trapping `wasm.div_s` directly to
  LLVM `sdiv` turns traps into UB that `-O2` can exploit. Mitigation: keep
  explicit guards or `wasm.div_s` calls until a proof establishes the divisor
  is safe (e.g. non-zero constant), and check trap equivalence in the V8
  difftest.
- **Huge Emscripten/Rust/Go modules.** Real-world `.wasm` binaries can have
  10,000+ functions. Mitigation: lazy per-function lifting (never eagerly
  lifting the whole module on open), linear decoding, and parallel batch
  analysis, matching the native and DEX sessions.

## Decisions (settled with the user, 2026-12-06)

1. **Test corpus:** generate C/Wasm fixtures ourselves with `clang --target=wasm32` + `wasm-ld` and validate differentially against local `node` (V8 WebAssembly).
2. **Proposals for v1:** Core 2.0 + sign-ext + non-trapping f2i + bulk-memory + multi-value + reference-types + tail-calls + fixed-width SIMD (`v128`); skip exception handling and WasmGC in v1.
3. **No `.wasm` re-emission for now:** focus on decoding, WAT, MLIR lifting, deobfuscation, Pseudo C / LLVM IR, Studio integration, JS-embedded Wasm extraction, and VM devirtualization.
4. **Same repository:** shared SiMBA++, Z3 provers, `vm` dialect, `PseudoC`, service layer, and Kraftwerk Studio.

## Implementation status (W1–W5 complete)

All five milestones are implemented and verified in `test/Wasm/`:

- **W1 — Binary decoder & WAT:** `include/kraftwerk/Wasm/{Module,Decoder,WAT}.h`, `lib/Wasm/{Module,Decoder,WAT}.cpp`, `tools/kraftwerk-wasm/`. Covers Core 2.0, sign-ext, sat-f2i, bulk-memory, multi-value, reference-types, tail-calls, fixed-width `v128` SIMD, and `name`/custom sections. Fuzz-tested (`test/Wasm/errors.test`, `test/Wasm/decode.test`).
- **W2 — `wasm` MLIR dialect, SSA lifter & LLVM/Pseudo C lowering:** `include/kraftwerk/Dialect/Wasm/`, `lib/Dialect/Wasm/`, `lib/Target/Wasm/LiftWasm.cpp`, `lib/Conversion/WasmToLLVM/WasmToLLVM.cpp`, `utils/kraftwerk-wasm-difftest`. Verified bit-for-bit against Node/V8 (`test/Wasm/difftest.test`).
- **W3 — Wasm deobfuscation:** `lib/Target/Wasm/Deobfuscate.cpp` — full-CFG SSA shadow-stack promotion (`__stack_pointer`), `!wasm.mem` store-to-load & global forwarding, constant `data`-segment folding, immutable-table `call_indirect` resolution, `br_table`/`cf.cond_br` state-machine jump threading, SiMBA++ MBA simplification, and Z3 opaque-predicate proofs (`test/Wasm/deobfuscate.test`, V8 difftested).
- **W4 — Sandboxed interpreter, fingerprinting, JS extraction & Studio:** `lib/Wasm/{Interpreter,Fingerprints}.cpp`, `lib/JS/Bundles.cpp` (`--extract-wasm=DIR` for base64, hex, and byte-array payloads), `lib/Service/{WasmSession,WasmTools}.cpp`, `/api/wasm/*` + agent tools in `kraftwerk-server`, and `web/src/components/WasmPanes.tsx` (`test/Wasm/{interp,studio,embedded-js}.test`).
- **W5 — VM devirtualization via `vm` dialect:** `lib/Target/Wasm/VMDevirt.cpp` — symbolic partial evaluation over constant bytecode data segments with `vm.enter`/`vm.insn`/`vm.exit` trace emission and symbolic branch forking. Verified on stack (`br_table`), rolling-key XOR-encrypted, branching register (`JLT`), and `call_indirect` handler-table VMs, all difftested bit-for-bit against Node/V8 (`test/Wasm/vm-devirt.test`).
