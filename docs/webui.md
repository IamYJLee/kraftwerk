# Kraftwerk Studio: web UI and agent

A local web interface for Kraftwerk: load a binary, browse
its functions, disassembly and bytes, lift a function and read the result as
`mach` MLIR, LLVM IR, optimized LLVM IR and recompiled x86-64 assembly. An
agent pane connects to a local LLM (llama.cpp's `llama-server` or any
OpenAI-compatible endpoint) that can use Kraftwerk's tools on the binary.

## Architecture

```
browser (web/, React SPA)  ──HTTP/JSON, SSE──▶  kraftwerk-server (C++)
  dockable panes                                  │
  CodeMirror views + hex view                     ├─ lib/Service: Session, Disassembler,
  themes                                          │   LiftPipeline, FunctionEmulator,
                                                  │   ToolRegistry
                                                  ├─ jobs (thread pool, cancel, timeout)
                                                  └─ agent loop ──HTTP──▶ llama-server
                                                                         /v1/chat/completions
```

- **`lib/Service` (`KraftwerkService`)**: the logic, with no HTTP in it.
  - `Session`: one loaded binary (`BinaryImage`, the file name, an optional loader run), plus annotations (names, comments) saved in a sidecar file `BINARY.kraftwerk.json`.
  - `Disassembler`: Zydis decoding and Intel formatting (instruction text, bytes, branch targets), used for the listing and by the tools.
  - `LiftPipeline`: lift options → MLIR passes → `mach` text, LLVM IR, LLVM IR after `-O2` and x86-64 assembly (LLVM's X86 backend), each with an address map; plus diagnostics (unsupported instructions, unresolved jumps, resolve statistics).
  - `FunctionEmulator`: runs a function in Unicorn from chosen arguments and registers (for PE images inside the minimal Windows environment, so API calls are bridged) and reports the final registers, API calls, memory writes and the executed addresses.
  - `ToolRegistry`: tools with a name, a description, a JSON schema and a handler over a `Session`. The agent loop uses it, and it can be exported over MCP later.
- **`tools/kraftwerk-server`**: cpp-httplib (vendored in `third_party/httplib`), `llvm::json`, jobs and the agent loop. It listens on `127.0.0.1` only, and serves the built frontend from `web/dist` so nothing loads from the network at run time (private samples).
- **`web/`**: Vite, TypeScript and React; dockview for the docking layout; CodeMirror 6 for the code views (lighter than Monaco, and its highlighting styles take CSS variables, which keeps theming in one place); a custom virtualized hex view.

## Panes

| Pane | Content |
|---|---|
| Functions | Known function starts and symbols with argument count and return kind from the summaries; filter, sort (address, name, size, arguments); double-click or right-click renames. |
| Disassembly | Linear listing in Intel syntax with function headers, names and comments; jump and call targets can be clicked to follow; back/forward history (Esc / Alt+Right); `n` renames, `;` comments. |
| Graph | Basic blocks of the current function (`/api/cfg`: leaders at the entry, jump targets and after branches) laid out with dagre (`@dagrejs/dagre`, in a Web Worker: a resolved obfuscated function has 1000+ blocks and takes seconds; recent layouts are cached; only blocks in view are drawn, as outlines below 30% zoom); taken edges green, fall-through red, jumps blue, back edges dashed, jumps out of the function as named stubs; pan by dragging, zoom with the wheel, follows the cursor; instructions in the current lift are marked and blocks without any are dimmed. After a resolved lift of the function (the lift result's `resolution`: decided branches with the taken successor and whether it is a proven opaque predicate, targets per indirect jump; POSTed to `/api/cfg`) the graph also shows jump-table and computed-jump edges with the code only they reach, badges for jump tables, computed jumps, constant branches, opaque predicates and unresolved jumps, the untaken side of decided branches as dotted edges, and blocks reached only that way hatched as dead code; the header sums it up. One-shot: `kraftwerk-server BINARY --cfg=FUNC [--cfg-resolve [--cfg-mba]]` prints the same JSON (`test/Service/cfg.test`). Space switches between listing and graph. |
| Imports | Imports grouped by DLL with the number of references to their slot and the prototype (`/api/imports`; C++ names show the prototype from their mangling); filter by name, DLL or prototype; click: references in Xrefs, double-click: the slot. Calls and jumps through an import slot show its prototype as the listing comment. Import thunks (functions that are only `jmp [slot]`) are named after the import, and calls to them show the import's prototype and lift as typed calls of it. |
| Exports | Exports with ordinal, address and prototype (`/api/exports`: from the mangling, the platform headers, or the analysis summary after Analyze all); forwarders with their target; click: the function. |
| Hex | Offset, bytes, ASCII; section colours; follows the cursor; the selected instruction's bytes are highlighted. |
| Output | Tabs: Pseudo C, `mach`, LLVM IR, LLVM IR -O2, Assembly, Diagnostics. Clicking a line that carries an address moves the cursor, and the cursor highlights its lines. |
| Agent | Chat with the local model; tool calls as collapsible cards; addresses in answers can be clicked; Stop. |
| Toolbar | Open binary, lift options (`abi`, `resolve`, `mba`, `-O`, emulate loader), Lift (F5), theme, agent settings. |

Themes: dark, light, Solarized dark, Solarized light, Nord, Monokai, Classic light, Starfield, Cyberpunk and SoftICE. Each theme is a set of CSS variables. The app chrome, the hex view and the syntax highlighting (MLIR, LLVM IR, assembly) all read them. The last three add theme-scoped rules in `web/src/styles.css` ("Theme decor"): Starfield draws a drifting two-layer star field behind the whole window, with transparent panes and translucent chrome (transforms only; still under `prefers-reduced-motion`), Cyberpunk adds chamfered corners, a grid and scanlines, SoftICE is flat text mode. `?theme=ID` selects a theme from a link.

## API

| Method and path | Purpose |
|---|---|
| `POST /api/open` `{path}` or upload | Load a binary; returns the session: format, segments, entry point, function count. |
| `POST /api/loader` `{args, stopAt}` | Run the loader emulation on the session and use its state. |
| `GET /api/functions` | Function starts with names and sizes. |
| `GET /api/bytes?addr&len` | Bytes for the hex view. |
| `GET /api/disasm?addr&count` | Instructions starting at an address. |
| `POST /api/lift` `{addr, options}` | Starts a lift job; returns a job id. |
| `GET /api/jobs/{id}` / `DELETE` | Job state and result / cancel. |
| `POST /api/annotate` `{addr, name?, comment?}` | Rename or comment; saved in the sidecar. |
| `POST /api/agent` `{messages, context}` | One agent turn; streams server-sent events: `token`, `tool_call`, `tool_result`, `navigate`, `annotate`, `done`, `error`. |
| `GET/POST /api/agent/config` | Endpoint, model, temperature, context size, step cap. |

Lifts run on a small thread pool with one `MLIRContext` per job, a timeout,
and a cancel flag that resolution checks between iterations.

## Address maps

Lifted ops carry a `NameLoc` with the instruction address (see
`Lifter.cpp`, `locFor`). The pipeline prints the module, walks the ops in
print order and attaches the address to each printed line (the op's
location, inherited down from the nearest enclosing op that has one). For
LLVM IR the translation turns `NameLoc`s into nothing, so the pipeline gives
each function a `DISubprogram` and the address as the line of every
`DILocation`; they survive `-O2` where LLVM keeps them, and in the assembly
they come back as `.loc` lines that map instructions to addresses. The views
show addresses in a gutter and leave the debug metadata out.

## C signature ("returns: rax")

With a calling convention, the LLVM views can show a C function instead of
the machine state (`LiftRequest::returnRax`, toolbar "returns", agent `lift`
default):

- Parameters: the convention's argument registers up to the last one used (named `rcx`, `rdx`, ...), then any other input the code really reads. "Reads" is a backward slice in `mach` from the returned rax, the returned memory (stores), branch conditions and side effects; a `mach.call` reads only argument registers, rsp, the segment bases and memory; Win64 home-space spills don't count.
- Return: `i64` (rax) if some return path sets rax (not the incoming value, not undef), else `void`.
- The wrapper gives the code its own 64 KB stack (rsp is a parameter only when stack arguments are read) and reads fs/gs bases from `@__kraftwerk_fsbase/gsbase`. The state function is internal and always inlined; the wrapper has its own `DISubprogram`, so address mapping survives.
- After -O2, `__kraftwerk_call.*` state calls become `i64 NAME(args)` calls (symbol, import or `sub_ADDR`), with callee-saved registers, rsp and memory passed through and the rest poison.
- Callee arity comes from summaries (below); unknown callees (indirect calls, incomplete lifts, recursion) still take every argument register.

## Prototypes from the platform headers

- `scripts/gen-protos.py` (libclang Python bindings) parses the platform headers once per platform and writes `data/protos/win64.json.gz` (Windows API and CRT from Wine's headers by default, `--win-include` for another SDK such as mingw-w64; plus `scripts/protos-extra-win64.h` for MSVC runtime exports no SDK header declares) and `data/protos/linux64.json.gz` (glibc): every function with return and parameter types (class, size, pointer-ness), every named struct/union with size, alignment and field offsets for the target, typedefs and enums. One translation unit per header on top of a common base, merged, so headers that clash (wininet/winhttp, dbghelp/imagehlp) only lose themselves. The files are checked in and embedded (`lib/Service/PrototypeData.c.in`, `.incbin`); building needs no libclang. About 9100 Windows and 3000 glibc functions, 660 KiB + 45 KiB compressed.
- `PrototypeDB` (`include/kraftwerk/Service/Prototypes.h`) loads them on first use; `function(name)` accepts `dll!name`, `__imp_` and decorated names, and types C++ names from the mangling instead (MSVC through LLVM's demangler AST: `this`, hidden return pointer for by-value classes, float/double parameters; Itanium through the partial demangler).
- `importSummary` uses them first (the old built-in table is the fallback): Win64 assigns argument registers by position (a double in position 2 is xmm1), SysV per class; large struct returns add the hidden pointer; variadic callees read all integer argument registers (SysV: and all vector registers).
- The C view calls imports with their prototype (`typedImportCall`): parameters in declaration order from the convention's registers and stack slots as the declared types (`ptr`, `i32`, `i16`, `double` from the low bits of the xmm register), the result into rax or xmm0; tail jumps through the IAT become a call and a return (`rewriteImportTailJumps`). What it cannot type (SysV records by value, x87 long double) keeps the count-based call. `test/Service/imports.test` builds a PE with an import table (`make-pe-from-elf.py --imports`).
- Functions with a prototype of their own (a C++ mangled symbol, or a C name the headers declare): that prototype is their signature for callers and for the C view (`ownPrototype`, step 4 of `computeCSignature`; `summarizeFunction` takes it without lifting). The C wrapper gets the declared parameters in declaration order and with their types (`ptr %this`, `i32`, `double`), the declared return (`i8` for bool, `ptr` for a hidden return pointer), and keeps what the code reads beyond argument registers; the diagnostics show the declared prototype. This is what fixes most functions whose code passes registers on to indirect calls (vtables): a "registers set before the call" heuristic would drop parameters a method forwards unchanged (`d->f(x)` keeps x in rdx), so it is not used.
- Floating-point returns: `CallSummary::returnsFP` / `CSignature::returnsFP` (32 or 64) from prototypes, or when no path sets rax (rax left by a callee that returns nothing in rax does not count) and every path returns an xmm0 computed by floating-point code or by a callee returning float/double. The C wrapper returns `double`/`float` from xmm0, callers take the result from xmm0; the project database stores it in `returns_rax` (0, 1, 32, 64), the Functions pane shows f64/f32.
- Struct names: in the C view, a stack object passed where a prototype expects a pointer to a known struct gets its accesses named after the struct and its fields (`nameStructArgs`: `store i32 104, ptr %_STARTUPINFOW`, `%_STARTUPINFOW.dwFlags`), and the call receives it as an address into the stack.
- Typed calls beyond imports: calls to functions with a prototype of their own are emitted like import calls, under the user's name or the readable qualified name (`call void @"QMutex::lock"(ptr %m)`; an overload with another type under the same name takes the mangled name). In a method `?f@Class@@...` of a class with a known vftable (`??_7Class@@6B@`), a virtual call on `this` (`load(load(%this) + N)`) is typed with the prototype of the function in slot N/8, still called through the pointer (`%"vfn.QWindowsPipeReader::metaObject"`); overrides share that prototype. Signature analysis knows the rule too, but methods with a mangling already have their declared signature, so it matters mostly for the C view. 41 of 400 sampled Qt5Core methods get typed virtual calls.
- Global structs: a constant address passed where a prototype expects a struct pointer becomes a named external object (`@_RTL_CRITICAL_SECTION_18058f100`), and constant addresses inside it in the same function become named field addresses on it (C view only).
- Pointer parameters: addresses computed from a pointer parameter as integers become `getelementptr i8, ptr %p, C` (`pointerParamGEPs`), named after the fields when the declared type points to a known struct (`%_STARTUPINFOW.dwFlags` for a function exported as `GetStartupInfoW`).
- Float parameters without a prototype: vector-register parameters read only as float or double become float/double parameters of the C wrapper (`retypeFPParams`: `double distance(double, double)`).
- After all three, Qt5Core (`--analyze`): all eight argument registers 2218 -> 498, incomplete signatures 422 -> 190, 54 float/double returns.
- Virtual calls by vtable slot: `BinaryImage::vtableSlots()` finds the image's vtables (MSVC: the RTTI complete object locator before each table, `??_7` symbols; Itanium: `_ZTV` symbols) and lists per slot the functions some table has there. A virtual call (`load(load(obj) + N)`) whose slot functions are all summarized reads what any of them reads and returns what any returns (`calleeSummary`; a vtable of another module escapes this). `--analyze` includes the slot functions, keeps the bottom-up pass free of unions (deterministic), then re-summarizes functions that still take every argument register, and the callers of what changed, in rounds that read only the previous round (`setVtableUnion`).
- Narrow writes into a callee-saved register used as scratch (`mov sil, 1` in a loop) are no read of its entry value (only something to restore under the convention).
- Table tail calls also cover merged stack pointers and jumps to a call result or a function pointer argument.
- Result on Qt5Core: all eight argument registers 497 -> 447, incomplete signatures 190 -> 61. What is left are mostly virtual calls through popular slots whose union is itself "all registers" (one outlier in the slot widens every call): the object's static type, or an optimistic fixpoint, would be the next step.
- Itanium manglings carry no return type for ordinary functions (`Prototype::retUnknown`): a function's own signature keeps the computed result, calls to such imports take a pointer-sized result.
- PE import names come from the import lookup table (the IAT holds name references only until binding: bound imports, dumps); without a lookup table from the IAT.
- Effect on Qt5Core's signatures (`--analyze`): functions with all eight argument registers 5572 -> 2218, incomplete signatures 1154 -> 422 (with the returned-rax fix below), calls to imports without a prototype 1845 -> 18. What is left is mostly indirect calls (vtables, function pointers: 3481 calls) and their cascade; `KRAFTWERK_SIG_DEBUG=1` prints every call treated as unknown and why.
- Returned rax: a path that does not set rax returns the caller's value, which is not a read of the incoming rax (476 Qt5Core functions were marked incomplete for "reads rax on entry", now 8).
- Licensing: Wine's headers are LGPL; prototypes and layouts are interface facts, but for a public release under another license generating from mingw-w64's headers is the cleaner choice.

## Pseudo C

- `lib/Service/PseudoC.cpp` is the printer of remill-ir2c (remill's `bin/ir2c/IR2C.cpp`, Apache-2.0, written for SICE), brought over and built against LLVM 23: it prints the optimized C view (the function with the C signature) as C99-like text, every line mapped to its instruction address (from the debug lines, so it runs before `printLLVM` strips them). remill's flat-ABI paths are kept but never taken (a stub stands in for `remill/BC/ABI.h`).
- Kraftwerk's additions: calls of named functions (imports, own functions under their readable names) and through pointers (`/* virtual */ Class::method(this)` for vftable slots), the function's own stack (`uint8_t stack[65536];`), the struct objects and fields Kraftwerk names (`kraftwerk.struct` metadata: `_STARTUPINFOW.dwFlags = 1;`, `rcx->dwFlags`, `&_STARTUPINFOW`), plain globals by name, the machine state of calls that keep it (`struct state`, `call_state(target)`, `t.rax`), three-way compares, readable names of mangled functions.
- Structured control flow: natural loops become `for (;;)` (or `while (c)` when the header only tests), back edges `continue`, the loop's single exit `break`; conditional branches become `if`/`else` joining at a local post-dominator (computed per branch on the region it dominates, inside the current loop: back edges go to a continue sink, returns to an exit sink, loop exits constrain nothing, edges out of the region fall through to the outer join); switches become cases joining there; sides that only test merge into `&&` / `||` conditions; no `else` after a side that ends in return/continue/break/goto; small shared tails (at most 3 statements, also returns) are printed on each path. What does not fit (shared blocks entered with different phi values, several loop exits, irreducible flow) keeps a goto to a labeled block printed after. On 1000 Qt5Core functions: 7776 structured statements, 202 compound conditions, 1964 gotos left in 242 of 978 functions (736 have none).
- Loops with induction variables (a header phi entered once from outside and once from the latch with itself plus a constant or a loop-invariant step) print as `for (i = 0, p = a; COND; i++, p += n)`: the condition when the header only tests, empty for rotated loops (their exit test stays in the body); the induction variables' entry and back-edge copies are the for's init and step (C runs the step on continue and at the end of the body, after the other copies, which read the old values as before), their next values are not printed when nothing else reads them and do not count as a use when deciding what to fold (so the exit test reads `i + 1`); the first one is named i, j, k by nesting depth. A loop whose header a goto reaches would skip the init/step: such loops are printed again without it.
- Loops without induction variables that only leave at their latch print as `do { … } while (c);` (back-edge copies before the test; exit copies after the loop, an overwritten value read from the header variable it was copied to: `t1 = t2` keeps old t2 in t1; not when the test or an exit value would read an overwritten variable).
- Phi copies on an edge are printed in an order where no copy overwrites a variable a later one reads (also inside folded expressions); only cycles (swaps) use temporaries.
- The lift views run LLVM's -O2 without loop/SLP vectorization, interleaving and unrolling (`optimizeModule(readable)`): they show the binary's own loops. Compiling edited IR (`compileLLVM`) and the patcher keep the full pipeline.
- On 1000 Qt5Core functions: 335 for loops with induction variables, 105 do-while loops, 2 while loops, 232 for (;;) left (several exits, or values the back edge overwrites), no phi temporaries.
- Readability pass, always on in the C view (exact; `readableCleanups`, `simplifyLLVMMBA(smallOnly)`, `simplifySmallConditions` in LLVMMBA.cpp, run before the MBA rounds): truncated arithmetic is narrowed (`trunc(x op y)` -> `trunc x op trunc y` for +, -, *, &, |, ^, shl; a narrow copy where the wide value has other users), split sign extensions are joined (`zext(x) + (x < 0 ? -2^w : 0)` -> `sext(x)`), and cones whose inputs total at most 16 bits are simplified by evaluating every input: the MBA fits, `ext(x) * a + b` for one narrow input inside a wider value (inputs that are extensions or truncations of the same x count as x), and branch/select conditions over one input that are `x == c`, `x != c`, `x < 0` or `x >= 0` in disguise. A trunc of an outside value is a cone input. The MBA option keeps the Z3-proven wider forms and opaque predicates. Example (sample-high, an atoi-style loop): `(uint8_t)((i + 1) & (0xfe - i))` (0 in 8 bits), a rotate-and-compare that is `c == 0`, and a split sign extension all disappear.
- Printing: small constants of data arithmetic in decimal (`* 10 - 48`; offsets added to addresses, masks and xor keys stay hex), a pure value used only by the copy into a phi on its block's exit edge folds into that copy, a dereferenced induction variable is named p (q, r nested).
- Stack: slots of the own stack that are accessed only by direct loads and stores below every escaping stack address, with one type, become locals named by their distance from the entry rsp (`local_90`, `arg_8` above it); never-read ones are dead and their stores (spills, return addresses of calls, outgoing argument copies) are not printed.
- Types: parameters and the return get the function's prototype types (`LPSTARTUPINFOW rcx`, `QFileInfo *this`, `bool`), other pointers `void *`; arithmetic on typed pointer parameters is printed with byte casts (`(uint8_t *)this + 8`, `(uintptr_t)this`); a store to offset 0 of a named struct or struct-pointer parameter is its first field (`_STARTUPINFOW.cb`, `rcx->cb`). Unresolved jumps print only their target (`jump_indirect(t) /* unresolved */`), and only that is kept live.
- 256-bit vectors are printed as UNSUPPORTED (26 constructs in 1000 sampled Qt5Core functions).
- The agent's `lift` tool takes `view: "c"`; `test/Service/imports.test` checks the output.

## Callee summaries and the whole-binary analysis

`CallSummary` (`include/kraftwerk/Service/CallSummary.h`): argument registers read (as a C prefix), stack argument slots, returns rax, and whether it is `complete` (lifted without unresolved jumps or stubs, no non-argument register read on entry, tail callees known). Only complete summaries drop arguments.

- `summarizeFunction` lifts a function with the mach pipeline of the view and runs the signature slice with the summaries of its callees. Imports use a table of Windows API prototypes (`importSummary`).
- Slice rules beyond the basic one: saving a callee-saved register's incoming value (`push rbx`) is not a use; Win64 home-space spills are not uses unless read back (va_start); narrow writes (al/ax) on the way to the returned rax keep only the written value; tail calls use the tail callee's summary; switch defaults are ignored.
- `runAnalysis` (`lib/Service/Analysis.cpp`) builds the direct call graph (calls and tail calls, walks in parallel), schedules strongly connected components bottom-up on a thread pool (one MLIR context per function), treats calls inside a component as unknown, and stores summaries in the session in batches. Qt5Core: 11862 functions in about 6 s on 32 threads.
- Lift jobs with "callee arity" summarize the callees two levels deep first (skipping the root); the toolbar's "Analyze all" runs the whole binary. The Functions pane shows argument count (`?` = not reliable, `+sN` = stack slots) and return kind.

## MBAs in LLVM IR, stack provenance

With "MBA" on, the LLVM views get two more steps after -O2 (`lib/Service/LLVMMBA.cpp`):

- `fixStackProvenance`: in the C view the function's stack is an alloca addressed through `inttoptr(ptrtoint(%stack) + k)`; those become `getelementptr`s, so SROA promotes slots the mach pass left in memory (mixed-size accesses, home space). Where the alloca's address still escapes, LLVM keeps treating it as captured.
- `simplifyLLVMMBA`: every integer cone (up to 200 ops) with one or two inputs is evaluated on samples and fitted to `x ^ c`, `x + c`, `a*x + c`, `x & c`, `x | c` or `a*x + b*y + c*(x&y) + d`; cones of pure arithmetic with three or four inputs to `Σ aᵢxᵢ + d` (terms that cancel). A fit replaces the cone only if Z3 proves it equal over all inputs (carries, i65 intermediates, rotates, selects and bswap are encoded) and it is smaller than the operations that die. Extensions of outside values are inputs themselves. Three rounds with -O2 in between; parameters the result no longer uses are dropped from the C view.
- `proveConstantConditions` (opaque predicates): every 1-bit condition of a branch or select whose cone (up to 300 ops, eight inputs of any width) gives the same value on 160 samples is proven constant by Z3 (2 s per query, 400 queries per module) and replaced; -O2 then drops the dead side. Examples: `x*(x+1)` is even, `x*x != 7*y*y - 1` (LLVM proves neither). lit: `test/Service/opaque.test`.
- `KRAFTWERK_MBA_DEBUG=1` prints every maximal cone the LLVM-level pass leaves alone (`mba-reject FUNC wWIDTH leaves=N ops=M REASON: EXPR`, reason `filtered`, `no form` or `not proven`). On both protected samples (without the large obfuscated function) what is left are compiler idioms (alignment rounding, bit fields, division by constants), no MBAs.
- SiMBA never gets shift nodes: left shifts by a constant become multiplications, right shifts stay inputs (SiMBA rewrote them into bit-index notation its own Z3 parser rejects with a fatal error).
- SiMBA on LLVM cones: mixed cones the fits do not cover (more inputs, nonlinear) go to SiMBA at the lane width (exact results only: linear by construction, otherwise Z3; wide cones via a 16-bit candidate proven at full width) and are rebuilt as LLVM IR when smaller than what dies. Shared values stay inputs. One lock (`simbaMutex`) serializes every SiMBA caller.
- SSE lanes: integer vectors are handled element-wise (lane width, splat constants); bitcasts are pushed through and/or/xor first and duplicate bitcasts merged, so i128 bitwise ops feeding lane arithmetic form one lane-wise cone. lit: `test/Service/wide-mba.test` (x + y + z with three inputs, x * y from `(x&y)*(x|y) + (x&~y)*(~x&y)`, four lanes of `(x^y) + 2*(x&y)`).
- Opaque predicates during resolution: `ResolveOptions::proveCondition` (set with MBA on: `mba::proveConstantCondition`, arith cones on a copy of the function with mach ops expanded) decides branches that do not fold; the lifter emits an unconditional branch for them (`LiftOptions::branchProven`), so the junk side is never decoded, and such decisions are never revoked. `--resolve-stats` counts them.
- Example: a carry-based obfuscation (`rcr`/`adc` over 65 bits) of `x ^ K` in a protected sample lifts to one `xor`; that function went from 43 to 19 instructions, its signature from five inputs to `rcx`. lit: `test/Service/carry-mba.test`.
- mach level, before this: stack loads are forwarded exactly along the memory tokens before stack promotion, and a stack address parked in a slot nobody reads afterwards (walked forward along the tokens) no longer counts as escaped. `KRAFTWERK_MBA_DEBUG=1` prints why the mach-level SiMBA pass rejects candidates, `KRAFTWERK_PROMOTE_DEBUG=1` which store lets a stack address escape.

## Naming all functions (agent)

"Name functions…" in the agent pane starts a batch job in the server (`runNaming`, `/api/agent/name-all`), not a chat, so a small context is enough:

- Signatures are analyzed first if there are none; then functions are visited bottom-up (`bottomUpOrder`: every known function plus everything reachable through calls, callees before callers).
- Per function the model gets the C view at -O2 (exact call arguments, callees under their current names), the signature, referenced strings and imports, and answers `{"name", "comment", "confidence"}` (JSON mode where the server supports it; the first `{...}` of the reply otherwise). Thunks (`jmp named`) become `j_named` without a request.
- Parameters and variables (option "also name parameters and local variables", on by default): the model gets the pseudo C instead of the IR (user-given variable names already applied) and adds `"variables": {"rdi": "buf", "t3": "remaining"}`; the names go through the same checks as the `rename_variables` tool (`planVarRenames`: a variable of the function, a C identifier, no clash) and never replace a name the user gave. Functions that keep their name ("only functions without a name" and a symbol or user name) are still visited for their variables (logged as kept); with variables off and every function named the job ends at once with "nothing to name" (shown in the naming panel, not only the status bar). One-shot without Studio: `kraftwerk-server BINARY --name-all [--tool-args=JSON] --llm=URL` (native too now; `test/Service/name-variables.test` with the fake endpoint). The lift uses the binary's own ABI (it was win64/sysv only, wrong on AArch64).
- Names are sanitized and made unique, stored with the comment (`[AI, 0.70]`) in the project database, and the UI picks them up while the job runs (also reloading the shown lift). Options: only unnamed functions, comments, a limit, parallel requests (each function waits for its earlier-ordered callees, so callers still see the new names; needs `llama-server -np N`), a minimum confidence. A failed connection stops the job.

## Scrolling the whole binary

The listing scrolls through the whole image: it loads more below and above the window (`GET /api/disasm?before=1`: `Session::listingBefore`, the items that end exactly at an address, searching the start so variable-length code lines up; at a segment start, the end of the previous segment), continues across unmapped gaps between segments, and trims the far end beyond 12000 items while keeping the view still. The cursor is revealed when it moves, not when scrolling loads rows. The navigation band above the listing shows the segments side by side in proportion to their size (code and data in their own colors), the loaded window and the cursor; a click goes there.

## Stored lifts, p, demangled names

- Lifts are stored in the project database (table `lifts`: the address and every lift option as the key, the finished result, and the addresses whose names it contains). Asking again answers from the database (`"cached": true` on the job); F5 lifts again (`fresh`). A rename (the user's or the agent's) rewrites the stored results that contain the old name (whole identifiers); where the old name is not found as such (printed transformed), the entry is dropped and lifted again next time. The Studio reloads the shown lift after renames (from the database). Results before and after the loader emulation are kept apart.
- Lifts run in the background: switching functions leaves a lift running (no cancel), coming back attaches to it (the server joins a request for a running lift with the same key), and its result lands in the cache when it ends. The Jobs pane (`GET /api/jobs`) lists running and recent lifts (click opens the function; cancel per job).
- The agent's `lift` tool stores its text output the same way (key `tool:lift:` plus the image state and every option); renames update it like the Studio's.
- Variable names (`lib/Service/VarNames.cpp`, table `var_names(func, var, name)`): names for a function's parameters and locals in the pseudo C, keyed by the lift address and the printer's name (a parameter's register `rdi`, a stack slot `local_18`, a temporary `t3`). They are applied when the pseudo C is shown (the `lift` tool's view c, `/api/jobs/N`), never stored in a lift, so a rename needs no new lift: whole identifiers of the main function only (not helpers printed before it, comments, string or character literals, or fields after `.` / `->`). The agent tool `rename_variables {addr, names: {current: new}}` takes the current names (the printer's or given before; empty restores the printer's), checks them against the function's variables (signature, declarations at the top of the body, stack slots) and rejects C keywords and names already used in the function; Studio passes the text it shows (`pseudo`) so the check uses its own lift options. In the C tab, `n` on a variable renames it (code views take keyboard focus on click: read-only CodeMirror content is not focusable by itself, so keys used to reach the page shortcuts, and `n` renamed the function) (an agent rename reloads the view: `annotate` event with `vars`). Parameters and stack slots are stable; a temporary's printer name depends on the lift options (MBA, optimisation), so its name can land on another temporary under different options.
- Derived data (stored lifts, summaries) is tied to the file's size and modification time, the Kraftwerk version and a stored-lift format number (`kLiftFormat` in `Session::openDatabase`; meta key `file`): when one changes it is dropped; user annotations (names, comments, variable names, data types, functions) stay. A rebuilt executable keeps them (it used to drop them, so every rebuild lifted everything again); bump `kLiftFormat` when lifter output changes in a way stored results must not survive, and F5 lifts one function again. Summaries keep 64-bit results (`returns_rax` 2).
- `p` in the listing defines a function at the cursor (`POST /api/function/create`, table `user_functions`); its end comes from walking its code, as for known functions.
- The functions pane has a "demangle" toggle (C++ Itanium/MSVC names through LLVM's demangler, served as a fifth field of `/api/functions`); the filter matches both forms.

## Data items (d / a / u)

In the listing, on a data item outside code: `d` cycles its size db -> dw -> dd -> dq -> db, `a` makes a string from there to its terminator (UTF-16 when the bytes look like it), `u` undefines it (back to the automatic view: strings, pointers, zero runs). Stored per address in the project database (table `data_types`, `Session::setDataType`), applied by `Session::listing`; automatic items (strings, pointers, zero runs) give way to a user item that starts inside them. `POST /api/data-type {addr, size}` (0 undefines) or `{addr, type: "string"}`; agents have the `define_data` tool, and `disassemble` takes `before`. `test/Service/listing.test`.

## Android native libraries and JNI

An APK session has a "Native libs" pane (`GET /api/dex/native-libs`: `lib/<abi>/*.so`); clicking one extracts it next to the APK (`APK.kraftwerk-libs/lib/<abi>/x.so`, `POST /api/dex/open-native`) and opens it as a native session (the APK stays in Recent). JNI support (`lib/Service/JNI.cpp`):
- `RegisterNatives` tables (JNINativeMethod triples: identifier string, JNI signature, code pointer) are found in the data of every ELF at load (`addJNIEntryPoints`, needs the ELF RELATIVE relocations, which `BinaryImage` now applies); their functions are named `jni_<method>` (a real symbol wins) and typed from the signature (`jstring jni_greet(JNIEnv *env, jobject thiz, jstring p0, jlong p1)`; static or not is not in the table: jobject).
- A library opened from `APK.kraftwerk-libs/...` registers the prototypes of the app's native methods under their `Java_*` symbols (short and long JNI mangling; static methods get `jclass clazz`), so exports read like their Java declaration.
- The C view also keeps a declared FP return spelling (jfloat); AAPCS64 saves of x30 and of d8-d15 are not inputs.
- Calls through the JNIEnv function table are named and typed from jni.h (`(*env)->GetStringUTFChars(env, p0, 0)`; `lib/Service/JNITable.inc`).
- `test/Service/jni.test` (own Java class + shared library packed into an APK).

## Naming classes and methods of a DEX/APK (agent)

"Name classes & methods…" in the agent pane of a DEX session starts `runDexNaming` (same endpoints as above: `POST/GET/DELETE /api/agent/name-all`; the server picks the DEX job when a DEX session is open; one-shot `kraftwerk-server APP --name-all [--tool-args=JSON] --llm=URL`, `test/Dex/name-all.test` with a fake endpoint in `test/Inputs/fake-llm.py`):

- By default only names that look obfuscated (`looksObfuscated`: at most two characters, three lowercase letters, `I`/`l`/`1`/`O`/`0` mixtures, non-ASCII) and not ones the user gave; options `onlyObfuscated`, `onlyUnnamed`, `classes`, `methods`, `comments`, `maxFunctions`, `parallel`, `minConfidence`.
- Methods first, callees before callers (depth-first over `DexSession::callees`): the model gets the method's deobfuscated pseudo-Java (decrypted strings, names chosen so far; smali if the lifter refuses it) and its class's superclass and fields, and answers `{"name", "comment", "confidence"}`. Then each class from its methods (new names and descriptions), fields and up to 25 strings its methods use.
- Answers become Java identifiers (camelCase methods, PascalCase classes, keywords avoided), unique per class for members and overall for classes, stored with the comment (`[AI, 0.80]`) in the project database (`DexSession::rename`/`setComment`); the UI reloads names while the job runs (`namingHooks.dex`). Overriding methods are named independently (no propagation along the class hierarchy yet).

## Decrypted strings in the DEX views

With deobfuscation on, strings the deobfuscator decrypted (`jir.decrypted` on the `const_string`) are marked: the pseudo-Java printer wraps them in in-band markers (`printPseudoJava(..., markDecrypted)`, `extractDecryptedMarks`), JNI C prints `// decrypted by METHOD: "..."` above the string data, jir shows the attribute. `/api/dex/view` returns `decrypted: [{line, col, len, method}]` (UTF-8 byte columns); the code view highlights those ranges (`.cm-decrypted`, tooltip with the decryptor) and the footer counts them. The agent's `view_method` lists them as `; decrypted (line N, by METHOD): "..."` (`test/Dex/deobfuscate.test`).

## Recompiling into the binary (exact mode, PE)

The CVE pane (`lib/Service/CVE.cpp`, `POST /api/cve`, `?show=cve`) checks whether the open binary contains the fix for a CVE: the server fetches the OSV advisory and the fix commit's patch (only from api.osv.dev, github.com, gitlab.com, git.kernel.org, over https, with curl; "local files" takes an OSV .json and a .patch instead), finds the functions the fix changes (symbol, else the strings they reference and the callers of small helpers using them), lifts them and looks for what only the fixed or only the vulnerable code has (constants, +-1 for compiled comparisons; strings; calls). It shows the verdict (patched / likely patched / vulnerable / likely vulnerable / unclear / unknown), the version strings it found and per function the evidence: the function row (Open) and, under "where it matches", every instruction with evidence (the branch of a proven guard, a fingerprint constant, call or string) with its bubble color; a click goes to that instruction. With "local files", a click on either field opens a file dialog; the browser reads the chosen file and sends its text (`advisory_text`, `patch_text`; 4 MB each), so nothing is uploaded or stored (paths still work through `advisory_file`/`patch_file` and the deep link). When the changed function is not found, the pane says that there is no location (and when the verdict rests on the version). The agent has the same as tools (`cve_lookup`, `cve_match`).

How a fix is recognized, strongest evidence first:
- **Guards proven with Z3.** An `if` the fix adds that exits early (`if (len > 260) return …;`, `if (!p) goto err;`; the exit may be an unchanged line after it) on a parameter of the changed function (from the hunk header's signature: its index, C type, width and signedness) becomes a predicate on that parameter's argument register (sysv, win64, aapcs64 order). In the lifted, simplified function (`LiftRequest::inspectMach`) a conditional branch whose condition depends only on that register is checked with `mba::conditionUnderInputPredicate`: does every value satisfying the guard take one side? That side must only exit (no stores except to the stack, no loops, a call such as an error report is fine; it may rejoin the rest only in blocks that just return). Present: patched, whatever the fingerprints say. Missing, where the function was found by its own symbol and at least one of the guard's operands is read in a recognized form: vulnerable (no operand recognized: "not checked"). This decides off-by-one fixes, whose constants are one apart. Operands are constants, parameters, or struct fields reached from a pointer parameter (`b->len`, `b->hdr.len`, `b->hdr->len`), on both sides (`b->len >= b->cap`, compared under C's usual arithmetic conversions). Field offsets, sizes and signedness come from the binary's DWARF (`lib/Service/DebugTypes.cpp`: the function's subprogram, its parameter's type through typedefs, pointers and members; else a local separate debug file under /usr/lib/debug/.build-id); a field is a load from the parameter's register plus its offset (nested paths: a load of a load), also when several adjacent fields are read with one wide load and split (shifts and slices). Without debug info the layout is computed from source (`lib/Service/SourceLayout.cpp`, no compiler): the fixed file and the project headers it includes (raw files at the fix commit from GitHub, GitLab or git.kernel.org; or `source_dir`, a local checkout), read by a tolerant parser (macros for array sizes, typedefs, nested and anonymous records, packed / aligned attributes, SysV bitfields, function pointers) and laid out with the binary's data model (LP64, LLP64 on Windows, ILP32 on i386 where double and long long align to 4, AAPCS; plain char unsigned on ARM Linux). An `#if` block inside a struct gives one candidate layout per choice; fields of one struct pair up by choice, a guard is present if proven under one layout and missing only if missing under every layout whose fields the binary reads, and the report names the layout the binary matches. The tool `source_field` prints a field's candidate layouts (bitfields with their bit, arrays with their total size). Without either, the layout is inferred from the function itself: every assignment of distinct loads it makes through the parameter (same depth of pointer chain) to the guard's fields, unsigned and signed, at most 64; proven under one gives "likely patched" (the report names the layout), under none "likely vulnerable"; a bare flag is then not checked, since it may be a bitfield. Guard sides may be sums: constants, `k * x`, parameters, fields, `sizeof(p->member)`, `sizeof(type)` (`b->len + n > b->cap`, `n >= sizeof(nm->name)`), each side computed at its C type (unsigned sums wrap as in C); a bare value (`if (c->closed)`) means `!= 0`; bitfields are read at their bit. `KRAFTWERK_OFFLINE=1` stops all fetching (the tests set it).
- **The distribution's package data.** If the binary belongs to an installed package (dpkg's file lists and status, `rpm -qf`, `pacman -Qo`; the distribution from /etc/os-release) or the caller names one (`package`, `package_version`, `ecosystem`), OSV's entry for that distribution decides by its version order (dpkg's with epochs and `~`, rpm's): backports count. It outranks the upstream version string; a conflict with code evidence is reported as unclear.
- **Fingerprints**: constants (+-1), strings and calls only one side of the hunk has.
- **The upstream version string** against upstream fixed versions (distribution entries are not upstream versions).

After a check, the evidence is marked where it is: a small **CVE** bubble next to the instruction in the listing and the graph, and in a gutter column of the code views (pseudo C, mach, LLVM IR, assembly). Green: the fix's fingerprint is there (a constant, string or call only the fixed code has); red: code the fix removes is still there; amber: the function the fix changes (its entry). The server sends the instruction of each IR line with a fingerprint and each instruction loading a fingerprint string (`marks` per candidate in `/api/cve`); a code-view line carries the address of the branch or call it came from, so a marker goes to the nearest line address at or after its instruction (32 bytes; the entry marker 64), and markers on one line merge. A click opens the hunk's diff (removed lines red, added green, in diff order) and what was found there; "Clear markers" in the CVE pane removes them. Deep link: `?cve=CVE-…` runs a check on open (`?cve_advisory=FILE.json&cve_patch=FILE.patch` with local files).

The Patch pane (`lib/Service/Patcher.cpp`, `/api/patch`) replaces chosen functions with their recompiled lift and writes `NAME.kraftwerk.EXT` next to the input; everything else stays byte for byte.

- Lift: resolution on, no calling convention, the `<name>.state(ptr)` wrapper; canonicalize/CSE and image constants (original image, not the loader state). `mach.jump_indirect` becomes `__kw_exit(target)` plus a normal return of the state: unresolved jumps and code without semantics continue in the original code with the full register state.
- Lowering with the call bridge (`__kraftwerk_call_state`), LLVM IR for `x86_64-pc-windows-msvc`, CPU `x86-64` (no AVX: the upper YMM halves are never touched, and functions that compute with them are refused; zeroes that VEX code or `vzeroupper` in a reached library routine leave behind are accepted and the halves stay unchanged, with a note: they are volatile in both conventions), PIC. Constants that point into the image become `__kw_image_base + offset` (a writable, unsized external at RVA 0), so ASLR works; switches over addresses switch over offsets. Environment intrinsics (cpuid, xgetbv, rdtsc, rdrand, rdseed) get inline-asm bodies; 128-by-64-bit divisions become `div`/`idiv`.
- Runtime (module asm): per function `__kw_tramp_X` (pushfq first, then save rax) and the shared `__kw_enter`, which saves the whole state, probes and switches to a native stack `gap` KB below the original stack pointer (below every active record), calls the wrapper, restores and continues at the return address or exit target. `__kraftwerk_call_state` runs a callee on the original stack with the real registers and a return address of its own (restoring the original one afterwards). Per-thread records chain through the TEB's ArbitraryUserPointer (gs:[0x28]). `__chkstk`, `memcpy`, `memmove`, `memset` for the backend.
- Linking: the COFF object's .text/.rdata/.data/.bss go into one new section `.kwtext`; REL32 and ADDR32NB relocations are resolved; absolute ones are refused. The section header, SizeOfImage and the checksum are updated; a signature is removed. Each entry gets `jmp trampoline` (refused if something jumps into its first 5 bytes). With "wipe originals" the rest of a function's code becomes int3 when nothing outside jumps in and no exit lands inside it.
- Verification: each function runs in the emulator on the original and the patched image with the same arguments; returned runs compare registers (status flags only), API calls and final memory contents outside the stack and TEB (an address one side did not write holds its initial value: the optimizer may drop a store of the value already there); runs that stop must stop the same way (any unmapped-memory fault counts as the same). Emulated threads start with the default MXCSR 0x1F80, as on Windows.
- On a protected sample: 336 of 341 functions with complete summaries patched (with wiping) and all 336 verified; 3.4 MB of code. lit: test/Service/patch.test (a PE built from test/Inputs/service.c by test/Inputs/make-pe-from-elf.py).
- Not yet: unwind info for the new code (exceptions cannot pass through replaced functions), YMM state, base relocations for absolute references, ELF, a whole-program comparison, a detour fallback when the stack gap does not fit.

## Project database

`BINARY.kraftwerk.db` (SQLite, WAL) next to the binary holds names, comments, summaries (per convention and image state: as loaded or after the loader emulation), agent conversations and UI state; it is written as things change and loaded on open. Summaries are dropped when the binary's size or mtime changes. An old `BINARY.kraftwerk.json` is imported on first open.

## Agent

The agent loop runs in the server, not in the browser: the tools run
in-process on the loaded binary, long tools reuse the job machinery, and
large results stay on the server.

- **Model**: any OpenAI-compatible endpoint with tool calls. For llama.cpp: `llama-server -m MODEL.gguf --jinja -c 32768 --port 8080` (`--jinja` enables tool calls). The default endpoint is `http://127.0.0.1:8080/v1`; the UI warns before a non-local endpoint is used.
- **Loop**: send the history and the tool schemas, stream the answer, run each tool call, append the result, repeat until the model answers without tool calls or the step cap (default 24) is reached.
- **Small contexts**: tool results longer than a limit are stored as `result#N`; the model gets the first part and a note, and `read_result(id, offset)` pages through the rest. `lift` defaults to the LLVM IR at -O2 view, which models know; the system prompt carries a short primer on `mach` and the machine state.
- **Context**: each question carries the current function, the cursor address and the lift options, so "what does this do?" needs no pasting.

### Tools

| Group | Tools |
|---|---|
| Navigate | `list_functions(filter, offset, limit)`, `function_info(addr)`, `xrefs_to(addr)` (direct calls and jumps found by scanning executable sections), `search_strings(pattern)`, `search_bytes(hex)`, `list_imports(filter)` (with prototypes), `list_segments()`, `lookup_prototype(name)` (header or mangling prototype; `prefix*` lists names; points out struct pointer parameters), `lookup_type(name)` (struct/union layout with this target's offsets, typedefs, enum constants) |
| Read | `disassemble(addr, count)`, `read_bytes(addr, len)`, `read_qwords(addr, count)` |
| Lift | `lift(addr, view, abi, resolve, mba)` with `view` one of `mach`, `llvm`, `llvm_o2`, `asm`; `lift_diagnostics(addr, abi)` (unsupported instructions, unresolved jumps with the shape of their target, resolve statistics) |
| Transform | `simplify_mba(expr, bits)` (SiMBA, if built with it), `compile_llvm(ir, opt)` → assembly |
| Emulate | `emulate(addr, args, regs, stop_at, max_insns, trace)` → final registers, return value, API calls, memory writes, stop reason, optionally the executed addresses; `run_loader(args, stop_at)` → API log, resolved slots |
| Annotate | `rename(addr, name)`, `comment(addr, text)`, `rename_variables(addr, names)` (parameters and locals in the pseudo C) |
| UI | `navigate(addr)` moves the user's view |
| Paging | `read_result(id, offset)` |

Everything is read-only except the annotations. Emulation stays inside
Unicorn; no tool runs target or lifted code natively. Every turn has a step
cap and every tool a time limit.

## Phases

1. Viewer: service library, server, open, functions, disassembly, hex, synced cursor, themes.
2. Lifting: lift jobs with options, the four output views, diagnostics, syntax highlighting.
3. Address maps: `mach` lines, then debug locations through LLVM IR, -O2 and assembly.
4. Agent: tool registry, loop against llama-server, agent pane, emulation and transform tools, annotations.
5. Later: a diff between two option sets, a difftest button, MCP export of the tool registry, `kraftwerk-lift` built on `LiftPipeline` so the two cannot drift apart.

## Building and running

```
ninja -C build kraftwerk-server
cd web && npm install && npm run build      # once, and after frontend changes
build/bin/kraftwerk-server --web=web/dist [--port=8765] [BINARY]
```

Then open `http://127.0.0.1:8765`. For frontend development, `npm run dev`
in `web/` serves on port 5173 and proxies `/api` to the server.

## DEX/APK

Opening a `.dex` file or an APK/zip with `classes.dex` loads a `DexSession`
(`lib/Service/DexSession.cpp`) instead of a native `Session`; the UI switches
to its own layout (`web/src/components/DexPanes.tsx`, saved as
`kw.layout.dex.v2`):

| Pane | Content |
|---|---|
| Classes | Classes (dotted names) with their methods; the filter matches classes and method names; methods without code are dimmed. |
| Strings | `const-string` literals with the method using them (encrypted strings show up decrypted in the views when *deobfuscate* is on). |
| Method | Tabs Java (structured pseudocode), Smali, jir, JNI C, LLVM IR, LLVM IR -O2, dex; the *deobfuscate* switch runs string decryption, unflattening, opaque predicates, MBA and reflection resolution (Java, jir, JNI C); the footer shows the time and what deobfuscation did. |
| Xrefs | Callers (method and pc) and callees of the current method; click to open. Esc goes back. |
| Agent | The agent pane (tabbed with Xrefs), with the DEX tools below; its conversation is saved in the project database. |

| Method and path | Purpose |
|---|---|
| `GET /api/dex/classes` | `[{d, a, s, src, m: [[name, proto, access, hasCode]], f: [[name, type]]}]` |
| `GET /api/dex/view?sym&view=java\|smali\|jir\|jni\|llvm\|llvm-opt\|dex&deobf=0\|1` | `{text, error, stats, seconds}` (cached per method, view and switch) |
| `GET /api/dex/xrefs?ref` | `{refs: [{method, pc, kind}], callees: [sym]}` |
| `GET /api/dex/strings` | `[[text, method, pc]]` |

`/api/state` and `/api/open` return `{kind: "dex", path, name, format: "DEX"|"APK", dexFiles, classes, methods}` for these sessions. The agent has its own tools on a DEX session (`lib/Service/DexTools.cpp`): `list_classes`, `list_methods`, `view_method` (any view, optional deobfuscation; opens the method in the UI via an `open_method` event), `xrefs`, `strings`, `read_result`; its context is the current method and view, and method symbols in its answers are links. `kraftwerk-server app.dex --tool=view_method --tool-args='{"method":"Lcls;->m"}'` runs one tool. The agent can also `rename` and `comment`.

Project database for DEX sessions (`PATH.kraftwerk.db`, tables `dex_names`, `dex_comments`, `extra`): user names for classes (`Lcls;`), methods (`Lcls;->m(..)R`) and fields (`Lcls;->f:T`), comments on any of them, and the agent conversation. Names must be Java identifiers; constructors cannot be renamed. The Java view prints the names (declaration, calls, field accesses, types) and the method's comment above it; the Classes pane, Xrefs and the footer show them too. Right-click a class or method to rename it; `n` renames and `;` comments the current method. `GET /api/dex/annotations` gives `{names, comments}`, `POST /api/dex/annotate {sym, name?, comment?}` sets them (an empty value removes), and `/api/extra` works for DEX sessions.

## JavaScript

Opening a `.js`, `.mjs` or `.cjs` file starts a JavaScript session (`lib/Service/JsSession.cpp` on the front end in `lib/JS`, plan in `docs/js-design.md`). It has its own layout (`web/src/components/JsPanes.tsx`):
- **Code:** the program formatted by Kraftwerk's printer, with the names given so far.
- **Functions:** declarations, expressions, arrows and methods, labelled by name, by the variable or property they're assigned to, or by line. A click scrolls the code view there.
- **Agent.**

`n` on an identifier asks the server which variable it is (`GET /api/js/binding?line&col`). Keywords, property names, globals and variables reachable by name (`eval`, `with`) get a status message instead of the dialog. The rename (`POST /api/js/rename {line, col, name}`) is checked by the scope analysis: a name that clashes, shadows or captures another identifier is refused with the line:column where meaning would change. Esc goes back.

Project database: `PATH.kraftwerk.db`.
- **`js_names(decl, original, name)`:** the declaration's source offset and its original name. A row whose declaration no longer has that name, because the file changed, is ignored rather than put on another variable.
- **`extra`:** the agent conversation.

Agent tools (`lib/Service/JsTools.cpp`):
- **`view_code`:** a function, or a line range of the formatted view, which moves the user's view there.
- **`list_functions`.**
- **`variables`:** a function's parameters and locals, or the top level's, with uses and whether they can be renamed.
- **`rename`:** `[{line, name, new_name}]`; refused entries are reported with the reason.
- **`read_result`.**

The context sent with each question is the cursor line and the function around it. `kraftwerk-server FILE.js --tool=NAME --tool-args=JSON` runs one tool (`test/JS/session.test`).

**"Name functions…" for JavaScript** (`runJsNaming`; one-shot `kraftwerk-server FILE.js --name-all --llm=URL`; `test/JS/naming.test` with the fake endpoint):
- **Order:** innermost functions first, so callers see their helpers' new names.
- **What the model gets:** a function's formatted code with the current names.
- **What it answers:** `{name, comment, confidence, variables: {current: new}}`.
- **Checks:** every rename goes through the scope analysis. A taken name gets a number (`doWork2`); a keyword or a name that would change the program is dropped.
- **Which functions:** only minified or obfuscated names (`_0x3a1f`, one or two letters) by default; a function that has no variable of its own (anonymous, method, property) is only visited for its variables.
- **Comments:** saved in `js_comments(fn)` by the function's source offset, and printed as `// …` above the statement or member the function is in (`PrintOptions::comments`).

Not yet: comments by the user, deobfuscation (J2/J3).
